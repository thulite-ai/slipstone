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

use super::bonsai_serve::{
    BonsaiServeOpts, SlotWrap, blank, is_white, join_segments, opens_call, render_delta_segments,
    render_system_segments, render_turn, render_turn_segments,
};
use super::bonsai_tok::BonsaiTokenizer;
use super::metal::{
    ARGMAX_STAGE1_BLOCKS, BONSAI_KV_Q4_ROW_BYTES, GdnMetalKernels, MAX_METAL_BATCH,
    rope_cos_sin_batch_bytes, rope_cos_sin_bytes,
};
use super::ptq1::{BonsaiConfig, BonsaiGguf, GGML_TYPE_F32, GGML_TYPE_PTQ1_0};
use crate::Refusal;
use crate::ffi::metal::{Buffer, CommandBatch, Device};
use crate::inkling2::schema::{AnswerGuide, Constraint as _};
use crate::inkling2::schema_fast::Advance as _;
use crate::inkling2::serve::{Generated, HttpError, Model, PromptDialect, SpeculativeStats, Turn};
use crate::inkling2::shape;
use crate::sampling::{History, PenalizedLogits, Sampler, SamplingOptions, sample_guided_scores};

/// Maximum GQA split-K partitions encoded per full-attention layer on Metal.
const MAX_GQA_SPLITS: usize = 32;

/// Maximum committed Metal command buffers allowed in flight during prefill.
const PREFILL_MAX_IN_FLIGHT: usize = 2;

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

struct GdnLayerWeights {
    attn_norm: Buffer,
    attn_qkv: Buffer,
    attn_gate: Buffer,
    ssm_alpha: Buffer,
    ssm_beta: Buffer,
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

struct GdnLayerState {
    conv_hist: Buffer,
    ssm_state: Buffer,
}

struct Q4KvLayer {
    k: Buffer,
    v: Buffer,
}

struct Scratch {
    h: Buffer,          // [MAX_METAL_BATCH, 5120] f32
    norm_x: Buffer,     // [MAX_METAL_BATCH, 5120] f32
    rot_x: Buffer,      // [MAX_METAL_BATCH, 5120] f32
    proj_out: Buffer,   // [MAX_METAL_BATCH, 5120] f32
    gdn_qkv: Buffer,    // [MAX_METAL_BATCH, 10240] f32
    gdn_conv: Buffer,   // [MAX_METAL_BATCH, 10240] f32
    gdn_q_norm: Buffer, // [MAX_METAL_BATCH, 2048] f32
    gdn_k_norm: Buffer, // [MAX_METAL_BATCH, 2048] f32
    gdn_z: Buffer,      // [MAX_METAL_BATCH, 6144] f32
    gdn_decay: Buffer,  // [MAX_METAL_BATCH, 48] f32
    gdn_beta: Buffer,   // [MAX_METAL_BATCH, 48] f32
    gdn_y: Buffer,      // [MAX_METAL_BATCH, 6144] f32
    gdn_ng: Buffer,     // [MAX_METAL_BATCH, 6144] f32
    rot_6144: Buffer,   // [MAX_METAL_BATCH, 6144] f32
    q_full: Buffer,     // [MAX_METAL_BATCH, 12288] f32
    q_buf: Buffer,      // [MAX_METAL_BATCH, 6144] f32
    gate_buf: Buffer,   // [MAX_METAL_BATCH, 6144] f32
    k_raw: Buffer,      // [MAX_METAL_BATCH, 1024] f32
    v_raw: Buffer,      // [MAX_METAL_BATCH, 1024] f32
    part_m: Buffer,     // [MAX_METAL_BATCH, 24 * MAX_GQA_SPLITS] f32
    part_l: Buffer,     // [MAX_METAL_BATCH, 24 * MAX_GQA_SPLITS] f32
    part_o: Buffer,     // [MAX_METAL_BATCH, 24 * MAX_GQA_SPLITS * 256] f32
    attn_out: Buffer,   // [MAX_METAL_BATCH, 6144] f32
    ffn_mid: Buffer,    // [MAX_METAL_BATCH, 17408] f32
    rot_17408: Buffer,  // [MAX_METAL_BATCH, 17408] f32
    h_nextn: Buffer,    // [5120] f32
    logits: Buffer,     // [vocab] f32
    am_val: Buffer,     // [ARGMAX_STAGE1_BLOCKS] f32
    am_idx: Buffer,     // [ARGMAX_STAGE1_BLOCKS] u32
    am_out: Buffer,     // [1] u32
    logits_raw: RefCell<Vec<u8>>,
}

/// Saved recurrent GDN states + active `Q4_0` KV rows at a sequence prefix.
#[derive(Debug)]
pub struct BonsaiMetalSnapshot {
    pos: usize,
    gdn_conv: Vec<Vec<u8>>,
    gdn_ssm: Vec<Vec<u8>>,
    kv_k: Vec<Vec<u8>>,
    kv_v: Vec<Vec<u8>>,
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
        sum(&self.gdn_conv) + sum(&self.gdn_ssm) + sum(&self.kv_k) + sum(&self.kv_v)
    }
}

/// Pure-Rust Apple Silicon Metal 4 engine for `Ternary-Bonsai-2.5-27B`.
pub struct BonsaiMetalEngine {
    device: Device,
    kernels: GdnMetalKernels,
    cfg: BonsaiConfig,
    max_seq: usize,
    pos: usize,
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
    scratch: Scratch,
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
    /// a `Q4_0` KV cache sized for `max_seq` tokens (up to `262,144`).
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] on GGUF validation error, OOM, or Metal load failure.
    pub fn load(device: Device, gguf_path: &Path, max_seq: usize) -> Result<Self, Refusal> {
        let gguf = BonsaiGguf::open(gguf_path)?;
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
        let mut f =
            File::open(gguf_path).map_err(|_| shape("bonsai_metal_load", "open gguf failed"))?;
        let mut gpu_bytes = 0_usize;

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
            GGML_TYPE_PTQ1_0,
            &[hid, vocab],
            &mut gpu_bytes,
        )?;
        let output_norm = upload_raw(
            &device,
            &gguf,
            &mut f,
            "output_norm.weight",
            GGML_TYPE_F32,
            &[hid],
            &mut gpu_bytes,
        )?;
        let output_w = upload_raw(
            &device,
            &gguf,
            &mut f,
            "output.weight",
            GGML_TYPE_PTQ1_0,
            &[hid, vocab],
            &mut gpu_bytes,
        )?;

        let s5120 = cfg
            .signs_by_width
            .get(&5120)
            .filter(|v| v.len() == 5120)
            .ok_or_else(|| {
                shape(
                    "bonsai_metal_load",
                    "missing or invalid 5120 Hadamard signs",
                )
            })?;
        let s6144 = cfg
            .signs_by_width
            .get(&6144)
            .filter(|v| v.len() == 6144)
            .ok_or_else(|| {
                shape(
                    "bonsai_metal_load",
                    "missing or invalid 6144 Hadamard signs",
                )
            })?;
        let s17408 = cfg
            .signs_by_width
            .get(&17408)
            .filter(|v| v.len() == 17408)
            .ok_or_else(|| {
                shape(
                    "bonsai_metal_load",
                    "missing or invalid 17408 Hadamard signs",
                )
            })?;
        let signs_5120 = upload_f32_slice(&device, s5120, &mut gpu_bytes)?;
        let signs_6144 = upload_f32_slice(&device, s6144, &mut gpu_bytes)?;
        let signs_17408 = upload_f32_slice(&device, s17408, &mut gpu_bytes)?;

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
                    attn_norm: upload_raw(
                        &device,
                        &gguf,
                        &mut f,
                        &format!("{p}.attn_norm.weight"),
                        GGML_TYPE_F32,
                        &[hid],
                        &mut gpu_bytes,
                    )?,
                    attn_q: upload_raw(
                        &device,
                        &gguf,
                        &mut f,
                        &format!("{p}.attn_q.weight"),
                        GGML_TYPE_PTQ1_0,
                        &[hid, q_full_dim],
                        &mut gpu_bytes,
                    )?,
                    attn_k: upload_raw(
                        &device,
                        &gguf,
                        &mut f,
                        &format!("{p}.attn_k.weight"),
                        GGML_TYPE_PTQ1_0,
                        &[hid, kv_dim],
                        &mut gpu_bytes,
                    )?,
                    attn_v: upload_raw(
                        &device,
                        &gguf,
                        &mut f,
                        &format!("{p}.attn_v.weight"),
                        GGML_TYPE_PTQ1_0,
                        &[hid, kv_dim],
                        &mut gpu_bytes,
                    )?,
                    attn_q_norm: upload_raw(
                        &device,
                        &gguf,
                        &mut f,
                        &format!("{p}.attn_q_norm.weight"),
                        GGML_TYPE_F32,
                        &[cfg.head_dim],
                        &mut gpu_bytes,
                    )?,
                    attn_k_norm: upload_raw(
                        &device,
                        &gguf,
                        &mut f,
                        &format!("{p}.attn_k_norm.weight"),
                        GGML_TYPE_F32,
                        &[cfg.head_dim],
                        &mut gpu_bytes,
                    )?,
                    attn_output: upload_raw(
                        &device,
                        &gguf,
                        &mut f,
                        &format!("{p}.attn_output.weight"),
                        GGML_TYPE_PTQ1_0,
                        &[d_inner, hid],
                        &mut gpu_bytes,
                    )?,
                    post_attn_norm: upload_raw(
                        &device,
                        &gguf,
                        &mut f,
                        &format!("{p}.post_attention_norm.weight"),
                        GGML_TYPE_F32,
                        &[hid],
                        &mut gpu_bytes,
                    )?,
                    ffn_gate: upload_raw(
                        &device,
                        &gguf,
                        &mut f,
                        &format!("{p}.ffn_gate.weight"),
                        GGML_TYPE_PTQ1_0,
                        &[hid, ffn],
                        &mut gpu_bytes,
                    )?,
                    ffn_up: upload_raw(
                        &device,
                        &gguf,
                        &mut f,
                        &format!("{p}.ffn_up.weight"),
                        GGML_TYPE_PTQ1_0,
                        &[hid, ffn],
                        &mut gpu_bytes,
                    )?,
                    ffn_down: upload_raw(
                        &device,
                        &gguf,
                        &mut f,
                        &format!("{p}.ffn_down.weight"),
                        GGML_TYPE_PTQ1_0,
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
                    attn_norm: upload_raw(
                        &device,
                        &gguf,
                        &mut f,
                        &format!("{p}.attn_norm.weight"),
                        GGML_TYPE_F32,
                        &[hid],
                        &mut gpu_bytes,
                    )?,
                    attn_qkv: upload_raw(
                        &device,
                        &gguf,
                        &mut f,
                        &format!("{p}.attn_qkv.weight"),
                        GGML_TYPE_PTQ1_0,
                        &[hid, conv_c],
                        &mut gpu_bytes,
                    )?,
                    attn_gate: upload_raw(
                        &device,
                        &gguf,
                        &mut f,
                        &format!("{p}.attn_gate.weight"),
                        GGML_TYPE_PTQ1_0,
                        &[hid, d_inner],
                        &mut gpu_bytes,
                    )?,
                    ssm_alpha: upload_raw(
                        &device,
                        &gguf,
                        &mut f,
                        &format!("{p}.ssm_alpha.weight"),
                        GGML_TYPE_F32,
                        &[hid, cfg.ssm_time_step_rank],
                        &mut gpu_bytes,
                    )?,
                    ssm_beta: upload_raw(
                        &device,
                        &gguf,
                        &mut f,
                        &format!("{p}.ssm_beta.weight"),
                        GGML_TYPE_F32,
                        &[hid, cfg.ssm_time_step_rank],
                        &mut gpu_bytes,
                    )?,
                    ssm_a: upload_raw(
                        &device,
                        &gguf,
                        &mut f,
                        &format!("{p}.ssm_a"),
                        GGML_TYPE_F32,
                        &[cfg.ssm_time_step_rank],
                        &mut gpu_bytes,
                    )?,
                    ssm_dt_bias: upload_raw(
                        &device,
                        &gguf,
                        &mut f,
                        &format!("{p}.ssm_dt.bias"),
                        GGML_TYPE_F32,
                        &[cfg.ssm_time_step_rank],
                        &mut gpu_bytes,
                    )?,
                    ssm_conv1d: upload_raw(
                        &device,
                        &gguf,
                        &mut f,
                        &format!("{p}.ssm_conv1d.weight"),
                        GGML_TYPE_F32,
                        &[cfg.ssm_conv_kernel, conv_c],
                        &mut gpu_bytes,
                    )?,
                    ssm_norm: upload_raw(
                        &device,
                        &gguf,
                        &mut f,
                        &format!("{p}.ssm_norm.weight"),
                        GGML_TYPE_F32,
                        &[cfg.ssm_state_size],
                        &mut gpu_bytes,
                    )?,
                    ssm_out: upload_raw(
                        &device,
                        &gguf,
                        &mut f,
                        &format!("{p}.ssm_out.weight"),
                        GGML_TYPE_PTQ1_0,
                        &[d_inner, hid],
                        &mut gpu_bytes,
                    )?,
                    post_attn_norm: upload_raw(
                        &device,
                        &gguf,
                        &mut f,
                        &format!("{p}.post_attention_norm.weight"),
                        GGML_TYPE_F32,
                        &[hid],
                        &mut gpu_bytes,
                    )?,
                    ffn_gate: upload_raw(
                        &device,
                        &gguf,
                        &mut f,
                        &format!("{p}.ffn_gate.weight"),
                        GGML_TYPE_PTQ1_0,
                        &[hid, ffn],
                        &mut gpu_bytes,
                    )?,
                    ffn_up: upload_raw(
                        &device,
                        &gguf,
                        &mut f,
                        &format!("{p}.ffn_up.weight"),
                        GGML_TYPE_PTQ1_0,
                        &[hid, ffn],
                        &mut gpu_bytes,
                    )?,
                    ffn_down: upload_raw(
                        &device,
                        &gguf,
                        &mut f,
                        &format!("{p}.ffn_down.weight"),
                        GGML_TYPE_PTQ1_0,
                        &[ffn, hid],
                        &mut gpu_bytes,
                    )?,
                };
                let ssm_bytes =
                    cfg.ssm_time_step_rank * cfg.ssm_state_size * cfg.ssm_state_size * 4;
                gdn_states.push(GdnLayerState {
                    conv_hist: alloc_zeroed(&device, keep * conv_c * 4, &mut gpu_bytes)?,
                    ssm_state: alloc_zeroed(&device, ssm_bytes, &mut gpu_bytes)?,
                });
                layers.push(TrunkLayer::Gdn { w, gdn_idx });
            }
        }

        let mb = MAX_METAL_BATCH;
        let scratch = Scratch {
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
                mb * cfg.num_q_heads * MAX_GQA_SPLITS * 4,
                &mut gpu_bytes,
            )?,
            part_l: alloc_buf(
                &device,
                mb * cfg.num_q_heads * MAX_GQA_SPLITS * 4,
                &mut gpu_bytes,
            )?,
            part_o: alloc_buf(
                &device,
                mb * cfg.num_q_heads * MAX_GQA_SPLITS * cfg.head_dim * 4,
                &mut gpu_bytes,
            )?,
            attn_out: alloc_buf(&device, mb * d_inner * 4, &mut gpu_bytes)?,
            ffn_mid: alloc_buf(&device, mb * ffn * 4, &mut gpu_bytes)?,
            rot_17408: alloc_buf(&device, mb * ffn * 4, &mut gpu_bytes)?,
            h_nextn: alloc_buf(&device, hid * 4, &mut gpu_bytes)?,
            logits: alloc_buf(&device, vocab * 4, &mut gpu_bytes)?,
            am_val: alloc_buf(&device, ARGMAX_STAGE1_BLOCKS * 4, &mut gpu_bytes)?,
            am_idx: alloc_buf(&device, ARGMAX_STAGE1_BLOCKS * 4, &mut gpu_bytes)?,
            am_out: alloc_buf(&device, 4, &mut gpu_bytes)?,
            logits_raw: RefCell::new(vec![0_u8; vocab * 4]),
        };

        Ok(Self {
            device,
            kernels,
            cfg,
            max_seq,
            pos: 0,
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
            scratch,
            gpu_bytes,
        })
    }

    /// Validated model configuration.
    #[must_use]
    pub const fn config(&self) -> &BonsaiConfig {
        &self.cfg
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
            .map(|st| st.conv_hist.bytes().saturating_add(st.ssm_state.bytes()))
            .sum();
        let kv_per_tok = self
            .attn_kv
            .len()
            .saturating_mul(2)
            .saturating_mul(self.cfg.num_kv_heads)
            .saturating_mul(BONSAI_KV_Q4_ROW_BYTES);
        gdn_bytes.saturating_add(kv_per_tok.saturating_mul(pos))
    }

    /// Reset sequence position to `0` and zero all 48 GDN recurrent states.
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] if a Metal command buffer is still in flight.
    pub fn reset(&mut self) -> Result<(), Refusal> {
        for st in &self.gdn_states {
            st.conv_hist.zero()?;
            st.ssm_state.zero()?;
        }
        self.pos = 0;
        self.dirty = false;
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

        self.kernels.encode_embed_ptq1_fwht_inv(
            batch,
            &self.token_embd,
            &self.signs_5120,
            &self.scratch.h,
            tok_id,
            self.cfg.vocab_size,
            hid,
        )?;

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
            self.kernels.encode_fwht_1024_hadamard(
                batch,
                &self.scratch.norm_x,
                Some(&self.signs_5120),
                &self.scratch.rot_x,
                hid,
                false,
                None,
            )?;

            match layer {
                TrunkLayer::Gdn { w, gdn_idx } => {
                    let st = self.gdn_states.get(*gdn_idx).ok_or(Refusal::Size)?;
                    self.kernels.encode_ptq1_0_gemv(
                        batch,
                        &w.attn_qkv,
                        &self.scratch.rot_x,
                        &self.scratch.gdn_qkv,
                        conv_c,
                        hid,
                    )?;
                    self.kernels.encode_conv_silu(
                        batch,
                        &self.scratch.gdn_qkv,
                        &st.conv_hist,
                        &w.ssm_conv1d,
                        &self.scratch.gdn_conv,
                        conv_c,
                        keep,
                    )?;
                    self.kernels.encode_gdn_alpha_beta_decay(
                        batch,
                        &w.ssm_alpha,
                        &w.ssm_beta,
                        &self.scratch.norm_x,
                        &w.ssm_a,
                        &w.ssm_dt_bias,
                        &self.scratch.gdn_decay,
                        &self.scratch.gdn_beta,
                        nv,
                        hid,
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
                        &st.ssm_state,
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
                    self.kernels.encode_ptq1_0_gemv(
                        batch,
                        &w.attn_gate,
                        &self.scratch.rot_x,
                        &self.scratch.gdn_z,
                        d_inner,
                        hid,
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
                    self.kernels.encode_fwht_1024_hadamard(
                        batch,
                        &self.scratch.gdn_ng,
                        Some(&self.signs_6144),
                        &self.scratch.rot_6144,
                        d_inner,
                        false,
                        Some((ssm_hd, nk, nv / nk)),
                    )?;
                    self.kernels.encode_ptq1_0_gemv(
                        batch,
                        &w.ssm_out,
                        &self.scratch.rot_6144,
                        &self.scratch.proj_out,
                        hid,
                        d_inner,
                    )?;
                }
                TrunkLayer::FullAttn { w, attn_idx } => {
                    let kv = self.attn_kv.get(*attn_idx).ok_or(Refusal::Size)?;
                    let q_full_dim = self.cfg.num_q_heads * 2 * self.cfg.head_dim;
                    let kv_dim = self.cfg.num_kv_heads * self.cfg.head_dim;
                    self.kernels.encode_ptq1_0_gemv(
                        batch,
                        &w.attn_q,
                        &self.scratch.rot_x,
                        &self.scratch.q_full,
                        q_full_dim,
                        hid,
                    )?;
                    self.kernels.encode_ptq1_0_gemv(
                        batch,
                        &w.attn_k,
                        &self.scratch.rot_x,
                        &self.scratch.k_raw,
                        kv_dim,
                        hid,
                    )?;
                    self.kernels.encode_ptq1_0_gemv(
                        batch,
                        &w.attn_v,
                        &self.scratch.rot_x,
                        &self.scratch.v_raw,
                        kv_dim,
                        hid,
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
                    self.kernels.encode_fwht_1024_hadamard(
                        batch,
                        &self.scratch.attn_out,
                        Some(&self.signs_6144),
                        &self.scratch.rot_6144,
                        d_inner,
                        false,
                        None,
                    )?;
                    self.kernels.encode_ptq1_0_gemv(
                        batch,
                        &w.attn_output,
                        &self.scratch.rot_6144,
                        &self.scratch.proj_out,
                        hid,
                        d_inner,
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
            self.kernels.encode_fwht_1024_hadamard(
                batch,
                &self.scratch.norm_x,
                Some(&self.signs_5120),
                &self.scratch.rot_x,
                hid,
                false,
                None,
            )?;
            self.kernels.encode_ptq1_0_gemv_swiglu(
                batch,
                layer.ffn_gate(),
                layer.ffn_up(),
                &self.scratch.rot_x,
                &self.scratch.ffn_mid,
                ffn,
                hid,
            )?;
            self.kernels.encode_fwht_1024_hadamard(
                batch,
                &self.scratch.ffn_mid,
                Some(&self.signs_17408),
                &self.scratch.rot_17408,
                ffn,
                false,
                None,
            )?;
            self.kernels.encode_ptq1_0_gemv(
                batch,
                layer.ffn_down(),
                &self.scratch.rot_17408,
                &self.scratch.proj_out,
                hid,
                ffn,
            )?;
        }

        if compute_logits {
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
            self.kernels.encode_fwht_1024_hadamard(
                batch,
                &self.scratch.h_nextn,
                Some(&self.signs_5120),
                &self.scratch.rot_x,
                hid,
                false,
                None,
            )?;
            self.kernels.encode_ptq1_0_gemv(
                batch,
                &self.output_w,
                &self.scratch.rot_x,
                &self.scratch.logits,
                self.cfg.vocab_size,
                hid,
            )?;
            self.kernels.encode_argmax(
                batch,
                &self.scratch.logits,
                &self.scratch.am_val,
                &self.scratch.am_idx,
                &self.scratch.am_out,
                self.cfg.vocab_size,
            )?;
        }
        Ok(())
    }

    /// Encode a batched prefill chunk (`2 <= tok_ids.len() <= MAX_METAL_BATCH`)
    /// through all 64 trunk layers without LM-head logits, amortizing ternary
    /// weight reads and GDN state traffic across the batch.
    fn encode_batch_no_logits(
        &self,
        batch: &mut CommandBatch<'_>,
        tok_ids: &[u32],
        pos0: usize,
    ) -> Result<(), Refusal> {
        let bs = tok_ids.len();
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
        let rope_cs = rope_cos_sin_batch_bytes(
            self.cfg.rope_dim,
            pos0,
            bs,
            f64::from(self.cfg.rope_freq_base),
        );
        let max_seq_in_batch = pos0 + bs;
        let n_splits = max_seq_in_batch.div_ceil(64).clamp(1, MAX_GQA_SPLITS);

        self.kernels.encode_embed_ptq1_fwht_inv_b(
            batch,
            &self.token_embd,
            &self.signs_5120,
            &self.scratch.h,
            tok_ids,
            self.cfg.vocab_size,
            hid,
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
            self.kernels.encode_fwht_1024_hadamard_b(
                batch,
                &self.scratch.norm_x,
                Some(&self.signs_5120),
                &self.scratch.rot_x,
                hid,
                bs,
                false,
                None,
            )?;

            match layer {
                TrunkLayer::Gdn { w, gdn_idx } => {
                    let st = self.gdn_states.get(*gdn_idx).ok_or(Refusal::Size)?;
                    self.kernels.encode_ptq1_0_gemm_b(
                        batch,
                        &w.attn_qkv,
                        &self.scratch.rot_x,
                        &self.scratch.gdn_qkv,
                        conv_c,
                        hid,
                        bs,
                    )?;
                    self.kernels.encode_conv_silu_b(
                        batch,
                        &self.scratch.gdn_qkv,
                        &st.conv_hist,
                        &st.conv_hist,
                        &w.ssm_conv1d,
                        &self.scratch.gdn_conv,
                        conv_c,
                        keep,
                        bs,
                    )?;
                    self.kernels.encode_gdn_alpha_beta_decay_b(
                        batch,
                        &w.ssm_alpha,
                        &w.ssm_beta,
                        &self.scratch.norm_x,
                        &w.ssm_a,
                        &w.ssm_dt_bias,
                        &self.scratch.gdn_decay,
                        &self.scratch.gdn_beta,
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
                        &st.ssm_state,
                        &st.ssm_state,
                        &self.scratch.gdn_q_norm,
                        &self.scratch.gdn_k_norm,
                        &self.scratch.gdn_conv,
                        conv_c,
                        2 * nk * ssm_hd,
                        &self.scratch.gdn_decay,
                        &self.scratch.gdn_beta,
                        &self.scratch.gdn_y,
                        nk,
                        nv,
                        ssm_hd,
                        bs,
                        true,
                        true,
                    )?;
                    self.kernels.encode_ptq1_0_gemm_b(
                        batch,
                        &w.attn_gate,
                        &self.scratch.rot_x,
                        &self.scratch.gdn_z,
                        d_inner,
                        hid,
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
                    self.kernels.encode_fwht_1024_hadamard_b(
                        batch,
                        &self.scratch.gdn_ng,
                        Some(&self.signs_6144),
                        &self.scratch.rot_6144,
                        d_inner,
                        bs,
                        false,
                        Some((ssm_hd, nk, nv / nk)),
                    )?;
                    self.kernels.encode_ptq1_0_gemm_b(
                        batch,
                        &w.ssm_out,
                        &self.scratch.rot_6144,
                        &self.scratch.proj_out,
                        hid,
                        d_inner,
                        bs,
                    )?;
                }
                TrunkLayer::FullAttn { w, attn_idx } => {
                    let kv = self.attn_kv.get(*attn_idx).ok_or(Refusal::Size)?;
                    let q_full_dim = self.cfg.num_q_heads * 2 * self.cfg.head_dim;
                    let kv_dim = self.cfg.num_kv_heads * self.cfg.head_dim;
                    self.kernels.encode_ptq1_0_gemm_b(
                        batch,
                        &w.attn_q,
                        &self.scratch.rot_x,
                        &self.scratch.q_full,
                        q_full_dim,
                        hid,
                        bs,
                    )?;
                    self.kernels.encode_ptq1_0_gemm_b(
                        batch,
                        &w.attn_k,
                        &self.scratch.rot_x,
                        &self.scratch.k_raw,
                        kv_dim,
                        hid,
                        bs,
                    )?;
                    self.kernels.encode_ptq1_0_gemm_b(
                        batch,
                        &w.attn_v,
                        &self.scratch.rot_x,
                        &self.scratch.v_raw,
                        kv_dim,
                        hid,
                        bs,
                    )?;
                    self.kernels.encode_bonsai_q_split_norm_rope_b(
                        batch,
                        &self.scratch.q_full,
                        &w.attn_q_norm,
                        &self.scratch.q_buf,
                        &self.scratch.gate_buf,
                        &rope_cs,
                        self.cfg.num_q_heads,
                        self.cfg.head_dim,
                        self.cfg.rope_dim,
                        bs,
                        eps,
                    )?;
                    self.kernels.encode_kv_norm_rope_q4_write_b(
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
                    self.kernels.encode_fwht_1024_hadamard_b(
                        batch,
                        &self.scratch.attn_out,
                        Some(&self.signs_6144),
                        &self.scratch.rot_6144,
                        d_inner,
                        bs,
                        false,
                        None,
                    )?;
                    self.kernels.encode_ptq1_0_gemm_b(
                        batch,
                        &w.attn_output,
                        &self.scratch.rot_6144,
                        &self.scratch.proj_out,
                        hid,
                        d_inner,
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
            self.kernels.encode_fwht_1024_hadamard_b(
                batch,
                &self.scratch.norm_x,
                Some(&self.signs_5120),
                &self.scratch.rot_x,
                hid,
                bs,
                false,
                None,
            )?;
            self.kernels.encode_ptq1_0_gemm_swiglu_b(
                batch,
                layer.ffn_gate(),
                layer.ffn_up(),
                &self.scratch.rot_x,
                &self.scratch.ffn_mid,
                ffn,
                hid,
                bs,
            )?;
            self.kernels.encode_fwht_1024_hadamard_b(
                batch,
                &self.scratch.ffn_mid,
                Some(&self.signs_17408),
                &self.scratch.rot_17408,
                ffn,
                bs,
                false,
                None,
            )?;
            self.kernels.encode_ptq1_0_gemm_b(
                batch,
                layer.ffn_down(),
                &self.scratch.rot_17408,
                &self.scratch.proj_out,
                hid,
                ffn,
                bs,
            )?;
        }
        Ok(())
    }

    fn read_argmax(&self) -> Result<u32, Refusal> {
        let mut raw = [0_u8; 4];
        self.scratch.am_out.download(&mut raw)?;
        let winner = u32::from_le_bytes(raw);
        if (winner as usize) >= self.cfg.vocab_size {
            return Err(shape(
                "bonsai_metal_argmax",
                format!(
                    "argmax returned invalid token id {winner} (all-NaN logits or vocab overflow)"
                ),
            ));
        }
        Ok(winner)
    }

    /// Prefill `tokens` starting at `self.pos` using batched `B = 8` passes
    /// and return the greedy next token predicted after the final prompt token.
    ///
    /// # Errors
    ///
    /// `Shape` if `tokens` is empty, out of vocabulary, overflows `max_seq`, or
    /// the engine is dirty; `Metal` on GPU fault.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<u32, Refusal> {
        self.prefill_cancellable(tokens, &mut || false)?
            .ok_or_else(|| shape("bonsai_metal_prefill", "unexpected cancellation"))
    }

    /// Batched `B = 8` prefill that polls `cancelled()` between chunks and
    /// bounds in-flight Metal command buffers to [`PREFILL_MAX_IN_FLIGHT`].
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

        self.dirty = true;
        let mut batch = self.device.batch()?;
        let body_len = tokens.len() - 1;
        let mut offset = 0_usize;
        while offset < body_len {
            if cancelled() {
                let _ = batch.finish();
                return Ok(None);
            }
            let chunk_len = (body_len - offset).min(MAX_METAL_BATCH);
            let chunk = tokens
                .get(offset..offset + chunk_len)
                .ok_or(Refusal::Size)?;
            if let [single] = chunk {
                self.encode_token(&mut batch, *single, self.pos + offset, false)?;
            } else {
                self.encode_batch_no_logits(&mut batch, chunk, self.pos + offset)?;
            }
            offset += chunk_len;
            batch.flush_bounded(PREFILL_MAX_IN_FLIGHT)?;
        }
        if cancelled() {
            let _ = batch.finish();
            return Ok(None);
        }
        let last_tok = *tokens.last().ok_or(Refusal::Size)?;
        self.encode_token(&mut batch, last_tok, self.pos + body_len, true)?;
        batch.finish()?;
        self.pos += tokens.len();
        self.dirty = false;
        self.read_argmax().map(Some)
    }

    /// Batched `B = 8` prefill for prefix-snapshot boundaries (skips LM head).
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

        self.dirty = true;
        let mut batch = self.device.batch()?;
        let mut offset = 0_usize;
        while offset < tokens.len() {
            if cancelled() {
                let _ = batch.finish();
                return Ok(false);
            }
            let chunk_len = (tokens.len() - offset).min(MAX_METAL_BATCH);
            let chunk = tokens
                .get(offset..offset + chunk_len)
                .ok_or(Refusal::Size)?;
            if let [single] = chunk {
                self.encode_token(&mut batch, *single, self.pos + offset, false)?;
            } else {
                self.encode_batch_no_logits(&mut batch, chunk, self.pos + offset)?;
            }
            offset += chunk_len;
            if offset < tokens.len() {
                batch.flush_bounded(PREFILL_MAX_IN_FLIGHT)?;
            }
        }
        batch.finish()?;
        self.pos += tokens.len();
        self.dirty = false;
        Ok(true)
    }

    /// Run one decode step for `tok`, returning the greedy next token ID and
    /// leaving the full vocabulary logits available via [`Self::read_logits`].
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
        self.dirty = true;
        let mut batch = self.device.batch()?;
        self.encode_token(&mut batch, tok, self.pos, true)?;
        batch.finish()?;
        self.pos += 1;
        self.dirty = false;
        self.read_argmax()
    }

    /// Copy the most recent step's full vocabulary logits (`vocab_size` floats)
    /// from unified GPU memory into `out` using the engine's reusable scratch
    /// readback buffer.
    ///
    /// # Errors
    ///
    /// `Shape` if `out.len() != vocab_size`; `Metal` on readback error.
    pub fn read_logits(&self, out: &mut [f32]) -> Result<(), Refusal> {
        if out.len() != self.cfg.vocab_size {
            return Err(shape("bonsai_metal_logits", "output slice length mismatch"));
        }
        let mut raw = self.scratch.logits_raw.borrow_mut();
        self.scratch.logits.download(&mut raw)?;
        for (dst, chunk) in out.iter_mut().zip(raw.as_chunks::<4>().0) {
            *dst = f32::from_le_bytes(*chunk);
        }
        Ok(())
    }

    /// Snapshot all 48 GDN recurrent states and active `Q4_0` KV cache rows
    /// `0..self.pos` for warm multi-turn prefix reuse.
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] if a command buffer is in flight.
    pub fn snapshot_prefix(&self) -> Result<BonsaiMetalSnapshot, Refusal> {
        let mut gdn_conv = Vec::with_capacity(self.gdn_states.len());
        let mut gdn_ssm = Vec::with_capacity(self.gdn_states.len());
        for st in &self.gdn_states {
            let mut c = vec![0_u8; st.conv_hist.bytes()];
            st.conv_hist.download(&mut c)?;
            gdn_conv.push(c);
            let mut s = vec![0_u8; st.ssm_state.bytes()];
            st.ssm_state.download(&mut s)?;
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
                    if let Some(slice) = kb.get_mut(dst.clone()) {
                        kv.k.download_at(h * head_stride, slice)?;
                    }
                    if let Some(slice) = vb.get_mut(dst) {
                        kv.v.download_at(h * head_stride, slice)?;
                    }
                }
            }
            kv_k.push(kb);
            kv_v.push(vb);
        }
        Ok(BonsaiMetalSnapshot {
            pos: self.pos,
            gdn_conv,
            gdn_ssm,
            kv_k,
            kv_v,
        })
    }

    /// Restore a prefix snapshot taken by [`Self::snapshot_prefix`].
    ///
    /// # Errors
    ///
    /// `Shape` on snapshot mismatch; `Metal` on upload failure.
    pub fn restore_prefix(&mut self, snap: &BonsaiMetalSnapshot) -> Result<(), Refusal> {
        if snap.pos > self.max_seq
            || snap.gdn_conv.len() != self.gdn_states.len()
            || snap.kv_k.len() != self.attn_kv.len()
        {
            return Err(shape("bonsai_metal_restore", "snapshot incompatible"));
        }
        for (i, st) in self.gdn_states.iter().enumerate() {
            let c = snap.gdn_conv.get(i).ok_or(Refusal::Size)?;
            let s = snap.gdn_ssm.get(i).ok_or(Refusal::Size)?;
            st.conv_hist.upload(c)?;
            st.ssm_state.upload(s)?;
        }
        let row_bytes = snap.pos * BONSAI_KV_Q4_ROW_BYTES;
        let head_stride = self.max_seq * BONSAI_KV_Q4_ROW_BYTES;
        let nkv = self.cfg.num_kv_heads;
        for (i, kv) in self.attn_kv.iter().enumerate() {
            let kb = snap.kv_k.get(i).ok_or(Refusal::Size)?;
            let vb = snap.kv_v.get(i).ok_or(Refusal::Size)?;
            for h in 0..nkv {
                if row_bytes > 0 {
                    let src = h * row_bytes..(h + 1) * row_bytes;
                    if let Some(slice) = kb.get(src.clone()) {
                        kv.k.upload_at(h * head_stride, slice)?;
                    }
                    if let Some(slice) = vb.get(src) {
                        kv.v.upload_at(h * head_stride, slice)?;
                    }
                }
            }
        }
        self.pos = snap.pos;
        self.dirty = false;
        Ok(())
    }
}

struct CachedMetalPrefix {
    tokens: Vec<u32>,
    snap: BonsaiMetalSnapshot,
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
            if !is_eos(raw_greedy) && g.can_advance_bytes(own) {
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
    white_toks: Vec<u32>,
    turn_open: Vec<u32>,
    opts: BonsaiServeOpts,
    prefix_cache: VecDeque<CachedMetalPrefix>,
    system_prefix_hint: Option<usize>,
    /// Tokens currently committed in the live Metal engine (for zero-restore continuation).
    device_tokens: Vec<u32>,
    plain_slot: RefCell<Option<String>>,
    calls_allowed: Cell<bool>,
    sampling: SamplingOptions,
    logits_buf: Vec<f32>,
    last_tokens: Vec<u32>,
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
    /// Wrap a loaded [`BonsaiMetalEngine`] and [`BonsaiTokenizer`] for HTTP serving.
    #[must_use]
    pub fn new(engine: BonsaiMetalEngine, tok: BonsaiTokenizer, opts: BonsaiServeOpts) -> Self {
        let vocab_size = tok.vocab_size();
        let vocab_pieces: Vec<Vec<u8>> = (0..vocab_size)
            .map(|id| tok.decode_bytes(&[id as u32]))
            .collect();
        let white_toks = vocab_pieces
            .iter()
            .enumerate()
            .filter(|(_, piece)| is_white(piece))
            .filter_map(|(id, _)| u32::try_from(id).ok())
            .collect();
        let turn_open = tok.encode("<|im_start|>assistant");
        Self {
            logits_buf: vec![0.0_f32; engine.config().vocab_size],
            engine,
            tok,
            vocab_pieces,
            white_toks,
            turn_open,
            opts,
            prefix_cache: VecDeque::new(),
            system_prefix_hint: None,
            device_tokens: Vec::new(),
            plain_slot: RefCell::new(None),
            calls_allowed: Cell::new(false),
            sampling: SamplingOptions::default(),
            last_tokens: Vec::new(),
        }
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
            &self.vocab_pieces,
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

    fn save_prefix_snapshot(&mut self, prefix: &[u32]) {
        if self.opts.prefix_slots == 0 || prefix.len() < 16 {
            return;
        }
        if self.prefix_cache.iter().any(|c| c.tokens == prefix) {
            return;
        }
        let max_bytes = self.opts.prefix_ram_mib.saturating_mul(1024 * 1024);
        if max_bytes == 0 {
            return;
        }
        let need_bytes = self.engine.snapshot_bytes_for(self.engine.pos());
        if need_bytes > max_bytes {
            return;
        }
        // Evict oldest entries BEFORE allocating/downloading the new snapshot.
        while self.prefix_cache.len() >= self.opts.prefix_slots
            || self
                .prefix_cache
                .iter()
                .map(|c| c.snap.bytes())
                .sum::<usize>()
                .saturating_add(need_bytes)
                > max_bytes
        {
            if self.prefix_cache.pop_front().is_none() {
                break;
            }
        }
        if let Ok(snap) = self.engine.snapshot_prefix() {
            self.prefix_cache.push_back(CachedMetalPrefix {
                tokens: prefix.to_vec(),
                snap,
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

    fn set_system_prefix_hint(&mut self, len: Option<usize>) {
        self.system_prefix_hint = len;
    }

    fn set_sampling(&mut self, opts: &SamplingOptions) {
        self.sampling = *opts;
    }

    fn supports_token_sessions(&self) -> bool {
        true
    }

    fn last_generated_tokens(&self) -> Option<&[u32]> {
        Some(&self.last_tokens)
    }

    fn speculative_stats(&self) -> Option<SpeculativeStats> {
        None
    }

    fn tokenize_delta(
        &self,
        _need_end_sampling: bool,
        turn: &Turn,
    ) -> Result<(String, Vec<u32>), HttpError> {
        let (segs, slot) = render_delta_segments(&self.opts, turn)?;
        *self.plain_slot.borrow_mut() = slot;
        self.calls_allowed.set(!turn.tools.is_empty());
        let text = join_segments(&segs);
        let tokens = self.tok.encode_segments(&segs);
        Ok((text, tokens))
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
        _think: Option<(&ThinkBudgetFrame, ThinkBudgetConfig)>,
        emit: &mut dyn FnMut(&[u8], Option<bool>) -> bool,
    ) -> Result<Generated, String> {
        self.last_tokens.clear();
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

        // 1. Live continuation when the engine already holds an exact prefix
        //    strictly shorter than `prompt`; otherwise restore the longest
        //    matching snapshot or reset.
        let live_reusable = !self.engine.dirty
            && !self.device_tokens.is_empty()
            && self.device_tokens.len() == self.engine.pos()
            && self.device_tokens.len() < prompt.len()
            && prompt.starts_with(&self.device_tokens);

        let mut best_idx = None;
        let mut best_len = 0_usize;
        for (idx, entry) in self.prefix_cache.iter().enumerate() {
            let cp = Self::common_prefix_len(&entry.tokens, prompt);
            if cp == entry.tokens.len()
                && cp == entry.snap.pos()
                && cp < prompt.len()
                && cp > best_len
            {
                best_len = cp;
                best_idx = Some(idx);
            }
        }

        let cached_tokens = if live_reusable && self.device_tokens.len() >= best_len {
            self.device_tokens.len()
        } else if let Some(idx) = best_idx {
            let entry = self
                .prefix_cache
                .remove(idx)
                .ok_or_else(|| "prefix cache index".to_owned())?;
            self.engine
                .restore_prefix(&entry.snap)
                .map_err(|e| format!("restore_prefix: {e}"))?;
            let reused = entry.snap.pos();
            self.device_tokens.clear();
            self.device_tokens.extend_from_slice(&entry.tokens);
            self.prefix_cache.push_back(entry);
            reused
        } else {
            self.engine.reset().map_err(|e| format!("reset: {e}"))?;
            self.device_tokens.clear();
            0
        };

        // 2. Prefill the remaining prompt in batched B=8 chunks, saving the
        //    system-prefix boundary and the stable `<|im_start|>assistant`
        //    conversation boundary (polling disconnect between chunks).
        let stable = self.stable_len(prompt);
        let mut marks = [system_prefix.unwrap_or(0), stable];
        marks.sort_unstable();
        let mut from = cached_tokens;
        let mut cancelled = false;
        let mut check_cancel = || -> bool {
            if !cancelled && !emit(&[], None) {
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
            self.device_tokens.extend_from_slice(head);
            self.save_prefix_snapshot(prompt.get(..mark).unwrap_or(prompt));
            from = mark;
        }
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
        self.device_tokens.extend_from_slice(suffix);
        if stable == prompt.len() {
            self.save_prefix_snapshot(prompt);
        }
        let first_token_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t_dec = Instant::now();

        let req = self.sampling;
        let seed = req
            .seed
            .or(self.opts.seed)
            .unwrap_or_else(|| self.fresh_seed());
        let sampler = req.resolve(self.opts.sample, seed);
        let greedy_answer = self.opts.greedy_answer && req.is_default();
        let mut history = History::new(prompt, &[]);

        let sp = self.tok.special;
        let mut in_think = prompt.last().copied() == Some(sp.think_open)
            || prompt
                .windows(2)
                .last()
                .is_some_and(|w| w.first().copied() == Some(sp.think_open));
        let mut think_toks = 0_usize;
        let cap_close_ids = self.tok.encode("\n</think>");

        // Match CUDA: wrap only when both a plain-reply slot and a schema guide exist.
        let mut wrap = match (self.plain_slot.borrow_mut().take(), guide.is_some()) {
            (Some(slot), true) => Some(SlotWrap::new(slot)),
            _ => None,
        };
        let used_wrap = wrap.is_some();
        let mut wrapped = Vec::new();
        let mut guide = if wrap.is_some() { None } else { guide };
        let mut answer_begun = false;

        let mut emitted = 0_usize;
        let mut ended = false;
        let is_eos = |id: u32| id == sp.im_end || id == sp.endoftext;
        let calls_allowed = self.calls_allowed.get();

        // Pick first token from prefill logits under sampler / tool-call escape / guide.
        let force_greedy_now = greedy_answer && !in_think;
        let (mut cur_tok, opened_call) = self.select_token(
            raw_first,
            &sampler,
            &history,
            if in_think { None } else { guide.as_deref_mut() },
            calls_allowed,
            answer_begun,
            force_greedy_now,
        )?;
        if opened_call {
            guide = None;
        }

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
                    emit(&wrapped, Some(false))
                }
                _ => emit(&piece, Some(self.tok.is_special_id(cur_tok))),
            };
            if !alive {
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
                    if !emit(&cp, Some(self.tok.is_special_id(cid))) {
                        if used_wrap {
                            self.last_tokens.clear();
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
                    self.device_tokens.push(last_injected);
                    last_injected = cid;
                }
                cur_tok = last_injected;
            }

            if emitted >= max || self.engine.pos() + 1 >= max_seq {
                break;
            }
            let raw_next = self
                .engine
                .step_plain(cur_tok)
                .map_err(|e| format!("step_plain: {e}"))?;
            self.device_tokens.push(cur_tok);
            let force_greedy = greedy_answer && !in_think;
            let (next_tok, opened_call) = self.select_token(
                raw_next,
                &sampler,
                &history,
                if in_think { None } else { guide.as_deref_mut() },
                calls_allowed,
                answer_begun,
                force_greedy,
            )?;
            if opened_call {
                guide = None;
            }
            cur_tok = next_tok;
        }

        if let Some(mut w) = wrap
            && !in_think
        {
            wrapped.clear();
            w.finish(&mut wrapped);
            if !wrapped.is_empty() {
                let _ = emit(&wrapped, Some(false));
            }
        }
        if used_wrap {
            self.last_tokens.clear();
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
}
