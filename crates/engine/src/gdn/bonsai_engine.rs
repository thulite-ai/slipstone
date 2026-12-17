//! Full pure-Rust CUDA inference engine for **Ternary-Bonsai-2.5-27B**
//! (`qwen35` hybrid 48× Gated DeltaNet + 16× Output-Gated Full Attention +
//! `blk.64` native `Q4_0` MTP drafter + `PTQ1_0` ternary weights + `FWHT_1024`
//! Hadamard rotations + `Q4_0` KV cache up to `262,144` context).
//!
//! Zero C++, zero `nvcc`, zero Python adapter, `#![forbid(unsafe_code)]`.
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::integer_division,
    clippy::doc_markdown,
    clippy::too_many_lines,
    reason = "model dimensions are validated once at GGUF load; layer math follows qwen35 spec"
)]

use std::fs::File;
use std::path::Path;
use std::rc::Rc;

use super::bonsai_sample::{MAX_TOP_K, SampleParams, pick, uniform, verify_speculative_step};
use super::cuda_bonsai_attn::{
    ARGMAX_STAGE1_BLOCKS, BONSAI_KV_Q4_ROW_BYTES, BonsaiAttnCudaKernels, GdnRecMode,
    TOPK_STAGE1_ELEMS, rope_inv_freq_f64_bytes,
};
use super::cuda_ptq1::{HadamardMode, Ptq1CudaKernels, Q8_Q4_SLOT_BYTES, READ_XOR_THREADS};
use super::cuda_tq1::Tq1CudaKernels;
use super::ptq1::{
    BonsaiConfig, BonsaiGguf, EmbedWeightFormat, GGML_TYPE_F16, GGML_TYPE_PTQ1_0, GGML_TYPE_Q2_K,
    GGML_TYPE_Q3_K, GGML_TYPE_Q4_0, GGML_TYPE_TQ1_0, HadamardSignMode, HeadWeightFormat,
    PTQ1_0_BLOCK_BYTES, QK_PTQ1_0, TrunkLinearFormat, ptq1_0_bytes_for_tq1_0, repack_ptq1_0_pack16,
    repack_q4_0_pack16, repack_tq1_0_to_ptq1_pack16,
};
use crate::Refusal;
use crate::ffi::cuda::{Context, GraphExec, PinnedBytes, Stream};
use crate::inkling2::{DeviceArena, DeviceArenaPlan, DeviceSlice, shape, stage, staged};

/// Maximum tokens processed in one speculative verify pass (`1` target + up to `7` MTP drafts,
/// filling all `N = 8` columns of one `m16n8k32` Tensor Core MMA tile at zero extra trunk compute!).
pub const MAX_DECODE_BATCH: usize = 8;

/// Most tokens one prefill pass takes (the scratch is sized for it). With the
/// `n128` double-buffered PTQ1.0 MMA kernel, two-stage chunkwise WY GDN, full-rate
/// FP16 GQA, and TF32 GDN gates, `B = 256` launches 2 token tiles per row group,
/// allowing `sk = 1` on `gdn_qkv`/`gdn_gate`/`attn_q`, halving split-K reduces and
/// GQA combine traffic, and amortizing per-pass launch overhead across 256 tokens.
pub const MAX_PREFILL_BATCH: usize = 256;

/// The prefill batches come in steps of this many tokens (one tile of the wide
/// Tensor Core kernel); it is also the batch that mops up what a larger one leaves.
pub const PREFILL_STEP: usize = 32;

/// The prefill batch used when none is chosen ([`BonsaiCudaEngine::set_prefill_batch`]).
pub const DEFAULT_PREFILL_BATCH: usize = MAX_PREFILL_BATCH;

/// Where the host stage holds the trunk position, after the token ids.
const STAGE_POS: usize = 4 * MAX_PREFILL_BATCH;
/// Where the host stage holds the MTP head's tokens, and its position.
const STAGE_MTP: usize = STAGE_POS + 64;
const STAGE_MTP_POS: usize = STAGE_MTP + 4 * MAX_DECODE_BATCH;
/// Coalesced pinned readback slots (drafted tokens, argmax ids, target top-k,
/// draft sampler seed/params, and draft top-k probs/ids) so every decode/verify
/// round settles with a single GPU synchronization.
const STAGE_RB_TOK: usize = STAGE_MTP_POS + 32;
const STAGE_RB_AM: usize = STAGE_RB_TOK + 4 * MAX_DECODE_BATCH;
const STAGE_RB_TOPK_V: usize = STAGE_RB_AM + 4 * MAX_DECODE_BATCH;
const STAGE_RB_TOPK_I: usize = STAGE_RB_TOPK_V + 4 * MAX_DECODE_BATCH * MAX_TOP_K;
const STAGE_DRAFT_SEED: usize = STAGE_RB_TOPK_I + 4 * MAX_DECODE_BATCH * MAX_TOP_K;
const STAGE_DRAFT_PARAMS: usize = STAGE_DRAFT_SEED + 8;
const STAGE_RB_DQ_P: usize = STAGE_DRAFT_PARAMS + 16;
const STAGE_RB_DQ_I: usize = STAGE_RB_DQ_P + 4 * MAX_DRAFT_LEN * MAX_TOP_K;
const STAGE_BYTES: usize = STAGE_RB_DQ_I + 4 * MAX_DRAFT_LEN * MAX_TOP_K;

/// Per-kernel launch totals from [`BonsaiCudaEngine::profile_trunk`]: label, calls, milliseconds.
pub type KernelTimes = Vec<(String, usize, f64)>;

/// Split count for `Q4_0` GQA at decode and verify batches (`batch <= 8`). The
/// kernel deals 32-key chunks to splits round-robin by absolute position, so with
/// one split count for every such batch a row's attention is bitwise the same in
/// plain decode and in MTP verify. `4 KV heads * 32 splits = 128` CTAs fits in
/// one 2-CTA/SM wave of FP32-accum `bonsai_gqa_q4_tc_f32` (`140` slots on RTX 5070 Ti).
const GQA_SPLITS_DECODE: usize = 32;

/// Split count for `Q4_0` GQA at medium prefill batches (`9..=128`).
const GQA_SPLITS_PREFILL_128: usize = 16;

/// Split count for `Q4_0` GQA at wide prefill batches (`> 128`), keeping
/// `batch * n_splits <= 2048` (`0` extra `part_o` VRAM and half the combine traffic).
const GQA_SPLITS_PREFILL_256: usize = 8;

/// Maximum prefill batch for `TQ1_0` checkpoints (`256`, matching `PTQ1_0` after
/// bit-exact lossless load-time repacking into `PTQ1_0_PACK16`).
const TQ1_MAX_PREFILL_BATCH: usize = MAX_PREFILL_BATCH;

/// GQA partials held per query head: the larger of the prefill (`128 * 16 == 256 * 8`)
/// and decode (`8 * 32`) needs.
const GQA_PARTIALS_PER_HEAD: usize =
    if MAX_PREFILL_BATCH * GQA_SPLITS_PREFILL_256 > MAX_DECODE_BATCH * GQA_SPLITS_DECODE {
        MAX_PREFILL_BATCH * GQA_SPLITS_PREFILL_256
    } else {
        MAX_DECODE_BATCH * GQA_SPLITS_DECODE
    };

/// Number of draft replay slots stored per GDN layer (`MAX_DECODE_BATCH - 1 = 7`).
const MAX_DRAFT_LEN: usize = MAX_DECODE_BATCH - 1;

/// Source buffer for `h_prev` in a `blk.64` MTP step (enables zero-copy ping-pong across drafts).
#[derive(Clone, Copy)]
enum MtpHSource {
    PendingH,
    MtpHIn,
    MtpHOut,
}

/// Destination buffer for the post-`shared_head_norm` hidden state in a `blk.64` MTP step.
#[derive(Clone, Copy)]
enum MtpHDest {
    MtpHOut,
    MtpHIn,
}

/// Number of rows allocated for `scratch.h_nextn_b`.
///
/// Both `PTQ1_0` and bit-exact repacked `TQ1_0 -> PTQ1_0_PACK16` checkpoints execute
/// `ptq1_0_mma_pack16_add_rmsnorm_b` on layer 63 during wide prefill (`batch <= pb`),
/// so `h_nextn_b` always reserves `pb` rows.
const fn h_nextn_scratch_rows(_has_mtp: bool, _is_tq1: bool, pb: usize) -> usize {
    pb
}

fn upload_raw(
    arena: &mut DeviceArena,
    gguf: &BonsaiGguf,
    f: &mut File,
    name: &str,
    expected_type: u32,
    expected_dims: &[usize],
) -> Result<DeviceSlice<u8>, Refusal> {
    let entry = gguf
        .tensors
        .get(name)
        .ok_or_else(|| shape("bonsai_load", format!("missing tensor {name}")))?;
    if entry.ggml_type != expected_type {
        return Err(shape(
            "bonsai_load",
            format!(
                "tensor {name}: expected ggml_type {expected_type}, got {}",
                entry.ggml_type
            ),
        ));
    }
    if entry.dims != expected_dims {
        return Err(shape(
            "bonsai_load",
            format!(
                "tensor {name}: expected dims {expected_dims:?}, got {:?}",
                entry.dims
            ),
        ));
    }
    let bytes = gguf.read_raw(f, name)?;
    arena.upload(&bytes)
}

/// Read a `PTQ1_0` matrix `[rows, k]` (`dims[0] = k, dims[1] = rows`) from GGUF, repack it
/// into our zero-overhead coalesced 16-row Tensor Core `PACK16` layout, and upload to CUDA.
fn upload_ptq1_pack16(
    arena: &mut DeviceArena,
    gguf: &BonsaiGguf,
    f: &mut File,
    name: &str,
    expected_dims: &[usize],
) -> Result<DeviceSlice<u8>, Refusal> {
    let entry = gguf
        .tensors
        .get(name)
        .ok_or_else(|| shape("bonsai_load", format!("missing PTQ1_0 tensor {name}")))?;
    if entry.ggml_type != GGML_TYPE_PTQ1_0 {
        return Err(shape(
            "bonsai_load",
            format!("expected PTQ1_0 tensor {name}"),
        ));
    }
    if entry.dims != expected_dims {
        return Err(shape(
            "bonsai_load",
            format!(
                "tensor {name}: expected dims {expected_dims:?}, got {:?}",
                entry.dims
            ),
        ));
    }
    let k = *entry
        .dims
        .first()
        .ok_or_else(|| shape("bonsai_load", "missing k dim"))?;
    let rows = *entry
        .dims
        .get(1)
        .ok_or_else(|| shape("bonsai_load", "missing rows dim"))?;
    let raw = gguf.read_raw(f, name)?;
    let packed = repack_ptq1_0_pack16(&raw, rows, k)?;
    arena.upload(&packed)
}

/// Read a `Q4_0` matrix `[rows, k]` (`dims[0] = k, dims[1] = rows`) from GGUF, repack it
/// into our zero-overhead coalesced 16-row Tensor Core `Q4_PACK16` layout, and upload to CUDA.
fn upload_q4_pack16(
    arena: &mut DeviceArena,
    gguf: &BonsaiGguf,
    f: &mut File,
    name: &str,
    expected_dims: &[usize],
) -> Result<DeviceSlice<u8>, Refusal> {
    let entry = gguf
        .tensors
        .get(name)
        .ok_or_else(|| shape("bonsai_load", format!("missing Q4_0 tensor {name}")))?;
    if entry.ggml_type != GGML_TYPE_Q4_0 {
        return Err(shape("bonsai_load", format!("expected Q4_0 tensor {name}")));
    }
    if entry.dims != expected_dims {
        return Err(shape(
            "bonsai_load",
            format!(
                "tensor {name}: expected dims {expected_dims:?}, got {:?}",
                entry.dims
            ),
        ));
    }
    let k = *entry
        .dims
        .first()
        .ok_or_else(|| shape("bonsai_load", "missing k dim"))?;
    let rows = *entry
        .dims
        .get(1)
        .ok_or_else(|| shape("bonsai_load", "missing rows dim"))?;
    let raw = gguf.read_raw(f, name)?;
    let packed = repack_q4_0_pack16(&raw, rows, k)?;
    arena.upload(&packed)
}

/// Native F32 or F16 storage for GDN `ssm_alpha`/`ssm_beta` projections.
enum SsmGateWeights {
    F32 {
        alpha: DeviceSlice<f32>,
        beta: DeviceSlice<f32>,
    },
    F16 {
        alpha: DeviceSlice<u8>,
        beta: DeviceSlice<u8>,
    },
}

fn upload_ssm_gates(
    arena: &mut DeviceArena,
    gguf: &BonsaiGguf,
    f: &mut File,
    alpha_name: &str,
    beta_name: &str,
    expected_dims: &[usize],
) -> Result<SsmGateWeights, Refusal> {
    let a_entry = gguf
        .tensors
        .get(alpha_name)
        .ok_or_else(|| shape("bonsai_load", format!("missing tensor {alpha_name}")))?;
    let b_entry = gguf
        .tensors
        .get(beta_name)
        .ok_or_else(|| shape("bonsai_load", format!("missing tensor {beta_name}")))?;
    if a_entry.dims != expected_dims {
        return Err(shape(
            "bonsai_load",
            format!(
                "tensor {alpha_name}: expected dims {expected_dims:?}, got {:?}",
                a_entry.dims
            ),
        ));
    }
    if b_entry.dims != expected_dims {
        return Err(shape(
            "bonsai_load",
            format!(
                "tensor {beta_name}: expected dims {expected_dims:?}, got {:?}",
                b_entry.dims
            ),
        ));
    }
    if a_entry.ggml_type == GGML_TYPE_F16 && b_entry.ggml_type == GGML_TYPE_F16 {
        Ok(SsmGateWeights::F16 {
            alpha: upload_raw(arena, gguf, f, alpha_name, GGML_TYPE_F16, expected_dims)?,
            beta: upload_raw(arena, gguf, f, beta_name, GGML_TYPE_F16, expected_dims)?,
        })
    } else {
        Ok(SsmGateWeights::F32 {
            alpha: arena.upload(&gguf.read_f32_or_f16(f, alpha_name)?)?,
            beta: arena.upload(&gguf.read_f32_or_f16(f, beta_name)?)?,
        })
    }
}

fn upload_trunk_linear(
    arena: &mut DeviceArena,
    gguf: &BonsaiGguf,
    f: &mut File,
    name: &str,
    fmt: TrunkLinearFormat,
    expected_dims: &[usize],
) -> Result<DeviceSlice<u8>, Refusal> {
    match fmt {
        TrunkLinearFormat::Ptq1_0 => upload_ptq1_pack16(arena, gguf, f, name, expected_dims),
        TrunkLinearFormat::Tq1_0 => {
            let entry = gguf
                .tensors
                .get(name)
                .ok_or_else(|| shape("bonsai_load", format!("missing TQ1_0 tensor {name}")))?;
            if entry.ggml_type != GGML_TYPE_TQ1_0 {
                return Err(shape(
                    "bonsai_load",
                    format!("expected TQ1_0 tensor {name}"),
                ));
            }
            if entry.dims != expected_dims {
                return Err(shape(
                    "bonsai_load",
                    format!(
                        "tensor {name}: expected dims {expected_dims:?}, got {:?}",
                        entry.dims
                    ),
                ));
            }
            let k = *entry
                .dims
                .first()
                .ok_or_else(|| shape("bonsai_load", "missing k dim"))?;
            let rows = *entry
                .dims
                .get(1)
                .ok_or_else(|| shape("bonsai_load", "missing rows dim"))?;
            let raw = gguf.read_raw(f, name)?;
            let packed = repack_tq1_0_to_ptq1_pack16(&raw, rows, k)?;
            arena.upload(&packed)
        }
    }
}

fn upload_f32(
    arena: &mut DeviceArena,
    gguf: &BonsaiGguf,
    f: &mut File,
    name: &str,
    expected_dims: &[usize],
) -> Result<DeviceSlice<f32>, Refusal> {
    let entry = gguf
        .tensors
        .get(name)
        .ok_or_else(|| shape("bonsai_load", format!("missing tensor {name}")))?;
    if entry.dims != expected_dims {
        return Err(shape(
            "bonsai_load",
            format!(
                "tensor {name}: expected dims {expected_dims:?}, got {:?}",
                entry.dims
            ),
        ));
    }
    let vals = gguf.read_f32_or_f16(f, name)?;
    arena.upload(&vals)
}

fn reserve_tensor(
    plan: &mut DeviceArenaPlan,
    gguf: &BonsaiGguf,
    name: &str,
    promote_f16_to_f32: bool,
) -> Result<(), Refusal> {
    let entry = gguf
        .tensors
        .get(name)
        .ok_or_else(|| shape("bonsai_load", format!("missing tensor {name}")))?;
    let bytes = if promote_f16_to_f32 && entry.ggml_type == GGML_TYPE_F16 {
        entry.byte_len.checked_mul(2).ok_or(Refusal::Size)?
    } else if entry.ggml_type == GGML_TYPE_TQ1_0
        && let [cols, rows] = entry.dims.as_slice()
    {
        ptq1_0_bytes_for_tq1_0(*rows, *cols)?
    } else {
        entry.byte_len
    };
    plan.reserve(bytes)
}

/// Device weights for one Gated DeltaNet trunk layer (48 layers in Bonsai 2.5 27B).
struct GdnLayerWeights {
    attn_norm: DeviceSlice<f32>,
    attn_qkv: DeviceSlice<u8>,  // PTQ1_0 or TQ1_0 [10240, 5120]
    attn_gate: DeviceSlice<u8>, // PTQ1_0 or TQ1_0 [6144, 5120]
    ssm_gates: SsmGateWeights,  // F32 or F16 [48, 5120]
    ssm_a: DeviceSlice<f32>,    // F32 [48]
    ssm_dt_bias: DeviceSlice<f32>,
    ssm_conv1d: DeviceSlice<f32>, // F32 [10240, 4]
    ssm_norm: DeviceSlice<f32>,   // F32 [128]
    ssm_out: DeviceSlice<u8>,     // PTQ1_0 [5120, 6144]
    post_attn_norm: DeviceSlice<f32>,
    ffn_gate: DeviceSlice<u8>, // PTQ1_0 [17408, 5120]
    ffn_up: DeviceSlice<u8>,   // PTQ1_0 [17408, 5120]
    ffn_down: DeviceSlice<u8>, // PTQ1_0 [5120, 17408]
}

/// Device weights for one Output-Gated Full Attention trunk layer (16 layers in Bonsai 2.5 27B).
struct FullAttnLayerWeights {
    attn_norm: DeviceSlice<f32>,
    attn_q: DeviceSlice<u8>,       // PTQ1_0 [12288, 5120]
    attn_k: DeviceSlice<u8>,       // PTQ1_0 [1024, 5120]
    attn_v: DeviceSlice<u8>,       // PTQ1_0 [1024, 5120]
    attn_q_norm: DeviceSlice<f32>, // F32 [256]
    attn_k_norm: DeviceSlice<f32>, // F32 [256]
    attn_output: DeviceSlice<u8>,  // PTQ1_0 [5120, 6144]
    post_attn_norm: DeviceSlice<f32>,
    ffn_gate: DeviceSlice<u8>, // PTQ1_0 [17408, 5120]
    ffn_up: DeviceSlice<u8>,   // PTQ1_0 [17408, 5120]
    ffn_down: DeviceSlice<u8>, // PTQ1_0 [5120, 17408]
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
    fn attn_norm(&self) -> &DeviceSlice<f32> {
        match self {
            Self::Gdn { w, .. } => &w.attn_norm,
            Self::FullAttn { w, .. } => &w.attn_norm,
        }
    }
}

/// Device weights for the native `blk.64` `Q4_0` Multi-Token Prediction head.
struct MtpWeights {
    enorm: DeviceSlice<f32>,
    hnorm: DeviceSlice<f32>,
    eh_proj: DeviceSlice<u8>, // Q4_0 [5120, 10240]
    attn_norm: DeviceSlice<f32>,
    attn_q: DeviceSlice<u8>,       // Q4_0 [12288, 5120]
    attn_k: DeviceSlice<u8>,       // Q4_0 [1024, 5120]
    attn_v: DeviceSlice<u8>,       // Q4_0 [1024, 5120]
    attn_q_norm: DeviceSlice<f32>, // F32 [256]
    attn_k_norm: DeviceSlice<f32>, // F32 [256]
    attn_output: DeviceSlice<u8>,  // Q4_0 [5120, 6144]
    post_attn_norm: DeviceSlice<f32>,
    ffn_gate: DeviceSlice<u8>, // Q4_0 [17408, 5120]
    ffn_up: DeviceSlice<u8>,   // Q4_0 [17408, 5120]
    ffn_down: DeviceSlice<u8>, // Q4_0 [5120, 17408]
    shared_head_norm: DeviceSlice<f32>,
}

/// Live ping-pong recurrent state + speculative replay buffers for one GDN layer.
struct GdnLayerState {
    /// Ping-pong pair of causal conv histories `[keep=3, conv_c=10240]`.
    /// `conv_hist[gdn_bank]` holds the live committed state; during speculative
    /// verify (`PingPong`), the kernel reads `conv_hist[gdn_bank]` and writes
    /// `conv_hist[gdn_bank ^ 1]` without overwriting the live bank.
    conv_hist: [DeviceSlice<f32>; 2],
    /// Ping-pong pair of GDN recurrent states `[nv=48, 128, 128]`.
    ssm_state: [DeviceSlice<f32>; 2],
    /// Saved post-GEMV inputs for ALL `MAX_DECODE_BATCH` verify slots (`0..=MAX_DRAFT_LEN`)
    /// so partial MTP acceptance or `rewind_round` replays `1 + n_accept` microsecond GDN
    /// steps from the untouched pre-round bank with zero `PTQ1_0` GEMVs and zero snapshot
    /// writes during verify.
    replay_qkv: DeviceSlice<f32>, // [MAX_DECODE_BATCH, 10240]
    replay_decay: DeviceSlice<f32>, // [MAX_DECODE_BATCH, 48]
    replay_beta: DeviceSlice<f32>,  // [MAX_DECODE_BATCH, 48]
}

/// `Q4_0` KV cache for one full-attention layer (`[n_kv_heads=4, max_seq, 144 B]`).
struct Q4KvLayer {
    k: DeviceSlice<u8>,
    v: DeviceSlice<u8>,
}

/// Reusable activation scratch buffers on GPU (allocated once at engine load).
struct Scratch {
    tok_ids: DeviceSlice<u32>,     // [MAX_DECODE_BATCH]
    pos_dev: DeviceSlice<u32>,     // [1] GPU cursor for CUDA-graph-captured trunk RoPE/KV/GQA
    mtp_pos_dev: DeviceSlice<u32>, // [1] GPU cursor for CUDA-graph-captured blk.64 MTP RoPE/KV/GQA
    h: DeviceSlice<f32>,           // [MAX_DECODE_BATCH, 5120]
    norm_x: DeviceSlice<f32>,      // [MAX_DECODE_BATCH, 5120]
    rot_x: DeviceSlice<f32>,       // [MAX_PREFILL_BATCH, 17408] for TQ1_0/Q3_K (1 float on PTQ1_0)
    x_q8: DeviceSlice<u8>, // [(17408/128) * (MAX_PREFILL_BATCH/8) * 1152] Q8_PTQ by tile of 8 tokens
    x_q4: DeviceSlice<u8>, // [(17408/32) * MAX_PREFILL_BATCH * 36] s8 activations for the Q4_0 MTP head
    split_buf: DeviceSlice<f32>, // [4 * 128 * 10240] deterministic Split-K MMA scratch (20 MiB)
    g5_sync: DeviceSlice<u32>, // [MAX_DECODE_BATCH * 16] monotone cross-CTA sync (512 B)
    proj_out: DeviceSlice<f32>, // [MAX_PREFILL_BATCH, 5120]
    // GDN batched zero-copy scratch
    gdn_qkv_b: DeviceSlice<f32>,    // [MAX_PREFILL_BATCH, 10240]
    gdn_conv_b: DeviceSlice<f32>,   // [MAX_PREFILL_BATCH, 10240]
    gdn_q_norm_b: DeviceSlice<f32>, // [MAX_PREFILL_BATCH, 2048]
    gdn_k_norm_b: DeviceSlice<f32>, // [MAX_PREFILL_BATCH, 2048]
    gdn_z_b: DeviceSlice<f32>,      // [MAX_PREFILL_BATCH, 6144]
    gdn_decay_b: DeviceSlice<f32>,  // [MAX_PREFILL_BATCH, 48]
    gdn_beta_b: DeviceSlice<f32>,   // [MAX_PREFILL_BATCH, 48]
    gdn_y_b: DeviceSlice<f32>,      // [MAX_PREFILL_BATCH, 6144]
    // Full-attn scratch
    q_full_b: DeviceSlice<f32>,      // [MAX_DECODE_BATCH, 12288]
    q_b: DeviceSlice<f32>,           // [MAX_DECODE_BATCH, 6144]
    gate_b: DeviceSlice<f32>,        // [MAX_DECODE_BATCH, 6144]
    k_raw_b: DeviceSlice<f32>,       // [MAX_DECODE_BATCH, 1024]
    v_raw_b: DeviceSlice<f32>,       // [MAX_DECODE_BATCH, 1024]
    part_m: DeviceSlice<f32>,        // [24 * GQA_PARTIALS_PER_HEAD]
    part_l: DeviceSlice<f32>,        // [24 * GQA_PARTIALS_PER_HEAD]
    part_o: DeviceSlice<f32>,        // [24 * GQA_PARTIALS_PER_HEAD * 256]
    attn_out_6144: DeviceSlice<f32>, // [16, 6144] (only used for GQA batch < 16 & blk.64 MTP)
    // FFN scratch
    ffn_gate_b: DeviceSlice<f32>, // [MAX_DECODE_BATCH, 17408]
    ffn_up_b: DeviceSlice<f32>,   // [MAX_DECODE_BATCH, 17408]
    ffn_mid_b: DeviceSlice<f32>,  // [MAX_DECODE_BATCH, 17408]
    // Output + MTP scratch
    h_nextn_b: DeviceSlice<f32>,        // [MAX_DECODE_BATCH, 5120]
    pending_h: DeviceSlice<f32>,        // [5120] last committed trunk h_nextn
    mtp_tok: DeviceSlice<u32>,          // [1]
    mtp_embd: DeviceSlice<f32>,         // [MAX_PREFILL_BATCH, 5120]
    mtp_h_in: DeviceSlice<f32>,         // [MAX_PREFILL_BATCH, 5120]
    mtp_h: DeviceSlice<f32>,            // [MAX_PREFILL_BATCH, 5120]
    mtp_h_out: DeviceSlice<f32>,        // [5120]
    logits_b: DeviceSlice<f32>,         // [MAX_DECODE_BATCH, vocab]
    am_val: DeviceSlice<f32>,           // [MAX_DECODE_BATCH * ARGMAX_STAGE1_BLOCKS]
    am_idx: DeviceSlice<u32>,           // [MAX_DECODE_BATCH * ARGMAX_STAGE1_BLOCKS]
    am_out: DeviceSlice<u32>,           // [MAX_DECODE_BATCH]
    topk_val: DeviceSlice<f32>,         // [MAX_DECODE_BATCH * MAX_TOP_K] each row's largest logits
    topk_id: DeviceSlice<u32>,          // [MAX_DECODE_BATCH * MAX_TOP_K] and their token ids
    draft_seed_dev: DeviceSlice<u32>,   // [2] little-endian u64 seed for graph-captured draft draw
    draft_params_dev: DeviceSlice<f32>, // [4] [temp, top_p, min_p.ln(), min_p]
    draft_q_prob: DeviceSlice<f32>,     // [MAX_DRAFT_LEN * MAX_TOP_K] exact normalized draft Q
    draft_q_id: DeviceSlice<u32>,       // [MAX_DRAFT_LEN * MAX_TOP_K] mapped vocab ids for Q
}

/// The captured graphs that end in the output head. What follows the head (an
/// argmax alone, or the listing of each row's largest logits for a draw) is
/// part of the graph, so each way of choosing tokens holds its own.
#[derive(Default)]
struct HeadGraphs {
    decode_b1: [Option<GraphExec>; 2],
    verify_b4: [Option<GraphExec>; 2],
    mtp_draft_verify: [[Option<GraphExec>; MAX_DRAFT_LEN]; 2],
}

/// Committed KV rows `start..end` of the 16 attention layers and the `blk.64` MTP
/// layer, in page-locked host memory. A row depends only on the tokens up to its
/// position, so snapshots whose prompts share a prefix share its runs.
#[derive(Debug)]
struct KvRun {
    start: usize,
    end: usize,
    bytes: PinnedBytes,
}

/// A prefix the engine can return to: the recurrent state at position `pos` (all
/// 48 GDN states and the pending hidden row, about 157 MiB) and the KV rows below
/// it, both in page-locked host memory. The rows are held as shared runs and may
/// be left out ([`BonsaiCudaEngine::snapshot_prefix`]): the device keeps a
/// prompt's rows until another prompt overwrites them, so a snapshot without rows
/// still restores while the device rows below `pos` are that prefix's.
#[derive(Debug)]
pub struct BonsaiPrefixSnapshot {
    pos: usize,
    state: PinnedBytes,
    runs: Vec<Rc<KvRun>>,
}

impl BonsaiPrefixSnapshot {
    /// Sequence position of the snapshot (number of committed tokens).
    #[must_use]
    pub const fn pos(&self) -> usize {
        self.pos
    }

    /// KV rows `0..rows_end` are held on the host.
    #[must_use]
    pub fn rows_end(&self) -> usize {
        self.runs.last().map_or(0, |r| r.end)
    }

    /// Whether [`BonsaiCudaEngine::restore_prefix`] can restore it when the device
    /// rows `0..device_valid` are already this prefix's.
    #[must_use]
    pub fn restorable(&self, device_valid: usize) -> bool {
        device_valid >= self.pos || self.rows_end() >= self.pos
    }

    /// Page-locked bytes of the state block.
    #[must_use]
    pub fn state_bytes(&self) -> usize {
        self.state.bytes()
    }

    /// Each row run as (an identity shared snapshots agree on, its page-locked
    /// bytes): a holder of several snapshots counts a shared run once.
    pub fn row_runs(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.runs
            .iter()
            .map(|r| (Rc::as_ptr(r).addr(), r.bytes.bytes()))
    }

    /// Give up the row runs, keeping the state (a holder over its memory budget).
    pub fn drop_rows(&mut self) {
        self.runs.clear();
    }

    /// The state block, for the next snapshot to reuse (page-locking is slow).
    #[must_use]
    pub fn into_state_block(self) -> PinnedBytes {
        self.state
    }
}

/// Speculative MTP verification statistics for one call or session.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MtpStats {
    /// Number of speculative verify rounds executed.
    pub rounds: usize,
    /// Total draft tokens proposed by `blk.64`.
    pub drafted: usize,
    /// Total draft tokens accepted losslessly by the 64-layer trunk.
    pub accepted: usize,
    /// Total output tokens emitted (`accepted + rounds`).
    pub emitted: usize,
}

/// Rows of the MTP drafts' own output head ([`DraftHead`]). A draft's output
/// head costs what its rows take to read, and the whole vocabulary's is 278 MB:
/// about four tenths of a draft step. This many rows are 37 MB.
const DRAFT_HEAD_ROWS: usize = 32_768;

/// Which token each row of the drafts' output head holds: the tokens seen most
/// lately. It starts as the first [`DRAFT_HEAD_ROWS`] of the vocabulary and takes
/// each token it lacks in place of the one unused longest.
#[derive(Debug)]
pub(crate) struct DraftRows {
    /// Token to row, `u32::MAX` when it has none.
    pub(crate) row_of: Vec<u32>,
    /// Row to token.
    pub(crate) tok_of: Vec<u32>,
    /// Row to the clock of its last use, 0 when never.
    used: Vec<u64>,
    clock: u64,
}

impl DraftRows {
    pub(crate) fn new(vocab: usize, rows: usize) -> Self {
        let rows = rows.min(vocab);
        let mut row_of = vec![u32::MAX; vocab];
        let mut tok_of = Vec::with_capacity(rows);
        for (tok, slot) in row_of.iter_mut().enumerate().take(rows) {
            let id = u32::try_from(tok).unwrap_or(u32::MAX);
            *slot = id;
            tok_of.push(id);
        }
        Self {
            row_of,
            tok_of,
            used: vec![0; rows],
            clock: 0,
        }
    }

    /// Mark `tok` used. When it had no row, it takes the row unused longest (the
    /// last of them when several tie) and that row is returned for a rewrite.
    pub(crate) fn touch(&mut self, tok: u32) -> Option<usize> {
        let slot = self.row_of.get_mut(usize::try_from(tok).ok()?)?;
        self.clock += 1;
        if let Some(used) = usize::try_from(*slot)
            .ok()
            .and_then(|r| self.used.get_mut(r))
        {
            *used = self.clock;
            return None;
        }
        let oldest = *self.used.iter().min()?;
        let row = self.used.iter().rposition(|&u| u == oldest)?;
        *slot = u32::try_from(row).ok()?;
        let old = core::mem::replace(self.tok_of.get_mut(row)?, tok);
        if let Some(gone) = usize::try_from(old)
            .ok()
            .and_then(|t| self.row_of.get_mut(t))
        {
            *gone = u32::MAX;
        }
        *self.used.get_mut(row)? = self.clock;
        Some(row)
    }
}

/// The MTP drafts' own output head: `output.weight` rows for the tokens seen
/// lately instead of the whole vocabulary. A draft is only a guess the trunk
/// checks against the full head, so a token missing here costs a refused draft
/// and never a wrong token; it gets a row as soon as the model produces it.
struct DraftHead {
    /// `PTQ1_0` `PACK16` rows `[DRAFT_HEAD_ROWS, hidden]`.
    w: DeviceSlice<u8>,
    /// Row to token id, for the device.
    ids: DeviceSlice<u32>,
    logits: DeviceSlice<f32>,
    /// Page-locked host copy of `w`, then of `ids`: a changed group of 16 rows is
    /// written here and queued from here.
    stage: PinnedBytes,
    /// `output.weight` as the GGUF holds it, row-major.
    raw: Vec<u8>,
    row_bytes: usize,
    k: usize,
    rows: DraftRows,
}

impl core::fmt::Debug for DraftHead {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "DraftHead({} rows)", self.rows.tok_of.len())
    }
}

/// Chooses each MTP round's draft count from the rounds before it.
///
/// It keeps, for each place in the draft chain, a running estimate of how often
/// that draft is accepted once the ones before it were, and picks the count with
/// the most expected tokens for the round's time. A draft costs a fixed part of a
/// round whether it is accepted or not, so a longer chain pays only while the
/// whole chain is likely to hold. What it picks changes speed alone: every draft
/// is still checked by the trunk.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DraftPolicy {
    /// Chance that draft `i + 1` is accepted when drafts `1..=i` were.
    accept: [f32; MAX_DRAFT_LEN],
}

impl DraftPolicy {
    /// Where every estimate starts, and where one drifts back to while its place
    /// in the chain goes untried.
    const PRIOR: f32 = 0.8;
    /// Weight of one round in an estimate.
    const STEP: f32 = 1.0 / 16.0;
    /// One more draft's share of a round with none: its `blk.64` step (~0.45 ms),
    /// its draft head and its row of the verify pass (~0.07 ms), against the
    /// trunk pass (~10.0 ms on RTX 5070 Ti with fused `blk.64` + 2-stage top-k).
    const DRAFT_COST: f32 = 0.052;
    /// The rollback's share of a round, paid when a draft is refused (~0.37 ms
    /// ping-pong GDN replay against ~10.0 ms).
    const ROLLBACK_COST: f32 = 0.037;

    /// The draft count, `1..=max`, with the most expected tokens per round time.
    #[must_use]
    pub fn pick(&self, max: usize) -> usize {
        let mut best = (1_usize, 0.0_f32);
        let mut chain = 1.0_f32;
        let mut tokens = 1.0_f32;
        for (i, &q) in self.accept.iter().enumerate().take(max.max(1)) {
            let k = i + 1;
            chain *= q;
            tokens += chain;
            #[allow(clippy::cast_precision_loss, reason = "k is at most MAX_DRAFT_LEN")]
            let time = 1.0 + Self::DRAFT_COST * k as f32 + Self::ROLLBACK_COST * (1.0 - chain);
            let rate = tokens / time;
            if rate > best.1 {
                best = (k, rate);
            }
        }
        best.0
    }

    /// Learn from a round that proposed `drafted` and had `accepted` of them taken.
    pub fn observe(&mut self, drafted: usize, accepted: usize) {
        for (i, q) in self.accept.iter_mut().enumerate() {
            if i < accepted {
                *q += Self::STEP * (1.0 - *q);
            } else if i == accepted && i < drafted {
                *q -= Self::STEP * *q;
            } else {
                *q += Self::STEP / 8.0 * (Self::PRIOR - *q);
            }
        }
    }
}

impl Default for DraftPolicy {
    fn default() -> Self {
        Self {
            accept: [Self::PRIOR; MAX_DRAFT_LEN],
        }
    }
}

/// Lab timing of MTP rounds, filled while [`BonsaiCudaEngine::round_timing`] is `Some`.
/// Each phase is closed with a stream synchronize, so it slows the rounds a little.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MtpRoundTiming {
    /// Rounds timed.
    pub rounds: usize,
    /// Rounds that rolled GDN state back (not every draft accepted).
    pub rollbacks: usize,
    /// Rounds that refreshed the MTP KV for accepted drafts.
    pub kv_accepts: usize,
    /// Drafts plus trunk verify (one graph) and the token read-back, milliseconds.
    pub draft_verify_ms: f64,
    /// GDN rollback and replay, milliseconds.
    pub rollback_ms: f64,
    /// MTP KV refresh for accepted drafts and the pending-state copy, milliseconds.
    pub kv_accept_ms: f64,
}

struct CudaLoraPairGpu {
    layer: usize,
    target: crate::lora::LoraTarget,
    rank: usize,
    in_dim: usize,
    out_dim: usize,
    scale: f32,
    a: DeviceSlice<f32>,
    b: DeviceSlice<f32>,
}

struct CudaLoraGpu {
    digest: [u8; 32],
    pairs: Vec<CudaLoraPairGpu>,
    scratch_h: DeviceSlice<f32>,
}

impl CudaLoraGpu {
    fn find(&self, layer: usize, target: crate::lora::LoraTarget) -> Option<&CudaLoraPairGpu> {
        self.pairs
            .binary_search_by_key(&(layer, target), |p| (p.layer, p.target))
            .ok()
            .and_then(|idx| self.pairs.get(idx))
    }

    fn has(&self, layer: usize, target: crate::lora::LoraTarget) -> bool {
        self.find(layer, target).is_some()
    }

    fn zeroize(&self) {
        for p in &self.pairs {
            let _ = p.a.zero_all_words();
            let _ = p.b.zero_all_words();
        }
        let _ = self.scratch_h.zero_all_words();
    }
}

/// Pure-Rust CUDA engine for `Ternary-Bonsai-2.5-27B` and `TQ1_0` `qwen35` models.
#[allow(
    clippy::struct_excessive_bools,
    reason = "independent runtime switches and per-section Hadamard rotation flags"
)]
pub struct BonsaiCudaEngine {
    /// The context the buffers live in (page-locked blocks for prefix snapshots).
    ctx: Context,
    cfg: BonsaiConfig,
    model_fingerprint: [u8; 32],
    max_seq: usize,
    pos: usize,
    ptq1: Ptq1CudaKernels,
    tq1: Option<Tq1CudaKernels>,
    attn: BonsaiAttnCudaKernels,
    trunk_format: TrunkLinearFormat,
    embed_format: EmbedWeightFormat,
    head_format: HeadWeightFormat,
    embed_inverse_rotated: bool,
    trunk_rotated: bool,
    head_rotated: bool,
    // Global weights & tables
    token_embd: DeviceSlice<u8>,   // PTQ1_0 or Q2_K [vocab, 5120]
    output_norm: DeviceSlice<f32>, // F32 [5120]
    output_w: DeviceSlice<u8>,     // PTQ1_0 or Q3_K [vocab, 5120]
    signs_5120: DeviceSlice<f32>,
    signs_6144: DeviceSlice<f32>,
    signs_17408: DeviceSlice<f32>,
    inv_freq_f64: DeviceSlice<u8>, // 32 * f64
    // Trunk + optional MTP layers
    layers: Vec<TrunkLayer>,
    mtp: Option<MtpWeights>,
    // States
    gdn_states: Vec<GdnLayerState>,
    /// Active ping-pong bank (`0` or `1`) holding committed `conv_hist` & `ssm_state`.
    gdn_bank: usize,
    attn_kv: Vec<Q4KvLayer>,
    mtp_kv: Option<Q4KvLayer>,
    mtp_pos: usize,
    scratch: Scratch,
    /// Pinned host staging buffer (64 bytes) for stream-ordered async uploads of
    /// `tok_ids`/`pos_dev` and `mtp_tok`/`mtp_pos_dev` onto `stream` (prevents
    /// default-stream `cuMemcpyHtoD` from racing `STREAM_NON_BLOCKING` graphs).
    host_stage: PinnedBytes,
    /// Reusable CUDA graphs captured lazily on first invocation of each shape.
    /// The head graphs for the way tokens are chosen now (`top_k`).
    head: HeadGraphs,
    /// Those of the other way last in use, kept for the switch back (a request
    /// may draw its thinking and take its answer by argmax).
    head_idle: HeadGraphs,
    /// Largest logits listed a row after the head: `0` takes the argmax alone.
    top_k: usize,
    /// The `top_k` that `head_idle` was captured for.
    top_k_idle: usize,
    /// Sampling in force: the chain's settings and the request's seed.
    sampler: Option<(SampleParams, u64)>,
    /// When `true` (and `sampler` is `Some`), draw MTP drafts from a calibrated
    /// open-support proposal `Q` (`0.80 * temp`, `top_p = 1.0`, `min_p = 0.0`) and
    /// verify with exact lossless Leviathan/Chen rejection/residual sampling.
    /// When `false` (default), propose greedy argmax drafts and match `step_plain`
    /// token for token at every position.
    sampled_draft: bool,
    /// The row of the last head pass that the token last handed out came from.
    last_row: usize,
    /// The draft round just made, while it can still be taken back
    /// ([`Self::rewind_round`]): its input token's position and the drafts it kept.
    last_round: Option<(usize, usize)>,
    graph_mtp_kv_accept: [Option<GraphExec>; MAX_DRAFT_LEN],
    graph_prefill_b4: [Option<GraphExec>; 2],
    /// Prefill graphs by `(gdn_bank, batch)`: entry `i` is for `(i + 1) * PREFILL_STEP` tokens.
    graph_prefill_wide: [Vec<Option<GraphExec>>; 2],
    /// The prefill batch in use (a multiple of [`PREFILL_STEP`]).
    prefill_batch: usize,
    /// Maximum prefill batch supported by this engine's scratch buffers (`256` for `PTQ1_0`, `64` for `TQ1_0`).
    max_prefill_batch: usize,
    graph_mtp_draft: Option<GraphExec>,
    graph_mtp_kv: Option<GraphExec>,
    graph_mtp_kv_wide: Vec<Option<GraphExec>>,
    graph_rollback: [[Option<GraphExec>; MAX_DRAFT_LEN]; 2],
    /// Total VRAM allocated by weights + caches + scratch (bytes).
    vram_bytes: usize,
    /// Cumulative MTP statistics since engine load (preserved across [`Self::reset`]
    /// so server telemetry stays cumulative across cold turns; call
    /// [`Self::reset_mtp_stats`] to zero explicitly).
    pub mtp_stats: MtpStats,
    /// Lab timing of MTP rounds; `None` (the default) measures nothing.
    pub round_timing: Option<MtpRoundTiming>,
    /// Lab record of MTP rounds, (drafts proposed, drafts accepted) each; `None`
    /// (the default) records nothing.
    pub round_log: Option<Vec<(u8, u8)>>,
    /// The draft counts [`Self::step_mtp_auto`] picks.
    draft_policy: DraftPolicy,
    draft_head: Option<DraftHead>,
    /// Optional hot-swapped LoRA adapter bound onto device VRAM without mutating base weights.
    active_lora: Option<CudaLoraGpu>,
    /// `SamePath` / `Vosti` deterministic single-token prefill invariance mode.
    deterministic: bool,
}

impl core::fmt::Debug for BonsaiCudaEngine {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("BonsaiCudaEngine")
            .field("max_seq", &self.max_seq)
            .field("pos", &self.pos)
            .field("vram_bytes", &self.vram_bytes)
            .field("mtp_stats", &self.mtp_stats)
            .finish_non_exhaustive()
    }
}

impl BonsaiCudaEngine {
    /// Load `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` directly onto CUDA with a
    /// `Q4_0` KV cache sized for `max_seq` tokens (up to `262,144`).
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] on GGUF validation error, OOM, or CUDA load failure.
    pub fn load(ctx: &Context, gguf_path: &Path, max_seq: usize) -> Result<Self, Refusal> {
        let (gguf, mut f, gguf_stamp) = BonsaiGguf::open_with_file(gguf_path)?;
        let cfg = gguf.cfg.clone();
        if max_seq == 0 || max_seq > cfg.context_length {
            return Err(shape(
                "bonsai_load",
                "max_seq must be in 1..=context_length",
            ));
        }
        if cfg.hidden != 5120
            || cfg.ffn_dim != 17408
            || cfg.num_q_heads != 24
            || cfg.num_kv_heads != 4
            || cfg.head_dim != 256
            || cfg.ssm_group_count != 16
            || cfg.ssm_time_step_rank != 48
            || cfg.ssm_state_size != 128
            || cfg.ssm_conv_kernel != 4
            || cfg.ssm_inner_size != 6144
        {
            return Err(shape(
                "bonsai_load",
                "unexpected Bonsai 2.5 architecture dimensions",
            ));
        }

        let (_, before_bytes) = ctx.live_allocations();
        let trunk_format = gguf.trunk_linear_format()?;
        let embed_format = gguf.embed_weight_format()?;
        let head_format = gguf.head_weight_format()?;
        let ptq1 = Ptq1CudaKernels::load(ctx)?;
        let need_tq1 = trunk_format == TrunkLinearFormat::Tq1_0
            || embed_format == EmbedWeightFormat::Q2K
            || head_format == HeadWeightFormat::Q3K
            || cfg.hadamard_sign_mode != HadamardSignMode::Explicit
            || gguf.tensors.values().any(|t| t.ggml_type == GGML_TYPE_F16);
        let tq1 = if need_tq1 {
            Some(Tq1CudaKernels::load(ctx)?)
        } else {
            None
        };
        let attn = BonsaiAttnCudaKernels::load(ctx)?;

        if cfg.mtp_layers > 0 && head_format != HeadWeightFormat::Ptq1_0 {
            return Err(shape(
                "bonsai_load",
                "MTP draft head currently requires PTQ1_0 output.weight",
            ));
        }
        if trunk_format == TrunkLinearFormat::Ptq1_0
            && (embed_format != EmbedWeightFormat::Ptq1_0
                || head_format != HeadWeightFormat::Ptq1_0
                || cfg.hadamard_sign_mode != HadamardSignMode::Explicit)
        {
            return Err(shape(
                "bonsai_load",
                "PTQ1_0 trunk requires PTQ1_0 embed/head and explicit pre-Hadamard signs",
            ));
        }

        let embed_inverse_rotated = cfg.inverse_weights.contains("token_embd.weight");
        let head_rotated = cfg.rotated_weights.contains("output.weight");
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
                "bonsai_load",
                "mixed rotated/unrotated trunk linear projections are unsupported",
            ));
        };

        let keep = cfg.ssm_conv_kernel - 1;
        let conv_c = 2 * cfg.ssm_group_count * cfg.ssm_state_size + cfg.ssm_inner_size; // 10240
        let kv_layer_bytes = cfg
            .num_kv_heads
            .checked_mul(max_seq)
            .and_then(|n| n.checked_mul(BONSAI_KV_Q4_ROW_BYTES))
            .ok_or(Refusal::Size)?;
        let ssm_len = cfg.ssm_time_step_rank * cfg.ssm_state_size * cfg.ssm_state_size;
        let has_mtp = cfg.mtp_layers > 0;
        let is_tq1 = trunk_format == TrunkLinearFormat::Tq1_0;
        let pb = if is_tq1 {
            TQ1_MAX_PREFILL_BATCH
        } else {
            MAX_PREFILL_BATCH
        };
        let gqa_partials_per_head = GQA_PARTIALS_PER_HEAD;
        let inv_freq_bytes = rope_inv_freq_f64_bytes(cfg.rope_dim, f64::from(cfg.rope_freq_base));

        // Plan exact 256-byte-aligned VRAM slabs (<= 1 GiB each) across all weights,
        // GDN states, KV cache, and scratch so NVIDIA's 2 MiB `cuMemAlloc_v2` page
        // granularity does not waste ~440 MiB across ~1,000 individual allocations.
        let mut plan = DeviceArenaPlan::new(1024 * 1024 * 1024);
        reserve_tensor(&mut plan, &gguf, "token_embd.weight", false)?;
        reserve_tensor(&mut plan, &gguf, "output_norm.weight", true)?;
        reserve_tensor(&mut plan, &gguf, "output.weight", false)?;
        if head_format == HeadWeightFormat::Ptq1_0 && has_mtp {
            let head_row_bytes = cfg.hidden / QK_PTQ1_0 * PTQ1_0_BLOCK_BYTES;
            plan.reserve(DRAFT_HEAD_ROWS * head_row_bytes)?;
            plan.reserve_elems::<u32>(DRAFT_HEAD_ROWS)?;
            plan.reserve_elems::<f32>(DRAFT_HEAD_ROWS)?;
        }
        plan.reserve_elems::<f32>(5120)?;
        plan.reserve_elems::<f32>(6144)?;
        plan.reserve_elems::<f32>(17408)?;
        plan.reserve(inv_freq_bytes.len())?;
        for il in 0..cfg.trunk_layers {
            let is_full = (il + 1).is_multiple_of(cfg.full_attn_interval);
            let p = format!("blk.{il}");
            if is_full {
                reserve_tensor(&mut plan, &gguf, &format!("{p}.attn_norm.weight"), true)?;
                reserve_tensor(&mut plan, &gguf, &format!("{p}.attn_q.weight"), false)?;
                reserve_tensor(&mut plan, &gguf, &format!("{p}.attn_k.weight"), false)?;
                reserve_tensor(&mut plan, &gguf, &format!("{p}.attn_v.weight"), false)?;
                reserve_tensor(&mut plan, &gguf, &format!("{p}.attn_q_norm.weight"), true)?;
                reserve_tensor(&mut plan, &gguf, &format!("{p}.attn_k_norm.weight"), true)?;
                reserve_tensor(&mut plan, &gguf, &format!("{p}.attn_output.weight"), false)?;
                reserve_tensor(
                    &mut plan,
                    &gguf,
                    &format!("{p}.post_attention_norm.weight"),
                    true,
                )?;
                reserve_tensor(&mut plan, &gguf, &format!("{p}.ffn_gate.weight"), false)?;
                reserve_tensor(&mut plan, &gguf, &format!("{p}.ffn_up.weight"), false)?;
                reserve_tensor(&mut plan, &gguf, &format!("{p}.ffn_down.weight"), false)?;
                plan.reserve(kv_layer_bytes)?;
                plan.reserve(kv_layer_bytes)?;
            } else {
                let a_name = format!("{p}.ssm_alpha.weight");
                let b_name = format!("{p}.ssm_beta.weight");
                let both_f16 = gguf
                    .tensors
                    .get(&a_name)
                    .is_some_and(|e| e.ggml_type == GGML_TYPE_F16)
                    && gguf
                        .tensors
                        .get(&b_name)
                        .is_some_and(|e| e.ggml_type == GGML_TYPE_F16);
                reserve_tensor(&mut plan, &gguf, &format!("{p}.attn_norm.weight"), true)?;
                reserve_tensor(&mut plan, &gguf, &format!("{p}.attn_qkv.weight"), false)?;
                reserve_tensor(&mut plan, &gguf, &format!("{p}.attn_gate.weight"), false)?;
                reserve_tensor(&mut plan, &gguf, &a_name, !both_f16)?;
                reserve_tensor(&mut plan, &gguf, &b_name, !both_f16)?;
                reserve_tensor(&mut plan, &gguf, &format!("{p}.ssm_a"), true)?;
                reserve_tensor(&mut plan, &gguf, &format!("{p}.ssm_dt.bias"), true)?;
                reserve_tensor(&mut plan, &gguf, &format!("{p}.ssm_conv1d.weight"), true)?;
                reserve_tensor(&mut plan, &gguf, &format!("{p}.ssm_norm.weight"), true)?;
                reserve_tensor(&mut plan, &gguf, &format!("{p}.ssm_out.weight"), false)?;
                reserve_tensor(
                    &mut plan,
                    &gguf,
                    &format!("{p}.post_attention_norm.weight"),
                    true,
                )?;
                reserve_tensor(&mut plan, &gguf, &format!("{p}.ffn_gate.weight"), false)?;
                reserve_tensor(&mut plan, &gguf, &format!("{p}.ffn_up.weight"), false)?;
                reserve_tensor(&mut plan, &gguf, &format!("{p}.ffn_down.weight"), false)?;
                plan.reserve_elems::<f32>(keep * conv_c)?;
                plan.reserve_elems::<f32>(if has_mtp { keep * conv_c } else { 1 })?;
                plan.reserve_elems::<f32>(ssm_len)?;
                plan.reserve_elems::<f32>(if has_mtp { ssm_len } else { 1 })?;
                plan.reserve_elems::<f32>(if has_mtp {
                    MAX_DECODE_BATCH * conv_c
                } else {
                    1
                })?;
                plan.reserve_elems::<f32>(if has_mtp {
                    MAX_DECODE_BATCH * cfg.ssm_time_step_rank
                } else {
                    1
                })?;
                plan.reserve_elems::<f32>(if has_mtp {
                    MAX_DECODE_BATCH * cfg.ssm_time_step_rank
                } else {
                    1
                })?;
            }
        }
        if has_mtp {
            let mp = format!("blk.{}", cfg.trunk_layers);
            reserve_tensor(&mut plan, &gguf, &format!("{mp}.nextn.enorm.weight"), true)?;
            reserve_tensor(&mut plan, &gguf, &format!("{mp}.nextn.hnorm.weight"), true)?;
            reserve_tensor(
                &mut plan,
                &gguf,
                &format!("{mp}.nextn.eh_proj.weight"),
                false,
            )?;
            reserve_tensor(&mut plan, &gguf, &format!("{mp}.attn_norm.weight"), true)?;
            reserve_tensor(&mut plan, &gguf, &format!("{mp}.attn_q.weight"), false)?;
            reserve_tensor(&mut plan, &gguf, &format!("{mp}.attn_k.weight"), false)?;
            reserve_tensor(&mut plan, &gguf, &format!("{mp}.attn_v.weight"), false)?;
            reserve_tensor(&mut plan, &gguf, &format!("{mp}.attn_q_norm.weight"), true)?;
            reserve_tensor(&mut plan, &gguf, &format!("{mp}.attn_k_norm.weight"), true)?;
            reserve_tensor(&mut plan, &gguf, &format!("{mp}.attn_output.weight"), false)?;
            reserve_tensor(
                &mut plan,
                &gguf,
                &format!("{mp}.post_attention_norm.weight"),
                true,
            )?;
            reserve_tensor(&mut plan, &gguf, &format!("{mp}.ffn_gate.weight"), false)?;
            reserve_tensor(&mut plan, &gguf, &format!("{mp}.ffn_up.weight"), false)?;
            reserve_tensor(&mut plan, &gguf, &format!("{mp}.ffn_down.weight"), false)?;
            reserve_tensor(
                &mut plan,
                &gguf,
                &format!("{mp}.nextn.shared_head_norm.weight"),
                true,
            )?;
            plan.reserve(kv_layer_bytes)?;
            plan.reserve(kv_layer_bytes)?;
        }
        let rot_x_len = if embed_inverse_rotated {
            pb * cfg.hidden
        } else if head_format == HeadWeightFormat::Q3K && head_rotated {
            MAX_DECODE_BATCH * cfg.hidden
        } else {
            1
        };
        let x_q8_len = Ptq1CudaKernels::pack16_x_bytes(cfg.ffn_dim / QK_PTQ1_0, pb);
        let x_q4_len = if has_mtp {
            (cfg.ffn_dim / 32) * pb * Q8_Q4_SLOT_BYTES
        } else {
            1
        };
        let split_buf_len = 4 * 128 * conv_c;
        let ffn_mid_rows = if is_tq1 && !trunk_rotated {
            pb
        } else {
            MAX_DECODE_BATCH
        };
        let logits_rows = MAX_DECODE_BATCH;
        let am_len = logits_rows
            * ARGMAX_STAGE1_BLOCKS.max(cfg.vocab_size.div_ceil(TOPK_STAGE1_ELEMS) * MAX_TOP_K);
        plan.reserve_elems::<u32>(pb)?;
        plan.reserve_elems::<u32>(1)?;
        plan.reserve_elems::<u32>(1)?;
        plan.reserve_elems::<f32>(pb * cfg.hidden)?;
        plan.reserve_elems::<f32>(pb * cfg.hidden)?;
        plan.reserve_elems::<f32>(rot_x_len)?;
        plan.reserve_elems::<u8>(x_q8_len)?;
        plan.reserve_elems::<u8>(x_q4_len)?;
        plan.reserve_elems::<f32>(split_buf_len)?;
        plan.reserve_elems::<u32>(MAX_DECODE_BATCH * 16)?;
        plan.reserve_elems::<f32>(pb * cfg.hidden)?;
        plan.reserve_elems::<f32>(pb * conv_c)?;
        plan.reserve_elems::<f32>(pb * conv_c)?;
        plan.reserve_elems::<f32>(
            (if is_tq1 { 1 } else { pb }) * cfg.ssm_group_count * cfg.ssm_state_size,
        )?;
        plan.reserve_elems::<f32>(
            (if is_tq1 { 1 } else { pb }) * cfg.ssm_group_count * cfg.ssm_state_size,
        )?;
        plan.reserve_elems::<f32>(pb * cfg.ssm_inner_size)?;
        plan.reserve_elems::<f32>(pb * cfg.ssm_time_step_rank)?;
        plan.reserve_elems::<f32>(pb * cfg.ssm_time_step_rank)?;
        plan.reserve_elems::<f32>(pb * cfg.ssm_inner_size)?;
        plan.reserve_elems::<f32>(pb * cfg.num_q_heads * 2 * cfg.head_dim)?;
        plan.reserve_elems::<f32>(pb * cfg.num_q_heads * cfg.head_dim)?;
        plan.reserve_elems::<f32>(pb * cfg.num_q_heads * cfg.head_dim)?;
        plan.reserve_elems::<f32>(pb * cfg.num_kv_heads * cfg.head_dim)?;
        plan.reserve_elems::<f32>(pb * cfg.num_kv_heads * cfg.head_dim)?;
        plan.reserve_elems::<f32>(cfg.num_q_heads * gqa_partials_per_head)?;
        plan.reserve_elems::<f32>(cfg.num_q_heads * gqa_partials_per_head)?;
        plan.reserve_elems::<f32>(cfg.num_q_heads * gqa_partials_per_head * cfg.head_dim)?;
        plan.reserve_elems::<f32>((if is_tq1 { pb } else { 16 }) * cfg.ssm_inner_size)?;
        plan.reserve_elems::<f32>(pb * cfg.ffn_dim)?;
        plan.reserve_elems::<f32>(pb * cfg.ffn_dim)?;
        plan.reserve_elems::<f32>(ffn_mid_rows * cfg.ffn_dim)?;
        plan.reserve_elems::<f32>(h_nextn_scratch_rows(has_mtp, is_tq1, pb) * cfg.hidden)?;
        plan.reserve_elems::<f32>(if has_mtp { cfg.hidden } else { 1 })?;
        plan.reserve_elems::<u32>(MAX_DECODE_BATCH)?;
        plan.reserve_elems::<f32>(if has_mtp { pb * cfg.hidden } else { 1 })?;
        plan.reserve_elems::<f32>(if has_mtp { pb * cfg.hidden } else { 1 })?;
        plan.reserve_elems::<f32>(if has_mtp { pb * cfg.hidden } else { 1 })?;
        plan.reserve_elems::<f32>(if has_mtp { cfg.hidden } else { 1 })?;
        plan.reserve_elems::<f32>(logits_rows * cfg.vocab_size)?;
        plan.reserve_elems::<f32>(am_len)?;
        plan.reserve_elems::<u32>(am_len)?;
        plan.reserve_elems::<u32>(MAX_DECODE_BATCH)?;
        plan.reserve_elems::<f32>(MAX_DECODE_BATCH * MAX_TOP_K)?;
        plan.reserve_elems::<u32>(MAX_DECODE_BATCH * MAX_TOP_K)?;
        plan.reserve_elems::<u32>(2)?;
        plan.reserve_elems::<f32>(4)?;
        plan.reserve_elems::<f32>(MAX_DRAFT_LEN * MAX_TOP_K)?;
        plan.reserve_elems::<u32>(MAX_DRAFT_LEN * MAX_TOP_K)?;
        let mut arena = plan.allocate(ctx)?;

        let hid = cfg.hidden;
        let vocab = cfg.vocab_size;
        let ffn = cfg.ffn_dim;
        let d_inner = cfg.ssm_inner_size;
        let q_full_dim = cfg.num_q_heads * 2 * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;

        let token_embd = match embed_format {
            EmbedWeightFormat::Ptq1_0 => upload_raw(
                &mut arena,
                &gguf,
                &mut f,
                "token_embd.weight",
                GGML_TYPE_PTQ1_0,
                &[hid, vocab],
            )?,
            EmbedWeightFormat::Q2K => upload_raw(
                &mut arena,
                &gguf,
                &mut f,
                "token_embd.weight",
                GGML_TYPE_Q2_K,
                &[hid, vocab],
            )?,
        };
        let output_norm = upload_f32(&mut arena, &gguf, &mut f, "output_norm.weight", &[hid])?;
        let (output_w, draft_head_init) = match head_format {
            HeadWeightFormat::Ptq1_0 => {
                let out_entry = gguf
                    .tensors
                    .get("output.weight")
                    .ok_or_else(|| shape("bonsai_load", "missing tensor output.weight"))?;
                if out_entry.ggml_type != GGML_TYPE_PTQ1_0 || out_entry.dims != [hid, vocab] {
                    return Err(shape(
                        "bonsai_load",
                        format!(
                            "tensor output.weight: expected PTQ1_0 [{hid}, {vocab}], got type {} dims {:?}",
                            out_entry.ggml_type, out_entry.dims
                        ),
                    ));
                }
                let output_raw = gguf.read_raw(&mut f, "output.weight")?;
                let output_packed = repack_ptq1_0_pack16(&output_raw, cfg.vocab_size, cfg.hidden)?;
                let output_w = arena.upload(&output_packed)?;
                let dh_init = if has_mtp {
                    let head_row_bytes = cfg.hidden / QK_PTQ1_0 * PTQ1_0_BLOCK_BYTES;
                    let head_bytes = DRAFT_HEAD_ROWS * head_row_bytes;
                    let head_packed = output_packed
                        .get(..head_bytes)
                        .ok_or_else(|| {
                            shape("bonsai_load", "vocabulary smaller than the draft head")
                        })?
                        .to_vec();
                    let head_w = arena.upload(&head_packed)?;
                    let head_rows = DraftRows::new(cfg.vocab_size, DRAFT_HEAD_ROWS);
                    let head_ids = arena.upload(&head_rows.tok_of)?;
                    let head_logits = arena.scratch(DRAFT_HEAD_ROWS)?;
                    Some((
                        head_w,
                        head_ids,
                        head_logits,
                        head_packed,
                        output_raw,
                        head_row_bytes,
                        head_rows,
                    ))
                } else {
                    None
                };
                drop(output_packed);
                (output_w, dh_init)
            }
            HeadWeightFormat::Q3K => {
                let output_w = upload_raw(
                    &mut arena,
                    &gguf,
                    &mut f,
                    "output.weight",
                    GGML_TYPE_Q3_K,
                    &[hid, vocab],
                )?;
                (output_w, None)
            }
        };

        let mut load_signs =
            |width: usize, msg: &'static str| -> Result<DeviceSlice<f32>, Refusal> {
                if let Some(vals) = cfg.signs_by_width.get(&width) {
                    arena.upload(vals)
                } else if cfg.hadamard_sign_mode == HadamardSignMode::Identity {
                    arena.upload(&vec![1.0_f32; width])
                } else {
                    Err(shape("bonsai_load", msg))
                }
            };
        let signs_5120 = load_signs(5120, "missing 5120 Hadamard signs")?;
        let signs_6144 = load_signs(6144, "missing 6144 Hadamard signs")?;
        let signs_17408 = load_signs(17408, "missing 17408 Hadamard signs")?;

        let inv_freq_f64 = arena.upload(&inv_freq_bytes)?;

        let mut layers = Vec::with_capacity(cfg.trunk_layers);
        let mut gdn_states = Vec::new();
        let mut attn_kv = Vec::new();

        let trunk_fmt = trunk_format;
        for il in 0..cfg.trunk_layers {
            let is_full = (il + 1).is_multiple_of(cfg.full_attn_interval);
            let p = format!("blk.{il}");
            if is_full {
                let attn_idx = attn_kv.len();
                let w = FullAttnLayerWeights {
                    attn_norm: upload_f32(
                        &mut arena,
                        &gguf,
                        &mut f,
                        &format!("{p}.attn_norm.weight"),
                        &[hid],
                    )?,
                    attn_q: upload_trunk_linear(
                        &mut arena,
                        &gguf,
                        &mut f,
                        &format!("{p}.attn_q.weight"),
                        trunk_fmt,
                        &[hid, q_full_dim],
                    )?,
                    attn_k: upload_trunk_linear(
                        &mut arena,
                        &gguf,
                        &mut f,
                        &format!("{p}.attn_k.weight"),
                        trunk_fmt,
                        &[hid, kv_dim],
                    )?,
                    attn_v: upload_trunk_linear(
                        &mut arena,
                        &gguf,
                        &mut f,
                        &format!("{p}.attn_v.weight"),
                        trunk_fmt,
                        &[hid, kv_dim],
                    )?,
                    attn_q_norm: upload_f32(
                        &mut arena,
                        &gguf,
                        &mut f,
                        &format!("{p}.attn_q_norm.weight"),
                        &[cfg.head_dim],
                    )?,
                    attn_k_norm: upload_f32(
                        &mut arena,
                        &gguf,
                        &mut f,
                        &format!("{p}.attn_k_norm.weight"),
                        &[cfg.head_dim],
                    )?,
                    attn_output: upload_trunk_linear(
                        &mut arena,
                        &gguf,
                        &mut f,
                        &format!("{p}.attn_output.weight"),
                        trunk_fmt,
                        &[d_inner, hid],
                    )?,
                    post_attn_norm: upload_f32(
                        &mut arena,
                        &gguf,
                        &mut f,
                        &format!("{p}.post_attention_norm.weight"),
                        &[hid],
                    )?,
                    ffn_gate: upload_trunk_linear(
                        &mut arena,
                        &gguf,
                        &mut f,
                        &format!("{p}.ffn_gate.weight"),
                        trunk_fmt,
                        &[hid, ffn],
                    )?,
                    ffn_up: upload_trunk_linear(
                        &mut arena,
                        &gguf,
                        &mut f,
                        &format!("{p}.ffn_up.weight"),
                        trunk_fmt,
                        &[hid, ffn],
                    )?,
                    ffn_down: upload_trunk_linear(
                        &mut arena,
                        &gguf,
                        &mut f,
                        &format!("{p}.ffn_down.weight"),
                        trunk_fmt,
                        &[ffn, hid],
                    )?,
                };
                attn_kv.push(Q4KvLayer {
                    k: arena.scratch(kv_layer_bytes)?,
                    v: arena.scratch(kv_layer_bytes)?,
                });
                layers.push(TrunkLayer::FullAttn { w, attn_idx });
            } else {
                let gdn_idx = gdn_states.len();
                let w = GdnLayerWeights {
                    attn_norm: upload_f32(
                        &mut arena,
                        &gguf,
                        &mut f,
                        &format!("{p}.attn_norm.weight"),
                        &[hid],
                    )?,
                    attn_qkv: upload_trunk_linear(
                        &mut arena,
                        &gguf,
                        &mut f,
                        &format!("{p}.attn_qkv.weight"),
                        trunk_fmt,
                        &[hid, conv_c],
                    )?,
                    attn_gate: upload_trunk_linear(
                        &mut arena,
                        &gguf,
                        &mut f,
                        &format!("{p}.attn_gate.weight"),
                        trunk_fmt,
                        &[hid, d_inner],
                    )?,
                    ssm_gates: upload_ssm_gates(
                        &mut arena,
                        &gguf,
                        &mut f,
                        &format!("{p}.ssm_alpha.weight"),
                        &format!("{p}.ssm_beta.weight"),
                        &[hid, cfg.ssm_time_step_rank],
                    )?,
                    ssm_a: upload_f32(
                        &mut arena,
                        &gguf,
                        &mut f,
                        &format!("{p}.ssm_a"),
                        &[cfg.ssm_time_step_rank],
                    )?,
                    ssm_dt_bias: upload_f32(
                        &mut arena,
                        &gguf,
                        &mut f,
                        &format!("{p}.ssm_dt.bias"),
                        &[cfg.ssm_time_step_rank],
                    )?,
                    ssm_conv1d: upload_f32(
                        &mut arena,
                        &gguf,
                        &mut f,
                        &format!("{p}.ssm_conv1d.weight"),
                        &[cfg.ssm_conv_kernel, conv_c],
                    )?,
                    ssm_norm: upload_f32(
                        &mut arena,
                        &gguf,
                        &mut f,
                        &format!("{p}.ssm_norm.weight"),
                        &[cfg.ssm_state_size],
                    )?,
                    ssm_out: upload_trunk_linear(
                        &mut arena,
                        &gguf,
                        &mut f,
                        &format!("{p}.ssm_out.weight"),
                        trunk_fmt,
                        &[d_inner, hid],
                    )?,
                    post_attn_norm: upload_f32(
                        &mut arena,
                        &gguf,
                        &mut f,
                        &format!("{p}.post_attention_norm.weight"),
                        &[hid],
                    )?,
                    ffn_gate: upload_trunk_linear(
                        &mut arena,
                        &gguf,
                        &mut f,
                        &format!("{p}.ffn_gate.weight"),
                        trunk_fmt,
                        &[hid, ffn],
                    )?,
                    ffn_up: upload_trunk_linear(
                        &mut arena,
                        &gguf,
                        &mut f,
                        &format!("{p}.ffn_up.weight"),
                        trunk_fmt,
                        &[hid, ffn],
                    )?,
                    ffn_down: upload_trunk_linear(
                        &mut arena,
                        &gguf,
                        &mut f,
                        &format!("{p}.ffn_down.weight"),
                        trunk_fmt,
                        &[ffn, hid],
                    )?,
                };
                let has_spec = has_mtp;
                gdn_states.push(GdnLayerState {
                    conv_hist: [
                        arena.zeroed(keep * conv_c)?,
                        arena.scratch(if has_spec { keep * conv_c } else { 1 })?,
                    ],
                    ssm_state: [
                        arena.zeroed(ssm_len)?,
                        arena.scratch(if has_spec { ssm_len } else { 1 })?,
                    ],
                    replay_qkv: arena.scratch(if has_spec {
                        MAX_DECODE_BATCH * conv_c
                    } else {
                        1
                    })?,
                    replay_decay: arena.scratch(if has_spec {
                        MAX_DECODE_BATCH * cfg.ssm_time_step_rank
                    } else {
                        1
                    })?,
                    replay_beta: arena.scratch(if has_spec {
                        MAX_DECODE_BATCH * cfg.ssm_time_step_rank
                    } else {
                        1
                    })?,
                });
                layers.push(TrunkLayer::Gdn { w, gdn_idx });
            }
        }

        // Load optional native blk.64 Q4_0 MTP head when present in the GGUF.
        let (mtp, mtp_kv) = if has_mtp {
            let mp = format!("blk.{}", cfg.trunk_layers);
            let mtp = MtpWeights {
                enorm: upload_f32(
                    &mut arena,
                    &gguf,
                    &mut f,
                    &format!("{mp}.nextn.enorm.weight"),
                    &[hid],
                )?,
                hnorm: upload_f32(
                    &mut arena,
                    &gguf,
                    &mut f,
                    &format!("{mp}.nextn.hnorm.weight"),
                    &[hid],
                )?,
                eh_proj: upload_q4_pack16(
                    &mut arena,
                    &gguf,
                    &mut f,
                    &format!("{mp}.nextn.eh_proj.weight"),
                    &[2 * hid, hid],
                )?,
                attn_norm: upload_f32(
                    &mut arena,
                    &gguf,
                    &mut f,
                    &format!("{mp}.attn_norm.weight"),
                    &[hid],
                )?,
                attn_q: upload_q4_pack16(
                    &mut arena,
                    &gguf,
                    &mut f,
                    &format!("{mp}.attn_q.weight"),
                    &[hid, q_full_dim],
                )?,
                attn_k: upload_q4_pack16(
                    &mut arena,
                    &gguf,
                    &mut f,
                    &format!("{mp}.attn_k.weight"),
                    &[hid, kv_dim],
                )?,
                attn_v: upload_q4_pack16(
                    &mut arena,
                    &gguf,
                    &mut f,
                    &format!("{mp}.attn_v.weight"),
                    &[hid, kv_dim],
                )?,
                attn_q_norm: upload_f32(
                    &mut arena,
                    &gguf,
                    &mut f,
                    &format!("{mp}.attn_q_norm.weight"),
                    &[cfg.head_dim],
                )?,
                attn_k_norm: upload_f32(
                    &mut arena,
                    &gguf,
                    &mut f,
                    &format!("{mp}.attn_k_norm.weight"),
                    &[cfg.head_dim],
                )?,
                attn_output: upload_q4_pack16(
                    &mut arena,
                    &gguf,
                    &mut f,
                    &format!("{mp}.attn_output.weight"),
                    &[d_inner, hid],
                )?,
                post_attn_norm: upload_f32(
                    &mut arena,
                    &gguf,
                    &mut f,
                    &format!("{mp}.post_attention_norm.weight"),
                    &[hid],
                )?,
                ffn_gate: upload_q4_pack16(
                    &mut arena,
                    &gguf,
                    &mut f,
                    &format!("{mp}.ffn_gate.weight"),
                    &[hid, ffn],
                )?,
                ffn_up: upload_q4_pack16(
                    &mut arena,
                    &gguf,
                    &mut f,
                    &format!("{mp}.ffn_up.weight"),
                    &[hid, ffn],
                )?,
                ffn_down: upload_q4_pack16(
                    &mut arena,
                    &gguf,
                    &mut f,
                    &format!("{mp}.ffn_down.weight"),
                    &[ffn, hid],
                )?,
                shared_head_norm: upload_f32(
                    &mut arena,
                    &gguf,
                    &mut f,
                    &format!("{mp}.nextn.shared_head_norm.weight"),
                    &[hid],
                )?,
            };
            let mtp_kv = Q4KvLayer {
                k: arena.scratch(kv_layer_bytes)?,
                v: arena.scratch(kv_layer_bytes)?,
            };
            (Some(mtp), Some(mtp_kv))
        } else {
            (None, None)
        };

        let scratch = Scratch {
            tok_ids: arena.zeroed(pb)?,
            pos_dev: arena.zeroed(1)?,
            mtp_pos_dev: arena.zeroed(1)?,
            h: arena.scratch(pb * cfg.hidden)?,
            norm_x: arena.scratch(pb * cfg.hidden)?,
            rot_x: arena.scratch(rot_x_len)?,
            x_q8: arena.scratch(x_q8_len)?,
            x_q4: arena.scratch(x_q4_len)?,
            split_buf: arena.scratch(split_buf_len)?,
            g5_sync: arena.zeroed(MAX_DECODE_BATCH * 16)?,
            proj_out: arena.scratch(pb * cfg.hidden)?,
            gdn_qkv_b: arena.scratch(pb * conv_c)?,
            gdn_conv_b: arena.scratch(pb * conv_c)?,
            gdn_q_norm_b: arena.scratch(
                (if is_tq1 { 1 } else { pb }) * cfg.ssm_group_count * cfg.ssm_state_size,
            )?,
            gdn_k_norm_b: arena.scratch(
                (if is_tq1 { 1 } else { pb }) * cfg.ssm_group_count * cfg.ssm_state_size,
            )?,
            gdn_z_b: arena.scratch(pb * cfg.ssm_inner_size)?,
            gdn_decay_b: arena.scratch(pb * cfg.ssm_time_step_rank)?,
            gdn_beta_b: arena.scratch(pb * cfg.ssm_time_step_rank)?,
            gdn_y_b: arena.scratch(pb * cfg.ssm_inner_size)?,
            q_full_b: arena.scratch(pb * cfg.num_q_heads * 2 * cfg.head_dim)?,
            q_b: arena.scratch(pb * cfg.num_q_heads * cfg.head_dim)?,
            gate_b: arena.scratch(pb * cfg.num_q_heads * cfg.head_dim)?,
            k_raw_b: arena.scratch(pb * cfg.num_kv_heads * cfg.head_dim)?,
            v_raw_b: arena.scratch(pb * cfg.num_kv_heads * cfg.head_dim)?,
            part_m: arena.scratch(cfg.num_q_heads * gqa_partials_per_head)?,
            part_l: arena.scratch(cfg.num_q_heads * gqa_partials_per_head)?,
            part_o: arena.scratch(cfg.num_q_heads * gqa_partials_per_head * cfg.head_dim)?,
            attn_out_6144: arena.scratch((if is_tq1 { pb } else { 16 }) * cfg.ssm_inner_size)?,
            ffn_gate_b: arena.scratch(pb * cfg.ffn_dim)?,
            ffn_up_b: arena.scratch(pb * cfg.ffn_dim)?,
            ffn_mid_b: arena.scratch(ffn_mid_rows * cfg.ffn_dim)?,
            h_nextn_b: arena.scratch(h_nextn_scratch_rows(has_mtp, is_tq1, pb) * cfg.hidden)?,
            pending_h: arena.zeroed(if has_mtp { cfg.hidden } else { 1 })?,
            mtp_tok: arena.zeroed(MAX_DECODE_BATCH)?,
            mtp_embd: arena.scratch(if has_mtp { pb * cfg.hidden } else { 1 })?,
            mtp_h_in: arena.scratch(if has_mtp { pb * cfg.hidden } else { 1 })?,
            mtp_h: arena.scratch(if has_mtp { pb * cfg.hidden } else { 1 })?,
            mtp_h_out: arena.scratch(if has_mtp { cfg.hidden } else { 1 })?,
            logits_b: arena.scratch(logits_rows * cfg.vocab_size)?,
            am_val: arena.scratch(am_len)?,
            am_idx: arena.scratch(am_len)?,
            am_out: arena.scratch(MAX_DECODE_BATCH)?,
            topk_val: arena.scratch(MAX_DECODE_BATCH * MAX_TOP_K)?,
            topk_id: arena.scratch(MAX_DECODE_BATCH * MAX_TOP_K)?,
            draft_seed_dev: arena.zeroed(2)?,
            draft_params_dev: arena.zeroed(4)?,
            draft_q_prob: arena.scratch(MAX_DRAFT_LEN * MAX_TOP_K)?,
            draft_q_id: arena.scratch(MAX_DRAFT_LEN * MAX_TOP_K)?,
        };
        drop(arena);

        // Hash the exact same open GGUF file descriptor used for header + tensor reads
        // (eliminates pathname-swap races and keeps OS page cache warm).
        let model_fingerprint = gguf.fingerprint_sha256_file(&mut f, &gguf_stamp)?;
        drop(f);

        let host_stage = ctx.pinned(STAGE_BYTES)?;
        let (_, after_bytes) = ctx.live_allocations();
        let vram_bytes = after_bytes.saturating_sub(before_bytes);
        let draft_head = if let Some((
            head_w,
            head_ids,
            head_logits,
            head_packed,
            output_raw,
            head_row_bytes,
            head_rows,
        )) = draft_head_init
        {
            let head_bytes = head_packed.len();
            // The draft head's host copy (page-locked, not VRAM): the packed rows, then the ids.
            let head_stage = ctx.pinned(head_bytes + DRAFT_HEAD_ROWS * size_of::<u32>())?;
            head_stage.write(0, &head_packed)?;
            let id_bytes: Vec<u8> = head_rows
                .tok_of
                .iter()
                .flat_map(|t| t.to_ne_bytes())
                .collect();
            head_stage.write(head_bytes, &id_bytes)?;
            Some(DraftHead {
                w: head_w,
                ids: head_ids,
                logits: head_logits,
                stage: head_stage,
                raw: output_raw,
                row_bytes: head_row_bytes,
                k: cfg.hidden,
                rows: head_rows,
            })
        } else {
            None
        };

        Ok(Self {
            ctx: ctx.clone(),
            cfg,
            model_fingerprint,
            max_seq,
            pos: 0,
            ptq1,
            tq1,
            attn,
            trunk_format,
            embed_format,
            head_format,
            embed_inverse_rotated,
            trunk_rotated,
            head_rotated,
            token_embd,
            output_norm,
            output_w,
            signs_5120,
            signs_6144,
            signs_17408,
            inv_freq_f64,
            layers,
            mtp,
            gdn_states,
            gdn_bank: 0,
            attn_kv,
            mtp_kv,
            mtp_pos: 0,
            scratch,
            host_stage,
            head: HeadGraphs::default(),
            head_idle: HeadGraphs::default(),
            top_k: 0,
            top_k_idle: 0,
            sampler: None,
            sampled_draft: false,
            last_row: 0,
            last_round: None,
            graph_mtp_kv_accept: core::array::from_fn(|_| None),
            graph_prefill_b4: [None, None],
            graph_prefill_wide: core::array::from_fn(|_| {
                (0..pb / PREFILL_STEP).map(|_| None).collect()
            }),
            prefill_batch: pb,
            max_prefill_batch: pb,
            graph_mtp_draft: None,
            graph_mtp_kv: None,
            graph_mtp_kv_wide: (0..pb / PREFILL_STEP).map(|_| None).collect(),
            graph_rollback: core::array::from_fn(|_| core::array::from_fn(|_| None)),
            vram_bytes,
            mtp_stats: MtpStats::default(),
            round_timing: None,
            round_log: None,
            draft_policy: DraftPolicy::default(),
            draft_head,
            active_lora: None,
            deterministic: false,
        })
    }

    /// Whether this checkpoint includes a native `blk.64` MTP draft layer.
    #[must_use]
    pub const fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// Enable or disable `SamePath` / `Vosti` deterministic single-token prefill invariance.
    pub const fn set_deterministic(&mut self, enabled: bool) {
        self.deterministic = enabled;
    }

    /// Whether `SamePath` deterministic execution is active.
    #[must_use]
    pub const fn is_deterministic(&self) -> bool {
        self.deterministic
    }

    /// Whether a hot-swap LoRA adapter is currently bound on CUDA VRAM.
    #[must_use]
    pub const fn has_active_lora(&self) -> bool {
        self.active_lora.is_some()
    }

    /// Content digest of the currently active CUDA `LoRA` adapter, if any.
    #[must_use]
    pub fn active_lora_digest(&self) -> Option<[u8; 32]> {
        self.active_lora.as_ref().map(|l| l.digest)
    }

    /// Overwrite active CUDA `LoRA` device weight and scratch buffers with zeros
    /// and unbind the adapter (immutable base weights and base CUDA graphs remain
    /// completely untouched).
    pub fn clear_active_lora(&mut self) {
        if let Some(lora) = self.active_lora.take() {
            lora.zeroize();
        }
    }

    /// Validate and upload a hot-swap [`crate::lora::LoraAdapter`] onto CUDA VRAM
    /// (no-op if the same content digest is already active).
    ///
    /// # Errors
    ///
    /// Returns [`Refusal::Shape`] on layer or dimension mismatch, or CUDA allocation failure.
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

        let mut gpu_pairs = Vec::with_capacity(adapter.pairs.len());
        for pair in &adapter.pairs {
            let Some(layer) = self.layers.get(pair.layer) else {
                return Err(shape(
                    "bonsai_cuda_lora",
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
                    (hid, ffn)
                }
                (_, crate::lora::LoraTarget::DownProj) => (ffn, hid),
                _ => {
                    return Err(shape(
                        "bonsai_cuda_lora",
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
                    "bonsai_cuda_lora",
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
            let a_dev = DeviceSlice::upload(&self.ctx, &pair.a)?;
            let b_dev = DeviceSlice::upload(&self.ctx, &pair.b)?;
            gpu_pairs.push(CudaLoraPairGpu {
                layer: pair.layer,
                target: pair.target,
                rank: pair.rank,
                in_dim: pair.in_dim,
                out_dim: pair.out_dim,
                scale: pair.scale,
                a: a_dev,
                b: b_dev,
            });
        }
        let scratch_h =
            DeviceSlice::scratch(&self.ctx, MAX_DECODE_BATCH * crate::lora::MAX_LORA_RANK)?;
        self.clear_active_lora();
        self.active_lora = Some(CudaLoraGpu {
            digest: adapter.digest,
            pairs: gpu_pairs,
            scratch_h,
        });
        Ok(())
    }

    fn lora_has(&self, layer: usize, target: crate::lora::LoraTarget) -> bool {
        self.active_lora
            .as_ref()
            .is_some_and(|l| l.has(layer, target))
    }

    fn apply_cuda_lora(
        ptq1: &Ptq1CudaKernels,
        lora: Option<&mut CudaLoraGpu>,
        stream: &Stream,
        layer: usize,
        target: crate::lora::LoraTarget,
        x: &DeviceSlice<f32>,
        y: &mut DeviceSlice<f32>,
        batch: usize,
    ) -> Result<(), Refusal> {
        let Some(lora) = lora else {
            return Ok(());
        };
        let Some(idx) = lora
            .pairs
            .binary_search_by_key(&(layer, target), |p| (p.layer, p.target))
            .ok()
        else {
            return Ok(());
        };
        let Some(pair) = lora.pairs.get(idx) else {
            return Ok(());
        };
        ptq1.lora_add_f32(
            stream,
            x,
            &pair.a,
            &pair.b,
            &mut lora.scratch_h,
            y,
            batch,
            pair.in_dim,
            pair.out_dim,
            pair.rank,
            pair.scale,
        )
    }

    /// Device VRAM `(used_bytes, total_bytes)` reported by `cuMemGetInfo_v2`.
    #[must_use]
    pub fn vram_memory(&self) -> Option<(u64, u64)> {
        let (free, total) = self.ctx.memory().ok()?;
        let used = total.saturating_sub(free);
        Some((
            u64::try_from(used).unwrap_or(u64::MAX),
            u64::try_from(total).unwrap_or(u64::MAX),
        ))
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

    /// How many tokens a prefill pass takes.
    #[must_use]
    pub const fn prefill_batch(&self) -> usize {
        self.prefill_batch
    }

    /// Maximum prefill batch supported by this engine's scratch buffers (`256` for `PTQ1_0`, `64` for `TQ1_0`).
    #[must_use]
    pub const fn max_prefill_batch(&self) -> usize {
        self.max_prefill_batch
    }

    /// Choose how many tokens a prefill pass takes: a multiple of [`PREFILL_STEP`]
    /// up to [`MAX_PREFILL_BATCH`].
    ///
    /// # Errors
    ///
    /// [`Refusal`] for any other count.
    pub fn set_prefill_batch(&mut self, batch: usize) -> Result<(), Refusal> {
        if batch == 0 || !batch.is_multiple_of(PREFILL_STEP) || batch > MAX_PREFILL_BATCH {
            return Err(shape(
                "bonsai_prefill",
                "prefill batch must be a multiple of 32, up to 256",
            ));
        }
        self.prefill_batch = batch.min(self.max_prefill_batch);
        Ok(())
    }

    /// The context length in tokens.
    #[must_use]
    pub const fn max_seq(&self) -> usize {
        self.max_seq
    }

    /// Total VRAM bytes allocated by this engine.
    #[must_use]
    pub const fn vram_bytes(&self) -> usize {
        self.vram_bytes
    }

    /// Zero the cumulative MTP statistics.
    pub fn reset_mtp_stats(&mut self) {
        self.mtp_stats = MtpStats::default();
    }

    /// Reset sequence position and zero all 48 GDN recurrent states on GPU.
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] on CUDA launch failure.
    pub fn reset(&mut self, stream: &Stream) -> Result<(), Refusal> {
        for st in &mut self.gdn_states {
            let clen = st.conv_hist[0].len();
            let slen = st.ssm_state[0].len();
            self.attn.zero_f32(stream, &mut st.conv_hist[0], clen)?;
            self.attn.zero_f32(stream, &mut st.ssm_state[0], slen)?;
        }
        let hlen = self.scratch.pending_h.len();
        self.attn
            .zero_f32(stream, &mut self.scratch.pending_h, hlen)?;
        self.gdn_bank = 0;
        self.pos = 0;
        self.mtp_pos = 0;
        self.last_round = None;
        Ok(())
    }

    /// Run `batch` tokens (`1..=4`) through all 64 trunk layers at `self.pos..self.pos+batch`.
    /// Uses persistent captured CUDA graphs for `B=1` decode, `B=4` MTP verify, and `B=4` prefill
    /// (eliminating ~900 per-step host kernel launches!).
    fn run_trunk_batch(
        &mut self,
        stream: &Stream,
        tokens: &[u32],
        compute_logits: bool,
        record_spec: bool,
    ) -> Result<(), Refusal> {
        let batch = tokens.len();
        let wide = batch >= PREFILL_STEP
            && batch.is_multiple_of(PREFILL_STEP)
            && batch <= self.max_prefill_batch;
        let valid_batch =
            (1..=MAX_DECODE_BATCH).contains(&batch) || (wide && !compute_logits && !record_spec);
        if !valid_batch {
            return Err(shape(
                "bonsai_trunk",
                "batch must be 1..=8, or a multiple of 32 up to max_prefill_batch with no logits",
            ));
        }
        if self.pos + batch > self.max_seq {
            return Err(shape("bonsai_trunk", "context length exceeded"));
        }
        let mut padded = [0_u32; MAX_PREFILL_BATCH];
        for (i, &t) in tokens.iter().enumerate() {
            if usize::try_from(t).map_err(|_| Refusal::Size)? >= self.cfg.vocab_size {
                return Err(shape("bonsai_trunk", "token id out of vocab"));
            }
            if let Some(slot) = padded.get_mut(i) {
                *slot = t;
            }
        }
        let pos_u32 = u32::try_from(self.pos).map_err(|_| Refusal::Size)?;
        // Stream-ordered async HtoD via pinned staging (ZERO race with STREAM_NON_BLOCKING!)
        stage(
            &self.host_stage,
            0,
            padded.get(..self.max_prefill_batch).ok_or(Refusal::Size)?,
        )?;
        stage(&self.host_stage, STAGE_POS, &[pos_u32])?;
        self.scratch
            .tok_ids
            .upload_from(stream, (&self.host_stage, 0), self.max_prefill_batch)?;
        self.scratch
            .pos_dev
            .upload_from(stream, (&self.host_stage, STAGE_POS), 1)?;

        if self.active_lora.is_some() {
            return self.enqueue_trunk_batch(stream, batch, compute_logits, record_spec);
        }
        let bank = self.gdn_bank;
        match (batch, compute_logits, record_spec) {
            (1, true, false) => {
                if self.head.decode_b1.get(bank).is_some_and(Option::is_none) {
                    let g = stream.capture(|s| self.enqueue_trunk_batch(s, 1, true, false))?;
                    if let Some(held) = self.head.decode_b1.get_mut(bank) {
                        *held = Some(g);
                    }
                }
                self.head
                    .decode_b1
                    .get(bank)
                    .and_then(Option::as_ref)
                    .ok_or(Refusal::Size)?
                    .launch(stream)
            }
            (MAX_DECODE_BATCH, true, true) => {
                if self.head.verify_b4.get(bank).is_some_and(Option::is_none) {
                    let g = stream
                        .capture(|s| self.enqueue_trunk_batch(s, MAX_DECODE_BATCH, true, true))?;
                    if let Some(held) = self.head.verify_b4.get_mut(bank) {
                        *held = Some(g);
                    }
                }
                self.head
                    .verify_b4
                    .get(bank)
                    .and_then(Option::as_ref)
                    .ok_or(Refusal::Size)?
                    .launch(stream)
            }
            (MAX_DECODE_BATCH, false, false) => {
                if self.graph_prefill_b4.get(bank).is_some_and(Option::is_none) {
                    let g = stream
                        .capture(|s| self.enqueue_trunk_batch(s, MAX_DECODE_BATCH, false, false))?;
                    if let Some(held) = self.graph_prefill_b4.get_mut(bank) {
                        *held = Some(g);
                    }
                }
                self.graph_prefill_b4
                    .get(bank)
                    .and_then(Option::as_ref)
                    .ok_or(Refusal::Size)?
                    .launch(stream)
            }
            (b, false, false) if wide => {
                let slot = b / PREFILL_STEP - 1;
                if self
                    .graph_prefill_wide
                    .get(bank)
                    .and_then(|v| v.get(slot))
                    .is_some_and(Option::is_none)
                {
                    let g = stream.capture(|s| self.enqueue_trunk_batch(s, b, false, false))?;
                    if let Some(held) = self
                        .graph_prefill_wide
                        .get_mut(bank)
                        .and_then(|v| v.get_mut(slot))
                    {
                        *held = Some(g);
                    }
                }
                self.graph_prefill_wide
                    .get(bank)
                    .and_then(|v| v.get(slot))
                    .and_then(Option::as_ref)
                    .ok_or(Refusal::Size)?
                    .launch(stream)
            }
            _ => self.enqueue_trunk_batch(stream, batch, compute_logits, record_spec),
        }
    }

    /// Enqueue all 64 trunk layers (+ optional LM head + argmax) on `stream` reading
    /// token IDs from `scratch.tok_ids` and sequence position from `scratch.pos_dev`.
    /// 100% pure kernel launches so it captures cleanly into a persistent `GraphExec`.
    fn enqueue_trunk_batch(
        &mut self,
        stream: &Stream,
        batch: usize,
        compute_logits: bool,
        record_spec: bool,
    ) -> Result<(), Refusal> {
        if record_spec && self.mtp.is_none() {
            return Err(Refusal::Size);
        }
        if self.trunk_format == TrunkLinearFormat::Tq1_0 {
            return self.enqueue_trunk_batch_tq1(stream, batch, compute_logits, record_spec);
        }
        let hid = self.cfg.hidden;
        let ffn = self.cfg.ffn_dim;
        let eps = self.cfg.rms_norm_eps;
        let conv_c = 10_240_usize;
        let d_inner = self.cfg.ssm_inner_size; // 6144
        let nk = self.cfg.ssm_group_count; // 16
        let nv = self.cfg.ssm_time_step_rank; // 48
        let ssm_hd = self.cfg.ssm_state_size; // 128
        let q_scale = 1.0_f32 / (128.0_f32).sqrt();
        let n_splits = if batch > 128 {
            GQA_SPLITS_PREFILL_256
        } else if batch > MAX_DECODE_BATCH {
            GQA_SPLITS_PREFILL_128
        } else {
            GQA_SPLITS_DECODE
        };

        // 1. Fused PTQ1_0 embedding unpack + 1024-pt inverse Hadamard + signs (1 launch)
        self.attn.embed_ptq1_fwht_inv(
            stream,
            &self.token_embd,
            &self.scratch.tok_ids,
            &self.signs_5120,
            &mut self.scratch.h,
            self.cfg.vocab_size,
            hid,
            batch,
        )?;

        // 2. 64 trunk layers: loop invariant at every layer entry is that `x_q8` holds
        //    `Q8_PTQ(FWHT_1024(RMSNorm(h, layer.attn_norm), signs_5120))` and (for GDN layers)
        //    `norm_x` also holds `RMSNorm(h, layer.attn_norm)`. Each residual join fuses
        //    Split-K reduce + residual add + RMSNorm + optional `norm_x` store + FWHT + Q8_PTQ.
        let first_norm = self.layers.first().ok_or(Refusal::Size)?.attn_norm();
        self.ptq1.rmsnorm(
            stream,
            &self.scratch.h,
            first_norm,
            &mut self.scratch.norm_x,
            hid,
            eps,
            batch,
        )?;
        self.ptq1.fwht_1024_quant_ptq1(
            stream,
            &self.scratch.norm_x,
            &self.signs_5120,
            &mut self.scratch.x_q8,
            hid,
            batch,
            HadamardMode::Forward,
        )?;

        let has_lora = self.active_lora.is_some();
        let bank = self.gdn_bank;
        for layer_idx in 0..self.layers.len() {
            let lora_qkv = self.lora_has(layer_idx, crate::lora::LoraTarget::InProjQkv);
            let lora_z = self.lora_has(layer_idx, crate::lora::LoraTarget::InProjZ);
            let lora_out = self.lora_has(layer_idx, crate::lora::LoraTarget::OutProj);
            let lora_q = self.lora_has(layer_idx, crate::lora::LoraTarget::QProj);
            let lora_k = self.lora_has(layer_idx, crate::lora::LoraTarget::KProj);
            let lora_v = self.lora_has(layer_idx, crate::lora::LoraTarget::VProj);
            let lora_o = self.lora_has(layer_idx, crate::lora::LoraTarget::OProj);
            let lora_gate = self.lora_has(layer_idx, crate::lora::LoraTarget::GateProj);
            let lora_up = self.lora_has(layer_idx, crate::lora::LoraTarget::UpProj);
            let lora_down = self.lora_has(layer_idx, crate::lora::LoraTarget::DownProj);
            let layer = self.layers.get(layer_idx).ok_or(Refusal::Size)?;
            let next_layer = self.layers.get(layer_idx + 1);

            let w_down = match layer {
                TrunkLayer::Gdn { w, gdn_idx } => {
                    let st = self.gdn_states.get_mut(*gdn_idx).ok_or(Refusal::Size)?;
                    let [c0, c1] = &mut st.conv_hist;
                    let (conv_cur, conv_alt) = if bank == 0 { (c0, c1) } else { (c1, c0) };
                    let (conv_dst, conv_snap, gdn_mode) = if record_spec {
                        (conv_alt, conv_cur, GdnRecMode::PingPong)
                    } else {
                        (conv_cur, conv_alt, GdnRecMode::Normal)
                    };

                    // Fused Split-K attn_qkv -> gdn_splitk_conv_silu_batch (bypassed when InProjQkv LoRA active).
                    let qkv_sk = Ptq1CudaKernels::pack16_split_k_for_batch(conv_c, hid, batch);
                    if qkv_sk > 1 && !lora_qkv {
                        self.ptq1.ptq1_0_mma_pack16_splitk_raw(
                            stream,
                            &w.attn_qkv,
                            &self.scratch.x_q8,
                            &mut self.scratch.split_buf,
                            conv_c,
                            hid,
                            batch,
                            qkv_sk,
                        )?;
                        self.attn.gdn_splitk_conv_silu_batch(
                            stream,
                            &self.scratch.split_buf,
                            conv_dst,
                            &w.ssm_conv1d,
                            &mut self.scratch.gdn_conv_b,
                            conv_snap,
                            &mut st.replay_qkv,
                            conv_c,
                            batch,
                            gdn_mode,
                            qkv_sk,
                        )?;
                    } else {
                        self.ptq1.ptq1_0_mma_pack16_auto_b(
                            stream,
                            &w.attn_qkv,
                            &self.scratch.x_q8,
                            &mut self.scratch.gdn_qkv_b,
                            &mut self.scratch.split_buf,
                            conv_c,
                            hid,
                            batch,
                        )?;
                        Self::apply_cuda_lora(
                            &self.ptq1,
                            self.active_lora.as_mut(),
                            stream,
                            layer_idx,
                            crate::lora::LoraTarget::InProjQkv,
                            &self.scratch.norm_x,
                            &mut self.scratch.gdn_qkv_b,
                            batch,
                        )?;
                        self.attn.gdn_conv_silu_batch(
                            stream,
                            &self.scratch.gdn_qkv_b,
                            conv_dst,
                            &w.ssm_conv1d,
                            &mut self.scratch.gdn_conv_b,
                            conv_snap,
                            &mut st.replay_qkv,
                            conv_c,
                            batch,
                            gdn_mode,
                        )?;
                    }

                    // Fused alpha + beta GEMVs + decay/beta gates in exact FP32
                    // (under `record_spec`, write directly to `st.replay_decay`/`st.replay_beta`
                    // so replay skips slot 0 in place with zero `copy_f32` launches).
                    {
                        let (dec_dst, beta_dst) = if record_spec {
                            (&mut st.replay_decay, &mut st.replay_beta)
                        } else {
                            (&mut self.scratch.gdn_decay_b, &mut self.scratch.gdn_beta_b)
                        };
                        match &w.ssm_gates {
                            SsmGateWeights::F32 { alpha, beta } => {
                                self.attn.gdn_alpha_beta_decay(
                                    stream,
                                    alpha,
                                    beta,
                                    &self.scratch.norm_x,
                                    &w.ssm_a,
                                    &w.ssm_dt_bias,
                                    dec_dst,
                                    beta_dst,
                                    nv,
                                    hid,
                                    batch,
                                )?;
                            }
                            SsmGateWeights::F16 { alpha, beta } => {
                                let tq1 = self.tq1.as_ref().ok_or(Refusal::Size)?;
                                tq1.gdn_alpha_beta_decay_f16(
                                    stream,
                                    alpha,
                                    beta,
                                    &self.scratch.norm_x,
                                    &w.ssm_a,
                                    &w.ssm_dt_bias,
                                    dec_dst,
                                    beta_dst,
                                    nv,
                                    hid,
                                    batch,
                                )?;
                            }
                        }
                    }

                    let [s0, s1] = &mut st.ssm_state;
                    let (ssm_cur, ssm_alt) = if bank == 0 { (s0, s1) } else { (s1, s0) };
                    if batch == 1 && !record_spec {
                        // Plain B=1 decode: standalone QK-norm + v4 stays faster than v5's in-CTA norm.
                        self.attn.gdn_qk_l2norm_batch(
                            stream,
                            &self.scratch.gdn_conv_b,
                            &mut self.scratch.gdn_q_norm_b,
                            &mut self.scratch.gdn_k_norm_b,
                            conv_c,
                            nk,
                            ssm_hd,
                            eps,
                            q_scale,
                            batch,
                        )?;
                        self.attn.gdn_step_tiled_batch(
                            stream,
                            ssm_cur,
                            ssm_alt,
                            &self.scratch.gdn_q_norm_b,
                            &self.scratch.gdn_k_norm_b,
                            &self.scratch.gdn_conv_b,
                            &self.scratch.gdn_decay_b,
                            &self.scratch.gdn_beta_b,
                            &mut self.scratch.gdn_y_b,
                            conv_c,
                            nk,
                            nv,
                            ssm_hd,
                            batch,
                            gdn_mode,
                        )?;
                    } else {
                        // Exact FP32 GDN recurrence for prefill & verify (B >= 2): v5 fuses Q/K L2-norm
                        // into smem load and holds the 128x128 state in registers with bit-exact FP32 math.
                        let (dec_src, beta_src) = if record_spec {
                            (&st.replay_decay, &st.replay_beta)
                        } else {
                            (&self.scratch.gdn_decay_b, &self.scratch.gdn_beta_b)
                        };
                        let (ssm_dst, ssm_snap) = if record_spec {
                            (ssm_alt, ssm_cur)
                        } else {
                            (ssm_cur, ssm_alt)
                        };
                        self.attn.gdn_step_tiled_batch_v5(
                            stream,
                            ssm_dst,
                            ssm_snap,
                            &self.scratch.gdn_conv_b,
                            dec_src,
                            beta_src,
                            &mut self.scratch.gdn_y_b,
                            conv_c,
                            nk,
                            nv,
                            ssm_hd,
                            eps,
                            q_scale,
                            batch,
                            gdn_mode,
                        )?;
                    }
                    // Fused Split-K attn_gate -> GDN RMSNorm*w*silu(z) + ForwardGdnPerm + FWHT_1024 + Q8_PTQ
                    // (unfused cleanly when InProjZ or OutProj LoRA is active on this layer).
                    let z_sk = Ptq1CudaKernels::pack16_split_k_for_batch(d_inner, hid, batch);
                    if z_sk > 1 && !lora_z && !lora_out {
                        self.ptq1.ptq1_0_mma_pack16_splitk_raw(
                            stream,
                            &w.attn_gate,
                            &self.scratch.x_q8,
                            &mut self.scratch.split_buf,
                            d_inner,
                            hid,
                            batch,
                            z_sk,
                        )?;
                        self.ptq1.fwht_1024_gdn_norm_gate_quant_ptq1_sk(
                            stream,
                            &self.scratch.gdn_y_b,
                            &self.scratch.split_buf,
                            &w.ssm_norm,
                            &self.signs_6144,
                            &mut self.scratch.x_q8,
                            nv,
                            ssm_hd,
                            eps,
                            batch,
                            z_sk,
                        )?;
                    } else {
                        self.ptq1.ptq1_0_mma_pack16_auto_b(
                            stream,
                            &w.attn_gate,
                            &self.scratch.x_q8,
                            &mut self.scratch.gdn_z_b,
                            &mut self.scratch.split_buf,
                            d_inner,
                            hid,
                            batch,
                        )?;
                        Self::apply_cuda_lora(
                            &self.ptq1,
                            self.active_lora.as_mut(),
                            stream,
                            layer_idx,
                            crate::lora::LoraTarget::InProjZ,
                            &self.scratch.norm_x,
                            &mut self.scratch.gdn_z_b,
                            batch,
                        )?;
                        if lora_out {
                            self.attn.gdn_norm_gate_batch(
                                stream,
                                &self.scratch.gdn_y_b,
                                &self.scratch.gdn_z_b,
                                &w.ssm_norm,
                                &mut self.scratch.attn_out_6144,
                                nv,
                                ssm_hd,
                                eps,
                                batch,
                            )?;
                            self.ptq1.fwht_1024_quant_ptq1(
                                stream,
                                &self.scratch.attn_out_6144,
                                &self.signs_6144,
                                &mut self.scratch.x_q8,
                                d_inner,
                                batch,
                                HadamardMode::ForwardGdnPerm,
                            )?;
                        } else {
                            self.ptq1.fwht_1024_gdn_norm_gate_quant_ptq1_sk(
                                stream,
                                &self.scratch.gdn_y_b,
                                &self.scratch.gdn_z_b,
                                &w.ssm_norm,
                                &self.signs_6144,
                                &mut self.scratch.x_q8,
                                nv,
                                ssm_hd,
                                eps,
                                batch,
                                1,
                            )?;
                        }
                    }
                    if lora_out {
                        self.ptq1.ptq1_0_mma_pack16_auto_b(
                            stream,
                            &w.ssm_out,
                            &self.scratch.x_q8,
                            &mut self.scratch.proj_out,
                            &mut self.scratch.split_buf,
                            hid,
                            d_inner,
                            batch,
                        )?;
                        Self::apply_cuda_lora(
                            &self.ptq1,
                            self.active_lora.as_mut(),
                            stream,
                            layer_idx,
                            crate::lora::LoraTarget::OutProj,
                            &self.scratch.attn_out_6144,
                            &mut self.scratch.proj_out,
                            batch,
                        )?;
                        self.ptq1.add_rmsnorm(
                            stream,
                            &mut self.scratch.h,
                            &self.scratch.proj_out,
                            &w.post_attn_norm,
                            &mut self.scratch.norm_x,
                            hid,
                            eps,
                            batch,
                        )?;
                        self.ptq1.fwht_1024_quant_ptq1(
                            stream,
                            &self.scratch.norm_x,
                            &self.signs_5120,
                            &mut self.scratch.x_q8,
                            hid,
                            batch,
                            HadamardMode::Forward,
                        )?;
                    } else {
                        self.ptq1.ptq1_0_mma_pack16_add_rmsnorm_fwht_b(
                            stream,
                            &w.ssm_out,
                            &mut self.scratch.x_q8,
                            &mut self.scratch.proj_out,
                            &mut self.scratch.split_buf,
                            &mut self.scratch.h,
                            &w.post_attn_norm,
                            &mut self.scratch.norm_x,
                            &self.signs_5120,
                            &mut self.scratch.g5_sync,
                            hid,
                            d_inner,
                            eps,
                            batch,
                            has_lora,
                        )?;
                    }

                    // Dense SwiGLU FFN (x_q8 already populated by the fused residual join!)
                    if batch <= MAX_DECODE_BATCH && !lora_gate && !lora_up {
                        self.ptq1.ptq1_0_mma_pack16_swiglu_b(
                            stream,
                            &w.ffn_gate,
                            &w.ffn_up,
                            &self.scratch.x_q8,
                            &mut self.scratch.ffn_mid_b,
                            ffn,
                            hid,
                            batch,
                        )?;
                        self.ptq1.fwht_1024_quant_ptq1(
                            stream,
                            &self.scratch.ffn_mid_b,
                            &self.signs_17408,
                            &mut self.scratch.x_q8,
                            ffn,
                            batch,
                            HadamardMode::Forward,
                        )?;
                    } else {
                        self.ptq1.ptq1_0_mma_pack16_auto_b(
                            stream,
                            &w.ffn_gate,
                            &self.scratch.x_q8,
                            &mut self.scratch.ffn_gate_b,
                            &mut self.scratch.split_buf,
                            ffn,
                            hid,
                            batch,
                        )?;
                        Self::apply_cuda_lora(
                            &self.ptq1,
                            self.active_lora.as_mut(),
                            stream,
                            layer_idx,
                            crate::lora::LoraTarget::GateProj,
                            &self.scratch.norm_x,
                            &mut self.scratch.ffn_gate_b,
                            batch,
                        )?;
                        self.ptq1.ptq1_0_mma_pack16_auto_b(
                            stream,
                            &w.ffn_up,
                            &self.scratch.x_q8,
                            &mut self.scratch.ffn_up_b,
                            &mut self.scratch.split_buf,
                            ffn,
                            hid,
                            batch,
                        )?;
                        Self::apply_cuda_lora(
                            &self.ptq1,
                            self.active_lora.as_mut(),
                            stream,
                            layer_idx,
                            crate::lora::LoraTarget::UpProj,
                            &self.scratch.norm_x,
                            &mut self.scratch.ffn_up_b,
                            batch,
                        )?;
                        if lora_down {
                            self.ptq1.swiglu(
                                stream,
                                &self.scratch.ffn_gate_b,
                                &self.scratch.ffn_up_b,
                                &mut self.scratch.ffn_mid_b,
                                batch * ffn,
                            )?;
                            self.ptq1.fwht_1024_quant_ptq1(
                                stream,
                                &self.scratch.ffn_mid_b,
                                &self.signs_17408,
                                &mut self.scratch.x_q8,
                                ffn,
                                batch,
                                HadamardMode::Forward,
                            )?;
                        } else {
                            self.ptq1.fwht_1024_swiglu_quant_ptq1(
                                stream,
                                &self.scratch.ffn_gate_b,
                                &self.scratch.ffn_up_b,
                                &self.signs_17408,
                                &mut self.scratch.x_q8,
                                ffn,
                                batch,
                            )?;
                        }
                    }
                    &w.ffn_down
                }
                TrunkLayer::FullAttn { w, attn_idx } => {
                    let kv = self.attn_kv.get_mut(*attn_idx).ok_or(Refusal::Size)?;

                    let q_sk = Ptq1CudaKernels::pack16_split_k_for_batch(12_288, hid, batch);
                    if q_sk > 1 && !lora_q {
                        self.ptq1.ptq1_0_mma_pack16_splitk_raw(
                            stream,
                            &w.attn_q,
                            &self.scratch.x_q8,
                            &mut self.scratch.split_buf,
                            12_288,
                            hid,
                            batch,
                            q_sk,
                        )?;
                        self.attn.splitk_q_split_norm_rope(
                            stream,
                            &self.scratch.split_buf,
                            &w.attn_q_norm,
                            &self.inv_freq_f64,
                            &mut self.scratch.q_b,
                            &mut self.scratch.gate_b,
                            self.cfg.num_q_heads,
                            self.cfg.head_dim,
                            self.cfg.rope_dim,
                            &self.scratch.pos_dev,
                            eps,
                            batch,
                            q_sk,
                        )?;
                    } else {
                        self.ptq1.ptq1_0_mma_pack16_auto_b(
                            stream,
                            &w.attn_q,
                            &self.scratch.x_q8,
                            &mut self.scratch.q_full_b,
                            &mut self.scratch.split_buf,
                            12_288,
                            hid,
                            batch,
                        )?;
                        Self::apply_cuda_lora(
                            &self.ptq1,
                            self.active_lora.as_mut(),
                            stream,
                            layer_idx,
                            crate::lora::LoraTarget::QProj,
                            &self.scratch.norm_x,
                            &mut self.scratch.q_full_b,
                            batch,
                        )?;
                        self.attn.q_split_norm_rope(
                            stream,
                            &self.scratch.q_full_b,
                            &w.attn_q_norm,
                            &self.inv_freq_f64,
                            &mut self.scratch.q_b,
                            &mut self.scratch.gate_b,
                            self.cfg.num_q_heads,
                            self.cfg.head_dim,
                            self.cfg.rope_dim,
                            &self.scratch.pos_dev,
                            eps,
                            batch,
                        )?;
                    }

                    let kv_sk = Ptq1CudaKernels::pack16_split_k_for_batch(1024, hid, batch);
                    if kv_sk > 1 && !lora_k && !lora_v {
                        self.ptq1.ptq1_0_mma_pack16_splitk_raw(
                            stream,
                            &w.attn_k,
                            &self.scratch.x_q8,
                            &mut self.scratch.split_buf,
                            1024,
                            hid,
                            batch,
                            kv_sk,
                        )?;
                        // `ffn_gate_b` (`256 * 17408` floats) is dead during FullAttn; reuse for V partials.
                        self.ptq1.ptq1_0_mma_pack16_splitk_raw(
                            stream,
                            &w.attn_v,
                            &self.scratch.x_q8,
                            &mut self.scratch.ffn_gate_b,
                            1024,
                            hid,
                            batch,
                            kv_sk,
                        )?;
                        self.attn.splitk_kv_norm_rope_q4_write(
                            stream,
                            &self.scratch.split_buf,
                            &self.scratch.ffn_gate_b,
                            &w.attn_k_norm,
                            &self.inv_freq_f64,
                            &mut kv.k,
                            &mut kv.v,
                            self.cfg.num_kv_heads,
                            self.cfg.head_dim,
                            self.cfg.rope_dim,
                            &self.scratch.pos_dev,
                            self.max_seq,
                            eps,
                            batch,
                            kv_sk,
                        )?;
                    } else {
                        self.ptq1.ptq1_0_mma_pack16_auto_b(
                            stream,
                            &w.attn_k,
                            &self.scratch.x_q8,
                            &mut self.scratch.k_raw_b,
                            &mut self.scratch.split_buf,
                            1024,
                            hid,
                            batch,
                        )?;
                        Self::apply_cuda_lora(
                            &self.ptq1,
                            self.active_lora.as_mut(),
                            stream,
                            layer_idx,
                            crate::lora::LoraTarget::KProj,
                            &self.scratch.norm_x,
                            &mut self.scratch.k_raw_b,
                            batch,
                        )?;
                        self.ptq1.ptq1_0_mma_pack16_auto_b(
                            stream,
                            &w.attn_v,
                            &self.scratch.x_q8,
                            &mut self.scratch.v_raw_b,
                            &mut self.scratch.split_buf,
                            1024,
                            hid,
                            batch,
                        )?;
                        Self::apply_cuda_lora(
                            &self.ptq1,
                            self.active_lora.as_mut(),
                            stream,
                            layer_idx,
                            crate::lora::LoraTarget::VProj,
                            &self.scratch.norm_x,
                            &mut self.scratch.v_raw_b,
                            batch,
                        )?;
                        self.attn.kv_norm_rope_q4_write(
                            stream,
                            &self.scratch.k_raw_b,
                            &self.scratch.v_raw_b,
                            &w.attn_k_norm,
                            &self.inv_freq_f64,
                            &mut kv.k,
                            &mut kv.v,
                            self.cfg.num_kv_heads,
                            self.cfg.head_dim,
                            self.cfg.rope_dim,
                            &self.scratch.pos_dev,
                            self.max_seq,
                            eps,
                            batch,
                        )?;
                    }
                    if n_splits <= 128 && !lora_o {
                        self.attn.gqa_q4_partials(
                            stream,
                            &self.scratch.q_b,
                            &kv.k,
                            &kv.v,
                            &mut self.scratch.part_m,
                            &mut self.scratch.part_l,
                            &mut self.scratch.part_o,
                            self.cfg.num_q_heads,
                            self.cfg.num_kv_heads,
                            self.cfg.head_dim,
                            &self.scratch.pos_dev,
                            self.max_seq,
                            n_splits,
                            batch,
                        )?;
                        self.ptq1.fwht_1024_gqa_combine_gate_quant_ptq1(
                            stream,
                            &self.scratch.part_m,
                            &self.scratch.part_l,
                            &self.scratch.part_o,
                            &self.scratch.gate_b,
                            &self.signs_6144,
                            &mut self.scratch.x_q8,
                            self.cfg.num_q_heads,
                            self.cfg.head_dim,
                            n_splits,
                            batch,
                        )?;
                    } else {
                        self.attn.gqa_q4_gated(
                            stream,
                            &self.scratch.q_b,
                            &kv.k,
                            &kv.v,
                            &self.scratch.gate_b,
                            &mut self.scratch.part_m,
                            &mut self.scratch.part_l,
                            &mut self.scratch.part_o,
                            &mut self.scratch.attn_out_6144,
                            self.cfg.num_q_heads,
                            self.cfg.num_kv_heads,
                            self.cfg.head_dim,
                            &self.scratch.pos_dev,
                            self.max_seq,
                            n_splits,
                            batch,
                        )?;
                        self.ptq1.fwht_1024_quant_ptq1(
                            stream,
                            &self.scratch.attn_out_6144,
                            &self.signs_6144,
                            &mut self.scratch.x_q8,
                            d_inner,
                            batch,
                            HadamardMode::Forward,
                        )?;
                    }
                    if lora_o {
                        self.ptq1.ptq1_0_mma_pack16_auto_b(
                            stream,
                            &w.attn_output,
                            &self.scratch.x_q8,
                            &mut self.scratch.proj_out,
                            &mut self.scratch.split_buf,
                            hid,
                            d_inner,
                            batch,
                        )?;
                        Self::apply_cuda_lora(
                            &self.ptq1,
                            self.active_lora.as_mut(),
                            stream,
                            layer_idx,
                            crate::lora::LoraTarget::OProj,
                            &self.scratch.attn_out_6144,
                            &mut self.scratch.proj_out,
                            batch,
                        )?;
                        self.ptq1.add_rmsnorm(
                            stream,
                            &mut self.scratch.h,
                            &self.scratch.proj_out,
                            &w.post_attn_norm,
                            &mut self.scratch.norm_x,
                            hid,
                            eps,
                            batch,
                        )?;
                        self.ptq1.fwht_1024_quant_ptq1(
                            stream,
                            &self.scratch.norm_x,
                            &self.signs_5120,
                            &mut self.scratch.x_q8,
                            hid,
                            batch,
                            HadamardMode::Forward,
                        )?;
                    } else {
                        self.ptq1.ptq1_0_mma_pack16_add_rmsnorm_fwht_b(
                            stream,
                            &w.attn_output,
                            &mut self.scratch.x_q8,
                            &mut self.scratch.proj_out,
                            &mut self.scratch.split_buf,
                            &mut self.scratch.h,
                            &w.post_attn_norm,
                            &mut self.scratch.norm_x,
                            &self.signs_5120,
                            &mut self.scratch.g5_sync,
                            hid,
                            d_inner,
                            eps,
                            batch,
                            has_lora,
                        )?;
                    }

                    // Dense SwiGLU FFN (x_q8 already populated by the fused residual join!)
                    if batch <= MAX_DECODE_BATCH && !lora_gate && !lora_up {
                        self.ptq1.ptq1_0_mma_pack16_swiglu_b(
                            stream,
                            &w.ffn_gate,
                            &w.ffn_up,
                            &self.scratch.x_q8,
                            &mut self.scratch.ffn_mid_b,
                            ffn,
                            hid,
                            batch,
                        )?;
                        self.ptq1.fwht_1024_quant_ptq1(
                            stream,
                            &self.scratch.ffn_mid_b,
                            &self.signs_17408,
                            &mut self.scratch.x_q8,
                            ffn,
                            batch,
                            HadamardMode::Forward,
                        )?;
                    } else {
                        self.ptq1.ptq1_0_mma_pack16_auto_b(
                            stream,
                            &w.ffn_gate,
                            &self.scratch.x_q8,
                            &mut self.scratch.ffn_gate_b,
                            &mut self.scratch.split_buf,
                            ffn,
                            hid,
                            batch,
                        )?;
                        Self::apply_cuda_lora(
                            &self.ptq1,
                            self.active_lora.as_mut(),
                            stream,
                            layer_idx,
                            crate::lora::LoraTarget::GateProj,
                            &self.scratch.norm_x,
                            &mut self.scratch.ffn_gate_b,
                            batch,
                        )?;
                        self.ptq1.ptq1_0_mma_pack16_auto_b(
                            stream,
                            &w.ffn_up,
                            &self.scratch.x_q8,
                            &mut self.scratch.ffn_up_b,
                            &mut self.scratch.split_buf,
                            ffn,
                            hid,
                            batch,
                        )?;
                        Self::apply_cuda_lora(
                            &self.ptq1,
                            self.active_lora.as_mut(),
                            stream,
                            layer_idx,
                            crate::lora::LoraTarget::UpProj,
                            &self.scratch.norm_x,
                            &mut self.scratch.ffn_up_b,
                            batch,
                        )?;
                        if lora_down {
                            self.ptq1.swiglu(
                                stream,
                                &self.scratch.ffn_gate_b,
                                &self.scratch.ffn_up_b,
                                &mut self.scratch.ffn_mid_b,
                                batch * ffn,
                            )?;
                            self.ptq1.fwht_1024_quant_ptq1(
                                stream,
                                &self.scratch.ffn_mid_b,
                                &self.signs_17408,
                                &mut self.scratch.x_q8,
                                ffn,
                                batch,
                                HadamardMode::Forward,
                            )?;
                        } else {
                            self.ptq1.fwht_1024_swiglu_quant_ptq1(
                                stream,
                                &self.scratch.ffn_gate_b,
                                &self.scratch.ffn_up_b,
                                &self.signs_17408,
                                &mut self.scratch.x_q8,
                                ffn,
                                batch,
                            )?;
                        }
                    }
                    &w.ffn_down
                }
            };

            // Fused ffn_down + split-K residual add + next layer's attn_norm (or output_norm -> h_nextn_b!)
            // + FWHT_1024 + Q8_PTQ directly into `x_q8` (unfused when DownProj LoRA is active).
            if lora_down {
                self.ptq1.ptq1_0_mma_pack16_auto_b(
                    stream,
                    w_down,
                    &self.scratch.x_q8,
                    &mut self.scratch.proj_out,
                    &mut self.scratch.split_buf,
                    hid,
                    ffn,
                    batch,
                )?;
                Self::apply_cuda_lora(
                    &self.ptq1,
                    self.active_lora.as_mut(),
                    stream,
                    layer_idx,
                    crate::lora::LoraTarget::DownProj,
                    &self.scratch.ffn_mid_b,
                    &mut self.scratch.proj_out,
                    batch,
                )?;
                if let Some(next) = next_layer {
                    self.ptq1.add_rmsnorm(
                        stream,
                        &mut self.scratch.h,
                        &self.scratch.proj_out,
                        next.attn_norm(),
                        &mut self.scratch.norm_x,
                        hid,
                        eps,
                        batch,
                    )?;
                    self.ptq1.fwht_1024_quant_ptq1(
                        stream,
                        &self.scratch.norm_x,
                        &self.signs_5120,
                        &mut self.scratch.x_q8,
                        hid,
                        batch,
                        HadamardMode::Forward,
                    )?;
                } else {
                    self.ptq1.add_rmsnorm(
                        stream,
                        &mut self.scratch.h,
                        &self.scratch.proj_out,
                        &self.output_norm,
                        &mut self.scratch.h_nextn_b,
                        hid,
                        eps,
                        batch,
                    )?;
                    if compute_logits {
                        self.ptq1.fwht_1024_quant_ptq1(
                            stream,
                            &self.scratch.h_nextn_b,
                            &self.signs_5120,
                            &mut self.scratch.x_q8,
                            hid,
                            batch,
                            HadamardMode::Forward,
                        )?;
                    }
                }
            } else if let Some(next) = next_layer {
                let write_norm = has_lora || matches!(next, TrunkLayer::Gdn { .. });
                self.ptq1.ptq1_0_mma_pack16_add_rmsnorm_fwht_b(
                    stream,
                    w_down,
                    &mut self.scratch.x_q8,
                    &mut self.scratch.proj_out,
                    &mut self.scratch.split_buf,
                    &mut self.scratch.h,
                    next.attn_norm(),
                    &mut self.scratch.norm_x,
                    &self.signs_5120,
                    &mut self.scratch.g5_sync,
                    hid,
                    ffn,
                    eps,
                    batch,
                    write_norm,
                )?;
            } else if compute_logits {
                self.ptq1.ptq1_0_mma_pack16_add_rmsnorm_fwht_b(
                    stream,
                    w_down,
                    &mut self.scratch.x_q8,
                    &mut self.scratch.proj_out,
                    &mut self.scratch.split_buf,
                    &mut self.scratch.h,
                    &self.output_norm,
                    &mut self.scratch.h_nextn_b,
                    &self.signs_5120,
                    &mut self.scratch.g5_sync,
                    hid,
                    ffn,
                    eps,
                    batch,
                    true,
                )?;
            } else {
                self.ptq1.ptq1_0_mma_pack16_add_rmsnorm_b(
                    stream,
                    w_down,
                    &self.scratch.x_q8,
                    &mut self.scratch.proj_out,
                    &mut self.scratch.split_buf,
                    &mut self.scratch.h,
                    &self.output_norm,
                    &mut self.scratch.h_nextn_b,
                    hid,
                    ffn,
                    eps,
                    batch,
                )?;
            }
        }

        if compute_logits {
            self.ptq1.ptq1_0_mma_pack16_auto_b(
                stream,
                &self.output_w,
                &self.scratch.x_q8,
                &mut self.scratch.logits_b,
                &mut self.scratch.split_buf,
                self.cfg.vocab_size,
                hid,
                batch,
            )?;
            if self.top_k > 0 {
                self.attn.top_k_fast(
                    stream,
                    &self.scratch.logits_b,
                    &mut self.scratch.am_val,
                    &mut self.scratch.am_idx,
                    &mut self.scratch.topk_val,
                    &mut self.scratch.topk_id,
                    &mut self.scratch.am_out,
                    self.cfg.vocab_size,
                    batch,
                    self.top_k,
                )?;
            } else {
                self.attn.argmax(
                    stream,
                    &self.scratch.logits_b,
                    &mut self.scratch.am_val,
                    &mut self.scratch.am_idx,
                    &mut self.scratch.am_out,
                    self.cfg.vocab_size,
                    batch,
                )?;
            }
        }
        Ok(())
    }

    /// Enqueue all 64 trunk layers (+ optional `Q3_K`/`PTQ1_0` LM head + argmax/top-k)
    /// for `TQ1_0` checkpoints (e.g. `LoyalAI/loyal-6gb` with `Q2_K` embeddings, `Q3_K`
    /// output head, `F16` `ssm_alpha`/`ssm_beta`, and `prism.hadamard explicit-post`).
    /// Trunk weights are bit-exact repacked into `PTQ1_0_PACK16` at load time (zero
    /// weight-repack loss) so decode and wide `B = 256` prefill execute the `m16n8k32`
    /// Tensor Core, `dp4a` split-K, and fused SwiGLU pipeline with per-128 symmetric
    /// INT8 (`Q8_PTQ`) activation quantization.
    /// 100% pure kernel launches so it captures cleanly into persistent CUDA graphs.
    fn enqueue_trunk_batch_tq1(
        &mut self,
        stream: &Stream,
        batch: usize,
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
        let q_scale = 1.0_f32 / (128.0_f32).sqrt();
        let n_splits = if batch > 128 {
            GQA_SPLITS_PREFILL_256
        } else if batch > MAX_DECODE_BATCH {
            GQA_SPLITS_PREFILL_128
        } else {
            GQA_SPLITS_DECODE
        };
        let sign_mode = self.cfg.hadamard_sign_mode;
        let tq1 = self.tq1.as_ref().ok_or(Refusal::Size)?;

        // 1. Token embedding lookup (Q2_K unrotated for Loyal 6GB, or PTQ1_0 fallback)
        match self.embed_format {
            EmbedWeightFormat::Q2K => {
                tq1.embed_lookup_q2_k(
                    stream,
                    &self.token_embd,
                    &self.scratch.tok_ids,
                    &mut self.scratch.h,
                    self.cfg.vocab_size,
                    hid,
                    batch,
                )?;
                if self.embed_inverse_rotated {
                    let inv_mode = match sign_mode {
                        HadamardSignMode::Identity => HadamardSignMode::Identity,
                        HadamardSignMode::Explicit => HadamardSignMode::ExplicitPost,
                        HadamardSignMode::ExplicitPost => HadamardSignMode::Explicit,
                    };
                    tq1.fwht_1024_mode(
                        stream,
                        &self.scratch.h,
                        &self.signs_5120,
                        &mut self.scratch.rot_x,
                        hid,
                        batch,
                        inv_mode,
                        false,
                    )?;
                    self.attn.copy_f32(
                        stream,
                        &mut self.scratch.h,
                        &self.scratch.rot_x,
                        0,
                        0,
                        batch * hid,
                    )?;
                }
            }
            EmbedWeightFormat::Ptq1_0 => {
                if self.embed_inverse_rotated && sign_mode == HadamardSignMode::Explicit {
                    self.attn.embed_ptq1_fwht_inv(
                        stream,
                        &self.token_embd,
                        &self.scratch.tok_ids,
                        &self.signs_5120,
                        &mut self.scratch.h,
                        self.cfg.vocab_size,
                        hid,
                        batch,
                    )?;
                } else {
                    self.attn.embed_ptq1(
                        stream,
                        &self.token_embd,
                        &self.scratch.tok_ids,
                        &mut self.scratch.h,
                        self.cfg.vocab_size,
                        hid,
                        batch,
                    )?;
                    if self.embed_inverse_rotated {
                        let inv_mode = match sign_mode {
                            HadamardSignMode::Identity => HadamardSignMode::Identity,
                            HadamardSignMode::Explicit => HadamardSignMode::ExplicitPost,
                            HadamardSignMode::ExplicitPost => HadamardSignMode::Explicit,
                        };
                        tq1.fwht_1024_mode(
                            stream,
                            &self.scratch.h,
                            &self.signs_5120,
                            &mut self.scratch.rot_x,
                            hid,
                            batch,
                            inv_mode,
                            false,
                        )?;
                        self.attn.copy_f32(
                            stream,
                            &mut self.scratch.h,
                            &self.scratch.rot_x,
                            0,
                            0,
                            batch * hid,
                        )?;
                    }
                }
            }
        }

        // 2. 64 trunk layers: loop invariant at every layer entry is that `norm_x` holds
        //    `RMSNorm(h, layer.attn_norm)` and `x_q8` holds its rotated/quantized `Q8_PTQ`
        //    representation for `PTQ1_0_PACK16` Tensor Core projections.
        let first_norm = self.layers.first().ok_or(Refusal::Size)?.attn_norm();
        self.ptq1.rmsnorm(
            stream,
            &self.scratch.h,
            first_norm,
            &mut self.scratch.norm_x,
            hid,
            eps,
            batch,
        )?;
        if self.trunk_rotated {
            tq1.fwht_1024_mode_quant_ptq1(
                stream,
                &self.scratch.norm_x,
                &self.signs_5120,
                &mut self.scratch.x_q8,
                hid,
                batch,
                sign_mode,
                false,
            )?;
        } else {
            self.ptq1.quantize_x_ptq1(
                stream,
                &self.scratch.norm_x,
                &mut self.scratch.x_q8,
                hid,
                batch,
            )?;
        }

        let bank = self.gdn_bank;
        for layer_idx in 0..self.layers.len() {
            let lora_qkv = self.lora_has(layer_idx, crate::lora::LoraTarget::InProjQkv);
            let lora_z = self.lora_has(layer_idx, crate::lora::LoraTarget::InProjZ);
            let lora_out = self.lora_has(layer_idx, crate::lora::LoraTarget::OutProj);
            let lora_q = self.lora_has(layer_idx, crate::lora::LoraTarget::QProj);
            let lora_k = self.lora_has(layer_idx, crate::lora::LoraTarget::KProj);
            let lora_v = self.lora_has(layer_idx, crate::lora::LoraTarget::VProj);
            let lora_o = self.lora_has(layer_idx, crate::lora::LoraTarget::OProj);
            let lora_gate = self.lora_has(layer_idx, crate::lora::LoraTarget::GateProj);
            let lora_up = self.lora_has(layer_idx, crate::lora::LoraTarget::UpProj);
            let lora_down = self.lora_has(layer_idx, crate::lora::LoraTarget::DownProj);
            let layer = self.layers.get(layer_idx).ok_or(Refusal::Size)?;
            let next_layer = self.layers.get(layer_idx + 1);

            let (w_gate, w_up, w_down) = match layer {
                TrunkLayer::Gdn { w, gdn_idx } => {
                    let st = self.gdn_states.get_mut(*gdn_idx).ok_or(Refusal::Size)?;
                    let [c0, c1] = &mut st.conv_hist;
                    let (conv_cur, conv_alt) = if bank == 0 { (c0, c1) } else { (c1, c0) };
                    let (conv_dst, conv_snap, gdn_mode) = if record_spec {
                        (conv_alt, conv_cur, GdnRecMode::PingPong)
                    } else {
                        (conv_cur, conv_alt, GdnRecMode::Normal)
                    };

                    let qkv_sk = Ptq1CudaKernels::pack16_split_k_for_batch(conv_c, hid, batch);
                    if qkv_sk > 1 && !lora_qkv {
                        self.ptq1.ptq1_0_mma_pack16_splitk_raw(
                            stream,
                            &w.attn_qkv,
                            &self.scratch.x_q8,
                            &mut self.scratch.split_buf,
                            conv_c,
                            hid,
                            batch,
                            qkv_sk,
                        )?;
                        self.attn.gdn_splitk_conv_silu_batch(
                            stream,
                            &self.scratch.split_buf,
                            conv_dst,
                            &w.ssm_conv1d,
                            &mut self.scratch.gdn_conv_b,
                            conv_snap,
                            &mut st.replay_qkv,
                            conv_c,
                            batch,
                            gdn_mode,
                            qkv_sk,
                        )?;
                    } else {
                        self.ptq1.ptq1_0_mma_pack16_auto_b(
                            stream,
                            &w.attn_qkv,
                            &self.scratch.x_q8,
                            &mut self.scratch.gdn_qkv_b,
                            &mut self.scratch.split_buf,
                            conv_c,
                            hid,
                            batch,
                        )?;
                        Self::apply_cuda_lora(
                            &self.ptq1,
                            self.active_lora.as_mut(),
                            stream,
                            layer_idx,
                            crate::lora::LoraTarget::InProjQkv,
                            &self.scratch.norm_x,
                            &mut self.scratch.gdn_qkv_b,
                            batch,
                        )?;
                        self.attn.gdn_conv_silu_batch(
                            stream,
                            &self.scratch.gdn_qkv_b,
                            conv_dst,
                            &w.ssm_conv1d,
                            &mut self.scratch.gdn_conv_b,
                            conv_snap,
                            &mut st.replay_qkv,
                            conv_c,
                            batch,
                            gdn_mode,
                        )?;
                    }

                    {
                        let (dec_dst, beta_dst) = if record_spec {
                            (&mut st.replay_decay, &mut st.replay_beta)
                        } else {
                            (&mut self.scratch.gdn_decay_b, &mut self.scratch.gdn_beta_b)
                        };
                        match &w.ssm_gates {
                            SsmGateWeights::F32 { alpha, beta } => {
                                self.attn.gdn_alpha_beta_decay(
                                    stream,
                                    alpha,
                                    beta,
                                    &self.scratch.norm_x,
                                    &w.ssm_a,
                                    &w.ssm_dt_bias,
                                    dec_dst,
                                    beta_dst,
                                    nv,
                                    hid,
                                    batch,
                                )?;
                            }
                            SsmGateWeights::F16 { alpha, beta } => {
                                let tq1 = self.tq1.as_ref().ok_or(Refusal::Size)?;
                                tq1.gdn_alpha_beta_decay_f16(
                                    stream,
                                    alpha,
                                    beta,
                                    &self.scratch.norm_x,
                                    &w.ssm_a,
                                    &w.ssm_dt_bias,
                                    dec_dst,
                                    beta_dst,
                                    nv,
                                    hid,
                                    batch,
                                )?;
                            }
                        }
                    }

                    let [s0, s1] = &mut st.ssm_state;
                    let (ssm_cur, ssm_alt) = if bank == 0 { (s0, s1) } else { (s1, s0) };
                    if batch == 1 && !record_spec {
                        self.attn.gdn_qk_l2norm_batch(
                            stream,
                            &self.scratch.gdn_conv_b,
                            &mut self.scratch.gdn_q_norm_b,
                            &mut self.scratch.gdn_k_norm_b,
                            conv_c,
                            nk,
                            ssm_hd,
                            eps,
                            q_scale,
                            batch,
                        )?;
                        self.attn.gdn_step_tiled_batch(
                            stream,
                            ssm_cur,
                            ssm_alt,
                            &self.scratch.gdn_q_norm_b,
                            &self.scratch.gdn_k_norm_b,
                            &self.scratch.gdn_conv_b,
                            &self.scratch.gdn_decay_b,
                            &self.scratch.gdn_beta_b,
                            &mut self.scratch.gdn_y_b,
                            conv_c,
                            nk,
                            nv,
                            ssm_hd,
                            batch,
                            gdn_mode,
                        )?;
                    } else {
                        let (dec_src, beta_src) = if record_spec {
                            (&st.replay_decay, &st.replay_beta)
                        } else {
                            (&self.scratch.gdn_decay_b, &self.scratch.gdn_beta_b)
                        };
                        let (ssm_dst, ssm_snap) = if record_spec {
                            (ssm_alt, ssm_cur)
                        } else {
                            (ssm_cur, ssm_alt)
                        };
                        self.attn.gdn_step_tiled_batch_v5(
                            stream,
                            ssm_dst,
                            ssm_snap,
                            &self.scratch.gdn_conv_b,
                            dec_src,
                            beta_src,
                            &mut self.scratch.gdn_y_b,
                            conv_c,
                            nk,
                            nv,
                            ssm_hd,
                            eps,
                            q_scale,
                            batch,
                            gdn_mode,
                        )?;
                    }

                    self.ptq1.ptq1_0_mma_pack16_auto_b(
                        stream,
                        &w.attn_gate,
                        &self.scratch.x_q8,
                        &mut self.scratch.gdn_z_b,
                        &mut self.scratch.split_buf,
                        d_inner,
                        hid,
                        batch,
                    )?;
                    if lora_z {
                        Self::apply_cuda_lora(
                            &self.ptq1,
                            self.active_lora.as_mut(),
                            stream,
                            layer_idx,
                            crate::lora::LoraTarget::InProjZ,
                            &self.scratch.norm_x,
                            &mut self.scratch.gdn_z_b,
                            batch,
                        )?;
                    }
                    self.attn.gdn_norm_gate_batch(
                        stream,
                        &self.scratch.gdn_y_b,
                        &self.scratch.gdn_z_b,
                        &w.ssm_norm,
                        &mut self.scratch.attn_out_6144,
                        nv,
                        ssm_hd,
                        eps,
                        batch,
                    )?;

                    let tq1 = self.tq1.as_ref().ok_or(Refusal::Size)?;
                    if self.trunk_rotated {
                        tq1.fwht_1024_mode_quant_ptq1(
                            stream,
                            &self.scratch.attn_out_6144,
                            &self.signs_6144,
                            &mut self.scratch.x_q8,
                            d_inner,
                            batch,
                            sign_mode,
                            self.cfg.gdn_v_grouped,
                        )?;
                    } else {
                        self.ptq1.quantize_x_ptq1(
                            stream,
                            &self.scratch.attn_out_6144,
                            &mut self.scratch.x_q8,
                            d_inner,
                            batch,
                        )?;
                    }

                    if lora_out {
                        self.ptq1.ptq1_0_mma_pack16_auto_b(
                            stream,
                            &w.ssm_out,
                            &self.scratch.x_q8,
                            &mut self.scratch.proj_out,
                            &mut self.scratch.split_buf,
                            hid,
                            d_inner,
                            batch,
                        )?;
                        Self::apply_cuda_lora(
                            &self.ptq1,
                            self.active_lora.as_mut(),
                            stream,
                            layer_idx,
                            crate::lora::LoraTarget::OutProj,
                            &self.scratch.attn_out_6144,
                            &mut self.scratch.proj_out,
                            batch,
                        )?;
                        self.ptq1.add_rmsnorm(
                            stream,
                            &mut self.scratch.h,
                            &self.scratch.proj_out,
                            &w.post_attn_norm,
                            &mut self.scratch.norm_x,
                            hid,
                            eps,
                            batch,
                        )?;
                    } else {
                        self.ptq1.ptq1_0_mma_pack16_add_rmsnorm_b(
                            stream,
                            &w.ssm_out,
                            &self.scratch.x_q8,
                            &mut self.scratch.proj_out,
                            &mut self.scratch.split_buf,
                            &mut self.scratch.h,
                            &w.post_attn_norm,
                            &mut self.scratch.norm_x,
                            hid,
                            d_inner,
                            eps,
                            batch,
                        )?;
                    }
                    (&w.ffn_gate, &w.ffn_up, &w.ffn_down)
                }
                TrunkLayer::FullAttn { w, attn_idx } => {
                    let kv = self.attn_kv.get_mut(*attn_idx).ok_or(Refusal::Size)?;

                    let q_sk = Ptq1CudaKernels::pack16_split_k_for_batch(12_288, hid, batch);
                    if q_sk > 1 && !lora_q {
                        self.ptq1.ptq1_0_mma_pack16_splitk_raw(
                            stream,
                            &w.attn_q,
                            &self.scratch.x_q8,
                            &mut self.scratch.split_buf,
                            12_288,
                            hid,
                            batch,
                            q_sk,
                        )?;
                        self.attn.splitk_q_split_norm_rope(
                            stream,
                            &self.scratch.split_buf,
                            &w.attn_q_norm,
                            &self.inv_freq_f64,
                            &mut self.scratch.q_b,
                            &mut self.scratch.gate_b,
                            self.cfg.num_q_heads,
                            self.cfg.head_dim,
                            self.cfg.rope_dim,
                            &self.scratch.pos_dev,
                            eps,
                            batch,
                            q_sk,
                        )?;
                    } else {
                        self.ptq1.ptq1_0_mma_pack16_auto_b(
                            stream,
                            &w.attn_q,
                            &self.scratch.x_q8,
                            &mut self.scratch.q_full_b,
                            &mut self.scratch.split_buf,
                            12_288,
                            hid,
                            batch,
                        )?;
                        Self::apply_cuda_lora(
                            &self.ptq1,
                            self.active_lora.as_mut(),
                            stream,
                            layer_idx,
                            crate::lora::LoraTarget::QProj,
                            &self.scratch.norm_x,
                            &mut self.scratch.q_full_b,
                            batch,
                        )?;
                        self.attn.q_split_norm_rope(
                            stream,
                            &self.scratch.q_full_b,
                            &w.attn_q_norm,
                            &self.inv_freq_f64,
                            &mut self.scratch.q_b,
                            &mut self.scratch.gate_b,
                            self.cfg.num_q_heads,
                            self.cfg.head_dim,
                            self.cfg.rope_dim,
                            &self.scratch.pos_dev,
                            eps,
                            batch,
                        )?;
                    }

                    let kv_sk = Ptq1CudaKernels::pack16_split_k_for_batch(1024, hid, batch);
                    if kv_sk > 1 && !lora_k && !lora_v {
                        self.ptq1.ptq1_0_mma_pack16_splitk_raw(
                            stream,
                            &w.attn_k,
                            &self.scratch.x_q8,
                            &mut self.scratch.split_buf,
                            1024,
                            hid,
                            batch,
                            kv_sk,
                        )?;
                        // `ffn_gate_b` (`256 * 17408` floats) is dead during FullAttn; reuse for V partials.
                        self.ptq1.ptq1_0_mma_pack16_splitk_raw(
                            stream,
                            &w.attn_v,
                            &self.scratch.x_q8,
                            &mut self.scratch.ffn_gate_b,
                            1024,
                            hid,
                            batch,
                            kv_sk,
                        )?;
                        self.attn.splitk_kv_norm_rope_q4_write(
                            stream,
                            &self.scratch.split_buf,
                            &self.scratch.ffn_gate_b,
                            &w.attn_k_norm,
                            &self.inv_freq_f64,
                            &mut kv.k,
                            &mut kv.v,
                            self.cfg.num_kv_heads,
                            self.cfg.head_dim,
                            self.cfg.rope_dim,
                            &self.scratch.pos_dev,
                            self.max_seq,
                            eps,
                            batch,
                            kv_sk,
                        )?;
                    } else {
                        self.ptq1.ptq1_0_mma_pack16_auto_b(
                            stream,
                            &w.attn_k,
                            &self.scratch.x_q8,
                            &mut self.scratch.k_raw_b,
                            &mut self.scratch.split_buf,
                            1024,
                            hid,
                            batch,
                        )?;
                        Self::apply_cuda_lora(
                            &self.ptq1,
                            self.active_lora.as_mut(),
                            stream,
                            layer_idx,
                            crate::lora::LoraTarget::KProj,
                            &self.scratch.norm_x,
                            &mut self.scratch.k_raw_b,
                            batch,
                        )?;
                        self.ptq1.ptq1_0_mma_pack16_auto_b(
                            stream,
                            &w.attn_v,
                            &self.scratch.x_q8,
                            &mut self.scratch.v_raw_b,
                            &mut self.scratch.split_buf,
                            1024,
                            hid,
                            batch,
                        )?;
                        Self::apply_cuda_lora(
                            &self.ptq1,
                            self.active_lora.as_mut(),
                            stream,
                            layer_idx,
                            crate::lora::LoraTarget::VProj,
                            &self.scratch.norm_x,
                            &mut self.scratch.v_raw_b,
                            batch,
                        )?;
                        self.attn.kv_norm_rope_q4_write(
                            stream,
                            &self.scratch.k_raw_b,
                            &self.scratch.v_raw_b,
                            &w.attn_k_norm,
                            &self.inv_freq_f64,
                            &mut kv.k,
                            &mut kv.v,
                            self.cfg.num_kv_heads,
                            self.cfg.head_dim,
                            self.cfg.rope_dim,
                            &self.scratch.pos_dev,
                            self.max_seq,
                            eps,
                            batch,
                        )?;
                    }

                    self.attn.gqa_q4_gated(
                        stream,
                        &self.scratch.q_b,
                        &kv.k,
                        &kv.v,
                        &self.scratch.gate_b,
                        &mut self.scratch.part_m,
                        &mut self.scratch.part_l,
                        &mut self.scratch.part_o,
                        &mut self.scratch.attn_out_6144,
                        self.cfg.num_q_heads,
                        self.cfg.num_kv_heads,
                        self.cfg.head_dim,
                        &self.scratch.pos_dev,
                        self.max_seq,
                        n_splits,
                        batch,
                    )?;

                    let tq1 = self.tq1.as_ref().ok_or(Refusal::Size)?;
                    if self.trunk_rotated {
                        tq1.fwht_1024_mode_quant_ptq1(
                            stream,
                            &self.scratch.attn_out_6144,
                            &self.signs_6144,
                            &mut self.scratch.x_q8,
                            d_inner,
                            batch,
                            sign_mode,
                            false,
                        )?;
                    } else {
                        self.ptq1.quantize_x_ptq1(
                            stream,
                            &self.scratch.attn_out_6144,
                            &mut self.scratch.x_q8,
                            d_inner,
                            batch,
                        )?;
                    }

                    if lora_o {
                        self.ptq1.ptq1_0_mma_pack16_auto_b(
                            stream,
                            &w.attn_output,
                            &self.scratch.x_q8,
                            &mut self.scratch.proj_out,
                            &mut self.scratch.split_buf,
                            hid,
                            d_inner,
                            batch,
                        )?;
                        Self::apply_cuda_lora(
                            &self.ptq1,
                            self.active_lora.as_mut(),
                            stream,
                            layer_idx,
                            crate::lora::LoraTarget::OProj,
                            &self.scratch.attn_out_6144,
                            &mut self.scratch.proj_out,
                            batch,
                        )?;
                        self.ptq1.add_rmsnorm(
                            stream,
                            &mut self.scratch.h,
                            &self.scratch.proj_out,
                            &w.post_attn_norm,
                            &mut self.scratch.norm_x,
                            hid,
                            eps,
                            batch,
                        )?;
                    } else {
                        self.ptq1.ptq1_0_mma_pack16_add_rmsnorm_b(
                            stream,
                            &w.attn_output,
                            &self.scratch.x_q8,
                            &mut self.scratch.proj_out,
                            &mut self.scratch.split_buf,
                            &mut self.scratch.h,
                            &w.post_attn_norm,
                            &mut self.scratch.norm_x,
                            hid,
                            d_inner,
                            eps,
                            batch,
                        )?;
                    }
                    (&w.ffn_gate, &w.ffn_up, &w.ffn_down)
                }
            };

            // Dense SwiGLU FFN: quantize post-attention norm_x -> x_q8
            let tq1 = self.tq1.as_ref().ok_or(Refusal::Size)?;
            if self.trunk_rotated {
                tq1.fwht_1024_mode_quant_ptq1(
                    stream,
                    &self.scratch.norm_x,
                    &self.signs_5120,
                    &mut self.scratch.x_q8,
                    hid,
                    batch,
                    sign_mode,
                    false,
                )?;
            } else {
                self.ptq1.quantize_x_ptq1(
                    stream,
                    &self.scratch.norm_x,
                    &mut self.scratch.x_q8,
                    hid,
                    batch,
                )?;
            }

            if batch <= MAX_DECODE_BATCH && !lora_gate && !lora_up {
                self.ptq1.ptq1_0_mma_pack16_swiglu_b(
                    stream,
                    w_gate,
                    w_up,
                    &self.scratch.x_q8,
                    &mut self.scratch.ffn_mid_b,
                    ffn,
                    hid,
                    batch,
                )?;
                if self.trunk_rotated {
                    tq1.fwht_1024_mode_quant_ptq1(
                        stream,
                        &self.scratch.ffn_mid_b,
                        &self.signs_17408,
                        &mut self.scratch.x_q8,
                        ffn,
                        batch,
                        sign_mode,
                        false,
                    )?;
                } else {
                    self.ptq1.quantize_x_ptq1(
                        stream,
                        &self.scratch.ffn_mid_b,
                        &mut self.scratch.x_q8,
                        ffn,
                        batch,
                    )?;
                }
            } else {
                self.ptq1.ptq1_0_mma_pack16_auto_b(
                    stream,
                    w_gate,
                    &self.scratch.x_q8,
                    &mut self.scratch.ffn_gate_b,
                    &mut self.scratch.split_buf,
                    ffn,
                    hid,
                    batch,
                )?;
                Self::apply_cuda_lora(
                    &self.ptq1,
                    self.active_lora.as_mut(),
                    stream,
                    layer_idx,
                    crate::lora::LoraTarget::GateProj,
                    &self.scratch.norm_x,
                    &mut self.scratch.ffn_gate_b,
                    batch,
                )?;
                self.ptq1.ptq1_0_mma_pack16_auto_b(
                    stream,
                    w_up,
                    &self.scratch.x_q8,
                    &mut self.scratch.ffn_up_b,
                    &mut self.scratch.split_buf,
                    ffn,
                    hid,
                    batch,
                )?;
                Self::apply_cuda_lora(
                    &self.ptq1,
                    self.active_lora.as_mut(),
                    stream,
                    layer_idx,
                    crate::lora::LoraTarget::UpProj,
                    &self.scratch.norm_x,
                    &mut self.scratch.ffn_up_b,
                    batch,
                )?;
                if !lora_down && self.trunk_rotated {
                    let tq1 = self.tq1.as_ref().ok_or(Refusal::Size)?;
                    tq1.fwht_1024_mode_swiglu_quant_ptq1(
                        stream,
                        &self.scratch.ffn_gate_b,
                        &self.scratch.ffn_up_b,
                        &self.signs_17408,
                        &mut self.scratch.x_q8,
                        ffn,
                        batch,
                        sign_mode,
                    )?;
                } else {
                    self.ptq1.swiglu(
                        stream,
                        &self.scratch.ffn_gate_b,
                        &self.scratch.ffn_up_b,
                        &mut self.scratch.ffn_mid_b,
                        batch * ffn,
                    )?;
                    if self.trunk_rotated {
                        let tq1 = self.tq1.as_ref().ok_or(Refusal::Size)?;
                        tq1.fwht_1024_mode_quant_ptq1(
                            stream,
                            &self.scratch.ffn_mid_b,
                            &self.signs_17408,
                            &mut self.scratch.x_q8,
                            ffn,
                            batch,
                            sign_mode,
                            false,
                        )?;
                    } else {
                        self.ptq1.quantize_x_ptq1(
                            stream,
                            &self.scratch.ffn_mid_b,
                            &mut self.scratch.x_q8,
                            ffn,
                            batch,
                        )?;
                    }
                }
            }

            if lora_down {
                self.ptq1.ptq1_0_mma_pack16_auto_b(
                    stream,
                    w_down,
                    &self.scratch.x_q8,
                    &mut self.scratch.proj_out,
                    &mut self.scratch.split_buf,
                    hid,
                    ffn,
                    batch,
                )?;
                Self::apply_cuda_lora(
                    &self.ptq1,
                    self.active_lora.as_mut(),
                    stream,
                    layer_idx,
                    crate::lora::LoraTarget::DownProj,
                    &self.scratch.ffn_mid_b,
                    &mut self.scratch.proj_out,
                    batch,
                )?;
                if let Some(next) = next_layer {
                    self.ptq1.add_rmsnorm(
                        stream,
                        &mut self.scratch.h,
                        &self.scratch.proj_out,
                        next.attn_norm(),
                        &mut self.scratch.norm_x,
                        hid,
                        eps,
                        batch,
                    )?;
                } else {
                    self.ptq1.add_rmsnorm(
                        stream,
                        &mut self.scratch.h,
                        &self.scratch.proj_out,
                        &self.output_norm,
                        &mut self.scratch.h_nextn_b,
                        hid,
                        eps,
                        batch,
                    )?;
                }
            } else if let Some(next) = next_layer {
                self.ptq1.ptq1_0_mma_pack16_add_rmsnorm_b(
                    stream,
                    w_down,
                    &self.scratch.x_q8,
                    &mut self.scratch.proj_out,
                    &mut self.scratch.split_buf,
                    &mut self.scratch.h,
                    next.attn_norm(),
                    &mut self.scratch.norm_x,
                    hid,
                    ffn,
                    eps,
                    batch,
                )?;
            } else {
                self.ptq1.ptq1_0_mma_pack16_add_rmsnorm_b(
                    stream,
                    w_down,
                    &self.scratch.x_q8,
                    &mut self.scratch.proj_out,
                    &mut self.scratch.split_buf,
                    &mut self.scratch.h,
                    &self.output_norm,
                    &mut self.scratch.h_nextn_b,
                    hid,
                    ffn,
                    eps,
                    batch,
                )?;
            }

            if next_layer.is_some() {
                let tq1 = self.tq1.as_ref().ok_or(Refusal::Size)?;
                if self.trunk_rotated {
                    tq1.fwht_1024_mode_quant_ptq1(
                        stream,
                        &self.scratch.norm_x,
                        &self.signs_5120,
                        &mut self.scratch.x_q8,
                        hid,
                        batch,
                        sign_mode,
                        false,
                    )?;
                } else {
                    self.ptq1.quantize_x_ptq1(
                        stream,
                        &self.scratch.norm_x,
                        &mut self.scratch.x_q8,
                        hid,
                        batch,
                    )?;
                }
            }
        }

        if compute_logits {
            let tq1 = self.tq1.as_ref().ok_or(Refusal::Size)?;
            match self.head_format {
                HeadWeightFormat::Q3K => {
                    let head_in = if self.head_rotated {
                        tq1.fwht_1024_mode(
                            stream,
                            &self.scratch.h_nextn_b,
                            &self.signs_5120,
                            &mut self.scratch.rot_x,
                            hid,
                            batch,
                            sign_mode,
                            false,
                        )?;
                        &self.scratch.rot_x
                    } else {
                        &self.scratch.h_nextn_b
                    };
                    tq1.q3_k_gemv(
                        stream,
                        &self.output_w,
                        head_in,
                        &mut self.scratch.logits_b,
                        self.cfg.vocab_size,
                        hid,
                        batch,
                    )?;
                }
                HeadWeightFormat::Ptq1_0 => {
                    if self.head_rotated {
                        tq1.fwht_1024_mode_quant_ptq1(
                            stream,
                            &self.scratch.h_nextn_b,
                            &self.signs_5120,
                            &mut self.scratch.x_q8,
                            hid,
                            batch,
                            sign_mode,
                            false,
                        )?;
                    } else {
                        self.ptq1.quantize_x_ptq1(
                            stream,
                            &self.scratch.h_nextn_b,
                            &mut self.scratch.x_q8,
                            hid,
                            batch,
                        )?;
                    }
                    self.ptq1.ptq1_0_mma_pack16_auto_b(
                        stream,
                        &self.output_w,
                        &self.scratch.x_q8,
                        &mut self.scratch.logits_b,
                        &mut self.scratch.split_buf,
                        self.cfg.vocab_size,
                        hid,
                        batch,
                    )?;
                }
            }
            if self.top_k > 0 {
                self.attn.top_k_fast(
                    stream,
                    &self.scratch.logits_b,
                    &mut self.scratch.am_val,
                    &mut self.scratch.am_idx,
                    &mut self.scratch.topk_val,
                    &mut self.scratch.topk_id,
                    &mut self.scratch.am_out,
                    self.cfg.vocab_size,
                    batch,
                    self.top_k,
                )?;
            } else {
                self.attn.argmax(
                    stream,
                    &self.scratch.logits_b,
                    &mut self.scratch.am_val,
                    &mut self.scratch.am_idx,
                    &mut self.scratch.am_out,
                    self.cfg.vocab_size,
                    batch,
                )?;
            }
        }
        Ok(())
    }

    /// Chooses tokens by a draw under `sampler` (its settings and the request's
    /// seed) from here on, or by the largest logit with `None` (the default).
    /// A draw's number comes from the seed and the token's absolute position, so
    /// the tokens written do not depend on how the rounds drafted.
    ///
    /// # Errors
    ///
    /// `Shape` for settings out of range ([`SampleParams::valid`]).
    pub fn set_sampler(&mut self, sampler: Option<(SampleParams, u64)>) -> Result<(), Refusal> {
        if sampler.is_some_and(|(p, _)| !p.valid()) {
            return Err(shape("bonsai_sampler", "sampling settings out of range"));
        }
        let top_k = sampler.map_or(0, |(p, _)| p.top_k);
        if top_k != self.top_k {
            core::mem::swap(&mut self.head, &mut self.head_idle);
            core::mem::swap(&mut self.top_k, &mut self.top_k_idle);
            if self.top_k != top_k {
                self.head = HeadGraphs::default();
                self.top_k = top_k;
            }
        }
        self.sampler = sampler;
        Ok(())
    }

    /// Enable or disable calibrated lossless Leviathan/Chen sampled MTP drafting
    /// (`false` by default, keeping sampled MTP token-for-token identical to `step_plain`).
    pub fn set_sampled_draft(&mut self, enabled: bool) {
        if enabled != self.sampled_draft {
            self.head = HeadGraphs::default();
            self.head_idle = HeadGraphs::default();
            self.sampled_draft = enabled;
        }
    }

    /// The sampling in force ([`Self::set_sampler`]).
    #[must_use]
    pub const fn sampler(&self) -> Option<(SampleParams, u64)> {
        self.sampler
    }

    /// The token each of rows `0..rows` of the last head pass leads to, row `r`'s
    /// being the token at absolute position `first_pos + r`: the largest logit's,
    /// or under a sampler the one that position's draw picks. Queues all tiny D2H
    /// copies into `self.host_stage` so the caller settles once per step.
    fn chosen(&self, stream: &Stream, rows: usize, first_pos: usize) -> Result<Vec<u32>, Refusal> {
        let Some((params, seed)) = self.sampler else {
            self.scratch
                .am_out
                .download_into(stream, (&self.host_stage, STAGE_RB_AM), rows)?;
            return staged(&self.host_stage, STAGE_RB_AM, rows);
        };
        let k = self.top_k;
        let n = rows * k;
        self.scratch
            .topk_val
            .download_into(stream, (&self.host_stage, STAGE_RB_TOPK_V), n)?;
        self.scratch
            .topk_id
            .download_into(stream, (&self.host_stage, STAGE_RB_TOPK_I), n)?;
        let all_vals: Vec<f32> = staged(&self.host_stage, STAGE_RB_TOPK_V, n)?;
        let all_ids: Vec<u32> = staged(&self.host_stage, STAGE_RB_TOPK_I, n)?;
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

    /// Replay `1 + n_accept` (`1..=MAX_DRAFT_LEN`) microsecond recurrent steps from the
    /// untouched pre-round bank `src_bank` into `src_bank ^ 1` (zero GEMVs!), replayed
    /// via a persistent CUDA graph.
    fn rollback_gdn_and_replay(
        &mut self,
        stream: &Stream,
        n_accept: usize,
        src_bank: usize,
    ) -> Result<(), Refusal> {
        if n_accept < MAX_DRAFT_LEN {
            if self
                .graph_rollback
                .get(src_bank)
                .and_then(|b| b.get(n_accept))
                .is_some_and(Option::is_none)
            {
                let g = stream
                    .capture(|s| self.enqueue_rollback_gdn_and_replay(s, n_accept, src_bank))?;
                if let Some(slot) = self
                    .graph_rollback
                    .get_mut(src_bank)
                    .and_then(|b| b.get_mut(n_accept))
                {
                    *slot = Some(g);
                }
            }
            return self
                .graph_rollback
                .get(src_bank)
                .and_then(|b| b.get(n_accept))
                .and_then(Option::as_ref)
                .ok_or(Refusal::Size)?
                .launch(stream);
        }
        self.enqueue_rollback_gdn_and_replay(stream, n_accept, src_bank)
    }

    fn enqueue_rollback_gdn_and_replay(
        &mut self,
        stream: &Stream,
        n_accept: usize,
        src_bank: usize,
    ) -> Result<(), Refusal> {
        let conv_c = 10_240_usize;
        let nk = self.cfg.ssm_group_count;
        let nv = self.cfg.ssm_time_step_rank;
        let ssm_hd = self.cfg.ssm_state_size;
        let eps = self.cfg.rms_norm_eps;
        let q_scale = 1.0_f32 / (128.0_f32).sqrt();
        let replay_len = 1 + n_accept;

        for layer in &self.layers {
            if let TrunkLayer::Gdn { w, gdn_idx } = layer {
                let st = self.gdn_states.get_mut(*gdn_idx).ok_or(Refusal::Size)?;
                let [c0, c1] = &mut st.conv_hist;
                let (conv_src, conv_dst) = if src_bank == 0 { (c0, c1) } else { (c1, c0) };
                self.attn.gdn_conv_silu_batch(
                    stream,
                    &st.replay_qkv,
                    conv_dst,
                    &w.ssm_conv1d,
                    &mut self.scratch.gdn_conv_b,
                    conv_src,
                    &mut self.scratch.gdn_qkv_b,
                    conv_c,
                    replay_len,
                    GdnRecMode::ReplayFromSnap,
                )?;
                let [s0, s1] = &mut st.ssm_state;
                let (ssm_src, ssm_dst) = if src_bank == 0 { (s0, s1) } else { (s1, s0) };
                // Fused K L2-norm + state-only rollback replay (skips Q norm, S*q, and y_b stores).
                self.attn.gdn_step_tiled_batch_v5(
                    stream,
                    ssm_dst,
                    ssm_src,
                    &self.scratch.gdn_conv_b,
                    &st.replay_decay,
                    &st.replay_beta,
                    &mut self.scratch.gdn_y_b,
                    conv_c,
                    nk,
                    nv,
                    ssm_hd,
                    eps,
                    q_scale,
                    replay_len,
                    GdnRecMode::PingPongNoY,
                )?;
            }
        }
        Ok(())
    }

    /// Run one token through `blk.64` (`Q4_0` MTP head) at `mtp_pos`, using
    /// `self.scratch.mtp_h_in` as `h_prev`. Uses persistent captured CUDA graphs
    /// for both `sample=true` (draft) and `sample=false` (KV catch-up).
    fn run_mtp_step(
        &mut self,
        stream: &Stream,
        tok: u32,
        mtp_pos: usize,
        sample: bool,
    ) -> Result<Option<u32>, Refusal> {
        if mtp_pos >= self.max_seq {
            return Err(shape("bonsai_mtp", "mtp_pos >= max_seq"));
        }
        let pos_u32 = u32::try_from(mtp_pos).map_err(|_| Refusal::Size)?;
        stage(&self.host_stage, STAGE_MTP, &[tok])?;
        stage(&self.host_stage, STAGE_MTP + 4, &[pos_u32])?;
        self.scratch
            .mtp_tok
            .upload_from(stream, (&self.host_stage, STAGE_MTP), 1)?;
        self.scratch
            .mtp_pos_dev
            .upload_from(stream, (&self.host_stage, STAGE_MTP + 4), 1)?;

        if sample {
            if self.graph_mtp_draft.is_none() {
                let g = stream.capture(|s| {
                    self.enqueue_mtp_step(s, true, MtpHSource::MtpHIn, MtpHDest::MtpHOut, None)
                })?;
                self.graph_mtp_draft = Some(g);
            }
            self.graph_mtp_draft
                .as_ref()
                .ok_or(Refusal::Size)?
                .launch(stream)?;
            let ids = self.scratch.am_out.read_on(stream)?;
            Ok(ids.first().copied())
        } else {
            if self.graph_mtp_kv.is_none() {
                let g = stream.capture(|s| {
                    self.enqueue_mtp_step(s, false, MtpHSource::MtpHIn, MtpHDest::MtpHOut, None)
                })?;
                self.graph_mtp_kv = Some(g);
            }
            self.graph_mtp_kv
                .as_ref()
                .ok_or(Refusal::Size)?
                .launch(stream)?;
            Ok(None)
        }
    }

    fn enqueue_mtp_step(
        &mut self,
        stream: &Stream,
        sample: bool,
        h_src: MtpHSource,
        h_dst: MtpHDest,
        chain_slot: Option<usize>,
    ) -> Result<(), Refusal> {
        let Some(mtp) = self.mtp.as_ref() else {
            return Err(shape("bonsai_mtp", "model has no MTP layer"));
        };
        let Some(mtp_kv) = self.mtp_kv.as_mut() else {
            return Err(shape("bonsai_mtp", "model has no MTP KV cache"));
        };
        let hid = self.cfg.hidden;
        let ffn = self.cfg.ffn_dim;
        let d_inner = self.cfg.ssm_inner_size;
        let eps = self.cfg.rms_norm_eps;
        let n_splits = GQA_SPLITS_DECODE;

        // 1. Fused PTQ1_0 embedding unpack + 1024-pt inverse FWHT + signs (1 launch)
        self.attn.embed_ptq1_fwht_inv(
            stream,
            &self.token_embd,
            &self.scratch.mtp_tok,
            &self.signs_5120,
            &mut self.scratch.mtp_embd,
            self.cfg.vocab_size,
            hid,
            1,
        )?;
        // 2. Fused dual RMSNorm + concat + Q4_0 activation quant (1 launch, ping-pong h_prev)
        let h_prev = match h_src {
            MtpHSource::PendingH => &self.scratch.pending_h,
            MtpHSource::MtpHIn => &self.scratch.mtp_h_in,
            MtpHSource::MtpHOut => &self.scratch.mtp_h_out,
        };
        self.attn.mtp_concat_norm_quant_q4(
            stream,
            &self.scratch.mtp_embd,
            h_prev,
            &mtp.enorm,
            &mtp.hnorm,
            &mut self.scratch.x_q4,
            hid,
            eps,
            1,
        )?;
        // 3-4. eh_proj Split-K raw -> fused Split-K reduce + RMSNorm + Q4_0 quant (2 launches)
        let eh_sk = self.ptq1.q4_0_mma_pack16_splitk_raw(
            stream,
            &mtp.eh_proj,
            &self.scratch.x_q4,
            &mut self.scratch.split_buf,
            hid,
            2 * hid,
            1,
        )?;
        self.ptq1.splitk_rmsnorm_quant_q4(
            stream,
            &mut self.scratch.mtp_h,
            &self.scratch.split_buf,
            &mtp.attn_norm,
            &mut self.scratch.x_q4,
            hid,
            eps,
            1,
            eh_sk,
            false,
        )?;

        // 5-7. blk.64 K/V Split-K raw (V partials reuse dead ffn_gate_b) -> fused KV norm + RoPE + Q4 write
        let k_sk = self.ptq1.q4_0_mma_pack16_splitk_raw(
            stream,
            &mtp.attn_k,
            &self.scratch.x_q4,
            &mut self.scratch.split_buf,
            1024,
            hid,
            1,
        )?;
        let v_sk = self.ptq1.q4_0_mma_pack16_splitk_raw(
            stream,
            &mtp.attn_v,
            &self.scratch.x_q4,
            &mut self.scratch.ffn_gate_b,
            1024,
            hid,
            1,
        )?;
        debug_assert_eq!(k_sk, v_sk);
        self.attn.splitk_kv_norm_rope_q4_write(
            stream,
            &self.scratch.split_buf,
            &self.scratch.ffn_gate_b,
            &mtp.attn_k_norm,
            &self.inv_freq_f64,
            &mut mtp_kv.k,
            &mut mtp_kv.v,
            self.cfg.num_kv_heads,
            self.cfg.head_dim,
            self.cfg.rope_dim,
            &self.scratch.mtp_pos_dev,
            self.max_seq,
            eps,
            1,
            k_sk,
        )?;
        if !sample {
            return Ok(());
        }

        // 8-9. Q Split-K raw -> fused Split-K reduce + Q/Gate split + Q RMSNorm + RoPE
        let q_sk = self.ptq1.q4_0_mma_pack16_splitk_raw(
            stream,
            &mtp.attn_q,
            &self.scratch.x_q4,
            &mut self.scratch.split_buf,
            12_288,
            hid,
            1,
        )?;
        self.attn.splitk_q_split_norm_rope(
            stream,
            &self.scratch.split_buf,
            &mtp.attn_q_norm,
            &self.inv_freq_f64,
            &mut self.scratch.q_b,
            &mut self.scratch.gate_b,
            self.cfg.num_q_heads,
            self.cfg.head_dim,
            self.cfg.rope_dim,
            &self.scratch.mtp_pos_dev,
            eps,
            1,
            q_sk,
        )?;
        // 10-11. GQA Q4 flash decode + fused combine + sigmoid gate + Q4_0 quant
        self.attn.gqa_q4_gated_quant_q4(
            stream,
            &self.scratch.q_b,
            &mtp_kv.k,
            &mtp_kv.v,
            &self.scratch.gate_b,
            &mut self.scratch.part_m,
            &mut self.scratch.part_l,
            &mut self.scratch.part_o,
            &mut self.scratch.x_q4,
            self.cfg.num_q_heads,
            self.cfg.num_kv_heads,
            self.cfg.head_dim,
            &self.scratch.mtp_pos_dev,
            self.max_seq,
            n_splits,
            1,
        )?;
        // 12-13. attn_output Split-K raw -> fused Split-K + residual add + RMSNorm + Q4_0 quant
        let o_sk = self.ptq1.q4_0_mma_pack16_splitk_raw(
            stream,
            &mtp.attn_output,
            &self.scratch.x_q4,
            &mut self.scratch.split_buf,
            hid,
            d_inner,
            1,
        )?;
        self.ptq1.splitk_rmsnorm_quant_q4(
            stream,
            &mut self.scratch.mtp_h,
            &self.scratch.split_buf,
            &mtp.post_attn_norm,
            &mut self.scratch.x_q4,
            hid,
            eps,
            1,
            o_sk,
            true,
        )?;
        // 14-15. Fused Q4_0 Gate+Up+SwiGLU+Q4_0 quant (writes into dead x_q8) -> ffn_down Split-K raw
        self.ptq1.q4_0_mma_pack16_swiglu_q4_b1(
            stream,
            &mtp.ffn_gate,
            &mtp.ffn_up,
            &self.scratch.x_q4,
            &mut self.scratch.x_q8,
            ffn,
            hid,
        )?;
        let d_sk = self.ptq1.q4_0_mma_pack16_splitk_raw(
            stream,
            &mtp.ffn_down,
            &self.scratch.x_q8,
            &mut self.scratch.split_buf,
            hid,
            ffn,
            1,
        )?;
        // 16. Fused Split-K + residual add + shared_head_norm (writes h_dst) + FWHT_1024 + Q8_PTQ
        let h_out = match h_dst {
            MtpHDest::MtpHOut => &mut self.scratch.mtp_h_out,
            MtpHDest::MtpHIn => &mut self.scratch.mtp_h_in,
        };
        self.ptq1.splitk_add_rmsnorm_fwht_g5(
            stream,
            &mut self.scratch.mtp_h,
            &self.scratch.split_buf,
            &mtp.shared_head_norm,
            h_out,
            &self.signs_5120,
            &mut self.scratch.x_q8,
            &mut self.scratch.g5_sync,
            hid,
            eps,
            1,
            d_sk,
            true,
        )?;
        // 17. The draft's own head: the rows of the tokens seen lately, then row -> token id.
        let Some(draft_head) = self.draft_head.as_mut() else {
            return Err(shape("bonsai_mtp", "model has no MTP draft head"));
        };
        self.ptq1.ptq1_0_mma_pack16_auto_b(
            stream,
            &draft_head.w,
            &self.scratch.x_q8,
            &mut draft_head.logits,
            &mut self.scratch.split_buf,
            DRAFT_HEAD_ROWS,
            hid,
            1,
        )?;
        if let Some(slot) = chain_slot {
            if self.sampled_draft && self.top_k > 0 {
                self.attn.draft_topk_sample_chain(
                    stream,
                    &draft_head.logits,
                    &mut self.scratch.am_val,
                    &mut self.scratch.am_idx,
                    &draft_head.ids,
                    &mut self.scratch.draft_q_prob,
                    &mut self.scratch.draft_q_id,
                    &mut self.scratch.tok_ids,
                    slot,
                    &mut self.scratch.mtp_tok,
                    &mut self.scratch.mtp_pos_dev,
                    &self.scratch.pos_dev,
                    &self.scratch.draft_seed_dev,
                    &self.scratch.draft_params_dev,
                    DRAFT_HEAD_ROWS,
                    self.top_k,
                )?;
            } else {
                self.attn.argmax_map_chain(
                    stream,
                    &draft_head.logits,
                    &mut self.scratch.am_val,
                    &mut self.scratch.am_idx,
                    &draft_head.ids,
                    &mut self.scratch.tok_ids,
                    slot,
                    &mut self.scratch.mtp_tok,
                    &mut self.scratch.mtp_pos_dev,
                    &self.scratch.pos_dev,
                    slot,
                    DRAFT_HEAD_ROWS,
                )?;
            }
        } else {
            self.attn.argmax(
                stream,
                &draft_head.logits,
                &mut self.scratch.am_val,
                &mut self.scratch.am_idx,
                &mut self.scratch.am_out,
                DRAFT_HEAD_ROWS,
                1,
            )?;
            self.attn
                .map_tok(stream, &mut self.scratch.am_out, &draft_head.ids)?;
        }
        Ok(())
    }

    /// Tell the drafts' output head that `tokens` are in the text now: each one
    /// it lacks takes a row, and the changed groups of 16 rows are queued onto
    /// the device in order with the stream's launches.
    fn note_tokens(&mut self, stream: &Stream, tokens: &[u32]) -> Result<(), Refusal> {
        let Some(head) = self.draft_head.as_mut() else {
            return Ok(());
        };
        let mut groups: Vec<usize> = Vec::new();
        for &tok in tokens {
            if let Some(row) = head.rows.touch(tok) {
                let group = row / 16;
                if !groups.contains(&group) {
                    groups.push(group);
                }
            }
        }
        if groups.is_empty() {
            return Ok(());
        }
        groups.sort_unstable();
        let group_bytes = 16 * head.row_bytes;
        let ids_at = DRAFT_HEAD_ROWS * head.row_bytes;
        let mut raw16 = vec![0_u8; group_bytes];
        for &group in &groups {
            let toks = head
                .rows
                .tok_of
                .get(group * 16..group * 16 + 16)
                .ok_or(Refusal::Size)?;
            let mut id_bytes = [0_u8; 64];
            for (i, &tok) in toks.iter().enumerate() {
                let at = usize::try_from(tok).map_err(|_| Refusal::Size)? * head.row_bytes;
                raw16
                    .get_mut(i * head.row_bytes..(i + 1) * head.row_bytes)
                    .ok_or(Refusal::Size)?
                    .copy_from_slice(head.raw.get(at..at + head.row_bytes).ok_or(Refusal::Size)?);
                id_bytes
                    .get_mut(i * 4..i * 4 + 4)
                    .ok_or(Refusal::Size)?
                    .copy_from_slice(&tok.to_ne_bytes());
            }
            let packed = repack_ptq1_0_pack16(&raw16, 16, head.k)?;
            head.stage.write(group * group_bytes, &packed)?;
            head.stage.write(ids_at + group * 64, &id_bytes)?;
        }
        // Queue each run of neighbouring groups as one copy of the rows and one of the ids.
        let mut i = 0_usize;
        while let Some(&first) = groups.get(i) {
            let mut n = 1_usize;
            while groups.get(i + n) == Some(&(first + n)) {
                n += 1;
            }
            head.w.buffer().upload_async(
                stream,
                first * group_bytes,
                (&head.stage, first * group_bytes),
                n * group_bytes,
            )?;
            head.ids.buffer().upload_async(
                stream,
                first * 64,
                (&head.stage, ids_at + first * 64),
                n * 64,
            )?;
            i += n;
        }
        Ok(())
    }

    /// Batched `B = n_accept` (`1..=MAX_DRAFT_LEN`) `blk.64` MTP KV refresh for accepted
    /// drafts using TRUE trunk `h_nextn_b[0..n_accept]` in ONE weight pass (CUDA graph!).
    fn run_mtp_kv_accept(
        &mut self,
        stream: &Stream,
        accepted_toks: &[u32],
        start_pos: usize,
    ) -> Result<(), Refusal> {
        let b = accepted_toks.len();
        if b == 0 || b > MAX_DRAFT_LEN {
            return Err(shape("bonsai_mtp_kv_accept", "invalid accepted count"));
        }
        let pos_u32 = u32::try_from(start_pos).map_err(|_| Refusal::Size)?;
        let mut padded = [0_u32; MAX_DECODE_BATCH];
        for (i, &t) in accepted_toks.iter().enumerate() {
            if let Some(slot) = padded.get_mut(i) {
                *slot = t;
            }
        }
        stage(&self.host_stage, STAGE_MTP, &padded)?;
        stage(&self.host_stage, STAGE_MTP_POS, &[pos_u32])?;
        self.scratch
            .mtp_tok
            .upload_from(stream, (&self.host_stage, STAGE_MTP), b)?;
        self.scratch
            .mtp_pos_dev
            .upload_from(stream, (&self.host_stage, STAGE_MTP_POS), 1)?;

        let slot_idx = b - 1;
        if self
            .graph_mtp_kv_accept
            .get(slot_idx)
            .is_some_and(Option::is_none)
        {
            let g = stream.capture(|s| {
                let Some(mtp) = self.mtp.as_ref() else {
                    return Err(shape("bonsai_mtp_kv_accept", "model has no MTP layer"));
                };
                let Some(mtp_kv) = self.mtp_kv.as_mut() else {
                    return Err(shape("bonsai_mtp_kv_accept", "model has no MTP KV cache"));
                };
                let hid = self.cfg.hidden;
                let eps = self.cfg.rms_norm_eps;
                self.attn.embed_ptq1_fwht_inv(
                    s,
                    &self.token_embd,
                    &self.scratch.mtp_tok,
                    &self.signs_5120,
                    &mut self.scratch.mtp_embd,
                    self.cfg.vocab_size,
                    hid,
                    b,
                )?;
                self.attn.mtp_concat_norm_quant_q4(
                    s,
                    &self.scratch.mtp_embd,
                    &self.scratch.h_nextn_b,
                    &mtp.enorm,
                    &mtp.hnorm,
                    &mut self.scratch.x_q4,
                    hid,
                    eps,
                    b,
                )?;
                let eh_sk = self.ptq1.q4_0_mma_pack16_splitk_raw(
                    s,
                    &mtp.eh_proj,
                    &self.scratch.x_q4,
                    &mut self.scratch.split_buf,
                    hid,
                    2 * hid,
                    b,
                )?;
                self.ptq1.splitk_rmsnorm_quant_q4(
                    s,
                    &mut self.scratch.mtp_h,
                    &self.scratch.split_buf,
                    &mtp.attn_norm,
                    &mut self.scratch.x_q4,
                    hid,
                    eps,
                    b,
                    eh_sk,
                    false,
                )?;
                let k_sk = self.ptq1.q4_0_mma_pack16_splitk_raw(
                    s,
                    &mtp.attn_k,
                    &self.scratch.x_q4,
                    &mut self.scratch.split_buf,
                    1024,
                    hid,
                    b,
                )?;
                let v_sk = self.ptq1.q4_0_mma_pack16_splitk_raw(
                    s,
                    &mtp.attn_v,
                    &self.scratch.x_q4,
                    &mut self.scratch.ffn_gate_b,
                    1024,
                    hid,
                    b,
                )?;
                debug_assert_eq!(k_sk, v_sk);
                self.attn.splitk_kv_norm_rope_q4_write(
                    s,
                    &self.scratch.split_buf,
                    &self.scratch.ffn_gate_b,
                    &mtp.attn_k_norm,
                    &self.inv_freq_f64,
                    &mut mtp_kv.k,
                    &mut mtp_kv.v,
                    self.cfg.num_kv_heads,
                    self.cfg.head_dim,
                    self.cfg.rope_dim,
                    &self.scratch.mtp_pos_dev,
                    self.max_seq,
                    eps,
                    b,
                    k_sk,
                )
            })?;
            if let Some(slot) = self.graph_mtp_kv_accept.get_mut(slot_idx) {
                *slot = Some(g);
            }
        }
        self.graph_mtp_kv_accept
            .get(slot_idx)
            .and_then(Option::as_ref)
            .ok_or(Refusal::Size)?
            .launch(stream)
    }

    /// Batched `blk.64` MTP KV catch-up + `pending_h` update for a prefill pass of `b`
    /// tokens (a multiple of [`PREFILL_STEP`]). Reads `scratch.tok_ids[0..b]` and
    /// `scratch.pos_dev` already staged by `run_trunk_batch`.
    fn run_mtp_kv_wide(&mut self, stream: &Stream, b: usize) -> Result<(), Refusal> {
        let slot = (b / PREFILL_STEP).checked_sub(1).ok_or(Refusal::Size)?;
        if self
            .graph_mtp_kv_wide
            .get(slot)
            .is_some_and(Option::is_none)
        {
            let g = stream.capture(|s| self.enqueue_mtp_kv_wide(s, b))?;
            if let Some(held) = self.graph_mtp_kv_wide.get_mut(slot) {
                *held = Some(g);
            }
        }
        self.graph_mtp_kv_wide
            .get(slot)
            .and_then(Option::as_ref)
            .ok_or(Refusal::Size)?
            .launch(stream)
    }

    fn enqueue_mtp_kv_wide(&mut self, stream: &Stream, b: usize) -> Result<(), Refusal> {
        let Some(mtp) = self.mtp.as_ref() else {
            return Err(shape("bonsai_mtp_kv_wide", "model has no MTP layer"));
        };
        let Some(mtp_kv) = self.mtp_kv.as_mut() else {
            return Err(shape("bonsai_mtp_kv_wide", "model has no MTP KV cache"));
        };
        let hid = self.cfg.hidden;
        let eps = self.cfg.rms_norm_eps;

        // Build mtp_h_in[0..16]: row 0 = pending_h, rows 1..16 = h_nextn_b[0..15]
        self.attn.copy_f32(
            stream,
            &mut self.scratch.mtp_h_in,
            &self.scratch.pending_h,
            0,
            0,
            hid,
        )?;
        self.attn.copy_f32(
            stream,
            &mut self.scratch.mtp_h_in,
            &self.scratch.h_nextn_b,
            hid,
            0,
            (b - 1) * hid,
        )?;

        self.attn.embed_ptq1_fwht_inv(
            stream,
            &self.token_embd,
            &self.scratch.tok_ids,
            &self.signs_5120,
            &mut self.scratch.mtp_embd,
            self.cfg.vocab_size,
            hid,
            b,
        )?;
        self.attn.mtp_concat_norm_quant_q4(
            stream,
            &self.scratch.mtp_embd,
            &self.scratch.mtp_h_in,
            &mtp.enorm,
            &mtp.hnorm,
            &mut self.scratch.x_q4,
            hid,
            eps,
            b,
        )?;
        let eh_sk = self.ptq1.q4_0_mma_pack16_splitk_raw(
            stream,
            &mtp.eh_proj,
            &self.scratch.x_q4,
            &mut self.scratch.split_buf,
            hid,
            2 * hid,
            b,
        )?;
        self.ptq1.splitk_rmsnorm_quant_q4(
            stream,
            &mut self.scratch.mtp_h,
            &self.scratch.split_buf,
            &mtp.attn_norm,
            &mut self.scratch.x_q4,
            hid,
            eps,
            b,
            eh_sk,
            false,
        )?;
        let k_sk = self.ptq1.q4_0_mma_pack16_splitk_raw(
            stream,
            &mtp.attn_k,
            &self.scratch.x_q4,
            &mut self.scratch.split_buf,
            1024,
            hid,
            b,
        )?;
        let v_sk = self.ptq1.q4_0_mma_pack16_splitk_raw(
            stream,
            &mtp.attn_v,
            &self.scratch.x_q4,
            &mut self.scratch.ffn_gate_b,
            1024,
            hid,
            b,
        )?;
        debug_assert_eq!(k_sk, v_sk);
        self.attn.splitk_kv_norm_rope_q4_write(
            stream,
            &self.scratch.split_buf,
            &self.scratch.ffn_gate_b,
            &mtp.attn_k_norm,
            &self.inv_freq_f64,
            &mut mtp_kv.k,
            &mut mtp_kv.v,
            self.cfg.num_kv_heads,
            self.cfg.head_dim,
            self.cfg.rope_dim,
            &self.scratch.pos_dev,
            self.max_seq,
            eps,
            b,
            k_sk,
        )?;
        // Advance pending_h to h_nextn_b[15]
        self.attn.copy_f32(
            stream,
            &mut self.scratch.pending_h,
            &self.scratch.h_nextn_b,
            0,
            (b - 1) * hid,
            hid,
        )?;
        Ok(())
    }

    /// Prefill `tokens` using `B = 16` CUDA-graph GEMM chunks (and `B <= 4` for the final
    /// tail chunk with LM head), keeping `blk.64` MTP KV warm in batched `B = 16` chunks.
    /// Returns the next token after `tokens` (the largest logit's, or under a
    /// sampler the one drawn for that position).
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] on empty prompt, context overflow, or CUDA error.
    pub fn prefill(&mut self, stream: &Stream, tokens: &[u32]) -> Result<u32, Refusal> {
        if tokens.is_empty() {
            return Err(shape("bonsai_prefill", "empty prompt"));
        }
        self.last_round = None;
        self.note_tokens(stream, tokens)?;
        let hid = self.cfg.hidden;
        let mut idx = 0_usize;

        // Wide Tensor Core CUDA-graph passes for all full chunks (skipped when deterministic
        // `SamePath` mode or a hot-swap LoRA adapter is active).
        let mut last_size = 0_usize;
        if self.active_lora.is_none() && !self.deterministic {
            for size in [self.prefill_batch, 128, 64, PREFILL_STEP] {
                if size > self.prefill_batch || size == last_size {
                    continue;
                }
                last_size = size;
                while tokens.len() - idx > size {
                    let chunk = tokens.get(idx..idx + size).ok_or(Refusal::Size)?;
                    self.run_trunk_batch(stream, chunk, false, false)?;
                    if self.mtp.is_some() {
                        self.run_mtp_kv_wide(stream, size)?;
                    }
                    self.pos += size;
                    self.mtp_pos = self.pos;
                    idx += size;
                }
            }
        }

        // Tail (1..=16 tokens) in B <= 4 chunks (or B = 1 in deterministic SamePath mode).
        let step_cap = if self.deterministic {
            1
        } else {
            MAX_DECODE_BATCH
        };
        while idx < tokens.len() {
            let chunk_len = (tokens.len() - idx).min(step_cap);
            let is_last = idx + chunk_len == tokens.len();
            let chunk = tokens.get(idx..idx + chunk_len).ok_or(Refusal::Size)?;
            let base_pos = self.pos;

            self.run_trunk_batch(stream, chunk, is_last, false)?;

            // Keep blk.64 MTP KV warm via KV-only catch-up (zero Q/FFN/LM-head cost!)
            if self.mtp.is_some() {
                for (k, &tok) in chunk.iter().enumerate() {
                    if k == 0 {
                        self.attn.copy_f32(
                            stream,
                            &mut self.scratch.mtp_h_in,
                            &self.scratch.pending_h,
                            0,
                            0,
                            hid,
                        )?;
                    } else {
                        self.attn.copy_f32(
                            stream,
                            &mut self.scratch.mtp_h_in,
                            &self.scratch.h_nextn_b,
                            0,
                            (k - 1) * hid,
                            hid,
                        )?;
                    }
                    let _ = self.run_mtp_step(stream, tok, base_pos + k, false)?;
                }
                // Save last row of h_nextn_b into pending_h
                self.attn.copy_f32(
                    stream,
                    &mut self.scratch.pending_h,
                    &self.scratch.h_nextn_b,
                    0,
                    (chunk_len - 1) * hid,
                    hid,
                )?;
            }
            self.pos += chunk_len;
            self.mtp_pos = self.pos;
            idx += chunk_len;

            if is_last {
                let ids = self.chosen(stream, chunk_len, self.pos + 1 - chunk_len)?;
                self.last_row = chunk_len - 1;
                return ids.last().copied().ok_or(Refusal::Size);
            }
        }
        Err(shape("bonsai_prefill", "unreachable"))
    }

    /// Lab profiling: enqueue one trunk pass (+ head) of `batch` tokens with direct
    /// launches (no graph) and a timed event after every kernel. Returns
    /// `(kernel, calls, total ms)` sorted by time, and the whole pass's GPU ms.
    /// It writes KV and GDN state at the current position like a real step, so call
    /// it only after a check run is finished with the engine.
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] on an invalid batch or a CUDA error.
    pub fn profile_trunk(
        &mut self,
        stream: &Stream,
        ctx: &Context,
        batch: usize,
        by_grid: bool,
    ) -> Result<(KernelTimes, f64), Refusal> {
        if batch == 0 || batch > self.max_prefill_batch {
            return Err(Refusal::Size);
        }
        let start = ctx.event()?;
        stream.synchronize()?;
        start.record_on(stream)?;
        crate::ffi::cuda::launch_profile_begin();
        // Prefill-sized batches take no logits and record no draft state, as in prefill.
        let decode = batch <= MAX_DECODE_BATCH;
        let record_spec = self.mtp.is_some() && batch > 1 && decode;
        let r = self.enqueue_trunk_batch(stream, batch, decode, record_spec);
        let evs = crate::ffi::cuda::launch_profile_take();
        r?;
        stream.synchronize()?;
        Self::aggregate_profile(&start, &evs, by_grid)
    }

    /// Lab: what the device reads in a second. Stretches of the output matrix are
    /// XOR-ed with next to no arithmetic ([`Ptq1CudaKernels::read_xor`]), `reps`
    /// launches a shape; each row is (CTAs, bytes a launch, GB/s). The weight
    /// kernels' own bytes a second are held against these.
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] on CUDA error.
    pub fn profile_read_ceiling(
        &self,
        stream: &Stream,
        reps: usize,
    ) -> Result<Vec<(usize, usize, f64)>, Refusal> {
        const SHAPES: [(usize, usize); 8] = [
            (80, 6 << 20),
            (80, 20 << 20),
            (272, 39 << 20),
            (1088, 39 << 20),
            (272, 256 << 20),
            (1088, 256 << 20),
            (3880, 256 << 20),
            (15520, 256 << 20),
        ];
        let total = self.output_w.len();
        let most = SHAPES.iter().map(|s| s.0).max().unwrap_or(1);
        let mut out = DeviceSlice::<u32>::zeroed(&self.ctx, most * READ_XOR_THREADS)?;
        let mut rows = Vec::with_capacity(SHAPES.len());
        for (ctas, want) in SHAPES {
            let words = want.min(total) / ctas / 4 / 512 * 512;
            if words == 0 {
                continue;
            }
            self.ptq1
                .read_xor(stream, &self.output_w, &mut out, ctas, words)?;
            stream.synchronize()?;
            let t = std::time::Instant::now();
            for _ in 0..reps {
                self.ptq1
                    .read_xor(stream, &self.output_w, &mut out, ctas, words)?;
            }
            stream.synchronize()?;
            let secs = t.elapsed().as_secs_f64();
            let bytes = ctas * words * 4;
            #[allow(clippy::cast_precision_loss, reason = "a lab rate")]
            rows.push((ctas, bytes, (bytes * reps) as f64 / secs / 1e9));
        }
        Ok(rows)
    }

    /// Lab: registers a thread of each weight-kernel entry ([`Ptq1CudaKernels::registers`]).
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] on CUDA error.
    pub fn profile_registers(&self) -> Result<Vec<(&'static str, i32)>, Refusal> {
        self.ptq1.registers()
    }

    /// Lab profiling: one MTP draft step (`blk.64` and the LM head) by direct launches,
    /// timed per kernel like [`Self::profile_trunk`]. Writes the MTP KV at the staged
    /// MTP position, as a real draft does.
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] on CUDA error.
    pub fn profile_mtp_draft(
        &mut self,
        stream: &Stream,
        ctx: &Context,
        by_grid: bool,
    ) -> Result<(KernelTimes, f64), Refusal> {
        if self.mtp.is_none() {
            return Err(shape("bonsai_mtp", "model has no MTP layer"));
        }
        let hid = self.cfg.hidden;
        self.attn.copy_f32(
            stream,
            &mut self.scratch.mtp_h_in,
            &self.scratch.pending_h,
            0,
            0,
            hid,
        )?;
        let start = ctx.event()?;
        stream.synchronize()?;
        start.record_on(stream)?;
        crate::ffi::cuda::launch_profile_begin();
        let r = self.enqueue_mtp_step(stream, true, MtpHSource::MtpHIn, MtpHDest::MtpHOut, None);
        let evs = crate::ffi::cuda::launch_profile_take();
        r?;
        stream.synchronize()?;
        Self::aggregate_profile(&start, &evs, by_grid)
    }

    fn aggregate_profile(
        start: &crate::ffi::cuda::Event,
        evs: &[crate::ffi::cuda::ProfiledLaunch],
        by_grid: bool,
    ) -> Result<(KernelTimes, f64), Refusal> {
        let mut agg: KernelTimes = Vec::new();
        let mut prev = start;
        for (name, grid, ev) in evs {
            let ms = f64::from(prev.elapsed_ms(ev)?);
            let label = if by_grid {
                format!("{name} grid={}x{}x{}", grid[0], grid[1], grid[2])
            } else {
                (*name).to_owned()
            };
            if let Some(e) = agg.iter_mut().find(|e| e.0 == label) {
                e.1 += 1;
                e.2 += ms;
            } else {
                agg.push((label, 1, ms));
            }
            prev = ev;
        }
        let total = match evs.last() {
            Some((_, _, last)) => f64::from(start.elapsed_ms(last)?),
            None => 0.0,
        };
        agg.sort_by(|a, b| b.2.total_cmp(&a.2));
        Ok((agg, total))
    }

    /// Plain single-token `B = 1` trunk step (exact reference path, updates MTP KV too).
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] on context overflow or CUDA error.
    pub fn step_plain(&mut self, stream: &Stream, tok: u32) -> Result<u32, Refusal> {
        let hid = self.cfg.hidden;
        let p = self.pos;
        self.run_trunk_batch(stream, &[tok], true, false)?;
        if self.mtp.is_some() {
            self.attn.copy_f32(
                stream,
                &mut self.scratch.mtp_h_in,
                &self.scratch.pending_h,
                0,
                0,
                hid,
            )?;
            let _ = self.run_mtp_step(stream, tok, p, false)?;
            self.attn.copy_f32(
                stream,
                &mut self.scratch.pending_h,
                &self.scratch.h_nextn_b,
                0,
                0,
                hid,
            )?;
        }
        self.pos += 1;
        self.mtp_pos = self.pos;
        let next = self
            .chosen(stream, 1, self.pos)?
            .first()
            .copied()
            .ok_or(Refusal::Size)?;
        self.last_row = 0;
        self.last_round = None;
        self.note_tokens(stream, &[next])?;
        Ok(next)
    }

    /// Lossless native speculative MTP decode step (`n_draft` in `1..=3`).
    ///
    /// 1. Chains `n_draft` greedy draft tokens from `blk.64` (`Q4_0`, ~0.35 ms/draft).
    /// 2. Verifies `[tok, d_1, ..., d_n]` in ONE batched `B = 1 + n_draft` trunk pass
    ///    (loading the `5.4 GB` of `PTQ1_0` weights ONCE for all `B` tokens!).
    /// 3. Accepts all matching drafts + 1 bonus token, rolling back only the 48 GDN
    ///    states if `n_accept < n_draft` and updating `blk.64` KV for accepted drafts.
    ///
    /// Every emitted token is **100% bit-identical** to `step_plain` greedy decode.
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] on invalid `n_draft`, context overflow, or CUDA error.
    pub fn step_mtp(
        &mut self,
        stream: &Stream,
        tok: u32,
        n_draft: usize,
    ) -> Result<Vec<u32>, Refusal> {
        self.step_mtp_until(stream, tok, n_draft, None)
    }

    /// [`Self::step_mtp_until`] with the draft count, up to `max_draft`, picked for
    /// this round by the engine's [`DraftPolicy`], which then learns from the round.
    ///
    /// # Errors
    ///
    /// As [`Self::step_mtp_until`].
    pub fn step_mtp_auto(
        &mut self,
        stream: &Stream,
        tok: u32,
        max_draft: usize,
        stop_tok: Option<u32>,
    ) -> Result<Vec<u32>, Refusal> {
        let k = self.draft_policy.pick(max_draft.min(MAX_DRAFT_LEN));
        let before = self.mtp_stats;
        let out = self.step_mtp_until(stream, tok, k, stop_tok)?;
        // A round cut short by `stop_tok` says nothing about the drafts after it.
        let drafted = self.mtp_stats.drafted - before.drafted;
        if drafted > 0 && stop_tok.is_none_or(|s| out.last() != Some(&s)) {
            self.draft_policy
                .observe(drafted, self.mtp_stats.accepted - before.accepted);
        }
        Ok(out)
    }

    /// Lossless speculative MTP step that stops accepting further drafts as soon as
    /// `stop_tok` (e.g., `</think>`) is emitted, leaving `stop_tok` as the last unconsumed
    /// token in the returned chunk so the caller can seamlessly switch into schema-guided
    /// decoding with exact KV/GDN alignment.
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] on invalid `n_draft`, context overflow, or CUDA error.
    pub fn step_mtp_until(
        &mut self,
        stream: &Stream,
        tok: u32,
        n_draft: usize,
        stop_tok: Option<u32>,
    ) -> Result<Vec<u32>, Refusal> {
        let avail = self.max_seq.saturating_sub(self.pos);
        if avail == 0 {
            return Err(shape("bonsai_mtp", "context full"));
        }
        // Never replay base MTP CUDA graphs while a hot-swap LoRA adapter,
        // deterministic `SamePath` mode, or a non-MTP checkpoint is active.
        let k_draft = if self.mtp.is_none() || self.has_active_lora() || self.deterministic {
            0
        } else {
            n_draft.min(MAX_DRAFT_LEN).min(avail.saturating_sub(1))
        };
        if k_draft == 0 {
            return Ok(vec![self.step_plain(stream, tok)?]);
        }

        let hid = self.cfg.hidden;
        let base_pos = self.pos;

        // Fast zero-sync fused CUDA Graph for ANY k_draft in 1..=MAX_DRAFT_LEN
        // (k_draft blk.64 drafts -> B = 1 + k_draft Tensor Core verify in ONE graph launch!)
        let pos_u32 = u32::try_from(base_pos).map_err(|_| Refusal::Size)?;
        stage(&self.host_stage, 0, &[tok])?;
        stage(&self.host_stage, STAGE_POS, &[pos_u32])?;
        self.scratch
            .tok_ids
            .upload_from(stream, (&self.host_stage, 0), 1)?;
        self.scratch
            .mtp_tok
            .upload_from(stream, (&self.host_stage, 0), 1)?;
        self.scratch
            .pos_dev
            .upload_from(stream, (&self.host_stage, STAGE_POS), 1)?;
        self.scratch
            .mtp_pos_dev
            .upload_from(stream, (&self.host_stage, STAGE_POS), 1)?;
        if self.sampled_draft
            && let Some((params, seed)) = self.sampler
        {
            #[allow(
                clippy::cast_possible_truncation,
                reason = "explicit low/high u32 split"
            )]
            let seed_words = [seed as u32, (seed >> 32) as u32];
            // Calibrated open-support proposal Q: removes top_p/min_p support truncation
            // on the 1-layer MTP head while sharpening 0.80x to match the 64-layer trunk's
            // logit sharpness (measured +6.2% over Q=P across 6 seeds; exact target P
            // is preserved identically by `verify_speculative_step`).
            let q_temp = (params.temp * 0.80).max(1e-4);
            let param_words = [q_temp, 1.0_f32, f32::NEG_INFINITY, 0.0_f32];
            stage(&self.host_stage, STAGE_DRAFT_SEED, &seed_words)?;
            stage(&self.host_stage, STAGE_DRAFT_PARAMS, &param_words)?;
            self.scratch.draft_seed_dev.upload_from(
                stream,
                (&self.host_stage, STAGE_DRAFT_SEED),
                2,
            )?;
            self.scratch.draft_params_dev.upload_from(
                stream,
                (&self.host_stage, STAGE_DRAFT_PARAMS),
                4,
            )?;
        }

        let bank = self.gdn_bank;
        let g_idx = k_draft - 1;
        if self
            .head
            .mtp_draft_verify
            .get(bank)
            .and_then(|b| b.get(g_idx))
            .is_some_and(Option::is_none)
        {
            let g = stream.capture(|s| {
                // Zero-copy ping-pong across all k_draft blk.64 steps:
                // step 0 reads pending_h -> writes mtp_h_out; odd steps read mtp_h_out -> mtp_h_in;
                // even steps read mtp_h_in -> mtp_h_out. Each step chains tok_ids[step+1], mtp_tok,
                // and mtp_pos_dev directly inside argmax_map_chain (greedy) or
                // draft_topk_sample_chain (exact lossless speculative sampling).
                for step in 0..k_draft {
                    let h_src = if step == 0 {
                        MtpHSource::PendingH
                    } else if step % 2 == 1 {
                        MtpHSource::MtpHOut
                    } else {
                        MtpHSource::MtpHIn
                    };
                    let h_dst = if step % 2 == 0 {
                        MtpHDest::MtpHOut
                    } else {
                        MtpHDest::MtpHIn
                    };
                    self.enqueue_mtp_step(s, true, h_src, h_dst, Some(step + 1))?;
                }
                self.enqueue_trunk_batch(s, 1 + k_draft, true, true)
            })?;
            if let Some(slot) = self
                .head
                .mtp_draft_verify
                .get_mut(bank)
                .and_then(|b| b.get_mut(g_idx))
            {
                *slot = Some(g);
            }
        }
        let t_round = self.round_timing.is_some().then(std::time::Instant::now);
        self.head
            .mtp_draft_verify
            .get(bank)
            .and_then(|b| b.get(g_idx))
            .and_then(Option::as_ref)
            .ok_or(Refusal::Size)?
            .launch(stream)?;
        let n_rows = 1 + k_draft;
        self.scratch
            .tok_ids
            .download_into(stream, (&self.host_stage, STAGE_RB_TOK), n_rows)?;

        let mut emitted = Vec::with_capacity(n_rows);
        let mut n_accept = 0_usize;
        let drafts: Vec<u32>;
        let ms_draft_verify: Option<f64>;

        if self.sampled_draft
            && let Some((params, seed)) = self.sampler
        {
            // Queue ALL tiny D2H copies into `host_stage` BEFORE the first `staged` read,
            // so target top-k, draft tokens, and draft Q probs/ids settle in ONE GPU sync.
            let k = self.top_k;
            let n_t = n_rows * k;
            let n_d = k_draft * k;
            self.scratch.topk_val.download_into(
                stream,
                (&self.host_stage, STAGE_RB_TOPK_V),
                n_t,
            )?;
            self.scratch
                .topk_id
                .download_into(stream, (&self.host_stage, STAGE_RB_TOPK_I), n_t)?;
            self.scratch.draft_q_prob.download_into(
                stream,
                (&self.host_stage, STAGE_RB_DQ_P),
                n_d,
            )?;
            self.scratch.draft_q_id.download_into(
                stream,
                (&self.host_stage, STAGE_RB_DQ_I),
                n_d,
            )?;

            let tok_all: Vec<u32> = staged(&self.host_stage, STAGE_RB_TOK, n_rows)?;
            let all_vals: Vec<f32> = staged(&self.host_stage, STAGE_RB_TOPK_V, n_t)?;
            let all_ids: Vec<u32> = staged(&self.host_stage, STAGE_RB_TOPK_I, n_t)?;
            let dq_probs: Vec<f32> = staged(&self.host_stage, STAGE_RB_DQ_P, n_d)?;
            let dq_ids: Vec<u32> = staged(&self.host_stage, STAGE_RB_DQ_I, n_d)?;
            ms_draft_verify = t_round.map(|t| t.elapsed().as_secs_f64() * 1000.0);
            drafts = tok_all.get(1..=k_draft).ok_or(Refusal::Size)?.to_vec();

            // 3. Exact lossless Leviathan/Chen rejection sampling + residual draw:
            //    mathematically identical marginal target distribution P at every position.
            let mut hit_stop = false;
            for (i, &d_tok) in drafts.iter().enumerate() {
                let t_vals = all_vals.get(i * k..(i + 1) * k).ok_or(Refusal::Size)?;
                let t_ids = all_ids.get(i * k..(i + 1) * k).ok_or(Refusal::Size)?;
                let q_p = dq_probs.get(i * k..(i + 1) * k).ok_or(Refusal::Size)?;
                let q_i = dq_ids.get(i * k..(i + 1) * k).ok_or(Refusal::Size)?;
                let pos_u = u64::try_from(base_pos + 1 + i).map_err(|_| Refusal::Size)?;
                let (v_tok, acc) = verify_speculative_step(
                    &params,
                    (t_vals, t_ids),
                    d_tok,
                    (q_p, q_i),
                    seed,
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
                let at = pick(&params, t_vals, uniform(seed, pos_u));
                emitted.push(*t_ids.get(at).ok_or(Refusal::Size)?);
            }
        } else {
            // Greedy mode: 100% bit-identical to `step_plain`.
            let verified = self.chosen(stream, n_rows, base_pos + 1)?;
            let tok_all: Vec<u32> = staged(&self.host_stage, STAGE_RB_TOK, n_rows)?;
            ms_draft_verify = t_round.map(|t| t.elapsed().as_secs_f64() * 1000.0);
            drafts = tok_all.get(1..=k_draft).ok_or(Refusal::Size)?.to_vec();

            // 3. Count lossless prefix matches (stopping cleanly right on `stop_tok` if hit)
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

        // 4. Roll back GDN state ONLY if fewer than all drafts were accepted, then flip ping-pong bank.
        let t_rb = self.round_timing.is_some().then(std::time::Instant::now);
        if n_accept < k_draft {
            self.rollback_gdn_and_replay(stream, n_accept, bank)?;
        }
        self.gdn_bank = bank ^ 1;
        let ms_rollback = match t_rb {
            Some(t) => {
                stream.synchronize()?;
                Some(t.elapsed().as_secs_f64() * 1000.0)
            }
            None => None,
        };
        let t_kv = self.round_timing.is_some().then(std::time::Instant::now);

        // 5. Refresh blk.64 MTP KV for ALL accepted drafts 1..=n_accept in ONE batched graph.
        //    (slot 0 at base_pos was already written with exact pending_h!)
        if n_accept > 0 {
            let acc_slice = drafts.get(..n_accept).ok_or(Refusal::Size)?;
            self.run_mtp_kv_accept(stream, acc_slice, base_pos + 1)?;
        }

        // Commit pending_h from row `n_accept` (the last accepted token's trunk hidden state)
        self.attn.copy_f32(
            stream,
            &mut self.scratch.pending_h,
            &self.scratch.h_nextn_b,
            0,
            n_accept * hid,
            hid,
        )?;
        self.pos += 1 + n_accept;
        self.mtp_pos = self.pos;
        if let (Some(t), Some(a), Some(b)) = (t_kv, ms_draft_verify, ms_rollback) {
            stream.synchronize()?;
            let c = t.elapsed().as_secs_f64() * 1000.0;
            if let Some(rt) = self.round_timing.as_mut() {
                rt.rounds += 1;
                rt.rollbacks += usize::from(n_accept < k_draft);
                rt.kv_accepts += usize::from(n_accept > 0);
                rt.draft_verify_ms += a;
                rt.rollback_ms += b;
                rt.kv_accept_ms += c;
            }
        }

        if let Some(log) = self.round_log.as_mut() {
            log.push((
                u8::try_from(k_draft).unwrap_or(u8::MAX),
                u8::try_from(n_accept).unwrap_or(u8::MAX),
            ));
        }
        self.note_tokens(stream, &emitted)?;
        self.mtp_stats.rounds += 1;
        self.mtp_stats.drafted += k_draft;
        self.mtp_stats.accepted += n_accept;
        self.mtp_stats.emitted += emitted.len();
        self.last_row = emitted.len().saturating_sub(1);
        self.last_round = Some((base_pos, n_accept));

        Ok(emitted)
    }

    /// The row of the last head pass that the token last handed out came from
    /// (the last token of a round, the one token of a plain step, the token a
    /// prefill ends with): where [`Self::read_logits_row`] finds its logits.
    #[must_use]
    pub const fn last_row(&self) -> usize {
        self.last_row
    }

    /// Takes back the tail of the draft round just made, so that of the drafts
    /// it kept only the first `keep` stay taken. The state is then as if the
    /// round had kept `keep` drafts: the token after them is not yet taken, and
    /// row `keep` of the round's logits ([`Self::read_logits_row`]) is the
    /// engine's word on it. For a caller that must refuse a token a round took
    /// (a schema guide). Only right after [`Self::step_mtp_until`] or
    /// [`Self::step_mtp_auto`], with `keep` no more than the round kept.
    ///
    /// # Errors
    ///
    /// `Shape` with no round to take back, or `keep` over what it kept; CUDA errors.
    pub fn rewind_round(&mut self, stream: &Stream, keep: usize) -> Result<(), Refusal> {
        let Some((base_pos, kept)) = self.last_round else {
            return Err(shape("bonsai_rewind", "no draft round to take back"));
        };
        if keep > kept {
            return Err(shape("bonsai_rewind", "more drafts than the round kept"));
        }
        if keep < kept {
            // Replay `1 + keep` tokens from the untouched pre-round bank (`gdn_bank ^ 1`)
            // into the live bank (`gdn_bank`); KV rows past the new position are overwritten
            // before any read.
            let src_bank = self.gdn_bank ^ 1;
            self.rollback_gdn_and_replay(stream, keep, src_bank)?;
            let hid = self.cfg.hidden;
            self.attn.copy_f32(
                stream,
                &mut self.scratch.pending_h,
                &self.scratch.h_nextn_b,
                0,
                keep * hid,
                hid,
            )?;
            self.pos = base_pos + 1 + keep;
            self.mtp_pos = self.pos;
            self.mtp_stats.accepted = self.mtp_stats.accepted.saturating_sub(kept - keep);
            self.mtp_stats.emitted = self.mtp_stats.emitted.saturating_sub(kept - keep);
            self.last_round = Some((base_pos, keep));
        }
        self.last_row = keep;
        Ok(())
    }

    /// Read one logit row (`vocab_size = 248,320` floats) from the last trunk step
    /// (for `SpeculativeGuide` constrained decoding, temperature sampling, or parity tests).
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] on out-of-range row or CUDA download error.
    pub fn read_logits_row(&self, stream: &Stream, row: usize) -> Result<Vec<f32>, Refusal> {
        if row >= MAX_DECODE_BATCH {
            return Err(shape("bonsai_logits", "row >= MAX_DECODE_BATCH"));
        }
        let v = self.cfg.vocab_size;
        let start = row.checked_mul(v).ok_or(Refusal::Size)?;
        self.scratch.logits_b.read_words_range_on(stream, start, v)
    }

    /// Page-locked bytes of one snapshot's state block: every GDN layer's
    /// `conv_hist` and `ssm_state`, then the pending hidden row.
    #[must_use]
    pub fn prefix_state_bytes(&self) -> usize {
        let words: usize = self
            .gdn_states
            .iter()
            .map(|st| st.conv_hist[0].len() + st.ssm_state[0].len())
            .sum();
        (words + self.scratch.pending_h.len()) * size_of::<f32>()
    }

    /// Host bytes one position's KV rows take in a snapshot: K and V of every KV
    /// head of the 16 attention layers (plus the MTP layer when present).
    #[must_use]
    pub const fn prefix_row_bytes(&self) -> usize {
        (self.attn_kv.len() + if self.mtp_kv.is_some() { 1 } else { 0 })
            * 2
            * self.cfg.num_kv_heads
            * BONSAI_KV_Q4_ROW_BYTES
    }

    /// Queue copies of the KV rows `from..to` between the device and `host`, whose
    /// first row is position `host_start`: per layer (attention, then optional MTP),
    /// K then V, per KV head.
    fn copy_rows(
        &self,
        stream: &Stream,
        host: &PinnedBytes,
        host_start: usize,
        (from, to): (usize, usize),
        to_host: bool,
    ) -> Result<(), Refusal> {
        let row = BONSAI_KV_Q4_ROW_BYTES;
        let host_rows = host.bytes() / self.prefix_row_bytes();
        if from < host_start || to > host_start + host_rows || to > self.max_seq {
            return Err(shape(
                "bonsai_prefix_rows",
                "rows outside the run or the cache",
            ));
        }
        if from >= to {
            return Ok(());
        }
        let len = (to - from) * row;
        let mut slot = 0_usize;
        for kv in self.attn_kv.iter().chain(self.mtp_kv.iter()) {
            for part in [&kv.k, &kv.v] {
                for head in 0..self.cfg.num_kv_heads {
                    let dev_off = (head * self.max_seq + from) * row;
                    let host_off = (slot * host_rows + (from - host_start)) * row;
                    if to_host {
                        part.buffer()
                            .download_async(stream, dev_off, (host, host_off), len)?;
                    } else {
                        part.buffer()
                            .upload_async(stream, dev_off, (host, host_off), len)?;
                    }
                    slot += 1;
                }
            }
        }
        Ok(())
    }

    /// Queue a snapshot of the committed prefix `0..self.pos` on `stream`, after
    /// its launches (no host wait): the recurrent state always, and with `rows` the
    /// KV rows below it. `share` names a held snapshot whose prompt agrees with
    /// this one on its first `common` tokens: its row runs inside that prefix are
    /// shared and only the rows after them are copied. `spare` is a state block to
    /// reuse ([`BonsaiPrefixSnapshot::into_state_block`]).
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] when page-locked memory or a copy is refused.
    pub fn snapshot_prefix(
        &self,
        stream: &Stream,
        share: Option<(&BonsaiPrefixSnapshot, usize)>,
        spare: Option<PinnedBytes>,
        rows: bool,
    ) -> Result<BonsaiPrefixSnapshot, Refusal> {
        let need = self.prefix_state_bytes();
        let state = match spare {
            Some(block) if block.bytes() == need => block,
            _ => self.ctx.pinned(need)?,
        };
        let mut off = 0_usize;
        let bank = self.gdn_bank;
        for st in &self.gdn_states {
            let conv = st.conv_hist.get(bank).ok_or(Refusal::Size)?;
            let ssm = st.ssm_state.get(bank).ok_or(Refusal::Size)?;
            for part in [conv, ssm] {
                part.download_into(stream, (&state, off), part.len())?;
                off += part.len() * size_of::<f32>();
            }
        }
        let pending = &self.scratch.pending_h;
        pending.download_into(stream, (&state, off), pending.len())?;

        let mut runs: Vec<Rc<KvRun>> = Vec::new();
        if rows {
            if let Some((base, common)) = share {
                let limit = common.min(self.pos);
                runs.extend(base.runs.iter().take_while(|r| r.end <= limit).cloned());
            }
            let start = runs.last().map_or(0, |r| r.end);
            if start < self.pos {
                let bytes = self
                    .ctx
                    .pinned((self.pos - start) * self.prefix_row_bytes())?;
                self.copy_rows(stream, &bytes, start, (start, self.pos), true)?;
                runs.push(Rc::new(KvRun {
                    start,
                    end: self.pos,
                    bytes,
                }));
            }
        }
        Ok(BonsaiPrefixSnapshot {
            pos: self.pos,
            state,
            runs,
        })
    }

    /// Return to `snap`: queue its state onto the device, and the KV rows the
    /// device does not already hold. `device_valid` says the device rows
    /// `0..device_valid` were written for this same prefix and nothing has
    /// overwritten them since.
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] for a snapshot of another engine shape, for rows that
    /// are neither on the device nor in the snapshot, or when a copy is refused.
    pub fn restore_prefix(
        &mut self,
        stream: &Stream,
        snap: &BonsaiPrefixSnapshot,
        device_valid: usize,
    ) -> Result<(), Refusal> {
        if snap.pos > self.max_seq || snap.state.bytes() != self.prefix_state_bytes() {
            return Err(shape("bonsai_restore", "snapshot incompatible with engine"));
        }
        self.last_round = None;
        if !snap.restorable(device_valid) {
            return Err(shape(
                "bonsai_restore",
                "rows neither on the device nor in the snapshot",
            ));
        }
        let mut off = 0_usize;
        for st in &self.gdn_states {
            for part in [&st.conv_hist[0], &st.ssm_state[0]] {
                part.upload_from(stream, (&snap.state, off), part.len())?;
                off += part.len() * size_of::<f32>();
            }
        }
        self.gdn_bank = 0;
        let pending = &self.scratch.pending_h;
        pending.upload_from(stream, (&snap.state, off), pending.len())?;
        let from = device_valid.min(snap.pos);
        for run in &snap.runs {
            let span = (run.start.max(from), run.end.min(snap.pos));
            self.copy_rows(stream, &run.bytes, run.start, span, false)?;
        }
        self.pos = snap.pos;
        self.mtp_pos = snap.pos;
        Ok(())
    }

    /// Canonical 32-byte SHA-256 checkpoint fingerprint shared across CUDA and Metal.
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
    /// [`crate::snapshot::RawBonsaiSnapshot`] ready for `.slipsnap` encoding,
    /// using bounded chunked pinned staging (`<= 5 MiB` peak pinned RAM at any
    /// context length up to 262K).
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] on token-length mismatch or CUDA copy error.
    #[allow(
        clippy::too_many_lines,
        reason = "bounded chunked D2H transfer for GDN states and Q4 KV rows"
    )]
    pub fn snapshot_raw(
        &self,
        stream: &Stream,
        tokens: &[u32],
        scope_digest: [u8; 32],
    ) -> Result<crate::snapshot::RawBonsaiSnapshot, Refusal> {
        const KV_CHUNK_ROWS: usize = 256;

        if tokens.len() != self.pos {
            return Err(shape("bonsai_snapshot_raw", "tokens length != engine pos"));
        }
        let bank = self.gdn_bank;
        let max_gdn_b = self
            .gdn_states
            .iter()
            .map(|st| {
                st.conv_hist[0]
                    .len()
                    .max(st.ssm_state[0].len())
                    .saturating_mul(size_of::<f32>())
            })
            .max()
            .unwrap_or(0);
        let ph_b = self.scratch.pending_h.len() * size_of::<f32>();
        let state_stage = self.ctx.pinned(max_gdn_b.max(ph_b).max(4096))?;

        let mut gdn_conv = Vec::with_capacity(self.gdn_states.len());
        let mut gdn_ssm = Vec::with_capacity(self.gdn_states.len());
        for st in &self.gdn_states {
            let conv = st.conv_hist.get(bank).ok_or(Refusal::Size)?;
            let conv_b = conv.len() * size_of::<f32>();
            conv.download_into(stream, (&state_stage, 0), conv.len())?;
            let mut c = vec![0_u8; conv_b];
            state_stage.read(0, &mut c)?;
            gdn_conv.push(c);

            let ssm = st.ssm_state.get(bank).ok_or(Refusal::Size)?;
            let ssm_b = ssm.len() * size_of::<f32>();
            ssm.download_into(stream, (&state_stage, 0), ssm.len())?;
            let mut s = vec![0_u8; ssm_b];
            state_stage.read(0, &mut s)?;
            gdn_ssm.push(s);
        }
        let has_mtp = self.mtp.is_some();
        let pending_h = if has_mtp {
            let pending = &self.scratch.pending_h;
            pending.download_into(stream, (&state_stage, 0), pending.len())?;
            let mut buf = vec![0_u8; ph_b];
            state_stage.read(0, &mut buf)?;
            buf
        } else {
            Vec::new()
        };
        drop(state_stage);

        let nkv = self.cfg.num_kv_heads;
        let head_b = self.pos * BONSAI_KV_Q4_ROW_BYTES;
        let layer_b = nkv * head_b;
        let mut kv_k: Vec<Vec<u8>> = (0..self.attn_kv.len())
            .map(|_| vec![0_u8; layer_b])
            .collect();
        let mut kv_v: Vec<Vec<u8>> = (0..self.attn_kv.len())
            .map(|_| vec![0_u8; layer_b])
            .collect();
        let mut mtp_kv_k = if has_mtp {
            vec![0_u8; layer_b]
        } else {
            Vec::new()
        };
        let mut mtp_kv_v = if has_mtp {
            vec![0_u8; layer_b]
        } else {
            Vec::new()
        };

        if self.pos > 0 {
            let mut start = 0_usize;
            while start < self.pos {
                let end = (start + KV_CHUNK_ROWS).min(self.pos);
                let chunk_rows = end - start;
                let chunk_b = chunk_rows * BONSAI_KV_Q4_ROW_BYTES;
                let kv_stage = self.ctx.pinned(chunk_rows * self.prefix_row_bytes())?;
                self.copy_rows(stream, &kv_stage, start, (start, end), true)?;
                kv_stage.settle()?;

                let mut slot = 0_usize;
                for (kl, vl) in kv_k.iter_mut().zip(&mut kv_v) {
                    for h in 0..nkv {
                        let dst_off = h * head_b + start * BONSAI_KV_Q4_ROW_BYTES;
                        let dst = kl
                            .get_mut(dst_off..dst_off + chunk_b)
                            .ok_or(Refusal::Size)?;
                        kv_stage.read(slot * chunk_b, dst)?;
                        slot += 1;
                    }
                    for h in 0..nkv {
                        let dst_off = h * head_b + start * BONSAI_KV_Q4_ROW_BYTES;
                        let dst = vl
                            .get_mut(dst_off..dst_off + chunk_b)
                            .ok_or(Refusal::Size)?;
                        kv_stage.read(slot * chunk_b, dst)?;
                        slot += 1;
                    }
                }
                if has_mtp {
                    for h in 0..nkv {
                        let dst_off = h * head_b + start * BONSAI_KV_Q4_ROW_BYTES;
                        let dst = mtp_kv_k
                            .get_mut(dst_off..dst_off + chunk_b)
                            .ok_or(Refusal::Size)?;
                        kv_stage.read(slot * chunk_b, dst)?;
                        slot += 1;
                    }
                    for h in 0..nkv {
                        let dst_off = h * head_b + start * BONSAI_KV_Q4_ROW_BYTES;
                        let dst = mtp_kv_v
                            .get_mut(dst_off..dst_off + chunk_b)
                            .ok_or(Refusal::Size)?;
                        kv_stage.read(slot * chunk_b, dst)?;
                        slot += 1;
                    }
                }
                start = end;
            }
        }

        Ok(crate::snapshot::RawBonsaiSnapshot {
            model_fingerprint_sha256: self.model_fingerprint,
            scope_digest,
            tokens: tokens.to_vec(),
            layout: self.snapshot_layout(),
            gdn_conv,
            gdn_ssm,
            kv_k,
            kv_v,
            pending_h,
            mtp_kv_k,
            mtp_kv_v,
        })
    }

    /// Restore a verified [`crate::snapshot::RawBonsaiSnapshot`] onto the CUDA device
    /// using bounded chunked pinned staging (`<= 5 MiB` peak pinned RAM).
    ///
    /// Validates every fingerprint, layout, and tensor byte length BEFORE mutating
    /// any GPU buffer.
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] on fingerprint/layout/size mismatch or CUDA copy failure.
    #[allow(
        clippy::too_many_lines,
        reason = "fail-closed validation plus bounded chunked H2D restore"
    )]
    pub fn restore_raw(
        &mut self,
        stream: &Stream,
        raw: &crate::snapshot::RawBonsaiSnapshot,
    ) -> Result<(), Refusal> {
        const KV_CHUNK_ROWS: usize = 256;

        let pos = raw.tokens.len();
        if raw.model_fingerprint_sha256 != self.model_fingerprint
            || raw.layout != self.snapshot_layout()
            || pos > self.max_seq
            || raw.gdn_conv.len() != self.gdn_states.len()
            || raw.gdn_ssm.len() != self.gdn_states.len()
            || raw.kv_k.len() != self.attn_kv.len()
            || raw.kv_v.len() != self.attn_kv.len()
        {
            return Err(shape(
                "bonsai_restore_raw",
                "snapshot incompatible with engine",
            ));
        }
        for (i, st) in self.gdn_states.iter().enumerate() {
            let c = raw.gdn_conv.get(i).ok_or(Refusal::Size)?;
            let s = raw.gdn_ssm.get(i).ok_or(Refusal::Size)?;
            let conv_b = st.conv_hist[0].len() * size_of::<f32>();
            let ssm_b = st.ssm_state[0].len() * size_of::<f32>();
            if c.len() != conv_b || s.len() != ssm_b {
                return Err(shape(
                    "bonsai_restore_raw",
                    "gdn state byte length mismatch",
                ));
            }
        }
        let has_mtp = self.mtp.is_some();
        let ph_b = self.scratch.pending_h.len() * size_of::<f32>();
        let nkv = self.cfg.num_kv_heads;
        let head_b = pos * BONSAI_KV_Q4_ROW_BYTES;
        let layer_b = nkv * head_b;
        for (kl, vl) in raw.kv_k.iter().zip(&raw.kv_v) {
            if kl.len() != layer_b || vl.len() != layer_b {
                return Err(shape("bonsai_restore_raw", "kv layer byte length mismatch"));
            }
        }
        if has_mtp {
            if raw.pending_h.len() != ph_b {
                return Err(shape(
                    "bonsai_restore_raw",
                    "pending_h byte length mismatch",
                ));
            }
            if raw.mtp_kv_k.len() != layer_b || raw.mtp_kv_v.len() != layer_b {
                return Err(shape("bonsai_restore_raw", "mtp kv byte length mismatch"));
            }
        } else if !raw.pending_h.is_empty() || !raw.mtp_kv_k.is_empty() || !raw.mtp_kv_v.is_empty()
        {
            return Err(shape(
                "bonsai_restore_raw",
                "unexpected mtp payload for non-MTP engine",
            ));
        }

        // All sizes validated; now stream onto GPU in bounded <= 5 MiB pinned chunks.
        self.last_round = None;
        let max_gdn_b = self
            .gdn_states
            .iter()
            .map(|st| {
                st.conv_hist[0]
                    .len()
                    .max(st.ssm_state[0].len())
                    .saturating_mul(size_of::<f32>())
            })
            .max()
            .unwrap_or(0);
        let state_stage = self.ctx.pinned(max_gdn_b.max(ph_b).max(4096))?;
        for (i, st) in self.gdn_states.iter().enumerate() {
            let c = raw.gdn_conv.get(i).ok_or(Refusal::Size)?;
            state_stage.write(0, c)?;
            st.conv_hist[0].upload_from(stream, (&state_stage, 0), st.conv_hist[0].len())?;
            state_stage.settle()?;

            let s = raw.gdn_ssm.get(i).ok_or(Refusal::Size)?;
            state_stage.write(0, s)?;
            st.ssm_state[0].upload_from(stream, (&state_stage, 0), st.ssm_state[0].len())?;
            state_stage.settle()?;
        }
        if has_mtp {
            state_stage.write(0, &raw.pending_h)?;
            self.scratch.pending_h.upload_from(
                stream,
                (&state_stage, 0),
                self.scratch.pending_h.len(),
            )?;
            state_stage.settle()?;
        }
        drop(state_stage);

        if pos > 0 {
            let mut start = 0_usize;
            while start < pos {
                let end = (start + KV_CHUNK_ROWS).min(pos);
                let chunk_rows = end - start;
                let chunk_b = chunk_rows * BONSAI_KV_Q4_ROW_BYTES;
                let kv_stage = self.ctx.pinned(chunk_rows * self.prefix_row_bytes())?;

                let mut slot = 0_usize;
                for (kl, vl) in raw.kv_k.iter().zip(&raw.kv_v) {
                    for h in 0..nkv {
                        let src_off = h * head_b + start * BONSAI_KV_Q4_ROW_BYTES;
                        let src = kl.get(src_off..src_off + chunk_b).ok_or(Refusal::Size)?;
                        kv_stage.write(slot * chunk_b, src)?;
                        slot += 1;
                    }
                    for h in 0..nkv {
                        let src_off = h * head_b + start * BONSAI_KV_Q4_ROW_BYTES;
                        let src = vl.get(src_off..src_off + chunk_b).ok_or(Refusal::Size)?;
                        kv_stage.write(slot * chunk_b, src)?;
                        slot += 1;
                    }
                }
                if has_mtp {
                    for h in 0..nkv {
                        let src_off = h * head_b + start * BONSAI_KV_Q4_ROW_BYTES;
                        let src = raw
                            .mtp_kv_k
                            .get(src_off..src_off + chunk_b)
                            .ok_or(Refusal::Size)?;
                        kv_stage.write(slot * chunk_b, src)?;
                        slot += 1;
                    }
                    for h in 0..nkv {
                        let src_off = h * head_b + start * BONSAI_KV_Q4_ROW_BYTES;
                        let src = raw
                            .mtp_kv_v
                            .get(src_off..src_off + chunk_b)
                            .ok_or(Refusal::Size)?;
                        kv_stage.write(slot * chunk_b, src)?;
                        slot += 1;
                    }
                }
                self.copy_rows(stream, &kv_stage, start, (start, end), false)?;
                kv_stage.settle()?;
                start = end;
            }
        }

        stream.synchronize()?;
        self.gdn_bank = 0;
        self.pos = pos;
        self.mtp_pos = pos;
        Ok(())
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "GPU integration tests over small fixed shapes"
)]
mod tests {
    use super::*;

    #[test]
    fn draft_rows_hold_the_tokens_seen_most_lately() {
        let mut rows = DraftRows::new(100, 32);
        // It starts as the first 32 tokens, each in its own row.
        assert_eq!(rows.tok_of, (0..32).collect::<Vec<u32>>());
        assert_eq!(rows.touch(5), None);
        assert_eq!(rows.touch(100), None, "no such token");

        // A token it lacks takes a never-used row, the last of them, and the
        // token that row held has none any more.
        assert_eq!(rows.touch(50), Some(31));
        assert_eq!(rows.tok_of.get(31), Some(&50));
        assert_eq!(rows.row_of.get(50), Some(&31));
        assert_eq!(rows.row_of.get(31), Some(&u32::MAX));
        assert_eq!(rows.touch(50), None, "it has a row now");
        assert_eq!(
            rows.touch(31),
            Some(30),
            "the token put out comes back into the next unused row"
        );

        // Use every row, oldest first 0, 1, 2, ...; then each new token takes the
        // row unused longest, and a token used again is spared.
        let held: Vec<u32> = rows.tok_of.clone();
        for &tok in &held {
            assert_eq!(rows.touch(tok), None);
        }
        assert_eq!(rows.touch(held[0]), None);
        assert_eq!(
            rows.touch(60),
            Some(1),
            "row 0 was used again, so row 1 is the oldest"
        );
        assert_eq!(rows.touch(61), Some(2));
        assert_eq!(
            rows.row_of.get(usize::try_from(held[1]).unwrap()),
            Some(&u32::MAX)
        );

        // Every token with a row is in exactly that row, and nothing else is.
        for (tok, &row) in rows.row_of.iter().enumerate() {
            if row != u32::MAX {
                assert_eq!(
                    rows.tok_of.get(row as usize).copied(),
                    u32::try_from(tok).ok()
                );
            }
        }
        assert_eq!(rows.row_of.iter().filter(|&&r| r != u32::MAX).count(), 32);
    }

    #[test]
    fn draft_policy_follows_how_the_drafts_fare() {
        // Fresh, it drafts a chain of several (a draft is cheap beside a trunk pass),
        // never the least.
        let fresh = DraftPolicy::default();
        let start = fresh.pick(MAX_DRAFT_LEN);
        assert!((4..=MAX_DRAFT_LEN).contains(&start), "start {start}");
        assert_eq!(fresh.pick(1), 1);
        assert_eq!(fresh.pick(0), 1);

        // Chains that hold every time earn the longest chain.
        let mut easy = fresh;
        for _ in 0..64 {
            let k = easy.pick(MAX_DRAFT_LEN);
            easy.observe(k, k);
        }
        assert_eq!(easy.pick(MAX_DRAFT_LEN), MAX_DRAFT_LEN);
        assert_eq!(easy.pick(3), 3);

        // First drafts refused every time bring it down to one draft, and it
        // stays there: a place it no longer tries drifts back to the prior, which
        // alone does not pay behind a first draft that fails.
        let mut hard = easy;
        for _ in 0..200 {
            let k = hard.pick(MAX_DRAFT_LEN);
            hard.observe(k, 0);
        }
        assert_eq!(hard.pick(MAX_DRAFT_LEN), 1);

        // And it comes back when the drafts hold again.
        for _ in 0..200 {
            let k = hard.pick(MAX_DRAFT_LEN);
            hard.observe(k, k);
        }
        assert_eq!(hard.pick(MAX_DRAFT_LEN), MAX_DRAFT_LEN);

        // A chain that always breaks at its third draft is cut to two, bar the
        // rounds that try the third again (about one in five, a draft being cheap).
        let mut third = fresh;
        let mut twos = 0_usize;
        for round in 0..400 {
            let k = third.pick(MAX_DRAFT_LEN);
            third.observe(k, k.min(2));
            twos += usize::from(round >= 100 && k == 2);
        }
        assert!(twos >= 210, "two drafts in {twos} of the last 300 rounds");
    }

    #[test]
    #[ignore = "needs an NVIDIA GPU and SLIPSTONE_TEST_BONSAI_GGUF"]
    fn cuda_bonsai25_real_gguf_loads_and_matches_plain_vs_mtp_parity() {
        use crate::ffi::cuda::Cuda;
        use std::time::Instant;

        let Some(path_buf) =
            std::env::var_os("SLIPSTONE_TEST_BONSAI_GGUF").map(std::path::PathBuf::from)
        else {
            return;
        };
        let path = path_buf.as_path();
        if !path.exists() {
            return;
        }
        let cuda = Cuda::load().unwrap();
        let dev = cuda.device(0).unwrap();
        let ctx = dev.context().unwrap();
        let stream = ctx.stream().unwrap();

        let ctx_len = std::env::var("SLIPSTONE_TEST_BONSAI_CTX")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(262_144);
        let t0 = Instant::now();
        let mut eng = BonsaiCudaEngine::load(&ctx, path, ctx_len).unwrap();
        let load_s = t0.elapsed().as_secs_f64();
        let vram_gib = eng.vram_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
        eprintln!("Bonsai 2.5 27B loaded @ {ctx_len} ctx in {load_s:.2}s, VRAM={vram_gib:.2} GiB");

        let tok = super::super::bonsai_tok::BonsaiTokenizer::from_gguf(path).unwrap();
        let prompt = tok.encode(
            "<|im_start|>user\nWrite hello world in Rust.<|im_end|>\n<|im_start|>assistant\n<think>\n",
        );

        // 1. Plain decode 32 tokens
        eng.reset(&stream).unwrap();
        let mut cur = eng.prefill(&stream, &prompt).unwrap();
        let mut plain_toks = vec![cur];
        let tp0 = Instant::now();
        for _ in 0..31 {
            cur = eng.step_plain(&stream, cur).unwrap();
            plain_toks.push(cur);
        }
        stream.synchronize().unwrap();
        let plain_tps = 31.0 / tp0.elapsed().as_secs_f64();

        // 2. Speculative MTP (n_draft = 3) decode 32 tokens
        eng.reset(&stream).unwrap();
        let mut cur_m = eng.prefill(&stream, &prompt).unwrap();
        let mut mtp_toks = vec![cur_m];
        let tm0 = Instant::now();
        while mtp_toks.len() < plain_toks.len() {
            let chunk = eng.step_mtp(&stream, cur_m, 3).unwrap();
            for &t in &chunk {
                if mtp_toks.len() < plain_toks.len() {
                    mtp_toks.push(t);
                }
            }
            cur_m = *chunk.last().unwrap();
        }
        stream.synchronize().unwrap();
        let mtp_tps = (mtp_toks.len() - 1) as f64 / tm0.elapsed().as_secs_f64();

        eprintln!(
            "Plain={plain_tps:.1} tok/s | MTP(n=3)={mtp_tps:.1} tok/s | stats={:?}",
            eng.mtp_stats
        );
        eprintln!("Plain first 12: {:?}", &plain_toks[..12]);
        eprintln!("MTP   first 12: {:?}", &mtp_toks[..12]);
        eprintln!("Decoded: {:?}", tok.decode(&plain_toks));
        assert_eq!(
            plain_toks, mtp_toks,
            "MTP speculative decode MUST be 100% bit-identical to plain decode"
        );
    }

    #[test]
    #[ignore = "needs an NVIDIA GPU and SLIPSTONE_TEST_BONSAI_GGUF"]
    fn cuda_bonsai25_sampled_mtp_matches_exact_target_distribution() {
        use super::super::bonsai_sample::{SampleParams, probs};
        use crate::ffi::cuda::Cuda;
        use std::collections::HashMap;

        let Some(path_buf) =
            std::env::var_os("SLIPSTONE_TEST_BONSAI_GGUF").map(std::path::PathBuf::from)
        else {
            return;
        };
        let path = path_buf.as_path();
        if !path.exists() {
            return;
        }
        let cuda = Cuda::load().unwrap();
        let dev = cuda.device(0).unwrap();
        let ctx = dev.context().unwrap();
        let stream = ctx.stream().unwrap();
        let mut eng = BonsaiCudaEngine::load(&ctx, path, 4096).unwrap();
        let tok = super::super::bonsai_tok::BonsaiTokenizer::from_gguf(path).unwrap();

        let prompt = tok.encode(
            "<|im_start|>user\nBrainstorm a creative name for a new Rust networking library.<|im_end|>\n<|im_start|>assistant\n<think>\n",
        );
        eng.reset(&stream).unwrap();
        let mut cur = eng.prefill(&stream, &prompt).unwrap();

        // Advance greedily for 40 steps and pick the highest-entropy position (lowest p[0]
        // with >= 3 active tokens under SampleParams::MODEL).
        let params = SampleParams::MODEL;
        let topk_dist = |logits: &[f32]| -> (Vec<u32>, Vec<f64>) {
            let mut pairs: Vec<(u32, f32)> = logits
                .iter()
                .enumerate()
                .map(|(i, &v)| (i as u32, v))
                .collect();
            pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            pairs.truncate(params.top_k);
            let vals: Vec<f32> = pairs.iter().map(|&(_, v)| v).collect();
            let p = probs(&params, &vals);
            let ids: Vec<u32> = pairs.iter().take(p.len()).map(|&(id, _)| id).collect();
            (ids, p)
        };

        let mut best_snap = eng.snapshot_prefix(&stream, None, None, true).unwrap();
        let mut feed_tok = cur;
        let mut p0_ids = Vec::new();
        let mut p0_probs = Vec::new();
        let mut best_top_p = 2.0_f64;
        for _ in 0..40 {
            let s_before = eng.snapshot_prefix(&stream, None, None, true).unwrap();
            let next = eng.step_plain(&stream, cur).unwrap();
            let logits = eng.read_logits_row(&stream, 0).unwrap();
            let (ids, p) = topk_dist(&logits);
            if p.len() >= 3 && p[0] < best_top_p {
                best_top_p = p[0];
                best_snap = s_before;
                feed_tok = cur;
                p0_ids = ids;
                p0_probs = p;
                if best_top_p <= 0.45 {
                    break;
                }
            }
            cur = next;
        }
        let snap = best_snap;
        assert!(
            p0_ids.len() >= 3,
            "failed to find a multi-token entropy position within 40 steps"
        );
        eprintln!(
            "Target P0 at pos={} (support={}): top5={:?}",
            snap.pos,
            p0_ids.len(),
            p0_ids
                .iter()
                .zip(p0_probs.iter())
                .take(5)
                .map(|(&id, &pr)| (id, tok.decode(&[id]), (pr * 1000.0).round() / 1000.0))
                .collect::<Vec<_>>()
        );

        // Exact conditional target P1(. | top_tok) at pos + 1
        let top_tok = p0_ids[0];
        eng.restore_prefix(&stream, &snap, snap.pos).unwrap();
        let _ = eng.step_plain(&stream, feed_tok).unwrap();
        let _ = eng.step_plain(&stream, top_tok).unwrap();
        let logits1 = eng.read_logits_row(&stream, 0).unwrap();
        let (p1_ids, p1_probs) = topk_dist(&logits1);
        eprintln!(
            "Target P1(. | top_tok={top_tok}) (support={}): top5={:?}",
            p1_ids.len(),
            p1_ids
                .iter()
                .zip(p1_probs.iter())
                .take(5)
                .map(|(&id, &pr)| (id, tok.decode(&[id]), (pr * 1000.0).round() / 1000.0))
                .collect::<Vec<_>>()
        );

        // Run N = 1,000 distinct seeds through sampled `step_mtp(d=7)` from `snap`.
        eng.set_sampled_draft(true);
        let n_trials = 1_000_usize;
        let mut c0: HashMap<u32, usize> = HashMap::new();
        let mut c1_accepted: HashMap<u32, usize> = HashMap::new();
        let mut n1_accepted = 0_usize;
        let mut oos0 = 0_usize;
        let mut oos1 = 0_usize;
        for s in 0..n_trials {
            let seed = 0x1234_5678_9abc_def0_u64.wrapping_add(s as u64);
            eng.set_sampler(Some((params, seed))).unwrap();
            eng.restore_prefix(&stream, &snap, snap.pos).unwrap();
            let chunk = eng.step_mtp(&stream, feed_tok, 7).unwrap();
            let t0 = chunk[0];
            if !p0_ids.contains(&t0) {
                oos0 += 1;
            }
            *c0.entry(t0).or_insert(0) += 1;
            if t0 == top_tok && chunk.len() >= 2 {
                let t1 = chunk[1];
                if !p1_ids.contains(&t1) {
                    oos1 += 1;
                }
                *c1_accepted.entry(t1).or_insert(0) += 1;
                n1_accepted += 1;
            }
        }
        assert_eq!(oos0, 0, "slot 0 emitted {oos0} out-of-support tokens!");
        assert_eq!(oos1, 0, "slot 1 emitted {oos1} out-of-support tokens!");

        let mut max_err0 = 0.0_f64;
        let mut chi2_0 = 0.0_f64;
        let mut tvd0 = 0.0_f64;
        for (&id, &want) in p0_ids.iter().zip(p0_probs.iter()) {
            let obs = *c0.get(&id).unwrap_or(&0) as f64;
            let exp = want * n_trials as f64;
            let got = obs / n_trials as f64;
            max_err0 = max_err0.max((got - want).abs());
            tvd0 += 0.5 * (got - want).abs();
            if exp >= 5.0 {
                chi2_0 += (obs - exp).powi(2) / exp;
            }
            eprintln!("  P0 tok={id:6} want={want:.4} got={got:.4} ({obs:.0}/{n_trials})");
        }
        eprintln!(
            "SLOT 0 (N={n_trials}): max_err={max_err0:.4}, TVD={tvd0:.4}, chi2={chi2_0:.2}, stats={:?}",
            eng.mtp_stats
        );

        let mut max_err1 = 0.0_f64;
        let mut tvd1 = 0.0_f64;
        for (&id, &want) in p1_ids.iter().zip(p1_probs.iter()) {
            let obs = *c1_accepted.get(&id).unwrap_or(&0) as f64;
            let got = obs / n1_accepted.max(1) as f64;
            max_err1 = max_err1.max((got - want).abs());
            tvd1 += 0.5 * (got - want).abs();
            eprintln!("  P1 tok={id:6} want={want:.4} got={got:.4} ({obs:.0}/{n1_accepted})");
        }
        eprintln!("SLOT 1 accepted (N={n1_accepted}): max_err={max_err1:.4}, TVD={tvd1:.4}");

        assert!(
            max_err0 < 0.045,
            "slot 0 distribution mismatch: max_err={max_err0:.4}, chi2={chi2_0:.2}"
        );
        assert!(
            n1_accepted >= 100 && max_err1 < 0.09,
            "slot 1 conditional distribution mismatch: N={n1_accepted}, max_err={max_err1:.4}"
        );
    }

    #[test]
    #[ignore = "needs an NVIDIA GPU and SLIPSTONE_TEST_LOYAL_GGUF"]
    fn cuda_loyal_6gb_real_gguf_loads_generates_and_snapshots() {
        use crate::ffi::cuda::Cuda;
        use crate::snapshot::{CodecProfile, decode_slipsnap, encode_slipsnap};
        use std::time::Instant;

        let Some(path_os) = std::env::var_os("SLIPSTONE_TEST_LOYAL_GGUF") else {
            return;
        };
        let path_buf = std::path::PathBuf::from(path_os);
        let path = path_buf.as_path();
        assert!(
            path.exists(),
            "Loyal 6GB GGUF missing at {}",
            path.display()
        );
        let cuda = Cuda::load().unwrap();
        let dev = cuda.device(0).unwrap();
        let ctx = dev.context().unwrap();
        let stream = ctx.stream().unwrap();

        let (free_b, total_b) = ctx.memory().unwrap();
        eprintln!(
            "CUDA before load: free={:.0} MiB / total={:.0} MiB",
            free_b as f64 / (1024.0 * 1024.0),
            total_b as f64 / (1024.0 * 1024.0)
        );
        let ctx_len = std::env::var("SLIPSTONE_TEST_LOYAL_CTX")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(640);
        let t0 = Instant::now();
        let mut eng = BonsaiCudaEngine::load(&ctx, path, ctx_len).unwrap();
        let load_s = t0.elapsed().as_secs_f64();
        let vram_gib = eng.vram_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
        assert!(!eng.has_mtp(), "Loyal 6GB has no MTP layer");
        eprintln!("Loyal 6GB loaded @ {ctx_len} ctx in {load_s:.2}s, VRAM={vram_gib:.2} GiB");

        let tok = super::super::bonsai_tok::BonsaiTokenizer::from_gguf(path).unwrap();
        let prompt = tok.encode(
            "<|im_start|>user\nWrite a concise Rust function is_prime(n: u64) -> bool.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        );

        // Warm up B=1 decode graph + verify coherent generation
        eng.reset(&stream).unwrap();
        let first = eng.prefill(&stream, &prompt).unwrap();
        let snap_raw = eng.snapshot_raw(&stream, &prompt, [0_u8; 32]).unwrap();
        assert!(!snap_raw.layout.has_mtp);
        let encoded = encode_slipsnap(&snap_raw, CodecProfile::Lossless).unwrap();
        let (_hdr, decoded_snap) = decode_slipsnap(
            &encoded.bytes,
            &eng.model_fingerprint(),
            eng.snapshot_layout(),
            &[0_u8; 32],
        )
        .unwrap();
        assert_eq!(decoded_snap.tokens, prompt);

        let mut cur = first;
        let mut toks = vec![cur];
        let _ = eng.step_plain(&stream, cur).unwrap(); // capture B=1 decode graph
        stream.synchronize().unwrap();

        // Restore from .slipsnap and verify bit-identical greedy trajectory + measure steady-state tok/s!
        eng.restore_raw(&stream, &decoded_snap).unwrap();
        cur = first;
        toks.clear();
        toks.push(cur);
        let td0 = Instant::now();
        for _ in 0..63 {
            cur = eng.step_plain(&stream, cur).unwrap();
            toks.push(cur);
        }
        stream.synchronize().unwrap();
        let decode_tps = 63.0 / td0.elapsed().as_secs_f64();

        // Verify .slipsnap restore matches fresh prefill trajectory token-for-token
        eng.reset(&stream).unwrap();
        let first2 = eng.prefill(&stream, &prompt).unwrap();
        let mut cur2 = first2;
        let mut toks2 = vec![cur2];
        for _ in 0..63 {
            cur2 = eng.step_plain(&stream, cur2).unwrap();
            toks2.push(cur2);
        }
        assert_eq!(
            toks, toks2,
            ".slipsnap restore must match fresh prefill bit-for-bit"
        );

        // Measure 512-token Tensor Core prefill speed (warm + timed)
        let mut long_p = Vec::with_capacity(512);
        while long_p.len() < 512 {
            long_p.extend_from_slice(&prompt);
        }
        long_p.truncate(512);
        eng.reset(&stream).unwrap();
        let _ = eng.prefill(&stream, &long_p).unwrap();
        stream.synchronize().unwrap();
        eng.reset(&stream).unwrap();
        let tp0 = Instant::now();
        let _ = eng.prefill(&stream, &long_p).unwrap();
        stream.synchronize().unwrap();
        let prefill_512_tps = 512.0 / tp0.elapsed().as_secs_f64();

        let text = tok.decode(&toks);
        eprintln!(
            "Loyal 6GB CUDA: decode={decode_tps:.1} tok/s | prefill(512)={prefill_512_tps:.1} tok/s | slipsnap={} KiB | ids={:?}",
            encoded.bytes.len() / 1024,
            toks.get(..toks.len().min(16)).unwrap()
        );
        eprintln!("Loyal 6GB output:\n{text}");
        assert!(
            text.contains("fn is_prime") || text.contains("is_prime"),
            "unexpected Loyal 6GB output: {text:?}"
        );
    }

    #[test]
    fn cuda_non_mtp_ptq1_h_nextn_scratch_fits_wide_prefill_batch() {
        // Non-MTP PTQ1_0 wide prefill (>= 33 tokens -> batch >= 32) writes `batch` rows
        // into `scratch.h_nextn_b` on layer 63; ensure both plan and allocation reserve `pb` rows
        // while non-MTP TQ1_0 keeps the compact `MAX_DECODE_BATCH` sizing.
        assert_eq!(
            h_nextn_scratch_rows(false, false, MAX_PREFILL_BATCH),
            MAX_PREFILL_BATCH
        );
        assert_eq!(
            h_nextn_scratch_rows(true, false, MAX_PREFILL_BATCH),
            MAX_PREFILL_BATCH
        );
        assert_eq!(
            h_nextn_scratch_rows(false, true, TQ1_MAX_PREFILL_BATCH),
            MAX_PREFILL_BATCH
        );

        let Ok(cuda) = crate::ffi::cuda::Cuda::load() else {
            assert!(
                std::env::var_os("SLIPSTONE_REQUIRE_CUDA").is_none(),
                "SLIPSTONE_REQUIRE_CUDA set but CUDA failed to load"
            );
            return;
        };
        let dev = cuda.device(0).unwrap();
        let ctx = dev.context().unwrap();
        let stream = ctx.stream().unwrap();
        let ptq1 = Ptq1CudaKernels::load(&ctx).unwrap();

        // Exercise the exact layer-63 non-MTP PTQ1_0 wide-prefill kernel at batch=32
        // (matching a 33+ token prompt) on a DeviceArena-allocated `h_nextn_b`.
        let hid = 128_usize;
        let ffn = 256_usize;
        let batch = PREFILL_STEP;
        let pb = MAX_PREFILL_BATCH;
        let h_nextn_rows = h_nextn_scratch_rows(false, false, pb);
        let w_raw = vec![0_u8; hid * (ffn / QK_PTQ1_0) * PTQ1_0_BLOCK_BYTES];
        let w_pack = repack_ptq1_0_pack16(&w_raw, hid, ffn).unwrap();
        let x_q8_bytes = Ptq1CudaKernels::pack16_x_bytes(ffn / QK_PTQ1_0, pb);

        let mut plan = DeviceArenaPlan::new(64 * 1024 * 1024);
        plan.reserve(w_pack.len()).unwrap();
        plan.reserve_elems::<u8>(x_q8_bytes).unwrap();
        plan.reserve_elems::<f32>(pb * hid).unwrap();
        plan.reserve_elems::<f32>(4 * 128 * 10_240).unwrap();
        plan.reserve_elems::<f32>(pb * hid).unwrap();
        plan.reserve_elems::<f32>(hid).unwrap();
        plan.reserve_elems::<f32>(h_nextn_rows * hid).unwrap();
        let mut arena = plan.allocate(&ctx).unwrap();

        let w_dev: DeviceSlice<u8> = arena.upload(&w_pack).unwrap();
        let x_q8: DeviceSlice<u8> = arena.zeroed(x_q8_bytes).unwrap();
        let mut proj_out: DeviceSlice<f32> = arena.zeroed(pb * hid).unwrap();
        let mut split_buf: DeviceSlice<f32> = arena.zeroed(4 * 128 * 10_240).unwrap();
        let mut h: DeviceSlice<f32> = arena.upload(&vec![1.0_f32; pb * hid]).unwrap();
        let norm_w: DeviceSlice<f32> = arena.upload(&vec![1.0_f32; hid]).unwrap();
        let mut h_nextn_b: DeviceSlice<f32> = arena.zeroed(h_nextn_rows * hid).unwrap();

        ptq1.ptq1_0_mma_pack16_add_rmsnorm_b(
            &stream,
            &w_dev,
            &x_q8,
            &mut proj_out,
            &mut split_buf,
            &mut h,
            &norm_w,
            &mut h_nextn_b,
            hid,
            ffn,
            1e-6,
            batch,
        )
        .unwrap();
        let out = h_nextn_b.read_on(&stream).unwrap();
        assert!(out[..batch * hid].iter().all(|v| (*v - 1.0).abs() < 1e-3));
    }
}
