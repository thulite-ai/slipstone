//! Safe-Rust NVIDIA CUDA PTX (`sm_80`) runtime for **`Qwen4-35B-A3B`** and
//! **`Thulite 35B-A3B`** (`general.architecture = "qwen4exp"`).
//!
//! Features:
//! - Zero external crates, zero `nvcc`, direct PTX 7.8 JIT via `ffi::cuda`.
//! - `DeviceArena` slab packing (`<= 1 GiB` slabs, `256`-byte aligned) across
//!   all `~911` trunk tensors with zero `2 MiB` driver page waste.
//! - Zero-VRAM host `pread` PLE Engram (`blk.1`, `20.48B` params in shard 2)
//!   with optional `0700` Sovereign Engram Overlay.
//! - Native indexed 8-expert Sparse MoE dispatch on GPU across `IQ2_XS`,
//!   `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `TQ1_0` (with optional `explicit-post`
//!   Hadamard), `Q4_K`, `Q6_K`, `Q8_0`, `BF16`, and `F32`.
//! - Exact QSA block-pooled lightning indexer (`top_k = 2048`, `kpool = 4`)
//!   and 30-layer Gated DeltaNet with Qwen4's sigmoid output gate.
//! - Built-in per-request hot-swap rank-r attention LoRA hooks (for Fjorde
//!   Stage-1 & Tier-B `0700` adapters).
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::indexing_slicing,
    clippy::integer_division,
    clippy::many_single_char_names,
    clippy::missing_errors_doc,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "GPU tensor indexing and launch dimensions are statically validated against Qwen4Config"
)]

use std::path::Path;

use crate::Refusal;
use crate::ffi::cuda::{
    ApprovedPtx, Arg, Context, Function, KernelParam, LaunchDims, Module, Stream,
};
use crate::gdn::cuda::GdnCudaKernels;
use crate::gdn::cuda_tq1::{Tq1CudaKernels, hadamard_mode_flags};
use crate::inkling2::{DeviceArena, DeviceArenaPlan, DeviceSlice, EntrySpec, parse_entries, shape};
use crate::nanbeige::cuda::{NANBEIGE_OPS_PTX, NANBEIGE_QUANT_PTX, OPS_ENTRIES, QUANT_ENTRIES};

use super::config::{Qwen4Config, Qwen4MtpSnapshot, Qwen4StateSnapshot};
use super::iq_tables::{
    IQ2S_GRID, IQ2XS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS, KVALUES_IQ4NL,
};
use super::quant::Qwen4QuantKind;
use super::split::{PleTableReader, SplitGguf};
use super::{ptx_moe, ptx_ops};

use KernelParam::{F32, Pointer as P, U32};

/// Arena slab ceiling (`1 GiB`).
const ARENA_SLAB_BYTES: usize = 1 << 30;

/// Maximum tokens per batched prefill chunk (`B <= 8`).
pub const MAX_QWEN4_BATCH: usize = 8;

/// Maximum embedded `blk.40` native MTP draft tokens per speculative round.
pub const MAX_QWEN4_DRAFT: usize = 4;

/// Maximum verified tokens in one speculative trunk pass (`1 + MAX_QWEN4_DRAFT`).
const MAX_QWEN4_VERIFY: usize = 1 + MAX_QWEN4_DRAFT;

/// Argmax stage-1 chunk width (matching `nb_argmax_stage1_f32`).
const VOCAB_CHUNK: usize = 2048;

/// Approved PTX module for Qwen4 core architectural ops.
pub const QWEN4_OPS_PTX: ApprovedPtx = ApprovedPtx::new("qwen4-ops-v1", ptx_ops::TEXT);

/// Approved PTX module for Qwen4 indexed Sparse MoE GEMV kernels.
pub const QWEN4_MOE_PTX: ApprovedPtx = ApprovedPtx::new("qwen4-moe-v1", ptx_moe::TEXT);

const P_MOE_GEMV: &[KernelParam] = &[P, P, P, P, P, P, U32, U32, U32, U32];

/// Every `.entry` of [`QWEN4_OPS_PTX`], in source order.
pub const QWEN4_OPS_ENTRIES: [EntrySpec; 24] = [
    EntrySpec {
        name: "q4_f32_gemv_f32",
        params: &[P, P, P, U32, U32],
    },
    EntrySpec {
        name: "q4_embed_iq4nl_f32",
        params: &[P, P, P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "q4_hc_init_f32",
        params: &[P, P, U32, U32],
    },
    EntrySpec {
        name: "q4_hc_norm_f32",
        params: &[P, P, P, U32, U32, F32],
    },
    EntrySpec {
        name: "q4_hc_split_silu_f32",
        params: &[P, P, P, U32, U32, F32],
    },
    EntrySpec {
        name: "q4_hc_pre_gated_f32",
        params: &[P, P, P, U32, U32, F32],
    },
    EntrySpec {
        name: "q4_hc_post_combine_f32",
        params: &[P, P, P, U32, U32],
    },
    EntrySpec {
        name: "q4_ple_gate_val_f32",
        params: &[P, P, P, P, U32, U32],
    },
    EntrySpec {
        name: "q4_ple_dilated_conv_add_f32",
        params: &[P, P, P, P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "q4_gdn_alpha_beta_decay_f32",
        params: &[P, P, U32, P, P, P, P, U32],
    },
    EntrySpec {
        name: "q4_gdn_norm_sigmoid_f32",
        params: &[P, P, P, P, U32, U32, F32],
    },
    EntrySpec {
        name: "q4_qsa_qgate_k_rope_kv_f32",
        params: &[P, P, P, P, P, P, P, P, P, P, U32, U32, U32, U32, U32, F32],
    },
    EntrySpec {
        name: "q4_qsa_idx_pool_k_f32",
        params: &[P, P, P, P, U32, U32, U32, U32, F32],
    },
    EntrySpec {
        name: "q4_qsa_idx_q_norm_rope_f32",
        params: &[P, P, P, P, U32, U32, U32, F32],
    },
    EntrySpec {
        name: "q4_qsa_idx_score_f32",
        params: &[P, P, P, U32, U32, U32, F32],
    },
    EntrySpec {
        name: "q4_qsa_attn_gated_f32",
        params: &[P, P, P, P, P, U32, P, U32, U32, U32, F32, U32],
    },
    EntrySpec {
        name: "q4_moe_swiglu_f32",
        params: &[P, P, P, U32],
    },
    EntrySpec {
        name: "q4_moe_combine_shexp_f32",
        params: &[P, P, P, P, P, U32, U32, U32, F32],
    },
    EntrySpec {
        name: "q4_fwht_512_mode_f32",
        params: &[P, P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "q4_gdn_step_f32",
        params: &[P, P, P, P, P, P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "q4_embed_f32",
        params: &[P, P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "q4_mtp_eh_concat_f32",
        params: &[P, P, P, U32, U32],
    },
    EntrySpec {
        name: "q4_f32_gemm_f32",
        params: &[P, P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "q4_copy_words_f32",
        params: &[P, P, U32, U32, U32],
    },
];

/// Every `.entry` of [`QWEN4_MOE_PTX`], in source order.
pub const QWEN4_MOE_ENTRIES: [EntrySpec; 11] = [
    EntrySpec {
        name: "q4_moe_iq2xs_gemv_f32",
        params: P_MOE_GEMV,
    },
    EntrySpec {
        name: "q4_moe_iq2s_gemv_f32",
        params: P_MOE_GEMV,
    },
    EntrySpec {
        name: "q4_moe_iq3xxs_gemv_f32",
        params: P_MOE_GEMV,
    },
    EntrySpec {
        name: "q4_moe_iq3s_gemv_f32",
        params: P_MOE_GEMV,
    },
    EntrySpec {
        name: "q4_moe_iq4xs_gemv_f32",
        params: P_MOE_GEMV,
    },
    EntrySpec {
        name: "q4_moe_tq1_gemv_f32",
        params: P_MOE_GEMV,
    },
    EntrySpec {
        name: "q4_moe_q4k_gemv_f32",
        params: P_MOE_GEMV,
    },
    EntrySpec {
        name: "q4_moe_q6k_gemv_f32",
        params: P_MOE_GEMV,
    },
    EntrySpec {
        name: "q4_moe_q8_0_gemv_f32",
        params: P_MOE_GEMV,
    },
    EntrySpec {
        name: "q4_moe_bf16_gemv_f32",
        params: P_MOE_GEMV,
    },
    EntrySpec {
        name: "q4_moe_f32_gemv_f32",
        params: P_MOE_GEMV,
    },
];

const OP_F32_GEMV: usize = 0;
const OP_EMBED_IQ4NL: usize = 1;
const OP_HC_INIT: usize = 2;
const OP_HC_NORM: usize = 3;
const OP_HC_SPLIT_SILU: usize = 4;
const OP_HC_PRE_GATED: usize = 5;
const OP_HC_POST_COMBINE: usize = 6;
const OP_PLE_GATE_VAL: usize = 7;
const OP_PLE_CONV_ADD: usize = 8;
const OP_GDN_AB: usize = 9;
const OP_GDN_NORM_SIG: usize = 10;
const OP_QSA_QGK_ROPE_KV: usize = 11;
const OP_QSA_IDX_POOL: usize = 12;
const OP_QSA_IDX_Q_ROPE: usize = 13;
const OP_QSA_IDX_SCORE: usize = 14;
const OP_QSA_ATTN_GATED: usize = 15;
const OP_MOE_SWIGLU: usize = 16;
const OP_MOE_COMBINE: usize = 17;
const OP_FWHT_512: usize = 18;
const OP_GDN_STEP: usize = 19;
const OP_EMBED_F32: usize = 20;
const OP_MTP_EH_CONCAT: usize = 21;
const OP_F32_GEMM: usize = 22;
const OP_COPY_WORDS: usize = 23;

const MOE_IQ2XS: usize = 0;
const MOE_IQ2S: usize = 1;
const MOE_IQ3XXS: usize = 2;
const MOE_IQ3S: usize = 3;
const MOE_IQ4XS: usize = 4;
const MOE_TQ1: usize = 5;
const MOE_Q4K: usize = 6;
const MOE_Q6K: usize = 7;
const MOE_Q8_0: usize = 8;
const MOE_BF16: usize = 9;
const MOE_F32: usize = 10;

const NB_EMBED_Q4K: usize = 0;
const NB_EMBED_Q5K: usize = 1;
const NB_EMBED_Q6K: usize = 2;
const NB_EMBED_Q8_0: usize = 3;
const NB_EMBED_F16: usize = 4;
const NB_EMBED_BF16: usize = 5;
const NB_GEMM_Q4K: usize = 6;
const NB_GEMM_Q5K: usize = 7;
const NB_GEMM_Q6K: usize = 8;
const NB_GEMM_Q8_0: usize = 9;
const NB_GEMM_F16: usize = 10;
const NB_GEMM_BF16: usize = 11;
const NB_GEMV_Q4K: usize = 12;
const NB_GEMV_Q5K: usize = 13;
const NB_GEMV_Q6K: usize = 14;
const NB_GEMV_Q8_0: usize = 15;
const NB_OP_ARGMAX1: usize = 7;
const NB_OP_ARGMAX2: usize = 8;
const NB_OP_LORA_A: usize = 14;
const NB_OP_LORA_B: usize = 15;

#[derive(Clone, Copy, PartialEq, Eq)]
enum LmHeadMode {
    None,
    LastOnly,
    All,
}

fn u32_of(v: usize) -> Result<u32, Refusal> {
    u32::try_from(v).map_err(|_| Refusal::Size)
}

fn bad(detail: impl Into<String>) -> Refusal {
    shape("qwen4 cuda", detail)
}

fn load_module_checked(
    ctx: &Context,
    ptx: &ApprovedPtx,
    entries: &[EntrySpec],
    label: &'static str,
) -> Result<(Module, Vec<Function>), Refusal> {
    let declared = parse_entries(ptx.text())?;
    let expected: Vec<(String, Vec<KernelParam>)> = entries
        .iter()
        .map(|e| (e.name.to_owned(), e.params.to_vec()))
        .collect();
    if declared != expected {
        return Err(shape(label, "PTX .entry signatures differ from EntrySpec"));
    }
    let module = ctx.load_approved(ptx)?;
    let funcs = entries
        .iter()
        .map(|e| module.function_typed(e.name, e.params.to_vec()))
        .collect::<Result<Vec<_>, _>>()?;
    Ok((module, funcs))
}

struct DevMat {
    kind: Qwen4QuantKind,
    rows: usize,
    cols: usize,
    bytes: DeviceSlice<u8>,
}

struct DevExps {
    kind: Qwen4QuantKind,
    rows: usize,
    cols: usize,
    expert_stride_bytes: u64,
    bytes: DeviceSlice<u8>,
}

struct DevHc {
    norm: DeviceSlice<f32>,
    down_inject: Option<DevMat>,
    down: Option<DevMat>,
    inject: Option<DevMat>,
    up: DevMat,
}

struct DevPle {
    key: DevMat,
    value: DevMat,
    norm_key: DeviceSlice<f32>,
    norm_query: DeviceSlice<f32>,
    norm_conv: DeviceSlice<f32>,
    conv1d: DeviceSlice<f32>,
}

struct DevGdn {
    wqkv_z: Option<DevMat>,
    wqkv: Option<DevMat>,
    wz: Option<DevMat>,
    conv1d: DeviceSlice<f32>,
    dt_bias: DeviceSlice<f32>,
    ssm_a: DeviceSlice<f32>,
    beta_alpha: Option<DevMat>,
    beta: Option<DevMat>,
    alpha: Option<DevMat>,
    norm: DeviceSlice<f32>,
    out: DevMat,
}

struct DevQsa {
    wq: DevMat,
    wk: DevMat,
    wv: DevMat,
    wo: DevMat,
    q_norm: DeviceSlice<f32>,
    k_norm: DeviceSlice<f32>,
    idx_q_proj: DevMat,
    idx_k_proj: DevMat,
    idx_q_norm: DeviceSlice<f32>,
    idx_k_norm: DeviceSlice<f32>,
}

enum DevMixer {
    Gdn(DevGdn),
    Qsa(DevQsa),
}

struct DevMoe {
    router: DevMat,
    gate_exps: DevExps,
    up_exps: DevExps,
    down_exps: DevExps,
    shexp_gate_inp: Option<DeviceSlice<f32>>,
    shexp_gate: Option<DevMat>,
    shexp_up: Option<DevMat>,
    shexp_down: Option<DevMat>,
    hadamard_in_signs: Option<DeviceSlice<f32>>,
    hadamard_down_signs: Option<DeviceSlice<f32>>,
}

struct DevLayer {
    ple: Option<DevPle>,
    hc_attn: DevHc,
    mixer: DevMixer,
    hc_ffn: DevHc,
    moe: DevMoe,
}

struct DevMtp {
    layer_idx: usize,
    eh_proj: DevMat,
    enorm: DeviceSlice<f32>,
    hnorm: DeviceSlice<f32>,
    hc_head: DevHc,
    hc_attn: DevHc,
    qsa: DevQsa,
    hc_ffn: DevHc,
    moe: DevMoe,
    mtp_pos: usize,
    /// True after a direct public `mtp_draft_step` mutates uncommitted MTP KV / `d_h_nextn`.
    mtp_dirty: bool,
    k_cache: DeviceSlice<u16>,
    v_cache: DeviceSlice<u16>,
    idx_k_raw: DeviceSlice<f32>,
    idx_k_pooled: DeviceSlice<f32>,
    d_enorm: DeviceSlice<f32>,
    d_hnorm: DeviceSlice<f32>,
    d_eh: DeviceSlice<f32>,
    d_h_nextn: DeviceSlice<f32>,
    d_h_nextn_batch: DeviceSlice<f32>,
    ckpt_ple_conv: Vec<DeviceSlice<f32>>,
    ckpt_gdn_conv: Vec<Vec<DeviceSlice<f32>>>,
    ckpt_gdn_state: Vec<Vec<DeviceSlice<f32>>>,
}

struct ZeroizingDevF32(DeviceSlice<f32>);

impl Drop for ZeroizingDevF32 {
    fn drop(&mut self) {
        let _ = self.0.zero_all_words();
    }
}

struct DevLoraPair {
    rank: usize,
    scale: f32,
    a: ZeroizingDevF32,
    b: ZeroizingDevF32,
}

#[derive(Default)]
struct DevQsaLora {
    q: Option<DevLoraPair>,
    k: Option<DevLoraPair>,
    v: Option<DevLoraPair>,
    o: Option<DevLoraPair>,
}

/// Compact GGML IQ lattice tables uploaded once to GPU memory (`~15 KiB`).
struct IqDeviceLuts {
    kvalues_iq4nl: DeviceSlice<u8>,
    ksigns_iq2xs: DeviceSlice<u8>,
    iq2xs_grid: DeviceSlice<u8>,
    iq2s_grid: DeviceSlice<u8>,
    iq3xxs_grid: DeviceSlice<u32>,
    iq3s_grid: DeviceSlice<u32>,
    zero_id: DeviceSlice<u32>,
}

impl IqDeviceLuts {
    fn upload(ctx: &Context) -> Result<Self, Refusal> {
        let kv_u8: Vec<u8> = KVALUES_IQ4NL.iter().map(|&v| v as u8).collect();
        let mut g2xs = Vec::with_capacity(IQ2XS_GRID.len() * 8);
        for &w in &IQ2XS_GRID {
            g2xs.extend_from_slice(&w.to_le_bytes());
        }
        let mut g2s = Vec::with_capacity(IQ2S_GRID.len() * 8);
        for &w in &IQ2S_GRID {
            g2s.extend_from_slice(&w.to_le_bytes());
        }
        Ok(Self {
            kvalues_iq4nl: DeviceSlice::upload(ctx, &kv_u8)?,
            ksigns_iq2xs: DeviceSlice::upload(ctx, &KSIGNS_IQ2XS)?,
            iq2xs_grid: DeviceSlice::upload(ctx, &g2xs)?,
            iq2s_grid: DeviceSlice::upload(ctx, &g2s)?,
            iq3xxs_grid: DeviceSlice::upload(ctx, &IQ3XXS_GRID)?,
            iq3s_grid: DeviceSlice::upload(ctx, &IQ3S_GRID)?,
            zero_id: DeviceSlice::upload(ctx, &[0_u32; MAX_QWEN4_BATCH])?,
        })
    }
}

fn build_rope_table(
    rope_dim: usize,
    rope_stride: usize,
    ctx_limit: usize,
    freq_base: f32,
) -> Vec<f32> {
    let half = rope_dim / 2;
    let base = f64::from(freq_base);
    let inv_freqs: Vec<f64> = (0..half)
        .map(|i| base.powf(-2.0 * (i as f64) / (rope_dim as f64)))
        .collect();
    let mut table = vec![0.0_f32; ctx_limit * rope_stride];
    for pos in 0..ctx_limit {
        let p = pos as f64;
        let row = &mut table[pos * rope_stride..pos * rope_stride + rope_dim];
        for (i, &inv_freq) in inv_freqs.iter().enumerate() {
            let (sin_t, cos_t) = (p * inv_freq).sin_cos();
            row[2 * i] = cos_t as f32;
            row[2 * i + 1] = sin_t as f32;
        }
    }
    table
}

/// Complete NVIDIA CUDA PTX inference engine for `Qwen4-35B-A3B` / `Thulite 35B-A3B`.
pub struct Qwen4CudaEngine {
    ctx: Context,
    cfg: Qwen4Config,
    ctx_limit: usize,
    stream: Stream,

    _ops_mod: Module,
    ops_fn: Vec<Function>,
    _moe_mod: Module,
    moe_fn: Vec<Function>,
    _nb_quant_mod: Module,
    nb_quant_fn: Vec<Function>,
    _nb_ops_mod: Module,
    nb_ops_fn: Vec<Function>,
    gdn_k: GdnCudaKernels,
    tq1_k: Tq1CudaKernels,

    _arena: DeviceArena,
    used_vram_bytes: u64,
    model_fingerprint: Option<[u8; 32]>,
    luts: IqDeviceLuts,
    ple_reader: Option<PleTableReader>,
    tok_embd: DevMat,
    output: DevMat,
    hc_head: DevHc,
    layers: Vec<DevLayer>,
    mtp: Option<DevMtp>,

    qsa_lora: Vec<DevQsaLora>,
    d_lora_tmp: DeviceSlice<f32>,

    pos: usize,
    tokens_hist: Vec<u32>,
    d_ple_conv_hist: DeviceSlice<f32>,
    d_gdn_conv_hist: Vec<DeviceSlice<f32>>,
    d_gdn_state: Vec<DeviceSlice<f32>>,
    d_qsa_k_cache: Vec<DeviceSlice<u16>>,
    d_qsa_v_cache: Vec<DeviceSlice<u16>>,
    d_idx_k_raw: Vec<DeviceSlice<f32>>,
    d_idx_k_pooled: Vec<DeviceSlice<f32>>,

    d_tok_id: DeviceSlice<u32>,
    rope_stride: usize,
    d_rope_table: DeviceSlice<f32>,
    d_tok_emb: DeviceSlice<f32>,
    d_res_hc: DeviceSlice<f32>,
    d_xn: DeviceSlice<f32>,
    d_hc_lo_inj: DeviceSlice<f32>,
    d_hc_lo_inj_one: DeviceSlice<f32>,
    d_hc_lo: DeviceSlice<f32>,
    d_hc_inj: DeviceSlice<f32>,
    d_hc_inj_one: DeviceSlice<f32>,
    d_hc_gate: DeviceSlice<f32>,
    d_cur: DeviceSlice<f32>,
    d_blk_out: DeviceSlice<f32>,
    d_ple_emb: DeviceSlice<f32>,
    d_ple_key: DeviceSlice<f32>,
    d_ple_val: DeviceSlice<f32>,
    d_ple_knorm: DeviceSlice<f32>,
    d_ple_qnorm: DeviceSlice<f32>,
    d_ple_gated: DeviceSlice<f32>,
    d_ple_cnorm: DeviceSlice<f32>,
    d_gdn_qkvz: DeviceSlice<f32>,
    d_gdn_qkv_split: DeviceSlice<f32>,
    d_gdn_z_split: DeviceSlice<f32>,
    d_gdn_conv_out: DeviceSlice<f32>,
    d_gdn_q_norm: DeviceSlice<f32>,
    d_gdn_k_norm: DeviceSlice<f32>,
    d_gdn_ba: DeviceSlice<f32>,
    d_gdn_ba_one: DeviceSlice<f32>,
    d_gdn_beta_raw: DeviceSlice<f32>,
    d_gdn_beta_raw_one: DeviceSlice<f32>,
    d_gdn_alpha_raw: DeviceSlice<f32>,
    d_gdn_alpha_raw_one: DeviceSlice<f32>,
    d_gdn_beta: DeviceSlice<f32>,
    d_gdn_decay: DeviceSlice<f32>,
    d_gdn_y: DeviceSlice<f32>,
    d_gdn_ynorm: DeviceSlice<f32>,
    d_qsa_qg: DeviceSlice<f32>,
    d_qsa_k_in: DeviceSlice<f32>,
    d_qsa_v_in: DeviceSlice<f32>,
    d_qsa_q: DeviceSlice<f32>,
    d_qsa_gate: DeviceSlice<f32>,
    d_qsa_attn: DeviceSlice<f32>,
    d_idx_q_raw: DeviceSlice<f32>,
    d_idx_q_norm: DeviceSlice<f32>,
    d_idx_scores: DeviceSlice<f32>,
    d_idx_sel: DeviceSlice<u32>,
    d_moe_logits: DeviceSlice<f32>,
    d_moe_ids: DeviceSlice<u32>,
    d_moe_ids_one: DeviceSlice<u32>,
    d_moe_weights: DeviceSlice<f32>,
    d_moe_weights_one: DeviceSlice<f32>,
    d_moe_in_rot: DeviceSlice<f32>,
    d_moe_gate: DeviceSlice<f32>,
    d_moe_up: DeviceSlice<f32>,
    d_moe_mid: DeviceSlice<f32>,
    d_moe_mid_rot: DeviceSlice<f32>,
    d_moe_down_slots: DeviceSlice<f32>,
    d_shexp_gate_s: DeviceSlice<f32>,
    d_shexp_gate_s_one: DeviceSlice<f32>,
    d_shexp_g: DeviceSlice<f32>,
    d_shexp_u: DeviceSlice<f32>,
    d_shexp_m: DeviceSlice<f32>,
    d_shexp_out: DeviceSlice<f32>,
    d_logits: DeviceSlice<f32>,
    d_am_vals: DeviceSlice<f32>,
    d_am_ids: DeviceSlice<u32>,
    d_am_out_id: DeviceSlice<u32>,
    d_dummy_u8: DeviceSlice<u8>,
}

impl std::fmt::Debug for Qwen4CudaEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen4CudaEngine")
            .field("trunk_layers", &self.cfg.trunk_layers)
            .field("ctx_limit", &self.ctx_limit)
            .field("pos", &self.pos)
            .finish_non_exhaustive()
    }
}

fn check_mat_spec(
    split: &SplitGguf,
    name: &str,
    want_cols: usize,
    want_rows: usize,
) -> Result<(Qwen4QuantKind, usize), Refusal> {
    let info = split
        .tensor(name)
        .ok_or_else(|| bad(format!("missing tensor {name}")))?;
    if info.tensor.dims().len() != 2
        || info.tensor.dims()[0] as usize != want_cols
        || info.tensor.dims()[1] as usize != want_rows
    {
        return Err(bad(format!(
            "{name} dims {:?} != [{want_cols}, {want_rows}]",
            info.tensor.dims()
        )));
    }
    let kind = Qwen4QuantKind::from_ggml(info.tensor.ggml_type()).ok_or_else(|| {
        bad(format!(
            "unsupported type {:?} for {name}",
            info.tensor.ggml_type()
        ))
    })?;
    let nbytes = usize::try_from(
        info.tensor
            .bytes()
            .ok_or_else(|| bad(format!("unsized {name}")))?,
    )
    .map_err(|_| Refusal::Size)?;
    Ok((kind, nbytes))
}

fn check_exps_spec(
    split: &SplitGguf,
    name: &str,
    want_cols: usize,
    want_rows: usize,
    want_exps: usize,
) -> Result<(Qwen4QuantKind, u64, usize), Refusal> {
    let info = split
        .tensor(name)
        .ok_or_else(|| bad(format!("missing tensor {name}")))?;
    if info.tensor.dims().len() != 3
        || info.tensor.dims()[0] as usize != want_cols
        || info.tensor.dims()[1] as usize != want_rows
        || info.tensor.dims()[2] as usize != want_exps
    {
        return Err(bad(format!(
            "{name} dims {:?} != [{want_cols}, {want_rows}, {want_exps}]",
            info.tensor.dims()
        )));
    }
    let kind = Qwen4QuantKind::from_ggml(info.tensor.ggml_type()).ok_or_else(|| {
        bad(format!(
            "unsupported type {:?} for {name}",
            info.tensor.ggml_type()
        ))
    })?;
    let rb = kind
        .row_bytes(want_cols)
        .ok_or_else(|| bad(format!("bad row width for {name}")))?;
    let estride = (want_rows as u64)
        .checked_mul(rb as u64)
        .ok_or(Refusal::Size)?;
    let nbytes = usize::try_from(
        info.tensor
            .bytes()
            .ok_or_else(|| bad(format!("unsized {name}")))?,
    )
    .map_err(|_| Refusal::Size)?;
    Ok((kind, estride, nbytes))
}

fn check_f32_spec(split: &SplitGguf, name: &str, want_elems: usize) -> Result<usize, Refusal> {
    let info = split
        .tensor(name)
        .ok_or_else(|| bad(format!("missing tensor {name}")))?;
    if info.tensor.elements() as usize != want_elems {
        return Err(bad(format!(
            "{name} elements {} != {want_elems}",
            info.tensor.elements()
        )));
    }
    Ok(want_elems)
}

impl Qwen4CudaEngine {
    /// Load a `Qwen4-35B-A3B` / `Thulite 35B-A3B` split GGUF onto CUDA (trunk only).
    pub fn load(
        ctx: &Context,
        gguf_path: &Path,
        ctx_limit: usize,
        engram_overlay: Option<&Path>,
    ) -> Result<Self, Refusal> {
        Self::load_with_opts(ctx, gguf_path, ctx_limit, engram_overlay, false)
    }

    /// Load a `Qwen4-35B-A3B` / `Thulite 35B-A3B` split GGUF onto CUDA with optional
    /// embedded `blk.40` native MTP layer (`load_mtp = true`).
    pub fn load_with_opts(
        ctx: &Context,
        gguf_path: &Path,
        ctx_limit: usize,
        engram_overlay: Option<&Path>,
        load_mtp: bool,
    ) -> Result<Self, Refusal> {
        Self::load_inner(ctx, gguf_path, ctx_limit, engram_overlay, load_mtp, false)
    }

    /// Load onto CUDA and compute the canonical parallel-chunked split-GGUF
    /// SHA-256 fingerprint (`X-Slipstone-Base-Digest`) over the pinned shard fds.
    pub fn load_for_serve(
        ctx: &Context,
        gguf_path: &Path,
        ctx_limit: usize,
        engram_overlay: Option<&Path>,
        load_mtp: bool,
    ) -> Result<Self, Refusal> {
        Self::load_inner(ctx, gguf_path, ctx_limit, engram_overlay, load_mtp, true)
    }

    fn load_inner(
        ctx: &Context,
        gguf_path: &Path,
        ctx_limit: usize,
        engram_overlay: Option<&Path>,
        load_mtp: bool,
        compute_digest: bool,
    ) -> Result<Self, Refusal> {
        let split = SplitGguf::open(gguf_path)?;
        let cfg = Qwen4Config::from_split_gguf(&split)?;
        if ctx_limit == 0 || ctx_limit > cfg.context_length {
            return Err(bad(format!(
                "ctx_limit {ctx_limit} out of 1..={}",
                cfg.context_length
            )));
        }
        let model_fingerprint = if compute_digest {
            Some(split.fingerprint_sha256()?)
        } else {
            None
        };

        let stream = ctx.stream()?;
        let (ops_mod, ops_fn) =
            load_module_checked(ctx, &QWEN4_OPS_PTX, &QWEN4_OPS_ENTRIES, "qwen4_ops_ptx")?;
        let (moe_mod, moe_fn) =
            load_module_checked(ctx, &QWEN4_MOE_PTX, &QWEN4_MOE_ENTRIES, "qwen4_moe_ptx")?;
        let (nb_quant_mod, nb_quant_fn) =
            load_module_checked(ctx, &NANBEIGE_QUANT_PTX, &QUANT_ENTRIES, "nb_quant_ptx")?;
        let (nb_ops_mod, nb_ops_fn) =
            load_module_checked(ctx, &NANBEIGE_OPS_PTX, &OPS_ENTRIES, "nb_ops_ptx")?;
        let gdn_k = GdnCudaKernels::load(ctx)?;
        let tq1_k = Tq1CudaKernels::load(ctx)?;
        let luts = IqDeviceLuts::upload(ctx)?;

        let ple_reader = if let Some(ref pcfg) = cfg.ple {
            Some(split.open_ple_reader(pcfg.ple_dim, pcfg.min_table_rows, engram_overlay)?)
        } else {
            None
        };

        let hidden = cfg.hidden_size;
        let vocab = cfg.vocab_size;
        let hc = cfg.hc_mult;
        let hc_dim = cfg.hc_dim();
        let hc_lr = cfg.hc_low_rank;
        let conv_ch = cfg.ssm_conv_channels();
        let nv = cfg.ssm_num_v_heads;
        let ssm_d = cfg.ssm_state_size;
        let nh = cfg.attn_heads;
        let nkv = cfg.attn_kv_heads;
        let hd = cfg.attn_head_dim;

        let out_name = if split.tensor("output.weight").is_some() {
            "output.weight"
        } else {
            "token_embd.weight"
        };

        // Pass 1: Plan single DeviceArena across every GPU-resident trunk weight.
        let mut plan = DeviceArenaPlan::new(ARENA_SLAB_BYTES);
        let planned_bytes = std::cell::Cell::new(0_u64);
        let plan_mat =
            |plan: &mut DeviceArenaPlan, name: &str, c: usize, r: usize| -> Result<(), Refusal> {
                let (_, nb) = check_mat_spec(&split, name, c, r)?;
                planned_bytes.set(planned_bytes.get().saturating_add(nb as u64));
                plan.reserve(nb)
            };
        let plan_exps = |plan: &mut DeviceArenaPlan,
                         name: &str,
                         c: usize,
                         r: usize,
                         e: usize|
         -> Result<(), Refusal> {
            let (_, _, nb) = check_exps_spec(&split, name, c, r, e)?;
            planned_bytes.set(planned_bytes.get().saturating_add(nb as u64));
            plan.reserve(nb)
        };
        let plan_f32 = |plan: &mut DeviceArenaPlan, name: &str, n: usize| -> Result<(), Refusal> {
            let elems = check_f32_spec(&split, name, n)?;
            planned_bytes.set(planned_bytes.get().saturating_add((elems * 4) as u64));
            plan.reserve_elems::<f32>(elems)
        };

        plan_mat(&mut plan, "token_embd.weight", hidden, vocab)?;
        plan_mat(&mut plan, out_name, hidden, vocab)?;
        plan_f32(&mut plan, "output_hc_norm.weight", hc_dim)?;
        plan_mat(&mut plan, "output_hc_down.weight", hc_dim, hc_lr)?;
        plan_mat(&mut plan, "output_hc_up.weight", hc_lr, hc_dim)?;

        for il in 0..cfg.trunk_layers {
            if let Some(ref pcfg) = cfg.ple
                && pcfg.layer == il
            {
                plan_mat(
                    &mut plan,
                    &format!("blk.{il}.ple_key.weight"),
                    hidden,
                    hc_dim,
                )?;
                plan_mat(
                    &mut plan,
                    &format!("blk.{il}.ple_value.weight"),
                    hidden,
                    hidden,
                )?;
                plan_f32(&mut plan, &format!("blk.{il}.ple_norm_key.weight"), hc_dim)?;
                plan_f32(
                    &mut plan,
                    &format!("blk.{il}.ple_norm_query.weight"),
                    hc_dim,
                )?;
                plan_f32(&mut plan, &format!("blk.{il}.ple_norm_conv.weight"), hc_dim)?;
                plan_f32(
                    &mut plan,
                    &format!("blk.{il}.ple_conv1d.weight"),
                    pcfg.conv_kernel * hc_dim,
                )?;
            }
            for prefix in ["hc_attn", "hc_ffn"] {
                plan_f32(&mut plan, &format!("blk.{il}.{prefix}_norm.weight"), hc_dim)?;
                let di = format!("blk.{il}.{prefix}_down_inject.weight");
                if split.tensor(&di).is_some() {
                    plan_mat(&mut plan, &di, hc_dim, hc_lr + hc)?;
                } else {
                    plan_mat(
                        &mut plan,
                        &format!("blk.{il}.{prefix}_down.weight"),
                        hc_dim,
                        hc_lr,
                    )?;
                    plan_mat(
                        &mut plan,
                        &format!("blk.{il}.{prefix}_inject.weight"),
                        hc_dim,
                        hc,
                    )?;
                }
                plan_mat(
                    &mut plan,
                    &format!("blk.{il}.{prefix}_up.weight"),
                    hc_lr,
                    hc_dim,
                )?;
            }
            if cfg.is_recurrent[il] {
                let qkvz = format!("blk.{il}.attn_qkv_gate.weight");
                if split.tensor(&qkvz).is_some() {
                    plan_mat(&mut plan, &qkvz, hidden, conv_ch + cfg.ssm_inner_size)?;
                } else {
                    plan_mat(
                        &mut plan,
                        &format!("blk.{il}.attn_qkv.weight"),
                        hidden,
                        conv_ch,
                    )?;
                    plan_mat(
                        &mut plan,
                        &format!("blk.{il}.attn_gate.weight"),
                        hidden,
                        cfg.ssm_inner_size,
                    )?;
                }
                plan_f32(
                    &mut plan,
                    &format!("blk.{il}.ssm_conv1d.weight"),
                    cfg.ssm_conv_kernel * conv_ch,
                )?;
                plan_f32(&mut plan, &format!("blk.{il}.ssm_dt.bias"), nv)?;
                plan_f32(&mut plan, &format!("blk.{il}.ssm_a"), nv)?;
                let ba = format!("blk.{il}.ssm_beta_alpha.weight");
                if split.tensor(&ba).is_some() {
                    plan_mat(&mut plan, &ba, hidden, 2 * nv)?;
                } else {
                    plan_mat(&mut plan, &format!("blk.{il}.ssm_beta.weight"), hidden, nv)?;
                    plan_mat(&mut plan, &format!("blk.{il}.ssm_alpha.weight"), hidden, nv)?;
                }
                plan_f32(&mut plan, &format!("blk.{il}.ssm_norm.weight"), ssm_d)?;
                plan_mat(
                    &mut plan,
                    &format!("blk.{il}.ssm_out.weight"),
                    cfg.ssm_inner_size,
                    hidden,
                )?;
            } else {
                plan_mat(
                    &mut plan,
                    &format!("blk.{il}.attn_q.weight"),
                    hidden,
                    nh * 2 * hd,
                )?;
                plan_mat(
                    &mut plan,
                    &format!("blk.{il}.attn_k.weight"),
                    hidden,
                    nkv * hd,
                )?;
                plan_mat(
                    &mut plan,
                    &format!("blk.{il}.attn_v.weight"),
                    hidden,
                    nkv * hd,
                )?;
                plan_mat(
                    &mut plan,
                    &format!("blk.{il}.attn_output.weight"),
                    nh * hd,
                    hidden,
                )?;
                plan_f32(&mut plan, &format!("blk.{il}.attn_q_norm.weight"), hd)?;
                plan_f32(&mut plan, &format!("blk.{il}.attn_k_norm.weight"), hd)?;
                plan_mat(
                    &mut plan,
                    &format!("blk.{il}.indexer.q_proj.weight"),
                    hidden,
                    cfg.indexer_n_head * cfg.indexer_head_size,
                )?;
                plan_mat(
                    &mut plan,
                    &format!("blk.{il}.indexer.k_proj.weight"),
                    hidden,
                    cfg.indexer_head_size,
                )?;
                plan_f32(
                    &mut plan,
                    &format!("blk.{il}.indexer.q_norm.weight"),
                    cfg.indexer_head_size,
                )?;
                plan_f32(
                    &mut plan,
                    &format!("blk.{il}.indexer.k_norm.weight"),
                    cfg.indexer_head_size,
                )?;
            }
            plan_mat(
                &mut plan,
                &format!("blk.{il}.ffn_gate_inp.weight"),
                hidden,
                cfg.expert_count,
            )?;
            plan_exps(
                &mut plan,
                &format!("blk.{il}.ffn_gate_exps.weight"),
                hidden,
                cfg.expert_ffn_dim,
                cfg.expert_count,
            )?;
            plan_exps(
                &mut plan,
                &format!("blk.{il}.ffn_up_exps.weight"),
                hidden,
                cfg.expert_ffn_dim,
                cfg.expert_count,
            )?;
            plan_exps(
                &mut plan,
                &format!("blk.{il}.ffn_down_exps.weight"),
                cfg.expert_ffn_dim,
                hidden,
                cfg.expert_count,
            )?;
            let sh_inp = format!("blk.{il}.ffn_gate_inp_shexp.weight");
            if cfg.shared_expert_ffn_dim > 0 && split.tensor(&sh_inp).is_some() {
                plan_f32(&mut plan, &sh_inp, hidden)?;
                plan_mat(
                    &mut plan,
                    &format!("blk.{il}.ffn_gate_shexp.weight"),
                    hidden,
                    cfg.shared_expert_ffn_dim,
                )?;
                plan_mat(
                    &mut plan,
                    &format!("blk.{il}.ffn_up_shexp.weight"),
                    hidden,
                    cfg.shared_expert_ffn_dim,
                )?;
                plan_mat(
                    &mut plan,
                    &format!("blk.{il}.ffn_down_shexp.weight"),
                    cfg.shared_expert_ffn_dim,
                    hidden,
                )?;
            }
            let hi = format!("blk.{il}.hadamard_moe_in.signs");
            if split.tensor(&hi).is_some() {
                plan_f32(&mut plan, &hi, hidden)?;
            }
            let hd_s = format!("blk.{il}.hadamard_moe_down.signs");
            if split.tensor(&hd_s).is_some() {
                plan_f32(&mut plan, &hd_s, cfg.expert_ffn_dim)?;
            }
        }

        let want_mtp = load_mtp && cfg.mtp_layers > 0;
        let mtp_il = cfg.trunk_layers;
        if want_mtp {
            plan_mat(
                &mut plan,
                &format!("blk.{mtp_il}.nextn.eh_proj.weight"),
                2 * hidden,
                hidden,
            )?;
            plan_f32(
                &mut plan,
                &format!("blk.{mtp_il}.nextn.enorm.weight"),
                hidden,
            )?;
            plan_f32(
                &mut plan,
                &format!("blk.{mtp_il}.nextn.hnorm.weight"),
                hc_dim,
            )?;
            plan_f32(
                &mut plan,
                &format!("blk.{mtp_il}.nextn.hc_head_norm.weight"),
                hc_dim,
            )?;
            plan_mat(
                &mut plan,
                &format!("blk.{mtp_il}.nextn.hc_head_down.weight"),
                hc_dim,
                hc_lr,
            )?;
            plan_mat(
                &mut plan,
                &format!("blk.{mtp_il}.nextn.hc_head_up.weight"),
                hc_lr,
                hc_dim,
            )?;
            for prefix in ["hc_attn", "hc_ffn"] {
                plan_f32(
                    &mut plan,
                    &format!("blk.{mtp_il}.{prefix}_norm.weight"),
                    hc_dim,
                )?;
                let di = format!("blk.{mtp_il}.{prefix}_down_inject.weight");
                if split.tensor(&di).is_some() {
                    plan_mat(&mut plan, &di, hc_dim, hc_lr + hc)?;
                } else {
                    plan_mat(
                        &mut plan,
                        &format!("blk.{mtp_il}.{prefix}_down.weight"),
                        hc_dim,
                        hc_lr,
                    )?;
                    plan_mat(
                        &mut plan,
                        &format!("blk.{mtp_il}.{prefix}_inject.weight"),
                        hc_dim,
                        hc,
                    )?;
                }
                plan_mat(
                    &mut plan,
                    &format!("blk.{mtp_il}.{prefix}_up.weight"),
                    hc_lr,
                    hc_dim,
                )?;
            }
            plan_mat(
                &mut plan,
                &format!("blk.{mtp_il}.attn_q.weight"),
                hidden,
                nh * 2 * hd,
            )?;
            plan_mat(
                &mut plan,
                &format!("blk.{mtp_il}.attn_k.weight"),
                hidden,
                nkv * hd,
            )?;
            plan_mat(
                &mut plan,
                &format!("blk.{mtp_il}.attn_v.weight"),
                hidden,
                nkv * hd,
            )?;
            plan_mat(
                &mut plan,
                &format!("blk.{mtp_il}.attn_output.weight"),
                nh * hd,
                hidden,
            )?;
            plan_f32(&mut plan, &format!("blk.{mtp_il}.attn_q_norm.weight"), hd)?;
            plan_f32(&mut plan, &format!("blk.{mtp_il}.attn_k_norm.weight"), hd)?;
            plan_mat(
                &mut plan,
                &format!("blk.{mtp_il}.indexer.q_proj.weight"),
                hidden,
                cfg.indexer_n_head * cfg.indexer_head_size,
            )?;
            plan_mat(
                &mut plan,
                &format!("blk.{mtp_il}.indexer.k_proj.weight"),
                hidden,
                cfg.indexer_head_size,
            )?;
            plan_f32(
                &mut plan,
                &format!("blk.{mtp_il}.indexer.q_norm.weight"),
                cfg.indexer_head_size,
            )?;
            plan_f32(
                &mut plan,
                &format!("blk.{mtp_il}.indexer.k_norm.weight"),
                cfg.indexer_head_size,
            )?;
            plan_mat(
                &mut plan,
                &format!("blk.{mtp_il}.ffn_gate_inp.weight"),
                hidden,
                cfg.expert_count,
            )?;
            plan_exps(
                &mut plan,
                &format!("blk.{mtp_il}.ffn_gate_exps.weight"),
                hidden,
                cfg.expert_ffn_dim,
                cfg.expert_count,
            )?;
            plan_exps(
                &mut plan,
                &format!("blk.{mtp_il}.ffn_up_exps.weight"),
                hidden,
                cfg.expert_ffn_dim,
                cfg.expert_count,
            )?;
            plan_exps(
                &mut plan,
                &format!("blk.{mtp_il}.ffn_down_exps.weight"),
                cfg.expert_ffn_dim,
                hidden,
                cfg.expert_count,
            )?;
            let sh_inp = format!("blk.{mtp_il}.ffn_gate_inp_shexp.weight");
            if cfg.shared_expert_ffn_dim > 0 && split.tensor(&sh_inp).is_some() {
                plan_f32(&mut plan, &sh_inp, hidden)?;
                plan_mat(
                    &mut plan,
                    &format!("blk.{mtp_il}.ffn_gate_shexp.weight"),
                    hidden,
                    cfg.shared_expert_ffn_dim,
                )?;
                plan_mat(
                    &mut plan,
                    &format!("blk.{mtp_il}.ffn_up_shexp.weight"),
                    hidden,
                    cfg.shared_expert_ffn_dim,
                )?;
                plan_mat(
                    &mut plan,
                    &format!("blk.{mtp_il}.ffn_down_shexp.weight"),
                    cfg.shared_expert_ffn_dim,
                    hidden,
                )?;
            }
            let hi = format!("blk.{mtp_il}.hadamard_moe_in.signs");
            if split.tensor(&hi).is_some() {
                plan_f32(&mut plan, &hi, hidden)?;
            }
            let hd_s = format!("blk.{mtp_il}.hadamard_moe_down.signs");
            if split.tensor(&hd_s).is_some() {
                plan_f32(&mut plan, &hd_s, cfg.expert_ffn_dim)?;
            }
        }

        // Pass 2: Allocate slabs and stream-upload every weight in exact planned order.
        let mut arena = plan.allocate(ctx)?;
        let upload_mat = |arena: &mut DeviceArena,
                          name: &str,
                          cols: usize,
                          rows: usize|
         -> Result<DevMat, Refusal> {
            let (kind, _) = check_mat_spec(&split, name, cols, rows)?;
            let (_, raw) = split.read_tensor_bytes(name)?;
            let bytes = arena.upload(&raw)?;
            Ok(DevMat {
                kind,
                rows,
                cols,
                bytes,
            })
        };
        let upload_exps = |arena: &mut DeviceArena,
                           name: &str,
                           cols: usize,
                           rows: usize,
                           exps: usize|
         -> Result<DevExps, Refusal> {
            let (kind, estride, _) = check_exps_spec(&split, name, cols, rows, exps)?;
            let (_, raw) = split.read_tensor_bytes(name)?;
            let bytes = arena.upload(&raw)?;
            Ok(DevExps {
                kind,
                rows,
                cols,
                expert_stride_bytes: estride,
                bytes,
            })
        };
        let upload_f32 =
            |arena: &mut DeviceArena, name: &str| -> Result<DeviceSlice<f32>, Refusal> {
                let v = split.read_tensor_f32(name)?;
                arena.upload(&v)
            };

        let tok_embd = upload_mat(&mut arena, "token_embd.weight", hidden, vocab)?;
        let output = upload_mat(&mut arena, out_name, hidden, vocab)?;
        let hc_head = DevHc {
            norm: upload_f32(&mut arena, "output_hc_norm.weight")?,
            down_inject: None,
            down: Some(upload_mat(
                &mut arena,
                "output_hc_down.weight",
                hc_dim,
                hc_lr,
            )?),
            inject: None,
            up: upload_mat(&mut arena, "output_hc_up.weight", hc_lr, hc_dim)?,
        };

        let mut layers = Vec::with_capacity(cfg.trunk_layers);
        for il in 0..cfg.trunk_layers {
            let ple = if let Some(ref pcfg) = cfg.ple
                && pcfg.layer == il
            {
                Some(DevPle {
                    key: upload_mat(
                        &mut arena,
                        &format!("blk.{il}.ple_key.weight"),
                        hidden,
                        hc_dim,
                    )?,
                    value: upload_mat(
                        &mut arena,
                        &format!("blk.{il}.ple_value.weight"),
                        hidden,
                        hidden,
                    )?,
                    norm_key: upload_f32(&mut arena, &format!("blk.{il}.ple_norm_key.weight"))?,
                    norm_query: upload_f32(&mut arena, &format!("blk.{il}.ple_norm_query.weight"))?,
                    norm_conv: upload_f32(&mut arena, &format!("blk.{il}.ple_norm_conv.weight"))?,
                    conv1d: upload_f32(&mut arena, &format!("blk.{il}.ple_conv1d.weight"))?,
                })
            } else {
                None
            };

            let load_hc = |arena: &mut DeviceArena, prefix: &str| -> Result<DevHc, Refusal> {
                let norm = upload_f32(arena, &format!("blk.{il}.{prefix}_norm.weight"))?;
                let di = format!("blk.{il}.{prefix}_down_inject.weight");
                let (down_inject, down, inject) = if split.tensor(&di).is_some() {
                    (
                        Some(upload_mat(arena, &di, hc_dim, hc_lr + hc)?),
                        None,
                        None,
                    )
                } else {
                    (
                        None,
                        Some(upload_mat(
                            arena,
                            &format!("blk.{il}.{prefix}_down.weight"),
                            hc_dim,
                            hc_lr,
                        )?),
                        Some(upload_mat(
                            arena,
                            &format!("blk.{il}.{prefix}_inject.weight"),
                            hc_dim,
                            hc,
                        )?),
                    )
                };
                let up = upload_mat(
                    arena,
                    &format!("blk.{il}.{prefix}_up.weight"),
                    hc_lr,
                    hc_dim,
                )?;
                Ok(DevHc {
                    norm,
                    down_inject,
                    down,
                    inject,
                    up,
                })
            };

            let hc_attn = load_hc(&mut arena, "hc_attn")?;
            let hc_ffn = load_hc(&mut arena, "hc_ffn")?;

            let mixer = if cfg.is_recurrent[il] {
                let qkvz = format!("blk.{il}.attn_qkv_gate.weight");
                let (wqkv_z, wqkv, wz) = if split.tensor(&qkvz).is_some() {
                    (
                        Some(upload_mat(
                            &mut arena,
                            &qkvz,
                            hidden,
                            conv_ch + cfg.ssm_inner_size,
                        )?),
                        None,
                        None,
                    )
                } else {
                    (
                        None,
                        Some(upload_mat(
                            &mut arena,
                            &format!("blk.{il}.attn_qkv.weight"),
                            hidden,
                            conv_ch,
                        )?),
                        Some(upload_mat(
                            &mut arena,
                            &format!("blk.{il}.attn_gate.weight"),
                            hidden,
                            cfg.ssm_inner_size,
                        )?),
                    )
                };
                let conv1d = upload_f32(&mut arena, &format!("blk.{il}.ssm_conv1d.weight"))?;
                let dt_bias = upload_f32(&mut arena, &format!("blk.{il}.ssm_dt.bias"))?;
                let ssm_a = upload_f32(&mut arena, &format!("blk.{il}.ssm_a"))?;
                let ba = format!("blk.{il}.ssm_beta_alpha.weight");
                let (beta_alpha, beta, alpha) = if split.tensor(&ba).is_some() {
                    (
                        Some(upload_mat(&mut arena, &ba, hidden, 2 * nv)?),
                        None,
                        None,
                    )
                } else {
                    (
                        None,
                        Some(upload_mat(
                            &mut arena,
                            &format!("blk.{il}.ssm_beta.weight"),
                            hidden,
                            nv,
                        )?),
                        Some(upload_mat(
                            &mut arena,
                            &format!("blk.{il}.ssm_alpha.weight"),
                            hidden,
                            nv,
                        )?),
                    )
                };
                let norm = upload_f32(&mut arena, &format!("blk.{il}.ssm_norm.weight"))?;
                let out = upload_mat(
                    &mut arena,
                    &format!("blk.{il}.ssm_out.weight"),
                    cfg.ssm_inner_size,
                    hidden,
                )?;
                DevMixer::Gdn(DevGdn {
                    wqkv_z,
                    wqkv,
                    wz,
                    conv1d,
                    dt_bias,
                    ssm_a,
                    beta_alpha,
                    beta,
                    alpha,
                    norm,
                    out,
                })
            } else {
                DevMixer::Qsa(DevQsa {
                    wq: upload_mat(
                        &mut arena,
                        &format!("blk.{il}.attn_q.weight"),
                        hidden,
                        nh * 2 * hd,
                    )?,
                    wk: upload_mat(
                        &mut arena,
                        &format!("blk.{il}.attn_k.weight"),
                        hidden,
                        nkv * hd,
                    )?,
                    wv: upload_mat(
                        &mut arena,
                        &format!("blk.{il}.attn_v.weight"),
                        hidden,
                        nkv * hd,
                    )?,
                    wo: upload_mat(
                        &mut arena,
                        &format!("blk.{il}.attn_output.weight"),
                        nh * hd,
                        hidden,
                    )?,
                    q_norm: upload_f32(&mut arena, &format!("blk.{il}.attn_q_norm.weight"))?,
                    k_norm: upload_f32(&mut arena, &format!("blk.{il}.attn_k_norm.weight"))?,
                    idx_q_proj: upload_mat(
                        &mut arena,
                        &format!("blk.{il}.indexer.q_proj.weight"),
                        hidden,
                        cfg.indexer_n_head * cfg.indexer_head_size,
                    )?,
                    idx_k_proj: upload_mat(
                        &mut arena,
                        &format!("blk.{il}.indexer.k_proj.weight"),
                        hidden,
                        cfg.indexer_head_size,
                    )?,
                    idx_q_norm: upload_f32(&mut arena, &format!("blk.{il}.indexer.q_norm.weight"))?,
                    idx_k_norm: upload_f32(&mut arena, &format!("blk.{il}.indexer.k_norm.weight"))?,
                })
            };

            let router = upload_mat(
                &mut arena,
                &format!("blk.{il}.ffn_gate_inp.weight"),
                hidden,
                cfg.expert_count,
            )?;
            let gate_exps = upload_exps(
                &mut arena,
                &format!("blk.{il}.ffn_gate_exps.weight"),
                hidden,
                cfg.expert_ffn_dim,
                cfg.expert_count,
            )?;
            let up_exps = upload_exps(
                &mut arena,
                &format!("blk.{il}.ffn_up_exps.weight"),
                hidden,
                cfg.expert_ffn_dim,
                cfg.expert_count,
            )?;
            let down_exps = upload_exps(
                &mut arena,
                &format!("blk.{il}.ffn_down_exps.weight"),
                cfg.expert_ffn_dim,
                hidden,
                cfg.expert_count,
            )?;

            let sh_inp_n = format!("blk.{il}.ffn_gate_inp_shexp.weight");
            let (shexp_gate_inp, shexp_gate, shexp_up, shexp_down) =
                if cfg.shared_expert_ffn_dim > 0 && split.tensor(&sh_inp_n).is_some() {
                    (
                        Some(upload_f32(&mut arena, &sh_inp_n)?),
                        Some(upload_mat(
                            &mut arena,
                            &format!("blk.{il}.ffn_gate_shexp.weight"),
                            hidden,
                            cfg.shared_expert_ffn_dim,
                        )?),
                        Some(upload_mat(
                            &mut arena,
                            &format!("blk.{il}.ffn_up_shexp.weight"),
                            hidden,
                            cfg.shared_expert_ffn_dim,
                        )?),
                        Some(upload_mat(
                            &mut arena,
                            &format!("blk.{il}.ffn_down_shexp.weight"),
                            cfg.shared_expert_ffn_dim,
                            hidden,
                        )?),
                    )
                } else {
                    (None, None, None, None)
                };

            let hi = format!("blk.{il}.hadamard_moe_in.signs");
            let hadamard_in_signs = if split.tensor(&hi).is_some() {
                Some(upload_f32(&mut arena, &hi)?)
            } else {
                None
            };
            let hd_s = format!("blk.{il}.hadamard_moe_down.signs");
            let hadamard_down_signs = if split.tensor(&hd_s).is_some() {
                Some(upload_f32(&mut arena, &hd_s)?)
            } else {
                None
            };

            layers.push(DevLayer {
                ple,
                hc_attn,
                mixer,
                hc_ffn,
                moe: DevMoe {
                    router,
                    gate_exps,
                    up_exps,
                    down_exps,
                    shexp_gate_inp,
                    shexp_gate,
                    shexp_up,
                    shexp_down,
                    hadamard_in_signs,
                    hadamard_down_signs,
                },
            });
        }

        // Allocate sequence state buffers.
        let gdn_n = cfg.gdn_trunk_count();
        let qsa_n = cfg.qsa_trunk_count();
        let keep = cfg.ssm_conv_kernel.saturating_sub(1);
        let ple_hist_elems = cfg.ple.as_ref().map_or(1, |p| {
            (p.conv_kernel.saturating_sub(1)) * p.ngram_size * hc_dim
        });
        let d_ple_conv_hist = DeviceSlice::<f32>::zeroed(ctx, ple_hist_elems)?;

        let mut d_gdn_conv_hist = Vec::with_capacity(gdn_n);
        let mut d_gdn_state = Vec::with_capacity(gdn_n);
        for _ in 0..gdn_n {
            d_gdn_conv_hist.push(DeviceSlice::<f32>::zeroed(ctx, keep * conv_ch)?);
            d_gdn_state.push(DeviceSlice::<f32>::zeroed(ctx, nv * ssm_d * ssm_d)?);
        }
        let max_blocks = ctx_limit
            .checked_div(cfg.indexer_kpool)
            .map_or(1, |q| q + 1);

        let mtp = if want_mtp {
            let load_mtp_hc = |arena: &mut DeviceArena, prefix: &str| -> Result<DevHc, Refusal> {
                let norm = upload_f32(arena, &format!("blk.{mtp_il}.{prefix}_norm.weight"))?;
                let di = format!("blk.{mtp_il}.{prefix}_down_inject.weight");
                let (down_inject, down, inject) = if split.tensor(&di).is_some() {
                    (
                        Some(upload_mat(arena, &di, hc_dim, hc_lr + hc)?),
                        None,
                        None,
                    )
                } else {
                    (
                        None,
                        Some(upload_mat(
                            arena,
                            &format!("blk.{mtp_il}.{prefix}_down.weight"),
                            hc_dim,
                            hc_lr,
                        )?),
                        Some(upload_mat(
                            arena,
                            &format!("blk.{mtp_il}.{prefix}_inject.weight"),
                            hc_dim,
                            hc,
                        )?),
                    )
                };
                let up = upload_mat(
                    arena,
                    &format!("blk.{mtp_il}.{prefix}_up.weight"),
                    hc_lr,
                    hc_dim,
                )?;
                Ok(DevHc {
                    norm,
                    down_inject,
                    down,
                    inject,
                    up,
                })
            };
            let eh_proj = upload_mat(
                &mut arena,
                &format!("blk.{mtp_il}.nextn.eh_proj.weight"),
                2 * hidden,
                hidden,
            )?;
            let enorm = upload_f32(&mut arena, &format!("blk.{mtp_il}.nextn.enorm.weight"))?;
            let hnorm = upload_f32(&mut arena, &format!("blk.{mtp_il}.nextn.hnorm.weight"))?;
            let mtp_hc_head = DevHc {
                norm: upload_f32(
                    &mut arena,
                    &format!("blk.{mtp_il}.nextn.hc_head_norm.weight"),
                )?,
                down_inject: None,
                down: Some(upload_mat(
                    &mut arena,
                    &format!("blk.{mtp_il}.nextn.hc_head_down.weight"),
                    hc_dim,
                    hc_lr,
                )?),
                inject: None,
                up: upload_mat(
                    &mut arena,
                    &format!("blk.{mtp_il}.nextn.hc_head_up.weight"),
                    hc_lr,
                    hc_dim,
                )?,
            };
            let hc_attn = load_mtp_hc(&mut arena, "hc_attn")?;
            let hc_ffn = load_mtp_hc(&mut arena, "hc_ffn")?;
            let qsa = DevQsa {
                wq: upload_mat(
                    &mut arena,
                    &format!("blk.{mtp_il}.attn_q.weight"),
                    hidden,
                    nh * 2 * hd,
                )?,
                wk: upload_mat(
                    &mut arena,
                    &format!("blk.{mtp_il}.attn_k.weight"),
                    hidden,
                    nkv * hd,
                )?,
                wv: upload_mat(
                    &mut arena,
                    &format!("blk.{mtp_il}.attn_v.weight"),
                    hidden,
                    nkv * hd,
                )?,
                wo: upload_mat(
                    &mut arena,
                    &format!("blk.{mtp_il}.attn_output.weight"),
                    nh * hd,
                    hidden,
                )?,
                q_norm: upload_f32(&mut arena, &format!("blk.{mtp_il}.attn_q_norm.weight"))?,
                k_norm: upload_f32(&mut arena, &format!("blk.{mtp_il}.attn_k_norm.weight"))?,
                idx_q_proj: upload_mat(
                    &mut arena,
                    &format!("blk.{mtp_il}.indexer.q_proj.weight"),
                    hidden,
                    cfg.indexer_n_head * cfg.indexer_head_size,
                )?,
                idx_k_proj: upload_mat(
                    &mut arena,
                    &format!("blk.{mtp_il}.indexer.k_proj.weight"),
                    hidden,
                    cfg.indexer_head_size,
                )?,
                idx_q_norm: upload_f32(&mut arena, &format!("blk.{mtp_il}.indexer.q_norm.weight"))?,
                idx_k_norm: upload_f32(&mut arena, &format!("blk.{mtp_il}.indexer.k_norm.weight"))?,
            };
            let router = upload_mat(
                &mut arena,
                &format!("blk.{mtp_il}.ffn_gate_inp.weight"),
                hidden,
                cfg.expert_count,
            )?;
            let gate_exps = upload_exps(
                &mut arena,
                &format!("blk.{mtp_il}.ffn_gate_exps.weight"),
                hidden,
                cfg.expert_ffn_dim,
                cfg.expert_count,
            )?;
            let up_exps = upload_exps(
                &mut arena,
                &format!("blk.{mtp_il}.ffn_up_exps.weight"),
                hidden,
                cfg.expert_ffn_dim,
                cfg.expert_count,
            )?;
            let down_exps = upload_exps(
                &mut arena,
                &format!("blk.{mtp_il}.ffn_down_exps.weight"),
                cfg.expert_ffn_dim,
                hidden,
                cfg.expert_count,
            )?;
            let sh_inp_n = format!("blk.{mtp_il}.ffn_gate_inp_shexp.weight");
            let (shexp_gate_inp, shexp_gate, shexp_up, shexp_down) =
                if cfg.shared_expert_ffn_dim > 0 && split.tensor(&sh_inp_n).is_some() {
                    (
                        Some(upload_f32(&mut arena, &sh_inp_n)?),
                        Some(upload_mat(
                            &mut arena,
                            &format!("blk.{mtp_il}.ffn_gate_shexp.weight"),
                            hidden,
                            cfg.shared_expert_ffn_dim,
                        )?),
                        Some(upload_mat(
                            &mut arena,
                            &format!("blk.{mtp_il}.ffn_up_shexp.weight"),
                            hidden,
                            cfg.shared_expert_ffn_dim,
                        )?),
                        Some(upload_mat(
                            &mut arena,
                            &format!("blk.{mtp_il}.ffn_down_shexp.weight"),
                            cfg.shared_expert_ffn_dim,
                            hidden,
                        )?),
                    )
                } else {
                    (None, None, None, None)
                };
            let hi = format!("blk.{mtp_il}.hadamard_moe_in.signs");
            let hadamard_in_signs = if split.tensor(&hi).is_some() {
                Some(upload_f32(&mut arena, &hi)?)
            } else {
                None
            };
            let hd_s = format!("blk.{mtp_il}.hadamard_moe_down.signs");
            let hadamard_down_signs = if split.tensor(&hd_s).is_some() {
                Some(upload_f32(&mut arena, &hd_s)?)
            } else {
                None
            };
            let mut ckpt_ple_conv = Vec::with_capacity(MAX_QWEN4_DRAFT);
            let mut ckpt_gdn_conv = Vec::with_capacity(MAX_QWEN4_DRAFT);
            let mut ckpt_gdn_state = Vec::with_capacity(MAX_QWEN4_DRAFT);
            for _ in 0..MAX_QWEN4_DRAFT {
                ckpt_ple_conv.push(DeviceSlice::<f32>::zeroed(ctx, ple_hist_elems)?);
                let mut gc = Vec::with_capacity(gdn_n);
                let mut gs = Vec::with_capacity(gdn_n);
                for _ in 0..gdn_n {
                    gc.push(DeviceSlice::<f32>::zeroed(ctx, keep * conv_ch)?);
                    gs.push(DeviceSlice::<f32>::zeroed(ctx, nv * ssm_d * ssm_d)?);
                }
                ckpt_gdn_conv.push(gc);
                ckpt_gdn_state.push(gs);
            }
            Some(DevMtp {
                layer_idx: mtp_il,
                eh_proj,
                enorm,
                hnorm,
                hc_head: mtp_hc_head,
                hc_attn,
                qsa,
                hc_ffn,
                moe: DevMoe {
                    router,
                    gate_exps,
                    up_exps,
                    down_exps,
                    shexp_gate_inp,
                    shexp_gate,
                    shexp_up,
                    shexp_down,
                    hadamard_in_signs,
                    hadamard_down_signs,
                },
                mtp_pos: 0,
                mtp_dirty: false,
                k_cache: {
                    let b = DeviceSlice::<u16>::scratch(ctx, ctx_limit * nkv * hd)?;
                    b.zero_all_words()?;
                    b
                },
                v_cache: {
                    let b = DeviceSlice::<u16>::scratch(ctx, ctx_limit * nkv * hd)?;
                    b.zero_all_words()?;
                    b
                },
                idx_k_raw: {
                    let b = DeviceSlice::<f32>::scratch(ctx, ctx_limit * cfg.indexer_head_size)?;
                    b.zero_all_words()?;
                    b
                },
                idx_k_pooled: {
                    let b = DeviceSlice::<f32>::scratch(ctx, max_blocks * cfg.indexer_head_size)?;
                    b.zero_all_words()?;
                    b
                },
                d_enorm: DeviceSlice::scratch(ctx, hidden)?,
                d_hnorm: DeviceSlice::scratch(ctx, hc_dim)?,
                d_eh: DeviceSlice::scratch(ctx, hc * 2 * hidden)?,
                d_h_nextn: {
                    let b = DeviceSlice::<f32>::scratch(ctx, hc_dim)?;
                    b.zero_all_words()?;
                    b
                },
                d_h_nextn_batch: DeviceSlice::scratch(ctx, MAX_QWEN4_BATCH * hc_dim)?,
                ckpt_ple_conv,
                ckpt_gdn_conv,
                ckpt_gdn_state,
            })
        } else {
            None
        };
        let mut d_qsa_k_cache = Vec::with_capacity(qsa_n);
        let mut d_qsa_v_cache = Vec::with_capacity(qsa_n);
        let mut d_idx_k_raw = Vec::with_capacity(qsa_n);
        let mut d_idx_k_pooled = Vec::with_capacity(qsa_n);
        for _ in 0..qsa_n {
            d_qsa_k_cache.push(DeviceSlice::<u16>::zeroed(ctx, ctx_limit * nkv * hd)?);
            d_qsa_v_cache.push(DeviceSlice::<u16>::zeroed(ctx, ctx_limit * nkv * hd)?);
            d_idx_k_raw.push(DeviceSlice::<f32>::zeroed(
                ctx,
                ctx_limit * cfg.indexer_head_size,
            )?);
            d_idx_k_pooled.push(DeviceSlice::<f32>::zeroed(
                ctx,
                max_blocks * cfg.indexer_head_size,
            )?);
        }

        let am_blocks = vocab.div_ceil(VOCAB_CHUNK);
        let k_used = cfg.expert_used_count.max(1);
        let exp_ffn = cfg.expert_ffn_dim.max(1);
        let sh_ffn = cfg.shared_expert_ffn_dim.max(1);
        let max_sel = cfg
            .indexer_top_k
            .checked_add(cfg.indexer_kpool.max(4))
            .ok_or(Refusal::Size)?;
        let idx_q_elems = cfg
            .indexer_n_head
            .checked_mul(cfg.indexer_head_size)
            .ok_or(Refusal::Size)?
            .max(1);
        let rope_stride = cfg.rope_dim.div_ceil(64) * 64;
        let rope_table_host =
            build_rope_table(cfg.rope_dim, rope_stride, ctx_limit, cfg.rope_freq_base);
        let d_rope_table = DeviceSlice::upload(ctx, &rope_table_host)?;
        let moe_logit_elems = cfg.expert_count.max(1);
        let moe_topk_elems = k_used.max(16);
        let mut qsa_lora = Vec::with_capacity(qsa_n);
        for _ in 0..qsa_n {
            qsa_lora.push(DevQsaLora::default());
        }

        Ok(Self {
            ctx: ctx.clone(),
            cfg,
            ctx_limit,
            stream,
            _ops_mod: ops_mod,
            ops_fn,
            _moe_mod: moe_mod,
            moe_fn,
            _nb_quant_mod: nb_quant_mod,
            nb_quant_fn,
            _nb_ops_mod: nb_ops_mod,
            nb_ops_fn,
            gdn_k,
            tq1_k,
            _arena: arena,
            used_vram_bytes: planned_bytes.get(),
            model_fingerprint,
            luts,
            ple_reader,
            tok_embd,
            output,
            hc_head,
            layers,
            mtp,
            qsa_lora,
            d_lora_tmp: DeviceSlice::scratch(ctx, MAX_QWEN4_BATCH * 256)?,
            pos: 0,
            tokens_hist: Vec::new(),
            d_ple_conv_hist,
            d_gdn_conv_hist,
            d_gdn_state,
            d_qsa_k_cache,
            d_qsa_v_cache,
            d_idx_k_raw,
            d_idx_k_pooled,
            d_tok_id: DeviceSlice::zeroed(ctx, MAX_QWEN4_BATCH)?,
            rope_stride,
            d_rope_table,
            d_tok_emb: DeviceSlice::scratch(ctx, MAX_QWEN4_BATCH * hidden)?,
            d_res_hc: DeviceSlice::scratch(ctx, MAX_QWEN4_BATCH * hc_dim)?,
            d_xn: DeviceSlice::scratch(ctx, MAX_QWEN4_BATCH * hc_dim)?,
            d_hc_lo_inj: DeviceSlice::scratch(ctx, MAX_QWEN4_BATCH * (hc_lr + hc))?,
            d_hc_lo_inj_one: DeviceSlice::scratch(ctx, hc_lr + hc)?,
            d_hc_lo: DeviceSlice::scratch(ctx, MAX_QWEN4_BATCH * hc_lr)?,
            d_hc_inj: DeviceSlice::scratch(ctx, MAX_QWEN4_BATCH * hc)?,
            d_hc_inj_one: DeviceSlice::scratch(ctx, hc)?,
            d_hc_gate: DeviceSlice::scratch(ctx, MAX_QWEN4_BATCH * hc_dim)?,
            d_cur: DeviceSlice::scratch(ctx, MAX_QWEN4_BATCH * hidden)?,
            d_blk_out: DeviceSlice::scratch(ctx, MAX_QWEN4_BATCH * hidden)?,
            d_ple_emb: DeviceSlice::scratch(ctx, MAX_QWEN4_BATCH * hidden)?,
            d_ple_key: DeviceSlice::scratch(ctx, MAX_QWEN4_BATCH * hc_dim)?,
            d_ple_val: DeviceSlice::scratch(ctx, MAX_QWEN4_BATCH * hidden)?,
            d_ple_knorm: DeviceSlice::scratch(ctx, hc_dim)?,
            d_ple_qnorm: DeviceSlice::scratch(ctx, hc_dim)?,
            d_ple_gated: DeviceSlice::scratch(ctx, hc_dim)?,
            d_ple_cnorm: DeviceSlice::scratch(ctx, hc_dim)?,
            d_gdn_qkvz: DeviceSlice::scratch(ctx, MAX_QWEN4_BATCH * (conv_ch + nv * ssm_d))?,
            d_gdn_qkv_split: DeviceSlice::scratch(ctx, MAX_QWEN4_BATCH * conv_ch)?,
            d_gdn_z_split: DeviceSlice::scratch(ctx, MAX_QWEN4_BATCH * nv * ssm_d)?,
            d_gdn_conv_out: DeviceSlice::scratch(ctx, conv_ch)?,
            d_gdn_q_norm: DeviceSlice::scratch(ctx, conv_ch)?,
            d_gdn_k_norm: DeviceSlice::scratch(ctx, conv_ch)?,
            d_gdn_ba: DeviceSlice::scratch(ctx, MAX_QWEN4_BATCH * 2 * nv)?,
            d_gdn_ba_one: DeviceSlice::scratch(ctx, 2 * nv)?,
            d_gdn_beta_raw: DeviceSlice::scratch(ctx, MAX_QWEN4_BATCH * nv)?,
            d_gdn_beta_raw_one: DeviceSlice::scratch(ctx, nv)?,
            d_gdn_alpha_raw: DeviceSlice::scratch(ctx, MAX_QWEN4_BATCH * nv)?,
            d_gdn_alpha_raw_one: DeviceSlice::scratch(ctx, nv)?,
            d_gdn_beta: DeviceSlice::scratch(ctx, nv)?,
            d_gdn_decay: DeviceSlice::scratch(ctx, nv)?,
            d_gdn_y: DeviceSlice::scratch(ctx, nv * ssm_d)?,
            d_gdn_ynorm: DeviceSlice::scratch(ctx, MAX_QWEN4_BATCH * nv * ssm_d)?,
            d_qsa_qg: DeviceSlice::scratch(ctx, MAX_QWEN4_BATCH * nh * 2 * hd)?,
            d_qsa_k_in: DeviceSlice::scratch(ctx, MAX_QWEN4_BATCH * nkv * hd)?,
            d_qsa_v_in: DeviceSlice::scratch(ctx, MAX_QWEN4_BATCH * nkv * hd)?,
            d_qsa_q: DeviceSlice::scratch(ctx, nh * hd)?,
            d_qsa_gate: DeviceSlice::scratch(ctx, nh * hd)?,
            d_qsa_attn: DeviceSlice::scratch(ctx, MAX_QWEN4_BATCH * nh * hd)?,
            d_idx_q_raw: DeviceSlice::scratch(ctx, idx_q_elems)?,
            d_idx_q_norm: DeviceSlice::scratch(ctx, idx_q_elems)?,
            d_idx_scores: DeviceSlice::scratch(ctx, max_blocks)?,
            d_idx_sel: DeviceSlice::scratch(ctx, max_sel)?,
            d_moe_logits: DeviceSlice::scratch(ctx, MAX_QWEN4_BATCH * moe_logit_elems)?,
            d_moe_ids: DeviceSlice::scratch(ctx, MAX_QWEN4_BATCH * moe_topk_elems)?,
            d_moe_ids_one: DeviceSlice::scratch(ctx, moe_topk_elems)?,
            d_moe_weights: DeviceSlice::scratch(ctx, MAX_QWEN4_BATCH * moe_topk_elems)?,
            d_moe_weights_one: DeviceSlice::scratch(ctx, moe_topk_elems)?,
            d_moe_in_rot: DeviceSlice::scratch(ctx, MAX_QWEN4_BATCH * hidden)?,
            d_moe_gate: DeviceSlice::scratch(ctx, k_used * exp_ffn)?,
            d_moe_up: DeviceSlice::scratch(ctx, k_used * exp_ffn)?,
            d_moe_mid: DeviceSlice::scratch(ctx, k_used * exp_ffn)?,
            d_moe_mid_rot: DeviceSlice::scratch(ctx, k_used * exp_ffn)?,
            d_moe_down_slots: DeviceSlice::scratch(ctx, k_used * hidden)?,
            d_shexp_gate_s: DeviceSlice::scratch(ctx, MAX_QWEN4_BATCH)?,
            d_shexp_gate_s_one: DeviceSlice::scratch(ctx, 1)?,
            d_shexp_g: DeviceSlice::scratch(ctx, MAX_QWEN4_BATCH * sh_ffn)?,
            d_shexp_u: DeviceSlice::scratch(ctx, MAX_QWEN4_BATCH * sh_ffn)?,
            d_shexp_m: DeviceSlice::scratch(ctx, MAX_QWEN4_BATCH * sh_ffn)?,
            d_shexp_out: DeviceSlice::scratch(ctx, MAX_QWEN4_BATCH * hidden)?,
            d_logits: DeviceSlice::scratch(ctx, MAX_QWEN4_VERIFY * vocab)?,
            d_am_vals: DeviceSlice::scratch(ctx, MAX_QWEN4_VERIFY * am_blocks)?,
            d_am_ids: DeviceSlice::scratch(ctx, MAX_QWEN4_VERIFY * am_blocks)?,
            d_am_out_id: DeviceSlice::scratch(ctx, MAX_QWEN4_VERIFY)?,
            d_dummy_u8: DeviceSlice::zeroed(ctx, 64)?,
        })
    }

    /// Validated model configuration.
    #[must_use]
    pub const fn config(&self) -> &Qwen4Config {
        &self.cfg
    }

    /// Canonical split-GGUF SHA-256 fingerprint when loaded via [`Self::load_for_serve`].
    #[must_use]
    pub const fn model_fingerprint(&self) -> Option<[u8; 32]> {
        self.model_fingerprint
    }

    /// Configured maximum context length.
    #[must_use]
    pub const fn ctx_limit(&self) -> usize {
        self.ctx_limit
    }

    /// Approximate GPU VRAM held by weights in bytes.
    #[must_use]
    pub const fn used_vram_bytes(&self) -> u64 {
        self.used_vram_bytes
    }

    /// Whether embedded `blk.40` native MTP weights are loaded.
    #[must_use]
    pub const fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// Current sequence position (tokens processed).
    #[must_use]
    pub const fn pos(&self) -> usize {
        self.pos
    }

    /// Reset all recurrent, PLE conv, KV, and QSA indexer caches to zero.
    pub fn reset(&mut self) -> Result<(), Refusal> {
        self.stream.synchronize()?;
        self.pos = 0;
        self.tokens_hist.clear();
        self.d_ple_conv_hist.zero_all_words()?;
        for b in &self.d_gdn_conv_hist {
            b.zero_all_words()?;
        }
        for b in &self.d_gdn_state {
            b.zero_all_words()?;
        }
        for s in 0..self.d_qsa_k_cache.len() {
            self.d_qsa_k_cache[s].zero_all_words()?;
            self.d_qsa_v_cache[s].zero_all_words()?;
            self.d_idx_k_raw[s].zero_all_words()?;
            self.d_idx_k_pooled[s].zero_all_words()?;
        }
        if let Some(ref mut mtp) = self.mtp {
            mtp.mtp_pos = 0;
            mtp.mtp_dirty = false;
            mtp.k_cache.zero_all_words()?;
            mtp.v_cache.zero_all_words()?;
            mtp.idx_k_raw.zero_all_words()?;
            mtp.idx_k_pooled.zero_all_words()?;
            mtp.d_h_nextn.zero_all_words()?;
        }
        Ok(())
    }

    /// Clear any active hot-swap attention LoRA adapters (zeroizing GPU VRAM).
    pub fn clear_lora(&mut self) {
        let _ = self.stream.synchronize();
        for slot in &mut self.qsa_lora {
            *slot = DevQsaLora::default();
        }
    }

    /// Install a validated `SLIPSTONE-LORA-SEAM` [`crate::lora::LoraAdapter`] onto
    /// Qwen4's QSA attention layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`).
    ///
    /// Fail-closed: rejects any pair targeting a non-QSA layer, unsupported
    /// projection, or mismatched matrix dimensions before touching active state.
    pub fn install_lora_adapter(
        &mut self,
        adapter: &crate::lora::LoraAdapter,
    ) -> Result<(), Refusal> {
        use crate::lora::LoraTarget;

        let hidden = self.cfg.hidden_size;
        let q_out = self.cfg.attn_heads * 2 * self.cfg.attn_head_dim;
        let kv_out = self.cfg.attn_kv_heads * self.cfg.attn_head_dim;
        let o_in = self.cfg.attn_heads * self.cfg.attn_head_dim;

        // Pass 1: fail-closed validation across all pairs.
        for pair in &adapter.pairs {
            if self.cfg.qsa_slot(pair.layer).is_none() {
                return Err(bad(format!(
                    "LoRA adapter {} targets non-QSA layer {}",
                    adapter.name, pair.layer
                )));
            }
            if pair.rank == 0 || pair.rank > 256 || !pair.scale.is_finite() {
                return Err(bad(format!(
                    "LoRA adapter {} invalid rank={} scale={}",
                    adapter.name, pair.rank, pair.scale
                )));
            }
            let (want_in, want_out) = match pair.target {
                LoraTarget::QProj => (hidden, q_out),
                LoraTarget::KProj | LoraTarget::VProj => (hidden, kv_out),
                LoraTarget::OProj => (o_in, hidden),
                other => {
                    return Err(bad(format!(
                        "LoRA adapter {} unsupported Qwen4 target {other:?} on layer {}",
                        adapter.name, pair.layer
                    )));
                }
            };
            if pair.in_dim != want_in || pair.out_dim != want_out {
                return Err(bad(format!(
                    "LoRA adapter {} layer {} {:?} shape ({},{}) != ({want_in},{want_out})",
                    adapter.name, pair.layer, pair.target, pair.in_dim, pair.out_dim
                )));
            }
            let want_a = pair.rank.checked_mul(want_in).ok_or(Refusal::Size)?;
            let want_b = want_out.checked_mul(pair.rank).ok_or(Refusal::Size)?;
            if pair.a.len() != want_a || pair.b.len() != want_b {
                return Err(bad(format!(
                    "LoRA adapter {} layer {} {:?} buffer lens ({},{}) != ({want_a},{want_b})",
                    adapter.name,
                    pair.layer,
                    pair.target,
                    pair.a.len(),
                    pair.b.len()
                )));
            }
            if !pair.a.iter().all(|v| v.is_finite()) || !pair.b.iter().all(|v| v.is_finite()) {
                return Err(bad(format!(
                    "LoRA adapter {} layer {} {:?} contains non-finite weights",
                    adapter.name, pair.layer, pair.target
                )));
            }
        }

        // Pass 2: upload into individually zeroizing wrappers, then atomically swap.
        let mut next: Vec<DevQsaLora> = (0..self.qsa_lora.len())
            .map(|_| DevQsaLora::default())
            .collect();
        for pair in &adapter.pairs {
            let slot = self
                .cfg
                .qsa_slot(pair.layer)
                .ok_or_else(|| bad("qsa slot"))?;
            let a = ZeroizingDevF32(DeviceSlice::upload(&self.ctx, &pair.a)?);
            let b = ZeroizingDevF32(DeviceSlice::upload(&self.ctx, &pair.b)?);
            let dev = DevLoraPair {
                rank: pair.rank,
                scale: pair.scale,
                a,
                b,
            };
            match pair.target {
                LoraTarget::QProj => next[slot].q = Some(dev),
                LoraTarget::KProj => next[slot].k = Some(dev),
                LoraTarget::VProj => next[slot].v = Some(dev),
                LoraTarget::OProj => next[slot].o = Some(dev),
                _ => return Err(bad("unexpected target")),
            }
        }
        self.stream.synchronize()?;
        self.qsa_lora = next;
        Ok(())
    }

    /// Install a hot-swap rank-`r` LoRA pair onto QSA layer `layer` (`target` in `{"q","k","v","o"}`).
    pub fn set_qsa_lora(
        &mut self,
        ctx: &Context,
        layer: usize,
        target: &str,
        rank: usize,
        scale: f32,
        a_host: &[f32],
        b_host: &[f32],
    ) -> Result<(), Refusal> {
        let qsa_slot = self
            .cfg
            .qsa_slot(layer)
            .ok_or_else(|| bad(format!("layer {layer} is not a QSA attention layer")))?;
        if rank == 0 || rank > 256 || !scale.is_finite() {
            return Err(bad(format!("invalid LoRA rank={rank} scale={scale}")));
        }
        let hidden = self.cfg.hidden_size;
        let q_out = self.cfg.attn_heads * 2 * self.cfg.attn_head_dim;
        let kv_out = self.cfg.attn_kv_heads * self.cfg.attn_head_dim;
        let o_in = self.cfg.attn_heads * self.cfg.attn_head_dim;
        let (want_in, want_out) = match target {
            "q" => (hidden, q_out),
            "k" | "v" => (hidden, kv_out),
            "o" => (o_in, hidden),
            _ => return Err(bad(format!("unknown QSA LoRA target {target:?}"))),
        };
        let want_a = rank.checked_mul(want_in).ok_or(Refusal::Size)?;
        let want_b = want_out.checked_mul(rank).ok_or(Refusal::Size)?;
        if a_host.len() != want_a || b_host.len() != want_b {
            return Err(bad(format!(
                "QSA LoRA target {target:?} lens ({},{}) != ({want_a},{want_b})",
                a_host.len(),
                b_host.len()
            )));
        }
        if !a_host.iter().all(|v| v.is_finite()) || !b_host.iter().all(|v| v.is_finite()) {
            return Err(bad(format!(
                "QSA LoRA target {target:?} contains non-finite weights"
            )));
        }
        let a = ZeroizingDevF32(DeviceSlice::upload(ctx, a_host)?);
        let b = ZeroizingDevF32(DeviceSlice::upload(ctx, b_host)?);
        let pair = DevLoraPair { rank, scale, a, b };
        let dst = &mut self.qsa_lora[qsa_slot];
        match target {
            "q" => dst.q = Some(pair),
            "k" => dst.k = Some(pair),
            "v" => dst.v = Some(pair),
            "o" => dst.o = Some(pair),
            _ => return Err(bad(format!("unknown QSA LoRA target {target:?}"))),
        }
        Ok(())
    }

    fn supports_batch_alignment(&self) -> bool {
        self.cfg.hidden_size.is_multiple_of(64)
            && self.cfg.hc_low_rank.is_multiple_of(64)
            && (self.cfg.attn_kv_heads * self.cfg.attn_head_dim).is_multiple_of(64)
            && (self.cfg.attn_heads * self.cfg.attn_head_dim).is_multiple_of(64)
            && (self.cfg.ssm_num_k_heads * self.cfg.ssm_state_size).is_multiple_of(64)
            && self.cfg.ssm_inner_size.is_multiple_of(64)
            && self.cfg.ssm_conv_channels().is_multiple_of(64)
            && (self.cfg.shared_expert_ffn_dim == 0
                || self.cfg.shared_expert_ffn_dim.is_multiple_of(64))
    }

    fn rope_slice(&self, pos: usize) -> Result<DeviceSlice<f32>, Refusal> {
        self.d_rope_table
            .subslice(pos * self.rope_stride, self.rope_stride)
    }

    fn copy_f32(
        &self,
        src: &DeviceSlice<f32>,
        dst: &DeviceSlice<f32>,
        src_off: usize,
        dst_off: usize,
        n: usize,
    ) -> Result<(), Refusal> {
        if n == 0 {
            return Ok(());
        }
        let s_end = src_off.checked_add(n).ok_or(Refusal::Size)?;
        let d_end = dst_off.checked_add(n).ok_or(Refusal::Size)?;
        if s_end > src.len() || d_end > dst.len() {
            return Err(bad("copy_f32 out of bounds"));
        }
        let n_u32 = u32_of(n)?;
        self.ops_fn[OP_COPY_WORDS].launch_dims(
            Some(&self.stream),
            LaunchDims::linear(n_u32.div_ceil(256), 256),
            &[
                src.arg(),
                dst.arg(),
                Arg::U32(u32_of(src_off)?),
                Arg::U32(u32_of(dst_off)?),
                Arg::U32(n_u32),
            ],
        )
    }

    fn copy_u32(
        &self,
        src: &DeviceSlice<u32>,
        dst: &DeviceSlice<u32>,
        src_off: usize,
        dst_off: usize,
        n: usize,
    ) -> Result<(), Refusal> {
        if n == 0 {
            return Ok(());
        }
        let s_end = src_off.checked_add(n).ok_or(Refusal::Size)?;
        let d_end = dst_off.checked_add(n).ok_or(Refusal::Size)?;
        if s_end > src.len() || d_end > dst.len() {
            return Err(bad("copy_u32 out of bounds"));
        }
        let n_u32 = u32_of(n)?;
        self.ops_fn[OP_COPY_WORDS].launch_dims(
            Some(&self.stream),
            LaunchDims::linear(n_u32.div_ceil(256), 256),
            &[
                src.arg(),
                dst.arg(),
                Arg::U32(u32_of(src_off)?),
                Arg::U32(u32_of(dst_off)?),
                Arg::U32(n_u32),
            ],
        )
    }

    fn launch_matvec(
        &self,
        w: &DevMat,
        x: &DeviceSlice<f32>,
        y: &DeviceSlice<f32>,
    ) -> Result<(), Refusal> {
        let rows = u32_of(w.rows)?;
        let cols = u32_of(w.cols)?;
        match w.kind {
            Qwen4QuantKind::F32 => self.ops_fn[OP_F32_GEMV].launch_dims(
                Some(&self.stream),
                LaunchDims::linear(rows, 32),
                &[
                    w.bytes.arg(),
                    x.arg(),
                    y.arg(),
                    Arg::U32(rows),
                    Arg::U32(cols),
                ],
            ),
            Qwen4QuantKind::Q4K => self.nb_quant_fn[NB_GEMV_Q4K].launch_dims(
                Some(&self.stream),
                LaunchDims::linear(rows.div_ceil(4), 128),
                &[
                    w.bytes.arg(),
                    x.arg(),
                    y.arg(),
                    Arg::U32(rows),
                    Arg::U32(cols),
                ],
            ),
            Qwen4QuantKind::Q5K => self.nb_quant_fn[NB_GEMV_Q5K].launch_dims(
                Some(&self.stream),
                LaunchDims::linear(rows.div_ceil(4), 128),
                &[
                    w.bytes.arg(),
                    x.arg(),
                    y.arg(),
                    Arg::U32(rows),
                    Arg::U32(cols),
                ],
            ),
            Qwen4QuantKind::Q6K => self.nb_quant_fn[NB_GEMV_Q6K].launch_dims(
                Some(&self.stream),
                LaunchDims::linear(rows.div_ceil(4), 128),
                &[
                    w.bytes.arg(),
                    x.arg(),
                    y.arg(),
                    Arg::U32(rows),
                    Arg::U32(cols),
                ],
            ),
            Qwen4QuantKind::Q8_0 => self.nb_quant_fn[NB_GEMV_Q8_0].launch_dims(
                Some(&self.stream),
                LaunchDims::linear(rows.div_ceil(4), 128),
                &[
                    w.bytes.arg(),
                    x.arg(),
                    y.arg(),
                    Arg::U32(rows),
                    Arg::U32(cols),
                ],
            ),
            Qwen4QuantKind::F16 => self.nb_quant_fn[NB_GEMM_F16].launch_dims(
                Some(&self.stream),
                LaunchDims {
                    grid: [rows.div_ceil(4), 1, 1],
                    block: [128, 1, 1],
                    shared_mem_bytes: 0,
                },
                &[
                    w.bytes.arg(),
                    x.arg(),
                    y.arg(),
                    Arg::U32(rows),
                    Arg::U32(cols),
                    Arg::U32(1),
                ],
            ),
            Qwen4QuantKind::Bf16 => self.nb_quant_fn[NB_GEMM_BF16].launch_dims(
                Some(&self.stream),
                LaunchDims {
                    grid: [rows.div_ceil(4), 1, 1],
                    block: [128, 1, 1],
                    shared_mem_bytes: 0,
                },
                &[
                    w.bytes.arg(),
                    x.arg(),
                    y.arg(),
                    Arg::U32(rows),
                    Arg::U32(cols),
                    Arg::U32(1),
                ],
            ),
            Qwen4QuantKind::Q3K => {
                let mut y_alias = y.subslice(0, w.rows)?;
                self.tq1_k
                    .q3_k_gemv(&self.stream, &w.bytes, x, &mut y_alias, w.rows, w.cols, 1)
            }
            Qwen4QuantKind::Tq1_0 => {
                let mut y_alias = y.subslice(0, w.rows)?;
                self.tq1_k
                    .tq1_0_gemv(&self.stream, &w.bytes, x, &mut y_alias, w.rows, w.cols, 1)
            }
            Qwen4QuantKind::Iq2Xs
            | Qwen4QuantKind::Iq2S
            | Qwen4QuantKind::Iq3Xxs
            | Qwen4QuantKind::Iq3S
            | Qwen4QuantKind::Iq4Xs => {
                let dummy = DevExps {
                    kind: w.kind,
                    rows: w.rows,
                    cols: w.cols,
                    expert_stride_bytes: 0,
                    bytes: w.bytes.subslice(0, w.bytes.len())?,
                };
                self.launch_moe_exps(&dummy, x, &self.luts.zero_id, y, 1, false)
            }
            other => Err(bad(format!("unsupported dense matvec format {other:?}"))),
        }
    }

    fn launch_matmul_batch(
        &self,
        w: &DevMat,
        x: &DeviceSlice<f32>,
        y: &DeviceSlice<f32>,
        batch: usize,
    ) -> Result<(), Refusal> {
        if batch == 1 {
            return self.launch_matvec(w, x, y);
        }
        if batch == 0 || batch > MAX_QWEN4_BATCH {
            return Err(bad(format!("invalid batch size {batch}")));
        }
        let rows = u32_of(w.rows)?;
        let cols = u32_of(w.cols)?;
        let b_u32 = u32_of(batch)?;
        match w.kind {
            Qwen4QuantKind::F32 => self.ops_fn[OP_F32_GEMM].launch_dims(
                Some(&self.stream),
                LaunchDims {
                    grid: [rows, b_u32, 1],
                    block: [32, 1, 1],
                    shared_mem_bytes: 0,
                },
                &[
                    w.bytes.arg(),
                    x.arg(),
                    y.arg(),
                    Arg::U32(rows),
                    Arg::U32(cols),
                    Arg::U32(b_u32),
                ],
            ),
            Qwen4QuantKind::Q4K
            | Qwen4QuantKind::Q5K
            | Qwen4QuantKind::Q6K
            | Qwen4QuantKind::Q8_0
            | Qwen4QuantKind::F16
            | Qwen4QuantKind::Bf16 => {
                let kidx = match w.kind {
                    Qwen4QuantKind::Q4K => NB_GEMM_Q4K,
                    Qwen4QuantKind::Q5K => NB_GEMM_Q5K,
                    Qwen4QuantKind::Q6K => NB_GEMM_Q6K,
                    Qwen4QuantKind::Q8_0 => NB_GEMM_Q8_0,
                    Qwen4QuantKind::F16 => NB_GEMM_F16,
                    _ => NB_GEMM_BF16,
                };
                self.nb_quant_fn[kidx].launch_dims(
                    Some(&self.stream),
                    LaunchDims {
                        grid: [rows.div_ceil(4), 1, b_u32.div_ceil(8)],
                        block: [128, 1, 1],
                        shared_mem_bytes: 0,
                    },
                    &[
                        w.bytes.arg(),
                        x.arg(),
                        y.arg(),
                        Arg::U32(rows),
                        Arg::U32(cols),
                        Arg::U32(b_u32),
                    ],
                )
            }
            Qwen4QuantKind::Q3K => {
                let mut y_alias = y.subslice(0, batch * w.rows)?;
                self.tq1_k.q3_k_gemv(
                    &self.stream,
                    &w.bytes,
                    x,
                    &mut y_alias,
                    w.rows,
                    w.cols,
                    batch,
                )
            }
            Qwen4QuantKind::Tq1_0 => {
                let mut y_alias = y.subslice(0, batch * w.rows)?;
                self.tq1_k.tq1_0_gemv(
                    &self.stream,
                    &w.bytes,
                    x,
                    &mut y_alias,
                    w.rows,
                    w.cols,
                    batch,
                )
            }
            Qwen4QuantKind::Iq2Xs
            | Qwen4QuantKind::Iq2S
            | Qwen4QuantKind::Iq3Xxs
            | Qwen4QuantKind::Iq3S
            | Qwen4QuantKind::Iq4Xs => {
                let dummy = DevExps {
                    kind: w.kind,
                    rows: w.rows,
                    cols: w.cols,
                    expert_stride_bytes: 0,
                    bytes: w.bytes.subslice(0, w.bytes.len())?,
                };
                self.launch_moe_exps(&dummy, x, &self.luts.zero_id, y, batch, true)
            }
            other => Err(bad(format!("unsupported batched matmul format {other:?}"))),
        }
    }

    fn launch_moe_exps(
        &self,
        exps: &DevExps,
        x: &DeviceSlice<f32>,
        ids: &DeviceSlice<u32>,
        out: &DeviceSlice<f32>,
        top_k: usize,
        is_down: bool,
    ) -> Result<(), Refusal> {
        let rows = u32_of(exps.rows)?;
        let cols = u32_of(exps.cols)?;
        let tk = u32_of(top_k)?;
        let (kidx, lut_a, lut_b) = match exps.kind {
            Qwen4QuantKind::Iq2Xs => (
                MOE_IQ2XS,
                self.luts.iq2xs_grid.arg(),
                self.luts.ksigns_iq2xs.arg(),
            ),
            Qwen4QuantKind::Iq2S => (MOE_IQ2S, self.luts.iq2s_grid.arg(), self.d_dummy_u8.arg()),
            Qwen4QuantKind::Iq3Xxs => (
                MOE_IQ3XXS,
                self.luts.iq3xxs_grid.arg(),
                self.luts.ksigns_iq2xs.arg(),
            ),
            Qwen4QuantKind::Iq3S => (MOE_IQ3S, self.luts.iq3s_grid.arg(), self.d_dummy_u8.arg()),
            Qwen4QuantKind::Iq4Xs => (
                MOE_IQ4XS,
                self.luts.kvalues_iq4nl.arg(),
                self.d_dummy_u8.arg(),
            ),
            Qwen4QuantKind::Tq1_0 => (MOE_TQ1, self.d_dummy_u8.arg(), self.d_dummy_u8.arg()),
            Qwen4QuantKind::Q4K => (MOE_Q4K, self.d_dummy_u8.arg(), self.d_dummy_u8.arg()),
            Qwen4QuantKind::Q6K => (MOE_Q6K, self.d_dummy_u8.arg(), self.d_dummy_u8.arg()),
            Qwen4QuantKind::Q8_0 => (MOE_Q8_0, self.d_dummy_u8.arg(), self.d_dummy_u8.arg()),
            Qwen4QuantKind::Bf16 => (MOE_BF16, self.d_dummy_u8.arg(), self.d_dummy_u8.arg()),
            Qwen4QuantKind::F32 => (MOE_F32, self.d_dummy_u8.arg(), self.d_dummy_u8.arg()),
            other => return Err(bad(format!("unsupported MoE expert format {other:?}"))),
        };
        self.moe_fn[kidx].launch_dims(
            Some(&self.stream),
            LaunchDims {
                grid: [rows, tk, 1],
                block: [32, 1, 1],
                shared_mem_bytes: 0,
            },
            &[
                exps.bytes.arg(),
                x.arg(),
                ids.arg(),
                out.arg(),
                lut_a,
                lut_b,
                Arg::U32(rows),
                Arg::U32(cols),
                Arg::U32(u32_of(exps.expert_stride_bytes as usize)?),
                Arg::U32(u32::from(is_down)),
            ],
        )
    }

    fn apply_lora_batch(
        &self,
        pair: Option<&DevLoraPair>,
        x: &DeviceSlice<f32>,
        y: &DeviceSlice<f32>,
        in_dim: usize,
        out_dim: usize,
        batch: usize,
    ) -> Result<(), Refusal> {
        let Some(p) = pair else {
            return Ok(());
        };
        let rank = u32_of(p.rank)?;
        let k = u32_of(in_dim)?;
        let m = u32_of(out_dim)?;
        let b_u32 = u32_of(batch)?;
        self.nb_ops_fn[NB_OP_LORA_A].launch_dims(
            Some(&self.stream),
            LaunchDims {
                grid: [rank, b_u32, 1],
                block: [256, 1, 1],
                shared_mem_bytes: 0,
            },
            &[
                x.arg(),
                p.a.0.arg(),
                self.d_lora_tmp.arg(),
                Arg::U32(b_u32),
                Arg::U32(k),
                Arg::U32(rank),
                Arg::F32(p.scale),
            ],
        )?;
        self.nb_ops_fn[NB_OP_LORA_B].launch_dims(
            Some(&self.stream),
            LaunchDims {
                grid: [m.div_ceil(256), b_u32, 1],
                block: [256, 1, 1],
                shared_mem_bytes: 0,
            },
            &[
                self.d_lora_tmp.arg(),
                p.b.0.arg(),
                y.arg(),
                Arg::U32(b_u32),
                Arg::U32(m),
                Arg::U32(rank),
            ],
        )
    }

    fn launch_embed_batch(&self, token_ids: &[u32]) -> Result<(), Refusal> {
        let batch = token_ids.len();
        if batch == 0 || batch > MAX_QWEN4_BATCH {
            return Err(bad(format!("invalid embed batch {batch}")));
        }
        self.stream.synchronize()?;
        self.d_tok_id.write_prefix_words(token_ids)?;
        let vocab = u32_of(self.cfg.vocab_size)?;
        let hidden = u32_of(self.cfg.hidden_size)?;
        let b_u32 = u32_of(batch)?;
        match self.tok_embd.kind {
            Qwen4QuantKind::F32 => self.ops_fn[OP_EMBED_F32].launch_dims(
                Some(&self.stream),
                LaunchDims {
                    grid: [hidden.div_ceil(256), b_u32, 1],
                    block: [256, 1, 1],
                    shared_mem_bytes: 0,
                },
                &[
                    self.tok_embd.bytes.arg(),
                    self.d_tok_id.arg(),
                    self.d_tok_emb.arg(),
                    Arg::U32(vocab),
                    Arg::U32(hidden),
                    Arg::U32(b_u32),
                ],
            ),
            Qwen4QuantKind::Iq4Nl => self.ops_fn[OP_EMBED_IQ4NL].launch_dims(
                Some(&self.stream),
                LaunchDims {
                    grid: [hidden / 32, b_u32, 1],
                    block: [32, 1, 1],
                    shared_mem_bytes: 0,
                },
                &[
                    self.tok_embd.bytes.arg(),
                    self.d_tok_id.arg(),
                    self.d_tok_emb.arg(),
                    self.luts.kvalues_iq4nl.arg(),
                    Arg::U32(vocab),
                    Arg::U32(hidden),
                    Arg::U32(b_u32),
                ],
            ),
            Qwen4QuantKind::Q2K => {
                let mut out_s = self.d_tok_emb.subslice(0, batch * self.cfg.hidden_size)?;
                self.tq1_k.embed_lookup_q2_k(
                    &self.stream,
                    &self.tok_embd.bytes,
                    &self.d_tok_id,
                    &mut out_s,
                    self.cfg.vocab_size,
                    self.cfg.hidden_size,
                    batch,
                )
            }
            Qwen4QuantKind::Q4K
            | Qwen4QuantKind::Q5K
            | Qwen4QuantKind::Q6K
            | Qwen4QuantKind::Q8_0
            | Qwen4QuantKind::F16
            | Qwen4QuantKind::Bf16 => {
                let kidx = match self.tok_embd.kind {
                    Qwen4QuantKind::Q4K => NB_EMBED_Q4K,
                    Qwen4QuantKind::Q5K => NB_EMBED_Q5K,
                    Qwen4QuantKind::Q6K => NB_EMBED_Q6K,
                    Qwen4QuantKind::Q8_0 => NB_EMBED_Q8_0,
                    Qwen4QuantKind::F16 => NB_EMBED_F16,
                    _ => NB_EMBED_BF16,
                };
                let (grid_x, block_x) = match self.tok_embd.kind {
                    Qwen4QuantKind::Q4K | Qwen4QuantKind::Q5K | Qwen4QuantKind::Q6K => {
                        (hidden / 256, 256)
                    }
                    Qwen4QuantKind::Q8_0 => (hidden / 32, 32),
                    _ => (hidden.div_ceil(256), 256),
                };
                self.nb_quant_fn[kidx].launch_dims(
                    Some(&self.stream),
                    LaunchDims {
                        grid: [grid_x, b_u32, 1],
                        block: [block_x, 1, 1],
                        shared_mem_bytes: 0,
                    },
                    &[
                        self.tok_embd.bytes.arg(),
                        self.d_tok_id.arg(),
                        self.d_tok_emb.arg(),
                        Arg::U32(hidden),
                        Arg::U32(b_u32),
                        Arg::U32(vocab),
                    ],
                )
            }
            other => Err(bad(format!("unsupported token_embd format {other:?}"))),
        }
    }

    fn run_hc_mix_batch(
        &self,
        hc_w: &DevHc,
        with_inject: bool,
        batch: usize,
        res_src: &DeviceSlice<f32>,
    ) -> Result<(), Refusal> {
        let hidden = self.cfg.hidden_size;
        let hc = self.cfg.hc_mult;
        let hc_dim = self.cfg.hc_dim();
        let lr = self.cfg.hc_low_rank;
        let hidden_u32 = u32_of(hidden)?;
        let hc_u32 = u32_of(hc)?;
        let lr_u32 = u32_of(lr)?;
        let inv_hc = 1.0_f32 / (hc as f32);

        for b in 0..batch {
            let res_b = res_src.subslice(b * hc_dim, hc_dim)?;
            let xn_b = self.d_xn.subslice(b * hc_dim, hc_dim)?;
            self.ops_fn[OP_HC_NORM].launch_dims(
                Some(&self.stream),
                LaunchDims::linear(hc_u32, 256),
                &[
                    res_b.arg(),
                    hc_w.norm.arg(),
                    xn_b.arg(),
                    Arg::U32(hidden_u32),
                    Arg::U32(hc_u32),
                    Arg::F32(self.cfg.rms_norm_eps),
                ],
            )?;
        }

        if let Some(ref di) = hc_w.down_inject {
            self.launch_matmul_batch(di, &self.d_xn, &self.d_hc_lo_inj, batch)?;
            let tot = lr_u32 + hc_u32;
            if batch == 1 {
                self.ops_fn[OP_HC_SPLIT_SILU].launch_dims(
                    Some(&self.stream),
                    LaunchDims::linear(tot.div_ceil(256), 256),
                    &[
                        self.d_hc_lo_inj.arg(),
                        self.d_hc_lo.arg(),
                        self.d_hc_inj.arg(),
                        Arg::U32(lr_u32),
                        Arg::U32(hc_u32),
                        Arg::F32(inv_hc),
                    ],
                )?;
            } else {
                let row_w = lr + hc;
                for b in 0..batch {
                    self.copy_f32(
                        &self.d_hc_lo_inj,
                        &self.d_hc_lo_inj_one,
                        b * row_w,
                        0,
                        row_w,
                    )?;
                    let lo_b = self.d_hc_lo.subslice(b * lr, lr)?;
                    self.ops_fn[OP_HC_SPLIT_SILU].launch_dims(
                        Some(&self.stream),
                        LaunchDims::linear(tot.div_ceil(256), 256),
                        &[
                            self.d_hc_lo_inj_one.arg(),
                            lo_b.arg(),
                            self.d_hc_inj_one.arg(),
                            Arg::U32(lr_u32),
                            Arg::U32(hc_u32),
                            Arg::F32(inv_hc),
                        ],
                    )?;
                    self.copy_f32(&self.d_hc_inj_one, &self.d_hc_inj, 0, b * hc, hc)?;
                }
            }
        } else if let Some(ref down) = hc_w.down {
            self.launch_matmul_batch(down, &self.d_xn, &self.d_hc_lo_inj, batch)?;
            for b in 0..batch {
                let src_b = self.d_hc_lo_inj.subslice(b * lr, lr)?;
                let lo_b = self.d_hc_lo.subslice(b * lr, lr)?;
                self.ops_fn[OP_HC_SPLIT_SILU].launch_dims(
                    Some(&self.stream),
                    LaunchDims::linear(lr_u32.div_ceil(256), 256),
                    &[
                        src_b.arg(),
                        lo_b.arg(),
                        self.d_hc_inj_one.arg(),
                        Arg::U32(lr_u32),
                        Arg::U32(0),
                        Arg::F32(inv_hc),
                    ],
                )?;
            }
            if with_inject && let Some(ref inj) = hc_w.inject {
                self.launch_matmul_batch(inj, &self.d_xn, &self.d_hc_inj, batch)?;
                if batch == 1 {
                    self.ops_fn[OP_HC_SPLIT_SILU].launch_dims(
                        Some(&self.stream),
                        LaunchDims::linear(hc_u32.div_ceil(256), 256),
                        &[
                            self.d_hc_inj.arg(),
                            self.d_hc_lo.arg(),
                            self.d_hc_inj.arg(),
                            Arg::U32(0),
                            Arg::U32(hc_u32),
                            Arg::F32(inv_hc),
                        ],
                    )?;
                } else {
                    for b in 0..batch {
                        self.copy_f32(&self.d_hc_inj, &self.d_hc_inj_one, b * hc, 0, hc)?;
                        self.ops_fn[OP_HC_SPLIT_SILU].launch_dims(
                            Some(&self.stream),
                            LaunchDims::linear(hc_u32.div_ceil(256), 256),
                            &[
                                self.d_hc_inj_one.arg(),
                                self.d_hc_lo.arg(),
                                self.d_hc_inj_one.arg(),
                                Arg::U32(0),
                                Arg::U32(hc_u32),
                                Arg::F32(inv_hc),
                            ],
                        )?;
                        self.copy_f32(&self.d_hc_inj_one, &self.d_hc_inj, 0, b * hc, hc)?;
                    }
                }
            }
        }

        self.launch_matmul_batch(&hc_w.up, &self.d_hc_lo, &self.d_hc_gate, batch)?;
        for b in 0..batch {
            let xn_b = self.d_xn.subslice(b * hc_dim, hc_dim)?;
            let gate_b = self.d_hc_gate.subslice(b * hc_dim, hc_dim)?;
            let cur_b = self.d_cur.subslice(b * hidden, hidden)?;
            self.ops_fn[OP_HC_PRE_GATED].launch_dims(
                Some(&self.stream),
                LaunchDims::linear(hidden_u32.div_ceil(256), 256),
                &[
                    xn_b.arg(),
                    gate_b.arg(),
                    cur_b.arg(),
                    Arg::U32(hidden_u32),
                    Arg::U32(hc_u32),
                    Arg::F32(inv_hc),
                ],
            )?;
        }
        Ok(())
    }

    fn run_hc_mix(&self, hc_w: &DevHc, with_inject: bool) -> Result<(), Refusal> {
        self.run_hc_mix_batch(hc_w, with_inject, 1, &self.d_res_hc)
    }

    fn run_hc_combine_batch(&self, batch: usize) -> Result<(), Refusal> {
        let hidden = self.cfg.hidden_size;
        let hc = self.cfg.hc_mult;
        let hc_dim = self.cfg.hc_dim();
        let hidden_u32 = u32_of(hidden)?;
        let hc_u32 = u32_of(hc)?;
        for b in 0..batch {
            let res_b = self.d_res_hc.subslice(b * hc_dim, hc_dim)?;
            let out_b = self.d_blk_out.subslice(b * hidden, hidden)?;
            let inj_arg = if batch == 1 {
                self.d_hc_inj.arg()
            } else {
                self.copy_f32(&self.d_hc_inj, &self.d_hc_inj_one, b * hc, 0, hc)?;
                self.d_hc_inj_one.arg()
            };
            self.ops_fn[OP_HC_POST_COMBINE].launch_dims(
                Some(&self.stream),
                LaunchDims {
                    grid: [hidden_u32.div_ceil(256), hc_u32, 1],
                    block: [256, 1, 1],
                    shared_mem_bytes: 0,
                },
                &[
                    res_b.arg(),
                    out_b.arg(),
                    inj_arg,
                    Arg::U32(hidden_u32),
                    Arg::U32(hc_u32),
                ],
            )?;
        }
        Ok(())
    }

    fn run_hc_combine(&self) -> Result<(), Refusal> {
        self.run_hc_combine_batch(1)
    }

    fn step_batch_inner(
        &mut self,
        token_ids: &[u32],
        lm_mode: LmHeadMode,
        need_logits: bool,
        save_ckpts: bool,
    ) -> Result<(Vec<u32>, Option<Vec<f32>>), Refusal> {
        let batch = token_ids.len();
        if batch == 0 || batch > MAX_QWEN4_BATCH {
            return Err(bad(format!("invalid batch size {batch}")));
        }
        if batch > 1 && !self.supports_batch_alignment() {
            return Err(bad("model dimensions not aligned for batched execution"));
        }
        if lm_mode == LmHeadMode::All && batch > MAX_QWEN4_VERIFY {
            return Err(bad(format!(
                "LmHeadMode::All batch {batch} > MAX_QWEN4_VERIFY {MAX_QWEN4_VERIFY}"
            )));
        }
        if save_ckpts && (self.mtp.is_none() || batch.saturating_sub(1) > MAX_QWEN4_DRAFT) {
            return Err(bad("invalid checkpoint request for speculative verify"));
        }
        let end_pos = self.pos.checked_add(batch).ok_or(Refusal::Size)?;
        if end_pos > self.ctx_limit {
            return Err(bad(format!(
                "context full: pos={} + batch={batch} > ctx_limit={}",
                self.pos, self.ctx_limit
            )));
        }
        for &tid in token_ids {
            if (tid as usize) >= self.cfg.vocab_size {
                return Err(bad(format!("token_id {tid} >= vocab")));
            }
        }

        let hidden = self.cfg.hidden_size;
        let hc = self.cfg.hc_mult;
        let hc_dim = self.cfg.hc_dim();
        let pos0 = self.pos;
        let n_ckpts = if save_ckpts {
            batch.saturating_sub(1)
        } else {
            0
        };

        // 1) Zero-VRAM host PLE pread gather across the batch.
        if let (Some(ple_cfg), Some(ple_reader)) = (&self.cfg.ple, &self.ple_reader) {
            let n_prev = ple_cfg.ngram_size - 1;
            let ple_w = ple_cfg.n_heads * ple_cfg.ple_dim;
            let mut host_emb = vec![0.0_f32; batch * ple_w];
            let mut rows = vec![0_u32; ple_cfg.n_heads];
            let mut prev = Vec::with_capacity(n_prev);
            for (b, &tid) in token_ids.iter().enumerate() {
                prev.clear();
                let cur_len = self.tokens_hist.len();
                for s in 1..=n_prev {
                    if cur_len >= s {
                        prev.push(self.tokens_hist[cur_len - s]);
                    }
                }
                ple_cfg.hash_rows(tid, &prev, &mut rows);
                ple_reader.gather_rows_into(&rows, &mut host_emb[b * ple_w..(b + 1) * ple_w])?;
                self.tokens_hist.push(tid);
            }
            self.stream.synchronize()?;
            self.d_ple_emb.write_prefix_words(&host_emb)?;
        } else {
            self.tokens_hist.extend_from_slice(token_ids);
        }

        // 2) Batched token embedding -> per-token 4-stream HC init.
        self.launch_embed_batch(token_ids)?;
        for b in 0..batch {
            let emb_b = self.d_tok_emb.subslice(b * hidden, hidden)?;
            let res_b = self.d_res_hc.subslice(b * hc_dim, hc_dim)?;
            self.ops_fn[OP_HC_INIT].launch_dims(
                Some(&self.stream),
                LaunchDims::linear(u32_of(hc_dim)?.div_ceil(256), 256),
                &[
                    emb_b.arg(),
                    res_b.arg(),
                    Arg::U32(u32_of(hidden)?),
                    Arg::U32(u32_of(hc)?),
                ],
            )?;
        }

        let conv_ch = self.cfg.ssm_conv_channels();
        let keep = self.cfg.ssm_conv_kernel - 1;
        let nk = self.cfg.ssm_num_k_heads;
        let nv = self.cfg.ssm_num_v_heads;
        let ssm_d = self.cfg.ssm_state_size;
        let ssm_inner = self.cfg.ssm_inner_size;
        let key_dim = nk * ssm_d;
        let q_l2_scale = 1.0_f32 / (ssm_d as f32).sqrt();
        let nh = self.cfg.attn_heads;
        let nkv = self.cfg.attn_kv_heads;
        let hd = self.cfg.attn_head_dim;
        let qsa_scale = 1.0_f32 / (hd as f32).sqrt();
        let idx_dim = self.cfg.indexer_head_size;
        let n_idx_h = self.cfg.indexer_n_head;
        let kpool = self.cfg.indexer_kpool;

        let mut gdn_slot = 0_usize;
        let mut qsa_slot = 0_usize;

        for il in 0..self.cfg.trunk_layers {
            let layer = &self.layers[il];

            if let (Some(ple_w), Some(ple_cfg)) = (&layer.ple, &self.cfg.ple) {
                self.launch_matmul_batch(&ple_w.key, &self.d_ple_emb, &self.d_ple_key, batch)?;
                self.launch_matmul_batch(&ple_w.value, &self.d_ple_emb, &self.d_ple_val, batch)?;
                for b in 0..batch {
                    let key_b = self.d_ple_key.subslice(b * hc_dim, hc_dim)?;
                    let val_b = self.d_ple_val.subslice(b * hidden, hidden)?;
                    let res_b = self.d_res_hc.subslice(b * hc_dim, hc_dim)?;
                    self.ops_fn[OP_HC_NORM].launch_dims(
                        Some(&self.stream),
                        LaunchDims::linear(u32_of(hc)?, 256),
                        &[
                            key_b.arg(),
                            ple_w.norm_key.arg(),
                            self.d_ple_knorm.arg(),
                            Arg::U32(u32_of(hidden)?),
                            Arg::U32(u32_of(hc)?),
                            Arg::F32(self.cfg.rms_norm_eps),
                        ],
                    )?;
                    self.ops_fn[OP_HC_NORM].launch_dims(
                        Some(&self.stream),
                        LaunchDims::linear(u32_of(hc)?, 256),
                        &[
                            res_b.arg(),
                            ple_w.norm_query.arg(),
                            self.d_ple_qnorm.arg(),
                            Arg::U32(u32_of(hidden)?),
                            Arg::U32(u32_of(hc)?),
                            Arg::F32(self.cfg.rms_norm_eps),
                        ],
                    )?;
                    self.ops_fn[OP_PLE_GATE_VAL].launch_dims(
                        Some(&self.stream),
                        LaunchDims::linear(u32_of(hc)?, 256),
                        &[
                            self.d_ple_knorm.arg(),
                            self.d_ple_qnorm.arg(),
                            val_b.arg(),
                            self.d_ple_gated.arg(),
                            Arg::U32(u32_of(hidden)?),
                            Arg::U32(u32_of(hc)?),
                        ],
                    )?;
                    self.ops_fn[OP_HC_NORM].launch_dims(
                        Some(&self.stream),
                        LaunchDims::linear(u32_of(hc)?, 256),
                        &[
                            self.d_ple_gated.arg(),
                            ple_w.norm_conv.arg(),
                            self.d_ple_cnorm.arg(),
                            Arg::U32(u32_of(hidden)?),
                            Arg::U32(u32_of(hc)?),
                            Arg::F32(self.cfg.rms_norm_eps),
                        ],
                    )?;
                    self.ops_fn[OP_PLE_CONV_ADD].launch_dims(
                        Some(&self.stream),
                        LaunchDims::linear(u32_of(hc_dim)?.div_ceil(256), 256),
                        &[
                            self.d_ple_cnorm.arg(),
                            self.d_ple_conv_hist.arg(),
                            ple_w.conv1d.arg(),
                            self.d_ple_gated.arg(),
                            res_b.arg(),
                            Arg::U32(u32_of(hc_dim)?),
                            Arg::U32(u32_of(ple_cfg.conv_kernel)?),
                            Arg::U32(u32_of(ple_cfg.ngram_size)?),
                        ],
                    )?;
                    if b < n_ckpts
                        && let Some(ref mtp) = self.mtp
                    {
                        self.copy_f32(
                            &self.d_ple_conv_hist,
                            &mtp.ckpt_ple_conv[b],
                            0,
                            0,
                            self.d_ple_conv_hist.len(),
                        )?;
                    }
                }
            }

            self.run_hc_mix_batch(&layer.hc_attn, true, batch, &self.d_res_hc)?;

            match &layer.mixer {
                DevMixer::Gdn(gdn) => {
                    let fused_qkvz = if let Some(ref wqkvz) = gdn.wqkv_z {
                        self.launch_matmul_batch(wqkvz, &self.d_cur, &self.d_gdn_qkvz, batch)?;
                        true
                    } else if let (Some(wqkv), Some(wz)) = (&gdn.wqkv, &gdn.wz) {
                        self.launch_matmul_batch(wqkv, &self.d_cur, &self.d_gdn_qkv_split, batch)?;
                        self.launch_matmul_batch(wz, &self.d_cur, &self.d_gdn_z_split, batch)?;
                        false
                    } else {
                        return Err(bad("GDN missing both fused and split qkv/gate weights"));
                    };

                    let fused_ba = if let Some(ref wba) = gdn.beta_alpha {
                        self.launch_matmul_batch(wba, &self.d_cur, &self.d_gdn_ba, batch)?;
                        true
                    } else if let (Some(wb), Some(wa)) = (&gdn.beta, &gdn.alpha) {
                        self.launch_matmul_batch(wb, &self.d_cur, &self.d_gdn_beta_raw, batch)?;
                        self.launch_matmul_batch(wa, &self.d_cur, &self.d_gdn_alpha_raw, batch)?;
                        false
                    } else {
                        return Err(bad("GDN missing both fused and split beta/alpha weights"));
                    };

                    let qkvz_stride = conv_ch + ssm_inner;
                    for b in 0..batch {
                        let (qkv_slice, z_slice) = if fused_qkvz {
                            (
                                self.d_gdn_qkvz.subslice(b * qkvz_stride, conv_ch)?,
                                self.d_gdn_qkvz
                                    .subslice(b * qkvz_stride + conv_ch, ssm_inner)?,
                            )
                        } else {
                            (
                                self.d_gdn_qkv_split.subslice(b * conv_ch, conv_ch)?,
                                self.d_gdn_z_split.subslice(b * ssm_inner, ssm_inner)?,
                            )
                        };

                        let (beta_raw_arg, alpha_raw_arg, alpha_off) = if fused_ba {
                            if batch == 1 {
                                (self.d_gdn_ba.arg(), self.d_gdn_ba.arg(), u32_of(nv)?)
                            } else {
                                self.copy_f32(
                                    &self.d_gdn_ba,
                                    &self.d_gdn_ba_one,
                                    b * 2 * nv,
                                    0,
                                    2 * nv,
                                )?;
                                (
                                    self.d_gdn_ba_one.arg(),
                                    self.d_gdn_ba_one.arg(),
                                    u32_of(nv)?,
                                )
                            }
                        } else if batch == 1 {
                            (self.d_gdn_beta_raw.arg(), self.d_gdn_alpha_raw.arg(), 0_u32)
                        } else {
                            self.copy_f32(
                                &self.d_gdn_beta_raw,
                                &self.d_gdn_beta_raw_one,
                                b * nv,
                                0,
                                nv,
                            )?;
                            self.copy_f32(
                                &self.d_gdn_alpha_raw,
                                &self.d_gdn_alpha_raw_one,
                                b * nv,
                                0,
                                nv,
                            )?;
                            (
                                self.d_gdn_beta_raw_one.arg(),
                                self.d_gdn_alpha_raw_one.arg(),
                                0_u32,
                            )
                        };

                        self.ops_fn[OP_GDN_AB].launch_dims(
                            Some(&self.stream),
                            LaunchDims::linear(u32_of(nv)?.div_ceil(32), 32),
                            &[
                                beta_raw_arg,
                                alpha_raw_arg,
                                Arg::U32(alpha_off),
                                gdn.dt_bias.arg(),
                                gdn.ssm_a.arg(),
                                self.d_gdn_beta.arg(),
                                self.d_gdn_decay.arg(),
                                Arg::U32(u32_of(nv)?),
                            ],
                        )?;

                        self.gdn_k.conv_silu(
                            &self.stream,
                            &qkv_slice,
                            &self.d_gdn_conv_hist[gdn_slot],
                            &gdn.conv1d,
                            &self.d_gdn_conv_out,
                            conv_ch,
                            keep,
                        )?;

                        let q_raw = self.d_gdn_conv_out.subslice(0, key_dim)?;
                        let k_raw = self.d_gdn_conv_out.subslice(key_dim, key_dim)?;
                        let v_raw = self.d_gdn_conv_out.subslice(2 * key_dim, ssm_inner)?;
                        let q_norm = self.d_gdn_q_norm.subslice(0, key_dim)?;
                        let k_norm = self.d_gdn_k_norm.subslice(0, key_dim)?;

                        self.gdn_k.qk_l2norm(
                            &self.stream,
                            &q_raw,
                            &q_norm,
                            nk,
                            ssm_d,
                            self.cfg.rms_norm_eps,
                            q_l2_scale,
                        )?;
                        self.gdn_k.qk_l2norm(
                            &self.stream,
                            &k_raw,
                            &k_norm,
                            nk,
                            ssm_d,
                            self.cfg.rms_norm_eps,
                            1.0,
                        )?;
                        self.ops_fn[OP_GDN_STEP].launch_dims(
                            Some(&self.stream),
                            LaunchDims {
                                grid: [u32_of(ssm_d)?.div_ceil(4), u32_of(nv)?, 1],
                                block: [128, 1, 1],
                                shared_mem_bytes: 0,
                            },
                            &[
                                self.d_gdn_state[gdn_slot].arg(),
                                q_norm.arg(),
                                k_norm.arg(),
                                v_raw.arg(),
                                self.d_gdn_decay.arg(),
                                self.d_gdn_beta.arg(),
                                self.d_gdn_y.arg(),
                                Arg::U32(u32_of(nk)?),
                                Arg::U32(u32_of(nv)?),
                                Arg::U32(u32_of(ssm_d)?),
                            ],
                        )?;

                        if b < n_ckpts
                            && let Some(ref mtp) = self.mtp
                        {
                            self.copy_f32(
                                &self.d_gdn_conv_hist[gdn_slot],
                                &mtp.ckpt_gdn_conv[b][gdn_slot],
                                0,
                                0,
                                self.d_gdn_conv_hist[gdn_slot].len(),
                            )?;
                            self.copy_f32(
                                &self.d_gdn_state[gdn_slot],
                                &mtp.ckpt_gdn_state[b][gdn_slot],
                                0,
                                0,
                                self.d_gdn_state[gdn_slot].len(),
                            )?;
                        }

                        let ynorm_b = self.d_gdn_ynorm.subslice(b * ssm_inner, ssm_inner)?;
                        self.ops_fn[OP_GDN_NORM_SIG].launch_dims(
                            Some(&self.stream),
                            LaunchDims::linear(u32_of(nv)?, 32),
                            &[
                                self.d_gdn_y.arg(),
                                z_slice.arg(),
                                gdn.norm.arg(),
                                ynorm_b.arg(),
                                Arg::U32(u32_of(nv)?),
                                Arg::U32(u32_of(ssm_d)?),
                                Arg::F32(self.cfg.rms_norm_eps),
                            ],
                        )?;
                    }
                    self.launch_matmul_batch(&gdn.out, &self.d_gdn_ynorm, &self.d_blk_out, batch)?;
                    gdn_slot += 1;
                }
                DevMixer::Qsa(qsa) => {
                    let lora = &self.qsa_lora[qsa_slot];
                    let has_idx = kpool > 0 && self.cfg.compress_ratios[il] > 0;
                    if has_idx {
                        let k_raw_batch =
                            self.d_idx_k_raw[qsa_slot].subslice(pos0 * idx_dim, batch * idx_dim)?;
                        self.launch_matmul_batch(
                            &qsa.idx_k_proj,
                            &self.d_cur,
                            &k_raw_batch,
                            batch,
                        )?;
                    }

                    self.launch_matmul_batch(&qsa.wq, &self.d_cur, &self.d_qsa_qg, batch)?;
                    self.apply_lora_batch(
                        lora.q.as_ref(),
                        &self.d_cur,
                        &self.d_qsa_qg,
                        hidden,
                        nh * 2 * hd,
                        batch,
                    )?;
                    self.launch_matmul_batch(&qsa.wk, &self.d_cur, &self.d_qsa_k_in, batch)?;
                    self.apply_lora_batch(
                        lora.k.as_ref(),
                        &self.d_cur,
                        &self.d_qsa_k_in,
                        hidden,
                        nkv * hd,
                        batch,
                    )?;
                    self.launch_matmul_batch(&qsa.wv, &self.d_cur, &self.d_qsa_v_in, batch)?;
                    self.apply_lora_batch(
                        lora.v.as_ref(),
                        &self.d_cur,
                        &self.d_qsa_v_in,
                        hidden,
                        nkv * hd,
                        batch,
                    )?;

                    for b in 0..batch {
                        let pos_b = pos0 + b;
                        let rope_b = self.rope_slice(pos_b)?;
                        let mut use_sel = 0_u32;
                        let mut n_attend = pos_b + 1;
                        if has_idx {
                            let total = pos_b + 1;
                            let n_blocks = total / kpool;
                            if total.is_multiple_of(kpool) {
                                let bidx = n_blocks - 1;
                                let rope_pool = self.rope_slice(bidx * kpool)?;
                                self.ops_fn[OP_QSA_IDX_POOL].launch_dims(
                                    Some(&self.stream),
                                    LaunchDims::linear(1, 32),
                                    &[
                                        self.d_idx_k_raw[qsa_slot].arg(),
                                        qsa.idx_k_norm.arg(),
                                        rope_pool.arg(),
                                        self.d_idx_k_pooled[qsa_slot].arg(),
                                        Arg::U32(u32_of(idx_dim)?),
                                        Arg::U32(u32_of(kpool)?),
                                        Arg::U32(u32_of(bidx)?),
                                        Arg::U32(u32_of(self.cfg.rope_dim)?),
                                        Arg::F32(self.cfg.rms_norm_eps),
                                    ],
                                )?;
                            }
                            let max_blocks = self.cfg.indexer_top_k / kpool;
                            if n_blocks > max_blocks {
                                let cur_b = self.d_cur.subslice(b * hidden, hidden)?;
                                let q_raw_s = self.d_idx_q_raw.subslice(0, n_idx_h * idx_dim)?;
                                self.launch_matvec(&qsa.idx_q_proj, &cur_b, &q_raw_s)?;
                                self.ops_fn[OP_QSA_IDX_Q_ROPE].launch_dims(
                                    Some(&self.stream),
                                    LaunchDims::linear(u32_of(n_idx_h)?, 32),
                                    &[
                                        self.d_idx_q_raw.arg(),
                                        qsa.idx_q_norm.arg(),
                                        rope_b.arg(),
                                        self.d_idx_q_norm.arg(),
                                        Arg::U32(u32_of(n_idx_h)?),
                                        Arg::U32(u32_of(idx_dim)?),
                                        Arg::U32(u32_of(self.cfg.rope_dim)?),
                                        Arg::F32(self.cfg.rms_norm_eps),
                                    ],
                                )?;
                                self.ops_fn[OP_QSA_IDX_SCORE].launch_dims(
                                    Some(&self.stream),
                                    LaunchDims::linear(u32_of(n_blocks)?, 32),
                                    &[
                                        self.d_idx_q_norm.arg(),
                                        self.d_idx_k_pooled[qsa_slot].arg(),
                                        self.d_idx_scores.arg(),
                                        Arg::U32(u32_of(n_idx_h)?),
                                        Arg::U32(u32_of(idx_dim)?),
                                        Arg::U32(u32_of(n_blocks)?),
                                        Arg::F32(1.0_f32 / (idx_dim as f32).sqrt()),
                                    ],
                                )?;
                                let h_scores = self.d_idx_scores.read_words_range_on(
                                    &self.stream,
                                    0,
                                    n_blocks,
                                )?;
                                let mut ranked: Vec<(usize, f32)> =
                                    h_scores.into_iter().enumerate().collect();
                                ranked.sort_by(|a, b| {
                                    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                                });
                                let mut keep_pos =
                                    Vec::with_capacity(self.cfg.indexer_top_k + kpool);
                                for &(bk, _) in ranked.iter().take(max_blocks) {
                                    for m in 0..kpool {
                                        keep_pos.push((bk * kpool + m) as u32);
                                    }
                                }
                                for tail_p in (n_blocks * kpool)..total {
                                    keep_pos.push(tail_p as u32);
                                }
                                keep_pos.sort_unstable();
                                n_attend = keep_pos.len();
                                use_sel = 1;
                                self.d_idx_sel.write_prefix_words(&keep_pos)?;
                            }
                        }

                        let qg_b = self.d_qsa_qg.subslice(b * nh * 2 * hd, nh * 2 * hd)?;
                        let kin_b = self.d_qsa_k_in.subslice(b * nkv * hd, nkv * hd)?;
                        let vin_b = self.d_qsa_v_in.subslice(b * nkv * hd, nkv * hd)?;
                        let attn_b = self.d_qsa_attn.subslice(b * nh * hd, nh * hd)?;

                        self.ops_fn[OP_QSA_QGK_ROPE_KV].launch_dims(
                            Some(&self.stream),
                            LaunchDims::linear(u32_of(nh + nkv)?, 32),
                            &[
                                qg_b.arg(),
                                kin_b.arg(),
                                vin_b.arg(),
                                qsa.q_norm.arg(),
                                qsa.k_norm.arg(),
                                rope_b.arg(),
                                self.d_qsa_q.arg(),
                                self.d_qsa_gate.arg(),
                                self.d_qsa_k_cache[qsa_slot].arg(),
                                self.d_qsa_v_cache[qsa_slot].arg(),
                                Arg::U32(u32_of(nh)?),
                                Arg::U32(u32_of(nkv)?),
                                Arg::U32(u32_of(hd)?),
                                Arg::U32(u32_of(self.cfg.rope_dim)?),
                                Arg::U32(u32_of(pos_b)?),
                                Arg::F32(self.cfg.rms_norm_eps),
                            ],
                        )?;

                        self.ops_fn[OP_QSA_ATTN_GATED].launch_dims(
                            Some(&self.stream),
                            LaunchDims::linear(u32_of(nh)?, 128),
                            &[
                                self.d_qsa_q.arg(),
                                self.d_qsa_gate.arg(),
                                self.d_qsa_k_cache[qsa_slot].arg(),
                                self.d_qsa_v_cache[qsa_slot].arg(),
                                self.d_idx_sel.arg(),
                                Arg::U32(u32_of(n_attend)?),
                                attn_b.arg(),
                                Arg::U32(u32_of(nh)?),
                                Arg::U32(u32_of(nkv)?),
                                Arg::U32(u32_of(hd)?),
                                Arg::F32(qsa_scale),
                                Arg::U32(use_sel),
                            ],
                        )?;
                    }

                    self.launch_matmul_batch(&qsa.wo, &self.d_qsa_attn, &self.d_blk_out, batch)?;
                    self.apply_lora_batch(
                        lora.o.as_ref(),
                        &self.d_qsa_attn,
                        &self.d_blk_out,
                        nh * hd,
                        hidden,
                        batch,
                    )?;
                    qsa_slot += 1;
                }
            }

            self.run_hc_combine_batch(batch)?;
            self.run_hc_mix_batch(&layer.hc_ffn, true, batch, &self.d_res_hc)?;

            let moe = &layer.moe;
            let k_used = self.cfg.expert_used_count;
            let exp_ffn = self.cfg.expert_ffn_dim;
            let router_out = self
                .d_moe_logits
                .subslice(0, batch * self.cfg.expert_count)?;
            self.launch_matmul_batch(&moe.router, &self.d_cur, &router_out, batch)?;
            let ids_s = self.d_moe_ids.subslice(0, batch * k_used)?;
            let w_s = self.d_moe_weights.subslice(0, batch * k_used)?;
            self.gdn_k.moe_router_topk_softmax(
                &self.stream,
                &router_out,
                &ids_s,
                &w_s,
                batch,
                self.cfg.expert_count,
                k_used,
            )?;

            let has_in_rot =
                if let (Some(hcfg), Some(signs)) = (&self.cfg.hadamard, &moe.hadamard_in_signs) {
                    let blk = hcfg.block_size.min(hidden);
                    if blk == 512 {
                        let flags = hadamard_mode_flags(hcfg.sign_mode, false);
                        self.ops_fn[OP_FWHT_512].launch_dims(
                            Some(&self.stream),
                            LaunchDims {
                                grid: [u32_of(hidden / 512)?, u32_of(batch)?, 1],
                                block: [256, 1, 1],
                                shared_mem_bytes: 0,
                            },
                            &[
                                self.d_cur.arg(),
                                signs.arg(),
                                self.d_moe_in_rot.arg(),
                                Arg::U32(u32_of(hidden)?),
                                Arg::U32(u32_of(batch)?),
                                Arg::U32(flags),
                            ],
                        )?;
                    } else {
                        let mut rot_s = self.d_moe_in_rot.subslice(0, batch * hidden)?;
                        self.tq1_k.fwht_1024_mode(
                            &self.stream,
                            &self.d_cur,
                            signs,
                            &mut rot_s,
                            hidden,
                            batch,
                            hcfg.sign_mode,
                            false,
                        )?;
                    }
                    true
                } else {
                    false
                };

            let mut has_shexp = 0_u32;
            if let (Some(gi), Some(sg), Some(su), Some(sd)) = (
                &moe.shexp_gate_inp,
                &moe.shexp_gate,
                &moe.shexp_up,
                &moe.shexp_down,
            ) {
                has_shexp = 1;
                if batch == 1 {
                    self.ops_fn[OP_F32_GEMV].launch_dims(
                        Some(&self.stream),
                        LaunchDims::linear(1, 32),
                        &[
                            gi.arg(),
                            self.d_cur.arg(),
                            self.d_shexp_gate_s.arg(),
                            Arg::U32(1),
                            Arg::U32(u32_of(hidden)?),
                        ],
                    )?;
                } else {
                    self.ops_fn[OP_F32_GEMM].launch_dims(
                        Some(&self.stream),
                        LaunchDims {
                            grid: [1, u32_of(batch)?, 1],
                            block: [32, 1, 1],
                            shared_mem_bytes: 0,
                        },
                        &[
                            gi.arg(),
                            self.d_cur.arg(),
                            self.d_shexp_gate_s.arg(),
                            Arg::U32(1),
                            Arg::U32(u32_of(hidden)?),
                            Arg::U32(u32_of(batch)?),
                        ],
                    )?;
                }
                self.launch_matmul_batch(sg, &self.d_cur, &self.d_shexp_g, batch)?;
                self.launch_matmul_batch(su, &self.d_cur, &self.d_shexp_u, batch)?;
                let sh_n = u32_of(batch * self.cfg.shared_expert_ffn_dim)?;
                self.ops_fn[OP_MOE_SWIGLU].launch_dims(
                    Some(&self.stream),
                    LaunchDims::linear(sh_n.div_ceil(256), 256),
                    &[
                        self.d_shexp_g.arg(),
                        self.d_shexp_u.arg(),
                        self.d_shexp_m.arg(),
                        Arg::U32(sh_n),
                    ],
                )?;
                self.launch_matmul_batch(sd, &self.d_shexp_m, &self.d_shexp_out, batch)?;
            }

            let w_scale = if self.cfg.expert_weights_scale > 0.0 {
                self.cfg.expert_weights_scale
            } else {
                1.0
            };
            let mid_elems = u32_of(k_used * exp_ffn)?;

            for b in 0..batch {
                let x_b = if has_in_rot {
                    self.d_moe_in_rot.subslice(b * hidden, hidden)?
                } else {
                    self.d_cur.subslice(b * hidden, hidden)?
                };
                let (ids_b, w_b, sh_gate_arg) = if batch == 1 {
                    (
                        &self.d_moe_ids,
                        &self.d_moe_weights,
                        self.d_shexp_gate_s.arg(),
                    )
                } else {
                    self.copy_u32(&self.d_moe_ids, &self.d_moe_ids_one, b * k_used, 0, k_used)?;
                    self.copy_f32(
                        &self.d_moe_weights,
                        &self.d_moe_weights_one,
                        b * k_used,
                        0,
                        k_used,
                    )?;
                    if has_shexp != 0 {
                        self.copy_f32(&self.d_shexp_gate_s, &self.d_shexp_gate_s_one, b, 0, 1)?;
                    }
                    (
                        &self.d_moe_ids_one,
                        &self.d_moe_weights_one,
                        self.d_shexp_gate_s_one.arg(),
                    )
                };

                self.launch_moe_exps(&moe.gate_exps, &x_b, ids_b, &self.d_moe_gate, k_used, false)?;
                self.launch_moe_exps(&moe.up_exps, &x_b, ids_b, &self.d_moe_up, k_used, false)?;
                self.ops_fn[OP_MOE_SWIGLU].launch_dims(
                    Some(&self.stream),
                    LaunchDims::linear(mid_elems.div_ceil(256), 256),
                    &[
                        self.d_moe_gate.arg(),
                        self.d_moe_up.arg(),
                        self.d_moe_mid.arg(),
                        Arg::U32(mid_elems),
                    ],
                )?;

                let down_x_in = if let (Some(hcfg), Some(signs)) =
                    (&self.cfg.hadamard, &moe.hadamard_down_signs)
                {
                    let blk = hcfg.block_size.min(exp_ffn);
                    if blk == 512 {
                        let flags = hadamard_mode_flags(hcfg.sign_mode, false);
                        self.ops_fn[OP_FWHT_512].launch_dims(
                            Some(&self.stream),
                            LaunchDims {
                                grid: [u32_of(exp_ffn / 512)?, u32_of(k_used)?, 1],
                                block: [256, 1, 1],
                                shared_mem_bytes: 0,
                            },
                            &[
                                self.d_moe_mid.arg(),
                                signs.arg(),
                                self.d_moe_mid_rot.arg(),
                                Arg::U32(u32_of(exp_ffn)?),
                                Arg::U32(u32_of(k_used)?),
                                Arg::U32(flags),
                            ],
                        )?;
                    } else {
                        let mut rot_s = self.d_moe_mid_rot.subslice(0, k_used * exp_ffn)?;
                        self.tq1_k.fwht_1024_mode(
                            &self.stream,
                            &self.d_moe_mid,
                            signs,
                            &mut rot_s,
                            exp_ffn,
                            k_used,
                            hcfg.sign_mode,
                            false,
                        )?;
                    }
                    &self.d_moe_mid_rot
                } else {
                    &self.d_moe_mid
                };

                self.launch_moe_exps(
                    &moe.down_exps,
                    down_x_in,
                    ids_b,
                    &self.d_moe_down_slots,
                    k_used,
                    true,
                )?;

                let sh_out_b = self.d_shexp_out.subslice(b * hidden, hidden)?;
                let blk_out_b = self.d_blk_out.subslice(b * hidden, hidden)?;
                self.ops_fn[OP_MOE_COMBINE].launch_dims(
                    Some(&self.stream),
                    LaunchDims::linear(u32_of(hidden)?.div_ceil(256), 256),
                    &[
                        self.d_moe_down_slots.arg(),
                        w_b.arg(),
                        sh_out_b.arg(),
                        sh_gate_arg,
                        blk_out_b.arg(),
                        Arg::U32(u32_of(hidden)?),
                        Arg::U32(u32_of(k_used)?),
                        Arg::U32(has_shexp),
                        Arg::F32(w_scale),
                    ],
                )?;
            }

            self.run_hc_combine_batch(batch)?;
        }

        self.pos = end_pos;

        if let Some(ref mtp) = self.mtp {
            // Preserve every token's pre-hc_head 4-stream residual for blk.40 MTP.
            self.copy_f32(&self.d_res_hc, &mtp.d_h_nextn_batch, 0, 0, batch * hc_dim)?;
            self.copy_f32(
                &self.d_res_hc,
                &mtp.d_h_nextn,
                (batch - 1) * hc_dim,
                0,
                hc_dim,
            )?;
        }

        match lm_mode {
            LmHeadMode::None => Ok((Vec::new(), None)),
            LmHeadMode::LastOnly => {
                let last_res = self.d_res_hc.subslice((batch - 1) * hc_dim, hc_dim)?;
                self.run_hc_mix_batch(&self.hc_head, false, 1, &last_res)?;
                self.launch_matvec(&self.output, &self.d_cur, &self.d_logits)?;
                let vocab_u32 = u32_of(self.cfg.vocab_size)?;
                let am_blocks = u32_of(self.cfg.vocab_size.div_ceil(VOCAB_CHUNK))?;
                self.nb_ops_fn[NB_OP_ARGMAX1].launch_dims(
                    Some(&self.stream),
                    LaunchDims {
                        grid: [am_blocks, 1, 1],
                        block: [256, 1, 1],
                        shared_mem_bytes: 0,
                    },
                    &[
                        self.d_logits.arg(),
                        self.d_am_vals.arg(),
                        self.d_am_ids.arg(),
                        Arg::U32(vocab_u32),
                        Arg::U32(1),
                    ],
                )?;
                self.nb_ops_fn[NB_OP_ARGMAX2].launch_dims(
                    Some(&self.stream),
                    LaunchDims {
                        grid: [1, 1, 1],
                        block: [256, 1, 1],
                        shared_mem_bytes: 0,
                    },
                    &[
                        self.d_am_vals.arg(),
                        self.d_am_ids.arg(),
                        self.d_am_out_id.arg(),
                        Arg::U32(am_blocks),
                        Arg::U32(1),
                    ],
                )?;
                let best = self.d_am_out_id.read_words_range_on(&self.stream, 0, 1)?;
                let logits_host = if need_logits {
                    Some(
                        self.d_logits
                            .read_words_range_on(&self.stream, 0, self.cfg.vocab_size)?,
                    )
                } else {
                    None
                };
                Ok((best, logits_host))
            }
            LmHeadMode::All => {
                self.run_hc_mix_batch(&self.hc_head, false, batch, &self.d_res_hc)?;
                self.launch_matmul_batch(&self.output, &self.d_cur, &self.d_logits, batch)?;
                let vocab_u32 = u32_of(self.cfg.vocab_size)?;
                let am_blocks = u32_of(self.cfg.vocab_size.div_ceil(VOCAB_CHUNK))?;
                let b_u32 = u32_of(batch)?;
                self.nb_ops_fn[NB_OP_ARGMAX1].launch_dims(
                    Some(&self.stream),
                    LaunchDims {
                        grid: [am_blocks, b_u32, 1],
                        block: [256, 1, 1],
                        shared_mem_bytes: 0,
                    },
                    &[
                        self.d_logits.arg(),
                        self.d_am_vals.arg(),
                        self.d_am_ids.arg(),
                        Arg::U32(vocab_u32),
                        Arg::U32(b_u32),
                    ],
                )?;
                self.nb_ops_fn[NB_OP_ARGMAX2].launch_dims(
                    Some(&self.stream),
                    LaunchDims {
                        grid: [b_u32, 1, 1],
                        block: [256, 1, 1],
                        shared_mem_bytes: 0,
                    },
                    &[
                        self.d_am_vals.arg(),
                        self.d_am_ids.arg(),
                        self.d_am_out_id.arg(),
                        Arg::U32(am_blocks),
                        Arg::U32(b_u32),
                    ],
                )?;
                let best = self
                    .d_am_out_id
                    .read_words_range_on(&self.stream, 0, batch)?;
                let logits_host = if need_logits {
                    Some(self.d_logits.read_words_range_on(
                        &self.stream,
                        (batch - 1) * self.cfg.vocab_size,
                        self.cfg.vocab_size,
                    )?)
                } else {
                    None
                };
                Ok((best, logits_host))
            }
        }
    }

    /// Execute one forward token step, returning `(argmax_token_id, optional_logits)`.
    pub fn step_token(
        &mut self,
        token_id: u32,
        need_logits: bool,
    ) -> Result<(u32, Option<Vec<f32>>), Refusal> {
        let (best, lg) = self.step_batch_inner(&[token_id], LmHeadMode::All, need_logits, false)?;
        Ok((best[0], lg))
    }

    /// Prefill `tokens` in `B <= 8` batched chunks, skipping the `417 MiB` LM head on
    /// non-final tokens and optionally priming embedded `blk.40` MTP KV caches on-stream.
    pub fn prefill_tokens(
        &mut self,
        tokens: &[u32],
        need_logits: bool,
        prime_mtp: bool,
    ) -> Result<(u32, Option<Vec<f32>>), Refusal> {
        if tokens.is_empty() {
            return Err(bad("prefill_tokens called with empty token slice"));
        }
        let end_pos = self.pos.checked_add(tokens.len()).ok_or(Refusal::Size)?;
        if end_pos > self.ctx_limit {
            return Err(bad(format!(
                "prefill_tokens exceeds ctx_limit ({end_pos} > {})",
                self.ctx_limit
            )));
        }
        for &tid in tokens {
            if (tid as usize) >= self.cfg.vocab_size {
                return Err(bad(format!("token_id {tid} >= vocab")));
            }
        }

        let do_prime = prime_mtp && self.mtp.as_ref().is_some_and(|m| !m.mtp_dirty);
        let chunk_cap = if self.supports_batch_alignment() {
            MAX_QWEN4_BATCH
        } else {
            1
        };
        let mut last_pred = 0_u32;
        let mut last_logits = None;
        let mut offset = 0_usize;

        while offset < tokens.len() {
            let take = (tokens.len() - offset).min(chunk_cap);
            let chunk = &tokens[offset..offset + take];
            let is_last_chunk = offset + take == tokens.len();
            let pos0 = self.pos;

            if do_prime
                && pos0 > 0
                && self
                    .mtp
                    .as_ref()
                    .is_some_and(|m| !m.mtp_dirty && m.mtp_pos == pos0 - 1)
            {
                let _ = self.mtp_step_inner(chunk[0], pos0 - 1, false, None, false)?;
                if let Some(ref mut mtp) = self.mtp {
                    mtp.mtp_pos = pos0;
                }
            }

            let lm_mode = if is_last_chunk {
                LmHeadMode::LastOnly
            } else {
                LmHeadMode::None
            };
            let (preds, lg) =
                self.step_batch_inner(chunk, lm_mode, is_last_chunk && need_logits, false)?;
            if is_last_chunk {
                last_pred = preds[0];
                last_logits = lg;
            }

            if do_prime {
                for b in 0..(take.saturating_sub(1)) {
                    let target_mtp_pos = pos0 + b;
                    if self
                        .mtp
                        .as_ref()
                        .is_some_and(|m| !m.mtp_dirty && m.mtp_pos == target_mtp_pos)
                    {
                        let _ = self.mtp_step_inner(
                            chunk[b + 1],
                            target_mtp_pos,
                            false,
                            Some(b),
                            false,
                        )?;
                        if let Some(ref mut mtp) = self.mtp {
                            mtp.mtp_pos = target_mtp_pos + 1;
                        }
                    }
                }
            }

            offset += take;
        }
        Ok((last_pred, last_logits))
    }

    fn mtp_step_inner(
        &mut self,
        token_id: u32,
        mtp_pos: usize,
        compute_logits: bool,
        h_batch_slot: Option<usize>,
        update_h_nextn: bool,
    ) -> Result<u32, Refusal> {
        if self.mtp.is_none() {
            return Err(bad("blk.40 MTP weights not loaded"));
        }
        if mtp_pos >= self.ctx_limit {
            return Err(bad(format!(
                "MTP pos {mtp_pos} >= ctx_limit {}",
                self.ctx_limit
            )));
        }
        if (token_id as usize) >= self.cfg.vocab_size {
            return Err(bad(format!("MTP token_id {token_id} >= vocab")));
        }

        let hidden = self.cfg.hidden_size;
        let hc = self.cfg.hc_mult;
        let hc_dim = self.cfg.hc_dim();
        let nh = self.cfg.attn_heads;
        let nkv = self.cfg.attn_kv_heads;
        let hd = self.cfg.attn_head_dim;
        let qsa_scale = 1.0_f32 / (hd as f32).sqrt();
        let idx_dim = self.cfg.indexer_head_size;
        let n_idx_h = self.cfg.indexer_n_head;
        let kpool = self.cfg.indexer_kpool;

        let rope_cur = self.rope_slice(mtp_pos)?;
        self.launch_embed_batch(&[token_id])?;

        let mtp = self.mtp.as_ref().ok_or_else(|| bad("missing mtp"))?;
        let h_src = if let Some(slot) = h_batch_slot {
            mtp.d_h_nextn_batch.subslice(slot * hc_dim, hc_dim)?
        } else {
            mtp.d_h_nextn.subslice(0, hc_dim)?
        };

        // 1) e_norm = RMSNorm(tok_emb, enorm); h_norm = grouped_RMSNorm(h_nextn, hnorm)
        self.ops_fn[OP_HC_NORM].launch_dims(
            Some(&self.stream),
            LaunchDims::linear(1, 256),
            &[
                self.d_tok_emb.arg(),
                mtp.enorm.arg(),
                mtp.d_enorm.arg(),
                Arg::U32(u32_of(hidden)?),
                Arg::U32(1),
                Arg::F32(self.cfg.rms_norm_eps),
            ],
        )?;
        self.ops_fn[OP_HC_NORM].launch_dims(
            Some(&self.stream),
            LaunchDims::linear(u32_of(hc)?, 256),
            &[
                h_src.arg(),
                mtp.hnorm.arg(),
                mtp.d_hnorm.arg(),
                Arg::U32(u32_of(hidden)?),
                Arg::U32(u32_of(hc)?),
                Arg::F32(self.cfg.rms_norm_eps),
            ],
        )?;
        self.ops_fn[OP_MTP_EH_CONCAT].launch_dims(
            Some(&self.stream),
            LaunchDims {
                grid: [u32_of(2 * hidden)?.div_ceil(256), u32_of(hc)?, 1],
                block: [256, 1, 1],
                shared_mem_bytes: 0,
            },
            &[
                mtp.d_enorm.arg(),
                mtp.d_hnorm.arg(),
                mtp.d_eh.arg(),
                Arg::U32(u32_of(hidden)?),
                Arg::U32(u32_of(hc)?),
            ],
        )?;
        // Batched eh_proj across all `hc` (4) streams in one GEMM launch.
        if hc <= MAX_QWEN4_BATCH && self.supports_batch_alignment() {
            self.launch_matmul_batch(&mtp.eh_proj, &mtp.d_eh, &self.d_res_hc, hc)?;
        } else {
            for c in 0..hc {
                let eh_c = mtp.d_eh.subslice(c * 2 * hidden, 2 * hidden)?;
                let res_c = self.d_res_hc.subslice(c * hidden, hidden)?;
                self.launch_matvec(&mtp.eh_proj, &eh_c, &res_c)?;
            }
        }

        // 2) Pre-QSA HC mix + QSA sparse/dense self-attention
        self.run_hc_mix(&mtp.hc_attn, true)?;

        let mut use_sel = 0_u32;
        let mut n_attend = mtp_pos + 1;
        if kpool > 0
            && self
                .cfg
                .compress_ratios
                .get(mtp.layer_idx)
                .copied()
                .unwrap_or(0)
                > 0
        {
            let k_raw_slot = mtp.idx_k_raw.subslice(mtp_pos * idx_dim, idx_dim)?;
            self.launch_matvec(&mtp.qsa.idx_k_proj, &self.d_cur, &k_raw_slot)?;
            let total = mtp_pos + 1;
            let n_blocks = total / kpool;
            if total.is_multiple_of(kpool) {
                let bidx = n_blocks - 1;
                let rope_pool = self.rope_slice(bidx * kpool)?;
                self.ops_fn[OP_QSA_IDX_POOL].launch_dims(
                    Some(&self.stream),
                    LaunchDims::linear(1, 32),
                    &[
                        mtp.idx_k_raw.arg(),
                        mtp.qsa.idx_k_norm.arg(),
                        rope_pool.arg(),
                        mtp.idx_k_pooled.arg(),
                        Arg::U32(u32_of(idx_dim)?),
                        Arg::U32(u32_of(kpool)?),
                        Arg::U32(u32_of(bidx)?),
                        Arg::U32(u32_of(self.cfg.rope_dim)?),
                        Arg::F32(self.cfg.rms_norm_eps),
                    ],
                )?;
            }
            let max_blocks = self.cfg.indexer_top_k / kpool;
            if (compute_logits || update_h_nextn) && n_blocks > max_blocks {
                let q_raw_s = self.d_idx_q_raw.subslice(0, n_idx_h * idx_dim)?;
                self.launch_matvec(&mtp.qsa.idx_q_proj, &self.d_cur, &q_raw_s)?;
                self.ops_fn[OP_QSA_IDX_Q_ROPE].launch_dims(
                    Some(&self.stream),
                    LaunchDims::linear(u32_of(n_idx_h)?, 32),
                    &[
                        self.d_idx_q_raw.arg(),
                        mtp.qsa.idx_q_norm.arg(),
                        rope_cur.arg(),
                        self.d_idx_q_norm.arg(),
                        Arg::U32(u32_of(n_idx_h)?),
                        Arg::U32(u32_of(idx_dim)?),
                        Arg::U32(u32_of(self.cfg.rope_dim)?),
                        Arg::F32(self.cfg.rms_norm_eps),
                    ],
                )?;
                self.ops_fn[OP_QSA_IDX_SCORE].launch_dims(
                    Some(&self.stream),
                    LaunchDims::linear(u32_of(n_blocks)?, 32),
                    &[
                        self.d_idx_q_norm.arg(),
                        mtp.idx_k_pooled.arg(),
                        self.d_idx_scores.arg(),
                        Arg::U32(u32_of(n_idx_h)?),
                        Arg::U32(u32_of(idx_dim)?),
                        Arg::U32(u32_of(n_blocks)?),
                        Arg::F32(1.0_f32 / (idx_dim as f32).sqrt()),
                    ],
                )?;
                let h_scores = self
                    .d_idx_scores
                    .read_words_range_on(&self.stream, 0, n_blocks)?;
                let mut ranked: Vec<(usize, f32)> = h_scores.into_iter().enumerate().collect();
                ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let mut keep_pos = Vec::with_capacity(self.cfg.indexer_top_k + kpool);
                for &(bk, _) in ranked.iter().take(max_blocks) {
                    for m in 0..kpool {
                        keep_pos.push((bk * kpool + m) as u32);
                    }
                }
                for tail_p in (n_blocks * kpool)..total {
                    keep_pos.push(tail_p as u32);
                }
                keep_pos.sort_unstable();
                n_attend = keep_pos.len();
                use_sel = 1;
                self.d_idx_sel.write_prefix_words(&keep_pos)?;
            }
        }

        self.launch_matvec(&mtp.qsa.wq, &self.d_cur, &self.d_qsa_qg)?;
        self.launch_matvec(&mtp.qsa.wk, &self.d_cur, &self.d_qsa_k_in)?;
        self.launch_matvec(&mtp.qsa.wv, &self.d_cur, &self.d_qsa_v_in)?;
        self.ops_fn[OP_QSA_QGK_ROPE_KV].launch_dims(
            Some(&self.stream),
            LaunchDims::linear(u32_of(nh + nkv)?, 32),
            &[
                self.d_qsa_qg.arg(),
                self.d_qsa_k_in.arg(),
                self.d_qsa_v_in.arg(),
                mtp.qsa.q_norm.arg(),
                mtp.qsa.k_norm.arg(),
                rope_cur.arg(),
                self.d_qsa_q.arg(),
                self.d_qsa_gate.arg(),
                mtp.k_cache.arg(),
                mtp.v_cache.arg(),
                Arg::U32(u32_of(nh)?),
                Arg::U32(u32_of(nkv)?),
                Arg::U32(u32_of(hd)?),
                Arg::U32(u32_of(self.cfg.rope_dim)?),
                Arg::U32(u32_of(mtp_pos)?),
                Arg::F32(self.cfg.rms_norm_eps),
            ],
        )?;
        if !compute_logits && !update_h_nextn {
            // Prefill / refresh KV priming only: QSA K/V and indexer K are already
            // committed at `mtp_pos`; skip QSA attention, MoE, and the 417 MiB LM head!
            return Ok(0);
        }

        self.ops_fn[OP_QSA_ATTN_GATED].launch_dims(
            Some(&self.stream),
            LaunchDims::linear(u32_of(nh)?, 128),
            &[
                self.d_qsa_q.arg(),
                self.d_qsa_gate.arg(),
                mtp.k_cache.arg(),
                mtp.v_cache.arg(),
                self.d_idx_sel.arg(),
                Arg::U32(u32_of(n_attend)?),
                self.d_qsa_attn.arg(),
                Arg::U32(u32_of(nh)?),
                Arg::U32(u32_of(nkv)?),
                Arg::U32(u32_of(hd)?),
                Arg::F32(qsa_scale),
                Arg::U32(use_sel),
            ],
        )?;
        self.launch_matvec(&mtp.qsa.wo, &self.d_qsa_attn, &self.d_blk_out)?;
        self.run_hc_combine()?;

        // 3) Pre-MoE HC mix + Sparse MoE + Shared Expert + HC combine
        self.run_hc_mix(&mtp.hc_ffn, true)?;
        let k_used = self.cfg.expert_used_count;
        let exp_ffn = self.cfg.expert_ffn_dim;
        let router_out = self.d_moe_logits.subslice(0, self.cfg.expert_count)?;
        self.launch_matvec(&mtp.moe.router, &self.d_cur, &router_out)?;
        let ids_s = self.d_moe_ids.subslice(0, k_used)?;
        let w_s = self.d_moe_weights.subslice(0, k_used)?;
        self.gdn_k.moe_router_topk_softmax(
            &self.stream,
            &router_out,
            &ids_s,
            &w_s,
            1,
            self.cfg.expert_count,
            k_used,
        )?;
        let mtp_moe_x_in =
            if let (Some(hcfg), Some(signs)) = (&self.cfg.hadamard, &mtp.moe.hadamard_in_signs) {
                let blk = hcfg.block_size.min(hidden);
                if blk == 512 {
                    let flags = hadamard_mode_flags(hcfg.sign_mode, false);
                    self.ops_fn[OP_FWHT_512].launch_dims(
                        Some(&self.stream),
                        LaunchDims {
                            grid: [u32_of(hidden / 512)?, 1, 1],
                            block: [256, 1, 1],
                            shared_mem_bytes: 0,
                        },
                        &[
                            self.d_cur.arg(),
                            signs.arg(),
                            self.d_moe_in_rot.arg(),
                            Arg::U32(u32_of(hidden)?),
                            Arg::U32(1),
                            Arg::U32(flags),
                        ],
                    )?;
                } else {
                    let mut rot_s = self.d_moe_in_rot.subslice(0, hidden)?;
                    self.tq1_k.fwht_1024_mode(
                        &self.stream,
                        &self.d_cur,
                        signs,
                        &mut rot_s,
                        hidden,
                        1,
                        hcfg.sign_mode,
                        false,
                    )?;
                }
                &self.d_moe_in_rot
            } else {
                &self.d_cur
            };
        self.launch_moe_exps(
            &mtp.moe.gate_exps,
            mtp_moe_x_in,
            &self.d_moe_ids,
            &self.d_moe_gate,
            k_used,
            false,
        )?;
        self.launch_moe_exps(
            &mtp.moe.up_exps,
            mtp_moe_x_in,
            &self.d_moe_ids,
            &self.d_moe_up,
            k_used,
            false,
        )?;
        let mid_elems = u32_of(k_used * exp_ffn)?;
        self.ops_fn[OP_MOE_SWIGLU].launch_dims(
            Some(&self.stream),
            LaunchDims::linear(mid_elems.div_ceil(256), 256),
            &[
                self.d_moe_gate.arg(),
                self.d_moe_up.arg(),
                self.d_moe_mid.arg(),
                Arg::U32(mid_elems),
            ],
        )?;
        let mtp_down_x_in =
            if let (Some(hcfg), Some(signs)) = (&self.cfg.hadamard, &mtp.moe.hadamard_down_signs) {
                let blk = hcfg.block_size.min(exp_ffn);
                if blk == 512 {
                    let flags = hadamard_mode_flags(hcfg.sign_mode, false);
                    self.ops_fn[OP_FWHT_512].launch_dims(
                        Some(&self.stream),
                        LaunchDims {
                            grid: [u32_of(exp_ffn / 512)?, u32_of(k_used)?, 1],
                            block: [256, 1, 1],
                            shared_mem_bytes: 0,
                        },
                        &[
                            self.d_moe_mid.arg(),
                            signs.arg(),
                            self.d_moe_mid_rot.arg(),
                            Arg::U32(u32_of(exp_ffn)?),
                            Arg::U32(u32_of(k_used)?),
                            Arg::U32(flags),
                        ],
                    )?;
                } else {
                    let mut rot_s = self.d_moe_mid_rot.subslice(0, k_used * exp_ffn)?;
                    self.tq1_k.fwht_1024_mode(
                        &self.stream,
                        &self.d_moe_mid,
                        signs,
                        &mut rot_s,
                        exp_ffn,
                        k_used,
                        hcfg.sign_mode,
                        false,
                    )?;
                }
                &self.d_moe_mid_rot
            } else {
                &self.d_moe_mid
            };
        self.launch_moe_exps(
            &mtp.moe.down_exps,
            mtp_down_x_in,
            &self.d_moe_ids,
            &self.d_moe_down_slots,
            k_used,
            true,
        )?;
        let mut has_shexp = 0_u32;
        if let (Some(gi), Some(sg), Some(su), Some(sd)) = (
            &mtp.moe.shexp_gate_inp,
            &mtp.moe.shexp_gate,
            &mtp.moe.shexp_up,
            &mtp.moe.shexp_down,
        ) {
            has_shexp = 1;
            self.ops_fn[OP_F32_GEMV].launch_dims(
                Some(&self.stream),
                LaunchDims::linear(1, 32),
                &[
                    gi.arg(),
                    self.d_cur.arg(),
                    self.d_shexp_gate_s.arg(),
                    Arg::U32(1),
                    Arg::U32(u32_of(hidden)?),
                ],
            )?;
            self.launch_matvec(sg, &self.d_cur, &self.d_shexp_g)?;
            self.launch_matvec(su, &self.d_cur, &self.d_shexp_u)?;
            let sh_n = u32_of(self.cfg.shared_expert_ffn_dim)?;
            self.ops_fn[OP_MOE_SWIGLU].launch_dims(
                Some(&self.stream),
                LaunchDims::linear(sh_n.div_ceil(256), 256),
                &[
                    self.d_shexp_g.arg(),
                    self.d_shexp_u.arg(),
                    self.d_shexp_m.arg(),
                    Arg::U32(sh_n),
                ],
            )?;
            self.launch_matvec(sd, &self.d_shexp_m, &self.d_shexp_out)?;
        }
        let w_scale = if self.cfg.expert_weights_scale > 0.0 {
            self.cfg.expert_weights_scale
        } else {
            1.0
        };
        self.ops_fn[OP_MOE_COMBINE].launch_dims(
            Some(&self.stream),
            LaunchDims::linear(u32_of(hidden)?.div_ceil(256), 256),
            &[
                self.d_moe_down_slots.arg(),
                self.d_moe_weights.arg(),
                self.d_shexp_out.arg(),
                self.d_shexp_gate_s.arg(),
                self.d_blk_out.arg(),
                Arg::U32(u32_of(hidden)?),
                Arg::U32(u32_of(k_used)?),
                Arg::U32(has_shexp),
                Arg::F32(w_scale),
            ],
        )?;
        self.run_hc_combine()?;

        // 4) Update h_nextn for chained draft steps, then MTP hc_head + LM head argmax.
        if update_h_nextn {
            self.copy_f32(&self.d_res_hc, &mtp.d_h_nextn, 0, 0, hc_dim)?;
        }
        if !compute_logits {
            return Ok(0);
        }
        self.run_hc_mix(&mtp.hc_head, false)?;
        self.launch_matvec(&self.output, &self.d_cur, &self.d_logits)?;

        let vocab_u32 = u32_of(self.cfg.vocab_size)?;
        let am_blocks = u32_of(self.cfg.vocab_size.div_ceil(VOCAB_CHUNK))?;
        self.nb_ops_fn[NB_OP_ARGMAX1].launch_dims(
            Some(&self.stream),
            LaunchDims {
                grid: [am_blocks, 1, 1],
                block: [256, 1, 1],
                shared_mem_bytes: 0,
            },
            &[
                self.d_logits.arg(),
                self.d_am_vals.arg(),
                self.d_am_ids.arg(),
                Arg::U32(vocab_u32),
                Arg::U32(1),
            ],
        )?;
        self.nb_ops_fn[NB_OP_ARGMAX2].launch_dims(
            Some(&self.stream),
            LaunchDims {
                grid: [1, 1, 1],
                block: [256, 1, 1],
                shared_mem_bytes: 0,
            },
            &[
                self.d_am_vals.arg(),
                self.d_am_ids.arg(),
                self.d_am_out_id.arg(),
                Arg::U32(am_blocks),
                Arg::U32(1),
            ],
        )?;
        let best = self.d_am_out_id.read_words_range_on(&self.stream, 0, 1)?;
        Ok(best[0])
    }

    /// Execute one native `blk.40` MTP draft step conditioned on `token_id` and the
    /// saved 4-stream residual `h_nextn` at sequence position `mtp_pos`.
    ///
    /// Updates `mtp.d_h_nextn` with the MTP layer's post-MoE 4-stream residual so
    /// consecutive calls chain naturally across multi-step draft proposals.
    pub fn mtp_draft_step(&mut self, token_id: u32, mtp_pos: usize) -> Result<u32, Refusal> {
        let best = self.mtp_step_inner(token_id, mtp_pos, true, None, true)?;
        if let Some(ref mut mtp) = self.mtp {
            mtp.mtp_dirty = true;
        }
        Ok(best)
    }

    /// Execute one native `blk.40` MTP draft step and also return full-vocabulary logits.
    pub fn mtp_draft_step_with_logits(
        &mut self,
        token_id: u32,
        mtp_pos: usize,
    ) -> Result<(u32, Vec<f32>), Refusal> {
        let best = self.mtp_draft_step(token_id, mtp_pos)?;
        let logits = self
            .d_logits
            .read_words_range_on(&self.stream, 0, self.cfg.vocab_size)?;
        Ok((best, logits))
    }

    /// Execute one lossless greedy speculative round using embedded `blk.40` MTP
    /// (`draft_len` in `0..=4`), returning `(emitted_tokens, n_drafted, n_accepted)`.
    ///
    /// `anchor_token` is the already-emitted token not yet fed to the trunk. Any
    /// draft matching `stop_tokens` halts drafting before feeding EOS into the
    /// trunk so post-generation prefix snapshots stay cleanly aligned at EOS.
    pub fn step_speculative_greedy(
        &mut self,
        anchor_token: u32,
        draft_len: usize,
        stop_tokens: &[u32],
    ) -> Result<(Vec<u32>, usize, usize), Refusal> {
        if self.pos >= self.ctx_limit {
            return Err(bad(format!("context full at pos={}", self.pos)));
        }
        if (anchor_token as usize) >= self.cfg.vocab_size {
            return Err(bad(format!("token_id {anchor_token} >= vocab")));
        }

        let max_d = draft_len
            .min(MAX_QWEN4_DRAFT)
            .min(self.ctx_limit.saturating_sub(self.pos + 1));
        let mtp_synced = self
            .mtp
            .as_ref()
            .is_some_and(|m| !m.mtp_dirty && self.pos > 0 && m.mtp_pos == self.pos - 1);

        if max_d == 0 || !mtp_synced || !self.supports_batch_alignment() {
            let (pred, _) = self.step_token(anchor_token, false)?;
            return Ok((vec![pred], 0, 0));
        }

        let base_pos = self.pos;
        let hc_dim = self.cfg.hc_dim();

        // 1) Draft up to `max_d` non-stop proposals with embedded `blk.40` MTP.
        let mut drafts = Vec::with_capacity(max_d);
        let mut cur = anchor_token;
        for j in 0..max_d {
            let next_d = self.mtp_step_inner(cur, base_pos - 1 + j, true, None, true)?;
            if stop_tokens.contains(&next_d) {
                break;
            }
            drafts.push(next_d);
            cur = next_d;
        }
        let eff_d = drafts.len();
        if eff_d == 0 {
            // MTP predicted a stop token right after `anchor_token`; slot `base_pos - 1`
            // already holds exact `(anchor_token, h_{base_pos-1})`.
            let (pred, _) = self.step_token(anchor_token, false)?;
            if let Some(ref mut mtp) = self.mtp {
                mtp.mtp_pos = base_pos;
            }
            return Ok((vec![pred], 0, 0));
        }

        // 2) Batched trunk verify on `[anchor_token, drafts[0..eff_d]]` (`B = 1 + eff_d <= 5`)
        //    with on-GPU recurrent checkpoints saved after slots `0..eff_d`.
        let mut verify_toks = Vec::with_capacity(1 + eff_d);
        verify_toks.push(anchor_token);
        verify_toks.extend_from_slice(&drafts);
        let (preds, _) = self.step_batch_inner(&verify_toks, LmHeadMode::All, false, true)?;

        // 3) Exact greedy verification: accept longest matching non-stop prefix + correction/bonus.
        let n_accept = (0..eff_d)
            .take_while(|&k| preds[k] == drafts[k] && !stop_tokens.contains(&drafts[k]))
            .count();
        let mut out = Vec::with_capacity(n_accept + 1);
        out.extend_from_slice(&drafts[..n_accept]);
        out.push(preds[n_accept]);

        // 4) Roll back recurrent GDN + PLE state and `d_h_nextn` on GPU if fewer than `eff_d`
        //    drafts matched (`step_batch_inner` already wrote `d_h_nextn` for `n_accept == eff_d`).
        if n_accept < eff_d {
            if let Some(ref mtp) = self.mtp {
                if self.cfg.ple.is_some() {
                    self.copy_f32(
                        &mtp.ckpt_ple_conv[n_accept],
                        &self.d_ple_conv_hist,
                        0,
                        0,
                        self.d_ple_conv_hist.len(),
                    )?;
                }
                for s in 0..self.d_gdn_conv_hist.len() {
                    self.copy_f32(
                        &mtp.ckpt_gdn_conv[n_accept][s],
                        &self.d_gdn_conv_hist[s],
                        0,
                        0,
                        self.d_gdn_conv_hist[s].len(),
                    )?;
                    self.copy_f32(
                        &mtp.ckpt_gdn_state[n_accept][s],
                        &self.d_gdn_state[s],
                        0,
                        0,
                        self.d_gdn_state[s].len(),
                    )?;
                }
                self.copy_f32(
                    &mtp.d_h_nextn_batch,
                    &mtp.d_h_nextn,
                    n_accept * hc_dim,
                    0,
                    hc_dim,
                )?;
            }
            self.pos = base_pos + n_accept + 1;
            self.tokens_hist.truncate(self.pos);
        }

        // 5) Refresh MTP KV slots `base_pos .. base_pos + n_accept` using true trunk hidden
        //    states (slot `base_pos - 1` already has exact `(anchor_token, h_{base_pos-1})`),
        //    skipping QSA attention/MoE/LM-head.
        for (k, &tok) in drafts.iter().take(n_accept).enumerate() {
            let _ = self.mtp_step_inner(tok, base_pos + k, false, Some(k), false)?;
        }
        if let Some(ref mut mtp) = self.mtp {
            mtp.mtp_pos = base_pos + n_accept;
        }

        Ok((out, eff_d, n_accept))
    }

    /// Export a host-RAM snapshot of every live recurrent (`PLE` + `GDN`), `QSA` KV/indexer,
    /// and optional `blk.40` `MTP` cache slice at the current sequence position `self.pos`.
    pub fn export_state_snapshot(&self) -> Result<Qwen4StateSnapshot, Refusal> {
        if self.mtp.as_ref().is_some_and(|m| m.mtp_dirty) {
            return Err(bad(
                "cannot export snapshot after uncommitted public mtp_draft_step; reset() first",
            ));
        }
        let pos = self.pos;
        let kv_elems = pos
            .checked_mul(self.cfg.attn_kv_heads)
            .and_then(|v| v.checked_mul(self.cfg.attn_head_dim))
            .ok_or(Refusal::Size)?;
        let idx_elems = pos
            .checked_mul(self.cfg.indexer_head_size)
            .ok_or(Refusal::Size)?;
        let blocks = pos.checked_div(self.cfg.indexer_kpool).unwrap_or(0);
        let pool_elems = blocks
            .checked_mul(self.cfg.indexer_head_size)
            .ok_or(Refusal::Size)?;

        let ple_conv_hist = self.d_ple_conv_hist.read_on(&self.stream)?;
        let mut gdn_conv_hist = Vec::with_capacity(self.d_gdn_conv_hist.len());
        let mut gdn_state = Vec::with_capacity(self.d_gdn_state.len());
        for s in 0..self.d_gdn_conv_hist.len() {
            gdn_conv_hist.push(self.d_gdn_conv_hist[s].read_on(&self.stream)?);
            gdn_state.push(self.d_gdn_state[s].read_on(&self.stream)?);
        }

        let mut qsa_k_cache = Vec::with_capacity(self.d_qsa_k_cache.len());
        let mut qsa_v_cache = Vec::with_capacity(self.d_qsa_v_cache.len());
        let mut idx_k_raw = Vec::with_capacity(self.d_idx_k_raw.len());
        let mut idx_k_pooled = Vec::with_capacity(self.d_idx_k_pooled.len());
        for s in 0..self.d_qsa_k_cache.len() {
            qsa_k_cache.push(self.d_qsa_k_cache[s].read_words_range_on(
                &self.stream,
                0,
                kv_elems,
            )?);
            qsa_v_cache.push(self.d_qsa_v_cache[s].read_words_range_on(
                &self.stream,
                0,
                kv_elems,
            )?);
            idx_k_raw.push(self.d_idx_k_raw[s].read_words_range_on(&self.stream, 0, idx_elems)?);
            idx_k_pooled.push(self.d_idx_k_pooled[s].read_words_range_on(
                &self.stream,
                0,
                pool_elems,
            )?);
        }

        let mtp = if let Some(ref m) = self.mtp {
            let mpos = m.mtp_pos;
            let mkv = mpos
                .checked_mul(self.cfg.attn_kv_heads)
                .and_then(|v| v.checked_mul(self.cfg.attn_head_dim))
                .ok_or(Refusal::Size)?;
            let midx = mpos
                .checked_mul(self.cfg.indexer_head_size)
                .ok_or(Refusal::Size)?;
            let mblk = mpos.checked_div(self.cfg.indexer_kpool).unwrap_or(0);
            let mpool = mblk
                .checked_mul(self.cfg.indexer_head_size)
                .ok_or(Refusal::Size)?;
            Some(Qwen4MtpSnapshot {
                h_nextn: m.d_h_nextn.read_on(&self.stream)?,
                mtp_pos: mpos,
                k_cache: m.k_cache.read_words_range_on(&self.stream, 0, mkv)?,
                v_cache: m.v_cache.read_words_range_on(&self.stream, 0, mkv)?,
                idx_k_raw: m.idx_k_raw.read_words_range_on(&self.stream, 0, midx)?,
                idx_k_pooled: m.idx_k_pooled.read_words_range_on(&self.stream, 0, mpool)?,
            })
        } else {
            None
        };

        Ok(Qwen4StateSnapshot {
            pos,
            tokens_hist: self.tokens_hist.clone(),
            ple_conv_hist,
            gdn_conv_hist,
            gdn_state,
            qsa_k_cache,
            qsa_v_cache,
            idx_k_raw,
            idx_k_pooled,
            mtp,
        })
    }

    /// Restore a validated [`Qwen4StateSnapshot`] onto CUDA (fail-closed before mutating state).
    pub fn import_state_snapshot(&mut self, snap: &Qwen4StateSnapshot) -> Result<(), Refusal> {
        let pos = snap.pos;
        if pos > self.ctx_limit || snap.tokens_hist.len() != pos {
            return Err(bad(
                "snapshot pos/tokens_hist mismatch or exceeds ctx_limit",
            ));
        }
        if snap
            .tokens_hist
            .iter()
            .any(|&t| (t as usize) >= self.cfg.vocab_size)
        {
            return Err(bad("snapshot contains out-of-range token id"));
        }
        if snap.ple_conv_hist.len() != self.d_ple_conv_hist.len()
            || !snap.ple_conv_hist.iter().all(|v| v.is_finite())
        {
            return Err(bad("snapshot ple_conv_hist length or finiteness mismatch"));
        }
        let gdn_n = self.d_gdn_conv_hist.len();
        let qsa_n = self.d_qsa_k_cache.len();
        if snap.gdn_conv_hist.len() != gdn_n || snap.gdn_state.len() != gdn_n {
            return Err(bad("snapshot GDN layer count mismatch"));
        }
        for s in 0..gdn_n {
            if snap.gdn_conv_hist[s].len() != self.d_gdn_conv_hist[s].len()
                || snap.gdn_state[s].len() != self.d_gdn_state[s].len()
                || !snap.gdn_conv_hist[s].iter().all(|v| v.is_finite())
                || !snap.gdn_state[s].iter().all(|v| v.is_finite())
            {
                return Err(bad("snapshot GDN buffer length or finiteness mismatch"));
            }
        }
        let kv_elems = pos
            .checked_mul(self.cfg.attn_kv_heads)
            .and_then(|v| v.checked_mul(self.cfg.attn_head_dim))
            .ok_or(Refusal::Size)?;
        let idx_elems = pos
            .checked_mul(self.cfg.indexer_head_size)
            .ok_or(Refusal::Size)?;
        let blocks = pos.checked_div(self.cfg.indexer_kpool).unwrap_or(0);
        let pool_elems = blocks
            .checked_mul(self.cfg.indexer_head_size)
            .ok_or(Refusal::Size)?;
        if snap.qsa_k_cache.len() != qsa_n
            || snap.qsa_v_cache.len() != qsa_n
            || snap.idx_k_raw.len() != qsa_n
            || snap.idx_k_pooled.len() != qsa_n
        {
            return Err(bad("snapshot QSA layer count mismatch"));
        }
        for s in 0..qsa_n {
            if snap.qsa_k_cache[s].len() != kv_elems
                || snap.qsa_v_cache[s].len() != kv_elems
                || snap.idx_k_raw[s].len() != idx_elems
                || snap.idx_k_pooled[s].len() != pool_elems
                || !snap.idx_k_raw[s].iter().all(|v| v.is_finite())
                || !snap.idx_k_pooled[s].iter().all(|v| v.is_finite())
            {
                return Err(bad("snapshot QSA slice length or finiteness mismatch"));
            }
        }
        if let (Some(m_dev), Some(m_snap)) = (&self.mtp, &snap.mtp) {
            let valid_mpos = if pos == 0 {
                m_snap.mtp_pos == 0
            } else {
                m_snap.mtp_pos < pos
            };
            if !valid_mpos
                || m_snap.h_nextn.len() != m_dev.d_h_nextn.len()
                || !m_snap.h_nextn.iter().all(|v| v.is_finite())
            {
                return Err(bad("snapshot MTP pos or h_nextn mismatch"));
            }
            let mkv = m_snap
                .mtp_pos
                .checked_mul(self.cfg.attn_kv_heads)
                .and_then(|v| v.checked_mul(self.cfg.attn_head_dim))
                .ok_or(Refusal::Size)?;
            let midx = m_snap
                .mtp_pos
                .checked_mul(self.cfg.indexer_head_size)
                .ok_or(Refusal::Size)?;
            let mblk = m_snap
                .mtp_pos
                .checked_div(self.cfg.indexer_kpool)
                .unwrap_or(0);
            let mpool = mblk
                .checked_mul(self.cfg.indexer_head_size)
                .ok_or(Refusal::Size)?;
            if m_snap.k_cache.len() != mkv
                || m_snap.v_cache.len() != mkv
                || m_snap.idx_k_raw.len() != midx
                || m_snap.idx_k_pooled.len() != mpool
                || !m_snap.idx_k_raw.iter().all(|v| v.is_finite())
                || !m_snap.idx_k_pooled.iter().all(|v| v.is_finite())
            {
                return Err(bad(
                    "snapshot MTP KV/indexer slice length or finiteness mismatch",
                ));
            }
        }

        // All checks passed: synchronize stream and upload validated buffers.
        self.stream.synchronize()?;
        self.d_ple_conv_hist
            .write_prefix_words(&snap.ple_conv_hist)?;
        for s in 0..gdn_n {
            self.d_gdn_conv_hist[s].write_prefix_words(&snap.gdn_conv_hist[s])?;
            self.d_gdn_state[s].write_prefix_words(&snap.gdn_state[s])?;
        }
        for s in 0..qsa_n {
            self.d_qsa_k_cache[s].write_prefix_words(&snap.qsa_k_cache[s])?;
            self.d_qsa_v_cache[s].write_prefix_words(&snap.qsa_v_cache[s])?;
            self.d_idx_k_raw[s].write_prefix_words(&snap.idx_k_raw[s])?;
            self.d_idx_k_pooled[s].write_prefix_words(&snap.idx_k_pooled[s])?;
        }
        if let Some(ref mut m_dev) = self.mtp {
            m_dev.mtp_dirty = false;
            if let Some(ref m_snap) = snap.mtp {
                m_dev.d_h_nextn.write_prefix_words(&m_snap.h_nextn)?;
                m_dev.k_cache.write_prefix_words(&m_snap.k_cache)?;
                m_dev.v_cache.write_prefix_words(&m_snap.v_cache)?;
                m_dev.idx_k_raw.write_prefix_words(&m_snap.idx_k_raw)?;
                m_dev
                    .idx_k_pooled
                    .write_prefix_words(&m_snap.idx_k_pooled)?;
                m_dev.mtp_pos = m_snap.mtp_pos;
            } else {
                m_dev.mtp_pos = 0;
                m_dev.d_h_nextn.zero_all_words()?;
                m_dev.k_cache.zero_all_words()?;
                m_dev.v_cache.zero_all_words()?;
                m_dev.idx_k_raw.zero_all_words()?;
                m_dev.idx_k_pooled.zero_all_words()?;
            }
        }
        self.pos = pos;
        self.tokens_hist.clone_from(&snap.tokens_hist);
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "CUDA kernel parity test helper")]
pub(crate) fn verify_moe_gemv_all_formats(ctx: &Context) -> Result<(), Refusal> {
    use super::quant::dequant_row;

    let stream = ctx.stream()?;
    let (_moe_mod, moe_fn) =
        load_module_checked(ctx, &QWEN4_MOE_PTX, &QWEN4_MOE_ENTRIES, "qwen4_moe_ptx")?;
    let luts = IqDeviceLuts::upload(ctx)?;
    let dummy_u8 = DeviceSlice::<u8>::zeroed(ctx, 64)?;

    let cols = 512_usize;
    let rows = 8_usize;
    let n_exps = 4_usize;
    let top_k = 2_usize;
    let ids_host: [u32; 2] = [3, 1];
    let d_ids = DeviceSlice::upload(ctx, &ids_host)?;

    let mut x_host = vec![0.0_f32; top_k * cols];
    for (i, v) in x_host.iter_mut().enumerate() {
        *v = (((i * 37 + 13) % 101) as f32 - 50.0) * 0.015;
    }
    let d_x = DeviceSlice::upload(ctx, &x_host)?;
    let d_out = DeviceSlice::<f32>::zeroed(ctx, top_k * rows)?;

    let formats = [
        (Qwen4QuantKind::Iq2Xs, MOE_IQ2XS),
        (Qwen4QuantKind::Iq2S, MOE_IQ2S),
        (Qwen4QuantKind::Iq3Xxs, MOE_IQ3XXS),
        (Qwen4QuantKind::Iq3S, MOE_IQ3S),
        (Qwen4QuantKind::Iq4Xs, MOE_IQ4XS),
        (Qwen4QuantKind::Tq1_0, MOE_TQ1),
        (Qwen4QuantKind::Q4K, MOE_Q4K),
        (Qwen4QuantKind::Q6K, MOE_Q6K),
        (Qwen4QuantKind::Q8_0, MOE_Q8_0),
        (Qwen4QuantKind::Bf16, MOE_BF16),
        (Qwen4QuantKind::F32, MOE_F32),
    ];

    for (kind, kidx) in formats {
        let rb = kind.row_bytes(cols).unwrap();
        let estride = rows * rb;
        let mut raw = vec![0_u8; n_exps * estride];
        let mut seed = 0x9E37_79B9_u32 ^ (kidx as u32).wrapping_mul(0x85EB_CA6B);
        let mut next_u8 = || -> u8 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 24) as u8
        };
        let bs = kind.block_bytes();
        let nb = rb / bs;
        for e in 0..n_exps {
            for r in 0..rows {
                let row_off = e * estride + r * rb;
                match kind {
                    Qwen4QuantKind::F32 => {
                        for c in 0..cols {
                            let val = (f32::from(next_u8()) - 128.0) * 0.005;
                            raw[row_off + c * 4..row_off + (c + 1) * 4]
                                .copy_from_slice(&val.to_le_bytes());
                        }
                    }
                    Qwen4QuantKind::Bf16 => {
                        for c in 0..cols {
                            let val = (f32::from(next_u8()) - 128.0) * 0.005;
                            let bits = (val.to_bits() >> 16) as u16;
                            raw[row_off + c * 2..row_off + (c + 1) * 2]
                                .copy_from_slice(&bits.to_le_bytes());
                        }
                    }
                    _ => {
                        for b in 0..nb {
                            let bo = row_off + b * bs;
                            for j in 0..bs {
                                raw[bo + j] = next_u8();
                            }
                            // Force finite small f16 scales (0x3400 = 0.25, 0xB400 = -0.25).
                            let scale_u16: u16 = if (b + r + e).is_multiple_of(2) {
                                0x3400
                            } else {
                                0xB400
                            };
                            match kind {
                                Qwen4QuantKind::Tq1_0 => {
                                    raw[bo + 52..bo + 54].copy_from_slice(&scale_u16.to_le_bytes());
                                }
                                Qwen4QuantKind::Q6K => {
                                    raw[bo + 208..bo + 210]
                                        .copy_from_slice(&scale_u16.to_le_bytes());
                                }
                                Qwen4QuantKind::Q4K => {
                                    raw[bo..bo + 2].copy_from_slice(&scale_u16.to_le_bytes());
                                    raw[bo + 2..bo + 4].copy_from_slice(&0x3000_u16.to_le_bytes());
                                }
                                _ => {
                                    raw[bo..bo + 2].copy_from_slice(&scale_u16.to_le_bytes());
                                }
                            }
                        }
                    }
                }
            }
        }
        let d_w = DeviceSlice::upload(ctx, &raw)?;
        let (lut_a, lut_b) = match kind {
            Qwen4QuantKind::Iq2Xs => (luts.iq2xs_grid.arg(), luts.ksigns_iq2xs.arg()),
            Qwen4QuantKind::Iq2S => (luts.iq2s_grid.arg(), dummy_u8.arg()),
            Qwen4QuantKind::Iq3Xxs => (luts.iq3xxs_grid.arg(), luts.ksigns_iq2xs.arg()),
            Qwen4QuantKind::Iq3S => (luts.iq3s_grid.arg(), dummy_u8.arg()),
            Qwen4QuantKind::Iq4Xs => (luts.kvalues_iq4nl.arg(), dummy_u8.arg()),
            _ => (dummy_u8.arg(), dummy_u8.arg()),
        };

        for is_down in [0_u32, 1_u32] {
            moe_fn[kidx].launch_dims(
                Some(&stream),
                LaunchDims {
                    grid: [rows as u32, top_k as u32, 1],
                    block: [32, 1, 1],
                    shared_mem_bytes: 0,
                },
                &[
                    d_w.arg(),
                    d_x.arg(),
                    d_ids.arg(),
                    d_out.arg(),
                    lut_a,
                    lut_b,
                    Arg::U32(rows as u32),
                    Arg::U32(cols as u32),
                    Arg::U32(estride as u32),
                    Arg::U32(is_down),
                ],
            )?;
            let got = d_out.read_on(&stream)?;
            let mut row_f32 = vec![0.0_f32; cols];
            let mut max_err = 0.0_f32;
            for (slot, &eid) in ids_host.iter().enumerate() {
                let x_slot = if is_down != 0 {
                    &x_host[slot * cols..(slot + 1) * cols]
                } else {
                    &x_host[..cols]
                };
                for r in 0..rows {
                    let row_off = (eid as usize) * estride + r * rb;
                    dequant_row(kind, &raw[row_off..row_off + rb], cols, &mut row_f32)?;
                    let want: f64 = row_f32
                        .iter()
                        .zip(x_slot.iter())
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum();
                    let g = got[slot * rows + r];
                    let w = want as f32;
                    assert!(
                        g.is_finite() && w.is_finite(),
                        "non-finite MoE GEMV output for {kind:?} is_down={is_down}: got={g} want={w}"
                    );
                    let diff = (g - w).abs();
                    if diff > max_err {
                        max_err = diff;
                    }
                }
            }
            assert!(
                max_err < 1e-3,
                "MoE GEMV format {kind:?} is_down={is_down} max_err={max_err}"
            );
        }
    }
    Ok(())
}
