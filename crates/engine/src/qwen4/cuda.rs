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

use super::config::Qwen4Config;
use super::iq_tables::{
    IQ2S_GRID, IQ2XS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS, KVALUES_IQ4NL,
};
use super::quant::Qwen4QuantKind;
use super::split::{PleTableReader, SplitGguf};
use super::{ptx_moe, ptx_ops};

use KernelParam::{F32, Pointer as P, U32};

/// Arena slab ceiling (`1 GiB`).
const ARENA_SLAB_BYTES: usize = 1 << 30;

/// Argmax stage-1 chunk width (matching `nb_argmax_stage1_f32`).
const VOCAB_CHUNK: usize = 2048;

/// Approved PTX module for Qwen4 core architectural ops.
pub const QWEN4_OPS_PTX: ApprovedPtx = ApprovedPtx::new("qwen4-ops-v1", ptx_ops::TEXT);

/// Approved PTX module for Qwen4 indexed Sparse MoE GEMV kernels.
pub const QWEN4_MOE_PTX: ApprovedPtx = ApprovedPtx::new("qwen4-moe-v1", ptx_moe::TEXT);

const P_MOE_GEMV: &[KernelParam] = &[P, P, P, P, P, P, U32, U32, U32, U32];

/// Every `.entry` of [`QWEN4_OPS_PTX`], in source order.
pub const QWEN4_OPS_ENTRIES: [EntrySpec; 22] = [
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
    k_cache: DeviceSlice<u16>,
    v_cache: DeviceSlice<u16>,
    idx_k_raw: DeviceSlice<f32>,
    idx_k_pooled: DeviceSlice<f32>,
    d_enorm: DeviceSlice<f32>,
    d_hnorm: DeviceSlice<f32>,
    d_eh: DeviceSlice<f32>,
    d_h_nextn: DeviceSlice<f32>,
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
            zero_id: DeviceSlice::upload(ctx, &[0_u32])?,
        })
    }
}

fn compute_rope_cs(rope_dim: usize, pos: usize, freq_base: f32) -> Vec<f32> {
    let half = rope_dim / 2;
    let mut out = Vec::with_capacity(rope_dim);
    let p = pos as f64;
    let base = f64::from(freq_base);
    for i in 0..half {
        let inv_freq = base.powf(-2.0 * (i as f64) / (rope_dim as f64));
        let (sin_t, cos_t) = (p * inv_freq).sin_cos();
        out.push(cos_t as f32);
        out.push(sin_t as f32);
    }
    out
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
    d_rope_cs: DeviceSlice<f32>,
    d_tok_emb: DeviceSlice<f32>,
    d_res_hc: DeviceSlice<f32>,
    d_xn: DeviceSlice<f32>,
    d_hc_lo_inj: DeviceSlice<f32>,
    d_hc_lo: DeviceSlice<f32>,
    d_hc_inj: DeviceSlice<f32>,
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
    d_gdn_conv_out: DeviceSlice<f32>,
    d_gdn_q_norm: DeviceSlice<f32>,
    d_gdn_k_norm: DeviceSlice<f32>,
    d_gdn_ba: DeviceSlice<f32>,
    d_gdn_beta_raw: DeviceSlice<f32>,
    d_gdn_alpha_raw: DeviceSlice<f32>,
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
    d_moe_weights: DeviceSlice<f32>,
    d_moe_in_rot: DeviceSlice<f32>,
    d_moe_gate: DeviceSlice<f32>,
    d_moe_up: DeviceSlice<f32>,
    d_moe_mid: DeviceSlice<f32>,
    d_moe_mid_rot: DeviceSlice<f32>,
    d_moe_down_slots: DeviceSlice<f32>,
    d_shexp_gate_s: DeviceSlice<f32>,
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
            })
        } else {
            None
        };
        let mut d_qsa_k_cache = Vec::with_capacity(qsa_n);
        let mut d_qsa_v_cache = Vec::with_capacity(qsa_n);
        let mut d_idx_k_raw = Vec::with_capacity(qsa_n);
        let mut d_idx_k_pooled = Vec::with_capacity(qsa_n);
        for _ in 0..qsa_n {
            d_qsa_k_cache.push(DeviceSlice::<u16>::scratch(ctx, ctx_limit * nkv * hd)?);
            d_qsa_v_cache.push(DeviceSlice::<u16>::scratch(ctx, ctx_limit * nkv * hd)?);
            d_idx_k_raw.push(DeviceSlice::<f32>::scratch(
                ctx,
                ctx_limit * cfg.indexer_head_size,
            )?);
            d_idx_k_pooled.push(DeviceSlice::<f32>::scratch(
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
        let rope_elems = cfg.rope_dim.max(256);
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
            d_lora_tmp: DeviceSlice::scratch(ctx, 256)?,
            pos: 0,
            tokens_hist: Vec::new(),
            d_ple_conv_hist,
            d_gdn_conv_hist,
            d_gdn_state,
            d_qsa_k_cache,
            d_qsa_v_cache,
            d_idx_k_raw,
            d_idx_k_pooled,
            d_tok_id: DeviceSlice::zeroed(ctx, 1)?,
            d_rope_cs: DeviceSlice::scratch(ctx, rope_elems)?,
            d_tok_emb: DeviceSlice::scratch(ctx, hidden)?,
            d_res_hc: DeviceSlice::scratch(ctx, hc_dim)?,
            d_xn: DeviceSlice::scratch(ctx, hc_dim)?,
            d_hc_lo_inj: DeviceSlice::scratch(ctx, hc_lr + hc)?,
            d_hc_lo: DeviceSlice::scratch(ctx, hc_lr)?,
            d_hc_inj: DeviceSlice::scratch(ctx, hc)?,
            d_hc_gate: DeviceSlice::scratch(ctx, hc_dim)?,
            d_cur: DeviceSlice::scratch(ctx, hidden)?,
            d_blk_out: DeviceSlice::scratch(ctx, hidden)?,
            d_ple_emb: DeviceSlice::scratch(ctx, hidden)?,
            d_ple_key: DeviceSlice::scratch(ctx, hc_dim)?,
            d_ple_val: DeviceSlice::scratch(ctx, hidden)?,
            d_ple_knorm: DeviceSlice::scratch(ctx, hc_dim)?,
            d_ple_qnorm: DeviceSlice::scratch(ctx, hc_dim)?,
            d_ple_gated: DeviceSlice::scratch(ctx, hc_dim)?,
            d_ple_cnorm: DeviceSlice::scratch(ctx, hc_dim)?,
            d_gdn_qkvz: DeviceSlice::scratch(ctx, conv_ch + nv * ssm_d)?,
            d_gdn_conv_out: DeviceSlice::scratch(ctx, conv_ch)?,
            d_gdn_q_norm: DeviceSlice::scratch(ctx, conv_ch)?,
            d_gdn_k_norm: DeviceSlice::scratch(ctx, conv_ch)?,
            d_gdn_ba: DeviceSlice::scratch(ctx, 2 * nv)?,
            d_gdn_beta_raw: DeviceSlice::scratch(ctx, nv)?,
            d_gdn_alpha_raw: DeviceSlice::scratch(ctx, nv)?,
            d_gdn_beta: DeviceSlice::scratch(ctx, nv)?,
            d_gdn_decay: DeviceSlice::scratch(ctx, nv)?,
            d_gdn_y: DeviceSlice::scratch(ctx, nv * ssm_d)?,
            d_gdn_ynorm: DeviceSlice::scratch(ctx, nv * ssm_d)?,
            d_qsa_qg: DeviceSlice::scratch(ctx, nh * 2 * hd)?,
            d_qsa_k_in: DeviceSlice::scratch(ctx, nkv * hd)?,
            d_qsa_v_in: DeviceSlice::scratch(ctx, nkv * hd)?,
            d_qsa_q: DeviceSlice::scratch(ctx, nh * hd)?,
            d_qsa_gate: DeviceSlice::scratch(ctx, nh * hd)?,
            d_qsa_attn: DeviceSlice::scratch(ctx, nh * hd)?,
            d_idx_q_raw: DeviceSlice::scratch(ctx, idx_q_elems)?,
            d_idx_q_norm: DeviceSlice::scratch(ctx, idx_q_elems)?,
            d_idx_scores: DeviceSlice::scratch(ctx, max_blocks)?,
            d_idx_sel: DeviceSlice::scratch(ctx, max_sel)?,
            d_moe_logits: DeviceSlice::scratch(ctx, moe_logit_elems)?,
            d_moe_ids: DeviceSlice::scratch(ctx, moe_topk_elems)?,
            d_moe_weights: DeviceSlice::scratch(ctx, moe_topk_elems)?,
            d_moe_in_rot: DeviceSlice::scratch(ctx, hidden)?,
            d_moe_gate: DeviceSlice::scratch(ctx, k_used * exp_ffn)?,
            d_moe_up: DeviceSlice::scratch(ctx, k_used * exp_ffn)?,
            d_moe_mid: DeviceSlice::scratch(ctx, k_used * exp_ffn)?,
            d_moe_mid_rot: DeviceSlice::scratch(ctx, k_used * exp_ffn)?,
            d_moe_down_slots: DeviceSlice::scratch(ctx, k_used * hidden)?,
            d_shexp_gate_s: DeviceSlice::scratch(ctx, 1)?,
            d_shexp_g: DeviceSlice::scratch(ctx, sh_ffn)?,
            d_shexp_u: DeviceSlice::scratch(ctx, sh_ffn)?,
            d_shexp_m: DeviceSlice::scratch(ctx, sh_ffn)?,
            d_shexp_out: DeviceSlice::scratch(ctx, hidden)?,
            d_logits: DeviceSlice::scratch(ctx, vocab)?,
            d_am_vals: DeviceSlice::scratch(ctx, am_blocks)?,
            d_am_ids: DeviceSlice::scratch(ctx, am_blocks)?,
            d_am_out_id: DeviceSlice::scratch(ctx, 1)?,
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
        if let Some(ref mtp) = self.mtp {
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

    fn apply_lora_if_present(
        &self,
        pair: Option<&DevLoraPair>,
        x: &DeviceSlice<f32>,
        y: &DeviceSlice<f32>,
        in_dim: usize,
        out_dim: usize,
    ) -> Result<(), Refusal> {
        let Some(p) = pair else {
            return Ok(());
        };
        let rank = u32_of(p.rank)?;
        let k = u32_of(in_dim)?;
        let m = u32_of(out_dim)?;
        self.nb_ops_fn[NB_OP_LORA_A].launch_dims(
            Some(&self.stream),
            LaunchDims {
                grid: [rank, 1, 1],
                block: [256, 1, 1],
                shared_mem_bytes: 0,
            },
            &[
                x.arg(),
                p.a.0.arg(),
                self.d_lora_tmp.arg(),
                Arg::U32(1),
                Arg::U32(k),
                Arg::U32(rank),
                Arg::F32(p.scale),
            ],
        )?;
        self.nb_ops_fn[NB_OP_LORA_B].launch_dims(
            Some(&self.stream),
            LaunchDims {
                grid: [m.div_ceil(256), 1, 1],
                block: [256, 1, 1],
                shared_mem_bytes: 0,
            },
            &[
                self.d_lora_tmp.arg(),
                p.b.0.arg(),
                y.arg(),
                Arg::U32(1),
                Arg::U32(m),
                Arg::U32(rank),
            ],
        )
    }

    fn launch_embed(&self, token_id: u32) -> Result<(), Refusal> {
        self.d_tok_id.write_prefix_words(&[token_id])?;
        let vocab = u32_of(self.cfg.vocab_size)?;
        let hidden = u32_of(self.cfg.hidden_size)?;
        match self.tok_embd.kind {
            Qwen4QuantKind::F32 => self.ops_fn[OP_EMBED_F32].launch_dims(
                Some(&self.stream),
                LaunchDims {
                    grid: [hidden.div_ceil(256), 1, 1],
                    block: [256, 1, 1],
                    shared_mem_bytes: 0,
                },
                &[
                    self.tok_embd.bytes.arg(),
                    self.d_tok_id.arg(),
                    self.d_tok_emb.arg(),
                    Arg::U32(vocab),
                    Arg::U32(hidden),
                    Arg::U32(1),
                ],
            ),
            Qwen4QuantKind::Iq4Nl => self.ops_fn[OP_EMBED_IQ4NL].launch_dims(
                Some(&self.stream),
                LaunchDims {
                    grid: [hidden / 32, 1, 1],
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
                    Arg::U32(1),
                ],
            ),
            Qwen4QuantKind::Q2K => {
                let mut out_s = self.d_tok_emb.subslice(0, self.cfg.hidden_size)?;
                self.tq1_k.embed_lookup_q2_k(
                    &self.stream,
                    &self.tok_embd.bytes,
                    &self.d_tok_id,
                    &mut out_s,
                    self.cfg.vocab_size,
                    self.cfg.hidden_size,
                    1,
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
                        grid: [grid_x, 1, 1],
                        block: [block_x, 1, 1],
                        shared_mem_bytes: 0,
                    },
                    &[
                        self.tok_embd.bytes.arg(),
                        self.d_tok_id.arg(),
                        self.d_tok_emb.arg(),
                        Arg::U32(hidden),
                        Arg::U32(1),
                        Arg::U32(vocab),
                    ],
                )
            }
            other => Err(bad(format!("unsupported token_embd format {other:?}"))),
        }
    }

    fn run_hc_mix(&self, hc_w: &DevHc, with_inject: bool) -> Result<(), Refusal> {
        let hidden = u32_of(self.cfg.hidden_size)?;
        let hc = u32_of(self.cfg.hc_mult)?;
        let lr = u32_of(self.cfg.hc_low_rank)?;
        let inv_hc = 1.0_f32 / (self.cfg.hc_mult as f32);

        self.ops_fn[OP_HC_NORM].launch_dims(
            Some(&self.stream),
            LaunchDims::linear(hc, 256),
            &[
                self.d_res_hc.arg(),
                hc_w.norm.arg(),
                self.d_xn.arg(),
                Arg::U32(hidden),
                Arg::U32(hc),
                Arg::F32(self.cfg.rms_norm_eps),
            ],
        )?;

        if let Some(ref di) = hc_w.down_inject {
            self.launch_matvec(di, &self.d_xn, &self.d_hc_lo_inj)?;
            let tot = lr + hc;
            self.ops_fn[OP_HC_SPLIT_SILU].launch_dims(
                Some(&self.stream),
                LaunchDims::linear(tot.div_ceil(256), 256),
                &[
                    self.d_hc_lo_inj.arg(),
                    self.d_hc_lo.arg(),
                    self.d_hc_inj.arg(),
                    Arg::U32(lr),
                    Arg::U32(hc),
                    Arg::F32(inv_hc),
                ],
            )?;
        } else if let Some(ref down) = hc_w.down {
            let lo_sub = self.d_hc_lo_inj.subslice(0, self.cfg.hc_low_rank)?;
            self.launch_matvec(down, &self.d_xn, &lo_sub)?;
            self.ops_fn[OP_HC_SPLIT_SILU].launch_dims(
                Some(&self.stream),
                LaunchDims::linear(lr.div_ceil(256), 256),
                &[
                    self.d_hc_lo_inj.arg(),
                    self.d_hc_lo.arg(),
                    self.d_hc_inj.arg(),
                    Arg::U32(lr),
                    Arg::U32(0),
                    Arg::F32(inv_hc),
                ],
            )?;
            if with_inject && let Some(ref inj) = hc_w.inject {
                self.launch_matvec(inj, &self.d_xn, &self.d_hc_inj)?;
                self.ops_fn[OP_HC_SPLIT_SILU].launch_dims(
                    Some(&self.stream),
                    LaunchDims::linear(hc.div_ceil(256), 256),
                    &[
                        self.d_hc_inj.arg(),
                        self.d_hc_lo.arg(),
                        self.d_hc_inj.arg(),
                        Arg::U32(0),
                        Arg::U32(hc),
                        Arg::F32(inv_hc),
                    ],
                )?;
            }
        }

        self.launch_matvec(&hc_w.up, &self.d_hc_lo, &self.d_hc_gate)?;
        self.ops_fn[OP_HC_PRE_GATED].launch_dims(
            Some(&self.stream),
            LaunchDims::linear(hidden.div_ceil(256), 256),
            &[
                self.d_xn.arg(),
                self.d_hc_gate.arg(),
                self.d_cur.arg(),
                Arg::U32(hidden),
                Arg::U32(hc),
                Arg::F32(inv_hc),
            ],
        )
    }

    fn run_hc_combine(&self) -> Result<(), Refusal> {
        let hidden = u32_of(self.cfg.hidden_size)?;
        let hc = u32_of(self.cfg.hc_mult)?;
        self.ops_fn[OP_HC_POST_COMBINE].launch_dims(
            Some(&self.stream),
            LaunchDims {
                grid: [hidden.div_ceil(256), hc, 1],
                block: [256, 1, 1],
                shared_mem_bytes: 0,
            },
            &[
                self.d_res_hc.arg(),
                self.d_blk_out.arg(),
                self.d_hc_inj.arg(),
                Arg::U32(hidden),
                Arg::U32(hc),
            ],
        )
    }

    /// Execute one forward token step, returning `(argmax_token_id, optional_logits)`.
    pub fn step_token(
        &mut self,
        token_id: u32,
        need_logits: bool,
    ) -> Result<(u32, Option<Vec<f32>>), Refusal> {
        if self.pos >= self.ctx_limit {
            return Err(bad(format!("context full at pos={}", self.pos)));
        }
        if (token_id as usize) >= self.cfg.vocab_size {
            return Err(bad(format!("token_id {token_id} >= vocab")));
        }

        let hidden = self.cfg.hidden_size;
        let hc = self.cfg.hc_mult;
        let hc_dim = self.cfg.hc_dim();
        let pos = self.pos;

        // 1) Zero-VRAM host PLE pread gather (16 rows = ~1.15 KiB!).
        if let (Some(ple_cfg), Some(ple_reader)) = (&self.cfg.ple, &self.ple_reader) {
            let n_prev = ple_cfg.ngram_size - 1;
            let mut prev = Vec::with_capacity(n_prev);
            for s in 1..=n_prev {
                if self.tokens_hist.len() >= s {
                    prev.push(self.tokens_hist[self.tokens_hist.len() - s]);
                }
            }
            let mut rows = vec![0_u32; ple_cfg.n_heads];
            ple_cfg.hash_rows(token_id, &prev, &mut rows);
            let mut host_emb = vec![0.0_f32; ple_cfg.n_heads * ple_cfg.ple_dim];
            ple_reader.gather_rows_into(&rows, &mut host_emb)?;
            self.d_ple_emb.write_prefix_words(&host_emb)?;
        }
        self.tokens_hist.push(token_id);

        // 2) Precompute f64-exact RoPE cos/sin for current position (256 bytes).
        let rope_cs = compute_rope_cs(self.cfg.rope_dim, pos, self.cfg.rope_freq_base);
        self.d_rope_cs.write_prefix_words(&rope_cs)?;

        // 3) Token embedding -> 4-stream HC init.
        self.launch_embed(token_id)?;
        self.ops_fn[OP_HC_INIT].launch_dims(
            Some(&self.stream),
            LaunchDims::linear(u32_of(hc_dim)?.div_ceil(256), 256),
            &[
                self.d_tok_emb.arg(),
                self.d_res_hc.arg(),
                Arg::U32(u32_of(hidden)?),
                Arg::U32(u32_of(hc)?),
            ],
        )?;

        let conv_ch = self.cfg.ssm_conv_channels();
        let keep = self.cfg.ssm_conv_kernel - 1;
        let nk = self.cfg.ssm_num_k_heads;
        let nv = self.cfg.ssm_num_v_heads;
        let ssm_d = self.cfg.ssm_state_size;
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
                self.launch_matvec(&ple_w.key, &self.d_ple_emb, &self.d_ple_key)?;
                self.launch_matvec(&ple_w.value, &self.d_ple_emb, &self.d_ple_val)?;
                self.ops_fn[OP_HC_NORM].launch_dims(
                    Some(&self.stream),
                    LaunchDims::linear(u32_of(hc)?, 256),
                    &[
                        self.d_ple_key.arg(),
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
                        self.d_res_hc.arg(),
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
                        self.d_ple_val.arg(),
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
                        self.d_res_hc.arg(),
                        Arg::U32(u32_of(hc_dim)?),
                        Arg::U32(u32_of(ple_cfg.conv_kernel)?),
                        Arg::U32(u32_of(ple_cfg.ngram_size)?),
                    ],
                )?;
            }

            self.run_hc_mix(&layer.hc_attn, true)?;

            match &layer.mixer {
                DevMixer::Gdn(gdn) => {
                    if let Some(ref wqkvz) = gdn.wqkv_z {
                        self.launch_matvec(wqkvz, &self.d_cur, &self.d_gdn_qkvz)?;
                    } else if let (Some(wqkv), Some(wz)) = (&gdn.wqkv, &gdn.wz) {
                        let qkv_s = self.d_gdn_qkvz.subslice(0, conv_ch)?;
                        let z_s = self.d_gdn_qkvz.subslice(conv_ch, self.cfg.ssm_inner_size)?;
                        self.launch_matvec(wqkv, &self.d_cur, &qkv_s)?;
                        self.launch_matvec(wz, &self.d_cur, &z_s)?;
                    }
                    let qkv_slice = self.d_gdn_qkvz.subslice(0, conv_ch)?;
                    let z_slice = self.d_gdn_qkvz.subslice(conv_ch, self.cfg.ssm_inner_size)?;

                    let (beta_raw_arg, alpha_raw_arg, alpha_off) =
                        if let Some(ref wba) = gdn.beta_alpha {
                            self.launch_matvec(wba, &self.d_cur, &self.d_gdn_ba)?;
                            (self.d_gdn_ba.arg(), self.d_gdn_ba.arg(), u32_of(nv)?)
                        } else if let (Some(wb), Some(wa)) = (&gdn.beta, &gdn.alpha) {
                            self.launch_matvec(wb, &self.d_cur, &self.d_gdn_beta_raw)?;
                            self.launch_matvec(wa, &self.d_cur, &self.d_gdn_alpha_raw)?;
                            (self.d_gdn_beta_raw.arg(), self.d_gdn_alpha_raw.arg(), 0_u32)
                        } else {
                            return Err(bad("GDN missing both fused and split beta/alpha weights"));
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
                    let v_raw = self
                        .d_gdn_conv_out
                        .subslice(2 * key_dim, self.cfg.ssm_inner_size)?;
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

                    self.ops_fn[OP_GDN_NORM_SIG].launch_dims(
                        Some(&self.stream),
                        LaunchDims::linear(u32_of(nv)?, 32),
                        &[
                            self.d_gdn_y.arg(),
                            z_slice.arg(),
                            gdn.norm.arg(),
                            self.d_gdn_ynorm.arg(),
                            Arg::U32(u32_of(nv)?),
                            Arg::U32(u32_of(ssm_d)?),
                            Arg::F32(self.cfg.rms_norm_eps),
                        ],
                    )?;
                    self.launch_matvec(&gdn.out, &self.d_gdn_ynorm, &self.d_blk_out)?;
                    gdn_slot += 1;
                }
                DevMixer::Qsa(qsa) => {
                    let lora = &self.qsa_lora[qsa_slot];
                    let mut use_sel = 0_u32;
                    let mut n_attend = pos + 1;
                    if kpool > 0 && self.cfg.compress_ratios[il] > 0 {
                        let k_raw_slot =
                            self.d_idx_k_raw[qsa_slot].subslice(pos * idx_dim, idx_dim)?;
                        self.launch_matvec(&qsa.idx_k_proj, &self.d_cur, &k_raw_slot)?;
                        let total = pos + 1;
                        let n_blocks = total / kpool;
                        if total.is_multiple_of(kpool) {
                            let bidx = n_blocks - 1;
                            let b_cs = compute_rope_cs(
                                self.cfg.rope_dim,
                                bidx * kpool,
                                self.cfg.rope_freq_base,
                            );
                            self.stream.synchronize()?;
                            self.d_rope_cs.write_prefix_words(&b_cs)?;
                            self.ops_fn[OP_QSA_IDX_POOL].launch_dims(
                                Some(&self.stream),
                                LaunchDims::linear(1, 32),
                                &[
                                    self.d_idx_k_raw[qsa_slot].arg(),
                                    qsa.idx_k_norm.arg(),
                                    self.d_rope_cs.arg(),
                                    self.d_idx_k_pooled[qsa_slot].arg(),
                                    Arg::U32(u32_of(idx_dim)?),
                                    Arg::U32(u32_of(kpool)?),
                                    Arg::U32(u32_of(bidx)?),
                                    Arg::U32(u32_of(self.cfg.rope_dim)?),
                                    Arg::F32(self.cfg.rms_norm_eps),
                                ],
                            )?;
                            self.stream.synchronize()?;
                            self.d_rope_cs.write_prefix_words(&rope_cs)?;
                        }
                        let max_blocks = self.cfg.indexer_top_k / kpool;
                        if n_blocks > max_blocks {
                            let q_raw_s = self.d_idx_q_raw.subslice(0, n_idx_h * idx_dim)?;
                            self.launch_matvec(&qsa.idx_q_proj, &self.d_cur, &q_raw_s)?;
                            self.ops_fn[OP_QSA_IDX_Q_ROPE].launch_dims(
                                Some(&self.stream),
                                LaunchDims::linear(u32_of(n_idx_h)?, 32),
                                &[
                                    self.d_idx_q_raw.arg(),
                                    qsa.idx_q_norm.arg(),
                                    self.d_rope_cs.arg(),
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
                            let h_scores =
                                self.d_idx_scores
                                    .read_words_range_on(&self.stream, 0, n_blocks)?;
                            let mut ranked: Vec<(usize, f32)> =
                                h_scores.into_iter().enumerate().collect();
                            ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                            let mut keep_pos = Vec::with_capacity(self.cfg.indexer_top_k + kpool);
                            for &(b, _) in ranked.iter().take(max_blocks) {
                                for m in 0..kpool {
                                    keep_pos.push((b * kpool + m) as u32);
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

                    self.launch_matvec(&qsa.wq, &self.d_cur, &self.d_qsa_qg)?;
                    self.apply_lora_if_present(
                        lora.q.as_ref(),
                        &self.d_cur,
                        &self.d_qsa_qg,
                        hidden,
                        nh * 2 * hd,
                    )?;
                    self.launch_matvec(&qsa.wk, &self.d_cur, &self.d_qsa_k_in)?;
                    self.apply_lora_if_present(
                        lora.k.as_ref(),
                        &self.d_cur,
                        &self.d_qsa_k_in,
                        hidden,
                        nkv * hd,
                    )?;
                    self.launch_matvec(&qsa.wv, &self.d_cur, &self.d_qsa_v_in)?;
                    self.apply_lora_if_present(
                        lora.v.as_ref(),
                        &self.d_cur,
                        &self.d_qsa_v_in,
                        hidden,
                        nkv * hd,
                    )?;

                    self.ops_fn[OP_QSA_QGK_ROPE_KV].launch_dims(
                        Some(&self.stream),
                        LaunchDims::linear(u32_of(nh + nkv)?, 32),
                        &[
                            self.d_qsa_qg.arg(),
                            self.d_qsa_k_in.arg(),
                            self.d_qsa_v_in.arg(),
                            qsa.q_norm.arg(),
                            qsa.k_norm.arg(),
                            self.d_rope_cs.arg(),
                            self.d_qsa_q.arg(),
                            self.d_qsa_gate.arg(),
                            self.d_qsa_k_cache[qsa_slot].arg(),
                            self.d_qsa_v_cache[qsa_slot].arg(),
                            Arg::U32(u32_of(nh)?),
                            Arg::U32(u32_of(nkv)?),
                            Arg::U32(u32_of(hd)?),
                            Arg::U32(u32_of(self.cfg.rope_dim)?),
                            Arg::U32(u32_of(pos)?),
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
                            self.d_qsa_attn.arg(),
                            Arg::U32(u32_of(nh)?),
                            Arg::U32(u32_of(nkv)?),
                            Arg::U32(u32_of(hd)?),
                            Arg::F32(qsa_scale),
                            Arg::U32(use_sel),
                        ],
                    )?;

                    self.launch_matvec(&qsa.wo, &self.d_qsa_attn, &self.d_blk_out)?;
                    self.apply_lora_if_present(
                        lora.o.as_ref(),
                        &self.d_qsa_attn,
                        &self.d_blk_out,
                        nh * hd,
                        hidden,
                    )?;
                    qsa_slot += 1;
                }
            }

            self.run_hc_combine()?;
            self.run_hc_mix(&layer.hc_ffn, true)?;

            let moe = &layer.moe;
            let k_used = self.cfg.expert_used_count;
            let exp_ffn = self.cfg.expert_ffn_dim;
            let router_out = self.d_moe_logits.subslice(0, self.cfg.expert_count)?;
            self.launch_matvec(&moe.router, &self.d_cur, &router_out)?;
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

            let moe_x_in =
                if let (Some(hcfg), Some(signs)) = (&self.cfg.hadamard, &moe.hadamard_in_signs) {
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
                &moe.gate_exps,
                moe_x_in,
                &self.d_moe_ids,
                &self.d_moe_gate,
                k_used,
                false,
            )?;
            self.launch_moe_exps(
                &moe.up_exps,
                moe_x_in,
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

            let down_x_in =
                if let (Some(hcfg), Some(signs)) = (&self.cfg.hadamard, &moe.hadamard_down_signs) {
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
                &self.d_moe_ids,
                &self.d_moe_down_slots,
                k_used,
                true,
            )?;

            let mut has_shexp = 0_u32;
            if let (Some(gi), Some(sg), Some(su), Some(sd)) = (
                &moe.shexp_gate_inp,
                &moe.shexp_gate,
                &moe.shexp_up,
                &moe.shexp_down,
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
        }

        self.pos += 1;

        if let Some(ref mtp) = self.mtp {
            // Preserve the pre-hc_head 4-stream trunk residual `h_nextn` for blk.40 MTP.
            self.ops_fn[OP_HC_INIT].launch_dims(
                Some(&self.stream),
                LaunchDims::linear(u32_of(hc_dim)?.div_ceil(256), 256),
                &[
                    self.d_res_hc.arg(),
                    mtp.d_h_nextn.arg(),
                    Arg::U32(u32_of(hc_dim)?),
                    Arg::U32(1),
                ],
            )?;
        }

        self.run_hc_mix(&self.hc_head, false)?;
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
            Some(self.d_logits.read_on(&self.stream)?)
        } else {
            None
        };
        Ok((best[0], logits_host))
    }

    /// Execute one native `blk.40` MTP draft step conditioned on `token_id` and the
    /// saved 4-stream residual `h_nextn` at sequence position `mtp_pos`.
    ///
    /// Updates `mtp.d_h_nextn` with the MTP layer's post-MoE 4-stream residual so
    /// consecutive calls chain naturally across multi-step draft proposals.
    pub fn mtp_draft_step(&mut self, token_id: u32, mtp_pos: usize) -> Result<u32, Refusal> {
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

        let rope_cs = compute_rope_cs(self.cfg.rope_dim, mtp_pos, self.cfg.rope_freq_base);
        self.d_rope_cs.write_prefix_words(&rope_cs)?;
        self.launch_embed(token_id)?;

        let mtp = self.mtp.as_ref().ok_or_else(|| bad("missing mtp"))?;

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
                mtp.d_h_nextn.arg(),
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
        for c in 0..hc {
            let eh_c = mtp.d_eh.subslice(c * 2 * hidden, 2 * hidden)?;
            let res_c = self.d_res_hc.subslice(c * hidden, hidden)?;
            self.launch_matvec(&mtp.eh_proj, &eh_c, &res_c)?;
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
                let b_cs =
                    compute_rope_cs(self.cfg.rope_dim, bidx * kpool, self.cfg.rope_freq_base);
                self.stream.synchronize()?;
                self.d_rope_cs.write_prefix_words(&b_cs)?;
                self.ops_fn[OP_QSA_IDX_POOL].launch_dims(
                    Some(&self.stream),
                    LaunchDims::linear(1, 32),
                    &[
                        mtp.idx_k_raw.arg(),
                        mtp.qsa.idx_k_norm.arg(),
                        self.d_rope_cs.arg(),
                        mtp.idx_k_pooled.arg(),
                        Arg::U32(u32_of(idx_dim)?),
                        Arg::U32(u32_of(kpool)?),
                        Arg::U32(u32_of(bidx)?),
                        Arg::U32(u32_of(self.cfg.rope_dim)?),
                        Arg::F32(self.cfg.rms_norm_eps),
                    ],
                )?;
                self.stream.synchronize()?;
                self.d_rope_cs.write_prefix_words(&rope_cs)?;
            }
            let max_blocks = self.cfg.indexer_top_k / kpool;
            if n_blocks > max_blocks {
                let q_raw_s = self.d_idx_q_raw.subslice(0, n_idx_h * idx_dim)?;
                self.launch_matvec(&mtp.qsa.idx_q_proj, &self.d_cur, &q_raw_s)?;
                self.ops_fn[OP_QSA_IDX_Q_ROPE].launch_dims(
                    Some(&self.stream),
                    LaunchDims::linear(u32_of(n_idx_h)?, 32),
                    &[
                        self.d_idx_q_raw.arg(),
                        mtp.qsa.idx_q_norm.arg(),
                        self.d_rope_cs.arg(),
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
                for &(b, _) in ranked.iter().take(max_blocks) {
                    for m in 0..kpool {
                        keep_pos.push((b * kpool + m) as u32);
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
                self.d_rope_cs.arg(),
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
        self.ops_fn[OP_HC_INIT].launch_dims(
            Some(&self.stream),
            LaunchDims::linear(u32_of(hc_dim)?.div_ceil(256), 256),
            &[
                self.d_res_hc.arg(),
                mtp.d_h_nextn.arg(),
                Arg::U32(u32_of(hc_dim)?),
                Arg::U32(1),
            ],
        )?;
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

    /// Execute one native `blk.40` MTP draft step and also return full-vocabulary logits.
    pub fn mtp_draft_step_with_logits(
        &mut self,
        token_id: u32,
        mtp_pos: usize,
    ) -> Result<(u32, Vec<f32>), Refusal> {
        let best = self.mtp_draft_step(token_id, mtp_pos)?;
        let logits = self.d_logits.read_on(&self.stream)?;
        Ok((best, logits))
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
