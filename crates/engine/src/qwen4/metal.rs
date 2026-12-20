//! Safe-Rust Apple Silicon Metal 4 MSL inference engine for **`Qwen4-35B-A3B`**
//! and **`Thulite 35B-A3B`** (`general.architecture = "qwen4exp"`).
//!
//! Features:
//! - Zero Xcode, zero external crates, zero build scripts, pure safe Rust.
//! - Unified-memory weight buffers + zero-VRAM host `pread` PLE Engram (`blk.1`,
//!   `20.48B` params in shard 2) with optional `0700` Sovereign Engram Overlay.
//! - Unified dense & indexed 8-expert Sparse MoE `simd_sum` GEMV across all 15
//!   formats (`IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `TQ1_0` with
//!   optional `explicit-post` Hadamard, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`,
//!   `Q8_0`, `F16`, `BF16`, `F32`).
//! - Exact QSA block-pooled lightning indexer (`top_k = 2048`, `kpool = 4`),
//!   30-layer Gated DeltaNet (modulo `hk = hv % nk` + sigmoid gate), optional
//!   embedded `blk.40` native MTP, and `<1 ms` hot-swap QSA LoRA with physical
//!   buffer zeroization on drop/clear.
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
    reason = "Metal buffer offsets and dispatch grids are validated against Qwen4Config"
)]

use std::path::Path;

use crate::Refusal;
use crate::ffi::metal::{Arg, Buffer, CommandBatch, Device, Pipeline, RawDispatch};
use crate::gdn::ptq1::HadamardSignMode;
use crate::inkling2::shape;

use super::config::{Qwen4Config, Qwen4MtpSnapshot, Qwen4StateSnapshot};
use super::iq_tables::{
    IQ2S_GRID, IQ2XS_GRID, IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS, KVALUES_IQ4NL,
};
use super::msl;
use super::quant::{Qwen4QuantKind, dequant_row};
use super::split::{PleTableReader, SplitGguf};

/// Maximum tokens per batched prefill chunk (`B <= 8`).
pub const MAX_QWEN4_BATCH: usize = 8;

/// Maximum embedded `blk.40` native MTP draft tokens per speculative round.
pub const MAX_QWEN4_DRAFT: usize = 4;

/// Maximum verified tokens in one speculative trunk pass (`1 + MAX_QWEN4_DRAFT`).
const MAX_QWEN4_VERIFY: usize = 1 + MAX_QWEN4_DRAFT;

/// Stage-1 reduction blocks for `nanbeige::msl` batched finite-only Argmax.
const NB_ARGMAX_BLOCKS: usize = 256;

// Pipeline indices matching `msl::ENTRIES`.
const P_MOE_IQ2XS: usize = 0;
const P_MOE_IQ2S: usize = 1;
const P_MOE_IQ3XXS: usize = 2;
const P_MOE_IQ3S: usize = 3;
const P_MOE_IQ4XS: usize = 4;
const P_MOE_TQ1: usize = 5;
const P_MOE_Q2K: usize = 6;
const P_MOE_Q3K: usize = 7;
const P_MOE_Q4K: usize = 8;
const P_MOE_Q5K: usize = 9;
const P_MOE_Q6K: usize = 10;
const P_MOE_Q8_0: usize = 11;
const P_MOE_F16: usize = 12;
const P_MOE_BF16: usize = 13;
const P_MOE_F32: usize = 14;
const P_EMBED_IQ4NL: usize = 15;
const P_EMBED_F32: usize = 16;
const P_HC_INIT: usize = 17;
const P_HC_NORM: usize = 18;
const P_HC_SPLIT_SILU: usize = 19;
const P_HC_PRE_GATED: usize = 20;
const P_HC_POST_COMBINE: usize = 21;
const P_PLE_GATE_VAL: usize = 22;
const P_PLE_CONV_ADD: usize = 23;
const P_GDN_CONV_SILU: usize = 24;
const P_GDN_QK_L2: usize = 25;
const P_GDN_AB: usize = 26;
const P_GDN_STEP: usize = 27;
const P_GDN_NORM_SIG: usize = 28;
const P_QSA_QGK_ROPE_KV: usize = 29;
const P_QSA_IDX_POOL: usize = 30;
const P_QSA_IDX_Q_ROPE: usize = 31;
const P_QSA_IDX_SCORE: usize = 32;
const P_QSA_ATTN_GATED: usize = 33;
const P_MOE_ROUTER: usize = 34;
const P_MOE_SWIGLU: usize = 35;
const P_MOE_COMBINE: usize = 36;
const P_FWHT_MODE: usize = 37;
const P_MTP_EH_CONCAT: usize = 40;
const P_COPY_WORDS: usize = 43;
const P_Q4K_GEMM_EXACT: usize = 44;
const P_Q5K_GEMM_EXACT: usize = 45;
const P_Q6K_GEMM_EXACT: usize = 46;
const P_Q8_0_GEMM_EXACT: usize = 47;

// Shared fast-path pipelines compiled from `crate::nanbeige::msl::SOURCE`.
const NB_PIPE_NAMES: [&str; 12] = [
    "nb_q4k_gemv_f32",
    "nb_q5k_gemv_f32",
    "nb_q6k_gemv_f32",
    "nb_q8_0_gemv_f32",
    "nb_f16_gemv_f32",
    "nb_bf16_gemv_f32",
    "nb_f16_gemm_f32",
    "nb_bf16_gemm_f32",
    "nb_argmax_stage1_f32",
    "nb_argmax_stage2_f32",
    "nb_lora_project_a_f32",
    "nb_lora_project_b_add_f32",
];
const NB_GEMV_Q4K: usize = 0;
const NB_GEMV_Q5K: usize = 1;
const NB_GEMV_Q6K: usize = 2;
const NB_GEMV_Q8_0: usize = 3;
const NB_GEMV_F16: usize = 4;
const NB_GEMV_BF16: usize = 5;
const NB_GEMM_F16: usize = 6;
const NB_GEMM_BF16: usize = 7;
const NB_ARGMAX1: usize = 8;
const NB_ARGMAX2: usize = 9;
const NB_LORA_A: usize = 10;
const NB_LORA_B: usize = 11;

#[derive(Clone, Copy, PartialEq, Eq)]
enum LmHeadMode {
    None,
    LastOnly,
    All,
}

fn bad(detail: impl Into<String>) -> Refusal {
    shape("qwen4 metal", detail)
}

fn u32_of(v: usize) -> Result<u32, Refusal> {
    u32::try_from(v).map_err(|_| Refusal::Size)
}

fn pack_u32s(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn upload_bytes(dev: &Device, data: &[u8], total: &mut u64) -> Result<Buffer, Refusal> {
    let buf = dev.buffer(data.len().max(4))?;
    if !data.is_empty() {
        buf.upload(data)?;
    }
    *total = total.saturating_add(buf.bytes() as u64);
    Ok(buf)
}

fn upload_f32s(dev: &Device, xs: &[f32], total: &mut u64) -> Result<Buffer, Refusal> {
    let mut bytes = Vec::with_capacity(xs.len() * 4);
    for &v in xs {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    upload_bytes(dev, &bytes, total)
}

fn upload_f32s_into(buf: &Buffer, xs: &[f32]) -> Result<(), Refusal> {
    if xs.is_empty() {
        return Ok(());
    }
    let mut bytes = Vec::with_capacity(xs.len() * 4);
    for &v in xs {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    buf.upload_at(0, &bytes)
}

fn upload_u16s_into(buf: &Buffer, xs: &[u16]) -> Result<(), Refusal> {
    if xs.is_empty() {
        return Ok(());
    }
    let mut bytes = Vec::with_capacity(xs.len() * 2);
    for &v in xs {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    buf.upload_at(0, &bytes)
}

fn upload_u32s_into(buf: &Buffer, xs: &[u32]) -> Result<(), Refusal> {
    if xs.is_empty() {
        return Ok(());
    }
    let bytes = pack_u32s(xs);
    buf.upload_at(0, &bytes)
}

fn download_f32s_at(buf: &Buffer, elem_off: usize, count: usize) -> Result<Vec<f32>, Refusal> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let mut raw = vec![0_u8; count * 4];
    buf.download_at(elem_off * 4, &mut raw)?;
    let mut out = Vec::with_capacity(count);
    for chunk in raw.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(*chunk));
    }
    Ok(out)
}

fn download_f32s(buf: &Buffer, count: usize) -> Result<Vec<f32>, Refusal> {
    download_f32s_at(buf, 0, count)
}

fn download_u16s(buf: &Buffer, count: usize) -> Result<Vec<u16>, Refusal> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let mut raw = vec![0_u8; count * 2];
    buf.download_at(0, &mut raw)?;
    let mut out = Vec::with_capacity(count);
    for chunk in raw.as_chunks::<2>().0 {
        out.push(u16::from_le_bytes(*chunk));
    }
    Ok(out)
}

fn download_u32s(buf: &Buffer, count: usize) -> Result<Vec<u32>, Refusal> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let mut raw = vec![0_u8; count * 4];
    buf.download_at(0, &mut raw)?;
    let mut out = Vec::with_capacity(count);
    for chunk in raw.as_chunks::<4>().0 {
        out.push(u32::from_le_bytes(*chunk));
    }
    Ok(out)
}

fn alloc_buf(dev: &Device, bytes: usize, total: &mut u64) -> Result<Buffer, Refusal> {
    let buf = dev.buffer(bytes.max(4))?;
    *total = total.saturating_add(buf.bytes() as u64);
    Ok(buf)
}

fn hadamard_flags(mode: HadamardSignMode) -> u32 {
    match mode {
        HadamardSignMode::Identity => 0,
        HadamardSignMode::Explicit => 1,
        HadamardSignMode::ExplicitPost => 2,
    }
}

fn build_rope_table(rope_dim: usize, ctx_limit: usize, freq_base: f32) -> Vec<f32> {
    let half = rope_dim / 2;
    let base = f64::from(freq_base);
    let inv_freqs: Vec<f64> = (0..half)
        .map(|i| base.powf(-2.0 * (i as f64) / (rope_dim as f64)))
        .collect();
    let mut table = vec![0.0_f32; ctx_limit * rope_dim];
    for pos in 0..ctx_limit {
        let p = pos as f64;
        let row = &mut table[pos * rope_dim..(pos + 1) * rope_dim];
        for (i, &inv_freq) in inv_freqs.iter().enumerate() {
            let (sin_t, cos_t) = (p * inv_freq).sin_cos();
            row[2 * i] = cos_t as f32;
            row[2 * i + 1] = sin_t as f32;
        }
    }
    table
}

struct MetalMat {
    kind: Qwen4QuantKind,
    rows: usize,
    cols: usize,
    buf: Buffer,
    host_raw: Option<Vec<u8>>,
}

struct MetalExps {
    kind: Qwen4QuantKind,
    rows: usize,
    cols: usize,
    estride: u32,
    buf: Buffer,
}

struct MetalHc {
    norm: Buffer,
    down_inject: Option<MetalMat>,
    down: Option<MetalMat>,
    inject: Option<MetalMat>,
    up: MetalMat,
}

struct MetalPle {
    key: MetalMat,
    value: MetalMat,
    norm_key: Buffer,
    norm_query: Buffer,
    norm_conv: Buffer,
    conv1d: Buffer,
}

struct MetalGdn {
    wqkv_z: Option<MetalMat>,
    wqkv: Option<MetalMat>,
    wz: Option<MetalMat>,
    conv1d: Buffer,
    dt_bias: Buffer,
    ssm_a: Buffer,
    beta_alpha: Option<MetalMat>,
    beta: Option<MetalMat>,
    alpha: Option<MetalMat>,
    norm: Buffer,
    out: MetalMat,
}

struct MetalQsa {
    wq: MetalMat,
    wk: MetalMat,
    wv: MetalMat,
    wo: MetalMat,
    q_norm: Buffer,
    k_norm: Buffer,
    idx_q_proj: MetalMat,
    idx_k_proj: MetalMat,
    idx_q_norm: Buffer,
    idx_k_norm: Buffer,
}

enum MetalMixer {
    Gdn(MetalGdn),
    Qsa(MetalQsa),
}

struct MetalMoe {
    router: MetalMat,
    gate_exps: MetalExps,
    up_exps: MetalExps,
    down_exps: MetalExps,
    shexp_gate_inp: Option<Buffer>,
    shexp_gate: Option<MetalMat>,
    shexp_up: Option<MetalMat>,
    shexp_down: Option<MetalMat>,
    hadamard_in_signs: Option<Buffer>,
    hadamard_down_signs: Option<Buffer>,
}

struct MetalLayer {
    ple: Option<MetalPle>,
    hc_attn: MetalHc,
    mixer: MetalMixer,
    hc_ffn: MetalHc,
    moe: MetalMoe,
}

struct MetalMtp {
    layer_idx: usize,
    eh_proj: MetalMat,
    enorm: Buffer,
    hnorm: Buffer,
    hc_head: MetalHc,
    hc_attn: MetalHc,
    qsa: MetalQsa,
    hc_ffn: MetalHc,
    moe: MetalMoe,
    mtp_pos: usize,
    /// True after a direct public `mtp_draft_step` mutates uncommitted MTP KV / `d_h_nextn`.
    mtp_dirty: bool,
    k_cache: Buffer,
    v_cache: Buffer,
    idx_k_raw: Buffer,
    idx_k_pooled: Buffer,
    d_enorm: Buffer,
    d_hnorm: Buffer,
    d_eh: Buffer,
    d_h_nextn: Buffer,
    d_h_nextn_batch: Buffer,
    ckpt_ple_conv: Vec<Buffer>,
    ckpt_gdn_conv: Vec<Vec<Buffer>>,
    ckpt_gdn_state: Vec<Vec<Buffer>>,
}

struct ZeroizingMetalBuf(Buffer);

impl Drop for ZeroizingMetalBuf {
    fn drop(&mut self) {
        let _ = self.0.zero();
    }
}

struct MetalLoraPair {
    rank: usize,
    scale: f32,
    a: ZeroizingMetalBuf,
    b: ZeroizingMetalBuf,
}

#[derive(Default)]
struct MetalQsaLora {
    q: Option<MetalLoraPair>,
    k: Option<MetalLoraPair>,
    v: Option<MetalLoraPair>,
    o: Option<MetalLoraPair>,
}

struct MetalLuts {
    kvalues_iq4nl: Buffer,
    ksigns_iq2xs: Buffer,
    iq2xs_grid: Buffer,
    iq2s_grid: Buffer,
    iq3xxs_grid: Buffer,
    iq3s_grid: Buffer,
    zero_id: Buffer,
    dummy: Buffer,
}

impl MetalLuts {
    fn upload(dev: &Device, total: &mut u64) -> Result<Self, Refusal> {
        let kv_u8: Vec<u8> = KVALUES_IQ4NL.iter().map(|&v| v as u8).collect();
        let mut g2xs = Vec::with_capacity(IQ2XS_GRID.len() * 8);
        for &w in &IQ2XS_GRID {
            g2xs.extend_from_slice(&w.to_le_bytes());
        }
        let mut g2s = Vec::with_capacity(IQ2S_GRID.len() * 8);
        for &w in &IQ2S_GRID {
            g2s.extend_from_slice(&w.to_le_bytes());
        }
        let g3x = pack_u32s(&IQ3XXS_GRID);
        let g3s = pack_u32s(&IQ3S_GRID);
        let z = pack_u32s(&[0_u32; MAX_QWEN4_BATCH]);
        Ok(Self {
            kvalues_iq4nl: upload_bytes(dev, &kv_u8, total)?,
            ksigns_iq2xs: upload_bytes(dev, &KSIGNS_IQ2XS, total)?,
            iq2xs_grid: upload_bytes(dev, &g2xs, total)?,
            iq2s_grid: upload_bytes(dev, &g2s, total)?,
            iq3xxs_grid: upload_bytes(dev, &g3x, total)?,
            iq3s_grid: upload_bytes(dev, &g3s, total)?,
            zero_id: upload_bytes(dev, &z, total)?,
            dummy: alloc_buf(dev, 64, total)?,
        })
    }
}

/// Complete Apple Silicon Metal 4 MSL inference engine for `Qwen4-35B-A3B` / `Thulite 35B-A3B`.
pub struct Qwen4MetalEngine {
    dev: Device,
    cfg: Qwen4Config,
    ctx_limit: usize,
    used_bytes: u64,
    model_fingerprint: Option<[u8; 32]>,
    pipes: Vec<Pipeline>,
    nb_pipes: Vec<Pipeline>,
    luts: MetalLuts,
    ple_reader: Option<PleTableReader>,
    tok_embd: MetalMat,
    output: MetalMat,
    hc_head: MetalHc,
    layers: Vec<MetalLayer>,
    mtp: Option<MetalMtp>,
    qsa_lora: Vec<MetalQsaLora>,
    d_lora_tmp: Buffer,

    pos: usize,
    tokens_hist: Vec<u32>,
    d_ple_conv_hist: Buffer,
    d_gdn_conv_hist: Vec<Buffer>,
    d_gdn_state: Vec<Buffer>,
    d_qsa_k_cache: Vec<Buffer>,
    d_qsa_v_cache: Vec<Buffer>,
    d_idx_k_raw: Vec<Buffer>,
    d_idx_k_pooled: Vec<Buffer>,

    d_rope_table: Buffer,
    d_tok_emb: Buffer,
    d_res_hc: Buffer,
    d_xn: Buffer,
    d_hc_lo_inj: Buffer,
    d_hc_lo: Buffer,
    d_hc_inj: Buffer,
    d_hc_gate: Buffer,
    d_cur: Buffer,
    d_blk_out: Buffer,
    d_ple_emb: Buffer,
    d_ple_key: Buffer,
    d_ple_val: Buffer,
    d_ple_knorm: Buffer,
    d_ple_qnorm: Buffer,
    d_ple_gated: Buffer,
    d_ple_cnorm: Buffer,
    d_gdn_qkvz: Buffer,
    d_gdn_qkv_split: Buffer,
    d_gdn_z_split: Buffer,
    d_gdn_conv_out: Buffer,
    d_gdn_q_norm: Buffer,
    d_gdn_k_norm: Buffer,
    d_gdn_ba: Buffer,
    d_gdn_beta_raw: Buffer,
    d_gdn_alpha_raw: Buffer,
    d_gdn_beta: Buffer,
    d_gdn_decay: Buffer,
    d_gdn_y: Buffer,
    d_gdn_ynorm: Buffer,
    d_qsa_qg: Buffer,
    d_qsa_k_in: Buffer,
    d_qsa_v_in: Buffer,
    d_qsa_q: Buffer,
    d_qsa_gate: Buffer,
    d_qsa_attn: Buffer,
    d_idx_q_raw: Buffer,
    d_idx_q_norm: Buffer,
    d_idx_scores: Buffer,
    d_idx_sel: Buffer,
    d_moe_logits: Buffer,
    d_moe_ids: Buffer,
    d_moe_weights: Buffer,
    d_moe_in_rot: Buffer,
    d_moe_gate: Buffer,
    d_moe_up: Buffer,
    d_moe_mid: Buffer,
    d_moe_mid_rot: Buffer,
    d_moe_down_slots: Buffer,
    d_shexp_gate_s: Buffer,
    d_shexp_g: Buffer,
    d_shexp_u: Buffer,
    d_shexp_m: Buffer,
    d_shexp_out: Buffer,
    d_logits: Buffer,
    d_am_vals: Buffer,
    d_am_ids: Buffer,
    d_am_out_id: Buffer,
}

impl std::fmt::Debug for Qwen4MetalEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen4MetalEngine")
            .field("trunk_layers", &self.cfg.trunk_layers)
            .field("ctx_limit", &self.ctx_limit)
            .field("pos", &self.pos)
            .finish_non_exhaustive()
    }
}

fn load_mat(
    dev: &Device,
    split: &SplitGguf,
    name: &str,
    want_cols: usize,
    want_rows: usize,
    keep_host: bool,
    total: &mut u64,
) -> Result<MetalMat, Refusal> {
    let (info, raw) = split.read_tensor_bytes(name)?;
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
    let buf = upload_bytes(dev, &raw, total)?;
    Ok(MetalMat {
        kind,
        rows: want_rows,
        cols: want_cols,
        buf,
        host_raw: if keep_host { Some(raw) } else { None },
    })
}

fn load_exps(
    dev: &Device,
    split: &SplitGguf,
    name: &str,
    want_cols: usize,
    want_rows: usize,
    want_exps: usize,
    total: &mut u64,
) -> Result<MetalExps, Refusal> {
    let (info, raw) = split.read_tensor_bytes(name)?;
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
    let estride = u32_of(want_rows.checked_mul(rb).ok_or(Refusal::Size)?)?;
    let buf = upload_bytes(dev, &raw, total)?;
    Ok(MetalExps {
        kind,
        rows: want_rows,
        cols: want_cols,
        estride,
        buf,
    })
}

fn load_f32_buf(
    dev: &Device,
    split: &SplitGguf,
    name: &str,
    want_elems: usize,
    total: &mut u64,
) -> Result<Buffer, Refusal> {
    let xs = split.read_tensor_f32(name)?;
    if xs.len() != want_elems {
        return Err(bad(format!("{name} len {} != {want_elems}", xs.len())));
    }
    upload_f32s(dev, &xs, total)
}

fn moe_pipe_idx(kind: Qwen4QuantKind) -> Result<usize, Refusal> {
    match kind {
        Qwen4QuantKind::Iq2Xs => Ok(P_MOE_IQ2XS),
        Qwen4QuantKind::Iq2S => Ok(P_MOE_IQ2S),
        Qwen4QuantKind::Iq3Xxs => Ok(P_MOE_IQ3XXS),
        Qwen4QuantKind::Iq3S => Ok(P_MOE_IQ3S),
        Qwen4QuantKind::Iq4Xs => Ok(P_MOE_IQ4XS),
        Qwen4QuantKind::Tq1_0 => Ok(P_MOE_TQ1),
        Qwen4QuantKind::Q2K => Ok(P_MOE_Q2K),
        Qwen4QuantKind::Q3K => Ok(P_MOE_Q3K),
        Qwen4QuantKind::Q4K => Ok(P_MOE_Q4K),
        Qwen4QuantKind::Q5K => Ok(P_MOE_Q5K),
        Qwen4QuantKind::Q6K => Ok(P_MOE_Q6K),
        Qwen4QuantKind::Q8_0 => Ok(P_MOE_Q8_0),
        Qwen4QuantKind::F16 => Ok(P_MOE_F16),
        Qwen4QuantKind::Bf16 => Ok(P_MOE_BF16),
        Qwen4QuantKind::F32 => Ok(P_MOE_F32),
        other @ Qwen4QuantKind::Iq4Nl => {
            Err(bad(format!("unsupported Metal GEMV format {other:?}")))
        }
    }
}

impl Qwen4MetalEngine {
    /// Load a `Qwen4-35B-A3B` / `Thulite 35B-A3B` split GGUF onto Apple Silicon Metal 4 (trunk only).
    pub fn load(
        dev: Device,
        gguf_path: &Path,
        ctx_limit: usize,
        engram_overlay: Option<&Path>,
    ) -> Result<Self, Refusal> {
        Self::load_with_opts(dev, gguf_path, ctx_limit, engram_overlay, false)
    }

    /// Load onto Apple Silicon Metal 4 with optional embedded `blk.40` native MTP weights.
    pub fn load_with_opts(
        dev: Device,
        gguf_path: &Path,
        ctx_limit: usize,
        engram_overlay: Option<&Path>,
        load_mtp: bool,
    ) -> Result<Self, Refusal> {
        Self::load_inner(dev, gguf_path, ctx_limit, engram_overlay, load_mtp, false)
    }

    /// Load onto Apple Silicon Metal 4 and compute the canonical parallel-chunked
    /// split-GGUF SHA-256 fingerprint (`X-Slipstone-Base-Digest`) over the pinned fds.
    pub fn load_for_serve(
        dev: Device,
        gguf_path: &Path,
        ctx_limit: usize,
        engram_overlay: Option<&Path>,
        load_mtp: bool,
    ) -> Result<Self, Refusal> {
        Self::load_inner(dev, gguf_path, ctx_limit, engram_overlay, load_mtp, true)
    }

    fn load_inner(
        dev: Device,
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

        let lib = dev.library(msl::SOURCE, (3, 2))?;
        let mut pipes = Vec::with_capacity(msl::ENTRIES.len());
        for &name in msl::ENTRIES {
            pipes.push(lib.raw_pipeline(name)?);
        }
        let nb_lib = dev.library(crate::nanbeige::msl::SOURCE, (3, 2))?;
        let mut nb_pipes = Vec::with_capacity(NB_PIPE_NAMES.len());
        for &name in &NB_PIPE_NAMES {
            nb_pipes.push(nb_lib.raw_pipeline(name)?);
        }

        let mut total = 0_u64;
        let luts = MetalLuts::upload(&dev, &mut total)?;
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
        let emb_info = split
            .tensor("token_embd.weight")
            .ok_or_else(|| bad("missing token_embd.weight"))?;
        let emb_kind = Qwen4QuantKind::from_ggml(emb_info.tensor.ggml_type())
            .ok_or_else(|| bad("unsupported token_embd format"))?;
        let keep_emb_host = !matches!(emb_kind, Qwen4QuantKind::Iq4Nl | Qwen4QuantKind::F32);
        let tok_embd = load_mat(
            &dev,
            &split,
            "token_embd.weight",
            hidden,
            vocab,
            keep_emb_host,
            &mut total,
        )?;
        let output = load_mat(&dev, &split, out_name, hidden, vocab, false, &mut total)?;
        let hc_head = MetalHc {
            norm: load_f32_buf(&dev, &split, "output_hc_norm.weight", hc_dim, &mut total)?,
            down_inject: None,
            down: Some(load_mat(
                &dev,
                &split,
                "output_hc_down.weight",
                hc_dim,
                hc_lr,
                false,
                &mut total,
            )?),
            inject: None,
            up: load_mat(
                &dev,
                &split,
                "output_hc_up.weight",
                hc_lr,
                hc_dim,
                false,
                &mut total,
            )?,
        };

        let load_hc_block =
            |il: usize, prefix: &str, total: &mut u64| -> Result<MetalHc, Refusal> {
                let norm = load_f32_buf(
                    &dev,
                    &split,
                    &format!("blk.{il}.{prefix}_norm.weight"),
                    hc_dim,
                    total,
                )?;
                let di = format!("blk.{il}.{prefix}_down_inject.weight");
                let (down_inject, down, inject) = if split.tensor(&di).is_some() {
                    (
                        Some(load_mat(
                            &dev,
                            &split,
                            &di,
                            hc_dim,
                            hc_lr + hc,
                            false,
                            total,
                        )?),
                        None,
                        None,
                    )
                } else {
                    (
                        None,
                        Some(load_mat(
                            &dev,
                            &split,
                            &format!("blk.{il}.{prefix}_down.weight"),
                            hc_dim,
                            hc_lr,
                            false,
                            total,
                        )?),
                        Some(load_mat(
                            &dev,
                            &split,
                            &format!("blk.{il}.{prefix}_inject.weight"),
                            hc_dim,
                            hc,
                            false,
                            total,
                        )?),
                    )
                };
                let up = load_mat(
                    &dev,
                    &split,
                    &format!("blk.{il}.{prefix}_up.weight"),
                    hc_lr,
                    hc_dim,
                    false,
                    total,
                )?;
                Ok(MetalHc {
                    norm,
                    down_inject,
                    down,
                    inject,
                    up,
                })
            };

        let load_qsa_block = |il: usize, total: &mut u64| -> Result<MetalQsa, Refusal> {
            Ok(MetalQsa {
                wq: load_mat(
                    &dev,
                    &split,
                    &format!("blk.{il}.attn_q.weight"),
                    hidden,
                    nh * 2 * hd,
                    false,
                    total,
                )?,
                wk: load_mat(
                    &dev,
                    &split,
                    &format!("blk.{il}.attn_k.weight"),
                    hidden,
                    nkv * hd,
                    false,
                    total,
                )?,
                wv: load_mat(
                    &dev,
                    &split,
                    &format!("blk.{il}.attn_v.weight"),
                    hidden,
                    nkv * hd,
                    false,
                    total,
                )?,
                wo: load_mat(
                    &dev,
                    &split,
                    &format!("blk.{il}.attn_output.weight"),
                    nh * hd,
                    hidden,
                    false,
                    total,
                )?,
                q_norm: load_f32_buf(
                    &dev,
                    &split,
                    &format!("blk.{il}.attn_q_norm.weight"),
                    hd,
                    total,
                )?,
                k_norm: load_f32_buf(
                    &dev,
                    &split,
                    &format!("blk.{il}.attn_k_norm.weight"),
                    hd,
                    total,
                )?,
                idx_q_proj: load_mat(
                    &dev,
                    &split,
                    &format!("blk.{il}.indexer.q_proj.weight"),
                    hidden,
                    cfg.indexer_n_head * cfg.indexer_head_size,
                    false,
                    total,
                )?,
                idx_k_proj: load_mat(
                    &dev,
                    &split,
                    &format!("blk.{il}.indexer.k_proj.weight"),
                    hidden,
                    cfg.indexer_head_size,
                    false,
                    total,
                )?,
                idx_q_norm: load_f32_buf(
                    &dev,
                    &split,
                    &format!("blk.{il}.indexer.q_norm.weight"),
                    cfg.indexer_head_size,
                    total,
                )?,
                idx_k_norm: load_f32_buf(
                    &dev,
                    &split,
                    &format!("blk.{il}.indexer.k_norm.weight"),
                    cfg.indexer_head_size,
                    total,
                )?,
            })
        };

        let load_moe_block = |il: usize, total: &mut u64| -> Result<MetalMoe, Refusal> {
            let router = load_mat(
                &dev,
                &split,
                &format!("blk.{il}.ffn_gate_inp.weight"),
                hidden,
                cfg.expert_count,
                false,
                total,
            )?;
            let gate_exps = load_exps(
                &dev,
                &split,
                &format!("blk.{il}.ffn_gate_exps.weight"),
                hidden,
                cfg.expert_ffn_dim,
                cfg.expert_count,
                total,
            )?;
            let up_exps = load_exps(
                &dev,
                &split,
                &format!("blk.{il}.ffn_up_exps.weight"),
                hidden,
                cfg.expert_ffn_dim,
                cfg.expert_count,
                total,
            )?;
            let down_exps = load_exps(
                &dev,
                &split,
                &format!("blk.{il}.ffn_down_exps.weight"),
                cfg.expert_ffn_dim,
                hidden,
                cfg.expert_count,
                total,
            )?;
            let sh_inp = format!("blk.{il}.ffn_gate_inp_shexp.weight");
            let (shexp_gate_inp, shexp_gate, shexp_up, shexp_down) =
                if cfg.shared_expert_ffn_dim > 0 && split.tensor(&sh_inp).is_some() {
                    (
                        Some(load_f32_buf(&dev, &split, &sh_inp, hidden, total)?),
                        Some(load_mat(
                            &dev,
                            &split,
                            &format!("blk.{il}.ffn_gate_shexp.weight"),
                            hidden,
                            cfg.shared_expert_ffn_dim,
                            false,
                            total,
                        )?),
                        Some(load_mat(
                            &dev,
                            &split,
                            &format!("blk.{il}.ffn_up_shexp.weight"),
                            hidden,
                            cfg.shared_expert_ffn_dim,
                            false,
                            total,
                        )?),
                        Some(load_mat(
                            &dev,
                            &split,
                            &format!("blk.{il}.ffn_down_shexp.weight"),
                            cfg.shared_expert_ffn_dim,
                            hidden,
                            false,
                            total,
                        )?),
                    )
                } else {
                    (None, None, None, None)
                };
            let hi = format!("blk.{il}.hadamard_moe_in.signs");
            let hadamard_in_signs = if split.tensor(&hi).is_some() {
                Some(load_f32_buf(&dev, &split, &hi, hidden, total)?)
            } else {
                None
            };
            let hd_s = format!("blk.{il}.hadamard_moe_down.signs");
            let hadamard_down_signs = if split.tensor(&hd_s).is_some() {
                Some(load_f32_buf(
                    &dev,
                    &split,
                    &hd_s,
                    cfg.expert_ffn_dim,
                    total,
                )?)
            } else {
                None
            };
            Ok(MetalMoe {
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
            })
        };

        let mut layers = Vec::with_capacity(cfg.trunk_layers);
        for il in 0..cfg.trunk_layers {
            let ple = if let Some(ref pcfg) = cfg.ple
                && pcfg.layer == il
            {
                Some(MetalPle {
                    key: load_mat(
                        &dev,
                        &split,
                        &format!("blk.{il}.ple_key.weight"),
                        hidden,
                        hc_dim,
                        false,
                        &mut total,
                    )?,
                    value: load_mat(
                        &dev,
                        &split,
                        &format!("blk.{il}.ple_value.weight"),
                        hidden,
                        hidden,
                        false,
                        &mut total,
                    )?,
                    norm_key: load_f32_buf(
                        &dev,
                        &split,
                        &format!("blk.{il}.ple_norm_key.weight"),
                        hc_dim,
                        &mut total,
                    )?,
                    norm_query: load_f32_buf(
                        &dev,
                        &split,
                        &format!("blk.{il}.ple_norm_query.weight"),
                        hc_dim,
                        &mut total,
                    )?,
                    norm_conv: load_f32_buf(
                        &dev,
                        &split,
                        &format!("blk.{il}.ple_norm_conv.weight"),
                        hc_dim,
                        &mut total,
                    )?,
                    conv1d: load_f32_buf(
                        &dev,
                        &split,
                        &format!("blk.{il}.ple_conv1d.weight"),
                        pcfg.conv_kernel * hc_dim,
                        &mut total,
                    )?,
                })
            } else {
                None
            };
            let hc_attn = load_hc_block(il, "hc_attn", &mut total)?;
            let hc_ffn = load_hc_block(il, "hc_ffn", &mut total)?;
            let mixer = if cfg.is_recurrent[il] {
                let qkvz = format!("blk.{il}.attn_qkv_gate.weight");
                let (wqkv_z, wqkv, wz) = if split.tensor(&qkvz).is_some() {
                    (
                        Some(load_mat(
                            &dev,
                            &split,
                            &qkvz,
                            hidden,
                            conv_ch + cfg.ssm_inner_size,
                            false,
                            &mut total,
                        )?),
                        None,
                        None,
                    )
                } else {
                    (
                        None,
                        Some(load_mat(
                            &dev,
                            &split,
                            &format!("blk.{il}.attn_qkv.weight"),
                            hidden,
                            conv_ch,
                            false,
                            &mut total,
                        )?),
                        Some(load_mat(
                            &dev,
                            &split,
                            &format!("blk.{il}.attn_gate.weight"),
                            hidden,
                            cfg.ssm_inner_size,
                            false,
                            &mut total,
                        )?),
                    )
                };
                let ba = format!("blk.{il}.ssm_beta_alpha.weight");
                let (beta_alpha, beta, alpha) = if split.tensor(&ba).is_some() {
                    (
                        Some(load_mat(
                            &dev,
                            &split,
                            &ba,
                            hidden,
                            2 * nv,
                            false,
                            &mut total,
                        )?),
                        None,
                        None,
                    )
                } else {
                    (
                        None,
                        Some(load_mat(
                            &dev,
                            &split,
                            &format!("blk.{il}.ssm_beta.weight"),
                            hidden,
                            nv,
                            false,
                            &mut total,
                        )?),
                        Some(load_mat(
                            &dev,
                            &split,
                            &format!("blk.{il}.ssm_alpha.weight"),
                            hidden,
                            nv,
                            false,
                            &mut total,
                        )?),
                    )
                };
                MetalMixer::Gdn(MetalGdn {
                    wqkv_z,
                    wqkv,
                    wz,
                    conv1d: load_f32_buf(
                        &dev,
                        &split,
                        &format!("blk.{il}.ssm_conv1d.weight"),
                        cfg.ssm_conv_kernel * conv_ch,
                        &mut total,
                    )?,
                    dt_bias: load_f32_buf(
                        &dev,
                        &split,
                        &format!("blk.{il}.ssm_dt.bias"),
                        nv,
                        &mut total,
                    )?,
                    ssm_a: load_f32_buf(&dev, &split, &format!("blk.{il}.ssm_a"), nv, &mut total)?,
                    beta_alpha,
                    beta,
                    alpha,
                    norm: load_f32_buf(
                        &dev,
                        &split,
                        &format!("blk.{il}.ssm_norm.weight"),
                        ssm_d,
                        &mut total,
                    )?,
                    out: load_mat(
                        &dev,
                        &split,
                        &format!("blk.{il}.ssm_out.weight"),
                        cfg.ssm_inner_size,
                        hidden,
                        false,
                        &mut total,
                    )?,
                })
            } else {
                MetalMixer::Qsa(load_qsa_block(il, &mut total)?)
            };
            let moe = load_moe_block(il, &mut total)?;
            layers.push(MetalLayer {
                ple,
                hc_attn,
                mixer,
                hc_ffn,
                moe,
            });
        }

        let max_blocks = ctx_limit
            .checked_div(cfg.indexer_kpool)
            .map_or(1, |q| q + 1);

        let gdn_n = cfg.gdn_trunk_count();
        let qsa_n = cfg.qsa_trunk_count();
        let keep = cfg.ssm_conv_kernel.saturating_sub(1);
        let ple_hist_elems = cfg.ple.as_ref().map_or(1, |p| {
            p.conv_kernel.saturating_sub(1) * p.ngram_size * hc_dim
        });

        let mtp = if load_mtp && cfg.mtp_layers > 0 {
            let il = cfg.trunk_layers;
            let mut ckpt_ple_conv = Vec::with_capacity(MAX_QWEN4_DRAFT);
            let mut ckpt_gdn_conv = Vec::with_capacity(MAX_QWEN4_DRAFT);
            let mut ckpt_gdn_state = Vec::with_capacity(MAX_QWEN4_DRAFT);
            for _ in 0..MAX_QWEN4_DRAFT {
                let pc = alloc_buf(&dev, ple_hist_elems * 4, &mut total)?;
                pc.zero()?;
                ckpt_ple_conv.push(pc);
                let mut gc = Vec::with_capacity(gdn_n);
                let mut gs = Vec::with_capacity(gdn_n);
                for _ in 0..gdn_n {
                    let gcb = alloc_buf(&dev, (keep * conv_ch).max(1) * 4, &mut total)?;
                    gcb.zero()?;
                    let gsb = alloc_buf(&dev, nv * ssm_d * ssm_d * 4, &mut total)?;
                    gsb.zero()?;
                    gc.push(gcb);
                    gs.push(gsb);
                }
                ckpt_gdn_conv.push(gc);
                ckpt_gdn_state.push(gs);
            }
            Some(MetalMtp {
                layer_idx: il,
                eh_proj: load_mat(
                    &dev,
                    &split,
                    &format!("blk.{il}.nextn.eh_proj.weight"),
                    2 * hidden,
                    hidden,
                    false,
                    &mut total,
                )?,
                enorm: load_f32_buf(
                    &dev,
                    &split,
                    &format!("blk.{il}.nextn.enorm.weight"),
                    hidden,
                    &mut total,
                )?,
                hnorm: load_f32_buf(
                    &dev,
                    &split,
                    &format!("blk.{il}.nextn.hnorm.weight"),
                    hc_dim,
                    &mut total,
                )?,
                hc_head: MetalHc {
                    norm: load_f32_buf(
                        &dev,
                        &split,
                        &format!("blk.{il}.nextn.hc_head_norm.weight"),
                        hc_dim,
                        &mut total,
                    )?,
                    down_inject: None,
                    down: Some(load_mat(
                        &dev,
                        &split,
                        &format!("blk.{il}.nextn.hc_head_down.weight"),
                        hc_dim,
                        hc_lr,
                        false,
                        &mut total,
                    )?),
                    inject: None,
                    up: load_mat(
                        &dev,
                        &split,
                        &format!("blk.{il}.nextn.hc_head_up.weight"),
                        hc_lr,
                        hc_dim,
                        false,
                        &mut total,
                    )?,
                },
                hc_attn: load_hc_block(il, "hc_attn", &mut total)?,
                qsa: load_qsa_block(il, &mut total)?,
                hc_ffn: load_hc_block(il, "hc_ffn", &mut total)?,
                moe: load_moe_block(il, &mut total)?,
                mtp_pos: 0,
                mtp_dirty: false,
                k_cache: {
                    let b = alloc_buf(&dev, ctx_limit * nkv * hd * 2, &mut total)?;
                    b.zero()?;
                    b
                },
                v_cache: {
                    let b = alloc_buf(&dev, ctx_limit * nkv * hd * 2, &mut total)?;
                    b.zero()?;
                    b
                },
                idx_k_raw: {
                    let b = alloc_buf(&dev, ctx_limit * cfg.indexer_head_size * 4, &mut total)?;
                    b.zero()?;
                    b
                },
                idx_k_pooled: {
                    let b = alloc_buf(&dev, max_blocks * cfg.indexer_head_size * 4, &mut total)?;
                    b.zero()?;
                    b
                },
                d_enorm: alloc_buf(&dev, hidden * 4, &mut total)?,
                d_hnorm: alloc_buf(&dev, hc_dim * 4, &mut total)?,
                d_eh: alloc_buf(&dev, hc * 2 * hidden * 4, &mut total)?,
                d_h_nextn: {
                    let b = alloc_buf(&dev, hc_dim * 4, &mut total)?;
                    b.zero()?;
                    b
                },
                d_h_nextn_batch: alloc_buf(&dev, MAX_QWEN4_BATCH * hc_dim * 4, &mut total)?,
                ckpt_ple_conv,
                ckpt_gdn_conv,
                ckpt_gdn_state,
            })
        } else {
            None
        };

        let d_ple_conv_hist = alloc_buf(&dev, ple_hist_elems * 4, &mut total)?;
        d_ple_conv_hist.zero()?;

        let mut d_gdn_conv_hist = Vec::with_capacity(gdn_n);
        let mut d_gdn_state = Vec::with_capacity(gdn_n);
        for _ in 0..gdn_n {
            let ch = alloc_buf(&dev, (keep * conv_ch).max(1) * 4, &mut total)?;
            ch.zero()?;
            let st = alloc_buf(&dev, nv * ssm_d * ssm_d * 4, &mut total)?;
            st.zero()?;
            d_gdn_conv_hist.push(ch);
            d_gdn_state.push(st);
        }

        let mut d_qsa_k_cache = Vec::with_capacity(qsa_n);
        let mut d_qsa_v_cache = Vec::with_capacity(qsa_n);
        let mut d_idx_k_raw = Vec::with_capacity(qsa_n);
        let mut d_idx_k_pooled = Vec::with_capacity(qsa_n);
        for _ in 0..qsa_n {
            let kc = alloc_buf(&dev, ctx_limit * nkv * hd * 2, &mut total)?;
            kc.zero()?;
            let vc = alloc_buf(&dev, ctx_limit * nkv * hd * 2, &mut total)?;
            vc.zero()?;
            let ir = alloc_buf(&dev, ctx_limit * cfg.indexer_head_size * 4, &mut total)?;
            ir.zero()?;
            let ip = alloc_buf(&dev, max_blocks * cfg.indexer_head_size * 4, &mut total)?;
            ip.zero()?;
            d_qsa_k_cache.push(kc);
            d_qsa_v_cache.push(vc);
            d_idx_k_raw.push(ir);
            d_idx_k_pooled.push(ip);
        }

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
        let rope_table_host = build_rope_table(cfg.rope_dim, ctx_limit, cfg.rope_freq_base);
        let d_rope_table = upload_f32s(&dev, &rope_table_host, &mut total)?;
        let moe_logit_elems = cfg.expert_count.max(1);
        let moe_topk_elems = k_used.max(16);
        let qsa_lora = (0..qsa_n).map(|_| MetalQsaLora::default()).collect();

        let d_lora_tmp = alloc_buf(&dev, MAX_QWEN4_BATCH * 256 * 4, &mut total)?;
        let d_tok_emb = alloc_buf(&dev, MAX_QWEN4_BATCH * hidden * 4, &mut total)?;
        let d_res_hc = alloc_buf(&dev, MAX_QWEN4_BATCH * hc_dim * 4, &mut total)?;
        let d_xn = alloc_buf(&dev, MAX_QWEN4_BATCH * hc_dim * 4, &mut total)?;
        let d_hc_lo_inj = alloc_buf(&dev, MAX_QWEN4_BATCH * (hc_lr + hc) * 4, &mut total)?;
        let d_hc_lo = alloc_buf(&dev, MAX_QWEN4_BATCH * hc_lr * 4, &mut total)?;
        let d_hc_inj = alloc_buf(&dev, MAX_QWEN4_BATCH * hc * 4, &mut total)?;
        let d_hc_gate = alloc_buf(&dev, MAX_QWEN4_BATCH * hc_dim * 4, &mut total)?;
        let d_cur = alloc_buf(&dev, MAX_QWEN4_BATCH * hidden * 4, &mut total)?;
        let d_blk_out = alloc_buf(&dev, MAX_QWEN4_BATCH * hidden * 4, &mut total)?;
        let d_ple_emb = alloc_buf(&dev, MAX_QWEN4_BATCH * hidden * 4, &mut total)?;
        let d_ple_key = alloc_buf(&dev, MAX_QWEN4_BATCH * hc_dim * 4, &mut total)?;
        let d_ple_val = alloc_buf(&dev, MAX_QWEN4_BATCH * hidden * 4, &mut total)?;
        let d_ple_knorm = alloc_buf(&dev, hc_dim * 4, &mut total)?;
        let d_ple_qnorm = alloc_buf(&dev, hc_dim * 4, &mut total)?;
        let d_ple_gated = alloc_buf(&dev, hc_dim * 4, &mut total)?;
        let d_ple_cnorm = alloc_buf(&dev, hc_dim * 4, &mut total)?;
        let d_gdn_qkvz = alloc_buf(
            &dev,
            MAX_QWEN4_BATCH * (conv_ch + nv * ssm_d) * 4,
            &mut total,
        )?;
        let d_gdn_qkv_split = alloc_buf(&dev, MAX_QWEN4_BATCH * conv_ch * 4, &mut total)?;
        let d_gdn_z_split = alloc_buf(&dev, MAX_QWEN4_BATCH * nv * ssm_d * 4, &mut total)?;
        let d_gdn_conv_out = alloc_buf(&dev, conv_ch * 4, &mut total)?;
        let d_gdn_q_norm = alloc_buf(&dev, conv_ch * 4, &mut total)?;
        let d_gdn_k_norm = alloc_buf(&dev, conv_ch * 4, &mut total)?;
        let d_gdn_ba = alloc_buf(&dev, MAX_QWEN4_BATCH * 2 * nv * 4, &mut total)?;
        let d_gdn_beta_raw = alloc_buf(&dev, MAX_QWEN4_BATCH * nv * 4, &mut total)?;
        let d_gdn_alpha_raw = alloc_buf(&dev, MAX_QWEN4_BATCH * nv * 4, &mut total)?;
        let d_gdn_beta = alloc_buf(&dev, nv * 4, &mut total)?;
        let d_gdn_decay = alloc_buf(&dev, nv * 4, &mut total)?;
        let d_gdn_y = alloc_buf(&dev, nv * ssm_d * 4, &mut total)?;
        let d_gdn_ynorm = alloc_buf(&dev, MAX_QWEN4_BATCH * nv * ssm_d * 4, &mut total)?;
        let d_qsa_qg = alloc_buf(&dev, MAX_QWEN4_BATCH * nh * 2 * hd * 4, &mut total)?;
        let d_qsa_k_in = alloc_buf(&dev, MAX_QWEN4_BATCH * nkv * hd * 4, &mut total)?;
        let d_qsa_v_in = alloc_buf(&dev, MAX_QWEN4_BATCH * nkv * hd * 4, &mut total)?;
        let d_qsa_q = alloc_buf(&dev, nh * hd * 4, &mut total)?;
        let d_qsa_gate = alloc_buf(&dev, nh * hd * 4, &mut total)?;
        let d_qsa_attn = alloc_buf(&dev, MAX_QWEN4_BATCH * nh * hd * 4, &mut total)?;
        let d_idx_q_raw = alloc_buf(&dev, idx_q_elems * 4, &mut total)?;
        let d_idx_q_norm = alloc_buf(&dev, idx_q_elems * 4, &mut total)?;
        let d_idx_scores = alloc_buf(&dev, max_blocks * 4, &mut total)?;
        let d_idx_sel = alloc_buf(&dev, max_sel * 4, &mut total)?;
        let d_moe_logits = alloc_buf(&dev, MAX_QWEN4_BATCH * moe_logit_elems * 4, &mut total)?;
        let d_moe_ids = alloc_buf(&dev, MAX_QWEN4_BATCH * moe_topk_elems * 4, &mut total)?;
        let d_moe_weights = alloc_buf(&dev, MAX_QWEN4_BATCH * moe_topk_elems * 4, &mut total)?;
        let d_moe_in_rot = alloc_buf(&dev, MAX_QWEN4_BATCH * hidden * 4, &mut total)?;
        let d_moe_gate = alloc_buf(&dev, k_used * exp_ffn * 4, &mut total)?;
        let d_moe_up = alloc_buf(&dev, k_used * exp_ffn * 4, &mut total)?;
        let d_moe_mid = alloc_buf(&dev, k_used * exp_ffn * 4, &mut total)?;
        let d_moe_mid_rot = alloc_buf(&dev, k_used * exp_ffn * 4, &mut total)?;
        let d_moe_down_slots = alloc_buf(&dev, k_used * hidden * 4, &mut total)?;
        let d_shexp_gate_s = alloc_buf(&dev, MAX_QWEN4_BATCH * 4, &mut total)?;
        let d_shexp_g = alloc_buf(&dev, MAX_QWEN4_BATCH * sh_ffn * 4, &mut total)?;
        let d_shexp_u = alloc_buf(&dev, MAX_QWEN4_BATCH * sh_ffn * 4, &mut total)?;
        let d_shexp_m = alloc_buf(&dev, MAX_QWEN4_BATCH * sh_ffn * 4, &mut total)?;
        let d_shexp_out = alloc_buf(&dev, MAX_QWEN4_BATCH * hidden * 4, &mut total)?;
        let d_logits = alloc_buf(&dev, MAX_QWEN4_VERIFY * vocab * 4, &mut total)?;
        let d_am_vals = alloc_buf(&dev, MAX_QWEN4_VERIFY * NB_ARGMAX_BLOCKS * 4, &mut total)?;
        let d_am_ids = alloc_buf(&dev, MAX_QWEN4_VERIFY * NB_ARGMAX_BLOCKS * 4, &mut total)?;
        let d_am_out_id = alloc_buf(&dev, MAX_QWEN4_VERIFY * 4, &mut total)?;

        Ok(Self {
            dev,
            cfg,
            ctx_limit,
            used_bytes: total,
            model_fingerprint,
            pipes,
            nb_pipes,
            luts,
            ple_reader,
            tok_embd,
            output,
            hc_head,
            layers,
            mtp,
            qsa_lora,
            d_lora_tmp,
            pos: 0,
            tokens_hist: Vec::new(),
            d_ple_conv_hist,
            d_gdn_conv_hist,
            d_gdn_state,
            d_qsa_k_cache,
            d_qsa_v_cache,
            d_idx_k_raw,
            d_idx_k_pooled,
            d_rope_table,
            d_tok_emb,
            d_res_hc,
            d_xn,
            d_hc_lo_inj,
            d_hc_lo,
            d_hc_inj,
            d_hc_gate,
            d_cur,
            d_blk_out,
            d_ple_emb,
            d_ple_key,
            d_ple_val,
            d_ple_knorm,
            d_ple_qnorm,
            d_ple_gated,
            d_ple_cnorm,
            d_gdn_qkvz,
            d_gdn_qkv_split,
            d_gdn_z_split,
            d_gdn_conv_out,
            d_gdn_q_norm,
            d_gdn_k_norm,
            d_gdn_ba,
            d_gdn_beta_raw,
            d_gdn_alpha_raw,
            d_gdn_beta,
            d_gdn_decay,
            d_gdn_y,
            d_gdn_ynorm,
            d_qsa_qg,
            d_qsa_k_in,
            d_qsa_v_in,
            d_qsa_q,
            d_qsa_gate,
            d_qsa_attn,
            d_idx_q_raw,
            d_idx_q_norm,
            d_idx_scores,
            d_idx_sel,
            d_moe_logits,
            d_moe_ids,
            d_moe_weights,
            d_moe_in_rot,
            d_moe_gate,
            d_moe_up,
            d_moe_mid,
            d_moe_mid_rot,
            d_moe_down_slots,
            d_shexp_gate_s,
            d_shexp_g,
            d_shexp_u,
            d_shexp_m,
            d_shexp_out,
            d_logits,
            d_am_vals,
            d_am_ids,
            d_am_out_id,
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

    /// Configured context length ceiling.
    #[must_use]
    pub const fn ctx_limit(&self) -> usize {
        self.ctx_limit
    }

    /// Unified memory bytes allocated by weights & state buffers.
    #[must_use]
    pub const fn used_vram_bytes(&self) -> u64 {
        self.used_bytes
    }

    /// Whether embedded `blk.40` native MTP weights are loaded.
    #[must_use]
    pub const fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// Current sequence position.
    #[must_use]
    pub const fn pos(&self) -> usize {
        self.pos
    }

    /// Reset all recurrent, PLE conv, KV, and QSA indexer caches.
    pub fn reset(&mut self) -> Result<(), Refusal> {
        self.pos = 0;
        self.tokens_hist.clear();
        self.d_ple_conv_hist.zero()?;
        for b in &self.d_gdn_conv_hist {
            b.zero()?;
        }
        for b in &self.d_gdn_state {
            b.zero()?;
        }
        for s in 0..self.d_qsa_k_cache.len() {
            self.d_qsa_k_cache[s].zero()?;
            self.d_qsa_v_cache[s].zero()?;
            self.d_idx_k_raw[s].zero()?;
            self.d_idx_k_pooled[s].zero()?;
        }
        if let Some(ref mut mtp) = self.mtp {
            mtp.mtp_pos = 0;
            mtp.mtp_dirty = false;
            mtp.k_cache.zero()?;
            mtp.v_cache.zero()?;
            mtp.idx_k_raw.zero()?;
            mtp.idx_k_pooled.zero()?;
            mtp.d_h_nextn.zero()?;
        }
        Ok(())
    }

    /// Clear all hot-swap QSA LoRA adapters (physically zeroizing unified-memory buffers).
    pub fn clear_lora(&mut self) {
        for slot in &mut self.qsa_lora {
            *slot = MetalQsaLora::default();
        }
    }

    /// Install a hot-swap rank-`r` LoRA pair onto QSA layer `layer`.
    pub fn set_qsa_lora(
        &mut self,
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
        let mut sink = 0_u64;
        let a = ZeroizingMetalBuf(upload_f32s(&self.dev, a_host, &mut sink)?);
        let b = ZeroizingMetalBuf(upload_f32s(&self.dev, b_host, &mut sink)?);
        let pair = MetalLoraPair { rank, scale, a, b };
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

    /// Fail-closed installation of a validated `SLIPSTONE-LORA-SEAM` adapter onto QSA layers.
    pub fn install_lora_adapter(
        &mut self,
        adapter: &crate::lora::LoraAdapter,
    ) -> Result<(), Refusal> {
        use crate::lora::LoraTarget;

        let hidden = self.cfg.hidden_size;
        let q_out = self.cfg.attn_heads * 2 * self.cfg.attn_head_dim;
        let kv_out = self.cfg.attn_kv_heads * self.cfg.attn_head_dim;
        let o_in = self.cfg.attn_heads * self.cfg.attn_head_dim;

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

        let mut next: Vec<MetalQsaLora> = (0..self.qsa_lora.len())
            .map(|_| MetalQsaLora::default())
            .collect();
        let mut sink = 0_u64;
        for pair in &adapter.pairs {
            let slot = self
                .cfg
                .qsa_slot(pair.layer)
                .ok_or_else(|| bad("qsa slot"))?;
            let a = ZeroizingMetalBuf(upload_f32s(&self.dev, &pair.a, &mut sink)?);
            let b = ZeroizingMetalBuf(upload_f32s(&self.dev, &pair.b, &mut sink)?);
            let dev_pair = MetalLoraPair {
                rank: pair.rank,
                scale: pair.scale,
                a,
                b,
            };
            match pair.target {
                LoraTarget::QProj => next[slot].q = Some(dev_pair),
                LoraTarget::KProj => next[slot].k = Some(dev_pair),
                LoraTarget::VProj => next[slot].v = Some(dev_pair),
                LoraTarget::OProj => next[slot].o = Some(dev_pair),
                _ => return Err(bad("unexpected target")),
            }
        }
        self.qsa_lora = next;
        Ok(())
    }

    fn luts_for(&self, kind: Qwen4QuantKind) -> (&Buffer, &Buffer) {
        match kind {
            Qwen4QuantKind::Iq2Xs => (&self.luts.iq2xs_grid, &self.luts.ksigns_iq2xs),
            Qwen4QuantKind::Iq2S => (&self.luts.iq2s_grid, &self.luts.dummy),
            Qwen4QuantKind::Iq3Xxs => (&self.luts.iq3xxs_grid, &self.luts.ksigns_iq2xs),
            Qwen4QuantKind::Iq3S => (&self.luts.iq3s_grid, &self.luts.dummy),
            Qwen4QuantKind::Iq4Xs => (&self.luts.kvalues_iq4nl, &self.luts.dummy),
            _ => (&self.luts.dummy, &self.luts.dummy),
        }
    }

    fn enc_copy_words(
        &self,
        batch: &mut CommandBatch<'_>,
        src: &Buffer,
        dst: &Buffer,
        src_off_words: usize,
        dst_off_words: usize,
        n_words: usize,
    ) -> Result<(), Refusal> {
        if n_words == 0 {
            return Ok(());
        }
        let s_bytes = src_off_words
            .checked_add(n_words)
            .and_then(|v| v.checked_mul(4))
            .ok_or(Refusal::Size)?;
        let d_bytes = dst_off_words
            .checked_add(n_words)
            .and_then(|v| v.checked_mul(4))
            .ok_or(Refusal::Size)?;
        if s_bytes > src.bytes() || d_bytes > dst.bytes() {
            return Err(bad("enc_copy_words out of bounds"));
        }
        let params = pack_u32s(&[
            u32_of(src_off_words)?,
            u32_of(dst_off_words)?,
            u32_of(n_words)?,
        ]);
        batch.dispatch(&RawDispatch {
            pipeline: &self.pipes[P_COPY_WORDS],
            grid: [u32_of(n_words)?.div_ceil(256), 1, 1],
            block: [256, 1, 1],
            args: &[Arg::Buffer(src), Arg::Buffer(dst), Arg::Bytes(&params)],
            threadgroup_mem: &[],
        })
    }

    fn enc_matmul_batch_off(
        &self,
        batch: &mut CommandBatch<'_>,
        w: &MetalMat,
        x: &Buffer,
        x_off: usize,
        y: &Buffer,
        y_off: usize,
        b: usize,
    ) -> Result<(), Refusal> {
        if b == 0 || b > MAX_QWEN4_BATCH {
            return Err(bad(format!("invalid Metal matmul batch {b}")));
        }
        let can_use_fast = matches!(
            w.kind,
            Qwen4QuantKind::Q4K
                | Qwen4QuantKind::Q5K
                | Qwen4QuantKind::Q6K
                | Qwen4QuantKind::Q8_0
                | Qwen4QuantKind::F16
                | Qwen4QuantKind::Bf16
        ) && (b > 1
            || x_off.is_multiple_of(16)
            || matches!(
                w.kind,
                Qwen4QuantKind::Q6K
                    | Qwen4QuantKind::Q8_0
                    | Qwen4QuantKind::F16
                    | Qwen4QuantKind::Bf16
            ));
        if can_use_fast {
            let groups = w.rows.div_ceil(4);
            let params = pack_u32s(&[u32_of(w.rows)?, u32_of(w.cols)?, u32_of(b)?]);
            let pipeline = if b == 1 {
                let nb_idx = match w.kind {
                    Qwen4QuantKind::Q4K => NB_GEMV_Q4K,
                    Qwen4QuantKind::Q5K => NB_GEMV_Q5K,
                    Qwen4QuantKind::Q6K => NB_GEMV_Q6K,
                    Qwen4QuantKind::Q8_0 => NB_GEMV_Q8_0,
                    Qwen4QuantKind::F16 => NB_GEMV_F16,
                    _ => NB_GEMV_BF16,
                };
                &self.nb_pipes[nb_idx]
            } else {
                match w.kind {
                    Qwen4QuantKind::Q4K => &self.pipes[P_Q4K_GEMM_EXACT],
                    Qwen4QuantKind::Q5K => &self.pipes[P_Q5K_GEMM_EXACT],
                    Qwen4QuantKind::Q6K => &self.pipes[P_Q6K_GEMM_EXACT],
                    Qwen4QuantKind::Q8_0 => &self.pipes[P_Q8_0_GEMM_EXACT],
                    Qwen4QuantKind::F16 => &self.nb_pipes[NB_GEMM_F16],
                    _ => &self.nb_pipes[NB_GEMM_BF16],
                }
            };
            return batch.dispatch(&RawDispatch {
                pipeline,
                grid: [u32_of(groups)?, 1, 1],
                block: [128, 1, 1],
                args: &[
                    Arg::Buffer(&w.buf),
                    Arg::BufferOffset(x, x_off),
                    Arg::BufferOffset(y, y_off),
                    Arg::Bytes(&params),
                ],
                threadgroup_mem: &[],
            });
        }
        let p_idx = moe_pipe_idx(w.kind)?;
        let (la, lb) = self.luts_for(w.kind);
        let params = pack_u32s(&[u32_of(w.rows)?, u32_of(w.cols)?, 0, u32::from(b > 1)]);
        batch.dispatch(&RawDispatch {
            pipeline: &self.pipes[p_idx],
            grid: [u32_of(w.rows)?, u32_of(b)?, 1],
            block: [32, 1, 1],
            args: &[
                Arg::Buffer(&w.buf),
                Arg::BufferOffset(x, x_off),
                Arg::Buffer(&self.luts.zero_id),
                Arg::BufferOffset(y, y_off),
                Arg::Buffer(la),
                Arg::Buffer(lb),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    fn enc_matvec_off(
        &self,
        batch: &mut CommandBatch<'_>,
        w: &MetalMat,
        x: &Buffer,
        x_off: usize,
        y: &Buffer,
        y_off: usize,
    ) -> Result<(), Refusal> {
        self.enc_matmul_batch_off(batch, w, x, x_off, y, y_off, 1)
    }

    fn enc_matvec(
        &self,
        batch: &mut CommandBatch<'_>,
        w: &MetalMat,
        x: &Buffer,
        y: &Buffer,
    ) -> Result<(), Refusal> {
        self.enc_matmul_batch_off(batch, w, x, 0, y, 0, 1)
    }

    fn enc_matmul_batch(
        &self,
        batch: &mut CommandBatch<'_>,
        w: &MetalMat,
        x: &Buffer,
        y: &Buffer,
        b: usize,
    ) -> Result<(), Refusal> {
        self.enc_matmul_batch_off(batch, w, x, 0, y, 0, b)
    }

    fn enc_moe_exps_off(
        &self,
        batch: &mut CommandBatch<'_>,
        exps: &MetalExps,
        x: &Buffer,
        x_off: usize,
        ids: &Buffer,
        ids_off: usize,
        out: &Buffer,
        out_off: usize,
        top_k: usize,
        is_down: bool,
    ) -> Result<(), Refusal> {
        let p_idx = moe_pipe_idx(exps.kind)?;
        let (la, lb) = self.luts_for(exps.kind);
        let params = pack_u32s(&[
            u32_of(exps.rows)?,
            u32_of(exps.cols)?,
            exps.estride,
            u32::from(is_down),
        ]);
        batch.dispatch(&RawDispatch {
            pipeline: &self.pipes[p_idx],
            grid: [u32_of(exps.rows)?, u32_of(top_k)?, 1],
            block: [32, 1, 1],
            args: &[
                Arg::Buffer(&exps.buf),
                Arg::BufferOffset(x, x_off),
                Arg::BufferOffset(ids, ids_off),
                Arg::BufferOffset(out, out_off),
                Arg::Buffer(la),
                Arg::Buffer(lb),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    fn enc_lora_batch(
        &self,
        batch: &mut CommandBatch<'_>,
        pair: Option<&MetalLoraPair>,
        x: &Buffer,
        y: &Buffer,
        in_dim: usize,
        out_dim: usize,
        b: usize,
    ) -> Result<(), Refusal> {
        let Some(p) = pair else {
            return Ok(());
        };
        let params = pack_u32s(&[
            u32_of(b)?,
            u32_of(in_dim)?,
            u32_of(out_dim)?,
            u32_of(p.rank)?,
            p.scale.to_bits(),
        ]);
        batch.dispatch(&RawDispatch {
            pipeline: &self.nb_pipes[NB_LORA_A],
            grid: [u32_of(p.rank)?, u32_of(b)?, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(x),
                Arg::Buffer(&p.a.0),
                Arg::Buffer(&self.d_lora_tmp),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })?;
        batch.dispatch(&RawDispatch {
            pipeline: &self.nb_pipes[NB_LORA_B],
            grid: [u32_of(out_dim)?.div_ceil(256), u32_of(b)?, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(&self.d_lora_tmp),
                Arg::Buffer(&p.b.0),
                Arg::Buffer(y),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    fn prepare_host_embed_batch(&self, token_ids: &[u32]) -> Result<(), Refusal> {
        if matches!(
            self.tok_embd.kind,
            Qwen4QuantKind::Iq4Nl | Qwen4QuantKind::F32
        ) {
            return Ok(());
        }
        let hidden = self.cfg.hidden_size;
        let vocab = self.cfg.vocab_size;
        let raw = self
            .tok_embd
            .host_raw
            .as_ref()
            .ok_or_else(|| bad("missing host embedding copy"))?;
        let rb = self
            .tok_embd
            .kind
            .row_bytes(hidden)
            .ok_or_else(|| bad("bad emb row bytes"))?;
        let mut all = vec![0.0_f32; token_ids.len() * hidden];
        for (b, &token_id) in token_ids.iter().enumerate() {
            let tid = if (token_id as usize) < vocab {
                token_id as usize
            } else {
                0
            };
            dequant_row(
                self.tok_embd.kind,
                &raw[tid * rb..(tid + 1) * rb],
                hidden,
                &mut all[b * hidden..(b + 1) * hidden],
            )?;
        }
        upload_f32s_into(&self.d_tok_emb, &all)
    }

    fn enc_embed_batch(
        &self,
        batch: &mut CommandBatch<'_>,
        token_ids: &[u32],
    ) -> Result<(), Refusal> {
        let hidden = self.cfg.hidden_size;
        let vocab = self.cfg.vocab_size;
        match self.tok_embd.kind {
            Qwen4QuantKind::Iq4Nl => {
                for (b, &token_id) in token_ids.iter().enumerate() {
                    let params = pack_u32s(&[u32_of(vocab)?, u32_of(hidden)?, token_id]);
                    batch.dispatch(&RawDispatch {
                        pipeline: &self.pipes[P_EMBED_IQ4NL],
                        grid: [u32_of(hidden)?.div_ceil(256), 1, 1],
                        block: [256, 1, 1],
                        args: &[
                            Arg::Buffer(&self.tok_embd.buf),
                            Arg::BufferOffset(&self.d_tok_emb, b * hidden * 4),
                            Arg::Buffer(&self.luts.kvalues_iq4nl),
                            Arg::Bytes(&params),
                        ],
                        threadgroup_mem: &[],
                    })?;
                }
                Ok(())
            }
            Qwen4QuantKind::F32 => {
                for (b, &token_id) in token_ids.iter().enumerate() {
                    let params = pack_u32s(&[u32_of(vocab)?, u32_of(hidden)?, token_id]);
                    batch.dispatch(&RawDispatch {
                        pipeline: &self.pipes[P_EMBED_F32],
                        grid: [u32_of(hidden)?.div_ceil(256), 1, 1],
                        block: [256, 1, 1],
                        args: &[
                            Arg::Buffer(&self.tok_embd.buf),
                            Arg::BufferOffset(&self.d_tok_emb, b * hidden * 4),
                            Arg::Bytes(&params),
                        ],
                        threadgroup_mem: &[],
                    })?;
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn enc_hc_mix_batch(
        &self,
        batch: &mut CommandBatch<'_>,
        hc_w: &MetalHc,
        with_inject: bool,
        n_tok: usize,
        res_src: &Buffer,
        res_off: usize,
    ) -> Result<(), Refusal> {
        let hidden = self.cfg.hidden_size;
        let hc = self.cfg.hc_mult;
        let hc_dim = self.cfg.hc_dim();
        let lr = self.cfg.hc_low_rank;
        let hidden_u32 = u32_of(hidden)?;
        let hc_u32 = u32_of(hc)?;
        let lr_u32 = u32_of(lr)?;
        let inv_hc = 1.0_f32 / (hc as f32);

        let p_norm = pack_u32s(&[hidden_u32, hc_u32, self.cfg.rms_norm_eps.to_bits()]);
        for b in 0..n_tok {
            batch.dispatch(&RawDispatch {
                pipeline: &self.pipes[P_HC_NORM],
                grid: [hc_u32, 1, 1],
                block: [256, 1, 1],
                args: &[
                    Arg::BufferOffset(res_src, res_off + b * hc_dim * 4),
                    Arg::Buffer(&hc_w.norm),
                    Arg::BufferOffset(&self.d_xn, b * hc_dim * 4),
                    Arg::Bytes(&p_norm),
                ],
                threadgroup_mem: &[],
            })?;
        }

        if let Some(ref di) = hc_w.down_inject {
            self.enc_matmul_batch(batch, di, &self.d_xn, &self.d_hc_lo_inj, n_tok)?;
            let p_sp = pack_u32s(&[lr_u32, hc_u32, inv_hc.to_bits()]);
            let row_w = lr + hc;
            for b in 0..n_tok {
                batch.dispatch(&RawDispatch {
                    pipeline: &self.pipes[P_HC_SPLIT_SILU],
                    grid: [(lr_u32 + hc_u32).div_ceil(256), 1, 1],
                    block: [256, 1, 1],
                    args: &[
                        Arg::BufferOffset(&self.d_hc_lo_inj, b * row_w * 4),
                        Arg::BufferOffset(&self.d_hc_lo, b * lr * 4),
                        Arg::BufferOffset(&self.d_hc_inj, b * hc * 4),
                        Arg::Bytes(&p_sp),
                    ],
                    threadgroup_mem: &[],
                })?;
            }
        } else if let Some(ref down) = hc_w.down {
            self.enc_matmul_batch(batch, down, &self.d_xn, &self.d_hc_lo_inj, n_tok)?;
            let p_sp = pack_u32s(&[lr_u32, 0, inv_hc.to_bits()]);
            for b in 0..n_tok {
                batch.dispatch(&RawDispatch {
                    pipeline: &self.pipes[P_HC_SPLIT_SILU],
                    grid: [lr_u32.div_ceil(256), 1, 1],
                    block: [256, 1, 1],
                    args: &[
                        Arg::BufferOffset(&self.d_hc_lo_inj, b * lr * 4),
                        Arg::BufferOffset(&self.d_hc_lo, b * lr * 4),
                        Arg::Buffer(&self.d_hc_inj),
                        Arg::Bytes(&p_sp),
                    ],
                    threadgroup_mem: &[],
                })?;
            }
            if with_inject && let Some(ref inj) = hc_w.inject {
                self.enc_matmul_batch(batch, inj, &self.d_xn, &self.d_hc_inj, n_tok)?;
                let p_sp2 = pack_u32s(&[0, hc_u32, inv_hc.to_bits()]);
                for b in 0..n_tok {
                    batch.dispatch(&RawDispatch {
                        pipeline: &self.pipes[P_HC_SPLIT_SILU],
                        grid: [hc_u32.div_ceil(256), 1, 1],
                        block: [256, 1, 1],
                        args: &[
                            Arg::BufferOffset(&self.d_hc_inj, b * hc * 4),
                            Arg::Buffer(&self.d_hc_lo),
                            Arg::BufferOffset(&self.d_hc_inj, b * hc * 4),
                            Arg::Bytes(&p_sp2),
                        ],
                        threadgroup_mem: &[],
                    })?;
                }
            }
        }

        self.enc_matmul_batch(batch, &hc_w.up, &self.d_hc_lo, &self.d_hc_gate, n_tok)?;
        let p_pre = pack_u32s(&[hidden_u32, hc_u32, inv_hc.to_bits()]);
        for b in 0..n_tok {
            batch.dispatch(&RawDispatch {
                pipeline: &self.pipes[P_HC_PRE_GATED],
                grid: [hidden_u32.div_ceil(256), 1, 1],
                block: [256, 1, 1],
                args: &[
                    Arg::BufferOffset(&self.d_xn, b * hc_dim * 4),
                    Arg::BufferOffset(&self.d_hc_gate, b * hc_dim * 4),
                    Arg::BufferOffset(&self.d_cur, b * hidden * 4),
                    Arg::Bytes(&p_pre),
                ],
                threadgroup_mem: &[],
            })?;
        }
        Ok(())
    }

    fn enc_hc_mix(
        &self,
        batch: &mut CommandBatch<'_>,
        hc_w: &MetalHc,
        with_inject: bool,
    ) -> Result<(), Refusal> {
        self.enc_hc_mix_batch(batch, hc_w, with_inject, 1, &self.d_res_hc, 0)
    }

    fn enc_hc_combine_batch(
        &self,
        batch: &mut CommandBatch<'_>,
        n_tok: usize,
    ) -> Result<(), Refusal> {
        let hidden = self.cfg.hidden_size;
        let hc = self.cfg.hc_mult;
        let hc_dim = self.cfg.hc_dim();
        let hidden_u32 = u32_of(hidden)?;
        let hc_u32 = u32_of(hc)?;
        let p_post = pack_u32s(&[hidden_u32, hc_u32]);
        for b in 0..n_tok {
            batch.dispatch(&RawDispatch {
                pipeline: &self.pipes[P_HC_POST_COMBINE],
                grid: [hidden_u32.div_ceil(256), hc_u32, 1],
                block: [256, 1, 1],
                args: &[
                    Arg::BufferOffset(&self.d_res_hc, b * hc_dim * 4),
                    Arg::BufferOffset(&self.d_blk_out, b * hidden * 4),
                    Arg::BufferOffset(&self.d_hc_inj, b * hc * 4),
                    Arg::Bytes(&p_post),
                ],
                threadgroup_mem: &[],
            })?;
        }
        Ok(())
    }

    fn enc_hc_combine(&self, batch: &mut CommandBatch<'_>) -> Result<(), Refusal> {
        self.enc_hc_combine_batch(batch, 1)
    }

    fn enc_moe_batch(
        &self,
        batch: &mut CommandBatch<'_>,
        moe: &MetalMoe,
        n_tok: usize,
    ) -> Result<(), Refusal> {
        let hidden = self.cfg.hidden_size;
        let k_used = self.cfg.expert_used_count;
        let exp_ffn = self.cfg.expert_ffn_dim;
        let n_exp = self.cfg.expert_count;

        self.enc_matmul_batch(batch, &moe.router, &self.d_cur, &self.d_moe_logits, n_tok)?;
        let p_rt = pack_u32s(&[u32_of(n_exp)?, u32_of(k_used)?]);
        for b in 0..n_tok {
            batch.dispatch(&RawDispatch {
                pipeline: &self.pipes[P_MOE_ROUTER],
                grid: [1, 1, 1],
                block: [1, 1, 1],
                args: &[
                    Arg::BufferOffset(&self.d_moe_logits, b * n_exp * 4),
                    Arg::BufferOffset(&self.d_moe_ids, b * k_used * 4),
                    Arg::BufferOffset(&self.d_moe_weights, b * k_used * 4),
                    Arg::Bytes(&p_rt),
                ],
                threadgroup_mem: &[],
            })?;
        }

        let has_in_rot =
            if let (Some(hcfg), Some(signs)) = (&self.cfg.hadamard, &moe.hadamard_in_signs) {
                let blk = hcfg.block_size.min(hidden);
                let pf = pack_u32s(&[
                    u32_of(hidden)?,
                    u32_of(n_tok)?,
                    u32_of(blk)?,
                    hadamard_flags(hcfg.sign_mode),
                ]);
                batch.dispatch(&RawDispatch {
                    pipeline: &self.pipes[P_FWHT_MODE],
                    grid: [u32_of(hidden / blk)?, u32_of(n_tok)?, 1],
                    block: [u32_of(blk / 2)?, 1, 1],
                    args: &[
                        Arg::Buffer(&self.d_cur),
                        Arg::Buffer(signs),
                        Arg::Buffer(&self.d_moe_in_rot),
                        Arg::Bytes(&pf),
                    ],
                    threadgroup_mem: &[],
                })?;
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
            let p_dot = pack_u32s(&[1, u32_of(hidden)?, 0, u32::from(n_tok > 1)]);
            batch.dispatch(&RawDispatch {
                pipeline: &self.pipes[P_MOE_F32],
                grid: [1, u32_of(n_tok)?, 1],
                block: [32, 1, 1],
                args: &[
                    Arg::Buffer(gi),
                    Arg::Buffer(&self.d_cur),
                    Arg::Buffer(&self.luts.zero_id),
                    Arg::Buffer(&self.d_shexp_gate_s),
                    Arg::Buffer(&self.luts.dummy),
                    Arg::Buffer(&self.luts.dummy),
                    Arg::Bytes(&p_dot),
                ],
                threadgroup_mem: &[],
            })?;
            self.enc_matmul_batch(batch, sg, &self.d_cur, &self.d_shexp_g, n_tok)?;
            self.enc_matmul_batch(batch, su, &self.d_cur, &self.d_shexp_u, n_tok)?;
            let sh_n = u32_of(n_tok * self.cfg.shared_expert_ffn_dim)?;
            batch.dispatch(&RawDispatch {
                pipeline: &self.pipes[P_MOE_SWIGLU],
                grid: [sh_n.div_ceil(256), 1, 1],
                block: [256, 1, 1],
                args: &[
                    Arg::Buffer(&self.d_shexp_g),
                    Arg::Buffer(&self.d_shexp_u),
                    Arg::Buffer(&self.d_shexp_m),
                    Arg::U32(sh_n),
                ],
                threadgroup_mem: &[],
            })?;
            self.enc_matmul_batch(batch, sd, &self.d_shexp_m, &self.d_shexp_out, n_tok)?;
        }

        let w_scale = if self.cfg.expert_weights_scale > 0.0 {
            self.cfg.expert_weights_scale
        } else {
            1.0
        };
        let p_cb = pack_u32s(&[
            u32_of(hidden)?,
            u32_of(k_used)?,
            has_shexp,
            w_scale.to_bits(),
        ]);
        let mid_n = u32_of(k_used * exp_ffn)?;
        let moe_x_buf = if has_in_rot {
            &self.d_moe_in_rot
        } else {
            &self.d_cur
        };

        for b in 0..n_tok {
            let x_off = b * hidden * 4;
            let ids_off = b * k_used * 4;
            self.enc_moe_exps_off(
                batch,
                &moe.gate_exps,
                moe_x_buf,
                x_off,
                &self.d_moe_ids,
                ids_off,
                &self.d_moe_gate,
                0,
                k_used,
                false,
            )?;
            self.enc_moe_exps_off(
                batch,
                &moe.up_exps,
                moe_x_buf,
                x_off,
                &self.d_moe_ids,
                ids_off,
                &self.d_moe_up,
                0,
                k_used,
                false,
            )?;
            batch.dispatch(&RawDispatch {
                pipeline: &self.pipes[P_MOE_SWIGLU],
                grid: [mid_n.div_ceil(256), 1, 1],
                block: [256, 1, 1],
                args: &[
                    Arg::Buffer(&self.d_moe_gate),
                    Arg::Buffer(&self.d_moe_up),
                    Arg::Buffer(&self.d_moe_mid),
                    Arg::U32(mid_n),
                ],
                threadgroup_mem: &[],
            })?;

            let down_x =
                if let (Some(hcfg), Some(signs)) = (&self.cfg.hadamard, &moe.hadamard_down_signs) {
                    let blk = if exp_ffn == 512 {
                        512
                    } else {
                        hcfg.block_size.min(exp_ffn)
                    };
                    let pf = pack_u32s(&[
                        u32_of(exp_ffn)?,
                        u32_of(k_used)?,
                        u32_of(blk)?,
                        hadamard_flags(hcfg.sign_mode),
                    ]);
                    batch.dispatch(&RawDispatch {
                        pipeline: &self.pipes[P_FWHT_MODE],
                        grid: [u32_of(exp_ffn / blk)?, u32_of(k_used)?, 1],
                        block: [u32_of(blk / 2)?, 1, 1],
                        args: &[
                            Arg::Buffer(&self.d_moe_mid),
                            Arg::Buffer(signs),
                            Arg::Buffer(&self.d_moe_mid_rot),
                            Arg::Bytes(&pf),
                        ],
                        threadgroup_mem: &[],
                    })?;
                    &self.d_moe_mid_rot
                } else {
                    &self.d_moe_mid
                };

            self.enc_moe_exps_off(
                batch,
                &moe.down_exps,
                down_x,
                0,
                &self.d_moe_ids,
                ids_off,
                &self.d_moe_down_slots,
                0,
                k_used,
                true,
            )?;
            batch.dispatch(&RawDispatch {
                pipeline: &self.pipes[P_MOE_COMBINE],
                grid: [u32_of(hidden)?.div_ceil(256), 1, 1],
                block: [256, 1, 1],
                args: &[
                    Arg::Buffer(&self.d_moe_down_slots),
                    Arg::BufferOffset(&self.d_moe_weights, ids_off),
                    Arg::BufferOffset(&self.d_shexp_out, b * hidden * 4),
                    Arg::BufferOffset(&self.d_shexp_gate_s, b * 4),
                    Arg::BufferOffset(&self.d_blk_out, b * hidden * 4),
                    Arg::Bytes(&p_cb),
                ],
                threadgroup_mem: &[],
            })?;
        }
        Ok(())
    }

    fn enc_argmax_batch(&self, batch: &mut CommandBatch<'_>, n_tok: usize) -> Result<(), Refusal> {
        let params = pack_u32s(&[
            u32_of(self.cfg.vocab_size)?,
            u32_of(NB_ARGMAX_BLOCKS)?,
            u32_of(n_tok)?,
        ]);
        batch.dispatch(&RawDispatch {
            pipeline: &self.nb_pipes[NB_ARGMAX1],
            grid: [u32_of(NB_ARGMAX_BLOCKS)?, u32_of(n_tok)?, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(&self.d_logits),
                Arg::Buffer(&self.d_am_vals),
                Arg::Buffer(&self.d_am_ids),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })?;
        batch.dispatch(&RawDispatch {
            pipeline: &self.nb_pipes[NB_ARGMAX2],
            grid: [1, u32_of(n_tok)?, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(&self.d_am_vals),
                Arg::Buffer(&self.d_am_ids),
                Arg::Buffer(&self.d_am_out_id),
                Arg::Bytes(&params),
            ],
            threadgroup_mem: &[],
        })
    }

    fn step_batch_inner(
        &mut self,
        token_ids: &[u32],
        lm_mode: LmHeadMode,
        need_logits: bool,
        save_ckpts: bool,
    ) -> Result<(Vec<u32>, Option<Vec<f32>>), Refusal> {
        let n_tok = token_ids.len();
        if n_tok == 0 || n_tok > MAX_QWEN4_BATCH {
            return Err(bad(format!("invalid batch size {n_tok}")));
        }
        if lm_mode == LmHeadMode::All && n_tok > MAX_QWEN4_VERIFY {
            return Err(bad(format!(
                "LmHeadMode::All batch {n_tok} > MAX_QWEN4_VERIFY {MAX_QWEN4_VERIFY}"
            )));
        }
        if save_ckpts && (self.mtp.is_none() || n_tok.saturating_sub(1) > MAX_QWEN4_DRAFT) {
            return Err(bad("invalid checkpoint request for speculative verify"));
        }
        let end_pos = self.pos.checked_add(n_tok).ok_or(Refusal::Size)?;
        if end_pos > self.ctx_limit {
            return Err(bad(format!(
                "context full: pos={} + batch={n_tok} > ctx_limit={}",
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
        let rope_dim = self.cfg.rope_dim;
        let n_ckpts = if save_ckpts {
            n_tok.saturating_sub(1)
        } else {
            0
        };

        if let (Some(ple_cfg), Some(ple_reader)) = (&self.cfg.ple, &self.ple_reader) {
            let n_prev = ple_cfg.ngram_size - 1;
            let ple_w = ple_cfg.n_heads * ple_cfg.ple_dim;
            let mut host_emb = vec![0.0_f32; n_tok * ple_w];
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
            upload_f32s_into(&self.d_ple_emb, &host_emb)?;
        } else {
            self.tokens_hist.extend_from_slice(token_ids);
        }

        self.prepare_host_embed_batch(token_ids)?;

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

        let mut batch = self.dev.batch()?;
        self.enc_embed_batch(&mut batch, token_ids)?;
        let p_hci = pack_u32s(&[u32_of(hidden)?, u32_of(hc)?]);
        for b in 0..n_tok {
            batch.dispatch(&RawDispatch {
                pipeline: &self.pipes[P_HC_INIT],
                grid: [u32_of(hc_dim)?.div_ceil(256), 1, 1],
                block: [256, 1, 1],
                args: &[
                    Arg::BufferOffset(&self.d_tok_emb, b * hidden * 4),
                    Arg::BufferOffset(&self.d_res_hc, b * hc_dim * 4),
                    Arg::Bytes(&p_hci),
                ],
                threadgroup_mem: &[],
            })?;
        }

        let mut gdn_slot = 0_usize;
        let mut qsa_slot = 0_usize;

        for il in 0..self.cfg.trunk_layers {
            let layer = &self.layers[il];

            if let (Some(ple_w), Some(ple_cfg)) = (&layer.ple, &self.cfg.ple) {
                self.enc_matmul_batch(
                    &mut batch,
                    &ple_w.key,
                    &self.d_ple_emb,
                    &self.d_ple_key,
                    n_tok,
                )?;
                self.enc_matmul_batch(
                    &mut batch,
                    &ple_w.value,
                    &self.d_ple_emb,
                    &self.d_ple_val,
                    n_tok,
                )?;
                let p_gn = pack_u32s(&[
                    u32_of(hidden)?,
                    u32_of(hc)?,
                    self.cfg.rms_norm_eps.to_bits(),
                ]);
                let p_pg = pack_u32s(&[u32_of(hidden)?, u32_of(hc)?]);
                let p_pc = pack_u32s(&[
                    u32_of(hc_dim)?,
                    u32_of(ple_cfg.conv_kernel)?,
                    u32_of(ple_cfg.ngram_size)?,
                ]);
                for b in 0..n_tok {
                    batch.dispatch(&RawDispatch {
                        pipeline: &self.pipes[P_HC_NORM],
                        grid: [u32_of(hc)?, 1, 1],
                        block: [256, 1, 1],
                        args: &[
                            Arg::BufferOffset(&self.d_ple_key, b * hc_dim * 4),
                            Arg::Buffer(&ple_w.norm_key),
                            Arg::Buffer(&self.d_ple_knorm),
                            Arg::Bytes(&p_gn),
                        ],
                        threadgroup_mem: &[],
                    })?;
                    batch.dispatch(&RawDispatch {
                        pipeline: &self.pipes[P_HC_NORM],
                        grid: [u32_of(hc)?, 1, 1],
                        block: [256, 1, 1],
                        args: &[
                            Arg::BufferOffset(&self.d_res_hc, b * hc_dim * 4),
                            Arg::Buffer(&ple_w.norm_query),
                            Arg::Buffer(&self.d_ple_qnorm),
                            Arg::Bytes(&p_gn),
                        ],
                        threadgroup_mem: &[],
                    })?;
                    batch.dispatch(&RawDispatch {
                        pipeline: &self.pipes[P_PLE_GATE_VAL],
                        grid: [u32_of(hc)?, 1, 1],
                        block: [256, 1, 1],
                        args: &[
                            Arg::Buffer(&self.d_ple_knorm),
                            Arg::Buffer(&self.d_ple_qnorm),
                            Arg::BufferOffset(&self.d_ple_val, b * hidden * 4),
                            Arg::Buffer(&self.d_ple_gated),
                            Arg::Bytes(&p_pg),
                        ],
                        threadgroup_mem: &[],
                    })?;
                    batch.dispatch(&RawDispatch {
                        pipeline: &self.pipes[P_HC_NORM],
                        grid: [u32_of(hc)?, 1, 1],
                        block: [256, 1, 1],
                        args: &[
                            Arg::Buffer(&self.d_ple_gated),
                            Arg::Buffer(&ple_w.norm_conv),
                            Arg::Buffer(&self.d_ple_cnorm),
                            Arg::Bytes(&p_gn),
                        ],
                        threadgroup_mem: &[],
                    })?;
                    batch.dispatch(&RawDispatch {
                        pipeline: &self.pipes[P_PLE_CONV_ADD],
                        grid: [u32_of(hc_dim)?.div_ceil(256), 1, 1],
                        block: [256, 1, 1],
                        args: &[
                            Arg::Buffer(&self.d_ple_cnorm),
                            Arg::Buffer(&self.d_ple_conv_hist),
                            Arg::Buffer(&ple_w.conv1d),
                            Arg::Buffer(&self.d_ple_gated),
                            Arg::BufferOffset(&self.d_res_hc, b * hc_dim * 4),
                            Arg::Bytes(&p_pc),
                        ],
                        threadgroup_mem: &[],
                    })?;
                    if b < n_ckpts
                        && let Some(ref mtp) = self.mtp
                    {
                        let ple_elems =
                            (ple_cfg.conv_kernel.saturating_sub(1)) * ple_cfg.ngram_size * hc_dim;
                        self.enc_copy_words(
                            &mut batch,
                            &self.d_ple_conv_hist,
                            &mtp.ckpt_ple_conv[b],
                            0,
                            0,
                            ple_elems,
                        )?;
                    }
                }
            }

            self.enc_hc_mix_batch(&mut batch, &layer.hc_attn, true, n_tok, &self.d_res_hc, 0)?;

            match &layer.mixer {
                MetalMixer::Gdn(gdn) => {
                    let fused_qkvz = if let Some(ref wqkvz) = gdn.wqkv_z {
                        self.enc_matmul_batch(
                            &mut batch,
                            wqkvz,
                            &self.d_cur,
                            &self.d_gdn_qkvz,
                            n_tok,
                        )?;
                        true
                    } else if let (Some(wqkv), Some(wz)) = (&gdn.wqkv, &gdn.wz) {
                        self.enc_matmul_batch(
                            &mut batch,
                            wqkv,
                            &self.d_cur,
                            &self.d_gdn_qkv_split,
                            n_tok,
                        )?;
                        self.enc_matmul_batch(
                            &mut batch,
                            wz,
                            &self.d_cur,
                            &self.d_gdn_z_split,
                            n_tok,
                        )?;
                        false
                    } else {
                        return Err(bad("GDN missing fused and split qkv/gate weights"));
                    };

                    if let Some(ref wba) = gdn.beta_alpha {
                        self.enc_matmul_batch(&mut batch, wba, &self.d_cur, &self.d_gdn_ba, n_tok)?;
                    } else if let (Some(wb), Some(wa)) = (&gdn.beta, &gdn.alpha) {
                        self.enc_matmul_batch(
                            &mut batch,
                            wb,
                            &self.d_cur,
                            &self.d_gdn_beta_raw,
                            n_tok,
                        )?;
                        self.enc_matmul_batch(
                            &mut batch,
                            wa,
                            &self.d_cur,
                            &self.d_gdn_alpha_raw,
                            n_tok,
                        )?;
                        for b in 0..n_tok {
                            self.enc_copy_words(
                                &mut batch,
                                &self.d_gdn_beta_raw,
                                &self.d_gdn_ba,
                                b * nv,
                                b * 2 * nv,
                                nv,
                            )?;
                            self.enc_copy_words(
                                &mut batch,
                                &self.d_gdn_alpha_raw,
                                &self.d_gdn_ba,
                                b * nv,
                                b * 2 * nv + nv,
                                nv,
                            )?;
                        }
                    } else {
                        return Err(bad("GDN missing fused and split beta/alpha weights"));
                    }

                    let qkvz_stride = conv_ch + ssm_inner;
                    let p_conv = pack_u32s(&[u32_of(conv_ch)?, u32_of(keep)?]);
                    let p_ql2 = pack_u32s(&[
                        u32_of(nk)?,
                        u32_of(ssm_d)?,
                        self.cfg.rms_norm_eps.to_bits(),
                        q_l2_scale.to_bits(),
                    ]);
                    let p_kl2 = pack_u32s(&[
                        u32_of(nk)?,
                        u32_of(ssm_d)?,
                        self.cfg.rms_norm_eps.to_bits(),
                        1.0_f32.to_bits(),
                    ]);
                    let p_st = pack_u32s(&[u32_of(nk)?, u32_of(nv)?, u32_of(ssm_d)?]);
                    let p_ns =
                        pack_u32s(&[u32_of(nv)?, u32_of(ssm_d)?, self.cfg.rms_norm_eps.to_bits()]);

                    for b in 0..n_tok {
                        let (qkv_buf, qkv_off, z_buf, z_off) = if fused_qkvz {
                            (
                                &self.d_gdn_qkvz,
                                b * qkvz_stride * 4,
                                &self.d_gdn_qkvz,
                                (b * qkvz_stride + conv_ch) * 4,
                            )
                        } else {
                            (
                                &self.d_gdn_qkv_split,
                                b * conv_ch * 4,
                                &self.d_gdn_z_split,
                                b * ssm_inner * 4,
                            )
                        };

                        batch.dispatch(&RawDispatch {
                            pipeline: &self.pipes[P_GDN_AB],
                            grid: [u32_of(nv)?.div_ceil(32), 1, 1],
                            block: [32, 1, 1],
                            args: &[
                                Arg::BufferOffset(&self.d_gdn_ba, b * 2 * nv * 4),
                                Arg::Buffer(&gdn.dt_bias),
                                Arg::Buffer(&gdn.ssm_a),
                                Arg::Buffer(&self.d_gdn_beta),
                                Arg::Buffer(&self.d_gdn_decay),
                                Arg::U32(u32_of(nv)?),
                            ],
                            threadgroup_mem: &[],
                        })?;

                        batch.dispatch(&RawDispatch {
                            pipeline: &self.pipes[P_GDN_CONV_SILU],
                            grid: [u32_of(conv_ch)?.div_ceil(256), 1, 1],
                            block: [256, 1, 1],
                            args: &[
                                Arg::BufferOffset(qkv_buf, qkv_off),
                                Arg::Buffer(&self.d_gdn_conv_hist[gdn_slot]),
                                Arg::Buffer(&gdn.conv1d),
                                Arg::Buffer(&self.d_gdn_conv_out),
                                Arg::Bytes(&p_conv),
                            ],
                            threadgroup_mem: &[],
                        })?;

                        batch.dispatch(&RawDispatch {
                            pipeline: &self.pipes[P_GDN_QK_L2],
                            grid: [u32_of(nk)?, 1, 1],
                            block: [32, 1, 1],
                            args: &[
                                Arg::Buffer(&self.d_gdn_conv_out),
                                Arg::Buffer(&self.d_gdn_q_norm),
                                Arg::Bytes(&p_ql2),
                            ],
                            threadgroup_mem: &[],
                        })?;
                        batch.dispatch(&RawDispatch {
                            pipeline: &self.pipes[P_GDN_QK_L2],
                            grid: [u32_of(nk)?, 1, 1],
                            block: [32, 1, 1],
                            args: &[
                                Arg::BufferOffset(&self.d_gdn_conv_out, key_dim * 4),
                                Arg::Buffer(&self.d_gdn_k_norm),
                                Arg::Bytes(&p_kl2),
                            ],
                            threadgroup_mem: &[],
                        })?;

                        batch.dispatch(&RawDispatch {
                            pipeline: &self.pipes[P_GDN_STEP],
                            grid: [u32_of(ssm_d)?.div_ceil(4), u32_of(nv)?, 1],
                            block: [128, 1, 1],
                            args: &[
                                Arg::Buffer(&self.d_gdn_state[gdn_slot]),
                                Arg::Buffer(&self.d_gdn_q_norm),
                                Arg::Buffer(&self.d_gdn_k_norm),
                                Arg::BufferOffset(&self.d_gdn_conv_out, 2 * key_dim * 4),
                                Arg::Buffer(&self.d_gdn_decay),
                                Arg::Buffer(&self.d_gdn_beta),
                                Arg::Buffer(&self.d_gdn_y),
                                Arg::Bytes(&p_st),
                            ],
                            threadgroup_mem: &[],
                        })?;

                        if b < n_ckpts
                            && let Some(ref mtp) = self.mtp
                        {
                            self.enc_copy_words(
                                &mut batch,
                                &self.d_gdn_conv_hist[gdn_slot],
                                &mtp.ckpt_gdn_conv[b][gdn_slot],
                                0,
                                0,
                                keep * conv_ch,
                            )?;
                            self.enc_copy_words(
                                &mut batch,
                                &self.d_gdn_state[gdn_slot],
                                &mtp.ckpt_gdn_state[b][gdn_slot],
                                0,
                                0,
                                nv * ssm_d * ssm_d,
                            )?;
                        }

                        batch.dispatch(&RawDispatch {
                            pipeline: &self.pipes[P_GDN_NORM_SIG],
                            grid: [u32_of(nv)?, 1, 1],
                            block: [32, 1, 1],
                            args: &[
                                Arg::Buffer(&self.d_gdn_y),
                                Arg::BufferOffset(z_buf, z_off),
                                Arg::Buffer(&gdn.norm),
                                Arg::BufferOffset(&self.d_gdn_ynorm, b * ssm_inner * 4),
                                Arg::Bytes(&p_ns),
                            ],
                            threadgroup_mem: &[],
                        })?;
                    }
                    self.enc_matmul_batch(
                        &mut batch,
                        &gdn.out,
                        &self.d_gdn_ynorm,
                        &self.d_blk_out,
                        n_tok,
                    )?;
                    gdn_slot += 1;
                }
                MetalMixer::Qsa(qsa) => {
                    let lora = &self.qsa_lora[qsa_slot];
                    let has_idx = kpool > 0 && self.cfg.compress_ratios[il] > 0;
                    if has_idx {
                        self.enc_matmul_batch_off(
                            &mut batch,
                            &qsa.idx_k_proj,
                            &self.d_cur,
                            0,
                            &self.d_idx_k_raw[qsa_slot],
                            pos0 * idx_dim * 4,
                            n_tok,
                        )?;
                    }

                    self.enc_matmul_batch(&mut batch, &qsa.wq, &self.d_cur, &self.d_qsa_qg, n_tok)?;
                    self.enc_lora_batch(
                        &mut batch,
                        lora.q.as_ref(),
                        &self.d_cur,
                        &self.d_qsa_qg,
                        hidden,
                        nh * 2 * hd,
                        n_tok,
                    )?;
                    self.enc_matmul_batch(
                        &mut batch,
                        &qsa.wk,
                        &self.d_cur,
                        &self.d_qsa_k_in,
                        n_tok,
                    )?;
                    self.enc_lora_batch(
                        &mut batch,
                        lora.k.as_ref(),
                        &self.d_cur,
                        &self.d_qsa_k_in,
                        hidden,
                        nkv * hd,
                        n_tok,
                    )?;
                    self.enc_matmul_batch(
                        &mut batch,
                        &qsa.wv,
                        &self.d_cur,
                        &self.d_qsa_v_in,
                        n_tok,
                    )?;
                    self.enc_lora_batch(
                        &mut batch,
                        lora.v.as_ref(),
                        &self.d_cur,
                        &self.d_qsa_v_in,
                        hidden,
                        nkv * hd,
                        n_tok,
                    )?;

                    for b in 0..n_tok {
                        let pos_b = pos0 + b;
                        let rope_off = pos_b * rope_dim * 4;
                        let mut use_sel = 0_u32;
                        let mut n_attend = pos_b + 1;

                        if has_idx {
                            let total = pos_b + 1;
                            let n_blocks = total / kpool;
                            if total.is_multiple_of(kpool) {
                                let bidx = n_blocks - 1;
                                let pool_rope_off = (bidx * kpool) * rope_dim * 4;
                                let p_pool = pack_u32s(&[
                                    u32_of(idx_dim)?,
                                    u32_of(kpool)?,
                                    u32_of(bidx)?,
                                    u32_of(rope_dim)?,
                                    self.cfg.rms_norm_eps.to_bits(),
                                ]);
                                batch.dispatch(&RawDispatch {
                                    pipeline: &self.pipes[P_QSA_IDX_POOL],
                                    grid: [1, 1, 1],
                                    block: [32, 1, 1],
                                    args: &[
                                        Arg::Buffer(&self.d_idx_k_raw[qsa_slot]),
                                        Arg::Buffer(&qsa.idx_k_norm),
                                        Arg::BufferOffset(&self.d_rope_table, pool_rope_off),
                                        Arg::Buffer(&self.d_idx_k_pooled[qsa_slot]),
                                        Arg::Bytes(&p_pool),
                                    ],
                                    threadgroup_mem: &[],
                                })?;
                            }
                            let max_blocks = self.cfg.indexer_top_k / kpool;
                            if n_blocks > max_blocks {
                                self.enc_matvec_off(
                                    &mut batch,
                                    &qsa.idx_q_proj,
                                    &self.d_cur,
                                    b * hidden * 4,
                                    &self.d_idx_q_raw,
                                    0,
                                )?;
                                let p_iq = pack_u32s(&[
                                    u32_of(n_idx_h)?,
                                    u32_of(idx_dim)?,
                                    u32_of(rope_dim)?,
                                    self.cfg.rms_norm_eps.to_bits(),
                                ]);
                                batch.dispatch(&RawDispatch {
                                    pipeline: &self.pipes[P_QSA_IDX_Q_ROPE],
                                    grid: [u32_of(n_idx_h)?, 1, 1],
                                    block: [32, 1, 1],
                                    args: &[
                                        Arg::Buffer(&self.d_idx_q_raw),
                                        Arg::Buffer(&qsa.idx_q_norm),
                                        Arg::BufferOffset(&self.d_rope_table, rope_off),
                                        Arg::Buffer(&self.d_idx_q_norm),
                                        Arg::Bytes(&p_iq),
                                    ],
                                    threadgroup_mem: &[],
                                })?;
                                let p_sc = pack_u32s(&[
                                    u32_of(n_idx_h)?,
                                    u32_of(idx_dim)?,
                                    u32_of(n_blocks)?,
                                    (1.0_f32 / (idx_dim as f32).sqrt()).to_bits(),
                                ]);
                                batch.dispatch(&RawDispatch {
                                    pipeline: &self.pipes[P_QSA_IDX_SCORE],
                                    grid: [u32_of(n_blocks)?, 1, 1],
                                    block: [32, 1, 1],
                                    args: &[
                                        Arg::Buffer(&self.d_idx_q_norm),
                                        Arg::Buffer(&self.d_idx_k_pooled[qsa_slot]),
                                        Arg::Buffer(&self.d_idx_scores),
                                        Arg::Bytes(&p_sc),
                                    ],
                                    threadgroup_mem: &[],
                                })?;
                                let _ = batch.finish()?;
                                let h_scores = download_f32s(&self.d_idx_scores, n_blocks)?;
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
                                upload_u32s_into(&self.d_idx_sel, &keep_pos)?;
                                batch = self.dev.batch()?;
                            }
                        }

                        let p_rk = pack_u32s(&[
                            u32_of(nh)?,
                            u32_of(nkv)?,
                            u32_of(hd)?,
                            u32_of(rope_dim)?,
                            u32_of(pos_b)?,
                            self.cfg.rms_norm_eps.to_bits(),
                        ]);
                        batch.dispatch(&RawDispatch {
                            pipeline: &self.pipes[P_QSA_QGK_ROPE_KV],
                            grid: [u32_of(nh + nkv)?, 1, 1],
                            block: [32, 1, 1],
                            args: &[
                                Arg::BufferOffset(&self.d_qsa_qg, b * nh * 2 * hd * 4),
                                Arg::BufferOffset(&self.d_qsa_k_in, b * nkv * hd * 4),
                                Arg::BufferOffset(&self.d_qsa_v_in, b * nkv * hd * 4),
                                Arg::Buffer(&qsa.q_norm),
                                Arg::Buffer(&qsa.k_norm),
                                Arg::BufferOffset(&self.d_rope_table, rope_off),
                                Arg::Buffer(&self.d_qsa_q),
                                Arg::Buffer(&self.d_qsa_gate),
                                Arg::Buffer(&self.d_qsa_k_cache[qsa_slot]),
                                Arg::Buffer(&self.d_qsa_v_cache[qsa_slot]),
                                Arg::Bytes(&p_rk),
                            ],
                            threadgroup_mem: &[],
                        })?;

                        let p_at = pack_u32s(&[
                            u32_of(n_attend)?,
                            u32_of(nh)?,
                            u32_of(nkv)?,
                            u32_of(hd)?,
                            qsa_scale.to_bits(),
                            use_sel,
                        ]);
                        batch.dispatch(&RawDispatch {
                            pipeline: &self.pipes[P_QSA_ATTN_GATED],
                            grid: [u32_of(nh)?, 1, 1],
                            block: [128, 1, 1],
                            args: &[
                                Arg::Buffer(&self.d_qsa_q),
                                Arg::Buffer(&self.d_qsa_gate),
                                Arg::Buffer(&self.d_qsa_k_cache[qsa_slot]),
                                Arg::Buffer(&self.d_qsa_v_cache[qsa_slot]),
                                Arg::Buffer(&self.d_idx_sel),
                                Arg::BufferOffset(&self.d_qsa_attn, b * nh * hd * 4),
                                Arg::Bytes(&p_at),
                            ],
                            threadgroup_mem: &[],
                        })?;
                    }

                    self.enc_matmul_batch(
                        &mut batch,
                        &qsa.wo,
                        &self.d_qsa_attn,
                        &self.d_blk_out,
                        n_tok,
                    )?;
                    self.enc_lora_batch(
                        &mut batch,
                        lora.o.as_ref(),
                        &self.d_qsa_attn,
                        &self.d_blk_out,
                        nh * hd,
                        hidden,
                        n_tok,
                    )?;
                    qsa_slot += 1;
                }
            }

            self.enc_hc_combine_batch(&mut batch, n_tok)?;
            self.enc_hc_mix_batch(&mut batch, &layer.hc_ffn, true, n_tok, &self.d_res_hc, 0)?;
            self.enc_moe_batch(&mut batch, &layer.moe, n_tok)?;
            self.enc_hc_combine_batch(&mut batch, n_tok)?;
        }

        self.pos = end_pos;

        if let Some(ref mtp) = self.mtp {
            self.enc_copy_words(
                &mut batch,
                &self.d_res_hc,
                &mtp.d_h_nextn_batch,
                0,
                0,
                n_tok * hc_dim,
            )?;
            self.enc_copy_words(
                &mut batch,
                &self.d_res_hc,
                &mtp.d_h_nextn,
                (n_tok - 1) * hc_dim,
                0,
                hc_dim,
            )?;
        }

        match lm_mode {
            LmHeadMode::None => {
                let _ = batch.finish()?;
                Ok((Vec::new(), None))
            }
            LmHeadMode::LastOnly => {
                self.enc_hc_mix_batch(
                    &mut batch,
                    &self.hc_head,
                    false,
                    1,
                    &self.d_res_hc,
                    (n_tok - 1) * hc_dim * 4,
                )?;
                self.enc_matvec(&mut batch, &self.output, &self.d_cur, &self.d_logits)?;
                self.enc_argmax_batch(&mut batch, 1)?;
                let _ = batch.finish()?;
                let best = download_u32s(&self.d_am_out_id, 1)?;
                let logits_host = if need_logits {
                    Some(download_f32s(&self.d_logits, self.cfg.vocab_size)?)
                } else {
                    None
                };
                Ok((best, logits_host))
            }
            LmHeadMode::All => {
                self.enc_hc_mix_batch(&mut batch, &self.hc_head, false, n_tok, &self.d_res_hc, 0)?;
                self.enc_matmul_batch(
                    &mut batch,
                    &self.output,
                    &self.d_cur,
                    &self.d_logits,
                    n_tok,
                )?;
                self.enc_argmax_batch(&mut batch, n_tok)?;
                let _ = batch.finish()?;
                let best = download_u32s(&self.d_am_out_id, n_tok)?;
                let logits_host = if need_logits {
                    Some(download_f32s_at(
                        &self.d_logits,
                        (n_tok - 1) * self.cfg.vocab_size,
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

    /// Prefill `tokens` in `B <= 8` batched chunks using pure-FP32 `simdgroup_float8x8`
    /// tiled GEMM on Apple Silicon, skipping the LM head on non-final tokens and
    /// optionally priming embedded `blk.40` MTP KV caches.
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
        let mut last_pred = 0_u32;
        let mut last_logits = None;
        let mut offset = 0_usize;

        while offset < tokens.len() {
            let take = (tokens.len() - offset).min(MAX_QWEN4_BATCH);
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
            return Err(bad(format!(
                "MTP token_id {token_id} >= vocab {}",
                self.cfg.vocab_size
            )));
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
        let rope_dim = self.cfg.rope_dim;
        let rope_off = mtp_pos * rope_dim * 4;

        self.prepare_host_embed_batch(&[token_id])?;
        let mut batch = self.dev.batch()?;
        self.enc_embed_batch(&mut batch, &[token_id])?;
        let mtp = self.mtp.as_ref().ok_or_else(|| bad("missing mtp"))?;

        let p_en = pack_u32s(&[u32_of(hidden)?, 1, self.cfg.rms_norm_eps.to_bits()]);
        batch.dispatch(&RawDispatch {
            pipeline: &self.pipes[P_HC_NORM],
            grid: [1, 1, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(&self.d_tok_emb),
                Arg::Buffer(&mtp.enorm),
                Arg::Buffer(&mtp.d_enorm),
                Arg::Bytes(&p_en),
            ],
            threadgroup_mem: &[],
        })?;
        let p_hn = pack_u32s(&[
            u32_of(hidden)?,
            u32_of(hc)?,
            self.cfg.rms_norm_eps.to_bits(),
        ]);
        let (h_buf, h_off) = if let Some(slot) = h_batch_slot {
            (&mtp.d_h_nextn_batch, slot * hc_dim * 4)
        } else {
            (&mtp.d_h_nextn, 0)
        };
        batch.dispatch(&RawDispatch {
            pipeline: &self.pipes[P_HC_NORM],
            grid: [u32_of(hc)?, 1, 1],
            block: [256, 1, 1],
            args: &[
                Arg::BufferOffset(h_buf, h_off),
                Arg::Buffer(&mtp.hnorm),
                Arg::Buffer(&mtp.d_hnorm),
                Arg::Bytes(&p_hn),
            ],
            threadgroup_mem: &[],
        })?;
        let p_cat = pack_u32s(&[u32_of(hidden)?, u32_of(hc)?]);
        batch.dispatch(&RawDispatch {
            pipeline: &self.pipes[P_MTP_EH_CONCAT],
            grid: [u32_of(2 * hidden)?.div_ceil(256), u32_of(hc)?, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(&mtp.d_enorm),
                Arg::Buffer(&mtp.d_hnorm),
                Arg::Buffer(&mtp.d_eh),
                Arg::Bytes(&p_cat),
            ],
            threadgroup_mem: &[],
        })?;
        if hc <= MAX_QWEN4_BATCH {
            self.enc_matmul_batch(&mut batch, &mtp.eh_proj, &mtp.d_eh, &self.d_res_hc, hc)?;
        } else {
            for c in 0..hc {
                self.enc_matvec_off(
                    &mut batch,
                    &mtp.eh_proj,
                    &mtp.d_eh,
                    c * 2 * hidden * 4,
                    &self.d_res_hc,
                    c * hidden * 4,
                )?;
            }
        }

        self.enc_hc_mix(&mut batch, &mtp.hc_attn, true)?;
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
            self.enc_matvec_off(
                &mut batch,
                &mtp.qsa.idx_k_proj,
                &self.d_cur,
                0,
                &mtp.idx_k_raw,
                mtp_pos * idx_dim * 4,
            )?;
            let total = mtp_pos + 1;
            let n_blocks = total / kpool;
            if total.is_multiple_of(kpool) {
                let bidx = n_blocks - 1;
                let pool_rope_off = (bidx * kpool) * rope_dim * 4;
                let p_pool = pack_u32s(&[
                    u32_of(idx_dim)?,
                    u32_of(kpool)?,
                    u32_of(bidx)?,
                    u32_of(rope_dim)?,
                    self.cfg.rms_norm_eps.to_bits(),
                ]);
                batch.dispatch(&RawDispatch {
                    pipeline: &self.pipes[P_QSA_IDX_POOL],
                    grid: [1, 1, 1],
                    block: [32, 1, 1],
                    args: &[
                        Arg::Buffer(&mtp.idx_k_raw),
                        Arg::Buffer(&mtp.qsa.idx_k_norm),
                        Arg::BufferOffset(&self.d_rope_table, pool_rope_off),
                        Arg::Buffer(&mtp.idx_k_pooled),
                        Arg::Bytes(&p_pool),
                    ],
                    threadgroup_mem: &[],
                })?;
            }
            let max_blocks = self.cfg.indexer_top_k / kpool;
            if (compute_logits || update_h_nextn) && n_blocks > max_blocks {
                self.enc_matvec(
                    &mut batch,
                    &mtp.qsa.idx_q_proj,
                    &self.d_cur,
                    &self.d_idx_q_raw,
                )?;
                let p_iq = pack_u32s(&[
                    u32_of(n_idx_h)?,
                    u32_of(idx_dim)?,
                    u32_of(rope_dim)?,
                    self.cfg.rms_norm_eps.to_bits(),
                ]);
                batch.dispatch(&RawDispatch {
                    pipeline: &self.pipes[P_QSA_IDX_Q_ROPE],
                    grid: [u32_of(n_idx_h)?, 1, 1],
                    block: [32, 1, 1],
                    args: &[
                        Arg::Buffer(&self.d_idx_q_raw),
                        Arg::Buffer(&mtp.qsa.idx_q_norm),
                        Arg::BufferOffset(&self.d_rope_table, rope_off),
                        Arg::Buffer(&self.d_idx_q_norm),
                        Arg::Bytes(&p_iq),
                    ],
                    threadgroup_mem: &[],
                })?;
                let p_sc = pack_u32s(&[
                    u32_of(n_idx_h)?,
                    u32_of(idx_dim)?,
                    u32_of(n_blocks)?,
                    (1.0_f32 / (idx_dim as f32).sqrt()).to_bits(),
                ]);
                batch.dispatch(&RawDispatch {
                    pipeline: &self.pipes[P_QSA_IDX_SCORE],
                    grid: [u32_of(n_blocks)?, 1, 1],
                    block: [32, 1, 1],
                    args: &[
                        Arg::Buffer(&self.d_idx_q_norm),
                        Arg::Buffer(&mtp.idx_k_pooled),
                        Arg::Buffer(&self.d_idx_scores),
                        Arg::Bytes(&p_sc),
                    ],
                    threadgroup_mem: &[],
                })?;
                let _ = batch.finish()?;
                let h_scores = download_f32s(&self.d_idx_scores, n_blocks)?;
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
                upload_u32s_into(&self.d_idx_sel, &keep_pos)?;
                batch = self.dev.batch()?;
            }
        }

        self.enc_matvec(&mut batch, &mtp.qsa.wq, &self.d_cur, &self.d_qsa_qg)?;
        self.enc_matvec(&mut batch, &mtp.qsa.wk, &self.d_cur, &self.d_qsa_k_in)?;
        self.enc_matvec(&mut batch, &mtp.qsa.wv, &self.d_cur, &self.d_qsa_v_in)?;
        let p_rk = pack_u32s(&[
            u32_of(nh)?,
            u32_of(nkv)?,
            u32_of(hd)?,
            u32_of(rope_dim)?,
            u32_of(mtp_pos)?,
            self.cfg.rms_norm_eps.to_bits(),
        ]);
        batch.dispatch(&RawDispatch {
            pipeline: &self.pipes[P_QSA_QGK_ROPE_KV],
            grid: [u32_of(nh + nkv)?, 1, 1],
            block: [32, 1, 1],
            args: &[
                Arg::Buffer(&self.d_qsa_qg),
                Arg::Buffer(&self.d_qsa_k_in),
                Arg::Buffer(&self.d_qsa_v_in),
                Arg::Buffer(&mtp.qsa.q_norm),
                Arg::Buffer(&mtp.qsa.k_norm),
                Arg::BufferOffset(&self.d_rope_table, rope_off),
                Arg::Buffer(&self.d_qsa_q),
                Arg::Buffer(&self.d_qsa_gate),
                Arg::Buffer(&mtp.k_cache),
                Arg::Buffer(&mtp.v_cache),
                Arg::Bytes(&p_rk),
            ],
            threadgroup_mem: &[],
        })?;
        if !compute_logits && !update_h_nextn {
            let _ = batch.finish()?;
            return Ok(0);
        }

        let p_at = pack_u32s(&[
            u32_of(n_attend)?,
            u32_of(nh)?,
            u32_of(nkv)?,
            u32_of(hd)?,
            qsa_scale.to_bits(),
            use_sel,
        ]);
        batch.dispatch(&RawDispatch {
            pipeline: &self.pipes[P_QSA_ATTN_GATED],
            grid: [u32_of(nh)?, 1, 1],
            block: [128, 1, 1],
            args: &[
                Arg::Buffer(&self.d_qsa_q),
                Arg::Buffer(&self.d_qsa_gate),
                Arg::Buffer(&mtp.k_cache),
                Arg::Buffer(&mtp.v_cache),
                Arg::Buffer(&self.d_idx_sel),
                Arg::Buffer(&self.d_qsa_attn),
                Arg::Bytes(&p_at),
            ],
            threadgroup_mem: &[],
        })?;
        self.enc_matvec(&mut batch, &mtp.qsa.wo, &self.d_qsa_attn, &self.d_blk_out)?;
        self.enc_hc_combine(&mut batch)?;

        self.enc_hc_mix(&mut batch, &mtp.hc_ffn, true)?;
        self.enc_moe_batch(&mut batch, &mtp.moe, 1)?;
        self.enc_hc_combine(&mut batch)?;

        if update_h_nextn {
            self.enc_copy_words(&mut batch, &self.d_res_hc, &mtp.d_h_nextn, 0, 0, hc_dim)?;
        }
        if !compute_logits {
            let _ = batch.finish()?;
            return Ok(0);
        }
        self.enc_hc_mix(&mut batch, &mtp.hc_head, false)?;
        self.enc_matvec(&mut batch, &self.output, &self.d_cur, &self.d_logits)?;
        self.enc_argmax_batch(&mut batch, 1)?;
        let _ = batch.finish()?;
        let best = download_u32s(&self.d_am_out_id, 1)?;
        Ok(best[0])
    }

    /// Execute one native `blk.40` MTP draft step conditioned on `token_id` and saved `h_nextn`.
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
        let logits = download_f32s(&self.d_logits, self.cfg.vocab_size)?;
        Ok((best, logits))
    }

    /// Execute one lossless greedy speculative round using embedded `blk.40` MTP
    /// (`draft_len` in `0..=4`), returning `(emitted_tokens, n_drafted, n_accepted)`.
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

        if max_d == 0 || !mtp_synced {
            let (pred, _) = self.step_token(anchor_token, false)?;
            return Ok((vec![pred], 0, 0));
        }

        let base_pos = self.pos;
        let hc_dim = self.cfg.hc_dim();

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
            let (pred, _) = self.step_token(anchor_token, false)?;
            if let Some(ref mut mtp) = self.mtp {
                mtp.mtp_pos = base_pos;
            }
            return Ok((vec![pred], 0, 0));
        }

        let mut verify_toks = Vec::with_capacity(1 + eff_d);
        verify_toks.push(anchor_token);
        verify_toks.extend_from_slice(&drafts);
        let (preds, _) = self.step_batch_inner(&verify_toks, LmHeadMode::All, false, true)?;

        let n_accept = (0..eff_d)
            .take_while(|&k| preds[k] == drafts[k] && !stop_tokens.contains(&drafts[k]))
            .count();
        let mut out = Vec::with_capacity(n_accept + 1);
        out.extend_from_slice(&drafts[..n_accept]);
        out.push(preds[n_accept]);

        if n_accept < eff_d {
            if let Some(ref mtp) = self.mtp {
                let ple_elems = self.cfg.ple.as_ref().map_or(1, |p| {
                    p.conv_kernel.saturating_sub(1) * p.ngram_size * hc_dim
                });
                let gdn_conv_elems =
                    self.cfg.ssm_conv_kernel.saturating_sub(1) * self.cfg.ssm_conv_channels();
                let gdn_state_elems =
                    self.cfg.ssm_num_v_heads * self.cfg.ssm_state_size * self.cfg.ssm_state_size;
                let mut cb = self.dev.batch()?;
                if self.cfg.ple.is_some() {
                    self.enc_copy_words(
                        &mut cb,
                        &mtp.ckpt_ple_conv[n_accept],
                        &self.d_ple_conv_hist,
                        0,
                        0,
                        ple_elems,
                    )?;
                }
                for s in 0..self.d_gdn_conv_hist.len() {
                    self.enc_copy_words(
                        &mut cb,
                        &mtp.ckpt_gdn_conv[n_accept][s],
                        &self.d_gdn_conv_hist[s],
                        0,
                        0,
                        gdn_conv_elems,
                    )?;
                    self.enc_copy_words(
                        &mut cb,
                        &mtp.ckpt_gdn_state[n_accept][s],
                        &self.d_gdn_state[s],
                        0,
                        0,
                        gdn_state_elems,
                    )?;
                }
                self.enc_copy_words(
                    &mut cb,
                    &mtp.d_h_nextn_batch,
                    &mtp.d_h_nextn,
                    n_accept * hc_dim,
                    0,
                    hc_dim,
                )?;
                let _ = cb.finish()?;
            }
            self.pos = base_pos + n_accept + 1;
            self.tokens_hist.truncate(self.pos);
        }

        for (k, &tok) in drafts.iter().take(n_accept).enumerate() {
            let _ = self.mtp_step_inner(tok, base_pos + k, false, Some(k), false)?;
        }
        if let Some(ref mut mtp) = self.mtp {
            mtp.mtp_pos = base_pos + n_accept;
        }

        Ok((out, eff_d, n_accept))
    }

    /// Export a host-RAM snapshot of all live recurrent (`PLE` + `GDN`), `QSA` KV/indexer,
    /// and optional `blk.40` `MTP` caches at `self.pos`.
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

        let ple_elems = self.cfg.ple.as_ref().map_or(1, |p| {
            p.conv_kernel.saturating_sub(1) * p.ngram_size * self.cfg.hc_dim()
        });
        let keep = self.cfg.ssm_conv_kernel.saturating_sub(1);
        let gdn_conv_elems = (keep * self.cfg.ssm_conv_channels()).max(1);
        let gdn_state_elems =
            self.cfg.ssm_num_v_heads * self.cfg.ssm_state_size * self.cfg.ssm_state_size;

        let ple_conv_hist = download_f32s(&self.d_ple_conv_hist, ple_elems)?;
        let mut gdn_conv_hist = Vec::with_capacity(self.d_gdn_conv_hist.len());
        let mut gdn_state = Vec::with_capacity(self.d_gdn_state.len());
        for s in 0..self.d_gdn_conv_hist.len() {
            gdn_conv_hist.push(download_f32s(&self.d_gdn_conv_hist[s], gdn_conv_elems)?);
            gdn_state.push(download_f32s(&self.d_gdn_state[s], gdn_state_elems)?);
        }

        let mut qsa_k_cache = Vec::with_capacity(self.d_qsa_k_cache.len());
        let mut qsa_v_cache = Vec::with_capacity(self.d_qsa_v_cache.len());
        let mut idx_k_raw = Vec::with_capacity(self.d_idx_k_raw.len());
        let mut idx_k_pooled = Vec::with_capacity(self.d_idx_k_pooled.len());
        for s in 0..self.d_qsa_k_cache.len() {
            qsa_k_cache.push(download_u16s(&self.d_qsa_k_cache[s], kv_elems)?);
            qsa_v_cache.push(download_u16s(&self.d_qsa_v_cache[s], kv_elems)?);
            idx_k_raw.push(download_f32s(&self.d_idx_k_raw[s], idx_elems)?);
            idx_k_pooled.push(download_f32s(&self.d_idx_k_pooled[s], pool_elems)?);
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
                h_nextn: download_f32s(&m.d_h_nextn, self.cfg.hc_dim())?,
                mtp_pos: mpos,
                k_cache: download_u16s(&m.k_cache, mkv)?,
                v_cache: download_u16s(&m.v_cache, mkv)?,
                idx_k_raw: download_f32s(&m.idx_k_raw, midx)?,
                idx_k_pooled: download_f32s(&m.idx_k_pooled, mpool)?,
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

    /// Restore a validated [`Qwen4StateSnapshot`] onto Metal 4 (fail-closed before mutating state).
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
        let ple_elems = self.cfg.ple.as_ref().map_or(1, |p| {
            p.conv_kernel.saturating_sub(1) * p.ngram_size * self.cfg.hc_dim()
        });
        if snap.ple_conv_hist.len() != ple_elems
            || !snap.ple_conv_hist.iter().all(|v| v.is_finite())
        {
            return Err(bad("snapshot ple_conv_hist length or finiteness mismatch"));
        }
        let gdn_n = self.d_gdn_conv_hist.len();
        let qsa_n = self.d_qsa_k_cache.len();
        let keep = self.cfg.ssm_conv_kernel.saturating_sub(1);
        let gdn_conv_elems = (keep * self.cfg.ssm_conv_channels()).max(1);
        let gdn_state_elems =
            self.cfg.ssm_num_v_heads * self.cfg.ssm_state_size * self.cfg.ssm_state_size;
        if snap.gdn_conv_hist.len() != gdn_n || snap.gdn_state.len() != gdn_n {
            return Err(bad("snapshot GDN layer count mismatch"));
        }
        for s in 0..gdn_n {
            if snap.gdn_conv_hist[s].len() != gdn_conv_elems
                || snap.gdn_state[s].len() != gdn_state_elems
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
        if let (Some(_), Some(m_snap)) = (&self.mtp, &snap.mtp) {
            let valid_mpos = if pos == 0 {
                m_snap.mtp_pos == 0
            } else {
                m_snap.mtp_pos < pos
            };
            if !valid_mpos
                || m_snap.h_nextn.len() != self.cfg.hc_dim()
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

        upload_f32s_into(&self.d_ple_conv_hist, &snap.ple_conv_hist)?;
        for s in 0..gdn_n {
            upload_f32s_into(&self.d_gdn_conv_hist[s], &snap.gdn_conv_hist[s])?;
            upload_f32s_into(&self.d_gdn_state[s], &snap.gdn_state[s])?;
        }
        for s in 0..qsa_n {
            upload_u16s_into(&self.d_qsa_k_cache[s], &snap.qsa_k_cache[s])?;
            upload_u16s_into(&self.d_qsa_v_cache[s], &snap.qsa_v_cache[s])?;
            upload_f32s_into(&self.d_idx_k_raw[s], &snap.idx_k_raw[s])?;
            upload_f32s_into(&self.d_idx_k_pooled[s], &snap.idx_k_pooled[s])?;
        }
        if let Some(ref mut m_dev) = self.mtp {
            m_dev.mtp_dirty = false;
            if let Some(ref m_snap) = snap.mtp {
                upload_f32s_into(&m_dev.d_h_nextn, &m_snap.h_nextn)?;
                upload_u16s_into(&m_dev.k_cache, &m_snap.k_cache)?;
                upload_u16s_into(&m_dev.v_cache, &m_snap.v_cache)?;
                upload_f32s_into(&m_dev.idx_k_raw, &m_snap.idx_k_raw)?;
                upload_f32s_into(&m_dev.idx_k_pooled, &m_snap.idx_k_pooled)?;
                m_dev.mtp_pos = m_snap.mtp_pos;
            } else {
                m_dev.mtp_pos = 0;
                m_dev.d_h_nextn.zero()?;
                m_dev.k_cache.zero()?;
                m_dev.v_cache.zero()?;
                m_dev.idx_k_raw.zero()?;
                m_dev.idx_k_pooled.zero()?;
            }
        }
        self.pos = pos;
        self.tokens_hist.clone_from(&snap.tokens_hist);
        Ok(())
    }
}

/// Verify bit-for-bit (`to_bits()`) identity between `B=1` `nb_*_gemv_f32` and `B=2..=8`
/// `q4m_*_gemm_exact_f32` across `Q4_K`, `Q5_K`, `Q6_K`, and `Q8_0`, including the exact
/// `x = 1 + 2^-23, scale = 1, q = 3, min = 3` adversarial cancellation case.
#[cfg(test)]
pub(crate) fn verify_metal_exact_quant_batch_parity(dev: &Device) -> Result<(), Refusal> {
    let q4_lib = dev.library(msl::SOURCE, (3, 2))?;
    let nb_lib = dev.library(crate::nanbeige::msl::SOURCE, (3, 2))?;
    let rows = 8_usize;
    let cols = 256_usize;

    let cases: [(&str, &str, usize); 4] = [
        ("nb_q4k_gemv_f32", "q4m_q4k_gemm_exact_f32", 144),
        ("nb_q5k_gemv_f32", "q4m_q5k_gemm_exact_f32", 176),
        ("nb_q6k_gemv_f32", "q4m_q6k_gemm_exact_f32", 210),
        (
            "nb_q8_0_gemv_f32",
            "q4m_q8_0_gemm_exact_f32",
            34 * (cols / 32),
        ),
    ];

    let mut xs_all = vec![0.0_f32; 8 * cols];
    // Batch slot 0: adversarial single-nonzero `1 + 2^-23` (catches dequant-first cancellation).
    xs_all[0] = f32::from_bits(0x3f80_0001);
    for b in 1..8_usize {
        for c in 0..cols {
            let v = (((b * 97 + c * 31) % 251) as f32 - 125.0) * 0.013_7;
            xs_all[b * cols + c] = v;
        }
    }
    let mut tot = 0_u64;
    let x_buf = upload_f32s(dev, &xs_all, &mut tot)?;
    let y_single = alloc_buf(dev, rows * 4, &mut tot)?;
    let y_batch = alloc_buf(dev, 8 * rows * 4, &mut tot)?;

    for (gemv_name, gemm_name, row_bytes) in cases {
        let p_gemv = nb_lib.raw_pipeline(gemv_name)?;
        let p_gemm = q4_lib.raw_pipeline(gemm_name)?;
        let mut w_raw = vec![0_u8; rows * row_bytes];
        for r in 0..rows {
            let base = r * row_bytes;
            if gemv_name == "nb_q4k_gemv_f32" && r == 0 {
                // Unit f16 scale=1.0 (0x3c00), dmin=1.0 (0x3c00), sc[0]=1, m[0]=1, q=3 at idx 0.
                w_raw[base] = 0x00;
                w_raw[base + 1] = 0x3c;
                w_raw[base + 2] = 0x00;
                w_raw[base + 3] = 0x3c;
                w_raw[base + 4] = 1;
                w_raw[base + 8] = 3; // min = 3
                w_raw[base + 16] = 3; // q = 3 -> q - min == 0 if dequantized first!
            } else {
                for i in 0..row_bytes {
                    w_raw[base + i] = ((r * 53 + i * 19 + 7) & 0xFF) as u8;
                }
                // Ensure valid finite f16 scales at header offsets.
                if gemv_name == "nb_q4k_gemv_f32" || gemv_name == "nb_q5k_gemv_f32" {
                    w_raw[base] = 0x00;
                    w_raw[base + 1] = 0x38; // 0.5
                    w_raw[base + 2] = 0x00;
                    w_raw[base + 3] = 0x34; // 0.25
                } else if gemv_name == "nb_q6k_gemv_f32" {
                    w_raw[base + 208] = 0x00;
                    w_raw[base + 209] = 0x38;
                } else {
                    for blk in 0..(cols / 32) {
                        w_raw[base + blk * 34] = 0x00;
                        w_raw[base + blk * 34 + 1] = 0x38;
                    }
                }
            }
        }
        let w_buf = upload_bytes(dev, &w_raw, &mut tot)?;
        let mut ref_rows = Vec::with_capacity(8);
        let p1 = pack_u32s(&[u32_of(rows)?, u32_of(cols)?, 1]);
        for b in 0..8_usize {
            let mut cb = dev.batch()?;
            cb.dispatch(&RawDispatch {
                pipeline: &p_gemv,
                grid: [u32_of(rows.div_ceil(4))?, 1, 1],
                block: [128, 1, 1],
                args: &[
                    Arg::Buffer(&w_buf),
                    Arg::BufferOffset(&x_buf, b * cols * 4),
                    Arg::Buffer(&y_single),
                    Arg::Bytes(&p1),
                ],
                threadgroup_mem: &[],
            })?;
            let _ = cb.finish()?;
            ref_rows.push(download_f32s(&y_single, rows)?);
        }

        for batch in [2_usize, 5, 8] {
            let pb = pack_u32s(&[u32_of(rows)?, u32_of(cols)?, u32_of(batch)?]);
            let mut cb = dev.batch()?;
            cb.dispatch(&RawDispatch {
                pipeline: &p_gemm,
                grid: [u32_of(rows.div_ceil(4))?, 1, 1],
                block: [128, 1, 1],
                args: &[
                    Arg::Buffer(&w_buf),
                    Arg::Buffer(&x_buf),
                    Arg::Buffer(&y_batch),
                    Arg::Bytes(&pb),
                ],
                threadgroup_mem: &[],
            })?;
            let _ = cb.finish()?;
            let got = download_f32s(&y_batch, batch * rows)?;
            for b in 0..batch {
                for r in 0..rows {
                    let want = ref_rows[b][r];
                    let actual = got[b * rows + r];
                    if want.to_bits() != actual.to_bits() {
                        return Err(bad(format!(
                            "{gemm_name} batch={batch} slot={b} row={r}: bits {:#010x} ({actual}) != gemv {:#010x} ({want})",
                            actual.to_bits(),
                            want.to_bits()
                        )));
                    }
                }
            }
        }
    }
    Ok(())
}
