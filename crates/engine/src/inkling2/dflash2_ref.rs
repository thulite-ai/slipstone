//! NVFP4 **`DFlash2`** speculative drafter: config parser, safetensors loader
//! (`37` `ModelOpt` NVFP4 linears + `44` BF16 tensors + `32,768`-token
//! shortlist IDs), and exact CPU reference runners.
//!
//! Used as the shared host loader and numerical oracle for the Apple Silicon
//! Metal 4 `DFlash2` GPU drafter on `Q3-attn8` (and other `Inkling2`) engines.
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::integer_division,
    clippy::doc_markdown,
    reason = "shapes validated on load against DFlash2Config; numeric reference matches GPU kernels"
)]

use std::path::Path;

use super::engine::{Bf16Host, Shard, st_bf16, st_read};
use super::weights::{SafeDtype, SafetensorsShard, nvfp4_from_safetensors};
use super::{Nvfp4HostMatrix, shape};
use crate::Refusal;

fn bad(detail: impl Into<String>) -> Refusal {
    shape("dflash2", detail)
}

/// Exact OCP E2M1 4-bit lookup table (`0..16`).
pub const E2M1_F32: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// Decode an OCP `F8_E4M3` byte (signed, bias 7, `0x7F`/`0xFF` NaN) to `f32`.
#[must_use]
pub fn e4m3_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0_f32 } else { 1.0_f32 };
    let exp = (b >> 3) & 0x0F;
    let mant = b & 0x07;
    if exp == 15 && mant == 7 {
        return f32::NAN;
    }
    if exp == 0 {
        sign * (f32::from(mant) / 8.0) * 2.0_f32.powi(-6)
    } else {
        sign * (1.0 + f32::from(mant) / 8.0) * 2.0_f32.powi(i32::from(exp) - 7)
    }
}

/// Decode a BF16 bit pattern to `f32`.
#[must_use]
pub const fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Round an `f32` to BF16 (round-to-nearest-even) and return as `f32`.
#[must_use]
pub const fn round_bf16_f32(x: f32) -> f32 {
    let bits = x.to_bits();
    let exp = (bits >> 23) & 0xFF;
    if exp == 0xFF {
        return f32::from_bits(bits & 0xFFFF_0000);
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb) & 0xFFFF_0000;
    f32::from_bits(rounded)
}

/// Parsed `dflash2/config.json` hyperparameters.
#[derive(Clone, Debug, PartialEq)]
pub struct DFlash2Config {
    /// Number of bidirectional transformer layers (`5`).
    pub num_layers: usize,
    /// Query attention heads (`32`).
    pub num_heads: usize,
    /// KV attention heads (`8`).
    pub num_kv_heads: usize,
    /// Per-head dimension (`128`).
    pub head_dim: usize,
    /// Hidden width (`2304`).
    pub hidden: usize,
    /// MLP intermediate width (`6912`).
    pub ffn: usize,
    /// Sliding attention window over retained context (`2048`).
    pub sliding_window: usize,
    /// Draft block length including anchor (`8`, yielding `7` drafted tokens).
    pub block_size: usize,
    /// Mask token ID (`200056`).
    pub mask_token_id: u32,
    /// Number of channels per dynamic conv group (`16`, giving `144` groups).
    pub conv_group_size: usize,
    /// Candidate selector low-rank dimension (`256`).
    pub selector_rank: usize,
    /// Candidate selector top-K unary candidates per slot (`16`).
    pub selector_top_k: usize,
    /// Four target tap indices (`[5, 23, 41, 48]`).
    pub target_layer_ids: [usize; 4],
    /// RoPE base frequency (`10000.0`).
    pub rope_theta: f32,
    /// `RMSNorm` epsilon (`1e-6`).
    pub rms_norm_eps: f32,
    /// Candidate selector logit softcap from `config.json` (`30.0`, or `0.0` disabled).
    pub selector_softcap: f32,
    /// Padded vocabulary size (`201024`).
    pub vocab_size: usize,
}

impl DFlash2Config {
    /// Parse `dflash2/config.json`.
    ///
    /// # Errors
    ///
    /// `Shape` on malformed JSON or unsupported `DFlash2` parameters.
    pub fn from_json(text: &str) -> Result<Self, Refusal> {
        use slipstone_text::go_json::{Json, parse};
        fn find<'a>(m: &'a [(String, Json)], key: &str) -> Option<&'a Json> {
            m.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v)
        }
        let json = parse(text).map_err(|e| bad(format!("config.json: {}", e.0)))?;
        let Json::Object(top) = &json else {
            return Err(bad("config.json: not an object"));
        };
        let Some(Json::Object(d)) = find(top, "dflash_config") else {
            return Err(bad("missing dflash_config object"));
        };
        let u = |m: &[(String, Json)], key: &str| -> Result<usize, Refusal> {
            match find(m, key) {
                Some(Json::Number(s)) => s
                    .parse::<usize>()
                    .map_err(|_| bad(format!("invalid usize {key}={s}"))),
                _ => Err(bad(format!("missing usize {key}"))),
            }
        };
        let f = |m: &[(String, Json)], key: &str| -> Result<f32, Refusal> {
            match find(m, key) {
                Some(Json::Number(s)) => s
                    .parse::<f32>()
                    .map_err(|_| bad(format!("invalid f32 {key}={s}"))),
                _ => Err(bad(format!("missing f32 {key}"))),
            }
        };
        let Some(Json::Array(taps_arr)) = find(d, "target_layer_ids") else {
            return Err(bad("missing target_layer_ids"));
        };
        if taps_arr.len() != 4 {
            return Err(bad("expected exactly 4 target_layer_ids"));
        }
        let mut target_layer_ids = [0_usize; 4];
        for (dst, item) in target_layer_ids.iter_mut().zip(taps_arr) {
            let Json::Number(s) = item else {
                return Err(bad("invalid target_layer_ids entry"));
            };
            *dst = s
                .parse::<usize>()
                .map_err(|_| bad("invalid target_layer_ids entry"))?;
        }
        let rope_theta = match find(top, "rope_parameters") {
            Some(Json::Object(rp)) => f(rp, "rope_theta").unwrap_or(10_000.0_f32),
            _ => f(top, "rope_theta").unwrap_or(10_000.0_f32),
        };
        let selector_softcap = f(d, "final_logit_softcapping").unwrap_or(0.0_f32);

        let cfg = Self {
            num_layers: u(top, "num_hidden_layers")?,
            num_heads: u(top, "num_attention_heads")?,
            num_kv_heads: u(top, "num_key_value_heads")?,
            head_dim: u(top, "head_dim")?,
            hidden: u(top, "hidden_size")?,
            ffn: u(top, "intermediate_size")?,
            sliding_window: u(top, "sliding_window")?,
            block_size: u(d, "block_size")?,
            mask_token_id: u32::try_from(u(d, "mask_token_id")?).map_err(|_| Refusal::Size)?,
            conv_group_size: u(d, "conv_group_size")?,
            selector_rank: u(d, "selector_rank")?,
            selector_top_k: u(d, "selector_top_k")?,
            target_layer_ids,
            rope_theta,
            rms_norm_eps: f(top, "rms_norm_eps")?,
            selector_softcap,
            vocab_size: u(top, "vocab_size")?,
        };
        if cfg.head_dim != 128
            || cfg.block_size < 2
            || cfg.block_size > 8
            || !cfg.hidden.is_multiple_of(cfg.conv_group_size)
            || !cfg.num_heads.is_multiple_of(cfg.num_kv_heads)
            || cfg.selector_rank == 0
            || !cfg.selector_rank.is_multiple_of(32)
            || cfg.selector_rank > 256
            || cfg.selector_top_k == 0
            || cfg.selector_top_k > 16
        {
            return Err(bad("unsupported DFlash2 geometry"));
        }
        Ok(cfg)
    }

    /// Number of dynamic conv groups (`hidden / conv_group_size`, `144`).
    #[must_use]
    pub const fn conv_groups(&self) -> usize {
        self.hidden / self.conv_group_size
    }

    /// Context KV ring size (`sliding_window + block_size`, aligned to 128).
    #[must_use]
    pub const fn kv_ring(&self) -> usize {
        (self.sliding_window + self.block_size).div_ceil(128) * 128
    }

    /// Number of drafted tokens per block (`block_size - 1`, `7`).
    #[must_use]
    pub const fn draft_slots(&self) -> usize {
        self.block_size - 1
    }
}

/// One dynamic 2-tap grouped block convolution (`attention_conv` or `mlp_conv`).
#[derive(Clone, Debug)]
pub struct DFlash2ConvHost {
    /// `[2, 2, hidden]` BF16 base kernel (`[side][tap][ch]`).
    pub base_kernel: Vec<u16>,
    /// `[4 * groups, hidden]` BF16 dynamic kernel projection (`[576, 2304]`).
    pub kernel_proj: Bf16Host,
}

/// One `DFlash2` transformer layer on the host.
#[derive(Clone, Debug)]
pub struct DFlash2LayerHost {
    /// `[hidden]` BF16 `input_layernorm.weight`.
    pub input_norm: Vec<u16>,
    /// `[hidden]` BF16 `post_attention_layernorm.weight`.
    pub post_norm: Vec<u16>,
    /// `[head_dim]` BF16 `self_attn.q_norm.weight`.
    pub q_norm: Vec<u16>,
    /// `[head_dim]` BF16 `self_attn.k_norm.weight`.
    pub k_norm: Vec<u16>,
    /// Pre/post-attention 2-tap grouped conv.
    pub attn_conv: DFlash2ConvHost,
    /// Pre/post-MLP 2-tap grouped conv.
    pub mlp_conv: DFlash2ConvHost,
    /// NVFP4 `self_attn.q_proj` (`[heads * 128, hidden]`).
    pub q_proj: Nvfp4HostMatrix,
    /// NVFP4 `self_attn.k_proj` (`[kv_heads * 128, hidden]`).
    pub k_proj: Nvfp4HostMatrix,
    /// NVFP4 `self_attn.v_proj` (`[kv_heads * 128, hidden]`).
    pub v_proj: Nvfp4HostMatrix,
    /// NVFP4 `self_attn.o_proj` (`[hidden, heads * 128]`).
    pub o_proj: Nvfp4HostMatrix,
    /// NVFP4 `mlp.gate_proj` (`[ffn, hidden]`).
    pub gate_proj: Nvfp4HostMatrix,
    /// NVFP4 `mlp.up_proj` (`[ffn, hidden]`).
    pub up_proj: Nvfp4HostMatrix,
    /// NVFP4 `mlp.down_proj` (`[hidden, ffn]`).
    pub down_proj: Nvfp4HostMatrix,
}

/// Validated `32K` shortlist vocabulary IDs loaded from `df2-vocab-32k.u32`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DFlash2ShortlistIds {
    /// Sorted vocabulary IDs (`32,768`), each `< vocab_size`.
    pub vocab_ids: Vec<u32>,
}

impl DFlash2ShortlistIds {
    /// Load `df2-vocab-32k.u32` from `dflash_dir` (or its parent directory).
    ///
    /// # Errors
    ///
    /// I/O or validation errors as [`Refusal`].
    pub fn load(dflash_dir: &Path, vocab_size: usize) -> Result<Self, Refusal> {
        let direct = dflash_dir.join("df2-vocab-32k.u32");
        let path = if direct.exists() {
            direct
        } else if let Some(parent) = dflash_dir.parent() {
            parent.join("df2-vocab-32k.u32")
        } else {
            direct
        };
        let raw_ids =
            std::fs::read(&path).map_err(|e| bad(format!("read {}: {e}", path.display())))?;
        if !raw_ids.len().is_multiple_of(4) || raw_ids.is_empty() {
            return Err(bad("df2-vocab-32k.u32 invalid length"));
        }
        let vocab_ids: Vec<u32> = raw_ids
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b))
            .collect();
        for &id in &vocab_ids {
            if (id as usize) >= vocab_size {
                return Err(bad(format!("shortlist id {id} >= vocab_size {vocab_size}")));
            }
        }
        Ok(Self { vocab_ids })
    }
}

/// Complete host weights for the NVFP4 `DFlash2` drafter.
#[derive(Clone, Debug)]
pub struct DFlash2HostWeights {
    /// Parsed hyperparameters.
    pub cfg: DFlash2Config,
    /// NVFP4 `fc` (`[hidden, 4 * hidden]`).
    pub fc: Nvfp4HostMatrix,
    /// `[hidden]` BF16 `hidden_norm.weight`.
    pub hidden_norm: Vec<u16>,
    /// `[hidden]` BF16 final `norm.weight`.
    pub norm: Vec<u16>,
    /// Five bidirectional layers.
    pub layers: Vec<DFlash2LayerHost>,
    /// NVFP4 `candidate_selector.hidden_projection` (`[rank, hidden]`).
    pub selector_proj: Nvfp4HostMatrix,
    /// `[vocab_size, rank]` BF16 `candidate_selector.predecessor_codebook`.
    pub pred_codebook: Vec<u16>,
    /// `[vocab_size, rank]` BF16 `candidate_selector.successor_codebook`.
    pub succ_codebook: Vec<u16>,
}

fn read_nvfp4(
    sh: &mut Shard,
    stem: &str,
    rows: usize,
    k: usize,
) -> Result<Nvfp4HostMatrix, Refusal> {
    let (_, packed) = st_read(
        sh,
        &format!("{stem}.weight"),
        &[SafeDtype::U8],
        &[rows, k / 2],
    )?;
    let (_, scales) = st_read(
        sh,
        &format!("{stem}.weight_scale"),
        &[SafeDtype::F8E4M3],
        &[rows, k / 16],
    )?;
    let (_, g_raw) = st_read(
        sh,
        &format!("{stem}.weight_scale_2"),
        &[SafeDtype::F32],
        &[1],
    )?;
    let g_bytes: [u8; 4] = g_raw
        .try_into()
        .map_err(|_| bad(format!("{stem}.weight_scale_2 invalid byte count")))?;
    let g_scale = f32::from_le_bytes(g_bytes);
    if !g_scale.is_finite() || g_scale <= 0.0 {
        return Err(bad(format!("{stem}.weight_scale_2 invalid scalar")));
    }
    nvfp4_from_safetensors(rows, k, &packed, &scales, g_scale)
}

fn read_bf16_vec(sh: &mut Shard, name: &str, expected: &[usize]) -> Result<Vec<u16>, Refusal> {
    let (_, raw) = st_read(sh, name, &[SafeDtype::BF16], expected)?;
    Ok(raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes(*b))
        .collect())
}

impl DFlash2HostWeights {
    /// Load `config.json` and `model.safetensors` from `dflash_dir`.
    ///
    /// # Errors
    ///
    /// I/O, JSON, safetensors, or shape errors as [`Refusal`].
    pub fn load(dflash_dir: &Path) -> Result<Self, Refusal> {
        let cfg_text = std::fs::read_to_string(dflash_dir.join("config.json"))
            .map_err(|e| bad(format!("read dflash2/config.json: {e}")))?;
        let cfg = DFlash2Config::from_json(&cfg_text)?;
        let mut sh: Shard = SafetensorsShard::open(&dflash_dir.join("model.safetensors"))?;

        let h = cfg.hidden;
        let qw = cfg.num_heads * cfg.head_dim;
        let kvw = cfg.num_kv_heads * cfg.head_dim;
        let ffn = cfg.ffn;
        let groups = cfg.conv_groups();

        let fc = read_nvfp4(&mut sh, "fc", h, 4 * h)?;
        let hidden_norm = read_bf16_vec(&mut sh, "hidden_norm.weight", &[h])?;
        let norm = read_bf16_vec(&mut sh, "norm.weight", &[h])?;

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let lp = format!("layers.{i}");
            let load_conv = |sh: &mut Shard, kind: &str| -> Result<DFlash2ConvHost, Refusal> {
                let base_kernel =
                    read_bf16_vec(sh, &format!("{lp}.{kind}.base_kernel"), &[2, 2, h])?;
                let kernel_proj = st_bf16(
                    sh,
                    &format!("{lp}.{kind}.kernel_projection.weight"),
                    4 * groups,
                    h,
                )?;
                Ok(DFlash2ConvHost {
                    base_kernel,
                    kernel_proj,
                })
            };
            layers.push(DFlash2LayerHost {
                input_norm: read_bf16_vec(&mut sh, &format!("{lp}.input_layernorm.weight"), &[h])?,
                post_norm: read_bf16_vec(
                    &mut sh,
                    &format!("{lp}.post_attention_layernorm.weight"),
                    &[h],
                )?,
                q_norm: read_bf16_vec(
                    &mut sh,
                    &format!("{lp}.self_attn.q_norm.weight"),
                    &[cfg.head_dim],
                )?,
                k_norm: read_bf16_vec(
                    &mut sh,
                    &format!("{lp}.self_attn.k_norm.weight"),
                    &[cfg.head_dim],
                )?,
                attn_conv: load_conv(&mut sh, "attention_conv")?,
                mlp_conv: load_conv(&mut sh, "mlp_conv")?,
                q_proj: read_nvfp4(&mut sh, &format!("{lp}.self_attn.q_proj"), qw, h)?,
                k_proj: read_nvfp4(&mut sh, &format!("{lp}.self_attn.k_proj"), kvw, h)?,
                v_proj: read_nvfp4(&mut sh, &format!("{lp}.self_attn.v_proj"), kvw, h)?,
                o_proj: read_nvfp4(&mut sh, &format!("{lp}.self_attn.o_proj"), h, qw)?,
                gate_proj: read_nvfp4(&mut sh, &format!("{lp}.mlp.gate_proj"), ffn, h)?,
                up_proj: read_nvfp4(&mut sh, &format!("{lp}.mlp.up_proj"), ffn, h)?,
                down_proj: read_nvfp4(&mut sh, &format!("{lp}.mlp.down_proj"), h, ffn)?,
            });
        }

        let selector_proj = read_nvfp4(
            &mut sh,
            "candidate_selector.hidden_projection",
            cfg.selector_rank,
            h,
        )?;
        let pred_codebook = read_bf16_vec(
            &mut sh,
            "candidate_selector.predecessor_codebook",
            &[cfg.vocab_size, cfg.selector_rank],
        )?;
        let succ_codebook = read_bf16_vec(
            &mut sh,
            "candidate_selector.successor_codebook",
            &[cfg.vocab_size, cfg.selector_rank],
        )?;

        Ok(Self {
            cfg,
            fc,
            hidden_norm,
            norm,
            layers,
            selector_proj,
            pred_codebook,
            succ_codebook,
        })
    }
}

/// Exact CPU `f32` GEMV for a `ModelOpt` [`Nvfp4HostMatrix`]: `y = W x`.
#[must_use]
pub fn nvfp4_gemv_cpu(w: &Nvfp4HostMatrix, x: &[f32]) -> Vec<f32> {
    let rows = w.rows();
    let k = w.k();
    let ng = k / 16;
    let packed = w.packed();
    let scales = w.scales();
    let gs = w.global_scale();
    let mut out = vec![0.0_f32; rows];
    for (r, dst) in out.iter_mut().enumerate() {
        let mut acc = 0.0_f64;
        let w_row = r * (k / 8);
        let s_row = r * ng;
        for g in 0..ng {
            let sc = f64::from(e4m3_to_f32(scales[s_row + g])) * f64::from(gs);
            let mut blk = 0.0_f64;
            for half in 0..2 {
                let word = packed[w_row + g * 2 + half];
                let col0 = g * 16 + half * 8;
                for nib in 0..8 {
                    let code = ((word >> (nib * 4)) & 0xF) as usize;
                    blk += f64::from(E2M1_F32[code]) * f64::from(x[col0 + nib]);
                }
            }
            acc += blk * sc;
        }
        *dst = acc as f32;
    }
    out
}

/// Exact CPU `f32` GEMV for a BF16 [`Bf16Host`]: `y = W x`.
#[must_use]
pub fn bf16_gemv_cpu(w: &Bf16Host, x: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0_f32; w.rows];
    for (r, dst) in out.iter_mut().enumerate() {
        let mut acc = 0.0_f64;
        let base = r * w.k;
        for (c, &xv) in x.iter().enumerate().take(w.k) {
            acc += f64::from(bf16_to_f32(w.bits[base + c])) * f64::from(xv);
        }
        *dst = acc as f32;
    }
    out
}

/// Exact CPU `RMSNorm` with BF16 weights.
#[must_use]
pub fn rmsnorm_bf16_cpu(x: &[f32], w_bf16: &[u16], eps: f32) -> Vec<f32> {
    let n = x.len();
    let mut ss = 0.0_f64;
    for &v in x {
        ss += f64::from(v) * f64::from(v);
    }
    let inv = 1.0 / (ss / n as f64 + f64::from(eps)).sqrt();
    x.iter()
        .zip(w_bf16)
        .map(|(&v, &wb)| (f64::from(v) * inv * f64::from(bf16_to_f32(wb))) as f32)
        .collect()
}

/// Apply per-head `RMSNorm` + half-split `RoPE` (`theta`) to a `[heads, 128]` vector.
#[must_use]
pub fn head_norm_rope_cpu(
    src: &[f32],
    w_bf16: &[u16],
    heads: usize,
    pos: usize,
    eps: f32,
    theta: f32,
) -> Vec<f32> {
    let d = 128_usize;
    let mut out = vec![0.0_f32; heads * d];
    for h in 0..heads {
        let s = &src[h * d..(h + 1) * d];
        let normed = rmsnorm_bf16_cpu(s, w_bf16, eps);
        let dst = &mut out[h * d..(h + 1) * d];
        for i in 0..64 {
            let angle = (pos as f64) / f64::from(theta).powf((2 * i) as f64 / 128.0);
            let c = angle.cos();
            let sn = angle.sin();
            let lo = f64::from(normed[i]);
            let hi = f64::from(normed[i + 64]);
            dst[i] = (lo * c - hi * sn) as f32;
            dst[i + 64] = (hi * c + lo * sn) as f32;
        }
    }
    out
}

/// Two-tap grouped dynamic block convolution (`side = 0` prepare, `side = 1` finish).
#[must_use]
pub fn df2_conv_cpu(
    x: &[f32],
    dyn_coeff: &[f32],
    base_bf16: &[u16],
    rows: usize,
    hidden: usize,
    block: usize,
    groups: usize,
    side: usize,
) -> Vec<f32> {
    let group_size = hidden / groups;
    let mut out = vec![0.0_f32; rows * hidden];
    for r in 0..rows {
        let d_off = r * 4 * groups + side * 2 * groups;
        for ch in 0..hidden {
            let g = ch / group_size;
            let c0 = bf16_to_f32(base_bf16[(side * 2) * hidden + ch]) + dyn_coeff[d_off + g];
            let c1 = bf16_to_f32(base_bf16[(side * 2 + 1) * hidden + ch])
                + dyn_coeff[d_off + groups + g];
            let mut y = c0 * x[r * hidden + ch];
            if r % block >= 1 {
                y += c1 * x[(r - 1) * hidden + ch];
            }
            out[r * hidden + ch] = y;
        }
    }
    out
}

/// Exact CPU reference for `df2_topk16`: top-K unary candidates per row with
/// lowest-index tie-breaking, mapped through `shortlist_ids`.
#[must_use]
pub fn df2_topk_cpu(
    logits: &[f32],
    shortlist_ids: &[u32],
    rows: usize,
    k: usize,
) -> (Vec<f32>, Vec<u32>) {
    let n = shortlist_ids.len();
    let mut vals = vec![0.0_f32; rows * k];
    let mut ids = vec![u32::MAX; rows * k];
    for r in 0..rows {
        let row = &logits[r * n..(r + 1) * n];
        let mut picked = Vec::with_capacity(k);
        for j in 0..k {
            let mut best_v = f32::NEG_INFINITY;
            let mut best_i = usize::MAX;
            for (i, &v) in row.iter().enumerate() {
                if picked.contains(&i) {
                    continue;
                }
                if v > best_v || (v.to_bits() == best_v.to_bits() && i < best_i) {
                    best_v = v;
                    best_i = i;
                }
            }
            picked.push(best_i);
            vals[r * k + j] = best_v;
            ids[r * k + j] = if best_i < n {
                shortlist_ids[best_i]
            } else {
                u32::MAX
            };
        }
    }
    (vals, ids)
}

/// Exact CPU reference for `df2_walk`: low-rank candidate selector greedy walk
/// starting from `anchor_token`, with optional `after_correction` softcap
/// (`softcap <= 0.0` disables softcapping).
#[must_use]
pub fn df2_walk_cpu(
    anchor_token: u32,
    uv: &[f32],
    ui: &[u32],
    hp: &[f32],
    pred_bf16: &[u16],
    succ_bf16: &[u16],
    slots: usize,
    rank: usize,
    top: usize,
    vocab: usize,
    softcap: f32,
) -> Vec<u32> {
    let mut seq = Vec::with_capacity(1 + slots);
    seq.push(anchor_token);
    let mut prev = anchor_token;
    for e in 0..slots {
        if (prev as usize) >= vocab {
            seq.push(u32::MAX);
            continue;
        }
        let p_row = &pred_bf16[(prev as usize) * rank..(prev as usize + 1) * rank];
        let h_row = &hp[e * rank..(e + 1) * rank];
        let mut best = f64::NEG_INFINITY;
        let mut best_id = u32::MAX;
        for c in 0..top {
            let cand = ui[e * top + c];
            if (cand as usize) >= vocab {
                continue;
            }
            let s_row = &succ_bf16[(cand as usize) * rank..(cand as usize + 1) * rank];
            let mut dot = 0.0_f64;
            for d in 0..rank {
                dot += f64::from(bf16_to_f32(p_row[d]))
                    * f64::from(h_row[d])
                    * f64::from(bf16_to_f32(s_row[d]));
            }
            let mut score = f64::from(uv[e * top + c]) + dot;
            if softcap > 0.0 {
                let sc = f64::from(softcap);
                score = sc * (score / sc).tanh();
            }
            if score.is_finite() && score > best {
                best = score;
                best_id = cand;
            }
        }
        prev = best_id;
        seq.push(prev);
    }
    seq
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "validates real bundled DFlash2 NVFP4 weights and CPU reference helpers"
)]
mod tests {
    use super::*;

    #[test]
    fn dflash2_loads_real_nvfp4_weights_and_shortlist_ids() {
        let Some(df_dir_buf) =
            std::env::var_os("SLIPSTONE_TEST_DFLASH2_DIR").map(std::path::PathBuf::from)
        else {
            return;
        };
        let df_dir = df_dir_buf.as_path();
        if !df_dir.join("model.safetensors").exists() {
            eprintln!("DFlash2 weights not present: skipped");
            return;
        }
        let w = DFlash2HostWeights::load(df_dir).unwrap();
        assert_eq!(w.cfg.num_layers, 5);
        assert_eq!(w.cfg.hidden, 2304);
        assert_eq!(w.cfg.ffn, 6912);
        assert_eq!(w.cfg.block_size, 8);
        assert_eq!(w.cfg.mask_token_id, 200_056);
        assert_eq!(w.cfg.target_layer_ids, [5, 23, 41, 48]);
        assert_eq!(w.layers.len(), 5);

        let shortlist = DFlash2ShortlistIds::load(df_dir, w.cfg.vocab_size).unwrap();
        assert_eq!(shortlist.vocab_ids.len(), 32_768);
        // Real Blackwell Q3-attn8 checkpoints trim unused padded lm_head rows
        // (200,058 vs 201,024); shortlist IDs must all stay < 200,058.
        let trimmed = DFlash2ShortlistIds::load(df_dir, 200_058).unwrap();
        assert_eq!(trimmed.vocab_ids, shortlist.vocab_ids);
        assert!(DFlash2ShortlistIds::load(df_dir, 200_057).is_err());

        // Smoke-check NVFP4 fc projection on a deterministic non-zero tap vector.
        let taps: Vec<f32> = (0..4 * w.cfg.hidden)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.01)
            .collect();
        let ctx_raw = nvfp4_gemv_cpu(&w.fc, &taps);
        let ctx_h = rmsnorm_bf16_cpu(&ctx_raw, &w.hidden_norm, w.cfg.rms_norm_eps);
        assert!(ctx_h.iter().all(|v| v.is_finite()));
        let l2: f32 = ctx_h.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(l2 > 1.0, "unexpected near-zero ctx_h l2={l2}");
    }

    #[test]
    fn dflash2_walk_softcap_zero_avoids_large_logit_saturation() {
        // Two candidates with huge unary logits: softcap=30 saturates tanh(s/30)
        // in f32 (losing the ordering between 300 and 350 if computed in f32),
        // while softcap=0 preserves exact ordering.
        let uv = [300.0_f32, 350.0];
        let ui = [1_u32, 2];
        let hp = vec![0.0_f32; 32];
        let cb = vec![0_u16; 4 * 32];
        let seq = df2_walk_cpu(0, &uv, &ui, &hp, &cb, &cb, 1, 32, 2, 4, 0.0);
        assert_eq!(seq, vec![0, 2]);
    }
}
