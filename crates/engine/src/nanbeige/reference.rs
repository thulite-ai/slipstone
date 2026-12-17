//! Exact CPU `f64`-accumulated reference engines for **`Nanbeige`**
//! parameter-free Looped Transformers and **`DFlash2`** block-diffusion
//! speculative drafters.
//!
//! Used as the bit-exact numerical oracle for CUDA PTX (`sm_80`) and Apple
//! Silicon Metal 4 MSL verification tests.
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::doc_markdown,
    clippy::indexing_slicing,
    clippy::integer_division,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "validated model dimensions in reference loops"
)]

use std::io::{Read, Seek};

use crate::Refusal;
use crate::inkling2::shape;
use crate::inkling2::weights::GgufFile;

use super::config::{DFlash2GgufConfig, NanbeigeConfig};
use super::quant::{GgmlQuantMatrix, read_gguf_f32_vec};

/// Host weights for one physical `Nanbeige` decoder layer (`0..n_layers`).
#[derive(Clone, Debug)]
pub struct NanbeigeLayerHost {
    /// Pre-attention RMSNorm (`[hidden]`).
    pub attn_norm: Vec<f32>,
    /// Query projection (`[q_width, hidden]`).
    pub attn_q: GgmlQuantMatrix,
    /// Key projection (`[kv_width, hidden]`).
    pub attn_k: GgmlQuantMatrix,
    /// Value projection (`[kv_width, hidden]`).
    pub attn_v: GgmlQuantMatrix,
    /// Output projection (`[hidden, q_width]`).
    pub attn_output: GgmlQuantMatrix,
    /// Pre-FFN RMSNorm (`[hidden]`).
    pub ffn_norm: Vec<f32>,
    /// SwiGLU gate projection (`[ffn, hidden]`).
    pub ffn_gate: GgmlQuantMatrix,
    /// SwiGLU up projection (`[ffn, hidden]`).
    pub ffn_up: GgmlQuantMatrix,
    /// SwiGLU down projection (`[hidden, ffn]`).
    pub ffn_down: GgmlQuantMatrix,
}

/// Complete host weights for a `Nanbeige` Looped Transformer.
#[derive(Clone, Debug)]
pub struct NanbeigeHostWeights {
    /// Validated configuration.
    pub cfg: NanbeigeConfig,
    /// Token embedding table (`[vocab, hidden]`).
    pub token_embd: GgmlQuantMatrix,
    /// Physical transformer layers (`cfg.n_layers`).
    pub layers: Vec<NanbeigeLayerHost>,
    /// Final (and inter-loop when `!skip_loop_final_norm`) RMSNorm (`[hidden]`).
    pub output_norm: Vec<f32>,
    /// Optional untied LM head (`[vocab, hidden]`); `None` when tied to `token_embd`.
    pub output: Option<GgmlQuantMatrix>,
}

impl NanbeigeHostWeights {
    /// Load all physical tensors from an opened `Nanbeige` [`GgufFile`].
    ///
    /// # Errors
    /// Returns [`Refusal::Shape`] if any tensor is missing, mistyped, or misshapen.
    pub fn from_gguf<R: Read + Seek>(gguf: &mut GgufFile<R>) -> Result<Self, Refusal> {
        let cfg = NanbeigeConfig::from_gguf(gguf)?;
        let h = cfg.hidden_size;
        let qw = cfg.q_width();
        let kvw = cfg.kv_width();
        let ffn = cfg.ffn_size;

        let token_embd = GgmlQuantMatrix::read_gguf(gguf, "token_embd.weight", cfg.vocab_size, h)?;
        let output_norm = read_gguf_f32_vec(gguf, "output_norm.weight", h)?;
        let output = if cfg.tie_word_embeddings {
            None
        } else {
            Some(GgmlQuantMatrix::read_gguf(
                gguf,
                "output.weight",
                cfg.vocab_size,
                h,
            )?)
        };

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            layers.push(NanbeigeLayerHost {
                attn_norm: read_gguf_f32_vec(gguf, &format!("blk.{i}.attn_norm.weight"), h)?,
                attn_q: GgmlQuantMatrix::read_gguf(gguf, &format!("blk.{i}.attn_q.weight"), qw, h)?,
                attn_k: GgmlQuantMatrix::read_gguf(
                    gguf,
                    &format!("blk.{i}.attn_k.weight"),
                    kvw,
                    h,
                )?,
                attn_v: GgmlQuantMatrix::read_gguf(
                    gguf,
                    &format!("blk.{i}.attn_v.weight"),
                    kvw,
                    h,
                )?,
                attn_output: GgmlQuantMatrix::read_gguf(
                    gguf,
                    &format!("blk.{i}.attn_output.weight"),
                    h,
                    qw,
                )?,
                ffn_norm: read_gguf_f32_vec(gguf, &format!("blk.{i}.ffn_norm.weight"), h)?,
                ffn_gate: GgmlQuantMatrix::read_gguf(
                    gguf,
                    &format!("blk.{i}.ffn_gate.weight"),
                    ffn,
                    h,
                )?,
                ffn_up: GgmlQuantMatrix::read_gguf(
                    gguf,
                    &format!("blk.{i}.ffn_up.weight"),
                    ffn,
                    h,
                )?,
                ffn_down: GgmlQuantMatrix::read_gguf(
                    gguf,
                    &format!("blk.{i}.ffn_down.weight"),
                    h,
                    ffn,
                )?,
            });
        }

        Ok(Self {
            cfg,
            token_embd,
            layers,
            output_norm,
            output,
        })
    }

    /// Reference to the LM head weight matrix (or tied `token_embd`).
    #[must_use]
    pub fn lm_head(&self) -> &GgmlQuantMatrix {
        self.output.as_ref().unwrap_or(&self.token_embd)
    }
}

/// Host weights for one `DFlash2` bidirectional drafter layer (`0..n_layers`).
#[derive(Clone, Debug)]
pub struct DFlash2LayerHost {
    /// Pre-attention RMSNorm (`[hidden]`).
    pub attn_norm: Vec<f32>,
    /// Attention dynamic conv base kernel (`[2, 2, hidden]` flat: `side * 2 * hidden + tap * hidden + ch`).
    pub attn_conv_base: Vec<f32>,
    /// Attention dynamic conv projection (`[4 * groups, hidden]`).
    pub attn_conv_proj: GgmlQuantMatrix,
    /// Per-head Q RMSNorm (`[head_dim]`).
    pub attn_q_norm: Vec<f32>,
    /// Per-head K RMSNorm (`[head_dim]`).
    pub attn_k_norm: Vec<f32>,
    /// Q projection (`[q_width, hidden]`).
    pub attn_q: GgmlQuantMatrix,
    /// K projection (`[kv_width, hidden]`).
    pub attn_k: GgmlQuantMatrix,
    /// V projection (`[kv_width, hidden]`).
    pub attn_v: GgmlQuantMatrix,
    /// Output projection (`[hidden, q_width]`).
    pub attn_output: GgmlQuantMatrix,
    /// Pre-FFN RMSNorm (`[hidden]`).
    pub ffn_norm: Vec<f32>,
    /// FFN dynamic conv base kernel (`[2, 2, hidden]`).
    pub ffn_conv_base: Vec<f32>,
    /// FFN dynamic conv projection (`[4 * groups, hidden]`).
    pub ffn_conv_proj: GgmlQuantMatrix,
    /// SwiGLU gate projection (`[ffn, hidden]`).
    pub ffn_gate: GgmlQuantMatrix,
    /// SwiGLU up projection (`[ffn, hidden]`).
    pub ffn_up: GgmlQuantMatrix,
    /// SwiGLU down projection (`[hidden, ffn]`).
    pub ffn_down: GgmlQuantMatrix,
}

/// Complete host weights for an official `DFlash2` GGUF drafter.
#[derive(Clone, Debug)]
pub struct DFlash2GgufHostWeights {
    /// Validated drafter configuration.
    pub cfg: DFlash2GgufConfig,
    /// Target-feature fusion projection (`[hidden, n_taps * hidden]`).
    pub fc: GgmlQuantMatrix,
    /// Post-`fc` encoder RMSNorm (`[hidden]`).
    pub enc_output_norm: Vec<f32>,
    /// Final decoder RMSNorm (`[hidden]`).
    pub output_norm: Vec<f32>,
    /// Optional anchor embedding norm (`token_embd_norm.weight`, `[hidden]`).
    pub tok_norm: Option<Vec<f32>>,
    /// Bidirectional draft layers (`cfg.n_layers`).
    pub layers: Vec<DFlash2LayerHost>,
    /// Candidate selector hidden projection (`[rank, hidden]`).
    pub selector_hidden: GgmlQuantMatrix,
    /// Candidate selector predecessor codebook (`[vocab, rank]`).
    pub selector_predecessor: GgmlQuantMatrix,
    /// Candidate selector successor codebook (`[vocab, rank]`).
    pub selector_successor: GgmlQuantMatrix,
}

impl DFlash2GgufHostWeights {
    /// Stream all tensors from an opened `DFlash2` [`GgufFile`] and validate
    /// against `target_vocab_size`.
    ///
    /// # Errors
    /// Returns [`Refusal::Shape`] if any tensor is missing, mistyped, or misshapen.
    pub fn from_gguf<R: Read + Seek>(
        gguf: &mut GgufFile<R>,
        target_vocab_size: usize,
    ) -> Result<Self, Refusal> {
        let cfg = DFlash2GgufConfig::from_gguf(gguf)?;
        let h = cfg.hidden_size;
        let qw = cfg.q_width();
        let kvw = cfg.kv_width();
        let ffn = cfg.ffn_size;
        let conv_proj_w = cfg.conv_proj_width();
        let conv_base_n = 2 * cfg.conv_kernel_size * h;

        let fc = GgmlQuantMatrix::read_gguf(gguf, "fc.weight", h, cfg.fc_in_width())?;
        let enc_output_norm = read_gguf_f32_vec(gguf, "enc.output_norm.weight", h)?;
        let output_norm = read_gguf_f32_vec(gguf, "output_norm.weight", h)?;
        let tok_norm = if gguf.tensor("token_embd_norm.weight").is_ok() {
            Some(read_gguf_f32_vec(gguf, "token_embd_norm.weight", h)?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            layers.push(DFlash2LayerHost {
                attn_norm: read_gguf_f32_vec(gguf, &format!("blk.{i}.attn_norm.weight"), h)?,
                attn_conv_base: read_gguf_f32_vec(
                    gguf,
                    &format!("blk.{i}.attn_conv_base"),
                    conv_base_n,
                )?,
                attn_conv_proj: GgmlQuantMatrix::read_gguf(
                    gguf,
                    &format!("blk.{i}.attn_conv_proj.weight"),
                    conv_proj_w,
                    h,
                )?,
                attn_q_norm: read_gguf_f32_vec(
                    gguf,
                    &format!("blk.{i}.attn_q_norm.weight"),
                    cfg.head_dim,
                )?,
                attn_k_norm: read_gguf_f32_vec(
                    gguf,
                    &format!("blk.{i}.attn_k_norm.weight"),
                    cfg.head_dim,
                )?,
                attn_q: GgmlQuantMatrix::read_gguf(gguf, &format!("blk.{i}.attn_q.weight"), qw, h)?,
                attn_k: GgmlQuantMatrix::read_gguf(
                    gguf,
                    &format!("blk.{i}.attn_k.weight"),
                    kvw,
                    h,
                )?,
                attn_v: GgmlQuantMatrix::read_gguf(
                    gguf,
                    &format!("blk.{i}.attn_v.weight"),
                    kvw,
                    h,
                )?,
                attn_output: GgmlQuantMatrix::read_gguf(
                    gguf,
                    &format!("blk.{i}.attn_output.weight"),
                    h,
                    qw,
                )?,
                ffn_norm: read_gguf_f32_vec(gguf, &format!("blk.{i}.ffn_norm.weight"), h)?,
                ffn_conv_base: read_gguf_f32_vec(
                    gguf,
                    &format!("blk.{i}.ffn_conv_base"),
                    conv_base_n,
                )?,
                ffn_conv_proj: GgmlQuantMatrix::read_gguf(
                    gguf,
                    &format!("blk.{i}.ffn_conv_proj.weight"),
                    conv_proj_w,
                    h,
                )?,
                ffn_gate: GgmlQuantMatrix::read_gguf(
                    gguf,
                    &format!("blk.{i}.ffn_gate.weight"),
                    ffn,
                    h,
                )?,
                ffn_up: GgmlQuantMatrix::read_gguf(
                    gguf,
                    &format!("blk.{i}.ffn_up.weight"),
                    ffn,
                    h,
                )?,
                ffn_down: GgmlQuantMatrix::read_gguf(
                    gguf,
                    &format!("blk.{i}.ffn_down.weight"),
                    h,
                    ffn,
                )?,
            });
        }

        let selector_hidden =
            GgmlQuantMatrix::read_gguf(gguf, "selector_hidden.weight", cfg.selector_rank, h)?;
        let selector_predecessor = GgmlQuantMatrix::read_gguf(
            gguf,
            "selector_predecessor.weight",
            target_vocab_size,
            cfg.selector_rank,
        )?;
        let selector_successor = GgmlQuantMatrix::read_gguf(
            gguf,
            "selector_successor.weight",
            target_vocab_size,
            cfg.selector_rank,
        )?;

        Ok(Self {
            cfg,
            fc,
            enc_output_norm,
            output_norm,
            tok_norm,
            layers,
            selector_hidden,
            selector_predecessor,
            selector_successor,
        })
    }
}

/// Exact `f64`-accumulated `RMSNorm`: `x[i] / sqrt(mean(x^2) + eps) * w[i]`.
#[must_use]
pub fn rmsnorm_f64(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mut ss = 0.0_f64;
    for &v in x {
        ss += f64::from(v) * f64::from(v);
    }
    let inv = 1.0 / (ss / x.len() as f64 + f64::from(eps)).sqrt();
    x.iter()
        .zip(w)
        .map(|(&v, &wv)| (f64::from(v) * inv * f64::from(wv)) as f32)
        .collect()
}

/// Apply `NORM` (Llama interleaved pair `(2i, 2i+1)`) RoPE in-place to
/// `[heads, head_dim]` at position `pos`.
pub fn apply_rope_norm(vec: &mut [f32], heads: usize, head_dim: usize, pos: usize, theta: f32) {
    let half = head_dim / 2;
    let theta_f64 = f64::from(theta);
    let pos_f64 = pos as f64;
    for h in 0..heads {
        let base = h * head_dim;
        for i in 0..half {
            let freq = theta_f64.powf(-((2 * i) as f64) / head_dim as f64);
            let angle = pos_f64 * freq;
            let (sn, cs) = angle.sin_cos();
            let x0 = f64::from(vec[base + 2 * i]);
            let x1 = f64::from(vec[base + 2 * i + 1]);
            vec[base + 2 * i] = (x0 * cs - x1 * sn) as f32;
            vec[base + 2 * i + 1] = (x0 * sn + x1 * cs) as f32;
        }
    }
}

/// Apply `NEOX` (half-split `(i, i + head_dim/2)`) RoPE in-place to
/// `[heads, head_dim]` at position `pos`.
pub fn apply_rope_neox(vec: &mut [f32], heads: usize, head_dim: usize, pos: usize, theta: f32) {
    let half = head_dim / 2;
    let theta_f64 = f64::from(theta);
    let pos_f64 = pos as f64;
    for h in 0..heads {
        let base = h * head_dim;
        for i in 0..half {
            let freq = theta_f64.powf(-((2 * i) as f64) / head_dim as f64);
            let angle = pos_f64 * freq;
            let (sn, cs) = angle.sin_cos();
            let lo = f64::from(vec[base + i]);
            let hi = f64::from(vec[base + half + i]);
            vec[base + i] = (lo * cs - hi * sn) as f32;
            vec[base + half + i] = (lo * sn + hi * cs) as f32;
        }
    }
}

/// Exact `f64` SwiGLU: `silu(gate) * up`.
#[must_use]
pub fn swiglu_f64(gate: &[f32], up: &[f32]) -> Vec<f32> {
    gate.iter()
        .zip(up)
        .map(|(&g, &u)| {
            let gf = f64::from(g);
            let silu = gf / (1.0 + (-gf).exp());
            (silu * f64::from(u)) as f32
        })
        .collect()
}

/// Two-tap grouped dynamic convolution for `DFlash2` (`side = 0` prepare, `side = 1` finish).
///
/// Layout matches GGUF `blk.i.{attn,ffn}_conv_base` (`[hidden, kernel=2, side=2]`)
/// and `conv_proj` output (`[groups, kernel=2, side=2]` per row).
#[must_use]
pub fn dflash2_conv_f64(
    x: &[f32],
    dyn_coeff: &[f32],
    base_f32: &[f32],
    rows: usize,
    hidden: usize,
    block_size: usize,
    groups: usize,
    side: usize,
) -> Vec<f32> {
    let group_size = hidden / groups;
    let mut out = vec![0.0_f32; rows * hidden];
    for r in 0..rows {
        let d_off = r * 4 * groups + side * 2 * groups;
        for ch in 0..hidden {
            let g = ch / group_size;
            let c0 =
                f64::from(base_f32[(side * 2) * hidden + ch]) + f64::from(dyn_coeff[d_off + g]);
            let c1 = f64::from(base_f32[(side * 2 + 1) * hidden + ch])
                + f64::from(dyn_coeff[d_off + groups + g]);
            let mut y = c0 * f64::from(x[r * hidden + ch]);
            if r % block_size >= 1 {
                y += c1 * f64::from(x[(r - 1) * hidden + ch]);
            }
            out[r * hidden + ch] = y as f32;
        }
    }
    out
}

/// CPU `f64` reference runner for a `Nanbeige` Parameter-Free Looped Transformer.
#[derive(Debug)]
pub struct NanbeigeRefEngine {
    /// Host weights.
    pub weights: NanbeigeHostWeights,
    /// Per-logical-layer K cache: `kv_k[il][pos]` has length `kv_width`.
    pub kv_k: Vec<Vec<Vec<f32>>>,
    /// Per-logical-layer V cache: `kv_v[il][pos]` has length `kv_width`.
    pub kv_v: Vec<Vec<Vec<f32>>>,
    /// Current KV sequence length.
    pub pos: usize,
}

impl NanbeigeRefEngine {
    /// Create a fresh reference engine with empty KV caches across all
    /// `n_layers * num_loops` logical layers.
    #[must_use]
    pub fn new(weights: NanbeigeHostWeights) -> Self {
        let total = weights.cfg.total_layers();
        Self {
            weights,
            kv_k: vec![Vec::new(); total],
            kv_v: vec![Vec::new(); total],
            pos: 0,
        }
    }

    /// Clear all KV caches and reset position to 0.
    pub fn reset(&mut self) {
        for layer in &mut self.kv_k {
            layer.clear();
        }
        for layer in &mut self.kv_v {
            layer.clear();
        }
        self.pos = 0;
    }

    /// Truncate KV caches back to `new_pos`.
    pub fn truncate(&mut self, new_pos: usize) {
        for layer in &mut self.kv_k {
            layer.truncate(new_pos);
        }
        for layer in &mut self.kv_v {
            layer.truncate(new_pos);
        }
        self.pos = self.pos.min(new_pos);
    }

    /// Run one token through all `n_layers * num_loops` logical layers,
    /// returning `(logits, tapped_features)` where `tapped_features` contains
    /// concatenated `inpL` vectors at every logical layer in `tap_layers`.
    ///
    /// # Errors
    /// Returns [`Refusal::Shape`] if `token >= vocab_size`.
    pub fn step_with_taps(
        &mut self,
        token: u32,
        tap_layers: &[usize],
    ) -> Result<(Vec<f32>, Vec<f32>), Refusal> {
        let cfg = &self.weights.cfg;
        let tok_idx = usize::try_from(token).map_err(|_| Refusal::Size)?;
        if tok_idx >= cfg.vocab_size {
            return Err(shape(
                "nanbeige ref",
                format!("token {token} >= vocab_size {}", cfg.vocab_size),
            ));
        }

        let h = cfg.hidden_size;
        let hd = cfg.head_dim;
        let group = cfg.gqa_group();
        let scale = 1.0_f64 / (hd as f64).sqrt();
        let cur_pos = self.pos;

        let mut hidden = vec![0.0_f32; h];
        self.weights
            .token_embd
            .dequant_row_into(tok_idx, &mut hidden)?;

        let mut taps = vec![0.0_f32; tap_layers.len() * h];

        for il in 0..cfg.total_layers() {
            for (ti, &want_il) in tap_layers.iter().enumerate() {
                if want_il == il {
                    taps[ti * h..(ti + 1) * h].copy_from_slice(&hidden);
                }
            }
            let phys = il % cfg.n_layers;
            let lw = &self.weights.layers[phys];

            let xn = rmsnorm_f64(&hidden, &lw.attn_norm, cfg.rms_norm_eps);
            let mut q = lw.attn_q.gemv_f64(&xn)?;
            let mut k = lw.attn_k.gemv_f64(&xn)?;
            let v = lw.attn_v.gemv_f64(&xn)?;

            apply_rope_norm(&mut q, cfg.n_heads, hd, cur_pos, cfg.rope_theta);
            apply_rope_norm(&mut k, cfg.n_kv_heads, hd, cur_pos, cfg.rope_theta);

            self.kv_k[il].push(k);
            self.kv_v[il].push(v);

            // Causal GQA attention over 0..=cur_pos in logical slot `il`
            let mut attn_concat = vec![0.0_f32; cfg.q_width()];
            let seq_len = self.kv_k[il].len();
            let mut scores = vec![0.0_f64; seq_len];
            for qh in 0..cfg.n_heads {
                let kvh = qh / group;
                let q_slice = &q[qh * hd..(qh + 1) * hd];
                let mut max_s = f64::NEG_INFINITY;
                for t in 0..seq_len {
                    let k_slice = &self.kv_k[il][t][kvh * hd..(kvh + 1) * hd];
                    let mut dot = 0.0_f64;
                    for d in 0..hd {
                        dot += f64::from(q_slice[d]) * f64::from(k_slice[d]);
                    }
                    let s = dot * scale;
                    scores[t] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut denom = 0.0_f64;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    denom += *s;
                }
                let inv_d = 1.0 / denom;
                let out_head = &mut attn_concat[qh * hd..(qh + 1) * hd];
                for d in 0..hd {
                    let mut acc = 0.0_f64;
                    for t in 0..seq_len {
                        acc += scores[t] * f64::from(self.kv_v[il][t][kvh * hd + d]);
                    }
                    out_head[d] = (acc * inv_d) as f32;
                }
            }

            let attn_out = lw.attn_output.gemv_f64(&attn_concat)?;
            for i in 0..h {
                hidden[i] = (f64::from(hidden[i]) + f64::from(attn_out[i])) as f32;
            }

            let fn_in = rmsnorm_f64(&hidden, &lw.ffn_norm, cfg.rms_norm_eps);
            let gate = lw.ffn_gate.gemv_f64(&fn_in)?;
            let up = lw.ffn_up.gemv_f64(&fn_in)?;
            let act = swiglu_f64(&gate, &up);
            let ffn_out = lw.ffn_down.gemv_f64(&act)?;
            for i in 0..h {
                hidden[i] = (f64::from(hidden[i]) + f64::from(ffn_out[i])) as f32;
            }

            if cfg.has_inter_loop_norm(il) {
                hidden = rmsnorm_f64(&hidden, &self.weights.output_norm, cfg.rms_norm_eps);
            }
        }

        let normed = rmsnorm_f64(&hidden, &self.weights.output_norm, cfg.rms_norm_eps);
        let logits = self.weights.lm_head().gemv_f64(&normed)?;
        self.pos += 1;
        Ok((logits, taps))
    }
}

/// CPU `f64` reference runner for a `DFlash2` GGUF drafter paired with a target
/// `Nanbeige` model's `token_embd` and `lm_head`.
#[derive(Debug)]
pub struct DFlash2RefEngine {
    /// Drafter host weights.
    pub weights: DFlash2GgufHostWeights,
    /// Injected context K cache (`kv_k[layer][pos]`, length `kv_width`).
    pub kv_k: Vec<Vec<Vec<f32>>>,
    /// Injected context V cache (`kv_v[layer][pos]`, length `kv_width`).
    pub kv_v: Vec<Vec<Vec<f32>>>,
}

impl DFlash2RefEngine {
    /// Create a fresh reference DFlash2 drafter.
    #[must_use]
    pub fn new(weights: DFlash2GgufHostWeights) -> Self {
        let n_layers = weights.cfg.n_layers;
        Self {
            weights,
            kv_k: vec![Vec::new(); n_layers],
            kv_v: vec![Vec::new(); n_layers],
        }
    }

    /// Clear context KV caches.
    pub fn reset(&mut self) {
        for l in &mut self.kv_k {
            l.clear();
        }
        for l in &mut self.kv_v {
            l.clear();
        }
    }

    /// Inject one committed target position's concatenated tap features at `pos`.
    ///
    /// # Errors
    /// Returns [`Refusal::Shape`] if `taps.len() != fc_in_width()`.
    pub fn inject_one(&mut self, pos: usize, taps: &[f32]) -> Result<(), Refusal> {
        let cfg = &self.weights.cfg;
        let fc_out = self.weights.fc.gemv_f64(taps)?;
        let inp_g = rmsnorm_f64(&fc_out, &self.weights.enc_output_norm, cfg.rms_norm_eps);
        let hd = cfg.head_dim;
        for (il, lw) in self.weights.layers.iter().enumerate() {
            let mut k = lw.attn_k.gemv_f64(&inp_g)?;
            let v = lw.attn_v.gemv_f64(&inp_g)?;
            for h in 0..cfg.n_kv_heads {
                let s = &mut k[h * hd..(h + 1) * hd];
                let n = rmsnorm_f64(s, &lw.attn_k_norm, cfg.rms_norm_eps);
                s.copy_from_slice(&n);
            }
            apply_rope_neox(&mut k, cfg.n_kv_heads, hd, pos, cfg.rope_theta);
            if pos < self.kv_k[il].len() {
                self.kv_k[il][pos] = k;
                self.kv_v[il][pos] = v;
            } else {
                self.kv_k[il].push(k);
                self.kv_v[il].push(v);
            }
        }
        Ok(())
    }

    /// Propose `block_size - 1` draft tokens starting after `anchor_token` at
    /// `pos0`, returning the drafted token IDs (excluding `anchor_token`).
    ///
    /// # Errors
    /// Returns [`Refusal::Shape`] on invalid token IDs or weight shapes.
    pub fn draft_block(
        &self,
        anchor_token: u32,
        pos0: usize,
        target_embd: &GgmlQuantMatrix,
        target_head: &GgmlQuantMatrix,
    ) -> Result<Vec<u32>, Refusal> {
        let cfg = &self.weights.cfg;
        let bs = cfg.block_size;
        let h = cfg.hidden_size;
        let hd = cfg.head_dim;
        let groups = cfg.conv_groups();
        let group_ratio = cfg.n_heads / cfg.n_kv_heads;
        let scale = 1.0_f64 / (hd as f64).sqrt();

        let mut hidden = vec![0.0_f32; bs * h];
        for r in 0..bs {
            let tid = if r == 0 {
                anchor_token
            } else {
                cfg.mask_token_id
            };
            target_embd.dequant_row_into(tid as usize, &mut hidden[r * h..(r + 1) * h])?;
            if let Some(ref tn) = self.weights.tok_norm {
                let normed = rmsnorm_f64(&hidden[r * h..(r + 1) * h], tn, cfg.rms_norm_eps);
                hidden[r * h..(r + 1) * h].copy_from_slice(&normed);
            }
        }

        let ctx_len = self.kv_k[0].len().min(pos0);
        for (il, lw) in self.weights.layers.iter().enumerate() {
            let mut noise_norm = vec![0.0_f32; bs * h];
            let mut attn_dyn = vec![0.0_f32; bs * cfg.conv_proj_width()];
            for r in 0..bs {
                let n = rmsnorm_f64(&hidden[r * h..(r + 1) * h], &lw.attn_norm, cfg.rms_norm_eps);
                let d = lw.attn_conv_proj.gemv_f64(&n)?;
                noise_norm[r * h..(r + 1) * h].copy_from_slice(&n);
                attn_dyn[r * cfg.conv_proj_width()..(r + 1) * cfg.conv_proj_width()]
                    .copy_from_slice(&d);
            }
            let x_in = dflash2_conv_f64(
                &noise_norm,
                &attn_dyn,
                &lw.attn_conv_base,
                bs,
                h,
                bs,
                groups,
                0,
            );

            let mut qs = Vec::with_capacity(bs);
            let mut ks = Vec::with_capacity(bs);
            let mut vs = Vec::with_capacity(bs);
            for r in 0..bs {
                let xr = &x_in[r * h..(r + 1) * h];
                let mut q = lw.attn_q.gemv_f64(xr)?;
                let mut k = lw.attn_k.gemv_f64(xr)?;
                let v = lw.attn_v.gemv_f64(xr)?;
                for head in 0..cfg.n_heads {
                    let s = &mut q[head * hd..(head + 1) * hd];
                    let n = rmsnorm_f64(s, &lw.attn_q_norm, cfg.rms_norm_eps);
                    s.copy_from_slice(&n);
                }
                for head in 0..cfg.n_kv_heads {
                    let s = &mut k[head * hd..(head + 1) * hd];
                    let n = rmsnorm_f64(s, &lw.attn_k_norm, cfg.rms_norm_eps);
                    s.copy_from_slice(&n);
                }
                apply_rope_neox(&mut q, cfg.n_heads, hd, pos0 + r, cfg.rope_theta);
                apply_rope_neox(&mut k, cfg.n_kv_heads, hd, pos0 + r, cfg.rope_theta);
                qs.push(q);
                ks.push(k);
                vs.push(v);
            }

            // Bidirectional attention over [ctx_0..ctx_len, block_0..bs]
            let total_k = ctx_len + bs;
            let mut attn_raw = vec![0.0_f32; bs * h];
            let mut scores = vec![0.0_f64; total_k];
            for r in 0..bs {
                let mut concat = vec![0.0_f32; cfg.q_width()];
                for qh in 0..cfg.n_heads {
                    let kvh = qh / group_ratio;
                    let q_slice = &qs[r][qh * hd..(qh + 1) * hd];
                    let mut max_s = f64::NEG_INFINITY;
                    for t in 0..total_k {
                        let k_slice = if t < ctx_len {
                            &self.kv_k[il][t][kvh * hd..(kvh + 1) * hd]
                        } else {
                            &ks[t - ctx_len][kvh * hd..(kvh + 1) * hd]
                        };
                        let mut dot = 0.0_f64;
                        for d in 0..hd {
                            dot += f64::from(q_slice[d]) * f64::from(k_slice[d]);
                        }
                        let s = dot * scale;
                        scores[t] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut denom = 0.0_f64;
                    for s in &mut scores {
                        *s = (*s - max_s).exp();
                        denom += *s;
                    }
                    let inv_d = 1.0 / denom;
                    for d in 0..hd {
                        let mut acc = 0.0_f64;
                        for t in 0..total_k {
                            let vv = if t < ctx_len {
                                self.kv_v[il][t][kvh * hd + d]
                            } else {
                                vs[t - ctx_len][kvh * hd + d]
                            };
                            acc += scores[t] * f64::from(vv);
                        }
                        concat[qh * hd + d] = (acc * inv_d) as f32;
                    }
                }
                let o = lw.attn_output.gemv_f64(&concat)?;
                attn_raw[r * h..(r + 1) * h].copy_from_slice(&o);
            }
            let attn_out = dflash2_conv_f64(
                &attn_raw,
                &attn_dyn,
                &lw.attn_conv_base,
                bs,
                h,
                bs,
                groups,
                1,
            );
            for i in 0..bs * h {
                hidden[i] = (f64::from(hidden[i]) + f64::from(attn_out[i])) as f32;
            }

            let mut fn_norm = vec![0.0_f32; bs * h];
            let mut ffn_dyn = vec![0.0_f32; bs * cfg.conv_proj_width()];
            for r in 0..bs {
                let n = rmsnorm_f64(&hidden[r * h..(r + 1) * h], &lw.ffn_norm, cfg.rms_norm_eps);
                let d = lw.ffn_conv_proj.gemv_f64(&n)?;
                fn_norm[r * h..(r + 1) * h].copy_from_slice(&n);
                ffn_dyn[r * cfg.conv_proj_width()..(r + 1) * cfg.conv_proj_width()]
                    .copy_from_slice(&d);
            }
            let fx_in =
                dflash2_conv_f64(&fn_norm, &ffn_dyn, &lw.ffn_conv_base, bs, h, bs, groups, 0);
            let mut ffn_raw = vec![0.0_f32; bs * h];
            for r in 0..bs {
                let xr = &fx_in[r * h..(r + 1) * h];
                let g = lw.ffn_gate.gemv_f64(xr)?;
                let u = lw.ffn_up.gemv_f64(xr)?;
                let act = swiglu_f64(&g, &u);
                let d = lw.ffn_down.gemv_f64(&act)?;
                ffn_raw[r * h..(r + 1) * h].copy_from_slice(&d);
            }
            let ffn_out =
                dflash2_conv_f64(&ffn_raw, &ffn_dyn, &lw.ffn_conv_base, bs, h, bs, groups, 1);
            for i in 0..bs * h {
                hidden[i] = (f64::from(hidden[i]) + f64::from(ffn_out[i])) as f32;
            }
        }

        // Final norm + lm_head + low-rank candidate selector walk over rows 1..bs
        let rank = cfg.selector_rank;
        let top_k = cfg.selector_top_k;
        let mut draft = Vec::with_capacity(bs - 1);
        let mut prev_tok = anchor_token;
        let mut pred_vec = vec![0.0_f32; rank];
        let mut succ_vec = vec![0.0_f32; rank];

        for r in 1..bs {
            let hr = rmsnorm_f64(
                &hidden[r * h..(r + 1) * h],
                &self.weights.output_norm,
                cfg.rms_norm_eps,
            );
            let mut logits = target_head.gemv_f64(&hr)?;
            if cfg.logit_scale != 0.0 {
                for v in &mut logits {
                    *v *= cfg.logit_scale;
                }
            }
            if cfg.final_logit_softcapping > 0.0 && !cfg.softcap_after_correction {
                let cap = f64::from(cfg.final_logit_softcapping);
                for v in &mut logits {
                    *v = (cap * (f64::from(*v) / cap).tanh()) as f32;
                }
            }
            // Top-K unary candidates
            let mut cands: Vec<(f32, u32)> = Vec::with_capacity(top_k);
            for (tid, &val) in logits.iter().enumerate() {
                if !val.is_finite() {
                    continue;
                }
                let tid_u32 = tid as u32;
                if cands.len() < top_k {
                    cands.push((val, tid_u32));
                    if cands.len() == top_k {
                        cands.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                    }
                } else if let Some(&(min_v, min_id)) = cands.last()
                    && (val > min_v || (val.to_bits() == min_v.to_bits() && tid_u32 < min_id))
                {
                    let last = cands.len() - 1;
                    cands[last] = (val, tid_u32);
                    cands.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                }
            }
            cands.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

            let gate = self.weights.selector_hidden.gemv_f64(&hr)?;
            self.weights
                .selector_predecessor
                .dequant_row_into(prev_tok as usize, &mut pred_vec)?;

            let mut best_score = f64::NEG_INFINITY;
            let mut best_id = cands.first().map_or(0, |&(_, id)| id);
            for &(unary, cid) in &cands {
                self.weights
                    .selector_successor
                    .dequant_row_into(cid as usize, &mut succ_vec)?;
                let mut dot = 0.0_f64;
                for d in 0..rank {
                    dot += f64::from(pred_vec[d]) * f64::from(gate[d]) * f64::from(succ_vec[d]);
                }
                let mut score = f64::from(unary) + dot;
                if cfg.final_logit_softcapping > 0.0 && cfg.softcap_after_correction {
                    let cap = f64::from(cfg.final_logit_softcapping);
                    score = cap * (score / cap).tanh();
                }
                if score.is_finite() && score > best_score {
                    best_score = score;
                    best_id = cid;
                }
            }
            draft.push(best_id);
            prev_tok = best_id;
        }
        Ok(draft)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "unit test assertions")]
mod tests {
    use super::super::tok::NanbeigeTokenizer;
    use super::*;
    use crate::inkling2::weights::GgufFile;

    #[test]
    fn real_nanbeige_and_dflash2_gguf_metadata_and_tokenizer() {
        let Some(model_path) = std::env::var_os("SLIPSTONE_TEST_NANBEIGE_GGUF") else {
            return;
        };
        let mut gguf = GgufFile::open(std::path::Path::new(&model_path)).unwrap();
        let cfg = NanbeigeConfig::from_gguf(&gguf).unwrap();
        assert_eq!(cfg.n_layers, 22);
        assert_eq!(cfg.num_loops, 2);
        assert_eq!(cfg.total_layers(), 44);
        assert!(!cfg.skip_loop_final_norm);
        assert_eq!(cfg.hidden_size, 3072);
        assert_eq!(cfg.ffn_size, 10752);
        assert_eq!(cfg.n_heads, 48);
        assert_eq!(cfg.n_kv_heads, 8);
        assert_eq!(cfg.head_dim, 128);
        assert_eq!(cfg.vocab_size, 166_144);
        assert!(cfg.has_inter_loop_norm(21));
        assert!(!cfg.has_inter_loop_norm(20));
        assert!(!cfg.has_inter_loop_norm(43));

        let tok = NanbeigeTokenizer::from_gguf(&gguf).unwrap();
        assert_eq!(tok.special.im_start, 166_100);
        assert_eq!(tok.special.im_end, 166_101);
        assert_eq!(tok.special.think_open, 166_103);
        assert_eq!(tok.special.think_close, 166_104);
        let ids = tok.encode_single_turn(None, "What is 2+2?", false);
        assert_eq!(ids[0], 166_100);
        assert!(ids.contains(&166_103));
        assert!(ids.contains(&166_104));
        let roundtrip = tok.decode(&ids, false);
        assert!(roundtrip.contains("What is 2+2?"));

        // Verify optional DFlash2 GGUF header compatibility when set
        if let Some(draft_path) = std::env::var_os("SLIPSTONE_TEST_NANBEIGE_DFLASH2_GGUF") {
            let dgguf = GgufFile::open(std::path::Path::new(&draft_path)).unwrap();
            let dcfg = DFlash2GgufConfig::from_gguf(&dgguf).unwrap();
            dcfg.check_compatible(&cfg).unwrap();
            assert_eq!(dcfg.n_layers, 5);
            assert_eq!(dcfg.block_size, 8);
            assert_eq!(dcfg.target_layers, vec![2, 11, 23, 33, 41]);
            assert_eq!(dcfg.mask_token_id, 166_143);
        }
        // Spot-read one Q4_K, one Q5_K, one Q6_K, one Q8_0 matrix to verify exact dims
        let _q = GgmlQuantMatrix::read_gguf(
            &mut gguf,
            "blk.0.attn_q.weight",
            cfg.q_width(),
            cfg.hidden_size,
        )
        .unwrap();
        let _down0 = GgmlQuantMatrix::read_gguf(
            &mut gguf,
            "blk.0.ffn_down.weight",
            cfg.hidden_size,
            cfg.ffn_size,
        )
        .unwrap();
        let _down1 = GgmlQuantMatrix::read_gguf(
            &mut gguf,
            "blk.1.ffn_down.weight",
            cfg.hidden_size,
            cfg.ffn_size,
        )
        .unwrap();
        let _gate = GgmlQuantMatrix::read_gguf(
            &mut gguf,
            "blk.0.ffn_gate.weight",
            cfg.ffn_size,
            cfg.hidden_size,
        )
        .unwrap();
    }
}
