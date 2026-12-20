//! Pure-Rust CPU reference forward engine for **`Qwen4-35B-A3B`** (`qwen4exp`).
//!
//! Serves as the exact mathematical oracle for every CUDA PTX and Apple Silicon
//! Metal 4 MSL kernel:
//! - 4-stream Hyper-Connections (`hc_mix`, `hc_combine`, `hc_head`)
//! - `blk.1` PLE Engram N-gram lookup + signed-sqrt gate + dilated causal `conv1d`
//! - Gated DeltaNet recurrent attention with **sigmoid** output gate
//! - Qwen Sparse Attention (QSA) with block-pooled lightning indexer (`top_k`),
//!   interleaved `[q|gate]` sigmoid gating, and partial NeoX IMRoPE
//! - 256-expert top-8 softmax-normalized Sparse MoE + sigmoid-gated shared expert
//! - Built-in `blk.40` MTP speculative layer
//!
//! Zero external crates, pure safe Rust.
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
    reason = "reference math loops operate over validated config dimensions"
)]

use std::path::Path;

use crate::Refusal;
use crate::gdn::ptq1::HadamardSignMode;
use crate::inkling2::shape;

use super::config::Qwen4Config;
use super::split::{SovereignEngramOverlay, SplitGguf};

/// Row-major `f32` matrix `[rows, cols]` for the CPU reference oracle.
#[derive(Clone, Debug)]
pub struct RefMat {
    /// Output dimension (`ne[1]` in GGML).
    pub rows: usize,
    /// Input dimension (`ne[0]` in GGML).
    pub cols: usize,
    /// Row-major weights (`len == rows * cols`).
    pub data: Vec<f32>,
}

impl RefMat {
    /// Multiply `W * x` in `f64` accumulation, returning `[rows]`.
    #[must_use]
    pub fn matvec(&self, x: &[f32]) -> Vec<f32> {
        debug_assert_eq!(x.len(), self.cols);
        let mut out = vec![0.0_f32; self.rows];
        for r in 0..self.rows {
            let row = &self.data[r * self.cols..(r + 1) * self.cols];
            let mut acc = 0.0_f64;
            for c in 0..self.cols {
                acc += f64::from(row[c]) * f64::from(x[c]);
            }
            out[r] = acc as f32;
        }
        out
    }
}

/// Hyper-Connection mixer weights (`norm [hc*hidden]`, `down [lr, hc*hidden]`,
/// `up [hc*hidden, lr]`, optional `inject [hc, hc*hidden]`).
#[derive(Clone, Debug)]
pub struct RefHcWeights {
    /// Per-stream RMSNorm gammas (`[hc_mult, hidden_size]`).
    pub norm: Vec<f32>,
    /// Down projection (`[hc_low_rank, hc_dim]`).
    pub down: RefMat,
    /// Up projection (`[hc_dim, hc_low_rank]`).
    pub up: RefMat,
    /// Optional residual injection projection (`[hc_mult, hc_dim]`).
    pub inject: Option<RefMat>,
}

/// PLE Engram block weights (present only on `ple.layer`, e.g. `blk.1`).
#[derive(Clone, Debug)]
pub struct RefPleWeights {
    /// `ple_key.weight` (`[hc_dim, hidden_size]`).
    pub key: RefMat,
    /// `ple_value.weight` (`[hidden_size, hidden_size]`).
    pub value: RefMat,
    /// `ple_norm_key.weight` (`[hc_dim]`).
    pub norm_key: Vec<f32>,
    /// `ple_norm_query.weight` (`[hc_dim]`).
    pub norm_query: Vec<f32>,
    /// `ple_norm_conv.weight` (`[hc_dim]`).
    pub norm_conv: Vec<f32>,
    /// `ple_conv1d.weight` (`[hc_dim, conv_kernel]`, tap 0 oldest .. tap K-1 current).
    pub conv1d: Vec<f32>,
}

/// Gated DeltaNet recurrent layer weights (`is_recurrent[il] == true`).
#[derive(Clone, Debug)]
pub struct RefGdnWeights {
    /// Combined or split QKV (`[conv_channels, hidden]`) + Z (`[ssm_inner, hidden]`).
    pub wqkv: RefMat,
    /// Output gate projection `z` (`[ssm_inner, hidden]`).
    pub wz: RefMat,
    /// Causal conv1d weights (`[conv_channels, ssm_conv_kernel]`).
    pub conv1d: Vec<f32>,
    /// `ssm_dt.bias` (`[nv]`).
    pub dt_bias: Vec<f32>,
    /// `ssm_a` (`-exp(A_log)`, `[nv]`).
    pub ssm_a: Vec<f32>,
    /// `ssm_beta.weight` (`[nv, hidden]`).
    pub beta: RefMat,
    /// `ssm_alpha.weight` (`[nv, hidden]`).
    pub alpha: RefMat,
    /// `ssm_norm.weight` (`[head_v_dim]`).
    pub norm: Vec<f32>,
    /// `ssm_out.weight` (`[hidden, ssm_inner]`).
    pub out: RefMat,
}

/// Qwen Sparse Attention (QSA) layer weights (`is_recurrent[il] == false`).
#[derive(Clone, Debug)]
pub struct RefQsaWeights {
    /// Interleaved `[q | gate]` per head (`[attn_heads * 2 * head_dim, hidden]`).
    pub wq: RefMat,
    /// `attn_k.weight` (`[attn_kv_heads * head_dim, hidden]`).
    pub wk: RefMat,
    /// `attn_v.weight` (`[attn_kv_heads * head_dim, hidden]`).
    pub wv: RefMat,
    /// `attn_output.weight` (`[hidden, attn_heads * head_dim]`).
    pub wo: RefMat,
    /// `attn_q_norm.weight` (`[head_dim]`).
    pub q_norm: Vec<f32>,
    /// `attn_k_norm.weight` (`[head_dim]`).
    pub k_norm: Vec<f32>,
    /// `indexer.q_proj.weight` (`[indexer_n_head * indexer_head_size, hidden]`).
    pub idx_q_proj: RefMat,
    /// `indexer.k_proj.weight` (`[indexer_head_size, hidden]`).
    pub idx_k_proj: RefMat,
    /// `indexer.q_norm.weight` (`[indexer_head_size]`).
    pub idx_q_norm: Vec<f32>,
    /// `indexer.k_norm.weight` (`[indexer_head_size]`).
    pub idx_k_norm: Vec<f32>,
}

/// Optional rank-r hot-swap LoRA pair `(scale, A [rank, in_dim], B [out_dim, rank])`.
#[derive(Clone, Debug)]
pub struct RefLoraPair {
    /// Rank.
    pub rank: usize,
    /// `alpha / rank`.
    pub scale: f32,
    /// Row-major `[rank, in_dim]`.
    pub a: Vec<f32>,
    /// Row-major `[out_dim, rank]`.
    pub b: Vec<f32>,
}

/// Optional QSA attention LoRA adapters for one QSA layer.
#[derive(Clone, Debug, Default)]
pub struct RefQsaLora {
    /// Adapter on `attn_q`.
    pub q: Option<RefLoraPair>,
    /// Adapter on `attn_k`.
    pub k: Option<RefLoraPair>,
    /// Adapter on `attn_v`.
    pub v: Option<RefLoraPair>,
    /// Adapter on `attn_output`.
    pub o: Option<RefLoraPair>,
}

/// Sparse MoE + Shared Expert weights.
#[derive(Clone, Debug)]
pub struct RefMoeWeights {
    /// Router logits projection (`[expert_count, hidden]`).
    pub router: RefMat,
    /// Per-expert gate weights (`len == expert_count`, each `[expert_ffn, hidden]`).
    pub gate_exps: Vec<RefMat>,
    /// Per-expert up weights (`len == expert_count`, each `[expert_ffn, hidden]`).
    pub up_exps: Vec<RefMat>,
    /// Per-expert down weights (`len == expert_count`, each `[hidden, expert_ffn]`).
    pub down_exps: Vec<RefMat>,
    /// Optional shared expert gate scalar vector (`[hidden]`).
    pub shexp_gate_inp: Option<Vec<f32>>,
    /// Optional shared expert gate projection (`[shared_ffn, hidden]`).
    pub shexp_gate: Option<RefMat>,
    /// Optional shared expert up projection (`[shared_ffn, hidden]`).
    pub shexp_up: Option<RefMat>,
    /// Optional shared expert down projection (`[hidden, shared_ffn]`).
    pub shexp_down: Option<RefMat>,
    /// Optional Prism Hadamard signs for `gate_exps` / `up_exps` (`[hidden]`).
    pub hadamard_in_signs: Option<Vec<f32>>,
    /// Optional Prism Hadamard signs for `down_exps` (`[expert_ffn]`).
    pub hadamard_down_signs: Option<Vec<f32>>,
}

/// Token mixer variant of one Qwen4 block.
#[derive(Clone, Debug)]
pub enum RefMixer {
    /// Gated DeltaNet recurrent attention.
    Gdn(RefGdnWeights),
    /// Qwen Sparse Attention (QSA).
    Qsa(RefQsaWeights),
}

/// One trunk or MTP transformer block in [`Qwen4RefModel`].
#[derive(Clone, Debug)]
pub struct RefLayer {
    /// Optional PLE Engram module (present only on `ple.layer`).
    pub ple: Option<RefPleWeights>,
    /// Pre-mixer Hyper-Connection.
    pub hc_attn: RefHcWeights,
    /// Token mixer (GDN or QSA).
    pub mixer: RefMixer,
    /// Pre-MoE Hyper-Connection.
    pub hc_ffn: RefHcWeights,
    /// Sparse MoE + Shared Expert.
    pub moe: RefMoeWeights,
}

/// Optional embedded `blk.40` native MTP weights in [`Qwen4RefModel`].
#[derive(Clone, Debug)]
pub struct RefMtpWeights {
    /// GGUF block index (`cfg.trunk_layers`).
    pub layer_idx: usize,
    /// `[hidden, 2 * hidden]` projection on `[enorm(e); hnorm(h)_c]`.
    pub eh_proj: RefMat,
    /// `[hidden]` embedding RMSNorm weight.
    pub enorm: Vec<f32>,
    /// `[hc_dim]` grouped stream RMSNorm weight.
    pub hnorm: Vec<f32>,
    /// MTP head HC mixer (`hc_head_*`).
    pub hc_head: RefHcWeights,
    /// Pre-QSA HC mixer.
    pub hc_attn: RefHcWeights,
    /// MTP QSA attention weights.
    pub qsa: RefQsaWeights,
    /// Pre-MoE HC mixer.
    pub hc_ffn: RefHcWeights,
    /// MTP MoE + Shared Expert weights.
    pub moe: RefMoeWeights,
}

/// Complete CPU reference model for `qwen4exp`.
#[derive(Clone, Debug)]
pub struct Qwen4RefModel {
    /// Validated configuration.
    pub cfg: Qwen4Config,
    /// Token embeddings (`[vocab_size, hidden_size]`).
    pub tok_embd: RefMat,
    /// Optional flat PLE hash table (`[ple_rows, ple_dim]`).
    pub ple_table: Option<RefMat>,
    /// Trunk layers (`len == cfg.trunk_layers`).
    pub layers: Vec<RefLayer>,
    /// Optional embedded `blk.40` MTP layer.
    pub mtp: Option<RefMtpWeights>,
    /// Final Hyper-Connection head mixer (replaces `output_norm`).
    pub hc_head: RefHcWeights,
    /// LM head (`[vocab_size, hidden_size]`).
    pub output: RefMat,
    /// Per-QSA-layer optional hot-swap LoRA adapters.
    pub qsa_lora: Vec<RefQsaLora>,
}

fn fwht_ref(x: &[f32], signs: &[f32], block: usize, mode: HadamardSignMode) -> Vec<f32> {
    let mut out = x.to_vec();
    if matches!(mode, HadamardSignMode::Explicit) {
        for (v, &s) in out.iter_mut().zip(signs.iter()) {
            *v *= s;
        }
    }
    let scale = 1.0_f64 / (block as f64).sqrt();
    for chunk in out.chunks_exact_mut(block) {
        let mut buf: Vec<f64> = chunk.iter().map(|&v| f64::from(v)).collect();
        let mut step = 1_usize;
        while step < block {
            let stride = step * 2;
            for base in (0..block).step_by(stride) {
                for j in 0..step {
                    let a = buf[base + j];
                    let b = buf[base + j + step];
                    buf[base + j] = a + b;
                    buf[base + j + step] = a - b;
                }
            }
            step = stride;
        }
        for (dst, &v) in chunk.iter_mut().zip(buf.iter()) {
            *dst = (v * scale) as f32;
        }
    }
    if matches!(mode, HadamardSignMode::ExplicitPost) {
        for (v, &s) in out.iter_mut().zip(signs.iter()) {
            *v *= s;
        }
    }
    out
}

fn apply_ref_lora(pair: Option<&RefLoraPair>, x: &[f32], y: &mut [f32]) {
    let Some(p) = pair else {
        return;
    };
    let in_dim = x.len();
    let out_dim = y.len();
    let mut h = vec![0.0_f64; p.rank];
    for r in 0..p.rank {
        let mut acc = 0.0_f64;
        for j in 0..in_dim {
            acc += f64::from(p.a[r * in_dim + j]) * f64::from(x[j]);
        }
        h[r] = acc * f64::from(p.scale);
    }
    for i in 0..out_dim {
        let mut acc = 0.0_f64;
        for r in 0..p.rank {
            acc += f64::from(p.b[i * p.rank + r]) * h[r];
        }
        y[i] = (f64::from(y[i]) + acc) as f32;
    }
}

impl Qwen4RefModel {
    /// Load a complete `qwen4exp` split-GGUF (plus optional `SLIPENGR` overlay)
    /// into the pure-Rust CPU `f32`/`f64` reference oracle.
    ///
    /// Intended for miniature synthetic fixtures and unit verification.
    ///
    /// # Errors
    /// Returns [`Refusal::Shape`] if any required tensor is missing or mismatched.
    pub fn from_split_gguf(
        gguf_path: &Path,
        engram_overlay: Option<&Path>,
    ) -> Result<Self, Refusal> {
        let split = SplitGguf::open(gguf_path)?;
        let cfg = Qwen4Config::from_split_gguf(&split)?;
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

        let load_mat = |name: &str, rows: usize, cols: usize| -> Result<RefMat, Refusal> {
            let data = split.read_tensor_f32(name)?;
            if data.len() != rows * cols {
                return Err(shape(
                    "qwen4 ref",
                    format!("{name} len {} != {rows}*{cols}", data.len()),
                ));
            }
            Ok(RefMat { rows, cols, data })
        };
        let load_exps =
            |name: &str, exps: usize, rows: usize, cols: usize| -> Result<Vec<RefMat>, Refusal> {
                let data = split.read_tensor_f32(name)?;
                let stride = rows * cols;
                if data.len() != exps * stride {
                    return Err(shape(
                        "qwen4 ref",
                        format!("{name} len {} != {exps}*{rows}*{cols}", data.len()),
                    ));
                }
                Ok((0..exps)
                    .map(|e| RefMat {
                        rows,
                        cols,
                        data: data[e * stride..(e + 1) * stride].to_vec(),
                    })
                    .collect())
            };

        let tok_embd = load_mat("token_embd.weight", vocab, hidden)?;
        let output = if split.tensor("output.weight").is_some() {
            load_mat("output.weight", vocab, hidden)?
        } else {
            tok_embd.clone()
        };
        let hc_head = RefHcWeights {
            norm: split.read_tensor_f32("output_hc_norm.weight")?,
            down: load_mat("output_hc_down.weight", hc_lr, hc_dim)?,
            up: load_mat("output_hc_up.weight", hc_dim, hc_lr)?,
            inject: None,
        };

        let ple_table = if let Some(ref pcfg) = cfg.ple {
            let mut data = split.read_tensor_f32("per_layer_token_embd.weight")?;
            if !data.len().is_multiple_of(pcfg.ple_dim) {
                return Err(shape(
                    "qwen4 ref",
                    "per_layer_token_embd.weight length not divisible by ple_dim",
                ));
            }
            let rows = data.len() / pcfg.ple_dim;
            if rows < pcfg.min_table_rows {
                return Err(shape(
                    "qwen4 ref",
                    format!(
                        "per_layer_token_embd.weight rows {rows} < min_table_rows {}",
                        pcfg.min_table_rows
                    ),
                ));
            }
            if split.tensor("per_layer_token_embd.scale").is_some() {
                let s = split.read_tensor_f32("per_layer_token_embd.scale")?;
                if s.len() != 1 || !s[0].is_finite() {
                    return Err(shape("qwen4 ref", "invalid per_layer_token_embd.scale"));
                }
                let scale = s[0];
                if (scale - 1.0).abs() > f32::EPSILON {
                    for v in &mut data {
                        *v *= scale;
                        if !v.is_finite() {
                            return Err(shape("qwen4 ref", "non-finite scaled PLE value"));
                        }
                    }
                }
            }
            if let Some(ov_path) = engram_overlay {
                let ov = SovereignEngramOverlay::load(ov_path, pcfg.ple_dim, rows)?;
                for r in 0..rows {
                    if let Some(delta) = ov.delta(r as u32) {
                        for (v, &d) in data[r * pcfg.ple_dim..(r + 1) * pcfg.ple_dim]
                            .iter_mut()
                            .zip(delta.iter())
                        {
                            *v += d;
                            if !v.is_finite() {
                                return Err(shape("qwen4 ref", "non-finite PLE overlay sum"));
                            }
                        }
                    }
                }
            }
            Some(RefMat {
                rows,
                cols: pcfg.ple_dim,
                data,
            })
        } else {
            None
        };

        let mut layers = Vec::with_capacity(cfg.trunk_layers);
        for il in 0..cfg.trunk_layers {
            let ple = if let Some(ref pcfg) = cfg.ple
                && pcfg.layer == il
            {
                Some(RefPleWeights {
                    key: load_mat(&format!("blk.{il}.ple_key.weight"), hc_dim, hidden)?,
                    value: load_mat(&format!("blk.{il}.ple_value.weight"), hidden, hidden)?,
                    norm_key: split.read_tensor_f32(&format!("blk.{il}.ple_norm_key.weight"))?,
                    norm_query: split
                        .read_tensor_f32(&format!("blk.{il}.ple_norm_query.weight"))?,
                    norm_conv: split.read_tensor_f32(&format!("blk.{il}.ple_norm_conv.weight"))?,
                    conv1d: split.read_tensor_f32(&format!("blk.{il}.ple_conv1d.weight"))?,
                })
            } else {
                None
            };

            let load_hc = |prefix: &str| -> Result<RefHcWeights, Refusal> {
                let norm = split.read_tensor_f32(&format!("blk.{il}.{prefix}_norm.weight"))?;
                let di = format!("blk.{il}.{prefix}_down_inject.weight");
                let (down, inject) = if split.tensor(&di).is_some() {
                    let merged = load_mat(&di, hc_lr + hc, hc_dim)?;
                    let split_at = hc_lr * hc_dim;
                    (
                        RefMat {
                            rows: hc_lr,
                            cols: hc_dim,
                            data: merged.data[..split_at].to_vec(),
                        },
                        Some(RefMat {
                            rows: hc,
                            cols: hc_dim,
                            data: merged.data[split_at..].to_vec(),
                        }),
                    )
                } else {
                    (
                        load_mat(&format!("blk.{il}.{prefix}_down.weight"), hc_lr, hc_dim)?,
                        Some(load_mat(
                            &format!("blk.{il}.{prefix}_inject.weight"),
                            hc,
                            hc_dim,
                        )?),
                    )
                };
                let up = load_mat(&format!("blk.{il}.{prefix}_up.weight"), hc_dim, hc_lr)?;
                Ok(RefHcWeights {
                    norm,
                    down,
                    up,
                    inject,
                })
            };

            let hc_attn = load_hc("hc_attn")?;
            let hc_ffn = load_hc("hc_ffn")?;

            let mixer = if cfg.is_recurrent[il] {
                let qkvz_n = format!("blk.{il}.attn_qkv_gate.weight");
                let (wqkv, wz) = if split.tensor(&qkvz_n).is_some() {
                    let merged = load_mat(&qkvz_n, conv_ch + nv * ssm_d, hidden)?;
                    let split_at = conv_ch * hidden;
                    (
                        RefMat {
                            rows: conv_ch,
                            cols: hidden,
                            data: merged.data[..split_at].to_vec(),
                        },
                        RefMat {
                            rows: nv * ssm_d,
                            cols: hidden,
                            data: merged.data[split_at..].to_vec(),
                        },
                    )
                } else {
                    (
                        load_mat(&format!("blk.{il}.attn_qkv.weight"), conv_ch, hidden)?,
                        load_mat(&format!("blk.{il}.attn_gate.weight"), nv * ssm_d, hidden)?,
                    )
                };
                let ba_n = format!("blk.{il}.ssm_beta_alpha.weight");
                let (beta, alpha) = if split.tensor(&ba_n).is_some() {
                    let merged = load_mat(&ba_n, 2 * nv, hidden)?;
                    let split_at = nv * hidden;
                    (
                        RefMat {
                            rows: nv,
                            cols: hidden,
                            data: merged.data[..split_at].to_vec(),
                        },
                        RefMat {
                            rows: nv,
                            cols: hidden,
                            data: merged.data[split_at..].to_vec(),
                        },
                    )
                } else {
                    (
                        load_mat(&format!("blk.{il}.ssm_beta.weight"), nv, hidden)?,
                        load_mat(&format!("blk.{il}.ssm_alpha.weight"), nv, hidden)?,
                    )
                };
                RefMixer::Gdn(RefGdnWeights {
                    wqkv,
                    wz,
                    conv1d: split.read_tensor_f32(&format!("blk.{il}.ssm_conv1d.weight"))?,
                    dt_bias: split.read_tensor_f32(&format!("blk.{il}.ssm_dt.bias"))?,
                    ssm_a: split.read_tensor_f32(&format!("blk.{il}.ssm_a"))?,
                    beta,
                    alpha,
                    norm: split.read_tensor_f32(&format!("blk.{il}.ssm_norm.weight"))?,
                    out: load_mat(&format!("blk.{il}.ssm_out.weight"), hidden, nv * ssm_d)?,
                })
            } else {
                RefMixer::Qsa(RefQsaWeights {
                    wq: load_mat(&format!("blk.{il}.attn_q.weight"), nh * 2 * hd, hidden)?,
                    wk: load_mat(&format!("blk.{il}.attn_k.weight"), nkv * hd, hidden)?,
                    wv: load_mat(&format!("blk.{il}.attn_v.weight"), nkv * hd, hidden)?,
                    wo: load_mat(&format!("blk.{il}.attn_output.weight"), hidden, nh * hd)?,
                    q_norm: split.read_tensor_f32(&format!("blk.{il}.attn_q_norm.weight"))?,
                    k_norm: split.read_tensor_f32(&format!("blk.{il}.attn_k_norm.weight"))?,
                    idx_q_proj: load_mat(
                        &format!("blk.{il}.indexer.q_proj.weight"),
                        cfg.indexer_n_head * cfg.indexer_head_size,
                        hidden,
                    )?,
                    idx_k_proj: load_mat(
                        &format!("blk.{il}.indexer.k_proj.weight"),
                        cfg.indexer_head_size,
                        hidden,
                    )?,
                    idx_q_norm: split
                        .read_tensor_f32(&format!("blk.{il}.indexer.q_norm.weight"))?,
                    idx_k_norm: split
                        .read_tensor_f32(&format!("blk.{il}.indexer.k_norm.weight"))?,
                })
            };

            let sh_inp_n = format!("blk.{il}.ffn_gate_inp_shexp.weight");
            let (shexp_gate_inp, shexp_gate, shexp_up, shexp_down) =
                if cfg.shared_expert_ffn_dim > 0 && split.tensor(&sh_inp_n).is_some() {
                    (
                        Some(split.read_tensor_f32(&sh_inp_n)?),
                        Some(load_mat(
                            &format!("blk.{il}.ffn_gate_shexp.weight"),
                            cfg.shared_expert_ffn_dim,
                            hidden,
                        )?),
                        Some(load_mat(
                            &format!("blk.{il}.ffn_up_shexp.weight"),
                            cfg.shared_expert_ffn_dim,
                            hidden,
                        )?),
                        Some(load_mat(
                            &format!("blk.{il}.ffn_down_shexp.weight"),
                            hidden,
                            cfg.shared_expert_ffn_dim,
                        )?),
                    )
                } else {
                    (None, None, None, None)
                };
            let had_in_name = format!("blk.{il}.hadamard_moe_in.signs");
            let had_down_name = format!("blk.{il}.hadamard_moe_down.signs");
            let hadamard_in_signs = if split.tensor(&had_in_name).is_some() {
                Some(split.read_tensor_f32(&had_in_name)?)
            } else {
                None
            };
            let hadamard_down_signs = if split.tensor(&had_down_name).is_some() {
                Some(split.read_tensor_f32(&had_down_name)?)
            } else {
                None
            };

            layers.push(RefLayer {
                ple,
                hc_attn,
                mixer,
                hc_ffn,
                moe: RefMoeWeights {
                    router: load_mat(
                        &format!("blk.{il}.ffn_gate_inp.weight"),
                        cfg.expert_count,
                        hidden,
                    )?,
                    gate_exps: load_exps(
                        &format!("blk.{il}.ffn_gate_exps.weight"),
                        cfg.expert_count,
                        cfg.expert_ffn_dim,
                        hidden,
                    )?,
                    up_exps: load_exps(
                        &format!("blk.{il}.ffn_up_exps.weight"),
                        cfg.expert_count,
                        cfg.expert_ffn_dim,
                        hidden,
                    )?,
                    down_exps: load_exps(
                        &format!("blk.{il}.ffn_down_exps.weight"),
                        cfg.expert_count,
                        hidden,
                        cfg.expert_ffn_dim,
                    )?,
                    shexp_gate_inp,
                    shexp_gate,
                    shexp_up,
                    shexp_down,
                    hadamard_in_signs,
                    hadamard_down_signs,
                },
            });
        }

        let mtp = if cfg.mtp_layers > 0 {
            let il = cfg.trunk_layers;
            let load_hc_mtp = |prefix: &str| -> Result<RefHcWeights, Refusal> {
                let norm = split.read_tensor_f32(&format!("blk.{il}.{prefix}_norm.weight"))?;
                let di = format!("blk.{il}.{prefix}_down_inject.weight");
                let (down, inject) = if split.tensor(&di).is_some() {
                    let merged = load_mat(&di, hc_lr + hc, hc_dim)?;
                    let split_at = hc_lr * hc_dim;
                    (
                        RefMat {
                            rows: hc_lr,
                            cols: hc_dim,
                            data: merged.data[..split_at].to_vec(),
                        },
                        Some(RefMat {
                            rows: hc,
                            cols: hc_dim,
                            data: merged.data[split_at..].to_vec(),
                        }),
                    )
                } else {
                    (
                        load_mat(&format!("blk.{il}.{prefix}_down.weight"), hc_lr, hc_dim)?,
                        Some(load_mat(
                            &format!("blk.{il}.{prefix}_inject.weight"),
                            hc,
                            hc_dim,
                        )?),
                    )
                };
                let up = load_mat(&format!("blk.{il}.{prefix}_up.weight"), hc_dim, hc_lr)?;
                Ok(RefHcWeights {
                    norm,
                    down,
                    up,
                    inject,
                })
            };
            let sh_inp_n = format!("blk.{il}.ffn_gate_inp_shexp.weight");
            let (shexp_gate_inp, shexp_gate, shexp_up, shexp_down) =
                if cfg.shared_expert_ffn_dim > 0 && split.tensor(&sh_inp_n).is_some() {
                    (
                        Some(split.read_tensor_f32(&sh_inp_n)?),
                        Some(load_mat(
                            &format!("blk.{il}.ffn_gate_shexp.weight"),
                            cfg.shared_expert_ffn_dim,
                            hidden,
                        )?),
                        Some(load_mat(
                            &format!("blk.{il}.ffn_up_shexp.weight"),
                            cfg.shared_expert_ffn_dim,
                            hidden,
                        )?),
                        Some(load_mat(
                            &format!("blk.{il}.ffn_down_shexp.weight"),
                            hidden,
                            cfg.shared_expert_ffn_dim,
                        )?),
                    )
                } else {
                    (None, None, None, None)
                };
            let had_in_name = format!("blk.{il}.hadamard_moe_in.signs");
            let had_down_name = format!("blk.{il}.hadamard_moe_down.signs");
            let hadamard_in_signs = if split.tensor(&had_in_name).is_some() {
                Some(split.read_tensor_f32(&had_in_name)?)
            } else {
                None
            };
            let hadamard_down_signs = if split.tensor(&had_down_name).is_some() {
                Some(split.read_tensor_f32(&had_down_name)?)
            } else {
                None
            };
            Some(RefMtpWeights {
                layer_idx: il,
                eh_proj: load_mat(
                    &format!("blk.{il}.nextn.eh_proj.weight"),
                    hidden,
                    2 * hidden,
                )?,
                enorm: split.read_tensor_f32(&format!("blk.{il}.nextn.enorm.weight"))?,
                hnorm: split.read_tensor_f32(&format!("blk.{il}.nextn.hnorm.weight"))?,
                hc_head: RefHcWeights {
                    norm: split.read_tensor_f32(&format!("blk.{il}.nextn.hc_head_norm.weight"))?,
                    down: load_mat(
                        &format!("blk.{il}.nextn.hc_head_down.weight"),
                        hc_lr,
                        hc_dim,
                    )?,
                    up: load_mat(&format!("blk.{il}.nextn.hc_head_up.weight"), hc_dim, hc_lr)?,
                    inject: None,
                },
                hc_attn: load_hc_mtp("hc_attn")?,
                qsa: RefQsaWeights {
                    wq: load_mat(&format!("blk.{il}.attn_q.weight"), nh * 2 * hd, hidden)?,
                    wk: load_mat(&format!("blk.{il}.attn_k.weight"), nkv * hd, hidden)?,
                    wv: load_mat(&format!("blk.{il}.attn_v.weight"), nkv * hd, hidden)?,
                    wo: load_mat(&format!("blk.{il}.attn_output.weight"), hidden, nh * hd)?,
                    q_norm: split.read_tensor_f32(&format!("blk.{il}.attn_q_norm.weight"))?,
                    k_norm: split.read_tensor_f32(&format!("blk.{il}.attn_k_norm.weight"))?,
                    idx_q_proj: load_mat(
                        &format!("blk.{il}.indexer.q_proj.weight"),
                        cfg.indexer_n_head * cfg.indexer_head_size,
                        hidden,
                    )?,
                    idx_k_proj: load_mat(
                        &format!("blk.{il}.indexer.k_proj.weight"),
                        cfg.indexer_head_size,
                        hidden,
                    )?,
                    idx_q_norm: split
                        .read_tensor_f32(&format!("blk.{il}.indexer.q_norm.weight"))?,
                    idx_k_norm: split
                        .read_tensor_f32(&format!("blk.{il}.indexer.k_norm.weight"))?,
                },
                hc_ffn: load_hc_mtp("hc_ffn")?,
                moe: RefMoeWeights {
                    router: load_mat(
                        &format!("blk.{il}.ffn_gate_inp.weight"),
                        cfg.expert_count,
                        hidden,
                    )?,
                    gate_exps: load_exps(
                        &format!("blk.{il}.ffn_gate_exps.weight"),
                        cfg.expert_count,
                        cfg.expert_ffn_dim,
                        hidden,
                    )?,
                    up_exps: load_exps(
                        &format!("blk.{il}.ffn_up_exps.weight"),
                        cfg.expert_count,
                        cfg.expert_ffn_dim,
                        hidden,
                    )?,
                    down_exps: load_exps(
                        &format!("blk.{il}.ffn_down_exps.weight"),
                        cfg.expert_count,
                        hidden,
                        cfg.expert_ffn_dim,
                    )?,
                    shexp_gate_inp,
                    shexp_gate,
                    shexp_up,
                    shexp_down,
                    hadamard_in_signs,
                    hadamard_down_signs,
                },
            })
        } else {
            None
        };

        let qsa_lora = vec![RefQsaLora::default(); cfg.qsa_trunk_count() + cfg.mtp_layers];
        Ok(Self {
            cfg,
            tok_embd,
            ple_table,
            layers,
            mtp,
            hc_head,
            output,
            qsa_lora,
        })
    }
}

/// Mutable recurrent + KV + QSA indexer + PLE conv history state for [`Qwen4RefModel`].
#[derive(Clone, Debug)]
pub struct Qwen4RefState {
    /// Sequence position (number of tokens processed so far).
    pub pos: usize,
    /// Recent token history (oldest first) for PLE n-gram hashing.
    pub tokens: Vec<u32>,
    /// PLE dilated conv history (`[hist_len, hc_dim]`), where `hist_len = (K - 1) * ngram_size`.
    pub ple_conv_hist: Vec<f32>,
    /// Per-GDN-layer conv histories (`[keep, conv_channels]`).
    pub gdn_conv_hist: Vec<Vec<f32>>,
    /// Per-GDN-layer recurrent states (`[nv, head_dim, head_dim]`).
    pub gdn_state: Vec<Vec<f32>>,
    /// Per-QSA-layer cached K (`[pos, kv_heads * head_dim]`).
    pub qsa_k: Vec<Vec<f32>>,
    /// Per-QSA-layer cached V (`[pos, kv_heads * head_dim]`).
    pub qsa_v: Vec<Vec<f32>>,
    /// Per-QSA-layer raw indexer keys (`[pos, indexer_head_size]`).
    pub idx_k_raw: Vec<Vec<f32>>,
    /// Per-QSA-layer pooled, normed, rotated block keys (`[n_complete_blocks, indexer_head_size]`).
    pub idx_k_pooled: Vec<Vec<f32>>,
}

impl Qwen4RefState {
    /// Allocate zero-initialized state for `cfg`.
    #[must_use]
    pub fn new(cfg: &Qwen4Config) -> Self {
        let gdn_n = cfg.gdn_trunk_count();
        let qsa_n = cfg.qsa_trunk_count() + cfg.mtp_layers;
        let keep = cfg.ssm_conv_kernel.saturating_sub(1);
        let conv_ch = cfg.ssm_conv_channels();
        let state_elems = cfg.ssm_num_v_heads * cfg.ssm_state_size * cfg.ssm_state_size;
        let ple_hist_len = cfg
            .ple
            .as_ref()
            .map_or(0, |p| (p.conv_kernel.saturating_sub(1)) * p.ngram_size);
        Self {
            pos: 0,
            tokens: Vec::new(),
            ple_conv_hist: vec![0.0_f32; ple_hist_len * cfg.hc_dim()],
            gdn_conv_hist: vec![vec![0.0_f32; keep * conv_ch]; gdn_n],
            gdn_state: vec![vec![0.0_f32; state_elems]; gdn_n],
            qsa_k: vec![Vec::new(); qsa_n],
            qsa_v: vec![Vec::new(); qsa_n],
            idx_k_raw: vec![Vec::new(); qsa_n],
            idx_k_pooled: vec![Vec::new(); qsa_n],
        }
    }
}

#[inline]
fn sigmoid_f64(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu_f64(x: f64) -> f64 {
    x * sigmoid_f64(x)
}

#[inline]
fn softplus_f64(x: f64) -> f64 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// RMSNorm over one vector `x` with weight `w` (`f64` reduction).
#[must_use]
pub fn rms_norm_ref(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len();
    let mut ss = 0.0_f64;
    for &v in x {
        ss += f64::from(v) * f64::from(v);
    }
    let inv = 1.0 / (ss / (n as f64) + f64::from(eps)).sqrt();
    let mut out = vec![0.0_f32; n];
    for i in 0..n {
        out[i] = (f64::from(x[i]) * inv * f64::from(w[i])) as f32;
    }
    out
}

/// Grouped RMSNorm over `[hc_mult, hidden]` with `[hc_mult, hidden]` gamma.
#[must_use]
pub fn grouped_rms_norm_ref(x: &[f32], w: &[f32], hc: usize, hidden: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0_f32; hc * hidden];
    for c in 0..hc {
        let base = c * hidden;
        let normed = rms_norm_ref(&x[base..base + hidden], &w[base..base + hidden], eps);
        out[base..base + hidden].copy_from_slice(&normed);
    }
    out
}

/// Apply NeoX split-half partial RoPE to `[0..rope_dim]` of a single head vector.
pub fn apply_neox_rope_ref(head: &mut [f32], pos: usize, rope_dim: usize, freq_base: f32) {
    let half = rope_dim / 2;
    let p = pos as f64;
    let base = f64::from(freq_base);
    for i in 0..half {
        let inv_freq = base.powf(-2.0 * (i as f64) / (rope_dim as f64));
        let theta = p * inv_freq;
        let (sin_t, cos_t) = theta.sin_cos();
        let x0 = f64::from(head[i]);
        let x1 = f64::from(head[i + half]);
        head[i] = (x0 * cos_t - x1 * sin_t) as f32;
        head[i + half] = (x0 * sin_t + x1 * cos_t) as f32;
    }
}

/// Execute `build_hc_mix`: returns `(mixed [hidden], inject Option<[hc]>)`.
#[must_use]
pub fn hc_mix_ref(
    res_hc: &[f32],
    w: &RefHcWeights,
    hc: usize,
    hidden: usize,
    eps: f32,
) -> (Vec<f32>, Option<Vec<f32>>) {
    let xn = grouped_rms_norm_ref(res_hc, &w.norm, hc, hidden, eps);
    let inv_hc = 1.0_f64 / (hc as f64);
    let mut lo = w.down.matvec(&xn);
    for v in &mut lo {
        *v = silu_f64(f64::from(*v) * inv_hc) as f32;
    }
    let gate = w.up.matvec(&lo);
    let mut mixed = vec![0.0_f32; hidden];
    for j in 0..hidden {
        let mut sum = 0.0_f64;
        for c in 0..hc {
            let idx = c * hidden + j;
            sum += f64::from(xn[idx]) * sigmoid_f64(f64::from(gate[idx]));
        }
        mixed[j] = (sum * inv_hc) as f32;
    }
    let inject = w.inject.as_ref().map(|wi| {
        let mut v = wi.matvec(&xn);
        for x in &mut v {
            *x = (f64::from(*x) * inv_hc) as f32;
        }
        v
    });
    (mixed, inject)
}

/// Execute `build_hc_combine`: `res_hc[c, j] += block_out[j] * (2 * sigmoid(inject[c]))`.
pub fn hc_combine_ref(
    res_hc: &mut [f32],
    block_out: &[f32],
    inject: &[f32],
    hc: usize,
    hidden: usize,
) {
    for c in 0..hc {
        let scale = 2.0 * sigmoid_f64(f64::from(inject[c]));
        let base = c * hidden;
        for j in 0..hidden {
            res_hc[base + j] =
                (f64::from(res_hc[base + j]) + f64::from(block_out[j]) * scale) as f32;
        }
    }
}

impl Qwen4RefModel {
    /// Run a single-token step of `qwen4exp`, updating `state` in place and
    /// returning `(logits [vocab_size], h_nextn [hc_dim])`.
    ///
    /// # Errors
    /// Returns [`Refusal::Shape`] if `token_id >= vocab_size` or model tensors
    /// disagree with `cfg`.
    pub fn step(
        &self,
        state: &mut Qwen4RefState,
        token_id: u32,
    ) -> Result<(Vec<f32>, Vec<f32>), Refusal> {
        let cfg = &self.cfg;
        let hidden = cfg.hidden_size;
        let hc = cfg.hc_mult;
        let hc_dim = cfg.hc_dim();
        let tid = token_id as usize;
        if tid >= cfg.vocab_size {
            return Err(shape(
                "qwen4 ref",
                format!("token {tid} >= vocab {}", cfg.vocab_size),
            ));
        }

        // Gather PLE embedding before mutating `state.tokens`.
        let ple_emb: Option<Vec<f32>> =
            if let (Some(ple_cfg), Some(table)) = (&cfg.ple, &self.ple_table) {
                let n_prev = ple_cfg.ngram_size - 1;
                let mut prev = Vec::with_capacity(n_prev);
                for s in 1..=n_prev {
                    if state.tokens.len() >= s {
                        prev.push(state.tokens[state.tokens.len() - s]);
                    }
                }
                let mut rows = vec![0_u32; ple_cfg.n_heads];
                ple_cfg.hash_rows(token_id, &prev, &mut rows);
                let mut emb = vec![0.0_f32; ple_cfg.n_heads * ple_cfg.ple_dim];
                for (h, &r) in rows.iter().enumerate() {
                    let row = r as usize;
                    let src = &table.data[row * ple_cfg.ple_dim..(row + 1) * ple_cfg.ple_dim];
                    emb[h * ple_cfg.ple_dim..(h + 1) * ple_cfg.ple_dim].copy_from_slice(src);
                }
                Some(emb)
            } else {
                None
            };
        state.tokens.push(token_id);

        // Input embedding broadcast across `hc` residual streams.
        let tok_vec = &self.tok_embd.data[tid * hidden..(tid + 1) * hidden];
        let mut res_hc = vec![0.0_f32; hc_dim];
        for c in 0..hc {
            res_hc[c * hidden..(c + 1) * hidden].copy_from_slice(tok_vec);
        }

        let pos = state.pos;
        let mut gdn_idx = 0_usize;
        let mut qsa_idx = 0_usize;

        for (il, layer) in self.layers.iter().enumerate() {
            // Optional blk.1 PLE Engram injection.
            if let (Some(ple_w), Some(ple_cfg), Some(emb)) = (&layer.ple, &cfg.ple, &ple_emb) {
                let key_raw = ple_w.key.matvec(emb);
                let val = ple_w.value.matvec(emb);
                let key =
                    grouped_rms_norm_ref(&key_raw, &ple_w.norm_key, hc, hidden, cfg.rms_norm_eps);
                let query =
                    grouped_rms_norm_ref(&res_hc, &ple_w.norm_query, hc, hidden, cfg.rms_norm_eps);

                let inv_sqrt = 1.0_f64 / (hidden as f64).sqrt();
                let mut gated = vec![0.0_f32; hc_dim];
                for c in 0..hc {
                    let base = c * hidden;
                    let mut dot = 0.0_f64;
                    for j in 0..hidden {
                        dot += f64::from(key[base + j]) * f64::from(query[base + j]);
                    }
                    let s = dot * inv_sqrt;
                    let sgn = if s > 0.0 {
                        1.0
                    } else if s < 0.0 {
                        -1.0
                    } else {
                        0.0
                    };
                    let mag = s.abs().max(1e-6).sqrt();
                    let g = sigmoid_f64(sgn * mag);
                    for j in 0..hidden {
                        gated[base + j] = (f64::from(val[j]) * g) as f32;
                    }
                }

                let normalized =
                    grouped_rms_norm_ref(&gated, &ple_w.norm_conv, hc, hidden, cfg.rms_norm_eps);
                let kern = ple_cfg.conv_kernel;
                let dil = ple_cfg.ngram_size;
                let hist_len = (kern - 1) * dil;
                let mut conv_out = vec![0.0_f32; hc_dim];
                for ch in 0..hc_dim {
                    let mut acc = 0.0_f64;
                    for k in 0..kern {
                        let w_val = f64::from(ple_w.conv1d[ch * kern + k]);
                        let x_val = if k + 1 == kern {
                            f64::from(normalized[ch])
                        } else {
                            // offset back by (kern - 1 - k) * dil
                            let back = (kern - 1 - k) * dil;
                            let slot = hist_len - back;
                            f64::from(state.ple_conv_hist[slot * hc_dim + ch])
                        };
                        acc += w_val * x_val;
                    }
                    conv_out[ch] = silu_f64(acc) as f32;
                }
                // Roll PLE conv history left by 1 frame and append `normalized`.
                if hist_len > 0 {
                    state.ple_conv_hist.copy_within(hc_dim.., 0);
                    let tail = (hist_len - 1) * hc_dim;
                    state.ple_conv_hist[tail..tail + hc_dim].copy_from_slice(&normalized);
                }
                for i in 0..hc_dim {
                    res_hc[i] = (f64::from(res_hc[i])
                        + f64::from(gated[i])
                        + f64::from(conv_out[i])) as f32;
                }
            }

            // Pre-mixer Hyper-Connection.
            let (cur, attn_inject) =
                hc_mix_ref(&res_hc, &layer.hc_attn, hc, hidden, cfg.rms_norm_eps);
            let attn_inject =
                attn_inject.ok_or_else(|| shape("qwen4 ref", "missing attn inject"))?;

            let mixer_out = match &layer.mixer {
                RefMixer::Gdn(gdn) => {
                    let out = self.step_gdn(gdn, &cur, gdn_idx, state);
                    gdn_idx += 1;
                    out
                }
                RefMixer::Qsa(qsa) => {
                    let out = self.step_qsa(qsa, &cur, pos, il, qsa_idx, state)?;
                    qsa_idx += 1;
                    out
                }
            };
            hc_combine_ref(&mut res_hc, &mixer_out, &attn_inject, hc, hidden);

            // Pre-MoE Hyper-Connection.
            let (ffn_in, ffn_inject) =
                hc_mix_ref(&res_hc, &layer.hc_ffn, hc, hidden, cfg.rms_norm_eps);
            let ffn_inject = ffn_inject.ok_or_else(|| shape("qwen4 ref", "missing ffn inject"))?;
            let ffn_out = self.step_moe(&layer.moe, &ffn_in);
            hc_combine_ref(&mut res_hc, &ffn_out, &ffn_inject, hc, hidden);
        }

        state.pos += 1;
        let h_nextn = res_hc.clone();
        let (final_norm, _) = hc_mix_ref(&res_hc, &self.hc_head, hc, hidden, cfg.rms_norm_eps);
        let logits = self.output.matvec(&final_norm);
        Ok((logits, h_nextn))
    }

    /// Execute one native `blk.40` MTP draft step in `f64` precision conditioned on
    /// `token_id`, `mtp_pos`, and `h_nextn` (`[hc_dim]`), returning `(logits, next_h_nextn)`.
    ///
    /// # Errors
    /// Returns [`Refusal::Shape`] if the model has no MTP block or `token_id` is out of bounds.
    pub fn step_mtp(
        &self,
        state: &mut Qwen4RefState,
        token_id: u32,
        mtp_pos: usize,
        h_nextn: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>), Refusal> {
        let Some(ref mtp) = self.mtp else {
            return Err(shape("qwen4 ref", "MTP block not loaded"));
        };
        let cfg = &self.cfg;
        let hidden = cfg.hidden_size;
        let hc = cfg.hc_mult;
        let hc_dim = cfg.hc_dim();
        let tok = token_id as usize;
        if tok >= cfg.vocab_size || h_nextn.len() != hc_dim {
            return Err(shape("qwen4 ref", "MTP token_id or h_nextn shape invalid"));
        }
        let mtp_qsa_slot = cfg.qsa_trunk_count();
        let kv_stride = cfg.attn_kv_heads * cfg.attn_head_dim;
        let cur_mtp_len = state.qsa_k[mtp_qsa_slot].len() / kv_stride;
        if mtp_pos >= cfg.context_length || mtp_pos > cur_mtp_len {
            return Err(shape(
                "qwen4 ref",
                format!(
                    "MTP position {mtp_pos} out of valid range 0..={} (ctx {})",
                    cur_mtp_len.min(cfg.context_length.saturating_sub(1)),
                    cfg.context_length
                ),
            ));
        }

        let emb = &self.tok_embd.data[tok * hidden..(tok + 1) * hidden];
        let e_norm = rms_norm_ref(emb, &mtp.enorm, cfg.rms_norm_eps);
        let mut h_norm = vec![0.0_f32; hc_dim];
        for c in 0..hc {
            let hs = &h_nextn[c * hidden..(c + 1) * hidden];
            let hw = &mtp.hnorm[c * hidden..(c + 1) * hidden];
            let hn = rms_norm_ref(hs, hw, cfg.rms_norm_eps);
            h_norm[c * hidden..(c + 1) * hidden].copy_from_slice(&hn);
        }
        let mut res_hc = vec![0.0_f32; hc_dim];
        let mut eh = vec![0.0_f32; 2 * hidden];
        for c in 0..hc {
            eh[..hidden].copy_from_slice(&e_norm);
            eh[hidden..].copy_from_slice(&h_norm[c * hidden..(c + 1) * hidden]);
            let proj = mtp.eh_proj.matvec(&eh);
            res_hc[c * hidden..(c + 1) * hidden].copy_from_slice(&proj);
        }

        let (cur, attn_inject) = hc_mix_ref(&res_hc, &mtp.hc_attn, hc, hidden, cfg.rms_norm_eps);
        let attn_inject =
            attn_inject.ok_or_else(|| shape("qwen4 ref", "missing mtp attn inject"))?;
        let attn_out =
            self.step_qsa(&mtp.qsa, &cur, mtp_pos, mtp.layer_idx, mtp_qsa_slot, state)?;
        hc_combine_ref(&mut res_hc, &attn_out, &attn_inject, hc, hidden);

        let (ffn_in, ffn_inject) = hc_mix_ref(&res_hc, &mtp.hc_ffn, hc, hidden, cfg.rms_norm_eps);
        let ffn_inject = ffn_inject.ok_or_else(|| shape("qwen4 ref", "missing mtp ffn inject"))?;
        let ffn_out = self.step_moe(&mtp.moe, &ffn_in);
        hc_combine_ref(&mut res_hc, &ffn_out, &ffn_inject, hc, hidden);

        let next_h = res_hc.clone();
        let (final_norm, _) = hc_mix_ref(&res_hc, &mtp.hc_head, hc, hidden, cfg.rms_norm_eps);
        let logits = self.output.matvec(&final_norm);
        Ok((logits, next_h))
    }

    fn step_gdn(
        &self,
        w: &RefGdnWeights,
        cur: &[f32],
        gdn_idx: usize,
        state: &mut Qwen4RefState,
    ) -> Vec<f32> {
        let cfg = &self.cfg;
        let nk = cfg.ssm_num_k_heads;
        let nv = cfg.ssm_num_v_heads;
        let d = cfg.ssm_state_size;
        let conv_ch = cfg.ssm_conv_channels();
        let kern = cfg.ssm_conv_kernel;
        let keep = kern - 1;

        let qkv_raw = w.wqkv.matvec(cur);
        let z = w.wz.matvec(cur);
        let beta_raw = w.beta.matvec(cur);
        let alpha_raw = w.alpha.matvec(cur);

        // Causal depthwise conv1d + SiLU + rolling history update.
        let hist = &mut state.gdn_conv_hist[gdn_idx];
        let mut conv_out = vec![0.0_f32; conv_ch];
        for ch in 0..conv_ch {
            let mut acc = 0.0_f64;
            for tap in 0..keep {
                acc += f64::from(hist[tap * conv_ch + ch]) * f64::from(w.conv1d[ch * kern + tap]);
            }
            acc += f64::from(qkv_raw[ch]) * f64::from(w.conv1d[ch * kern + keep]);
            conv_out[ch] = silu_f64(acc) as f32;
        }
        if keep > 0 {
            hist.copy_within(conv_ch.., 0);
            hist[(keep - 1) * conv_ch..].copy_from_slice(&qkv_raw);
        }

        // Split convolved Q, K, V and L2-normalize Q and K (scale Q by 1/sqrt(d)).
        let key_dim = nk * d;
        let mut q = conv_out[0..key_dim].to_vec();
        let mut k = conv_out[key_dim..2 * key_dim].to_vec();
        let v = &conv_out[2 * key_dim..2 * key_dim + nv * d];
        let eps = f64::from(cfg.rms_norm_eps);
        let q_scale = 1.0_f64 / (d as f64).sqrt();
        for h in 0..nk {
            let base = h * d;
            let mut sq = 0.0_f64;
            let mut sk = 0.0_f64;
            for i in 0..d {
                sq += f64::from(q[base + i]).powi(2);
                sk += f64::from(k[base + i]).powi(2);
            }
            let iq = q_scale / (sq + eps).sqrt();
            let ik = 1.0 / (sk + eps).sqrt();
            for i in 0..d {
                q[base + i] = (f64::from(q[base + i]) * iq) as f32;
                k[base + i] = (f64::from(k[base + i]) * ik) as f32;
            }
        }

        // DeltaNet state update per value head.
        let ssm_s = &mut state.gdn_state[gdn_idx];
        let mut y = vec![0.0_f32; nv * d];
        for hv in 0..nv {
            let hk = hv % nk;
            let beta = sigmoid_f64(f64::from(beta_raw[hv]));
            let g_log = softplus_f64(f64::from(alpha_raw[hv]) + f64::from(w.dt_bias[hv]))
                * f64::from(w.ssm_a[hv]);
            let decay = g_log.exp();
            let qh = &q[hk * d..(hk + 1) * d];
            let kh = &k[hk * d..(hk + 1) * d];
            let vh = &v[hv * d..(hv + 1) * d];
            let sh = &mut ssm_s[hv * d * d..(hv + 1) * d * d];
            for row in 0..d {
                let srow = &mut sh[row * d..(row + 1) * d];
                let mut pred = 0.0_f64;
                for col in 0..d {
                    let dec = f64::from(srow[col]) * decay;
                    srow[col] = dec as f32;
                    pred += dec * f64::from(kh[col]);
                }
                let delta = (f64::from(vh[row]) - pred) * beta;
                let mut out_val = 0.0_f64;
                for col in 0..d {
                    let upd = f64::from(srow[col]) + f64::from(kh[col]) * delta;
                    srow[col] = upd as f32;
                    out_val += upd * f64::from(qh[col]);
                }
                y[hv * d + row] = out_val as f32;
            }
        }

        // Qwen4 GDN gated norm: RMSNorm(y, ssm_norm) * sigmoid(z)  (NOT SiLU!)
        let mut normed = vec![0.0_f32; nv * d];
        for hv in 0..nv {
            let base = hv * d;
            let ny = rms_norm_ref(&y[base..base + d], &w.norm, cfg.rms_norm_eps);
            for i in 0..d {
                normed[base + i] = (f64::from(ny[i]) * sigmoid_f64(f64::from(z[base + i]))) as f32;
            }
        }

        w.out.matvec(&normed)
    }

    fn step_qsa(
        &self,
        w: &RefQsaWeights,
        cur: &[f32],
        pos: usize,
        il: usize,
        qsa_idx: usize,
        state: &mut Qwen4RefState,
    ) -> Result<Vec<f32>, Refusal> {
        let cfg = &self.cfg;
        let nh = cfg.attn_heads;
        let nkv = cfg.attn_kv_heads;
        let hd = cfg.attn_head_dim;
        let kpool = cfg.compress_ratios[il];
        let idx_dim = cfg.indexer_head_size;
        let n_idx_h = cfg.indexer_n_head;
        let kv_stride = nkv * hd;
        let cur_len = state.qsa_k[qsa_idx].len() / kv_stride;
        if pos >= cfg.context_length || pos > cur_len {
            return Err(shape(
                "qwen4 ref",
                format!(
                    "QSA position {pos} out of valid range 0..={cur_len} (ctx {})",
                    cfg.context_length
                ),
            ));
        }
        if pos < cur_len {
            state.qsa_k[qsa_idx].truncate(pos * kv_stride);
            state.qsa_v[qsa_idx].truncate(pos * kv_stride);
            if let Some(n_keep_blocks) = pos.checked_div(kpool) {
                state.idx_k_raw[qsa_idx].truncate(pos * idx_dim);
                state.idx_k_pooled[qsa_idx].truncate(n_keep_blocks * idx_dim);
            }
        }

        // 1) Update indexer cache and compute selected KV positions when QSA is active.
        let selected: Option<Vec<usize>> = if let Some(n_blocks) = (pos + 1).checked_div(kpool) {
            let k_raw = w.idx_k_proj.matvec(cur);
            state.idx_k_raw[qsa_idx].extend_from_slice(&k_raw);
            let total_toks = pos + 1;
            if total_toks.is_multiple_of(kpool) {
                let b = n_blocks - 1;
                let mut mean = vec![0.0_f32; idx_dim];
                for m in 0..kpool {
                    let p = b * kpool + m;
                    let src = &state.idx_k_raw[qsa_idx][p * idx_dim..(p + 1) * idx_dim];
                    for d in 0..idx_dim {
                        mean[d] += src[d];
                    }
                }
                for v in &mut mean {
                    *v /= kpool as f32;
                }
                let mut pooled = rms_norm_ref(&mean, &w.idx_k_norm, cfg.rms_norm_eps);
                apply_neox_rope_ref(&mut pooled, b * kpool, cfg.rope_dim, cfg.rope_freq_base);
                state.idx_k_pooled[qsa_idx].extend_from_slice(&pooled);
            }
            let max_blocks = cfg.indexer_top_k.checked_div(kpool).unwrap_or(0);
            if n_blocks > max_blocks {
                let q_raw = w.idx_q_proj.matvec(cur);
                let mut iq = vec![0.0_f32; n_idx_h * idx_dim];
                for h in 0..n_idx_h {
                    let mut qh = rms_norm_ref(
                        &q_raw[h * idx_dim..(h + 1) * idx_dim],
                        &w.idx_q_norm,
                        cfg.rms_norm_eps,
                    );
                    apply_neox_rope_ref(&mut qh, pos, cfg.rope_dim, cfg.rope_freq_base);
                    iq[h * idx_dim..(h + 1) * idx_dim].copy_from_slice(&qh);
                }
                let inv_sqrt = 1.0_f64 / (idx_dim as f64).sqrt();
                let mut block_scores: Vec<(usize, f64)> = Vec::with_capacity(n_blocks);
                for b in 0..n_blocks {
                    let pk = &state.idx_k_pooled[qsa_idx][b * idx_dim..(b + 1) * idx_dim];
                    let mut sum = 0.0_f64;
                    for h in 0..n_idx_h {
                        let qh = &iq[h * idx_dim..(h + 1) * idx_dim];
                        let mut dot = 0.0_f64;
                        for d in 0..idx_dim {
                            dot += f64::from(qh[d]) * f64::from(pk[d]);
                        }
                        if dot > 0.0 {
                            sum += dot * inv_sqrt;
                        }
                    }
                    block_scores.push((b, sum));
                }
                block_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                let mut keep = Vec::with_capacity(cfg.indexer_top_k.saturating_add(kpool));
                for &(b, _) in block_scores.iter().take(max_blocks) {
                    for m in 0..kpool {
                        keep.push(b * kpool + m);
                    }
                }
                for tail_p in (n_blocks * kpool)..total_toks {
                    keep.push(tail_p);
                }
                keep.sort_unstable();
                Some(keep)
            } else {
                None
            }
        } else {
            None
        };

        // 2) Interleaved [q | gate] projection, per-head Q/K RMSNorm, partial IMRoPE.
        let lora = self.qsa_lora.get(qsa_idx);
        let mut qg = w.wq.matvec(cur);
        apply_ref_lora(lora.and_then(|l| l.q.as_ref()), cur, &mut qg);
        let mut k_raw = w.wk.matvec(cur);
        apply_ref_lora(lora.and_then(|l| l.k.as_ref()), cur, &mut k_raw);
        let mut v_raw = w.wv.matvec(cur);
        apply_ref_lora(lora.and_then(|l| l.v.as_ref()), cur, &mut v_raw);

        let mut q = vec![0.0_f32; nh * hd];
        let mut gate = vec![0.0_f32; nh * hd];
        for h in 0..nh {
            let src = &qg[h * 2 * hd..(h + 1) * 2 * hd];
            let mut qh = rms_norm_ref(&src[0..hd], &w.q_norm, cfg.rms_norm_eps);
            apply_neox_rope_ref(&mut qh, pos, cfg.rope_dim, cfg.rope_freq_base);
            q[h * hd..(h + 1) * hd].copy_from_slice(&qh);
            gate[h * hd..(h + 1) * hd].copy_from_slice(&src[hd..2 * hd]);
        }

        let mut k = vec![0.0_f32; nkv * hd];
        for h in 0..nkv {
            let mut kh = rms_norm_ref(&k_raw[h * hd..(h + 1) * hd], &w.k_norm, cfg.rms_norm_eps);
            apply_neox_rope_ref(&mut kh, pos, cfg.rope_dim, cfg.rope_freq_base);
            k[h * hd..(h + 1) * hd].copy_from_slice(&kh);
        }

        state.qsa_k[qsa_idx].extend_from_slice(&k);
        state.qsa_v[qsa_idx].extend_from_slice(&v_raw);

        // 3) Causal GQA over selected positions (or all 0..=pos when <= top_k).
        let scale = 1.0_f64 / (hd as f64).sqrt();
        let kv_stride = nkv * hd;
        let gqa_group = nh / nkv;
        let mut attn_out = vec![0.0_f32; nh * hd];
        let all_positions: Vec<usize>;
        let attend_pos: &[usize] = if let Some(ref sel) = selected {
            sel.as_slice()
        } else {
            all_positions = (0..=pos).collect();
            &all_positions
        };

        for h in 0..nh {
            let kh_idx = h / gqa_group;
            let qh = &q[h * hd..(h + 1) * hd];
            let mut max_s = f64::NEG_INFINITY;
            let mut scores = Vec::with_capacity(attend_pos.len());
            for &p in attend_pos {
                let kv_off = p * kv_stride + kh_idx * hd;
                let kp = &state.qsa_k[qsa_idx][kv_off..kv_off + hd];
                let mut dot = 0.0_f64;
                for d in 0..hd {
                    dot += f64::from(qh[d]) * f64::from(kp[d]);
                }
                let s = dot * scale;
                if s > max_s {
                    max_s = s;
                }
                scores.push(s);
            }
            let mut sum_e = 0.0_f64;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                sum_e += *s;
            }
            let inv_e = 1.0 / sum_e;
            let mut acc = vec![0.0_f64; hd];
            for (&p, &w_p) in attend_pos.iter().zip(scores.iter()) {
                let prob = w_p * inv_e;
                let kv_off = p * kv_stride + kh_idx * hd;
                let vp = &state.qsa_v[qsa_idx][kv_off..kv_off + hd];
                for d in 0..hd {
                    acc[d] += prob * f64::from(vp[d]);
                }
            }
            for d in 0..hd {
                let g = sigmoid_f64(f64::from(gate[h * hd + d]));
                attn_out[h * hd + d] = (acc[d] * g) as f32;
            }
        }

        let mut o_out = w.wo.matvec(&attn_out);
        apply_ref_lora(lora.and_then(|l| l.o.as_ref()), &attn_out, &mut o_out);
        Ok(o_out)
    }

    fn step_moe(&self, w: &RefMoeWeights, cur: &[f32]) -> Vec<f32> {
        let cfg = &self.cfg;
        let hidden = cfg.hidden_size;
        let n_exp = cfg.expert_count;
        let k_used = cfg.expert_used_count;

        let logits = w.router.matvec(cur);
        let max_l = logits
            .iter()
            .copied()
            .map(f64::from)
            .fold(f64::NEG_INFINITY, f64::max);
        let mut probs: Vec<(usize, f64)> = logits
            .iter()
            .enumerate()
            .map(|(i, &v)| (i, (f64::from(v) - max_l).exp()))
            .collect();
        let sum_all: f64 = probs.iter().map(|(_, p)| *p).sum();
        for (_, p) in &mut probs {
            *p /= sum_all;
        }
        probs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let topk = &probs[..k_used.min(n_exp)];
        let sum_k: f64 = topk
            .iter()
            .map(|(_, p)| *p)
            .sum::<f64>()
            .max(6.103_515_625e-5);
        let scale = if cfg.expert_weights_scale > 0.0 {
            f64::from(cfg.expert_weights_scale)
        } else {
            1.0
        };

        let moe_in: Vec<f32> =
            if let (Some(hcfg), Some(signs)) = (&cfg.hadamard, &w.hadamard_in_signs) {
                fwht_ref(cur, signs, hcfg.block_size.min(hidden), hcfg.sign_mode)
            } else {
                cur.to_vec()
            };

        let mut out = vec![0.0_f64; hidden];
        for &(eid, p) in topk {
            let weight = (p / sum_k) * scale;
            let g = w.gate_exps[eid].matvec(&moe_in);
            let u = w.up_exps[eid].matvec(&moe_in);
            let mut mid = vec![0.0_f32; g.len()];
            for i in 0..g.len() {
                mid[i] = (silu_f64(f64::from(g[i])) * f64::from(u[i])) as f32;
            }
            let down_in = if let (Some(hcfg), Some(signs)) = (&cfg.hadamard, &w.hadamard_down_signs)
            {
                let blk = if mid.len() == 512 {
                    512
                } else {
                    hcfg.block_size
                };
                fwht_ref(&mid, signs, blk, hcfg.sign_mode)
            } else {
                mid
            };
            let d = w.down_exps[eid].matvec(&down_in);
            for i in 0..hidden {
                out[i] += weight * f64::from(d[i]);
            }
        }

        if let (Some(gi), Some(sg), Some(su), Some(sd)) =
            (&w.shexp_gate_inp, &w.shexp_gate, &w.shexp_up, &w.shexp_down)
        {
            let mut gate_dot = 0.0_f64;
            for i in 0..hidden {
                gate_dot += f64::from(gi[i]) * f64::from(cur[i]);
            }
            let sh_scale = sigmoid_f64(gate_dot);
            let g = sg.matvec(cur);
            let u = su.matvec(cur);
            let mut mid = vec![0.0_f32; g.len()];
            for i in 0..g.len() {
                mid[i] = (silu_f64(f64::from(g[i])) * f64::from(u[i])) as f32;
            }
            let d = sd.matvec(&mid);
            for i in 0..hidden {
                out[i] += sh_scale * f64::from(d[i]);
            }
        }

        out.into_iter().map(|v| v as f32).collect()
    }
}
