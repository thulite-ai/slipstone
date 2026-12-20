//! Pure-Rust FP32 CPU reference engine for **`NemoChonk-Nano-95B-A7B`**
//! (`Mistral 5 Preview` / `mistral_large5`).
//!
//! Implements every architectural equation verified against
//! `vllm/models/mistral/mistral_large5/nvidia/`:
//! - 3-stream Bounded Wide Residual (`read`, `write` with `gamma = 1 - max_forget * sigmoid(-retention_logit)`, `readout`)
//! - Gated DeltaProduct (`num_householder = 3`, causal conv1d + SiLU, head-major
//!   `[HV, 3, D]` layout, IEEE `exp`/`ln_1p` softplus threshold 20, L2-normalized
//!   Q/K with `1e-6` eps, and `o_norm` with `norm_before_gate = false`)
//! - NoPE MQA-1 (`n_kv_heads = 1`, `head_dim = 256`) + DSA Lightning Indexer
//!   (standard **LayerNorm** `q_input_norm` & `k_norm` with bias, `eps = 1e-6`,
//!   `weights_scale = 128^-0.5 * 4^-0.5`, `ReLU(q . k)` top-K causal selection)
//! - Dense Tanh-Clamped Squared ReLU MLP (`clamp = 16.0`)
//! - Shortcut LatentMoE (routed branch reads streams BEFORE mixer; shared branch
//!   reads AFTER mixer; score-space or logit-space sigmoid + bias top-K routing;
//!   packed MXFP4 routed experts + latent RMSNorm + up/down projections)
//! - Depth-3 MoE+SDSA MTP head (`mtp_norm_e`, `mtp_norm_h`, `mtp_linear`,
//!   single Shortcut MoE + Sparse MQA block outside wide residual, `mtp_norm`).
//!
//! Used as the bit-accurate ground-truth oracle for both the NVIDIA CUDA PTX
//! and Apple Silicon Metal 4 backends.
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::doc_markdown,
    clippy::indexing_slicing,
    clippy::integer_division,
    clippy::items_after_statements,
    clippy::large_enum_variant,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Explicit FP32 reference math over validated model dimensions"
)]

use super::config::{BlockSpec, FfnKind, MixerKind, NemoChonkConfig, RouterBiasSpace};
use super::quant::{clamped_relu2, dot_mxfp4_row_f32, round_bf16};

/// Weight matrix stored either as FP32 (for synthetic CPU/GPU parity tests) or
/// packed MXFP4 (`U8` weights + `U8` UE8M0 block-32 scales).
#[derive(Clone, Debug)]
pub enum RefLinear {
    /// Dense FP32 row-major `[rows, cols]`.
    F32 {
        /// Output dimension.
        rows: usize,
        /// Input dimension.
        cols: usize,
        /// Row-major weights.
        data: Vec<f32>,
    },
    /// Packed MXFP4 row-major (`w: [rows, cols/2]`, `s: [rows, cols/32]`).
    MxFp4 {
        /// Output dimension.
        rows: usize,
        /// Input dimension.
        cols: usize,
        /// Packed E2M1 nibbles (even in low nibble, odd in high nibble).
        weight: Vec<u8>,
        /// UE8M0 power-of-two block-32 scales.
        scale: Vec<u8>,
    },
}

impl RefLinear {
    /// Output rows.
    #[must_use]
    pub const fn rows(&self) -> usize {
        match self {
            Self::F32 { rows, .. } | Self::MxFp4 { rows, .. } => *rows,
        }
    }

    /// Input columns.
    #[must_use]
    pub const fn cols(&self) -> usize {
        match self {
            Self::F32 { cols, .. } | Self::MxFp4 { cols, .. } => *cols,
        }
    }

    /// Matrix-vector multiply `y = W @ x`.
    #[must_use]
    pub fn matvec(&self, x: &[f32]) -> Vec<f32> {
        let rows = self.rows();
        let cols = self.cols();
        debug_assert_eq!(x.len(), cols);
        let mut out = vec![0.0_f32; rows];
        match self {
            Self::F32 { data, .. } => {
                for r in 0..rows {
                    let row = &data[r * cols..(r + 1) * cols];
                    let mut acc = 0.0_f32;
                    for c in 0..cols {
                        acc = row[c].mul_add(x[c], acc);
                    }
                    out[r] = acc;
                }
            }
            Self::MxFp4 { weight, scale, .. } => {
                let w_stride = cols / 2;
                let s_stride = cols / 32;
                for r in 0..rows {
                    out[r] = dot_mxfp4_row_f32(
                        &weight[r * w_stride..(r + 1) * w_stride],
                        &scale[r * s_stride..(r + 1) * s_stride],
                        x,
                    );
                }
            }
        }
        out
    }
}

/// Wide-residual read/write connection parameters (`3` scalars each in Nano).
#[derive(Clone, Debug)]
pub struct RefWideConn {
    /// Read logits `[num_streams]`.
    pub read_logit: Vec<f32>,
    /// Write logits `[num_streams]`.
    pub write_logit: Vec<f32>,
    /// Retention logits `[num_streams]`.
    pub retention_logit: Vec<f32>,
}

/// GDP mixer reference weights.
#[derive(Clone, Debug)]
pub struct RefGdpWeights {
    /// `wq [q_dim, dim]`
    pub wq: RefLinear,
    /// `wk [k_dim, dim]` (head-major `[HV, NHH, Dk]`)
    pub wk: RefLinear,
    /// `wv [v_dim, dim]` (head-major `[HV, NHH, Dv]`)
    pub wv: RefLinear,
    /// `wo_gate [o_dim, dim]`
    pub wo_gate: RefLinear,
    /// `w_decay [HV, dim]`
    pub w_decay: RefLinear,
    /// `w_beta [HV * NHH, dim]` (head-major `[HV, NHH]`)
    pub w_beta: RefLinear,
    /// `wo [dim, o_dim]`
    pub wo: RefLinear,
    /// `q_conv1d [q_dim, kernel]`
    pub q_conv1d: Vec<f32>,
    /// `k_conv1d [k_dim, kernel]`
    pub k_conv1d: Vec<f32>,
    /// `v_conv1d [v_dim, kernel]`
    pub v_conv1d: Vec<f32>,
    /// `decay.A_log [HV]`
    pub a_log: Vec<f32>,
    /// `decay.dt_bias [HV]`
    pub dt_bias: Vec<f32>,
    /// `o_norm.weight [o_dim]`
    pub o_norm: Vec<f32>,
}

/// DSA Lightning Indexer reference weights.
#[derive(Clone, Debug)]
pub struct RefIndexerWeights {
    /// Standard LayerNorm `q_input_norm.weight [dim]`.
    pub q_input_norm_w: Vec<f32>,
    /// Standard LayerNorm `q_input_norm.bias [dim]`.
    pub q_input_norm_b: Vec<f32>,
    /// `wq_b [dsa_n_heads * dsa_head_dim, dim]`.
    pub wq_b: RefLinear,
    /// `wk [dsa_head_dim, dim]`.
    pub wk: RefLinear,
    /// `weights_proj [dsa_n_heads, dim]`.
    pub weights_proj: RefLinear,
    /// Standard LayerNorm `k_norm.weight [dsa_head_dim]`.
    pub k_norm_w: Vec<f32>,
    /// Standard LayerNorm `k_norm.bias [dsa_head_dim]`.
    pub k_norm_b: Vec<f32>,
}

/// Sparse MQA-1 mixer reference weights.
#[derive(Clone, Debug)]
pub struct RefSparseMqaWeights {
    /// `wq [n_heads * head_dim, dim]`
    pub wq: RefLinear,
    /// `wk [head_dim, dim]`
    pub wk: RefLinear,
    /// `wv [head_dim, dim]`
    pub wv: RefLinear,
    /// `wo [dim, n_heads * head_dim]`
    pub wo: RefLinear,
    /// Optional DSA Lightning Indexer (`has_indexer == true`).
    pub indexer: Option<RefIndexerWeights>,
}

/// Mixer variant weights for one fused decoder block.
#[derive(Clone, Debug)]
pub enum RefMixer {
    /// Gated DeltaProduct mixer.
    Gdp(RefGdpWeights),
    /// NoPE Sparse MQA-1 mixer.
    SparseMqa(RefSparseMqaWeights),
}

/// Dense Clamped Squared-ReLU MLP weights.
#[derive(Clone, Debug)]
pub struct RefDenseMlp {
    /// `w1 [hidden_dim, dim]`
    pub w1: RefLinear,
    /// `w2 [dim, hidden_dim]`
    pub w2: RefLinear,
}

/// Single routed expert `(w1, w2)` in latent space.
#[derive(Clone, Debug)]
pub struct RefExpert {
    /// `w1 [expert_hidden_dim, latent_dim]`
    pub w1: RefLinear,
    /// `w2 [latent_dim, expert_hidden_dim]`
    pub w2: RefLinear,
}

/// Shortcut LatentMoE reference weights.
#[derive(Clone, Debug)]
pub struct RefShortcutMoe {
    /// Shortcut wide-residual read logits `[num_streams]` (`None` in MTP head).
    pub shortcut_read_logit: Option<Vec<f32>>,
    /// `shortcut_moe_pre_norm.weight [dim]`.
    pub shortcut_norm: Vec<f32>,
    /// `gate.weight [num_experts, dim]`.
    pub gate: RefLinear,
    /// Optional `router_biases [num_experts]`.
    pub router_biases: Option<Vec<f32>>,
    /// `routed_expert_down_proj [latent_dim, dim]`.
    pub down_proj: RefLinear,
    /// `routed_expert_norm [latent_dim]`.
    pub latent_norm: Vec<f32>,
    /// `routed_expert_up_proj [dim, latent_dim]`.
    pub up_proj: RefLinear,
    /// `experts[0..num_experts]`.
    pub experts: Vec<RefExpert>,
    /// `shared_experts` (`w1 [expert_hidden_dim * n_shared, dim]`, `w2 [dim, ...]`).
    pub shared: RefDenseMlp,
}

/// FFN variant weights for one fused decoder block.
#[derive(Clone, Debug)]
pub enum RefFfn {
    /// Mixer-only block.
    None,
    /// Dense Clamped Squared-ReLU MLP.
    Dense(RefDenseMlp),
    /// Shortcut LatentMoE.
    ShortcutMoE(RefShortcutMoe),
}

/// Complete weights for one fused decoder block.
#[derive(Clone, Debug)]
pub struct RefBlockWeights {
    /// Block metadata.
    pub spec: BlockSpec,
    /// Mixer pre-norm `attention_norm.weight [dim]`.
    pub attn_norm: Vec<f32>,
    /// Mixer wide-residual read/write ports.
    pub attn_conn: RefWideConn,
    /// Mixer weights.
    pub mixer: RefMixer,
    /// Optional FFN post-mixer pre-norm `ffn_norm.weight [dim]`.
    pub ffn_norm: Option<Vec<f32>>,
    /// Optional FFN wide-residual read/write ports.
    pub ffn_conn: Option<RefWideConn>,
    /// FFN weights.
    pub ffn: RefFfn,
}

/// Complete weights for the optional Depth-3 MoE+SDSA MTP head.
#[derive(Clone, Debug)]
pub struct RefMtpWeights {
    /// `mtp_norm_e [dim]`.
    pub norm_e: Vec<f32>,
    /// `mtp_norm_h [dim]`.
    pub norm_h: Vec<f32>,
    /// `mtp_linear [dim, 2 * dim]`.
    pub eh_proj: RefLinear,
    /// `mtp_layers.0.attention_norm [dim]`.
    pub attn_norm: Vec<f32>,
    /// `mtp_layers.0.attention` (Sparse MQA + DSA indexer).
    pub attn: RefSparseMqaWeights,
    /// `mtp_layers.0.ffn_norm [dim]`.
    pub ffn_norm: Vec<f32>,
    /// `mtp_layers.0` Shortcut LatentMoE (plain residual, no wide streams).
    pub moe: RefShortcutMoe,
    /// `mtp_norm [dim]`.
    pub final_norm: Vec<f32>,
}

/// Complete FP32 CPU reference weights for a NemoChonk model.
#[derive(Clone, Debug)]
pub struct RefModel {
    /// Hyperparameters.
    pub cfg: NemoChonkConfig,
    /// Token embeddings `[vocab_size, dim]`.
    pub tok_embeddings: Vec<f32>,
    /// Fused decoder blocks.
    pub blocks: Vec<RefBlockWeights>,
    /// Final wide-residual readout logits `[num_streams]`.
    pub readout_logit: Vec<f32>,
    /// Final `norm.weight [dim]`.
    pub final_norm: Vec<f32>,
    /// `output.weight [vocab_size, dim]`.
    pub lm_head: RefLinear,
    /// Optional MTP drafter head.
    pub mtp: Option<RefMtpWeights>,
}

/// Per-layer GDP recurrent + causal-conv1d state.
#[derive(Clone, Debug)]
pub struct RefGdpState {
    /// Last `kernel - 1` pre-conv inputs for `[q | k | v]` (`[(kernel - 1) * conv_dim]`,
    /// ring shifted on each step).
    pub conv_buf: Vec<f32>,
    /// FP32 recurrent state `[HV, Dv, Dk]`.
    pub ssm: Vec<f32>,
}

/// Per-layer Sparse MQA + DSA indexer KV cache.
#[derive(Clone, Debug)]
pub struct RefMqaCache {
    /// Cached K vectors `[pos, head_dim]`.
    pub k: Vec<Vec<f32>>,
    /// Cached V vectors `[pos, head_dim]`.
    pub v: Vec<Vec<f32>>,
    /// Cached LayerNorm'd indexer K vectors `[pos, dsa_head_dim]`.
    pub idx_k: Vec<Vec<f32>>,
}

/// Mutable runtime state for the NemoChonk CPU reference engine (cloneable for
/// exact rollback / snapshot testing).
#[derive(Clone, Debug)]
pub struct RefState {
    /// Current token position (number of tokens processed so far).
    pub pos: usize,
    /// GDP layer states (`len == cfg.num_gdp_layers`).
    pub gdp: Vec<RefGdpState>,
    /// Sparse MQA layer caches (`len == cfg.num_attn_layers`).
    pub mqa: Vec<RefMqaCache>,
    /// Optional MTP Sparse MQA cache.
    pub mtp_mqa: Option<RefMqaCache>,
    /// Last trunk pre-final-norm / post-final-norm hidden state `[dim]` (after `final_norm`,
    /// matching `NemotronShortcutTextModel.forward` -> `mtp_norm_h`).
    pub last_hidden: Vec<f32>,
}

impl RefState {
    /// Allocate a fresh zero-initialized state for `cfg`.
    #[must_use]
    pub fn new(cfg: &NemoChonkConfig) -> Self {
        let conv_dim = cfg.gdp_q_dim() + cfg.gdp_k_dim() + cfg.gdp_v_dim();
        let conv_len = cfg.gdp_conv_kernel - 1;
        let ssm_len = cfg.gdp_n_v_heads * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim;
        let gdp = (0..cfg.num_gdp_layers)
            .map(|_| RefGdpState {
                conv_buf: vec![0.0_f32; conv_len * conv_dim],
                ssm: vec![0.0_f32; ssm_len],
            })
            .collect();
        let mqa = (0..cfg.num_attn_layers)
            .map(|_| RefMqaCache {
                k: Vec::new(),
                v: Vec::new(),
                idx_k: Vec::new(),
            })
            .collect();
        let mtp_mqa = (cfg.mtp_n_layers > 0).then(|| RefMqaCache {
            k: Vec::new(),
            v: Vec::new(),
            idx_k: Vec::new(),
        });
        Self {
            pos: 0,
            gdp,
            mqa,
            mtp_mqa,
            last_hidden: vec![0.0_f32; cfg.dim],
        }
    }
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0_f32 / (1.0_f32 + (-x).exp())
}

#[inline]
fn silu_f32(x: f32) -> f32 {
    x * sigmoid_f32(x)
}

#[inline]
fn softplus_f32(x: f32) -> f32 {
    if x > 20.0_f32 { x } else { x.exp().ln_1p() }
}

/// RMSNorm (`x * rsqrt(mean(x^2) + eps) * w`) with FP32 accumulation.
#[must_use]
pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len();
    debug_assert_eq!(n, weight.len());
    let mut sum_sq = 0.0_f32;
    for &v in x {
        sum_sq = v.mul_add(v, sum_sq);
    }
    let inv = 1.0_f32 / (sum_sq / (n as f32) + eps).sqrt();
    let mut out = vec![0.0_f32; n];
    for i in 0..n {
        out[i] = x[i] * inv * weight[i];
    }
    out
}

/// Standard LayerNorm (`(x - mean) * rsqrt(var + eps) * w + b`, used by DSA indexer).
#[must_use]
pub fn layer_norm(x: &[f32], weight: &[f32], bias: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len();
    debug_assert_eq!(n, weight.len());
    debug_assert_eq!(n, bias.len());
    let mean = x.iter().copied().sum::<f32>() / (n as f32);
    let mut var = 0.0_f32;
    for &v in x {
        let d = v - mean;
        var = d.mul_add(d, var);
    }
    let inv = 1.0_f32 / (var / (n as f32) + eps).sqrt();
    let mut out = vec![0.0_f32; n];
    for i in 0..n {
        out[i] = (x[i] - mean) * inv * weight[i] + bias[i];
    }
    out
}

/// Wide-residual read: `sum_s sigmoid(read_logit[s]) * streams[s]`.
#[must_use]
pub fn wide_read(streams: &[f32], read_logit: &[f32], dim: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; dim];
    for (s, &logit) in read_logit.iter().enumerate() {
        let factor = sigmoid_f32(logit);
        let src = &streams[s * dim..(s + 1) * dim];
        for i in 0..dim {
            out[i] = factor.mul_add(src[i], out[i]);
        }
    }
    out
}

/// Wide-residual write in place:
/// `X_s <- (1 - max_forget * sigmoid(-retention_logit[s])) * X_s + 2 * sigmoid(write_logit[s]) * update`.
pub fn wide_write_in_place(
    streams: &mut [f32],
    update: &[f32],
    conn: &RefWideConn,
    max_forget: f32,
    dim: usize,
) {
    for s in 0..conn.write_logit.len() {
        let write = 2.0_f32 * sigmoid_f32(conn.write_logit[s]);
        let ret = 1.0_f32 - max_forget * sigmoid_f32(-conn.retention_logit[s]);
        let dst = &mut streams[s * dim..(s + 1) * dim];
        for i in 0..dim {
            dst[i] = write.mul_add(update[i], ret * dst[i]);
        }
    }
}

/// Route one token across `num_experts` using ML5's sigmoid + bias top-K rule.
///
/// Returns `(topk_ids, topk_weights)` of length `top_k`.
#[must_use]
pub fn route_sigmoid_bias_topk(
    logits: &[f32],
    biases: Option<&[f32]>,
    top_k: usize,
    routed_scale: f32,
    bias_space: RouterBiasSpace,
) -> (Vec<usize>, Vec<f32>) {
    let n = logits.len();
    let mut scored: Vec<(f32, usize)> = Vec::with_capacity(n);
    for i in 0..n {
        let l = logits[i];
        let b = biases.map_or(0.0_f32, |bs| bs[i]);
        let key = match bias_space {
            RouterBiasSpace::Logit => l + b,
            RouterBiasSpace::Score => sigmoid_f32(l) + b,
        };
        scored.push((key, i));
    }
    // Descending by key; deterministic tie-break on lower expert ID.
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut ids = Vec::with_capacity(top_k);
    let mut weights = Vec::with_capacity(top_k);
    let mut sum = 0.0_f32;
    for &(_, id) in scored.iter().take(top_k) {
        let w = sigmoid_f32(logits[id]);
        ids.push(id);
        weights.push(w);
        sum += w;
    }
    let norm = if sum > 0.0 { routed_scale / sum } else { 0.0 };
    for w in &mut weights {
        *w *= norm;
    }
    (ids, weights)
}

fn eval_dense_mlp(mlp: &RefDenseMlp, x: &[f32], clamp_scale: f32) -> Vec<f32> {
    let mut h = mlp.w1.matvec(x);
    for v in &mut h {
        *v = clamped_relu2(*v, clamp_scale);
    }
    mlp.w2.matvec(&h)
}

fn eval_gdp_step(
    cfg: &NemoChonkConfig,
    w: &RefGdpWeights,
    x: &[f32],
    state: &mut RefGdpState,
) -> Vec<f32> {
    let q_raw = w.wq.matvec(x);
    let k_raw = w.wk.matvec(x);
    let v_raw = w.wv.matvec(x);
    let gate = w.wo_gate.matvec(x);
    let decay_raw = w.w_decay.matvec(x);
    let beta_raw = w.w_beta.matvec(x);

    let q_dim = cfg.gdp_q_dim();
    let k_dim = cfg.gdp_k_dim();
    let v_dim = cfg.gdp_v_dim();
    let conv_dim = q_dim + k_dim + v_dim;
    let kernel = cfg.gdp_conv_kernel;
    let hist = kernel - 1;

    // Concatenate [q | k | v] for depthwise causal conv1d + SiLU.
    let mut qkv_in = Vec::with_capacity(conv_dim);
    qkv_in.extend_from_slice(&q_raw);
    qkv_in.extend_from_slice(&k_raw);
    qkv_in.extend_from_slice(&v_raw);

    let mut qkv_conv = vec![0.0_f32; conv_dim];
    for c in 0..conv_dim {
        let w_row = if c < q_dim {
            &w.q_conv1d[c * kernel..(c + 1) * kernel]
        } else if c < q_dim + k_dim {
            let kc = c - q_dim;
            &w.k_conv1d[kc * kernel..(kc + 1) * kernel]
        } else {
            let vc = c - q_dim - k_dim;
            &w.v_conv1d[vc * kernel..(vc + 1) * kernel]
        };
        let mut acc = 0.0_f32;
        for tap in 0..hist {
            acc = state.conv_buf[tap * conv_dim + c].mul_add(w_row[tap], acc);
        }
        acc = qkv_in[c].mul_add(w_row[hist], acc);
        qkv_conv[c] = silu_f32(acc);
    }
    // Shift conv_buf left by 1 step and write raw (pre-conv) qkv_in into last slot.
    for tap in 0..(hist - 1) {
        let src_start = (tap + 1) * conv_dim;
        let dst_start = tap * conv_dim;
        state
            .conv_buf
            .copy_within(src_start..src_start + conv_dim, dst_start);
    }
    state.conv_buf[(hist - 1) * conv_dim..hist * conv_dim].copy_from_slice(&qkv_in);

    let q_all = &qkv_conv[0..q_dim];
    let k_all = &qkv_conv[q_dim..q_dim + k_dim];
    let v_all = &qkv_conv[q_dim + k_dim..conv_dim];

    let hv = cfg.gdp_n_v_heads;
    let dk = cfg.gdp_qk_head_dim;
    let dv = cfg.gdp_v_head_dim;
    let nhh = cfg.gdp_num_householder;
    let scale = (dk as f32).powf(-0.5);

    let mut core_out = vec![0.0_f32; hv * dv];
    let mut kq = vec![0.0_f32; dk];
    let mut qn = vec![0.0_f32; dk];

    for h in 0..hv {
        let sp = softplus_f32(decay_raw[h] + w.dt_bias[h]);
        let mut log_decay = -w.a_log[h].exp() * sp;
        if let Some(lb) = cfg.gdp_decay_lower_bound {
            log_decay = log_decay.max(lb);
        }
        let alpha = log_decay.exp();
        let s_base = h * dv * dk;

        // 1) Decay state S <- alpha * S
        for idx in 0..(dv * dk) {
            state.ssm[s_base + idx] *= alpha;
        }

        // 2) Rank-NHH Householder updates (head-major: [h, j, d]!)
        for j in 0..nhh {
            let k_slice = &k_all[(h * nhh + j) * dk..(h * nhh + j + 1) * dk];
            let v_slice = &v_all[(h * nhh + j) * dv..(h * nhh + j + 1) * dv];
            let beta = sigmoid_f32(beta_raw[h * nhh + j]);

            let mut k_sq = 0.0_f32;
            for &kv in k_slice {
                k_sq = kv.mul_add(kv, k_sq);
            }
            let k_inv = 1.0_f32 / (k_sq + 1e-6_f32).sqrt();
            for c in 0..dk {
                kq[c] = k_slice[c] * k_inv;
            }
            for r in 0..dv {
                let row = &mut state.ssm[s_base + r * dk..s_base + (r + 1) * dk];
                let mut u = 0.0_f32;
                for c in 0..dk {
                    u = row[c].mul_add(kq[c], u);
                }
                let coeff = (v_slice[r] - u) * beta;
                for c in 0..dk {
                    row[c] = coeff.mul_add(kq[c], row[c]);
                }
            }
        }

        // 3) Read output: out_h = S_h @ (L2Norm(q_h) * scale)
        let q_slice = &q_all[h * dk..(h + 1) * dk];
        let mut q_sq = 0.0_f32;
        for &qv in q_slice {
            q_sq = qv.mul_add(qv, q_sq);
        }
        let q_inv = scale / (q_sq + 1e-6_f32).sqrt();
        for c in 0..dk {
            qn[c] = q_slice[c] * q_inv;
        }
        for r in 0..dv {
            let row = &state.ssm[s_base + r * dk..s_base + (r + 1) * dk];
            let mut o = 0.0_f32;
            for c in 0..dk {
                o = row[c].mul_add(qn[c], o);
            }
            core_out[h * dv + r] = o;
        }
    }

    // 4) o_norm: RMSNormGated with norm_before_gate = FALSE, group_size = dv!
    //    out = RMSNorm_per_head(core_out * silu(gate), eps = norm_eps) * o_norm.weight
    let mut gated = vec![0.0_f32; hv * dv];
    for h in 0..hv {
        let base = h * dv;
        let mut sum_sq = 0.0_f32;
        for r in 0..dv {
            let v = core_out[base + r] * silu_f32(gate[base + r]);
            gated[base + r] = v;
            sum_sq = v.mul_add(v, sum_sq);
        }
        let inv = 1.0_f32 / (sum_sq / (dv as f32) + cfg.norm_eps).sqrt();
        for r in 0..dv {
            gated[base + r] = gated[base + r] * inv * w.o_norm[base + r];
        }
    }

    w.wo.matvec(&gated)
}

fn eval_sparse_mqa_step(
    cfg: &NemoChonkConfig,
    w: &RefSparseMqaWeights,
    x: &[f32],
    cache: &mut RefMqaCache,
) -> Vec<f32> {
    let q = w.wq.matvec(x);
    let k = w.wk.matvec(x);
    let v = w.wv.matvec(x);
    cache.k.push(k);
    cache.v.push(v);
    let seq_len = cache.k.len();

    // Determine attended token positions (either all <= topk, or DSA indexer top-K).
    let selected: Vec<usize> = if let Some(idx_w) = &w.indexer {
        let q_in = layer_norm(
            x,
            &idx_w.q_input_norm_w,
            &idx_w.q_input_norm_b,
            cfg.dsa_norm_eps,
        );
        let idx_q = idx_w.wq_b.matvec(&q_in);
        let idx_k_raw = idx_w.wk.matvec(x);
        let idx_k = layer_norm(
            &idx_k_raw,
            &idx_w.k_norm_w,
            &idx_w.k_norm_b,
            cfg.dsa_norm_eps,
        );
        let idx_weights = idx_w.weights_proj.matvec(x);
        cache.idx_k.push(idx_k);

        if seq_len <= cfg.dsa_topk {
            (0..seq_len).collect()
        } else {
            let w_scale =
                (cfg.dsa_head_dim as f32).powf(-0.5) * (cfg.dsa_n_heads as f32).powf(-0.5);
            let mut scores: Vec<(f32, usize)> = Vec::with_capacity(seq_len);
            for pos in 0..seq_len {
                let kp = &cache.idx_k[pos];
                let mut total = 0.0_f32;
                for ih in 0..cfg.dsa_n_heads {
                    let qh = &idx_q[ih * cfg.dsa_head_dim..(ih + 1) * cfg.dsa_head_dim];
                    let mut dot = 0.0_f32;
                    for d in 0..cfg.dsa_head_dim {
                        dot = qh[d].mul_add(kp[d], dot);
                    }
                    if dot > 0.0 {
                        total = (idx_weights[ih] * w_scale).mul_add(dot, total);
                    }
                }
                scores.push((total, pos));
            }
            scores.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            scores
                .into_iter()
                .take(cfg.dsa_topk)
                .map(|(_, p)| p)
                .collect()
        }
    } else {
        (0..seq_len).collect()
    };

    // NoPE MQA-1: n_heads query heads sharing 1 KV head of dimension head_dim.
    let hd = cfg.head_dim;
    let scale = (hd as f32).powf(-0.5);
    let mut attn_out = vec![0.0_f32; cfg.n_heads * hd];
    let mut logits = vec![0.0_f32; selected.len()];

    for h in 0..cfg.n_heads {
        let qh = &q[h * hd..(h + 1) * hd];
        let mut max_l = f32::NEG_INFINITY;
        for (si, &pos) in selected.iter().enumerate() {
            let kp = &cache.k[pos];
            let mut dot = 0.0_f32;
            for d in 0..hd {
                dot = qh[d].mul_add(kp[d], dot);
            }
            let l = dot * scale;
            logits[si] = l;
            if l > max_l {
                max_l = l;
            }
        }
        let mut sum_exp = 0.0_f32;
        for l in &mut logits {
            let e = (*l - max_l).exp();
            *l = e;
            sum_exp += e;
        }
        let inv_sum = 1.0_f32 / sum_exp;
        let out_h = &mut attn_out[h * hd..(h + 1) * hd];
        for (si, &pos) in selected.iter().enumerate() {
            let p = logits[si] * inv_sum;
            let vp = &cache.v[pos];
            for d in 0..hd {
                out_h[d] = p.mul_add(vp[d], out_h[d]);
            }
        }
    }

    w.wo.matvec(&attn_out)
}

fn eval_shortcut_moe(
    cfg: &NemoChonkConfig,
    moe: &RefShortcutMoe,
    routed_input: &[f32],
    shared_input: &[f32],
) -> Vec<f32> {
    // 1) Router reads full hidden state `routed_input`.
    let router_logits = moe.gate.matvec(routed_input);
    let (topk_ids, topk_weights) = route_sigmoid_bias_topk(
        &router_logits,
        moe.router_biases.as_deref(),
        cfg.moe_top_k,
        cfg.moe_routed_scale,
        cfg.router_bias_space,
    );

    // 2) Down-project into latent space -> run top-K MXFP4 experts -> latent RMSNorm -> up-project.
    let latent_in = moe.down_proj.matvec(routed_input);
    let mut latent_acc = vec![0.0_f32; cfg.moe_latent_dim];
    for (&eid, &weight) in topk_ids.iter().zip(&topk_weights) {
        let exp = &moe.experts[eid];
        let mut h = exp.w1.matvec(&latent_in);
        for v in &mut h {
            *v = clamped_relu2(*v, cfg.clamp_scale);
        }
        let y = exp.w2.matvec(&h);
        for i in 0..cfg.moe_latent_dim {
            latent_acc[i] = weight.mul_add(y[i], latent_acc[i]);
        }
    }
    // ML5 rounds FP32 latent accumulation once before latent RMSNorm.
    for v in &mut latent_acc {
        *v = round_bf16(*v);
    }
    let latent_normed = rms_norm(&latent_acc, &moe.latent_norm, cfg.norm_eps);
    let routed_out = moe.up_proj.matvec(&latent_normed);

    // 3) Shared expert reads post-mixer `shared_input`.
    let shared_out = eval_dense_mlp(&moe.shared, shared_input, cfg.clamp_scale);

    let mut out = vec![0.0_f32; cfg.dim];
    for i in 0..cfg.dim {
        out[i] = routed_out[i] + shared_out[i];
    }
    out
}

impl RefModel {
    /// Strictly validate every weight vector length and matrix dimension in this
    /// [`RefModel`] against `self.cfg` before uploading to GPU memory.
    ///
    /// # Errors
    ///
    /// Returns a descriptive error if any weight shape, backing slice length, or
    /// block layout disagrees with `self.cfg`.
    pub fn validate(&self) -> Result<(), String> {
        let cfg = &self.cfg;
        cfg.validate()?;
        let check_vec = |name: &str, len: usize, want: usize| -> Result<(), String> {
            if len != want {
                return Err(format!("{name}: len {len} != expected {want}"));
            }
            Ok(())
        };
        let check_lin = |name: &str,
                         lin: &RefLinear,
                         want_r: usize,
                         want_c: usize|
         -> Result<(), String> {
            match lin {
                RefLinear::F32 { rows, cols, data } => {
                    if *rows != want_r || *cols != want_c {
                        return Err(format!(
                            "{name}: shape [{rows}, {cols}] != expected [{want_r}, {want_c}]"
                        ));
                    }
                    let want = want_r
                        .checked_mul(want_c)
                        .ok_or_else(|| format!("{name}: size overflow"))?;
                    check_vec(name, data.len(), want)
                }
                RefLinear::MxFp4 {
                    rows,
                    cols,
                    weight,
                    scale,
                } => {
                    if *rows != want_r || *cols != want_c || !want_c.is_multiple_of(32) {
                        return Err(format!(
                            "{name}: MXFP4 shape [{rows}, {cols}] != expected [{want_r}, {want_c}]"
                        ));
                    }
                    check_vec(name, weight.len(), want_r * (want_c / 2))?;
                    check_vec(name, scale.len(), want_r * (want_c / 32))
                }
            }
        };
        let check_conn = |name: &str, c: &RefWideConn| -> Result<(), String> {
            let ns = cfg.num_residual_streams;
            check_vec(name, c.read_logit.len(), ns)?;
            check_vec(name, c.write_logit.len(), ns)?;
            check_vec(name, c.retention_logit.len(), ns)
        };
        let check_mqa =
            |name: &str, m: &RefSparseMqaWeights, has_idx: bool| -> Result<(), String> {
                check_lin(
                    &format!("{name}.wq"),
                    &m.wq,
                    cfg.n_heads * cfg.head_dim,
                    cfg.dim,
                )?;
                check_lin(&format!("{name}.wk"), &m.wk, cfg.head_dim, cfg.dim)?;
                check_lin(&format!("{name}.wv"), &m.wv, cfg.head_dim, cfg.dim)?;
                check_lin(
                    &format!("{name}.wo"),
                    &m.wo,
                    cfg.dim,
                    cfg.n_heads * cfg.head_dim,
                )?;
                if m.indexer.is_some() != has_idx {
                    return Err(format!("{name}: indexer presence mismatch"));
                }
                if let Some(ix) = &m.indexer {
                    check_vec(&format!("{name}.q_in_w"), ix.q_input_norm_w.len(), cfg.dim)?;
                    check_vec(&format!("{name}.q_in_b"), ix.q_input_norm_b.len(), cfg.dim)?;
                    check_lin(
                        &format!("{name}.wq_b"),
                        &ix.wq_b,
                        cfg.dsa_n_heads * cfg.dsa_head_dim,
                        cfg.dim,
                    )?;
                    check_lin(&format!("{name}.idx_wk"), &ix.wk, cfg.dsa_head_dim, cfg.dim)?;
                    check_lin(
                        &format!("{name}.weights_proj"),
                        &ix.weights_proj,
                        cfg.dsa_n_heads,
                        cfg.dim,
                    )?;
                    check_vec(
                        &format!("{name}.k_norm_w"),
                        ix.k_norm_w.len(),
                        cfg.dsa_head_dim,
                    )?;
                    check_vec(
                        &format!("{name}.k_norm_b"),
                        ix.k_norm_b.len(),
                        cfg.dsa_head_dim,
                    )?;
                }
                Ok(())
            };
        let check_moe = |name: &str, m: &RefShortcutMoe, want_srl: bool| -> Result<(), String> {
            if m.shortcut_read_logit.is_some() != want_srl {
                return Err(format!("{name}: shortcut_read_logit presence mismatch"));
            }
            if let Some(srl) = &m.shortcut_read_logit {
                check_vec(&format!("{name}.srl"), srl.len(), cfg.num_residual_streams)?;
            }
            check_vec(
                &format!("{name}.shortcut_norm"),
                m.shortcut_norm.len(),
                cfg.dim,
            )?;
            check_lin(
                &format!("{name}.gate"),
                &m.gate,
                cfg.moe_num_experts,
                cfg.dim,
            )?;
            if let Some(b) = &m.router_biases {
                check_vec(
                    &format!("{name}.router_biases"),
                    b.len(),
                    cfg.moe_num_experts,
                )?;
            }
            check_lin(
                &format!("{name}.down"),
                &m.down_proj,
                cfg.moe_latent_dim,
                cfg.dim,
            )?;
            check_vec(
                &format!("{name}.latent_norm"),
                m.latent_norm.len(),
                cfg.moe_latent_dim,
            )?;
            check_lin(
                &format!("{name}.up"),
                &m.up_proj,
                cfg.dim,
                cfg.moe_latent_dim,
            )?;
            if m.experts.len() != cfg.moe_num_experts {
                return Err(format!(
                    "{name}: experts len {} != {}",
                    m.experts.len(),
                    cfg.moe_num_experts
                ));
            }
            for (ei, e) in m.experts.iter().enumerate() {
                check_lin(
                    &format!("{name}.e{ei}.w1"),
                    &e.w1,
                    cfg.moe_expert_hidden_dim,
                    cfg.moe_latent_dim,
                )?;
                check_lin(
                    &format!("{name}.e{ei}.w2"),
                    &e.w2,
                    cfg.moe_latent_dim,
                    cfg.moe_expert_hidden_dim,
                )?;
            }
            let sh_h = cfg.moe_expert_hidden_dim * cfg.moe_num_shared_experts;
            check_lin(&format!("{name}.sh_w1"), &m.shared.w1, sh_h, cfg.dim)?;
            check_lin(&format!("{name}.sh_w2"), &m.shared.w2, cfg.dim, sh_h)
        };

        check_vec(
            "tok_embeddings",
            self.tok_embeddings.len(),
            cfg.vocab_size
                .checked_mul(cfg.dim)
                .ok_or_else(|| "tok_embeddings overflow".to_owned())?,
        )?;
        check_vec(
            "readout_logit",
            self.readout_logit.len(),
            cfg.num_residual_streams,
        )?;
        check_vec("final_norm", self.final_norm.len(), cfg.dim)?;
        check_lin("lm_head", &self.lm_head, cfg.vocab_size, cfg.dim)?;
        if self.blocks.len() != cfg.blocks.len() {
            return Err(format!(
                "blocks len {} != cfg.blocks len {}",
                self.blocks.len(),
                cfg.blocks.len()
            ));
        }
        for (i, blk) in self.blocks.iter().enumerate() {
            if blk.spec != cfg.blocks[i] {
                return Err(format!("block[{i}] spec mismatch"));
            }
            check_vec(&format!("b{i}.attn_norm"), blk.attn_norm.len(), cfg.dim)?;
            check_conn(&format!("b{i}.attn_conn"), &blk.attn_conn)?;
            match (&blk.mixer, blk.spec.mixer) {
                (RefMixer::Gdp(g), MixerKind::Gdp) => {
                    check_lin(&format!("b{i}.wq"), &g.wq, cfg.gdp_q_dim(), cfg.dim)?;
                    check_lin(&format!("b{i}.wk"), &g.wk, cfg.gdp_k_dim(), cfg.dim)?;
                    check_lin(&format!("b{i}.wv"), &g.wv, cfg.gdp_v_dim(), cfg.dim)?;
                    check_lin(
                        &format!("b{i}.wo_gate"),
                        &g.wo_gate,
                        cfg.gdp_o_dim(),
                        cfg.dim,
                    )?;
                    check_lin(
                        &format!("b{i}.w_decay"),
                        &g.w_decay,
                        cfg.gdp_n_v_heads,
                        cfg.dim,
                    )?;
                    check_lin(
                        &format!("b{i}.w_beta"),
                        &g.w_beta,
                        cfg.gdp_n_v_heads * cfg.gdp_num_householder,
                        cfg.dim,
                    )?;
                    check_lin(&format!("b{i}.wo"), &g.wo, cfg.dim, cfg.gdp_o_dim())?;
                    check_vec(
                        &format!("b{i}.q_conv1d"),
                        g.q_conv1d.len(),
                        cfg.gdp_q_dim() * cfg.gdp_conv_kernel,
                    )?;
                    check_vec(
                        &format!("b{i}.k_conv1d"),
                        g.k_conv1d.len(),
                        cfg.gdp_k_dim() * cfg.gdp_conv_kernel,
                    )?;
                    check_vec(
                        &format!("b{i}.v_conv1d"),
                        g.v_conv1d.len(),
                        cfg.gdp_v_dim() * cfg.gdp_conv_kernel,
                    )?;
                    check_vec(&format!("b{i}.a_log"), g.a_log.len(), cfg.gdp_n_v_heads)?;
                    check_vec(&format!("b{i}.dt_bias"), g.dt_bias.len(), cfg.gdp_n_v_heads)?;
                    check_vec(&format!("b{i}.o_norm"), g.o_norm.len(), cfg.gdp_o_dim())?;
                }
                (RefMixer::SparseMqa(m), MixerKind::SparseMqa) => {
                    check_mqa(&format!("b{i}.mqa"), m, blk.spec.has_indexer)?;
                }
                _ => return Err(format!("block[{i}] mixer variant mismatch")),
            }
            match (&blk.ffn, blk.spec.ffn) {
                (RefFfn::None, FfnKind::None) => {}
                (RefFfn::Dense(d), FfnKind::Dense) => {
                    let fn_ = blk
                        .ffn_norm
                        .as_ref()
                        .ok_or_else(|| format!("b{i}: missing ffn_norm"))?;
                    let fc = blk
                        .ffn_conn
                        .as_ref()
                        .ok_or_else(|| format!("b{i}: missing ffn_conn"))?;
                    check_vec(&format!("b{i}.ffn_norm"), fn_.len(), cfg.dim)?;
                    check_conn(&format!("b{i}.ffn_conn"), fc)?;
                    check_lin(&format!("b{i}.w1"), &d.w1, cfg.hidden_dim, cfg.dim)?;
                    check_lin(&format!("b{i}.w2"), &d.w2, cfg.dim, cfg.hidden_dim)?;
                }
                (RefFfn::ShortcutMoE(m), FfnKind::ShortcutMoE) => {
                    let fn_ = blk
                        .ffn_norm
                        .as_ref()
                        .ok_or_else(|| format!("b{i}: missing ffn_norm"))?;
                    let fc = blk
                        .ffn_conn
                        .as_ref()
                        .ok_or_else(|| format!("b{i}: missing ffn_conn"))?;
                    check_vec(&format!("b{i}.ffn_norm"), fn_.len(), cfg.dim)?;
                    check_conn(&format!("b{i}.ffn_conn"), fc)?;
                    check_moe(&format!("b{i}.moe"), m, true)?;
                }
                _ => return Err(format!("block[{i}] ffn variant mismatch")),
            }
        }
        if let Some(mtp) = &self.mtp {
            check_vec("mtp.norm_e", mtp.norm_e.len(), cfg.dim)?;
            check_vec("mtp.norm_h", mtp.norm_h.len(), cfg.dim)?;
            check_lin("mtp.eh_proj", &mtp.eh_proj, cfg.dim, cfg.dim * 2)?;
            check_vec("mtp.attn_norm", mtp.attn_norm.len(), cfg.dim)?;
            check_mqa("mtp.attn", &mtp.attn, true)?;
            check_vec("mtp.ffn_norm", mtp.ffn_norm.len(), cfg.dim)?;
            check_moe("mtp.moe", &mtp.moe, false)?;
            check_vec("mtp.final_norm", mtp.final_norm.len(), cfg.dim)?;
        }
        Ok(())
    }

    /// Run one autoregressive trunk step for `tok_id`, advancing `state` and
    /// returning FP32 logits `[vocab_size]`.
    ///
    /// # Errors
    ///
    /// Returns an error if `tok_id >= vocab_size`.
    pub fn step(&self, tok_id: u32, state: &mut RefState) -> Result<Vec<f32>, String> {
        let tid = tok_id as usize;
        if tid >= self.cfg.vocab_size {
            return Err(format!(
                "tok_id {tok_id} >= vocab_size {}",
                self.cfg.vocab_size
            ));
        }
        let dim = self.cfg.dim;
        let emb = &self.tok_embeddings[tid * dim..(tid + 1) * dim];

        // Initialize 3 parallel FP32 wide residual streams by replicating tok_embeddings.
        let mut streams = vec![0.0_f32; self.cfg.num_residual_streams * dim];
        for s in 0..self.cfg.num_residual_streams {
            streams[s * dim..(s + 1) * dim].copy_from_slice(emb);
        }

        for blk in &self.blocks {
            // Shortcut MoE reads the wide residual streams BEFORE the mixer writes back!
            let routed_input = if let RefFfn::ShortcutMoE(moe) = &blk.ffn {
                let s_logits = moe
                    .shortcut_read_logit
                    .as_deref()
                    .ok_or_else(|| "trunk ShortcutMoE missing shortcut_read_logit".to_owned())?;
                let mixed = wide_read(&streams, s_logits, dim);
                Some(rms_norm(&mixed, &moe.shortcut_norm, self.cfg.norm_eps))
            } else {
                None
            };

            // Mixer read + norm + execute + wide write
            let mixer_in = rms_norm(
                &wide_read(&streams, &blk.attn_conn.read_logit, dim),
                &blk.attn_norm,
                self.cfg.norm_eps,
            );
            let mixer_out = match (&blk.mixer, blk.spec.mixer) {
                (RefMixer::Gdp(gdp_w), MixerKind::Gdp) => {
                    let g_idx = blk
                        .spec
                        .gdp_idx
                        .ok_or_else(|| "missing gdp_idx".to_owned())?;
                    eval_gdp_step(&self.cfg, gdp_w, &mixer_in, &mut state.gdp[g_idx])
                }
                (RefMixer::SparseMqa(mqa_w), MixerKind::SparseMqa) => {
                    let a_idx = blk
                        .spec
                        .attn_idx
                        .ok_or_else(|| "missing attn_idx".to_owned())?;
                    eval_sparse_mqa_step(&self.cfg, mqa_w, &mixer_in, &mut state.mqa[a_idx])
                }
                _ => return Err("mismatched mixer weights vs block spec".to_owned()),
            };
            wide_write_in_place(
                &mut streams,
                &mixer_out,
                &blk.attn_conn,
                self.cfg.wide_residual_max_forget,
                dim,
            );

            // FFN / Shortcut MoE read + execute + wide write
            match (&blk.ffn, blk.spec.ffn) {
                (RefFfn::None, FfnKind::None) => {}
                (RefFfn::Dense(mlp), FfnKind::Dense) => {
                    let ffn_norm = blk
                        .ffn_norm
                        .as_deref()
                        .ok_or_else(|| "missing ffn_norm".to_owned())?;
                    let ffn_conn = blk
                        .ffn_conn
                        .as_ref()
                        .ok_or_else(|| "missing ffn_conn".to_owned())?;
                    let ffn_in = rms_norm(
                        &wide_read(&streams, &ffn_conn.read_logit, dim),
                        ffn_norm,
                        self.cfg.norm_eps,
                    );
                    let ffn_out = eval_dense_mlp(mlp, &ffn_in, self.cfg.clamp_scale);
                    wide_write_in_place(
                        &mut streams,
                        &ffn_out,
                        ffn_conn,
                        self.cfg.wide_residual_max_forget,
                        dim,
                    );
                }
                (RefFfn::ShortcutMoE(moe), FfnKind::ShortcutMoE) => {
                    let ffn_norm = blk
                        .ffn_norm
                        .as_deref()
                        .ok_or_else(|| "missing ffn_norm".to_owned())?;
                    let ffn_conn = blk
                        .ffn_conn
                        .as_ref()
                        .ok_or_else(|| "missing ffn_conn".to_owned())?;
                    let shared_in = rms_norm(
                        &wide_read(&streams, &ffn_conn.read_logit, dim),
                        ffn_norm,
                        self.cfg.norm_eps,
                    );
                    let r_in = routed_input
                        .as_deref()
                        .ok_or_else(|| "missing shortcut routed_input".to_owned())?;
                    let moe_out = eval_shortcut_moe(&self.cfg, moe, r_in, &shared_in);
                    wide_write_in_place(
                        &mut streams,
                        &moe_out,
                        ffn_conn,
                        self.cfg.wide_residual_max_forget,
                        dim,
                    );
                }
                _ => return Err("mismatched ffn weights vs block spec".to_owned()),
            }
        }

        // Final wide-residual readout + RMSNorm -> hidden_states (also fed to MTP!)
        let readout = wide_read(&streams, &self.readout_logit, dim);
        let hidden = rms_norm(&readout, &self.final_norm, self.cfg.norm_eps);
        state.last_hidden.copy_from_slice(&hidden);
        state.pos += 1;

        Ok(self.lm_head.matvec(&hidden))
    }

    /// Run one Depth-3 MTP draft step given `(tok_id, hidden_states)` and return
    /// `(draft_logits, next_hidden_states)`.
    ///
    /// # Errors
    ///
    /// Returns an error if the model has no MTP head or `tok_id >= vocab_size`.
    pub fn mtp_step(
        &self,
        tok_id: u32,
        prev_hidden: &[f32],
        state: &mut RefState,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let Some(mtp) = &self.mtp else {
            return Err("model has no MTP head".to_owned());
        };
        let Some(mtp_cache) = state.mtp_mqa.as_mut() else {
            return Err("state missing mtp_mqa cache".to_owned());
        };
        let tid = tok_id as usize;
        if tid >= self.cfg.vocab_size {
            return Err(format!(
                "tok_id {tok_id} >= vocab_size {}",
                self.cfg.vocab_size
            ));
        }
        let dim = self.cfg.dim;
        let emb = &self.tok_embeddings[tid * dim..(tid + 1) * dim];

        // Megatron norm strategy: [norm_e(emb) | norm_h(prev_hidden)] -> eh_proj
        let ne = rms_norm(emb, &mtp.norm_e, self.cfg.norm_eps);
        let nh = rms_norm(prev_hidden, &mtp.norm_h, self.cfg.norm_eps);
        let mut concat = Vec::with_capacity(2 * dim);
        concat.extend_from_slice(&ne);
        concat.extend_from_slice(&nh);
        let mut residual = mtp.eh_proj.matvec(&concat);

        // Plain single-stream residual with Shortcut MoE reading pre-attention state!
        let routed_in = if self.cfg.mtp_shortcut_moe {
            rms_norm(&residual, &mtp.moe.shortcut_norm, self.cfg.norm_eps)
        } else {
            Vec::new()
        };
        let attn_in = rms_norm(&residual, &mtp.attn_norm, self.cfg.norm_eps);
        let attn_out = eval_sparse_mqa_step(&self.cfg, &mtp.attn, &attn_in, mtp_cache);
        for i in 0..dim {
            residual[i] += attn_out[i];
        }
        let shared_in = rms_norm(&residual, &mtp.ffn_norm, self.cfg.norm_eps);
        let r_in = if self.cfg.mtp_shortcut_moe {
            &routed_in
        } else {
            &shared_in
        };
        let moe_out = eval_shortcut_moe(&self.cfg, &mtp.moe, r_in, &shared_in);
        for i in 0..dim {
            residual[i] += moe_out[i];
        }
        let next_hidden = rms_norm(&residual, &mtp.final_norm, self.cfg.norm_eps);
        let logits = self.lm_head.matvec(&next_hidden);
        Ok((logits, next_hidden))
    }
}

/// Deterministic tiny synthetic NemoChonk builder (`M-*E` = 2 fused blocks:
/// GDP + Dense MLP, then Sparse MQA + Shortcut LatentMoE with MXFP4 experts +
/// MTP head) shared by CPU, CUDA, and Metal parity tests.
#[must_use]
pub fn build_tiny_synthetic_model() -> RefModel {
    use super::quant::quantize_f32_to_mxfp4;

    let dim = 64;
    let hidden_dim = 128;
    let latent_dim = 32;
    let exp_hidden = 64;
    let n_experts = 6;
    let top_k = 2;
    let vocab_size = 32;
    let n_heads = 2;
    let head_dim = 32;
    let gdp_heads = 2;
    let gdp_dk = 32;
    let gdp_dv = 16;
    let nhh = 3;
    let dsa_n_heads = 2;
    let dsa_head_dim = 32;

    let cfg = NemoChonkConfig {
        dim,
        n_sublayers: 4,
        n_heads,
        n_kv_heads: 1,
        head_dim,
        hidden_dim,
        norm_eps: 1e-5,
        vocab_size,
        tied_embeddings: false,
        max_position_embeddings: 256,
        clamp_scale: 16.0,
        num_residual_streams: 3,
        wide_residual_max_forget: 0.1,
        gdp_n_qk_heads: gdp_heads,
        gdp_n_v_heads: gdp_heads,
        gdp_qk_head_dim: gdp_dk,
        gdp_v_head_dim: gdp_dv,
        gdp_conv_kernel: 4,
        gdp_num_householder: nhh,
        gdp_decay_lower_bound: None,
        dsa_topk: 4,
        dsa_n_heads,
        dsa_head_dim,
        dsa_norm_eps: 1e-6,
        dsa_fp8_kv_cache: false,
        moe_num_experts: n_experts,
        moe_top_k: top_k,
        moe_routed_scale: 3.16,
        moe_latent_dim: latent_dim,
        moe_expert_hidden_dim: exp_hidden,
        moe_num_shared_experts: 1,
        moe_packed_mxfp4: true,
        moe_shortcut_pos1: true,
        router_bias_space: RouterBiasSpace::Score,
        use_load_balancing_bias: true,
        mtp_n_layers: 1,
        mtp_depth: 3,
        mtp_is_moe: true,
        mtp_shortcut_moe: true,
        blocks: vec![
            BlockSpec {
                block_idx: 0,
                mixer_sublayer: 0,
                ffn_sublayer: Some(1),
                mixer: MixerKind::Gdp,
                ffn: FfnKind::Dense,
                has_indexer: false,
                gdp_idx: Some(0),
                attn_idx: None,
                moe_idx: None,
            },
            BlockSpec {
                block_idx: 1,
                mixer_sublayer: 2,
                ffn_sublayer: Some(3),
                mixer: MixerKind::SparseMqa,
                ffn: FfnKind::ShortcutMoE,
                has_indexer: true,
                gdp_idx: None,
                attn_idx: Some(0),
                moe_idx: Some(0),
            },
        ],
        num_gdp_layers: 1,
        num_attn_layers: 1,
        num_moe_layers: 1,
    };

    struct SynthRng(u64);
    impl SynthRng {
        fn next_f32(&mut self, scale: f32) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let bits = ((self.0 >> 40) as f32) / 16_777_216.0_f32;
            round_bf16((bits * 2.0 - 1.0) * scale)
        }
        fn vec(&mut self, len: usize, scale: f32) -> Vec<f32> {
            (0..len).map(|_| self.next_f32(scale)).collect()
        }
        fn lin(&mut self, rows: usize, cols: usize, scale: f32) -> RefLinear {
            RefLinear::F32 {
                rows,
                cols,
                data: self.vec(rows * cols, scale),
            }
        }
        fn mxfp4(&mut self, rows: usize, cols: usize, scale: f32) -> RefLinear {
            let mut weight = Vec::with_capacity(rows * (cols / 2));
            let mut scales = Vec::with_capacity(rows * (cols / 32));
            for _ in 0..rows {
                let row = self.vec(cols, scale);
                let (pw, ps) = quantize_f32_to_mxfp4(&row);
                weight.extend_from_slice(&pw);
                scales.extend_from_slice(&ps);
            }
            RefLinear::MxFp4 {
                rows,
                cols,
                weight,
                scale: scales,
            }
        }
    }

    let mut rng = SynthRng(0x51a7_cafe_1234_5678_u64);
    let tok_embeddings = rng.vec(vocab_size * dim, 0.25);

    let blk0 = RefBlockWeights {
        spec: cfg.blocks[0],
        attn_norm: vec![1.0; dim],
        attn_conn: RefWideConn {
            read_logit: vec![0.1, -0.2, 0.3],
            write_logit: vec![-1.0, -0.5, 0.2],
            retention_logit: vec![2.0, 1.5, 3.0],
        },
        mixer: RefMixer::Gdp(RefGdpWeights {
            wq: rng.lin(cfg.gdp_q_dim(), dim, 0.15),
            wk: rng.lin(cfg.gdp_k_dim(), dim, 0.15),
            wv: rng.lin(cfg.gdp_v_dim(), dim, 0.15),
            wo_gate: rng.lin(cfg.gdp_o_dim(), dim, 0.15),
            w_decay: rng.lin(gdp_heads, dim, 0.15),
            w_beta: rng.lin(gdp_heads * nhh, dim, 0.15),
            wo: rng.lin(dim, cfg.gdp_o_dim(), 0.15),
            q_conv1d: rng.vec(cfg.gdp_q_dim() * 4, 0.2),
            k_conv1d: rng.vec(cfg.gdp_k_dim() * 4, 0.2),
            v_conv1d: rng.vec(cfg.gdp_v_dim() * 4, 0.2),
            a_log: vec![-0.5, -0.3],
            dt_bias: vec![0.1, -0.1],
            o_norm: vec![1.0; cfg.gdp_o_dim()],
        }),
        ffn_norm: Some(vec![1.0; dim]),
        ffn_conn: Some(RefWideConn {
            read_logit: vec![-0.1, 0.2, 0.0],
            write_logit: vec![-0.8, 0.1, -0.3],
            retention_logit: vec![2.5, 2.0, 1.8],
        }),
        ffn: RefFfn::Dense(RefDenseMlp {
            w1: rng.lin(hidden_dim, dim, 0.15),
            w2: rng.lin(dim, hidden_dim, 0.15),
        }),
    };

    let mk_mqa = |rng: &mut SynthRng| RefSparseMqaWeights {
        wq: rng.lin(n_heads * head_dim, dim, 0.15),
        wk: rng.lin(head_dim, dim, 0.15),
        wv: rng.lin(head_dim, dim, 0.15),
        wo: rng.lin(dim, n_heads * head_dim, 0.15),
        indexer: Some(RefIndexerWeights {
            q_input_norm_w: vec![1.0; dim],
            q_input_norm_b: vec![0.02; dim],
            wq_b: rng.lin(dsa_n_heads * dsa_head_dim, dim, 0.15),
            wk: rng.lin(dsa_head_dim, dim, 0.15),
            weights_proj: rng.lin(dsa_n_heads, dim, 0.2),
            k_norm_w: vec![1.0; dsa_head_dim],
            k_norm_b: vec![-0.01; dsa_head_dim],
        }),
    };
    let mk_moe = |rng: &mut SynthRng, has_wide: bool| RefShortcutMoe {
        shortcut_read_logit: has_wide.then(|| vec![0.2, 0.0, -0.1]),
        shortcut_norm: vec![1.0; dim],
        gate: rng.lin(n_experts, dim, 0.2),
        router_biases: Some(rng.vec(n_experts, 0.05)),
        down_proj: rng.lin(latent_dim, dim, 0.15),
        latent_norm: vec![1.0; latent_dim],
        up_proj: rng.lin(dim, latent_dim, 0.15),
        experts: (0..n_experts)
            .map(|_| RefExpert {
                w1: rng.mxfp4(exp_hidden, latent_dim, 0.2),
                w2: rng.mxfp4(latent_dim, exp_hidden, 0.2),
            })
            .collect(),
        shared: RefDenseMlp {
            w1: rng.lin(exp_hidden, dim, 0.15),
            w2: rng.lin(dim, exp_hidden, 0.15),
        },
    };

    let blk1 = RefBlockWeights {
        spec: cfg.blocks[1],
        attn_norm: vec![1.0; dim],
        attn_conn: RefWideConn {
            read_logit: vec![0.3, -0.1, 0.05],
            write_logit: vec![-0.6, 0.2, -0.4],
            retention_logit: vec![2.2, 2.5, 1.9],
        },
        mixer: RefMixer::SparseMqa(mk_mqa(&mut rng)),
        ffn_norm: Some(vec![1.0; dim]),
        ffn_conn: Some(RefWideConn {
            read_logit: vec![0.0, 0.15, -0.2],
            write_logit: vec![-0.4, -0.2, 0.1],
            retention_logit: vec![2.0, 2.0, 2.0],
        }),
        ffn: RefFfn::ShortcutMoE(mk_moe(&mut rng, true)),
    };

    let mtp = RefMtpWeights {
        norm_e: vec![1.0; dim],
        norm_h: vec![1.0; dim],
        eh_proj: rng.lin(dim, 2 * dim, 0.12),
        attn_norm: vec![1.0; dim],
        attn: mk_mqa(&mut rng),
        ffn_norm: vec![1.0; dim],
        moe: mk_moe(&mut rng, false),
        final_norm: vec![1.0; dim],
    };

    RefModel {
        cfg,
        tok_embeddings,
        blocks: vec![blk0, blk1],
        readout_logit: vec![0.1, 0.2, -0.1],
        final_norm: vec![1.0; dim],
        lm_head: rng.lin(vocab_size, dim, 0.15),
        mtp: Some(mtp),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "unit test assertions")]
mod tests {
    use super::*;

    #[test]
    fn synthetic_nemochonk_step_snapshot_and_mtp_are_finite_and_deterministic() {
        let model = build_tiny_synthetic_model();
        let mut st1 = RefState::new(&model.cfg);
        let prompt = [1_u32, 7, 13, 21, 5, 19]; // > dsa_topk=4 so sparse indexer top-K activates!
        let mut last_logits = Vec::new();
        let mut snap = None;
        for (i, &t) in prompt.iter().enumerate() {
            last_logits = model.step(t, &mut st1).unwrap();
            assert_eq!(last_logits.len(), model.cfg.vocab_size);
            assert!(last_logits.iter().all(|v| v.is_finite()));
            if i == 2 {
                snap = Some(st1.clone());
            }
        }
        // Snapshot rewind produces bit-identical logits for the suffix.
        let mut st2 = snap.unwrap();
        let mut last2 = Vec::new();
        for &t in &prompt[3..] {
            last2 = model.step(t, &mut st2).unwrap();
        }
        assert_eq!(
            last_logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            last2.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "snapshot replay must match bit-for-bit"
        );

        // Depth-3 MTP chain produces finite logits and hidden states.
        let mut h = st1.last_hidden.clone();
        let mut tok = 4_u32;
        for _ in 0..3 {
            let (dl, nh) = model.mtp_step(tok, &h, &mut st1).unwrap();
            assert_eq!(dl.len(), model.cfg.vocab_size);
            assert!(dl.iter().all(|v| v.is_finite()));
            tok = dl
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map_or(0, |(i, _)| i as u32);
            h = nh;
        }
    }

    #[test]
    fn ref_model_validate_rejects_invalid_cfg_geometry_and_ordinals() {
        let valid = build_tiny_synthetic_model();
        assert!(valid.validate().is_ok());

        // Residual streams > 8 (GPU kernels have fixed 8-element scratch arrays).
        let mut bad_streams = valid.clone();
        bad_streams.cfg.num_residual_streams = 9;
        assert!(bad_streams.validate().is_err());

        // Mismatched GDP QK vs V head counts.
        let mut bad_gdp_heads = valid.clone();
        bad_gdp_heads.cfg.gdp_n_qk_heads += 1;
        assert!(bad_gdp_heads.validate().is_err());

        // Out-of-bounds head_dim > 256.
        let mut bad_hd = valid.clone();
        bad_hd.cfg.head_dim = 512;
        assert!(bad_hd.validate().is_err());

        // Mismatched layer count / dense ordinal.
        let mut bad_ord = valid.clone();
        bad_ord.cfg.num_gdp_layers += 1;
        assert!(bad_ord.validate().is_err());

        // Overflowing DSA topk and oversized projection / expert counts.
        let mut bad_topk = valid.clone();
        bad_topk.cfg.dsa_topk = 1_usize << 62;
        assert!(bad_topk.validate().is_err());

        let mut bad_hidden = valid.clone();
        bad_hidden.cfg.hidden_dim = 1_usize << 62;
        assert!(bad_hidden.validate().is_err());

        let mut bad_latent = valid.clone();
        bad_latent.cfg.moe_latent_dim = 1_usize << 62;
        assert!(bad_latent.validate().is_err());

        let mut bad_experts = valid.clone();
        bad_experts.cfg.moe_num_experts = 1_usize << 62;
        assert!(bad_experts.validate().is_err());

        let mut bad_blk_ord = valid;
        bad_blk_ord.cfg.blocks[0].gdp_idx = Some(5);
        bad_blk_ord.blocks[0].spec.gdp_idx = Some(5);
        assert!(bad_blk_ord.validate().is_err());
    }
}
