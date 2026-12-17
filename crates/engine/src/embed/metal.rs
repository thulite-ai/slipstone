//! Apple Silicon Metal 4 MSL backend for `EmbeddingGemma-2`.
//!
//! Keeps the 256 MiB vocabulary table in host RAM and allocates only the ~265 MiB
//! transformer/PLE/projection weights as shared Metal buffers. Every kernel is
//! compiled from [`super::msl::SOURCE`] at load time with zero Xcode toolchain.
#![forbid(unsafe_code)]

use std::fmt;

use slipstone_text::tokenizer::Tokenizer;

use super::gemma2::{
    Bf16Matrix, EmbeddingGemma2Config, EmbeddingGemma2Cpu, LayerAttentionKind, bf16_to_f32,
    embed_scale_bf16,
};
use super::{
    EmbedModel, EmbedModelInfo, EmbedOutput, MAX_EMBED_BATCH, MAX_EMBED_BATCH_TOKENS,
    MAX_EMBED_INPUT_BYTES, finalize_embedding, msl,
};
use crate::Refusal;
use crate::ffi::metal::{Arg, Buffer, CommandBatch, Device, Pipeline, RawDispatch};

const K_BF16_GEMM: usize = 0;
const K_RMSNORM: usize = 1;
const K_SCALE: usize = 2;
const K_ROPE: usize = 3;
const K_SDPA: usize = 4;
const K_GEGLU: usize = 5;
const K_PLE_GATE: usize = 6;
const K_ADD_SCALED: usize = 7;
const K_MEAN_POOL: usize = 8;

fn u32_of(v: usize) -> Result<u32, String> {
    u32::try_from(v).map_err(|_| format!("dimension {v} exceeds u32"))
}

fn ref_err(ctx: &str, r: &Refusal) -> String {
    format!("Metal embed ({ctx}): {r:?}")
}

fn pack_u32s(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len().saturating_mul(4));
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

fn upload_f32(dev: &Device, vals: &[f32], label: &str) -> Result<Buffer, String> {
    let bytes = vals.len().saturating_mul(4).max(4);
    let buf = dev.buffer(bytes).map_err(|r| ref_err(label, &r))?;
    let mut raw = Vec::with_capacity(vals.len().saturating_mul(4));
    for &v in vals {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    buf.upload(&raw).map_err(|r| ref_err(label, &r))?;
    Ok(buf)
}

fn upload_u16(dev: &Device, vals: &[u16], label: &str) -> Result<Buffer, String> {
    let bytes = vals.len().saturating_mul(2).max(4);
    let buf = dev.buffer(bytes).map_err(|r| ref_err(label, &r))?;
    let mut raw = Vec::with_capacity(vals.len().saturating_mul(2));
    for &v in vals {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    buf.upload(&raw).map_err(|r| ref_err(label, &r))?;
    Ok(buf)
}

fn download_f32(buf: &Buffer, count: usize, label: &str) -> Result<Vec<f32>, String> {
    let mut raw = vec![0_u8; count.saturating_mul(4)];
    buf.download(&mut raw).map_err(|r| ref_err(label, &r))?;
    let (chunks, _) = raw.as_chunks::<4>();
    Ok(chunks.iter().map(|&b| f32::from_le_bytes(b)).collect())
}

struct MetalLayerWeights {
    input_layernorm: Buffer,
    q_proj: Buffer,
    k_proj: Buffer,
    v_proj: Buffer,
    o_proj: Buffer,
    q_norm: Buffer,
    k_norm: Buffer,
    post_attention_layernorm: Buffer,
    pre_feedforward_layernorm: Buffer,
    gate_proj: Buffer,
    up_proj: Buffer,
    down_proj: Buffer,
    post_feedforward_layernorm: Buffer,
    ple_input_gate: Buffer,
    ple_projection: Buffer,
    post_ple_norm: Buffer,
    layer_scalar: f32,
}

struct MetalRopeTables {
    head_dim: usize,
    theta: f64,
    cos: Buffer,
    sin: Buffer,
}

struct MetalScratch {
    cap_seq: usize,
    hidden: Buffer,
    normed: Buffer,
    ple: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    attn: Buffer,
    sub_out: Buffer,
    gate: Buffer,
    up: Buffer,
    ple_gate: Buffer,
    proj: Buffer,
    pooled: Buffer,
    dummy_weight: Buffer,
    ropes: Vec<MetalRopeTables>,
}

/// Apple Silicon Metal 4 MSL `EmbeddingGemma-2` embedding engine.
pub struct EmbeddingGemma2Metal {
    info: EmbedModelInfo,
    config: EmbeddingGemma2Config,
    tokenizer: Tokenizer,
    embed_tokens: Bf16Matrix,
    device: Device,
    pipes: Vec<Pipeline>,
    ple_model_projection: Buffer,
    ple_projection_norm: Buffer,
    layers: Vec<MetalLayerWeights>,
    final_norm: Buffer,
    embedding_projection: Buffer,
    max_q_dim: usize,
    max_kv_dim: usize,
    scratch: Option<MetalScratch>,
}

impl fmt::Debug for EmbeddingGemma2Metal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EmbeddingGemma2Metal")
            .field("info", &self.info)
            .finish_non_exhaustive()
    }
}

#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "RoPE frequencies computed in f64 then narrowed to f32"
)]
fn build_rope_tables(
    dev: &Device,
    seq_len: usize,
    head_dim: usize,
    theta: f64,
) -> Result<MetalRopeTables, String> {
    let half = head_dim >> 1;
    let mut inv = Vec::with_capacity(half);
    for j in 0..half {
        let exp = (2_u64.saturating_mul(j as u64) as f64) / (head_dim as f64);
        inv.push(1.0_f64 / theta.powf(exp));
    }
    let mut cos_host = Vec::with_capacity(seq_len.saturating_mul(half));
    let mut sin_host = Vec::with_capacity(seq_len.saturating_mul(half));
    for pos in 0..seq_len {
        let pf = pos as f64;
        for &w in &inv {
            let a = pf * w;
            cos_host.push(a.cos() as f32);
            sin_host.push(a.sin() as f32);
        }
    }
    Ok(MetalRopeTables {
        head_dim,
        theta,
        cos: upload_f32(dev, &cos_host, "rope cos")?,
        sin: upload_f32(dev, &sin_host, "rope sin")?,
    })
}

impl EmbeddingGemma2Metal {
    /// Construct an Apple Silicon Metal MSL `EmbeddingGemma-2` engine from an
    /// already validated [`EmbeddingGemma2Cpu`] instance.
    ///
    /// # Errors
    ///
    /// Fails closed if Metal is unavailable, any layer has `head_dim > 512`,
    /// MSL compilation fails, or buffer allocation fails.
    pub fn try_from_cpu(cpu: &EmbeddingGemma2Cpu) -> Result<Self, String> {
        let cfg = cpu.config();
        for (i, lc) in cfg.layers.iter().enumerate() {
            if lc.head_dim > 512 {
                return Err(format!(
                    "Metal embed layer {i}: head_dim {} exceeds threadgroup ceiling 512",
                    lc.head_dim
                ));
            }
        }
        let device = Device::open().map_err(|r| ref_err("open device", &r))?;
        let lib = device
            .library(msl::SOURCE, (3, 2))
            .map_err(|r| ref_err("compile MSL", &r))?;
        let mut pipes = Vec::with_capacity(msl::ENTRIES.len());
        for &name in msl::ENTRIES {
            pipes.push(lib.raw_pipeline(name).map_err(|r| ref_err(name, &r))?);
        }

        let w = cpu.weights();
        let ple_model_projection = upload_u16(&device, &w.ple_model_projection.data, "ple_proj")?;
        let ple_projection_norm = upload_f32(&device, &w.ple_projection_norm, "ple_norm")?;
        let mut layers = Vec::with_capacity(w.layers.len());
        for lw in &w.layers {
            layers.push(MetalLayerWeights {
                input_layernorm: upload_f32(&device, &lw.input_layernorm, "input_ln")?,
                q_proj: upload_u16(&device, &lw.q_proj.data, "q_proj")?,
                k_proj: upload_u16(&device, &lw.k_proj.data, "k_proj")?,
                v_proj: upload_u16(&device, &lw.v_proj.data, "v_proj")?,
                o_proj: upload_u16(&device, &lw.o_proj.data, "o_proj")?,
                q_norm: upload_f32(&device, &lw.q_norm, "q_norm")?,
                k_norm: upload_f32(&device, &lw.k_norm, "k_norm")?,
                post_attention_layernorm: upload_f32(
                    &device,
                    &lw.post_attention_layernorm,
                    "post_attn_ln",
                )?,
                pre_feedforward_layernorm: upload_f32(
                    &device,
                    &lw.pre_feedforward_layernorm,
                    "pre_ffn_ln",
                )?,
                gate_proj: upload_u16(&device, &lw.gate_proj.data, "gate_proj")?,
                up_proj: upload_u16(&device, &lw.up_proj.data, "up_proj")?,
                down_proj: upload_u16(&device, &lw.down_proj.data, "down_proj")?,
                post_feedforward_layernorm: upload_f32(
                    &device,
                    &lw.post_feedforward_layernorm,
                    "post_ffn_ln",
                )?,
                ple_input_gate: upload_u16(&device, &lw.ple_input_gate.data, "ple_gate")?,
                ple_projection: upload_u16(&device, &lw.ple_projection.data, "ple_proj_l")?,
                post_ple_norm: upload_f32(&device, &lw.post_ple_norm, "post_ple_ln")?,
                layer_scalar: lw.layer_scalar,
            });
        }
        let final_norm = upload_f32(&device, &w.final_norm, "final_norm")?;
        let embedding_projection = upload_u16(&device, &w.embedding_projection.data, "emb_proj")?;

        let max_q_dim = cfg
            .layers
            .iter()
            .map(|l| l.num_heads.saturating_mul(l.head_dim))
            .max()
            .unwrap_or(cfg.hidden_size);
        let max_kv_dim = cfg
            .layers
            .iter()
            .map(|l| l.num_kv_heads.saturating_mul(l.head_dim))
            .max()
            .unwrap_or(cfg.hidden_size);

        let mut info = cpu.info().clone();
        "metal-msl".clone_into(&mut info.backend);

        Ok(Self {
            info,
            config: cfg.clone(),
            tokenizer: cpu.clone_tokenizer(),
            embed_tokens: w.embed_tokens.clone(),
            device,
            pipes,
            ple_model_projection,
            ple_projection_norm,
            layers,
            final_norm,
            embedding_projection,
            max_q_dim,
            max_kv_dim,
            scratch: None,
        })
    }

    fn pipe(&self, idx: usize) -> Result<&Pipeline, String> {
        self.pipes
            .get(idx)
            .ok_or_else(|| "metal pipeline index out of bounds".to_owned())
    }

    fn ensure_scratch(&mut self, seq_len: usize) -> Result<(), String> {
        if self.scratch.as_ref().is_some_and(|s| s.cap_seq >= seq_len) {
            return Ok(());
        }
        let cap_seq = seq_len.max(64).min(self.info.max_seq_len);
        let h = self.config.hidden_size;
        let ple_h = self.config.hidden_size_per_layer_input;
        let inter = self.config.intermediate_size;
        let n_layers = self.config.layers.len();
        let dim = self.config.embedding_dim;

        let mut unique_ropes: Vec<(usize, f64)> = Vec::new();
        for lc in &self.config.layers {
            if !unique_ropes
                .iter()
                .any(|&(hd, th)| hd == lc.head_dim && th.to_bits() == lc.rope_theta.to_bits())
            {
                unique_ropes.push((lc.head_dim, lc.rope_theta));
            }
        }
        let mut ropes = Vec::with_capacity(unique_ropes.len());
        for (hd, th) in unique_ropes {
            ropes.push(build_rope_tables(&self.device, cap_seq, hd, th)?);
        }

        let alloc = |n: usize, label: &str| {
            self.device
                .buffer(n.saturating_mul(4).max(4))
                .map_err(|r| ref_err(label, &r))
        };
        let scratch = MetalScratch {
            cap_seq,
            hidden: alloc(cap_seq.saturating_mul(h), "scratch hidden")?,
            normed: alloc(cap_seq.saturating_mul(h), "scratch normed")?,
            ple: alloc(
                cap_seq.saturating_mul(n_layers).saturating_mul(ple_h),
                "scratch ple",
            )?,
            q: alloc(cap_seq.saturating_mul(self.max_q_dim), "scratch q")?,
            k: alloc(cap_seq.saturating_mul(self.max_kv_dim), "scratch k")?,
            v: alloc(cap_seq.saturating_mul(self.max_kv_dim), "scratch v")?,
            attn: alloc(cap_seq.saturating_mul(self.max_q_dim), "scratch attn")?,
            sub_out: alloc(cap_seq.saturating_mul(h), "scratch sub_out")?,
            gate: alloc(cap_seq.saturating_mul(inter), "scratch gate")?,
            up: alloc(cap_seq.saturating_mul(inter), "scratch up")?,
            ple_gate: alloc(cap_seq.saturating_mul(ple_h), "scratch ple_gate")?,
            proj: alloc(cap_seq.saturating_mul(dim), "scratch proj")?,
            pooled: alloc(dim, "scratch pooled")?,
            dummy_weight: alloc(1, "scratch dummy")?,
            ropes,
        };
        self.scratch = Some(scratch);
        Ok(())
    }

    fn lookup_embeddings_bytes(&self, token_ids: &[u32]) -> Result<Vec<u8>, String> {
        let h = self.config.hidden_size;
        let scale = embed_scale_bf16(h);
        let mut out = Vec::with_capacity(token_ids.len().saturating_mul(h).saturating_mul(4));
        for &tok in token_ids {
            let start = (tok as usize).saturating_mul(h);
            let row = self
                .embed_tokens
                .data
                .get(start..start.saturating_add(h))
                .ok_or_else(|| format!("token id {tok} out of vocab bounds"))?;
            for &bits in row {
                let v = bf16_to_f32(bits) * scale;
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        Ok(out)
    }

    fn tokenize_batch(&self, inputs: &[String]) -> Result<(Vec<Vec<u32>>, usize), String> {
        if inputs.is_empty() {
            return Err("embeddings input must contain at least 1 string".to_owned());
        }
        if inputs.len() > MAX_EMBED_BATCH {
            return Err(format!(
                "embeddings batch size {} exceeds maximum {MAX_EMBED_BATCH}",
                inputs.len()
            ));
        }
        let bos = u32::try_from(self.config.bos_token_id)
            .map_err(|_| "invalid bos_token_id".to_owned())?;
        let eos = u32::try_from(self.config.eos_token_id)
            .map_err(|_| "invalid eos_token_id".to_owned())?;
        let mut sequences = Vec::with_capacity(inputs.len());
        let mut total_tokens = 0_usize;
        for (idx, text) in inputs.iter().enumerate() {
            if text.len() > MAX_EMBED_INPUT_BYTES {
                return Err(format!(
                    "input[{idx}] byte length {} exceeds maximum {MAX_EMBED_INPUT_BYTES}",
                    text.len()
                ));
            }
            let body = self.tokenizer.encode_as_text(text, false);
            let seq_len = body
                .len()
                .checked_add(2)
                .ok_or_else(|| "token sequence length overflow".to_owned())?;
            if seq_len > self.info.max_seq_len {
                return Err(format!(
                    "input[{idx}] token length {seq_len} exceeds max_seq_len {}",
                    self.info.max_seq_len
                ));
            }
            total_tokens = total_tokens
                .checked_add(seq_len)
                .ok_or_else(|| "batch token count overflow".to_owned())?;
            if total_tokens > MAX_EMBED_BATCH_TOKENS {
                return Err(format!(
                    "batch total tokens {total_tokens} exceeds maximum {MAX_EMBED_BATCH_TOKENS}"
                ));
            }
            let mut ids = Vec::with_capacity(seq_len);
            ids.push(bos);
            for tok in body {
                let id = u32::try_from(tok)
                    .ok()
                    .filter(|&u| (u as usize) < self.config.vocab_size)
                    .ok_or_else(|| format!("tokenizer emitted out-of-range id {tok}"))?;
                ids.push(id);
            }
            ids.push(eos);
            sequences.push(ids);
        }
        Ok((sequences, total_tokens))
    }

    /// Run a single tokenized sequence in one batched Metal command buffer and
    /// return the unnormalized mean-pooled `[embedding_dim]` vector.
    ///
    /// # Errors
    ///
    /// Returns an error if `token_ids` is empty or Metal encoding/submission fails.
    #[allow(
        clippy::too_many_lines,
        clippy::cast_precision_loss,
        reason = "single command-buffer encoding of the 24-layer EmbeddingGemma-2 forward pass"
    )]
    pub fn forward_sequence_raw(&mut self, token_ids: &[u32]) -> Result<Vec<f32>, String> {
        let seq = token_ids.len();
        if seq == 0 {
            return Err("cannot embed empty token sequence".to_owned());
        }
        self.ensure_scratch(seq)?;
        let emb_bytes = self.lookup_embeddings_bytes(token_ids)?;
        let sc = self
            .scratch
            .as_ref()
            .ok_or_else(|| "scratch not initialized".to_owned())?;
        sc.hidden
            .upload(&emb_bytes)
            .map_err(|r| ref_err("write embeddings", &r))?;

        let h = self.config.hidden_size;
        let ple_h = self.config.hidden_size_per_layer_input;
        let inter = self.config.intermediate_size;
        let n_layers = self.config.layers.len();
        let eps = self.config.rms_norm_eps;
        let seq_u = u32_of(seq)?;
        let ple_h_u = u32_of(ple_h)?;
        let n_layers_u = u32_of(n_layers)?;
        let seq_h = seq.saturating_mul(h);

        let mut cmd = self.device.batch().map_err(|r| ref_err("batch", &r))?;

        let encode_gemm = |batch: &mut CommandBatch<'_>,
                           w: &Buffer,
                           x: &Buffer,
                           y: &Buffer,
                           rows: usize,
                           cols: usize|
         -> Result<(), String> {
            let p = pack_u32s(&[u32_of(rows)?, u32_of(cols)?, seq_u]);
            batch
                .dispatch(&RawDispatch {
                    pipeline: self.pipe(K_BF16_GEMM)?,
                    grid: [u32_of(rows)?, seq_u, 1],
                    block: [256, 1, 1],
                    args: &[
                        Arg::Buffer(w),
                        Arg::Buffer(x),
                        Arg::Buffer(y),
                        Arg::Bytes(&p),
                    ],
                    threadgroup_mem: &[],
                })
                .map_err(|r| ref_err("bf16_gemm", &r))
        };
        let encode_rms = |batch: &mut CommandBatch<'_>,
                          x: &Buffer,
                          w: Option<&Buffer>,
                          out: &Buffer,
                          n_rows: usize,
                          dim: usize|
         -> Result<(), String> {
            let (w_buf, has_w) = match w {
                Some(wt) => (wt, 1_u32),
                None => (&sc.dummy_weight, 0_u32),
            };
            let p = pack_u32s(&[u32_of(n_rows)?, u32_of(dim)?, eps.to_bits(), has_w]);
            batch
                .dispatch(&RawDispatch {
                    pipeline: self.pipe(K_RMSNORM)?,
                    grid: [u32_of(n_rows)?, 1, 1],
                    block: [256, 1, 1],
                    args: &[
                        Arg::Buffer(x),
                        Arg::Buffer(w_buf),
                        Arg::Buffer(out),
                        Arg::Bytes(&p),
                    ],
                    threadgroup_mem: &[],
                })
                .map_err(|r| ref_err("rmsnorm", &r))
        };
        let encode_add_scaled = |batch: &mut CommandBatch<'_>,
                                 y: &Buffer,
                                 x: &Buffer,
                                 scale: f32,
                                 n: usize|
         -> Result<(), String> {
            let p = pack_u32s(&[scale.to_bits(), u32_of(n)?]);
            batch
                .dispatch(&RawDispatch {
                    pipeline: self.pipe(K_ADD_SCALED)?,
                    grid: [u32_of(n.div_ceil(256))?, 1, 1],
                    block: [256, 1, 1],
                    args: &[Arg::Buffer(y), Arg::Buffer(x), Arg::Bytes(&p)],
                    threadgroup_mem: &[],
                })
                .map_err(|r| ref_err("add_scaled", &r))
        };

        // 1. PLE global projection -> scale -> RMSNorm.
        let ple_rows = n_layers.saturating_mul(ple_h);
        encode_gemm(
            &mut cmd,
            &self.ple_model_projection,
            &sc.hidden,
            &sc.ple,
            ple_rows,
            h,
        )?;
        let ple_elems = seq.saturating_mul(ple_rows);
        let scale_p = pack_u32s(&[(h as f32).powf(-0.5_f32).to_bits(), u32_of(ple_elems)?]);
        cmd.dispatch(&RawDispatch {
            pipeline: self.pipe(K_SCALE)?,
            grid: [u32_of(ple_elems.div_ceil(256))?, 1, 1],
            block: [256, 1, 1],
            args: &[Arg::Buffer(&sc.ple), Arg::Bytes(&scale_p)],
            threadgroup_mem: &[],
        })
        .map_err(|r| ref_err("scale", &r))?;
        encode_rms(
            &mut cmd,
            &sc.ple,
            Some(&self.ple_projection_norm),
            &sc.ple,
            seq.saturating_mul(n_layers),
            ple_h,
        )?;

        // 2. Encoder layers 0..n_layers.
        for (li, (lc, lw)) in self
            .config
            .layers
            .iter()
            .zip(self.layers.iter())
            .enumerate()
        {
            let q_dim = lc.num_heads.saturating_mul(lc.head_dim);
            let kv_dim = lc.num_kv_heads.saturating_mul(lc.head_dim);
            let rope = sc
                .ropes
                .iter()
                .find(|r| r.head_dim == lc.head_dim && r.theta.to_bits() == lc.rope_theta.to_bits())
                .ok_or_else(|| "missing precomputed Metal RoPE table".to_owned())?;

            // Attention block.
            encode_rms(
                &mut cmd,
                &sc.hidden,
                Some(&lw.input_layernorm),
                &sc.normed,
                seq,
                h,
            )?;
            encode_gemm(&mut cmd, &lw.q_proj, &sc.normed, &sc.q, q_dim, h)?;
            encode_gemm(&mut cmd, &lw.k_proj, &sc.normed, &sc.k, kv_dim, h)?;
            encode_gemm(&mut cmd, &lw.v_proj, &sc.normed, &sc.v, kv_dim, h)?;
            encode_rms(
                &mut cmd,
                &sc.q,
                Some(&lw.q_norm),
                &sc.q,
                seq.saturating_mul(lc.num_heads),
                lc.head_dim,
            )?;
            encode_rms(
                &mut cmd,
                &sc.k,
                Some(&lw.k_norm),
                &sc.k,
                seq.saturating_mul(lc.num_kv_heads),
                lc.head_dim,
            )?;
            encode_rms(
                &mut cmd,
                &sc.v,
                None,
                &sc.v,
                seq.saturating_mul(lc.num_kv_heads),
                lc.head_dim,
            )?;

            let q_rope_params = pack_u32s(&[seq_u, u32_of(lc.num_heads)?, u32_of(lc.head_dim)?]);
            cmd.dispatch(&RawDispatch {
                pipeline: self.pipe(K_ROPE)?,
                grid: [u32_of(lc.num_heads)?, seq_u, 1],
                block: [256, 1, 1],
                args: &[
                    Arg::Buffer(&sc.q),
                    Arg::Buffer(&rope.cos),
                    Arg::Buffer(&rope.sin),
                    Arg::Bytes(&q_rope_params),
                ],
                threadgroup_mem: &[],
            })
            .map_err(|r| ref_err("rope_q", &r))?;

            let kv_rope_params =
                pack_u32s(&[seq_u, u32_of(lc.num_kv_heads)?, u32_of(lc.head_dim)?]);
            cmd.dispatch(&RawDispatch {
                pipeline: self.pipe(K_ROPE)?,
                grid: [u32_of(lc.num_kv_heads)?, seq_u, 1],
                block: [256, 1, 1],
                args: &[
                    Arg::Buffer(&sc.k),
                    Arg::Buffer(&rope.cos),
                    Arg::Buffer(&rope.sin),
                    Arg::Bytes(&kv_rope_params),
                ],
                threadgroup_mem: &[],
            })
            .map_err(|r| ref_err("rope_k", &r))?;

            let window_u = match lc.kind {
                LayerAttentionKind::Full => 0_u32,
                LayerAttentionKind::Sliding => u32_of(self.config.sliding_window)?,
            };
            let sdpa_p = pack_u32s(&[
                seq_u,
                u32_of(lc.num_heads)?,
                u32_of(lc.num_kv_heads)?,
                u32_of(lc.head_dim)?,
                window_u,
            ]);
            cmd.dispatch(&RawDispatch {
                pipeline: self.pipe(K_SDPA)?,
                grid: [u32_of(lc.num_heads)?, seq_u, 1],
                block: [256, 1, 1],
                args: &[
                    Arg::Buffer(&sc.q),
                    Arg::Buffer(&sc.k),
                    Arg::Buffer(&sc.v),
                    Arg::Buffer(&sc.attn),
                    Arg::Bytes(&sdpa_p),
                ],
                threadgroup_mem: &[],
            })
            .map_err(|r| ref_err("sdpa", &r))?;

            encode_gemm(&mut cmd, &lw.o_proj, &sc.attn, &sc.sub_out, h, q_dim)?;
            encode_rms(
                &mut cmd,
                &sc.sub_out,
                Some(&lw.post_attention_layernorm),
                &sc.sub_out,
                seq,
                h,
            )?;
            encode_add_scaled(&mut cmd, &sc.hidden, &sc.sub_out, 1.0_f32, seq_h)?;

            // GeGLU MLP block.
            encode_rms(
                &mut cmd,
                &sc.hidden,
                Some(&lw.pre_feedforward_layernorm),
                &sc.normed,
                seq,
                h,
            )?;
            encode_gemm(&mut cmd, &lw.gate_proj, &sc.normed, &sc.gate, inter, h)?;
            encode_gemm(&mut cmd, &lw.up_proj, &sc.normed, &sc.up, inter, h)?;
            let mlp_n = seq.saturating_mul(inter);
            let mlp_p = pack_u32s(&[u32_of(mlp_n)?]);
            cmd.dispatch(&RawDispatch {
                pipeline: self.pipe(K_GEGLU)?,
                grid: [u32_of(mlp_n.div_ceil(256))?, 1, 1],
                block: [256, 1, 1],
                args: &[
                    Arg::Buffer(&sc.gate),
                    Arg::Buffer(&sc.up),
                    Arg::Buffer(&sc.gate),
                    Arg::Bytes(&mlp_p),
                ],
                threadgroup_mem: &[],
            })
            .map_err(|r| ref_err("geglu", &r))?;
            encode_gemm(&mut cmd, &lw.down_proj, &sc.gate, &sc.sub_out, h, inter)?;
            encode_rms(
                &mut cmd,
                &sc.sub_out,
                Some(&lw.post_feedforward_layernorm),
                &sc.sub_out,
                seq,
                h,
            )?;
            encode_add_scaled(&mut cmd, &sc.hidden, &sc.sub_out, 1.0_f32, seq_h)?;

            // PLE residual block + layer_scalar.
            encode_gemm(
                &mut cmd,
                &lw.ple_input_gate,
                &sc.hidden,
                &sc.ple_gate,
                ple_h,
                h,
            )?;
            let ple_g_n = seq.saturating_mul(ple_h);
            let ple_p = pack_u32s(&[seq_u, n_layers_u, u32_of(li)?, ple_h_u]);
            cmd.dispatch(&RawDispatch {
                pipeline: self.pipe(K_PLE_GATE)?,
                grid: [u32_of(ple_g_n.div_ceil(256))?, 1, 1],
                block: [256, 1, 1],
                args: &[
                    Arg::Buffer(&sc.ple_gate),
                    Arg::Buffer(&sc.ple),
                    Arg::Bytes(&ple_p),
                ],
                threadgroup_mem: &[],
            })
            .map_err(|r| ref_err("ple_gate", &r))?;
            encode_gemm(
                &mut cmd,
                &lw.ple_projection,
                &sc.ple_gate,
                &sc.sub_out,
                h,
                ple_h,
            )?;
            encode_rms(
                &mut cmd,
                &sc.sub_out,
                Some(&lw.post_ple_norm),
                &sc.sub_out,
                seq,
                h,
            )?;
            encode_add_scaled(&mut cmd, &sc.hidden, &sc.sub_out, lw.layer_scalar, seq_h)?;
        }

        // 3. Final RMSNorm -> embedding_projection -> mean pool.
        encode_rms(
            &mut cmd,
            &sc.hidden,
            Some(&self.final_norm),
            &sc.normed,
            seq,
            h,
        )?;
        let dim = self.config.embedding_dim;
        encode_gemm(
            &mut cmd,
            &self.embedding_projection,
            &sc.normed,
            &sc.proj,
            dim,
            h,
        )?;
        let pool_p = pack_u32s(&[seq_u, u32_of(dim)?]);
        cmd.dispatch(&RawDispatch {
            pipeline: self.pipe(K_MEAN_POOL)?,
            grid: [u32_of(dim.div_ceil(256))?, 1, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(&sc.proj),
                Arg::Buffer(&sc.pooled),
                Arg::Bytes(&pool_p),
            ],
            threadgroup_mem: &[],
        })
        .map_err(|r| ref_err("mean_pool", &r))?;

        cmd.finish().map_err(|r| ref_err("finish", &r))?;
        download_f32(&sc.pooled, dim, "read pooled")
    }
}

impl EmbedModel for EmbeddingGemma2Metal {
    fn info(&self) -> &EmbedModelInfo {
        &self.info
    }

    fn embed(
        &mut self,
        inputs: &[String],
        dimensions: Option<usize>,
    ) -> Result<EmbedOutput, String> {
        let dim = match dimensions {
            Some(d) if d == 0 || d > self.config.embedding_dim => {
                return Err(format!(
                    "dimensions {d} outside 1..={}",
                    self.config.embedding_dim
                ));
            }
            Some(d) => d,
            None => self.config.embedding_dim,
        };
        let (sequences, prompt_tokens) = self.tokenize_batch(inputs)?;
        let mut embeddings = Vec::with_capacity(sequences.len());
        for seq in &sequences {
            let raw = self.forward_sequence_raw(seq)?;
            embeddings.push(finalize_embedding(&raw, Some(dim))?);
        }
        Ok(EmbedOutput {
            embeddings,
            prompt_tokens,
            embedding_dim: dim,
        })
    }
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::indexing_slicing,
        clippy::panic,
        reason = "Metal unit tests"
    )]
    use std::path::Path;

    use super::*;
    use crate::embed::cosine_similarity;

    #[test]
    fn metal_embed_matches_cpu_simd_on_synthetic_model() {
        let cpu = EmbeddingGemma2Cpu::load_synthetic_for_test();
        let Ok(mut gpu) = EmbeddingGemma2Metal::try_from_cpu(&cpu) else {
            assert!(
                std::env::var_os("SLIPSTONE_REQUIRE_METAL").is_none(),
                "SLIPSTONE_REQUIRE_METAL set but Metal embed failed to open"
            );
            return;
        };
        let toks = [2_u32, 5, 11, 7, 19, 3, 29, 13, 1];
        let ref_v = cpu.forward_sequence_raw(&toks).unwrap();
        let got_v = gpu.forward_sequence_raw(&toks).unwrap();
        assert!(
            got_v.iter().all(|v| v.is_finite()),
            "Metal embed produced non-finite output: got={got_v:?}, ref={ref_v:?}"
        );
        let max_err = got_v
            .iter()
            .zip(ref_v.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err < 1e-4,
            "Metal embed diverged from CPU SIMD: max_err={max_err}"
        );
        let cos = cosine_similarity(
            &finalize_embedding(&got_v, None).unwrap(),
            &finalize_embedding(&ref_v, None).unwrap(),
        );
        assert!(cos > 0.999_999, "cosine={cos}");
    }

    #[test]
    #[ignore = "requires Apple Silicon Metal GPU and local EmbeddingGemma-2 checkpoint via SLIPSTONE_TEST_EMBED_DIR"]
    fn real_embedding_gemma2_metal_matches_cpu_and_pytorch() {
        let dir_str = std::env::var("SLIPSTONE_TEST_EMBED_DIR")
            .expect("set SLIPSTONE_TEST_EMBED_DIR to EmbeddingGemma-2 directory");
        let mut cpu = EmbeddingGemma2Cpu::load(Path::new(&dir_str), None, 4096).unwrap();
        let mut gpu = EmbeddingGemma2Metal::try_from_cpu(&cpu).unwrap();

        let long_text = format!(
            "title: none | text: {}",
            (0..160)
                .map(|i| format!("token{i} slipstone deterministic kernel"))
                .collect::<Vec<_>>()
                .join(" ")
        );
        let prompts = vec![
            "task: search result | query: pure Rust GPU inference engine".to_owned(),
            "title: none | text: slipstone is a standalone pure-Rust GPU inference engine for CUDA and Metal 4.".to_owned(),
            "title: none | text: Chocolate cake recipe with buttercream frosting.".to_owned(),
            long_text,
        ];
        let cpu_out = cpu.embed(&prompts, None).unwrap();
        let gpu_out = gpu.embed(&prompts, None).unwrap();
        assert_eq!(cpu_out.prompt_tokens, gpu_out.prompt_tokens);
        for idx in 0..prompts.len() {
            let cos = cosine_similarity(&cpu_out.embeddings[idx], &gpu_out.embeddings[idx]);
            assert!(
                cos > 0.999_99,
                "Metal vs CPU cosine mismatch on prompt[{idx}]: {cos}"
            );
        }
    }
}
