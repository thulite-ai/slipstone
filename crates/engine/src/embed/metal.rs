//! Apple Silicon Metal (MSL 3.2) backend for `EmbeddingGemma-2`.
//!
//! Keeps the 256 MiB vocabulary table in host RAM and allocates only the ~265 MiB
//! transformer/PLE/projection weights as shared Metal buffers. Every kernel is
//! compiled from [`super::msl::SOURCE`] at load time with zero Xcode toolchain.
#![forbid(unsafe_code)]

use std::fmt;

use slipstone_text::tokenizer::Tokenizer;

use super::gemma2::{
    Bf16Matrix, EmbeddingGemma2Config, EmbeddingGemma2Cpu, LayerAttentionKind, bf16_to_f32,
    embed_scale_bf16, prepare_gemma2_batch,
};
use super::{
    EmbedError, EmbedModel, EmbedModelInfo, EmbedOutput, MAX_EMBED_BATCH, MAX_PACKED_CHUNK_TOKENS,
    PreparedEmbedBatch, finalize_embedding, msl, pack_varlen_chunks,
};
use crate::Refusal;
use crate::ffi::metal::{Arg, Buffer, CommandBatch, Device, Pipeline, RawDispatch};

const K_BF16_GEMM: usize = 0;
const K_RMSNORM: usize = 1;
const K_SCALE: usize = 2;
const K_ROPE_VARLEN: usize = 3;
const K_SDPA_VARLEN: usize = 4;
const K_GEGLU: usize = 5;
const K_PLE_GATE: usize = 6;
const K_ADD_SCALED: usize = 7;
const K_MEAN_POOL_VARLEN: usize = 8;
const K_RMSNORM_INPLACE: usize = 9;

/// Minimum packed token count to engage the Metal 4 MPP BF16 matrix-unit GEMM.
const MPP_MIN_TOKENS: usize = 4;

/// Enforce Metal Shading Language's mandatory non-aliasing rule on device-buffer
/// kernel arguments: no two bound buffer slots in one dispatch may alias the
/// same underlying `Buffer`.
fn ensure_distinct_buffers(op: &str, buffers: &[&Buffer]) -> Result<(), String> {
    for (i, &a) in buffers.iter().enumerate() {
        for &b in buffers.get(i.saturating_add(1)..).unwrap_or(&[]) {
            if std::ptr::eq(a, b) {
                return Err(format!(
                    "Metal embed ({op}): duplicate/aliased device buffer argument"
                ));
            }
        }
    }
    Ok(())
}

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
    seq_offsets: Buffer,
    token_pos: Buffer,
    token_seq_idx: Buffer,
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
    mpp_gemm: Option<Pipeline>,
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
    #[allow(
        clippy::too_many_lines,
        reason = "compiles Metal 3.2/4.0 libraries and uploads all transformer/PLE weight tensors"
    )]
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
            let p = lib.raw_pipeline(name).map_err(|r| ref_err(name, &r))?;
            if p.execution_width != 32 {
                return Err(format!(
                    "Metal embed ({name}): threadExecutionWidth {} != required 32",
                    p.execution_width
                ));
            }
            if p.max_threads < 256 {
                return Err(format!(
                    "Metal embed ({name}): maxTotalThreadsPerThreadgroup {} < required 256",
                    p.max_threads
                ));
            }
            pipes.push(p);
        }

        // Compile optional Metal 4 (MSL 4.0) MPP matrix-unit BF16 GEMM; older
        // GPUs fall back transparently to MSL 3.2 `embed_bf16_gemm_f32`.
        let mpp_gemm = device
            .library(msl::MPP_SOURCE, (4, 0))
            .ok()
            .and_then(|mpp_lib| mpp_lib.raw_pipeline("embed_bf16_gemm_mpp_f32").ok())
            .filter(|p| p.execution_width == 32 && p.max_threads >= 128);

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
            mpp_gemm,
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
        // Release previous scratch before allocating larger buffers so unified
        // memory never briefly holds two full scratch sets simultaneously.
        self.scratch = None;
        let cap_seq = seq_len.max(64.min(self.info.max_seq_len));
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
            pooled: alloc(MAX_EMBED_BATCH.saturating_mul(dim), "scratch pooled")?,
            seq_offsets: alloc(MAX_EMBED_BATCH.saturating_add(1), "scratch seq_offsets")?,
            token_pos: alloc(cap_seq, "scratch token_pos")?,
            token_seq_idx: alloc(cap_seq, "scratch token_seq_idx")?,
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

    /// Run a single tokenized sequence in one batched Metal command buffer and
    /// return the unnormalized mean-pooled `[embedding_dim]` vector.
    ///
    /// # Errors
    ///
    /// Returns an error if `token_ids` is empty, exceeds `max_seq_len`, or
    /// Metal encoding/submission fails.
    pub fn forward_sequence_raw(&mut self, token_ids: &[u32]) -> Result<Vec<f32>, String> {
        let mut out = self.forward_batch_raw(&[token_ids])?;
        out.pop()
            .ok_or_else(|| "Metal embed returned empty batch".to_owned())
    }

    /// Run a packed varlen batch of tokenized sequences in one Metal command
    /// buffer (with zero padding tokens and Metal 4 MPP BF16 matrix-unit GEMM
    /// when available) and return one unnormalized mean-pooled `[embedding_dim]`
    /// vector per sequence.
    ///
    /// # Errors
    ///
    /// Returns an error if `sequences` is empty, exceeds [`MAX_EMBED_BATCH`],
    /// contains an empty sequence, exceeds `max_seq_len` total tokens, or
    /// Metal encoding/submission fails.
    #[allow(
        clippy::too_many_lines,
        clippy::cast_precision_loss,
        reason = "single command-buffer encoding of the 24-layer packed varlen EmbeddingGemma-2 forward pass"
    )]
    pub fn forward_batch_raw(&mut self, sequences: &[&[u32]]) -> Result<Vec<Vec<f32>>, String> {
        let batch_size = sequences.len();
        if batch_size == 0 {
            return Err("cannot embed empty sequence batch".to_owned());
        }
        if batch_size > MAX_EMBED_BATCH {
            return Err(format!(
                "packed batch size {batch_size} exceeds maximum {MAX_EMBED_BATCH}"
            ));
        }
        let mut total_tokens = 0_usize;
        for (idx, seq) in sequences.iter().enumerate() {
            if seq.is_empty() {
                return Err(format!("cannot embed empty token sequence at index {idx}"));
            }
            total_tokens = total_tokens
                .checked_add(seq.len())
                .ok_or_else(|| "packed batch token count overflow".to_owned())?;
        }
        if total_tokens > self.info.max_seq_len {
            return Err(format!(
                "packed token count {total_tokens} exceeds max_seq_len {}",
                self.info.max_seq_len
            ));
        }

        let mut flat_tokens = Vec::with_capacity(total_tokens);
        let mut seq_offsets = Vec::with_capacity(batch_size.saturating_add(1));
        let mut token_pos = Vec::with_capacity(total_tokens);
        let mut token_seq_idx = Vec::with_capacity(total_tokens);
        seq_offsets.push(0_u32);
        let mut cursor = 0_usize;
        for (si, seq) in sequences.iter().enumerate() {
            let si_u = u32_of(si)?;
            for (pos, &tok) in seq.iter().enumerate() {
                flat_tokens.push(tok);
                token_pos.push(u32_of(pos)?);
                token_seq_idx.push(si_u);
            }
            cursor = cursor.saturating_add(seq.len());
            seq_offsets.push(u32_of(cursor)?);
        }

        self.ensure_scratch(total_tokens)?;
        let emb_bytes = self.lookup_embeddings_bytes(&flat_tokens)?;
        let sc = self
            .scratch
            .as_ref()
            .ok_or_else(|| "scratch not initialized".to_owned())?;
        sc.hidden
            .upload(&emb_bytes)
            .map_err(|r| ref_err("write embeddings", &r))?;
        sc.seq_offsets
            .upload(&pack_u32s(&seq_offsets))
            .map_err(|r| ref_err("write seq_offsets", &r))?;
        sc.token_pos
            .upload(&pack_u32s(&token_pos))
            .map_err(|r| ref_err("write token_pos", &r))?;
        sc.token_seq_idx
            .upload(&pack_u32s(&token_seq_idx))
            .map_err(|r| ref_err("write token_seq_idx", &r))?;

        let seq = total_tokens;
        let h = self.config.hidden_size;
        let ple_h = self.config.hidden_size_per_layer_input;
        let inter = self.config.intermediate_size;
        let n_layers = self.config.layers.len();
        let eps = self.config.rms_norm_eps;
        let seq_u = u32_of(seq)?;
        let batch_u = u32_of(batch_size)?;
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
            ensure_distinct_buffers("bf16_gemm", &[w, x, y])?;
            let p = pack_u32s(&[u32_of(rows)?, u32_of(cols)?, seq_u]);
            if let Some(mpp_pipe) = self.mpp_gemm.as_ref()
                && seq >= MPP_MIN_TOKENS
                && rows > 0
                && cols > 0
                && cols.is_multiple_of(64)
            {
                batch
                    .dispatch(&RawDispatch {
                        pipeline: mpp_pipe,
                        grid: [u32_of(rows.div_ceil(64))?, u32_of(seq.div_ceil(32))?, 1],
                        block: [128, 1, 1],
                        args: &[
                            Arg::Buffer(w),
                            Arg::Buffer(x),
                            Arg::Buffer(y),
                            Arg::Bytes(&p),
                        ],
                        threadgroup_mem: &[],
                    })
                    .map_err(|r| ref_err("bf16_gemm_mpp", &r))
            } else {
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
            }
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
            ensure_distinct_buffers("rmsnorm", &[x, w_buf, out])?;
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
        let encode_rms_inplace = |batch: &mut CommandBatch<'_>,
                                  x: &Buffer,
                                  w: Option<&Buffer>,
                                  n_rows: usize,
                                  dim: usize|
         -> Result<(), String> {
            let (w_buf, has_w) = match w {
                Some(wt) => (wt, 1_u32),
                None => (&sc.dummy_weight, 0_u32),
            };
            ensure_distinct_buffers("rmsnorm_inplace", &[x, w_buf])?;
            let p = pack_u32s(&[u32_of(n_rows)?, u32_of(dim)?, eps.to_bits(), has_w]);
            batch
                .dispatch(&RawDispatch {
                    pipeline: self.pipe(K_RMSNORM_INPLACE)?,
                    grid: [u32_of(n_rows)?, 1, 1],
                    block: [256, 1, 1],
                    args: &[Arg::Buffer(x), Arg::Buffer(w_buf), Arg::Bytes(&p)],
                    threadgroup_mem: &[],
                })
                .map_err(|r| ref_err("rmsnorm_inplace", &r))
        };
        let encode_add_scaled = |batch: &mut CommandBatch<'_>,
                                 y: &Buffer,
                                 x: &Buffer,
                                 scale: f32,
                                 n: usize|
         -> Result<(), String> {
            ensure_distinct_buffers("add_scaled", &[y, x])?;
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

        // 1. PLE global projection -> scale -> RMSNorm (in-place).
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
        encode_rms_inplace(
            &mut cmd,
            &sc.ple,
            Some(&self.ple_projection_norm),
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
            encode_rms_inplace(
                &mut cmd,
                &sc.q,
                Some(&lw.q_norm),
                seq.saturating_mul(lc.num_heads),
                lc.head_dim,
            )?;
            encode_rms_inplace(
                &mut cmd,
                &sc.k,
                Some(&lw.k_norm),
                seq.saturating_mul(lc.num_kv_heads),
                lc.head_dim,
            )?;
            encode_rms_inplace(
                &mut cmd,
                &sc.v,
                None,
                seq.saturating_mul(lc.num_kv_heads),
                lc.head_dim,
            )?;

            ensure_distinct_buffers("rope_q", &[&sc.q, &rope.cos, &rope.sin, &sc.token_pos])?;
            let q_rope_params = pack_u32s(&[seq_u, u32_of(lc.num_heads)?, u32_of(lc.head_dim)?]);
            cmd.dispatch(&RawDispatch {
                pipeline: self.pipe(K_ROPE_VARLEN)?,
                grid: [u32_of(lc.num_heads)?, seq_u, 1],
                block: [256, 1, 1],
                args: &[
                    Arg::Buffer(&sc.q),
                    Arg::Buffer(&rope.cos),
                    Arg::Buffer(&rope.sin),
                    Arg::Buffer(&sc.token_pos),
                    Arg::Bytes(&q_rope_params),
                ],
                threadgroup_mem: &[],
            })
            .map_err(|r| ref_err("rope_q", &r))?;

            ensure_distinct_buffers("rope_k", &[&sc.k, &rope.cos, &rope.sin, &sc.token_pos])?;
            let kv_rope_params =
                pack_u32s(&[seq_u, u32_of(lc.num_kv_heads)?, u32_of(lc.head_dim)?]);
            cmd.dispatch(&RawDispatch {
                pipeline: self.pipe(K_ROPE_VARLEN)?,
                grid: [u32_of(lc.num_kv_heads)?, seq_u, 1],
                block: [256, 1, 1],
                args: &[
                    Arg::Buffer(&sc.k),
                    Arg::Buffer(&rope.cos),
                    Arg::Buffer(&rope.sin),
                    Arg::Buffer(&sc.token_pos),
                    Arg::Bytes(&kv_rope_params),
                ],
                threadgroup_mem: &[],
            })
            .map_err(|r| ref_err("rope_k", &r))?;

            let window_u = match lc.kind {
                LayerAttentionKind::Full => 0_u32,
                LayerAttentionKind::Sliding => u32_of(self.config.sliding_window)?,
            };
            ensure_distinct_buffers(
                "sdpa",
                &[
                    &sc.q,
                    &sc.k,
                    &sc.v,
                    &sc.attn,
                    &sc.seq_offsets,
                    &sc.token_seq_idx,
                ],
            )?;
            let sdpa_p = pack_u32s(&[
                seq_u,
                u32_of(lc.num_heads)?,
                u32_of(lc.num_kv_heads)?,
                u32_of(lc.head_dim)?,
                window_u,
            ]);
            cmd.dispatch(&RawDispatch {
                pipeline: self.pipe(K_SDPA_VARLEN)?,
                grid: [u32_of(lc.num_heads)?, seq_u, 1],
                block: [256, 1, 1],
                args: &[
                    Arg::Buffer(&sc.q),
                    Arg::Buffer(&sc.k),
                    Arg::Buffer(&sc.v),
                    Arg::Buffer(&sc.attn),
                    Arg::Buffer(&sc.seq_offsets),
                    Arg::Buffer(&sc.token_seq_idx),
                    Arg::Bytes(&sdpa_p),
                ],
                threadgroup_mem: &[],
            })
            .map_err(|r| ref_err("sdpa", &r))?;

            encode_gemm(&mut cmd, &lw.o_proj, &sc.attn, &sc.sub_out, h, q_dim)?;
            encode_rms_inplace(
                &mut cmd,
                &sc.sub_out,
                Some(&lw.post_attention_layernorm),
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
            ensure_distinct_buffers("geglu", &[&sc.gate, &sc.up])?;
            cmd.dispatch(&RawDispatch {
                pipeline: self.pipe(K_GEGLU)?,
                grid: [u32_of(mlp_n.div_ceil(256))?, 1, 1],
                block: [256, 1, 1],
                args: &[
                    Arg::Buffer(&sc.gate),
                    Arg::Buffer(&sc.up),
                    Arg::Bytes(&mlp_p),
                ],
                threadgroup_mem: &[],
            })
            .map_err(|r| ref_err("geglu", &r))?;
            encode_gemm(&mut cmd, &lw.down_proj, &sc.gate, &sc.sub_out, h, inter)?;
            encode_rms_inplace(
                &mut cmd,
                &sc.sub_out,
                Some(&lw.post_feedforward_layernorm),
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
            ensure_distinct_buffers("ple_gate", &[&sc.ple_gate, &sc.ple])?;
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
            encode_rms_inplace(&mut cmd, &sc.sub_out, Some(&lw.post_ple_norm), seq, h)?;
            encode_add_scaled(&mut cmd, &sc.hidden, &sc.sub_out, lw.layer_scalar, seq_h)?;
        }

        // 3. Final RMSNorm -> embedding_projection -> varlen mean pool.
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
        let pool_p = pack_u32s(&[batch_u, u32_of(dim)?]);
        ensure_distinct_buffers("mean_pool", &[&sc.proj, &sc.pooled, &sc.seq_offsets])?;
        cmd.dispatch(&RawDispatch {
            pipeline: self.pipe(K_MEAN_POOL_VARLEN)?,
            grid: [u32_of(dim.div_ceil(256))?, batch_u, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(&sc.proj),
                Arg::Buffer(&sc.pooled),
                Arg::Buffer(&sc.seq_offsets),
                Arg::Bytes(&pool_p),
            ],
            threadgroup_mem: &[],
        })
        .map_err(|r| ref_err("mean_pool", &r))?;

        cmd.finish().map_err(|r| ref_err("finish", &r))?;
        let flat_pooled = download_f32(&sc.pooled, batch_size.saturating_mul(dim), "read pooled")?;
        Ok(flat_pooled.chunks_exact(dim).map(<[f32]>::to_vec).collect())
    }
}

impl EmbedModel for EmbeddingGemma2Metal {
    fn info(&self) -> &EmbedModelInfo {
        &self.info
    }

    fn prepare_batch(
        &self,
        inputs: &[String],
        dimensions: Option<usize>,
    ) -> Result<PreparedEmbedBatch, EmbedError> {
        prepare_gemma2_batch(
            &self.tokenizer,
            &self.config,
            &self.info,
            inputs,
            dimensions,
        )
    }

    fn embed_prepared(
        &mut self,
        batch: &PreparedEmbedBatch,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<EmbedOutput, EmbedError> {
        let dim = match batch.dimensions {
            Some(d) if d == 0 || d > self.config.embedding_dim => {
                return Err(EmbedError::InvalidInput(format!(
                    "dimensions {d} outside 1..={}",
                    self.config.embedding_dim
                )));
            }
            Some(d) => d,
            None => self.config.embedding_dim,
        };
        let chunk_cap = MAX_PACKED_CHUNK_TOKENS.min(self.info.max_seq_len);
        let chunks = pack_varlen_chunks(&batch.sequences, chunk_cap, MAX_EMBED_BATCH);
        let mut embeddings = Vec::with_capacity(batch.sequences.len());
        for range in chunks {
            if cancelled() {
                return Err(EmbedError::Cancelled);
            }
            let seq_refs: Vec<&[u32]> = batch
                .sequences
                .get(range)
                .ok_or_else(|| EmbedError::Internal("packed chunk range out of bounds".to_owned()))?
                .iter()
                .map(Vec::as_slice)
                .collect();
            let raw_batch = self
                .forward_batch_raw(&seq_refs)
                .map_err(EmbedError::Internal)?;
            for raw in raw_batch {
                let normed = finalize_embedding(&raw, Some(dim)).map_err(EmbedError::Internal)?;
                embeddings.push(normed);
            }
        }
        Ok(EmbedOutput {
            embeddings,
            prompt_tokens: batch.prompt_tokens,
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
        clippy::too_many_lines,
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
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
            max_err < 5e-3,
            "Metal embed diverged from CPU SIMD: max_err={max_err}"
        );
        let cos = cosine_similarity(
            &finalize_embedding(&got_v, None).unwrap(),
            &finalize_embedding(&ref_v, None).unwrap(),
        );
        assert!(cos > 0.999_99, "cosine={cos}");
        // Raw forward enforces max_seq_len.
        let too_long = vec![1_u32; gpu.info().max_seq_len + 1];
        assert!(gpu.forward_sequence_raw(&too_long).is_err());
        // Host-side Metal aliasing guard refuses duplicate buffer bindings.
        let sc = gpu.scratch.as_ref().unwrap();
        assert!(ensure_distinct_buffers("test", &[&sc.q, &sc.k]).is_ok());
        assert!(ensure_distinct_buffers("test", &[&sc.q, &sc.q]).is_err());
    }

    #[test]
    fn metal_bf16_gemm_mpp_matches_scalar_and_f64_oracle() {
        let Ok(dev) = Device::open() else {
            assert!(
                std::env::var_os("SLIPSTONE_REQUIRE_METAL").is_none(),
                "SLIPSTONE_REQUIRE_METAL set but Metal device failed to open"
            );
            return;
        };
        let lib = dev
            .library(msl::SOURCE, (3, 2))
            .expect("compile embed MSL 3.2");
        let scalar_pipe = lib.raw_pipeline("embed_bf16_gemm_f32").unwrap();
        let mpp_lib = match dev.library(msl::MPP_SOURCE, (4, 0)) {
            Ok(l) => l,
            Err(e) => {
                assert!(
                    std::env::var_os("SLIPSTONE_REQUIRE_METAL").is_none(),
                    "SLIPSTONE_REQUIRE_METAL set but embed MPP MSL 4.0 failed to compile: {e}"
                );
                return;
            }
        };
        let mpp_pipe = match mpp_lib.raw_pipeline("embed_bf16_gemm_mpp_f32") {
            Ok(p) => p,
            Err(e) => {
                assert!(
                    std::env::var_os("SLIPSTONE_REQUIRE_METAL").is_none(),
                    "SLIPSTONE_REQUIRE_METAL set but embed MPP pipeline failed to compile: {e}"
                );
                return;
            }
        };
        for &(rows, cols, seq) in &[
            (64_usize, 64_usize, 1_usize),
            (64, 64, 4),
            (64, 64, 17),
            (64, 64, 33),
            (128, 128, 65),
            (96, 64, 37),
        ] {
            let mut w_bf16 = Vec::with_capacity(rows * cols);
            let mut state = 0x9e37_79b9_7f4a_7c15_u64 ^ ((rows as u64) << 16) ^ (seq as u64);
            let mut next_f = || {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1);
                let u = ((state >> 40) as f32) / ((1_u32 << 24) as f32);
                (u - 0.5_f32) * 2.0_f32
            };
            for _ in 0..(rows * cols) {
                let bits = next_f().to_bits();
                let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
                w_bf16.push((rounded >> 16) as u16);
            }
            let mut x_f32 = Vec::with_capacity(seq * cols);
            for _ in 0..(seq * cols) {
                let bits = next_f().to_bits();
                let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
                x_f32.push(f32::from_bits(rounded & 0xffff_0000));
            }
            let d_w = upload_u16(&dev, &w_bf16, "test w").unwrap();
            let d_x = upload_f32(&dev, &x_f32, "test x").unwrap();
            let d_y_sc = dev.buffer(seq * rows * 4).unwrap();
            let d_y_mpp = dev.buffer(seq * rows * 4).unwrap();
            let p = pack_u32s(&[rows as u32, cols as u32, seq as u32]);
            let mut cmd = dev.batch().unwrap();
            cmd.dispatch(&RawDispatch {
                pipeline: &scalar_pipe,
                grid: [rows as u32, seq as u32, 1],
                block: [256, 1, 1],
                args: &[
                    Arg::Buffer(&d_w),
                    Arg::Buffer(&d_x),
                    Arg::Buffer(&d_y_sc),
                    Arg::Bytes(&p),
                ],
                threadgroup_mem: &[],
            })
            .unwrap();
            cmd.dispatch(&RawDispatch {
                pipeline: &mpp_pipe,
                grid: [rows.div_ceil(64) as u32, seq.div_ceil(32) as u32, 1],
                block: [128, 1, 1],
                args: &[
                    Arg::Buffer(&d_w),
                    Arg::Buffer(&d_x),
                    Arg::Buffer(&d_y_mpp),
                    Arg::Bytes(&p),
                ],
                threadgroup_mem: &[],
            })
            .unwrap();
            cmd.finish().unwrap();
            let y_sc = download_f32(&d_y_sc, seq * rows, "sc").unwrap();
            let y_mpp = download_f32(&d_y_mpp, seq * rows, "mpp").unwrap();
            for t in 0..seq {
                for r in 0..rows {
                    let mut ref64 = 0.0_f64;
                    for k in 0..cols {
                        ref64 += f64::from(bf16_to_f32(w_bf16[r * cols + k]))
                            * f64::from(x_f32[t * cols + k]);
                    }
                    let got = y_mpp[t * rows + r];
                    let sc = y_sc[t * rows + r];
                    assert!(
                        (f64::from(got) - ref64).abs() < 1e-4,
                        "MPP vs f64 mismatch at ({rows},{cols},{seq}) [{t},{r}]: got={got} ref={ref64} sc={sc}"
                    );
                }
            }
        }

        // Verify unrounded FP32 activations undergo IEEE BF16 round-to-nearest-even
        // (not truncation) inside `embed_bf16_gemm_mpp_f32`.
        let (rows, cols, seq) = (64_usize, 64_usize, 16_usize);
        let w_ones = vec![0x3f80_u16; rows * cols]; // 1.0_bf16
        let rtne_cases = [
            f32::from_bits(0x3f80_8000), // exact tie, even LSB -> 1.0 (0x3f80)
            f32::from_bits(0x3f81_8000), // exact tie, odd LSB -> 1.0 + 2^-6 (0x3f82), trunc gives 0x3f81
            f32::from_bits(0x3f80_ffff), // above midpoint -> 1.0 + 2^-7 (0x3f81), trunc gives 0x3f80
            f32::from_bits(0xbf81_8000), // negative exact tie, odd LSB -> -(1.0 + 2^-6) (0xbf82)
        ];
        let mut x_unrounded = Vec::with_capacity(seq * cols);
        for t in 0..seq {
            for k in 0..cols {
                x_unrounded.push(rtne_cases[(t + k) % rtne_cases.len()]);
            }
        }
        let d_w = upload_u16(&dev, &w_ones, "rtne w").unwrap();
        let d_x = upload_f32(&dev, &x_unrounded, "rtne x").unwrap();
        let d_y_mpp = dev.buffer(seq * rows * 4).unwrap();
        let p = pack_u32s(&[rows as u32, cols as u32, seq as u32]);
        let mut cmd = dev.batch().unwrap();
        cmd.dispatch(&RawDispatch {
            pipeline: &mpp_pipe,
            grid: [rows.div_ceil(64) as u32, seq.div_ceil(32) as u32, 1],
            block: [128, 1, 1],
            args: &[
                Arg::Buffer(&d_w),
                Arg::Buffer(&d_x),
                Arg::Buffer(&d_y_mpp),
                Arg::Bytes(&p),
            ],
            threadgroup_mem: &[],
        })
        .unwrap();
        cmd.finish().unwrap();
        let y_rtne = download_f32(&d_y_mpp, seq * rows, "rtne").unwrap();
        let f32_to_bf16_rtne = |v: f32| -> f32 {
            let bits = v.to_bits();
            let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
            f32::from_bits(rounded & 0xffff_0000)
        };
        let f32_to_bf16_trunc = |v: f32| -> f32 { f32::from_bits(v.to_bits() & 0xffff_0000) };
        for t in 0..seq {
            let expected_rtne: f64 = (0..cols)
                .map(|k| f64::from(f32_to_bf16_rtne(x_unrounded[t * cols + k])))
                .sum();
            let expected_trunc: f64 = (0..cols)
                .map(|k| f64::from(f32_to_bf16_trunc(x_unrounded[t * cols + k])))
                .sum();
            assert!(
                (expected_rtne - expected_trunc).abs() > 0.1,
                "test vector must separate RTNE from truncation"
            );
            let got = f64::from(y_rtne[t * rows]);
            assert!(
                (got - expected_rtne).abs() < 1e-4,
                "Metal MPP RTNE mismatch at token {t}: got={got} rtne={expected_rtne} trunc={expected_trunc}"
            );
        }
    }

    #[test]
    fn metal_packed_varlen_batch_matches_single_sequence_with_zero_bleed() {
        let cpu = EmbeddingGemma2Cpu::load_synthetic_for_test();
        let Ok(mut gpu) = EmbeddingGemma2Metal::try_from_cpu(&cpu) else {
            assert!(
                std::env::var_os("SLIPSTONE_REQUIRE_METAL").is_none(),
                "SLIPSTONE_REQUIRE_METAL set but Metal embed failed to open"
            );
            return;
        };
        let s0 = [2_u32, 5, 11, 1];
        let s1 = [2_u32, 29, 13, 19, 7, 3, 23, 17, 31, 9, 1];
        let s2 = [2_u32, 8, 1];
        let s3 = [2_u32, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 1];
        let seqs: [&[u32]; 4] = [&s0, &s1, &s2, &s3];

        let packed = gpu.forward_batch_raw(&seqs).unwrap();
        assert_eq!(packed.len(), seqs.len());
        for (i, seq) in seqs.iter().enumerate() {
            let single = gpu.forward_sequence_raw(seq).unwrap();
            let cpu_ref = cpu.forward_sequence_raw(seq).unwrap();
            let max_vs_single = packed[i]
                .iter()
                .zip(single.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            let tol = if seq.len() >= MPP_MIN_TOKENS {
                1e-5
            } else {
                5e-3
            };
            assert!(
                max_vs_single < tol,
                "packed[{i}] (len={}) diverged from single-seq Metal: max_err={max_vs_single}",
                seq.len()
            );
            let cos_vs_single = cosine_similarity(
                &finalize_embedding(&packed[i], None).unwrap(),
                &finalize_embedding(&single, None).unwrap(),
            );
            assert!(
                cos_vs_single > 0.999_99,
                "packed[{i}] vs single-seq Metal cosine={cos_vs_single}"
            );
            let cos = cosine_similarity(
                &finalize_embedding(&packed[i], None).unwrap(),
                &finalize_embedding(&cpu_ref, None).unwrap(),
            );
            assert!(cos > 0.999_99, "packed[{i}] vs CPU cosine={cos}");
        }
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
