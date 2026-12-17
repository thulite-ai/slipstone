//! NVIDIA CUDA PTX backend for `EmbeddingGemma-2`.
//!
//! Keeps the 256 MiB vocabulary table on host RAM and holds only the ~265 MiB
//! transformer/PLE/projection weights in VRAM so embeddings can run standalone
//! or co-hosted alongside a 27B LLM on a single 16 GB GPU.
#![forbid(unsafe_code)]

use std::fmt;

use slipstone_text::tokenizer::Tokenizer;

use super::gemma2::{
    Bf16Matrix, EmbeddingGemma2Config, EmbeddingGemma2Cpu, LayerAttentionKind, bf16_to_f32,
    embed_scale_bf16, prepare_gemma2_batch,
};
use super::{
    EmbedError, EmbedModel, EmbedModelInfo, EmbedOutput, PreparedEmbedBatch, finalize_embedding,
    ptx,
};
use crate::Refusal;
use crate::ffi::cuda::{
    ApprovedPtx, Arg, Context, Cuda, Function, KernelParam, LaunchDims, Module, Stream,
};
use crate::inkling2::{DeviceSlice, EntrySpec, parse_entries, shape};

const P: KernelParam = KernelParam::Pointer;
const U32: KernelParam = KernelParam::U32;
const F32: KernelParam = KernelParam::F32;

/// Approved PTX module for `EmbeddingGemma-2`.
pub const EMBED_PTX: ApprovedPtx = ApprovedPtx::new("embed-gemma2-v1", ptx::TEXT);

/// Typed entry specifications matching [`ptx::ENTRIES`] one-for-one.
pub const EMBED_ENTRIES: &[EntrySpec] = &[
    EntrySpec {
        name: "embed_bf16_gemm_f32",
        params: &[P, P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "embed_rmsnorm_f32",
        params: &[P, P, P, U32, U32, F32, U32],
    },
    EntrySpec {
        name: "embed_scale_f32",
        params: &[P, F32, U32],
    },
    EntrySpec {
        name: "embed_rope_f32",
        params: &[P, P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "embed_bidir_sdpa_f32",
        params: &[P, P, P, P, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "embed_geglu_mul_f32",
        params: &[P, P, P, U32],
    },
    EntrySpec {
        name: "embed_ple_gate_mul_f32",
        params: &[P, P, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "embed_add_scaled_f32",
        params: &[P, P, F32, U32],
    },
    EntrySpec {
        name: "embed_mean_pool_f32",
        params: &[P, P, U32, U32],
    },
];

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
    format!("CUDA embed ({ctx}): {r:?}")
}

struct EmbedCudaKernels {
    _module: Module,
    f: Vec<Function>,
}

impl EmbedCudaKernels {
    fn load(ctx: &Context) -> Result<Self, Refusal> {
        let declared = parse_entries(EMBED_PTX.text())?;
        let expected: Vec<(String, Vec<KernelParam>)> = EMBED_ENTRIES
            .iter()
            .map(|e| (e.name.to_owned(), e.params.to_vec()))
            .collect();
        if declared != expected {
            return Err(shape(
                "embed_ptx",
                "the .entry lists differ from EMBED_ENTRIES",
            ));
        }
        let module = ctx.load_approved(&EMBED_PTX)?;
        let f = EMBED_ENTRIES
            .iter()
            .map(|e| module.function_typed(e.name, e.params.to_vec()))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self { _module: module, f })
    }

    fn go(
        &self,
        index: usize,
        stream: &Stream,
        dims: LaunchDims,
        args: &[Arg<'_>],
    ) -> Result<(), String> {
        self.f
            .get(index)
            .ok_or_else(|| "kernel index out of bounds".to_owned())?
            .launch_dims(Some(stream), dims, args)
            .map_err(|r| ref_err("launch", &r))
    }
}

struct CudaLayerWeights {
    input_layernorm: DeviceSlice<f32>,
    q_proj: DeviceSlice<u16>,
    k_proj: DeviceSlice<u16>,
    v_proj: DeviceSlice<u16>,
    o_proj: DeviceSlice<u16>,
    q_norm: DeviceSlice<f32>,
    k_norm: DeviceSlice<f32>,
    post_attention_layernorm: DeviceSlice<f32>,
    pre_feedforward_layernorm: DeviceSlice<f32>,
    gate_proj: DeviceSlice<u16>,
    up_proj: DeviceSlice<u16>,
    down_proj: DeviceSlice<u16>,
    post_feedforward_layernorm: DeviceSlice<f32>,
    ple_input_gate: DeviceSlice<u16>,
    ple_projection: DeviceSlice<u16>,
    post_ple_norm: DeviceSlice<f32>,
    layer_scalar: f32,
}

struct RopeTables {
    head_dim: usize,
    theta: f64,
    cos: DeviceSlice<f32>,
    sin: DeviceSlice<f32>,
}

struct CudaScratch {
    cap_seq: usize,
    hidden: DeviceSlice<f32>,
    normed: DeviceSlice<f32>,
    ple: DeviceSlice<f32>,
    q: DeviceSlice<f32>,
    k: DeviceSlice<f32>,
    v: DeviceSlice<f32>,
    attn: DeviceSlice<f32>,
    sub_out: DeviceSlice<f32>,
    gate: DeviceSlice<f32>,
    up: DeviceSlice<f32>,
    ple_gate: DeviceSlice<f32>,
    proj: DeviceSlice<f32>,
    pooled: DeviceSlice<f32>,
    dummy_weight: DeviceSlice<f32>,
    ropes: Vec<RopeTables>,
}

/// NVIDIA CUDA PTX `EmbeddingGemma-2` embedding engine.
pub struct EmbeddingGemma2Cuda {
    info: EmbedModelInfo,
    config: EmbeddingGemma2Config,
    tokenizer: Tokenizer,
    embed_tokens: Bf16Matrix,
    ctx: Context,
    stream: Stream,
    kernels: EmbedCudaKernels,
    ple_model_projection: DeviceSlice<u16>,
    ple_projection_norm: DeviceSlice<f32>,
    layers: Vec<CudaLayerWeights>,
    final_norm: DeviceSlice<f32>,
    embedding_projection: DeviceSlice<u16>,
    max_q_dim: usize,
    max_kv_dim: usize,
    scratch: Option<CudaScratch>,
    poisoned: bool,
}

impl fmt::Debug for EmbeddingGemma2Cuda {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EmbeddingGemma2Cuda")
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
    ctx: &Context,
    seq_len: usize,
    head_dim: usize,
    theta: f64,
) -> Result<RopeTables, String> {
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
    let cos = DeviceSlice::upload(ctx, &cos_host).map_err(|r| ref_err("rope cos", &r))?;
    let sin = DeviceSlice::upload(ctx, &sin_host).map_err(|r| ref_err("rope sin", &r))?;
    Ok(RopeTables {
        head_dim,
        theta,
        cos,
        sin,
    })
}

impl EmbeddingGemma2Cuda {
    /// Construct a standalone CUDA PTX `EmbeddingGemma-2` engine from an already
    /// validated [`EmbeddingGemma2Cpu`] instance, opening `libcuda.so.1` through
    /// the hardened driver loader ([`crate::loader::driver_path`]).
    ///
    /// # Errors
    ///
    /// Fails closed if hardened driver loading fails, any layer has
    /// `head_dim > 512`, PTX JIT compilation fails, or weight upload runs out
    /// of VRAM.
    pub fn try_from_cpu(cpu: &EmbeddingGemma2Cpu) -> Result<Self, String> {
        let cuda = Cuda::load_hardened(&crate::loader::driver_path())
            .map_err(|r| ref_err("load hardened driver", &r))?;
        let dev = cuda.device(0).map_err(|r| ref_err("device 0", &r))?;
        let ctx = dev.context().map_err(|r| ref_err("context", &r))?;
        Self::try_from_cpu_with_context(cpu, ctx)
    }

    /// Construct a CUDA PTX `EmbeddingGemma-2` engine sharing an existing
    /// [`Context`] (and therefore sharing its [`crate::latch::FaultLatch`] and
    /// live allocation accounting when co-hosted with a generation engine).
    ///
    /// # Errors
    ///
    /// Fails closed if any layer has `head_dim > 512`, PTX JIT compilation
    /// fails, or weight upload runs out of VRAM.
    pub fn try_from_cpu_with_context(
        cpu: &EmbeddingGemma2Cpu,
        ctx: Context,
    ) -> Result<Self, String> {
        let cfg = cpu.config();
        for (i, lc) in cfg.layers.iter().enumerate() {
            if lc.head_dim > 512 {
                return Err(format!(
                    "CUDA embed layer {i}: head_dim {} exceeds shared-memory ceiling 512",
                    lc.head_dim
                ));
            }
        }
        let stream = ctx.stream().map_err(|r| ref_err("stream", &r))?;
        let kernels = EmbedCudaKernels::load(&ctx).map_err(|r| ref_err("load PTX", &r))?;

        let w = cpu.weights();
        let ple_model_projection = DeviceSlice::upload(&ctx, &w.ple_model_projection.data)
            .map_err(|r| ref_err("upload ple_proj", &r))?;
        let ple_projection_norm = DeviceSlice::upload(&ctx, &w.ple_projection_norm)
            .map_err(|r| ref_err("upload ple_norm", &r))?;
        let mut layers = Vec::with_capacity(w.layers.len());
        for lw in &w.layers {
            layers.push(CudaLayerWeights {
                input_layernorm: DeviceSlice::upload(&ctx, &lw.input_layernorm)
                    .map_err(|r| ref_err("upload input_ln", &r))?,
                q_proj: DeviceSlice::upload(&ctx, &lw.q_proj.data)
                    .map_err(|r| ref_err("upload q_proj", &r))?,
                k_proj: DeviceSlice::upload(&ctx, &lw.k_proj.data)
                    .map_err(|r| ref_err("upload k_proj", &r))?,
                v_proj: DeviceSlice::upload(&ctx, &lw.v_proj.data)
                    .map_err(|r| ref_err("upload v_proj", &r))?,
                o_proj: DeviceSlice::upload(&ctx, &lw.o_proj.data)
                    .map_err(|r| ref_err("upload o_proj", &r))?,
                q_norm: DeviceSlice::upload(&ctx, &lw.q_norm)
                    .map_err(|r| ref_err("upload q_norm", &r))?,
                k_norm: DeviceSlice::upload(&ctx, &lw.k_norm)
                    .map_err(|r| ref_err("upload k_norm", &r))?,
                post_attention_layernorm: DeviceSlice::upload(&ctx, &lw.post_attention_layernorm)
                    .map_err(|r| ref_err("upload post_attn_ln", &r))?,
                pre_feedforward_layernorm: DeviceSlice::upload(&ctx, &lw.pre_feedforward_layernorm)
                    .map_err(|r| ref_err("upload pre_ffn_ln", &r))?,
                gate_proj: DeviceSlice::upload(&ctx, &lw.gate_proj.data)
                    .map_err(|r| ref_err("upload gate_proj", &r))?,
                up_proj: DeviceSlice::upload(&ctx, &lw.up_proj.data)
                    .map_err(|r| ref_err("upload up_proj", &r))?,
                down_proj: DeviceSlice::upload(&ctx, &lw.down_proj.data)
                    .map_err(|r| ref_err("upload down_proj", &r))?,
                post_feedforward_layernorm: DeviceSlice::upload(
                    &ctx,
                    &lw.post_feedforward_layernorm,
                )
                .map_err(|r| ref_err("upload post_ffn_ln", &r))?,
                ple_input_gate: DeviceSlice::upload(&ctx, &lw.ple_input_gate.data)
                    .map_err(|r| ref_err("upload ple_gate", &r))?,
                ple_projection: DeviceSlice::upload(&ctx, &lw.ple_projection.data)
                    .map_err(|r| ref_err("upload ple_proj_l", &r))?,
                post_ple_norm: DeviceSlice::upload(&ctx, &lw.post_ple_norm)
                    .map_err(|r| ref_err("upload post_ple_ln", &r))?,
                layer_scalar: lw.layer_scalar,
            });
        }
        let final_norm = DeviceSlice::upload(&ctx, &w.final_norm)
            .map_err(|r| ref_err("upload final_norm", &r))?;
        let embedding_projection = DeviceSlice::upload(&ctx, &w.embedding_projection.data)
            .map_err(|r| ref_err("upload emb_proj", &r))?;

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
        "cuda-ptx".clone_into(&mut info.backend);

        Ok(Self {
            info,
            config: cfg.clone(),
            tokenizer: cpu.clone_tokenizer(),
            embed_tokens: w.embed_tokens.clone(),
            ctx,
            stream,
            kernels,
            ple_model_projection,
            ple_projection_norm,
            layers,
            final_norm,
            embedding_projection,
            max_q_dim,
            max_kv_dim,
            scratch: None,
            poisoned: false,
        })
    }

    fn ensure_scratch(&mut self, seq_len: usize) -> Result<(), String> {
        if self.scratch.as_ref().is_some_and(|s| s.cap_seq >= seq_len) {
            return Ok(());
        }
        // Drain and drop previous scratch BEFORE allocating larger replacement
        // buffers so peak VRAM never temporarily doubles during growth.
        if self.scratch.is_some() {
            self.stream
                .synchronize()
                .map_err(|r| ref_err("sync before scratch grow", &r))?;
            self.scratch = None;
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
            ropes.push(build_rope_tables(&self.ctx, cap_seq, hd, th)?);
        }

        // Scratch activation buffers are written in full before any read; use
        // `scratch` to avoid staging multi-gigabyte host zero buffers.
        let alloc = |n: usize, label: &str| {
            DeviceSlice::<f32>::scratch(&self.ctx, n.max(1)).map_err(|r| ref_err(label, &r))
        };
        let scratch = CudaScratch {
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
            dummy_weight: DeviceSlice::<f32>::zeroed(&self.ctx, 1)
                .map_err(|r| ref_err("scratch dummy", &r))?,
            ropes,
        };
        self.scratch = Some(scratch);
        Ok(())
    }

    fn lookup_embeddings_f32(&self, token_ids: &[u32]) -> Result<Vec<f32>, String> {
        let h = self.config.hidden_size;
        let scale = embed_scale_bf16(h);
        let mut out = Vec::with_capacity(token_ids.len().saturating_mul(h));
        for &tok in token_ids {
            let start = (tok as usize).saturating_mul(h);
            let row = self
                .embed_tokens
                .data
                .get(start..start.saturating_add(h))
                .ok_or_else(|| format!("token id {tok} out of vocab bounds"))?;
            for &bits in row {
                out.push(bf16_to_f32(bits) * scale);
            }
        }
        Ok(out)
    }

    /// Validate all launch grid/parameter dimensions before any CUDA upload or
    /// kernel submission so recoverable dimension errors never leave kernels
    /// queued in flight.
    fn validate_launch_bounds(&self, seq: usize) -> Result<(), String> {
        let h = self.config.hidden_size;
        let ple_h = self.config.hidden_size_per_layer_input;
        let inter = self.config.intermediate_size;
        let n_layers = self.config.layers.len();
        let dim = self.config.embedding_dim;
        let _ = u32_of(seq)?;
        let _ = u32_of(h)?;
        let _ = u32_of(ple_h)?;
        let _ = u32_of(inter)?;
        let _ = u32_of(n_layers)?;
        let _ = u32_of(dim)?;
        let _ = u32_of(dim.div_ceil(256))?;
        let ple_rows = n_layers
            .checked_mul(ple_h)
            .ok_or_else(|| "ple_rows overflow".to_owned())?;
        let _ = u32_of(ple_rows)?;
        let ple_elems = seq
            .checked_mul(ple_rows)
            .ok_or_else(|| "ple_elems overflow".to_owned())?;
        let _ = u32_of(ple_elems)?;
        let _ = u32_of(ple_elems.div_ceil(256))?;
        let seq_n_layers = seq
            .checked_mul(n_layers)
            .ok_or_else(|| "seq*n_layers overflow".to_owned())?;
        let _ = u32_of(seq_n_layers)?;
        let seq_h = seq
            .checked_mul(h)
            .ok_or_else(|| "seq*hidden overflow".to_owned())?;
        let _ = u32_of(seq_h)?;
        let _ = u32_of(seq_h.div_ceil(256))?;
        let mlp_n = seq
            .checked_mul(inter)
            .ok_or_else(|| "seq*intermediate overflow".to_owned())?;
        let _ = u32_of(mlp_n)?;
        let _ = u32_of(mlp_n.div_ceil(256))?;
        let ple_g_n = seq
            .checked_mul(ple_h)
            .ok_or_else(|| "seq*ple_h overflow".to_owned())?;
        let _ = u32_of(ple_g_n)?;
        let _ = u32_of(ple_g_n.div_ceil(256))?;
        let _ = u32_of(self.config.sliding_window)?;
        for lc in &self.config.layers {
            let q_dim = lc
                .num_heads
                .checked_mul(lc.head_dim)
                .ok_or_else(|| "q_dim overflow".to_owned())?;
            let kv_dim = lc
                .num_kv_heads
                .checked_mul(lc.head_dim)
                .ok_or_else(|| "kv_dim overflow".to_owned())?;
            let _ = u32_of(q_dim)?;
            let _ = u32_of(kv_dim)?;
            let _ = u32_of(lc.num_heads)?;
            let _ = u32_of(lc.num_kv_heads)?;
            let _ = u32_of(lc.head_dim)?;
            let _ = u32_of(
                seq.checked_mul(lc.num_heads)
                    .ok_or_else(|| "seq*num_heads overflow".to_owned())?,
            )?;
            let _ = u32_of(
                seq.checked_mul(lc.num_kv_heads)
                    .ok_or_else(|| "seq*num_kv_heads overflow".to_owned())?,
            )?;
        }
        Ok(())
    }

    /// Run a single tokenized sequence on CUDA and return the unnormalized
    /// mean-pooled `[embedding_dim]` vector.
    ///
    /// # Errors
    ///
    /// Returns an error if `token_ids` is empty, exceeds `max_seq_len`, the
    /// backend is poisoned, or any CUDA upload/launch/read fails.
    #[allow(
        clippy::too_many_lines,
        clippy::cast_precision_loss,
        reason = "sequential GPU launch schedule for the 24-layer EmbeddingGemma-2 forward pass"
    )]
    pub fn forward_sequence_raw(&mut self, token_ids: &[u32]) -> Result<Vec<f32>, String> {
        if self.poisoned || self.ctx.is_poisoned() {
            return Err(
                "CUDA embed backend is poisoned after an unrecoverable GPU/stream fault".to_owned(),
            );
        }
        let seq = token_ids.len();
        if seq == 0 {
            return Err("cannot embed empty token sequence".to_owned());
        }
        if seq > self.info.max_seq_len {
            return Err(format!(
                "token sequence length {seq} exceeds max_seq_len {}",
                self.info.max_seq_len
            ));
        }
        self.validate_launch_bounds(seq)?;
        let host_emb = self.lookup_embeddings_f32(token_ids)?;
        self.ensure_scratch(seq)?;

        let result: Result<Vec<f32>, String> = (|| {
            let sc = self
                .scratch
                .as_ref()
                .ok_or_else(|| "scratch not initialized".to_owned())?;
            for lc in &self.config.layers {
                if !sc.ropes.iter().any(|r| {
                    r.head_dim == lc.head_dim && r.theta.to_bits() == lc.rope_theta.to_bits()
                }) {
                    return Err("missing precomputed RoPE table".to_owned());
                }
            }
            sc.hidden
                .write_prefix_words(&host_emb)
                .map_err(|r| ref_err("upload embeddings", &r))?;

            let h = self.config.hidden_size;
            let ple_h = self.config.hidden_size_per_layer_input;
            let inter = self.config.intermediate_size;
            let n_layers = self.config.layers.len();
            let eps = self.config.rms_norm_eps;
            let seq_u = u32_of(seq)?;
            let ple_h_u = u32_of(ple_h)?;
            let n_layers_u = u32_of(n_layers)?;
            let seq_h_u = u32_of(seq.saturating_mul(h))?;

            let gemm = |w: &DeviceSlice<u16>,
                        x: &DeviceSlice<f32>,
                        y: &DeviceSlice<f32>,
                        rows: usize,
                        cols: usize|
             -> Result<(), String> {
                self.kernels.go(
                    K_BF16_GEMM,
                    &self.stream,
                    LaunchDims {
                        grid: [u32_of(rows)?, seq_u, 1],
                        block: [256, 1, 1],
                        shared_mem_bytes: 0,
                    },
                    &[
                        w.arg(),
                        x.arg(),
                        y.arg(),
                        Arg::U32(u32_of(rows)?),
                        Arg::U32(u32_of(cols)?),
                        Arg::U32(seq_u),
                    ],
                )
            };
            let rmsnorm = |x: &DeviceSlice<f32>,
                           w: Option<&DeviceSlice<f32>>,
                           out: &DeviceSlice<f32>,
                           n_rows: usize,
                           dim: usize|
             -> Result<(), String> {
                let (w_arg, has_w) = match w {
                    Some(wt) => (wt.arg(), 1_u32),
                    None => (sc.dummy_weight.arg(), 0_u32),
                };
                self.kernels.go(
                    K_RMSNORM,
                    &self.stream,
                    LaunchDims {
                        grid: [u32_of(n_rows)?, 1, 1],
                        block: [256, 1, 1],
                        shared_mem_bytes: 0,
                    },
                    &[
                        x.arg(),
                        w_arg,
                        out.arg(),
                        Arg::U32(u32_of(n_rows)?),
                        Arg::U32(u32_of(dim)?),
                        Arg::F32(eps),
                        Arg::U32(has_w),
                    ],
                )
            };

            // 1. PLE global projection -> scale by hidden_size^-0.5 -> RMSNorm.
            let ple_rows = n_layers.saturating_mul(ple_h);
            gemm(&self.ple_model_projection, &sc.hidden, &sc.ple, ple_rows, h)?;
            let ple_elems = seq.saturating_mul(ple_rows);
            self.kernels.go(
                K_SCALE,
                &self.stream,
                LaunchDims {
                    grid: [u32_of(ple_elems.div_ceil(256))?, 1, 1],
                    block: [256, 1, 1],
                    shared_mem_bytes: 0,
                },
                &[
                    sc.ple.arg(),
                    Arg::F32((h as f32).powf(-0.5_f32)),
                    Arg::U32(u32_of(ple_elems)?),
                ],
            )?;
            rmsnorm(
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
                    .find(|r| {
                        r.head_dim == lc.head_dim && r.theta.to_bits() == lc.rope_theta.to_bits()
                    })
                    .ok_or_else(|| "missing precomputed RoPE table".to_owned())?;

                // Attention block.
                rmsnorm(&sc.hidden, Some(&lw.input_layernorm), &sc.normed, seq, h)?;
                gemm(&lw.q_proj, &sc.normed, &sc.q, q_dim, h)?;
                gemm(&lw.k_proj, &sc.normed, &sc.k, kv_dim, h)?;
                gemm(&lw.v_proj, &sc.normed, &sc.v, kv_dim, h)?;
                rmsnorm(
                    &sc.q,
                    Some(&lw.q_norm),
                    &sc.q,
                    seq.saturating_mul(lc.num_heads),
                    lc.head_dim,
                )?;
                rmsnorm(
                    &sc.k,
                    Some(&lw.k_norm),
                    &sc.k,
                    seq.saturating_mul(lc.num_kv_heads),
                    lc.head_dim,
                )?;
                rmsnorm(
                    &sc.v,
                    None,
                    &sc.v,
                    seq.saturating_mul(lc.num_kv_heads),
                    lc.head_dim,
                )?;
                self.kernels.go(
                    K_ROPE,
                    &self.stream,
                    LaunchDims {
                        grid: [u32_of(lc.num_heads)?, seq_u, 1],
                        block: [256, 1, 1],
                        shared_mem_bytes: 0,
                    },
                    &[
                        sc.q.arg(),
                        rope.cos.arg(),
                        rope.sin.arg(),
                        Arg::U32(seq_u),
                        Arg::U32(u32_of(lc.num_heads)?),
                        Arg::U32(u32_of(lc.head_dim)?),
                    ],
                )?;
                self.kernels.go(
                    K_ROPE,
                    &self.stream,
                    LaunchDims {
                        grid: [u32_of(lc.num_kv_heads)?, seq_u, 1],
                        block: [256, 1, 1],
                        shared_mem_bytes: 0,
                    },
                    &[
                        sc.k.arg(),
                        rope.cos.arg(),
                        rope.sin.arg(),
                        Arg::U32(seq_u),
                        Arg::U32(u32_of(lc.num_kv_heads)?),
                        Arg::U32(u32_of(lc.head_dim)?),
                    ],
                )?;
                let window_u = match lc.kind {
                    LayerAttentionKind::Full => 0_u32,
                    LayerAttentionKind::Sliding => u32_of(self.config.sliding_window)?,
                };
                self.kernels.go(
                    K_SDPA,
                    &self.stream,
                    LaunchDims {
                        grid: [u32_of(lc.num_heads)?, seq_u, 1],
                        block: [256, 1, 1],
                        shared_mem_bytes: 0,
                    },
                    &[
                        sc.q.arg(),
                        sc.k.arg(),
                        sc.v.arg(),
                        sc.attn.arg(),
                        Arg::U32(seq_u),
                        Arg::U32(u32_of(lc.num_heads)?),
                        Arg::U32(u32_of(lc.num_kv_heads)?),
                        Arg::U32(u32_of(lc.head_dim)?),
                        Arg::U32(window_u),
                    ],
                )?;
                gemm(&lw.o_proj, &sc.attn, &sc.sub_out, h, q_dim)?;
                rmsnorm(
                    &sc.sub_out,
                    Some(&lw.post_attention_layernorm),
                    &sc.sub_out,
                    seq,
                    h,
                )?;
                self.kernels.go(
                    K_ADD_SCALED,
                    &self.stream,
                    LaunchDims {
                        grid: [u32_of(seq.saturating_mul(h).div_ceil(256))?, 1, 1],
                        block: [256, 1, 1],
                        shared_mem_bytes: 0,
                    },
                    &[
                        sc.hidden.arg(),
                        sc.sub_out.arg(),
                        Arg::F32(1.0_f32),
                        Arg::U32(seq_h_u),
                    ],
                )?;

                // GeGLU MLP block.
                rmsnorm(
                    &sc.hidden,
                    Some(&lw.pre_feedforward_layernorm),
                    &sc.normed,
                    seq,
                    h,
                )?;
                gemm(&lw.gate_proj, &sc.normed, &sc.gate, inter, h)?;
                gemm(&lw.up_proj, &sc.normed, &sc.up, inter, h)?;
                let mlp_n = seq.saturating_mul(inter);
                self.kernels.go(
                    K_GEGLU,
                    &self.stream,
                    LaunchDims {
                        grid: [u32_of(mlp_n.div_ceil(256))?, 1, 1],
                        block: [256, 1, 1],
                        shared_mem_bytes: 0,
                    },
                    &[
                        sc.gate.arg(),
                        sc.up.arg(),
                        sc.gate.arg(),
                        Arg::U32(u32_of(mlp_n)?),
                    ],
                )?;
                gemm(&lw.down_proj, &sc.gate, &sc.sub_out, h, inter)?;
                rmsnorm(
                    &sc.sub_out,
                    Some(&lw.post_feedforward_layernorm),
                    &sc.sub_out,
                    seq,
                    h,
                )?;
                self.kernels.go(
                    K_ADD_SCALED,
                    &self.stream,
                    LaunchDims {
                        grid: [u32_of(seq.saturating_mul(h).div_ceil(256))?, 1, 1],
                        block: [256, 1, 1],
                        shared_mem_bytes: 0,
                    },
                    &[
                        sc.hidden.arg(),
                        sc.sub_out.arg(),
                        Arg::F32(1.0_f32),
                        Arg::U32(seq_h_u),
                    ],
                )?;

                // PLE residual block + layer_scalar.
                gemm(&lw.ple_input_gate, &sc.hidden, &sc.ple_gate, ple_h, h)?;
                let ple_g_n = seq.saturating_mul(ple_h);
                self.kernels.go(
                    K_PLE_GATE,
                    &self.stream,
                    LaunchDims {
                        grid: [u32_of(ple_g_n.div_ceil(256))?, 1, 1],
                        block: [256, 1, 1],
                        shared_mem_bytes: 0,
                    },
                    &[
                        sc.ple_gate.arg(),
                        sc.ple.arg(),
                        Arg::U32(seq_u),
                        Arg::U32(n_layers_u),
                        Arg::U32(u32_of(li)?),
                        Arg::U32(ple_h_u),
                    ],
                )?;
                gemm(&lw.ple_projection, &sc.ple_gate, &sc.sub_out, h, ple_h)?;
                rmsnorm(&sc.sub_out, Some(&lw.post_ple_norm), &sc.sub_out, seq, h)?;
                self.kernels.go(
                    K_ADD_SCALED,
                    &self.stream,
                    LaunchDims {
                        grid: [u32_of(seq.saturating_mul(h).div_ceil(256))?, 1, 1],
                        block: [256, 1, 1],
                        shared_mem_bytes: 0,
                    },
                    &[
                        sc.hidden.arg(),
                        sc.sub_out.arg(),
                        Arg::F32(lw.layer_scalar),
                        Arg::U32(seq_h_u),
                    ],
                )?;
            }

            // 3. Final RMSNorm -> embedding_projection -> mean pool.
            rmsnorm(&sc.hidden, Some(&self.final_norm), &sc.normed, seq, h)?;
            let dim = self.config.embedding_dim;
            gemm(&self.embedding_projection, &sc.normed, &sc.proj, dim, h)?;
            self.kernels.go(
                K_MEAN_POOL,
                &self.stream,
                LaunchDims {
                    grid: [u32_of(dim.div_ceil(256))?, 1, 1],
                    block: [256, 1, 1],
                    shared_mem_bytes: 0,
                },
                &[
                    sc.proj.arg(),
                    sc.pooled.arg(),
                    Arg::U32(seq_u),
                    Arg::U32(u32_of(dim)?),
                ],
            )?;
            sc.pooled
                .read_on(&self.stream)
                .map_err(|r| ref_err("read pooled", &r))
        })();

        // Drain the nonblocking compute stream on any post-submission error so
        // no queued kernels can race a subsequent default-stream upload into
        // `sc.hidden`; poison the backend permanently if drain fails.
        if result.is_err() && self.stream.synchronize().is_err() {
            self.poisoned = true;
        }
        result
    }
}

impl EmbedModel for EmbeddingGemma2Cuda {
    fn info(&self) -> &EmbedModelInfo {
        &self.info
    }

    fn prepare_batch(
        &self,
        inputs: &[String],
        dimensions: Option<usize>,
    ) -> Result<PreparedEmbedBatch, EmbedError> {
        if self.poisoned || self.ctx.is_poisoned() {
            return Err(EmbedError::Internal(
                "CUDA embed backend is poisoned after an unrecoverable GPU/stream fault".to_owned(),
            ));
        }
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
        let mut embeddings = Vec::with_capacity(batch.sequences.len());
        for seq in &batch.sequences {
            if cancelled() {
                return Err(EmbedError::Cancelled);
            }
            let raw = self
                .forward_sequence_raw(seq)
                .map_err(EmbedError::Internal)?;
            let normed = finalize_embedding(&raw, Some(dim)).map_err(EmbedError::Internal)?;
            embeddings.push(normed);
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
        reason = "CUDA unit tests"
    )]
    use std::path::Path;

    use super::*;
    use crate::embed::cosine_similarity;

    #[test]
    fn cuda_embed_matches_cpu_simd_on_synthetic_model() {
        let cpu = EmbeddingGemma2Cpu::load_synthetic_for_test();
        let Ok(cuda) = Cuda::load() else {
            assert!(
                std::env::var_os("SLIPSTONE_REQUIRE_CUDA").is_none(),
                "SLIPSTONE_REQUIRE_CUDA set but CUDA driver failed to open"
            );
            return;
        };
        let Ok(dev) = cuda.device(0) else {
            assert!(
                std::env::var_os("SLIPSTONE_REQUIRE_CUDA").is_none(),
                "SLIPSTONE_REQUIRE_CUDA set but CUDA device 0 unavailable"
            );
            return;
        };
        let ctx = dev.context().expect("CUDA context");
        // Once a CUDA context is open, PTX compilation and upload must succeed.
        let mut gpu = EmbeddingGemma2Cuda::try_from_cpu_with_context(&cpu, ctx.clone())
            .expect("CUDA embed PTX compilation/load failed");
        let toks = [2_u32, 5, 11, 7, 19, 3, 29, 13, 1];
        let ref_v = cpu.forward_sequence_raw(&toks).unwrap();
        let got_v = gpu.forward_sequence_raw(&toks).unwrap();
        let max_err = got_v
            .iter()
            .zip(ref_v.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_err < 1e-4,
            "CUDA embed diverged from CPU SIMD: max_err={max_err}"
        );
        let cos = cosine_similarity(
            &finalize_embedding(&got_v, None).unwrap(),
            &finalize_embedding(&ref_v, None).unwrap(),
        );
        assert!(cos > 0.999_999, "cosine={cos}");
        // Raw forward enforces max_seq_len and recovers cleanly for a subsequent call.
        let too_long = vec![1_u32; gpu.info().max_seq_len + 1];
        assert!(gpu.forward_sequence_raw(&too_long).is_err());
        let retry_v = gpu.forward_sequence_raw(&toks).unwrap();
        assert_eq!(got_v, retry_v);
        // Once poisoned, prepare_batch must fail closed BEFORE x402 settlement can run.
        gpu.poisoned = true;
        assert!(matches!(
            gpu.prepare_batch(&["hello".to_owned()], None),
            Err(EmbedError::Internal(_))
        ));
        assert!(gpu.forward_sequence_raw(&toks).is_err());
        // Shared context tracks every embedding allocation and returns to zero on drop.
        assert!(ctx.live_allocations().0 > 0);
        drop(gpu);
        assert_eq!(ctx.live_allocations(), (0, 0));
    }

    #[test]
    #[ignore = "requires CUDA GPU and local EmbeddingGemma-2 checkpoint via SLIPSTONE_TEST_EMBED_DIR"]
    fn real_embedding_gemma2_cuda_matches_cpu_and_pytorch() {
        let dir_str = std::env::var("SLIPSTONE_TEST_EMBED_DIR")
            .expect("set SLIPSTONE_TEST_EMBED_DIR to EmbeddingGemma-2 directory");
        let mut cpu = EmbeddingGemma2Cpu::load(Path::new(&dir_str), None, 4096).unwrap();
        let cuda = Cuda::load().expect("open CUDA");
        let ctx = cuda.device(0).unwrap().context().unwrap();
        let mut gpu = EmbeddingGemma2Cuda::try_from_cpu_with_context(&cpu, ctx).unwrap();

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
                "CUDA vs CPU cosine mismatch on prompt[{idx}]: {cos}"
            );
        }
    }
}
