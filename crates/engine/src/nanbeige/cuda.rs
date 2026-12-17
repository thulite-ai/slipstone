//! Safe-Rust NVIDIA CUDA PTX (`sm_80`) runtime for
//! **`Nanbeige`** parameter-free Looped Transformers (`Q4_K`, `Q5_K`, `Q6_K`,
//! `Q8_0`, `F16`, `BF16`) and **`DFlash2`** block-diffusion speculative
//! drafters.
//!
//! Features:
//! - Zero external crates, zero `nvcc`, direct PTX 7.8 JIT via `ffi::cuda`.
//! - `DeviceArena` slab packing (`<= 1 GiB` slabs, `256`-byte aligned subslices)
//!   eliminating NVIDIA `2 MiB` page-rounding VRAM waste across ~201 tensors.
//! - Captured CUDA Graphs for both `B = 1` single-token decode and fixed
//!   `B = block_size` DFlash2 verification with target hidden-state taps.
//! - Exact FP32-accumulated GQA Split-K FlashAttention over `n_layers * num_loops`
//!   independent FP16 KV cache slots.
//! - Lossless FP16 KV snapshot export/import for warm `.slipsnap` prefix reuse.
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::chunks_exact_to_as_chunks,
    clippy::doc_markdown,
    clippy::indexing_slicing,
    clippy::integer_division,
    clippy::many_single_char_names,
    clippy::missing_errors_doc,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "GPU tensor indexing and launch dimensions are statically validated against NanbeigeConfig"
)]

use std::io::{Read, Seek};
use std::path::Path;

use crate::Refusal;
use crate::ffi::cuda::{
    ApprovedPtx, Arg, Buffer, Context, Function, GraphExec, KernelParam, LaunchDims, Module, Stream,
};
use crate::inkling2::weights::GgufFile;
use crate::inkling2::{DeviceArena, DeviceArenaPlan, DeviceSlice, EntrySpec, parse_entries, shape};

use super::config::{DFlash2GgufConfig, NanbeigeConfig, NanbeigeKvQuant};
use super::quant::{GgmlQuantKind, GgmlQuantMatrix, read_gguf_f32_vec};
use super::tok::NanbeigeTokenizer;
use super::{
    DraftSlotProposal, dflash2_selector_sample_host, open_pinned_gguf, ptx_ops, ptx_quant,
    verify_and_fingerprint_pinned_gguf,
};

use KernelParam::{F32, Pointer as P, U32};

/// Maximum tokens processed per prefill chunk.
pub const MAX_PREFILL_BATCH: usize = 128;

/// Maximum tokens processed per verify/speculative batch.
pub const MAX_VERIFY_BATCH: usize = 16;

/// Split-K partitions for `B <= 8` decode/verify GQA FlashAttention.
const ATTN_SPLITS_DECODE: usize = 16;

/// Split-K partitions for `B > MAX_VERIFY_BATCH` prefill GQA FlashAttention
/// (`1` writes normalized outputs directly to `out`, skipping `part_o` & combine).
const ATTN_SPLITS_PREFILL: usize = 1;

/// Maximum `batch * n_splits` partials stored in attention scratch.
const ATTN_MAX_PARTIALS_PER_HEAD: usize = {
    let a = MAX_PREFILL_BATCH * ATTN_SPLITS_PREFILL;
    let b = MAX_VERIFY_BATCH * ATTN_SPLITS_DECODE;
    if a > b { a } else { b }
};

/// Argmax / Top-K chunk size (elements per Stage-1 block).
const VOCAB_CHUNK: usize = 2048;

/// Arena slab ceiling (`1 GiB`).
const ARENA_SLAB_BYTES: usize = 1 << 30;

/// Approved PTX module for quantized embedding lookup & batched GEMV/GEMM.
pub const NANBEIGE_QUANT_PTX: ApprovedPtx = ApprovedPtx::new("nanbeige-quant", ptx_quant::TEXT);

/// Approved PTX module for transformer & DFlash2 ops.
pub const NANBEIGE_OPS_PTX: ApprovedPtx = ApprovedPtx::new("nanbeige-ops", ptx_ops::TEXT);

const P_EMBED: &[KernelParam] = &[P, P, P, U32, U32, U32];
const P_GEMM: &[KernelParam] = &[P, P, P, U32, U32, U32];
const P_GEMV: &[KernelParam] = &[P, P, P, U32, U32];
const P_GEMV_SWIGLU: &[KernelParam] = &[P, P, P, P, U32, U32];
const P_RMS: &[KernelParam] = &[P, P, P, U32, U32, F32];
const P_ARMS: &[KernelParam] = &[P, P, P, P, U32, U32, F32];
const P_ADD: &[KernelParam] = &[P, P, U32];
const P_SWIGLU: &[KernelParam] = &[P, P, P, U32];
const P_ROPE_KV: &[KernelParam] = &[P, P, P, P, P, P, P, U32, U32, U32, U32, U32, U32];
const P_ATTN_SK: &[KernelParam] = &[
    P, P, P, P, P, P, P, U32, U32, U32, U32, U32, U32, U32, F32, U32,
];
const P_ATTN_CB: &[KernelParam] = &[P, P, P, P, U32, U32, U32, U32];
const P_AM1: &[KernelParam] = &[P, P, P, U32, U32];
const P_AM2: &[KernelParam] = &[P, P, P, U32, U32];
const P_TAP: &[KernelParam] = &[P, P, U32, U32, U32, U32];
const P_HN_ROPE: &[KernelParam] = &[
    P, P, P, P, P, P, P, P, P, U32, U32, U32, U32, U32, U32, F32, U32,
];
const P_CONV: &[KernelParam] = &[P, P, P, P, U32, U32, U32, U32, U32];
const P_TK1: &[KernelParam] = &[P, P, P, U32, U32, U32];
const P_TK2: &[KernelParam] = &[P, P, P, P, U32, U32, U32];
const P_LORA_A: &[KernelParam] = &[P, P, P, U32, U32, U32, F32];
const P_LORA_B: &[KernelParam] = &[P, P, P, U32, U32, U32];

/// Every `.entry` of [`NANBEIGE_QUANT_PTX`], in source order.
pub const QUANT_ENTRIES: [EntrySpec; 20] = [
    EntrySpec {
        name: "nb_embed_q4k_f32",
        params: P_EMBED,
    },
    EntrySpec {
        name: "nb_embed_q5k_f32",
        params: P_EMBED,
    },
    EntrySpec {
        name: "nb_embed_q6k_f32",
        params: P_EMBED,
    },
    EntrySpec {
        name: "nb_embed_q8_0_f32",
        params: P_EMBED,
    },
    EntrySpec {
        name: "nb_embed_f16_f32",
        params: P_EMBED,
    },
    EntrySpec {
        name: "nb_embed_bf16_f32",
        params: P_EMBED,
    },
    EntrySpec {
        name: "nb_q4k_gemm_f32",
        params: P_GEMM,
    },
    EntrySpec {
        name: "nb_q5k_gemm_f32",
        params: P_GEMM,
    },
    EntrySpec {
        name: "nb_q6k_gemm_f32",
        params: P_GEMM,
    },
    EntrySpec {
        name: "nb_q8_0_gemm_f32",
        params: P_GEMM,
    },
    EntrySpec {
        name: "nb_f16_gemm_f32",
        params: P_GEMM,
    },
    EntrySpec {
        name: "nb_bf16_gemm_f32",
        params: P_GEMM,
    },
    EntrySpec {
        name: "nb_q4k_gemv_f32",
        params: P_GEMV,
    },
    EntrySpec {
        name: "nb_q5k_gemv_f32",
        params: P_GEMV,
    },
    EntrySpec {
        name: "nb_q6k_gemv_f32",
        params: P_GEMV,
    },
    EntrySpec {
        name: "nb_q8_0_gemv_f32",
        params: P_GEMV,
    },
    EntrySpec {
        name: "nb_q4k_gemv_swiglu_f32",
        params: P_GEMV_SWIGLU,
    },
    EntrySpec {
        name: "nb_q4k_gemm_tc_f32",
        params: P_GEMM,
    },
    EntrySpec {
        name: "nb_q5k_gemm_tc_f32",
        params: P_GEMM,
    },
    EntrySpec {
        name: "nb_q6k_gemm_tc_f32",
        params: P_GEMM,
    },
];

/// Every `.entry` of [`NANBEIGE_OPS_PTX`], in source order.
pub const OPS_ENTRIES: [EntrySpec; 18] = [
    EntrySpec {
        name: "nb_rmsnorm_f32",
        params: P_RMS,
    },
    EntrySpec {
        name: "nb_add_rmsnorm_f32",
        params: P_ARMS,
    },
    EntrySpec {
        name: "nb_add_f32",
        params: P_ADD,
    },
    EntrySpec {
        name: "nb_swiglu_f32",
        params: P_SWIGLU,
    },
    EntrySpec {
        name: "nb_rope_kv_norm_f32",
        params: P_ROPE_KV,
    },
    EntrySpec {
        name: "nb_gqa_attn_splitk_f32",
        params: P_ATTN_SK,
    },
    EntrySpec {
        name: "nb_gqa_attn_combine_f32",
        params: P_ATTN_CB,
    },
    EntrySpec {
        name: "nb_argmax_stage1_f32",
        params: P_AM1,
    },
    EntrySpec {
        name: "nb_argmax_stage2_f32",
        params: P_AM2,
    },
    EntrySpec {
        name: "nb_copy_tap_f32",
        params: P_TAP,
    },
    EntrySpec {
        name: "nb_head_norm_rope_neox_kv_f32",
        params: P_HN_ROPE,
    },
    EntrySpec {
        name: "nb_dflash2_conv_f32",
        params: P_CONV,
    },
    EntrySpec {
        name: "nb_topk16_stage1_f32",
        params: P_TK1,
    },
    EntrySpec {
        name: "nb_topk16_stage2_f32",
        params: P_TK2,
    },
    EntrySpec {
        name: "nb_lora_project_a_f32",
        params: P_LORA_A,
    },
    EntrySpec {
        name: "nb_lora_project_b_add_f32",
        params: P_LORA_B,
    },
    EntrySpec {
        name: "nb_rope_kv_norm_q8_0_f32",
        params: P_ROPE_KV,
    },
    EntrySpec {
        name: "nb_gqa_attn_splitk_q8_0_f32",
        params: P_ATTN_SK,
    },
];

fn u32_of(v: usize) -> Result<u32, Refusal> {
    u32::try_from(v).map_err(|_| Refusal::Size)
}

fn precompute_inv_freq_f64(head_dim: usize, theta: f32) -> Vec<u8> {
    let half = head_dim / 2;
    let theta_f64 = f64::from(theta);
    let mut bytes = Vec::with_capacity(half * 8);
    for i in 0..half {
        let freq = theta_f64.powf(-((2 * i) as f64) / head_dim as f64);
        bytes.extend_from_slice(&freq.to_le_bytes());
    }
    bytes
}

fn reserve_gguf_tensor<R: Read + Seek>(
    plan: &mut DeviceArenaPlan,
    total_bytes: &mut usize,
    gguf: &GgufFile<R>,
    name: &str,
) -> Result<(), Refusal> {
    let t = gguf.tensor(name).map_err(Refusal::from)?;
    let nb = usize::try_from(
        t.bytes()
            .ok_or_else(|| shape("nanbeige load", format!("unsized tensor {name}")))?,
    )
    .map_err(|_| Refusal::Size)?;
    plan.reserve(nb)?;
    *total_bytes = total_bytes.saturating_add(nb);
    Ok(())
}

/// Loaded CUDA PTX modules and typed function handles for `Nanbeige` + `DFlash2`.
#[derive(Debug)]
pub struct NanbeigeCudaKernels {
    _mod_quant: Module,
    _mod_ops: Module,
    embed_q4k: Function,
    embed_q5k: Function,
    embed_q6k: Function,
    embed_q8_0: Function,
    embed_f16: Function,
    embed_bf16: Function,
    gemm_q4k: Function,
    gemm_q5k: Function,
    gemm_q6k: Function,
    gemm_q8_0: Function,
    gemm_f16: Function,
    gemm_bf16: Function,
    gemv_q4k: Function,
    gemv_q5k: Function,
    gemv_q6k: Function,
    gemv_q8_0: Function,
    gemv_q4k_swiglu: Function,
    gemm_tc_q4k: Function,
    gemm_tc_q5k: Function,
    gemm_tc_q6k: Function,
    rmsnorm: Function,
    add_rmsnorm: Function,
    add: Function,
    swiglu: Function,
    rope_kv_norm: Function,
    attn_splitk: Function,
    attn_combine: Function,
    argmax_s1: Function,
    argmax_s2: Function,
    copy_tap: Function,
    head_norm_rope_neox_kv: Function,
    dflash2_conv: Function,
    topk16_s1: Function,
    topk16_s2: Function,
    lora_project_a: Function,
    lora_project_b_add: Function,
    rope_kv_norm_q8_0: Function,
    attn_splitk_q8_0: Function,
}

impl NanbeigeCudaKernels {
    /// Validate `.entry` declarations, JIT-compile, and bind all `Nanbeige` + `DFlash2` PTX kernels.
    ///
    /// # Errors
    /// Propagates entry-signature mismatch, CUDA JIT compilation, or lookup failures.
    pub fn load(ctx: &Context) -> Result<Self, Refusal> {
        let check_entries =
            |ptx: &ApprovedPtx, specs: &[EntrySpec], tag: &'static str| -> Result<(), Refusal> {
                let declared = parse_entries(ptx.text())?;
                let expected: Vec<(String, Vec<KernelParam>)> = specs
                    .iter()
                    .map(|e| (e.name.to_owned(), e.params.to_vec()))
                    .collect();
                if declared != expected {
                    return Err(shape(tag, "PTX .entry declarations differ from EntrySpec"));
                }
                Ok(())
            };
        check_entries(&NANBEIGE_QUANT_PTX, &QUANT_ENTRIES, "nanbeige-quant")?;
        check_entries(&NANBEIGE_OPS_PTX, &OPS_ENTRIES, "nanbeige-ops")?;

        let mod_quant = ctx.load_approved(&NANBEIGE_QUANT_PTX)?;
        let mod_ops = ctx.load_approved(&NANBEIGE_OPS_PTX)?;

        let embed_q4k = mod_quant.function_typed("nb_embed_q4k_f32", P_EMBED.to_vec())?;
        let embed_q5k = mod_quant.function_typed("nb_embed_q5k_f32", P_EMBED.to_vec())?;
        let embed_q6k = mod_quant.function_typed("nb_embed_q6k_f32", P_EMBED.to_vec())?;
        let embed_q8_0 = mod_quant.function_typed("nb_embed_q8_0_f32", P_EMBED.to_vec())?;
        let embed_f16 = mod_quant.function_typed("nb_embed_f16_f32", P_EMBED.to_vec())?;
        let embed_bf16 = mod_quant.function_typed("nb_embed_bf16_f32", P_EMBED.to_vec())?;

        let gemm_q4k = mod_quant.function_typed("nb_q4k_gemm_f32", P_GEMM.to_vec())?;
        let gemm_q5k = mod_quant.function_typed("nb_q5k_gemm_f32", P_GEMM.to_vec())?;
        let gemm_q6k = mod_quant.function_typed("nb_q6k_gemm_f32", P_GEMM.to_vec())?;
        let gemm_q8_0 = mod_quant.function_typed("nb_q8_0_gemm_f32", P_GEMM.to_vec())?;
        let gemm_f16 = mod_quant.function_typed("nb_f16_gemm_f32", P_GEMM.to_vec())?;
        let gemm_bf16 = mod_quant.function_typed("nb_bf16_gemm_f32", P_GEMM.to_vec())?;
        let gemv_q4k = mod_quant.function_typed("nb_q4k_gemv_f32", P_GEMV.to_vec())?;
        let gemv_q5k = mod_quant.function_typed("nb_q5k_gemv_f32", P_GEMV.to_vec())?;
        let gemv_q6k = mod_quant.function_typed("nb_q6k_gemv_f32", P_GEMV.to_vec())?;
        let gemv_q8_0 = mod_quant.function_typed("nb_q8_0_gemv_f32", P_GEMV.to_vec())?;
        let gemv_q4k_swiglu =
            mod_quant.function_typed("nb_q4k_gemv_swiglu_f32", P_GEMV_SWIGLU.to_vec())?;
        let gemm_tc_q4k = mod_quant.function_typed("nb_q4k_gemm_tc_f32", P_GEMM.to_vec())?;
        let gemm_tc_q5k = mod_quant.function_typed("nb_q5k_gemm_tc_f32", P_GEMM.to_vec())?;
        let gemm_tc_q6k = mod_quant.function_typed("nb_q6k_gemm_tc_f32", P_GEMM.to_vec())?;

        let rmsnorm = mod_ops.function_typed("nb_rmsnorm_f32", P_RMS.to_vec())?;
        let add_rmsnorm = mod_ops.function_typed("nb_add_rmsnorm_f32", P_ARMS.to_vec())?;
        let add = mod_ops.function_typed("nb_add_f32", P_ADD.to_vec())?;
        let swiglu = mod_ops.function_typed("nb_swiglu_f32", P_SWIGLU.to_vec())?;
        let rope_kv_norm = mod_ops.function_typed("nb_rope_kv_norm_f32", P_ROPE_KV.to_vec())?;
        let attn_splitk = mod_ops.function_typed("nb_gqa_attn_splitk_f32", P_ATTN_SK.to_vec())?;
        let attn_combine = mod_ops.function_typed("nb_gqa_attn_combine_f32", P_ATTN_CB.to_vec())?;
        let argmax_s1 = mod_ops.function_typed("nb_argmax_stage1_f32", P_AM1.to_vec())?;
        let argmax_s2 = mod_ops.function_typed("nb_argmax_stage2_f32", P_AM2.to_vec())?;
        let copy_tap = mod_ops.function_typed("nb_copy_tap_f32", P_TAP.to_vec())?;
        let head_norm_rope_neox_kv =
            mod_ops.function_typed("nb_head_norm_rope_neox_kv_f32", P_HN_ROPE.to_vec())?;
        let dflash2_conv = mod_ops.function_typed("nb_dflash2_conv_f32", P_CONV.to_vec())?;
        let topk16_s1 = mod_ops.function_typed("nb_topk16_stage1_f32", P_TK1.to_vec())?;
        let topk16_s2 = mod_ops.function_typed("nb_topk16_stage2_f32", P_TK2.to_vec())?;
        let lora_project_a = mod_ops.function_typed("nb_lora_project_a_f32", P_LORA_A.to_vec())?;
        let lora_project_b_add =
            mod_ops.function_typed("nb_lora_project_b_add_f32", P_LORA_B.to_vec())?;
        let rope_kv_norm_q8_0 =
            mod_ops.function_typed("nb_rope_kv_norm_q8_0_f32", P_ROPE_KV.to_vec())?;
        let attn_splitk_q8_0 =
            mod_ops.function_typed("nb_gqa_attn_splitk_q8_0_f32", P_ATTN_SK.to_vec())?;

        Ok(Self {
            _mod_quant: mod_quant,
            _mod_ops: mod_ops,
            embed_q4k,
            embed_q5k,
            embed_q6k,
            embed_q8_0,
            embed_f16,
            embed_bf16,
            gemm_q4k,
            gemm_q5k,
            gemm_q6k,
            gemm_q8_0,
            gemm_f16,
            gemm_bf16,
            gemv_q4k,
            gemv_q5k,
            gemv_q6k,
            gemv_q8_0,
            gemv_q4k_swiglu,
            gemm_tc_q4k,
            gemm_tc_q5k,
            gemm_tc_q6k,
            rmsnorm,
            add_rmsnorm,
            add,
            swiglu,
            rope_kv_norm,
            attn_splitk,
            attn_combine,
            argmax_s1,
            argmax_s2,
            copy_tap,
            head_norm_rope_neox_kv,
            dflash2_conv,
            topk16_s1,
            topk16_s2,
            lora_project_a,
            lora_project_b_add,
            rope_kv_norm_q8_0,
            attn_splitk_q8_0,
        })
    }

    /// Launch embedding lookup for `batch` token IDs from `embd` into `out`.
    pub fn embed_lookup(
        &self,
        stream: &Stream,
        embd: &DevQuantMatrix,
        tok_ids: &Buffer,
        out: &Buffer,
        batch: usize,
    ) -> Result<(), Refusal> {
        let hidden = embd.cols as usize;
        let vocab = embd.rows as usize;
        let (func, gx, bx) = match embd.kind {
            GgmlQuantKind::Q4K => (&self.embed_q4k, hidden / 256, 256),
            GgmlQuantKind::Q5K => (&self.embed_q5k, hidden / 256, 256),
            GgmlQuantKind::Q6K => (&self.embed_q6k, hidden / 256, 256),
            GgmlQuantKind::Q8_0 => (&self.embed_q8_0, hidden / 32, 32),
            GgmlQuantKind::F16 => (&self.embed_f16, hidden.div_ceil(256), 256),
            GgmlQuantKind::Bf16 => (&self.embed_bf16, hidden.div_ceil(256), 256),
            GgmlQuantKind::F32 => {
                return Err(shape(
                    "nanbeige embed",
                    "F32 embeddings not supported on GPU",
                ));
            }
        };
        let dims = LaunchDims {
            grid: [u32_of(gx)?, u32_of(batch)?, 1],
            block: [u32_of(bx)?, 1, 1],
            shared_mem_bytes: 0,
        };
        let args = [
            Arg::Buffer(embd.bytes.buffer()),
            Arg::Buffer(tok_ids),
            Arg::Buffer(out),
            Arg::U32(embd.cols),
            Arg::U32(u32_of(batch)?),
            Arg::U32(u32_of(vocab)?),
        ];
        func.launch_dims(Some(stream), dims, &args)
    }

    /// Launch quantized batched matrix multiply `y[b, r] = dot(W[r], x[b])`.
    ///
    /// Dispatches to:
    /// - Dedicated low-register `B = 1` GEMV (`nb_{q4k,q5k,q6k,q8_0}_gemv_f32`), bit-identical
    ///   to `nb_*_gemm_f32`.
    /// - `64×64` BF16 Tensor Core GEMM (`nb_{q4k,q5k,q6k}_gemm_tc_f32`) for wide prefill
    ///   (`batch > MAX_VERIFY_BATCH`, `rows % 64 == 0`, `cols % 256 == 0`).
    /// - Low-register FP32 batched GEMM (`nb_*_gemm_f32`) for verify (`B <= MAX_VERIFY_BATCH`)
    ///   and unaligned shapes.
    pub fn gemm(
        &self,
        stream: &Stream,
        w: &DevQuantMatrix,
        x: &Buffer,
        y: &Buffer,
        batch: usize,
    ) -> Result<(), Refusal> {
        if batch == 1 {
            let gemv_fn = match w.kind {
                GgmlQuantKind::Q4K => Some(&self.gemv_q4k),
                GgmlQuantKind::Q5K => Some(&self.gemv_q5k),
                GgmlQuantKind::Q6K => Some(&self.gemv_q6k),
                GgmlQuantKind::Q8_0 => Some(&self.gemv_q8_0),
                GgmlQuantKind::F16 | GgmlQuantKind::Bf16 | GgmlQuantKind::F32 => None,
            };
            if let Some(func) = gemv_fn {
                let gx = (w.rows as usize).div_ceil(4);
                let dims = LaunchDims {
                    grid: [u32_of(gx)?, 1, 1],
                    block: [128, 1, 1],
                    shared_mem_bytes: 0,
                };
                let args = [
                    Arg::Buffer(w.bytes.buffer()),
                    Arg::Buffer(x),
                    Arg::Buffer(y),
                    Arg::U32(w.rows),
                    Arg::U32(w.cols),
                ];
                return func.launch_dims(Some(stream), dims, &args);
            }
        }

        if batch > MAX_VERIFY_BATCH
            && (w.rows as usize).is_multiple_of(64)
            && (w.cols as usize).is_multiple_of(256)
        {
            let tc_fn = match w.kind {
                GgmlQuantKind::Q4K => Some(&self.gemm_tc_q4k),
                GgmlQuantKind::Q5K => Some(&self.gemm_tc_q5k),
                GgmlQuantKind::Q6K => Some(&self.gemm_tc_q6k),
                GgmlQuantKind::Q8_0
                | GgmlQuantKind::F16
                | GgmlQuantKind::Bf16
                | GgmlQuantKind::F32 => None,
            };
            if let Some(func) = tc_fn {
                let dims = LaunchDims {
                    grid: [
                        u32_of((w.rows as usize) / 64)?,
                        u32_of(batch.div_ceil(64))?,
                        1,
                    ],
                    block: [128, 1, 1],
                    shared_mem_bytes: 0,
                };
                let args = [
                    Arg::Buffer(w.bytes.buffer()),
                    Arg::Buffer(x),
                    Arg::Buffer(y),
                    Arg::U32(w.rows),
                    Arg::U32(w.cols),
                    Arg::U32(u32_of(batch)?),
                ];
                return func.launch_dims(Some(stream), dims, &args);
            }
        }

        self.gemm_fp32(stream, w, x, y, batch)
    }

    /// Launch exact FP32 batched GEMM (`nb_*_gemm_f32`) directly without `B = 1` or TC dispatch.
    pub fn gemm_fp32(
        &self,
        stream: &Stream,
        w: &DevQuantMatrix,
        x: &Buffer,
        y: &Buffer,
        batch: usize,
    ) -> Result<(), Refusal> {
        let func = match w.kind {
            GgmlQuantKind::Q4K => &self.gemm_q4k,
            GgmlQuantKind::Q5K => &self.gemm_q5k,
            GgmlQuantKind::Q6K => &self.gemm_q6k,
            GgmlQuantKind::Q8_0 => &self.gemm_q8_0,
            GgmlQuantKind::F16 => &self.gemm_f16,
            GgmlQuantKind::Bf16 => &self.gemm_bf16,
            GgmlQuantKind::F32 => {
                return Err(shape(
                    "nanbeige gemm",
                    "F32 matrix not supported in GPU GEMM",
                ));
            }
        };
        let gx = (w.rows as usize).div_ceil(4);
        let gz = batch.div_ceil(8);
        let dims = LaunchDims {
            grid: [u32_of(gx)?, 1, u32_of(gz)?],
            block: [128, 1, 1],
            shared_mem_bytes: 0,
        };
        let args = [
            Arg::Buffer(w.bytes.buffer()),
            Arg::Buffer(x),
            Arg::Buffer(y),
            Arg::U32(w.rows),
            Arg::U32(w.cols),
            Arg::U32(u32_of(batch)?),
        ];
        func.launch_dims(Some(stream), dims, &args)
    }

    /// Launch fused `B = 1` Q4_K gate+up GEMV + `SwiGLU`: `out[r] = silu(dot(Wg[r], x)) * dot(Wu[r], x)`.
    pub fn gemv_q4k_swiglu(
        &self,
        stream: &Stream,
        w_gate: &DevQuantMatrix,
        w_up: &DevQuantMatrix,
        x: &Buffer,
        out: &Buffer,
    ) -> Result<(), Refusal> {
        if w_gate.kind != GgmlQuantKind::Q4K
            || w_up.kind != GgmlQuantKind::Q4K
            || w_gate.rows != w_up.rows
            || w_gate.cols != w_up.cols
        {
            return Err(shape(
                "nanbeige gemv_q4k_swiglu",
                "gate and up matrices must be matching Q4_K shapes",
            ));
        }
        let gx = (w_gate.rows as usize).div_ceil(4);
        let dims = LaunchDims {
            grid: [u32_of(gx)?, 1, 1],
            block: [128, 1, 1],
            shared_mem_bytes: 0,
        };
        let args = [
            Arg::Buffer(w_gate.bytes.buffer()),
            Arg::Buffer(w_up.bytes.buffer()),
            Arg::Buffer(x),
            Arg::Buffer(out),
            Arg::U32(w_gate.rows),
            Arg::U32(w_gate.cols),
        ];
        self.gemv_q4k_swiglu.launch_dims(Some(stream), dims, &args)
    }

    /// Launch `RMSNorm`.
    pub fn rmsnorm(
        &self,
        stream: &Stream,
        x: &Buffer,
        w: &Buffer,
        out: &Buffer,
        hidden: usize,
        batch: usize,
        eps: f32,
    ) -> Result<(), Refusal> {
        let dims = LaunchDims {
            grid: [u32_of(batch)?, 1, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        let args = [
            Arg::Buffer(x),
            Arg::Buffer(w),
            Arg::Buffer(out),
            Arg::U32(u32_of(hidden)?),
            Arg::U32(u32_of(batch)?),
            Arg::F32(eps),
        ];
        self.rmsnorm.launch_dims(Some(stream), dims, &args)
    }

    /// Launch fused residual `resid += delta` + `out = RMSNorm(resid, w)`.
    pub fn add_rmsnorm(
        &self,
        stream: &Stream,
        resid: &Buffer,
        delta: &Buffer,
        w: &Buffer,
        out: &Buffer,
        hidden: usize,
        batch: usize,
        eps: f32,
    ) -> Result<(), Refusal> {
        let dims = LaunchDims {
            grid: [u32_of(batch)?, 1, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        let args = [
            Arg::Buffer(resid),
            Arg::Buffer(delta),
            Arg::Buffer(w),
            Arg::Buffer(out),
            Arg::U32(u32_of(hidden)?),
            Arg::U32(u32_of(batch)?),
            Arg::F32(eps),
        ];
        self.add_rmsnorm.launch_dims(Some(stream), dims, &args)
    }

    /// Launch elementwise `dst += src`.
    pub fn add(
        &self,
        stream: &Stream,
        dst: &Buffer,
        src: &Buffer,
        n: usize,
    ) -> Result<(), Refusal> {
        let dims = LaunchDims {
            grid: [u32_of(n.div_ceil(256))?, 1, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        let args = [Arg::Buffer(dst), Arg::Buffer(src), Arg::U32(u32_of(n)?)];
        self.add.launch_dims(Some(stream), dims, &args)
    }

    /// Launch `SwiGLU`: `out = silu(gate) * up`.
    pub fn swiglu(
        &self,
        stream: &Stream,
        gate: &Buffer,
        up: &Buffer,
        out: &Buffer,
        n: usize,
    ) -> Result<(), Refusal> {
        let dims = LaunchDims {
            grid: [u32_of(n.div_ceil(256))?, 1, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        let args = [
            Arg::Buffer(gate),
            Arg::Buffer(up),
            Arg::Buffer(out),
            Arg::U32(u32_of(n)?),
        ];
        self.swiglu.launch_dims(Some(stream), dims, &args)
    }

    /// Launch fused `NORM` RoPE on `Q` and `K` + FP16 KV cache write.
    pub fn rope_kv_norm(
        &self,
        stream: &Stream,
        q: &Buffer,
        k: &Buffer,
        v: &Buffer,
        k_cache: &Buffer,
        v_cache: &Buffer,
        inv_freq: &Buffer,
        pos_ptr: &Buffer,
        batch: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        layer_slot: usize,
        ctx_cap: usize,
    ) -> Result<(), Refusal> {
        let dims = LaunchDims {
            grid: [u32_of(n_heads)?, u32_of(batch)?, 1],
            block: [u32_of(head_dim / 2)?, 1, 1],
            shared_mem_bytes: 0,
        };
        let args = [
            Arg::Buffer(q),
            Arg::Buffer(k),
            Arg::Buffer(v),
            Arg::Buffer(k_cache),
            Arg::Buffer(v_cache),
            Arg::Buffer(inv_freq),
            Arg::Buffer(pos_ptr),
            Arg::U32(u32_of(batch)?),
            Arg::U32(u32_of(n_heads)?),
            Arg::U32(u32_of(n_kv_heads)?),
            Arg::U32(u32_of(head_dim)?),
            Arg::U32(u32_of(layer_slot)?),
            Arg::U32(u32_of(ctx_cap)?),
        ];
        self.rope_kv_norm.launch_dims(Some(stream), dims, &args)
    }

    /// Launch fused `NORM` RoPE on `Q` and `K` + symmetric `Q8_0` KV cache store.
    pub fn rope_kv_norm_q8_0(
        &self,
        stream: &Stream,
        q: &Buffer,
        k: &Buffer,
        v: &Buffer,
        k_cache: &Buffer,
        v_cache: &Buffer,
        inv_freq: &Buffer,
        pos_ptr: &Buffer,
        batch: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        layer_slot: usize,
        ctx_cap: usize,
    ) -> Result<(), Refusal> {
        if head_dim == 0 || head_dim > 128 || !head_dim.is_multiple_of(64) {
            return Err(shape(
                "nanbeige rope_kv_norm_q8_0",
                format!("unsupported head_dim {head_dim} for Q8_0 KV (expected 64 or 128)"),
            ));
        }
        let dims = LaunchDims {
            grid: [u32_of(n_heads)?, u32_of(batch)?, 1],
            block: [u32_of(head_dim / 2)?, 1, 1],
            shared_mem_bytes: 0,
        };
        let args = [
            Arg::Buffer(q),
            Arg::Buffer(k),
            Arg::Buffer(v),
            Arg::Buffer(k_cache),
            Arg::Buffer(v_cache),
            Arg::Buffer(inv_freq),
            Arg::Buffer(pos_ptr),
            Arg::U32(u32_of(batch)?),
            Arg::U32(u32_of(n_heads)?),
            Arg::U32(u32_of(n_kv_heads)?),
            Arg::U32(u32_of(head_dim)?),
            Arg::U32(u32_of(layer_slot)?),
            Arg::U32(u32_of(ctx_cap)?),
        ];
        self.rope_kv_norm_q8_0
            .launch_dims(Some(stream), dims, &args)
    }

    /// Launch Split-K GQA FlashAttention + combine over FP16 KV cache.
    pub fn gqa_attn(
        &self,
        stream: &Stream,
        q: &Buffer,
        k_cache: &Buffer,
        v_cache: &Buffer,
        part_o: &Buffer,
        part_m: &Buffer,
        part_l: &Buffer,
        out: &Buffer,
        pos_ptr: &Buffer,
        batch: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        layer_slot: usize,
        ctx_cap: usize,
        n_splits: usize,
        causal: bool,
    ) -> Result<(), Refusal> {
        if head_dim == 0 || head_dim > 128 || !head_dim.is_multiple_of(4) {
            return Err(shape(
                "nanbeige gqa_attn",
                format!("unsupported head_dim {head_dim}"),
            ));
        }
        let scale = 1.0_f32 / (head_dim as f32).sqrt();
        let dims_sk = LaunchDims {
            grid: [u32_of(n_heads)?, u32_of(n_splits)?, u32_of(batch)?],
            block: [32, 1, 1],
            shared_mem_bytes: 0,
        };
        let dst_po = if n_splits == 1 { out } else { part_o };
        let args_sk = [
            Arg::Buffer(q),
            Arg::Buffer(k_cache),
            Arg::Buffer(v_cache),
            Arg::Buffer(dst_po),
            Arg::Buffer(part_m),
            Arg::Buffer(part_l),
            Arg::Buffer(pos_ptr),
            Arg::U32(u32_of(batch)?),
            Arg::U32(u32_of(n_heads)?),
            Arg::U32(u32_of(n_kv_heads)?),
            Arg::U32(u32_of(head_dim)?),
            Arg::U32(u32_of(layer_slot)?),
            Arg::U32(u32_of(ctx_cap)?),
            Arg::U32(u32_of(n_splits)?),
            Arg::F32(scale),
            Arg::U32(u32::from(causal)),
        ];
        self.attn_splitk
            .launch_dims(Some(stream), dims_sk, &args_sk)?;
        if n_splits == 1 {
            return Ok(());
        }

        let dims_cb = LaunchDims {
            grid: [u32_of(n_heads)?, u32_of(batch)?, 1],
            block: [128, 1, 1],
            shared_mem_bytes: 0,
        };
        let args_cb = [
            Arg::Buffer(part_o),
            Arg::Buffer(part_m),
            Arg::Buffer(part_l),
            Arg::Buffer(out),
            Arg::U32(u32_of(batch)?),
            Arg::U32(u32_of(n_heads)?),
            Arg::U32(u32_of(head_dim)?),
            Arg::U32(u32_of(n_splits)?),
        ];
        self.attn_combine
            .launch_dims(Some(stream), dims_cb, &args_cb)
    }

    /// Launch Split-K GQA FlashAttention + combine over symmetric `Q8_0` KV cache.
    pub fn gqa_attn_q8_0(
        &self,
        stream: &Stream,
        q: &Buffer,
        k_cache: &Buffer,
        v_cache: &Buffer,
        part_o: &Buffer,
        part_m: &Buffer,
        part_l: &Buffer,
        out: &Buffer,
        pos_ptr: &Buffer,
        batch: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        layer_slot: usize,
        ctx_cap: usize,
        n_splits: usize,
        causal: bool,
    ) -> Result<(), Refusal> {
        if head_dim == 0 || head_dim > 128 || !head_dim.is_multiple_of(32) {
            return Err(shape(
                "nanbeige gqa_attn_q8_0",
                format!("unsupported head_dim {head_dim} for Q8_0 KV"),
            ));
        }
        let scale = 1.0_f32 / (head_dim as f32).sqrt();
        let dims_sk = LaunchDims {
            grid: [u32_of(n_heads)?, u32_of(n_splits)?, u32_of(batch)?],
            block: [32, 1, 1],
            shared_mem_bytes: 0,
        };
        let dst_po = if n_splits == 1 { out } else { part_o };
        let args_sk = [
            Arg::Buffer(q),
            Arg::Buffer(k_cache),
            Arg::Buffer(v_cache),
            Arg::Buffer(dst_po),
            Arg::Buffer(part_m),
            Arg::Buffer(part_l),
            Arg::Buffer(pos_ptr),
            Arg::U32(u32_of(batch)?),
            Arg::U32(u32_of(n_heads)?),
            Arg::U32(u32_of(n_kv_heads)?),
            Arg::U32(u32_of(head_dim)?),
            Arg::U32(u32_of(layer_slot)?),
            Arg::U32(u32_of(ctx_cap)?),
            Arg::U32(u32_of(n_splits)?),
            Arg::F32(scale),
            Arg::U32(u32::from(causal)),
        ];
        self.attn_splitk_q8_0
            .launch_dims(Some(stream), dims_sk, &args_sk)?;
        if n_splits == 1 {
            return Ok(());
        }

        let dims_cb = LaunchDims {
            grid: [u32_of(n_heads)?, u32_of(batch)?, 1],
            block: [128, 1, 1],
            shared_mem_bytes: 0,
        };
        let args_cb = [
            Arg::Buffer(part_o),
            Arg::Buffer(part_m),
            Arg::Buffer(part_l),
            Arg::Buffer(out),
            Arg::U32(u32_of(batch)?),
            Arg::U32(u32_of(n_heads)?),
            Arg::U32(u32_of(head_dim)?),
            Arg::U32(u32_of(n_splits)?),
        ];
        self.attn_combine
            .launch_dims(Some(stream), dims_cb, &args_cb)
    }

    /// Launch two-stage finite-only argmax over `batch` logit rows of `vocab`.
    pub fn argmax(
        &self,
        stream: &Stream,
        logits: &Buffer,
        tmp_val: &Buffer,
        tmp_idx: &Buffer,
        out_tok: &Buffer,
        vocab: usize,
        batch: usize,
    ) -> Result<(), Refusal> {
        let n_chunks = vocab.div_ceil(VOCAB_CHUNK);
        let dims1 = LaunchDims {
            grid: [u32_of(n_chunks)?, u32_of(batch)?, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        let args1 = [
            Arg::Buffer(logits),
            Arg::Buffer(tmp_val),
            Arg::Buffer(tmp_idx),
            Arg::U32(u32_of(vocab)?),
            Arg::U32(u32_of(batch)?),
        ];
        self.argmax_s1.launch_dims(Some(stream), dims1, &args1)?;

        let dims2 = LaunchDims {
            grid: [u32_of(batch)?, 1, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        let args2 = [
            Arg::Buffer(tmp_val),
            Arg::Buffer(tmp_idx),
            Arg::Buffer(out_tok),
            Arg::U32(u32_of(n_chunks)?),
            Arg::U32(u32_of(batch)?),
        ];
        self.argmax_s2.launch_dims(Some(stream), dims2, &args2)
    }

    /// Copy hidden states `[batch, hidden]` into tap slot `tap_idx` of `[batch, n_taps, hidden]`.
    pub fn copy_tap(
        &self,
        stream: &Stream,
        src: &Buffer,
        dst: &Buffer,
        hidden: usize,
        batch: usize,
        n_taps: usize,
        tap_idx: usize,
    ) -> Result<(), Refusal> {
        let dims = LaunchDims {
            grid: [u32_of(hidden.div_ceil(256))?, u32_of(batch)?, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        let args = [
            Arg::Buffer(src),
            Arg::Buffer(dst),
            Arg::U32(u32_of(hidden)?),
            Arg::U32(u32_of(batch)?),
            Arg::U32(u32_of(n_taps)?),
            Arg::U32(u32_of(tap_idx)?),
        ];
        self.copy_tap.launch_dims(Some(stream), dims, &args)
    }

    /// Launch DFlash2 per-head RMSNorm + NEOX RoPE + FP16 KV write.
    pub fn head_norm_rope_neox_kv(
        &self,
        stream: &Stream,
        q: &Buffer,
        k: &Buffer,
        v: &Buffer,
        q_norm: &Buffer,
        k_norm: &Buffer,
        k_cache: &Buffer,
        v_cache: &Buffer,
        inv_freq: &Buffer,
        pos_ptr: &Buffer,
        batch: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        layer_slot: usize,
        ctx_cap: usize,
        eps: f32,
        do_q: bool,
    ) -> Result<(), Refusal> {
        let gx = if do_q { n_heads } else { n_kv_heads };
        let dims = LaunchDims {
            grid: [u32_of(gx)?, u32_of(batch)?, 1],
            block: [128, 1, 1],
            shared_mem_bytes: 0,
        };
        let args = [
            Arg::Buffer(q),
            Arg::Buffer(k),
            Arg::Buffer(v),
            Arg::Buffer(q_norm),
            Arg::Buffer(k_norm),
            Arg::Buffer(k_cache),
            Arg::Buffer(v_cache),
            Arg::Buffer(inv_freq),
            Arg::Buffer(pos_ptr),
            Arg::U32(u32_of(batch)?),
            Arg::U32(u32_of(gx)?),
            Arg::U32(u32_of(n_kv_heads)?),
            Arg::U32(u32_of(head_dim)?),
            Arg::U32(u32_of(layer_slot)?),
            Arg::U32(u32_of(ctx_cap)?),
            Arg::F32(eps),
            Arg::U32(u32::from(do_q)),
        ];
        self.head_norm_rope_neox_kv
            .launch_dims(Some(stream), dims, &args)
    }

    /// Launch DFlash2 2-tap grouped dynamic block convolution.
    pub fn dflash2_conv(
        &self,
        stream: &Stream,
        x: &Buffer,
        dyn_coeff: &Buffer,
        base_w: &Buffer,
        out: &Buffer,
        rows: usize,
        hidden: usize,
        block_size: usize,
        groups: usize,
        side: usize,
    ) -> Result<(), Refusal> {
        let dims = LaunchDims {
            grid: [u32_of(hidden.div_ceil(256))?, u32_of(rows)?, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        let args = [
            Arg::Buffer(x),
            Arg::Buffer(dyn_coeff),
            Arg::Buffer(base_w),
            Arg::Buffer(out),
            Arg::U32(u32_of(rows)?),
            Arg::U32(u32_of(hidden)?),
            Arg::U32(u32_of(block_size)?),
            Arg::U32(u32_of(groups)?),
            Arg::U32(u32_of(side)?),
        ];
        self.dflash2_conv.launch_dims(Some(stream), dims, &args)
    }

    /// Launch two-stage exact top-K (`<= 16`) candidate selection over `rows` logit rows.
    pub fn topk16(
        &self,
        stream: &Stream,
        logits: &Buffer,
        tmp_val: &Buffer,
        tmp_idx: &Buffer,
        out_val: &Buffer,
        out_idx: &Buffer,
        vocab: usize,
        rows: usize,
        top_k: usize,
    ) -> Result<(), Refusal> {
        if top_k == 0 || top_k > 16 {
            return Err(shape(
                "dflash2 topk16",
                format!("unsupported top_k {top_k}"),
            ));
        }
        let n_chunks = vocab.div_ceil(VOCAB_CHUNK);
        let dims1 = LaunchDims {
            grid: [u32_of(n_chunks)?, u32_of(rows)?, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        let args1 = [
            Arg::Buffer(logits),
            Arg::Buffer(tmp_val),
            Arg::Buffer(tmp_idx),
            Arg::U32(u32_of(vocab)?),
            Arg::U32(u32_of(rows)?),
            Arg::U32(u32_of(top_k)?),
        ];
        self.topk16_s1.launch_dims(Some(stream), dims1, &args1)?;

        let n_items = n_chunks * top_k;
        let dims2 = LaunchDims {
            grid: [u32_of(rows)?, 1, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        let args2 = [
            Arg::Buffer(tmp_val),
            Arg::Buffer(tmp_idx),
            Arg::Buffer(out_val),
            Arg::Buffer(out_idx),
            Arg::U32(u32_of(n_items)?),
            Arg::U32(u32_of(rows)?),
            Arg::U32(u32_of(top_k)?),
        ];
        self.topk16_s2.launch_dims(Some(stream), dims2, &args2)
    }

    /// Accumulate a hot-swap LoRA delta `y += scale * (B @ (A @ x))` in FP32
    /// without mutating base model weights.
    pub fn lora_add_f32(
        &self,
        stream: &Stream,
        x: &Buffer,
        a: &Buffer,
        b: &Buffer,
        scratch_h: &Buffer,
        y: &Buffer,
        batch: usize,
        in_dim: usize,
        out_dim: usize,
        rank: usize,
        scale: f32,
    ) -> Result<(), Refusal> {
        if batch == 0 || in_dim == 0 || out_dim == 0 || rank == 0 {
            return Err(shape("nanbeige lora", "zero dimension in lora_add_f32"));
        }
        let dims_a = LaunchDims {
            grid: [u32_of(rank)?, u32_of(batch)?, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        let args_a = [
            Arg::Buffer(x),
            Arg::Buffer(a),
            Arg::Buffer(scratch_h),
            Arg::U32(u32_of(batch)?),
            Arg::U32(u32_of(in_dim)?),
            Arg::U32(u32_of(rank)?),
            Arg::F32(scale),
        ];
        self.lora_project_a
            .launch_dims(Some(stream), dims_a, &args_a)?;

        let dims_b = LaunchDims {
            grid: [u32_of(out_dim.div_ceil(256))?, u32_of(batch)?, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        let args_b = [
            Arg::Buffer(scratch_h),
            Arg::Buffer(b),
            Arg::Buffer(y),
            Arg::U32(u32_of(batch)?),
            Arg::U32(u32_of(out_dim)?),
            Arg::U32(u32_of(rank)?),
        ];
        self.lora_project_b_add
            .launch_dims(Some(stream), dims_b, &args_b)
    }
}

/// Device-resident quantized GGML weight matrix backed by [`DeviceArena`].
#[derive(Debug)]
pub struct DevQuantMatrix {
    /// GGML quantization kind.
    pub kind: GgmlQuantKind,
    /// Output rows (`ne[1]`).
    pub rows: u32,
    /// Input columns (`ne[0]`).
    pub cols: u32,
    /// Device bytes sub-allocated from a shared slab.
    pub bytes: DeviceSlice<u8>,
}

impl DevQuantMatrix {
    /// Upload a [`GgmlQuantMatrix`] into `arena`.
    pub fn upload(arena: &mut DeviceArena, host: &GgmlQuantMatrix) -> Result<Self, Refusal> {
        if host.kind == GgmlQuantKind::F32 {
            return Err(shape(
                "nanbeige cuda upload",
                "F32 matrix weights are unsupported on CUDA",
            ));
        }
        Ok(Self {
            kind: host.kind,
            rows: u32_of(host.rows)?,
            cols: u32_of(host.cols)?,
            bytes: arena.upload(&host.bytes)?,
        })
    }
}

#[derive(Debug)]
struct NanbeigeCudaLayer {
    attn_norm: DeviceSlice<f32>,
    attn_q: DevQuantMatrix,
    attn_k: DevQuantMatrix,
    attn_v: DevQuantMatrix,
    attn_output: DevQuantMatrix,
    ffn_norm: DeviceSlice<f32>,
    ffn_gate: DevQuantMatrix,
    ffn_up: DevQuantMatrix,
    ffn_down: DevQuantMatrix,
}

#[derive(Debug)]
struct NanbeigeCudaScratch {
    hidden: DeviceSlice<f32>,
    normed: DeviceSlice<f32>,
    q: DeviceSlice<f32>,
    k: DeviceSlice<f32>,
    v: DeviceSlice<f32>,
    attn_out: DeviceSlice<f32>,
    proj_out: DeviceSlice<f32>,
    gate: DeviceSlice<f32>,
    up: DeviceSlice<f32>,
    part_o: DeviceSlice<f32>,
    part_m: DeviceSlice<f32>,
    part_l: DeviceSlice<f32>,
    logits: DeviceSlice<f32>,
    am_val: DeviceSlice<f32>,
    am_idx: DeviceSlice<u32>,
    d_toks: DeviceSlice<u32>,
    d_pos: DeviceSlice<u32>,
    d_pos_next: DeviceSlice<u32>,
    d_out_toks: DeviceSlice<u32>,
    early_hidden: DeviceSlice<f32>,
    taps: Option<DeviceSlice<f32>>,
}

pub use super::{NanbeigeKvSnapshot, dflash2_selector_walk_host};

#[derive(Debug)]
struct NanbeigeCudaLoraPair {
    layer: usize,
    target: crate::lora::LoraTarget,
    rank: usize,
    in_dim: usize,
    out_dim: usize,
    scale: f32,
    a: DeviceSlice<f32>,
    b: DeviceSlice<f32>,
}

impl Drop for NanbeigeCudaLoraPair {
    fn drop(&mut self) {
        let _ = self.a.zero_all_words();
        let _ = self.b.zero_all_words();
    }
}

#[derive(Debug)]
struct NanbeigeCudaLora {
    digest: [u8; 32],
    pairs: Vec<NanbeigeCudaLoraPair>,
    scratch_h: DeviceSlice<f32>,
}

impl NanbeigeCudaLora {
    fn find(&self, layer: usize, target: crate::lora::LoraTarget) -> Option<&NanbeigeCudaLoraPair> {
        self.pairs
            .binary_search_by_key(&(layer, target), |p| (p.layer, p.target))
            .ok()
            .and_then(|idx| self.pairs.get(idx))
    }

    fn has(&self, layer: usize, target: crate::lora::LoraTarget) -> bool {
        self.find(layer, target).is_some()
    }

    fn zeroize(&self) {
        for p in &self.pairs {
            let _ = p.a.zero_all_words();
            let _ = p.b.zero_all_words();
        }
        let _ = self.scratch_h.zero_all_words();
    }
}

impl Drop for NanbeigeCudaLora {
    fn drop(&mut self) {
        self.zeroize();
    }
}

/// Complete NVIDIA CUDA PTX runtime for a **`Nanbeige`** Parameter-Free Looped
/// Transformer.
#[derive(Debug)]
pub struct NanbeigeCudaEngine {
    ctx: Context,
    kernels: NanbeigeCudaKernels,
    cfg: NanbeigeConfig,
    tokenizer: NanbeigeTokenizer,
    fingerprint: Option<[u8; 32]>,
    ctx_cap: usize,
    kv_quant: NanbeigeKvQuant,
    pos: usize,
    vram_bytes: usize,
    token_embd: DevQuantMatrix,
    output_norm: DeviceSlice<f32>,
    output: Option<DevQuantMatrix>,
    layers: Vec<NanbeigeCudaLayer>,
    inv_freq: DeviceSlice<u8>,
    k_cache: DeviceSlice<u8>,
    v_cache: DeviceSlice<u8>,
    scratch: NanbeigeCudaScratch,
    decode_graph: Option<GraphExec>,
    verify_graph: Option<(usize, Vec<usize>, GraphExec)>,
    early_prime_graph: Option<GraphExec>,
    early_step_graph: Option<GraphExec>,
    early_loop_primed_pos: Option<usize>,
    active_lora: Option<NanbeigeCudaLora>,
}

impl NanbeigeCudaEngine {
    /// Load a `Nanbeige` GGUF model directly onto NVIDIA CUDA using `DeviceArena`
    /// slab packing and single-descriptor inode mutation verification.
    ///
    /// # Errors
    /// Returns [`Refusal`] on invalid GGUF metadata/shapes, CUDA JIT failure,
    /// or insufficient VRAM.
    pub fn load(ctx: &Context, gguf_path: &Path, ctx_cap: usize) -> Result<Self, Refusal> {
        Self::load_with_fingerprint(ctx, gguf_path, ctx_cap, false)
    }

    /// Load a `Nanbeige` GGUF model directly onto NVIDIA CUDA, optionally
    /// computing an inode-pinned parallel chunked SHA-256 checkpoint digest
    /// (`X-Slipstone-Base-Digest`) over the exact same open file descriptor.
    ///
    /// # Errors
    /// Returns [`Refusal`] on invalid GGUF metadata/shapes, file mutation,
    /// CUDA JIT failure, or insufficient VRAM.
    pub fn load_with_fingerprint(
        ctx: &Context,
        gguf_path: &Path,
        ctx_cap: usize,
        compute_fingerprint: bool,
    ) -> Result<Self, Refusal> {
        Self::load_with_options(
            ctx,
            gguf_path,
            ctx_cap,
            NanbeigeKvQuant::F16,
            compute_fingerprint,
        )
    }

    /// Load a `Nanbeige` GGUF model directly onto NVIDIA CUDA with explicit
    /// KV cache storage precision (`F16` or `Q8_0`) and optional SHA-256
    /// checkpoint fingerprinting.
    ///
    /// # Errors
    /// Returns [`Refusal`] on invalid GGUF metadata/shapes, file mutation,
    /// CUDA JIT failure, or insufficient VRAM.
    pub fn load_with_options(
        ctx: &Context,
        gguf_path: &Path,
        ctx_cap: usize,
        kv_quant: NanbeigeKvQuant,
        compute_fingerprint: bool,
    ) -> Result<Self, Refusal> {
        let (mut gguf, stamp) = open_pinned_gguf(gguf_path)?;
        let data_start = gguf.data_start();
        let cfg = NanbeigeConfig::from_gguf(&gguf)?;
        let tokenizer = NanbeigeTokenizer::from_gguf(&gguf)?;
        if tokenizer.vocab_size() != cfg.vocab_size {
            return Err(shape(
                "nanbeige load",
                format!(
                    "tokenizer vocab_size {} != model vocab_size {}",
                    tokenizer.vocab_size(),
                    cfg.vocab_size
                ),
            ));
        }

        if ctx_cap == 0 || ctx_cap > cfg.max_context_length {
            return Err(shape(
                "nanbeige load",
                format!("ctx_cap {ctx_cap} outside 1..={}", cfg.max_context_length),
            ));
        }

        let kernels = NanbeigeCudaKernels::load(ctx)?;

        let h = cfg.hidden_size;
        let qw = cfg.q_width();
        let kvw = cfg.kv_width();
        let ffn = cfg.ffn_size;
        let vocab = cfg.vocab_size;
        let total_layers = cfg.total_layers();

        // Pass 1: plan exact DeviceArena slabs for all weights + RoPE table.
        let mut plan = DeviceArenaPlan::new(ARENA_SLAB_BYTES);
        let mut total_planned_bytes = 0_usize;

        reserve_gguf_tensor(
            &mut plan,
            &mut total_planned_bytes,
            &gguf,
            "token_embd.weight",
        )?;
        plan.reserve_elems::<f32>(h)?;
        total_planned_bytes += h * 4;
        if !cfg.tie_word_embeddings {
            reserve_gguf_tensor(&mut plan, &mut total_planned_bytes, &gguf, "output.weight")?;
        }
        for i in 0..cfg.n_layers {
            plan.reserve_elems::<f32>(h)?;
            total_planned_bytes += h * 4;
            reserve_gguf_tensor(
                &mut plan,
                &mut total_planned_bytes,
                &gguf,
                &format!("blk.{i}.attn_q.weight"),
            )?;
            reserve_gguf_tensor(
                &mut plan,
                &mut total_planned_bytes,
                &gguf,
                &format!("blk.{i}.attn_k.weight"),
            )?;
            reserve_gguf_tensor(
                &mut plan,
                &mut total_planned_bytes,
                &gguf,
                &format!("blk.{i}.attn_v.weight"),
            )?;
            reserve_gguf_tensor(
                &mut plan,
                &mut total_planned_bytes,
                &gguf,
                &format!("blk.{i}.attn_output.weight"),
            )?;
            plan.reserve_elems::<f32>(h)?;
            total_planned_bytes += h * 4;
            reserve_gguf_tensor(
                &mut plan,
                &mut total_planned_bytes,
                &gguf,
                &format!("blk.{i}.ffn_gate.weight"),
            )?;
            reserve_gguf_tensor(
                &mut plan,
                &mut total_planned_bytes,
                &gguf,
                &format!("blk.{i}.ffn_up.weight"),
            )?;
            reserve_gguf_tensor(
                &mut plan,
                &mut total_planned_bytes,
                &gguf,
                &format!("blk.{i}.ffn_down.weight"),
            )?;
        }
        let inv_freq_bytes = precompute_inv_freq_f64(cfg.head_dim, cfg.rope_theta);
        plan.reserve(inv_freq_bytes.len())?;
        total_planned_bytes += inv_freq_bytes.len();

        let mut arena = plan.allocate(ctx)?;

        // Pass 2: stream tensors one by one into DeviceArena (peak host RAM = 1 tensor).
        let embd_host = GgmlQuantMatrix::read_gguf(&mut gguf, "token_embd.weight", vocab, h)?;
        let token_embd = DevQuantMatrix::upload(&mut arena, &embd_host)?;
        drop(embd_host);

        let out_norm_host = read_gguf_f32_vec(&mut gguf, "output_norm.weight", h)?;
        let output_norm = arena.upload(&out_norm_host)?;

        let output = if cfg.tie_word_embeddings {
            None
        } else {
            let head_host = GgmlQuantMatrix::read_gguf(&mut gguf, "output.weight", vocab, h)?;
            let dev = DevQuantMatrix::upload(&mut arena, &head_host)?;
            drop(head_host);
            Some(dev)
        };

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let an = read_gguf_f32_vec(&mut gguf, &format!("blk.{i}.attn_norm.weight"), h)?;
            let attn_norm = arena.upload(&an)?;

            let mq =
                GgmlQuantMatrix::read_gguf(&mut gguf, &format!("blk.{i}.attn_q.weight"), qw, h)?;
            let attn_q = DevQuantMatrix::upload(&mut arena, &mq)?;
            drop(mq);

            let mk =
                GgmlQuantMatrix::read_gguf(&mut gguf, &format!("blk.{i}.attn_k.weight"), kvw, h)?;
            let attn_k = DevQuantMatrix::upload(&mut arena, &mk)?;
            drop(mk);

            let mv =
                GgmlQuantMatrix::read_gguf(&mut gguf, &format!("blk.{i}.attn_v.weight"), kvw, h)?;
            let attn_v = DevQuantMatrix::upload(&mut arena, &mv)?;
            drop(mv);

            let mo = GgmlQuantMatrix::read_gguf(
                &mut gguf,
                &format!("blk.{i}.attn_output.weight"),
                h,
                qw,
            )?;
            let attn_output = DevQuantMatrix::upload(&mut arena, &mo)?;
            drop(mo);

            let fn_w = read_gguf_f32_vec(&mut gguf, &format!("blk.{i}.ffn_norm.weight"), h)?;
            let ffn_norm = arena.upload(&fn_w)?;

            let mg =
                GgmlQuantMatrix::read_gguf(&mut gguf, &format!("blk.{i}.ffn_gate.weight"), ffn, h)?;
            let ffn_gate = DevQuantMatrix::upload(&mut arena, &mg)?;
            drop(mg);

            let mu =
                GgmlQuantMatrix::read_gguf(&mut gguf, &format!("blk.{i}.ffn_up.weight"), ffn, h)?;
            let ffn_up = DevQuantMatrix::upload(&mut arena, &mu)?;
            drop(mu);

            let md =
                GgmlQuantMatrix::read_gguf(&mut gguf, &format!("blk.{i}.ffn_down.weight"), h, ffn)?;
            let ffn_down = DevQuantMatrix::upload(&mut arena, &md)?;
            drop(md);

            layers.push(NanbeigeCudaLayer {
                attn_norm,
                attn_q,
                attn_k,
                attn_v,
                attn_output,
                ffn_norm,
                ffn_gate,
                ffn_up,
                ffn_down,
            });
        }
        let inv_freq = arena.upload(&inv_freq_bytes)?;

        // KV cache across all `total_layers = n_layers * num_loops` logical layers.
        let kv_row_bytes = kv_quant.row_bytes(kvw).ok_or(Refusal::Size)?;
        let kv_one_bytes = total_layers
            .checked_mul(ctx_cap)
            .and_then(|v| v.checked_mul(kv_row_bytes))
            .ok_or(Refusal::Size)?;
        let k_cache = DeviceSlice::<u8>::scratch(ctx, kv_one_bytes)?;
        let v_cache = DeviceSlice::<u8>::scratch(ctx, kv_one_bytes)?;

        // Scratch arena for prefill/decode/verify activations.
        let mut splan = DeviceArenaPlan::new(ARENA_SLAB_BYTES);
        let n_chunks = vocab.div_ceil(VOCAB_CHUNK);
        let part_meta = cfg.n_heads * ATTN_MAX_PARTIALS_PER_HEAD;
        let part_o_len = part_meta * cfg.head_dim;
        splan.reserve_elems::<f32>(MAX_PREFILL_BATCH * h)?;
        splan.reserve_elems::<f32>(MAX_PREFILL_BATCH * h)?;
        splan.reserve_elems::<f32>(MAX_PREFILL_BATCH * qw)?;
        splan.reserve_elems::<f32>(MAX_PREFILL_BATCH * kvw)?;
        splan.reserve_elems::<f32>(MAX_PREFILL_BATCH * kvw)?;
        splan.reserve_elems::<f32>(MAX_PREFILL_BATCH * qw)?;
        splan.reserve_elems::<f32>(MAX_PREFILL_BATCH * h)?;
        splan.reserve_elems::<f32>(MAX_PREFILL_BATCH * ffn)?;
        splan.reserve_elems::<f32>(MAX_PREFILL_BATCH * ffn)?;
        splan.reserve_elems::<f32>(part_o_len)?;
        splan.reserve_elems::<f32>(part_meta)?;
        splan.reserve_elems::<f32>(part_meta)?;
        splan.reserve_elems::<f32>(MAX_VERIFY_BATCH * vocab)?;
        splan.reserve_elems::<f32>(MAX_VERIFY_BATCH * n_chunks)?;
        splan.reserve_elems::<u32>(MAX_VERIFY_BATCH * n_chunks)?;
        splan.reserve_elems::<u32>(MAX_PREFILL_BATCH)?;
        splan.reserve_elems::<u32>(1)?;
        splan.reserve_elems::<u32>(1)?;
        splan.reserve_elems::<u32>(MAX_VERIFY_BATCH)?;
        splan.reserve_elems::<f32>(h)?;
        let mut sarena = splan.allocate(ctx)?;

        let scratch = NanbeigeCudaScratch {
            hidden: sarena.scratch(MAX_PREFILL_BATCH * h)?,
            normed: sarena.scratch(MAX_PREFILL_BATCH * h)?,
            q: sarena.scratch(MAX_PREFILL_BATCH * qw)?,
            k: sarena.scratch(MAX_PREFILL_BATCH * kvw)?,
            v: sarena.scratch(MAX_PREFILL_BATCH * kvw)?,
            attn_out: sarena.scratch(MAX_PREFILL_BATCH * qw)?,
            proj_out: sarena.scratch(MAX_PREFILL_BATCH * h)?,
            gate: sarena.scratch(MAX_PREFILL_BATCH * ffn)?,
            up: sarena.scratch(MAX_PREFILL_BATCH * ffn)?,
            part_o: sarena.scratch(part_o_len)?,
            part_m: sarena.scratch(part_meta)?,
            part_l: sarena.scratch(part_meta)?,
            logits: sarena.scratch(MAX_VERIFY_BATCH * vocab)?,
            am_val: sarena.scratch(MAX_VERIFY_BATCH * n_chunks)?,
            am_idx: sarena.scratch(MAX_VERIFY_BATCH * n_chunks)?,
            d_toks: sarena.scratch(MAX_PREFILL_BATCH)?,
            d_pos: sarena.scratch(1)?,
            d_pos_next: sarena.scratch(1)?,
            d_out_toks: sarena.scratch(MAX_VERIFY_BATCH)?,
            early_hidden: sarena.scratch(h)?,
            taps: None,
        };

        let mut file = gguf.into_reader().into_inner();
        let fingerprint =
            verify_and_fingerprint_pinned_gguf(&mut file, data_start, &stamp, compute_fingerprint)?;

        let scratch_bytes = MAX_PREFILL_BATCH * (3 * h + 2 * qw + 2 * kvw + 2 * ffn) * 4
            + h * 4
            + (part_o_len + 2 * part_meta + MAX_VERIFY_BATCH * (vocab + 2 * n_chunks)) * 4;
        let vram_bytes = total_planned_bytes + 2 * kv_one_bytes + scratch_bytes;

        Ok(Self {
            ctx: ctx.clone(),
            kernels,
            cfg,
            tokenizer,
            fingerprint,
            ctx_cap,
            kv_quant,
            pos: 0,
            vram_bytes,
            token_embd,
            output_norm,
            output,
            layers,
            inv_freq,
            k_cache,
            v_cache,
            scratch,
            decode_graph: None,
            verify_graph: None,
            early_prime_graph: None,
            early_step_graph: None,
            early_loop_primed_pos: None,
            active_lora: None,
        })
    }

    /// Validated model configuration.
    #[must_use]
    pub const fn config(&self) -> &NanbeigeConfig {
        &self.cfg
    }

    /// Loaded SentencePiece tokenizer.
    #[must_use]
    pub const fn tokenizer(&self) -> &NanbeigeTokenizer {
        &self.tokenizer
    }

    /// Optional inode-pinned SHA-256 fingerprint of the opened GGUF file.
    #[must_use]
    pub const fn model_fingerprint(&self) -> Option<[u8; 32]> {
        self.fingerprint
    }

    /// Current KV sequence length (next write position).
    #[must_use]
    pub const fn pos(&self) -> usize {
        self.pos
    }

    /// Allocated context capacity in tokens.
    #[must_use]
    pub const fn ctx_cap(&self) -> usize {
        self.ctx_cap
    }

    /// Configured KV cache storage precision (`F16` or `Q8_0`).
    #[must_use]
    pub const fn kv_quant(&self) -> NanbeigeKvQuant {
        self.kv_quant
    }

    /// Approximate total GPU VRAM bytes allocated for weights, KV cache, and scratch.
    #[must_use]
    pub const fn vram_bytes(&self) -> usize {
        self.vram_bytes
    }

    /// Reference to the shared CUDA context.
    #[must_use]
    pub const fn context(&self) -> &Context {
        &self.ctx
    }

    /// Reference to the loaded PTX kernels.
    #[must_use]
    pub const fn kernels(&self) -> &NanbeigeCudaKernels {
        &self.kernels
    }

    /// Reference to the target's `token_embd` matrix (shared by DFlash2).
    #[must_use]
    pub const fn token_embd(&self) -> &DevQuantMatrix {
        &self.token_embd
    }

    /// Reference to the target's LM head matrix (shared by DFlash2).
    #[must_use]
    pub fn lm_head(&self) -> &DevQuantMatrix {
        self.output.as_ref().unwrap_or(&self.token_embd)
    }

    /// Reset KV sequence position to 0.
    pub fn reset(&mut self) {
        self.pos = 0;
        self.early_loop_primed_pos = None;
    }

    /// Truncate KV sequence position to `new_pos`.
    pub fn truncate(&mut self, new_pos: usize) {
        self.pos = self.pos.min(new_pos);
        self.early_loop_primed_pos = None;
    }

    /// Whether this model supports zero-weight pipelined early-loop
    /// self-speculation (`num_loops == 2` and 256-byte-aligned row slices).
    #[must_use]
    pub const fn supports_early_loop_spec(&self) -> bool {
        self.cfg.num_loops == 2
            && (self.cfg.hidden_size * 4).is_multiple_of(256)
            && (self.cfg.q_width() * 4).is_multiple_of(256)
            && (self.cfg.kv_width() * 4).is_multiple_of(256)
    }

    /// Whether a hot-swap LoRA adapter is currently bound to this engine.
    #[must_use]
    pub const fn has_active_lora(&self) -> bool {
        self.active_lora.is_some()
    }

    /// Content SHA-256 digest of the active LoRA adapter, if any.
    #[must_use]
    pub fn active_lora_digest(&self) -> Option<[u8; 32]> {
        self.active_lora.as_ref().map(|l| l.digest)
    }

    /// Detach, zeroize, and free any currently active hot-swap LoRA adapter,
    /// invalidating cached CUDA graphs so base weights execute unmodified.
    pub fn clear_active_lora(&mut self) {
        if self.active_lora.is_some() {
            self.decode_graph = None;
            self.verify_graph = None;
            self.early_prime_graph = None;
            self.early_step_graph = None;
            self.early_loop_primed_pos = None;
            self.active_lora = None;
        }
    }

    /// Validate and upload a hot-swap [`crate::lora::LoraAdapter`] onto CUDA VRAM
    /// (no-op if the same content digest is already active).
    ///
    /// Adapters target physical layers `0..n_layers` (`q_proj`, `k_proj`, `v_proj`,
    /// `o_proj`, `gate_proj`, `up_proj`, `down_proj`) and apply identically across
    /// every loop iteration, matching Hugging Face PEFT looped forward passes.
    ///
    /// # Errors
    /// Returns [`Refusal::Shape`] on out-of-range layer, unsupported target, or
    /// mismatched dimensions, or CUDA error on device upload failure.
    pub fn set_active_lora(&mut self, adapter: &crate::lora::LoraAdapter) -> Result<(), Refusal> {
        if self
            .active_lora
            .as_ref()
            .is_some_and(|cur| cur.digest == adapter.digest)
        {
            return Ok(());
        }
        let h = self.cfg.hidden_size;
        let qw = self.cfg.q_width();
        let kvw = self.cfg.kv_width();
        let ffn = self.cfg.ffn_size;

        // Validate every pair before uploading any GPU buffers so an invalid
        // adapter never allocates or leaves partial device weights.
        for pair in &adapter.pairs {
            if pair.layer >= self.cfg.n_layers {
                return Err(shape(
                    "nanbeige_cuda_lora",
                    format!(
                        "layer {} out of bounds (n_layers={})",
                        pair.layer, self.cfg.n_layers
                    ),
                ));
            }
            let (exp_in, exp_out) = match pair.target {
                crate::lora::LoraTarget::QProj => (h, qw),
                crate::lora::LoraTarget::KProj | crate::lora::LoraTarget::VProj => (h, kvw),
                crate::lora::LoraTarget::OProj => (qw, h),
                crate::lora::LoraTarget::GateProj | crate::lora::LoraTarget::UpProj => (h, ffn),
                crate::lora::LoraTarget::DownProj => (ffn, h),
                other => {
                    return Err(shape(
                        "nanbeige_cuda_lora",
                        format!("unsupported Nanbeige LoRA target {}", other.tag()),
                    ));
                }
            };
            if pair.in_dim != exp_in || pair.out_dim != exp_out {
                return Err(shape(
                    "nanbeige_cuda_lora",
                    format!(
                        "layer {} {} shape [{}x{}] != expected [{}x{}]",
                        pair.layer,
                        pair.target.tag(),
                        pair.in_dim,
                        pair.out_dim,
                        exp_in,
                        exp_out
                    ),
                ));
            }
        }
        let mut gpu_pairs = Vec::with_capacity(adapter.pairs.len());
        for pair in &adapter.pairs {
            let a_dev = DeviceSlice::upload(&self.ctx, &pair.a)?;
            let b_dev = DeviceSlice::upload(&self.ctx, &pair.b)?;
            gpu_pairs.push(NanbeigeCudaLoraPair {
                layer: pair.layer,
                target: pair.target,
                rank: pair.rank,
                in_dim: pair.in_dim,
                out_dim: pair.out_dim,
                scale: pair.scale,
                a: a_dev,
                b: b_dev,
            });
        }
        let scratch_h =
            DeviceSlice::scratch(&self.ctx, MAX_PREFILL_BATCH * crate::lora::MAX_LORA_RANK)?;
        self.decode_graph = None;
        self.verify_graph = None;
        self.early_prime_graph = None;
        self.early_step_graph = None;
        self.early_loop_primed_pos = None;
        self.active_lora = Some(NanbeigeCudaLora {
            digest: adapter.digest,
            pairs: gpu_pairs,
            scratch_h,
        });
        Ok(())
    }

    fn lora_has(&self, layer: usize, target: crate::lora::LoraTarget) -> bool {
        self.active_lora
            .as_ref()
            .is_some_and(|l| l.has(layer, target))
    }

    fn maybe_apply_lora(
        &self,
        stream: &Stream,
        layer: usize,
        target: crate::lora::LoraTarget,
        x: &Buffer,
        y: &Buffer,
        batch: usize,
    ) -> Result<(), Refusal> {
        let Some(ref lora) = self.active_lora else {
            return Ok(());
        };
        let Some(pair) = lora.find(layer, target) else {
            return Ok(());
        };
        self.kernels.lora_add_f32(
            stream,
            x,
            pair.a.buffer(),
            pair.b.buffer(),
            lora.scratch_h.buffer(),
            y,
            batch,
            pair.in_dim,
            pair.out_dim,
            pair.rank,
            pair.scale,
        )
    }

    fn ensure_taps_buf(&mut self, n_taps: usize) -> Result<(), Refusal> {
        let need = MAX_PREFILL_BATCH * n_taps * self.cfg.hidden_size;
        let ok = self.scratch.taps.as_ref().is_some_and(|b| b.len() >= need);
        if !ok {
            let buf = DeviceSlice::<f32>::scratch(&self.ctx, need)?;
            self.vram_bytes = self.vram_bytes.saturating_add(need * 4);
            self.scratch.taps = Some(buf);
            self.verify_graph = None;
        }
        Ok(())
    }

    fn encode_forward(
        &self,
        stream: &Stream,
        batch: usize,
        compute_logits: bool,
        logits_last_only: bool,
        tap_layers: &[usize],
    ) -> Result<(), Refusal> {
        let k = &self.kernels;
        let s = &self.scratch;
        let h = self.cfg.hidden_size;
        let ffn = self.cfg.ffn_size;
        let eps = self.cfg.rms_norm_eps;
        let n_splits = if batch <= MAX_VERIFY_BATCH {
            ATTN_SPLITS_DECODE
        } else {
            ATTN_SPLITS_PREFILL
        };

        k.embed_lookup(
            stream,
            &self.token_embd,
            s.d_toks.buffer(),
            s.hidden.buffer(),
            batch,
        )?;

        let total_layers = self.cfg.total_layers();
        for il in 0..total_layers {
            if !tap_layers.is_empty()
                && let Some(ref taps_buf) = s.taps
            {
                for (ti, &want_il) in tap_layers.iter().enumerate() {
                    if want_il == il {
                        k.copy_tap(
                            stream,
                            s.hidden.buffer(),
                            taps_buf.buffer(),
                            h,
                            batch,
                            tap_layers.len(),
                            ti,
                        )?;
                    }
                }
            }

            let phys = il % self.cfg.n_layers;
            let lw = &self.layers[phys];

            k.rmsnorm(
                stream,
                s.hidden.buffer(),
                lw.attn_norm.buffer(),
                s.normed.buffer(),
                h,
                batch,
                eps,
            )?;
            k.gemm(stream, &lw.attn_q, s.normed.buffer(), s.q.buffer(), batch)?;
            self.maybe_apply_lora(
                stream,
                phys,
                crate::lora::LoraTarget::QProj,
                s.normed.buffer(),
                s.q.buffer(),
                batch,
            )?;
            k.gemm(stream, &lw.attn_k, s.normed.buffer(), s.k.buffer(), batch)?;
            self.maybe_apply_lora(
                stream,
                phys,
                crate::lora::LoraTarget::KProj,
                s.normed.buffer(),
                s.k.buffer(),
                batch,
            )?;
            k.gemm(stream, &lw.attn_v, s.normed.buffer(), s.v.buffer(), batch)?;
            self.maybe_apply_lora(
                stream,
                phys,
                crate::lora::LoraTarget::VProj,
                s.normed.buffer(),
                s.v.buffer(),
                batch,
            )?;

            match self.kv_quant {
                NanbeigeKvQuant::F16 => {
                    k.rope_kv_norm(
                        stream,
                        s.q.buffer(),
                        s.k.buffer(),
                        s.v.buffer(),
                        self.k_cache.buffer(),
                        self.v_cache.buffer(),
                        self.inv_freq.buffer(),
                        s.d_pos.buffer(),
                        batch,
                        self.cfg.n_heads,
                        self.cfg.n_kv_heads,
                        self.cfg.head_dim,
                        il,
                        self.ctx_cap,
                    )?;
                    k.gqa_attn(
                        stream,
                        s.q.buffer(),
                        self.k_cache.buffer(),
                        self.v_cache.buffer(),
                        s.part_o.buffer(),
                        s.part_m.buffer(),
                        s.part_l.buffer(),
                        s.attn_out.buffer(),
                        s.d_pos.buffer(),
                        batch,
                        self.cfg.n_heads,
                        self.cfg.n_kv_heads,
                        self.cfg.head_dim,
                        il,
                        self.ctx_cap,
                        n_splits,
                        true,
                    )?;
                }
                NanbeigeKvQuant::Q8_0 => {
                    k.rope_kv_norm_q8_0(
                        stream,
                        s.q.buffer(),
                        s.k.buffer(),
                        s.v.buffer(),
                        self.k_cache.buffer(),
                        self.v_cache.buffer(),
                        self.inv_freq.buffer(),
                        s.d_pos.buffer(),
                        batch,
                        self.cfg.n_heads,
                        self.cfg.n_kv_heads,
                        self.cfg.head_dim,
                        il,
                        self.ctx_cap,
                    )?;
                    k.gqa_attn_q8_0(
                        stream,
                        s.q.buffer(),
                        self.k_cache.buffer(),
                        self.v_cache.buffer(),
                        s.part_o.buffer(),
                        s.part_m.buffer(),
                        s.part_l.buffer(),
                        s.attn_out.buffer(),
                        s.d_pos.buffer(),
                        batch,
                        self.cfg.n_heads,
                        self.cfg.n_kv_heads,
                        self.cfg.head_dim,
                        il,
                        self.ctx_cap,
                        n_splits,
                        true,
                    )?;
                }
            }

            k.gemm(
                stream,
                &lw.attn_output,
                s.attn_out.buffer(),
                s.proj_out.buffer(),
                batch,
            )?;
            self.maybe_apply_lora(
                stream,
                phys,
                crate::lora::LoraTarget::OProj,
                s.attn_out.buffer(),
                s.proj_out.buffer(),
                batch,
            )?;
            k.add_rmsnorm(
                stream,
                s.hidden.buffer(),
                s.proj_out.buffer(),
                lw.ffn_norm.buffer(),
                s.normed.buffer(),
                h,
                batch,
                eps,
            )?;

            let lora_gate_or_up = self.lora_has(phys, crate::lora::LoraTarget::GateProj)
                || self.lora_has(phys, crate::lora::LoraTarget::UpProj);
            if batch == 1
                && lw.ffn_gate.kind == GgmlQuantKind::Q4K
                && lw.ffn_up.kind == GgmlQuantKind::Q4K
                && !lora_gate_or_up
            {
                k.gemv_q4k_swiglu(
                    stream,
                    &lw.ffn_gate,
                    &lw.ffn_up,
                    s.normed.buffer(),
                    s.gate.buffer(),
                )?;
            } else {
                k.gemm(
                    stream,
                    &lw.ffn_gate,
                    s.normed.buffer(),
                    s.gate.buffer(),
                    batch,
                )?;
                self.maybe_apply_lora(
                    stream,
                    phys,
                    crate::lora::LoraTarget::GateProj,
                    s.normed.buffer(),
                    s.gate.buffer(),
                    batch,
                )?;
                k.gemm(stream, &lw.ffn_up, s.normed.buffer(), s.up.buffer(), batch)?;
                self.maybe_apply_lora(
                    stream,
                    phys,
                    crate::lora::LoraTarget::UpProj,
                    s.normed.buffer(),
                    s.up.buffer(),
                    batch,
                )?;
                k.swiglu(
                    stream,
                    s.gate.buffer(),
                    s.up.buffer(),
                    s.gate.buffer(),
                    batch * ffn,
                )?;
            }
            k.gemm(
                stream,
                &lw.ffn_down,
                s.gate.buffer(),
                s.proj_out.buffer(),
                batch,
            )?;
            self.maybe_apply_lora(
                stream,
                phys,
                crate::lora::LoraTarget::DownProj,
                s.gate.buffer(),
                s.proj_out.buffer(),
                batch,
            )?;

            if self.cfg.has_inter_loop_norm(il) {
                k.add_rmsnorm(
                    stream,
                    s.hidden.buffer(),
                    s.proj_out.buffer(),
                    self.output_norm.buffer(),
                    s.hidden.buffer(),
                    h,
                    batch,
                    eps,
                )?;
            } else {
                k.add(stream, s.hidden.buffer(), s.proj_out.buffer(), batch * h)?;
            }
        }

        if compute_logits {
            if logits_last_only && batch > 1 {
                let last_row = s.hidden.buffer().subslice((batch - 1) * h * 4, h * 4)?;
                k.rmsnorm(
                    stream,
                    &last_row,
                    self.output_norm.buffer(),
                    s.normed.buffer(),
                    h,
                    1,
                    eps,
                )?;
                k.gemm(
                    stream,
                    self.lm_head(),
                    s.normed.buffer(),
                    s.logits.buffer(),
                    1,
                )?;
                k.argmax(
                    stream,
                    s.logits.buffer(),
                    s.am_val.buffer(),
                    s.am_idx.buffer(),
                    s.d_out_toks.buffer(),
                    self.cfg.vocab_size,
                    1,
                )?;
            } else {
                k.rmsnorm(
                    stream,
                    s.hidden.buffer(),
                    self.output_norm.buffer(),
                    s.normed.buffer(),
                    h,
                    batch,
                    eps,
                )?;
                k.gemm(
                    stream,
                    self.lm_head(),
                    s.normed.buffer(),
                    s.logits.buffer(),
                    batch,
                )?;
                k.argmax(
                    stream,
                    s.logits.buffer(),
                    s.am_val.buffer(),
                    s.am_idx.buffer(),
                    s.d_out_toks.buffer(),
                    self.cfg.vocab_size,
                    batch,
                )?;
            }
        }
        Ok(())
    }

    /// Prefill `tokens` starting at `self.pos`, returning the greedy next token.
    pub fn prefill(&mut self, tokens: &[u32], stream: &Stream) -> Result<u32, Refusal> {
        self.prefill_inner(tokens, None, stream)
    }

    /// Prefill `tokens` AND simultaneously inject every position's target hidden
    /// taps into `drafter`'s DFlash2 context KV cache.
    pub fn prefill_with_dflash2(
        &mut self,
        tokens: &[u32],
        drafter: &mut DFlash2CudaDrafter,
        stream: &Stream,
    ) -> Result<u32, Refusal> {
        self.prefill_inner(tokens, Some(drafter), stream)
    }

    fn prefill_inner(
        &mut self,
        tokens: &[u32],
        mut drafter: Option<&mut DFlash2CudaDrafter>,
        stream: &Stream,
    ) -> Result<u32, Refusal> {
        if tokens.is_empty() {
            return Err(shape("nanbeige prefill", "empty token slice"));
        }
        self.early_loop_primed_pos = None;
        if self.pos + tokens.len() > self.ctx_cap {
            return Err(shape(
                "nanbeige prefill",
                format!(
                    "pos {} + {} exceeds ctx_cap {}",
                    self.pos,
                    tokens.len(),
                    self.ctx_cap
                ),
            ));
        }
        let tap_layers: Vec<usize> = match drafter.as_deref() {
            Some(d) => {
                self.ensure_taps_buf(d.cfg.target_layers.len())?;
                d.cfg.target_layers.clone()
            }
            None => Vec::new(),
        };

        let mut offset = 0_usize;
        while offset < tokens.len() {
            let chunk_len = (tokens.len() - offset).min(MAX_PREFILL_BATCH);
            let is_last = offset + chunk_len == tokens.len();
            let pos0 = self.pos;

            stream.synchronize()?;
            self.scratch
                .d_toks
                .buffer()
                .upload_words(0, &tokens[offset..offset + chunk_len])?;
            self.scratch
                .d_pos
                .buffer()
                .upload_words(0, &[u32_of(pos0)?])?;

            self.encode_forward(stream, chunk_len, is_last, true, &tap_layers)?;

            if let Some(d) = drafter.as_deref_mut()
                && let Some(ref taps_buf) = self.scratch.taps
            {
                d.inject_context(pos0, chunk_len, taps_buf.buffer(), &self.kernels, stream)?;
            }

            self.pos += chunk_len;
            offset += chunk_len;
        }

        let mut out_bytes = [0_u8; 4];
        self.scratch
            .d_out_toks
            .buffer()
            .download_on(stream, &mut out_bytes)?;
        Ok(u32::from_le_bytes(out_bytes))
    }

    /// Single-token decode step accelerated by a captured CUDA Graph (`B = 1`).
    pub fn step_decode(&mut self, token: u32, stream: &Stream) -> Result<u32, Refusal> {
        if self.pos >= self.ctx_cap {
            return Err(shape(
                "nanbeige decode",
                format!("pos {} reached ctx_cap {}", self.pos, self.ctx_cap),
            ));
        }
        self.early_loop_primed_pos = None;

        if self.decode_graph.is_none() {
            let exec = stream.capture(|s| self.encode_forward(s, 1, true, false, &[]))?;
            self.decode_graph = Some(exec);
        }

        stream.synchronize()?;
        self.scratch.d_toks.buffer().upload_words(0, &[token])?;
        self.scratch
            .d_pos
            .buffer()
            .upload_words(0, &[u32_of(self.pos)?])?;

        if let Some(ref exec) = self.decode_graph {
            exec.launch(stream)?;
        }

        let mut out_bytes = [0_u8; 4];
        self.scratch
            .d_out_toks
            .buffer()
            .download_on(stream, &mut out_bytes)?;
        self.pos += 1;
        Ok(u32::from_le_bytes(out_bytes))
    }

    fn encode_early_loop_prime(&self, stream: &Stream) -> Result<(), Refusal> {
        let k = &self.kernels;
        let s = &self.scratch;
        let h = self.cfg.hidden_size;
        let ffn = self.cfg.ffn_size;
        let eps = self.cfg.rms_norm_eps;
        let n_layers = self.cfg.n_layers;

        k.embed_lookup(
            stream,
            &self.token_embd,
            s.d_toks.buffer(),
            s.hidden.buffer(),
            1,
        )?;

        for il in 0..n_layers {
            let lw = &self.layers[il];
            k.rmsnorm(
                stream,
                s.hidden.buffer(),
                lw.attn_norm.buffer(),
                s.normed.buffer(),
                h,
                1,
                eps,
            )?;
            k.gemm(stream, &lw.attn_q, s.normed.buffer(), s.q.buffer(), 1)?;
            self.maybe_apply_lora(
                stream,
                il,
                crate::lora::LoraTarget::QProj,
                s.normed.buffer(),
                s.q.buffer(),
                1,
            )?;
            k.gemm(stream, &lw.attn_k, s.normed.buffer(), s.k.buffer(), 1)?;
            self.maybe_apply_lora(
                stream,
                il,
                crate::lora::LoraTarget::KProj,
                s.normed.buffer(),
                s.k.buffer(),
                1,
            )?;
            k.gemm(stream, &lw.attn_v, s.normed.buffer(), s.v.buffer(), 1)?;
            self.maybe_apply_lora(
                stream,
                il,
                crate::lora::LoraTarget::VProj,
                s.normed.buffer(),
                s.v.buffer(),
                1,
            )?;

            match self.kv_quant {
                NanbeigeKvQuant::F16 => {
                    k.rope_kv_norm(
                        stream,
                        s.q.buffer(),
                        s.k.buffer(),
                        s.v.buffer(),
                        self.k_cache.buffer(),
                        self.v_cache.buffer(),
                        self.inv_freq.buffer(),
                        s.d_pos.buffer(),
                        1,
                        self.cfg.n_heads,
                        self.cfg.n_kv_heads,
                        self.cfg.head_dim,
                        il,
                        self.ctx_cap,
                    )?;
                    k.gqa_attn(
                        stream,
                        s.q.buffer(),
                        self.k_cache.buffer(),
                        self.v_cache.buffer(),
                        s.part_o.buffer(),
                        s.part_m.buffer(),
                        s.part_l.buffer(),
                        s.attn_out.buffer(),
                        s.d_pos.buffer(),
                        1,
                        self.cfg.n_heads,
                        self.cfg.n_kv_heads,
                        self.cfg.head_dim,
                        il,
                        self.ctx_cap,
                        ATTN_SPLITS_DECODE,
                        true,
                    )?;
                }
                NanbeigeKvQuant::Q8_0 => {
                    k.rope_kv_norm_q8_0(
                        stream,
                        s.q.buffer(),
                        s.k.buffer(),
                        s.v.buffer(),
                        self.k_cache.buffer(),
                        self.v_cache.buffer(),
                        self.inv_freq.buffer(),
                        s.d_pos.buffer(),
                        1,
                        self.cfg.n_heads,
                        self.cfg.n_kv_heads,
                        self.cfg.head_dim,
                        il,
                        self.ctx_cap,
                    )?;
                    k.gqa_attn_q8_0(
                        stream,
                        s.q.buffer(),
                        self.k_cache.buffer(),
                        self.v_cache.buffer(),
                        s.part_o.buffer(),
                        s.part_m.buffer(),
                        s.part_l.buffer(),
                        s.attn_out.buffer(),
                        s.d_pos.buffer(),
                        1,
                        self.cfg.n_heads,
                        self.cfg.n_kv_heads,
                        self.cfg.head_dim,
                        il,
                        self.ctx_cap,
                        ATTN_SPLITS_DECODE,
                        true,
                    )?;
                }
            }

            k.gemm(
                stream,
                &lw.attn_output,
                s.attn_out.buffer(),
                s.proj_out.buffer(),
                1,
            )?;
            self.maybe_apply_lora(
                stream,
                il,
                crate::lora::LoraTarget::OProj,
                s.attn_out.buffer(),
                s.proj_out.buffer(),
                1,
            )?;
            k.add_rmsnorm(
                stream,
                s.hidden.buffer(),
                s.proj_out.buffer(),
                lw.ffn_norm.buffer(),
                s.normed.buffer(),
                h,
                1,
                eps,
            )?;

            let lora_gate_or_up = self.lora_has(il, crate::lora::LoraTarget::GateProj)
                || self.lora_has(il, crate::lora::LoraTarget::UpProj);
            if lw.ffn_gate.kind == GgmlQuantKind::Q4K
                && lw.ffn_up.kind == GgmlQuantKind::Q4K
                && !lora_gate_or_up
            {
                k.gemv_q4k_swiglu(
                    stream,
                    &lw.ffn_gate,
                    &lw.ffn_up,
                    s.normed.buffer(),
                    s.gate.buffer(),
                )?;
            } else {
                k.gemm(stream, &lw.ffn_gate, s.normed.buffer(), s.gate.buffer(), 1)?;
                self.maybe_apply_lora(
                    stream,
                    il,
                    crate::lora::LoraTarget::GateProj,
                    s.normed.buffer(),
                    s.gate.buffer(),
                    1,
                )?;
                k.gemm(stream, &lw.ffn_up, s.normed.buffer(), s.up.buffer(), 1)?;
                self.maybe_apply_lora(
                    stream,
                    il,
                    crate::lora::LoraTarget::UpProj,
                    s.normed.buffer(),
                    s.up.buffer(),
                    1,
                )?;
                k.swiglu(stream, s.gate.buffer(), s.up.buffer(), s.gate.buffer(), ffn)?;
            }
            k.gemm(
                stream,
                &lw.ffn_down,
                s.gate.buffer(),
                s.proj_out.buffer(),
                1,
            )?;
            self.maybe_apply_lora(
                stream,
                il,
                crate::lora::LoraTarget::DownProj,
                s.gate.buffer(),
                s.proj_out.buffer(),
                1,
            )?;
            if self.cfg.has_inter_loop_norm(il) {
                k.add_rmsnorm(
                    stream,
                    s.hidden.buffer(),
                    s.proj_out.buffer(),
                    self.output_norm.buffer(),
                    s.hidden.buffer(),
                    h,
                    1,
                    eps,
                )?;
            } else {
                k.add(stream, s.hidden.buffer(), s.proj_out.buffer(), h)?;
            }
        }

        // Persist Loop-0 hidden state for pipelined Loop-1 verification and
        // project early-loop logits for draft proposal.
        k.copy_tap(
            stream,
            s.hidden.buffer(),
            s.early_hidden.buffer(),
            h,
            1,
            1,
            0,
        )?;
        if self.cfg.has_inter_loop_norm(n_layers - 1) {
            k.gemm(
                stream,
                self.lm_head(),
                s.early_hidden.buffer(),
                s.logits.buffer(),
                1,
            )?;
        } else {
            k.rmsnorm(
                stream,
                s.early_hidden.buffer(),
                self.output_norm.buffer(),
                s.normed.buffer(),
                h,
                1,
                eps,
            )?;
            k.gemm(
                stream,
                self.lm_head(),
                s.normed.buffer(),
                s.logits.buffer(),
                1,
            )?;
        }
        k.argmax(
            stream,
            s.logits.buffer(),
            s.am_val.buffer(),
            s.am_idx.buffer(),
            s.d_out_toks.buffer(),
            self.cfg.vocab_size,
            1,
        )
    }

    fn encode_early_loop_step(&self, stream: &Stream) -> Result<(), Refusal> {
        let k = &self.kernels;
        let s = &self.scratch;
        let h = self.cfg.hidden_size;
        let qw = self.cfg.q_width();
        let kvw = self.cfg.kv_width();
        let ffn = self.cfg.ffn_size;
        let eps = self.cfg.rms_norm_eps;
        let n_layers = self.cfg.n_layers;

        let h_row0 = s.hidden.buffer().subslice(0, h * 4)?;
        let h_row1 = s.hidden.buffer().subslice(h * 4, h * 4)?;
        let n_row0 = s.normed.buffer().subslice(0, h * 4)?;
        let n_row1 = s.normed.buffer().subslice(h * 4, h * 4)?;
        let p_row0 = s.proj_out.buffer().subslice(0, h * 4)?;
        let p_row1 = s.proj_out.buffer().subslice(h * 4, h * 4)?;
        let q_row0 = s.q.buffer().subslice(0, qw * 4)?;
        let q_row1 = s.q.buffer().subslice(qw * 4, qw * 4)?;
        let k_row0 = s.k.buffer().subslice(0, kvw * 4)?;
        let k_row1 = s.k.buffer().subslice(kvw * 4, kvw * 4)?;
        let v_row0 = s.v.buffer().subslice(0, kvw * 4)?;
        let v_row1 = s.v.buffer().subslice(kvw * 4, kvw * 4)?;
        let ao_row0 = s.attn_out.buffer().subslice(0, qw * 4)?;
        let ao_row1 = s.attn_out.buffer().subslice(qw * 4, qw * 4)?;

        // Row 0 = primed Loop-0 output of `token t` (will execute Loop 1 at `pos0`).
        // Row 1 = embedding of `draft_tok` (will execute Loop 0 at `pos0 + 1`).
        k.copy_tap(stream, s.early_hidden.buffer(), &h_row0, h, 1, 1, 0)?;
        k.embed_lookup(stream, &self.token_embd, s.d_toks.buffer(), &h_row1, 1)?;

        for phys in 0..n_layers {
            let lw = &self.layers[phys];
            k.rmsnorm(
                stream,
                s.hidden.buffer(),
                lw.attn_norm.buffer(),
                s.normed.buffer(),
                h,
                2,
                eps,
            )?;
            k.gemm(stream, &lw.attn_q, s.normed.buffer(), s.q.buffer(), 2)?;
            self.maybe_apply_lora(
                stream,
                phys,
                crate::lora::LoraTarget::QProj,
                s.normed.buffer(),
                s.q.buffer(),
                2,
            )?;
            k.gemm(stream, &lw.attn_k, s.normed.buffer(), s.k.buffer(), 2)?;
            self.maybe_apply_lora(
                stream,
                phys,
                crate::lora::LoraTarget::KProj,
                s.normed.buffer(),
                s.k.buffer(),
                2,
            )?;
            k.gemm(stream, &lw.attn_v, s.normed.buffer(), s.v.buffer(), 2)?;
            self.maybe_apply_lora(
                stream,
                phys,
                crate::lora::LoraTarget::VProj,
                s.normed.buffer(),
                s.v.buffer(),
                2,
            )?;

            // Disjoint KV layer slots: Row 0 writes/reads Loop 1 (`n_layers + phys`)
            // at `pos0`; Row 1 writes/reads Loop 0 (`phys`) at `pos0 + 1`.
            match self.kv_quant {
                NanbeigeKvQuant::F16 => {
                    k.rope_kv_norm(
                        stream,
                        &q_row0,
                        &k_row0,
                        &v_row0,
                        self.k_cache.buffer(),
                        self.v_cache.buffer(),
                        self.inv_freq.buffer(),
                        s.d_pos.buffer(),
                        1,
                        self.cfg.n_heads,
                        self.cfg.n_kv_heads,
                        self.cfg.head_dim,
                        n_layers + phys,
                        self.ctx_cap,
                    )?;
                    k.gqa_attn(
                        stream,
                        &q_row0,
                        self.k_cache.buffer(),
                        self.v_cache.buffer(),
                        s.part_o.buffer(),
                        s.part_m.buffer(),
                        s.part_l.buffer(),
                        &ao_row0,
                        s.d_pos.buffer(),
                        1,
                        self.cfg.n_heads,
                        self.cfg.n_kv_heads,
                        self.cfg.head_dim,
                        n_layers + phys,
                        self.ctx_cap,
                        ATTN_SPLITS_DECODE,
                        true,
                    )?;
                    k.rope_kv_norm(
                        stream,
                        &q_row1,
                        &k_row1,
                        &v_row1,
                        self.k_cache.buffer(),
                        self.v_cache.buffer(),
                        self.inv_freq.buffer(),
                        s.d_pos_next.buffer(),
                        1,
                        self.cfg.n_heads,
                        self.cfg.n_kv_heads,
                        self.cfg.head_dim,
                        phys,
                        self.ctx_cap,
                    )?;
                    k.gqa_attn(
                        stream,
                        &q_row1,
                        self.k_cache.buffer(),
                        self.v_cache.buffer(),
                        s.part_o.buffer(),
                        s.part_m.buffer(),
                        s.part_l.buffer(),
                        &ao_row1,
                        s.d_pos_next.buffer(),
                        1,
                        self.cfg.n_heads,
                        self.cfg.n_kv_heads,
                        self.cfg.head_dim,
                        phys,
                        self.ctx_cap,
                        ATTN_SPLITS_DECODE,
                        true,
                    )?;
                }
                NanbeigeKvQuant::Q8_0 => {
                    k.rope_kv_norm_q8_0(
                        stream,
                        &q_row0,
                        &k_row0,
                        &v_row0,
                        self.k_cache.buffer(),
                        self.v_cache.buffer(),
                        self.inv_freq.buffer(),
                        s.d_pos.buffer(),
                        1,
                        self.cfg.n_heads,
                        self.cfg.n_kv_heads,
                        self.cfg.head_dim,
                        n_layers + phys,
                        self.ctx_cap,
                    )?;
                    k.gqa_attn_q8_0(
                        stream,
                        &q_row0,
                        self.k_cache.buffer(),
                        self.v_cache.buffer(),
                        s.part_o.buffer(),
                        s.part_m.buffer(),
                        s.part_l.buffer(),
                        &ao_row0,
                        s.d_pos.buffer(),
                        1,
                        self.cfg.n_heads,
                        self.cfg.n_kv_heads,
                        self.cfg.head_dim,
                        n_layers + phys,
                        self.ctx_cap,
                        ATTN_SPLITS_DECODE,
                        true,
                    )?;
                    k.rope_kv_norm_q8_0(
                        stream,
                        &q_row1,
                        &k_row1,
                        &v_row1,
                        self.k_cache.buffer(),
                        self.v_cache.buffer(),
                        self.inv_freq.buffer(),
                        s.d_pos_next.buffer(),
                        1,
                        self.cfg.n_heads,
                        self.cfg.n_kv_heads,
                        self.cfg.head_dim,
                        phys,
                        self.ctx_cap,
                    )?;
                    k.gqa_attn_q8_0(
                        stream,
                        &q_row1,
                        self.k_cache.buffer(),
                        self.v_cache.buffer(),
                        s.part_o.buffer(),
                        s.part_m.buffer(),
                        s.part_l.buffer(),
                        &ao_row1,
                        s.d_pos_next.buffer(),
                        1,
                        self.cfg.n_heads,
                        self.cfg.n_kv_heads,
                        self.cfg.head_dim,
                        phys,
                        self.ctx_cap,
                        ATTN_SPLITS_DECODE,
                        true,
                    )?;
                }
            }

            k.gemm(
                stream,
                &lw.attn_output,
                s.attn_out.buffer(),
                s.proj_out.buffer(),
                2,
            )?;
            self.maybe_apply_lora(
                stream,
                phys,
                crate::lora::LoraTarget::OProj,
                s.attn_out.buffer(),
                s.proj_out.buffer(),
                2,
            )?;
            k.add_rmsnorm(
                stream,
                s.hidden.buffer(),
                s.proj_out.buffer(),
                lw.ffn_norm.buffer(),
                s.normed.buffer(),
                h,
                2,
                eps,
            )?;

            k.gemm(stream, &lw.ffn_gate, s.normed.buffer(), s.gate.buffer(), 2)?;
            self.maybe_apply_lora(
                stream,
                phys,
                crate::lora::LoraTarget::GateProj,
                s.normed.buffer(),
                s.gate.buffer(),
                2,
            )?;
            k.gemm(stream, &lw.ffn_up, s.normed.buffer(), s.up.buffer(), 2)?;
            self.maybe_apply_lora(
                stream,
                phys,
                crate::lora::LoraTarget::UpProj,
                s.normed.buffer(),
                s.up.buffer(),
                2,
            )?;
            k.swiglu(
                stream,
                s.gate.buffer(),
                s.up.buffer(),
                s.gate.buffer(),
                2 * ffn,
            )?;
            k.gemm(
                stream,
                &lw.ffn_down,
                s.gate.buffer(),
                s.proj_out.buffer(),
                2,
            )?;
            self.maybe_apply_lora(
                stream,
                phys,
                crate::lora::LoraTarget::DownProj,
                s.gate.buffer(),
                s.proj_out.buffer(),
                2,
            )?;

            if phys + 1 == n_layers {
                // Row 0 finishes Loop 1 (final loop): residual add + final `output_norm`.
                k.add_rmsnorm(
                    stream,
                    &h_row0,
                    &p_row0,
                    self.output_norm.buffer(),
                    &n_row0,
                    h,
                    1,
                    eps,
                )?;
                // Row 1 finishes Loop 0: apply inter-loop norm if configured,
                // keep Loop-1 input in `early_hidden`, and stage `lm_head` input in `n_row1`.
                if self.cfg.has_inter_loop_norm(phys) {
                    k.add_rmsnorm(
                        stream,
                        &h_row1,
                        &p_row1,
                        self.output_norm.buffer(),
                        &h_row1,
                        h,
                        1,
                        eps,
                    )?;
                    k.copy_tap(stream, &h_row1, &n_row1, h, 1, 1, 0)?;
                } else {
                    k.add_rmsnorm(
                        stream,
                        &h_row1,
                        &p_row1,
                        self.output_norm.buffer(),
                        &n_row1,
                        h,
                        1,
                        eps,
                    )?;
                }
                k.copy_tap(stream, &h_row1, s.early_hidden.buffer(), h, 1, 1, 0)?;
            } else {
                k.add(stream, s.hidden.buffer(), s.proj_out.buffer(), 2 * h)?;
            }
        }

        // Single batched `B = 2` `lm_head` + `argmax` produces `[verified_tok, next_draft]`.
        k.gemm(
            stream,
            self.lm_head(),
            s.normed.buffer(),
            s.logits.buffer(),
            2,
        )?;
        k.argmax(
            stream,
            s.logits.buffer(),
            s.am_val.buffer(),
            s.am_idx.buffer(),
            s.d_out_toks.buffer(),
            self.cfg.vocab_size,
            2,
        )
    }

    /// Prime zero-weight pipelined early-loop self-speculation (`arXiv:2612.25599`):
    /// runs Loop 0 for `token` at `self.pos` (without advancing `self.pos`),
    /// caches the inter-loop hidden state, and returns the Loop-0 greedy draft token.
    pub fn early_loop_prime(&mut self, token: u32, stream: &Stream) -> Result<u32, Refusal> {
        if !self.supports_early_loop_spec() {
            return Err(shape(
                "nanbeige early_loop_prime",
                "model does not support 2-loop early-loop self-speculation",
            ));
        }
        if self.pos >= self.ctx_cap {
            return Err(shape(
                "nanbeige early_loop_prime",
                format!("pos {} reached ctx_cap {}", self.pos, self.ctx_cap),
            ));
        }
        if self.early_prime_graph.is_none() {
            let exec = stream.capture(|s| self.encode_early_loop_prime(s))?;
            self.early_prime_graph = Some(exec);
        }
        stream.synchronize()?;
        self.scratch.d_toks.buffer().upload_words(0, &[token])?;
        self.scratch
            .d_pos
            .buffer()
            .upload_words(0, &[u32_of(self.pos)?])?;
        if let Some(ref exec) = self.early_prime_graph {
            exec.launch(stream)?;
        }
        let mut out_bytes = [0_u8; 4];
        self.scratch
            .d_out_toks
            .buffer()
            .subslice(0, 4)?
            .download_on(stream, &mut out_bytes)?;
        self.early_loop_primed_pos = Some(self.pos);
        Ok(u32::from_le_bytes(out_bytes))
    }

    /// Execute one zero-weight pipelined dual-loop (`B = 2`) step verifying
    /// the primed token in Loop 1 at `self.pos` while simultaneously running
    /// Loop 0 for `draft_token` at `self.pos + 1` in a single weight pass.
    ///
    /// Advances `self.pos += 1` and returns `(verified_token, next_draft_token, accepted)`.
    /// On acceptance (`accepted == true`), the engine stays primed for `self.pos`
    /// so the next call requires zero re-priming; on mismatch, callers must call
    /// [`Self::early_loop_prime`] before the next step.
    pub fn early_loop_step(
        &mut self,
        draft_token: u32,
        stream: &Stream,
    ) -> Result<(u32, u32, bool), Refusal> {
        if !self.supports_early_loop_spec() {
            return Err(shape(
                "nanbeige early_loop_step",
                "model does not support 2-loop early-loop self-speculation",
            ));
        }
        if self.early_loop_primed_pos != Some(self.pos) {
            return Err(shape(
                "nanbeige early_loop_step",
                "early-loop self-speculation is not primed for current pos",
            ));
        }
        if self.pos + 2 > self.ctx_cap {
            return Err(shape(
                "nanbeige early_loop_step",
                format!("pos {} + 2 exceeds ctx_cap {}", self.pos, self.ctx_cap),
            ));
        }
        // Clear before launch so any driver/graph failure never leaves a stale primed marker.
        self.early_loop_primed_pos = None;
        if self.early_step_graph.is_none() {
            let exec = stream.capture(|s| self.encode_early_loop_step(s))?;
            self.early_step_graph = Some(exec);
        }
        stream.synchronize()?;
        self.scratch
            .d_toks
            .buffer()
            .upload_words(0, &[draft_token])?;
        self.scratch
            .d_pos
            .buffer()
            .upload_words(0, &[u32_of(self.pos)?])?;
        self.scratch
            .d_pos_next
            .buffer()
            .upload_words(0, &[u32_of(self.pos + 1)?])?;
        if let Some(ref exec) = self.early_step_graph {
            exec.launch(stream)?;
        }
        let mut out_bytes = [0_u8; 8];
        self.scratch
            .d_out_toks
            .buffer()
            .subslice(0, 8)?
            .download_on(stream, &mut out_bytes)?;
        let verified = u32::from_le_bytes([out_bytes[0], out_bytes[1], out_bytes[2], out_bytes[3]]);
        let next_draft =
            u32::from_le_bytes([out_bytes[4], out_bytes[5], out_bytes[6], out_bytes[7]]);
        self.pos += 1;
        let accepted = verified == draft_token;
        self.early_loop_primed_pos = accepted.then_some(self.pos);
        Ok((verified, next_draft, accepted))
    }

    /// Download the last computed FP32 logit row `[vocab_size]`.
    pub fn read_last_logits(&self, stream: &Stream) -> Result<Vec<f32>, Refusal> {
        let mut raw = vec![0_u8; self.cfg.vocab_size * 4];
        self.scratch.logits.buffer().download_on(stream, &mut raw)?;
        Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    /// Download `rows` FP32 logit rows `[rows * vocab_size]` after a batched verify.
    pub fn read_batch_logits(&self, rows: usize, stream: &Stream) -> Result<Vec<f32>, Refusal> {
        if rows == 0 || rows > MAX_VERIFY_BATCH {
            return Err(shape("nanbeige logits", format!("invalid rows {rows}")));
        }
        let mut raw = vec![0_u8; rows * self.cfg.vocab_size * 4];
        self.scratch.logits.buffer().download_on(stream, &mut raw)?;
        Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    /// Run one fixed-batch target verification pass (`B = tokens.len() <= MAX_VERIFY_BATCH`)
    /// with CUDA Graph capture + target feature taps.
    pub fn verify_batch_with_taps(
        &mut self,
        tokens: &[u32],
        tap_layers: &[usize],
        stream: &Stream,
    ) -> Result<Vec<u32>, Refusal> {
        let b = tokens.len();
        if b == 0 || b > MAX_VERIFY_BATCH {
            return Err(shape("nanbeige verify", format!("invalid batch {b}")));
        }
        if self.pos + b > self.ctx_cap {
            return Err(shape(
                "nanbeige verify",
                format!("pos {} + {b} exceeds ctx_cap {}", self.pos, self.ctx_cap),
            ));
        }
        self.early_loop_primed_pos = None;
        self.ensure_taps_buf(tap_layers.len())?;

        let graph_matches = self
            .verify_graph
            .as_ref()
            .is_some_and(|(gb, gt, _)| *gb == b && gt.as_slice() == tap_layers);
        if !graph_matches {
            let exec = stream.capture(|s| self.encode_forward(s, b, true, false, tap_layers))?;
            self.verify_graph = Some((b, tap_layers.to_vec(), exec));
        }

        stream.synchronize()?;
        self.scratch.d_toks.buffer().upload_words(0, tokens)?;
        self.scratch
            .d_pos
            .buffer()
            .upload_words(0, &[u32_of(self.pos)?])?;

        if let Some((_, _, ref exec)) = self.verify_graph {
            exec.launch(stream)?;
        }

        let mut out_bytes = vec![0_u8; b * 4];
        self.scratch
            .d_out_toks
            .buffer()
            .download_on(stream, &mut out_bytes)?;
        self.pos += b;
        Ok(out_bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    /// Execute one full lossless greedy **`DFlash2`** speculative decode round.
    pub fn step_dflash2_greedy(
        &mut self,
        anchor_token: u32,
        drafter: &mut DFlash2CudaDrafter,
        stream: &Stream,
    ) -> Result<(Vec<u32>, usize, usize), Refusal> {
        let bs = drafter.cfg.block_size;
        let max_avail = self.ctx_cap.saturating_sub(self.pos);
        if max_avail < bs || self.pos + bs > drafter.ctx_cap {
            let next = self.step_decode(anchor_token, stream)?;
            return Ok((vec![next], 0, 0));
        }

        let pos0 = self.pos;
        let drafted = drafter.draft_block(anchor_token, pos0, self, stream)?;
        let n_draft = drafted.len();

        let mut verify_toks = Vec::with_capacity(1 + n_draft);
        verify_toks.push(anchor_token);
        verify_toks.extend_from_slice(&drafted);

        let tap_layers = drafter.cfg.target_layers.clone();
        let target_next = self.verify_batch_with_taps(&verify_toks, &tap_layers, stream)?;

        let mut emitted = Vec::with_capacity(1 + n_draft);
        let mut accepted = 0_usize;
        for i in 0..n_draft {
            let pred = target_next[i];
            emitted.push(pred);
            if pred == drafted[i] {
                accepted += 1;
            } else {
                break;
            }
        }
        if accepted == n_draft {
            emitted.push(target_next[n_draft]);
        }

        let committed = 1 + accepted;
        self.pos = pos0 + committed;

        if let Some(ref taps_buf) = self.scratch.taps {
            drafter.inject_context(pos0, committed, taps_buf.buffer(), &self.kernels, stream)?;
        }

        Ok((emitted, n_draft, accepted))
    }

    /// Execute one full lossless sampled **`DFlash2`** speculative decode round
    /// using exact full-vocabulary `f64` Leviathan/Chen rejection sampling.
    pub fn step_dflash2_sampled(
        &mut self,
        anchor_token: u32,
        drafter: &mut DFlash2CudaDrafter,
        sampler: &crate::sampling::Sampler,
        history: &crate::sampling::History,
        stream: &Stream,
    ) -> Result<(Vec<u32>, usize, usize), Refusal> {
        let bs = drafter.cfg.block_size;
        let max_avail = self.ctx_cap.saturating_sub(self.pos);
        if max_avail < bs || self.pos + bs > drafter.ctx_cap {
            let _ = self.step_decode(anchor_token, stream)?;
            let logits = self.read_last_logits(stream)?;
            let scores = history.penalize(sampler, &logits);
            let next = sampler.pick_scores(&scores, self.pos as u64);
            return Ok((vec![next], 0, 0));
        }

        let pos0 = self.pos;
        let proposals = drafter.draft_block_sampled(anchor_token, pos0, self, sampler, stream)?;
        let n_draft = proposals.len();

        let mut verify_toks = Vec::with_capacity(1 + n_draft);
        verify_toks.push(anchor_token);
        for p in &proposals {
            verify_toks.push(p.token);
        }

        let tap_layers = drafter.cfg.target_layers.clone();
        let _ = self.verify_batch_with_taps(&verify_toks, &tap_layers, stream)?;
        let verify_logits = self.read_batch_logits(verify_toks.len(), stream)?;
        let vocab = self.cfg.vocab_size;

        let mut hist = history.clone();
        let mut emitted = Vec::with_capacity(1 + n_draft);
        let mut accepted = 0_usize;
        for (i, prop) in proposals.iter().enumerate() {
            let row = &verify_logits[i * vocab..(i + 1) * vocab];
            let scores = hist.penalize(sampler, row);
            let (tok, ok) = sampler.verify_speculative_scores(
                &scores,
                prop.token,
                (&prop.probs, &prop.cand_ids),
                (pos0 + 1 + i) as u64,
            );
            emitted.push(tok);
            hist.push(tok);
            if ok {
                accepted += 1;
            } else {
                break;
            }
        }
        if accepted == n_draft {
            let bonus_row = &verify_logits[n_draft * vocab..(n_draft + 1) * vocab];
            let scores = hist.penalize(sampler, bonus_row);
            let bonus = sampler.pick_scores(&scores, (pos0 + 1 + n_draft) as u64);
            emitted.push(bonus);
        }

        let committed = 1 + accepted;
        self.pos = pos0 + committed;

        if let Some(ref taps_buf) = self.scratch.taps {
            drafter.inject_context(pos0, committed, taps_buf.buffer(), &self.kernels, stream)?;
        }

        Ok((emitted, n_draft, accepted))
    }

    /// Export all `total_layers` KV cache slices for positions `0..self.pos`.
    pub fn export_kv_snapshot(&self, stream: &Stream) -> Result<NanbeigeKvSnapshot, Refusal> {
        let total_layers = self.cfg.total_layers();
        let kvw = self.cfg.kv_width();
        let row_bytes = self.kv_quant.row_bytes(kvw).ok_or(Refusal::Size)?;
        let seq_len = self.pos;
        let layer_bytes = seq_len.checked_mul(row_bytes).ok_or(Refusal::Size)?;
        let cap_layer_bytes = self.ctx_cap.checked_mul(row_bytes).ok_or(Refusal::Size)?;
        let mut k_bytes = vec![0_u8; total_layers * layer_bytes];
        let mut v_bytes = vec![0_u8; total_layers * layer_bytes];
        if seq_len > 0 {
            stream.synchronize()?;
            for il in 0..total_layers {
                let src_off = il * cap_layer_bytes;
                let dst_off = il * layer_bytes;
                let k_sub = self.k_cache.buffer().subslice(src_off, layer_bytes)?;
                let v_sub = self.v_cache.buffer().subslice(src_off, layer_bytes)?;
                k_sub.download(&mut k_bytes[dst_off..dst_off + layer_bytes])?;
                v_sub.download(&mut v_bytes[dst_off..dst_off + layer_bytes])?;
            }
        }
        Ok(NanbeigeKvSnapshot {
            seq_len,
            total_layers,
            kv_width: kvw,
            kv_quant: self.kv_quant,
            k_bytes,
            v_bytes,
        })
    }

    /// Restore an exact KV snapshot across all `total_layers` logical layers.
    pub fn import_kv_snapshot(
        &mut self,
        snap: &NanbeigeKvSnapshot,
        stream: &Stream,
    ) -> Result<(), Refusal> {
        self.import_kv_snapshot_prefix(snap, snap.seq_len, stream)
    }

    /// Restore the first `copy_len <= snap.seq_len` positions of a KV snapshot
    /// across all `total_layers` logical layers (rejecting any `kv_quant` mismatch).
    pub fn import_kv_snapshot_prefix(
        &mut self,
        snap: &NanbeigeKvSnapshot,
        copy_len: usize,
        stream: &Stream,
    ) -> Result<(), Refusal> {
        let total_layers = self.cfg.total_layers();
        let kvw = self.cfg.kv_width();
        if snap.kv_quant != self.kv_quant {
            return Err(shape(
                "nanbeige snapshot",
                format!(
                    "snapshot kv_quant {} != engine kv_quant {}",
                    snap.kv_quant.as_str(),
                    self.kv_quant.as_str()
                ),
            ));
        }
        if snap.total_layers != total_layers || snap.kv_width != kvw {
            return Err(shape(
                "nanbeige snapshot",
                format!(
                    "snapshot ({}x{}) != engine ({total_layers}x{kvw})",
                    snap.total_layers, snap.kv_width
                ),
            ));
        }
        if copy_len > snap.seq_len || copy_len > self.ctx_cap {
            return Err(shape(
                "nanbeige snapshot",
                format!(
                    "copy_len {copy_len} exceeds snapshot {} or ctx_cap {}",
                    snap.seq_len, self.ctx_cap
                ),
            ));
        }
        let row_bytes = self.kv_quant.row_bytes(kvw).ok_or(Refusal::Size)?;
        let layer_bytes = snap.seq_len.checked_mul(row_bytes).ok_or(Refusal::Size)?;
        let copy_bytes = copy_len.checked_mul(row_bytes).ok_or(Refusal::Size)?;
        let expected_bytes = total_layers.checked_mul(layer_bytes).ok_or(Refusal::Size)?;
        if snap.k_bytes.len() != expected_bytes || snap.v_bytes.len() != expected_bytes {
            return Err(shape("nanbeige snapshot", "truncated K/V snapshot buffers"));
        }
        let cap_layer_bytes = self.ctx_cap.checked_mul(row_bytes).ok_or(Refusal::Size)?;
        if copy_bytes > 0 {
            stream.synchronize()?;
            for il in 0..total_layers {
                let dst_off = il * cap_layer_bytes;
                let src_off = il * layer_bytes;
                let k_sub = self.k_cache.buffer().subslice(dst_off, copy_bytes)?;
                let v_sub = self.v_cache.buffer().subslice(dst_off, copy_bytes)?;
                k_sub.upload(&snap.k_bytes[src_off..src_off + copy_bytes])?;
                v_sub.upload(&snap.v_bytes[src_off..src_off + copy_bytes])?;
            }
        }
        self.pos = copy_len;
        self.early_loop_primed_pos = None;
        Ok(())
    }
}

#[derive(Debug)]
struct DFlash2CudaLayer {
    attn_norm: DeviceSlice<f32>,
    attn_conv_base: DeviceSlice<f32>,
    attn_conv_proj: DevQuantMatrix,
    attn_q_norm: DeviceSlice<f32>,
    attn_k_norm: DeviceSlice<f32>,
    attn_q: DevQuantMatrix,
    attn_k: DevQuantMatrix,
    attn_v: DevQuantMatrix,
    attn_output: DevQuantMatrix,
    ffn_norm: DeviceSlice<f32>,
    ffn_conv_base: DeviceSlice<f32>,
    ffn_conv_proj: DevQuantMatrix,
    ffn_gate: DevQuantMatrix,
    ffn_up: DevQuantMatrix,
    ffn_down: DevQuantMatrix,
}

#[derive(Debug)]
struct DFlash2CudaScratch {
    inp_g: DeviceSlice<f32>,
    inj_k: DeviceSlice<f32>,
    inj_v: DeviceSlice<f32>,
    hidden: DeviceSlice<f32>,
    normed: DeviceSlice<f32>,
    conv_dyn: DeviceSlice<f32>,
    conv_tmp: DeviceSlice<f32>,
    q: DeviceSlice<f32>,
    k: DeviceSlice<f32>,
    v: DeviceSlice<f32>,
    attn_out: DeviceSlice<f32>,
    proj_out: DeviceSlice<f32>,
    gate: DeviceSlice<f32>,
    up: DeviceSlice<f32>,
    part_o: DeviceSlice<f32>,
    part_m: DeviceSlice<f32>,
    part_l: DeviceSlice<f32>,
    logits: DeviceSlice<f32>,
    tk_tmp_val: DeviceSlice<f32>,
    tk_tmp_idx: DeviceSlice<u32>,
    tk_out_val: DeviceSlice<f32>,
    tk_out_idx: DeviceSlice<u32>,
    sel_gate: DeviceSlice<f32>,
    d_toks: DeviceSlice<u32>,
    d_pos: DeviceSlice<u32>,
}

/// Official **`DFlash2`** GGUF block-diffusion speculative drafter on NVIDIA CUDA.
#[derive(Debug)]
pub struct DFlash2CudaDrafter {
    cfg: DFlash2GgufConfig,
    ctx_cap: usize,
    vram_bytes: usize,
    fc: DevQuantMatrix,
    enc_output_norm: DeviceSlice<f32>,
    output_norm: DeviceSlice<f32>,
    tok_norm: Option<DeviceSlice<f32>>,
    layers: Vec<DFlash2CudaLayer>,
    selector_hidden: DevQuantMatrix,
    selector_predecessor: GgmlQuantMatrix,
    selector_successor: GgmlQuantMatrix,
    inv_freq: DeviceSlice<u8>,
    k_cache: DeviceSlice<u8>,
    v_cache: DeviceSlice<u8>,
    scratch: DFlash2CudaScratch,
    draft_graph: Option<GraphExec>,
}

impl DFlash2CudaDrafter {
    /// Load a `DFlash2` GGUF drafter compatible with `target_cfg`.
    pub fn load(
        ctx: &Context,
        gguf_path: &Path,
        target_cfg: &NanbeigeConfig,
        ctx_cap: usize,
    ) -> Result<Self, Refusal> {
        let (mut gguf, stamp) = open_pinned_gguf(gguf_path)?;
        let data_start = gguf.data_start();
        let cfg = DFlash2GgufConfig::from_gguf(&gguf)?;
        cfg.check_compatible(target_cfg)?;
        if cfg.block_size > MAX_VERIFY_BATCH {
            return Err(shape(
                "dflash2 cuda load",
                format!(
                    "drafter block_size {} exceeds CUDA MAX_VERIFY_BATCH {MAX_VERIFY_BATCH}",
                    cfg.block_size
                ),
            ));
        }
        if cfg.selector_top_k > 16 {
            return Err(shape(
                "dflash2 cuda load",
                format!(
                    "drafter selector_top_k {} exceeds CUDA topk16 ceiling 16",
                    cfg.selector_top_k
                ),
            ));
        }

        let draft_cap = ctx_cap.checked_add(cfg.block_size).ok_or(Refusal::Size)?;
        let h = cfg.hidden_size;
        let qw = cfg.q_width();
        let kvw = cfg.kv_width();
        let ffn = cfg.ffn_size;
        let bs = cfg.block_size;
        let n_slots = bs - 1;
        let vocab = target_cfg.vocab_size;
        let conv_proj_w = cfg.conv_proj_width();
        let conv_base_n = 2 * cfg.conv_kernel_size * h;

        let mut plan = DeviceArenaPlan::new(ARENA_SLAB_BYTES);
        let mut total_planned_bytes = 0_usize;

        reserve_gguf_tensor(&mut plan, &mut total_planned_bytes, &gguf, "fc.weight")?;
        plan.reserve_elems::<f32>(h)?;
        plan.reserve_elems::<f32>(h)?;
        total_planned_bytes += 2 * h * 4;
        let has_tok_norm = gguf.tensor("token_embd_norm.weight").is_ok();
        if has_tok_norm {
            plan.reserve_elems::<f32>(h)?;
            total_planned_bytes += h * 4;
        }
        for i in 0..cfg.n_layers {
            plan.reserve_elems::<f32>(h)?;
            plan.reserve_elems::<f32>(conv_base_n)?;
            reserve_gguf_tensor(
                &mut plan,
                &mut total_planned_bytes,
                &gguf,
                &format!("blk.{i}.attn_conv_proj.weight"),
            )?;
            plan.reserve_elems::<f32>(cfg.head_dim)?;
            plan.reserve_elems::<f32>(cfg.head_dim)?;
            reserve_gguf_tensor(
                &mut plan,
                &mut total_planned_bytes,
                &gguf,
                &format!("blk.{i}.attn_q.weight"),
            )?;
            reserve_gguf_tensor(
                &mut plan,
                &mut total_planned_bytes,
                &gguf,
                &format!("blk.{i}.attn_k.weight"),
            )?;
            reserve_gguf_tensor(
                &mut plan,
                &mut total_planned_bytes,
                &gguf,
                &format!("blk.{i}.attn_v.weight"),
            )?;
            reserve_gguf_tensor(
                &mut plan,
                &mut total_planned_bytes,
                &gguf,
                &format!("blk.{i}.attn_output.weight"),
            )?;
            plan.reserve_elems::<f32>(h)?;
            plan.reserve_elems::<f32>(conv_base_n)?;
            reserve_gguf_tensor(
                &mut plan,
                &mut total_planned_bytes,
                &gguf,
                &format!("blk.{i}.ffn_conv_proj.weight"),
            )?;
            reserve_gguf_tensor(
                &mut plan,
                &mut total_planned_bytes,
                &gguf,
                &format!("blk.{i}.ffn_gate.weight"),
            )?;
            reserve_gguf_tensor(
                &mut plan,
                &mut total_planned_bytes,
                &gguf,
                &format!("blk.{i}.ffn_up.weight"),
            )?;
            reserve_gguf_tensor(
                &mut plan,
                &mut total_planned_bytes,
                &gguf,
                &format!("blk.{i}.ffn_down.weight"),
            )?;
            total_planned_bytes += (2 * h + 2 * conv_base_n + 2 * cfg.head_dim) * 4;
        }
        reserve_gguf_tensor(
            &mut plan,
            &mut total_planned_bytes,
            &gguf,
            "selector_hidden.weight",
        )?;
        let inv_freq_bytes = precompute_inv_freq_f64(cfg.head_dim, cfg.rope_theta);
        plan.reserve(inv_freq_bytes.len())?;
        total_planned_bytes += inv_freq_bytes.len();

        let mut arena = plan.allocate(ctx)?;

        let fc_h = GgmlQuantMatrix::read_gguf(&mut gguf, "fc.weight", h, cfg.fc_in_width())?;
        let fc = DevQuantMatrix::upload(&mut arena, &fc_h)?;
        drop(fc_h);
        let enc_output_norm =
            arena.upload(&read_gguf_f32_vec(&mut gguf, "enc.output_norm.weight", h)?)?;
        let output_norm = arena.upload(&read_gguf_f32_vec(&mut gguf, "output_norm.weight", h)?)?;
        let tok_norm = if has_tok_norm {
            Some(arena.upload(&read_gguf_f32_vec(&mut gguf, "token_embd_norm.weight", h)?)?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let attn_norm = arena.upload(&read_gguf_f32_vec(
                &mut gguf,
                &format!("blk.{i}.attn_norm.weight"),
                h,
            )?)?;
            let attn_conv_base = arena.upload(&read_gguf_f32_vec(
                &mut gguf,
                &format!("blk.{i}.attn_conv_base"),
                conv_base_n,
            )?)?;
            let acp = GgmlQuantMatrix::read_gguf(
                &mut gguf,
                &format!("blk.{i}.attn_conv_proj.weight"),
                conv_proj_w,
                h,
            )?;
            let attn_conv_proj = DevQuantMatrix::upload(&mut arena, &acp)?;
            drop(acp);

            let attn_q_norm = arena.upload(&read_gguf_f32_vec(
                &mut gguf,
                &format!("blk.{i}.attn_q_norm.weight"),
                cfg.head_dim,
            )?)?;
            let attn_k_norm = arena.upload(&read_gguf_f32_vec(
                &mut gguf,
                &format!("blk.{i}.attn_k_norm.weight"),
                cfg.head_dim,
            )?)?;

            let mq =
                GgmlQuantMatrix::read_gguf(&mut gguf, &format!("blk.{i}.attn_q.weight"), qw, h)?;
            let attn_q = DevQuantMatrix::upload(&mut arena, &mq)?;
            drop(mq);
            let mk =
                GgmlQuantMatrix::read_gguf(&mut gguf, &format!("blk.{i}.attn_k.weight"), kvw, h)?;
            let attn_k = DevQuantMatrix::upload(&mut arena, &mk)?;
            drop(mk);
            let mv =
                GgmlQuantMatrix::read_gguf(&mut gguf, &format!("blk.{i}.attn_v.weight"), kvw, h)?;
            let attn_v = DevQuantMatrix::upload(&mut arena, &mv)?;
            drop(mv);
            let mo = GgmlQuantMatrix::read_gguf(
                &mut gguf,
                &format!("blk.{i}.attn_output.weight"),
                h,
                qw,
            )?;
            let attn_output = DevQuantMatrix::upload(&mut arena, &mo)?;
            drop(mo);

            let ffn_norm = arena.upload(&read_gguf_f32_vec(
                &mut gguf,
                &format!("blk.{i}.ffn_norm.weight"),
                h,
            )?)?;
            let ffn_conv_base = arena.upload(&read_gguf_f32_vec(
                &mut gguf,
                &format!("blk.{i}.ffn_conv_base"),
                conv_base_n,
            )?)?;
            let fcp = GgmlQuantMatrix::read_gguf(
                &mut gguf,
                &format!("blk.{i}.ffn_conv_proj.weight"),
                conv_proj_w,
                h,
            )?;
            let ffn_conv_proj = DevQuantMatrix::upload(&mut arena, &fcp)?;
            drop(fcp);

            let mg =
                GgmlQuantMatrix::read_gguf(&mut gguf, &format!("blk.{i}.ffn_gate.weight"), ffn, h)?;
            let ffn_gate = DevQuantMatrix::upload(&mut arena, &mg)?;
            drop(mg);
            let mu =
                GgmlQuantMatrix::read_gguf(&mut gguf, &format!("blk.{i}.ffn_up.weight"), ffn, h)?;
            let ffn_up = DevQuantMatrix::upload(&mut arena, &mu)?;
            drop(mu);
            let md =
                GgmlQuantMatrix::read_gguf(&mut gguf, &format!("blk.{i}.ffn_down.weight"), h, ffn)?;
            let ffn_down = DevQuantMatrix::upload(&mut arena, &md)?;
            drop(md);

            layers.push(DFlash2CudaLayer {
                attn_norm,
                attn_conv_base,
                attn_conv_proj,
                attn_q_norm,
                attn_k_norm,
                attn_q,
                attn_k,
                attn_v,
                attn_output,
                ffn_norm,
                ffn_conv_base,
                ffn_conv_proj,
                ffn_gate,
                ffn_up,
                ffn_down,
            });
        }

        let sh =
            GgmlQuantMatrix::read_gguf(&mut gguf, "selector_hidden.weight", cfg.selector_rank, h)?;
        let selector_hidden = DevQuantMatrix::upload(&mut arena, &sh)?;
        drop(sh);

        let selector_predecessor = GgmlQuantMatrix::read_gguf(
            &mut gguf,
            "selector_predecessor.weight",
            vocab,
            cfg.selector_rank,
        )?;
        let selector_successor = GgmlQuantMatrix::read_gguf(
            &mut gguf,
            "selector_successor.weight",
            vocab,
            cfg.selector_rank,
        )?;

        let inv_freq = arena.upload(&inv_freq_bytes)?;

        let kv_one_bytes = cfg
            .n_layers
            .checked_mul(draft_cap)
            .and_then(|v| v.checked_mul(kvw))
            .and_then(|v| v.checked_mul(2))
            .ok_or(Refusal::Size)?;
        let k_cache = DeviceSlice::<u8>::scratch(ctx, kv_one_bytes)?;
        let v_cache = DeviceSlice::<u8>::scratch(ctx, kv_one_bytes)?;

        let n_chunks = vocab.div_ceil(VOCAB_CHUNK);
        let top_k = cfg.selector_top_k;
        let part_meta = cfg.n_heads * bs * ATTN_SPLITS_DECODE;
        let part_o_len = part_meta * cfg.head_dim;

        let mut splan = DeviceArenaPlan::new(ARENA_SLAB_BYTES);
        splan.reserve_elems::<f32>(MAX_PREFILL_BATCH * h)?;
        splan.reserve_elems::<f32>(MAX_PREFILL_BATCH * kvw)?;
        splan.reserve_elems::<f32>(MAX_PREFILL_BATCH * kvw)?;
        splan.reserve_elems::<f32>(bs * h)?;
        splan.reserve_elems::<f32>(bs * h)?;
        splan.reserve_elems::<f32>(bs * conv_proj_w)?;
        splan.reserve_elems::<f32>(bs * h)?;
        splan.reserve_elems::<f32>(bs * qw)?;
        splan.reserve_elems::<f32>(bs * kvw)?;
        splan.reserve_elems::<f32>(bs * kvw)?;
        splan.reserve_elems::<f32>(bs * qw)?;
        splan.reserve_elems::<f32>(bs * h)?;
        splan.reserve_elems::<f32>(bs * ffn)?;
        splan.reserve_elems::<f32>(bs * ffn)?;
        splan.reserve_elems::<f32>(part_o_len)?;
        splan.reserve_elems::<f32>(part_meta)?;
        splan.reserve_elems::<f32>(part_meta)?;
        splan.reserve_elems::<f32>(n_slots * vocab)?;
        splan.reserve_elems::<f32>(n_slots * n_chunks * top_k)?;
        splan.reserve_elems::<u32>(n_slots * n_chunks * top_k)?;
        splan.reserve_elems::<f32>(n_slots * top_k)?;
        splan.reserve_elems::<u32>(n_slots * top_k)?;
        splan.reserve_elems::<f32>(n_slots * cfg.selector_rank)?;
        splan.reserve_elems::<u32>(bs)?;
        splan.reserve_elems::<u32>(1)?;
        let mut sarena = splan.allocate(ctx)?;

        let scratch = DFlash2CudaScratch {
            inp_g: sarena.scratch(MAX_PREFILL_BATCH * h)?,
            inj_k: sarena.scratch(MAX_PREFILL_BATCH * kvw)?,
            inj_v: sarena.scratch(MAX_PREFILL_BATCH * kvw)?,
            hidden: sarena.scratch(bs * h)?,
            normed: sarena.scratch(bs * h)?,
            conv_dyn: sarena.scratch(bs * conv_proj_w)?,
            conv_tmp: sarena.scratch(bs * h)?,
            q: sarena.scratch(bs * qw)?,
            k: sarena.scratch(bs * kvw)?,
            v: sarena.scratch(bs * kvw)?,
            attn_out: sarena.scratch(bs * qw)?,
            proj_out: sarena.scratch(bs * h)?,
            gate: sarena.scratch(bs * ffn)?,
            up: sarena.scratch(bs * ffn)?,
            part_o: sarena.scratch(part_o_len)?,
            part_m: sarena.scratch(part_meta)?,
            part_l: sarena.scratch(part_meta)?,
            logits: sarena.scratch(n_slots * vocab)?,
            tk_tmp_val: sarena.scratch(n_slots * n_chunks * top_k)?,
            tk_tmp_idx: sarena.scratch(n_slots * n_chunks * top_k)?,
            tk_out_val: sarena.scratch(n_slots * top_k)?,
            tk_out_idx: sarena.scratch(n_slots * top_k)?,
            sel_gate: sarena.scratch(n_slots * cfg.selector_rank)?,
            d_toks: sarena.scratch(bs)?,
            d_pos: sarena.scratch(1)?,
        };

        let mut file = gguf.into_reader().into_inner();
        let _ = verify_and_fingerprint_pinned_gguf(&mut file, data_start, &stamp, false)?;

        let scratch_bytes = (MAX_PREFILL_BATCH * (h + 2 * kvw)
            + bs * (4 * h + conv_proj_w + 2 * qw + 2 * kvw + 2 * ffn)
            + part_o_len
            + 2 * part_meta
            + n_slots * (vocab + 2 * n_chunks * top_k + 2 * top_k + cfg.selector_rank))
            * 4;
        let vram_bytes = total_planned_bytes + 2 * kv_one_bytes + scratch_bytes;

        Ok(Self {
            cfg,
            ctx_cap: draft_cap,
            vram_bytes,
            fc,
            enc_output_norm,
            output_norm,
            tok_norm,
            layers,
            selector_hidden,
            selector_predecessor,
            selector_successor,
            inv_freq,
            k_cache,
            v_cache,
            scratch,
            draft_graph: None,
        })
    }

    /// Validated DFlash2 configuration.
    #[must_use]
    pub const fn config(&self) -> &DFlash2GgufConfig {
        &self.cfg
    }

    /// Approximate total GPU VRAM bytes allocated by the drafter.
    #[must_use]
    pub const fn vram_bytes(&self) -> usize {
        self.vram_bytes
    }

    /// Inject `batch` committed target tap feature rows starting at `pos0` into
    /// all `n_layers` draft KV caches.
    pub fn inject_context(
        &mut self,
        pos0: usize,
        batch: usize,
        taps_dev: &Buffer,
        kernels: &NanbeigeCudaKernels,
        stream: &Stream,
    ) -> Result<(), Refusal> {
        if batch == 0 || batch > MAX_PREFILL_BATCH {
            return Err(shape("dflash2 inject", format!("invalid batch {batch}")));
        }
        if pos0 + batch > self.ctx_cap {
            return Err(shape(
                "dflash2 inject",
                format!("pos0 {pos0} + {batch} > draft ctx_cap {}", self.ctx_cap),
            ));
        }
        let h = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps;
        let s = &self.scratch;

        stream.synchronize()?;
        s.d_pos.buffer().upload_words(0, &[u32_of(pos0)?])?;

        kernels.gemm(stream, &self.fc, taps_dev, s.inp_g.buffer(), batch)?;
        kernels.rmsnorm(
            stream,
            s.inp_g.buffer(),
            self.enc_output_norm.buffer(),
            s.inp_g.buffer(),
            h,
            batch,
            eps,
        )?;

        for (il, lw) in self.layers.iter().enumerate() {
            kernels.gemm(
                stream,
                &lw.attn_k,
                s.inp_g.buffer(),
                s.inj_k.buffer(),
                batch,
            )?;
            kernels.gemm(
                stream,
                &lw.attn_v,
                s.inp_g.buffer(),
                s.inj_v.buffer(),
                batch,
            )?;
            kernels.head_norm_rope_neox_kv(
                stream,
                s.q.buffer(),
                s.inj_k.buffer(),
                s.inj_v.buffer(),
                lw.attn_q_norm.buffer(),
                lw.attn_k_norm.buffer(),
                self.k_cache.buffer(),
                self.v_cache.buffer(),
                self.inv_freq.buffer(),
                s.d_pos.buffer(),
                batch,
                self.cfg.n_heads,
                self.cfg.n_kv_heads,
                self.cfg.head_dim,
                il,
                self.ctx_cap,
                eps,
                false,
            )?;
        }
        Ok(())
    }

    fn encode_draft_block(
        &self,
        target: &NanbeigeCudaEngine,
        stream: &Stream,
    ) -> Result<(), Refusal> {
        let kernels = target.kernels();
        let s = &self.scratch;
        let h = self.cfg.hidden_size;
        let ffn = self.cfg.ffn_size;
        let bs = self.cfg.block_size;
        let n_slots = bs - 1;
        let groups = self.cfg.conv_groups();
        let eps = self.cfg.rms_norm_eps;

        kernels.embed_lookup(
            stream,
            target.token_embd(),
            s.d_toks.buffer(),
            s.hidden.buffer(),
            bs,
        )?;
        if let Some(ref tn) = self.tok_norm {
            kernels.rmsnorm(
                stream,
                s.hidden.buffer(),
                tn.buffer(),
                s.hidden.buffer(),
                h,
                bs,
                eps,
            )?;
        }

        for (il, lw) in self.layers.iter().enumerate() {
            kernels.rmsnorm(
                stream,
                s.hidden.buffer(),
                lw.attn_norm.buffer(),
                s.normed.buffer(),
                h,
                bs,
                eps,
            )?;
            kernels.gemm(
                stream,
                &lw.attn_conv_proj,
                s.normed.buffer(),
                s.conv_dyn.buffer(),
                bs,
            )?;
            kernels.dflash2_conv(
                stream,
                s.normed.buffer(),
                s.conv_dyn.buffer(),
                lw.attn_conv_base.buffer(),
                s.conv_tmp.buffer(),
                bs,
                h,
                bs,
                groups,
                0,
            )?;

            kernels.gemm(stream, &lw.attn_q, s.conv_tmp.buffer(), s.q.buffer(), bs)?;
            kernels.gemm(stream, &lw.attn_k, s.conv_tmp.buffer(), s.k.buffer(), bs)?;
            kernels.gemm(stream, &lw.attn_v, s.conv_tmp.buffer(), s.v.buffer(), bs)?;

            kernels.head_norm_rope_neox_kv(
                stream,
                s.q.buffer(),
                s.k.buffer(),
                s.v.buffer(),
                lw.attn_q_norm.buffer(),
                lw.attn_k_norm.buffer(),
                self.k_cache.buffer(),
                self.v_cache.buffer(),
                self.inv_freq.buffer(),
                s.d_pos.buffer(),
                bs,
                self.cfg.n_heads,
                self.cfg.n_kv_heads,
                self.cfg.head_dim,
                il,
                self.ctx_cap,
                eps,
                true,
            )?;

            kernels.gqa_attn(
                stream,
                s.q.buffer(),
                self.k_cache.buffer(),
                self.v_cache.buffer(),
                s.part_o.buffer(),
                s.part_m.buffer(),
                s.part_l.buffer(),
                s.attn_out.buffer(),
                s.d_pos.buffer(),
                bs,
                self.cfg.n_heads,
                self.cfg.n_kv_heads,
                self.cfg.head_dim,
                il,
                self.ctx_cap,
                ATTN_SPLITS_DECODE,
                false,
            )?;

            kernels.gemm(
                stream,
                &lw.attn_output,
                s.attn_out.buffer(),
                s.proj_out.buffer(),
                bs,
            )?;
            kernels.dflash2_conv(
                stream,
                s.proj_out.buffer(),
                s.conv_dyn.buffer(),
                lw.attn_conv_base.buffer(),
                s.conv_tmp.buffer(),
                bs,
                h,
                bs,
                groups,
                1,
            )?;

            kernels.add_rmsnorm(
                stream,
                s.hidden.buffer(),
                s.conv_tmp.buffer(),
                lw.ffn_norm.buffer(),
                s.normed.buffer(),
                h,
                bs,
                eps,
            )?;

            kernels.gemm(
                stream,
                &lw.ffn_conv_proj,
                s.normed.buffer(),
                s.conv_dyn.buffer(),
                bs,
            )?;
            kernels.dflash2_conv(
                stream,
                s.normed.buffer(),
                s.conv_dyn.buffer(),
                lw.ffn_conv_base.buffer(),
                s.conv_tmp.buffer(),
                bs,
                h,
                bs,
                groups,
                0,
            )?;

            kernels.gemm(
                stream,
                &lw.ffn_gate,
                s.conv_tmp.buffer(),
                s.gate.buffer(),
                bs,
            )?;
            kernels.gemm(stream, &lw.ffn_up, s.conv_tmp.buffer(), s.up.buffer(), bs)?;
            kernels.swiglu(
                stream,
                s.gate.buffer(),
                s.up.buffer(),
                s.gate.buffer(),
                bs * ffn,
            )?;
            kernels.gemm(
                stream,
                &lw.ffn_down,
                s.gate.buffer(),
                s.proj_out.buffer(),
                bs,
            )?;
            kernels.dflash2_conv(
                stream,
                s.proj_out.buffer(),
                s.conv_dyn.buffer(),
                lw.ffn_conv_base.buffer(),
                s.conv_tmp.buffer(),
                bs,
                h,
                bs,
                groups,
                1,
            )?;
            kernels.add(stream, s.hidden.buffer(), s.conv_tmp.buffer(), bs * h)?;
        }

        let draft_rows_hidden = s.hidden.buffer().subslice(h * 4, n_slots * h * 4)?;
        let draft_rows_normed = s.normed.buffer().subslice(0, n_slots * h * 4)?;
        kernels.rmsnorm(
            stream,
            &draft_rows_hidden,
            self.output_norm.buffer(),
            &draft_rows_normed,
            h,
            n_slots,
            eps,
        )?;
        kernels.gemm(
            stream,
            target.lm_head(),
            &draft_rows_normed,
            s.logits.buffer(),
            n_slots,
        )?;
        kernels.gemm(
            stream,
            &self.selector_hidden,
            &draft_rows_normed,
            s.sel_gate.buffer(),
            n_slots,
        )?;
        kernels.topk16(
            stream,
            s.logits.buffer(),
            s.tk_tmp_val.buffer(),
            s.tk_tmp_idx.buffer(),
            s.tk_out_val.buffer(),
            s.tk_out_idx.buffer(),
            target.config().vocab_size,
            n_slots,
            self.cfg.selector_top_k,
        )
    }

    #[allow(
        clippy::type_complexity,
        reason = "internal tuple of (unary_vals, cand_ids, gates) host buffers"
    )]
    fn draft_block_raw(
        &mut self,
        anchor_token: u32,
        pos0: usize,
        target: &NanbeigeCudaEngine,
        stream: &Stream,
    ) -> Result<(Vec<f32>, Vec<u32>, Vec<f32>), Refusal> {
        let bs = self.cfg.block_size;
        let n_slots = bs - 1;
        let top_k = self.cfg.selector_top_k;
        let rank = self.cfg.selector_rank;

        if pos0 + bs > self.ctx_cap {
            return Err(shape(
                "dflash2 draft",
                format!("pos0 {pos0} + {bs} > draft ctx_cap {}", self.ctx_cap),
            ));
        }

        if self.draft_graph.is_none() {
            let exec = stream.capture(|s| self.encode_draft_block(target, s))?;
            self.draft_graph = Some(exec);
        }

        stream.synchronize()?;
        let mut toks = vec![self.cfg.mask_token_id; bs];
        toks[0] = anchor_token;
        self.scratch.d_toks.buffer().upload_words(0, &toks)?;
        self.scratch
            .d_pos
            .buffer()
            .upload_words(0, &[u32_of(pos0)?])?;

        if let Some(ref exec) = self.draft_graph {
            exec.launch(stream)?;
        }

        let mut val_raw = vec![0_u8; n_slots * top_k * 4];
        let mut idx_raw = vec![0_u8; n_slots * top_k * 4];
        let mut gate_raw = vec![0_u8; n_slots * rank * 4];
        self.scratch
            .tk_out_val
            .buffer()
            .download_on(stream, &mut val_raw)?;
        self.scratch
            .tk_out_idx
            .buffer()
            .download_on(stream, &mut idx_raw)?;
        self.scratch
            .sel_gate
            .buffer()
            .download_on(stream, &mut gate_raw)?;

        let unary_vals: Vec<f32> = val_raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let cand_ids: Vec<u32> = idx_raw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let gates: Vec<f32> = gate_raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        Ok((unary_vals, cand_ids, gates))
    }

    /// Propose `block_size - 1` greedy draft tokens starting from `anchor_token` at `pos0`.
    pub fn draft_block(
        &mut self,
        anchor_token: u32,
        pos0: usize,
        target: &NanbeigeCudaEngine,
        stream: &Stream,
    ) -> Result<Vec<u32>, Refusal> {
        let (unary_vals, cand_ids, gates) =
            self.draft_block_raw(anchor_token, pos0, target, stream)?;
        dflash2_selector_walk_host(
            &self.cfg,
            anchor_token,
            &unary_vals,
            &cand_ids,
            &gates,
            &self.selector_predecessor,
            &self.selector_successor,
        )
    }

    /// Propose `block_size - 1` sampled draft tokens with exact `Q` distributions
    /// starting from `anchor_token` at `pos0`.
    pub fn draft_block_sampled(
        &mut self,
        anchor_token: u32,
        pos0: usize,
        target: &NanbeigeCudaEngine,
        sampler: &crate::sampling::Sampler,
        stream: &Stream,
    ) -> Result<Vec<DraftSlotProposal>, Refusal> {
        let (unary_vals, cand_ids, gates) =
            self.draft_block_raw(anchor_token, pos0, target, stream)?;
        dflash2_selector_sample_host(
            &self.cfg,
            anchor_token,
            &unary_vals,
            &cand_ids,
            &gates,
            &self.selector_predecessor,
            &self.selector_successor,
            sampler,
            (pos0 + 1) as u64,
        )
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "unit and hardware parity test assertions"
)]
mod tests {
    use super::*;
    use crate::ffi::cuda::Cuda;
    use crate::gdn::ptq1::f32_to_f16;
    use crate::kernel_audit::audit_ptx_source;
    use crate::nanbeige::quant::{
        GGML_Q4_K_BLOCK_BYTES, GGML_Q5_K_BLOCK_BYTES, GGML_Q6_K_BLOCK_BYTES, f32_to_bf16,
        quantize_block_q8_0,
    };
    use crate::nanbeige::reference::{
        apply_rope_neox, apply_rope_norm, dflash2_conv_f64, rmsnorm_f64, swiglu_f64,
    };

    #[test]
    fn nanbeige_ptx_modules_pass_static_kernel_audit() {
        let rq = audit_ptx_source("nanbeige-quant", ptx_quant::TEXT.to_str().unwrap(), None);
        assert!(
            rq.violations.is_empty(),
            "nanbeige-quant audit violations: {:?}",
            rq.violations
        );
        let ro = audit_ptx_source("nanbeige-ops", ptx_ops::TEXT.to_str().unwrap(), None);
        assert!(
            ro.violations.is_empty(),
            "nanbeige-ops audit violations: {:?}",
            ro.violations
        );
    }

    #[test]
    fn cuda_quant_gemm_and_ops_match_f64_reference() {
        let Ok(cuda) = Cuda::load() else {
            return;
        };
        let Ok(ctx) = cuda.device(0).and_then(|d| d.context()) else {
            return;
        };
        let kernels = NanbeigeCudaKernels::load(&ctx).unwrap();
        let stream = ctx.stream().unwrap();

        let rows = 13_usize;
        let cols = 512_usize;
        let batches = [1_usize, 3, 8, 11];

        let make_bytes = |kind: GgmlQuantKind| -> GgmlQuantMatrix {
            let mut bytes = Vec::new();
            let nb = cols / kind.block_elems();
            for r in 0..rows {
                for b in 0..nb {
                    let seed = (r * 131 + b * 17 + 5) as u32;
                    match kind {
                        GgmlQuantKind::Q4K => {
                            let mut blk = [0_u8; GGML_Q4_K_BLOCK_BYTES];
                            blk[0..2].copy_from_slice(&f32_to_f16(0.25).to_le_bytes());
                            blk[2..4].copy_from_slice(&f32_to_f16(0.125).to_le_bytes());
                            for i in 4..16 {
                                blk[i] = ((seed.wrapping_mul(29) + i as u32 * 7) & 0xFF) as u8;
                            }
                            for i in 16..144 {
                                blk[i] = ((seed.wrapping_mul(13) + i as u32 * 11) & 0xFF) as u8;
                            }
                            bytes.extend_from_slice(&blk);
                        }
                        GgmlQuantKind::Q5K => {
                            let mut blk = [0_u8; GGML_Q5_K_BLOCK_BYTES];
                            blk[0..2].copy_from_slice(&f32_to_f16(0.2).to_le_bytes());
                            blk[2..4].copy_from_slice(&f32_to_f16(0.1).to_le_bytes());
                            for i in 4..176 {
                                blk[i] = ((seed.wrapping_mul(31) + i as u32 * 5) & 0xFF) as u8;
                            }
                            bytes.extend_from_slice(&blk);
                        }
                        GgmlQuantKind::Q6K => {
                            let mut blk = [0_u8; GGML_Q6_K_BLOCK_BYTES];
                            for i in 0..208 {
                                blk[i] = ((seed.wrapping_mul(19) + i as u32 * 13) & 0xFF) as u8;
                            }
                            blk[208..210].copy_from_slice(&f32_to_f16(0.05).to_le_bytes());
                            bytes.extend_from_slice(&blk);
                        }
                        GgmlQuantKind::Q8_0 => {
                            let mut vals = [0.0_f32; 32];
                            for i in 0..32 {
                                vals[i] = (((seed + i as u32 * 7) % 41) as f32 - 20.0) * 0.05;
                            }
                            bytes.extend_from_slice(&quantize_block_q8_0(&vals));
                        }
                        GgmlQuantKind::F16 => {
                            let v = ((seed % 29) as f32 - 14.0) * 0.05;
                            bytes.extend_from_slice(&f32_to_f16(v).to_le_bytes());
                        }
                        GgmlQuantKind::Bf16 => {
                            let v = ((seed % 29) as f32 - 14.0) * 0.05;
                            bytes.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
                        }
                        GgmlQuantKind::F32 => unreachable!(),
                    }
                }
            }
            GgmlQuantMatrix::from_bytes(kind, rows, cols, bytes).unwrap()
        };

        for kind in [
            GgmlQuantKind::Q4K,
            GgmlQuantKind::Q5K,
            GgmlQuantKind::Q6K,
            GgmlQuantKind::Q8_0,
            GgmlQuantKind::F16,
            GgmlQuantKind::Bf16,
        ] {
            let host = make_bytes(kind);
            let mut plan = DeviceArenaPlan::new(ARENA_SLAB_BYTES);
            plan.reserve(host.bytes.len()).unwrap();
            let mut arena = plan.allocate(&ctx).unwrap();
            let dev_w = DevQuantMatrix::upload(&mut arena, &host).unwrap();

            let tok_ids = [0_u32, 5, 12];
            let d_toks = DeviceSlice::<u32>::upload(&ctx, &tok_ids).unwrap();
            let d_emb = DeviceSlice::<f32>::scratch(&ctx, tok_ids.len() * cols).unwrap();
            kernels
                .embed_lookup(
                    &stream,
                    &dev_w,
                    d_toks.buffer(),
                    d_emb.buffer(),
                    tok_ids.len(),
                )
                .unwrap();
            let mut emb_raw = vec![0_u8; tok_ids.len() * cols * 4];
            d_emb.buffer().download_on(&stream, &mut emb_raw).unwrap();
            let emb_gpu: Vec<f32> = emb_raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let mut ref_row = vec![0.0_f32; cols];
            for (bi, &tid) in tok_ids.iter().enumerate() {
                host.dequant_row_into(tid as usize, &mut ref_row).unwrap();
                for c in 0..cols {
                    let err = (emb_gpu[bi * cols + c] - ref_row[c]).abs();
                    assert!(err < 1e-5, "{kind:?} embed b={bi} c={c} err={err}");
                }
            }

            for &b in &batches {
                let x: Vec<f32> = (0..b * cols)
                    .map(|i| ((i % 37) as f32 - 18.0) * 0.03)
                    .collect();
                let d_x = DeviceSlice::<f32>::upload(&ctx, &x).unwrap();
                let d_y = DeviceSlice::<f32>::scratch(&ctx, b * rows).unwrap();
                kernels
                    .gemm(&stream, &dev_w, d_x.buffer(), d_y.buffer(), b)
                    .unwrap();
                let mut y_raw = vec![0_u8; b * rows * 4];
                d_y.buffer().download_on(&stream, &mut y_raw).unwrap();
                let y_gpu: Vec<f32> = y_raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                for bi in 0..b {
                    let y_ref = host.gemv_f64(&x[bi * cols..(bi + 1) * cols]).unwrap();
                    for r in 0..rows {
                        let err = (y_gpu[bi * rows + r] - y_ref[r]).abs();
                        assert!(
                            err < 1e-3,
                            "{kind:?} gemm B={b} bi={bi} r={r} gpu={} ref={} err={err}",
                            y_gpu[bi * rows + r],
                            y_ref[r]
                        );
                    }
                }
            }
        }

        let h = 256_usize;
        let x: Vec<f32> = (0..2 * h).map(|i| (i as f32 - 200.0) * 0.01).collect();
        let w: Vec<f32> = (0..h).map(|i| 0.8 + (i % 13) as f32 * 0.03).collect();
        let d_x = DeviceSlice::<f32>::upload(&ctx, &x).unwrap();
        let d_w = DeviceSlice::<f32>::upload(&ctx, &w).unwrap();
        let d_out = DeviceSlice::<f32>::scratch(&ctx, 2 * h).unwrap();
        kernels
            .rmsnorm(
                &stream,
                d_x.buffer(),
                d_w.buffer(),
                d_out.buffer(),
                h,
                2,
                1e-5,
            )
            .unwrap();
        let mut out_raw = vec![0_u8; 2 * h * 4];
        d_out.buffer().download_on(&stream, &mut out_raw).unwrap();
        let out_gpu: Vec<f32> = out_raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        for b in 0..2 {
            let r = rmsnorm_f64(&x[b * h..(b + 1) * h], &w, 1e-5);
            for i in 0..h {
                assert!((out_gpu[b * h + i] - r[i]).abs() < 1e-5);
            }
        }

        let gate: Vec<f32> = (0..h).map(|i| (i as f32 - 128.0) * 0.04).collect();
        let up: Vec<f32> = (0..h).map(|i| (i as f32 - 64.0) * 0.02).collect();
        let d_g = DeviceSlice::<f32>::upload(&ctx, &gate).unwrap();
        let d_u = DeviceSlice::<f32>::upload(&ctx, &up).unwrap();
        let d_so = DeviceSlice::<f32>::scratch(&ctx, h).unwrap();
        kernels
            .swiglu(&stream, d_g.buffer(), d_u.buffer(), d_so.buffer(), h)
            .unwrap();
        let mut sraw = vec![0_u8; h * 4];
        d_so.buffer().download_on(&stream, &mut sraw).unwrap();
        let sgpu: Vec<f32> = sraw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let sref = swiglu_f64(&gate, &up);
        for i in 0..h {
            assert!((sgpu[i] - sref[i]).abs() < 1e-4);
        }

        let bs = 8_usize;
        let groups = 16_usize;
        let cx: Vec<f32> = (0..bs * h)
            .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
            .collect();
        let cdyn: Vec<f32> = (0..bs * 4 * groups)
            .map(|i| ((i % 19) as f32 - 9.0) * 0.02)
            .collect();
        let cbase: Vec<f32> = (0..4 * h)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.03)
            .collect();
        let d_cx = DeviceSlice::<f32>::upload(&ctx, &cx).unwrap();
        let d_cd = DeviceSlice::<f32>::upload(&ctx, &cdyn).unwrap();
        let d_cb = DeviceSlice::<f32>::upload(&ctx, &cbase).unwrap();
        let d_co = DeviceSlice::<f32>::scratch(&ctx, bs * h).unwrap();
        for side in 0..2 {
            kernels
                .dflash2_conv(
                    &stream,
                    d_cx.buffer(),
                    d_cd.buffer(),
                    d_cb.buffer(),
                    d_co.buffer(),
                    bs,
                    h,
                    bs,
                    groups,
                    side,
                )
                .unwrap();
            let mut craw = vec![0_u8; bs * h * 4];
            d_co.buffer().download_on(&stream, &mut craw).unwrap();
            let cgpu: Vec<f32> = craw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let cref = dflash2_conv_f64(&cx, &cdyn, &cbase, bs, h, bs, groups, side);
            for i in 0..bs * h {
                assert!((cgpu[i] - cref[i]).abs() < 1e-5, "conv side={side} i={i}");
            }
        }

        let hd = 128_usize;
        let inv_f = precompute_inv_freq_f64(hd, 120_000_000.0);
        let d_inv = DeviceSlice::<u8>::upload(&ctx, &inv_f).unwrap();
        let mut q_ref: Vec<f32> = (0..2 * hd).map(|i| (i as f32 - 100.0) * 0.02).collect();
        let k_ref: Vec<f32> = (0..hd).map(|i| (i as f32 - 50.0) * 0.03).collect();
        let v_ref: Vec<f32> = (0..hd).map(|i| (i as f32 - 30.0) * 0.01).collect();
        let d_q = DeviceSlice::<f32>::upload(&ctx, &q_ref).unwrap();
        let d_k = DeviceSlice::<f32>::upload(&ctx, &k_ref).unwrap();
        let d_v = DeviceSlice::<f32>::upload(&ctx, &v_ref).unwrap();
        let d_kc = DeviceSlice::<u8>::scratch(&ctx, 131_080 * hd * 2).unwrap();
        let d_vc = DeviceSlice::<u8>::scratch(&ctx, 131_080 * hd * 2).unwrap();
        let d_pos = DeviceSlice::<u32>::upload(&ctx, &[131_072_u32]).unwrap();
        kernels
            .rope_kv_norm(
                &stream,
                d_q.buffer(),
                d_k.buffer(),
                d_v.buffer(),
                d_kc.buffer(),
                d_vc.buffer(),
                d_inv.buffer(),
                d_pos.buffer(),
                1,
                2,
                1,
                hd,
                0,
                131_080,
            )
            .unwrap();
        let mut qraw = vec![0_u8; 2 * hd * 4];
        d_q.buffer().download_on(&stream, &mut qraw).unwrap();
        let qgpu: Vec<f32> = qraw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        apply_rope_norm(&mut q_ref, 2, hd, 131_072, 120_000_000.0);
        for i in 0..2 * hd {
            assert!(
                (qgpu[i] - q_ref[i]).abs() < 1e-4,
                "rope_norm pos=131072 i={i} gpu={} ref={}",
                qgpu[i],
                q_ref[i]
            );
        }

        let ones = vec![1.0_f32; hd];
        let d_ones = DeviceSlice::<f32>::upload(&ctx, &ones).unwrap();
        let mut qn_ref: Vec<f32> = (0..hd).map(|i| (i as f32 - 40.0) * 0.02).collect();
        let d_qn = DeviceSlice::<f32>::upload(&ctx, &qn_ref).unwrap();
        kernels
            .head_norm_rope_neox_kv(
                &stream,
                d_qn.buffer(),
                d_k.buffer(),
                d_v.buffer(),
                d_ones.buffer(),
                d_ones.buffer(),
                d_kc.buffer(),
                d_vc.buffer(),
                d_inv.buffer(),
                d_pos.buffer(),
                1,
                1,
                1,
                hd,
                0,
                131_080,
                1e-5,
                true,
            )
            .unwrap();
        let mut qnraw = vec![0_u8; hd * 4];
        d_qn.buffer().download_on(&stream, &mut qnraw).unwrap();
        let qngpu: Vec<f32> = qnraw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        qn_ref = rmsnorm_f64(&qn_ref, &ones, 1e-5);
        apply_rope_neox(&mut qn_ref, 1, hd, 131_072, 120_000_000.0);
        for i in 0..hd {
            assert!((qngpu[i] - qn_ref[i]).abs() < 1e-4, "rope_neox i={i}");
        }

        let vocab = 5000_usize;
        let mut logits = vec![-10.0_f32; 2 * vocab];
        logits[3] = f32::NAN;
        logits[4] = f32::INFINITY;
        for j in 0..20 {
            logits[100 + j * 17] = 5.0 + j as f32 * 0.5;
            logits[vocab + 200 + j * 13] = 2.0 + (20 - j) as f32 * 0.25;
        }
        let d_l = DeviceSlice::<f32>::upload(&ctx, &logits).unwrap();
        let nc = vocab.div_ceil(VOCAB_CHUNK);
        let d_tv = DeviceSlice::<f32>::scratch(&ctx, 2 * nc * 16).unwrap();
        let d_ti = DeviceSlice::<u32>::scratch(&ctx, 2 * nc * 16).unwrap();
        let d_ov = DeviceSlice::<f32>::scratch(&ctx, 2 * 16).unwrap();
        let d_oi = DeviceSlice::<u32>::scratch(&ctx, 2 * 16).unwrap();
        kernels
            .topk16(
                &stream,
                d_l.buffer(),
                d_tv.buffer(),
                d_ti.buffer(),
                d_ov.buffer(),
                d_oi.buffer(),
                vocab,
                2,
                16,
            )
            .unwrap();
        let mut oiraw = vec![0_u8; 32 * 4];
        d_oi.buffer().download_on(&stream, &mut oiraw).unwrap();
        let oi: Vec<u32> = oiraw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(oi[0], 100 + 19 * 17);
        assert_eq!(oi[1], 100 + 18 * 17);
        assert_eq!(oi[16], 200);
        assert_eq!(oi[17], 200 + 13);
    }

    #[test]
    fn cuda_gemv_bit_exact_fused_swiglu_and_tensor_core_prefill() {
        let Ok(cuda) = Cuda::load() else {
            return;
        };
        let Ok(ctx) = cuda.device(0).and_then(|d| d.context()) else {
            return;
        };
        let kernels = NanbeigeCudaKernels::load(&ctx).unwrap();
        let stream = ctx.stream().unwrap();

        let rows = 128_usize;
        let cols = 512_usize;

        let build_mat = |kind: GgmlQuantKind, salt: u32| -> GgmlQuantMatrix {
            let mut bytes = Vec::new();
            let nb = cols / kind.block_elems();
            for r in 0..rows {
                for b in 0..nb {
                    let seed = (r as u32)
                        .wrapping_mul(131)
                        .wrapping_add((b as u32).wrapping_mul(17))
                        .wrapping_add(salt);
                    match kind {
                        GgmlQuantKind::Q4K => {
                            let mut blk = [0_u8; GGML_Q4_K_BLOCK_BYTES];
                            blk[0..2].copy_from_slice(&f32_to_f16(0.15).to_le_bytes());
                            blk[2..4].copy_from_slice(&f32_to_f16(0.08).to_le_bytes());
                            for i in 4..16 {
                                blk[i] = ((seed.wrapping_mul(29) + i as u32 * 7) & 0xFF) as u8;
                            }
                            for i in 16..144 {
                                blk[i] = ((seed.wrapping_mul(13) + i as u32 * 11) & 0xFF) as u8;
                            }
                            bytes.extend_from_slice(&blk);
                        }
                        GgmlQuantKind::Q5K => {
                            let mut blk = [0_u8; GGML_Q5_K_BLOCK_BYTES];
                            blk[0..2].copy_from_slice(&f32_to_f16(0.12).to_le_bytes());
                            blk[2..4].copy_from_slice(&f32_to_f16(0.06).to_le_bytes());
                            for i in 4..176 {
                                blk[i] = ((seed.wrapping_mul(31) + i as u32 * 5) & 0xFF) as u8;
                            }
                            bytes.extend_from_slice(&blk);
                        }
                        GgmlQuantKind::Q6K => {
                            let mut blk = [0_u8; GGML_Q6_K_BLOCK_BYTES];
                            for i in 0..208 {
                                blk[i] = ((seed.wrapping_mul(19) + i as u32 * 13) & 0xFF) as u8;
                            }
                            blk[208..210].copy_from_slice(&f32_to_f16(0.04).to_le_bytes());
                            bytes.extend_from_slice(&blk);
                        }
                        GgmlQuantKind::Q8_0 => {
                            let mut vals = [0.0_f32; 32];
                            for i in 0..32 {
                                vals[i] = (((seed + i as u32 * 7) % 41) as f32 - 20.0) * 0.03;
                            }
                            bytes.extend_from_slice(&quantize_block_q8_0(&vals));
                        }
                        _ => unreachable!(),
                    }
                }
            }
            GgmlQuantMatrix::from_bytes(kind, rows, cols, bytes).unwrap()
        };

        let x1: Vec<f32> = (0..cols)
            .map(|i| ((i % 31) as f32 - 15.0) * 0.025)
            .collect();
        let d_x1 = DeviceSlice::<f32>::upload(&ctx, &x1).unwrap();
        let mut x8 = Vec::with_capacity(8 * cols);
        for b in 0..8 {
            if b == 5 {
                x8.extend_from_slice(&x1);
            } else {
                x8.extend((0..cols).map(|i| (((i + b * 7) % 29) as f32 - 14.0) * 0.02));
            }
        }
        let d_x8 = DeviceSlice::<f32>::upload(&ctx, &x8).unwrap();

        // 1. Verify B=1 GEMV is bit-identical to B=1 and B=8 FP32 GEMM across Q4K/Q5K/Q6K/Q8_0.
        for kind in [
            GgmlQuantKind::Q4K,
            GgmlQuantKind::Q5K,
            GgmlQuantKind::Q6K,
            GgmlQuantKind::Q8_0,
        ] {
            let host = build_mat(kind, 5);
            let mut plan = DeviceArenaPlan::new(ARENA_SLAB_BYTES);
            plan.reserve(host.bytes.len()).unwrap();
            let mut arena = plan.allocate(&ctx).unwrap();
            let dev_w = DevQuantMatrix::upload(&mut arena, &host).unwrap();

            let d_yv = DeviceSlice::<f32>::scratch(&ctx, rows).unwrap();
            let d_yg1 = DeviceSlice::<f32>::scratch(&ctx, rows).unwrap();
            let d_yg8 = DeviceSlice::<f32>::scratch(&ctx, 8 * rows).unwrap();
            kernels
                .gemm(&stream, &dev_w, d_x1.buffer(), d_yv.buffer(), 1)
                .unwrap();
            kernels
                .gemm_fp32(&stream, &dev_w, d_x1.buffer(), d_yg1.buffer(), 1)
                .unwrap();
            kernels
                .gemm_fp32(&stream, &dev_w, d_x8.buffer(), d_yg8.buffer(), 8)
                .unwrap();

            let read_f32 = |buf: &DeviceSlice<f32>, n: usize| -> Vec<f32> {
                let mut raw = vec![0_u8; n * 4];
                buf.buffer().download_on(&stream, &mut raw).unwrap();
                raw.chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect()
            };
            let yv = read_f32(&d_yv, rows);
            let yg1 = read_f32(&d_yg1, rows);
            let yg8 = read_f32(&d_yg8, 8 * rows);
            for r in 0..rows {
                assert_eq!(
                    yv[r].to_bits(),
                    yg1[r].to_bits(),
                    "{kind:?} gemv vs gemm_fp32(B=1) r={r}: {} vs {}",
                    yv[r],
                    yg1[r]
                );
                assert_eq!(
                    yv[r].to_bits(),
                    yg8[5 * rows + r].to_bits(),
                    "{kind:?} gemv vs gemm_fp32(B=8)[5] r={r}: {} vs {}",
                    yv[r],
                    yg8[5 * rows + r]
                );
            }

            // 2. Tensor Core prefill GEMM for Q4K/Q5K/Q6K across unaligned B=17 and full tile B=64.
            if matches!(
                kind,
                GgmlQuantKind::Q4K | GgmlQuantKind::Q5K | GgmlQuantKind::Q6K
            ) {
                let round_bf16 = |v: f32| -> f64 {
                    let bits = u32::from(f32_to_bf16(v)) << 16;
                    f64::from(f32::from_bits(bits))
                };
                let mut w_deq = vec![0.0_f32; rows * cols];
                for r in 0..rows {
                    host.dequant_row_into(r, &mut w_deq[r * cols..(r + 1) * cols])
                        .unwrap();
                }
                for b in [17_usize, 64] {
                    let xb: Vec<f32> = (0..b * cols)
                        .map(|i| (((i * 13 + 3) % 37) as f32 - 18.0) * 0.02)
                        .collect();
                    let d_xb = DeviceSlice::<f32>::upload(&ctx, &xb).unwrap();
                    let d_ytc = DeviceSlice::<f32>::scratch(&ctx, b * rows).unwrap();
                    kernels
                        .gemm(&stream, &dev_w, d_xb.buffer(), d_ytc.buffer(), b)
                        .unwrap();
                    let ytc = read_f32(&d_ytc, b * rows);
                    for bi in 0..b {
                        let x_row = &xb[bi * cols..(bi + 1) * cols];
                        let y_ref = host.gemv_f64(x_row).unwrap();
                        for r in 0..rows {
                            let w_row = &w_deq[r * cols..(r + 1) * cols];
                            let mut bf16_acc = 0.0_f64;
                            let mut abs_sum = 0.0_f64;
                            for c in 0..cols {
                                bf16_acc += round_bf16(w_row[c]) * round_bf16(x_row[c]);
                                abs_sum += (f64::from(w_row[c]) * f64::from(x_row[c])).abs();
                            }
                            let got = ytc[bi * rows + r];
                            let bf16_err = (f64::from(got) - bf16_acc).abs();
                            assert!(
                                bf16_err <= 2e-3 + 1e-5 * abs_sum,
                                "{kind:?} gemm_tc BF16-oracle mismatch B={b} bi={bi} r={r} gpu={got} bf16_ref={bf16_acc} err={bf16_err}"
                            );
                            let fp64_err = (f64::from(got) - f64::from(y_ref[r])).abs();
                            assert!(
                                fp64_err <= 0.01 + 0.008 * abs_sum,
                                "{kind:?} gemm_tc f64-bound mismatch B={b} bi={bi} r={r} gpu={got} ref={} err={fp64_err} abs_sum={abs_sum}",
                                y_ref[r]
                            );
                        }
                    }
                }
            }
        }

        // 3. Fused B=1 Q4_K SwiGLU must be bit-identical to separate gemm_fp32 + gemm_fp32 + swiglu.
        let hg = build_mat(GgmlQuantKind::Q4K, 11);
        let hu = build_mat(GgmlQuantKind::Q4K, 23);
        let mut plan = DeviceArenaPlan::new(ARENA_SLAB_BYTES);
        plan.reserve(hg.bytes.len()).unwrap();
        plan.reserve(hu.bytes.len()).unwrap();
        let mut arena = plan.allocate(&ctx).unwrap();
        let dg = DevQuantMatrix::upload(&mut arena, &hg).unwrap();
        let du = DevQuantMatrix::upload(&mut arena, &hu).unwrap();

        let d_fused = DeviceSlice::<f32>::scratch(&ctx, rows).unwrap();
        let d_g = DeviceSlice::<f32>::scratch(&ctx, rows).unwrap();
        let d_u = DeviceSlice::<f32>::scratch(&ctx, rows).unwrap();
        let d_sep = DeviceSlice::<f32>::scratch(&ctx, rows).unwrap();
        kernels
            .gemv_q4k_swiglu(&stream, &dg, &du, d_x1.buffer(), d_fused.buffer())
            .unwrap();
        kernels
            .gemm_fp32(&stream, &dg, d_x1.buffer(), d_g.buffer(), 1)
            .unwrap();
        kernels
            .gemm_fp32(&stream, &du, d_x1.buffer(), d_u.buffer(), 1)
            .unwrap();
        kernels
            .swiglu(&stream, d_g.buffer(), d_u.buffer(), d_sep.buffer(), rows)
            .unwrap();

        let mut rf = vec![0_u8; rows * 4];
        let mut rs = vec![0_u8; rows * 4];
        d_fused.buffer().download_on(&stream, &mut rf).unwrap();
        d_sep.buffer().download_on(&stream, &mut rs).unwrap();
        assert_eq!(rf, rs, "nb_q4k_gemv_swiglu_f32 diverged from unfused path");
    }

    #[test]
    fn cuda_gqa_attn_single_and_splitk_match_f64_reference() {
        let Ok(cuda) = Cuda::load() else {
            return;
        };
        let Ok(ctx) = cuda.device(0).and_then(|d| d.context()) else {
            return;
        };
        let kernels = NanbeigeCudaKernels::load(&ctx).unwrap();
        let stream = ctx.stream().unwrap();

        let n_heads = 6_usize;
        let n_kv_heads = 2_usize;
        let head_dim = 128_usize;
        let ctx_cap = 64_usize;
        let pos0 = 11_usize;
        let batch = 5_usize;
        let seq_total = pos0 + batch;

        let mut q = vec![0.0_f32; batch * n_heads * head_dim];
        for (i, v) in q.iter_mut().enumerate() {
            *v = (((i * 17 + 3) % 41) as f32 - 20.0) * 0.03;
        }
        let mut kc_f32 = vec![0.0_f32; ctx_cap * n_kv_heads * head_dim];
        let mut vc_f32 = vec![0.0_f32; ctx_cap * n_kv_heads * head_dim];
        let mut kc_u8 = vec![0_u8; kc_f32.len() * 2];
        let mut vc_u8 = vec![0_u8; vc_f32.len() * 2];
        for i in 0..kc_f32.len() {
            let kv = (((i * 13 + 7) % 37) as f32 - 18.0) * 0.025;
            let vv = (((i * 19 + 5) % 43) as f32 - 21.0) * 0.025;
            let kh = f32_to_f16(kv);
            let vh = f32_to_f16(vv);
            kc_u8[i * 2..i * 2 + 2].copy_from_slice(&kh.to_le_bytes());
            vc_u8[i * 2..i * 2 + 2].copy_from_slice(&vh.to_le_bytes());
            kc_f32[i] = crate::gdn::ptq1::f16_to_f32(kh);
            vc_f32[i] = crate::gdn::ptq1::f16_to_f32(vh);
        }

        let d_q = DeviceSlice::<f32>::upload(&ctx, &q).unwrap();
        let d_kc = DeviceSlice::<u8>::upload(&ctx, &kc_u8).unwrap();
        let d_vc = DeviceSlice::<u8>::upload(&ctx, &vc_u8).unwrap();
        let d_pos = DeviceSlice::<u32>::upload(&ctx, &[pos0 as u32]).unwrap();
        let d_po = DeviceSlice::<f32>::scratch(&ctx, batch * n_heads * 16 * head_dim).unwrap();
        let d_pm = DeviceSlice::<f32>::scratch(&ctx, batch * n_heads * 16).unwrap();
        let d_pl = DeviceSlice::<f32>::scratch(&ctx, batch * n_heads * 16).unwrap();
        let d_out = DeviceSlice::<f32>::scratch(&ctx, batch * n_heads * head_dim).unwrap();

        let scale = 1.0_f64 / (head_dim as f64).sqrt();
        for causal in [true, false] {
            for n_splits in [1_usize, 4, 16] {
                kernels
                    .gqa_attn(
                        &stream,
                        d_q.buffer(),
                        d_kc.buffer(),
                        d_vc.buffer(),
                        d_po.buffer(),
                        d_pm.buffer(),
                        d_pl.buffer(),
                        d_out.buffer(),
                        d_pos.buffer(),
                        batch,
                        n_heads,
                        n_kv_heads,
                        head_dim,
                        0,
                        ctx_cap,
                        n_splits,
                        causal,
                    )
                    .unwrap();
                let mut raw = vec![0_u8; batch * n_heads * head_dim * 4];
                d_out.buffer().download_on(&stream, &mut raw).unwrap();
                let got: Vec<f32> = raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();

                for b in 0..batch {
                    let kv_end = if causal { pos0 + b + 1 } else { seq_total };
                    for qh in 0..n_heads {
                        let kvh = qh / (n_heads / n_kv_heads);
                        let q_off = (b * n_heads + qh) * head_dim;
                        let mut scores = Vec::with_capacity(kv_end);
                        let mut max_s = f64::NEG_INFINITY;
                        for t in 0..kv_end {
                            let kv_off = (t * n_kv_heads + kvh) * head_dim;
                            let mut dot = 0.0_f64;
                            for d in 0..head_dim {
                                dot += f64::from(q[q_off + d]) * f64::from(kc_f32[kv_off + d]);
                            }
                            let s = dot * scale;
                            max_s = max_s.max(s);
                            scores.push(s);
                        }
                        let mut sum_e = 0.0_f64;
                        let mut weights = Vec::with_capacity(kv_end);
                        for s in scores {
                            let w = (s - max_s).exp();
                            sum_e += w;
                            weights.push(w);
                        }
                        for d in 0..head_dim {
                            let mut acc = 0.0_f64;
                            for (t, &w) in weights.iter().enumerate() {
                                let kv_off = (t * n_kv_heads + kvh) * head_dim;
                                acc += (w / sum_e) * f64::from(vc_f32[kv_off + d]);
                            }
                            let err = (f64::from(got[q_off + d]) - acc).abs();
                            assert!(
                                err < 1e-4,
                                "gqa_attn causal={causal} splits={n_splits} b={b} qh={qh} d={d} gpu={} ref={acc} err={err}",
                                got[q_off + d]
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn cuda_lora_add_matches_f64_oracle() {
        let Ok(cuda) = Cuda::load() else {
            return;
        };
        let Ok(ctx) = cuda.device(0).and_then(|d| d.context()) else {
            return;
        };
        let kernels = NanbeigeCudaKernels::load(&ctx).unwrap();
        let stream = ctx.stream().unwrap();

        for &(batch, in_dim, out_dim, rank, scale) in &[
            (1_usize, 512_usize, 384_usize, 16_usize, 0.25_f32),
            (5, 33, 270, 64, 0.5),
        ] {
            let x: Vec<f32> = (0..batch * in_dim)
                .map(|i| (((i * 13 + 5) % 29) as f32 - 14.0) * 0.04)
                .collect();
            let a: Vec<f32> = (0..rank * in_dim)
                .map(|i| (((i * 7 + 3) % 23) as f32 - 11.0) * 0.03)
                .collect();
            let b: Vec<f32> = (0..out_dim * rank)
                .map(|i| (((i * 11 + 1) % 31) as f32 - 15.0) * 0.02)
                .collect();
            let y0: Vec<f32> = (0..batch * out_dim)
                .map(|i| (((i * 5 + 2) % 19) as f32 - 9.0) * 0.1)
                .collect();

            let dx = DeviceSlice::<f32>::upload(&ctx, &x).unwrap();
            let da = DeviceSlice::<f32>::upload(&ctx, &a).unwrap();
            let db = DeviceSlice::<f32>::upload(&ctx, &b).unwrap();
            let dy = DeviceSlice::<f32>::upload(&ctx, &y0).unwrap();
            let dh = DeviceSlice::<f32>::scratch(&ctx, batch * rank).unwrap();

            kernels
                .lora_add_f32(
                    &stream,
                    dx.buffer(),
                    da.buffer(),
                    db.buffer(),
                    dh.buffer(),
                    dy.buffer(),
                    batch,
                    in_dim,
                    out_dim,
                    rank,
                    scale,
                )
                .unwrap();

            let mut raw = vec![0_u8; batch * out_dim * 4];
            dy.buffer().download_on(&stream, &mut raw).unwrap();
            let got: Vec<f32> = raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();

            for bi in 0..batch {
                let mut h_ref = vec![0.0_f64; rank];
                for r in 0..rank {
                    let mut acc = 0.0_f64;
                    for k in 0..in_dim {
                        acc += f64::from(a[r * in_dim + k]) * f64::from(x[bi * in_dim + k]);
                    }
                    h_ref[r] = acc * f64::from(scale);
                }
                for o in 0..out_dim {
                    let mut acc = f64::from(y0[bi * out_dim + o]);
                    for r in 0..rank {
                        acc += f64::from(b[o * rank + r]) * h_ref[r];
                    }
                    let err = (f64::from(got[bi * out_dim + o]) - acc).abs();
                    assert!(
                        err < 1e-4,
                        "cuda lora mismatch b={bi} o={o} gpu={} ref={acc} err={err}",
                        got[bi * out_dim + o]
                    );
                }
            }
        }
    }

    #[test]
    fn real_nanbeige_cuda_standalone_and_dflash2_live_parity() {
        let Some(model_path) = std::env::var_os("SLIPSTONE_TEST_NANBEIGE_GGUF") else {
            return;
        };
        let Ok(cuda) = Cuda::load() else {
            return;
        };
        let Ok(ctx) = cuda.device(0).and_then(|d| d.context()) else {
            return;
        };
        let stream = ctx.stream().unwrap();
        let t0 = std::time::Instant::now();
        let mut engine = NanbeigeCudaEngine::load(&ctx, Path::new(&model_path), 4096).unwrap();
        let load_s = t0.elapsed().as_secs_f64();
        eprintln!(
            "Nanbeige CUDA loaded in {load_s:.2}s, VRAM={:.2} GiB",
            engine.vram_bytes() as f64 / (1024.0 * 1024.0 * 1024.0)
        );

        let prompt_ids = engine.tokenizer().encode_single_turn(
            None,
            "Write a short Rust function to compute fibonacci.",
            false,
        );
        eprintln!(
            "Prompt tokens: {} -> {:?}",
            prompt_ids.len(),
            &prompt_ids[..prompt_ids.len().min(12)]
        );

        let tp0 = std::time::Instant::now();
        let first = engine.prefill(&prompt_ids, &stream).unwrap();
        let prefill_s = tp0.elapsed().as_secs_f64();
        let mut standalone = vec![first];
        let td0 = std::time::Instant::now();
        let mut cur = first;
        for _ in 0..63 {
            cur = engine.step_decode(cur, &stream).unwrap();
            standalone.push(cur);
            if engine.tokenizer().is_stop(cur) {
                break;
            }
        }
        let decode_s = td0.elapsed().as_secs_f64();
        let text_standalone = engine.tokenizer().decode(&standalone, true);
        eprintln!(
            "Standalone: prefill={:.1} tok/s, decode={:.1} tok/s ({} toks)\n--- OUTPUT ---\n{}\n---",
            prompt_ids.len() as f64 / prefill_s,
            (standalone.len().saturating_sub(1)) as f64 / decode_s,
            standalone.len(),
            text_standalone
        );
        assert!(
            text_standalone.contains("fn ")
                || text_standalone.contains("Fibonacci")
                || text_standalone.contains("fibonacci")
        );

        // Lossless KV snapshot roundtrip
        engine.reset();
        let snap_first = engine.prefill(&prompt_ids, &stream).unwrap();
        assert_eq!(snap_first, first);
        let snap = engine.export_kv_snapshot(&stream).unwrap();
        engine.reset();
        engine.import_kv_snapshot(&snap, &stream).unwrap();
        let after_restore = engine.step_decode(snap_first, &stream).unwrap();
        assert_eq!(
            after_restore, standalone[1],
            "KV snapshot roundtrip mismatch"
        );

        if let Some(draft_path) = std::env::var_os("SLIPSTONE_TEST_NANBEIGE_DFLASH2_GGUF") {
            let mut drafter =
                DFlash2CudaDrafter::load(&ctx, Path::new(&draft_path), engine.config(), 4096)
                    .unwrap();
            eprintln!(
                "DFlash2 CUDA loaded, drafter VRAM={:.2} MiB",
                drafter.vram_bytes() as f64 / (1024.0 * 1024.0)
            );
            engine.reset();
            let first_df = engine
                .prefill_with_dflash2(&prompt_ids, &mut drafter, &stream)
                .unwrap();
            assert_eq!(
                first_df, standalone[0],
                "prefill_with_dflash2 first token mismatch"
            );

            let mut spec_out = vec![first_df];
            let mut tot_draft = 0_usize;
            let mut tot_acc = 0_usize;
            let mut rounds = 0_usize;
            let ts0 = std::time::Instant::now();
            let mut anchor = first_df;
            while spec_out.len() < standalone.len() {
                let (emitted, nd, na) = engine
                    .step_dflash2_greedy(anchor, &mut drafter, &stream)
                    .unwrap();
                tot_draft += nd;
                tot_acc += na;
                rounds += 1;
                for &t in &emitted {
                    spec_out.push(t);
                    anchor = t;
                    if engine.tokenizer().is_stop(t) || spec_out.len() >= standalone.len() {
                        break;
                    }
                }
            }
            let spec_s = ts0.elapsed().as_secs_f64();
            let gen_toks = spec_out.len().saturating_sub(1);
            eprintln!(
                "DFlash2 Speculative: {:.1} tok/s ({gen_toks} toks in {rounds} rounds, avg {:.2} tok/round, accept {tot_acc}/{tot_draft} = {:.1}%)",
                gen_toks as f64 / spec_s,
                gen_toks as f64 / rounds.max(1) as f64,
                100.0 * tot_acc as f64 / tot_draft.max(1) as f64
            );
            assert_eq!(
                spec_out[..standalone.len()],
                standalone[..],
                "DFlash2 speculative tokens diverged from standalone greedy!"
            );
        }
    }

    #[test]
    fn cuda_early_loop_self_spec_matches_standalone_losslessly() {
        let Some(model_path) = std::env::var_os("SLIPSTONE_TEST_NANBEIGE_GGUF") else {
            return;
        };
        let Ok(cuda) = Cuda::load() else { return };
        let Ok(ctx) = cuda.device(0).and_then(|d| d.context()) else {
            return;
        };
        let stream = ctx.stream().unwrap();
        let mut engine = NanbeigeCudaEngine::load(&ctx, Path::new(&model_path), 4096).unwrap();
        assert!(engine.supports_early_loop_spec());
        let prompt = engine.tokenizer().encode_single_turn(
            None,
            "Write a short Rust function to compute fibonacci.",
            false,
        );
        let n = 64_usize;

        // 1. Standalone baseline decode.
        let first = engine.prefill(&prompt, &stream).unwrap();
        let mut baseline = vec![first];
        let mut cur = first;
        let t_base = std::time::Instant::now();
        for _ in 1..n {
            cur = engine.step_decode(cur, &stream).unwrap();
            baseline.push(cur);
            if engine.tokenizer().is_stop(cur) {
                break;
            }
        }
        let base_s = t_base.elapsed().as_secs_f64();

        // 2. Pipelined zero-weight early-loop self-speculation.
        engine.reset();
        let first_e = engine.prefill(&prompt, &stream).unwrap();
        assert_eq!(first_e, first);
        let mut spec = vec![first_e];
        let mut draft = engine.early_loop_prime(first_e, &stream).unwrap();
        let mut accepted = 0_usize;
        let mut rounds = 0_usize;
        let t_spec = std::time::Instant::now();
        while spec.len() < baseline.len() {
            let (verified, next_draft, ok) = engine.early_loop_step(draft, &stream).unwrap();
            rounds += 1;
            if ok {
                accepted += 1;
            }
            spec.push(verified);
            if engine.tokenizer().is_stop(verified) || spec.len() >= baseline.len() {
                break;
            }
            draft = if ok {
                next_draft
            } else {
                engine.early_loop_prime(verified, &stream).unwrap()
            };
        }
        let spec_s = t_spec.elapsed().as_secs_f64();
        eprintln!(
            "Early-loop CUDA: baseline {:.1} tok/s vs early-loop {:.1} tok/s ({:.2}x), accept={accepted}/{rounds} ({:.1}%)",
            (baseline.len() - 1) as f64 / base_s,
            (spec.len() - 1) as f64 / spec_s,
            base_s / spec_s,
            100.0 * accepted as f64 / rounds.max(1) as f64
        );
        assert_eq!(
            spec, baseline,
            "early-loop self-speculation must match standalone greedy tokens exactly"
        );
        // Un-primed step after reset must fail closed.
        engine.reset();
        assert!(engine.early_loop_step(0, &stream).is_err());
    }

    #[test]
    fn cuda_q8_0_kv_rope_and_gqa_match_f64_reference() {
        let Ok(cuda) = Cuda::load() else {
            return;
        };
        let Ok(ctx) = cuda.device(0).and_then(|d| d.context()) else {
            return;
        };
        let stream = ctx.stream().unwrap();
        let kernels = NanbeigeCudaKernels::load(&ctx).unwrap();

        let batch = 5_usize;
        let n_heads = 12_usize;
        let n_kv_heads = 4_usize;
        let head_dim = 128_usize;
        let ctx_cap = 32_usize;
        let layer_slot = 1_usize;
        let total_layers = 2_usize;
        let kvw = n_kv_heads * head_dim;
        let row_bytes = NanbeigeKvQuant::Q8_0.row_bytes(kvw).unwrap();
        assert_eq!(row_bytes, (kvw / 32) * 34);

        // Include a subnormal-scale position (token 2, scale ~ 1e-12 -> f16 0.0)
        // to prove zero-scale Q8_0 clamping produces exact 0.0 with zero NaNs.
        let mut q_host = vec![0.0_f32; batch * n_heads * head_dim];
        let mut k_host = vec![0.0_f32; batch * kvw];
        let mut v_host = vec![0.0_f32; batch * kvw];
        for b in 0..batch {
            let amp = if b == 2 { 1e-12_f32 } else { 0.15_f32 };
            for i in 0..n_heads * head_dim {
                q_host[b * n_heads * head_dim + i] =
                    ((((b * 31 + i * 7 + 3) % 29) as f32) - 14.0) * 0.05;
            }
            for i in 0..kvw {
                k_host[b * kvw + i] = ((((b * 17 + i * 11 + 5) % 23) as f32) - 11.0) * amp;
                v_host[b * kvw + i] = ((((b * 13 + i * 19 + 1) % 27) as f32) - 13.0) * amp;
            }
        }

        let inv_freq_bytes = precompute_inv_freq_f64(head_dim, 120_000_000.0);
        let d_inv = ctx.alloc(inv_freq_bytes.len()).unwrap();
        d_inv.upload(&inv_freq_bytes).unwrap();
        let d_pos = ctx.alloc(4).unwrap();
        let pos0 = 3_usize;
        d_pos.upload(&(pos0 as u32).to_le_bytes()).unwrap();

        let to_le = |s: &[f32]| -> Vec<u8> { s.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let d_q = ctx.alloc(q_host.len() * 4).unwrap();
        let d_k = ctx.alloc(k_host.len() * 4).unwrap();
        let d_v = ctx.alloc(v_host.len() * 4).unwrap();
        d_q.upload(&to_le(&q_host)).unwrap();
        d_k.upload(&to_le(&k_host)).unwrap();
        d_v.upload(&to_le(&v_host)).unwrap();

        let kv_bytes = total_layers * ctx_cap * row_bytes;
        let d_kc = ctx.alloc(kv_bytes).unwrap();
        let d_vc = ctx.alloc(kv_bytes).unwrap();
        d_kc.upload(&vec![0_u8; kv_bytes]).unwrap();
        d_vc.upload(&vec![0_u8; kv_bytes]).unwrap();

        // Populate prefix positions 0..pos0 with clean Q8_0 data via the kernel itself.
        let mut q_pre = vec![0.0_f32; pos0 * n_heads * head_dim];
        let mut k_pre = vec![0.0_f32; pos0 * kvw];
        let mut v_pre = vec![0.0_f32; pos0 * kvw];
        for i in 0..q_pre.len() {
            q_pre[i] = (((i * 5 + 1) % 19) as f32 - 9.0) * 0.04;
        }
        for i in 0..k_pre.len() {
            k_pre[i] = (((i * 3 + 7) % 17) as f32 - 8.0) * 0.08;
            v_pre[i] = (((i * 9 + 2) % 21) as f32 - 10.0) * 0.08;
        }
        let d_qp = ctx.alloc(q_pre.len() * 4).unwrap();
        let d_kp = ctx.alloc(k_pre.len() * 4).unwrap();
        let d_vp = ctx.alloc(v_pre.len() * 4).unwrap();
        d_qp.upload(&to_le(&q_pre)).unwrap();
        d_kp.upload(&to_le(&k_pre)).unwrap();
        d_vp.upload(&to_le(&v_pre)).unwrap();
        let d_pos0 = ctx.alloc(4).unwrap();
        d_pos0.upload(&0_u32.to_le_bytes()).unwrap();
        kernels
            .rope_kv_norm_q8_0(
                &stream, &d_qp, &d_kp, &d_vp, &d_kc, &d_vc, &d_inv, &d_pos0, pos0, n_heads,
                n_kv_heads, head_dim, layer_slot, ctx_cap,
            )
            .unwrap();
        kernels
            .rope_kv_norm_q8_0(
                &stream, &d_q, &d_k, &d_v, &d_kc, &d_vc, &d_inv, &d_pos, batch, n_heads,
                n_kv_heads, head_dim, layer_slot, ctx_cap,
            )
            .unwrap();
        stream.synchronize().unwrap();

        // Download rotated Q and raw Q8_0 K/V cache bytes, dequantize Q8_0 blocks on host,
        // and compare both Q8_0 quantization fidelity AND GQA attention against exact f64.
        let mut q_rot_bytes = vec![0_u8; q_host.len() * 4];
        d_q.download(&mut q_rot_bytes).unwrap();
        let q_rot: Vec<f32> = q_rot_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        let mut kc_bytes = vec![0_u8; kv_bytes];
        let mut vc_bytes = vec![0_u8; kv_bytes];
        d_kc.download(&mut kc_bytes).unwrap();
        d_vc.download(&mut vc_bytes).unwrap();

        let total_seq = pos0 + batch;
        let dequant_row = |buf: &[u8], pos: usize| -> Vec<f64> {
            let off = (layer_slot * ctx_cap + pos) * row_bytes;
            let row = &buf[off..off + row_bytes];
            let mut out = Vec::with_capacity(kvw);
            for blk in row.chunks_exact(34) {
                let d_bits = u16::from_le_bytes([blk[0], blk[1]]);
                let d = f64::from(crate::gdn::ptq1::f16_to_f32(d_bits));
                for &qb in &blk[2..] {
                    out.push(d * f64::from(qb.cast_signed()));
                }
            }
            out
        };

        // Verify subnormal row (pos0 + 2) quantized cleanly to exact zeros (no NaN/inf).
        let sub_k = dequant_row(&kc_bytes, pos0 + 2);
        let sub_v = dequant_row(&vc_bytes, pos0 + 2);
        assert!(sub_k.iter().all(|&x| x == 0.0));
        assert!(sub_v.iter().all(|&x| x == 0.0));

        // Verify rotated K at normal row (pos0 + 1) matches f64 RoPE within Q8_0 step tolerance.
        let mut k_ref = k_host[kvw..2 * kvw].to_vec();
        apply_rope_norm(&mut k_ref, n_kv_heads, head_dim, pos0 + 1, 120_000_000.0);
        let k_dq = dequant_row(&kc_bytes, pos0 + 1);
        let mut max_q_err = 0.0_f64;
        for (a, b) in k_dq.iter().zip(k_ref.iter()) {
            max_q_err = max_q_err.max((a - f64::from(*b)).abs());
        }
        assert!(
            max_q_err < 0.025,
            "Q8_0 RoPE K quant error too large: {max_q_err}"
        );

        let k_deq: Vec<Vec<f64>> = (0..total_seq).map(|p| dequant_row(&kc_bytes, p)).collect();
        let v_deq: Vec<Vec<f64>> = (0..total_seq).map(|p| dequant_row(&vc_bytes, p)).collect();

        let max_splits = 16_usize;
        let d_po = ctx
            .alloc(batch * n_heads * max_splits * head_dim * 4)
            .unwrap();
        let d_pm = ctx.alloc(batch * n_heads * max_splits * 4).unwrap();
        let d_pl = ctx.alloc(batch * n_heads * max_splits * 4).unwrap();
        let d_out = ctx.alloc(batch * n_heads * head_dim * 4).unwrap();

        let scale = 1.0_f64 / (head_dim as f64).sqrt();
        let group = n_heads / n_kv_heads;

        for &causal in &[true, false] {
            for &n_splits in &[1_usize, 4, 16] {
                kernels
                    .gqa_attn_q8_0(
                        &stream, &d_q, &d_kc, &d_vc, &d_po, &d_pm, &d_pl, &d_out, &d_pos, batch,
                        n_heads, n_kv_heads, head_dim, layer_slot, ctx_cap, n_splits, causal,
                    )
                    .unwrap();
                stream.synchronize().unwrap();
                let mut out_bytes = vec![0_u8; batch * n_heads * head_dim * 4];
                d_out.download(&mut out_bytes).unwrap();
                let got: Vec<f32> = out_bytes
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();

                for b in 0..batch {
                    let kv_len = if causal { pos0 + b + 1 } else { total_seq };
                    for h in 0..n_heads {
                        let kvh = h / group;
                        let q_off = (b * n_heads + h) * head_dim;
                        let mut scores = Vec::with_capacity(kv_len);
                        let mut max_s = f64::NEG_INFINITY;
                        for t in 0..kv_len {
                            let mut dot = 0.0_f64;
                            for d in 0..head_dim {
                                dot += f64::from(q_rot[q_off + d]) * k_deq[t][kvh * head_dim + d];
                            }
                            let s = dot * scale;
                            max_s = max_s.max(s);
                            scores.push(s);
                        }
                        let mut denom = 0.0_f64;
                        let mut acc = vec![0.0_f64; head_dim];
                        for (t, &s) in scores.iter().enumerate() {
                            let w = (s - max_s).exp();
                            denom += w;
                            for d in 0..head_dim {
                                acc[d] += w * v_deq[t][kvh * head_dim + d];
                            }
                        }
                        for d in 0..head_dim {
                            let ref_v = acc[d] / denom;
                            let g = got[q_off + d];
                            assert!(g.is_finite(), "non-finite GQA Q8_0 output");
                            let err = (f64::from(g) - ref_v).abs();
                            assert!(
                                err < 2e-4,
                                "CUDA GQA Q8_0 mismatch causal={causal} splits={n_splits} b={b} h={h} d={d} got={g} ref={ref_v} err={err}"
                            );
                        }
                    }
                }
            }
        }
    }
}
