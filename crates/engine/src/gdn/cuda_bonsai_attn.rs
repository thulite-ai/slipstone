//! Safe, typed, length-checked CUDA launch wrappers for the Bonsai 2.5
//! attention, GDN-tiled, Q4_0 KV cache, MTP, and argmax PTX kernels
//! ([`BONSAI_ATTN_PTX`]).
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::integer_division,
    clippy::doc_markdown,
    reason = "shapes are checked at entry; grids are rounded-up quotients"
)]

use super::cuda_ptq1::Q8_Q4_SLOT_BYTES;
use super::ptq1::{FWHT_BLOCK, PTQ1_0_BLOCK_BYTES, QK_PTQ1_0, QK4_0};
use super::ptx_bonsai_attn;
use crate::Refusal;
use crate::ffi::cuda::{
    ApprovedPtx, Arg, Context, Function, KernelParam, LaunchDims, Module, Stream,
};
use crate::inkling2::{DeviceSlice, EntrySpec, exact_len, parse_entries, shape};

use KernelParam::{F32, Pointer as P, U32};

/// Bytes per `(head, token)` slot in a `Q4_0` KV cache for `head_dim = 256`
/// (`8` blocks × `18` bytes).
pub const BONSAI_KV_Q4_ROW_BYTES: usize = 144;

/// Number of Stage-1 reduction blocks for `bonsai_argmax`.
pub const ARGMAX_STAGE1_BLOCKS: usize = 256;

/// Logit elements scanned per Stage-1 CTA in [`BonsaiAttnCudaKernels::top_k_fast`]
/// (`256` threads × `8` register-cached logits).
pub const TOPK_STAGE1_ELEMS: usize = 2048;

/// Speculative-decode state handling for batched GDN kernels
/// ([`BonsaiAttnCudaKernels::gdn_conv_silu_batch`] and
/// [`BonsaiAttnCudaKernels::gdn_step_tiled_batch`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum GdnRecMode {
    /// Normal pass: read and update live `conv_hist` / `ssm_state`.
    Normal = 0,
    /// Speculative verify pass: read/update live state, snapshot post-`t=0` state
    /// into `*_snap`, and record `replay_qkv[t - 1]` for `t >= 1`.
    RecordSpec = 1,
    /// Speculative rollback replay: read initial state directly from `*_snap`,
    /// skip slot 0 of `decay_b`/`beta_b` (`+nv` offset), leave `*_snap` and
    /// `replay_qkv` intact, and write final replayed state directly to live
    /// `conv_hist` / `ssm_state`.
    ReplayFromSnap = 2,
    /// Zero-VRAM Ping-Pong speculative pass: read initial state from `*_snap`
    /// (the untouched live bank), write final state to `conv_hist`/`ssm_state`
    /// (the alternate bank), leave `*_snap` completely unmodified (no extra
    /// 151 MB snapshot write!), record ALL `0..batch` post-GEMV tokens into
    /// `replay_qkv[0..batch]` (for `conv_silu`), and read `decay_b`/`beta_b`
    /// starting at slot 0 (for `gdn_step`).
    PingPong = 3,
    /// Rollback-only Ping-Pong replay for [`BonsaiAttnCudaKernels::gdn_step_tiled_batch_v5`]:
    /// reads initial state from `state_snap`, writes final state to `state`,
    /// skips Q normalization, `S*q` contraction, and `y_b` stores.
    PingPongNoY = 4,
}

/// Where column `col` of a head's normalized `q` or `k` sits among the head's 128
/// floats, as [`BonsaiAttnCudaKernels::gdn_qk_l2norm_batch`] writes them and
/// [`BonsaiAttnCudaKernels::gdn_step_tiled_batch`] reads them: a thread of the
/// recurrence holds the 16 columns `j + 8 m` of a row, and reads its 16 of `q` and
/// of `k` as four vector loads.
#[must_use]
pub const fn gdn_qk_slot(col: usize) -> usize {
    (col % 8) * 16 + col / 8
}

/// The Bonsai 2.5 attention/GDN/KV/MTP PTX module.
pub const BONSAI_ATTN_PTX: ApprovedPtx = ApprovedPtx::new("bonsai-attn-v1", ptx_bonsai_attn::TEXT);

/// Every `.entry` of [`BONSAI_ATTN_PTX`], in source order.
pub const BONSAI_ATTN_ENTRIES: [EntrySpec; 44] = [
    EntrySpec {
        name: "bonsai_embed_ptq1_f32",
        params: &[P, P, P, U32, U32],
    },
    EntrySpec {
        name: "bonsai_f32_gemv_b_f32",
        params: &[P, P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "bonsai_gdn_decay_gate_f32",
        params: &[P, P, P, P, P, P, U32, U32],
    },
    EntrySpec {
        name: "bonsai_gdn_step_tiled_f32",
        params: &[P, P, P, P, P, P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "bonsai_q_split_norm_rope_f32",
        params: &[P, P, P, P, P, U32, U32, U32, P, F32, U32],
    },
    EntrySpec {
        name: "bonsai_kv_norm_rope_q4_write_f32",
        params: &[P, P, P, P, P, P, U32, U32, U32, P, U32, F32, U32],
    },
    EntrySpec {
        name: "bonsai_gqa_q4_splitk_f32",
        params: &[P, P, P, P, P, P, U32, U32, U32, P, U32, F32, U32, U32],
    },
    EntrySpec {
        name: "bonsai_gqa_combine_gate_f32",
        params: &[P, P, P, P, P, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "bonsai_mtp_concat_norm_f32",
        params: &[P, P, P, P, P, U32, F32, U32],
    },
    EntrySpec {
        name: "bonsai_argmax_stage1_f32",
        params: &[P, P, P, U32, U32],
    },
    EntrySpec {
        name: "bonsai_argmax_stage2_f32",
        params: &[P, P, P, U32, U32],
    },
    EntrySpec {
        name: "bonsai_copy_f32",
        params: &[P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "bonsai_zero_f32",
        params: &[P, U32],
    },
    EntrySpec {
        name: "bonsai_gdn_alpha_beta_decay_f32",
        params: &[P, P, P, P, P, P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "bonsai_gdn_conv_silu_batch_f32",
        params: &[P, P, P, P, P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "bonsai_gdn_qk_l2norm_batch_f32",
        params: &[P, P, P, U32, U32, U32, F32, F32, U32],
    },
    EntrySpec {
        name: "bonsai_gdn_step_tiled_batch_f32",
        params: &[P, P, P, P, P, P, P, P, U32, U32, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "bonsai_gdn_norm_gate_batch_f32",
        params: &[P, P, P, P, U32, U32, F32, U32],
    },
    EntrySpec {
        name: "bonsai_mtp_chain_tok_u32",
        params: &[P, U32, P, P, P, P, U32],
    },
    EntrySpec {
        name: "bonsai_gqa_combine_gate_v2_f32",
        params: &[P, P, P, P, P, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "bonsai_gqa_q4_tc_f32",
        params: &[P, P, P, P, P, P, U32, U32, U32, P, F32, U32, U32],
    },
    EntrySpec {
        name: "bonsai_map_tok_u32",
        params: &[P, P],
    },
    EntrySpec {
        name: "bonsai_take_max_f32",
        params: &[P, P, P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "bonsai_gdn_alpha_beta_decay_1x1_f32",
        params: &[P, P, P, P, P, P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "bonsai_gdn_alpha_beta_decay_2x4_f32",
        params: &[P, P, P, P, P, P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "bonsai_gdn_wy_prep_tf32_f32",
        params: &[P, P, P, P, P, P, P, P, P, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "bonsai_gdn_wy_state_tf32_f32",
        params: &[P, P, P, P, P, P, P, P, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "bonsai_gqa_q4_tc_f16pc_f32",
        params: &[P, P, P, P, P, P, U32, U32, U32, P, F32, U32, U32],
    },
    EntrySpec {
        name: "bonsai_gdn_alpha_beta_decay_tf32_f32",
        params: &[P, P, P, P, P, P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "bonsai_gdn_abd_m64_n48_sk",
        params: &[P, P, P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "bonsai_gdn_abd_reduce_f32",
        params: &[P, P, P, P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "bonsai_gdn_splitk_conv_silu_batch_f32",
        params: &[P, P, P, P, P, P, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "bonsai_gdn_step_tiled_batch_v4",
        params: &[P, P, P, P, P, P, P, P, U32, U32, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "bonsai_splitk_q_split_norm_rope_f32",
        params: &[P, P, P, P, P, U32, U32, U32, P, F32, U32, U32],
    },
    EntrySpec {
        name: "bonsai_splitk_kv_norm_rope_q4_write_f32",
        params: &[P, P, P, P, P, P, U32, U32, U32, P, U32, F32, U32, U32],
    },
    EntrySpec {
        name: "bonsai_embed_ptq1_fwht_inv_f32",
        params: &[P, P, P, P, U32, U32],
    },
    EntrySpec {
        name: "bonsai_mtp_concat_norm_quant_q4_f32",
        params: &[P, P, P, P, P, U32, F32, U32],
    },
    EntrySpec {
        name: "bonsai_gqa_combine_gate_quant_q4_f32",
        params: &[P, P, P, P, P, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "bonsai_argmax_stage2_map_chain_u32",
        params: &[P, P, P, P, U32, P, P, P, U32, U32],
    },
    EntrySpec {
        name: "bonsai_gdn_step_tiled_batch_v5",
        params: &[
            P, P, P, P, P, P, U32, U32, U32, U32, U32, F32, F32, U32, U32,
        ],
    },
    EntrySpec {
        name: "bonsai_gqa_q4_tc_f16pc_b1_f32",
        params: &[P, P, P, P, P, P, U32, U32, U32, P, F32, U32, U32],
    },
    EntrySpec {
        name: "bonsai_topk_stage1_f32",
        params: &[P, P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "bonsai_topk_stage2_f32",
        params: &[P, P, P, P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "bonsai_draft_topk_sample_chain_f32",
        params: &[P, P, P, P, P, P, U32, P, P, P, P, P, U32, U32],
    },
];

const EMBED_PTQ1: usize = 0;
const F32_GEMV_B: usize = 1;
const GDN_DECAY_GATE: usize = 2;
const GDN_STEP_TILED: usize = 3;
const Q_SPLIT_NORM_ROPE: usize = 4;
const KV_NORM_ROPE_Q4: usize = 5;
#[cfg(test)]
const GQA_Q4_SPLITK: usize = 6;
#[cfg(test)]
const GQA_COMBINE_GATE: usize = 7;
const MTP_CONCAT_NORM: usize = 8;
const ARGMAX_S1: usize = 9;
const ARGMAX_S2: usize = 10;
const COPY_F32: usize = 11;
const ZERO_F32: usize = 12;
const GDN_ALPHA_BETA_DECAY: usize = 13;
const GDN_CONV_SILU_BATCH: usize = 14;
const GDN_QK_L2NORM_BATCH: usize = 15;
#[cfg(test)]
const GDN_STEP_TILED_BATCH: usize = 16;
const GDN_NORM_GATE_BATCH: usize = 17;
const MTP_CHAIN_TOK: usize = 18;
const GQA_COMBINE_V2: usize = 19;
const GQA_Q4_TC: usize = 20;
const MAP_TOK: usize = 21;
const TAKE_MAX: usize = 22;
const GDN_ALPHA_BETA_DECAY_1X1: usize = 23;
const GDN_ALPHA_BETA_DECAY_2X4: usize = 24;
const GDN_WY_PREP_TF32: usize = 25;
const GDN_WY_STATE_TF32: usize = 26;
#[cfg(test)]
const GQA_Q4_TC_F16PC: usize = 27;
const GDN_ALPHA_BETA_DECAY_TF32: usize = 28;
const GDN_ABD_M64_N48_SK: usize = 29;
const GDN_ABD_REDUCE: usize = 30;
const GDN_SPLITK_CONV_SILU_BATCH: usize = 31;
const GDN_STEP_TILED_BATCH_V4: usize = 32;
const SPLITK_Q_SPLIT_NORM_ROPE: usize = 33;
const SPLITK_KV_NORM_ROPE_Q4: usize = 34;
const EMBED_PTQ1_FWHT_INV: usize = 35;
const MTP_CONCAT_NORM_QUANT_Q4: usize = 36;
const GQA_COMBINE_GATE_QUANT_Q4: usize = 37;
const ARGMAX_S2_MAP_CHAIN: usize = 38;
const GDN_STEP_TILED_BATCH_V5: usize = 39;
#[cfg(test)]
const GQA_Q4_TC_F16PC_B1: usize = 40;
const TOPK_S1: usize = 41;
const TOPK_S2: usize = 42;
const DRAFT_TOPK_SAMPLE_CHAIN: usize = 43;

/// How many value heads and tokens a CTA of the GDN gate kernel takes. A (head, token)
/// pair's two sums are made in one order in every shape, so the shapes give the same
/// bits and differ in speed alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GateShape {
    /// One head and one token.
    One,
    /// Two heads and four tokens.
    TwoByFour,
    /// Four heads and eight tokens.
    FourByEight,
}

impl GateShape {
    /// The fastest shape for `batch` tokens on the RTX 5070 Ti, measured on the model's 48
    /// heads of 5120 columns (microseconds a call at 1, 2, 3, 8, 20, 21, 32 and 128
    /// tokens): one by one 2.4, 3.2, 4.1, 8.0, 17.9, 18.3, 25.9, 94.9; two by four 3.3,
    /// 3.6, 4.0, 4.7, 7.9, 9.0, 12.0, 41.1; four by eight 6.1, 6.3, 6.5, 7.5, 8.5, 8.5,
    /// 9.4, 25.9.
    const fn for_batch(batch: usize) -> Self {
        match batch {
            0..=2 => Self::One,
            3..=20 => Self::TwoByFour,
            _ => Self::FourByEight,
        }
    }

    /// The kernel's place in [`BONSAI_ATTN_ENTRIES`], and the heads and tokens to a CTA.
    const fn kernel_heads_tokens(self) -> (usize, usize, usize) {
        match self {
            Self::One => (GDN_ALPHA_BETA_DECAY_1X1, 1, 1),
            Self::TwoByFour => (GDN_ALPHA_BETA_DECAY_2X4, 2, 4),
            Self::FourByEight => (GDN_ALPHA_BETA_DECAY, 4, 8),
        }
    }
}

fn u32_of(value: usize) -> Result<u32, Refusal> {
    u32::try_from(value).map_err(|_| Refusal::Size)
}

/// Compute `f64` RoPE inverse frequencies `base^(-2*i / rope_dim)` for `i in 0..rope_dim/2`,
/// serialized as little-endian bytes for a 256-byte-aligned `DeviceSlice<u8>`.
#[must_use]
pub fn rope_inv_freq_f64_bytes(rope_dim: usize, freq_base: f64) -> Vec<u8> {
    let half = rope_dim / 2;
    let mut out = Vec::with_capacity(half * 8);
    for i in 0..half {
        #[allow(clippy::cast_precision_loss, reason = "small RoPE dim index")]
        let exp = -2.0 * (i as f64) / (rope_dim as f64);
        out.extend_from_slice(&freq_base.powf(exp).to_le_bytes());
    }
    out
}

/// Loaded CUDA module holding all 11 Bonsai 2.5 attention/GDN/KV/MTP kernels.
#[derive(Debug)]
pub struct BonsaiAttnCudaKernels {
    #[allow(dead_code, reason = "owns the loaded CUDA module for bound Functions")]
    module: Module,
    f: Vec<Function>,
}

impl BonsaiAttnCudaKernels {
    /// Validate [`BONSAI_ATTN_PTX`] against [`BONSAI_ATTN_ENTRIES`] and load into `ctx`.
    ///
    /// # Errors
    ///
    /// `Shape` on PTX signature mismatch; driver JIT failures as [`Refusal`].
    pub fn load(ctx: &Context) -> Result<Self, Refusal> {
        let declared = parse_entries(BONSAI_ATTN_PTX.text())?;
        let expected: Vec<(String, Vec<KernelParam>)> = BONSAI_ATTN_ENTRIES
            .iter()
            .map(|e| (e.name.to_owned(), e.params.to_vec()))
            .collect();
        if declared != expected {
            return Err(shape(
                "bonsai_attn_ptx",
                "the .entry lists differ from BONSAI_ATTN_ENTRIES",
            ));
        }
        let module = ctx.load_approved(&BONSAI_ATTN_PTX)?;
        let f = BONSAI_ATTN_ENTRIES
            .iter()
            .map(|e| module.function_typed(e.name, e.params.to_vec()))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self { module, f })
    }

    fn go(
        &self,
        index: usize,
        stream: &Stream,
        dims: LaunchDims,
        args: &[Arg<'_>],
    ) -> Result<(), Refusal> {
        self.f
            .get(index)
            .ok_or(Refusal::Size)?
            .launch_dims(Some(stream), dims, args)
    }

    /// Dequantize `batch` rows of `token_embd.weight` (`PTQ1_0`) on GPU.
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] on shape mismatch or CUDA launch failure.
    pub fn embed_ptq1(
        &self,
        stream: &Stream,
        w_ptq1: &DeviceSlice<u8>,
        tok_ids: &DeviceSlice<u32>,
        out: &mut DeviceSlice<f32>,
        vocab: usize,
        hidden: usize,
        batch: usize,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_embed_ptq1";
        if hidden == 0 || !hidden.is_multiple_of(QK_PTQ1_0) || batch == 0 {
            return Err(shape(kn, "hidden must be multiple of 128, batch >= 1"));
        }
        let blocks_per_row = hidden / QK_PTQ1_0;
        let expected_bytes = vocab
            .checked_mul(blocks_per_row)
            .and_then(|n| n.checked_mul(PTQ1_0_BLOCK_BYTES));
        exact_len(kn, "w_ptq1", expected_bytes, w_ptq1.len())?;
        if tok_ids.len() < batch || out.len() < batch.checked_mul(hidden).ok_or(Refusal::Size)? {
            return Err(shape(kn, "tok_ids or out too small for batch"));
        }
        let dims = LaunchDims {
            grid: [u32_of(blocks_per_row)?, u32_of(batch)?, 1],
            block: [128, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            EMBED_PTQ1,
            stream,
            dims,
            &[
                w_ptq1.arg(),
                tok_ids.arg(),
                out.arg(),
                Arg::U32(u32_of(hidden)?),
                Arg::U32(u32_of(batch)?),
            ],
        )
    }

    /// Fused `PTQ1_0` embedding unpack + 1024-pt inverse FWHT + post-signs in ONE launch.
    /// Bit-for-bit identical to [`Self::embed_ptq1`] followed by `fwht_1024_sign(Inverse)`.
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] on shape mismatch or CUDA launch failure.
    pub fn embed_ptq1_fwht_inv(
        &self,
        stream: &Stream,
        w_ptq1: &DeviceSlice<u8>,
        tok_ids: &DeviceSlice<u32>,
        signs: &DeviceSlice<f32>,
        out: &mut DeviceSlice<f32>,
        vocab: usize,
        hidden: usize,
        batch: usize,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_embed_ptq1_fwht_inv";
        if hidden == 0 || !hidden.is_multiple_of(FWHT_BLOCK) || batch == 0 {
            return Err(shape(kn, "hidden must be multiple of 1024, batch >= 1"));
        }
        let blocks_per_row = hidden / QK_PTQ1_0;
        let expected_bytes = vocab
            .checked_mul(blocks_per_row)
            .and_then(|n| n.checked_mul(PTQ1_0_BLOCK_BYTES));
        exact_len(kn, "w_ptq1", expected_bytes, w_ptq1.len())?;
        exact_len(kn, "signs", Some(hidden), signs.len())?;
        if tok_ids.len() < batch || out.len() < batch.checked_mul(hidden).ok_or(Refusal::Size)? {
            return Err(shape(kn, "tok_ids or out too small for batch"));
        }
        let dims = LaunchDims {
            grid: [u32_of(hidden / FWHT_BLOCK)?, u32_of(batch)?, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            EMBED_PTQ1_FWHT_INV,
            stream,
            dims,
            &[
                w_ptq1.arg(),
                tok_ids.arg(),
                signs.arg(),
                out.arg(),
                Arg::U32(u32_of(hidden)?),
                Arg::U32(u32_of(batch)?),
            ],
        )
    }

    /// Batched `F32` GEMV (arbitrary `batch >= 1`) for `ssm_alpha` and `ssm_beta`.
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] on shape mismatch or CUDA launch failure.
    pub fn f32_gemv_b(
        &self,
        stream: &Stream,
        w: &DeviceSlice<f32>,
        x: &DeviceSlice<f32>,
        y: &mut DeviceSlice<f32>,
        rows: usize,
        k: usize,
        batch: usize,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_f32_gemv_b";
        if rows == 0 || k == 0 || batch == 0 {
            return Err(shape(kn, "invalid rows, k, or batch"));
        }
        exact_len(kn, "w", rows.checked_mul(k), w.len())?;
        if x.len() < batch.checked_mul(k).ok_or(Refusal::Size)?
            || y.len() < batch.checked_mul(rows).ok_or(Refusal::Size)?
        {
            return Err(shape(kn, "x or y too small for batch"));
        }
        let dims = LaunchDims {
            grid: [u32_of(rows.div_ceil(8))?, u32_of(batch.div_ceil(4))?, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            F32_GEMV_B,
            stream,
            dims,
            &[
                w.arg(),
                x.arg(),
                y.arg(),
                Arg::U32(u32_of(rows)?),
                Arg::U32(u32_of(k)?),
                Arg::U32(u32_of(batch)?),
            ],
        )
    }

    /// Compute GDN decay and beta gates across `batch * nv` heads.
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] on shape mismatch or CUDA launch failure.
    pub fn gdn_decay_gate(
        &self,
        stream: &Stream,
        alpha: &DeviceSlice<f32>,
        beta_raw: &DeviceSlice<f32>,
        ssm_a: &DeviceSlice<f32>,
        dt_bias: &DeviceSlice<f32>,
        decay_out: &mut DeviceSlice<f32>,
        beta_out: &mut DeviceSlice<f32>,
        nv: usize,
        batch: usize,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_gdn_decay_gate";
        let tot = nv.checked_mul(batch).ok_or(Refusal::Size)?;
        if tot == 0 {
            return Err(shape(kn, "nv and batch must be non-zero"));
        }
        exact_len(kn, "ssm_a", Some(nv), ssm_a.len())?;
        exact_len(kn, "dt_bias", Some(nv), dt_bias.len())?;
        if alpha.len() < tot
            || beta_raw.len() < tot
            || decay_out.len() < tot
            || beta_out.len() < tot
        {
            return Err(shape(kn, "alpha/beta/out buffer too small"));
        }
        let dims = LaunchDims::linear(u32_of(tot.div_ceil(128))?, 128);
        self.go(
            GDN_DECAY_GATE,
            stream,
            dims,
            &[
                alpha.arg(),
                beta_raw.arg(),
                ssm_a.arg(),
                dt_bias.arg(),
                decay_out.arg(),
                beta_out.arg(),
                Arg::U32(u32_of(nv)?),
                Arg::U32(u32_of(batch)?),
            ],
        )
    }

    /// Single-token Qwen3.5 GDN recurrent update with tiled head mapping `hk = hv % nk`.
    /// Requires `head_dim == 128`.
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] on shape mismatch or CUDA launch failure.
    pub fn gdn_step_tiled(
        &self,
        stream: &Stream,
        state: &mut DeviceSlice<f32>,
        q: &DeviceSlice<f32>,
        k: &DeviceSlice<f32>,
        v: &DeviceSlice<f32>,
        decay: &DeviceSlice<f32>,
        beta: &DeviceSlice<f32>,
        y: &mut DeviceSlice<f32>,
        nk: usize,
        nv: usize,
        head_dim: usize,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_gdn_step_tiled";
        if head_dim != 128 || nk == 0 || nv == 0 || !nv.is_multiple_of(nk) {
            return Err(shape(kn, "requires head_dim == 128 and nv % nk == 0"));
        }
        exact_len(
            kn,
            "state",
            nv.checked_mul(head_dim)
                .and_then(|n| n.checked_mul(head_dim)),
            state.len(),
        )?;
        if q.len() < nk * head_dim
            || k.len() < nk * head_dim
            || v.len() < nv * head_dim
            || decay.len() < nv
            || beta.len() < nv
            || y.len() < nv * head_dim
        {
            return Err(shape(kn, "input/output slice too small"));
        }
        let dims = LaunchDims {
            grid: [u32_of(nv)?, 32, 1],
            block: [128, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            GDN_STEP_TILED,
            stream,
            dims,
            &[
                state.arg(),
                q.arg(),
                k.arg(),
                v.arg(),
                decay.arg(),
                beta.arg(),
                y.arg(),
                Arg::U32(u32_of(nk)?),
                Arg::U32(u32_of(nv)?),
                Arg::U32(u32_of(head_dim)?),
            ],
        )
    }

    /// Split interleaved `[Q, gate]`, apply `attn_q_norm` and partial NeoX RoPE (`head_dim == 256`).
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] on shape mismatch or CUDA launch failure.
    pub fn q_split_norm_rope(
        &self,
        stream: &Stream,
        q_full: &DeviceSlice<f32>,
        q_norm: &DeviceSlice<f32>,
        inv_freq_f64: &DeviceSlice<u8>,
        q_out: &mut DeviceSlice<f32>,
        gate_out: &mut DeviceSlice<f32>,
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        pos_ptr: &DeviceSlice<u32>,
        eps: f32,
        batch: usize,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_q_split_norm_rope";
        if head_dim != 256
            || rope_dim == 0
            || !rope_dim.is_multiple_of(2)
            || rope_dim > head_dim
            || batch == 0
            || pos_ptr.is_empty()
        {
            return Err(shape(
                kn,
                "requires head_dim == 256 and even rope_dim <= 256",
            ));
        }
        exact_len(kn, "q_norm", Some(head_dim), q_norm.len())?;
        exact_len(
            kn,
            "inv_freq_f64",
            Some((rope_dim / 2) * 8),
            inv_freq_f64.len(),
        )?;
        let nhd = batch * n_heads * head_dim;
        if q_full.len() < nhd * 2 || q_out.len() < nhd || gate_out.len() < nhd {
            return Err(shape(kn, "q_full/q_out/gate_out too small"));
        }
        let dims = LaunchDims {
            grid: [u32_of(n_heads)?, u32_of(batch)?, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            Q_SPLIT_NORM_ROPE,
            stream,
            dims,
            &[
                q_full.arg(),
                q_norm.arg(),
                inv_freq_f64.arg(),
                q_out.arg(),
                gate_out.arg(),
                Arg::U32(u32_of(n_heads)?),
                Arg::U32(u32_of(head_dim)?),
                Arg::U32(u32_of(rope_dim)?),
                pos_ptr.arg(),
                Arg::F32(eps),
                Arg::U32(u32_of(batch)?),
            ],
        )
    }

    /// Fused Split-K reduction (`sk >= 1` slices) + interleaved `[Q, gate]` split +
    /// `attn_q_norm` + partial NeoX RoPE (`head_dim == 256`). Bit-for-bit identical to
    /// `bonsai_splitk_reduce_f32` followed by [`Self::q_split_norm_rope`].
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] on shape mismatch or CUDA launch failure.
    pub fn splitk_q_split_norm_rope(
        &self,
        stream: &Stream,
        q_part: &DeviceSlice<f32>,
        q_norm: &DeviceSlice<f32>,
        inv_freq_f64: &DeviceSlice<u8>,
        q_out: &mut DeviceSlice<f32>,
        gate_out: &mut DeviceSlice<f32>,
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        pos_ptr: &DeviceSlice<u32>,
        eps: f32,
        batch: usize,
        sk: usize,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_splitk_q_split_norm_rope";
        if head_dim != 256
            || rope_dim == 0
            || !rope_dim.is_multiple_of(2)
            || rope_dim > head_dim
            || batch == 0
            || sk == 0
            || pos_ptr.is_empty()
        {
            return Err(shape(
                kn,
                "requires head_dim == 256, even rope_dim <= 256, batch > 0, sk > 0",
            ));
        }
        exact_len(kn, "q_norm", Some(head_dim), q_norm.len())?;
        exact_len(
            kn,
            "inv_freq_f64",
            Some((rope_dim / 2) * 8),
            inv_freq_f64.len(),
        )?;
        let nhd = batch
            .checked_mul(n_heads)
            .and_then(|n| n.checked_mul(head_dim))
            .ok_or(Refusal::Size)?;
        let part_need = sk
            .checked_mul(nhd)
            .and_then(|n| n.checked_mul(2))
            .ok_or(Refusal::Size)?;
        if q_part.len() < part_need || q_out.len() < nhd || gate_out.len() < nhd {
            return Err(shape(kn, "q_part/q_out/gate_out too small"));
        }
        let dims = LaunchDims {
            grid: [u32_of(n_heads)?, u32_of(batch)?, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            SPLITK_Q_SPLIT_NORM_ROPE,
            stream,
            dims,
            &[
                q_part.arg(),
                q_norm.arg(),
                inv_freq_f64.arg(),
                q_out.arg(),
                gate_out.arg(),
                Arg::U32(u32_of(n_heads)?),
                Arg::U32(u32_of(head_dim)?),
                Arg::U32(u32_of(rope_dim)?),
                pos_ptr.arg(),
                Arg::F32(eps),
                Arg::U32(u32_of(batch)?),
                Arg::U32(u32_of(sk)?),
            ],
        )
    }

    /// Normalize + RoPE `K`, quantize `K` and `V` directly into `Q4_0` KV cache at `*pos_ptr..*pos_ptr+batch`.
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] on shape mismatch or CUDA launch failure.
    pub fn kv_norm_rope_q4_write(
        &self,
        stream: &Stream,
        k_in: &DeviceSlice<f32>,
        v_in: &DeviceSlice<f32>,
        k_norm: &DeviceSlice<f32>,
        inv_freq_f64: &DeviceSlice<u8>,
        k_cache_q4: &mut DeviceSlice<u8>,
        v_cache_q4: &mut DeviceSlice<u8>,
        n_kv_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        pos_ptr: &DeviceSlice<u32>,
        max_seq: usize,
        eps: f32,
        batch: usize,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_kv_norm_rope_q4_write";
        if head_dim != 256 || batch == 0 || pos_ptr.is_empty() || max_seq == 0 {
            return Err(shape(kn, "requires head_dim == 256 and non-empty pos_ptr"));
        }
        exact_len(kn, "k_norm", Some(head_dim), k_norm.len())?;
        exact_len(
            kn,
            "inv_freq_f64",
            Some((rope_dim / 2) * 8),
            inv_freq_f64.len(),
        )?;
        let cache_bytes = n_kv_heads
            .checked_mul(max_seq)
            .and_then(|n| n.checked_mul(BONSAI_KV_Q4_ROW_BYTES));
        exact_len(kn, "k_cache_q4", cache_bytes, k_cache_q4.len())?;
        exact_len(kn, "v_cache_q4", cache_bytes, v_cache_q4.len())?;
        let nkv_el = batch * n_kv_heads * head_dim;
        if k_in.len() < nkv_el || v_in.len() < nkv_el {
            return Err(shape(kn, "k_in or v_in too small"));
        }
        let dims = LaunchDims {
            grid: [u32_of(n_kv_heads)?, u32_of(batch)?, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            KV_NORM_ROPE_Q4,
            stream,
            dims,
            &[
                k_in.arg(),
                v_in.arg(),
                k_norm.arg(),
                inv_freq_f64.arg(),
                k_cache_q4.arg(),
                v_cache_q4.arg(),
                Arg::U32(u32_of(n_kv_heads)?),
                Arg::U32(u32_of(head_dim)?),
                Arg::U32(u32_of(rope_dim)?),
                pos_ptr.arg(),
                Arg::U32(u32_of(max_seq)?),
                Arg::F32(eps),
                Arg::U32(u32_of(batch)?),
            ],
        )
    }

    /// Fused Split-K reduction (`sk >= 1` slices for both `K` and `V`) + `K` RMSNorm +
    /// partial NeoX RoPE + direct `Q4_0` KV cache store at `*pos_ptr..*pos_ptr+batch`.
    /// Bit-for-bit identical to `bonsai_splitk_reduce_f32` followed by
    /// [`Self::kv_norm_rope_q4_write`].
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] on shape mismatch or CUDA launch failure.
    pub fn splitk_kv_norm_rope_q4_write(
        &self,
        stream: &Stream,
        k_part: &DeviceSlice<f32>,
        v_part: &DeviceSlice<f32>,
        k_norm: &DeviceSlice<f32>,
        inv_freq_f64: &DeviceSlice<u8>,
        k_cache_q4: &mut DeviceSlice<u8>,
        v_cache_q4: &mut DeviceSlice<u8>,
        n_kv_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        pos_ptr: &DeviceSlice<u32>,
        max_seq: usize,
        eps: f32,
        batch: usize,
        sk: usize,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_splitk_kv_norm_rope_q4_write";
        if head_dim != 256 || batch == 0 || sk == 0 || pos_ptr.is_empty() || max_seq == 0 {
            return Err(shape(
                kn,
                "requires head_dim == 256, batch > 0, sk > 0, non-empty pos_ptr",
            ));
        }
        exact_len(kn, "k_norm", Some(head_dim), k_norm.len())?;
        exact_len(
            kn,
            "inv_freq_f64",
            Some((rope_dim / 2) * 8),
            inv_freq_f64.len(),
        )?;
        let cache_bytes = n_kv_heads
            .checked_mul(max_seq)
            .and_then(|n| n.checked_mul(BONSAI_KV_Q4_ROW_BYTES));
        exact_len(kn, "k_cache_q4", cache_bytes, k_cache_q4.len())?;
        exact_len(kn, "v_cache_q4", cache_bytes, v_cache_q4.len())?;
        let nkv_el = batch
            .checked_mul(n_kv_heads)
            .and_then(|n| n.checked_mul(head_dim))
            .ok_or(Refusal::Size)?;
        let part_need = sk.checked_mul(nkv_el).ok_or(Refusal::Size)?;
        if k_part.len() < part_need || v_part.len() < part_need {
            return Err(shape(kn, "k_part or v_part too small"));
        }
        let dims = LaunchDims {
            grid: [u32_of(n_kv_heads)?, u32_of(batch)?, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            SPLITK_KV_NORM_ROPE_Q4,
            stream,
            dims,
            &[
                k_part.arg(),
                v_part.arg(),
                k_norm.arg(),
                inv_freq_f64.arg(),
                k_cache_q4.arg(),
                v_cache_q4.arg(),
                Arg::U32(u32_of(n_kv_heads)?),
                Arg::U32(u32_of(head_dim)?),
                Arg::U32(u32_of(rope_dim)?),
                pos_ptr.arg(),
                Arg::U32(u32_of(max_seq)?),
                Arg::F32(eps),
                Arg::U32(u32_of(batch)?),
                Arg::U32(u32_of(sk)?),
            ],
        )
    }

    /// Stage 1 of split-K flash decoding over the `Q4_0` KV cache (`bonsai_gqa_q4_tc_f32`),
    /// writing per-split partials into `part_m`, `part_l`, `part_o` so wide prefill batches can
    /// fuse combine + output gate directly into `FWHT_1024 + Q8_PTQ`.
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] when `n_heads != 6 * n_kv_heads`, `head_dim != 256`,
    /// `n_splits` is not a multiple of 4 or above 512, a buffer is too small, or
    /// the CUDA launch fails.
    pub fn gqa_q4_partials(
        &self,
        stream: &Stream,
        q: &DeviceSlice<f32>,
        k_cache_q4: &DeviceSlice<u8>,
        v_cache_q4: &DeviceSlice<u8>,
        part_m: &mut DeviceSlice<f32>,
        part_l: &mut DeviceSlice<f32>,
        part_o: &mut DeviceSlice<f32>,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        pos_ptr: &DeviceSlice<u32>,
        max_seq: usize,
        n_splits: usize,
        batch: usize,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_gqa_q4_tc";
        if head_dim != 256
            || n_kv_heads == 0
            || n_heads != 6 * n_kv_heads
            || n_splits == 0
            || !n_splits.is_multiple_of(4)
            || n_splits > 512
            || batch == 0
            || pos_ptr.is_empty()
            || max_seq == 0
        {
            return Err(shape(kn, "invalid GQA dims, split count or empty pos_ptr"));
        }
        let bh = batch * n_heads;
        let p_cnt = bh * n_splits;
        if q.len() < bh * head_dim
            || part_m.len() < p_cnt
            || part_l.len() < p_cnt
            || part_o.len() < p_cnt * head_dim
            || k_cache_q4.len() < n_kv_heads * max_seq * BONSAI_KV_Q4_ROW_BYTES
            || v_cache_q4.len() < n_kv_heads * max_seq * BONSAI_KV_Q4_ROW_BYTES
        {
            return Err(shape(kn, "GQA scratch or IO buffer too small"));
        }
        let scale = 1.0_f32 / (256.0_f32).sqrt();
        // A KV head's six query rows a token, 64 to a 4-warp cooperative CTA,
        // using full FP32 MMA accumulators (`bonsai_gqa_q4_tc_f32`) for 100%
        // bitwise batch invariance across B = 1..=256 without FP16 accumulation drift.
        let rows = 6 * batch;
        let q_tiles = rows.div_ceil(64);
        let grid = if batch <= 10 {
            [u32_of(n_kv_heads)?, u32_of(n_splits)?, u32_of(q_tiles)?]
        } else {
            [u32_of(q_tiles)?, u32_of(n_splits)?, u32_of(n_kv_heads)?]
        };
        let dims1 = LaunchDims {
            grid,
            block: [128, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            GQA_Q4_TC,
            stream,
            dims1,
            &[
                q.arg(),
                k_cache_q4.arg(),
                v_cache_q4.arg(),
                part_m.arg(),
                part_l.arg(),
                part_o.arg(),
                Arg::U32(u32_of(n_heads)?),
                Arg::U32(u32_of(n_kv_heads)?),
                Arg::U32(u32_of(max_seq)?),
                pos_ptr.arg(),
                Arg::F32(scale),
                Arg::U32(u32_of(n_splits)?),
                Arg::U32(u32_of(batch)?),
            ],
        )
    }

    /// Split-K flash decoding over the `Q4_0` KV cache, fused with `* sigmoid(gate)`.
    ///
    /// `bonsai_gqa_q4_tc_f32` runs a KV head's query rows (six per token) on tensor
    /// cores, 64 rows to a block and 16 to a warp, over 16-key tiles staged in shared
    /// memory. Four warps to a block and not three: a block of three leaves one of an
    /// SM's four issue paths idle. Split `s` takes the 32-key chunks `s, s + n_splits, ...` by
    /// absolute position, so with the same `n_splits` a row's output is bitwise
    /// the same at every batch size (plain decode and MTP verify agree).
    /// Q, K, V and P are rounded to f16 for the products; sums are f32.
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] when `n_heads != 6 * n_kv_heads`, `head_dim != 256`,
    /// `n_splits` is not a multiple of 4 or above 512, a buffer is too small, or
    /// the CUDA launch fails.
    pub fn gqa_q4_gated(
        &self,
        stream: &Stream,
        q: &DeviceSlice<f32>,
        k_cache_q4: &DeviceSlice<u8>,
        v_cache_q4: &DeviceSlice<u8>,
        gate: &DeviceSlice<f32>,
        part_m: &mut DeviceSlice<f32>,
        part_l: &mut DeviceSlice<f32>,
        part_o: &mut DeviceSlice<f32>,
        out: &mut DeviceSlice<f32>,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        pos_ptr: &DeviceSlice<u32>,
        max_seq: usize,
        n_splits: usize,
        batch: usize,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_gqa_q4_tc";
        let bh = batch.checked_mul(n_heads).ok_or(Refusal::Size)?;
        let io_len = bh.checked_mul(head_dim).ok_or(Refusal::Size)?;
        if gate.len() < io_len || out.len() < io_len {
            return Err(shape(kn, "GQA gate or out buffer too small"));
        }
        self.gqa_q4_partials(
            stream, q, k_cache_q4, v_cache_q4, part_m, part_l, part_o, n_heads, n_kv_heads,
            head_dim, pos_ptr, max_seq, n_splits, batch,
        )?;
        self.combine_v2(
            stream, part_m, part_l, part_o, gate, out, n_heads, head_dim, n_splits, batch,
        )
    }

    /// Split-K flash decoding over the `Q4_0` KV cache, fused with `* sigmoid(gate)` and
    /// direct `Q4_0` activation quantization into `out_q4` (for `blk.64` MTP `attn_output`).
    /// Bit-for-bit identical to [`Self::gqa_q4_gated`] followed by `quantize_x_q4`.
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] on shape mismatch or CUDA launch failure.
    pub fn gqa_q4_gated_quant_q4(
        &self,
        stream: &Stream,
        q: &DeviceSlice<f32>,
        k_cache_q4: &DeviceSlice<u8>,
        v_cache_q4: &DeviceSlice<u8>,
        gate: &DeviceSlice<f32>,
        part_m: &mut DeviceSlice<f32>,
        part_l: &mut DeviceSlice<f32>,
        part_o: &mut DeviceSlice<f32>,
        out_q4: &mut DeviceSlice<u8>,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        pos_ptr: &DeviceSlice<u32>,
        max_seq: usize,
        n_splits: usize,
        batch: usize,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_gqa_q4_gated_quant_q4";
        let bh = batch.checked_mul(n_heads).ok_or(Refusal::Size)?;
        let io_len = bh.checked_mul(head_dim).ok_or(Refusal::Size)?;
        let nb = (n_heads * head_dim) / QK4_0;
        let q4_need = nb
            .checked_mul(batch)
            .and_then(|v| v.checked_mul(Q8_Q4_SLOT_BYTES))
            .ok_or(Refusal::Size)?;
        if gate.len() < io_len || out_q4.len() < q4_need {
            return Err(shape(kn, "GQA gate or out_q4 buffer too small"));
        }
        self.gqa_q4_partials(
            stream, q, k_cache_q4, v_cache_q4, part_m, part_l, part_o, n_heads, n_kv_heads,
            head_dim, pos_ptr, max_seq, n_splits, batch,
        )?;
        let dims = LaunchDims {
            grid: [u32_of(bh)?, 1, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            GQA_COMBINE_GATE_QUANT_Q4,
            stream,
            dims,
            &[
                part_m.arg(),
                part_l.arg(),
                part_o.arg(),
                gate.arg(),
                out_q4.arg(),
                Arg::U32(u32_of(n_heads)?),
                Arg::U32(u32_of(head_dim)?),
                Arg::U32(u32_of(n_splits)?),
                Arg::U32(u32_of(batch)?),
            ],
        )
    }

    #[allow(clippy::too_many_arguments, reason = "mirrors the PTX entry")]
    pub(crate) fn combine_v2(
        &self,
        stream: &Stream,
        part_m: &DeviceSlice<f32>,
        part_l: &DeviceSlice<f32>,
        part_o: &DeviceSlice<f32>,
        gate: &DeviceSlice<f32>,
        out: &mut DeviceSlice<f32>,
        n_heads: usize,
        head_dim: usize,
        n_partials: usize,
        batch: usize,
    ) -> Result<(), Refusal> {
        let dims = LaunchDims {
            grid: [u32_of(batch * n_heads)?, 1, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            GQA_COMBINE_V2,
            stream,
            dims,
            &[
                part_m.arg(),
                part_l.arg(),
                part_o.arg(),
                gate.arg(),
                out.arg(),
                Arg::U32(u32_of(n_heads)?),
                Arg::U32(u32_of(head_dim)?),
                Arg::U32(u32_of(n_partials)?),
                Arg::U32(u32_of(batch)?),
            ],
        )
    }

    /// The first split-K kernel pair (one block per query row and split, one key per
    /// step), kept as the trusted reference for [`Self::gqa_q4_gated`] in tests.
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] on shape mismatch or CUDA launch failure.
    #[cfg(test)]
    pub fn gqa_q4_gated_splitk(
        &self,
        stream: &Stream,
        q: &DeviceSlice<f32>,
        k_cache_q4: &DeviceSlice<u8>,
        v_cache_q4: &DeviceSlice<u8>,
        gate: &DeviceSlice<f32>,
        part_m: &mut DeviceSlice<f32>,
        part_l: &mut DeviceSlice<f32>,
        part_o: &mut DeviceSlice<f32>,
        out: &mut DeviceSlice<f32>,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        pos_ptr: &DeviceSlice<u32>,
        max_seq: usize,
        n_splits: usize,
        batch: usize,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_gqa_q4_gated";
        if head_dim != 256
            || n_heads == 0
            || n_kv_heads == 0
            || !n_heads.is_multiple_of(n_kv_heads)
            || n_splits == 0
            || batch == 0
            || pos_ptr.is_empty()
            || max_seq == 0
        {
            return Err(shape(kn, "invalid GQA dims or empty pos_ptr"));
        }
        let bh = batch * n_heads;
        let p_cnt = bh * n_splits;
        if q.len() < bh * head_dim
            || gate.len() < bh * head_dim
            || out.len() < bh * head_dim
            || part_m.len() < p_cnt
            || part_l.len() < p_cnt
            || part_o.len() < p_cnt * head_dim
        {
            return Err(shape(kn, "GQA scratch or IO buffer too small"));
        }
        let scale = 1.0_f32 / (256.0_f32).sqrt();
        let dims1 = LaunchDims {
            grid: [u32_of(bh)?, u32_of(n_splits)?, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            GQA_Q4_SPLITK,
            stream,
            dims1,
            &[
                q.arg(),
                k_cache_q4.arg(),
                v_cache_q4.arg(),
                part_m.arg(),
                part_l.arg(),
                part_o.arg(),
                Arg::U32(u32_of(n_heads)?),
                Arg::U32(u32_of(n_kv_heads)?),
                Arg::U32(u32_of(head_dim)?),
                pos_ptr.arg(),
                Arg::U32(u32_of(max_seq)?),
                Arg::F32(scale),
                Arg::U32(u32_of(n_splits)?),
                Arg::U32(u32_of(batch)?),
            ],
        )?;

        let dims2 = LaunchDims {
            grid: [u32_of(bh)?, 1, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            GQA_COMBINE_GATE,
            stream,
            dims2,
            &[
                part_m.arg(),
                part_l.arg(),
                part_o.arg(),
                gate.arg(),
                out.arg(),
                Arg::U32(u32_of(n_heads)?),
                Arg::U32(u32_of(head_dim)?),
                Arg::U32(u32_of(n_splits)?),
                Arg::U32(u32_of(batch)?),
            ],
        )
    }

    /// Fused MTP input fusion `[RMSNorm(embd, enorm), RMSNorm(h_prev, hnorm)]`.
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] on shape mismatch or CUDA launch failure.
    pub fn mtp_concat_norm(
        &self,
        stream: &Stream,
        embd: &DeviceSlice<f32>,
        h_prev: &DeviceSlice<f32>,
        enorm: &DeviceSlice<f32>,
        hnorm: &DeviceSlice<f32>,
        out: &mut DeviceSlice<f32>,
        hidden: usize,
        eps: f32,
        batch: usize,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_mtp_concat_norm";
        if hidden == 0 || batch == 0 {
            return Err(shape(kn, "hidden and batch must be non-zero"));
        }
        exact_len(kn, "enorm", Some(hidden), enorm.len())?;
        exact_len(kn, "hnorm", Some(hidden), hnorm.len())?;
        if embd.len() < batch * hidden
            || h_prev.len() < batch * hidden
            || out.len() < batch * 2 * hidden
        {
            return Err(shape(kn, "MTP concat buffer too small"));
        }
        let dims = LaunchDims {
            grid: [2, u32_of(batch)?, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            MTP_CONCAT_NORM,
            stream,
            dims,
            &[
                embd.arg(),
                h_prev.arg(),
                enorm.arg(),
                hnorm.arg(),
                out.arg(),
                Arg::U32(u32_of(hidden)?),
                Arg::F32(eps),
                Arg::U32(u32_of(batch)?),
            ],
        )
    }

    /// Fused MTP input fusion `[RMSNorm(embd, enorm), RMSNorm(h_prev, hnorm)]` + direct
    /// `Q4_0` activation quantization for `eh_proj` (`hidden == 5120`) in ONE launch.
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] on shape mismatch or CUDA launch failure.
    pub fn mtp_concat_norm_quant_q4(
        &self,
        stream: &Stream,
        embd: &DeviceSlice<f32>,
        h_prev: &DeviceSlice<f32>,
        enorm: &DeviceSlice<f32>,
        hnorm: &DeviceSlice<f32>,
        out_q4: &mut DeviceSlice<u8>,
        hidden: usize,
        eps: f32,
        batch: usize,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_mtp_concat_norm_quant_q4";
        if hidden != 5120 || batch == 0 {
            return Err(shape(kn, "requires hidden == 5120 and batch > 0"));
        }
        exact_len(kn, "enorm", Some(hidden), enorm.len())?;
        exact_len(kn, "hnorm", Some(hidden), hnorm.len())?;
        let nb_concat = (2 * hidden) / QK4_0;
        let q4_need = nb_concat
            .checked_mul(batch)
            .and_then(|v| v.checked_mul(Q8_Q4_SLOT_BYTES))
            .ok_or(Refusal::Size)?;
        if embd.len() < batch * hidden || h_prev.len() < batch * hidden || out_q4.len() < q4_need {
            return Err(shape(kn, "MTP concat/quant buffer too small"));
        }
        let dims = LaunchDims {
            grid: [2, u32_of(batch)?, 1],
            block: [512, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            MTP_CONCAT_NORM_QUANT_Q4,
            stream,
            dims,
            &[
                embd.arg(),
                h_prev.arg(),
                enorm.arg(),
                hnorm.arg(),
                out_q4.arg(),
                Arg::U32(u32_of(hidden)?),
                Arg::F32(eps),
                Arg::U32(u32_of(batch)?),
            ],
        )
    }

    /// Two-stage GPU argmax over `batch` logit rows of length `vocab`.
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] on shape mismatch or CUDA launch failure.
    pub fn argmax(
        &self,
        stream: &Stream,
        logits: &DeviceSlice<f32>,
        blk_val: &mut DeviceSlice<f32>,
        blk_idx: &mut DeviceSlice<u32>,
        out_ids: &mut DeviceSlice<u32>,
        vocab: usize,
        batch: usize,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_argmax";
        if vocab == 0 || batch == 0 {
            return Err(shape(kn, "vocab and batch must be non-zero"));
        }
        if logits.len() < batch * vocab
            || blk_val.len() < batch * ARGMAX_STAGE1_BLOCKS
            || blk_idx.len() < batch * ARGMAX_STAGE1_BLOCKS
            || out_ids.len() < batch
        {
            return Err(shape(kn, "argmax buffer too small"));
        }
        let dims1 = LaunchDims {
            grid: [u32_of(ARGMAX_STAGE1_BLOCKS)?, u32_of(batch)?, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            ARGMAX_S1,
            stream,
            dims1,
            &[
                logits.arg(),
                blk_val.arg(),
                blk_idx.arg(),
                Arg::U32(u32_of(vocab)?),
                Arg::U32(u32_of(batch)?),
            ],
        )?;
        let dims2 = LaunchDims {
            grid: [u32_of(batch)?, 1, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            ARGMAX_S2,
            stream,
            dims2,
            &[
                blk_val.arg(),
                blk_idx.arg(),
                out_ids.arg(),
                Arg::U32(u32_of(ARGMAX_STAGE1_BLOCKS)?),
                Arg::U32(u32_of(batch)?),
            ],
        )
    }

    /// Two-stage GPU argmax (`batch == 1`) fused with shortlist ID mapping and MTP
    /// token/position chaining (`tok_ids[dst_slot] = mtp_tok[0] = shortlist_ids[argmax]`,
    /// `mtp_pos_dev[0] = pos_dev[0] + pos_delta`). Eliminates separate `map_tok` and
    /// `mtp_chain_tok` launches on every speculative draft step.
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] on shape mismatch or CUDA launch failure.
    pub fn argmax_map_chain(
        &self,
        stream: &Stream,
        logits: &DeviceSlice<f32>,
        blk_val: &mut DeviceSlice<f32>,
        blk_idx: &mut DeviceSlice<u32>,
        shortlist_ids: &DeviceSlice<u32>,
        tok_ids: &mut DeviceSlice<u32>,
        dst_slot: usize,
        mtp_tok: &mut DeviceSlice<u32>,
        mtp_pos_dev: &mut DeviceSlice<u32>,
        pos_dev: &DeviceSlice<u32>,
        pos_delta: usize,
        vocab: usize,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_argmax_map_chain";
        if vocab == 0 {
            return Err(shape(kn, "vocab must be non-zero"));
        }
        if logits.len() < vocab
            || blk_val.len() < ARGMAX_STAGE1_BLOCKS
            || blk_idx.len() < ARGMAX_STAGE1_BLOCKS
            || shortlist_ids.len() < vocab
            || dst_slot >= tok_ids.len()
            || mtp_tok.is_empty()
            || mtp_pos_dev.is_empty()
            || pos_dev.is_empty()
        {
            return Err(shape(kn, "argmax_map_chain buffer too small"));
        }
        let dims1 = LaunchDims {
            grid: [u32_of(ARGMAX_STAGE1_BLOCKS)?, 1, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            ARGMAX_S1,
            stream,
            dims1,
            &[
                logits.arg(),
                blk_val.arg(),
                blk_idx.arg(),
                Arg::U32(u32_of(vocab)?),
                Arg::U32(1),
            ],
        )?;
        let dims2 = LaunchDims {
            grid: [1, 1, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            ARGMAX_S2_MAP_CHAIN,
            stream,
            dims2,
            &[
                blk_val.arg(),
                blk_idx.arg(),
                shortlist_ids.arg(),
                tok_ids.arg(),
                Arg::U32(u32_of(dst_slot)?),
                mtp_tok.arg(),
                mtp_pos_dev.arg(),
                pos_dev.arg(),
                Arg::U32(u32_of(pos_delta)?),
                Arg::U32(u32_of(ARGMAX_STAGE1_BLOCKS)?),
            ],
        )
    }

    /// Copy `n` `f32` elements on GPU from `src[src_off..src_off+n]` to `dst[dst_off..dst_off+n]`.
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] on bounds violation or CUDA launch failure.
    pub fn copy_f32(
        &self,
        stream: &Stream,
        dst: &mut DeviceSlice<f32>,
        src: &DeviceSlice<f32>,
        dst_off: usize,
        src_off: usize,
        n: usize,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_copy_f32";
        if n == 0
            || dst_off.checked_add(n).is_none_or(|e| e > dst.len())
            || src_off.checked_add(n).is_none_or(|e| e > src.len())
        {
            return Err(shape(kn, "copy_f32 out of bounds"));
        }
        let dims = LaunchDims::linear(u32_of(n.div_ceil(256))?, 256);
        self.go(
            COPY_F32,
            stream,
            dims,
            &[
                dst.arg(),
                src.arg(),
                Arg::U32(u32_of(dst_off)?),
                Arg::U32(u32_of(src_off)?),
                Arg::U32(u32_of(n)?),
            ],
        )
    }

    /// Zero `n` `f32` elements on GPU starting at index 0 of `dst`.
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] on bounds violation or CUDA launch failure.
    pub fn zero_f32(
        &self,
        stream: &Stream,
        dst: &mut DeviceSlice<f32>,
        n: usize,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_zero_f32";
        if n == 0 || n > dst.len() {
            return Err(shape(kn, "zero_f32 out of bounds"));
        }
        let dims = LaunchDims::linear(u32_of(n.div_ceil(256))?, 256);
        self.go(ZERO_F32, stream, dims, &[dst.arg(), Arg::U32(u32_of(n)?)])
    }

    /// The `ssm_alpha` and `ssm_beta` GEMVs and the GDN decay and beta gates in one
    /// launch, some value heads and tokens to a CTA: the weights are read once for a
    /// CTA's tokens and `x` once for its heads. A (head, token) pair's two sums are made
    /// in one order whatever the batch and whatever the CTA holds, so a token's gates are
    /// the same bits at every batch size; how much a CTA holds is picked for speed.
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] on shape mismatch or CUDA launch failure.
    pub fn gdn_alpha_beta_decay(
        &self,
        stream: &Stream,
        w_alpha: &DeviceSlice<f32>,
        w_beta: &DeviceSlice<f32>,
        x: &DeviceSlice<f32>,
        ssm_a: &DeviceSlice<f32>,
        dt_bias: &DeviceSlice<f32>,
        decay_out: &mut DeviceSlice<f32>,
        beta_out: &mut DeviceSlice<f32>,
        nv: usize,
        k: usize,
        batch: usize,
    ) -> Result<(), Refusal> {
        self.gdn_alpha_beta_decay_shaped(
            GateShape::for_batch(batch),
            stream,
            w_alpha,
            w_beta,
            x,
            ssm_a,
            dt_bias,
            decay_out,
            beta_out,
            nv,
            k,
            batch,
        )
    }

    /// [`Self::gdn_alpha_beta_decay`] with the CTA's heads and tokens named.
    fn gdn_alpha_beta_decay_shaped(
        &self,
        gate_shape: GateShape,
        stream: &Stream,
        w_alpha: &DeviceSlice<f32>,
        w_beta: &DeviceSlice<f32>,
        x: &DeviceSlice<f32>,
        ssm_a: &DeviceSlice<f32>,
        dt_bias: &DeviceSlice<f32>,
        decay_out: &mut DeviceSlice<f32>,
        beta_out: &mut DeviceSlice<f32>,
        nv: usize,
        k: usize,
        batch: usize,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_gdn_alpha_beta_decay";
        if nv == 0 || k == 0 || !k.is_multiple_of(4) || batch == 0 {
            return Err(shape(kn, "invalid nv, k (multiple of 4), or batch"));
        }
        exact_len(kn, "w_alpha", nv.checked_mul(k), w_alpha.len())?;
        exact_len(kn, "w_beta", nv.checked_mul(k), w_beta.len())?;
        exact_len(kn, "ssm_a", Some(nv), ssm_a.len())?;
        exact_len(kn, "dt_bias", Some(nv), dt_bias.len())?;
        let tot = nv.checked_mul(batch).ok_or(Refusal::Size)?;
        if x.len() < batch.checked_mul(k).ok_or(Refusal::Size)?
            || decay_out.len() < tot
            || beta_out.len() < tot
        {
            return Err(shape(kn, "x or out buffer too small"));
        }
        let (kernel, heads, tokens) = gate_shape.kernel_heads_tokens();
        let dims = LaunchDims {
            grid: [
                u32_of(nv.div_ceil(heads))?,
                u32_of(batch.div_ceil(tokens))?,
                1,
            ],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            kernel,
            stream,
            dims,
            &[
                w_alpha.arg(),
                w_beta.arg(),
                x.arg(),
                ssm_a.arg(),
                dt_bias.arg(),
                decay_out.arg(),
                beta_out.arg(),
                Arg::U32(u32_of(nv)?),
                Arg::U32(u32_of(k)?),
                Arg::U32(u32_of(batch)?),
            ],
        )
    }

    /// Wide-prefill TF32 Tensor Core `ssm_alpha` + `ssm_beta` GEMM and GDN decay/beta gates.
    /// For `nv <= 48`, dispatches the Split-K `M=64, N=48` kernel (`bonsai_gdn_abd_m64_n48_sk`,
    /// reading `x` once for all 48 heads and `w` once per 64 tokens, 100 regs, 0 spills) plus
    /// `bonsai_gdn_abd_reduce_f32` using caller-supplied scratch `part_buf` (`>= sk * batch * 96`);
    /// for `nv > 48`, falls back to `bonsai_gdn_alpha_beta_decay_tf32_f32`.
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] on shape mismatch or CUDA launch failure.
    pub fn gdn_alpha_beta_decay_tf32(
        &self,
        stream: &Stream,
        w_alpha: &DeviceSlice<f32>,
        w_beta: &DeviceSlice<f32>,
        x: &DeviceSlice<f32>,
        ssm_a: &DeviceSlice<f32>,
        dt_bias: &DeviceSlice<f32>,
        part_buf: &mut DeviceSlice<f32>,
        decay_out: &mut DeviceSlice<f32>,
        beta_out: &mut DeviceSlice<f32>,
        nv: usize,
        k: usize,
        batch: usize,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_gdn_alpha_beta_decay_tf32";
        if nv == 0 || k == 0 || !k.is_multiple_of(4) || batch == 0 {
            return Err(shape(kn, "invalid nv, k (multiple of 4), or batch"));
        }
        exact_len(kn, "w_alpha", nv.checked_mul(k), w_alpha.len())?;
        exact_len(kn, "w_beta", nv.checked_mul(k), w_beta.len())?;
        exact_len(kn, "ssm_a", Some(nv), ssm_a.len())?;
        exact_len(kn, "dt_bias", Some(nv), dt_bias.len())?;
        let tot = nv.checked_mul(batch).ok_or(Refusal::Size)?;
        if x.len() < batch.checked_mul(k).ok_or(Refusal::Size)?
            || decay_out.len() < tot
            || beta_out.len() < tot
        {
            return Err(shape(kn, "x or out buffer too small"));
        }
        if nv <= 48 {
            let sk = k.div_ceil(32).clamp(1, 32);
            let need_part = sk
                .checked_mul(batch)
                .and_then(|n| n.checked_mul(96))
                .ok_or(Refusal::Size)?;
            if part_buf.len() < need_part {
                return Err(shape(kn, "part_buf too small for split-K ABD partials"));
            }
            let dims1 = LaunchDims {
                grid: [u32_of(batch.div_ceil(64))?, u32_of(sk)?, 1],
                block: [192, 1, 1],
                shared_mem_bytes: 0,
            };
            self.go(
                GDN_ABD_M64_N48_SK,
                stream,
                dims1,
                &[
                    x.arg(),
                    w_alpha.arg(),
                    w_beta.arg(),
                    part_buf.arg(),
                    Arg::U32(u32_of(k)?),
                    Arg::U32(u32_of(nv)?),
                    Arg::U32(u32_of(batch)?),
                ],
            )?;
            let dims2 = LaunchDims {
                grid: [u32_of(tot.div_ceil(128))?, 1, 1],
                block: [128, 1, 1],
                shared_mem_bytes: 0,
            };
            return self.go(
                GDN_ABD_REDUCE,
                stream,
                dims2,
                &[
                    part_buf.arg(),
                    ssm_a.arg(),
                    dt_bias.arg(),
                    decay_out.arg(),
                    beta_out.arg(),
                    Arg::U32(u32_of(nv)?),
                    Arg::U32(u32_of(batch)?),
                    Arg::U32(u32_of(sk)?),
                ],
            );
        }
        let dims = LaunchDims {
            grid: [u32_of(nv.div_ceil(8))?, u32_of(batch.div_ceil(16))?, 1],
            block: [128, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            GDN_ALPHA_BETA_DECAY_TF32,
            stream,
            dims,
            &[
                x.arg(),
                w_alpha.arg(),
                w_beta.arg(),
                ssm_a.arg(),
                dt_bias.arg(),
                decay_out.arg(),
                beta_out.arg(),
                Arg::U32(u32_of(k)?),
                Arg::U32(u32_of(nv)?),
                Arg::U32(u32_of(batch)?),
            ],
        )
    }

    /// Batched causal depthwise `conv1d(k=4) + SiLU` over `0..batch`, a thread a channel and
    /// sixteen tokens to a CTA: an output needs only its token's `x` and the three before
    /// it, so a CTA takes those three from the batch's own rows (the first CTA from
    /// `conv_hist`) and issues up to eight tokens' loads together. The first CTA alone reads
    /// `conv_hist` and alone stores the new one. Optionally records `conv_hist_snap`
    /// (post-`t=0`) and `replay_qkv`. A token's output is the same bits at every batch size.
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] on shape mismatch or CUDA launch failure.
    pub fn gdn_conv_silu_batch(
        &self,
        stream: &Stream,
        qkv_b: &DeviceSlice<f32>,
        conv_hist: &mut DeviceSlice<f32>,
        conv_w: &DeviceSlice<f32>,
        conv_out_b: &mut DeviceSlice<f32>,
        conv_hist_snap: &mut DeviceSlice<f32>,
        replay_qkv: &mut DeviceSlice<f32>,
        channels: usize,
        batch: usize,
        mode: GdnRecMode,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_gdn_conv_silu_batch";
        if channels == 0 || batch == 0 || mode == GdnRecMode::PingPongNoY {
            return Err(shape(
                kn,
                "channels and batch must be non-zero; PingPongNoY is only for gdn_step_tiled_batch_v5",
            ));
        }
        let bc = batch.checked_mul(channels).ok_or(Refusal::Size)?;
        exact_len(kn, "conv_hist", channels.checked_mul(3), conv_hist.len())?;
        exact_len(kn, "conv_w", channels.checked_mul(4), conv_w.len())?;
        if qkv_b.len() < bc || conv_out_b.len() < bc {
            return Err(shape(kn, "qkv_b or conv_out_b too small"));
        }
        if mode != GdnRecMode::Normal && conv_hist_snap.len() < 3 * channels {
            return Err(shape(kn, "conv_hist_snap too small"));
        }
        if mode == GdnRecMode::RecordSpec && replay_qkv.len() < batch.saturating_sub(1) * channels {
            return Err(shape(kn, "replay_qkv too small"));
        }
        if mode == GdnRecMode::PingPong && replay_qkv.len() < bc {
            return Err(shape(kn, "replay_qkv too small for PingPong"));
        }
        let dims = LaunchDims {
            grid: [
                u32_of(channels.div_ceil(256))?,
                u32_of(batch.div_ceil(16))?,
                1,
            ],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            GDN_CONV_SILU_BATCH,
            stream,
            dims,
            &[
                qkv_b.arg(),
                conv_hist.arg(),
                conv_w.arg(),
                conv_out_b.arg(),
                conv_hist_snap.arg(),
                replay_qkv.arg(),
                Arg::U32(u32_of(channels)?),
                Arg::U32(u32_of(batch)?),
                Arg::U32(mode as u32),
            ],
        )
    }

    /// Fused Split-K reduction (`sk >= 1` slices of `batch * channels`) + causal depthwise
    /// `conv1d(k=4) + SiLU` + optional speculative snapshot/replay recording. Bit-for-bit
    /// identical to `bonsai_splitk_reduce_f32` followed by [`Self::gdn_conv_silu_batch`].
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] on shape mismatch or CUDA launch failure.
    pub fn gdn_splitk_conv_silu_batch(
        &self,
        stream: &Stream,
        part_b: &DeviceSlice<f32>,
        conv_hist: &mut DeviceSlice<f32>,
        conv_w: &DeviceSlice<f32>,
        conv_out_b: &mut DeviceSlice<f32>,
        conv_hist_snap: &mut DeviceSlice<f32>,
        replay_qkv: &mut DeviceSlice<f32>,
        channels: usize,
        batch: usize,
        mode: GdnRecMode,
        sk: usize,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_gdn_splitk_conv_silu_batch";
        if channels == 0 || batch == 0 || sk == 0 || mode == GdnRecMode::PingPongNoY {
            return Err(shape(
                kn,
                "channels, batch, and sk must be non-zero; PingPongNoY is only for gdn_step_tiled_batch_v5",
            ));
        }
        let bc = batch.checked_mul(channels).ok_or(Refusal::Size)?;
        let part_need = sk.checked_mul(bc).ok_or(Refusal::Size)?;
        exact_len(kn, "conv_hist", channels.checked_mul(3), conv_hist.len())?;
        exact_len(kn, "conv_w", channels.checked_mul(4), conv_w.len())?;
        if part_b.len() < part_need || conv_out_b.len() < bc {
            return Err(shape(kn, "part_b or conv_out_b too small"));
        }
        if mode != GdnRecMode::Normal && conv_hist_snap.len() < 3 * channels {
            return Err(shape(kn, "conv_hist_snap too small"));
        }
        if mode == GdnRecMode::RecordSpec && replay_qkv.len() < batch.saturating_sub(1) * channels {
            return Err(shape(kn, "replay_qkv too small"));
        }
        if mode == GdnRecMode::PingPong && replay_qkv.len() < bc {
            return Err(shape(kn, "replay_qkv too small for PingPong"));
        }
        let dims = LaunchDims {
            grid: [
                u32_of(channels.div_ceil(256))?,
                u32_of(batch.div_ceil(16))?,
                1,
            ],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            GDN_SPLITK_CONV_SILU_BATCH,
            stream,
            dims,
            &[
                part_b.arg(),
                conv_hist.arg(),
                conv_w.arg(),
                conv_out_b.arg(),
                conv_hist_snap.arg(),
                replay_qkv.arg(),
                Arg::U32(u32_of(channels)?),
                Arg::U32(u32_of(batch)?),
                Arg::U32(mode as u32),
                Arg::U32(u32_of(sk)?),
            ],
        )
    }

    /// Batched zero-copy Q & K L2-normalization directly from `conv_out_b` (`head_dim == 128`).
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] on shape mismatch or CUDA launch failure.
    pub fn gdn_qk_l2norm_batch(
        &self,
        stream: &Stream,
        conv_out_b: &DeviceSlice<f32>,
        q_norm_b: &mut DeviceSlice<f32>,
        k_norm_b: &mut DeviceSlice<f32>,
        conv_c: usize,
        nk: usize,
        head_dim: usize,
        eps: f32,
        q_scale: f32,
        batch: usize,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_gdn_qk_l2norm_batch";
        if head_dim != 128 || nk == 0 || batch == 0 || conv_c < 2 * nk * head_dim {
            return Err(shape(
                kn,
                "requires head_dim == 128, nk > 0, conv_c >= 2*nk*hd",
            ));
        }
        let bqk = batch * nk * head_dim;
        if conv_out_b.len() < batch * conv_c || q_norm_b.len() < bqk || k_norm_b.len() < bqk {
            return Err(shape(kn, "conv_out_b/q_norm_b/k_norm_b too small"));
        }
        let dims = LaunchDims {
            grid: [u32_of(2 * nk)?, u32_of(batch)?, 1],
            block: [32, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            GDN_QK_L2NORM_BATCH,
            stream,
            dims,
            &[
                conv_out_b.arg(),
                q_norm_b.arg(),
                k_norm_b.arg(),
                Arg::U32(u32_of(conv_c)?),
                Arg::U32(u32_of(nk)?),
                Arg::U32(u32_of(head_dim)?),
                Arg::F32(eps),
                Arg::F32(q_scale),
                Arg::U32(u32_of(batch)?),
            ],
        )
    }

    /// Batched register-resident Qwen3.5 GDN recurrence (`head_dim == 128`) across `0..batch`.
    /// Loads `ssm_state` ONCE, optionally snapshots post-`t=0` state directly from registers,
    /// reads `V` directly from `conv_out_b`, and stores final `ssm_state` ONCE.
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] on shape mismatch or CUDA launch failure.
    pub fn gdn_step_tiled_batch(
        &self,
        stream: &Stream,
        state: &mut DeviceSlice<f32>,
        state_snap: &mut DeviceSlice<f32>,
        q_b: &DeviceSlice<f32>,
        k_b: &DeviceSlice<f32>,
        conv_out_b: &DeviceSlice<f32>,
        decay_b: &DeviceSlice<f32>,
        beta_b: &DeviceSlice<f32>,
        y_b: &mut DeviceSlice<f32>,
        conv_c: usize,
        nk: usize,
        nv: usize,
        head_dim: usize,
        batch: usize,
        mode: GdnRecMode,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_gdn_step_tiled_batch";
        let qk_len = nk * head_dim;
        if head_dim != 128
            || nk == 0
            || nv == 0
            || !nv.is_multiple_of(nk)
            || batch == 0
            || conv_c < 2 * qk_len + nv * head_dim
            || mode == GdnRecMode::PingPongNoY
        {
            return Err(shape(kn, "invalid GDN batch dims or unsupported mode"));
        }
        let slen = nv
            .checked_mul(head_dim)
            .and_then(|n| n.checked_mul(head_dim));
        exact_len(kn, "state", slen, state.len())?;
        if mode != GdnRecMode::Normal {
            exact_len(kn, "state_snap", slen, state_snap.len())?;
        }
        let dec_toks = if mode == GdnRecMode::ReplayFromSnap {
            batch + 1
        } else {
            batch
        };
        if q_b.len() < batch * qk_len
            || k_b.len() < batch * qk_len
            || conv_out_b.len() < batch * conv_c
            || decay_b.len() < dec_toks * nv
            || beta_b.len() < dec_toks * nv
            || y_b.len() < batch * nv * head_dim
        {
            return Err(shape(kn, "batched GDN input/output buffer too small"));
        }
        let dims = LaunchDims {
            grid: [u32_of(nv)?, 8, 1],
            block: [128, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            GDN_STEP_TILED_BATCH_V4,
            stream,
            dims,
            &[
                state.arg(),
                state_snap.arg(),
                q_b.arg(),
                k_b.arg(),
                conv_out_b.arg(),
                decay_b.arg(),
                beta_b.arg(),
                y_b.arg(),
                Arg::U32(u32_of(conv_c)?),
                Arg::U32(u32_of(qk_len)?),
                Arg::U32(u32_of(nk)?),
                Arg::U32(u32_of(nv)?),
                Arg::U32(u32_of(head_dim)?),
                Arg::U32(u32_of(batch)?),
                Arg::U32(mode as u32),
            ],
        )
    }

    /// Batched register-resident GDN recurrence (`head_dim == 128`) with fused bit-exact
    /// Q & K L2-normalization directly from `conv_out_b` (eliminates `gdn_qk_l2norm_batch`)
    /// plus [`GdnRecMode::PingPongNoY`] skipping Q norm, `S*q`, and `y_b` stores on rollback.
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] on shape mismatch or CUDA launch failure.
    pub fn gdn_step_tiled_batch_v5(
        &self,
        stream: &Stream,
        state: &mut DeviceSlice<f32>,
        state_snap: &mut DeviceSlice<f32>,
        conv_out_b: &DeviceSlice<f32>,
        decay_b: &DeviceSlice<f32>,
        beta_b: &DeviceSlice<f32>,
        y_b: &mut DeviceSlice<f32>,
        conv_c: usize,
        nk: usize,
        nv: usize,
        head_dim: usize,
        eps: f32,
        q_scale: f32,
        batch: usize,
        mode: GdnRecMode,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_gdn_step_tiled_batch_v5";
        let qk_len = nk * head_dim;
        if head_dim != 128
            || nk == 0
            || nv == 0
            || !nv.is_multiple_of(nk)
            || batch == 0
            || conv_c < 2 * qk_len + nv * head_dim
        {
            return Err(shape(kn, "invalid GDN v5 batch dims"));
        }
        let slen = nv
            .checked_mul(head_dim)
            .and_then(|n| n.checked_mul(head_dim));
        exact_len(kn, "state", slen, state.len())?;
        if mode != GdnRecMode::Normal {
            exact_len(kn, "state_snap", slen, state_snap.len())?;
        }
        let dec_toks = if mode == GdnRecMode::ReplayFromSnap {
            batch + 1
        } else {
            batch
        };
        if conv_out_b.len() < batch * conv_c
            || decay_b.len() < dec_toks * nv
            || beta_b.len() < dec_toks * nv
            || (mode != GdnRecMode::PingPongNoY && y_b.len() < batch * nv * head_dim)
        {
            return Err(shape(kn, "batched GDN v5 input/output buffer too small"));
        }
        let dims = LaunchDims {
            grid: [u32_of(nv)?, 8, 1],
            block: [128, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            GDN_STEP_TILED_BATCH_V5,
            stream,
            dims,
            &[
                state.arg(),
                state_snap.arg(),
                conv_out_b.arg(),
                decay_b.arg(),
                beta_b.arg(),
                y_b.arg(),
                Arg::U32(u32_of(conv_c)?),
                Arg::U32(u32_of(qk_len)?),
                Arg::U32(u32_of(nk)?),
                Arg::U32(u32_of(nv)?),
                Arg::U32(u32_of(head_dim)?),
                Arg::F32(eps),
                Arg::F32(q_scale),
                Arg::U32(u32_of(batch)?),
                Arg::U32(mode as u32),
            ],
        )
    }

    /// Two-stage chunkwise WY TF32 Tensor Core GDN recurrence (`head_dim == 128`,
    /// chunk size `32`) for prefill batches without speculative state snapshots.
    ///
    /// Stage 1 (`bonsai_gdn_wy_prep_tf32_f32`) processes all `(nv, ceil(batch / 32))`
    /// chunks in parallel to build `A_w`, `A_v`, causal `P`, and chunk decay factors.
    /// Stage 2 (`bonsai_gdn_wy_state_tf32_f32`) keeps each head's `32x128` state tile
    /// in FP32 registers across chunks (`grid = (nv, 4, 1)`).
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] on shape mismatch or CUDA launch failure.
    pub fn gdn_step_wy_tf32_batch(
        &self,
        stream: &Stream,
        state: &mut DeviceSlice<f32>,
        q_b: &DeviceSlice<f32>,
        k_b: &DeviceSlice<f32>,
        conv_out_b: &DeviceSlice<f32>,
        decay_b: &DeviceSlice<f32>,
        beta_b: &DeviceSlice<f32>,
        wy_aw: &mut DeviceSlice<f32>,
        wy_av: &mut DeviceSlice<f32>,
        wy_p: &mut DeviceSlice<f32>,
        wy_g: &mut DeviceSlice<f32>,
        y_b: &mut DeviceSlice<f32>,
        conv_c: usize,
        nk: usize,
        nv: usize,
        head_dim: usize,
        batch: usize,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_gdn_wy_tf32_batch";
        let qk_len = nk * head_dim;
        if head_dim != 128
            || nk == 0
            || nv == 0
            || !nv.is_multiple_of(nk)
            || batch == 0
            || conv_c < 2 * qk_len + nv * head_dim
        {
            return Err(shape(kn, "invalid GDN WY batch dims"));
        }
        let slen = nv
            .checked_mul(head_dim)
            .and_then(|n| n.checked_mul(head_dim));
        exact_len(kn, "state", slen, state.len())?;
        let n_chunks = batch.div_ceil(32);
        let chunk_slots = nv.checked_mul(n_chunks).ok_or(Refusal::Size)?;
        let mat_need = chunk_slots.checked_mul(32 * 128).ok_or(Refusal::Size)?;
        let p_need = chunk_slots.checked_mul(32 * 32).ok_or(Refusal::Size)?;
        let g_need = chunk_slots.checked_mul(64).ok_or(Refusal::Size)?;
        if q_b.len() < batch * qk_len
            || k_b.len() < batch * qk_len
            || conv_out_b.len() < batch * conv_c
            || decay_b.len() < batch * nv
            || beta_b.len() < batch * nv
            || y_b.len() < batch * nv * head_dim
            || wy_aw.len() < mat_need
            || wy_av.len() < mat_need
            || wy_p.len() < p_need
            || wy_g.len() < g_need
        {
            return Err(shape(kn, "GDN WY batch buffer too small"));
        }
        let dims_prep = LaunchDims {
            grid: [u32_of(nv)?, u32_of(n_chunks)?, 1],
            block: [128, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            GDN_WY_PREP_TF32,
            stream,
            dims_prep,
            &[
                q_b.arg(),
                k_b.arg(),
                conv_out_b.arg(),
                decay_b.arg(),
                beta_b.arg(),
                wy_aw.arg(),
                wy_av.arg(),
                wy_p.arg(),
                wy_g.arg(),
                Arg::U32(u32_of(conv_c)?),
                Arg::U32(u32_of(qk_len)?),
                Arg::U32(u32_of(nk)?),
                Arg::U32(u32_of(nv)?),
                Arg::U32(u32_of(batch)?),
            ],
        )?;
        let dims_state = LaunchDims {
            grid: [u32_of(nv)?, 4, 1],
            block: [128, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            GDN_WY_STATE_TF32,
            stream,
            dims_state,
            &[
                state.arg(),
                q_b.arg(),
                k_b.arg(),
                wy_aw.arg(),
                wy_av.arg(),
                wy_p.arg(),
                wy_g.arg(),
                y_b.arg(),
                Arg::U32(u32_of(qk_len)?),
                Arg::U32(u32_of(nk)?),
                Arg::U32(u32_of(nv)?),
                Arg::U32(u32_of(batch)?),
            ],
        )
    }

    /// Batched `RMSNorm(y) * w * SiLU(z)` across `(nv, batch)` (`head_dim == 128`).
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] on shape mismatch or CUDA launch failure.
    pub fn gdn_norm_gate_batch(
        &self,
        stream: &Stream,
        y_b: &DeviceSlice<f32>,
        z_b: &DeviceSlice<f32>,
        w: &DeviceSlice<f32>,
        out_b: &mut DeviceSlice<f32>,
        nv: usize,
        head_dim: usize,
        eps: f32,
        batch: usize,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_gdn_norm_gate_batch";
        if head_dim != 128 || nv == 0 || batch == 0 {
            return Err(shape(kn, "requires head_dim == 128, nv > 0, batch > 0"));
        }
        exact_len(kn, "w", Some(head_dim), w.len())?;
        let tot = batch * nv * head_dim;
        if y_b.len() < tot || z_b.len() < tot || out_b.len() < tot {
            return Err(shape(kn, "y_b/z_b/out_b too small"));
        }
        let dims = LaunchDims {
            grid: [u32_of(nv)?, u32_of(batch)?, 1],
            block: [32, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            GDN_NORM_GATE_BATCH,
            stream,
            dims,
            &[
                y_b.arg(),
                z_b.arg(),
                w.arg(),
                out_b.arg(),
                Arg::U32(u32_of(nv)?),
                Arg::U32(u32_of(head_dim)?),
                Arg::F32(eps),
                Arg::U32(u32_of(batch)?),
            ],
        )
    }

    /// Zero-sync GPU token chaining: `tok_ids[dst_slot] = mtp_tok[0] = src_tok[0]`,
    /// `mtp_pos_dev[0] = pos_dev[0] + pos_delta`.
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] on bounds violation or CUDA launch failure.
    pub fn mtp_chain_tok(
        &self,
        stream: &Stream,
        tok_ids: &mut DeviceSlice<u32>,
        dst_slot: usize,
        src_tok: &DeviceSlice<u32>,
        mtp_tok: &mut DeviceSlice<u32>,
        mtp_pos_dev: &mut DeviceSlice<u32>,
        pos_dev: &DeviceSlice<u32>,
        pos_delta: usize,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_mtp_chain_tok";
        if dst_slot >= tok_ids.len()
            || src_tok.is_empty()
            || mtp_tok.is_empty()
            || mtp_pos_dev.is_empty()
            || pos_dev.is_empty()
        {
            return Err(shape(kn, "mtp_chain_tok buffer too small"));
        }
        let dims = LaunchDims::linear(1, 1);
        self.go(
            MTP_CHAIN_TOK,
            stream,
            dims,
            &[
                tok_ids.arg(),
                Arg::U32(u32_of(dst_slot)?),
                src_tok.arg(),
                mtp_tok.arg(),
                mtp_pos_dev.arg(),
                pos_dev.arg(),
                Arg::U32(u32_of(pos_delta)?),
            ],
        )
    }

    /// `tok[0] = table[tok[0]]` on the device. `tok[0]` must be below `table`'s
    /// length when the kernel runs: it is the argmax over exactly `table.len()`
    /// rows that a launch before this one left there.
    ///
    /// # Errors
    ///
    /// `Shape` for an empty buffer; launch failures as [`Refusal`].
    pub fn map_tok(
        &self,
        stream: &Stream,
        tok: &mut DeviceSlice<u32>,
        table: &DeviceSlice<u32>,
    ) -> Result<(), Refusal> {
        if tok.is_empty() || table.is_empty() {
            return Err(shape("bonsai_map_tok", "empty buffer"));
        }
        self.go(
            MAP_TOK,
            stream,
            LaunchDims::linear(1, 1),
            &[tok.arg(), table.arg()],
        )
    }

    /// Lists the `k` largest logits of each of `batch` rows, largest first:
    /// row `r`'s go to `vals[r * k..][..k]` and their token ids to
    /// `taken[r * k..][..k]`. Ties come lower id first.
    ///
    /// `ids` must hold each row's argmax already (the [`Self::argmax`] launch
    /// before this one). The rows are spent on the way: each listed logit is
    /// left at negative infinity, and `ids` is left holding the last one listed.
    ///
    /// # Errors
    ///
    /// `Shape` for a zero size, `k` over `vocab`, or a short buffer; launch
    /// failures as [`Refusal`].
    #[allow(
        clippy::too_many_arguments,
        reason = "one launch chain over nine buffers and sizes"
    )]
    pub fn top_k(
        &self,
        stream: &Stream,
        logits: &mut DeviceSlice<f32>,
        blk_val: &mut DeviceSlice<f32>,
        blk_idx: &mut DeviceSlice<u32>,
        ids: &mut DeviceSlice<u32>,
        vals: &mut DeviceSlice<f32>,
        taken: &mut DeviceSlice<u32>,
        vocab: usize,
        batch: usize,
        k: usize,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_top_k";
        if vocab == 0 || batch == 0 || k == 0 || k > vocab {
            return Err(shape(
                kn,
                "vocab, batch and k must be non-zero and k within vocab",
            ));
        }
        if logits.len() < batch * vocab
            || ids.len() < batch
            || vals.len() < batch * k
            || taken.len() < batch * k
        {
            return Err(shape(kn, "top-k buffer too small"));
        }
        for slot in 0..k {
            if slot > 0 {
                self.argmax(stream, logits, blk_val, blk_idx, ids, vocab, batch)?;
            }
            self.go(
                TAKE_MAX,
                stream,
                LaunchDims {
                    grid: [u32_of(batch)?, 1, 1],
                    block: [1, 1, 1],
                    shared_mem_bytes: 0,
                },
                &[
                    logits.arg(),
                    ids.arg(),
                    vals.arg(),
                    taken.arg(),
                    Arg::U32(u32_of(vocab)?),
                    Arg::U32(u32_of(k)?),
                    Arg::U32(u32_of(slot)?),
                ],
            )?;
        }
        Ok(())
    }

    /// Non-destructive 2-stage exact top-`k` per row (`2` launches total, reading `logits`
    /// once without mutating it, and also writing `am_out[row] = out_idx[row * k]`).
    ///
    /// Bit-for-bit identical tie-breaking to [`Self::top_k`] (larger logit wins; equal
    /// logits break toward the lower token index). Requires `1 <= k <= vocab`,
    /// `k <= TOPK_STAGE1_ELEMS`, and `cand_val`/`cand_idx` sized to at least
    /// `batch * vocab.div_ceil(TOPK_STAGE1_ELEMS) * k`.
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] on invalid dimensions, undersized scratch/output buffers, or
    /// CUDA launch failure.
    #[allow(
        clippy::too_many_arguments,
        reason = "two-stage launch over six buffers and three dimensions"
    )]
    pub fn top_k_fast(
        &self,
        stream: &Stream,
        logits: &DeviceSlice<f32>,
        cand_val: &mut DeviceSlice<f32>,
        cand_idx: &mut DeviceSlice<u32>,
        out_val: &mut DeviceSlice<f32>,
        out_idx: &mut DeviceSlice<u32>,
        am_out: &mut DeviceSlice<u32>,
        vocab: usize,
        batch: usize,
        k: usize,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_top_k_fast";
        if vocab == 0 || batch == 0 || k == 0 || k > vocab || k > TOPK_STAGE1_ELEMS {
            return Err(shape(
                kn,
                "vocab, batch and k must be non-zero with k <= min(vocab, TOPK_STAGE1_ELEMS)",
            ));
        }
        let n_blocks = vocab.div_ceil(TOPK_STAGE1_ELEMS);
        let n_cand = n_blocks.checked_mul(k).ok_or(Refusal::Size)?;
        let cand_need = batch.checked_mul(n_cand).ok_or(Refusal::Size)?;
        let out_need = batch.checked_mul(k).ok_or(Refusal::Size)?;
        let logits_need = batch.checked_mul(vocab).ok_or(Refusal::Size)?;
        if logits.len() < logits_need
            || cand_val.len() < cand_need
            || cand_idx.len() < cand_need
            || out_val.len() < out_need
            || out_idx.len() < out_need
            || am_out.len() < batch
        {
            return Err(shape(kn, "top-k fast buffer too small"));
        }
        self.go(
            TOPK_S1,
            stream,
            LaunchDims {
                grid: [u32_of(n_blocks)?, u32_of(batch)?, 1],
                block: [256, 1, 1],
                shared_mem_bytes: 0,
            },
            &[
                logits.arg(),
                cand_val.arg(),
                cand_idx.arg(),
                Arg::U32(u32_of(vocab)?),
                Arg::U32(u32_of(batch)?),
                Arg::U32(u32_of(k)?),
            ],
        )?;
        self.go(
            TOPK_S2,
            stream,
            LaunchDims {
                grid: [u32_of(batch)?, 1, 1],
                block: [256, 1, 1],
                shared_mem_bytes: 0,
            },
            &[
                cand_val.arg(),
                cand_idx.arg(),
                out_val.arg(),
                out_idx.arg(),
                am_out.arg(),
                Arg::U32(u32_of(n_cand)?),
                Arg::U32(u32_of(batch)?),
                Arg::U32(u32_of(k)?),
            ],
        )
    }

    /// Fused Stage-1 + Stage-2 top-`k` draft sampler and MTP chain update for lossless
    /// speculative sampling inside one captured CUDA graph.
    ///
    /// Computes the exact top-`k` logits over `logits[0..vocab]`, maps row indices through
    /// `shortlist_ids`, applies `(temp, top_p, min_p_ln, min_p)` read from `params_dev`,
    /// writes the exact normalized `f32` probabilities and mapped vocab ids into slice
    /// `(dst_slot - 1) * k .. dst_slot * k` of `out_prob` / `out_id`, draws one draft token
    /// using exact 64-bit SplitMix64 at `(seed_dev[0] ^ DRAFT_SEED_MASK, pos_dev[0] + dst_slot)`,
    /// and updates `tok_ids[dst_slot]`, `mtp_tok[0]`, and `mtp_pos_dev[0]`.
    ///
    /// # Errors
    ///
    /// Returns [`Refusal`] on invalid dimensions or CUDA error.
    pub fn draft_topk_sample_chain(
        &self,
        stream: &Stream,
        logits: &DeviceSlice<f32>,
        cand_val: &mut DeviceSlice<f32>,
        cand_idx: &mut DeviceSlice<u32>,
        shortlist_ids: &DeviceSlice<u32>,
        out_prob: &mut DeviceSlice<f32>,
        out_id: &mut DeviceSlice<u32>,
        tok_ids: &mut DeviceSlice<u32>,
        dst_slot: usize,
        mtp_tok: &mut DeviceSlice<u32>,
        mtp_pos_dev: &mut DeviceSlice<u32>,
        pos_dev: &DeviceSlice<u32>,
        seed_dev: &DeviceSlice<u32>,
        params_dev: &DeviceSlice<f32>,
        vocab: usize,
        k: usize,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_draft_topk_sample_chain";
        if vocab == 0 || k == 0 || k > 64 || k > vocab || dst_slot == 0 {
            return Err(shape(
                kn,
                "vocab, k (1..=64) and dst_slot (>= 1) must be valid",
            ));
        }
        let n_blocks = vocab.div_ceil(TOPK_STAGE1_ELEMS);
        let n_cand = n_blocks.checked_mul(k).ok_or(Refusal::Size)?;
        let out_need = dst_slot.checked_mul(k).ok_or(Refusal::Size)?;
        if logits.len() < vocab
            || cand_val.len() < n_cand
            || cand_idx.len() < n_cand
            || shortlist_ids.len() < vocab
            || out_prob.len() < out_need
            || out_id.len() < out_need
            || dst_slot >= tok_ids.len()
            || mtp_tok.is_empty()
            || mtp_pos_dev.is_empty()
            || pos_dev.is_empty()
            || seed_dev.len() < 2
            || params_dev.len() < 4
        {
            return Err(shape(kn, "draft_topk_sample_chain buffer too small"));
        }
        self.go(
            TOPK_S1,
            stream,
            LaunchDims {
                grid: [u32_of(n_blocks)?, 1, 1],
                block: [256, 1, 1],
                shared_mem_bytes: 0,
            },
            &[
                logits.arg(),
                cand_val.arg(),
                cand_idx.arg(),
                Arg::U32(u32_of(vocab)?),
                Arg::U32(1),
                Arg::U32(u32_of(k)?),
            ],
        )?;
        self.go(
            DRAFT_TOPK_SAMPLE_CHAIN,
            stream,
            LaunchDims {
                grid: [1, 1, 1],
                block: [256, 1, 1],
                shared_mem_bytes: 0,
            },
            &[
                cand_val.arg(),
                cand_idx.arg(),
                shortlist_ids.arg(),
                out_prob.arg(),
                out_id.arg(),
                tok_ids.arg(),
                Arg::U32(u32_of(dst_slot)?),
                mtp_tok.arg(),
                mtp_pos_dev.arg(),
                pos_dev.arg(),
                seed_dev.arg(),
                params_dev.arg(),
                Arg::U32(u32_of(n_cand)?),
                Arg::U32(u32_of(k)?),
            ],
        )
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::too_many_lines,
    clippy::chunks_exact_to_as_chunks,
    clippy::items_after_statements,
    reason = "unit and GPU verification tests"
)]
mod tests {
    use super::*;

    #[test]
    fn ptx_entries_match_declared_table() {
        let text = BONSAI_ATTN_PTX.text();
        assert!(text.contains("\n.version 7.8\n.target sm_80\n.address_size 64\n"));
        assert_eq!(
            text.matches(".visible .entry ").count(),
            BONSAI_ATTN_ENTRIES.len()
        );
        assert_eq!(text.matches("\tret;").count(), BONSAI_ATTN_ENTRIES.len());
        assert!(!text.contains("\texit;"));
        let declared = parse_entries(text).unwrap();
        let expected: Vec<(String, Vec<KernelParam>)> = BONSAI_ATTN_ENTRIES
            .iter()
            .map(|e| (e.name.to_owned(), e.params.to_vec()))
            .collect();
        assert_eq!(declared, expected);
    }

    #[test]
    #[ignore = "requires free CUDA GPU; run explicitly after evals finish"]
    fn cuda_bonsai_attn_kernels_match_reference() {
        use super::super::reference::{
            gated_q_split_norm_rope, gdn_decay_gate, mtp_concat_norm, rmsnorm_row, sigmoid_f64,
        };
        use crate::ffi::cuda::Cuda;

        let cuda = Cuda::load().unwrap();
        let dev = cuda.device(0).unwrap();
        let ctx = dev.context().unwrap();
        let stream = ctx.stream().unwrap();
        let kern = BonsaiAttnCudaKernels::load(&ctx).unwrap();

        // 1. GDN decay/beta gate
        let nv = 48_usize;
        let alpha: Vec<f32> = (0..nv).map(|i| -2.0 + 0.1 * i as f32).collect();
        let beta_r: Vec<f32> = (0..nv).map(|i| -1.5 + 0.08 * i as f32).collect();
        let ssm_a: Vec<f32> = (0..nv).map(|i| -0.02 - 0.005 * i as f32).collect();
        let dt_bias: Vec<f32> = (0..nv).map(|i| 0.5 + 0.05 * i as f32).collect();
        let (want_dec, want_beta) = gdn_decay_gate(&alpha, &beta_r, &ssm_a, &dt_bias);

        let d_a = DeviceSlice::upload(&ctx, &alpha).unwrap();
        let d_br = DeviceSlice::upload(&ctx, &beta_r).unwrap();
        let d_sa = DeviceSlice::upload(&ctx, &ssm_a).unwrap();
        let d_dt = DeviceSlice::upload(&ctx, &dt_bias).unwrap();
        let mut d_dec = DeviceSlice::<f32>::zeroed(&ctx, nv).unwrap();
        let mut d_be = DeviceSlice::<f32>::zeroed(&ctx, nv).unwrap();
        kern.gdn_decay_gate(
            &stream, &d_a, &d_br, &d_sa, &d_dt, &mut d_dec, &mut d_be, nv, 1,
        )
        .unwrap();
        let got_dec = d_dec.read_on(&stream).unwrap();
        let got_be = d_be.read_on(&stream).unwrap();
        for i in 0..nv {
            assert!((got_dec[i] - want_dec[i]).abs() < 1e-4, "decay[{i}]");
            assert!((got_be[i] - want_beta[i]).abs() < 1e-4, "beta[{i}]");
        }

        // 2. Q split + norm + RoPE (at high pos = 131072 to verify f64 phase reduction)
        let n_heads = 24_usize;
        let hd = 256_usize;
        let rdim = 64_usize;
        let pos = 131_072_usize;
        let freq_base = 10_000_000.0_f32;
        let eps = 1e-6_f32;
        let q_full: Vec<f32> = (0..n_heads * 2 * hd)
            .map(|i| ((i as f32) * 0.017).sin() * 0.7)
            .collect();
        let q_norm: Vec<f32> = (0..hd).map(|i| 0.8 + 0.002 * i as f32).collect();
        let inv_f_bytes = rope_inv_freq_f64_bytes(rdim, f64::from(freq_base));
        let inv_f: Vec<f64> = inv_f_bytes
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect();
        let (want_q, want_g) =
            gated_q_split_norm_rope(&q_full, &q_norm, n_heads, hd, rdim, pos, freq_base, eps);

        let d_qf = DeviceSlice::upload(&ctx, &q_full).unwrap();
        let d_qn = DeviceSlice::upload(&ctx, &q_norm).unwrap();
        let d_if = DeviceSlice::upload(&ctx, &inv_f_bytes).unwrap();
        let mut d_qo = DeviceSlice::<f32>::zeroed(&ctx, n_heads * hd).unwrap();
        let mut d_go = DeviceSlice::<f32>::zeroed(&ctx, n_heads * hd).unwrap();
        let d_pos = DeviceSlice::upload(&ctx, &[pos as u32]).unwrap();
        kern.q_split_norm_rope(
            &stream, &d_qf, &d_qn, &d_if, &mut d_qo, &mut d_go, n_heads, hd, rdim, &d_pos, eps, 1,
        )
        .unwrap();
        let got_q = d_qo.read_on(&stream).unwrap();
        let got_g = d_go.read_on(&stream).unwrap();
        let max_q = got_q
            .iter()
            .zip(&want_q)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let max_g = got_g
            .iter()
            .zip(&want_g)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_q < 1e-4, "q_split_norm_rope max_err={max_q}");
        assert!(max_g < 1e-6, "gate max_err={max_g}");

        // 3. KV Q4_0 write + split-K GQA decode vs f64 reference (10 tokens, 4 splits)
        let n_kv = 4_usize;
        let max_seq = 16_usize;
        let seq_len = 10_usize;
        let k_norm: Vec<f32> = (0..hd).map(|i| 0.9 + 0.001 * i as f32).collect();
        let d_kn = DeviceSlice::upload(&ctx, &k_norm).unwrap();
        let mut d_kc =
            DeviceSlice::<u8>::zeroed(&ctx, n_kv * max_seq * BONSAI_KV_Q4_ROW_BYTES).unwrap();
        let mut d_vc =
            DeviceSlice::<u8>::zeroed(&ctx, n_kv * max_seq * BONSAI_KV_Q4_ROW_BYTES).unwrap();

        let mut ks_ref = Vec::new();
        let mut vs_ref = Vec::new();
        for t in 0..seq_len {
            let kt: Vec<f32> = (0..n_kv * hd)
                .map(|i| (((t * 17 + i) as f32) * 0.05).cos() * 0.6)
                .collect();
            let vt: Vec<f32> = (0..n_kv * hd)
                .map(|i| (((t * 23 + i) as f32) * 0.04).sin() * 0.6)
                .collect();
            let d_kt = DeviceSlice::upload(&ctx, &kt).unwrap();
            let d_vt = DeviceSlice::upload(&ctx, &vt).unwrap();
            let d_t = DeviceSlice::upload(&ctx, &[t as u32]).unwrap();
            kern.kv_norm_rope_q4_write(
                &stream, &d_kt, &d_vt, &d_kn, &d_if, &mut d_kc, &mut d_vc, n_kv, hd, rdim, &d_t,
                max_seq, eps, 1,
            )
            .unwrap();
            // Reference K (normed + RoPE, unquantized)
            let mut k_ref_t = vec![0.0_f32; n_kv * hd];
            for h in 0..n_kv {
                let mut kh = rmsnorm_row(&kt[h * hd..(h + 1) * hd], &k_norm, eps);
                for i in 0..rdim / 2 {
                    let th = (t as f64) * inv_f[i];
                    let (s, c) = th.sin_cos();
                    let lo = f64::from(kh[i]);
                    let hi = f64::from(kh[i + rdim / 2]);
                    kh[i] = (lo * c - hi * s) as f32;
                    kh[i + rdim / 2] = (lo * s + hi * c) as f32;
                }
                k_ref_t[h * hd..(h + 1) * hd].copy_from_slice(&kh);
            }
            ks_ref.push(k_ref_t);
            vs_ref.push(vt);
        }
        let n_splits = 4_usize;
        let mut d_pm = DeviceSlice::<f32>::zeroed(&ctx, n_heads * n_splits * 8).unwrap();
        let mut d_pl = DeviceSlice::<f32>::zeroed(&ctx, n_heads * n_splits * 8).unwrap();
        let mut d_po = DeviceSlice::<f32>::zeroed(&ctx, n_heads * n_splits * 8 * hd).unwrap();
        let mut d_out = DeviceSlice::<f32>::zeroed(&ctx, n_heads * hd).unwrap();
        let d_last = DeviceSlice::upload(&ctx, &[(seq_len - 1) as u32]).unwrap();
        kern.gqa_q4_gated(
            &stream, &d_qo, &d_kc, &d_vc, &d_go, &mut d_pm, &mut d_pl, &mut d_po, &mut d_out,
            n_heads, n_kv, hd, &d_last, max_seq, n_splits, 1,
        )
        .unwrap();
        let got_attn = d_out.read_on(&stream).unwrap();
        // Check against unquantized f64 attention (Q4_0 error should be small < 0.08)
        let mut max_attn_err = 0.0_f32;
        for hq in 0..n_heads {
            let hkv = hq / (n_heads / n_kv);
            let qh = &want_q[hq * hd..(hq + 1) * hd];
            let scores: Vec<f64> = (0..seq_len)
                .map(|t| {
                    let kh = &ks_ref[t][hkv * hd..(hkv + 1) * hd];
                    qh.iter()
                        .zip(kh)
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum::<f64>()
                        / (hd as f64).sqrt()
                })
                .collect();
            let m = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = scores.iter().map(|&s| (s - m).exp()).collect();
            let l: f64 = exps.iter().sum();
            for d in 0..hd {
                let mut v_acc = 0.0_f64;
                for t in 0..seq_len {
                    v_acc += (exps[t] / l) * f64::from(vs_ref[t][hkv * hd + d]);
                }
                let want = (v_acc * sigmoid_f64(f64::from(want_g[hq * hd + d]))) as f32;
                max_attn_err = max_attn_err.max((got_attn[hq * hd + d] - want).abs());
            }
        }
        assert!(
            max_attn_err < 0.08,
            "Q4_0 GQA vs f64 max_err={max_attn_err}"
        );

        // 4. MTP concat norm
        let hid = 5120_usize;
        let e: Vec<f32> = (0..hid).map(|i| ((i as f32) * 0.02).sin()).collect();
        let h: Vec<f32> = (0..hid).map(|i| ((i as f32) * 0.03).cos()).collect();
        let ew: Vec<f32> = vec![0.7; hid];
        let hw: Vec<f32> = vec![1.1; hid];
        let want_cat = mtp_concat_norm(&e, &h, &ew, &hw, eps);
        let d_e = DeviceSlice::upload(&ctx, &e).unwrap();
        let d_h = DeviceSlice::upload(&ctx, &h).unwrap();
        let d_ew = DeviceSlice::upload(&ctx, &ew).unwrap();
        let d_hw = DeviceSlice::upload(&ctx, &hw).unwrap();
        let mut d_cat = DeviceSlice::<f32>::zeroed(&ctx, 2 * hid).unwrap();
        kern.mtp_concat_norm(&stream, &d_e, &d_h, &d_ew, &d_hw, &mut d_cat, hid, eps, 1)
            .unwrap();
        let got_cat = d_cat.read_on(&stream).unwrap();
        let max_cat = got_cat
            .iter()
            .zip(&want_cat)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_cat < 1e-4, "mtp_concat_norm max_err={max_cat}");

        // 5. GPU argmax over 248320 logits
        let vocab = 248_320_usize;
        let mut logits = vec![-1.0_f32; vocab];
        logits[198_765] = 12.5;
        let d_log = DeviceSlice::upload(&ctx, &logits).unwrap();
        let mut d_bv = DeviceSlice::<f32>::zeroed(&ctx, ARGMAX_STAGE1_BLOCKS).unwrap();
        let mut d_bi = DeviceSlice::<u32>::zeroed(&ctx, ARGMAX_STAGE1_BLOCKS).unwrap();
        let mut d_oid = DeviceSlice::<u32>::zeroed(&ctx, 1).unwrap();
        kern.argmax(&stream, &d_log, &mut d_bv, &mut d_bi, &mut d_oid, vocab, 1)
            .unwrap();
        assert_eq!(d_oid.read_on(&stream).unwrap(), vec![198_765]);
    }

    fn xorshift(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    /// A `Q4_0` KV cache of `n_kv * max_seq` rows with scales in `[0.02, 0.12)`
    /// and uniformly random nibbles.
    fn random_q4_cache(state: &mut u64, n_kv: usize, max_seq: usize) -> Vec<u8> {
        use super::super::ptq1::f32_to_f16;
        let mut out = vec![0_u8; n_kv * max_seq * BONSAI_KV_Q4_ROW_BYTES];
        for blk in out.as_chunks_mut::<18>().0 {
            let d = 0.02 + 0.1 * ((xorshift(state) >> 40) as f32 / (1_u64 << 24) as f32);
            blk[0..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
            for b in &mut blk[2..18] {
                *b = (xorshift(state) >> 56) as u8;
            }
        }
        out
    }

    fn q4_row(cache: &[u8], row: usize) -> [f64; 256] {
        use super::super::ptq1::f16_to_f32;
        let raw = &cache[row * BONSAI_KV_Q4_ROW_BYTES..(row + 1) * BONSAI_KV_Q4_ROW_BYTES];
        let mut out = [0.0_f64; 256];
        for (blk, b) in raw.as_chunks::<18>().0.iter().enumerate() {
            let d = f64::from(f16_to_f32(u16::from_le_bytes([b[0], b[1]])));
            for i in 0..16 {
                out[blk * 32 + i] = f64::from(i32::from(b[2 + i] & 15) - 8) * d;
                out[blk * 32 + 16 + i] = f64::from(i32::from(b[2 + i] >> 4) - 8) * d;
            }
        }
        out
    }

    /// The tensor-core kernel against the first
    /// split-K kernel and an f64 reference over the same `Q4_0` cache, across
    /// batch sizes and depths; then bitwise batch invariance (each token's rows at
    /// batch 8 equal the same token run alone), then timings at depth.
    /// `bonsai_map_tok_u32` replaces a row index by the token id its table holds,
    /// touching nothing else of either buffer.
    #[test]
    #[ignore = "requires free CUDA GPU; run explicitly after evals finish"]
    fn cuda_bonsai_map_tok_looks_the_row_up() {
        use crate::ffi::cuda::Cuda;

        let cuda = Cuda::load().unwrap();
        let dev = cuda.device(0).unwrap();
        let ctx = dev.context().unwrap();
        let stream = ctx.stream().unwrap();
        let kern = BonsaiAttnCudaKernels::load(&ctx).unwrap();

        let table_host: Vec<u32> = (0..4096_u32)
            .map(|i| i.wrapping_mul(2_654_435_761) % 248_320)
            .collect();
        let table = DeviceSlice::upload(&ctx, &table_host).unwrap();
        for row in [0_u32, 1, 17, 4095] {
            let mut tok = DeviceSlice::upload(&ctx, &[row, 7, 9, 11]).unwrap();
            kern.map_tok(&stream, &mut tok, &table).unwrap();
            let got = tok.read_on(&stream).unwrap();
            assert_eq!(got, vec![table_host[row as usize], 7, 9, 11], "row {row}");
        }
        assert_eq!(table.read_on(&stream).unwrap(), table_host);
    }

    #[test]
    #[ignore = "requires free CUDA GPU; run explicitly after evals finish"]
    fn cuda_bonsai_top_k_lists_each_rows_largest_in_order() {
        use crate::ffi::cuda::Cuda;

        let cuda = Cuda::load().unwrap();
        let dev = cuda.device(0).unwrap();
        let ctx = dev.context().unwrap();
        let stream = ctx.stream().unwrap();
        let kern = BonsaiAttnCudaKernels::load(&ctx).unwrap();

        // Rows of unlike values with planted ties, a row whose largest sit at
        // both ends, and a vocabulary that is no multiple of the block count.
        let (vocab, batch) = (248_320_usize + 7, 5_usize);
        let mut st = 0x9e37_79b9_7f4a_7c15_u64;
        let mut host = vec![0.0_f32; batch * vocab];
        for v in &mut host {
            st = st
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            *v = ((st >> 40) as f32 / 16_777_216.0 - 0.5) * 30.0;
        }
        host[vocab + 100] = 99.0;
        host[vocab + 90_000] = 99.0;
        host[vocab + 7] = 99.0;
        host[2 * vocab] = 50.0;
        host[3 * vocab - 1] = 51.0;
        for k in [1_usize, 2, 20, 33] {
            let mut logits = DeviceSlice::upload(&ctx, &host).unwrap();
            let mut bv = DeviceSlice::<f32>::scratch(&ctx, batch * ARGMAX_STAGE1_BLOCKS).unwrap();
            let mut bi = DeviceSlice::<u32>::scratch(&ctx, batch * ARGMAX_STAGE1_BLOCKS).unwrap();
            let mut ids = DeviceSlice::<u32>::zeroed(&ctx, batch).unwrap();
            // Longer than needed, to show nothing is written past a row's `k`.
            let mut vals = DeviceSlice::upload(&ctx, &vec![-7.0_f32; batch * k + 3]).unwrap();
            let mut taken = DeviceSlice::upload(&ctx, &vec![77_u32; batch * k + 3]).unwrap();
            kern.argmax(&stream, &logits, &mut bv, &mut bi, &mut ids, vocab, batch)
                .unwrap();
            kern.top_k(
                &stream,
                &mut logits,
                &mut bv,
                &mut bi,
                &mut ids,
                &mut vals,
                &mut taken,
                vocab,
                batch,
                k,
            )
            .unwrap();
            let got_v = vals.read_on(&stream).unwrap();
            let got_i = taken.read_on(&stream).unwrap();
            let left = logits.read_on(&stream).unwrap();
            let mut want_left = host.clone();
            for r in 0..batch {
                let row = &host[r * vocab..(r + 1) * vocab];
                let mut order: Vec<usize> = (0..vocab).collect();
                order.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
                for (j, &id) in order.iter().take(k).enumerate() {
                    assert_eq!(got_i[r * k + j] as usize, id, "k {k} row {r} place {j}");
                    assert_eq!(
                        got_v[r * k + j].to_bits(),
                        row[id].to_bits(),
                        "k {k} row {r} place {j}"
                    );
                    want_left[r * vocab + id] = f32::NEG_INFINITY;
                }
            }
            assert_eq!(&got_v[batch * k..], &[-7.0; 3], "k {k}");
            assert_eq!(&got_i[batch * k..], &[77; 3], "k {k}");
            assert!(
                left.iter()
                    .zip(&want_left)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "k {k}: only the listed logits are spent"
            );
        }
        let mut logits = DeviceSlice::upload(&ctx, &host).unwrap();
        let mut bv = DeviceSlice::<f32>::scratch(&ctx, batch * ARGMAX_STAGE1_BLOCKS).unwrap();
        let mut bi = DeviceSlice::<u32>::scratch(&ctx, batch * ARGMAX_STAGE1_BLOCKS).unwrap();
        let mut ids = DeviceSlice::<u32>::zeroed(&ctx, batch).unwrap();
        let mut vals = DeviceSlice::<f32>::zeroed(&ctx, batch * 4).unwrap();
        let mut taken = DeviceSlice::<u32>::zeroed(&ctx, batch * 4).unwrap();
        assert!(
            kern.top_k(
                &stream,
                &mut logits,
                &mut bv,
                &mut bi,
                &mut ids,
                &mut vals,
                &mut taken,
                vocab,
                batch,
                5
            )
            .is_err()
        );
        assert!(
            kern.top_k(
                &stream,
                &mut logits,
                &mut bv,
                &mut bi,
                &mut ids,
                &mut vals,
                &mut taken,
                vocab,
                batch,
                0
            )
            .is_err()
        );
    }

    #[test]
    #[ignore = "requires free CUDA GPU; run explicitly after evals finish"]
    fn cuda_bonsai_gqa_tc_matches_splitk_and_f64() {
        use super::super::reference::sigmoid_f64;
        use crate::ffi::cuda::Cuda;

        let cuda = Cuda::load().unwrap();
        let dev = cuda.device(0).unwrap();
        let ctx = dev.context().unwrap();
        let stream = ctx.stream().unwrap();
        let kern = BonsaiAttnCudaKernels::load(&ctx).unwrap();

        let (nh, nkv, hd) = (24_usize, 4_usize, 256_usize);
        let max_seq = 32_832_usize;
        let mut st = 0x2545_f491_4f6c_dd1d_u64;
        let kc = random_q4_cache(&mut st, nkv, max_seq);
        let vc = random_q4_cache(&mut st, nkv, max_seq);
        let d_kc = DeviceSlice::upload(&ctx, &kc).unwrap();
        let d_vc = DeviceSlice::upload(&ctx, &vc).unwrap();
        let rows = 32 * nh;
        let q: Vec<f32> = (0..rows * hd)
            .map(|_| 6.0 * ((xorshift(&mut st) >> 40) as f32 / (1_u64 << 24) as f32 - 0.5))
            .collect();
        let gate: Vec<f32> = (0..rows * hd)
            .map(|_| 4.0 * ((xorshift(&mut st) >> 40) as f32 / (1_u64 << 24) as f32 - 0.5))
            .collect();
        let d_q = DeviceSlice::upload(&ctx, &q).unwrap();
        let d_g = DeviceSlice::upload(&ctx, &gate).unwrap();
        let cap = rows * 16;
        let mut d_pm = DeviceSlice::<f32>::zeroed(&ctx, cap).unwrap();
        let mut d_pl = DeviceSlice::<f32>::zeroed(&ctx, cap).unwrap();
        let mut d_po = DeviceSlice::<f32>::zeroed(&ctx, cap * hd).unwrap();
        let mut d_tc = DeviceSlice::<f32>::zeroed(&ctx, rows * hd).unwrap();
        let mut d_old = DeviceSlice::<f32>::zeroed(&ctx, rows * hd).unwrap();
        // The engine's split counts: 32 at decode batches, 16 at prefill batches.
        let tc_splits = |batch: usize| if batch > 8 { 16 } else { 32 };
        let old_splits = |batch: usize| if batch >= 16 { 4 } else { 16 };

        let cases: [(usize, usize, bool); 16] = [
            (1, 0, true),
            (1, 9, true),
            (1, 1000, true),
            (2, 77, true),
            (3, 500, true),
            (4, 4095, true),
            (5, 31, true),
            (6, 1999, true),
            (8, 0, true),
            (8, 2000, true),
            (13, 700, false),
            (32, 0, false),
            (32, 100, true),
            (32, 3000, false),
            (1, 32_000, false),
            (8, 32_700, false),
        ];
        for &(batch, pos, f64_check) in &cases {
            let d_pos = DeviceSlice::upload(&ctx, &[pos as u32]).unwrap();
            kern.gqa_q4_gated(
                &stream,
                &d_q,
                &d_kc,
                &d_vc,
                &d_g,
                &mut d_pm,
                &mut d_pl,
                &mut d_po,
                &mut d_tc,
                nh,
                nkv,
                hd,
                &d_pos,
                max_seq,
                tc_splits(batch),
                batch,
            )
            .unwrap();
            kern.gqa_q4_gated_splitk(
                &stream,
                &d_q,
                &d_kc,
                &d_vc,
                &d_g,
                &mut d_pm,
                &mut d_pl,
                &mut d_po,
                &mut d_old,
                nh,
                nkv,
                hd,
                &d_pos,
                max_seq,
                old_splits(batch),
                batch,
            )
            .unwrap();
            let tc = d_tc.read_on(&stream).unwrap();
            let old = d_old.read_on(&stream).unwrap();
            let n = batch * nh * hd;
            let (mut e_tc, mut mag) = (0.0_f32, 0.0_f32);
            for i in 0..n {
                assert!(
                    tc[i].is_finite(),
                    "batch {batch} pos {pos}: tc[{i}] = {}",
                    tc[i]
                );
                e_tc = e_tc.max((tc[i] - old[i]).abs());
                mag = mag.max(old[i].abs());
            }
            let (mut r_tc, mut r_old) = (0.0_f64, 0.0_f64);
            if f64_check {
                let group = nh / nkv;
                for b in 0..batch {
                    let kv_len = pos + b + 1;
                    for hq in 0..nh {
                        let hkv = hq / group;
                        let row = b * nh + hq;
                        let qh = &q[row * hd..(row + 1) * hd];
                        let scores: Vec<f64> = (0..kv_len)
                            .map(|t| {
                                let k = q4_row(&kc, hkv * max_seq + t);
                                qh.iter()
                                    .zip(k.iter())
                                    .map(|(&a, &k)| f64::from(a) * k)
                                    .sum::<f64>()
                                    / 16.0
                            })
                            .collect();
                        let m = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        let w: Vec<f64> = scores.iter().map(|&s| (s - m).exp()).collect();
                        let l: f64 = w.iter().sum();
                        let mut acc = [0.0_f64; 256];
                        for (t, &wt) in w.iter().enumerate() {
                            let v = q4_row(&vc, hkv * max_seq + t);
                            for d in 0..hd {
                                acc[d] += wt * v[d];
                            }
                        }
                        for d in 0..hd {
                            let want = acc[d] / l * sigmoid_f64(f64::from(gate[row * hd + d]));
                            r_tc = r_tc.max((f64::from(tc[row * hd + d]) - want).abs());
                            r_old = r_old.max((f64::from(old[row * hd + d]) - want).abs());
                        }
                    }
                }
            }
            eprintln!(
                "gqa batch={batch:2} pos={pos:5}: |tc-old|={e_tc:.2e} |tc-f64|={r_tc:.2e} \
                 |old-f64|={r_old:.2e} |out|max={mag:.3}"
            );
            assert!(
                e_tc <= 4e-3 * mag.max(1.0),
                "batch {batch} pos {pos}: tc vs old"
            );
            assert!(
                r_tc <= 4e-3 * f64::from(mag.max(1.0)),
                "batch {batch} pos {pos}: tc vs f64"
            );
        }

        // Batch invariance: token b of a batch-8 call at `pos` against a batch-1
        // call at `pos + b` with that token's query and gate rows.
        for &pos in &[0_usize, 37, 2000, 32_000] {
            let d_pos = DeviceSlice::upload(&ctx, &[pos as u32]).unwrap();
            kern.gqa_q4_gated(
                &stream, &d_q, &d_kc, &d_vc, &d_g, &mut d_pm, &mut d_pl, &mut d_po, &mut d_tc, nh,
                nkv, hd, &d_pos, max_seq, 32, 8,
            )
            .unwrap();
            let all = d_tc.read_on(&stream).unwrap();
            for b in 0..8 {
                let r = b * nh * hd..(b + 1) * nh * hd;
                let d_q1 = DeviceSlice::upload(&ctx, &q[r.clone()]).unwrap();
                let d_g1 = DeviceSlice::upload(&ctx, &gate[r.clone()]).unwrap();
                let d_p1 = DeviceSlice::upload(&ctx, &[(pos + b) as u32]).unwrap();
                let mut d_o1 = DeviceSlice::<f32>::zeroed(&ctx, nh * hd).unwrap();
                kern.gqa_q4_gated(
                    &stream, &d_q1, &d_kc, &d_vc, &d_g1, &mut d_pm, &mut d_pl, &mut d_po,
                    &mut d_o1, nh, nkv, hd, &d_p1, max_seq, 32, 1,
                )
                .unwrap();
                let one = d_o1.read_on(&stream).unwrap();
                let same = one
                    .iter()
                    .zip(&all[r])
                    .all(|(a, b)| a.to_bits() == b.to_bits());
                assert!(same, "pos {pos} token {b}: batch 1 and batch 8 differ");
            }
        }
        eprintln!("gqa batch invariance: tokens 0..8 at pos 0, 37, 2000, 32000 bitwise equal");

        // The same at prefill batches, where a block's 64 rows cross token boundaries:
        // each token of a wide call against that token alone at the wide call's split
        // count. 11 tokens leave the second block 2 rows, 13 leave it 14, and 32 fill
        // three blocks.
        for &(batch, pos) in &[(11_usize, 31_000_usize), (13, 700), (32, 0), (32, 3000)] {
            let splits = tc_splits(batch);
            let d_pos = DeviceSlice::upload(&ctx, &[pos as u32]).unwrap();
            kern.gqa_q4_gated(
                &stream, &d_q, &d_kc, &d_vc, &d_g, &mut d_pm, &mut d_pl, &mut d_po, &mut d_tc, nh,
                nkv, hd, &d_pos, max_seq, splits, batch,
            )
            .unwrap();
            let all = d_tc.read_on(&stream).unwrap();
            for b in 0..batch {
                let r = b * nh * hd..(b + 1) * nh * hd;
                let d_q1 = DeviceSlice::upload(&ctx, &q[r.clone()]).unwrap();
                let d_g1 = DeviceSlice::upload(&ctx, &gate[r.clone()]).unwrap();
                let d_p1 = DeviceSlice::upload(&ctx, &[(pos + b) as u32]).unwrap();
                let mut d_o1 = DeviceSlice::<f32>::zeroed(&ctx, nh * hd).unwrap();
                kern.gqa_q4_gated(
                    &stream, &d_q1, &d_kc, &d_vc, &d_g1, &mut d_pm, &mut d_pl, &mut d_po,
                    &mut d_o1, nh, nkv, hd, &d_p1, max_seq, splits, 1,
                )
                .unwrap();
                let one = d_o1.read_on(&stream).unwrap();
                let at = one
                    .iter()
                    .zip(&all[r])
                    .position(|(a, b)| a.to_bits() != b.to_bits());
                assert_eq!(
                    at, None,
                    "pos {pos} token {b}: alone and in a batch of {batch} differ (first place)"
                );
            }
        }
        eprintln!(
            "gqa batch invariance: every token of 11, 13 and 32 bitwise equal to itself alone"
        );

        // Timings: attention + merge per call, median of 21.
        for &(batch, pos) in &[
            (1, 1000),
            (1, 8000),
            (1, 32_000),
            (8, 1000),
            (8, 8000),
            (8, 32_000),
            (32, 8000),
            (32, 32_000),
        ] {
            let d_pos = DeviceSlice::upload(&ctx, &[pos as u32]).unwrap();
            let mut per = |tc: bool| -> f32 {
                let mut ms = Vec::new();
                for _ in 0..24 {
                    let a = ctx.event().unwrap();
                    let z = ctx.event().unwrap();
                    a.record_on(&stream).unwrap();
                    let (pm, pl, po) = (&mut d_pm, &mut d_pl, &mut d_po);
                    if tc {
                        kern.gqa_q4_gated(
                            &stream,
                            &d_q,
                            &d_kc,
                            &d_vc,
                            &d_g,
                            pm,
                            pl,
                            po,
                            &mut d_tc,
                            nh,
                            nkv,
                            hd,
                            &d_pos,
                            max_seq,
                            tc_splits(batch),
                            batch,
                        )
                    } else {
                        kern.gqa_q4_gated_splitk(
                            &stream,
                            &d_q,
                            &d_kc,
                            &d_vc,
                            &d_g,
                            pm,
                            pl,
                            po,
                            &mut d_old,
                            nh,
                            nkv,
                            hd,
                            &d_pos,
                            max_seq,
                            old_splits(batch),
                            batch,
                        )
                    }
                    .unwrap();
                    z.record_on(&stream).unwrap();
                    stream.synchronize().unwrap();
                    ms.push(a.elapsed_ms(&z).unwrap());
                }
                ms.drain(..3);
                ms.sort_by(f32::total_cmp);
                ms[ms.len() / 2] * 1000.0
            };
            let (t_tc, t_old) = (per(true), per(false));
            let kv_bytes = 2.0 * (nkv * (pos + batch) * BONSAI_KV_Q4_ROW_BYTES) as f32;
            eprintln!(
                "gqa time batch={batch:2} pos={pos:5}: tc {t_tc:7.1} us ({:5.0} GB/s) \
                 | old {t_old:8.1} us | old/tc x{:.1}",
                kv_bytes / t_tc / 1000.0,
                t_old / t_tc
            );
        }
    }

    /// The sum the GDN kernels make of a row's 32 lane values: lanes 16 apart, then 8,
    /// 4, 2 and 1 (every lane ends with the same bits, addition being commutative).
    fn gdn_lane_tree(mut p: [f32; 32]) -> f32 {
        for off in [16_usize, 8, 4, 2, 1] {
            let prev = p;
            for (l, slot) in p.iter_mut().enumerate() {
                *slot = prev[l] + prev[l ^ off];
            }
        }
        p[0]
    }

    /// A row's dot with `w` as `gdn_qk_l2norm_batch` sums it: a lane's four columns (32 apart)
    /// by a product and three fused steps, then the lanes by [`gdn_lane_tree`].
    fn gdn_row_dot(s: &[f32], w: &[f32]) -> f32 {
        let mut p = [0.0_f32; 32];
        for (l, slot) in p.iter_mut().enumerate() {
            let mut acc = s[l] * w[l];
            for i in 1..4 {
                acc = s[l + 32 * i].mul_add(w[l + 32 * i], acc);
            }
            *slot = acc;
        }
        gdn_lane_tree(p)
    }

    /// A row's dot with `w` as `bonsai_gdn_step_tiled_batch_v4` sums it: each of the 8 threads
    /// sums its 4 contiguous elements (each across 4 strides of 32) in-register FIRST
    /// `(a0 + a2) + (a1 + a3)`, then runs 3 butterfly shuffles (4, 2, 1).
    fn gdn_row_dot_v4(s: &[f32], w: &[f32]) -> f32 {
        let mut lane = [0.0_f32; 8];
        for (j, slot) in lane.iter_mut().enumerate() {
            let mut a = [0.0_f32; 4];
            for (o, ao) in a.iter_mut().enumerate() {
                let c = 4 * j + o;
                let mut acc = s[c] * w[c];
                for m in 1..4 {
                    acc = s[c + 32 * m].mul_add(w[c + 32 * m], acc);
                }
                *ao = acc;
            }
            *slot = (a[0] + a[2]) + (a[1] + a[3]);
        }
        for stride in [4_usize, 2, 1] {
            let prev = lane;
            for j in 0..8 {
                lane[j] = prev[j] + prev[j ^ stride];
            }
        }
        lane[0]
    }

    /// The batched GDN recurrence and the `q`/`k` normalization before it, against the
    /// same arithmetic on the host, bit for bit: every product, fused step and sum in
    /// the kernels' order. A kernel that reorders a sum, reads another column, row,
    /// head or token, or keeps a state it should not, differs somewhere in a bit.
    #[test]
    #[ignore = "requires a CUDA GPU (a megabyte of buffers; runs beside a loaded model)"]
    fn cuda_gdn_batch_step_matches_the_host_bit_for_bit() {
        use crate::ffi::cuda::Cuda;

        let cuda = Cuda::load().unwrap();
        let dev = cuda.device(0).unwrap();
        let ctx = dev.context().unwrap();
        let stream = ctx.stream().unwrap();
        let kern = BonsaiAttnCudaKernels::load(&ctx).unwrap();

        // Six value heads on two key heads: a key head serves three value heads.
        let (nk, nv, hd) = (2_usize, 6_usize, 128_usize);
        let qk_len = nk * hd;
        let conv_c = 2 * qk_len + nv * hd;
        let (eps, q_scale) = (1e-6_f32, 1.0_f32 / 128.0_f32.sqrt());
        let mut seed = 0x9e37_79b9_u32;
        let mut noise = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / 8_388_608.0 - 1.0
        };
        let same = |what: &str, got: &[f32], want: &[f32]| {
            assert_eq!(got.len(), want.len(), "{what}: length");
            let at = got
                .iter()
                .zip(want)
                .position(|(g, w)| g.to_bits() != w.to_bits());
            assert_eq!(
                at.map(|i| (i, got[i], want[i])),
                None,
                "{what}: first place, the kernel's value, the host's"
            );
        };

        for (batch, record) in [(1_usize, true), (2, false), (8, true), (37, true)] {
            let conv: Vec<f32> = (0..batch * conv_c).map(|_| noise()).collect();
            let decay: Vec<f32> = (0..batch * nv).map(|_| 0.75 + 0.25 * noise()).collect();
            let beta: Vec<f32> = (0..batch * nv).map(|_| 0.5 + 0.5 * noise()).collect();
            let state0: Vec<f32> = (0..nv * hd * hd).map(|_| noise()).collect();

            // The host's q and k, by column.
            let mut q = vec![0.0_f32; batch * qk_len];
            let mut k = vec![0.0_f32; batch * qk_len];
            for b in 0..batch {
                for h in 0..nk {
                    for (out, at, scale) in [(&mut q, 0, q_scale), (&mut k, qk_len, 1.0)] {
                        let x = &conv[b * conv_c + at + h * hd..][..hd];
                        let gain = scale * (1.0 / (gdn_row_dot(x, x) + eps).sqrt());
                        for c in 0..hd {
                            out[b * qk_len + h * hd + c] = x[c] * gain;
                        }
                    }
                }
            }
            // The host's recurrence, a row of a head at a time.
            let mut state = state0.clone();
            let mut snap = vec![0.0_f32; nv * hd * hd];
            let mut y = vec![0.0_f32; batch * nv * hd];
            for hv in 0..nv {
                let hk = hv % nk;
                for r in 0..hd {
                    let row = (hv * hd + r) * hd;
                    for t in 0..batch {
                        let (d, be) = (decay[t * nv + hv], beta[t * nv + hv]);
                        let v = conv[t * conv_c + 2 * qk_len + hv * hd + r];
                        let kt = &k[t * qk_len + hk * hd..][..hd];
                        let qt = &q[t * qk_len + hk * hd..][..hd];
                        let s = &mut state[row..row + hd];
                        for sc in s.iter_mut() {
                            *sc *= d;
                        }
                        let e = (v - gdn_row_dot_v4(s, kt)) * be;
                        for (sc, kc) in s.iter_mut().zip(kt) {
                            *sc = e.mul_add(*kc, *sc);
                        }
                        if t == 0 && record {
                            snap[row..row + hd].copy_from_slice(s);
                        }
                        y[(t * nv + hv) * hd + r] = gdn_row_dot_v4(s, qt);
                    }
                }
            }

            let d_conv = DeviceSlice::upload(&ctx, &conv).unwrap();
            let d_decay = DeviceSlice::upload(&ctx, &decay).unwrap();
            let d_beta = DeviceSlice::upload(&ctx, &beta).unwrap();
            let mut d_state = DeviceSlice::upload(&ctx, &state0).unwrap();
            let mut d_snap = DeviceSlice::<f32>::zeroed(&ctx, nv * hd * hd).unwrap();
            let mut d_q = DeviceSlice::<f32>::zeroed(&ctx, batch * qk_len).unwrap();
            let mut d_k = DeviceSlice::<f32>::zeroed(&ctx, batch * qk_len).unwrap();
            let mut d_y = DeviceSlice::<f32>::zeroed(&ctx, batch * nv * hd).unwrap();
            kern.gdn_qk_l2norm_batch(
                &stream, &d_conv, &mut d_q, &mut d_k, conv_c, nk, hd, eps, q_scale, batch,
            )
            .unwrap();
            // Column c of a head is at gdn_qk_slot(c) of the head's 128.
            let by_column = |dev: Vec<f32>| -> Vec<f32> {
                (0..batch * qk_len)
                    .map(|i| dev[i / hd * hd + gdn_qk_slot(i % hd)])
                    .collect()
            };
            same(
                &format!("q, batch {batch}"),
                &by_column(d_q.read_on(&stream).unwrap()),
                &q,
            );
            same(
                &format!("k, batch {batch}"),
                &by_column(d_k.read_on(&stream).unwrap()),
                &k,
            );
            let mode = if record {
                GdnRecMode::RecordSpec
            } else {
                GdnRecMode::Normal
            };
            kern.gdn_step_tiled_batch(
                &stream,
                &mut d_state,
                &mut d_snap,
                &d_q,
                &d_k,
                &d_conv,
                &d_decay,
                &d_beta,
                &mut d_y,
                conv_c,
                nk,
                nv,
                hd,
                batch,
                mode,
            )
            .unwrap();
            same(
                &format!("y, batch {batch}"),
                &d_y.read_on(&stream).unwrap(),
                &y,
            );
            same(
                &format!("state, batch {batch}"),
                &d_state.read_on(&stream).unwrap(),
                &state,
            );
            // The state after the first token where asked for, and untouched where not.
            same(
                &format!("snapshot, batch {batch}, record {record}"),
                &d_snap.read_on(&stream).unwrap(),
                &snap,
            );
        }
    }

    /// The sum the alpha, beta and decay kernel makes of a token's `x` against a head's
    /// weight row: thread `j` of 256 takes columns `4 (j + 256 i) .. + 3` in turn for
    /// `i = 0, 1, ..` by fused steps from zero, a warp's 32 lanes are summed by
    /// [`gdn_lane_tree`], and the eight warps are added in turn.
    fn gdn_abd_dot(x: &[f32], w: &[f32]) -> f32 {
        let k4 = x.len() / 4;
        let mut warps = [0.0_f32; 8];
        for (wi, slot) in warps.iter_mut().enumerate() {
            let mut p = [0.0_f32; 32];
            for (l, acc) in p.iter_mut().enumerate() {
                let mut i = wi * 32 + l;
                while i < k4 {
                    for c in 4 * i..4 * i + 4 {
                        *acc = x[c].mul_add(w[c], *acc);
                    }
                    i += 256;
                }
            }
            *slot = gdn_lane_tree(p);
        }
        warps[1..].iter().fold(warps[0], |s, v| s + v)
    }

    /// The alpha, beta and decay kernel against the gate kernel fed with the two sums
    /// made on the host in the kernel's order, bit for bit. The gates are the same
    /// instructions in both kernels, so a difference is a sum made in another order,
    /// or of another column, head or token. The shapes leave the last CTA short of
    /// heads and of tokens, give threads three, two, one and no steps of columns, and
    /// the outputs carry a margin that must stay as it was.
    #[test]
    #[ignore = "requires a CUDA GPU (a megabyte of buffers; runs beside a loaded model)"]
    fn cuda_gdn_alpha_beta_decay_matches_the_host_sums_bit_for_bit() {
        use crate::ffi::cuda::Cuda;

        let cuda = Cuda::load().unwrap();
        let dev = cuda.device(0).unwrap();
        let ctx = dev.context().unwrap();
        let stream = ctx.stream().unwrap();
        let kern = BonsaiAttnCudaKernels::load(&ctx).unwrap();

        let mut seed = 0x1234_5678_u32;
        let mut noise = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / 8_388_608.0 - 1.0
        };
        const MARGIN: f32 = 7.0;
        for (nv, k, batch) in [
            (5_usize, 2052_usize, 19_usize),
            (4, 516, 8),
            (3, 1024, 1),
            (1, 4, 9),
            (48, 5120, 37),
            (7, 1024, 2),
            (6, 516, 3),
            (5, 260, 20),
            (9, 260, 21),
            (2, 8, 5),
        ] {
            let gain = 3.0 / (k as f32).sqrt();
            let wa: Vec<f32> = (0..nv * k).map(|_| gain * noise()).collect();
            let wb: Vec<f32> = (0..nv * k).map(|_| gain * noise()).collect();
            let x: Vec<f32> = (0..batch * k).map(|_| noise()).collect();
            let ssm_a: Vec<f32> = (0..nv).map(|_| -0.6 + 0.5 * noise()).collect();
            let dt_bias: Vec<f32> = (0..nv).map(|_| noise()).collect();
            let tot = batch * nv;
            let mut alpha = vec![0.0_f32; tot];
            let mut beta_raw = vec![0.0_f32; tot];
            for b in 0..batch {
                let xr = &x[b * k..(b + 1) * k];
                for hv in 0..nv {
                    alpha[b * nv + hv] = gdn_abd_dot(xr, &wa[hv * k..(hv + 1) * k]);
                    beta_raw[b * nv + hv] = gdn_abd_dot(xr, &wb[hv * k..(hv + 1) * k]);
                }
            }
            // Room past the end for any head or token a CTA holds beyond the batch.
            let room = (batch + 16) * (nv + 4);
            let margin = vec![MARGIN; room];
            let d_wa = DeviceSlice::upload(&ctx, &wa).unwrap();
            let d_wb = DeviceSlice::upload(&ctx, &wb).unwrap();
            let d_x = DeviceSlice::upload(&ctx, &x).unwrap();
            let d_sa = DeviceSlice::upload(&ctx, &ssm_a).unwrap();
            let d_dt = DeviceSlice::upload(&ctx, &dt_bias).unwrap();
            let d_alpha = DeviceSlice::upload(&ctx, &alpha).unwrap();
            let d_braw = DeviceSlice::upload(&ctx, &beta_raw).unwrap();
            let mut d_want_dec = DeviceSlice::<f32>::zeroed(&ctx, tot).unwrap();
            let mut d_want_bet = DeviceSlice::<f32>::zeroed(&ctx, tot).unwrap();
            kern.gdn_decay_gate(
                &stream,
                &d_alpha,
                &d_braw,
                &d_sa,
                &d_dt,
                &mut d_want_dec,
                &mut d_want_bet,
                nv,
                batch,
            )
            .unwrap();
            let want_dec = d_want_dec.read_on(&stream).unwrap();
            let want_bet = d_want_bet.read_on(&stream).unwrap();
            // The shape the launcher picks for the batch, then every shape by name.
            for gate_shape in [
                None,
                Some(GateShape::One),
                Some(GateShape::TwoByFour),
                Some(GateShape::FourByEight),
            ] {
                let what = format!("{nv} heads, {k} columns, {batch} tokens, {gate_shape:?}");
                let mut d_dec = DeviceSlice::upload(&ctx, &margin).unwrap();
                let mut d_bet = DeviceSlice::upload(&ctx, &margin).unwrap();
                match gate_shape {
                    None => kern.gdn_alpha_beta_decay(
                        &stream, &d_wa, &d_wb, &d_x, &d_sa, &d_dt, &mut d_dec, &mut d_bet, nv, k,
                        batch,
                    ),
                    Some(named) => kern.gdn_alpha_beta_decay_shaped(
                        named, &stream, &d_wa, &d_wb, &d_x, &d_sa, &d_dt, &mut d_dec, &mut d_bet,
                        nv, k, batch,
                    ),
                }
                .unwrap();
                for (name, got, want) in [
                    ("decay", d_dec.read_on(&stream).unwrap(), &want_dec),
                    ("beta", d_bet.read_on(&stream).unwrap(), &want_bet),
                ] {
                    let at = (0..tot).find(|&i| got[i].to_bits() != want[i].to_bits());
                    assert_eq!(
                        at.map(|i| (i, got[i], want[i])),
                        None,
                        "{what}: {name}: first place, the kernel's value, the gate kernel's"
                    );
                    let past = (tot..room).find(|&i| got[i].to_bits() != MARGIN.to_bits());
                    assert_eq!(past, None, "{what}: {name}: a store past the batch");
                    // The gates took real sums: no two tokens of a head came out the same.
                    if batch > 1 {
                        let flat = (0..nv).find(|&hv| {
                            (1..batch).all(|b| got[b * nv + hv].to_bits() == got[hv].to_bits())
                        });
                        assert_eq!(
                            flat, None,
                            "{what}: {name}: a head with one value at every token"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn gate_shapes_name_their_kernels_and_the_batches_they_serve() {
        for (gate_shape, name, heads, tokens) in [
            (GateShape::One, "bonsai_gdn_alpha_beta_decay_1x1_f32", 1, 1),
            (
                GateShape::TwoByFour,
                "bonsai_gdn_alpha_beta_decay_2x4_f32",
                2,
                4,
            ),
            (
                GateShape::FourByEight,
                "bonsai_gdn_alpha_beta_decay_f32",
                4,
                8,
            ),
        ] {
            let (kernel, h, t) = gate_shape.kernel_heads_tokens();
            assert_eq!(
                (BONSAI_ATTN_ENTRIES[kernel].name, h, t),
                (name, heads, tokens)
            );
        }
        // Where the measured times cross (the table at `GateShape::for_batch`).
        for (batch, gate_shape) in [
            (1, GateShape::One),
            (2, GateShape::One),
            (3, GateShape::TwoByFour),
            (20, GateShape::TwoByFour),
            (21, GateShape::FourByEight),
            (128, GateShape::FourByEight),
        ] {
            assert_eq!(GateShape::for_batch(batch), gate_shape, "{batch} tokens");
        }
        // The module's own text says what each kernel's CTA holds.
        let text = BONSAI_ATTN_PTX.text();
        assert!(text.contains("grid = (ceil(nv / 4), ceil(batch / 8), 1), block = (256, 1, 1);"));
        assert!(text.contains("grid = (ceil(nv / 2), ceil(batch / 4), 1), block = (256, 1, 1);"));
        assert!(text.contains("grid = (nv, batch, 1), block = (256, 1, 1);"));
    }

    fn same_bits(a: &[f32], b: &[f32]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
    }

    #[test]
    #[ignore = "requires free CUDA GPU; run explicitly after evals finish"]
    fn cuda_gdn_conv_silu_batch_matches_token_by_token_bit_for_bit() {
        use super::super::reference::gdn_conv_silu_step;
        use crate::ffi::cuda::Cuda;

        let cuda = Cuda::load().unwrap();
        let dev = cuda.device(0).unwrap();
        let ctx = dev.context().unwrap();
        let stream = ctx.stream().unwrap();
        let kern = BonsaiAttnCudaKernels::load(&ctx).unwrap();

        let mut seed = 0x0bad_5eed_u32;
        let mut noise = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / 8_388_608.0 - 1.0
        };
        const MARGIN: f32 = 7.0;
        for (channels, batch) in [
            (300_usize, 1_usize),
            (300, 2),
            (300, 3),
            (513, 7),
            (300, 16),
            (300, 17),
            (1024, 19),
            (300, 37),
            (10_240, 128),
            (300, 131),
        ] {
            let x: Vec<f32> = (0..batch * channels).map(|_| 2.0 * noise()).collect();
            let w: Vec<f32> = (0..4 * channels).map(|_| noise()).collect();
            let hist: Vec<f32> = (0..3 * channels).map(|_| 2.0 * noise()).collect();
            let d_w = DeviceSlice::upload(&ctx, &w).unwrap();

            // One token a launch, the kernel carrying the history: the outputs every batch
            // must give bit for bit. The host's f64 sums hold them to the formula.
            let mut d_hist1 = DeviceSlice::upload(&ctx, &hist).unwrap();
            let mut d_snap1 = DeviceSlice::<f32>::zeroed(&ctx, 3 * channels).unwrap();
            let mut d_replay1 = DeviceSlice::<f32>::zeroed(&ctx, channels).unwrap();
            let mut host_hist = hist.clone();
            let mut want = Vec::with_capacity(batch * channels);
            for token in x.chunks(channels) {
                let d_x1 = DeviceSlice::upload(&ctx, token).unwrap();
                let mut d_out1 = DeviceSlice::<f32>::zeroed(&ctx, channels).unwrap();
                kern.gdn_conv_silu_batch(
                    &stream,
                    &d_x1,
                    &mut d_hist1,
                    &d_w,
                    &mut d_out1,
                    &mut d_snap1,
                    &mut d_replay1,
                    channels,
                    1,
                    GdnRecMode::Normal,
                )
                .unwrap();
                let got1 = d_out1.read_on(&stream).unwrap();
                let host = gdn_conv_silu_step(token, &mut host_hist, &w, 4);
                let far = (0..channels).find(|&c| (got1[c] - host[c]).abs() > 1e-4);
                assert_eq!(
                    far.map(|c| (c, got1[c], host[c])),
                    None,
                    "{channels} channels: a token alone: channel, the kernel's value, the host's"
                );
                want.extend(got1);
            }
            assert!(
                same_bits(&d_hist1.read_on(&stream).unwrap(), &host_hist),
                "{channels} channels: the history after {batch} tokens alone"
            );
            // After token 0 the history is its rows 1 and 2, then token 0.
            let snap_want: Vec<f32> = hist[channels..]
                .iter()
                .chain(&x[..channels])
                .copied()
                .collect();

            for record in [false, true] {
                let what = format!("{channels} channels, {batch} tokens, record {record}");
                let room = batch * channels + 64;
                let d_x = DeviceSlice::upload(&ctx, &x).unwrap();
                let mut d_hist = DeviceSlice::upload(&ctx, &hist).unwrap();
                let mut d_out = DeviceSlice::upload(&ctx, &vec![MARGIN; room]).unwrap();
                let mut d_snap =
                    DeviceSlice::upload(&ctx, &vec![MARGIN; 3 * channels + 64]).unwrap();
                let mut d_replay = DeviceSlice::upload(&ctx, &vec![MARGIN; room]).unwrap();
                let mode = if record {
                    GdnRecMode::RecordSpec
                } else {
                    GdnRecMode::Normal
                };
                kern.gdn_conv_silu_batch(
                    &stream,
                    &d_x,
                    &mut d_hist,
                    &d_w,
                    &mut d_out,
                    &mut d_snap,
                    &mut d_replay,
                    channels,
                    batch,
                    mode,
                )
                .unwrap();
                let got = d_out.read_on(&stream).unwrap();
                let at = (0..batch * channels).find(|&i| got[i].to_bits() != want[i].to_bits());
                assert_eq!(
                    at.map(|i| (i / channels, i % channels, got[i], want[i])),
                    None,
                    "{what}: first token, channel, the batch's value, the token's alone"
                );
                assert!(
                    got[batch * channels..]
                        .iter()
                        .all(|v| v.to_bits() == MARGIN.to_bits()),
                    "{what}: a store past the batch's outputs"
                );
                assert!(
                    same_bits(&d_hist.read_on(&stream).unwrap(), &host_hist),
                    "{what}: the history after the batch"
                );
                let snap = d_snap.read_on(&stream).unwrap();
                let replay = d_replay.read_on(&stream).unwrap();
                let (snap_n, replay_n) = if record {
                    (3 * channels, (batch - 1) * channels)
                } else {
                    (0, 0)
                };
                assert!(
                    same_bits(&snap[..snap_n], &snap_want[..snap_n]),
                    "{what}: the history after token 0"
                );
                assert!(
                    same_bits(&replay[..replay_n], &x[channels..channels + replay_n]),
                    "{what}: the replay rows"
                );
                assert!(
                    snap[snap_n..]
                        .iter()
                        .chain(&replay[replay_n..])
                        .all(|v| v.to_bits() == MARGIN.to_bits()),
                    "{what}: a store past the snapshot or the replay rows"
                );
            }
        }
    }

    #[test]
    #[ignore = "requires CUDA GPU"]
    fn cuda_gdn_wy_tf32_matches_tiled_batch() {
        use crate::ffi::cuda::Cuda;
        let cuda = Cuda::load().unwrap();
        let dev = cuda.device(0).unwrap();
        let ctx = dev.context().unwrap();
        let stream = ctx.stream().unwrap();
        let kern = BonsaiAttnCudaKernels::load(&ctx).unwrap();

        let nk = 16_usize;
        let nv = 48_usize;
        let hd = 128_usize;
        let qk_len = nk * hd;
        let conv_c = 2 * qk_len + nv * hd;
        let eps = 1e-6_f32;
        let q_scale = 1.0_f32 / (hd as f32).sqrt();
        const MARGIN: f32 = -777.25;

        for (case_idx, &(batch, hard_reset)) in [
            (17_usize, false),
            (32, false),
            (32, true),
            (64, false),
            (96, false),
            (128, false),
            (256, false),
        ]
        .iter()
        .enumerate()
        {
            let conv: Vec<f32> = (0..batch * conv_c)
                .map(|i| {
                    let x = ((i.wrapping_mul(1_103_515_245) ^ (case_idx * 17 + 13)) % 2001) as f32
                        / 1000.0
                        - 1.0;
                    x * 0.5
                })
                .collect();
            let decay: Vec<f32> = (0..batch * nv)
                .map(|i| {
                    let t = i / nv;
                    if hard_reset && t == 5 {
                        0.0
                    } else {
                        0.82 + 0.16 * (((i * 37 + 11) % 97) as f32 / 97.0)
                    }
                })
                .collect();
            let beta: Vec<f32> = (0..batch * nv)
                .map(|i| 0.05 + 0.45 * (((i * 53 + 7) % 89) as f32 / 89.0))
                .collect();
            let state0: Vec<f32> = (0..nv * hd * hd)
                .map(|i| (((i * 29 + 3) % 101) as f32 / 100.0 - 0.5) * 0.2)
                .collect();

            let d_conv = DeviceSlice::upload(&ctx, &conv).unwrap();
            let d_decay = DeviceSlice::upload(&ctx, &decay).unwrap();
            let d_beta = DeviceSlice::upload(&ctx, &beta).unwrap();
            let mut d_q = DeviceSlice::<f32>::zeroed(&ctx, batch * qk_len).unwrap();
            let mut d_k = DeviceSlice::<f32>::zeroed(&ctx, batch * qk_len).unwrap();
            kern.gdn_qk_l2norm_batch(
                &stream, &d_conv, &mut d_q, &mut d_k, conv_c, nk, hd, eps, q_scale, batch,
            )
            .unwrap();

            let mut d_state_ref = DeviceSlice::upload(&ctx, &state0).unwrap();
            let mut d_snap = DeviceSlice::<f32>::zeroed(&ctx, nv * hd * hd).unwrap();
            let mut d_y_ref = DeviceSlice::<f32>::zeroed(&ctx, batch * nv * hd).unwrap();
            kern.gdn_step_tiled_batch(
                &stream,
                &mut d_state_ref,
                &mut d_snap,
                &d_q,
                &d_k,
                &d_conv,
                &d_decay,
                &d_beta,
                &mut d_y_ref,
                conv_c,
                nk,
                nv,
                hd,
                batch,
                GdnRecMode::Normal,
            )
            .unwrap();

            let n_chunks = batch.div_ceil(32);
            let mut d_state_wy = DeviceSlice::upload(&ctx, &state0).unwrap();
            let mut d_wy_aw = DeviceSlice::<f32>::zeroed(&ctx, nv * n_chunks * 32 * 128).unwrap();
            let mut d_wy_av = DeviceSlice::<f32>::zeroed(&ctx, nv * n_chunks * 32 * 128).unwrap();
            let mut d_wy_p = DeviceSlice::<f32>::zeroed(&ctx, nv * n_chunks * 32 * 32).unwrap();
            let mut d_wy_g = DeviceSlice::<f32>::zeroed(&ctx, nv * n_chunks * 64).unwrap();
            let mut d_y_wy =
                DeviceSlice::upload(&ctx, &vec![MARGIN; batch * nv * hd + 64]).unwrap();
            kern.gdn_step_wy_tf32_batch(
                &stream,
                &mut d_state_wy,
                &d_q,
                &d_k,
                &d_conv,
                &d_decay,
                &d_beta,
                &mut d_wy_aw,
                &mut d_wy_av,
                &mut d_wy_p,
                &mut d_wy_g,
                &mut d_y_wy,
                conv_c,
                nk,
                nv,
                hd,
                batch,
            )
            .unwrap();

            let y_ref = d_y_ref.read_on(&stream).unwrap();
            let y_wy = d_y_wy.read_on(&stream).unwrap();
            let s_ref = d_state_ref.read_on(&stream).unwrap();
            let s_wy = d_state_wy.read_on(&stream).unwrap();
            let max_y = y_ref
                .iter()
                .zip(&y_wy[..batch * nv * hd])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            let max_s = s_ref
                .iter()
                .zip(&s_wy)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_y < 1e-4 && max_s < 1e-4,
                "batch={batch} hard_reset={hard_reset}: max_y={max_y:.3e} max_s={max_s:.3e}"
            );
            assert!(
                y_wy[batch * nv * hd..]
                    .iter()
                    .all(|v| v.to_bits() == MARGIN.to_bits()),
                "batch={batch}: store past end of y_b"
            );
        }
    }

    #[test]
    #[ignore = "requires CUDA GPU"]
    fn cuda_gqa_q4_tc_f16pc_matches_tc() {
        use crate::ffi::cuda::Cuda;
        let cuda = Cuda::load().unwrap();
        let dev = cuda.device(0).unwrap();
        let ctx = dev.context().unwrap();
        let stream = ctx.stream().unwrap();
        let kern = BonsaiAttnCudaKernels::load(&ctx).unwrap();

        let (nh, nkv, hd) = (24_usize, 4_usize, 256_usize);
        let max_seq = 32_832_usize;
        let mut st = 0x9e37_79b9_7f4a_7c15_u64;
        let kc = random_q4_cache(&mut st, nkv, max_seq);
        let vc = random_q4_cache(&mut st, nkv, max_seq);
        let d_kc = DeviceSlice::upload(&ctx, &kc).unwrap();
        let d_vc = DeviceSlice::upload(&ctx, &vc).unwrap();
        let max_batch = 128_usize;
        let rows = max_batch * nh;
        let q: Vec<f32> = (0..rows * hd)
            .map(|_| 4.0 * ((xorshift(&mut st) >> 40) as f32 / (1_u64 << 24) as f32 - 0.5))
            .collect();
        let gate: Vec<f32> = (0..rows * hd)
            .map(|_| 2.0 * ((xorshift(&mut st) >> 40) as f32 / (1_u64 << 24) as f32 - 0.5))
            .collect();
        let d_q = DeviceSlice::upload(&ctx, &q).unwrap();
        let d_g = DeviceSlice::upload(&ctx, &gate).unwrap();
        let cap = rows * 16;
        let mut d_pm = DeviceSlice::<f32>::zeroed(&ctx, cap).unwrap();
        let mut d_pl = DeviceSlice::<f32>::zeroed(&ctx, cap).unwrap();
        let mut d_po = DeviceSlice::<f32>::zeroed(&ctx, cap * hd).unwrap();
        let mut d_out_a = DeviceSlice::<f32>::zeroed(&ctx, rows * hd).unwrap();
        let mut d_out_b = DeviceSlice::<f32>::zeroed(&ctx, rows * hd).unwrap();
        let scale = 1.0_f32 / (256.0_f32).sqrt();

        for &(batch, pos, n_splits) in &[
            (9_usize, 0_usize, 16_usize),
            (11, 17, 16),
            (17, 63, 16),
            (32, 0, 16),
            (32, 1024, 8),
            (64, 513, 16),
            (128, 0, 16),
            (128, 8000, 16),
            (128, 32_000, 16),
        ] {
            let d_pos = DeviceSlice::upload(&ctx, &[pos as u32]).unwrap();
            let q_tiles = (6 * batch).div_ceil(64) as u32;
            let dims = LaunchDims {
                grid: if batch <= 10 {
                    [nkv as u32, n_splits as u32, q_tiles]
                } else {
                    [q_tiles, n_splits as u32, nkv as u32]
                },
                block: [128, 1, 1],
                shared_mem_bytes: 0,
            };
            kern.go(
                GQA_Q4_TC,
                &stream,
                dims,
                &[
                    d_q.arg(),
                    d_kc.arg(),
                    d_vc.arg(),
                    d_pm.arg(),
                    d_pl.arg(),
                    d_po.arg(),
                    Arg::U32(nh as u32),
                    Arg::U32(nkv as u32),
                    Arg::U32(max_seq as u32),
                    d_pos.arg(),
                    Arg::F32(scale),
                    Arg::U32(n_splits as u32),
                    Arg::U32(batch as u32),
                ],
            )
            .unwrap();
            kern.combine_v2(
                &stream,
                &d_pm,
                &d_pl,
                &d_po,
                &d_g,
                &mut d_out_a,
                nh,
                hd,
                n_splits,
                batch,
            )
            .unwrap();

            kern.gqa_q4_partials(
                &stream, &d_q, &d_kc, &d_vc, &mut d_pm, &mut d_pl, &mut d_po, nh, nkv, hd, &d_pos,
                max_seq, n_splits, batch,
            )
            .unwrap();
            kern.combine_v2(
                &stream,
                &d_pm,
                &d_pl,
                &d_po,
                &d_g,
                &mut d_out_b,
                nh,
                hd,
                n_splits,
                batch,
            )
            .unwrap();

            let out_a = d_out_a.read_on(&stream).unwrap();
            let out_b = d_out_b.read_on(&stream).unwrap();
            let n = batch * nh * hd;
            let mut max_err = 0.0_f32;
            let mut sum2 = 0.0_f64;
            for i in 0..n {
                assert!(out_b[i].is_finite(), "non-finite at {i}");
                let d = (out_a[i] - out_b[i]).abs();
                if d > max_err {
                    max_err = d;
                }
                sum2 += f64::from(d) * f64::from(d);
            }
            let rms = (sum2 / n as f64).sqrt();
            assert!(
                max_err < 3e-4 && rms < 3e-5,
                "batch={batch} pos={pos} splits={n_splits}: max_err={max_err:.3e} rms={rms:.3e}"
            );
        }

        // Uniform-attention FP16 overflow stress test:
        // Q = 0 (all scores == 0 => uniform weights across 32,000 keys / 4 splits = 8,000 keys/split!),
        // V = +14.0 everywhere (Q4_0 d=2.0, nibble=15 => (15-8)*2.0 = 14.0; unguarded sum = 8000*14 = 112,000 > 65,504!).
        let q_zero = vec![0.0_f32; 16 * nh * hd];
        let g_zero = vec![0.0_f32; 16 * nh * hd]; // sigmoid(0) = 0.5 => exact output = 7.0
        let mut vc_big = vec![0_u8; nkv * max_seq * BONSAI_KV_Q4_ROW_BYTES];
        let mut blk18 = [0xff_u8; 18];
        blk18[0] = 0x00;
        blk18[1] = 0x40; // f16 2.0
        for slot in vc_big.chunks_exact_mut(18) {
            slot.copy_from_slice(&blk18);
        }
        let d_qz = DeviceSlice::upload(&ctx, &q_zero).unwrap();
        let d_gz = DeviceSlice::upload(&ctx, &g_zero).unwrap();
        let d_vcb = DeviceSlice::upload(&ctx, &vc_big).unwrap();
        let d_pos_u = DeviceSlice::upload(&ctx, &[32_000_u32]).unwrap();
        kern.gqa_q4_partials(
            &stream, &d_qz, &d_kc, &d_vcb, &mut d_pm, &mut d_pl, &mut d_po, nh, nkv, hd, &d_pos_u,
            max_seq, 4, 16,
        )
        .unwrap();
        kern.combine_v2(
            &stream,
            &d_pm,
            &d_pl,
            &d_po,
            &d_gz,
            &mut d_out_b,
            nh,
            hd,
            4,
            16,
        )
        .unwrap();
        let out_u = d_out_b.read_on(&stream).unwrap();
        for (i, &val) in out_u[..16 * nh * hd].iter().enumerate() {
            assert!(
                val.is_finite() && (val - 7.0).abs() < 0.6,
                "uniform overflow stress[{i}] = {val} (expected finite ~7.0)"
            );
        }
    }

    #[test]
    #[ignore = "requires a CUDA GPU (a few MiB; runs beside a loaded model)"]
    fn cuda_gdn_abd_tf32_matches_exact() {
        use crate::ffi::cuda::Cuda;

        let cuda = Cuda::load().unwrap();
        let dev = cuda.device(0).unwrap();
        let ctx = dev.context().unwrap();
        let stream = ctx.stream().unwrap();
        let kern = BonsaiAttnCudaKernels::load(&ctx).unwrap();

        let mut seed = 0x5a3c_19e7_u32;
        let mut noise = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / 8_388_608.0 - 1.0
        };
        const MARGIN: f32 = -9.25;
        for (nv, k, batch) in [
            (7_usize, 4_usize, 9_usize),
            (5, 260, 17),
            (13, 516, 19),
            (48, 5120, 65),
            (48, 5120, 128),
            (48, 5120, 256),
            (56, 512, 65),
        ] {
            let gain = 3.0 / (k as f32).sqrt();
            let wa: Vec<f32> = (0..nv * k).map(|_| gain * noise()).collect();
            let wb: Vec<f32> = (0..nv * k).map(|_| gain * noise()).collect();
            let x: Vec<f32> = (0..batch * k).map(|_| noise()).collect();
            let ssm_a: Vec<f32> = (0..nv).map(|_| -0.6 + 0.5 * noise()).collect();
            let dt_bias: Vec<f32> = (0..nv).map(|_| noise()).collect();
            let tot = batch * nv;
            let room = (batch + 16) * (nv + 8);
            let margin = vec![MARGIN; room];

            let d_wa = DeviceSlice::upload(&ctx, &wa).unwrap();
            let d_wb = DeviceSlice::upload(&ctx, &wb).unwrap();
            let d_x = DeviceSlice::upload(&ctx, &x).unwrap();
            let d_sa = DeviceSlice::upload(&ctx, &ssm_a).unwrap();
            let d_dt = DeviceSlice::upload(&ctx, &dt_bias).unwrap();

            let mut d_ref_d = DeviceSlice::<f32>::zeroed(&ctx, tot).unwrap();
            let mut d_ref_b = DeviceSlice::<f32>::zeroed(&ctx, tot).unwrap();
            kern.gdn_alpha_beta_decay(
                &stream,
                &d_wa,
                &d_wb,
                &d_x,
                &d_sa,
                &d_dt,
                &mut d_ref_d,
                &mut d_ref_b,
                nv,
                k,
                batch,
            )
            .unwrap();
            let ref_d = d_ref_d.read_on(&stream).unwrap();
            let ref_b = d_ref_b.read_on(&stream).unwrap();

            let mut d_part = DeviceSlice::<f32>::zeroed(&ctx, 32 * batch * 96).unwrap();
            let mut d_got_d = DeviceSlice::upload(&ctx, &margin).unwrap();
            let mut d_got_b = DeviceSlice::upload(&ctx, &margin).unwrap();
            kern.gdn_alpha_beta_decay_tf32(
                &stream,
                &d_wa,
                &d_wb,
                &d_x,
                &d_sa,
                &d_dt,
                &mut d_part,
                &mut d_got_d,
                &mut d_got_b,
                nv,
                k,
                batch,
            )
            .unwrap();
            let got_d = d_got_d.read_on(&stream).unwrap();
            let got_b = d_got_b.read_on(&stream).unwrap();

            let mut max_d = 0.0_f32;
            let mut max_b = 0.0_f32;
            let mut s2_d = 0.0_f64;
            let mut s2_b = 0.0_f64;
            for i in 0..tot {
                assert!(got_d[i].is_finite() && got_b[i].is_finite());
                let dd = (got_d[i] - ref_d[i]).abs();
                let db = (got_b[i] - ref_b[i]).abs();
                if dd > max_d {
                    max_d = dd;
                }
                if db > max_b {
                    max_b = db;
                }
                s2_d += f64::from(dd) * f64::from(dd);
                s2_b += f64::from(db) * f64::from(db);
            }
            let rms_d = (s2_d / tot as f64).sqrt();
            let rms_b = (s2_b / tot as f64).sqrt();
            assert!(
                max_d < 3e-4 && max_b < 3e-4 && rms_d < 1e-4 && rms_b < 1e-4,
                "nv={nv} k={k} batch={batch}: max_d={max_d:.3e} max_b={max_b:.3e} rms_d={rms_d:.3e} rms_b={rms_b:.3e}"
            );
            assert!(
                got_d[tot..room]
                    .iter()
                    .all(|&v| v.to_bits() == MARGIN.to_bits()),
                "nv={nv} k={k} batch={batch}: decay margin clobbered"
            );
            assert!(
                got_b[tot..room]
                    .iter()
                    .all(|&v| v.to_bits() == MARGIN.to_bits()),
                "nv={nv} k={k} batch={batch}: beta margin clobbered"
            );
        }
    }

    #[test]
    #[ignore = "requires CUDA GPU"]
    fn cuda_gdn_replay_from_snap_matches_copy_and_step_bit_for_bit() {
        use crate::ffi::cuda::Cuda;
        let cuda = Cuda::load().unwrap();
        let dev = cuda.device(0).unwrap();
        let ctx = dev.context().unwrap();
        let stream = ctx.stream().unwrap();
        let kern = BonsaiAttnCudaKernels::load(&ctx).unwrap();

        let nk = 4_usize;
        let nv = 12_usize;
        let hd = 128_usize;
        let qk_len = nk * hd;
        let conv_c = 2 * qk_len + nv * hd; // 2560
        let slen = nv * hd * hd;
        let eps = 1e-6_f32;
        let q_scale = 1.0_f32 / (hd as f32).sqrt();
        const MARGIN: f32 = 7.0;
        const POISON: f32 = -999.0;

        let mut seed = 0x51a7_c0de_u32;
        let mut noise = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / 8_388_608.0 - 1.0
        };

        for (verify_batch, accepts) in [
            (8_usize, &[1_usize, 2, 3, 4, 5, 6, 7, 2][..]),
            (20_usize, &[1_usize, 5, 16, 17, 19][..]),
        ] {
            let qkv: Vec<f32> = (0..verify_batch * conv_c).map(|_| 1.5 * noise()).collect();
            let conv_w: Vec<f32> = (0..4 * conv_c).map(|_| 0.5 * noise()).collect();
            let hist0: Vec<f32> = (0..3 * conv_c).map(|_| 1.5 * noise()).collect();
            let state0: Vec<f32> = (0..slen).map(|_| 0.25 * noise()).collect();
            let decay: Vec<f32> = (0..verify_batch * nv)
                .map(|_| 0.80 + 0.18 * (noise() * 0.5 + 0.5))
                .collect();
            let beta: Vec<f32> = (0..verify_batch * nv)
                .map(|_| 0.05 + 0.45 * (noise() * 0.5 + 0.5))
                .collect();

            let d_qkv = DeviceSlice::upload(&ctx, &qkv).unwrap();
            let d_conv_w = DeviceSlice::upload(&ctx, &conv_w).unwrap();
            let d_decay = DeviceSlice::upload(&ctx, &decay).unwrap();
            let d_beta = DeviceSlice::upload(&ctx, &beta).unwrap();

            // 1. Speculative verify pass (`RecordSpec`) records post-t0 snapshots and replay_qkv.
            let mut d_hist = DeviceSlice::upload(&ctx, &hist0).unwrap();
            let mut d_hist_snap = DeviceSlice::<f32>::zeroed(&ctx, 3 * conv_c).unwrap();
            let mut d_replay_qkv =
                DeviceSlice::<f32>::zeroed(&ctx, (verify_batch - 1) * conv_c).unwrap();
            let mut d_conv_v = DeviceSlice::<f32>::zeroed(&ctx, verify_batch * conv_c).unwrap();
            let mut d_q_v = DeviceSlice::<f32>::zeroed(&ctx, verify_batch * qk_len).unwrap();
            let mut d_k_v = DeviceSlice::<f32>::zeroed(&ctx, verify_batch * qk_len).unwrap();
            let mut d_state = DeviceSlice::upload(&ctx, &state0).unwrap();
            let mut d_state_snap = DeviceSlice::<f32>::zeroed(&ctx, slen).unwrap();
            let mut d_y_v = DeviceSlice::<f32>::zeroed(&ctx, verify_batch * nv * hd).unwrap();

            kern.gdn_conv_silu_batch(
                &stream,
                &d_qkv,
                &mut d_hist,
                &d_conv_w,
                &mut d_conv_v,
                &mut d_hist_snap,
                &mut d_replay_qkv,
                conv_c,
                verify_batch,
                GdnRecMode::RecordSpec,
            )
            .unwrap();
            kern.gdn_qk_l2norm_batch(
                &stream,
                &d_conv_v,
                &mut d_q_v,
                &mut d_k_v,
                conv_c,
                nk,
                hd,
                eps,
                q_scale,
                verify_batch,
            )
            .unwrap();
            kern.gdn_step_tiled_batch(
                &stream,
                &mut d_state,
                &mut d_state_snap,
                &d_q_v,
                &d_k_v,
                &d_conv_v,
                &d_decay,
                &d_beta,
                &mut d_y_v,
                conv_c,
                nk,
                nv,
                hd,
                verify_batch,
                GdnRecMode::RecordSpec,
            )
            .unwrap();

            let hist_snap_ref = d_hist_snap.read_on(&stream).unwrap();
            let state_snap_ref = d_state_snap.read_on(&stream).unwrap();

            // Shape validation: ReplayFromSnap requires `(batch + 1) * nv` decay/beta and full snap.
            let d_short_dec = DeviceSlice::<f32>::zeroed(&ctx, (verify_batch - 1) * nv).unwrap();
            let mut d_short_snap = DeviceSlice::<f32>::zeroed(&ctx, 16).unwrap();
            assert!(matches!(
                kern.gdn_conv_silu_batch(
                    &stream,
                    &d_replay_qkv,
                    &mut d_hist,
                    &d_conv_w,
                    &mut d_conv_v,
                    &mut d_short_snap,
                    &mut d_q_v,
                    conv_c,
                    1,
                    GdnRecMode::ReplayFromSnap,
                ),
                Err(Refusal::Shape { .. })
            ));
            assert!(matches!(
                kern.gdn_step_tiled_batch(
                    &stream,
                    &mut d_state,
                    &mut d_state_snap,
                    &d_q_v,
                    &d_k_v,
                    &d_conv_v,
                    &d_short_dec,
                    &d_beta,
                    &mut d_y_v,
                    conv_c,
                    nk,
                    nv,
                    hd,
                    verify_batch - 1,
                    GdnRecMode::ReplayFromSnap,
                ),
                Err(Refusal::Shape { .. })
            ));
            assert!(matches!(
                kern.gdn_step_tiled_batch(
                    &stream,
                    &mut d_state,
                    &mut d_short_snap,
                    &d_q_v,
                    &d_k_v,
                    &d_conv_v,
                    &d_decay,
                    &d_beta,
                    &mut d_y_v,
                    conv_c,
                    nk,
                    nv,
                    hd,
                    1,
                    GdnRecMode::ReplayFromSnap,
                ),
                Err(Refusal::Shape { .. })
            ));

            // 2. Compare ReplayFromSnap against explicit copy_f32 + Normal across all accept counts
            //    (including back-to-back calls simulating `rewind_round`).
            for &n_accept in accepts {
                // Baseline: explicit copy_f32 + Normal with shifted decay/beta
                let mut d_ref_hist = DeviceSlice::upload(&ctx, &vec![POISON; 3 * conv_c]).unwrap();
                let mut d_ref_state = DeviceSlice::upload(&ctx, &vec![POISON; slen]).unwrap();
                let mut d_ref_dec = DeviceSlice::<f32>::zeroed(&ctx, n_accept * nv).unwrap();
                let mut d_ref_bet = DeviceSlice::<f32>::zeroed(&ctx, n_accept * nv).unwrap();
                let mut d_ref_conv = DeviceSlice::<f32>::zeroed(&ctx, n_accept * conv_c).unwrap();
                let mut d_ref_q = DeviceSlice::<f32>::zeroed(&ctx, n_accept * qk_len).unwrap();
                let mut d_ref_k = DeviceSlice::<f32>::zeroed(&ctx, n_accept * qk_len).unwrap();
                let mut d_ref_y = DeviceSlice::<f32>::zeroed(&ctx, n_accept * nv * hd).unwrap();
                let mut d_dummy_snap = DeviceSlice::<f32>::zeroed(&ctx, 3 * conv_c).unwrap();
                let mut d_dummy_rqkv = DeviceSlice::<f32>::zeroed(&ctx, n_accept * conv_c).unwrap();
                let mut d_dummy_ssnap = DeviceSlice::<f32>::zeroed(&ctx, slen).unwrap();

                kern.copy_f32(&stream, &mut d_ref_hist, &d_hist_snap, 0, 0, 3 * conv_c)
                    .unwrap();
                kern.copy_f32(&stream, &mut d_ref_state, &d_state_snap, 0, 0, slen)
                    .unwrap();
                kern.copy_f32(&stream, &mut d_ref_dec, &d_decay, 0, nv, n_accept * nv)
                    .unwrap();
                kern.copy_f32(&stream, &mut d_ref_bet, &d_beta, 0, nv, n_accept * nv)
                    .unwrap();
                kern.gdn_conv_silu_batch(
                    &stream,
                    &d_replay_qkv,
                    &mut d_ref_hist,
                    &d_conv_w,
                    &mut d_ref_conv,
                    &mut d_dummy_snap,
                    &mut d_dummy_rqkv,
                    conv_c,
                    n_accept,
                    GdnRecMode::Normal,
                )
                .unwrap();
                kern.gdn_qk_l2norm_batch(
                    &stream,
                    &d_ref_conv,
                    &mut d_ref_q,
                    &mut d_ref_k,
                    conv_c,
                    nk,
                    hd,
                    eps,
                    q_scale,
                    n_accept,
                )
                .unwrap();
                kern.gdn_step_tiled_batch(
                    &stream,
                    &mut d_ref_state,
                    &mut d_dummy_ssnap,
                    &d_ref_q,
                    &d_ref_k,
                    &d_ref_conv,
                    &d_ref_dec,
                    &d_ref_bet,
                    &mut d_ref_y,
                    conv_c,
                    nk,
                    nv,
                    hd,
                    n_accept,
                    GdnRecMode::Normal,
                )
                .unwrap();

                // Fused ReplayFromSnap: poison live state, pass full d_decay/d_beta & snapshots.
                let mut d_got_hist = DeviceSlice::upload(&ctx, &vec![POISON; 3 * conv_c]).unwrap();
                let mut d_got_state = DeviceSlice::upload(&ctx, &vec![POISON; slen]).unwrap();
                let mut d_got_conv =
                    DeviceSlice::upload(&ctx, &vec![MARGIN; n_accept * conv_c + 64]).unwrap();
                let mut d_got_q = DeviceSlice::<f32>::zeroed(&ctx, n_accept * qk_len).unwrap();
                let mut d_got_k = DeviceSlice::<f32>::zeroed(&ctx, n_accept * qk_len).unwrap();
                let mut d_got_y =
                    DeviceSlice::upload(&ctx, &vec![MARGIN; n_accept * nv * hd + 64]).unwrap();
                let mut d_untouched_rqkv =
                    DeviceSlice::upload(&ctx, &vec![MARGIN; n_accept * conv_c + 64]).unwrap();

                kern.gdn_conv_silu_batch(
                    &stream,
                    &d_replay_qkv,
                    &mut d_got_hist,
                    &d_conv_w,
                    &mut d_got_conv,
                    &mut d_hist_snap,
                    &mut d_untouched_rqkv,
                    conv_c,
                    n_accept,
                    GdnRecMode::ReplayFromSnap,
                )
                .unwrap();
                kern.gdn_qk_l2norm_batch(
                    &stream,
                    &d_got_conv,
                    &mut d_got_q,
                    &mut d_got_k,
                    conv_c,
                    nk,
                    hd,
                    eps,
                    q_scale,
                    n_accept,
                )
                .unwrap();
                kern.gdn_step_tiled_batch(
                    &stream,
                    &mut d_got_state,
                    &mut d_state_snap,
                    &d_got_q,
                    &d_got_k,
                    &d_got_conv,
                    &d_decay,
                    &d_beta,
                    &mut d_got_y,
                    conv_c,
                    nk,
                    nv,
                    hd,
                    n_accept,
                    GdnRecMode::ReplayFromSnap,
                )
                .unwrap();

                let tag = format!("verify_batch={verify_batch} n_accept={n_accept}");
                let got_conv = d_got_conv.read_on(&stream).unwrap();
                let ref_conv = d_ref_conv.read_on(&stream).unwrap();
                assert!(
                    same_bits(&got_conv[..n_accept * conv_c], &ref_conv),
                    "{tag}: conv_out bit mismatch"
                );
                assert!(
                    got_conv[n_accept * conv_c..]
                        .iter()
                        .all(|&v| v.to_bits() == MARGIN.to_bits()),
                    "{tag}: conv_out margin clobbered"
                );
                assert!(
                    same_bits(
                        &d_got_hist.read_on(&stream).unwrap(),
                        &d_ref_hist.read_on(&stream).unwrap()
                    ),
                    "{tag}: conv_hist bit mismatch"
                );
                let got_y = d_got_y.read_on(&stream).unwrap();
                let ref_y = d_ref_y.read_on(&stream).unwrap();
                assert!(
                    same_bits(&got_y[..n_accept * nv * hd], &ref_y),
                    "{tag}: y_b bit mismatch"
                );
                assert!(
                    got_y[n_accept * nv * hd..]
                        .iter()
                        .all(|&v| v.to_bits() == MARGIN.to_bits()),
                    "{tag}: y_b margin clobbered"
                );
                assert!(
                    same_bits(
                        &d_got_state.read_on(&stream).unwrap(),
                        &d_ref_state.read_on(&stream).unwrap()
                    ),
                    "{tag}: ssm_state bit mismatch"
                );
                // Snapshots & unused replay_qkv buffer must stay completely untouched.
                assert!(
                    same_bits(&d_hist_snap.read_on(&stream).unwrap(), &hist_snap_ref),
                    "{tag}: conv_hist_snap mutated during ReplayFromSnap"
                );
                assert!(
                    same_bits(&d_state_snap.read_on(&stream).unwrap(), &state_snap_ref),
                    "{tag}: ssm_state_snap mutated during ReplayFromSnap"
                );
                assert!(
                    d_untouched_rqkv
                        .read_on(&stream)
                        .unwrap()
                        .iter()
                        .all(|&v| v.to_bits() == MARGIN.to_bits()),
                    "{tag}: replay_qkv arg touched during ReplayFromSnap"
                );
            }
        }
    }

    #[test]
    #[ignore = "requires a CUDA GPU (a few MiB; runs beside a loaded model)"]
    fn cuda_gdn_splitk_conv_silu_and_step_v4_match_references_bit_for_bit() {
        use crate::ffi::cuda::Cuda;
        let cuda = Cuda::load().unwrap();
        let dev = cuda.device(0).unwrap();
        let ctx = dev.context().unwrap();
        let stream = ctx.stream().unwrap();
        let kern = BonsaiAttnCudaKernels::load(&ctx).unwrap();

        const MARGIN: f32 = -7.25_f32;
        let mut seed = 0x2468_ace1_u32;
        let mut rng = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / 8_388_608.0 - 1.0
        };

        // 1. gdn_splitk_conv_silu_batch across sk = 1, 2, 3, 4, batches 1..77, Normal/RecordSpec/Replay
        let conv_c = 512_usize;
        let w_h: Vec<f32> = (0..conv_c * 4).map(|_| 0.4 * rng()).collect();
        let d_w = DeviceSlice::upload(&ctx, &w_h).unwrap();
        for (batch, sk, mode) in [
            (1_usize, 4_usize, GdnRecMode::Normal),
            (4, 2, GdnRecMode::Normal),
            (8, 4, GdnRecMode::RecordSpec),
            (8, 2, GdnRecMode::RecordSpec),
            (20, 3, GdnRecMode::Normal),
            (77, 2, GdnRecMode::Normal),
            (5, 3, GdnRecMode::ReplayFromSnap),
        ] {
            let bc = batch * conv_c;
            let hist_h: Vec<f32> = (0..3 * conv_c).map(|_| 0.5 * rng()).collect();
            let hsnap_h: Vec<f32> = (0..3 * conv_c).map(|_| 0.5 * rng()).collect();
            let mut part_h: Vec<f32> = (0..sk * bc).map(|_| 0.35 * rng()).collect();
            for i in 0..16.min(bc) {
                for s in 0..sk {
                    part_h[s * bc + i] = -0.0_f32;
                }
            }
            // Exact sequential f32 sum matching splitk_reduce (+0.0 init)
            let mut red_h = vec![0.0_f32; bc];
            for s in 0..sk {
                for i in 0..bc {
                    red_h[i] += part_h[s * bc + i];
                }
            }

            let d_part = DeviceSlice::upload(&ctx, &part_h).unwrap();
            let d_red = DeviceSlice::upload(&ctx, &red_h).unwrap();
            let mut d_ref_hist = DeviceSlice::upload(&ctx, &hist_h).unwrap();
            let mut d_got_hist = DeviceSlice::upload(&ctx, &hist_h).unwrap();
            let mut d_ref_hsnap = DeviceSlice::upload(&ctx, &hsnap_h).unwrap();
            let mut d_got_hsnap = DeviceSlice::upload(&ctx, &hsnap_h).unwrap();
            let mut d_ref_out = DeviceSlice::<f32>::zeroed(&ctx, bc).unwrap();
            let mut d_got_out = DeviceSlice::upload(&ctx, &vec![MARGIN; bc + 64]).unwrap();
            let rq_len = batch.saturating_sub(1).max(1) * conv_c;
            let mut d_ref_rq = DeviceSlice::upload(&ctx, &vec![MARGIN; rq_len]).unwrap();
            let mut d_got_rq = DeviceSlice::upload(&ctx, &vec![MARGIN; rq_len + 64]).unwrap();

            kern.gdn_conv_silu_batch(
                &stream,
                &d_red,
                &mut d_ref_hist,
                &d_w,
                &mut d_ref_out,
                &mut d_ref_hsnap,
                &mut d_ref_rq,
                conv_c,
                batch,
                mode,
            )
            .unwrap();
            kern.gdn_splitk_conv_silu_batch(
                &stream,
                &d_part,
                &mut d_got_hist,
                &d_w,
                &mut d_got_out,
                &mut d_got_hsnap,
                &mut d_got_rq,
                conv_c,
                batch,
                mode,
                sk,
            )
            .unwrap();

            let tag = format!("splitk_conv batch={batch} sk={sk} mode={mode:?}");
            let got_out = d_got_out.read_on(&stream).unwrap();
            let ref_out = d_ref_out.read_on(&stream).unwrap();
            assert!(same_bits(&got_out[..bc], &ref_out), "{tag}: out mismatch");
            assert!(
                got_out[bc..]
                    .iter()
                    .all(|&v| v.to_bits() == MARGIN.to_bits()),
                "{tag}: out margin clobbered"
            );
            assert!(
                same_bits(
                    &d_got_hist.read_on(&stream).unwrap(),
                    &d_ref_hist.read_on(&stream).unwrap()
                ),
                "{tag}: hist mismatch"
            );
            assert!(
                same_bits(
                    &d_got_hsnap.read_on(&stream).unwrap(),
                    &d_ref_hsnap.read_on(&stream).unwrap()
                ),
                "{tag}: hsnap mismatch"
            );
            let got_rq = d_got_rq.read_on(&stream).unwrap();
            let ref_rq = d_ref_rq.read_on(&stream).unwrap();
            assert!(
                same_bits(&got_rq[..rq_len], &ref_rq),
                "{tag}: rqkv mismatch"
            );
            assert!(
                got_rq[rq_len..]
                    .iter()
                    .all(|&v| v.to_bits() == MARGIN.to_bits()),
                "{tag}: rqkv margin clobbered"
            );
        }

        // 2. Parity of GDN_STEP_TILED_BATCH_V4 (3-shfl + double-buffered smem) vs legacy scalar
        //    GDN_STEP_TILED_BATCH across B=1..8 and Normal/RecordSpec/ReplayFromSnap
        let nk = 4_usize;
        let nv = 12_usize;
        let hd = 128_usize;
        let qk_len = nk * hd;
        let gdn_conv_c = 2 * qk_len + nv * hd;
        let slen = nv * hd * hd;
        for (batch, mode) in [
            (1_usize, GdnRecMode::Normal),
            (3, GdnRecMode::Normal),
            (5, GdnRecMode::Normal),
            (8, GdnRecMode::Normal),
            (8, GdnRecMode::RecordSpec),
            (6, GdnRecMode::ReplayFromSnap),
        ] {
            let st_h: Vec<f32> = (0..slen).map(|_| 0.1 * rng()).collect();
            let snap_h: Vec<f32> = (0..slen).map(|_| 0.1 * rng()).collect();
            let qb_h: Vec<f32> = (0..batch * qk_len).map(|_| 0.08 * rng()).collect();
            let kb_h: Vec<f32> = (0..batch * qk_len).map(|_| 0.08 * rng()).collect();
            let conv_h: Vec<f32> = (0..batch * gdn_conv_c).map(|_| 0.25 * rng()).collect();
            let dec_toks = if mode == GdnRecMode::ReplayFromSnap {
                batch + 1
            } else {
                batch
            };
            let dec_h: Vec<f32> = (0..dec_toks * nv)
                .map(|_| 0.5 + 0.4 * rng().abs())
                .collect();
            let bet_h: Vec<f32> = (0..dec_toks * nv)
                .map(|_| 0.1 + 0.3 * rng().abs())
                .collect();

            let d_q = DeviceSlice::upload(&ctx, &qb_h).unwrap();
            let d_k = DeviceSlice::upload(&ctx, &kb_h).unwrap();
            let d_conv = DeviceSlice::upload(&ctx, &conv_h).unwrap();
            let d_dec = DeviceSlice::upload(&ctx, &dec_h).unwrap();
            let d_bet = DeviceSlice::upload(&ctx, &bet_h).unwrap();

            let d_ref_st = DeviceSlice::upload(&ctx, &st_h).unwrap();
            let d_ref_snap = DeviceSlice::upload(&ctx, &snap_h).unwrap();
            let d_ref_y = DeviceSlice::<f32>::zeroed(&ctx, batch * nv * hd).unwrap();
            let mut d_got_st = DeviceSlice::upload(&ctx, &st_h).unwrap();
            let mut d_got_snap = DeviceSlice::upload(&ctx, &snap_h).unwrap();
            let mut d_got_y =
                DeviceSlice::upload(&ctx, &vec![MARGIN; batch * nv * hd + 64]).unwrap();

            let dims = LaunchDims {
                grid: [u32_of(nv).unwrap(), 8, 1],
                block: [128, 1, 1],
                shared_mem_bytes: 0,
            };
            kern.go(
                GDN_STEP_TILED_BATCH,
                &stream,
                dims,
                &[
                    d_ref_st.arg(),
                    d_ref_snap.arg(),
                    d_q.arg(),
                    d_k.arg(),
                    d_conv.arg(),
                    d_dec.arg(),
                    d_bet.arg(),
                    d_ref_y.arg(),
                    Arg::U32(u32_of(gdn_conv_c).unwrap()),
                    Arg::U32(u32_of(qk_len).unwrap()),
                    Arg::U32(u32_of(nk).unwrap()),
                    Arg::U32(u32_of(nv).unwrap()),
                    Arg::U32(u32_of(hd).unwrap()),
                    Arg::U32(u32_of(batch).unwrap()),
                    Arg::U32(mode as u32),
                ],
            )
            .unwrap();
            kern.gdn_step_tiled_batch(
                &stream,
                &mut d_got_st,
                &mut d_got_snap,
                &d_q,
                &d_k,
                &d_conv,
                &d_dec,
                &d_bet,
                &mut d_got_y,
                gdn_conv_c,
                nk,
                nv,
                hd,
                batch,
                mode,
            )
            .unwrap();

            let tag = format!("gdn_step_v4 batch={batch} mode={mode:?}");
            let got_y = d_got_y.read_on(&stream).unwrap();
            let ref_y = d_ref_y.read_on(&stream).unwrap();
            let max_y = got_y[..batch * nv * hd]
                .iter()
                .zip(&ref_y)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(max_y <= 1e-6, "{tag}: max_y={max_y}");
            assert!(
                got_y[batch * nv * hd..]
                    .iter()
                    .all(|&v| v.to_bits() == MARGIN.to_bits()),
                "{tag}: y margin clobbered"
            );
            let max_st = d_got_st
                .read_on(&stream)
                .unwrap()
                .iter()
                .zip(&d_ref_st.read_on(&stream).unwrap())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(max_st <= 1e-6, "{tag}: max_st={max_st}");
            let max_sn = d_got_snap
                .read_on(&stream)
                .unwrap()
                .iter()
                .zip(&d_ref_snap.read_on(&stream).unwrap())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(max_sn <= 1e-6, "{tag}: max_sn={max_sn}");
        }

        // Shape-error guards for sk == 0 and undersized part_b
        let d_z = DeviceSlice::<f32>::zeroed(&ctx, conv_c).unwrap();
        let mut d_h = DeviceSlice::<f32>::zeroed(&ctx, 3 * conv_c).unwrap();
        let mut d_hs = DeviceSlice::<f32>::zeroed(&ctx, 3 * conv_c).unwrap();
        let mut d_o = DeviceSlice::<f32>::zeroed(&ctx, conv_c).unwrap();
        let mut d_rq = DeviceSlice::<f32>::zeroed(&ctx, conv_c).unwrap();
        assert!(matches!(
            kern.gdn_splitk_conv_silu_batch(
                &stream,
                &d_z,
                &mut d_h,
                &d_w,
                &mut d_o,
                &mut d_hs,
                &mut d_rq,
                conv_c,
                1,
                GdnRecMode::Normal,
                0
            ),
            Err(Refusal::Shape { .. })
        ));
        assert!(matches!(
            kern.gdn_splitk_conv_silu_batch(
                &stream,
                &d_z,
                &mut d_h,
                &d_w,
                &mut d_o,
                &mut d_hs,
                &mut d_rq,
                conv_c,
                1,
                GdnRecMode::Normal,
                2
            ),
            Err(Refusal::Shape { .. })
        ));
    }

    #[test]
    #[ignore = "requires a CUDA GPU (a few MiB; runs beside a loaded model)"]
    fn cuda_v38a_splitk_q_kv_and_pingpong_match_bit_for_bit() {
        use crate::ffi::cuda::Cuda;

        let cuda = Cuda::load().unwrap();
        let dev = cuda.device(0).unwrap();
        let ctx = dev.context().unwrap();
        let stream = ctx.stream().unwrap();
        let kern = BonsaiAttnCudaKernels::load(&ctx).unwrap();

        let mut seed = 0x38a1_7743_u32;
        let mut rng = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / 8_388_608.0 - 1.0
        };
        let same_bits = |a: &[f32], b: &[f32]| -> bool {
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
        };

        // 1. splitk_q_split_norm_rope bit-exact vs host sum + q_split_norm_rope
        let n_heads = 24_usize;
        let n_kv = 4_usize;
        let hd = 256_usize;
        let rope_dim = 64_usize;
        let eps = 1e-6_f32;
        let qn_h: Vec<f32> = (0..hd).map(|_| 0.5 + 0.5 * rng()).collect();
        let kn_h: Vec<f32> = (0..hd).map(|_| 0.5 + 0.5 * rng()).collect();
        let inv_f64_bytes: Vec<u8> = (0..rope_dim / 2)
            .flat_map(|i| {
                let f = 10_000_000.0_f64.powf(-2.0 * (i as f64) / (rope_dim as f64));
                f.to_le_bytes()
            })
            .collect();
        let d_qn = DeviceSlice::upload(&ctx, &qn_h).unwrap();
        let d_kn = DeviceSlice::upload(&ctx, &kn_h).unwrap();
        let d_inv = DeviceSlice::upload(&ctx, &inv_f64_bytes).unwrap();
        let d_pos = DeviceSlice::upload(&ctx, &[17_u32]).unwrap();

        for &(batch, sk) in &[(1_usize, 2_usize), (8, 2), (16, 4), (64, 2)] {
            let n_full = batch * n_heads * 2 * hd;
            let n_out = batch * n_heads * hd;
            let qpart_h: Vec<f32> = (0..sk * n_full).map(|_| 0.4 * rng()).collect();
            let mut qred_h = vec![0.0_f32; n_full];
            for s in 0..sk {
                for i in 0..n_full {
                    qred_h[i] += qpart_h[s * n_full + i];
                }
            }
            let d_qpart = DeviceSlice::upload(&ctx, &qpart_h).unwrap();
            let d_qred = DeviceSlice::upload(&ctx, &qred_h).unwrap();
            let mut d_q_ref = DeviceSlice::<f32>::zeroed(&ctx, n_out).unwrap();
            let mut d_g_ref = DeviceSlice::<f32>::zeroed(&ctx, n_out).unwrap();
            let mut d_q_got = DeviceSlice::<f32>::zeroed(&ctx, n_out).unwrap();
            let mut d_g_got = DeviceSlice::<f32>::zeroed(&ctx, n_out).unwrap();

            kern.q_split_norm_rope(
                &stream,
                &d_qred,
                &d_qn,
                &d_inv,
                &mut d_q_ref,
                &mut d_g_ref,
                n_heads,
                hd,
                rope_dim,
                &d_pos,
                eps,
                batch,
            )
            .unwrap();
            kern.splitk_q_split_norm_rope(
                &stream,
                &d_qpart,
                &d_qn,
                &d_inv,
                &mut d_q_got,
                &mut d_g_got,
                n_heads,
                hd,
                rope_dim,
                &d_pos,
                eps,
                batch,
                sk,
            )
            .unwrap();
            assert!(
                same_bits(
                    &d_q_got.read_on(&stream).unwrap(),
                    &d_q_ref.read_on(&stream).unwrap()
                ),
                "splitk_q q_out mismatch batch={batch} sk={sk}"
            );
            assert!(
                same_bits(
                    &d_g_got.read_on(&stream).unwrap(),
                    &d_g_ref.read_on(&stream).unwrap()
                ),
                "splitk_q gate_out mismatch batch={batch} sk={sk}"
            );
        }

        // 2. splitk_kv_norm_rope_q4_write bit-exact vs host sum + kv_norm_rope_q4_write
        let max_seq = 288_usize;
        let cache_bytes = n_kv * max_seq * BONSAI_KV_Q4_ROW_BYTES;
        for &(batch, sk) in &[(1_usize, 8_usize), (8, 8), (128, 8), (256, 4)] {
            let n_kv_el = batch * n_kv * hd;
            let kpart_h: Vec<f32> = (0..sk * n_kv_el).map(|_| 0.4 * rng()).collect();
            let vpart_h: Vec<f32> = (0..sk * n_kv_el).map(|_| 0.4 * rng()).collect();
            let mut kred_h = vec![0.0_f32; n_kv_el];
            let mut vred_h = vec![0.0_f32; n_kv_el];
            for s in 0..sk {
                for i in 0..n_kv_el {
                    kred_h[i] += kpart_h[s * n_kv_el + i];
                    vred_h[i] += vpart_h[s * n_kv_el + i];
                }
            }
            let d_kp = DeviceSlice::upload(&ctx, &kpart_h).unwrap();
            let d_vp = DeviceSlice::upload(&ctx, &vpart_h).unwrap();
            let d_kr = DeviceSlice::upload(&ctx, &kred_h).unwrap();
            let d_vr = DeviceSlice::upload(&ctx, &vred_h).unwrap();
            let mut d_kc_ref = DeviceSlice::<u8>::zeroed(&ctx, cache_bytes).unwrap();
            let mut d_vc_ref = DeviceSlice::<u8>::zeroed(&ctx, cache_bytes).unwrap();
            let mut d_kc_got = DeviceSlice::<u8>::zeroed(&ctx, cache_bytes).unwrap();
            let mut d_vc_got = DeviceSlice::<u8>::zeroed(&ctx, cache_bytes).unwrap();

            kern.kv_norm_rope_q4_write(
                &stream,
                &d_kr,
                &d_vr,
                &d_kn,
                &d_inv,
                &mut d_kc_ref,
                &mut d_vc_ref,
                n_kv,
                hd,
                rope_dim,
                &d_pos,
                max_seq,
                eps,
                batch,
            )
            .unwrap();
            kern.splitk_kv_norm_rope_q4_write(
                &stream,
                &d_kp,
                &d_vp,
                &d_kn,
                &d_inv,
                &mut d_kc_got,
                &mut d_vc_got,
                n_kv,
                hd,
                rope_dim,
                &d_pos,
                max_seq,
                eps,
                batch,
                sk,
            )
            .unwrap();
            assert_eq!(
                d_kc_got.read_on(&stream).unwrap(),
                d_kc_ref.read_on(&stream).unwrap(),
                "splitk_kv k_cache mismatch batch={batch} sk={sk}"
            );
            assert_eq!(
                d_vc_got.read_on(&stream).unwrap(),
                d_vc_ref.read_on(&stream).unwrap(),
                "splitk_kv v_cache mismatch batch={batch} sk={sk}"
            );
        }

        // 3. Ping-Pong full speculative verify + rollback replay (n_accept = 0, 1, 4, 7)
        //    proves bank 0 is NEVER modified and replayed bank 1 matches direct Normal run bit-for-bit.
        let (nk, nv, gdn_hd) = (2_usize, 6_usize, 128_usize);
        let qk_len = nk * gdn_hd;
        let conv_c = 2 * qk_len + nv * gdn_hd;
        let slen = nv * gdn_hd * gdn_hd;
        let verify_b = 8_usize;
        let sk = 4_usize;
        let q_scale = 1.0_f32 / (128.0_f32).sqrt();

        let hist0: Vec<f32> = (0..3 * conv_c).map(|_| 0.3 * rng()).collect();
        let ssm0: Vec<f32> = (0..slen).map(|_| 0.1 * rng()).collect();
        let cw_h: Vec<f32> = (0..4 * conv_c).map(|_| 0.4 * rng()).collect();
        let part_h: Vec<f32> = (0..sk * verify_b * conv_c).map(|_| 0.25 * rng()).collect();
        let mut qkv_h = vec![0.0_f32; verify_b * conv_c];
        for s in 0..sk {
            for i in 0..verify_b * conv_c {
                qkv_h[i] += part_h[s * verify_b * conv_c + i];
            }
        }
        let dec_h: Vec<f32> = (0..verify_b * nv)
            .map(|_| 0.5 + 0.4 * rng().abs())
            .collect();
        let bet_h: Vec<f32> = (0..verify_b * nv)
            .map(|_| 0.1 + 0.3 * rng().abs())
            .collect();

        let d_cw = DeviceSlice::upload(&ctx, &cw_h).unwrap();
        let d_part = DeviceSlice::upload(&ctx, &part_h).unwrap();
        let d_qkv = DeviceSlice::upload(&ctx, &qkv_h).unwrap();
        let d_dec = DeviceSlice::upload(&ctx, &dec_h).unwrap();
        let d_bet = DeviceSlice::upload(&ctx, &bet_h).unwrap();

        let mut d_h0 = DeviceSlice::upload(&ctx, &hist0).unwrap();
        let mut d_h1 = DeviceSlice::<f32>::zeroed(&ctx, 3 * conv_c).unwrap();
        let mut d_s0 = DeviceSlice::upload(&ctx, &ssm0).unwrap();
        let mut d_s1 = DeviceSlice::<f32>::zeroed(&ctx, slen).unwrap();
        let mut d_rqkv = DeviceSlice::<f32>::zeroed(&ctx, verify_b * conv_c).unwrap();
        let mut d_conv = DeviceSlice::<f32>::zeroed(&ctx, verify_b * conv_c).unwrap();
        let mut d_qn = DeviceSlice::<f32>::zeroed(&ctx, verify_b * qk_len).unwrap();
        let mut d_kn = DeviceSlice::<f32>::zeroed(&ctx, verify_b * qk_len).unwrap();
        let mut d_y = DeviceSlice::<f32>::zeroed(&ctx, verify_b * nv * gdn_hd).unwrap();
        let mut d_dummy = DeviceSlice::<f32>::zeroed(&ctx, verify_b * conv_c).unwrap();

        // Ping-Pong verify: read bank 0 (d_h0, d_s0), write bank 1 (d_h1, d_s1), record ALL 8 slots
        kern.gdn_splitk_conv_silu_batch(
            &stream,
            &d_part,
            &mut d_h1,
            &d_cw,
            &mut d_conv,
            &mut d_h0,
            &mut d_rqkv,
            conv_c,
            verify_b,
            GdnRecMode::PingPong,
            sk,
        )
        .unwrap();
        kern.gdn_qk_l2norm_batch(
            &stream, &d_conv, &mut d_qn, &mut d_kn, conv_c, nk, gdn_hd, eps, q_scale, verify_b,
        )
        .unwrap();
        kern.gdn_step_tiled_batch(
            &stream,
            &mut d_s1,
            &mut d_s0,
            &d_qn,
            &d_kn,
            &d_conv,
            &d_dec,
            &d_bet,
            &mut d_y,
            conv_c,
            nk,
            nv,
            gdn_hd,
            verify_b,
            GdnRecMode::PingPong,
        )
        .unwrap();

        // Bank 0 MUST be 100% untouched.
        assert!(same_bits(&d_h0.read_on(&stream).unwrap(), &hist0));
        assert!(same_bits(&d_s0.read_on(&stream).unwrap(), &ssm0));
        assert!(same_bits(&d_rqkv.read_on(&stream).unwrap(), &qkv_h));

        // Also exercise non-splitk gdn_conv_silu_batch in PingPong mode (must match bit-for-bit
        // and leave bank 0 conv_hist completely untouched!)
        let mut d_h1_ns = DeviceSlice::<f32>::zeroed(&ctx, 3 * conv_c).unwrap();
        let mut d_conv_ns = DeviceSlice::<f32>::zeroed(&ctx, verify_b * conv_c).unwrap();
        let mut d_rqkv_ns = DeviceSlice::<f32>::zeroed(&ctx, verify_b * conv_c).unwrap();
        kern.gdn_conv_silu_batch(
            &stream,
            &d_qkv,
            &mut d_h1_ns,
            &d_cw,
            &mut d_conv_ns,
            &mut d_h0,
            &mut d_rqkv_ns,
            conv_c,
            verify_b,
            GdnRecMode::PingPong,
        )
        .unwrap();
        assert!(same_bits(&d_h0.read_on(&stream).unwrap(), &hist0));
        assert!(same_bits(
            &d_h1_ns.read_on(&stream).unwrap(),
            &d_h1.read_on(&stream).unwrap()
        ));
        assert!(same_bits(
            &d_conv_ns.read_on(&stream).unwrap(),
            &d_conv.read_on(&stream).unwrap()
        ));
        assert!(same_bits(&d_rqkv_ns.read_on(&stream).unwrap(), &qkv_h));

        // Now test rollback replay for n_accept in [0, 1, 4, 7] (replays 1 + n_accept tokens)
        for n_accept in [0_usize, 1, 4, 7] {
            let replay_len = 1 + n_accept;
            kern.gdn_conv_silu_batch(
                &stream,
                &d_rqkv,
                &mut d_h1,
                &d_cw,
                &mut d_conv,
                &mut d_h0,
                &mut d_dummy,
                conv_c,
                replay_len,
                GdnRecMode::ReplayFromSnap,
            )
            .unwrap();
            kern.gdn_qk_l2norm_batch(
                &stream, &d_conv, &mut d_qn, &mut d_kn, conv_c, nk, gdn_hd, eps, q_scale,
                replay_len,
            )
            .unwrap();
            kern.gdn_step_tiled_batch(
                &stream,
                &mut d_s1,
                &mut d_s0,
                &d_qn,
                &d_kn,
                &d_conv,
                &d_dec,
                &d_bet,
                &mut d_y,
                conv_c,
                nk,
                nv,
                gdn_hd,
                replay_len,
                GdnRecMode::PingPong,
            )
            .unwrap();

            // Compare bit-for-bit against direct Normal run of `replay_len` tokens from (hist0, ssm0).
            let mut d_ref_h = DeviceSlice::upload(&ctx, &hist0).unwrap();
            let mut d_ref_s = DeviceSlice::upload(&ctx, &ssm0).unwrap();
            let mut d_ref_hs = DeviceSlice::<f32>::zeroed(&ctx, 3 * conv_c).unwrap();
            let mut d_ref_ss = DeviceSlice::<f32>::zeroed(&ctx, slen).unwrap();
            let mut d_ref_c = DeviceSlice::<f32>::zeroed(&ctx, replay_len * conv_c).unwrap();
            let mut d_ref_q = DeviceSlice::<f32>::zeroed(&ctx, replay_len * qk_len).unwrap();
            let mut d_ref_k = DeviceSlice::<f32>::zeroed(&ctx, replay_len * qk_len).unwrap();
            let mut d_ref_y = DeviceSlice::<f32>::zeroed(&ctx, replay_len * nv * gdn_hd).unwrap();
            kern.gdn_conv_silu_batch(
                &stream,
                &d_qkv,
                &mut d_ref_h,
                &d_cw,
                &mut d_ref_c,
                &mut d_ref_hs,
                &mut d_dummy,
                conv_c,
                replay_len,
                GdnRecMode::Normal,
            )
            .unwrap();
            kern.gdn_qk_l2norm_batch(
                &stream,
                &d_ref_c,
                &mut d_ref_q,
                &mut d_ref_k,
                conv_c,
                nk,
                gdn_hd,
                eps,
                q_scale,
                replay_len,
            )
            .unwrap();
            kern.gdn_step_tiled_batch(
                &stream,
                &mut d_ref_s,
                &mut d_ref_ss,
                &d_ref_q,
                &d_ref_k,
                &d_ref_c,
                &d_dec,
                &d_bet,
                &mut d_ref_y,
                conv_c,
                nk,
                nv,
                gdn_hd,
                replay_len,
                GdnRecMode::Normal,
            )
            .unwrap();

            assert!(
                same_bits(&d_h0.read_on(&stream).unwrap(), &hist0),
                "pingpong replay n_accept={n_accept} clobbered bank 0 conv_hist"
            );
            assert!(
                same_bits(&d_s0.read_on(&stream).unwrap(), &ssm0),
                "pingpong replay n_accept={n_accept} clobbered bank 0 ssm_state"
            );
            assert!(
                same_bits(
                    &d_h1.read_on(&stream).unwrap(),
                    &d_ref_h.read_on(&stream).unwrap()
                ),
                "pingpong replay n_accept={n_accept} conv_hist mismatch"
            );
            assert!(
                same_bits(
                    &d_s1.read_on(&stream).unwrap(),
                    &d_ref_s.read_on(&stream).unwrap()
                ),
                "pingpong replay n_accept={n_accept} ssm_state mismatch"
            );
            assert!(
                same_bits(
                    &d_y.read_on(&stream).unwrap()[..replay_len * nv * gdn_hd],
                    &d_ref_y.read_on(&stream).unwrap()
                ),
                "pingpong replay n_accept={n_accept} y mismatch"
            );
        }
    }

    #[test]
    #[ignore = "requires a CUDA GPU (a few MiB; runs beside a loaded model)"]
    fn cuda_v39a_mtp_and_gdn_v5_match_references() {
        use super::super::cuda_ptq1::{HadamardMode, Ptq1CudaKernels};
        use crate::ffi::cuda::Cuda;

        let cuda = Cuda::load().unwrap();
        let dev = cuda.device(0).unwrap();
        let ctx = dev.context().unwrap();
        let stream = ctx.stream().unwrap();
        let kern = BonsaiAttnCudaKernels::load(&ctx).unwrap();
        let ptq = Ptq1CudaKernels::load(&ctx).unwrap();

        let mut rng = 0xCAFE_BABE_1234_5678_u64;

        // 1. embed_ptq1_fwht_inv == embed_ptq1 + fwht_1024(Inverse) bit-for-bit.
        let vocab = 32_usize;
        let hid = 5_120_usize;
        let bpr = hid / QK_PTQ1_0;
        let mut w_emb = vec![0_u8; vocab * bpr * PTQ1_0_BLOCK_BYTES];
        for blk in 0..(vocab * bpr) {
            let off = blk * PTQ1_0_BLOCK_BYTES;
            for j in 0..26 {
                w_emb[off + j] = (xorshift(&mut rng) & 0xFF) as u8;
            }
            let sc_f16 = 0x2C00_u16 | ((xorshift(&mut rng) as u16) & 0x03FF);
            w_emb[off + 26..off + 28].copy_from_slice(&sc_f16.to_le_bytes());
        }
        let signs: Vec<f32> = (0..hid)
            .map(|_| {
                if xorshift(&mut rng) & 1 == 0 {
                    1.0
                } else {
                    -1.0
                }
            })
            .collect();
        let d_wemb = DeviceSlice::upload(&ctx, &w_emb).unwrap();
        let d_signs = DeviceSlice::upload(&ctx, &signs).unwrap();
        for batch in [1_usize, 8] {
            let toks: Vec<u32> = (0..batch).map(|i| ((i * 7 + 3) % vocab) as u32).collect();
            let d_toks = DeviceSlice::upload(&ctx, &toks).unwrap();
            let mut d_rot = DeviceSlice::<f32>::zeroed(&ctx, batch * hid).unwrap();
            let mut d_ref = DeviceSlice::<f32>::zeroed(&ctx, batch * hid).unwrap();
            let mut d_got = DeviceSlice::<f32>::zeroed(&ctx, batch * hid).unwrap();
            kern.embed_ptq1(&stream, &d_wemb, &d_toks, &mut d_rot, vocab, hid, batch)
                .unwrap();
            ptq.fwht_1024(
                &stream,
                &d_rot,
                &d_signs,
                &mut d_ref,
                hid,
                batch,
                HadamardMode::Inverse,
            )
            .unwrap();
            kern.embed_ptq1_fwht_inv(
                &stream, &d_wemb, &d_toks, &d_signs, &mut d_got, vocab, hid, batch,
            )
            .unwrap();
            assert!(
                same_bits(
                    &d_got.read_on(&stream).unwrap(),
                    &d_ref.read_on(&stream).unwrap()
                ),
                "embed_ptq1_fwht_inv mismatch at batch={batch}"
            );
        }

        // 2. mtp_concat_norm_quant_q4 == mtp_concat_norm + quantize_x_q4
        let eps = 1e-6_f32;
        let enorm: Vec<f32> = (0..hid)
            .map(|i| 0.7 + 0.4 * ((i as f32 * 0.13).sin()))
            .collect();
        let hnorm: Vec<f32> = (0..hid)
            .map(|i| 0.8 + 0.3 * ((i as f32 * 0.21).cos()))
            .collect();
        let d_enorm = DeviceSlice::upload(&ctx, &enorm).unwrap();
        let d_hnorm = DeviceSlice::upload(&ctx, &hnorm).unwrap();
        for batch in [1_usize, 7] {
            let emb: Vec<f32> = (0..batch * hid)
                .map(|i| ((i.wrapping_mul(17) % 89) as f32 - 44.0) * 0.03)
                .collect();
            let hp: Vec<f32> = (0..batch * hid)
                .map(|i| ((i.wrapping_mul(31) % 97) as f32 - 48.0) * 0.025)
                .collect();
            let d_emb = DeviceSlice::upload(&ctx, &emb).unwrap();
            let d_hp = DeviceSlice::upload(&ctx, &hp).unwrap();
            let mut d_cat = DeviceSlice::<f32>::zeroed(&ctx, batch * 2 * hid).unwrap();
            let q4_bytes = ((2 * hid) / QK4_0) * batch * Q8_Q4_SLOT_BYTES;
            let mut d_q4_ref = DeviceSlice::<u8>::zeroed(&ctx, q4_bytes).unwrap();
            let mut d_q4_got = DeviceSlice::<u8>::zeroed(&ctx, q4_bytes).unwrap();
            kern.mtp_concat_norm(
                &stream, &d_emb, &d_hp, &d_enorm, &d_hnorm, &mut d_cat, hid, eps, batch,
            )
            .unwrap();
            ptq.quantize_x_q4(&stream, &d_cat, &mut d_q4_ref, 2 * hid, batch)
                .unwrap();
            kern.mtp_concat_norm_quant_q4(
                &stream,
                &d_emb,
                &d_hp,
                &d_enorm,
                &d_hnorm,
                &mut d_q4_got,
                hid,
                eps,
                batch,
            )
            .unwrap();
            let qr = d_q4_ref.read_on(&stream).unwrap();
            let qg = d_q4_got.read_on(&stream).unwrap();
            for slot in 0..(((2 * hid) / QK4_0) * batch) {
                let off = slot * Q8_Q4_SLOT_BYTES;
                assert_eq!(
                    &qg[off..off + 32],
                    &qr[off..off + 32],
                    "mtp_concat_norm_quant_q4 s8 mismatch slot={slot} batch={batch}"
                );
                let dg = f32::from_le_bytes(qg[off + 32..off + 36].try_into().unwrap());
                let dr = f32::from_le_bytes(qr[off + 32..off + 36].try_into().unwrap());
                assert!((dg - dr).abs() <= 1e-6);
            }
        }

        // 3. gqa_q4_gated_quant_q4 == gqa_q4_gated + quantize_x_q4
        let n_heads = 24_usize;
        let n_kv = 4_usize;
        let hd = 256_usize;
        let max_seq = 64_usize;
        let n_splits = 8_usize;
        let pos = 37_u32;
        let d_pos = DeviceSlice::upload(&ctx, &[pos]).unwrap();
        let q: Vec<f32> = (0..n_heads * hd)
            .map(|i| ((i.wrapping_mul(23) % 79) as f32 - 39.0) * 0.03)
            .collect();
        let gate: Vec<f32> = (0..n_heads * hd)
            .map(|i| ((i.wrapping_mul(41) % 73) as f32 - 36.0) * 0.04)
            .collect();
        let kc = random_q4_cache(&mut rng, n_kv, max_seq);
        let vc = random_q4_cache(&mut rng, n_kv, max_seq);
        let d_q = DeviceSlice::upload(&ctx, &q).unwrap();
        let d_gate = DeviceSlice::upload(&ctx, &gate).unwrap();
        let d_kc = DeviceSlice::upload(&ctx, &kc).unwrap();
        let d_vc = DeviceSlice::upload(&ctx, &vc).unwrap();
        let mut d_pm = DeviceSlice::<f32>::zeroed(&ctx, n_heads * n_splits).unwrap();
        let mut d_pl = DeviceSlice::<f32>::zeroed(&ctx, n_heads * n_splits).unwrap();
        let mut d_po = DeviceSlice::<f32>::zeroed(&ctx, n_heads * n_splits * hd).unwrap();
        let mut d_ao = DeviceSlice::<f32>::zeroed(&ctx, n_heads * hd).unwrap();
        let gqa_q4_bytes = ((n_heads * hd) / QK4_0) * Q8_Q4_SLOT_BYTES;
        let mut d_gqa_ref = DeviceSlice::<u8>::zeroed(&ctx, gqa_q4_bytes).unwrap();
        let mut d_gqa_got = DeviceSlice::<u8>::zeroed(&ctx, gqa_q4_bytes).unwrap();
        kern.gqa_q4_gated(
            &stream, &d_q, &d_kc, &d_vc, &d_gate, &mut d_pm, &mut d_pl, &mut d_po, &mut d_ao,
            n_heads, n_kv, hd, &d_pos, max_seq, n_splits, 1,
        )
        .unwrap();
        ptq.quantize_x_q4(&stream, &d_ao, &mut d_gqa_ref, n_heads * hd, 1)
            .unwrap();
        kern.gqa_q4_gated_quant_q4(
            &stream,
            &d_q,
            &d_kc,
            &d_vc,
            &d_gate,
            &mut d_pm,
            &mut d_pl,
            &mut d_po,
            &mut d_gqa_got,
            n_heads,
            n_kv,
            hd,
            &d_pos,
            max_seq,
            n_splits,
            1,
        )
        .unwrap();
        let gr = d_gqa_ref.read_on(&stream).unwrap();
        let gg = d_gqa_got.read_on(&stream).unwrap();
        for slot in 0..((n_heads * hd) / QK4_0) {
            let off = slot * Q8_Q4_SLOT_BYTES;
            assert_eq!(
                &gg[off..off + 32],
                &gr[off..off + 32],
                "gqa_q4_gated_quant_q4 s8 mismatch slot={slot}"
            );
            let dg = f32::from_le_bytes(gg[off + 32..off + 36].try_into().unwrap());
            let dr = f32::from_le_bytes(gr[off + 32..off + 36].try_into().unwrap());
            assert!((dg - dr).abs() <= 1e-6);
        }

        // 4. argmax_map_chain == argmax + map_tok + mtp_chain_tok (including tie-break)
        let dv = 4_096_usize;
        let mut logits: Vec<f32> = (0..dv)
            .map(|i| -5.0 + ((i.wrapping_mul(31) % 997) as f32) * 0.01)
            .collect();
        logits[1_337] = 42.5;
        logits[2_500] = 42.5; // tie -> lower index 1337 must win!
        let ids: Vec<u32> = (0..dv).map(|i| 100_000 + (i as u32) * 3).collect();
        let d_logits = DeviceSlice::upload(&ctx, &logits).unwrap();
        let d_ids = DeviceSlice::upload(&ctx, &ids).unwrap();
        let mut d_bv = DeviceSlice::<f32>::zeroed(&ctx, ARGMAX_STAGE1_BLOCKS).unwrap();
        let mut d_bi = DeviceSlice::<u32>::zeroed(&ctx, ARGMAX_STAGE1_BLOCKS).unwrap();
        let mut d_tok_ids = DeviceSlice::<u32>::zeroed(&ctx, 8).unwrap();
        let mut d_mtp_tok = DeviceSlice::<u32>::zeroed(&ctx, 1).unwrap();
        let mut d_mtp_pos = DeviceSlice::<u32>::zeroed(&ctx, 1).unwrap();
        let d_pos0 = DeviceSlice::upload(&ctx, &[500_u32]).unwrap();
        kern.argmax_map_chain(
            &stream,
            &d_logits,
            &mut d_bv,
            &mut d_bi,
            &d_ids,
            &mut d_tok_ids,
            3,
            &mut d_mtp_tok,
            &mut d_mtp_pos,
            &d_pos0,
            3,
            dv,
        )
        .unwrap();
        let expect_tok = ids[1_337];
        assert_eq!(d_tok_ids.read_on(&stream).unwrap()[3], expect_tok);
        assert_eq!(d_mtp_tok.read_on(&stream).unwrap()[0], expect_tok);
        assert_eq!(d_mtp_pos.read_on(&stream).unwrap()[0], 503);

        // 5. gdn_step_tiled_batch_v5 == gdn_qk_l2norm_batch + gdn_step_tiled_batch (v4)
        //    bit-for-bit across Normal, PingPong, and PingPongNoY (rollback skips y_b writes!).
        let nk = 16_usize;
        let nv = 48_usize;
        let gdn_hd = 128_usize;
        let qk_len = nk * gdn_hd;
        let conv_c = 2 * qk_len + nv * gdn_hd;
        let slen = nv * gdn_hd * gdn_hd;
        let q_scale = 1.0_f32 / (128.0_f32).sqrt();
        let ssm0: Vec<f32> = (0..slen)
            .map(|i| ((i.wrapping_mul(19) % 71) as f32 - 35.0) * 0.004)
            .collect();
        for (batch, mode) in [
            (1_usize, GdnRecMode::Normal),
            (8, GdnRecMode::PingPong),
            (4, GdnRecMode::PingPongNoY),
        ] {
            let conv: Vec<f32> = (0..batch * conv_c)
                .map(|i| ((i.wrapping_mul(37) % 83) as f32 - 41.0) * 0.03)
                .collect();
            let dec: Vec<f32> = (0..batch * nv)
                .map(|i| 0.70 + 0.25 * ((i % 13) as f32 / 13.0))
                .collect();
            let bet: Vec<f32> = (0..batch * nv)
                .map(|i| 0.08 + 0.30 * ((i % 11) as f32 / 11.0))
                .collect();
            let d_conv = DeviceSlice::upload(&ctx, &conv).unwrap();
            let d_dec = DeviceSlice::upload(&ctx, &dec).unwrap();
            let d_bet = DeviceSlice::upload(&ctx, &bet).unwrap();

            // Reference: qk_l2norm + v4
            let mut d_q = DeviceSlice::<f32>::zeroed(&ctx, batch * qk_len).unwrap();
            let mut d_k = DeviceSlice::<f32>::zeroed(&ctx, batch * qk_len).unwrap();
            kern.gdn_qk_l2norm_batch(
                &stream, &d_conv, &mut d_q, &mut d_k, conv_c, nk, gdn_hd, eps, q_scale, batch,
            )
            .unwrap();
            let mut d_s_ref = DeviceSlice::upload(&ctx, &ssm0).unwrap();
            let mut d_snap_ref = DeviceSlice::upload(&ctx, &ssm0).unwrap();
            let mut d_y_ref = DeviceSlice::<f32>::zeroed(&ctx, batch * nv * gdn_hd).unwrap();
            let ref_mode = if mode == GdnRecMode::PingPongNoY {
                GdnRecMode::PingPong
            } else {
                mode
            };
            kern.gdn_step_tiled_batch(
                &stream,
                &mut d_s_ref,
                &mut d_snap_ref,
                &d_q,
                &d_k,
                &d_conv,
                &d_dec,
                &d_bet,
                &mut d_y_ref,
                conv_c,
                nk,
                nv,
                gdn_hd,
                batch,
                ref_mode,
            )
            .unwrap();

            // Candidate: v5 (sentinel in d_y_got proves PingPongNoY never writes y_b)
            let mut d_s_got = DeviceSlice::upload(&ctx, &ssm0).unwrap();
            let mut d_snap_got = DeviceSlice::upload(&ctx, &ssm0).unwrap();
            let y_sentinel = vec![-999.0_f32; batch * nv * gdn_hd];
            let mut d_y_got = DeviceSlice::upload(&ctx, &y_sentinel).unwrap();
            kern.gdn_step_tiled_batch_v5(
                &stream,
                &mut d_s_got,
                &mut d_snap_got,
                &d_conv,
                &d_dec,
                &d_bet,
                &mut d_y_got,
                conv_c,
                nk,
                nv,
                gdn_hd,
                eps,
                q_scale,
                batch,
                mode,
            )
            .unwrap();

            assert!(
                same_bits(
                    &d_s_got.read_on(&stream).unwrap(),
                    &d_s_ref.read_on(&stream).unwrap()
                ),
                "gdn_step_tiled_batch_v5 state mismatch (batch={batch}, mode={mode:?})"
            );
            if mode == GdnRecMode::PingPongNoY {
                assert!(
                    same_bits(&d_snap_got.read_on(&stream).unwrap(), &ssm0),
                    "PingPongNoY clobbered state_snap"
                );
                assert!(
                    same_bits(&d_y_got.read_on(&stream).unwrap(), &y_sentinel),
                    "PingPongNoY must not write y_b"
                );
            } else {
                assert!(
                    same_bits(
                        &d_y_got.read_on(&stream).unwrap(),
                        &d_y_ref.read_on(&stream).unwrap()
                    ),
                    "gdn_step_tiled_batch_v5 y mismatch (batch={batch}, mode={mode:?})"
                );
            }
        }

        // Shape guard: v4 rejects PingPongNoY
        let mut ds = DeviceSlice::upload(&ctx, &ssm0).unwrap();
        let mut dss = DeviceSlice::upload(&ctx, &ssm0).unwrap();
        let dc = DeviceSlice::<f32>::zeroed(&ctx, conv_c).unwrap();
        let dd = DeviceSlice::<f32>::zeroed(&ctx, nv).unwrap();
        let mut dy = DeviceSlice::<f32>::zeroed(&ctx, nv * gdn_hd).unwrap();
        assert!(matches!(
            kern.gdn_step_tiled_batch(
                &stream,
                &mut ds,
                &mut dss,
                &dc,
                &dc,
                &dc,
                &dd,
                &dd,
                &mut dy,
                conv_c,
                nk,
                nv,
                gdn_hd,
                1,
                GdnRecMode::PingPongNoY,
            ),
            Err(Refusal::Shape { .. })
        ));
    }

    #[test]
    #[ignore = "requires CUDA GPU"]
    fn cuda_v40a_gqa_b1_matches_f16pc_bit_for_bit() {
        use crate::ffi::cuda::Cuda;
        let cuda = Cuda::load().unwrap();
        let dev = cuda.device(0).unwrap();
        let ctx = dev.context().unwrap();
        let stream = ctx.stream().unwrap();
        let kern = BonsaiAttnCudaKernels::load(&ctx).unwrap();

        let (nh, nkv, hd) = (24_usize, 4_usize, 256_usize);
        let max_seq = 32_832_usize;
        let mut st = 0x517c_c1b7_2722_0a95_u64;
        let kc = random_q4_cache(&mut st, nkv, max_seq);
        let vc = random_q4_cache(&mut st, nkv, max_seq);
        let d_kc = DeviceSlice::upload(&ctx, &kc).unwrap();
        let d_vc = DeviceSlice::upload(&ctx, &vc).unwrap();
        let q: Vec<f32> = (0..nh * hd)
            .map(|_| 4.0 * ((xorshift(&mut st) >> 40) as f32 / (1_u64 << 24) as f32 - 0.5))
            .collect();
        let d_q = DeviceSlice::upload(&ctx, &q).unwrap();
        let cap = nh * 52;
        let d_pm_ref = DeviceSlice::<f32>::zeroed(&ctx, cap).unwrap();
        let d_pl_ref = DeviceSlice::<f32>::zeroed(&ctx, cap).unwrap();
        let d_po_ref = DeviceSlice::<f32>::zeroed(&ctx, cap * hd).unwrap();
        let mut d_pm_got = DeviceSlice::<f32>::zeroed(&ctx, cap).unwrap();
        let mut d_pl_got = DeviceSlice::<f32>::zeroed(&ctx, cap).unwrap();
        let mut d_po_got = DeviceSlice::<f32>::zeroed(&ctx, cap * hd).unwrap();
        let scale = 1.0_f32 / (256.0_f32).sqrt();

        for &(pos, n_splits) in &[
            (0_usize, 4_usize),
            (8, 4),
            (15, 4),
            (16, 4),
            (17, 4),
            (24, 4),
            (31, 16),
            (32, 16),
            (33, 16),
            (513, 16),
            (8_000, 52),
            (32_000, 52),
        ] {
            let d_pos = DeviceSlice::upload(&ctx, &[pos as u32]).unwrap();
            let dims = LaunchDims {
                grid: [nkv as u32, n_splits as u32, 1],
                block: [128, 1, 1],
                shared_mem_bytes: 0,
            };
            kern.go(
                GQA_Q4_TC_F16PC,
                &stream,
                dims,
                &[
                    d_q.arg(),
                    d_kc.arg(),
                    d_vc.arg(),
                    d_pm_ref.arg(),
                    d_pl_ref.arg(),
                    d_po_ref.arg(),
                    Arg::U32(nh as u32),
                    Arg::U32(nkv as u32),
                    Arg::U32(max_seq as u32),
                    d_pos.arg(),
                    Arg::F32(scale),
                    Arg::U32(n_splits as u32),
                    Arg::U32(1),
                ],
            )
            .unwrap();
            kern.go(
                GQA_Q4_TC_F16PC_B1,
                &stream,
                dims,
                &[
                    d_q.arg(),
                    d_kc.arg(),
                    d_vc.arg(),
                    d_pm_got.arg(),
                    d_pl_got.arg(),
                    d_po_got.arg(),
                    Arg::U32(nh as u32),
                    Arg::U32(nkv as u32),
                    Arg::U32(max_seq as u32),
                    d_pos.arg(),
                    Arg::F32(scale),
                    Arg::U32(n_splits as u32),
                    Arg::U32(1),
                ],
            )
            .unwrap();

            let n_p = nh * n_splits;
            assert!(
                same_bits(
                    &d_pm_got.read_on(&stream).unwrap()[..n_p],
                    &d_pm_ref.read_on(&stream).unwrap()[..n_p],
                ),
                "gqa_b1 part_m mismatch pos={pos} splits={n_splits}"
            );
            assert!(
                same_bits(
                    &d_pl_got.read_on(&stream).unwrap()[..n_p],
                    &d_pl_ref.read_on(&stream).unwrap()[..n_p],
                ),
                "gqa_b1 part_l mismatch pos={pos} splits={n_splits}"
            );
            assert!(
                same_bits(
                    &d_po_got.read_on(&stream).unwrap()[..n_p * hd],
                    &d_po_ref.read_on(&stream).unwrap()[..n_p * hd],
                ),
                "gqa_b1 part_o mismatch pos={pos} splits={n_splits}"
            );
        }

        // Uniform-attention FP16 overflow stress test for B == 1
        let q_zero = vec![0.0_f32; nh * hd];
        let g_zero = vec![0.0_f32; nh * hd];
        let mut vc_big = vec![0_u8; nkv * max_seq * BONSAI_KV_Q4_ROW_BYTES];
        let mut blk18 = [0xff_u8; 18];
        blk18[0] = 0x00;
        blk18[1] = 0x40; // f16 2.0
        for slot in vc_big.chunks_exact_mut(18) {
            slot.copy_from_slice(&blk18);
        }
        let d_qz = DeviceSlice::upload(&ctx, &q_zero).unwrap();
        let d_gz = DeviceSlice::upload(&ctx, &g_zero).unwrap();
        let d_vcb = DeviceSlice::upload(&ctx, &vc_big).unwrap();
        let d_pos_u = DeviceSlice::upload(&ctx, &[32_000_u32]).unwrap();
        let mut d_out_u = DeviceSlice::<f32>::zeroed(&ctx, nh * hd).unwrap();
        kern.gqa_q4_partials(
            &stream,
            &d_qz,
            &d_kc,
            &d_vcb,
            &mut d_pm_got,
            &mut d_pl_got,
            &mut d_po_got,
            nh,
            nkv,
            hd,
            &d_pos_u,
            max_seq,
            4,
            1,
        )
        .unwrap();
        kern.combine_v2(
            &stream,
            &d_pm_got,
            &d_pl_got,
            &d_po_got,
            &d_gz,
            &mut d_out_u,
            nh,
            hd,
            4,
            1,
        )
        .unwrap();
        for (i, &val) in d_out_u.read_on(&stream).unwrap().iter().enumerate() {
            assert!(
                val.is_finite() && (val - 7.0).abs() < 0.6,
                "gqa_b1 uniform overflow stress[{i}] = {val}"
            );
        }
    }

    #[test]
    #[ignore = "requires a CUDA GPU (a few MiB; runs beside a loaded model)"]
    fn cuda_v41a_top_k_fast_matches_reference() {
        use crate::ffi::cuda::Cuda;

        let cuda = Cuda::load().unwrap();
        let dev = cuda.device(0).unwrap();
        let ctx = dev.context().unwrap();
        let stream = ctx.stream().unwrap();
        let kern = BonsaiAttnCudaKernels::load(&ctx).unwrap();

        let mut st = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next_f32 = || -> f32 {
            st = st
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((st >> 40) as f32 / 16_777_216.0 - 0.5) * 30.0
        };

        for &(vocab, batch, k) in &[
            (248_320_usize, 8_usize, 20_usize),
            (248_327, 5, 33),
            (248_320, 1, 64),
            (2048, 2, 20),
            (2049, 2, 20),
            (17, 3, 17),
            (100, 2, 1),
        ] {
            let mut host: Vec<f32> = (0..batch * vocab).map(|_| next_f32()).collect();
            if vocab >= 100_000 && batch >= 2 {
                // Ties across different blocks + ties within the same thread's 8 elements
                host[vocab + 100] = 99.0;
                host[vocab + 100 + 256] = 99.0;
                host[vocab + 100 + 7 * 256] = 99.0;
                host[vocab + 90_000] = 99.0;
                host[vocab + 7] = 99.0;
                host[0] = 50.0;
                host[vocab - 1] = 51.0;
            }
            if vocab == 17 && batch == 3 {
                // All -inf row except one finite value + one tied -inf tie-break
                for v in &mut host[2 * vocab..3 * vocab] {
                    *v = f32::NEG_INFINITY;
                }
                host[2 * vocab + 5] = -1e30;
            }
            let d_logits = DeviceSlice::upload(&ctx, &host).unwrap();
            let n_blocks = vocab.div_ceil(TOPK_STAGE1_ELEMS);
            let mut d_cval = DeviceSlice::<f32>::scratch(&ctx, batch * n_blocks * k).unwrap();
            let mut d_cidx = DeviceSlice::<u32>::scratch(&ctx, batch * n_blocks * k).unwrap();
            let mut d_oval = DeviceSlice::upload(&ctx, &vec![-7.0_f32; batch * k + 3]).unwrap();
            let mut d_oidx = DeviceSlice::upload(&ctx, &vec![77_u32; batch * k + 3]).unwrap();
            let mut d_am = DeviceSlice::upload(&ctx, &vec![99_u32; batch + 2]).unwrap();

            kern.top_k_fast(
                &stream,
                &d_logits,
                &mut d_cval,
                &mut d_cidx,
                &mut d_oval,
                &mut d_oidx,
                &mut d_am,
                vocab,
                batch,
                k,
            )
            .unwrap();
            let got_v = d_oval.read_on(&stream).unwrap();
            let got_i = d_oidx.read_on(&stream).unwrap();
            let got_am = d_am.read_on(&stream).unwrap();
            let got_log = d_logits.read_on(&stream).unwrap();
            assert!(
                got_log
                    .iter()
                    .zip(&host)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "top_k_fast must not mutate logits"
            );
            for r in 0..batch {
                let row = &host[r * vocab..(r + 1) * vocab];
                let mut order: Vec<usize> = (0..vocab).collect();
                order.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
                for (j, &id) in order.iter().take(k).enumerate() {
                    assert_eq!(
                        got_i[r * k + j] as usize,
                        id,
                        "top_k_fast idx mismatch v={vocab} b={batch} k={k} r={r} j={j}"
                    );
                    assert_eq!(
                        got_v[r * k + j].to_bits(),
                        row[id].to_bits(),
                        "top_k_fast val mismatch v={vocab} b={batch} k={k} r={r} j={j}"
                    );
                }
                assert_eq!(
                    got_am[r] as usize, order[0],
                    "top_k_fast am_out mismatch v={vocab} b={batch} k={k} r={r}"
                );
            }
            assert_eq!(&got_v[batch * k..], &[-7.0; 3]);
            assert_eq!(&got_i[batch * k..], &[77; 3]);
            assert_eq!(&got_am[batch..], &[99; 2]);
        }

        // Shape guards
        let d_log = DeviceSlice::<f32>::zeroed(&ctx, 64).unwrap();
        let mut d_cv = DeviceSlice::<f32>::zeroed(&ctx, 8).unwrap();
        let mut d_ci = DeviceSlice::<u32>::zeroed(&ctx, 8).unwrap();
        let mut d_ov = DeviceSlice::<f32>::zeroed(&ctx, 8).unwrap();
        let mut d_oi = DeviceSlice::<u32>::zeroed(&ctx, 8).unwrap();
        let mut d_am = DeviceSlice::<u32>::zeroed(&ctx, 2).unwrap();
        assert!(matches!(
            kern.top_k_fast(
                &stream, &d_log, &mut d_cv, &mut d_ci, &mut d_ov, &mut d_oi, &mut d_am, 64, 1, 9
            ),
            Err(Refusal::Shape { .. })
        ));
        assert!(matches!(
            kern.top_k_fast(
                &stream, &d_log, &mut d_cv, &mut d_ci, &mut d_ov, &mut d_oi, &mut d_am, 64, 1, 0
            ),
            Err(Refusal::Shape { .. })
        ));
    }

    #[test]
    fn cuda_draft_topk_sample_chain_matches_cpu_exact() {
        use super::super::bonsai_sample::{DRAFT_SEED_MASK, SampleParams, probs, uniform};
        use crate::ffi::cuda::Cuda;
        let Ok(cuda) = Cuda::load() else { return };
        let Ok(dev) = cuda.device(0) else { return };
        let Ok(ctx) = dev.context() else { return };
        let stream = ctx.stream().unwrap();
        let kern = BonsaiAttnCudaKernels::load(&ctx).unwrap();

        let vocab = 32_768_usize;
        let k = 20_usize;
        let n_slots = 4_usize;
        let params = SampleParams::MODEL;
        let seed = 2026_1202_u64;
        let base_pos = 1234_u32;

        // Deterministic shortlist mapping: row -> 100_000 + row * 3
        let shortlist: Vec<u32> = (0..vocab).map(|r| 100_000 + (r as u32) * 3).collect();
        let d_short = DeviceSlice::upload(&ctx, &shortlist).unwrap();
        let d_pos = DeviceSlice::upload(&ctx, &[base_pos]).unwrap();
        let d_seed = DeviceSlice::upload(&ctx, &[seed as u32, (seed >> 32) as u32]).unwrap();
        let d_params = DeviceSlice::upload(
            &ctx,
            &[params.temp, params.top_p, params.min_p.ln(), params.min_p],
        )
        .unwrap();

        let mut d_cv = DeviceSlice::<f32>::zeroed(&ctx, 16 * k).unwrap();
        let mut d_ci = DeviceSlice::<u32>::zeroed(&ctx, 16 * k).unwrap();
        let mut d_op = DeviceSlice::<f32>::zeroed(&ctx, n_slots * k).unwrap();
        let mut d_oi = DeviceSlice::<u32>::zeroed(&ctx, n_slots * k).unwrap();
        let mut d_tok_ids = DeviceSlice::<u32>::zeroed(&ctx, n_slots + 1).unwrap();
        let mut d_mtp_tok = DeviceSlice::<u32>::zeroed(&ctx, 1).unwrap();
        let mut d_mtp_pos = DeviceSlice::<u32>::zeroed(&ctx, 1).unwrap();

        for dst_slot in 1..=n_slots {
            let mut logits = vec![-12.0_f32; vocab];
            // Inject 25 non-trivial logits across different 2048-elem Stage-1 blocks
            let hot_rows: [usize; 8] = [
                17 + dst_slot,
                2050 + dst_slot,
                4099,
                8191,
                16384 + dst_slot,
                24576,
                30000 + dst_slot,
                32767,
            ];
            let hot_vals: [f32; 8] = [4.0, 3.6, 3.3, 2.5, 1.8, 0.5, -1.0, -4.0];
            for (&r, &v) in hot_rows.iter().zip(hot_vals.iter()) {
                logits[r] = v;
            }
            let d_log = DeviceSlice::upload(&ctx, &logits).unwrap();
            kern.draft_topk_sample_chain(
                &stream,
                &d_log,
                &mut d_cv,
                &mut d_ci,
                &d_short,
                &mut d_op,
                &mut d_oi,
                &mut d_tok_ids,
                dst_slot,
                &mut d_mtp_tok,
                &mut d_mtp_pos,
                &d_pos,
                &d_seed,
                &d_params,
                vocab,
                k,
            )
            .unwrap();

            let got_p = d_op.read_on(&stream).unwrap();
            let got_i = d_oi.read_on(&stream).unwrap();
            let got_toks = d_tok_ids.read_on(&stream).unwrap();
            let got_mtp_tok = d_mtp_tok.read_on(&stream).unwrap()[0];
            let got_mtp_pos = d_mtp_pos.read_on(&stream).unwrap()[0];

            let off = (dst_slot - 1) * k;
            let slice_p = &got_p[off..off + k];
            let slice_i = &got_i[off..off + k];

            // Verify mapped vocab IDs match exact descending hot_rows order
            for (j, &r) in hot_rows.iter().enumerate() {
                assert_eq!(slice_i[j], shortlist[r], "slot={dst_slot} j={j}");
            }
            // Verify probabilities sum to 1.0 and closely match exact CPU probs()
            let cpu_p = probs(&params, &hot_vals);
            let sum_p: f64 = slice_p.iter().map(|&x| f64::from(x)).sum();
            assert!((sum_p - 1.0).abs() < 1e-5, "sum_p={sum_p}");
            for (j, &cp) in cpu_p.iter().enumerate() {
                assert!(
                    (f64::from(slice_p[j]) - cp).abs() < 2e-4,
                    "prob mismatch slot={dst_slot} j={j}: gpu={} cpu={cp}",
                    slice_p[j]
                );
            }
            for &zp in &slice_p[cpu_p.len()..] {
                assert_eq!(zp, 0.0, "dropped entries must be exactly 0.0");
            }
            // Verify GPU draw matches exact SplitMix64 CPU draw from the EXACT stored slice_p.
            let u = uniform(
                seed ^ DRAFT_SEED_MASK,
                u64::from(base_pos) + dst_slot as u64,
            );
            let aim = u * sum_p;
            let mut run = 0.0_f64;
            let mut want_j = cpu_p.len() - 1;
            for (j, &gp) in slice_p.iter().take(cpu_p.len()).enumerate() {
                run += f64::from(gp);
                if aim < run {
                    want_j = j;
                    break;
                }
            }
            let want_tok = slice_i[want_j];
            assert_eq!(got_toks[dst_slot], want_tok, "tok_ids[{dst_slot}] mismatch");
            assert_eq!(got_mtp_tok, want_tok, "mtp_tok mismatch");
            assert_eq!(got_mtp_pos, base_pos + dst_slot as u32, "mtp_pos mismatch");
        }
    }
}
