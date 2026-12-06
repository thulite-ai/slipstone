//! BF16 and GGML `Q8_0` packing for dense projections.
//!
//! Router tensors, `RMSNorm` weights, decay scalars, and rotary frequencies
//! stay in `f32`. Dense projections (`c_q`, `c_k`, `c_v`, `c_proj`, the
//! squared-ReLU MLP, `G`, `U`, `C`, `adapter.B`, and the tied embedding)
//! are stored either as IEEE bfloat16 or as canonical 34-byte `Q8_0` blocks.
#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::integer_division,
    clippy::similar_names,
    clippy::too_many_lines,
    reason = "packing strides are checked, and the byte budget uses those same strides"
)]

use super::CachePolicy;
use super::config::{RecurloopConfig, RecurloopError, u64_len};
use super::reference::RecurloopReference;
use super::weights::{BlockW, HcW, ModelWeights};
use crate::gdn::ptq1::f32_to_f16;
use crate::inkling2::{bf16_to_f32, f16_to_f32, f32_to_bf16};
use crate::sha256::Sha256;

/// How a dense projection is stored on the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightPrecision {
    /// IEEE-754 bfloat16, round to nearest, ties to even.
    Bf16,
    /// GGML `Q8_0`: one little-endian `f16` scale and 32 signed `i8` values.
    Q8_0,
}

/// A dense matrix inside the packed byte blob.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatRef {
    /// Byte offset of row 0.
    pub off: u32,
    /// Output rows.
    pub rows: u32,
    /// Input columns. `Q8_0` requires a multiple of 32.
    pub cols: u32,
}

/// A span of the retained `f32` blob.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    /// Element offset.
    pub off: u32,
    /// Element count.
    pub len: u32,
}

/// One dynamic hyper-connection, kept in `f32`.
#[derive(Clone, Debug, PartialEq)]
pub struct HcPack {
    /// Affine `LayerNorm` weight.
    pub ln_w: Span,
    /// Affine `LayerNorm` bias.
    pub ln_b: Span,
    /// Static router rows, six values, stream-major.
    pub static_alpha: Span,
    /// Static residual scales, one per stream.
    pub static_beta: Span,
    /// Dynamic alpha projection, shape `[d, 3]`, row-major.
    pub dyn_alpha: Span,
    /// Dynamic beta projection, shape `[d, 1]`.
    pub dyn_beta: Span,
    /// Scale on `tanh` for alpha.
    pub alpha_scale: f32,
    /// Scale on `tanh` for beta.
    pub beta_scale: f32,
}

/// One trunk block after packing.
#[derive(Clone, Debug, PartialEq)]
pub struct BlockPack {
    /// Query projection.
    pub q: MatRef,
    /// Key projection.
    pub k: MatRef,
    /// Value projection. Value is not rotated.
    pub v: MatRef,
    /// Attention output projection.
    pub o: MatRef,
    /// MLP up projection.
    pub fc: MatRef,
    /// MLP down projection.
    pub proj: MatRef,
    /// `RMSNorm` before attention.
    pub norm1: Span,
    /// `RMSNorm` before the MLP.
    pub norm2: Span,
    /// Attention hyper-connection.
    pub attn: HcPack,
    /// MLP hyper-connection.
    pub mlp: HcPack,
}

/// Identity of a resident cache: checkpoint, schedule, capacity, precision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheKey {
    /// SHA-256 of the packed checkpoint.
    pub checkpoint_digest: [u8; 32],
    /// KV schedule.
    pub policy: CachePolicy,
    /// Positions the cache can hold.
    pub capacity: usize,
    /// Dense-projection storage.
    pub precision: WeightPrecision,
}

/// Host view of a packed checkpoint and the `f32` tensors beside it.
#[derive(Clone, Debug)]
pub struct PackedWeights {
    /// Dense storage format.
    pub precision: WeightPrecision,
    /// Packed dense bytes.
    pub packed: Vec<u8>,
    /// Retained `f32` tensors, including the initial-state bank.
    pub retained: Vec<f32>,
    /// Token embedding.
    pub embed: MatRef,
    /// Untied logit projection, when the embedding is not tied.
    pub lm_head: Option<MatRef>,
    /// Feedback gate `G`.
    pub g: MatRef,
    /// Feedback carry `U`.
    pub u: MatRef,
    /// Core output `C`.
    pub c: MatRef,
    /// Core input `B`.
    pub b: MatRef,
    /// Prelude `RMSNorm` weight.
    pub ln_prelude: Span,
    /// Final `RMSNorm` weight.
    pub ln_f: Span,
    /// Raw decay log-parameter.
    pub a_log: Span,
    /// Raw decay bias.
    pub dt_bias: Span,
    /// Cached `softplus(dt_bias)`.
    pub dt: Span,
    /// Cached decay `D`.
    pub decay: Span,
    /// Adjacent-pair rotary table.
    pub freqs: Span,
    /// Core initial state, `[pass, position, hidden]`.
    pub init: Span,
    /// Prelude blocks.
    pub prelude: Vec<BlockPack>,
    /// Shared core blocks.
    pub core: Vec<BlockPack>,
    /// Coda blocks.
    pub coda: Vec<BlockPack>,
    /// Checkpoint digest. A legal initial-state replacement recomputes it.
    digest: [u8; 32],
}

/// Element counts of the activation workspace for `passes` lanes.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ScratchMap {
    /// Total `f32` elements.
    pub len: u32,
    pub s0: u32,
    pub s1: u32,
    pub z0: u32,
    pub z1: u32,
    pub y0: u32,
    pub y1: u32,
    pub y2: u32,
    pub normed: u32,
    pub update: u32,
    pub q: u32,
    pub k: u32,
    pub v: u32,
    pub attn: u32,
    pub gate: u32,
    pub carried: u32,
    pub product: u32,
    pub direction: u32,
    pub p0: u32,
    pub p1: u32,
    pub j0: u32,
    pub j1: u32,
    pub sum: u32,
    pub hidden: u32,
    pub prev: u32,
    pub logits: u32,
    pub mlp: u32,
    pub a0: u32,
    pub a1: u32,
    pub b0: u32,
    pub b1: u32,
    pub rms: u32,
    pub s0_ref: u32,
    pub s1_ref: u32,
}

impl PackedWeights {
    /// Pack `reference` at `precision`.
    ///
    /// # Errors
    ///
    /// Returns [`RecurloopError::InvalidParam`] when `Q8_0` columns are not a
    /// multiple of 32, and [`RecurloopError::Overflow`] when a blob does not
    /// fit or the retained elements pass `u32::MAX` (refused from the config
    /// before anything is packed, as [`fixed_bytes`] refuses it).
    pub fn pack(
        reference: &RecurloopReference,
        precision: WeightPrecision,
    ) -> Result<Self, RecurloopError> {
        let cfg = reference.config();
        // Kernels index retained spans in 32 bits: refuse a wrapping total
        // before any blob is allocated.
        retained_bytes(cfg)?;
        let weights = reference.weights();
        let mut packed = Vec::new();
        let mut retained = Vec::new();
        let embed = push_mat(
            &mut packed,
            precision,
            &weights.embed,
            cfg.vocab_size,
            cfg.hidden_size,
        )?;
        let lm_head = match &weights.lm_head {
            Some(matrix) => Some(push_mat(
                &mut packed,
                precision,
                matrix,
                cfg.vocab_size,
                cfg.hidden_size,
            )?),
            None => None,
        };
        let g = push_mat(
            &mut packed,
            precision,
            &weights.g,
            cfg.hidden_size,
            cfg.hidden_size,
        )?;
        let u = push_mat(
            &mut packed,
            precision,
            &weights.u,
            cfg.hidden_size,
            cfg.hidden_size,
        )?;
        let c = push_mat(
            &mut packed,
            precision,
            &weights.c,
            cfg.hidden_size,
            cfg.hidden_size,
        )?;
        let b = push_mat(
            &mut packed,
            precision,
            &weights.b,
            cfg.hidden_size,
            cfg.hidden_size,
        )?;
        let ln_prelude = push_f32(&mut retained, &weights.ln_prelude)?;
        let ln_f = push_f32(&mut retained, &weights.ln_f)?;
        let a_log = push_f32(&mut retained, &weights.a_log)?;
        let dt_bias = push_f32(&mut retained, &weights.dt_bias)?;
        let dt = push_f32(&mut retained, &weights.dt)?;
        let decay = push_f32(&mut retained, &weights.decay)?;
        let freqs = push_f32(&mut retained, &weights.freqs)?;
        let init = push_f32(&mut retained, reference.initial_state())?;
        let kv = cfg
            .num_kv_heads
            .checked_mul(cfg.head_dim)
            .ok_or(RecurloopError::Overflow { what: "kv width" })?;
        let prelude = pack_stage(
            &mut packed,
            &mut retained,
            precision,
            &weights.prelude,
            cfg,
            kv,
        )?;
        let core = pack_stage(
            &mut packed,
            &mut retained,
            precision,
            &weights.core,
            cfg,
            kv,
        )?;
        let coda = pack_stage(
            &mut packed,
            &mut retained,
            precision,
            &weights.coda,
            cfg,
            kv,
        )?;
        let built = Self {
            precision,
            packed,
            retained,
            embed,
            lm_head,
            g,
            u,
            c,
            b,
            ln_prelude,
            ln_f,
            a_log,
            dt_bias,
            dt,
            decay,
            freqs,
            init,
            prelude,
            core,
            coda,
            digest: [0; 32],
        };
        let digest = built.checkpoint_bytes(cfg);
        Ok(Self { digest, ..built })
    }

    /// SHA-256 of this checkpoint.
    #[must_use]
    pub fn checkpoint_digest(&self) -> [u8; 32] {
        self.digest
    }

    /// Recompute the digest after the retained initial-state bank changes.
    pub(crate) fn refresh_digest(&mut self, cfg: &RecurloopConfig) {
        self.digest = self.checkpoint_bytes(cfg);
    }

    /// Cache identity for `policy` and `capacity`.
    #[must_use]
    pub fn cache_key(&self, policy: CachePolicy, capacity: usize) -> CacheKey {
        CacheKey {
            checkpoint_digest: self.digest,
            policy,
            capacity,
            precision: self.precision,
        }
    }

    /// Dequantize one packed matrix back to `f32`.
    ///
    /// # Errors
    ///
    /// Returns [`RecurloopError::Shape`] when `mat` does not sit in this blob.
    pub fn unpack_matrix(&self, mat: MatRef) -> Result<Vec<f32>, RecurloopError> {
        let bytes = matrix_bytes(self.precision, mat.rows, mat.cols)?;
        let start = mat.off as usize;
        let end = start.checked_add(bytes).ok_or(RecurloopError::Overflow {
            what: "matrix bytes",
        })?;
        let raw = self
            .packed
            .get(start..end)
            .ok_or_else(|| shape("packed matrix is outside the blob"))?;
        match self.precision {
            WeightPrecision::Bf16 => unpack_bf16(raw),
            WeightPrecision::Q8_0 => unpack_q8(raw, mat.rows as usize, mat.cols as usize),
        }
    }

    /// Rebuild an FP32 weight set from this checkpoint.
    ///
    /// Dense matrices are dequantized. Retained tensors are copied unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`RecurloopError`] when a span or a matrix is outside its blob.
    #[allow(
        dead_code,
        reason = "the CPU unpack path is the parity oracle for the device kernels"
    )]
    pub(crate) fn dequantize(&self) -> Result<ModelWeights, RecurloopError> {
        Ok(ModelWeights {
            embed: self.unpack_matrix(self.embed)?,
            lm_head: match self.lm_head {
                Some(mat) => Some(self.unpack_matrix(mat)?),
                None => None,
            },
            g: self.unpack_matrix(self.g)?,
            u: self.unpack_matrix(self.u)?,
            c: self.unpack_matrix(self.c)?,
            b: self.unpack_matrix(self.b)?,
            ln_prelude: self.f32_vec(self.ln_prelude)?,
            ln_f: self.f32_vec(self.ln_f)?,
            freqs: self.f32_vec(self.freqs)?,
            a_log: self.f32_vec(self.a_log)?,
            dt_bias: self.f32_vec(self.dt_bias)?,
            dt: self.f32_vec(self.dt)?,
            decay: self.f32_vec(self.decay)?,
            prelude: self.restore_stage(&self.prelude)?,
            core: self.restore_stage(&self.core)?,
            coda: self.restore_stage(&self.coda)?,
        })
    }

    pub(crate) fn f32_vec(&self, span: Span) -> Result<Vec<f32>, RecurloopError> {
        let start = span.off as usize;
        let end = start
            .checked_add(span.len as usize)
            .ok_or(RecurloopError::Overflow {
                what: "retained span",
            })?;
        self.retained
            .get(start..end)
            .map(<[f32]>::to_vec)
            .ok_or_else(|| shape("retained span is outside the blob"))
    }

    fn restore_stage(&self, blocks: &[BlockPack]) -> Result<Vec<BlockW>, RecurloopError> {
        blocks
            .iter()
            .map(|block| self.restore_block(block))
            .collect()
    }

    fn restore_block(&self, block: &BlockPack) -> Result<BlockW, RecurloopError> {
        Ok(BlockW {
            norm1: self.f32_vec(block.norm1)?,
            norm2: self.f32_vec(block.norm2)?,
            q: self.unpack_matrix(block.q)?,
            k: self.unpack_matrix(block.k)?,
            v: self.unpack_matrix(block.v)?,
            o: self.unpack_matrix(block.o)?,
            fc: self.unpack_matrix(block.fc)?,
            proj: self.unpack_matrix(block.proj)?,
            hc_attn: self.restore_hc(&block.attn)?,
            hc_mlp: self.restore_hc(&block.mlp)?,
        })
    }

    fn restore_hc(&self, hc: &HcPack) -> Result<HcW, RecurloopError> {
        Ok(HcW {
            ln_w: self.f32_vec(hc.ln_w)?,
            ln_b: self.f32_vec(hc.ln_b)?,
            static_alpha: self.f32_vec(hc.static_alpha)?,
            static_beta: self.f32_vec(hc.static_beta)?,
            dyn_alpha: self.f32_vec(hc.dyn_alpha)?,
            dyn_beta: self.f32_vec(hc.dyn_beta)?,
            alpha_scale: hc.alpha_scale,
            beta_scale: hc.beta_scale,
        })
    }

    fn checkpoint_bytes(&self, cfg: &RecurloopConfig) -> [u8; 32] {
        let mut hasher = Sha256::new();
        let tag: u8 = match self.precision {
            WeightPrecision::Bf16 => 1,
            WeightPrecision::Q8_0 => 2,
        };
        hasher.update(&[tag]);
        hasher.update(&self.packed);
        for value in &self.retained {
            hasher.update(&value.to_le_bytes());
        }
        for stage in [&self.prelude, &self.core, &self.coda] {
            for block in stage {
                hasher.update(&block.attn.alpha_scale.to_le_bytes());
                hasher.update(&block.attn.beta_scale.to_le_bytes());
                hasher.update(&block.mlp.alpha_scale.to_le_bytes());
                hasher.update(&block.mlp.beta_scale.to_le_bytes());
            }
        }
        hash_config(&mut hasher, cfg);
        hasher.finalize()
    }
}

fn hash_usize(hasher: &mut Sha256, value: usize) {
    let bits = u64::try_from(value).unwrap_or(u64::MAX);
    hasher.update(&bits.to_le_bytes());
}

/// Every config field that can change a prefix, including `eos_token_id`.
fn hash_config(hasher: &mut Sha256, cfg: &RecurloopConfig) {
    hash_usize(hasher, cfg.vocab_size);
    hash_usize(hasher, cfg.hidden_size);
    hash_usize(hasher, cfg.mlp_size);
    hash_usize(hasher, cfg.stage_depth);
    hash_usize(hasher, cfg.num_heads);
    hash_usize(hasher, cfg.num_kv_heads);
    hash_usize(hasher, cfg.head_dim);
    hash_usize(hasher, cfg.max_position_embeddings);
    hash_usize(hasher, cfg.core_iterations);
    hash_usize(hasher, cfg.passes);
    hasher.update(&cfg.norm_eps.to_le_bytes());
    hasher.update(&cfg.hc_norm_eps.to_le_bytes());
    hasher.update(&cfg.feedback_alpha.to_le_bytes());
    hasher.update(&cfg.eos_token_id.to_le_bytes());
    hasher.update(&[u8::from(cfg.tie_word_embeddings)]);
    // Fold effective LoopCD-Hidden and Prompt-Split controls into the digest so
    // traces and caches cannot mix active CD/Prompt-Split runs with plain runs,
    // while keeping ω == 0 or T == 1 byte-identical to 0.2.0 digests.
    if cfg.loopcd_active() {
        hasher.update(b"loopcd\0");
        hasher.update(&cfg.loopcd_omega.to_le_bytes());
        hasher.update(&cfg.loopcd_eps.to_le_bytes());
    }
    if cfg.prompt_split_active() {
        hasher.update(b"prompt-split\0");
    }
}

/// Bytes one dense matrix occupies at `precision`.
///
/// # Errors
///
/// Returns [`RecurloopError::InvalidParam`] when `Q8_0` `cols` is not a
/// multiple of 32, and [`RecurloopError::Overflow`] when the product does not fit.
pub(crate) fn matrix_bytes(
    precision: WeightPrecision,
    rows: u32,
    cols: u32,
) -> Result<usize, RecurloopError> {
    let rows = u64::from(rows);
    let cols = u64::from(cols);
    let bytes = match precision {
        WeightPrecision::Bf16 => rows
            .checked_mul(cols)
            .and_then(|n| n.checked_mul(2))
            .ok_or(RecurloopError::Overflow {
                what: "bf16 matrix",
            })?,
        WeightPrecision::Q8_0 => {
            if cols == 0 || cols % 32 != 0 {
                return Err(RecurloopError::InvalidParam {
                    name: "q8_0 columns",
                    detail: format!("{cols} is not a multiple of 32"),
                });
            }
            let blocks = cols / 32;
            rows.checked_mul(blocks)
                .and_then(|n| n.checked_mul(34))
                .ok_or(RecurloopError::Overflow {
                    what: "q8_0 matrix",
                })?
        }
    };
    usize::try_from(bytes).map_err(|_| RecurloopError::Overflow {
        what: "matrix bytes",
    })
}

/// Dense projection bytes for `cfg` at `precision`, with no allocation of the matrices.
///
/// # Errors
///
/// Returns [`RecurloopError`] when the shape is illegal for `precision` or the product overflows.
pub(crate) fn dense_bytes(
    cfg: &RecurloopConfig,
    precision: WeightPrecision,
) -> Result<u64, RecurloopError> {
    cfg.validate()?;
    let d = u64_len(cfg.hidden_size)?;
    let mlp = u64_len(cfg.mlp_size)?;
    let vocab = u64_len(cfg.vocab_size)?;
    let kv = u64_len(cfg.num_kv_heads)?
        .checked_mul(u64_len(cfg.head_dim)?)
        .ok_or(RecurloopError::Overflow { what: "kv width" })?;
    let mut total = 0_u64;
    total = add_mat(total, precision, vocab, d)?;
    if !cfg.tie_word_embeddings {
        total = add_mat(total, precision, vocab, d)?;
    }
    for _ in 0..4 {
        total = add_mat(total, precision, d, d)?;
    }
    let blocks = u64_len(cfg.stage_depth)?
        .checked_mul(3)
        .ok_or(RecurloopError::Overflow {
            what: "block count",
        })?;
    for _ in 0..blocks {
        total = add_mat(total, precision, d, d)?;
        total = add_mat(total, precision, kv, d)?;
        total = add_mat(total, precision, kv, d)?;
        total = add_mat(total, precision, d, d)?;
        total = add_mat(total, precision, mlp, d)?;
        total = add_mat(total, precision, d, mlp)?;
    }
    Ok(total)
}

/// Retained `f32` bytes: router, norms, decay, frequencies, and the initial-state bank.
///
/// # Errors
///
/// Returns [`RecurloopError::Overflow`] when the product does not fit, or
/// when the retained elements pass `u32::MAX`: kernels address them with
/// 32-bit element offsets, so the last span would wrap. [`fixed_bytes`]
/// carries the refusal, so both engines refuse such a checkpoint before
/// packing or allocating anything.
pub(crate) fn retained_bytes(cfg: &RecurloopConfig) -> Result<u64, RecurloopError> {
    cfg.validate()?;
    let elems = retained_elems(cfg)?;
    elems.checked_mul(4).ok_or(RecurloopError::Overflow {
        what: "retained bytes",
    })
}

/// Activation workspace bytes for one engine. Sized for `passes` lanes.
///
/// # Errors
///
/// Returns [`RecurloopError::Overflow`] when the workspace does not fit.
pub(crate) fn scratch_bytes(cfg: &RecurloopConfig) -> Result<u64, RecurloopError> {
    let map = scratch_map(cfg)?;
    u64::from(map.len)
        .checked_mul(4)
        .ok_or(RecurloopError::Overflow {
            what: "scratch bytes",
        })
}

/// Bytes that stay allocated for the life of the engine, before a KV cache.
///
/// # Errors
///
/// As [`dense_bytes`], [`retained_bytes`], and [`scratch_bytes`].
pub fn fixed_bytes(
    cfg: &RecurloopConfig,
    precision: WeightPrecision,
) -> Result<u64, RecurloopError> {
    let dense = dense_bytes(cfg, precision)?;
    let retained = retained_bytes(cfg)?;
    let scratch = scratch_bytes(cfg)?;
    dense
        .checked_add(retained)
        .and_then(|n| n.checked_add(scratch))
        .ok_or(RecurloopError::Overflow {
            what: "fixed bytes",
        })
}

/// KV plus hidden bytes for one cache. KV elements are `f32`.
///
/// # Errors
///
/// As [`RecurloopConfig::estimate_kv_bytes`].
pub fn cache_bytes(
    cfg: &RecurloopConfig,
    policy: CachePolicy,
    capacity: u64,
) -> Result<u64, RecurloopError> {
    let kv = cfg.estimate_kv_bytes(capacity, policy, 4)?;
    let lanes = u64_len(cfg.kv_lanes(policy))?;
    let width = u64_len(cfg.hidden_size)?;
    let hidden = lanes
        .checked_mul(capacity)
        .and_then(|n| n.checked_mul(width))
        .and_then(|n| n.checked_mul(4))
        .ok_or(RecurloopError::Overflow {
            what: "hidden bytes",
        })?;
    kv.checked_add(hidden).ok_or(RecurloopError::Overflow {
        what: "cache bytes",
    })
}

/// Fixed engine bytes plus one cache.
///
/// # Errors
///
/// As [`fixed_bytes`] and [`cache_bytes`].
pub fn resident_bytes(
    cfg: &RecurloopConfig,
    precision: WeightPrecision,
    policy: CachePolicy,
    capacity: u64,
) -> Result<u64, RecurloopError> {
    let fixed = fixed_bytes(cfg, precision)?;
    let cache = cache_bytes(cfg, policy, capacity)?;
    fixed.checked_add(cache).ok_or(RecurloopError::Overflow {
        what: "resident bytes",
    })
}

pub(crate) fn scratch_map(cfg: &RecurloopConfig) -> Result<ScratchMap, RecurloopError> {
    cfg.validate()?;
    let batch = u32_of(cfg.passes)?;
    let d = u32_of(cfg.hidden_size)?;
    let kv = u32_of(
        cfg.num_kv_heads
            .checked_mul(cfg.head_dim)
            .ok_or(RecurloopError::Overflow { what: "kv width" })?,
    )?;
    let mlp = u32_of(cfg.mlp_size)?;
    let vocab = u32_of(cfg.vocab_size)?;
    let mut cursor = 0_u32;
    let take = |cursor: &mut u32, n: u32| -> Result<u32, RecurloopError> {
        let off = *cursor;
        *cursor = cursor
            .checked_add(n)
            .ok_or(RecurloopError::Overflow { what: "scratch" })?;
        Ok(off)
    };
    let row = |cursor: &mut u32, width: u32| -> Result<u32, RecurloopError> {
        let n = batch.checked_mul(width).ok_or(RecurloopError::Overflow {
            what: "scratch row",
        })?;
        take(cursor, n)
    };
    let s0 = row(&mut cursor, d)?;
    let s1 = row(&mut cursor, d)?;
    let z0 = row(&mut cursor, d)?;
    let z1 = row(&mut cursor, d)?;
    let y0 = row(&mut cursor, d)?;
    let y1 = row(&mut cursor, d)?;
    let y2 = row(&mut cursor, d)?;
    let normed = row(&mut cursor, d)?;
    let update = row(&mut cursor, d)?;
    let q = row(&mut cursor, d)?;
    let k = row(&mut cursor, kv)?;
    let v = row(&mut cursor, kv)?;
    let attn = row(&mut cursor, d)?;
    let gate = row(&mut cursor, d)?;
    let carried = row(&mut cursor, d)?;
    let product = row(&mut cursor, d)?;
    let direction = row(&mut cursor, d)?;
    let p0 = row(&mut cursor, d)?;
    let p1 = row(&mut cursor, d)?;
    let j0 = row(&mut cursor, d)?;
    let j1 = row(&mut cursor, d)?;
    let sum = row(&mut cursor, d)?;
    let hidden = row(&mut cursor, d)?;
    let prev = row(&mut cursor, d)?;
    let logits = row(&mut cursor, vocab)?;
    let mlp_off = row(&mut cursor, mlp)?;
    let a0 = row(&mut cursor, 3)?;
    let a1 = row(&mut cursor, 3)?;
    let b0 = row(&mut cursor, 1)?;
    let b1 = row(&mut cursor, 1)?;
    let rms = row(&mut cursor, 1)?;
    let (s0_ref, s1_ref) = if cfg.loopcd_active() {
        (row(&mut cursor, d)?, row(&mut cursor, d)?)
    } else {
        (0, 0)
    };
    if cursor == 0 {
        return Err(RecurloopError::Overflow { what: "scratch" });
    }
    Ok(ScratchMap {
        len: cursor,
        s0,
        s1,
        z0,
        z1,
        y0,
        y1,
        y2,
        normed,
        update,
        q,
        k,
        v,
        attn,
        gate,
        carried,
        product,
        direction,
        p0,
        p1,
        j0,
        j1,
        sum,
        hidden,
        prev,
        logits,
        mlp: mlp_off,
        a0,
        a1,
        b0,
        b1,
        rms,
        s0_ref,
        s1_ref,
    })
}

fn retained_elems(cfg: &RecurloopConfig) -> Result<u64, RecurloopError> {
    let d = u64_len(cfg.hidden_size)?;
    let depth = u64_len(cfg.stage_depth)?;
    let max_pos = u64_len(cfg.max_position_embeddings)?;
    let head = u64_len(cfg.head_dim)?;
    let passes = u64_len(cfg.passes)?;
    let per_hc = d
        .checked_mul(6)
        .and_then(|n| n.checked_add(8))
        .ok_or(RecurloopError::Overflow { what: "router" })?;
    let norms = d
        .checked_mul(2)
        .ok_or(RecurloopError::Overflow { what: "norms" })?;
    let per_block = per_hc
        .checked_mul(2)
        .and_then(|n| n.checked_add(norms))
        .ok_or(RecurloopError::Overflow { what: "block f32" })?;
    let blocks = depth.checked_mul(3).ok_or(RecurloopError::Overflow {
        what: "block count",
    })?;
    let staged = per_block
        .checked_mul(blocks)
        .ok_or(RecurloopError::Overflow { what: "staged f32" })?;
    let globals = d
        .checked_mul(6)
        .ok_or(RecurloopError::Overflow { what: "global f32" })?;
    let freqs = max_pos.checked_mul(head).ok_or(RecurloopError::Overflow {
        what: "frequencies",
    })?;
    let init = passes
        .checked_mul(max_pos)
        .and_then(|n| n.checked_mul(d))
        .ok_or(RecurloopError::Overflow { what: "init bank" })?;
    let total = globals
        .checked_add(freqs)
        .and_then(|n| n.checked_add(init))
        .and_then(|n| n.checked_add(staged))
        .ok_or(RecurloopError::Overflow {
            what: "retained elements",
        })?;
    // Spans are packed end to end from 0, so the last one ends at the total.
    if u32::try_from(total).is_err() {
        return Err(RecurloopError::Overflow {
            what: "retained span",
        });
    }
    Ok(total)
}

fn add_mat(
    total: u64,
    precision: WeightPrecision,
    rows: u64,
    cols: u64,
) -> Result<u64, RecurloopError> {
    let rows_u = u32::try_from(rows).map_err(|_| RecurloopError::Overflow { what: "rows" })?;
    let cols_u = u32::try_from(cols).map_err(|_| RecurloopError::Overflow { what: "cols" })?;
    let bytes = u64::try_from(matrix_bytes(precision, rows_u, cols_u)?).map_err(|_| {
        RecurloopError::Overflow {
            what: "matrix bytes",
        }
    })?;
    total.checked_add(bytes).ok_or(RecurloopError::Overflow {
        what: "dense bytes",
    })
}

fn push_mat(
    packed: &mut Vec<u8>,
    precision: WeightPrecision,
    matrix: &[f32],
    rows: usize,
    cols: usize,
) -> Result<MatRef, RecurloopError> {
    let rows_u = u32_of(rows)?;
    let cols_u = u32_of(cols)?;
    let expect = rows
        .checked_mul(cols)
        .ok_or(RecurloopError::Overflow { what: "matrix" })?;
    if matrix.len() != expect {
        return Err(shape("a dense matrix has the wrong length"));
    }
    let bytes = match precision {
        WeightPrecision::Bf16 => pack_bf16(matrix),
        WeightPrecision::Q8_0 => pack_q8(matrix, rows, cols)?,
    };
    let off = u32_of(packed.len())?;
    packed.extend(bytes);
    Ok(MatRef {
        off,
        rows: rows_u,
        cols: cols_u,
    })
}

fn push_f32(retained: &mut Vec<f32>, values: &[f32]) -> Result<Span, RecurloopError> {
    let span = span_at(retained.len(), values.len())?;
    retained.extend_from_slice(values);
    Ok(span)
}

/// The retained span of `len` elements at `off`, refused unless its end
/// fits `u32`: both engines' kernels form a retained element's index as
/// `off + i` in 32 bits, so a span past `u32::MAX` would wrap onto other
/// tensors.
fn span_at(off: usize, len: usize) -> Result<Span, RecurloopError> {
    let end = off.checked_add(len).ok_or(RecurloopError::Overflow {
        what: "retained span",
    })?;
    if u32::try_from(end).is_err() {
        return Err(RecurloopError::Overflow {
            what: "retained span",
        });
    }
    Ok(Span {
        off: u32_of(off)?,
        len: u32_of(len)?,
    })
}

fn pack_stage(
    packed: &mut Vec<u8>,
    retained: &mut Vec<f32>,
    precision: WeightPrecision,
    blocks: &[BlockW],
    cfg: &RecurloopConfig,
    kv: usize,
) -> Result<Vec<BlockPack>, RecurloopError> {
    let mut out = Vec::with_capacity(blocks.len());
    for block in blocks {
        out.push(pack_block(packed, retained, precision, block, cfg, kv)?);
    }
    Ok(out)
}

fn pack_block(
    packed: &mut Vec<u8>,
    retained: &mut Vec<f32>,
    precision: WeightPrecision,
    block: &BlockW,
    cfg: &RecurloopConfig,
    kv: usize,
) -> Result<BlockPack, RecurloopError> {
    let d = cfg.hidden_size;
    Ok(BlockPack {
        q: push_mat(packed, precision, &block.q, d, d)?,
        k: push_mat(packed, precision, &block.k, kv, d)?,
        v: push_mat(packed, precision, &block.v, kv, d)?,
        o: push_mat(packed, precision, &block.o, d, d)?,
        fc: push_mat(packed, precision, &block.fc, cfg.mlp_size, d)?,
        proj: push_mat(packed, precision, &block.proj, d, cfg.mlp_size)?,
        norm1: push_f32(retained, &block.norm1)?,
        norm2: push_f32(retained, &block.norm2)?,
        attn: pack_hc(retained, &block.hc_attn)?,
        mlp: pack_hc(retained, &block.hc_mlp)?,
    })
}

fn pack_hc(retained: &mut Vec<f32>, hc: &HcW) -> Result<HcPack, RecurloopError> {
    Ok(HcPack {
        ln_w: push_f32(retained, &hc.ln_w)?,
        ln_b: push_f32(retained, &hc.ln_b)?,
        static_alpha: push_f32(retained, &hc.static_alpha)?,
        static_beta: push_f32(retained, &hc.static_beta)?,
        dyn_alpha: push_f32(retained, &hc.dyn_alpha)?,
        dyn_beta: push_f32(retained, &hc.dyn_beta)?,
        alpha_scale: hc.alpha_scale,
        beta_scale: hc.beta_scale,
    })
}

fn pack_bf16(matrix: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(matrix.len().saturating_mul(2));
    for &value in matrix {
        out.extend_from_slice(&f32_to_bf16(value).to_le_bytes());
    }
    out
}

fn pack_q8(matrix: &[f32], rows: usize, cols: usize) -> Result<Vec<u8>, RecurloopError> {
    if cols == 0 || !cols.is_multiple_of(32) {
        return Err(RecurloopError::InvalidParam {
            name: "q8_0 columns",
            detail: format!("{cols} is not a multiple of 32"),
        });
    }
    let blocks = cols / 32;
    let mut out = Vec::with_capacity(rows.saturating_mul(blocks).saturating_mul(34));
    for row in 0..rows {
        let base = row
            .checked_mul(cols)
            .ok_or(RecurloopError::Overflow { what: "q8 row" })?;
        for block in 0..blocks {
            let start = base
                .checked_add(block.saturating_mul(32))
                .ok_or(RecurloopError::Overflow { what: "q8 block" })?;
            let slice = matrix
                .get(start..start + 32)
                .ok_or_else(|| shape("q8 block is outside the matrix"))?;
            out.extend_from_slice(&q8_block(slice));
        }
    }
    Ok(out)
}

fn q8_block(values: &[f32]) -> [u8; 34] {
    let mut amax = 0.0_f32;
    for &value in values {
        amax = amax.max(value.abs());
    }
    let scale = amax / 127.0;
    let bits = f32_to_f16(scale);
    let rounded = f16_to_f32(bits);
    let inv = if rounded == 0.0 { 0.0 } else { 1.0 / rounded };
    let mut out = [0_u8; 34];
    let le = bits.to_le_bytes();
    out[0] = le[0];
    out[1] = le[1];
    for (slot, &value) in out[2..].iter_mut().zip(values) {
        let quant = if rounded == 0.0 {
            0_i8
        } else {
            let scaled = value * inv;
            let away = scaled.signum() * scaled.abs().round();
            let clamped = away.clamp(-127.0, 127.0);
            let as_int = clamped as i32;
            i8::try_from(as_int).unwrap_or(0)
        };
        *slot = quant.to_le_bytes()[0];
    }
    out
}

fn unpack_bf16(raw: &[u8]) -> Result<Vec<f32>, RecurloopError> {
    if !raw.len().is_multiple_of(2) {
        return Err(shape("bf16 blob has an odd length"));
    }
    let mut out = Vec::with_capacity(raw.len() / 2);
    let (pairs, _) = raw.as_chunks::<2>();
    for pair in pairs {
        let bits = u16::from_le_bytes(*pair);
        out.push(bf16_to_f32(bits));
    }
    Ok(out)
}

fn unpack_q8(raw: &[u8], rows: usize, cols: usize) -> Result<Vec<f32>, RecurloopError> {
    let expect = matrix_bytes(WeightPrecision::Q8_0, u32_of(rows)?, u32_of(cols)?)?;
    if raw.len() != expect {
        return Err(shape("q8 blob has the wrong length"));
    }
    let mut out = vec![0.0_f32; rows.saturating_mul(cols)];
    let mut cursor = 0_usize;
    for row in 0..rows {
        for col in (0..cols).step_by(32) {
            let block = raw
                .get(cursor..cursor + 34)
                .ok_or_else(|| shape("q8 block is truncated"))?;
            cursor += 34;
            let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
            for (lane, byte) in block[2..].iter().enumerate() {
                let quant = i8::from_le_bytes([*byte]);
                let index = row
                    .checked_mul(cols)
                    .and_then(|n| n.checked_add(col + lane))
                    .ok_or(RecurloopError::Overflow { what: "q8 index" })?;
                out[index] = scale * f32::from(quant);
            }
        }
    }
    Ok(out)
}

fn u32_of(value: usize) -> Result<u32, RecurloopError> {
    u32::try_from(value).map_err(|_| RecurloopError::Overflow { what: "u32 length" })
}

fn shape(detail: impl Into<String>) -> RecurloopError {
    RecurloopError::Shape {
        detail: detail.into(),
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::float_cmp,
    clippy::too_many_lines,
    reason = "byte-budget fixtures compare exact admission figures"
)]
mod tests {
    use super::super::{DecodeMode, RecurloopParams};
    use super::{
        PackedWeights, RecurloopConfig, RecurloopError, RecurloopReference, Span, WeightPrecision,
        cache_bytes, dense_bytes, fixed_bytes, resident_bytes, retained_bytes, span_at,
    };

    fn wide(passes: usize, depth: usize, tie: bool) -> RecurloopConfig {
        RecurloopConfig::try_new(&RecurloopParams {
            vocab_size: 64,
            hidden_size: 32,
            mlp_size: Some(64),
            stage_depth: depth,
            num_heads: 1,
            num_kv_heads: 1,
            head_dim: Some(32),
            max_position_embeddings: 8,
            core_iterations: 2,
            passes,
            norm_eps: None,
            hc_norm_eps: None,
            feedback_alpha: None,
            eos_token_id: Some(1),
            tie_word_embeddings: tie,
        })
        .unwrap()
    }

    #[test]
    fn bf16_roundtrip_matches_the_widened_bits() {
        let cfg = wide(2, 1, true);
        let reference = RecurloopReference::synthetic(&cfg, 7).unwrap();
        let packed = PackedWeights::pack(&reference, WeightPrecision::Bf16).unwrap();
        let back = packed.unpack_matrix(packed.embed).unwrap();
        assert_eq!(back.len(), reference.weights().embed.len());
        for (&got, &src) in back.iter().zip(&reference.weights().embed) {
            let bits = crate::inkling2::f32_to_bf16(src);
            assert_eq!(got, crate::inkling2::bf16_to_f32(bits));
        }
        assert_eq!(
            packed.packed.len() as u64,
            dense_bytes(&cfg, WeightPrecision::Bf16).unwrap()
        );
        assert_eq!(
            packed.retained.len() as u64,
            retained_bytes(&cfg).unwrap() / 4
        );
    }

    #[test]
    fn q8_rejects_a_width_that_is_not_a_multiple_of_32() {
        let cfg = RecurloopConfig::try_new(&RecurloopParams {
            vocab_size: 16,
            hidden_size: 8,
            mlp_size: Some(16),
            stage_depth: 1,
            num_heads: 1,
            num_kv_heads: 1,
            head_dim: Some(8),
            max_position_embeddings: 4,
            core_iterations: 1,
            passes: 1,
            norm_eps: None,
            hc_norm_eps: None,
            feedback_alpha: None,
            eos_token_id: Some(1),
            tie_word_embeddings: true,
        })
        .unwrap();
        let reference = RecurloopReference::synthetic(&cfg, 3).unwrap();
        assert!(PackedWeights::pack(&reference, WeightPrecision::Q8_0).is_err());
        assert!(PackedWeights::pack(&reference, WeightPrecision::Bf16).is_ok());
    }

    #[test]
    fn q8_blocks_are_34_bytes_and_smaller_than_bf16() {
        let cfg = wide(1, 1, false);
        let reference = RecurloopReference::synthetic(&cfg, 9).unwrap();
        let q8 = PackedWeights::pack(&reference, WeightPrecision::Q8_0).unwrap();
        let bf = PackedWeights::pack(&reference, WeightPrecision::Bf16).unwrap();
        assert!(q8.packed.len() < bf.packed.len());
        assert!(q8.lm_head.is_some());
        let restored = q8.dequantize().unwrap();
        assert_eq!(restored.ln_f, reference.weights().ln_f);
        assert_eq!(restored.a_log, reference.weights().a_log);
        assert_eq!(restored.dt, reference.weights().dt);
        assert_eq!(restored.decay, reference.weights().decay);
        assert_eq!(restored.freqs, reference.weights().freqs);
        assert_eq!(restored.prelude[0].hc_attn.static_alpha.len(), 6);
        assert!(restored.embed.iter().all(|v| v.is_finite()));
        let again = PackedWeights::pack(&reference, WeightPrecision::Q8_0).unwrap();
        assert_eq!(q8.checkpoint_digest(), again.checkpoint_digest());
        assert_ne!(q8.checkpoint_digest(), bf.checkpoint_digest());
        let key = q8.cache_key(DecodeMode::Cached, 4);
        assert_eq!(key.capacity, 4);
        assert_eq!(key.policy, DecodeMode::Cached);
        assert_ne!(key, q8.cache_key(DecodeMode::FullPrefixParallelKv, 4));
    }

    #[test]
    fn eos_token_id_changes_the_cache_key() {
        let base = wide(1, 1, true);
        let other = RecurloopConfig::try_new(&RecurloopParams {
            vocab_size: base.vocab_size,
            hidden_size: base.hidden_size,
            mlp_size: Some(base.mlp_size),
            stage_depth: base.stage_depth,
            num_heads: base.num_heads,
            num_kv_heads: base.num_kv_heads,
            head_dim: Some(base.head_dim),
            max_position_embeddings: base.max_position_embeddings,
            core_iterations: base.core_iterations,
            passes: base.passes,
            norm_eps: Some(base.norm_eps),
            hc_norm_eps: Some(base.hc_norm_eps),
            feedback_alpha: Some(base.feedback_alpha),
            eos_token_id: Some(base.eos_token_id + 1),
            tie_word_embeddings: base.tie_word_embeddings,
        })
        .unwrap();
        let left = PackedWeights::pack(
            &RecurloopReference::synthetic(&base, 42).unwrap(),
            WeightPrecision::Bf16,
        )
        .unwrap();
        let right = PackedWeights::pack(
            &RecurloopReference::synthetic(&other, 42).unwrap(),
            WeightPrecision::Bf16,
        )
        .unwrap();
        assert_ne!(left.checkpoint_digest(), right.checkpoint_digest());
        assert_ne!(
            left.cache_key(DecodeMode::Cached, 4),
            right.cache_key(DecodeMode::Cached, 4)
        );
    }

    #[test]
    fn published_widths_fit_a_budget_or_refuse_without_a_device_buffer() {
        let cases = [
            (1024_usize, 4096, 2, 8, 8, 2048, 512_u64),
            (1536, 6144, 4, 12, 12, 4096, 512),
            (2048, 8192, 8, 16, 16, 8192, 8192),
        ];
        let gib = 16_u64 * 1024 * 1024 * 1024;
        for (width, mlp, depth, heads, kv, ctx, capacity) in cases {
            let cfg = RecurloopConfig::try_new(&RecurloopParams {
                vocab_size: 32_768,
                hidden_size: width,
                mlp_size: Some(mlp),
                stage_depth: depth,
                num_heads: heads,
                num_kv_heads: kv,
                head_dim: Some(128),
                max_position_embeddings: ctx,
                core_iterations: 8,
                passes: 2,
                norm_eps: None,
                hc_norm_eps: None,
                feedback_alpha: None,
                eos_token_id: None,
                tie_word_embeddings: true,
            })
            .unwrap();
            let bf = dense_bytes(&cfg, WeightPrecision::Bf16).unwrap();
            let q8 = dense_bytes(&cfg, WeightPrecision::Q8_0).unwrap();
            assert!(q8 < bf);
            let full = resident_bytes(
                &cfg,
                WeightPrecision::Bf16,
                DecodeMode::FullPrefixParallelKv,
                capacity,
            )
            .unwrap();
            let kv4 = cfg
                .estimate_kv_bytes(capacity, DecodeMode::FullPrefixParallelKv, 4)
                .unwrap();
            assert!(full > kv4);
            assert!(fixed_bytes(&cfg, WeightPrecision::Bf16).unwrap() > bf);
        }
        let big = RecurloopConfig::try_new(&RecurloopParams {
            vocab_size: 32_768,
            hidden_size: 2048,
            mlp_size: Some(8192),
            stage_depth: 8,
            num_heads: 16,
            num_kv_heads: 16,
            head_dim: Some(128),
            max_position_embeddings: 8192,
            core_iterations: 8,
            passes: 2,
            norm_eps: None,
            hc_norm_eps: None,
            feedback_alpha: None,
            eos_token_id: None,
            tie_word_embeddings: true,
        })
        .unwrap();
        let resident = resident_bytes(
            &big,
            WeightPrecision::Bf16,
            DecodeMode::FullPrefixParallelKv,
            8192,
        )
        .unwrap();
        assert!(resident > gib);
        let gqa = RecurloopConfig::try_new(&RecurloopParams {
            vocab_size: 32_768,
            hidden_size: 2048,
            mlp_size: Some(8192),
            stage_depth: 8,
            num_heads: 16,
            num_kv_heads: 4,
            head_dim: Some(128),
            max_position_embeddings: 8192,
            core_iterations: 8,
            passes: 2,
            norm_eps: None,
            hc_norm_eps: None,
            feedback_alpha: None,
            eos_token_id: None,
            tie_word_embeddings: true,
        })
        .unwrap();
        let gqa_kv = gqa
            .estimate_kv_bytes(8192, DecodeMode::FullPrefixParallelKv, 4)
            .unwrap();
        let mha_kv = big
            .estimate_kv_bytes(8192, DecodeMode::FullPrefixParallelKv, 4)
            .unwrap();
        assert_eq!(gqa_kv * 4, mha_kv);
        let small_fixed = fixed_bytes(&big, WeightPrecision::Bf16).unwrap();
        let cached = cache_bytes(&big, DecodeMode::Cached, 512).unwrap();
        assert!(small_fixed + cached < gib);
    }

    fn retained_span_err(err: &RecurloopError) -> bool {
        matches!(
            err,
            RecurloopError::Overflow {
                what: "retained span"
            }
        )
    }

    #[test]
    fn retained_spans_that_would_wrap_u32_are_refused_before_packing() {
        let top = u32::MAX as usize;
        // The last element of a span sits at off + len - 1, a 32-bit index.
        assert_eq!(
            span_at(top - 4, 4).unwrap(),
            Span {
                off: u32::MAX - 4,
                len: 4
            }
        );
        assert_eq!(span_at(0, top).unwrap().len, u32::MAX);
        for (off, len) in [
            (top - 3, 4),
            (top, 1),
            (0, top + 1),
            (1, top),
            (usize::MAX, 1),
        ] {
            let err = span_at(off, len).unwrap_err();
            assert!(retained_span_err(&err), "{off} + {len}: {err:?}");
        }
        // An initial-state bank of 65,536 passes x 65,536 positions x 2 is
        // 2^33 elements. The byte figures refuse it from the shape alone, so
        // both engines' open refuse it before packing: nothing here
        // allocates the 32 GiB bank.
        let cfg = RecurloopConfig::try_new(&RecurloopParams {
            vocab_size: 8,
            hidden_size: 2,
            mlp_size: Some(2),
            stage_depth: 1,
            num_heads: 1,
            num_kv_heads: 1,
            head_dim: Some(2),
            max_position_embeddings: 65_536,
            core_iterations: 1,
            passes: 65_536,
            norm_eps: None,
            hc_norm_eps: None,
            feedback_alpha: None,
            eos_token_id: Some(1),
            tie_word_embeddings: true,
        })
        .unwrap();
        for err in [
            retained_bytes(&cfg).unwrap_err(),
            fixed_bytes(&cfg, WeightPrecision::Bf16).unwrap_err(),
            resident_bytes(&cfg, WeightPrecision::Bf16, DecodeMode::Cached, 1).unwrap_err(),
        ] {
            assert!(retained_span_err(&err), "{err:?}");
        }
        // A quarter of the passes stays under the edge and is admitted.
        let fits = RecurloopConfig::try_new(&RecurloopParams {
            passes: 16_384,
            ..params_of(&cfg)
        })
        .unwrap();
        let elems = retained_bytes(&fits).unwrap() / 4;
        assert!(elems > 1 << 31 && u32::try_from(elems).is_ok(), "{elems}");
    }

    fn params_of(cfg: &RecurloopConfig) -> RecurloopParams {
        RecurloopParams {
            vocab_size: cfg.vocab_size,
            hidden_size: cfg.hidden_size,
            mlp_size: Some(cfg.mlp_size),
            stage_depth: cfg.stage_depth,
            num_heads: cfg.num_heads,
            num_kv_heads: cfg.num_kv_heads,
            head_dim: Some(cfg.head_dim),
            max_position_embeddings: cfg.max_position_embeddings,
            core_iterations: cfg.core_iterations,
            passes: cfg.passes,
            norm_eps: Some(cfg.norm_eps),
            hc_norm_eps: Some(cfg.hc_norm_eps),
            feedback_alpha: Some(cfg.feedback_alpha),
            eos_token_id: Some(cfg.eos_token_id),
            tie_word_embeddings: cfg.tie_word_embeddings,
        }
    }
}
