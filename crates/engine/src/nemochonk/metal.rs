//! Safe-Rust Apple Silicon Metal 4 MSL inference engine for
//! **`NemoChonk-Nano-95B-A7B`** (`Mistral 5 Preview` / `mistral_large5`).
//!
//! Zero Xcode, zero external crates, pure safe Rust,
//! compiled with fast-math disabled (`MTLMathModeSafe`):
//! - Zero-GPU-RAM host `pread` token embeddings (`262,144 × 3,072` BF16).
//! - Unified-memory MXFP8 / BF16 / F32 text spine with parallel CPU quantization.
//! - Bounded unified-memory MXFP4 Expert LRU Cache (`3.1875 MiB` / expert) with
//!   lock-free multi-threaded `pread` on misses.
//! - Full 3-stream Wide Residual, Gated DeltaProduct (`H = 3`), NoPE MQA-1 +
//!   DSA Lightning Indexer, Tanh-Clamped ReLU², Shortcut LatentMoE, Depth-3 MTP,
//!   and portable `snapshot()` / `rewind()`.
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::indexing_slicing,
    clippy::integer_division,
    clippy::items_after_statements,
    clippy::large_enum_variant,
    clippy::many_single_char_names,
    clippy::missing_errors_doc,
    clippy::needless_pass_by_value,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::struct_field_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "Metal buffer offsets and dispatch grids are validated against NemoChonkConfig"
)]

use std::collections::HashMap;
use std::fmt;
use std::path::Path;

use crate::Refusal;
use crate::ffi::metal::{Arg, Buffer, CommandBatch, Device, Pipeline, RawDispatch};
use crate::inkling2::shape;

use super::config::{
    BlockSpec, FfnKind, MixerKind, NemoChonkArchive, NemoChonkConfig, TensorDtype, TensorLoc,
};
use super::msl;
use super::quant::{bf16_to_f32, quantize_bf16_to_mxfp8_with_qscale};
use super::reference::{
    RefFfn, RefLinear, RefMixer, RefModel, RefShortcutMoe, RefSparseMqaWeights,
    route_sigmoid_bias_topk,
};
use super::{ExpertCacheStats, NemoChonkSpecSnapshot, NemoChonkStateSnapshot};

// Pipeline indices matching `msl::ENTRIES`.
const P_BF16_GEMV: usize = 0;
const P_F32_GEMV: usize = 1;
const P_MXFP8_GEMV: usize = 2;
const P_MXFP4_GEMV: usize = 3;
const P_MXFP4_W2_ACCUM: usize = 4;
const P_WIDE_READ_RMSNORM: usize = 5;
const P_WIDE_WRITE: usize = 6;
const P_RMSNORM: usize = 7;
const P_LAYERNORM: usize = 8;
const P_CLAMPED_RELU2: usize = 9;
const P_GDP_CONV1D_SILU: usize = 10;
const P_GDP_RECUR_H3: usize = 11;
const P_GDP_GATED_RMSNORM: usize = 12;
const P_DSA_INDEXER_SCORES: usize = 13;
const P_SDSA_MQA_ATTN: usize = 14;
const P_VEC_ADD: usize = 15;
const P_EH_CONCAT: usize = 16;
const P_INIT_STREAMS: usize = 17;
const P_STORE_KV_ROW: usize = 18;
const P_STORE_IDX_K: usize = 19;

fn pack_u32s(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn upload_bytes(dev: &Device, data: &[u8], total: &mut u64) -> Result<Buffer, Refusal> {
    let buf = dev.buffer(data.len().max(4))?;
    if !data.is_empty() {
        buf.upload(data)?;
    }
    *total = total.saturating_add(buf.bytes() as u64);
    Ok(buf)
}

fn upload_f32s(dev: &Device, xs: &[f32], total: &mut u64) -> Result<Buffer, Refusal> {
    let mut bytes = Vec::with_capacity(xs.len() * 4);
    for &v in xs {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    upload_bytes(dev, &bytes, total)
}

fn upload_f32s_into(buf: &Buffer, xs: &[f32]) -> Result<(), Refusal> {
    if xs.is_empty() {
        return Ok(());
    }
    let mut bytes = Vec::with_capacity(xs.len() * 4);
    for &v in xs {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    buf.upload_at(0, &bytes)
}

fn upload_u32s_into(buf: &Buffer, xs: &[u32]) -> Result<(), Refusal> {
    if xs.is_empty() {
        return Ok(());
    }
    let bytes = pack_u32s(xs);
    buf.upload_at(0, &bytes)
}

fn download_f32s(buf: &Buffer, count: usize) -> Result<Vec<f32>, Refusal> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let mut raw = vec![0_u8; count * 4];
    buf.download_at(0, &mut raw)?;
    let mut out = Vec::with_capacity(count);
    for chunk in raw.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(*chunk));
    }
    Ok(out)
}

fn download_f32s_into(buf: &Buffer, out: &mut [f32]) -> Result<(), Refusal> {
    if out.is_empty() {
        return Ok(());
    }
    let mut raw = vec![0_u8; out.len() * 4];
    buf.download_at(0, &mut raw)?;
    for (dst, chunk) in out.iter_mut().zip(raw.as_chunks::<4>().0) {
        *dst = f32::from_le_bytes(*chunk);
    }
    Ok(())
}

fn alloc_buf(dev: &Device, bytes: usize, total: &mut u64) -> Result<Buffer, Refusal> {
    let buf = dev.buffer(bytes.max(4))?;
    *total = total.saturating_add(buf.bytes() as u64);
    Ok(buf)
}

/// Loader options for [`NemoChonkMetalEngine`].
#[derive(Clone, Copy, Debug)]
pub struct NemoChonkMetalOpts {
    /// Maximum context length (tokens) allocated for Sparse MQA KV + DSA indexer caches.
    pub max_ctx: usize,
    /// Use on-the-fly MXFP8 (`qscale_weight`) quantization for eligible spine linears.
    pub use_mxfp8_spine: bool,
    /// Unified-memory budget in MiB for the bounded Metal MXFP4 Expert LRU cache
    /// (`0` = auto-size from `recommendedMaxWorkingSetSize` minus spine/state/headroom).
    pub expert_vram_mib: usize,
    /// Whether to load the optional Depth-3 MoE+SDSA MTP head (`mtp_layers.0`).
    pub load_mtp: bool,
}

impl Default for NemoChonkMetalOpts {
    fn default() -> Self {
        Self {
            max_ctx: 4096,
            use_mxfp8_spine: true,
            expert_vram_mib: 0,
            load_mtp: true,
        }
    }
}

enum MetalLinear {
    F32 {
        w: Buffer,
        rows: usize,
        cols: usize,
    },
    Bf16 {
        w: Buffer,
        rows: usize,
        cols: usize,
    },
    MxFp8 {
        w: Buffer,
        s: Buffer,
        rows: usize,
        cols: usize,
    },
}

impl MetalLinear {
    fn encode_gemv(
        &self,
        batch: &mut CommandBatch<'_>,
        pipes: &[Pipeline],
        x: &Buffer,
        y: &Buffer,
    ) -> Result<(), Refusal> {
        match self {
            Self::F32 { w, rows, cols } => {
                let params = pack_u32s(&[*rows as u32, *cols as u32]);
                batch.dispatch(&RawDispatch {
                    pipeline: &pipes[P_F32_GEMV],
                    grid: [*rows as u32, 1, 1],
                    block: [32, 1, 1],
                    args: &[
                        Arg::Buffer(w),
                        Arg::Buffer(x),
                        Arg::Buffer(y),
                        Arg::Bytes(&params),
                    ],
                    threadgroup_mem: &[],
                })
            }
            Self::Bf16 { w, rows, cols } => {
                let params = pack_u32s(&[*rows as u32, *cols as u32]);
                batch.dispatch(&RawDispatch {
                    pipeline: &pipes[P_BF16_GEMV],
                    grid: [*rows as u32, 1, 1],
                    block: [32, 1, 1],
                    args: &[
                        Arg::Buffer(w),
                        Arg::Buffer(x),
                        Arg::Buffer(y),
                        Arg::Bytes(&params),
                    ],
                    threadgroup_mem: &[],
                })
            }
            Self::MxFp8 { w, s, rows, cols } => {
                let params = pack_u32s(&[*rows as u32, *cols as u32]);
                batch.dispatch(&RawDispatch {
                    pipeline: &pipes[P_MXFP8_GEMV],
                    grid: [*rows as u32, 1, 1],
                    block: [32, 1, 1],
                    args: &[
                        Arg::Buffer(w),
                        Arg::Buffer(s),
                        Arg::Buffer(x),
                        Arg::Buffer(y),
                        Arg::Bytes(&params),
                    ],
                    threadgroup_mem: &[],
                })
            }
        }
    }
}

struct MetalWideConn {
    read_logit: Buffer,
    write_logit: Buffer,
    retention_logit: Buffer,
}

struct MetalGdp {
    wq: MetalLinear,
    wk: MetalLinear,
    wv: MetalLinear,
    wo_gate: MetalLinear,
    w_decay: MetalLinear,
    w_beta: MetalLinear,
    wo: MetalLinear,
    q_conv1d: Buffer,
    k_conv1d: Buffer,
    v_conv1d: Buffer,
    a_log: Buffer,
    dt_bias: Buffer,
    o_norm: Buffer,
}

struct MetalIndexer {
    q_input_norm_w: Buffer,
    q_input_norm_b: Buffer,
    wq_b: MetalLinear,
    wk: MetalLinear,
    weights_proj: MetalLinear,
    k_norm_w: Buffer,
    k_norm_b: Buffer,
}

struct MetalSparseMqa {
    wq: MetalLinear,
    wk: MetalLinear,
    wv: MetalLinear,
    wo: MetalLinear,
    indexer: Option<MetalIndexer>,
}

enum MetalMixer {
    Gdp(MetalGdp),
    SparseMqa(MetalSparseMqa),
}

struct MetalDenseMlp {
    w1: MetalLinear,
    w2: MetalLinear,
}

#[derive(Clone)]
enum MetalExpertSource {
    Archive {
        w1: TensorLoc,
        w1_s: TensorLoc,
        w2: TensorLoc,
        w2_s: TensorLoc,
    },
    InMem {
        w1: Vec<u8>,
        w1_s: Vec<u8>,
        w2: Vec<u8>,
        w2_s: Vec<u8>,
    },
}

struct MetalShortcutMoe {
    moe_table_id: usize,
    shortcut_read_logit: Option<Buffer>,
    shortcut_norm: Buffer,
    gate: MetalLinear,
    router_biases: Option<Vec<f32>>,
    down_proj: MetalLinear,
    latent_norm: Buffer,
    up_proj: MetalLinear,
    shared: MetalDenseMlp,
}

enum MetalFfn {
    None,
    Dense(MetalDenseMlp),
    ShortcutMoE(MetalShortcutMoe),
}

struct MetalBlock {
    spec: BlockSpec,
    attn_norm: Buffer,
    attn_conn: MetalWideConn,
    mixer: MetalMixer,
    ffn_norm: Option<Buffer>,
    ffn_conn: Option<MetalWideConn>,
    ffn: MetalFfn,
}

struct MetalMtp {
    norm_e: Buffer,
    norm_h: Buffer,
    eh_proj: MetalLinear,
    attn_norm: Buffer,
    attn: MetalSparseMqa,
    ffn_norm: Buffer,
    moe: MetalShortcutMoe,
    final_norm: Buffer,
}

enum MetalEmbedSource {
    Archive { loc: TensorLoc, row_bytes: usize },
    InMemF32(Vec<f32>),
}

struct MetalExpertSlot {
    w1: Buffer,
    w1_s: Buffer,
    w2: Buffer,
    w2_s: Buffer,
    key: Option<(usize, usize)>,
    last_used: u64,
}

struct MetalExpertLruCache {
    slots: Vec<MetalExpertSlot>,
    key_to_slot: HashMap<(usize, usize), usize>,
    tick: u64,
    host_scratches: Vec<Vec<u8>>,
    w1_bytes: usize,
    w1_s_bytes: usize,
    w2_bytes: usize,
    w2_s_bytes: usize,
    stats: ExpertCacheStats,
}

impl MetalExpertLruCache {
    fn new(
        dev: &Device,
        cfg: &NemoChonkConfig,
        capacity_slots: usize,
        total_bytes: &mut u64,
    ) -> Result<Self, Refusal> {
        let cap = capacity_slots.max(cfg.moe_top_k);
        let w1_bytes = cfg.moe_expert_hidden_dim * (cfg.moe_latent_dim / 2);
        let w1_s_bytes = cfg.moe_expert_hidden_dim * (cfg.moe_latent_dim / 32);
        let w2_bytes = cfg.moe_latent_dim * (cfg.moe_expert_hidden_dim / 2);
        let w2_s_bytes = cfg.moe_latent_dim * (cfg.moe_expert_hidden_dim / 32);

        let mut slots = Vec::with_capacity(cap);
        for _ in 0..cap {
            slots.push(MetalExpertSlot {
                w1: alloc_buf(dev, w1_bytes, total_bytes)?,
                w1_s: alloc_buf(dev, w1_s_bytes, total_bytes)?,
                w2: alloc_buf(dev, w2_bytes, total_bytes)?,
                w2_s: alloc_buf(dev, w2_s_bytes, total_bytes)?,
                key: None,
                last_used: 0,
            });
        }
        let packed = w1_bytes + w1_s_bytes + w2_bytes + w2_s_bytes;
        let host_scratches = (0..cfg.moe_top_k).map(|_| vec![0_u8; packed]).collect();
        Ok(Self {
            slots,
            key_to_slot: HashMap::with_capacity(cap),
            tick: 0,
            host_scratches,
            w1_bytes,
            w1_s_bytes,
            w2_bytes,
            w2_s_bytes,
            stats: ExpertCacheStats {
                capacity_slots: cap,
                resident_slots: 0,
                hits: 0,
                misses: 0,
                bytes_transferred: 0,
            },
        })
    }

    fn resolve_experts(
        &mut self,
        archive: Option<&NemoChonkArchive>,
        expert_sources: &[Vec<MetalExpertSource>],
        moe_table_id: usize,
        topk_ids: &[usize],
    ) -> Result<Vec<usize>, Refusal> {
        let next_tick = self.tick.wrapping_add(1);

        // Phase 1: Identify hits and misses without mutating any slot metadata
        // or LRU map yet.
        let mut reserved = vec![false; self.slots.len()];
        let mut slot_ids = vec![usize::MAX; topk_ids.len()];
        let mut hit_slots: Vec<usize> = Vec::with_capacity(topk_ids.len());
        let mut miss_positions: Vec<(usize, usize)> = Vec::new();
        for (k_pos, &eid) in topk_ids.iter().enumerate() {
            let key = (moe_table_id, eid);
            if let Some(&slot_idx) = self.key_to_slot.get(&key) {
                reserved[slot_idx] = true;
                hit_slots.push(slot_idx);
                slot_ids[k_pos] = slot_idx;
            } else {
                miss_positions.push((k_pos, eid));
            }
        }
        if miss_positions.is_empty() {
            self.tick = next_tick;
            for &slot_idx in &hit_slots {
                self.slots[slot_idx].last_used = next_tick;
            }
            self.stats.hits += hit_slots.len() as u64;
            return Ok(slot_ids);
        }

        let packed_bytes = self.w1_bytes + self.w1_s_bytes + self.w2_bytes + self.w2_s_bytes;
        let o1 = 0_usize;
        let o2 = self.w1_bytes;
        let o3 = o2 + self.w1_s_bytes;
        let o4 = o3 + self.w2_bytes;

        // Phase 2: Choose victim/free slots deterministically without mutating
        // `slots` or `key_to_slot` yet. Deduplicate identical miss IDs if any.
        let mut assigned_slots: Vec<(usize, usize)> = Vec::with_capacity(miss_positions.len());
        for &(k_pos, eid) in &miss_positions {
            if let Some(&(existing_slot, _)) = assigned_slots.iter().find(|&&(_, e)| e == eid) {
                slot_ids[k_pos] = existing_slot;
                continue;
            }
            let slot_idx = if let Some(free_idx) = self
                .slots
                .iter()
                .enumerate()
                .position(|(i, s)| !reserved[i] && s.key.is_none())
            {
                free_idx
            } else {
                let (victim_idx, _) = self
                    .slots
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| !reserved[i])
                    .min_by_key(|(_, s)| s.last_used)
                    .ok_or_else(|| shape("expert-lru", "no evictable Metal expert slot"))?;
                victim_idx
            };
            reserved[slot_idx] = true;
            slot_ids[k_pos] = slot_idx;
            assigned_slots.push((slot_idx, eid));
        }

        // Phase 3: Load all missed experts into disjoint host scratches before
        // touching any GPU buffer or cache mapping.
        let n_miss = assigned_slots.len();
        let table = expert_sources
            .get(moe_table_id)
            .ok_or_else(|| shape("expert-lru", "moe_table_id out of range"))?;
        let scratches = &mut self.host_scratches[..n_miss];
        let read_one = |dst: &mut [u8], eid: usize| -> Result<(), Refusal> {
            let src = table
                .get(eid)
                .ok_or_else(|| shape("expert-lru", "expert_id out of range"))?;
            match src {
                MetalExpertSource::Archive { w1, w1_s, w2, w2_s } => {
                    let arch = archive
                        .ok_or_else(|| shape("expert-lru", "missing archive for disk expert"))?;
                    arch.read_loc_into(w1, &mut dst[o1..o2])
                        .map_err(|e| shape("expert-pread", e))?;
                    arch.read_loc_into(w1_s, &mut dst[o2..o3])
                        .map_err(|e| shape("expert-pread", e))?;
                    arch.read_loc_into(w2, &mut dst[o3..o4])
                        .map_err(|e| shape("expert-pread", e))?;
                    arch.read_loc_into(w2_s, &mut dst[o4..packed_bytes])
                        .map_err(|e| shape("expert-pread", e))?;
                    Ok(())
                }
                MetalExpertSource::InMem { w1, w1_s, w2, w2_s } => {
                    dst[o1..o2].copy_from_slice(w1);
                    dst[o2..o3].copy_from_slice(w1_s);
                    dst[o3..o4].copy_from_slice(w2);
                    dst[o4..packed_bytes].copy_from_slice(w2_s);
                    Ok(())
                }
            }
        };

        if n_miss >= 2 && archive.is_some() {
            let mut results: Vec<Result<(), Refusal>> = Vec::with_capacity(n_miss);
            std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(n_miss);
                for (dst, &(_slot_idx, eid)) in scratches.iter_mut().zip(&assigned_slots) {
                    handles.push(s.spawn(move || read_one(dst, eid)));
                }
                for h in handles {
                    match h.join() {
                        Ok(r) => results.push(r),
                        Err(_) => {
                            results.push(Err(shape("expert-pread", "worker thread panicked")));
                        }
                    }
                }
            });
            for r in results {
                r?;
            }
        } else {
            for (dst, &(_slot_idx, eid)) in scratches.iter_mut().zip(&assigned_slots) {
                read_one(dst, eid)?;
            }
        }

        // Phase 4: Upload buffers; invalidate any touched victim slots if an upload fails.
        let mut touched_slots: Vec<usize> = Vec::with_capacity(n_miss);
        let upload_res: Result<(), Refusal> = (|| {
            for (stage_idx, &(slot_idx, _eid)) in assigned_slots.iter().enumerate() {
                let buf = &self.host_scratches[stage_idx];
                touched_slots.push(slot_idx);
                let slot = &self.slots[slot_idx];
                slot.w1.upload(&buf[o1..o2])?;
                slot.w1_s.upload(&buf[o2..o3])?;
                slot.w2.upload(&buf[o3..o4])?;
                slot.w2_s.upload(&buf[o4..packed_bytes])?;
            }
            Ok(())
        })();

        if let Err(err) = upload_res {
            for slot_idx in touched_slots {
                if let Some(old_key) = self.slots[slot_idx].key.take() {
                    self.key_to_slot.remove(&old_key);
                    self.stats.resident_slots = self.stats.resident_slots.saturating_sub(1);
                }
                self.slots[slot_idx].last_used = 0;
            }
            return Err(err);
        }

        // Phase 5: Commit metadata ONLY after all reads and uploads succeeded.
        self.tick = next_tick;
        for &slot_idx in &hit_slots {
            self.slots[slot_idx].last_used = next_tick;
        }
        self.stats.hits += hit_slots.len() as u64;
        for &(slot_idx, eid) in &assigned_slots {
            if let Some(old_key) = self.slots[slot_idx].key.take() {
                self.key_to_slot.remove(&old_key);
            } else {
                self.stats.resident_slots += 1;
            }
            let new_key = (moe_table_id, eid);
            self.slots[slot_idx].key = Some(new_key);
            self.slots[slot_idx].last_used = next_tick;
            self.key_to_slot.insert(new_key, slot_idx);
            self.stats.misses += 1;
            self.stats.bytes_transferred += packed_bytes as u64;
        }
        Ok(slot_ids)
    }
}

struct MetalGdpState {
    conv_buf: Buffer,
    ssm: Buffer,
}

struct MetalMqaCache {
    k: Buffer,
    v: Buffer,
    idx_k: Option<Buffer>,
}

/// Complete live Apple Silicon Metal 4 runtime for **`NemoChonk-Nano-95B-A7B`**.
pub struct NemoChonkMetalEngine {
    cfg: NemoChonkConfig,
    max_ctx: usize,
    dev: Device,
    used_bytes: u64,
    pipes: Vec<Pipeline>,
    archive: Option<NemoChonkArchive>,
    embed_src: MetalEmbedSource,
    blocks: Vec<MetalBlock>,
    readout_logit: Buffer,
    final_norm: Buffer,
    lm_head: MetalLinear,
    mtp: Option<MetalMtp>,
    expert_sources: Vec<Vec<MetalExpertSource>>,
    expert_cache: MetalExpertLruCache,

    pos: usize,
    mtp_pos: usize,
    mtp_valid_len: usize,
    gdp_states: Vec<MetalGdpState>,
    mqa_caches: Vec<MetalMqaCache>,
    mtp_mqa_cache: Option<MetalMqaCache>,

    // Reusable activation scratch buffers
    emb_buf: Buffer,
    streams_buf: Buffer,
    x_norm: Buffer,
    routed_norm: Buffer,
    mixer_out: Buffer,
    ffn_out: Buffer,
    routed_out: Buffer,
    shared_out: Buffer,
    hidden_out: Buffer,
    logits_out: Buffer,
    gdp_q_raw: Buffer,
    gdp_k_raw: Buffer,
    gdp_v_raw: Buffer,
    gdp_q: Buffer,
    gdp_k: Buffer,
    gdp_v: Buffer,
    gdp_gate: Buffer,
    gdp_decay: Buffer,
    gdp_beta: Buffer,
    gdp_core: Buffer,
    gdp_gated: Buffer,
    mqa_q: Buffer,
    mqa_k: Buffer,
    mqa_v: Buffer,
    mqa_attn: Buffer,
    idx_q_in: Buffer,
    idx_q: Buffer,
    idx_k_raw: Buffer,
    idx_k: Buffer,
    idx_w: Buffer,
    idx_scores: Buffer,
    idx_topk_ids: Buffer,
    mlp_h: Buffer,
    router_logits: Buffer,
    latent_in: Buffer,
    latent_acc: Buffer,
    latent_normed: Buffer,
    exp_h: Buffer,
    mtp_ne: Buffer,
    mtp_nh: Buffer,
    mtp_eh: Buffer,
    mtp_res: Buffer,
    mtp_hidden: Buffer,

    // Host staging vectors
    host_emb_bf16: Vec<u8>,
    host_emb_f32: Vec<f32>,
    host_router_logits: Vec<f32>,
    host_idx_scores: Vec<f32>,
    host_topk_ids: Vec<u32>,
}

impl fmt::Debug for NemoChonkMetalEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NemoChonkMetalEngine")
            .field("dim", &self.cfg.dim)
            .field("blocks", &self.cfg.blocks.len())
            .field("pos", &self.pos)
            .field("max_ctx", &self.max_ctx)
            .field("used_bytes", &self.used_bytes)
            .field("expert_cache", &self.expert_cache.stats)
            .finish_non_exhaustive()
    }
}

fn compile_pipes(dev: &Device) -> Result<Vec<Pipeline>, Refusal> {
    let lib = dev.library(msl::SOURCE, (3, 2))?;
    let mut pipes = Vec::with_capacity(msl::ENTRIES.len());
    for &name in msl::ENTRIES {
        pipes.push(lib.raw_pipeline(name)?);
    }
    Ok(pipes)
}

impl NemoChonkMetalEngine {
    /// Validated model hyperparameters.
    #[must_use]
    pub const fn cfg(&self) -> &NemoChonkConfig {
        &self.cfg
    }

    /// Allocated maximum context capacity.
    #[must_use]
    pub const fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    /// Current token position in the KV / GDP recurrent state.
    #[must_use]
    pub const fn pos(&self) -> usize {
        self.pos
    }

    /// Current valid MTP KV position.
    #[must_use]
    pub const fn mtp_pos(&self) -> usize {
        self.mtp_pos
    }

    /// Snapshot of the bounded unified-memory Expert LRU cache telemetry.
    #[must_use]
    pub const fn expert_cache_stats(&self) -> ExpertCacheStats {
        self.expert_cache.stats
    }

    /// Whether the Depth-3 MoE+SDSA MTP drafter head is loaded.
    #[must_use]
    pub const fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// Total unified-memory GPU buffer bytes allocated.
    #[must_use]
    pub const fn used_vram_bytes(&self) -> u64 {
        self.used_bytes
    }

    /// Build a live Metal engine directly from an in-memory [`RefModel`] for
    /// exact CPU-vs-Metal numerical parity verification across all 20 kernels.
    pub fn from_ref_model(dev: Device, model: &RefModel, max_ctx: usize) -> Result<Self, Refusal> {
        if max_ctx == 0 || max_ctx > model.cfg.max_position_embeddings {
            return Err(shape(
                "nemochonk-ctx",
                format!(
                    "max_ctx {max_ctx} out of range 1..={}",
                    model.cfg.max_position_embeddings
                ),
            ));
        }
        model.validate().map_err(|e| shape("nemochonk-ref", e))?;
        let cfg = model.cfg.clone();
        let pipes = compile_pipes(&dev)?;
        let mut total = 0_u64;

        let upload_lin = |lin: &RefLinear, total: &mut u64| -> Result<MetalLinear, Refusal> {
            match lin {
                RefLinear::F32 { rows, cols, data } => Ok(MetalLinear::F32 {
                    w: upload_f32s(&dev, data, total)?,
                    rows: *rows,
                    cols: *cols,
                }),
                RefLinear::MxFp4 { .. } => {
                    Err(shape("nemochonk-ref", "unexpected MXFP4 in spine linear"))
                }
            }
        };

        let readout_logit = upload_f32s(&dev, &model.readout_logit, &mut total)?;
        let final_norm = upload_f32s(&dev, &model.final_norm, &mut total)?;
        let lm_head = upload_lin(&model.lm_head, &mut total)?;

        let mut expert_sources: Vec<Vec<MetalExpertSource>> = Vec::new();
        let build_mqa =
            |m: &RefSparseMqaWeights, total: &mut u64| -> Result<MetalSparseMqa, Refusal> {
                let indexer = match &m.indexer {
                    Some(ix) => Some(MetalIndexer {
                        q_input_norm_w: upload_f32s(&dev, &ix.q_input_norm_w, total)?,
                        q_input_norm_b: upload_f32s(&dev, &ix.q_input_norm_b, total)?,
                        wq_b: upload_lin(&ix.wq_b, total)?,
                        wk: upload_lin(&ix.wk, total)?,
                        weights_proj: upload_lin(&ix.weights_proj, total)?,
                        k_norm_w: upload_f32s(&dev, &ix.k_norm_w, total)?,
                        k_norm_b: upload_f32s(&dev, &ix.k_norm_b, total)?,
                    }),
                    None => None,
                };
                Ok(MetalSparseMqa {
                    wq: upload_lin(&m.wq, total)?,
                    wk: upload_lin(&m.wk, total)?,
                    wv: upload_lin(&m.wv, total)?,
                    wo: upload_lin(&m.wo, total)?,
                    indexer,
                })
            };

        let build_moe = |moe: &RefShortcutMoe,
                         expert_sources: &mut Vec<Vec<MetalExpertSource>>,
                         total: &mut u64|
         -> Result<MetalShortcutMoe, Refusal> {
            let tid = expert_sources.len();
            let mut exps = Vec::with_capacity(moe.experts.len());
            for e in &moe.experts {
                let (w1, w1_s) = match &e.w1 {
                    RefLinear::MxFp4 { weight, scale, .. } => (weight.clone(), scale.clone()),
                    RefLinear::F32 { .. } => {
                        return Err(shape("nemochonk-ref", "routed expert must be MXFP4"));
                    }
                };
                let (w2, w2_s) = match &e.w2 {
                    RefLinear::MxFp4 { weight, scale, .. } => (weight.clone(), scale.clone()),
                    RefLinear::F32 { .. } => {
                        return Err(shape("nemochonk-ref", "routed expert must be MXFP4"));
                    }
                };
                exps.push(MetalExpertSource::InMem { w1, w1_s, w2, w2_s });
            }
            expert_sources.push(exps);
            Ok(MetalShortcutMoe {
                moe_table_id: tid,
                shortcut_read_logit: match &moe.shortcut_read_logit {
                    Some(v) => Some(upload_f32s(&dev, v, total)?),
                    None => None,
                },
                shortcut_norm: upload_f32s(&dev, &moe.shortcut_norm, total)?,
                gate: upload_lin(&moe.gate, total)?,
                router_biases: moe.router_biases.clone(),
                down_proj: upload_lin(&moe.down_proj, total)?,
                latent_norm: upload_f32s(&dev, &moe.latent_norm, total)?,
                up_proj: upload_lin(&moe.up_proj, total)?,
                shared: MetalDenseMlp {
                    w1: upload_lin(&moe.shared.w1, total)?,
                    w2: upload_lin(&moe.shared.w2, total)?,
                },
            })
        };

        let mut blocks = Vec::with_capacity(model.blocks.len());
        for blk in &model.blocks {
            let mixer = match &blk.mixer {
                RefMixer::Gdp(g) => MetalMixer::Gdp(MetalGdp {
                    wq: upload_lin(&g.wq, &mut total)?,
                    wk: upload_lin(&g.wk, &mut total)?,
                    wv: upload_lin(&g.wv, &mut total)?,
                    wo_gate: upload_lin(&g.wo_gate, &mut total)?,
                    w_decay: upload_lin(&g.w_decay, &mut total)?,
                    w_beta: upload_lin(&g.w_beta, &mut total)?,
                    wo: upload_lin(&g.wo, &mut total)?,
                    q_conv1d: upload_f32s(&dev, &g.q_conv1d, &mut total)?,
                    k_conv1d: upload_f32s(&dev, &g.k_conv1d, &mut total)?,
                    v_conv1d: upload_f32s(&dev, &g.v_conv1d, &mut total)?,
                    a_log: upload_f32s(&dev, &g.a_log, &mut total)?,
                    dt_bias: upload_f32s(&dev, &g.dt_bias, &mut total)?,
                    o_norm: upload_f32s(&dev, &g.o_norm, &mut total)?,
                }),
                RefMixer::SparseMqa(m) => MetalMixer::SparseMqa(build_mqa(m, &mut total)?),
            };
            let ffn = match &blk.ffn {
                RefFfn::None => MetalFfn::None,
                RefFfn::Dense(d) => MetalFfn::Dense(MetalDenseMlp {
                    w1: upload_lin(&d.w1, &mut total)?,
                    w2: upload_lin(&d.w2, &mut total)?,
                }),
                RefFfn::ShortcutMoE(m) => {
                    MetalFfn::ShortcutMoE(build_moe(m, &mut expert_sources, &mut total)?)
                }
            };
            blocks.push(MetalBlock {
                spec: blk.spec,
                attn_norm: upload_f32s(&dev, &blk.attn_norm, &mut total)?,
                attn_conn: MetalWideConn {
                    read_logit: upload_f32s(&dev, &blk.attn_conn.read_logit, &mut total)?,
                    write_logit: upload_f32s(&dev, &blk.attn_conn.write_logit, &mut total)?,
                    retention_logit: upload_f32s(&dev, &blk.attn_conn.retention_logit, &mut total)?,
                },
                mixer,
                ffn_norm: match &blk.ffn_norm {
                    Some(v) => Some(upload_f32s(&dev, v, &mut total)?),
                    None => None,
                },
                ffn_conn: match &blk.ffn_conn {
                    Some(c) => Some(MetalWideConn {
                        read_logit: upload_f32s(&dev, &c.read_logit, &mut total)?,
                        write_logit: upload_f32s(&dev, &c.write_logit, &mut total)?,
                        retention_logit: upload_f32s(&dev, &c.retention_logit, &mut total)?,
                    }),
                    None => None,
                },
                ffn,
            });
        }

        let mtp = match &model.mtp {
            Some(m) => Some(MetalMtp {
                norm_e: upload_f32s(&dev, &m.norm_e, &mut total)?,
                norm_h: upload_f32s(&dev, &m.norm_h, &mut total)?,
                eh_proj: upload_lin(&m.eh_proj, &mut total)?,
                attn_norm: upload_f32s(&dev, &m.attn_norm, &mut total)?,
                attn: build_mqa(&m.attn, &mut total)?,
                ffn_norm: upload_f32s(&dev, &m.ffn_norm, &mut total)?,
                moe: build_moe(&m.moe, &mut expert_sources, &mut total)?,
                final_norm: upload_f32s(&dev, &m.final_norm, &mut total)?,
            }),
            None => None,
        };

        let lru_cap = (cfg.moe_top_k * 2).max(4);
        let expert_cache = MetalExpertLruCache::new(&dev, &cfg, lru_cap, &mut total)?;

        Self::finish_init(
            cfg,
            max_ctx,
            dev,
            total,
            pipes,
            None,
            MetalEmbedSource::InMemF32(model.tok_embeddings.clone()),
            blocks,
            readout_logit,
            final_norm,
            lm_head,
            mtp,
            expert_sources,
            expert_cache,
        )
    }

    /// Load a real `NemoChonk` safetensors directory (`params.json` +
    /// `consolidated.safetensors.index.json` + shards) onto Apple Silicon Metal 4.
    pub fn load_dir(dev: Device, dir: &Path, opts: NemoChonkMetalOpts) -> Result<Self, Refusal> {
        let archive = NemoChonkArchive::open(dir).map_err(|e| shape("nemochonk-open", e))?;
        let cfg = archive.cfg.clone();
        if opts.max_ctx == 0 || opts.max_ctx > cfg.max_position_embeddings {
            return Err(shape(
                "nemochonk-ctx",
                format!(
                    "max_ctx {} out of range 1..={}",
                    opts.max_ctx, cfg.max_position_embeddings
                ),
            ));
        }
        archive
            .validate_checkpoint_tensors(opts.load_mtp)
            .map_err(|e| shape("nemochonk-load", e))?;
        let pipes = compile_pipes(&dev)?;
        let mut total = 0_u64;

        let embed_loc = archive
            .require(
                "tok_embeddings.weight",
                TensorDtype::Bf16,
                &[cfg.vocab_size, cfg.dim],
            )
            .map_err(|e| shape("nemochonk-load", e))?
            .clone();

        let read_f32 = |name: &str, sh: &[usize], total: &mut u64| -> Result<Buffer, Refusal> {
            let vals = archive
                .read_f32_vec(name, sh)
                .map_err(|e| shape("nemochonk-load", e))?;
            upload_f32s(&dev, &vals, total)
        };

        enum LoadLinJob {
            Bf16 {
                w_name: String,
                rows: usize,
                cols: usize,
            },
            MxFp8 {
                w_name: String,
                s_name: String,
                rows: usize,
                cols: usize,
            },
        }
        let mut lin_jobs: Vec<LoadLinJob> = Vec::new();
        let mut queue_lin =
            |prefix: &str, rows: usize, cols: usize, allow_mxfp8: bool| -> Result<usize, Refusal> {
                let w_name = format!("{prefix}.weight");
                let s_name = format!("{prefix}.qscale_weight");
                let _ = archive
                    .require(&w_name, TensorDtype::Bf16, &[rows, cols])
                    .map_err(|e| shape("nemochonk-load", e))?;
                let id = lin_jobs.len();
                if opts.use_mxfp8_spine
                    && allow_mxfp8
                    && cols.is_multiple_of(32)
                    && archive.get(&s_name).is_some()
                {
                    let _ = archive
                        .require(&s_name, TensorDtype::F32, &[rows, cols / 32])
                        .map_err(|e| shape("nemochonk-load", e))?;
                    lin_jobs.push(LoadLinJob::MxFp8 {
                        w_name,
                        s_name,
                        rows,
                        cols,
                    });
                } else {
                    lin_jobs.push(LoadLinJob::Bf16 { w_name, rows, cols });
                }
                Ok(id)
            };

        let readout_logit = read_f32(
            "wide_residual_readout.read_logit",
            &[cfg.num_residual_streams],
            &mut total,
        )?;
        let final_norm = read_f32("norm.weight", &[cfg.dim], &mut total)?;
        let lm_head_idx = queue_lin("output", cfg.vocab_size, cfg.dim, false)?;

        let collect_experts = |prefix: &str| -> Result<Vec<MetalExpertSource>, Refusal> {
            let w1_s = [cfg.moe_expert_hidden_dim, cfg.moe_latent_dim / 2];
            let w1_ss = [cfg.moe_expert_hidden_dim, cfg.moe_latent_dim / 32];
            let w2_s = [cfg.moe_latent_dim, cfg.moe_expert_hidden_dim / 2];
            let w2_ss = [cfg.moe_latent_dim, cfg.moe_expert_hidden_dim / 32];
            let mut out = Vec::with_capacity(cfg.moe_num_experts);
            for e in 0..cfg.moe_num_experts {
                let w1 = archive
                    .require(
                        &format!("{prefix}.experts.{e}.w1.weight"),
                        TensorDtype::U8,
                        &w1_s,
                    )
                    .map_err(|err| shape("nemochonk-expert", err))?
                    .clone();
                let w1s = archive
                    .require(
                        &format!("{prefix}.experts.{e}.w1.weight_scale"),
                        TensorDtype::U8,
                        &w1_ss,
                    )
                    .map_err(|err| shape("nemochonk-expert", err))?
                    .clone();
                let w2 = archive
                    .require(
                        &format!("{prefix}.experts.{e}.w2.weight"),
                        TensorDtype::U8,
                        &w2_s,
                    )
                    .map_err(|err| shape("nemochonk-expert", err))?
                    .clone();
                let w2s = archive
                    .require(
                        &format!("{prefix}.experts.{e}.w2.weight_scale"),
                        TensorDtype::U8,
                        &w2_ss,
                    )
                    .map_err(|err| shape("nemochonk-expert", err))?
                    .clone();
                out.push(MetalExpertSource::Archive {
                    w1,
                    w1_s: w1s,
                    w2,
                    w2_s: w2s,
                });
            }
            Ok(out)
        };

        struct PGdp {
            wq: usize,
            wk: usize,
            wv: usize,
            wo_gate: usize,
            w_decay: usize,
            w_beta: usize,
            wo: usize,
            q_conv1d: Buffer,
            k_conv1d: Buffer,
            v_conv1d: Buffer,
            a_log: Buffer,
            dt_bias: Buffer,
            o_norm: Buffer,
        }
        struct PIdx {
            qin_w: Buffer,
            qin_b: Buffer,
            wq_b: usize,
            wk: usize,
            wp: usize,
            kn_w: Buffer,
            kn_b: Buffer,
        }
        struct PMqa {
            wq: usize,
            wk: usize,
            wv: usize,
            wo: usize,
            idx: Option<PIdx>,
        }
        enum PMixer {
            Gdp(PGdp),
            Mqa(PMqa),
        }
        struct PMoe {
            moe_table_id: usize,
            s_rl: Option<Buffer>,
            s_norm: Buffer,
            gate: usize,
            biases: Option<Vec<f32>>,
            down: usize,
            l_norm: Buffer,
            up: usize,
            sh_w1: usize,
            sh_w2: usize,
        }
        enum PFfn {
            None,
            Dense(usize, usize),
            Moe(PMoe),
        }
        struct PBlock {
            spec: BlockSpec,
            attn_norm: Buffer,
            attn_conn: MetalWideConn,
            mixer: PMixer,
            ffn_norm: Option<Buffer>,
            ffn_conn: Option<MetalWideConn>,
            ffn: PFfn,
        }

        let mut expert_sources: Vec<Vec<MetalExpertSource>> = Vec::new();
        let mut pblocks: Vec<PBlock> = Vec::with_capacity(cfg.blocks.len());
        let ns = cfg.num_residual_streams;

        for &spec in &cfg.blocks {
            let msub = spec.mixer_sublayer;
            let attn_norm = read_f32(
                &format!("layers.{msub}.attention_norm.weight"),
                &[cfg.dim],
                &mut total,
            )?;
            let attn_conn = MetalWideConn {
                read_logit: read_f32(
                    &format!("layers.{msub}.attention_connection.reader.read_logit"),
                    &[ns],
                    &mut total,
                )?,
                write_logit: read_f32(
                    &format!("layers.{msub}.attention_connection.writer.write_logit"),
                    &[ns],
                    &mut total,
                )?,
                retention_logit: read_f32(
                    &format!("layers.{msub}.attention_connection.writer.discount.retention_logit"),
                    &[ns],
                    &mut total,
                )?,
            };
            let mixer = match spec.mixer {
                MixerKind::Gdp => PMixer::Gdp(PGdp {
                    wq: queue_lin(
                        &format!("layers.{msub}.attention.wq"),
                        cfg.gdp_q_dim(),
                        cfg.dim,
                        true,
                    )?,
                    wk: queue_lin(
                        &format!("layers.{msub}.attention.wk"),
                        cfg.gdp_k_dim(),
                        cfg.dim,
                        true,
                    )?,
                    wv: queue_lin(
                        &format!("layers.{msub}.attention.wv"),
                        cfg.gdp_v_dim(),
                        cfg.dim,
                        true,
                    )?,
                    wo_gate: queue_lin(
                        &format!("layers.{msub}.attention.wo_gate"),
                        cfg.gdp_o_dim(),
                        cfg.dim,
                        true,
                    )?,
                    w_decay: queue_lin(
                        &format!("layers.{msub}.attention.w_decay"),
                        cfg.gdp_n_v_heads,
                        cfg.dim,
                        false,
                    )?,
                    w_beta: queue_lin(
                        &format!("layers.{msub}.attention.w_beta"),
                        cfg.gdp_n_v_heads * cfg.gdp_num_householder,
                        cfg.dim,
                        false,
                    )?,
                    wo: queue_lin(
                        &format!("layers.{msub}.attention.wo"),
                        cfg.dim,
                        cfg.gdp_o_dim(),
                        true,
                    )?,
                    q_conv1d: read_f32(
                        &format!("layers.{msub}.attention.q_conv1d.weight"),
                        &[cfg.gdp_q_dim(), cfg.gdp_conv_kernel],
                        &mut total,
                    )?,
                    k_conv1d: read_f32(
                        &format!("layers.{msub}.attention.k_conv1d.weight"),
                        &[cfg.gdp_k_dim(), cfg.gdp_conv_kernel],
                        &mut total,
                    )?,
                    v_conv1d: read_f32(
                        &format!("layers.{msub}.attention.v_conv1d.weight"),
                        &[cfg.gdp_v_dim(), cfg.gdp_conv_kernel],
                        &mut total,
                    )?,
                    a_log: read_f32(
                        &format!("layers.{msub}.attention.decay.A_log"),
                        &[cfg.gdp_n_v_heads],
                        &mut total,
                    )?,
                    dt_bias: read_f32(
                        &format!("layers.{msub}.attention.decay.dt_bias"),
                        &[cfg.gdp_n_v_heads],
                        &mut total,
                    )?,
                    o_norm: read_f32(
                        &format!("layers.{msub}.attention.o_norm.weight"),
                        &[cfg.gdp_o_dim()],
                        &mut total,
                    )?,
                }),
                MixerKind::SparseMqa => {
                    let idx = if spec.has_indexer {
                        Some(PIdx {
                            qin_w: read_f32(
                                &format!("layers.{msub}.attention.indexer.q_input_norm.weight"),
                                &[cfg.dim],
                                &mut total,
                            )?,
                            qin_b: read_f32(
                                &format!("layers.{msub}.attention.indexer.q_input_norm.bias"),
                                &[cfg.dim],
                                &mut total,
                            )?,
                            wq_b: queue_lin(
                                &format!("layers.{msub}.attention.indexer.wq_b"),
                                cfg.dsa_n_heads * cfg.dsa_head_dim,
                                cfg.dim,
                                true,
                            )?,
                            wk: queue_lin(
                                &format!("layers.{msub}.attention.indexer.wk"),
                                cfg.dsa_head_dim,
                                cfg.dim,
                                false,
                            )?,
                            wp: queue_lin(
                                &format!("layers.{msub}.attention.indexer.weights_proj"),
                                cfg.dsa_n_heads,
                                cfg.dim,
                                false,
                            )?,
                            kn_w: read_f32(
                                &format!("layers.{msub}.attention.indexer.k_norm.weight"),
                                &[cfg.dsa_head_dim],
                                &mut total,
                            )?,
                            kn_b: read_f32(
                                &format!("layers.{msub}.attention.indexer.k_norm.bias"),
                                &[cfg.dsa_head_dim],
                                &mut total,
                            )?,
                        })
                    } else {
                        None
                    };
                    PMixer::Mqa(PMqa {
                        wq: queue_lin(
                            &format!("layers.{msub}.attention.wq"),
                            cfg.n_heads * cfg.head_dim,
                            cfg.dim,
                            true,
                        )?,
                        wk: queue_lin(
                            &format!("layers.{msub}.attention.wk"),
                            cfg.head_dim,
                            cfg.dim,
                            true,
                        )?,
                        wv: queue_lin(
                            &format!("layers.{msub}.attention.wv"),
                            cfg.head_dim,
                            cfg.dim,
                            true,
                        )?,
                        wo: queue_lin(
                            &format!("layers.{msub}.attention.wo"),
                            cfg.dim,
                            cfg.n_heads * cfg.head_dim,
                            true,
                        )?,
                        idx,
                    })
                }
            };

            let (ffn_norm, ffn_conn, ffn) = match spec.ffn {
                FfnKind::None => (None, None, PFfn::None),
                FfnKind::Dense => {
                    let fsub = spec
                        .ffn_tensor_sublayer()
                        .ok_or_else(|| shape("nemochonk-load", "missing dense ffn_sublayer"))?;
                    let fn_ = read_f32(
                        &format!("layers.{fsub}.ffn_norm.weight"),
                        &[cfg.dim],
                        &mut total,
                    )?;
                    let fc = MetalWideConn {
                        read_logit: read_f32(
                            &format!("layers.{fsub}.ffn_connection.reader.read_logit"),
                            &[ns],
                            &mut total,
                        )?,
                        write_logit: read_f32(
                            &format!("layers.{fsub}.ffn_connection.writer.write_logit"),
                            &[ns],
                            &mut total,
                        )?,
                        retention_logit: read_f32(
                            &format!(
                                "layers.{fsub}.ffn_connection.writer.discount.retention_logit"
                            ),
                            &[ns],
                            &mut total,
                        )?,
                    };
                    let w1 = queue_lin(
                        &format!("layers.{fsub}.ffn.ffn.w1"),
                        cfg.hidden_dim,
                        cfg.dim,
                        true,
                    )?;
                    let w2 = queue_lin(
                        &format!("layers.{fsub}.ffn.ffn.w2"),
                        cfg.dim,
                        cfg.hidden_dim,
                        true,
                    )?;
                    (Some(fn_), Some(fc), PFfn::Dense(w1, w2))
                }
                FfnKind::ShortcutMoE => {
                    let fsub = spec
                        .ffn_tensor_sublayer()
                        .ok_or_else(|| shape("nemochonk-load", "missing moe ffn_sublayer"))?;
                    let fn_ = read_f32(
                        &format!("layers.{fsub}.ffn_norm.weight"),
                        &[cfg.dim],
                        &mut total,
                    )?;
                    let fc = MetalWideConn {
                        read_logit: read_f32(
                            &format!("layers.{fsub}.ffn_connection.reader.read_logit"),
                            &[ns],
                            &mut total,
                        )?,
                        write_logit: read_f32(
                            &format!("layers.{fsub}.ffn_connection.writer.write_logit"),
                            &[ns],
                            &mut total,
                        )?,
                        retention_logit: read_f32(
                            &format!(
                                "layers.{fsub}.ffn_connection.writer.discount.retention_logit"
                            ),
                            &[ns],
                            &mut total,
                        )?,
                    };
                    let tid = expert_sources.len();
                    expert_sources.push(collect_experts(&format!("layers.{fsub}"))?);
                    let biases = if cfg.use_load_balancing_bias {
                        Some(
                            archive
                                .read_f32_vec(
                                    &format!("layers.{fsub}.router_biases"),
                                    &[cfg.moe_num_experts],
                                )
                                .map_err(|e| shape("nemochonk-load", e))?,
                        )
                    } else {
                        None
                    };
                    let sh_h = cfg.moe_expert_hidden_dim * cfg.moe_num_shared_experts;
                    let pmoe = PMoe {
                        moe_table_id: tid,
                        s_rl: Some(read_f32(
                            &format!("layers.{fsub}.shortcut_moe_reader.read_logit"),
                            &[ns],
                            &mut total,
                        )?),
                        s_norm: read_f32(
                            &format!("layers.{fsub}.shortcut_moe_pre_norm.weight"),
                            &[cfg.dim],
                            &mut total,
                        )?,
                        gate: queue_lin(
                            &format!("layers.{fsub}.gate"),
                            cfg.moe_num_experts,
                            cfg.dim,
                            false,
                        )?,
                        biases,
                        down: queue_lin(
                            &format!("layers.{fsub}.routed_expert_down_proj"),
                            cfg.moe_latent_dim,
                            cfg.dim,
                            false,
                        )?,
                        l_norm: read_f32(
                            &format!("layers.{fsub}.routed_expert_norm.weight"),
                            &[cfg.moe_latent_dim],
                            &mut total,
                        )?,
                        up: queue_lin(
                            &format!("layers.{fsub}.routed_expert_up_proj"),
                            cfg.dim,
                            cfg.moe_latent_dim,
                            false,
                        )?,
                        sh_w1: queue_lin(
                            &format!("layers.{fsub}.shared_experts.w1"),
                            sh_h,
                            cfg.dim,
                            true,
                        )?,
                        sh_w2: queue_lin(
                            &format!("layers.{fsub}.shared_experts.w2"),
                            cfg.dim,
                            sh_h,
                            true,
                        )?,
                    };
                    (Some(fn_), Some(fc), PFfn::Moe(pmoe))
                }
            };

            pblocks.push(PBlock {
                spec,
                attn_norm,
                attn_conn,
                mixer,
                ffn_norm,
                ffn_conn,
                ffn,
            });
        }

        let planned_mtp = if opts.load_mtp
            && cfg.mtp_n_layers > 0
            && archive.get("mtp_linear.weight").is_some()
        {
            let tid = expert_sources.len();
            expert_sources.push(collect_experts("mtp_layers.0")?);
            let biases = if cfg.use_load_balancing_bias {
                Some(
                    archive
                        .read_f32_vec("mtp_layers.0.router_biases", &[cfg.moe_num_experts])
                        .map_err(|e| shape("nemochonk-load", e))?,
                )
            } else {
                None
            };
            let sh_h = cfg.moe_expert_hidden_dim * cfg.moe_num_shared_experts;
            Some((
                read_f32("mtp_norm_e.weight", &[cfg.dim], &mut total)?,
                read_f32("mtp_norm_h.weight", &[cfg.dim], &mut total)?,
                queue_lin("mtp_linear", cfg.dim, cfg.dim * 2, true)?,
                read_f32("mtp_layers.0.attention_norm.weight", &[cfg.dim], &mut total)?,
                PMqa {
                    wq: queue_lin(
                        "mtp_layers.0.attention.wq",
                        cfg.n_heads * cfg.head_dim,
                        cfg.dim,
                        true,
                    )?,
                    wk: queue_lin("mtp_layers.0.attention.wk", cfg.head_dim, cfg.dim, true)?,
                    wv: queue_lin("mtp_layers.0.attention.wv", cfg.head_dim, cfg.dim, true)?,
                    wo: queue_lin(
                        "mtp_layers.0.attention.wo",
                        cfg.dim,
                        cfg.n_heads * cfg.head_dim,
                        true,
                    )?,
                    idx: Some(PIdx {
                        qin_w: read_f32(
                            "mtp_layers.0.attention.indexer.q_input_norm.weight",
                            &[cfg.dim],
                            &mut total,
                        )?,
                        qin_b: read_f32(
                            "mtp_layers.0.attention.indexer.q_input_norm.bias",
                            &[cfg.dim],
                            &mut total,
                        )?,
                        wq_b: queue_lin(
                            "mtp_layers.0.attention.indexer.wq_b",
                            cfg.dsa_n_heads * cfg.dsa_head_dim,
                            cfg.dim,
                            true,
                        )?,
                        wk: queue_lin(
                            "mtp_layers.0.attention.indexer.wk",
                            cfg.dsa_head_dim,
                            cfg.dim,
                            false,
                        )?,
                        wp: queue_lin(
                            "mtp_layers.0.attention.indexer.weights_proj",
                            cfg.dsa_n_heads,
                            cfg.dim,
                            false,
                        )?,
                        kn_w: read_f32(
                            "mtp_layers.0.attention.indexer.k_norm.weight",
                            &[cfg.dsa_head_dim],
                            &mut total,
                        )?,
                        kn_b: read_f32(
                            "mtp_layers.0.attention.indexer.k_norm.bias",
                            &[cfg.dsa_head_dim],
                            &mut total,
                        )?,
                    }),
                },
                read_f32("mtp_layers.0.ffn_norm.weight", &[cfg.dim], &mut total)?,
                PMoe {
                    moe_table_id: tid,
                    s_rl: None,
                    s_norm: read_f32(
                        "mtp_layers.0.shortcut_moe_pre_norm.weight",
                        &[cfg.dim],
                        &mut total,
                    )?,
                    gate: queue_lin("mtp_layers.0.gate", cfg.moe_num_experts, cfg.dim, false)?,
                    biases,
                    down: queue_lin(
                        "mtp_layers.0.routed_expert_down_proj",
                        cfg.moe_latent_dim,
                        cfg.dim,
                        false,
                    )?,
                    l_norm: read_f32(
                        "mtp_layers.0.routed_expert_norm.weight",
                        &[cfg.moe_latent_dim],
                        &mut total,
                    )?,
                    up: queue_lin(
                        "mtp_layers.0.routed_expert_up_proj",
                        cfg.dim,
                        cfg.moe_latent_dim,
                        false,
                    )?,
                    sh_w1: queue_lin("mtp_layers.0.shared_experts.w1", sh_h, cfg.dim, true)?,
                    sh_w2: queue_lin("mtp_layers.0.shared_experts.w2", cfg.dim, sh_h, true)?,
                },
                read_f32("mtp_norm.weight", &[cfg.dim], &mut total)?,
            ))
        } else {
            None
        };

        // Parallel CPU BF16 read & MXFP8 quantization in bounded chunks of 8..16!
        enum ReadyLin {
            Bf16 {
                bytes: Vec<u8>,
                rows: usize,
                cols: usize,
            },
            MxFp8 {
                qw: Vec<u8>,
                qs: Vec<u8>,
                rows: usize,
                cols: usize,
            },
        }
        let chunk_sz = std::thread::available_parallelism().map_or(8, |n| n.get().clamp(4, 16));
        let arch_ref = &archive;
        let mut loaded_lins: Vec<Option<MetalLinear>> = Vec::with_capacity(lin_jobs.len());
        for chunk in lin_jobs.chunks(chunk_sz) {
            let mut prepared: Vec<Result<ReadyLin, Refusal>> = Vec::with_capacity(chunk.len());
            std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(chunk.len());
                for job in chunk {
                    handles.push(s.spawn(move || -> Result<ReadyLin, Refusal> {
                        match job {
                            LoadLinJob::Bf16 { w_name, rows, cols } => {
                                let bytes = arch_ref
                                    .read_bytes(w_name)
                                    .map_err(|e| shape("nemochonk-load", e))?;
                                Ok(ReadyLin::Bf16 {
                                    bytes,
                                    rows: *rows,
                                    cols: *cols,
                                })
                            }
                            LoadLinJob::MxFp8 {
                                w_name,
                                s_name,
                                rows,
                                cols,
                            } => {
                                let wb = arch_ref
                                    .read_bytes(w_name)
                                    .map_err(|e| shape("nemochonk-load", e))?;
                                let sb = arch_ref
                                    .read_bytes(s_name)
                                    .map_err(|e| shape("nemochonk-load", e))?;
                                let (qw, qs) =
                                    quantize_bf16_to_mxfp8_with_qscale(&wb, &sb, *rows, *cols)
                                        .map_err(|e| shape("nemochonk-mxfp8", e))?;
                                Ok(ReadyLin::MxFp8 {
                                    qw,
                                    qs,
                                    rows: *rows,
                                    cols: *cols,
                                })
                            }
                        }
                    }));
                }
                for h in handles {
                    match h.join() {
                        Ok(r) => prepared.push(r),
                        Err(_) => {
                            prepared.push(Err(shape("nemochonk-load", "loader worker panicked")));
                        }
                    }
                }
            });
            for item in prepared {
                let lin = match item? {
                    ReadyLin::Bf16 { bytes, rows, cols } => MetalLinear::Bf16 {
                        w: upload_bytes(&dev, &bytes, &mut total)?,
                        rows,
                        cols,
                    },
                    ReadyLin::MxFp8 { qw, qs, rows, cols } => MetalLinear::MxFp8 {
                        w: upload_bytes(&dev, &qw, &mut total)?,
                        s: upload_bytes(&dev, &qs, &mut total)?,
                        rows,
                        cols,
                    },
                };
                loaded_lins.push(Some(lin));
            }
        }

        let mut take_lin = |idx: usize| -> Result<MetalLinear, Refusal> {
            loaded_lins
                .get_mut(idx)
                .and_then(Option::take)
                .ok_or_else(|| shape("nemochonk-load", format!("duplicate take lin {idx}")))
        };

        let lm_head = take_lin(lm_head_idx)?;
        let mk_mqa = |pm: PMqa,
                      take: &mut dyn FnMut(usize) -> Result<MetalLinear, Refusal>|
         -> Result<MetalSparseMqa, Refusal> {
            Ok(MetalSparseMqa {
                wq: take(pm.wq)?,
                wk: take(pm.wk)?,
                wv: take(pm.wv)?,
                wo: take(pm.wo)?,
                indexer: match pm.idx {
                    Some(ix) => Some(MetalIndexer {
                        q_input_norm_w: ix.qin_w,
                        q_input_norm_b: ix.qin_b,
                        wq_b: take(ix.wq_b)?,
                        wk: take(ix.wk)?,
                        weights_proj: take(ix.wp)?,
                        k_norm_w: ix.kn_w,
                        k_norm_b: ix.kn_b,
                    }),
                    None => None,
                },
            })
        };
        let mk_moe = |pm: PMoe,
                      take: &mut dyn FnMut(usize) -> Result<MetalLinear, Refusal>|
         -> Result<MetalShortcutMoe, Refusal> {
            Ok(MetalShortcutMoe {
                moe_table_id: pm.moe_table_id,
                shortcut_read_logit: pm.s_rl,
                shortcut_norm: pm.s_norm,
                gate: take(pm.gate)?,
                router_biases: pm.biases,
                down_proj: take(pm.down)?,
                latent_norm: pm.l_norm,
                up_proj: take(pm.up)?,
                shared: MetalDenseMlp {
                    w1: take(pm.sh_w1)?,
                    w2: take(pm.sh_w2)?,
                },
            })
        };

        let mut blocks = Vec::with_capacity(pblocks.len());
        for pb in pblocks {
            let mixer = match pb.mixer {
                PMixer::Gdp(g) => MetalMixer::Gdp(MetalGdp {
                    wq: take_lin(g.wq)?,
                    wk: take_lin(g.wk)?,
                    wv: take_lin(g.wv)?,
                    wo_gate: take_lin(g.wo_gate)?,
                    w_decay: take_lin(g.w_decay)?,
                    w_beta: take_lin(g.w_beta)?,
                    wo: take_lin(g.wo)?,
                    q_conv1d: g.q_conv1d,
                    k_conv1d: g.k_conv1d,
                    v_conv1d: g.v_conv1d,
                    a_log: g.a_log,
                    dt_bias: g.dt_bias,
                    o_norm: g.o_norm,
                }),
                PMixer::Mqa(m) => MetalMixer::SparseMqa(mk_mqa(m, &mut take_lin)?),
            };
            let ffn = match pb.ffn {
                PFfn::None => MetalFfn::None,
                PFfn::Dense(w1, w2) => MetalFfn::Dense(MetalDenseMlp {
                    w1: take_lin(w1)?,
                    w2: take_lin(w2)?,
                }),
                PFfn::Moe(m) => MetalFfn::ShortcutMoE(mk_moe(m, &mut take_lin)?),
            };
            blocks.push(MetalBlock {
                spec: pb.spec,
                attn_norm: pb.attn_norm,
                attn_conn: pb.attn_conn,
                mixer,
                ffn_norm: pb.ffn_norm,
                ffn_conn: pb.ffn_conn,
                ffn,
            });
        }

        let mtp = match planned_mtp {
            Some((ne, nh, eh, an, attn, fn_, moe, fin)) => Some(MetalMtp {
                norm_e: ne,
                norm_h: nh,
                eh_proj: take_lin(eh)?,
                attn_norm: an,
                attn: mk_mqa(attn, &mut take_lin)?,
                ffn_norm: fn_,
                moe: mk_moe(moe, &mut take_lin)?,
                final_norm: fin,
            }),
            None => None,
        };

        let expert_bytes = cfg.bytes_per_mxfp4_expert().max(1);
        let conv_dim = cfg.gdp_q_dim() + cfg.gdp_k_dim() + cfg.gdp_v_dim();
        let gdp_per_layer_elems = (cfg.gdp_conv_kernel - 1)
            .checked_mul(conv_dim)
            .and_then(|c| {
                cfg.gdp_n_v_heads
                    .checked_mul(cfg.gdp_v_head_dim)
                    .and_then(|v| v.checked_mul(cfg.gdp_qk_head_dim))
                    .and_then(|s| c.checked_add(s))
            })
            .ok_or(Refusal::Size)?;
        let gdp_state_bytes = cfg
            .num_gdp_layers
            .checked_mul(gdp_per_layer_elems)
            .and_then(|n| n.checked_mul(4))
            .ok_or(Refusal::Size)?;
        let mqa_layers = cfg.num_attn_layers + usize::from(mtp.is_some());
        let mqa_cache_bytes = mqa_layers
            .checked_mul(opts.max_ctx)
            .and_then(|n| n.checked_mul(cfg.head_dim * 2 + cfg.dsa_head_dim))
            .and_then(|n| n.checked_mul(4))
            .ok_or(Refusal::Size)?;
        let state_reserve = (gdp_state_bytes
            .checked_add(mqa_cache_bytes)
            .and_then(|n| n.checked_add(64 * 1024 * 1024))
            .ok_or(Refusal::Size)?) as u64;
        let target_bytes = if opts.expert_vram_mib > 0 {
            opts.expert_vram_mib.saturating_mul(1024 * 1024)
        } else {
            let ws = dev.words()?.working_set;
            let headroom = 2048_u64 * 1024 * 1024;
            ws.saturating_sub(total.saturating_add(state_reserve).saturating_add(headroom)) as usize
        };
        let max_total_experts = expert_sources
            .iter()
            .map(Vec::len)
            .sum::<usize>()
            .max(cfg.moe_top_k);
        let lru_slots = (target_bytes / expert_bytes).clamp(cfg.moe_top_k, max_total_experts);
        let expert_cache = MetalExpertLruCache::new(&dev, &cfg, lru_slots, &mut total)?;

        let row_bytes = cfg.dim * 2;
        Self::finish_init(
            cfg,
            opts.max_ctx,
            dev,
            total,
            pipes,
            Some(archive),
            MetalEmbedSource::Archive {
                loc: embed_loc,
                row_bytes,
            },
            blocks,
            readout_logit,
            final_norm,
            lm_head,
            mtp,
            expert_sources,
            expert_cache,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_init(
        cfg: NemoChonkConfig,
        max_ctx: usize,
        dev: Device,
        mut total: u64,
        pipes: Vec<Pipeline>,
        archive: Option<NemoChonkArchive>,
        embed_src: MetalEmbedSource,
        blocks: Vec<MetalBlock>,
        readout_logit: Buffer,
        final_norm: Buffer,
        lm_head: MetalLinear,
        mtp: Option<MetalMtp>,
        expert_sources: Vec<Vec<MetalExpertSource>>,
        expert_cache: MetalExpertLruCache,
    ) -> Result<Self, Refusal> {
        let dim = cfg.dim;
        let conv_dim = cfg.gdp_q_dim() + cfg.gdp_k_dim() + cfg.gdp_v_dim();
        let conv_len = cfg.gdp_conv_kernel - 1;
        let ssm_len = cfg.gdp_n_v_heads * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim;

        let kv_buf_bytes = max_ctx
            .checked_mul(cfg.head_dim)
            .and_then(|n| n.checked_mul(4))
            .ok_or(Refusal::Size)?;
        let idx_buf_bytes = max_ctx
            .checked_mul(cfg.dsa_head_dim)
            .and_then(|n| n.checked_mul(4))
            .ok_or(Refusal::Size)?;
        let idx_scores_bytes = max_ctx.checked_mul(4).ok_or(Refusal::Size)?;

        let mut gdp_states = Vec::with_capacity(cfg.num_gdp_layers);
        for _ in 0..cfg.num_gdp_layers {
            gdp_states.push(MetalGdpState {
                conv_buf: alloc_buf(
                    &dev,
                    conv_len
                        .checked_mul(conv_dim)
                        .and_then(|n| n.checked_mul(4))
                        .ok_or(Refusal::Size)?,
                    &mut total,
                )?,
                ssm: alloc_buf(
                    &dev,
                    ssm_len.checked_mul(4).ok_or(Refusal::Size)?,
                    &mut total,
                )?,
            });
        }
        let mut mqa_caches = Vec::with_capacity(cfg.num_attn_layers);
        for blk in &blocks {
            if blk.spec.mixer == MixerKind::SparseMqa {
                let k = alloc_buf(&dev, kv_buf_bytes, &mut total)?;
                let v = alloc_buf(&dev, kv_buf_bytes, &mut total)?;
                let idx_k = if blk.spec.has_indexer {
                    Some(alloc_buf(&dev, idx_buf_bytes, &mut total)?)
                } else {
                    None
                };
                mqa_caches.push(MetalMqaCache { k, v, idx_k });
            }
        }
        let mtp_mqa_cache = if mtp.is_some() {
            Some(MetalMqaCache {
                k: alloc_buf(&dev, kv_buf_bytes, &mut total)?,
                v: alloc_buf(&dev, kv_buf_bytes, &mut total)?,
                idx_k: Some(alloc_buf(&dev, idx_buf_bytes, &mut total)?),
            })
        } else {
            None
        };

        let idx_topk_bytes = cfg.dsa_topk.max(1).checked_mul(4).ok_or(Refusal::Size)?;
        let max_mlp_h = cfg.hidden_dim.max(
            cfg.moe_expert_hidden_dim
                .checked_mul(cfg.moe_num_shared_experts)
                .ok_or(Refusal::Size)?,
        );
        let max_mlp_bytes = max_mlp_h.checked_mul(4).ok_or(Refusal::Size)?;
        let router_bytes = cfg.moe_num_experts.checked_mul(4).ok_or(Refusal::Size)?;
        let latent_bytes = cfg.moe_latent_dim.checked_mul(4).ok_or(Refusal::Size)?;
        let exp_h_bytes = cfg
            .moe_expert_hidden_dim
            .checked_mul(4)
            .ok_or(Refusal::Size)?;

        let emb_buf = alloc_buf(&dev, dim * 4, &mut total)?;
        let streams_buf = alloc_buf(&dev, cfg.num_residual_streams * dim * 4, &mut total)?;
        let x_norm = alloc_buf(&dev, dim * 4, &mut total)?;
        let routed_norm = alloc_buf(&dev, dim * 4, &mut total)?;
        let mixer_out = alloc_buf(&dev, dim * 4, &mut total)?;
        let ffn_out = alloc_buf(&dev, dim * 4, &mut total)?;
        let routed_out = alloc_buf(&dev, dim * 4, &mut total)?;
        let shared_out = alloc_buf(&dev, dim * 4, &mut total)?;
        let hidden_out = alloc_buf(&dev, dim * 4, &mut total)?;
        let logits_out = alloc_buf(&dev, cfg.vocab_size * 4, &mut total)?;
        let gdp_q_raw = alloc_buf(&dev, cfg.gdp_q_dim() * 4, &mut total)?;
        let gdp_k_raw = alloc_buf(&dev, cfg.gdp_k_dim() * 4, &mut total)?;
        let gdp_v_raw = alloc_buf(&dev, cfg.gdp_v_dim() * 4, &mut total)?;
        let gdp_q = alloc_buf(&dev, cfg.gdp_q_dim() * 4, &mut total)?;
        let gdp_k = alloc_buf(&dev, cfg.gdp_k_dim() * 4, &mut total)?;
        let gdp_v = alloc_buf(&dev, cfg.gdp_v_dim() * 4, &mut total)?;
        let gdp_gate = alloc_buf(&dev, cfg.gdp_o_dim() * 4, &mut total)?;
        let gdp_decay = alloc_buf(&dev, cfg.gdp_n_v_heads * 4, &mut total)?;
        let gdp_beta = alloc_buf(
            &dev,
            cfg.gdp_n_v_heads * cfg.gdp_num_householder * 4,
            &mut total,
        )?;
        let gdp_core = alloc_buf(&dev, cfg.gdp_o_dim() * 4, &mut total)?;
        let gdp_gated = alloc_buf(&dev, cfg.gdp_o_dim() * 4, &mut total)?;
        let mqa_q = alloc_buf(&dev, cfg.n_heads * cfg.head_dim * 4, &mut total)?;
        let mqa_k = alloc_buf(&dev, cfg.head_dim * 4, &mut total)?;
        let mqa_v = alloc_buf(&dev, cfg.head_dim * 4, &mut total)?;
        let mqa_attn = alloc_buf(&dev, cfg.n_heads * cfg.head_dim * 4, &mut total)?;
        let idx_q_in = alloc_buf(&dev, dim * 4, &mut total)?;
        let idx_q = alloc_buf(&dev, cfg.dsa_n_heads * cfg.dsa_head_dim * 4, &mut total)?;
        let idx_k_raw = alloc_buf(&dev, cfg.dsa_head_dim * 4, &mut total)?;
        let idx_k = alloc_buf(&dev, cfg.dsa_head_dim * 4, &mut total)?;
        let idx_w = alloc_buf(&dev, cfg.dsa_n_heads * 4, &mut total)?;
        let idx_scores = alloc_buf(&dev, idx_scores_bytes, &mut total)?;
        let idx_topk_ids = alloc_buf(&dev, idx_topk_bytes, &mut total)?;
        let mlp_h = alloc_buf(&dev, max_mlp_bytes, &mut total)?;
        let router_logits = alloc_buf(&dev, router_bytes, &mut total)?;
        let latent_in = alloc_buf(&dev, latent_bytes, &mut total)?;
        let latent_acc = alloc_buf(&dev, latent_bytes, &mut total)?;
        let latent_normed = alloc_buf(&dev, latent_bytes, &mut total)?;
        let exp_h = alloc_buf(&dev, exp_h_bytes, &mut total)?;
        let mtp_ne = alloc_buf(&dev, dim * 4, &mut total)?;
        let mtp_nh = alloc_buf(&dev, dim * 4, &mut total)?;
        let mtp_eh = alloc_buf(&dev, dim * 2 * 4, &mut total)?;
        let mtp_res = alloc_buf(&dev, dim * 4, &mut total)?;
        let mtp_hidden = alloc_buf(&dev, dim * 4, &mut total)?;

        let mut eng = Self {
            cfg: cfg.clone(),
            max_ctx,
            dev,
            used_bytes: total,
            pipes,
            archive,
            embed_src,
            blocks,
            readout_logit,
            final_norm,
            lm_head,
            mtp,
            expert_sources,
            expert_cache,
            pos: 0,
            mtp_pos: 0,
            mtp_valid_len: 0,
            gdp_states,
            mqa_caches,
            mtp_mqa_cache,
            emb_buf,
            streams_buf,
            x_norm,
            routed_norm,
            mixer_out,
            ffn_out,
            routed_out,
            shared_out,
            hidden_out,
            logits_out,
            gdp_q_raw,
            gdp_k_raw,
            gdp_v_raw,
            gdp_q,
            gdp_k,
            gdp_v,
            gdp_gate,
            gdp_decay,
            gdp_beta,
            gdp_core,
            gdp_gated,
            mqa_q,
            mqa_k,
            mqa_v,
            mqa_attn,
            idx_q_in,
            idx_q,
            idx_k_raw,
            idx_k,
            idx_w,
            idx_scores,
            idx_topk_ids,
            mlp_h,
            router_logits,
            latent_in,
            latent_acc,
            latent_normed,
            exp_h,
            mtp_ne,
            mtp_nh,
            mtp_eh,
            mtp_res,
            mtp_hidden,
            host_emb_bf16: vec![0_u8; dim * 2],
            host_emb_f32: vec![0.0_f32; dim],
            host_router_logits: vec![0.0_f32; cfg.moe_num_experts],
            host_idx_scores: vec![0.0_f32; max_ctx],
            host_topk_ids: vec![0_u32; cfg.dsa_topk.max(1)],
        };
        eng.reset()?;
        Ok(eng)
    }

    /// Zero all GDP recurrent + conv1d states, all Sparse MQA KV and DSA
    /// indexer caches, MTP KV cache, and trunk/MTP hidden buffers, and reset
    /// sequence positions to `0`.
    pub fn reset(&mut self) -> Result<(), Refusal> {
        for gs in &self.gdp_states {
            gs.conv_buf.zero()?;
            gs.ssm.zero()?;
        }
        for mc in &self.mqa_caches {
            mc.k.zero()?;
            mc.v.zero()?;
            if let Some(ik) = &mc.idx_k {
                ik.zero()?;
            }
        }
        if let Some(mc) = &self.mtp_mqa_cache {
            mc.k.zero()?;
            mc.v.zero()?;
            if let Some(ik) = &mc.idx_k {
                ik.zero()?;
            }
        }
        self.hidden_out.zero()?;
        self.mtp_hidden.zero()?;
        self.pos = 0;
        self.mtp_pos = 0;
        self.mtp_valid_len = 0;
        Ok(())
    }

    fn load_token_embedding(&mut self, tok_id: u32) -> Result<(), Refusal> {
        let tid = tok_id as usize;
        if tid >= self.cfg.vocab_size {
            return Err(shape(
                "nemochonk-step",
                format!("tok_id {tok_id} >= vocab_size {}", self.cfg.vocab_size),
            ));
        }
        let dim = self.cfg.dim;
        match &self.embed_src {
            MetalEmbedSource::Archive { loc, row_bytes } => {
                let arch = self
                    .archive
                    .as_ref()
                    .ok_or_else(|| shape("nemochonk-embed", "missing archive"))?;
                arch.read_loc_slice(loc, tid * row_bytes, &mut self.host_emb_bf16)
                    .map_err(|e| shape("nemochonk-embed", e))?;
                for i in 0..dim {
                    let bits = u16::from_le_bytes([
                        self.host_emb_bf16[i * 2],
                        self.host_emb_bf16[i * 2 + 1],
                    ]);
                    self.host_emb_f32[i] = bf16_to_f32(bits);
                }
                upload_f32s_into(&self.emb_buf, &self.host_emb_f32)?;
            }
            MetalEmbedSource::InMemF32(table) => {
                upload_f32s_into(&self.emb_buf, &table[tid * dim..(tid + 1) * dim])?;
            }
        }
        Ok(())
    }

    fn encode_wide_read_rmsnorm(
        &self,
        batch: &mut CommandBatch<'_>,
        read_logit: &Buffer,
        norm_w: &Buffer,
        out: &Buffer,
    ) -> Result<(), Refusal> {
        let p = pack_u32s(&[
            self.cfg.dim as u32,
            self.cfg.num_residual_streams as u32,
            self.cfg.norm_eps.to_bits(),
        ]);
        batch.dispatch(&RawDispatch {
            pipeline: &self.pipes[P_WIDE_READ_RMSNORM],
            grid: [1, 1, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(&self.streams_buf),
                Arg::Buffer(read_logit),
                Arg::Buffer(norm_w),
                Arg::Buffer(out),
                Arg::Bytes(&p),
            ],
            threadgroup_mem: &[],
        })
    }

    fn encode_wide_write(
        &self,
        batch: &mut CommandBatch<'_>,
        y: &Buffer,
        conn: &MetalWideConn,
    ) -> Result<(), Refusal> {
        let dim = self.cfg.dim as u32;
        let ns = self.cfg.num_residual_streams as u32;
        let p = pack_u32s(&[dim, ns, self.cfg.wide_residual_max_forget.to_bits()]);
        batch.dispatch(&RawDispatch {
            pipeline: &self.pipes[P_WIDE_WRITE],
            grid: [dim.div_ceil(256), ns, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(&self.streams_buf),
                Arg::Buffer(y),
                Arg::Buffer(&conn.write_logit),
                Arg::Buffer(&conn.retention_logit),
                Arg::Bytes(&p),
            ],
            threadgroup_mem: &[],
        })
    }

    fn encode_rmsnorm(
        &self,
        batch: &mut CommandBatch<'_>,
        x: &Buffer,
        w: &Buffer,
        out: &Buffer,
        dim: usize,
        round_bf16: bool,
    ) -> Result<(), Refusal> {
        let p = pack_u32s(&[
            dim as u32,
            self.cfg.norm_eps.to_bits(),
            u32::from(round_bf16),
        ]);
        batch.dispatch(&RawDispatch {
            pipeline: &self.pipes[P_RMSNORM],
            grid: [1, 1, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(x),
                Arg::Buffer(w),
                Arg::Buffer(out),
                Arg::Bytes(&p),
            ],
            threadgroup_mem: &[],
        })
    }

    fn encode_layernorm(
        &self,
        batch: &mut CommandBatch<'_>,
        x: &Buffer,
        w: &Buffer,
        b: &Buffer,
        out: &Buffer,
        dim: usize,
    ) -> Result<(), Refusal> {
        let p = pack_u32s(&[dim as u32, self.cfg.dsa_norm_eps.to_bits(), 0]);
        batch.dispatch(&RawDispatch {
            pipeline: &self.pipes[P_LAYERNORM],
            grid: [1, 1, 1],
            block: [256, 1, 1],
            args: &[
                Arg::Buffer(x),
                Arg::Buffer(w),
                Arg::Buffer(b),
                Arg::Buffer(out),
                Arg::Bytes(&p),
            ],
            threadgroup_mem: &[],
        })
    }

    fn run_sparse_mqa(&mut self, mqa_idx_or_mtp: Option<usize>, pos: usize) -> Result<(), Refusal> {
        let dim = self.cfg.dim;
        let hd = self.cfg.head_dim as u32;
        let nh = self.cfg.n_heads as u32;
        let seq_len = pos + 1;

        let needs_topk = {
            let mut batch = self.dev.batch()?;
            let (mqa_w, cache) = if let Some(block_idx) = mqa_idx_or_mtp {
                let blk = &self.blocks[block_idx];
                let a_idx = blk
                    .spec
                    .attn_idx
                    .ok_or_else(|| shape("nemochonk-mqa", "missing attn_idx"))?;
                let MetalMixer::SparseMqa(w) = &blk.mixer else {
                    return Err(shape("nemochonk-mqa", "expected SparseMqa mixer"));
                };
                (w, &self.mqa_caches[a_idx])
            } else {
                let mtp = self
                    .mtp
                    .as_ref()
                    .ok_or_else(|| shape("nemochonk-mqa", "missing mtp"))?;
                let cache = self
                    .mtp_mqa_cache
                    .as_ref()
                    .ok_or_else(|| shape("nemochonk-mqa", "missing mtp cache"))?;
                (&mtp.attn, cache)
            };

            mqa_w
                .wq
                .encode_gemv(&mut batch, &self.pipes, &self.x_norm, &self.mqa_q)?;
            mqa_w
                .wk
                .encode_gemv(&mut batch, &self.pipes, &self.x_norm, &self.mqa_k)?;
            mqa_w
                .wv
                .encode_gemv(&mut batch, &self.pipes, &self.x_norm, &self.mqa_v)?;
            let kv_p = pack_u32s(&[pos as u32, hd]);
            batch.dispatch(&RawDispatch {
                pipeline: &self.pipes[P_STORE_KV_ROW],
                grid: [hd.div_ceil(256), 1, 1],
                block: [256, 1, 1],
                args: &[
                    Arg::Buffer(&self.mqa_k),
                    Arg::Buffer(&self.mqa_v),
                    Arg::Buffer(&cache.k),
                    Arg::Buffer(&cache.v),
                    Arg::Bytes(&kv_p),
                ],
                threadgroup_mem: &[],
            })?;

            let mut do_topk = false;
            if let (Some(idx_w), Some(idx_k_cache)) = (&mqa_w.indexer, &cache.idx_k) {
                let dsa_hd = self.cfg.dsa_head_dim as u32;
                let dsa_nh = self.cfg.dsa_n_heads as u32;
                idx_w
                    .wk
                    .encode_gemv(&mut batch, &self.pipes, &self.x_norm, &self.idx_k_raw)?;
                self.encode_layernorm(
                    &mut batch,
                    &self.idx_k_raw,
                    &idx_w.k_norm_w,
                    &idx_w.k_norm_b,
                    &self.idx_k,
                    self.cfg.dsa_head_dim,
                )?;
                let ik_p = pack_u32s(&[pos as u32, dsa_hd]);
                batch.dispatch(&RawDispatch {
                    pipeline: &self.pipes[P_STORE_IDX_K],
                    grid: [dsa_hd.div_ceil(256), 1, 1],
                    block: [256, 1, 1],
                    args: &[
                        Arg::Buffer(&self.idx_k),
                        Arg::Buffer(idx_k_cache),
                        Arg::Bytes(&ik_p),
                    ],
                    threadgroup_mem: &[],
                })?;

                if seq_len > self.cfg.dsa_topk {
                    self.encode_layernorm(
                        &mut batch,
                        &self.x_norm,
                        &idx_w.q_input_norm_w,
                        &idx_w.q_input_norm_b,
                        &self.idx_q_in,
                        dim,
                    )?;
                    idx_w
                        .wq_b
                        .encode_gemv(&mut batch, &self.pipes, &self.idx_q_in, &self.idx_q)?;
                    idx_w.weights_proj.encode_gemv(
                        &mut batch,
                        &self.pipes,
                        &self.x_norm,
                        &self.idx_w,
                    )?;
                    let w_scale = (self.cfg.dsa_head_dim as f32).powf(-0.5)
                        * (self.cfg.dsa_n_heads as f32).powf(-0.5);
                    let dsa_p = pack_u32s(&[seq_len as u32, dsa_nh, dsa_hd, w_scale.to_bits()]);
                    batch.dispatch(&RawDispatch {
                        pipeline: &self.pipes[P_DSA_INDEXER_SCORES],
                        grid: [seq_len as u32, 1, 1],
                        block: [32, 1, 1],
                        args: &[
                            Arg::Buffer(&self.idx_q),
                            Arg::Buffer(idx_k_cache),
                            Arg::Buffer(&self.idx_w),
                            Arg::Buffer(&self.idx_scores),
                            Arg::Bytes(&dsa_p),
                        ],
                        threadgroup_mem: &[],
                    })?;
                    do_topk = true;
                }
            }
            let _ = batch.finish()?;
            do_topk
        };

        let (use_topk, n_sel) = if needs_topk {
            download_f32s_into(&self.idx_scores, &mut self.host_idx_scores[..seq_len])?;
            let mut pairs: Vec<(f32, u32)> = (0..seq_len)
                .map(|p| (self.host_idx_scores[p], p as u32))
                .collect();
            pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            for (i, &(_, p)) in pairs.iter().take(self.cfg.dsa_topk).enumerate() {
                self.host_topk_ids[i] = p;
            }
            upload_u32s_into(&self.idx_topk_ids, &self.host_topk_ids[..self.cfg.dsa_topk])?;
            (1_u32, self.cfg.dsa_topk as u32)
        } else {
            (0_u32, seq_len as u32)
        };

        let mut batch = self.dev.batch()?;
        let (mqa_w, cache) = if let Some(block_idx) = mqa_idx_or_mtp {
            let blk = &self.blocks[block_idx];
            let a_idx = blk
                .spec
                .attn_idx
                .ok_or_else(|| shape("nemochonk-mqa", "missing attn_idx"))?;
            let MetalMixer::SparseMqa(w) = &blk.mixer else {
                return Err(shape("nemochonk-mqa", "expected SparseMqa mixer"));
            };
            (w, &self.mqa_caches[a_idx])
        } else {
            let mtp = self
                .mtp
                .as_ref()
                .ok_or_else(|| shape("nemochonk-mqa", "missing mtp"))?;
            let cache = self
                .mtp_mqa_cache
                .as_ref()
                .ok_or_else(|| shape("nemochonk-mqa", "missing mtp cache"))?;
            (&mtp.attn, cache)
        };
        let scale = (self.cfg.head_dim as f32).powf(-0.5);
        let mqa_p = pack_u32s(&[nh, hd, n_sel, use_topk, scale.to_bits()]);
        batch.dispatch(&RawDispatch {
            pipeline: &self.pipes[P_SDSA_MQA_ATTN],
            grid: [nh, 1, 1],
            block: [32, 1, 1],
            args: &[
                Arg::Buffer(&self.mqa_q),
                Arg::Buffer(&cache.k),
                Arg::Buffer(&cache.v),
                Arg::Buffer(&self.idx_topk_ids),
                Arg::Buffer(&self.mqa_attn),
                Arg::Bytes(&mqa_p),
            ],
            threadgroup_mem: &[],
        })?;
        mqa_w
            .wo
            .encode_gemv(&mut batch, &self.pipes, &self.mqa_attn, &self.mixer_out)?;
        let _ = batch.finish()?;
        Ok(())
    }

    fn encode_routed_experts(
        &self,
        batch: &mut CommandBatch<'_>,
        slot_ids: &[usize],
        weights: &[f32],
    ) -> Result<(), Refusal> {
        let exp_h = self.cfg.moe_expert_hidden_dim as u32;
        let lat = self.cfg.moe_latent_dim as u32;
        let p_w1 = pack_u32s(&[exp_h, lat, self.cfg.clamp_scale.to_bits(), 0]);
        for (k_idx, (&slot_idx, &w)) in slot_ids.iter().zip(weights).enumerate() {
            let slot = &self.expert_cache.slots[slot_idx];
            batch.dispatch(&RawDispatch {
                pipeline: &self.pipes[P_MXFP4_GEMV],
                grid: [exp_h, 1, 1],
                block: [32, 1, 1],
                args: &[
                    Arg::Buffer(&slot.w1),
                    Arg::Buffer(&slot.w1_s),
                    Arg::Buffer(&self.latent_in),
                    Arg::Buffer(&self.exp_h),
                    Arg::Bytes(&p_w1),
                ],
                threadgroup_mem: &[],
            })?;
            let p_w2 = pack_u32s(&[lat, exp_h, w.to_bits(), u32::from(k_idx == 0)]);
            batch.dispatch(&RawDispatch {
                pipeline: &self.pipes[P_MXFP4_W2_ACCUM],
                grid: [lat, 1, 1],
                block: [32, 1, 1],
                args: &[
                    Arg::Buffer(&slot.w2),
                    Arg::Buffer(&slot.w2_s),
                    Arg::Buffer(&self.exp_h),
                    Arg::Buffer(&self.latent_acc),
                    Arg::Bytes(&p_w2),
                ],
                threadgroup_mem: &[],
            })?;
        }
        Ok(())
    }

    /// Advance KV / GDP recurrent state by one prompt token without running `lm_head`.
    pub fn prefill_token(&mut self, tok_id: u32) -> Result<(), Refusal> {
        let _ = self.step_inner(tok_id, false)?;
        Ok(())
    }

    /// Run one autoregressive trunk forward pass for `tok_id` and return FP32 logits.
    pub fn step(&mut self, tok_id: u32) -> Result<Vec<f32>, Refusal> {
        self.step_inner(tok_id, true)?
            .ok_or_else(|| shape("nemochonk-step", "expected logits"))
    }

    fn step_inner(
        &mut self,
        tok_id: u32,
        compute_logits: bool,
    ) -> Result<Option<Vec<f32>>, Refusal> {
        if self.pos >= self.max_ctx {
            return Err(shape(
                "nemochonk-step",
                format!(
                    "context limit reached: pos {} >= max_ctx {}",
                    self.pos, self.max_ctx
                ),
            ));
        }
        let dim = self.cfg.dim as u32;
        let ns = self.cfg.num_residual_streams as u32;
        let cur_pos = self.pos;

        // 1) Host `pread` token embedding -> unified GPU buffer + replicate into 3 streams.
        self.load_token_embedding(tok_id)?;
        {
            let mut batch = self.dev.batch()?;
            let init_p = pack_u32s(&[dim, ns]);
            batch.dispatch(&RawDispatch {
                pipeline: &self.pipes[P_INIT_STREAMS],
                grid: [dim.div_ceil(256), 1, 1],
                block: [256, 1, 1],
                args: &[
                    Arg::Buffer(&self.emb_buf),
                    Arg::Buffer(&self.streams_buf),
                    Arg::Bytes(&init_p),
                ],
                threadgroup_mem: &[],
            })?;
            let _ = batch.finish()?;
        }

        // 2) Execute all fused decoder blocks (40 in Nano).
        let n_blocks = self.blocks.len();
        for b_idx in 0..n_blocks {
            // 2a) Shortcut MoE router + latent down_proj BEFORE mixer
            let routed_plan: Option<(Vec<usize>, Vec<f32>)> =
                if let MetalFfn::ShortcutMoE(moe) = &self.blocks[b_idx].ffn {
                    let s_rl = moe
                        .shortcut_read_logit
                        .as_ref()
                        .ok_or_else(|| shape("nemochonk-moe", "missing shortcut_read_logit"))?;
                    {
                        let mut batch = self.dev.batch()?;
                        self.encode_wide_read_rmsnorm(
                            &mut batch,
                            s_rl,
                            &moe.shortcut_norm,
                            &self.routed_norm,
                        )?;
                        moe.gate.encode_gemv(
                            &mut batch,
                            &self.pipes,
                            &self.routed_norm,
                            &self.router_logits,
                        )?;
                        moe.down_proj.encode_gemv(
                            &mut batch,
                            &self.pipes,
                            &self.routed_norm,
                            &self.latent_in,
                        )?;
                        let _ = batch.finish()?;
                    }
                    download_f32s_into(&self.router_logits, &mut self.host_router_logits)?;
                    let (topk_ids, topk_weights) = route_sigmoid_bias_topk(
                        &self.host_router_logits,
                        moe.router_biases.as_deref(),
                        self.cfg.moe_top_k,
                        self.cfg.moe_routed_scale,
                        self.cfg.router_bias_space,
                    );
                    let tid = moe.moe_table_id;
                    let slot_ids = self.expert_cache.resolve_experts(
                        self.archive.as_ref(),
                        &self.expert_sources,
                        tid,
                        &topk_ids,
                    )?;
                    Some((slot_ids, topk_weights))
                } else {
                    None
                };

            // 2b) Mixer (GDP or Sparse MQA)
            match self.blocks[b_idx].spec.mixer {
                MixerKind::Gdp => {
                    let mut batch = self.dev.batch()?;
                    let blk = &self.blocks[b_idx];
                    self.encode_wide_read_rmsnorm(
                        &mut batch,
                        &blk.attn_conn.read_logit,
                        &blk.attn_norm,
                        &self.x_norm,
                    )?;
                    let g_idx = blk
                        .spec
                        .gdp_idx
                        .ok_or_else(|| shape("nemochonk-gdp", "missing gdp_idx"))?;
                    let MetalMixer::Gdp(g) = &blk.mixer else {
                        return Err(shape("nemochonk-gdp", "expected Gdp mixer"));
                    };
                    g.wq.encode_gemv(&mut batch, &self.pipes, &self.x_norm, &self.gdp_q_raw)?;
                    g.wk.encode_gemv(&mut batch, &self.pipes, &self.x_norm, &self.gdp_k_raw)?;
                    g.wv.encode_gemv(&mut batch, &self.pipes, &self.x_norm, &self.gdp_v_raw)?;
                    g.wo_gate
                        .encode_gemv(&mut batch, &self.pipes, &self.x_norm, &self.gdp_gate)?;
                    g.w_decay.encode_gemv(
                        &mut batch,
                        &self.pipes,
                        &self.x_norm,
                        &self.gdp_decay,
                    )?;
                    g.w_beta
                        .encode_gemv(&mut batch, &self.pipes, &self.x_norm, &self.gdp_beta)?;
                    let qd = self.cfg.gdp_q_dim() as u32;
                    let kd = self.cfg.gdp_k_dim() as u32;
                    let vd = self.cfg.gdp_v_dim() as u32;
                    let gs = &self.gdp_states[g_idx];
                    let conv_p = pack_u32s(&[qd, kd, vd, self.cfg.gdp_conv_kernel as u32]);
                    batch.dispatch(&RawDispatch {
                        pipeline: &self.pipes[P_GDP_CONV1D_SILU],
                        grid: [(qd + kd + vd).div_ceil(256), 1, 1],
                        block: [256, 1, 1],
                        args: &[
                            Arg::Buffer(&self.gdp_q_raw),
                            Arg::Buffer(&self.gdp_k_raw),
                            Arg::Buffer(&self.gdp_v_raw),
                            Arg::Buffer(&g.q_conv1d),
                            Arg::Buffer(&g.k_conv1d),
                            Arg::Buffer(&g.v_conv1d),
                            Arg::Buffer(&gs.conv_buf),
                            Arg::Buffer(&self.gdp_q),
                            Arg::Buffer(&self.gdp_k),
                            Arg::Buffer(&self.gdp_v),
                            Arg::Bytes(&conv_p),
                        ],
                        threadgroup_mem: &[],
                    })?;
                    let (has_lb, lb) = match self.cfg.gdp_decay_lower_bound {
                        Some(v) => (1_u32, v),
                        None => (0_u32, 0.0_f32),
                    };
                    let rec_p = pack_u32s(&[
                        self.cfg.gdp_n_v_heads as u32,
                        self.cfg.gdp_qk_head_dim as u32,
                        self.cfg.gdp_v_head_dim as u32,
                        self.cfg.gdp_num_householder as u32,
                        has_lb,
                        lb.to_bits(),
                    ]);
                    batch.dispatch(&RawDispatch {
                        pipeline: &self.pipes[P_GDP_RECUR_H3],
                        grid: [
                            self.cfg.gdp_n_v_heads as u32,
                            self.cfg.gdp_v_head_dim as u32,
                            1,
                        ],
                        block: [32, 1, 1],
                        args: &[
                            Arg::Buffer(&self.gdp_q),
                            Arg::Buffer(&self.gdp_k),
                            Arg::Buffer(&self.gdp_v),
                            Arg::Buffer(&self.gdp_decay),
                            Arg::Buffer(&self.gdp_beta),
                            Arg::Buffer(&g.a_log),
                            Arg::Buffer(&g.dt_bias),
                            Arg::Buffer(&gs.ssm),
                            Arg::Buffer(&self.gdp_core),
                            Arg::Bytes(&rec_p),
                        ],
                        threadgroup_mem: &[],
                    })?;
                    let gn_p = pack_u32s(&[
                        self.cfg.gdp_n_v_heads as u32,
                        self.cfg.gdp_v_head_dim as u32,
                        self.cfg.norm_eps.to_bits(),
                    ]);
                    batch.dispatch(&RawDispatch {
                        pipeline: &self.pipes[P_GDP_GATED_RMSNORM],
                        grid: [self.cfg.gdp_n_v_heads as u32, 1, 1],
                        block: [32, 1, 1],
                        args: &[
                            Arg::Buffer(&self.gdp_core),
                            Arg::Buffer(&self.gdp_gate),
                            Arg::Buffer(&g.o_norm),
                            Arg::Buffer(&self.gdp_gated),
                            Arg::Bytes(&gn_p),
                        ],
                        threadgroup_mem: &[],
                    })?;
                    g.wo.encode_gemv(&mut batch, &self.pipes, &self.gdp_gated, &self.mixer_out)?;
                    self.encode_wide_write(&mut batch, &self.mixer_out, &blk.attn_conn)?;
                    let _ = batch.finish()?;
                }
                MixerKind::SparseMqa => {
                    {
                        let mut batch = self.dev.batch()?;
                        let blk = &self.blocks[b_idx];
                        self.encode_wide_read_rmsnorm(
                            &mut batch,
                            &blk.attn_conn.read_logit,
                            &blk.attn_norm,
                            &self.x_norm,
                        )?;
                        let _ = batch.finish()?;
                    }
                    self.run_sparse_mqa(Some(b_idx), cur_pos)?;
                    {
                        let mut batch = self.dev.batch()?;
                        let blk = &self.blocks[b_idx];
                        self.encode_wide_write(&mut batch, &self.mixer_out, &blk.attn_conn)?;
                        let _ = batch.finish()?;
                    }
                }
            }

            // 2c) FFN / Shortcut MoE epilogue
            match &self.blocks[b_idx].ffn {
                MetalFfn::None => {}
                MetalFfn::Dense(mlp) => {
                    let mut batch = self.dev.batch()?;
                    let blk = &self.blocks[b_idx];
                    let fn_ = blk
                        .ffn_norm
                        .as_ref()
                        .ok_or_else(|| shape("nemochonk-ffn", "missing ffn_norm"))?;
                    let fc = blk
                        .ffn_conn
                        .as_ref()
                        .ok_or_else(|| shape("nemochonk-ffn", "missing ffn_conn"))?;
                    self.encode_wide_read_rmsnorm(&mut batch, &fc.read_logit, fn_, &self.x_norm)?;
                    mlp.w1
                        .encode_gemv(&mut batch, &self.pipes, &self.x_norm, &self.mlp_h)?;
                    let elem_p =
                        pack_u32s(&[self.cfg.hidden_dim as u32, self.cfg.clamp_scale.to_bits()]);
                    batch.dispatch(&RawDispatch {
                        pipeline: &self.pipes[P_CLAMPED_RELU2],
                        grid: [(self.cfg.hidden_dim as u32).div_ceil(256), 1, 1],
                        block: [256, 1, 1],
                        args: &[Arg::Buffer(&self.mlp_h), Arg::Bytes(&elem_p)],
                        threadgroup_mem: &[],
                    })?;
                    mlp.w2
                        .encode_gemv(&mut batch, &self.pipes, &self.mlp_h, &self.ffn_out)?;
                    self.encode_wide_write(&mut batch, &self.ffn_out, fc)?;
                    let _ = batch.finish()?;
                }
                MetalFfn::ShortcutMoE(moe) => {
                    let (slot_ids, topk_weights) =
                        routed_plan.ok_or_else(|| shape("nemochonk-moe", "missing routed_plan"))?;
                    let mut batch = self.dev.batch()?;
                    let blk = &self.blocks[b_idx];
                    let fn_ = blk
                        .ffn_norm
                        .as_ref()
                        .ok_or_else(|| shape("nemochonk-moe", "missing ffn_norm"))?;
                    let fc = blk
                        .ffn_conn
                        .as_ref()
                        .ok_or_else(|| shape("nemochonk-moe", "missing ffn_conn"))?;
                    self.encode_wide_read_rmsnorm(&mut batch, &fc.read_logit, fn_, &self.x_norm)?;
                    let sh_h =
                        (self.cfg.moe_expert_hidden_dim * self.cfg.moe_num_shared_experts) as u32;
                    moe.shared.w1.encode_gemv(
                        &mut batch,
                        &self.pipes,
                        &self.x_norm,
                        &self.mlp_h,
                    )?;
                    let elem_p = pack_u32s(&[sh_h, self.cfg.clamp_scale.to_bits()]);
                    batch.dispatch(&RawDispatch {
                        pipeline: &self.pipes[P_CLAMPED_RELU2],
                        grid: [sh_h.div_ceil(256), 1, 1],
                        block: [256, 1, 1],
                        args: &[Arg::Buffer(&self.mlp_h), Arg::Bytes(&elem_p)],
                        threadgroup_mem: &[],
                    })?;
                    moe.shared.w2.encode_gemv(
                        &mut batch,
                        &self.pipes,
                        &self.mlp_h,
                        &self.shared_out,
                    )?;

                    self.encode_routed_experts(&mut batch, &slot_ids, &topk_weights)?;
                    self.encode_rmsnorm(
                        &mut batch,
                        &self.latent_acc,
                        &moe.latent_norm,
                        &self.latent_normed,
                        self.cfg.moe_latent_dim,
                        true,
                    )?;
                    moe.up_proj.encode_gemv(
                        &mut batch,
                        &self.pipes,
                        &self.latent_normed,
                        &self.routed_out,
                    )?;
                    let add_p = pack_u32s(&[dim]);
                    batch.dispatch(&RawDispatch {
                        pipeline: &self.pipes[P_VEC_ADD],
                        grid: [dim.div_ceil(256), 1, 1],
                        block: [256, 1, 1],
                        args: &[
                            Arg::Buffer(&self.ffn_out),
                            Arg::Buffer(&self.routed_out),
                            Arg::Buffer(&self.shared_out),
                            Arg::Bytes(&add_p),
                        ],
                        threadgroup_mem: &[],
                    })?;
                    self.encode_wide_write(&mut batch, &self.ffn_out, fc)?;
                    let _ = batch.finish()?;
                }
            }
        }

        // 3) Final readout -> hidden_out (always kept up to date so `prefill_token`
        //    followed by `snapshot` or `mtp_step` matches `step`), then optional LM head.
        {
            let mut batch = self.dev.batch()?;
            self.encode_wide_read_rmsnorm(
                &mut batch,
                &self.readout_logit,
                &self.final_norm,
                &self.hidden_out,
            )?;
            if compute_logits {
                self.lm_head.encode_gemv(
                    &mut batch,
                    &self.pipes,
                    &self.hidden_out,
                    &self.logits_out,
                )?;
            }
            let _ = batch.finish()?;
        }
        if compute_logits {
            let logits = download_f32s(&self.logits_out, self.cfg.vocab_size)?;
            self.pos += 1;
            Ok(Some(logits))
        } else {
            self.pos += 1;
            Ok(None)
        }
    }

    /// Run one Depth-3 MTP draft step using `tok_id` and latest hidden state.
    pub fn mtp_step(&mut self, tok_id: u32, use_trunk_hidden: bool) -> Result<Vec<f32>, Refusal> {
        if self.mtp.is_none() {
            return Err(shape("nemochonk-mtp", "MTP head not loaded"));
        }
        if self.mtp_pos >= self.max_ctx {
            return Err(shape(
                "nemochonk-mtp",
                format!(
                    "MTP context limit reached: {} >= {}",
                    self.mtp_pos, self.max_ctx
                ),
            ));
        }
        let dim = self.cfg.dim as u32;
        let cur_mtp_pos = self.mtp_pos;
        self.load_token_embedding(tok_id)?;

        // Prologue: eh_proj + shortcut MoE router + latent down_proj
        {
            let mut batch = self.dev.batch()?;
            let mtp = self
                .mtp
                .as_ref()
                .ok_or_else(|| shape("nemochonk-mtp", "MTP head not loaded"))?;
            self.encode_rmsnorm(
                &mut batch,
                &self.emb_buf,
                &mtp.norm_e,
                &self.mtp_ne,
                self.cfg.dim,
                false,
            )?;
            let prev_h = if use_trunk_hidden {
                &self.hidden_out
            } else {
                &self.mtp_hidden
            };
            self.encode_rmsnorm(
                &mut batch,
                prev_h,
                &mtp.norm_h,
                &self.mtp_nh,
                self.cfg.dim,
                false,
            )?;
            let cat_p = pack_u32s(&[dim]);
            batch.dispatch(&RawDispatch {
                pipeline: &self.pipes[P_EH_CONCAT],
                grid: [dim.div_ceil(256), 1, 1],
                block: [256, 1, 1],
                args: &[
                    Arg::Buffer(&self.mtp_ne),
                    Arg::Buffer(&self.mtp_nh),
                    Arg::Buffer(&self.mtp_eh),
                    Arg::Bytes(&cat_p),
                ],
                threadgroup_mem: &[],
            })?;
            mtp.eh_proj
                .encode_gemv(&mut batch, &self.pipes, &self.mtp_eh, &self.mtp_res)?;
            self.encode_rmsnorm(
                &mut batch,
                &self.mtp_res,
                &mtp.moe.shortcut_norm,
                &self.routed_norm,
                self.cfg.dim,
                false,
            )?;
            mtp.moe.gate.encode_gemv(
                &mut batch,
                &self.pipes,
                &self.routed_norm,
                &self.router_logits,
            )?;
            mtp.moe.down_proj.encode_gemv(
                &mut batch,
                &self.pipes,
                &self.routed_norm,
                &self.latent_in,
            )?;
            self.encode_rmsnorm(
                &mut batch,
                &self.mtp_res,
                &mtp.attn_norm,
                &self.x_norm,
                self.cfg.dim,
                false,
            )?;
            let _ = batch.finish()?;
        }

        download_f32s_into(&self.router_logits, &mut self.host_router_logits)?;
        let (tid, biases) = {
            let mtp = self
                .mtp
                .as_ref()
                .ok_or_else(|| shape("nemochonk-mtp", "MTP head not loaded"))?;
            (mtp.moe.moe_table_id, mtp.moe.router_biases.clone())
        };
        let (topk_ids, topk_weights) = route_sigmoid_bias_topk(
            &self.host_router_logits,
            biases.as_deref(),
            self.cfg.moe_top_k,
            self.cfg.moe_routed_scale,
            self.cfg.router_bias_space,
        );
        let slot_ids = self.expert_cache.resolve_experts(
            self.archive.as_ref(),
            &self.expert_sources,
            tid,
            &topk_ids,
        )?;

        self.run_sparse_mqa(None, cur_mtp_pos)?;

        {
            let mut batch = self.dev.batch()?;
            let mtp = self
                .mtp
                .as_ref()
                .ok_or_else(|| shape("nemochonk-mtp", "MTP head not loaded"))?;
            let add_p = pack_u32s(&[dim]);
            batch.dispatch(&RawDispatch {
                pipeline: &self.pipes[P_VEC_ADD],
                grid: [dim.div_ceil(256), 1, 1],
                block: [256, 1, 1],
                args: &[
                    Arg::Buffer(&self.mtp_res),
                    Arg::Buffer(&self.mtp_res),
                    Arg::Buffer(&self.mixer_out),
                    Arg::Bytes(&add_p),
                ],
                threadgroup_mem: &[],
            })?;
            self.encode_rmsnorm(
                &mut batch,
                &self.mtp_res,
                &mtp.ffn_norm,
                &self.x_norm,
                self.cfg.dim,
                false,
            )?;
            let sh_h = (self.cfg.moe_expert_hidden_dim * self.cfg.moe_num_shared_experts) as u32;
            mtp.moe
                .shared
                .w1
                .encode_gemv(&mut batch, &self.pipes, &self.x_norm, &self.mlp_h)?;
            let elem_p = pack_u32s(&[sh_h, self.cfg.clamp_scale.to_bits()]);
            batch.dispatch(&RawDispatch {
                pipeline: &self.pipes[P_CLAMPED_RELU2],
                grid: [sh_h.div_ceil(256), 1, 1],
                block: [256, 1, 1],
                args: &[Arg::Buffer(&self.mlp_h), Arg::Bytes(&elem_p)],
                threadgroup_mem: &[],
            })?;
            mtp.moe.shared.w2.encode_gemv(
                &mut batch,
                &self.pipes,
                &self.mlp_h,
                &self.shared_out,
            )?;
            self.encode_routed_experts(&mut batch, &slot_ids, &topk_weights)?;
            self.encode_rmsnorm(
                &mut batch,
                &self.latent_acc,
                &mtp.moe.latent_norm,
                &self.latent_normed,
                self.cfg.moe_latent_dim,
                true,
            )?;
            mtp.moe.up_proj.encode_gemv(
                &mut batch,
                &self.pipes,
                &self.latent_normed,
                &self.routed_out,
            )?;
            batch.dispatch(&RawDispatch {
                pipeline: &self.pipes[P_VEC_ADD],
                grid: [dim.div_ceil(256), 1, 1],
                block: [256, 1, 1],
                args: &[
                    Arg::Buffer(&self.ffn_out),
                    Arg::Buffer(&self.routed_out),
                    Arg::Buffer(&self.shared_out),
                    Arg::Bytes(&add_p),
                ],
                threadgroup_mem: &[],
            })?;
            batch.dispatch(&RawDispatch {
                pipeline: &self.pipes[P_VEC_ADD],
                grid: [dim.div_ceil(256), 1, 1],
                block: [256, 1, 1],
                args: &[
                    Arg::Buffer(&self.mtp_res),
                    Arg::Buffer(&self.mtp_res),
                    Arg::Buffer(&self.ffn_out),
                    Arg::Bytes(&add_p),
                ],
                threadgroup_mem: &[],
            })?;
            self.encode_rmsnorm(
                &mut batch,
                &self.mtp_res,
                &mtp.final_norm,
                &self.mtp_hidden,
                self.cfg.dim,
                false,
            )?;
            self.lm_head.encode_gemv(
                &mut batch,
                &self.pipes,
                &self.mtp_hidden,
                &self.logits_out,
            )?;
            let _ = batch.finish()?;
        }

        let logits = download_f32s(&self.logits_out, self.cfg.vocab_size)?;
        self.mtp_pos += 1;
        self.mtp_valid_len = self.mtp_pos;
        Ok(logits)
    }

    /// Rewind the MTP KV position (clamped to `mtp_valid_len` so callers can
    /// never jump forward over unwritten MTP KV rows).
    pub fn set_mtp_pos(&mut self, pos: usize) {
        self.mtp_pos = pos.min(self.mtp_valid_len);
        self.mtp_valid_len = self.mtp_pos;
    }

    /// Capture a portable RAM snapshot of the trunk + MTP state.
    pub fn snapshot(&mut self) -> Result<NemoChonkStateSnapshot, Refusal> {
        let conv_len = (self.cfg.gdp_conv_kernel - 1)
            * (self.cfg.gdp_q_dim() + self.cfg.gdp_k_dim() + self.cfg.gdp_v_dim());
        let ssm_len = self.cfg.gdp_n_v_heads * self.cfg.gdp_v_head_dim * self.cfg.gdp_qk_head_dim;

        let mut gdp_conv = Vec::with_capacity(self.gdp_states.len());
        let mut gdp_ssm = Vec::with_capacity(self.gdp_states.len());
        for gs in &self.gdp_states {
            gdp_conv.push(download_f32s(&gs.conv_buf, conv_len)?);
            gdp_ssm.push(download_f32s(&gs.ssm, ssm_len)?);
        }

        let kv_words = self.pos * self.cfg.head_dim;
        let idx_words = self.pos * self.cfg.dsa_head_dim;
        let mut mqa_k = Vec::with_capacity(self.mqa_caches.len());
        let mut mqa_v = Vec::with_capacity(self.mqa_caches.len());
        let mut mqa_idx_k = Vec::with_capacity(self.mqa_caches.len());
        for mc in &self.mqa_caches {
            mqa_k.push(download_f32s(&mc.k, kv_words)?);
            mqa_v.push(download_f32s(&mc.v, kv_words)?);
            mqa_idx_k.push(match &mc.idx_k {
                Some(b) => Some(download_f32s(b, idx_words)?),
                None => None,
            });
        }

        let mtp_kv_words = self.mtp_pos * self.cfg.head_dim;
        let mtp_idx_words = self.mtp_pos * self.cfg.dsa_head_dim;
        let (mtp_k, mtp_v, mtp_idx_k) = match &self.mtp_mqa_cache {
            Some(mc) => (
                Some(download_f32s(&mc.k, mtp_kv_words)?),
                Some(download_f32s(&mc.v, mtp_kv_words)?),
                match &mc.idx_k {
                    Some(b) => Some(download_f32s(b, mtp_idx_words)?),
                    None => None,
                },
            ),
            None => (None, None, None),
        };
        let last_hidden = download_f32s(&self.hidden_out, self.cfg.dim)?;
        let mtp_hidden = download_f32s(&self.mtp_hidden, self.cfg.dim)?;

        Ok(NemoChonkStateSnapshot {
            pos: self.pos,
            mtp_pos: self.mtp_pos,
            gdp_conv,
            gdp_ssm,
            mqa_k,
            mqa_v,
            mqa_idx_k,
            mtp_k,
            mtp_v,
            mtp_idx_k,
            last_hidden,
            mtp_hidden,
        })
    }

    /// Restore a previously captured [`NemoChonkStateSnapshot`] bit-for-bit,
    /// validating every shape and optional cache presence BEFORE mutating any buffer.
    pub fn rewind(&mut self, snap: &NemoChonkStateSnapshot) -> Result<(), Refusal> {
        if snap.pos > self.max_ctx || snap.mtp_pos > self.max_ctx {
            return Err(shape(
                "nemochonk-rewind",
                "snapshot position exceeds max_ctx",
            ));
        }
        if snap.gdp_conv.len() != self.gdp_states.len()
            || snap.gdp_ssm.len() != self.gdp_states.len()
            || snap.mqa_k.len() != self.mqa_caches.len()
            || snap.mqa_v.len() != self.mqa_caches.len()
            || snap.mqa_idx_k.len() != self.mqa_caches.len()
            || snap.last_hidden.len() != self.cfg.dim
            || snap.mtp_hidden.len() != self.cfg.dim
        {
            return Err(shape("nemochonk-rewind", "snapshot layer count mismatch"));
        }
        let conv_len = (self.cfg.gdp_conv_kernel - 1)
            * (self.cfg.gdp_q_dim() + self.cfg.gdp_k_dim() + self.cfg.gdp_v_dim());
        let ssm_len = self.cfg.gdp_n_v_heads * self.cfg.gdp_v_head_dim * self.cfg.gdp_qk_head_dim;
        for i in 0..self.gdp_states.len() {
            if snap.gdp_conv[i].len() != conv_len || snap.gdp_ssm[i].len() != ssm_len {
                return Err(shape(
                    "nemochonk-rewind",
                    "snapshot GDP state length mismatch",
                ));
            }
        }
        let kv_words = snap
            .pos
            .checked_mul(self.cfg.head_dim)
            .ok_or(Refusal::Size)?;
        let idx_words = snap
            .pos
            .checked_mul(self.cfg.dsa_head_dim)
            .ok_or(Refusal::Size)?;
        for (i, mc) in self.mqa_caches.iter().enumerate() {
            if snap.mqa_k[i].len() != kv_words || snap.mqa_v[i].len() != kv_words {
                return Err(shape("nemochonk-rewind", "snapshot MQA KV length mismatch"));
            }
            match (&mc.idx_k, &snap.mqa_idx_k[i]) {
                (Some(_), Some(ik)) if ik.len() == idx_words => {}
                (None, None) => {}
                _ => {
                    return Err(shape(
                        "nemochonk-rewind",
                        "snapshot MQA indexer cache mismatch",
                    ));
                }
            }
        }
        let mtp_kv_words = snap
            .mtp_pos
            .checked_mul(self.cfg.head_dim)
            .ok_or(Refusal::Size)?;
        let mtp_idx_words = snap
            .mtp_pos
            .checked_mul(self.cfg.dsa_head_dim)
            .ok_or(Refusal::Size)?;
        match (
            &self.mtp_mqa_cache,
            &snap.mtp_k,
            &snap.mtp_v,
            &snap.mtp_idx_k,
        ) {
            (Some(mc), Some(k), Some(v), ik_opt) => {
                if k.len() != mtp_kv_words || v.len() != mtp_kv_words {
                    return Err(shape("nemochonk-rewind", "snapshot MTP KV length mismatch"));
                }
                match (&mc.idx_k, ik_opt) {
                    (Some(_), Some(ik)) if ik.len() == mtp_idx_words => {}
                    (None, None) => {}
                    _ => {
                        return Err(shape(
                            "nemochonk-rewind",
                            "snapshot MTP indexer cache mismatch",
                        ));
                    }
                }
            }
            (None, None, None, None) if snap.mtp_pos == 0 => {}
            _ => {
                return Err(shape(
                    "nemochonk-rewind",
                    "snapshot MTP cache presence mismatch",
                ));
            }
        }

        for (i, gs) in self.gdp_states.iter().enumerate() {
            upload_f32s_into(&gs.conv_buf, &snap.gdp_conv[i])?;
            upload_f32s_into(&gs.ssm, &snap.gdp_ssm[i])?;
        }
        for (i, mc) in self.mqa_caches.iter().enumerate() {
            upload_f32s_into(&mc.k, &snap.mqa_k[i])?;
            upload_f32s_into(&mc.v, &snap.mqa_v[i])?;
            if let (Some(ik_buf), Some(ik_src)) = (&mc.idx_k, &snap.mqa_idx_k[i]) {
                upload_f32s_into(ik_buf, ik_src)?;
            }
        }
        if let Some(mc) = &self.mtp_mqa_cache {
            if let (Some(k), Some(v)) = (&snap.mtp_k, &snap.mtp_v) {
                upload_f32s_into(&mc.k, k)?;
                upload_f32s_into(&mc.v, v)?;
            }
            if let (Some(ik_buf), Some(ik_src)) = (&mc.idx_k, &snap.mtp_idx_k) {
                upload_f32s_into(ik_buf, ik_src)?;
            }
        }
        upload_f32s_into(&self.hidden_out, &snap.last_hidden)?;
        upload_f32s_into(&self.mtp_hidden, &snap.mtp_hidden)?;
        self.pos = snap.pos;
        self.mtp_pos = snap.mtp_pos;
        self.mtp_valid_len = snap.mtp_pos;
        Ok(())
    }

    /// Capture lightweight speculative rollback snapshot (GDP states + positions + hidden).
    pub fn snapshot_speculative(&mut self) -> Result<NemoChonkSpecSnapshot, Refusal> {
        let conv_len = (self.cfg.gdp_conv_kernel - 1)
            * (self.cfg.gdp_q_dim() + self.cfg.gdp_k_dim() + self.cfg.gdp_v_dim());
        let ssm_len = self.cfg.gdp_n_v_heads * self.cfg.gdp_v_head_dim * self.cfg.gdp_qk_head_dim;
        let mut gdp_conv = Vec::with_capacity(self.gdp_states.len());
        let mut gdp_ssm = Vec::with_capacity(self.gdp_states.len());
        for gs in &self.gdp_states {
            gdp_conv.push(download_f32s(&gs.conv_buf, conv_len)?);
            gdp_ssm.push(download_f32s(&gs.ssm, ssm_len)?);
        }
        let last_hidden = download_f32s(&self.hidden_out, self.cfg.dim)?;
        let mtp_hidden = download_f32s(&self.mtp_hidden, self.cfg.dim)?;
        Ok(NemoChonkSpecSnapshot {
            pos: self.pos,
            mtp_pos: self.mtp_pos,
            gdp_conv,
            gdp_ssm,
            last_hidden,
            mtp_hidden,
        })
    }

    /// Restore a lightweight speculative rollback snapshot, refusing forward jumps
    /// beyond already-written KV rows.
    pub fn rewind_speculative(&mut self, snap: &NemoChonkSpecSnapshot) -> Result<(), Refusal> {
        if snap.pos > self.pos || snap.mtp_pos > self.mtp_valid_len {
            return Err(shape(
                "nemochonk-spec-rewind",
                "speculative snapshot cannot jump forward past valid KV rows",
            ));
        }
        if snap.pos > self.max_ctx || snap.mtp_pos > self.max_ctx {
            return Err(shape(
                "nemochonk-spec-rewind",
                "snapshot position exceeds max_ctx",
            ));
        }
        if snap.gdp_conv.len() != self.gdp_states.len()
            || snap.gdp_ssm.len() != self.gdp_states.len()
            || snap.last_hidden.len() != self.cfg.dim
            || snap.mtp_hidden.len() != self.cfg.dim
        {
            return Err(shape(
                "nemochonk-spec-rewind",
                "snapshot layer count mismatch",
            ));
        }
        let conv_len = (self.cfg.gdp_conv_kernel - 1)
            * (self.cfg.gdp_q_dim() + self.cfg.gdp_k_dim() + self.cfg.gdp_v_dim());
        let ssm_len = self.cfg.gdp_n_v_heads * self.cfg.gdp_v_head_dim * self.cfg.gdp_qk_head_dim;
        for i in 0..self.gdp_states.len() {
            if snap.gdp_conv[i].len() != conv_len || snap.gdp_ssm[i].len() != ssm_len {
                return Err(shape(
                    "nemochonk-spec-rewind",
                    "snapshot GDP state length mismatch",
                ));
            }
        }
        for (i, gs) in self.gdp_states.iter().enumerate() {
            upload_f32s_into(&gs.conv_buf, &snap.gdp_conv[i])?;
            upload_f32s_into(&gs.ssm, &snap.gdp_ssm[i])?;
        }
        upload_f32s_into(&self.hidden_out, &snap.last_hidden)?;
        upload_f32s_into(&self.mtp_hidden, &snap.mtp_hidden)?;
        self.pos = snap.pos;
        self.mtp_pos = snap.mtp_pos;
        self.mtp_valid_len = snap.mtp_pos;
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "unit test assertions")]
mod tests {
    use super::*;
    use crate::nemochonk::reference::{RefState, build_tiny_synthetic_model};

    fn open_metal_for_test() -> Option<Device> {
        if std::env::var_os("SLIPSTONE_REQUIRE_METAL").is_some() {
            Some(Device::open().unwrap())
        } else {
            Device::open().ok()
        }
    }

    #[test]
    fn metal_matches_cpu_reference_across_gdp_sdsa_shortcut_mxfp4_moe_and_mtp() {
        let Some(dev) = open_metal_for_test() else {
            return;
        };
        let model = build_tiny_synthetic_model();
        let mut cpu_st = RefState::new(&model.cfg);
        let mut gpu = NemoChonkMetalEngine::from_ref_model(dev, &model, 32).unwrap();

        let prompt = [1_u32, 7, 13, 21, 5, 19, 3]; // > dsa_topk=4!
        let mut max_diff = 0.0_f32;
        for &tok in &prompt {
            let cpu_logits = model.step(tok, &mut cpu_st).unwrap();
            let gpu_logits = gpu.step(tok).unwrap();
            assert_eq!(cpu_logits.len(), gpu_logits.len());
            for (&c, &g) in cpu_logits.iter().zip(&gpu_logits) {
                assert!(g.is_finite(), "non-finite Metal logit");
                max_diff = max_diff.max((c - g).abs());
            }
            let cpu_top = cpu_logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            let gpu_top = gpu_logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            assert_eq!(cpu_top, gpu_top, "Metal argmax mismatch at tok={tok}");
        }
        assert!(
            max_diff < 5e-4,
            "Metal vs CPU trunk max_diff too high: {max_diff}"
        );

        let mut h = cpu_st.last_hidden.clone();
        let mut mtp_max_diff = 0.0_f32;
        for step in 0..3 {
            let draft_tok = (step as u32) + 2;
            let (cpu_dl, next_h) = model.mtp_step(draft_tok, &h, &mut cpu_st).unwrap();
            let gpu_dl = gpu.mtp_step(draft_tok, step == 0).unwrap();
            for (&c, &g) in cpu_dl.iter().zip(&gpu_dl) {
                assert!(g.is_finite(), "non-finite Metal MTP logit");
                mtp_max_diff = mtp_max_diff.max((c - g).abs());
            }
            h = next_h;
        }
        assert!(
            mtp_max_diff < 5e-4,
            "Metal vs CPU MTP max_diff too high: {mtp_max_diff}"
        );

        // Bit-exact snapshot + rewind verification on Apple Silicon Metal 4!
        let snap = gpu.snapshot().unwrap();
        let after_a = gpu.step(11).unwrap();
        let _ = gpu.step(17).unwrap();
        gpu.rewind(&snap).unwrap();
        let after_b = gpu.step(11).unwrap();
        assert_eq!(after_a, after_b, "Metal snapshot/rewind must be bit-exact!");

        // Chained MTP snapshot/rewind must preserve `mtp_hidden` bit-for-bit!
        let mtp_snap = gpu.snapshot().unwrap();
        let m1 = gpu.mtp_step(9, false).unwrap();
        gpu.rewind(&mtp_snap).unwrap();
        let m2 = gpu.mtp_step(9, false).unwrap();
        assert_eq!(
            m1, m2,
            "Metal chained MTP snapshot/rewind must be bit-exact!"
        );

        // Fail-closed validation: truncated inner slice & forward speculative jump.
        let mut bad_snap = mtp_snap.clone();
        bad_snap.mqa_k[0].pop();
        assert!(gpu.rewind(&bad_snap).is_err());

        let cur_pos = gpu.pos();
        let mut fwd_spec = gpu.snapshot_speculative().unwrap();
        fwd_spec.pos = cur_pos + 1;
        assert!(gpu.rewind_speculative(&fwd_spec).is_err());

        // `set_mtp_pos` clamps to valid length (never jumps forward over unwritten rows).
        let before_mtp = gpu.mtp_pos();
        gpu.set_mtp_pos(999);
        assert_eq!(gpu.mtp_pos(), before_mtp);
    }

    #[test]
    fn metal_prefill_token_matches_step_and_lru_failure_is_transactional() {
        let Some(dev) = open_metal_for_test() else {
            return;
        };
        let model = build_tiny_synthetic_model();
        let mut eng_step = NemoChonkMetalEngine::from_ref_model(dev, &model, 32).unwrap();
        let dev2 = Device::open().unwrap();
        let mut eng_pre = NemoChonkMetalEngine::from_ref_model(dev2, &model, 32).unwrap();

        let prompt = [1_u32, 7, 13, 21, 5];
        for &tok in &prompt {
            let _ = eng_step.step(tok).unwrap();
            eng_pre.prefill_token(tok).unwrap();
        }
        let d_step = eng_step.mtp_step(4, true).unwrap();
        let d_pre = eng_pre.mtp_step(4, true).unwrap();
        assert_eq!(
            d_step, d_pre,
            "Metal prefill_token must leave identical hidden_out to step"
        );

        // Failed LRU resolve (out-of-range expert ID) must NOT poison existing mappings.
        let before_map = eng_step.expert_cache.key_to_slot.clone();
        let before_res = eng_step.expert_cache.stats.resident_slots;
        let bad = eng_step
            .expert_cache
            .resolve_experts(None, &eng_step.expert_sources, 0, &[9999]);
        assert!(bad.is_err());
        assert_eq!(eng_step.expert_cache.key_to_slot, before_map);
        assert_eq!(eng_step.expert_cache.stats.resident_slots, before_res);
    }

    #[test]
    fn metal_exceptional_ue8m0_e4m3fn_nan_and_gdp_softplus_underflow_match_cpu() {
        let Some(dev) = open_metal_for_test() else {
            return;
        };
        let pipes = compile_pipes(&dev).unwrap();
        let mut total = 0_u64;

        // 1) MXFP8 GEMV: UE8M0 = 0xff -> NaN, E4M3FN = 0x7f -> NaN.
        let qw = vec![0x38_u8; 32]; // 1.0 in E4M3FN
        let qs_nan = vec![0xff_u8; 1]; // UE8M0 NaN
        let x = vec![1.0_f32; 32];
        let d_qw = upload_bytes(&dev, &qw, &mut total).unwrap();
        let d_qs = upload_bytes(&dev, &qs_nan, &mut total).unwrap();
        let d_x = upload_f32s(&dev, &x, &mut total).unwrap();
        let d_y = alloc_buf(&dev, 4, &mut total).unwrap();
        let p = pack_u32s(&[1, 32]);
        let mut batch = dev.batch().unwrap();
        batch
            .dispatch(&RawDispatch {
                pipeline: &pipes[P_MXFP8_GEMV],
                grid: [1, 1, 1],
                block: [32, 1, 1],
                args: &[
                    Arg::Buffer(&d_qw),
                    Arg::Buffer(&d_qs),
                    Arg::Buffer(&d_x),
                    Arg::Buffer(&d_y),
                    Arg::Bytes(&p),
                ],
                threadgroup_mem: &[],
            })
            .unwrap();
        let _ = batch.finish().unwrap();
        let y_ue8_nan = download_f32s(&d_y, 1).unwrap()[0];
        assert!(
            y_ue8_nan.is_nan(),
            "UE8M0=0xff must produce NaN, got {y_ue8_nan}"
        );

        let mut qw_nan = vec![0x00_u8; 32];
        qw_nan[0] = 0x7f; // E4M3FN NaN
        let qs_one = vec![127_u8; 1];
        let d_qw2 = upload_bytes(&dev, &qw_nan, &mut total).unwrap();
        let d_qs2 = upload_bytes(&dev, &qs_one, &mut total).unwrap();
        let mut batch = dev.batch().unwrap();
        batch
            .dispatch(&RawDispatch {
                pipeline: &pipes[P_MXFP8_GEMV],
                grid: [1, 1, 1],
                block: [32, 1, 1],
                args: &[
                    Arg::Buffer(&d_qw2),
                    Arg::Buffer(&d_qs2),
                    Arg::Buffer(&d_x),
                    Arg::Buffer(&d_y),
                    Arg::Bytes(&p),
                ],
                threadgroup_mem: &[],
            })
            .unwrap();
        let _ = batch.finish().unwrap();
        let y_fp8_nan = download_f32s(&d_y, 1).unwrap()[0];
        assert!(
            y_fp8_nan.is_nan(),
            "E4M3FN=0x7f must produce NaN, got {y_fp8_nan}"
        );

        // 2) GDP softplus underflow: x_sp = -17.0, A_log = 15.0 => -exp(15)*softplus(-17) ≈ -0.1353
        //    (naive log(1 + exp(-17)) in FP32 rounds to 0.0 -> g = 1.0 instead of ~0.8734!).
        let qk_d = 4_usize;
        let v_d = 1_usize;
        let q = vec![1.0_f32, 0.0, 0.0, 0.0];
        let k = vec![0.0_f32; 4 * 3];
        let v = vec![0.0_f32; 3];
        let decay = vec![-17.0_f32];
        let beta = vec![0.0_f32; 3];
        let a_log = vec![15.0_f32];
        let dt_bias = vec![0.0_f32];
        let ssm_init = vec![1.0_f32, 0.0, 0.0, 0.0];

        let d_q = upload_f32s(&dev, &q, &mut total).unwrap();
        let d_k = upload_f32s(&dev, &k, &mut total).unwrap();
        let d_v = upload_f32s(&dev, &v, &mut total).unwrap();
        let d_dec = upload_f32s(&dev, &decay, &mut total).unwrap();
        let d_bet = upload_f32s(&dev, &beta, &mut total).unwrap();
        let d_al = upload_f32s(&dev, &a_log, &mut total).unwrap();
        let d_db = upload_f32s(&dev, &dt_bias, &mut total).unwrap();
        let d_ssm = upload_f32s(&dev, &ssm_init, &mut total).unwrap();
        let d_out = alloc_buf(&dev, 4, &mut total).unwrap();
        let rec_p = pack_u32s(&[1, qk_d as u32, v_d as u32, 3, 0, 0]);
        let mut batch = dev.batch().unwrap();
        batch
            .dispatch(&RawDispatch {
                pipeline: &pipes[P_GDP_RECUR_H3],
                grid: [1, 1, 1],
                block: [32, 1, 1],
                args: &[
                    Arg::Buffer(&d_q),
                    Arg::Buffer(&d_k),
                    Arg::Buffer(&d_v),
                    Arg::Buffer(&d_dec),
                    Arg::Buffer(&d_bet),
                    Arg::Buffer(&d_al),
                    Arg::Buffer(&d_db),
                    Arg::Buffer(&d_ssm),
                    Arg::Buffer(&d_out),
                    Arg::Bytes(&rec_p),
                ],
                threadgroup_mem: &[],
            })
            .unwrap();
        let _ = batch.finish().unwrap();
        let got = download_f32s(&d_out, 1).unwrap()[0];
        let expected =
            ((qk_d as f64).powf(-0.5) * (-15.0_f64.exp() * (-17.0_f64).exp().ln_1p()).exp()) as f32;
        assert!(
            (got - expected).abs() < 1e-4,
            "GDP softplus extreme-negative mismatch: got {got}, expected {expected}"
        );
    }

    #[test]
    fn metal_bf16_and_mxfp8_gemv_match_cpu_exact() {
        use crate::nemochonk::quant::{
            dot_bf16_row_f32, dot_mxfp8_row_f32, f32_to_bf16, fp8_e4m3_lut,
            quantize_bf16_to_mxfp8_with_qscale,
        };
        let Some(dev) = open_metal_for_test() else {
            return;
        };
        let pipes = compile_pipes(&dev).unwrap();
        let mut total = 0_u64;

        let rows = 8_usize;
        let cols = 128_usize;
        let mut bf16_bytes = Vec::with_capacity(rows * cols * 2);
        let mut qscale_bytes = Vec::with_capacity(rows * (cols / 32) * 4);
        for r in 0..rows {
            for b in 0..(cols / 32) {
                let sc = match (r + b) % 3 {
                    0 => 0.125_f32,
                    1 => 0.5_f32,
                    _ => 2.0_f32,
                };
                qscale_bytes.extend_from_slice(&sc.to_le_bytes());
                for j in 0..32 {
                    let v = (((r * 17 + b * 7 + j) as f32) - 40.5) * 0.05 * sc;
                    bf16_bytes.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
                }
            }
        }
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) - 63.5) * 0.03).collect();
        let (qw, qs) =
            quantize_bf16_to_mxfp8_with_qscale(&bf16_bytes, &qscale_bytes, rows, cols).unwrap();

        let d_bf = upload_bytes(&dev, &bf16_bytes, &mut total).unwrap();
        let d_qw = upload_bytes(&dev, &qw, &mut total).unwrap();
        let d_qs = upload_bytes(&dev, &qs, &mut total).unwrap();
        let d_x = upload_f32s(&dev, &x, &mut total).unwrap();
        let d_y1 = alloc_buf(&dev, rows * 4, &mut total).unwrap();
        let d_y2 = alloc_buf(&dev, rows * 4, &mut total).unwrap();

        let params = pack_u32s(&[rows as u32, cols as u32]);
        let mut batch = dev.batch().unwrap();
        batch
            .dispatch(&RawDispatch {
                pipeline: &pipes[P_BF16_GEMV],
                grid: [rows as u32, 1, 1],
                block: [32, 1, 1],
                args: &[
                    Arg::Buffer(&d_bf),
                    Arg::Buffer(&d_x),
                    Arg::Buffer(&d_y1),
                    Arg::Bytes(&params),
                ],
                threadgroup_mem: &[],
            })
            .unwrap();
        batch
            .dispatch(&RawDispatch {
                pipeline: &pipes[P_MXFP8_GEMV],
                grid: [rows as u32, 1, 1],
                block: [32, 1, 1],
                args: &[
                    Arg::Buffer(&d_qw),
                    Arg::Buffer(&d_qs),
                    Arg::Buffer(&d_x),
                    Arg::Buffer(&d_y2),
                    Arg::Bytes(&params),
                ],
                threadgroup_mem: &[],
            })
            .unwrap();
        let _ = batch.finish().unwrap();

        let y_bf = download_f32s(&d_y1, rows).unwrap();
        let y_mx = download_f32s(&d_y2, rows).unwrap();
        let lut = fp8_e4m3_lut();
        for r in 0..rows {
            let cpu_bf = dot_bf16_row_f32(&bf16_bytes[r * cols * 2..(r + 1) * cols * 2], &x);
            let cpu_mx = dot_mxfp8_row_f32(
                &qw[r * cols..(r + 1) * cols],
                &qs[r * (cols / 32)..(r + 1) * (cols / 32)],
                &x,
                &lut,
            );
            assert!((y_bf[r] - cpu_bf).abs() < 1e-4);
            assert!((y_mx[r] - cpu_mx).abs() < 1e-4);
        }
    }
}
