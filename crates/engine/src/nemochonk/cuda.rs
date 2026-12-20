//! Safe-Rust NVIDIA CUDA PTX (`sm_80`) runtime for **`NemoChonk-Nano-95B-A7B`**
//! (`Mistral 5 Preview` / `mistral_large5`).
//!
//! Architecture highlights:
//! - **Zero-dependency PTX 7.8 JIT** via [`crate::ffi::cuda`] (all 20 kernels in
//!   [`super::ptx`], verified by `tests/kernel_verify.rs`).
//! - **Zero-VRAM host `pread` `tok_embeddings`** (`6 KiB`/token read directly
//!   from the open `O_NOFOLLOW` safetensors shard, saving `1.50 GiB` of VRAM).
//! - **MXFP8 / BF16 GPU-resident text spine** (`~6.85 GiB` with on-the-fly
//!   `qscale_weight` -> MXFP8 compression, or `~9.61 GiB` in pure BF16) packed
//!   into 256-byte-aligned `SlabArena` slabs (`<= 1 GiB` per slab, with
//!   dedicated slabs for single oversized tensors such as the `1.50 GiB` BF16
//!   `output.weight` LM head).
//! - **Bounded GPU VRAM Expert LRU Cache (`--expert-vram-mib`)** holding up to
//!   `~2,000+` hot MXFP4 routed experts (`3.1875 MiB` each) in GDDR7.
//! - **Shortcut MoE Async PCIe 5.0 DMA Prefetch:** top-10 router scores execute
//!   *before* the block's GDP/SDSA mixer; any LRU cache-miss experts are `pread`
//!   into page-locked [`PinnedBytes`] and uploaded via `cuMemcpyHtoDAsync_v2` on
//!   a dedicated `copy_stream` while `compute_stream` runs GDP/SDSA + shared
//!   expert, joined GPU-side via `Stream::wait_event` with zero host stall!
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
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::struct_field_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "GPU tensor indexing and launch dimensions are statically validated against NemoChonkConfig"
)]

use std::collections::HashMap;
use std::fmt;
use std::path::Path;

use crate::Refusal;
use crate::ffi::cuda::{
    ApprovedPtx, Arg, Buffer, Context, Event, Function, KernelParam, LaunchDims, Module,
    PinnedBytes, Stream,
};
use crate::inkling2::{EntrySpec, parse_entries, shape};

/// 256-byte-aligned multi-slab device weight arena builder (`<= 1 GiB` slabs,
/// giving any single tensor larger than `slab_cap` its own dedicated slab).
struct SlabPlan {
    slab_cap: usize,
    slab_sizes: Vec<usize>,
    entries: Vec<(usize, usize, usize)>,
}

impl SlabPlan {
    const fn new(slab_cap: usize) -> Self {
        Self {
            slab_cap,
            slab_sizes: Vec::new(),
            entries: Vec::new(),
        }
    }

    fn reserve(&mut self, bytes: usize) -> Result<usize, Refusal> {
        if bytes == 0 {
            return Err(Refusal::Size);
        }
        let aligned = (bytes.checked_add(255).ok_or(Refusal::Size)?) & !255;
        let idx = if let Some((si, cur)) = self
            .slab_sizes
            .iter_mut()
            .enumerate()
            .last()
            .filter(|(_, cur)| cur.checked_add(aligned).is_some_and(|n| n <= self.slab_cap))
        {
            let off = *cur;
            *cur += aligned;
            let id = self.entries.len();
            self.entries.push((si, off, bytes));
            id
        } else {
            let si = self.slab_sizes.len();
            self.slab_sizes.push(aligned);
            let id = self.entries.len();
            self.entries.push((si, 0, bytes));
            id
        };
        Ok(idx)
    }

    fn allocate(self, ctx: &Context) -> Result<SlabArena, Refusal> {
        let mut slabs = Vec::with_capacity(self.slab_sizes.len());
        for sz in self.slab_sizes {
            slabs.push(ctx.alloc(sz)?);
        }
        Ok(SlabArena {
            slabs,
            entries: self.entries,
        })
    }
}

struct SlabArena {
    slabs: Vec<Buffer>,
    entries: Vec<(usize, usize, usize)>,
}

impl SlabArena {
    fn buf(&self, id: usize) -> Result<Buffer, Refusal> {
        let (si, off, bytes) = self.entries[id];
        self.slabs[si].subslice(off, bytes)
    }
}

use super::config::{
    BlockSpec, FfnKind, MixerKind, NemoChonkArchive, NemoChonkConfig, TensorDtype, TensorLoc,
};
use super::ptx;
use super::quant::{bf16_to_f32, quantize_bf16_to_mxfp8_with_qscale};
use super::reference::{
    RefFfn, RefLinear, RefMixer, RefModel, RefShortcutMoe, RefSparseMqaWeights,
    route_sigmoid_bias_topk,
};

use KernelParam::{F32, Pointer as P, U32};

/// Arena slab ceiling (`1 GiB`).
const ARENA_SLAB_BYTES: usize = 1 << 30;

/// Approved PTX module for all 20 `NemoChonk` CUDA kernels.
pub const NEMOCHONK_PTX: ApprovedPtx = ApprovedPtx::new("nemochonk-v1", ptx::TEXT);

/// Every `.entry` of [`NEMOCHONK_PTX`], in exact source order.
pub const NEMOCHONK_ENTRIES: [EntrySpec; 20] = [
    EntrySpec {
        name: "nc_bf16_gemv_f32",
        params: &[P, P, P, U32, U32],
    },
    EntrySpec {
        name: "nc_f32_gemv_f32",
        params: &[P, P, P, U32, U32],
    },
    EntrySpec {
        name: "nc_mxfp8_gemv_f32",
        params: &[P, P, P, P, U32, U32],
    },
    EntrySpec {
        name: "nc_mxfp4_gemv_f32",
        params: &[P, P, P, P, U32, U32, F32],
    },
    EntrySpec {
        name: "nc_mxfp4_w2_accum_f32",
        params: &[P, P, P, P, U32, U32, F32, U32],
    },
    EntrySpec {
        name: "nc_wide_read_rmsnorm_f32",
        params: &[P, P, P, P, U32, U32, F32],
    },
    EntrySpec {
        name: "nc_wide_write_f32",
        params: &[P, P, P, P, U32, U32, F32],
    },
    EntrySpec {
        name: "nc_rmsnorm_f32",
        params: &[P, P, P, U32, F32, U32],
    },
    EntrySpec {
        name: "nc_layernorm_f32",
        params: &[P, P, P, P, U32, F32],
    },
    EntrySpec {
        name: "nc_clamped_relu2_f32",
        params: &[P, U32, F32],
    },
    EntrySpec {
        name: "nc_gdp_conv1d_silu_f32",
        params: &[P, P, P, P, P, P, P, P, P, P, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "nc_gdp_recur_h3_f32",
        params: &[P, P, P, P, P, P, P, P, P, U32, U32, U32, U32, U32, F32],
    },
    EntrySpec {
        name: "nc_gdp_gated_rmsnorm_f32",
        params: &[P, P, P, P, U32, U32, F32],
    },
    EntrySpec {
        name: "nc_dsa_indexer_scores_f32",
        params: &[P, P, P, P, U32, U32, U32, F32],
    },
    EntrySpec {
        name: "nc_sdsa_mqa_attn_f32",
        params: &[P, P, P, P, P, U32, U32, U32, U32, F32],
    },
    EntrySpec {
        name: "nc_vec_add_f32",
        params: &[P, P, P, U32],
    },
    EntrySpec {
        name: "nc_eh_concat_f32",
        params: &[P, P, P, U32],
    },
    EntrySpec {
        name: "nc_init_streams_f32",
        params: &[P, P, U32, U32],
    },
    EntrySpec {
        name: "nc_store_kv_row_f32",
        params: &[P, P, P, P, U32, U32],
    },
    EntrySpec {
        name: "nc_store_idx_k_f32",
        params: &[P, P, U32, U32],
    },
];

/// Compiled handles to all 20 NemoChonk CUDA kernels.
pub struct NemoChonkCudaKernels {
    _module: Module,
    bf16_gemv: Function,
    f32_gemv: Function,
    mxfp8_gemv: Function,
    mxfp4_gemv: Function,
    mxfp4_w2_accum: Function,
    wide_read_rmsnorm: Function,
    wide_write: Function,
    rmsnorm: Function,
    layernorm: Function,
    clamped_relu2: Function,
    gdp_conv1d_silu: Function,
    gdp_recur_h3: Function,
    gdp_gated_rmsnorm: Function,
    dsa_indexer_scores: Function,
    sdsa_mqa_attn: Function,
    vec_add: Function,
    eh_concat: Function,
    init_streams: Function,
    store_kv_row: Function,
    store_idx_k: Function,
}

impl fmt::Debug for NemoChonkCudaKernels {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("NemoChonkCudaKernels(20)")
    }
}

impl NemoChonkCudaKernels {
    /// Load and JIT-compile [`NEMOCHONK_PTX`] on `ctx`.
    pub fn load(ctx: &Context) -> Result<Self, Refusal> {
        let parsed = parse_entries(NEMOCHONK_PTX.text())?;
        if parsed.len() != NEMOCHONK_ENTRIES.len() {
            return Err(shape(
                "nemochonk-ptx",
                format!(
                    "PTX entry count {} != expected {}",
                    parsed.len(),
                    NEMOCHONK_ENTRIES.len()
                ),
            ));
        }
        for ((pname, pparams), spec) in parsed.iter().zip(&NEMOCHONK_ENTRIES) {
            if pname != spec.name || pparams.as_slice() != spec.params {
                return Err(shape(
                    "nemochonk-ptx",
                    format!("PTX entry signature mismatch on {pname} vs {}", spec.name),
                ));
            }
        }
        let module = ctx.load_approved(&NEMOCHONK_PTX)?;
        let mut fns = Vec::with_capacity(NEMOCHONK_ENTRIES.len());
        for spec in &NEMOCHONK_ENTRIES {
            fns.push(module.function_typed(spec.name, spec.params.to_vec())?);
        }
        let mut take = |name: &str| -> Result<Function, Refusal> {
            let pos = fns
                .iter()
                .position(|f| f.name() == name)
                .ok_or_else(|| shape("nemochonk-ptx", format!("missing entry {name}")))?;
            Ok(fns.remove(pos))
        };
        Ok(Self {
            bf16_gemv: take("nc_bf16_gemv_f32")?,
            f32_gemv: take("nc_f32_gemv_f32")?,
            mxfp8_gemv: take("nc_mxfp8_gemv_f32")?,
            mxfp4_gemv: take("nc_mxfp4_gemv_f32")?,
            mxfp4_w2_accum: take("nc_mxfp4_w2_accum_f32")?,
            wide_read_rmsnorm: take("nc_wide_read_rmsnorm_f32")?,
            wide_write: take("nc_wide_write_f32")?,
            rmsnorm: take("nc_rmsnorm_f32")?,
            layernorm: take("nc_layernorm_f32")?,
            clamped_relu2: take("nc_clamped_relu2_f32")?,
            gdp_conv1d_silu: take("nc_gdp_conv1d_silu_f32")?,
            gdp_recur_h3: take("nc_gdp_recur_h3_f32")?,
            gdp_gated_rmsnorm: take("nc_gdp_gated_rmsnorm_f32")?,
            dsa_indexer_scores: take("nc_dsa_indexer_scores_f32")?,
            sdsa_mqa_attn: take("nc_sdsa_mqa_attn_f32")?,
            vec_add: take("nc_vec_add_f32")?,
            eh_concat: take("nc_eh_concat_f32")?,
            init_streams: take("nc_init_streams_f32")?,
            store_kv_row: take("nc_store_kv_row_f32")?,
            store_idx_k: take("nc_store_idx_k_f32")?,
            _module: module,
        })
    }
}

/// Loader options for [`NemoChonkCudaEngine`].
#[derive(Clone, Copy, Debug)]
pub struct NemoChonkCudaOpts {
    /// Maximum context length (tokens) allocated for Sparse MQA KV + DSA indexer caches.
    pub max_ctx: usize,
    /// Use on-the-fly MXFP8 (`qscale_weight`) quantization for eligible spine
    /// linears (`true` saves `~1.05 GiB` VRAM and boosts decode bandwidth).
    pub use_mxfp8_spine: bool,
    /// VRAM budget in MiB for the bounded GPU MXFP4 Expert LRU cache
    /// (`0` = auto-size from free GPU VRAM minus `1536 MiB` safety headroom).
    pub expert_vram_mib: usize,
    /// Whether to load the optional Depth-3 MoE+SDSA MTP head (`mtp_layers.0`).
    pub load_mtp: bool,
}

impl Default for NemoChonkCudaOpts {
    fn default() -> Self {
        Self {
            max_ctx: 4096,
            use_mxfp8_spine: true,
            expert_vram_mib: 0,
            load_mtp: true,
        }
    }
}

pub use crate::nemochonk::ExpertCacheStats;

/// A GPU-resident linear weight matrix (F32, BF16, or MXFP8).
enum DevLinear {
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

impl DevLinear {
    fn launch_gemv(
        &self,
        k: &NemoChonkCudaKernels,
        stream: &Stream,
        x: &Buffer,
        y: &Buffer,
    ) -> Result<(), Refusal> {
        match self {
            Self::F32 { w, rows, cols } => k.f32_gemv.launch_on(
                Some(stream),
                *rows as u32,
                32,
                &[
                    Arg::Buffer(w),
                    Arg::Buffer(x),
                    Arg::Buffer(y),
                    Arg::U32(*rows as u32),
                    Arg::U32(*cols as u32),
                ],
            ),
            Self::Bf16 { w, rows, cols } => k.bf16_gemv.launch_on(
                Some(stream),
                *rows as u32,
                32,
                &[
                    Arg::Buffer(w),
                    Arg::Buffer(x),
                    Arg::Buffer(y),
                    Arg::U32(*rows as u32),
                    Arg::U32(*cols as u32),
                ],
            ),
            Self::MxFp8 { w, s, rows, cols } => k.mxfp8_gemv.launch_on(
                Some(stream),
                *rows as u32,
                32,
                &[
                    Arg::Buffer(w),
                    Arg::Buffer(s),
                    Arg::Buffer(x),
                    Arg::Buffer(y),
                    Arg::U32(*rows as u32),
                    Arg::U32(*cols as u32),
                ],
            ),
        }
    }
}

struct DevWideConn {
    read_logit: Buffer,
    write_logit: Buffer,
    retention_logit: Buffer,
}

struct DevGdp {
    wq: DevLinear,
    wk: DevLinear,
    wv: DevLinear,
    wo_gate: DevLinear,
    w_decay: DevLinear,
    w_beta: DevLinear,
    wo: DevLinear,
    q_conv1d: Buffer,
    k_conv1d: Buffer,
    v_conv1d: Buffer,
    a_log: Buffer,
    dt_bias: Buffer,
    o_norm: Buffer,
}

struct DevIndexer {
    q_input_norm_w: Buffer,
    q_input_norm_b: Buffer,
    wq_b: DevLinear,
    wk: DevLinear,
    weights_proj: DevLinear,
    k_norm_w: Buffer,
    k_norm_b: Buffer,
}

struct DevSparseMqa {
    wq: DevLinear,
    wk: DevLinear,
    wv: DevLinear,
    wo: DevLinear,
    indexer: Option<DevIndexer>,
}

enum DevMixer {
    Gdp(DevGdp),
    SparseMqa(DevSparseMqa),
}

struct DevDenseMlp {
    w1: DevLinear,
    w2: DevLinear,
}

/// Source descriptor for one routed MXFP4 expert (`(moe_slot_id, expert_id)`).
#[derive(Clone)]
enum ExpertSource {
    /// On-disk safetensors byte locations (`w1`, `w1_scale`, `w2`, `w2_scale`).
    Archive {
        w1: TensorLoc,
        w1_s: TensorLoc,
        w2: TensorLoc,
        w2_s: TensorLoc,
    },
    /// In-memory packed MXFP4 bytes (for synthetic CPU-vs-CUDA parity tests).
    InMem {
        w1: Vec<u8>,
        w1_s: Vec<u8>,
        w2: Vec<u8>,
        w2_s: Vec<u8>,
    },
}

struct DevShortcutMoe {
    /// Unique ordinal across trunk MoE layers (`0..num_moe_layers`) and MTP (`num_moe_layers`).
    moe_table_id: usize,
    shortcut_read_logit: Option<Buffer>,
    shortcut_norm: Buffer,
    gate: DevLinear,
    router_biases: Option<Vec<f32>>,
    down_proj: DevLinear,
    latent_norm: Buffer,
    up_proj: DevLinear,
    shared: DevDenseMlp,
}

enum DevFfn {
    None,
    Dense(DevDenseMlp),
    ShortcutMoE(DevShortcutMoe),
}

struct DevBlock {
    spec: BlockSpec,
    attn_norm: Buffer,
    attn_conn: DevWideConn,
    mixer: DevMixer,
    ffn_norm: Option<Buffer>,
    ffn_conn: Option<DevWideConn>,
    ffn: DevFfn,
}

struct DevMtp {
    norm_e: Buffer,
    norm_h: Buffer,
    eh_proj: DevLinear,
    attn_norm: Buffer,
    attn: DevSparseMqa,
    ffn_norm: Buffer,
    moe: DevShortcutMoe,
    final_norm: Buffer,
}

/// Host embedding source (either zero-VRAM safetensors `pread` or in-memory FP32).
enum EmbedSource {
    Archive { loc: TensorLoc, row_bytes: usize },
    InMemF32(Vec<f32>),
}

/// One GPU VRAM slot inside the bounded MXFP4 Expert LRU Cache.
struct VramExpertSlot {
    /// Packed `w1` (`[exp_hidden, latent / 2]`)
    w1: Buffer,
    /// `w1` `UE8M0` scales (`[exp_hidden, latent / 32]`)
    w1_s: Buffer,
    /// Packed `w2` (`[latent, exp_hidden / 2]`)
    w2: Buffer,
    /// `w2` `UE8M0` scales (`[latent, exp_hidden / 32]`)
    w2_s: Buffer,
    /// Currently resident `(moe_table_id, expert_id)`, if occupied.
    key: Option<(usize, usize)>,
    /// Monotonic LRU tick of last use.
    last_used: u64,
}

/// Deferred expert-cache metadata commit waiting for GPU DMA completion to be
/// host-confirmed via `compute_stream.wait_event(copy_done)` + `compute_stream.synchronize()`.
struct PendingExpertCommit {
    next_tick: u64,
    hit_slots: Vec<usize>,
    assigned_slots: Vec<(usize, usize)>,
    moe_table_id: usize,
    packed_bytes: usize,
}

/// Bounded GPU VRAM Expert LRU Cache + pinned PCIe 5.0 async DMA staging ring.
struct ExpertLruCache {
    _backing_slabs: Vec<Buffer>,
    slots: Vec<VramExpertSlot>,
    key_to_slot: HashMap<(usize, usize), usize>,
    tick: u64,
    pending_commit: Option<PendingExpertCommit>,
    /// Per-slot pinned host buffers (`top_k` slots, each `packed_expert_bytes`) for async DMA!
    pinned_staging: Vec<PinnedBytes>,
    /// Disjoint host read buffers (`top_k` slots) for lock-free parallel `pread` of cache misses!
    host_scratches: Vec<Vec<u8>>,
    w1_bytes: usize,
    w1_s_bytes: usize,
    w2_bytes: usize,
    w2_s_bytes: usize,
    stats: ExpertCacheStats,
}

impl ExpertLruCache {
    fn new(ctx: &Context, cfg: &NemoChonkConfig, capacity_slots: usize) -> Result<Self, Refusal> {
        let cap = capacity_slots.max(cfg.moe_top_k);
        let w1_bytes = cfg.moe_expert_hidden_dim * (cfg.moe_latent_dim / 2);
        let w1_s_bytes = cfg.moe_expert_hidden_dim * (cfg.moe_latent_dim / 32);
        let w2_bytes = cfg.moe_latent_dim * (cfg.moe_expert_hidden_dim / 2);
        let w2_s_bytes = cfg.moe_latent_dim * (cfg.moe_expert_hidden_dim / 32);
        let align256 = |n: usize| (n + 255) & !255;
        let off_w1 = 0_usize;
        let off_w1_s = align256(off_w1 + w1_bytes);
        let off_w2 = align256(off_w1_s + w1_s_bytes);
        let off_w2_s = align256(off_w2 + w2_bytes);
        let slot_stride = align256(off_w2_s + w2_s_bytes);

        let slots_per_slab = (ARENA_SLAB_BYTES / slot_stride).max(1);
        let mut backing_slabs = Vec::new();
        let mut slots = Vec::with_capacity(cap);
        let mut remaining = cap;
        while remaining > 0 {
            let take = remaining.min(slots_per_slab);
            let slab = ctx.alloc(take * slot_stride)?;
            for i in 0..take {
                let base = i * slot_stride;
                slots.push(VramExpertSlot {
                    w1: slab.subslice(base + off_w1, w1_bytes)?,
                    w1_s: slab.subslice(base + off_w1_s, w1_s_bytes)?,
                    w2: slab.subslice(base + off_w2, w2_bytes)?,
                    w2_s: slab.subslice(base + off_w2_s, w2_s_bytes)?,
                    key: None,
                    last_used: 0,
                });
            }
            backing_slabs.push(slab);
            remaining -= take;
        }

        // Allocate one pinned host staging buffer + one disjoint host scratch per
        // active expert (`top_k`), sized to hold contiguous `[w1 | w1_s | w2 | w2_s]`.
        let packed_expert_bytes = w1_bytes + w1_s_bytes + w2_bytes + w2_s_bytes;
        let mut pinned_staging = Vec::with_capacity(cfg.moe_top_k);
        let mut host_scratches = Vec::with_capacity(cfg.moe_top_k);
        for _ in 0..cfg.moe_top_k {
            pinned_staging.push(ctx.pinned(packed_expert_bytes)?);
            host_scratches.push(vec![0_u8; packed_expert_bytes]);
        }

        Ok(Self {
            _backing_slabs: backing_slabs,
            slots,
            key_to_slot: HashMap::with_capacity(cap),
            tick: 0,
            pending_commit: None,
            pinned_staging,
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

    /// Abort any uncommitted asynchronous DMA upload, waiting for `copy_stream`
    /// to drain and invalidating every victim slot whose VRAM buffers were touched.
    fn abort_pending(&mut self, copy_stream: &Stream) {
        let Some(pending) = self.pending_commit.take() else {
            return;
        };
        let _ = copy_stream.synchronize();
        for (slot_idx, _eid) in pending.assigned_slots {
            if let Some(old_key) = self.slots[slot_idx].key.take() {
                self.key_to_slot.remove(&old_key);
                self.stats.resident_slots = self.stats.resident_slots.saturating_sub(1);
            }
            self.slots[slot_idx].last_used = 0;
        }
    }

    /// Publish pending expert mappings ONLY after `compute_stream.wait_event(copy_done)`
    /// and `compute_stream.synchronize()` have confirmed DMA completion on the host.
    fn commit_pending(&mut self) {
        let Some(pending) = self.pending_commit.take() else {
            return;
        };
        self.tick = pending.next_tick;
        for &slot_idx in &pending.hit_slots {
            self.slots[slot_idx].last_used = pending.next_tick;
        }
        self.stats.hits += pending.hit_slots.len() as u64;
        for (slot_idx, eid) in pending.assigned_slots {
            if let Some(old_key) = self.slots[slot_idx].key.take() {
                self.key_to_slot.remove(&old_key);
            } else {
                self.stats.resident_slots += 1;
            }
            let new_key = (pending.moe_table_id, eid);
            self.slots[slot_idx].key = Some(new_key);
            self.slots[slot_idx].last_used = pending.next_tick;
            self.key_to_slot.insert(new_key, slot_idx);
            self.stats.misses += 1;
            self.stats.bytes_transferred += pending.packed_bytes as u64;
        }
    }

    /// Resolve all `top_k` selected experts for `moe_table_id` into VRAM slot
    /// indices, issuing asynchronous PCIe DMA uploads on `copy_stream` for every
    /// cache miss and recording `copy_done` on `copy_stream`! Missed slot mappings
    /// remain uncommitted in `pending_commit` until `commit_pending()` runs after
    /// `compute_stream.wait_event(copy_done)` + `compute_stream.synchronize()`.
    fn prepare_and_prefetch(
        &mut self,
        archive: Option<&NemoChonkArchive>,
        expert_sources: &[Vec<ExpertSource>],
        moe_table_id: usize,
        topk_ids: &[usize],
        copy_stream: &Stream,
        copy_done: &Event,
    ) -> Result<(Vec<usize>, bool), Refusal> {
        // Defensive: never overlap or leak a prior uncommitted upload.
        self.abort_pending(copy_stream);
        let next_tick = self.tick.wrapping_add(1);

        // Phase 1: Identify hits and misses without mutating any slot metadata
        // or LRU map yet. `reserved` prevents victim selection from touching
        // any hit slot or any victim already assigned in this call.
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
            return Ok((slot_ids, false));
        }

        let packed_bytes = self.w1_bytes + self.w1_s_bytes + self.w2_bytes + self.w2_s_bytes;
        let o1 = 0_usize;
        let o2 = self.w1_bytes;
        let o3 = o2 + self.w1_s_bytes;
        let o4 = o3 + self.w2_bytes;

        // Phase 2: Choose victim/free slots deterministically without modifying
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
                    .ok_or_else(|| shape("expert-lru", "no evictable VRAM expert slot"))?;
                victim_idx
            };
            reserved[slot_idx] = true;
            slot_ids[k_pos] = slot_idx;
            assigned_slots.push((slot_idx, eid));
        }

        // Phase 3: Load all missed experts from disk/RAM into disjoint host
        // scratches before touching any GPU buffer or cache mapping. On any
        // error here, existing VRAM slots and `key_to_slot` remain 100% intact!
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
                ExpertSource::Archive { w1, w1_s, w2, w2_s } => {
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
                ExpertSource::InMem { w1, w1_s, w2, w2_s } => {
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

        // Phase 4: Copy into page-locked staging and queue async PCIe DMA on
        // `copy_stream`. Track every slot whose device buffers were touched so
        // any failure invalidates those slots instead of leaving stale mappings!
        let mut touched_slots: Vec<usize> = Vec::with_capacity(n_miss);
        let upload_res: Result<(), Refusal> = (|| {
            for (stage_idx, &(slot_idx, _eid)) in assigned_slots.iter().enumerate() {
                let pin = &self.pinned_staging[stage_idx];
                pin.write(0, &self.host_scratches[stage_idx][..packed_bytes])?;
                touched_slots.push(slot_idx);
                let slot = &self.slots[slot_idx];
                slot.w1
                    .upload_async(copy_stream, 0, (pin, o1), self.w1_bytes)?;
                slot.w1_s
                    .upload_async(copy_stream, 0, (pin, o2), self.w1_s_bytes)?;
                slot.w2
                    .upload_async(copy_stream, 0, (pin, o3), self.w2_bytes)?;
                slot.w2_s
                    .upload_async(copy_stream, 0, (pin, o4), self.w2_s_bytes)?;
            }
            copy_done.record_on(copy_stream)?;
            Ok(())
        })();

        if let Err(err) = upload_res {
            let _ = copy_stream.synchronize();
            for slot_idx in touched_slots {
                if let Some(old_key) = self.slots[slot_idx].key.take() {
                    self.key_to_slot.remove(&old_key);
                    self.stats.resident_slots = self.stats.resident_slots.saturating_sub(1);
                }
                self.slots[slot_idx].last_used = 0;
            }
            return Err(err);
        }

        // Phase 5: Defer publishing `slots` / `key_to_slot` / `stats` until
        // `compute_stream.wait_event(copy_done)` + `compute_stream.synchronize()`
        // confirm DMA completion on the host!
        self.pending_commit = Some(PendingExpertCommit {
            next_tick,
            hit_slots,
            assigned_slots,
            moe_table_id,
            packed_bytes,
        });
        Ok((slot_ids, true))
    }
}

fn zero_f32_words(buf: &Buffer, total_words: usize, scratch: &[f32]) -> Result<(), Refusal> {
    let mut done = 0_usize;
    while done < total_words {
        let take = (total_words - done).min(scratch.len());
        buf.upload_words(done * 4, &scratch[..take])?;
        done += take;
    }
    Ok(())
}

struct DevGdpState {
    conv_buf: Buffer,
    ssm: Buffer,
}

struct DevMqaCache {
    k: Buffer,
    v: Buffer,
    idx_k: Option<Buffer>,
}

/// Complete live NVIDIA CUDA runtime for **`NemoChonk-Nano-95B-A7B`**.
pub struct NemoChonkCudaEngine {
    cfg: NemoChonkConfig,
    max_ctx: usize,
    ctx: Context,
    kernels: NemoChonkCudaKernels,
    compute_stream: Stream,
    copy_stream: Stream,
    copy_done: Event,
    _weight_arena: SlabArena,
    archive: Option<NemoChonkArchive>,
    embed_src: EmbedSource,
    blocks: Vec<DevBlock>,
    readout_logit: Buffer,
    final_norm: Buffer,
    lm_head: DevLinear,
    mtp: Option<DevMtp>,
    expert_sources: Vec<Vec<ExpertSource>>,
    expert_cache: ExpertLruCache,

    // Mutable recurrent + KV state
    pos: usize,
    mtp_pos: usize,
    mtp_valid_len: usize,
    mqa_dirty_rows: usize,
    mtp_dirty_rows: usize,
    gdp_states: Vec<DevGdpState>,
    mqa_caches: Vec<DevMqaCache>,
    mtp_mqa_cache: Option<DevMqaCache>,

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
    // GDP scratch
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
    // Sparse MQA + DSA indexer scratch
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
    // Dense MLP & Shortcut LatentMoE scratch
    mlp_h: Buffer,
    router_logits: Buffer,
    latent_in: Buffer,
    latent_acc: Buffer,
    latent_normed: Buffer,
    exp_h: Buffer,
    // MTP scratch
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

impl fmt::Debug for NemoChonkCudaEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NemoChonkCudaEngine")
            .field("dim", &self.cfg.dim)
            .field("blocks", &self.cfg.blocks.len())
            .field("pos", &self.pos)
            .field("max_ctx", &self.max_ctx)
            .field("expert_cache", &self.expert_cache.stats)
            .finish_non_exhaustive()
    }
}

impl NemoChonkCudaEngine {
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

    /// Snapshot of the bounded GPU VRAM Expert LRU cache telemetry.
    #[must_use]
    pub const fn expert_cache_stats(&self) -> ExpertCacheStats {
        self.expert_cache.stats
    }

    /// Whether the Depth-3 MoE+SDSA MTP drafter head is loaded.
    #[must_use]
    pub const fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// Live GPU VRAM currently used on this CUDA context (`total - free`, bytes).
    #[must_use]
    pub fn vram_used_bytes(&self) -> u64 {
        self.ctx
            .memory()
            .map_or(0, |(free, total)| total.saturating_sub(free) as u64)
    }

    /// Build a live CUDA engine directly from an in-memory [`RefModel`] (used for
    /// exact CPU-vs-CUDA numerical parity verification across every kernel!).
    pub fn from_ref_model(ctx: Context, model: &RefModel, max_ctx: usize) -> Result<Self, Refusal> {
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
        let kernels = NemoChonkCudaKernels::load(&ctx)?;
        let compute_stream = ctx.stream()?;
        let copy_stream = ctx.stream()?;
        let copy_done = ctx.event_untimed()?;

        struct RefBuilder {
            plan: SlabPlan,
            uploads: Vec<(usize, Vec<u8>)>,
        }
        impl RefBuilder {
            fn add_f32(&mut self, data: &[f32]) -> Result<usize, Refusal> {
                let mut raw = Vec::with_capacity(data.len() * 4);
                for &v in data {
                    raw.extend_from_slice(&v.to_le_bytes());
                }
                let id = self.plan.reserve(raw.len())?;
                self.uploads.push((id, raw));
                Ok(id)
            }
            fn add_lin(&mut self, lin: &RefLinear) -> Result<(usize, usize, usize), Refusal> {
                match lin {
                    RefLinear::F32 { rows, cols, data } => {
                        let id = self.add_f32(data)?;
                        Ok((id, *rows, *cols))
                    }
                    RefLinear::MxFp4 { .. } => {
                        Err(shape("nemochonk-ref", "unexpected MXFP4 in spine linear"))
                    }
                }
            }
        }

        let mut rb = RefBuilder {
            plan: SlabPlan::new(ARENA_SLAB_BYTES),
            uploads: Vec::new(),
        };

        // Plan all spine weights
        let readout_id = rb.add_f32(&model.readout_logit)?;
        let final_norm_id = rb.add_f32(&model.final_norm)?;
        let lm_head_id = rb.add_lin(&model.lm_head)?;

        struct PlannedConn {
            r: usize,
            w: usize,
            ret: usize,
        }
        struct PlannedGdp {
            wq: (usize, usize, usize),
            wk: (usize, usize, usize),
            wv: (usize, usize, usize),
            wo_gate: (usize, usize, usize),
            w_decay: (usize, usize, usize),
            w_beta: (usize, usize, usize),
            wo: (usize, usize, usize),
            qc: usize,
            kc: usize,
            vc: usize,
            a_log: usize,
            dt_bias: usize,
            o_norm: usize,
        }
        struct PlannedIdx {
            qin_w: usize,
            qin_b: usize,
            wq_b: (usize, usize, usize),
            wk: (usize, usize, usize),
            wp: (usize, usize, usize),
            kn_w: usize,
            kn_b: usize,
        }
        struct PlannedMqa {
            wq: (usize, usize, usize),
            wk: (usize, usize, usize),
            wv: (usize, usize, usize),
            wo: (usize, usize, usize),
            idx: Option<PlannedIdx>,
        }
        enum PlannedMixer {
            Gdp(PlannedGdp),
            Mqa(PlannedMqa),
        }
        struct PlannedMoe {
            moe_table_id: usize,
            s_rl: Option<usize>,
            s_norm: usize,
            gate: (usize, usize, usize),
            biases: Option<Vec<f32>>,
            down: (usize, usize, usize),
            l_norm: usize,
            up: (usize, usize, usize),
            sh_w1: (usize, usize, usize),
            sh_w2: (usize, usize, usize),
        }
        enum PlannedFfn {
            None,
            Dense((usize, usize, usize), (usize, usize, usize)),
            Moe(PlannedMoe),
        }
        struct PlannedBlock {
            spec: BlockSpec,
            attn_norm: usize,
            attn_conn: PlannedConn,
            mixer: PlannedMixer,
            ffn_norm: Option<usize>,
            ffn_conn: Option<PlannedConn>,
            ffn: PlannedFfn,
        }

        let mut expert_sources: Vec<Vec<ExpertSource>> = Vec::new();
        let plan_mqa =
            |m: &RefSparseMqaWeights, rb: &mut RefBuilder| -> Result<PlannedMqa, Refusal> {
                let idx = if let Some(ix) = &m.indexer {
                    Some(PlannedIdx {
                        qin_w: rb.add_f32(&ix.q_input_norm_w)?,
                        qin_b: rb.add_f32(&ix.q_input_norm_b)?,
                        wq_b: rb.add_lin(&ix.wq_b)?,
                        wk: rb.add_lin(&ix.wk)?,
                        wp: rb.add_lin(&ix.weights_proj)?,
                        kn_w: rb.add_f32(&ix.k_norm_w)?,
                        kn_b: rb.add_f32(&ix.k_norm_b)?,
                    })
                } else {
                    None
                };
                Ok(PlannedMqa {
                    wq: rb.add_lin(&m.wq)?,
                    wk: rb.add_lin(&m.wk)?,
                    wv: rb.add_lin(&m.wv)?,
                    wo: rb.add_lin(&m.wo)?,
                    idx,
                })
            };
        let plan_moe = |moe: &RefShortcutMoe,
                        expert_sources: &mut Vec<Vec<ExpertSource>>,
                        rb: &mut RefBuilder|
         -> Result<PlannedMoe, Refusal> {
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
                exps.push(ExpertSource::InMem { w1, w1_s, w2, w2_s });
            }
            expert_sources.push(exps);
            Ok(PlannedMoe {
                moe_table_id: tid,
                s_rl: match &moe.shortcut_read_logit {
                    Some(v) => Some(rb.add_f32(v)?),
                    None => None,
                },
                s_norm: rb.add_f32(&moe.shortcut_norm)?,
                gate: rb.add_lin(&moe.gate)?,
                biases: moe.router_biases.clone(),
                down: rb.add_lin(&moe.down_proj)?,
                l_norm: rb.add_f32(&moe.latent_norm)?,
                up: rb.add_lin(&moe.up_proj)?,
                sh_w1: rb.add_lin(&moe.shared.w1)?,
                sh_w2: rb.add_lin(&moe.shared.w2)?,
            })
        };

        let mut planned_blocks = Vec::with_capacity(model.blocks.len());
        for blk in &model.blocks {
            let attn_norm = rb.add_f32(&blk.attn_norm)?;
            let attn_conn = PlannedConn {
                r: rb.add_f32(&blk.attn_conn.read_logit)?,
                w: rb.add_f32(&blk.attn_conn.write_logit)?,
                ret: rb.add_f32(&blk.attn_conn.retention_logit)?,
            };
            let mixer = match &blk.mixer {
                RefMixer::Gdp(g) => PlannedMixer::Gdp(PlannedGdp {
                    wq: rb.add_lin(&g.wq)?,
                    wk: rb.add_lin(&g.wk)?,
                    wv: rb.add_lin(&g.wv)?,
                    wo_gate: rb.add_lin(&g.wo_gate)?,
                    w_decay: rb.add_lin(&g.w_decay)?,
                    w_beta: rb.add_lin(&g.w_beta)?,
                    wo: rb.add_lin(&g.wo)?,
                    qc: rb.add_f32(&g.q_conv1d)?,
                    kc: rb.add_f32(&g.k_conv1d)?,
                    vc: rb.add_f32(&g.v_conv1d)?,
                    a_log: rb.add_f32(&g.a_log)?,
                    dt_bias: rb.add_f32(&g.dt_bias)?,
                    o_norm: rb.add_f32(&g.o_norm)?,
                }),
                RefMixer::SparseMqa(m) => PlannedMixer::Mqa(plan_mqa(m, &mut rb)?),
            };
            let ffn_norm = match &blk.ffn_norm {
                Some(v) => Some(rb.add_f32(v)?),
                None => None,
            };
            let ffn_conn = match &blk.ffn_conn {
                Some(c) => Some(PlannedConn {
                    r: rb.add_f32(&c.read_logit)?,
                    w: rb.add_f32(&c.write_logit)?,
                    ret: rb.add_f32(&c.retention_logit)?,
                }),
                None => None,
            };
            let ffn = match &blk.ffn {
                RefFfn::None => PlannedFfn::None,
                RefFfn::Dense(d) => PlannedFfn::Dense(rb.add_lin(&d.w1)?, rb.add_lin(&d.w2)?),
                RefFfn::ShortcutMoE(moe) => {
                    PlannedFfn::Moe(plan_moe(moe, &mut expert_sources, &mut rb)?)
                }
            };
            planned_blocks.push(PlannedBlock {
                spec: blk.spec,
                attn_norm,
                attn_conn,
                mixer,
                ffn_norm,
                ffn_conn,
                ffn,
            });
        }

        let planned_mtp = if let Some(mtp) = &model.mtp {
            Some((
                rb.add_f32(&mtp.norm_e)?,
                rb.add_f32(&mtp.norm_h)?,
                rb.add_lin(&mtp.eh_proj)?,
                rb.add_f32(&mtp.attn_norm)?,
                plan_mqa(&mtp.attn, &mut rb)?,
                rb.add_f32(&mtp.ffn_norm)?,
                plan_moe(&mtp.moe, &mut expert_sources, &mut rb)?,
                rb.add_f32(&mtp.final_norm)?,
            ))
        } else {
            None
        };

        // Materialize arena & upload all spine weights
        let arena = rb.plan.allocate(&ctx)?;
        for (id, raw) in &rb.uploads {
            arena.buf(*id)?.upload(raw)?;
        }

        let mk_f32_lin = |(id, rows, cols): (usize, usize, usize)| -> Result<DevLinear, Refusal> {
            Ok(DevLinear::F32 {
                w: arena.buf(id)?,
                rows,
                cols,
            })
        };
        let mk_mqa = |pm: PlannedMqa| -> Result<DevSparseMqa, Refusal> {
            Ok(DevSparseMqa {
                wq: mk_f32_lin(pm.wq)?,
                wk: mk_f32_lin(pm.wk)?,
                wv: mk_f32_lin(pm.wv)?,
                wo: mk_f32_lin(pm.wo)?,
                indexer: match pm.idx {
                    Some(ix) => Some(DevIndexer {
                        q_input_norm_w: arena.buf(ix.qin_w)?,
                        q_input_norm_b: arena.buf(ix.qin_b)?,
                        wq_b: mk_f32_lin(ix.wq_b)?,
                        wk: mk_f32_lin(ix.wk)?,
                        weights_proj: mk_f32_lin(ix.wp)?,
                        k_norm_w: arena.buf(ix.kn_w)?,
                        k_norm_b: arena.buf(ix.kn_b)?,
                    }),
                    None => None,
                },
            })
        };
        let mk_moe = |pm: PlannedMoe| -> Result<DevShortcutMoe, Refusal> {
            Ok(DevShortcutMoe {
                moe_table_id: pm.moe_table_id,
                shortcut_read_logit: match pm.s_rl {
                    Some(id) => Some(arena.buf(id)?),
                    None => None,
                },
                shortcut_norm: arena.buf(pm.s_norm)?,
                gate: mk_f32_lin(pm.gate)?,
                router_biases: pm.biases,
                down_proj: mk_f32_lin(pm.down)?,
                latent_norm: arena.buf(pm.l_norm)?,
                up_proj: mk_f32_lin(pm.up)?,
                shared: DevDenseMlp {
                    w1: mk_f32_lin(pm.sh_w1)?,
                    w2: mk_f32_lin(pm.sh_w2)?,
                },
            })
        };

        let mut blocks = Vec::with_capacity(planned_blocks.len());
        for pb in planned_blocks {
            let mixer = match pb.mixer {
                PlannedMixer::Gdp(g) => DevMixer::Gdp(DevGdp {
                    wq: mk_f32_lin(g.wq)?,
                    wk: mk_f32_lin(g.wk)?,
                    wv: mk_f32_lin(g.wv)?,
                    wo_gate: mk_f32_lin(g.wo_gate)?,
                    w_decay: mk_f32_lin(g.w_decay)?,
                    w_beta: mk_f32_lin(g.w_beta)?,
                    wo: mk_f32_lin(g.wo)?,
                    q_conv1d: arena.buf(g.qc)?,
                    k_conv1d: arena.buf(g.kc)?,
                    v_conv1d: arena.buf(g.vc)?,
                    a_log: arena.buf(g.a_log)?,
                    dt_bias: arena.buf(g.dt_bias)?,
                    o_norm: arena.buf(g.o_norm)?,
                }),
                PlannedMixer::Mqa(m) => DevMixer::SparseMqa(mk_mqa(m)?),
            };
            let ffn = match pb.ffn {
                PlannedFfn::None => DevFfn::None,
                PlannedFfn::Dense(w1, w2) => DevFfn::Dense(DevDenseMlp {
                    w1: mk_f32_lin(w1)?,
                    w2: mk_f32_lin(w2)?,
                }),
                PlannedFfn::Moe(m) => DevFfn::ShortcutMoE(mk_moe(m)?),
            };
            blocks.push(DevBlock {
                spec: pb.spec,
                attn_norm: arena.buf(pb.attn_norm)?,
                attn_conn: DevWideConn {
                    read_logit: arena.buf(pb.attn_conn.r)?,
                    write_logit: arena.buf(pb.attn_conn.w)?,
                    retention_logit: arena.buf(pb.attn_conn.ret)?,
                },
                mixer,
                ffn_norm: match pb.ffn_norm {
                    Some(id) => Some(arena.buf(id)?),
                    None => None,
                },
                ffn_conn: match pb.ffn_conn {
                    Some(c) => Some(DevWideConn {
                        read_logit: arena.buf(c.r)?,
                        write_logit: arena.buf(c.w)?,
                        retention_logit: arena.buf(c.ret)?,
                    }),
                    None => None,
                },
                ffn,
            });
        }

        let mtp = match planned_mtp {
            Some((ne, nh, eh, an, attn, fn_, moe, fin)) => Some(DevMtp {
                norm_e: arena.buf(ne)?,
                norm_h: arena.buf(nh)?,
                eh_proj: mk_f32_lin(eh)?,
                attn_norm: arena.buf(an)?,
                attn: mk_mqa(attn)?,
                ffn_norm: arena.buf(fn_)?,
                moe: mk_moe(moe)?,
                final_norm: arena.buf(fin)?,
            }),
            None => None,
        };

        let expert_cache = ExpertLruCache::new(&ctx, &cfg, cfg.moe_num_experts.min(16))?;

        let readout_buf = arena.buf(readout_id)?;
        let final_norm_buf = arena.buf(final_norm_id)?;
        let lm_head_lin = mk_f32_lin(lm_head_id)?;
        Self::finish_init(
            cfg,
            max_ctx,
            ctx,
            kernels,
            compute_stream,
            copy_stream,
            copy_done,
            arena,
            None,
            EmbedSource::InMemF32(model.tok_embeddings.clone()),
            blocks,
            readout_buf,
            final_norm_buf,
            lm_head_lin,
            mtp,
            expert_sources,
            expert_cache,
        )
    }

    /// Open a real **`NemoChonk-Nano-95B-A7B-Preview`** directory on disk,
    /// pack the non-routed text spine into VRAM (`MXFP8` or `BF16`), leave
    /// `tok_embeddings` host-resident (`pread`), and allocate the bounded GPU
    /// VRAM Expert LRU cache + Shortcut MoE PCIe 5.0 async DMA staging!
    pub fn load_dir(ctx: Context, dir: &Path, opts: NemoChonkCudaOpts) -> Result<Self, Refusal> {
        let archive = NemoChonkArchive::open(dir).map_err(|e| shape("nemochonk-load", e))?;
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
        let kernels = NemoChonkCudaKernels::load(&ctx)?;
        let compute_stream = ctx.stream()?;
        let copy_stream = ctx.stream()?;
        let copy_done = ctx.event_untimed()?;

        let embed_loc = archive
            .require(
                "tok_embeddings.weight",
                TensorDtype::Bf16,
                &[cfg.vocab_size, cfg.dim],
            )
            .map_err(|e| shape("nemochonk-load", e))?
            .clone();

        // Phase 1: Plan spine GPU arena layout without keeping all bytes in host RAM at once!
        enum UploadJob {
            F32FromBf16OrF32 {
                id: usize,
                name: String,
                shape: Vec<usize>,
            },
            Bf16Raw {
                id: usize,
                name: String,
            },
            MxFp8FromQscale {
                w_id: usize,
                s_id: usize,
                w_name: String,
                s_name: String,
                rows: usize,
                cols: usize,
            },
        }
        enum PlannedLin {
            Bf16 {
                id: usize,
                rows: usize,
                cols: usize,
            },
            MxFp8 {
                w_id: usize,
                s_id: usize,
                rows: usize,
                cols: usize,
            },
        }

        let mut plan = SlabPlan::new(ARENA_SLAB_BYTES);
        let mut jobs: Vec<UploadJob> = Vec::new();

        let reserve_f32 = |plan: &mut SlabPlan,
                           jobs: &mut Vec<UploadJob>,
                           archive: &NemoChonkArchive,
                           name: String,
                           expected_shape: Vec<usize>|
         -> Result<usize, Refusal> {
            let loc = archive
                .get(&name)
                .ok_or_else(|| shape("nemochonk-load", format!("missing {name}")))?;
            if loc.shape != expected_shape {
                return Err(shape(
                    "nemochonk-load",
                    format!("{name}: expected {expected_shape:?}, got {:?}", loc.shape),
                ));
            }
            let elems: usize = expected_shape.iter().product();
            let id = plan.reserve(elems * 4)?;
            jobs.push(UploadJob::F32FromBf16OrF32 {
                id,
                name,
                shape: expected_shape,
            });
            Ok(id)
        };

        let reserve_lin = |plan: &mut SlabPlan,
                           jobs: &mut Vec<UploadJob>,
                           archive: &NemoChonkArchive,
                           prefix: &str,
                           rows: usize,
                           cols: usize,
                           allow_mxfp8: bool|
         -> Result<PlannedLin, Refusal> {
            let w_name = format!("{prefix}.weight");
            let w_loc = archive
                .require(&w_name, TensorDtype::Bf16, &[rows, cols])
                .map_err(|e| shape("nemochonk-load", e))?;
            let qsc_name = format!("{prefix}.qscale_weight");
            if allow_mxfp8
                && opts.use_mxfp8_spine
                && cols.is_multiple_of(32)
                && archive.get(&qsc_name).is_some()
            {
                let _ = archive
                    .require(&qsc_name, TensorDtype::F32, &[rows, cols / 32])
                    .map_err(|e| shape("nemochonk-load", e))?;
                let w_id = plan.reserve(rows * cols)?;
                let s_id = plan.reserve(rows * (cols / 32))?;
                jobs.push(UploadJob::MxFp8FromQscale {
                    w_id,
                    s_id,
                    w_name,
                    s_name: qsc_name,
                    rows,
                    cols,
                });
                return Ok(PlannedLin::MxFp8 {
                    w_id,
                    s_id,
                    rows,
                    cols,
                });
            }
            let id = plan.reserve(w_loc.nbytes)?;
            jobs.push(UploadJob::Bf16Raw { id, name: w_name });
            Ok(PlannedLin::Bf16 { id, rows, cols })
        };

        let readout_id = reserve_f32(
            &mut plan,
            &mut jobs,
            &archive,
            "wide_residual_readout.read_logit".to_owned(),
            vec![cfg.num_residual_streams],
        )?;
        let final_norm_id = reserve_f32(
            &mut plan,
            &mut jobs,
            &archive,
            "norm.weight".to_owned(),
            vec![cfg.dim],
        )?;
        let lm_head_pl = reserve_lin(
            &mut plan,
            &mut jobs,
            &archive,
            "output",
            cfg.vocab_size,
            cfg.dim,
            false,
        )?;

        let mut expert_sources: Vec<Vec<ExpertSource>> = Vec::new();
        let collect_experts = |archive: &NemoChonkArchive,
                               prefix: &str,
                               cfg: &NemoChonkConfig|
         -> Result<Vec<ExpertSource>, Refusal> {
            let mut list = Vec::with_capacity(cfg.moe_num_experts);
            let h = cfg.moe_expert_hidden_dim;
            let l = cfg.moe_latent_dim;
            for e in 0..cfg.moe_num_experts {
                let w1 = archive
                    .require(
                        &format!("{prefix}.experts.{e}.w1.weight"),
                        TensorDtype::U8,
                        &[h, l / 2],
                    )
                    .map_err(|err| shape("nemochonk-load", err))?
                    .clone();
                let w1_s = archive
                    .require(
                        &format!("{prefix}.experts.{e}.w1.weight_scale"),
                        TensorDtype::U8,
                        &[h, l / 32],
                    )
                    .map_err(|err| shape("nemochonk-load", err))?
                    .clone();
                let w2 = archive
                    .require(
                        &format!("{prefix}.experts.{e}.w2.weight"),
                        TensorDtype::U8,
                        &[l, h / 2],
                    )
                    .map_err(|err| shape("nemochonk-load", err))?
                    .clone();
                let w2_s = archive
                    .require(
                        &format!("{prefix}.experts.{e}.w2.weight_scale"),
                        TensorDtype::U8,
                        &[l, h / 32],
                    )
                    .map_err(|err| shape("nemochonk-load", err))?
                    .clone();
                list.push(ExpertSource::Archive { w1, w1_s, w2, w2_s });
            }
            Ok(list)
        };

        struct PConn {
            r: usize,
            w: usize,
            ret: usize,
        }
        struct PGdp {
            wq: PlannedLin,
            wk: PlannedLin,
            wv: PlannedLin,
            wo_gate: PlannedLin,
            w_decay: PlannedLin,
            w_beta: PlannedLin,
            wo: PlannedLin,
            qc: usize,
            kc: usize,
            vc: usize,
            a_log: usize,
            dt_bias: usize,
            o_norm: usize,
        }
        struct PIdx {
            qin_w: usize,
            qin_b: usize,
            wq_b: PlannedLin,
            wk: PlannedLin,
            wp: PlannedLin,
            kn_w: usize,
            kn_b: usize,
        }
        struct PMqa {
            wq: PlannedLin,
            wk: PlannedLin,
            wv: PlannedLin,
            wo: PlannedLin,
            idx: Option<PIdx>,
        }
        enum PMixer {
            Gdp(PGdp),
            Mqa(PMqa),
        }
        struct PMoe {
            moe_table_id: usize,
            s_rl: Option<usize>,
            s_norm: usize,
            gate: PlannedLin,
            biases: Option<Vec<f32>>,
            down: PlannedLin,
            l_norm: usize,
            up: PlannedLin,
            sh_w1: PlannedLin,
            sh_w2: PlannedLin,
        }
        enum PFfn {
            None,
            Dense(PlannedLin, PlannedLin),
            Moe(PMoe),
        }
        struct PBlock {
            spec: BlockSpec,
            attn_norm: usize,
            attn_conn: PConn,
            mixer: PMixer,
            ffn_norm: Option<usize>,
            ffn_conn: Option<PConn>,
            ffn: PFfn,
        }

        let mut pblocks = Vec::with_capacity(cfg.blocks.len());
        for &spec in &cfg.blocks {
            let msub = spec.mixer_sublayer;
            let attn_norm = reserve_f32(
                &mut plan,
                &mut jobs,
                &archive,
                format!("layers.{msub}.attention_norm.weight"),
                vec![cfg.dim],
            )?;
            let attn_conn = PConn {
                r: reserve_f32(
                    &mut plan,
                    &mut jobs,
                    &archive,
                    format!("layers.{msub}.attention_connection.reader.read_logit"),
                    vec![cfg.num_residual_streams],
                )?,
                w: reserve_f32(
                    &mut plan,
                    &mut jobs,
                    &archive,
                    format!("layers.{msub}.attention_connection.writer.write_logit"),
                    vec![cfg.num_residual_streams],
                )?,
                ret: reserve_f32(
                    &mut plan,
                    &mut jobs,
                    &archive,
                    format!("layers.{msub}.attention_connection.writer.discount.retention_logit"),
                    vec![cfg.num_residual_streams],
                )?,
            };

            let mixer = match spec.mixer {
                MixerKind::Gdp => PMixer::Gdp(PGdp {
                    wq: reserve_lin(
                        &mut plan,
                        &mut jobs,
                        &archive,
                        &format!("layers.{msub}.attention.wq"),
                        cfg.gdp_q_dim(),
                        cfg.dim,
                        true,
                    )?,
                    wk: reserve_lin(
                        &mut plan,
                        &mut jobs,
                        &archive,
                        &format!("layers.{msub}.attention.wk"),
                        cfg.gdp_k_dim(),
                        cfg.dim,
                        true,
                    )?,
                    wv: reserve_lin(
                        &mut plan,
                        &mut jobs,
                        &archive,
                        &format!("layers.{msub}.attention.wv"),
                        cfg.gdp_v_dim(),
                        cfg.dim,
                        true,
                    )?,
                    wo_gate: reserve_lin(
                        &mut plan,
                        &mut jobs,
                        &archive,
                        &format!("layers.{msub}.attention.wo_gate"),
                        cfg.gdp_o_dim(),
                        cfg.dim,
                        true,
                    )?,
                    w_decay: reserve_lin(
                        &mut plan,
                        &mut jobs,
                        &archive,
                        &format!("layers.{msub}.attention.w_decay"),
                        cfg.gdp_n_v_heads,
                        cfg.dim,
                        false,
                    )?,
                    w_beta: reserve_lin(
                        &mut plan,
                        &mut jobs,
                        &archive,
                        &format!("layers.{msub}.attention.w_beta"),
                        cfg.gdp_n_v_heads * cfg.gdp_num_householder,
                        cfg.dim,
                        false,
                    )?,
                    wo: reserve_lin(
                        &mut plan,
                        &mut jobs,
                        &archive,
                        &format!("layers.{msub}.attention.wo"),
                        cfg.dim,
                        cfg.gdp_o_dim(),
                        true,
                    )?,
                    qc: reserve_f32(
                        &mut plan,
                        &mut jobs,
                        &archive,
                        format!("layers.{msub}.attention.q_conv1d.weight"),
                        vec![cfg.gdp_q_dim(), cfg.gdp_conv_kernel],
                    )?,
                    kc: reserve_f32(
                        &mut plan,
                        &mut jobs,
                        &archive,
                        format!("layers.{msub}.attention.k_conv1d.weight"),
                        vec![cfg.gdp_k_dim(), cfg.gdp_conv_kernel],
                    )?,
                    vc: reserve_f32(
                        &mut plan,
                        &mut jobs,
                        &archive,
                        format!("layers.{msub}.attention.v_conv1d.weight"),
                        vec![cfg.gdp_v_dim(), cfg.gdp_conv_kernel],
                    )?,
                    a_log: reserve_f32(
                        &mut plan,
                        &mut jobs,
                        &archive,
                        format!("layers.{msub}.attention.decay.A_log"),
                        vec![cfg.gdp_n_v_heads],
                    )?,
                    dt_bias: reserve_f32(
                        &mut plan,
                        &mut jobs,
                        &archive,
                        format!("layers.{msub}.attention.decay.dt_bias"),
                        vec![cfg.gdp_n_v_heads],
                    )?,
                    o_norm: reserve_f32(
                        &mut plan,
                        &mut jobs,
                        &archive,
                        format!("layers.{msub}.attention.o_norm.weight"),
                        vec![cfg.gdp_o_dim()],
                    )?,
                }),
                MixerKind::SparseMqa => {
                    let idx = if spec.has_indexer {
                        Some(PIdx {
                            qin_w: reserve_f32(
                                &mut plan,
                                &mut jobs,
                                &archive,
                                format!("layers.{msub}.attention.indexer.q_input_norm.weight"),
                                vec![cfg.dim],
                            )?,
                            qin_b: reserve_f32(
                                &mut plan,
                                &mut jobs,
                                &archive,
                                format!("layers.{msub}.attention.indexer.q_input_norm.bias"),
                                vec![cfg.dim],
                            )?,
                            wq_b: reserve_lin(
                                &mut plan,
                                &mut jobs,
                                &archive,
                                &format!("layers.{msub}.attention.indexer.wq_b"),
                                cfg.dsa_n_heads * cfg.dsa_head_dim,
                                cfg.dim,
                                true,
                            )?,
                            wk: reserve_lin(
                                &mut plan,
                                &mut jobs,
                                &archive,
                                &format!("layers.{msub}.attention.indexer.wk"),
                                cfg.dsa_head_dim,
                                cfg.dim,
                                false,
                            )?,
                            wp: reserve_lin(
                                &mut plan,
                                &mut jobs,
                                &archive,
                                &format!("layers.{msub}.attention.indexer.weights_proj"),
                                cfg.dsa_n_heads,
                                cfg.dim,
                                false,
                            )?,
                            kn_w: reserve_f32(
                                &mut plan,
                                &mut jobs,
                                &archive,
                                format!("layers.{msub}.attention.indexer.k_norm.weight"),
                                vec![cfg.dsa_head_dim],
                            )?,
                            kn_b: reserve_f32(
                                &mut plan,
                                &mut jobs,
                                &archive,
                                format!("layers.{msub}.attention.indexer.k_norm.bias"),
                                vec![cfg.dsa_head_dim],
                            )?,
                        })
                    } else {
                        None
                    };
                    PMixer::Mqa(PMqa {
                        wq: reserve_lin(
                            &mut plan,
                            &mut jobs,
                            &archive,
                            &format!("layers.{msub}.attention.wq"),
                            cfg.n_heads * cfg.head_dim,
                            cfg.dim,
                            true,
                        )?,
                        wk: reserve_lin(
                            &mut plan,
                            &mut jobs,
                            &archive,
                            &format!("layers.{msub}.attention.wk"),
                            cfg.head_dim,
                            cfg.dim,
                            true,
                        )?,
                        wv: reserve_lin(
                            &mut plan,
                            &mut jobs,
                            &archive,
                            &format!("layers.{msub}.attention.wv"),
                            cfg.head_dim,
                            cfg.dim,
                            true,
                        )?,
                        wo: reserve_lin(
                            &mut plan,
                            &mut jobs,
                            &archive,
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
                        .ok_or_else(|| shape("nemochonk-load", "missing dense ffn sublayer"))?;
                    let fn_ = reserve_f32(
                        &mut plan,
                        &mut jobs,
                        &archive,
                        format!("layers.{fsub}.ffn_norm.weight"),
                        vec![cfg.dim],
                    )?;
                    let fc = PConn {
                        r: reserve_f32(
                            &mut plan,
                            &mut jobs,
                            &archive,
                            format!("layers.{fsub}.ffn_connection.reader.read_logit"),
                            vec![cfg.num_residual_streams],
                        )?,
                        w: reserve_f32(
                            &mut plan,
                            &mut jobs,
                            &archive,
                            format!("layers.{fsub}.ffn_connection.writer.write_logit"),
                            vec![cfg.num_residual_streams],
                        )?,
                        ret: reserve_f32(
                            &mut plan,
                            &mut jobs,
                            &archive,
                            format!("layers.{fsub}.ffn_connection.writer.discount.retention_logit"),
                            vec![cfg.num_residual_streams],
                        )?,
                    };
                    let w1 = reserve_lin(
                        &mut plan,
                        &mut jobs,
                        &archive,
                        &format!("layers.{fsub}.ffn.ffn.w1"),
                        cfg.hidden_dim,
                        cfg.dim,
                        true,
                    )?;
                    let w2 = reserve_lin(
                        &mut plan,
                        &mut jobs,
                        &archive,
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
                        .ok_or_else(|| shape("nemochonk-load", "missing moe ffn sublayer"))?;
                    let fn_ = reserve_f32(
                        &mut plan,
                        &mut jobs,
                        &archive,
                        format!("layers.{fsub}.ffn_norm.weight"),
                        vec![cfg.dim],
                    )?;
                    let fc = PConn {
                        r: reserve_f32(
                            &mut plan,
                            &mut jobs,
                            &archive,
                            format!("layers.{fsub}.ffn_connection.reader.read_logit"),
                            vec![cfg.num_residual_streams],
                        )?,
                        w: reserve_f32(
                            &mut plan,
                            &mut jobs,
                            &archive,
                            format!("layers.{fsub}.ffn_connection.writer.write_logit"),
                            vec![cfg.num_residual_streams],
                        )?,
                        ret: reserve_f32(
                            &mut plan,
                            &mut jobs,
                            &archive,
                            format!("layers.{fsub}.ffn_connection.writer.discount.retention_logit"),
                            vec![cfg.num_residual_streams],
                        )?,
                    };
                    let tid = expert_sources.len();
                    expert_sources.push(collect_experts(
                        &archive,
                        &format!("layers.{fsub}"),
                        &cfg,
                    )?);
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
                        s_rl: Some(reserve_f32(
                            &mut plan,
                            &mut jobs,
                            &archive,
                            format!("layers.{fsub}.shortcut_moe_reader.read_logit"),
                            vec![cfg.num_residual_streams],
                        )?),
                        s_norm: reserve_f32(
                            &mut plan,
                            &mut jobs,
                            &archive,
                            format!("layers.{fsub}.shortcut_moe_pre_norm.weight"),
                            vec![cfg.dim],
                        )?,
                        gate: reserve_lin(
                            &mut plan,
                            &mut jobs,
                            &archive,
                            &format!("layers.{fsub}.gate"),
                            cfg.moe_num_experts,
                            cfg.dim,
                            false,
                        )?,
                        biases,
                        down: reserve_lin(
                            &mut plan,
                            &mut jobs,
                            &archive,
                            &format!("layers.{fsub}.routed_expert_down_proj"),
                            cfg.moe_latent_dim,
                            cfg.dim,
                            false,
                        )?,
                        l_norm: reserve_f32(
                            &mut plan,
                            &mut jobs,
                            &archive,
                            format!("layers.{fsub}.routed_expert_norm.weight"),
                            vec![cfg.moe_latent_dim],
                        )?,
                        up: reserve_lin(
                            &mut plan,
                            &mut jobs,
                            &archive,
                            &format!("layers.{fsub}.routed_expert_up_proj"),
                            cfg.dim,
                            cfg.moe_latent_dim,
                            false,
                        )?,
                        sh_w1: reserve_lin(
                            &mut plan,
                            &mut jobs,
                            &archive,
                            &format!("layers.{fsub}.shared_experts.w1"),
                            sh_h,
                            cfg.dim,
                            true,
                        )?,
                        sh_w2: reserve_lin(
                            &mut plan,
                            &mut jobs,
                            &archive,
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

        // Optional MTP drafter head (`mtp_layers.0`)
        let planned_mtp = if opts.load_mtp
            && cfg.mtp_n_layers > 0
            && archive.get("mtp_linear.weight").is_some()
        {
            let tid = expert_sources.len();
            expert_sources.push(collect_experts(&archive, "mtp_layers.0", &cfg)?);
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
                reserve_f32(
                    &mut plan,
                    &mut jobs,
                    &archive,
                    "mtp_norm_e.weight".to_owned(),
                    vec![cfg.dim],
                )?,
                reserve_f32(
                    &mut plan,
                    &mut jobs,
                    &archive,
                    "mtp_norm_h.weight".to_owned(),
                    vec![cfg.dim],
                )?,
                reserve_lin(
                    &mut plan,
                    &mut jobs,
                    &archive,
                    "mtp_linear",
                    cfg.dim,
                    cfg.dim * 2,
                    true,
                )?,
                reserve_f32(
                    &mut plan,
                    &mut jobs,
                    &archive,
                    "mtp_layers.0.attention_norm.weight".to_owned(),
                    vec![cfg.dim],
                )?,
                PMqa {
                    wq: reserve_lin(
                        &mut plan,
                        &mut jobs,
                        &archive,
                        "mtp_layers.0.attention.wq",
                        cfg.n_heads * cfg.head_dim,
                        cfg.dim,
                        true,
                    )?,
                    wk: reserve_lin(
                        &mut plan,
                        &mut jobs,
                        &archive,
                        "mtp_layers.0.attention.wk",
                        cfg.head_dim,
                        cfg.dim,
                        true,
                    )?,
                    wv: reserve_lin(
                        &mut plan,
                        &mut jobs,
                        &archive,
                        "mtp_layers.0.attention.wv",
                        cfg.head_dim,
                        cfg.dim,
                        true,
                    )?,
                    wo: reserve_lin(
                        &mut plan,
                        &mut jobs,
                        &archive,
                        "mtp_layers.0.attention.wo",
                        cfg.dim,
                        cfg.n_heads * cfg.head_dim,
                        true,
                    )?,
                    idx: Some(PIdx {
                        qin_w: reserve_f32(
                            &mut plan,
                            &mut jobs,
                            &archive,
                            "mtp_layers.0.attention.indexer.q_input_norm.weight".to_owned(),
                            vec![cfg.dim],
                        )?,
                        qin_b: reserve_f32(
                            &mut plan,
                            &mut jobs,
                            &archive,
                            "mtp_layers.0.attention.indexer.q_input_norm.bias".to_owned(),
                            vec![cfg.dim],
                        )?,
                        wq_b: reserve_lin(
                            &mut plan,
                            &mut jobs,
                            &archive,
                            "mtp_layers.0.attention.indexer.wq_b",
                            cfg.dsa_n_heads * cfg.dsa_head_dim,
                            cfg.dim,
                            true,
                        )?,
                        wk: reserve_lin(
                            &mut plan,
                            &mut jobs,
                            &archive,
                            "mtp_layers.0.attention.indexer.wk",
                            cfg.dsa_head_dim,
                            cfg.dim,
                            false,
                        )?,
                        wp: reserve_lin(
                            &mut plan,
                            &mut jobs,
                            &archive,
                            "mtp_layers.0.attention.indexer.weights_proj",
                            cfg.dsa_n_heads,
                            cfg.dim,
                            false,
                        )?,
                        kn_w: reserve_f32(
                            &mut plan,
                            &mut jobs,
                            &archive,
                            "mtp_layers.0.attention.indexer.k_norm.weight".to_owned(),
                            vec![cfg.dsa_head_dim],
                        )?,
                        kn_b: reserve_f32(
                            &mut plan,
                            &mut jobs,
                            &archive,
                            "mtp_layers.0.attention.indexer.k_norm.bias".to_owned(),
                            vec![cfg.dsa_head_dim],
                        )?,
                    }),
                },
                reserve_f32(
                    &mut plan,
                    &mut jobs,
                    &archive,
                    "mtp_layers.0.ffn_norm.weight".to_owned(),
                    vec![cfg.dim],
                )?,
                PMoe {
                    moe_table_id: tid,
                    s_rl: None,
                    s_norm: reserve_f32(
                        &mut plan,
                        &mut jobs,
                        &archive,
                        "mtp_layers.0.shortcut_moe_pre_norm.weight".to_owned(),
                        vec![cfg.dim],
                    )?,
                    gate: reserve_lin(
                        &mut plan,
                        &mut jobs,
                        &archive,
                        "mtp_layers.0.gate",
                        cfg.moe_num_experts,
                        cfg.dim,
                        false,
                    )?,
                    biases,
                    down: reserve_lin(
                        &mut plan,
                        &mut jobs,
                        &archive,
                        "mtp_layers.0.routed_expert_down_proj",
                        cfg.moe_latent_dim,
                        cfg.dim,
                        false,
                    )?,
                    l_norm: reserve_f32(
                        &mut plan,
                        &mut jobs,
                        &archive,
                        "mtp_layers.0.routed_expert_norm.weight".to_owned(),
                        vec![cfg.moe_latent_dim],
                    )?,
                    up: reserve_lin(
                        &mut plan,
                        &mut jobs,
                        &archive,
                        "mtp_layers.0.routed_expert_up_proj",
                        cfg.dim,
                        cfg.moe_latent_dim,
                        false,
                    )?,
                    sh_w1: reserve_lin(
                        &mut plan,
                        &mut jobs,
                        &archive,
                        "mtp_layers.0.shared_experts.w1",
                        sh_h,
                        cfg.dim,
                        true,
                    )?,
                    sh_w2: reserve_lin(
                        &mut plan,
                        &mut jobs,
                        &archive,
                        "mtp_layers.0.shared_experts.w2",
                        cfg.dim,
                        sh_h,
                        true,
                    )?,
                },
                reserve_f32(
                    &mut plan,
                    &mut jobs,
                    &archive,
                    "mtp_norm.weight".to_owned(),
                    vec![cfg.dim],
                )?,
            ))
        } else {
            None
        };

        // Phase 2: Allocate GPU spine arena & stream tensors in bounded parallel CPU
        // batches (reads + BF16->MXFP8 quantization across all cores, sequential GPU upload;
        // keeps peak host RAM tiny even on 30 GiB RAM machines while ~8x faster to load!).
        let arena = plan.allocate(&ctx)?;
        enum PreparedUpload {
            Words(usize, Vec<f32>),
            Bytes(usize, Vec<u8>),
            MxFp8 {
                w_id: usize,
                s_id: usize,
                qw: Vec<u8>,
                qs: Vec<u8>,
            },
        }
        let chunk_sz = std::thread::available_parallelism().map_or(8, |n| n.get().clamp(4, 16));
        let arch_ref = &archive;
        for chunk in jobs.chunks(chunk_sz) {
            let mut prepared: Vec<Result<PreparedUpload, Refusal>> =
                Vec::with_capacity(chunk.len());
            std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(chunk.len());
                for job in chunk {
                    handles.push(s.spawn(move || -> Result<PreparedUpload, Refusal> {
                        match job {
                            UploadJob::F32FromBf16OrF32 {
                                id,
                                name,
                                shape: sh,
                            } => {
                                let vals = arch_ref
                                    .read_f32_vec(name, sh)
                                    .map_err(|e| shape("nemochonk-load", e))?;
                                Ok(PreparedUpload::Words(*id, vals))
                            }
                            UploadJob::Bf16Raw { id, name } => {
                                let bytes = arch_ref
                                    .read_bytes(name)
                                    .map_err(|e| shape("nemochonk-load", e))?;
                                Ok(PreparedUpload::Bytes(*id, bytes))
                            }
                            UploadJob::MxFp8FromQscale {
                                w_id,
                                s_id,
                                w_name,
                                s_name,
                                rows,
                                cols,
                            } => {
                                let w_bytes = arch_ref
                                    .read_bytes(w_name)
                                    .map_err(|e| shape("nemochonk-load", e))?;
                                let s_bytes = arch_ref
                                    .read_bytes(s_name)
                                    .map_err(|e| shape("nemochonk-load", e))?;
                                let (qw, qs) = quantize_bf16_to_mxfp8_with_qscale(
                                    &w_bytes, &s_bytes, *rows, *cols,
                                )
                                .map_err(|e| shape("nemochonk-mxfp8", e))?;
                                Ok(PreparedUpload::MxFp8 {
                                    w_id: *w_id,
                                    s_id: *s_id,
                                    qw,
                                    qs,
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
                match item? {
                    PreparedUpload::Words(id, vals) => arena.buf(id)?.upload_words(0, &vals)?,
                    PreparedUpload::Bytes(id, bytes) => arena.buf(id)?.upload(&bytes)?,
                    PreparedUpload::MxFp8 { w_id, s_id, qw, qs } => {
                        arena.buf(w_id)?.upload(&qw)?;
                        arena.buf(s_id)?.upload(&qs)?;
                    }
                }
            }
        }

        let mk_lin = |pl: PlannedLin| -> Result<DevLinear, Refusal> {
            Ok(match pl {
                PlannedLin::Bf16 { id, rows, cols } => DevLinear::Bf16 {
                    w: arena.buf(id)?,
                    rows,
                    cols,
                },
                PlannedLin::MxFp8 {
                    w_id,
                    s_id,
                    rows,
                    cols,
                } => DevLinear::MxFp8 {
                    w: arena.buf(w_id)?,
                    s: arena.buf(s_id)?,
                    rows,
                    cols,
                },
            })
        };
        let mk_mqa = |pm: PMqa| -> Result<DevSparseMqa, Refusal> {
            Ok(DevSparseMqa {
                wq: mk_lin(pm.wq)?,
                wk: mk_lin(pm.wk)?,
                wv: mk_lin(pm.wv)?,
                wo: mk_lin(pm.wo)?,
                indexer: match pm.idx {
                    Some(ix) => Some(DevIndexer {
                        q_input_norm_w: arena.buf(ix.qin_w)?,
                        q_input_norm_b: arena.buf(ix.qin_b)?,
                        wq_b: mk_lin(ix.wq_b)?,
                        wk: mk_lin(ix.wk)?,
                        weights_proj: mk_lin(ix.wp)?,
                        k_norm_w: arena.buf(ix.kn_w)?,
                        k_norm_b: arena.buf(ix.kn_b)?,
                    }),
                    None => None,
                },
            })
        };
        let mk_moe = |pm: PMoe| -> Result<DevShortcutMoe, Refusal> {
            Ok(DevShortcutMoe {
                moe_table_id: pm.moe_table_id,
                shortcut_read_logit: match pm.s_rl {
                    Some(id) => Some(arena.buf(id)?),
                    None => None,
                },
                shortcut_norm: arena.buf(pm.s_norm)?,
                gate: mk_lin(pm.gate)?,
                router_biases: pm.biases,
                down_proj: mk_lin(pm.down)?,
                latent_norm: arena.buf(pm.l_norm)?,
                up_proj: mk_lin(pm.up)?,
                shared: DevDenseMlp {
                    w1: mk_lin(pm.sh_w1)?,
                    w2: mk_lin(pm.sh_w2)?,
                },
            })
        };

        let mut blocks = Vec::with_capacity(pblocks.len());
        for pb in pblocks {
            let mixer = match pb.mixer {
                PMixer::Gdp(g) => DevMixer::Gdp(DevGdp {
                    wq: mk_lin(g.wq)?,
                    wk: mk_lin(g.wk)?,
                    wv: mk_lin(g.wv)?,
                    wo_gate: mk_lin(g.wo_gate)?,
                    w_decay: mk_lin(g.w_decay)?,
                    w_beta: mk_lin(g.w_beta)?,
                    wo: mk_lin(g.wo)?,
                    q_conv1d: arena.buf(g.qc)?,
                    k_conv1d: arena.buf(g.kc)?,
                    v_conv1d: arena.buf(g.vc)?,
                    a_log: arena.buf(g.a_log)?,
                    dt_bias: arena.buf(g.dt_bias)?,
                    o_norm: arena.buf(g.o_norm)?,
                }),
                PMixer::Mqa(m) => DevMixer::SparseMqa(mk_mqa(m)?),
            };
            let ffn = match pb.ffn {
                PFfn::None => DevFfn::None,
                PFfn::Dense(w1, w2) => DevFfn::Dense(DevDenseMlp {
                    w1: mk_lin(w1)?,
                    w2: mk_lin(w2)?,
                }),
                PFfn::Moe(m) => DevFfn::ShortcutMoE(mk_moe(m)?),
            };
            blocks.push(DevBlock {
                spec: pb.spec,
                attn_norm: arena.buf(pb.attn_norm)?,
                attn_conn: DevWideConn {
                    read_logit: arena.buf(pb.attn_conn.r)?,
                    write_logit: arena.buf(pb.attn_conn.w)?,
                    retention_logit: arena.buf(pb.attn_conn.ret)?,
                },
                mixer,
                ffn_norm: match pb.ffn_norm {
                    Some(id) => Some(arena.buf(id)?),
                    None => None,
                },
                ffn_conn: match pb.ffn_conn {
                    Some(c) => Some(DevWideConn {
                        read_logit: arena.buf(c.r)?,
                        write_logit: arena.buf(c.w)?,
                        retention_logit: arena.buf(c.ret)?,
                    }),
                    None => None,
                },
                ffn,
            });
        }

        let mtp = match planned_mtp {
            Some((ne, nh, eh, an, attn, fn_, moe, fin)) => Some(DevMtp {
                norm_e: arena.buf(ne)?,
                norm_h: arena.buf(nh)?,
                eh_proj: mk_lin(eh)?,
                attn_norm: arena.buf(an)?,
                attn: mk_mqa(attn)?,
                ffn_norm: arena.buf(fn_)?,
                moe: mk_moe(moe)?,
                final_norm: arena.buf(fin)?,
            }),
            None => None,
        };

        // Auto-size bounded GPU VRAM Expert LRU Cache from remaining free VRAM,
        // accurately subtracting KV + GDP state + activation scratch + 1 GiB driver safety headroom!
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
        let state_reserve = gdp_state_bytes
            .checked_add(mqa_cache_bytes)
            .and_then(|n| n.checked_add(64 * 1024 * 1024))
            .ok_or(Refusal::Size)?;
        let target_bytes = if opts.expert_vram_mib > 0 {
            opts.expert_vram_mib.saturating_mul(1024 * 1024)
        } else {
            let (free_vram, _total) = ctx.memory()?;
            free_vram.saturating_sub(state_reserve.saturating_add(1024 * 1024 * 1024))
        };
        let max_total_experts = expert_sources
            .iter()
            .map(Vec::len)
            .sum::<usize>()
            .max(cfg.moe_top_k);
        let lru_slots = (target_bytes / expert_bytes).clamp(cfg.moe_top_k, max_total_experts);
        let expert_cache = ExpertLruCache::new(&ctx, &cfg, lru_slots)?;

        let readout_buf = arena.buf(readout_id)?;
        let final_norm_buf = arena.buf(final_norm_id)?;
        let lm_head_lin = mk_lin(lm_head_pl)?;
        let row_bytes = cfg.dim * 2;
        Self::finish_init(
            cfg,
            opts.max_ctx,
            ctx,
            kernels,
            compute_stream,
            copy_stream,
            copy_done,
            arena,
            Some(archive),
            EmbedSource::Archive {
                loc: embed_loc,
                row_bytes,
            },
            blocks,
            readout_buf,
            final_norm_buf,
            lm_head_lin,
            mtp,
            expert_sources,
            expert_cache,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::needless_pass_by_value)]
    fn finish_init(
        cfg: NemoChonkConfig,
        max_ctx: usize,
        ctx: Context,
        kernels: NemoChonkCudaKernels,
        compute_stream: Stream,
        copy_stream: Stream,
        copy_done: Event,
        weight_arena: SlabArena,
        archive: Option<NemoChonkArchive>,
        embed_src: EmbedSource,
        blocks: Vec<DevBlock>,
        readout_logit: Buffer,
        final_norm: Buffer,
        lm_head: DevLinear,
        mtp: Option<DevMtp>,
        expert_sources: Vec<Vec<ExpertSource>>,
        expert_cache: ExpertLruCache,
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
            let conv_buf = ctx.alloc(
                conv_len
                    .checked_mul(conv_dim)
                    .and_then(|n| n.checked_mul(4))
                    .ok_or(Refusal::Size)?,
            )?;
            let ssm = ctx.alloc(ssm_len.checked_mul(4).ok_or(Refusal::Size)?)?;
            gdp_states.push(DevGdpState { conv_buf, ssm });
        }
        let mut mqa_caches = Vec::with_capacity(cfg.num_attn_layers);
        for blk in &blocks {
            if blk.spec.mixer == MixerKind::SparseMqa {
                let k = ctx.alloc(kv_buf_bytes)?;
                let v = ctx.alloc(kv_buf_bytes)?;
                let idx_k = if blk.spec.has_indexer {
                    Some(ctx.alloc(idx_buf_bytes)?)
                } else {
                    None
                };
                mqa_caches.push(DevMqaCache { k, v, idx_k });
            }
        }
        let mtp_mqa_cache = if mtp.is_some() {
            Some(DevMqaCache {
                k: ctx.alloc(kv_buf_bytes)?,
                v: ctx.alloc(kv_buf_bytes)?,
                idx_k: Some(ctx.alloc(idx_buf_bytes)?),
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

        let mut eng = Self {
            cfg: cfg.clone(),
            max_ctx,
            emb_buf: ctx.alloc(dim * 4)?,
            streams_buf: ctx.alloc(cfg.num_residual_streams * dim * 4)?,
            x_norm: ctx.alloc(dim * 4)?,
            routed_norm: ctx.alloc(dim * 4)?,
            mixer_out: ctx.alloc(dim * 4)?,
            ffn_out: ctx.alloc(dim * 4)?,
            routed_out: ctx.alloc(dim * 4)?,
            shared_out: ctx.alloc(dim * 4)?,
            hidden_out: ctx.alloc(dim * 4)?,
            logits_out: ctx.alloc(cfg.vocab_size * 4)?,
            gdp_q_raw: ctx.alloc(cfg.gdp_q_dim() * 4)?,
            gdp_k_raw: ctx.alloc(cfg.gdp_k_dim() * 4)?,
            gdp_v_raw: ctx.alloc(cfg.gdp_v_dim() * 4)?,
            gdp_q: ctx.alloc(cfg.gdp_q_dim() * 4)?,
            gdp_k: ctx.alloc(cfg.gdp_k_dim() * 4)?,
            gdp_v: ctx.alloc(cfg.gdp_v_dim() * 4)?,
            gdp_gate: ctx.alloc(cfg.gdp_o_dim() * 4)?,
            gdp_decay: ctx.alloc(cfg.gdp_n_v_heads * 4)?,
            gdp_beta: ctx.alloc(cfg.gdp_n_v_heads * cfg.gdp_num_householder * 4)?,
            gdp_core: ctx.alloc(cfg.gdp_o_dim() * 4)?,
            gdp_gated: ctx.alloc(cfg.gdp_o_dim() * 4)?,
            mqa_q: ctx.alloc(cfg.n_heads * cfg.head_dim * 4)?,
            mqa_k: ctx.alloc(cfg.head_dim * 4)?,
            mqa_v: ctx.alloc(cfg.head_dim * 4)?,
            mqa_attn: ctx.alloc(cfg.n_heads * cfg.head_dim * 4)?,
            idx_q_in: ctx.alloc(dim * 4)?,
            idx_q: ctx.alloc(cfg.dsa_n_heads * cfg.dsa_head_dim * 4)?,
            idx_k_raw: ctx.alloc(cfg.dsa_head_dim * 4)?,
            idx_k: ctx.alloc(cfg.dsa_head_dim * 4)?,
            idx_w: ctx.alloc(cfg.dsa_n_heads * 4)?,
            idx_scores: ctx.alloc(idx_scores_bytes)?,
            idx_topk_ids: ctx.alloc(idx_topk_bytes)?,
            mlp_h: ctx.alloc(max_mlp_bytes)?,
            router_logits: ctx.alloc(router_bytes)?,
            latent_in: ctx.alloc(latent_bytes)?,
            latent_acc: ctx.alloc(latent_bytes)?,
            latent_normed: ctx.alloc(latent_bytes)?,
            exp_h: ctx.alloc(exp_h_bytes)?,
            mtp_ne: ctx.alloc(dim * 4)?,
            mtp_nh: ctx.alloc(dim * 4)?,
            mtp_eh: ctx.alloc(dim * 2 * 4)?,
            mtp_res: ctx.alloc(dim * 4)?,
            mtp_hidden: ctx.alloc(dim * 4)?,
            host_emb_bf16: vec![0_u8; dim * 2],
            host_emb_f32: vec![0.0_f32; dim],
            host_router_logits: vec![0.0_f32; cfg.moe_num_experts],
            host_idx_scores: vec![0.0_f32; max_ctx],
            host_topk_ids: vec![0_u32; cfg.dsa_topk.max(1)],
            ctx,
            kernels,
            compute_stream,
            copy_stream,
            copy_done,
            _weight_arena: weight_arena,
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
            mqa_dirty_rows: max_ctx,
            mtp_dirty_rows: max_ctx,
            gdp_states,
            mqa_caches,
            mtp_mqa_cache,
        };
        eng.reset()?;
        Ok(eng)
    }

    /// Zero all GDP recurrent + conv1d states, all written Sparse MQA KV and
    /// DSA indexer caches, MTP KV cache, and trunk/MTP hidden buffers, and
    /// reset sequence positions to `0`.
    pub fn reset(&mut self) -> Result<(), Refusal> {
        self.expert_cache.abort_pending(&self.copy_stream);
        self.compute_stream.synchronize()?;
        let zero_chunk = vec![0.0_f32; 262_144]; // 1 MiB bounded host scratch
        let conv_words = (self.cfg.gdp_conv_kernel - 1)
            * (self.cfg.gdp_q_dim() + self.cfg.gdp_k_dim() + self.cfg.gdp_v_dim());
        let ssm_words = self.cfg.gdp_n_v_heads * self.cfg.gdp_v_head_dim * self.cfg.gdp_qk_head_dim;
        for gs in &self.gdp_states {
            zero_f32_words(&gs.conv_buf, conv_words, &zero_chunk)?;
            zero_f32_words(&gs.ssm, ssm_words, &zero_chunk)?;
        }
        if self.mqa_dirty_rows > 0 {
            let kv_words = self.mqa_dirty_rows * self.cfg.head_dim;
            let idx_words = self.mqa_dirty_rows * self.cfg.dsa_head_dim;
            for mc in &self.mqa_caches {
                zero_f32_words(&mc.k, kv_words, &zero_chunk)?;
                zero_f32_words(&mc.v, kv_words, &zero_chunk)?;
                if let Some(ik) = &mc.idx_k {
                    zero_f32_words(ik, idx_words, &zero_chunk)?;
                }
            }
        }
        if self.mtp_dirty_rows > 0
            && let Some(mc) = &self.mtp_mqa_cache
        {
            let kv_words = self.mtp_dirty_rows * self.cfg.head_dim;
            let idx_words = self.mtp_dirty_rows * self.cfg.dsa_head_dim;
            zero_f32_words(&mc.k, kv_words, &zero_chunk)?;
            zero_f32_words(&mc.v, kv_words, &zero_chunk)?;
            if let Some(ik) = &mc.idx_k {
                zero_f32_words(ik, idx_words, &zero_chunk)?;
            }
        }
        zero_f32_words(&self.hidden_out, self.cfg.dim, &zero_chunk)?;
        zero_f32_words(&self.mtp_hidden, self.cfg.dim, &zero_chunk)?;
        self.pos = 0;
        self.mtp_pos = 0;
        self.mtp_valid_len = 0;
        self.mqa_dirty_rows = 0;
        self.mtp_dirty_rows = 0;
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
            EmbedSource::Archive { loc, row_bytes } => {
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
                self.emb_buf.upload_words(0, &self.host_emb_f32)?;
            }
            EmbedSource::InMemF32(table) => {
                self.emb_buf
                    .upload_words(0, &table[tid * dim..(tid + 1) * dim])?;
            }
        }
        Ok(())
    }

    fn run_sparse_mqa(&mut self, mqa_idx_or_mtp: Option<usize>, pos: usize) -> Result<(), Refusal> {
        if mqa_idx_or_mtp.is_some() {
            self.mqa_dirty_rows = self.mqa_dirty_rows.max(pos + 1);
        } else {
            self.mtp_dirty_rows = self.mtp_dirty_rows.max(pos + 1);
        }
        let (mqa_w, cache) = if let Some(block_idx) = mqa_idx_or_mtp {
            let blk = &self.blocks[block_idx];
            let a_idx = blk
                .spec
                .attn_idx
                .ok_or_else(|| shape("nemochonk-mqa", "missing attn_idx"))?;
            let DevMixer::SparseMqa(w) = &blk.mixer else {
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

        let dim = self.cfg.dim as u32;
        let hd = self.cfg.head_dim as u32;
        let nh = self.cfg.n_heads as u32;
        let seq_len = pos + 1;

        mqa_w.wq.launch_gemv(
            &self.kernels,
            &self.compute_stream,
            &self.x_norm,
            &self.mqa_q,
        )?;
        mqa_w.wk.launch_gemv(
            &self.kernels,
            &self.compute_stream,
            &self.x_norm,
            &self.mqa_k,
        )?;
        mqa_w.wv.launch_gemv(
            &self.kernels,
            &self.compute_stream,
            &self.x_norm,
            &self.mqa_v,
        )?;
        self.kernels.store_kv_row.launch_on(
            Some(&self.compute_stream),
            hd.div_ceil(256),
            256,
            &[
                Arg::Buffer(&self.mqa_k),
                Arg::Buffer(&self.mqa_v),
                Arg::Buffer(&cache.k),
                Arg::Buffer(&cache.v),
                Arg::U32(pos as u32),
                Arg::U32(hd),
            ],
        )?;

        let mut use_topk = 0_u32;
        let mut n_sel = seq_len as u32;
        if let (Some(idx_w), Some(idx_k_cache)) = (&mqa_w.indexer, &cache.idx_k) {
            let dsa_hd = self.cfg.dsa_head_dim as u32;
            let dsa_nh = self.cfg.dsa_n_heads as u32;
            // Always update idx_k_cache at `pos` so future tokens > topk can score it!
            idx_w.wk.launch_gemv(
                &self.kernels,
                &self.compute_stream,
                &self.x_norm,
                &self.idx_k_raw,
            )?;
            self.kernels.layernorm.launch_on(
                Some(&self.compute_stream),
                1,
                256,
                &[
                    Arg::Buffer(&self.idx_k_raw),
                    Arg::Buffer(&idx_w.k_norm_w),
                    Arg::Buffer(&idx_w.k_norm_b),
                    Arg::Buffer(&self.idx_k),
                    Arg::U32(dsa_hd),
                    Arg::F32(self.cfg.dsa_norm_eps),
                ],
            )?;
            self.kernels.store_idx_k.launch_on(
                Some(&self.compute_stream),
                dsa_hd.div_ceil(256),
                256,
                &[
                    Arg::Buffer(&self.idx_k),
                    Arg::Buffer(idx_k_cache),
                    Arg::U32(pos as u32),
                    Arg::U32(dsa_hd),
                ],
            )?;

            if seq_len > self.cfg.dsa_topk {
                self.kernels.layernorm.launch_on(
                    Some(&self.compute_stream),
                    1,
                    256,
                    &[
                        Arg::Buffer(&self.x_norm),
                        Arg::Buffer(&idx_w.q_input_norm_w),
                        Arg::Buffer(&idx_w.q_input_norm_b),
                        Arg::Buffer(&self.idx_q_in),
                        Arg::U32(dim),
                        Arg::F32(self.cfg.dsa_norm_eps),
                    ],
                )?;
                idx_w.wq_b.launch_gemv(
                    &self.kernels,
                    &self.compute_stream,
                    &self.idx_q_in,
                    &self.idx_q,
                )?;
                idx_w.weights_proj.launch_gemv(
                    &self.kernels,
                    &self.compute_stream,
                    &self.x_norm,
                    &self.idx_w,
                )?;
                let w_scale = (self.cfg.dsa_head_dim as f32).powf(-0.5)
                    * (self.cfg.dsa_n_heads as f32).powf(-0.5);
                self.kernels.dsa_indexer_scores.launch_on(
                    Some(&self.compute_stream),
                    seq_len as u32,
                    32,
                    &[
                        Arg::Buffer(&self.idx_q),
                        Arg::Buffer(idx_k_cache),
                        Arg::Buffer(&self.idx_w),
                        Arg::Buffer(&self.idx_scores),
                        Arg::U32(seq_len as u32),
                        Arg::U32(dsa_nh),
                        Arg::U32(dsa_hd),
                        Arg::F32(w_scale),
                    ],
                )?;
                self.compute_stream.synchronize()?;
                self.idx_scores
                    .download_words(0, &mut self.host_idx_scores[..seq_len])?;
                let mut pairs: Vec<(f32, u32)> = (0..seq_len)
                    .map(|p| (self.host_idx_scores[p], p as u32))
                    .collect();
                pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                for (i, &(_, p)) in pairs.iter().take(self.cfg.dsa_topk).enumerate() {
                    self.host_topk_ids[i] = p;
                }
                self.idx_topk_ids
                    .upload_words(0, &self.host_topk_ids[..self.cfg.dsa_topk])?;
                use_topk = 1;
                n_sel = self.cfg.dsa_topk as u32;
            }
        }

        let scale = (self.cfg.head_dim as f32).powf(-0.5);
        self.kernels.sdsa_mqa_attn.launch_on(
            Some(&self.compute_stream),
            nh,
            32,
            &[
                Arg::Buffer(&self.mqa_q),
                Arg::Buffer(&cache.k),
                Arg::Buffer(&cache.v),
                Arg::Buffer(&self.idx_topk_ids),
                Arg::Buffer(&self.mqa_attn),
                Arg::U32(nh),
                Arg::U32(hd),
                Arg::U32(n_sel),
                Arg::U32(use_topk),
                Arg::F32(scale),
            ],
        )?;
        mqa_w.wo.launch_gemv(
            &self.kernels,
            &self.compute_stream,
            &self.mqa_attn,
            &self.mixer_out,
        )?;
        Ok(())
    }

    fn launch_routed_experts(&self, slot_ids: &[usize], weights: &[f32]) -> Result<(), Refusal> {
        let exp_h = self.cfg.moe_expert_hidden_dim as u32;
        let lat = self.cfg.moe_latent_dim as u32;
        for (k_idx, (&slot_idx, &w)) in slot_ids.iter().zip(weights).enumerate() {
            let slot = &self.expert_cache.slots[slot_idx];
            // w1 @ latent_in with fused clamped ReLU^2!
            self.kernels.mxfp4_gemv.launch_on(
                Some(&self.compute_stream),
                exp_h,
                32,
                &[
                    Arg::Buffer(&slot.w1),
                    Arg::Buffer(&slot.w1_s),
                    Arg::Buffer(&self.latent_in),
                    Arg::Buffer(&self.exp_h),
                    Arg::U32(exp_h),
                    Arg::U32(lat),
                    Arg::F32(self.cfg.clamp_scale),
                ],
            )?;
            // w2 @ exp_h fused with latent_acc = (k==0 ? w*y : latent_acc + w*y)!
            // Zero host-to-device sync on all 28 MoE layers!
            self.kernels.mxfp4_w2_accum.launch_on(
                Some(&self.compute_stream),
                lat,
                32,
                &[
                    Arg::Buffer(&slot.w2),
                    Arg::Buffer(&slot.w2_s),
                    Arg::Buffer(&self.exp_h),
                    Arg::Buffer(&self.latent_acc),
                    Arg::U32(lat),
                    Arg::U32(exp_h),
                    Arg::F32(w),
                    Arg::U32(u32::from(k_idx == 0)),
                ],
            )?;
        }
        Ok(())
    }

    /// Advance the KV/GDP recurrent state by one prompt token **without** running
    /// the `262,144 × dim` `lm_head` projection or downloading `1.05 MiB` of logits.
    pub fn prefill_token(&mut self, tok_id: u32) -> Result<(), Refusal> {
        let _ = self.step_inner(tok_id, false)?;
        Ok(())
    }

    /// Run one autoregressive trunk forward pass for `tok_id` and return FP32
    /// logits `[vocab_size]`.
    pub fn step(&mut self, tok_id: u32) -> Result<Vec<f32>, Refusal> {
        self.step_inner(tok_id, true)?
            .ok_or_else(|| shape("nemochonk-step", "expected logits"))
    }

    fn step_inner(
        &mut self,
        tok_id: u32,
        compute_logits: bool,
    ) -> Result<Option<Vec<f32>>, Refusal> {
        let res = self.step_inner_body(tok_id, compute_logits);
        if res.is_err() {
            self.expert_cache.abort_pending(&self.copy_stream);
        }
        res
    }

    fn step_inner_body(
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
        let eps = self.cfg.norm_eps;
        let max_forget = self.cfg.wide_residual_max_forget;
        let cur_pos = self.pos;

        // 1) Host `pread` token embedding -> GPU + replicate into 3 wide residual streams.
        self.load_token_embedding(tok_id)?;
        self.kernels.init_streams.launch_on(
            Some(&self.compute_stream),
            dim.div_ceil(256),
            256,
            &[
                Arg::Buffer(&self.emb_buf),
                Arg::Buffer(&self.streams_buf),
                Arg::U32(dim),
                Arg::U32(ns),
            ],
        )?;

        // 2) Execute all fused decoder blocks (40 in Nano) with Shortcut MoE async PCIe overlap!
        let n_blocks = self.blocks.len();
        for b_idx in 0..n_blocks {
            // 2a) SHORTCUT MoE PROLOGUE (BEFORE mixer!):
            //     Read pre-mixer streams -> router -> fire async PCIe DMA prefetch on `copy_stream`!
            let prefetch_info: Option<(Vec<usize>, Vec<f32>, bool)> =
                if let DevFfn::ShortcutMoE(moe) = &self.blocks[b_idx].ffn {
                    let s_rl = moe
                        .shortcut_read_logit
                        .as_ref()
                        .ok_or_else(|| shape("nemochonk-moe", "missing shortcut_read_logit"))?;
                    self.kernels.wide_read_rmsnorm.launch_on(
                        Some(&self.compute_stream),
                        1,
                        256,
                        &[
                            Arg::Buffer(&self.streams_buf),
                            Arg::Buffer(s_rl),
                            Arg::Buffer(&moe.shortcut_norm),
                            Arg::Buffer(&self.routed_norm),
                            Arg::U32(dim),
                            Arg::U32(ns),
                            Arg::F32(eps),
                        ],
                    )?;
                    moe.gate.launch_gemv(
                        &self.kernels,
                        &self.compute_stream,
                        &self.routed_norm,
                        &self.router_logits,
                    )?;
                    moe.down_proj.launch_gemv(
                        &self.kernels,
                        &self.compute_stream,
                        &self.routed_norm,
                        &self.latent_in,
                    )?;
                    self.compute_stream.synchronize()?;
                    // Previous MoE block's `wait_event(copy_done)` + this sync confirms
                    // any prior async DMA completed before we touch `expert_cache` again.
                    self.expert_cache.commit_pending();
                    self.router_logits
                        .download_words(0, &mut self.host_router_logits)?;
                    let (topk_ids, topk_weights) = route_sigmoid_bias_topk(
                        &self.host_router_logits,
                        moe.router_biases.as_deref(),
                        self.cfg.moe_top_k,
                        self.cfg.moe_routed_scale,
                        self.cfg.router_bias_space,
                    );
                    let tid = moe.moe_table_id;
                    let (slot_ids, dma_in_flight) = self.expert_cache.prepare_and_prefetch(
                        self.archive.as_ref(),
                        &self.expert_sources,
                        tid,
                        &topk_ids,
                        &self.copy_stream,
                        &self.copy_done,
                    )?;
                    Some((slot_ids, topk_weights, dma_in_flight))
                } else {
                    None
                };

            // 2b) MIXER (runs CONCURRENTLY on `compute_stream` while PCIe 5.0 DMA runs on `copy_stream`!)
            {
                let blk = &self.blocks[b_idx];
                self.kernels.wide_read_rmsnorm.launch_on(
                    Some(&self.compute_stream),
                    1,
                    256,
                    &[
                        Arg::Buffer(&self.streams_buf),
                        Arg::Buffer(&blk.attn_conn.read_logit),
                        Arg::Buffer(&blk.attn_norm),
                        Arg::Buffer(&self.x_norm),
                        Arg::U32(dim),
                        Arg::U32(ns),
                        Arg::F32(eps),
                    ],
                )?;
            }

            match self.blocks[b_idx].spec.mixer {
                MixerKind::Gdp => {
                    let blk = &self.blocks[b_idx];
                    let g_idx = blk
                        .spec
                        .gdp_idx
                        .ok_or_else(|| shape("nemochonk-gdp", "missing gdp_idx"))?;
                    let DevMixer::Gdp(g) = &blk.mixer else {
                        return Err(shape("nemochonk-gdp", "expected Gdp mixer"));
                    };
                    g.wq.launch_gemv(
                        &self.kernels,
                        &self.compute_stream,
                        &self.x_norm,
                        &self.gdp_q_raw,
                    )?;
                    g.wk.launch_gemv(
                        &self.kernels,
                        &self.compute_stream,
                        &self.x_norm,
                        &self.gdp_k_raw,
                    )?;
                    g.wv.launch_gemv(
                        &self.kernels,
                        &self.compute_stream,
                        &self.x_norm,
                        &self.gdp_v_raw,
                    )?;
                    g.wo_gate.launch_gemv(
                        &self.kernels,
                        &self.compute_stream,
                        &self.x_norm,
                        &self.gdp_gate,
                    )?;
                    g.w_decay.launch_gemv(
                        &self.kernels,
                        &self.compute_stream,
                        &self.x_norm,
                        &self.gdp_decay,
                    )?;
                    g.w_beta.launch_gemv(
                        &self.kernels,
                        &self.compute_stream,
                        &self.x_norm,
                        &self.gdp_beta,
                    )?;
                    let qd = self.cfg.gdp_q_dim() as u32;
                    let kd = self.cfg.gdp_k_dim() as u32;
                    let vd = self.cfg.gdp_v_dim() as u32;
                    let gs = &self.gdp_states[g_idx];
                    self.kernels.gdp_conv1d_silu.launch_on(
                        Some(&self.compute_stream),
                        (qd + kd + vd).div_ceil(256),
                        256,
                        &[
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
                            Arg::U32(qd),
                            Arg::U32(kd),
                            Arg::U32(vd),
                            Arg::U32(self.cfg.gdp_conv_kernel as u32),
                        ],
                    )?;
                    let (has_lb, lb) = match self.cfg.gdp_decay_lower_bound {
                        Some(v) => (1_u32, v),
                        None => (0_u32, 0.0_f32),
                    };
                    self.kernels.gdp_recur_h3.launch_dims(
                        Some(&self.compute_stream),
                        LaunchDims {
                            grid: [
                                self.cfg.gdp_n_v_heads as u32,
                                self.cfg.gdp_v_head_dim as u32,
                                1,
                            ],
                            block: [32, 1, 1],
                            shared_mem_bytes: 0,
                        },
                        &[
                            Arg::Buffer(&self.gdp_q),
                            Arg::Buffer(&self.gdp_k),
                            Arg::Buffer(&self.gdp_v),
                            Arg::Buffer(&self.gdp_decay),
                            Arg::Buffer(&self.gdp_beta),
                            Arg::Buffer(&g.a_log),
                            Arg::Buffer(&g.dt_bias),
                            Arg::Buffer(&gs.ssm),
                            Arg::Buffer(&self.gdp_core),
                            Arg::U32(self.cfg.gdp_n_v_heads as u32),
                            Arg::U32(self.cfg.gdp_qk_head_dim as u32),
                            Arg::U32(self.cfg.gdp_v_head_dim as u32),
                            Arg::U32(self.cfg.gdp_num_householder as u32),
                            Arg::U32(has_lb),
                            Arg::F32(lb),
                        ],
                    )?;
                    self.kernels.gdp_gated_rmsnorm.launch_on(
                        Some(&self.compute_stream),
                        self.cfg.gdp_n_v_heads as u32,
                        32,
                        &[
                            Arg::Buffer(&self.gdp_core),
                            Arg::Buffer(&self.gdp_gate),
                            Arg::Buffer(&g.o_norm),
                            Arg::Buffer(&self.gdp_gated),
                            Arg::U32(self.cfg.gdp_n_v_heads as u32),
                            Arg::U32(self.cfg.gdp_v_head_dim as u32),
                            Arg::F32(eps),
                        ],
                    )?;
                    g.wo.launch_gemv(
                        &self.kernels,
                        &self.compute_stream,
                        &self.gdp_gated,
                        &self.mixer_out,
                    )?;
                }
                MixerKind::SparseMqa => {
                    self.run_sparse_mqa(Some(b_idx), cur_pos)?;
                }
            }

            // Write mixer output into wide residual streams
            {
                let blk = &self.blocks[b_idx];
                self.kernels.wide_write.launch_dims(
                    Some(&self.compute_stream),
                    LaunchDims {
                        grid: [dim.div_ceil(256), ns, 1],
                        block: [256, 1, 1],
                        shared_mem_bytes: 0,
                    },
                    &[
                        Arg::Buffer(&self.streams_buf),
                        Arg::Buffer(&self.mixer_out),
                        Arg::Buffer(&blk.attn_conn.write_logit),
                        Arg::Buffer(&blk.attn_conn.retention_logit),
                        Arg::U32(dim),
                        Arg::U32(ns),
                        Arg::F32(max_forget),
                    ],
                )?;
            }

            // 2c) FFN / SHORTCUT MoE EPILOGUE
            match &self.blocks[b_idx].ffn {
                DevFfn::None => {}
                DevFfn::Dense(mlp) => {
                    let blk = &self.blocks[b_idx];
                    let fn_ = blk
                        .ffn_norm
                        .as_ref()
                        .ok_or_else(|| shape("nemochonk-ffn", "missing ffn_norm"))?;
                    let fc = blk
                        .ffn_conn
                        .as_ref()
                        .ok_or_else(|| shape("nemochonk-ffn", "missing ffn_conn"))?;
                    self.kernels.wide_read_rmsnorm.launch_on(
                        Some(&self.compute_stream),
                        1,
                        256,
                        &[
                            Arg::Buffer(&self.streams_buf),
                            Arg::Buffer(&fc.read_logit),
                            Arg::Buffer(fn_),
                            Arg::Buffer(&self.x_norm),
                            Arg::U32(dim),
                            Arg::U32(ns),
                            Arg::F32(eps),
                        ],
                    )?;
                    mlp.w1.launch_gemv(
                        &self.kernels,
                        &self.compute_stream,
                        &self.x_norm,
                        &self.mlp_h,
                    )?;
                    self.kernels.clamped_relu2.launch_on(
                        Some(&self.compute_stream),
                        (self.cfg.hidden_dim as u32).div_ceil(256),
                        256,
                        &[
                            Arg::Buffer(&self.mlp_h),
                            Arg::U32(self.cfg.hidden_dim as u32),
                            Arg::F32(self.cfg.clamp_scale),
                        ],
                    )?;
                    mlp.w2.launch_gemv(
                        &self.kernels,
                        &self.compute_stream,
                        &self.mlp_h,
                        &self.ffn_out,
                    )?;
                    self.kernels.wide_write.launch_dims(
                        Some(&self.compute_stream),
                        LaunchDims {
                            grid: [dim.div_ceil(256), ns, 1],
                            block: [256, 1, 1],
                            shared_mem_bytes: 0,
                        },
                        &[
                            Arg::Buffer(&self.streams_buf),
                            Arg::Buffer(&self.ffn_out),
                            Arg::Buffer(&fc.write_logit),
                            Arg::Buffer(&fc.retention_logit),
                            Arg::U32(dim),
                            Arg::U32(ns),
                            Arg::F32(max_forget),
                        ],
                    )?;
                }
                DevFfn::ShortcutMoE(moe) => {
                    let blk = &self.blocks[b_idx];
                    let fn_ = blk
                        .ffn_norm
                        .as_ref()
                        .ok_or_else(|| shape("nemochonk-moe", "missing ffn_norm"))?;
                    let fc = blk
                        .ffn_conn
                        .as_ref()
                        .ok_or_else(|| shape("nemochonk-moe", "missing ffn_conn"))?;
                    // Run shared expert FIRST (overlapped even further with copy_stream DMA!)
                    self.kernels.wide_read_rmsnorm.launch_on(
                        Some(&self.compute_stream),
                        1,
                        256,
                        &[
                            Arg::Buffer(&self.streams_buf),
                            Arg::Buffer(&fc.read_logit),
                            Arg::Buffer(fn_),
                            Arg::Buffer(&self.x_norm),
                            Arg::U32(dim),
                            Arg::U32(ns),
                            Arg::F32(eps),
                        ],
                    )?;
                    let sh_h =
                        (self.cfg.moe_expert_hidden_dim * self.cfg.moe_num_shared_experts) as u32;
                    moe.shared.w1.launch_gemv(
                        &self.kernels,
                        &self.compute_stream,
                        &self.x_norm,
                        &self.mlp_h,
                    )?;
                    self.kernels.clamped_relu2.launch_on(
                        Some(&self.compute_stream),
                        sh_h.div_ceil(256),
                        256,
                        &[
                            Arg::Buffer(&self.mlp_h),
                            Arg::U32(sh_h),
                            Arg::F32(self.cfg.clamp_scale),
                        ],
                    )?;
                    moe.shared.w2.launch_gemv(
                        &self.kernels,
                        &self.compute_stream,
                        &self.mlp_h,
                        &self.shared_out,
                    )?;

                    // GPU-side zero-stall wait for async PCIe DMA of routed experts!
                    let (slot_ids, topk_weights, dma_in_flight) = prefetch_info
                        .ok_or_else(|| shape("nemochonk-moe", "missing prefetch_info"))?;
                    if dma_in_flight {
                        self.compute_stream.wait_event(&self.copy_done)?;
                    }
                    self.launch_routed_experts(&slot_ids, &topk_weights)?;

                    // Round FP32 latent sum to BF16 once before latent RMSNorm -> up_proj
                    self.kernels.rmsnorm.launch_on(
                        Some(&self.compute_stream),
                        1,
                        256,
                        &[
                            Arg::Buffer(&self.latent_acc),
                            Arg::Buffer(&moe.latent_norm),
                            Arg::Buffer(&self.latent_normed),
                            Arg::U32(self.cfg.moe_latent_dim as u32),
                            Arg::F32(eps),
                            Arg::U32(1),
                        ],
                    )?;
                    moe.up_proj.launch_gemv(
                        &self.kernels,
                        &self.compute_stream,
                        &self.latent_normed,
                        &self.routed_out,
                    )?;
                    self.kernels.vec_add.launch_on(
                        Some(&self.compute_stream),
                        dim.div_ceil(256),
                        256,
                        &[
                            Arg::Buffer(&self.ffn_out),
                            Arg::Buffer(&self.routed_out),
                            Arg::Buffer(&self.shared_out),
                            Arg::U32(dim),
                        ],
                    )?;
                    self.kernels.wide_write.launch_dims(
                        Some(&self.compute_stream),
                        LaunchDims {
                            grid: [dim.div_ceil(256), ns, 1],
                            block: [256, 1, 1],
                            shared_mem_bytes: 0,
                        },
                        &[
                            Arg::Buffer(&self.streams_buf),
                            Arg::Buffer(&self.ffn_out),
                            Arg::Buffer(&fc.write_logit),
                            Arg::Buffer(&fc.retention_logit),
                            Arg::U32(dim),
                            Arg::U32(ns),
                            Arg::F32(max_forget),
                        ],
                    )?;
                }
            }
        }

        // 3) Final Wide Residual readout + RMSNorm -> hidden_out (always kept
        //    up to date so `prefill_token` followed by `snapshot` or `mtp_step`
        //    matches `step`!), then optional LM head logits.
        self.kernels.wide_read_rmsnorm.launch_on(
            Some(&self.compute_stream),
            1,
            256,
            &[
                Arg::Buffer(&self.streams_buf),
                Arg::Buffer(&self.readout_logit),
                Arg::Buffer(&self.final_norm),
                Arg::Buffer(&self.hidden_out),
                Arg::U32(dim),
                Arg::U32(ns),
                Arg::F32(eps),
            ],
        )?;
        if compute_logits {
            self.lm_head.launch_gemv(
                &self.kernels,
                &self.compute_stream,
                &self.hidden_out,
                &self.logits_out,
            )?;
            self.compute_stream.synchronize()?;
            self.expert_cache.commit_pending();

            let mut logits = vec![0.0_f32; self.cfg.vocab_size];
            self.logits_out.download_words(0, &mut logits)?;
            self.pos += 1;
            Ok(Some(logits))
        } else {
            self.compute_stream.synchronize()?;
            self.expert_cache.commit_pending();
            self.pos += 1;
            Ok(None)
        }
    }

    /// Run one Depth-3 MTP draft step using `tok_id` and the latest hidden state
    /// (`use_trunk_hidden = true` for draft step 0, `false` for chained steps 1..2),
    /// returning FP32 draft logits `[vocab_size]`.
    pub fn mtp_step(&mut self, tok_id: u32, use_trunk_hidden: bool) -> Result<Vec<f32>, Refusal> {
        let res = self.mtp_step_body(tok_id, use_trunk_hidden);
        if res.is_err() {
            self.expert_cache.abort_pending(&self.copy_stream);
        }
        res
    }

    fn mtp_step_body(&mut self, tok_id: u32, use_trunk_hidden: bool) -> Result<Vec<f32>, Refusal> {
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
        let eps = self.cfg.norm_eps;
        let cur_mtp_pos = self.mtp_pos;

        self.load_token_embedding(tok_id)?;
        {
            let mtp = self
                .mtp
                .as_ref()
                .ok_or_else(|| shape("nemochonk-mtp", "MTP head not loaded"))?;
            self.kernels.rmsnorm.launch_on(
                Some(&self.compute_stream),
                1,
                256,
                &[
                    Arg::Buffer(&self.emb_buf),
                    Arg::Buffer(&mtp.norm_e),
                    Arg::Buffer(&self.mtp_ne),
                    Arg::U32(dim),
                    Arg::F32(eps),
                    Arg::U32(0),
                ],
            )?;
            let prev_h = if use_trunk_hidden {
                &self.hidden_out
            } else {
                &self.mtp_hidden
            };
            self.kernels.rmsnorm.launch_on(
                Some(&self.compute_stream),
                1,
                256,
                &[
                    Arg::Buffer(prev_h),
                    Arg::Buffer(&mtp.norm_h),
                    Arg::Buffer(&self.mtp_nh),
                    Arg::U32(dim),
                    Arg::F32(eps),
                    Arg::U32(0),
                ],
            )?;
            self.kernels.eh_concat.launch_on(
                Some(&self.compute_stream),
                dim.div_ceil(256),
                256,
                &[
                    Arg::Buffer(&self.mtp_ne),
                    Arg::Buffer(&self.mtp_nh),
                    Arg::Buffer(&self.mtp_eh),
                    Arg::U32(dim),
                ],
            )?;
            mtp.eh_proj.launch_gemv(
                &self.kernels,
                &self.compute_stream,
                &self.mtp_eh,
                &self.mtp_res,
            )?;
        }

        // Shortcut MoE prologue BEFORE MTP Sparse MQA!
        let (slot_ids, topk_weights, dma_in_flight) = {
            let mtp = self
                .mtp
                .as_ref()
                .ok_or_else(|| shape("nemochonk-mtp", "MTP head not loaded"))?;
            self.kernels.rmsnorm.launch_on(
                Some(&self.compute_stream),
                1,
                256,
                &[
                    Arg::Buffer(&self.mtp_res),
                    Arg::Buffer(&mtp.moe.shortcut_norm),
                    Arg::Buffer(&self.routed_norm),
                    Arg::U32(dim),
                    Arg::F32(eps),
                    Arg::U32(0),
                ],
            )?;
            mtp.moe.gate.launch_gemv(
                &self.kernels,
                &self.compute_stream,
                &self.routed_norm,
                &self.router_logits,
            )?;
            mtp.moe.down_proj.launch_gemv(
                &self.kernels,
                &self.compute_stream,
                &self.routed_norm,
                &self.latent_in,
            )?;
            self.compute_stream.synchronize()?;
            self.expert_cache.commit_pending();
            self.router_logits
                .download_words(0, &mut self.host_router_logits)?;
            let (topk_ids, topk_weights) = route_sigmoid_bias_topk(
                &self.host_router_logits,
                mtp.moe.router_biases.as_deref(),
                self.cfg.moe_top_k,
                self.cfg.moe_routed_scale,
                self.cfg.router_bias_space,
            );
            let tid = mtp.moe.moe_table_id;
            let (slot_ids, dma_in_flight) = self.expert_cache.prepare_and_prefetch(
                self.archive.as_ref(),
                &self.expert_sources,
                tid,
                &topk_ids,
                &self.copy_stream,
                &self.copy_done,
            )?;
            (slot_ids, topk_weights, dma_in_flight)
        };

        // MTP Sparse MQA attention (overlapped with PCIe DMA!)
        {
            let mtp = self
                .mtp
                .as_ref()
                .ok_or_else(|| shape("nemochonk-mtp", "MTP head not loaded"))?;
            self.kernels.rmsnorm.launch_on(
                Some(&self.compute_stream),
                1,
                256,
                &[
                    Arg::Buffer(&self.mtp_res),
                    Arg::Buffer(&mtp.attn_norm),
                    Arg::Buffer(&self.x_norm),
                    Arg::U32(dim),
                    Arg::F32(eps),
                    Arg::U32(0),
                ],
            )?;
        }
        self.run_sparse_mqa(None, cur_mtp_pos)?;
        self.kernels.vec_add.launch_on(
            Some(&self.compute_stream),
            dim.div_ceil(256),
            256,
            &[
                Arg::Buffer(&self.mtp_res),
                Arg::Buffer(&self.mtp_res),
                Arg::Buffer(&self.mixer_out),
                Arg::U32(dim),
            ],
        )?;

        // MTP shared expert + routed experts + final norm -> LM head
        {
            let mtp = self
                .mtp
                .as_ref()
                .ok_or_else(|| shape("nemochonk-mtp", "MTP head not loaded"))?;
            self.kernels.rmsnorm.launch_on(
                Some(&self.compute_stream),
                1,
                256,
                &[
                    Arg::Buffer(&self.mtp_res),
                    Arg::Buffer(&mtp.ffn_norm),
                    Arg::Buffer(&self.x_norm),
                    Arg::U32(dim),
                    Arg::F32(eps),
                    Arg::U32(0),
                ],
            )?;
            let sh_h = (self.cfg.moe_expert_hidden_dim * self.cfg.moe_num_shared_experts) as u32;
            mtp.moe.shared.w1.launch_gemv(
                &self.kernels,
                &self.compute_stream,
                &self.x_norm,
                &self.mlp_h,
            )?;
            self.kernels.clamped_relu2.launch_on(
                Some(&self.compute_stream),
                sh_h.div_ceil(256),
                256,
                &[
                    Arg::Buffer(&self.mlp_h),
                    Arg::U32(sh_h),
                    Arg::F32(self.cfg.clamp_scale),
                ],
            )?;
            mtp.moe.shared.w2.launch_gemv(
                &self.kernels,
                &self.compute_stream,
                &self.mlp_h,
                &self.shared_out,
            )?;
        }

        if dma_in_flight {
            self.compute_stream.wait_event(&self.copy_done)?;
        }
        self.launch_routed_experts(&slot_ids, &topk_weights)?;

        {
            let mtp = self
                .mtp
                .as_ref()
                .ok_or_else(|| shape("nemochonk-mtp", "MTP head not loaded"))?;
            self.kernels.rmsnorm.launch_on(
                Some(&self.compute_stream),
                1,
                256,
                &[
                    Arg::Buffer(&self.latent_acc),
                    Arg::Buffer(&mtp.moe.latent_norm),
                    Arg::Buffer(&self.latent_normed),
                    Arg::U32(self.cfg.moe_latent_dim as u32),
                    Arg::F32(eps),
                    Arg::U32(1),
                ],
            )?;
            mtp.moe.up_proj.launch_gemv(
                &self.kernels,
                &self.compute_stream,
                &self.latent_normed,
                &self.routed_out,
            )?;
            self.kernels.vec_add.launch_on(
                Some(&self.compute_stream),
                dim.div_ceil(256),
                256,
                &[
                    Arg::Buffer(&self.ffn_out),
                    Arg::Buffer(&self.routed_out),
                    Arg::Buffer(&self.shared_out),
                    Arg::U32(dim),
                ],
            )?;
            self.kernels.vec_add.launch_on(
                Some(&self.compute_stream),
                dim.div_ceil(256),
                256,
                &[
                    Arg::Buffer(&self.mtp_res),
                    Arg::Buffer(&self.mtp_res),
                    Arg::Buffer(&self.ffn_out),
                    Arg::U32(dim),
                ],
            )?;
            self.kernels.rmsnorm.launch_on(
                Some(&self.compute_stream),
                1,
                256,
                &[
                    Arg::Buffer(&self.mtp_res),
                    Arg::Buffer(&mtp.final_norm),
                    Arg::Buffer(&self.mtp_hidden),
                    Arg::U32(dim),
                    Arg::F32(eps),
                    Arg::U32(0),
                ],
            )?;
        }

        self.lm_head.launch_gemv(
            &self.kernels,
            &self.compute_stream,
            &self.mtp_hidden,
            &self.logits_out,
        )?;
        self.compute_stream.synchronize()?;
        self.expert_cache.commit_pending();

        let mut logits = vec![0.0_f32; self.cfg.vocab_size];
        self.logits_out.download_words(0, &mut logits)?;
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

    /// Capture a complete, portable RAM snapshot of the trunk GDP recurrent state,
    /// Sparse MQA KV + DSA indexer caches (`0..pos`), MTP KV cache (`0..mtp_pos`),
    /// and latest trunk/MTP hidden states (used for scope-isolated prefix caching
    /// and lossless Depth-3 MTP speculative rewind).
    pub fn snapshot(&mut self) -> Result<crate::nemochonk::NemoChonkStateSnapshot, Refusal> {
        self.compute_stream.synchronize()?;
        let conv_len = (self.cfg.gdp_conv_kernel - 1)
            * (self.cfg.gdp_q_dim() + self.cfg.gdp_k_dim() + self.cfg.gdp_v_dim());
        let ssm_len = self.cfg.gdp_n_v_heads * self.cfg.gdp_v_head_dim * self.cfg.gdp_qk_head_dim;

        let mut gdp_conv = Vec::with_capacity(self.gdp_states.len());
        let mut gdp_ssm = Vec::with_capacity(self.gdp_states.len());
        for gs in &self.gdp_states {
            let mut c = vec![0.0_f32; conv_len];
            let mut s = vec![0.0_f32; ssm_len];
            gs.conv_buf.download_words(0, &mut c)?;
            gs.ssm.download_words(0, &mut s)?;
            gdp_conv.push(c);
            gdp_ssm.push(s);
        }

        let kv_words = self.pos * self.cfg.head_dim;
        let idx_words = self.pos * self.cfg.dsa_head_dim;
        let mut mqa_k = Vec::with_capacity(self.mqa_caches.len());
        let mut mqa_v = Vec::with_capacity(self.mqa_caches.len());
        let mut mqa_idx_k = Vec::with_capacity(self.mqa_caches.len());
        for mc in &self.mqa_caches {
            let mut k = vec![0.0_f32; kv_words];
            let mut v = vec![0.0_f32; kv_words];
            if kv_words > 0 {
                mc.k.download_words(0, &mut k)?;
                mc.v.download_words(0, &mut v)?;
            }
            let ik = if let Some(ik_buf) = &mc.idx_k {
                let mut buf = vec![0.0_f32; idx_words];
                if idx_words > 0 {
                    ik_buf.download_words(0, &mut buf)?;
                }
                Some(buf)
            } else {
                None
            };
            mqa_k.push(k);
            mqa_v.push(v);
            mqa_idx_k.push(ik);
        }

        let mtp_kv_words = self.mtp_pos * self.cfg.head_dim;
        let mtp_idx_words = self.mtp_pos * self.cfg.dsa_head_dim;
        let (mtp_k, mtp_v, mtp_idx_k) = if let Some(mc) = &self.mtp_mqa_cache {
            let mut k = vec![0.0_f32; mtp_kv_words];
            let mut v = vec![0.0_f32; mtp_kv_words];
            if mtp_kv_words > 0 {
                mc.k.download_words(0, &mut k)?;
                mc.v.download_words(0, &mut v)?;
            }
            let ik = if let Some(ik_buf) = &mc.idx_k {
                let mut buf = vec![0.0_f32; mtp_idx_words];
                if mtp_idx_words > 0 {
                    ik_buf.download_words(0, &mut buf)?;
                }
                Some(buf)
            } else {
                None
            };
            (Some(k), Some(v), ik)
        } else {
            (None, None, None)
        };

        let mut last_hidden = vec![0.0_f32; self.cfg.dim];
        self.hidden_out.download_words(0, &mut last_hidden)?;
        let mut mtp_hidden = vec![0.0_f32; self.cfg.dim];
        self.mtp_hidden.download_words(0, &mut mtp_hidden)?;

        Ok(crate::nemochonk::NemoChonkStateSnapshot {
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

    /// Restore a previously captured [`crate::nemochonk::NemoChonkStateSnapshot`]
    /// bit-for-bit, validating every shape, optional cache presence, and context
    /// bound fail-closed BEFORE mutating any GPU buffer.
    pub fn rewind(
        &mut self,
        snap: &crate::nemochonk::NemoChonkStateSnapshot,
    ) -> Result<(), Refusal> {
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

        self.compute_stream.synchronize()?;
        // Record dirty row high-water marks BEFORE writing MQA/MTP rows so even
        // a partially failed upload is fully cleared on the next `reset()`.
        self.mqa_dirty_rows = self.mqa_dirty_rows.max(snap.pos);
        self.mtp_dirty_rows = self.mtp_dirty_rows.max(snap.mtp_pos);
        for (i, gs) in self.gdp_states.iter().enumerate() {
            gs.conv_buf.upload_words(0, &snap.gdp_conv[i])?;
            gs.ssm.upload_words(0, &snap.gdp_ssm[i])?;
        }
        for (i, mc) in self.mqa_caches.iter().enumerate() {
            if !snap.mqa_k[i].is_empty() {
                mc.k.upload_words(0, &snap.mqa_k[i])?;
                mc.v.upload_words(0, &snap.mqa_v[i])?;
            }
            if let (Some(ik_buf), Some(ik_src)) = (&mc.idx_k, &snap.mqa_idx_k[i])
                && !ik_src.is_empty()
            {
                ik_buf.upload_words(0, ik_src)?;
            }
        }
        if let Some(mc) = &self.mtp_mqa_cache {
            if let (Some(k), Some(v)) = (&snap.mtp_k, &snap.mtp_v)
                && !k.is_empty()
            {
                mc.k.upload_words(0, k)?;
                mc.v.upload_words(0, v)?;
            }
            if let (Some(ik_buf), Some(ik_src)) = (&mc.idx_k, &snap.mtp_idx_k)
                && !ik_src.is_empty()
            {
                ik_buf.upload_words(0, ik_src)?;
            }
        }
        self.hidden_out.upload_words(0, &snap.last_hidden)?;
        self.mtp_hidden.upload_words(0, &snap.mtp_hidden)?;
        self.pos = snap.pos;
        self.mtp_pos = snap.mtp_pos;
        self.mtp_valid_len = snap.mtp_pos;
        Ok(())
    }

    /// Capture only the GDP recurrent state + `pos` / `mtp_pos` / `last_hidden` /
    /// `mtp_hidden` for fast speculative rollback (MQA KV caches are append-only so
    /// rewinding `pos` never requires touching prior KV rows).
    pub fn snapshot_speculative(
        &mut self,
    ) -> Result<crate::nemochonk::NemoChonkSpecSnapshot, Refusal> {
        self.compute_stream.synchronize()?;
        let conv_len = (self.cfg.gdp_conv_kernel - 1)
            * (self.cfg.gdp_q_dim() + self.cfg.gdp_k_dim() + self.cfg.gdp_v_dim());
        let ssm_len = self.cfg.gdp_n_v_heads * self.cfg.gdp_v_head_dim * self.cfg.gdp_qk_head_dim;
        let mut gdp_conv = Vec::with_capacity(self.gdp_states.len());
        let mut gdp_ssm = Vec::with_capacity(self.gdp_states.len());
        for gs in &self.gdp_states {
            let mut c = vec![0.0_f32; conv_len];
            let mut s = vec![0.0_f32; ssm_len];
            gs.conv_buf.download_words(0, &mut c)?;
            gs.ssm.download_words(0, &mut s)?;
            gdp_conv.push(c);
            gdp_ssm.push(s);
        }
        let mut last_hidden = vec![0.0_f32; self.cfg.dim];
        self.hidden_out.download_words(0, &mut last_hidden)?;
        let mut mtp_hidden = vec![0.0_f32; self.cfg.dim];
        self.mtp_hidden.download_words(0, &mut mtp_hidden)?;
        Ok(crate::nemochonk::NemoChonkSpecSnapshot {
            pos: self.pos,
            mtp_pos: self.mtp_pos,
            gdp_conv,
            gdp_ssm,
            last_hidden,
            mtp_hidden,
        })
    }

    /// Restore a [`crate::nemochonk::NemoChonkSpecSnapshot`] after speculative
    /// rejection, refusing forward jumps beyond already-written KV rows.
    pub fn rewind_speculative(
        &mut self,
        snap: &crate::nemochonk::NemoChonkSpecSnapshot,
    ) -> Result<(), Refusal> {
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
        self.compute_stream.synchronize()?;
        for (i, gs) in self.gdp_states.iter().enumerate() {
            gs.conv_buf.upload_words(0, &snap.gdp_conv[i])?;
            gs.ssm.upload_words(0, &snap.gdp_ssm[i])?;
        }
        self.hidden_out.upload_words(0, &snap.last_hidden)?;
        self.mtp_hidden.upload_words(0, &snap.mtp_hidden)?;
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
    use crate::ffi::cuda::Cuda;
    use crate::nemochonk::reference::{RefState, build_tiny_synthetic_model};

    fn open_cuda_for_test() -> Option<Context> {
        let res = Cuda::load()
            .and_then(|c| c.device(0))
            .and_then(|d| d.context());
        if std::env::var_os("SLIPSTONE_REQUIRE_CUDA").is_some() {
            Some(res.unwrap())
        } else {
            res.ok()
        }
    }

    #[test]
    fn cuda_matches_cpu_reference_across_gdp_sdsa_shortcut_mxfp4_moe_and_mtp() {
        let Some(ctx) = open_cuda_for_test() else {
            return;
        };

        let model = build_tiny_synthetic_model();
        let mut cpu_st = RefState::new(&model.cfg);
        let mut gpu = NemoChonkCudaEngine::from_ref_model(ctx, &model, 32).unwrap();

        let prompt = [1_u32, 7, 13, 21, 5, 19, 3]; // > dsa_topk=4!
        let mut max_diff = 0.0_f32;
        for &tok in &prompt {
            let cpu_logits = model.step(tok, &mut cpu_st).unwrap();
            let gpu_logits = gpu.step(tok).unwrap();
            assert_eq!(cpu_logits.len(), gpu_logits.len());
            for (&c, &g) in cpu_logits.iter().zip(&gpu_logits) {
                assert!(g.is_finite(), "non-finite GPU logit");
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
            assert_eq!(
                cpu_top, gpu_top,
                "argmax mismatch at tok={tok} (max_diff={max_diff})"
            );
        }
        assert!(
            max_diff < 5e-4,
            "CUDA vs CPU trunk max_diff too high: {max_diff}"
        );
        assert!(gpu.expert_cache_stats().hits > 0 || gpu.expert_cache_stats().misses > 0);

        // Verify Depth-3 MTP chain parity!
        let mut h = cpu_st.last_hidden.clone();
        let mut mtp_max_diff = 0.0_f32;
        for step in 0..3 {
            let draft_tok = (step as u32) + 2;
            let (cpu_dl, next_h) = model.mtp_step(draft_tok, &h, &mut cpu_st).unwrap();
            let gpu_dl = gpu.mtp_step(draft_tok, step == 0).unwrap();
            for (&c, &g) in cpu_dl.iter().zip(&gpu_dl) {
                assert!(g.is_finite(), "non-finite GPU MTP logit");
                mtp_max_diff = mtp_max_diff.max((c - g).abs());
            }
            h = next_h;
        }
        assert!(
            mtp_max_diff < 5e-4,
            "CUDA vs CPU MTP max_diff too high: {mtp_max_diff}"
        );

        // Verify snapshot + rewind bit-exactness on GPU!
        let snap = gpu.snapshot().unwrap();
        let after_a = gpu.step(11).unwrap();
        let _ = gpu.step(17).unwrap();
        gpu.rewind(&snap).unwrap();
        let after_b = gpu.step(11).unwrap();
        assert_eq!(after_a, after_b, "CUDA snapshot/rewind must be bit-exact!");

        // Verify chained MTP snapshot/rewind preserves `mtp_hidden` and rejects
        // forward speculative jumps or malformed snapshots fail-closed.
        let mtp_snap = gpu.snapshot().unwrap();
        let m1 = gpu.mtp_step(9, false).unwrap();
        gpu.rewind(&mtp_snap).unwrap();
        let m2 = gpu.mtp_step(9, false).unwrap();
        assert_eq!(
            m1, m2,
            "CUDA chained MTP snapshot/rewind must be bit-exact!"
        );

        let mut bad_snap = mtp_snap.clone();
        bad_snap.mqa_k[0].pop();
        assert!(gpu.rewind(&bad_snap).is_err());

        gpu.set_mtp_pos(999);
        assert_eq!(gpu.mtp_pos(), mtp_snap.mtp_pos + 1);

        // Verify failed LRU fill and pending-commit abort leave cache metadata clean.
        let before_map = gpu.expert_cache.key_to_slot.clone();
        let before_res = gpu.expert_cache.stats.resident_slots;
        let bad = gpu.expert_cache.prepare_and_prefetch(
            None,
            &gpu.expert_sources,
            0,
            &[9999],
            &gpu.copy_stream,
            &gpu.copy_done,
        );
        assert!(bad.is_err());
        assert_eq!(gpu.expert_cache.key_to_slot, before_map);
        assert_eq!(gpu.expert_cache.stats.resident_slots, before_res);
        gpu.expert_cache.abort_pending(&gpu.copy_stream);
        assert!(gpu.expert_cache.pending_commit.is_none());

        // Verify `prefill_token` updates `hidden_out` identically to `step`.
        let mut gpu_pre = NemoChonkCudaEngine::from_ref_model(
            Cuda::load().unwrap().device(0).unwrap().context().unwrap(),
            &model,
            32,
        )
        .unwrap();
        for &tok in &prompt {
            gpu_pre.prefill_token(tok).unwrap();
        }
        gpu.reset().unwrap();
        for &tok in &prompt {
            let _ = gpu.step(tok).unwrap();
        }
        let d_from_pre = gpu_pre.mtp_step(4, true).unwrap();
        let d_from_step = gpu.mtp_step(4, true).unwrap();
        assert_eq!(
            d_from_pre, d_from_step,
            "prefill_token must produce identical hidden_out to step"
        );
    }

    #[test]
    fn cuda_bf16_and_mxfp8_gemv_match_cpu_exact() {
        use crate::nemochonk::quant::{
            dot_bf16_row_f32, dot_mxfp8_row_f32, f32_to_bf16, fp8_e4m3_lut,
            quantize_bf16_to_mxfp8_with_qscale,
        };
        let Some(ctx) = open_cuda_for_test() else {
            return;
        };
        let k = NemoChonkCudaKernels::load(&ctx).unwrap();
        let stream = ctx.stream().unwrap();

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

        let d_bf = ctx.alloc(bf16_bytes.len()).unwrap();
        let d_qw = ctx.alloc(qw.len()).unwrap();
        let d_qs = ctx.alloc(qs.len()).unwrap();
        let d_x = ctx.alloc(cols * 4).unwrap();
        let d_y1 = ctx.alloc(rows * 4).unwrap();
        let d_y2 = ctx.alloc(rows * 4).unwrap();
        d_bf.upload(&bf16_bytes).unwrap();
        d_qw.upload(&qw).unwrap();
        d_qs.upload(&qs).unwrap();
        d_x.upload_words(0, &x).unwrap();

        k.bf16_gemv
            .launch_on(
                Some(&stream),
                rows as u32,
                32,
                &[
                    Arg::Buffer(&d_bf),
                    Arg::Buffer(&d_x),
                    Arg::Buffer(&d_y1),
                    Arg::U32(rows as u32),
                    Arg::U32(cols as u32),
                ],
            )
            .unwrap();
        k.mxfp8_gemv
            .launch_on(
                Some(&stream),
                rows as u32,
                32,
                &[
                    Arg::Buffer(&d_qw),
                    Arg::Buffer(&d_qs),
                    Arg::Buffer(&d_x),
                    Arg::Buffer(&d_y2),
                    Arg::U32(rows as u32),
                    Arg::U32(cols as u32),
                ],
            )
            .unwrap();
        stream.synchronize().unwrap();

        let mut y_bf = vec![0.0_f32; rows];
        let mut y_mx = vec![0.0_f32; rows];
        d_y1.download_words(0, &mut y_bf).unwrap();
        d_y2.download_words(0, &mut y_mx).unwrap();

        let lut = fp8_e4m3_lut();
        for r in 0..rows {
            let cpu_bf = dot_bf16_row_f32(&bf16_bytes[r * cols * 2..(r + 1) * cols * 2], &x);
            let cpu_mx = dot_mxfp8_row_f32(
                &qw[r * cols..(r + 1) * cols],
                &qs[r * (cols / 32)..(r + 1) * (cols / 32)],
                &x,
                &lut,
            );
            assert!(
                (y_bf[r] - cpu_bf).abs() < 1e-4,
                "bf16 gemv mismatch row {r}: gpu={} cpu={cpu_bf}",
                y_bf[r]
            );
            assert!(
                (y_mx[r] - cpu_mx).abs() < 1e-4,
                "mxfp8 gemv mismatch row {r}: gpu={} cpu={cpu_mx}",
                y_mx[r]
            );
        }
    }

    #[test]
    #[ignore = "Requires SLIPSTONE_TEST_NEMOCHONK_DIR pointing to NemoChonk-Nano-95B-A7B checkpoint on CUDA GPU"]
    fn live_nemochonk_nano_95b_smoke_on_5070ti() {
        use crate::nemochonk::tekken::{ReasoningEffort, TekkenTokenizer, tok_id};
        use std::time::Instant;

        let Some(dir_os) = std::env::var_os("SLIPSTONE_TEST_NEMOCHONK_DIR") else {
            return;
        };
        let dir = Path::new(&dir_os);
        let t0 = Instant::now();
        let tok = TekkenTokenizer::from_file(&dir.join("tekken.json")).unwrap();
        let cuda = Cuda::load().unwrap();
        let dev = cuda.device(0).unwrap();
        let ctx = dev.context().unwrap();
        let mut eng = NemoChonkCudaEngine::load_dir(
            ctx,
            dir,
            NemoChonkCudaOpts {
                max_ctx: 2048,
                use_mxfp8_spine: true,
                expert_vram_mib: 0,
                load_mtp: true,
            },
        )
        .unwrap();
        let load_s = t0.elapsed().as_secs_f64();
        let prompt = tok.render_single_turn(
            Some("You are a concise Rust engineer."),
            "What is the capital of France? Answer in one short sentence.",
            ReasoningEffort::None,
        );
        eprintln!(
            "Loaded NemoChonk-Nano-95B-A7B in {load_s:.2}s | prompt_toks={} | lru_cap={}",
            prompt.len(),
            eng.expert_cache_stats().capacity_slots
        );
        let tp = Instant::now();
        for &id in &prompt[..prompt.len() - 1] {
            eng.prefill_token(id).unwrap();
        }
        let mut logits = eng.step(*prompt.last().unwrap()).unwrap();
        let prefill_s = tp.elapsed().as_secs_f64();
        let td = Instant::now();
        let mut generated = Vec::new();
        for _ in 0..24 {
            let next = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as u32;
            if next == tok_id::EOS {
                break;
            }
            generated.push(next);
            logits = eng.step(next).unwrap();
        }
        let decode_s = td.elapsed().as_secs_f64();
        let text = tok.decode_lossy(&generated, true);
        let st = eng.expert_cache_stats();
        eprintln!(
            "LIVE 95B OUTPUT ({} toks in {decode_s:.2}s = {:.2} tok/s, prefill {:.2} tok/s, LRU hits={}/{} = {:.1}%, PCIe {:.2} GiB): {:?}",
            generated.len(),
            (generated.len() as f64) / decode_s.max(1e-6),
            (prompt.len() as f64) / prefill_s.max(1e-6),
            st.hits,
            st.hits + st.misses,
            100.0 * (st.hits as f64) / ((st.hits + st.misses).max(1) as f64),
            (st.bytes_transferred as f64) / (1024.0 * 1024.0 * 1024.0),
            text
        );
        assert_ne!(generated, [] as [u32; 0]);
        assert!(
            text.contains("Paris"),
            "expected coherent answer mentioning Paris, got: {text:?}"
        );
    }
}
