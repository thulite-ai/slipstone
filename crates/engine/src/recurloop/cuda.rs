//! Eager CUDA decode for packed Recurloop weights.
//!
//! Projections run as bf16 or `Q8_0` matrix-vector products with `f32`
//! accumulation. The router, norms, rotation, decay, attention, and the
//! horizontal residual stay in `f32`; `LayerNorm` reduces in `f64`. One
//! stream launches every kernel; nothing is captured into a graph. Every
//! launch grid is checked against the device's maximum grid dimensions, and
//! cache admission refuses a lane count whose launches would exceed them.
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
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    clippy::missing_panics_doc,
    reason = "launch sizes are checked, and the forward follows the reference schedule"
)]

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use super::config::{RecurloopConfig, RecurloopError, mul_usize, u64_len};
use super::kv::{KvSection, slot_index};
use super::packing::{self, BlockPack, CacheKey, HcPack, MatRef, PackedWeights, ScratchMap};
use super::ptx;
use super::reference::{RecurloopReference, StageProbe, StepResult};
use super::{CachePolicy, DecodeMode, WeightPrecision};
use crate::Refusal;
use crate::ffi::cuda::{ApprovedPtx, Arg, Context, Function, KernelParam, LaunchDims, Stream};
use crate::inkling2::{DeviceSlice, EntrySpec, parse_entries};

use KernelParam::{F32, Pointer as P, U32};

const RECUR_PTX: ApprovedPtx = ApprovedPtx::new("recurloop-eager", ptx::TEXT);

const BF16_GEMV: usize = 0;
const Q8_GEMV: usize = 1;
const GEMV_RIGHT: usize = 2;
const LAYERNORM: usize = 3;
const RMSNORM: usize = 4;
const RMS_SCALAR: usize = 5;
const ROPE: usize = 6;
const HEAD_RMS: usize = 7;
const KV_WRITE: usize = 8;
const GQA: usize = 9;
const SQRELU: usize = 10;
const DECAY: usize = 11;
const TANH_AFFINE: usize = 12;
const HC_MIX: usize = 13;
const HC_WRITE: usize = 14;
const SIGMOID_MUL: usize = 15;
const AXPY_GAIN: usize = 16;
const ADD: usize = 17;
const MUL_VEC: usize = 18;
const EMBED_BF16: usize = 19;
const EMBED_Q8: usize = 20;
const GATHER: usize = 21;
const FILL: usize = 22;
const COPY: usize = 23;
const SCALE_SPAN: usize = 24;
const LOOPCD: usize = 25;
const COPY_SPAN: usize = 26;
const KV_COPY_SLOT: usize = 27;

const ENTRIES: [EntrySpec; 28] = [
    EntrySpec {
        name: "rr_bf16_gemv_f32",
        params: &[P, P, P, U32, U32, U32, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "rr_q8_gemv_f32",
        params: &[P, P, P, U32, U32, U32, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "rr_gemv_right_f32",
        params: &[P, P, P, U32, U32, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "rr_layernorm_f32",
        params: &[P, P, P, P, U32, U32, U32, U32, U32, U32, F32],
    },
    EntrySpec {
        name: "rr_rmsnorm_f32",
        params: &[P, P, P, U32, U32, U32, U32, U32, U32, F32, F32],
    },
    EntrySpec {
        name: "rr_rms_scalar_f32",
        params: &[P, P, U32, U32, U32, U32, F32, F32],
    },
    EntrySpec {
        name: "rr_rope_f32",
        params: &[P, P, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "rr_head_rms_f32",
        params: &[P, U32, U32, U32, U32, F32],
    },
    EntrySpec {
        name: "rr_kv_write_f32",
        params: &[P, P, U32, U32, U32, U32, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "rr_causal_gqa_f32",
        params: &[
            P, P, P, P, U32, U32, U32, U32, U32, U32, U32, U32, U32, U32, U32, U32, F32,
        ],
    },
    EntrySpec {
        name: "rr_sqrelu_f32",
        params: &[P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "rr_decay_f32",
        params: &[P, P, P, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "rr_tanh_affine_f32",
        params: &[P, P, P, U32, U32, U32, U32, U32, F32],
    },
    EntrySpec {
        name: "rr_hc_mix_f32",
        params: &[P, P, P, P, P, U32, U32, U32, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "rr_hc_write_f32",
        params: &[P, P, P, P, U32, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "rr_sigmoid_mul_f32",
        params: &[P, P, P, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "rr_axpy_gain_f32",
        params: &[P, P, P, P, U32, U32, U32, U32, U32, U32, F32],
    },
    EntrySpec {
        name: "rr_add_f32",
        params: &[P, P, P, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "rr_mul_vec_f32",
        params: &[P, P, P, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "rr_embed_bf16",
        params: &[P, P, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "rr_embed_q8",
        params: &[P, P, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "rr_gather_f32",
        params: &[P, P, U32, U32, U32, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "rr_fill_f32",
        params: &[P, U32, U32, U32, F32],
    },
    EntrySpec {
        name: "rr_copy_f32",
        params: &[P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "rr_scale_span_f32",
        params: &[P, U32, U32, U32, U32, U32, U32, F32],
    },
    EntrySpec {
        name: "rr_loopcd_f32",
        params: &[P, U32, U32, U32, U32, U32, U32, F32, F32],
    },
    EntrySpec {
        name: "rr_copy_span_f32",
        params: &[P, U32, U32, U32],
    },
    EntrySpec {
        name: "rr_kv_copy_slot_f32",
        params: &[P, U32, U32, U32, U32, U32, U32, U32, U32, U32],
    },
];

/// Resident decode engine. Weights stay on the device for the life of this value.
#[derive(Debug)]
pub struct RecurloopCuda {
    ctx: Context,
    cfg: RecurloopConfig,
    precision: WeightPrecision,
    budget: u64,
    fixed: u64,
    stream: Stream,
    fns: Vec<Function>,
    host: PackedWeights,
    map: ScratchMap,
    packed: DeviceSlice<u8>,
    retained: DeviceSlice<f32>,
    act: DeviceSlice<f32>,
    fingerprint: [u8; 32],
    ledger: Arc<EngineLedger>,
    grid: [u32; 3],
}

/// Bytes of every resident cache, and how many of those caches have a live cursor.
#[derive(Debug)]
struct EngineLedger {
    live_cache_bytes: AtomicU64,
    live_cursors: AtomicUsize,
}

/// Reservations release themselves unless [`Reservation::commit`] disarms them.
struct Reservation {
    ledger: Arc<EngineLedger>,
    bytes: u64,
}

impl Drop for Reservation {
    fn drop(&mut self) {
        if self.bytes > 0 {
            self.ledger
                .live_cache_bytes
                .fetch_sub(self.bytes, Ordering::AcqRel);
            self.bytes = 0;
        }
    }
}

impl Reservation {
    fn commit(mut self) -> u64 {
        let bytes = self.bytes;
        self.bytes = 0;
        bytes
    }
}

/// One request's KV banks, committed hiddens, and token cursor.
///
/// A forked value is the device snapshot. Both store the [`CacheKey`] captured
/// at allocation.
#[derive(Debug)]
pub struct DeviceCache {
    key: CacheKey,
    policy: DecodeMode,
    capacity: usize,
    lanes: usize,
    slots: usize,
    kv_heads: usize,
    head_dim: usize,
    hidden: usize,
    stage_depth: usize,
    core_iterations: usize,
    passes: usize,
    cursor: usize,
    fingerprint: Option<[u8; 32]>,
    tokens: Vec<u32>,
    k: DeviceSlice<f32>,
    v: DeviceSlice<f32>,
    hiddens: DeviceSlice<f32>,
    ledger: Arc<EngineLedger>,
    accounted: u64,
    /// Set before an in-place bank write or Prompt-Split prefill and cleared
    /// only when it lands cleanly: while set, only a reset or a restore onto
    /// this cache is accepted.
    tainted: bool,
}

/// Host copy of a [`DeviceCache`], including the [`CacheKey`] at capture.
///
/// Capturing does not allocate device memory and does not count as a live cursor.
#[derive(Clone, Debug)]
pub struct CacheSnapshot {
    key: CacheKey,
    policy: DecodeMode,
    capacity: usize,
    lanes: usize,
    slots: usize,
    kv_heads: usize,
    head_dim: usize,
    hidden: usize,
    stage_depth: usize,
    core_iterations: usize,
    passes: usize,
    cursor: usize,
    fingerprint: Option<[u8; 32]>,
    tokens: Vec<u32>,
    k: Vec<f32>,
    v: Vec<f32>,
    hiddens: Vec<f32>,
}

impl Drop for DeviceCache {
    fn drop(&mut self) {
        self.ledger
            .live_cache_bytes
            .fetch_sub(self.accounted, Ordering::AcqRel);
        if self.cursor > 0 {
            self.ledger.live_cursors.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

struct Geom {
    d: u32,
    kv: u32,
    mlp: u32,
    vocab: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    group: u32,
    scale: f32,
}

struct Gather {
    lane0: u32,
    pos: u32,
    batch: u32,
    dst_row: u32,
}

struct StepIn<'a> {
    lane0: u32,
    init_lane: u32,
    pos: u32,
    token: u32,
    batch: u32,
    sample: u32,
    host_prev: Option<&'a [f32]>,
    gather: Option<Gather>,
    prompt_role: bool,
}

impl RecurloopCuda {
    /// Pack `reference` and upload it, refusing `max_vram_bytes` before any device allocation.
    ///
    /// The byte budget covers the packed projections, the retained `f32` tensors,
    /// and the activation workspace. It does not cover a later [`DeviceCache`].
    ///
    /// # Errors
    ///
    /// Returns [`RecurloopError::Vram`] when the fixed set does not fit,
    /// [`RecurloopError::InvalidParam`] when `Q8_0` columns are not a multiple of 32,
    /// and [`RecurloopError::Device`] when the driver refuses the module or a copy.
    #[must_use = "the engine owns the device weights"]
    pub fn open(
        ctx: &Context,
        reference: &RecurloopReference,
        precision: WeightPrecision,
        max_vram_bytes: u64,
    ) -> Result<Self, RecurloopError> {
        let cfg = reference.config().clone();
        cfg.validate()?;
        let fixed = packing::fixed_bytes(&cfg, precision)?;
        if fixed > max_vram_bytes {
            return Err(RecurloopError::Vram {
                needs: fixed,
                budget: max_vram_bytes,
            });
        }
        let host = PackedWeights::pack(reference, precision)?;
        let map = packing::scratch_map(&cfg)?;
        let grid = grid_limits(ctx)?;
        let fns = bind(ctx)?;
        let packed = DeviceSlice::upload(ctx, &host.packed).map_err(device_err)?;
        let retained = DeviceSlice::upload(ctx, &host.retained).map_err(device_err)?;
        let act = DeviceSlice::<f32>::scratch(ctx, map.len as usize).map_err(device_err)?;
        let stream = ctx.stream().map_err(device_err)?;
        let fingerprint = RecurloopReference::bank_fingerprint(reference.initial_state());
        Ok(Self {
            ctx: ctx.clone(),
            cfg,
            precision,
            budget: max_vram_bytes,
            fixed,
            stream,
            fns,
            host,
            map,
            packed,
            retained,
            act,
            fingerprint,
            ledger: Arc::new(EngineLedger {
                live_cache_bytes: AtomicU64::new(0),
                live_cursors: AtomicUsize::new(0),
            }),
            grid,
        })
    }

    /// The shape this engine was packed from.
    #[must_use]
    pub fn config(&self) -> &RecurloopConfig {
        &self.cfg
    }

    /// Dense-projection storage.
    #[must_use]
    pub fn precision(&self) -> WeightPrecision {
        self.precision
    }

    /// Caller byte budget passed to [`Self::open`].
    #[must_use]
    pub fn budget(&self) -> u64 {
        self.budget
    }

    /// Checkpoint, schedule, capacity, and precision for a cache of this engine.
    #[must_use]
    pub fn cache_key(&self, policy: CachePolicy, capacity: usize) -> CacheKey {
        self.host.cache_key(policy, capacity)
    }

    /// Allocate a zeroed cache when `policy` and `capacity` fit the remaining budget.
    ///
    /// # Errors
    ///
    /// Returns [`RecurloopError::Capacity`] when `capacity` is outside
    /// `1..=max_position_embeddings`, [`RecurloopError::Vram`] when the fixed
    /// set plus every resident cache plus this cache exceeds the budget,
    /// [`RecurloopError::Overflow`] when the KV index, a `u32` launch count
    /// (lanes, slots per lane, capacity, KV width, hidden width), the hidden
    /// gather span, or a launch grid for this many lanes does not fit (the
    /// lane count rides in grid y, at most 65,535 blocks on current devices),
    /// and [`RecurloopError::Device`] when the driver refuses the buffers. A
    /// refusal allocates nothing.
    pub fn try_cache(
        &self,
        policy: CachePolicy,
        capacity: usize,
    ) -> Result<DeviceCache, RecurloopError> {
        let bytes = packing::cache_bytes(&self.cfg, policy, u64_len(capacity)?)?;
        let lanes = self.cfg.kv_lanes(policy);
        let slots = self.cfg.slots_per_lane()?;
        let kv = mul_usize("kv width", self.cfg.num_kv_heads, self.cfg.head_dim)?;
        let _ = geom_of(&self.cfg)?;
        let _ = as_u32(self.cfg.max_position_embeddings)?;
        let lens = admit_layout(
            u64_len(lanes)?,
            u64_len(slots)?,
            u64_len(capacity)?,
            u64_len(kv)?,
            u64_len(self.cfg.hidden_size)?,
        )?;
        let extent = launch_extent(&self.cfg, u64_len(lanes)?, lens.bank())?;
        admit_grid(extent, self.grid)?;
        let reservation = self.reserve_cache(bytes)?;
        let k = DeviceSlice::zeroed(&self.ctx, lens.kv).map_err(device_err)?;
        let v = DeviceSlice::zeroed(&self.ctx, lens.kv).map_err(device_err)?;
        let hiddens = DeviceSlice::zeroed(&self.ctx, lens.hidden).map_err(device_err)?;
        Ok(self.finish_cache(
            policy,
            capacity,
            lanes,
            slots,
            0,
            None,
            Vec::new(),
            k,
            v,
            hiddens,
            reservation,
        ))
    }

    /// Consume a prompt.
    ///
    /// Cached mode requires a cursor of zero and runs every pass on one KV lane.
    /// Full-prefix mode appends one token at a time across every lane.
    ///
    /// # Errors
    ///
    /// Returns [`RecurloopError`] when the cache, cursor, capacity, or a token is wrong.
    pub fn prefill(
        &self,
        cache: &mut DeviceCache,
        tokens: &[u32],
    ) -> Result<Vec<StepResult>, RecurloopError> {
        self.prepare(tokens)?;
        self.ensure(cache)?;
        room(cache, tokens.len())?;
        match cache.policy {
            DecodeMode::Cached => {
                if cache.cursor != 0 {
                    return Err(shape(
                        "cached prompt prefill runs once; reset the cache first",
                    ));
                }
                if tokens.is_empty() {
                    return Ok(Vec::new());
                }
                self.admit(cache)?;
                self.run_cached_prompt(cache, tokens)
            }
            DecodeMode::FullPrefixParallelKv => {
                if tokens.is_empty() {
                    return Ok(Vec::new());
                }
                self.admit(cache)?;
                let prompt_split = self.cfg.prompt_split_active();
                if prompt_split {
                    cache.tainted = true;
                }
                let mut steps = Vec::with_capacity(tokens.len());
                for &token in tokens {
                    steps.push(self.step_full(cache, token, &mut None, true)?);
                }
                if prompt_split && cache.cursor > 0 {
                    self.copy_prompt_core_slots(cache, 0, cache.lanes, 0, cache.cursor)?;
                }
                if prompt_split {
                    cache.tainted = false;
                }
                Ok(steps)
            }
        }
    }

    /// Append one token and return the sampled lane.
    ///
    /// # Errors
    ///
    /// Returns [`RecurloopError`] when the cache is full, the layout disagrees,
    /// or the token is outside the vocabulary.
    pub fn decode_one(
        &self,
        cache: &mut DeviceCache,
        token: u32,
    ) -> Result<StepResult, RecurloopError> {
        self.decode_one_with(cache, token, &mut None)
    }

    /// Append one token and return the sampled lane's intermediate tensors.
    ///
    /// The probe is the first attention hyper-connection, that attention's
    /// rotated query and key, both core drives, the streams after the first
    /// and last core iteration, the coda streams, and the sampled hidden and
    /// logits. Full-prefix mode records the last lane.
    ///
    /// # Errors
    ///
    /// As [`Self::decode_one`].
    pub fn decode_one_probed(
        &self,
        cache: &mut DeviceCache,
        token: u32,
    ) -> Result<(StepResult, StageProbe), RecurloopError> {
        let mut probe = Some(StageProbe::default());
        let step = self.decode_one_with(cache, token, &mut probe)?;
        Ok((step, probe.unwrap_or_default()))
    }

    /// Independent copy of the cursor, tokens, KV, hiddens, key, and initial-state binding.
    ///
    /// The copy is admitted against the same byte budget as [`Self::try_cache`]
    /// before any device buffer is allocated.
    ///
    /// # Errors
    ///
    /// Returns [`RecurloopError::Lane`] when `cache` does not belong to this
    /// engine, [`RecurloopError::Vram`] when the copy does not fit, and
    /// [`RecurloopError::Device`] when a copy fails. A refusal allocates nothing.
    pub fn fork(&self, cache: &DeviceCache) -> Result<DeviceCache, RecurloopError> {
        self.require_key(cache)?;
        whole(cache)?;
        let reservation = self.reserve_cache(cache.accounted)?;
        let k = self.clone_slice(&cache.k)?;
        let v = self.clone_slice(&cache.v)?;
        let hiddens = self.clone_slice(&cache.hiddens)?;
        Ok(self.finish_cache(
            cache.policy,
            cache.capacity,
            cache.lanes,
            cache.slots,
            cache.cursor,
            cache.fingerprint,
            cache.tokens.clone(),
            k,
            v,
            hiddens,
            reservation,
        ))
    }

    /// Copy `cache` into a host [`CacheSnapshot`] bound to that cache's key.
    ///
    /// # Errors
    ///
    /// Returns [`RecurloopError::Lane`] when `cache` does not belong to this
    /// engine, and [`RecurloopError::Device`] when a read fails.
    pub fn capture(&self, cache: &DeviceCache) -> Result<CacheSnapshot, RecurloopError> {
        self.require_key(cache)?;
        whole(cache)?;
        Ok(CacheSnapshot {
            key: cache.key,
            policy: cache.policy,
            capacity: cache.capacity,
            lanes: cache.lanes,
            slots: cache.slots,
            kv_heads: cache.kv_heads,
            head_dim: cache.head_dim,
            hidden: cache.hidden,
            stage_depth: cache.stage_depth,
            core_iterations: cache.core_iterations,
            passes: cache.passes,
            cursor: cache.cursor,
            fingerprint: cache.fingerprint,
            tokens: cache.tokens.clone(),
            k: self.read_all(&cache.k)?,
            v: self.read_all(&cache.v)?,
            hiddens: self.read_all(&cache.hiddens)?,
        })
    }

    /// Replace `cache` with `snapshot` when the layout and cache key match.
    ///
    /// Both device caches must belong to this engine; move a prefix between
    /// engines with [`Self::capture`] and [`Self::restore_snapshot`]. The
    /// ownership and key checks run before any device read or write. A refusal
    /// leaves `cache`'s cursor and device memory unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`RecurloopError::Lane`] when either cache belongs to another
    /// engine, or the layout or the cache key differs.
    /// [`RecurloopError::Device`] when a copy fails.
    pub fn restore(
        &self,
        cache: &mut DeviceCache,
        snapshot: &DeviceCache,
    ) -> Result<(), RecurloopError> {
        self.require_owned(snapshot)?;
        whole(snapshot)?;
        self.refuse_foreign_restore(cache, snapshot.key, snapshot.fingerprint)?;
        if !cache.same_identity(snapshot) {
            return Err(lane(
                "refusing to restore a snapshot onto a different layout",
            ));
        }
        cache.tainted = true;
        let k = self.read_all(&snapshot.k)?;
        let v = self.read_all(&snapshot.v)?;
        let hiddens = self.read_all(&snapshot.hiddens)?;
        self.write_elems(&cache.k, 0, &k)?;
        self.write_elems(&cache.v, 0, &v)?;
        self.write_elems(&cache.hiddens, 0, &hiddens)?;
        cache.note_cursor(snapshot.cursor);
        cache.tokens.clone_from(&snapshot.tokens);
        cache.fingerprint = snapshot.fingerprint;
        cache.tainted = false;
        Ok(())
    }

    /// Replace `cache` with a host snapshot when the layout and cache key match.
    ///
    /// The snapshot may come from any engine with the same key; `cache` must
    /// belong to this one. The checks run before any device write. A refusal
    /// leaves `cache`'s cursor and device memory unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`RecurloopError::Lane`] when `cache` belongs to another engine,
    /// or the layout or the cache key differs.
    /// [`RecurloopError::Device`] when a copy fails.
    pub fn restore_snapshot(
        &self,
        cache: &mut DeviceCache,
        snapshot: &CacheSnapshot,
    ) -> Result<(), RecurloopError> {
        self.refuse_foreign_restore(cache, snapshot.key, snapshot.fingerprint)?;
        if !snapshot.same_layout(cache) {
            return Err(lane(
                "refusing to restore a snapshot onto a different layout",
            ));
        }
        cache.tainted = true;
        self.write_elems(&cache.k, 0, &snapshot.k)?;
        self.write_elems(&cache.v, 0, &snapshot.v)?;
        self.write_elems(&cache.hiddens, 0, &snapshot.hiddens)?;
        cache.note_cursor(snapshot.cursor);
        cache.tokens.clone_from(&snapshot.tokens);
        cache.fingerprint = snapshot.fingerprint;
        cache.tainted = false;
        Ok(())
    }

    /// Drop committed tokens and zero every bank. The initial-state binding stays.
    ///
    /// # Errors
    ///
    /// Returns [`RecurloopError::Lane`] when `cache` belongs to another engine,
    /// and [`RecurloopError::Device`] when a fill fails.
    pub fn reset(&self, cache: &mut DeviceCache) -> Result<(), RecurloopError> {
        self.require_owned(cache)?;
        cache.tainted = true;
        cache.note_cursor(0);
        cache.tokens.clear();
        self.fill_buf(&cache.k, 0.0)?;
        self.fill_buf(&cache.v, 0.0)?;
        self.fill_buf(&cache.hiddens, 0.0)?;
        self.stream.synchronize().map_err(device_err)?;
        cache.tainted = false;
        Ok(())
    }

    /// Install a core initial state while every cache cursor on this engine is zero.
    ///
    /// A live cursor on any cache refuses the bank and changes neither the engine
    /// nor the cache. A legal replacement republishes [`Self::cache_key`] so it
    /// matches an engine opened on the replacement bank, and rebinds `cache`.
    ///
    /// # Errors
    ///
    /// Returns [`RecurloopError::Shape`] when the length is wrong, a value is
    /// non-finite, or any cursor is past zero. [`RecurloopError::Lane`] when
    /// `cache` does not belong to this engine.
    pub fn set_initial_state(
        &mut self,
        cache: &mut DeviceCache,
        bank: &[f32],
    ) -> Result<(), RecurloopError> {
        self.ensure(cache)?;
        let expected = self.host.init.len as usize;
        if bank.len() != expected {
            return Err(shape(format!(
                "initial state has {} values, expected {expected}",
                bank.len()
            )));
        }
        if bank.iter().any(|value| !value.is_finite()) {
            return Err(shape("initial state values must be finite"));
        }
        if cache.cursor > 0 || self.ledger.live_cursors.load(Ordering::Acquire) > 0 {
            return Err(shape(
                "initial state cannot be replaced while a cache cursor is past zero; reset the cache first",
            ));
        }
        self.write_elems(&self.retained, u64::from(self.host.init.off), bank)?;
        let start = self.host.init.off as usize;
        let end = start + bank.len();
        self.host.retained[start..end].copy_from_slice(bank);
        self.host.refresh_digest(&self.cfg);
        self.fingerprint = RecurloopReference::bank_fingerprint(bank);
        cache.fingerprint = Some(self.fingerprint);
        cache.key = self.cache_key(cache.policy, cache.capacity);
        Ok(())
    }

    /// Key row at `(lane, slot, pos)`.
    ///
    /// # Errors
    ///
    /// Returns [`RecurloopError::OutOfRange`] when the index is outside the cache.
    /// [`RecurloopError::Lane`] when `cache` belongs to another engine.
    pub fn read_k(
        &self,
        cache: &DeviceCache,
        lane: usize,
        slot: usize,
        pos: usize,
    ) -> Result<Vec<f32>, RecurloopError> {
        self.require_owned(cache)?;
        whole(cache)?;
        let index = kv_index(cache, lane, slot, pos)?;
        self.read_elems(&cache.k, index, u64_len(cache.kv_width()?)?)
    }

    /// Overwrite one key row.
    ///
    /// # Errors
    ///
    /// Returns [`RecurloopError`] when the index or the length is wrong.
    /// [`RecurloopError::Lane`] when `cache` belongs to another engine.
    pub fn write_k(
        &self,
        cache: &mut DeviceCache,
        lane: usize,
        slot: usize,
        pos: usize,
        values: &[f32],
    ) -> Result<(), RecurloopError> {
        let width = cache.kv_width()?;
        if values.len() != width {
            return Err(shape(format!(
                "kv row {} does not equal {width}",
                values.len()
            )));
        }
        self.require_owned(cache)?;
        whole(cache)?;
        let index = kv_index(cache, lane, slot, pos)?;
        cache.tainted = true;
        self.write_elems(&cache.k, index, values)?;
        cache.tainted = false;
        Ok(())
    }

    /// Multiply one key row by `factor`.
    ///
    /// # Errors
    ///
    /// Returns [`RecurloopError::OutOfRange`] when the index is outside the cache.
    /// [`RecurloopError::Lane`] when `cache` belongs to another engine.
    pub fn scale_k(
        &self,
        cache: &mut DeviceCache,
        lane: usize,
        slot: usize,
        pos: usize,
        factor: f32,
    ) -> Result<(), RecurloopError> {
        self.require_owned(cache)?;
        whole(cache)?;
        let _ = kv_index(cache, lane, slot, pos)?;
        let func = self.func(SCALE_SPAN)?;
        let dims = cover(as_u32(cache.kv_width()?)?, 1);
        admit_grid(dims.grid.map(u64::from), self.grid)?;
        cache.tainted = true;
        self.dispatch(
            func,
            dims,
            &[
                cache.k.arg(),
                Arg::U32(as_u32(lane)?),
                Arg::U32(as_u32(slot)?),
                Arg::U32(as_u32(pos)?),
                Arg::U32(as_u32(cache.capacity)?),
                Arg::U32(as_u32(cache.slots)?),
                Arg::U32(as_u32(cache.kv_width()?)?),
                Arg::F32(factor),
            ],
        )?;
        self.stream.synchronize().map_err(device_err)?;
        cache.tainted = false;
        Ok(())
    }

    /// Final hidden committed for `lane` at `pos`.
    ///
    /// # Errors
    ///
    /// Returns [`RecurloopError::OutOfRange`] when the lane or position is not committed.
    /// [`RecurloopError::Lane`] when `cache` belongs to another engine.
    pub fn read_hidden(
        &self,
        cache: &DeviceCache,
        lane: usize,
        pos: usize,
    ) -> Result<Vec<f32>, RecurloopError> {
        self.require_owned(cache)?;
        whole(cache)?;
        let index = hidden_index(cache, lane, pos, true)?;
        self.read_elems(&cache.hiddens, u64_len(index)?, u64_len(cache.hidden)?)
    }

    /// Overwrite a committed hidden.
    ///
    /// # Errors
    ///
    /// Returns [`RecurloopError`] when the lane, position, or length is wrong.
    /// [`RecurloopError::Lane`] when `cache` belongs to another engine.
    pub fn write_hidden(
        &self,
        cache: &mut DeviceCache,
        lane: usize,
        pos: usize,
        values: &[f32],
    ) -> Result<(), RecurloopError> {
        if values.len() != cache.hidden {
            return Err(shape(format!(
                "hidden length {} does not equal {}",
                values.len(),
                cache.hidden
            )));
        }
        self.require_owned(cache)?;
        whole(cache)?;
        let index = hidden_index(cache, lane, pos, true)?;
        cache.tainted = true;
        self.write_elems(&cache.hiddens, u64_len(index)?, values)?;
        cache.tainted = false;
        Ok(())
    }

    fn decode_one_with(
        &self,
        cache: &mut DeviceCache,
        token: u32,
        probe: &mut Option<StageProbe>,
    ) -> Result<StepResult, RecurloopError> {
        self.prepare(&[token])?;
        self.ensure(cache)?;
        self.admit(cache)?;
        room(cache, 1)?;
        let step = match cache.policy {
            DecodeMode::FullPrefixParallelKv => self.step_full(cache, token, probe, false)?,
            DecodeMode::Cached => self.step_cached(cache, token, probe)?,
        };
        Ok(step)
    }

    fn step_cached(
        &self,
        cache: &mut DeviceCache,
        token: u32,
        probe: &mut Option<StageProbe>,
    ) -> Result<StepResult, RecurloopError> {
        let pos = as_u32(cache.cursor)?;
        let prev_token = cache.tokens.last().copied();
        let gather = self.feedback_gather(0, 0, 1, pos, prev_token, true);
        let step = self.forward(
            cache,
            &StepIn {
                lane0: 0,
                init_lane: as_u32(self.cfg.passes - 1)?,
                pos,
                token,
                batch: 1,
                sample: 0,
                host_prev: None,
                gather,
                prompt_role: false,
            },
            probe,
        )?;
        self.commit(cache, &step)?;
        Ok(step)
    }

    fn step_full(
        &self,
        cache: &mut DeviceCache,
        token: u32,
        probe: &mut Option<StageProbe>,
        prompt_role: bool,
    ) -> Result<StepResult, RecurloopError> {
        let pos = as_u32(cache.cursor)?;
        let prev_token = cache.tokens.last().copied();
        let passes = as_u32(self.cfg.passes)?;
        let gather = if self.cfg.passes > 1 {
            self.feedback_gather(0, 1, passes - 1, pos, prev_token, true)
        } else {
            None
        };
        let step = self.forward(
            cache,
            &StepIn {
                lane0: 0,
                init_lane: 0,
                pos,
                token,
                batch: passes,
                sample: passes - 1,
                host_prev: None,
                gather,
                prompt_role,
            },
            probe,
        )?;
        self.commit(cache, &step)?;
        Ok(step)
    }

    fn run_cached_prompt(
        &self,
        cache: &mut DeviceCache,
        tokens: &[u32],
    ) -> Result<Vec<StepResult>, RecurloopError> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let prompt_split = self.cfg.prompt_split_active();
        if prompt_split {
            cache.tainted = true;
        }
        let mut previous: Vec<Vec<f32>> = Vec::new();
        let mut last = Vec::new();
        for pass in 0..self.cfg.passes {
            let mut current = Vec::with_capacity(tokens.len());
            let mut steps = Vec::with_capacity(tokens.len());
            for (t, &token) in tokens.iter().enumerate() {
                let prev_token = if t == 0 { None } else { Some(tokens[t - 1]) };
                let use_host = pass > 0 && t > 0 && prev_token != Some(self.cfg.eos_token_id);
                let host = if use_host {
                    Some(previous[t - 1].as_slice())
                } else {
                    None
                };
                let step = self.forward(
                    cache,
                    &StepIn {
                        lane0: 0,
                        init_lane: as_u32(pass)?,
                        pos: as_u32(t)?,
                        token,
                        batch: 1,
                        sample: 0,
                        host_prev: host,
                        gather: None,
                        prompt_role: true,
                    },
                    &mut None,
                )?;
                current.push(step.hidden.clone());
                steps.push(step);
            }
            previous = current;
            last = steps;
        }
        if prompt_split {
            self.copy_prompt_core_slots(cache, 0, 1, 0, tokens.len())?;
        }
        for (t, hidden) in previous.iter().enumerate() {
            self.store_hidden(cache, 0, t, hidden)?;
        }
        for &token in tokens {
            push_token(cache, token)?;
        }
        if prompt_split {
            cache.tainted = false;
        }
        Ok(last)
    }

    fn copy_prompt_core_slots(
        &self,
        cache: &DeviceCache,
        lane0: usize,
        lanes: usize,
        row0: usize,
        rows: usize,
    ) -> Result<(), RecurloopError> {
        if rows == 0 || lanes == 0 {
            return Ok(());
        }
        let lane0_u = as_u32(lane0)?;
        let batch_u = as_u32(lanes)?;
        let row0_u = as_u32(row0)?;
        let rows_u = as_u32(rows)?;
        let cap_u = as_u32(cache.capacity)?;
        let slots_u = as_u32(cache.slots)?;
        let width_u = as_u32(cache.kv_width()?)?;
        for iter in 1..self.cfg.core_iterations {
            for block in 0..self.cfg.stage_depth {
                let src = self.slot_of(KvSection::Core(0), block)?;
                let dst = self.slot_of(KvSection::Core(iter), block)?;
                self.kv_copy_slot(
                    &cache.k, lane0_u, dst, src, row0_u, rows_u, cap_u, slots_u, width_u, batch_u,
                )?;
                self.kv_copy_slot(
                    &cache.v, lane0_u, dst, src, row0_u, rows_u, cap_u, slots_u, width_u, batch_u,
                )?;
            }
        }
        self.stream.synchronize().map_err(device_err)
    }

    fn feedback_gather(
        &self,
        lane0: u32,
        dst_row: u32,
        gather_batch: u32,
        pos: u32,
        prev_token: Option<u32>,
        enabled: bool,
    ) -> Option<Gather> {
        if !enabled || pos == 0 || prev_token == Some(self.cfg.eos_token_id) || gather_batch == 0 {
            return None;
        }
        Some(Gather {
            lane0,
            pos: pos - 1,
            batch: gather_batch,
            dst_row,
        })
    }

    fn commit(&self, cache: &mut DeviceCache, step: &StepResult) -> Result<(), RecurloopError> {
        let lane0 = 0;
        for (offset, hidden) in step.lane_hiddens.iter().enumerate() {
            self.store_hidden(cache, lane0 + offset, step.position, hidden)?;
        }
        push_token(cache, step.token)
    }

    fn forward(
        &self,
        cache: &DeviceCache,
        step: &StepIn<'_>,
        probe: &mut Option<StageProbe>,
    ) -> Result<StepResult, RecurloopError> {
        if step.pos as usize >= self.cfg.max_position_embeddings {
            return Err(out_of_range(
                "position",
                step.pos as usize,
                self.cfg.max_position_embeddings,
            ));
        }
        if step.token as usize >= self.cfg.vocab_size {
            return Err(shape(format!(
                "token {} is outside the vocabulary",
                step.token
            )));
        }
        let geom = geom_of(&self.cfg)?;
        let cap = as_u32(cache.capacity)?;
        let slots = as_u32(cache.slots)?;
        let max_pos = as_u32(self.cfg.max_position_embeddings)?;
        self.embed(step.token, geom.d, step.batch, self.map.s0)?;
        if let Some(prev) = step.host_prev {
            if prev.len() != self.cfg.hidden_size {
                return Err(shape("feedback hidden has the wrong width"));
            }
            self.write_elems(&self.act, u64::from(self.map.prev), prev)?;
        } else {
            self.fill_span(self.map.prev, step.batch * geom.d, 0.0)?;
            if let Some(gather) = &step.gather {
                self.gather_hidden(cache, gather, geom.d, cap)?;
            }
        }
        self.fuse(step.batch, &geom)?;
        for (block_i, block) in self.host.prelude.iter().enumerate() {
            let slot = self.slot_of(KvSection::Prelude, block_i)?;
            let record = block_i == 0 && probe.is_some();
            self.hyper(
                cache, block, true, slot, step, &geom, cap, slots, record, probe,
            )?;
            self.hyper(
                cache, block, false, slot, step, &geom, cap, slots, false, probe,
            )?;
        }
        self.rmsnorm(
            self.map.s0,
            self.host.ln_prelude.off,
            self.map.p0,
            geom.d,
            step.batch,
            true,
        )?;
        self.rmsnorm(
            self.map.s1,
            self.host.ln_prelude.off,
            self.map.p1,
            geom.d,
            step.batch,
            true,
        )?;
        self.load_init(step, max_pos, geom.d)?;
        self.copy_span(
            &self.act,
            &self.act,
            self.map.s0,
            self.map.s1,
            step.batch * geom.d,
        )?;
        self.project_drive(&self.host.b, self.map.p0, self.map.j0, &geom, step.batch)?;
        self.project_drive(&self.host.b, self.map.p1, self.map.j1, &geom, step.batch)?;
        if probe.is_some() {
            self.note_row(
                probe,
                ProbeSlot::J0,
                self.map.j0,
                step.sample,
                geom.d,
                geom.d,
            )?;
            self.note_row(
                probe,
                ProbeSlot::J1,
                self.map.j1,
                step.sample,
                geom.d,
                geom.d,
            )?;
        }
        let core_iters = if step.prompt_role && self.cfg.prompt_split_active() {
            1
        } else {
            self.cfg.core_iterations
        };
        let run_loopcd = core_iters >= 2 && self.cfg.loopcd_active();
        for iter in 0..core_iters {
            self.decay(self.map.s0, self.map.j0, geom.d, step.batch)?;
            self.decay(self.map.s1, self.map.j1, geom.d, step.batch)?;
            for (block_i, block) in self.host.core.iter().enumerate() {
                let slot = self.slot_of(KvSection::Core(iter), block_i)?;
                self.hyper(
                    cache, block, true, slot, step, &geom, cap, slots, false, probe,
                )?;
                self.hyper(
                    cache, block, false, slot, step, &geom, cap, slots, false, probe,
                )?;
            }
            let first = iter == 0;
            if first && run_loopcd {
                self.copy_in_act(self.map.s0, self.map.s0_ref, step.batch * geom.d)?;
                self.copy_in_act(self.map.s1, self.map.s1_ref, step.batch * geom.d)?;
            }
            if probe.is_some() {
                let slot0 = if first {
                    ProbeSlot::CoreFirst0
                } else {
                    ProbeSlot::CoreLast0
                };
                let slot1 = if first {
                    ProbeSlot::CoreFirst1
                } else {
                    ProbeSlot::CoreLast1
                };
                self.note_row(probe, slot0, self.map.s0, step.sample, geom.d, geom.d)?;
                self.note_row(probe, slot1, self.map.s1, step.sample, geom.d, geom.d)?;
                if !first || core_iters == 1 {
                    self.note_row(
                        probe,
                        ProbeSlot::CoreLast0,
                        self.map.s0,
                        step.sample,
                        geom.d,
                        geom.d,
                    )?;
                    self.note_row(
                        probe,
                        ProbeSlot::CoreLast1,
                        self.map.s1,
                        step.sample,
                        geom.d,
                        geom.d,
                    )?;
                }
            }
        }
        if run_loopcd {
            self.loopcd(
                self.map.s0,
                self.map.s0_ref,
                self.map.z0,
                self.map.s0,
                geom.d,
                step.batch,
            )?;
            self.loopcd(
                self.map.s1,
                self.map.s1_ref,
                self.map.z1,
                self.map.s1,
                geom.d,
                step.batch,
            )?;
            if probe.is_some() {
                self.note_loopcd(probe, step.sample, geom.d)?;
            }
        }
        self.gemv(
            self.host.c,
            self.map.s0,
            self.map.sum,
            geom.d,
            geom.d,
            step.batch,
        )?;
        self.copy_span(
            &self.act,
            &self.act,
            self.map.sum,
            self.map.s0,
            step.batch * geom.d,
        )?;
        self.gemv(
            self.host.c,
            self.map.s1,
            self.map.sum,
            geom.d,
            geom.d,
            step.batch,
        )?;
        self.copy_span(
            &self.act,
            &self.act,
            self.map.sum,
            self.map.s1,
            step.batch * geom.d,
        )?;
        for (block_i, block) in self.host.coda.iter().enumerate() {
            let slot = self.slot_of(KvSection::Coda, block_i)?;
            self.hyper(
                cache, block, true, slot, step, &geom, cap, slots, false, probe,
            )?;
            self.hyper(
                cache, block, false, slot, step, &geom, cap, slots, false, probe,
            )?;
        }
        if probe.is_some() {
            self.note_row(
                probe,
                ProbeSlot::Coda0,
                self.map.s0,
                step.sample,
                geom.d,
                geom.d,
            )?;
            self.note_row(
                probe,
                ProbeSlot::Coda1,
                self.map.s1,
                step.sample,
                geom.d,
                geom.d,
            )?;
        }
        self.add_span(self.map.s0, self.map.s1, self.map.sum, step.batch * geom.d)?;
        self.rmsnorm(
            self.map.sum,
            self.host.ln_f.off,
            self.map.hidden,
            geom.d,
            step.batch,
            true,
        )?;
        let head = self.host.lm_head.unwrap_or(self.host.embed);
        self.gemv(
            head,
            self.map.hidden,
            self.map.logits,
            geom.d,
            geom.vocab,
            step.batch,
        )?;
        self.kv_write(
            &cache.hiddens,
            self.map.hidden,
            step.lane0,
            0,
            step.pos,
            cap,
            1,
            geom.d,
            geom.d,
            step.batch,
        )?;
        self.stream.synchronize().map_err(device_err)?;
        let mut lane_hiddens = Vec::with_capacity(step.batch as usize);
        let mut lane_logits = Vec::with_capacity(step.batch as usize);
        for lane in 0..step.batch {
            lane_hiddens.push(Self::read_elems_ready(
                &self.act,
                u64::from(self.map.hidden + lane * geom.d),
                u64::from(geom.d),
            )?);
            lane_logits.push(Self::read_elems_ready(
                &self.act,
                u64::from(self.map.logits + lane * geom.vocab),
                u64::from(geom.vocab),
            )?);
        }
        if let Some(slot) = probe.as_mut() {
            let sample = step.sample as usize;
            slot.hidden.clone_from(&lane_hiddens[sample]);
            slot.logits.clone_from(&lane_logits[sample]);
        }
        let hidden = lane_hiddens
            .last()
            .cloned()
            .ok_or_else(|| shape("a step produced no lanes"))?;
        let logits = lane_logits
            .last()
            .cloned()
            .ok_or_else(|| shape("a step produced no lanes"))?;
        Ok(StepResult {
            position: step.pos as usize,
            token: step.token,
            logits,
            hidden,
            lane_hiddens,
            lane_logits,
        })
    }

    fn fuse(&self, batch: u32, geom: &Geom) -> Result<(), RecurloopError> {
        let map = self.map;
        self.rms_scalar(map.s0, map.rms, geom.d, batch)?;
        self.rmsnorm(map.s0, 0, map.normed, geom.d, batch, false)?;
        self.gemv(self.host.g, map.normed, map.gate, geom.d, geom.d, batch)?;
        self.gemv(self.host.u, map.prev, map.carried, geom.d, geom.d, batch)?;
        self.sigmoid_mul(map.carried, map.gate, map.product, batch * geom.d)?;
        self.rmsnorm(map.product, 0, map.direction, geom.d, batch, false)?;
        self.axpy(
            map.s0,
            map.direction,
            map.rms,
            map.s1,
            geom.d,
            batch,
            self.cfg.feedback_alpha,
        )
    }

    fn hyper(
        &self,
        cache: &DeviceCache,
        block: &BlockPack,
        attn: bool,
        slot: u32,
        step: &StepIn<'_>,
        geom: &Geom,
        cap: u32,
        slots: u32,
        record: bool,
        probe: &mut Option<StageProbe>,
    ) -> Result<(), RecurloopError> {
        let (hc, norm) = if attn {
            (&block.attn, block.norm1)
        } else {
            (&block.mlp, block.norm2)
        };
        let map = self.map;
        self.layernorm(map.s0, hc.ln_w.off, hc.ln_b.off, map.z0, geom.d, step.batch)?;
        self.layernorm(map.s1, hc.ln_w.off, hc.ln_b.off, map.z1, geom.d, step.batch)?;
        self.router_stream(
            hc,
            map.z0,
            map.a0,
            map.b0,
            hc.static_alpha.off,
            hc.static_beta.off,
            geom.d,
            step.batch,
        )?;
        self.router_stream(
            hc,
            map.z1,
            map.a1,
            map.b1,
            hc.static_alpha.off + 3,
            hc.static_beta.off + 1,
            geom.d,
            step.batch,
        )?;
        self.hc_mix(0, map.y0, geom.d, step.batch)?;
        self.hc_mix(1, map.y1, geom.d, step.batch)?;
        self.hc_mix(2, map.y2, geom.d, step.batch)?;
        if record {
            self.note_router(probe, step.sample, geom.d)?;
        }
        self.rmsnorm(map.y0, norm.off, map.normed, geom.d, step.batch, true)?;
        if attn {
            self.attend(cache, block, slot, step, geom, cap, slots, record, probe)?;
        } else {
            self.mlp(block, geom, step.batch)?;
        }
        self.hc_write(map.y1, map.b0, map.update, map.s0, geom.d, step.batch)?;
        self.hc_write(map.y2, map.b1, map.update, map.s1, geom.d, step.batch)?;
        if record {
            self.note_row(
                probe,
                ProbeSlot::RouterS0,
                map.s0,
                step.sample,
                geom.d,
                geom.d,
            )?;
            self.note_row(
                probe,
                ProbeSlot::RouterS1,
                map.s1,
                step.sample,
                geom.d,
                geom.d,
            )?;
        }
        Ok(())
    }

    fn router_stream(
        &self,
        hc: &HcPack,
        zoff: u32,
        aoff: u32,
        boff: u32,
        alpha_base: u32,
        beta_base: u32,
        d: u32,
        batch: u32,
    ) -> Result<(), RecurloopError> {
        self.gemv_right(hc.dyn_alpha.off, zoff, aoff, d, 3, batch, d)?;
        self.tanh(aoff, alpha_base, aoff, 3, batch, hc.alpha_scale)?;
        self.gemv_right(hc.dyn_beta.off, zoff, boff, d, 1, batch, d)?;
        self.tanh(boff, beta_base, boff, 1, batch, hc.beta_scale)
    }

    fn attend(
        &self,
        cache: &DeviceCache,
        block: &BlockPack,
        slot: u32,
        step: &StepIn<'_>,
        geom: &Geom,
        cap: u32,
        slots: u32,
        record: bool,
        probe: &mut Option<StageProbe>,
    ) -> Result<(), RecurloopError> {
        let map = self.map;
        self.gemv(block.q, map.normed, map.q, geom.d, geom.d, step.batch)?;
        self.gemv(block.k, map.normed, map.k, geom.d, geom.kv, step.batch)?;
        self.gemv(block.v, map.normed, map.v, geom.d, geom.kv, step.batch)?;
        let freq = self.host.freqs.off + step.pos * geom.head_dim;
        self.rope(map.q, geom.heads, geom.head_dim, step.batch, freq)?;
        self.rope(map.k, geom.kv_heads, geom.head_dim, step.batch, freq)?;
        self.head_rms(map.q, geom.heads, geom.head_dim, step.batch)?;
        self.head_rms(map.k, geom.kv_heads, geom.head_dim, step.batch)?;
        if record {
            self.note_row(probe, ProbeSlot::Q, map.q, step.sample, geom.d, geom.d)?;
            self.note_row(probe, ProbeSlot::K, map.k, step.sample, geom.kv, geom.kv)?;
        }
        self.kv_write(
            &cache.k, map.k, step.lane0, slot, step.pos, cap, slots, geom.kv, geom.kv, step.batch,
        )?;
        self.kv_write(
            &cache.v, map.v, step.lane0, slot, step.pos, cap, slots, geom.kv, geom.kv, step.batch,
        )?;
        let func = self.func(GQA)?;
        self.dispatch(
            func,
            one_thread(geom.heads, step.batch),
            &[
                self.act.arg(),
                cache.k.arg(),
                cache.v.arg(),
                self.act.arg(),
                Arg::U32(geom.heads),
                Arg::U32(geom.kv_heads),
                Arg::U32(geom.head_dim),
                Arg::U32(step.pos + 1),
                Arg::U32(cap),
                Arg::U32(slots),
                Arg::U32(slot),
                Arg::U32(step.lane0),
                Arg::U32(geom.group),
                Arg::U32(step.batch),
                Arg::U32(map.q),
                Arg::U32(map.attn),
                Arg::F32(geom.scale),
            ],
        )?;
        self.gemv(block.o, map.attn, map.update, geom.d, geom.d, step.batch)
    }

    fn mlp(&self, block: &BlockPack, geom: &Geom, batch: u32) -> Result<(), RecurloopError> {
        let map = self.map;
        self.gemv(block.fc, map.normed, map.mlp, geom.d, geom.mlp, batch)?;
        self.sqrelu(map.mlp, batch * geom.mlp)?;
        self.gemv(block.proj, map.mlp, map.update, geom.mlp, geom.d, batch)
    }

    fn project_drive(
        &self,
        mat: &MatRef,
        xoff: u32,
        yoff: u32,
        geom: &Geom,
        batch: u32,
    ) -> Result<(), RecurloopError> {
        self.gemv(*mat, xoff, yoff, geom.d, geom.d, batch)?;
        self.mul_vec(yoff, self.host.dt.off, yoff, geom.d, batch)
    }

    fn load_init(&self, step: &StepIn<'_>, max_pos: u32, d: u32) -> Result<(), RecurloopError> {
        for lane in 0..step.batch {
            let src_lane = step.init_lane + lane;
            let src = self.host.init.off + (src_lane * max_pos + step.pos) * d;
            let dst = self.map.s0 + lane * d;
            self.copy_span(&self.retained, &self.act, src, dst, d)?;
        }
        Ok(())
    }

    fn embed(&self, token: u32, d: u32, batch: u32, doff: u32) -> Result<(), RecurloopError> {
        let index = if self.precision == WeightPrecision::Bf16 {
            EMBED_BF16
        } else {
            EMBED_Q8
        };
        let func = self.func(index)?;
        self.dispatch(
            func,
            cover(d, batch),
            &[
                self.packed.arg(),
                self.act.arg(),
                Arg::U32(token),
                Arg::U32(d),
                Arg::U32(batch),
                Arg::U32(self.host.embed.off),
                Arg::U32(doff),
            ],
        )
    }

    fn gemv(
        &self,
        mat: MatRef,
        xoff: u32,
        yoff: u32,
        ldx: u32,
        ldy: u32,
        batch: u32,
    ) -> Result<(), RecurloopError> {
        let index = if self.precision == WeightPrecision::Bf16 {
            BF16_GEMV
        } else {
            Q8_GEMV
        };
        let func = self.func(index)?;
        self.dispatch(
            func,
            gemv_dims(mat.rows, batch),
            &[
                self.packed.arg(),
                self.act.arg(),
                self.act.arg(),
                Arg::U32(mat.rows),
                Arg::U32(mat.cols),
                Arg::U32(batch),
                Arg::U32(ldx),
                Arg::U32(ldy),
                Arg::U32(mat.off),
                Arg::U32(xoff),
                Arg::U32(yoff),
            ],
        )
    }

    fn gemv_right(
        &self,
        woff: u32,
        xoff: u32,
        yoff: u32,
        rows: u32,
        cols: u32,
        batch: u32,
        ldx: u32,
    ) -> Result<(), RecurloopError> {
        let func = self.func(GEMV_RIGHT)?;
        self.dispatch(
            func,
            one_thread(cols, batch),
            &[
                self.retained.arg(),
                self.act.arg(),
                self.act.arg(),
                Arg::U32(rows),
                Arg::U32(cols),
                Arg::U32(batch),
                Arg::U32(ldx),
                Arg::U32(woff),
                Arg::U32(xoff),
                Arg::U32(yoff),
            ],
        )
    }

    fn layernorm(
        &self,
        xoff: u32,
        woff: u32,
        boff: u32,
        yoff: u32,
        n: u32,
        batch: u32,
    ) -> Result<(), RecurloopError> {
        let func = self.func(LAYERNORM)?;
        self.dispatch(
            func,
            one_thread(batch, 1),
            &[
                self.act.arg(),
                self.retained.arg(),
                self.retained.arg(),
                self.act.arg(),
                Arg::U32(n),
                Arg::U32(batch),
                Arg::U32(xoff),
                Arg::U32(woff),
                Arg::U32(boff),
                Arg::U32(yoff),
                Arg::F32(self.cfg.hc_norm_eps),
            ],
        )
    }

    fn rmsnorm(
        &self,
        xoff: u32,
        woff: u32,
        yoff: u32,
        n: u32,
        batch: u32,
        weighted: bool,
    ) -> Result<(), RecurloopError> {
        let func = self.func(RMSNORM)?;
        self.dispatch(
            func,
            one_thread(batch, 1),
            &[
                self.act.arg(),
                self.retained.arg(),
                self.act.arg(),
                Arg::U32(n),
                Arg::U32(batch),
                Arg::U32(u32::from(weighted)),
                Arg::U32(xoff),
                Arg::U32(woff),
                Arg::U32(yoff),
                Arg::F32(1.0 / n as f32),
                Arg::F32(self.cfg.norm_eps),
            ],
        )
    }

    fn rms_scalar(&self, xoff: u32, yoff: u32, n: u32, batch: u32) -> Result<(), RecurloopError> {
        let func = self.func(RMS_SCALAR)?;
        self.dispatch(
            func,
            one_thread(batch, 1),
            &[
                self.act.arg(),
                self.act.arg(),
                Arg::U32(n),
                Arg::U32(batch),
                Arg::U32(xoff),
                Arg::U32(yoff),
                Arg::F32(1.0 / n as f32),
                Arg::F32(self.cfg.norm_eps),
            ],
        )
    }

    fn rope(
        &self,
        xoff: u32,
        heads: u32,
        dim: u32,
        batch: u32,
        foff: u32,
    ) -> Result<(), RecurloopError> {
        let func = self.func(ROPE)?;
        self.dispatch(
            func,
            one_thread(heads, batch),
            &[
                self.act.arg(),
                self.retained.arg(),
                Arg::U32(heads),
                Arg::U32(dim),
                Arg::U32(batch),
                Arg::U32(xoff),
                Arg::U32(foff),
            ],
        )
    }

    fn head_rms(&self, xoff: u32, heads: u32, dim: u32, batch: u32) -> Result<(), RecurloopError> {
        let func = self.func(HEAD_RMS)?;
        self.dispatch(
            func,
            one_thread(heads, batch),
            &[
                self.act.arg(),
                Arg::U32(heads),
                Arg::U32(dim),
                Arg::U32(batch),
                Arg::U32(xoff),
                Arg::F32(f32::EPSILON),
            ],
        )
    }

    fn kv_write(
        &self,
        dst: &DeviceSlice<f32>,
        soff: u32,
        lane0: u32,
        slot: u32,
        pos: u32,
        cap: u32,
        slots: u32,
        width: u32,
        stride: u32,
        batch: u32,
    ) -> Result<(), RecurloopError> {
        let func = self.func(KV_WRITE)?;
        self.dispatch(
            func,
            cover(width, batch),
            &[
                dst.arg(),
                self.act.arg(),
                Arg::U32(lane0),
                Arg::U32(slot),
                Arg::U32(pos),
                Arg::U32(cap),
                Arg::U32(slots),
                Arg::U32(width),
                Arg::U32(stride),
                Arg::U32(batch),
                Arg::U32(soff),
            ],
        )
    }

    fn kv_copy_slot(
        &self,
        kv: &DeviceSlice<f32>,
        lane0: u32,
        dst_slot: u32,
        src_slot: u32,
        row0: u32,
        rows: u32,
        cap: u32,
        slots: u32,
        width: u32,
        batch: u32,
    ) -> Result<(), RecurloopError> {
        let func = self.func(KV_COPY_SLOT)?;
        self.dispatch(
            func,
            cover(width, batch),
            &[
                kv.arg(),
                Arg::U32(lane0),
                Arg::U32(dst_slot),
                Arg::U32(src_slot),
                Arg::U32(row0),
                Arg::U32(rows),
                Arg::U32(cap),
                Arg::U32(slots),
                Arg::U32(width),
                Arg::U32(batch),
            ],
        )
    }

    fn loopcd(
        &self,
        moff: u32,
        roff: u32,
        eoff: u32,
        yoff: u32,
        n: u32,
        batch: u32,
    ) -> Result<(), RecurloopError> {
        let func = self.func(LOOPCD)?;
        self.dispatch(
            func,
            one_thread(batch, 1),
            &[
                self.act.arg(),
                Arg::U32(n),
                Arg::U32(batch),
                Arg::U32(moff),
                Arg::U32(roff),
                Arg::U32(eoff),
                Arg::U32(yoff),
                Arg::F32(self.cfg.loopcd_omega),
                Arg::F32(self.cfg.loopcd_eps),
            ],
        )
    }

    fn decay(&self, xoff: u32, joff: u32, n: u32, batch: u32) -> Result<(), RecurloopError> {
        let func = self.func(DECAY)?;
        self.dispatch(
            func,
            cover(n, batch),
            &[
                self.act.arg(),
                self.retained.arg(),
                self.act.arg(),
                Arg::U32(n),
                Arg::U32(batch),
                Arg::U32(xoff),
                Arg::U32(self.host.decay.off),
                Arg::U32(joff),
            ],
        )
    }

    fn tanh(
        &self,
        raw: u32,
        base: u32,
        out: u32,
        group: u32,
        batch: u32,
        scale: f32,
    ) -> Result<(), RecurloopError> {
        let func = self.func(TANH_AFFINE)?;
        self.dispatch(
            func,
            one_thread(group, batch),
            &[
                self.act.arg(),
                self.retained.arg(),
                self.act.arg(),
                Arg::U32(group),
                Arg::U32(batch),
                Arg::U32(raw),
                Arg::U32(base),
                Arg::U32(out),
                Arg::F32(scale),
            ],
        )
    }

    fn hc_mix(&self, row: u32, yoff: u32, d: u32, batch: u32) -> Result<(), RecurloopError> {
        let map = self.map;
        let func = self.func(HC_MIX)?;
        self.dispatch(
            func,
            cover(d, batch),
            &[
                self.act.arg(),
                self.act.arg(),
                self.act.arg(),
                self.act.arg(),
                self.act.arg(),
                Arg::U32(d),
                Arg::U32(batch),
                Arg::U32(row),
                Arg::U32(map.s0),
                Arg::U32(map.s1),
                Arg::U32(map.a0),
                Arg::U32(map.a1),
                Arg::U32(yoff),
            ],
        )
    }

    fn hc_write(
        &self,
        yoff: u32,
        boff: u32,
        uoff: u32,
        soff: u32,
        d: u32,
        batch: u32,
    ) -> Result<(), RecurloopError> {
        let func = self.func(HC_WRITE)?;
        self.dispatch(
            func,
            cover(d, batch),
            &[
                self.act.arg(),
                self.act.arg(),
                self.act.arg(),
                self.act.arg(),
                Arg::U32(d),
                Arg::U32(batch),
                Arg::U32(yoff),
                Arg::U32(boff),
                Arg::U32(uoff),
                Arg::U32(soff),
            ],
        )
    }

    fn sigmoid_mul(&self, carried: u32, gate: u32, out: u32, n: u32) -> Result<(), RecurloopError> {
        let func = self.func(SIGMOID_MUL)?;
        self.dispatch(
            func,
            cover(n, 1),
            &[
                self.act.arg(),
                self.act.arg(),
                self.act.arg(),
                Arg::U32(n),
                Arg::U32(carried),
                Arg::U32(gate),
                Arg::U32(out),
            ],
        )
    }

    fn axpy(
        &self,
        aoff: u32,
        boff: u32,
        goff: u32,
        ooff: u32,
        n: u32,
        batch: u32,
        alpha: f32,
    ) -> Result<(), RecurloopError> {
        let func = self.func(AXPY_GAIN)?;
        self.dispatch(
            func,
            cover(n, batch),
            &[
                self.act.arg(),
                self.act.arg(),
                self.act.arg(),
                self.act.arg(),
                Arg::U32(n),
                Arg::U32(batch),
                Arg::U32(aoff),
                Arg::U32(boff),
                Arg::U32(goff),
                Arg::U32(ooff),
                Arg::F32(alpha),
            ],
        )
    }

    fn add_span(&self, aoff: u32, boff: u32, ooff: u32, n: u32) -> Result<(), RecurloopError> {
        let func = self.func(ADD)?;
        self.dispatch(
            func,
            cover(n, 1),
            &[
                self.act.arg(),
                self.act.arg(),
                self.act.arg(),
                Arg::U32(n),
                Arg::U32(aoff),
                Arg::U32(boff),
                Arg::U32(ooff),
            ],
        )
    }

    fn mul_vec(
        &self,
        aoff: u32,
        soff: u32,
        ooff: u32,
        n: u32,
        batch: u32,
    ) -> Result<(), RecurloopError> {
        let func = self.func(MUL_VEC)?;
        self.dispatch(
            func,
            cover(n, batch),
            &[
                self.act.arg(),
                self.retained.arg(),
                self.act.arg(),
                Arg::U32(n),
                Arg::U32(batch),
                Arg::U32(aoff),
                Arg::U32(soff),
                Arg::U32(ooff),
            ],
        )
    }

    fn sqrelu(&self, off: u32, n: u32) -> Result<(), RecurloopError> {
        let func = self.func(SQRELU)?;
        self.dispatch(
            func,
            cover(n, 1),
            &[
                self.act.arg(),
                self.act.arg(),
                Arg::U32(n),
                Arg::U32(off),
                Arg::U32(off),
            ],
        )
    }

    fn gather_hidden(
        &self,
        cache: &DeviceCache,
        gather: &Gather,
        width: u32,
        cap: u32,
    ) -> Result<(), RecurloopError> {
        let func = self.func(GATHER)?;
        self.dispatch(
            func,
            cover(width, gather.batch),
            &[
                cache.hiddens.arg(),
                self.act.arg(),
                Arg::U32(gather.lane0),
                Arg::U32(gather.pos),
                Arg::U32(cap),
                Arg::U32(width),
                Arg::U32(gather.batch),
                Arg::U32(gather.dst_row),
                Arg::U32(self.map.prev),
            ],
        )
    }

    fn copy_span(
        &self,
        src: &DeviceSlice<f32>,
        dst: &DeviceSlice<f32>,
        soff: u32,
        doff: u32,
        n: u32,
    ) -> Result<(), RecurloopError> {
        let func = self.func(COPY)?;
        self.dispatch(
            func,
            cover(n, 1),
            &[
                src.arg(),
                dst.arg(),
                Arg::U32(n),
                Arg::U32(soff),
                Arg::U32(doff),
            ],
        )
    }

    fn copy_in_act(&self, soff: u32, doff: u32, n: u32) -> Result<(), RecurloopError> {
        let func = self.func(COPY_SPAN)?;
        self.dispatch(
            func,
            cover(n, 1),
            &[self.act.arg(), Arg::U32(n), Arg::U32(soff), Arg::U32(doff)],
        )
    }

    fn fill_span(&self, off: u32, n: u32, value: f32) -> Result<(), RecurloopError> {
        let func = self.func(FILL)?;
        self.dispatch(
            func,
            cover(n, 1),
            &[
                self.act.arg(),
                Arg::U32(n),
                Arg::U32(off),
                Arg::U32(0),
                Arg::F32(value),
            ],
        )
    }

    /// Fill every element, one launch per [`FILL_CHUNK`] elements at a 64-bit offset.
    fn fill_buf(&self, buf: &DeviceSlice<f32>, value: f32) -> Result<(), RecurloopError> {
        let func = self.func(FILL)?;
        for (off, n) in fill_chunks(u64_len(buf.len())?) {
            let (lo, hi) = split_u64(off);
            self.dispatch(
                func,
                cover(n, 1),
                &[
                    buf.arg(),
                    Arg::U32(n),
                    Arg::U32(lo),
                    Arg::U32(hi),
                    Arg::F32(value),
                ],
            )?;
        }
        Ok(())
    }

    fn note_loopcd(
        &self,
        probe: &mut Option<StageProbe>,
        sample: u32,
        d: u32,
    ) -> Result<(), RecurloopError> {
        let map = self.map;
        let mut s0 = self.pull(map.s0_ref, sample, d, d)?;
        s0.extend(self.pull(map.s1_ref, sample, d, d)?);
        let mut extrap = self.pull(map.z0, sample, d, d)?;
        extrap.extend(self.pull(map.z1, sample, d, d)?);
        let mut out = self.pull(map.s0, sample, d, d)?;
        out.extend(self.pull(map.s1, sample, d, d)?);
        if let Some(slot) = probe.as_mut() {
            slot.loopcd_s0 = s0;
            slot.loopcd_extrap = extrap;
            slot.loopcd_out = out;
        }
        Ok(())
    }

    fn note_router(
        &self,
        probe: &mut Option<StageProbe>,
        sample: u32,
        d: u32,
    ) -> Result<(), RecurloopError> {
        let map = self.map;
        let mut alpha = self.pull(map.a0, sample, 3, 3)?;
        alpha.extend(self.pull(map.a1, sample, 3, 3)?);
        let mut beta = self.pull(map.b0, sample, 1, 1)?;
        beta.extend(self.pull(map.b1, sample, 1, 1)?);
        let mut y = self.pull(map.y0, sample, d, d)?;
        y.extend(self.pull(map.y1, sample, d, d)?);
        y.extend(self.pull(map.y2, sample, d, d)?);
        if let Some(slot) = probe.as_mut() {
            slot.router_alpha = alpha;
            slot.router_beta = beta;
            slot.router_y = y;
        }
        Ok(())
    }

    fn note_row(
        &self,
        probe: &mut Option<StageProbe>,
        which: ProbeSlot,
        off: u32,
        sample: u32,
        stride: u32,
        n: u32,
    ) -> Result<(), RecurloopError> {
        let values = self.pull(off, sample, stride, n)?;
        let Some(slot) = probe.as_mut() else {
            return Ok(());
        };
        let dest = match which {
            ProbeSlot::RouterS0 => &mut slot.router_s0,
            ProbeSlot::RouterS1 => &mut slot.router_s1,
            ProbeSlot::Q => &mut slot.q,
            ProbeSlot::K => &mut slot.k,
            ProbeSlot::J0 => &mut slot.j0,
            ProbeSlot::J1 => &mut slot.j1,
            ProbeSlot::CoreFirst0 => &mut slot.core_first_s0,
            ProbeSlot::CoreFirst1 => &mut slot.core_first_s1,
            ProbeSlot::CoreLast0 => &mut slot.core_last_s0,
            ProbeSlot::CoreLast1 => &mut slot.core_last_s1,
            ProbeSlot::Coda0 => &mut slot.coda_s0,
            ProbeSlot::Coda1 => &mut slot.coda_s1,
        };
        dest.clone_from(&values);
        Ok(())
    }

    fn pull(&self, off: u32, sample: u32, stride: u32, n: u32) -> Result<Vec<f32>, RecurloopError> {
        let start = sample
            .checked_mul(stride)
            .and_then(|row| row.checked_add(off))
            .ok_or(RecurloopError::Overflow { what: "probe row" })?;
        self.read_elems(&self.act, u64::from(start), u64::from(n))
    }

    fn slot_of(&self, section: KvSection, block: usize) -> Result<u32, RecurloopError> {
        as_u32(slot_index(&self.cfg, section, block)?)
    }

    fn store_hidden(
        &self,
        cache: &DeviceCache,
        lane: usize,
        pos: usize,
        values: &[f32],
    ) -> Result<(), RecurloopError> {
        let index = hidden_index(cache, lane, pos, false)?;
        self.write_elems(&cache.hiddens, u64_len(index)?, values)
    }

    fn ensure(&self, cache: &DeviceCache) -> Result<(), RecurloopError> {
        let slots = self.cfg.slots_per_lane()?;
        let lanes = self.cfg.kv_lanes(cache.policy);
        if cache.passes != self.cfg.passes
            || cache.stage_depth != self.cfg.stage_depth
            || cache.core_iterations != self.cfg.core_iterations
            || cache.lanes != lanes
            || cache.slots != slots
            || cache.head_dim != self.cfg.head_dim
            || cache.kv_heads != self.cfg.num_kv_heads
            || cache.hidden != self.cfg.hidden_size
            || cache.capacity == 0
            || cache.capacity > self.cfg.max_position_embeddings
        {
            return Err(lane("cache layout does not match this model"));
        }
        self.require_key(cache)?;
        whole(cache)
    }

    /// Refuse a cache allocated by another engine, whatever its key says.
    ///
    /// Cursor transitions update the allocating engine's ledger, so only that
    /// engine may read, advance, fork, restore into, or rebind the cache.
    fn require_owned(&self, cache: &DeviceCache) -> Result<(), RecurloopError> {
        if Arc::ptr_eq(&cache.ledger, &self.ledger) {
            Ok(())
        } else {
            Err(lane("cache belongs to a different engine"))
        }
    }

    fn require_key(&self, cache: &DeviceCache) -> Result<(), RecurloopError> {
        self.require_owned(cache)?;
        let current = self.cache_key(cache.policy, cache.capacity);
        if cache.key != current {
            return Err(lane("cache key does not match this engine"));
        }
        Ok(())
    }

    fn refuse_foreign_restore(
        &self,
        cache: &DeviceCache,
        key: CacheKey,
        fingerprint: Option<[u8; 32]>,
    ) -> Result<(), RecurloopError> {
        self.require_key(cache)?;
        if key != cache.key {
            return Err(lane(
                "refusing to restore a snapshot built under a different initial state",
            ));
        }
        if let (Some(current), Some(saved)) = (cache.fingerprint, fingerprint)
            && current != saved
        {
            return Err(lane(
                "refusing to restore a snapshot built under a different initial state",
            ));
        }
        Ok(())
    }

    fn reserve_cache(&self, proposed: u64) -> Result<Reservation, RecurloopError> {
        loop {
            let live = self.ledger.live_cache_bytes.load(Ordering::Acquire);
            let needs = self
                .fixed
                .checked_add(live)
                .and_then(|total| total.checked_add(proposed))
                .ok_or(RecurloopError::Overflow {
                    what: "resident bytes",
                })?;
            if needs > self.budget {
                return Err(RecurloopError::Vram {
                    needs,
                    budget: self.budget,
                });
            }
            if self
                .ledger
                .live_cache_bytes
                .compare_exchange_weak(live, live + proposed, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return Ok(Reservation {
                    ledger: Arc::clone(&self.ledger),
                    bytes: proposed,
                });
            }
        }
    }

    fn finish_cache(
        &self,
        policy: DecodeMode,
        capacity: usize,
        lanes: usize,
        slots: usize,
        cursor: usize,
        fingerprint: Option<[u8; 32]>,
        tokens: Vec<u32>,
        k: DeviceSlice<f32>,
        v: DeviceSlice<f32>,
        hiddens: DeviceSlice<f32>,
        reservation: Reservation,
    ) -> DeviceCache {
        if cursor > 0 {
            self.ledger.live_cursors.fetch_add(1, Ordering::AcqRel);
        }
        DeviceCache {
            key: self.cache_key(policy, capacity),
            policy,
            capacity,
            lanes,
            slots,
            kv_heads: self.cfg.num_kv_heads,
            head_dim: self.cfg.head_dim,
            hidden: self.cfg.hidden_size,
            stage_depth: self.cfg.stage_depth,
            core_iterations: self.cfg.core_iterations,
            passes: self.cfg.passes,
            cursor,
            fingerprint,
            tokens,
            k,
            v,
            hiddens,
            ledger: Arc::clone(&self.ledger),
            accounted: reservation.commit(),
            tainted: false,
        }
    }

    fn admit(&self, cache: &mut DeviceCache) -> Result<(), RecurloopError> {
        if cache.cursor == 0 {
            cache.fingerprint = Some(self.fingerprint);
            return Ok(());
        }
        match cache.fingerprint {
            Some(found) if found == self.fingerprint => Ok(()),
            _ => Err(shape(
                "cache tokens were committed under a different initial state",
            )),
        }
    }

    fn prepare(&self, tokens: &[u32]) -> Result<(), RecurloopError> {
        if tokens.len() > self.cfg.max_position_embeddings {
            return Err(RecurloopError::Capacity {
                capacity: u64_len(tokens.len())?,
                max_position_embeddings: u64_len(self.cfg.max_position_embeddings)?,
            });
        }
        for &token in tokens {
            if token as usize >= self.cfg.vocab_size {
                return Err(shape(format!("token {token} is outside the vocabulary")));
            }
        }
        Ok(())
    }

    /// Launch on this engine's stream after checking the grid against the device.
    fn dispatch(
        &self,
        func: &Function,
        dims: LaunchDims,
        args: &[Arg<'_>],
    ) -> Result<(), RecurloopError> {
        admit_grid(dims.grid.map(u64::from), self.grid)?;
        launch(func, &self.stream, dims, args)
    }

    fn func(&self, index: usize) -> Result<&Function, RecurloopError> {
        self.fns.get(index).ok_or_else(|| RecurloopError::Device {
            detail: "missing kernel".into(),
        })
    }

    fn read_elems(
        &self,
        src: &DeviceSlice<f32>,
        elem: u64,
        n: u64,
    ) -> Result<Vec<f32>, RecurloopError> {
        self.stream.synchronize().map_err(device_err)?;
        Self::read_elems_ready(src, elem, n)
    }

    fn read_elems_ready(
        src: &DeviceSlice<f32>,
        elem: u64,
        n: u64,
    ) -> Result<Vec<f32>, RecurloopError> {
        let count = usize::try_from(n).map_err(|_| RecurloopError::Overflow {
            what: "byte offset",
        })?;
        let mut out = vec![0.0_f32; count];
        let off = byte_off(elem)?;
        src.buffer()
            .download_words(off, &mut out)
            .map_err(device_err)?;
        Ok(out)
    }

    fn read_all(&self, src: &DeviceSlice<f32>) -> Result<Vec<f32>, RecurloopError> {
        src.read_on(&self.stream).map_err(device_err)
    }

    fn write_elems(
        &self,
        dst: &DeviceSlice<f32>,
        elem: u64,
        values: &[f32],
    ) -> Result<(), RecurloopError> {
        self.stream.synchronize().map_err(device_err)?;
        let off = byte_off(elem)?;
        dst.buffer().upload_words(off, values).map_err(device_err)
    }

    fn clone_slice(&self, src: &DeviceSlice<f32>) -> Result<DeviceSlice<f32>, RecurloopError> {
        let values = self.read_all(src)?;
        DeviceSlice::upload(&self.ctx, &values).map_err(device_err)
    }
}

impl DeviceCache {
    /// Decode schedule this cache was sized for.
    #[must_use]
    pub const fn mode(&self) -> DecodeMode {
        self.policy
    }

    /// Positions reserved.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Isolated KV banks.
    #[must_use]
    pub const fn lanes(&self) -> usize {
        self.lanes
    }

    /// Slots in one bank.
    #[must_use]
    pub const fn slots(&self) -> usize {
        self.slots
    }

    /// Committed tokens. The next write uses this position.
    #[must_use]
    pub const fn cursor(&self) -> usize {
        self.cursor
    }

    /// Committed token ids, oldest first.
    #[must_use]
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Whether a failed reset, restore, row write, or Prompt-Split prefill may
    /// have left the banks incomplete. Such a cache is refused by every call
    /// except [`RecurloopCuda::reset`] and a restore onto it, which clear the
    /// mark when they land.
    #[must_use]
    pub const fn needs_reset(&self) -> bool {
        self.tainted
    }

    fn kv_width(&self) -> Result<usize, RecurloopError> {
        mul_usize("kv width", self.kv_heads, self.head_dim)
    }

    fn note_cursor(&mut self, next: usize) {
        let was_live = self.cursor > 0;
        let now_live = next > 0;
        match (was_live, now_live) {
            (false, true) => {
                self.ledger.live_cursors.fetch_add(1, Ordering::AcqRel);
            }
            (true, false) => {
                self.ledger.live_cursors.fetch_sub(1, Ordering::AcqRel);
            }
            _ => {}
        }
        self.cursor = next;
    }

    fn same_identity(&self, other: &Self) -> bool {
        self.policy == other.policy
            && self.capacity == other.capacity
            && self.lanes == other.lanes
            && self.slots == other.slots
            && self.kv_heads == other.kv_heads
            && self.head_dim == other.head_dim
            && self.hidden == other.hidden
            && self.stage_depth == other.stage_depth
            && self.core_iterations == other.core_iterations
            && self.passes == other.passes
            && self.k.len() == other.k.len()
            && self.v.len() == other.v.len()
            && self.hiddens.len() == other.hiddens.len()
    }
}

impl CacheSnapshot {
    /// Committed tokens in the captured prefix.
    #[must_use]
    pub const fn cursor(&self) -> usize {
        self.cursor
    }

    /// Key captured with this snapshot.
    #[must_use]
    pub const fn cache_key(&self) -> CacheKey {
        self.key
    }

    fn same_layout(&self, cache: &DeviceCache) -> bool {
        self.policy == cache.policy
            && self.capacity == cache.capacity
            && self.lanes == cache.lanes
            && self.slots == cache.slots
            && self.kv_heads == cache.kv_heads
            && self.head_dim == cache.head_dim
            && self.hidden == cache.hidden
            && self.stage_depth == cache.stage_depth
            && self.core_iterations == cache.core_iterations
            && self.passes == cache.passes
            && self.k.len() == cache.k.len()
            && self.v.len() == cache.v.len()
            && self.hiddens.len() == cache.hiddens.len()
    }
}

#[derive(Clone, Copy)]
enum ProbeSlot {
    RouterS0,
    RouterS1,
    Q,
    K,
    J0,
    J1,
    CoreFirst0,
    CoreFirst1,
    CoreLast0,
    CoreLast1,
    Coda0,
    Coda1,
}

fn bind(ctx: &Context) -> Result<Vec<Function>, RecurloopError> {
    let declared = parse_entries(RECUR_PTX.text()).map_err(device_err)?;
    if declared.len() != ENTRIES.len() {
        return Err(RecurloopError::Device {
            detail: format!(
                "ptx has {} entries, launch table has {}",
                declared.len(),
                ENTRIES.len()
            ),
        });
    }
    for (index, (got, expect)) in declared.iter().zip(ENTRIES.iter()).enumerate() {
        if got.0 != expect.name || got.1 != expect.params {
            return Err(RecurloopError::Device {
                detail: format!("entry {index} {} does not match {}", got.0, expect.name),
            });
        }
    }
    let module = ctx.load_approved(&RECUR_PTX).map_err(device_err)?;
    let fns = ENTRIES
        .iter()
        .map(|entry| {
            module
                .function_typed(entry.name, entry.params.to_vec())
                .map_err(device_err)
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(fns)
}

fn launch(
    func: &Function,
    stream: &Stream,
    dims: LaunchDims,
    args: &[Arg<'_>],
) -> Result<(), RecurloopError> {
    func.launch_dims(Some(stream), dims, args)
        .map_err(device_err)
}

/// `CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X`, `_Y`, and `_Z`.
const MAX_GRID_ATTRIBUTES: [i32; 3] = [5, 6, 7];

const GRID_AXES: [&str; 3] = ["launch grid x", "launch grid y", "launch grid z"];

/// The device's maximum blocks per grid in x, y, and z.
fn grid_limits(ctx: &Context) -> Result<[u32; 3], RecurloopError> {
    let mut limits = [0_u32; 3];
    for (slot, attribute) in limits.iter_mut().zip(MAX_GRID_ATTRIBUTES) {
        let value = ctx.attribute(attribute).map_err(device_err)?;
        *slot = u32::try_from(value).map_err(|_| RecurloopError::Device {
            detail: format!("device attribute {attribute} reports {value}"),
        })?;
    }
    Ok(limits)
}

/// Refuse a grid with more blocks on any axis than `limit` allows.
fn admit_grid(need: [u64; 3], limit: [u32; 3]) -> Result<(), RecurloopError> {
    for ((need, limit), what) in need.into_iter().zip(limit).zip(GRID_AXES) {
        if need > u64::from(limit) {
            return Err(RecurloopError::Overflow { what });
        }
    }
    Ok(())
}

/// Blocks [`cover`] launches for `n` elements.
fn cover_blocks(n: u64) -> u64 {
    n.div_ceil(n.clamp(1, 128)).max(1)
}

/// Largest grid, per axis, of any launch a cache of `lanes` lanes and banks of
/// `bank` elements can issue.
///
/// A step's row count is 1 in cached mode and `passes` (the lane count) in
/// full-prefix mode; the feedback gather uses one row fewer. Rows go in grid y
/// for every [`cover`], [`gemv_dims`], and per-head [`one_thread`] launch, and
/// in grid x for the per-row norms. Grid x otherwise holds output rows
/// (width, KV width, MLP width, vocabulary), heads, KV heads, the query group,
/// the three router columns, or the [`cover`] blocks of a flattened row span
/// or a bank clear chunk. Grid z is always 1.
fn launch_extent(cfg: &RecurloopConfig, lanes: u64, bank: u64) -> Result<[u64; 3], RecurloopError> {
    let geom = geom_of(cfg)?;
    let rows = lanes.max(1);
    let span = u64::from(geom.d.max(geom.mlp).max(geom.kv));
    let x = [
        u64::from(geom.d),
        u64::from(geom.kv),
        u64::from(geom.mlp),
        u64::from(geom.vocab),
        u64::from(geom.heads),
        u64::from(geom.kv_heads),
        u64::from(geom.group),
        3,
        rows,
        cover_blocks(rows.saturating_mul(span)),
        cover_blocks(bank.min(u64::from(FILL_CHUNK))),
    ]
    .into_iter()
    .max()
    .unwrap_or(1);
    Ok([x, rows, 1])
}

fn geom_of(cfg: &RecurloopConfig) -> Result<Geom, RecurloopError> {
    let kv = mul_usize("kv width", cfg.num_kv_heads, cfg.head_dim)?;
    Ok(Geom {
        d: as_u32(cfg.hidden_size)?,
        kv: as_u32(kv)?,
        mlp: as_u32(cfg.mlp_size)?,
        vocab: as_u32(cfg.vocab_size)?,
        heads: as_u32(cfg.num_heads)?,
        kv_heads: as_u32(cfg.num_kv_heads)?,
        head_dim: as_u32(cfg.head_dim)?,
        group: as_u32(cfg.kv_group()?)?,
        scale: 1.0 / (cfg.head_dim as f32).sqrt(),
    })
}

fn cover(n: u32, batch: u32) -> LaunchDims {
    let block = n.clamp(1, 128);
    let grid = n.div_ceil(block).max(1);
    LaunchDims {
        grid: [grid, batch.max(1), 1],
        block: [block, 1, 1],
        shared_mem_bytes: 0,
    }
}

fn one_thread(x: u32, y: u32) -> LaunchDims {
    LaunchDims {
        grid: [x.max(1), y.max(1), 1],
        block: [1, 1, 1],
        shared_mem_bytes: 0,
    }
}

fn gemv_dims(rows: u32, batch: u32) -> LaunchDims {
    LaunchDims {
        grid: [rows.max(1), batch.max(1), 1],
        block: [32, 1, 1],
        shared_mem_bytes: 0,
    }
}

fn as_u32(value: usize) -> Result<u32, RecurloopError> {
    u32::try_from(value).map_err(|_| RecurloopError::Overflow { what: "launch" })
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "map_err passes the driver refusal by value"
)]
fn device_err(err: Refusal) -> RecurloopError {
    RecurloopError::Device {
        detail: err.to_string(),
    }
}

fn shape(detail: impl Into<String>) -> RecurloopError {
    RecurloopError::Shape {
        detail: detail.into(),
    }
}

fn lane(detail: impl Into<String>) -> RecurloopError {
    RecurloopError::Lane {
        detail: detail.into(),
    }
}

fn out_of_range(what: &'static str, value: usize, limit: usize) -> RecurloopError {
    match (u64_len(value), u64_len(limit)) {
        (Ok(value), Ok(limit)) => RecurloopError::OutOfRange { what, value, limit },
        _ => RecurloopError::Overflow { what },
    }
}

/// Refuse a cache whose banks a failed reset, restore, row write, or
/// Prompt-Split prefill may have left incomplete.
fn whole(cache: &DeviceCache) -> Result<(), RecurloopError> {
    if cache.tainted {
        return Err(RecurloopError::Device {
            detail: "a failed device write left this cache's banks incomplete; \
                     reset it, or restore a snapshot onto it, first"
                .into(),
        });
    }
    Ok(())
}

fn room(cache: &DeviceCache, extra: usize) -> Result<(), RecurloopError> {
    let end = cache
        .cursor
        .checked_add(extra)
        .ok_or(RecurloopError::Overflow { what: "cursor" })?;
    if end > cache.capacity {
        return Err(out_of_range(
            "position",
            end.saturating_sub(1),
            cache.capacity,
        ));
    }
    Ok(())
}

fn push_token(cache: &mut DeviceCache, token: u32) -> Result<(), RecurloopError> {
    if cache.cursor >= cache.capacity {
        return Err(out_of_range("position", cache.cursor, cache.capacity));
    }
    cache.tokens.push(token);
    let next = cache
        .cursor
        .checked_add(1)
        .ok_or(RecurloopError::Overflow { what: "cursor" })?;
    cache.note_cursor(next);
    Ok(())
}

fn byte_off(elem: u64) -> Result<usize, RecurloopError> {
    let bytes = elem.checked_mul(4).ok_or(RecurloopError::Overflow {
        what: "byte offset",
    })?;
    usize::try_from(bytes).map_err(|_| RecurloopError::Overflow {
        what: "byte offset",
    })
}

fn checked_u64(
    what: &'static str,
    left: u64,
    right: u64,
    add: bool,
) -> Result<u64, RecurloopError> {
    let value = if add {
        left.checked_add(right)
    } else {
        left.checked_mul(right)
    };
    value.ok_or(RecurloopError::Overflow { what })
}

/// Element index `((lane * slots + slot) * capacity + pos) * width + col`.
fn kv_element_index(
    lane: u64,
    slot: u64,
    pos: u64,
    col: u64,
    slots: u64,
    capacity: u64,
    width: u64,
) -> Result<u64, RecurloopError> {
    let inside = checked_u64(
        "kv index",
        checked_u64("kv index", lane, slots, false)?,
        slot,
        true,
    )?;
    let at = checked_u64(
        "kv index",
        checked_u64("kv index", inside, capacity, false)?,
        pos,
        true,
    )?;
    checked_u64(
        "kv index",
        checked_u64("kv index", at, width, false)?,
        col,
        true,
    )
}

/// Element count of one KV bank. The byte size must also fit in `u64`.
fn kv_span_elems(lanes: u64, slots: u64, capacity: u64, width: u64) -> Result<u64, RecurloopError> {
    let elems = checked_u64("kv storage", lanes, slots, false)
        .and_then(|n| checked_u64("kv storage", n, capacity, false))
        .and_then(|n| checked_u64("kv storage", n, width, false))?;
    let _bytes = checked_u64("kv storage", elems, 4, false)?;
    Ok(elems)
}

/// Element counts of one cache's K (and V) bank and its hidden bank.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CacheLens {
    kv: usize,
    hidden: usize,
}

impl CacheLens {
    /// Elements of the larger bank, which bounds a clear launch.
    fn bank(&self) -> u64 {
        self.kv.max(self.hidden) as u64
    }
}

/// Admit a cache layout only when every later launch can pass its counts.
///
/// Lanes, slots per lane, capacity, KV width and hidden width reach the
/// kernels as `.u32` scalars. KV writes, attention and key scaling flatten
/// their index in 64 bits, and [`fill_chunks`] clears any `u64` length, so a
/// KV bank may hold `2^32` or more elements. `rr_gather_f32` flattens
/// `(lane * capacity + pos) * hidden` in 32 bits, so the hidden bank holds at
/// most `2^32` elements.
fn admit_layout(
    lanes: u64,
    slots: u64,
    capacity: u64,
    kv_width: u64,
    hidden: u64,
) -> Result<CacheLens, RecurloopError> {
    for (what, value) in [
        ("kv lanes", lanes),
        ("slots per lane", slots),
        ("capacity", capacity),
        ("kv width", kv_width),
        ("hidden width", hidden),
    ] {
        if u32::try_from(value).is_err() {
            return Err(RecurloopError::Overflow { what });
        }
    }
    let kv = kv_span_elems(lanes, slots, capacity, kv_width)?;
    let hidden_elems = checked_u64("hidden storage", lanes, capacity, false)
        .and_then(|n| checked_u64("hidden storage", n, hidden, false))?;
    if hidden_elems > 1_u64 << 32 {
        return Err(RecurloopError::Overflow {
            what: "hidden storage",
        });
    }
    let kv = usize::try_from(kv).map_err(|_| RecurloopError::Overflow { what: "kv storage" })?;
    let hidden = usize::try_from(hidden_elems).map_err(|_| RecurloopError::Overflow {
        what: "hidden storage",
    })?;
    Ok(CacheLens { kv, hidden })
}

/// Elements one `rr_fill_f32` launch covers. `2^30 / 128` blocks fit grid x.
const FILL_CHUNK: u32 = 1 << 30;

/// `(offset, count)` launches that cover `len` elements exactly once.
fn fill_chunks(len: u64) -> impl Iterator<Item = (u64, u32)> {
    let step = u64::from(FILL_CHUNK);
    (0..len.div_ceil(step)).map(move |i| {
        let off = i.saturating_mul(step);
        let left = len.saturating_sub(off).min(step);
        (off, u32::try_from(left).unwrap_or(FILL_CHUNK))
    })
}

/// Low and high 32-bit words of `value`.
fn split_u64(value: u64) -> (u32, u32) {
    let lo = u32::try_from(value & u64::from(u32::MAX)).unwrap_or(u32::MAX);
    let hi = u32::try_from(value >> 32).unwrap_or(u32::MAX);
    (lo, hi)
}

fn kv_index(
    cache: &DeviceCache,
    lane: usize,
    slot: usize,
    pos: usize,
) -> Result<u64, RecurloopError> {
    if lane >= cache.lanes {
        return Err(out_of_range("lane", lane, cache.lanes));
    }
    if slot >= cache.slots {
        return Err(out_of_range("slot", slot, cache.slots));
    }
    if pos >= cache.capacity {
        return Err(out_of_range("position", pos, cache.capacity));
    }
    kv_element_index(
        u64_len(lane)?,
        u64_len(slot)?,
        u64_len(pos)?,
        0,
        u64_len(cache.slots)?,
        u64_len(cache.capacity)?,
        u64_len(cache.kv_width()?)?,
    )
}

fn hidden_index(
    cache: &DeviceCache,
    lane: usize,
    pos: usize,
    committed_only: bool,
) -> Result<usize, RecurloopError> {
    if lane >= cache.lanes {
        return Err(out_of_range("lane", lane, cache.lanes));
    }
    let limit = if committed_only {
        cache.cursor
    } else {
        cache.capacity
    };
    if pos >= limit {
        return Err(out_of_range("position", pos, limit));
    }
    let at = lane * cache.capacity + pos;
    mul_usize("hidden index", at, cache.hidden)
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::float_cmp,
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "GPU checks compare device tensors with the FP32 reference"
)]
mod tests {
    use super::super::num;
    use super::super::{
        DecodeMode, DecodeSchedule, KvArena, KvSection, PackedWeights, RecurloopConfig,
        RecurloopError, RecurloopParams, RecurloopReference, WeightPrecision, cache_bytes,
        fixed_bytes, slot_index,
    };
    use super::{
        ENTRIES, FILL_CHUNK, HEAD_RMS, KV_COPY_SLOT, LAYERNORM, LOOPCD, RECUR_PTX, RMS_SCALAR,
        RMSNORM, RecurloopCuda, admit_grid, admit_layout, bind, cover, fill_chunks,
        kv_element_index, kv_span_elems, launch, launch_extent, one_thread, split_u64,
    };
    use crate::ffi::cuda::{Arg, Context};
    use crate::inkling2::{DeviceSlice, parse_entries};

    const BUDGET: u64 = 256 * 1024 * 1024;

    fn require_device() -> Option<Context> {
        let Ok(cuda) = crate::ffi::cuda::Cuda::load() else {
            eprintln!("no CUDA driver: skipped");
            return None;
        };
        let Ok(dev) = cuda.device(0) else {
            eprintln!("no CUDA device: skipped");
            return None;
        };
        if let Ok(name) = dev.name() {
            eprintln!("recurloop gpu device {name}");
        }
        match dev.context() {
            Ok(ctx) => Some(ctx),
            Err(err) => {
                eprintln!("no CUDA context: {err}");
                None
            }
        }
    }

    fn mha(passes: usize, iters: usize) -> (RecurloopConfig, RecurloopReference) {
        let cfg = RecurloopConfig::try_new(&RecurloopParams {
            vocab_size: 64,
            hidden_size: 128,
            mlp_size: Some(256),
            stage_depth: 2,
            num_heads: 1,
            num_kv_heads: 1,
            head_dim: Some(128),
            max_position_embeddings: 32,
            core_iterations: iters,
            passes,
            norm_eps: None,
            hc_norm_eps: None,
            feedback_alpha: None,
            eos_token_id: Some(1),
            tie_word_embeddings: true,
        })
        .unwrap();
        let reference = RecurloopReference::synthetic(&cfg, 11).unwrap();
        (cfg, reference)
    }

    fn gqa() -> (RecurloopConfig, RecurloopReference) {
        let cfg = RecurloopConfig::try_new(&RecurloopParams {
            vocab_size: 64,
            hidden_size: 512,
            mlp_size: Some(512),
            stage_depth: 2,
            num_heads: 4,
            num_kv_heads: 1,
            head_dim: Some(128),
            max_position_embeddings: 16,
            core_iterations: 2,
            passes: 2,
            norm_eps: None,
            hc_norm_eps: None,
            feedback_alpha: None,
            eos_token_id: Some(1),
            tie_word_embeddings: true,
        })
        .unwrap();
        let reference = RecurloopReference::synthetic(&cfg, 13).unwrap();
        (cfg, reference)
    }

    fn drift(got: &[f32], expect: &[f32]) -> (f32, f32, f32) {
        assert_eq!(got.len(), expect.len());
        let mut max_abs = 0.0_f32;
        let mut max_rel = 0.0_f32;
        let mut dot = 0.0_f64;
        let mut left = 0.0_f64;
        let mut right = 0.0_f64;
        for (&g, &e) in got.iter().zip(expect) {
            let abs = (g - e).abs();
            max_abs = max_abs.max(abs);
            max_rel = max_rel.max(abs / e.abs().max(1.0e-8));
            dot += f64::from(g) * f64::from(e);
            left += f64::from(g) * f64::from(g);
            right += f64::from(e) * f64::from(e);
        }
        let cosine = if left == 0.0 && right == 0.0 {
            1.0
        } else {
            (dot / (left.sqrt() * right.sqrt())) as f32
        };
        (max_abs, max_rel, cosine)
    }

    fn parity_limits(precision: WeightPrecision) -> (f32, f32, f32, f32) {
        match precision {
            WeightPrecision::Bf16 => (0.999_98, 1.0e-2, 0.999_999, 2.0e-6),
            WeightPrecision::Q8_0 => (0.999_85, 3.0e-2, 0.999_999, 2.0e-6),
        }
    }

    fn report(tag: &str, got: &[f32], expect: &[f32], min_cos: f32, max_abs_limit: f32) {
        let (abs, rel, cos) = drift(got, expect);
        eprintln!("recurloop gpu {tag} max_abs={abs:.8e} max_rel={rel:.8e} cosine={cos:.8}");
        assert!(
            got.iter().all(|value| value.is_finite()),
            "{tag} non-finite"
        );
        assert!(
            cos >= min_cos && abs <= max_abs_limit,
            "{tag} max_abs={abs:.8e} max_rel={rel:.8e} cosine={cos:.8}"
        );
    }

    fn dequant(reference: &RecurloopReference, precision: WeightPrecision) -> RecurloopReference {
        let packed = PackedWeights::pack(reference, precision).unwrap();
        let mut oracle = reference.clone();
        oracle.replace_weights(packed.dequantize().unwrap());
        oracle
    }

    fn run_gpu(
        engine: &RecurloopCuda,
        mode: DecodeMode,
        prompt: &[u32],
        generated: &[u32],
    ) -> Vec<super::super::StepResult> {
        let capacity = engine.config().max_position_embeddings.min(32);
        let mut cache = engine.try_cache(mode, capacity).unwrap();
        let mut steps = engine.prefill(&mut cache, prompt).unwrap();
        for &token in generated {
            steps.push(engine.decode_one(&mut cache, token).unwrap());
        }
        steps
    }

    fn run_cpu(
        reference: &RecurloopReference,
        mode: DecodeMode,
        prompt: &[u32],
        generated: &[u32],
    ) -> Vec<super::super::StepResult> {
        let mut all = prompt.to_vec();
        all.extend_from_slice(generated);
        match mode {
            DecodeMode::Cached => reference.recompute_cached(&all, prompt.len()).unwrap(),
            DecodeMode::FullPrefixParallelKv => reference.recompute_full_prefix(&all).unwrap(),
        }
    }

    #[test]
    fn ptx_entries_match_the_launch_table() {
        let declared = parse_entries(RECUR_PTX.text()).unwrap();
        assert_eq!(declared.len(), ENTRIES.len());
        for (got, expect) in declared.iter().zip(ENTRIES) {
            assert_eq!(got.0, expect.name);
            assert_eq!(got.1, expect.params);
        }
    }

    #[test]
    fn bf16_and_q8_gemv_match_dequantized_rows() {
        let Some(ctx) = require_device() else { return };
        let (_cfg, reference) = mha(1, 1);
        for precision in [WeightPrecision::Bf16, WeightPrecision::Q8_0] {
            let engine = RecurloopCuda::open(&ctx, &reference, precision, BUDGET).unwrap();
            let width = engine.config().hidden_size;
            let mut x = vec![0.0_f32; width];
            for (i, value) in x.iter_mut().enumerate() {
                *value = ((i % 7) as f32) * 0.05 - 0.1;
            }
            engine
                .write_elems(&engine.act, u64::from(engine.map.s0), &x)
                .unwrap();
            engine
                .gemv(
                    engine.host.embed,
                    engine.map.s0,
                    engine.map.logits,
                    width as u32,
                    engine.config().vocab_size as u32,
                    1,
                )
                .unwrap();
            engine.stream.synchronize().unwrap();
            let got = RecurloopCuda::read_elems_ready(
                &engine.act,
                u64::from(engine.map.logits),
                engine.config().vocab_size as u64,
            )
            .unwrap();
            let matrix = engine.host.unpack_matrix(engine.host.embed).unwrap();
            let mut expect = vec![0.0_f32; engine.config().vocab_size];
            for (row, slot) in expect.iter_mut().enumerate() {
                let mut acc = 0.0_f32;
                for (col, &input) in x.iter().enumerate() {
                    acc += matrix[row * width + col] * input;
                }
                *slot = acc;
            }
            let name = match precision {
                WeightPrecision::Bf16 => "bf16-gemv",
                WeightPrecision::Q8_0 => "q8-gemv",
            };
            report(name, &got, &expect, 0.999_999, 1.0e-6);
        }
    }

    #[test]
    fn stage_probes_track_the_fp32_reference() {
        let Some(ctx) = require_device() else { return };
        let (cfg, reference) = mha(2, 2);
        for precision in [WeightPrecision::Bf16, WeightPrecision::Q8_0] {
            let engine = RecurloopCuda::open(&ctx, &reference, precision, BUDGET).unwrap();
            let mut cache = engine
                .try_cache(DecodeMode::FullPrefixParallelKv, 16)
                .unwrap();
            let (step, probe) = engine.decode_one_probed(&mut cache, 4).unwrap();
            let mut cpu_cache =
                KvArena::try_new(&cfg, DecodeMode::FullPrefixParallelKv, 16).unwrap();
            let (cpu_step, cpu_probe) = reference.decode_one_probed(&mut cpu_cache, 4).unwrap();
            let oracle = dequant(&reference, precision);
            let mut oracle_cache =
                KvArena::try_new(&cfg, DecodeMode::FullPrefixParallelKv, 16).unwrap();
            let (_oracle_step, oracle_probe) =
                oracle.decode_one_probed(&mut oracle_cache, 4).unwrap();
            let kind = match precision {
                WeightPrecision::Bf16 => "bf16",
                WeightPrecision::Q8_0 => "q8",
            };
            let fields = [
                (
                    "router-alpha",
                    &probe.router_alpha,
                    &cpu_probe.router_alpha,
                    &oracle_probe.router_alpha,
                ),
                (
                    "router-beta",
                    &probe.router_beta,
                    &cpu_probe.router_beta,
                    &oracle_probe.router_beta,
                ),
                (
                    "router-y",
                    &probe.router_y,
                    &cpu_probe.router_y,
                    &oracle_probe.router_y,
                ),
                (
                    "router-s0",
                    &probe.router_s0,
                    &cpu_probe.router_s0,
                    &oracle_probe.router_s0,
                ),
                (
                    "router-s1",
                    &probe.router_s1,
                    &cpu_probe.router_s1,
                    &oracle_probe.router_s1,
                ),
                ("q", &probe.q, &cpu_probe.q, &oracle_probe.q),
                ("k", &probe.k, &cpu_probe.k, &oracle_probe.k),
                ("j0", &probe.j0, &cpu_probe.j0, &oracle_probe.j0),
                ("j1", &probe.j1, &cpu_probe.j1, &oracle_probe.j1),
                (
                    "core-first-s0",
                    &probe.core_first_s0,
                    &cpu_probe.core_first_s0,
                    &oracle_probe.core_first_s0,
                ),
                (
                    "core-first-s1",
                    &probe.core_first_s1,
                    &cpu_probe.core_first_s1,
                    &oracle_probe.core_first_s1,
                ),
                (
                    "core-last-s0",
                    &probe.core_last_s0,
                    &cpu_probe.core_last_s0,
                    &oracle_probe.core_last_s0,
                ),
                (
                    "core-last-s1",
                    &probe.core_last_s1,
                    &cpu_probe.core_last_s1,
                    &oracle_probe.core_last_s1,
                ),
                (
                    "coda-s0",
                    &probe.coda_s0,
                    &cpu_probe.coda_s0,
                    &oracle_probe.coda_s0,
                ),
                (
                    "coda-s1",
                    &probe.coda_s1,
                    &cpu_probe.coda_s1,
                    &oracle_probe.coda_s1,
                ),
                (
                    "hidden",
                    &probe.hidden,
                    &cpu_probe.hidden,
                    &oracle_probe.hidden,
                ),
            ];
            let (fp32_cos, fp32_abs, deq_cos, deq_abs) = parity_limits(precision);
            for (name, got, fp32, deq) in fields {
                report(
                    &format!("{kind}-fp32-{name}"),
                    got,
                    fp32,
                    fp32_cos,
                    fp32_abs,
                );
                report(
                    &format!("{kind}-dequant-{name}"),
                    got,
                    deq,
                    deq_cos,
                    deq_abs,
                );
            }
            report(
                &format!("{kind}-fp32-logits"),
                &step.logits,
                &cpu_step.logits,
                fp32_cos,
                fp32_abs,
            );
            report(
                &format!("{kind}-dequant-logits"),
                &probe.logits,
                &oracle_probe.logits,
                deq_cos,
                deq_abs,
            );
            assert_eq!(probe.logits, step.logits);
        }
    }

    #[test]
    fn schedules_match_token_by_token_and_recompute() {
        let Some(ctx) = require_device() else { return };
        let prompt = [3_u32, 4, 5];
        let generated = [6_u32, 7];
        let cases = [
            (WeightPrecision::Bf16, 1_usize, 1_usize, DecodeMode::Cached),
            (WeightPrecision::Bf16, 2, 2, DecodeMode::Cached),
            (
                WeightPrecision::Bf16,
                2,
                1,
                DecodeMode::FullPrefixParallelKv,
            ),
            (
                WeightPrecision::Bf16,
                2,
                8,
                DecodeMode::FullPrefixParallelKv,
            ),
            (WeightPrecision::Q8_0, 1, 1, DecodeMode::Cached),
            (WeightPrecision::Q8_0, 2, 2, DecodeMode::Cached),
            (
                WeightPrecision::Q8_0,
                2,
                1,
                DecodeMode::FullPrefixParallelKv,
            ),
            (
                WeightPrecision::Q8_0,
                2,
                8,
                DecodeMode::FullPrefixParallelKv,
            ),
        ];
        for (precision, passes, iters, mode) in cases {
            let (_cfg, reference) = mha(passes, iters);
            let engine = RecurloopCuda::open(&ctx, &reference, precision, BUDGET).unwrap();
            let got = run_gpu(&engine, mode, &prompt, &generated);
            let again = run_gpu(&engine, mode, &prompt, &generated);
            let cpu = run_cpu(&reference, mode, &prompt, &generated);
            let oracle = dequant(&reference, precision);
            let deq = run_cpu(&oracle, mode, &prompt, &generated);
            let kind = match (precision, mode) {
                (WeightPrecision::Bf16, DecodeMode::Cached) => "bf16-cached",
                (WeightPrecision::Bf16, DecodeMode::FullPrefixParallelKv) => "bf16-full",
                (WeightPrecision::Q8_0, DecodeMode::Cached) => "q8-cached",
                (WeightPrecision::Q8_0, DecodeMode::FullPrefixParallelKv) => "q8-full",
            };
            let tag = format!("{kind}-k{passes}-t{iters}");
            let (fp32_cos, fp32_abs, deq_cos, deq_abs) = parity_limits(precision);
            for (index, ((step, other), (fp32, dequant_step))) in
                got.iter().zip(&again).zip(cpu.iter().zip(&deq)).enumerate()
            {
                report(
                    &format!("{tag}-rerun-{index}"),
                    &step.logits,
                    &other.logits,
                    0.999_999,
                    1.0e-6,
                );
                report(
                    &format!("{tag}-fp32-{index}"),
                    &step.logits,
                    &fp32.logits,
                    fp32_cos,
                    fp32_abs,
                );
                report(
                    &format!("{tag}-dequant-{index}"),
                    &step.logits,
                    &dequant_step.logits,
                    deq_cos,
                    deq_abs,
                );
                report(
                    &format!("{tag}-dequant-hidden-{index}"),
                    &step.hidden,
                    &dequant_step.hidden,
                    deq_cos,
                    deq_abs,
                );
            }
        }
    }

    #[test]
    fn grouped_query_matches_the_reference() {
        let Some(ctx) = require_device() else { return };
        let (_cfg, reference) = gqa();
        let prompt = [3_u32, 4, 5];
        let generated = [6_u32];
        for precision in [WeightPrecision::Bf16, WeightPrecision::Q8_0] {
            let engine = RecurloopCuda::open(&ctx, &reference, precision, BUDGET).unwrap();
            let oracle = dequant(&reference, precision);
            for mode in [DecodeMode::Cached, DecodeMode::FullPrefixParallelKv] {
                let got = run_gpu(&engine, mode, &prompt, &generated);
                let fp32 = run_cpu(&reference, mode, &prompt, &generated);
                let deq = run_cpu(&oracle, mode, &prompt, &generated);
                let kind = match (precision, mode) {
                    (WeightPrecision::Bf16, DecodeMode::Cached) => "bf16-gqa-cached",
                    (WeightPrecision::Bf16, DecodeMode::FullPrefixParallelKv) => "bf16-gqa-full",
                    (WeightPrecision::Q8_0, DecodeMode::Cached) => "q8-gqa-cached",
                    (WeightPrecision::Q8_0, DecodeMode::FullPrefixParallelKv) => "q8-gqa-full",
                };
                let last = got.len() - 1;
                let (fp32_cos, fp32_abs, deq_cos, deq_abs) = parity_limits(precision);
                report(
                    &format!("{kind}-fp32"),
                    &got[last].logits,
                    &fp32[last].logits,
                    fp32_cos,
                    fp32_abs,
                );
                report(
                    &format!("{kind}-dequant"),
                    &got[last].logits,
                    &deq[last].logits,
                    deq_cos,
                    deq_abs,
                );
            }
        }
    }

    #[test]
    fn lanes_and_slots_keep_distinct_sentinels() {
        let Some(ctx) = require_device() else { return };
        let (_cfg, reference) = mha(2, 2);
        let engine = RecurloopCuda::open(&ctx, &reference, WeightPrecision::Bf16, BUDGET).unwrap();
        let mut cache = engine
            .try_cache(DecodeMode::FullPrefixParallelKv, 8)
            .unwrap();
        let width = cache.kv_width().unwrap();
        for lane in 0..cache.lanes() {
            for slot in 0..cache.slots() {
                for pos in 0..4 {
                    let mark = (lane * 1_000 + slot * 10 + pos) as f32 + 0.25;
                    engine
                        .write_k(&mut cache, lane, slot, pos, &vec![mark; width])
                        .unwrap();
                }
            }
        }
        for lane in 0..cache.lanes() {
            for slot in 0..cache.slots() {
                for pos in 0..4 {
                    let mark = (lane * 1_000 + slot * 10 + pos) as f32 + 0.25;
                    let got = engine.read_k(&cache, lane, slot, pos).unwrap();
                    assert!(
                        got.iter().all(|&value| value == mark),
                        "lane {lane} slot {slot} pos {pos}"
                    );
                }
            }
        }
        let before = engine.read_k(&cache, 0, 0, 0).unwrap();
        engine.scale_k(&mut cache, 1, 0, 0, 0.0).unwrap();
        assert_eq!(engine.read_k(&cache, 0, 0, 0).unwrap(), before);
        assert!(
            engine
                .read_k(&cache, 1, 0, 0)
                .unwrap()
                .iter()
                .all(|&value| value == 0.0)
        );
        let lanes = cache.lanes();
        let slots = cache.slots();
        let capacity = cache.capacity();
        assert!(engine.scale_k(&mut cache, lanes, 0, 0, 1.0).is_err());
        assert!(engine.scale_k(&mut cache, 0, slots, 0, 1.0).is_err());
        assert!(engine.read_k(&cache, 0, 0, capacity).is_err());
    }

    #[test]
    fn eos_masks_feedback_and_keeps_attention() {
        let Some(ctx) = require_device() else { return };
        let (_cfg, reference) = mha(2, 2);
        let engine = RecurloopCuda::open(&ctx, &reference, WeightPrecision::Bf16, BUDGET).unwrap();
        let mut cache = engine
            .try_cache(DecodeMode::FullPrefixParallelKv, 16)
            .unwrap();
        engine.prefill(&mut cache, &[4, 1]).unwrap();
        let fork = engine.fork(&cache).unwrap();
        let clean = engine.decode_one(&mut cache, 5).unwrap();
        let mut masked = engine.fork(&fork).unwrap();
        let width = masked.hidden;
        let lanes = masked.lanes();
        let cursor = masked.cursor();
        for lane in 0..lanes {
            for pos in 0..cursor {
                engine
                    .write_hidden(&mut masked, lane, pos, &vec![50.0; width])
                    .unwrap();
            }
        }
        let ignored = engine.decode_one(&mut masked, 5).unwrap();
        assert_eq!(clean.logits, ignored.logits);
        assert_eq!(clean.hidden, ignored.hidden);
        let mut attended = fork;
        for lane in 0..attended.lanes() {
            for slot in 0..attended.slots() {
                engine.scale_k(&mut attended, lane, slot, 0, 0.0).unwrap();
            }
        }
        let changed = engine.decode_one(&mut attended, 5).unwrap();
        let (abs, _rel, _cos) = drift(&clean.logits, &changed.logits);
        eprintln!("recurloop gpu eos-attention max_abs={abs:.8e} max_rel=0 cosine=0");
        assert!(abs > 1.0e-5, "scaling keys left logits unchanged");
    }

    #[test]
    fn fork_restore_reset_and_initial_state() {
        let Some(ctx) = require_device() else { return };
        let (cfg, reference) = mha(2, 1);
        let mut engine =
            RecurloopCuda::open(&ctx, &reference, WeightPrecision::Bf16, BUDGET).unwrap();
        let mut cache = engine
            .try_cache(DecodeMode::FullPrefixParallelKv, 16)
            .unwrap();
        engine.prefill(&mut cache, &[3, 4]).unwrap();
        let snapshot = engine.fork(&cache).unwrap();
        let mut branch = engine.fork(&cache).unwrap();
        let left = engine.decode_one(&mut cache, 5).unwrap();
        let right = engine.decode_one(&mut branch, 6).unwrap();
        assert_eq!(cache.cursor(), 3);
        assert_eq!(branch.cursor(), 3);
        assert_ne!(cache.tokens().last(), branch.tokens().last());
        assert_ne!(left.logits, right.logits);
        let fresh = run_gpu(&engine, DecodeMode::FullPrefixParallelKv, &[3, 4, 5], &[]);
        report(
            "fork-left",
            &left.logits,
            &fresh[2].logits,
            0.999_99,
            1.0e-4,
        );

        let width = cfg.passes * cfg.max_position_embeddings * cfg.hidden_size;
        let mut replacement = vec![0.0_f32; width];
        for (i, value) in replacement.iter_mut().enumerate() {
            *value = if i % 2 == 0 { 0.2 } else { -0.15 };
        }
        let kept = engine.read_k(&cache, 0, 0, 0).unwrap();
        let cursor = cache.cursor();
        assert!(engine.set_initial_state(&mut cache, &replacement).is_err());
        assert_eq!(cache.cursor(), cursor);
        assert_eq!(engine.read_k(&cache, 0, 0, 0).unwrap(), kept);

        engine.reset(&mut cache).unwrap();
        assert_eq!(cache.cursor(), 0);
        assert_eq!(cache.tokens(), []);
        let key_before = engine.cache_key(DecodeMode::FullPrefixParallelKv, 16);
        assert!(engine.set_initial_state(&mut cache, &replacement).is_err());
        assert_eq!(
            engine.cache_key(DecodeMode::FullPrefixParallelKv, 16),
            key_before
        );
        assert_eq!(cache.cursor(), 0);
        engine.restore(&mut cache, &snapshot).unwrap();
        assert_eq!(cache.cursor(), snapshot.cursor());
        assert_eq!(cache.tokens(), snapshot.tokens());
        assert_eq!(
            engine.read_k(&cache, 0, 0, 0).unwrap(),
            engine.read_k(&snapshot, 0, 0, 0).unwrap()
        );

        engine.reset(&mut cache).unwrap();
        let replay = engine.prefill(&mut cache, &[3, 4, 5]).unwrap();
        report(
            "reset-replay",
            &replay[2].logits,
            &fresh[2].logits,
            0.999_99,
            1.0e-4,
        );
    }

    #[test]
    fn vram_and_capacity_refusal_allocate_nothing() {
        let Some(ctx) = require_device() else { return };
        let (cfg, reference) = mha(2, 8);
        let before = ctx.live_allocations();
        let err = RecurloopCuda::open(&ctx, &reference, WeightPrecision::Bf16, 1).unwrap_err();
        assert!(matches!(err, RecurloopError::Vram { .. }));
        assert_eq!(ctx.live_allocations(), before);
        let fixed = fixed_bytes(&cfg, WeightPrecision::Q8_0).unwrap();
        let engine = RecurloopCuda::open(&ctx, &reference, WeightPrecision::Q8_0, fixed).unwrap();
        let held = ctx.live_allocations();
        let err = engine
            .try_cache(DecodeMode::Cached, cfg.max_position_embeddings + 1)
            .unwrap_err();
        assert!(matches!(err, RecurloopError::Capacity { .. }));
        assert_eq!(ctx.live_allocations(), held);
        let err = engine
            .try_cache(DecodeMode::FullPrefixParallelKv, 8)
            .unwrap_err();
        assert!(matches!(err, RecurloopError::Vram { .. }), "{err:?}");
        assert_eq!(ctx.live_allocations(), held);
        let wide = RecurloopCuda::open(&ctx, &reference, WeightPrecision::Bf16, BUDGET).unwrap();
        let mut cache = wide.try_cache(DecodeMode::Cached, 1).unwrap();
        wide.decode_one(&mut cache, 3).unwrap();
        assert!(wide.decode_one(&mut cache, 4).is_err());
        assert_eq!(cache.cursor(), 1);
    }

    fn seeded(seed: u64, eos: u32) -> (RecurloopConfig, RecurloopReference) {
        let cfg = RecurloopConfig::try_new(&RecurloopParams {
            vocab_size: 32,
            hidden_size: 32,
            mlp_size: Some(64),
            stage_depth: 1,
            num_heads: 1,
            num_kv_heads: 1,
            head_dim: Some(32),
            max_position_embeddings: 8,
            core_iterations: 1,
            passes: 1,
            norm_eps: None,
            hc_norm_eps: None,
            feedback_alpha: None,
            eos_token_id: Some(eos),
            tie_word_embeddings: true,
        })
        .unwrap();
        let reference = RecurloopReference::synthetic(&cfg, seed).unwrap();
        (cfg, reference)
    }

    fn replacement_bank(cfg: &RecurloopConfig) -> Vec<f32> {
        let width = cfg.passes * cfg.max_position_embeddings * cfg.hidden_size;
        (0..width)
            .map(|i| if i % 2 == 0 { 0.2 } else { -0.15 })
            .collect()
    }

    #[test]
    fn kv_element_index_does_not_wrap_at_2_pow_32() {
        let slots = 16_777_216_u64;
        let capacity = 8_u64;
        let width = 32_u64;
        let lane0 = kv_element_index(0, 0, 0, 0, slots, capacity, width).unwrap();
        let lane1 = kv_element_index(1, 0, 0, 0, slots, capacity, width).unwrap();
        assert_eq!(lane0, 0);
        assert_eq!(lane1, 1_u64 << 32);
        assert_eq!(lane1 as u32, 0);
        assert_ne!(lane1, u64::from(lane1 as u32));
        assert!(kv_element_index(u64::MAX, 0, 0, 0, 2, 1, 1).is_err());
        assert!(kv_span_elems(u64::MAX, 2, 1, 1).is_err());
        let elems = kv_span_elems(2, slots, capacity, width).unwrap();
        assert_eq!(elems, lane1 * 2);
    }

    #[test]
    fn cross_checkpoint_restore_and_decode_are_refused() {
        let Some(ctx) = require_device() else { return };
        let (_cfg, left_ref) = seeded(42, 1);
        let (_cfg, right_ref) = seeded(43, 1);
        let left = RecurloopCuda::open(&ctx, &left_ref, WeightPrecision::Bf16, BUDGET).unwrap();
        let right = RecurloopCuda::open(&ctx, &right_ref, WeightPrecision::Bf16, BUDGET).unwrap();
        assert_ne!(
            left.cache_key(DecodeMode::Cached, 4),
            right.cache_key(DecodeMode::Cached, 4)
        );
        let mut src = left.try_cache(DecodeMode::Cached, 4).unwrap();
        left.prefill(&mut src, &[3]).unwrap();
        let snap = left.fork(&src).unwrap();
        let mut fresh = right.try_cache(DecodeMode::Cached, 4).unwrap();
        let allocs = ctx.live_allocations();
        let zeros = right.read_k(&fresh, 0, 0, 0).unwrap();
        assert!(right.restore(&mut fresh, &snap).is_err());
        assert_eq!(fresh.cursor(), 0);
        assert_eq!(right.read_k(&fresh, 0, 0, 0).unwrap(), zeros);
        assert_eq!(ctx.live_allocations(), allocs);
        let cursor = src.cursor();
        assert!(right.decode_one(&mut src, 4).is_err());
        assert!(right.prefill(&mut src, &[4]).is_err());
        assert!(right.fork(&src).is_err());
        assert_eq!(src.cursor(), cursor);
        let mut own = right.try_cache(DecodeMode::Cached, 4).unwrap();
        right.prefill(&mut own, &[3]).unwrap();
        assert!(right.decode_one(&mut own, 4).is_ok());
    }

    #[test]
    fn q8_refuses_a_bf16_cache() {
        let Some(ctx) = require_device() else { return };
        let (_cfg, reference) = seeded(42, 1);
        let bf16 = RecurloopCuda::open(&ctx, &reference, WeightPrecision::Bf16, BUDGET).unwrap();
        let q8 = RecurloopCuda::open(&ctx, &reference, WeightPrecision::Q8_0, BUDGET).unwrap();
        assert_ne!(
            bf16.cache_key(DecodeMode::Cached, 4),
            q8.cache_key(DecodeMode::Cached, 4)
        );
        let mut src = bf16.try_cache(DecodeMode::Cached, 4).unwrap();
        bf16.prefill(&mut src, &[3]).unwrap();
        let cursor = src.cursor();
        assert!(q8.prefill(&mut src, &[4]).is_err());
        assert!(q8.decode_one(&mut src, 4).is_err());
        assert!(q8.fork(&src).is_err());
        assert_eq!(src.cursor(), cursor);
        let mut fresh = q8.try_cache(DecodeMode::Cached, 4).unwrap();
        let zeros = q8.read_k(&fresh, 0, 0, 0).unwrap();
        assert!(q8.restore(&mut fresh, &src).is_err());
        assert_eq!(fresh.cursor(), 0);
        assert_eq!(q8.read_k(&fresh, 0, 0, 0).unwrap(), zeros);
    }

    #[test]
    fn live_cursor_blocks_bank_replacement_on_every_cache() {
        let Some(ctx) = require_device() else { return };
        let (cfg, reference) = seeded(42, 1);
        let mut engine =
            RecurloopCuda::open(&ctx, &reference, WeightPrecision::Bf16, BUDGET).unwrap();
        let mut live = engine.try_cache(DecodeMode::Cached, 4).unwrap();
        let mut empty = engine.try_cache(DecodeMode::Cached, 4).unwrap();
        engine.decode_one(&mut live, 3).unwrap();
        let key = engine.cache_key(DecodeMode::Cached, 4);
        let kept = engine.read_k(&live, 0, 0, 0).unwrap();
        let cursor = live.cursor();
        assert!(
            engine
                .set_initial_state(&mut empty, &replacement_bank(&cfg))
                .is_err()
        );
        assert_eq!(engine.cache_key(DecodeMode::Cached, 4), key);
        assert_eq!(live.cursor(), cursor);
        assert_eq!(empty.cursor(), 0);
        assert_eq!(engine.read_k(&live, 0, 0, 0).unwrap(), kept);
        let gpu = engine.decode_one(&mut live, 4).unwrap();
        let mut replay = engine.try_cache(DecodeMode::Cached, 4).unwrap();
        engine.decode_one(&mut replay, 3).unwrap();
        let second = engine.decode_one(&mut replay, 4).unwrap();
        assert_eq!(gpu.logits, second.logits);
        assert_eq!(gpu.hidden, second.hidden);
    }

    #[test]
    fn old_bank_snapshot_does_not_restore_into_a_fresh_cache() {
        let Some(ctx) = require_device() else { return };
        let (cfg, reference) = seeded(42, 1);
        let mut engine =
            RecurloopCuda::open(&ctx, &reference, WeightPrecision::Bf16, BUDGET).unwrap();
        let mut cache = engine.try_cache(DecodeMode::Cached, 4).unwrap();
        engine.prefill(&mut cache, &[3]).unwrap();
        let shot = engine.capture(&cache).unwrap();
        assert_eq!(shot.cursor(), 1);
        engine.reset(&mut cache).unwrap();
        let replacement = replacement_bank(&cfg);
        engine.set_initial_state(&mut cache, &replacement).unwrap();
        let mut cpu = reference.clone();
        let mut arena = KvArena::try_new(&cfg, DecodeMode::Cached, 4).unwrap();
        cpu.set_initial_state(&mut arena, &replacement).unwrap();
        let fresh_engine = RecurloopCuda::open(&ctx, &cpu, WeightPrecision::Bf16, BUDGET).unwrap();
        assert_eq!(
            engine.cache_key(DecodeMode::Cached, 4),
            fresh_engine.cache_key(DecodeMode::Cached, 4)
        );
        let mut fresh = engine.try_cache(DecodeMode::Cached, 4).unwrap();
        let zeros = engine.read_k(&fresh, 0, 0, 0).unwrap();
        let allocs = ctx.live_allocations();
        assert!(engine.restore_snapshot(&mut fresh, &shot).is_err());
        assert_eq!(fresh.cursor(), 0);
        assert_eq!(fresh.tokens(), []);
        assert_eq!(engine.read_k(&fresh, 0, 0, 0).unwrap(), zeros);
        assert_eq!(ctx.live_allocations(), allocs);
    }

    #[test]
    fn exact_fit_budget_counts_every_cache_and_fork() {
        let Some(ctx) = require_device() else { return };
        let (cfg, reference) = seeded(42, 1);
        let fixed = fixed_bytes(&cfg, WeightPrecision::Bf16).unwrap();
        let cache = cache_bytes(&cfg, DecodeMode::Cached, 4).unwrap();
        let budget = fixed + cache;
        let engine = RecurloopCuda::open(&ctx, &reference, WeightPrecision::Bf16, budget).unwrap();
        let before = ctx.live_allocations();
        let first = engine.try_cache(DecodeMode::Cached, 4).unwrap();
        let held = ctx.live_allocations();
        assert!(held > before);
        let err = engine.fork(&first).unwrap_err();
        assert!(matches!(err, RecurloopError::Vram { .. }), "{err:?}");
        assert_eq!(ctx.live_allocations(), held);
        let err = engine.try_cache(DecodeMode::Cached, 4).unwrap_err();
        assert!(matches!(err, RecurloopError::Vram { .. }), "{err:?}");
        assert_eq!(ctx.live_allocations(), held);
        drop(first);
        let again = engine.try_cache(DecodeMode::Cached, 4).unwrap();
        assert!(ctx.live_allocations() > before);
        drop(again);
    }

    #[test]
    fn large_finite_initial_state_matches_the_reference() {
        let Some(ctx) = require_device() else { return };
        let (cfg, mut reference) = seeded(42, 1);
        let mut bank = reference.initial_state().to_vec();
        for (i, value) in bank.iter_mut().enumerate() {
            *value = if i % 2 == 0 { 1.0e20 } else { -1.0e20 };
        }
        let mut arena = KvArena::try_new(&cfg, DecodeMode::Cached, 4).unwrap();
        reference.set_initial_state(&mut arena, &bank).unwrap();
        let engine = RecurloopCuda::open(&ctx, &reference, WeightPrecision::Bf16, BUDGET).unwrap();
        let mut cache = engine.try_cache(DecodeMode::Cached, 4).unwrap();
        let step = engine.decode_one(&mut cache, 3).unwrap();
        let cpu = run_cpu(&reference, DecodeMode::Cached, &[3], &[]);
        assert!(step.logits.iter().any(|value| *value != 0.0));
        assert!(cpu[0].logits.iter().any(|value| value.abs() > 0.1));
        report("large-init", &step.logits, &cpu[0].logits, 0.999_98, 1.0e-2);
    }

    #[test]
    fn admission_refuses_u32_launch_counts_before_allocation() {
        let two32 = 1_u64 << 32;
        // One lane, width 2, capacity 1, 2^32 slots: the span and byte sizing
        // pass, but `slots` cannot reach a launch.
        assert_eq!(kv_span_elems(1, two32, 1, 2).unwrap(), 2 * two32);
        let err = admit_layout(1, two32, 1, 2, 32).unwrap_err();
        assert!(
            matches!(
                err,
                RecurloopError::Overflow {
                    what: "slots per lane"
                }
            ),
            "{err:?}"
        );
        for (lanes, slots, capacity, width, hidden) in [
            (two32, 1, 1, 1, 1),
            (1, 1, two32, 1, 1),
            (1, 1, 1, two32, 1),
            (1, 1, 1, 1, two32),
        ] {
            let err = admit_layout(lanes, slots, capacity, width, hidden).unwrap_err();
            assert!(matches!(err, RecurloopError::Overflow { .. }), "{err:?}");
        }
        // The hidden gather flattens in 32 bits: 2^32 elements fit, one more row does not.
        let edge = admit_layout(1, 1, 1 << 16, 1, 1 << 16).unwrap();
        assert_eq!(edge.hidden as u64, two32);
        let err = admit_layout(2, 1, 1 << 16, 1, 1 << 16).unwrap_err();
        assert!(
            matches!(
                err,
                RecurloopError::Overflow {
                    what: "hidden storage"
                }
            ),
            "{err:?}"
        );
        // A KV bank of 2^32 or more elements is admitted, and its clear plan
        // covers every element with 64-bit offsets.
        let wide = admit_layout(1, u64::from(u32::MAX), 1, 2, 1).unwrap();
        assert_eq!(wide.kv as u64, 2 * (two32 - 1));
        for len in [
            0,
            1,
            u64::from(FILL_CHUNK),
            two32,
            two32 + 5,
            wide.kv as u64,
        ] {
            let mut next = 0_u64;
            for (off, n) in fill_chunks(len) {
                assert_eq!(off, next);
                assert!((1..=FILL_CHUNK).contains(&n));
                let (lo, hi) = split_u64(off);
                assert_eq!((u64::from(hi) << 32) | u64::from(lo), off);
                next += u64::from(n);
            }
            assert_eq!(next, len);
        }
        let tail: Vec<_> = fill_chunks(two32 + 5).collect();
        assert_eq!(tail.len(), 5);
        assert_eq!(tail[4], (two32, 5));
        assert_eq!(split_u64(two32), (0, 1));
    }

    #[test]
    fn a_same_key_cache_from_another_engine_is_refused() {
        let Some(ctx) = require_device() else { return };
        let (cfg, reference) = seeded(42, 1);
        let owner = RecurloopCuda::open(&ctx, &reference, WeightPrecision::Bf16, BUDGET).unwrap();
        let mut other =
            RecurloopCuda::open(&ctx, &reference, WeightPrecision::Bf16, BUDGET).unwrap();
        let key = owner.cache_key(DecodeMode::Cached, 4);
        assert_eq!(other.cache_key(DecodeMode::Cached, 4), key);
        let mut live = owner.try_cache(DecodeMode::Cached, 4).unwrap();
        owner.decode_one(&mut live, 3).unwrap();
        let mut empty = owner.try_cache(DecodeMode::Cached, 4).unwrap();
        let kept = owner.read_k(&live, 0, 0, 0).unwrap();
        let zeros = owner.read_k(&empty, 0, 0, 0).unwrap();
        let shot = owner.capture(&live).unwrap();
        let allocs = ctx.live_allocations();
        // Bank replacement through a foreign empty cache: the other engine has
        // no live cursor of its own, yet the owner's prefix must stay valid.
        assert!(
            other
                .set_initial_state(&mut empty, &replacement_bank(&cfg))
                .is_err()
        );
        assert_eq!(other.cache_key(DecodeMode::Cached, 4), key);
        assert!(other.decode_one(&mut live, 4).is_err());
        assert!(other.decode_one(&mut empty, 3).is_err());
        assert!(other.prefill(&mut empty, &[3]).is_err());
        assert!(other.fork(&live).is_err());
        assert!(other.capture(&live).is_err());
        assert!(other.reset(&mut live).is_err());
        assert!(other.read_k(&live, 0, 0, 0).is_err());
        assert!(other.write_k(&mut empty, 0, 0, 0, &kept).is_err());
        assert!(other.scale_k(&mut live, 0, 0, 0, 2.0).is_err());
        assert!(other.read_hidden(&live, 0, 0).is_err());
        assert!(other.restore_snapshot(&mut empty, &shot).is_err());
        assert!(other.restore(&mut empty, &live).is_err());
        assert_eq!(ctx.live_allocations(), allocs);
        let mut mine = other.try_cache(DecodeMode::Cached, 4).unwrap();
        let mine_zeros = other.read_k(&mine, 0, 0, 0).unwrap();
        assert!(other.restore(&mut mine, &live).is_err());
        assert_eq!(mine.cursor(), 0);
        assert_eq!(other.read_k(&mine, 0, 0, 0).unwrap(), mine_zeros);
        assert_eq!(live.cursor(), 1);
        assert_eq!(empty.cursor(), 0);
        assert_eq!(empty.tokens(), []);
        assert_eq!(owner.read_k(&live, 0, 0, 0).unwrap(), kept);
        assert_eq!(owner.read_k(&empty, 0, 0, 0).unwrap(), zeros);
        // A host snapshot with the same key still moves into an owned cache.
        other.restore_snapshot(&mut mine, &shot).unwrap();
        assert_eq!(mine.cursor(), 1);
        let moved = other.decode_one(&mut mine, 4).unwrap();
        let stayed = owner.decode_one(&mut live, 4).unwrap();
        assert_eq!(moved.logits, stayed.logits);
        assert_eq!(moved.hidden, stayed.hidden);
        // The owner's empty cache is still its own to rebind once its cursors clear.
        owner.decode_one(&mut empty, 3).unwrap();
        assert_eq!(empty.cursor(), 1);
    }

    #[test]
    fn norms_keep_epsilon_on_constant_large_rows() {
        let Some(ctx) = require_device() else { return };
        let fns = bind(&ctx).unwrap();
        let stream = ctx.stream().unwrap();
        let near = 1.0e21_f32;
        let next = f32::from_bits(near.to_bits() + 1);
        let rows: [f32; 10] = [
            near, near, -near, -near, 3.0e38, 3.0e38, near, next, 1.0, 2.0,
        ];
        let batch = 5_u32;
        let eps = 1.0e-6_f32;
        let x = DeviceSlice::upload(&ctx, &rows).unwrap();
        let w = DeviceSlice::upload(&ctx, &[1.0_f32, 1.0]).unwrap();
        let b = DeviceSlice::upload(&ctx, &[0.125_f32, -0.25]).unwrap();
        let y = DeviceSlice::<f32>::scratch(&ctx, rows.len()).unwrap();
        let layernorm = |x: &DeviceSlice<f32>, y: &DeviceSlice<f32>, batch: u32, eps: f32| {
            launch(
                &fns[LAYERNORM],
                &stream,
                one_thread(batch, 1),
                &[
                    x.arg(),
                    w.arg(),
                    b.arg(),
                    y.arg(),
                    Arg::U32(2),
                    Arg::U32(batch),
                    Arg::U32(0),
                    Arg::U32(0),
                    Arg::U32(0),
                    Arg::U32(0),
                    Arg::F32(eps),
                ],
            )
            .unwrap();
            y.read_on(&stream).unwrap()
        };
        let out = layernorm(&x, &y, batch, eps);
        eprintln!("recurloop gpu layernorm rows {out:?}");
        assert!(out.iter().all(|value| value.is_finite()), "{out:?}");
        for row in 0..3 {
            assert_eq!(out[2 * row], 0.125, "row {row}: {out:?}");
            assert_eq!(out[2 * row + 1], -0.25, "row {row}: {out:?}");
        }
        // Near-constant: one ULP apart at 1e21, so the deviation dwarfs sqrt(eps).
        let half_gap = (f64::from(next) - f64::from(near)) / 2.0;
        let expect = half_gap / (half_gap * half_gap + f64::from(eps)).sqrt();
        assert!(
            (f64::from(out[6]) - (0.125 - expect)).abs() < 1.0e-6,
            "{out:?}"
        );
        assert!(
            (f64::from(out[7]) - (-0.25 + expect)).abs() < 1.0e-6,
            "{out:?}"
        );
        let small = 0.5 / (0.25 + f64::from(eps)).sqrt();
        assert!(
            (f64::from(out[8]) - (0.125 - small)).abs() < 1.0e-6,
            "{out:?}"
        );
        assert!(
            (f64::from(out[9]) - (-0.25 + small)).abs() < 1.0e-6,
            "{out:?}"
        );
        // Epsilon dominates a one-ULP gap at magnitude 4.
        let four = 4.0_f32;
        let four_next = f32::from_bits(four.to_bits() + 1);
        let gap = DeviceSlice::upload(&ctx, &[four, four_next]).unwrap();
        let gap_out = DeviceSlice::<f32>::scratch(&ctx, 2).unwrap();
        let got = layernorm(&gap, &gap_out, 1, eps);
        let half = (f64::from(four_next) - f64::from(four)) / 2.0;
        let scaled = half / (half * half + f64::from(eps)).sqrt();
        assert!(scaled < 1.0e-3, "{scaled}");
        assert!(
            (f64::from(got[0]) - (0.125 - scaled)).abs() < 1.0e-6,
            "{got:?} {scaled}"
        );
        assert!(
            (f64::from(got[1]) - (-0.25 + scaled)).abs() < 1.0e-6,
            "{got:?} {scaled}"
        );
        // A constant row whose length is not a power of two.
        let three = DeviceSlice::upload(&ctx, &[near, near, near]).unwrap();
        let w3 = DeviceSlice::upload(&ctx, &[1.0_f32, 1.0, 1.0]).unwrap();
        let b3 = DeviceSlice::upload(&ctx, &[0.125_f32, -0.25, 0.5]).unwrap();
        let three_out = DeviceSlice::<f32>::scratch(&ctx, 3).unwrap();
        launch(
            &fns[LAYERNORM],
            &stream,
            one_thread(1, 1),
            &[
                three.arg(),
                w3.arg(),
                b3.arg(),
                three_out.arg(),
                Arg::U32(3),
                Arg::U32(1),
                Arg::U32(0),
                Arg::U32(0),
                Arg::U32(0),
                Arg::U32(0),
                Arg::F32(eps),
            ],
        )
        .unwrap();
        assert_eq!(three_out.read_on(&stream).unwrap(), [0.125, -0.25, 0.5]);
        // A subnormal epsilon on a constant row at 3e38 still returns the bias.
        let top = DeviceSlice::upload(&ctx, &[3.0e38_f32, 3.0e38]).unwrap();
        let top_out = DeviceSlice::<f32>::scratch(&ctx, 2).unwrap();
        let tiny = layernorm(&top, &top_out, 1, f32::from_bits(1));
        assert_eq!(tiny, [0.125, -0.25]);
        // RMS forms on the same constant rows: finite, unit-scale, eps kept.
        let pair = DeviceSlice::upload(&ctx, &[near, near]).unwrap();
        let rms_out = DeviceSlice::<f32>::scratch(&ctx, 2).unwrap();
        launch(
            &fns[RMSNORM],
            &stream,
            one_thread(1, 1),
            &[
                pair.arg(),
                w.arg(),
                rms_out.arg(),
                Arg::U32(2),
                Arg::U32(1),
                Arg::U32(0),
                Arg::U32(0),
                Arg::U32(0),
                Arg::U32(0),
                Arg::F32(0.5),
                Arg::F32(eps),
            ],
        )
        .unwrap();
        let rms = rms_out.read_on(&stream).unwrap();
        assert!(
            rms.iter().all(|value| (value - 1.0).abs() < 1.0e-6),
            "{rms:?}"
        );
        let scalar_in = DeviceSlice::upload(&ctx, &[near, near, 0.0, 0.0]).unwrap();
        let scalar_out = DeviceSlice::<f32>::scratch(&ctx, 2).unwrap();
        launch(
            &fns[RMS_SCALAR],
            &stream,
            one_thread(2, 1),
            &[
                scalar_in.arg(),
                scalar_out.arg(),
                Arg::U32(2),
                Arg::U32(2),
                Arg::U32(0),
                Arg::U32(0),
                Arg::F32(0.5),
                Arg::F32(eps),
            ],
        )
        .unwrap();
        let scalar = scalar_out.read_on(&stream).unwrap();
        assert!(((scalar[0] / near) - 1.0).abs() < 1.0e-6, "{scalar:?}");
        assert!(
            ((scalar[1] / eps.sqrt()) - 1.0).abs() < 1.0e-6,
            "{scalar:?}"
        );
        let head = DeviceSlice::upload(&ctx, &[near, near]).unwrap();
        launch(
            &fns[HEAD_RMS],
            &stream,
            one_thread(1, 1),
            &[
                head.arg(),
                Arg::U32(1),
                Arg::U32(2),
                Arg::U32(1),
                Arg::U32(0),
                Arg::F32(f32::EPSILON),
            ],
        )
        .unwrap();
        let head = head.read_on(&stream).unwrap();
        assert!(
            head.iter().all(|value| (value - 1.0).abs() < 1.0e-6),
            "{head:?}"
        );
    }

    fn ln_launch(ctx: &Context, rows: &[f32], weight: &[f32], bias: &[f32], eps: f32) -> Vec<f32> {
        let fns = bind(ctx).unwrap();
        let stream = ctx.stream().unwrap();
        let n = weight.len();
        let batch = u32::try_from(rows.len() / n).unwrap();
        let x = DeviceSlice::upload(ctx, rows).unwrap();
        let w = DeviceSlice::upload(ctx, weight).unwrap();
        let b = DeviceSlice::upload(ctx, bias).unwrap();
        let y = DeviceSlice::<f32>::scratch(ctx, rows.len()).unwrap();
        launch(
            &fns[LAYERNORM],
            &stream,
            one_thread(batch, 1),
            &[
                x.arg(),
                w.arg(),
                b.arg(),
                y.arg(),
                Arg::U32(u32::try_from(n).unwrap()),
                Arg::U32(batch),
                Arg::U32(0),
                Arg::U32(0),
                Arg::U32(0),
                Arg::U32(0),
                Arg::F32(eps),
            ],
        )
        .unwrap();
        y.read_on(&stream).unwrap()
    }

    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|value| value.to_bits()).collect()
    }

    #[test]
    fn layernorm_matches_the_f64_reference_on_extreme_rows() {
        let Some(ctx) = require_device() else { return };
        let near = 1.0e21_f32;
        let rows: [[f32; 2]; 8] = [
            [f32::from_bits(0x6258_d717), f32::from_bits(0x6258_d718)],
            [f32::MAX, -f32::MAX],
            [near, near],
            [-near, -near],
            [3.0e38, 3.0e38],
            [near, f32::from_bits(near.to_bits() + 1)],
            [-f32::MAX, -f32::MAX],
            [f32::MIN_POSITIVE, -f32::from_bits(1)],
        ];
        let eps = 1.0e-6_f32;
        let weight = [1.0_f32, 1.0];
        let bias = [0.125_f32, -0.25];
        let flat: Vec<f32> = rows.iter().flatten().copied().collect();
        let out = ln_launch(&ctx, &flat, &weight, &bias, eps);
        eprintln!("recurloop gpu layernorm extreme rows {out:?}");
        // One ULP apart near 1e21: an f32 rescale would round both to 1.0
        // and return the bias.
        assert_eq!(out[0..2], [-0.875, 0.75], "{out:?}");
        assert_eq!(out[2..4], [1.125, -1.25], "{out:?}");
        for row in 2..5 {
            assert_eq!(out[2 * row..2 * row + 2], bias, "row {row}: {out:?}");
        }
        assert_eq!(out[12..14], bias, "{out:?}");
        for (row, values) in rows.iter().enumerate() {
            let expect = num::layer_norm(values, &weight, &bias, eps);
            assert_eq!(
                bits(&out[2 * row..2 * row + 2]),
                bits(&expect),
                "row {row}: {out:?} {expect:?}"
            );
        }
        // Mixed magnitudes, a width that is not a power of two, and real
        // weights stay bit-identical to the host reference.
        let weight7 = [0.5_f32, -2.0, 3.25, 1.0e-3, -7.5, 1.0, 0.0];
        let bias7 = [0.0_f32, 1.0, -1.0, 1.0e3, 0.5, -0.125, 2.0];
        let wide: [f32; 14] = [
            1.0e21, -3.0e-7, 4.5, 1.0e21, -2.0e30, 7.0, 0.0, 3.0e38, -3.0e38, 1.0, -1.0, 1.0e-30,
            6.0, -6.0,
        ];
        let got = ln_launch(&ctx, &wide, &weight7, &bias7, eps);
        for row in 0..2 {
            let expect = num::layer_norm(&wide[7 * row..7 * row + 7], &weight7, &bias7, eps);
            assert_eq!(
                bits(&got[7 * row..7 * row + 7]),
                bits(&expect),
                "row {row}: {got:?} {expect:?}"
            );
        }
    }

    fn tiny_cfg(passes: usize) -> RecurloopConfig {
        RecurloopConfig::try_new(&RecurloopParams {
            vocab_size: 8,
            hidden_size: 2,
            mlp_size: Some(2),
            stage_depth: 1,
            num_heads: 1,
            num_kv_heads: 1,
            head_dim: Some(2),
            max_position_embeddings: 1,
            core_iterations: 1,
            passes,
            norm_eps: None,
            hc_norm_eps: None,
            feedback_alpha: None,
            eos_token_id: Some(1),
            tie_word_embeddings: true,
        })
        .unwrap()
    }

    fn bank_of(cfg: &RecurloopConfig, policy: DecodeMode, capacity: usize) -> u64 {
        let kv = (cfg.num_kv_heads * cfg.head_dim) as u64;
        admit_layout(
            cfg.kv_lanes(policy) as u64,
            cfg.slots_per_lane().unwrap() as u64,
            capacity as u64,
            kv,
            cfg.hidden_size as u64,
        )
        .unwrap()
        .bank()
    }

    #[test]
    fn grid_admission_puts_lanes_on_grid_y() {
        // CUDA's limits on every device since compute capability 3.0.
        let limits = [i32::MAX as u32, 65_535, 65_535];
        let full = DecodeMode::FullPrefixParallelKv;
        let over = tiny_cfg(65_536);
        let extent = launch_extent(&over, 65_536, bank_of(&over, full, 1)).unwrap();
        assert_eq!(extent, [65_536, 65_536, 1]);
        let err = admit_grid(extent, limits).unwrap_err();
        assert!(
            matches!(
                err,
                RecurloopError::Overflow {
                    what: "launch grid y"
                }
            ),
            "{err:?}"
        );
        let edge = tiny_cfg(65_535);
        let extent = launch_extent(&edge, 65_535, bank_of(&edge, full, 1)).unwrap();
        assert_eq!(extent, [65_535, 65_535, 1]);
        admit_grid(extent, limits).unwrap();
        // A cached cache of the over-wide model has one lane.
        let extent = launch_extent(&over, 1, bank_of(&over, DecodeMode::Cached, 1)).unwrap();
        assert_eq!(extent[1], 1);
        admit_grid(extent, limits).unwrap();
        for (need, what) in [
            ([u64::from(u32::MAX), 1, 1], "launch grid x"),
            ([1, 1, 65_536], "launch grid z"),
        ] {
            let err = admit_grid(need, limits).unwrap_err();
            assert!(
                matches!(err, RecurloopError::Overflow { what: got } if got == what),
                "{err:?}"
            );
        }
        // Wide rows put their flattened span blocks on grid x.
        let (wide, _) = gqa();
        assert_eq!(launch_extent(&wide, 2, 0).unwrap(), [512, 2, 1]);
        assert_eq!(launch_extent(&wide, 1_000, 0).unwrap(), [4_000, 1_000, 1]);
    }

    #[test]
    fn full_prefix_lanes_past_grid_y_are_refused_before_allocation() {
        let Some(ctx) = require_device() else { return };
        let grid_y = ctx.attribute(6).unwrap();
        eprintln!("recurloop gpu max grid y {grid_y}");
        let full = DecodeMode::FullPrefixParallelKv;
        let over = tiny_cfg(65_536);
        let reference = RecurloopReference::synthetic(&over, 7).unwrap();
        let engine = RecurloopCuda::open(&ctx, &reference, WeightPrecision::Bf16, BUDGET).unwrap();
        let before = ctx.live_allocations();
        let err = engine.try_cache(full, 1).unwrap_err();
        assert!(
            matches!(
                err,
                RecurloopError::Overflow {
                    what: "launch grid y"
                }
            ),
            "{err:?}"
        );
        assert_eq!(ctx.live_allocations(), before);
        // The same engine still serves a one-lane cached cache.
        let mut cached = engine.try_cache(DecodeMode::Cached, 1).unwrap();
        engine.decode_one(&mut cached, 3).unwrap();
        drop(cached);
        drop(engine);
        // 65,535 lanes fill grid y exactly and decode every lane.
        let edge = tiny_cfg(65_535);
        let reference = RecurloopReference::synthetic(&edge, 7).unwrap();
        let engine = RecurloopCuda::open(&ctx, &reference, WeightPrecision::Bf16, BUDGET).unwrap();
        let mut cache = engine.try_cache(full, 1).unwrap();
        let step = engine.decode_one(&mut cache, 3).unwrap();
        assert_eq!(step.lane_hiddens.len(), 65_535);
        assert_eq!(cache.cursor(), 1);
        let cpu = run_cpu(&dequant(&reference, WeightPrecision::Bf16), full, &[3], &[]);
        let (_, _, deq_cos, deq_abs) = parity_limits(WeightPrecision::Bf16);
        report(
            "lanes-65535-logits",
            &step.logits,
            &cpu[0].logits,
            deq_cos,
            deq_abs,
        );
        report(
            "lanes-65535-hidden",
            &step.hidden,
            &cpu[0].hidden,
            deq_cos,
            deq_abs,
        );
    }

    #[test]
    fn every_launch_fits_the_admitted_grid_extent() {
        let Some(ctx) = require_device() else { return };
        for (cfg, reference) in [mha(3, 2), gqa()] {
            let mut engine =
                RecurloopCuda::open(&ctx, &reference, WeightPrecision::Bf16, BUDGET).unwrap();
            let device = engine.grid;
            for policy in [DecodeMode::Cached, DecodeMode::FullPrefixParallelKv] {
                let capacity = 4;
                let lanes = cfg.kv_lanes(policy) as u64;
                let extent = launch_extent(&cfg, lanes, bank_of(&cfg, policy, capacity)).unwrap();
                // Every launch below is checked against exactly this extent.
                engine.grid = extent.map(|value| u32::try_from(value).unwrap());
                let mut cache = engine.try_cache(policy, capacity).unwrap();
                engine.prefill(&mut cache, &[3, 1, 5]).unwrap();
                engine.decode_one_probed(&mut cache, 4).unwrap();
                let copy = engine.fork(&cache).unwrap();
                engine.reset(&mut cache).unwrap();
                engine.restore(&mut cache, &copy).unwrap();
                engine.scale_k(&mut cache, 0, 0, 0, 2.0).unwrap();
                assert_eq!(cache.cursor(), 4);
                drop(copy);
                drop(cache);
                // One block fewer on any axis refuses the cache before allocating.
                for axis in 0..3 {
                    let mut tight = engine.grid;
                    tight[axis] -= 1;
                    let saved = engine.grid;
                    engine.grid = tight;
                    let before = ctx.live_allocations();
                    let err = engine.try_cache(policy, capacity).unwrap_err();
                    assert!(matches!(err, RecurloopError::Overflow { .. }), "{err:?}");
                    assert_eq!(ctx.live_allocations(), before);
                    engine.grid = saved;
                }
            }
            engine.grid = device;
        }
    }

    #[test]
    fn loopcd_kernel_matches_f64_reference_on_extreme_rows() {
        type LoopCdCase<'a> = (&'a [f32], &'a [f32], usize, f32, f32);
        let Some(ctx) = require_device() else { return };
        let fns = bind(&ctx).unwrap();
        let stream = ctx.stream().unwrap();
        let run_kernel = |m: &[f32], r: &[f32], n: usize, omega: f32, eps: f32, alias: bool| {
            let len = m.len();
            let batch = u32::try_from(len / n).unwrap();
            let slots = if alias { 3 } else { 4 };
            let mut host = vec![0.0_f32; len * slots];
            host[..len].copy_from_slice(m);
            host[len..2 * len].copy_from_slice(r);
            let buf = DeviceSlice::upload(&ctx, &host).unwrap();
            let moff = 0_u32;
            let roff = u32::try_from(len).unwrap();
            let eoff = u32::try_from(2 * len).unwrap();
            let yoff = if alias {
                moff
            } else {
                u32::try_from(3 * len).unwrap()
            };
            launch(
                &fns[LOOPCD],
                &stream,
                one_thread(batch, 1),
                &[
                    buf.arg(),
                    Arg::U32(u32::try_from(n).unwrap()),
                    Arg::U32(batch),
                    Arg::U32(moff),
                    Arg::U32(roff),
                    Arg::U32(eoff),
                    Arg::U32(yoff),
                    Arg::F32(omega),
                    Arg::F32(eps),
                ],
            )
            .unwrap();
            let out = buf.read_on(&stream).unwrap();
            let e_out = out[2 * len..3 * len].to_vec();
            let y_out = if alias {
                out[..len].to_vec()
            } else {
                out[3 * len..4 * len].to_vec()
            };
            (e_out, y_out)
        };
        let s = f32::from_bits(1);
        let big = f32::from_bits((127 + 126) << 23);
        let p114 = f32::from_bits((127 + 114) << 23);
        let p60 = f32::from_bits((127 + 60) << 23);
        let m60 = f32::from_bits((127 - 60) << 23);
        let p127 = f32::from_bits((127 + 127) << 23);
        let third = 1.0_f32 / 3.0_f32;
        let m_tie = 1.0_f32 + 3.0_f32 * f32::from_bits((127 - 13) << 23);
        let r_tie = f32::from_bits((127 + 30) << 23);
        let om_tie = m_tie * f32::from_bits((127 - 30) << 23);
        let cases: &[LoopCdCase<'_>] = &[
            (
                &[f32::MAX, -f32::MAX],
                &[-f32::MAX, f32::MAX],
                2,
                0.5,
                1.0e-6,
            ),
            (&[f32::MAX, 0.0], &[p114, 0.0], 2, 0.75, 1.0e-6),
            (&[1.0, 0.0], &[p60, 0.0], 2, m60, s),
            (&[-0.0, 1.0], &[0.0, 1.0], 2, 0.5, 1.0e-6),
            (&[big, s], &[3.0 * big, 0.0], 2, 0.5, s),
            (&[s, -s, f32::from_bits(2), 0.0], &[0.0; 4], 4, 0.5, 1.0e-6),
            (&[1.0, -2.0], &[3.0, -6.0], 2, 0.5, 1.0e-6),
            (&[1.0; 3], &[4.0; 3], 3, third, 1.0e-6),
            (&[m_tie, 0.0], &[r_tie, 0.0], 2, om_tie, 1.0e-6),
        ];
        for &(m, r, n, omega, eps) in cases {
            let (we, wy) = num::loopcd_stream(m, r, omega, eps);
            for alias in [false, true] {
                let (ge, gy) = run_kernel(m, r, n, omega, eps, alias);
                assert_eq!(bits(&ge), bits(&we), "extrap alias={alias}");
                assert_eq!(bits(&gy), bits(&wy), "out alias={alias}");
            }
        }
        let (ge_nf, gy_nf) = run_kernel(
            &[p127, 1.0],
            &[-f32::MAX, f32::INFINITY],
            2,
            0.125,
            1.0e-6,
            false,
        );
        let (we_nf, wy_nf) =
            num::loopcd_stream(&[p127, 1.0], &[-f32::MAX, f32::INFINITY], 0.125, 1.0e-6);
        assert_eq!(bits(&ge_nf), bits(&we_nf));
        assert_eq!(gy_nf[0].to_bits(), wy_nf[0].to_bits());
        assert!(gy_nf[1].is_nan() && wy_nf[1].is_nan());
        let (_, nan_y) = run_kernel(&[f32::NAN, 1.0], &[0.0, 0.0], 2, 0.5, 1.0e-6, false);
        assert!(nan_y.iter().all(|v| v.is_nan()));
        // KV copy slot smoke check.
        let kv = DeviceSlice::upload(&ctx, &[1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0]).unwrap();
        launch(
            &fns[KV_COPY_SLOT],
            &stream,
            cover(2, 1),
            &[
                kv.arg(),
                Arg::U32(0),
                Arg::U32(1),
                Arg::U32(0),
                Arg::U32(0),
                Arg::U32(2),
                Arg::U32(2),
                Arg::U32(2),
                Arg::U32(2),
                Arg::U32(1),
            ],
        )
        .unwrap();
        assert_eq!(
            kv.read_on(&stream).unwrap(),
            [1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0]
        );
    }

    #[test]
    fn loopcd_and_prompt_split_match_dequantized_reference_on_cuda() {
        let Some(ctx) = require_device() else { return };
        let (base_cfg, _) = mha(2, 3);
        let prompt = [3_u32, 4, 5];
        let generated = [6_u32, 7];
        for sched in [DecodeSchedule::Uniform, DecodeSchedule::PromptSplit] {
            let cfg = base_cfg
                .clone()
                .with_loopcd(0.15, None)
                .unwrap()
                .with_schedule(sched)
                .unwrap();
            let reference = RecurloopReference::synthetic(&cfg, 19).unwrap();
            for precision in [WeightPrecision::Bf16, WeightPrecision::Q8_0] {
                let oracle = dequant(&reference, precision);
                let (_, _, deq_cos, deq_abs) = parity_limits(precision);
                let engine = RecurloopCuda::open(&ctx, &reference, precision, BUDGET).unwrap();
                for mode in [DecodeMode::Cached, DecodeMode::FullPrefixParallelKv] {
                    let mut g_cache = engine.try_cache(mode, 16).unwrap();
                    let mut c_cache = KvArena::try_new(&cfg, mode, 16).unwrap();
                    engine.prefill(&mut g_cache, &prompt).unwrap();
                    oracle.prefill(&mut c_cache, &prompt).unwrap();
                    if sched == DecodeSchedule::PromptSplit {
                        let s0 = slot_index(&cfg, KvSection::Core(0), 0).unwrap();
                        let s1 = slot_index(&cfg, KvSection::Core(1), 0).unwrap();
                        for pos in 0..prompt.len() {
                            assert_eq!(
                                engine.read_k(&g_cache, 0, s1, pos).unwrap(),
                                engine.read_k(&g_cache, 0, s0, pos).unwrap()
                            );
                        }
                    }
                    let (g0, gp0) = engine
                        .decode_one_probed(&mut g_cache, generated[0])
                        .unwrap();
                    let (c0, cp0) = oracle
                        .decode_one_probed(&mut c_cache, generated[0])
                        .unwrap();
                    report(
                        "cuda-loopcd.s0",
                        &gp0.loopcd_s0,
                        &cp0.loopcd_s0,
                        deq_cos,
                        1.0e-6,
                    );
                    report(
                        "cuda-loopcd.extrap",
                        &gp0.loopcd_extrap,
                        &cp0.loopcd_extrap,
                        deq_cos,
                        1.0e-6,
                    );
                    report(
                        "cuda-loopcd.out",
                        &gp0.loopcd_out,
                        &cp0.loopcd_out,
                        deq_cos,
                        1.0e-6,
                    );
                    report("cuda-dec0-logits", &g0.logits, &c0.logits, deq_cos, deq_abs);
                    let g1 = engine.decode_one(&mut g_cache, generated[1]).unwrap();
                    let c1 = oracle.decode_one(&mut c_cache, generated[1]).unwrap();
                    report("cuda-dec1-logits", &g1.logits, &c1.logits, deq_cos, deq_abs);
                }
            }
        }
    }

    #[test]
    fn failed_prompt_split_prefill_taints_cuda_cache_until_reset() {
        let Some(ctx) = require_device() else { return };
        let (base_cfg, _) = mha(2, 3);
        let cfg = base_cfg.with_schedule(DecodeSchedule::PromptSplit).unwrap();
        let reference = RecurloopReference::synthetic(&cfg, 29).unwrap();
        let mut engine =
            RecurloopCuda::open(&ctx, &reference, WeightPrecision::Bf16, BUDGET).unwrap();
        let saved_grid = engine.grid;

        for mode in [DecodeMode::FullPrefixParallelKv, DecodeMode::Cached] {
            let mut cache = engine.try_cache(mode, 16).unwrap();
            assert_eq!(engine.prefill(&mut cache, &[]).unwrap(), []);
            assert!(!cache.needs_reset());
            engine.grid = [1, 1, 1];
            let err = engine.prefill(&mut cache, &[3, 4]).unwrap_err();
            assert!(matches!(err, RecurloopError::Overflow { .. }), "{err:?}");
            assert!(cache.needs_reset());
            engine.grid = saved_grid;
            assert!(engine.decode_one(&mut cache, 5).is_err());
            assert!(engine.prefill(&mut cache, &[5]).is_err());
            assert!(engine.read_k(&cache, 0, 0, 0).is_err());
            assert!(engine.fork(&cache).is_err());
            engine.reset(&mut cache).unwrap();
            assert!(!cache.needs_reset());

            // Post-write copy failure: prompt tokens execute on GPU and write
            // Core(0) KV, then copy_prompt_core_slots fails before Core(1..T) copy.
            assert_eq!(engine.fns.len(), KV_COPY_SLOT + 1);
            let copy_fn = engine.fns.pop().unwrap();
            let err = engine.prefill(&mut cache, &[3, 4]).unwrap_err();
            engine.fns.push(copy_fn);
            assert!(matches!(err, RecurloopError::Device { .. }), "{err:?}");
            if mode == DecodeMode::FullPrefixParallelKv {
                assert_eq!(cache.cursor(), 2);
            } else {
                assert_eq!(cache.cursor(), 0);
            }
            assert!(cache.needs_reset());
            assert!(engine.decode_one(&mut cache, 5).is_err());
            assert!(engine.prefill(&mut cache, &[5]).is_err());
            assert!(engine.read_k(&cache, 0, 0, 0).is_err());
            assert!(engine.fork(&cache).is_err());
            engine.reset(&mut cache).unwrap();
            assert!(!cache.needs_reset());
            engine.prefill(&mut cache, &[3, 4]).unwrap();
            engine.decode_one(&mut cache, 5).unwrap();
            assert_eq!(cache.cursor(), 3);
        }
    }
}
