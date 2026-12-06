//! Eager Metal decode for packed Recurloop weights on Apple silicon.
//!
//! The kernels are [`super::msl::SOURCE`], compiled once at open at MSL 4.0
//! with fast math off, one raw pipeline per entry of
//! [`super::msl::ENTRIES`] (the PTX module's launch table). Projections run
//! as bf16 or `Q8_0` matrix-vector products with compensated `f32` sums;
//! the router, norms, rotation, decay, attention and the horizontal
//! residual stay in `f32`, and every reduction keeps a compensated pair
//! (Apple GPUs have no 64-bit float). A dot product whose products or
//! partial sums pass `f32::MAX` is summed again from exactly split products
//! in exponent bands, so it is infinite only when the sum itself leaves
//! `f32`, and products that cancel leave the smaller ones their sum; a
//! product under the smallest subnormal rounds as in `f32`. The numeric
//! contract is set out in [`super::msl`].
//!
//! Each dispatch is checked when it is queued: its arguments against the
//! launch table, its threads per grid axis against the engine's limits and
//! its thread-group size against the pipeline's. The queue is encoded into
//! one command buffer, committed and waited for when the host next reads or
//! writes a buffer, so a decode step without a probe is exactly one commit.
//! Cache admission refuses a layout whose launches would pass the grid
//! limits, and the byte budget (clamped to the device's recommended working
//! set) and Metal's largest buffer are checked before any allocation; at
//! open, every fixed buffer's length comes from the config before the
//! checkpoint is packed on the host.
//!
//! A reset or restore rewrites a cache's banks in place. The cache is marked
//! before the first write and cleared only when the last one lands, so a
//! device failure part way leaves a cache that every call but a reset or a
//! restore onto it refuses, instead of a cursor over half-cleared banks.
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

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use super::config::{RecurloopConfig, RecurloopError, mul_usize, u64_len};
use super::kv::{KvSection, slot_index};
use super::msl;
use super::packing::{self, BlockPack, CacheKey, HcPack, MatRef, PackedWeights, ScratchMap};
use super::reference::{RecurloopReference, StageProbe, StepResult};
use super::{CachePolicy, DecodeMode, WeightPrecision};
use crate::Refusal;
use crate::ffi::cuda::KernelParam;
use crate::ffi::metal::{Arg as MtlArg, Buffer, Device, Pipeline, RawDispatch};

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

/// Threads in one thread-group of an element-wise launch.
const COVER_BLOCK: u32 = 128;

/// Threads per row of a matrix-vector product: one 32-lane SIMD-group.
const GEMV_BLOCK: u32 = 32;

/// Threads one launch may cover on a grid axis. Kernels form their global
/// index in 32 bits.
const AXIS_THREADS: u64 = 0xFFFF_FFFF;

/// Elements one `rr_fill_f32` launch covers.
const FILL_CHUNK: u32 = 1 << 30;

/// Elements a host copy converts at once.
const STAGE: usize = 1 << 16;

const GRID_AXES: [&str; 3] = ["launch grid x", "launch grid y", "launch grid z"];

/// Resident decode engine on one Metal device. Weights stay in shared
/// buffers for the life of this value.
#[derive(Debug)]
pub struct RecurloopMetal {
    device: Device,
    cfg: RecurloopConfig,
    precision: WeightPrecision,
    budget: u64,
    limit: u64,
    fixed: u64,
    max_buffer: u64,
    pipes: Vec<Pipeline>,
    host: PackedWeights,
    map: ScratchMap,
    packed: Mem,
    retained: Mem,
    act: Mem,
    fingerprint: [u8; 32],
    ledger: Rc<Ledger>,
    /// Threads a launch may cover on each grid axis.
    grid: [u64; 3],
    queue: RefCell<Vec<Pending>>,
    commits: Cell<u64>,
    encoded: Cell<u64>,
}

/// Bytes of every resident cache, caches with a live cursor, and live buffers.
#[derive(Debug, Default)]
struct Ledger {
    cache_bytes: Cell<u64>,
    cursors: Cell<usize>,
    buffers: Cell<usize>,
}

/// Reservations release themselves unless [`Reservation::commit`] disarms them.
struct Reservation {
    ledger: Rc<Ledger>,
    bytes: u64,
}

impl Drop for Reservation {
    fn drop(&mut self) {
        if self.bytes > 0 {
            let live = self.ledger.cache_bytes.get();
            self.ledger.cache_bytes.set(live.saturating_sub(self.bytes));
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

/// One shared buffer, counted in its engine's ledger while it lives.
#[derive(Debug)]
struct Mem {
    buf: Rc<Buffer>,
    bytes: usize,
    ledger: Rc<Ledger>,
}

impl Drop for Mem {
    fn drop(&mut self) {
        let live = self.ledger.buffers.get();
        self.ledger.buffers.set(live.saturating_sub(1));
    }
}

impl Mem {
    /// A zero-filled buffer of `bytes`, refused past Metal's largest buffer.
    fn alloc(
        device: &Device,
        ledger: &Rc<Ledger>,
        bytes: usize,
        max_buffer: u64,
    ) -> Result<Mem, RecurloopError> {
        admit_buffer(bytes, max_buffer)?;
        let buf = device.buffer(bytes).map_err(device_err)?;
        ledger.buffers.set(ledger.buffers.get().saturating_add(1));
        Ok(Mem {
            buf: Rc::new(buf),
            bytes,
            ledger: Rc::clone(ledger),
        })
    }

    /// `f32` elements.
    fn len(&self) -> usize {
        self.bytes / 4
    }

    fn arg(&self) -> Arg<'_> {
        Arg::Mem(self)
    }
}

/// A kernel argument as the forward passes it.
#[derive(Clone, Copy)]
enum Arg<'a> {
    Mem(&'a Mem),
    U32(u32),
    F32(f32),
}

/// A queued argument: buffers stay alive until the queue is encoded.
#[derive(Clone, Debug)]
enum Bind {
    Buf(Rc<Buffer>),
    U32(u32),
    F32(f32),
}

/// One checked dispatch waiting for the next commit.
#[derive(Debug)]
struct Pending {
    kernel: usize,
    grid: [u32; 3],
    block: [u32; 3],
    args: Vec<Bind>,
}

/// Thread-groups per grid axis and threads per thread-group.
#[derive(Clone, Copy, Debug)]
struct LaunchDims {
    grid: [u32; 3],
    block: [u32; 3],
}

/// One request's KV banks, committed hiddens, and token cursor on a Metal device.
///
/// A forked value is the device snapshot. Both store the [`CacheKey`] captured
/// at allocation.
#[derive(Debug)]
pub struct MetalCache {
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
    k: Mem,
    v: Mem,
    hiddens: Mem,
    ledger: Rc<Ledger>,
    accounted: u64,
    /// Set before an in-place bank write and cleared when it lands: while
    /// set, the banks may be part-written and only a reset or a restore
    /// onto this cache is accepted.
    tainted: bool,
}

/// Host copy of a [`MetalCache`], including the [`CacheKey`] at capture.
///
/// Capturing allocates no device buffer and does not count as a live cursor.
#[derive(Clone, Debug)]
pub struct MetalCacheSnapshot {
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

impl Drop for MetalCache {
    fn drop(&mut self) {
        let live = self.ledger.cache_bytes.get();
        self.ledger
            .cache_bytes
            .set(live.saturating_sub(self.accounted));
        if self.cursor > 0 {
            let cursors = self.ledger.cursors.get();
            self.ledger.cursors.set(cursors.saturating_sub(1));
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

impl RecurloopMetal {
    /// Pack `reference` and upload it, refusing `max_bytes` before any buffer
    /// is allocated.
    ///
    /// The byte budget covers the packed projections, the retained `f32`
    /// tensors and the activation workspace; it does not cover a later
    /// [`MetalCache`]. Admission uses the smaller of `max_bytes` and the
    /// device's recommended working set.
    ///
    /// # Errors
    ///
    /// Returns [`RecurloopError::Vram`] when the fixed set does not fit,
    /// [`RecurloopError::InvalidParam`] when `Q8_0` columns are not a
    /// multiple of 32, [`RecurloopError::Overflow`] when a buffer passes
    /// Metal's largest or the retained tensors pass `u32::MAX` elements
    /// (both found from the config, before the checkpoint is packed), and
    /// [`RecurloopError::Device`] when the device is not Metal 4, Metal
    /// refuses the library or a pipeline, or a pipeline cannot run the
    /// thread-groups its launches need.
    #[must_use = "the engine owns the device weights"]
    pub fn open(
        device: Device,
        reference: &RecurloopReference,
        precision: WeightPrecision,
        max_bytes: u64,
    ) -> Result<Self, RecurloopError> {
        let cfg = reference.config().clone();
        cfg.validate()?;
        let fixed = packing::fixed_bytes(&cfg, precision)?;
        if fixed > max_bytes {
            return Err(RecurloopError::Vram {
                needs: fixed,
                budget: max_bytes,
            });
        }
        let words = device.words().map_err(device_err)?;
        if words.metal_family < 4 {
            return Err(RecurloopError::Device {
                detail: format!(
                    "the Recurloop MSL needs Metal 4; the device answers Metal family {}",
                    words.metal_family
                ),
            });
        }
        let limit = if words.working_set == 0 {
            max_bytes
        } else {
            max_bytes.min(words.working_set)
        };
        if fixed > limit {
            return Err(RecurloopError::Vram {
                needs: fixed,
                budget: limit,
            });
        }
        let max_buffer = words.max_buffer_length;
        // Every buffer is admitted from the config before the host copy.
        let lens = admit_fixed(&cfg, precision, max_buffer)?;
        let pipes = bind(&device)?;
        let host = PackedWeights::pack(reference, precision)?;
        let map = packing::scratch_map(&cfg)?;
        let packed_len = (
            host.packed.len(),
            mul_usize("retained bytes", host.retained.len(), 4)?,
            mul_usize("scratch bytes", map.len as usize, 4)?,
        );
        if packed_len != (lens.packed, lens.retained, lens.act) {
            return Err(shape(format!(
                "packed lengths {packed_len:?} differ from the admitted {lens:?}"
            )));
        }
        let ledger = Rc::new(Ledger::default());
        let packed = Mem::alloc(&device, &ledger, lens.packed, max_buffer)?;
        packed.buf.upload(&host.packed).map_err(device_err)?;
        let retained = Mem::alloc(&device, &ledger, lens.retained, max_buffer)?;
        put_f32(&retained.buf, 0, &host.retained)?;
        let act = Mem::alloc(&device, &ledger, lens.act, max_buffer)?;
        let fingerprint = RecurloopReference::bank_fingerprint(reference.initial_state());
        Ok(Self {
            device,
            cfg,
            precision,
            budget: max_bytes,
            limit,
            fixed,
            max_buffer,
            pipes,
            host,
            map,
            packed,
            retained,
            act,
            fingerprint,
            ledger,
            grid: [AXIS_THREADS; 3],
            queue: RefCell::new(Vec::new()),
            commits: Cell::new(0),
            encoded: Cell::new(0),
        })
    }

    /// The device this engine runs on.
    #[must_use]
    pub const fn device(&self) -> &Device {
        &self.device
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

    /// Command buffers this engine has committed, and dispatches encoded into them.
    #[must_use]
    pub fn command_stats(&self) -> (u64, u64) {
        (self.commits.get(), self.encoded.get())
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
    /// gather span, a bank past Metal's largest buffer, or a launch for this
    /// many lanes (lanes ride in grid y) does not fit, and
    /// [`RecurloopError::Device`] when Metal refuses a buffer. A refusal
    /// allocates nothing.
    pub fn try_cache(
        &self,
        policy: CachePolicy,
        capacity: usize,
    ) -> Result<MetalCache, RecurloopError> {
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
        let kv_bytes = mul_usize("kv bytes", lens.kv, 4)?;
        let hidden_bytes = mul_usize("hidden bytes", lens.hidden, 4)?;
        admit_buffer(kv_bytes, self.max_buffer)?;
        admit_buffer(hidden_bytes, self.max_buffer)?;
        let reservation = self.reserve_cache(bytes)?;
        let k = Mem::alloc(&self.device, &self.ledger, kv_bytes, self.max_buffer)?;
        let v = Mem::alloc(&self.device, &self.ledger, kv_bytes, self.max_buffer)?;
        let hiddens = Mem::alloc(&self.device, &self.ledger, hidden_bytes, self.max_buffer)?;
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
    /// Returns [`RecurloopError`] when the cache, cursor, capacity, or a token is wrong,
    /// and [`RecurloopError::Device`] when the cache is marked by a failed bank write.
    pub fn prefill(
        &self,
        cache: &mut MetalCache,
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
                let run = self.run_cached_prompt(cache, tokens);
                self.settle(run)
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
                let run = (|| -> Result<Vec<StepResult>, RecurloopError> {
                    let mut steps = Vec::with_capacity(tokens.len());
                    for &token in tokens {
                        steps.push(self.step_full(cache, token, &mut None, true)?);
                    }
                    if prompt_split && cache.cursor > 0 {
                        self.copy_prompt_core_slots(cache, 0, cache.lanes, 0, cache.cursor)?;
                    }
                    Ok(steps)
                })();
                let steps = self.settle(run)?;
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
    /// or the token is outside the vocabulary, and [`RecurloopError::Device`] when
    /// the cache is marked by a failed bank write ([`MetalCache::needs_reset`]).
    pub fn decode_one(
        &self,
        cache: &mut MetalCache,
        token: u32,
    ) -> Result<StepResult, RecurloopError> {
        let step = self.decode_one_with(cache, token, &mut None);
        self.settle(step)
    }

    /// Append one token and return the sampled lane's intermediate tensors.
    ///
    /// The probe is the first attention hyper-connection, that attention's
    /// rotated query and key, both core drives, the streams after the first
    /// and last core iteration, the coda streams, and the sampled hidden and
    /// logits. Full-prefix mode records the last lane. Each recorded tensor
    /// is read when it is formed, so a probed step commits more than one
    /// command buffer.
    ///
    /// # Errors
    ///
    /// As [`Self::decode_one`].
    pub fn decode_one_probed(
        &self,
        cache: &mut MetalCache,
        token: u32,
    ) -> Result<(StepResult, StageProbe), RecurloopError> {
        let mut probe = Some(StageProbe::default());
        let step = self.decode_one_with(cache, token, &mut probe);
        let step = self.settle(step)?;
        Ok((step, probe.unwrap_or_default()))
    }

    /// Independent copy of the cursor, tokens, KV, hiddens, key, and initial-state binding.
    ///
    /// The copy is admitted against the same byte budget as [`Self::try_cache`]
    /// before any buffer is allocated.
    ///
    /// # Errors
    ///
    /// Returns [`RecurloopError::Lane`] when `cache` does not belong to this
    /// engine, [`RecurloopError::Vram`] when the copy does not fit, and
    /// [`RecurloopError::Device`] when a copy fails or `cache` is marked
    /// by a failed bank write ([`MetalCache::needs_reset`]). A refusal
    /// allocates nothing.
    pub fn fork(&self, cache: &MetalCache) -> Result<MetalCache, RecurloopError> {
        self.require_key(cache)?;
        whole(cache)?;
        let reservation = self.reserve_cache(cache.accounted)?;
        self.sync()?;
        let k = self.clone_mem(&cache.k)?;
        let v = self.clone_mem(&cache.v)?;
        let hiddens = self.clone_mem(&cache.hiddens)?;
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

    /// Copy `cache` into a host [`MetalCacheSnapshot`] bound to that cache's key.
    ///
    /// # Errors
    ///
    /// Returns [`RecurloopError::Lane`] when `cache` does not belong to this
    /// engine, and [`RecurloopError::Device`] when a read fails or `cache`
    /// is marked by a failed bank write.
    pub fn capture(&self, cache: &MetalCache) -> Result<MetalCacheSnapshot, RecurloopError> {
        self.require_key(cache)?;
        whole(cache)?;
        Ok(MetalCacheSnapshot {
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
    /// Both caches must belong to this engine; move a prefix between engines
    /// with [`Self::capture`] and [`Self::restore_snapshot`]. The ownership
    /// and key checks run before any buffer is read or written. A refusal
    /// leaves `cache`'s cursor and buffers unchanged. Every bank is
    /// overwritten whole, so a restore that lands also clears a mark left
    /// by a failed bank write; a device failure part way marks `cache`
    /// ([`MetalCache::needs_reset`]).
    ///
    /// # Errors
    ///
    /// Returns [`RecurloopError::Lane`] when either cache belongs to another
    /// engine, or the layout or the cache key differs.
    /// [`RecurloopError::Device`] when a copy fails, or `snapshot` is
    /// marked by a failed bank write.
    pub fn restore(
        &self,
        cache: &mut MetalCache,
        snapshot: &MetalCache,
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
        let copied = self.sync().and_then(|()| {
            for (dst, src) in [
                (&cache.k, &snapshot.k),
                (&cache.v, &snapshot.v),
                (&cache.hiddens, &snapshot.hiddens),
            ] {
                dst.buf
                    .copy_from(0, &src.buf, 0, src.bytes)
                    .map_err(device_err)?;
            }
            Ok(())
        });
        self.settle(copied)?;
        cache.note_cursor(snapshot.cursor);
        cache.tokens.clone_from(&snapshot.tokens);
        cache.fingerprint = snapshot.fingerprint;
        cache.tainted = false;
        Ok(())
    }

    /// Replace `cache` with a host snapshot when the layout and cache key match.
    ///
    /// The snapshot may come from any engine with the same key; `cache` must
    /// belong to this one. The checks run before any buffer is written. A
    /// refusal leaves `cache`'s cursor and buffers unchanged. As with
    /// [`Self::restore`], a restore that lands clears a failed write's mark
    /// and a device failure part way sets it.
    ///
    /// # Errors
    ///
    /// Returns [`RecurloopError::Lane`] when `cache` belongs to another engine,
    /// or the layout or the cache key differs.
    /// [`RecurloopError::Device`] when a copy fails.
    pub fn restore_snapshot(
        &self,
        cache: &mut MetalCache,
        snapshot: &MetalCacheSnapshot,
    ) -> Result<(), RecurloopError> {
        self.refuse_foreign_restore(cache, snapshot.key, snapshot.fingerprint)?;
        if !snapshot.same_layout(cache) {
            return Err(lane(
                "refusing to restore a snapshot onto a different layout",
            ));
        }
        cache.tainted = true;
        let written = self
            .write_elems(&cache.k, 0, &snapshot.k)
            .and_then(|()| self.write_elems(&cache.v, 0, &snapshot.v))
            .and_then(|()| self.write_elems(&cache.hiddens, 0, &snapshot.hiddens));
        self.settle(written)?;
        cache.note_cursor(snapshot.cursor);
        cache.tokens.clone_from(&snapshot.tokens);
        cache.fingerprint = snapshot.fingerprint;
        cache.tainted = false;
        Ok(())
    }

    /// Drop committed tokens and zero every bank. The initial-state binding stays.
    ///
    /// The cursor and tokens go first and the cache stays marked
    /// ([`MetalCache::needs_reset`]) until every clear has run: a failed
    /// reset leaves a cache that every call but another reset or a restore
    /// onto it refuses.
    ///
    /// # Errors
    ///
    /// Returns [`RecurloopError::Lane`] when `cache` belongs to another engine,
    /// [`RecurloopError::Overflow`] when a clear launch passes the grid, and
    /// [`RecurloopError::Device`] when a fill fails.
    pub fn reset(&self, cache: &mut MetalCache) -> Result<(), RecurloopError> {
        self.require_owned(cache)?;
        cache.tainted = true;
        cache.note_cursor(0);
        cache.tokens.clear();
        let cleared = self
            .fill_buf(&cache.k, 0.0)
            .and_then(|()| self.fill_buf(&cache.v, 0.0))
            .and_then(|()| self.fill_buf(&cache.hiddens, 0.0))
            .and_then(|()| self.sync());
        self.settle(cleared)?;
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
        cache: &mut MetalCache,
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
        if cache.cursor > 0 || self.ledger.cursors.get() > 0 {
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
    /// [`RecurloopError::Device`] when `cache` is marked by a failed bank write.
    pub fn read_k(
        &self,
        cache: &MetalCache,
        lane: usize,
        slot: usize,
        pos: usize,
    ) -> Result<Vec<f32>, RecurloopError> {
        self.require_owned(cache)?;
        whole(cache)?;
        let index = kv_index(cache, lane, slot, pos)?;
        self.read_elems(&cache.k, index, u64_len(cache.kv_width()?)?)
    }

    /// Overwrite one key row. A device failure part way marks `cache`.
    ///
    /// # Errors
    ///
    /// Returns [`RecurloopError`] when the index or the length is wrong.
    /// [`RecurloopError::Lane`] when `cache` belongs to another engine.
    /// [`RecurloopError::Device`] when the write fails or `cache` is marked.
    pub fn write_k(
        &self,
        cache: &mut MetalCache,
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
        let written = self.write_elems(&cache.k, index, values);
        self.settle(written)?;
        cache.tainted = false;
        Ok(())
    }

    /// Multiply one key row by `factor` on the device. A device failure
    /// part way marks `cache`.
    ///
    /// # Errors
    ///
    /// Returns [`RecurloopError::OutOfRange`] when the index is outside the cache.
    /// [`RecurloopError::Lane`] when `cache` belongs to another engine.
    /// [`RecurloopError::Device`] when the launch fails or `cache` is marked.
    pub fn scale_k(
        &self,
        cache: &mut MetalCache,
        lane: usize,
        slot: usize,
        pos: usize,
        factor: f32,
    ) -> Result<(), RecurloopError> {
        self.require_owned(cache)?;
        whole(cache)?;
        let _ = kv_index(cache, lane, slot, pos)?;
        let width = as_u32(cache.kv_width()?)?;
        let queued = self.dispatch(
            SCALE_SPAN,
            cover(width, 1),
            &[
                cache.k.arg(),
                Arg::U32(as_u32(lane)?),
                Arg::U32(as_u32(slot)?),
                Arg::U32(as_u32(pos)?),
                Arg::U32(as_u32(cache.capacity)?),
                Arg::U32(as_u32(cache.slots)?),
                Arg::U32(width),
                Arg::F32(factor),
            ],
        );
        // A refused launch queued nothing and leaves the row as it was.
        self.settle(queued)?;
        cache.tainted = true;
        let scaled = self.sync();
        self.settle(scaled)?;
        cache.tainted = false;
        Ok(())
    }

    /// Final hidden committed for `lane` at `pos`.
    ///
    /// # Errors
    ///
    /// Returns [`RecurloopError::OutOfRange`] when the lane or position is not committed.
    /// [`RecurloopError::Lane`] when `cache` belongs to another engine.
    /// [`RecurloopError::Device`] when `cache` is marked by a failed bank write.
    pub fn read_hidden(
        &self,
        cache: &MetalCache,
        lane: usize,
        pos: usize,
    ) -> Result<Vec<f32>, RecurloopError> {
        self.require_owned(cache)?;
        whole(cache)?;
        let index = hidden_index(cache, lane, pos, true)?;
        self.read_elems(&cache.hiddens, u64_len(index)?, u64_len(cache.hidden)?)
    }

    /// Overwrite a committed hidden. A device failure part way marks `cache`.
    ///
    /// # Errors
    ///
    /// Returns [`RecurloopError`] when the lane, position, or length is wrong.
    /// [`RecurloopError::Lane`] when `cache` belongs to another engine.
    /// [`RecurloopError::Device`] when the write fails or `cache` is marked.
    pub fn write_hidden(
        &self,
        cache: &mut MetalCache,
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
        let index = u64_len(hidden_index(cache, lane, pos, true)?)?;
        cache.tainted = true;
        let written = self.write_elems(&cache.hiddens, index, values);
        self.settle(written)?;
        cache.tainted = false;
        Ok(())
    }

    /// Drop whatever a failed call left queued, then pass its result on.
    fn settle<T>(&self, result: Result<T, RecurloopError>) -> Result<T, RecurloopError> {
        if result.is_err() {
            self.queue.borrow_mut().clear();
        }
        result
    }

    fn decode_one_with(
        &self,
        cache: &mut MetalCache,
        token: u32,
        probe: &mut Option<StageProbe>,
    ) -> Result<StepResult, RecurloopError> {
        self.prepare(&[token])?;
        self.ensure(cache)?;
        self.admit(cache)?;
        room(cache, 1)?;
        match cache.policy {
            DecodeMode::FullPrefixParallelKv => self.step_full(cache, token, probe, false),
            DecodeMode::Cached => self.step_cached(cache, token, probe),
        }
    }

    fn step_cached(
        &self,
        cache: &mut MetalCache,
        token: u32,
        probe: &mut Option<StageProbe>,
    ) -> Result<StepResult, RecurloopError> {
        let pos = as_u32(cache.cursor)?;
        let prev_token = cache.tokens.last().copied();
        let gather = self.feedback_gather(0, 0, 1, pos, prev_token);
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
        cache: &mut MetalCache,
        token: u32,
        probe: &mut Option<StageProbe>,
        prompt_role: bool,
    ) -> Result<StepResult, RecurloopError> {
        let pos = as_u32(cache.cursor)?;
        let prev_token = cache.tokens.last().copied();
        let passes = as_u32(self.cfg.passes)?;
        let gather = if self.cfg.passes > 1 {
            self.feedback_gather(0, 1, passes - 1, pos, prev_token)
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
        cache: &mut MetalCache,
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
        cache: &MetalCache,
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
        self.sync()
    }

    fn feedback_gather(
        &self,
        lane0: u32,
        dst_row: u32,
        gather_batch: u32,
        pos: u32,
        prev_token: Option<u32>,
    ) -> Option<Gather> {
        if pos == 0 || prev_token == Some(self.cfg.eos_token_id) || gather_batch == 0 {
            return None;
        }
        Some(Gather {
            lane0,
            pos: pos - 1,
            batch: gather_batch,
            dst_row,
        })
    }

    fn commit(&self, cache: &mut MetalCache, step: &StepResult) -> Result<(), RecurloopError> {
        for (lane, hidden) in step.lane_hiddens.iter().enumerate() {
            self.store_hidden(cache, lane, step.position, hidden)?;
        }
        push_token(cache, step.token)
    }

    /// One token through the trunk for `step.batch` lanes. Host inputs are
    /// written first; every dispatch then goes into one command buffer,
    /// committed once before the outputs are read (probes read, and so
    /// commit, as they go).
    fn forward(
        &self,
        cache: &MetalCache,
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
        if let Some(prev) = step.host_prev {
            if prev.len() != self.cfg.hidden_size {
                return Err(shape("feedback hidden has the wrong width"));
            }
            self.write_elems(&self.act, u64::from(self.map.prev), prev)?;
        }
        self.embed(step.token, geom.d, step.batch, self.map.s0)?;
        if step.host_prev.is_none() {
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
        self.sync()?;
        let mut lane_hiddens = Vec::with_capacity(step.batch as usize);
        let mut lane_logits = Vec::with_capacity(step.batch as usize);
        for lane in 0..step.batch {
            lane_hiddens.push(self.read_elems(
                &self.act,
                u64::from(self.map.hidden + lane * geom.d),
                u64::from(geom.d),
            )?);
            lane_logits.push(self.read_elems(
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
        cache: &MetalCache,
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
        cache: &MetalCache,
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
        self.dispatch(
            GQA,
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
        let kernel = if self.precision == WeightPrecision::Bf16 {
            EMBED_BF16
        } else {
            EMBED_Q8
        };
        self.dispatch(
            kernel,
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
        let kernel = if self.precision == WeightPrecision::Bf16 {
            BF16_GEMV
        } else {
            Q8_GEMV
        };
        self.dispatch(
            kernel,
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
        self.dispatch(
            GEMV_RIGHT,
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
        self.dispatch(
            LAYERNORM,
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
        self.dispatch(
            RMSNORM,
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
        self.dispatch(
            RMS_SCALAR,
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
        self.dispatch(
            ROPE,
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
        self.dispatch(
            HEAD_RMS,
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
        dst: &Mem,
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
        self.dispatch(
            KV_WRITE,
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
        kv: &Mem,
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
        self.dispatch(
            KV_COPY_SLOT,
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
        self.dispatch(
            LOOPCD,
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
        self.dispatch(
            DECAY,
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
        self.dispatch(
            TANH_AFFINE,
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
        self.dispatch(
            HC_MIX,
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
        self.dispatch(
            HC_WRITE,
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
        self.dispatch(
            SIGMOID_MUL,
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
        self.dispatch(
            AXPY_GAIN,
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
        self.dispatch(
            ADD,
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
        self.dispatch(
            MUL_VEC,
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
        self.dispatch(
            SQRELU,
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
        cache: &MetalCache,
        gather: &Gather,
        width: u32,
        cap: u32,
    ) -> Result<(), RecurloopError> {
        self.dispatch(
            GATHER,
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
        src: &Mem,
        dst: &Mem,
        soff: u32,
        doff: u32,
        n: u32,
    ) -> Result<(), RecurloopError> {
        self.dispatch(
            COPY,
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
        self.dispatch(
            COPY_SPAN,
            cover(n, 1),
            &[self.act.arg(), Arg::U32(n), Arg::U32(soff), Arg::U32(doff)],
        )
    }

    fn fill_span(&self, off: u32, n: u32, value: f32) -> Result<(), RecurloopError> {
        self.dispatch(
            FILL,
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
    fn fill_buf(&self, buf: &Mem, value: f32) -> Result<(), RecurloopError> {
        for (off, n) in fill_chunks(u64_len(buf.len())?) {
            let (lo, hi) = split_u64(off);
            self.dispatch(
                FILL,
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
        cache: &MetalCache,
        lane: usize,
        pos: usize,
        values: &[f32],
    ) -> Result<(), RecurloopError> {
        let index = hidden_index(cache, lane, pos, false)?;
        self.write_elems(&cache.hiddens, u64_len(index)?, values)
    }

    fn ensure(&self, cache: &MetalCache) -> Result<(), RecurloopError> {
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
    fn require_owned(&self, cache: &MetalCache) -> Result<(), RecurloopError> {
        if Rc::ptr_eq(&cache.ledger, &self.ledger) {
            Ok(())
        } else {
            Err(lane("cache belongs to a different engine"))
        }
    }

    fn require_key(&self, cache: &MetalCache) -> Result<(), RecurloopError> {
        self.require_owned(cache)?;
        let current = self.cache_key(cache.policy, cache.capacity);
        if cache.key != current {
            return Err(lane("cache key does not match this engine"));
        }
        Ok(())
    }

    fn refuse_foreign_restore(
        &self,
        cache: &MetalCache,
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
        let live = self.ledger.cache_bytes.get();
        let needs = self
            .fixed
            .checked_add(live)
            .and_then(|total| total.checked_add(proposed))
            .ok_or(RecurloopError::Overflow {
                what: "resident bytes",
            })?;
        if needs > self.limit {
            return Err(RecurloopError::Vram {
                needs,
                budget: self.limit,
            });
        }
        self.ledger.cache_bytes.set(live + proposed);
        Ok(Reservation {
            ledger: Rc::clone(&self.ledger),
            bytes: proposed,
        })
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
        k: Mem,
        v: Mem,
        hiddens: Mem,
        reservation: Reservation,
    ) -> MetalCache {
        if cursor > 0 {
            let cursors = self.ledger.cursors.get();
            self.ledger.cursors.set(cursors.saturating_add(1));
        }
        MetalCache {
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
            ledger: Rc::clone(&self.ledger),
            accounted: reservation.commit(),
            tainted: false,
        }
    }

    fn admit(&self, cache: &mut MetalCache) -> Result<(), RecurloopError> {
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

    /// Queue one dispatch after checking its arguments against the launch
    /// table, its threads per grid axis against [`Self::grid`], and its
    /// thread-group against the pipeline. A refusal queues nothing.
    fn dispatch(
        &self,
        kernel: usize,
        dims: LaunchDims,
        args: &[Arg<'_>],
    ) -> Result<(), RecurloopError> {
        let pipe = self.pipe(kernel)?;
        let entry = msl::ENTRIES.get(kernel).ok_or_else(missing_kernel)?;
        let typed = args.len() == entry.params.len()
            && args.iter().zip(entry.params).all(|(arg, kind)| {
                matches!(
                    (arg, kind),
                    (Arg::Mem(_), KernelParam::Pointer)
                        | (Arg::U32(_), KernelParam::U32)
                        | (Arg::F32(_), KernelParam::F32)
                )
            });
        if !typed {
            return Err(RecurloopError::Device {
                detail: format!("arguments do not match {}", entry.name),
            });
        }
        admit_dims(dims, self.grid, pipe.max_threads)?;
        let args = args
            .iter()
            .map(|arg| match arg {
                Arg::Mem(mem) => Bind::Buf(Rc::clone(&mem.buf)),
                Arg::U32(value) => Bind::U32(*value),
                Arg::F32(value) => Bind::F32(*value),
            })
            .collect();
        self.queue.borrow_mut().push(Pending {
            kernel,
            grid: dims.grid,
            block: dims.block,
            args,
        });
        Ok(())
    }

    /// Encode every queued dispatch into one command buffer, commit it and
    /// wait. An empty queue commits nothing.
    fn sync(&self) -> Result<(), RecurloopError> {
        let queued = self.queue.take();
        if queued.is_empty() {
            return Ok(());
        }
        let mut batch = self.device.batch().map_err(device_err)?;
        let mut args: Vec<MtlArg<'_>> = Vec::new();
        for pending in &queued {
            args.clear();
            for bind in &pending.args {
                args.push(match bind {
                    Bind::Buf(buf) => MtlArg::Buffer(buf.as_ref()),
                    Bind::U32(value) => MtlArg::U32(*value),
                    Bind::F32(value) => MtlArg::U32(value.to_bits()),
                });
            }
            batch
                .dispatch(&RawDispatch {
                    pipeline: self.pipe(pending.kernel)?,
                    grid: pending.grid,
                    block: pending.block,
                    args: &args,
                    threadgroup_mem: &[],
                })
                .map_err(device_err)?;
        }
        let _gpu_seconds = batch.finish().map_err(device_err)?;
        self.commits.set(self.commits.get().saturating_add(1));
        self.encoded
            .set(self.encoded.get().saturating_add(u64_len(queued.len())?));
        Ok(())
    }

    fn pipe(&self, kernel: usize) -> Result<&Pipeline, RecurloopError> {
        self.pipes.get(kernel).ok_or_else(missing_kernel)
    }

    fn read_elems(&self, src: &Mem, elem: u64, n: u64) -> Result<Vec<f32>, RecurloopError> {
        self.sync()?;
        get_f32(&src.buf, elem, n)
    }

    fn read_all(&self, src: &Mem) -> Result<Vec<f32>, RecurloopError> {
        self.read_elems(src, 0, u64_len(src.len())?)
    }

    fn write_elems(&self, dst: &Mem, elem: u64, values: &[f32]) -> Result<(), RecurloopError> {
        self.sync()?;
        put_f32(&dst.buf, elem, values)
    }

    /// A new buffer holding `src`'s bytes. The queue must already be empty.
    fn clone_mem(&self, src: &Mem) -> Result<Mem, RecurloopError> {
        let copy = Mem::alloc(&self.device, &self.ledger, src.bytes, self.max_buffer)?;
        copy.buf
            .copy_from(0, &src.buf, 0, src.bytes)
            .map_err(device_err)?;
        Ok(copy)
    }

    /// Buffers this engine and its caches hold.
    #[cfg(test)]
    fn live_buffers(&self) -> usize {
        self.ledger.buffers.get()
    }
}

impl MetalCache {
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

    /// Key captured at allocation (or at the last legal bank replacement).
    #[must_use]
    pub const fn cache_key(&self) -> CacheKey {
        self.key
    }

    /// Whether a failed reset, restore or row write may have left the banks
    /// part-written. Such a cache is refused by every call but
    /// [`RecurloopMetal::reset`] and a restore onto it, which clear the mark
    /// when they land.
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
        let cursors = self.ledger.cursors.get();
        match (was_live, now_live) {
            (false, true) => self.ledger.cursors.set(cursors.saturating_add(1)),
            (true, false) => self.ledger.cursors.set(cursors.saturating_sub(1)),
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
            && self.k.bytes == other.k.bytes
            && self.v.bytes == other.v.bytes
            && self.hiddens.bytes == other.hiddens.bytes
    }
}

impl MetalCacheSnapshot {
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

    /// Committed token ids in the captured prefix.
    #[must_use]
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    fn same_layout(&self, cache: &MetalCache) -> bool {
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

/// Threads per thread-group each entry is launched with.
fn block_of(kernel: usize) -> u32 {
    match kernel {
        BF16_GEMV | Q8_GEMV => GEMV_BLOCK,
        GEMV_RIGHT | LAYERNORM | RMSNORM | RMS_SCALAR | ROPE | HEAD_RMS | GQA | TANH_AFFINE
        | LOOPCD => 1,
        _ => COVER_BLOCK,
    }
}

/// Compile [`msl::SOURCE`] and make one pipeline per entry, refusing a
/// pipeline that cannot run its launches' thread-groups, or a matrix-vector
/// pipeline whose SIMD-group is not 32 lanes wide.
fn bind(device: &Device) -> Result<Vec<Pipeline>, RecurloopError> {
    let lib = device
        .library(msl::SOURCE, msl::MSL_LANGUAGE)
        .map_err(device_err)?;
    let mut pipes = Vec::with_capacity(msl::ENTRIES.len());
    for (kernel, entry) in msl::ENTRIES.iter().enumerate() {
        let pipe = lib.raw_pipeline(entry.name).map_err(device_err)?;
        let block = u64::from(block_of(kernel));
        if pipe.max_threads < block {
            return Err(RecurloopError::Device {
                detail: format!(
                    "{} runs at most {} threads a group; its launches need {block}",
                    entry.name, pipe.max_threads
                ),
            });
        }
        if block == u64::from(GEMV_BLOCK) && pipe.execution_width != block {
            return Err(RecurloopError::Device {
                detail: format!(
                    "{} needs a 32-lane SIMD-group; the device runs {}",
                    entry.name, pipe.execution_width
                ),
            });
        }
        pipes.push(pipe);
    }
    Ok(pipes)
}

/// Refuse a launch with an empty axis, more threads on an axis than `limit`
/// allows, or a thread-group larger than `max_threads`.
fn admit_dims(dims: LaunchDims, limit: [u64; 3], max_threads: u64) -> Result<(), RecurloopError> {
    let mut need = [0_u64; 3];
    let mut group = 1_u64;
    for axis in 0..3 {
        let blocks = u64::from(dims.grid[axis]);
        let threads = u64::from(dims.block[axis]);
        if blocks == 0 || threads == 0 {
            return Err(RecurloopError::Device {
                detail: format!("{} is empty", GRID_AXES[axis]),
            });
        }
        need[axis] = blocks * threads;
        group *= threads;
    }
    admit_grid(need, limit)?;
    if group > max_threads {
        return Err(RecurloopError::Overflow {
            what: "threads per thread-group",
        });
    }
    Ok(())
}

/// Refuse a launch with more threads on any axis than `limit` allows.
fn admit_grid(need: [u64; 3], limit: [u64; 3]) -> Result<(), RecurloopError> {
    for ((need, limit), what) in need.into_iter().zip(limit).zip(GRID_AXES) {
        if need > limit {
            return Err(RecurloopError::Overflow { what });
        }
    }
    Ok(())
}

/// Refuse a buffer longer than Metal's `maxBufferLength`.
fn admit_buffer(bytes: usize, max_buffer: u64) -> Result<(), RecurloopError> {
    if u64_len(bytes)? > max_buffer {
        return Err(RecurloopError::Overflow {
            what: "metal buffer length",
        });
    }
    Ok(())
}

/// Bytes of an engine's three fixed buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FixedLens {
    /// Packed projections.
    packed: usize,
    /// Retained `f32` tensors, the initial-state bank included.
    retained: usize,
    /// Activation workspace.
    act: usize,
}

/// Each fixed buffer's exact length from the layout math alone, refused
/// past Metal's largest buffer (or, for the retained tensors, past
/// `u32::MAX` elements) before the checkpoint is packed on the host or
/// anything is allocated.
fn admit_fixed(
    cfg: &RecurloopConfig,
    precision: WeightPrecision,
    max_buffer: u64,
) -> Result<FixedLens, RecurloopError> {
    let bytes = |value: u64| {
        usize::try_from(value).map_err(|_| RecurloopError::Overflow {
            what: "metal buffer length",
        })
    };
    let lens = FixedLens {
        packed: bytes(packing::dense_bytes(cfg, precision)?)?,
        retained: bytes(packing::retained_bytes(cfg)?)?,
        act: bytes(packing::scratch_bytes(cfg)?)?,
    };
    for len in [lens.packed, lens.retained, lens.act] {
        admit_buffer(len, max_buffer)?;
    }
    Ok(lens)
}

/// Threads [`cover`] launches for `n` elements.
fn cover_threads(n: u64) -> u64 {
    let block = n.clamp(1, u64::from(COVER_BLOCK));
    n.div_ceil(block).max(1) * block
}

/// Largest thread count, per axis, of any launch a cache of `lanes` lanes and
/// banks of `bank` elements can issue.
///
/// A step's row count is 1 in cached mode and `passes` (the lane count) in
/// full-prefix mode; the feedback gather uses one row fewer. Rows go in grid
/// y for every [`cover`], [`gemv_dims`], and per-head [`one_thread`] launch,
/// and in grid x for the per-row norms. Grid x otherwise holds 32 threads per
/// output row of a product (width, KV width, MLP width, vocabulary), one per
/// head, KV head or router column, or the [`cover`] threads of a row, a
/// flattened row span, or a bank clear chunk. Grid z is always 1.
fn launch_extent(cfg: &RecurloopConfig, lanes: u64, bank: u64) -> Result<[u64; 3], RecurloopError> {
    let geom = geom_of(cfg)?;
    let rows = lanes.max(1);
    let span = u64::from(geom.d.max(geom.mlp).max(geom.kv));
    let products = u64::from(geom.d.max(geom.kv).max(geom.mlp).max(geom.vocab));
    let x = [
        products * u64::from(GEMV_BLOCK),
        cover_threads(span),
        u64::from(geom.heads),
        u64::from(geom.kv_heads),
        3,
        rows,
        cover_threads(rows.saturating_mul(span)),
        cover_threads(bank.min(u64::from(FILL_CHUNK))),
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
    let block = n.clamp(1, COVER_BLOCK);
    LaunchDims {
        grid: [n.div_ceil(block).max(1), batch.max(1), 1],
        block: [block, 1, 1],
    }
}

fn one_thread(x: u32, y: u32) -> LaunchDims {
    LaunchDims {
        grid: [x.max(1), y.max(1), 1],
        block: [1, 1, 1],
    }
}

fn gemv_dims(rows: u32, batch: u32) -> LaunchDims {
    LaunchDims {
        grid: [rows.max(1), batch.max(1), 1],
        block: [GEMV_BLOCK, 1, 1],
    }
}

fn as_u32(value: usize) -> Result<u32, RecurloopError> {
    u32::try_from(value).map_err(|_| RecurloopError::Overflow { what: "launch" })
}

/// Copy `values` into `buf` from element `elem`, a stage at a time.
fn put_f32(buf: &Buffer, elem: u64, values: &[f32]) -> Result<(), RecurloopError> {
    let mut off = byte_off(elem)?;
    let mut bytes = Vec::with_capacity(values.len().min(STAGE).saturating_mul(4));
    for chunk in values.chunks(STAGE) {
        bytes.clear();
        for value in chunk {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        buf.upload_at(off, &bytes).map_err(device_err)?;
        off = off
            .checked_add(bytes.len())
            .ok_or(RecurloopError::Overflow {
                what: "byte offset",
            })?;
    }
    Ok(())
}

/// Read `n` elements of `buf` from element `elem`, a stage at a time.
fn get_f32(buf: &Buffer, elem: u64, n: u64) -> Result<Vec<f32>, RecurloopError> {
    let count = usize::try_from(n).map_err(|_| RecurloopError::Overflow {
        what: "byte offset",
    })?;
    let mut off = byte_off(elem)?;
    let mut out = Vec::with_capacity(count);
    let mut bytes = vec![0_u8; count.min(STAGE).saturating_mul(4)];
    let mut left = count;
    while left > 0 {
        let take = left.min(STAGE);
        let window = &mut bytes[..take * 4];
        buf.download_at(off, window).map_err(device_err)?;
        let (words, _) = window.as_chunks::<4>();
        out.extend(words.iter().map(|word| f32::from_le_bytes(*word)));
        off = off.checked_add(take * 4).ok_or(RecurloopError::Overflow {
            what: "byte offset",
        })?;
        left -= take;
    }
    Ok(out)
}

fn missing_kernel() -> RecurloopError {
    RecurloopError::Device {
        detail: "missing kernel".into(),
    }
}

#[allow(
    clippy::needless_pass_by_value,
    reason = "map_err passes the Metal refusal by value"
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

/// Refuse a cache whose banks a failed reset, restore or row write may
/// have left part-written.
fn whole(cache: &MetalCache) -> Result<(), RecurloopError> {
    if cache.tainted {
        return Err(RecurloopError::Device {
            detail: "a failed device write left this cache's banks incomplete; \
                     reset it, or restore a snapshot onto it, first"
                .into(),
        });
    }
    Ok(())
}

fn room(cache: &MetalCache, extra: usize) -> Result<(), RecurloopError> {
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

fn push_token(cache: &mut MetalCache, token: u32) -> Result<(), RecurloopError> {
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
/// kernels as `uint` scalars. KV writes, attention and key scaling flatten
/// their index in 64 bits, and [`fill_chunks`] clears any `u64` length, so a
/// KV bank may hold `2^32` or more elements. The hidden bank is held to
/// `2^32` elements, the bound the PTX gather has, so a cache admitted here
/// is admitted by the CUDA engine's layout check as well.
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
    cache: &MetalCache,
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
    cache: &MetalCache,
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
#[path = "tests_metal.rs"]
mod tests;
