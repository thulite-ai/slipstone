//! Checked KV arena. One lane is one pass bank. Slots are linear in
//! `(section, iteration, block)` and never alias across lanes.
#![forbid(unsafe_code)]
#![allow(
    clippy::indexing_slicing,
    clippy::missing_panics_doc,
    reason = "every slice starts at a checked offset and ends inside its bank"
)]

use core::ops::Range;

use super::config::{DecodeMode, RecurloopConfig, RecurloopError, mul_usize, u64_len};

/// Which stage a KV slot belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvSection {
    /// Prelude block. The index is the block inside the stage.
    Prelude,
    /// Core block at this iteration. Iterations do not share slots.
    Core(usize),
    /// Coda block.
    Coda,
}

/// Map `(section, block)` onto `0..(1 + T + 1) * ℓ`.
///
/// # Errors
///
/// Returns [`RecurloopError::OutOfRange`] when the block or the core iteration
/// is outside the config, and [`RecurloopError::Overflow`] when the index does
/// not fit.
pub fn slot_index(
    cfg: &RecurloopConfig,
    section: KvSection,
    block: usize,
) -> Result<usize, RecurloopError> {
    cfg.validate()?;
    if block >= cfg.stage_depth {
        return Err(out("block", block, cfg.stage_depth));
    }
    let ell = cfg.stage_depth;
    match section {
        KvSection::Prelude => Ok(block),
        KvSection::Core(iteration) => {
            if iteration >= cfg.core_iterations {
                return Err(out("core iteration", iteration, cfg.core_iterations));
            }
            let core = mul_usize("core slot", iteration, ell)?
                .checked_add(ell)
                .and_then(|base| base.checked_add(block))
                .ok_or(RecurloopError::Overflow { what: "core slot" })?;
            Ok(core)
        }
        KvSection::Coda => {
            let base = mul_usize("coda base", cfg.core_iterations, ell)?.checked_add(ell);
            base.and_then(|value| value.checked_add(block))
                .ok_or(RecurloopError::Overflow { what: "coda slot" })
        }
    }
}

/// Host KV, token cursor, and per-lane final hiddens for one request.
#[derive(Clone, Debug)]
pub struct KvArena {
    mode: DecodeMode,
    capacity: usize,
    lanes: usize,
    slots: usize,
    kv_heads: usize,
    head_dim: usize,
    hidden: usize,
    stage_depth: usize,
    core_iterations: usize,
    passes: usize,
    prompt_split: bool,
    effective_loopcd: Option<(u32, u32)>,
    cursor: usize,
    /// SHA-256 of the core initial state that committed tokens were built with.
    ///
    /// `None` until a model binds a bank. [`Self::reset`] keeps the binding.
    init_fingerprint: Option<[u8; 32]>,
    tokens: Vec<u32>,
    k: Vec<f32>,
    v: Vec<f32>,
    hiddens: Vec<f32>,
}

impl KvArena {
    /// Allocate zeroed banks. `capacity` must be in `1..=max_position_embeddings`.
    ///
    /// # Errors
    ///
    /// Returns [`RecurloopError`] when the config is invalid, the capacity is
    /// illegal, the byte product overflows, or the lane ranges are not disjoint.
    pub fn try_new(
        cfg: &RecurloopConfig,
        mode: DecodeMode,
        capacity: usize,
    ) -> Result<Self, RecurloopError> {
        let elem = u64_len(capacity)?;
        // Gate the allocation on the same overflow and capacity checks as the
        // public byte estimate. Four bytes is one stored f32.
        let _bytes = cfg.estimate_kv_bytes(elem, mode, 4)?;
        let lanes = cfg.kv_lanes(mode);
        let slots = cfg.slots_per_lane()?;
        let per_pos = mul_usize("kv position", cfg.num_kv_heads, cfg.head_dim)?;
        let per_slot = mul_usize("kv slot", capacity, per_pos)?;
        let per_lane = mul_usize("kv lane", slots, per_slot)?;
        let kv_len = mul_usize("kv storage", lanes, per_lane)?;
        let hidden_lane = mul_usize("hidden lane", capacity, cfg.hidden_size)?;
        let hidden_len = mul_usize("hidden storage", lanes, hidden_lane)?;
        let arena = Self {
            mode,
            capacity,
            lanes,
            slots,
            kv_heads: cfg.num_kv_heads,
            head_dim: cfg.head_dim,
            hidden: cfg.hidden_size,
            stage_depth: cfg.stage_depth,
            core_iterations: cfg.core_iterations,
            passes: cfg.passes,
            prompt_split: cfg.prompt_split_active(),
            effective_loopcd: effective_loopcd_bits(cfg),
            cursor: 0,
            init_fingerprint: None,
            tokens: Vec::new(),
            k: vec![0.0; kv_len],
            v: vec![0.0; kv_len],
            hiddens: vec![0.0; hidden_len],
        };
        arena.audit_lanes()?;
        Ok(arena)
    }

    /// Decode schedule this arena was sized for.
    #[must_use]
    pub const fn mode(&self) -> DecodeMode {
        self.mode
    }

    /// Positions reserved, including those not yet written.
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

    /// Key and value heads stored in each slot.
    #[must_use]
    pub const fn kv_heads(&self) -> usize {
        self.kv_heads
    }

    /// Per-head width stored in each slot.
    #[must_use]
    pub const fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Width of one committed hidden.
    #[must_use]
    pub const fn hidden_width(&self) -> usize {
        self.hidden
    }

    /// Blocks in each stage. Part of the snapshot identity.
    #[must_use]
    pub const fn stage_depth(&self) -> usize {
        self.stage_depth
    }

    /// Core iterations. Part of the snapshot identity.
    #[must_use]
    pub const fn core_iterations(&self) -> usize {
        self.core_iterations
    }

    /// Horizontal passes. Part of the snapshot identity.
    ///
    /// Cached mode still stores one lane. The pass count stays on the arena so
    /// a different `K` cannot restore onto it.
    #[must_use]
    pub const fn passes(&self) -> usize {
        self.passes
    }

    /// Whether `Prompt-Split` is active for this arena. Part of the snapshot identity.
    #[must_use]
    pub(crate) const fn prompt_split(&self) -> bool {
        self.prompt_split
    }

    /// Effective `(omega_bits, eps_bits)` when `LoopCD-Hidden` is active, else `None`.
    #[must_use]
    pub(crate) const fn effective_loopcd(&self) -> Option<(u32, u32)> {
        self.effective_loopcd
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

    /// Independent copy of the cursor, tokens, KV, hiddens, and initial-state binding.
    #[must_use]
    pub fn fork(&self) -> Self {
        self.clone()
    }

    /// Drop committed tokens and zero every bank.
    ///
    /// The initial-state binding stays. A snapshot taken under that bank still
    /// matches until a different bank is installed.
    pub fn reset(&mut self) {
        self.cursor = 0;
        self.tokens.clear();
        self.k.fill(0.0);
        self.v.fill(0.0);
        self.hiddens.fill(0.0);
    }

    /// Digest of the core initial state bound to this arena, if any.
    #[must_use]
    pub(crate) fn initial_fingerprint(&self) -> Option<[u8; 32]> {
        self.init_fingerprint
    }

    /// Record the core initial state that the next committed tokens belong to.
    pub(crate) fn set_initial_fingerprint(&mut self, fingerprint: [u8; 32]) {
        self.init_fingerprint = Some(fingerprint);
    }

    /// Replace this arena with `snapshot` only when the layout and initial state match.
    ///
    /// # Errors
    ///
    /// Returns [`RecurloopError::Lane`] when the mode, stage map, pass count,
    /// head shape, capacity, or storage length differs. Equal slot counts are
    /// not enough: depth 2 with one core iteration and depth 1 with four
    /// iterations both have six slots and must not restore onto each other.
    /// Two bound arenas whose initial-state digests differ are also refused,
    /// and this arena is left unchanged. An unbound arena adopts the snapshot's
    /// digest.
    pub fn restore(&mut self, snapshot: &Self) -> Result<(), RecurloopError> {
        if !self.same_identity(snapshot) {
            return Err(RecurloopError::Lane {
                detail: "refusing to restore a snapshot onto a different layout".to_owned(),
            });
        }
        if let (Some(current), Some(saved)) = (self.init_fingerprint, snapshot.init_fingerprint)
            && current != saved
        {
            return Err(RecurloopError::Lane {
                detail: "refusing to restore a snapshot built under a different initial state"
                    .to_owned(),
            });
        }
        self.cursor = snapshot.cursor;
        self.tokens.clone_from(&snapshot.tokens);
        self.k.clone_from(&snapshot.k);
        self.v.clone_from(&snapshot.v);
        self.hiddens.clone_from(&snapshot.hiddens);
        self.init_fingerprint = snapshot.init_fingerprint;
        self.audit_lanes()
    }

    fn same_identity(&self, other: &Self) -> bool {
        self.mode == other.mode
            && self.capacity == other.capacity
            && self.lanes == other.lanes
            && self.slots == other.slots
            && self.kv_heads == other.kv_heads
            && self.head_dim == other.head_dim
            && self.hidden == other.hidden
            && self.stage_depth == other.stage_depth
            && self.core_iterations == other.core_iterations
            && self.passes == other.passes
            && self.prompt_split == other.prompt_split
            && self.effective_loopcd == other.effective_loopcd
            && self.k.len() == other.k.len()
            && self.v.len() == other.v.len()
            && self.hiddens.len() == other.hiddens.len()
    }

    /// Confirm lane ranges abut, cover each bank, and do not overlap.
    ///
    /// # Errors
    ///
    /// Returns [`RecurloopError::Lane`] when any two lanes share an element.
    pub fn audit_lanes(&self) -> Result<(), RecurloopError> {
        let span = self.lane_span()?;
        if span == 0 {
            return Err(RecurloopError::Lane {
                detail: "a lane span of zero would alias every lane".to_owned(),
            });
        }
        let total = mul_usize("lane cover", self.lanes, span)?;
        if total != self.k.len() || self.k.len() != self.v.len() {
            return Err(RecurloopError::Lane {
                detail: "kv storage is not one disjoint span per lane".to_owned(),
            });
        }
        for left in 0..self.lanes {
            let left_range = self.lane_range(left)?;
            for right in left.saturating_add(1)..self.lanes {
                let right_range = self.lane_range(right)?;
                let overlaps =
                    left_range.start < right_range.end && right_range.start < left_range.end;
                if overlaps {
                    return Err(RecurloopError::Lane {
                        detail: format!("lanes {left} and {right} alias"),
                    });
                }
            }
        }
        Ok(())
    }

    /// Copy one lane's K and V into another. The same lane is refused.
    ///
    /// # Errors
    ///
    /// Returns [`RecurloopError::Lane`] when `dst == src`, and
    /// [`RecurloopError::OutOfRange`] when either lane is outside the arena.
    pub fn copy_lane_kv(&mut self, dst: usize, src: usize) -> Result<(), RecurloopError> {
        if dst == src {
            return Err(RecurloopError::Lane {
                detail: "refusing to alias a lane onto itself".to_owned(),
            });
        }
        let src_range = self.lane_range(src)?;
        let dst_range = self.lane_range(dst)?;
        let k_src = self.k[src_range.clone()].to_vec();
        let v_src = self.v[src_range].to_vec();
        self.k[dst_range.clone()].copy_from_slice(&k_src);
        self.v[dst_range].copy_from_slice(&v_src);
        Ok(())
    }

    /// Copy K and V rows `rows` within `lane` from `src_slot` into `dst_slot`.
    ///
    /// Used by `Prompt-Split` to copy-fork `Core(0)` prompt KV into `Core(1..T)`
    /// without recomputing prompt core iterations.
    ///
    /// # Errors
    ///
    /// Returns [`RecurloopError::Lane`] when `dst_slot == src_slot`, and
    /// [`RecurloopError::OutOfRange`] when `lane`, either slot, or `rows` is
    /// outside the arena bounds.
    pub fn copy_slot_rows(
        &mut self,
        lane: usize,
        dst_slot: usize,
        src_slot: usize,
        rows: Range<usize>,
    ) -> Result<(), RecurloopError> {
        if dst_slot == src_slot {
            return Err(RecurloopError::Lane {
                detail: "refusing to copy a KV slot onto itself".to_owned(),
            });
        }
        if lane >= self.lanes {
            return Err(out("lane", lane, self.lanes));
        }
        if dst_slot >= self.slots {
            return Err(out("slot", dst_slot, self.slots));
        }
        if src_slot >= self.slots {
            return Err(out("slot", src_slot, self.slots));
        }
        if rows.start > rows.end || rows.end > self.capacity {
            return Err(out("position", rows.end, self.capacity));
        }
        let count = rows.end.saturating_sub(rows.start);
        if count == 0 {
            return self.audit_lanes();
        }
        let per_pos = self.pos_span()?;
        let len = mul_usize("slot row copy", count, per_pos)?;
        let src_start = self.kv_offset(lane, src_slot, rows.start)?;
        let dst_start = self.kv_offset(lane, dst_slot, rows.start)?;
        let src_end = src_start
            .checked_add(len)
            .ok_or(RecurloopError::Overflow { what: "slot copy" })?;
        let dst_end = dst_start
            .checked_add(len)
            .ok_or(RecurloopError::Overflow { what: "slot copy" })?;
        let k_src = self.k[src_start..src_end].to_vec();
        let v_src = self.v[src_start..src_end].to_vec();
        self.k[dst_start..dst_end].copy_from_slice(&k_src);
        self.v[dst_start..dst_end].copy_from_slice(&v_src);
        self.audit_lanes()
    }

    /// Final hidden committed for `lane` at `pos`.
    ///
    /// # Errors
    ///
    /// Returns [`RecurloopError::OutOfRange`] when the lane or position is not
    /// a committed token.
    pub fn hidden(&self, lane: usize, pos: usize) -> Result<Vec<f32>, RecurloopError> {
        let start = self.hidden_offset(lane, pos, true)?;
        let end = start.saturating_add(self.hidden);
        Ok(self.hiddens[start..end].to_vec())
    }

    /// Overwrite a committed hidden. Used to show feedback masking.
    ///
    /// # Errors
    ///
    /// Returns [`RecurloopError`] when the lane, position, or length is wrong.
    pub fn write_hidden(
        &mut self,
        lane: usize,
        pos: usize,
        values: &[f32],
    ) -> Result<(), RecurloopError> {
        self.put_hidden(lane, pos, values, true)
    }

    pub(crate) fn store_hidden(
        &mut self,
        lane: usize,
        pos: usize,
        values: &[f32],
    ) -> Result<(), RecurloopError> {
        self.put_hidden(lane, pos, values, false)
    }

    fn put_hidden(
        &mut self,
        lane: usize,
        pos: usize,
        values: &[f32],
        committed_only: bool,
    ) -> Result<(), RecurloopError> {
        if values.len() != self.hidden {
            return Err(RecurloopError::Shape {
                detail: format!(
                    "hidden length {} does not equal {}",
                    values.len(),
                    self.hidden
                ),
            });
        }
        let start = self.hidden_offset(lane, pos, committed_only)?;
        let end = start.saturating_add(self.hidden);
        self.hiddens[start..end].copy_from_slice(values);
        Ok(())
    }

    /// Multiply every key element at one position by `factor`.
    ///
    /// # Errors
    ///
    /// Returns [`RecurloopError::OutOfRange`] when the lane, slot, or position
    /// is outside the arena.
    pub fn scale_k(
        &mut self,
        lane: usize,
        slot: usize,
        pos: usize,
        factor: f32,
    ) -> Result<(), RecurloopError> {
        let row = self.kv_offset(lane, slot, pos)?;
        let span = self.pos_span()?;
        for value in &mut self.k[row..row.saturating_add(span)] {
            *value = super::num::narrow(f64::from(*value) * f64::from(factor));
        }
        Ok(())
    }

    pub(crate) fn read_k(
        &self,
        lane: usize,
        slot: usize,
        pos: usize,
    ) -> Result<Vec<f32>, RecurloopError> {
        self.read_row(&self.k, lane, slot, pos)
    }

    pub(crate) fn read_v(
        &self,
        lane: usize,
        slot: usize,
        pos: usize,
    ) -> Result<Vec<f32>, RecurloopError> {
        self.read_row(&self.v, lane, slot, pos)
    }

    pub(crate) fn write_k(
        &mut self,
        lane: usize,
        slot: usize,
        pos: usize,
        values: &[f32],
    ) -> Result<(), RecurloopError> {
        let start = self.row_start(lane, slot, pos, values.len())?;
        let end = start.saturating_add(values.len());
        self.k[start..end].copy_from_slice(values);
        Ok(())
    }

    pub(crate) fn write_v(
        &mut self,
        lane: usize,
        slot: usize,
        pos: usize,
        values: &[f32],
    ) -> Result<(), RecurloopError> {
        let start = self.row_start(lane, slot, pos, values.len())?;
        let end = start.saturating_add(values.len());
        self.v[start..end].copy_from_slice(values);
        Ok(())
    }

    pub(crate) fn push_token(&mut self, token: u32) -> Result<(), RecurloopError> {
        if self.cursor >= self.capacity {
            return Err(out("position", self.cursor, self.capacity));
        }
        self.tokens.push(token);
        self.cursor = self.cursor.saturating_add(1);
        Ok(())
    }

    fn read_row(
        &self,
        bank: &[f32],
        lane: usize,
        slot: usize,
        pos: usize,
    ) -> Result<Vec<f32>, RecurloopError> {
        let start = self.kv_offset(lane, slot, pos)?;
        let end = start.saturating_add(self.pos_span()?);
        Ok(bank[start..end].to_vec())
    }

    fn row_start(
        &self,
        lane: usize,
        slot: usize,
        pos: usize,
        len: usize,
    ) -> Result<usize, RecurloopError> {
        let span = self.pos_span()?;
        if len != span {
            return Err(RecurloopError::Shape {
                detail: format!("kv row {len} does not equal {span}"),
            });
        }
        self.kv_offset(lane, slot, pos)
    }

    fn pos_span(&self) -> Result<usize, RecurloopError> {
        mul_usize("kv position", self.kv_heads, self.head_dim)
    }

    fn lane_span(&self) -> Result<usize, RecurloopError> {
        let per_slot = mul_usize("kv slot", self.capacity, self.pos_span()?)?;
        mul_usize("kv lane", self.slots, per_slot)
    }

    fn lane_range(&self, lane: usize) -> Result<Range<usize>, RecurloopError> {
        if lane >= self.lanes {
            return Err(out("lane", lane, self.lanes));
        }
        let span = self.lane_span()?;
        let start = mul_usize("lane offset", lane, span)?;
        let end = start
            .checked_add(span)
            .ok_or(RecurloopError::Overflow { what: "lane end" })?;
        Ok(start..end)
    }

    fn kv_offset(&self, lane: usize, slot: usize, pos: usize) -> Result<usize, RecurloopError> {
        if lane >= self.lanes {
            return Err(out("lane", lane, self.lanes));
        }
        if slot >= self.slots {
            return Err(out("slot", slot, self.slots));
        }
        if pos >= self.capacity {
            return Err(out("position", pos, self.capacity));
        }
        let span = self.lane_span()?;
        let per_pos = self.pos_span()?;
        let per_slot = mul_usize("kv slot", self.capacity, per_pos)?;
        let lane_off = mul_usize("lane offset", lane, span)?;
        let slot_off = mul_usize("slot offset", slot, per_slot)?;
        let pos_off = mul_usize("position offset", pos, per_pos)?;
        lane_off
            .checked_add(slot_off)
            .and_then(|value| value.checked_add(pos_off))
            .ok_or(RecurloopError::Overflow { what: "kv offset" })
    }

    fn hidden_offset(
        &self,
        lane: usize,
        pos: usize,
        committed_only: bool,
    ) -> Result<usize, RecurloopError> {
        if lane >= self.lanes {
            return Err(out("lane", lane, self.lanes));
        }
        if pos >= self.capacity || (committed_only && pos >= self.cursor) {
            let limit = if committed_only {
                self.cursor
            } else {
                self.capacity
            };
            return Err(out("position", pos, limit));
        }
        let row = mul_usize("hidden row", self.capacity, self.hidden)?;
        let lane_off = mul_usize("hidden lane", lane, row)?;
        let pos_off = mul_usize("hidden position", pos, self.hidden)?;
        lane_off
            .checked_add(pos_off)
            .ok_or(RecurloopError::Overflow {
                what: "hidden offset",
            })
    }
}

pub(crate) const fn effective_loopcd_bits(cfg: &RecurloopConfig) -> Option<(u32, u32)> {
    if cfg.loopcd_active() {
        Some((cfg.loopcd_omega.to_bits(), cfg.loopcd_eps.to_bits()))
    } else {
        None
    }
}

fn out(what: &'static str, value: usize, limit: usize) -> RecurloopError {
    RecurloopError::OutOfRange {
        what,
        value: u64::try_from(value).unwrap_or(u64::MAX),
        limit: u64::try_from(limit).unwrap_or(u64::MAX),
    }
}
