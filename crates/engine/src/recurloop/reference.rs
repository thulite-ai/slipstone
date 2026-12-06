//! FP32 forward and the two decode schedules.
//!
//! A token starts from embedding `e`. Pass 0, position 0, and the position
//! after `eos_token_id` enter the trunk as `[e, e]`. Any other later pass
//! enters as `[e, e + alpha * RMS(e) * N((U h) * sigmoid(G N(e)))]`, where
//! `h` is the previous position of the previous pass (full prefix) or of this
//! same lane (cached generation). RMS is `sqrt(mean(x^2) + norm_eps)`.
//!
//! The trunk runs `ℓ` prelude blocks, records a weighted `RMSNorm` of each
//! stream, then copies one position-stable initial vector into both streams.
//! Each of the `T` core iterations applies `x <- D x + J(p)` and the shared
//! core blocks. `D`, `J`, the dynamic hyper-connection coefficients, and
//! adjacent-pair rotation stay in f32. Unweighted Q and K normalization uses
//! `f32::EPSILON`. A `C` projection, `ℓ` coda blocks,
//! the sum of the streams, and a final weighted `RMSNorm` produce the hidden
//! state. Logits are that hidden times the tied embedding transpose.
//!
//! Full-prefix recomputation walks passes then positions. Incremental decode
//! walks positions then lanes, forming every lane input before any lane writes
//! its new hidden. Both read the same per-token forward.
#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::integer_division,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::missing_panics_doc,
    reason = "the schedule and the tensor strides are checked before they are indexed"
)]

use super::config::{DecodeMode, RecurloopConfig, RecurloopError, u64_len};
use super::kv::{KvArena, KvSection, effective_loopcd_bits, slot_index};
use super::num;
use super::weights::{self, BlockW, HcW, ModelWeights};
use crate::sha256::Sha256;

/// Intermediate tensors from one captured forward.
///
/// Router read and write are the first attention hyper-connection. `q` and
/// `k` are that attention's post-rotation, unweighted-normalized projections.
/// Core vectors are the streams after each recorded iteration's blocks.
/// `logits` are the captured lane's, which is the lane a sampler reads.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StageProbe {
    /// Router coefficients `A`, stream-major, six values.
    pub router_alpha: Vec<f32>,
    /// Router coefficients `b`, one per stream.
    pub router_beta: Vec<f32>,
    /// Router read `Y = A^T H`, three rows of width `d`.
    pub router_y: Vec<f32>,
    /// Stream 0 after the first router write.
    pub router_s0: Vec<f32>,
    /// Stream 1 after the first router write.
    pub router_s1: Vec<f32>,
    /// Query after adjacent-pair rotation and unweighted `RMSNorm`.
    pub q: Vec<f32>,
    /// Key after the same rotation and normalization. `V` is not rotated.
    pub k: Vec<f32>,
    /// Drive `J(p)` added into stream 0 on every core iteration.
    pub j0: Vec<f32>,
    /// Drive `J(p)` added into stream 1.
    pub j1: Vec<f32>,
    /// Streams after the first core iteration.
    pub core_first_s0: Vec<f32>,
    /// Streams after the first core iteration.
    pub core_first_s1: Vec<f32>,
    /// Streams after the last core iteration.
    pub core_last_s0: Vec<f32>,
    /// Streams after the last core iteration.
    pub core_last_s1: Vec<f32>,
    /// `LoopCD-Hidden` iteration-0 reference streams `[2, d]` (empty when `LoopCD` did not run).
    pub loopcd_s0: Vec<f32>,
    /// `LoopCD-Hidden` pre-RMS-match extrapolation `[2, d]` (empty when `LoopCD` did not run).
    pub loopcd_extrap: Vec<f32>,
    /// `LoopCD-Hidden` post-RMS-match output `[2, d]` (empty when `LoopCD` did not run).
    pub loopcd_out: Vec<f32>,
    /// Streams after the coda, before they are added.
    pub coda_s0: Vec<f32>,
    /// Streams after the coda, before they are added.
    pub coda_s1: Vec<f32>,
    /// Final hidden of the captured lane.
    pub hidden: Vec<f32>,
    /// Logits of the captured lane.
    pub logits: Vec<f32>,
}

/// One token's logits and final hiddens.
#[derive(Clone, Debug, PartialEq)]
pub struct StepResult {
    /// Absolute position in the request.
    pub position: usize,
    /// Token id that was consumed.
    pub token: u32,
    /// Logits of the lane a sampler would read. That is the only lane in
    /// cached mode, and the last lane in full-prefix mode.
    pub logits: Vec<f32>,
    /// Final hidden of the sampled lane.
    pub hidden: Vec<f32>,
    /// Final hidden of every lane, lane 0 first.
    pub lane_hiddens: Vec<Vec<f32>>,
    /// Logits of every lane, lane 0 first.
    pub lane_logits: Vec<Vec<f32>>,
}

/// Synthetic FP32 model: weights, frequencies, decay, and the initial-state bank.
#[derive(Clone, Debug)]
pub struct RecurloopReference {
    cfg: RecurloopConfig,
    weights: ModelWeights,
    init: Vec<f32>,
    init_fingerprint: [u8; 32],
}

struct Forward<'a> {
    kv_lane: usize,
    init_lane: usize,
    pos: usize,
    token: u32,
    prev_token: Option<u32>,
    prev_hidden: Option<&'a [f32]>,
    feedback: bool,
    capture: bool,
    prompt_role: bool,
}

impl RecurloopReference {
    /// Build deterministic weights and a position-stable initial-state bank.
    ///
    /// The initial vector depends on the pass and the absolute position, and
    /// on neither the sequence length nor the order of decode calls.
    ///
    /// # Errors
    ///
    /// Returns [`RecurloopError`] when `cfg` is invalid or a buffer overflows.
    #[must_use = "the model is what the schedules run"]
    pub fn synthetic(cfg: &RecurloopConfig, seed: u64) -> Result<Self, RecurloopError> {
        cfg.validate()?;
        let (weights, init) = weights::synthetic(cfg, seed)?;
        let init_fingerprint = bank_fingerprint(&init);
        Ok(Self {
            cfg: cfg.clone(),
            weights,
            init,
            init_fingerprint,
        })
    }

    /// Install a position- and pass-indexed core initial state.
    ///
    /// `bank` is `[pass, position, hidden]` and holds
    /// `passes * max_position_embeddings * hidden_size` finite values. Both
    /// core streams at that pass and absolute position copy the row. The row
    /// does not depend on sequence length. A rejected bank leaves the previous
    /// state in place. [`Self::synthetic`] still builds a deterministic bank
    /// when the caller does not install one.
    ///
    /// `cache.cursor()` must be zero. Tokens already committed were built with
    /// the previous bank, so a live cache is refused and neither the bank nor
    /// the cache changes. [`KvArena::reset`] clears that cursor and then a new
    /// bank may be installed. The arena stores the SHA-256 of the installed
    /// bank. [`KvArena::restore`] refuses a snapshot whose digest differs.
    ///
    /// # Errors
    ///
    /// Returns [`RecurloopError::Shape`] when the length is wrong, a value is
    /// non-finite, or the cache cursor is past zero, and
    /// [`RecurloopError::Overflow`] when the expected length does not fit.
    pub fn set_initial_state(
        &mut self,
        cache: &mut KvArena,
        bank: &[f32],
    ) -> Result<(), RecurloopError> {
        let row = mul_dim(self.cfg.max_position_embeddings, self.cfg.hidden_size)?;
        let expected = mul_dim(self.cfg.passes, row)?;
        if bank.len() != expected {
            return Err(shape(format!(
                "initial state has {} values, expected {expected}",
                bank.len()
            )));
        }
        if bank.iter().any(|value| !value.is_finite()) {
            return Err(shape("initial state values must be finite"));
        }
        if cache.cursor() > 0 {
            return Err(shape(
                "initial state cannot be replaced while the cache cursor is past zero; reset the cache first",
            ));
        }
        let fingerprint = bank_fingerprint(bank);
        self.init = bank.to_vec();
        self.init_fingerprint = fingerprint;
        cache.set_initial_fingerprint(fingerprint);
        Ok(())
    }

    /// The installed core initial state, `[pass, position, hidden]`.
    #[must_use]
    pub fn initial_state(&self) -> &[f32] {
        &self.init
    }

    /// The config this model was built from.
    #[must_use]
    pub fn config(&self) -> &RecurloopConfig {
        &self.cfg
    }

    /// Synthetic weights, including tensors the device path keeps in `f32`.
    #[must_use]
    pub(crate) fn weights(&self) -> &ModelWeights {
        &self.weights
    }

    /// Replace dense and retained weights. The initial-state bank stays.
    #[allow(
        dead_code,
        reason = "tests install a dequantized checkpoint as the kernel oracle"
    )]
    pub(crate) fn replace_weights(&mut self, weights: ModelWeights) {
        self.weights = weights;
    }

    /// Pack dense projections at `precision`, dequantize them back into a CPU
    /// reference oracle, and return that oracle alongside the packed checkpoint
    /// SHA-256 digest.
    ///
    /// # Errors
    ///
    /// Returns [`RecurloopError`] if packing or dequantization fails.
    pub fn dequantized(
        &self,
        precision: super::packing::WeightPrecision,
    ) -> Result<(Self, [u8; 32]), RecurloopError> {
        let packed = super::packing::PackedWeights::pack(self, precision)?;
        let digest = packed.checkpoint_digest();
        let mut oracle = self.clone();
        oracle.replace_weights(packed.dequantize()?);
        Ok((oracle, digest))
    }

    /// SHA-256 of a core initial-state bank, little-endian `f32` bits.
    #[must_use]
    pub(crate) fn bank_fingerprint(bank: &[f32]) -> [u8; 32] {
        bank_fingerprint(bank)
    }

    /// Second stream after horizontal feedback.
    ///
    /// The result equals the token embedding when feedback is disabled, the
    /// position is zero, the previous token is `eos_token_id`, or there is no
    /// previous hidden.
    ///
    /// # Errors
    ///
    /// Returns [`RecurloopError`] when the token, position, or hidden width is wrong.
    pub fn second_stream(
        &self,
        token: u32,
        prev_hidden: Option<&[f32]>,
        position: usize,
        prev_token: Option<u32>,
        feedback_enabled: bool,
    ) -> Result<Vec<f32>, RecurloopError> {
        let (_first, second) =
            self.mix_streams(token, prev_hidden, position, prev_token, feedback_enabled)?;
        Ok(second)
    }

    /// Run every pass over `tokens` from scratch, pass by pass.
    ///
    /// # Errors
    ///
    /// Returns [`RecurloopError`] when a token or the length is outside the model.
    pub fn recompute_full_prefix(&self, tokens: &[u32]) -> Result<Vec<StepResult>, RecurloopError> {
        self.prepare(tokens)?;
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let mut cache =
            KvArena::try_new(&self.cfg, DecodeMode::FullPrefixParallelKv, tokens.len())?;
        let k = self.cfg.passes;
        let n = tokens.len();
        let mut hiddens = vec![vec![Vec::new(); n]; k];
        let mut logits = vec![vec![Vec::new(); n]; k];
        for pass in 0..k {
            for (t, &token) in tokens.iter().enumerate() {
                let prev_token = if t == 0 { None } else { Some(tokens[t - 1]) };
                let owned = if pass == 0 || t == 0 {
                    None
                } else {
                    Some(hiddens[pass - 1][t - 1].clone())
                };
                let (hidden, row) = self.forward_token(
                    &mut cache,
                    &Forward {
                        kv_lane: pass,
                        init_lane: pass,
                        pos: t,
                        token,
                        prev_token,
                        prev_hidden: owned.as_deref(),
                        feedback: pass > 0,
                        capture: false,
                        prompt_role: false,
                    },
                    &mut None,
                )?;
                hiddens[pass][t] = hidden;
                logits[pass][t] = row;
            }
        }
        let mut steps = Vec::with_capacity(n);
        for t in 0..n {
            let lane_hiddens = hiddens
                .iter()
                .map(|lane| lane[t].clone())
                .collect::<Vec<_>>();
            let lane_logits = logits
                .iter()
                .map(|lane| lane[t].clone())
                .collect::<Vec<_>>();
            steps.push(pack(t, tokens[t], lane_hiddens, lane_logits)?);
        }
        Ok(steps)
    }

    /// Replay the cached schedule without calling [`Self::prefill`] or [`Self::decode_one`].
    ///
    /// The first `prompt_len` tokens run all `passes`. Later tokens are one
    /// rolling lane that continues pass `passes - 1`.
    ///
    /// # Errors
    ///
    /// Returns [`RecurloopError`] when `prompt_len` exceeds `tokens` or a token is illegal.
    pub fn recompute_cached(
        &self,
        tokens: &[u32],
        prompt_len: usize,
    ) -> Result<Vec<StepResult>, RecurloopError> {
        self.prepare(tokens)?;
        if prompt_len > tokens.len() {
            return Err(shape("prompt_len exceeds the token sequence"));
        }
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let mut cache = KvArena::try_new(&self.cfg, DecodeMode::Cached, tokens.len())?;
        let prompt_steps = self.run_cached_prompt(&mut cache, &tokens[..prompt_len])?;
        let mut steps = prompt_steps;
        for t in prompt_len..tokens.len() {
            steps.push(self.roll_cached(&mut cache, tokens, t)?);
        }
        Ok(steps)
    }

    /// Consume a prompt.
    ///
    /// Cached mode requires a cursor of zero and runs every pass, retaining the
    /// last one. Full-prefix mode appends and may be called again for a later chunk.
    ///
    /// # Errors
    ///
    /// Returns [`RecurloopError`] when the cache layout, cursor, capacity, or a
    /// token is wrong.
    pub fn prefill(
        &self,
        cache: &mut KvArena,
        tokens: &[u32],
    ) -> Result<Vec<StepResult>, RecurloopError> {
        self.prepare(tokens)?;
        Self::room(cache, tokens.len())?;
        match cache.mode() {
            DecodeMode::Cached => {
                self.ensure(cache, DecodeMode::Cached)?;
                if cache.cursor() != 0 {
                    return Err(shape(
                        "cached prompt prefill runs once; reset the cache first",
                    ));
                }
                if tokens.is_empty() {
                    return Ok(Vec::new());
                }
                self.admit_initial_state(cache)?;
                self.run_cached_prompt(cache, tokens)
            }
            DecodeMode::FullPrefixParallelKv => {
                self.ensure(cache, DecodeMode::FullPrefixParallelKv)?;
                if tokens.is_empty() {
                    return Ok(Vec::new());
                }
                self.admit_initial_state(cache)?;
                let mut steps = Vec::with_capacity(tokens.len());
                for &token in tokens {
                    steps.push(self.step_full(cache, token, &mut None, false, true)?);
                }
                if self.cfg.prompt_split_active() && cache.cursor() > 0 {
                    self.copy_prompt_core_slots(cache, 0..cache.lanes(), 0..cache.cursor())?;
                }
                Ok(steps)
            }
        }
    }

    /// Append one token.
    ///
    /// Full-prefix mode runs every lane and returns the last lane. Cached mode
    /// runs one pass on the retained bank.
    ///
    /// # Errors
    ///
    /// Returns [`RecurloopError`] when the cache is full, the layout disagrees,
    /// or the token is outside the vocabulary.
    pub fn decode_one(
        &self,
        cache: &mut KvArena,
        token: u32,
    ) -> Result<StepResult, RecurloopError> {
        self.decode_one_with(cache, token, &mut None)
    }

    /// Append one token and return the sampled lane's intermediate tensors.
    ///
    /// The probe is the first attention hyper-connection, that attention's
    /// rotated query and key, both core drives, the streams after the first
    /// and last core iteration, the coda streams, and the sampled hidden and
    /// logits. Full-prefix mode records the last lane. Cached mode records
    /// its only lane.
    ///
    /// # Errors
    ///
    /// Returns [`RecurloopError`] when the cache is full, the layout disagrees,
    /// or the token is outside the vocabulary.
    pub fn decode_one_probed(
        &self,
        cache: &mut KvArena,
        token: u32,
    ) -> Result<(StepResult, StageProbe), RecurloopError> {
        let mut probe = Some(StageProbe::default());
        let step = self.decode_one_with(cache, token, &mut probe)?;
        Ok((step, probe.unwrap_or_default()))
    }

    fn decode_one_with(
        &self,
        cache: &mut KvArena,
        token: u32,
        probe: &mut Option<StageProbe>,
    ) -> Result<StepResult, RecurloopError> {
        self.prepare(&[token])?;
        self.ensure(cache, cache.mode())?;
        self.admit_initial_state(cache)?;
        Self::room(cache, 1)?;
        let capture = probe.is_some();
        match cache.mode() {
            DecodeMode::FullPrefixParallelKv => self.step_full(cache, token, probe, capture, false),
            DecodeMode::Cached => {
                let pos = cache.cursor();
                let prev_token = cache.tokens().last().copied();
                let owned = if pos == 0 {
                    None
                } else {
                    Some(cache.hidden(0, pos - 1)?)
                };
                let (hidden, logits) = self.forward_token(
                    cache,
                    &Forward {
                        kv_lane: 0,
                        init_lane: self.cfg.passes - 1,
                        pos,
                        token,
                        prev_token,
                        prev_hidden: owned.as_deref(),
                        feedback: true,
                        capture,
                        prompt_role: false,
                    },
                    probe,
                )?;
                cache.store_hidden(0, pos, &hidden)?;
                cache.push_token(token)?;
                pack(pos, token, vec![hidden], vec![logits])
            }
        }
    }

    fn roll_cached(
        &self,
        cache: &mut KvArena,
        tokens: &[u32],
        pos: usize,
    ) -> Result<StepResult, RecurloopError> {
        self.admit_initial_state(cache)?;
        let token = tokens[pos];
        let prev_token = if pos == 0 {
            None
        } else {
            Some(tokens[pos - 1])
        };
        let owned = if pos == 0 {
            None
        } else {
            Some(cache.hidden(0, pos - 1)?)
        };
        let (hidden, logits) = self.forward_token(
            cache,
            &Forward {
                kv_lane: 0,
                init_lane: self.cfg.passes - 1,
                pos,
                token,
                prev_token,
                prev_hidden: owned.as_deref(),
                feedback: true,
                capture: false,
                prompt_role: false,
            },
            &mut None,
        )?;
        cache.store_hidden(0, pos, &hidden)?;
        cache.push_token(token)?;
        pack(pos, token, vec![hidden], vec![logits])
    }

    fn run_cached_prompt(
        &self,
        cache: &mut KvArena,
        tokens: &[u32],
    ) -> Result<Vec<StepResult>, RecurloopError> {
        self.ensure(cache, DecodeMode::Cached)?;
        self.admit_initial_state(cache)?;
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let mut previous: Vec<Vec<f32>> = Vec::new();
        let mut last = Vec::new();
        for pass in 0..self.cfg.passes {
            let mut current = Vec::with_capacity(tokens.len());
            let mut steps = Vec::with_capacity(tokens.len());
            for (t, &token) in tokens.iter().enumerate() {
                let prev_token = if t == 0 { None } else { Some(tokens[t - 1]) };
                let owned = if pass == 0 || t == 0 {
                    None
                } else {
                    Some(previous[t - 1].clone())
                };
                let (hidden, logits) = self.forward_token(
                    cache,
                    &Forward {
                        kv_lane: 0,
                        init_lane: pass,
                        pos: t,
                        token,
                        prev_token,
                        prev_hidden: owned.as_deref(),
                        feedback: pass > 0,
                        capture: false,
                        prompt_role: true,
                    },
                    &mut None,
                )?;
                current.push(hidden.clone());
                steps.push(pack(t, token, vec![hidden], vec![logits])?);
            }
            previous = current;
            last = steps;
        }
        for (t, hidden) in previous.iter().enumerate() {
            cache.store_hidden(0, t, hidden)?;
            cache.push_token(tokens[t])?;
        }
        if self.cfg.prompt_split_active() {
            self.copy_prompt_core_slots(cache, 0..1, 0..tokens.len())?;
        }
        Ok(last)
    }

    fn copy_prompt_core_slots(
        &self,
        cache: &mut KvArena,
        lanes: core::ops::Range<usize>,
        rows: core::ops::Range<usize>,
    ) -> Result<(), RecurloopError> {
        for lane in lanes {
            for iter in 1..self.cfg.core_iterations {
                for block in 0..self.cfg.stage_depth {
                    let src = slot_index(&self.cfg, KvSection::Core(0), block)?;
                    let dst = slot_index(&self.cfg, KvSection::Core(iter), block)?;
                    cache.copy_slot_rows(lane, dst, src, rows.clone())?;
                }
            }
        }
        Ok(())
    }

    fn step_full(
        &self,
        cache: &mut KvArena,
        token: u32,
        probe: &mut Option<StageProbe>,
        capture: bool,
        prompt_role: bool,
    ) -> Result<StepResult, RecurloopError> {
        self.ensure(cache, DecodeMode::FullPrefixParallelKv)?;
        let pos = cache.cursor();
        let prev_token = cache.tokens().last().copied();
        let mut carried = Vec::with_capacity(cache.lanes());
        for lane in 0..cache.lanes() {
            if lane == 0 || pos == 0 {
                carried.push(None);
            } else {
                carried.push(Some(cache.hidden(lane - 1, pos - 1)?));
            }
        }
        let mut lane_hiddens = Vec::with_capacity(carried.len());
        let mut lane_logits = Vec::with_capacity(carried.len());
        for (lane, prev) in carried.iter().enumerate() {
            let (hidden, logits) = self.forward_token(
                cache,
                &Forward {
                    kv_lane: lane,
                    init_lane: lane,
                    pos,
                    token,
                    prev_token,
                    prev_hidden: prev.as_deref(),
                    feedback: lane > 0,
                    capture: capture && lane + 1 == carried.len(),
                    prompt_role,
                },
                probe,
            )?;
            lane_hiddens.push(hidden);
            lane_logits.push(logits);
        }
        for (lane, hidden) in lane_hiddens.iter().enumerate() {
            cache.store_hidden(lane, pos, hidden)?;
        }
        cache.push_token(token)?;
        pack(pos, token, lane_hiddens, lane_logits)
    }

    fn forward_token(
        &self,
        cache: &mut KvArena,
        step: &Forward<'_>,
        probe: &mut Option<StageProbe>,
    ) -> Result<(Vec<f32>, Vec<f32>), RecurloopError> {
        let (mut s0, mut s1) = self.mix_streams(
            step.token,
            step.prev_hidden,
            step.pos,
            step.prev_token,
            step.feedback,
        )?;
        let ell = self.cfg.stage_depth;
        for block in 0..ell {
            let slot = slot_index(&self.cfg, KvSection::Prelude, block)?;
            apply_block(
                &self.cfg,
                &self.weights.freqs,
                &mut s0,
                &mut s1,
                &self.weights.prelude[block],
                &mut SlotWrite {
                    cache,
                    lane: step.kv_lane,
                    slot,
                    pos: step.pos,
                },
                step.capture,
                probe,
            )?;
        }
        let p0 = num::rms_weighted(&s0, &self.weights.ln_prelude, self.cfg.norm_eps);
        let p1 = num::rms_weighted(&s1, &self.weights.ln_prelude, self.cfg.norm_eps);
        let init = self.init_row(step.init_lane, step.pos)?.to_vec();
        s0.clone_from(&init);
        s1.clone_from(&init);
        let j0 = self.drive(&p0);
        let j1 = self.drive(&p1);
        note_vec(step.capture, probe, ProbeField::J0, &j0);
        note_vec(step.capture, probe, ProbeField::J1, &j1);
        let core_iters = if step.prompt_role && self.cfg.prompt_split_active() {
            1
        } else {
            self.cfg.core_iterations
        };
        let run_loopcd = core_iters >= 2 && self.cfg.loopcd_active();
        let mut s0_ref: Option<Vec<f32>> = None;
        let mut s1_ref: Option<Vec<f32>> = None;
        for iter in 0..core_iters {
            decay_into(&mut s0, &self.weights.decay, &j0);
            decay_into(&mut s1, &self.weights.decay, &j1);
            for block in 0..ell {
                let slot = slot_index(&self.cfg, KvSection::Core(iter), block)?;
                apply_block(
                    &self.cfg,
                    &self.weights.freqs,
                    &mut s0,
                    &mut s1,
                    &self.weights.core[block],
                    &mut SlotWrite {
                        cache,
                        lane: step.kv_lane,
                        slot,
                        pos: step.pos,
                    },
                    step.capture,
                    probe,
                )?;
            }
            let first = iter == 0;
            if first && run_loopcd {
                s0_ref = Some(s0.clone());
                s1_ref = Some(s1.clone());
            }
            note_vec(
                step.capture,
                probe,
                if first {
                    ProbeField::CoreFirst0
                } else {
                    ProbeField::CoreLast0
                },
                &s0,
            );
            note_vec(
                step.capture,
                probe,
                if first {
                    ProbeField::CoreFirst1
                } else {
                    ProbeField::CoreLast1
                },
                &s1,
            );
            if !first || core_iters == 1 {
                note_vec(step.capture, probe, ProbeField::CoreLast0, &s0);
                note_vec(step.capture, probe, ProbeField::CoreLast1, &s1);
            }
        }
        if let (Some(r0), Some(r1)) = (s0_ref, s1_ref) {
            let (e0, out0) =
                num::loopcd_stream(&s0, &r0, self.cfg.loopcd_omega, self.cfg.loopcd_eps);
            let (e1, out1) =
                num::loopcd_stream(&s1, &r1, self.cfg.loopcd_omega, self.cfg.loopcd_eps);
            if step.capture
                && let Some(p) = probe.as_mut()
            {
                p.loopcd_s0.clear();
                p.loopcd_s0.extend_from_slice(&r0);
                p.loopcd_s0.extend_from_slice(&r1);
                p.loopcd_extrap.clear();
                p.loopcd_extrap.extend_from_slice(&e0);
                p.loopcd_extrap.extend_from_slice(&e1);
                p.loopcd_out.clear();
                p.loopcd_out.extend_from_slice(&out0);
                p.loopcd_out.extend_from_slice(&out1);
            }
            s0 = out0;
            s1 = out1;
        }
        let d = self.cfg.hidden_size;
        s0 = num::gemv(&self.weights.c, d, d, &s0);
        s1 = num::gemv(&self.weights.c, d, d, &s1);
        for block in 0..ell {
            let slot = slot_index(&self.cfg, KvSection::Coda, block)?;
            apply_block(
                &self.cfg,
                &self.weights.freqs,
                &mut s0,
                &mut s1,
                &self.weights.coda[block],
                &mut SlotWrite {
                    cache,
                    lane: step.kv_lane,
                    slot,
                    pos: step.pos,
                },
                step.capture,
                probe,
            )?;
        }
        note_vec(step.capture, probe, ProbeField::Coda0, &s0);
        note_vec(step.capture, probe, ProbeField::Coda1, &s1);
        let mut sum = vec![0.0_f32; d];
        for i in 0..d {
            sum[i] = num::narrow(f64::from(s0[i]) + f64::from(s1[i]));
        }
        let hidden = num::rms_weighted(&sum, &self.weights.ln_f, self.cfg.norm_eps);
        let logits = num::gemv(self.logit_matrix(), self.cfg.vocab_size, d, &hidden);
        note_vec(step.capture, probe, ProbeField::Hidden, &hidden);
        note_vec(step.capture, probe, ProbeField::Logits, &logits);
        Ok((hidden, logits))
    }

    fn drive(&self, p: &[f32]) -> Vec<f32> {
        let d = self.cfg.hidden_size;
        let projected = num::gemv(&self.weights.b, d, d, p);
        projected
            .iter()
            .zip(&self.weights.dt)
            .map(|(&value, &step)| num::narrow(f64::from(step) * f64::from(value)))
            .collect()
    }

    fn mix_streams(
        &self,
        token: u32,
        prev_hidden: Option<&[f32]>,
        position: usize,
        prev_token: Option<u32>,
        feedback_enabled: bool,
    ) -> Result<(Vec<f32>, Vec<f32>), RecurloopError> {
        if position >= self.cfg.max_position_embeddings {
            return Err(RecurloopError::OutOfRange {
                what: "position",
                value: u64_len(position)?,
                limit: u64_len(self.cfg.max_position_embeddings)?,
            });
        }
        let embed = self.embed(token)?;
        let use_feedback =
            feedback_enabled && position > 0 && prev_token != Some(self.cfg.eos_token_id);
        let Some(prev) = prev_hidden else {
            return Ok((embed.clone(), embed));
        };
        if !use_feedback {
            return Ok((embed.clone(), embed));
        }
        if prev.len() != self.cfg.hidden_size {
            return Err(shape("feedback hidden has the wrong width"));
        }
        let fused = self.fuse(&embed, prev);
        Ok((embed, fused))
    }

    fn fuse(&self, embed: &[f32], prev: &[f32]) -> Vec<f32> {
        let d = self.cfg.hidden_size;
        let scale = num::rms(embed, self.cfg.norm_eps);
        let normalized = num::normalize(embed, self.cfg.norm_eps);
        let gate = num::gemv(&self.weights.g, d, d, &normalized);
        let carried = num::gemv(&self.weights.u, d, d, prev);
        let mut product = vec![0.0_f32; d];
        for i in 0..d {
            let sig = num::sigmoid(f64::from(gate[i]));
            product[i] = num::narrow(f64::from(carried[i]) * sig);
        }
        let direction = num::normalize(&product, self.cfg.norm_eps);
        let gain = f64::from(self.cfg.feedback_alpha) * scale;
        embed
            .iter()
            .zip(&direction)
            .map(|(&value, &unit)| num::narrow(f64::from(value) + gain * f64::from(unit)))
            .collect()
    }

    fn embed(&self, token: u32) -> Result<Vec<f32>, RecurloopError> {
        let id =
            usize::try_from(token).map_err(|_| RecurloopError::Overflow { what: "token id" })?;
        if id >= self.cfg.vocab_size {
            return Err(shape(format!("token {token} is outside the vocabulary")));
        }
        let d = self.cfg.hidden_size;
        let start = id * d;
        Ok(self.weights.embed[start..start + d].to_vec())
    }

    fn init_row(&self, lane: usize, pos: usize) -> Result<&[f32], RecurloopError> {
        if lane >= self.cfg.passes {
            return Err(RecurloopError::OutOfRange {
                what: "lane",
                value: u64_len(lane)?,
                limit: u64_len(self.cfg.passes)?,
            });
        }
        if pos >= self.cfg.max_position_embeddings {
            return Err(RecurloopError::OutOfRange {
                what: "position",
                value: u64_len(pos)?,
                limit: u64_len(self.cfg.max_position_embeddings)?,
            });
        }
        let d = self.cfg.hidden_size;
        let row = self.cfg.max_position_embeddings * d;
        let start = lane * row + pos * d;
        Ok(&self.init[start..start + d])
    }

    fn logit_matrix(&self) -> &[f32] {
        self.weights
            .lm_head
            .as_deref()
            .unwrap_or(&self.weights.embed)
    }

    fn prepare(&self, tokens: &[u32]) -> Result<(), RecurloopError> {
        if tokens.len() > self.cfg.max_position_embeddings {
            return Err(RecurloopError::Capacity {
                capacity: u64_len(tokens.len())?,
                max_position_embeddings: u64_len(self.cfg.max_position_embeddings)?,
            });
        }
        for &token in tokens {
            let id = usize::try_from(token)
                .map_err(|_| RecurloopError::Overflow { what: "token id" })?;
            if id >= self.cfg.vocab_size {
                return Err(shape(format!("token {token} is outside the vocabulary")));
            }
        }
        Ok(())
    }

    fn room(cache: &KvArena, extra: usize) -> Result<(), RecurloopError> {
        let end = cache
            .cursor()
            .checked_add(extra)
            .ok_or(RecurloopError::Overflow { what: "cursor" })?;
        if end > cache.capacity() {
            return Err(RecurloopError::OutOfRange {
                what: "position",
                value: u64_len(end.saturating_sub(1))?,
                limit: u64_len(cache.capacity())?,
            });
        }
        Ok(())
    }

    /// Bind `cache` to the installed bank, or refuse a live cache bound to another.
    ///
    /// A cursor of zero has no committed tokens, so the cache takes the current
    /// digest. A later cursor must already carry that same digest. Nothing is
    /// written on refusal.
    fn admit_initial_state(&self, cache: &mut KvArena) -> Result<(), RecurloopError> {
        if cache.cursor() == 0 {
            cache.set_initial_fingerprint(self.init_fingerprint);
            return Ok(());
        }
        match cache.initial_fingerprint() {
            Some(found) if found == self.init_fingerprint => Ok(()),
            _ => Err(shape(
                "cache tokens were committed under a different initial state",
            )),
        }
    }

    fn ensure(&self, cache: &KvArena, mode: DecodeMode) -> Result<(), RecurloopError> {
        if cache.mode() != mode
            || cache.passes() != self.cfg.passes
            || cache.stage_depth() != self.cfg.stage_depth
            || cache.core_iterations() != self.cfg.core_iterations
            || cache.lanes() != self.cfg.kv_lanes(mode)
            || cache.slots() != self.cfg.slots_per_lane()?
            || cache.head_dim() != self.cfg.head_dim
            || cache.kv_heads() != self.cfg.num_kv_heads
            || cache.hidden_width() != self.cfg.hidden_size
            || cache.capacity() > self.cfg.max_position_embeddings
            || cache.prompt_split() != self.cfg.prompt_split_active()
            || cache.effective_loopcd() != effective_loopcd_bits(&self.cfg)
        {
            return Err(RecurloopError::Lane {
                detail: "cache layout does not match this model".to_owned(),
            });
        }
        Ok(())
    }
}

struct SlotWrite<'a> {
    cache: &'a mut KvArena,
    lane: usize,
    slot: usize,
    pos: usize,
}

fn apply_block(
    cfg: &RecurloopConfig,
    freqs: &[f32],
    s0: &mut [f32],
    s1: &mut [f32],
    block: &BlockW,
    at: &mut SlotWrite<'_>,
    capture: bool,
    probe: &mut Option<StageProbe>,
) -> Result<(), RecurloopError> {
    hyper(
        cfg,
        s0,
        s1,
        &block.hc_attn,
        &block.norm1,
        capture,
        probe,
        true,
        |y, probe| attend(cfg, freqs, y, block, at, capture, probe),
    )?;
    hyper(
        cfg,
        s0,
        s1,
        &block.hc_mlp,
        &block.norm2,
        capture,
        probe,
        false,
        |y, _probe| Ok(feed_forward(cfg, y, block)),
    )?;
    Ok(())
}

fn hyper<F>(
    cfg: &RecurloopConfig,
    s0: &mut [f32],
    s1: &mut [f32],
    hc: &HcW,
    norm_w: &[f32],
    capture: bool,
    probe: &mut Option<StageProbe>,
    record_router: bool,
    mut sublayer: F,
) -> Result<(), RecurloopError>
where
    F: FnMut(&[f32], &mut Option<StageProbe>) -> Result<Vec<f32>, RecurloopError>,
{
    let d = cfg.hidden_size;
    let z0 = num::layer_norm(s0, &hc.ln_w, &hc.ln_b, cfg.hc_norm_eps);
    let z1 = num::layer_norm(s1, &hc.ln_w, &hc.ln_b, cfg.hc_norm_eps);
    let mut router = [[0.0_f32; 3]; 2];
    let mut beta = [0.0_f32; 2];
    for (stream, z) in [&z0, &z1].into_iter().enumerate() {
        let alpha = num::gemv_right(&hc.dyn_alpha, d, 3, z);
        let beta_raw = num::gemv_right(&hc.dyn_beta, d, 1, z);
        for col in 0..3 {
            router[stream][col] = num::hc_coeff(
                hc.static_alpha[stream * 3 + col],
                hc.alpha_scale,
                alpha[col],
            );
        }
        beta[stream] = num::hc_coeff(hc.static_beta[stream], hc.beta_scale, beta_raw[0]);
    }
    // Y = A^T H in f32. Row 0 feeds the sublayer. Rows 1 and 2 are the residual streams.
    let mut mixed_rows = [vec![0.0_f32; d], vec![0.0_f32; d], vec![0.0_f32; d]];
    for row in 0..3 {
        for col in 0..d {
            mixed_rows[row][col] = num::hc_mix(router[0][row], s0[col], router[1][row], s1[col]);
        }
    }
    if record_router {
        let mut alpha = Vec::with_capacity(6);
        alpha.extend_from_slice(&router[0]);
        alpha.extend_from_slice(&router[1]);
        note_first(capture, probe, ProbeField::RouterAlpha, &alpha);
        note_first(capture, probe, ProbeField::RouterBeta, &beta);
        let mut y = Vec::with_capacity(d.saturating_mul(3));
        for row in &mixed_rows {
            y.extend_from_slice(row);
        }
        note_first(capture, probe, ProbeField::RouterY, &y);
    }
    let normed = num::rms_weighted(&mixed_rows[0], norm_w, cfg.norm_eps);
    let update = sublayer(&normed, probe)?;
    if update.len() != d {
        return Err(shape("a sublayer returned the wrong width"));
    }
    for col in 0..d {
        s0[col] = num::hc_mix(mixed_rows[1][col], 1.0, beta[0], update[col]);
        s1[col] = num::hc_mix(mixed_rows[2][col], 1.0, beta[1], update[col]);
    }
    if record_router {
        note_first(capture, probe, ProbeField::RouterS0, s0);
        note_first(capture, probe, ProbeField::RouterS1, s1);
    }
    Ok(())
}

fn attend(
    cfg: &RecurloopConfig,
    freqs: &[f32],
    input: &[f32],
    block: &BlockW,
    at: &mut SlotWrite<'_>,
    capture: bool,
    probe: &mut Option<StageProbe>,
) -> Result<Vec<f32>, RecurloopError> {
    let width = cfg.hidden_size;
    let kv_width = mul_dim(cfg.num_kv_heads, cfg.head_dim)?;
    let mut query = num::gemv(&block.q, width, width, input);
    let mut key = num::gemv(&block.k, kv_width, width, input);
    let value = num::gemv(&block.v, kv_width, width, input);
    let freq = freq_at(cfg, freqs, at.pos)?;
    num::rope_adjacent(cfg.num_heads, cfg.head_dim, &freq, &mut query);
    num::rope_adjacent(cfg.num_kv_heads, cfg.head_dim, &freq, &mut key);
    num::normalize_qk(&mut query, cfg.num_heads, cfg.head_dim);
    num::normalize_qk(&mut key, cfg.num_kv_heads, cfg.head_dim);
    note_first(capture, probe, ProbeField::Q, &query);
    note_first(capture, probe, ProbeField::K, &key);
    at.cache.write_k(at.lane, at.slot, at.pos, &key)?;
    at.cache.write_v(at.lane, at.slot, at.pos, &value)?;
    let steps = at.pos.checked_add(1).ok_or(RecurloopError::Overflow {
        what: "attention length",
    })?;
    let row_bytes = steps
        .checked_mul(kv_width)
        .ok_or(RecurloopError::Overflow {
            what: "attention rows",
        })?;
    let mut k_rows = vec![0.0_f32; row_bytes];
    let mut v_rows = vec![0.0_f32; row_bytes];
    for time in 0..steps {
        let key_row = at.cache.read_k(at.lane, at.slot, time)?;
        let value_row = at.cache.read_v(at.lane, at.slot, time)?;
        let start = time * kv_width;
        let end = start + kv_width;
        k_rows[start..end].copy_from_slice(&key_row);
        v_rows[start..end].copy_from_slice(&value_row);
    }
    let mixed = num::causal_gqa(
        &query,
        &k_rows,
        &v_rows,
        cfg.num_heads,
        cfg.num_kv_heads,
        cfg.head_dim,
    );
    Ok(num::gemv(&block.o, width, width, &mixed))
}

fn feed_forward(cfg: &RecurloopConfig, x: &[f32], block: &BlockW) -> Vec<f32> {
    let hidden = num::gemv(&block.fc, cfg.mlp_size, cfg.hidden_size, x);
    let activated = hidden
        .iter()
        .map(|&value| {
            let rectified = f64::from(value).max(0.0);
            num::narrow(0.5 * rectified * rectified)
        })
        .collect::<Vec<_>>();
    num::gemv(&block.proj, cfg.hidden_size, cfg.mlp_size, &activated)
}

fn freq_at(cfg: &RecurloopConfig, freqs: &[f32], pos: usize) -> Result<Vec<f32>, RecurloopError> {
    let width = cfg.head_dim;
    let start = pos.checked_mul(width).ok_or(RecurloopError::Overflow {
        what: "frequency offset",
    })?;
    let end = start.checked_add(width).ok_or(RecurloopError::Overflow {
        what: "frequency offset",
    })?;
    if end > freqs.len() {
        return Err(RecurloopError::OutOfRange {
            what: "position",
            value: u64_len(pos)?,
            limit: u64_len(cfg.max_position_embeddings)?,
        });
    }
    Ok(freqs[start..end].to_vec())
}

#[derive(Clone, Copy)]
enum ProbeField {
    RouterAlpha,
    RouterBeta,
    RouterY,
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
    Hidden,
    Logits,
}

fn probe_slot(probe: &mut Option<StageProbe>, field: ProbeField) -> Option<&mut Vec<f32>> {
    let probe = probe.as_mut()?;
    Some(match field {
        ProbeField::RouterAlpha => &mut probe.router_alpha,
        ProbeField::RouterBeta => &mut probe.router_beta,
        ProbeField::RouterY => &mut probe.router_y,
        ProbeField::RouterS0 => &mut probe.router_s0,
        ProbeField::RouterS1 => &mut probe.router_s1,
        ProbeField::Q => &mut probe.q,
        ProbeField::K => &mut probe.k,
        ProbeField::J0 => &mut probe.j0,
        ProbeField::J1 => &mut probe.j1,
        ProbeField::CoreFirst0 => &mut probe.core_first_s0,
        ProbeField::CoreFirst1 => &mut probe.core_first_s1,
        ProbeField::CoreLast0 => &mut probe.core_last_s0,
        ProbeField::CoreLast1 => &mut probe.core_last_s1,
        ProbeField::Coda0 => &mut probe.coda_s0,
        ProbeField::Coda1 => &mut probe.coda_s1,
        ProbeField::Hidden => &mut probe.hidden,
        ProbeField::Logits => &mut probe.logits,
    })
}

fn note_first(capture: bool, probe: &mut Option<StageProbe>, field: ProbeField, values: &[f32]) {
    if !capture {
        return;
    }
    let Some(slot) = probe_slot(probe, field) else {
        return;
    };
    if slot.is_empty() {
        slot.extend_from_slice(values);
    }
}

fn note_vec(capture: bool, probe: &mut Option<StageProbe>, field: ProbeField, values: &[f32]) {
    if !capture {
        return;
    }
    let Some(slot) = probe_slot(probe, field) else {
        return;
    };
    slot.clear();
    slot.extend_from_slice(values);
}

fn decay_into(x: &mut [f32], decay: &[f32], drive: &[f32]) {
    for i in 0..x.len() {
        x[i] = num::narrow(f64::from(decay[i]) * f64::from(x[i]) + f64::from(drive[i]));
    }
}

fn pack(
    position: usize,
    token: u32,
    lane_hiddens: Vec<Vec<f32>>,
    lane_logits: Vec<Vec<f32>>,
) -> Result<StepResult, RecurloopError> {
    let Some(hidden) = lane_hiddens.last().cloned() else {
        return Err(shape("a step produced no lanes"));
    };
    let Some(logits) = lane_logits.last().cloned() else {
        return Err(shape("a step produced no lanes"));
    };
    Ok(StepResult {
        position,
        token,
        logits,
        hidden,
        lane_hiddens,
        lane_logits,
    })
}

fn bank_fingerprint(bank: &[f32]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    for value in bank {
        hasher.update(&value.to_bits().to_le_bytes());
    }
    hasher.finalize()
}

fn shape(detail: impl Into<String>) -> RecurloopError {
    RecurloopError::Shape {
        detail: detail.into(),
    }
}

fn mul_dim(left: usize, right: usize) -> Result<usize, RecurloopError> {
    left.checked_mul(right)
        .ok_or(RecurloopError::Overflow { what: "width" })
}

/// Record all 17 intermediate tensors of a [`StageProbe`] into a
/// [`crate::trace::TraceSink`], plus the 3 `LoopCD-Hidden` tensors
/// (`loopcd.s0`, `loopcd.extrap`, `loopcd.out`) when active on this step.
///
/// # Errors
///
/// Returns [`crate::trace::TraceError`] if a model dimension exceeds `u32` or
/// if the sink rejects a checkpoint.
pub fn record_stage_probe<S: crate::trace::TraceSink>(
    sink: &mut S,
    cfg: &RecurloopConfig,
    token_pos: u32,
    pass_index: u32,
    probe: &StageProbe,
) -> Result<(), crate::trace::TraceError> {
    use crate::trace::{CheckpointMeta, LayerRef, TraceDtype, TraceError};

    let dim = |value: usize, name: &str| -> Result<u32, TraceError> {
        u32::try_from(value)
            .map_err(|_| TraceError::InvalidFormat(format!("recurloop {name} exceeds u32")))
    };
    let d = dim(cfg.hidden_size, "hidden_size")?;
    let heads = dim(cfg.num_heads, "num_heads")?;
    let kv_heads = dim(cfg.num_kv_heads, "num_kv_heads")?;
    let head_dim = dim(cfg.head_dim, "head_dim")?;
    let vocab = dim(cfg.vocab_size, "vocab_size")?;
    let last_block = dim(cfg.stage_depth.saturating_sub(1), "stage_depth")?;
    let last_iter = dim(cfg.core_iterations.saturating_sub(1), "core_iterations")?;

    let mut emit_with =
        |layer: LayerRef, stage: &str, layout: &str, shape: &[u32], values: &[f32]| {
            sink.record(
                CheckpointMeta {
                    token_pos,
                    pass_index,
                    layer,
                    stage,
                    layout,
                    dtype: TraceDtype::F32,
                    shape,
                },
                values,
            )
        };

    let prelude0 = LayerRef::Prelude(0);
    let drive_layer = LayerRef::Core { iter: 0, block: 0 };
    let core_first = LayerRef::Core {
        iter: 0,
        block: last_block,
    };
    let core_last = LayerRef::Core {
        iter: last_iter,
        block: last_block,
    };
    let coda_last = LayerRef::Coda(last_block);

    emit_with(
        prelude0,
        "hc_attn_router_alpha",
        "row_major",
        &[2, 3],
        &probe.router_alpha,
    )?;
    emit_with(
        prelude0,
        "hc_attn_router_beta",
        "row_major",
        &[2],
        &probe.router_beta,
    )?;
    emit_with(
        prelude0,
        "hc_attn_router_read",
        "row_major",
        &[3, d],
        &probe.router_y,
    )?;
    emit_with(
        prelude0,
        "hc_attn_write_s0",
        "row_major",
        &[d],
        &probe.router_s0,
    )?;
    emit_with(
        prelude0,
        "hc_attn_write_s1",
        "row_major",
        &[d],
        &probe.router_s1,
    )?;
    emit_with(
        prelude0,
        "attn_q_norm",
        "row_major",
        &[heads, head_dim],
        &probe.q,
    )?;
    emit_with(
        prelude0,
        "attn_k_norm",
        "row_major",
        &[kv_heads, head_dim],
        &probe.k,
    )?;
    emit_with(drive_layer, "core_drive_s0", "row_major", &[d], &probe.j0)?;
    emit_with(drive_layer, "core_drive_s1", "row_major", &[d], &probe.j1)?;
    emit_with(
        core_first,
        "core_first_s0",
        "row_major",
        &[d],
        &probe.core_first_s0,
    )?;
    emit_with(
        core_first,
        "core_first_s1",
        "row_major",
        &[d],
        &probe.core_first_s1,
    )?;
    emit_with(
        core_last,
        "core_last_s0",
        "row_major",
        &[d],
        &probe.core_last_s0,
    )?;
    emit_with(
        core_last,
        "core_last_s1",
        "row_major",
        &[d],
        &probe.core_last_s1,
    )?;
    if !probe.loopcd_out.is_empty() {
        for (stage, values) in [
            ("loopcd.s0", probe.loopcd_s0.as_slice()),
            ("loopcd.extrap", probe.loopcd_extrap.as_slice()),
            ("loopcd.out", probe.loopcd_out.as_slice()),
        ] {
            emit_with(core_last, stage, "[stream,d]", &[2, d], values)?;
        }
    }
    emit_with(coda_last, "coda_out_s0", "row_major", &[d], &probe.coda_s0)?;
    emit_with(coda_last, "coda_out_s1", "row_major", &[d], &probe.coda_s1)?;
    emit_with(
        LayerRef::FinalNorm,
        "final_hidden",
        "row_major",
        &[d],
        &probe.hidden,
    )?;
    emit_with(
        LayerRef::Logits,
        "logits",
        "row_major",
        &[vocab],
        &probe.logits,
    )
}
