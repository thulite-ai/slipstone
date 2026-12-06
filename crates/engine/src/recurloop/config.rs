//! Validated hyperparameters and checked KV byte estimates.
#![forbid(unsafe_code)]

use core::fmt;

/// Default `RMSNorm` epsilon (`1e-5`), also the feedback RMS epsilon.
pub const DEFAULT_NORM_EPS: f32 = 1e-5;

/// Default affine channel `LayerNorm` epsilon (`1e-6`).
pub const DEFAULT_HC_NORM_EPS: f32 = 1e-6;

/// Default horizontal feedback scale.
pub const DEFAULT_FEEDBACK_ALPHA: f32 = 0.3;

/// Default head dimension when a caller does not set one.
pub const DEFAULT_HEAD_DIM: usize = 128;

/// Default end-of-sequence token id. Feedback is masked on the following position.
pub const DEFAULT_EOS_TOKEN_ID: u32 = 1;

/// Default `LoopCD-Hidden` extrapolation weight (`0.0`, off).
pub const DEFAULT_LOOPCD_OMEGA: f32 = 0.0;

/// Default `LoopCD-Hidden` RMS matching epsilon (`1e-6`).
pub const DEFAULT_LOOPCD_EPS: f32 = 1e-6;

/// How many KV banks a decode schedule keeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeMode {
    /// One KV bank. The prompt runs `passes` times; each generated token is one pass.
    Cached,
    /// `passes` isolated banks. Prompt and decode both run every pass.
    FullPrefixParallelKv,
}

/// Vertical core-iteration schedule across prompt vs generated positions.
///
/// Orthogonal to [`DecodeMode`]. Roles are determined by the scheduler
/// (`prefill` vs `decode_one`), never inferred from chunk length.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DecodeSchedule {
    /// Run all `core_iterations` on both prompt and generated positions.
    #[default]
    Uniform,
    /// Run core iteration 0 on prompt positions, then copy-fork `Core(0)` KV
    /// rows into `Core(1..T)` and run all `core_iterations` on generated positions.
    PromptSplit,
}

/// Why a configuration, cache, or schema check refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RecurloopError {
    /// A hyperparameter failed a range or divisibility check.
    InvalidParam {
        /// Parameter name.
        name: &'static str,
        /// What failed.
        detail: String,
    },
    /// `capacity` is zero or above `max_position_embeddings`.
    Capacity {
        /// Requested positions.
        capacity: u64,
        /// Configured maximum.
        max_position_embeddings: u64,
    },
    /// A product of dimensions does not fit in `u64` or `usize`.
    Overflow {
        /// Which product overflowed.
        what: &'static str,
    },
    /// An index is outside its lane, slot, position, or cursor.
    OutOfRange {
        /// What was indexed.
        what: &'static str,
        /// The index.
        value: u64,
        /// The exclusive limit.
        limit: u64,
    },
    /// Two lanes would share storage, or a snapshot does not match this arena.
    Lane {
        /// What was refused.
        detail: String,
    },
    /// A tensor name or shape disagrees with the contract.
    Schema {
        /// What was refused.
        detail: String,
    },
    /// A token id or a buffer length is wrong.
    Shape {
        /// What was refused.
        detail: String,
    },
    /// The resident set does not fit the caller's device byte budget.
    Vram {
        /// Bytes required before any device allocation.
        needs: u64,
        /// Bytes the caller allowed.
        budget: u64,
    },
    /// The device runtime refused a module, a copy, or a launch.
    Device {
        /// The runtime's message.
        detail: String,
    },
}

impl fmt::Display for RecurloopError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParam { name, detail } => write!(f, "invalid {name}: {detail}"),
            Self::Capacity {
                capacity,
                max_position_embeddings,
            } => write!(
                f,
                "capacity {capacity} is outside 1..={max_position_embeddings}"
            ),
            Self::Overflow { what } => write!(f, "{what} overflows"),
            Self::OutOfRange { what, value, limit } => {
                write!(f, "{what} {value} is outside 0..{limit}")
            }
            Self::Lane { detail } | Self::Schema { detail } | Self::Shape { detail } => {
                write!(f, "{detail}")
            }
            Self::Vram { needs, budget } => {
                write!(f, "device budget {budget} bytes cannot hold {needs}")
            }
            Self::Device { detail } => write!(f, "{detail}"),
        }
    }
}

/// KV schedule for a resident cache. A name for [`DecodeMode`].
pub type CachePolicy = DecodeMode;

impl std::error::Error for RecurloopError {}

/// Inputs for [`RecurloopConfig::try_new`]. Omitted options take the defaults.
#[derive(Clone, Debug)]
pub struct RecurloopParams {
    /// Vocabulary length. Token ids are `0..vocab_size`.
    pub vocab_size: usize,
    /// Model width `d`. Must equal `num_heads * head_dim`.
    pub hidden_size: usize,
    /// Feed-forward width. `None` selects `4 * hidden_size`.
    pub mlp_size: Option<usize>,
    /// Blocks in the prelude, in the core, and in the coda (`ℓ`).
    pub stage_depth: usize,
    /// Query heads.
    pub num_heads: usize,
    /// Key and value heads. Full attention uses `num_heads`. Grouped-query
    /// attention uses a divisor, such as `num_heads / 4`.
    pub num_kv_heads: usize,
    /// Per-head width. `None` selects 128. Must be even and at least 2.
    pub head_dim: Option<usize>,
    /// Largest legal absolute position, and the frequency-buffer length.
    pub max_position_embeddings: usize,
    /// Core iterations `T` per pass. Each iteration has its own KV slots.
    pub core_iterations: usize,
    /// Horizontal passes `K`.
    pub passes: usize,
    /// `RMSNorm` and feedback epsilon. `None` selects `1e-5`.
    pub norm_eps: Option<f32>,
    /// Affine channel `LayerNorm` epsilon. `None` selects `1e-6`.
    pub hc_norm_eps: Option<f32>,
    /// Horizontal feedback scale. `None` selects `0.3`.
    pub feedback_alpha: Option<f32>,
    /// End-of-sequence id. `None` selects `1`. Must be inside the vocabulary.
    pub eos_token_id: Option<u32>,
    /// When set, logits use the embedding matrix and the schema omits a separate head.
    pub tie_word_embeddings: bool,
}

/// Checked model shape.
#[derive(Clone, Debug, PartialEq)]
pub struct RecurloopConfig {
    /// Vocabulary length.
    pub vocab_size: usize,
    /// Model width `d`.
    pub hidden_size: usize,
    /// Feed-forward width.
    pub mlp_size: usize,
    /// Blocks per stage (`ℓ`).
    pub stage_depth: usize,
    /// Query heads.
    pub num_heads: usize,
    /// Key and value heads.
    pub num_kv_heads: usize,
    /// Per-head width.
    pub head_dim: usize,
    /// Largest absolute position.
    pub max_position_embeddings: usize,
    /// Core iterations `T`.
    pub core_iterations: usize,
    /// Horizontal passes `K`.
    pub passes: usize,
    /// `RMSNorm` and feedback epsilon.
    pub norm_eps: f32,
    /// Affine channel `LayerNorm` epsilon.
    pub hc_norm_eps: f32,
    /// Horizontal feedback scale.
    pub feedback_alpha: f32,
    /// End-of-sequence token id.
    pub eos_token_id: u32,
    /// Tied embedding and logit projection.
    pub tie_word_embeddings: bool,
    /// `LoopCD-Hidden` extrapolation weight `ω ∈ [0, 1]` (`0.0` disables `LoopCD`).
    pub loopcd_omega: f32,
    /// `LoopCD-Hidden` per-stream RMS matching epsilon (default `1e-6`).
    pub loopcd_eps: f32,
    /// Vertical core-iteration schedule (`Uniform` or `PromptSplit`).
    pub decode_schedule: DecodeSchedule,
}

impl RecurloopConfig {
    /// Validate `params` and fill defaults.
    ///
    /// # Errors
    ///
    /// Returns [`RecurloopError::InvalidParam`] or [`RecurloopError::Overflow`]
    /// when a dimension is zero, indivisible, non-finite, or too large.
    pub fn try_new(params: &RecurloopParams) -> Result<Self, RecurloopError> {
        let head_dim = params.head_dim.unwrap_or(DEFAULT_HEAD_DIM);
        let mlp_size = match params.mlp_size {
            Some(size) => size,
            None => params
                .hidden_size
                .checked_mul(4)
                .ok_or(RecurloopError::Overflow {
                    what: "default mlp width",
                })?,
        };
        let cfg = Self {
            vocab_size: params.vocab_size,
            hidden_size: params.hidden_size,
            mlp_size,
            stage_depth: params.stage_depth,
            num_heads: params.num_heads,
            num_kv_heads: params.num_kv_heads,
            head_dim,
            max_position_embeddings: params.max_position_embeddings,
            core_iterations: params.core_iterations,
            passes: params.passes,
            norm_eps: params.norm_eps.unwrap_or(DEFAULT_NORM_EPS),
            hc_norm_eps: params.hc_norm_eps.unwrap_or(DEFAULT_HC_NORM_EPS),
            feedback_alpha: params.feedback_alpha.unwrap_or(DEFAULT_FEEDBACK_ALPHA),
            eos_token_id: params.eos_token_id.unwrap_or(DEFAULT_EOS_TOKEN_ID),
            tie_word_embeddings: params.tie_word_embeddings,
            loopcd_omega: DEFAULT_LOOPCD_OMEGA,
            loopcd_eps: DEFAULT_LOOPCD_EPS,
            decode_schedule: DecodeSchedule::Uniform,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Return a validated copy with `LoopCD-Hidden` extrapolation settings.
    ///
    /// # Errors
    ///
    /// Returns [`RecurloopError::InvalidParam`] if `omega` is non-finite or
    /// outside `0.0..=1.0`, or if `eps` is non-finite or non-positive.
    pub fn with_loopcd(mut self, omega: f32, eps: Option<f32>) -> Result<Self, RecurloopError> {
        self.loopcd_omega = omega;
        if let Some(eps) = eps {
            self.loopcd_eps = eps;
        }
        self.validate()?;
        Ok(self)
    }

    /// Return a validated copy using `schedule`.
    ///
    /// # Errors
    ///
    /// Returns [`RecurloopError`] if the configuration is invalid.
    pub fn with_schedule(mut self, schedule: DecodeSchedule) -> Result<Self, RecurloopError> {
        self.decode_schedule = schedule;
        self.validate()?;
        Ok(self)
    }

    /// Whether `LoopCD-Hidden` runs on generated tokens (`T >= 2` and `ω != 0`).
    #[must_use]
    pub const fn loopcd_active(&self) -> bool {
        self.core_iterations >= 2 && self.loopcd_omega != 0.0
    }

    /// Whether `Prompt-Split` skips core iterations `1..T` during `prefill` (`T >= 2`).
    #[must_use]
    pub const fn prompt_split_active(&self) -> bool {
        self.core_iterations >= 2 && matches!(self.decode_schedule, DecodeSchedule::PromptSplit)
    }

    /// Re-check every invariant.
    ///
    /// # Errors
    ///
    /// Returns [`RecurloopError::InvalidParam`] or [`RecurloopError::Overflow`].
    pub fn validate(&self) -> Result<(), RecurloopError> {
        if self.vocab_size == 0 || u32::try_from(self.vocab_size).is_err() {
            return Err(invalid("vocab_size", "must fit in a non-zero u32"));
        }
        if self.stage_depth == 0 {
            return Err(invalid("stage_depth", "must be at least 1"));
        }
        if self.core_iterations == 0 {
            return Err(invalid("core_iterations", "must be at least 1"));
        }
        if self.passes == 0 {
            return Err(invalid("passes", "must be at least 1"));
        }
        if self.max_position_embeddings == 0 {
            return Err(invalid("max_position_embeddings", "must be at least 1"));
        }
        if self.num_heads == 0 || self.num_kv_heads == 0 {
            return Err(invalid("num_heads", "query and kv heads must be non-zero"));
        }
        if !self.num_heads.is_multiple_of(self.num_kv_heads) {
            return Err(invalid(
                "num_kv_heads",
                format!("{} does not divide {}", self.num_kv_heads, self.num_heads),
            ));
        }
        if self.head_dim < 2 || !self.head_dim.is_multiple_of(2) {
            return Err(invalid("head_dim", "must be even and at least 2"));
        }
        let q_width =
            self.num_heads
                .checked_mul(self.head_dim)
                .ok_or(RecurloopError::Overflow {
                    what: "query width",
                })?;
        if q_width != self.hidden_size {
            return Err(invalid(
                "hidden_size",
                format!(
                    "{q_width} (heads times head_dim) does not equal {}",
                    self.hidden_size
                ),
            ));
        }
        if self.mlp_size == 0 {
            return Err(invalid("mlp_size", "must be at least 1"));
        }
        if self.num_kv_heads.checked_mul(self.head_dim).is_none() {
            return Err(RecurloopError::Overflow { what: "kv width" });
        }
        if !finite_pos(self.norm_eps) {
            return Err(invalid("norm_eps", "must be finite and positive"));
        }
        if !finite_pos(self.hc_norm_eps) {
            return Err(invalid("hc_norm_eps", "must be finite and positive"));
        }
        if !self.feedback_alpha.is_finite() {
            return Err(invalid("feedback_alpha", "must be finite"));
        }
        if !self.loopcd_omega.is_finite() || !(0.0..=1.0).contains(&self.loopcd_omega) {
            return Err(invalid("loopcd_omega", "must be finite and in 0.0..=1.0"));
        }
        if !finite_pos(self.loopcd_eps) {
            return Err(invalid("loopcd_eps", "must be finite and positive"));
        }
        if u64::from(self.eos_token_id) >= u64_len(self.vocab_size)? {
            return Err(invalid(
                "eos_token_id",
                "must be strictly less than vocab_size",
            ));
        }
        let _ = self.slots_per_lane()?;
        Ok(())
    }

    /// Query heads that share one key/value head.
    ///
    /// # Errors
    ///
    /// Returns [`RecurloopError`] when the head counts are not a legal group.
    pub fn kv_group(&self) -> Result<usize, RecurloopError> {
        self.validate()?;
        self.num_heads
            .checked_div(self.num_kv_heads)
            .ok_or(RecurloopError::Overflow { what: "kv group" })
    }

    /// KV slots for one lane: `(1 + T + 1) * ℓ`.
    ///
    /// Prelude, each core iteration, and coda contribute `stage_depth` slots.
    ///
    /// # Errors
    ///
    /// Returns [`RecurloopError::Overflow`] when the product does not fit.
    pub fn slots_per_lane(&self) -> Result<usize, RecurloopError> {
        let stages = 2usize
            .checked_add(self.core_iterations)
            .ok_or(RecurloopError::Overflow {
                what: "core stages",
            })?;
        stages
            .checked_mul(self.stage_depth)
            .ok_or(RecurloopError::Overflow {
                what: "slots per lane",
            })
    }

    /// How many isolated KV banks `mode` allocates.
    #[must_use]
    pub fn kv_lanes(&self, mode: DecodeMode) -> usize {
        match mode {
            DecodeMode::Cached => 1,
            DecodeMode::FullPrefixParallelKv => self.passes,
        }
    }

    /// Bytes of K and V for `capacity` positions.
    ///
    /// `lanes * slots_per_lane * capacity * 2 * num_kv_heads * head_dim * elem_bytes`,
    /// where `lanes` is 1 for [`DecodeMode::Cached`] and `passes` for
    /// [`DecodeMode::FullPrefixParallelKv`]. Grouped-query attention therefore
    /// scales the bank by `num_kv_heads / num_heads` relative to full attention.
    ///
    /// # Errors
    ///
    /// Refuses a zero element width, a capacity outside `1..=max_position_embeddings`,
    /// an invalid shape, or a product that does not fit in `u64`.
    pub fn estimate_kv_bytes(
        &self,
        capacity: u64,
        mode: DecodeMode,
        elem_bytes: u64,
    ) -> Result<u64, RecurloopError> {
        self.validate()?;
        let max_pos = u64_len(self.max_position_embeddings)?;
        if capacity == 0 || capacity > max_pos {
            return Err(RecurloopError::Capacity {
                capacity,
                max_position_embeddings: max_pos,
            });
        }
        if elem_bytes == 0 {
            return Err(invalid("elem_bytes", "must be at least 1"));
        }
        let lanes = u64_len(self.kv_lanes(mode))?;
        let slots = u64_len(self.slots_per_lane()?)?;
        let kv_heads = u64_len(self.num_kv_heads)?;
        let head_dim = u64_len(self.head_dim)?;
        mul_u64("kv bytes", lanes, slots)
            .and_then(|v| mul_u64("kv bytes", v, capacity))
            .and_then(|v| mul_u64("kv bytes", v, 2))
            .and_then(|v| mul_u64("kv bytes", v, kv_heads))
            .and_then(|v| mul_u64("kv bytes", v, head_dim))
            .and_then(|v| mul_u64("kv bytes", v, elem_bytes))
    }
}

fn invalid(name: &'static str, detail: impl Into<String>) -> RecurloopError {
    RecurloopError::InvalidParam {
        name,
        detail: detail.into(),
    }
}

fn finite_pos(value: f32) -> bool {
    value.is_finite() && value > 0.0
}

pub(crate) fn u64_len(value: usize) -> Result<u64, RecurloopError> {
    u64::try_from(value).map_err(|_| RecurloopError::Overflow { what: "length" })
}

fn mul_u64(what: &'static str, left: u64, right: u64) -> Result<u64, RecurloopError> {
    left.checked_mul(right)
        .ok_or(RecurloopError::Overflow { what })
}

pub(crate) fn mul_usize(
    what: &'static str,
    left: usize,
    right: usize,
) -> Result<usize, RecurloopError> {
    left.checked_mul(right)
        .ok_or(RecurloopError::Overflow { what })
}
