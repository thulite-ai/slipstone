//! FP32 reference for a two-stream recurrent transformer.
//!
//! The trunk is a prelude, a looped core, and a coda. Each block mixes two
//! streams with dynamic hyper-connections around one attention or feed-forward
//! sublayer. Horizontal passes carry a gated RMS residual from the previous
//! position. Vertical core iterations share block weights and keep distinct KV
//! slots. [`DecodeMode::Cached`] keeps one KV bank. [`DecodeMode::FullPrefixParallelKv`]
//! keeps one bank per pass and runs those passes as independent lanes.
//!
//! [`RecurloopCuda`] runs packed bf16 or `Q8_0` weights through hand-written
//! PTX. On Apple silicon, `RecurloopMetal` runs the same schedule through
//! the direct MSL in [`msl`], which has the PTX module's entries and
//! parameter layout.
//!
//! No checkpoint bytes are built in. Tests construct deterministic synthetic
//! weights. The safetensors name and shape contract is [`schema::tensor_schema`].
#![forbid(unsafe_code)]

mod config;
mod cuda;
mod kv;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod metal;
pub mod msl;
mod num;
mod packing;
mod ptx;
mod reference;
mod schema;
mod weights;

pub use config::{
    CachePolicy, DEFAULT_EOS_TOKEN_ID, DEFAULT_FEEDBACK_ALPHA, DEFAULT_HC_NORM_EPS,
    DEFAULT_HEAD_DIM, DEFAULT_LOOPCD_EPS, DEFAULT_LOOPCD_OMEGA, DEFAULT_NORM_EPS, DecodeMode,
    DecodeSchedule, RecurloopConfig, RecurloopError, RecurloopParams,
};
pub use cuda::{CacheSnapshot, DeviceCache, RecurloopCuda};
pub use kv::{KvArena, KvSection, slot_index};
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub use metal::{MetalCache, MetalCacheSnapshot, RecurloopMetal};
pub use packing::{
    BlockPack, CacheKey, HcPack, MatRef, PackedWeights, Span, WeightPrecision, cache_bytes,
    fixed_bytes, resident_bytes,
};
pub use reference::{RecurloopReference, StageProbe, StepResult, record_stage_probe};
pub use schema::{DeclaredTensor, TensorSpec, tensor_schema, validate_schema};

#[cfg(test)]
mod tests;
