//! Native zero-dependency **`NemoChonk-Nano-95B-A7B`** (`Mistral 5 Preview` /
//! `mistral_large5`) inference engine for NVIDIA CUDA (PTX) and Apple Silicon
//! Metal 4 (MSL).
//!
//! Architectural highlights:
//! - **3-stream Bounded Wide Residual** (`max_forget = 0.1`, FP32 streams)
//! - **Gated DeltaProduct (`num_householder = 3`)** with causal conv1d + SiLU,
//!   IEEE-accurate decay/beta gates, and `o_norm` (`norm_before_gate = false`)
//! - **NoPE MQA-1 (`n_kv_heads = 1`, `head_dim = 256`) + DSA Lightning Indexer**
//!   (standard LayerNorm `q_input_norm`/`k_norm`, `ReLU(q . k)` top-2048)
//! - **Tanh-Clamped Squared ReLU** (`clamp = 16.0`)
//! - **Shortcut LatentMoE (`512` MXFP4 routed experts top-10 + shared expert)**
//!   with bounded GPU VRAM Expert LRU cache + async PCIe 5.0 DMA prefetch
//!   overlapped with the mixer
//! - **Depth-3 MoE+SDSA Multi-Token Prediction (`mtp_layers.0`)**
//! - **Pure-Rust Tekken v15 tokenizer** (`262,144` vocab) and special-token-isolated
//!   Mistral v15 chat renderer.
#![forbid(unsafe_code)]
#![allow(
    clippy::doc_markdown,
    reason = "ML architecture identifiers (NemoChonk, MXFP4, MXFP8, GDP, SDSA, DSA, Tekken)"
)]

pub mod config;
#[cfg(target_os = "linux")]
pub mod cuda;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod metal;
pub mod msl;
pub mod ptx;
pub mod quant;
pub mod reference;
pub mod serve;
pub mod tekken;

/// Runtime telemetry for the bounded GPU MXFP4 Expert LRU cache.
#[derive(Clone, Copy, Debug, Default)]
pub struct ExpertCacheStats {
    /// Total GPU LRU slot capacity (number of `3.1875 MiB` MXFP4 experts).
    pub capacity_slots: usize,
    /// Resident experts currently populated in GPU memory.
    pub resident_slots: usize,
    /// Expert selections served directly from GPU memory (`0` bytes host I/O).
    pub hits: u64,
    /// Expert selections loaded on miss via Shortcut MoE prefetch.
    pub misses: u64,
    /// Total bytes transferred for routed experts.
    pub bytes_transferred: u64,
}

/// Complete, portable RAM snapshot of a `NemoChonk` runtime state (GDP recurrent
/// conv/SSM states, Sparse MQA KV + DSA indexer caches `0..pos`, MTP KV cache
/// `0..mtp_pos`, and latest trunk hidden state) for scope-isolated prefix caching.
#[derive(Clone, Debug)]
pub struct NemoChonkStateSnapshot {
    /// Sequence position of the trunk KV / GDP recurrent state.
    pub pos: usize,
    /// Sequence position of the Depth-3 MTP KV cache.
    pub mtp_pos: usize,
    /// Per-GDP-layer causal conv1d ring buffers.
    pub gdp_conv: Vec<Vec<f32>>,
    /// Per-GDP-layer FP32 SSM recurrent matrices.
    pub gdp_ssm: Vec<Vec<f32>>,
    /// Per-MQA-layer K cache rows (`0..pos`).
    pub mqa_k: Vec<Vec<f32>>,
    /// Per-MQA-layer V cache rows (`0..pos`).
    pub mqa_v: Vec<Vec<f32>>,
    /// Per-MQA-layer optional DSA indexer K cache rows (`0..pos`).
    pub mqa_idx_k: Vec<Option<Vec<f32>>>,
    /// Optional MTP MQA K cache rows (`0..mtp_pos`).
    pub mtp_k: Option<Vec<f32>>,
    /// Optional MTP MQA V cache rows (`0..mtp_pos`).
    pub mtp_v: Option<Vec<f32>>,
    /// Optional MTP DSA indexer K cache rows (`0..mtp_pos`).
    pub mtp_idx_k: Option<Vec<f32>>,
    /// Latest post-norm trunk hidden state `[dim]` (feeds MTP step 0).
    pub last_hidden: Vec<f32>,
    /// Latest post-norm MTP hidden state `[dim]` (feeds chained MTP steps >= 1).
    pub mtp_hidden: Vec<f32>,
}

impl NemoChonkStateSnapshot {
    /// Approximate heap footprint in bytes (used for bounded RAM prefix caches).
    #[must_use]
    pub fn approx_bytes(&self) -> usize {
        let mut floats = self.last_hidden.len().saturating_add(self.mtp_hidden.len());
        for v in &self.gdp_conv {
            floats = floats.saturating_add(v.len());
        }
        for v in &self.gdp_ssm {
            floats = floats.saturating_add(v.len());
        }
        for v in &self.mqa_k {
            floats = floats.saturating_add(v.len());
        }
        for v in &self.mqa_v {
            floats = floats.saturating_add(v.len());
        }
        for v in self.mqa_idx_k.iter().flatten() {
            floats = floats.saturating_add(v.len());
        }
        if let Some(v) = &self.mtp_k {
            floats = floats.saturating_add(v.len());
        }
        if let Some(v) = &self.mtp_v {
            floats = floats.saturating_add(v.len());
        }
        if let Some(v) = &self.mtp_idx_k {
            floats = floats.saturating_add(v.len());
        }
        floats.saturating_mul(4)
    }
}

/// Lightweight speculative rollback snapshot (GDP recurrent states + positions +
/// `last_hidden`; append-only MQA KV rows require zero copying on rewind!).
#[derive(Clone, Debug)]
pub struct NemoChonkSpecSnapshot {
    /// Trunk sequence position at snapshot time.
    pub pos: usize,
    /// MTP sequence position at snapshot time.
    pub mtp_pos: usize,
    /// Per-GDP-layer causal conv1d ring buffers.
    pub gdp_conv: Vec<Vec<f32>>,
    /// Per-GDP-layer FP32 SSM recurrent matrices.
    pub gdp_ssm: Vec<Vec<f32>>,
    /// Latest post-norm trunk hidden state `[dim]`.
    pub last_hidden: Vec<f32>,
    /// Latest post-norm MTP hidden state `[dim]`.
    pub mtp_hidden: Vec<f32>,
}
