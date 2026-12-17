//! Reusable hybrid **Gated DeltaNet + Output-Gated Full Attention + Sparse MoE
//! + Native MTP** engine building blocks.
//!
//! Designed to be architecture-reusable across Qwen 3.5 / 3.6 (`qwen35moe`),
//! and future linear-attention + sparse-MoE + multi-token-prediction models
//! in 100% safe Rust, with zero C++/nvcc and strict GGUF fail-closed contract
//! validation.
//!
//! - [`config`]: fail-closed `HybridMoEConfig` metadata parser + 41-layer GGUF
//!   tensor layout validator (trunk GDN/`FullAttn` + native MTP layer `blk.40`).
//! - [`reference`](mod@reference): `f64`/`f32` reference oracle for Gated `DeltaNet`
//!   (with `checkpoint`/`restore` for lossless MTP rollback), output-gated
//!   attention, softmax top-k sparse MoE + gated shared expert, and MTP
//!   `[enorm, hnorm]` fusion.
//! - [`ptx`] & [`cuda`]: direct PTX ISA 7.8 (`sm_80`) kernels and safe
//!   length-checked CUDA wrappers (`GdnCudaKernels`), GPU-verified against
//!   [`reference`](mod@reference).
//! - [`msl`]: direct Metal 4 MSL kernels for Apple Silicon (M6 Mac mini).
#![forbid(unsafe_code)]
#![allow(
    clippy::doc_markdown,
    reason = "architecture names like DeltaNet and MoE"
)]

pub mod bonsai_engine;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod bonsai_metal;
pub mod bonsai_sample;
pub mod bonsai_serve;
pub mod bonsai_tok;
pub mod config;
pub mod cuda;
pub mod cuda_bonsai_attn;
pub mod cuda_ptq1;
pub mod cuda_tq1;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod metal;
pub mod msl;
pub mod ptq1;
pub mod ptx;
pub mod ptx_bonsai_attn;
pub mod ptx_ptq1;
pub mod ptx_tq1;
pub mod reference;
pub mod twig;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub use bonsai_metal::{BonsaiMetalEngine, BonsaiMetalServeModel, BonsaiMetalSnapshot};
pub use config::{ConfigError, HybridMoEConfig};
pub use cuda::{GDN_ENTRIES, GDN_PTX, GdnCudaKernels};
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub use metal::GdnMetalKernels;
pub use reference::{
    GdnState, gated_q_split_norm_rope, gdn_conv_silu_step, gdn_decay_gate, gdn_norm_gate,
    gdn_qk_l2norm, gdn_recurrence_step, moe_route_topk_softmax, mtp_concat_norm, rmsnorm_row,
    sigmoid_f64, silu_f64, softplus_f64,
};
