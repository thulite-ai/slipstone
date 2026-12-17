//! Every foreign call of the engine, and all its unsafe: the platform's
//! dynamic loader, the CUDA driver API, and (on Apple silicon) Metal
//! through the Objective-C runtime. Each `unsafe` block carries a
//! `// SAFETY:` note saying why it holds; this directory is the only place
//! the crate allows unsafe (`tests/lints.rs` checks every other file
//! forbids it).
#![allow(
    unsafe_code,
    reason = "the reviewed vendor-runtime FFI lives here alone"
)]

pub mod cuda;
mod dl;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod metal;
pub mod simd;
pub mod sys;
