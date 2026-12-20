//! slipstone-engine: GPU inference for Ternary Bonsai 2.5 27B and Inkling 2 Mini,
//! in Rust, with no third-party crates and no vendor SDK at build time.
//!
//! Each vendor's runtime is opened at run time by our own FFI. On Linux that
//! is NVIDIA's CUDA driver API (`libcuda.so.1`): devices and their
//! attributes, the primary context, memory and copies, PTX modules through
//! the driver's JIT, launches, graphs and events. On Apple silicon it is
//! Metal through the Objective-C runtime (`ffi/metal.rs`): the default
//! device, MSL libraries compiled by Metal at load, compute pipelines,
//! shared buffers and command buffers. Every kernel is direct PTX or
//! MSL text held in this crate, so the build needs no CUDA toolkit, no
//! `nvcc` and no Xcode Metal compiler.
//!
//! * [`gdn`]: Ternary Bonsai 2.5 27B (Gated DeltaNet hybrid, `PTQ1_0`
//!   ternary weights, MTP drafting) on CUDA, read straight from its GGUF.
//! * [`inkling2`]: Inkling 2 Mini (26B-A5B looped MoE) on CUDA and, in
//!   [`inkling2::metal`], on Metal 4, from a repacked checkpoint; its
//!   speculative drafters, vision tower and JSON-schema guide; and
//!   [`inkling2::serve`], the HTTP server both engines share.
//! * [`recurloop`]: two-stream recurrent transformer (prelude, looped core,
//!   coda) with cached and full-prefix KV lanes and grouped-query attention:
//!   FP32 CPU reference, eager CUDA PTX decode, and native Apple Silicon Metal
//!   4 MSL decode for bf16 and `Q8_0` projections.
//! * [`sampling`]: per-request sampling (temperature, top-k, top-p, min-p,
//!   penalties, seed) and the host-side draw every backend shares.
//! * [`trace`]: zero-dependency `.sliptrace` numerical divergence recorder and
//!   CPU-side comparator.
//!
//! **All of the crate's unsafe is in [`ffi`]**: the crate denies unsafe code
//! and only that module allows it (`tests/lints.rs` pins the policy). The
//! CUDA driver is opened resident (never `dlclose`d), by soname
//! ([`ffi::cuda::Cuda::load`]) or after the safe verifier in [`loader`]
//! ([`ffi::cuda::Cuda::load_hardened`]: no `LD_PRELOAD`, `LD_LIBRARY_PATH`
//! or `LD_AUDIT`, an absolute undotted path, a root- or own-owned file whose
//! ancestors no one else can write, a SHA-256 digest of the bytes opened,
//! and `/proc/self/maps` checked before and after). Every driver status
//! passes the sticky fault latch in [`latch`], which also counts live
//! allocations and refuses what would break a stream capture.

pub mod codes;
pub mod embed;
pub mod ffi;
pub mod gdn;
pub mod inkling2;
pub mod kernel_audit;
pub mod latch;
pub mod limits;
#[cfg(target_os = "linux")]
pub mod loader;
pub mod lora;
pub mod nanbeige;
pub mod nemochonk;
pub mod param;
pub mod qwen4;
pub mod recurloop;
pub mod sampling;
pub mod scan;
pub mod sha256;
pub mod snapshot;
pub mod trace;
pub mod x402;

/// Why the device layer refused.
#[derive(Clone, Debug, PartialEq)]
pub enum Refusal {
    /// The vendor runtime could not be opened.
    Library {
        /// Its soname.
        name: &'static str,
        /// The loader's message.
        message: String,
    },
    /// The runtime lacks an entry point.
    Symbol {
        /// The symbol.
        name: &'static str,
    },
    /// A driver call returned a non-zero status.
    Driver {
        /// The call.
        call: &'static str,
        /// The status.
        code: i32,
        /// The status's name.
        name: &'static str,
    },
    /// The driver's JIT refused a module.
    Jit {
        /// The status.
        code: i32,
        /// The status's name.
        name: &'static str,
        /// The JIT's error log.
        log: String,
    },
    /// No device at all.
    NoDevice,
    /// Launch arguments that differ from the kernel's parameters.
    Arguments {
        /// The kernel.
        kernel: &'static str,
    },
    /// A copy longer than its buffer.
    BufferTooSmall {
        /// Bytes asked for.
        needs: usize,
        /// Bytes the buffer has.
        has: usize,
    },
    /// A NUL inside a name or a module's text.
    Name,
    /// A Metal or Objective-C call returned nil and no error.
    Nil {
        /// The call.
        call: &'static str,
    },
    /// An Objective-C object does not answer a selector the binding sends.
    Selector {
        /// The selector.
        name: &'static str,
    },
    /// A Metal call failed with an `NSError` (a compile log, a refused
    /// pipeline, a failed command buffer).
    Metal {
        /// The call.
        call: &'static str,
        /// The error's code.
        code: i64,
        /// Its description, clipped.
        message: String,
    },
    /// A structure the runtime filled disagrees with its own attribute
    /// answer for the same word: a layout this binding misreads.
    Layout {
        /// The call that filled it.
        call: &'static str,
        /// The word that disagrees.
        field: &'static str,
    },
    /// A size that does not fit the platform's integers.
    Size,
    /// The CUDA driver reported a sticky fault earlier: the process's CUDA
    /// state is lost, so nothing more reaches the driver and every handle is
    /// leaked rather than freed.
    Poisoned {
        /// The call that first faulted.
        call: &'static str,
        /// Its status.
        code: i32,
        /// The status's name.
        name: &'static str,
    },
    /// The hardened driver open refused the library or the environment.
    Loader {
        /// The check that failed.
        check: &'static str,
        /// What it found.
        detail: String,
    },
    /// An operation that would invalidate a stream capture (an allocation,
    /// a synchronous copy, a synchronise, a module load) while one runs.
    Capture {
        /// The refused call.
        call: &'static str,
    },
    /// A launch's grid, block or shared memory is zero or out of range.
    Launch {
        /// The kernel.
        kernel: &'static str,
    },
    /// Operands whose shapes or lengths a kernel cannot take.
    Shape {
        /// The kernel (or host format).
        kernel: &'static str,
        /// What disagrees.
        detail: String,
    },
}

impl core::fmt::Display for Refusal {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Refusal::Library { name, message } => write!(f, "library {name}: {message}"),
            Refusal::Symbol { name } => write!(f, "symbol {name} missing"),
            Refusal::Driver { call, code, name } => write!(f, "{call}: {name} ({code})"),
            Refusal::Jit { code, name, log } => write!(f, "JIT: {name} ({code}): {log}"),
            Refusal::Layout { call, field } => {
                write!(f, "{call}: {field} disagrees with its attribute")
            }
            Refusal::Nil { call } => write!(f, "{call}: nil"),
            Refusal::Poisoned { call, code, name } => {
                write!(f, "CUDA poisoned by {call}: {name} ({code})")
            }
            Refusal::Loader { check, detail } => write!(f, "driver load ({check}): {detail}"),
            Refusal::Capture { call } => write!(f, "{call}: refused while a stream captures"),
            Refusal::Shape { kernel, detail } => write!(f, "{kernel}: {detail}"),
            Refusal::Selector { name } => write!(f, "selector {name} not answered"),
            Refusal::Metal {
                call,
                code,
                message,
            } => write!(f, "{call}: error {code}: {message}"),
            other => write!(f, "{other:?}"),
        }
    }
}

impl std::error::Error for Refusal {}
