//! Inkling 2 on Apple silicon: the looped Inkling2 decoder as hand-written
//! MSL kernels ([`msl`]) run through our own Metal bindings
//! ([`crate::ffi::metal`]), with no MLX, no C++ and no third-party crate.
//!
//! [`engine`] holds a slipstone checkpoint (`slipstone repack`'s
//! output: `q3_g128` expert banks, `q8_0` attention projections and head,
//! BF16 embedding, router, sink, taps and loop controllers) in shared
//! buffers on the unified memory, and runs `rows` tokens a forward pass in
//! ONE command buffer: a decode step (one row), a verified draft block
//! (up to [`MAX_LOGIT_ROWS`] rows, every row's greedy token) or a prefill
//! chunk (up to the engine's row capacity, the last row's token; its
//! products and attention in tiles, on the matrix units where the device
//! compiles MSL 4's tensor operations, `half` tiles summed in f32). Global
//! visits keep q4 caches, sliding-window visits `q8_0` rings of the window
//! plus a chunk; every short convolution's state is committed only for the
//! rows a caller keeps ([`engine::Inkling2MetalEngine::rewind`]), so a
//! rejected draft costs nothing to undo.
//!
//! [`dspark`] runs Inkling 2 Mini's `dspark` drafter (its GGUF's `Q8_0`,
//! `Q4_K`, `Q6_K` and `F32` tensors as the file stores them, kernels in
//! [`msl_dspark`]) on the engine's own tap rows, and [`speculate`] decodes
//! by its rounds, each verified as one pass of the target (greedy
//! decoding's tokens). [`vision`] is the `inkling2v` vision tower
//! (kernels in [`msl_vision`]); its image embeddings enter a prompt as
//! token ids of [`IMAGE_BASE`] or past
//! ([`engine::Inkling2MetalEngine::set_image_rows`]).
//!
//! The kernels' parameter structs are 32-bit words written by [`Words`];
//! `tests_source` checks every struct's length against the MSL text on any
//! host, and the device tests (`tests`, Apple silicon only) check each
//! kernel and the whole step against the crate's `f64` references.
#![forbid(unsafe_code)]

pub mod msl;
pub mod msl_dflash2;
pub mod msl_dspark;
pub mod msl_vision;
pub mod params;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod dflash2;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod dspark;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod engine;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod speculate;
#[cfg(all(test, target_os = "macos", target_arch = "aarch64"))]
mod tests;
#[cfg(all(test, target_os = "macos", target_arch = "aarch64"))]
mod tests_dflash2;
#[cfg(all(test, target_os = "macos", target_arch = "aarch64"))]
mod tests_dspark;
#[cfg(test)]
mod tests_source;
#[cfg(all(test, target_os = "macos", target_arch = "aarch64"))]
mod tests_vision;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod vision;

/// The most bytes of one inline parameter struct (Metal's `setBytes`
/// limit, the bindings' `MAX_INLINE_BYTES`).
pub const INLINE_BYTES: usize = 4 << 10;

/// The most rows of logits one forward pass keeps (a verified draft
/// block's rows; a longer prefill chunk keeps its last row's).
pub const MAX_LOGIT_ROWS: usize = 16;

/// The most rows one forward pass takes (the largest prefill chunk).
pub const MAX_ROWS: usize = 512;

/// The first token id that names an image embedding row, not a token
/// (above any vocabulary the engine takes; [`engine::Inkling2MetalEngine::set_image_rows`]).
pub const IMAGE_BASE: u32 = 1 << 30;

/// The most (row, split) pairs one attention dispatch spreads a head over.
pub const SPLIT_BUDGET: usize = 2048;

/// The fewest positions one attention split takes.
pub const MIN_CHUNK: usize = 64;

/// The splits a decode step's or a verified block's attention cuts a whole
/// cache into: its chunk is the cache's capacity over this (at least
/// [`MIN_CHUNK`]), the same in every pass, so a row's attention is the same
/// in each pass that holds it. A quarter of [`SPLIT_BUDGET`], the count a
/// one-row step's attention was tuned to on the M6 (Step M-3).
pub const CACHE_SPLITS: usize = 512;

/// The most short-convolution states one commit dispatch carries (the MSL
/// `CommitP` array).
pub const MAX_COMMITS: usize = 200;

/// The most taps a short convolution has (the kernels' register arrays).
pub const MAX_CONV_TAPS: usize = 8;

/// The most sources a residual mix takes (the MSL `MixP` array).
pub const MAX_MIX_SRC: usize = 64;

/// A kernel's parameter struct: little-endian 32-bit words in the order
/// the MSL struct declares them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Words(Vec<u8>);

impl Words {
    /// No words yet.
    #[must_use]
    pub fn new() -> Words {
        Words(Vec::with_capacity(64))
    }

    /// A `uint` (a count past `u32` saturates; every caller checks its
    /// shapes far below that first).
    #[must_use]
    pub fn u(mut self, v: usize) -> Words {
        let w = u32::try_from(v).unwrap_or(u32::MAX);
        self.0.extend_from_slice(&w.to_le_bytes());
        self
    }

    /// A `float`.
    #[must_use]
    pub fn f(mut self, v: f32) -> Words {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }

    /// `n` zero words (an array's unused tail, or padding).
    #[must_use]
    pub fn zeros(mut self, n: usize) -> Words {
        self.0
            .resize(self.0.len().saturating_add(n.saturating_mul(4)), 0);
        self
    }

    /// The bytes.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.0
    }

    /// Words written.
    #[must_use]
    pub fn len_words(&self) -> usize {
        self.0.len().checked_div(4).unwrap_or(0)
    }
}
