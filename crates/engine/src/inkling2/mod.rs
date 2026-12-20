//! Inkling 2 full-block kernels in direct PTX, their host
//! formats and `f64` references, and the typed, length-checked launch
//! wrappers ([`Inkling2Kernels`]) that are the only way to run them.
//!
//! One module ([`INKLING2_PTX`], PTX ISA 7.8, `.target sm_80`): the driver
//! JIT-compiles it for whatever device loads it (`sm_120` SASS on an RTX
//! 5070 Ti), with no C++ and no `nvcc`. Each wrapper checks every length
//! against the buffers it is given before the launch, so no kernel indexes
//! past an allocation; the GEMVs and the attention also guard their block
//! index in the PTX itself (`setp.ge.u32`).
//!
//! | kernel | Inkling2 operation (the reference model code) |
//! |---|---|
//! | `rmsnorm_f32` | `rms_norm(x, w, eps)`: `x * rsqrt(mean(x^2) + eps) * w` |
//! | `situ_act_f32` | `weighted_swiglu`: `softcap(g) * sigmoid(g) * softcap(u) * score` |
//! | `q8_0_gemv_f32` | `y = W x`, `q8_0` (MLX affine 8-bit, groups of 64, bf16 scale and bias) |
//! | `nvfp4_e2m1_gemv_f32` | `y = W x`, NVFP4 (E2M1, an E4M3 scale per 16, a global scale) |
//! | `short_conv_f32` | `conv_taps` for one token: the causal short convolution, fixed or projected taps, in-place history |
//! | `moe_router_topk_f32` | `route_experts`: `sigmoid(logits) + bias` top-k, weights `sigmoid` normalised, times the route scale |
//! | `rel_attn_decode_q8_f32` | `relativeSDPA` decode: GQA, relative-position bias and a per-head sink over the `q8_0` KV cache |
//!
//! [`p3`] is Phase 3's second module (GGML `Q8_0` and BF16 projections, the
//! residual add, the KV cache append, and split-K, sliding-window decode
//! attention), loaded and launched beside this one. [`p4`] is Phase 4's
//! third (the embedding, the residual mix, per-head norms and RoPE, the
//! device-indexed `MoE`, `SwiGLU`, the soft cap and argmax, row copies and the
//! loop controller's gate), with its references in [`reference4`]. [`p5`] is
//! Phase 5's fourth (the `q3_g128` and `q2_g128` expert banks, the q4 KV
//! cache, and the cursor kernels one persistent CUDA graph replays at every
//! position), with its references in [`reference5`]; [`repack`] turns the
//! NVFP4/MXFP8 Inkling 2 Mini checkpoint into the banks those kernels read.
//!
//! # File naming
//!
//! Each numbered phase is its own PTX module, so the text of every earlier
//! phase stays exactly as reviewed; the numbers are that history, and every
//! file is live. `pN.rs` holds a phase's typed launch wrappers and `ptxN.rs`
//! its PTX text (`ptx.rs` is phases 2 and 3). `engineN.rs` is the engine
//! code a phase added to [`engine`], and `testsN.rs` and `tests_*.rs` are
//! `#[cfg(test)]` modules.
//!
//! | phase | kernels and engine code |
//! |---|---|
//! | [`p6`], `engine6` | turbo decode step: high-bandwidth GEMVs and fused kernels, about fifteen launches a visit |
//! | [`p6p`], `engine6p` | batched prefill, `n` tokens a step |
//! | [`p7`], `engine7` | the `dspark` drafter on the device and batched verification |
//! | [`p8`], `engine8` | faster speculation, the device word copy, engine state checkpoints |
//! | [`p9`] | faster batched verification projections and the drafter's k-quant projections |
//! | [`p10`] | tensor-core prefill GEMMs and attention, shared-KV verification attention |
//! | [`p11`] | tree speculation's verification and commit on the device |
//! | [`p12`] | the `inkling2v` vision tower on the device |
//!
//! `engine6`, `engine6p`, `engine7` and `engine8` are not declared here:
//! `engine.rs` pulls them in with `#[path]` (`engine6` declares `engine6p`,
//! which declares `engine7`), so their paths read
//! `engine::engine6::engine6p::engine7`. [`reference4`], [`reference5`],
//! [`reference6`] and [`engine_ref`] are `f64` oracles the kernel and engine
//! tests compare against; only tests call them, so they are reference code
//! rather than part of a serving path.
//!
//! [`engine`] builds two whole decode engines on the three modules (the
//! looped Inkling2 decoder and the `dspark` drafter), checked against the
//! `f64` engines of [`engine_ref`].
//!
//! [`weights`] reads the files the weights come in (GGUF v2 and v3, and
//! safetensors with the NVFP4 checkpoints' dtypes), strictly and a tensor
//! at a time, and uploads each in the form its kernel reads.
//!
//! [`serve`] is the loopback Responses server over one engine, and
//! [`schema`] its structured output (a request's JSON schema held byte for
//! byte while the answer decodes), with [`schema_fast`] picking the same
//! tokens without sorting the vocabulary and holding speculative batches to
//! the schema. [`ram_cache`] keeps the server's warm conversation
//! checkpoints in host memory, bounded, instead of on the device.
//!
//! [`tree`] is tree speculation's CPU core: a drafted token tree of at most
//! a verify batch's rows, its attention mask, positions and short
//! convolution sources, and the greedy walk that picks the path to commit.
//!
//! [`vision`] is the vision tower on the host: a request's inline PNG
//! decoded and preprocessed as llama.cpp's `inkling2v` does, the `mmproj`
//! GGUF loaded and checked, and an `f32` reference forward pass.
//! [`jpeg`] decodes the JPEG images a request carries to RGB, byte for byte
//! as `llama.cpp`'s `stb_image` does.
//!
//! Everything here is safe Rust: it builds an [`ApprovedPtx`] (whose
//! constructor is crate-internal) and calls the safe methods of
//! [`crate::ffi::cuda`].
#![forbid(unsafe_code)]

pub mod dflash2_ref;
pub mod engine;
pub mod engine_ref;
mod host;
pub mod jpeg;
pub mod metal;
pub mod p10;
pub mod p11;
pub mod p12;
pub mod p3;
pub mod p4;
pub mod p5;
pub mod p6;
pub mod p6p;
pub mod p7;
pub mod p8;
pub mod p9;
mod ptx;
mod ptx10;
mod ptx11;
mod ptx12;
mod ptx4;
mod ptx5;
mod ptx6;
mod ptx6p;
mod ptx7;
mod ptx8;
mod ptx9;
pub mod ram_cache;
pub mod reference;
pub mod reference4;
pub mod reference5;
pub mod reference6;
pub mod repack;
pub mod schema;
pub mod schema_fast;
pub mod serve;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests10;
#[cfg(test)]
mod tests4;
#[cfg(test)]
mod tests5;
#[cfg(test)]
mod tests6;
#[cfg(test)]
mod tests6p;
#[cfg(test)]
mod tests7;
#[cfg(test)]
mod tests8;
#[cfg(test)]
mod tests9;
#[cfg(test)]
mod tests_engine5;
#[cfg(test)]
mod tests_engine6;
#[cfg(test)]
mod tests_jpeg;
#[cfg(test)]
mod tests_schema_fast;
pub mod tree;
pub mod vision;
pub mod vision_cuda;
pub mod weights;

use core::marker::PhantomData;

pub use host::{Nvfp4HostMatrix, Q8HostMatrix, bf16_to_f32, e2m1_to_f32, e4m3_to_f32, f32_to_bf16};
pub use p3::{
    Bf16Matrix, INKLING2_P3_PTX, Inkling2P3Kernels, MAX_SPLITS, P3_ENTRIES, SplitKScratch, attended,
};
pub use p4::{
    HeadNorm, HeadRope, HeadWeight, INKLING2_P4_PTX, Inkling2P4Kernels, MAX_MIX_SOURCES,
    MixSources, Nvfp4Bank, P4_ENTRIES, RESIDUAL_EPSILON, RelTable, RopeTable, RowList,
    log_scale_tau,
};
pub use p5::{
    CursorAttention, DecodeCursor, INKLING2_P5_PTX, Inkling2P5Kernels, KvRef, LowBitBank,
    LowBitHostMatrix, LowBitOut, LowBits, P5_ENTRIES, Q4HostRows, Q4KvCache, TauTable,
};
pub use p6::{
    ConvResidual, GateOperands, GateScratch, HeadParts, INKLING2_P6_PTX, Inkling2P6Kernels,
    InputStage, LowBitBank6, P6_ENTRIES, ProjMatrix, ProjRef, QkvPost, Segments, relayout_words,
};
pub use p6p::{INKLING2_P6P_PTX, Inkling2P6pKernels, P6P_ENTRIES};
pub use p7::{
    BatchParts, BatchSplit, INKLING2_P7_PTX, Inkling2P7Kernels, MAX_BATCH_ROWS, P7_ENTRIES,
    RopePairs, TapSource, TapStep,
};
pub use p8::{
    ACTIVE_WORDS, ConvRows, INKLING2_P8_PTX, Inkling2P8Kernels, MAX_ACTIVE_EXPERTS,
    MAX_BUCKET_ENTRIES, MAX_SHORTLIST, P8_ENTRIES,
};
pub use p9::{
    GgmlKHostMatrix, GgmlKMatrix, INKLING2_P9_PTX, Inkling2P9Kernels, KQ_BLOCK, KQuant, LanesCopy,
    P9_ENTRIES, lanes_copy_len, topk9_scratch_len,
};
pub use p10::{
    INKLING2_P10_PTX, Inkling2P10Kernels, P10_ENTRIES, TOK_MAX_GROUP, TOK_ROWS, attn_parts_len,
};
pub use p11::{INKLING2_P11_PTX, Inkling2P11Kernels, MOVE_WORDS, P11_ENTRIES, TREE_WORDS};
pub use reference::AttentionShape;
pub use weights::{
    GgmlQ8HostMatrix, GgmlQ8Matrix, GgmlType, GgufFile, GgufTensor, GgufValue, GpuTensor,
    SafeDtype, SafetensorsHeader, SafetensorsShard, SafetensorsTensor, WeightsError, f16_to_f32,
    nvfp4_from_safetensors, upload_gguf_tensor_to_gpu, upload_safetensors_tensor,
};

use crate::Refusal;
use crate::ffi::cuda::{
    ApprovedPtx, Arg, Buffer, Context, Function, KernelParam, LaunchDims, Module, PinnedBytes,
    Stream,
};

/// Threads per block of every Inkling2 kernel (eight warps).
pub const BLOCK_THREADS: u32 = 256;

/// The attention kernel's head width (Inkling2's `head_dim`, the affine
/// KV cache's 128-wide rows).
pub const HEAD_DIM: usize = 128;

/// `q8_0`'s group: 64 weights share one scale and one bias.
pub const Q8_GROUP: usize = 64;

/// NVFP4's block: 16 weights share one E4M3 scale.
pub const NVFP4_BLOCK: usize = 16;

/// E2M1 weights per packed `u32` word.
pub const NVFP4_PER_WORD: usize = 8;

/// The most experts the router's one block ranks (one thread each).
pub const MAX_EXPERTS: usize = 256;

/// The floor under the chosen sigmoids' sum before the router divides.
pub const ROUTER_WEIGHT_FLOOR: f32 = 1e-20;

/// The Inkling2 module's PTX text.
pub const INKLING2_PTX: ApprovedPtx = ApprovedPtx::new("inkling2-full-block", ptx::TEXT);

/// One `.entry` of [`INKLING2_PTX`] and its parameter kinds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EntrySpec {
    /// The entry's name.
    pub name: &'static str,
    /// Its parameters, in order.
    pub params: &'static [KernelParam],
}

use KernelParam::{F32, Pointer as P, U32};

/// The seven entries of [`INKLING2_PTX`], in source order. Loading refuses a
/// text whose own `.entry` lists differ.
pub const ENTRIES: [EntrySpec; 7] = [
    EntrySpec {
        name: "rmsnorm_f32",
        params: &[P, P, P, U32, F32],
    },
    EntrySpec {
        name: "situ_act_f32",
        params: &[P, P, P, U32, F32, F32, F32],
    },
    EntrySpec {
        name: "q8_0_gemv_f32",
        params: &[P, P, P, P, P, U32, U32],
    },
    EntrySpec {
        name: "nvfp4_e2m1_gemv_f32",
        params: &[P, P, P, P, U32, U32, F32],
    },
    EntrySpec {
        name: "short_conv_f32",
        params: &[P, P, P, P, P, U32, U32, U32, U32],
    },
    EntrySpec {
        name: "moe_router_topk_f32",
        params: &[P, P, P, P, U32, U32, U32, F32],
    },
    EntrySpec {
        name: "rel_attn_decode_q8_f32",
        params: &[P, P, P, P, P, P, P, P, P, P, U32, U32, U32, U32, U32, F32],
    },
];

pub(crate) fn shape(kernel: &'static str, detail: impl Into<String>) -> Refusal {
    Refusal::Shape {
        kernel,
        detail: detail.into(),
    }
}

pub(crate) fn exact_len(
    kernel: &'static str,
    what: &str,
    expected: Option<usize>,
    actual: usize,
) -> Result<(), Refusal> {
    let expected = expected.ok_or(Refusal::Size)?;
    if expected == actual {
        Ok(())
    } else {
        Err(shape(
            kernel,
            format!("{what}: {actual} elements, expected {expected}"),
        ))
    }
}

fn u32_of(value: usize) -> Result<u32, Refusal> {
    u32::try_from(value).map_err(|_| Refusal::Size)
}

/// `text` with `//` and `/* */` comments replaced by spaces.
fn strip_comments(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while !rest.is_empty() {
        if let Some(after) = rest.strip_prefix("//") {
            let end = after.find('\n').unwrap_or(after.len());
            out.push(' ');
            rest = after.get(end..).unwrap_or_default();
        } else if let Some(after) = rest.strip_prefix("/*") {
            let end = after
                .find("*/")
                .map_or(after.len(), |i| i.saturating_add(2));
            out.push(' ');
            rest = after.get(end..).unwrap_or_default();
        } else {
            let mut chars = rest.chars();
            if let Some(c) = chars.next() {
                out.push(c);
            }
            rest = chars.as_str();
        }
    }
    out
}

/// Validate a PTX text's header (`.version 7.8`, `.target sm_80`,
/// `.address_size 64`) and return every `.entry` with its parameter kinds.
///
/// # Errors
///
/// `Shape` for a missing or different header directive, an `.entry`
/// without a name or with an unbalanced or unsupported parameter list, or a
/// repeated entry.
pub fn parse_entries(text: &str) -> Result<Vec<(String, Vec<KernelParam>)>, Refusal> {
    let bad = |detail: String| shape("ptx", detail);
    let code = strip_comments(text);
    let mut words = code.split_whitespace();
    let mut header = (false, false, false);
    while let Some(word) = words.next() {
        match word {
            ".version" => header.0 = words.next() == Some("7.8"),
            ".target" => header.1 = words.next() == Some("sm_80"),
            ".address_size" => header.2 = words.next() == Some("64"),
            _ => {}
        }
    }
    if header != (true, true, true) {
        return Err(bad(String::from(
            "not .version 7.8, .target sm_80, .address_size 64",
        )));
    }
    let mut entries: Vec<(String, Vec<KernelParam>)> = Vec::new();
    let mut rest = code.as_str();
    while let Some(at) = rest.find(".entry") {
        let after = rest
            .get(at.saturating_add(".entry".len())..)
            .unwrap_or_default()
            .trim_start();
        let name_end = after
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .unwrap_or(after.len());
        let name = after.get(..name_end).unwrap_or_default();
        if name.is_empty() {
            return Err(bad(String::from(".entry without a name")));
        }
        let tail = after.get(name_end..).unwrap_or_default().trim_start();
        let list = tail
            .strip_prefix('(')
            .ok_or_else(|| bad(format!("{name}: no parameter list")))?;
        let close = list
            .find(')')
            .ok_or_else(|| bad(format!("{name}: unbalanced (")))?;
        let mut params = Vec::new();
        for item in list.get(..close).unwrap_or_default().split(',') {
            let tokens: Vec<&str> = item.split_whitespace().collect();
            let kind = match tokens.as_slice() {
                [".param", ty, n] if !n.is_empty() && !n.starts_with('.') => match *ty {
                    ".u64" => P,
                    ".u32" => U32,
                    ".s32" => KernelParam::I32,
                    ".f32" => F32,
                    other => return Err(bad(format!("{name}: parameter type {other}"))),
                },
                _ => return Err(bad(format!("{name}: parameter {item:?}"))),
            };
            params.push(kind);
        }
        if entries.iter().any(|(n, _)| n == name) {
            return Err(bad(format!("repeated .entry {name}")));
        }
        entries.push((name.to_owned(), params));
        rest = list.get(close..).unwrap_or_default();
    }
    Ok(entries)
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for u32 {}
    impl Sealed for u16 {}
    impl Sealed for u8 {}
}

/// A plain element a device slice holds: every bit pattern valid, no
/// padding, moved as its native-endian bytes.
pub trait Element: Copy + Default + sealed::Sealed {
    /// Bytes per element.
    const BYTES: usize;
    /// Append its bytes.
    fn put(self, out: &mut Vec<u8>);
    /// Read one from exactly [`Element::BYTES`] bytes.
    fn get(bytes: &[u8]) -> Self;
}

macro_rules! element {
    ($t:ty, $n:literal) => {
        impl Element for $t {
            const BYTES: usize = $n;
            fn put(self, out: &mut Vec<u8>) {
                out.extend_from_slice(&self.to_ne_bytes());
            }
            fn get(bytes: &[u8]) -> Self {
                let mut a = [0_u8; $n];
                a.copy_from_slice(bytes.get(..$n).unwrap_or(&[0_u8; $n]));
                <$t>::from_ne_bytes(a)
            }
        }
    };
}
element!(f32, 4);
element!(u32, 4);
element!(u16, 2);
element!(u8, 1);

/// A device buffer of `len` elements of `T`.
pub struct DeviceSlice<T: Element> {
    buffer: Buffer,
    len: usize,
    _elem: PhantomData<T>,
}

impl<T: Element> core::fmt::Debug for DeviceSlice<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "DeviceSlice({} x {} bytes)", self.len, T::BYTES)
    }
}

impl<T: Element> DeviceSlice<T> {
    /// A new buffer holding `values`.
    ///
    /// # Errors
    ///
    /// `Shape` for no values; as [`Context::alloc`] and [`Buffer::upload`].
    pub fn upload(ctx: &Context, values: &[T]) -> Result<DeviceSlice<T>, Refusal> {
        if values.is_empty() {
            return Err(shape("device slice", "no elements"));
        }
        let bytes = values.len().checked_mul(T::BYTES).ok_or(Refusal::Size)?;
        let buffer = ctx.alloc(bytes)?;
        let slice = DeviceSlice {
            buffer,
            len: values.len(),
            _elem: PhantomData,
        };
        slice.write(values)?;
        Ok(slice)
    }

    /// A new buffer of `len` zeros.
    ///
    /// # Errors
    ///
    /// As [`DeviceSlice::upload`].
    pub fn zeroed(ctx: &Context, len: usize) -> Result<DeviceSlice<T>, Refusal> {
        DeviceSlice::upload(ctx, &vec![T::default(); len])
    }

    /// A new buffer of `len` elements, not written: scratch its user writes
    /// in full before any read (the vision tower's activations and streamed
    /// weights), so no host zeros are copied for it.
    ///
    /// # Errors
    ///
    /// `Shape` for no elements; as [`Context::alloc`].
    pub fn scratch(ctx: &Context, len: usize) -> Result<DeviceSlice<T>, Refusal> {
        if len == 0 {
            return Err(shape("device slice", "no elements"));
        }
        let bytes = len.checked_mul(T::BYTES).ok_or(Refusal::Size)?;
        Ok(DeviceSlice {
            buffer: ctx.alloc(bytes)?,
            len,
            _elem: PhantomData,
        })
    }

    /// Overwrite the whole buffer with `values` (exactly its length).
    ///
    /// # Errors
    ///
    /// `Shape` for another length; as [`Buffer::upload`].
    pub fn write(&self, values: &[T]) -> Result<(), Refusal> {
        exact_len("device slice", "write", Some(self.len), values.len())?;
        let mut bytes = Vec::with_capacity(values.len().saturating_mul(T::BYTES));
        for &v in values {
            v.put(&mut bytes);
        }
        self.buffer.upload(&bytes)
    }

    /// The whole buffer. Like [`Buffer::download`], this waits for the
    /// legacy default stream only: after a launch on a kernel stream, call
    /// [`Stream::synchronize`] first, or use [`DeviceSlice::read_on`].
    ///
    /// # Errors
    ///
    /// As [`Buffer::download`].
    pub fn read(&self) -> Result<Vec<T>, Refusal> {
        let mut bytes = vec![0_u8; self.len.saturating_mul(T::BYTES)];
        self.buffer.download(&mut bytes)?;
        Ok(bytes.chunks_exact(T::BYTES).map(T::get).collect())
    }

    /// The whole buffer once everything queued on `stream` has run
    /// ([`Buffer::download_on`]): the race-free read after a launch.
    ///
    /// # Errors
    ///
    /// As [`Buffer::download_on`].
    pub fn read_on(&self, stream: &Stream) -> Result<Vec<T>, Refusal> {
        let mut bytes = vec![0_u8; self.len.saturating_mul(T::BYTES)];
        self.buffer.download_on(stream, &mut bytes)?;
        Ok(bytes.chunks_exact(T::BYTES).map(T::get).collect())
    }

    /// Synchronise `stream` and read only `len` elements starting at element
    /// `offset` directly as host words (avoiding full-buffer downloads).
    ///
    /// # Errors
    ///
    /// Returns [`Refusal::Shape`] if `offset + len > self.len`, or CUDA error.
    pub fn read_words_range_on(
        &self,
        stream: &Stream,
        offset: usize,
        len: usize,
    ) -> Result<Vec<T>, Refusal>
    where
        T: crate::ffi::cuda::HostWord + Default,
    {
        let end = offset
            .checked_add(len)
            .ok_or_else(|| shape("device slice", "range overflow"))?;
        if end > self.len {
            return Err(shape("device slice", "range past buffer"));
        }
        stream.synchronize()?;
        let mut out = vec![T::default(); len];
        if len > 0 {
            let byte_off = offset
                .checked_mul(T::BYTES)
                .ok_or_else(|| shape("device slice", "byte offset overflow"))?;
            self.buffer.download_words(byte_off, &mut out)?;
        }
        Ok(out)
    }

    /// Overwrite the first `values.len()` elements of this device slice directly
    /// from host memory (no intermediate byte packing).
    ///
    /// # Errors
    ///
    /// Returns `Shape` if `values.len() > self.len`, or CUDA error on upload failure.
    pub fn write_prefix_words(&self, values: &[T]) -> Result<(), Refusal>
    where
        T: crate::ffi::cuda::HostWord,
    {
        if values.len() > self.len {
            return Err(shape("device slice", "prefix write past buffer"));
        }
        if values.is_empty() {
            return Ok(());
        }
        self.buffer.upload_words(0, values)
    }

    /// Overwrite every element of this device slice with zero words (used for
    /// clearing temporary `LoRA` weights from CUDA VRAM before drop).
    ///
    /// # Errors
    ///
    /// Returns CUDA error on upload failure.
    pub fn zero_all_words(&self) -> Result<(), Refusal>
    where
        T: crate::ffi::cuda::HostWord + Default,
    {
        if self.len == 0 {
            return Ok(());
        }
        let zeros = vec![T::default(); self.len];
        self.buffer.upload_words(0, &zeros)
    }

    /// Queue a copy of `n` elements staged at byte `off` of `staging`
    /// ([`stage`]) into this buffer's first `n` on `stream`, in order with
    /// its launches (no host wait).
    ///
    /// # Errors
    ///
    /// `Shape` for `n` of 0 or past the buffer; as
    /// [`Buffer::upload_async`].
    pub fn upload_from(
        &self,
        stream: &Stream,
        (staging, off): (&PinnedBytes, usize),
        n: usize,
    ) -> Result<(), Refusal> {
        if n == 0 || n > self.len {
            return Err(shape("device slice", "an upload of 0 or past the buffer"));
        }
        self.buffer
            .upload_async(stream, 0, (staging, off), n.saturating_mul(T::BYTES))
    }

    /// Queue a copy of this buffer's first `n` elements into `staging` at
    /// byte `off` on `stream`, after its launches; [`staged`] reads them
    /// (waiting for the copy alone, not the stream).
    ///
    /// # Errors
    ///
    /// As [`DeviceSlice::upload_from`] and [`Buffer::download_async`].
    pub fn download_into(
        &self,
        stream: &Stream,
        (staging, off): (&PinnedBytes, usize),
        n: usize,
    ) -> Result<(), Refusal> {
        if n == 0 || n > self.len {
            return Err(shape("device slice", "a download of 0 or past the buffer"));
        }
        self.buffer
            .download_async(stream, 0, (staging, off), n.saturating_mul(T::BYTES))
    }

    /// Elements.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Never (no empty device slice is made).
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The underlying buffer.
    #[must_use]
    pub const fn buffer(&self) -> &Buffer {
        &self.buffer
    }

    /// Borrow a checked sub-range of `len` elements starting at element `offset`.
    ///
    /// # Errors
    ///
    /// Returns [`Refusal::Shape`] if `len == 0` or `offset + len > self.len`.
    pub fn subslice(&self, offset: usize, len: usize) -> Result<DeviceSlice<T>, Refusal> {
        let end = offset
            .checked_add(len)
            .ok_or_else(|| shape("device slice", "subslice overflow"))?;
        if len == 0 || end > self.len {
            return Err(shape("device slice", "subslice out of bounds"));
        }
        let byte_off = offset.checked_mul(T::BYTES).ok_or(Refusal::Size)?;
        let byte_len = len.checked_mul(T::BYTES).ok_or(Refusal::Size)?;
        Ok(DeviceSlice {
            buffer: self.buffer.subslice(byte_off, byte_len)?,
            len,
            _elem: PhantomData,
        })
    }

    pub(crate) fn arg(&self) -> Arg<'_> {
        Arg::Buffer(&self.buffer)
    }

    pub(crate) fn is_same<U: Element>(&self, other: &DeviceSlice<U>) -> bool {
        self.buffer.is_same(&other.buffer)
    }
}

/// Byte alignment for sub-allocated [`DeviceArena`] buffers (matches CUDA's
/// `cuMemAlloc_v2` 256-byte pointer alignment guarantee).
const ARENA_ALIGN: usize = 256;

/// Plans exact slab byte sizes for a [`DeviceArena`] so hundreds of model
/// tensors pack at 256-byte alignment inside a handful of slabs instead of
/// paying NVIDIA's 2 MiB per-`cuMemAlloc_v2` page rounding on every tensor.
#[derive(Clone, Debug)]
pub struct DeviceArenaPlan {
    max_slab_bytes: usize,
    slab_sizes: Vec<usize>,
}

impl DeviceArenaPlan {
    /// Start an empty arena plan whose slabs are capped at `max_slab_bytes`
    /// (individual tensors larger than `max_slab_bytes` receive their own exact slab).
    #[must_use]
    pub const fn new(max_slab_bytes: usize) -> Self {
        Self {
            max_slab_bytes,
            slab_sizes: Vec::new(),
        }
    }

    /// Reserve space for one allocation of `bytes` bytes (rounded up to 256-byte alignment).
    ///
    /// # Errors
    ///
    /// Returns [`Refusal::Size`] if `bytes == 0` or alignment overflows `usize`.
    pub fn reserve(&mut self, bytes: usize) -> Result<(), Refusal> {
        if bytes == 0 {
            return Err(Refusal::Size);
        }
        let aligned = bytes
            .checked_next_multiple_of(ARENA_ALIGN)
            .ok_or(Refusal::Size)?;
        if let Some(last) = self.slab_sizes.last_mut()
            && let Some(next) = last.checked_add(aligned)
            && next <= self.max_slab_bytes
        {
            *last = next;
            return Ok(());
        }
        self.slab_sizes.push(aligned);
        Ok(())
    }

    /// Reserve space for `len` elements of `T`.
    ///
    /// # Errors
    ///
    /// Returns [`Refusal::Size`] on zero length or overflow.
    pub fn reserve_elems<T: Element>(&mut self, len: usize) -> Result<(), Refusal> {
        let bytes = len.checked_mul(T::BYTES).ok_or(Refusal::Size)?;
        self.reserve(bytes)
    }

    /// Allocate every planned slab on `ctx` and return a ready [`DeviceArena`].
    ///
    /// # Errors
    ///
    /// Propagates [`Context::alloc`] errors (e.g., `CUDA_ERROR_OUT_OF_MEMORY`).
    pub fn allocate(&self, ctx: &Context) -> Result<DeviceArena, Refusal> {
        let mut slabs = Vec::with_capacity(self.slab_sizes.len());
        for &sz in &self.slab_sizes {
            slabs.push(ctx.alloc(sz)?);
        }
        Ok(DeviceArena {
            ctx: ctx.clone(),
            slabs,
            slab_idx: 0,
            cursor: 0,
        })
    }
}

/// Sub-allocated CUDA VRAM arena handing out 256-byte-aligned [`DeviceSlice`]
/// views backed by shared slabs from [`DeviceArenaPlan::allocate`].
pub struct DeviceArena {
    ctx: Context,
    slabs: Vec<Buffer>,
    slab_idx: usize,
    cursor: usize,
}

impl core::fmt::Debug for DeviceArena {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "DeviceArena(slabs={}, slab_idx={}, cursor={})",
            self.slabs.len(),
            self.slab_idx,
            self.cursor
        )
    }
}

impl DeviceArena {
    fn alloc_buffer(&mut self, bytes: usize) -> Result<Buffer, Refusal> {
        if bytes == 0 {
            return Err(shape("device arena", "no elements"));
        }
        let aligned = bytes
            .checked_next_multiple_of(ARENA_ALIGN)
            .ok_or(Refusal::Size)?;
        while let Some(slab) = self.slabs.get(self.slab_idx) {
            if let Some(end) = self.cursor.checked_add(bytes)
                && end <= slab.bytes()
            {
                let buf = slab.subslice(self.cursor, bytes)?;
                self.cursor = self.cursor.saturating_add(aligned);
                return Ok(buf);
            }
            self.slab_idx = self.slab_idx.saturating_add(1);
            self.cursor = 0;
        }
        self.ctx.alloc(bytes)
    }

    /// Sub-allocate an uninitialized [`DeviceSlice`] of `len` elements.
    ///
    /// # Errors
    ///
    /// `Shape` for zero elements; `Size` on overflow; as [`Context::alloc`].
    pub fn scratch<T: Element>(&mut self, len: usize) -> Result<DeviceSlice<T>, Refusal> {
        if len == 0 {
            return Err(shape("device slice", "no elements"));
        }
        let bytes = len.checked_mul(T::BYTES).ok_or(Refusal::Size)?;
        Ok(DeviceSlice {
            buffer: self.alloc_buffer(bytes)?,
            len,
            _elem: PhantomData,
        })
    }

    /// Sub-allocate a [`DeviceSlice`] and upload `values`.
    ///
    /// # Errors
    ///
    /// `Shape` for empty slice; as [`DeviceArena::scratch`] and [`Buffer::upload`].
    pub fn upload<T: Element>(&mut self, values: &[T]) -> Result<DeviceSlice<T>, Refusal> {
        let slice = self.scratch(values.len())?;
        slice.write(values)?;
        Ok(slice)
    }

    /// Sub-allocate a [`DeviceSlice`] of `len` zeros.
    ///
    /// # Errors
    ///
    /// As [`DeviceArena::upload`].
    pub fn zeroed<T: Element>(&mut self, len: usize) -> Result<DeviceSlice<T>, Refusal> {
        self.upload(&vec![T::default(); len])
    }
}

/// Write `values` into `staging` at byte `off` (after every copy in flight
/// from or into it), for [`DeviceSlice::upload_from`].
///
/// # Errors
///
/// As [`PinnedBytes::write`].
pub fn stage<T: Element>(staging: &PinnedBytes, off: usize, values: &[T]) -> Result<(), Refusal> {
    let mut bytes = Vec::with_capacity(values.len().saturating_mul(T::BYTES));
    for &v in values {
        v.put(&mut bytes);
    }
    staging.write(off, &bytes)
}

/// `n` values of `staging` at byte `off` (after every copy in flight, a
/// [`DeviceSlice::download_into`] among them).
///
/// # Errors
///
/// As [`PinnedBytes::read`].
pub fn staged<T: Element>(staging: &PinnedBytes, off: usize, n: usize) -> Result<Vec<T>, Refusal> {
    let mut bytes = vec![0_u8; n.saturating_mul(T::BYTES)];
    staging.read(off, &mut bytes)?;
    Ok(bytes.chunks_exact(T::BYTES).map(T::get).collect())
}

/// The scalar arguments of [`Inkling2Kernels::situ_act`]: Inkling2's
/// `mlp_gate_softcap`, `mlp_up_softcap` (a cap of zero or less is off) and
/// the expert's routing score.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SituParams {
    /// `mlp_gate_softcap`.
    pub gate_cap: f32,
    /// `mlp_up_softcap`.
    pub up_cap: f32,
    /// The routing weight applied before the down projection.
    pub score: f32,
}

impl Default for SituParams {
    fn default() -> Self {
        SituParams {
            gate_cap: 0.0,
            up_cap: 0.0,
            score: 1.0,
        }
    }
}

/// A [`Q8HostMatrix`] in device memory.
#[derive(Debug)]
pub struct Q8Matrix {
    rows: u32,
    k: u32,
    q: DeviceSlice<u8>,
    scales: DeviceSlice<u16>,
    biases: DeviceSlice<u16>,
}

impl Q8Matrix {
    /// Upload `host`.
    ///
    /// # Errors
    ///
    /// `Size` past `u32` dimensions; as [`DeviceSlice::upload`].
    pub fn upload(ctx: &Context, host: &Q8HostMatrix) -> Result<Q8Matrix, Refusal> {
        Ok(Q8Matrix {
            rows: u32_of(host.rows())?,
            k: u32_of(host.k())?,
            q: DeviceSlice::upload(ctx, host.q())?,
            scales: DeviceSlice::upload(ctx, host.scales())?,
            biases: DeviceSlice::upload(ctx, host.biases())?,
        })
    }

    /// Rows.
    #[must_use]
    pub const fn rows(&self) -> u32 {
        self.rows
    }

    /// Columns.
    #[must_use]
    pub const fn k(&self) -> u32 {
        self.k
    }

    /// Device bytes.
    #[must_use]
    pub fn device_bytes(&self) -> usize {
        self.q
            .buffer()
            .bytes()
            .saturating_add(self.scales.buffer().bytes())
            .saturating_add(self.biases.buffer().bytes())
    }
}

/// An [`Nvfp4HostMatrix`] in device memory.
#[derive(Debug)]
pub struct Nvfp4Matrix {
    rows: u32,
    k: u32,
    packed: DeviceSlice<u32>,
    scales: DeviceSlice<u8>,
    global_scale: f32,
}

impl Nvfp4Matrix {
    /// Upload `host`.
    ///
    /// # Errors
    ///
    /// `Size` past `u32` dimensions; as [`DeviceSlice::upload`].
    pub fn upload(ctx: &Context, host: &Nvfp4HostMatrix) -> Result<Nvfp4Matrix, Refusal> {
        Ok(Nvfp4Matrix {
            rows: u32_of(host.rows())?,
            k: u32_of(host.k())?,
            packed: DeviceSlice::upload(ctx, host.packed())?,
            scales: DeviceSlice::upload(ctx, host.scales())?,
            global_scale: host.global_scale(),
        })
    }

    /// Rows.
    #[must_use]
    pub const fn rows(&self) -> u32 {
        self.rows
    }

    /// Columns.
    #[must_use]
    pub const fn k(&self) -> u32 {
        self.k
    }
}

/// A `q8_0` K and V cache in device memory: `kv_heads * capacity` rows of
/// 128 each (row `kv_head * capacity + position`).
#[derive(Debug)]
pub struct Q8KvCache {
    kv_heads: u32,
    capacity: u32,
    k: Q8Matrix,
    v: Q8Matrix,
}

impl Q8KvCache {
    /// Device bytes of K and V.
    #[must_use]
    pub fn device_bytes(&self) -> usize {
        self.k.device_bytes().saturating_add(self.v.device_bytes())
    }

    /// Upload the K and V caches (each `kv_heads * capacity` rows of 128).
    ///
    /// # Errors
    ///
    /// `Shape` for caches of another shape; as [`Q8Matrix::upload`].
    pub fn upload(
        ctx: &Context,
        kv_heads: usize,
        capacity: usize,
        k: &Q8HostMatrix,
        v: &Q8HostMatrix,
    ) -> Result<Q8KvCache, Refusal> {
        let rows = kv_heads.checked_mul(capacity);
        for m in [k, v] {
            exact_len("q8_0 KV cache", "rows", rows, m.rows())?;
            exact_len("q8_0 KV cache", "width", Some(HEAD_DIM), m.k())?;
        }
        Ok(Q8KvCache {
            kv_heads: u32_of(kv_heads)?,
            capacity: u32_of(capacity)?,
            k: Q8Matrix::upload(ctx, k)?,
            v: Q8Matrix::upload(ctx, v)?,
        })
    }

    /// KV heads.
    #[must_use]
    pub const fn kv_heads(&self) -> u32 {
        self.kv_heads
    }

    /// Positions held per KV head.
    #[must_use]
    pub const fn capacity(&self) -> u32 {
        self.capacity
    }

    /// An empty cache (every byte zero) of `kv_heads * capacity` rows.
    ///
    /// # Errors
    ///
    /// `Size` past the platform's integers; as [`Q8KvCache::upload`].
    pub fn zeroed(ctx: &Context, kv_heads: usize, capacity: usize) -> Result<Q8KvCache, Refusal> {
        let rows = kv_heads.checked_mul(capacity).ok_or(Refusal::Size)?;
        let elements = rows.checked_mul(HEAD_DIM).ok_or(Refusal::Size)?;
        let groups = elements.checked_div(Q8_GROUP).ok_or(Refusal::Size)?;
        let empty = || {
            Q8HostMatrix::new(
                rows,
                HEAD_DIM,
                vec![0; elements],
                vec![0; groups],
                vec![0; groups],
            )
        };
        Q8KvCache::upload(ctx, kv_heads, capacity, &empty()?, &empty()?)
    }

    /// The K and V caches read back.
    ///
    /// # Errors
    ///
    /// As [`DeviceSlice::read`] and [`Q8HostMatrix::new`].
    pub fn download(&self) -> Result<(Q8HostMatrix, Q8HostMatrix), Refusal> {
        let read = |m: &Q8Matrix| -> Result<Q8HostMatrix, Refusal> {
            Q8HostMatrix::new(
                usize::try_from(m.rows).map_err(|_| Refusal::Size)?,
                usize::try_from(m.k).map_err(|_| Refusal::Size)?,
                m.q.read()?,
                m.scales.read()?,
                m.biases.read()?,
            )
        };
        Ok((read(&self.k)?, read(&self.v)?))
    }
}

/// The shape of a [`Inkling2Kernels::short_conv`] step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConvShape {
    /// Channels (one thread each).
    pub channels: u32,
    /// Taps (`sconv_kernel_size`); the history holds `n_conv - 1` rows.
    pub n_conv: u32,
    /// Heads of the projected taps (`[heads, n_conv]`), when given.
    pub heads: u32,
}

/// The loaded Inkling2 module and its seven kernels, with typed,
/// length-checked launches on a stream (capturable into a graph).
#[derive(Debug)]
pub struct Inkling2Kernels {
    module: Module,
    rmsnorm: Function,
    situ: Function,
    q8: Function,
    nvfp4: Function,
    conv: Function,
    router: Function,
    attention: Function,
}

impl Inkling2Kernels {
    /// Check [`INKLING2_PTX`]'s entries against [`ENTRIES`], JIT-load it in
    /// `ctx`, and resolve the seven entries.
    ///
    /// # Errors
    ///
    /// `Shape` for a text whose entries differ from the table; as
    /// [`Context::load_approved`] and [`Module::function_typed`].
    pub fn load(ctx: &Context) -> Result<Inkling2Kernels, Refusal> {
        let declared = parse_entries(INKLING2_PTX.text())?;
        let expected: Vec<(String, Vec<KernelParam>)> = ENTRIES
            .iter()
            .map(|e| (e.name.to_owned(), e.params.to_vec()))
            .collect();
        if declared != expected {
            return Err(shape("ptx", "the .entry lists differ from ENTRIES"));
        }
        let module = ctx.load_approved(&INKLING2_PTX)?;
        let f = |i: usize| -> Result<Function, Refusal> {
            let e = ENTRIES.get(i).ok_or(Refusal::Size)?;
            module.function_typed(e.name, e.params.to_vec())
        };
        Ok(Inkling2Kernels {
            rmsnorm: f(0)?,
            situ: f(1)?,
            q8: f(2)?,
            nvfp4: f(3)?,
            conv: f(4)?,
            router: f(5)?,
            attention: f(6)?,
            module,
        })
    }

    /// The loaded module.
    #[must_use]
    pub const fn module(&self) -> &Module {
        &self.module
    }

    /// The seven functions, in [`ENTRIES`] order.
    #[must_use]
    pub fn functions(&self) -> [&Function; 7] {
        [
            &self.rmsnorm,
            &self.situ,
            &self.q8,
            &self.nvfp4,
            &self.conv,
            &self.router,
            &self.attention,
        ]
    }

    /// `y = rms_norm(x, w, eps)` over each row of `n` of `x`.
    ///
    /// # Errors
    ///
    /// `Shape` unless `w` has `n` elements and `x` and `y` one whole number
    /// of rows; otherwise as a launch.
    pub fn rmsnorm(
        &self,
        stream: &Stream,
        x: &DeviceSlice<f32>,
        w: &DeviceSlice<f32>,
        y: &DeviceSlice<f32>,
        n: u32,
        eps: f32,
    ) -> Result<(), Refusal> {
        let n_usize = usize::try_from(n).map_err(|_| Refusal::Size)?;
        exact_len("rmsnorm", "weights", Some(n_usize), w.len())?;
        let rows = x
            .len()
            .checked_div(n_usize)
            .ok_or_else(|| shape("rmsnorm", "n 0"))?;
        exact_len("rmsnorm", "x", rows.checked_mul(n_usize), x.len())?;
        exact_len("rmsnorm", "y", Some(x.len()), y.len())?;
        let args = [x.arg(), w.arg(), y.arg(), Arg::U32(n), Arg::F32(eps)];
        self.rmsnorm.launch_dims(
            Some(stream),
            LaunchDims::linear(u32_of(rows)?, BLOCK_THREADS),
            &args,
        )
    }

    /// `out = softcap(gate) * sigmoid(gate) * softcap(up) * score`.
    ///
    /// # Errors
    ///
    /// `Shape` unless all three have one length; otherwise as a launch.
    pub fn situ_act(
        &self,
        stream: &Stream,
        gate: &DeviceSlice<f32>,
        up: &DeviceSlice<f32>,
        out: &DeviceSlice<f32>,
        p: SituParams,
    ) -> Result<(), Refusal> {
        exact_len("situ_act", "up", Some(gate.len()), up.len())?;
        exact_len("situ_act", "out", Some(gate.len()), out.len())?;
        let n = u32_of(gate.len())?;
        let args = [
            gate.arg(),
            up.arg(),
            out.arg(),
            Arg::U32(n),
            Arg::F32(p.gate_cap),
            Arg::F32(p.up_cap),
            Arg::F32(p.score),
        ];
        self.situ.launch_dims(
            Some(stream),
            LaunchDims::linear(n.div_ceil(BLOCK_THREADS), BLOCK_THREADS),
            &args,
        )
    }

    /// `y = W x` over a `q8_0` matrix (`x` of `k`, `y` of `rows`, `y` not
    /// `x`).
    ///
    /// # Errors
    ///
    /// `Shape` for `x` or `y` of the wrong length or aliased; otherwise as
    /// a launch.
    pub fn q8_0_gemv(
        &self,
        stream: &Stream,
        w: &Q8Matrix,
        x: &DeviceSlice<f32>,
        y: &DeviceSlice<f32>,
    ) -> Result<(), Refusal> {
        exact_len("q8_0_gemv", "x", usize::try_from(w.k).ok(), x.len())?;
        exact_len("q8_0_gemv", "y", usize::try_from(w.rows).ok(), y.len())?;
        if x.is_same(y) {
            return Err(shape("q8_0_gemv", "y aliases x"));
        }
        let args = [
            w.q.arg(),
            w.scales.arg(),
            w.biases.arg(),
            x.arg(),
            y.arg(),
            Arg::U32(w.rows),
            Arg::U32(w.k),
        ];
        self.q8.launch_dims(
            Some(stream),
            LaunchDims::linear(w.rows, BLOCK_THREADS),
            &args,
        )
    }

    /// `y = global_scale * W x` over an NVFP4 matrix (`y` not `x`).
    ///
    /// # Errors
    ///
    /// `Shape` for `x` or `y` of the wrong length or aliased; otherwise as
    /// a launch.
    pub fn nvfp4_gemv(
        &self,
        stream: &Stream,
        w: &Nvfp4Matrix,
        x: &DeviceSlice<f32>,
        y: &DeviceSlice<f32>,
    ) -> Result<(), Refusal> {
        exact_len("nvfp4_gemv", "x", usize::try_from(w.k).ok(), x.len())?;
        exact_len("nvfp4_gemv", "y", usize::try_from(w.rows).ok(), y.len())?;
        if x.is_same(y) {
            return Err(shape("nvfp4_gemv", "y aliases x"));
        }
        let args = [
            w.packed.arg(),
            w.scales.arg(),
            x.arg(),
            y.arg(),
            Arg::U32(w.rows),
            Arg::U32(w.k),
            Arg::F32(w.global_scale),
        ];
        self.nvfp4.launch_dims(
            Some(stream),
            LaunchDims::linear(w.rows, BLOCK_THREADS),
            &args,
        )
    }

    /// One decode step of the short convolution: `out` from `x`, the fixed
    /// `weight` (`[n_conv, channels]`), this token's projected `taps`
    /// (`[heads, n_conv]`) when given, and `state` (`[n_conv - 1, channels]`,
    /// oldest first), which shifts in place to take `x` as its newest row.
    ///
    /// # Errors
    ///
    /// `Shape` for operands of the wrong lengths, an `n_conv` of 0, heads
    /// that do not divide the channels, or `state` aliasing an input;
    /// otherwise as a launch.
    #[allow(
        clippy::too_many_arguments,
        reason = "the operation's own operands, each checked"
    )]
    pub fn short_conv(
        &self,
        stream: &Stream,
        x: &DeviceSlice<f32>,
        weight: &DeviceSlice<f32>,
        taps: Option<&DeviceSlice<f32>>,
        state: &DeviceSlice<f32>,
        out: &DeviceSlice<f32>,
        s: ConvShape,
    ) -> Result<(), Refusal> {
        let k = "short_conv";
        let channels = usize::try_from(s.channels).map_err(|_| Refusal::Size)?;
        let n_conv = usize::try_from(s.n_conv).map_err(|_| Refusal::Size)?;
        let tail = n_conv.checked_sub(1).ok_or_else(|| shape(k, "n_conv 0"))?;
        exact_len(k, "x", Some(channels), x.len())?;
        exact_len(k, "out", Some(channels), out.len())?;
        exact_len(k, "weight", n_conv.checked_mul(channels), weight.len())?;
        // An n_conv of 1 has no history; the kernel never reads `state` then,
        // and a one-element buffer stands in.
        exact_len(
            k,
            "state",
            Some(tail.saturating_mul(channels).max(1)),
            state.len(),
        )?;
        u32_of(n_conv.checked_mul(channels).ok_or(Refusal::Size)?)?;
        if state.is_same(x) || state.is_same(weight) || state.is_same(out) {
            return Err(shape(k, "state aliases an operand"));
        }
        let (taps_arg, per_head, dynamic) = match taps {
            Some(t) => {
                let heads = usize::try_from(s.heads).map_err(|_| Refusal::Size)?;
                exact_len(k, "taps", heads.checked_mul(n_conv), t.len())?;
                if heads == 0 || !channels.is_multiple_of(heads) {
                    return Err(shape(k, "heads do not divide the channels"));
                }
                (t.arg(), s.channels.checked_div(s.heads).unwrap_or(1), 1)
            }
            None => (x.arg(), 1, 0),
        };
        let args = [
            x.arg(),
            weight.arg(),
            taps_arg,
            state.arg(),
            out.arg(),
            Arg::U32(s.channels),
            Arg::U32(s.n_conv),
            Arg::U32(per_head),
            Arg::U32(dynamic),
        ];
        self.conv.launch_dims(
            Some(stream),
            LaunchDims::linear(s.channels.div_ceil(BLOCK_THREADS), BLOCK_THREADS),
            &args,
        )
    }

    /// The router for one token: `indices` (`top_k`) and `weights`
    /// (`top_k`) from `logits` (the experts) and an optional `bias`.
    ///
    /// # Errors
    ///
    /// `Shape` for more than [`MAX_EXPERTS`] experts, a `top_k` outside
    /// `1..=experts`, or operands of the wrong lengths; otherwise as a
    /// launch.
    pub fn moe_router_topk(
        &self,
        stream: &Stream,
        logits: &DeviceSlice<f32>,
        bias: Option<&DeviceSlice<f32>>,
        indices: &DeviceSlice<u32>,
        weights: &DeviceSlice<f32>,
        scale: f32,
    ) -> Result<(), Refusal> {
        let k = "moe_router_topk";
        let experts = logits.len();
        let top_k = indices.len();
        if experts > MAX_EXPERTS || top_k == 0 || top_k > experts {
            return Err(shape(k, "experts past 256 or top_k outside 1..=experts"));
        }
        exact_len(k, "weights", Some(top_k), weights.len())?;
        if let Some(b) = bias {
            exact_len(k, "bias", Some(experts), b.len())?;
        }
        if weights.is_same(logits) || bias.is_some_and(|b| weights.is_same(b)) {
            return Err(shape(k, "weights alias an input"));
        }
        let args = [
            logits.arg(),
            bias.unwrap_or(logits).arg(),
            indices.arg(),
            weights.arg(),
            Arg::U32(u32_of(experts)?),
            Arg::U32(u32_of(top_k)?),
            Arg::U32(u32::from(bias.is_some())),
            Arg::F32(scale),
        ];
        self.router
            .launch_dims(Some(stream), LaunchDims::linear(1, BLOCK_THREADS), &args)
    }

    /// Decode attention for one token over `cache`: `out` (`[heads, 128]`)
    /// from `q` (`[heads, 128]`), the relative bias table `rel`
    /// (`[heads, distances]`) and the per-head `sink` (`[heads]`), over the
    /// first `seq_len` positions of each KV head.
    ///
    /// # Errors
    ///
    /// `Shape` for operands of the wrong lengths, heads not a multiple of
    /// the cache's KV heads, a `seq_len` of 0 or past the capacity, or
    /// `out` aliasing an input; otherwise as a launch.
    #[allow(
        clippy::too_many_arguments,
        reason = "the operation's own operands, each checked"
    )]
    pub fn rel_attn_decode(
        &self,
        stream: &Stream,
        q: &DeviceSlice<f32>,
        cache: &Q8KvCache,
        rel: &DeviceSlice<f32>,
        sink: &DeviceSlice<f32>,
        out: &DeviceSlice<f32>,
        s: AttentionShape,
    ) -> Result<(), Refusal> {
        let k = "rel_attn_decode";
        exact_len(k, "q", s.heads.checked_mul(HEAD_DIM), q.len())?;
        exact_len(k, "out", s.heads.checked_mul(HEAD_DIM), out.len())?;
        exact_len(k, "rel", s.heads.checked_mul(s.distances), rel.len())?;
        exact_len(k, "sink", Some(s.heads), sink.len())?;
        exact_len(
            k,
            "KV heads",
            usize::try_from(cache.kv_heads).ok(),
            s.kv_heads,
        )?;
        exact_len(
            k,
            "capacity",
            usize::try_from(cache.capacity).ok(),
            s.capacity,
        )?;
        if s.kv_heads == 0
            || !s.heads.is_multiple_of(s.kv_heads)
            || s.seq_len == 0
            || s.seq_len > s.capacity
        {
            return Err(shape(k, "heads, KV heads or length"));
        }
        if out.is_same(q) || out.is_same(rel) || out.is_same(sink) {
            return Err(shape(k, "out aliases an input"));
        }
        let heads = u32_of(s.heads)?;
        let args = [
            q.arg(),
            cache.k.q.arg(),
            cache.k.scales.arg(),
            cache.k.biases.arg(),
            cache.v.q.arg(),
            cache.v.scales.arg(),
            cache.v.biases.arg(),
            rel.arg(),
            sink.arg(),
            out.arg(),
            Arg::U32(heads),
            Arg::U32(u32_of(s.heads.checked_div(s.kv_heads).unwrap_or(1))?),
            Arg::U32(u32_of(s.seq_len)?),
            Arg::U32(cache.capacity),
            Arg::U32(u32_of(s.distances)?),
            Arg::F32(s.scale),
        ];
        self.attention.launch_dims(
            Some(stream),
            LaunchDims::linear(heads, BLOCK_THREADS),
            &args,
        )
    }
}
