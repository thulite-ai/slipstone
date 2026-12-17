//! Strict, bounded, streaming readers for Inkling2's weight files, and their
//! upload into device memory: GGUF (versions 2 and 3, little-endian) and
//! safetensors (`F32`, `F16`, `BF16`, `U8`, `I8`, `F8_E4M3` and `U32`, the dtypes of
//! the CUDA NVFP4 checkpoints).
//!
//! **Streaming.** Both readers take any `Read + Seek` (a file opened with
//! [`GgufFile::open`] or [`SafetensorsShard::open`], or an in-memory cursor
//! in the tests). They read the header through a buffer and seek to one
//! tensor's span for its bytes: no reader holds a whole file, so the
//! 11.4 GB Inkling 2 Mini GGUF is inspected for its header alone.
//!
//! **Bounded.** Every count, length and offset in a header is checked
//! against the bytes the file still holds before anything is allocated for
//! it (a string of `n` bytes needs `n` bytes left; an array of `n` items
//! needs `n` times its items' smallest encoding), and every allocation is
//! fallible. On top of that, a GGUF header is held to
//! [`GGUF_HEADER_BYTES_DEFAULT`] (a caller may pass another figure to
//! [`GgufFile::parse_with`]) and a safetensors header to
//! `crate::limits::SAFETENSORS_HEADER_BYTES_MAX`.
//!
//! **Fail-closed.** Every arithmetic step is checked, nothing indexes past a
//! slice, and a file is refused whole, by name ([`WeightsError`]), for a bad
//! magic or version, a truncated field, a duplicate key or tensor name, an
//! alignment that is not a power of two, a shape whose product overflows, a
//! span that is misaligned, out of bounds or overlaps another, and (in
//! safetensors) a gap or trailing byte between the spans.
//!
//! **GGML types.** Every type `ggml.h` defines has its block size and block
//! bytes in [`GgmlType::block`], so a multi-quant file (the `IQ3_S` Inkling
//! file mixes fourteen types) parses with every span checked. A type code
//! this table does not know is kept as [`GgmlType::Unknown`] and its span is
//! checked by its neighbours only (it must start before the next tensor and
//! inside the data); its bytes are never read.
//!
//! **GGML `Q8_0` is not the affine `q8_0`.** GGML's block is `{ f16 d; i8
//! qs[32]; }` (34 bytes for 32 weights, `w = d * q`, symmetric); our is
//! MLX affine 8-bit (`w = scale * q + bias`, unsigned `q`, a bf16 scale and
//! bias per 64). No lossless map exists between them (two GGML blocks with
//! different `d` cannot share one affine scale, and an f16 `d` is not a
//! bf16), so [`GgmlQ8HostMatrix`] keeps GGML's own values exactly, only
//! moved apart into an `i8` plane and an f16 plane so a GPU thread loads four
//! aligned quants at once; `ggml_q8_0_gemv_f32` reads that form.
#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use crate::limits::{
    SAFETENSORS_HEADER_BYTES_MAX, SAFETENSORS_METADATA_MAX, SAFETENSORS_NAME_BYTES_MAX,
    SAFETENSORS_RANK_MAX, SAFETENSORS_TENSORS_MAX,
};

use super::host::Nvfp4HostMatrix;
use super::{DeviceSlice, NVFP4_BLOCK};
use crate::Refusal;
use crate::ffi::cuda::Context;

/// GGUF's magic, the file's first four bytes.
pub const GGUF_MAGIC: [u8; 4] = *b"GGUF";

/// The alignment of a GGUF file's tensor data when `general.alignment` is
/// absent (the GGUF specification's `GGUF_DEFAULT_ALIGNMENT`).
pub const GGUF_DEFAULT_ALIGNMENT: u64 = 32;

/// The most dimensions a GGML tensor has (`GGML_MAX_DIMS`).
pub const GGML_MAX_DIMS: usize = 4;

/// The longest GGML tensor name, in bytes (`GGML_MAX_NAME`, 64, with its
/// NUL: 63 bytes of name).
pub const GGML_MAX_NAME_BYTES: usize = 63;

/// The default ceiling on a GGUF header (metadata and tensor directory), in
/// bytes. It protects host memory: a header is read whole into typed
/// values, and a hostile file could otherwise claim its whole length as
/// metadata. The largest real header measured is 11.98 MB (the Inkling 2
/// Mini files, whose tokenizer holds 200,058 tokens and 424,413 merges); 64
/// MiB is five times that. [`GgufFile::parse_with`] takes another figure.
pub const GGUF_HEADER_BYTES_DEFAULT: u64 = 64 << 20;

/// How deep GGUF metadata arrays may nest (an array of arrays is depth 2).
/// It bounds the parser's recursion; every Inkling2 and llama.cpp file
/// seen uses flat arrays only.
pub const GGUF_ARRAY_NESTING_MAX: usize = 4;

/// `general.alignment`'s key.
const ALIGNMENT_KEY: &str = "general.alignment";

/// The safetensors key of the optional metadata object.
const METADATA_KEY: &str = "__metadata__";

/// Elements per GGML `Q8_0` block.
pub const GGML_Q8_0_BLOCK: usize = 32;

/// Bytes per GGML `Q8_0` block: an f16 scale and 32 signed quants.
pub const GGML_Q8_0_BLOCK_BYTES: usize = 34;

/// Why a weight file was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WeightsError {
    /// A read failed for a reason other than the file's end.
    Io(String),
    /// The file ends inside a field, or a count or length claims more bytes
    /// than the file still holds.
    Truncated,
    /// The header is longer than the ceiling it is held to.
    HeaderTooLarge,
    /// Not `GGUF`.
    Magic,
    /// A GGUF version other than 2 or 3 (or a big-endian file).
    Version(u32),
    /// A metadata value type `gguf.h` does not define.
    ValueType(u32),
    /// A metadata bool byte other than 0 and 1.
    Bool(u8),
    /// Metadata arrays nested deeper than [`GGUF_ARRAY_NESTING_MAX`].
    Nesting,
    /// A string that is not UTF-8.
    Utf8,
    /// One key named twice (GGUF metadata, or a safetensors object).
    DuplicateKey(String),
    /// One tensor named twice.
    DuplicateTensor(String),
    /// `general.alignment` is not a nonzero power of two `u32`.
    Alignment,
    /// A tensor name that is empty or longer than its format allows.
    NameLength,
    /// A tensor with no dimensions or more than its format allows.
    Rank,
    /// A zero dimension.
    Dimension(String),
    /// A shape whose element or byte count overflows.
    Overflow(String),
    /// A first dimension that is not a whole number of the type's blocks.
    BlockShape(String),
    /// A tensor's start that is not a multiple of the alignment.
    Misaligned(String),
    /// A tensor's span past the file's data.
    OutOfBounds(String),
    /// Two tensors' spans overlap.
    Overlap(String, String),
    /// A tensor whose GGML type has no known size, asked for its bytes.
    Unsized(String),
    /// No tensor of that name.
    NoTensor(String),
    /// A tensor asked for as a type or shape it does not have.
    Kind(String),
    /// A range past a tensor's own bytes.
    Range,
    /// An allocation failed.
    Resource,
    /// The safetensors header length is zero.
    HeaderLength,
    /// The safetensors header is not the JSON this reader admits, at that
    /// byte.
    Json(usize),
    /// A raw control character inside a JSON string, at that byte.
    ControlCharacter(usize),
    /// The safetensors header is not an object of tensor entries, an entry
    /// is not exactly `dtype`, `shape` and `data_offsets`, or the metadata
    /// is not an object of string values.
    Layout,
    /// A safetensors dtype this reader does not take.
    Dtype(String),
    /// A JSON number that is not a nonnegative integer that fits.
    Number,
    /// More tensors than `SAFETENSORS_TENSORS_MAX`.
    TooManyTensors,
    /// A shape's bytes differ from its span's.
    ShapeBytes(String),
    /// The safetensors spans, sorted, leave a gap.
    Gap,
    /// Bytes after the last safetensors span.
    TrailingBytes,
}

impl core::fmt::Display for WeightsError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl From<WeightsError> for Refusal {
    fn from(e: WeightsError) -> Refusal {
        Refusal::Shape {
            kernel: "weights",
            detail: e.to_string(),
        }
    }
}

type Result<T> = core::result::Result<T, WeightsError>;

fn io(e: &std::io::Error) -> WeightsError {
    if e.kind() == std::io::ErrorKind::UnexpectedEof {
        WeightsError::Truncated
    } else {
        WeightsError::Io(e.to_string())
    }
}

fn to_usize(v: u64) -> Result<usize> {
    usize::try_from(v).map_err(|_| WeightsError::Resource)
}

fn to_u64(v: usize) -> Result<u64> {
    u64::try_from(v).map_err(|_| WeightsError::Resource)
}

/// `n` zeroed bytes, allocated fallibly.
fn zeroed(n: usize) -> Result<Vec<u8>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| WeightsError::Resource)?;
    v.resize(n, 0);
    Ok(v)
}

/// The length of a reader, and the reader back at its start.
fn length<R: Seek>(reader: &mut R) -> Result<u64> {
    let len = reader.seek(SeekFrom::End(0)).map_err(|e| io(&e))?;
    reader.seek(SeekFrom::Start(0)).map_err(|e| io(&e))?;
    Ok(len)
}

/// Exactly `len` bytes from `at`.
fn read_at<R: Read + Seek>(reader: &mut R, at: u64, len: usize) -> Result<Vec<u8>> {
    reader.seek(SeekFrom::Start(at)).map_err(|e| io(&e))?;
    let mut out = zeroed(len)?;
    reader.read_exact(&mut out).map_err(|e| io(&e))?;
    Ok(out)
}

/// A reader that knows how many bytes it may still read.
struct Counted<R> {
    inner: R,
    pos: u64,
    end: u64,
    /// Whether `end` is the file's own end (a short read is `Truncated`)
    /// rather than the header ceiling (`HeaderTooLarge`).
    end_is_file: bool,
}

impl<R: Read> Counted<R> {
    fn remaining(&self) -> u64 {
        self.end.saturating_sub(self.pos)
    }

    fn short(&self) -> WeightsError {
        if self.end_is_file {
            WeightsError::Truncated
        } else {
            WeightsError::HeaderTooLarge
        }
    }

    /// `n` bytes, refused before any allocation if fewer remain.
    fn take(&mut self, n: u64) -> Result<Vec<u8>> {
        if n > self.remaining() {
            return Err(self.short());
        }
        let mut out = zeroed(to_usize(n)?)?;
        self.inner.read_exact(&mut out).map_err(|e| io(&e))?;
        self.pos = self.pos.checked_add(n).ok_or(WeightsError::Truncated)?;
        Ok(out)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let n = to_u64(N)?;
        if n > self.remaining() {
            return Err(self.short());
        }
        let mut out = [0_u8; N];
        self.inner.read_exact(&mut out).map_err(|e| io(&e))?;
        self.pos = self.pos.checked_add(n).ok_or(WeightsError::Truncated)?;
        Ok(out)
    }

    fn u8(&mut self) -> Result<u8> {
        let [b] = self.array::<1>()?;
        Ok(b)
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    /// A GGUF string: a `u64` length, then that many UTF-8 bytes.
    fn string(&mut self) -> Result<String> {
        let n = self.u64()?;
        String::from_utf8(self.take(n)?).map_err(|_| WeightsError::Utf8)
    }
}

/// One GGUF metadata value.
#[derive(Clone, Debug, PartialEq)]
pub enum GgufValue {
    /// `GGUF_TYPE_UINT8`.
    U8(u8),
    /// `GGUF_TYPE_INT8`.
    I8(i8),
    /// `GGUF_TYPE_UINT16`.
    U16(u16),
    /// `GGUF_TYPE_INT16`.
    I16(i16),
    /// `GGUF_TYPE_UINT32`.
    U32(u32),
    /// `GGUF_TYPE_INT32`.
    I32(i32),
    /// `GGUF_TYPE_FLOAT32`.
    F32(f32),
    /// `GGUF_TYPE_BOOL` (a byte, 0 or 1).
    Bool(bool),
    /// `GGUF_TYPE_STRING`.
    Str(String),
    /// `GGUF_TYPE_ARRAY`.
    Array(GgufArray),
    /// `GGUF_TYPE_UINT64`.
    U64(u64),
    /// `GGUF_TYPE_INT64`.
    I64(i64),
    /// `GGUF_TYPE_FLOAT64`.
    F64(f64),
}

/// A GGUF metadata array, held packed by its item type.
#[derive(Clone, Debug, PartialEq)]
pub enum GgufArray {
    /// `uint8` items.
    U8(Vec<u8>),
    /// `int8` items.
    I8(Vec<i8>),
    /// `uint16` items.
    U16(Vec<u16>),
    /// `int16` items.
    I16(Vec<i16>),
    /// `uint32` items.
    U32(Vec<u32>),
    /// `int32` items.
    I32(Vec<i32>),
    /// `float32` items.
    F32(Vec<f32>),
    /// `bool` items.
    Bool(Vec<bool>),
    /// `string` items.
    Str(Vec<String>),
    /// Nested arrays.
    Array(Vec<GgufArray>),
    /// `uint64` items.
    U64(Vec<u64>),
    /// `int64` items.
    I64(Vec<i64>),
    /// `float64` items.
    F64(Vec<f64>),
}

impl GgufArray {
    /// Items.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            GgufArray::U8(v) => v.len(),
            GgufArray::I8(v) => v.len(),
            GgufArray::U16(v) => v.len(),
            GgufArray::I16(v) => v.len(),
            GgufArray::U32(v) => v.len(),
            GgufArray::I32(v) => v.len(),
            GgufArray::F32(v) => v.len(),
            GgufArray::Bool(v) => v.len(),
            GgufArray::Str(v) => v.len(),
            GgufArray::Array(v) => v.len(),
            GgufArray::U64(v) => v.len(),
            GgufArray::I64(v) => v.len(),
            GgufArray::F64(v) => v.len(),
        }
    }

    /// Whether it holds no items.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// The bytes one item of value type `ty` takes in a file at least: a
/// number's own width, a string's length field, an array's type and count.
fn min_item_bytes(ty: u32) -> Result<u64> {
    Ok(match ty {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        8 | 10..=12 => 8,
        9 => 12,
        other => return Err(WeightsError::ValueType(other)),
    })
}

/// `n` items of `W` bytes each, decoded by `f`.
fn packed<const W: usize, T, R: Read>(
    c: &mut Counted<R>,
    n: u64,
    f: impl Fn([u8; W]) -> T,
) -> Result<Vec<T>> {
    let bytes = c.take(n.checked_mul(to_u64(W)?).ok_or(WeightsError::Truncated)?)?;
    let mut out = Vec::new();
    out.try_reserve_exact(to_usize(n)?)
        .map_err(|_| WeightsError::Resource)?;
    out.extend(bytes.as_chunks::<W>().0.iter().map(|b| f(*b)));
    Ok(out)
}

fn array<R: Read>(c: &mut Counted<R>, depth: usize) -> Result<GgufArray> {
    if depth > GGUF_ARRAY_NESTING_MAX {
        return Err(WeightsError::Nesting);
    }
    let ty = c.u32()?;
    let n = c.u64()?;
    let min = min_item_bytes(ty)?;
    if n > c.remaining().checked_div(min).unwrap_or(0) {
        return Err(c.short());
    }
    Ok(match ty {
        0 => GgufArray::U8(c.take(n)?),
        1 => GgufArray::I8(packed(c, n, i8::from_le_bytes)?),
        2 => GgufArray::U16(packed(c, n, u16::from_le_bytes)?),
        3 => GgufArray::I16(packed(c, n, i16::from_le_bytes)?),
        4 => GgufArray::U32(packed(c, n, u32::from_le_bytes)?),
        5 => GgufArray::I32(packed(c, n, i32::from_le_bytes)?),
        6 => GgufArray::F32(packed(c, n, f32::from_le_bytes)?),
        7 => {
            let bytes = c.take(n)?;
            let mut out = Vec::new();
            out.try_reserve_exact(bytes.len())
                .map_err(|_| WeightsError::Resource)?;
            for b in bytes {
                out.push(bool_of(b)?);
            }
            GgufArray::Bool(out)
        }
        8 => {
            let mut out = Vec::new();
            out.try_reserve_exact(to_usize(n)?)
                .map_err(|_| WeightsError::Resource)?;
            for _ in 0..n {
                out.push(c.string()?);
            }
            GgufArray::Str(out)
        }
        9 => {
            let mut out = Vec::new();
            out.try_reserve_exact(to_usize(n)?)
                .map_err(|_| WeightsError::Resource)?;
            for _ in 0..n {
                out.push(array(c, depth.saturating_add(1))?);
            }
            GgufArray::Array(out)
        }
        10 => GgufArray::U64(packed(c, n, u64::from_le_bytes)?),
        11 => GgufArray::I64(packed(c, n, i64::from_le_bytes)?),
        12 => GgufArray::F64(packed(c, n, f64::from_le_bytes)?),
        other => return Err(WeightsError::ValueType(other)),
    })
}

fn bool_of(b: u8) -> Result<bool> {
    match b {
        0 => Ok(false),
        1 => Ok(true),
        other => Err(WeightsError::Bool(other)),
    }
}

fn value<R: Read>(c: &mut Counted<R>, ty: u32) -> Result<GgufValue> {
    Ok(match ty {
        0 => GgufValue::U8(c.u8()?),
        1 => GgufValue::I8(i8::from_le_bytes(c.array()?)),
        2 => GgufValue::U16(u16::from_le_bytes(c.array()?)),
        3 => GgufValue::I16(i16::from_le_bytes(c.array()?)),
        4 => GgufValue::U32(c.u32()?),
        5 => GgufValue::I32(i32::from_le_bytes(c.array()?)),
        6 => GgufValue::F32(f32::from_le_bytes(c.array()?)),
        7 => GgufValue::Bool(bool_of(c.u8()?)?),
        8 => GgufValue::Str(c.string()?),
        9 => GgufValue::Array(array(c, 1)?),
        10 => GgufValue::U64(c.u64()?),
        11 => GgufValue::I64(i64::from_le_bytes(c.array()?)),
        12 => GgufValue::F64(f64::from_le_bytes(c.array()?)),
        other => return Err(WeightsError::ValueType(other)),
    })
}

/// A GGML tensor type (`enum ggml_type`), by its code.
#[allow(
    non_camel_case_types,
    reason = "ggml.h's own names, so a reader can grep one against the other"
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum GgmlType {
    /// 0: IEEE binary32.
    F32,
    /// 1: IEEE binary16.
    F16,
    /// 2: 32 weights, an f16 scale and 4-bit quants.
    Q4_0,
    /// 3: 32 weights, f16 scale and minimum, 4-bit quants.
    Q4_1,
    /// 6: 32 weights, an f16 scale, 5-bit quants.
    Q5_0,
    /// 7: 32 weights, f16 scale and minimum, 5-bit quants.
    Q5_1,
    /// 8: 32 weights, an f16 scale and 32 signed bytes.
    Q8_0,
    /// 9: 32 weights, f16 scale and sum, 32 signed bytes.
    Q8_1,
    /// 10: k-quant, 256 weights, 2-bit.
    Q2_K,
    /// 11: k-quant, 256 weights, 3-bit.
    Q3_K,
    /// 12: k-quant, 256 weights, 4-bit.
    Q4_K,
    /// 13: k-quant, 256 weights, 5-bit.
    Q5_K,
    /// 14: k-quant, 256 weights, 6-bit.
    Q6_K,
    /// 15: k-quant, 256 weights, 8-bit.
    Q8_K,
    /// 16: i-quant, 2.06 bits a weight.
    IQ2_XXS,
    /// 17: i-quant, 2.31 bits a weight.
    IQ2_XS,
    /// 18: i-quant, 3.06 bits a weight.
    IQ3_XXS,
    /// 19: i-quant, 1.56 bits a weight.
    IQ1_S,
    /// 20: i-quant, 32 weights, 4.5 bits a weight.
    IQ4_NL,
    /// 21: i-quant, 3.44 bits a weight.
    IQ3_S,
    /// 22: i-quant, 2.5 bits a weight.
    IQ2_S,
    /// 23: i-quant, 4.25 bits a weight.
    IQ4_XS,
    /// 24: signed 8-bit integers.
    I8,
    /// 25: signed 16-bit integers.
    I16,
    /// 26: signed 32-bit integers.
    I32,
    /// 27: signed 64-bit integers.
    I64,
    /// 28: IEEE binary64.
    F64,
    /// 29: i-quant, 1.75 bits a weight.
    IQ1_M,
    /// 30: bfloat16.
    BF16,
    /// 34: ternary, 1.69 bits a weight.
    TQ1_0,
    /// 35: ternary, 2.06 bits a weight.
    TQ2_0,
    /// 39: MX FP4, 32 weights, an E8M0 scale.
    MXFP4,
    /// A code this table does not know; its span is checked by its
    /// neighbours only.
    Unknown(u32),
}

/// `(code, type, weights per block, bytes per block)`, from `ggml.c`'s
/// `type_traits` (`blck_size`, `type_size`).
const GGML_TYPES: [(u32, GgmlType, u64, u64); 32] = [
    (0, GgmlType::F32, 1, 4),
    (1, GgmlType::F16, 1, 2),
    (2, GgmlType::Q4_0, 32, 18),
    (3, GgmlType::Q4_1, 32, 20),
    (6, GgmlType::Q5_0, 32, 22),
    (7, GgmlType::Q5_1, 32, 24),
    (8, GgmlType::Q8_0, 32, 34),
    (9, GgmlType::Q8_1, 32, 36),
    (10, GgmlType::Q2_K, 256, 84),
    (11, GgmlType::Q3_K, 256, 110),
    (12, GgmlType::Q4_K, 256, 144),
    (13, GgmlType::Q5_K, 256, 176),
    (14, GgmlType::Q6_K, 256, 210),
    (15, GgmlType::Q8_K, 256, 292),
    (16, GgmlType::IQ2_XXS, 256, 66),
    (17, GgmlType::IQ2_XS, 256, 74),
    (18, GgmlType::IQ3_XXS, 256, 98),
    (19, GgmlType::IQ1_S, 256, 50),
    (20, GgmlType::IQ4_NL, 32, 18),
    (21, GgmlType::IQ3_S, 256, 110),
    (22, GgmlType::IQ2_S, 256, 82),
    (23, GgmlType::IQ4_XS, 256, 136),
    (24, GgmlType::I8, 1, 1),
    (25, GgmlType::I16, 1, 2),
    (26, GgmlType::I32, 1, 4),
    (27, GgmlType::I64, 1, 8),
    (28, GgmlType::F64, 1, 8),
    (29, GgmlType::IQ1_M, 256, 56),
    (30, GgmlType::BF16, 1, 2),
    (34, GgmlType::TQ1_0, 256, 54),
    (35, GgmlType::TQ2_0, 256, 66),
    (39, GgmlType::MXFP4, 32, 17),
];

impl GgmlType {
    /// The type of `code`.
    #[must_use]
    pub fn from_code(code: u32) -> GgmlType {
        GGML_TYPES
            .iter()
            .find(|t| t.0 == code)
            .map_or(GgmlType::Unknown(code), |t| t.1)
    }

    /// Its code.
    #[must_use]
    pub fn code(self) -> u32 {
        match self {
            GgmlType::Unknown(code) => code,
            known => GGML_TYPES
                .iter()
                .find(|t| t.1 == known)
                .map_or(u32::MAX, |t| t.0),
        }
    }

    /// `(weights per block, bytes per block)`, `None` for an unknown code.
    #[must_use]
    pub fn block(self) -> Option<(u64, u64)> {
        GGML_TYPES
            .iter()
            .find(|t| t.1 == self && !matches!(self, GgmlType::Unknown(_)))
            .map(|t| (t.2, t.3))
    }

    /// The exact bytes of a tensor of this type and shape (`dims[0]` the
    /// contiguous one), `None` for an unknown code.
    ///
    /// # Errors
    ///
    /// `Dimension`, `BlockShape` or `Overflow` (named `name`).
    pub fn bytes(self, dims: &[u64], name: &str) -> Result<Option<u64>> {
        if dims.contains(&0) {
            return Err(WeightsError::Dimension(name.to_owned()));
        }
        let elements = dims
            .iter()
            .try_fold(1_u64, |n, &d| n.checked_mul(d))
            .ok_or_else(|| WeightsError::Overflow(name.to_owned()))?;
        let Some((block, block_bytes)) = self.block() else {
            return Ok(None);
        };
        let first = dims.first().copied().unwrap_or(0);
        if !first.is_multiple_of(block) {
            return Err(WeightsError::BlockShape(name.to_owned()));
        }
        elements
            .checked_div(block)
            .and_then(|blocks| blocks.checked_mul(block_bytes))
            .map(Some)
            .ok_or_else(|| WeightsError::Overflow(name.to_owned()))
    }
}

/// One tensor of a GGUF file's directory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GgufTensor {
    name: String,
    dims: Vec<u64>,
    ggml_type: GgmlType,
    offset: u64,
    bytes: Option<u64>,
    extent: u64,
}

impl GgufTensor {
    /// Its name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Its dimensions, GGML order (`ne[0]` contiguous: a matrix of `rows`
    /// rows of `k` is `[k, rows]`).
    #[must_use]
    pub fn dims(&self) -> &[u64] {
        &self.dims
    }

    /// Its GGML type.
    #[must_use]
    pub const fn ggml_type(&self) -> GgmlType {
        self.ggml_type
    }

    /// Its start, relative to the file's data.
    #[must_use]
    pub const fn offset(&self) -> u64 {
        self.offset
    }

    /// Its exact bytes, `None` for an unknown type.
    #[must_use]
    pub const fn bytes(&self) -> Option<u64> {
        self.bytes
    }

    /// The bytes from its start to the next tensor's (or the data's end):
    /// its bytes plus the padding after it.
    #[must_use]
    pub const fn extent(&self) -> u64 {
        self.extent
    }

    /// Its elements.
    #[must_use]
    pub fn elements(&self) -> u64 {
        self.dims.iter().product()
    }

    /// `(rows, k)` of a tensor read as a matrix: `k = ne[0]` and `rows` the
    /// product of the rest.
    #[must_use]
    pub fn matrix(&self) -> (u64, u64) {
        let k = self.dims.first().copied().unwrap_or(0);
        let rows = self.dims.iter().skip(1).product();
        (rows, k)
    }
}

/// A parsed GGUF file: its metadata, its checked tensor directory, and the
/// reader its tensors' bytes are fetched from on demand.
#[derive(Debug)]
pub struct GgufFile<R> {
    reader: R,
    version: u32,
    metadata: Vec<(String, GgufValue)>,
    tensors: Vec<GgufTensor>,
    by_name: HashMap<String, usize>,
    alignment: u64,
    header_bytes: u64,
    data_start: u64,
    file_len: u64,
}

impl GgufFile<BufReader<File>> {
    /// Open and parse the file at `path` (its header only).
    ///
    /// # Errors
    ///
    /// `Io` for a file that cannot be opened; as [`GgufFile::parse`].
    pub fn open(path: &Path) -> Result<GgufFile<BufReader<File>>> {
        let file = File::open(path).map_err(|e| io(&e))?;
        GgufFile::parse(BufReader::new(file))
    }
}

fn align_up(v: u64, alignment: u64) -> Option<u64> {
    let mask = alignment.checked_sub(1)?;
    v.checked_add(mask).map(|x| x & !mask)
}

impl<R: Read + Seek> GgufFile<R> {
    /// Consume the parsed header and return the underlying reader positioned on
    /// the exact same file descriptor.
    #[must_use]
    pub fn into_reader(self) -> R {
        self.reader
    }

    /// Parse a GGUF header from `reader`, held to
    /// [`GGUF_HEADER_BYTES_DEFAULT`].
    ///
    /// # Errors
    ///
    /// As [`GgufFile::parse_with`].
    pub fn parse(reader: R) -> Result<GgufFile<R>> {
        GgufFile::parse_with(reader, GGUF_HEADER_BYTES_DEFAULT)
    }

    /// Parse a GGUF header from `reader`, reading at most
    /// `max_header_bytes`, and check every tensor's span against the file.
    ///
    /// # Errors
    ///
    /// Every [`WeightsError`] a header can earn: `Magic`, `Version`,
    /// `Truncated`, `HeaderTooLarge`, `ValueType`, `Bool`, `Nesting`,
    /// `Utf8`, `DuplicateKey`, `Alignment`, `NameLength`, `Rank`,
    /// `Dimension`, `BlockShape`, `Overflow`, `DuplicateTensor`,
    /// `Misaligned`, `OutOfBounds`, `Overlap`; `Io`, `Resource`.
    #[allow(
        clippy::too_many_lines,
        reason = "one header, read in its file order with each check where its field is read"
    )]
    pub fn parse_with(mut reader: R, max_header_bytes: u64) -> Result<GgufFile<R>> {
        let file_len = length(&mut reader)?;
        let (metadata, infos, header_bytes) = {
            let mut c = Counted {
                inner: BufReader::new(&mut reader),
                pos: 0,
                end: file_len.min(max_header_bytes),
                end_is_file: file_len <= max_header_bytes,
            };
            if c.array::<4>()? != GGUF_MAGIC {
                return Err(WeightsError::Magic);
            }
            let version = c.u32()?;
            if version != 2 && version != 3 {
                return Err(WeightsError::Version(version));
            }
            let tensor_count = c.u64()?;
            let kv_count = c.u64()?;
            // A key is a string and a type at least (12 bytes); a tensor a
            // name, a rank, one dimension, a type and an offset (32).
            if kv_count > c.remaining().checked_div(12).unwrap_or(0)
                || tensor_count > c.remaining().checked_div(32).unwrap_or(0)
            {
                return Err(c.short());
            }
            let mut metadata: Vec<(String, GgufValue)> = Vec::new();
            metadata
                .try_reserve_exact(to_usize(kv_count)?)
                .map_err(|_| WeightsError::Resource)?;
            let mut keys: HashSet<String> = HashSet::new();
            for _ in 0..kv_count {
                let key = c.string()?;
                let ty = c.u32()?;
                let v = value(&mut c, ty)?;
                if !keys.insert(key.clone()) {
                    return Err(WeightsError::DuplicateKey(key));
                }
                metadata.push((key, v));
            }
            let mut infos: Vec<(String, Vec<u64>, GgmlType, u64)> = Vec::new();
            infos
                .try_reserve_exact(to_usize(tensor_count)?)
                .map_err(|_| WeightsError::Resource)?;
            for _ in 0..tensor_count {
                let name = c.string()?;
                if name.is_empty() || name.len() > GGML_MAX_NAME_BYTES {
                    return Err(WeightsError::NameLength);
                }
                let rank = c.u32()?;
                let rank = usize::try_from(rank).map_err(|_| WeightsError::Rank)?;
                if rank == 0 || rank > GGML_MAX_DIMS {
                    return Err(WeightsError::Rank);
                }
                let mut dims = Vec::with_capacity(rank);
                for _ in 0..rank {
                    dims.push(c.u64()?);
                }
                let ty = GgmlType::from_code(c.u32()?);
                let offset = c.u64()?;
                infos.push((name, dims, ty, offset));
            }
            ((version, metadata), infos, c.pos)
        };
        let (version, metadata) = metadata;
        let alignment = match metadata.iter().find(|(k, _)| k == ALIGNMENT_KEY) {
            None => GGUF_DEFAULT_ALIGNMENT,
            Some((_, GgufValue::U32(a))) if *a != 0 && a.is_power_of_two() => u64::from(*a),
            Some(_) => return Err(WeightsError::Alignment),
        };
        let data_start = align_up(header_bytes, alignment).ok_or(WeightsError::Truncated)?;
        let data_len = file_len.saturating_sub(data_start);
        let mut tensors: Vec<GgufTensor> = Vec::new();
        tensors
            .try_reserve_exact(infos.len())
            .map_err(|_| WeightsError::Resource)?;
        let mut by_name: HashMap<String, usize> = HashMap::new();
        for (name, dims, ggml_type, offset) in infos {
            let bytes = ggml_type.bytes(&dims, &name)?;
            if !offset.is_multiple_of(alignment) {
                return Err(WeightsError::Misaligned(name));
            }
            let end = offset
                .checked_add(bytes.unwrap_or(1))
                .ok_or_else(|| WeightsError::OutOfBounds(name.clone()))?;
            if end > data_len {
                return Err(WeightsError::OutOfBounds(name));
            }
            if by_name.insert(name.clone(), tensors.len()).is_some() {
                return Err(WeightsError::DuplicateTensor(name));
            }
            tensors.push(GgufTensor {
                name,
                dims,
                ggml_type,
                offset,
                bytes,
                extent: 0,
            });
        }
        // Sorted by start, each span ends at or before the next one begins;
        // a tensor of unknown size must at least begin before it.
        let mut order: Vec<usize> = (0..tensors.len()).collect();
        order.sort_unstable_by_key(|&i| tensors.get(i).map_or(0, |t| t.offset));
        for (at, &i) in order.iter().enumerate() {
            let next = order
                .get(at.saturating_add(1))
                .and_then(|&j| tensors.get(j))
                .map(|t| (t.offset, t.name.clone()));
            let Some(t) = tensors.get_mut(i) else {
                continue;
            };
            let limit = next.as_ref().map_or(data_len, |n| n.0);
            let end = t.offset.saturating_add(t.bytes.unwrap_or(1));
            if end > limit {
                let other = next.map(|n| n.1).unwrap_or_default();
                return Err(WeightsError::Overlap(t.name.clone(), other));
            }
            t.extent = limit.saturating_sub(t.offset);
        }
        Ok(GgufFile {
            reader,
            version,
            metadata,
            tensors,
            by_name,
            alignment,
            header_bytes,
            data_start,
            file_len,
        })
    }

    /// Exactly `len` bytes of the tensor `name`, from byte `start` of it.
    ///
    /// # Errors
    ///
    /// `NoTensor`, `Unsized` (an unknown type), `Range`; `Io`, `Truncated`,
    /// `Resource`.
    pub fn read_tensor_range(&mut self, name: &str, start: u64, len: usize) -> Result<Vec<u8>> {
        let t = self.tensor(name)?;
        let bytes = t
            .bytes
            .ok_or_else(|| WeightsError::Unsized(name.to_owned()))?;
        let end = start.checked_add(to_u64(len)?).ok_or(WeightsError::Range)?;
        if end > bytes {
            return Err(WeightsError::Range);
        }
        let at = self
            .data_start
            .checked_add(t.offset)
            .and_then(|a| a.checked_add(start))
            .ok_or(WeightsError::Range)?;
        read_at(&mut self.reader, at, len)
    }

    /// All the bytes of the tensor `name`.
    ///
    /// # Errors
    ///
    /// As [`GgufFile::read_tensor_range`].
    pub fn read_tensor_bytes(&mut self, name: &str) -> Result<Vec<u8>> {
        let t = self.tensor(name)?;
        let bytes = t
            .bytes
            .ok_or_else(|| WeightsError::Unsized(name.to_owned()))?;
        self.read_tensor_range(name, 0, to_usize(bytes)?)
    }

    /// The `F32` tensor `name`'s values.
    ///
    /// # Errors
    ///
    /// `Kind` for another type; as [`GgufFile::read_tensor_bytes`].
    pub fn read_f32(&mut self, name: &str) -> Result<Vec<f32>> {
        if self.tensor(name)?.ggml_type != GgmlType::F32 {
            return Err(WeightsError::Kind(name.to_owned()));
        }
        let bytes = self.read_tensor_bytes(name)?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect())
    }

    /// The `Q8_0` tensor `name` as a matrix (`rows = ne[1] * ...`, `k =
    /// ne[0]`).
    ///
    /// # Errors
    ///
    /// `Kind` for another type; as [`GgufFile::read_tensor_bytes`] and
    /// [`GgmlQ8HostMatrix::from_ggml_bytes`].
    pub fn read_q8_0(&mut self, name: &str) -> Result<GgmlQ8HostMatrix> {
        let t = self.tensor(name)?;
        if t.ggml_type != GgmlType::Q8_0 {
            return Err(WeightsError::Kind(name.to_owned()));
        }
        let (rows, k) = t.matrix();
        let (rows, k) = (to_usize(rows)?, to_usize(k)?);
        let bytes = self.read_tensor_bytes(name)?;
        GgmlQ8HostMatrix::from_ggml_bytes(rows, k, &bytes)
    }
}

impl<R> GgufFile<R> {
    /// The tensor `name`.
    ///
    /// # Errors
    ///
    /// `NoTensor`.
    pub fn tensor(&self, name: &str) -> Result<&GgufTensor> {
        self.by_name
            .get(name)
            .and_then(|&i| self.tensors.get(i))
            .ok_or_else(|| WeightsError::NoTensor(name.to_owned()))
    }

    /// The GGUF version (2 or 3).
    #[must_use]
    pub const fn version(&self) -> u32 {
        self.version
    }

    /// Every tensor, in the directory's order.
    #[must_use]
    pub fn tensors(&self) -> &[GgufTensor] {
        &self.tensors
    }

    /// Every metadata key and value, in the file's order.
    #[must_use]
    pub fn metadata(&self) -> &[(String, GgufValue)] {
        &self.metadata
    }

    /// The tensor data's alignment.
    #[must_use]
    pub const fn alignment(&self) -> u64 {
        self.alignment
    }

    /// The header's bytes (magic to the last tensor's offset field).
    #[must_use]
    pub const fn header_bytes(&self) -> u64 {
        self.header_bytes
    }

    /// Where the tensor data begins.
    #[must_use]
    pub const fn data_start(&self) -> u64 {
        self.data_start
    }

    /// The file's length.
    #[must_use]
    pub const fn file_len(&self) -> u64 {
        self.file_len
    }

    /// The value of `key`.
    #[must_use]
    pub fn meta(&self, key: &str) -> Option<&GgufValue> {
        self.metadata.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    /// A string value.
    #[must_use]
    pub fn meta_str(&self, key: &str) -> Option<&str> {
        match self.meta(key)? {
            GgufValue::Str(s) => Some(s),
            _ => None,
        }
    }

    /// An unsigned value of at most 32 bits.
    #[must_use]
    pub fn meta_u32(&self, key: &str) -> Option<u32> {
        match *self.meta(key)? {
            GgufValue::U8(v) => Some(u32::from(v)),
            GgufValue::U16(v) => Some(u32::from(v)),
            GgufValue::U32(v) => Some(v),
            _ => None,
        }
    }

    /// An unsigned value of at most 64 bits.
    #[must_use]
    pub fn meta_u64(&self, key: &str) -> Option<u64> {
        match *self.meta(key)? {
            GgufValue::U64(v) => Some(v),
            _ => self.meta_u32(key).map(u64::from),
        }
    }

    /// A `float32` value.
    #[must_use]
    pub fn meta_f32(&self, key: &str) -> Option<f32> {
        match *self.meta(key)? {
            GgufValue::F32(v) => Some(v),
            _ => None,
        }
    }

    /// An array of signed integers of at most 32 bits.
    #[must_use]
    pub fn meta_i32_array(&self, key: &str) -> Option<Vec<i32>> {
        match self.meta(key)? {
            GgufValue::Array(GgufArray::I32(v)) => Some(v.clone()),
            GgufValue::Array(GgufArray::I16(v)) => Some(v.iter().map(|&x| i32::from(x)).collect()),
            GgufValue::Array(GgufArray::I8(v)) => Some(v.iter().map(|&x| i32::from(x)).collect()),
            _ => None,
        }
    }

    /// An array of bools.
    #[must_use]
    pub fn meta_bool_array(&self, key: &str) -> Option<&[bool]> {
        match self.meta(key)? {
            GgufValue::Array(GgufArray::Bool(v)) => Some(v),
            _ => None,
        }
    }

    /// Tensors of each type, by code.
    #[must_use]
    pub fn type_counts(&self) -> Vec<(GgmlType, usize)> {
        let mut counts: Vec<(GgmlType, usize)> = Vec::new();
        for t in &self.tensors {
            match counts.iter_mut().find(|(ty, _)| *ty == t.ggml_type) {
                Some((_, n)) => *n = n.saturating_add(1),
                None => counts.push((t.ggml_type, 1)),
            }
        }
        counts.sort_unstable_by_key(|(ty, _)| ty.code());
        counts
    }

    /// `(sized, tight)`: tensors of a known size, and how many of them end
    /// less than one alignment before the next tensor (or the data's end),
    /// as a writer that pads each tensor to the alignment leaves them. A
    /// sized tensor that is not tight means the size table and the writer
    /// disagree.
    #[must_use]
    pub fn tight_spans(&self) -> (usize, usize) {
        let mut sized = 0_usize;
        let mut tight = 0_usize;
        for t in &self.tensors {
            if let Some(bytes) = t.bytes {
                sized = sized.saturating_add(1);
                if t.extent.saturating_sub(bytes) < self.alignment {
                    tight = tight.saturating_add(1);
                }
            }
        }
        (sized, tight)
    }
}

/// Decode an IEEE binary16 to `f32` (exact: subnormals, infinities, NaN).
#[must_use]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exponent = u32::from((bits >> 10) & 0x1f);
    let mantissa = u32::from(bits & 0x3ff);
    let magnitude = match (exponent, mantissa) {
        (0, 0) => 0,
        (0, m) => {
            // A subnormal: m * 2^-24, normalised for binary32.
            let shift = m.leading_zeros().saturating_sub(21);
            let m = (m << shift) & 0x3ff;
            ((113_u32.saturating_sub(shift)) << 23) | (m << 13)
        }
        (0x1f, m) => 0x7f80_0000 | (m << 13),
        (e, m) => (e.saturating_add(112) << 23) | (m << 13),
    };
    f32::from_bits(sign | magnitude)
}

/// A GGML `Q8_0` matrix on the host, its values exactly GGML's: `rows x k`,
/// `k` a multiple of 32; `qs` the signed quants, row-major, one byte each;
/// `d` the f16 scales, one per 32 (`w[r][c] = d[r][c / 32] * qs[r][c]`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GgmlQ8HostMatrix {
    rows: usize,
    k: usize,
    qs: Vec<u8>,
    d: Vec<u16>,
}

impl GgmlQ8HostMatrix {
    /// Split GGML's interleaved blocks (`{ f16 d; i8 qs[32]; }`, 34 bytes,
    /// little-endian) into the two planes. Lossless: [`Self::to_ggml_bytes`]
    /// gives the same bytes back.
    ///
    /// # Errors
    ///
    /// `Kind` for a zero or non-multiple-of-32 shape or bytes of another
    /// length; `Resource`.
    pub fn from_ggml_bytes(rows: usize, k: usize, bytes: &[u8]) -> Result<GgmlQ8HostMatrix> {
        if rows == 0 || k == 0 || !k.is_multiple_of(GGML_Q8_0_BLOCK) {
            return Err(WeightsError::Kind(format!("q8_0 {rows} x {k}")));
        }
        let blocks = rows
            .checked_mul(k)
            .and_then(|n| n.checked_div(GGML_Q8_0_BLOCK))
            .ok_or(WeightsError::Resource)?;
        if blocks.checked_mul(GGML_Q8_0_BLOCK_BYTES) != Some(bytes.len()) {
            return Err(WeightsError::Kind(format!(
                "q8_0 {rows} x {k}: {} bytes",
                bytes.len()
            )));
        }
        let mut qs = Vec::new();
        qs.try_reserve_exact(blocks.saturating_mul(GGML_Q8_0_BLOCK))
            .map_err(|_| WeightsError::Resource)?;
        let mut d = Vec::new();
        d.try_reserve_exact(blocks)
            .map_err(|_| WeightsError::Resource)?;
        for block in bytes.as_chunks::<GGML_Q8_0_BLOCK_BYTES>().0 {
            let (scale, quants) = block.split_at(2);
            let mut s = [0_u8; 2];
            s.copy_from_slice(scale);
            d.push(u16::from_le_bytes(s));
            qs.extend_from_slice(quants);
        }
        Ok(GgmlQ8HostMatrix { rows, k, qs, d })
    }

    /// GGML's interleaved block bytes again.
    #[must_use]
    pub fn to_ggml_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.d.len().saturating_mul(GGML_Q8_0_BLOCK_BYTES));
        for (&d, quants) in self.d.iter().zip(self.qs.as_chunks::<GGML_Q8_0_BLOCK>().0) {
            out.extend_from_slice(&d.to_le_bytes());
            out.extend_from_slice(quants);
        }
        out
    }

    /// Rows.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Columns.
    #[must_use]
    pub const fn k(&self) -> usize {
        self.k
    }

    /// The quants, as their two's-complement bytes.
    #[must_use]
    pub fn qs(&self) -> &[u8] {
        &self.qs
    }

    /// The f16 scales.
    #[must_use]
    pub fn d(&self) -> &[u16] {
        &self.d
    }
}

/// A [`GgmlQ8HostMatrix`] in device memory.
#[derive(Debug)]
pub struct GgmlQ8Matrix {
    pub(super) rows: u32,
    pub(super) k: u32,
    pub(super) qs: DeviceSlice<u8>,
    pub(super) d: DeviceSlice<u16>,
}

impl GgmlQ8Matrix {
    /// Upload `host`.
    ///
    /// # Errors
    ///
    /// `Size` past `u32` dimensions; as [`DeviceSlice::upload`].
    pub fn upload(ctx: &Context, host: &GgmlQ8HostMatrix) -> core::result::Result<Self, Refusal> {
        Ok(GgmlQ8Matrix {
            rows: u32::try_from(host.rows).map_err(|_| Refusal::Size)?,
            k: u32::try_from(host.k).map_err(|_| Refusal::Size)?,
            qs: DeviceSlice::upload(ctx, &host.qs)?,
            d: DeviceSlice::upload(ctx, &host.d)?,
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

    /// Device bytes held.
    #[must_use]
    pub fn device_bytes(&self) -> usize {
        self.qs
            .buffer()
            .bytes()
            .saturating_add(self.d.buffer().bytes())
    }
}

/// One weight tensor in device memory, in the form its kernels read.
#[derive(Debug)]
pub enum GpuTensor {
    /// `F32` values.
    F32(DeviceSlice<f32>),
    /// 16-bit floats (`F16` or `BF16`, as named), as their bits.
    Half {
        /// The bits.
        bits: DeviceSlice<u16>,
        /// Whether they are bfloat16 (else IEEE binary16).
        bf16: bool,
    },
    /// A GGML `Q8_0` matrix in its two planes.
    GgmlQ8(GgmlQ8Matrix),
    /// Any other type's bytes, unchanged (a later kernel's input).
    Bytes(DeviceSlice<u8>),
}

impl GpuTensor {
    /// Device bytes held.
    #[must_use]
    pub fn device_bytes(&self) -> usize {
        match self {
            GpuTensor::F32(s) => s.buffer().bytes(),
            GpuTensor::Half { bits, .. } => bits.buffer().bytes(),
            GpuTensor::GgmlQ8(m) => m.device_bytes(),
            GpuTensor::Bytes(s) => s.buffer().bytes(),
        }
    }
}

fn halves(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes(*b))
        .collect()
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

/// Read the GGUF tensor `name` and upload it in the form its kernels read:
/// `F32` as floats, `F16` and `BF16` as bits, `Q8_0` as a
/// [`GgmlQ8Matrix`], any other sized type as its bytes.
///
/// # Errors
///
/// A [`WeightsError`] as a `Shape` refusal; as [`DeviceSlice::upload`].
pub fn upload_gguf_tensor_to_gpu<R: Read + Seek>(
    ctx: &Context,
    file: &mut GgufFile<R>,
    name: &str,
) -> core::result::Result<GpuTensor, Refusal> {
    let ty = file.tensor(name)?.ggml_type;
    Ok(match ty {
        GgmlType::Q8_0 => GpuTensor::GgmlQ8(GgmlQ8Matrix::upload(ctx, &file.read_q8_0(name)?)?),
        GgmlType::F32 => GpuTensor::F32(DeviceSlice::upload(ctx, &file.read_f32(name)?)?),
        GgmlType::F16 | GgmlType::BF16 => GpuTensor::Half {
            bits: DeviceSlice::upload(ctx, &halves(&file.read_tensor_bytes(name)?))?,
            bf16: ty == GgmlType::BF16,
        },
        _ => GpuTensor::Bytes(DeviceSlice::upload(ctx, &file.read_tensor_bytes(name)?)?),
    })
}

/// A safetensors element type this reader takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SafeDtype {
    /// IEEE binary32.
    F32,
    /// IEEE binary16.
    F16,
    /// bfloat16.
    BF16,
    /// Bytes: NVFP4's packed E2M1 pairs (low nibble first).
    U8,
    /// Signed bytes.
    I8,
    /// `float8_e4m3fn`: NVFP4's block scales and Block-FP8 dense weights.
    F8E4M3,
    /// Signed 16-bit integers: EXL3 packed trellis words (`[K/16, N/16, 16 * bpw]`).
    I16,
    /// Signed 32-bit integers: EXL3 scalar `mcg` codebook tags (`shape: []`).
    I32,
    /// 32-bit words: the packed NVFP4 and MXFP8 expert codes of Inkling 2
    /// Mini's checkpoint, and the low-bit banks.
    U32,
}

impl SafeDtype {
    /// Bytes per element.
    #[must_use]
    pub const fn bytes(self) -> usize {
        match self {
            SafeDtype::F32 | SafeDtype::I32 | SafeDtype::U32 => 4,
            SafeDtype::F16 | SafeDtype::BF16 | SafeDtype::I16 => 2,
            SafeDtype::U8 | SafeDtype::I8 | SafeDtype::F8E4M3 => 1,
        }
    }

    /// The name a header spells it with.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            SafeDtype::F32 => "F32",
            SafeDtype::F16 => "F16",
            SafeDtype::BF16 => "BF16",
            SafeDtype::U8 => "U8",
            SafeDtype::I8 => "I8",
            SafeDtype::F8E4M3 => "F8_E4M3",
            SafeDtype::I16 => "I16",
            SafeDtype::I32 => "I32",
            SafeDtype::U32 => "U32",
        }
    }

    fn from_name(name: &str) -> Option<SafeDtype> {
        [
            SafeDtype::F32,
            SafeDtype::F16,
            SafeDtype::BF16,
            SafeDtype::U8,
            SafeDtype::I8,
            SafeDtype::F8E4M3,
            SafeDtype::I16,
            SafeDtype::I32,
            SafeDtype::U32,
        ]
        .into_iter()
        .find(|d| d.name() == name)
    }
}

/// One tensor of a safetensors header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SafetensorsTensor {
    name: String,
    dtype: SafeDtype,
    shape: Vec<usize>,
    start: usize,
    end: usize,
}

impl SafetensorsTensor {
    /// Its name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Its element type.
    #[must_use]
    pub const fn dtype(&self) -> SafeDtype {
        self.dtype
    }

    /// Its shape (row-major, the last dimension contiguous).
    #[must_use]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Its span `[start, end)`, relative to the data after the header.
    #[must_use]
    pub const fn span(&self) -> (usize, usize) {
        (self.start, self.end)
    }

    /// Its bytes.
    #[must_use]
    pub const fn bytes(&self) -> usize {
        self.end.saturating_sub(self.start)
    }
}

/// A strict parser of the JSON a safetensors header holds.
struct Json<'h> {
    text: &'h [u8],
    at: usize,
}

impl Json<'_> {
    fn error(&self) -> WeightsError {
        WeightsError::Json(self.at)
    }

    fn peek(&self) -> Option<u8> {
        self.text.get(self.at).copied()
    }

    fn bump(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.at = self.at.saturating_add(1);
        Some(b)
    }

    fn space(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.at = self.at.saturating_add(1);
        }
    }

    fn expect(&mut self, want: u8) -> Result<()> {
        self.space();
        if self.peek() == Some(want) {
            self.at = self.at.saturating_add(1);
            Ok(())
        } else {
            Err(self.error())
        }
    }

    /// After a member or an element: `true` at `close`, `false` at a comma.
    fn next_or_close(&mut self, close: u8) -> Result<bool> {
        self.space();
        match self.bump() {
            Some(b',') => Ok(false),
            Some(b) if b == close => Ok(true),
            _ => Err(self.error()),
        }
    }

    /// `true` (and consumed) if the next byte is `close`.
    fn closes(&mut self, close: u8) -> bool {
        self.space();
        if self.peek() == Some(close) {
            self.at = self.at.saturating_add(1);
            true
        } else {
            false
        }
    }

    fn unit(&mut self) -> Result<u16> {
        let mut v = 0_u16;
        for _ in 0..4 {
            let d = self
                .bump()
                .and_then(|b| char::from(b).to_digit(16))
                .and_then(|d| u16::try_from(d).ok())
                .ok_or_else(|| self.error())?;
            v = (v << 4) | d;
        }
        Ok(v)
    }

    fn string(&mut self) -> Result<String> {
        self.expect(b'"')?;
        let mut out = String::new();
        loop {
            let at = self.at;
            let b = self.bump().ok_or_else(|| self.error())?;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let c = match self.bump() {
                        Some(b'"') => '"',
                        Some(b'\\') => '\\',
                        Some(b'/') => '/',
                        Some(b'b') => '\u{8}',
                        Some(b'f') => '\u{c}',
                        Some(b'n') => '\n',
                        Some(b'r') => '\r',
                        Some(b't') => '\t',
                        Some(b'u') => {
                            let high = self.unit()?;
                            let units = if (0xd800..0xdc00).contains(&high) {
                                if self.bump() != Some(b'\\') || self.bump() != Some(b'u') {
                                    return Err(WeightsError::Json(at));
                                }
                                vec![high, self.unit()?]
                            } else {
                                vec![high]
                            };
                            let mut decoded = char::decode_utf16(units);
                            match (decoded.next(), decoded.next()) {
                                (Some(Ok(c)), None) => c,
                                _ => return Err(WeightsError::Json(at)),
                            }
                        }
                        _ => return Err(WeightsError::Json(at)),
                    };
                    out.try_reserve(4).map_err(|_| WeightsError::Resource)?;
                    out.push(c);
                }
                0..=0x1f => return Err(WeightsError::ControlCharacter(at)),
                _ => {
                    // A UTF-8 sequence, copied whole: the header was checked
                    // UTF-8 before parsing, so its continuation bytes follow.
                    let width = match b {
                        0xf0.. => 4,
                        0xe0.. => 3,
                        0xc0.. => 2,
                        _ => 1,
                    };
                    let end = at.checked_add(width).ok_or_else(|| self.error())?;
                    let piece = self
                        .text
                        .get(at..end)
                        .and_then(|p| core::str::from_utf8(p).ok())
                        .ok_or(WeightsError::Json(at))?;
                    out.try_reserve(width).map_err(|_| WeightsError::Resource)?;
                    out.push_str(piece);
                    self.at = end;
                }
            }
        }
    }

    /// A nonnegative integer: digits only, no sign, fraction, exponent or
    /// leading zero.
    fn integer(&mut self) -> Result<usize> {
        self.space();
        let first = self.peek().ok_or_else(|| self.error())?;
        if !first.is_ascii_digit() {
            return Err(WeightsError::Number);
        }
        let mut v = 0_usize;
        let mut digits = 0_usize;
        while let Some(d) = self.peek().filter(u8::is_ascii_digit) {
            v = v
                .checked_mul(10)
                .and_then(|v| v.checked_add(usize::from(d.saturating_sub(b'0'))))
                .ok_or(WeightsError::Number)?;
            digits = digits.saturating_add(1);
            self.at = self.at.saturating_add(1);
        }
        if (first == b'0' && digits > 1) || matches!(self.peek(), Some(b'.' | b'e' | b'E')) {
            return Err(WeightsError::Number);
        }
        Ok(v)
    }

    /// An array of at most `limit` nonnegative integers.
    fn integers(&mut self, limit: usize) -> Result<Vec<usize>> {
        self.expect(b'[')?;
        let mut out = Vec::new();
        if self.closes(b']') {
            return Ok(out);
        }
        loop {
            let v = self.integer()?;
            if out.len() >= limit {
                return Err(WeightsError::Rank);
            }
            out.push(v);
            if self.next_or_close(b']')? {
                return Ok(out);
            }
        }
    }

    /// The metadata object: string keys (unique) and string values.
    fn metadata(&mut self) -> Result<Vec<(String, String)>> {
        self.space();
        if self.peek() != Some(b'{') {
            return Err(WeightsError::Layout);
        }
        self.expect(b'{')?;
        let mut out: Vec<(String, String)> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        if self.closes(b'}') {
            return Ok(out);
        }
        loop {
            self.space();
            let key = self.string()?;
            self.expect(b':')?;
            self.space();
            if self.peek() != Some(b'"') {
                return Err(WeightsError::Layout);
            }
            let value = self.string()?;
            if !seen.insert(key.clone()) {
                return Err(WeightsError::DuplicateKey(key));
            }
            if out.len() >= SAFETENSORS_METADATA_MAX {
                return Err(WeightsError::Resource);
            }
            out.push((key, value));
            if self.next_or_close(b'}')? {
                return Ok(out);
            }
        }
    }

    /// One entry: exactly `dtype`, `shape` and `data_offsets`, once each.
    fn entry(&mut self) -> Result<(SafeDtype, Vec<usize>, usize, usize)> {
        self.space();
        if self.peek() != Some(b'{') {
            return Err(WeightsError::Layout);
        }
        self.expect(b'{')?;
        let (mut dtype, mut shape, mut offsets) = (None, None, None);
        if self.closes(b'}') {
            return Err(WeightsError::Layout);
        }
        loop {
            self.space();
            let key = self.string()?;
            self.expect(b':')?;
            match key.as_str() {
                "dtype" if dtype.is_none() => {
                    self.space();
                    if self.peek() != Some(b'"') {
                        return Err(WeightsError::Layout);
                    }
                    let name = self.string()?;
                    dtype = Some(SafeDtype::from_name(&name).ok_or(WeightsError::Dtype(name))?);
                }
                "shape" if shape.is_none() => shape = Some(self.integers(SAFETENSORS_RANK_MAX)?),
                "data_offsets" if offsets.is_none() => match self.integers(2) {
                    Ok(pair) => match pair.as_slice() {
                        [start, end] => offsets = Some((*start, *end)),
                        _ => return Err(WeightsError::Layout),
                    },
                    Err(WeightsError::Rank) => return Err(WeightsError::Layout),
                    Err(e) => return Err(e),
                },
                "dtype" | "shape" | "data_offsets" => return Err(WeightsError::DuplicateKey(key)),
                _ => return Err(WeightsError::Layout),
            }
            if self.next_or_close(b'}')? {
                break;
            }
        }
        match (dtype, shape, offsets) {
            (Some(d), Some(s), Some((start, end))) => Ok((d, s, start, end)),
            _ => Err(WeightsError::Layout),
        }
    }
}

/// A checked safetensors header: its tensors (sorted by name), its string
/// metadata, and where its data begins.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SafetensorsHeader {
    tensors: Vec<SafetensorsTensor>,
    metadata: Vec<(String, String)>,
    data_start: u64,
    data_len: usize,
}

impl SafetensorsHeader {
    /// Check the JSON `text` of a file whose data (after the header) is
    /// `data_len` bytes: UTF-8; strict JSON (no duplicate key, no raw
    /// control character, only whitespace after the top object); entries
    /// of exactly `dtype`, `shape` and `data_offsets`; each shape's bytes
    /// exactly its span's, its start a whole element; and the spans, sorted,
    /// covering the data exactly (no overlap, gap or trailing byte).
    ///
    /// # Errors
    ///
    /// `Json`, `ControlCharacter`, `Layout`, `DuplicateKey`,
    /// `DuplicateTensor`, `Dtype`, `Rank`, `Number`, `NameLength`,
    /// `TooManyTensors`, `ShapeBytes`, `Misaligned`, `OutOfBounds`,
    /// `Overlap`, `Gap`, `TrailingBytes`, `Utf8`, `Resource`.
    pub fn parse(text: &[u8], data_len: usize) -> Result<SafetensorsHeader> {
        core::str::from_utf8(text).map_err(|_| WeightsError::Utf8)?;
        let mut p = Json { text, at: 0 };
        p.space();
        if p.peek() != Some(b'{') {
            return Err(WeightsError::Layout);
        }
        p.expect(b'{')?;
        let mut tensors: Vec<SafetensorsTensor> = Vec::new();
        let mut metadata = None;
        if !p.closes(b'}') {
            loop {
                p.space();
                let name = p.string()?;
                p.expect(b':')?;
                if name == METADATA_KEY {
                    if metadata.is_some() {
                        return Err(WeightsError::DuplicateKey(name));
                    }
                    metadata = Some(p.metadata()?);
                } else {
                    if name.is_empty() || name.len() > SAFETENSORS_NAME_BYTES_MAX {
                        return Err(WeightsError::NameLength);
                    }
                    if tensors.len() >= SAFETENSORS_TENSORS_MAX {
                        return Err(WeightsError::TooManyTensors);
                    }
                    let (dtype, shape, start, end) = p.entry()?;
                    tensors.push(SafetensorsTensor {
                        name,
                        dtype,
                        shape,
                        start,
                        end,
                    });
                }
                if p.next_or_close(b'}')? {
                    break;
                }
            }
        }
        p.space();
        if p.at != text.len() {
            return Err(p.error());
        }
        tensors.sort_unstable_by(|a, b| a.name.cmp(&b.name));
        if let Some(w) = tensors
            .windows(2)
            .find(|w| matches!(w, [a, b] if a.name == b.name))
            && let Some(t) = w.first()
        {
            return Err(WeightsError::DuplicateTensor(t.name.clone()));
        }
        for t in &tensors {
            let elements = t
                .shape
                .iter()
                .try_fold(1_usize, |n, &d| n.checked_mul(d))
                .ok_or_else(|| WeightsError::Overflow(t.name.clone()))?;
            let bytes = elements
                .checked_mul(t.dtype.bytes())
                .ok_or_else(|| WeightsError::Overflow(t.name.clone()))?;
            if t.start > t.end || t.end > data_len {
                return Err(WeightsError::OutOfBounds(t.name.clone()));
            }
            if t.end.checked_sub(t.start) != Some(bytes) {
                return Err(WeightsError::ShapeBytes(t.name.clone()));
            }
            if !t.start.is_multiple_of(t.dtype.bytes()) {
                return Err(WeightsError::Misaligned(t.name.clone()));
            }
        }
        let mut spans: Vec<(usize, usize, &str)> = tensors
            .iter()
            .map(|t| (t.start, t.end, t.name.as_str()))
            .collect();
        spans.sort_unstable();
        let mut covered = 0_usize;
        let mut last = "";
        for (start, end, name) in spans {
            if start < covered {
                return Err(WeightsError::Overlap(last.to_owned(), name.to_owned()));
            }
            if start > covered {
                return Err(WeightsError::Gap);
            }
            covered = end;
            last = name;
        }
        if covered != data_len {
            return Err(WeightsError::TrailingBytes);
        }
        Ok(SafetensorsHeader {
            tensors,
            metadata: metadata.unwrap_or_default(),
            data_start: 0,
            data_len,
        })
    }

    /// Every tensor, sorted by name.
    #[must_use]
    pub fn tensors(&self) -> &[SafetensorsTensor] {
        &self.tensors
    }

    /// The string metadata, in the header's order.
    #[must_use]
    pub fn metadata(&self) -> &[(String, String)] {
        &self.metadata
    }

    /// The tensor `name`.
    ///
    /// # Errors
    ///
    /// `NoTensor`.
    pub fn tensor(&self, name: &str) -> Result<&SafetensorsTensor> {
        self.tensors
            .binary_search_by(|t| t.name.as_str().cmp(name))
            .ok()
            .and_then(|i| self.tensors.get(i))
            .ok_or_else(|| WeightsError::NoTensor(name.to_owned()))
    }

    /// Where the data begins in the file (8 plus the header's length).
    #[must_use]
    pub const fn data_start(&self) -> u64 {
        self.data_start
    }

    /// The data's bytes.
    #[must_use]
    pub const fn data_len(&self) -> usize {
        self.data_len
    }
}

/// One safetensors file: its checked header and the reader its tensors'
/// bytes are fetched from on demand.
#[derive(Debug)]
pub struct SafetensorsShard<R> {
    reader: R,
    header: SafetensorsHeader,
}

impl SafetensorsShard<BufReader<File>> {
    /// Open the file at `path` and check its header.
    ///
    /// # Errors
    ///
    /// `Io` for a file that cannot be opened; as
    /// [`SafetensorsShard::from_reader`].
    pub fn open(path: &Path) -> Result<SafetensorsShard<BufReader<File>>> {
        let file = File::open(path).map_err(|e| io(&e))?;
        SafetensorsShard::from_reader(BufReader::new(file))
    }
}

impl<R: Read + Seek> SafetensorsShard<R> {
    /// Read the header length (eight bytes, `u64` little-endian), refuse
    /// zero or past `SAFETENSORS_HEADER_BYTES_MAX` or the file before
    /// reading it, then check the header against the rest of the file.
    ///
    /// # Errors
    ///
    /// `Truncated`, `HeaderLength`, `HeaderTooLarge`; as
    /// [`SafetensorsHeader::parse`].
    pub fn from_reader(mut reader: R) -> Result<SafetensorsShard<R>> {
        let file_len = length(&mut reader)?;
        let mut field = [0_u8; 8];
        reader.read_exact(&mut field).map_err(|e| io(&e))?;
        let declared = u64::from_le_bytes(field);
        if declared == 0 {
            return Err(WeightsError::HeaderLength);
        }
        if declared > to_u64(SAFETENSORS_HEADER_BYTES_MAX)? {
            return Err(WeightsError::HeaderTooLarge);
        }
        let data_start = declared.checked_add(8).ok_or(WeightsError::Truncated)?;
        let data_len = file_len
            .checked_sub(data_start)
            .ok_or(WeightsError::Truncated)?;
        let text = read_at(&mut reader, 8, to_usize(declared)?)?;
        let mut header = SafetensorsHeader::parse(&text, to_usize(data_len)?)?;
        header.data_start = data_start;
        Ok(SafetensorsShard { reader, header })
    }

    /// The checked header.
    #[must_use]
    pub const fn header(&self) -> &SafetensorsHeader {
        &self.header
    }

    /// Exactly `len` bytes of the tensor `name`, from byte `start` of it.
    ///
    /// # Errors
    ///
    /// `NoTensor`, `Range`; `Io`, `Truncated`, `Resource`.
    pub fn read_tensor_range(&mut self, name: &str, start: usize, len: usize) -> Result<Vec<u8>> {
        let t = self.header.tensor(name)?;
        let end = start.checked_add(len).ok_or(WeightsError::Range)?;
        if end > t.bytes() {
            return Err(WeightsError::Range);
        }
        let at = t
            .start
            .checked_add(start)
            .and_then(|a| u64::try_from(a).ok())
            .and_then(|a| a.checked_add(self.header.data_start))
            .ok_or(WeightsError::Range)?;
        read_at(&mut self.reader, at, len)
    }

    /// All the bytes of the tensor `name`.
    ///
    /// # Errors
    ///
    /// As [`SafetensorsShard::read_tensor_range`].
    pub fn read_tensor_bytes(&mut self, name: &str) -> Result<Vec<u8>> {
        let len = self.header.tensor(name)?.bytes();
        self.read_tensor_range(name, 0, len)
    }

    /// Read an `I16` tensor as little-endian `i16` values (e.g. EXL3 `.trellis`).
    ///
    /// # Errors
    ///
    /// `NoTensor`, `Kind` if not `I16`; as [`SafetensorsShard::read_tensor_bytes`].
    pub fn read_i16(&mut self, name: &str) -> Result<Vec<i16>> {
        let t = self.header.tensor(name)?;
        if t.dtype != SafeDtype::I16 {
            return Err(WeightsError::Kind(format!(
                "{name}: expected I16, got {}",
                t.dtype.name()
            )));
        }
        let bytes = self.read_tensor_bytes(name)?;
        Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| i16::from_le_bytes(*b))
            .collect())
    }

    /// Read a rank-0 scalar `I32` tensor (e.g. EXL3 `.mcg` tag `0xCBAC1FED`).
    ///
    /// # Errors
    ///
    /// `NoTensor`, `Kind` if not scalar `I32`; as [`SafetensorsShard::read_tensor_bytes`].
    pub fn read_i32_scalar(&mut self, name: &str) -> Result<i32> {
        let t = self.header.tensor(name)?;
        if t.dtype != SafeDtype::I32 || !t.shape.is_empty() {
            return Err(WeightsError::Kind(format!(
                "{name}: expected scalar I32, got {} {:?}",
                t.dtype.name(),
                t.shape
            )));
        }
        let bytes = self.read_tensor_bytes(name)?;
        let arr: [u8; 4] = bytes
            .try_into()
            .map_err(|_| WeightsError::Kind(format!("{name}: bad scalar I32 length")))?;
        Ok(i32::from_le_bytes(arr))
    }

    /// Read an `F16` tensor as raw IEEE binary16 `u16` bit patterns (e.g. EXL3 `.suh`/`.svh`).
    ///
    /// # Errors
    ///
    /// `NoTensor`, `Kind` if not `F16`; as [`SafetensorsShard::read_tensor_bytes`].
    pub fn read_f16_bits(&mut self, name: &str) -> Result<Vec<u16>> {
        let t = self.header.tensor(name)?;
        if t.dtype != SafeDtype::F16 {
            return Err(WeightsError::Kind(format!(
                "{name}: expected F16, got {}",
                t.dtype.name()
            )));
        }
        let bytes = self.read_tensor_bytes(name)?;
        Ok(halves(&bytes))
    }

    /// Read an `F32` tensor as little-endian `f32` values (e.g. Block-FP8 `weight_scale_inv`).
    ///
    /// # Errors
    ///
    /// `NoTensor`, `Kind` if not `F32`; as [`SafetensorsShard::read_tensor_bytes`].
    pub fn read_f32(&mut self, name: &str) -> Result<Vec<f32>> {
        let t = self.header.tensor(name)?;
        if t.dtype != SafeDtype::F32 {
            return Err(WeightsError::Kind(format!(
                "{name}: expected F32, got {}",
                t.dtype.name()
            )));
        }
        let bytes = self.read_tensor_bytes(name)?;
        Ok(floats(&bytes))
    }
}

/// Read the safetensors tensor `name` and upload it: `F32` as floats,
/// `F16` and `BF16` as bits, the byte types (`U8`, `I8`, `F8_E4M3`),
/// `I16`, `I32`, and `U32` words as their bytes.
///
/// # Errors
///
/// A [`WeightsError`] as a `Shape` refusal; as [`DeviceSlice::upload`].
pub fn upload_safetensors_tensor<R: Read + Seek>(
    ctx: &Context,
    shard: &mut SafetensorsShard<R>,
    name: &str,
) -> core::result::Result<GpuTensor, Refusal> {
    let dtype = shard.header.tensor(name)?.dtype;
    let bytes = shard.read_tensor_bytes(name)?;
    Ok(match dtype {
        SafeDtype::F32 => GpuTensor::F32(DeviceSlice::upload(ctx, &floats(&bytes))?),
        SafeDtype::F16 | SafeDtype::BF16 => GpuTensor::Half {
            bits: DeviceSlice::upload(ctx, &halves(&bytes))?,
            bf16: dtype == SafeDtype::BF16,
        },
        SafeDtype::U8
        | SafeDtype::I8
        | SafeDtype::F8E4M3
        | SafeDtype::I16
        | SafeDtype::I32
        | SafeDtype::U32 => GpuTensor::Bytes(DeviceSlice::upload(ctx, &bytes)?),
    })
}

/// An NVFP4 matrix from a safetensors checkpoint's parts: `packed` the `U8`
/// weight tensor (`[rows, k / 2]`, two E2M1 codes a byte, the even column
/// in the low nibble), `scales` the `F8_E4M3` block scales (`[rows, k /
/// 16]`) and the global scale. The bytes become the kernel's little-endian
/// words unchanged (column `c` at bits `4 * (c % 8)` of word `c / 8` is
/// byte `c / 2`'s nibble `c % 2`), so nothing is requantized.
///
/// # Errors
///
/// `Shape` for parts of the wrong lengths, as [`Nvfp4HostMatrix::new`].
pub fn nvfp4_from_safetensors(
    rows: usize,
    k: usize,
    packed: &[u8],
    scales: &[u8],
    global_scale: f32,
) -> core::result::Result<Nvfp4HostMatrix, Refusal> {
    let expected = rows
        .checked_mul(k)
        .and_then(|n| n.checked_div(2))
        .ok_or(Refusal::Size)?;
    if packed.len() != expected || !k.is_multiple_of(NVFP4_BLOCK) {
        return Err(super::shape(
            "nvfp4",
            format!("{} packed bytes for {rows} x {k}", packed.len()),
        ));
    }
    let words = packed
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect();
    Nvfp4HostMatrix::new(rows, k, words, scales.to_vec(), global_scale)
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::unwrap_used,
        clippy::panic,
        clippy::indexing_slicing,
        clippy::arithmetic_side_effects,
        clippy::cast_possible_truncation,
        clippy::float_cmp,
        clippy::integer_division,
        clippy::too_many_lines,
        reason = "test fixtures over small constant shapes"
    )]

    use std::io::Cursor;

    use super::*;

    /// A GGUF file written by hand: version, metadata and tensors as given,
    /// each tensor's bytes placed at its offset after the aligned header.
    struct Builder {
        version: u32,
        kv: Vec<u8>,
        kv_count: u64,
        infos: Vec<u8>,
        tensor_count: u64,
        alignment: usize,
        data: Vec<u8>,
    }

    impl Builder {
        fn new() -> Builder {
            Builder {
                version: 3,
                kv: Vec::new(),
                kv_count: 0,
                infos: Vec::new(),
                tensor_count: 0,
                alignment: 32,
                data: Vec::new(),
            }
        }

        fn string(out: &mut Vec<u8>, s: &str) {
            out.extend_from_slice(&(s.len() as u64).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        }

        fn kv(mut self, key: &str, ty: u32, value: &[u8]) -> Builder {
            Builder::string(&mut self.kv, key);
            self.kv.extend_from_slice(&ty.to_le_bytes());
            self.kv.extend_from_slice(value);
            self.kv_count += 1;
            self
        }

        fn kv_str(self, key: &str, value: &str) -> Builder {
            let mut v = Vec::new();
            Builder::string(&mut v, value);
            self.kv(key, 8, &v)
        }

        /// A tensor at `offset` (into the data) holding `bytes`.
        fn tensor(
            mut self,
            name: &str,
            dims: &[u64],
            ty: u32,
            offset: u64,
            bytes: &[u8],
        ) -> Builder {
            Builder::string(&mut self.infos, name);
            self.infos
                .extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims {
                self.infos.extend_from_slice(&d.to_le_bytes());
            }
            self.infos.extend_from_slice(&ty.to_le_bytes());
            self.infos.extend_from_slice(&offset.to_le_bytes());
            self.tensor_count += 1;
            if !bytes.is_empty() {
                let end = offset as usize + bytes.len();
                if self.data.len() < end {
                    self.data.resize(end, 0);
                }
                self.data[offset as usize..end].copy_from_slice(bytes);
            }
            self
        }

        fn build(&self) -> Vec<u8> {
            let mut out = b"GGUF".to_vec();
            out.extend_from_slice(&self.version.to_le_bytes());
            out.extend_from_slice(&self.tensor_count.to_le_bytes());
            out.extend_from_slice(&self.kv_count.to_le_bytes());
            out.extend_from_slice(&self.kv);
            out.extend_from_slice(&self.infos);
            while !out.len().is_multiple_of(self.alignment) {
                out.push(0);
            }
            out.extend_from_slice(&self.data);
            out
        }
    }

    fn parse(bytes: Vec<u8>) -> Result<GgufFile<Cursor<Vec<u8>>>> {
        GgufFile::parse(Cursor::new(bytes))
    }

    fn f32_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    /// One GGML `Q8_0` block: scale `d` (f16 bits) and quants `q`.
    fn q8_block(d: u16, q: [i8; 32]) -> Vec<u8> {
        let mut out = d.to_le_bytes().to_vec();
        out.extend(q.iter().map(|x| x.to_le_bytes()[0]));
        out
    }

    fn sample() -> Builder {
        let mut q = [0_i8; 32];
        for (i, v) in q.iter_mut().enumerate() {
            *v = i as i8 - 16;
        }
        let mut blocks = q8_block(0x3c00, q); // d = 1.0
        blocks.extend(q8_block(0x3800, [-128; 32])); // d = 0.5
        Builder::new()
            .kv_str("general.architecture", "dflash")
            .kv("dflash.block_count", 4, &3_u32.to_le_bytes())
            .kv("dflash.rms_eps", 6, &1e-6_f32.to_le_bytes())
            .kv("big", 10, &(1_u64 << 40).to_le_bytes())
            .kv("pattern", 9, &[7, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1])
            .kv(
                "layers",
                9,
                &[
                    [5_u8, 0, 0, 0].as_slice(),
                    &2_u64.to_le_bytes(),
                    &5_i32.to_le_bytes(),
                    &(-23_i32).to_le_bytes(),
                ]
                .concat(),
            )
            .tensor("norm", &[4], 0, 0, &f32_bytes(&[1.0, -2.0, 3.5, 0.25]))
            .tensor("w", &[32, 2], 8, 32, &blocks)
    }

    #[test]
    fn a_valid_gguf_parses_with_typed_metadata_and_exact_sizes() {
        let mut f = parse(sample().build()).unwrap();
        assert_eq!(f.version(), 3);
        assert_eq!(f.alignment(), 32);
        assert_eq!(f.meta_str("general.architecture"), Some("dflash"));
        assert_eq!(f.meta_u32("dflash.block_count"), Some(3));
        assert_eq!(f.meta_u64("dflash.block_count"), Some(3));
        assert_eq!(f.meta_u64("big"), Some(1 << 40));
        assert_eq!(f.meta_u32("big"), None);
        assert_eq!(f.meta_f32("dflash.rms_eps"), Some(1e-6));
        assert_eq!(
            f.meta_bool_array("pattern"),
            Some([true, false, true].as_slice())
        );
        assert_eq!(f.meta_i32_array("layers"), Some(vec![5, -23]));
        assert_eq!(f.meta_str("missing"), None);
        assert_eq!(f.tensors().len(), 2);
        let w = f.tensor("w").unwrap();
        assert_eq!(w.ggml_type(), GgmlType::Q8_0);
        assert_eq!(w.bytes(), Some(68));
        assert_eq!(w.matrix(), (2, 32));
        assert_eq!(
            f.type_counts(),
            vec![(GgmlType::F32, 1), (GgmlType::Q8_0, 1)]
        );
        assert_eq!(f.tight_spans(), (2, 2));
        assert_eq!(f.read_f32("norm").unwrap(), [1.0, -2.0, 3.5, 0.25]);
        assert!(matches!(f.read_f32("w"), Err(WeightsError::Kind(_))));
        let m = f.read_q8_0("w").unwrap();
        assert_eq!((m.rows(), m.k()), (2, 32));
        assert_eq!(m.d(), [0x3c00, 0x3800]);
        assert_eq!(m.qs()[0], (-16_i8).to_le_bytes()[0]);
        assert_eq!(m.qs()[32], 0x80);
        // The two planes give GGML's bytes back exactly.
        assert_eq!(m.to_ggml_bytes(), f.read_tensor_bytes("w").unwrap());
        // Version 2 reads the same.
        let mut b = sample();
        b.version = 2;
        assert_eq!(parse(b.build()).unwrap().version(), 2);
    }

    #[test]
    fn exact_ggml_byte_sizes() {
        let q8 = |dims: &[u64]| GgmlType::Q8_0.bytes(dims, "t");
        assert_eq!(q8(&[32]), Ok(Some(34)));
        assert_eq!(q8(&[2304, 3072]), Ok(Some(2304 / 32 * 34 * 3072)));
        assert_eq!(q8(&[33]), Err(WeightsError::BlockShape("t".into())));
        assert_eq!(GgmlType::Q4_0.bytes(&[64, 3], "t"), Ok(Some(2 * 18 * 3)));
        assert_eq!(GgmlType::F32.bytes(&[7, 3], "t"), Ok(Some(84)));
        assert_eq!(GgmlType::F16.bytes(&[7], "t"), Ok(Some(14)));
        assert_eq!(GgmlType::BF16.bytes(&[7], "t"), Ok(Some(14)));
        assert_eq!(GgmlType::Q6_K.bytes(&[256, 2], "t"), Ok(Some(420)));
        assert_eq!(GgmlType::Unknown(42).bytes(&[256], "t"), Ok(None));
        assert_eq!(GgmlType::from_code(42), GgmlType::Unknown(42));
        assert_eq!(GgmlType::from_code(30), GgmlType::BF16);
        for (code, ty, _, _) in GGML_TYPES {
            assert_eq!(GgmlType::from_code(code), ty);
            assert_eq!(ty.code(), code);
        }
        assert_eq!(GgmlType::Unknown(42).code(), 42);
        assert_eq!(
            GgmlType::F32.bytes(&[u64::MAX, 2], "t"),
            Err(WeightsError::Overflow("t".into()))
        );
        assert_eq!(
            GgmlType::F32.bytes(&[1 << 62], "t"),
            Err(WeightsError::Overflow("t".into()))
        );
        assert_eq!(
            GgmlType::F32.bytes(&[4, 0], "t"),
            Err(WeightsError::Dimension("t".into()))
        );
    }

    #[test]
    fn malformed_gguf_files_are_refused_by_name() {
        let good = sample().build();
        let mut bad_magic = good.clone();
        bad_magic[0] = b'X';
        assert_eq!(parse(bad_magic).unwrap_err(), WeightsError::Magic);
        let mut v1 = good.clone();
        v1[4] = 1;
        assert_eq!(parse(v1).unwrap_err(), WeightsError::Version(1));
        // Big-endian files read as version 0x0300_0000.
        let mut be = good.clone();
        be[4..8].copy_from_slice(&3_u32.to_be_bytes());
        assert!(matches!(parse(be), Err(WeightsError::Version(_))));
        // Truncated anywhere in the header: refused, never a panic.
        let header = parse(good.clone()).unwrap().header_bytes() as usize;
        for cut in 0..header {
            assert!(parse(good[..cut].to_vec()).is_err(), "cut at {cut}");
        }
        // Truncated in the data: the last tensor's span is out of bounds.
        assert_eq!(
            parse(good[..good.len() - 1].to_vec()).unwrap_err(),
            WeightsError::OutOfBounds("w".into())
        );
        // A count that cannot fit in the file allocates nothing.
        let mut huge = good.clone();
        huge[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
        assert_eq!(parse(huge).unwrap_err(), WeightsError::Truncated);
        // A string longer than the file.
        let mut long = good.clone();
        long[24..32].copy_from_slice(&(1_u64 << 50).to_le_bytes());
        assert_eq!(parse(long).unwrap_err(), WeightsError::Truncated);
        // The header ceiling.
        assert_eq!(
            GgufFile::parse_with(Cursor::new(good.clone()), 40).unwrap_err(),
            WeightsError::HeaderTooLarge
        );
        // Duplicate key, duplicate tensor, bad bool, bad value type.
        let dup_key = sample().kv("dflash.block_count", 4, &[1, 0, 0, 0]).build();
        assert_eq!(
            parse(dup_key).unwrap_err(),
            WeightsError::DuplicateKey("dflash.block_count".into())
        );
        let dup = sample()
            .tensor("norm", &[4], 0, 128, &f32_bytes(&[0.0; 4]))
            .build();
        assert_eq!(
            parse(dup).unwrap_err(),
            WeightsError::DuplicateTensor("norm".into())
        );
        let bad_bool = Builder::new().kv("b", 7, &[2]).build();
        assert_eq!(parse(bad_bool).unwrap_err(), WeightsError::Bool(2));
        let bad_ty = Builder::new().kv("b", 13, &[0]).build();
        assert_eq!(parse(bad_ty).unwrap_err(), WeightsError::ValueType(13));
        let bad_utf8 = Builder::new()
            .kv("b", 8, &[1, 0, 0, 0, 0, 0, 0, 0, 0xff])
            .build();
        assert_eq!(parse(bad_utf8).unwrap_err(), WeightsError::Utf8);
        // Nested arrays past the bound.
        let mut nested = Vec::new();
        for _ in 0..GGUF_ARRAY_NESTING_MAX {
            nested.extend_from_slice(&9_u32.to_le_bytes());
            nested.extend_from_slice(&1_u64.to_le_bytes());
        }
        nested.extend_from_slice(&0_u32.to_le_bytes());
        nested.extend_from_slice(&0_u64.to_le_bytes());
        let deep = Builder::new().kv("n", 9, &nested).build();
        assert_eq!(parse(deep).unwrap_err(), WeightsError::Nesting);
        // Alignment: not a power of two, or not a u32.
        let a3 = sample()
            .kv("general.alignment", 4, &3_u32.to_le_bytes())
            .build();
        assert_eq!(parse(a3).unwrap_err(), WeightsError::Alignment);
        let a64 = sample()
            .kv("general.alignment", 10, &32_u64.to_le_bytes())
            .build();
        assert_eq!(parse(a64).unwrap_err(), WeightsError::Alignment);
        // Overlapping, misaligned and out-of-bounds spans.
        let overlap = Builder::new()
            .tensor("a", &[16], 0, 0, &[0; 64])
            .tensor("b", &[4], 0, 32, &[0; 16])
            .build();
        assert_eq!(
            parse(overlap).unwrap_err(),
            WeightsError::Overlap("a".into(), "b".into())
        );
        let misaligned = Builder::new().tensor("a", &[4], 0, 16, &[0; 16]).build();
        assert_eq!(
            parse(misaligned).unwrap_err(),
            WeightsError::Misaligned("a".into())
        );
        let past = Builder::new()
            .tensor("a", &[4], 0, 0, &[0; 16])
            .tensor("b", &[4], 0, 1 << 40, &[])
            .build();
        assert!(parse(past).is_err());
        // The shape product overflows; a zero dimension; rank 0 and 5; a
        // name past GGML_MAX_NAME; a first dimension off the block.
        let overflow = Builder::new()
            .tensor("a", &[1 << 32, 1 << 32, 2], 0, 0, &[])
            .build();
        assert_eq!(
            parse(overflow).unwrap_err(),
            WeightsError::Overflow("a".into())
        );
        let zero = Builder::new().tensor("a", &[4, 0], 0, 0, &[]).build();
        assert_eq!(
            parse(zero).unwrap_err(),
            WeightsError::Dimension("a".into())
        );
        for dims in [&[][..], &[1, 1, 1, 1, 1][..]] {
            let rank = Builder::new().tensor("a", dims, 0, 0, &[0; 4]).build();
            assert_eq!(parse(rank).unwrap_err(), WeightsError::Rank);
        }
        let long_name = "n".repeat(GGML_MAX_NAME_BYTES + 1);
        let named = Builder::new()
            .tensor(&long_name, &[1], 0, 0, &[0; 4])
            .build();
        assert_eq!(parse(named).unwrap_err(), WeightsError::NameLength);
        let off_block = Builder::new().tensor("a", &[16], 8, 0, &[0; 17]).build();
        assert_eq!(
            parse(off_block).unwrap_err(),
            WeightsError::BlockShape("a".into())
        );
    }

    #[test]
    fn an_unknown_type_is_kept_and_bounded_by_its_neighbours() {
        let f = parse(
            Builder::new()
                .tensor("mystery", &[256, 2], 42, 0, &[7; 40])
                .tensor("after", &[4], 0, 64, &f32_bytes(&[1.0; 4]))
                .build(),
        )
        .unwrap();
        let t = f.tensor("mystery").unwrap();
        assert_eq!(t.ggml_type(), GgmlType::Unknown(42));
        assert_eq!((t.bytes(), t.extent()), (None, 64));
        assert_eq!(f.tight_spans(), (1, 1));
        let mut f = f;
        assert_eq!(
            f.read_tensor_bytes("mystery").unwrap_err(),
            WeightsError::Unsized("mystery".into())
        );
        // Two tensors at one offset overlap even when one is unsized.
        let same = Builder::new()
            .tensor("mystery", &[256], 42, 0, &[0; 8])
            .tensor("after", &[4], 0, 0, &[0; 16])
            .build();
        assert!(matches!(parse(same), Err(WeightsError::Overlap(..))));
    }

    #[test]
    fn partial_tensor_reads_stream_exact_ranges() {
        let mut f = parse(sample().build()).unwrap();
        assert_eq!(
            f.read_tensor_range("norm", 4, 8).unwrap(),
            f32_bytes(&[-2.0, 3.5])
        );
        assert_eq!(
            f.read_tensor_range("w", 34, 2).unwrap(),
            0x3800_u16.to_le_bytes()
        );
        assert_eq!(
            f.read_tensor_range("norm", 16, 0).unwrap(),
            Vec::<u8>::new()
        );
        assert_eq!(
            f.read_tensor_range("norm", 12, 8).unwrap_err(),
            WeightsError::Range
        );
        assert_eq!(
            f.read_tensor_range("norm", u64::MAX, 1).unwrap_err(),
            WeightsError::Range
        );
        assert_eq!(
            f.read_tensor_bytes("nope").unwrap_err(),
            WeightsError::NoTensor("nope".into())
        );
    }

    #[test]
    fn ggml_q8_0_planes_are_lossless_and_checked() {
        let mut raw = Vec::new();
        for b in 0..6_u16 {
            let mut q = [0_i8; 32];
            for (i, v) in q.iter_mut().enumerate() {
                *v = (i as i8).wrapping_mul(7).wrapping_sub(b as i8 * 13);
            }
            raw.extend(q8_block(0x2e66 + b, q));
        }
        let m = GgmlQ8HostMatrix::from_ggml_bytes(3, 64, &raw).unwrap();
        assert_eq!(m.to_ggml_bytes(), raw);
        assert_eq!(m.d().len(), 6);
        assert_eq!(m.qs().len(), 192);
        assert!(GgmlQ8HostMatrix::from_ggml_bytes(3, 64, &raw[1..]).is_err());
        assert!(GgmlQ8HostMatrix::from_ggml_bytes(3, 48, &raw).is_err());
        assert!(GgmlQ8HostMatrix::from_ggml_bytes(0, 64, &[]).is_err());
    }

    #[test]
    fn f16_decodes_exactly() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
        assert_eq!(f16_to_f32(0x0001), 2.0_f32.powi(-24));
        assert_eq!(f16_to_f32(0x03ff), 1023.0 * 2.0_f32.powi(-24));
        assert_eq!(f16_to_f32(0x0400), 2.0_f32.powi(-14));
        assert_eq!(f16_to_f32(0x8000).to_bits(), 0x8000_0000);
        assert_eq!(f16_to_f32(0x7c00), f32::INFINITY);
        assert!(f16_to_f32(0x7e00).is_nan());
        // Every finite code against the definition.
        for bits in 0..=u16::MAX {
            let e = i32::from((bits >> 10) & 0x1f);
            let m = f64::from(bits & 0x3ff);
            if e == 0x1f {
                continue;
            }
            let mag = if e == 0 {
                m * 2.0_f64.powi(-24)
            } else {
                (1.0 + m / 1024.0) * 2.0_f64.powi(e - 15)
            };
            let want = if bits & 0x8000 == 0 { mag } else { -mag };
            assert_eq!(f64::from(f16_to_f32(bits)), want, "{bits:#06x}");
        }
    }

    fn safetensors(header: &str, data: &[u8]) -> Vec<u8> {
        let mut out = (header.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(data);
        out
    }

    fn shard(header: &str, data: &[u8]) -> Result<SafetensorsShard<Cursor<Vec<u8>>>> {
        SafetensorsShard::from_reader(Cursor::new(safetensors(header, data)))
    }

    #[test]
    fn a_valid_safetensors_shard_reads_every_nvfp4_dtype() {
        let header = r#"{"__metadata__":{"format":"pt","quant":"nvfp4"},
            "w.weight":{"dtype":"U8","shape":[2,8],"data_offsets":[0,16]},
            "w.weight_scale":{"dtype":"F8_E4M3","shape":[2,1],"data_offsets":[16,18]},
            "w.input_scale":{"dtype":"F32","shape":[],"data_offsets":[20,24]},
            "h":{"dtype":"BF16","shape":[1],"data_offsets":[18,20]},
            "e":{"dtype":"F16","shape":[2],"data_offsets":[24,28]},
            "i":{"dtype":"I8","shape":[4],"data_offsets":[28,32]}}   "#;
        let mut data: Vec<u8> = (0..16).collect();
        data.extend_from_slice(&[0x38, 0x30]);
        data.extend_from_slice(&0x3f80_u16.to_le_bytes());
        data.extend_from_slice(&0.5_f32.to_le_bytes());
        data.extend_from_slice(&[0, 0x3c, 0, 0xc0, 1, 2, 3, 4]);
        let mut s = shard(header, &data).unwrap();
        let h = s.header();
        assert_eq!(h.tensors().len(), 6);
        assert_eq!(
            h.metadata(),
            [
                (String::from("format"), String::from("pt")),
                (String::from("quant"), String::from("nvfp4"))
            ]
        );
        assert_eq!(h.tensor("w.weight").unwrap().dtype(), SafeDtype::U8);
        assert_eq!(
            h.tensor("w.weight_scale").unwrap().dtype(),
            SafeDtype::F8E4M3
        );
        assert_eq!(h.tensor("w.input_scale").unwrap().shape(), &[] as &[usize]);
        assert_eq!(
            s.read_tensor_bytes("w.input_scale").unwrap(),
            0.5_f32.to_le_bytes()
        );
        assert_eq!(s.read_tensor_range("w.weight", 3, 4).unwrap(), [3, 4, 5, 6]);
        assert_eq!(
            s.read_tensor_range("w.weight", 14, 3).unwrap_err(),
            WeightsError::Range
        );
        // The packed bytes become the NVFP4 kernel's words unchanged.
        let packed = s.read_tensor_bytes("w.weight").unwrap();
        let scales = s.read_tensor_bytes("w.weight_scale").unwrap();
        let m = nvfp4_from_safetensors(2, 16, &packed, &scales, 0.5).unwrap();
        assert_eq!(m.packed()[0], 0x0302_0100);
        assert_eq!(m.scales(), [0x38, 0x30]);
        assert!(nvfp4_from_safetensors(2, 16, &packed[1..], &scales, 0.5).is_err());
    }

    #[test]
    fn malformed_safetensors_headers_are_refused_by_name() {
        let ok = r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
        assert!(shard(ok, &[0; 8]).is_ok());
        for (header, data_len, want) in [
            (
                r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#,
                9,
                WeightsError::TrailingBytes,
            ),
            (
                r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"a":{"dtype":"F32","shape":[2],"data_offsets":[8,16]}}"#,
                16,
                WeightsError::DuplicateTensor("a".into()),
            ),
            (
                r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}}"#,
                12,
                WeightsError::Overlap("a".into(), "b".into()),
            ),
            (
                r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"b":{"dtype":"F32","shape":[1],"data_offsets":[8,12]}}"#,
                12,
                WeightsError::Gap,
            ),
            (
                r#"{"a":{"dtype":"F32","shape":[3],"data_offsets":[0,8]}}"#,
                8,
                WeightsError::ShapeBytes("a".into()),
            ),
            (
                r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,16]}}"#,
                8,
                WeightsError::OutOfBounds("a".into()),
            ),
            (
                r#"{"a":{"dtype":"F64","shape":[1],"data_offsets":[0,8]}}"#,
                8,
                WeightsError::Dtype("F64".into()),
            ),
            (
                r#"{"a":{"dtype":"F32","dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
                4,
                WeightsError::DuplicateKey("dtype".into()),
            ),
            (
                r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4],"x":1}}"#,
                4,
                WeightsError::Layout,
            ),
            (
                r#"{"a":{"dtype":"F32","shape":[1]}}"#,
                4,
                WeightsError::Layout,
            ),
            (
                r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4,8]}}"#,
                4,
                WeightsError::Layout,
            ),
            (
                r#"{"a":{"dtype":"F32","shape":[01],"data_offsets":[0,4]}}"#,
                4,
                WeightsError::Number,
            ),
            (
                r#"{"a":{"dtype":"F32","shape":[1.0],"data_offsets":[0,4]}}"#,
                4,
                WeightsError::Number,
            ),
            (
                r#"{"a":{"dtype":"F32","shape":[-1],"data_offsets":[0,4]}}"#,
                4,
                WeightsError::Number,
            ),
            (
                r#"{"a":{"dtype":"F32","shape":[1,1,1,1,1,1,1,1,1],"data_offsets":[0,4]}}"#,
                4,
                WeightsError::Rank,
            ),
            ("{\"a\u{1}\":{}}", 0, WeightsError::ControlCharacter(3)),
            (r#"{"__metadata__":{"k":1}}"#, 0, WeightsError::Layout),
            (
                r#"{"__metadata__":{"k":"a","k":"b"}}"#,
                0,
                WeightsError::DuplicateKey("k".into()),
            ),
            (
                r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}} x"#,
                4,
                WeightsError::Json(55),
            ),
            ("[]", 0, WeightsError::Layout),
            (
                r#"{"":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
                4,
                WeightsError::NameLength,
            ),
            (
                r#"{"a":{"dtype":"F32","shape":[4294967296,4294967296,4294967296],"data_offsets":[0,4]}}"#,
                4,
                WeightsError::Overflow("a".into()),
            ),
            (
                r#"{"a":{"dtype":"BF16","shape":[1],"data_offsets":[1,3]},"b":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#,
                3,
                WeightsError::Misaligned("a".into()),
            ),
        ] {
            assert_eq!(
                SafetensorsHeader::parse(header.as_bytes(), data_len),
                Err(want.clone()),
                "{header}"
            );
        }
        // Escapes decode; a lone surrogate does not.
        let escaped = r#"{"é😀\n":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
        let h = SafetensorsHeader::parse(escaped.as_bytes(), 1).unwrap();
        assert_eq!(h.tensors()[0].name(), "\u{e9}\u{1f600}\n");
        let lone = r#"{"\ud83d":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
        assert!(matches!(
            SafetensorsHeader::parse(lone.as_bytes(), 1),
            Err(WeightsError::Json(_))
        ));
        // The length field: zero, past the ceiling, past the file.
        let mut zero = 0_u64.to_le_bytes().to_vec();
        zero.extend_from_slice(b"{}");
        assert_eq!(
            SafetensorsShard::from_reader(Cursor::new(zero)).unwrap_err(),
            WeightsError::HeaderLength
        );
        let mut big = (SAFETENSORS_HEADER_BYTES_MAX as u64 + 1)
            .to_le_bytes()
            .to_vec();
        big.extend_from_slice(b"{}");
        assert_eq!(
            SafetensorsShard::from_reader(Cursor::new(big)).unwrap_err(),
            WeightsError::HeaderTooLarge
        );
        let mut past = 100_u64.to_le_bytes().to_vec();
        past.extend_from_slice(b"{}");
        assert_eq!(
            SafetensorsShard::from_reader(Cursor::new(past)).unwrap_err(),
            WeightsError::Truncated
        );
        assert_eq!(
            SafetensorsShard::from_reader(Cursor::new(vec![1, 2, 3])).unwrap_err(),
            WeightsError::Truncated
        );
    }

    #[test]
    fn safetensors_metadata_bounds_entry_count_and_detects_duplicates_in_linear_time() {
        // #23: > SAFETENSORS_METADATA_MAX metadata entries are refused rapidly.
        let entries: Vec<String> = (0..=SAFETENSORS_METADATA_MAX)
            .map(|i| format!("\"k{i}\":\"v\""))
            .collect();
        let header = format!("{{\"__metadata__\":{{{}}}}}", entries.join(","));
        let t0 = std::time::Instant::now();
        assert_eq!(
            SafetensorsHeader::parse(header.as_bytes(), 0).unwrap_err(),
            WeightsError::Resource
        );
        assert!(t0.elapsed() < std::time::Duration::from_secs(2));

        // Duplicate metadata key is still refused with DuplicateKey.
        let dup = r#"{"__metadata__":{"a":"1","b":"2","a":"3"}}"#;
        assert_eq!(
            SafetensorsHeader::parse(dup.as_bytes(), 0).unwrap_err(),
            WeightsError::DuplicateKey("a".to_owned())
        );
    }
}
