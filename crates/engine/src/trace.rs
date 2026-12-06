#![forbid(unsafe_code)]

//! Version 1 of the CPU-readable divergence trace.
//!
//! The wire order is magic, version (u32), model/backend/precision strings,
//! token count and tokens (u32), then 32 digest bytes. Each checkpoint starts
//! with tag 1, then sequence/token/pass (u32), layer, stage and layout strings,
//! dtype (u8), rank and dimensions (u32), value count (u32), and f32 values.
//! Strings have a u32 byte length and UTF-8 bytes. Layer tags 0 through 7
//! follow the declaration order below, with u32 indices or an i32 custom ID.
//! Dtype tags 0 through 3 also follow declaration order. All numbers are
//! little-endian. Tag 0 ends the stream and must be followed by physical EOF.

use std::borrow::Borrow;
use std::collections::BTreeMap;
use std::fmt::{self, Write as _};
use std::fs::File;
use std::io::{self, BufReader, Read, Write};
use std::path::Path;

use slipstone_text::go_json::quote;

const MAGIC: &[u8; 8] = b"SLIPTRC1";
const VERSION: u32 = 1;
const END: u8 = 0;
const CHECKPOINT: u8 = 1;
const MAX_STRING_BYTES: u32 = 256;
const MAX_TOKENS: u32 = 1_048_576;
const MAX_RANK: u32 = 32;
const BLOCK_WORDS: usize = 1024;

/// The largest tensor payload, in f32 elements (64 MiB).
pub const MAX_RECORD_ELEMENTS: u32 = 16_777_216;

/// Model and run identity supplied by the recorder.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TraceHeader {
    /// Name of the model.
    pub model_id: String,
    /// Name of the producing engine or backend.
    pub backend: String,
    /// Weight precision or quantization scheme.
    pub weight_precision: String,
    /// Forced token sequence used to execute the run.
    pub input_tokens: Vec<u32>,
    /// SHA-256 of the model configuration and checkpoint schema identity.
    pub config_digest: [u8; 32],
}

/// A checkpoint's location in the model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerRef {
    /// Token embedding.
    Embed,
    /// A prelude layer.
    Prelude(u32),
    /// A standard transformer layer.
    Layer(u32),
    /// A recurrent block at the given iteration.
    Core {
        /// Recurrent iteration.
        iter: u32,
        /// Block within the iteration.
        block: u32,
    },
    /// A coda layer.
    Coda(u32),
    /// Final normalization.
    FinalNorm,
    /// Logits projection.
    Logits,
    /// Engine-defined location.
    Custom(i32),
}

impl fmt::Display for LayerRef {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Embed => out.write_str("embed"),
            Self::Prelude(index) => write!(out, "prelude[{index}]"),
            Self::Layer(index) => write!(out, "layer[{index}]"),
            Self::Core { iter, block } => write!(out, "core[{iter},{block}]"),
            Self::Coda(index) => write!(out, "coda[{index}]"),
            Self::FinalNorm => out.write_str("final_norm"),
            Self::Logits => out.write_str("logits"),
            Self::Custom(index) => write!(out, "custom[{index}]"),
        }
    }
}

impl LayerRef {
    fn write(self, out: &mut impl Write) -> io::Result<()> {
        let tag = match self {
            Self::Embed => 0,
            Self::Prelude(_) => 1,
            Self::Layer(_) => 2,
            Self::Core { .. } => 3,
            Self::Coda(_) => 4,
            Self::FinalNorm => 5,
            Self::Logits => 6,
            Self::Custom(_) => 7,
        };
        out.write_all(&[tag])?;
        match self {
            Self::Prelude(index) | Self::Layer(index) | Self::Coda(index) => {
                out.write_all(&index.to_le_bytes())
            }
            Self::Core { iter, block } => {
                out.write_all(&iter.to_le_bytes())?;
                out.write_all(&block.to_le_bytes())
            }
            Self::Custom(index) => out.write_all(&index.to_le_bytes()),
            Self::Embed | Self::FinalNorm | Self::Logits => Ok(()),
        }
    }

    fn read(input: &mut impl Read) -> Result<Self, TraceError> {
        let [tag] = read_bytes(input, "layer tag")?;
        Ok(match tag {
            0 => Self::Embed,
            1 => Self::Prelude(read_u32(input, "prelude index")?),
            2 => Self::Layer(read_u32(input, "layer index")?),
            3 => Self::Core {
                iter: read_u32(input, "core iteration")?,
                block: read_u32(input, "core block")?,
            },
            4 => Self::Coda(read_u32(input, "coda index")?),
            5 => Self::FinalNorm,
            6 => Self::Logits,
            7 => Self::Custom(i32::from_le_bytes(read_bytes(input, "custom layer index")?)),
            _ => return Err(invalid(format!("invalid layer tag {tag}"))),
        })
    }
}

/// The tensor's source dtype. The wire payload always uses f32.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum TraceDtype {
    /// IEEE-754 binary32.
    F32 = 0,
    /// IEEE-754 binary64.
    F64 = 1,
    /// bfloat16.
    Bf16 = 2,
    /// IEEE-754 binary16.
    F16 = 3,
}

impl fmt::Display for TraceDtype {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        out.write_str(match self {
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::Bf16 => "bf16",
            Self::F16 => "f16",
        })
    }
}

impl TraceDtype {
    fn read(input: &mut impl Read) -> Result<Self, TraceError> {
        let [tag] = read_bytes(input, "dtype tag")?;
        match tag {
            0 => Ok(Self::F32),
            1 => Ok(Self::F64),
            2 => Ok(Self::Bf16),
            3 => Ok(Self::F16),
            _ => Err(invalid(format!("invalid dtype tag {tag}"))),
        }
    }
}

/// Borrowed metadata for recording a checkpoint without building an owned record.
#[derive(Clone, Copy, Debug)]
pub struct CheckpointMeta<'a> {
    /// Position in the forced token sequence.
    pub token_pos: u32,
    /// Pass within the token, or zero for a standard forward pass.
    pub pass_index: u32,
    /// Model layer.
    pub layer: LayerRef,
    /// Semantic stage of the tensor.
    pub stage: &'a str,
    /// Logical layout of the flattened payload.
    pub layout: &'a str,
    /// Source dtype of the payload.
    pub dtype: TraceDtype,
    /// Logical tensor dimensions, slowest-changing axis first. [] is a scalar.
    pub shape: &'a [u32],
}

/// A decoded checkpoint in sequence order.
#[derive(Clone, Debug, PartialEq)]
pub struct CheckpointRecord {
    /// Consecutive record number, starting at zero.
    pub seq_index: u32,
    /// Position in the forced token sequence.
    pub token_pos: u32,
    /// Pass within the token.
    pub pass_index: u32,
    /// Model layer.
    pub layer: LayerRef,
    /// Semantic stage of the tensor.
    pub stage: String,
    /// Logical layout of the flattened payload.
    pub layout: String,
    /// Source dtype.
    pub dtype: TraceDtype,
    /// Logical tensor dimensions.
    pub shape: Vec<u32>,
    /// Payload in row-major coordinate order for the supplied shape.
    pub values: Vec<f32>,
}

/// Failure to write, read or compare traces.
#[derive(Debug)]
pub enum TraceError {
    /// The underlying stream failed.
    Io(io::Error),
    /// A format invariant was violated.
    InvalidFormat(String),
    /// The comparison policy is invalid.
    InvalidPolicy(&'static str),
    /// A comparison input failed.
    Input {
        /// Input role, reference or candidate.
        side: &'static str,
        /// The cause of the failure.
        source: Box<Self>,
    },
}

impl fmt::Display for TraceError {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => error.fmt(out),
            Self::InvalidFormat(detail) => write!(out, "invalid trace: {detail}"),
            Self::InvalidPolicy(detail) => write!(out, "invalid comparison policy: {detail}"),
            Self::Input { side, source } => write!(out, "{side}: {source}"),
        }
    }
}

impl std::error::Error for TraceError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::Input { source, .. } => Some(source),
            Self::InvalidFormat(_) | Self::InvalidPolicy(_) => None,
        }
    }
}

impl From<io::Error> for TraceError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

fn invalid(detail: impl Into<String>) -> TraceError {
    TraceError::InvalidFormat(detail.into())
}

fn input_error(side: &'static str, source: TraceError) -> TraceError {
    TraceError::Input {
        side,
        source: Box::new(source),
    }
}

fn bounded_len(length: usize, limit: u32, field: &str) -> Result<u32, TraceError> {
    u32::try_from(length)
        .ok()
        .filter(|&count| count <= limit)
        .ok_or_else(|| invalid(format!("{field} length {length} exceeds limit {limit}")))
}

fn shape_count(shape: &[u32]) -> Result<u32, TraceError> {
    if shape.contains(&0) {
        return Ok(0);
    }
    shape.iter().try_fold(1_u32, |product, &dim| {
        product
            .checked_mul(dim)
            .ok_or_else(|| invalid("shape product overflows u32"))
    })
}

fn validate_shape(shape: &[u32], count: u32) -> Result<(), TraceError> {
    let product = shape_count(shape)?;
    if product != count {
        return Err(invalid(format!(
            "shape {shape:?} describes {product} values, found {count}"
        )));
    }
    Ok(())
}

fn write_string(out: &mut impl Write, text: &str, len: u32) -> io::Result<()> {
    out.write_all(&len.to_le_bytes())?;
    out.write_all(text.as_bytes())
}

fn write_words(
    out: &mut impl Write,
    mut words: impl ExactSizeIterator<Item = [u8; 4]>,
) -> io::Result<()> {
    let mut block = [[0; 4]; BLOCK_WORDS];
    while words.len() != 0 {
        let filled = words.len().min(block.len());
        let bytes = block.get_mut(..filled).unwrap_or_default();
        for (slot, word) in bytes.iter_mut().zip(words.by_ref()) {
            *slot = word;
        }
        out.write_all(bytes.as_flattened())?;
    }
    Ok(())
}

fn read_exact(input: &mut impl Read, bytes: &mut [u8], field: &str) -> Result<(), TraceError> {
    input.read_exact(bytes).map_err(|error| {
        if error.kind() == io::ErrorKind::UnexpectedEof {
            invalid(format!("truncated {field}"))
        } else {
            error.into()
        }
    })
}

fn read_bytes<const N: usize>(input: &mut impl Read, field: &str) -> Result<[u8; N], TraceError> {
    let mut bytes = [0; N];
    read_exact(input, &mut bytes, field)?;
    Ok(bytes)
}

fn read_u32(input: &mut impl Read, field: &str) -> Result<u32, TraceError> {
    Ok(u32::from_le_bytes(read_bytes(input, field)?))
}

fn read_count(input: &mut impl Read, limit: u32, field: &str) -> Result<u32, TraceError> {
    let count = read_u32(input, field)?;
    if count > limit {
        return Err(invalid(format!("{field} {count} exceeds limit {limit}")));
    }
    Ok(count)
}

fn read_string(input: &mut impl Read, field: &str) -> Result<String, TraceError> {
    let len = read_count(input, MAX_STRING_BYTES, field)?;
    let mut bytes = vec![0; len as usize];
    read_exact(input, &mut bytes, field)?;
    String::from_utf8(bytes).map_err(|_| invalid(format!("invalid UTF-8 in {field}")))
}

fn read_words<T>(
    input: &mut impl Read,
    count: u32,
    field: &str,
    decode: fn([u8; 4]) -> T,
) -> Result<Vec<T>, TraceError> {
    let mut block = [[0; 4]; BLOCK_WORDS];
    let mut remaining = count as usize;
    let mut values = Vec::with_capacity(remaining.min(BLOCK_WORDS));
    while remaining != 0 {
        let consumed = remaining.min(block.len());
        let words = block
            .get_mut(..consumed)
            .ok_or_else(|| invalid("word block out of bounds"))?;
        read_exact(input, words.as_flattened_mut(), field)?;
        values.extend(words.iter().copied().map(decode));
        remaining = remaining.saturating_sub(consumed);
    }
    Ok(values)
}

/// An opt-in engine probe. With an `Option<&mut dyn TraceSink>`, guard both
/// metadata construction and any tensor materialization behind the `Some` branch.
pub trait TraceSink {
    /// Record a checkpoint from values already converted to f32.
    ///
    /// # Errors
    ///
    /// Returns an error if the metadata or values cannot be recorded.
    fn record(&mut self, meta: CheckpointMeta<'_>, values: &[f32]) -> Result<(), TraceError>;

    /// Record a checkpoint directly from f64 source values.
    ///
    /// # Errors
    ///
    /// Returns an error if the metadata or values cannot be recorded.
    fn record_f64(&mut self, meta: CheckpointMeta<'_>, values: &[f64]) -> Result<(), TraceError>;
}

/// Streaming trace writer. Call [`Self::finish`] explicitly to seal the trace.
#[derive(Debug)]
pub struct TraceWriter<W> {
    out: W,
    next_seq: u32,
    failed: bool,
}

impl<W: Write> TraceWriter<W> {
    /// Validate and write the header.
    ///
    /// # Errors
    ///
    /// Returns an error if the header exceeds a format limit or the stream fails.
    pub fn new(mut out: W, header: impl Borrow<TraceHeader>) -> Result<Self, TraceError> {
        let header = header.borrow();
        let model = bounded_len(header.model_id.len(), MAX_STRING_BYTES, "model ID")?;
        let backend = bounded_len(header.backend.len(), MAX_STRING_BYTES, "backend")?;
        let precision = bounded_len(header.weight_precision.len(), MAX_STRING_BYTES, "precision")?;
        let tokens = bounded_len(header.input_tokens.len(), MAX_TOKENS, "token count")?;
        out.write_all(MAGIC)?;
        out.write_all(&VERSION.to_le_bytes())?;
        write_string(&mut out, &header.model_id, model)?;
        write_string(&mut out, &header.backend, backend)?;
        write_string(&mut out, &header.weight_precision, precision)?;
        out.write_all(&tokens.to_le_bytes())?;
        write_words(
            &mut out,
            header.input_tokens.iter().map(|t| t.to_le_bytes()),
        )?;
        out.write_all(&header.config_digest)?;
        Ok(Self {
            out,
            next_seq: 0,
            failed: false,
        })
    }

    /// Append a checkpoint, preserving the source dtype in `meta`.
    ///
    /// # Errors
    ///
    /// Returns an error on invalid metadata, a format limit or a stream failure.
    pub fn record(&mut self, meta: CheckpointMeta<'_>, values: &[f32]) -> Result<(), TraceError> {
        self.record_values(meta, values.iter().map(|value| value.to_le_bytes()))
    }

    /// Append f64 source values, rounding to the wire's f32 representation.
    /// The stored dtype is always [`TraceDtype::F64`].
    ///
    /// # Errors
    ///
    /// Returns an error on invalid metadata, a format limit or a stream failure.
    #[allow(
        clippy::cast_possible_truncation,
        reason = "the trace format stores f32 payloads"
    )]
    pub fn record_f64(
        &mut self,
        mut meta: CheckpointMeta<'_>,
        values: &[f64],
    ) -> Result<(), TraceError> {
        meta.dtype = TraceDtype::F64;
        self.record_values(
            meta,
            values.iter().map(|&value| (value as f32).to_le_bytes()),
        )
    }

    fn record_values(
        &mut self,
        meta: CheckpointMeta<'_>,
        values: impl ExactSizeIterator<Item = [u8; 4]>,
    ) -> Result<(), TraceError> {
        if self.failed {
            return Err(invalid("writer cannot continue after an I/O error"));
        }
        let next_seq = self
            .next_seq
            .checked_add(1)
            .ok_or_else(|| invalid("checkpoint count exceeds u32"))?;
        let stage = bounded_len(meta.stage.len(), MAX_STRING_BYTES, "stage")?;
        let layout = bounded_len(meta.layout.len(), MAX_STRING_BYTES, "layout")?;
        let rank = bounded_len(meta.shape.len(), MAX_RANK, "rank")?;
        let count = bounded_len(values.len(), MAX_RECORD_ELEMENTS, "value count")?;
        validate_shape(meta.shape, count)?;

        // From this point an error can leave a partial checkpoint on the stream.
        self.failed = true;
        self.out.write_all(&[CHECKPOINT])?;
        self.out.write_all(&self.next_seq.to_le_bytes())?;
        self.out.write_all(&meta.token_pos.to_le_bytes())?;
        self.out.write_all(&meta.pass_index.to_le_bytes())?;
        meta.layer.write(&mut self.out)?;
        write_string(&mut self.out, meta.stage, stage)?;
        write_string(&mut self.out, meta.layout, layout)?;
        self.out.write_all(&[meta.dtype as u8])?;
        self.out.write_all(&rank.to_le_bytes())?;
        write_words(
            &mut self.out,
            meta.shape.iter().map(|dim| dim.to_le_bytes()),
        )?;
        self.out.write_all(&count.to_le_bytes())?;
        write_words(&mut self.out, values)?;
        self.next_seq = next_seq;
        self.failed = false;
        Ok(())
    }

    /// Write the EOF sentinel, flush the stream and return the checkpoint count.
    ///
    /// # Errors
    ///
    /// Returns an error after a partial checkpoint or on a stream failure.
    pub fn finish(mut self) -> Result<u32, TraceError> {
        if self.failed {
            return Err(invalid("writer cannot seal a partial checkpoint"));
        }
        self.out.write_all(&[END])?;
        self.out.flush()?;
        Ok(self.next_seq)
    }
}

impl<W: Write> TraceSink for TraceWriter<W> {
    fn record(&mut self, meta: CheckpointMeta<'_>, values: &[f32]) -> Result<(), TraceError> {
        Self::record(self, meta, values)
    }

    fn record_f64(&mut self, meta: CheckpointMeta<'_>, values: &[f64]) -> Result<(), TraceError> {
        Self::record_f64(self, meta, values)
    }
}

/// Streaming reader. Consume through [`Self::next_record`] returning `None`
/// to verify the EOF sentinel and absence of trailing bytes.
#[derive(Debug)]
pub struct TraceReader<R> {
    input: R,
    header: TraceHeader,
    next_seq: u32,
    state: ReaderState,
}

#[derive(Clone, Copy, Debug)]
enum ReaderState {
    Reading,
    Finished,
    Failed,
}

impl<R: Read> TraceReader<R> {
    /// Read and validate the trace header.
    ///
    /// # Errors
    ///
    /// Returns an error if the header is invalid or cannot be read.
    pub fn open(mut input: R) -> Result<Self, TraceError> {
        if read_bytes(&mut input, "magic")? != *MAGIC {
            return Err(invalid("bad magic (expected SLIPTRC1)"));
        }
        let version = read_u32(&mut input, "version")?;
        if version != VERSION {
            return Err(invalid(format!("unsupported version {version}")));
        }
        let model_id = read_string(&mut input, "model ID")?;
        let backend = read_string(&mut input, "backend")?;
        let weight_precision = read_string(&mut input, "weight precision")?;
        let count = read_count(&mut input, MAX_TOKENS, "token count")?;
        let input_tokens = read_words(&mut input, count, "tokens", u32::from_le_bytes)?;
        let config_digest = read_bytes(&mut input, "config digest")?;
        Ok(Self {
            input,
            header: TraceHeader {
                model_id,
                backend,
                weight_precision,
                input_tokens,
                config_digest,
            },
            next_seq: 0,
            state: ReaderState::Reading,
        })
    }

    /// Header of the trace.
    pub const fn header(&self) -> &TraceHeader {
        &self.header
    }

    /// Read the next checkpoint, or verify and return the end of the trace.
    ///
    /// # Errors
    ///
    /// Returns an error on malformed input, a missing sentinel, trailing
    /// data or a stream failure. The reader remains failed after an error.
    pub fn next_record(&mut self) -> Result<Option<CheckpointRecord>, TraceError> {
        match self.state {
            ReaderState::Finished => return Ok(None),
            ReaderState::Failed => return Err(invalid("reader cannot continue after an error")),
            ReaderState::Reading => {}
        }
        self.state = ReaderState::Failed;
        let [tag] = read_bytes(
            &mut self.input,
            "checkpoint tag (expected record or EOF sentinel)",
        )?;
        let record = match tag {
            END => {
                let mut extra = self.input.by_ref().take(1);
                if io::copy(&mut extra, &mut io::sink())? != 0 {
                    return Err(invalid("trailing bytes after EOF sentinel"));
                }
                self.state = ReaderState::Finished;
                None
            }
            CHECKPOINT => {
                let record = self.read_checkpoint()?;
                self.state = ReaderState::Reading;
                Some(record)
            }
            _ => return Err(invalid(format!("invalid checkpoint tag {tag}"))),
        };
        Ok(record)
    }

    fn read_checkpoint(&mut self) -> Result<CheckpointRecord, TraceError> {
        let input = &mut self.input;
        let seq_index = read_u32(input, "sequence index")?;
        if seq_index != self.next_seq {
            return Err(invalid(format!(
                "expected sequence index {}, found {seq_index}",
                self.next_seq
            )));
        }
        let next_seq = seq_index
            .checked_add(1)
            .ok_or_else(|| invalid("checkpoint count exceeds u32"))?;
        let token_pos = read_u32(input, "token position")?;
        let pass_index = read_u32(input, "pass index")?;
        let layer = LayerRef::read(input)?;
        let stage = read_string(input, "stage")?;
        let layout = read_string(input, "layout")?;
        let dtype = TraceDtype::read(input)?;
        let rank = read_count(input, MAX_RANK, "rank")?;
        let shape = read_words(input, rank, "shape", u32::from_le_bytes)?;
        let count = read_count(input, MAX_RECORD_ELEMENTS, "value count")?;
        validate_shape(&shape, count)?;
        let values = read_words(input, count, "values", f32::from_le_bytes)?;
        self.next_seq = next_seq;
        Ok(CheckpointRecord {
            seq_index,
            token_pos,
            pass_index,
            layer,
            stage,
            layout,
            dtype,
            shape,
            values,
        })
    }
}

/// Convert a row-major flat index into coordinates, slowest-changing axis
/// first. Returns `None` for an index outside the shape or any zero axis.
#[must_use]
pub fn flat_to_coords(mut index: usize, shape: &[u32]) -> Option<Vec<u32>> {
    let mut coords = Vec::with_capacity(shape.len());
    for &dim in shape.iter().rev() {
        let dim = dim as usize;
        coords.push(u32::try_from(index.checked_rem(dim)?).ok()?);
        index = index.checked_div(dim)?;
    }
    coords.reverse();
    (index == 0).then_some(coords)
}

/// Treatment of NaN and infinity in tensor payloads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NanPolicy {
    /// A NaN or infinity on either side fails the element.
    #[default]
    RejectAny,
    /// NaNs match each other and infinities match when their signs agree.
    MatchExact,
}

/// Thresholds and identity requirements for comparison.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ComparePolicy {
    /// Absolute component of the per-element tolerance.
    pub abs_tol: f64,
    /// Relative component of the tolerance, scaled by the reference value.
    pub rel_tol: f64,
    /// Optional cosine similarity floor in [-1, 1].
    pub min_cosine: Option<f64>,
    /// Policy for NaN and infinity.
    pub nan_policy: NanPolicy,
    /// Require identical config digests.
    pub require_same_config_digest: bool,
    /// Require identical forced tokens.
    pub require_same_tokens: bool,
}

impl Default for ComparePolicy {
    fn default() -> Self {
        Self {
            abs_tol: 1e-4,
            rel_tol: 1e-3,
            min_cosine: None,
            nan_policy: NanPolicy::RejectAny,
            require_same_config_digest: true,
            require_same_tokens: true,
        }
    }
}

impl ComparePolicy {
    /// Check that tolerances are finite and nonnegative and the cosine floor
    /// lies in its valid range.
    ///
    /// # Errors
    ///
    /// Returns an error for an invalid threshold.
    pub fn validate(&self) -> Result<(), TraceError> {
        if !self.abs_tol.is_finite() || self.abs_tol < 0.0 {
            return Err(TraceError::InvalidPolicy(
                "absolute tolerance must be finite and nonnegative",
            ));
        }
        if !self.rel_tol.is_finite() || self.rel_tol < 0.0 {
            return Err(TraceError::InvalidPolicy(
                "relative tolerance must be finite and nonnegative",
            ));
        }
        if self
            .min_cosine
            .is_some_and(|value| !(-1.0..=1.0).contains(&value))
        {
            return Err(TraceError::InvalidPolicy("cosine floor must be in [-1, 1]"));
        }
        Ok(())
    }
}

/// Why a tensor element failed comparison.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ElementFailure {
    /// Error exceeded the combined absolute and relative tolerance.
    Tolerance,
    /// The nonfinite values were rejected by the NaN policy.
    NonFinite,
}

impl fmt::Display for ElementFailure {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        out.write_str(match self {
            Self::Tolerance => "tolerance exceeded",
            Self::NonFinite => "nonfinite value rejected",
        })
    }
}

/// The first failing element within a checkpoint.
#[derive(Clone, Debug, PartialEq)]
pub struct ElementDiff {
    /// Flat index in the payload.
    pub flat_index: usize,
    /// Coordinate in each axis of the tensor.
    pub coords: Vec<u32>,
    /// Reference value.
    pub reference: f64,
    /// Candidate value.
    pub candidate: f64,
    /// Absolute error, defined for finite pairs.
    pub abs_err: Option<f64>,
    /// Relative error, defined for finite pairs.
    pub rel_err: Option<f64>,
    /// Rule that rejected the element.
    pub reason: ElementFailure,
}

/// Metrics for a matched pair of checkpoints.
///
/// Numeric metrics use only pairs in which both values are finite. A pair
/// of zero vectors (also covering an empty finite subset) has cosine 1.
/// A zero vector paired with a nonzero vector has cosine 0.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CheckpointStats {
    /// Largest absolute error, or zero without finite pairs.
    pub max_abs_err: f64,
    /// First index attaining the largest absolute error, if a finite pair exists.
    pub max_abs_index: Option<usize>,
    /// Coordinates at `max_abs_index`.
    pub max_abs_coords: Option<Vec<u32>>,
    /// Reference value at `max_abs_index`.
    pub ref_at_max: Option<f64>,
    /// Candidate value at `max_abs_index`.
    pub cand_at_max: Option<f64>,
    /// Largest relative error, or zero without finite pairs.
    pub max_rel_err: f64,
    /// Root mean squared error, or zero without finite pairs.
    pub rmse: f64,
    /// Cosine similarity of the finite pairs.
    pub cosine_sim: f64,
    /// Number of reference NaNs.
    pub nan_ref: u32,
    /// Number of candidate NaNs.
    pub nan_cand: u32,
    /// Number of reference infinities.
    pub inf_ref: u32,
    /// Number of candidate infinities.
    pub inf_cand: u32,
    /// First element violating tolerance or the NaN policy.
    pub first_failing_element: Option<ElementDiff>,
    /// Whether the element and cosine checks passed.
    pub passed: bool,
}

#[derive(Default)]
struct FiniteSums {
    count: u32,
    sq_err: f64,
    dot: f64,
    sq_ref: f64,
    sq_cand: f64,
}

impl FiniteSums {
    fn observe(&mut self, reference: f64, candidate: f64, abs_err: f64) {
        self.count = self.count.saturating_add(1);
        self.sq_err = abs_err.mul_add(abs_err, self.sq_err);
        self.dot = reference.mul_add(candidate, self.dot);
        self.sq_ref = reference.mul_add(reference, self.sq_ref);
        self.sq_cand = candidate.mul_add(candidate, self.sq_cand);
    }

    #[allow(
        clippy::arithmetic_side_effects,
        reason = "finite f32 inputs and the payload limit bound every f64 intermediate"
    )]
    fn cosine(&self, max_abs_err: f64) -> f64 {
        if max_abs_err == 0.0 {
            return 1.0;
        }
        let product = self.sq_ref * self.sq_cand;
        if product == 0.0 {
            return 0.0;
        }
        (self.dot / product.sqrt()).clamp(-1.0, 1.0)
    }
}

#[allow(
    clippy::arithmetic_side_effects,
    reason = "payloads are bounded f32 pairs promoted to f64 and policy thresholds are validated"
)]
fn compare_checkpoint(
    reference: &CheckpointRecord,
    candidate: &CheckpointRecord,
    policy: &ComparePolicy,
) -> CheckpointStats {
    let mut stats = CheckpointStats::default();
    let mut sums = FiniteSums::default();
    for (index, (&r, &c)) in reference.values.iter().zip(&candidate.values).enumerate() {
        let (r, c) = (f64::from(r), f64::from(c));
        let (failure, abs_err, rel_err) = if r.is_finite() && c.is_finite() {
            let abs_err = (c - r).abs();
            let rel_err = abs_err / r.abs().max(1e-12);
            sums.observe(r, c, abs_err);
            if stats.max_abs_index.is_none() || abs_err > stats.max_abs_err {
                stats.max_abs_err = abs_err;
                stats.max_abs_index = Some(index);
                stats.ref_at_max = Some(r);
                stats.cand_at_max = Some(c);
            }
            stats.max_rel_err = stats.max_rel_err.max(rel_err);
            let exceeds = abs_err > policy.abs_tol + policy.rel_tol * r.abs();
            (
                exceeds.then_some(ElementFailure::Tolerance),
                Some(abs_err),
                Some(rel_err),
            )
        } else {
            stats.nan_ref += u32::from(r.is_nan());
            stats.nan_cand += u32::from(c.is_nan());
            stats.inf_ref += u32::from(r.is_infinite());
            stats.inf_cand += u32::from(c.is_infinite());
            let matches = policy.nan_policy == NanPolicy::MatchExact
                && ((r.is_nan() && c.is_nan()) || r.to_bits() == c.to_bits());
            ((!matches).then_some(ElementFailure::NonFinite), None, None)
        };
        if stats.first_failing_element.is_none()
            && let Some(reason) = failure
        {
            stats.first_failing_element = Some(ElementDiff {
                flat_index: index,
                coords: flat_to_coords(index, &reference.shape).unwrap_or_default(),
                reference: r,
                candidate: c,
                abs_err,
                rel_err,
                reason,
            });
        }
    }
    stats.max_abs_coords = stats
        .max_abs_index
        .and_then(|index| flat_to_coords(index, &reference.shape));
    stats.rmse = (sums.sq_err / f64::from(sums.count.max(1))).sqrt();
    stats.cosine_sim = sums.cosine(stats.max_abs_err);
    stats.passed = stats.first_failing_element.is_none()
        && policy
            .min_cosine
            .is_none_or(|floor| stats.cosine_sim >= floor);
    stats
}

/// The numeric rule that first failed at a matching checkpoint.
#[derive(Clone, Debug, PartialEq)]
pub enum DivergenceReason {
    /// The first failing element.
    Element(ElementDiff),
    /// The whole tensor fell below the cosine floor.
    Cosine {
        /// Measured similarity.
        actual: f64,
        /// Required similarity.
        minimum: f64,
    },
}

/// The first matching checkpoint that failed a numeric rule.
#[derive(Clone, Debug, PartialEq)]
pub struct DivergenceHit {
    /// Position of the checkpoint in the file.
    pub seq_index: u32,
    /// Position in the forced token sequence.
    pub token_pos: u32,
    /// Pass within the token.
    pub pass_index: u32,
    /// Model layer.
    pub layer: LayerRef,
    /// Semantic stage.
    pub stage: String,
    /// Numeric failure at the checkpoint.
    pub reason: DivergenceReason,
}

/// Header or checkpoint identity differed, so pairing could not continue.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StructuralMismatch {
    /// Position of the mismatch, absent for a header difference.
    pub seq_index: Option<u32>,
    /// Field that differed.
    pub field: &'static str,
    /// Reference witness.
    pub reference: String,
    /// Candidate witness.
    pub candidate: String,
}

/// Aggregate of all paired checkpoints with the same stage name.
#[derive(Clone, Debug, PartialEq)]
pub struct StageSummary {
    /// Checkpoints compared at this stage.
    pub checkpoints: u32,
    /// Checkpoints that failed at this stage.
    pub failed: u32,
    /// Worst absolute error.
    pub max_abs_err: f64,
    /// Worst relative error.
    pub max_rel_err: f64,
    /// Worst root mean squared error.
    pub max_rmse: f64,
    /// Lowest cosine similarity.
    pub min_cosine: f64,
    /// Total NaNs on the reference side.
    pub nan_ref: u64,
    /// Total NaNs on the candidate side.
    pub nan_cand: u64,
    /// Total infinities on the reference side.
    pub inf_ref: u64,
    /// Total infinities on the candidate side.
    pub inf_cand: u64,
}

impl Default for StageSummary {
    fn default() -> Self {
        Self {
            checkpoints: 0,
            failed: 0,
            max_abs_err: 0.0,
            max_rel_err: 0.0,
            max_rmse: 0.0,
            min_cosine: 1.0,
            nan_ref: 0,
            nan_cand: 0,
            inf_ref: 0,
            inf_cand: 0,
        }
    }
}

impl StageSummary {
    fn observe(&mut self, stats: &CheckpointStats) {
        self.checkpoints = self.checkpoints.saturating_add(1);
        self.failed = self.failed.saturating_add(u32::from(!stats.passed));
        self.max_abs_err = self.max_abs_err.max(stats.max_abs_err);
        self.max_rel_err = self.max_rel_err.max(stats.max_rel_err);
        self.max_rmse = self.max_rmse.max(stats.rmse);
        self.min_cosine = self.min_cosine.min(stats.cosine_sim);
        self.nan_ref = self.nan_ref.saturating_add(u64::from(stats.nan_ref));
        self.nan_cand = self.nan_cand.saturating_add(u64::from(stats.nan_cand));
        self.inf_ref = self.inf_ref.saturating_add(u64::from(stats.inf_ref));
        self.inf_cand = self.inf_cand.saturating_add(u64::from(stats.inf_cand));
    }
}

/// Streaming comparison result. Memory is bounded by the current pair of
/// records, the headers, and one summary per distinct stage name.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CompareReport {
    /// Number of paired checkpoints compared numerically.
    pub checkpoints_compared: u32,
    /// Number of paired checkpoints that failed numerically.
    pub failed_checkpoints: u32,
    /// First numeric divergence in sequence order.
    pub first_divergence: Option<DivergenceHit>,
    /// First structural mismatch, if pairing stopped early.
    pub structural_mismatch: Option<StructuralMismatch>,
    /// Aggregates in lexicographic stage order.
    pub stages: BTreeMap<String, StageSummary>,
}

impl CompareReport {
    /// True if every checkpoint passed and both traces ended together.
    #[must_use]
    pub const fn passed(&self) -> bool {
        self.first_divergence.is_none() && self.structural_mismatch.is_none()
    }

    fn observe(
        &mut self,
        record: &CheckpointRecord,
        stats: &CheckpointStats,
        policy: &ComparePolicy,
    ) {
        self.checkpoints_compared = self.checkpoints_compared.saturating_add(1);
        // Repeated stage names are the common case; avoid allocating for those.
        if let Some(stage) = self.stages.get_mut(&record.stage) {
            stage.observe(stats);
        } else {
            let mut stage = StageSummary::default();
            stage.observe(stats);
            self.stages.insert(record.stage.clone(), stage);
        }
        if !stats.passed {
            self.failed_checkpoints = self.failed_checkpoints.saturating_add(1);
            if self.first_divergence.is_none() {
                let reason = if let Some(element) = &stats.first_failing_element {
                    DivergenceReason::Element(element.clone())
                } else if let Some(minimum) = policy.min_cosine {
                    DivergenceReason::Cosine {
                        actual: stats.cosine_sim,
                        minimum,
                    }
                } else {
                    return;
                };
                self.first_divergence = Some(DivergenceHit {
                    seq_index: record.seq_index,
                    token_pos: record.token_pos,
                    pass_index: record.pass_index,
                    layer: record.layer,
                    stage: record.stage.clone(),
                    reason,
                });
            }
        }
    }
}

/// Format a config digest as lowercase hexadecimal.
#[must_use]
pub fn digest_hex(digest: &[u8; 32]) -> String {
    let mut out = String::with_capacity(64);
    for byte in digest {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

fn header_mismatch(
    reference: &TraceHeader,
    candidate: &TraceHeader,
    policy: &ComparePolicy,
) -> Option<StructuralMismatch> {
    if policy.require_same_config_digest && reference.config_digest != candidate.config_digest {
        return Some(StructuralMismatch {
            seq_index: None,
            field: "config_digest",
            reference: digest_hex(&reference.config_digest),
            candidate: digest_hex(&candidate.config_digest),
        });
    }
    if policy.require_same_tokens && reference.input_tokens != candidate.input_tokens {
        let first = reference
            .input_tokens
            .iter()
            .zip(&candidate.input_tokens)
            .position(|(r, c)| r != c)
            .unwrap_or_else(|| {
                reference
                    .input_tokens
                    .len()
                    .min(candidate.input_tokens.len())
            });
        let witness = |tokens: &[u32]| match tokens.get(first) {
            Some(token) => format!("token[{first}] = {token} ({} total)", tokens.len()),
            None => format!("missing token[{first}] ({} total)", tokens.len()),
        };
        return Some(StructuralMismatch {
            seq_index: None,
            field: "input_tokens",
            reference: witness(&reference.input_tokens),
            candidate: witness(&candidate.input_tokens),
        });
    }
    None
}

fn checkpoint_mismatch(
    reference: &CheckpointRecord,
    candidate: &CheckpointRecord,
) -> Option<StructuralMismatch> {
    fn differ<T: fmt::Debug + PartialEq>(
        field: &'static str,
        seq_index: u32,
        reference: &T,
        candidate: &T,
    ) -> Option<StructuralMismatch> {
        (reference != candidate).then(|| StructuralMismatch {
            seq_index: Some(seq_index),
            field,
            reference: format!("{reference:?}"),
            candidate: format!("{candidate:?}"),
        })
    }
    let seq = reference.seq_index;
    differ("token_pos", seq, &reference.token_pos, &candidate.token_pos)
        .or_else(|| {
            differ(
                "pass_index",
                seq,
                &reference.pass_index,
                &candidate.pass_index,
            )
        })
        .or_else(|| differ("layer", seq, &reference.layer, &candidate.layer))
        .or_else(|| differ("stage", seq, &reference.stage, &candidate.stage))
        .or_else(|| differ("layout", seq, &reference.layout, &candidate.layout))
        .or_else(|| differ("shape", seq, &reference.shape, &candidate.shape))
}

/// Compare two trace streams, retaining the first failure and stage summaries.
///
/// # Errors
///
/// Returns an error on malformed input, an invalid policy or a stream failure.
pub fn compare_readers(
    reference: impl Read,
    candidate: impl Read,
    policy: &ComparePolicy,
) -> Result<CompareReport, TraceError> {
    compare_readers_with(reference, candidate, policy, |_, _, _| {})
}

/// Compare two trace streams and visit each pair that was compared numerically,
/// including pairs after the first numeric divergence. The callback borrows
/// the current records and their full metrics for the duration of the call.
///
/// # Errors
///
/// Returns an error on malformed input, an invalid policy or a stream failure.
pub fn compare_readers_with(
    reference: impl Read,
    candidate: impl Read,
    policy: &ComparePolicy,
    mut visit: impl FnMut(&CheckpointRecord, &CheckpointRecord, &CheckpointStats),
) -> Result<CompareReport, TraceError> {
    policy.validate()?;
    let mut reference = TraceReader::open(reference).map_err(|e| input_error("reference", e))?;
    let mut candidate = TraceReader::open(candidate).map_err(|e| input_error("candidate", e))?;
    let mut report = CompareReport {
        structural_mismatch: header_mismatch(reference.header(), candidate.header(), policy),
        ..CompareReport::default()
    };
    while report.structural_mismatch.is_none() {
        let r = reference
            .next_record()
            .map_err(|e| input_error("reference", e))?;
        let c = candidate
            .next_record()
            .map_err(|e| input_error("candidate", e))?;
        match (r, c) {
            (None, None) => break,
            (Some(r), Some(c)) => {
                report.structural_mismatch = checkpoint_mismatch(&r, &c);
                if report.structural_mismatch.is_none() {
                    let stats = compare_checkpoint(&r, &c, policy);
                    visit(&r, &c, &stats);
                    report.observe(&r, &stats, policy);
                }
            }
            (r, c) => {
                let witness = |record: Option<CheckpointRecord>| match record {
                    Some(record) => format!(
                        "checkpoint {} ({}, {:?})",
                        record.seq_index, record.layer, record.stage
                    ),
                    None => "EOF".to_owned(),
                };
                report.structural_mismatch = Some(StructuralMismatch {
                    seq_index: Some(report.checkpoints_compared),
                    field: "record_count",
                    reference: witness(r),
                    candidate: witness(c),
                });
            }
        }
    }
    Ok(report)
}

/// Compare two buffered files.
///
/// # Errors
///
/// Returns an error on malformed input, an invalid policy or a file I/O failure.
pub fn compare_files(
    reference: impl AsRef<Path>,
    candidate: impl AsRef<Path>,
    policy: &ComparePolicy,
) -> Result<CompareReport, TraceError> {
    let file = |path: &Path, side| {
        File::open(path).map(BufReader::new).map_err(|error| {
            let error = io::Error::new(error.kind(), format!("{}: {error}", path.display()));
            input_error(side, error.into())
        })
    };
    compare_readers(
        file(reference.as_ref(), "reference")?,
        file(candidate.as_ref(), "candidate")?,
        policy,
    )
}

/// Escape an untrusted trace string for safe inclusion in Markdown prose or
/// tables: JSON-quotes it, escapes all control characters (including DEL and
/// C1 `U+0080..=U+009F`), all Unicode bidirectional formatting/isolate/mark
/// controls, and Markdown table/link/emphasis punctuation.
#[must_use]
pub fn escape_markdown_cell(value: &str) -> String {
    let quoted = quote(value, true);
    let mut out = String::with_capacity(quoted.len());
    for c in quoted.chars() {
        let is_bidi = matches!(
            c,
            '\u{061C}' | '\u{200E}' | '\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}'
        );
        if c.is_control() || is_bidi {
            let _ = write!(out, "\\u{:04x}", u32::from(c));
        } else {
            match c {
                '|' => out.push_str("&#124;"),
                '`' => out.push_str("&#96;"),
                '*' => out.push_str("&#42;"),
                '_' => out.push_str("\\_"),
                '[' => out.push_str("&#91;"),
                ']' => out.push_str("&#93;"),
                '(' => out.push_str("&#40;"),
                ')' => out.push_str("&#41;"),
                '~' => out.push_str("&#126;"),
                other => out.push(other),
            }
        }
    }
    out
}

fn md_text(value: &str) -> String {
    escape_markdown_cell(value)
}

fn display_error(error: Option<f64>) -> String {
    error.map_or_else(|| "n/a".to_owned(), |value| value.to_string())
}

/// Format the status, first failure and per-stage summaries as Markdown.
#[must_use]
pub fn format_markdown(report: &CompareReport) -> String {
    let status = if report.passed() { "PASS" } else { "FAIL" };
    let mut out = format!(
        "**{status}** · {} checkpoints compared, {} failed\n",
        report.checkpoints_compared, report.failed_checkpoints
    );
    if let Some(hit) = &report.first_divergence {
        let _ = write!(
            out,
            "\nFirst divergence at seq {}, token_pos {}, pass {}, {}, stage {}",
            hit.seq_index,
            hit.token_pos,
            hit.pass_index,
            hit.layer,
            md_text(&hit.stage)
        );
        match &hit.reason {
            DivergenceReason::Element(diff) => {
                let _ = writeln!(
                    out,
                    ", flat index {}, coords {:?}, ref {}, cand {}, abs_err {}, rel_err {} ({})",
                    diff.flat_index,
                    diff.coords,
                    diff.reference,
                    diff.candidate,
                    display_error(diff.abs_err),
                    display_error(diff.rel_err),
                    diff.reason
                );
            }
            DivergenceReason::Cosine { actual, minimum } => {
                let _ = writeln!(out, ", cosine {actual} below {minimum}");
            }
        }
    }
    if let Some(mismatch) = &report.structural_mismatch {
        let location = mismatch
            .seq_index
            .map_or_else(|| "header".to_owned(), |seq| format!("checkpoint {seq}"));
        let _ = writeln!(
            out,
            "\nStructural mismatch at {location} in {}. Reference {}. Candidate {}.",
            mismatch.field,
            md_text(&mismatch.reference),
            md_text(&mismatch.candidate)
        );
    }
    if !report.stages.is_empty() {
        out.push_str(
            "\n| Stage | Checkpoints | Failed | Max abs | Max rel | Max RMSE | Min cosine | NaN ref/cand | Inf ref/cand |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|\n",
        );
        for (name, stage) in &report.stages {
            let _ = writeln!(
                out,
                "| {} | {} | {} | {:.3e} | {:.3e} | {:.3e} | {:.6} | {}/{} | {}/{} |",
                md_text(name),
                stage.checkpoints,
                stage.failed,
                stage.max_abs_err,
                stage.max_rel_err,
                stage.max_rmse,
                stage.min_cosine,
                stage.nan_ref,
                stage.nan_cand,
                stage.inf_ref,
                stage.inf_cand
            );
        }
    }
    out
}

fn json_float(value: f64) -> String {
    if value.is_finite() {
        value.to_string()
    } else {
        // JSON has no numeric literals for NaN or infinity.
        quote(&value.to_string(), true)
    }
}

fn divergence_json(hit: &DivergenceHit) -> String {
    let detail = match &hit.reason {
        DivergenceReason::Element(diff) => format!(
            r#""kind":"element","flat_index":{},"coords":{:?},"ref":{},"cand":{},"abs_err":{},"rel_err":{},"reason":{}"#,
            diff.flat_index,
            diff.coords,
            json_float(diff.reference),
            json_float(diff.candidate),
            diff.abs_err.map_or_else(|| "null".to_owned(), json_float),
            diff.rel_err.map_or_else(|| "null".to_owned(), json_float),
            quote(&diff.reason.to_string(), true)
        ),
        DivergenceReason::Cosine { actual, minimum } => {
            format!(
                r#""kind":"cosine","cosine_sim":{},"min_cosine":{}"#,
                json_float(*actual),
                json_float(*minimum)
            )
        }
    };
    format!(
        r#"{{"seq_index":{},"token_pos":{},"pass_index":{},"layer":{},"stage":{},{detail}}}"#,
        hit.seq_index,
        hit.token_pos,
        hit.pass_index,
        quote(&hit.layer.to_string(), true),
        quote(&hit.stage, true)
    )
}

/// Format a report as JSON. Nonfinite element values use the strings
/// `"NaN"`, `"inf"` and `"-inf"`. Undefined errors use `null`.
#[must_use]
pub fn format_json(report: &CompareReport) -> String {
    let first = report
        .first_divergence
        .as_ref()
        .map_or_else(|| "null".to_owned(), divergence_json);
    let structural = report.structural_mismatch.as_ref().map_or_else(
        || "null".to_owned(),
        |m| {
            format!(
                r#"{{"seq_index":{},"field":{},"ref":{},"cand":{}}}"#,
                m.seq_index
                    .map_or_else(|| "null".to_owned(), |seq| seq.to_string()),
                quote(m.field, true),
                quote(&m.reference, true),
                quote(&m.candidate, true)
            )
        },
    );
    let mut out = format!(
        r#"{{"passed":{},"checkpoints_compared":{},"failed_checkpoints":{},"first_divergence":{first},"structural_mismatch":{structural},"stages":["#,
        report.passed(),
        report.checkpoints_compared,
        report.failed_checkpoints
    );
    for (index, (name, stage)) in report.stages.iter().enumerate() {
        if index != 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            r#"{{"stage":{},"checkpoints":{},"failed":{},"max_abs_err":{},"max_rel_err":{},"max_rmse":{},"min_cosine":{},"nan_ref":{},"nan_cand":{},"inf_ref":{},"inf_cand":{}}}"#,
            quote(name, true),
            stage.checkpoints,
            stage.failed,
            json_float(stage.max_abs_err),
            json_float(stage.max_rel_err),
            json_float(stage.max_rmse),
            json_float(stage.min_cosine),
            stage.nan_ref,
            stage.nan_cand,
            stage.inf_ref,
            stage.inf_cand
        );
    }
    out.push_str("]}\n");
    out
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::float_cmp,
    reason = "test fixtures assert exact wire bytes and representable comparison boundaries"
)]
mod tests {
    use super::*;
    use slipstone_text::go_json;

    fn header() -> TraceHeader {
        TraceHeader {
            model_id: "tiny".to_owned(),
            backend: "cpu-fp32".to_owned(),
            weight_precision: "fp32".to_owned(),
            input_tokens: vec![7, 5],
            config_digest: crate::sha256::sha256(b"trace test schema"),
        }
    }

    fn meta<'a>(stage: &'a str, shape: &'a [u32]) -> CheckpointMeta<'a> {
        CheckpointMeta {
            token_pos: 1,
            pass_index: 3,
            layer: LayerRef::Layer(2),
            stage,
            layout: "row_major",
            dtype: TraceDtype::F32,
            shape,
        }
    }

    fn encode(header: &TraceHeader, records: &[(CheckpointMeta<'_>, &[f32])]) -> Vec<u8> {
        let mut bytes = Vec::new();
        let mut writer = TraceWriter::new(&mut bytes, header).unwrap();
        for &(meta, values) in records {
            writer.record(meta, values).unwrap();
        }
        assert_eq!(writer.finish().unwrap() as usize, records.len());
        bytes
    }

    fn compare(
        reference: &[(CheckpointMeta<'_>, &[f32])],
        candidate: &[(CheckpointMeta<'_>, &[f32])],
        policy: &ComparePolicy,
    ) -> CompareReport {
        compare_readers(
            encode(&header(), reference).as_slice(),
            encode(&header(), candidate).as_slice(),
            policy,
        )
        .unwrap()
    }

    #[test]
    fn empty_and_all_layer_dtype_roundtrips() {
        let header = header();
        let bytes = encode(&header, &[]);
        let mut reader = TraceReader::open(bytes.as_slice()).unwrap();
        assert_eq!(reader.header(), &header);
        assert_eq!(reader.next_record().unwrap(), None);
        assert_eq!(reader.next_record().unwrap(), None);
        assert!(compare(&[], &[], &ComparePolicy::default()).passed());

        let layers = [
            LayerRef::Embed,
            LayerRef::Prelude(u32::MAX),
            LayerRef::Layer(5),
            LayerRef::Core { iter: 2, block: 7 },
            LayerRef::Coda(1),
            LayerRef::FinalNorm,
            LayerRef::Logits,
            LayerRef::Custom(i32::MIN),
        ];
        let cases: [(TraceDtype, &[u32], &[f32]); 4] = [
            (TraceDtype::F32, &[], &[-0.0]),
            (TraceDtype::F64, &[1], &[3.5]),
            (TraceDtype::Bf16, &[2, 1], &[0.125, -2.0]),
            (TraceDtype::F16, &[3, 0, 1], &[]),
        ];
        let records: Vec<_> = layers
            .into_iter()
            .zip(cases.into_iter().cycle())
            .map(|(layer, (dtype, shape, values))| {
                (
                    CheckpointMeta {
                        layer,
                        dtype,
                        ..meta("stage λ", shape)
                    },
                    values,
                )
            })
            .collect();
        let bytes = encode(&header, &records);
        let mut reader = TraceReader::open(bytes.as_slice()).unwrap();
        assert_eq!(reader.header(), &header);
        for (index, (meta, values)) in records.into_iter().enumerate() {
            let record = reader.next_record().unwrap().unwrap();
            assert_eq!(record.seq_index as usize, index);
            assert_eq!(record.token_pos, meta.token_pos);
            assert_eq!(record.pass_index, meta.pass_index);
            assert_eq!(record.layer, meta.layer);
            assert_eq!(record.stage, meta.stage);
            assert_eq!(record.layout, meta.layout);
            assert_eq!(record.dtype, meta.dtype);
            assert_eq!(record.shape, meta.shape);
            assert!(
                record
                    .values
                    .iter()
                    .map(|v| v.to_bits())
                    .eq(values.iter().map(|v| v.to_bits()))
            );
        }
        assert_eq!(reader.next_record().unwrap(), None);
    }

    #[test]
    fn golden_wire_layout_roundtrips() {
        let mut expected = b"SLIPTRC1\x01\0\0\0".to_vec();
        expected.extend_from_slice(b"\x01\0\0\0m\x01\0\0\0b\x01\0\0\0p");
        expected.extend_from_slice(b"\x01\0\0\0\x04\x03\x02\x01");
        expected.extend_from_slice(&[0xa9; 32]);
        expected.extend_from_slice(b"\x01\0\0\0\0\x07\0\0\0\x03\0\0\0");
        expected.extend_from_slice(b"\x07\xff\xff\xff\xff");
        expected.extend_from_slice(b"\x01\0\0\0s\x01\0\0\0l\x02");
        expected.extend_from_slice(b"\x01\0\0\0\x02\0\0\0\x02\0\0\0");
        expected.extend_from_slice(b"\0\0\x80\x3f\0\0\0\x80\0");

        let header = TraceHeader {
            model_id: "m".to_owned(),
            backend: "b".to_owned(),
            weight_precision: "p".to_owned(),
            input_tokens: vec![0x0102_0304],
            config_digest: [0xa9; 32],
        };
        let meta = CheckpointMeta {
            token_pos: 7,
            layer: LayerRef::Custom(-1),
            layout: "l",
            dtype: TraceDtype::Bf16,
            ..meta("s", &[2])
        };
        assert_eq!(encode(&header, &[(meta, &[1.0, -0.0])]), expected);

        let mut reader = TraceReader::open(expected.as_slice()).unwrap();
        assert_eq!(*reader.header(), header);
        let record = reader.next_record().unwrap().unwrap();
        assert_eq!(record.layer, LayerRef::Custom(-1));
        assert_eq!(
            record.values.last().unwrap().to_bits(),
            (-0.0_f32).to_bits()
        );
        assert_eq!(reader.next_record().unwrap(), None);
    }

    #[test]
    fn f64_conversion_and_sink_read_back_multiple_blocks() {
        let mut bytes = Vec::new();
        let mut writer = TraceWriter::new(&mut bytes, header()).unwrap();
        let shape = [2050];
        let values = vec![1.5; 2050];
        let sink: &mut dyn TraceSink = &mut writer;
        sink.record(meta("f32", &shape), &values).unwrap();
        sink.record_f64(meta("f64", &[2]), &[1.000_000_01, f64::MAX])
            .unwrap();
        assert_eq!(writer.finish().unwrap(), 2);
        let mut reader = TraceReader::open(bytes.as_slice()).unwrap();
        assert_eq!(reader.next_record().unwrap().unwrap().values, values);
        let record = reader.next_record().unwrap().unwrap();
        assert_eq!(record.dtype, TraceDtype::F64);
        assert_eq!(record.values, [1.0, f32::INFINITY]);
        assert!(reader.next_record().unwrap().is_none());
    }

    fn read_all(bytes: &[u8]) -> Result<(), TraceError> {
        let mut reader = TraceReader::open(bytes)?;
        while reader.next_record()?.is_some() {}
        Ok(())
    }

    #[test]
    fn every_proper_prefix_and_trailing_garbage_are_refused() {
        let bytes = encode(&header(), &[(meta("mix", &[2]), &[1.0, 2.0])]);
        for end in 0..bytes.len() {
            let error = read_all(bytes.get(..end).unwrap()).unwrap_err();
            assert!(
                error.to_string().contains("truncated"),
                "prefix {end}: {error}"
            );
        }
        let mut trailing = bytes;
        trailing.push(0);
        let error = read_all(&trailing).unwrap_err();
        assert!(error.to_string().contains("trailing bytes"));
        let mut reader = TraceReader::open(trailing.as_slice()).unwrap();
        assert!(reader.next_record().unwrap().is_some());
        assert!(reader.next_record().is_err());
        assert!(reader.next_record().is_err());
    }

    #[test]
    #[allow(
        clippy::arithmetic_side_effects,
        reason = "offsets address the fixed fields of a small wire fixture"
    )]
    fn malformed_fields_are_refused_before_reading_the_payload() {
        let header = header();
        let bytes = encode(&header, &[(meta("mix", &[2, 2]), &[1.0; 4])]);
        let checkpoint = encode(&header, &[]).len() - 1;
        let layer = checkpoint + 13;
        let stage = layer + 5;
        let dtype = stage + 4 + "mix".len() + 4 + "row_major".len();
        let rank = dtype + 1;
        let dims = rank + 4;
        let count = dims + 8;
        let token_count = 12
            + 4
            + header.model_id.len()
            + 4
            + header.backend.len()
            + 4
            + header.weight_precision.len();
        let case = |offset: usize, replacement: &[u8], message: &str| {
            let mut malformed = bytes.clone();
            malformed
                .get_mut(offset..offset + replacement.len())
                .unwrap()
                .copy_from_slice(replacement);
            let error = read_all(&malformed).unwrap_err().to_string();
            assert!(error.contains(message), "{error:?} lacks {message:?}");
        };
        case(0, b"Q", "bad magic");
        case(8, &2_u32.to_le_bytes(), "unsupported version");
        case(12, &257_u32.to_le_bytes(), "exceeds limit");
        case(16, &[0xff], "invalid UTF-8");
        case(token_count, &u32::MAX.to_le_bytes(), "token count");
        case(checkpoint, &[0xfe], "invalid checkpoint tag");
        case(
            checkpoint + 1,
            &1_u32.to_le_bytes(),
            "expected sequence index 0",
        );
        case(layer, &[8], "invalid layer tag");
        case(stage + 4, &[0xff], "invalid UTF-8 in stage");
        case(dtype, &[4], "invalid dtype tag");
        case(rank, &33_u32.to_le_bytes(), "rank");
        case(dims, &u32::MAX.to_le_bytes(), "shape product overflows");
        case(count, &3_u32.to_le_bytes(), "describes 4 values, found 3");
        case(count, &u32::MAX.to_le_bytes(), "value count");
    }

    #[test]
    fn writer_validates_before_emitting_and_refuses_to_seal_partial_records() {
        struct Limit(usize);

        impl Write for Limit {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                if self.0 == 0 {
                    return Err(io::Error::other("injected failure"));
                }
                let written = bytes.len().min(self.0);
                self.0 = self.0.saturating_sub(written);
                Ok(written)
            }

            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let mut bytes = Vec::new();
        let mut writer = TraceWriter::new(&mut bytes, header()).unwrap();
        assert!(writer.record(meta("mix", &[2, 2]), &[1.0]).is_err());
        assert!(writer.record(meta("mix", &[u32::MAX, 2]), &[]).is_err());
        assert!(writer.record(meta(&"x".repeat(257), &[]), &[1.0]).is_err());
        assert!(writer.record(meta("mix", &[1; 33]), &[1.0]).is_err());
        writer.record(meta("mix", &[]), &[1.0]).unwrap();
        assert_eq!(writer.finish().unwrap(), 1);
        assert!(read_all(&bytes).is_ok());
        assert!(
            TraceWriter::new(
                Vec::new(),
                TraceHeader {
                    model_id: "x".repeat(257),
                    ..header()
                }
            )
            .is_err()
        );

        let mut writer = TraceWriter::new(Limit(encode(&header(), &[]).len()), header()).unwrap();
        assert!(matches!(
            writer.record(meta("mix", &[]), &[1.0]),
            Err(TraceError::Io(_))
        ));
        assert!(matches!(writer.finish(), Err(TraceError::InvalidFormat(_))));
    }

    #[test]
    fn exact_pass_and_combined_tolerance_boundary() {
        let row = meta("mix", &[1]);
        let r = [(row, &[8.0][..])];
        let policy = ComparePolicy {
            abs_tol: 0.25,
            rel_tol: 0.03125,
            ..ComparePolicy::default()
        };
        assert!(compare(&r, &r, &policy).passed());
        assert!(compare(&r, &[(row, &[8.25])], &policy).passed());
        assert!(compare(&r, &[(row, &[8.5])], &policy).passed());
        let report = compare(&r, &[(row, &[8.75])], &policy);
        let stage = report.stages.get("mix").unwrap();
        assert_eq!(stage.max_abs_err, 0.75);
        assert_eq!(stage.max_rel_err, 0.09375);
        assert_eq!(stage.max_rmse, 0.75);
        assert_eq!(stage.min_cosine, 1.0);
        assert_eq!(stage.failed, 1);
        assert!(!report.passed());
    }

    #[test]
    fn cosine_floor_and_zero_vector_convention() {
        let row = meta("mix", &[2]);
        let policy = ComparePolicy {
            abs_tol: 2.0,
            min_cosine: Some(0.5),
            ..ComparePolicy::default()
        };
        let r = [(row, &[1.0, 0.0][..])];
        let c = [(row, &[0.0, 1.0][..])];
        let report = compare(&r, &c, &policy);
        assert_eq!(
            report.first_divergence.unwrap().reason,
            DivergenceReason::Cosine {
                actual: 0.0,
                minimum: 0.5
            }
        );
        assert!(go_json::parse(&format_json(&compare(&r, &c, &policy))).is_ok());
        let zeros = [(row, &[0.0, -0.0][..])];
        assert!(compare(&zeros, &zeros, &policy).passed());
        assert!(!compare(&zeros, &c, &policy).passed());
    }

    #[test]
    fn coordinates_handle_scalars_and_out_of_range_indices() {
        assert_eq!(flat_to_coords(0, &[]), Some(vec![]));
        assert_eq!(flat_to_coords(1, &[]), None);
        assert_eq!(flat_to_coords(23, &[2, 3, 4]), Some(vec![1, 2, 3]));
        assert_eq!(flat_to_coords(24, &[2, 3, 4]), None);
        assert_eq!(flat_to_coords(0, &[3, 0]), None);
    }

    #[test]
    fn first_divergence_is_the_first_element_not_the_largest() {
        let shape = [2, 8];
        let middle = meta("hc_mix", &shape);
        let early = CheckpointMeta {
            layer: LayerRef::Layer(1),
            ..middle
        };
        let late = CheckpointMeta {
            layer: LayerRef::Layer(3),
            ..middle
        };
        let baseline = [4.0; 16];
        let mut change = baseline;
        *change.get_mut(13).unwrap() = 5.0;
        *change.get_mut(14).unwrap() = 8.0;
        let mut later = baseline;
        *later.first_mut().unwrap() = 16.0;
        let reference = encode(
            &header(),
            &[(early, &baseline), (middle, &baseline), (late, &baseline)],
        );
        let candidate = encode(
            &header(),
            &[(early, &baseline), (middle, &change), (late, &later)],
        );
        let mut visited = 0_u32;
        let report = compare_readers_with(
            reference.as_slice(),
            candidate.as_slice(),
            &ComparePolicy::default(),
            |r, c, stats| {
                assert_eq!(r.seq_index, visited);
                assert_eq!(r.seq_index, c.seq_index);
                if r.seq_index == 1 {
                    assert_eq!(stats.max_abs_err, 4.0);
                    assert_eq!(stats.max_abs_index, Some(14));
                    assert_eq!(stats.max_abs_coords, Some(vec![1, 6]));
                    assert_eq!(stats.ref_at_max, Some(4.0));
                    assert_eq!(stats.cand_at_max, Some(8.0));
                    assert_eq!(stats.max_rel_err, 1.0);
                }
                visited = visited.saturating_add(1);
            },
        )
        .unwrap();
        assert_eq!(visited, 3);
        assert_eq!(report.failed_checkpoints, 2);
        assert_eq!(report.stages.get("hc_mix").unwrap().max_abs_err, 12.0);
        let markdown = format_markdown(&report);
        assert!(markdown.contains("layer[2], stage \"hc\\_mix\", flat index 13, coords [1, 5]"));
        assert!(markdown.contains("ref 4, cand 5, abs_err 1, rel_err 0.25"));
        let hit = report.first_divergence.unwrap();
        assert_eq!(hit.seq_index, 1);
        assert_eq!(hit.token_pos, 1);
        assert_eq!(hit.pass_index, 3);
        assert_eq!(hit.layer, LayerRef::Layer(2));
        assert_eq!(hit.stage, "hc_mix");
        assert_eq!(
            hit.reason,
            DivergenceReason::Element(ElementDiff {
                flat_index: 13,
                coords: vec![1, 5],
                reference: 4.0,
                candidate: 5.0,
                abs_err: Some(1.0),
                rel_err: Some(0.25),
                reason: ElementFailure::Tolerance,
            })
        );
    }

    fn first_element(report: &CompareReport) -> &ElementDiff {
        let reason = &report.first_divergence.as_ref().unwrap().reason;
        assert!(matches!(reason, DivergenceReason::Element(_)));
        match reason {
            DivergenceReason::Element(diff) => diff,
            DivergenceReason::Cosine { .. } => unreachable!(),
        }
    }

    #[test]
    fn nonfinite_policy_reports_the_exact_index_and_preserves_counts() {
        let row = meta("weird \"stage\" |\n", &[2, 2]);
        let policy = ComparePolicy::default();
        for (index, bad) in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY]
            .into_iter()
            .enumerate()
        {
            let reference = [1.0; 4];
            let mut candidate = reference;
            *candidate.get_mut(index).unwrap() = bad;
            let report = compare(&[(row, &reference)], &[(row, &candidate)], &policy);
            let diff = first_element(&report);
            assert_eq!(diff.flat_index, index);
            assert_eq!(diff.coords, flat_to_coords(index, &[2, 2]).unwrap());
            assert_eq!(diff.reference, 1.0);
            assert_eq!(diff.candidate.to_bits(), f64::from(bad).to_bits());
            assert_eq!(diff.reason, ElementFailure::NonFinite);
            assert_eq!(diff.abs_err, None);
            assert!(go_json::parse(&format_json(&report)).is_ok());
        }
        let values = [f32::INFINITY, f32::NAN, f32::NEG_INFINITY, 2.0];
        let same = [(row, &values[..])];
        assert_eq!(first_element(&compare(&same, &same, &policy)).flat_index, 0);
        let match_exact = ComparePolicy {
            nan_policy: NanPolicy::MatchExact,
            ..policy
        };
        let accepted = compare(&same, &same, &match_exact);
        assert!(accepted.passed());
        let stage = accepted.stages.get(row.stage).unwrap();
        assert_eq!(
            (stage.nan_ref, stage.nan_cand, stage.inf_ref, stage.inf_cand),
            (1, 1, 2, 2)
        );
        assert_eq!(stage.min_cosine, 1.0);
        let wrong_sign = [f32::NEG_INFINITY, f32::NAN, f32::NEG_INFINITY, 2.0];
        let nan_finite = [f32::INFINITY, 1.0, f32::NEG_INFINITY, 2.0];
        assert_eq!(
            first_element(&compare(&same, &[(row, &wrong_sign)], &match_exact)).flat_index,
            0
        );
        assert_eq!(
            first_element(&compare(&same, &[(row, &nan_finite)], &match_exact)).flat_index,
            1
        );
    }

    #[test]
    fn structural_mismatch_names_the_checkpoint_field() {
        let row = meta("mix", &[2, 2]);
        let r = [(row, &[0.0; 4][..])];
        for (field, changed) in [
            (
                "token_pos",
                CheckpointMeta {
                    token_pos: 2,
                    ..row
                },
            ),
            (
                "pass_index",
                CheckpointMeta {
                    pass_index: 4,
                    ..row
                },
            ),
            (
                "layer",
                CheckpointMeta {
                    layer: LayerRef::FinalNorm,
                    ..row
                },
            ),
            (
                "stage",
                CheckpointMeta {
                    stage: "embed",
                    ..row
                },
            ),
            (
                "layout",
                CheckpointMeta {
                    layout: "[lanes, hidden]",
                    ..row
                },
            ),
            ("shape", CheckpointMeta { shape: &[4], ..row }),
        ] {
            let report = compare(&r, &[(changed, &[0.0; 4])], &ComparePolicy::default());
            assert!(!report.passed());
            assert!(go_json::parse(&format_json(&report)).is_ok());
            let mismatch = report.structural_mismatch.unwrap();
            assert_eq!(mismatch.field, field);
            assert_eq!(mismatch.seq_index, Some(0));
            assert_ne!(mismatch.reference, mismatch.candidate);
        }
        let extra = [r.first().copied().unwrap(); 2];
        for (reference, candidate) in [(&r[..], &extra[..]), (&extra[..], &r[..])] {
            let report = compare(reference, candidate, &ComparePolicy::default());
            let mismatch = report.structural_mismatch.unwrap();
            assert_eq!(mismatch.field, "record_count");
            assert_eq!(mismatch.seq_index, Some(1));
            assert_eq!(report.checkpoints_compared, 1);
        }
    }

    #[test]
    fn headers_require_tokens_and_digest_but_allow_backend_and_precision() {
        let r = header();
        let mut c = TraceHeader {
            backend: "metal4-msl".to_owned(),
            weight_precision: "bf16".to_owned(),
            ..r.clone()
        };
        let row = meta("embed", &[1]);
        let alternate_dtype = CheckpointMeta {
            dtype: TraceDtype::Bf16,
            ..row
        };
        let reference = encode(&r, &[(row, &[0.5])]);
        let compare = |candidate_header: &TraceHeader, policy: &ComparePolicy| {
            let candidate = encode(candidate_header, &[(alternate_dtype, &[0.5])]);
            compare_readers(reference.as_slice(), candidate.as_slice(), policy).unwrap()
        };
        let mut policy = ComparePolicy::default();
        assert!(compare(&c, &policy).passed());
        c.config_digest = [0; 32];
        assert_eq!(
            compare(&c, &policy).structural_mismatch.unwrap().field,
            "config_digest"
        );
        policy.require_same_config_digest = false;
        assert!(compare(&c, &policy).passed());
        c.input_tokens.push(42);
        let mismatch = compare(&c, &policy).structural_mismatch.unwrap();
        assert_eq!(mismatch.field, "input_tokens");
        assert_eq!(mismatch.seq_index, None);
        assert!(mismatch.reference.contains("missing token[2]"));
        assert!(mismatch.candidate.contains("token[2] = 42"));
        policy.require_same_tokens = false;
        assert!(compare(&c, &policy).passed());
    }

    #[test]
    fn comparison_validates_eof_on_both_matching_streams() {
        let bytes = encode(&header(), &[]);
        let missing = bytes.split_last().unwrap().1;
        let error =
            compare_readers(bytes.as_slice(), missing, &ComparePolicy::default()).unwrap_err();
        assert!(error.to_string().contains("candidate"));
        assert!(error.to_string().contains("EOF sentinel"));
    }

    #[test]
    fn markdown_escaping_neutralizes_c1_controls_bidi_and_markdown_syntax() {
        let hostile =
            "stage_em_\u{009b}31m\u{0085}\u{007f}\u{202e}\u{2066}\u{061c}[x](https://e)*b*`c`|d~e~";
        let escaped = escape_markdown_cell(hostile);
        assert!(!escaped.contains('\u{009b}'));
        assert!(!escaped.contains('\u{0085}'));
        assert!(!escaped.contains('\u{007f}'));
        assert!(!escaped.contains('\u{202e}'));
        assert!(!escaped.contains('\u{2066}'));
        assert!(!escaped.contains('\u{061c}'));
        assert!(!escaped.contains('['));
        assert!(!escaped.contains(']'));
        assert!(!escaped.contains('('));
        assert!(!escaped.contains(')'));
        assert!(!escaped.contains('*'));
        assert!(!escaped.contains('`'));
        assert!(!escaped.contains('|'));
        assert!(!escaped.contains('~'));
        assert!(escaped.contains("stage\\_em\\_"));
        assert!(escaped.contains("\\u009b"));
        assert!(escaped.contains("\\u202e"));
        assert!(escaped.contains("&#91;"));
        assert!(escaped.contains("&#40;"));
    }
}
