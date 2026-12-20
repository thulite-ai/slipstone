//! Fail-closed split-GGUF reader (`00001-of-00002.gguf` .. `NNNNN-of-MMMMM.gguf`)
//! and zero-VRAM host `pread` PLE Engram table reader with optional `0700`
//! Sovereign Engram Overlay support.
//!
//! Zero external crates, pure safe Rust.
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::doc_markdown,
    clippy::float_cmp,
    clippy::indexing_slicing,
    clippy::integer_division,
    clippy::manual_range_contains,
    clippy::needless_range_loop,
    clippy::too_many_lines,
    reason = "bounded split counts and validated GGUF byte spans"
)]

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::BufReader;
use std::path::{Path, PathBuf};

#[cfg(unix)]
use std::os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt};

use crate::Refusal;
use crate::inkling2::shape;
use crate::inkling2::weights::{GgmlType, GgufFile, GgufTensor, GgufValue};

use super::quant::{Qwen4QuantKind, dequant_row};

/// Hard ceiling on GGUF split shards to prevent hostile metadata fan-out.
pub const MAX_GGUF_SPLITS: usize = 64;

/// Maximum header bytes per split shard (`64 MiB`).
const SPLIT_HEADER_CAP: u64 = 64 << 20;

fn bad(detail: impl Into<String>) -> Refusal {
    shape("qwen4 split", detail)
}

/// Open a regular file without following the final path component symlink.
fn open_regular_nofollow(path: &Path) -> Result<File, Refusal> {
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    opts.custom_flags(0x20000); // O_NOFOLLOW on Linux; verified below via symlink_metadata
    // Note: macOS O_NOFOLLOW is 0x0100; rather than hardcoding OS flags, check
    // symlink_metadata cleanly on non-Linux and open safely.
    let _ = opts;
    let sym = std::fs::symlink_metadata(path)
        .map_err(|e| bad(format!("stat {}: {e}", path.display())))?;
    if sym.file_type().is_symlink() || !sym.file_type().is_file() {
        return Err(bad(format!(
            "refusing non-regular or symlink GGUF path {}",
            path.display()
        )));
    }
    let mut open = OpenOptions::new();
    open.read(true);
    #[cfg(target_os = "linux")]
    open.custom_flags(0x20000); // O_NOFOLLOW
    #[cfg(target_os = "macos")]
    open.custom_flags(0x0100); // O_NOFOLLOW
    let file = open
        .open(path)
        .map_err(|e| bad(format!("open {}: {e}", path.display())))?;
    let meta = file
        .metadata()
        .map_err(|e| bad(format!("fstat {}: {e}", path.display())))?;
    if !meta.is_file() {
        return Err(bad(format!("{} is not a regular file", path.display())));
    }
    Ok(file)
}

/// Resolve sibling split path `...-0000{idx+1}-of-0000{count}.gguf` from shard 0.
fn resolve_split_path(first_path: &Path, split_idx: usize, split_count: usize) -> Result<PathBuf, Refusal> {
    let fname = first_path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| bad("split GGUF path has non-UTF8 filename"))?;
    let expected_suffix = format!("-00001-of-{split_count:05}.gguf");
    let prefix = fname.strip_suffix(&expected_suffix).ok_or_else(|| {
        bad(format!(
            "split GGUF filename {fname:?} does not end with {expected_suffix:?}"
        ))
    })?;
    let target_name = format!("{prefix}-{:05}-of-{split_count:05}.gguf", split_idx + 1);
    Ok(first_path.with_file_name(target_name))
}

/// Descriptor for a tensor inside a [`SplitGguf`] archive.
#[derive(Clone, Debug)]
pub struct SplitTensorInfo {
    /// Zero-based shard index holding this tensor.
    pub shard: usize,
    /// Absolute byte offset of the tensor's payload inside its shard file.
    pub file_offset: u64,
    /// Parsed GGUF tensor metadata (name, dims, ggml type, byte length).
    pub tensor: GgufTensor,
}

/// Fail-closed multi-file split GGUF reader (`1..=MAX_GGUF_SPLITS` shards).
///
/// All metadata comes from shard 0; tensors are indexed across all shards with
/// duplicate-name rejection and total tensor-count verification against
/// `split.tensors.count`.
pub struct SplitGguf {
    paths: Vec<PathBuf>,
    shards: Vec<GgufFile<BufReader<File>>>,
    raw_files: Vec<File>,
    tensors: HashMap<String, SplitTensorInfo>,
}

impl std::fmt::Debug for SplitGguf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SplitGguf")
            .field("shards", &self.paths.len())
            .field("tensors", &self.tensors.len())
            .finish_non_exhaustive()
    }
}

impl SplitGguf {
    /// Open a single GGUF or shard `0` of a split GGUF (`...-00001-of-NNNNN.gguf`),
    /// automatically discovering and validating all sibling shards.
    ///
    /// # Errors
    /// Returns [`Refusal::Shape`] if any shard is missing, a symlink, truncated,
    /// has a mismatched `split.no`/`split.count`, or defines a duplicate tensor.
    pub fn open(path: &Path) -> Result<Self, Refusal> {
        let f0 = open_regular_nofollow(path)?;
        let raw0 = open_regular_nofollow(path)?;
        let g0 = GgufFile::parse_with(BufReader::with_capacity(1 << 20, f0), SPLIT_HEADER_CAP)?;

        let split_count = g0
            .meta_u32("split.count")
            .or_else(|| {
                g0.meta("split.count").and_then(|v| match *v {
                    GgufValue::U16(n) => Some(u32::from(n)),
                    GgufValue::U32(n) => Some(n),
                    GgufValue::U64(n) => u32::try_from(n).ok(),
                    _ => None,
                })
            })
            .unwrap_or(1) as usize;
        if split_count == 0 || split_count > MAX_GGUF_SPLITS {
            return Err(bad(format!("invalid split.count {split_count}")));
        }
        let split_no_0 = meta_uint(&g0, "split.no").unwrap_or(0);
        if split_count > 1 && split_no_0 != 0 {
            return Err(bad(format!(
                "open must be given shard 0 (got split.no={split_no_0})"
            )));
        }

        let mut paths = Vec::with_capacity(split_count);
        let mut shards = Vec::with_capacity(split_count);
        let mut raw_files = Vec::with_capacity(split_count);
        paths.push(path.to_path_buf());
        shards.push(g0);
        raw_files.push(raw0);

        for idx in 1..split_count {
            let p = resolve_split_path(path, idx, split_count)?;
            let f = open_regular_nofollow(&p)?;
            let raw = open_regular_nofollow(&p)?;
            let g = GgufFile::parse_with(BufReader::with_capacity(1 << 20, f), SPLIT_HEADER_CAP)?;
            let sc = meta_uint(&g, "split.count").unwrap_or(0) as usize;
            let sn = meta_uint(&g, "split.no").unwrap_or(u64::MAX) as usize;
            if sc != split_count || sn != idx {
                return Err(bad(format!(
                    "shard {} metadata mismatch: split.no={sn} (want {idx}), split.count={sc} (want {split_count})",
                    p.display()
                )));
            }
            paths.push(p);
            shards.push(g);
            raw_files.push(raw);
        }

        let mut tensors = HashMap::new();
        for (shard_idx, shard) in shards.iter().enumerate() {
            let data_off = shard.data_start();
            for info in shard.tensors() {
                let file_offset = data_off
                    .checked_add(info.offset())
                    .ok_or_else(|| bad(format!("tensor {} offset overflow", info.name())))?;
                let entry = SplitTensorInfo {
                    shard: shard_idx,
                    file_offset,
                    tensor: info.clone(),
                };
                if tensors.insert(info.name().to_owned(), entry).is_some() {
                    return Err(bad(format!("duplicate tensor {} across splits", info.name())));
                }
            }
        }

        if split_count > 1
            && let Some(want_total) = meta_uint(&shards[0], "split.tensors.count")
            && (tensors.len() as u64) != want_total
        {
            return Err(bad(format!(
                "split tensor count {} != split.tensors.count {want_total}",
                tensors.len()
            )));
        }

        Ok(Self {
            paths,
            shards,
            raw_files,
            tensors,
        })
    }

    /// Number of split files opened.
    #[must_use]
    pub const fn split_count(&self) -> usize {
        self.shards.len()
    }

    /// Paths of all opened shards in order.
    #[must_use]
    pub fn paths(&self) -> &[PathBuf] {
        &self.paths
    }

    /// Reference to shard 0 (holding global metadata & tokenizer).
    #[must_use]
    pub fn primary(&self) -> &GgufFile<BufReader<File>> {
        &self.shards[0]
    }

    /// Look up a tensor by exact name across all splits.
    #[must_use]
    pub fn tensor(&self, name: &str) -> Option<&SplitTensorInfo> {
        self.tensors.get(name)
    }

    /// Read a tensor's entire raw byte payload from its shard via positional read.
    ///
    /// # Errors
    /// Returns [`Refusal::Shape`] if the tensor is missing, unsized, or read fails.
    pub fn read_tensor_bytes(&self, name: &str) -> Result<(SplitTensorInfo, Vec<u8>), Refusal> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| bad(format!("missing tensor {name}")))?
            .clone();
        let len_u64 = info
            .tensor
            .bytes()
            .ok_or_else(|| bad(format!("unsized tensor {name}")))?;
        let len = usize::try_from(len_u64).map_err(|_| Refusal::Size)?;
        let mut buf = Vec::new();
        buf.try_reserve_exact(len).map_err(|_| Refusal::Size)?;
        buf.resize(len, 0);
        self.read_exact_at(info.shard, info.file_offset, &mut buf)?;
        Ok((info, buf))
    }

    /// Read a tensor and decode every element as `f32` (for 1D norm/bias/conv weights).
    ///
    /// # Errors
    /// Returns [`Refusal::Shape`] on missing tensor or unsupported type.
    pub fn read_tensor_f32(&self, name: &str) -> Result<Vec<f32>, Refusal> {
        let (info, raw) = self.read_tensor_bytes(name)?;
        let kind = Qwen4QuantKind::from_ggml(info.tensor.ggml_type()).ok_or_else(|| {
            bad(format!(
                "unsupported type {:?} for {name}",
                info.tensor.ggml_type()
            ))
        })?;
        let mut elems = 1_usize;
        for &d in info.tensor.dims() {
            elems = elems
                .checked_mul(usize::try_from(d).map_err(|_| Refusal::Size)?)
                .ok_or(Refusal::Size)?;
        }
        let mut out = vec![0.0_f32; elems];
        // Decode row-by-row using ne[0] as row width so multi-dim quantized tensors decode cleanly.
        let cols = usize::try_from(*info.tensor.dims().first().unwrap_or(&1))
            .map_err(|_| Refusal::Size)?;
        let rows = elems / cols.max(1);
        let rb = kind
            .row_bytes(cols)
            .ok_or_else(|| bad(format!("bad row width {cols} for {name}")))?;
        for r in 0..rows {
            dequant_row(
                kind,
                &raw[r * rb..(r + 1) * rb],
                cols,
                &mut out[r * cols..(r + 1) * cols],
            )?;
        }
        Ok(out)
    }

    /// Read a byte slice directly at `offset` within `shard` (positional `pread`).
    ///
    /// # Errors
    /// Returns [`Refusal::Shape`] on I/O failure or bad shard index.
    pub fn read_exact_at(&self, shard: usize, offset: u64, buf: &mut [u8]) -> Result<(), Refusal> {
        let file = self
            .raw_files
            .get(shard)
            .ok_or_else(|| bad(format!("bad shard index {shard}")))?;
        #[cfg(unix)]
        {
            file.read_exact_at(buf, offset)
                .map_err(|e| bad(format!("pread shard {shard} @{offset}: {e}")))?;
            Ok(())
        }
        #[cfg(not(unix))]
        {
            let _ = (file, offset, buf);
            Err(bad("positional pread requires unix"))
        }
    }

    /// Build a zero-VRAM host `pread` reader for `per_layer_token_embd.weight`
    /// (`[ple_dim, ple_rows]`), optionally applying a `per_layer_token_embd.scale`
    /// scalar and an optional `0700` Sovereign Engram Overlay file.
    ///
    /// # Errors
    /// Returns [`Refusal::Shape`] on missing/mismatched PLE tensor or overlay format error.
    pub fn open_ple_reader(
        &self,
        ple_dim: usize,
        min_rows: usize,
        overlay_path: Option<&Path>,
    ) -> Result<PleTableReader, Refusal> {
        let info = self
            .tensors
            .get("per_layer_token_embd.weight")
            .ok_or_else(|| bad("missing per_layer_token_embd.weight"))?;
        if info.tensor.dims().len() != 2 {
            return Err(bad(format!(
                "per_layer_token_embd.weight rank {} != 2",
                info.tensor.dims().len()
            )));
        }
        let cols = usize::try_from(info.tensor.dims()[0]).map_err(|_| Refusal::Size)?;
        let rows = usize::try_from(info.tensor.dims()[1]).map_err(|_| Refusal::Size)?;
        if cols != ple_dim || rows < min_rows {
            return Err(bad(format!(
                "per_layer_token_embd.weight shape [{cols}, {rows}] vs expected [{ple_dim}, >={min_rows}]"
            )));
        }
        let kind = Qwen4QuantKind::from_ggml(info.tensor.ggml_type()).ok_or_else(|| {
            bad(format!(
                "unsupported PLE tensor type {:?}",
                info.tensor.ggml_type()
            ))
        })?;
        let row_bytes = kind
            .row_bytes(cols)
            .ok_or_else(|| bad(format!("PLE dim {cols} not divisible by block size")))?;
        let scale = if self.tensors.contains_key("per_layer_token_embd.scale") {
            let s = self.read_tensor_f32("per_layer_token_embd.scale")?;
            if s.len() != 1 || !s[0].is_finite() {
                return Err(bad("invalid per_layer_token_embd.scale"));
            }
            s[0]
        } else {
            1.0_f32
        };
        let file = open_regular_nofollow(&self.paths[info.shard])?;
        let overlay = match overlay_path {
            Some(p) => Some(SovereignEngramOverlay::load(p, ple_dim, rows)?),
            None => None,
        };
        Ok(PleTableReader {
            file,
            base_offset: info.file_offset,
            kind,
            ple_dim,
            rows,
            row_bytes,
            scale,
            overlay,
        })
    }
}

/// Extract any unsigned integer metadata value (`U8`/`U16`/`U32`/`U64`) as `u64`.
#[must_use]
pub fn meta_uint<R: std::io::Read + std::io::Seek>(gguf: &GgufFile<R>, key: &str) -> Option<u64> {
    match gguf.meta(key)? {
        GgufValue::U8(v) => Some(u64::from(*v)),
        GgufValue::U16(v) => Some(u64::from(*v)),
        GgufValue::U32(v) => Some(u64::from(*v)),
        GgufValue::U64(v) => Some(*v),
        GgufValue::I32(v) => u64::try_from(*v).ok(),
        GgufValue::I64(v) => u64::try_from(*v).ok(),
        _ => None,
    }
}

/// Magic header for Slipstone's `0700` Sovereign Engram Overlay binary (`SLIPENGR`).
pub const SOVEREIGN_ENGRAM_MAGIC: [u8; 8] = *b"SLIPENGR";

/// Optional local-only `0700` sparse row delta overlay applied on top of
/// `per_layer_token_embd.weight` without mutating the read-only base GGUF.
///
/// Binary layout (little-endian):
/// - `8 B`: magic `b"SLIPENGR"`
/// - `4 B`: version (`1_u32`)
/// - `4 B`: `ple_dim` (`u32`)
/// - `4 B`: `entry_count` (`u32`, `<= 1_048_576`)
/// - `entry_count` records of `(u32 row_idx, [f32; ple_dim] delta)`
#[derive(Clone, Debug)]
pub struct SovereignEngramOverlay {
    ple_dim: usize,
    deltas: HashMap<u32, Vec<f32>>,
}

impl SovereignEngramOverlay {
    /// Load a `0700`-permissioned local Sovereign Engram Overlay file fail-closed.
    ///
    /// # Errors
    /// Returns [`Refusal::Shape`] if permissions are wider than `0600`/`0700`,
    /// the path is a symlink, magic/version/dim mismatches, or any delta is non-finite.
    pub fn load(path: &Path, expected_dim: usize, max_rows: usize) -> Result<Self, Refusal> {
        use std::io::Read as _;

        let mut file = open_regular_nofollow(path)?;
        let meta = file
            .metadata()
            .map_err(|e| bad(format!("stat overlay {}: {e}", path.display())))?;
        #[cfg(unix)]
        {
            let mode = meta.mode();
            if (mode & 0o077) != 0 {
                return Err(bad(format!(
                    "sovereign engram overlay {} must not be group/world readable (mode {:o})",
                    path.display(),
                    mode & 0o777
                )));
            }
        }
        if meta.len() > 256 * 1024 * 1024 {
            return Err(bad(format!(
                "sovereign engram overlay {} exceeds 256 MiB cap ({} bytes)",
                path.display(),
                meta.len()
            )));
        }
        let mut bytes = Vec::with_capacity(usize::try_from(meta.len()).unwrap_or(0));
        file.read_to_end(&mut bytes)
            .map_err(|e| bad(format!("read overlay {}: {e}", path.display())))?;
        if bytes.len() < 20 || bytes[0..8] != SOVEREIGN_ENGRAM_MAGIC {
            return Err(bad("invalid sovereign engram overlay magic"));
        }
        let ver = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let dim = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
        let count = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]) as usize;
        if ver != 1 || dim != expected_dim || count > 1_048_576 {
            return Err(bad(format!(
                "invalid overlay header: ver={ver} dim={dim} (want {expected_dim}) count={count}"
            )));
        }
        let rec_bytes = 4_usize
            .checked_add(dim.checked_mul(4).ok_or(Refusal::Size)?)
            .ok_or(Refusal::Size)?;
        let want_bytes = 20_usize
            .checked_add(count.checked_mul(rec_bytes).ok_or(Refusal::Size)?)
            .ok_or(Refusal::Size)?;
        if bytes.len() != want_bytes {
            return Err(bad(format!(
                "overlay byte length {} != expected {want_bytes}",
                bytes.len()
            )));
        }
        let mut deltas = HashMap::with_capacity(count);
        for i in 0..count {
            let off = 20 + i * rec_bytes;
            let row = u32::from_le_bytes([
                bytes[off],
                bytes[off + 1],
                bytes[off + 2],
                bytes[off + 3],
            ]);
            if (row as usize) >= max_rows {
                return Err(bad(format!("overlay row {row} >= table rows {max_rows}")));
            }
            let mut v = Vec::with_capacity(dim);
            for d in 0..dim {
                let p = off + 4 + d * 4;
                let f = f32::from_le_bytes([bytes[p], bytes[p + 1], bytes[p + 2], bytes[p + 3]]);
                if !f.is_finite() {
                    return Err(bad(format!("non-finite overlay delta at row {row}")));
                }
                v.push(f);
            }
            if deltas.insert(row, v).is_some() {
                return Err(bad(format!("duplicate overlay row {row}")));
            }
        }
        Ok(Self {
            ple_dim: dim,
            deltas,
        })
    }

    /// Number of overridden rows.
    #[must_use]
    pub fn len(&self) -> usize {
        self.deltas.len()
    }

    /// Whether the overlay contains no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.deltas.is_empty()
    }

    /// Overlay embedding width.
    #[must_use]
    pub const fn ple_dim(&self) -> usize {
        self.ple_dim
    }

    /// Look up the additive `f32` delta for `row`, if present.
    #[must_use]
    pub fn delta(&self, row: u32) -> Option<&[f32]> {
        self.deltas.get(&row).map(Vec::as_slice)
    }
}

/// Zero-VRAM host `pread` reader for Qwen4's `per_layer_token_embd.weight`
/// (`20.48B` parameter N-gram Engram table in shard `00002-of-00002.gguf`).
///
/// Only the `16` hashed rows (`~1.15 KiB` in `IQ4_NL`) are read per token from
/// the OS page cache, keeping GPU VRAM usage strictly `0` bytes.
pub struct PleTableReader {
    file: File,
    base_offset: u64,
    kind: Qwen4QuantKind,
    ple_dim: usize,
    rows: usize,
    row_bytes: usize,
    scale: f32,
    overlay: Option<SovereignEngramOverlay>,
}

impl std::fmt::Debug for PleTableReader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PleTableReader")
            .field("kind", &self.kind)
            .field("ple_dim", &self.ple_dim)
            .field("rows", &self.rows)
            .field("scale", &self.scale)
            .field("overlay_rows", &self.overlay.as_ref().map(SovereignEngramOverlay::len))
            .finish_non_exhaustive()
    }
}

impl PleTableReader {
    /// Gather and dequantize `row_indices` (`len == n_heads * batch`) into
    /// `out` (`len == row_indices.len() * ple_dim`), applying `scale` and any
    /// active `SovereignEngramOverlay` delta.
    ///
    /// # Errors
    /// Returns [`Refusal::Shape`] if any index is out of bounds or `pread` fails.
    pub fn gather_rows_into(&self, row_indices: &[u32], out: &mut [f32]) -> Result<(), Refusal> {
        let want = row_indices
            .len()
            .checked_mul(self.ple_dim)
            .ok_or(Refusal::Size)?;
        if out.len() != want {
            return Err(bad(format!(
                "ple gather out len {} != {want}",
                out.len()
            )));
        }
        let mut raw = vec![0_u8; self.row_bytes];
        for (i, &row_idx) in row_indices.iter().enumerate() {
            let r = row_idx as usize;
            if r >= self.rows {
                return Err(bad(format!("PLE row index {r} >= {}", self.rows)));
            }
            let off = self
                .base_offset
                .checked_add((r as u64).checked_mul(self.row_bytes as u64).ok_or(Refusal::Size)?)
                .ok_or(Refusal::Size)?;
            #[cfg(unix)]
            self.file
                .read_exact_at(&mut raw, off)
                .map_err(|e| bad(format!("PLE pread row {r} @{off}: {e}")))?;
            let dst = &mut out[i * self.ple_dim..(i + 1) * self.ple_dim];
            dequant_row(self.kind, &raw, self.ple_dim, dst)?;
            if self.scale != 1.0 {
                for v in dst.iter_mut() {
                    *v *= self.scale;
                }
            }
            if let Some(ov) = &self.overlay
                && let Some(delta) = ov.deltas.get(&row_idx)
            {
                for (v, &d) in dst.iter_mut().zip(delta.iter()) {
                    *v += d;
                }
            }
        }
        Ok(())
    }

    /// Number of rows in the backing table.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Width of each PLE row (`128`).
    #[must_use]
    pub const fn ple_dim(&self) -> usize {
        self.ple_dim
    }

    /// Quantization format of the backing PLE table.
    #[must_use]
    pub const fn kind(&self) -> Qwen4QuantKind {
        self.kind
    }

    /// Whether a `0700` Sovereign Engram Overlay is mounted.
    #[must_use]
    pub const fn has_overlay(&self) -> bool {
        self.overlay.is_some()
    }
}

/// Extract a required GGML type for a named tensor in [`SplitGguf`].
#[must_use]
pub fn tensor_ggml_type(split: &SplitGguf, name: &str) -> Option<GgmlType> {
    split.tensor(name).map(|t| t.tensor.ggml_type())
}
