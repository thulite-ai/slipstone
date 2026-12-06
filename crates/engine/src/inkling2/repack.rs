//! The checkpoint repacker for Inkling 2 Mini, in safe Rust: it reads the
//! published NVFP4/MXFP8 checkpoint, either as an Ollama store (a manifest
//! and `blobs/sha256-*` files, each tensor blob a standard safetensors
//! file; [`SourceStore::open`]) or as a Hugging Face download (`config.json`,
//! the tokenizer files and the `.safetensors` shards;
//! [`SourceStore::open_hf`]), decodes every routed-expert bank to `f32` a
//! bank at a time, and writes a self-contained checkpoint directory of
//! standard safetensors files the engines read:
//!
//! - `globals.safetensors`: `embed.weight` (BF16, verbatim; the engine keeps
//!   it in host memory), `embed_norm`, `norm`, every `attn_res` query and
//!   the two cross-pass query tables (verbatim), and the head
//!   `unembed.weight` as affine `q8_0` (`.q` U8, `.scales` and `.biases` BF16,
//!   groups of 64) over the first `unpadded_vocab_size` rows only (the
//!   reference never produces logits for the padding rows,
//!   `graph/head_on_demand.rs`);
//! - `layer-NN.safetensors`: each layer's attention, short convolutions,
//!   norms, router and loop controllers verbatim, and its two expert banks
//!   in `q3_g128` or `q2_g128` (`mlp.experts.w13.qw` / `.sb` and
//!   `mlp.experts.w2.qw` / `.sb`, U32). The w13 rows are written gate rows
//!   first, then up rows: the checkpoint interleaves them (gate the even
//!   rows, up the odd, `graph/experts.rs` `split_gate_up`);
//! - `config.json`, the tokenizer files and `generation_config.json`,
//!   copied, and `blackwell_manifest.json`, which names every file, each
//!   layer's bank precision, and the measured quantization error.
//!
//! With [`AttnQuant::Q8`] the six attention projections of each layer
//! ([`ATTN_Q8_STEMS`]: `wq_du`, `wk_dv`, `wv_dv`, `wo_ud`, `gate_attn`,
//! `wr_du`) are written as affine `q8_0` instead (`attn.<stem>.q8.q` U8 and
//! `.q8.scales` / `.q8.biases` BF16, groups of 64, as the head), and
//! [`upgrade_checkpoint`] turns an existing BF16-attention checkpoint into
//! that form without the source store (the expert banks, globals and every
//! other tensor copied byte for byte).
//!
//! **Decoding** (`graph/weights.rs` `expert_bank`, `graph/experts.rs`): an
//! NVFP4 bank's weight is `e2m1(code) * e4m3(block scale per 16) * amax[e] /
//! denominator` (codes packed 8 a `U32`, element `c` at bits `4 (c % 8)`);
//! an MXFP8 bank's is `e4m3fn(byte) * 2^(e8m0 - 127)` (4 bytes a `U32`,
//! element `c` at byte `c % 4`; a scale per 32; E8M0 255 is NaN and refused).
//!
//! **Bank layouts**: the Ollama store keeps each bank as `U32` words
//! `[experts, rows, k / per_word]`; the Hugging Face release
//! (`thinkingmachines/Inkling-2-Mini`) keeps the same bytes as `U8`
//! `[experts, rows, k / 2]` (NVFP4: a byte holds element `2 j` in its low
//! nibble and `2 j + 1` in its high one) or `F8_E4M3` `[experts, rows, k]`
//! (MXFP8: a byte an element), the last dimension exactly four times the
//! word count. Read as little-endian words the two are the same bank, byte
//! for byte, so both decode alike.
//!
//! **Files**: every input (the index, shards, Ollama manifest and blobs,
//! companion JSON) must be a regular file reached without a symbolic link
//! at its last component, and the JSON is read only under a byte bound
//! ([`INDEX_BYTES_MAX`], [`JSON_BYTES_MAX`]). The output is written into a
//! fresh hidden sibling of the destination ([`Staging`]) and renamed onto
//! it only once complete; a failed run removes it, so no partial directory
//! is ever left where a checkpoint is looked for.
//!
//! **Quantizing** ([`quantize_group_search`]): per group of 128, the
//! round-to-nearest affine fit over the group's range is one candidate; the
//! search also tries ranges shrunk at either end and refines the best by
//! least squares on the scale and bias, keeping whichever has the smallest
//! squared error once scale and bias are rounded to bf16.
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    clippy::integer_division,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::cast_lossless,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::needless_range_loop,
    clippy::case_sensitive_file_extension_comparisons,
    reason = "index arithmetic over shapes checked against the source headers first"
)]

use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read as _, Write};
use std::path::{Path, PathBuf};

use super::host::{e2m1_to_f32, e4m3_to_f32};
use super::p5::{LOWBIT_GROUP, LowBits, levels_for, pack_group, quantize_group_rtn, scale_word};
use super::{Q8HostMatrix, SafeDtype, SafetensorsShard, bf16_to_f32, f32_to_bf16, shape};
use crate::Refusal;

fn bad(detail: impl Into<String>) -> Refusal {
    shape("repack", detail)
}

fn io(what: &str, e: &std::io::Error) -> Refusal {
    bad(format!("{what}: {e}"))
}

// ------------------------------------------------------------- the files

/// Longest `model.safetensors.index.json` read (the release's is 109 KB).
pub const INDEX_BYTES_MAX: u64 = 64 << 20;

/// Longest companion JSON file (`config.json`, `tokenizer.json`, ...) or
/// Ollama manifest read: the release's `tokenizer.json` is 26 MB.
pub const JSON_BYTES_MAX: u64 = 64 << 20;

/// A path's last component, for a refusal (never the whole path).
fn leaf(path: &Path) -> String {
    path.file_name()
        .map_or_else(|| "?".to_owned(), |n| n.to_string_lossy().into_owned())
}

#[cfg(unix)]
fn same_file(listed: &std::fs::Metadata, opened: &std::fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt as _;
    opened.is_file() && listed.dev() == opened.dev() && listed.ino() == opened.ino()
}

#[cfg(not(unix))]
fn same_file(_listed: &std::fs::Metadata, opened: &std::fs::Metadata) -> bool {
    opened.is_file()
}

/// Open `path` for reading only when it is a regular file and not a
/// symbolic link (checked without following it, then again on the opened
/// file, so a link swapped in between is caught too).
///
/// # Errors
///
/// `Shape` for a link, anything but a regular file, or an I/O failure.
pub fn open_regular(path: &Path, what: &str) -> Result<File, Refusal> {
    let listed = std::fs::symlink_metadata(path).map_err(|e| io(what, &e))?;
    if listed.file_type().is_symlink() {
        return Err(bad(format!(
            "{what}: {} is a symbolic link; repack reads regular files only (download with --local-dir, or copy the files)",
            leaf(path)
        )));
    }
    if !listed.is_file() {
        return Err(bad(format!("{what}: {} is not a regular file", leaf(path))));
    }
    let file = File::open(path).map_err(|e| io(what, &e))?;
    let opened = file.metadata().map_err(|e| io(what, &e))?;
    if !same_file(&listed, &opened) {
        return Err(bad(format!(
            "{what}: {} changed while it was opened",
            leaf(path)
        )));
    }
    Ok(file)
}

/// The bytes of the regular file `path` ([`open_regular`]), refused
/// before any is read when it is longer than `cap`.
///
/// # Errors
///
/// As [`open_regular`]; `Shape` for a file past `cap`.
pub fn read_capped(path: &Path, what: &str, cap: u64) -> Result<Vec<u8>, Refusal> {
    let file = open_regular(path, what)?;
    let len = file.metadata().map_err(|e| io(what, &e))?.len();
    if len > cap {
        return Err(bad(format!("{what}: {len} bytes, past the bound of {cap}")));
    }
    let mut out = Vec::with_capacity(len as usize);
    file.take(cap + 1)
        .read_to_end(&mut out)
        .map_err(|e| io(what, &e))?;
    if out.len() as u64 > cap {
        return Err(bad(format!("{what}: grew past the bound of {cap}")));
    }
    Ok(out)
}

/// A companion JSON file's bytes: a regular file of at most
/// [`JSON_BYTES_MAX`].
///
/// # Errors
///
/// As [`read_capped`].
pub fn read_json_file(path: &Path, what: &str) -> Result<Vec<u8>, Refusal> {
    read_capped(path, what, JSON_BYTES_MAX)
}

fn text_of(bytes: Vec<u8>, what: &str) -> Result<String, Refusal> {
    String::from_utf8(bytes).map_err(|_| bad(format!("{what}: not UTF-8")))
}

/// A safetensors shard or blob opened as [`open_regular`] does.
fn open_shard(path: &Path) -> Result<SafetensorsShard<BufReader<File>>, Refusal> {
    let file = open_regular(path, "shard")?;
    Ok(SafetensorsShard::from_reader(BufReader::new(file))?)
}

/// Create `path` and write `bytes`, refusing any entry already there
/// (never following or replacing a link).
fn write_new(path: &Path, bytes: &[u8]) -> Result<(), Refusal> {
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| io(&leaf(path), &e))?;
    f.write_all(bytes).map_err(|e| io(&leaf(path), &e))?;
    f.flush().map_err(|e| io(&leaf(path), &e))
}

/// Copy the regular file `from` ([`open_regular`]) to the new file `to`
/// ([`write_new`]'s rule), refusing a source longer than `cap` bytes when
/// there is one (before any byte is written, and again if it grows while
/// it is copied). Returns the bytes copied.
fn copy_new(from: &Path, to: &Path, cap: Option<u64>) -> Result<u64, Refusal> {
    let what = leaf(from);
    let mut src = open_regular(from, &what)?;
    if let Some(cap) = cap {
        let len = src.metadata().map_err(|e| io(&what, &e))?.len();
        if len > cap {
            return Err(bad(format!("{what}: {len} bytes, past the bound of {cap}")));
        }
    }
    let dst = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(to)
        .map_err(|e| io(&leaf(to), &e))?;
    let mut out = BufWriter::with_capacity(1 << 22, dst);
    let n = match cap {
        Some(cap) => std::io::copy(&mut (&mut src).take(cap + 1), &mut out),
        None => std::io::copy(&mut src, &mut out),
    }
    .map_err(|e| io(&what, &e))?;
    if cap.is_some_and(|cap| n > cap) {
        return Err(bad(format!(
            "{what}: grew past the bound of {}",
            cap.unwrap_or(0)
        )));
    }
    out.flush().map_err(|e| io(&leaf(to), &e))?;
    Ok(n)
}

/// Make `dst` the output directory: created when absent (its parent must
/// exist), or taken when it is an empty real directory (not a link), such
/// as a [`Staging`] directory.
fn output_dir(dst: &Path) -> Result<(), Refusal> {
    match std::fs::symlink_metadata(dst) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            std::fs::create_dir(dst).map_err(|e| io("output directory", &e))
        }
        Err(e) => Err(io("output directory", &e)),
        Ok(m) if m.is_dir() && !m.file_type().is_symlink() => {
            let mut entries = std::fs::read_dir(dst).map_err(|e| io("output directory", &e))?;
            if entries.next().is_some() {
                Err(bad("output directory: not empty"))
            } else {
                Ok(())
            }
        }
        Ok(_) => Err(bad("output directory: not a directory (or a link)")),
    }
}

/// A new checkpoint directory being written: a fresh hidden sibling of
/// the destination (`.<name>.partial-<pid>-<stamp>`, made with an
/// exclusive create, so nothing there before is reused), renamed onto the
/// destination by [`Staging::publish`] once complete, and removed with
/// everything in it when dropped unpublished (a failed run).
#[derive(Debug)]
pub struct Staging {
    dir: PathBuf,
    dst: PathBuf,
    published: bool,
}

fn refuse_existing(dst: &Path) -> Result<(), Refusal> {
    match std::fs::symlink_metadata(dst) {
        Ok(_) => Err(bad(format!(
            "--out {}: already exists; repack writes a new directory",
            dst.display()
        ))),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(io("output directory", &e)),
    }
}

impl Staging {
    /// Stage a new directory for `dst`, which must not exist (not even as
    /// a link). Missing parent directories are created.
    ///
    /// # Errors
    ///
    /// `Shape` for an existing `dst`, a `dst` with no name, or an I/O
    /// failure.
    pub fn new(dst: &Path) -> Result<Staging, Refusal> {
        refuse_existing(dst)?;
        let name = dst
            .file_name()
            .ok_or_else(|| bad(format!("--out {}: no directory name", dst.display())))?;
        let parent = match dst.parent() {
            Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
            _ => PathBuf::from("."),
        };
        std::fs::create_dir_all(&parent).map_err(|e| io("output parent directory", &e))?;
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = parent.join(format!(
            ".{}.partial-{}-{stamp:x}",
            name.to_string_lossy(),
            std::process::id()
        ));
        std::fs::create_dir(&dir).map_err(|e| io("staging directory", &e))?;
        Ok(Staging {
            dir,
            dst: dst.to_path_buf(),
            published: false,
        })
    }

    /// The directory to write into.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.dir
    }

    /// Put the staged directory at the destination: first claim the name
    /// with an exclusive `mkdir` (which fails for anything already there,
    /// an empty directory or a link included, so a directory created
    /// after [`Staging::new`] looked is refused, never replaced), then
    /// `rename` the staged directory onto that empty directory of ours.
    /// Plain `rename` (safe Rust has no `RENAME_NOREPLACE`; the crate
    /// allows no raw system calls outside its GPU bindings) replaces an *empty*
    /// directory but never one holding files, so only a process that
    /// removes our claimed directory and recreates it in the instant
    /// before the rename could still be replaced.
    ///
    /// # Errors
    ///
    /// `Shape` when the destination exists, or the claim or the rename
    /// fails (the staged directory is then removed, and so is the claim).
    pub fn publish(mut self) -> Result<(), Refusal> {
        match std::fs::create_dir(&self.dst) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                return Err(bad(format!(
                    "--out {}: already exists; repack writes a new directory",
                    self.dst.display()
                )));
            }
            Err(e) => return Err(io("publishing the output", &e)),
        }
        if let Err(e) = std::fs::rename(&self.dir, &self.dst) {
            // Only our own empty claim is removed.
            let _ = std::fs::remove_dir(&self.dst);
            return Err(io("publishing the output", &e));
        }
        self.published = true;
        Ok(())
    }
}

impl Drop for Staging {
    fn drop(&mut self) {
        if !self.published {
            // remove_dir_all removes links, never what they point to.
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }
}

/// The expert banks' precision per layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoeScheme {
    /// One precision for every layer.
    Uniform(LowBits),
    /// `core` for the looped layers (`loop_start..loop_end`), `outer` for
    /// the rest.
    Split {
        /// The layers outside the loop.
        outer: LowBits,
        /// The looped layers.
        core: LowBits,
    },
}

impl MoeScheme {
    /// The precision of `layer`'s banks.
    #[must_use]
    pub const fn bits(self, layer: usize, loop_start: usize, loop_end: usize) -> LowBits {
        match self {
            MoeScheme::Uniform(b) => b,
            MoeScheme::Split { outer, core } => {
                if layer >= loop_start && layer < loop_end {
                    core
                } else {
                    outer
                }
            }
        }
    }

    /// Its command-line name (`q3`, `q2`, `hybrid-q2-q3`).
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            MoeScheme::Uniform(LowBits::Q3) => "q3",
            MoeScheme::Uniform(LowBits::Q2) => "q2",
            MoeScheme::Split {
                outer: LowBits::Q2,
                core: LowBits::Q3,
            } => "hybrid-q2-q3",
            MoeScheme::Split { .. } => "split",
        }
    }

    /// The scheme a command line names.
    #[must_use]
    pub fn from_name(name: &str) -> Option<MoeScheme> {
        match name {
            "q3" => Some(MoeScheme::Uniform(LowBits::Q3)),
            "q2" => Some(MoeScheme::Uniform(LowBits::Q2)),
            "hybrid-q2-q3" => Some(MoeScheme::Split {
                outer: LowBits::Q2,
                core: LowBits::Q3,
            }),
            _ => None,
        }
    }
}

// ------------------------------------------------------------------ decoding

/// The value of MXFP8's E8M0 scale byte: `2^(e - 127)`; 255 is NaN.
#[must_use]
pub fn e8m0_to_f32(e: u8) -> f32 {
    if e == 0xff {
        return f32::NAN;
    }
    // 2^(e - 127) exactly: e = 0 is 2^-127 (a subnormal f32), the rest
    // normal.
    if e == 0 {
        f32::from_bits(0x0040_0000)
    } else {
        f32::from_bits(u32::from(e) << 23)
    }
}

/// One NVFP4 row (`k` columns) to `f32`: `words` its `k / 8` code words,
/// `scales` its `k / 16` E4M3 block scales, `outer` the expert's `amax /
/// denominator`.
pub fn decode_nvfp4_row(words: &[u32], scales: &[u8], outer: f32, out: &mut [f32]) {
    for (c, o) in out.iter_mut().enumerate() {
        let code = (words[c / 8] >> (4 * (c % 8))) & 0xf;
        let block = e4m3_to_f32(scales[c / 16]);
        *o = e2m1_to_f32(code as u8) * block * outer;
    }
}

/// One MXFP8 row (`k` columns) to `f32`: `words` its `k / 4` words of four
/// E4M3FN bytes (element `c` at byte `c % 4`), `scales` its `k / 32` E8M0
/// scales.
pub fn decode_mxfp8_row(words: &[u32], scales: &[u8], out: &mut [f32]) {
    for (c, o) in out.iter_mut().enumerate() {
        let byte = ((words[c / 4] >> (8 * (c % 4))) & 0xff) as u8;
        *o = e4m3_to_f32(byte) * e8m0_to_f32(scales[c / 32]);
    }
}

// ---------------------------------------------------------------- quantizing

/// Squared error of a group under (bf16) `scale` and `bias` and its levels.
fn group_error(w: &[f32; LOWBIT_GROUP], q: &[u8; LOWBIT_GROUP], scale: u16, bias: u16) -> f64 {
    let (s, b) = (f64::from(bf16_to_f32(scale)), f64::from(bf16_to_f32(bias)));
    w.iter()
        .zip(q)
        .map(|(&x, &l)| {
            let d = s * f64::from(l) + b - f64::from(x);
            d * d
        })
        .sum()
}

/// The fractions of the range a search candidate trims from each end.
const TRIMS: [f32; 4] = [0.0, 0.04, 0.08, 0.13];

/// Least-squares refinements of the best candidate's scale and bias.
const REFINES: usize = 2;

/// Quantize one group of 128 with the smallest squared error this search
/// finds: round-to-nearest over the full range ([`quantize_group_rtn`]),
/// ranges trimmed by [`TRIMS`] at either end, then [`REFINES`] least-squares
/// fits of scale and bias to the best levels (each rounded to bf16 and its
/// levels recomputed). Never worse than round-to-nearest.
#[must_use]
pub fn quantize_group_search(
    bits: LowBits,
    w: &[f32; LOWBIT_GROUP],
) -> ([u8; LOWBIT_GROUP], u16, u16) {
    let (mut q, mut scale, mut bias) = quantize_group_rtn(bits, w);
    let mut err = group_error(w, &q, scale, bias);
    let lo = w.iter().copied().fold(f32::INFINITY, f32::min);
    let hi = w.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let range = hi - lo;
    if !(range.is_finite() && range > 0.0) {
        return (q, scale, bias);
    }
    let top = f32::from(bits.top());
    let consider = |s: f32,
                    b: f32,
                    q: &mut [u8; LOWBIT_GROUP],
                    scale: &mut u16,
                    bias: &mut u16,
                    err: &mut f64| {
        if !(s.is_finite() && s > 0.0 && b.is_finite()) {
            return;
        }
        let (sb, bb) = (f32_to_bf16(s.max(f32::MIN_POSITIVE)), f32_to_bf16(b));
        let levels = levels_for(bits, w, sb, bb);
        let e = group_error(w, &levels, sb, bb);
        if e < *err {
            *q = levels;
            *scale = sb;
            *bias = bb;
            *err = e;
        }
    };
    for &a in &TRIMS {
        for &z in &TRIMS {
            if a == 0.0 && z == 0.0 {
                continue;
            }
            let l = lo + a * range;
            let h = hi - z * range;
            if h > l {
                consider((h - l) / top, l, &mut q, &mut scale, &mut bias, &mut err);
            }
        }
    }
    for _ in 0..REFINES {
        // min over (s, b) of sum (s q_i + b - w_i)^2 for the current levels.
        let n = LOWBIT_GROUP as f64;
        let (mut sq, mut sqq, mut sw, mut sqw) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        for (&x, &l) in w.iter().zip(&q) {
            let (l, x) = (f64::from(l), f64::from(x));
            sq += l;
            sqq += l * l;
            sw += x;
            sqw += l * x;
        }
        let det = n * sqq - sq * sq;
        if det.abs() < 1e-12 {
            break;
        }
        let s = (n * sqw - sq * sw) / det;
        let b = (sw - s * sq) / n;
        consider(s as f32, b as f32, &mut q, &mut scale, &mut bias, &mut err);
    }
    (q, scale, bias)
}

/// Quantize `rows` rows of `k` (row-major `f32`) to a low-bit matrix's
/// words and scale words, appending to `qw` and `sb`; returns the squared
/// error and the squared sum of the weights (for the relative error).
pub fn quantize_rows(
    bits: LowBits,
    k: usize,
    rows: &[f32],
    qw: &mut Vec<u32>,
    sb: &mut Vec<u32>,
) -> (f64, f64) {
    let (mut err, mut norm) = (0.0_f64, 0.0_f64);
    for row in rows.chunks_exact(k) {
        for g in row.as_chunks::<LOWBIT_GROUP>().0 {
            let (q, s, b) = quantize_group_search(bits, g);
            err += group_error(g, &q, s, b);
            norm += g.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>();
            pack_group(bits, &q, qw);
            sb.push(scale_word(s, b));
        }
    }
    (err, norm)
}

// ------------------------------------------------------------- the source

/// One source tensor: its blob and its name inside it.
#[derive(Clone, Debug)]
struct Blob {
    name: String,
    path: PathBuf,
}

/// The published checkpoint: where each tensor and JSON file is.
///
/// In an Ollama store each tensor has a blob of its own, and a quantized
/// bank's `_scale` sits in its weight's blob. A Hugging Face download keeps
/// many tensors to a shard; it is listed the same way (a `_scale` beside
/// its weight is not a tensor of its own), and each lookup goes by the
/// tensor's own name.
#[derive(Debug)]
pub struct SourceStore {
    tensors: Vec<Blob>,
    files: Vec<Blob>,
    /// Every tensor's shard, by name (sorted): empty for an Ollama store.
    by_name: Vec<Blob>,
}

/// The JSON files a checkpoint directory carries over, by name.
pub const SOURCE_FILES: [&str; 5] = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
];

/// A shard name from an index: a plain `.safetensors` file name in the
/// download's own directory.
fn shard_name_ok(name: &str) -> bool {
    Path::new(name)
        .file_name()
        .is_some_and(|f| f == std::ffi::OsStr::new(name))
        && name.ends_with(".safetensors")
        && !name.starts_with('.')
}

fn json_field<'a>(
    members: &'a [(String, slipstone_text::go_json::Json)],
    key: &str,
) -> Option<&'a slipstone_text::go_json::Json> {
    members.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v)
}

impl SourceStore {
    /// Read `manifest` (relative to `root`) and resolve every layer's blob
    /// under `root/blobs`.
    ///
    /// # Errors
    ///
    /// `Shape` for a manifest that is not JSON, names no tensors, or names a
    /// digest that is not `sha256:` and 64 hex digits.
    pub fn open(root: &Path, manifest: &Path) -> Result<SourceStore, Refusal> {
        use slipstone_text::go_json::{Json, parse};
        let text = text_of(
            read_capped(&root.join(manifest), "manifest", JSON_BYTES_MAX)?,
            "manifest",
        )?;
        let json = parse(&text).map_err(|e| bad(format!("manifest: {}", e.0)))?;
        let Json::Object(top) = &json else {
            return Err(bad("manifest: not an object"));
        };
        let Some(Json::Array(layers)) = json_field(top, "layers") else {
            return Err(bad("manifest: no layers"));
        };
        let (mut tensors, mut files) = (Vec::new(), Vec::new());
        for l in layers {
            let Json::Object(m) = l else { continue };
            let s = |k: &str| match json_field(m, k) {
                Some(Json::String(v)) => Some(v.clone()),
                _ => None,
            };
            let (Some(media), Some(digest)) = (s("mediaType"), s("digest")) else {
                continue;
            };
            let Some(name) = s("name") else { continue };
            let hex = digest
                .strip_prefix("sha256:")
                .filter(|h| h.len() == 64 && h.bytes().all(|b| b.is_ascii_hexdigit()))
                .ok_or_else(|| bad(format!("manifest: digest {digest}")))?;
            let blob = Blob {
                name,
                path: root.join("blobs").join(format!("sha256-{hex}")),
            };
            if media.ends_with(".tensor") {
                tensors.push(blob);
            } else if media.ends_with(".json") {
                files.push(blob);
            }
        }
        if tensors.is_empty() {
            return Err(bad("manifest: no tensors"));
        }
        Ok(SourceStore {
            tensors,
            files,
            by_name: Vec::new(),
        })
    }

    /// Read a Hugging Face download in `dir`: the shards that
    /// `model.safetensors.index.json` names (else every `*.safetensors`
    /// file there), each shard's header for its tensor names, and the JSON
    /// files of [`SOURCE_FILES`] beside them.
    ///
    /// # Errors
    ///
    /// `Shape` for an index that is not JSON or names a shard outside
    /// `dir`, no shards, a tensor in two shards, or a shard whose header
    /// does not parse.
    pub fn open_hf(dir: &Path) -> Result<SourceStore, Refusal> {
        use slipstone_text::go_json::{Json, parse};
        let index = dir.join("model.safetensors.index.json");
        let mut shards: Vec<String> = Vec::new();
        // Any entry at the index's name is read as the index (a link or a
        // directory there is refused, not passed over).
        if std::fs::symlink_metadata(&index).is_ok() {
            let text = text_of(read_capped(&index, "index", INDEX_BYTES_MAX)?, "index")?;
            let json = parse(&text).map_err(|e| bad(format!("index: {}", e.0)))?;
            let Json::Object(top) = &json else {
                return Err(bad("index: not an object"));
            };
            let Some(Json::Object(map)) = json_field(top, "weight_map") else {
                return Err(bad("index: no weight_map"));
            };
            for (_, v) in map {
                let Json::String(name) = v else {
                    return Err(bad("index: a weight_map value that is not a file name"));
                };
                if !shard_name_ok(name) {
                    return Err(bad(format!(
                        "index: shard {name:?} is not a .safetensors file here"
                    )));
                }
                if !shards.contains(name) {
                    shards.push(name.clone());
                }
            }
        } else {
            for entry in std::fs::read_dir(dir).map_err(|e| io("download directory", &e))? {
                let entry = entry.map_err(|e| io("download directory", &e))?;
                if let Some(name) = entry.file_name().to_str()
                    && shard_name_ok(name)
                {
                    shards.push(name.to_owned());
                }
            }
        }
        shards.sort();
        if shards.is_empty() {
            return Err(bad(format!("{}: no .safetensors files", dir.display())));
        }
        let mut by_name = Vec::new();
        for shard in &shards {
            let path = dir.join(shard);
            let sh = open_shard(&path)?;
            for t in sh.header().tensors() {
                by_name.push(Blob {
                    name: t.name().to_owned(),
                    path: path.clone(),
                });
            }
        }
        by_name.sort_by(|a, b| a.name.cmp(&b.name));
        if let Some(w) = by_name.windows(2).find(|w| w[0].name == w[1].name) {
            return Err(bad(format!("tensor {} is in two shards", w[0].name)));
        }
        let held = |n: &str| by_name.binary_search_by(|b| b.name.as_str().cmp(n)).is_ok();
        let tensors = by_name
            .iter()
            .filter(|b| !b.name.strip_suffix("_scale").is_some_and(held))
            .cloned()
            .collect();
        let files = SOURCE_FILES
            .iter()
            .map(|f| Blob {
                name: (*f).to_owned(),
                path: dir.join(f),
            })
            // Present in any form: a link or a directory there is refused
            // when it is read, not passed over.
            .filter(|b| std::fs::symlink_metadata(&b.path).is_ok())
            .collect();
        Ok(SourceStore {
            tensors,
            files,
            by_name,
        })
    }

    /// Tensor names.
    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.iter().map(|b| b.name.as_str())
    }

    /// The JSON file `name`'s bytes (`config.json`, `tokenizer.json`, ...).
    ///
    /// # Errors
    ///
    /// `Shape` for a file the manifest does not name or that cannot be read.
    pub fn file(&self, name: &str) -> Result<Vec<u8>, Refusal> {
        let b = self
            .files
            .iter()
            .find(|b| b.name == name)
            .ok_or_else(|| bad(format!("no {name} in the source")))?;
        read_json_file(&b.path, name)
    }

    fn shard(&self, name: &str) -> Result<SafetensorsShard<BufReader<File>>, Refusal> {
        let b = self
            .tensors
            .iter()
            .find(|b| b.name == name)
            .ok_or_else(|| bad(format!("no tensor {name} in the source")))?;
        open_shard(&b.path)
    }

    /// The tensor `name` (looked up in its blob, where it may sit beside
    /// others such as its `_scale`): dtype, shape and bytes.
    ///
    /// # Errors
    ///
    /// `Shape` for a tensor the manifest or its blob does not hold.
    pub fn tensor(
        &self,
        blob: &str,
        name: &str,
    ) -> Result<(SafeDtype, Vec<usize>, Vec<u8>), Refusal> {
        let mut shard = if self.by_name.is_empty() {
            self.shard(blob)?
        } else {
            let at = self
                .by_name
                .binary_search_by(|b| b.name.as_str().cmp(name))
                .map_err(|_| bad(format!("no tensor {name} in the source")))?;
            open_shard(&self.by_name[at].path)?
        };
        let t = shard.header().tensor(name)?.clone();
        let bytes = shard.read_tensor_bytes(name)?;
        Ok((t.dtype(), t.shape().to_vec(), bytes))
    }

    /// The tensor `name` from its own blob.
    ///
    /// # Errors
    ///
    /// As [`SourceStore::tensor`].
    pub fn own(&self, name: &str) -> Result<(SafeDtype, Vec<usize>, Vec<u8>), Refusal> {
        self.tensor(name, name)
    }
}

fn words_of(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
        .collect()
}

fn f32s_of(dtype: SafeDtype, bytes: &[u8], what: &str) -> Result<Vec<f32>, Refusal> {
    match dtype {
        SafeDtype::F32 => Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect()),
        SafeDtype::BF16 => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| bf16_to_f32(u16::from_le_bytes(*b)))
            .collect()),
        d => Err(bad(format!(
            "{what}: {} where F32 or BF16 was expected",
            d.name()
        ))),
    }
}

/// A decoded expert bank's source kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceBank {
    /// NVFP4 (`_amax` and `_outer_scale_denominator` present).
    Nvfp4,
    /// MXFP8 (no `_amax`).
    Mxfp8,
}

impl SourceBank {
    /// Its name in the report.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            SourceBank::Nvfp4 => "nvfp4",
            SourceBank::Mxfp8 => "mxfp8",
        }
    }
}

/// One bank decoded and requantized, and what was measured on it.
#[derive(Debug)]
pub struct RepackedBank {
    /// The source kind.
    pub source: SourceBank,
    /// The precision written.
    pub bits: LowBits,
    /// `(experts, rows, k)`.
    pub dims: (usize, usize, usize),
    /// Words, `[experts, rows, k / 128, words]`.
    pub qw: Vec<u32>,
    /// Scale words, `[experts, rows, k / 128]`.
    pub sb: Vec<u32>,
    /// Sum of squared requantization errors over sum of squared weights.
    pub rel_mse: f64,
    /// The largest |weight| decoded, and the largest NVFP4 `amax` (0 for
    /// MXFP8): the decode's scale check.
    pub max_abs: (f32, f32),
}

/// Decode bank `name` (`...experts.w13_weight` or `...w2_weight`) of
/// `experts x rows x k` and requantize it to `bits` on `threads` threads,
/// a contiguous range of experts each. With `deinterleave` (w13), output
/// row `j < rows / 2` is source row `2 j` (gate) and row `rows / 2 + j` is
/// source row `2 j + 1` (up).
///
/// # Errors
///
/// `Shape` for a bank of another layout, a denominator that is not finite
/// and positive, an `amax` that is not finite and non-negative, a NaN or
/// infinite decoded weight, or a source that cannot be read.
pub fn repack_bank(
    src: &SourceStore,
    name: &str,
    (experts, rows, k): (usize, usize, usize),
    bits: LowBits,
    deinterleave: bool,
    threads: usize,
) -> Result<RepackedBank, Refusal> {
    if rows == 0 || k == 0 || !k.is_multiple_of(LOWBIT_GROUP) || (deinterleave && rows % 2 != 0) {
        return Err(bad(format!("{name}: {experts} x {rows} x {k}")));
    }
    let (wd, ws, weights) = src.tensor(name, name)?;
    let scale_name = format!("{name}_scale");
    let (sd, ss, scales) = src.tensor(name, &scale_name)?;
    let has_amax = src.tensor_names().any(|n| n == format!("{name}_amax"));
    let source = if has_amax {
        SourceBank::Nvfp4
    } else {
        SourceBank::Mxfp8
    };
    let (per_word, per_scale) = match source {
        SourceBank::Nvfp4 => (8, 16),
        SourceBank::Mxfp8 => (4, 32),
    };
    // The store's `U32` words, or the release's bytes of them (see the
    // module docs): the same little-endian bytes either way.
    let words_per_row = k / per_word;
    let layout_ok = match (wd, source) {
        (SafeDtype::U32, _) => ws == [experts, rows, words_per_row],
        (SafeDtype::U8, _) | (SafeDtype::F8E4M3, SourceBank::Mxfp8) => {
            ws == [experts, rows, 4 * words_per_row]
        }
        _ => false,
    };
    if !layout_ok {
        return Err(bad(format!(
            "{name}: {} {ws:?} (want U32 {:?}{})",
            wd.name(),
            [experts, rows, words_per_row],
            match source {
                SourceBank::Nvfp4 => format!(" or U8 {:?}", [experts, rows, 4 * words_per_row]),
                SourceBank::Mxfp8 =>
                    format!(" or F8_E4M3/U8 {:?}", [experts, rows, 4 * words_per_row]),
            }
        )));
    }
    if !matches!(sd, SafeDtype::U8 | SafeDtype::F8E4M3) || ss != [experts, rows, k / per_scale] {
        return Err(bad(format!("{scale_name}: {} {ss:?}", sd.name())));
    }
    let outer: Vec<f32> = if source == SourceBank::Nvfp4 {
        let (ad, ash, amax) = src.own(&format!("{name}_amax"))?;
        let (dd, dsh, den) = src.own(&format!("{name}_outer_scale_denominator"))?;
        if ash != [experts] || dsh != [1] {
            return Err(bad(format!("{name}: amax {ash:?}, denominator {dsh:?}")));
        }
        let amax = f32s_of(ad, &amax, "amax")?;
        let den = f32s_of(dd, &den, "denominator")?
            .first()
            .copied()
            .filter(|d| d.is_finite() && *d > 0.0)
            .ok_or_else(|| {
                bad(format!(
                    "{name}_outer_scale_denominator: not finite and positive"
                ))
            })?;
        if let Some(e) = amax.iter().position(|a| !(a.is_finite() && *a >= 0.0)) {
            return Err(bad(format!(
                "{name}_amax[{e}]: not finite and non-negative"
            )));
        }
        amax.iter()
            .map(|&a| (f64::from(a) / f64::from(den)) as f32)
            .collect()
    } else {
        Vec::new()
    };
    let amax_peak = if source == SourceBank::Nvfp4 {
        let (ad, _, amax) = src.own(&format!("{name}_amax"))?;
        f32s_of(ad, &amax, "amax")?
            .into_iter()
            .fold(0.0_f32, f32::max)
    } else {
        0.0
    };
    let words = words_of(&weights);
    drop(weights);
    let groups = k / LOWBIT_GROUP;
    let (wpr, spr) = (k / per_word, k / per_scale);
    let threads = threads.clamp(1, experts.max(1));
    let per = experts.div_ceil(threads);
    let results: Vec<Result<(Vec<u32>, Vec<u32>, f64, f64, f32), Refusal>> =
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..threads)
                .map(|t| {
                    let (words, scales, outer) = (&words, &scales, &outer);
                    scope.spawn(move || {
                        let (first, last) = (t * per, ((t + 1) * per).min(experts));
                        let n = last.saturating_sub(first);
                        let mut qw = Vec::with_capacity(n * rows * groups * bits.words());
                        let mut sb = Vec::with_capacity(n * rows * groups);
                        let (mut err, mut norm, mut peak) = (0.0_f64, 0.0_f64, 0.0_f32);
                        let mut dense = vec![0.0_f32; rows * k];
                        let mut row = vec![0.0_f32; k];
                        for e in first..last {
                            for r in 0..rows {
                                let at = e * rows + r;
                                let w = &words[at * wpr..(at + 1) * wpr];
                                let s = &scales[at * spr..(at + 1) * spr];
                                match source {
                                    SourceBank::Nvfp4 => decode_nvfp4_row(w, s, outer[e], &mut row),
                                    SourceBank::Mxfp8 => decode_mxfp8_row(w, s, &mut row),
                                }
                                if let Some(c) = row.iter().position(|v| !v.is_finite()) {
                                    return Err(bad(format!("{name}[{e}][{r}][{c}]: not finite")));
                                }
                                peak = row.iter().fold(peak, |m, v| m.max(v.abs()));
                                let to = if deinterleave {
                                    if r % 2 == 0 { r / 2 } else { rows / 2 + r / 2 }
                                } else {
                                    r
                                };
                                dense[to * k..(to + 1) * k].copy_from_slice(&row);
                            }
                            let (e2, n2) = quantize_rows(bits, k, &dense, &mut qw, &mut sb);
                            err += e2;
                            norm += n2;
                        }
                        Ok((qw, sb, err, norm, peak))
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .unwrap_or_else(|_| Err(bad("a repack thread panicked")))
                })
                .collect()
        });
    let mut qw = Vec::with_capacity(experts * rows * groups * bits.words());
    let mut sb = Vec::with_capacity(experts * rows * groups);
    let (mut err, mut norm, mut peak) = (0.0_f64, 0.0_f64, 0.0_f32);
    for r in results {
        let (q, s, e, n, p) = r?;
        qw.extend_from_slice(&q);
        sb.extend_from_slice(&s);
        err += e;
        norm += n;
        peak = peak.max(p);
    }
    Ok(RepackedBank {
        source,
        bits,
        dims: (experts, rows, k),
        qw,
        sb,
        rel_mse: if norm > 0.0 { err / norm } else { 0.0 },
        max_abs: (peak, amax_peak),
    })
}

// ------------------------------------------------------- the attention

/// How a repack stores the attention projections.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttnQuant {
    /// BF16, verbatim.
    Bf16,
    /// affine `q8_0` (MLX affine 8-bit, groups of 64).
    Q8,
}

impl AttnQuant {
    /// The option's name (`bf16`, `q8`).
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            AttnQuant::Bf16 => "bf16",
            AttnQuant::Q8 => "q8",
        }
    }

    /// The option `name` names.
    #[must_use]
    pub fn from_name(name: &str) -> Option<AttnQuant> {
        [AttnQuant::Bf16, AttnQuant::Q8]
            .into_iter()
            .find(|q| q.name() == name)
    }
}

/// The attention projections [`AttnQuant::Q8`] quantizes (`attn.<stem>.weight`).
pub const ATTN_Q8_STEMS: [&str; 6] = ["wq_du", "wk_dv", "wv_dv", "wo_ud", "gate_attn", "wr_du"];

/// The `q8_0` stem of a layer tensor `name` that [`AttnQuant::Q8`]
/// quantizes (`model.llm.layers.N.attn.<stem>`), if it is one.
fn attn_q8_stem(name: &str) -> Option<&str> {
    let stem = name.strip_suffix(".weight")?;
    let (_, last) = stem.rsplit_once(".attn.")?;
    (stem.starts_with("model.llm.layers.") && ATTN_Q8_STEMS.contains(&last)).then_some(stem)
}

/// A layer tensor as written under `quant`: an attention projection of
/// [`ATTN_Q8_STEMS`] (BF16 `[rows, k]`, `k` a multiple of 64) as its three
/// `q8_0` tensors and its relative squared error (`sum (w - w')^2 / sum
/// w^2`), any other tensor verbatim.
///
/// # Errors
///
/// `Shape` for a listed projection of another dtype or shape; as
/// [`Q8HostMatrix::quantize`].
pub fn layer_tensor_out(
    name: &str,
    dtype: SafeDtype,
    shape_: Vec<usize>,
    raw: Vec<u8>,
    quant: AttnQuant,
) -> Result<(Vec<TensorOut>, Option<f64>), Refusal> {
    let (AttnQuant::Q8, Some(stem)) = (quant, attn_q8_stem(name)) else {
        return Ok((
            vec![TensorOut {
                name: name.to_owned(),
                dtype,
                shape: shape_,
                data: raw,
            }],
            None,
        ));
    };
    let (rows, k) = match shape_.as_slice() {
        [r, k] if dtype == SafeDtype::BF16 && k % 64 == 0 && raw.len() == r * k * 2 => (*r, *k),
        _ => return Err(bad(format!("{name}: {} {shape_:?} for q8_0", dtype.name()))),
    };
    let w: Vec<f32> = raw
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| bf16_to_f32(u16::from_le_bytes(*b)))
        .collect();
    drop(raw);
    let m = Q8HostMatrix::quantize(rows, k, &w)?;
    let (mut err, mut norm) = (0.0_f64, 0.0_f64);
    for (&a, b) in w.iter().zip(m.dequantize()) {
        err += (f64::from(a) - b).powi(2);
        norm += f64::from(a).powi(2);
    }
    let rel = if norm > 0.0 { err / norm } else { 0.0 };
    let groups = k / 64;
    Ok((
        vec![
            TensorOut {
                name: format!("{stem}.q8.q"),
                dtype: SafeDtype::U8,
                shape: vec![rows, k],
                data: m.q().to_vec(),
            },
            TensorOut {
                name: format!("{stem}.q8.scales"),
                dtype: SafeDtype::BF16,
                shape: vec![rows, groups],
                data: halves_bytes(m.scales()),
            },
            TensorOut {
                name: format!("{stem}.q8.biases"),
                dtype: SafeDtype::BF16,
                shape: vec![rows, groups],
                data: halves_bytes(m.biases()),
            },
        ],
        Some(rel),
    ))
}

/// Turn the slipstone checkpoint at `src` (BF16 attention) into one
/// at `dst` (created if absent, else an empty real directory such as a
/// [`Staging`] one) with its attention as `quant` says: the
/// JSON files and `globals.safetensors` copied, each `layer-NN.safetensors`
/// rewritten with [`layer_tensor_out`] (the expert banks and every other
/// tensor byte for byte, the metadata kept and `attention` added). A
/// tensor already in `q8_0` passes through. No source store is read.
///
/// # Errors
///
/// `Shape` for a directory without `layers` layer files; as the readers,
/// [`layer_tensor_out`] and [`write_safetensors`].
pub fn upgrade_checkpoint(
    src: &Path,
    dst: &Path,
    layers: usize,
    quant: AttnQuant,
    progress: &mut dyn FnMut(&str),
) -> Result<RepackReport, Refusal> {
    if src.canonicalize().ok() == dst.canonicalize().ok() {
        return Err(bad("the upgrade writes a new directory"));
    }
    output_dir(dst)?;
    let mut report = RepackReport::default();
    for name in [
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "globals.safetensors",
    ] {
        // Companion JSON is bounded as the readers bound it; the tensor
        // file is the checkpoint's own data.
        let cap = name.ends_with(".json").then_some(JSON_BYTES_MAX);
        let bytes = copy_new(&src.join(name), &dst.join(name), cap)?;
        report.files.push((name.to_owned(), bytes));
        progress(name);
    }
    for layer in 0..layers {
        let file = format!("layer-{layer:02}.safetensors");
        let mut sh = open_shard(&src.join(&file))?;
        let mut meta: Vec<(String, String)> = sh
            .header()
            .metadata()
            .iter()
            .filter(|(k, _)| k != "attention")
            .cloned()
            .collect();
        meta.push(("attention".to_owned(), quant.name().to_owned()));
        let listed: Vec<(String, SafeDtype, Vec<usize>)> = sh
            .header()
            .tensors()
            .iter()
            .map(|t| (t.name().to_owned(), t.dtype(), t.shape().to_vec()))
            .collect();
        let mut tensors = Vec::with_capacity(listed.len() + 12);
        for (name, dtype, dims) in listed {
            let raw = sh.read_tensor_bytes(&name)?;
            let bytes = raw.len() as u64;
            let (out, rel) = layer_tensor_out(&name, dtype, dims, raw, quant)?;
            if name.contains(".mlp.experts.") {
                report.expert_bytes += bytes;
            } else {
                report.shared_bytes += out.iter().map(|t| t.data.len() as u64).sum::<u64>();
            }
            if let Some(rel) = rel {
                report.attention.push((name, rel));
            }
            tensors.extend(out);
        }
        let bytes = write_safetensors(&dst.join(&file), tensors, &meta)?;
        report.files.push((file.clone(), bytes));
        progress(&file);
    }
    Ok(report)
}

// ------------------------------------------------------------- the writer

/// One tensor to write.
#[derive(Debug)]
pub struct TensorOut {
    /// Its name.
    pub name: String,
    /// Its dtype.
    pub dtype: SafeDtype,
    /// Its shape.
    pub shape: Vec<usize>,
    /// Its bytes (little-endian, exactly the shape's size).
    pub data: Vec<u8>,
}

impl TensorOut {
    /// A tensor of `U32` words.
    #[must_use]
    pub fn words(name: String, shape: Vec<usize>, words: &[u32]) -> TensorOut {
        let mut raw = Vec::with_capacity(words.len() * 4);
        for w in words {
            raw.extend_from_slice(&w.to_le_bytes());
        }
        TensorOut {
            name,
            dtype: SafeDtype::U32,
            shape,
            data: raw,
        }
    }
}

fn quote_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Write `tensors` as one safetensors file at the new path `path` (the
/// widest dtypes first, so every span is aligned to its element with no
/// gap; the header padded with spaces to a multiple of 8), with
/// `metadata`. Returns the file's bytes.
///
/// # Errors
///
/// `Shape` for a tensor whose bytes differ from its shape's, an entry
/// already at `path` (never followed or replaced), or an I/O failure.
pub fn write_safetensors(
    path: &Path,
    mut tensors: Vec<TensorOut>,
    metadata: &[(String, String)],
) -> Result<u64, Refusal> {
    tensors.sort_by(|a, b| {
        b.dtype
            .bytes()
            .cmp(&a.dtype.bytes())
            .then(a.name.cmp(&b.name))
    });
    let mut header = String::from("{");
    if !metadata.is_empty() {
        header.push_str("\"__metadata__\":{");
        for (i, (k, v)) in metadata.iter().enumerate() {
            if i > 0 {
                header.push(',');
            }
            let _ = write!(header, "{}:{}", quote_json(k), quote_json(v));
        }
        header.push('}');
    }
    let mut offset = 0_usize;
    for (i, t) in tensors.iter().enumerate() {
        let elements: usize = t.shape.iter().product();
        if elements * t.dtype.bytes() != t.data.len() {
            return Err(bad(format!(
                "{}: {} bytes for {:?}",
                t.name,
                t.data.len(),
                t.shape
            )));
        }
        if i > 0 || !metadata.is_empty() {
            header.push(',');
        }
        let dims: Vec<String> = t.shape.iter().map(ToString::to_string).collect();
        let _ = write!(
            header,
            "{}:{{\"dtype\":\"{}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
            quote_json(&t.name),
            t.dtype.name(),
            dims.join(","),
            offset,
            offset + t.data.len()
        );
        offset += t.data.len();
    }
    header.push('}');
    while header.len() % 8 != 0 {
        header.push(' ');
    }
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| io(&path.display().to_string(), &e))?;
    let mut out = BufWriter::with_capacity(1 << 22, file);
    let fail = |e: std::io::Error| io(&path.display().to_string(), &e);
    out.write_all(&(header.len() as u64).to_le_bytes())
        .map_err(fail)?;
    out.write_all(header.as_bytes()).map_err(fail)?;
    for t in &tensors {
        out.write_all(&t.data).map_err(fail)?;
    }
    out.flush().map_err(fail)?;
    Ok(8 + header.len() as u64 + offset as u64)
}

/// The head as affine `q8_0` over its first `rows` rows of `k`: the BF16
/// source widened and quantized a chunk of rows at a time
/// ([`Q8HostMatrix::quantize`] per chunk, so the `f32` copy stays small).
///
/// # Errors
///
/// As [`Q8HostMatrix::quantize`]; `Shape` for a source shorter than `rows *
/// k`.
pub fn quantize_head_q8(bf16: &[u8], rows: usize, k: usize) -> Result<Q8HostMatrix, Refusal> {
    if bf16.len() < rows * k * 2 {
        return Err(bad("head: fewer rows than the unpadded vocabulary"));
    }
    let (mut q, mut scales, mut biases) = (Vec::new(), Vec::new(), Vec::new());
    // head rows quantized per pass, a working-set size only
    let chunk = 4096;
    let mut r = 0;
    while r < rows {
        let n = chunk.min(rows - r);
        let f: Vec<f32> = bf16[r * k * 2..(r + n) * k * 2]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|b| bf16_to_f32(u16::from_le_bytes(*b)))
            .collect();
        let m = Q8HostMatrix::quantize(n, k, &f)?;
        q.extend_from_slice(m.q());
        scales.extend_from_slice(m.scales());
        biases.extend_from_slice(m.biases());
        r += n;
    }
    Q8HostMatrix::new(rows, k, q, scales, biases)
}

fn halves_bytes(v: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 2);
    for x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

/// What a repack wrote and measured.
#[derive(Debug, Default)]
pub struct RepackReport {
    /// Per layer: (layer, w13 source, w13 bits, w13 relative MSE, w2 source,
    /// w2 bits, w2 relative MSE, largest decoded |w|, largest NVFP4 amax).
    pub layers: Vec<(
        usize,
        &'static str,
        &'static str,
        f64,
        &'static str,
        &'static str,
        f64,
        f32,
        f32,
    )>,
    /// Expert bank bytes written (words and scale words).
    pub expert_bytes: u64,
    /// Bytes of every layer's other tensors (verbatim).
    pub shared_bytes: u64,
    /// The `q8_0` head's bytes.
    pub head_bytes: u64,
    /// The embedding's bytes (host memory at run time).
    pub embed_bytes: u64,
    /// Bytes of the global small tensors (norms, queries).
    pub global_small_bytes: u64,
    /// Every file written and its bytes.
    pub files: Vec<(String, u64)>,
    /// Each attention projection written as `q8_0` and its relative squared
    /// error.
    pub attention: Vec<(String, f64)>,
}

/// The source configuration's fields the repack needs.
#[derive(Clone, Copy, Debug)]
pub struct RepackShape {
    /// `hidden_size`.
    pub hidden: usize,
    /// `num_hidden_layers`.
    pub layers: usize,
    /// `n_routed_experts`.
    pub experts: usize,
    /// `intermediate_size` (each expert's).
    pub ffn: usize,
    /// `loop_config.core_start`.
    pub loop_start: usize,
    /// `loop_config.core_end`.
    pub loop_end: usize,
    /// `unpadded_vocab_size`.
    pub unpadded_vocab: usize,
}

/// Repack the store at `src` into `dst` (created if absent, else an empty
/// real directory such as a [`Staging`] one) with `scheme`
/// for the experts and `attn` for the attention projections on `threads`
/// threads, calling `progress` after each file.
///
/// # Errors
///
/// As the readers, [`repack_bank`] and [`write_safetensors`]; `Shape` for a
/// source tensor of an unexpected dtype or shape.
pub fn repack_checkpoint(
    src: &SourceStore,
    dst: &Path,
    shape_: RepackShape,
    (scheme, attn): (MoeScheme, AttnQuant),
    threads: usize,
    progress: &mut dyn FnMut(&str),
) -> Result<RepackReport, Refusal> {
    output_dir(dst)?;
    let mut report = RepackReport::default();
    let h = shape_.hidden;
    for name in SOURCE_FILES {
        let bytes = src.file(name)?;
        write_new(&dst.join(name), &bytes)?;
        report.files.push((name.to_owned(), bytes.len() as u64));
    }
    // The globals.
    let mut globals = Vec::new();
    let names: Vec<String> = src.tensor_names().map(str::to_owned).collect();
    for n in &names {
        let keep = n.starts_with("model.llm.attn_res.")
            || n.starts_with("model.llm.middle_cycle_")
            || n == "model.llm.embed_norm.weight"
            || n == "model.llm.norm.weight"
            || n == "model.llm.embed.weight";
        if !keep {
            continue;
        }
        let (dtype, shape, raw) = src.own(n)?;
        if n == "model.llm.embed.weight" {
            report.embed_bytes += raw.len() as u64;
        } else {
            report.global_small_bytes += raw.len() as u64;
        }
        globals.push(TensorOut {
            name: n.clone(),
            dtype,
            shape,
            data: raw,
        });
    }
    let (hd, hshape, head) = src.own("model.llm.unembed.weight")?;
    if hd != SafeDtype::BF16
        || hshape.len() != 2
        || hshape[1] != h
        || hshape[0] < shape_.unpadded_vocab
    {
        return Err(bad(format!("unembed: {} {hshape:?}", hd.name())));
    }
    let q8 = quantize_head_q8(&head, shape_.unpadded_vocab, h)?;
    drop(head);
    let groups = h / 64;
    let v = shape_.unpadded_vocab;
    report.head_bytes = (q8.q().len() + 2 * (q8.scales().len() + q8.biases().len())) as u64;
    globals.push(TensorOut {
        name: "model.llm.unembed.q8.q".to_owned(),
        dtype: SafeDtype::U8,
        shape: vec![v, h],
        data: q8.q().to_vec(),
    });
    globals.push(TensorOut {
        name: "model.llm.unembed.q8.scales".to_owned(),
        dtype: SafeDtype::BF16,
        shape: vec![v, groups],
        data: halves_bytes(q8.scales()),
    });
    globals.push(TensorOut {
        name: "model.llm.unembed.q8.biases".to_owned(),
        dtype: SafeDtype::BF16,
        shape: vec![v, groups],
        data: halves_bytes(q8.biases()),
    });
    drop(q8);
    let meta = vec![("slipstone_checkpoint".to_owned(), "globals".to_owned())];
    let bytes = write_safetensors(&dst.join("globals.safetensors"), globals, &meta)?;
    report.files.push(("globals.safetensors".to_owned(), bytes));
    progress("globals.safetensors");
    // The layers.
    let (e, f) = (shape_.experts, shape_.ffn);
    for layer in 0..shape_.layers {
        let prefix = format!("model.llm.layers.{layer}.");
        let mut tensors = Vec::new();
        for n in names.iter().filter(|n| n.starts_with(&prefix)) {
            if n.contains(".mlp.experts.") {
                continue;
            }
            let (dtype, shape, raw) = src.own(n)?;
            let (out, rel) = layer_tensor_out(n, dtype, shape, raw, attn)?;
            report.shared_bytes += out.iter().map(|t| t.data.len() as u64).sum::<u64>();
            if let Some(rel) = rel {
                report.attention.push((n.clone(), rel));
            }
            tensors.extend(out);
        }
        let bits = scheme.bits(layer, shape_.loop_start, shape_.loop_end);
        let w13 = repack_bank(
            src,
            &format!("{prefix}mlp.experts.w13_weight"),
            (e, 2 * f, h),
            bits,
            true,
            threads,
        )?;
        let w2 = repack_bank(
            src,
            &format!("{prefix}mlp.experts.w2_weight"),
            (e, h, f),
            bits,
            false,
            threads,
        )?;
        report.layers.push((
            layer,
            w13.source.name(),
            bits.name(),
            w13.rel_mse,
            w2.source.name(),
            bits.name(),
            w2.rel_mse,
            w13.max_abs.0.max(w2.max_abs.0),
            w13.max_abs.1.max(w2.max_abs.1),
        ));
        for (bank, stem, rows, k) in [(&w13, "w13", 2 * f, h), (&w2, "w2", h, f)] {
            report.expert_bytes += 4 * (bank.qw.len() + bank.sb.len()) as u64;
            tensors.push(TensorOut::words(
                format!("{prefix}mlp.experts.{stem}.qw"),
                vec![e, rows, k / LOWBIT_GROUP * bits.words()],
                &bank.qw,
            ));
            tensors.push(TensorOut::words(
                format!("{prefix}mlp.experts.{stem}.sb"),
                vec![e, rows, k / LOWBIT_GROUP],
                &bank.sb,
            ));
        }
        drop((w13, w2));
        let mut meta = vec![
            ("slipstone_checkpoint".to_owned(), "layer".to_owned()),
            ("experts".to_owned(), bits.name().to_owned()),
            ("w13_rows".to_owned(), "gate_then_up".to_owned()),
        ];
        if attn == AttnQuant::Q8 {
            meta.push(("attention".to_owned(), attn.name().to_owned()));
        }
        let file = format!("layer-{layer:02}.safetensors");
        let bytes = write_safetensors(&dst.join(&file), tensors, &meta)?;
        report.files.push((file.clone(), bytes));
        progress(&file);
    }
    Ok(report)
}
