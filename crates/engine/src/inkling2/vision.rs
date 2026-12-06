//! Inkling 2 Mini's vision tower on the host: a request's inline image
//! (a `data:` URL) decoded to RGB, preprocessed the way llama.cpp's
//! `mtmd_image_preprocessor_inkling2v` does, the `inkling2v` `mmproj` GGUF
//! loaded and checked tensor by tensor ([`MmprojWeights`]), and an `f32`
//! reference forward pass ([`encode_cpu`]) that turns the image into the
//! embeddings the language model reads.
//!
//! - Input: [`parse_data_url`] takes exactly two media types
//!   (`data:image/png;base64` and `data:image/jpeg;base64`), held to
//!   the server's body bound; any other URL (`http:`, `https:`, `file:`,
//!   ...) is refused before a byte is fetched or decoded, and base64 must be
//!   canonical. [`decode_png`] is a strict PNG reader:
//!   every chunk's CRC-32, the zlib header and Adler-32, IHDR's legal
//!   depth and colour pairs, the palette's bounds, and inflated bytes held
//!   to exactly what IHDR implies (so a decompression bomb stops at the
//!   first byte past the image). A JPEG is decoded by
//!   [`super::jpeg::decode_jpeg`] (its refusals as [`VisionRefusal::Jpeg`]).
//! - Colour: what `stb_image` returns when llama.cpp asks it for three
//!   channels: grey copied to R, G and B, 16-bit samples by their high
//!   byte, 1-, 2- and 4-bit grey scaled to 8 bits, palettes looked up, and
//!   alpha (and `tRNS`) dropped, not composited.
//! - Preprocess ([`preprocess_image`]): an image whose 40-aligned area
//!   (`patch_size * spatial_merge`) passes [`INKLING2V_TOKENS_MAX`] tokens
//!   is first resized (Pillow's fixed-point bicubic, as llama.cpp's
//!   `resize_pillow`, to `calc_size_preserved_ratio`'s size); then the
//!   right and bottom are padded to a multiple of 40 with the raw value
//!   -1, and every value is normalised `(v - 255 mean) / (255 std)` (the
//!   padding too, as the reference does). Patches are `20 x 20 x 3`, in
//!   the patch embedding's `(channel, row, column)` order.
//! - Encode ([`encode_cpu`]), line for line with `mtmd_graph_inkling2v`:
//!   the patch convolution, the learned position table resized bilinearly
//!   (half-pixel centres, ggml's `upscale`) to the patch grid, the class
//!   token (`class_embd + class_position_embd`) first, `v.pre_ln`, then per
//!   block `ln1`, multi-head attention with biases and 2D RoPE (base
//!   10000, ggml's normal mode: the first half of each head turned by the
//!   column + 1, the second by the row + 1, the class token at 0), the
//!   output scaled by `ls1` and added, `ln2`, the erf-GELU FFN scaled by
//!   `ls2` and added; the class token dropped, `2 x 2` neighbours
//!   concatenated (row-major in the window), `mm.1`, erf-GELU, `mm.2`.
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::integer_division,
    clippy::many_single_char_names,
    reason = "counts bounded by the caps each reader checks first: edges at most IMAGE_EDGE_MAX, \
              pixels at most 2^24, inflated bytes at most what IHDR implies, input at most \
              the server's body, tensor shapes at most the spec bounds; every division is \
              exact or meant to floor; the math keeps the reference's one-letter names"
)]

use std::fmt;
use std::io::{Read, Seek};
use std::path::Path;
use std::sync::OnceLock;

use super::host::{bf16_to_f32, f32_to_bf16};
use super::jpeg::{JpegError, decode_jpeg};
use super::weights::{GgmlType, GgufArray, GgufFile, GgufValue, WeightsError};

/// Longest `data:` URL read: the loopback server's whole request body
/// ([`super::serve::BODY_BYTES_MAX`]), since a URL lives inside one.
pub const DATA_URL_BYTES_MAX: usize = super::serve::BODY_BYTES_MAX;

/// Widest and tallest image decoded.
// an image edge in pixels, not a page or frame size
pub const IMAGE_EDGE_MAX: u32 = 4096;

/// Most pixels an image may hold (`2^24`): with [`IMAGE_EDGE_MAX`] it
/// bounds one decode at 128 MiB of 16-bit RGBA scanlines.
pub const IMAGE_PIXELS_MAX: u64 = 1 << 24;

/// Most image tokens (after the `2 x 2` merge) one image becomes, as
/// llama.cpp's `set_limit_image_tokens(1, 4096)` for `inkling2v`.
// llama.cpp's inkling2v image-token limit, a model figure
pub const INKLING2V_TOKENS_MAX: u32 = 4096;

/// The RoPE base llama.cpp fixes for `inkling2v`.
pub const INKLING2V_ROPE_BASE: f32 = 10_000.0;

/// The projector type this module reads.
pub const INKLING2V_PROJECTOR: &str = "inkling2v";

/// A PNG file's first eight bytes.
const PNG_SIG: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];

/// A JPEG file's start-of-image marker.
const JPEG_SOI: [u8; 2] = [0xff, 0xd8];

/// Why an image or a vision weight file was refused.
#[derive(Clone, Debug, PartialEq)]
pub enum VisionRefusal {
    /// Not a `data:` URL (`http:`, `https:`, `file:` and the rest are
    /// never fetched).
    NotDataUrl,
    /// A `data:` URL naming a media type other than
    /// `image/png;base64` or `image/jpeg;base64`.
    MediaType,
    /// Base64 that is not canonical (length, alphabet, pads, trailing
    /// bits).
    Base64,
    /// An input past its bound.
    TooLarge {
        /// What was measured.
        what: &'static str,
        /// The bound.
        limit: u64,
        /// The measure.
        actual: u64,
    },
    /// Bytes whose signature differs from their media type.
    Signature,
    /// A malformed PNG: the rule it breaks.
    Png(&'static str),
    /// A PNG chunk whose CRC-32 is wrong: its type.
    Crc([u8; 4]),
    /// A malformed zlib or deflate stream: the rule it breaks.
    Inflate(&'static str),
    /// A zlib stream whose Adler-32 is wrong.
    Adler,
    /// Image data that inflates past what IHDR implies.
    Bomb {
        /// The bytes IHDR implies.
        limit: u64,
    },
    /// A JPEG the decoder ([`super::jpeg::decode_jpeg`]) refused.
    Jpeg(JpegError),
    /// An image whose shape the preprocessor cannot take.
    Image(&'static str),
    /// The GGUF reader's refusal.
    Gguf(WeightsError),
    /// A metadata key missing or of the wrong type or value.
    Metadata(&'static str),
    /// A tensor missing, unexpected, or of the wrong type or shape.
    Tensor {
        /// Its name.
        name: String,
        /// What is wrong.
        reason: &'static str,
    },
    /// A tensor holding a NaN or an infinity.
    NonFinite(String),
    /// A preprocessed image made for another spec.
    Mismatch(&'static str),
}

impl fmt::Display for VisionRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            VisionRefusal::NotDataUrl => f.write_str("the image is not an inline data: URL"),
            VisionRefusal::MediaType => {
                f.write_str("the data: URL is not image/png or image/jpeg in base64")
            }
            VisionRefusal::Base64 => f.write_str("the image's base64 is not canonical"),
            VisionRefusal::TooLarge {
                what,
                limit,
                actual,
            } => write!(f, "{what} is {actual}, past {limit}"),
            VisionRefusal::Signature => f.write_str("the image's bytes are not its media type"),
            VisionRefusal::Png(why) => write!(f, "malformed PNG: {why}"),
            VisionRefusal::Crc(ty) => {
                write!(f, "PNG chunk {} fails its CRC", String::from_utf8_lossy(ty))
            }
            VisionRefusal::Inflate(why) => write!(f, "malformed zlib stream: {why}"),
            VisionRefusal::Adler => f.write_str("zlib stream fails its Adler-32"),
            VisionRefusal::Bomb { limit } => {
                write!(
                    f,
                    "PNG image data inflates past the {limit} bytes its header implies"
                )
            }
            VisionRefusal::Jpeg(e) => write!(f, "JPEG refused: {e}"),
            VisionRefusal::Image(why) => write!(f, "image refused: {why}"),
            VisionRefusal::Gguf(e) => write!(f, "mmproj GGUF: {e}"),
            VisionRefusal::Metadata(key) => write!(f, "mmproj metadata {key} missing or wrong"),
            VisionRefusal::Tensor { name, reason } => write!(f, "mmproj tensor {name}: {reason}"),
            VisionRefusal::NonFinite(name) => write!(f, "mmproj tensor {name} is not finite"),
            VisionRefusal::Mismatch(what) => {
                write!(f, "preprocessed image does not fit the weights: {what}")
            }
        }
    }
}

impl std::error::Error for VisionRefusal {}

impl From<WeightsError> for VisionRefusal {
    fn from(e: WeightsError) -> VisionRefusal {
        VisionRefusal::Gguf(e)
    }
}

type Result<T> = core::result::Result<T, VisionRefusal>;

fn too_large(what: &'static str, limit: u64, actual: usize) -> VisionRefusal {
    VisionRefusal::TooLarge {
        what,
        limit,
        actual: u64::try_from(actual).unwrap_or(u64::MAX),
    }
}

// ---------------------------------------------------------------------------
// data: URLs and base64
// ---------------------------------------------------------------------------

/// The media type a `data:` URL names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageMedia {
    /// `image/png`.
    Png,
    /// `image/jpeg`.
    Jpeg,
}

/// An inline image's media type and decoded bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DataUrlImage {
    /// Its media type.
    pub media: ImageMedia,
    /// Its bytes (the base64 decoded).
    pub bytes: Vec<u8>,
}

/// The image a `data:` URL holds: `data:image/png;base64,...` or
/// `data:image/jpeg;base64,...`, the base64 canonical.
///
/// # Errors
///
/// `TooLarge` past [`DATA_URL_BYTES_MAX`]; `NotDataUrl` for any other
/// scheme; `MediaType`; `Base64`; `Signature` when the bytes do not begin
/// as their media type's do.
pub fn parse_data_url(url: &str) -> Result<DataUrlImage> {
    if url.len() > DATA_URL_BYTES_MAX {
        return Err(too_large(
            "the data: URL's bytes",
            DATA_URL_BYTES_MAX as u64,
            url.len(),
        ));
    }
    if !url.starts_with("data:") {
        return Err(VisionRefusal::NotDataUrl);
    }
    let (head, encoded) = url.split_once(',').ok_or(VisionRefusal::MediaType)?;
    let media = match head {
        "data:image/png;base64" => ImageMedia::Png,
        "data:image/jpeg;base64" => ImageMedia::Jpeg,
        _ => return Err(VisionRefusal::MediaType),
    };
    let bytes = decode_base64(encoded.as_bytes())?;
    let signed = match media {
        ImageMedia::Png => bytes.starts_with(&PNG_SIG),
        ImageMedia::Jpeg => bytes.starts_with(&JPEG_SOI),
    };
    if !signed {
        return Err(VisionRefusal::Signature);
    }
    Ok(DataUrlImage { media, bytes })
}

fn base64_value(symbol: u8) -> Result<u8> {
    match symbol {
        b'A'..=b'Z' => Ok(symbol - b'A'),
        b'a'..=b'z' => Ok(symbol - b'a' + 26),
        b'0'..=b'9' => Ok(symbol - b'0' + 52),
        b'+' => Ok(62),
        b'/' => Ok(63),
        _ => Err(VisionRefusal::Base64),
    }
}

/// The bytes `text` encodes, if it is their canonical RFC 4648 base64
/// (standard alphabet, padded, no line breaks, zero bits under a pad).
///
/// # Errors
///
/// `Base64`.
pub fn decode_base64(text: &[u8]) -> Result<Vec<u8>> {
    let (groups, rest) = text.as_chunks::<4>();
    if !rest.is_empty() {
        return Err(VisionRefusal::Base64);
    }
    let last = groups.len().checked_sub(1);
    if text.len() > DATA_URL_BYTES_MAX {
        return Err(too_large(
            "the base64 bytes",
            DATA_URL_BYTES_MAX as u64,
            text.len(),
        ));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(groups.len().saturating_mul(3))
        .map_err(|_| too_large("the base64 bytes", DATA_URL_BYTES_MAX as u64, text.len()))?;
    for (index, &[a, b, c, d]) in groups.iter().enumerate() {
        let pads = match (Some(index) == last, c, d) {
            (true, b'=', b'=') => 2,
            (true, _, b'=') => 1,
            _ => 0,
        };
        let a = base64_value(a)?;
        let b = base64_value(b)?;
        match pads {
            2 => {
                if b & 0x0f != 0 {
                    return Err(VisionRefusal::Base64);
                }
                out.push(a << 2 | b >> 4);
            }
            1 => {
                let c = base64_value(c)?;
                if c & 0x03 != 0 {
                    return Err(VisionRefusal::Base64);
                }
                out.push(a << 2 | b >> 4);
                out.push(b << 4 | c >> 2);
            }
            _ => {
                let c = base64_value(c)?;
                let d = base64_value(d)?;
                out.push(a << 2 | b >> 4);
                out.push(b << 4 | c >> 2);
                out.push(c << 6 | d);
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Checksums
// ---------------------------------------------------------------------------

#[allow(
    clippy::cast_possible_truncation,
    clippy::indexing_slicing,
    reason = "a const table of 256 entries indexed below 256"
)]
const fn crc_table() -> [u32; 256] {
    let mut table = [0_u32; 256];
    let mut n = 0;
    while n < 256 {
        let mut c = n as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 == 1 {
                0xedb8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            k += 1;
        }
        table[n] = c;
        n += 1;
    }
    table
}

static CRC_TABLE: [u32; 256] = crc_table();

/// The CRC-32 (ISO 3309, PNG's) of `parts`, in order.
#[must_use]
pub fn crc32(parts: &[&[u8]]) -> u32 {
    let mut c = 0xffff_ffff_u32;
    for part in parts {
        for &b in *part {
            let i = usize::from(u8::try_from(c & 0xff).unwrap_or(0) ^ b);
            c = CRC_TABLE.get(i).copied().unwrap_or(0) ^ (c >> 8);
        }
    }
    c ^ 0xffff_ffff
}

/// The Adler-32 (RFC 1950) of `bytes`.
#[must_use]
pub fn adler32(bytes: &[u8]) -> u32 {
    const MOD: u32 = 65_521;
    let (mut a, mut b) = (1_u32, 0_u32);
    // 5552 bytes keep `b` below 2^32 before the reduction (zlib's NMAX).
    for block in bytes.chunks(5552) {
        for &x in block {
            a += u32::from(x);
            b += a;
        }
        a %= MOD;
        b %= MOD;
    }
    (b << 16) | a
}

// ---------------------------------------------------------------------------
// Inflate (RFC 1950 / 1951)
// ---------------------------------------------------------------------------

/// The longest deflate code.
const CODE_BITS: u32 = 15;

/// Primary Huffman lookup width (`2^9 = 512` entries, 1 KiB): covers every
/// code-length and fixed-Huffman code directly, and keeps each dynamic
/// block's table build small while codes of 10..=15 bits fall back to the
/// canonical table.
const PRIMARY_BITS: u32 = 9;

/// Most zero-output deflate blocks a stream may contain before it is
/// refused as an empty-block flood.
const EMPTY_DEFLATE_BLOCKS_MAX: usize = 64;

/// Minimum growth step (4 KiB) when [`zlib_decompress`] grows its output
/// buffer on demand without eagerly reserving `cap`.
const INITIAL_INFLATE_RESERVE: usize = 1 << 12;

/// An LSB-first bit reader that pads past the end with zeros and refuses
/// any read that consumes a padded bit.
struct Bits<'a> {
    data: &'a [u8],
    loaded: usize,
    buf: u64,
    count: u32,
}

impl Bits<'_> {
    fn refill(&mut self) {
        while self.count <= 56 {
            let byte = self.data.get(self.loaded).copied().unwrap_or(0);
            self.loaded += 1;
            self.buf |= u64::from(byte) << self.count;
            self.count += 8;
        }
    }

    /// Bits consumed from the start.
    fn consumed(&self) -> usize {
        self.loaded * 8 - self.count as usize
    }

    fn check(&self) -> Result<()> {
        if self.consumed() > self.data.len() * 8 {
            Err(VisionRefusal::Inflate("the stream ends inside a block"))
        } else {
            Ok(())
        }
    }

    fn peek(&mut self, n: u32) -> u32 {
        if self.count < n {
            self.refill();
        }
        u32::try_from(self.buf & ((1_u64 << n) - 1)).unwrap_or(0)
    }

    fn consume(&mut self, n: u32) -> Result<()> {
        if self.count < n {
            self.refill();
        }
        self.buf >>= n;
        self.count -= n;
        self.check()
    }

    fn bits(&mut self, n: u32) -> Result<u32> {
        let v = self.peek(n);
        self.consume(n)?;
        Ok(v)
    }

    fn align(&mut self) -> Result<()> {
        let drop = self.count % 8;
        self.consume(drop)
    }
}

/// A canonical Huffman code: a right-sized primary lookup on at most
/// [`PRIMARY_BITS`] LSB-first bits (`symbol << 4 | length`, 0 for a hole or
/// a longer code), plus a compact canonical table for 10..=15-bit codes.
struct Huffman {
    primary_bits: u32,
    max_bits: u32,
    primary: Vec<u16>,
    first_code: [u32; 16],
    long_count: [u16; 16],
    long_offset: [u16; 16],
    long_symbols: Vec<u16>,
}

impl Huffman {
    /// Validates RFC 1951 code lengths and returns per-length symbol counts
    /// plus the longest code width.
    fn count_lengths(lengths: &[u8]) -> Result<([u16; 16], u32)> {
        let mut count = [0_u16; 16];
        let mut max_bits = 0_u32;
        for &l in lengths {
            if u32::from(l) > CODE_BITS {
                return Err(VisionRefusal::Inflate("a code length past 15"));
            }
            let slot = count
                .get_mut(usize::from(l))
                .ok_or(VisionRefusal::Inflate("a code length past 15"))?;
            *slot += 1;
            max_bits = max_bits.max(u32::from(l));
        }
        let mut left: i32 = 1;
        for len in 1..=(CODE_BITS as usize) {
            left <<= 1;
            left -= i32::from(count.get(len).copied().unwrap_or(0));
            if left < 0 {
                return Err(VisionRefusal::Inflate("an over-subscribed code"));
            }
        }
        let zero_or_one =
            usize::from(count.first().copied().unwrap_or(0) + count.get(1).copied().unwrap_or(0));
        if left > 0 && lengths.len() != zero_or_one {
            return Err(VisionRefusal::Inflate("an incomplete code"));
        }
        Ok((count, max_bits))
    }

    /// The code `lengths` (by symbol) define. Over-subscribed codes are
    /// refused; an incomplete one only when it is not zlib's one allowed
    /// case (a single code of one bit, or none).
    fn new(lengths: &[u8]) -> Result<Huffman> {
        let (count, max_bits) = Self::count_lengths(lengths)?;
        // RFC 1951 3.2.2: the first code of each length (unused symbols,
        // `count[0]`, take none).
        let mut first_code = [0_u32; 16];
        let mut next = [0_u32; 16];
        let mut code = 0_u32;
        for len in 1..=(CODE_BITS as usize) {
            let shorter = if len == 1 {
                0
            } else {
                u32::from(count.get(len - 1).copied().unwrap_or(0))
            };
            code = (code + shorter) << 1;
            if let Some(f) = first_code.get_mut(len) {
                *f = code;
            }
            if let Some(n) = next.get_mut(len) {
                *n = code;
            }
        }
        let primary_bits = max_bits.min(PRIMARY_BITS);
        let mut primary = if primary_bits == 0 {
            Vec::new()
        } else {
            vec![0_u16; 1_usize << primary_bits]
        };
        let mut long_count = [0_u16; 16];
        let mut long_offset = [0_u16; 16];
        let mut long_total = 0_usize;
        for len in (PRIMARY_BITS as usize + 1)..=(CODE_BITS as usize) {
            let c = count.get(len).copied().unwrap_or(0);
            if let Some(lc) = long_count.get_mut(len) {
                *lc = c;
            }
            if let Some(lo) = long_offset.get_mut(len) {
                *lo = u16::try_from(long_total)
                    .map_err(|_| VisionRefusal::Inflate("too many symbols"))?;
            }
            long_total += usize::from(c);
        }
        let mut long_cursor = long_offset;
        let mut long_symbols = vec![0_u16; long_total];
        for (symbol, &len) in lengths.iter().enumerate() {
            if len == 0 {
                continue;
            }
            let len_u32 = u32::from(len);
            let sym_u16 =
                u16::try_from(symbol).map_err(|_| VisionRefusal::Inflate("too many symbols"))?;
            if len_u32 <= primary_bits {
                let slot = next
                    .get_mut(usize::from(len))
                    .ok_or(VisionRefusal::Inflate("a code length past 15"))?;
                let c = *slot;
                *slot += 1;
                let reversed = c.reverse_bits() >> (32 - len_u32);
                let entry = u16::try_from(symbol << 4 | usize::from(len))
                    .map_err(|_| VisionRefusal::Inflate("too many symbols"))?;
                let step = 1_usize << len;
                let mut at = reversed as usize;
                while let Some(e) = primary.get_mut(at) {
                    *e = entry;
                    at += step;
                }
            } else {
                let cursor = long_cursor
                    .get_mut(usize::from(len))
                    .ok_or(VisionRefusal::Inflate("a code length past 15"))?;
                let at = usize::from(*cursor);
                *cursor += 1;
                if let Some(slot) = long_symbols.get_mut(at) {
                    *slot = sym_u16;
                }
            }
        }
        Ok(Huffman {
            primary_bits,
            max_bits,
            primary,
            first_code,
            long_count,
            long_offset,
            long_symbols,
        })
    }

    fn decode(&self, bits: &mut Bits<'_>) -> Result<usize> {
        if self.primary_bits == 0 {
            return Err(VisionRefusal::Inflate("a bit pattern no code assigns"));
        }
        let at = bits.peek(self.primary_bits) as usize;
        let entry = self.primary.get(at).copied().unwrap_or(0);
        if entry != 0 {
            let len = u32::from(entry & 15);
            bits.consume(len)?;
            return Ok(usize::from(entry >> 4));
        }
        if self.max_bits <= PRIMARY_BITS {
            return Err(VisionRefusal::Inflate("a bit pattern no code assigns"));
        }
        let raw = bits.peek(self.max_bits);
        for len in (PRIMARY_BITS + 1)..=self.max_bits {
            let len_idx = len as usize;
            let count = u32::from(self.long_count.get(len_idx).copied().unwrap_or(0));
            if count == 0 {
                continue;
            }
            let first = self.first_code.get(len_idx).copied().unwrap_or(0);
            let prefix = raw & ((1_u32 << len) - 1);
            let code = prefix.reverse_bits() >> (32 - len);
            if let Some(delta) = code.checked_sub(first)
                && delta < count
            {
                let base = usize::from(self.long_offset.get(len_idx).copied().unwrap_or(0));
                let sym = self
                    .long_symbols
                    .get(base + delta as usize)
                    .copied()
                    .ok_or(VisionRefusal::Inflate("a bit pattern no code assigns"))?;
                bits.consume(len)?;
                return Ok(usize::from(sym));
            }
        }
        Err(VisionRefusal::Inflate("a bit pattern no code assigns"))
    }
}

const LENGTH_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LENGTH_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];
const CODE_LENGTH_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

fn ensure_spare(out: &mut Vec<u8>, need: usize, cap: usize) -> Result<()> {
    let remaining = cap
        .checked_sub(out.len())
        .filter(|&r| r >= need)
        .ok_or(VisionRefusal::Bomb { limit: cap as u64 })?;
    if out.capacity() - out.len() < need {
        let step = out.capacity().max(INITIAL_INFLATE_RESERVE).max(need);
        out.try_reserve_exact(step.min(remaining))
            .map_err(|_| VisionRefusal::Bomb { limit: cap as u64 })?;
    }
    Ok(())
}

fn push_capped(out: &mut Vec<u8>, byte: u8, cap: usize) -> Result<()> {
    ensure_spare(out, 1, cap)?;
    out.push(byte);
    Ok(())
}

fn dynamic_codes(bits: &mut Bits<'_>) -> Result<(Huffman, Huffman)> {
    let nlen = bits.bits(5)? as usize + 257;
    let ndist = bits.bits(5)? as usize + 1;
    let ncode = bits.bits(4)? as usize + 4;
    if nlen > 286 || ndist > 30 {
        return Err(VisionRefusal::Inflate("too many length or distance codes"));
    }
    let mut code_lengths = [0_u8; 19];
    for &at in CODE_LENGTH_ORDER.iter().take(ncode) {
        if let Some(slot) = code_lengths.get_mut(at) {
            *slot = u8::try_from(bits.bits(3)?).unwrap_or(0);
        }
    }
    let lencode = Huffman::new(&code_lengths)?;
    // zlib requires the code-length code to be complete.
    let used = code_lengths.iter().filter(|&&l| l != 0).count();
    let kraft: u32 = code_lengths
        .iter()
        .filter(|&&l| l != 0)
        .map(|&l| 1_u32 << (7 - u32::from(l)))
        .sum();
    if used == 0 || kraft != 128 {
        return Err(VisionRefusal::Inflate("an incomplete code-length code"));
    }
    let mut lengths = vec![0_u8; nlen + ndist];
    let mut at = 0;
    while at < nlen + ndist {
        let symbol = lencode.decode(bits)?;
        let (value, repeat) = match symbol {
            0..=15 => (u8::try_from(symbol).unwrap_or(0), 1),
            16 => {
                let prev = at
                    .checked_sub(1)
                    .and_then(|p| lengths.get(p).copied())
                    .ok_or(VisionRefusal::Inflate("a repeat with no length before it"))?;
                (prev, 3 + bits.bits(2)? as usize)
            }
            17 => (0, 3 + bits.bits(3)? as usize),
            _ => (0, 11 + bits.bits(7)? as usize),
        };
        if at + repeat > nlen + ndist {
            return Err(VisionRefusal::Inflate("code lengths past the count"));
        }
        for slot in lengths.iter_mut().skip(at).take(repeat) {
            *slot = value;
        }
        at += repeat;
    }
    if lengths.get(256).copied().unwrap_or(0) == 0 {
        return Err(VisionRefusal::Inflate("no end-of-block code"));
    }
    let (lit, dist) = lengths.split_at(nlen);
    Ok((Huffman::new(lit)?, Huffman::new(dist)?))
}

fn fixed_codes() -> Result<&'static (Huffman, Huffman)> {
    static FIXED: OnceLock<(Huffman, Huffman)> = OnceLock::new();
    if let Some(pair) = FIXED.get() {
        return Ok(pair);
    }
    let mut lit = [0_u8; 288];
    for (i, l) in lit.iter_mut().enumerate() {
        *l = match i {
            144..=255 => 9,
            256..=279 => 7,
            _ => 8,
        };
    }
    let pair = (Huffman::new(&lit)?, Huffman::new(&[5_u8; 32])?);
    let _ = FIXED.set(pair);
    FIXED
        .get()
        .ok_or(VisionRefusal::Inflate("fixed codes unavailable"))
}

fn inflate_block(
    bits: &mut Bits<'_>,
    lit: &Huffman,
    dist: &Huffman,
    out: &mut Vec<u8>,
    cap: usize,
) -> Result<()> {
    loop {
        let symbol = lit.decode(bits)?;
        match symbol {
            0..=255 => push_capped(out, u8::try_from(symbol).unwrap_or(0), cap)?,
            256 => return Ok(()),
            _ => {
                let i = symbol - 257;
                let (Some(&base), Some(&extra)) = (LENGTH_BASE.get(i), LENGTH_EXTRA.get(i)) else {
                    return Err(VisionRefusal::Inflate("a length symbol past 285"));
                };
                let len = usize::from(base) + bits.bits(u32::from(extra))? as usize;
                let d = dist.decode(bits)?;
                let (Some(&base), Some(&extra)) = (DIST_BASE.get(d), DIST_EXTRA.get(d)) else {
                    return Err(VisionRefusal::Inflate("a distance symbol past 29"));
                };
                let back = usize::from(base) + bits.bits(u32::from(extra))? as usize;
                let from = out.len().checked_sub(back).ok_or(VisionRefusal::Inflate(
                    "a distance before the output's start",
                ))?;
                ensure_spare(out, len, cap)?;
                for k in 0..len {
                    let byte = out.get(from + k).copied().unwrap_or(0);
                    out.push(byte);
                }
            }
        }
    }
}

/// The bytes the zlib stream `stream` inflates to, refused the moment
/// they would pass `cap`. The stream must fill `stream` exactly (header,
/// blocks, Adler-32), with no byte after it.
///
/// # Errors
///
/// `Inflate`, `Adler`, `Bomb`.
pub fn zlib_decompress(stream: &[u8], cap: usize) -> Result<Vec<u8>> {
    let (Some(&cmf), Some(&flg)) = (stream.first(), stream.get(1)) else {
        return Err(VisionRefusal::Inflate("no zlib header"));
    };
    if cmf & 0x0f != 8 || cmf >> 4 > 7 {
        return Err(VisionRefusal::Inflate("not deflate with a 32 KiB window"));
    }
    if (u32::from(cmf) << 8 | u32::from(flg)) % 31 != 0 {
        return Err(VisionRefusal::Inflate("a zlib header check that fails"));
    }
    if flg & 0x20 != 0 {
        return Err(VisionRefusal::Inflate("a preset dictionary"));
    }
    let body = stream.get(2..).unwrap_or_default();
    let mut bits = Bits {
        data: body,
        loaded: 0,
        buf: 0,
        count: 0,
    };
    let mut out = Vec::new();
    let initial = cap.min(body.len().saturating_mul(4));
    if initial > 0 {
        out.try_reserve_exact(initial)
            .map_err(|_| VisionRefusal::Bomb { limit: cap as u64 })?;
    }
    let mut empty_blocks = 0_usize;
    loop {
        let before = out.len();
        let last = bits.bits(1)? == 1;
        match bits.bits(2)? {
            0 => {
                bits.align()?;
                let len = bits.bits(16)?;
                let nlen = bits.bits(16)?;
                if len != !nlen & 0xffff {
                    return Err(VisionRefusal::Inflate(
                        "a stored block's length check fails",
                    ));
                }
                for _ in 0..len {
                    let byte = u8::try_from(bits.bits(8)?).unwrap_or(0);
                    push_capped(&mut out, byte, cap)?;
                }
            }
            1 => {
                let (lit, dist) = fixed_codes()?;
                inflate_block(&mut bits, lit, dist, &mut out, cap)?;
            }
            2 => {
                let (lit, dist) = dynamic_codes(&mut bits)?;
                inflate_block(&mut bits, &lit, &dist, &mut out, cap)?;
            }
            _ => return Err(VisionRefusal::Inflate("block type 3")),
        }
        if out.len() == before {
            empty_blocks += 1;
            if empty_blocks > EMPTY_DEFLATE_BLOCKS_MAX {
                return Err(VisionRefusal::Inflate("too many empty deflate blocks"));
            }
        }
        if last {
            break;
        }
    }
    bits.align()?;
    let mut sum = 0_u32;
    for _ in 0..4 {
        sum = sum << 8 | bits.bits(8)?;
    }
    if bits.consumed() != body.len() * 8 {
        return Err(VisionRefusal::Inflate("bytes after the Adler-32"));
    }
    if sum != adler32(&out) {
        return Err(VisionRefusal::Adler);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// PNG
// ---------------------------------------------------------------------------

/// An 8-bit RGB image, rows top to bottom, `R G B` per pixel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RgbImage {
    width: u32,
    height: u32,
    pixels: Vec<u8>,
}

impl RgbImage {
    /// An image of `width x height` from `pixels` (`3 * width * height`
    /// bytes), held to [`IMAGE_EDGE_MAX`] and [`IMAGE_PIXELS_MAX`].
    ///
    /// # Errors
    ///
    /// `Image` for a zero edge or the wrong length; `TooLarge`.
    pub fn new(width: u32, height: u32, pixels: Vec<u8>) -> Result<RgbImage> {
        check_edges(width, height)?;
        if pixels.len() as u64 != u64::from(width) * u64::from(height) * 3 {
            return Err(VisionRefusal::Image(
                "pixel bytes that are not 3 x width x height",
            ));
        }
        Ok(RgbImage {
            width,
            height,
            pixels,
        })
    }

    /// Its width.
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Its height.
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Its pixels, `R G B` row by row.
    #[must_use]
    pub fn pixels(&self) -> &[u8] {
        &self.pixels
    }
}

fn check_edges(width: u32, height: u32) -> Result<()> {
    if width == 0 || height == 0 {
        return Err(VisionRefusal::Image("a zero edge"));
    }
    let edge = width.max(height);
    if edge > IMAGE_EDGE_MAX {
        return Err(VisionRefusal::TooLarge {
            what: "the image's longer edge",
            limit: u64::from(IMAGE_EDGE_MAX),
            actual: u64::from(edge),
        });
    }
    let pixels = u64::from(width) * u64::from(height);
    if pixels > IMAGE_PIXELS_MAX {
        return Err(VisionRefusal::TooLarge {
            what: "the image's pixels",
            limit: IMAGE_PIXELS_MAX,
            actual: pixels,
        });
    }
    Ok(())
}

#[derive(Clone, Copy, Debug)]
struct Header {
    width: u32,
    height: u32,
    depth: u8,
    colour: u8,
    interlaced: bool,
}

impl Header {
    fn channels(self) -> usize {
        match self.colour {
            2 => 3,
            4 => 2,
            6 => 4,
            _ => 1,
        }
    }

    fn bits_per_pixel(self) -> usize {
        self.channels() * usize::from(self.depth)
    }

    /// Bytes from one pixel to the same byte of the previous (the
    /// filters' `bpp`, at least 1).
    fn filter_step(self) -> usize {
        self.bits_per_pixel().div_ceil(8)
    }

    fn row_bytes(self, width: usize) -> usize {
        (width * self.bits_per_pixel()).div_ceil(8)
    }

    /// Each pass's `(x0, y0, dx, dy)`.
    fn passes(self) -> &'static [(usize, usize, usize, usize)] {
        if self.interlaced {
            &[
                (0, 0, 8, 8),
                (4, 0, 8, 8),
                (0, 4, 4, 8),
                (2, 0, 4, 4),
                (0, 2, 2, 4),
                (1, 0, 2, 2),
                (0, 1, 1, 2),
            ]
        } else {
            &[(0, 0, 1, 1)]
        }
    }

    /// A pass's pixel width and height.
    fn pass_size(self, (x0, y0, dx, dy): (usize, usize, usize, usize)) -> (usize, usize) {
        let w = self.width as usize;
        let h = self.height as usize;
        ((w + dx - 1 - x0.min(w)) / dx, (h + dy - 1 - y0.min(h)) / dy)
    }

    /// The exact bytes the image data inflates to: every non-empty pass's
    /// rows, a filter byte each.
    fn inflated_bytes(self) -> usize {
        self.passes()
            .iter()
            .map(|&p| {
                let (pw, ph) = self.pass_size(p);
                if pw == 0 || ph == 0 {
                    0
                } else {
                    ph * (1 + self.row_bytes(pw))
                }
            })
            .sum()
    }
}

fn be_u32(bytes: &[u8], at: usize) -> Result<u32> {
    bytes
        .get(at..at + 4)
        .and_then(|b| b.first_chunk::<4>())
        .map(|b| u32::from_be_bytes(*b))
        .ok_or(VisionRefusal::Png("the file ends inside a chunk"))
}

fn ihdr(chunk: &[u8]) -> Result<Header> {
    let &[
        w0,
        w1,
        w2,
        w3,
        h0,
        h1,
        h2,
        h3,
        depth,
        colour,
        compression,
        filter,
        interlace,
    ] = chunk
    else {
        return Err(VisionRefusal::Png("an IHDR that is not 13 bytes"));
    };
    let width = u32::from_be_bytes([w0, w1, w2, w3]);
    let height = u32::from_be_bytes([h0, h1, h2, h3]);
    if width == 0 || height == 0 || width > 0x7fff_ffff || height > 0x7fff_ffff {
        return Err(VisionRefusal::Png("an edge of zero or past 2^31 - 1"));
    }
    check_edges(width, height)?;
    let legal = match colour {
        0 => matches!(depth, 1 | 2 | 4 | 8 | 16),
        3 => matches!(depth, 1 | 2 | 4 | 8),
        2 | 4 | 6 => matches!(depth, 8 | 16),
        _ => false,
    };
    if !legal {
        return Err(VisionRefusal::Png(
            "a bit depth and colour type IHDR does not allow",
        ));
    }
    if compression != 0 || filter != 0 || interlace > 1 {
        return Err(VisionRefusal::Png(
            "an unknown compression, filter or interlace method",
        ));
    }
    Ok(Header {
        width,
        height,
        depth,
        colour,
        interlaced: interlace == 1,
    })
}

fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let p = i16::from(a) + i16::from(b) - i16::from(c);
    let pa = (p - i16::from(a)).abs();
    let pb = (p - i16::from(b)).abs();
    let pc = (p - i16::from(c)).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

/// Undo one row's filter in place: `row` the filtered bytes, `prev` the
/// unfiltered row above (zeros for the first).
fn unfilter(kind: u8, row: &mut [u8], prev: &[u8], step: usize) -> Result<()> {
    match kind {
        0 => {}
        1 => {
            for i in step..row.len() {
                let left = row.get(i - step).copied().unwrap_or(0);
                if let Some(x) = row.get_mut(i) {
                    *x = x.wrapping_add(left);
                }
            }
        }
        2 => {
            for (x, &up) in row.iter_mut().zip(prev) {
                *x = x.wrapping_add(up);
            }
        }
        3 => {
            for i in 0..row.len() {
                let left = i
                    .checked_sub(step)
                    .and_then(|j| row.get(j).copied())
                    .unwrap_or(0);
                let up = prev.get(i).copied().unwrap_or(0);
                let avg = u8::try_from(u16::midpoint(u16::from(left), u16::from(up))).unwrap_or(0);
                if let Some(x) = row.get_mut(i) {
                    *x = x.wrapping_add(avg);
                }
            }
        }
        4 => {
            for i in 0..row.len() {
                let back = i.checked_sub(step);
                let left = back.and_then(|j| row.get(j).copied()).unwrap_or(0);
                let up = prev.get(i).copied().unwrap_or(0);
                let corner = back.and_then(|j| prev.get(j).copied()).unwrap_or(0);
                if let Some(x) = row.get_mut(i) {
                    *x = x.wrapping_add(paeth(left, up, corner));
                }
            }
        }
        _ => return Err(VisionRefusal::Png("a filter type past 4")),
    }
    Ok(())
}

/// Sample `index` (0-based, in samples) of an unfiltered row, widened to
/// 16 bits as its depth reads.
fn sample(row: &[u8], depth: u8, index: usize) -> u16 {
    match depth {
        16 => {
            let hi = row.get(2 * index).copied().unwrap_or(0);
            let lo = row.get(2 * index + 1).copied().unwrap_or(0);
            u16::from_be_bytes([hi, lo])
        }
        8 => u16::from(row.get(index).copied().unwrap_or(0)),
        _ => {
            let d = usize::from(depth);
            let bit = index * d;
            let byte = row.get(bit / 8).copied().unwrap_or(0);
            let shift = 8 - d - bit % 8;
            u16::from((byte >> shift) & ((1_u8 << d) - 1))
        }
    }
}

/// A sample as `stb_image` gives it at 8 bits: 16-bit by its high byte,
/// low-depth grey scaled to 0..=255 (palette indices are not scaled).
fn to_8bit(v: u16, depth: u8) -> u8 {
    match depth {
        16 => u8::try_from(v >> 8).unwrap_or(0),
        1 => u8::try_from(v * 0xff).unwrap_or(0),
        2 => u8::try_from(v * 0x55).unwrap_or(0),
        4 => u8::try_from(v * 0x11).unwrap_or(0),
        _ => u8::try_from(v).unwrap_or(0),
    }
}

/// Decode a PNG to 8-bit RGB (see the module's colour rule).
///
/// # Errors
///
/// `Png` for a malformed file (signature, chunk order and lengths,
/// unknown critical chunks, bytes after IEND, a palette index past the
/// palette), `Crc`, `Inflate`, `Adler`, `Bomb`, `TooLarge`.
#[allow(
    clippy::too_many_lines,
    reason = "one file, read in its chunk order with each check where its field is read"
)]
pub fn decode_png(bytes: &[u8]) -> Result<RgbImage> {
    if !bytes.starts_with(&PNG_SIG) {
        return Err(VisionRefusal::Signature);
    }
    let mut at = PNG_SIG.len();
    let mut header: Option<Header> = None;
    let mut palette: Option<Vec<[u8; 3]>> = None;
    let mut idat: Vec<u8> = Vec::new();
    // 0 before any IDAT, 1 inside the run, 2 after it.
    let mut idat_state = 0_u8;
    loop {
        let len = be_u32(bytes, at)?;
        if len > 0x7fff_ffff {
            return Err(VisionRefusal::Png("a chunk length past 2^31 - 1"));
        }
        let len = len as usize;
        let ty_at = at + 4;
        let data_at = ty_at + 4;
        let data_end = data_at
            .checked_add(len)
            .ok_or(VisionRefusal::Png("the file ends inside a chunk"))?;
        let ty: [u8; 4] = bytes
            .get(ty_at..data_at)
            .and_then(|t| t.first_chunk::<4>())
            .copied()
            .ok_or(VisionRefusal::Png("the file ends inside a chunk"))?;
        let chunk = bytes
            .get(data_at..data_end)
            .ok_or(VisionRefusal::Png("the file ends inside a chunk"))?;
        let crc = be_u32(bytes, data_end)?;
        if crc != crc32(&[&ty, chunk]) {
            return Err(VisionRefusal::Crc(ty));
        }
        if !ty.iter().all(u8::is_ascii_alphabetic) {
            return Err(VisionRefusal::Png("a chunk type that is not four letters"));
        }
        at = data_end + 4;
        if header.is_none() && &ty != b"IHDR" {
            return Err(VisionRefusal::Png("a first chunk other than IHDR"));
        }
        if idat_state == 1 && &ty != b"IDAT" {
            idat_state = 2;
        }
        match &ty {
            b"IHDR" => {
                if header.is_some() {
                    return Err(VisionRefusal::Png("a second IHDR"));
                }
                header = Some(ihdr(chunk)?);
            }
            b"PLTE" => {
                let h = header.ok_or(VisionRefusal::Png("a first chunk other than IHDR"))?;
                if palette.is_some() || idat_state != 0 {
                    return Err(VisionRefusal::Png("a second PLTE, or one after IDAT"));
                }
                if h.colour == 0 || h.colour == 4 {
                    return Err(VisionRefusal::Png("a palette in a grey image"));
                }
                let (entries, rest) = chunk.as_chunks::<3>();
                let most = if h.colour == 3 {
                    1_usize << h.depth
                } else {
                    256
                };
                if !rest.is_empty() || entries.is_empty() || entries.len() > most {
                    return Err(VisionRefusal::Png(
                        "a palette of 0, past 2^depth or 256, or not whole entries",
                    ));
                }
                palette = Some(entries.to_vec());
            }
            b"IDAT" => {
                if idat_state == 2 {
                    return Err(VisionRefusal::Png("IDAT chunks that are not consecutive"));
                }
                idat_state = 1;
                idat.try_reserve(chunk.len())
                    .map_err(|_| too_large("the image data", bytes.len() as u64, chunk.len()))?;
                idat.extend_from_slice(chunk);
            }
            b"IEND" => {
                if !chunk.is_empty() {
                    return Err(VisionRefusal::Png("an IEND with data"));
                }
                if at != bytes.len() {
                    return Err(VisionRefusal::Png("bytes after IEND"));
                }
                break;
            }
            _ => {
                // Bit 5 of the first byte clear: critical, and unknown.
                if ty.first().is_some_and(|b| b & 0x20 == 0) {
                    return Err(VisionRefusal::Png("an unknown critical chunk"));
                }
            }
        }
    }
    let h = header.ok_or(VisionRefusal::Png("no IHDR"))?;
    if idat_state == 0 {
        return Err(VisionRefusal::Png("no IDAT"));
    }
    let palette = match (h.colour, palette) {
        (3, None) => return Err(VisionRefusal::Png("a palette image with no PLTE")),
        (3, Some(p)) => p,
        _ => Vec::new(),
    };
    let expected = h.inflated_bytes();
    let raw = zlib_decompress(&idat, expected)?;
    if raw.len() != expected {
        return Err(VisionRefusal::Png(
            "image data shorter than its header implies",
        ));
    }
    let width = h.width as usize;
    let height = h.height as usize;
    let mut pixels = vec![0_u8; width * height * 3];
    let step = h.filter_step();
    let channels = h.channels();
    let mut offset = 0;
    for &pass in h.passes() {
        let (pw, ph) = h.pass_size(pass);
        if pw == 0 || ph == 0 {
            continue;
        }
        let (x0, y0, dx, dy) = pass;
        let row_bytes = h.row_bytes(pw);
        let mut prev = vec![0_u8; row_bytes];
        let mut row = vec![0_u8; row_bytes];
        for r in 0..ph {
            let kind = raw.get(offset).copied().unwrap_or(0);
            let src = raw
                .get(offset + 1..offset + 1 + row_bytes)
                .ok_or(VisionRefusal::Png(
                    "image data shorter than its header implies",
                ))?;
            row.copy_from_slice(src);
            offset += 1 + row_bytes;
            unfilter(kind, &mut row, &prev, step)?;
            let y = y0 + r * dy;
            for c in 0..pw {
                let x = x0 + c * dx;
                let rgb = if h.colour == 3 {
                    let index = usize::from(sample(&row, h.depth, c));
                    *palette
                        .get(index)
                        .ok_or(VisionRefusal::Png("a palette index past the palette"))?
                } else {
                    let s = |k: usize| to_8bit(sample(&row, h.depth, c * channels + k), h.depth);
                    if channels >= 3 {
                        [s(0), s(1), s(2)]
                    } else {
                        let g = s(0);
                        [g, g, g]
                    }
                };
                let at = (y * width + x) * 3;
                if let Some(dst) = pixels.get_mut(at..at + 3) {
                    dst.copy_from_slice(&rgb);
                }
            }
            core::mem::swap(&mut prev, &mut row);
        }
    }
    RgbImage::new(h.width, h.height, pixels)
}

/// Decode an inline image to 8-bit RGB: a PNG by [`decode_png`], a JPEG by
/// [`super::jpeg::decode_jpeg`] (the bytes `stb_image` gives for it, as
/// llama.cpp's loader).
///
/// # Errors
///
/// As [`decode_png`]; `Jpeg` with the JPEG decoder's refusal; as
/// [`RgbImage::new`] for a JPEG's shape.
pub fn decode_image(image: &DataUrlImage) -> Result<RgbImage> {
    match image.media {
        ImageMedia::Png => decode_png(&image.bytes),
        ImageMedia::Jpeg => {
            let j = decode_jpeg(&image.bytes).map_err(VisionRefusal::Jpeg)?;
            RgbImage::new(j.width, j.height, j.rgb)
        }
    }
}

/// A `data:` URL parsed and decoded to 8-bit RGB.
///
/// # Errors
///
/// As [`parse_data_url`] and [`decode_image`].
pub fn decode_data_url(url: &str) -> Result<RgbImage> {
    decode_image(&parse_data_url(url)?)
}

// ---------------------------------------------------------------------------
// The spec and the preprocessor
// ---------------------------------------------------------------------------

/// The `clip.vision.*` hyperparameters of an `inkling2v` tower.
#[derive(Clone, Debug, PartialEq)]
pub struct VisionSpec {
    /// The projector's output width (the language model's embedding).
    pub projection_dim: usize,
    /// The edge the position table was learned at.
    pub image_size: usize,
    /// A patch's edge in pixels.
    pub patch_size: usize,
    /// The tower's width.
    pub embed_dim: usize,
    /// The FFN's hidden width.
    pub ffn_dim: usize,
    /// Transformer blocks.
    pub blocks: usize,
    /// Attention heads.
    pub heads: usize,
    /// Patches merged per side before the projector.
    pub spatial_merge: usize,
    /// Every layer norm's epsilon.
    pub layer_norm_eps: f32,
    /// Per-channel mean (of 0..=1 values).
    pub image_mean: [f32; 3],
    /// Per-channel standard deviation (of 0..=1 values).
    pub image_std: [f32; 3],
}

/// The largest tower dimensions a spec may name (well past Inkling 2
/// Mini's; they keep a hostile file's shapes from sizing allocations).
const EMBED_MAX: usize = 8192;
const FFN_MAX: usize = 32_768;
const BLOCKS_MAX: usize = 128;
const HEADS_MAX: usize = 256;
const PATCH_MAX: usize = 64;
const MERGE_MAX: usize = 8;
const PROJECTION_MAX: usize = 32_768;

impl VisionSpec {
    /// A spec's own consistency: positive sizes within the bounds above,
    /// heads that divide the width into RoPE-able halves (a multiple of 4),
    /// an image size a whole number of patches, a merge of at least 2,
    /// finite positive epsilon and deviations.
    ///
    /// # Errors
    ///
    /// `Metadata` naming the first key at fault.
    pub fn check(&self) -> Result<()> {
        let within = |v: usize, max: usize| v > 0 && v <= max;
        if !within(self.embed_dim, EMBED_MAX) {
            return Err(VisionRefusal::Metadata("clip.vision.embedding_length"));
        }
        if !within(self.ffn_dim, FFN_MAX) {
            return Err(VisionRefusal::Metadata("clip.vision.feed_forward_length"));
        }
        if !within(self.blocks, BLOCKS_MAX) {
            return Err(VisionRefusal::Metadata("clip.vision.block_count"));
        }
        if !within(self.heads, HEADS_MAX)
            || !self.embed_dim.is_multiple_of(self.heads)
            || !(self.embed_dim / self.heads).is_multiple_of(4)
        {
            return Err(VisionRefusal::Metadata("clip.vision.attention.head_count"));
        }
        if !within(self.patch_size, PATCH_MAX) {
            return Err(VisionRefusal::Metadata("clip.vision.patch_size"));
        }
        if self.spatial_merge < 2 || self.spatial_merge > MERGE_MAX {
            return Err(VisionRefusal::Metadata("clip.vision.spatial_merge_size"));
        }
        if !within(self.image_size, IMAGE_EDGE_MAX as usize)
            || !self.image_size.is_multiple_of(self.patch_size)
        {
            return Err(VisionRefusal::Metadata("clip.vision.image_size"));
        }
        if !within(self.projection_dim, PROJECTION_MAX) {
            return Err(VisionRefusal::Metadata("clip.vision.projection_dim"));
        }
        if !(self.layer_norm_eps.is_finite() && self.layer_norm_eps > 0.0) {
            return Err(VisionRefusal::Metadata(
                "clip.vision.attention.layer_norm_epsilon",
            ));
        }
        if !self.image_mean.iter().all(|m| m.is_finite()) {
            return Err(VisionRefusal::Metadata("clip.vision.image_mean"));
        }
        if !self.image_std.iter().all(|s| s.is_finite() && *s > 0.0) {
            return Err(VisionRefusal::Metadata("clip.vision.image_std"));
        }
        Ok(())
    }

    /// The width of one attention head.
    #[must_use]
    pub fn head_dim(&self) -> usize {
        self.embed_dim / self.heads
    }

    /// The pixel alignment of the padded image (`patch_size *
    /// spatial_merge`).
    #[must_use]
    pub fn align(&self) -> usize {
        self.patch_size * self.spatial_merge
    }

    /// Values in one patch (`3 * patch_size^2`).
    #[must_use]
    pub fn patch_values(&self) -> usize {
        3 * self.patch_size * self.patch_size
    }

    /// The side of the learned position grid.
    #[must_use]
    pub fn position_side(&self) -> usize {
        self.image_size / self.patch_size
    }

    /// The spec a GGUF's `clip.vision.*` keys give, checked.
    ///
    /// # Errors
    ///
    /// `Metadata` naming a missing, mistyped or wrong key (an architecture
    /// other than `clip`, no vision encoder, a projector other than
    /// `inkling2v`), and as [`VisionSpec::check`].
    pub fn from_gguf<R>(f: &GgufFile<R>) -> Result<VisionSpec> {
        if f.meta_str("general.architecture") != Some("clip") {
            return Err(VisionRefusal::Metadata("general.architecture"));
        }
        if f.meta("clip.has_vision_encoder") != Some(&GgufValue::Bool(true)) {
            return Err(VisionRefusal::Metadata("clip.has_vision_encoder"));
        }
        if f.meta_str("clip.vision.projector_type") != Some(INKLING2V_PROJECTOR) {
            return Err(VisionRefusal::Metadata("clip.vision.projector_type"));
        }
        let u = |key: &'static str| -> Result<usize> {
            f.meta_u32(key)
                .map(|v| v as usize)
                .ok_or(VisionRefusal::Metadata(key))
        };
        let triple = |key: &'static str| -> Result<[f32; 3]> {
            match f.meta(key) {
                Some(GgufValue::Array(GgufArray::F32(v))) => v
                    .as_slice()
                    .try_into()
                    .map_err(|_| VisionRefusal::Metadata(key)),
                _ => Err(VisionRefusal::Metadata(key)),
            }
        };
        let eps_key = "clip.vision.attention.layer_norm_epsilon";
        let spec = VisionSpec {
            projection_dim: u("clip.vision.projection_dim")?,
            image_size: u("clip.vision.image_size")?,
            patch_size: u("clip.vision.patch_size")?,
            embed_dim: u("clip.vision.embedding_length")?,
            ffn_dim: u("clip.vision.feed_forward_length")?,
            blocks: u("clip.vision.block_count")?,
            heads: u("clip.vision.attention.head_count")?,
            spatial_merge: u("clip.vision.spatial_merge_size")?,
            layer_norm_eps: f
                .meta_f32(eps_key)
                .ok_or(VisionRefusal::Metadata(eps_key))?,
            image_mean: triple("clip.vision.image_mean")?,
            image_std: triple("clip.vision.image_std")?,
        };
        spec.check()?;
        Ok(spec)
    }
}

/// An image ready for the tower: padded, normalised and cut into patches.
#[derive(Clone, Debug, PartialEq)]
pub struct PreprocessedImage {
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) patch_size: usize,
    pub(super) spatial_merge: usize,
    pub(super) patches: Vec<f32>,
}

impl PreprocessedImage {
    /// The padded width in pixels.
    #[must_use]
    pub const fn width(&self) -> usize {
        self.width
    }

    /// The padded height in pixels.
    #[must_use]
    pub const fn height(&self) -> usize {
        self.height
    }

    /// Patch columns.
    #[must_use]
    pub const fn grid_w(&self) -> usize {
        self.width / self.patch_size
    }

    /// Patch rows.
    #[must_use]
    pub const fn grid_h(&self) -> usize {
        self.height / self.patch_size
    }

    /// Patches (`grid_w * grid_h`).
    #[must_use]
    pub const fn patch_count(&self) -> usize {
        self.grid_w() * self.grid_h()
    }

    /// Image tokens after the merge (`(grid_w / m) * (grid_h / m)`).
    #[must_use]
    pub const fn tokens(&self) -> usize {
        (self.grid_w() / self.spatial_merge) * (self.grid_h() / self.spatial_merge)
    }

    /// Merged columns.
    #[must_use]
    pub const fn merged_w(&self) -> usize {
        self.grid_w() / self.spatial_merge
    }

    /// Merged rows.
    #[must_use]
    pub const fn merged_h(&self) -> usize {
        self.grid_h() / self.spatial_merge
    }

    /// The patches, row-major over the grid, each `(channel, row, column)`
    /// ordered as the patch embedding reads it.
    #[must_use]
    pub fn patches(&self) -> &[f32] {
        &self.patches
    }
}

/// `x` rounded up to a multiple of `align`.
fn align_up(x: usize, align: usize) -> usize {
    x.div_ceil(align) * align
}

/// llama.cpp's `calc_size_preserved_ratio` with `align_size` and
/// `max_pixels` only (its `f32` arithmetic and `std::round`).
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    reason = "llama.cpp's float-to-int casts, on edges at most IMAGE_EDGE_MAX"
)]
fn preserved_ratio(width: usize, height: usize, align: usize, max_pixels: usize) -> (usize, usize) {
    let f = align as f32;
    let round_by = |x: f32| ((x / f).round() as i64) * align as i64;
    let floor_by = |x: f32| ((x / f).floor() as i64) * align as i64;
    let a = align as i64;
    let mut w_bar = a.max(round_by(width as f32));
    let mut h_bar = a.max(round_by(height as f32));
    if max_pixels > 0 && h_bar * w_bar > max_pixels as i64 {
        let beta = (height as f32 * width as f32 / max_pixels as f32).sqrt();
        h_bar = a.max(floor_by(height as f32 / beta));
        w_bar = a.max(floor_by(width as f32 / beta));
    }
    (w_bar.max(0) as usize, h_bar.max(0) as usize)
}

/// Pillow's bicubic filter (`a = -0.5`).
fn bicubic(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

/// Fixed-point fraction bits of the resampler's weights.
const RESAMPLE_BITS: u32 = 22;

/// One dimension's `(first input, count)` per output and fixed-point
/// weights (`ksize` per output), as Pillow's `precompute_coeffs`.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    reason = "Pillow's truncating casts, on edges at most IMAGE_EDGE_MAX"
)]
fn resample_weights(input: usize, output: usize) -> (usize, Vec<(usize, usize)>, Vec<i64>) {
    let scale = input as f64 / output as f64;
    let filterscale = scale.max(1.0);
    let support = 2.0 * filterscale;
    let ksize = (support.ceil() as usize) * 2 + 1;
    let mut bounds = Vec::with_capacity(output);
    let mut weights = vec![0_i64; output * ksize];
    for (xx, row) in weights.chunks_mut(ksize).enumerate() {
        let center = (xx as f64 + 0.5) * scale;
        let ss = 1.0 / filterscale;
        // `static_cast<int>` truncates toward zero, then clamps to 0.
        let xmin = ((center - support + 0.5) as i64).max(0) as usize;
        let xmax = ((center + support + 0.5) as i64).min(input as i64).max(0) as usize;
        let count = xmax.saturating_sub(xmin).min(ksize);
        let mut pre = vec![0.0_f64; ksize];
        let mut ww = 0.0;
        for (x, w) in pre.iter_mut().enumerate().take(count) {
            *w = bicubic(((x + xmin) as f64 - center + 0.5) * ss);
            ww += *w;
        }
        for (slot, w) in row.iter_mut().zip(&pre) {
            let w = if ww == 0.0 { *w } else { *w / ww };
            let fx = w * f64::from(1_u32 << RESAMPLE_BITS) + if w < 0.0 { -0.5 } else { 0.5 };
            *slot = i64::from(fx as i32);
        }
        bounds.push((xmin, count));
    }
    (ksize, bounds, weights)
}

fn clip8(v: i64) -> u8 {
    u8::try_from(v.clamp(0, 255)).unwrap_or(0)
}

/// Resize RGB `src` (`w x h`) to `tw x th` as llama.cpp's `resize_pillow`
/// with bicubic: the horizontal pass first, then the vertical, each
/// skipped when its edge is unchanged.
#[allow(
    clippy::indexing_slicing,
    reason = "indices within the bounds Pillow's weights give"
)]
fn resize_bicubic(src: &[u8], w: usize, h: usize, tw: usize, th: usize) -> Vec<u8> {
    let half = 1_i64 << (RESAMPLE_BITS - 1);
    let mut cur = src.to_vec();
    let mut cw = w;
    if tw != w {
        let (ksize, bounds, weights) = resample_weights(w, tw);
        let mut out = vec![0_u8; tw * h * 3];
        for y in 0..h {
            for (xx, &(xmin, count)) in bounds.iter().enumerate() {
                let k = &weights[xx * ksize..xx * ksize + count];
                for c in 0..3 {
                    let mut ss = half;
                    for (x, &wk) in k.iter().enumerate() {
                        ss += i64::from(cur[(y * cw + xmin + x) * 3 + c]) * wk;
                    }
                    out[(y * tw + xx) * 3 + c] = clip8(ss >> RESAMPLE_BITS);
                }
            }
        }
        cur = out;
        cw = tw;
    }
    if th != h {
        let (ksize, bounds, weights) = resample_weights(h, th);
        let row = cw * 3;
        let mut out = vec![0_u8; row * th];
        for (yy, &(ymin, count)) in bounds.iter().enumerate() {
            let k = &weights[yy * ksize..yy * ksize + count];
            for i in 0..row {
                let mut ss = half;
                for (y, &wk) in k.iter().enumerate() {
                    ss += i64::from(cur[(ymin + y) * row + i]) * wk;
                }
                out[yy * row + i] = clip8(ss >> RESAMPLE_BITS);
            }
        }
        cur = out;
    }
    cur
}

/// The size an image is resized to before padding (itself when its
/// aligned area fits [`INKLING2V_TOKENS_MAX`] tokens), as llama.cpp's
/// `mtmd_image_preprocessor_inkling2v`.
#[must_use]
pub fn resized_size(spec: &VisionSpec, width: usize, height: usize) -> (usize, usize) {
    let align = spec.align();
    let max_pixels = INKLING2V_TOKENS_MAX as usize * align * align;
    if align_up(width, align) * align_up(height, align) > max_pixels {
        preserved_ratio(width, height, align, max_pixels)
    } else {
        (width, height)
    }
}

/// Preprocess `img` for the tower `spec` describes (see the module's
/// preprocess rule).
///
/// # Errors
///
/// `Metadata` for a spec that fails [`VisionSpec::check`]; `Image` when
/// the resized size is degenerate.
pub fn preprocess_image(spec: &VisionSpec, img: &RgbImage) -> Result<PreprocessedImage> {
    spec.check()?;
    let (w0, h0) = (img.width as usize, img.height as usize);
    let (w, h) = resized_size(spec, w0, h0);
    if w == 0 || h == 0 {
        return Err(VisionRefusal::Image("a resized edge of zero"));
    }
    let resized;
    let src: &[u8] = if (w, h) == (w0, h0) {
        &img.pixels
    } else {
        resized = resize_bicubic(&img.pixels, w0, h0, w, h);
        &resized
    };
    let align = spec.align();
    let (pw, ph) = (align_up(w, align), align_up(h, align));
    let mean: [f32; 3] = spec.image_mean.map(|m| m * 255.0);
    let std: [f32; 3] = spec.image_std.map(|s| s * 255.0);
    let p = spec.patch_size;
    let (gw, gh) = (pw / p, ph / p);
    let per = spec.patch_values();
    let mut patches = vec![0.0_f32; gw * gh * per];
    for (index, patch) in patches.chunks_mut(per).enumerate() {
        let (py, px) = (index / gw, index % gw);
        for (c, plane) in patch.chunks_mut(p * p).enumerate() {
            let (m, s) = (
                mean.get(c).copied().unwrap_or(0.0),
                std.get(c).copied().unwrap_or(1.0),
            );
            for (ky, line) in plane.chunks_mut(p).enumerate() {
                let y = py * p + ky;
                for (kx, v) in line.iter_mut().enumerate() {
                    let x = px * p + kx;
                    let raw = if x < w && y < h {
                        f32::from(src.get((y * w + x) * 3 + c).copied().unwrap_or(0))
                    } else {
                        -1.0
                    };
                    *v = (raw - m) / s;
                }
            }
        }
    }
    Ok(PreprocessedImage {
        width: pw,
        height: ph,
        patch_size: p,
        spatial_merge: spec.spatial_merge,
        patches,
    })
}

// ---------------------------------------------------------------------------
// The weights
// ---------------------------------------------------------------------------

/// A row-major bfloat16 matrix (`rows` outputs of `k` inputs), GGML's
/// `[k, rows]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Bf16Rows {
    pub(super) rows: usize,
    pub(super) k: usize,
    pub(super) bits: Vec<u16>,
}

impl Bf16Rows {
    /// A matrix from its bits, `rows * k` of them.
    ///
    /// # Errors
    ///
    /// `Tensor` for the wrong count.
    pub fn new(rows: usize, k: usize, bits: Vec<u16>) -> Result<Bf16Rows> {
        if rows.checked_mul(k) != Some(bits.len()) || rows == 0 || k == 0 {
            return Err(VisionRefusal::Tensor {
                name: String::from("bf16 matrix"),
                reason: "bits that are not rows x k",
            });
        }
        Ok(Bf16Rows { rows, k, bits })
    }

    /// Outputs.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Inputs.
    #[must_use]
    pub const fn k(&self) -> usize {
        self.k
    }

    /// `y[t] = W x[t]` (+ `bias`) for every token `t` of `x` (`k` values
    /// each), into `rows` values each.
    #[allow(
        clippy::indexing_slicing,
        reason = "lengths checked by the caller's shapes"
    )]
    fn apply(&self, x: &[f32], tokens: usize, bias: Option<&[f32]>) -> Vec<f32> {
        let mut y = vec![0.0_f32; tokens * self.rows];
        let mut row = vec![0.0_f32; self.k];
        for r in 0..self.rows {
            for (dst, &b) in row.iter_mut().zip(&self.bits[r * self.k..(r + 1) * self.k]) {
                *dst = bf16_to_f32(b);
            }
            let b = bias.map_or(0.0, |b| b[r]);
            for t in 0..tokens {
                y[t * self.rows + r] = dot(&row, &x[t * self.k..(t + 1) * self.k]) + b;
            }
        }
        y
    }
}

/// `a . b`, eight lanes summed in `f32` then added.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut lanes = [0.0_f32; 8];
    let (ac, ar) = a.as_chunks::<8>();
    let (bc, br) = b.as_chunks::<8>();
    for (x, y) in ac.iter().zip(bc) {
        for ((l, &p), &q) in lanes.iter_mut().zip(x).zip(y) {
            *l += p * q;
        }
    }
    let mut sum: f32 = lanes.iter().sum();
    for (&p, &q) in ar.iter().zip(br) {
        sum += p * q;
    }
    sum
}

/// One transformer block's weights.
#[derive(Clone, Debug, PartialEq)]
pub struct VisionBlock {
    pub(super) ln1_w: Vec<f32>,
    pub(super) ln1_b: Vec<f32>,
    pub(super) ln2_w: Vec<f32>,
    pub(super) ln2_b: Vec<f32>,
    pub(super) ls1: Vec<f32>,
    pub(super) ls2: Vec<f32>,
    pub(super) q: Bf16Rows,
    pub(super) q_b: Vec<f32>,
    pub(super) k: Bf16Rows,
    pub(super) k_b: Vec<f32>,
    pub(super) v: Bf16Rows,
    pub(super) v_b: Vec<f32>,
    pub(super) out: Bf16Rows,
    pub(super) out_b: Vec<f32>,
    pub(super) up: Bf16Rows,
    pub(super) up_b: Vec<f32>,
    pub(super) down: Bf16Rows,
    pub(super) down_b: Vec<f32>,
}

/// An `inkling2v` `mmproj` file's every tensor, checked and on the host.
#[derive(Clone, Debug, PartialEq)]
pub struct MmprojWeights {
    pub(super) spec: VisionSpec,
    pub(super) class_embd: Vec<f32>,
    pub(super) class_pos: Vec<f32>,
    pub(super) patch_embd: Vec<f32>,
    pub(super) patch_bias: Option<Vec<f32>>,
    pub(super) position: Vec<f32>,
    pub(super) blocks: Vec<VisionBlock>,
    pub(super) pre_ln_w: Vec<f32>,
    pub(super) pre_ln_b: Vec<f32>,
    pub(super) mm1: Bf16Rows,
    pub(super) mm1_b: Option<Vec<f32>>,
    pub(super) mm2: Bf16Rows,
    pub(super) mm2_b: Option<Vec<f32>>,
    pub(super) tensors: usize,
}

/// The block tensors' suffixes, type and GGML dims (`d` the width, `f`
/// the FFN's).
fn block_tensors(d: u64, f: u64) -> [(&'static str, GgmlType, Vec<u64>); 18] {
    [
        ("ln1.weight", GgmlType::F32, vec![d]),
        ("ln1.bias", GgmlType::F32, vec![d]),
        ("ln2.weight", GgmlType::F32, vec![d]),
        ("ln2.bias", GgmlType::F32, vec![d]),
        ("ls1.weight", GgmlType::F32, vec![d]),
        ("ls2.weight", GgmlType::F32, vec![d]),
        ("attn_q.weight", GgmlType::BF16, vec![d, d]),
        ("attn_q.bias", GgmlType::F32, vec![d]),
        ("attn_k.weight", GgmlType::BF16, vec![d, d]),
        ("attn_k.bias", GgmlType::F32, vec![d]),
        ("attn_v.weight", GgmlType::BF16, vec![d, d]),
        ("attn_v.bias", GgmlType::F32, vec![d]),
        ("attn_out.weight", GgmlType::BF16, vec![d, d]),
        ("attn_out.bias", GgmlType::F32, vec![d]),
        ("ffn_up.weight", GgmlType::BF16, vec![d, f]),
        ("ffn_up.bias", GgmlType::F32, vec![f]),
        ("ffn_down.weight", GgmlType::BF16, vec![f, d]),
        ("ffn_down.bias", GgmlType::F32, vec![d]),
    ]
}

/// Every tensor name an `inkling2v` file of `spec` may hold, with its
/// type, GGML dims and whether it must be present; `hidden` is the
/// projector's inner width (`mm.1`'s outputs).
fn expected_tensors(spec: &VisionSpec, hidden: u64) -> Vec<(String, GgmlType, Vec<u64>, bool)> {
    let w = |v: usize| v as u64;
    let (d, f) = (w(spec.embed_dim), w(spec.ffn_dim));
    let p = w(spec.patch_size);
    let side = w(spec.position_side());
    let merged = d * w(spec.spatial_merge * spec.spatial_merge);
    let mut out = vec![
        (String::from("v.class_embd"), GgmlType::F32, vec![d], true),
        (
            String::from("v.class_position_embd.weight"),
            GgmlType::F32,
            vec![d],
            true,
        ),
        (
            String::from("v.patch_embd.weight"),
            GgmlType::F32,
            vec![p, p, 3, d],
            true,
        ),
        (
            String::from("v.patch_embd.bias"),
            GgmlType::F32,
            vec![d],
            false,
        ),
        (
            String::from("v.position_embd.weight"),
            GgmlType::F32,
            vec![d, side * side],
            true,
        ),
        (
            String::from("v.pre_ln.weight"),
            GgmlType::F32,
            vec![d],
            true,
        ),
        (String::from("v.pre_ln.bias"), GgmlType::F32, vec![d], true),
        (
            String::from("mm.1.weight"),
            GgmlType::BF16,
            vec![merged, hidden],
            true,
        ),
        (
            String::from("mm.1.bias"),
            GgmlType::F32,
            vec![hidden],
            false,
        ),
        (
            String::from("mm.2.weight"),
            GgmlType::BF16,
            vec![hidden, w(spec.projection_dim)],
            true,
        ),
        (
            String::from("mm.2.bias"),
            GgmlType::F32,
            vec![w(spec.projection_dim)],
            false,
        ),
    ];
    for b in 0..spec.blocks {
        for (suffix, ty, dims) in block_tensors(d, f) {
            out.push((format!("v.blk.{b}.{suffix}"), ty, dims, true));
        }
    }
    out
}

fn tensor_fault(name: &str, reason: &'static str) -> VisionRefusal {
    VisionRefusal::Tensor {
        name: name.to_owned(),
        reason,
    }
}

fn read_vec<R: Read + Seek>(f: &mut GgufFile<R>, name: &str) -> Result<Vec<f32>> {
    let v = f.read_f32(name)?;
    if !v.iter().all(|x| x.is_finite()) {
        return Err(VisionRefusal::NonFinite(name.to_owned()));
    }
    Ok(v)
}

fn read_opt<R: Read + Seek>(f: &mut GgufFile<R>, name: &str) -> Result<Option<Vec<f32>>> {
    if f.tensor(name).is_ok() {
        read_vec(f, name).map(Some)
    } else {
        Ok(None)
    }
}

fn read_bf16<R: Read + Seek>(f: &mut GgufFile<R>, name: &str) -> Result<Bf16Rows> {
    let (rows, k) = f.tensor(name)?.matrix();
    let bytes = f.read_tensor_bytes(name)?;
    let bits: Vec<u16> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes(*b))
        .collect();
    // Exponent all ones: an infinity or a NaN.
    if bits.iter().any(|&b| b & 0x7f80 == 0x7f80) {
        return Err(VisionRefusal::NonFinite(name.to_owned()));
    }
    let size = |v: u64| usize::try_from(v).map_err(|_| tensor_fault(name, "too large"));
    Bf16Rows::new(size(rows)?, size(k)?, bits)
        .map_err(|_| tensor_fault(name, "bits that are not rows x k"))
}

impl MmprojWeights {
    /// Open and load the `mmproj` GGUF at `path`.
    ///
    /// # Errors
    ///
    /// As [`GgufFile::open`] and [`MmprojWeights::load_gguf`].
    pub fn open(path: &Path) -> Result<MmprojWeights> {
        let mut f = GgufFile::open(path)?;
        MmprojWeights::load_gguf(&mut f)
    }

    /// Load every tensor of an `inkling2v` `mmproj` file: its spec from
    /// the metadata, then each tensor the spec implies checked for its
    /// exact type and shape before it is read, and for finite values after.
    /// A tensor the spec does not name is refused, so nothing in the file
    /// is silently dropped.
    ///
    /// # Errors
    ///
    /// As [`VisionSpec::from_gguf`]; `Tensor` for a missing, unexpected,
    /// mistyped or misshapen tensor; `NonFinite`; `Gguf` for a read the
    /// GGUF reader refuses (truncated data among them).
    pub fn load_gguf<R: Read + Seek>(f: &mut GgufFile<R>) -> Result<MmprojWeights> {
        let spec = VisionSpec::from_gguf(f)?;
        // The projector's inner width is the file's own (`mm.1`'s outputs,
        // `mm.2`'s inputs), held to the FFN bound.
        let hidden = f
            .tensor("mm.1.weight")
            .map_err(|_| tensor_fault("mm.1.weight", "missing"))?
            .dims()
            .get(1)
            .copied()
            .filter(|&h| h > 0 && h <= FFN_MAX as u64)
            .ok_or_else(|| tensor_fault("mm.1.weight", "the wrong shape"))?;
        let expected = expected_tensors(&spec, hidden);
        for t in f.tensors() {
            if !expected.iter().any(|(name, ..)| name == t.name()) {
                return Err(tensor_fault(t.name(), "not a tensor of an inkling2v tower"));
            }
        }
        let mut present = 0;
        for (name, ty, dims, required) in &expected {
            let Ok(t) = f.tensor(name) else {
                if *required {
                    return Err(tensor_fault(name, "missing"));
                }
                continue;
            };
            if t.ggml_type() != *ty {
                return Err(tensor_fault(name, "the wrong type"));
            }
            if t.dims() != dims.as_slice() {
                return Err(tensor_fault(name, "the wrong shape"));
            }
            present += 1;
        }
        let mut blocks = Vec::with_capacity(spec.blocks);
        for b in 0..spec.blocks {
            let n = |s: &str| format!("v.blk.{b}.{s}");
            blocks.push(VisionBlock {
                ln1_w: read_vec(f, &n("ln1.weight"))?,
                ln1_b: read_vec(f, &n("ln1.bias"))?,
                ln2_w: read_vec(f, &n("ln2.weight"))?,
                ln2_b: read_vec(f, &n("ln2.bias"))?,
                ls1: read_vec(f, &n("ls1.weight"))?,
                ls2: read_vec(f, &n("ls2.weight"))?,
                q: read_bf16(f, &n("attn_q.weight"))?,
                q_b: read_vec(f, &n("attn_q.bias"))?,
                k: read_bf16(f, &n("attn_k.weight"))?,
                k_b: read_vec(f, &n("attn_k.bias"))?,
                v: read_bf16(f, &n("attn_v.weight"))?,
                v_b: read_vec(f, &n("attn_v.bias"))?,
                out: read_bf16(f, &n("attn_out.weight"))?,
                out_b: read_vec(f, &n("attn_out.bias"))?,
                up: read_bf16(f, &n("ffn_up.weight"))?,
                up_b: read_vec(f, &n("ffn_up.bias"))?,
                down: read_bf16(f, &n("ffn_down.weight"))?,
                down_b: read_vec(f, &n("ffn_down.bias"))?,
            });
        }
        Ok(MmprojWeights {
            class_embd: read_vec(f, "v.class_embd")?,
            class_pos: read_vec(f, "v.class_position_embd.weight")?,
            patch_embd: read_vec(f, "v.patch_embd.weight")?,
            patch_bias: read_opt(f, "v.patch_embd.bias")?,
            position: read_vec(f, "v.position_embd.weight")?,
            blocks,
            pre_ln_w: read_vec(f, "v.pre_ln.weight")?,
            pre_ln_b: read_vec(f, "v.pre_ln.bias")?,
            mm1: read_bf16(f, "mm.1.weight")?,
            mm1_b: read_opt(f, "mm.1.bias")?,
            mm2: read_bf16(f, "mm.2.weight")?,
            mm2_b: read_opt(f, "mm.2.bias")?,
            tensors: present,
            spec,
        })
    }

    /// Its spec.
    #[must_use]
    pub const fn spec(&self) -> &VisionSpec {
        &self.spec
    }

    /// Tensors loaded.
    #[must_use]
    pub const fn tensor_count(&self) -> usize {
        self.tensors
    }

    /// Its blocks.
    #[must_use]
    pub fn blocks(&self) -> &[VisionBlock] {
        &self.blocks
    }
}

// ---------------------------------------------------------------------------
// The reference forward pass
// ---------------------------------------------------------------------------

/// The tower's output: `tokens` rows of `dim` values.
#[derive(Clone, Debug, PartialEq)]
pub struct VisionEmbeddings {
    pub(super) merged_w: usize,
    pub(super) merged_h: usize,
    pub(super) dim: usize,
    pub(super) values: Vec<f32>,
}

impl VisionEmbeddings {
    /// Image tokens (`merged_w * merged_h`).
    #[must_use]
    pub const fn tokens(&self) -> usize {
        self.merged_w * self.merged_h
    }

    /// Merged columns.
    #[must_use]
    pub const fn merged_w(&self) -> usize {
        self.merged_w
    }

    /// Merged rows.
    #[must_use]
    pub const fn merged_h(&self) -> usize {
        self.merged_h
    }

    /// Values per token (the projection width).
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.dim
    }

    /// The embeddings, token-major.
    #[must_use]
    pub fn values(&self) -> &[f32] {
        &self.values
    }

    /// The embeddings rounded to bfloat16.
    #[must_use]
    pub fn to_bf16(&self) -> Vec<u16> {
        self.values.iter().map(|&v| f32_to_bf16(v)).collect()
    }
}

/// `erf(x)`, Numerical Recipes' `erfc` Chebyshev fit (fractional error
/// below 1.2e-7 everywhere), in `f64`.
fn erf(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let poly = -z * z - 1.265_512_23
        + t * (1.000_023_68
            + t * (0.374_091_96
                + t * (0.096_784_18
                    + t * (-0.186_288_06
                        + t * (0.278_868_07
                            + t * (-1.135_203_98
                                + t * (1.488_515_87 + t * (-0.822_152_23 + t * 0.170_872_77))))))));
    let erfc = t * poly.exp();
    if x >= 0.0 { 1.0 - erfc } else { erfc - 1.0 }
}

/// ggml's `gelu_erf`: `0.5 x (1 + erf(x / sqrt 2))`.
#[allow(
    clippy::cast_possible_truncation,
    reason = "the f64 result rounded back to f32"
)]
pub(super) fn gelu_erf(x: f32) -> f32 {
    let x = f64::from(x);
    (0.5 * x * (1.0 + erf(x * core::f64::consts::FRAC_1_SQRT_2))) as f32
}

/// ggml's `norm` then `* w + b`, each row of `d`, sums in `f64`.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "row widths at most 8192"
)]
pub(super) fn layer_norm(x: &[f32], d: usize, w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    let mut out = vec![0.0_f32; x.len()];
    for (src, dst) in x.chunks(d).zip(out.chunks_mut(d)) {
        let mean = (src.iter().map(|&v| f64::from(v)).sum::<f64>() / d as f64) as f32;
        let var = src
            .iter()
            .map(|&v| {
                let c = f64::from(v - mean);
                c * c
            })
            .sum::<f64>()
            / d as f64;
        let scale = (1.0 / (var + f64::from(eps)).sqrt()) as f32;
        for (((o, &v), &wi), &bi) in dst.iter_mut().zip(src).zip(w).zip(b) {
            *o = (v - mean) * scale * wi + bi;
        }
    }
    out
}

/// The learned position table (`side x side` rows of `d`) resized to
/// `gw x gh` as ggml's bilinear `upscale` (half-pixel centres, edges
/// clamped), or as is when the grid is the table's.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::indexing_slicing,
    reason = "grid sides at most IMAGE_EDGE_MAX; indices clamped into the table"
)]
pub(super) fn positions(table: &[f32], side: usize, d: usize, gw: usize, gh: usize) -> Vec<f32> {
    if gw == side && gh == side {
        return table.to_vec();
    }
    let sf0 = gw as f32 / side as f32;
    let sf1 = gh as f32 / side as f32;
    let last = side as i64 - 1;
    let at = |x: i64, y: i64| (x as usize + side * y as usize) * d;
    let mut out = vec![0.0_f32; gw * gh * d];
    for i1 in 0..gh {
        let y = (i1 as f32 + 0.5) / sf1 - 0.5;
        let y0 = (y.floor() as i64).clamp(0, last);
        let below = (y.floor() as i64 + 1).clamp(0, last);
        let dy = (y - y0 as f32).clamp(0.0, 1.0);
        for i0 in 0..gw {
            let x = (i0 as f32 + 0.5) / sf0 - 0.5;
            let left = (x.floor() as i64).clamp(0, last);
            let right = (x.floor() as i64 + 1).clamp(0, last);
            let dx = (x - left as f32).clamp(0.0, 1.0);
            let (pa, pb, pc, pd) = (
                at(left, y0),
                at(right, y0),
                at(left, below),
                at(right, below),
            );
            let dst = (i0 + gw * i1) * d;
            for e in 0..d {
                let (a, b, c, dd) = (table[pa + e], table[pb + e], table[pc + e], table[pd + e]);
                out[dst + e] = a * (1.0 - dx) * (1.0 - dy)
                    + b * dx * (1.0 - dy)
                    + c * (1.0 - dx) * dy
                    + dd * dx * dy;
            }
        }
    }
    out
}

/// ggml's normal-mode RoPE on `n_dims` values from `offset` of one head:
/// pairs `(2i, 2i + 1)` turned by `pos * base^(-2i / n_dims)`, the angle
/// stepped by `f32` products as ggml's cache does.
#[allow(
    clippy::cast_precision_loss,
    clippy::indexing_slicing,
    reason = "positions at most 2^14; offsets within the head"
)]
fn rope(head: &mut [f32], offset: usize, n_dims: usize, pos: usize, base: f32) {
    let theta_scale = base.powf(-2.0 / n_dims as f32);
    let mut theta = pos as f32;
    for i in (0..n_dims).step_by(2) {
        let (s, c) = theta.sin_cos();
        let even = head[offset + i];
        let odd = head[offset + i + 1];
        head[offset + i] = even * c - odd * s;
        head[offset + i + 1] = even * s + odd * c;
        theta *= theta_scale;
    }
}

fn softmax_in_place(v: &mut [f32]) {
    let max = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0_f64;
    for x in v.iter_mut() {
        *x = (*x - max).exp();
        sum += f64::from(*x);
    }
    #[allow(
        clippy::cast_possible_truncation,
        reason = "the f64 sum's reciprocal in f32"
    )]
    let inv = (1.0 / sum) as f32;
    for x in v.iter_mut() {
        *x *= inv;
    }
}

/// One block on `x` (`n` tokens of `d`), in place.
#[allow(
    clippy::indexing_slicing,
    clippy::cast_precision_loss,
    reason = "lengths fixed by the checked spec"
)]
fn block_forward(
    spec: &VisionSpec,
    blk: &VisionBlock,
    x: &mut [f32],
    n: usize,
    pos: &[(usize, usize)],
) {
    let d = spec.embed_dim;
    let heads = spec.heads;
    let hd = spec.head_dim();
    let half = hd / 2;
    let eps = spec.layer_norm_eps;
    let h = layer_norm(x, d, &blk.ln1_w, &blk.ln1_b, eps);
    let mut q = blk.q.apply(&h, n, Some(&blk.q_b));
    let mut k = blk.k.apply(&h, n, Some(&blk.k_b));
    let v = blk.v.apply(&h, n, Some(&blk.v_b));
    for (t, &(pw, ph)) in pos.iter().enumerate().take(n) {
        for hh in 0..heads {
            let at = t * d + hh * hd;
            for m in [&mut q, &mut k] {
                let head = &mut m[at..at + hd];
                rope(head, 0, half, pw, INKLING2V_ROPE_BASE);
                rope(head, half, half, ph, INKLING2V_ROPE_BASE);
            }
        }
    }
    let scale = 1.0 / (hd as f32).sqrt();
    let mut attn = vec![0.0_f32; n * d];
    let mut scores = vec![0.0_f32; n];
    for hh in 0..heads {
        for i in 0..n {
            let qi = &q[i * d + hh * hd..i * d + hh * hd + hd];
            for (j, s) in scores.iter_mut().enumerate() {
                *s = dot(qi, &k[j * d + hh * hd..j * d + hh * hd + hd]) * scale;
            }
            softmax_in_place(&mut scores);
            let dst = &mut attn[i * d + hh * hd..i * d + hh * hd + hd];
            for (j, &p) in scores.iter().enumerate() {
                for (o, &vv) in dst
                    .iter_mut()
                    .zip(&v[j * d + hh * hd..j * d + hh * hd + hd])
                {
                    *o += p * vv;
                }
            }
        }
    }
    let o = blk.out.apply(&attn, n, Some(&blk.out_b));
    for (t, row) in x.chunks_mut(d).enumerate() {
        for (e, xv) in row.iter_mut().enumerate() {
            *xv += o[t * d + e] * blk.ls1[e];
        }
    }
    let h = layer_norm(x, d, &blk.ln2_w, &blk.ln2_b, eps);
    let mut f = blk.up.apply(&h, n, Some(&blk.up_b));
    for z in &mut f {
        *z = gelu_erf(*z);
    }
    let down = blk.down.apply(&f, n, Some(&blk.down_b));
    for (t, row) in x.chunks_mut(d).enumerate() {
        for (e, xv) in row.iter_mut().enumerate() {
            *xv += down[t * d + e] * blk.ls2[e];
        }
    }
}

/// The `inkling2v` tower's forward pass in `f32` on the host (see the
/// module's encode rule): `img` to `tokens x projection_dim` embeddings.
///
/// # Errors
///
/// `Mismatch` when `img` was preprocessed for another patch size or merge,
/// or its grid is not a whole number of merge windows.
#[allow(
    clippy::indexing_slicing,
    reason = "lengths fixed by the checked spec and image"
)]
pub fn encode_cpu(weights: &MmprojWeights, img: &PreprocessedImage) -> Result<VisionEmbeddings> {
    let spec = &weights.spec;
    if img.patch_size != spec.patch_size || img.spatial_merge != spec.spatial_merge {
        return Err(VisionRefusal::Mismatch("the patch size or merge"));
    }
    let (gw, gh) = (img.grid_w(), img.grid_h());
    let m = spec.spatial_merge;
    if gw == 0 || gh == 0 || !gw.is_multiple_of(m) || !gh.is_multiple_of(m) {
        return Err(VisionRefusal::Mismatch(
            "a grid that is not whole merge windows",
        ));
    }
    let per = spec.patch_values();
    let n_patches = gw * gh;
    if img.patches.len() != n_patches * per {
        return Err(VisionRefusal::Mismatch("the patch values"));
    }
    let d = spec.embed_dim;
    let n = n_patches + 1;
    let mut x = vec![0.0_f32; n * d];
    // The class token first, then the patches.
    for ((v, &c), &p) in x
        .iter_mut()
        .zip(&weights.class_embd)
        .zip(&weights.class_pos)
    {
        *v = c + p;
    }
    let pos_table = positions(&weights.position, spec.position_side(), d, gw, gh);
    for p in 0..n_patches {
        let patch = &img.patches[p * per..(p + 1) * per];
        for e in 0..d {
            let mut v = dot(&weights.patch_embd[e * per..(e + 1) * per], patch);
            if let Some(b) = &weights.patch_bias {
                v += b[e];
            }
            x[(p + 1) * d + e] = v + pos_table[p * d + e];
        }
    }
    let mut x = layer_norm(
        &x,
        d,
        &weights.pre_ln_w,
        &weights.pre_ln_b,
        spec.layer_norm_eps,
    );
    let mut pos = Vec::with_capacity(n);
    pos.push((0, 0));
    for y in 0..gh {
        for c in 0..gw {
            pos.push((c + 1, y + 1));
        }
    }
    for blk in &weights.blocks {
        block_forward(spec, blk, &mut x, n, &pos);
    }
    // Drop the class token; merge each m x m window, (row, column) within.
    let (mw, mh) = (gw / m, gh / m);
    let tokens = mw * mh;
    let wide = d * m * m;
    let mut merged = vec![0.0_f32; tokens * wide];
    for ty in 0..mh {
        for tx in 0..mw {
            let dst = (ty * mw + tx) * wide;
            for dy in 0..m {
                for dx in 0..m {
                    let p = (ty * m + dy) * gw + tx * m + dx;
                    let at = dst + (dy * m + dx) * d;
                    merged[at..at + d].copy_from_slice(&x[(p + 1) * d..(p + 2) * d]);
                }
            }
        }
    }
    let mut hidden = weights.mm1.apply(&merged, tokens, weights.mm1_b.as_deref());
    for z in &mut hidden {
        *z = gelu_erf(*z);
    }
    let values = weights.mm2.apply(&hidden, tokens, weights.mm2_b.as_deref());
    Ok(VisionEmbeddings {
        merged_w: mw,
        merged_h: mh,
        dim: spec.projection_dim,
        values,
    })
}

#[cfg(test)]
#[path = "tests_vision.rs"]
mod tests;
