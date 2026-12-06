//! A JPEG decoder for the server's `data:image/jpeg;base64` inputs, in safe
//! Rust with no dependencies, written to give the same RGB bytes as
//! `llama.cpp`'s `stb_image` (v2.32, `stbi_load_from_memory(.., 3)`): its
//! integer IDCT (`jidctint`'s constants at 12 bits), its fixed-point
//! YCbCr-to-RGB rows, its chroma upsampling (triangle filters for 2x1, 1x2
//! and 2x2 ratios, nearest sample for every other ratio), its colour-space
//! rules (Adobe `APP14`, `JFIF`, component ids `R`, `G`, `B`), and its
//! entropy reader byte for byte. One difference is kept on purpose:
//! `stb_image` stops decoding a progressive scan's blocks once its reader
//! has buffered the marker after the scan, while bits of the scan are still
//! unread, so it refuses some valid progressive files and corrupts the last
//! blocks of others. This decoder reads every block, and gives the bytes
//! `stb_image` gives for the same coefficients coded sequentially.
//!
//! - Coding: baseline (`SOF0`), extended sequential (`SOF1`) and
//!   progressive (`SOF2`: DC first and refinement, AC first and refinement,
//!   end-of-band runs) Huffman DCT at 8-bit precision; restart intervals
//!   (`DRI`, `RST0..RST7`), stuffed zeros and fill bytes; 8-bit and 16-bit
//!   quantisation tables; `APPn` and `COM` skipped (`APP14` and `APP0`
//!   read for the colour rules); `DNL` only where it repeats the height.
//! - Colour: one component is grey (`Y, Y, Y`); three are YCbCr, or RGB by
//!   `stb_image`'s rule; four are CMYK (Adobe transform 0) or YCCK
//!   (transform 2) multiplied out by the key, or YCbCr with the fourth
//!   ignored. Sampling factors 1..=4 that divide the largest, at most 10
//!   blocks in an interleaved MCU.
//! - Refused, each with its own [`JpegError`]: arithmetic coding,
//!   lossless and hierarchical frames, any precision but 8, a height left to
//!   `DNL`, edges past [`JPEG_EDGE_MAX`] or pixels past [`JPEG_PIXELS_MAX`],
//!   more than [`JPEG_SCANS_MAX`] scans, oversubscribed or missing Huffman
//!   tables, missing quantisation tables, repeated component ids, a
//!   sequential component in two scans, a component no scan carries, bad
//!   spectral or approximation bounds, an undecodable code, a DC sum past
//!   16 bits, a missing restart marker, and input that ends before `EOI`.
//!   Where `stb_image` decodes zero bits past the end of a scan's data,
//!   this decoder refuses.
//! - Bounded: every table index is masked or checked, every sum fits its
//!   type (the IDCT wraps as the C does), the planes are sized from the
//!   checked frame, and the work is at most one pass a component for the
//!   sequential modes and [`JPEG_SCANS_MAX`] passes for progressive.
#![forbid(unsafe_code)]
#![allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::integer_division,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines,
    reason = "table indexes are masked to the table's length or bounded by the checked frame \
              geometry, and the integer kernels are stb_image's, sums sized to their types"
)]

use core::fmt;
use core::num::Wrapping;

/// Largest input read: the server's request body bound.
pub const JPEG_BYTES_MAX: usize = super::serve::BODY_BYTES_MAX;

/// Largest width or height decoded.
pub const JPEG_EDGE_MAX: u32 = 4096; // the vision input's largest edge, in pixels

/// Most pixels decoded (`JPEG_EDGE_MAX` squared).
pub const JPEG_PIXELS_MAX: u64 = 1 << 24;

/// Most scans (`SOS` segments) one image may hold.
pub const JPEG_SCANS_MAX: usize = 64;

/// A decoded image: `width * height` pixels, row-major, three bytes each
/// (red, green, blue).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JpegImage {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// `width * height * 3` bytes.
    pub rgb: Vec<u8>,
}

/// Why an input was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JpegError {
    /// The input is empty.
    Empty,
    /// The input is longer than [`JPEG_BYTES_MAX`].
    TooManyBytes {
        /// The input's length.
        len: usize,
    },
    /// The input does not start with `SOI` (`FF D8`).
    NoSoi,
    /// The input ends inside a segment or before `EOI`, or a scan's data
    /// ends before its last block.
    Truncated,
    /// A byte other than `FF` where a marker must stand.
    ExpectedMarker,
    /// A marker that has no place where it stands.
    UnexpectedMarker(u8),
    /// Arithmetic coding (`SOF9..SOF15`, `DAC`).
    Arithmetic(u8),
    /// A lossless frame (`SOF3`).
    Lossless(u8),
    /// A hierarchical frame (`SOF5..SOF7`, `DHP`, `EXP`).
    Hierarchical(u8),
    /// A sample precision other than 8 bits.
    Precision(u8),
    /// No frame header before the scans or the end.
    NoFrame,
    /// A second frame header.
    SecondFrame,
    /// A malformed frame header (length or component count).
    BadFrame,
    /// A height of 0, left to a `DNL` segment.
    DelayedHeight,
    /// A width of 0.
    ZeroWidth,
    /// An edge past [`JPEG_EDGE_MAX`] or pixels past [`JPEG_PIXELS_MAX`].
    Oversized {
        /// The frame's width.
        width: u32,
        /// The frame's height.
        height: u32,
    },
    /// A sampling factor outside 1..=4 or not dividing the largest, or an
    /// interleaved MCU of more than 10 blocks.
    BadSampling,
    /// Two components with the same id.
    DuplicateComponent(u8),
    /// A malformed `DQT` segment.
    BadQuantTable,
    /// A component's quantisation table was never defined.
    MissingQuantTable(u8),
    /// A malformed `DHT` segment (an oversubscribed code among them).
    BadHuffmanTable,
    /// A scan's Huffman table was never defined.
    MissingHuffmanTable,
    /// A malformed `DRI` segment.
    BadRestartInterval,
    /// A malformed `SOS` header (length, components, table ids).
    BadScan,
    /// Spectral selection or successive approximation out of bounds.
    BadProgression,
    /// More than [`JPEG_SCANS_MAX`] scans, or a sequential component in two.
    TooManyScans,
    /// A bit pattern no Huffman code decodes.
    BadHuffmanCode,
    /// A DC sum or a dequantised DC that leaves its type.
    BadCoefficient,
    /// The entropy-coded data lacks a restart marker it owes.
    MissingRestart,
    /// A `DNL` segment that is malformed or disagrees with the frame.
    BadDnl,
    /// A component no scan carries.
    MissingScan,
    /// An `APPn` or `COM` segment shorter than its own length field.
    BadSegment,
    /// Host memory allocation for the frame's planes failed.
    OutOfMemory,
}

impl fmt::Display for JpegError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => f.write_str("JPEG: the input is empty"),
            Self::TooManyBytes { len } => {
                write!(f, "JPEG: {len} bytes, past the {JPEG_BYTES_MAX}-byte bound")
            }
            Self::NoSoi => f.write_str("JPEG: no start-of-image marker"),
            Self::Truncated => f.write_str("JPEG: the input or a scan's data ends early"),
            Self::ExpectedMarker => f.write_str("JPEG: a marker was expected"),
            Self::UnexpectedMarker(m) => write!(f, "JPEG: marker FF{m:02X} where none may stand"),
            Self::Arithmetic(m) => write!(f, "JPEG: arithmetic coding (FF{m:02X}) is not decoded"),
            Self::Lossless(m) => write!(f, "JPEG: a lossless frame (FF{m:02X}) is not decoded"),
            Self::Hierarchical(m) => {
                write!(f, "JPEG: a hierarchical frame (FF{m:02X}) is not decoded")
            }
            Self::Precision(p) => write!(f, "JPEG: {p}-bit samples (only 8-bit are decoded)"),
            Self::NoFrame => f.write_str("JPEG: no frame header"),
            Self::SecondFrame => f.write_str("JPEG: a second frame header"),
            Self::BadFrame => f.write_str("JPEG: a malformed frame header"),
            Self::DelayedHeight => f.write_str("JPEG: a height left to a DNL segment"),
            Self::ZeroWidth => f.write_str("JPEG: a width of 0"),
            Self::Oversized { width, height } => write!(
                f,
                "JPEG: {width}x{height} is past the {JPEG_EDGE_MAX}-pixel edge or \
                 {JPEG_PIXELS_MAX}-pixel bound"
            ),
            Self::BadSampling => f.write_str("JPEG: unsupported sampling factors"),
            Self::DuplicateComponent(id) => write!(f, "JPEG: component id {id} is repeated"),
            Self::BadQuantTable => f.write_str("JPEG: a malformed quantisation table"),
            Self::MissingQuantTable(t) => write!(f, "JPEG: quantisation table {t} is undefined"),
            Self::BadHuffmanTable => f.write_str("JPEG: a malformed Huffman table"),
            Self::MissingHuffmanTable => f.write_str("JPEG: a scan's Huffman table is undefined"),
            Self::BadRestartInterval => f.write_str("JPEG: a malformed restart interval"),
            Self::BadScan => f.write_str("JPEG: a malformed scan header"),
            Self::BadProgression => f.write_str("JPEG: bad spectral or approximation bounds"),
            Self::TooManyScans => f.write_str("JPEG: too many scans"),
            Self::BadHuffmanCode => f.write_str("JPEG: an undecodable Huffman code"),
            Self::BadCoefficient => f.write_str("JPEG: a DC coefficient out of range"),
            Self::MissingRestart => f.write_str("JPEG: a restart marker is missing"),
            Self::BadDnl => f.write_str("JPEG: a malformed or disagreeing DNL segment"),
            Self::MissingScan => f.write_str("JPEG: a component no scan carries"),
            Self::BadSegment => f.write_str("JPEG: a malformed APP or COM segment"),
            Self::OutOfMemory => f.write_str("JPEG: out of memory allocating frame buffers"),
        }
    }
}

impl std::error::Error for JpegError {}

fn alloc_zeroed<T: Copy>(len: usize, zero: T) -> Result<Vec<T>, JpegError> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| JpegError::OutOfMemory)?;
    v.resize(len, zero);
    Ok(v)
}

/// Decodes a JPEG to row-major RGB, the bytes `stb_image` gives for it.
///
/// # Errors
///
/// A [`JpegError`] for anything outside the subset in the module docs, and
/// for any malformed, truncated or oversized input.
pub fn decode_jpeg(bytes: &[u8]) -> Result<JpegImage, JpegError> {
    if bytes.is_empty() {
        return Err(JpegError::Empty);
    }
    if bytes.len() > JPEG_BYTES_MAX {
        return Err(JpegError::TooManyBytes { len: bytes.len() });
    }
    let mut decoder = Decoder::new(bytes);
    decoder.decode()?;
    decoder.convert()
}

/// `stb_image`'s "no marker" value (`FF` is never one).
const MARKER_NONE: u8 = 0xff;

/// Reader of the Huffman lookup table.
const FAST_BITS: u32 = 9;
const FAST_LEN: usize = 1 << FAST_BITS;
const FAST_MASK: u32 = (1 << FAST_BITS) - 1;
const FAST_NONE: u16 = u16::MAX;

/// Zigzag position to row-major position, with 15 extra entries so a run
/// past the band's end lands on the last coefficient, as in `stb_image`.
const DEZIGZAG: [u8; 79] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63,
    63, 63, 63, 63, 63,
];

/// `(1 << n) - 1`.
const BMASK: [u32; 17] = [
    0, 1, 3, 7, 15, 31, 63, 127, 255, 511, 1023, 2047, 4095, 8191, 16383, 32767, 65535,
];

/// `(-1 << n) + 1`.
const JBIAS: [i32; 16] = [
    0, -1, -3, -7, -15, -31, -63, -127, -255, -511, -1023, -2047, -4095, -8191, -16383, -32767,
];

/// A Huffman table as `stb_image` builds it, with its fast AC table.
struct Huffman {
    fast: [u16; FAST_LEN],
    code: [u16; 256],
    values: [u8; 256],
    size: [u8; 257],
    maxcode: [u32; 18],
    delta: [i32; 17],
    fast_ac: [i16; FAST_LEN],
    /// The two lookup tables are built at the first scan that uses the
    /// table, so a stream of redefinitions costs no more than its bytes.
    ready: bool,
}

impl Huffman {
    fn empty() -> Box<Self> {
        Box::new(Self {
            fast: [FAST_NONE; FAST_LEN],
            code: [0; 256],
            values: [0; 256],
            size: [0; 257],
            maxcode: [0; 18],
            delta: [0; 17],
            fast_ac: [0; FAST_LEN],
            ready: false,
        })
    }

    /// Rebuilds the code sizes, codes and decode limits in place from the 16
    /// counts, returning `false` for an oversubscribed code.
    fn fill(&mut self, counts: &[u8; 16], values: &[u8]) -> bool {
        self.ready = false;
        // The caller bounds the count total by 256, so `k` stays below 257.
        let mut k = 0usize;
        for (i, &count) in counts.iter().enumerate() {
            for _ in 0..count {
                self.size[k] = (i + 1) as u8;
                k += 1;
            }
        }
        self.size[k] = 0;
        self.values[..values.len()].copy_from_slice(values);
        let mut code = 0u32;
        k = 0;
        for j in 1..=16u32 {
            self.delta[j as usize] = k as i32 - code as i32;
            if u32::from(self.size[k]) == j {
                while u32::from(self.size[k]) == j {
                    self.code[k] = code as u16;
                    k += 1;
                    code += 1;
                }
                if code > 1 << j {
                    return false;
                }
            }
            self.maxcode[j as usize] = code << (16 - j);
            code <<= 1;
        }
        self.maxcode[17] = u32::MAX;
        true
    }

    /// The 9-bit lookup and the fast AC table (run, size and value at once).
    fn make_ready(&mut self) {
        if self.ready {
            return;
        }
        self.fast = [FAST_NONE; FAST_LEN];
        let total = self.size.iter().position(|&s| s == 0).unwrap_or(256);
        for i in 0..total {
            let s = u32::from(self.size[i]);
            if s <= FAST_BITS {
                let c = (usize::from(self.code[i])) << (FAST_BITS - s);
                let m = 1usize << (FAST_BITS - s);
                for j in 0..m {
                    self.fast[(c + j) & (FAST_LEN - 1)] = i as u16;
                }
            }
        }
        for i in 0..FAST_LEN {
            let fast = self.fast[i];
            self.fast_ac[i] = 0;
            if fast != FAST_NONE {
                let rs = i32::from(self.values[usize::from(fast)]);
                let run = (rs >> 4) & 15;
                let magbits = rs & 15;
                let len = i32::from(self.size[usize::from(fast)]);
                if magbits != 0 && len + magbits <= FAST_BITS as i32 {
                    let mut k =
                        (((i as i32) << len) & FAST_MASK as i32) >> (FAST_BITS as i32 - magbits);
                    let m = 1 << (magbits - 1);
                    if k < m {
                        k = k - (1 << magbits) + 1;
                    }
                    if (-128..=127).contains(&k) {
                        self.fast_ac[i] = (k * 256 + run * 16 + len + magbits) as i16;
                    }
                }
            }
        }
        self.ready = true;
    }
}

/// The byte reader and `stb_image`'s 32-bit entropy bit buffer.
struct Reader<'a> {
    src: &'a [u8],
    pos: usize,
    code_buffer: u32,
    code_bits: u32,
    /// A marker met while filling the bit buffer.
    marker: u8,
    /// Set once that marker is met: the buffer then fills with zeros.
    nomore: bool,
    /// How many of the buffered bits are those zeros. `stb_image` decodes
    /// them as data; here taking one is a truncated scan.
    zero_bits: u32,
    eob_run: i32,
}

impl<'a> Reader<'a> {
    fn get8(&mut self) -> Result<u8, JpegError> {
        let byte = *self.src.get(self.pos).ok_or(JpegError::Truncated)?;
        self.pos += 1;
        Ok(byte)
    }

    fn get16(&mut self) -> Result<u16, JpegError> {
        let hi = self.get8()?;
        let lo = self.get8()?;
        Ok(u16::from_be_bytes([hi, lo]))
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], JpegError> {
        let end = self.pos.checked_add(n).ok_or(JpegError::Truncated)?;
        let slice = self.src.get(self.pos..end).ok_or(JpegError::Truncated)?;
        self.pos = end;
        Ok(slice)
    }

    fn at_eof(&self) -> bool {
        self.pos >= self.src.len()
    }

    /// The pending marker, else the next one (`FF` fill bytes skipped), else
    /// [`MARKER_NONE`] when the next byte is not `FF`.
    fn get_marker(&mut self) -> Result<u8, JpegError> {
        if self.marker != MARKER_NONE {
            let x = self.marker;
            self.marker = MARKER_NONE;
            return Ok(x);
        }
        let mut x = self.get8()?;
        if x != 0xff {
            return Ok(MARKER_NONE);
        }
        while x == 0xff {
            x = self.get8()?;
        }
        Ok(x)
    }

    /// Junk after a scan: the next real marker, or none at the end.
    fn skip_junk(&mut self) -> u8 {
        while let Some(&first) = self.src.get(self.pos) {
            self.pos += 1;
            let mut x = first;
            while x == 0xff {
                let Some(&next) = self.src.get(self.pos) else {
                    return MARKER_NONE;
                };
                self.pos += 1;
                x = next;
                if x != 0x00 && x != 0xff {
                    return x;
                }
            }
        }
        MARKER_NONE
    }

    fn reset(&mut self) {
        self.code_bits = 0;
        self.code_buffer = 0;
        self.nomore = false;
        self.zero_bits = 0;
        self.marker = MARKER_NONE;
        self.eob_run = 0;
    }

    /// `stb_image`'s buffer fill: to more than 24 bits, unstuffing `FF 00`;
    /// a marker stops the reads and zeros follow it. The input running out
    /// before any marker is a truncated input.
    fn grow(&mut self) -> Result<(), JpegError> {
        loop {
            let b = if self.nomore { 0 } else { self.get8()? };
            if b == 0xff {
                let mut c = self.get8()?;
                while c == 0xff {
                    c = self.get8()?;
                }
                if c != 0 {
                    self.marker = c;
                    self.nomore = true;
                    return Ok(());
                }
            }
            self.code_buffer |= u32::from(b) << (24 - self.code_bits);
            self.code_bits += 8;
            if self.nomore {
                self.zero_bits += 8;
            }
            if self.code_bits > 24 {
                return Ok(());
            }
        }
    }

    fn huff_decode(&mut self, h: &Huffman) -> Result<u8, JpegError> {
        if self.code_bits < 16 {
            self.grow()?;
        }
        let c = (self.code_buffer >> (32 - FAST_BITS)) & FAST_MASK;
        let k = h.fast[c as usize];
        if k != FAST_NONE {
            let s = u32::from(h.size[usize::from(k)]);
            if s > self.code_bits {
                return Err(JpegError::BadHuffmanCode);
            }
            self.check_real(s)?;
            self.code_buffer <<= s;
            self.code_bits -= s;
            return Ok(h.values[usize::from(k)]);
        }
        let top = self.code_buffer >> 16;
        let mut k = FAST_BITS as usize + 1;
        while top >= h.maxcode[k] {
            k += 1;
        }
        if k == 17 || k as u32 > self.code_bits {
            return Err(JpegError::BadHuffmanCode);
        }
        let c = ((self.code_buffer >> (32 - k)) & BMASK[k]) as i32 + h.delta[k];
        let c = usize::try_from(c).map_err(|_| JpegError::BadHuffmanCode)?;
        let value = *h.values.get(c).ok_or(JpegError::BadHuffmanCode)?;
        self.check_real(k as u32)?;
        self.code_bits -= k as u32;
        self.code_buffer <<= k;
        Ok(value)
    }

    /// Refuses taking `n` bits that are not all the scan's own.
    fn check_real(&self, n: u32) -> Result<(), JpegError> {
        if n > self.code_bits - self.zero_bits {
            return Err(JpegError::Truncated);
        }
        Ok(())
    }

    /// `n` (at most 15) more bits, refused when the scan holds fewer.
    fn need(&mut self, n: u32) -> Result<(), JpegError> {
        if self.code_bits < n {
            self.grow()?;
        }
        self.check_real(n)
    }

    /// JPEG's `receive` and `extend` in one, `n` in 1..=15.
    fn extend_receive(&mut self, n: u32) -> Result<i32, JpegError> {
        self.need(n)?;
        let sgn = (self.code_buffer >> 31) as i32;
        let k = self.code_buffer.rotate_left(n);
        let mask = BMASK[n as usize];
        self.code_buffer = k & !mask;
        self.code_bits -= n;
        Ok((k & mask) as i32 + (JBIAS[n as usize] & (sgn - 1)))
    }

    fn get_bits(&mut self, n: u32) -> Result<i32, JpegError> {
        self.need(n)?;
        let k = self.code_buffer.rotate_left(n);
        let mask = BMASK[n as usize];
        self.code_buffer = k & !mask;
        self.code_bits -= n;
        Ok((k & mask) as i32)
    }

    fn get_bit(&mut self) -> Result<bool, JpegError> {
        self.need(1)?;
        let k = self.code_buffer;
        self.code_buffer <<= 1;
        self.code_bits -= 1;
        Ok(k & 0x8000_0000 != 0)
    }
}

/// `stb_image`'s product check: `a * b` fits an `i16`.
fn fits_i16(a: i32, b: i32) -> bool {
    i16::try_from(i64::from(a) * i64::from(b)).is_ok()
}

/// One frame component, its plane and (progressive) its coefficients.
struct Component {
    id: u8,
    h: usize,
    v: usize,
    tq: usize,
    hd: usize,
    ha: usize,
    dc_pred: i32,
    /// Samples across and down this component covers.
    x: usize,
    y: usize,
    /// The plane's stride and rows (whole MCUs).
    w2: usize,
    h2: usize,
    samples: usize,
    data: Vec<u8>,
    coeff: Vec<i16>,
    /// Bitset (one bit per 8x8 block) marking blocks with any nonzero AC
    /// coefficient so progressive AC refinement `eob_run` skips zero blocks.
    ac_nonzero: Vec<u8>,
    /// Progressive Annex G state per zigzag coefficient: `u8::MAX` until
    /// first scan, then the last scan's `Al` (successive refinement must step
    /// down by 1).
    prog_al: [u8; 64],
    coeff_w: usize,
    scanned: bool,
}

/// A scan's spectral band and approximation bits.
#[derive(Clone, Copy)]
struct Band {
    start: usize,
    end: usize,
    high: u32,
    low: u32,
}

struct Decoder<'a> {
    bits: Reader<'a>,
    huff_dc: [Option<Box<Huffman>>; 4],
    huff_ac: [Option<Box<Huffman>>; 4],
    dequant: [[u16; 64]; 4],
    dequant_set: [bool; 4],
    comps: Vec<Component>,
    framed: bool,
    width: usize,
    height: usize,
    h_max: usize,
    v_max: usize,
    mcu_x: usize,
    mcu_y: usize,
    progressive: bool,
    band: Band,
    order: Vec<usize>,
    restart_interval: u16,
    todo: i64,
    scans: usize,
    jfif: bool,
    app14_transform: i32,
    rgb_ids: usize,
}

const fn is_rst(m: u8) -> bool {
    matches!(m, 0xd0..=0xd7)
}

impl<'a> Decoder<'a> {
    fn new(src: &'a [u8]) -> Self {
        Self {
            bits: Reader {
                src,
                pos: 0,
                code_buffer: 0,
                code_bits: 0,
                marker: MARKER_NONE,
                nomore: false,
                zero_bits: 0,
                eob_run: 0,
            },
            huff_dc: [None, None, None, None],
            huff_ac: [None, None, None, None],
            dequant: [[0; 64]; 4],
            dequant_set: [false; 4],
            comps: Vec::new(),
            framed: false,
            width: 0,
            height: 0,
            h_max: 1,
            v_max: 1,
            mcu_x: 0,
            mcu_y: 0,
            progressive: false,
            band: Band {
                start: 0,
                end: 63,
                high: 0,
                low: 0,
            },
            order: Vec::new(),
            restart_interval: 0,
            todo: 0,
            scans: 0,
            jfif: false,
            app14_transform: -1,
            rgb_ids: 0,
        }
    }

    /// `stbi__decode_jpeg_image`: the header, then scans and table segments
    /// to `EOI`.
    fn decode(&mut self) -> Result<(), JpegError> {
        if self.bits.get_marker()? != 0xd8 {
            return Err(JpegError::NoSoi);
        }
        let mut m = self.bits.get_marker()?;
        while !matches!(m, 0xc0..=0xc2) {
            self.process_marker(m)?;
            m = self.bits.get_marker()?;
            while m == MARKER_NONE {
                if self.bits.at_eof() {
                    return Err(JpegError::NoFrame);
                }
                m = self.bits.get_marker()?;
            }
        }
        self.progressive = m == 0xc2;
        self.process_frame_header()?;
        m = self.bits.get_marker()?;
        while m != 0xd9 {
            if m == 0xda {
                self.process_scan_header()?;
                self.parse_entropy_coded_data()?;
                if self.bits.marker == MARKER_NONE {
                    self.bits.marker = self.bits.skip_junk();
                }
                m = self.bits.get_marker()?;
                if is_rst(m) {
                    m = self.bits.get_marker()?;
                }
            } else if m == 0xdc {
                let len = self.bits.get16()?;
                let lines = self.bits.get16()?;
                if len != 4 || usize::from(lines) != self.height {
                    return Err(JpegError::BadDnl);
                }
                m = self.bits.get_marker()?;
            } else {
                self.process_marker(m)?;
                m = self.bits.get_marker()?;
            }
        }
        if self.comps.iter().any(|c| !c.scanned) {
            return Err(JpegError::MissingScan);
        }
        if self.progressive && self.comps.iter().any(|c| c.prog_al[0] == u8::MAX) {
            return Err(JpegError::MissingScan);
        }
        if self.progressive {
            self.finish()?;
        }
        Ok(())
    }

    /// The table, interval, application and comment segments; every other
    /// marker is refused with its kind.
    fn process_marker(&mut self, m: u8) -> Result<(), JpegError> {
        match m {
            MARKER_NONE => Err(JpegError::ExpectedMarker),
            0xdd => {
                if self.bits.get16()? != 4 {
                    return Err(JpegError::BadRestartInterval);
                }
                self.restart_interval = self.bits.get16()?;
                Ok(())
            }
            0xdb => self.process_dqt(),
            0xc4 => self.process_dht(),
            0xe0..=0xef | 0xfe => self.process_app(m),
            0xc0..=0xc2 => Err(JpegError::SecondFrame),
            0xc3 => Err(JpegError::Lossless(m)),
            0xc5..=0xc7 | 0xde | 0xdf => Err(JpegError::Hierarchical(m)),
            0xc9..=0xcf => Err(JpegError::Arithmetic(m)),
            0xda | 0xd9 if !self.framed => Err(JpegError::NoFrame),
            _ => Err(JpegError::UnexpectedMarker(m)),
        }
    }

    fn segment(&mut self, short: JpegError) -> Result<&'a [u8], JpegError> {
        let len = usize::from(self.bits.get16()?);
        let body = len.checked_sub(2).ok_or(short)?;
        self.bits.take(body)
    }

    fn process_dqt(&mut self) -> Result<(), JpegError> {
        let mut body = self.segment(JpegError::BadQuantTable)?;
        while let Some((&pq, rest)) = body.split_first() {
            let precision = pq >> 4;
            let t = usize::from(pq & 15);
            if precision > 1 || t > 3 {
                return Err(JpegError::BadQuantTable);
            }
            let size = if precision == 1 { 128 } else { 64 };
            if rest.len() < size {
                return Err(JpegError::BadQuantTable);
            }
            let (table, rest) = rest.split_at(size);
            for (i, &zig) in DEZIGZAG.iter().take(64).enumerate() {
                self.dequant[t][usize::from(zig)] = if precision == 1 {
                    u16::from_be_bytes([table[2 * i], table[2 * i + 1]])
                } else {
                    u16::from(table[i])
                };
            }
            self.dequant_set[t] = true;
            body = rest;
        }
        Ok(())
    }

    fn process_dht(&mut self) -> Result<(), JpegError> {
        let mut body = self.segment(JpegError::BadHuffmanTable)?;
        while let Some((&tcth, rest)) = body.split_first() {
            let class = tcth >> 4;
            let th = usize::from(tcth & 15);
            if class > 1 || th > 3 || rest.len() < 16 {
                return Err(JpegError::BadHuffmanTable);
            }
            let (counts, rest) = rest.split_at(16);
            let mut sizes = [0u8; 16];
            sizes.copy_from_slice(counts);
            let n: usize = sizes.iter().map(|&c| usize::from(c)).sum();
            if n > 256 || rest.len() < n {
                return Err(JpegError::BadHuffmanTable);
            }
            let (values, rest) = rest.split_at(n);
            let slot = if class == 0 {
                &mut self.huff_dc[th]
            } else {
                &mut self.huff_ac[th]
            };
            let table = slot.get_or_insert_with(Huffman::empty);
            if !table.fill(&sizes, values) {
                return Err(JpegError::BadHuffmanTable);
            }
            body = rest;
        }
        Ok(())
    }

    /// `APPn` and `COM`: `JFIF` in `APP0` and Adobe's transform in `APP14`
    /// are noted, as `stb_image` notes them; the rest is skipped.
    fn process_app(&mut self, m: u8) -> Result<(), JpegError> {
        let body = self.segment(JpegError::BadSegment)?;
        if m == 0xe0 && body.len() >= 5 && body[..5] == *b"JFIF\0" {
            self.jfif = true;
        } else if m == 0xee && body.len() >= 12 && body[..6] == *b"Adobe\0" {
            self.app14_transform = i32::from(body[11]);
        }
        Ok(())
    }

    fn process_frame_header(&mut self) -> Result<(), JpegError> {
        let len = self.bits.get16()?;
        if len < 11 {
            return Err(JpegError::BadFrame);
        }
        let precision = self.bits.get8()?;
        if precision != 8 {
            return Err(JpegError::Precision(precision));
        }
        let height = self.bits.get16()?;
        if height == 0 {
            return Err(JpegError::DelayedHeight);
        }
        let width = self.bits.get16()?;
        if width == 0 {
            return Err(JpegError::ZeroWidth);
        }
        let (w32, h32) = (u32::from(width), u32::from(height));
        if w32 > JPEG_EDGE_MAX
            || h32 > JPEG_EDGE_MAX
            || u64::from(w32) * u64::from(h32) > JPEG_PIXELS_MAX
        {
            return Err(JpegError::Oversized {
                width: w32,
                height: h32,
            });
        }
        let count = self.bits.get8()?;
        if !matches!(count, 1 | 3 | 4) {
            return Err(JpegError::BadFrame);
        }
        if usize::from(len) != 8 + 3 * usize::from(count) {
            return Err(JpegError::BadFrame);
        }
        self.width = usize::from(width);
        self.height = usize::from(height);
        for i in 0..usize::from(count) {
            let id = self.bits.get8()?;
            if self.comps.iter().any(|c| c.id == id) {
                return Err(JpegError::DuplicateComponent(id));
            }
            if count == 3 && Some(&id) == b"RGB".get(i) {
                self.rgb_ids += 1;
            }
            let hv = self.bits.get8()?;
            let (h, v) = (usize::from(hv >> 4), usize::from(hv & 15));
            if !(1..=4).contains(&h) || !(1..=4).contains(&v) {
                return Err(JpegError::BadSampling);
            }
            let tq = self.bits.get8()?;
            if tq > 3 {
                return Err(JpegError::BadFrame);
            }
            self.comps.push(Component {
                id,
                h,
                v,
                tq: usize::from(tq),
                hd: 0,
                ha: 0,
                dc_pred: 0,
                x: 0,
                y: 0,
                w2: 0,
                h2: 0,
                samples: 0,
                data: Vec::new(),
                coeff: Vec::new(),
                ac_nonzero: Vec::new(),
                prog_al: [u8::MAX; 64],
                coeff_w: 0,
                scanned: false,
            });
        }
        self.h_max = self.comps.iter().map(|c| c.h).max().unwrap_or(1);
        self.v_max = self.comps.iter().map(|c| c.v).max().unwrap_or(1);
        if self
            .comps
            .iter()
            .any(|c| !self.h_max.is_multiple_of(c.h) || !self.v_max.is_multiple_of(c.v))
        {
            return Err(JpegError::BadSampling);
        }
        // At most 4096 + 31 samples a side, so no product below overflows.
        self.mcu_x = self.width.div_ceil(self.h_max * 8);
        self.mcu_y = self.height.div_ceil(self.v_max * 8);
        for c in &mut self.comps {
            c.x = (self.width * c.h).div_ceil(self.h_max);
            c.y = (self.height * c.v).div_ceil(self.v_max);
            c.w2 = self.mcu_x * c.h * 8;
            c.h2 = self.mcu_y * c.v * 8;
            c.samples = c.w2.checked_mul(c.h2).ok_or(JpegError::BadFrame)?;
            if self.progressive {
                c.coeff_w = c.w2 / 8;
            }
        }
        self.framed = true;
        Ok(())
    }

    fn process_scan_header(&mut self) -> Result<(), JpegError> {
        self.scans += 1;
        if self.scans > JPEG_SCANS_MAX {
            return Err(JpegError::TooManyScans);
        }
        let len = self.bits.get16()?;
        let n = usize::from(self.bits.get8()?);
        if n == 0 || n > 4 || n > self.comps.len() || usize::from(len) != 6 + 2 * n {
            return Err(JpegError::BadScan);
        }
        self.order.clear();
        for _ in 0..n {
            let id = self.bits.get8()?;
            let q = self.bits.get8()?;
            let which = self
                .comps
                .iter()
                .position(|c| c.id == id)
                .ok_or(JpegError::BadScan)?;
            if self.order.contains(&which) {
                return Err(JpegError::BadScan);
            }
            let (hd, ha) = (usize::from(q >> 4), usize::from(q & 15));
            if hd > 3 || ha > 3 {
                return Err(JpegError::BadScan);
            }
            let c = &mut self.comps[which];
            c.hd = hd;
            c.ha = ha;
            self.order.push(which);
        }
        let start = usize::from(self.bits.get8()?);
        let end = usize::from(self.bits.get8()?);
        let a = self.bits.get8()?;
        let (high, low) = (u32::from(a >> 4), u32::from(a & 15));
        if self.progressive {
            if start > 63 || end > 63 || start > end || high > 13 || low > 13 {
                return Err(JpegError::BadProgression);
            }
            if (start == 0 && end != 0) || (start != 0 && n != 1) {
                return Err(JpegError::BadProgression);
            }
            if high > 0 && low + 1 != high {
                return Err(JpegError::BadProgression);
            }
            for &i in &self.order {
                let c = &self.comps[i];
                for k in start..=end {
                    let prev = c.prog_al[k];
                    if high == 0 {
                        if prev != u8::MAX {
                            return Err(JpegError::BadProgression);
                        }
                    } else if u32::from(prev) != high {
                        return Err(JpegError::BadProgression);
                    }
                }
            }
            self.band = Band {
                start,
                end,
                high,
                low,
            };
        } else {
            if start != 0 || high != 0 || low != 0 {
                return Err(JpegError::BadScan);
            }
            self.band = Band {
                start: 0,
                end: 63,
                high: 0,
                low: 0,
            };
        }
        if n > 1
            && self
                .order
                .iter()
                .map(|&i| self.comps[i].h * self.comps[i].v)
                .sum::<usize>()
                > 10
        {
            return Err(JpegError::BadSampling);
        }
        for &i in &self.order {
            let c = &self.comps[i];
            if !self.progressive {
                if c.scanned {
                    return Err(JpegError::TooManyScans);
                }
                if !self.dequant_set[c.tq] {
                    return Err(JpegError::MissingQuantTable(c.tq as u8));
                }
            }
            let needs_dc = !self.progressive || (start == 0 && high == 0);
            let needs_ac = !self.progressive || start != 0;
            if needs_dc && self.huff_dc[c.hd].is_none() {
                return Err(JpegError::MissingHuffmanTable);
            }
            if needs_ac && self.huff_ac[c.ha].is_none() {
                return Err(JpegError::MissingHuffmanTable);
            }
        }
        // Gate plane allocation on the mathematical minimum entropy bytes still
        // needed: >= 2 bits/block for sequential scans, >= 1 bit/block for
        // progressive DC scans (including any component still awaiting DC).
        let remaining = self.bits.src.len().saturating_sub(self.bits.pos);
        let scan_blocks = if n == 1 {
            let c = &self.comps[self.order[0]];
            c.x.div_ceil(8) * c.y.div_ceil(8)
        } else {
            self.mcu_x
                * self.mcu_y
                * self
                    .order
                    .iter()
                    .map(|&i| self.comps[i].h * self.comps[i].v)
                    .sum::<usize>()
        };
        let min_bytes = if self.progressive {
            let uncoded_dc: usize = self
                .comps
                .iter()
                .filter(|c| c.prog_al[0] == u8::MAX)
                .map(|c| c.x.div_ceil(8) * c.y.div_ceil(8))
                .sum();
            let needed_bits = if start == 0 {
                scan_blocks.max(uncoded_dc)
            } else {
                uncoded_dc
            };
            needed_bits / 8
        } else {
            (scan_blocks * 2) / 8
        };
        if remaining < min_bytes.max(1) {
            return Err(JpegError::Truncated);
        }
        for &i in &self.order {
            let c = &mut self.comps[i];
            c.scanned = true;
            if self.progressive {
                for k in start..=end {
                    c.prog_al[k] = low as u8;
                }
                if c.coeff.is_empty() {
                    c.coeff = alloc_zeroed(c.samples, 0i16)?;
                    c.ac_nonzero = alloc_zeroed((c.samples / 64).div_ceil(8), 0u8)?;
                }
            } else if c.data.is_empty() {
                c.data = alloc_zeroed(c.samples, 0u8)?;
            }
            let needs_dc = !self.progressive || (start == 0 && high == 0);
            let needs_ac = !self.progressive || start != 0;
            if needs_dc && let Some(h) = self.huff_dc[c.hd].as_mut() {
                h.make_ready();
            }
            if needs_ac && let Some(h) = self.huff_ac[c.ha].as_mut() {
                h.make_ready();
            }
        }
        Ok(())
    }

    fn reset(&mut self) {
        self.bits.reset();
        for c in &mut self.comps {
            c.dc_pred = 0;
        }
        self.todo = if self.restart_interval == 0 {
            i64::MAX
        } else {
            i64::from(self.restart_interval)
        };
    }

    /// After one MCU: counts the restart interval down and, at its end,
    /// expects a restart marker unless this was the scan's last MCU.
    /// `Ok(false)` ends the scan.
    fn after_mcu(&mut self, last: bool) -> Result<bool, JpegError> {
        self.todo -= 1;
        if self.todo > 0 {
            return Ok(true);
        }
        if self.bits.code_bits < 24 {
            self.bits.grow()?;
        }
        if !is_rst(self.bits.marker) {
            return if last {
                Ok(false)
            } else {
                Err(JpegError::MissingRestart)
            };
        }
        self.reset();
        Ok(true)
    }

    fn parse_entropy_coded_data(&mut self) -> Result<(), JpegError> {
        self.reset();
        let band = self.band;
        if self.order.len() == 1 {
            // Non-interleaved: one block an MCU, over this component's
            // own samples only.
            let n = self.order[0];
            let w = self.comps[n].x.div_ceil(8);
            let h = self.comps[n].y.div_ceil(8);
            for j in 0..h {
                for i in 0..w {
                    let c = &mut self.comps[n];
                    if self.progressive {
                        let block_idx = i + j * c.coeff_w;
                        let off = 64 * block_idx;
                        let block = &mut c.coeff[off..off + 64];
                        // stb_image skips every block left in the scan once
                        // its reader has met the marker after it, though up
                        // to 32 bits of the scan are still buffered: the last
                        // blocks keep stale coefficients and later scans can
                        // lose step. Every block is decoded here.
                        if band.start == 0 {
                            let dc = self.huff_dc[c.hd].as_deref();
                            decode_block_prog_dc(&mut self.bits, block, dc, &mut c.dc_pred, band)?;
                        } else {
                            let ac = self.huff_ac[c.ha].as_deref();
                            let mask = 1u8 << (block_idx & 7);
                            let mut has_ac = (c.ac_nonzero[block_idx >> 3] & mask) != 0;
                            decode_block_prog_ac(&mut self.bits, block, ac, band, &mut has_ac)?;
                            if has_ac {
                                c.ac_nonzero[block_idx >> 3] |= mask;
                            }
                        }
                    } else {
                        let mut block = [0i16; 64];
                        decode_block(
                            &mut self.bits,
                            &mut block,
                            self.huff_dc[c.hd].as_deref(),
                            self.huff_ac[c.ha].as_deref(),
                            &mut c.dc_pred,
                            &self.dequant[c.tq],
                        )?;
                        idct_block(&mut c.data[c.w2 * j * 8 + i * 8..], c.w2, &block);
                    }
                    if !self.after_mcu(j + 1 == h && i + 1 == w)? {
                        return Ok(());
                    }
                }
            }
            return Ok(());
        }
        for j in 0..self.mcu_y {
            for i in 0..self.mcu_x {
                for k in 0..self.order.len() {
                    let c = &mut self.comps[self.order[k]];
                    for y in 0..c.v {
                        for x in 0..c.h {
                            let x2 = i * c.h + x;
                            let y2 = j * c.v + y;
                            if self.progressive {
                                let off = 64 * (x2 + y2 * c.coeff_w);
                                let block = &mut c.coeff[off..off + 64];
                                let dc = self.huff_dc[c.hd].as_deref();
                                decode_block_prog_dc(
                                    &mut self.bits,
                                    block,
                                    dc,
                                    &mut c.dc_pred,
                                    band,
                                )?;
                            } else {
                                let mut block = [0i16; 64];
                                decode_block(
                                    &mut self.bits,
                                    &mut block,
                                    self.huff_dc[c.hd].as_deref(),
                                    self.huff_ac[c.ha].as_deref(),
                                    &mut c.dc_pred,
                                    &self.dequant[c.tq],
                                )?;
                                idct_block(&mut c.data[c.w2 * y2 * 8 + x2 * 8..], c.w2, &block);
                            }
                        }
                    }
                }
                if !self.after_mcu(j + 1 == self.mcu_y && i + 1 == self.mcu_x)? {
                    return Ok(());
                }
            }
        }
        Ok(())
    }

    /// Progressive: dequantises the coefficients and runs the IDCT, one
    /// component at a time, freeing each coefficient plane once used.
    fn finish(&mut self) -> Result<(), JpegError> {
        for c in &mut self.comps {
            if !self.dequant_set[c.tq] {
                return Err(JpegError::MissingQuantTable(c.tq as u8));
            }
            let q = &self.dequant[c.tq];
            let mut plane = alloc_zeroed(c.w2 * c.h2, 0u8)?;
            for j in 0..c.y.div_ceil(8) {
                for i in 0..c.x.div_ceil(8) {
                    let off = 64 * (i + j * c.coeff_w);
                    let mut block = [0i16; 64];
                    for (d, (&s, &m)) in block.iter_mut().zip(c.coeff[off..off + 64].iter().zip(q))
                    {
                        *d = (i32::from(s) * i32::from(m)) as i16;
                    }
                    idct_block(&mut plane[c.w2 * j * 8 + i * 8..], c.w2, &block);
                }
            }
            c.coeff = Vec::new();
            c.ac_nonzero = Vec::new();
            c.data = plane;
        }
        Ok(())
    }

    /// `load_jpeg_image` with three output components: upsampling and the
    /// colour transform, row by row.
    fn convert(&self) -> Result<JpegImage, JpegError> {
        let (width, height) = (self.width, self.height);
        let out_len = width
            .checked_mul(height)
            .and_then(|p| p.checked_mul(3))
            .ok_or(JpegError::BadFrame)?;
        let mut out = alloc_zeroed(out_len, 0u8)?;
        let mut states: Vec<Resample> = self
            .comps
            .iter()
            .map(|c| {
                let hs = self.h_max / c.h;
                let vs = self.v_max / c.v;
                Resample {
                    hs,
                    vs,
                    ystep: vs >> 1,
                    w_lores: width.div_ceil(hs),
                    ypos: 0,
                    line0: 0,
                    line1: 0,
                    buf: vec![0; width + 3],
                }
            })
            .collect();
        let is_rgb = self.comps.len() == 3
            && (self.rgb_ids == 3 || (self.app14_transform == 0 && !self.jfif));
        for row in out.chunks_exact_mut(width * 3) {
            for (r, c) in states.iter_mut().zip(&self.comps) {
                r.row(c);
            }
            let line = |k: usize| &states[k].buf[..width];
            match self.comps.len() {
                3 if is_rgb => {
                    for (((px, &r), &g), &b) in row
                        .as_chunks_mut::<3>()
                        .0
                        .iter_mut()
                        .zip(line(0))
                        .zip(line(1))
                        .zip(line(2))
                    {
                        *px = [r, g, b];
                    }
                }
                3 => {
                    for (((px, &y), &cb), &cr) in row
                        .as_chunks_mut::<3>()
                        .0
                        .iter_mut()
                        .zip(line(0))
                        .zip(line(1))
                        .zip(line(2))
                    {
                        *px = ycbcr_to_rgb(y, cb, cr);
                    }
                }
                4 => {
                    let pixels = row
                        .as_chunks_mut::<3>()
                        .0
                        .iter_mut()
                        .zip(line(0))
                        .zip(line(1))
                        .zip(line(2))
                        .zip(line(3));
                    for ((((px, &c0), &c1), &c2), &k) in pixels {
                        let rgb = match self.app14_transform {
                            0 => [blinn_8x8(c0, k), blinn_8x8(c1, k), blinn_8x8(c2, k)],
                            2 => {
                                let [r, g, b] = ycbcr_to_rgb(c0, c1, c2);
                                [
                                    blinn_8x8(255 - r, k),
                                    blinn_8x8(255 - g, k),
                                    blinn_8x8(255 - b, k),
                                ]
                            }
                            _ => ycbcr_to_rgb(c0, c1, c2),
                        };
                        *px = rgb;
                    }
                }
                _ => {
                    for (px, &y) in row.as_chunks_mut::<3>().0.iter_mut().zip(line(0)) {
                        *px = [y, y, y];
                    }
                }
            }
        }
        Ok(JpegImage {
            width: width as u32,
            height: height as u32,
            rgb: out,
        })
    }
}

/// One component's upsampler, `stb_image`'s `stbi__resample`: `line0` and
/// `line1` are the plane rows (as offsets) around the output row.
struct Resample {
    hs: usize,
    vs: usize,
    ystep: usize,
    w_lores: usize,
    ypos: usize,
    line0: usize,
    line1: usize,
    buf: Vec<u8>,
}

const fn div4(x: u32) -> u8 {
    (x >> 2) as u8
}

const fn div16(x: u32) -> u8 {
    (x >> 4) as u8
}

impl Resample {
    /// The next output row into `buf`, then the step to the row after.
    fn row(&mut self, c: &Component) {
        let y_bot = self.ystep >= (self.vs >> 1);
        let (near, far) = if y_bot {
            (self.line1, self.line0)
        } else {
            (self.line0, self.line1)
        };
        let near = &c.data[near..near + c.w2];
        let far = &c.data[far..far + c.w2];
        let w = self.w_lores;
        let out = &mut self.buf;
        match (self.hs, self.vs) {
            (1, 1) => out[..w].copy_from_slice(&near[..w]),
            (1, 2) => {
                for ((o, &n), &f) in out.iter_mut().zip(&near[..w]).zip(far) {
                    *o = div4(3 * u32::from(n) + u32::from(f) + 2);
                }
            }
            (2, 1) => resample_h2(out, near, w),
            (2, 2) => resample_hv2(out, near, far, w),
            (hs, _) => {
                for (o, &n) in out.chunks_exact_mut(hs).zip(&near[..w]) {
                    o.fill(n);
                }
            }
        }
        self.ystep += 1;
        if self.ystep >= self.vs {
            self.ystep = 0;
            self.line0 = self.line1;
            self.ypos += 1;
            if self.ypos < c.y {
                self.line1 += c.w2;
            }
        }
    }
}

/// `stbi__resample_row_h_2`: the triangle filter across, `w >= 1`.
fn resample_h2(out: &mut [u8], input: &[u8], w: usize) {
    let at = |i: usize| u32::from(input[i]);
    if w == 1 {
        out[0] = input[0];
        out[1] = input[0];
        return;
    }
    out[0] = input[0];
    out[1] = div4(at(0) * 3 + at(1) + 2);
    for i in 1..w - 1 {
        let n = 3 * at(i) + 2;
        out[i * 2] = div4(n + at(i - 1));
        out[i * 2 + 1] = div4(n + at(i + 1));
    }
    let i = w - 1;
    out[i * 2] = div4(at(w - 2) * 3 + at(w - 1) + 2);
    out[i * 2 + 1] = input[w - 1];
}

/// `stbi__resample_row_hv_2`: the triangle filter across and down.
fn resample_hv2(out: &mut [u8], near: &[u8], far: &[u8], w: usize) {
    let col = |i: usize| 3 * u32::from(near[i]) + u32::from(far[i]);
    if w == 1 {
        let v = div4(col(0) + 2);
        out[0] = v;
        out[1] = v;
        return;
    }
    let mut t1 = col(0);
    out[0] = div4(t1 + 2);
    for i in 1..w {
        let t0 = t1;
        t1 = col(i);
        out[i * 2 - 1] = div16(3 * t0 + t1 + 8);
        out[i * 2] = div16(3 * t1 + t0 + 8);
    }
    out[w * 2 - 1] = div4(t1 + 2);
}

/// `stb_image`'s YCbCr to RGB, 20-bit fixed point (`stbi__float2fixed`),
/// the green's Cb term truncated to 16 bits as its SIMD rows are.
fn ycbcr_to_rgb(y: u8, cb: u8, cr: u8) -> [u8; 3] {
    const CR_R: i32 = 1_470_208;
    const CR_G: i32 = -748_800;
    const CB_G: i32 = -360_960;
    const CB_B: i32 = 1_858_048;
    let y_fixed = (i32::from(y) << 20) + (1 << 19);
    let cr = i32::from(cr) - 128;
    let cb = i32::from(cb) - 128;
    let r = (y_fixed + cr * CR_R) >> 20;
    let g = (y_fixed + cr * CR_G + ((cb * CB_G) & !0xffff)) >> 20;
    let b = (y_fixed + cb * CB_B) >> 20;
    [clamp(r), clamp(g), clamp(b)]
}

/// `stbi__blinn_8x8`: `x * y / 255`, rounded.
fn blinn_8x8(x: u8, y: u8) -> u8 {
    let t = u32::from(x) * u32::from(y) + 128;
    ((t + (t >> 8)) >> 8) as u8
}

fn clamp(x: i32) -> u8 {
    x.clamp(0, 255) as u8
}

/// One sequential block: DC difference, AC run/size codes, dequantised
/// into row-major order (`stbi__jpeg_decode_block`).
fn decode_block(
    bits: &mut Reader<'_>,
    block: &mut [i16; 64],
    dc: Option<&Huffman>,
    ac: Option<&Huffman>,
    dc_pred: &mut i32,
    dequant: &[u16; 64],
) -> Result<(), JpegError> {
    let (Some(hdc), Some(hac)) = (dc, ac) else {
        return Err(JpegError::MissingHuffmanTable);
    };
    if bits.code_bits < 16 {
        bits.grow()?;
    }
    let t = bits.huff_decode(hdc)?;
    if t > 15 {
        return Err(JpegError::BadHuffmanCode);
    }
    *block = [0; 64];
    let diff = if t == 0 {
        0
    } else {
        bits.extend_receive(u32::from(t))?
    };
    let dcv = dc_pred.checked_add(diff).ok_or(JpegError::BadCoefficient)?;
    *dc_pred = dcv;
    let q0 = i32::from(dequant[0]);
    if !fits_i16(dcv, q0) {
        return Err(JpegError::BadCoefficient);
    }
    block[0] = (dcv * q0) as i16;
    let mut k = 1usize;
    loop {
        if bits.code_bits < 16 {
            bits.grow()?;
        }
        let c = (bits.code_buffer >> (32 - FAST_BITS)) & FAST_MASK;
        let r = i32::from(hac.fast_ac[c as usize]);
        if r != 0 {
            k += ((r >> 4) & 15) as usize;
            let s = (r & 15) as u32;
            if s > bits.code_bits {
                return Err(JpegError::BadHuffmanCode);
            }
            bits.check_real(s)?;
            bits.code_buffer <<= s;
            bits.code_bits -= s;
            let zig = usize::from(DEZIGZAG[k]);
            k += 1;
            block[zig] = ((r >> 8) * i32::from(dequant[zig])) as i16;
        } else {
            let rs = bits.huff_decode(hac)?;
            let s = u32::from(rs & 15);
            let r = usize::from(rs >> 4);
            if s == 0 {
                if rs != 0xf0 {
                    break;
                }
                k += 16;
            } else {
                k += r;
                let zig = usize::from(DEZIGZAG[k]);
                k += 1;
                block[zig] = bits
                    .extend_receive(s)?
                    .wrapping_mul(i32::from(dequant[zig])) as i16;
            }
        }
        if k >= 64 {
            break;
        }
    }
    Ok(())
}

/// A progressive DC block: the first scan's difference shifted up by `Al`,
/// or one refinement bit (`stbi__jpeg_decode_block_prog_dc`).
fn decode_block_prog_dc(
    bits: &mut Reader<'_>,
    block: &mut [i16],
    dc: Option<&Huffman>,
    dc_pred: &mut i32,
    band: Band,
) -> Result<(), JpegError> {
    if bits.code_bits < 16 {
        bits.grow()?;
    }
    if band.high == 0 {
        let hdc = dc.ok_or(JpegError::MissingHuffmanTable)?;
        let t = bits.huff_decode(hdc)?;
        if t > 15 {
            return Err(JpegError::BadHuffmanCode);
        }
        let diff = if t == 0 {
            0
        } else {
            bits.extend_receive(u32::from(t))?
        };
        let dcv = dc_pred.checked_add(diff).ok_or(JpegError::BadCoefficient)?;
        *dc_pred = dcv;
        let scale = 1i32 << band.low;
        if !fits_i16(dcv, scale) {
            return Err(JpegError::BadCoefficient);
        }
        block[0] = (dcv * scale) as i16;
    } else if bits.get_bit()? {
        block[0] = block[0].wrapping_add(1 << band.low);
    }
    Ok(())
}

/// Refines one coefficient already nonzero: one correction bit, applied
/// away from zero when the bit is not yet set.
fn refine(bits: &mut Reader<'_>, p: &mut i16, bit: i16) -> Result<(), JpegError> {
    if bits.get_bit()? && (*p & bit) == 0 {
        *p = if *p > 0 {
            p.wrapping_add(bit)
        } else {
            p.wrapping_sub(bit)
        };
    }
    Ok(())
}

/// A progressive AC block over the band `Ss..=Se`: first scans with their
/// end-of-band runs, or refinement scans (`stbi__jpeg_decode_block_prog_ac`).
fn decode_block_prog_ac(
    bits: &mut Reader<'_>,
    block: &mut [i16],
    ac: Option<&Huffman>,
    band: Band,
    has_ac: &mut bool,
) -> Result<(), JpegError> {
    let hac = ac.ok_or(JpegError::MissingHuffmanTable)?;
    if band.high == 0 {
        if bits.eob_run != 0 {
            bits.eob_run -= 1;
            return Ok(());
        }
        let shift = band.low;
        let mut k = band.start;
        loop {
            if bits.code_bits < 16 {
                bits.grow()?;
            }
            let c = (bits.code_buffer >> (32 - FAST_BITS)) & FAST_MASK;
            let r = i32::from(hac.fast_ac[c as usize]);
            if r != 0 {
                k += ((r >> 4) & 15) as usize;
                let s = (r & 15) as u32;
                if s > bits.code_bits {
                    return Err(JpegError::BadHuffmanCode);
                }
                bits.check_real(s)?;
                bits.code_buffer <<= s;
                bits.code_bits -= s;
                let zig = usize::from(DEZIGZAG[k]);
                k += 1;
                let v = ((r >> 8) * (1 << shift)) as i16;
                block[zig] = v;
                if v != 0 {
                    *has_ac = true;
                }
            } else {
                let rs = bits.huff_decode(hac)?;
                let s = u32::from(rs & 15);
                let r = u32::from(rs >> 4);
                if s == 0 {
                    if r < 15 {
                        bits.eob_run = 1 << r;
                        if r != 0 {
                            bits.eob_run += bits.get_bits(r)?;
                        }
                        bits.eob_run -= 1;
                        break;
                    }
                    k += 16;
                } else {
                    k += r as usize;
                    let zig = usize::from(DEZIGZAG[k]);
                    k += 1;
                    let v = (bits.extend_receive(s)? * (1 << shift)) as i16;
                    block[zig] = v;
                    if v != 0 {
                        *has_ac = true;
                    }
                }
            }
            if k > band.end {
                break;
            }
        }
        return Ok(());
    }
    let bit = 1i16 << band.low;
    if bits.eob_run != 0 {
        bits.eob_run -= 1;
        if *has_ac {
            for &zig in &DEZIGZAG[band.start..=band.end] {
                let p = &mut block[usize::from(zig)];
                if *p != 0 {
                    refine(bits, p, bit)?;
                }
            }
        }
        return Ok(());
    }
    let mut k = band.start;
    loop {
        let rs = bits.huff_decode(hac)?;
        let size = rs & 15;
        let mut s = 0i16;
        let mut r = u32::from(rs >> 4);
        if size == 0 {
            if r < 15 {
                bits.eob_run = (1 << r) - 1;
                if r != 0 {
                    bits.eob_run += bits.get_bits(r)?;
                }
                if !*has_ac {
                    break;
                }
                r = 64;
            }
        } else {
            if size != 1 {
                return Err(JpegError::BadHuffmanCode);
            }
            s = if bits.get_bit()? { bit } else { -bit };
        }
        while k <= band.end {
            let p = &mut block[usize::from(DEZIGZAG[k])];
            k += 1;
            if *p != 0 {
                refine(bits, p, bit)?;
            } else {
                if r == 0 {
                    *p = s;
                    if s != 0 {
                        *has_ac = true;
                    }
                    break;
                }
                r -= 1;
            }
        }
        if k > band.end {
            break;
        }
    }
    Ok(())
}

/// `stbi__f2f`: the IDCT's constants at 12 bits, as `(int)(x * 4096 + 0.5f)`.
const F0_541: i32 = 2217;
const FM1_847: i32 = -7567;
const F0_765: i32 = 3135;
const F1_175: i32 = 4816;
const F0_298: i32 = 1223;
const F2_053: i32 = 8410;
const F3_072: i32 = 12586;
const F1_501: i32 = 6149;
const FM0_899: i32 = -3685;
const FM2_562: i32 = -10497;
const FM1_961: i32 = -8034;
const FM0_390: i32 = -1597;

type W = Wrapping<i32>;

/// `STBI__IDCT_1D`: even part `x0..x3`, odd part `t0..t3`, in the C's
/// wrapping `int` arithmetic.
fn idct_1d(s: [W; 8]) -> ([W; 4], [W; 4]) {
    let k = Wrapping;
    let p2 = s[2];
    let p3 = s[6];
    let p1 = (p2 + p3) * k(F0_541);
    let t2 = p1 + p3 * k(FM1_847);
    let t3 = p1 + p2 * k(F0_765);
    let t0 = (s[0] + s[4]) << 12;
    let t1 = (s[0] - s[4]) << 12;
    let x = [t0 + t3, t1 + t2, t1 - t2, t0 - t3];
    let (t0, t1, t2, t3) = (s[7], s[5], s[3], s[1]);
    let p3 = t0 + t2;
    let p4 = t1 + t3;
    let p1 = t0 + t3;
    let p2 = t1 + t2;
    let p5 = (p3 + p4) * k(F1_175);
    let t0 = t0 * k(F0_298);
    let t1 = t1 * k(F2_053);
    let t2 = t2 * k(F3_072);
    let t3 = t3 * k(F1_501);
    let p1 = p5 + p1 * k(FM0_899);
    let p2 = p5 + p2 * k(FM2_562);
    let p3 = p3 * k(FM1_961);
    let p4 = p4 * k(FM0_390);
    (x, [t0 + p1 + p3, t1 + p2 + p4, t2 + p2 + p3, t3 + p1 + p4])
}

/// `stbi__idct_block`: columns then rows, written as clamped samples into
/// `out` at `stride` (8 rows of 8, `out` holding at least `7 * stride + 8`).
fn idct_block(out: &mut [u8], stride: usize, block: &[i16; 64]) {
    let mut cols = [Wrapping(0i32); 64];
    for i in 0..8 {
        let d = |r: usize| Wrapping(i32::from(block[r * 8 + i]));
        if (1..8).all(|r| block[r * 8 + i] == 0) {
            let dc = d(0) * Wrapping(4);
            for r in 0..8 {
                cols[r * 8 + i] = dc;
            }
        } else {
            let (x, t) = idct_1d([d(0), d(1), d(2), d(3), d(4), d(5), d(6), d(7)]);
            let x = x.map(|x| x + Wrapping(512));
            let col = [
                x[0] + t[3],
                x[1] + t[2],
                x[2] + t[1],
                x[3] + t[0],
                x[3] - t[0],
                x[2] - t[1],
                x[1] - t[2],
                x[0] - t[3],
            ];
            for (r, v) in col.into_iter().enumerate() {
                cols[r * 8 + i] = v >> 10;
            }
        }
    }
    for (r, v) in cols.as_chunks::<8>().0.iter().enumerate() {
        let (x, t) = idct_1d([v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7]]);
        let x = x.map(|x| x + Wrapping(65536 + (128 << 17)));
        let row = [
            x[0] + t[3],
            x[1] + t[2],
            x[2] + t[1],
            x[3] + t[0],
            x[3] - t[0],
            x[2] - t[1],
            x[1] - t[2],
            x[0] - t[3],
        ];
        let o = &mut out[r * stride..r * stride + 8];
        for (o, v) in o.iter_mut().zip(row) {
            *o = clamp((v >> 17).0);
        }
    }
}
