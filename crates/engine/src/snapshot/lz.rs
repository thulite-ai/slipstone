//! Pure-Rust, fail-closed LZ block codec and byte-plane transposes for `.slipsnap`.
//!
//! Format of an encoded block (with known `expected_len` passed by the container):
//! - Byte `0`: mode (`0` = raw uncompressed bytes of exact length `expected_len`,
//!   `1` = LZ token stream decoding to exact length `expected_len`).
//! - Mode `1` repeats sequences:
//!   - `tag: u8` (`lit_len = tag >> 4`, `match_extra = tag & 0x0F`)
//!   - extended `lit_len` bytes (while `== 255`) if `lit_len == 15`
//!   - `lit_len` literal bytes
//!   - optional match (omitted at exact end of input):
//!     - `offset: u16` little-endian (`1..=out.len()`)
//!     - extended `match_extra` bytes (while `== 255`) if `match_extra == 15`
//!     - `match_len = 4 + match_extra`, copied from `out[out.len() - offset..]`

use super::SnapshotError;

const MODE_RAW: u8 = 0;
const MODE_LZ: u8 = 1;
const MIN_MATCH: usize = 4;
const MAX_OFFSET: usize = 65_535;
const HASH_BITS: u32 = 14;
const HASH_SIZE: usize = 1 << HASH_BITS;

fn corrupt(msg: &'static str) -> SnapshotError {
    SnapshotError::Corrupt(msg)
}

#[inline]
fn hash4(data: &[u8], pos: usize) -> usize {
    let Some(w) = data.get(pos..pos.saturating_add(4)) else {
        return 0;
    };
    let v = u32::from_le_bytes([
        w.first().copied().unwrap_or(0),
        w.get(1).copied().unwrap_or(0),
        w.get(2).copied().unwrap_or(0),
        w.get(3).copied().unwrap_or(0),
    ]);
    let mixed = v.wrapping_mul(2_654_435_761_u32);
    (mixed >> (32_u32.saturating_sub(HASH_BITS))) as usize
}

fn push_ext_len(out: &mut Vec<u8>, mut extra: usize) {
    while extra >= 255 {
        out.push(255);
        extra = extra.saturating_sub(255);
    }
    #[allow(
        clippy::cast_possible_truncation,
        reason = "extra < 255 by loop invariant"
    )]
    out.push(extra as u8);
}

fn emit_sequence(out: &mut Vec<u8>, lits: &[u8], match_info: Option<(u16, usize)>) {
    let lit_len = lits.len();
    let lit_nib = lit_len.min(15);
    let match_extra = match_info.map_or(0, |(_, mlen)| mlen.saturating_sub(MIN_MATCH));
    let match_nib = match_extra.min(15);
    #[allow(clippy::cast_possible_truncation, reason = "nibbles are in 0..=15")]
    let tag = ((lit_nib as u8) << 4) | (match_nib as u8);
    out.push(tag);
    if lit_len >= 15 {
        push_ext_len(out, lit_len.saturating_sub(15));
    }
    out.extend_from_slice(lits);
    if let Some((offset, _)) = match_info {
        out.extend_from_slice(&offset.to_le_bytes());
        if match_extra >= 15 {
            push_ext_len(out, match_extra.saturating_sub(15));
        }
    }
}

/// Compress `src` using the fail-closed LZ block format, falling back to a raw
/// stored block (`MODE_RAW`) whenever LZ does not strictly reduce byte length.
#[must_use]
#[allow(
    clippy::arithmetic_side_effects,
    reason = "loop indices are strictly bounded by src.len()"
)]
pub(crate) fn compress_block(src: &[u8]) -> Vec<u8> {
    if src.len() < 16 {
        let mut raw = Vec::with_capacity(src.len() + 1);
        raw.push(MODE_RAW);
        raw.extend_from_slice(src);
        return raw;
    }

    let mut out = Vec::with_capacity(src.len() + 1);
    out.push(MODE_LZ);
    let mut table = vec![u32::MAX; HASH_SIZE];
    let mut anchor = 0_usize;
    let mut pos = 0_usize;
    let limit = src.len() - 5; // keep tail literals safe for 4-byte reads

    while pos < limit {
        let h = hash4(src, pos);
        let prev = table.get(h).copied().unwrap_or(u32::MAX);
        if let Some(slot) = table.get_mut(h) {
            *slot = u32::try_from(pos).unwrap_or(u32::MAX);
        }

        let mut matched = None;
        if prev != u32::MAX {
            let cand = prev as usize;
            let dist = pos.saturating_sub(cand);
            if (1..=MAX_OFFSET).contains(&dist) && src.get(cand..cand + 4) == src.get(pos..pos + 4)
            {
                let mut mlen = 4_usize;
                while pos + mlen < src.len() && src.get(cand + mlen) == src.get(pos + mlen) {
                    mlen += 1;
                }
                if let Ok(off_u16) = u16::try_from(dist) {
                    matched = Some((off_u16, mlen));
                }
            }
        }

        if let Some((off_u16, mlen)) = matched {
            let lits = src.get(anchor..pos).unwrap_or(&[]);
            emit_sequence(&mut out, lits, Some((off_u16, mlen)));
            // Bail out early if incompressible data is already larger than raw.
            if out.len() > src.len() {
                let mut raw = Vec::with_capacity(src.len() + 1);
                raw.push(MODE_RAW);
                raw.extend_from_slice(src);
                return raw;
            }
            pos += mlen;
            anchor = pos;
        } else {
            // Adaptive step skips incompressible runs rapidly.
            let skip = 1 + ((pos - anchor) >> 5).min(8);
            pos = (pos + skip).min(limit);
        }
    }

    if anchor < src.len() {
        let tail = src.get(anchor..).unwrap_or(&[]);
        emit_sequence(&mut out, tail, None);
    }

    if out.len() > src.len() {
        let mut raw = Vec::with_capacity(src.len() + 1);
        raw.push(MODE_RAW);
        raw.extend_from_slice(src);
        return raw;
    }
    out
}

fn read_ext_len(
    src: &[u8],
    cursor: &mut usize,
    base: usize,
    cap: usize,
) -> Result<usize, SnapshotError> {
    let mut total = base;
    loop {
        let b = *src
            .get(*cursor)
            .ok_or_else(|| corrupt("truncated lz varint"))?;
        *cursor = cursor
            .checked_add(1)
            .ok_or_else(|| corrupt("lz cursor overflow"))?;
        total = total
            .checked_add(usize::from(b))
            .ok_or_else(|| corrupt("lz length overflow"))?;
        if total > cap {
            return Err(corrupt("lz decoded length exceeds expected bound"));
        }
        if b < 255 {
            return Ok(total);
        }
    }
}

/// Decompress a block written by [`compress_block`], failing closed unless the
/// decoded stream matches `expected_len` exactly and consumes every input byte.
pub(crate) fn decompress_block(src: &[u8], expected_len: usize) -> Result<Vec<u8>, SnapshotError> {
    let mode = *src.first().ok_or_else(|| corrupt("empty lz block"))?;
    let body = src.get(1..).ok_or_else(|| corrupt("missing lz body"))?;
    match mode {
        MODE_RAW => {
            if body.len() != expected_len {
                return Err(corrupt("raw block length mismatch"));
            }
            Ok(body.to_vec())
        }
        MODE_LZ => {
            let mut out = Vec::with_capacity(expected_len);
            let mut cur = 0_usize;
            while cur < body.len() {
                let tag = *body.get(cur).ok_or_else(|| corrupt("truncated lz tag"))?;
                cur = cur
                    .checked_add(1)
                    .ok_or_else(|| corrupt("lz cursor overflow"))?;
                let mut lit_len = usize::from(tag >> 4);
                let match_nib = usize::from(tag & 0x0F);
                if lit_len == 15 {
                    lit_len = read_ext_len(body, &mut cur, 15, expected_len)?;
                }
                let lit_end = cur
                    .checked_add(lit_len)
                    .ok_or_else(|| corrupt("lz literal end overflow"))?;
                let lits = body
                    .get(cur..lit_end)
                    .ok_or_else(|| corrupt("truncated lz literals"))?;
                if out
                    .len()
                    .checked_add(lit_len)
                    .is_none_or(|n| n > expected_len)
                {
                    return Err(corrupt("lz literals exceed expected length"));
                }
                out.extend_from_slice(lits);
                cur = lit_end;
                if cur == body.len() {
                    if match_nib != 0 {
                        return Err(corrupt(
                            "trailing lz sequence carries non-zero match nibble",
                        ));
                    }
                    break;
                }
                let off_end = cur
                    .checked_add(2)
                    .ok_or_else(|| corrupt("lz offset end overflow"))?;
                let off_bytes = body
                    .get(cur..off_end)
                    .ok_or_else(|| corrupt("truncated lz offset"))?;
                let off = usize::from(u16::from_le_bytes([
                    *off_bytes.first().ok_or_else(|| corrupt("lz offset b0"))?,
                    *off_bytes.get(1).ok_or_else(|| corrupt("lz offset b1"))?,
                ]));
                cur = off_end;
                if off == 0 || off > out.len() {
                    return Err(corrupt("lz match offset out of range"));
                }
                let match_extra = if match_nib == 15 {
                    read_ext_len(body, &mut cur, 15, expected_len)?
                } else {
                    match_nib
                };
                let match_len = MIN_MATCH
                    .checked_add(match_extra)
                    .ok_or_else(|| corrupt("lz match length overflow"))?;
                if out
                    .len()
                    .checked_add(match_len)
                    .is_none_or(|n| n > expected_len)
                {
                    return Err(corrupt("lz match exceeds expected length"));
                }
                for _ in 0..match_len {
                    let src_idx = out
                        .len()
                        .checked_sub(off)
                        .ok_or_else(|| corrupt("lz match index underflow"))?;
                    let b = *out
                        .get(src_idx)
                        .ok_or_else(|| corrupt("lz match read OOB"))?;
                    out.push(b);
                }
            }
            if out.len() != expected_len {
                return Err(corrupt("lz decoded byte count mismatch"));
            }
            Ok(out)
        }
        _ => Err(corrupt("unknown lz block mode")),
    }
}

/// Split 4-byte `f32` words into four contiguous byte planes so exponent bytes
/// cluster together before LZ compression.
pub(crate) fn transpose_f32_planes(src: &[u8]) -> Result<Vec<u8>, SnapshotError> {
    if !src.len().is_multiple_of(4) {
        return Err(corrupt("f32 byte length not divisible by 4"));
    }
    let n = src.len() >> 2;
    let mut out = vec![0_u8; src.len()];
    for (i, chunk) in src.as_chunks::<4>().0.iter().enumerate() {
        for plane in 0..4_usize {
            let dst = plane
                .checked_mul(n)
                .and_then(|base| base.checked_add(i))
                .ok_or_else(|| corrupt("f32 transpose index overflow"))?;
            if let (Some(slot), Some(&b)) = (out.get_mut(dst), chunk.get(plane)) {
                *slot = b;
            }
        }
    }
    Ok(out)
}

/// Inverse of [`transpose_f32_planes`].
pub(crate) fn untranspose_f32_planes(src: &[u8]) -> Result<Vec<u8>, SnapshotError> {
    if !src.len().is_multiple_of(4) {
        return Err(corrupt("transposed f32 length not divisible by 4"));
    }
    let n = src.len() >> 2;
    let mut out = vec![0_u8; src.len()];
    for i in 0..n {
        for plane in 0..4_usize {
            let s = plane
                .checked_mul(n)
                .and_then(|base| base.checked_add(i))
                .ok_or_else(|| corrupt("f32 untranspose src overflow"))?;
            let d = i
                .checked_mul(4)
                .and_then(|base| base.checked_add(plane))
                .ok_or_else(|| corrupt("f32 untranspose dst overflow"))?;
            if let (Some(slot), Some(&b)) = (out.get_mut(d), src.get(s)) {
                *slot = b;
            }
        }
    }
    Ok(out)
}

/// Split 18-byte `Q4_0` blocks into `[d_lo..][d_hi..][qs..]` planes for better
/// lossless entropy compression.
pub(crate) fn split_q4_0_planes(src: &[u8]) -> Result<Vec<u8>, SnapshotError> {
    if !src.len().is_multiple_of(18) {
        return Err(corrupt("Q4_0 buffer length not divisible by 18"));
    }
    #[allow(clippy::integer_division, reason = "checked multiple of 18 above")]
    let blocks = src.len() / 18;
    let mut out = Vec::with_capacity(src.len());
    let blocks_arr = src.as_chunks::<18>().0;
    for blk in blocks_arr {
        out.push(blk[0]);
    }
    for blk in blocks_arr {
        out.push(blk[1]);
    }
    let qs_cap = blocks
        .checked_mul(16)
        .ok_or_else(|| corrupt("q4 plane overflow"))?;
    debug_assert_eq!(out.len().saturating_add(qs_cap), src.len());
    for blk in blocks_arr {
        out.extend_from_slice(&blk[2..18]);
    }
    Ok(out)
}

/// Inverse of [`split_q4_0_planes`].
pub(crate) fn join_q4_0_planes(src: &[u8]) -> Result<Vec<u8>, SnapshotError> {
    if !src.len().is_multiple_of(18) {
        return Err(corrupt("transposed Q4_0 buffer length not divisible by 18"));
    }
    #[allow(clippy::integer_division, reason = "checked multiple of 18 above")]
    let blocks = src.len() / 18;
    let d0_end = blocks;
    let d1_end = blocks
        .checked_mul(2)
        .ok_or_else(|| corrupt("q4 plane offset overflow"))?;
    let d0 = src.get(..d0_end).ok_or_else(|| corrupt("q4 d0 slice"))?;
    let d1 = src
        .get(d0_end..d1_end)
        .ok_or_else(|| corrupt("q4 d1 slice"))?;
    let qs = src.get(d1_end..).ok_or_else(|| corrupt("q4 qs slice"))?;
    let mut out = Vec::with_capacity(src.len());
    for i in 0..blocks {
        out.push(*d0.get(i).ok_or_else(|| corrupt("q4 d0 elem"))?);
        out.push(*d1.get(i).ok_or_else(|| corrupt("q4 d1 elem"))?);
        let q0 = i
            .checked_mul(16)
            .ok_or_else(|| corrupt("q4 qs offset overflow"))?;
        let q1 = q0
            .checked_add(16)
            .ok_or_else(|| corrupt("q4 qs end overflow"))?;
        out.extend_from_slice(qs.get(q0..q1).ok_or_else(|| corrupt("q4 qs slice"))?);
    }
    Ok(out)
}
