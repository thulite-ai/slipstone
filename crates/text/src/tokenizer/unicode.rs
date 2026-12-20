// What the tokenizer port asks of Go's `unicode` package and of golang.org/x/text's
// unicode/norm (NFC). The `unicode` functions are ported from Go 1.26.10's src/unicode/letter.go
// and graphic.go (BSD licence) and read Go's own tables (unicode_tables.rs, generated from
// src/unicode/tables.go, Unicode 15.0.0). NFC is NOT a port: its tables are Python's unicodedata
// (norm_tables.rs, Unicode 16.0.0), and Inkling 2's tokenizer has no normalizer. Part of the port
// of Ollama's mlxrunner/tokenizer (MIT licence), see LICENSE-ollama.
#![allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::integer_division,
    reason = "Hangul arithmetic on scalars inside their blocks, and indices below lengths checked on the line before"
)]

use super::norm_tables as n;
use super::unicode_tables as t;

pub(crate) use n::NORM_VERSION;
pub(crate) use t::{UNICODE_TABLES, UNICODE_VERSION};

/// Go's `is16`/`is32` (letter.go:91, :124): the (lo, hi, stride) triple holding `c`, then its
/// stride.
fn in_table(table: &[(u32, u32, u32)], c: u32) -> bool {
    table
        .binary_search_by(|&(lo, hi, _)| {
            if hi < c {
                std::cmp::Ordering::Less
            } else if lo > c {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok_and(|i| {
            let (lo, _, stride) = table[i];
            stride == 1 || (c - lo).is_multiple_of(stride)
        })
}

/// The ranges of a table of `unicode.Categories` as Go's `\p{..}` names it (a one- or two-letter
/// name: Go's major tables such as `L` and `C` are Go's own, `C` holding `Cn`), or `Any`. `None`
/// for any other name (scripts are not held).
pub(crate) fn category(name: &str) -> Option<Vec<(u32, u32)>> {
    if name == "Any" {
        return Some(vec![(0, 0x10_ffff)]);
    }
    let (_, table) = t::CATEGORIES.iter().find(|(n, _)| *n == name)?;
    let mut out = Vec::new();
    for &(lo, hi, stride) in *table {
        if stride == 1 {
            out.push((lo, hi));
        } else {
            out.extend((lo..=hi).step_by(stride as usize).map(|c| (c, c)));
        }
    }
    Some(out)
}

/// The two-letter category Go's tables give `c` (`Cn` when none holds it).
#[cfg(test)]
pub(crate) fn category_of(c: char) -> &'static str {
    t::CATEGORIES
        .iter()
        .find(|(name, table)| name.len() == 2 && *name != "LC" && in_table(table, c as u32))
        .map_or("Cn", |(name, _)| name)
}

/// `unicode.IsLetter` (graphic.go:90; Latin-1 reads `properties`, which the generator checked
/// agrees with `L`).
#[must_use]
pub(crate) fn is_letter(c: char) -> bool {
    in_table(t::CAT_L, c as u32)
}

/// `unicode.IsMark` (graphic.go:98).
#[must_use]
pub(crate) fn is_mark(c: char) -> bool {
    in_table(t::CAT_M, c as u32)
}

/// `unicode.IsNumber` (graphic.go:104; Latin-1 as for `is_letter`).
#[must_use]
pub(crate) fn is_number(c: char) -> bool {
    in_table(t::CAT_N, c as u32)
}

/// Whether `c` is in Tekken v15's uppercase/title/modifier/other-letter or mark class
/// `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]`.
#[must_use]
pub(crate) fn is_tekken_upper_like(c: char) -> bool {
    let cp = c as u32;
    in_table(t::CAT_LU, cp)
        || in_table(t::CAT_LT, cp)
        || in_table(t::CAT_LM, cp)
        || in_table(t::CAT_LO, cp)
        || in_table(t::CAT_M, cp)
}

/// Whether `c` is in Tekken v15's lowercase/modifier/other-letter or mark class
/// `[\p{Ll}\p{Lm}\p{Lo}\p{M}]`.
#[must_use]
pub(crate) fn is_tekken_lower_like(c: char) -> bool {
    let cp = c as u32;
    in_table(t::CAT_LL, cp)
        || in_table(t::CAT_LM, cp)
        || in_table(t::CAT_LO, cp)
        || in_table(t::CAT_M, cp)
}

/// `unicode.Is(unicode.Pc, c)`.
pub(crate) fn is_pc(c: char) -> bool {
    in_table(t::CAT_PC, c as u32)
}

/// Go's `unicode.IsPrint` / `strconv.IsPrint` (`src/unicode/graphic.go`):
/// ASCII space (`0x20`) or any rune in Unicode categories `L`, `M`, `N`, `P`,
/// or `S` using Go 1.26.10's bundled Unicode tables.
#[must_use]
pub fn is_go_print(c: char) -> bool {
    let cp = c as u32;
    if (0x20..=0x7E).contains(&cp) {
        return true;
    }
    if cp < 0xA1 || cp == 0xAD {
        return false;
    }
    in_table(t::CAT_L, cp)
        || in_table(t::CAT_M, cp)
        || in_table(t::CAT_N, cp)
        || in_table(t::CAT_P, cp)
        || in_table(t::CAT_S, cp)
}

/// `unicode.IsSpace` (graphic.go:128-137).
#[must_use]
pub(crate) fn is_space(c: char) -> bool {
    if u32::from(c) <= 0xff {
        return matches!(
            c,
            '\t' | '\n' | '\u{b}' | '\u{c}' | '\r' | ' ' | '\u{85}' | '\u{a0}'
        );
    }
    in_table(t::WHITE_SPACE, c as u32)
}

const UPPER_CASE: usize = 0;
const LOWER_CASE: usize = 1;

/// `lookupCaseRange` (letter.go:205).
fn lookup_case_range(r: u32) -> Option<(u32, u32, [i32; 3])> {
    t::CASE_RANGES
        .binary_search_by(|&(lo, hi, _)| {
            if hi < r {
                std::cmp::Ordering::Less
            } else if lo > r {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .ok()
        .map(|i| t::CASE_RANGES[i])
}

/// `convertCase` (letter.go:226).
#[allow(
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "scalars are below 0x110000 and every delta keeps them in 0..0x110000, as in Go's rune arithmetic"
)]
fn convert_case(case: usize, r: u32, cr: (u32, u32, [i32; 3])) -> u32 {
    let (lo, _, deltas) = cr;
    let delta = deltas[case];
    if delta == t::UPPER_LOWER {
        // An Upper-Lower run: even offsets are upper case, odd ones lower.
        return lo + (((r - lo) & !1) | u32::from(case & 1 == 1));
    }
    (r as i32 + delta) as u32
}

fn to_case(case: usize, r: u32) -> u32 {
    lookup_case_range(r).map_or(r, |cr| convert_case(case, r, cr))
}

fn scalar(r: u32, fallback: char) -> char {
    char::from_u32(r).unwrap_or(fallback)
}

/// `unicode.ToLower` (letter.go:279).
pub(crate) fn to_lower(c: char) -> char {
    if c.is_ascii() {
        return c.to_ascii_lowercase();
    }
    scalar(to_case(LOWER_CASE, c as u32), c)
}

/// `unicode.ToUpper` (letter.go:268).
#[cfg(test)]
pub(crate) fn to_upper(c: char) -> char {
    if c.is_ascii() {
        return c.to_ascii_uppercase();
    }
    scalar(to_case(UPPER_CASE, c as u32), c)
}

/// `unicode.SimpleFold` (letter.go:354-388).
pub(crate) fn simple_fold(c: char) -> char {
    let r = c as u32;
    if let Some(&f) = t::ASCII_FOLD.get(r as usize) {
        return scalar(u32::from(f), c);
    }
    if let Ok(i) = t::CASE_ORBIT.binary_search_by_key(&r, |&(from, _)| from) {
        return scalar(t::CASE_ORBIT[i].1, c);
    }
    if let Some(cr) = lookup_case_range(r) {
        let l = convert_case(LOWER_CASE, r, cr);
        if l != r {
            return scalar(l, c);
        }
        return scalar(convert_case(UPPER_CASE, r, cr), c);
    }
    c
}

/// The first and last scalars whose `SimpleFold` is not themselves: every such scalar is an
/// ASCII letter, a `caseOrbit` entry or inside a `CaseRanges` entry.
pub(crate) fn fold_bounds() -> (u32, u32) {
    let ascii = (0u32..0x80).find(|&c| u32::from(t::ASCII_FOLD[c as usize]) != c);
    let lo = [
        ascii,
        t::CASE_ORBIT.first().map(|p| p.0),
        t::CASE_RANGES.first().map(|p| p.0),
    ]
    .into_iter()
    .flatten()
    .min()
    .unwrap_or(0);
    let hi = [
        t::CASE_ORBIT.last().map(|p| p.0),
        t::CASE_RANGES.last().map(|p| p.1),
    ]
    .into_iter()
    .flatten()
    .max()
    .unwrap_or(0);
    (lo, hi)
}

/// encoding/json's `foldRune` (fold.go:42-50): the smallest scalar of `c`'s fold set.
pub(crate) fn fold_rune(c: char) -> char {
    let mut r = c;
    loop {
        let r2 = simple_fold(r);
        if r2 <= r {
            return r2;
        }
        r = r2;
    }
}

fn ccc(c: char) -> u8 {
    let c = c as u32;
    n::CCC
        .binary_search_by(|&(lo, hi, _)| {
            if hi < c {
                std::cmp::Ordering::Less
            } else if lo > c {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .map_or(0, |i| n::CCC[i].2)
}

const S_BASE: u32 = 0xac00;
const L_BASE: u32 = 0x1100;
const V_BASE: u32 = 0x1161;
const T_BASE: u32 = 0x11a7;
const L_COUNT: u32 = 19;
const V_COUNT: u32 = 21;
const T_COUNT: u32 = 28;
const N_COUNT: u32 = V_COUNT * T_COUNT;
const S_COUNT: u32 = L_COUNT * N_COUNT;

fn decompose(c: char, out: &mut Vec<char>) {
    let cp = c as u32;
    if (S_BASE..S_BASE + S_COUNT).contains(&cp) {
        let s = cp - S_BASE;
        let l = L_BASE + s / N_COUNT;
        let v = V_BASE + (s % N_COUNT) / T_COUNT;
        let tt = T_BASE + s % T_COUNT;
        out.extend(char::from_u32(l));
        out.extend(char::from_u32(v));
        if tt != T_BASE {
            out.extend(char::from_u32(tt));
        }
        return;
    }
    match n::DECOMPOSITIONS.binary_search_by_key(&cp, |&(k, _, _)| k) {
        Ok(i) => {
            let (_, a, b) = n::DECOMPOSITIONS[i];
            if let Some(a) = char::from_u32(a) {
                decompose(a, out);
            }
            if b != 0
                && let Some(b) = char::from_u32(b)
            {
                decompose(b, out);
            }
        }
        Err(_) => out.push(c),
    }
}

fn compose(a: char, b: char) -> Option<char> {
    let (a, b) = (a as u32, b as u32);
    if (L_BASE..L_BASE + L_COUNT).contains(&a) && (V_BASE..V_BASE + V_COUNT).contains(&b) {
        return char::from_u32(S_BASE + ((a - L_BASE) * V_COUNT + (b - V_BASE)) * T_COUNT);
    }
    if (S_BASE..S_BASE + S_COUNT).contains(&a)
        && (a - S_BASE).is_multiple_of(T_COUNT)
        && (T_BASE + 1..T_BASE + T_COUNT).contains(&b)
    {
        return char::from_u32(a + (b - T_BASE));
    }
    n::COMPOSITIONS
        .binary_search_by_key(&(a, b), |&(x, y, _)| (x, y))
        .ok()
        .and_then(|i| char::from_u32(n::COMPOSITIONS[i].2))
}

/// `norm.NFC.String(s)`: canonical decomposition, canonical ordering, canonical composition.
///
/// golang.org/x/text also applies UAX #15's stream-safe format, inserting U+034F after 30
/// non-starters in a row; that is not done here (see the crate's report).
pub(crate) fn nfc(s: &str) -> String {
    if s.is_ascii() {
        return s.to_owned();
    }
    let mut d: Vec<char> = Vec::with_capacity(s.len());
    for c in s.chars() {
        decompose(c, &mut d);
    }
    // Canonical ordering: a stable sort of each run of non-starters by class.
    let mut i = 0;
    while i < d.len() {
        if ccc(d[i]) == 0 {
            i += 1;
            continue;
        }
        let start = i;
        while i < d.len() && ccc(d[i]) != 0 {
            i += 1;
        }
        d[start..i].sort_by_key(|&c| ccc(c));
    }
    let mut out: Vec<char> = Vec::with_capacity(d.len());
    let mut starter: Option<usize> = None;
    let mut last_cc: u8 = 0;
    for c in d {
        let cc = ccc(c);
        if let Some(sp) = starter {
            let adjacent = out.len() == sp + 1;
            let unblocked = if adjacent {
                true
            } else {
                last_cc != 0 && last_cc < cc
            };
            if unblocked && let Some(composed) = compose(out[sp], c) {
                out[sp] = composed;
                continue;
            }
        }
        if cc == 0 {
            starter = Some(out.len());
            last_cc = 0;
        } else {
            last_cc = cc;
        }
        out.push(c);
    }
    out.into_iter().collect()
}
