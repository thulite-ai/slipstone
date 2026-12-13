// A small regular expression engine standing in for Go's `regexp` (RE2 syntax), for the
// patterns tokenizer_pretokenizer.go's `compileSplit` hands it after its own rewriting.
// NOT a port: Go's engine is its standard library. Part of the port of Ollama's
// mlxrunner/tokenizer (MIT licence), see LICENSE-ollama.
//
// Semantics are RE2's leftmost-first ones, which for patterns without backreferences are those
// of a backtracking matcher that tries alternatives in order and prefers more (or, non-greedy,
// fewer) repetitions: the first match found from the leftmost start is the one Go returns. The
// backtracker marks each (instruction, position) it has tried, as RE2's own bit-state backtracker
// does, so no pattern loops or takes exponential time, and it keeps its job stack on the heap.
//
// Its one caller is pretokenizer.rs's `compile_split` (Go's `compileSplit`), which refuses every
// flag group but `(?:` and the contraction group, anchors and raw Perl classes before a pattern
// gets here; nothing else in the crate can reach this module (only `compile` and the three
// methods `compile_split` and the pretokenizer use are visible, and only to the tokenizer).
//
// The syntax admitted is the subset compileSplit can pass on: literals and escapes, `.`,
// classes with ranges, negation, `\p{..}`/`\P{..}`/`\pX` general categories, `\x..`, octal,
// groups `(..)`, `(?:..)` and `(?i:..)`, alternation and the greedy and non-greedy `* + ? {n}
// {n,} {n,m}`, with possessive suffixes for single-character atoms. Anything else Go would accept (scripts such as `\p{Greek}`, `\Q..\E`, POSIX
// classes, flag groups other than `(?i:` and `(?:`) is refused at load with an error, never
// matched differently.
#![allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::too_many_lines,
    reason = "a byte-walking parser and an instruction vector: every index is below a length checked on the line before, and positions only grow within the text"
)]

use std::collections::HashSet;
use std::hash::{BuildHasherDefault, Hasher};

use super::unicode;

const MAX_REPEAT: u32 = 1000;

/// Maximum product of nested counted repetitions (matching Go's `regexp/syntax`).
const MAX_REPEAT_PRODUCT: u64 = 1_000;

/// Maximum compiled VM instructions allowed in one tokenizer regex (#25).
const MAX_PROG_INSTS: usize = 16_384;

/// Maximum total character-class ranges copied across one compiled regex (#25).
const MAX_CLASS_RANGES: usize = 262_144;

/// Maximum entries allowed in the backtracker's `overflow_visited` set before
/// falling back to the linear-memory `O(prog_len)` Pike-VM matcher (#32).
const MAX_OVERFLOW_VISITED: usize = 65_536;

/// Maximum jobs allowed on the backtracker's stack before falling back to the
/// linear-memory `O(prog_len)` Pike-VM matcher (#32).
const MAX_STACK_JOBS: usize = 65_536;

/// The deepest group nesting a pattern may have. The parser (`atom`, `group`, `alternation`,
/// `concat`), `emit` and the `Ast`'s drop take at most four frames per group level (`Capture`,
/// `Alternate`, `Concat`, `Repeat`; a repeat of a repeat is refused), so this bounds their
/// stack at about 4 x 100 frames. Go's regexp/syntax refuses a parse tree higher than 1,000
/// (parse.go:94 `maxHeight`); no tokenizer pattern nests near either.
const MAX_GROUP_DEPTH: usize = 100;

/// The refusal of a pattern nested deeper than [`MAX_GROUP_DEPTH`] groups: a named departure.
pub(super) const GROUPS_TOO_DEEP: &str = "groups nested deeper than 100 are not accepted";

/// Hard cap on the dense generation-stamped `visited` table's allocated cells per [`RegexScratch`]
/// (`16,384 * 4 B = 64 KiB` allocated, policy bound): protects against `O(text_len * prog_len)`
/// memory blowup on long inputs or expanded repeat patterns while fitting in L1/L2 cache.
pub(super) const MAX_VISITED_CELLS: usize = 16_384;

/// Maximum byte window from the start of the slice passed to [`Regex::find_submatch_index_in`]
/// covered by the dense `visited` table. Positions at or past `window_len` spill to
/// `overflow_visited`.
const VISITED_WINDOW_BYTES: usize = 64;

/// A set of scalar values as sorted, disjoint, inclusive ranges, plus an ASCII 128-bit fast-path
/// bitmap populated when emitted into a compiled [`Regex`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Class {
    ranges: Vec<(u32, u32)>,
    ascii: [u64; 2],
}

impl Class {
    fn push(&mut self, lo: u32, hi: u32) {
        self.ranges.push((lo, hi));
    }
    fn extend(&mut self, ranges: &[(u32, u32)]) {
        self.ranges.extend_from_slice(ranges);
    }
    fn normalize(&mut self) {
        self.ranges.sort_unstable();
        let mut out: Vec<(u32, u32)> = Vec::with_capacity(self.ranges.len());
        for &(lo, hi) in &self.ranges {
            if let Some(last) = out.last_mut()
                && lo <= last.1.saturating_add(1)
            {
                last.1 = last.1.max(hi);
                continue;
            }
            out.push((lo, hi));
        }
        self.ranges = out;
    }
    fn negate(&mut self) {
        self.normalize();
        let mut out = Vec::with_capacity(self.ranges.len() + 1);
        let mut next = 0u32;
        for &(lo, hi) in &self.ranges {
            if lo > next {
                out.push((next, lo - 1));
            }
            next = hi.saturating_add(1);
        }
        if next <= 0x10_ffff {
            out.push((next, 0x10_ffff));
        }
        self.ranges = out;
    }
    fn refresh_ascii(&mut self) {
        self.ascii = [0; 2];
        for &(lo, hi) in &self.ranges {
            if lo >= 128 {
                continue;
            }
            let end = hi.min(127);
            for b in lo..=end {
                if b < 64 {
                    self.ascii[0] |= 1u64 << b;
                } else {
                    self.ascii[1] |= 1u64 << (b - 64);
                }
            }
        }
    }
    #[inline]
    fn contains_ascii(&self, b: u8) -> bool {
        if b < 64 {
            (self.ascii[0] & (1u64 << b)) != 0
        } else {
            (self.ascii[1] & (1u64 << (b - 64))) != 0
        }
    }
    #[inline]
    fn contains_ascii_letter(&self) -> bool {
        const ASCII_LETTER_HI_MASK: u64 =
            (((1u64 << 26) - 1) << (b'A' - 64)) | (((1u64 << 26) - 1) << (b'a' - 64));
        (self.ascii[1] & ASCII_LETTER_HI_MASK) != 0
    }
    fn contains(&self, c: char) -> bool {
        let c = c as u32;
        if let Ok(b) = u8::try_from(c)
            && b < 128
        {
            return self.contains_ascii(b);
        }
        self.contains_ranges_only(c)
    }
    fn contains_ranges_only(&self, c: u32) -> bool {
        self.ranges
            .binary_search_by(|&(lo, hi)| {
                if hi < c {
                    std::cmp::Ordering::Less
                } else if lo > c {
                    std::cmp::Ordering::Greater
                } else {
                    std::cmp::Ordering::Equal
                }
            })
            .is_ok()
    }
    /// Go's case folding of a class under `(?i)` (regexp/syntax's `appendFoldedRange`, read from
    /// memory: regexp/syntax is not among the fetched Go sources): every scalar of the class
    /// gains its whole `unicode.SimpleFold` orbit. Scalars outside [`unicode::fold_bounds`] fold
    /// to themselves, so only that span is walked.
    fn add_folds(&mut self) {
        let (min_fold, max_fold) = unicode::fold_bounds();
        let mut extra = Vec::new();
        for &(lo, hi) in &self.ranges {
            for c in lo.max(min_fold)..=hi.min(max_fold) {
                let Some(ch) = char::from_u32(c) else {
                    continue;
                };
                let mut f = unicode::simple_fold(ch);
                while f != ch {
                    extra.push(u32::from(f));
                    f = unicode::simple_fold(f);
                }
            }
        }
        for c in extra {
            self.push(c, c);
        }
        self.normalize();
    }
}

#[derive(Clone, Debug)]
enum Ast {
    Empty,
    Class(Class),
    Dot,
    Concat(Vec<Ast>),
    Alt(Vec<Ast>),
    Repeat {
        sub: Box<Ast>,
        min: u32,
        max: Option<u32>,
        greedy: bool,
    },
    Possessive(Class, u32, Option<u32>),
    Capture(Box<Ast>, usize),
}

struct Parser<'a> {
    s: &'a [u8],
    i: usize,
    caps: usize,
    depth: usize,
}

fn single(c: u32) -> Class {
    Class {
        ranges: vec![(c, c)],
        ascii: [0; 2],
    }
}

impl Parser<'_> {
    fn peek(&self) -> Option<u8> {
        self.s.get(self.i).copied()
    }

    fn next_char(&mut self) -> Result<char, String> {
        let rest = std::str::from_utf8(&self.s[self.i..]).map_err(|e| e.to_string())?;
        let c = rest.chars().next().ok_or("unexpected end of pattern")?;
        self.i += c.len_utf8();
        Ok(c)
    }

    fn alternation(&mut self, fold: bool) -> Result<Ast, String> {
        let mut alts = vec![self.concat(fold)?];
        while self.peek() == Some(b'|') {
            self.i += 1;
            alts.push(self.concat(fold)?);
        }
        Ok(if alts.len() == 1 {
            alts.pop().unwrap_or(Ast::Empty)
        } else {
            Ast::Alt(alts)
        })
    }

    fn concat(&mut self, fold: bool) -> Result<Ast, String> {
        let mut items: Vec<Ast> = Vec::new();
        let mut last_was_repeat = false;
        while let Some(c) = self.peek() {
            match c {
                b'|' | b')' => break,
                b'*' | b'+' | b'?' => {
                    let Some(sub) = items.pop() else {
                        return Err("missing argument to repetition operator".to_owned());
                    };
                    if last_was_repeat {
                        return Err("invalid nested repetition operator".to_owned());
                    }
                    self.i += 1;
                    let (min, max) = match c {
                        b'*' => (0, None),
                        b'+' => (1, None),
                        _ => (0, Some(1)),
                    };
                    items.push(self.repetition(sub, min, max)?);
                    last_was_repeat = true;
                }
                b'{' => {
                    if let Some((min, max, len)) = self.repeat_braces() {
                        let Some(sub) = items.pop() else {
                            return Err("missing argument to repetition operator".to_owned());
                        };
                        if last_was_repeat {
                            return Err("invalid nested repetition operator".to_owned());
                        }
                        if min > MAX_REPEAT || max.is_some_and(|m| m > MAX_REPEAT || m < min) {
                            return Err("invalid repeat count".to_owned());
                        }
                        self.i += len;
                        items.push(self.repetition(sub, min, max)?);
                        last_was_repeat = true;
                    } else {
                        self.i += 1;
                        items.push(Ast::Class(self.literal('{' as u32, fold)));
                        last_was_repeat = false;
                    }
                }
                _ => {
                    items.push(self.atom(fold)?);
                    last_was_repeat = false;
                }
            }
        }
        Ok(match items.len() {
            0 => Ast::Empty,
            1 => items.pop().unwrap_or(Ast::Empty),
            _ => Ast::Concat(items),
        })
    }

    fn repetition(&mut self, sub: Ast, min: u32, max: Option<u32>) -> Result<Ast, String> {
        if self.peek() == Some(b'+') {
            self.i += 1;
            let class = match sub {
                Ast::Class(class) => class,
                Ast::Dot => {
                    let mut class = single(u32::from('\n'));
                    class.negate();
                    class
                }
                _ => return Err("unsupported possessive repetition of a group".to_owned()),
            };
            return Ok(Ast::Possessive(class, min, max));
        }
        Ok(Ast::Repeat {
            sub: Box::new(sub),
            min,
            max,
            greedy: !self.lazy(),
        })
    }

    fn lazy(&mut self) -> bool {
        if self.peek() == Some(b'?') {
            self.i += 1;
            return true;
        }
        false
    }

    /// `{n}`, `{n,}` or `{n,m}` at the cursor: (min, max, length), or `None` for a literal `{`.
    fn repeat_braces(&self) -> Option<(u32, Option<u32>, usize)> {
        let rest = &self.s[self.i..];
        let close = rest.iter().position(|&b| b == b'}')?;
        let inner = std::str::from_utf8(&rest[1..close]).ok()?;
        let digits = |t: &str| -> Option<u32> {
            if t.is_empty() || !t.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            // Go refuses a count past 1000; a longer digit string is past it too.
            Some(t.parse::<u32>().unwrap_or(u32::MAX))
        };
        match inner.split_once(',') {
            None => {
                let n = digits(inner)?;
                Some((n, Some(n), close + 1))
            }
            Some((a, "")) => Some((digits(a)?, None, close + 1)),
            Some((a, b)) => Some((digits(a)?, Some(digits(b)?), close + 1)),
        }
    }

    #[allow(clippy::unused_self, reason = "a parser method like its neighbours")]
    fn literal(&self, c: u32, fold: bool) -> Class {
        let mut k = single(c);
        if fold {
            k.add_folds();
        }
        k
    }

    fn atom(&mut self, fold: bool) -> Result<Ast, String> {
        let Some(c) = self.peek() else {
            return Ok(Ast::Empty);
        };
        match c {
            b'(' => {
                self.i += 1;
                self.depth += 1;
                if self.depth > MAX_GROUP_DEPTH {
                    return Err(GROUPS_TOO_DEEP.to_owned());
                }
                let group = self.group(fold);
                self.depth -= 1;
                group
            }
            b'[' => {
                self.i += 1;
                // Folded before any negation, as Go's parseClass does.
                Ok(Ast::Class(self.class(fold)?))
            }
            b'.' => {
                self.i += 1;
                Ok(Ast::Dot)
            }
            b'^' | b'$' => Err("unsupported anchor".to_owned()),
            b'\\' => {
                self.i += 1;
                // A `\p{..}` class comes back folded (and negated after); a scalar is folded here.
                let mut k = self.escape(false, fold)?;
                if fold && k.single().is_some() {
                    k.add_folds();
                }
                Ok(Ast::Class(k))
            }
            _ => {
                let ch = self.next_char()?;
                Ok(Ast::Class(self.literal(ch as u32, fold)))
            }
        }
    }

    /// A group, after its `(`.
    fn group(&mut self, fold: bool) -> Result<Ast, String> {
        if self.peek() == Some(b'?') {
            let rest = &self.s[self.i..];
            if rest.starts_with(b"?:") {
                self.i += 2;
                let inner = self.alternation(fold)?;
                self.close_paren()?;
                return Ok(inner);
            }
            if rest.starts_with(b"?i:") {
                self.i += 3;
                let inner = self.alternation(true)?;
                self.close_paren()?;
                return Ok(inner);
            }
            return Err("unsupported group syntax".to_owned());
        }
        self.caps += 1;
        let k = self.caps;
        let inner = self.alternation(fold)?;
        self.close_paren()?;
        Ok(Ast::Capture(Box::new(inner), k))
    }

    fn close_paren(&mut self) -> Result<(), String> {
        if self.peek() == Some(b')') {
            self.i += 1;
            return Ok(());
        }
        Err("missing closing )".to_owned())
    }

    /// One escape after its backslash, as a class (a single scalar is a one-member class).
    fn escape(&mut self, in_class: bool, fold: bool) -> Result<Class, String> {
        let Some(c) = self.peek() else {
            return Err("trailing backslash at end of expression".to_owned());
        };
        self.i += 1;
        let scalar = |v: u32| -> Result<Class, String> {
            if char::from_u32(v).is_none() {
                return Err("invalid escape sequence".to_owned());
            }
            Ok(single(v))
        };
        match c {
            b'a' => scalar(7),
            b'f' => scalar(0x0c),
            b't' => scalar(9),
            b'n' => scalar(10),
            b'r' => scalar(13),
            b'v' => scalar(0x0b),
            b'0'..=b'7' => {
                if c != b'0' && !matches!(self.peek(), Some(b'0'..=b'7')) {
                    return Err("invalid escape sequence (backreference)".to_owned());
                }
                let mut v = u32::from(c - b'0');
                for _ in 0..2 {
                    match self.peek() {
                        Some(d @ b'0'..=b'7') => {
                            v = v * 8 + u32::from(d - b'0');
                            self.i += 1;
                        }
                        _ => break,
                    }
                }
                scalar(v)
            }
            b'x' => {
                if self.peek() == Some(b'{') {
                    let rest = &self.s[self.i + 1..];
                    let close = rest
                        .iter()
                        .position(|&b| b == b'}')
                        .ok_or("invalid escape sequence")?;
                    let hex = std::str::from_utf8(&rest[..close]).map_err(|e| e.to_string())?;
                    if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                        return Err("invalid escape sequence".to_owned());
                    }
                    let v = u32::from_str_radix(hex, 16).map_err(|e| e.to_string())?;
                    if v > 0x10_ffff {
                        return Err("invalid escape sequence".to_owned());
                    }
                    self.i += close + 2;
                    return scalar(v);
                }
                let hex = self
                    .s
                    .get(self.i..self.i + 2)
                    .and_then(|h| std::str::from_utf8(h).ok())
                    .filter(|h| h.bytes().all(|b| b.is_ascii_hexdigit()))
                    .ok_or("invalid escape sequence")?;
                let v = u32::from_str_radix(hex, 16).map_err(|e| e.to_string())?;
                self.i += 2;
                scalar(v)
            }
            b'p' | b'P' => {
                let negate_p = c == b'P';
                let name = if self.peek() == Some(b'{') {
                    let rest = &self.s[self.i + 1..];
                    let close = rest
                        .iter()
                        .position(|&b| b == b'}')
                        .ok_or("invalid character class range")?;
                    let name = std::str::from_utf8(&rest[..close])
                        .map_err(|e| e.to_string())?
                        .to_owned();
                    self.i += close + 2;
                    name
                } else {
                    let ch = self.next_char()?;
                    ch.to_string()
                };
                let (negate_name, name) = match name.strip_prefix('^') {
                    Some(n) => (true, n.to_owned()),
                    None => (false, name),
                };
                let ranges = unicode::category(&name)
                    .ok_or_else(|| format!("invalid character class range: \\p{{{name}}}"))?;
                let mut k = Class::default();
                k.extend(&ranges);
                k.normalize();
                // Folded before any negation, as Go's parseUnicodeClass does.
                if fold {
                    k.add_folds();
                }
                if negate_p != negate_name {
                    k.negate();
                }
                Ok(k)
            }
            b'd' | b's' | b'w' | b'D' | b'S' | b'W' => {
                // compileSplit rewrites these before compiling; one reaching here is refused.
                Err("unsupported Perl class".to_owned())
            }
            b'b' | b'B' | b'A' | b'z' | b'Q' | b'E' | b'C' | b'Z' => {
                Err("unsupported escape".to_owned())
            }
            _ if c.is_ascii_alphanumeric() => Err("invalid escape sequence".to_owned()),
            _ if c < 0x80 => scalar(u32::from(c)),
            _ => {
                // A non-ASCII scalar after a backslash: Go refuses it as an invalid escape.
                let _ = in_class;
                Err("invalid escape sequence".to_owned())
            }
        }
    }

    /// The body of `[...]` after its `[`.
    fn class(&mut self, fold: bool) -> Result<Class, String> {
        let mut k = Class::default();
        let mut negate = false;
        if self.peek() == Some(b'^') {
            negate = true;
            self.i += 1;
        }
        let mut first = true;
        loop {
            let Some(c) = self.peek() else {
                return Err("missing closing ]".to_owned());
            };
            if c == b']' && !first {
                self.i += 1;
                break;
            }
            if c == b'[' && self.s.get(self.i + 1) == Some(&b':') {
                return Err("unsupported POSIX class".to_owned());
            }
            first = false;
            let lo = self.class_item(fold)?;
            let Some(lo_single) = lo.single() else {
                k.extend(&lo.ranges);
                continue;
            };
            if self.peek() == Some(b'-') && self.s.get(self.i + 1).is_some_and(|&b| b != b']') {
                self.i += 1;
                let hi = self.class_item(fold)?;
                let Some(hi_single) = hi.single() else {
                    return Err("invalid character class range".to_owned());
                };
                if hi_single < lo_single {
                    return Err("invalid character class range".to_owned());
                }
                k.push(lo_single, hi_single);
            } else {
                k.push(lo_single, lo_single);
            }
        }
        k.normalize();
        if fold {
            k.add_folds();
        }
        if negate {
            k.negate();
        }
        Ok(k)
    }

    fn class_item(&mut self, fold: bool) -> Result<Class, String> {
        if self.peek() == Some(b'\\') {
            self.i += 1;
            return self.escape(true, fold);
        }
        let ch = self.next_char()?;
        Ok(single(ch as u32))
    }
}

impl Class {
    fn single(&self) -> Option<u32> {
        match self.ranges.as_slice() {
            [(lo, hi)] if lo == hi => Some(*lo),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Inst {
    Class(usize),
    Possessive(usize, u32, Option<u32>),
    Dot,
    Split(usize, usize),
    Jmp(usize),
    Save(usize),
    Match,
}

/// A compiled pattern.
#[derive(Clone, Debug)]
pub(super) struct Regex {
    prog: Vec<Inst>,
    classes: Vec<Class>,
    caps: usize,
    has_unbounded_possessive: bool,
}

/// Compiles `pattern`, refusing syntax this engine does not hold.
pub(super) fn compile(pattern: &str) -> Result<Regex, String> {
    let mut p = Parser {
        s: pattern.as_bytes(),
        i: 0,
        caps: 0,
        depth: 0,
    };
    let ast = p.alternation(false)?;
    if p.i < p.s.len() {
        return Err("unexpected )".to_owned());
    }
    check_repeat_budget(&ast, 1)?;
    let mut re = Regex {
        prog: Vec::new(),
        classes: Vec::new(),
        caps: p.caps,
        has_unbounded_possessive: false,
    };
    let mut class_ranges = 0_usize;
    re.prog.push(Inst::Save(0));
    re.emit(&ast, &mut class_ranges)?;
    re.prog.push(Inst::Save(1));
    re.prog.push(Inst::Match);
    if re.prog.len() > MAX_PROG_INSTS {
        return Err("compiled regex program too large".to_owned());
    }
    Ok(re)
}

fn check_repeat_budget(ast: &Ast, factor: u64) -> Result<(), String> {
    match ast {
        Ast::Empty | Ast::Class(_) | Ast::Dot | Ast::Possessive(_, _, _) => Ok(()),
        Ast::Concat(items) | Ast::Alt(items) => {
            for item in items {
                check_repeat_budget(item, factor)?;
            }
            Ok(())
        }
        Ast::Capture(sub, _) => check_repeat_budget(sub, factor),
        Ast::Repeat { sub, min, max, .. } => {
            let mult = u64::from(max.unwrap_or(*min).max(1));
            let next = factor.saturating_mul(mult);
            if next > MAX_REPEAT_PRODUCT {
                return Err("nested repetition count exceeds limit".to_owned());
            }
            check_repeat_budget(sub, next)
        }
    }
}

impl Regex {
    fn add_class(&mut self, class: &Class, class_ranges: &mut usize) -> Result<usize, String> {
        *class_ranges = class_ranges.saturating_add(class.ranges.len().max(1));
        if *class_ranges > MAX_CLASS_RANGES {
            return Err("compiled regex character classes too large".to_owned());
        }
        let mut compiled = class.clone();
        compiled.refresh_ascii();
        self.classes.push(compiled);
        Ok(self.classes.len() - 1)
    }

    fn emit(&mut self, ast: &Ast, class_ranges: &mut usize) -> Result<(), String> {
        if self.prog.len() > MAX_PROG_INSTS {
            return Err("compiled regex program too large".to_owned());
        }
        match ast {
            Ast::Empty => {}
            Ast::Class(k) => {
                let class = self.add_class(k, class_ranges)?;
                self.prog.push(Inst::Class(class));
            }
            Ast::Dot => self.prog.push(Inst::Dot),
            Ast::Concat(items) => {
                for item in items {
                    self.emit(item, class_ranges)?;
                }
            }
            Ast::Alt(alts) => {
                let mut jumps = Vec::new();
                for (n, alt) in alts.iter().enumerate() {
                    if n + 1 < alts.len() {
                        let split = self.prog.len();
                        self.prog.push(Inst::Split(split + 1, 0));
                        self.emit(alt, class_ranges)?;
                        jumps.push(self.prog.len());
                        self.prog.push(Inst::Jmp(0));
                        let next = self.prog.len();
                        self.prog[split] = Inst::Split(split + 1, next);
                    } else {
                        self.emit(alt, class_ranges)?;
                    }
                }
                let end = self.prog.len();
                for j in jumps {
                    self.prog[j] = Inst::Jmp(end);
                }
            }
            Ast::Repeat {
                sub,
                min,
                max,
                greedy,
            } => {
                for _ in 0..*min {
                    self.emit(sub, class_ranges)?;
                }
                match max {
                    None => {
                        let split = self.prog.len();
                        self.prog.push(Inst::Split(0, 0));
                        self.emit(sub, class_ranges)?;
                        self.prog.push(Inst::Jmp(split));
                        let out = self.prog.len();
                        self.prog[split] = if *greedy {
                            Inst::Split(split + 1, out)
                        } else {
                            Inst::Split(out, split + 1)
                        };
                    }
                    Some(max) => {
                        let mut splits = Vec::new();
                        for _ in *min..*max {
                            splits.push(self.prog.len());
                            self.prog.push(Inst::Split(0, 0));
                            self.emit(sub, class_ranges)?;
                        }
                        let out = self.prog.len();
                        for s in splits {
                            self.prog[s] = if *greedy {
                                Inst::Split(s + 1, out)
                            } else {
                                Inst::Split(out, s + 1)
                            };
                        }
                    }
                }
            }
            Ast::Possessive(k, min, max) => {
                self.has_unbounded_possessive |= max.is_none();
                let class = self.add_class(k, class_ranges)?;
                self.prog.push(Inst::Possessive(class, *min, *max));
            }
            Ast::Capture(sub, k) => {
                self.prog.push(Inst::Save(2 * k));
                self.emit(sub, class_ranges)?;
                self.prog.push(Inst::Save(2 * k + 1));
            }
        }
        if self.prog.len() > MAX_PROG_INSTS {
            return Err("compiled regex program too large".to_owned());
        }
        Ok(())
    }
}

/// Reusable matcher scratch across pretokenizer matches: eliminates per-match `HashSet`, `caps`,
/// and `stack` allocations. Positions `pos` are measured from byte 0 of the slice passed to
/// [`Regex::find_submatch_index_in`] (the current match offset in the pretokenizer), so typical
/// tokens stay within the dense `visited` window and only positions `>= window_len` spill to
/// `overflow_visited`.
#[derive(Default)]
pub(crate) struct RegexScratch {
    visited: Vec<u32>,
    generation: u32,
    overflow_visited: HashSet<u128, BuildHasherDefault<Fnv>>,
    pub(super) caps: Vec<Option<usize>>,
    stack: Vec<Job>,
    // Remember the most recent maximal run per unbounded repetition. Later
    // search starts inside that run can skip straight to its end.
    possessive_runs: Vec<Option<(usize, usize)>>,
    #[cfg(test)]
    pub(crate) overflow_spills: u64,
    #[cfg(test)]
    pub(crate) overflow_reset_work: u64,
    #[cfg(test)]
    pub(crate) pike_fallbacks: u64,
    #[cfg(test)]
    pub(crate) pike_peak_threads: usize,
}

impl RegexScratch {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    #[cfg(test)]
    pub(super) fn set_generation_for_test(&mut self, generation: u32) {
        self.generation = generation;
    }

    #[cfg(test)]
    pub(super) fn visited_len(&self) -> usize {
        self.visited.len()
    }

    #[cfg(test)]
    pub(super) fn visited_capacity(&self) -> usize {
        self.visited.capacity()
    }

    #[cfg(test)]
    pub(super) fn overflow_visited_len(&self) -> usize {
        self.overflow_visited.len()
    }

    fn begin_search(&mut self, prog_len: usize, cap_slots: usize, text_len: usize) -> (usize, u32) {
        let window_len = MAX_VISITED_CELLS
            .checked_div(prog_len)
            .unwrap_or(0)
            .min(VISITED_WINDOW_BYTES)
            .min(text_len.saturating_add(1));
        let needed = window_len * prog_len;
        if self.visited.len() < needed {
            if self.visited.capacity() < needed {
                let target_cap = needed.max(
                    self.visited
                        .capacity()
                        .saturating_mul(2)
                        .min(MAX_VISITED_CELLS),
                );
                self.visited.reserve_exact(target_cap - self.visited.len());
            }
            self.visited.resize(needed, 0);
        }
        if self.generation == u32::MAX {
            self.visited.fill(0);
            self.generation = 1;
        } else {
            self.generation += 1;
        }
        if !self.overflow_visited.is_empty() {
            // Replace instead of `.clear()` so resetting never walks a previously grown table's
            // retained capacity (O(1) drop + fresh empty set).
            self.overflow_visited = HashSet::default();
            #[cfg(test)]
            {
                let walked = u64::try_from(self.overflow_visited.capacity()).unwrap_or(u64::MAX);
                self.overflow_reset_work = self.overflow_reset_work.saturating_add(walked);
            }
        }
        self.caps.resize(cap_slots, None);
        (window_len, self.generation)
    }
}

/// Outcome of one backtracker attempt starting at `start`.
enum RunOutcome {
    Matched,
    NoMatch,
    Overflow,
}

impl Regex {
    pub(super) fn num_subexp(&self) -> usize {
        self.caps
    }

    #[cfg(test)]
    pub(super) fn prog_len(&self) -> usize {
        self.prog.len()
    }

    /// `MatchString`.
    pub(super) fn match_string(&self, s: &str) -> bool {
        let mut scratch = RegexScratch::new();
        self.find_submatch_index_in(s, &mut scratch)
    }

    /// Static NFA soundness check for zero-copy parallel cut-point pretokenization:
    /// returns `true` iff (1) no match of this regex can ever consume `'\n'` immediately followed
    /// by an ASCII letter (`A-Z`/`a-z`), and (2) every single ASCII letter matches `[0, 1]` at
    /// index 0 so no unmatched gap can extend into an ASCII letter.
    pub(super) fn safe_newline_letter_cut(&self) -> bool {
        let n = self.prog.len();
        let mut visited = vec![false; n];
        let mut queue: Vec<usize> = Vec::new();
        for (pc, inst) in self.prog.iter().enumerate() {
            match *inst {
                Inst::Class(ci) => {
                    if self.classes[ci].contains_ascii(b'\n') && pc + 1 < n && !visited[pc + 1] {
                        visited[pc + 1] = true;
                        queue.push(pc + 1);
                    }
                }
                Inst::Possessive(ci, _, max) => {
                    if max != Some(0) && self.classes[ci].contains_ascii(b'\n') {
                        if max != Some(1) && self.classes[ci].contains_ascii_letter() {
                            return false;
                        }
                        if pc + 1 < n && !visited[pc + 1] {
                            visited[pc + 1] = true;
                            queue.push(pc + 1);
                        }
                    }
                }
                Inst::Dot | Inst::Split(_, _) | Inst::Jmp(_) | Inst::Save(_) | Inst::Match => {}
            }
        }
        let mut head = 0;
        while head < queue.len() {
            let pc = queue[head];
            head += 1;
            match self.prog[pc] {
                Inst::Dot => return false,
                Inst::Class(ci) => {
                    if self.classes[ci].contains_ascii_letter() {
                        return false;
                    }
                }
                Inst::Possessive(ci, min, max) => {
                    if max != Some(0) && self.classes[ci].contains_ascii_letter() {
                        return false;
                    }
                    if min == 0 && pc + 1 < n && !visited[pc + 1] {
                        visited[pc + 1] = true;
                        queue.push(pc + 1);
                    }
                }
                Inst::Split(a, b) => {
                    if a < n && !visited[a] {
                        visited[a] = true;
                        queue.push(a);
                    }
                    if b < n && !visited[b] {
                        visited[b] = true;
                        queue.push(b);
                    }
                }
                Inst::Jmp(a) => {
                    if a < n && !visited[a] {
                        visited[a] = true;
                        queue.push(a);
                    }
                }
                Inst::Save(_) => {
                    if pc + 1 < n && !visited[pc + 1] {
                        visited[pc + 1] = true;
                        queue.push(pc + 1);
                    }
                }
                Inst::Match => {}
            }
        }
        let mut scratch = RegexScratch::new();
        for b in (b'A'..=b'Z').chain(b'a'..=b'z') {
            let buf = [b];
            let Ok(s) = std::str::from_utf8(&buf) else {
                return false;
            };
            if !self.find_submatch_index_in(s, &mut scratch)
                || scratch.caps.first().copied().flatten() != Some(0)
                || scratch.caps.get(1).copied().flatten() != Some(1)
            {
                return false;
            }
        }
        true
    }

    /// `FindStringSubmatchIndex` reusing `scratch`: stores the leftmost-first match's byte offsets
    /// in `scratch.caps` (`None` for a group that did not take part, Go's -1) and returns `true`
    /// when a match was found.
    pub(super) fn find_submatch_index_in(&self, s: &str, scratch: &mut RegexScratch) -> bool {
        let (window_len, stamp) =
            scratch.begin_search(self.prog.len(), 2 * (self.caps + 1), s.len());
        if self.has_unbounded_possessive {
            scratch.possessive_runs.resize(self.classes.len(), None);
            scratch.possessive_runs.fill(None);
        }
        let mut start = 0;
        loop {
            match self.run(s, start, window_len, stamp, scratch) {
                RunOutcome::Matched => return true,
                RunOutcome::NoMatch => {}
                RunOutcome::Overflow => {
                    // Release backtracker containers and finish in O(prog_len) memory
                    // via leftmost-first Pike-VM (#32).
                    #[cfg(test)]
                    {
                        scratch.pike_fallbacks = scratch.pike_fallbacks.saturating_add(1);
                    }
                    scratch.overflow_visited = HashSet::default();
                    scratch.stack.clear();
                    scratch.stack.shrink_to(1024);
                    return self.run_pike(s, start, scratch);
                }
            }
            let Some(c) = s[start..].chars().next() else {
                return false;
            };
            start += c.len_utf8();
        }
    }

    /// Direct Pike-VM entry point for differential tests against the backtracker.
    #[cfg(test)]
    pub(super) fn run_pike_for_test(&self, s: &str, scratch: &mut RegexScratch) -> bool {
        scratch.caps.resize(2 * (self.caps + 1), None);
        scratch.caps.fill(None);
        if self.has_unbounded_possessive {
            scratch.possessive_runs.resize(self.classes.len(), None);
            scratch.possessive_runs.fill(None);
        }
        self.run_pike(s, 0, scratch)
    }

    /// Leftmost-first Pike-VM fallback with bounded working memory regardless
    /// of input length. Possessive jumps stay in the priority-ordered thread
    /// list (`wait_until = Some(end)`) and are deduplicated by `(pc, end)`,
    /// preserving exact leftmost-first semantics while preventing thread
    /// accumulation on long runs.
    fn run_pike(&self, s: &str, start: usize, scratch: &mut RegexScratch) -> bool {
        struct PikeThread {
            pc: usize,
            caps: Vec<Option<usize>>,
            wait_until: Option<usize>,
        }
        type WaitingSet = HashSet<(usize, usize), BuildHasherDefault<Fnv>>;

        let prog_len = self.prog.len();
        let cap_slots = 2 * (self.caps + 1);
        let bytes = s.as_bytes();
        let mut clist: Vec<PikeThread> = Vec::new();
        let mut nlist: Vec<PikeThread> = Vec::new();
        let mut cur_waiting: WaitingSet = HashSet::default();
        let mut next_waiting: WaitingSet = HashSet::default();
        let mut seen: Vec<u32> = vec![0; prog_len];
        let mut cur_stamp = 1_u32;
        let mut matched: Option<Vec<Option<usize>>> = None;

        let add_thread = |list: &mut Vec<PikeThread>,
                          waiting: &mut WaitingSet,
                          seen: &mut [u32],
                          mark: u32,
                          pos: usize,
                          pc: usize,
                          caps: Vec<Option<usize>>,
                          possessive_runs: &mut [Option<(usize, usize)>]| {
            let mut work: Vec<(usize, Vec<Option<usize>>)> = vec![(pc, caps)];
            while let Some((pc, mut caps)) = work.pop() {
                if seen[pc] == mark {
                    continue;
                }
                seen[pc] = mark;
                match self.prog[pc] {
                    Inst::Jmp(a) => work.push((a, caps)),
                    Inst::Split(a, b) => {
                        work.push((b, caps.clone()));
                        work.push((a, caps));
                    }
                    Inst::Save(slot) => {
                        caps[slot] = Some(pos);
                        work.push((pc + 1, caps));
                    }
                    Inst::Possessive(class, min, max) => {
                        if let Some(end) =
                            self.possessive_end(s, pos, class, min, max, possessive_runs)
                        {
                            if end == pos {
                                work.push((pc + 1, caps));
                            } else if waiting.insert((pc + 1, end)) {
                                list.push(PikeThread {
                                    pc: pc + 1,
                                    caps,
                                    wait_until: Some(end),
                                });
                            }
                        }
                    }
                    Inst::Class(_) | Inst::Dot | Inst::Match => {
                        list.push(PikeThread {
                            pc,
                            caps,
                            wait_until: None,
                        });
                    }
                }
            }
        };

        let mut pos = start;
        loop {
            if matched.is_none() {
                add_thread(
                    &mut clist,
                    &mut cur_waiting,
                    &mut seen,
                    cur_stamp,
                    pos,
                    0,
                    vec![None; cap_slots],
                    &mut scratch.possessive_runs,
                );
            }
            #[cfg(test)]
            {
                scratch.pike_peak_threads = scratch.pike_peak_threads.max(clist.len());
            }
            if clist.is_empty() && matched.is_some() {
                break;
            }

            let next_char = s[pos..].chars().next();
            let next_pos = next_char.map_or(pos, |c| pos + c.len_utf8());
            let next_stamp = {
                let g = cur_stamp.wrapping_add(1);
                if g == 0 {
                    seen.fill(0);
                    1
                } else {
                    g
                }
            };

            nlist.clear();
            next_waiting.clear();
            for thread in clist.drain(..) {
                if let Some(end) = thread.wait_until {
                    if end == next_pos {
                        add_thread(
                            &mut nlist,
                            &mut next_waiting,
                            &mut seen,
                            next_stamp,
                            next_pos,
                            thread.pc,
                            thread.caps,
                            &mut scratch.possessive_runs,
                        );
                    } else if next_waiting.insert((thread.pc, end)) {
                        nlist.push(thread);
                    }
                    continue;
                }
                match self.prog[thread.pc] {
                    Inst::Match => {
                        matched = Some(thread.caps);
                        break;
                    }
                    Inst::Class(k) => {
                        let ok = if pos < bytes.len() && bytes[pos] < 0x80 {
                            self.classes[k].contains_ascii(bytes[pos])
                        } else {
                            next_char.is_some_and(|c| self.classes[k].contains(c))
                        };
                        if ok {
                            add_thread(
                                &mut nlist,
                                &mut next_waiting,
                                &mut seen,
                                next_stamp,
                                next_pos,
                                thread.pc + 1,
                                thread.caps,
                                &mut scratch.possessive_runs,
                            );
                        }
                    }
                    Inst::Dot => {
                        if next_char.is_some_and(|c| c != '\n') {
                            add_thread(
                                &mut nlist,
                                &mut next_waiting,
                                &mut seen,
                                next_stamp,
                                next_pos,
                                thread.pc + 1,
                                thread.caps,
                                &mut scratch.possessive_runs,
                            );
                        }
                    }
                    Inst::Split(_, _)
                    | Inst::Jmp(_)
                    | Inst::Save(_)
                    | Inst::Possessive(_, _, _) => {}
                }
            }
            std::mem::swap(&mut clist, &mut nlist);
            std::mem::swap(&mut cur_waiting, &mut next_waiting);
            cur_stamp = next_stamp;
            if next_char.is_none() {
                break;
            }
            pos = next_pos;
        }
        if let Some(caps) = matched {
            scratch.caps = caps;
            true
        } else {
            scratch.caps.fill(None);
            false
        }
    }

    fn possessive_end(
        &self,
        s: &str,
        mut pos: usize,
        class: usize,
        min: u32,
        max: Option<u32>,
        runs: &mut [Option<(usize, usize)>],
    ) -> Option<usize> {
        let matches = |&c: &char| self.classes[class].contains(c);
        for _ in 0..min {
            pos += s[pos..].chars().next().filter(matches)?.len_utf8();
        }
        if let Some(max) = max {
            for c in s[pos..]
                .chars()
                .take((max - min) as usize)
                .take_while(matches)
            {
                pos += c.len_utf8();
            }
            return Some(pos);
        }
        if let Some((start, end)) = runs[class]
            && (start..=end).contains(&pos)
        {
            return Some(end);
        }
        let start = pos;
        for c in s[pos..].chars().take_while(matches) {
            pos += c.len_utf8();
        }
        runs[class] = Some((start, pos));
        Some(pos)
    }

    fn run(
        &self,
        s: &str,
        start: usize,
        window_len: usize,
        stamp: u32,
        scratch: &mut RegexScratch,
    ) -> RunOutcome {
        let prog_len = self.prog.len();
        let bytes = s.as_bytes();
        scratch.stack.clear();
        scratch.caps.fill(None);
        scratch.stack.push(Job::Run(0, start));
        while let Some(job) = scratch.stack.pop() {
            let (mut pc, mut pos) = match job {
                Job::Restore(slot, old) => {
                    scratch.caps[slot] = old;
                    continue;
                }
                Job::Run(pc, pos) => (pc, pos),
            };
            loop {
                if pos < window_len {
                    let idx = pos * prog_len + pc;
                    if scratch.visited[idx] == stamp {
                        break;
                    }
                    scratch.visited[idx] = stamp;
                } else {
                    #[cfg(test)]
                    {
                        scratch.overflow_spills = scratch.overflow_spills.saturating_add(1);
                    }
                    // Both halves whole: no two (instruction, position) pairs share a key.
                    let key = (pc as u128) << 64 | pos as u128;
                    if !scratch.overflow_visited.insert(key) {
                        break;
                    }
                    if scratch.overflow_visited.len() > MAX_OVERFLOW_VISITED {
                        return RunOutcome::Overflow;
                    }
                }
                match self.prog[pc] {
                    Inst::Class(k) => {
                        if pos < bytes.len() {
                            let b = bytes[pos];
                            if b < 0x80 {
                                if self.classes[k].contains_ascii(b) {
                                    pos += 1;
                                    pc += 1;
                                    continue;
                                }
                                break;
                            }
                        }
                        match s[pos..].chars().next() {
                            Some(c) if self.classes[k].contains(c) => {
                                pos += c.len_utf8();
                                pc += 1;
                            }
                            _ => break,
                        }
                    }
                    Inst::Possessive(class, min, max) => {
                        let Some(end) = self.possessive_end(
                            s,
                            pos,
                            class,
                            min,
                            max,
                            &mut scratch.possessive_runs,
                        ) else {
                            break;
                        };
                        pos = end;
                        pc += 1;
                    }
                    Inst::Dot => {
                        if pos < bytes.len() {
                            let b = bytes[pos];
                            if b < 0x80 {
                                if b != b'\n' {
                                    pos += 1;
                                    pc += 1;
                                    continue;
                                }
                                break;
                            }
                        }
                        match s[pos..].chars().next() {
                            Some(c) if c != '\n' => {
                                pos += c.len_utf8();
                                pc += 1;
                            }
                            _ => break,
                        }
                    }
                    Inst::Split(a, b) => {
                        if scratch.stack.len() >= MAX_STACK_JOBS {
                            return RunOutcome::Overflow;
                        }
                        scratch.stack.push(Job::Run(b, pos));
                        pc = a;
                    }
                    Inst::Jmp(a) => pc = a,
                    Inst::Save(slot) => {
                        if scratch.stack.len() >= MAX_STACK_JOBS {
                            return RunOutcome::Overflow;
                        }
                        scratch.stack.push(Job::Restore(slot, scratch.caps[slot]));
                        scratch.caps[slot] = Some(pos);
                        pc += 1;
                    }
                    Inst::Match => return RunOutcome::Matched,
                }
            }
        }
        RunOutcome::NoMatch
    }

    /// Verifies that every compiled class's ASCII bitmap matches its range table for `0..=127`.
    #[cfg(test)]
    pub(super) fn verify_ascii_bitmaps(&self) -> bool {
        for class in &self.classes {
            for b in 0u8..128 {
                if class.contains_ascii(b) != class.contains_ranges_only(u32::from(b)) {
                    return false;
                }
            }
        }
        true
    }

    /// Reference base `8a605ca4ed` matcher (`HashSet<u128, Fnv>` per match, range binary search
    /// only): kept in `#[cfg(test)]` for differential parity and Linux timing comparison.
    #[cfg(test)]
    pub(super) fn reference_find_submatch_index(&self, s: &str) -> Option<Vec<Option<usize>>> {
        let mut runs = vec![None; self.classes.len()];
        let mut visited: HashSet<u128, BuildHasherDefault<Fnv>> = HashSet::default();
        let mut caps: Vec<Option<usize>> = vec![None; 2 * (self.caps + 1)];
        let mut stack: Vec<Job> = Vec::new();
        let mut start = 0;
        loop {
            stack.clear();
            caps.fill(None);
            stack.push(Job::Run(0, start));
            while let Some(job) = stack.pop() {
                let (mut pc, mut pos) = match job {
                    Job::Restore(slot, old) => {
                        caps[slot] = old;
                        continue;
                    }
                    Job::Run(pc, pos) => (pc, pos),
                };
                loop {
                    let key = (pc as u128) << 64 | pos as u128;
                    if !visited.insert(key) {
                        break;
                    }
                    match self.prog[pc] {
                        Inst::Class(k) => match s[pos..].chars().next() {
                            Some(c) if self.classes[k].contains_ranges_only(c as u32) => {
                                pos += c.len_utf8();
                                pc += 1;
                            }
                            _ => break,
                        },
                        Inst::Possessive(class, min, max) => {
                            let Some(end) = self.possessive_end(s, pos, class, min, max, &mut runs)
                            else {
                                break;
                            };
                            pos = end;
                            pc += 1;
                        }
                        Inst::Dot => match s[pos..].chars().next() {
                            Some(c) if c != '\n' => {
                                pos += c.len_utf8();
                                pc += 1;
                            }
                            _ => break,
                        },
                        Inst::Split(a, b) => {
                            stack.push(Job::Run(b, pos));
                            pc = a;
                        }
                        Inst::Jmp(a) => pc = a,
                        Inst::Save(slot) => {
                            stack.push(Job::Restore(slot, caps[slot]));
                            caps[slot] = Some(pos);
                            pc += 1;
                        }
                        Inst::Match => return Some(caps),
                    }
                }
            }
            let c = s[start..].chars().next()?;
            start += c.len_utf8();
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Job {
    Run(usize, usize),
    Restore(usize, Option<usize>),
}

/// FNV-1a over the sixteen bytes of a visited key.
#[derive(Debug)]
struct Fnv(u64);

impl Default for Fnv {
    fn default() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
}

impl Hasher for Fnv {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0100_0000_01b3);
        }
    }
}
