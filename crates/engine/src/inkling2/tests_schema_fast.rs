//! The fast structured-output core against the reference, without a
//! model: the vocabulary index (buckets, end tokens, empty pieces, longest
//! tokens), [`select_constrained_token_fast`] equal to
//! [`select_constrained_token`] on schema and frame states, toy grammars,
//! ties, `-0.0`, non-finite logits and pass boundaries, the forced bytes and
//! their stopping rules, draft checks and batch verification, and a mock
//! model decoding whole transcripts both ways (token by token through
//! [`AnswerGuide::pick`], and speculatively through [`SpeculativeGuide`])
//! with every token equal and the logit reads counted; the device's
//! greedy token against the reference's, guided rounds and drafts, and
//! the guided loop's transcripts (the device's argmax at each verified
//! row) equal to the reference's too. An ignored benchmark
//! times both selections on a 152,064-token vocabulary (`--release`).
#![forbid(unsafe_code)]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::arithmetic_side_effects,
    clippy::integer_division,
    reason = "test fixtures"
)]

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use slipstone_text::go_json;
use slipstone_text::parsers::inkling2::{
    INKLING_END, INKLING_END_SAMPLE, INKLING_MODEL, INKLING_TEXT, INKLING_THOUGHT, INKLING_TOOL,
    INKLING_TOOL_ERROR, INKLING_TOOL_TEXT,
};

use super::engine::speculate::{GuidedRound, gpu_greedy_is_reference, guided_drafts, guided_round};
use super::schema::{
    AnswerGuide, CompiledSchema, Constraint, SchemaStepper, select_constrained_token,
};
use super::schema_fast::{
    Advance, MAX_FORCED_BYTES, PASS_ROWS, SpecBatchOutcome, SpeculativeGuide, VocabIndex,
    allowed_first_bytes, forced_prefix_bytes, greedy_token, select_constrained_token_fast,
};

// ---- fixtures ----

/// Random numbers in the fixtures are below this.
// a range for random fixture numbers
const NUMBERS: usize = 100_000;

const fn mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = mix(self.0);
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn chance(&mut self, num: u64, den: u64) -> bool {
        self.next() % den < num
    }
}

const WORDS: &[&str] = &[
    "status",
    "ok",
    "error",
    "slot_0",
    "count",
    "items",
    "name",
    "args",
    "detail",
    "kind",
    "path",
    "value",
    "file",
    "true",
    "false",
    "null",
    "none",
    "many",
    "red",
    "green",
    "blue",
    "read_file",
    "search",
    "the",
    "answer",
    "is",
    "here",
    "main",
    "src",
    "lib",
    "rs",
    "query",
    "done",
];

const PUNCT: &[&str] = &[
    "{\"",
    "\":\"",
    "\",\"",
    "\"}",
    "},",
    "\":",
    "\"]",
    "[{\"",
    "\":[",
    "\"],\"",
    "\":{\"",
    "\",",
    ":\"",
    "\"",
    "{",
    "}",
    "[",
    "]",
    ",",
    ":",
    " ",
    "  ",
    "\n",
    "\n\n",
    "\":true",
    "\":false",
    "\":null",
    "\":0",
    "\":1",
    "e",
    "-",
    ".",
    "\\\"",
    "\\n",
    "é",
    "\u{4e2d}\u{6587}",
];

/// A byte-level vocabulary shaped like a real one: the 256 single bytes,
/// every Inkling 2 marker, JSON punctuation runs, the schemas' words (bare,
/// quoted, spaced), numbers, then random words, identifiers, CJK and
/// whitespace up to `n`; the last two ids are end tokens (empty), one id
/// is empty and not an end, and one piece is held twice.
fn vocab(n: usize, seed: u64) -> Vec<Vec<u8>> {
    let mut v: Vec<Vec<u8>> = (0..=255_u8).map(|b| vec![b]).collect();
    for m in [
        INKLING_MODEL,
        INKLING_TEXT,
        INKLING_THOUGHT,
        INKLING_TOOL,
        INKLING_TOOL_TEXT,
        INKLING_TOOL_ERROR,
        INKLING_END,
        INKLING_END_SAMPLE,
    ] {
        v.push(m.as_bytes().to_vec());
    }
    v.push(Vec::new()); // empty, not an end token
    v.push(b"status".to_vec()); // held twice (see WORDS)
    for p in PUNCT {
        v.push(p.as_bytes().to_vec());
    }
    for w in WORDS {
        v.push(w.as_bytes().to_vec());
        v.push(format!("\"{w}").into_bytes());
        v.push(format!("\"{w}\"").into_bytes());
        v.push(format!("{w}\"").into_bytes());
        v.push(format!(" {w}").into_bytes());
    }
    for i in 0..200 {
        v.push(i.to_string().into_bytes());
    }
    let mut r = Rng(seed);
    let letters = b"abcdefghijklmnopqrstuvwxyz";
    while v.len() < n - 2 {
        let kind = r.below(100);
        let len = 2 + r.below(8);
        let word: Vec<u8> = (0..len).map(|_| letters[r.below(26)]).collect();
        let p = match kind {
            0..45 => [b" ".as_slice(), &word].concat(),
            45..65 => word,
            65..72 => {
                let mut w = word;
                w[0] = w[0].to_ascii_uppercase();
                [b" ".as_slice(), &w].concat()
            }
            72..84 => {
                let c = char::from_u32(0x4e00 + r.below(0x5000) as u32).unwrap();
                let mut s = String::new();
                s.push(c);
                if r.chance(1, 2) {
                    s.push(char::from_u32(0x4e00 + r.below(0x5000) as u32).unwrap());
                }
                s.into_bytes()
            }
            84..89 => [b"_".as_slice(), &word].concat(),
            89..92 => r.below(NUMBERS).to_string().into_bytes(),
            92..96 => {
                let runs: &[&[u8]] = &[b"\n", b"  ", b"    ", b"\n\n", b"\t", b" \n"];
                runs[r.below(runs.len())].to_vec()
            }
            _ => [b"\"".as_slice(), &word].concat(),
        };
        v.push(p);
    }
    v.push(Vec::new());
    v.push(Vec::new());
    v
}

fn eos_of(n: usize) -> impl Fn(u32) -> bool + Copy {
    let a = (n - 2) as u32;
    move |t| t == a || t == a + 1
}

fn id_of(v: &[Vec<u8>], piece: &str) -> u32 {
    v.iter().position(|p| p == piece.as_bytes()).unwrap() as u32
}

fn compile(schema: &str) -> Arc<CompiledSchema> {
    Arc::new(CompiledSchema::compile(&go_json::parse(schema).unwrap()).unwrap())
}

fn stepper(schema: &str) -> SchemaStepper {
    SchemaStepper::new(compile(schema))
}

fn guide_of(schema: &str, tools: &[&str], suppress: bool, prompt: &str) -> AnswerGuide {
    let tools: Vec<String> = tools.iter().map(|t| (*t).to_owned()).collect();
    AnswerGuide::new(&compile(schema), &tools, suppress, prompt).unwrap()
}

/// A one-field reply schema (one string slot).
const REPLY: &str = r#"{"type":"object","properties":{"slot_0":{"type":"string"}},"required":["slot_0"],"additionalProperties":false}"#;
const STATUS: &str = r#"{"type":"object","properties":{"status":{"enum":["ok","error"]},"count":{"type":"integer"},"items":{"type":"array","items":{"type":"string"},"maxItems":3}},"required":["status","count"],"additionalProperties":false}"#;
const NESTED: &str = r#"{"type":"object","properties":{"detail":{"type":"object","properties":{"kind":{"const":"file"},"path":{"type":"string","maxLength":24}},"required":["kind","path"],"additionalProperties":false},"ok":{"type":"boolean"}},"required":["detail","ok"],"additionalProperties":false}"#;
const UNION: &str = r#"{"type":"object","properties":{"value":{"anyOf":[{"type":"integer"},{"enum":["none","many"]},{"type":"null"}]}},"required":["value"],"additionalProperties":false}"#;
const COLOURS: &str =
    r#"{"type":"array","items":{"enum":["red","green","blue"]},"minItems":1,"maxItems":4}"#;
const OPEN: &str = r#"{"type":"object"}"#;
const NUMBER: &str = r#"{"type":"number"}"#;

const SCHEMAS: [&str; 7] = [REPLY, STATUS, NESTED, UNION, COLOURS, OPEN, NUMBER];

const BOUNDARY: &str = "<|message_user|><|content_text|>hi<|end_message|>";
const TOOLS: [&str; 2] = ["read_file", "search"];

fn words(r: &mut Rng, n: usize) -> String {
    let extra = [
        "a \\\"q\\\" b",
        "line\\nnext",
        "caf\u{e9}",
        "\u{4e2d}\u{6587}",
        "x_1",
    ];
    (0..n)
        .map(|_| {
            if r.chance(1, 8) {
                extra[r.below(extra.len())].to_owned()
            } else {
                WORDS[r.below(WORDS.len())].to_owned()
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// A valid compact value of `schema` (one of [`SCHEMAS`]).
fn instance(schema: &str, r: &mut Rng) -> String {
    let n = 1 + r.below(4);
    let v = match schema {
        REPLY => format!("{{\"slot_0\":\"{}\"}}", words(r, n)),
        STATUS => {
            let s = ["ok", "error"][r.below(2)];
            let items: Vec<String> = (0..r.below(4))
                .map(|_| format!("\"{}\"", words(r, 1)))
                .collect();
            if r.chance(1, 2) {
                format!(
                    "{{\"status\":\"{s}\",\"count\":{},\"items\":[{}]}}",
                    r.below(500),
                    items.join(",")
                )
            } else {
                format!("{{\"count\":-{},\"status\":\"{s}\"}}", 1 + r.below(9))
            }
        }
        NESTED => format!(
            "{{\"detail\":{{\"kind\":\"file\",\"path\":\"src/{}.rs\"}},\"ok\":{}}}",
            ["main", "lib", "x"][r.below(3)],
            ["true", "false"][r.below(2)]
        ),
        UNION => {
            let v = match r.below(3) {
                0 => r.below(NUMBERS).to_string(),
                1 => ["\"none\"", "\"many\""][r.below(2)].to_owned(),
                _ => "null".to_owned(),
            };
            format!("{{\"value\":{v}}}")
        }
        COLOURS => {
            let c: Vec<&str> = (0..n)
                .map(|_| ["\"red\"", "\"green\"", "\"blue\""][r.below(3)])
                .collect();
            format!("[{}]", c.join(","))
        }
        OPEN => format!(
            "{{\"query\":\"{}\",\"n\":[1,2.5,{{\"x\":null}}],\"ok\":true}}",
            words(r, n)
        ),
        _ => format!("{}.{}e-{}", r.below(1000), r.below(100), r.below(9)),
    };
    let mut s = stepper(schema);
    assert!(
        s.advance_bytes(v.as_bytes()).is_ok() && s.is_complete(),
        "{schema}: {v}"
    );
    v
}

/// Logits for the equality checks: quantised (ties, `+0.0` and `-0.0`),
/// with non-finite values (`mode` 1), mostly non-finite (2), all
/// non-finite (3), or a width other than the vocabulary's (4, 5).
fn logits(n: usize, mode: u32, r: &mut Rng) -> Vec<f32> {
    let width = match mode {
        4 => n - 37,
        5 => n + 11,
        _ => n,
    };
    let mut l: Vec<f32> = (0..width)
        .map(|_| {
            let q = (r.below(33) as f32).mul_add(0.25, -4.0);
            if q == 0.0 && r.chance(1, 2) { -0.0 } else { q }
        })
        .collect();
    let odd = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -f32::NAN];
    match mode {
        1 => {
            for _ in 0..20 {
                let i = r.below(width);
                l[i] = odd[r.below(4)];
            }
        }
        2 => {
            for (i, x) in l.iter_mut().enumerate() {
                if i % 97 != 0 {
                    *x = odd[i % 4];
                }
            }
        }
        3 => {
            for (i, x) in l.iter_mut().enumerate() {
                *x = odd[i % 4];
            }
        }
        _ => {}
    }
    l
}

fn same<C: Constraint + ?Sized>(
    c: &C,
    l: &[f32],
    v: &[Vec<u8>],
    index: &VocabIndex,
    what: &str,
) -> Option<u32> {
    let want = select_constrained_token(c, l, v, eos_of(v.len()));
    let got = select_constrained_token_fast(c, l, index);
    assert_eq!(got, want, "{what}");
    want
}

// ---- the index ----

#[test]
fn the_index_buckets_every_piece_by_its_first_byte() {
    let n = 3000;
    let v = vocab(n, 7);
    let eos = eos_of(n);
    let index = VocabIndex::new(&v, eos).unwrap();
    assert_eq!(index.width(), n);
    assert_eq!(index.end_tokens(), &[(n - 2) as u32, (n - 1) as u32]);
    let mut seen = vec![0_u32; n];
    for b in 0..=u8::MAX {
        let ids = index.bucket(b);
        assert!(ids.windows(2).all(|w| w[0] < w[1]), "ascending");
        for &t in ids {
            assert_eq!(v[t as usize].first(), Some(&b));
            seen[t as usize] += 1;
        }
    }
    for (t, p) in v.iter().enumerate() {
        let want = u32::from(!p.is_empty() && !eos(t as u32));
        assert_eq!(
            seen[t], want,
            "token {t} bucketed once, unless empty or an end"
        );
        assert_eq!(index.piece(t as u32), Some(p.as_slice()));
    }
    let empty = id_of(&v, "");
    assert!(!index.is_eos(empty) && index.is_eos((n - 1) as u32));
    assert_eq!(index.piece(n as u32), None);
    let fb = index.first_bytes();
    assert_eq!(fb, [u64::MAX; 4], "every single byte is a token");
    // Ids past the pieces: legal only as end tokens of a wider index.
    let wide = VocabIndex::with_width(&v, n + 5, |t| eos(t) || t == (n + 3) as u32).unwrap();
    assert_eq!(wide.width(), n + 5);
    assert!(wide.is_eos((n + 3) as u32));
    assert!(index.heap_bytes() > 0 && index.heap_bytes() < 16 * n * 4);
}

#[test]
fn longest_tokens_spell_forced_bytes() {
    let v = vocab(3000, 7);
    let index = VocabIndex::new(&v, eos_of(v.len())).unwrap();
    let first_status = id_of(&v, "status");
    assert_eq!(
        index.longest_prefix_token(b"status:"),
        Some((first_status, 6)),
        "the lowest id among equal pieces"
    );
    assert_eq!(
        index.longest_prefix_token(b"\"slot_0\":\"x"),
        Some((id_of(&v, "\"slot_0\""), 8))
    );
    assert_eq!(index.longest_prefix_token(b""), None);
    let forced = format!("{INKLING_MODEL}{INKLING_TEXT}{{\"slot_0\":\"");
    let toks = index.encode_forced_prefix(forced.as_bytes(), 16);
    assert_eq!(
        toks,
        vec![
            id_of(&v, INKLING_MODEL),
            id_of(&v, INKLING_TEXT),
            id_of(&v, "{\""),
            id_of(&v, "slot_0\""),
            id_of(&v, ":\""),
        ]
    );
    let spelled: Vec<u8> = toks.iter().flat_map(|&t| v[t as usize].clone()).collect();
    assert_eq!(spelled, forced.as_bytes());
    assert_eq!(index.encode_forced_prefix(forced.as_bytes(), 2).len(), 2);
}

// ---- the selection ----

/// The reference's own argmax rule, as `select_constrained_token` writes it.
fn reference_argmax(l: &[f32]) -> Option<u32> {
    l.iter()
        .enumerate()
        .filter(|(_, x)| x.is_finite())
        .min_by(|a, b| b.1.total_cmp(a.1).then(a.0.cmp(&b.0)))
        .map(|(i, _)| i as u32)
}

#[test]
fn the_greedy_token_is_the_reference_argmax() {
    let mut r = Rng(37);
    let pool = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.5,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MAX,
        f32::MIN,
    ];
    for len in 0..80 {
        for _ in 0..60 {
            let l: Vec<f32> = (0..len).map(|_| pool[r.below(pool.len())]).collect();
            assert_eq!(greedy_token(&l), reference_argmax(&l), "{l:?}");
        }
    }
    // A +0.0 after a -0.0 in a later chunk, and only zeros.
    let mut l = vec![-0.0_f32; 50];
    assert_eq!(greedy_token(&l), Some(0));
    l[37] = 0.0;
    assert_eq!(greedy_token(&l), Some(37));
    l[3] = f32::MIN_POSITIVE;
    assert_eq!(greedy_token(&l), Some(3));
    assert_eq!(greedy_token(&[f32::NAN; 40]), None);
    assert_eq!(greedy_token(&[]), None);
    for mode in 0..6 {
        let l = logits(3000, mode, &mut r);
        assert_eq!(greedy_token(&l), reference_argmax(&l), "mode {mode}");
    }
}

#[test]
fn fast_selection_equals_the_reference_on_schema_states() {
    let n = 3000;
    let v = vocab(n, 11);
    let index = VocabIndex::new(&v, eos_of(n)).unwrap();
    let mut r = Rng(3);
    let mut constrained = 0;
    for schema in SCHEMAS {
        for _ in 0..2 {
            let text = instance(schema, &mut r);
            let mut s = stepper(schema);
            for (at, b) in text.bytes().enumerate() {
                if at % 3 == 0 {
                    for mode in 0..6 {
                        let l = logits(n, mode, &mut r);
                        let top = greedy_token(&l);
                        same(&s, &l, &v, &index, &format!("{schema} at {at} mode {mode}"));
                        let piece = top.and_then(|t| v.get(t as usize));
                        if piece.is_none_or(|p| p.is_empty() || !s.can_advance_bytes(p)) {
                            constrained += 1;
                        }
                    }
                }
                s.advance_bytes(&[b]).unwrap();
            }
            // Whole: the end tokens join the candidates.
            for mode in 0..6 {
                let l = logits(n, mode, &mut r);
                same(&s, &l, &v, &index, &format!("{schema} whole mode {mode}"));
            }
        }
    }
    assert!(constrained > 200, "{constrained} steps bent by the schema");
}

#[test]
fn fast_selection_equals_the_reference_in_every_frame() {
    let n = 3000;
    let v = vocab(n, 13);
    let index = VocabIndex::new(&v, eos_of(n)).unwrap();
    let mut r = Rng(5);
    for plan in plans(&mut r, 24) {
        let mut g = plan.guide();
        for (at, b) in plan.script.iter().enumerate() {
            if at % 4 == 0 {
                let l = logits(n, (at % 6) as u32, &mut r);
                same(&g, &l, &v, &index, &format!("{} at {at}", plan.name));
            }
            assert!(
                g.advance(&[*b]),
                "{} refused its own script at {at}",
                plan.name
            );
        }
        let l = logits(n, 0, &mut r);
        let t = same(&g, &l, &v, &index, plan.name);
        assert!(
            t.is_some(),
            "{}: a token once whole (the end, or a longer number)",
            plan.name
        );
    }
}

/// A prefix-closed toy grammar: the text so far plus a token must begin
/// one of `words`; whole when `complete`.
struct Words {
    spell: Vec<Vec<u8>>,
    typed: Vec<u8>,
    complete: bool,
}

impl Constraint for Words {
    fn can_advance_bytes(&self, bytes: &[u8]) -> bool {
        let text = [self.typed.as_slice(), bytes].concat();
        self.spell.iter().any(|w| w.starts_with(&text))
    }
    fn is_complete(&self) -> bool {
        self.complete
    }
}

fn toy(words: &[&str], complete: bool) -> Words {
    Words {
        spell: words.iter().map(|w| w.as_bytes().to_vec()).collect(),
        typed: Vec::new(),
        complete,
    }
}

/// Logits from words: numbers, `nan`, `inf`, `-inf`, `-0`.
fn ls(text: &str) -> Vec<f32> {
    text.split_whitespace()
        .map(|w| match w {
            "nan" => f32::NAN,
            "inf" => f32::INFINITY,
            "-inf" => f32::NEG_INFINITY,
            "-0" => -0.0,
            _ => w.parse().unwrap(),
        })
        .collect()
}

#[test]
fn ties_zeros_non_finite_and_the_end_token_as_the_reference() {
    let v: Vec<Vec<u8>> = ["a", "ab", "b", "abc", "", "zz", "a", "", ""]
        .iter()
        .map(|s| s.as_bytes().to_vec())
        .collect();
    let eos = |t: u32| t == 7 || t == 8;
    let index = VocabIndex::new(&v, eos).unwrap();
    let abc = toy(&["abc"], false);
    let whole = toy(&["abc"], true);
    let done = toy(&[], true);
    let cases: [(&Words, &str, Option<u32>, &str); 16] = [
        // The argmax "b" is illegal, the empty piece and "zz" too; then
        // "a", "ab", "abc" and "a" (6) tie: the lowest id.
        (&abc, "1 1 9 1 9 9 1 0 0", Some(0), "tie by id"),
        (&abc, "-0 0 5 -0 0 5 0 0 0", Some(1), "+0 before -0"),
        // Only non-finite legal logits: the lowest legal id.
        (&abc, "nan inf 3 -inf 1 2 nan 0 0", Some(0), "non-finite"),
        (&abc, "nan 0.5 3 inf 1 2 nan 0 0", Some(1), "finite first"),
        (
            &abc,
            "0 0 0 inf 0 0 0 0 0",
            Some(0),
            "+inf is never the argmax",
        ),
        // The end tokens only once whole; then by logit, ties by id.
        (&abc, "0 0 0 0 0 0 0 7 7", Some(0), "no end before whole"),
        (&whole, "0 0 0 0 0 0 0 7 7", Some(7), "end by id"),
        (&whole, "0 0 0 0 0 0 0 7 8", Some(8), "end by logit"),
        (
            &whole,
            "0 0 0 0 0 0 0 nan nan",
            Some(0),
            "finite before end",
        ),
        (
            &done,
            "9 9 9 9 9 9 9 nan inf",
            Some(7),
            "only ends, non-finite",
        ),
        // Nothing legal; the empty piece (4) never.
        (&toy(&[], false), "1 1 1 1 1 1 1 1 1", None, "nothing legal"),
        (
            &toy(&["q"], false),
            "1 1 1 1 1 1 1 1 1",
            None,
            "no token spells it",
        ),
        // Logits shorter than the vocabulary: ids past them are no candidates.
        (&abc, "nan nan 1", Some(0), "short logits"),
        (&whole, "1 2 3 4 5 9 0.5", Some(3), "short of the ends"),
        (&abc, "", None, "no logits"),
        (&done, "1 1 1 1 1 1 1", None, "the ends past the logits"),
    ];
    for (c, l, want, what) in cases {
        let l = ls(l);
        assert_eq!(
            select_constrained_token(c, &l, &v, eos),
            want,
            "reference: {what}"
        );
        assert_eq!(
            select_constrained_token_fast(c, &l, &index),
            want,
            "fast: {what}"
        );
    }
}

#[test]
fn passes_reach_past_many_illegal_candidates_and_tie_at_their_bounds() {
    // 5 * PASS_ROWS tokens "xN" that the grammar refuses past "x", all tied,
    // then the one legal token "xy" tied with them at the highest id.
    let mut v: Vec<Vec<u8>> = vec![b"q".to_vec()];
    for i in 0..5 * PASS_ROWS {
        v.push(format!("x{i}").into_bytes());
    }
    v.push(b"xy".to_vec());
    v.push(Vec::new());
    let n = v.len();
    let eos = |t: u32| t as usize == n - 1;
    let index = VocabIndex::new(&v, eos).unwrap();
    let c = toy(&["xyz"], false);
    let mut l = vec![2.0_f32; n];
    l[0] = 9.0; // the illegal argmax
    let want = Some((n - 2) as u32);
    assert_eq!(select_constrained_token(&c, &l, &v, eos), want);
    assert_eq!(select_constrained_token_fast(&c, &l, &index), want);
    // Falling logits instead: the legal one last by rank.
    for (i, x) in l.iter_mut().enumerate().skip(1) {
        *x = 100.0 - i as f32 * 0.5;
    }
    assert_eq!(select_constrained_token(&c, &l, &v, eos), want);
    assert_eq!(select_constrained_token_fast(&c, &l, &index), want);
    // And exactly PASS_ROWS illegal ahead of it.
    let mut l = vec![-50.0_f32; n];
    l[0] = 9.0;
    for x in l.iter_mut().skip(1).take(PASS_ROWS) {
        *x = 3.0;
    }
    l[n - 2] = 3.0;
    assert_eq!(select_constrained_token_fast(&c, &l, &index), want);
    assert_eq!(select_constrained_token(&c, &l, &v, eos), want);
}

#[test]
fn toy_grammars_on_random_logits_match() {
    let n = 3000;
    let v = vocab(n, 17);
    let index = VocabIndex::new(&v, eos_of(n)).unwrap();
    let mut r = Rng(19);
    let grammars = [
        toy(&["\"status\":\"ok\"", "\"slot_0\""], false),
        toy(&[" the answer", " then"], false),
        toy(&["read_file", "search"], true),
        toy(&["\u{4e2d}\u{6587}"], false),
        toy(&["12", "1999"], true),
        toy(&["<|message_model|><|content_text|>"], false),
        toy(&[], true),
    ];
    for (k, g) in grammars.iter().enumerate() {
        for mode in 0..6 {
            for _ in 0..4 {
                let l = logits(n, mode, &mut r);
                same(g, &l, &v, &index, &format!("grammar {k} mode {mode}"));
            }
        }
    }
}

// ---- forced bytes ----

#[test]
fn forced_bytes_follow_a_single_legal_byte() {
    let mut s = stepper(REPLY);
    assert!(
        forced_prefix_bytes(&s).is_empty(),
        "'{{' or whitespace first"
    );
    s.advance_bytes(b"{\"").unwrap();
    assert_eq!(forced_prefix_bytes(&s), b"slot_0\"");
    s.advance_bytes(b"slot_0\":").unwrap();
    assert!(forced_prefix_bytes(&s).is_empty(), "'\"' or whitespace");

    let mut s = stepper(NESTED);
    s.advance_bytes(b"{\"detail\":{\"kind\":\"").unwrap();
    assert_eq!(forced_prefix_bytes(&s), b"file\"");
    let mut s = stepper(STATUS);
    s.advance_bytes(b"{\"").unwrap();
    assert!(forced_prefix_bytes(&s).is_empty(), "any key order");
    s.advance_bytes(b"st").unwrap();
    assert_eq!(forced_prefix_bytes(&s), b"atus\"");

    // Whole stops it, though one byte more is legal: 1 or 12.
    let mut s = stepper(r#"{"enum":[1,12]}"#);
    s.advance_bytes(b"1").unwrap();
    assert!(s.is_complete() && s.can_advance_bytes(b"2"));
    assert_eq!(
        allowed_first_bytes(&s)
            .iter()
            .map(|w| w.count_ones())
            .sum::<u32>(),
        1
    );
    assert!(
        forced_prefix_bytes(&s).is_empty(),
        "whole: the end is a choice"
    );

    // Bounded.
    let long = "a".repeat(100);
    let mut s = stepper(&format!(r#"{{"const":"{long}"}}"#));
    s.advance_bytes(b"\"").unwrap();
    assert_eq!(
        forced_prefix_bytes(&s),
        "a".repeat(MAX_FORCED_BYTES).as_bytes()
    );

    // The frames: after a thought with no tools, the answer frame.
    let mut g = guide_of(REPLY, &[], false, BOUNDARY);
    assert_eq!(forced_prefix_bytes(&g), b"<|message_model|><|content_t");
    assert!(g.advance(format!("{INKLING_MODEL}{INKLING_THOUGHT}hm{INKLING_END}").as_bytes()));
    assert_eq!(
        forced_prefix_bytes(&g),
        format!("{INKLING_MODEL}{INKLING_TEXT}").as_bytes()
    );
    let g = guide_of(REPLY, &TOOLS, true, BOUNDARY);
    assert_eq!(
        forced_prefix_bytes(&g),
        INKLING_MODEL.as_bytes(),
        "then a choice"
    );
    let mut g = guide_of(REPLY, &TOOLS, true, BOUNDARY);
    assert!(g.advance(format!("{INKLING_MODEL}read_file{INKLING_TOOL}{{\"name\":\"").as_bytes()));
    assert_eq!(forced_prefix_bytes(&g), b"read_file\"");
    let g = guide_of(
        REPLY,
        &[],
        false,
        &format!("{BOUNDARY}{INKLING_MODEL}{INKLING_THOUGHT}"),
    );
    assert!(forced_prefix_bytes(&g).is_empty(), "a thought is free");
}

#[test]
fn forced_drafts_are_tokens_the_guide_takes() {
    let n = 3000;
    let v = vocab(n, 7);
    let index = VocabIndex::new(&v, eos_of(n)).unwrap();
    let mut g = guide_of(REPLY, &[], true, BOUNDARY);
    assert!(g.advance(format!("{INKLING_MODEL}{INKLING_TEXT}{{\"").as_bytes()));
    let spec = SpeculativeGuide::new(g);
    let d = spec.forced_draft_tokens(&index, 8);
    assert_eq!(d, vec![id_of(&v, "slot_0\"")]);
    assert_eq!(spec.check_draft_tokens(&d, &index), d.len());
    let spec = SpeculativeGuide::new(guide_of(REPLY, &[], true, BOUNDARY));
    assert_eq!(
        spec.forced_draft_tokens(&index, 8),
        vec![id_of(&v, INKLING_MODEL), id_of(&v, INKLING_TEXT)]
    );
    assert_eq!(spec.forced_draft_tokens(&index, 1).len(), 1);
}

// ---- drafts and batches ----

#[test]
fn drafts_are_checked_and_batches_stop_at_the_first_refusal() {
    let n = 3000;
    let v = vocab(n, 7);
    let index = VocabIndex::new(&v, eos_of(n)).unwrap();
    let end = (n - 2) as u32;
    let t = |s: &str| id_of(&v, s);
    let answer = format!("{BOUNDARY}{INKLING_MODEL}{INKLING_TEXT}");
    let spec = SpeculativeGuide::new(guide_of(REPLY, &[], false, &answer));
    let good = [
        t("{\""),
        t("slot_0"),
        t("\":\""),
        t(" the"),
        t("\"}"),
        end,
        t("x"),
    ];
    assert_eq!(
        spec.check_draft_tokens(&good, &index),
        6,
        "through the end token"
    );
    let bad = [t("{\""), t("slot_0"), t("\",\""), t("\"}")];
    assert_eq!(spec.check_draft_tokens(&bad, &index), 2);
    assert_eq!(
        spec.check_draft_tokens(&[end], &index),
        0,
        "no end before whole"
    );
    assert_eq!(
        spec.check_draft_tokens(&[t("")], &index),
        0,
        "an empty piece never"
    );
    assert_eq!(
        spec.check_draft_tokens(&[n as u32 + 3], &index),
        0,
        "past the vocabulary"
    );

    let mut s = spec.clone();
    assert_eq!(
        s.verify_greedy_batch(&bad, &index),
        SpecBatchOutcome::NeedConstrained { accepted_prefix: 2 }
    );
    assert!(s.can_advance_bytes(b"\":\"") && !s.can_advance_bytes(b"\","));
    assert_eq!(
        s.verify_greedy_batch(&[t("\":\""), t(" the")], &index),
        SpecBatchOutcome::AllAccepted {
            count: 2,
            finished: false
        }
    );
    assert_eq!(
        s.verify_greedy_batch(&[t("\"}"), end, t("x"), t("y")], &index),
        SpecBatchOutcome::AllAccepted {
            count: 2,
            finished: true
        }
    );
    assert!(s.is_complete());
    assert_eq!(
        spec.clone().verify_greedy_batch(&[], &index),
        SpecBatchOutcome::AllAccepted {
            count: 0,
            finished: false
        }
    );

    // pick_fast is the reference's pick.
    let mut r = Rng(23);
    let mut a = guide_of(STATUS, &TOOLS, false, BOUNDARY);
    let mut b = SpeculativeGuide::new(a.clone());
    for step in 0..60 {
        let l = logits(n, (step % 3) as u32, &mut r);
        let want = a.pick(&l, &v, eos_of(n));
        assert_eq!(b.pick_fast(&l, &index), want, "step {step}");
        if want.is_none_or(eos_of(n)) {
            break;
        }
    }
}

// ---- whole transcripts against a mock model ----

#[derive(Clone)]
struct Plan {
    name: &'static str,
    schema: &'static str,
    tools: &'static [&'static str],
    suppress: bool,
    prompt: String,
    /// The output the mock model means to write (then the end token).
    script: Vec<u8>,
    /// Where the thought's text starts and ends in `script`, if any.
    thought: Option<(usize, usize)>,
}

impl Plan {
    fn guide(&self) -> AnswerGuide {
        guide_of(self.schema, self.tools, self.suppress, &self.prompt)
    }
}

fn plans(r: &mut Rng, count: usize) -> Vec<Plan> {
    (0..count)
        .map(|k| {
            let schema = SCHEMAS[k % SCHEMAS.len()];
            let value = instance(schema, r);
            let k = 2 + r.below(12);
            let thought = format!("Think{}", words(r, k).replace('\\', ""))
                .replace('<', "");
            let open = format!("{BOUNDARY}{INKLING_MODEL}{INKLING_THOUGHT}");
            let answer = format!("{BOUNDARY}{INKLING_MODEL}{INKLING_TEXT}");
            let text = format!("{INKLING_MODEL}{INKLING_TEXT}{value}");
            let think = format!("{INKLING_MODEL}{INKLING_THOUGHT}");
            let tool = TOOLS[r.below(2)];
            let call = format!(
                "{INKLING_MODEL}{tool}{INKLING_TOOL}{{\"name\":\"{tool}\",\"args\":{{\"path\":\"src/{}.rs\",\"n\":{}}}}}{INKLING_END}",
                WORDS[r.below(WORDS.len())],
                r.below(50)
            );
            let (name, tools, suppress, prompt, script, thought): (_, &[&str], _, _, String, _) =
                match k % 5 {
                    0 => {
                        let s = format!("{think}{thought}{INKLING_END}{text}");
                        let at = think.len();
                        ("thought then answer", &[], false, BOUNDARY.to_owned(), s, Some((at, at + thought.len())))
                    }
                    1 => ("answer, effort none", &[], true, BOUNDARY.to_owned(), text, None),
                    2 => {
                        let s = format!("{thought}{INKLING_END}{text}");
                        ("in a thought", &[], false, open, s, Some((0, thought.len())))
                    }
                    3 => ("in the answer frame", &[], false, answer, value, None),
                    _ => {
                        let s = format!("{think}{thought}{INKLING_END}{call}");
                        let at = think.len();
                        ("thought then a tool call", &TOOLS, false, BOUNDARY.to_owned(), s, Some((at, at + thought.len())))
                    }
                };
            let plan = Plan {
                name,
                schema,
                tools: if tools.is_empty() { &[] } else { &TOOLS },
                suppress,
                prompt,
                script: script.into_bytes(),
                thought,
            };
            let mut g = plan.guide();
            assert!(g.advance(&plan.script) && g.is_complete(), "{name}: its own script");
            plan
        })
        .collect()
}

enum Next {
    Bytes(Vec<u8>),
    End,
    Lost,
}

/// A deterministic stand-in for the model: logits a pure function of the
/// tokens so far. It means to write its plan's script (a +9 bonus on the
/// longest token, now and then a shorter one), anchored at the last frame
/// marker written; a thought runs its planned length whatever its words.
/// Noise is quantised to quarters in [-4, 4] (ties, `-0.0`); one step in 12
/// a random token spikes to +12 (the model's mistake, usually illegal); one
/// in 50 a random token ties the bonus; one in 4 carries non-finite logits.
/// Off its script it favours closing tokens (the end token, the end
/// marker, the answer opener, `"}`, `}`, `"`, `]`, `0`).
struct Mock<'a> {
    plan: &'a Plan,
    v: &'a [Vec<u8>],
    index: &'a VocabIndex,
    seed: u64,
    close: Vec<(u32, f32)>,
    memo: HashMap<Vec<u32>, Arc<Vec<f32>>>,
    calls: usize,
}

impl<'a> Mock<'a> {
    fn new(plan: &'a Plan, v: &'a [Vec<u8>], index: &'a VocabIndex, seed: u64) -> Self {
        let n = v.len();
        let mut close = vec![((n - 2) as u32, 8.0)];
        for (s, w) in [
            (INKLING_END, 7.5),
            (INKLING_MODEL, 7.0),
            (INKLING_TEXT, 6.5),
            ("\"}", 6.0),
            ("}", 5.5),
            ("\"", 5.0),
            ("]", 4.75),
            ("0", 4.5),
        ] {
            close.push((id_of(v, s), w));
        }
        Mock {
            plan,
            v,
            index,
            seed,
            close,
            memo: HashMap::new(),
            calls: 0,
        }
    }

    fn next(&self, ctx: &[u32]) -> Next {
        let out: Vec<u8> = ctx
            .iter()
            .flat_map(|&t| self.v[t as usize].clone())
            .collect();
        let s = &self.plan.script;
        let markers = [INKLING_THOUGHT, INKLING_END, INKLING_TEXT, INKLING_TOOL];
        let last = markers
            .iter()
            .filter_map(|m| {
                out.windows(m.len())
                    .rposition(|w| w == m.as_bytes())
                    .map(|p| (p + m.len(), *m))
            })
            .max();
        // Where the script resumes after that marker, and what follows it.
        let (base, rel) = match last {
            None => (0, &out[..]),
            Some((p, m)) => {
                let Some(q) = s.windows(m.len()).position(|w| w == m.as_bytes()) else {
                    return Next::Lost;
                };
                (q + m.len(), &out[p..])
            }
        };
        if let Some((lo, hi)) = self.plan.thought
            && base == lo
        {
            let k = rel.len().min(hi - lo);
            return Next::Bytes(s[lo + k..].to_vec());
        }
        let want = &s[base..];
        if !want.starts_with(rel) {
            return Next::Lost;
        }
        let rest = &want[rel.len()..];
        if rest.is_empty() {
            Next::End
        } else {
            Next::Bytes(rest.to_vec())
        }
    }

    fn intended(&self, ctx: &[u32], h: u64) -> Option<u32> {
        match self.next(ctx) {
            Next::Bytes(rest) => {
                let (t, len) = self.index.longest_prefix_token(&rest)?;
                if len > 1 && h.is_multiple_of(4) {
                    return self
                        .index
                        .longest_prefix_token(&rest[..len - 1])
                        .map(|x| x.0);
                }
                Some(t)
            }
            Next::End => Some((self.v.len() - 2 + (h % 2) as usize) as u32),
            Next::Lost => None,
        }
    }

    fn logits(&mut self, ctx: &[u32]) -> Arc<Vec<f32>> {
        if let Some(l) = self.memo.get(ctx) {
            return Arc::clone(l);
        }
        self.calls += 1;
        let n = self.v.len();
        let h = ctx
            .iter()
            .fold(mix(self.seed), |h, &t| mix(h ^ u64::from(t)));
        let mut l: Vec<f32> = (0..n as u64)
            .map(|i| {
                let x = mix(h ^ i.wrapping_mul(0x2545_F491_4F6C_DD1D));
                let q = ((x % 33) as f32).mul_add(0.25, -4.0);
                if q == 0.0 && x & 64 != 0 { -0.0 } else { q }
            })
            .collect();
        let mut r = Rng(h ^ 0x51);
        match self.intended(ctx, h) {
            Some(t) => l[t as usize] = 9.0,
            None => {
                for &(t, w) in &self.close {
                    l[t as usize] = w;
                }
            }
        }
        if r.chance(1, 12) {
            l[r.below(n)] = 12.0;
        }
        if r.chance(1, 50) {
            l[r.below(n)] = 9.0;
        }
        if r.chance(1, 4) {
            for _ in 0..=r.below(3) {
                let i = r.below(n);
                l[i] = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY][r.below(3)];
            }
        }
        let l = Arc::new(l);
        self.memo.insert(ctx.to_vec(), Arc::clone(&l));
        l
    }

    /// The drafter: the script's next tokens, one in 6 replaced at random.
    fn draft(&self, ctx: &[u32], len: usize, r: &mut Rng) -> Vec<u32> {
        let mut c = ctx.to_vec();
        let mut out = Vec::new();
        for _ in 0..len {
            let h = c.iter().fold(mix(self.seed), |h, &t| mix(h ^ u64::from(t)));
            let Some(t) = self.intended(&c, h) else {
                break;
            };
            let t = if r.chance(1, 6) {
                r.below(self.v.len()) as u32
            } else {
                t
            };
            c.push(t);
            out.push(t);
        }
        out
    }
}

#[derive(Default, Debug)]
struct Tally {
    transcripts: usize,
    tokens: usize,
    readbacks: usize,
    /// Of `readbacks`, those where the mock had left its script.
    off_script: usize,
    /// Reference steps taken off the script.
    off_tokens: usize,
    batches: usize,
    forced_drafts: usize,
    finished: usize,
}

const MAX_TOKENS: usize = 160;
const DRAFT: usize = 5;

/// One transcript both ways; the speculative path's tokens must equal the
/// reference's.
fn transcript(plan: &Plan, v: &[Vec<u8>], index: &VocabIndex, seed: u64, t: &mut Tally) {
    let eos = eos_of(v.len());
    let mut mock = Mock::new(plan, v, index, seed);
    // Reference: one pick per token, each from that step's logits.
    let mut g = plan.guide();
    let mut want: Vec<u32> = Vec::new();
    while want.len() < MAX_TOKENS {
        let l = mock.logits(&want);
        t.off_tokens += usize::from(matches!(mock.next(&want), Next::Lost));
        let Some(tok) = g.pick(&l, v, eos) else {
            break;
        };
        want.push(tok);
        if eos(tok) {
            break;
        }
    }
    // Speculative: verified batches of greedy tokens, logits read back only
    // where the guide refuses the greedy token.
    let mut spec = SpeculativeGuide::new(plan.guide());
    let mut got: Vec<u32> = Vec::new();
    let mut r = Rng(seed ^ 0xD5);
    let mut done = false;
    while got.len() < MAX_TOKENS && !done {
        let mut draft = spec.forced_draft_tokens(index, DRAFT);
        if draft.is_empty() {
            draft = mock.draft(&got, DRAFT, &mut r);
            draft.truncate(spec.check_draft_tokens(&draft, index));
        } else {
            t.forced_drafts += 1;
        }
        t.batches += 1;
        let mut greedy = Vec::new();
        let mut ctx = got.clone();
        for i in 0..=draft.len() {
            let g = greedy_token(&mock.logits(&ctx)).expect("a finite logit");
            greedy.push(g);
            if draft.get(i) != Some(&g) {
                break;
            }
            ctx.push(g);
        }
        match spec.verify_greedy_batch(&greedy, index) {
            SpecBatchOutcome::AllAccepted { count, finished } => {
                got.extend_from_slice(&greedy[..count]);
                done = finished;
            }
            SpecBatchOutcome::NeedConstrained { accepted_prefix } => {
                got.extend_from_slice(&greedy[..accepted_prefix]);
                t.readbacks += 1;
                t.off_script += usize::from(matches!(mock.next(&got), Next::Lost));
                let l = mock.logits(&got);
                let reference = select_constrained_token(spec.guide(), &l, v, eos);
                assert_eq!(
                    select_constrained_token_fast(spec.guide(), &l, index),
                    reference,
                    "{} seed {seed}: the read-back step",
                    plan.name
                );
                let Some(tok) = spec.pick_fast(&l, index) else {
                    break;
                };
                got.push(tok);
                done = eos(tok);
            }
        }
    }
    got.truncate(MAX_TOKENS);
    assert_eq!(got, want, "{} seed {seed}: the same tokens", plan.name);
    let bytes =
        |ts: &[u32]| -> Vec<u8> { ts.iter().flat_map(|&x| v[x as usize].clone()).collect() };
    assert_eq!(bytes(&got), bytes(&want));
    t.transcripts += 1;
    t.tokens += want.len();
    t.finished += usize::from(want.last().is_some_and(|&x| eos(x)));
}

#[test]
fn speculative_transcripts_equal_token_by_token_picks() {
    let n = 3000;
    let v = vocab(n, 29);
    let index = VocabIndex::new(&v, eos_of(n)).unwrap();
    let mut r = Rng(31);
    let mut t = Tally::default();
    for (k, plan) in plans(&mut r, 300).iter().enumerate() {
        transcript(plan, &v, &index, 1000 + k as u64, &mut t);
    }
    let cut = 100.0 * (1.0 - t.readbacks as f64 / t.tokens as f64);
    let on = t.tokens - t.off_tokens;
    let on_cut = 100.0 * (1.0 - (t.readbacks - t.off_script) as f64 / on as f64);
    println!(
        "schema_fast oracle: {} transcripts, {} tokens ({} ended), {} logit reads \
         ({cut:.1}% of per-token reads removed), {} verify batches ({:.2} tokens a batch), \
         {} forced drafts; reads on script {} (the mock's mistakes), off script {}; on-script steps {on}, {on_cut:.1}% of their reads removed",
        t.transcripts,
        t.tokens,
        t.finished,
        t.readbacks,
        t.batches,
        t.tokens as f64 / t.batches as f64,
        t.forced_drafts,
        t.readbacks - t.off_script,
        t.off_script
    );
    assert_eq!(t.transcripts, 300);
    assert!(t.finished * 10 >= t.transcripts * 9, "{t:?}");
    assert!(cut > 50.0, "{t:?}");
}

// ---- the device's greedy tokens and guided rounds ----

/// The CUDA heads' argmax (the decode step's and the verification's): a
/// NaN ranked as `-inf`, `>` between finite values and infinities alike
/// (`+0.0` equal to `-0.0`), ties to the lower id; its id and value.
fn device_argmax(l: &[f32]) -> (u32, f32) {
    let mut best = (u32::MAX, f32::NEG_INFINITY);
    for (i, &x) in l.iter().enumerate() {
        let x = if x.is_nan() { f32::NEG_INFINITY } else { x };
        if x > best.1 || (x == best.1 && (i as u32) < best.0) {
            best = (i as u32, x);
        }
    }
    best
}

#[test]
fn the_device_greedy_token_is_the_references_when_its_logit_is_finite_and_not_zero() {
    for (l, ok) in [
        (1.5, true),
        (-3.25, true),
        (f32::MIN_POSITIVE, true),
        (30.0, true),
        (0.0, false),
        (-0.0, false),
        (f32::INFINITY, false),
        (f32::NEG_INFINITY, false),
        (f32::NAN, false),
    ] {
        assert_eq!(gpu_greedy_is_reference(l), ok, "{l}");
    }
    // Where it says so, the device's choice is the reference's, on rows
    // of ties, signed zeros and non-finite logits.
    let mut r = Rng(41);
    let mut checked = 0;
    for k in 0..4000 {
        let n = 1 + r.below(40);
        let l: Vec<f32> = (0..n)
            .map(|_| match r.below(12) {
                0 => f32::NAN,
                1 => f32::INFINITY,
                2 => f32::NEG_INFINITY,
                3 => -0.0,
                4 => 0.0,
                _ => (r.below(9) as f32 - 6.0) * 0.5,
            })
            .collect();
        let (id, best) = device_argmax(&l);
        if gpu_greedy_is_reference(best) {
            assert_eq!(Some(id), greedy_token(&l), "row {k}: {l:?}");
            checked += 1;
        }
    }
    assert!(checked > 500, "{checked}");
    // The cases the gate holds back: the device ties -0.0 before +0.0,
    // and takes +inf, where the reference does neither.
    assert_eq!(device_argmax(&[-0.0, 0.0, -1.0]).0, 0);
    assert_eq!(greedy_token(&[-0.0, 0.0, -1.0]), Some(1));
    assert_eq!(device_argmax(&[1.0, f32::INFINITY]).0, 1);
    assert_eq!(greedy_token(&[1.0, f32::INFINITY]), Some(0));
}

#[test]
fn a_guided_round_takes_greedy_tokens_while_both_allow_them() {
    let n = 3000;
    let v = vocab(n, 7);
    let index = VocabIndex::new(&v, eos_of(n)).unwrap();
    let end = (n - 2) as u32;
    let t = |s: &str| id_of(&v, s);
    let answer = format!("{BOUNDARY}{INKLING_MODEL}{INKLING_TEXT}");
    let fresh = || SpeculativeGuide::new(guide_of(REPLY, &[], false, &answer));
    let round = |drafts: &[u32], best: &[u32], scores: &[f32]| {
        let mut g = fresh();
        let r = guided_round(&mut g, &index, drafts, (best, scores));
        (r, g)
    };
    let opened = [t("{\""), t("slot_0"), t("\":\"")];
    // Every draft matched and taken, the bonus too: the bonus is the next
    // anchor, the anchor and the drafts committed.
    let (r, g) = round(&opened[..2], &opened, &[9.0, 8.0, 7.5]);
    assert_eq!(
        r,
        GuidedRound {
            taken: 3,
            finished: false,
            need_row: None,
            commit: 3
        }
    );
    assert!(g.can_advance_bytes(b" the") && !g.is_complete());
    // A draft the model did not choose: its choice there is the bonus.
    let (r, _) = round(&[t("{\""), t("x")], &opened, &[9.0, 8.0, 7.5]);
    assert_eq!((r.taken, r.need_row, r.commit), (2, None, 2));
    // The model's choice refused at row 1: that row's logits needed, the
    // anchor and the one draft before it committed.
    let (r, g) = round(
        &[t("{\""), t("\",\"")],
        &[t("{\""), t("\",\""), t("x")],
        &[9.0, 8.0, 7.0],
    );
    assert_eq!(
        r,
        GuidedRound {
            taken: 1,
            finished: false,
            need_row: Some(1),
            commit: 2
        }
    );
    assert!(g.can_advance_bytes(b"slot_0") && !g.can_advance_bytes(b"\","));
    // A zero or non-finite best logit: the row is needed even for a token
    // the guide takes, and nothing after it is taken.
    for bad in [0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
        let (r, _) = round(&opened[..2], &opened, &[9.0, bad, 7.5]);
        assert_eq!((r.taken, r.need_row, r.commit), (1, Some(1), 2), "{bad}");
        let (r, g) = round(&[], &opened[..1], &[bad]);
        assert_eq!((r.taken, r.need_row, r.commit), (0, Some(0), 1), "{bad}");
        assert!(g.can_advance_bytes(b"{"), "the guide unmoved");
    }
    // The end token ends the round: taken through it, nothing after.
    let mut g = fresh();
    for x in ["{\"", "slot_0", "\":\"", " the"] {
        assert!(g.take(t(x), &index), "{x}");
    }
    let r = guided_round(
        &mut g,
        &index,
        &[t("\"}"), end],
        (&[t("\"}"), end, t("x")], &[9.0, 9.0, 9.0]),
    );
    assert_eq!(
        r,
        GuidedRound {
            taken: 2,
            finished: true,
            need_row: None,
            commit: 2
        }
    );
    assert!(g.is_complete());
}

#[test]
fn guided_drafts_cut_at_a_refusal_and_draft_the_forced_bytes() {
    let n = 3000;
    let v = vocab(n, 7);
    let index = VocabIndex::new(&v, eos_of(n)).unwrap();
    let end = (n - 2) as u32;
    let t = |s: &str| id_of(&v, s);
    let answer = format!("{BOUNDARY}{INKLING_MODEL}{INKLING_TEXT}");
    let g = SpeculativeGuide::new(guide_of(REPLY, &[], false, &answer));
    // Drafts the guide takes stay as they are (at most n).
    let good = [t("{\""), t("slot_0"), t("\":\""), t(" the")];
    let mut out = vec![7];
    assert_eq!(guided_drafts(&g, &index, &good, 3, &mut out), 0);
    assert_eq!(out, [7, good[0], good[1], good[2]]);
    // A refused draft: those before it, then the forced bytes after them.
    let mut out = Vec::new();
    let forced = guided_drafts(&g, &index, &[t("{\""), t("x"), t("y")], 5, &mut out);
    assert_eq!(out, [t("{\""), t("slot_0\"")]);
    assert_eq!(forced, 1);
    // At the boundary the answer's opener is forced: drafted in place of
    // a refused first draft.
    let open = SpeculativeGuide::new(guide_of(REPLY, &[], true, BOUNDARY));
    let mut out = Vec::new();
    let forced = guided_drafts(&open, &index, &[t("x"), t("y")], 2, &mut out);
    assert_eq!(out, [t(INKLING_MODEL), t(INKLING_TEXT)]);
    assert_eq!(forced, 2);
    assert_eq!(open.check_draft_tokens(&out, &index), 2);
    // Nothing forced (a string's text is free): the cut drafts alone.
    let mut s = g.clone();
    for &x in &good {
        assert!(s.take(x, &index));
    }
    let mut out = Vec::new();
    assert_eq!(guided_drafts(&s, &index, &[end, t("x")], 4, &mut out), 0);
    assert_eq!(out, [] as [u32; 0]);
}

/// One transcript both ways: the reference's picks token by token, and
/// the guided speculative loop as the engine runs it (each verified row's
/// device argmax and best logit, the rounds by [`guided_drafts`] and
/// [`guided_round`], one row's logits read where a round needs it), its
/// engine position the emitted tokens but the last after every round.
fn guided_transcript(plan: &Plan, v: &[Vec<u8>], index: &VocabIndex, seed: u64, t: &mut Tally) {
    let eos = eos_of(v.len());
    let mut mock = Mock::new(plan, v, index, seed);
    let mut g = plan.guide();
    let mut want: Vec<u32> = Vec::new();
    while want.len() < MAX_TOKENS {
        let l = mock.logits(&want);
        let Some(tok) = g.pick(&l, v, eos) else {
            break;
        };
        want.push(tok);
        if eos(tok) {
            break;
        }
    }
    let mut spec = SpeculativeGuide::new(plan.guide());
    let mut got: Vec<u32> = Vec::new();
    let mut r = Rng(seed ^ 0x6B);
    let mut rows = 0;
    t.readbacks += 1;
    let Some(mut anchor) = spec.pick_fast(&mock.logits(&[]), index) else {
        assert_eq!(want, [] as [u32; 0]);
        return;
    };
    loop {
        got.push(anchor);
        if eos(anchor) || got.len() == MAX_TOKENS {
            break;
        }
        assert_eq!(
            rows,
            got.len() - 1,
            "{} seed {seed}: the position",
            plan.name
        );
        let n = DRAFT.min(MAX_TOKENS - got.len());
        let drafted = mock.draft(&got, n, &mut r);
        let mut ids = vec![anchor];
        let forced = guided_drafts(&spec, index, &drafted, n, &mut ids);
        t.forced_drafts += forced;
        t.batches += 1;
        let (mut best, mut scores) = (Vec::new(), Vec::new());
        for i in 0..ids.len() {
            let ctx = [&got[..], &ids[1..=i]].concat();
            let (b, l) = device_argmax(&mock.logits(&ctx));
            best.push(b);
            scores.push(l);
        }
        let round = guided_round(&mut spec, index, &ids[1..], (&best, &scores));
        let next = round.need_row.map(|j| {
            t.readbacks += 1;
            let ctx = [&got[..], &ids[1..=j]].concat();
            spec.pick_fast(&mock.logits(&ctx), index)
        });
        rows += round.commit;
        let shown = if round.finished || next.is_some() {
            round.taken
        } else {
            round.taken - 1
        };
        got.extend_from_slice(&best[..shown]);
        if round.finished || got.len() >= MAX_TOKENS {
            break;
        }
        anchor = match next {
            Some(Some(c)) => c,
            Some(None) => break,
            None => best[round.taken - 1],
        };
    }
    got.truncate(MAX_TOKENS);
    assert_eq!(got, want, "{} seed {seed}: the same tokens", plan.name);
    if got.last().is_some_and(|&x| eos(x)) {
        assert_eq!(
            rows,
            got.len() - 1,
            "{} seed {seed}: the end position",
            plan.name
        );
        t.finished += 1;
    }
    t.transcripts += 1;
    t.tokens += want.len();
}

#[test]
fn guided_speculative_transcripts_equal_token_by_token_picks() {
    let n = 3000;
    let v = vocab(n, 29);
    let index = VocabIndex::new(&v, eos_of(n)).unwrap();
    let mut r = Rng(37);
    let mut t = Tally::default();
    for (k, plan) in plans(&mut r, 300).iter().enumerate() {
        guided_transcript(plan, &v, &index, 5000 + k as u64, &mut t);
    }
    let cut = 100.0 * (1.0 - t.readbacks as f64 / t.tokens as f64);
    println!(
        "guided rounds: {} transcripts, {} tokens ({} ended), {} logit reads ({cut:.1}% removed), \
         {} rounds ({:.2} tokens a round), {} forced draft tokens",
        t.transcripts,
        t.tokens,
        t.finished,
        t.readbacks,
        t.batches,
        t.tokens as f64 / t.batches as f64,
        t.forced_drafts
    );
    assert_eq!(t.transcripts, 300);
    assert!(t.finished * 10 >= t.transcripts * 9, "{t:?}");
    assert!(t.forced_drafts > 0, "{t:?}");
    assert!(cut > 50.0, "{t:?}");
}

// ---- the benchmark ----

fn time<F: FnMut() -> Option<u32>>(rounds: usize, mut f: F) -> (f64, Option<u32>) {
    let mut out = None;
    let t0 = Instant::now();
    for _ in 0..rounds {
        out = f();
    }
    (t0.elapsed().as_secs_f64() * 1e6 / rounds as f64, out)
}

/// The vocabulary: the real Inkling 2 tokenizer's pieces when
/// `SLIPSTONE_TEST_INKLING_TOKENIZER_DIR` names its folder (as the server decodes
/// them, end tokens empty), else the synthetic 152,064.
/// An end-token test.
type Eos = Box<dyn Fn(u32) -> bool>;

fn bench_vocab() -> (Vec<Vec<u8>>, Eos, &'static str) {
    use slipstone_text::tokenizer::{TokenizerConfig, load_from_bytes_with_config};
    if let Some(dir) = std::env::var_os("SLIPSTONE_TEST_INKLING_TOKENIZER_DIR") {
        let dir = std::path::PathBuf::from(dir);
        let read = |f: &str| std::fs::read(dir.join(f)).unwrap();
        let tc = TokenizerConfig {
            tokenizer_config_json: read("tokenizer_config.json"),
            generation_config_json: read("generation_config.json"),
            special_tokens_map_json: read("special_tokens_map.json"),
            config_json: read("config.json"),
        };
        let tok = load_from_bytes_with_config(&read("tokenizer.json"), Some(&tc)).unwrap();
        let pieces: Vec<Vec<u8>> = (0..tok.vocabulary().values.len())
            .map(|i| {
                let id = i32::try_from(i).unwrap();
                if tok.is_eos(id) {
                    Vec::new()
                } else {
                    tok.decode_bytes(&[id])
                }
            })
            .collect();
        let eos: Vec<u32> = (0..pieces.len())
            .filter(|&i| tok.is_eos(i32::try_from(i).unwrap()))
            .map(|i| i as u32)
            .collect();
        return (
            pieces,
            Box::new(move |t| eos.contains(&t)),
            "the Inkling 2 tokenizer",
        );
    }
    let n = 152_064;
    (vocab(n, 41), Box::new(eos_of(n)), "synthetic")
}

/// `cargo test --release ... bench_select_on_a_full_vocabulary -- --ignored --nocapture`
#[test]
#[ignore = "timing: run with --release"]
fn bench_select_on_a_full_vocabulary() {
    let (v, eos, which) = bench_vocab();
    let n = v.len();
    let t0 = Instant::now();
    let index = VocabIndex::new(&v, &eos).unwrap();
    let built = t0.elapsed().as_secs_f64() * 1e3;
    println!(
        "vocabulary: {which}, {n} tokens, {} end tokens; index built in {built:.1} ms, {:.2} MiB",
        index.end_tokens().len(),
        index.heap_bytes() as f64 / f64::from(1_u32 << 20)
    );
    let answer = format!("{BOUNDARY}{INKLING_MODEL}{INKLING_TEXT}");
    let at = |schema: &str, typed: &str| {
        let mut g = guide_of(schema, &[], false, &answer);
        assert!(g.advance(typed.as_bytes()), "{typed}");
        g
    };
    let states: Vec<(&str, AnswerGuide)> = vec![
        ("open brace", at(REPLY, "")),
        ("key quote (reply)", at(REPLY, "{")),
        ("in a key", at(STATUS, "{\"sta")),
        ("number", at(STATUS, "{\"status\":\"ok\",\"count\":1")),
        ("enum value", at(STATUS, "{\"status\":\"")),
        ("reply string", at(REPLY, "{\"slot_0\":\"The answer")),
        ("after the value", at(REPLY, "{\"slot_0\":\"x\"}")),
        (
            "thought",
            guide_of(
                REPLY,
                &TOOLS,
                false,
                &format!("{BOUNDARY}{INKLING_MODEL}{INKLING_THOUGHT}"),
            ),
        ),
        ("frame opener", guide_of(REPLY, &TOOLS, false, BOUNDARY)),
    ];
    let mut r = Rng(43);
    let mut total = (0.0, 0.0);
    for (name, g) in &states {
        for peaked in [false, true] {
            let mut sum = (0.0, 0.0);
            let reps = 12;
            for _ in 0..reps {
                // Model-like logits: a spread, a confident illegal argmax,
                // and (peaked) a legal token a few ranks below it.
                let mut l: Vec<f32> = (0..n)
                    .map(|_| (r.next() % 2000) as f32 / 100.0 - 10.0)
                    .collect();
                if peaked {
                    let legal: Vec<usize> = (0..n)
                        .filter(|&i| !v[i].is_empty() && g.can_advance_bytes(&v[i]))
                        .take(64)
                        .collect();
                    if let Some(&i) = legal.get(r.below(legal.len().max(1))) {
                        l[i] = 11.0 + (r.next() % 100) as f32 / 100.0;
                    }
                    for _ in 0..8 {
                        l[r.below(n)] = 13.0;
                    }
                }
                let (a, want) = time(1, || select_constrained_token(g, &l, &v, &eos));
                let (b, got) = time(3, || select_constrained_token_fast(g, &l, &index));
                assert_eq!(got, want, "{name}");
                sum.0 += a;
                sum.1 += b;
            }
            let (a, b) = (sum.0 / f64::from(reps), sum.1 / f64::from(reps));
            total.0 += a;
            total.1 += b;
            println!(
                "{name:>20} {}: reference {a:>10.1} us, fast {b:>8.1} us, {:>7.1}x",
                if peaked { "peaked" } else { "spread" },
                a / b
            );
        }
    }
    println!(
        "all states: reference {:.1} us, fast {:.1} us, {:.1}x",
        total.0,
        total.1,
        total.0 / total.1
    );
    // A step the schema does not bend: both one argmax and one check.
    let g = &states[5].1;
    let legal = (0..n)
        .find(|&i| v[i].len() > 1 && g.can_advance_bytes(&v[i]))
        .unwrap();
    let l: Vec<f32> = (0..n)
        .map(|i| if i == legal { 30.0 } else { 0.0 })
        .collect();
    let (a, x) = time(50, || select_constrained_token(g, &l, &v, &eos));
    let (b, y) = time(50, || select_constrained_token_fast(g, &l, &index));
    assert_eq!((x, y), (Some(legal as u32), Some(legal as u32)));
    println!("legal argmax: reference {a:.1} us, fast {b:.1} us");
    let spec = SpeculativeGuide::new(at(NESTED, "{\"detail\":{\"kind\":\""));
    let t1 = Instant::now();
    let forced = spec.forced_draft_tokens(&index, 8);
    let us = t1.elapsed().as_secs_f64() * 1e6;
    println!(
        "forced draft after {{\"detail\":{{\"kind\":\" -> {:?} ({} tokens) in {us:.1} us",
        String::from_utf8_lossy(
            &forced
                .iter()
                .flat_map(|&t| v[t as usize].clone())
                .collect::<Vec<u8>>()
        ),
        forced.len()
    );
}
