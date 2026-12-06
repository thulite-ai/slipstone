//! The structured-output automaton without a model: every keyword stepped
//! byte by byte, the exact refusals at dead-end prefixes, the schemas
//! refused when compiled (nesting, size, cycles, unknown and malformed
//! keywords), random walks that never meet a dead end and end in JSON an
//! independent validator accepts, the token choice (argmax first, illegal
//! tops skipped, the end token only when whole), and the Inkling 2 frames
//! around the answer.
#![forbid(unsafe_code)]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::float_cmp,
    clippy::many_single_char_names,
    reason = "test fixtures"
)]

use std::cell::Cell;

use super::*;

fn compile(schema: &str) -> Result<CompiledSchema, SchemaError> {
    CompiledSchema::compile(&go_json::parse(schema).unwrap())
}

fn stepper(schema: &str) -> SchemaStepper {
    SchemaStepper::new(Arc::new(
        compile(schema).unwrap_or_else(|e| panic!("{schema}: {e}")),
    ))
}

/// Whether `text`, a byte at a time, is a whole value of `schema`.
fn whole(schema: &str, text: &str) -> bool {
    let mut s = stepper(schema);
    text.bytes().all(|b| s.advance_bytes(&[b]).is_ok()) && s.is_complete()
}

/// Whether `text` is a prefix the schema takes (whole or not).
fn prefix(schema: &str, text: &[u8]) -> bool {
    stepper(schema).can_advance_bytes(text)
}

fn check(schema: &str, good: &[&str], bad: &[&str]) {
    for g in good {
        assert!(whole(schema, g), "{schema} refused {g}");
    }
    for b in bad {
        assert!(!whole(schema, b), "{schema} took {b}");
    }
}

#[test]
fn scalars_step_byte_by_byte() {
    check(
        r#"{"type":"integer"}"#,
        &["0", "-0", "7", "-12", "1234567890123456789012", " 5"],
        &["01", "-", "1.5", "1e3", "+1", "", "1 ", "--1", "0x1"],
    );
    check(
        r#"{"type":"number"}"#,
        &["0", "-0.5", "3.25", "1e9", "1E-9", "2.5e+10", "0.0"],
        &[
            "01", ".5", "1.", "1e", "1e+", "-", "NaN", "Infinity", "1.5.2",
        ],
    );
    check(
        r#"{"type":"boolean"}"#,
        &["true", "false"],
        &["tru", "True", "1", "null"],
    );
    check(r#"{"type":"null"}"#, &["null"], &["nul", "nulll", "false"]);
    check(
        r#"{"type":"string"}"#,
        &[
            r#""""#,
            r#""hi""#,
            r#""a\"b\\c\/d\b\f\n\r\t""#,
            r#""\u00e9""#,
            "\"\u{e9}\u{4e2d}\u{1f600}\"",
        ],
        &[
            r#""abc"#,
            r#""\x""#,
            r#""\u12g4""#,
            "\"a\u{1}\"",
            "\"tab\there\"",
            "'a'",
        ],
    );
    check(
        r#"{"type":["string","null"]}"#,
        &[r#""x""#, "null"],
        &["0", "true"],
    );
    check(
        r#"{"type":["integer","number"]}"#,
        &["1", "1.5"],
        &[r#""1""#],
    );
    // A whole number at the top level may still take digits.
    let mut s = stepper(r#"{"type":"integer"}"#);
    s.advance_bytes(b"12").unwrap();
    assert!(s.is_complete() && s.can_advance_bytes(b"3"));
    assert!(!s.can_advance_bytes(b" "), "nothing after the value");
}

#[test]
fn strings_count_code_points() {
    let s = r#"{"type":"string","minLength":2,"maxLength":3}"#;
    check(
        s,
        &[
            r#""ab""#,
            r#""abc""#,
            "\"\u{e9}\u{e9}\"",
            r#""\u00e9\n""#,
            r#""\ud83d\ude00x""#,
        ],
        &[r#""a""#, r#""abcd""#, r#""""#, "\"\u{1f600}\""],
    );
    // At the bound only the quote; under it no quote.
    assert!(!prefix(s, br#""abcd"#));
    assert!(prefix(s, br#""abc""#));
    assert!(!prefix(s, br#""a""#));
    assert!(!prefix(s, br#""abc\"#), "an escape is a character too");
    // Surrogates: a pair is one character, a lone half never starts.
    let any = r#"{"type":"string"}"#;
    assert!(whole(any, r#""\uD83D\uDE00""#));
    assert!(!prefix(any, br#""\uDC"#), "a low half alone");
    assert!(!prefix(any, br#""\uD83Dx"#), "a high half alone");
    assert!(
        !prefix(any, br#""\uD83D\u0"#),
        "a high half before no low one"
    );
    assert!(prefix(any, br#""\uD83D\uD"#));
    // UTF-8: overlong, surrogate and past-U+10FFFF leads refused.
    for bad in [
        &b"\"\xc0\x80"[..],
        b"\"\xe0\x80",
        b"\"\xed\xa0",
        b"\"\xf4\x90",
        b"\"\xff",
        b"\"\x80",
    ] {
        assert!(!prefix(any, bad), "{bad:?}");
    }
    assert!(prefix(any, b"\"\xf0\x9f\x98"));
}

#[test]
fn objects_keep_their_keys() {
    let s = r#"{"type":"object","properties":{"a":{"type":"integer"},"b":{"type":"string"}},"required":["a"],"additionalProperties":false}"#;
    check(
        s,
        &[
            r#"{"a":1}"#,
            r#"{"a":1,"b":"x"}"#,
            r#"{"b":"x","a":1}"#,
            " { \"a\" : 1 , \"b\" : \"\" }",
        ],
        &[
            "{}",
            r#"{"b":"x"}"#,
            r#"{"a":1,}"#,
            r#"{"a":1,"a":2}"#,
            r#"{"a":1,"c":2}"#,
            r#"{"a":"1"}"#,
            r#"{"\u0061":1}"#,
            r#"{"a":1"#,
        ],
    );
    // Exactly: no `}` before the required key, no `,` once nothing is left.
    assert!(!prefix(s, b"{}"));
    assert!(!prefix(s, br#"{"a":1,"b":"x","#));
    assert!(!prefix(s, br#"{"c"#));
    assert!(prefix(s, br#"{"b":"x","#));
    // Open objects: any other key once, its schema applied.
    let open = r#"{"type":"object","properties":{"a":{"type":"integer"}},"additionalProperties":{"type":"boolean"}}"#;
    check(
        open,
        &[
            "{}",
            r#"{"x":true}"#,
            r#"{"a":1,"x":false,"y":true}"#,
            r#"{"\u0061":2}"#,
        ],
        &[
            r#"{"x":1}"#,
            r#"{"x":true,"x":false}"#,
            r#"{"a":1,"\u0061":2}"#,
        ],
    );
    // A default object takes anything.
    check(
        r#"{"type":"object"}"#,
        &[r#"{"k":[1,{"z":null}],"m":"v"}"#],
        &[r#"{"k":1,"k":2}"#, "{k:1}"],
    );
    // Nested, with a key token spanning several bytes.
    let nested = r#"{"type":"object","properties":{"user":{"type":"object","properties":{"name":{"type":"string"},"tags":{"type":"array","items":{"type":"string"}}},"required":["name","tags"],"additionalProperties":false}},"required":["user"],"additionalProperties":false}"#;
    let mut st = stepper(nested);
    for piece in [
        &br#"{"user""#[..],
        b":{",
        br#""name":"Ada","#,
        br#""tags":["x","y"]}}"#,
    ] {
        st.advance_bytes(piece).unwrap();
    }
    assert!(st.is_complete());
}

#[test]
fn arrays_count_their_items() {
    let s = r#"{"type":"array","items":{"type":"integer"},"minItems":1,"maxItems":2}"#;
    check(
        s,
        &["[1]", "[1,2]", "[ 1 , 2 ]"],
        &["[]", "[1,2,3]", "[1,]", "[,1]", "[\"1\"]"],
    );
    assert!(!prefix(s, b"[1,2,"));
    assert!(!prefix(s, b"[]"));
    check(r#"{"type":"array","maxItems":0}"#, &["[]"], &["[1]"]);
    check(r#"{"type":"array","items":false}"#, &["[]"], &["[null]"]);
    check(
        r#"{"type":"array"}"#,
        &["[]", r#"[1,"a",[true],{}]"#],
        &["[1 2]"],
    );
}

#[test]
fn literals_unions_and_refs() {
    check(
        r#"{"enum":["red","green",3,null,{"a":[1]}]}"#,
        &[r#""red""#, r#""green""#, "3", "null", r#"{"a":[1]}"#],
        &[r#""blue""#, r#""re""#, "30", r#"{"a": [1]}"#],
    );
    // Both "ab" and "abc" in an enum: the shorter one ends there.
    check(
        r#"{"enum":["ab","abc"]}"#,
        &[r#""ab""#, r#""abc""#],
        &[r#""abcd""#],
    );
    check(r#"{"enum":[1,12]}"#, &["1", "12"], &["123", "2"]);
    check(r#"{"const":"x"}"#, &[r#""x""#], &[r#""y""#]);
    check(r#"{"type":"string","enum":["a",1]}"#, &[r#""a""#], &["1"]);
    check(
        r#"{"type":"integer","enum":[1,1.5,2.0]}"#,
        &["1", "2.0"],
        &["1.5"],
    );
    check(
        r#"{"anyOf":[{"type":"integer"},{"type":"string","maxLength":1}]}"#,
        &["5", r#""a""#],
        &[r#""ab""#, "true"],
    );
    check(
        r#"{"oneOf":[{"type":"object","properties":{"k":{"const":"a"},"x":{"type":"integer"}},"required":["k"],"additionalProperties":false},{"type":"object","properties":{"k":{"const":"b"},"y":{"type":"string"}},"required":["k"],"additionalProperties":false}]}"#,
        &[r#"{"k":"a","x":1}"#, r#"{"k":"b","y":"z"}"#],
        &[r#"{"k":"a","y":"z"}"#, r#"{"k":"c"}"#],
    );
    check(
        r##"{"$defs":{"pt":{"type":"object","properties":{"x":{"type":"number"},"y":{"type":"number"}},"required":["x","y"],"additionalProperties":false}},"type":"array","items":{"$ref":"#/$defs/pt"}}"##,
        &[r#"[{"x":1,"y":2.5}]"#, "[]"],
        &[r#"[{"x":1}]"#],
    );
    check(
        r##"{"definitions":{"a/b":{"type":"boolean"},"t~":{"type":"null"}},"anyOf":[{"$ref":"#/definitions/a~1b"},{"$ref":"#/definitions/t~0"}]}"##,
        &["true", "null"],
        &["1"],
    );
    check(r#"{"allOf":[{"type":"boolean"}]}"#, &["false"], &["0"]);
    check("true", &["1", r#"{"a":[null]}"#], &["x"]);
    check(r#"{"description":"anything","title":"t"}"#, &["[]"], &[]);
}

fn refused(schema: &str) -> String {
    match compile(schema) {
        Ok(_) => panic!("{schema} compiled"),
        Err(e) => e.0,
    }
}

#[test]
fn hostile_schemas_are_refused() {
    let deep = format!(
        "{}{{}}{}",
        r#"{"type":"array","items":"#.repeat(40),
        "}".repeat(40)
    );
    assert!(refused(&deep).contains("deeper than 32"));
    let fine = format!(
        "{}{{}}{}",
        r#"{"type":"array","items":"#.repeat(30),
        "}".repeat(30)
    );
    compile(&fine).unwrap();
    let wide: Vec<String> = (0..3000)
        .map(|i| format!("\"p{i}\":{{\"type\":\"string\"}}"))
        .collect();
    let wide = format!(
        "{{\"type\":\"object\",\"properties\":{{{}}}}}",
        wide.join(",")
    );
    assert!(refused(&wide).contains("more than 2048"));
    let branches: Vec<String> = (0..3000).map(|i| format!("{{\"const\":{i}}}")).collect();
    let branches = format!("{{\"anyOf\":[{}]}}", branches.join(","));
    assert!(refused(&branches).contains("more than 2048"));
    for (schema, why) in [
        (r##"{"$ref":"#"}"##, "cyclic"),
        (
            r##"{"$defs":{"a":{"$ref":"#/$defs/b"},"b":{"$ref":"#/$defs/a"}},"$ref":"#/$defs/a"}"##,
            "cyclic",
        ),
        (
            r##"{"type":"object","properties":{"next":{"$ref":"#"}}}"##,
            "cyclic",
        ),
        (r##"{"$ref":"#/$defs/missing"}"##, "names nothing"),
        (r#"{"$ref":"other.json#/a"}"#, "names nothing"),
        (r#"{"type":"strin"}"#, "unknown type"),
        (r#"{"type":["string","string"]}"#, "distinct"),
        (r#"{"type":7}"#, "type"),
        (
            r#"{"type":"string","pattern":"^a"}"#,
            "\"pattern\" is not supported",
        ),
        (r#"{"type":"string","format":"email"}"#, "not supported"),
        (r#"{"type":"integer","minimum":0}"#, "not supported"),
        (
            r#"{"type":"array","items":[{"type":"string"}]}"#,
            "prefixItems",
        ),
        (r#"{"type":"string","minLength":-1}"#, "minLength"),
        (r#"{"type":"string","maxLength":1.5}"#, "maxLength"),
        (r#"{"type":"object","properties":[]}"#, "properties"),
        (r#"{"type":"object","required":"a"}"#, "required"),
        (r#"{"type":"object","required":["a","a"]}"#, "repeated"),
        (
            r#"{"type":"object","additionalProperties":1}"#,
            "additionalProperties",
        ),
        (r#"{"type":"string","type":"null"}"#, "repeated keyword"),
        (r#"{"enum":[]}"#, "enum"),
        (r#"{"enum":[1],"const":1}"#, "beside const"),
        (r#"{"enum":["a"],"minLength":1}"#, "beside"),
        (r#"{"anyOf":[]}"#, "no schemas"),
        (r#"{"anyOf":[{"type":"string"}],"type":"string"}"#, "beside"),
        (
            r#"{"allOf":[{"type":"string"},{"maxLength":2}]}"#,
            "only one",
        ),
        (
            r#"{"oneOf":[{"type":"integer"},{"type":"number"}]}"#,
            "may match one value",
        ),
        (
            r#"{"oneOf":[{"type":"string"},{"const":"a"}]}"#,
            "may match one value",
        ),
        (r#"{"$defs":[]}"#, "$defs"),
        ("7", "neither an object nor a boolean"),
        ("false", "no value"),
        (
            r#"{"type":"object","required":["a"],"additionalProperties":false}"#,
            "no value",
        ),
        (
            r#"{"type":"string","minLength":3,"maxLength":2}"#,
            "no value",
        ),
        (r#"{"type":"array","items":false,"minItems":1}"#, "no value"),
        (r#"{"type":"integer","enum":["a"]}"#, "no value"),
    ] {
        let e = refused(schema);
        assert!(e.contains(why), "{schema}: {e}");
    }
    // Disjoint oneOf branches compile; unsatisfiable branches drop out.
    compile(r#"{"oneOf":[{"type":"integer"},{"type":"string"},{"enum":[true]}]}"#).unwrap();
    check(
        r#"{"anyOf":[{"type":"string","minLength":2,"maxLength":1},{"type":"null"}]}"#,
        &["null"],
        &[r#""""#],
    );
}

/// A test-side validator for the supported keywords, written from the
/// JSON Schema text and not from the stepper.
fn valid(v: &Json, s: &Json, root: &Json) -> bool {
    let m = match s {
        Json::Bool(b) => return *b,
        Json::Object(m) => m,
        _ => return false,
    };
    let get = |k: &str| m.iter().find(|(n, _)| n == k).map(|(_, v)| v);
    if let Some(Json::String(p)) = get("$ref") {
        let mut at = root;
        for t in p
            .trim_start_matches('#')
            .split('/')
            .filter(|t| !t.is_empty())
        {
            let t = t.replace("~1", "/").replace("~0", "~");
            let Json::Object(o) = at else { return false };
            at = &o.iter().find(|(k, _)| *k == t).unwrap().1;
        }
        return valid(v, at, root);
    }
    let text = go_json::write_json(v);
    if let Some(Json::Array(bs)) = get("anyOf") {
        return bs.iter().any(|b| valid(v, b, root));
    }
    if let Some(Json::Array(bs)) = get("oneOf") {
        return bs.iter().filter(|b| valid(v, b, root)).count() == 1;
    }
    if let Some(Json::Array(bs)) = get("allOf") {
        return bs.iter().all(|b| valid(v, b, root));
    }
    if let Some(Json::Array(e)) = get("enum")
        && !e.iter().any(|x| go_json::write_json(x) == text)
    {
        return false;
    }
    if let Some(c) = get("const")
        && go_json::write_json(c) != text
    {
        return false;
    }
    let types: Vec<&str> = match get("type") {
        Some(Json::String(t)) => vec![t],
        Some(Json::Array(ts)) => ts
            .iter()
            .map(|t| match t {
                Json::String(t) => t.as_str(),
                _ => "",
            })
            .collect(),
        _ => Vec::new(),
    };
    let integer = |n: &str| n.parse::<f64>().is_ok_and(|f| f.fract() == 0.0);
    if !types.is_empty()
        && !types.iter().any(|t| match (*t, v) {
            ("null", Json::Null)
            | ("boolean", Json::Bool(_))
            | ("string", Json::String(_))
            | ("array", Json::Array(_))
            | ("object", Json::Object(_))
            | ("number", Json::Number(_)) => true,
            ("integer", Json::Number(n)) => integer(n),
            _ => false,
        })
    {
        return false;
    }
    let num = |k: &str| match get(k) {
        Some(Json::Number(n)) => n.parse::<usize>().ok(),
        _ => None,
    };
    match v {
        Json::String(st) => {
            let n = st.chars().count();
            num("minLength").is_none_or(|m| n >= m) && num("maxLength").is_none_or(|m| n <= m)
        }
        Json::Array(items) => {
            num("minItems").is_none_or(|m| items.len() >= m)
                && num("maxItems").is_none_or(|m| items.len() <= m)
                && get("items").is_none_or(|i| items.iter().all(|x| valid(x, i, root)))
        }
        Json::Object(members) => {
            let props = match get("properties") {
                Some(Json::Object(p)) => p.as_slice(),
                _ => &[],
            };
            let required_ok = match get("required") {
                Some(Json::Array(r)) => r
                    .iter()
                    .all(|n| matches!(n, Json::String(n) if members.iter().any(|(k, _)| k == n))),
                _ => true,
            };
            let distinct = members
                .iter()
                .enumerate()
                .all(|(i, (k, _))| !members.iter().take(i).any(|(j, _)| j == k));
            required_ok
                && distinct
                && members
                    .iter()
                    .all(|(k, x)| match props.iter().find(|(p, _)| p == k) {
                        Some((_, ps)) => valid(x, ps, root),
                        None => match get("additionalProperties") {
                            None => true,
                            Some(a) => valid(x, a, root),
                        },
                    })
        }
        _ => true,
    }
}

/// From the empty text, steps of random legal bytes (then the closing
/// ones first): every prefix met has a legal byte or is whole, and the
/// whole text is JSON the validator takes.
fn walk(schema: &str, seed: u64, wander: usize) -> String {
    let doc = go_json::parse(schema).unwrap();
    let mut st = stepper(schema);
    let mut out: Vec<u8> = Vec::new();
    let mut rng = seed | 1;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    for step in 0..20_000 {
        let legal: Vec<u8> = (0..=255_u8)
            .filter(|b| st.can_advance_bytes(&[*b]))
            .collect();
        if legal.is_empty() {
            assert!(
                st.is_complete(),
                "{schema}: a dead end after {:?}",
                String::from_utf8_lossy(&out)
            );
            break;
        }
        if st.is_complete() && (step >= wander || next() % 3 == 0) {
            break;
        }
        let b = if step < wander {
            legal[(next() % legal.len() as u64) as usize]
        } else {
            *b"\"]}0e"
                .iter()
                .find(|b| legal.contains(b))
                .or_else(|| legal.iter().find(|b| !b" \t\r\n".contains(b)))
                .unwrap_or(&legal[0])
        };
        st.advance_bytes(&[b]).unwrap();
        out.push(b);
    }
    assert!(
        st.is_complete(),
        "{schema}: unfinished {:?}",
        String::from_utf8_lossy(&out)
    );
    let text = String::from_utf8(out).expect("UTF-8");
    let v = go_json::parse(&text).unwrap_or_else(|e| panic!("{schema}: {text:?}: {}", e.0));
    assert!(valid(&v, &doc, &doc), "{schema}: {text}");
    text
}

#[test]
fn random_walks_meet_no_dead_end() {
    let corpus = [
        r#"{"type":"object","properties":{"slot_0":{"type":"string","description":"The assistant reply to the conversation message."}},"required":["slot_0"],"additionalProperties":false}"#,
        r#"{"type":"string","minLength":3,"maxLength":5}"#,
        r#"{"type":"array","items":{"type":"integer"},"minItems":2,"maxItems":4}"#,
        r#"{"type":["number","null","boolean"]}"#,
        r#"{"enum":["alpha","alphabet","beta",12,-3.5,null,[1,2],{"k":"v"}]}"#,
        r#"{"type":"object","properties":{"a":{"type":"object","properties":{"b":{"type":"array","items":{"type":"string","maxLength":2}}},"required":["b"],"additionalProperties":false},"c":{"const":true}},"required":["a","c"],"additionalProperties":false}"#,
        r#"{"type":"object","properties":{"n":{"type":"integer"}},"additionalProperties":{"type":"string","maxLength":1}}"#,
        r##"{"$defs":{"leaf":{"type":"string"},"pair":{"type":"array","items":{"$ref":"#/$defs/leaf"},"minItems":2,"maxItems":2}},"anyOf":[{"$ref":"#/$defs/pair"},{"$ref":"#/$defs/leaf"}]}"##,
        r#"{"oneOf":[{"type":"object","properties":{"kind":{"const":"a"},"x":{"type":"number"}},"required":["kind","x"],"additionalProperties":false},{"type":"object","properties":{"kind":{"const":"b"}},"required":["kind"],"additionalProperties":false}]}"#,
        "true",
        r#"{"type":"object"}"#,
        r#"{"type":"array","items":{"type":"array","items":{"type":"array"}}}"#,
    ];
    for schema in corpus {
        for seed in 1..=6 {
            walk(schema, seed * 0x9e37_79b9, 60);
        }
    }
    // A long open walk stays within the nesting bound and still ends.
    for seed in 1..=4 {
        walk("true", seed * 7_777, 600);
    }
}

#[test]
fn open_values_nest_32_deep_at_most() {
    let mut st = stepper("true");
    st.advance_bytes(&b"[".repeat(VALUE_DEPTH_MAX)).unwrap();
    assert!(!st.can_advance_bytes(b"["));
    assert!(!st.can_advance_bytes(b"{"));
    assert!(st.can_advance_bytes(b"1"), "a scalar still ends it");
    st.advance_bytes(b"1").unwrap();
    st.advance_bytes(&b"]".repeat(VALUE_DEPTH_MAX)).unwrap();
    assert!(st.is_complete());
}

#[test]
fn branches_stay_bounded_and_live() {
    // 100 object branches differing only by their keys' last letters: the
    // first byte keeps more than the bound alive.
    let branches: Vec<String> = (0..100)
        .map(|i| {
            format!(
                "{{\"type\":\"object\",\"properties\":{{\"key{i:03}\":{{\"type\":\"integer\"}}}},\"required\":[\"key{i:03}\"],\"additionalProperties\":false}}"
            )
        })
        .collect();
    let schema = format!("{{\"anyOf\":[{}]}}", branches.join(","));
    let mut st = stepper(&schema);
    st.advance_bytes(b"{").unwrap();
    assert_eq!(st.branches(), BRANCHES_MAX);
    st.advance_bytes(br#""key0"#).unwrap();
    assert!(st.branches() <= BRANCHES_MAX);
    // The kept branches still finish.
    st.advance_bytes(br#"07":5}"#).unwrap();
    assert!(st.is_complete());
}

/// A stepper that counts its checks.
struct Counted<'a> {
    inner: &'a SchemaStepper,
    calls: Cell<usize>,
}

impl Constraint for Counted<'_> {
    fn can_advance_bytes(&self, bytes: &[u8]) -> bool {
        self.calls.set(self.calls.get() + 1);
        self.inner.can_advance_bytes(bytes)
    }

    fn is_complete(&self) -> bool {
        self.inner.is_complete()
    }
}

/// A vocabulary: a token a byte, then a few words, an empty token and
/// the end token (last).
fn vocab() -> (Vec<Vec<u8>>, u32) {
    let mut v: Vec<Vec<u8>> = (0..=255_u8).map(|b| vec![b]).collect();
    for w in [&br#"{"a":"#[..], b"true", b"Sure", b""] {
        v.push(w.to_vec());
    }
    v.push(Vec::new());
    let eos = (v.len() - 1) as u32;
    (v, eos)
}

fn scores(n: usize, top: &[(u32, f32)]) -> Vec<f32> {
    let mut l = vec![0.0_f32; n];
    for (t, s) in top {
        l[*t as usize] = *s;
    }
    l
}

#[test]
fn the_argmax_is_checked_first() {
    let (v, eos) = vocab();
    let is_eos = |t: u32| t == eos;
    let s = stepper(
        r#"{"type":"object","properties":{"a":{"type":"boolean"}},"required":["a"],"additionalProperties":false}"#,
    );
    let c = Counted {
        inner: &s,
        calls: Cell::new(0),
    };
    // The top token is legal: one check, it is taken.
    let l = scores(v.len(), &[(256, 9.0), (b'{'.into(), 8.0)]);
    assert_eq!(select_constrained_token(&c, &l, &v, is_eos), Some(256));
    assert_eq!(c.calls.get(), 1);
    // Illegal tops are skipped for the best legal one.
    c.calls.set(0);
    let l = scores(
        v.len(),
        &[
            (258, 9.0),
            (b'S'.into(), 8.5),
            (eos, 8.0),
            (b'{'.into(), 3.0),
            (b' '.into(), 2.0),
        ],
    );
    assert_eq!(
        select_constrained_token(&c, &l, &v, is_eos),
        Some(u32::from(b'{'))
    );
    assert!(c.calls.get() >= 3);
    // Ties go to the lower id; an empty token is never taken.
    let l = scores(v.len(), &[(259, 9.0)]);
    assert_eq!(
        select_constrained_token(&s, &l, &v, is_eos),
        Some(u32::from(b'\t'))
    );
    // NaN and infinite scores are passed over while a finite one is legal.
    let mut l = scores(v.len(), &[(b'{'.into(), 1.0)]);
    l[256] = f32::NAN;
    l[u32::from(b' ') as usize] = f32::INFINITY;
    assert_eq!(
        select_constrained_token(&s, &l, &v, is_eos),
        Some(u32::from(b'{'))
    );
    // Only masked legal tokens: still found (not a dead end).
    let mut l = vec![f32::NEG_INFINITY; v.len()];
    l[usize::from(b'x')] = 5.0;
    assert_eq!(
        select_constrained_token(&s, &l, &v, is_eos),
        Some(u32::from(b'\t'))
    );
    // Nothing legal at all: none.
    let mut done = stepper(r#"{"const":true}"#);
    done.advance_bytes(b"true").unwrap();
    let narrow = vec![vec![b'x'], Vec::new()];
    assert_eq!(
        select_constrained_token(&done, &[1.0, 0.0], &narrow, |t| t == 9),
        None
    );
}

#[test]
fn the_end_token_only_when_whole() {
    let (v, eos) = vocab();
    let is_eos = |t: u32| t == eos;
    let mut s = stepper(r#"{"type":"boolean"}"#);
    let l = scores(v.len(), &[(eos, 9.0), (b't'.into(), 1.0)]);
    assert_eq!(
        select_constrained_token(&s, &l, &v, is_eos),
        Some(u32::from(b't'))
    );
    s.advance_bytes(b"true").unwrap();
    // Whole: the end token is the only token left, whatever its score.
    let l = scores(v.len(), &[(b'x'.into(), 9.0), (257, 8.0), (eos, -5.0)]);
    assert_eq!(select_constrained_token(&s, &l, &v, is_eos), Some(eos));
    // A whole number may go on or end: the better of the two.
    let mut n = stepper(r#"{"type":"integer"}"#);
    n.advance_bytes(b"4").unwrap();
    let l = scores(v.len(), &[(eos, 2.0), (b'2'.into(), 3.0)]);
    assert_eq!(
        select_constrained_token(&n, &l, &v, is_eos),
        Some(u32::from(b'2'))
    );
    let l = scores(v.len(), &[(eos, 4.0), (b'2'.into(), 3.0)]);
    assert_eq!(select_constrained_token(&n, &l, &v, is_eos), Some(eos));
}

const REPLY: &str = r#"{"type":"object","properties":{"slot_0":{"type":"string"}},"required":["slot_0"],"additionalProperties":false}"#;

fn guide(tools: &[&str], suppress: bool, prompt: &str) -> AnswerGuide {
    guide_of(REPLY, tools, suppress, prompt)
}

fn guide_of(schema: &str, tools: &[&str], suppress: bool, prompt: &str) -> AnswerGuide {
    let schema = Arc::new(compile(schema).unwrap());
    let tools: Vec<String> = tools.iter().map(|t| (*t).to_owned()).collect();
    AnswerGuide::new(&schema, &tools, suppress, prompt).unwrap()
}

fn feed(g: &mut AnswerGuide, s: &str) -> bool {
    let ok = g.can_advance_bytes(s.as_bytes());
    assert_eq!(ok, g.clone().feed(s.as_bytes()));
    ok && g.feed(s.as_bytes())
}

const BOUNDARY: &str = "<|message_user|><|content_text|>hi<|end_message|>";

#[test]
fn the_guide_frames_an_inkling_answer() {
    let mut g = guide(&[], false, BOUNDARY);
    assert!(!g.answering() && !g.is_complete());
    assert!(!g.can_advance_bytes(b"{"), "no answer before its frame");
    assert!(feed(&mut g, "<|message_model|><|content_thinking|>"));
    // A thought is free: braces, quotes, half markers.
    assert!(feed(&mut g, "Think {\"not\": json] <|end <|message"));
    assert!(!g.is_complete(), "no end inside a thought");
    assert!(
        !g.can_advance_bytes(b"<|content_text|>"),
        "another marker inside a thought"
    );
    assert!(feed(&mut g, "<|end_message|>"));
    assert!(
        !g.can_advance_bytes(b"<|message_model|><|content_thinking|>"),
        "a second thought"
    );
    assert!(feed(&mut g, "<|message_model|><|content_text|>"));
    assert!(g.answering());
    assert!(!g.can_advance_bytes(b"Sure"));
    assert!(feed(&mut g, " {\"slot_0\":\"a <|end_message|> b\"}"));
    assert!(g.is_complete());
    assert!(
        !g.can_advance_bytes(b"<|end_message|>"),
        "the end token, not the marker"
    );
    assert!(!g.can_advance_bytes(b" "));

    // Effort none: no thought; the answer frame at once.
    let mut g = guide(&[], true, BOUNDARY);
    assert!(!g.can_advance_bytes(b"<|message_model|><|content_thinking|>"));
    assert!(feed(
        &mut g,
        "<|message_model|><|content_text|>{\"slot_0\":\"\"}"
    ));
    assert!(g.is_complete());

    // A prompt ending in the answer frame (or unframed): the value now; in
    // the thought frame: thinking.
    let mut g = guide(&[], false, "x<|message_model|><|content_text|>\n");
    assert!(g.answering() && feed(&mut g, "{\"slot_0\":\"z\"}"));
    let mut g = guide(&[], false, "x<|message_model|><|content_thinking|>");
    assert!(feed(
        &mut g,
        "hmm<|end_message|><|message_model|><|content_text|>"
    ));
}

#[test]
fn the_guide_takes_a_declared_call() {
    let mut g = guide(&["get_temp", "get"], false, BOUNDARY);
    assert!(!g.can_advance_bytes(b"<|message_model|>other<|content_invoke_tool_json|>"));
    assert!(!g.can_advance_bytes(b"<|message_model|>get_temp<|content_invoke_tool_text|>"));
    assert!(feed(
        &mut g,
        "<|message_model|>get_temp<|content_invoke_tool_json|>"
    ));
    assert!(g.answering());
    assert!(
        !g.can_advance_bytes(br#"{"name":"get""#),
        "the frame's own name"
    );
    assert!(!g.can_advance_bytes(br#"{"args":{},"x":1"#));
    assert!(feed(
        &mut g,
        r#"{"name":"get_temp","args":{"city":"Boston"}}"#
    ));
    assert!(!g.is_complete());
    assert!(!g.can_advance_bytes(b" "));
    assert!(feed(&mut g, "<|end_message|>"));
    assert!(g.is_complete());
    assert!(!g.can_advance_bytes(b"x"));
    // The answer frame is still open beside the calls.
    let mut g = guide(&["get_temp"], false, BOUNDARY);
    assert!(feed(
        &mut g,
        "<|message_model|><|content_text|>{\"slot_0\":\"7\"}"
    ));
    assert!(g.is_complete());
}

#[test]
fn the_guide_picks_from_logits() {
    let mut v: Vec<Vec<u8>> = (0..=255_u8).map(|b| vec![b]).collect();
    v.push(b"<|message_model|>".to_vec());
    v.push(b"<|content_text|>".to_vec());
    v.push(Vec::new());
    let eos = 258;
    let short = r#"{"type":"object","properties":{"slot_0":{"type":"string","maxLength":4}},"required":["slot_0"],"additionalProperties":false}"#;
    let mut g = guide_of(short, &[], true, BOUNDARY);
    let is_eos = |t: u32| t == eos;
    let mut text = Vec::new();
    // A model that wants to say "S" forever, the end token second,
    // whitespace last.
    let mut ended = false;
    for _ in 0..64 {
        let mut top = vec![
            (u32::from(b'S'), 9.0),
            (eos, 8.0),
            (256, 1.0),
            (257, 1.0),
            (u32::from(b'{'), 0.5),
            (u32::from(b'"'), 0.4),
        ];
        top.extend(b" \t\r\n".iter().map(|b| (u32::from(*b), -1.0)));
        let t = g.pick(&scores(v.len(), &top), &v, is_eos).unwrap();
        if t == eos {
            ended = true;
            break;
        }
        text.extend_from_slice(&v[t as usize]);
    }
    assert!(ended && g.is_complete());
    let text = String::from_utf8(text).unwrap();
    assert_eq!(
        text,
        r#"<|message_model|><|content_text|>{"slot_0":"SSSS"}"#
    );
}

#[test]
fn debug_prints_counts_only() {
    let s = stepper(r#"{"const":"secret"}"#);
    let printed = format!(
        "{s:?} {:?} {:?}",
        compile(r#"{"const":"secret"}"#).unwrap(),
        guide(&[], false, BOUNDARY)
    );
    assert!(!printed.contains("secret"), "{printed}");
}

#[test]
fn a_long_required_list_is_cheap_to_refuse() {
    // 200,000 names: refused by the node bound, not after a quadratic scan.
    let names: Vec<String> = (0..200_000).map(|i| format!("\"n{i}\"")).collect();
    let schema = format!("{{\"type\":\"object\",\"required\":[{}]}}", names.join(","));
    let t = std::time::Instant::now();
    assert!(refused(&schema).contains("more than 2048"));
    assert!(t.elapsed().as_secs() < 5);
    let twice = r#"{"type":"object","properties":{"a":{}},"required":["a","b","a"]}"#;
    assert!(refused(twice).contains("repeated"));
}

#[test]
fn nested_unions_and_diamonds_stay_bounded_and_fast() {
    // 7 levels x 16 branches of nested anyOf through $defs: 16^7 = 268M
    // unflattened paths, but flattening + early BRANCHES_MAX cap keeps
    // stepping instant and bounded.
    let mut defs = Vec::new();
    defs.push(r#""d0":{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"],"additionalProperties":false}"#.to_owned());
    for l in 1..=7 {
        let prev = format!("{{\"$ref\":\"#/$defs/d{}\"}}", l - 1);
        let items: Vec<&str> = (0..16).map(|_| prev.as_str()).collect();
        defs.push(format!("\"d{l}\":{{\"anyOf\":[{}]}}", items.join(",")));
    }
    let nested = format!(
        "{{\"$defs\":{{{}}},\"$ref\":\"#/$defs/d7\"}}",
        defs.join(",")
    );
    let mut st = stepper(&nested);
    let t = std::time::Instant::now();
    st.advance_bytes(b"{").unwrap();
    assert!(
        t.elapsed().as_millis() < 500,
        "nested union step took {:?}",
        t.elapsed()
    );
    assert!(st.branches() <= BRANCHES_MAX);
    st.advance_bytes(br#""a":1}"#).unwrap();
    assert!(st.is_complete());

    // Distinct nested branches exceeding BRANCHES_MAX (6 levels x 2 distinct
    // leaves flattened or capped in start()).
    let mut wide_defs = Vec::new();
    for i in 0..80 {
        wide_defs.push(format!(
            "\"k{i}\":{{\"type\":\"object\",\"properties\":{{\"k{i:03}\":{{\"type\":\"integer\"}}}},\"required\":[\"k{i:03}\"],\"additionalProperties\":false}}"
        ));
    }
    let g1: Vec<String> = (0..40)
        .map(|i| format!("{{\"$ref\":\"#/$defs/k{i}\"}}"))
        .collect();
    let g2: Vec<String> = (40..80)
        .map(|i| format!("{{\"$ref\":\"#/$defs/k{i}\"}}"))
        .collect();
    let wide = format!(
        "{{\"$defs\":{{{}}},\"anyOf\":[{{\"anyOf\":[{}]}},{{\"anyOf\":[{}]}}]}}",
        wide_defs.join(","),
        g1.join(","),
        g2.join(",")
    );
    let mut st = stepper(&wide);
    st.advance_bytes(b"{").unwrap();
    assert_eq!(st.branches(), BRANCHES_MAX);
    st.advance_bytes(br#""k005":9}"#).unwrap();
    assert!(st.is_complete());
}

#[test]
fn memoized_refs_cannot_bypass_depth_limit() {
    // Pre-warm d80..d0 via root properties so each $ref hits the memo table
    // at shallow depth, yet d0 expands to 80 nested arrays.
    let mut defs = vec![r#""d80":{"type":"integer"}"#.to_owned()];
    for i in (0..80).rev() {
        defs.push(format!(
            "\"d{i}\":{{\"type\":\"array\",\"items\":{{\"$ref\":\"#/$defs/d{}\"}}}}",
            i + 1
        ));
    }
    let props: Vec<String> = (0..=80)
        .rev()
        .map(|i| format!("\"p{i}\":{{\"$ref\":\"#/$defs/d{i}\"}}"))
        .collect();
    let schema = format!(
        "{{\"$defs\":{{{}}},\"type\":\"object\",\"properties\":{{{}}}}}",
        defs.join(","),
        props.join(",")
    );
    assert!(refused(&schema).contains("deeper than 32"));

    // A shallow shared $ref reused multiple times stays within the bound.
    let ok = r##"{"$defs":{"leaf":{"type":"array","items":{"type":"integer"}}},"type":"object","properties":{"a":{"$ref":"#/$defs/leaf"},"b":{"$ref":"#/$defs/leaf"}},"required":["a","b"],"additionalProperties":false}"##;
    let mut st = stepper(ok);
    st.advance_bytes(br#"{"a":[1],"b":[2]}"#).unwrap();
    assert!(st.is_complete());
}

#[test]
fn one_of_refuses_overlapping_array_and_object_consts() {
    assert!(refused(r#"{"oneOf":[{"const":[1]},{"const":[1.0]}]}"#).contains("oneOf branches"));
    assert!(
        refused(r#"{"oneOf":[{"const":{"a":1,"b":2}},{"const":{"b":2,"a":1}}]}"#)
            .contains("oneOf branches")
    );
    // Disjoint top-level kinds (array vs object) remain accepted.
    let mut st = stepper(r#"{"oneOf":[{"const":[1]},{"const":{"a":1}}]}"#);
    st.advance_bytes(b"[1]").unwrap();
    assert!(st.is_complete());
}

#[test]
fn schema_compiler_bounds_enums_types_refs_and_unions() {
    // #6: large enum values are charged against SCHEMA_NODES_MAX.
    let big_enum: Vec<String> = (0..SCHEMA_NODES_MAX + 5)
        .map(|i| format!("\"v{i}\""))
        .collect();
    let enum_schema = format!("{{\"enum\":[{}]}}", big_enum.join(","));
    assert!(refused(&enum_schema).contains("schema nodes"));

    // #13: unknown type names in a huge type list are refused immediately on item 0.
    let bad_types: Vec<String> = (0..10_000).map(|i| format!("\"bogus{i}\"")).collect();
    let type_schema = format!("{{\"type\":[{}]}}", bad_types.join(","));
    assert!(refused(&type_schema).contains("unknown type"));

    // #14: repeated cached $refs to a union are charged against SCHEMA_NODES_MAX.
    let refs: Vec<&str> = vec![r##"{"$ref":"#/$defs/u"}"##; SCHEMA_NODES_MAX + 5];
    let union_ref_schema = format!(
        r#"{{"$defs":{{"u":{{"anyOf":[{{"type":"string"}},{{"type":"integer"}}]}}}},"anyOf":[{}]}}"#,
        refs.join(",")
    );
    assert!(refused(&union_ref_schema).contains("schema nodes"));

    // #21: distinct $refs pointing to `true` are charged against SCHEMA_NODES_MAX.
    let defs: Vec<String> = (0..SCHEMA_NODES_MAX + 5)
        .map(|i| format!("\"d{i}\":true"))
        .collect();
    let pointers: Vec<String> = (0..SCHEMA_NODES_MAX + 5)
        .map(|i| format!(r##"{{"$ref":"#/$defs/d{i}"}}"##))
        .collect();
    let distinct_refs_schema = format!(
        "{{\"$defs\":{{{}}},\"anyOf\":[{}]}}",
        defs.join(","),
        pointers.join(",")
    );
    assert!(refused(&distinct_refs_schema).contains("schema nodes"));

    // #6 + #15: disjointness of moderate sorted enum lists still succeeds quickly,
    // while overlapping string enums in oneOf are refused (kills M12).
    let a: Vec<String> = (0..200).map(|i| format!("\"a{i:03}\"")).collect();
    let b: Vec<String> = (0..200).map(|i| format!("\"b{i:03}\"")).collect();
    let one_of_enums = format!(
        "{{\"oneOf\":[{{\"enum\":[{}]}},{{\"enum\":[{}]}}]}}",
        a.join(","),
        b.join(",")
    );
    let mut st = stepper(&one_of_enums);
    st.advance_bytes(br#""b123""#).unwrap();
    assert!(st.is_complete());
    assert!(
        refused(r#"{"oneOf":[{"enum":["a","b","c"]},{"enum":["c","d"]}]}"#)
            .contains("oneOf branches")
    );
}
