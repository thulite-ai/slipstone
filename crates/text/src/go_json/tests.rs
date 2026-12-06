// TestPythonJSON, TestPythonJSONCompact, TestPythonJSONGoValues, TestPythonJSONErrors and
// FuzzPythonJSON's seeds from Ollama's model/renderers/json_test.go (MIT licence), see
// LICENSE-ollama, plus cases for the encoding/json behaviour the renderer's bytes depend on.
// TestMarshalWithSpaces covers json.go's marshalWithSpaces, which Inkling 2 does not use.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::too_many_lines,
    clippy::items_after_statements,
    clippy::integer_division,
    reason = "test code: a failed expectation panics, and Go's test tables are kept whole"
)]

use std::collections::BTreeMap;

use super::*;
use crate::api::{ToolFunctionParameters, ToolPropertiesMap, ToolProperty};
use crate::parsers::inkling2::{inkling2_tool_arguments, inkling2_tool_value};

fn raw(s: &str) -> Any {
    Any::Raw(s.to_owned())
}

#[test]
fn test_python_json() {
    // Expected values come from Python's json.dumps(ensure_ascii=False).
    let cases: &[(&str, &str, usize, &str)] = &[
        ("null", "null", 0, "null"),
        ("booleans", "[true,false]", 0, "[true, false]"),
        (
            "integers",
            "[0,-7,-0,12345678901234567890123]",
            0,
            "[0, -7, 0, 12345678901234567890123]",
        ),
        (
            "floats",
            "[1.0,1.50,0.1,-0.0,123456789.123456789]",
            0,
            "[1.0, 1.5, 0.1, -0.0, 123456789.12345679]",
        ),
        (
            "exponent spellings",
            "[1e6,1E6,1e+6,2.5E-3]",
            0,
            "[1000000.0, 1000000.0, 1000000.0, 0.0025]",
        ),
        (
            "exponent thresholds",
            "[1e15,1e16,9999999999999998.0,1e-4,9.999e-5,1e-5]",
            0,
            "[1000000000000000.0, 1e+16, 9999999999999998.0, 0.0001, 9.999e-05, 1e-05]",
        ),
        (
            "float limits",
            "[5e-324,1.7976931348623157e308,1e999,-1e999,1e-999,-1e-999]",
            0,
            "[5e-324, 1.7976931348623157e+308, Infinity, -Infinity, 0.0, -0.0]",
        ),
        (
            "control characters",
            r#""\u0000\u001f\b\f\n\r\t""#,
            0,
            r#""\u0000\u001f\b\f\n\r\t""#,
        ),
        (
            "quotes and backslashes",
            r#""\"\\ \\u2028""#,
            0,
            r#""\"\\ \\u2028""#,
        ),
        (
            "characters encoding/json escapes",
            r#""<>& \u003c\u003e\u0026 \u2028\u2029 \/""#,
            0,
            "\"<>& <>& \u{2028}\u{2029} /\"",
        ),
        (
            "non-ASCII",
            r#""café 中 € \u00e9 \ud83d\ude00 \u007f""#,
            0,
            "\"café 中 € é 😀 \u{7f}\"",
        ),
        (
            "empty containers",
            r#"[{},[],{"a":{}},[[]]]"#,
            0,
            r#"[{}, [], {"a": {}}, [[]]]"#,
        ),
        (
            "object order and nesting",
            r#"{"b":1,"a":[1,{"c":null}]}"#,
            0,
            r#"{"b": 1, "a": [1, {"c": null}]}"#,
        ),
        (
            "input whitespace",
            r#"{ "a" : [ 1 , 2 ] }"#,
            0,
            r#"{"a": [1, 2]}"#,
        ),
        (
            "escaped keys",
            r#"{"q\"k":1,"caf\u00e9":2}"#,
            0,
            r#"{"q\"k": 1, "café": 2}"#,
        ),
        (
            "indent 2",
            r#"{"z":{},"a":[1.0,[]]}"#,
            2,
            "{\n  \"z\": {},\n  \"a\": [\n    1.0,\n    []\n  ]\n}",
        ),
        (
            "indent 4",
            r#"[{"a":[1,2]}]"#,
            4,
            "[\n    {\n        \"a\": [\n            1,\n            2\n        ]\n    }\n]",
        ),
        ("indented scalar", r#""text""#, 2, r#""text""#),
    ];
    for (name, input, indent, want) in cases {
        let got = python_json(&raw(input), *indent).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(got, *want, "{name}");
    }
}

#[test]
fn test_python_json_compact() {
    let got = python_json_compact(&raw(r#"{"b":[1,{"d":2.0}],"a":"x, y: z"}"#)).unwrap();
    assert_eq!(got, r#"{"b":[1,{"d":2.0}],"a":"x, y: z"}"#);
    let mut inner = BTreeMap::new();
    inner.insert("z".to_owned(), Any::Number("1".to_owned()));
    inner.insert("y".to_owned(), Any::Number("1e6".to_owned()));
    let mut outer = BTreeMap::new();
    outer.insert("b".to_owned(), Any::Map(inner));
    outer.insert("a".to_owned(), Any::Null);
    assert_eq!(
        python_json_compact(&Any::Map(outer)).unwrap(),
        r#"{"a":null,"b":{"y":1000000.0,"z":1}}"#
    );
}

#[test]
fn test_python_json_go_values() {
    // A Go struct marshals its fields in declaration order; the omitempty nil field is absent.
    let v = Any::Ordered(vec![
        ("note".to_owned(), Any::String("café & <i>".to_owned())),
        ("state".to_owned(), raw(r#"{"z":1e6,"a":"<b>"}"#)),
    ]);
    assert_eq!(
        python_json(&v, 0).unwrap(),
        r#"{"note": "café & <i>", "state": {"z": 1000000.0, "a": "<b>"}}"#
    );
}

#[test]
fn test_python_json_errors() {
    for (i, input) in [
        raw(r#"{"a":}"#),
        raw("[1,]"),
        raw("{} {}"),
        raw(""),
        Any::Float(f64::NAN),
    ]
    .iter()
    .enumerate()
    {
        assert!(python_json(input, 0).is_err(), "input {i}: want error");
    }
    // Go's maxPythonJSONDepth is 64.
    for depth in [64, 65] {
        let input = "[".repeat(depth) + "0" + &"]".repeat(depth);
        let err = python_json(&raw(&input), 2).err();
        assert_eq!(err.is_none(), depth <= 64, "nesting {depth}: {err:?}");
    }
}

#[test]
fn fuzz_python_json_seed_corpus() {
    for seed in [
        r#"{"z":1e6,"a":["café",true,null]}"#,
        "[[],{}]",
        r#""\u2028\ud83d\ude00""#,
        "[-0,-0.0,1e-999,12345678901234567890]",
        r#"{"a":1,"a":2}"#,
    ] {
        let want = unmarshal_any(seed, false).unwrap();
        for indent in [0, 2] {
            let Ok(out) = python_json(&raw(seed), indent) else {
                continue;
            };
            let got = unmarshal_any(&out, false)
                .unwrap_or_else(|e| panic!("{seed:?} rendered as {out:?}: {e}"));
            assert_eq!(got, want, "{seed:?} rendered as {out:?}");
        }
    }
}

#[test]
fn go_float_marshal_format() {
    // encoding/json floatEncoder: 'f' between 1e-6 and 1e21, else 'e' with e-09 cleaned to e-9.
    for (f, want) in [
        (0.0, "0"),
        (-0.0, "-0"),
        (1.5, "1.5"),
        (0.000_001, "0.000001"),
        (1e-7, "1e-7"),
        (1.5e-10, "1.5e-10"),
        (1e20, "100000000000000000000"),
        (1e21, "1e+21"),
        (123_456_789.123_456_79, "123456789.12345679"),
        (-2.5e300, "-2.5e+300"),
    ] {
        assert_eq!(marshal_float(f).unwrap(), want, "{f:e}");
    }
    assert!(marshal_float(f64::NAN).is_err());
    assert!(marshal_float(f64::INFINITY).is_err());
}

#[test]
fn go_quote_and_marshal() {
    assert_eq!(
        quote("<a & b>\u{2028}", true),
        r#""\u003ca \u0026 b\u003e\u2028""#
    );
    assert_eq!(quote("<a & b>\u{2028}", false), "\"<a & b>\\u2028\"");
    assert_eq!(
        quote("\u{0}\u{1f}\"\\\n\t\u{7f}", false),
        "\"\\u0000\\u001f\\\"\\\\\\n\\t\u{7f}\""
    );
    let mut m = BTreeMap::new();
    m.insert("b".to_owned(), Any::Float(1.0));
    m.insert(
        "a".to_owned(),
        Any::Number("12345678901234567890".to_owned()),
    );
    let ordered = Any::Ordered(vec![
        ("z".to_owned(), Any::Map(m)),
        ("y".to_owned(), raw(" [1, {\"x\" : null}] ")),
        ("x".to_owned(), Any::Array(vec![])),
    ]);
    assert_eq!(
        marshal(&ordered, true).unwrap(),
        r#"{"z":{"a":12345678901234567890,"b":1},"y":[1,{"x":null}],"x":[]}"#
    );
    assert!(marshal(&Any::Number("1.".to_owned()), true).is_err());
    assert_eq!(marshal(&Any::Number(String::new()), true).unwrap(), "0");
}

#[test]
fn go_decoding_rules() {
    // A lone surrogate becomes U+FFFD; the last repeated key wins in a map.
    let Any::Map(m) = &unmarshal_any(r#"{"a":"\ud800x","a":2,"b":1.0}"#, false).unwrap() else {
        panic!("not a map");
    };
    assert_eq!(m.get("a"), Some(&Any::Float(2.0)));
    let Any::Map(m) = &unmarshal_any(r#"{"s":"\ud800x"}"#, true).unwrap() else {
        panic!("not a map");
    };
    assert_eq!(m.get("s"), Some(&Any::String("\u{fffd}x".to_owned())));
    assert_eq!(
        unmarshal_any("1.50", true).unwrap(),
        Any::Number("1.50".to_owned())
    );
    assert!(
        unmarshal_any("1e400", false).is_err(),
        "float64 overflow is an error"
    );
    for bad in [
        "",
        "01",
        "1.",
        "+1",
        "[1,]",
        "{\"a\" 1}",
        "nul",
        "\"\\x\"",
        "1 2",
    ] {
        assert!(parse(bad).is_err(), "{bad:?} must not parse");
    }
    assert!(matches!(decode_first(""), DecodeFirst::Eof));
    assert!(matches!(
        decode_first("{\"a\":"),
        DecodeFirst::UnexpectedEof
    ));
    assert!(matches!(decode_first("{\"a\":}"), DecodeFirst::Syntax));
    assert!(matches!(decode_first("{} trailing"), DecodeFirst::Value));
}

#[test]
fn python_number_thresholds() {
    for (input, want) in [
        ("-0", "0"),
        ("7", "7"),
        ("-0.0", "-0.0"),
        ("1e16", "1e+16"),
        ("9.999e-5", "9.999e-05"),
        ("0.0001", "0.0001"),
        ("1e999", "Infinity"),
        ("-1e999", "-Infinity"),
        ("2E0", "2.0"),
    ] {
        assert_eq!(python_number(input).unwrap(), want, "{input}");
    }
}

#[test]
fn go_string_escapes_byte_by_byte() {
    // encode.go:999-1062 (appendString), and tables.go's safeSet/htmlSafeSet: each byte below a
    // space is \b, \f, \n, \r or \t when it has a short form (:1012-1021), else \u00NN (:1028);
    // DEL passes as itself (tables.go:113, :219); < > & are < > & only with
    // escapeHTML; U+2028 and U+2029 always \u2028 and \u2029 (:1052-1058).
    for b in 0u8..0x20 {
        let want = match b {
            0x08 => "\\b".to_owned(),
            0x0c => "\\f".to_owned(),
            b'\n' => "\\n".to_owned(),
            b'\r' => "\\r".to_owned(),
            b'\t' => "\\t".to_owned(),
            _ => format!("\\u00{b:02x}"),
        };
        let s = char::from(b).to_string();
        assert_eq!(quote(&s, false), format!("\"{want}\""), "{b:#04x}");
        assert_eq!(quote(&s, true), format!("\"{want}\""), "{b:#04x}");
    }
    assert_eq!(quote("\u{7f}", true), "\"\u{7f}\"");
    assert_eq!(quote("<>&", true), r#""\u003c\u003e\u0026""#);
    assert_eq!(quote("<>&", false), r#""<>&""#);
    for html in [true, false] {
        assert_eq!(quote("\u{2028}\u{2029}", html), r#""\u2028\u2029""#);
        assert_eq!(quote("\"\\/", html), r#""\"\\/""#);
    }
    // Invalid UTF-8 becomes \ufffd in Go (:1041-1046); a Rust &str cannot hold it, and a decoded
    // U+FFFD is written as itself, as Go writes a valid U+FFFD.
    assert_eq!(quote("\u{fffd}", false), "\"\u{fffd}\"");
}

#[test]
fn truncated_unicode_escape_is_refused_at_the_first_bad_byte() {
    // scanner.go:368-406: stateInStringEscU and the three states after it refuse the first
    // byte that is not a hex digit (s.error at :595), so `\u12x` is a syntax error even though
    // the input ends right after; only an escape still missing digits at the end is "more
    // input needed" (stream.go's readValue: io.ErrUnexpectedEOF). json.Unmarshal's words there
    // are scanner.eof's (scanner.go:168-174): the space it steps through stateInStringEscU*
    // is refused like any other byte; after the fourth digit the string is still open, and a
    // space is a string byte, so that end is "unexpected end of JSON input".
    let bad = "invalid character 'x' in \\u hexadecimal character escape";
    let ended = "invalid character ' ' in \\u hexadecimal character escape";
    for (input, want_first, want_err) in [
        (r#""\u12x"#, DecodeFirst::Syntax, bad),
        (r#""\ux"#, DecodeFirst::Syntax, bad),
        (r#""\u1"#, DecodeFirst::UnexpectedEof, ended),
        (r#""\u12"#, DecodeFirst::UnexpectedEof, ended),
        (r#""\u123"#, DecodeFirst::UnexpectedEof, ended),
        (r#"{"a":"\u12x"#, DecodeFirst::Syntax, bad),
        (r#""\u12x0""#, DecodeFirst::Syntax, bad),
        (
            r#""\u1234"#,
            DecodeFirst::UnexpectedEof,
            "unexpected end of JSON input",
        ),
    ] {
        assert_eq!(decode_first(input), want_first, "{input}");
        assert_eq!(parse(input), Err(Error(want_err.to_owned())), "{input}");
    }
    assert_eq!(
        parse(r#""\uD83D\uDE00""#),
        Ok(Json::String("\u{1f600}".to_owned()))
    );
}

#[test]
fn syntax_errors_quote_the_byte_as_go_does() {
    // scanner.go:600-612 (quoteChar) through strconv.Quote (quote.go:64-114, IsPrint :518).
    for (b, want) in [
        (0x00, "'\\x00'"),
        (0x07, "'\\a'"),
        (0x08, "'\\b'"),
        (b'\t', "'\\t'"),
        (b'\n', "'\\n'"),
        (0x0b, "'\\v'"),
        (0x0c, "'\\f'"),
        (b'\r', "'\\r'"),
        (0x1f, "'\\x1f'"),
        (b' ', "' '"),
        (b'\'', "'\\''"),
        (b'"', "'\"'"),
        (b'\\', "'\\\\'"),
        (b'x', "'x'"),
        (0x7f, "'\\x7f'"),
        (0x80, "'\\u0080'"),
        (0xa0, "'\\u00a0'"),
        (0xa1, "'\u{a1}'"),
        (0xad, "'\\u00ad'"),
        (0xc3, "'\u{c3}'"),
        (0xff, "'\u{ff}'"),
    ] {
        assert_eq!(quote_char(b), want, "{b:#04x}");
    }
    assert_eq!(
        parse("\"a\nb\""),
        Err(Error(
            "invalid character '\\n' in string literal".to_owned()
        ))
    );
    assert_eq!(
        parse("[1 \\]"),
        Err(Error(
            "invalid character '\\\\' after array element".to_owned()
        ))
    );
    assert_eq!(
        parse("é"),
        Err(Error(
            "invalid character '\u{c3}' looking for beginning of value".to_owned()
        ))
    );
}

/// `[` (or `{"a":`) `depth` times around a 0, closed again.
fn nested(depth: usize, open: &str, close: &str) -> String {
    let mut s = open.repeat(depth);
    s.push('0');
    s.push_str(&close.repeat(depth));
    s
}

#[test]
fn ten_thousand_levels_on_a_small_stack() {
    // scanner.go:148 (maxNestingDepth = 10000) and :180-186 (pushParseState: a stack of more
    // than 10000 is "exceeded max depth" at the bracket that opened one too many). The decoder
    // and Json's drop keep their own stacks, so a 512 KiB thread is enough.
    let run = std::thread::Builder::new()
        .stack_size(512 * 1024)
        .spawn(|| {
            for (open, close, bracket) in [("[", "]", '['), ("{\"a\":", "}", '{')] {
                let ok = nested(10_000, open, close);
                let v = parse(&ok).unwrap_or_else(|e| panic!("{open}: {e}"));
                assert!(matches!(v, Json::Array(_) | Json::Object(_)));
                drop(v);
                assert_eq!(decode_first(&ok), DecodeFirst::Value);
                let over = nested(10_001, open, close);
                let want = format!("invalid character '{bracket}' exceeded max depth");
                assert_eq!(parse(&over), Err(Error(want)), "{open}");
                assert_eq!(decode_first(&over), DecodeFirst::Syntax);
                assert!(!valid(&over));
            }
        })
        .unwrap();
    run.join().unwrap();
}

#[test]
fn ten_thousand_levels_through_every_walk_on_a_256_kib_stack() {
    // No walk in the crate recurses with the input's nesting (Go's stacks grow; a Rust thread's
    // does not): a value nested 10,000 deep (Go's limit) goes through parse, write_json,
    // to_any, clone, marshal, Inkling 2's tool-argument pass and drop, and a tool schema nested
    // as deep through its read, write, clone and drop, on a thread with 256 KiB of stack.
    // Only text is compared: the derived `PartialEq` and `Debug` still recurse.
    let run = || {
        let depth = MAX_NESTING_DEPTH;
        let arrays = format!("{}1{}", "[".repeat(depth), "]".repeat(depth));
        let objects = format!("{}1{}", "{\"a\":".repeat(depth), "}".repeat(depth));
        for text in [&arrays, &objects] {
            let doc = parse(text).unwrap();
            assert_eq!(write_json(&doc), *text);
            let any = to_any(&doc, false).unwrap();
            let copy = any.clone();
            drop(any);
            assert_eq!(marshal(&copy, false).unwrap(), *text);
            let numbers = to_any(&doc, true).unwrap();
            assert_eq!(marshal(&numbers, true).unwrap(), *text);
            let floats = inkling2_tool_value(numbers);
            assert_eq!(marshal(&floats, false).unwrap(), *text);
            drop((doc, copy, floats));
        }
        // Inkling 2's tool arguments: the native read, the UseNumber read, the per-key pass.
        let inner = format!("{}1{}", "[".repeat(depth - 1), "]".repeat(depth - 1));
        let args = format!("{{\"x\":{inner}}}");
        let doc = parse(&args).unwrap();
        let a = inkling2_tool_arguments(&doc).unwrap();
        assert_eq!(a.marshal_json().unwrap(), args);
        drop((doc, a));
        // A schema nested 9,999 JSON levels deep through anyOf, and through properties.
        let half = depth / 2 - 1;
        for (open, close) in [("{\"anyOf\":[", "]}"), ("{\"properties\":{\"a\":", "}}")] {
            let schema = format!("{}{{}}{}", open.repeat(half), close.repeat(half));
            let p = ToolProperty::unmarshal_json(&schema).unwrap();
            assert_eq!(p.marshal_json().unwrap(), schema);
            let q = p.clone();
            drop(p);
            assert_eq!(q.marshal_json().unwrap(), schema);
            drop(q);
            let map = format!("{{\"b\":{schema}}}");
            let m = ToolPropertiesMap::unmarshal_json(&map).unwrap();
            assert_eq!(m.clone().len(), 1);
            drop(m);
        }
    };
    std::thread::Builder::new()
        .stack_size(256 * 1024)
        .spawn(run)
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn an_end_inside_a_token_has_go_s_scanner_eof_words() {
    // json.Unmarshal (checkValid, then scanner.eof at scanner.go:168-174) steps a space through
    // the state the input ended in: the states that refuse a space give their own words
    // (scanner.go :364, :374-404, :417, :450, :483, :502-560), every other end is "unexpected end
    // of JSON input". json.Decoder says io.ErrUnexpectedEOF for all of them (stream.go:130-135).
    let space = |context: &str| format!("invalid character ' ' {context}");
    for (input, want) in [
        ("t", space("in literal true (expecting 'r')")),
        ("tru", space("in literal true (expecting 'e')")),
        ("f", space("in literal false (expecting 'a')")),
        ("fals", space("in literal false (expecting 'e')")),
        ("n", space("in literal null (expecting 'u')")),
        ("[nul", space("in literal null (expecting 'l')")),
        ("-", space("in numeric literal")),
        ("[-", space("in numeric literal")),
        ("1.", space("after decimal point in numeric literal")),
        ("{\"a\":0.", space("after decimal point in numeric literal")),
        ("1e", space("in exponent of numeric literal")),
        ("1E+", space("in exponent of numeric literal")),
        ("\"BS", space("in string escape code")),
        ("[\"aBS", space("in string escape code")),
        ("\"BSu", space("in BSu hexadecimal character escape")),
        ("", "unexpected end of JSON input".to_owned()),
        ("[", "unexpected end of JSON input".to_owned()),
        ("[1", "unexpected end of JSON input".to_owned()),
        ("[1,", "unexpected end of JSON input".to_owned()),
        ("{", "unexpected end of JSON input".to_owned()),
        ("{\"a\"", "unexpected end of JSON input".to_owned()),
        ("{\"a\":", "unexpected end of JSON input".to_owned()),
        ("{\"a\":1.5e3", "unexpected end of JSON input".to_owned()),
        ("\"abc", "unexpected end of JSON input".to_owned()),
        ("\"BSn", "unexpected end of JSON input".to_owned()),
    ] {
        let input = input.replace("BS", "\\");
        let want = want.replace("BS", "\\");
        assert_eq!(parse(&input), Err(Error(want)), "{input:?}");
        let first = if input.is_empty() {
            DecodeFirst::Eof
        } else {
            DecodeFirst::UnexpectedEof
        };
        assert_eq!(decode_first(&input), first, "{input:?}");
    }
    // Complete top-level numbers and literals end cleanly.
    for input in ["1", "-0", "1.5", "1e5", "true", "null"] {
        assert!(parse(input).is_ok(), "{input:?}");
    }
}

#[test]
fn ten_thousand_levels_of_json_clone_ordered_values_and_bare_maps_on_a_256_kib_stack() {
    // The walks the first deep test left out: Json's clone, Any::Ordered nested 10,000 deep
    // (marshal, clone, drop), ToolPropertiesMap::marshal_json on a map 10,000 levels deep, and
    // the test builds' comparator and the kind-and-count Debug on all of them, on a thread with
    // 256 KiB of stack.
    let run = || {
        let depth = MAX_NESTING_DEPTH;
        for (open, close) in [("[", "]"), ("{\"a\":", "}")] {
            let text = format!("{}1{}", open.repeat(depth), close.repeat(depth));
            let doc = parse(&text).unwrap();
            let copy = doc.clone();
            assert_eq!(write_json(&copy), text);
            assert_eq!(copy, doc);
            let debug = format!("{copy:?}");
            assert!(
                debug == "Json::Array(1 items)" || debug == "Json::Object(1 members)",
                "{debug}"
            );
            drop((doc, copy));
        }
        // Any::Ordered, built from the inside out.
        let mut ordered = Any::Float(1.0);
        for _ in 0..depth {
            ordered = Any::Ordered(vec![("a".to_owned(), ordered)]);
        }
        let text = format!("{}1{}", "{\"a\":".repeat(depth), "}".repeat(depth));
        assert_eq!(marshal(&ordered, false).unwrap(), text);
        let copy = ordered.clone();
        assert_eq!(copy, ordered);
        assert_eq!(format!("{copy:?}"), "Any::Ordered(1 members)");
        drop(ordered);
        assert_eq!(marshal(&copy, true).unwrap(), text);
        drop(copy);
        // ToolPropertiesMap::marshal_json at 10,000 levels, through ToolFunctionParameters.
        let half = depth / 2 - 1;
        for (open, close) in [("{\"anyOf\":[", "]}"), ("{\"properties\":{\"a\":", "}}")] {
            let schema = format!("{}{{}}{}", open.repeat(half), close.repeat(half));
            let map = format!("{{\"b\":{schema}}}");
            let m = ToolPropertiesMap::unmarshal_json(&map).unwrap();
            assert_eq!(format!("{m:?}"), "ToolPropertiesMap(1 properties)");
            let copy = m.clone();
            assert_eq!(copy, m);
            let params = ToolFunctionParameters {
                properties: Some(m),
                ..ToolFunctionParameters::default()
            };
            assert_eq!(
                params.marshal_json().unwrap(),
                format!("{{\"type\":\"\",\"properties\":{map}}}")
            );
            drop((params, copy));
        }
    };
    std::thread::Builder::new()
        .stack_size(256 * 1024)
        .spawn(run)
        .unwrap()
        .join()
        .unwrap();
    // The comparator still tells values apart.
    assert_ne!(parse("[1]").unwrap(), parse("[2]").unwrap());
    assert_ne!(parse(r#"{"a":1}"#).unwrap(), parse(r#"{"b":1}"#).unwrap());
    assert_ne!(
        unmarshal_any(r#"{"a":[1]}"#, false).unwrap(),
        unmarshal_any(r#"{"b":[1]}"#, false).unwrap()
    );
    let ordered = |k: &str| Any::Ordered(vec![(k.to_owned(), Any::Null)]);
    assert_ne!(ordered("a"), ordered("b"));
}

#[test]
fn number_float64_lossy_gives_parse_float_s_value_for_every_spelling() {
    // Go's answers, READ from Go 1.26.10 internal/strconv (atof.go and atoi.go) and worked by
    // hand through the lines named: `special` :37-67, `readFloat` :171-306, `atofHex` :496-559,
    // `atof64` :614-663, `ParseFloat` :692-698, `underscoreOK` atoi.go:251-296. A text that does
    // not parse whole is 0 (:620-621, :694-695); the error itself is dropped.
    let rows: &[(&str, f64)] = &[
        // special: a sign reaches the inf arm only; the whole text must be taken
        ("-NaN", 0.0),
        ("+nan", 0.0),
        ("nanx", 0.0),
        ("inf", f64::INFINITY),
        ("+Inf", f64::INFINITY),
        ("-Infinity", f64::NEG_INFINITY),
        ("INFINITY", f64::INFINITY),
        ("infinit", 0.0),
        ("infinityx", 0.0),
        ("infx", 0.0),
        ("", 0.0),
        ("+", 0.0),
        ("-", 0.0),
        // decimal
        ("0", 0.0),
        ("-0", -0.0),
        ("+1", 1.0),
        ("1.", 1.0),
        (".5", 0.5),
        (".", 0.0),
        ("1.2.3", 0.0),
        ("1e", 0.0),
        ("1e+", 0.0),
        ("1e5", 100_000.0),
        ("1E-2", 0.01),
        ("-1.5e+3", -1500.0),
        ("0.1", 0.1),
        ("9007199254740993", 9_007_199_254_740_992.0), // a tie, to even
        ("1e0000000000000000001", 10.0),
        ("1e400", f64::INFINITY),
        ("-1e400", f64::NEG_INFINITY),
        ("1e-400", 0.0),
        ("4.9e-324", f64::from_bits(1)),
        // underscores: only between digits (atoi.go:274-295)
        ("1_000", 1000.0),
        ("-1_0", -10.0),
        ("1_000.000_1", 1000.0001),
        ("0.1_2_3", 0.123),
        ("1_23.50_0_0e+1_2", 1.235e14), // Go's own atof_test.go:312
        ("1e1_0", 1e10),
        ("1__0", 0.0),
        ("_1", 0.0),
        ("1_", 0.0),
        ("1_.5", 0.0),
        ("1._5", 0.0),
        ("1e_1", 0.0),
        ("1_e1", 0.0),
        // hexadecimal: a 'p' exponent is required (:291-293)
        ("0x1p-2", 0.25),
        ("0X1P+2", 4.0),
        ("0x1.8p1", 3.0),
        ("0x.8p1", 1.0),
        ("-0x1p0", -1.0),
        ("0x0p0", 0.0),
        ("-0x0p0", -0.0),
        ("0xAbCp0", 2748.0),
        ("0x1", 0.0),
        ("0x", 0.0),
        ("0x1.8", 0.0),
        ("0xp1", 0.0),
        ("0x_1p0", 1.0),
        ("0x1_0p0", 16.0),
        ("0x1_p0", 0.0),
        ("0x1p1024", f64::INFINITY),
        ("-0x1p1024", f64::NEG_INFINITY),
        ("0x1.fffffffffffffp1023", f64::MAX),
        ("0x1.fffffffffffff8p1023", f64::INFINITY), // rounds up past the largest
        ("0x1p-1022", f64::MIN_POSITIVE),
        ("0x1p-1074", f64::from_bits(1)),
        ("0x1p-1075", 0.0), // half the least subnormal, a tie, to even
        ("0x3p-1076", f64::from_bits(1)), // three quarters, up
        ("0x1.00000000000008p0", 1.0), // a tie, to even
        (
            "0x1.00000000000018p0",
            f64::from_bits(0x3FF0_0000_0000_0002),
        ), // a tie, to even
        // the 16 mantissa digits end at the 8; the 1 after them is the sticky bit (:240-242)
        (
            "0x1.000000000000080000001p0",
            f64::from_bits(0x3FF0_0000_0000_0001),
        ),
        ("0x1p-99999", 0.0),
    ];
    for &(text, want) in rows {
        let got = number_float64_lossy(text);
        assert_eq!(got.to_bits(), want.to_bits(), "{text:?}: {got:e}");
    }
    for text in ["NaN", "nan", "NAN"] {
        assert!(number_float64_lossy(text).is_nan(), "{text}");
    }
    // readFloat stops reading an exponent at five digits (:286-288): 0.(100,000 zeros)1e123456
    // is read as 1e-87656, so Go gives 0 where the value itself is 1e23455.
    let capped = format!("0.{}1e123456", "0".repeat(100_000));
    assert_eq!(number_float64_lossy(&capped).to_bits(), 0.0f64.to_bits());
    assert_eq!(capped.parse::<f64>(), Ok(f64::INFINITY));
}

#[test]
fn parse_bounded_enforces_exact_value_limit() {
    // M06: {"a":[1,2,3]} has 5 JSON values (root object, array, 1, 2, 3).
    let doc = r#"{"a":[1,2,3]}"#;
    assert!(parse_bounded(doc, 5).is_ok());
    let err = parse_bounded(doc, 4).unwrap_err();
    assert!(
        err.0.contains("exceeds 4 values"),
        "expected node-cap error, got: {}",
        err.0
    );
}
