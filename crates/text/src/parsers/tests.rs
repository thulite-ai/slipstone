// TestFindJSONEnd from Ollama's model/parsers/ministral_test.go and TestOverlapFunction from
// model/parsers/qwen3coder_test.go (MIT licence), see LICENSE-ollama: the two parsers.go helpers
// the Inkling 2 parser uses. Go's -1 for "no end" is `None` here.
#![allow(
    clippy::unwrap_used,
    clippy::panic,
    clippy::too_many_lines,
    clippy::items_after_statements,
    clippy::integer_division,
    reason = "test code: a failed expectation panics, and Go's test tables are kept whole"
)]

use super::*;

#[test]
fn test_find_json_end() {
    let cases: &[(&str, &str, Option<usize>)] = &[
        ("simple object", r#"{"a": 1}"#, Some(7)),
        ("nested object", r#"{"a": {"b": 2}}"#, Some(14)),
        ("array inside object", r#"{"items": [1, 2, 3]}"#, Some(19)),
        (
            "braces in string",
            r#"{"template": "Hello {name}!"}"#,
            Some(28),
        ),
        ("escaped quotes", r#"{"msg": "say \"hi\""}"#, Some(20)),
        ("incomplete object", r#"{"a": {"b": 1}"#, None),
        (
            "deeply nested",
            r#"{"a": {"b": {"c": {"d": 1}}}}"#,
            Some(28),
        ),
        ("object with trailing content", r#"{"a": 1} extra"#, Some(7)),
        ("array", r#"[{"a": 1}, {"b": 2}]"#, Some(19)),
        (
            "escaped backslash before quote",
            r#"{"path": "C:\\"}"#,
            Some(15),
        ),
        ("empty string", "", None),
        ("no opening brace", "hello world", None),
        ("only opening brace", "{", None),
        ("unclosed string", r#"{"key": "unclosed"#, None),
        (
            "double escaped backslash then quote",
            r#"{"path": "C:\\\\"}"#,
            Some(17),
        ),
        ("unicode in key and value", r#"{"키": "값"}"#, Some(13)),
        ("nested arrays", r#"{"matrix": [[1, 2], [3, 4]]}"#, Some(27)),
        (
            "mixed nesting",
            r#"{"a": [{"b": {"c": [1, 2, 3]}}]}"#,
            Some(31),
        ),
    ];
    for (name, input, want) in cases {
        assert_eq!(
            find_json_end(input),
            *want,
            "{name}: findJSONEnd({input:?})"
        );
    }
}

#[test]
fn test_overlap_function() {
    for (desc, s, delim, want) in [
        ("no overlap", "hello", "<tool", 0),
        ("full overlap", "hello<tool", "<tool>", 5),
        ("partial overlap", "hello<to", "<tool>", 3),
        ("unicode with partial overlap", "测试🎯<to", "<tool>", 3),
        ("unicode string with no overlap", "مرحبا", "<tool>", 0),
        ("unicode at boundary", "世界<", "<tool>", 1),
        (
            "unicode delimiter single rune",
            "hello🔧",
            "🔧工具",
            "🔧".len(),
        ),
        (
            "unicode delimiter multiple runes",
            "hello🔧工",
            "🔧工具",
            "🔧工".len(),
        ),
    ] {
        assert_eq!(overlap(s, delim), want, "{desc}: overlap({s:?}, {delim:?})");
    }
}

#[test]
fn test_unknown_parser_returns_none() {
    assert!(parser_for_name("nonexistent-parser").is_none());
    assert!(parser_for_name("inkling2").is_some());
}
