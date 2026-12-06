// Ported from Ollama's model/parsers/inkling2_test.go and inkling2_think_budget_test.go (MIT
// licence), see LICENSE-ollama. Go splits each response at every byte; a `&str` chunk can only
// split at a scalar boundary, so the split loops skip the offsets inside a multi-byte scalar.
// FuzzInkling2Parser's seed corpus runs as a deterministic test at every split.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::too_many_lines,
    clippy::assert_is_empty,
    clippy::items_after_statements,
    clippy::integer_division,
    reason = "test code: a failed expectation panics, and Go's test tables are kept whole"
)]

use std::collections::BTreeMap;

use super::*;
use crate::api::ToolFunction;
use crate::parsers::parser_for_name;

fn splits(s: &str) -> impl Iterator<Item = usize> + '_ {
    (0..=s.len()).filter(|i| s.is_char_boundary(*i))
}

fn tool(name: &str) -> Tool {
    Tool {
        type_: "function".to_owned(),
        function: ToolFunction {
            name: name.to_owned(),
            ..ToolFunction::default()
        },
        ..Tool::default()
    }
}

fn add_ok(p: &mut Inkling2Parser, s: &str, done: bool) -> AddResult {
    p.add(s, done)
        .unwrap_or_else(|(_, e)| panic!("unexpected error {e} for {s:?}"))
}

#[test]
fn test_inkling2_thinking_close() {
    for (name, think, want) in [
        (
            "default",
            None,
            vec![format!("{INKLING_MODEL}{INKLING_TEXT}")],
        ),
        (
            "low",
            Some(ThinkValue::named("low")),
            vec![format!("{INKLING_MODEL}{INKLING_TEXT}")],
        ),
        ("false", Some(ThinkValue::bool(false)), vec![]),
        ("none", Some(ThinkValue::named("none")), vec![]),
    ] {
        let mut p = parser_for_name("inkling2").unwrap();
        p.init(&[], think.as_ref());
        assert_eq!(p.thinking_close(), want, "{name}");
    }
}

#[test]
fn test_inkling2_framed_json_preserves_marker_text() {
    let answer = r#"{"text":"<|end_message|><|content_thinking|>"}"#;
    let response = format!(
        "{INKLING_MODEL}{INKLING_THOUGHT}checking{INKLING_END}{INKLING_MODEL}{INKLING_TEXT}{answer}"
    );
    for split in splits(&response) {
        let mut p = Inkling2Parser::default();
        p.structured_output_frames(INKLING_END);
        let (first, first_thought, first_calls) = add_ok(&mut p, &response[..split], false);
        assert!(first_calls.is_empty(), "split {split}");
        let (last, last_thought, last_calls) = add_ok(&mut p, &response[split..], true);
        assert!(last_calls.is_empty());
        assert_eq!(first + &last, answer, "split {split}");
        assert_eq!(first_thought + &last_thought, "checking", "split {split}");
    }
}

#[test]
fn test_inkling2_tool_integer_precision() {
    for (raw, want) in [
        ("9007199254740991", Any::Float(9_007_199_254_740_991.0)),
        ("-9007199254740991", Any::Float(-9_007_199_254_740_991.0)),
        (
            "9007199254740992",
            Any::Number("9007199254740992".to_owned()),
        ),
        (
            "-9007199254740992",
            Any::Number("-9007199254740992".to_owned()),
        ),
        (
            "9007199254740993",
            Any::Number("9007199254740993".to_owned()),
        ),
        (
            "-9007199254740993",
            Any::Number("-9007199254740993".to_owned()),
        ),
        ("1e20", Any::Float(1e20)),
    ] {
        let doc = go_json::parse(&format!("{{\"id\":{raw}}}")).unwrap();
        let args = inkling2_tool_arguments(&doc).unwrap();
        assert_eq!(args.get("id"), Some(&want), "{raw}");
    }
}

#[test]
fn test_inkling2_parser_chunk_boundaries() {
    let response = format!(
        "{INKLING_MODEL}{INKLING_THOUGHT}check the source 🦉{INKLING_END}{INKLING_MODEL}lookup{INKLING_TOOL}{}{INKLING_END}{INKLING_MODEL}save{INKLING_TOOL}{}{INKLING_END}{INKLING_MODEL}{INKLING_TEXT}The answer is 17.{INKLING_END}{INKLING_END_SAMPLE}",
        r#"{"name":"lookup","args":{"id":17,"parts":[true,null,"café",{"account":9007199254740993,"group":18446744073709551615}]}}"#,
        r#"{"name":"save","args":{}}"#
    );
    let mut account = BTreeMap::new();
    account.insert(
        "account".to_owned(),
        Any::Number("9007199254740993".to_owned()),
    );
    account.insert(
        "group".to_owned(),
        Any::Number("18446744073709551615".to_owned()),
    );
    let mut want = BTreeMap::new();
    want.insert("id".to_owned(), Any::Float(17.0));
    want.insert(
        "parts".to_owned(),
        Any::Array(vec![
            Any::Bool(true),
            Any::Null,
            Any::String("café".to_owned()),
            Any::Map(account),
        ]),
    );
    for split in splits(&response) {
        let mut p = parser_for_name("inkling2").unwrap();
        p.init(&[], None);
        let (first, first_thought, mut calls) = add_ok(&mut p, &response[..split], false);
        let (last, last_thought, last_calls) = add_ok(&mut p, &response[split..], true);
        assert_eq!(first + &last, "The answer is 17.", "split {split}");
        assert_eq!(
            first_thought + &last_thought,
            "check the source 🦉",
            "split {split}"
        );
        calls.extend(last_calls);
        assert_eq!(calls.len(), 2, "split {split}");
        assert_eq!(calls[0].function.name, "lookup");
        assert_eq!(calls[0].function.arguments.to_map(), Some(want.clone()));
        assert_eq!(calls[1].function.name, "save");
        assert_eq!(calls[1].function.arguments.len(), 0);
    }
}

#[test]
fn test_inkling2_truncated_tool_call() {
    let complete = format!(
        "{INKLING_MODEL}save{INKLING_TOOL}{}{INKLING_END}",
        r#"{"name":"save","args":{}}"#
    );
    let header = format!("{INKLING_MODEL}lookup{INKLING_TOOL}");
    let payload = r#"{"name":"lookup","args":{"text":"before <|end_message|> after","id":[17]}}"#;
    for end in splits(payload) {
        let mut p = Inkling2Parser::default();
        let (_, _, calls) = add_ok(
            &mut p,
            &format!("{complete}{header}{}", &payload[..end]),
            false,
        );
        assert!(
            calls.len() == 1 && calls[0].function.name == "save",
            "offset {end} before done"
        );
        let (content, thinking, calls) = add_ok(&mut p, "", true);
        assert_eq!(
            (content.as_str(), thinking.as_str()),
            ("", ""),
            "offset {end} on done"
        );
        if end == payload.len() {
            assert!(
                calls.len() == 1 && calls[0].function.name == "lookup",
                "complete call"
            );
        } else {
            assert!(
                calls.is_empty(),
                "offset {end} emitted a truncated call: {calls:?}"
            );
        }
    }
    for body in [
        r#"{"name":!}"#.to_owned(),
        r#"{"name":!"#.to_owned(),
        format!("{{\"name\":{INKLING_END}"),
        "{}".to_owned(),
        "tru".to_owned(),
        r#"[""#.to_owned(),
    ] {
        let mut p = Inkling2Parser::default();
        assert!(
            p.add(&format!("{header}{body}"), true).is_err(),
            "expected error for malformed call {body:?}"
        );
    }
}

#[test]
fn test_inkling2_parser_jinja_tool_calls() {
    // The Jinja template leaves literal control spellings in JSON strings and
    // accepts an empty string as a function name.
    let value = r#"before \"quoted\" <|end_message|> <|content_model_end_sampling|> after"#;
    let response = format!(
        "{INKLING_MODEL}lookup{INKLING_TOOL}{{\"name\":\"lookup\",\"args\":{{\"text\":\"{value}\"}}}}{INKLING_END}{INKLING_MODEL}{INKLING_TOOL}{{\"name\":\"\",\"args\":{{}}}}{INKLING_END}{INKLING_MODEL}{INKLING_TEXT}Done.{INKLING_END}{INKLING_END_SAMPLE}"
    );
    for split in splits(&response) {
        let mut p = Inkling2Parser::default();
        let mut content = String::new();
        let mut calls = Vec::new();
        for (i, chunk) in [&response[..split], &response[split..]].iter().enumerate() {
            let (text, thinking, parsed) = add_ok(&mut p, chunk, i == 1);
            assert_eq!(thinking, "", "split {split} chunk {i}");
            content.push_str(&text);
            calls.extend(parsed);
        }
        assert_eq!(content, "Done.", "split {split}");
        assert_eq!(calls.len(), 2, "split {split}");
        assert_eq!(
            calls[0].function.arguments.get("text"),
            Some(&Any::String(
                r#"before "quoted" <|end_message|> <|content_model_end_sampling|> after"#
                    .to_owned()
            ))
        );
        assert_eq!(calls[0].function.name, "lookup");
        assert_eq!(calls[1].function.name, "");
        assert_eq!(calls[1].function.arguments.len(), 0);
    }
}

#[test]
fn test_inkling2_suppresses_thinking_when_disabled() {
    let response = format!(
        "{INKLING_MODEL}{INKLING_THOUGHT}checking{INKLING_END}{INKLING_MODEL}lookup{INKLING_TOOL}{{\"name\":\"lookup\",\"args\":{{}}}}{INKLING_END}{INKLING_MODEL}{INKLING_TEXT}Tokyo{INKLING_END}{INKLING_END_SAMPLE}"
    );
    for level in [ThinkValue::bool(false), ThinkValue::named("none")] {
        for split in splits(&response) {
            let mut p = Inkling2Parser::default();
            p.init(&[], Some(&level));
            let (first, first_thought, mut calls) = add_ok(&mut p, &response[..split], false);
            let (last, last_thought, last_calls) = add_ok(&mut p, &response[split..], true);
            assert_eq!(first + &last, "Tokyo", "think {level:?} split {split}");
            assert_eq!((first_thought.as_str(), last_thought.as_str()), ("", ""));
            calls.extend(last_calls);
            assert!(calls.len() == 1 && calls[0].function.name == "lookup");
        }
    }
}

#[test]
fn test_inkling2_tool_text_and_error_frames() {
    let literal = format!("quote {INKLING_TOOL_ERROR} and {INKLING_TOOL_TEXT} here");
    for (name, input, want) in [
        (
            "headerless",
            format!("{INKLING_TOOL_TEXT}lookup x=1{INKLING_END}"),
            "lookup x=1".to_owned(),
        ),
        (
            "named",
            format!("{INKLING_MODEL}lookup{INKLING_TOOL_TEXT}lookup x=1{INKLING_END}"),
            "lookup x=1".to_owned(),
        ),
        (
            "error",
            format!(
                "{INKLING_MODEL}{INKLING_TOOL_ERROR}failed{INKLING_END}{INKLING_TOOL_TEXT}retry"
            ),
            "retry".to_owned(),
        ),
        (
            "thought",
            format!(
                "{INKLING_MODEL}{INKLING_THOUGHT}{literal}{INKLING_END}{INKLING_MODEL}{INKLING_TEXT}answer"
            ),
            "answer".to_owned(),
        ),
        (
            "leading whitespace",
            format!(
                "\n{INKLING_MODEL}{INKLING_THOUGHT}{literal}{INKLING_END}{INKLING_TOOL_TEXT}answer"
            ),
            "\nanswer".to_owned(),
        ),
        ("unframed", literal.clone(), literal.clone()),
        (
            "text",
            format!("{INKLING_MODEL}{INKLING_TEXT}{literal}{INKLING_END}"),
            literal.clone(),
        ),
        (
            "tool text",
            format!("{INKLING_TOOL_TEXT}{literal}{INKLING_END}"),
            literal.clone(),
        ),
    ] {
        for tools in [vec![], vec![tool("lookup")]] {
            for split in splits(&input) {
                let mut p = parser_for_name("inkling2").unwrap();
                p.init(&tools, Some(&ThinkValue::bool(false)));
                let mut text = String::new();
                for (i, chunk) in [&input[..split], &input[split..]].iter().enumerate() {
                    let (body, thinking, calls) = add_ok(&mut p, chunk, i == 1);
                    assert!(
                        thinking.is_empty() && calls.is_empty(),
                        "{name} split {split}"
                    );
                    text.push_str(&body);
                }
                assert_eq!(text, want, "{name} split {split}");
            }
        }
    }
}

#[test]
fn fuzz_inkling2_parser_seed_corpus() {
    // FuzzInkling2Parser's property, over its seeds at every split instead of one fuzzed offset:
    // a split never changes the parse.
    for (input, structured) in [
        (
            format!(
                "{INKLING_MODEL}{INKLING_THOUGHT}checking{INKLING_END}{INKLING_MODEL}{INKLING_TEXT}Tokyo{INKLING_END}"
            ),
            false,
        ),
        (
            format!(
                "{INKLING_MODEL}lookup{INKLING_TOOL}{{\"name\":\"lookup\",\"args\":{{\"x\":\"<|end_message|>\"}}}}{INKLING_END}"
            ),
            false,
        ),
        (format!("{INKLING_MODEL}{INKLING_TOOL}{{\"name\":"), false),
        (
            format!("{INKLING_MODEL}{INKLING_TEXT}{{\"text\":\"<|end_message|>\"}}"),
            true,
        ),
        (format!("0{INKLING_END}"), true),
    ] {
        let new_parser = || {
            let mut p = Inkling2Parser::default();
            if structured {
                p.structured_output_frames(INKLING_END);
            }
            p
        };
        let want = new_parser().add(&input, true).map_err(|(_, e)| e);
        for split in splits(&input) {
            let mut p = new_parser();
            let got = p.add(&input[..split], false).and_then(|(c, t, mut calls)| {
                let (c2, t2, calls2) = p.add(&input[split..], true)?;
                calls.extend(calls2);
                Ok((c + &c2, t + &t2, calls))
            });
            let got = got.map_err(|(_, e)| e);
            assert_eq!(got.is_ok(), want.is_ok(), "split {split} of {input:?}");
            if let (Ok(g), Ok(w)) = (&got, &want) {
                assert_eq!(g, w, "split {split} of {input:?}");
            }
        }
    }
}

fn want_calls() -> Vec<StructuredOutputToolCall> {
    ["get_weather", "add_numbers", "a<b&c>"]
        .iter()
        .map(|name| StructuredOutputToolCall {
            open: format!("{INKLING_MODEL}{name}{INKLING_TOOL}"),
            schema: format!(
                "{{\"type\":\"object\",\"properties\":{{\"name\":{{\"type\":\"string\",\"enum\":[\"{name}\"]}},\"args\":{{\"type\":\"object\"}}}},\"required\":[\"name\",\"args\"],\"additionalProperties\":false}}"
            ),
            close: INKLING_END.to_owned(),
        })
        .collect()
}

#[test]
fn test_inkling2_structured_output_frames_with_tools() {
    let tools = vec![
        tool("get_weather"),
        tool("add_numbers"),
        // Duplicate tool name should be deduplicated in grammar branches.
        tool("get_weather"),
        // Special HTML characters must stay unescaped in JSON schema literals.
        tool("a<b&c>"),
    ];
    let want = want_calls();

    // no tools preserves nil ToolCalls
    let mut p = Inkling2Parser::default();
    p.init(&[], None);
    let frames = p.structured_output_frames(INKLING_END).unwrap();
    assert!(frames.tool_calls.is_empty());

    // publisher prompt with tools
    let mut p = Inkling2Parser::default();
    p.init(&tools, None);
    let frames = p.structured_output_frames(INKLING_END).unwrap();
    assert_eq!(
        frames.thinking_open,
        format!("{INKLING_MODEL}{INKLING_THOUGHT}")
    );
    assert_eq!(frames.thinking_close, INKLING_END);
    assert_eq!(
        frames.content_open,
        format!("{INKLING_MODEL}{INKLING_TEXT}")
    );
    assert_eq!(frames.tool_calls, want);
    for tc in &frames.tool_calls {
        assert!(
            go_json::valid(&tc.schema),
            "invalid tool schema JSON: {}",
            tc.schema
        );
    }

    // thinking disabled with tools
    for level in [ThinkValue::bool(false), ThinkValue::named("none")] {
        let mut p = Inkling2Parser::default();
        p.init(&tools, Some(&level));
        let frames = p.structured_output_frames(INKLING_END).unwrap();
        assert_eq!(frames.thinking_open, "");
        assert_eq!(frames.thinking_close, "");
        assert_eq!(
            frames.content_open,
            format!("{INKLING_MODEL}{INKLING_TEXT}")
        );
        assert_eq!(frames.tool_calls, want);
    }

    // prefilled thought with tools
    let mut p = Inkling2Parser::default();
    p.init(&tools, None);
    let frames = p
        .structured_output_frames(&format!("{INKLING_MODEL}{INKLING_THOUGHT}"))
        .unwrap();
    assert_eq!(frames.thinking_open, "");
    assert_eq!(frames.thinking_close, INKLING_END);
    assert_eq!(frames.tool_calls, want);

    // prefilled answer returns nil
    let mut p = Inkling2Parser::default();
    p.init(&tools, None);
    assert!(
        p.structured_output_frames(&format!("{INKLING_MODEL}{INKLING_TEXT}"))
            .is_none()
    );

    // unframed prompt returns nil
    let mut p = Inkling2Parser::default();
    p.init(&tools, None);
    assert!(p.structured_output_frames("plain prompt").is_none());
    // (qwen3.5 does not implement StructuredOutputFrames: another model's parser, not ported.)
}

#[test]
fn test_inkling2_structured_with_tools_parsing() {
    let tools = vec![tool("get_weather"), tool("add_numbers")];
    for (name, think, response, want_content, want_thinking, want_tools) in [
        (
            "thought then single tool call",
            None,
            format!(
                "{INKLING_MODEL}{INKLING_THOUGHT}need weather{INKLING_END}{INKLING_MODEL}get_weather{INKLING_TOOL}{{\"name\":\"get_weather\",\"args\":{{\"city\":\"Oslo\",\"unit\":\"celsius\"}}}}{INKLING_END}"
            ),
            "",
            "need weather",
            vec!["get_weather"],
        ),
        (
            "thought then multiple tool calls",
            None,
            format!(
                "{INKLING_MODEL}{INKLING_THOUGHT}call two tools{INKLING_END}{INKLING_MODEL}get_weather{INKLING_TOOL}{{\"name\":\"get_weather\",\"args\":{{\"city\":\"Oslo\"}}}}{INKLING_END}{INKLING_MODEL}add_numbers{INKLING_TOOL}{{\"name\":\"add_numbers\",\"args\":{{\"a\":2,\"b\":3}}}}{INKLING_END}"
            ),
            "",
            "call two tools",
            vec!["get_weather", "add_numbers"],
        ),
        (
            "direct tool call without thinking",
            None,
            format!(
                "{INKLING_MODEL}get_weather{INKLING_TOOL}{{\"name\":\"get_weather\",\"args\":{{\"city\":\"Oslo\"}}}}{INKLING_END}"
            ),
            "",
            "",
            vec!["get_weather"],
        ),
        (
            "tool call with thinking disabled",
            Some(ThinkValue::bool(false)),
            format!(
                "{INKLING_MODEL}get_weather{INKLING_TOOL}{{\"name\":\"get_weather\",\"args\":{{\"city\":\"Oslo\"}}}}{INKLING_END}"
            ),
            "",
            "",
            vec!["get_weather"],
        ),
        (
            "thought then structured text answer preserving markers",
            None,
            format!(
                "{INKLING_MODEL}{INKLING_THOUGHT}no tool needed{INKLING_END}{INKLING_MODEL}{INKLING_TEXT}{{\"slot_0\":\"Paris <|end_message|>\"}}"
            ),
            r#"{"slot_0":"Paris <|end_message|>"}"#,
            "no tool needed",
            vec![],
        ),
    ] {
        for split in splits(&response) {
            let mut p = Inkling2Parser::default();
            p.init(&tools, think.as_ref());
            p.structured_output_frames(INKLING_END);
            let (c1, th1, mut calls) = add_ok(&mut p, &response[..split], false);
            let (c2, th2, calls2) = add_ok(&mut p, &response[split..], true);
            assert_eq!(c1 + &c2, want_content, "{name} split {split}");
            assert_eq!(th1 + &th2, want_thinking, "{name} split {split}");
            calls.extend(calls2);
            let names: Vec<&str> = calls.iter().map(|c| c.function.name.as_str()).collect();
            assert_eq!(names, want_tools, "{name} split {split}");
        }
    }
}

#[test]
fn test_inkling2_tool_output_frames() {
    let tools = vec![tool("get_weather"), tool("add_numbers")];

    // no tools returns nil
    let mut p = Inkling2Parser::default();
    p.init(&[], None);
    assert!(p.tool_output_frames(INKLING_END).is_none());

    // publisher prompt keeps unstructured mode and three-token think close
    let mut p = Inkling2Parser::default();
    p.init(&tools, Some(&ThinkValue::named("medium")));
    let frames = p.tool_output_frames(INKLING_END).unwrap();
    assert!(frames.single_tool_call);
    assert_eq!(
        frames.thinking_open,
        format!("{INKLING_MODEL}{INKLING_THOUGHT}")
    );
    assert_eq!(frames.thinking_close, INKLING_END);
    assert_eq!(
        frames.content_open,
        format!("{INKLING_MODEL}{INKLING_TEXT}")
    );
    assert_eq!(frames.content_close, INKLING_END);
    assert_eq!(frames.content_excludes, p.preserved_tokens());
    assert_eq!(frames.tool_calls.len(), 2);
    // Unformatted single-tool framing must NOT set structured text mode,
    // so ThinkBudgetFrame keeps the 3-token close and Add parses <|end_message|> after text.
    let tb = p.think_budget_frame(INKLING_END).unwrap();
    assert_eq!(
        tb.force_close,
        format!("{INKLING_END}{INKLING_MODEL}{INKLING_TEXT}")
    );
    let reply = format!(
        "{INKLING_MODEL}{INKLING_THOUGHT}plan{INKLING_END}{INKLING_MODEL}{INKLING_TEXT}{INKLING_END}{INKLING_MODEL}get_weather{INKLING_TOOL}{{\"name\":\"get_weather\",\"args\":{{\"city\":\"Oslo\"}}}}{INKLING_END}"
    );
    let (got_text, got_think, got_calls) = add_ok(&mut p, &reply, true);
    assert_eq!(got_text, "");
    assert_eq!(got_think, "plan");
    assert!(got_calls.len() == 1 && got_calls[0].function.name == "get_weather");

    // thinking disabled keeps ContentClose and ContentExcludes
    for level in [ThinkValue::bool(false), ThinkValue::named("none")] {
        let mut p = Inkling2Parser::default();
        p.init(&tools, Some(&level));
        let frames = p.tool_output_frames(INKLING_END).unwrap();
        assert!(frames.single_tool_call);
        assert_eq!(frames.thinking_open, "");
        assert_eq!(frames.thinking_close, "");
        assert_eq!(frames.content_close, INKLING_END);
        assert_eq!(frames.content_excludes, p.preserved_tokens());
    }

    // prefilled thought sets StartsInThinking and SingleToolCall
    let mut p = Inkling2Parser::default();
    p.init(&tools, None);
    let thought = format!("{INKLING_MODEL}{INKLING_THOUGHT}");
    let frames = p.tool_output_frames(&thought).unwrap();
    assert!(frames.single_tool_call && frames.thinking_open.is_empty());
    assert_eq!(frames.thinking_close, INKLING_END);
    let tb = p.think_budget_frame(&thought).unwrap();
    assert!(tb.starts_in_thinking);
    assert_eq!(
        tb.force_close,
        format!("{INKLING_END}{INKLING_MODEL}{INKLING_TEXT}")
    );

    // prefilled answer and unframed prompt return nil
    for prompt in [
        format!("{INKLING_MODEL}{INKLING_TEXT}"),
        "plain prompt".to_owned(),
    ] {
        let mut p = Inkling2Parser::default();
        p.init(&tools, None);
        assert!(p.tool_output_frames(&prompt).is_none(), "prompt {prompt:?}");
    }
}

// ---- inkling2_think_budget_test.go ----

#[test]
fn test_inkling2_think_budget_frame() {
    let thought = format!("{INKLING_MODEL}{INKLING_THOUGHT}");
    let answer = format!("{INKLING_MODEL}{INKLING_TEXT}");
    let end = vec![INKLING_END.to_owned()];

    // publisher prompt with thinking enabled
    for suffix in [
        INKLING_END.to_owned(),
        INKLING_END_SAMPLE.to_owned(),
        format!("{INKLING_END}\n"),
    ] {
        let mut p = Inkling2Parser::default();
        p.init(&[], Some(&ThinkValue::named("medium")));
        let frame = p.think_budget_frame(&format!("prompt{suffix}")).unwrap();
        assert!(!frame.starts_in_thinking, "suffix {suffix:?}");
        assert_eq!(frame.open, thought);
        assert_eq!(frame.natural_close, end);
        assert_eq!(frame.force_close, format!("{INKLING_END}{answer}"));
    }

    // prefilled thought frame
    let mut p = Inkling2Parser::default();
    p.init(&[], Some(&ThinkValue::bool(true)));
    let frame = p.think_budget_frame(&format!("prompt{thought}")).unwrap();
    assert!(frame.starts_in_thinking && frame.open.is_empty());
    assert_eq!(frame.natural_close, end);
    assert_eq!(frame.force_close, format!("{INKLING_END}{answer}"));

    // structured mode forces end_message only
    let tools = vec![tool("get_weather")];
    for (name, tools, prompt, want_started, want_open) in [
        (
            "format only publisher prompt",
            vec![],
            format!("prompt{INKLING_END}"),
            false,
            thought.clone(),
        ),
        (
            "tools plus format publisher prompt",
            tools.clone(),
            format!("prompt{INKLING_END}"),
            false,
            thought.clone(),
        ),
        (
            "tools plus format prefilled thought",
            tools.clone(),
            format!("prompt{thought}"),
            true,
            String::new(),
        ),
    ] {
        let mut p = Inkling2Parser::default();
        p.init(&tools, Some(&ThinkValue::named("medium")));
        p.structured_output_frames(&prompt);
        let frame = p.think_budget_frame(&prompt).unwrap();
        assert_eq!(frame.starts_in_thinking, want_started, "{name}");
        assert_eq!(frame.open, want_open, "{name}");
        assert_eq!(frame.natural_close, end, "{name}");
        assert_eq!(frame.force_close, INKLING_END, "{name}");
    }
    // Structured prefilled answer still yields nil.
    let mut p = Inkling2Parser::default();
    p.init(&tools, Some(&ThinkValue::bool(true)));
    p.structured_output_frames(&format!("prompt{answer}"));
    assert!(p.think_budget_frame(&format!("prompt{answer}")).is_none());

    // returns nil when thinking disabled or already in answer or unframed
    for (name, think, prompt) in [
        (
            "think false",
            ThinkValue::bool(false),
            INKLING_END.to_owned(),
        ),
        (
            "think none",
            ThinkValue::named("none"),
            INKLING_END.to_owned(),
        ),
        ("prefilled answer", ThinkValue::bool(true), answer.clone()),
        (
            "unframed custom prompt",
            ThinkValue::bool(true),
            "hello".to_owned(),
        ),
    ] {
        let mut p = Inkling2Parser::default();
        p.init(&[], Some(&think));
        assert!(p.think_budget_frame(&prompt).is_none(), "{name}");
    }
}

#[test]
fn tool_args_that_are_not_an_object() {
    // The chain behind the text (see api::JSONPARSER_NOT_AN_OBJECT): an array, a string, a
    // number or true reaches wk8's UnmarshalJSON (json.go:104-111) and jsonparser.ObjectEach
    // refuses it; null never reaches it (decode.go indirect with decodingNull, literalStore) and
    // leaves the arguments empty, their inner map nil (written as null, orderedmap.go:82-87). The whole message is wrapped as inkling2.go:262 wraps it.
    let want = format!(
        "invalid Inkling2 tool call: {}",
        crate::api::JSONPARSER_NOT_AN_OBJECT
    );
    for args in ["[1,2]", "\"x\"", "1", "true", " [ ] "] {
        let out = format!(
            "<|message_model|>f<|content_invoke_tool_json|>{{\"name\":\"f\",\"args\":{args}}}<|end_message|>"
        );
        let mut p = Inkling2Parser::default();
        p.init(&[tool("f")], None);
        let err = p.add(&out, true).map(|_| ()).unwrap_err().1;
        assert_eq!(err.0, want, "{args}");
    }
    let mut p = Inkling2Parser::default();
    p.init(&[tool("f")], None);
    let (_, _, calls) = add_ok(
        &mut p,
        "<|message_model|>f<|content_invoke_tool_json|>{\"name\":\"f\",\"args\":null}<|end_message|>",
        true,
    );
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].function.arguments.len(), 0);
    assert_eq!(calls[0].function.arguments.marshal_json().unwrap(), "null");
}

#[test]
fn truncated_unicode_escape_at_the_end_of_a_tool_call() {
    // A stream that ends inside a tool call (inkling2.go's done path) is dropped only when
    // decode_first says "more input needed". At the first non-hex byte of a \u escape Go's
    // scanner has already refused (scanner.go:368-406), so the call is an error, not dropped.
    let out = "<|message_model|>f<|content_invoke_tool_json|>{\"name\":\"f\",\"args\":\"\\u12x";
    let mut p = Inkling2Parser::default();
    p.init(&[tool("f")], None);
    let err = p.add(out, true).map(|_| ()).unwrap_err().1;
    assert_eq!(
        err.0,
        "invalid Inkling2 tool call: invalid character 'x' in \\u hexadecimal character escape"
    );
    // Digits still missing at the end: the truncated call is dropped, as Go drops it.
    let mut p = Inkling2Parser::default();
    p.init(&[tool("f")], None);
    let (_, _, calls) = add_ok(
        &mut p,
        "<|message_model|>f<|content_invoke_tool_json|>{\"name\":\"f\",\"args\":{\"s\":\"\\u12",
        true,
    );
    assert!(calls.is_empty());
}

#[test]
fn a_tool_frame_ending_inside_a_token_has_go_s_words() {
    // At the end of the stream a tool frame that does not start with `{` is not dropped
    // (inkling2.go's done path) and goes to json.Unmarshal, whose words at the end of the input
    // are scanner.eof's (scanner.go:168-174): the space it steps through the last state.
    for (body, want) in [
        (
            "tru",
            "invalid character ' ' in literal true (expecting 'e')",
        ),
        ("-", "invalid character ' ' in numeric literal"),
        (
            "1.",
            "invalid character ' ' after decimal point in numeric literal",
        ),
        ("\"aBS", "invalid character ' ' in string escape code"),
        ("[1", "unexpected end of JSON input"),
        ("\"abc", "unexpected end of JSON input"),
    ] {
        let out =
            format!("<|message_model|>f<|content_invoke_tool_json|>{body}").replace("BS", "\\");
        let mut p = Inkling2Parser::default();
        p.init(&[tool("f")], None);
        let err = p.add(&out, true).map(|_| ()).unwrap_err().1;
        assert_eq!(
            err.0,
            format!("invalid Inkling2 tool call: {want}"),
            "{body:?}"
        );
    }
}

/// What Go's `inkling2ToolValue` gives for one json.Number text.
#[derive(Clone, Copy)]
enum GoToolValue {
    /// float64 NaN, which json.Marshal refuses.
    Nan,
    /// A float64 of these bits.
    Float(u64),
    /// The json.Number itself, kept.
    Kept,
}

#[test]
fn nan_like_numbers_become_floats_as_go_s_do() {
    // GO/model/parsers/inkling2.go:47-53: `f, _ := v.Float64()` is strconv.ParseFloat with its
    // error dropped; the json.Number is kept only when |f| >= 2^53 and its text has no '.', 'e'
    // or 'E'. Go 1.26.10 internal/strconv/atof.go, READ:
    // - `special` :37-67 takes "nan" unsigned only (:61-64). A sign falls through to the inf
    //   arm alone (:44-60), so "-NaN" and "+nan" are not special.
    // - `readFloat` :171-249 then finds no digits (:247-248). `atof64` returns 0 and ErrSyntax
    //   (:619-621), and the error is dropped: float64 0.
    // - "infinityx": `special` takes 8 bytes of 9, so ParseFloat returns 0 (:692-697).
    // - "-Inf" and "+infinity" are ±Inf. |f| >= 2^53 and the texts have no '.', 'e' or 'E', so
    //   Go keeps the json.Number, which json.Marshal then refuses as an invalid literal.
    let rows = [
        ("NaN", GoToolValue::Nan),
        ("nan", GoToolValue::Nan),
        ("-NaN", GoToolValue::Float(0.0f64.to_bits())),
        ("+nan", GoToolValue::Float(0.0f64.to_bits())),
        ("-Inf", GoToolValue::Kept),
        ("+infinity", GoToolValue::Kept),
        ("infinityx", GoToolValue::Float(0.0f64.to_bits())),
        ("-", GoToolValue::Float(0.0f64.to_bits())),
        // a hexadecimal 2^60 is kept like a decimal one; underscores are digits' separators
        ("0x1p60", GoToolValue::Kept),
        ("1_000", GoToolValue::Float(1000.0f64.to_bits())),
    ];
    let check = |text: &str, want: GoToolValue, got: &Any| match (want, got) {
        (GoToolValue::Nan, Any::Float(f)) => assert!(f.is_nan(), "{text}: {f}"),
        (GoToolValue::Float(bits), Any::Float(f)) => assert_eq!(f.to_bits(), bits, "{text}: {f}"),
        (GoToolValue::Kept, Any::Number(n)) => assert_eq!(n, text),
        _ => panic!("{text}: {got:?}"),
    };
    for (text, want) in rows {
        let top = inkling2_tool_value(Any::Number(text.to_owned()));
        check(text, want, &top);
        let marshalled = go_json::marshal(&top, false);
        match want {
            GoToolValue::Nan => assert_eq!(
                marshalled.unwrap_err().0,
                "json: unsupported value: NaN",
                "{text}"
            ),
            GoToolValue::Kept if text.starts_with(['-', '+']) => assert_eq!(
                marshalled.unwrap_err().0,
                format!("json: invalid number literal \"{text}\""),
            ),
            GoToolValue::Kept => {}
            GoToolValue::Float(_) => assert!(marshalled.is_ok(), "{text}: {marshalled:?}"),
        }
        // nested in an array and in a map, the same answer
        let nested = inkling2_tool_value(Any::Array(vec![
            Any::Array(vec![Any::Number(text.to_owned())]),
            Any::Map(BTreeMap::from([(
                "k".to_owned(),
                Any::Number(text.to_owned()),
            )])),
        ]));
        let Any::Array(outer) = &nested else {
            panic!("{text}: {nested:?}");
        };
        let (Any::Array(inner), Any::Map(map)) = (&outer[0], &outer[1]) else {
            panic!("{text}: {nested:?}");
        };
        check(text, want, &inner[0]);
        check(text, want, &map["k"]);
    }
    // The cases on either side of the test stay as they were.
    assert!(matches!(
        inkling2_tool_value(Any::Number("9007199254740993".to_owned())),
        Any::Number(_)
    ));
    assert!(matches!(
        inkling2_tool_value(Any::Number("9007199254740993.0".to_owned())),
        Any::Float(_)
    ));
}
