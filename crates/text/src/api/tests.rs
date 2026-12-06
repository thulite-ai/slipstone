// Cases from Ollama's api/types_test.go (MIT licence), see LICENSE-ollama, for the parts of the
// api types the Inkling 2 renderer and parser depend on: TestToolCallFunctionArguments_OrderPreservation
// (all eight subtests; Go's int values are float64 here, as JSON decoding gives them)
// and TestToolPropertyExtraMarshalling (the caller's encoder modelled by `compact`), plus the decode rules Go's encoding/json applies to these structs.
#![allow(
    clippy::unwrap_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::too_many_lines,
    clippy::items_after_statements,
    clippy::integer_division,
    reason = "test code: a failed expectation panics, and Go's test tables are kept whole"
)]

use super::*;
use crate::go_json::{Any, compact, parse};

#[test]
fn test_tool_call_function_arguments_order_preservation() {
    // marshal preserves insertion order
    let mut args = ToolCallFunctionArguments::new();
    args.set("zebra", Any::String("z".to_owned()));
    args.set("apple", Any::String("a".to_owned()));
    args.set("mango", Any::String("m".to_owned()));
    assert_eq!(
        args.marshal_json().unwrap(),
        r#"{"zebra":"z","apple":"a","mango":"m"}"#
    );
    assert_eq!(args.string(), r#"{"zebra":"z","apple":"a","mango":"m"}"#);

    // unmarshal preserves JSON order
    let args =
        ToolCallFunctionArguments::unmarshal_json(r#"{"zebra":"z","apple":"a","mango":"m"}"#)
            .unwrap();
    let keys: Vec<&str> = args.all().map(|(k, _)| k.as_str()).collect();
    assert_eq!(keys, ["zebra", "apple", "mango"]);

    // round trip preserves order
    let original = r#"{"z":1,"a":2,"m":3,"b":4}"#;
    let args = ToolCallFunctionArguments::unmarshal_json(original).unwrap();
    assert_eq!(args.marshal_json().unwrap(), original);

    // String method returns ordered JSON
    let mut args = ToolCallFunctionArguments::new();
    args.set("c", Any::Float(3.0));
    args.set("a", Any::Float(1.0));
    args.set("b", Any::Float(2.0));
    assert_eq!(args.string(), r#"{"c":3,"a":1,"b":2}"#);

    // Get retrieves correct values
    let mut args = ToolCallFunctionArguments::new();
    args.set("key1", Any::String("value1".to_owned()));
    args.set("key2", Any::Float(42.0));
    assert_eq!(args.get("key1"), Some(&Any::String("value1".to_owned())));
    assert_eq!(args.get("key2"), Some(&Any::Float(42.0)));
    assert!(args.get("nonexistent").is_none());

    // Len returns correct count
    let mut args = ToolCallFunctionArguments::new();
    assert_eq!(args.len(), 0);
    args.set("a", Any::Float(1.0));
    assert_eq!(args.len(), 1);
    args.set("b", Any::Float(2.0));
    assert_eq!(args.len(), 2);

    // empty args marshal to empty object
    assert_eq!(
        ToolCallFunctionArguments::new().marshal_json().unwrap(),
        "{}"
    );

    // zero value args marshal to empty object
    assert_eq!(ToolCallFunctionArguments::default().string(), "{}");
    assert_eq!(
        ToolCallFunctionArguments::default().marshal_json().unwrap(),
        "{}"
    );
}

#[test]
fn ordered_map_repeated_key_keeps_first_position() {
    // wk8 orderedmap: Set on an existing key keeps its place and takes the new value.
    let args = ToolCallFunctionArguments::unmarshal_json(r#"{"a":1,"b":2,"a":3}"#).unwrap();
    assert_eq!(args.marshal_json().unwrap(), r#"{"a":3,"b":2}"#);
}

#[test]
fn ordered_map_and_tool_properties_map_insert_in_linear_time() {
    // Regression for #5 and #8: 20,000 distinct keys must insert and update in O(n), not O(n^2).
    let n = 20_000_usize;
    let t0 = std::time::Instant::now();
    let mut om = OrderedMap::new();
    let mut tpm = ToolPropertiesMap::new();
    for i in 0..n {
        let k = format!("k{i}");
        om.set(&k, Any::Float(f64::from(u32::try_from(i).unwrap())));
        tpm.set(&k, ToolProperty::default());
    }
    om.set("k0", Any::Float(-1.0));
    assert_eq!(om.len(), n);
    assert_eq!(tpm.len(), n);
    assert_eq!(om.get("k0"), Some(&Any::Float(-1.0)));
    assert_eq!(om.all().next().map(|(k, _)| k.as_str()), Some("k0"));
    assert!(tpm.get("k19999").is_some());
    assert!(t0.elapsed() < std::time::Duration::from_secs(2));
}

#[test]
fn test_tool_property_extra_marshalling() {
    // no extra keys marshals as before
    let mut p = ToolProperty::default();
    p.type_ = PropertyType(vec!["string".to_owned()]);
    p.description = "d".to_owned();
    assert_eq!(
        p.marshal_json().unwrap(),
        r#"{"type":"string","description":"d"}"#
    );

    // extra keys follow the modeled fields, sorted
    let mut extra = BTreeMap::new();
    extra.insert("minimum".to_owned(), Any::Float(1.0));
    extra.insert("default".to_owned(), Any::Float(5.0));
    let mut p = ToolProperty::default();
    p.type_ = PropertyType(vec!["integer".to_owned()]);
    p.extra = extra;
    assert_eq!(
        p.marshal_json().unwrap(),
        r#"{"type":"integer","default":5,"minimum":1}"#
    );

    // extra keys alone
    let mut extra = BTreeMap::new();
    extra.insert("default".to_owned(), Any::String("x".to_owned()));
    let mut p = ToolProperty::default();
    p.extra = extra;
    assert_eq!(p.marshal_json().unwrap(), r#"{"default":"x"}"#);

    // The caller's HTML escaping applies to modeled and extra keys: MarshalJSON writes them
    // unescaped and json.Marshal escapes while compacting the method's output.
    let mut extra = BTreeMap::new();
    extra.insert("default".to_owned(), Any::String("<x>&".to_owned()));
    let mut p = ToolProperty::default();
    p.description = "a < b".to_owned();
    p.extra = extra;
    let method = p.marshal_json().unwrap();
    assert_eq!(
        compact(&method, true).unwrap(),
        "{\"description\":\"a \\u003c b\",\"default\":\"\\u003cx\\u003e\\u0026\"}"
    );
    // An encoder with SetEscapeHTML(false).
    assert_eq!(
        compact(&method, false).unwrap(),
        r#"{"description":"a < b","default":"<x>&"}"#
    );
}

#[test]
fn message_decode_rules() {
    // Field names match case-insensitively (EqualFold, so the Kelvin sign folds to k), the role
    // is lowercased, a null leaves a field unset, and the last repeated key wins.
    let doc = parse(
        r#"{"ROLE":"Assistant","Content":"x","content":"y","thinking":null,"tool_Name":"t"}"#,
    )
    .unwrap();
    let m = Message::from_json(&doc).unwrap();
    assert_eq!(
        (m.role.as_str(), m.content.as_str(), m.tool_name.as_str()),
        ("assistant", "y", "t")
    );
    assert!(equal_fold("tool_call_id", "TOOL_CALL_ID"));
    assert!(equal_fold("kind", "\u{212a}ind"));
    assert!(equal_fold("s", "\u{17f}"));
    assert!(!equal_fold("role", "roles"));
    assert_eq!(go_to_lower("\u{130}ΣA"), "iσa");
}

#[test]
fn tool_list_decode() {
    let tools = Tool::list_from_json(
        r#"[{"type":"function","function":{"name":"get_weather","description":"d",
            "parameters":{"type":"object","required":["city"],
              "properties":{"city":{"type":["string","null"],"description":"c","minLength":1}}}}}]"#,
    )
    .unwrap();
    assert_eq!(tools.len(), 1);
    let f = &tools[0].function;
    assert_eq!(
        (f.name.as_str(), f.description.as_str()),
        ("get_weather", "d")
    );
    let props = f.parameters.properties.as_ref().unwrap();
    let city = props.get("city").unwrap();
    assert_eq!(city.type_.0, ["string", "null"]);
    assert_eq!(
        city.extra.get("minLength"),
        Some(&Any::Number("1".to_owned()))
    );
    assert_eq!(
        city.marshal_json().unwrap(),
        r#"{"type":["string","null"],"description":"c","minLength":1}"#
    );
}

#[test]
fn ordered_maps_refuse_what_is_not_an_object() {
    // api/types.go:305-308 and :425-428, internal/orderedmap/orderedmap.go:91-94, then wk8
    // json.go:104-111 (jsonparser.ObjectEach); null stops at the settable pointer instead
    // (encoding/json decode.go indirect, literalStore) and is no error.
    for v in ["[1,2]", "\"x\"", "1", "true", "[]"] {
        assert_eq!(
            ToolCallFunctionArguments::unmarshal_json(v),
            Err(Error(JSONPARSER_NOT_AN_OBJECT.to_owned())),
            "{v}"
        );
        assert_eq!(
            ToolPropertiesMap::unmarshal_json(v).map(|_| ()),
            Err(Error(JSONPARSER_NOT_AN_OBJECT.to_owned())),
            "{v}"
        );
    }
    let null = ToolCallFunctionArguments::unmarshal_json("null").unwrap();
    assert_eq!(null.len(), 0);
    // Its inner map is nil, which internal/orderedmap.go:82-87 writes as null (api/types.go:310-315
    // writes {} only when the outer pointer is nil, and UnmarshalJSON has set it).
    assert_eq!(null.marshal_json().unwrap(), "null");
    assert!(ToolPropertiesMap::unmarshal_json("null").is_ok());
}

#[test]
fn field_names_fold_as_encoding_json_does() {
    // fold.go:22-50: foldName upper-cases ASCII and maps any other scalar to the smallest of
    // its SimpleFold set. Over Go 1.26.10's tables only U+212A and U+017F land on ASCII, so an
    // ASCII field name matches no other non-ASCII key.
    let mut to_ascii = Vec::new();
    for c in (0x80u32..=0x10_ffff).filter_map(char::from_u32) {
        let f = crate::tokenizer::unicode::fold_rune(c);
        if f.is_ascii() {
            to_ascii.push((c, f));
        }
    }
    assert_eq!(to_ascii, [('\u{17f}', 'S'), ('\u{212a}', 'K')]);
    assert!(equal_fold("index", "INDEX"));
    assert!(equal_fold("tools", "toolſ"));
    assert!(equal_fold("kind", "\u{212a}ind"));
    // Dotted and dotless i are their own fold sets (tables.go caseOrbit 0x0130, 0x0131).
    assert!(!equal_fold("id", "\u{130}d"));
    assert!(!equal_fold("id", "\u{131}d"));
    assert!(!equal_fold("name", "nam"));
    assert_eq!(fold_name("Ab\u{212a}é"), "ABKÉ");
}

#[test]
fn lower_case_from_go_case_ranges() {
    // unicode.ToLower over CaseRanges (letter.go:279, tables.go:8624): U+0130 to i
    // ({0x0130, 0x0130, d{0, -199, 0}}), a final sigma kept, and U+1C89, which Unicode 16
    // gives a lower case, unmapped in Go 1.26.10's 15.0.0 tables.
    assert_eq!(go_to_lower("İSTANBUL ΣΑΣ"), "istanbul σασ");
    assert_eq!(go_to_lower("ς"), "ς");
    assert_eq!(go_to_lower("\u{1c89}\u{a7cb}"), "\u{1c89}\u{a7cb}");
    assert_eq!(go_to_lower("ǅ"), "ǆ");
    assert_eq!(go_to_lower("Ⅻ"), "ⅻ");
}
