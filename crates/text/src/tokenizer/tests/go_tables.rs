// Ties every table of unicode_tables.rs (each range of the 38 `unicode.Categories` tables,
// White_Space, CaseRanges, asciiFold and caseOrbit, and the version) to Go 1.26.10's own
// src/unicode/tables.go, read from the Go source folder `SLIPSTONE_TEST_GO_SRC` names. The file is not
// copied into the tree, so the test is ignored by default:
//
//   SLIPSTONE_TEST_GO_SRC=<go1.26.10>/go/src cargo test -p slipstone-text --lib -- --ignored go_tables
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing,
    reason = "test code: a failed expectation panics"
)]

use std::collections::HashMap;

use super::super::unicode_tables::{
    ASCII_FOLD, CASE_ORBIT, CASE_RANGES, CATEGORIES, UNICODE_TABLES, UNICODE_VERSION, UPPER_LOWER,
    WHITE_SPACE,
};

/// The lines after the line `head`, up to the next line that is `}`.
fn block<'a>(src: &'a str, head: &str) -> Vec<&'a str> {
    let mut lines = src.lines().skip_while(|l| *l != head);
    assert!(lines.next().is_some(), "no line {head:?} in tables.go");
    lines.take_while(|l| *l != "}").collect()
}

fn hex(s: &str) -> u32 {
    let s = s.trim();
    let digits = s
        .strip_prefix("0x")
        .unwrap_or_else(|| panic!("not hex: {s:?}"));
    u32::from_str_radix(digits, 16).unwrap_or_else(|e| panic!("{s:?}: {e}"))
}

/// The items of one entry line `{a, b, c},`.
fn entry(line: &str) -> Vec<&str> {
    line.trim()
        .strip_prefix('{')
        .and_then(|l| l.strip_suffix("},"))
        .unwrap_or_else(|| panic!("not an entry: {line:?}"))
        .split(", ")
        .collect()
}

/// `var <var> = &RangeTable{...}`: its R16 then R32 (lo, hi, stride) triples.
fn range_table(src: &str, var: &str) -> Vec<(u32, u32, u32)> {
    let mut out = Vec::new();
    let mut in_section = false;
    for line in block(src, &format!("var {var} = &RangeTable{{")) {
        match line {
            "\tR16: []Range16{" | "\tR32: []Range32{" => in_section = true,
            "\t}," => in_section = false,
            _ if in_section => {
                let e = entry(line);
                assert_eq!(e.len(), 3, "{var}: {line:?}");
                out.push((hex(e[0]), hex(e[1]), e[2].parse().unwrap()));
            }
            _ => assert!(
                line.starts_with("\tLatinOffset: "),
                "{var}: a line not read: {line:?}"
            ),
        }
    }
    assert!(!out.is_empty(), "{var}: no ranges");
    out
}

#[test]
#[ignore = "needs SLIPSTONE_TEST_GO_SRC (Go 1.26.10's src folder; tables.go is not copied into the tree)"]
fn every_unicode_table_range_is_go_s_tables_go() {
    let Some(root) = std::env::var("SLIPSTONE_TEST_GO_SRC")
        .ok()
        .filter(|v| !v.is_empty())
    else {
        panic!("set SLIPSTONE_TEST_GO_SRC to Go 1.26.10's src folder");
    };
    let path = format!("{root}/unicode/tables.go");
    let src = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));

    let version = src
        .lines()
        .find_map(|l| l.strip_prefix("const Version = \"")?.strip_suffix('"'))
        .expect("const Version");
    assert_eq!(UNICODE_VERSION, version);
    assert!(
        UNICODE_TABLES.starts_with(&format!("{version}, ")),
        "{UNICODE_TABLES}"
    );

    // `\tCc     = _Cc // ...`: the exported names bound to the tables (the last binding wins).
    let mut binding: HashMap<&str, &str> = HashMap::new();
    let ident = |c: char| c.is_ascii_alphanumeric() || c == '_';
    for line in src.lines().filter(|l| l.starts_with('\t')) {
        let Some((name, rest)) = line.trim().split_once(" = ") else {
            continue;
        };
        let name = name.trim_end();
        let var = rest.split(|c: char| !ident(c)).next().unwrap_or("");
        if var.starts_with('_') && !name.is_empty() && name.chars().all(ident) {
            binding.insert(name, var);
        }
    }

    // `unicode.Categories`, in Go's order, every range of every table.
    let go_categories: Vec<(&str, &str)> = block(&src, "var Categories = map[string]*RangeTable{")
        .into_iter()
        .map(|l| {
            let (name, var) = l.trim().split_once(':').unwrap();
            (name.trim_matches('"'), var.trim().trim_end_matches(','))
        })
        .collect();
    assert_eq!(go_categories.len(), 38);
    assert_eq!(CATEGORIES.len(), go_categories.len());
    let mut ranges = 0;
    for (&(name, table), &(go_name, go_var)) in CATEGORIES.iter().zip(&go_categories) {
        assert_eq!(name, go_name);
        let go_table = range_table(&src, binding[go_var]);
        assert_eq!(table, go_table.as_slice(), "category {name}");
        ranges += table.len();
    }
    assert_eq!(WHITE_SPACE, range_table(&src, "_White_Space").as_slice());

    // `CaseRanges`: (lo, hi, d{upper, lower, title}), UpperLower = MaxRune + 1.
    assert_eq!(UPPER_LOWER, 0x10_FFFF + 1);
    let delta = |d: &str| {
        if d == "UpperLower" {
            UPPER_LOWER
        } else {
            d.parse().unwrap()
        }
    };
    let go_case_ranges: Vec<(u32, u32, [i32; 3])> = block(&src, "var _CaseRanges = []CaseRange{")
        .into_iter()
        .map(|l| {
            let (bounds, deltas) = l
                .trim()
                .strip_prefix('{')
                .and_then(|l| l.strip_suffix("}},"))
                .and_then(|l| l.split_once(", d{"))
                .unwrap_or_else(|| panic!("not a CaseRange: {l:?}"));
            let (lo, hi) = bounds.split_once(", ").unwrap();
            let d: Vec<i32> = deltas.split(", ").map(delta).collect();
            (hex(lo), hex(hi), [d[0], d[1], d[2]])
        })
        .collect();
    assert_eq!(CASE_RANGES, go_case_ranges.as_slice());

    let go_ascii_fold: Vec<u16> = block(&src, "var asciiFold = [MaxASCII + 1]uint16{")
        .into_iter()
        .map(|l| u16::try_from(hex(l.trim().trim_end_matches(','))).unwrap())
        .collect();
    assert_eq!(ASCII_FOLD.as_slice(), go_ascii_fold.as_slice());

    let go_case_orbit: Vec<(u32, u32)> = block(&src, "var caseOrbit = []foldPair{")
        .into_iter()
        .map(|l| {
            let e = entry(l);
            assert_eq!(e.len(), 2, "{l:?}");
            (hex(e[0]), hex(e[1]))
        })
        .collect();
    assert_eq!(CASE_ORBIT, go_case_orbit.as_slice());

    eprintln!(
        "tables.go {version}: {} categories, {ranges} ranges, {} White_Space, {} CaseRanges, \
         {} asciiFold, {} caseOrbit",
        CATEGORIES.len(),
        WHITE_SPACE.len(),
        CASE_RANGES.len(),
        ASCII_FOLD.len(),
        CASE_ORBIT.len()
    );
}
