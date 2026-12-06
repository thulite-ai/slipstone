//! How every command reports: a Markdown table of the result's numbers on
//! stdout, the whole JSON in `--out` when given, and the exit code (0 done
//! and passed, 1 a check failed, 2 refused).

use std::fmt::Write as _;
use std::process::ExitCode;

use slipstone_text::go_json::{self, Json};

/// Longest text value shown in a table cell; the JSON keeps it whole.
const CELL_CHARS: usize = 96;

/// Each scalar in `v` as a `(path, value)` row, arrays and objects walked
/// in order (`prompts[0].tok_s`).
fn rows(path: &str, v: &Json, out: &mut Vec<(String, String)>) {
    match v {
        Json::Object(members) => {
            for (k, child) in members {
                let p = if path.is_empty() {
                    k.clone()
                } else {
                    format!("{path}.{k}")
                };
                rows(&p, child, out);
            }
        }
        Json::Array(items) => {
            for (i, child) in items.iter().enumerate() {
                rows(&format!("{path}[{i}]"), child, out);
            }
        }
        Json::String(s) => {
            let one_line: String = s
                .chars()
                .map(|c| if c.is_control() { ' ' } else { c })
                .collect();
            let shown: String = one_line.chars().take(CELL_CHARS).collect();
            let more = if one_line.chars().count() > CELL_CHARS {
                "…"
            } else {
                ""
            };
            out.push((
                path.to_owned(),
                format!("{}{more}", shown.replace('|', "\\|")),
            ));
        }
        other => out.push((path.to_owned(), go_json::write_json(other))),
    }
}

/// `json` as a two-column Markdown table (the text itself when it is not
/// JSON).
#[must_use]
pub(crate) fn markdown(json: &str) -> String {
    let Ok(doc) = go_json::parse(json) else {
        return json.to_owned();
    };
    let mut r = Vec::new();
    rows("", &doc, &mut r);
    let mut s = String::from("| field | value |\n|---|---|\n");
    for (k, v) in r {
        let _ = writeln!(s, "| `{k}` | {v} |");
    }
    s
}

/// Report a runner's result: the table on stdout, the JSON in `out`.
pub(crate) fn emit(
    result: Result<(String, bool), slipstone_engine::Refusal>,
    out: Option<&str>,
) -> ExitCode {
    match result {
        Ok((json, pass)) => {
            if let Some(path) = out
                && let Err(e) = std::fs::write(path, format!("{json}\n"))
            {
                eprintln!("slipstone: --out {path}: {e}");
                return ExitCode::from(2);
            }
            print!("{}", markdown(&json));
            eprintln!("result: {}", if pass { "PASS" } else { "FAIL" });
            if pass {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(1)
            }
        }
        Err(refusal) => {
            eprintln!("slipstone: refused: {refusal}");
            ExitCode::from(2)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::markdown;

    #[test]
    fn nested_results_become_rows() {
        let t = markdown(
            r#"{"pass":true,"decode":{"tok_s":60.35},"runs":[{"name":"facts|x"},{"name":"rust"}]}"#,
        );
        assert_eq!(
            t,
            "| field | value |\n|---|---|\n| `pass` | true |\n| `decode.tok_s` | 60.35 |\n| `runs[0].name` | facts\\|x |\n| `runs[1].name` | rust |\n"
        );
    }

    #[test]
    fn long_text_is_clipped_and_kept_on_one_line() {
        let long = "a\n".repeat(100);
        let t = markdown(&format!("{{\"answer\":{long:?}}}"));
        assert!(t.contains("| `answer` | a a a"));
        assert!(t.ends_with("…|\n") || t.ends_with("… |\n"));
        assert!(markdown("not json").starts_with("not json"));
    }
}
