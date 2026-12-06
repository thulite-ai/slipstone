// What the Inkling 2 parser needs of Ollama's model/parsers/parsers.go (`overlap`,
// `ParserForName`) and model/parsers/ministral.go (`findJSONEnd`).
// Ported from Ollama (MIT licence), see LICENSE-ollama.
//
// Only the "inkling2" parser is ported; every other parser is another model's code.

/// The Inkling 2 parser (inkling2.go).
pub mod inkling2;

pub use inkling2::Inkling2Parser;

/// `ParserForName` for the one parser ported: `None` for any other name.
#[must_use]
pub fn parser_for_name(name: &str) -> Option<Inkling2Parser> {
    match name {
        "inkling2" => Some(Inkling2Parser::default()),
        _ => None,
    }
}

/// `overlap`: the longest overlap between the suffix of `s` and the prefix of `delim`, in bytes.
#[must_use]
pub fn overlap(s: &str, delim: &str) -> usize {
    let max = delim.len().min(s.len());
    let (s, delim) = (s.as_bytes(), delim.as_bytes());
    for i in (1..=max).rev() {
        if delim.get(..i).is_some_and(|prefix| s.ends_with(prefix)) {
            return i;
        }
    }
    0
}

/// `findJSONEnd`: the byte index of the brace or bracket that closes the first JSON object or
/// array, strings and escapes respected; `None` (Go's -1) while it is incomplete.
#[must_use]
pub fn find_json_end(s: &str) -> Option<usize> {
    let mut depth: i64 = 0;
    let mut in_string = false;
    let mut escaped = false;

    for (i, r) in s.char_indices() {
        if in_string {
            if escaped {
                // If the previous character was a backslash, skip this character
                escaped = false;
            } else if r == '\\' {
                // Mark the next character as escaped
                escaped = true;
            } else if r == '"' {
                // End of string literal
                in_string = false;
            }
            continue;
        }

        match r {
            '"' => in_string = true,
            '{' | '[' => depth = depth.saturating_add(1),
            '}' | ']' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    // Reached the end of the root JSON structure
                    return Some(i);
                }
            }
            _ => {}
        }
    }

    None
}

#[cfg(test)]
mod tests;
