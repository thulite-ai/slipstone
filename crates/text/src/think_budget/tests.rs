// The plain-logic cases of Ollama's mlxrunner/think_budget_test.go (MIT licence), see
// LICENSE-ollama: TestLoadThinkBudgetConfig, TestNewThinkBudgetEdgeCases (all but its Prepare
// subtest, which needs the runner) and TestThinkBudgetStateMachine. Go sets the environment
// with t.Setenv; here the two values go to `think_budget_config_from` (setting the environment
// from a test is unsafe in Rust and races other tests). The decoder, speculative, grammar and
// tool-call tests drive the runner, the sampler and the grammar: they belong to those pieces.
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

use super::*;
use crate::tokenizer::{TokenizerConfig, load_uncovered};

const TB_TOK_MODEL: i32 = 0;
const TB_TOK_THINK: i32 = 1;
const TB_TOK_THOUGHT_BODY: i32 = 2;
const TB_TOK_END: i32 = 3;
const TB_TOK_TEXT: i32 = 4;

/// newThinkBudgetTokenizer: an 8-token BPE tokenizer with Inkling 2 special frame markers and a
/// valid JSON answer piece.
fn new_think_budget_tokenizer() -> Tokenizer {
    let doc = r#"{"added_tokens":[
        {"id":0,"content":"<|message_model|>","normalized":false,"special":true},
        {"id":1,"content":"<|content_thinking|>","normalized":false,"special":true},
        {"id":3,"content":"<|end_message|>","normalized":false,"special":true},
        {"id":4,"content":"<|content_text|>","normalized":false,"special":true},
        {"id":5,"content":"{\"slot_0\":\"ok\"}","normalized":false,"special":false},
        {"id":7,"content":"<eos>","normalized":false,"special":true}],
      "model":{"type":"BPE","merges":[],"vocab":{"<|message_model|>":0,"<|content_thinking|>":1,"a":2,
        "<|end_message|>":3,"<|content_text|>":4,"{\"slot_0\":\"ok\"}":5,"b":6,"<eos>":7}}}"#;
    let config = TokenizerConfig {
        generation_config_json: br#"{"eos_token_id":[7]}"#.to_vec(),
        ..TokenizerConfig::default()
    };
    load_uncovered(doc.as_bytes(), Some(&config)).unwrap()
}

fn new_qwen_think_budget_tokenizer() -> Tokenizer {
    let doc = r#"{"added_tokens":[
        {"id":1,"content":"</think>","normalized":false,"special":true},
        {"id":4,"content":"<eos>","normalized":false,"special":true}],
      "model":{"type":"BPE","merges":[],"vocab":{"a":0,"</think>":1,"ok":2,"b":3,"<eos>":4,"x":5,"y":6,"z":7}}}"#;
    let config = TokenizerConfig {
        generation_config_json: br#"{"eos_token_id":[4]}"#.to_vec(),
        ..TokenizerConfig::default()
    };
    load_uncovered(doc.as_bytes(), Some(&config)).unwrap()
}

fn inkling2_think_frame() -> ThinkBudgetFrame {
    ThinkBudgetFrame {
        starts_in_thinking: false,
        open: "<|message_model|><|content_thinking|>".to_owned(),
        natural_close: vec!["<|end_message|>".to_owned()],
        force_close: "<|end_message|><|message_model|><|content_text|>".to_owned(),
    }
}

#[test]
fn test_think_budget_config_from_env() {
    // default unset is disabled
    let cfg = think_budget_config_from("", "").unwrap();
    assert!(
        !cfg.enabled && !cfg.has_fraction && cfg.reserve_tokens == 0,
        "{cfg:?}"
    );

    // valid fraction and reserve
    let cfg = think_budget_config_from("0.75", "2048").unwrap();
    assert!(cfg.enabled && cfg.has_fraction, "{cfg:?}");
    assert!((cfg.max_fraction - 0.75).abs() < f64::EPSILON && cfg.reserve_tokens == 2048);

    // reserve only enables cap
    let cfg = think_budget_config_from("", "512").unwrap();
    assert!(
        cfg.enabled && !cfg.has_fraction && cfg.reserve_tokens == 512,
        "{cfg:?}"
    );

    // invalid values ignored
    for bad_frac in ["0", "1", "-0.5", "1.5", "NaN", "Inf", "abc"] {
        let cfg = think_budget_config_from(bad_frac, "-5").unwrap();
        assert!(
            !cfg.enabled && !cfg.has_fraction && cfg.reserve_tokens == 0,
            "badFrac={bad_frac:?}: {cfg:?}"
        );
    }
}

#[test]
fn hex_fraction_is_refused_by_name() {
    // The one named departure from Go (whose strconv.ParseFloat reads these as hexadecimal
    // floats): after an optional sign, 0x or 0X is an error, never "no cap".
    for hex in [
        "0x1p-1", "0X1P-1", "+0x0.8p0", "-0x1p-1", " 0x1p-1 ", "0x", "0xzz",
    ] {
        let got = think_budget_config_from(hex, "");
        assert_eq!(got, Err(Error(HEX_FRACTION_REFUSED.to_owned())), "{hex:?}");
    }
    assert_eq!(
        HEX_FRACTION_REFUSED,
        "SLIPSTONE_THINK_MAX_FRACTION: hexadecimal spelling is not accepted"
    );
    // Every other spelling keeps its behaviour: decimal fractions are read, the rest ignored.
    for (ok, want) in [
        ("0.5", 0.5),
        ("+0.25", 0.25),
        (".5", 0.5),
        ("5e-1", 0.5),
        ("0", -1.0),
    ] {
        let cfg = think_budget_config_from(ok, "").unwrap();
        if want < 0.0 {
            assert!(!cfg.has_fraction, "{ok:?}: {cfg:?}");
        } else {
            assert!(
                cfg.has_fraction && (cfg.max_fraction - want).abs() < f64::EPSILON,
                "{ok:?}: {cfg:?}"
            );
        }
    }
    for ignored in ["x0.5", "00x1", "0b1", "1e400", "abc"] {
        let cfg = think_budget_config_from(ignored, "").unwrap();
        assert!(!cfg.enabled && !cfg.has_fraction, "{ignored:?}: {cfg:?}");
    }
}

#[test]
fn test_new_think_budget_edge_cases() {
    let tok = new_think_budget_tokenizer();
    let frame = inkling2_think_frame();
    let on = think_budget_config_from("0.75", "2048").unwrap();

    // unset env returns nil
    let off = think_budget_config_from("", "").unwrap();
    assert!(new_think_budget_with(off, Some(&frame), Some(&tok), 16384, 16384).is_none());

    // requested num_predict <= 0 returns nil
    for req_n in [-1, 0] {
        assert!(
            new_think_budget_with(on, Some(&frame), Some(&tok), req_n, 16384).is_none(),
            "requested={req_n}"
        );
    }

    // num_predict <= reserve returns nil
    for n in [1024, 2048, 2050, 2051] {
        assert!(
            new_think_budget_with(on, Some(&frame), Some(&tok), n, n).is_none(),
            "n={n}: no headroom above reserve+close"
        );
    }

    // exact headroom math: 16384: frac reserve is 4096 > 2048; 3 close tokens -> maxThink = 12285.
    let b = new_think_budget_with(on, Some(&frame), Some(&tok), 16384, 16384).unwrap();
    assert_eq!(b.close_tokens, vec![TB_TOK_END, TB_TOK_MODEL, TB_TOK_TEXT]);
    assert_eq!(b.max_think, 12285);
    // 4096: frac reserve is 1024 < 2048 -> reserve=2048, maxThink = 4096-2048-3 = 2045.
    let b2 = new_think_budget_with(on, Some(&frame), Some(&tok), 4096, 4096).unwrap();
    assert_eq!(b2.max_think, 2045);

    // The Prepare wiring (NumPredict 100 with 0.5 and 10 gives maxThink 47) as the budget math.
    let half = think_budget_config_from("0.5", "10").unwrap();
    let b3 = new_think_budget_with(half, Some(&frame), Some(&tok), 100, 100).unwrap();
    assert_eq!(b3.max_think, 47);
    assert!(new_think_budget_with(half, Some(&frame), Some(&tok), -1, 100).is_none());
}

#[test]
fn test_think_budget_state_machine() {
    let tok = new_think_budget_tokenizer();
    let frame = inkling2_think_frame();
    let cfg = think_budget_config_from("0.5", "4").unwrap();

    // inkling2 triggers at exact maxThink and forces 3 close tokens
    // NumPredict=12 -> reserve=6, close=3, maxThink=3.
    let mut b = new_think_budget_with(cfg, Some(&frame), Some(&tok), 12, 12).unwrap();
    assert_eq!(b.max_think, 3);
    b.observe(TB_TOK_MODEL); // generated=1, WaitOpen
    assert!(b.next_forced(None).is_none(), "forced during WaitOpen");
    b.observe(TB_TOK_THINK); // generated=2, enters Active
    assert!(b.next_forced(None).is_none(), "forced before maxThink");
    b.observe(TB_TOK_THOUGHT_BODY); // generated=3 == maxThink
    assert!(b.must_park(), "expected mustPark() == true at maxThink");
    let mut forced = Vec::new();
    while let Some(id) = b.next_forced(None) {
        forced.push(id);
        b.observe(id);
    }
    assert_eq!(forced, vec![TB_TOK_END, TB_TOK_MODEL, TB_TOK_TEXT]);
    assert!(!b.active() && !b.must_park() && b.triggered);

    // inkling2 skips thinking disengages immediately
    let mut b = new_think_budget_with(cfg, Some(&frame), Some(&tok), 12, 12).unwrap();
    b.observe(TB_TOK_MODEL);
    b.observe(TB_TOK_TEXT); // diverged from <|content_thinking|>
    assert!(
        !b.active(),
        "expected budget to disengage when model starts directly in text frame"
    );
    for _ in 0..10 {
        b.observe(TB_TOK_THOUGHT_BODY);
        assert!(
            b.next_forced(None).is_none(),
            "unexpected force after skipping thinking"
        );
    }
    assert!(!b.triggered);

    // natural close before and on exact maxThink does not force
    let mut b = new_think_budget_with(cfg, Some(&frame), Some(&tok), 12, 12).unwrap();
    b.observe(TB_TOK_MODEL);
    b.observe(TB_TOK_THINK);
    b.observe(TB_TOK_END); // natural close on the 3rd token
    assert!(!b.active() && !b.must_park());
    assert!(
        b.next_forced(None).is_none(),
        "unexpected double-close on natural close at maxThink"
    );

    // qwen StartsInThinking forces single close token
    let q_tok = new_qwen_think_budget_tokenizer();
    let q_frame = ThinkBudgetFrame {
        starts_in_thinking: true,
        open: String::new(),
        natural_close: vec!["</think>".to_owned()],
        force_close: "</think>".to_owned(),
    };
    // NumPredict=10 -> reserve=5, close=1 (</think>), maxThink=4.
    let q_cfg = think_budget_config_from("0.5", "3").unwrap();
    let mut b = new_think_budget_with(q_cfg, Some(&q_frame), Some(&q_tok), 10, 10).unwrap();
    assert_eq!(b.max_think, 4);
    for _ in 0..3 {
        b.observe(0); // "a"
        assert!(b.next_forced(None).is_none(), "forced too early");
    }
    b.observe(0); // 4th token -> maxThink reached
    assert_eq!(b.next_forced(None), Some(1));
    assert!(!b.active(), "expected closed after single forced </think>");
}

/// A grammar that refuses the close sequence: the cap is skipped and the budget closes.
struct Refuses;

impl GrammarProbe for Refuses {
    fn allows_sequence(&mut self, _tokens: &[i32]) -> bool {
        false
    }
}

#[test]
fn grammar_refusal_skips_the_cap() {
    let tok = new_think_budget_tokenizer();
    let frame = inkling2_think_frame();
    let cfg = think_budget_config_from("0.5", "4").unwrap();
    let mut b = new_think_budget_with(cfg, Some(&frame), Some(&tok), 12, 12).unwrap();
    for id in [TB_TOK_MODEL, TB_TOK_THINK, TB_TOK_THOUGHT_BODY] {
        b.observe(id);
    }
    assert_eq!(b.draft_cap(), 0);
    assert!(b.next_forced(Some(&mut Refuses)).is_none());
    assert!(!b.active() && !b.triggered);
    assert_eq!(b.draft_cap(), -1);
}

/// What GO mlxrunner/think_budget.go:26-34 (and the Rust) does with one
/// `SLIPSTONE_THINK_MAX_FRACTION` spelling.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Fraction {
    /// A finite value in (0, 1): the cap is set to it.
    Cap(f64),
    /// An error, NaN, an infinity or a value outside (0, 1): Go warns "ignored", no cap.
    Ignored,
    /// Refused by name in the Rust: hexadecimal.
    Hex,
    /// Refused by name in the Rust: an underscore.
    Underscore,
}

fn fraction_outcome(s: &str) -> Fraction {
    match think_budget_config_from(s, "") {
        Ok(cfg) if cfg.has_fraction => Fraction::Cap(cfg.max_fraction),
        Ok(cfg) => {
            assert!(!cfg.enabled, "{s:?}: {cfg:?}");
            Fraction::Ignored
        }
        Err(Error(e)) if e == HEX_FRACTION_REFUSED => Fraction::Hex,
        Err(Error(e)) if e == UNDERSCORE_FRACTION_REFUSED => Fraction::Underscore,
        Err(e) => panic!("{s:?}: unexpected {e}"),
    }
}

#[test]
fn every_go_float_spelling_is_go_s_outcome_or_refused_by_name() {
    use Fraction::{Cap, Hex, Ignored, Underscore};
    // Each row: a spelling, what Go 1.26.10 gives it (strconv.ParseFloat(s, 64), READ in
    // internal/strconv/atof.go: `special` :37-67, `readFloat` :171-308, `atof64` :614,
    // `ParseFloat` :692-698, `underscoreOK` atoi.go:251-296; then think_budget.go:26-34), and
    // what the Rust gives. Each row is Go's outcome, or a refusal by name; none is a silent
    // difference.
    let rows: &[(&str, Fraction, Fraction)] = &[
        // decimal, a leading sign, leading zeros, a bare point on either side
        ("0.5", Cap(0.5), Cap(0.5)),
        ("+0.5", Cap(0.5), Cap(0.5)),
        ("-0.5", Ignored, Ignored),
        ("00.25", Cap(0.25), Cap(0.25)),
        (".5", Cap(0.5), Cap(0.5)),
        ("0.", Ignored, Ignored),
        ("1.", Ignored, Ignored),
        ("1", Ignored, Ignored),
        ("0", Ignored, Ignored),
        ("-0", Ignored, Ignored),
        (
            "0.9999999999999999",
            Cap(0.999_999_999_999_999_9),
            Cap(0.999_999_999_999_999_9),
        ),
        ("0.99999999999999999", Ignored, Ignored),
        (".", Ignored, Ignored),
        ("+", Ignored, Ignored),
        ("-", Ignored, Ignored),
        ("+-0.5", Ignored, Ignored),
        ("0.5.0", Ignored, Ignored),
        ("0,5", Ignored, Ignored),
        ("0.5 x", Ignored, Ignored),
        // TrimSpace and str::trim: the same White_Space set
        (" 0.5\t\n", Cap(0.5), Cap(0.5)),
        ("\u{a0}0.5\u{3000}", Cap(0.5), Cap(0.5)),
        ("\u{200b}0.5", Ignored, Ignored),
        ("\u{ff10}.\u{ff15}", Ignored, Ignored),
        // an exponent with either sign or none, either case
        ("5e-1", Cap(0.5), Cap(0.5)),
        ("5E-1", Cap(0.5), Cap(0.5)),
        ("5e-01", Cap(0.5), Cap(0.5)),
        ("0.05e1", Cap(0.5), Cap(0.5)),
        ("0.05e+1", Cap(0.5), Cap(0.5)),
        ("5e0", Ignored, Ignored),
        ("5e", Ignored, Ignored),
        ("5e+", Ignored, Ignored),
        ("e-1", Ignored, Ignored),
        // subnormal, underflow to 0 (no error in Go), overflow (ErrRange and Inf in Go)
        ("5e-324", Cap(5e-324), Cap(5e-324)),
        ("1e-320", Cap(1e-320), Cap(1e-320)),
        ("1e-400", Ignored, Ignored),
        ("1e400", Ignored, Ignored),
        ("-1e400", Ignored, Ignored),
        // infinities and NaN, any case; a signed NaN is ErrSyntax in Go and NaN in Rust
        ("inf", Ignored, Ignored),
        ("+Inf", Ignored, Ignored),
        ("-INF", Ignored, Ignored),
        ("infinity", Ignored, Ignored),
        ("+Infinity", Ignored, Ignored),
        ("-iNfInItY", Ignored, Ignored),
        ("infin", Ignored, Ignored),
        ("infinityx", Ignored, Ignored),
        ("nan", Ignored, Ignored),
        ("NaN", Ignored, Ignored),
        ("nAN", Ignored, Ignored),
        ("+nan", Ignored, Ignored),
        ("-NaN", Ignored, Ignored),
        // hexadecimal with a p exponent (Go reads it), and Go's refused hex spellings
        ("0x1p-1", Cap(0.5), Hex),
        ("0X1P-1", Cap(0.5), Hex),
        ("+0x.8p0", Cap(0.5), Hex),
        ("-0x1p-1", Ignored, Hex),
        ("0x1p+0", Ignored, Hex),
        ("0x1", Ignored, Hex),
        ("0x", Ignored, Hex),
        ("0x_1p-1", Cap(0.5), Hex),
        // underscores between digits (Go reads them), and Go's refused underscore spellings
        ("0.5_0", Cap(0.5), Underscore),
        ("0.1_2_3", Cap(0.123), Underscore),
        ("1_0e-1_1", Cap(1e-10), Underscore),
        ("_0.5", Ignored, Underscore),
        ("+_0.5", Ignored, Underscore),
        ("0.5_", Ignored, Underscore),
        ("0._5", Ignored, Underscore),
        ("0__5", Ignored, Underscore),
        ("5_e-1", Ignored, Underscore),
        ("_", Ignored, Underscore),
        // other base prefixes and suffixes: ParseFloat reads only 0x
        ("0b1", Ignored, Ignored),
        ("0o1", Ignored, Ignored),
        ("0.5i", Ignored, Ignored),
    ];
    for &(s, go, rust) in rows {
        assert!(
            rust == go || matches!(rust, Hex | Underscore),
            "{s:?}: a silent difference in the table itself"
        );
        assert_eq!(fraction_outcome(s), rust, "{s:?} (Go: {go:?})");
    }
    assert_eq!(
        UNDERSCORE_FRACTION_REFUSED,
        "SLIPSTONE_THINK_MAX_FRACTION: underscore spelling is not accepted"
    );
}

#[test]
fn every_go_atoi_spelling_of_the_reserve_is_go_s_outcome() {
    // GO think_budget.go:36-41 reads SLIPSTONE_THINK_RESERVE_TOKENS with strconv.Atoi(TrimSpace(s))
    // (internal/strconv/atoi.go:214-248: a sign, then ASCII digits only; ParseInt(s, 10, 0)
    // past 18 bytes, which allows no underscore or prefix in base 10), then keeps n >= 0.
    // Each row: a spelling and the reserve Go keeps (None: ignored). Rust's i64 parse gives
    // every one.
    let rows: &[(&str, Option<i64>)] = &[
        ("5", Some(5)),
        ("+5", Some(5)),
        ("007", Some(7)),
        (" 12\n", Some(12)),
        ("\u{a0}3", Some(3)),
        ("0", Some(0)),
        ("-0", Some(0)),
        ("-5", None),
        ("+", None),
        ("-", None),
        ("+-5", None),
        ("1_000", None),
        ("0x10", None),
        ("0b1", None),
        ("5.0", None),
        ("5e2", None),
        ("1 0", None),
        ("\u{ff15}", None),
        ("123456789012345678", Some(123_456_789_012_345_678)),
        ("9223372036854775807", Some(i64::MAX)),
        ("+9223372036854775807", Some(i64::MAX)),
        ("09223372036854775807", Some(i64::MAX)),
        ("9223372036854775808", None),
        ("-9223372036854775808", None),
        ("99999999999999999999", None),
    ];
    for &(s, want) in rows {
        let cfg = think_budget_config_from("", s).unwrap();
        match want {
            Some(n) => assert!(
                cfg.reserve_tokens == n && cfg.enabled == (n > 0),
                "{s:?}: {cfg:?}"
            ),
            None => assert!(cfg.reserve_tokens == 0 && !cfg.enabled, "{s:?}: {cfg:?}"),
        }
    }
}
