//! Sampling and stop sequences over the wire, without a GPU: every sampling
//! field taken on both routes (streamed, whole and Responses), handed to the
//! model as one [`SamplingOptions`] and never named as ignored; out-of-range
//! values (checked before they are narrowed to `f32`) and malformed `stop`
//! lists refused; the stop buffer alone (held prefixes, the earliest start,
//! overlaps, characters split across tokens, and the same answer however the
//! text is cut into chunks); and stop sequences in whole exchanges: the
//! answer cut before the first one, no part of one ever sent, the thinking
//! never cut, `stop` (not `length`) on the ceiling's last token, a held prefix
//! sent at an end token, the ceiling or a call, a call never lost to a stop
//! sequence after it, and a character split across tokens met whole, in both
//! dialects.
#![forbid(unsafe_code)]
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::too_many_lines,
    reason = "test fixtures"
)]

use super::*;

/// A stand-in that writes `pieces` (one token's bytes each, then the end
/// token) and keeps every sampling setting it is handed.
struct Script {
    pieces: Vec<Vec<u8>>,
    dialect: PromptDialect,
    seen: Vec<SamplingOptions>,
}

impl Script {
    fn new(dialect: PromptDialect, pieces: &[&'static str]) -> Self {
        Self::bytes(
            dialect,
            pieces.iter().map(|p| p.as_bytes().to_vec()).collect(),
        )
    }

    fn bytes(dialect: PromptDialect, pieces: Vec<Vec<u8>>) -> Self {
        Script {
            pieces,
            dialect,
            seen: Vec::new(),
        }
    }
}

impl Model for Script {
    fn dialect(&self) -> PromptDialect {
        self.dialect
    }

    fn render_turn(&self, turn: &Turn) -> Result<String, HttpError> {
        match self.dialect {
            PromptDialect::Qwen35 => Ok("<|im_start|>assistant\n<think>\n".to_owned()),
            PromptDialect::MistralV15 => Ok("<s>[INST]hi[/INST]".to_owned()),
            PromptDialect::Inkling2 => turn.render(),
        }
    }

    fn tokenize(&self, text: &str) -> Result<Vec<u32>, String> {
        Ok(text.bytes().map(u32::from).collect())
    }

    fn set_sampling(&mut self, sampling: &SamplingOptions) {
        self.seen.push(*sampling);
    }

    fn generate(
        &mut self,
        _prompt: &[u32],
        max: usize,
        _guide: Option<&mut AnswerGuide>,
        emit: &mut dyn FnMut(&[u8]) -> bool,
    ) -> Result<Generated, String> {
        let mut tokens = 0;
        for p in &self.pieces {
            if tokens == max {
                break;
            }
            tokens += 1;
            if !emit(p) {
                return Ok(Generated {
                    tokens,
                    ..Generated::default()
                });
            }
        }
        let ended = tokens < max;
        if ended {
            tokens += 1;
            emit(&[]);
        }
        Ok(Generated {
            tokens,
            ended,
            ..Generated::default()
        })
    }
}

/// Serve `model` on a fresh loopback port until `run` is done with it: what
/// `run` returned and the model, its settings kept.
fn with_server<T>(model: Script, run: impl FnOnce(SocketAddr) -> T) -> (T, Script) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, rx) = mpsc::channel();
    let stop = tx.clone();
    let server = thread::spawn(move || {
        let mut model = model;
        serve(listener, &config(), &mut model, (tx, rx)).unwrap();
        model
    });
    let out = run(addr);
    stop.send(Control::Shutdown).unwrap();
    (out, server.join().unwrap())
}

/// Every sampling field, in range.
const ALL: &str = r#","temperature":0.7,"top_p":0.9,"top_k":40,"min_p":0.05,"repeat_penalty":1.1,"frequency_penalty":0.5,"presence_penalty":-0.25,"seed":18446744073709551615"#;

fn all_options() -> SamplingOptions {
    SamplingOptions {
        temperature: Some(0.7),
        top_p: Some(0.9),
        top_k: Some(40),
        min_p: Some(0.05),
        repeat_penalty: Some(1.1),
        frequency_penalty: Some(0.5),
        presence_penalty: Some(-0.25),
        seed: Some(u64::MAX),
    }
}

fn chat(extra: &str) -> String {
    format!(r#"{{"model":"{ALIAS}"{extra},"messages":[{{"role":"user","content":"Hi"}}]}}"#)
}

const HELLO: &[&str] = &[
    "I will ",
    "STOP",
    " thinking.\n",
    "</think>",
    "\n\n",
    "Hello ",
    "wor",
    "ld ST",
    "OP and more",
    " text.",
];

/// Each chunk's `delta.content`, in order.
fn deltas(events: &[String]) -> Vec<String> {
    events
        .iter()
        .filter(|e| *e != "[DONE]")
        .filter_map(|e| {
            let j = go_json::parse(e).unwrap();
            at_str(&j, &["choices", "0", "delta", "content"]).map(str::to_owned)
        })
        .collect()
}

#[test]
fn every_sampling_field_reaches_the_model_on_both_routes() {
    let model = Script::new(PromptDialect::Qwen35, HELLO);
    let ((), model) = with_server(model, |addr| {
        for b in [
            chat(&format!(r#","stream":true{ALL}"#)),
            chat(&format!(r#","stream":false{ALL}"#)),
        ] {
            let r = fetch(addr, "POST", "/v1/chat/completions", Some(&b)).unwrap();
            assert_eq!(r.status, 200, "{}", r.head);
            assert!(!r.head.contains("X-Slipstone-Ignored"), "{}", r.head);
        }
        let ask = r#"[{"role":"user","content":"Hi"}]"#;
        let r = fetch(addr, "POST", "/v1/responses", Some(&body(ALL, ask))).unwrap();
        assert_eq!(r.status, 200, "{}", r.head);
        assert!(!r.head.contains("X-Slipstone-Ignored"), "{}", r.head);
        check_stream(&r.body, &[]).unwrap();
        // A request with none hands the model the default (its own decoding).
        let r = fetch(addr, "POST", "/v1/chat/completions", Some(&chat(""))).unwrap();
        assert_eq!(r.status, 200, "{}", r.head);
    });
    assert_eq!(
        model.seen,
        [
            all_options(),
            all_options(),
            all_options(),
            SamplingOptions::default()
        ]
    );
}

#[test]
fn no_sampling_field_or_stop_is_ever_named_as_ignored() {
    let cfg = config();
    for (key, value) in [
        ("temperature", "0"),
        ("top_p", "1"),
        ("top_k", "0"),
        ("min_p", "0.1"),
        ("repeat_penalty", "1"),
        ("frequency_penalty", "-2"),
        ("presence_penalty", "2"),
        ("seed", "0"),
        ("stop", r#"["a","b","c","d"]"#),
        ("stop", r#""END""#),
        ("stop", "[]"),
        ("logit_bias", "{}"),
    ] {
        assert!(chat::APPLIED.contains(&key), "{key}");
        assert!(!chat::IGNORED_KNOWN.contains(&key), "{key}");
        let b = chat(&format!(r#","{key}":{value}"#));
        let (_, o) = chat::parse_chat(b.as_bytes(), &cfg).unwrap();
        assert!(
            o.ignored.is_empty() && o.header().is_empty(),
            "{key}: {o:?}"
        );
        let r = body(
            &format!(r#","{key}":{value}"#),
            r#"[{"role":"user","content":"Hi"}]"#,
        );
        if key == "logit_bias" {
            // The Responses route takes no logit_bias at all.
            assert_eq!(
                parse_turn(r.as_bytes(), ALIAS, 1000).unwrap_err().status,
                400
            );
        } else {
            parse_turn(r.as_bytes(), ALIAS, 1000).unwrap_or_else(|e| panic!("{key}: {e:?}"));
        }
    }
    // A bias that would change a logit is refused, never dropped.
    let b = chat(r#","logit_bias":{"50256":-100}"#);
    assert_eq!(
        chat::parse_chat(b.as_bytes(), &cfg).unwrap_err().status,
        400
    );
    // Values as sent, `null` as left out.
    let b = chat(r#","temperature":null,"top_k":7,"stop":null"#);
    let (t, _) = chat::parse_chat(b.as_bytes(), &cfg).unwrap();
    assert_eq!(t.sampling.temperature, None);
    assert_eq!(t.sampling.top_k, Some(7));
    assert_eq!(t.stop, [] as [String; 0]);
}

#[test]
fn out_of_range_sampling_and_bad_stops_are_refused_on_both_routes() {
    let cfg = config();
    for extra in [
        r#","temperature":2.5"#,
        r#","temperature":-0.5"#,
        r#","temperature":"hot""#,
        r#","temperature":1e999"#,
        r#","top_p":0"#,
        r#","top_p":1.5"#,
        r#","top_k":-1"#,
        r#","top_k":1.5"#,
        r#","top_k":1000001"#,
        r#","min_p":1.5"#,
        r#","min_p":-0.1"#,
        r#","repeat_penalty":0"#,
        r#","repeat_penalty":11"#,
        r#","repeat_penalty":1e-40"#,
        r#","repeat_penalty":0.0099"#,
        r#","temperature":2.00000001"#,
        r#","top_p":1.00000001"#,
        r#","top_p":1e-50"#,
        r#","min_p":1.0000000001"#,
        r#","frequency_penalty":2.0000001"#,
        r#","presence_penalty":-2.00000001"#,
        r#","frequency_penalty":3"#,
        r#","presence_penalty":-3"#,
        r#","seed":-1"#,
        r#","seed":1.5"#,
        r#","seed":18446744073709551616"#,
        r#","seed":"7""#,
        r#","stop":["a","b","c","d","e"]"#,
        r#","stop":"""#,
        r#","stop":["a",""]"#,
        r#","stop":[1]"#,
        r#","stop":{"a":1}"#,
        r#","stop":true"#,
    ] {
        let c = chat::parse_chat(chat(extra).as_bytes(), &cfg).unwrap_err();
        assert_eq!(c.status, 400, "{extra}");
        let r = body(extra, r#"[{"role":"user","content":"Hi"}]"#);
        let e = parse_turn(r.as_bytes(), ALIAS, 1000).unwrap_err();
        assert_eq!(e.status, 400, "{extra}");
    }
    // Over the wire too, before any lease.
    let model = Script::new(PromptDialect::Qwen35, HELLO);
    let ((), model) = with_server(model, |addr| {
        let r = fetch(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(&chat(r#","top_p":0"#)),
        )
        .unwrap();
        assert_eq!(r.status, 400, "{}", r.head);
        let ask = r#"[{"role":"user","content":"Hi"}]"#;
        let r = fetch(
            addr,
            "POST",
            "/v1/responses",
            Some(&body(r#","stop":["","x"]"#, ask)),
        )
        .unwrap();
        assert_eq!(r.status, 400, "{}", r.head);
        // Out of range as sent, though it narrows to the bound: refused.
        for extra in [r#","temperature":2.00000001"#, r#","repeat_penalty":1e-40"#] {
            let r = fetch(addr, "POST", "/v1/chat/completions", Some(&chat(extra))).unwrap();
            assert_eq!(r.status, 400, "{extra}: {}", r.head);
            let r = fetch(addr, "POST", "/v1/responses", Some(&body(extra, ask))).unwrap();
            assert_eq!(r.status, 400, "{extra}: {}", r.head);
        }
    });
    assert_eq!(model.seen, [] as [SamplingOptions; 0]);
}

#[test]
fn values_at_the_bounds_are_taken_as_sent() {
    let cfg = config();
    for (extra, want) in [
        (
            r#","temperature":2"#,
            SamplingOptions {
                temperature: Some(2.0),
                ..SamplingOptions::default()
            },
        ),
        (
            r#","temperature":1.99999999999"#,
            SamplingOptions {
                temperature: Some(2.0),
                ..SamplingOptions::default()
            },
        ),
        (
            r#","repeat_penalty":0.01"#,
            SamplingOptions {
                repeat_penalty: Some(0.01),
                ..SamplingOptions::default()
            },
        ),
        (
            r#","repeat_penalty":10,"top_p":1e-30"#,
            SamplingOptions {
                repeat_penalty: Some(10.0),
                top_p: Some(1e-30),
                ..SamplingOptions::default()
            },
        ),
    ] {
        let (t, _) = chat::parse_chat(chat(extra).as_bytes(), &cfg).unwrap();
        assert_eq!(t.sampling, want, "{extra}");
        let r = body(extra, r#"[{"role":"user","content":"Hi"}]"#);
        assert_eq!(
            parse_turn(r.as_bytes(), ALIAS, 1000).unwrap().sampling,
            want
        );
    }
}

#[test]
fn the_stop_buffer_holds_only_what_may_begin_a_stop() {
    let s = |v: &[&str]| v.iter().map(|x| (*x).to_owned()).collect::<Vec<_>>();
    // Held while it may begin one, let through once it cannot.
    let mut b = StopBuffer::new(&s(&["STOP"]));
    assert_eq!(b.push("Hello S"), ("Hello ".to_owned(), false));
    assert_eq!(b.push("T"), (String::new(), false));
    assert_eq!(b.push("ar"), ("STar".to_owned(), false));
    assert_eq!(b.push(" ST"), (" ".to_owned(), false));
    assert_eq!(b.push("OP!"), (String::new(), true));
    // The earliest start wins, whichever completes first in the text.
    let mut b = StopBuffer::new(&s(&["OP and", "ld STOP"]));
    assert_eq!(b.push("wor"), ("wor".to_owned(), false));
    assert_eq!(b.push("ld ST"), (String::new(), false));
    assert_eq!(b.push("OP and more"), (String::new(), true));
    let mut b = StopBuffer::new(&s(&["bc", "abcd"]));
    // "abcd" starts at 1, "bc" at 2 (and completes first).
    assert_eq!(b.push("xabcd"), ("x".to_owned(), true));
    // A sequence that overlaps itself.
    let mut b = StopBuffer::new(&s(&["aab"]));
    assert_eq!(b.push("aa"), (String::new(), false));
    assert_eq!(b.push("a"), ("a".to_owned(), false));
    // "aaaab": the match starts at 2, so one more "a" goes out.
    assert_eq!(b.push("ab"), ("a".to_owned(), true));
    // Never as much as the longest sequence held; the rest at the end.
    let mut b = StopBuffer::new(&s(&["abcdef", "xy"]));
    assert_eq!(b.push("abcde"), (String::new(), false));
    assert_eq!(b.push("x"), ("abcde".to_owned(), false));
    assert_eq!(b.finish(), ("x".to_owned(), false));
    assert_eq!(b.push("y"), ("y".to_owned(), false));
    // A stop found while a longer one that starts before it may complete
    // is held with all from that start; the next text decides.
    let mut b = StopBuffer::new(&s(&["bc", "abcd"]));
    assert_eq!(b.push("xabc"), ("x".to_owned(), false));
    assert_eq!(b.push("d"), (String::new(), true));
    let mut b = StopBuffer::new(&s(&["bc", "abcd"]));
    assert_eq!(b.push("xabc"), ("x".to_owned(), false));
    assert_eq!(b.push("e"), ("a".to_owned(), true));
    // ...or the answer's end does: the one found ends it.
    let mut b = StopBuffer::new(&s(&["bc", "abcd"]));
    assert_eq!(b.push("xabc"), ("x".to_owned(), false));
    assert_eq!(b.finish(), ("a".to_owned(), true));
    // Characters split across tokens: only whole characters go out.
    let mut b = StopBuffer::new(&s(&["日本語"]));
    assert_eq!(b.push("言葉は日"), ("言葉は".to_owned(), false));
    assert_eq!(b.push("本"), (String::new(), false));
    assert_eq!(b.push("人"), ("日本人".to_owned(), false));
    assert_eq!(b.push("日本語です"), (String::new(), true));
    // No sequences: everything passes.
    let mut b = StopBuffer::new(&[]);
    assert!(b.is_empty());
    assert_eq!(b.push("STOP"), ("STOP".to_owned(), false));
}

/// Every way to cut `text` into chunks on its character boundaries: each a
/// list of the chunks, in order.
fn cuts(text: &str) -> Vec<Vec<&str>> {
    let bounds: Vec<usize> = text.char_indices().map(|(i, _)| i).skip(1).collect();
    (0..1_u32 << bounds.len())
        .map(|mask| {
            let mut out = Vec::new();
            let mut from = 0;
            for (j, &b) in bounds.iter().enumerate() {
                if mask & (1 << j) != 0 {
                    out.push(&text[from..b]);
                    from = b;
                }
            }
            out.push(&text[from..]);
            out
        })
        .collect()
}

/// `chunks` through a buffer over `stops` as an answer streams them, then its
/// end: all the text sent, and whether a stop sequence ended it.
fn streamed(stops: &[String], chunks: &[&str]) -> (String, bool) {
    let mut b = StopBuffer::new(stops);
    let mut out = String::new();
    for c in chunks {
        let (sent, hit) = b.push(c);
        out.push_str(&sent);
        if hit {
            return (out, true);
        }
    }
    let (held, hit) = b.finish();
    out.push_str(&held);
    (out, hit)
}

/// What the stops do to the whole `text` at once: cut before the earliest
/// start of any of them.
fn whole_text(stops: &[String], text: &str) -> (String, bool) {
    let start = stops
        .iter()
        .filter(|s| !s.is_empty())
        .filter_map(|s| text.find(s.as_str()))
        .min();
    match start {
        Some(i) => (text[..i].to_owned(), true),
        None => (text.to_owned(), false),
    }
}

#[test]
fn overlapping_stops_end_the_answer_alike_however_it_is_cut() {
    let s = |v: &[&str]| v.iter().map(|x| (*x).to_owned()).collect::<Vec<_>>();
    let both = s(&["bc", "abcd"]);
    for (text, want) in [
        // "abcd" starts first: it wins though "bc" completes first.
        ("xabcd", ("x", true)),
        // "abcd" fails on the "e": "bc" wins.
        ("xabce", ("xa", true)),
        // The answer ends inside "abcd": "bc" wins at the end.
        ("xabc", ("xa", true)),
        ("xab", ("xab", false)),
        ("xabcdbc", ("x", true)),
        ("bcabcd", ("", true)),
    ] {
        let all = cuts(text);
        assert_eq!(all.len(), 1 << (text.len() - 1));
        for chunks in all {
            assert_eq!(
                streamed(&both, &chunks),
                (want.0.to_owned(), want.1),
                "{text:?} as {chunks:?}"
            );
        }
        assert_eq!(whole_text(&both, text), (want.0.to_owned(), want.1));
    }
    // The order the stops are named in is no matter.
    let flipped = s(&["abcd", "bc"]);
    for chunks in cuts("xabce") {
        assert_eq!(streamed(&flipped, &chunks), ("xa".to_owned(), true));
    }
    // Characters of several bytes, cut only between characters.
    let wide = s(&["éß", "aéßd"]);
    for (text, want) in [
        ("xaéßd", ("x", true)),
        ("xaéße", ("xa", true)),
        ("xaéß", ("xa", true)),
    ] {
        for chunks in cuts(text) {
            assert_eq!(
                streamed(&wide, &chunks),
                (want.0.to_owned(), want.1),
                "{text:?} as {chunks:?}"
            );
        }
    }
}

#[test]
fn any_stops_end_any_text_as_the_whole_text_would() {
    // Short texts over a small alphabet, two to four stops each (overlaps,
    // prefixes of each other and of themselves abound), every cut of each.
    let mut z = 0x5eed_u64;
    let mut next = |n: u64| {
        z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut x = z;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((x ^ (x >> 31)) % n) as usize
    };
    let alphabet = ['a', 'b', 'c', 'é'];
    let word = |len: usize, next: &mut dyn FnMut(u64) -> usize| -> String {
        (0..len).map(|_| alphabet[next(4)]).collect()
    };
    for _ in 0..400 {
        let n_stops = 2 + next(3);
        let stops: Vec<String> = (0..n_stops)
            .map(|_| {
                let len = 1 + next(4);
                word(len, &mut next)
            })
            .collect();
        let len = next(8);
        let text = word(len, &mut next);
        let want = whole_text(&stops, &text);
        for chunks in cuts(&text) {
            assert_eq!(
                streamed(&stops, &chunks),
                want,
                "stops {stops:?}, {text:?} as {chunks:?}"
            );
        }
    }
}

/// A chat request after `HELLO` with these extra fields: the content deltas,
/// the reasoning and the finish reason (streamed), and the whole object's
/// content and finish reason.
fn hello(addr: SocketAddr, extra: &str) -> (Vec<String>, String, String, String, String) {
    let r = fetch(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(&chat(&format!(r#","stream":true{extra}"#))),
    )
    .unwrap();
    assert_eq!(r.status, 200, "{}", r.head);
    let events = chat_events(&r.body);
    let r = fetch(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(&chat(&format!(r#","stream":false{extra}"#))),
    )
    .unwrap();
    assert_eq!(r.status, 200, "{}", r.head);
    let whole = go_json::parse(core::str::from_utf8(&r.body).unwrap()).unwrap();
    (
        deltas(&events),
        chat_joined(&events, "reasoning_content"),
        chat_finish(&events),
        at_str(&whole, &["choices", "0", "message", "content"])
            .unwrap()
            .to_owned(),
        at_str(&whole, &["choices", "0", "finish_reason"])
            .unwrap()
            .to_owned(),
    )
}

#[test]
fn a_stop_sequence_ends_the_visible_answer_and_never_leaks() {
    let model = Script::new(PromptDialect::Qwen35, HELLO);
    with_server(model, |addr| {
        // One string: cut before it, across two tokens, nothing of it sent;
        // the thinking's own "STOP" is no stop.
        let (d, reasoning, finish, whole, whole_finish) = hello(addr, r#","stop":"STOP""#);
        assert_eq!(d.concat(), "\n\nHello world ");
        assert!(d.iter().all(|x| !x.contains('S')), "{d:?}");
        assert_eq!(reasoning, "I will STOP thinking.\n");
        assert_eq!(
            (finish.as_str(), whole.as_str()),
            ("stop", "\n\nHello world ")
        );
        assert_eq!(whole_finish, "stop");

        // Four sequences: the one that starts first wins, though it began a
        // token earlier and completes last.
        let (d, _, finish, whole, _) = hello(addr, r#","stop":["zzz","OP and","ld STOP","more"]"#);
        assert_eq!(d.concat(), "\n\nHello wor");
        assert_eq!((finish.as_str(), whole.as_str()), ("stop", "\n\nHello wor"));

        // The ceiling's last token completes the stop: `stop`, not `length`.
        let (d, _, finish, whole, whole_finish) = hello(addr, r#","stop":"STOP","max_tokens":9"#);
        assert_eq!(d.concat(), "\n\nHello world ");
        assert_eq!((finish.as_str(), whole_finish.as_str()), ("stop", "stop"));
        assert_eq!(whole, "\n\nHello world ");
        // One token short: the held "ST" is sent at the ceiling, `length`.
        let (d, _, finish, whole, whole_finish) = hello(addr, r#","stop":"STOP","max_tokens":8"#);
        assert_eq!(d.concat(), "\n\nHello world ST");
        assert_eq!(
            (finish.as_str(), whole_finish.as_str()),
            ("length", "length")
        );
        assert_eq!(whole, "\n\nHello world ST");

        // A prefix held at the end token is sent whole.
        let (d, _, finish, whole, _) = hello(addr, r#","stop":["text.!"]"#);
        assert_eq!(d.concat(), "\n\nHello world STOP and more text.");
        assert_eq!(d.last().map(String::as_str), Some("text."));
        assert_eq!(
            (finish.as_str(), whole.as_str()),
            ("stop", d.concat().as_str())
        );

        // Without stops the stream is as before.
        let (d, _, finish, _, _) = hello(addr, "");
        assert_eq!(d.concat(), "\n\nHello world STOP and more text.");
        assert_eq!(finish, "stop");
    });
}

#[test]
fn a_stop_sequence_completes_a_responses_stream() {
    let model = Script::new(PromptDialect::Qwen35, HELLO);
    with_server(model, |addr| {
        let ask = r#"[{"role":"user","content":"Hi"}]"#;
        // The Bonsai dialect's parser holds the last 14 bytes of the answer
        // while they may begin a marker, so the stop completing in token 9 is
        // seen when token 10 releases it: 10 tokens were generated.
        for (stop, max, text, last, tokens) in [
            (
                r#""STOP""#,
                512,
                "\n\nHello world ",
                "response.completed",
                10,
            ),
            (r#""STOP""#, 9, "\n\nHello world ", "response.completed", 9),
            (
                r#""STOP""#,
                8,
                "\n\nHello world ST",
                "response.incomplete",
                8,
            ),
            (
                r#"["nothing"]"#,
                512,
                "\n\nHello world STOP and more text.",
                "response.completed",
                11,
            ),
        ] {
            let b = format!(
                r#"{{"model":"{ALIAS}","stream":true,"store":false,"max_output_tokens":{max},"stop":{stop},"input":{ask}}}"#
            );
            let extra = format!("stop {stop}, max {max}");
            let r = fetch(addr, "POST", "/v1/responses", Some(&b)).unwrap();
            assert_eq!(r.status, 200, "{}", r.head);
            let j = check_stream(&r.body, &[])
                .unwrap_or_else(|e| panic!("{e}: {}", String::from_utf8_lossy(&r.body)));
            assert_eq!(
                j.joined("response.output_text.delta", "delta"),
                text,
                "{extra}"
            );
            assert_eq!(
                j.joined("response.reasoning_summary_text.delta", "delta"),
                "I will STOP thinking.\n"
            );
            assert_eq!(j.events.last().unwrap().0, last, "{extra}");
            assert_eq!(j.usage_number(&["output_tokens"]), Some(tokens), "{extra}");
        }
    });
}

#[test]
fn a_held_prefix_is_sent_before_a_call() {
    let pieces = [
        "Look it up.",
        "</think>",
        "Calling ",
        "too",
        "<tool_call>\n<function=get_temp>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>",
    ];
    let model = Script::new(PromptDialect::Qwen35, &pieces);
    with_server(model, |addr| {
        let b = chat(&format!(r#",{CHAT_TOOLS},"stream":false,"stop":["tool!"]"#));
        let r = fetch(addr, "POST", "/v1/chat/completions", Some(&b)).unwrap();
        assert_eq!(r.status, 200, "{}", r.head);
        let whole = go_json::parse(core::str::from_utf8(&r.body).unwrap()).unwrap();
        assert_eq!(
            at_str(&whole, &["choices", "0", "message", "content"]),
            Some("Calling too")
        );
        assert_eq!(
            at_str(&whole, &["choices", "0", "finish_reason"]),
            Some("tool_calls")
        );
        assert_eq!(
            at_str(
                &whole,
                &[
                    "choices",
                    "0",
                    "message",
                    "tool_calls",
                    "0",
                    "function",
                    "name"
                ]
            ),
            Some("get_temp")
        );
    });
}

#[test]
fn a_stop_sequence_cuts_the_inkling_answer_not_its_thought() {
    let pieces = [
        INKLING_MODEL,
        INKLING_THOUGHT,
        "Plan: say hi, then STOP.",
        INKLING_END,
        INKLING_MODEL,
        INKLING_TEXT,
        "Hi ",
        "there ST",
        "OP now",
        INKLING_END,
    ];
    let model = Script::new(PromptDialect::Inkling2, &pieces);
    with_server(model, |addr| {
        let (d, reasoning, finish, whole, whole_finish) = hello(addr, r#","stop":["STOP"]"#);
        assert_eq!(d.concat(), "Hi there ");
        assert!(d.iter().all(|x| !x.contains('S')), "{d:?}");
        assert_eq!(reasoning, "Plan: say hi, then STOP.");
        assert_eq!((finish.as_str(), whole.as_str()), ("stop", "Hi there "));
        assert_eq!(whole_finish, "stop");
        let ask = r#"[{"role":"user","content":"Hi"}]"#;
        let r = fetch(
            addr,
            "POST",
            "/v1/responses",
            Some(&body(r#","stop":"STOP""#, ask)),
        )
        .unwrap();
        let j = check_stream(&r.body, &[]).unwrap();
        assert_eq!(j.joined("response.output_text.delta", "delta"), "Hi there ");
        assert_eq!(j.events.last().unwrap().0, "response.completed");
    });
}

/// The call's name in a whole chat answer.
fn call_name(whole: &Json) -> Option<&str> {
    at_str(
        whole,
        &[
            "choices",
            "0",
            "message",
            "tool_calls",
            "0",
            "function",
            "name",
        ],
    )
}

#[test]
fn a_stop_after_a_call_never_suppresses_it() {
    let call = "<tool_call>\n<function=get_temp>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>";
    // The text after the call runs past what the parser holds back (16
    // bytes), so it is let through in the call's own chunk.
    let after = "STOP and then a good deal more text after it";
    let joined = format!("{call}{after}");
    let tail = format!("{call}ST");
    let token_cuts: [Vec<&str>; 3] = [
        // The call and the stop after it in one chunk.
        vec!["Look it up.", "</think>", joined.as_str()],
        // The stop's first bytes with the call, its rest in the next token.
        vec!["Look it up.", "</think>", tail.as_str(), &after[2..]],
        // Each in a token of its own.
        vec!["Look it up.", "</think>", call, "STOP", &after[4..]],
    ];
    for pieces in token_cuts {
        let model = Script::bytes(
            PromptDialect::Qwen35,
            pieces.iter().map(|p| p.as_bytes().to_vec()).collect(),
        );
        with_server(model, |addr| {
            let b = chat(&format!(r#",{CHAT_TOOLS},"stream":false,"stop":["STOP"]"#));
            let r = fetch(addr, "POST", "/v1/chat/completions", Some(&b)).unwrap();
            assert_eq!(r.status, 200, "{}", r.head);
            let whole = go_json::parse(core::str::from_utf8(&r.body).unwrap()).unwrap();
            assert_eq!(call_name(&whole), Some("get_temp"), "{pieces:?}");
            assert_eq!(
                at_str(&whole, &["choices", "0", "finish_reason"]),
                Some("tool_calls"),
                "{pieces:?}"
            );
            let content = at_str(&whole, &["choices", "0", "message", "content"]);
            assert!(
                content.is_none_or(|c| !c.contains("STOP") && !c.contains("more")),
                "{pieces:?}: {content:?}"
            );
            // Streamed too: the call's events, no text after it.
            let b = chat(&format!(r#",{CHAT_TOOLS},"stream":true,"stop":["STOP"]"#));
            let r = fetch(addr, "POST", "/v1/chat/completions", Some(&b)).unwrap();
            assert_eq!(r.status, 200, "{}", r.head);
            let events = chat_events(&r.body);
            assert_eq!(chat_finish(&events), "tool_calls", "{pieces:?}");
            assert_eq!(deltas(&events).concat(), "", "{pieces:?}");
        });
    }
}

#[test]
fn a_stop_before_a_call_ends_the_answer_there() {
    // The answer met the stop before it wrote the call: it ends there, as it
    // would had the call never been written.
    let pieces = [
        "Look it up.",
        "</think>",
        "Calling STOP now",
        "<tool_call>\n<function=get_temp>\n<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>",
    ];
    let model = Script::new(PromptDialect::Qwen35, &pieces);
    with_server(model, |addr| {
        let b = chat(&format!(r#",{CHAT_TOOLS},"stream":false,"stop":["STOP"]"#));
        let r = fetch(addr, "POST", "/v1/chat/completions", Some(&b)).unwrap();
        assert_eq!(r.status, 200, "{}", r.head);
        let whole = go_json::parse(core::str::from_utf8(&r.body).unwrap()).unwrap();
        assert_eq!(
            at_str(&whole, &["choices", "0", "message", "content"]),
            Some("Calling ")
        );
        assert_eq!(
            at_str(&whole, &["choices", "0", "finish_reason"]),
            Some("stop")
        );
        assert_eq!(call_name(&whole), None);
    });
}

#[test]
fn a_character_split_across_tokens_meets_a_stop_whole() {
    // `é` as Bonsai's byte-level tokens write it: `0xC3` and `0xA9` apart.
    let tok = crate::gdn::bonsai_tok::BonsaiTokenizer::from_tokens(&[
        "Ċ", "Caf", "Ã", "©", "Ġau", "Ġlait",
    ]);
    let mut pieces: Vec<Vec<u8>> = ["Brief.", "</think>"]
        .iter()
        .map(|p| p.as_bytes().to_vec())
        .collect();
    pieces.extend((0..6).map(|id| tok.decode_bytes(&[id])));
    assert_eq!(pieces[4], [0xC3]);
    assert_eq!(pieces[5], [0xA9]);
    let model = Script::bytes(PromptDialect::Qwen35, pieces);
    with_server(model, |addr| {
        let (d, reasoning, finish, whole, whole_finish) = hello(addr, "");
        assert_eq!(d.concat(), "\nCafé au lait");
        assert!(d.iter().all(|x| !x.contains('\u{FFFD}')), "{d:?}");
        assert_eq!(reasoning, "Brief.");
        assert_eq!(
            (finish.as_str(), whole.as_str()),
            ("stop", "\nCafé au lait")
        );
        assert_eq!(whole_finish, "stop");
        let (d, _, finish, whole, whole_finish) = hello(addr, r#","stop":"é""#);
        assert_eq!(d.concat(), "\nCaf");
        assert_eq!((finish.as_str(), whole.as_str()), ("stop", "\nCaf"));
        assert_eq!(whole_finish, "stop");
        let (d, _, _, whole, _) = hello(addr, r#","stop":["\u00e9 au"]"#);
        assert_eq!((d.concat().as_str(), whole.as_str()), ("\nCaf", "\nCaf"));
    });
}

#[test]
fn trailing_incomplete_utf8_at_output_limit_flushes_replacement_and_matches_stop() {
    // At max_tokens = 3, the final token emits only the leading 0xC3 byte of `é`.
    let pieces: Vec<Vec<u8>> = vec![
        b"</think>".to_vec(),
        b"Caf".to_vec(),
        vec![0xC3],
        vec![0xA9],
    ];
    let model = Script::bytes(PromptDialect::Qwen35, pieces);
    with_server(model, |addr| {
        // Without stop: trailing incomplete byte flushes U+FFFD rather than dropping.
        let body = chat(r#","stream":false,"max_tokens":3"#);
        let r = fetch(addr, "POST", "/v1/chat/completions", Some(&body)).unwrap();
        assert_eq!(r.status, 200, "{}", r.head);
        let whole = go_json::parse(core::str::from_utf8(&r.body).unwrap()).unwrap();
        assert_eq!(
            at_str(&whole, &["choices", "0", "message", "content"]),
            Some("Caf\u{FFFD}")
        );
        assert_eq!(
            at_str(&whole, &["choices", "0", "finish_reason"]),
            Some("length")
        );

        // With stop: "\uFFFD", the flushed replacement character matches and ends as "stop".
        let body_stop = chat(r#","stream":false,"max_tokens":3,"stop":["\ufffd"]"#);
        let r2 = fetch(addr, "POST", "/v1/chat/completions", Some(&body_stop)).unwrap();
        assert_eq!(r2.status, 200, "{}", r2.head);
        let whole2 = go_json::parse(core::str::from_utf8(&r2.body).unwrap()).unwrap();
        assert_eq!(
            at_str(&whole2, &["choices", "0", "message", "content"]),
            Some("Caf")
        );
        assert_eq!(
            at_str(&whole2, &["choices", "0", "finish_reason"]),
            Some("stop")
        );
    });
}
