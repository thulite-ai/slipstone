//! `slipstone repack`: turn the published Inkling 2 Mini NVFP4/MXFP8
//! checkpoint into the checkpoint directory slipstone's engines load
//! ([`slipstone_engine::inkling2::repack`]): every routed-expert bank decoded
//! to `f32` a bank at a time and requantized to `q3_g128` or `q2_g128` (w13
//! written gate rows first), the head to `q8_0` over the unpadded
//! vocabulary, everything else copied verbatim, plus `slipstone_manifest.json`
//! naming the files, each layer's precision and the measured
//! requantization error.
//!
//! The source is an Ollama store (`--src <store>`, with `--manifest` for a
//! tag other than the default) or a Hugging Face download (`--hf <dir>`:
//! `config.json`, the tokenizer files and the `.safetensors` shards).
//! `--upgrade-from <checkpoint>` instead requantizes an existing
//! checkpoint's attention (`--attn-quant q8`, 8.5 bits a weight instead of
//! 16) and copies everything else. Exit 0 done, 1 failed, 2 refused. No
//! GPU is used.
//!
//! `--out` must not exist. Everything, the manifest included, is written
//! into a hidden sibling directory ([`Staging`]) that is renamed onto
//! `--out` only when the whole checkpoint is written; a failed run removes
//! it. Inputs must be regular files, not symbolic links.
//!
//! # The manifest
//!
//! `slipstone_manifest.json` is a record for people: the engines never read
//! it. Version 2 (this one) names the source by its last path component
//! only, so a checkpoint copied to another machine carries no local paths.
//! Checkpoints from before version 2 call it `blackwell_manifest.json`;
//! they load unchanged, and `--upgrade-from` keeps either beside the new
//! one as `source_manifest.json`.
#![forbid(unsafe_code)]
#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    clippy::cast_precision_loss,
    reason = "a command-line tool: it prints its progress and report"
)]

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use slipstone_engine::inkling2::repack::{
    AttnQuant, MoeScheme, RepackReport, RepackShape, SourceStore, Staging, read_json_file,
    repack_checkpoint, upgrade_checkpoint,
};
use slipstone_text::go_json::{Json, parse};

/// The published model's manifest within its store.
const DEFAULT_MANIFEST: &str = "manifests/registry.ollama.ai/library/inkling-2-mini/26b-a5b-nvfp4";

fn field<'a>(m: &'a [(String, Json)], key: &str) -> Option<&'a Json> {
    m.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v)
}

fn usize_field(m: &[(String, Json)], key: &str) -> Result<usize, String> {
    match field(m, key) {
        Some(Json::Number(n)) => n.parse().map_err(|_| format!("config: {key} = {n}")),
        _ => Err(format!("config: no {key}")),
    }
}

fn shape_of(config: &[u8]) -> Result<RepackShape, String> {
    let text = std::str::from_utf8(config).map_err(|_| "config.json: not UTF-8".to_owned())?;
    let json = parse(text).map_err(|e| format!("config.json: {}", e.0))?;
    let Json::Object(top) = &json else {
        return Err("config.json: not an object".to_owned());
    };
    let Some(Json::Object(t)) = field(top, "text_config") else {
        return Err("config.json: no text_config".to_owned());
    };
    let Some(Json::Object(l)) = field(t, "loop_config") else {
        return Err("config.json: no loop_config".to_owned());
    };
    Ok(RepackShape {
        hidden: usize_field(t, "hidden_size")?,
        layers: usize_field(t, "num_hidden_layers")?,
        experts: usize_field(t, "n_routed_experts")?,
        ffn: usize_field(t, "intermediate_size")?,
        loop_start: usize_field(l, "core_start")?,
        loop_end: usize_field(l, "core_end")?,
        unpadded_vocab: usize_field(t, "unpadded_vocab_size")?,
    })
}

/// The manifest's version.
const MANIFEST_VERSION: u32 = 2;

/// The manifest's file name, and the name checkpoints before version 2
/// gave it.
const MANIFEST: &str = "slipstone_manifest.json";
const MANIFEST_V1: &str = "blackwell_manifest.json";

/// Where the checkpoint comes from.
#[derive(Debug, PartialEq, Eq)]
enum Source {
    Ollama(PathBuf),
    HuggingFace(PathBuf),
}

struct Args {
    src: Option<Source>,
    upgrade_from: Option<PathBuf>,
    out: PathBuf,
    manifest: PathBuf,
    scheme: MoeScheme,
    attn: AttnQuant,
    threads: usize,
}

/// `s` as a JSON string (quotes, backslashes and control characters
/// escaped).
fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len().saturating_add(2));
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if u32::from(c) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", u32::from(c));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn parse_args(argv: &[String]) -> Result<Args, String> {
    let mut it = argv.iter().cloned();
    let (mut src, mut out, mut manifest) = (None, None, PathBuf::from(DEFAULT_MANIFEST));
    let mut sources = 0_u32;
    let mut upgrade_from = None;
    let mut attn = None;
    let mut scheme = MoeScheme::from_name("q3").ok_or("no q3 scheme")?;
    let mut threads = std::thread::available_parallelism().map_or(4, std::num::NonZero::get);
    while let Some(a) = it.next() {
        let mut v = || it.next().ok_or_else(|| format!("{a} needs a value"));
        match a.as_str() {
            "--src" | "--ollama" => {
                src = Some(Source::Ollama(PathBuf::from(v()?)));
                sources = sources.saturating_add(1);
            }
            "--hf" => {
                src = Some(Source::HuggingFace(PathBuf::from(v()?)));
                sources = sources.saturating_add(1);
            }
            "--out" => out = Some(PathBuf::from(v()?)),
            "--manifest" => manifest = PathBuf::from(v()?),
            "--upgrade-from" => {
                upgrade_from = Some(PathBuf::from(v()?));
                sources = sources.saturating_add(1);
            }
            "--attn-quant" => {
                let n = v()?;
                attn = Some(AttnQuant::from_name(&n).ok_or_else(|| format!("--attn-quant {n}"))?);
            }
            "--moe-scheme" => {
                let n = v()?;
                scheme = MoeScheme::from_name(&n).ok_or_else(|| format!("--moe-scheme {n}"))?;
            }
            "--threads" => {
                threads = v()?
                    .parse()
                    .ok()
                    .filter(|t| *t > 0)
                    .ok_or("--threads: a positive number")?;
            }
            _ => return Err(format!("unknown argument {a}")),
        }
    }
    if sources != 1 {
        return Err("exactly one of --src, --hf and --upgrade-from".to_owned());
    }
    // Both Metal 4 and CUDA Inkling engines load q8_0 attention projections
    // cleanly (and Metal 4 requires q8_0), so default to q8 unless told bf16.
    let attn = attn.unwrap_or(AttnQuant::Q8);
    Ok(Args {
        src,
        upgrade_from,
        out: out.ok_or("--out is required")?,
        manifest,
        scheme,
        attn,
        threads,
    })
}

/// Create `path` with `bytes`, refusing anything already there.
fn write_new(path: &Path, bytes: &[u8]) -> Result<(), String> {
    use std::io::Write as _;
    let name = path
        .file_name()
        .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .and_then(|mut f| f.write_all(bytes))
        .map_err(|e| format!("{name}: {e}"))
}

/// The upgrade's half: an existing checkpoint's attention requantized.
fn upgrade(a: &Args, from: &Path) -> Result<String, String> {
    let started = Instant::now();
    let config =
        read_json_file(&from.join("config.json"), "config.json").map_err(|e| e.to_string())?;
    let shape = shape_of(&config)?;
    // The source's manifest (its expert banks' measured errors) kept beside.
    let old = [MANIFEST, MANIFEST_V1]
        .iter()
        .map(|n| from.join(n))
        .find(|p| std::fs::symlink_metadata(p).is_ok())
        .ok_or(format!(
            "{}: no {MANIFEST} or {MANIFEST_V1}",
            from.display()
        ))?;
    let old_bytes = read_json_file(&old, "source manifest").map_err(|e| e.to_string())?;
    let staging = Staging::new(&a.out).map_err(|e| e.to_string())?;
    let mut progress = |f: &str| {
        eprintln!("[{:7.1} s] wrote {f}", started.elapsed().as_secs_f64());
    };
    let report = upgrade_checkpoint(from, staging.path(), shape.layers, a.attn, &mut progress)
        .map_err(|e| e.to_string())?;
    write_new(&staging.path().join("source_manifest.json"), &old_bytes)?;
    let kept = old_bytes.len();
    let seconds = started.elapsed().as_secs_f64();
    let mut j = String::new();
    let _ = write!(
        j,
        "{{\n  \"slipstone_checkpoint\": {MANIFEST_VERSION},\n  \"upgraded_from\": {},\n  \"source_manifest\": {{\"name\": \"source_manifest.json\", \"bytes\": {kept}}},\n  \"attn_quant\": {},\n  \"upgrade_seconds\": {seconds:.1},\n",
        json_str(&last_component(from)),
        json_str(a.attn.name()),
    );
    manifest_tail(&mut j, &report);
    write_new(&staging.path().join(MANIFEST), j.as_bytes())?;
    staging.publish().map_err(|e| e.to_string())?;
    Ok(j)
}

fn run(a: &Args) -> Result<String, String> {
    if let Some(from) = &a.upgrade_from {
        return upgrade(a, from);
    }
    let started = Instant::now();
    let (src, kind, src_dir) = match a.src.as_ref().ok_or("--src or --hf is required")? {
        Source::Ollama(dir) => (SourceStore::open(dir, &a.manifest), "ollama", dir),
        Source::HuggingFace(dir) => (SourceStore::open_hf(dir), "huggingface", dir),
    };
    let src = src.map_err(|e| e.to_string())?;
    let shape = shape_of(&src.file("config.json").map_err(|e| e.to_string())?)?;
    let staging = Staging::new(&a.out).map_err(|e| e.to_string())?;
    let mut progress = |f: &str| {
        eprintln!("[{:7.1} s] wrote {f}", started.elapsed().as_secs_f64());
    };
    let report = repack_checkpoint(
        &src,
        staging.path(),
        shape,
        (a.scheme, a.attn),
        a.threads,
        &mut progress,
    )
    .map_err(|e| e.to_string())?;
    let seconds = started.elapsed().as_secs_f64();
    let mut j = String::new();
    let _ = write!(
        j,
        "{{\n  \"slipstone_checkpoint\": {MANIFEST_VERSION},\n  \"source\": {{\"kind\": \"{kind}\", \"name\": {}}},\n  \"moe_scheme\": {},\n  \"attn_quant\": {},\n  \"threads\": {},\n  \"repack_seconds\": {seconds:.1},\n",
        json_str(&last_component(src_dir)),
        json_str(a.scheme.name()),
        json_str(a.attn.name()),
        a.threads
    );
    manifest_tail(&mut j, &report);
    write_new(&staging.path().join(MANIFEST), j.as_bytes())?;
    staging.publish().map_err(|e| e.to_string())?;
    Ok(j)
}

/// A path's last component (the directory's own name), for the manifest:
/// never the path itself.
fn last_component(p: &Path) -> String {
    p.canonicalize()
        .ok()
        .as_deref()
        .and_then(Path::file_name)
        .or_else(|| p.file_name())
        .map_or_else(|| "source".to_owned(), |n| n.to_string_lossy().into_owned())
}

/// The manifest's byte totals, layers, files and attention errors.
fn manifest_tail(j: &mut String, report: &RepackReport) {
    let total: u64 = report.files.iter().map(|f| f.1).sum();
    let gib = |b: u64| b as f64 / f64::from(1_u32 << 30);
    let _ = write!(
        *j,
        "  \"bytes\": {{\"total\": {total}, \"experts\": {}, \"shared_layers\": {}, \"head_q8\": {}, \"embed_host\": {}, \"global_small\": {}}},\n  \"gib\": {{\"total\": {:.3}, \"experts\": {:.3}, \"shared_layers\": {:.3}, \"head_q8\": {:.3}, \"embed_host\": {:.3}}},\n",
        report.expert_bytes,
        report.shared_bytes,
        report.head_bytes,
        report.embed_bytes,
        report.global_small_bytes,
        gib(total),
        gib(report.expert_bytes),
        gib(report.shared_bytes),
        gib(report.head_bytes),
        gib(report.embed_bytes),
    );
    j.push_str("  \"layers\": [\n");
    for (i, l) in report.layers.iter().enumerate() {
        let _ = writeln!(
            *j,
            "    {{\"layer\": {}, \"w13\": {{\"source\": \"{}\", \"bits\": \"{}\", \"rel_mse\": {:.6e}}}, \"w2\": {{\"source\": \"{}\", \"bits\": \"{}\", \"rel_mse\": {:.6e}}}, \"max_abs_decoded\": {}, \"max_amax\": {}}}{}",
            l.0,
            l.1,
            l.2,
            l.3,
            l.4,
            l.5,
            l.6,
            l.7,
            l.8,
            if i < report.layers.len().saturating_sub(1) {
                ","
            } else {
                ""
            }
        );
    }
    j.push_str("  ],\n  \"files\": [\n");
    for (i, (name, bytes)) in report.files.iter().enumerate() {
        let _ = writeln!(
            *j,
            "    {{\"name\": {}, \"bytes\": {bytes}}}{}",
            json_str(name),
            if i < report.files.len().saturating_sub(1) {
                ","
            } else {
                ""
            }
        );
    }
    j.push_str("  ],\n  \"attention_q8\": [\n");
    for (i, (name, rel)) in report.attention.iter().enumerate() {
        let _ = writeln!(
            *j,
            "    {{\"name\": {}, \"rel_mse\": {rel:.6e}}}{}",
            json_str(name),
            if i < report.attention.len().saturating_sub(1) {
                ","
            } else {
                ""
            }
        );
    }
    j.push_str("  ]\n}\n");
}

/// The repacker: `argv` are its own arguments (no program name).
pub(crate) fn main(argv: &[String]) -> ExitCode {
    let opts = match parse_args(argv) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("slipstone repack: {e}");
            return ExitCode::from(2);
        }
    };
    match run(&opts) {
        Ok(j) => {
            print!("{j}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("slipstone repack: {e}");
            ExitCode::from(1)
        }
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::integer_division,
    reason = "test fixtures over small constant shapes"
)]
mod tests {
    use std::path::{Path, PathBuf};

    use slipstone_engine::inkling2::SafeDtype;
    use slipstone_engine::inkling2::repack::{INDEX_BYTES_MAX, TensorOut, write_safetensors};

    use super::{MANIFEST, Source, last_component, parse_args, run};

    /// Bytes from a seeded xorshift32 stream, each mapped by `pick`.
    fn bytes_of(seed: u32, n: usize, pick: impl Fn(u8) -> u8) -> Vec<u8> {
        let mut state = seed.max(1);
        (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                pick((state >> 11) as u8)
            })
            .collect()
    }

    /// `n` small BF16 values.
    fn bf16s(seed: u32, n: usize) -> Vec<u8> {
        bytes_of(seed, n, |b| b)
            .into_iter()
            .flat_map(|b| {
                let v = (f32::from(b) - 127.5) / 512.0;
                ((v.to_bits() >> 16) as u16).to_le_bytes()
            })
            .collect()
    }

    fn tensor(name: &str, dtype: SafeDtype, shape: &[usize], data: Vec<u8>) -> TensorOut {
        TensorOut {
            name: name.to_owned(),
            dtype,
            shape: shape.to_vec(),
            data,
        }
    }

    /// A whole Hugging Face download of a tiny Inkling 2 Mini (two layers,
    /// hidden 256, two experts of 128): layer 0's banks NVFP4, layer 1's
    /// MXFP8, the codes as the release spells them (`release`: `U8` and
    /// `F8_E4M3`, the last dimension four times the words) or as the store
    /// does (`words`: `U32`), plus a vision tensor the repack passes over.
    /// `break_layer_1` gives layer 1's w2 codes a width no layout has.
    fn download(dir: &Path, layout: &str, break_layer_1: bool) {
        let (e, h, f, vocab) = (2_usize, 256_usize, 128_usize, 10_usize);
        std::fs::create_dir_all(dir).unwrap();
        let mut t = vec![
            tensor(
                "model.llm.embed.weight",
                SafeDtype::BF16,
                &[vocab, h],
                bf16s(1, vocab * h),
            ),
            tensor(
                "model.llm.unembed.weight",
                SafeDtype::BF16,
                &[vocab, h],
                bf16s(2, vocab * h),
            ),
            tensor(
                "model.llm.embed_norm.weight",
                SafeDtype::BF16,
                &[h],
                bf16s(3, h),
            ),
            tensor("model.llm.norm.weight", SafeDtype::BF16, &[h], bf16s(4, h)),
            tensor(
                "model.llm.attn_res.output_query",
                SafeDtype::F32,
                &[h],
                vec![0; 4 * h],
            ),
            tensor(
                "model.visual.proj_out.weight",
                SafeDtype::BF16,
                &[4, 8],
                bf16s(5, 32),
            ),
        ];
        for (layer, nvfp4) in [(0_usize, true), (1, false)] {
            let p = format!("model.llm.layers.{layer}.");
            t.push(tensor(
                &format!("{p}attn.wq_du.weight"),
                SafeDtype::BF16,
                &[128, h],
                bf16s(10 + layer as u32, 128 * h),
            ));
            t.push(tensor(
                &format!("{p}mlp.gate.weight"),
                SafeDtype::BF16,
                &[e, h],
                bf16s(20 + layer as u32, e * h),
            ));
            t.push(tensor(
                &format!("{p}mlp.gate.bias"),
                SafeDtype::F32,
                &[e],
                vec![0; 4 * e],
            ));
            for (stem, rows, k) in [("w13", 2 * f, h), ("w2", h, f)] {
                let name = format!("{p}mlp.experts.{stem}_weight");
                let seed = (layer * 10 + rows) as u32;
                let (per_word, per_scale) = if nvfp4 { (8, 16) } else { (4, 32) };
                let mut words = k / per_word;
                if break_layer_1 && layer == 1 && stem == "w2" {
                    words -= 1;
                }
                let codes = bytes_of(seed, e * rows * words * 4, |b| {
                    if !nvfp4 && b & 0x7f == 0x7f { 0x3e } else { b }
                });
                let (dtype, last) = match (layout, nvfp4) {
                    ("words", _) => (SafeDtype::U32, words),
                    (_, true) => (SafeDtype::U8, words * 4),
                    (_, false) => (SafeDtype::F8E4M3, words * 4),
                };
                t.push(tensor(&name, dtype, &[e, rows, last], codes));
                let scales = if nvfp4 {
                    bytes_of(seed + 1, e * rows * (k / per_scale), |b| 0x30 + (b & 0x0f))
                } else {
                    bytes_of(seed + 1, e * rows * (k / per_scale), |b| 120 + (b % 15))
                };
                let sd = if nvfp4 {
                    SafeDtype::F8E4M3
                } else {
                    SafeDtype::U8
                };
                t.push(tensor(
                    &format!("{name}_scale"),
                    sd,
                    &[e, rows, k / per_scale],
                    scales,
                ));
                if nvfp4 {
                    let amax = [2.5_f32, 3.75]
                        .iter()
                        .flat_map(|a| a.to_le_bytes())
                        .collect();
                    t.push(tensor(&format!("{name}_amax"), SafeDtype::F32, &[e], amax));
                    t.push(tensor(
                        &format!("{name}_outer_scale_denominator"),
                        SafeDtype::F32,
                        &[1],
                        2688.0_f32.to_le_bytes().to_vec(),
                    ));
                }
            }
        }
        let shard = "model-00001-of-00001.safetensors";
        let map: Vec<String> = t
            .iter()
            .map(|x| format!("\"{}\":\"{shard}\"", x.name))
            .collect();
        write_safetensors(
            &dir.join(shard),
            t,
            &[("format".to_owned(), "pt".to_owned())],
        )
        .unwrap();
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            format!("{{\"metadata\":{{}},\"weight_map\":{{{}}}}}", map.join(",")),
        )
        .unwrap();
        std::fs::write(
            dir.join("config.json"),
            format!(
                r#"{{"text_config":{{"hidden_size":{h},"num_hidden_layers":2,"n_routed_experts":{e},"intermediate_size":{f},"unpadded_vocab_size":8,"loop_config":{{"core_start":1,"core_end":2}}}}}}"#
            ),
        )
        .unwrap();
        for name in [
            "generation_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
        ] {
            std::fs::write(dir.join(name), format!("{{\"name\":\"{name}\"}}")).unwrap();
        }
    }

    fn repack(src: &Path, out: &Path) -> Result<String, String> {
        let a = parse_args(&args(&[
            "--hf",
            src.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
            "--threads",
            "2",
        ]))
        .unwrap();
        run(&a)
    }

    /// Every file in `dir`, sorted, with its bytes.
    fn files(dir: &Path) -> Vec<(String, Vec<u8>)> {
        let mut v: Vec<(String, Vec<u8>)> = std::fs::read_dir(dir)
            .unwrap()
            .map(|e| {
                let e = e.unwrap();
                (
                    e.file_name().to_string_lossy().into_owned(),
                    std::fs::read(e.path()).unwrap(),
                )
            })
            .collect();
        v.sort();
        v
    }

    /// Names in `dir` that a staging directory left behind.
    fn leftovers(dir: &Path) -> Vec<String> {
        std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|n| n.contains(".partial-"))
            .collect()
    }

    #[test]
    fn the_releases_byte_banks_repack_to_the_same_checkpoint_as_words() {
        let root = std::env::temp_dir().join(format!("slipstone-cli-hf-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        for layout in ["release", "words"] {
            download(&root.join(format!("dl-{layout}")), layout, false);
            repack(
                &root.join(format!("dl-{layout}")),
                &root.join(format!("ck-{layout}")),
            )
            .unwrap();
        }
        let (a, b) = (
            files(&root.join("ck-release")),
            files(&root.join("ck-words")),
        );
        let names: Vec<&str> = a.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(
            names,
            [
                "config.json",
                "generation_config.json",
                "globals.safetensors",
                "layer-00.safetensors",
                "layer-01.safetensors",
                "slipstone_manifest.json",
                "special_tokens_map.json",
                "tokenizer.json",
                "tokenizer_config.json",
            ]
        );
        assert_eq!(a.len(), b.len());
        for ((na, da), (nb, db)) in a.iter().zip(&b) {
            assert_eq!(na, nb);
            if na != MANIFEST {
                assert!(da == db, "{na} differs between the layouts");
            }
        }
        let manifest = String::from_utf8(a[5].1.clone()).unwrap();
        assert!(
            manifest.contains(r#""kind": "huggingface", "name": "dl-release""#),
            "{manifest}"
        );
        assert!(
            manifest.contains(r#""w13": {"source": "nvfp4""#),
            "{manifest}"
        );
        assert!(
            manifest.contains(r#""w13": {"source": "mxfp8""#),
            "{manifest}"
        );
        assert_eq!(leftovers(&root), Vec::<String>::new());
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn repack_refuses_links_and_leaves_nothing_behind_a_failure() {
        use std::os::unix::fs::symlink;
        let root = std::env::temp_dir().join(format!("slipstone-cli-links-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let good = root.join("dl");
        download(&good, "release", false);
        let refused = |src: &Path, out: &Path, want: &str| {
            let e = repack(src, out).unwrap_err();
            assert!(e.contains(want), "{want:?} not in {e:?}");
            assert!(
                std::fs::symlink_metadata(out).is_err(),
                "{} made",
                out.display()
            );
            assert_eq!(leftovers(&root), Vec::<String>::new());
        };

        // A symlinked shard, index or companion file is refused.
        for (name, case) in [
            ("model-00001-of-00001.safetensors", "shard"),
            ("model.safetensors.index.json", "index"),
            ("tokenizer.json", "companion"),
            ("config.json", "config"),
        ] {
            let dl = root.join(format!("dl-{case}"));
            download(&dl, "release", false);
            std::fs::remove_file(dl.join(name)).unwrap();
            symlink(good.join(name), dl.join(name)).unwrap();
            refused(&dl, &root.join(format!("ck-{case}")), "symbolic link");
        }

        // An existing --out, a directory or a link (even a dangling one),
        // is refused and left as it was.
        let taken = root.join("taken");
        std::fs::create_dir_all(&taken).unwrap();
        std::fs::write(taken.join("keep"), b"mine").unwrap();
        assert!(
            repack(&good, &taken)
                .unwrap_err()
                .contains("already exists")
        );
        assert_eq!(std::fs::read(taken.join("keep")).unwrap(), b"mine");
        let dangling = root.join("dangling");
        symlink(root.join("nowhere"), &dangling).unwrap();
        assert!(
            repack(&good, &dangling)
                .unwrap_err()
                .contains("already exists")
        );
        assert!(std::fs::symlink_metadata(root.join("nowhere")).is_err());
        let aimed = root.join("aimed");
        symlink(&taken, &aimed).unwrap();
        assert!(
            repack(&good, &aimed)
                .unwrap_err()
                .contains("already exists")
        );
        assert_eq!(files(&taken).len(), 1);

        // A failure after globals and layer 0 were written leaves no
        // directory, staged or final.
        let broken = root.join("dl-broken");
        download(&broken, "release", true);
        refused(
            &broken,
            &root.join("ck-broken"),
            "layers.1.mlp.experts.w2_weight",
        );

        // An index past its bound is refused before it is read.
        let huge = root.join("dl-huge");
        download(&huge, "release", false);
        std::fs::File::options()
            .write(true)
            .open(huge.join("model.safetensors.index.json"))
            .unwrap()
            .set_len(INDEX_BYTES_MAX + 1)
            .unwrap();
        refused(&huge, &root.join("ck-huge"), "past the bound");

        // The good download still repacks.
        repack(&good, &root.join("ck")).unwrap();
        assert!(root.join("ck/globals.safetensors").is_file());
        assert_eq!(leftovers(&root), Vec::<String>::new());
        std::fs::remove_dir_all(&root).unwrap();
    }

    fn args(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| (*s).to_owned()).collect()
    }

    #[test]
    fn one_source_and_an_output() {
        let a = parse_args(&args(&["--hf", "dl", "--out", "ck"])).unwrap();
        assert_eq!(a.src, Some(Source::HuggingFace(PathBuf::from("dl"))));
        let a = parse_args(&args(&["--ollama", "store", "--out", "ck"])).unwrap();
        assert_eq!(a.src, Some(Source::Ollama(PathBuf::from("store"))));
        let a = parse_args(&args(&["--upgrade-from", "old", "--out", "ck"])).unwrap();
        assert!(a.src.is_none() && a.upgrade_from.is_some());
        for bad in [
            &["--out", "ck"][..],
            &["--hf", "dl", "--src", "store", "--out", "ck"],
            &["--hf", "dl", "--upgrade-from", "old", "--out", "ck"],
            &["--hf", "dl"],
            &["--hf"],
            &["--hf", "dl", "--out", "ck", "--threads", "0"],
        ] {
            assert!(parse_args(&args(bad)).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn the_manifest_names_no_path() {
        assert_eq!(
            last_component(Path::new("/nowhere/models/inkling-dl")),
            "inkling-dl"
        );
        assert_eq!(last_component(Path::new("inkling-dl/")), "inkling-dl");
        assert_eq!(last_component(Path::new("/")), "source");
    }
}
