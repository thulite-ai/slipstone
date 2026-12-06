//! The MSL text checked on any host: every entry is declared once as a
//! `kernel void`, nothing else is, and every parameter struct's length in
//! words (its fields, arrays counted whole) equals its builder's in
//! [`super::params`]; the same for the `dspark` drafter's kernels (its
//! GEMVs declared by one macro line each), whose structs' builders, in
//! the macOS-only `dspark` module, are checked in its device tests; and
//! the same for the vision tower's (`msl_vision`, its products one macro
//! line each).
#![forbid(unsafe_code)]
#![allow(
    clippy::indexing_slicing,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::arithmetic_side_effects,
    reason = "tests over one fixed text"
)]

use super::msl::{ENTRIES, MPP_ENTRIES, MPP_SOURCE, SOURCE};
use super::msl_dflash2::{
    DFLASH2_ENTRIES, DFLASH2_MPP_ENTRIES, DFLASH2_MPP_SOURCE, DFLASH2_SOURCE,
};
use super::msl_dspark::{DSPARK_ENTRIES, DSPARK_SOURCE};
use super::msl_vision::{VISION_ENTRIES, VISION_SOURCE};
use super::params as p;

/// The words of MSL struct `name`: each `uint` or `float` field one, an
/// array `x[n]` n, a nested struct's array its words times n.
fn struct_words(name: &str) -> usize {
    struct_words_in(SOURCE, name)
}

/// [`struct_words`] in the text `src`.
pub(super) fn struct_words_in(src: &str, name: &str) -> usize {
    let head = format!("struct {name} {{");
    let start = src
        .find(&head)
        .unwrap_or_else(|| panic!("no struct {name}"));
    let body = &src[start + head.len()..];
    let body = &body[..body.find("};").unwrap()];
    body.split(';')
        .map(str::trim)
        .filter(|f| !f.is_empty())
        .flat_map(|decl| {
            let (ty, rest) = decl.split_once(' ').unwrap();
            rest.split(',')
                .map(|v| (ty.to_string(), v.trim().to_string()))
                .collect::<Vec<_>>()
        })
        .map(|(ty, var)| {
            let count = var.split_once('[').map_or(1, |(_, n)| {
                n.trim_end_matches(']').parse::<usize>().unwrap()
            });
            let each = match ty.as_str() {
                "uint" | "float" => 1,
                other => struct_words_in(src, other),
            };
            count * each
        })
        .sum()
}

#[test]
fn every_entry_is_one_kernel() {
    for name in ENTRIES {
        let decl = format!("kernel void {name}(");
        assert_eq!(SOURCE.matches(&decl).count(), 1, "{name}");
    }
    assert_eq!(SOURCE.matches("kernel void ").count(), ENTRIES.len());
    let mut sorted = ENTRIES.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(sorted.len(), ENTRIES.len());
}

#[test]
fn every_parameter_struct_matches_its_builder() {
    let one = 1;
    let cases: [(&str, usize); 18] = [
        ("EmbedP", p::embed(one, one, one, 0.0).len_words()),
        ("ImgP", p::image(one, one, 1, one).len_words()),
        (
            "NormP",
            p::norm(one, one, one, one, one, one, one, 0.0).len_words(),
        ),
        (
            "MixP",
            p::mix(one, one, true, one, one, one, one, None, 0.0, &[0, 1]).len_words(),
        ),
        (
            "GemvP",
            p::gemv(one, one, one, one, one, (one, one), one, one, one).len_words(),
        ),
        (
            "QPostP",
            p::q_post(one, one, one, one, 0.0, 0.0, 0.0, true).len_words(),
        ),
        (
            "KvPostP",
            p::kv_post(
                one,
                one,
                one,
                (one, one),
                one,
                (one, one),
                true,
                one,
                one,
                one,
                true,
                0.0,
                0.0,
                one,
            )
            .len_words(),
        ),
        ("CommitP", p::commit(one, one, &[(0, 0, 1)]).len_words()),
        (
            "RelP",
            p::rel(one, one, one, one, one, one, one, 0.0, 0.0, 0.0, true).len_words(),
        ),
        (
            "AttnP",
            p::attn(one, one, one, one, one, one, one, one, one, 0.0, true, one).len_words(),
        ),
        (
            "CombineP",
            p::combine(one, one, one, (one, one), (one, one)).len_words(),
        ),
        (
            "ConvResP",
            p::conv_res(one, one, one, true, one).len_words(),
        ),
        ("RouterP", p::router(one, one, one, 0.0).len_words()),
        ("BucketP", p::bucket(one, one).len_words()),
        (
            "MoeP",
            p::moe(
                one,
                one,
                (one, one),
                true,
                one,
                one,
                one,
                true,
                one,
                (0.0, 0.0),
            )
            .len_words(),
        ),
        ("MoeSumP", p::moe_sum(one, one, one, one, one).len_words()),
        (
            "GateP",
            p::gate(one, one, one, one, one, one, one, one).len_words(),
        ),
        ("ArgP", p::argmax(one, one, one, one, 0.0, one).len_words()),
    ];
    for (name, words) in cases {
        assert_eq!(struct_words(name), words, "{name}");
    }
    // Every inline struct fits setBytes.
    let commit = p::commit(1, 1, &[]).bytes().len();
    assert!(commit <= super::INLINE_BYTES);
    assert_eq!(
        p::mix(1, 1, true, 1, 1, 1, 1, None, 0.0, &[]).bytes().len(),
        4 * 76
    );
}

#[test]
fn the_text_names_no_unbounded_loop_and_no_fast_math() {
    // Every loop is bounded by a parameter word or a constant; the library
    // is compiled with fast math off, and the text asks for no fast_ variant.
    assert!(!SOURCE.contains("fast::"));
    assert!(!SOURCE.contains("while ("));
    assert!(SOURCE.contains("#include <metal_stdlib>"));
}

#[test]
fn every_matrix_unit_entry_is_one_kernel_of_its_source() {
    for name in MPP_ENTRIES {
        let decl = format!("kernel void {name}(");
        assert_eq!(MPP_SOURCE.matches(&decl).count(), 1, "{name}");
        assert!(!SOURCE.contains(&decl), "{name}");
    }
    assert_eq!(
        MPP_SOURCE.matches("kernel void ").count(),
        MPP_ENTRIES.len()
    );
    assert!(!MPP_SOURCE.contains("fast::"));
    assert!(!MPP_SOURCE.contains("while ("));
    assert!(
        MPP_SOURCE.contains("#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>")
    );
}

#[test]
fn every_dspark_entry_is_one_kernel_of_its_source() {
    // The GEMV macro's two templates, then one line a kind for both.
    let templates = 2;
    let macro_lines: Vec<&str> = DSPARK_SOURCE
        .lines()
        .filter(|l| l.starts_with("DS_GEMV("))
        .collect();
    for name in DSPARK_ENTRIES {
        let decl = format!("kernel void {name}(");
        let by_macro = macro_lines
            .iter()
            .filter(|l| l.split(['(', ',', ')']).any(|w| w.trim() == *name))
            .count();
        assert_eq!(DSPARK_SOURCE.matches(&decl).count() + by_macro, 1, "{name}");
        assert!(!SOURCE.contains(&decl), "{name} in the engine's source");
        assert!(!ENTRIES.contains(name), "{name} an engine entry");
    }
    assert_eq!(
        DSPARK_SOURCE.matches("kernel void ").count() - templates + 2 * macro_lines.len(),
        DSPARK_ENTRIES.len()
    );
    let mut sorted = DSPARK_ENTRIES.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(sorted.len(), DSPARK_ENTRIES.len());
    assert!(!DSPARK_SOURCE.contains("fast::"));
    assert!(!DSPARK_SOURCE.contains("while ("));
    assert!(
        !DSPARK_SOURCE.contains("#include"),
        "compiled after the engine's text"
    );
}

#[test]
fn every_vision_entry_is_one_kernel_of_its_source() {
    let macro_lines: Vec<&str> = VISION_SOURCE
        .lines()
        .filter(|l| l.starts_with("VS_GEMM("))
        .collect();
    for name in VISION_ENTRIES {
        let decl = format!("kernel void {name}(");
        let by_macro = macro_lines
            .iter()
            .filter(|l| l.split(['(', ',', ')']).any(|w| w.trim() == *name))
            .count();
        assert_eq!(VISION_SOURCE.matches(&decl).count() + by_macro, 1, "{name}");
        assert!(!SOURCE.contains(&decl), "{name} in the engine's source");
        assert!(
            !DSPARK_ENTRIES.contains(name) && !ENTRIES.contains(name),
            "{name} twice"
        );
    }
    // The macro's one template, then a line a weight type.
    assert_eq!(
        VISION_SOURCE.matches("kernel void ").count() - 1 + macro_lines.len(),
        VISION_ENTRIES.len()
    );
    assert!(!VISION_SOURCE.contains("fast::"));
    assert!(!VISION_SOURCE.contains("while ("));
    assert!(
        !VISION_SOURCE.contains("#include"),
        "compiled after the engine's text"
    );
}

#[test]
fn every_dflash2_entry_is_one_kernel_of_its_source() {
    for name in DFLASH2_ENTRIES {
        let decl = format!("kernel void {name}(");
        assert_eq!(DFLASH2_SOURCE.matches(&decl).count(), 1, "{name}");
        assert!(!SOURCE.contains(&decl), "{name} in the engine's source");
        assert!(
            !DSPARK_ENTRIES.contains(name) && !ENTRIES.contains(name),
            "{name} twice"
        );
    }
    assert_eq!(
        DFLASH2_SOURCE.matches("kernel void ").count(),
        DFLASH2_ENTRIES.len()
    );
    let mut sorted = DFLASH2_ENTRIES.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(sorted.len(), DFLASH2_ENTRIES.len());
    assert!(!DFLASH2_SOURCE.contains("fast::"));
    assert!(!DFLASH2_SOURCE.contains("atomic_"));
    assert!(!DFLASH2_SOURCE.contains("while ("));
    assert!(DFLASH2_SOURCE.contains("#include <metal_stdlib>"));
    let structs: [(&str, usize); 12] = [
        ("Df2SliceQ8P", 3),
        ("Df2TapP", 7),
        ("Df2Nvfp4P", 5),
        ("Df2Bf16P", 3),
        ("Df2NormP", 4),
        ("Df2ConvP", 5),
        ("Df2CtxKvP", 6),
        ("Df2BlockQkvP", 6),
        ("Df2AttendP", 8),
        ("Df2SiluP", 1),
        ("Df2TopkP", 3),
        ("Df2WalkP", 5),
    ];
    for (name, words) in structs {
        assert_eq!(struct_words_in(DFLASH2_SOURCE, name), words, "{name}");
    }
    for name in DFLASH2_MPP_ENTRIES {
        let decl = format!("kernel void {name}(");
        assert_eq!(DFLASH2_MPP_SOURCE.matches(&decl).count(), 1, "{name}");
        assert!(!DFLASH2_SOURCE.contains(&decl), "{name} in base source");
    }
    assert_eq!(
        DFLASH2_MPP_SOURCE.matches("kernel void ").count(),
        DFLASH2_MPP_ENTRIES.len()
    );
    assert!(!DFLASH2_MPP_SOURCE.contains("fast::"));
    assert!(!DFLASH2_MPP_SOURCE.contains("atomic_"));
    assert!(!DFLASH2_MPP_SOURCE.contains("while ("));
}
