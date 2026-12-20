//! Integration test running Slipstone's static PTX & MSL invariant linter
//! (`kernel_audit`) across EVERY embedded CUDA PTX and Apple Metal MSL module
//! in `slipstone-engine`, verifying exact entry-table parity and manifest
//! completeness.
#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, reason = "integration test assertions")]

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use slipstone_engine::embed;
use slipstone_engine::gdn;
use slipstone_engine::inkling2;
use slipstone_engine::inkling2::metal::{msl as ink_msl, msl_dflash2, msl_dspark, msl_vision};
use slipstone_engine::kernel_audit::{audit_msl_source, audit_ptx_source};
use slipstone_engine::nanbeige;
use slipstone_engine::nemochonk;
use slipstone_engine::qwen4;
use slipstone_engine::recurloop;

fn entry_names(specs: &[inkling2::EntrySpec]) -> Vec<&'static str> {
    specs.iter().map(|s| s.name).collect()
}

#[test]
fn all_msl_modules_pass_static_invariants_and_entry_parity() {
    let rr_names = entry_names(&recurloop::msl::ENTRIES);
    let modules: &[(&str, &str, &[&str])] = &[
        ("gdn::msl::SOURCE", gdn::msl::SOURCE, gdn::msl::ENTRIES),
        (
            "gdn::msl::MPP_SOURCE",
            gdn::msl::MPP_SOURCE,
            gdn::msl::MPP_ENTRIES,
        ),
        (
            "inkling2::metal::msl::SOURCE",
            ink_msl::SOURCE,
            ink_msl::ENTRIES,
        ),
        (
            "inkling2::metal::msl::MPP_SOURCE",
            ink_msl::MPP_SOURCE,
            ink_msl::MPP_ENTRIES,
        ),
        (
            "inkling2::metal::msl_dflash2::DFLASH2_SOURCE",
            msl_dflash2::DFLASH2_SOURCE,
            msl_dflash2::DFLASH2_ENTRIES,
        ),
        (
            "inkling2::metal::msl_dflash2::DFLASH2_MPP_SOURCE",
            msl_dflash2::DFLASH2_MPP_SOURCE,
            msl_dflash2::DFLASH2_MPP_ENTRIES,
        ),
        (
            "inkling2::metal::msl_dspark::DSPARK_SOURCE",
            msl_dspark::DSPARK_SOURCE,
            msl_dspark::DSPARK_ENTRIES,
        ),
        (
            "inkling2::metal::msl_vision::VISION_SOURCE",
            msl_vision::VISION_SOURCE,
            msl_vision::VISION_ENTRIES,
        ),
        (
            "embed::msl::SOURCE",
            embed::msl::SOURCE,
            embed::msl::ENTRIES,
        ),
        (
            "embed::msl::MPP_SOURCE",
            embed::msl::MPP_SOURCE,
            embed::msl::MPP_ENTRIES,
        ),
        ("recurloop::msl::SOURCE", recurloop::msl::SOURCE, &rr_names),
        (
            "nanbeige::msl::SOURCE",
            nanbeige::msl::SOURCE,
            nanbeige::msl::ENTRIES,
        ),
        (
            "qwen4::msl::SOURCE",
            qwen4::msl::SOURCE,
            qwen4::msl::ENTRIES,
        ),
        (
            "nemochonk::msl::SOURCE",
            nemochonk::msl::SOURCE,
            nemochonk::msl::ENTRIES,
        ),
    ];

    let mut total_kernels = 0_usize;
    for &(name, src, expected) in modules {
        let rep = audit_msl_source(name, src, Some(expected));
        assert!(
            rep.is_clean(),
            "MSL invariant violation in {name}: {:#?}",
            rep.violations
        );
        total_kernels = total_kernels.saturating_add(rep.entries.len());
    }
    assert!(
        total_kernels >= 180,
        "expected >= 180 audited MSL kernels across all 14 libraries, found {total_kernels}"
    );
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "lists every PTX module in the workspace"
)]
fn all_ptx_modules_pass_static_invariants_and_entry_parity() {
    let gdn_names = entry_names(&gdn::cuda::GDN_ENTRIES);
    let ptq1_names = entry_names(&gdn::cuda_ptq1::PTQ1_ENTRIES);
    let tq1_names = entry_names(&gdn::cuda_tq1::TQ1_ENTRIES);
    let attn_names = entry_names(&gdn::cuda_bonsai_attn::BONSAI_ATTN_ENTRIES);
    let public_ptx: &[(&str, &str, &[&str])] = &[
        (
            "embed::ptx::TEXT",
            embed::ptx::TEXT.to_str().unwrap(),
            embed::ptx::ENTRIES,
        ),
        (
            "gdn::ptx::TEXT",
            gdn::ptx::TEXT.to_str().unwrap(),
            &gdn_names,
        ),
        (
            "gdn::ptx_ptq1::TEXT",
            gdn::ptx_ptq1::TEXT.to_str().unwrap(),
            &ptq1_names,
        ),
        (
            "gdn::ptx_tq1::TEXT",
            gdn::ptx_tq1::TEXT.to_str().unwrap(),
            &tq1_names,
        ),
        (
            "gdn::ptx_bonsai_attn::TEXT",
            gdn::ptx_bonsai_attn::TEXT.to_str().unwrap(),
            &attn_names,
        ),
        (
            "nanbeige::ptx_quant::TEXT",
            nanbeige::ptx_quant::TEXT.to_str().unwrap(),
            nanbeige::ptx_quant::ENTRIES,
        ),
        (
            "nanbeige::ptx_ops::TEXT",
            nanbeige::ptx_ops::TEXT.to_str().unwrap(),
            nanbeige::ptx_ops::ENTRIES,
        ),
        (
            "qwen4::ptx_ops::TEXT",
            qwen4::ptx_ops::TEXT.to_str().unwrap(),
            qwen4::ptx_ops::ENTRIES,
        ),
        (
            "qwen4::ptx_moe::TEXT",
            qwen4::ptx_moe::TEXT.to_str().unwrap(),
            qwen4::ptx_moe::ENTRIES,
        ),
        (
            "nemochonk::ptx::TEXT",
            nemochonk::ptx::TEXT.to_str().unwrap(),
            nemochonk::ptx::ENTRIES,
        ),
    ];
    let mut total_kernels = 0_usize;
    for &(name, src, expected) in public_ptx {
        let rep = audit_ptx_source(name, src, Some(expected));
        assert!(
            rep.is_clean(),
            "PTX invariant violation in {name}: {:#?}",
            rep.violations
        );
        total_kernels = total_kernels.saturating_add(rep.entries.len());
    }

    let mut ink_base = entry_names(&inkling2::ENTRIES);
    ink_base.extend(entry_names(&inkling2::p3::P3_ENTRIES));
    let p4 = entry_names(&inkling2::p4::P4_ENTRIES);
    let p5 = entry_names(&inkling2::p5::P5_ENTRIES);
    let p6 = entry_names(&inkling2::p6::P6_ENTRIES);
    let p6p = entry_names(&inkling2::p6p::P6P_ENTRIES);
    let p7 = entry_names(&inkling2::p7::P7_ENTRIES);
    let p8 = entry_names(&inkling2::p8::P8_ENTRIES);
    let p9 = entry_names(&inkling2::p9::P9_ENTRIES);
    let p10 = entry_names(&inkling2::p10::P10_ENTRIES);
    let p11 = entry_names(&inkling2::p11::P11_ENTRIES);
    let p12 = entry_names(&inkling2::p12::P12_ENTRIES);
    let rr = entry_names(&recurloop::msl::ENTRIES);

    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let extra_files: &[(&str, &[&str])] = &[
        ("src/inkling2/ptx.rs", &ink_base),
        ("src/inkling2/ptx4.rs", &p4),
        ("src/inkling2/ptx5.rs", &p5),
        ("src/inkling2/ptx6.rs", &p6),
        ("src/inkling2/ptx6p.rs", &p6p),
        ("src/inkling2/ptx7.rs", &p7),
        ("src/inkling2/ptx8.rs", &p8),
        ("src/inkling2/ptx9.rs", &p9),
        ("src/inkling2/ptx10.rs", &p10),
        ("src/inkling2/ptx11.rs", &p11),
        ("src/inkling2/ptx12.rs", &p12),
        ("src/recurloop/ptx.rs", &rr),
    ];
    for &(rel, expected) in extra_files {
        let text = fs::read_to_string(manifest.join(rel)).unwrap();
        let ptx_start = text.find(".version ");
        assert!(ptx_start.is_some(), "{rel}: missing .version");
        let ptx_end = text.rfind("\";");
        assert!(
            ptx_end.is_some(),
            "{rel}: missing closing string terminator"
        );
        let body = text.get(ptx_start.unwrap()..ptx_end.unwrap()).unwrap();
        let rep = audit_ptx_source(rel, body, Some(expected));
        assert!(
            rep.is_clean(),
            "PTX invariant violation in {rel}: {:#?}",
            rep.violations
        );
        total_kernels = total_kernels.saturating_add(rep.entries.len());
    }
    assert!(
        total_kernels >= 270,
        "expected >= 270 audited PTX kernels across all 22 modules, found {total_kernels}"
    );
}

fn collect_kernel_files(root: &Path, dir: &Path, out: &mut BTreeSet<String>) {
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            collect_kernel_files(root, &path, out);
        } else if let Some(name) = path.file_name().and_then(|s| s.to_str())
            && (name.contains("msl") || name.contains("ptx"))
            && path.extension().is_some_and(|e| e == "rs")
        {
            let rel = path
                .strip_prefix(root)
                .unwrap()
                .to_string_lossy()
                .replace('\\', "/");
            out.insert(rel);
        }
    }
}

#[test]
fn kernel_manifest_covers_every_msl_and_ptx_file_in_engine() {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut found = BTreeSet::new();
    collect_kernel_files(manifest, &manifest.join("src"), &mut found);

    let expected: BTreeSet<String> = [
        "src/embed/msl.rs",
        "src/embed/ptx.rs",
        "src/gdn/msl.rs",
        "src/gdn/ptx.rs",
        "src/gdn/ptx_bonsai_attn.rs",
        "src/gdn/ptx_ptq1.rs",
        "src/gdn/ptx_tq1.rs",
        "src/inkling2/metal/msl.rs",
        "src/inkling2/metal/msl_dflash2.rs",
        "src/inkling2/metal/msl_dspark.rs",
        "src/inkling2/metal/msl_vision.rs",
        "src/inkling2/ptx.rs",
        "src/inkling2/ptx4.rs",
        "src/inkling2/ptx5.rs",
        "src/inkling2/ptx6.rs",
        "src/inkling2/ptx6p.rs",
        "src/inkling2/ptx7.rs",
        "src/inkling2/ptx8.rs",
        "src/inkling2/ptx9.rs",
        "src/inkling2/ptx10.rs",
        "src/inkling2/ptx11.rs",
        "src/inkling2/ptx12.rs",
        "src/nanbeige/msl.rs",
        "src/nanbeige/ptx_ops.rs",
        "src/nanbeige/ptx_quant.rs",
        "src/nemochonk/msl.rs",
        "src/nemochonk/ptx.rs",
        "src/qwen4/msl.rs",
        "src/qwen4/ptx_moe.rs",
        "src/qwen4/ptx_ops.rs",
        "src/recurloop/msl.rs",
        "src/recurloop/ptx.rs",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();

    assert_eq!(
        found, expected,
        "kernel_verify.rs manifest out of sync with crates/engine/src MSL/PTX files"
    );
}
