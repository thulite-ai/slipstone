//! Integration test running Slipstone's static PTX & MSL invariant verifier
//! (`kernel_audit`) across EVERY embedded CUDA PTX and Apple Metal MSL module
//! in `slipstone-engine`.
#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, reason = "integration test assertions")]

use std::fs;
use std::path::Path;

use slipstone_engine::gdn;
use slipstone_engine::inkling2::metal::{msl as ink_msl, msl_dflash2, msl_dspark, msl_vision};
use slipstone_engine::kernel_audit::{audit_msl_source, audit_ptx_source};

#[test]
fn all_public_msl_modules_pass_static_invariants_and_entry_parity() {
    let modules: &[(&str, &str, Option<&[&str]>)] = &[
        (
            "gdn::msl::SOURCE",
            gdn::msl::SOURCE,
            Some(gdn::msl::ENTRIES),
        ),
        (
            "gdn::msl::MPP_SOURCE",
            gdn::msl::MPP_SOURCE,
            Some(gdn::msl::MPP_ENTRIES),
        ),
        (
            "inkling2::metal::msl::SOURCE",
            ink_msl::SOURCE,
            Some(ink_msl::ENTRIES),
        ),
        (
            "inkling2::metal::msl::MPP_SOURCE",
            ink_msl::MPP_SOURCE,
            Some(ink_msl::MPP_ENTRIES),
        ),
        (
            "inkling2::metal::msl_dflash2::DFLASH2_SOURCE",
            msl_dflash2::DFLASH2_SOURCE,
            Some(msl_dflash2::DFLASH2_ENTRIES),
        ),
        (
            "inkling2::metal::msl_dflash2::DFLASH2_MPP_SOURCE",
            msl_dflash2::DFLASH2_MPP_SOURCE,
            Some(msl_dflash2::DFLASH2_MPP_ENTRIES),
        ),
        (
            "inkling2::metal::msl_dspark::DSPARK_SOURCE",
            msl_dspark::DSPARK_SOURCE,
            Some(msl_dspark::DSPARK_ENTRIES),
        ),
        (
            "inkling2::metal::msl_vision::VISION_SOURCE",
            msl_vision::VISION_SOURCE,
            Some(msl_vision::VISION_ENTRIES),
        ),
    ];

    let mut total_kernels = 0_usize;
    for &(name, src, expected) in modules {
        let rep = audit_msl_source(name, src, expected);
        assert!(
            rep.is_clean(),
            "MSL invariant violation in {name}: {:#?}",
            rep.violations
        );
        total_kernels = total_kernels.saturating_add(rep.entries.len());
    }
    assert!(
        total_kernels >= 80,
        "expected >= 80 audited MSL kernels, found {total_kernels}"
    );
}

#[test]
fn all_ptx_modules_pass_static_invariants() {
    let public_ptx: &[(&str, &str)] = &[
        ("gdn::ptx::TEXT", gdn::ptx::TEXT.to_str().unwrap()),
        ("gdn::ptx_ptq1::TEXT", gdn::ptx_ptq1::TEXT.to_str().unwrap()),
        (
            "gdn::ptx_bonsai_attn::TEXT",
            gdn::ptx_bonsai_attn::TEXT.to_str().unwrap(),
        ),
    ];
    let mut total_kernels = 0_usize;
    for &(name, src) in public_ptx {
        let rep = audit_ptx_source(name, src, None);
        assert!(
            rep.is_clean(),
            "PTX invariant violation in {name}: {:#?}",
            rep.violations
        );
        total_kernels = total_kernels.saturating_add(rep.entries.len());
    }

    // Also audit every internal `inkling2/ptx*.rs` and `recurloop/ptx.rs` source string.
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let extra_files = [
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
        "src/recurloop/ptx.rs",
    ];
    for rel in extra_files {
        let text = fs::read_to_string(manifest.join(rel)).unwrap();
        let ptx_start = text.find(".version ");
        assert!(ptx_start.is_some(), "{rel}: missing .version");
        let ptx_end = text.rfind("\";");
        assert!(
            ptx_end.is_some(),
            "{rel}: missing closing string terminator"
        );
        let body = text.get(ptx_start.unwrap()..ptx_end.unwrap()).unwrap();
        let rep = audit_ptx_source(rel, body, None);
        assert!(
            rep.is_clean(),
            "PTX invariant violation in {rel}: {:#?}",
            rep.violations
        );
        total_kernels = total_kernels.saturating_add(rep.entries.len());
    }
    assert!(
        total_kernels >= 80,
        "expected >= 80 audited PTX kernels across gdn/inkling2/recurloop, found {total_kernels}"
    );
}
