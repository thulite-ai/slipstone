//! The reviewed FFI module is the only lint-policy difference from the
//! workspace: the crate denies unsafe (src/ffi/ allows it) and keeps every
//! other workspace lint.
#![forbid(unsafe_code)]

#[test]
fn ffi_is_the_only_lint_policy_exception() {
    let workspace = include_str!("../../../Cargo.toml");
    let actual = include_str!("../Cargo.toml");
    let expected = workspace
        .split("[workspace.lints.rust]")
        .nth(1)
        .unwrap_or("")
        .split("[profile.release]")
        .next()
        .unwrap_or("")
        .replace("[workspace.lints.clippy]", "[lints.clippy]")
        .replace("unsafe_code = \"forbid\"", "unsafe_code = \"deny\"");
    let actual = actual
        .split("[lints.rust]")
        .nth(1)
        .unwrap_or("")
        .split("[dependencies]")
        .next()
        .unwrap_or("");
    let lines = |value: &str| {
        value
            .lines()
            .map(str::trim)
            .filter(|v| !v.is_empty() && !v.starts_with('#'))
            .collect::<Vec<_>>()
            .join("\n")
    };
    assert_eq!(lines(actual), lines(&expected));
    let lib = include_str!("../src/lib.rs");
    assert!(!lib.contains("allow(unsafe_code"));
    let ffi = include_str!("../src/ffi/mod.rs");
    // Whitespace aside, so rustfmt may wrap the attribute.
    let ffi: String = ffi.chars().filter(|c| !c.is_whitespace()).collect();
    assert!(ffi.contains("#![allow(unsafe_code,reason="));
    for safe in [
        include_str!("../src/codes.rs"),
        include_str!("../src/limits.rs"),
        include_str!("../src/param.rs"),
    ] {
        assert!(!safe.contains("unsafe"), "unsafe outside src/ffi/");
    }
    // Modules added with the hardened CUDA open forbid unsafe outright: the
    // attribute is the only place the word appears.
    for (name, forbidding) in FORBIDDING {
        assert!(forbidding.contains("#![forbid(unsafe_code)]"), "{name}");
        assert_eq!(forbidding.matches("unsafe").count(), 1, "{name}");
    }
}

/// Every module outside src/ffi/ that carries `#![forbid(unsafe_code)]`.
const FORBIDDING: &[(&str, &str)] = &[
    ("latch.rs", include_str!("../src/latch.rs")),
    ("loader.rs", include_str!("../src/loader.rs")),
    ("inkling2/mod.rs", include_str!("../src/inkling2/mod.rs")),
    ("inkling2/host.rs", include_str!("../src/inkling2/host.rs")),
    ("inkling2/ptx.rs", include_str!("../src/inkling2/ptx.rs")),
    (
        "inkling2/reference.rs",
        include_str!("../src/inkling2/reference.rs"),
    ),
    (
        "inkling2/tests.rs",
        include_str!("../src/inkling2/tests.rs"),
    ),
    (
        "inkling2/weights.rs",
        include_str!("../src/inkling2/weights.rs"),
    ),
    ("inkling2/p3.rs", include_str!("../src/inkling2/p3.rs")),
    ("inkling2/p4.rs", include_str!("../src/inkling2/p4.rs")),
    ("inkling2/ptx4.rs", include_str!("../src/inkling2/ptx4.rs")),
    (
        "inkling2/reference4.rs",
        include_str!("../src/inkling2/reference4.rs"),
    ),
    (
        "inkling2/tests4.rs",
        include_str!("../src/inkling2/tests4.rs"),
    ),
    (
        "inkling2/engine.rs",
        include_str!("../src/inkling2/engine.rs"),
    ),
    (
        "inkling2/engine_ref.rs",
        include_str!("../src/inkling2/engine_ref.rs"),
    ),
    (
        "inkling2/tests_engine.rs",
        include_str!("../src/inkling2/tests_engine.rs"),
    ),
    ("inkling2/p5.rs", include_str!("../src/inkling2/p5.rs")),
    ("inkling2/ptx5.rs", include_str!("../src/inkling2/ptx5.rs")),
    (
        "inkling2/reference5.rs",
        include_str!("../src/inkling2/reference5.rs"),
    ),
    (
        "inkling2/repack.rs",
        include_str!("../src/inkling2/repack.rs"),
    ),
    (
        "inkling2/tests5.rs",
        include_str!("../src/inkling2/tests5.rs"),
    ),
    ("cli/repack.rs", include_str!("../../cli/src/repack.rs")),
    (
        "inkling2/tests_engine5.rs",
        include_str!("../src/inkling2/tests_engine5.rs"),
    ),
    ("cli/cuda.rs", include_str!("../../cli/src/cuda.rs")),
    ("inkling2/p6.rs", include_str!("../src/inkling2/p6.rs")),
    ("inkling2/ptx6.rs", include_str!("../src/inkling2/ptx6.rs")),
    (
        "inkling2/reference6.rs",
        include_str!("../src/inkling2/reference6.rs"),
    ),
    (
        "inkling2/tests6.rs",
        include_str!("../src/inkling2/tests6.rs"),
    ),
    (
        "inkling2/engine6.rs",
        include_str!("../src/inkling2/engine6.rs"),
    ),
    (
        "inkling2/tests_engine6.rs",
        include_str!("../src/inkling2/tests_engine6.rs"),
    ),
    ("inkling2/p6p.rs", include_str!("../src/inkling2/p6p.rs")),
    (
        "inkling2/ptx6p.rs",
        include_str!("../src/inkling2/ptx6p.rs"),
    ),
    (
        "inkling2/engine6p.rs",
        include_str!("../src/inkling2/engine6p.rs"),
    ),
    (
        "inkling2/tests6p.rs",
        include_str!("../src/inkling2/tests6p.rs"),
    ),
    ("inkling2/p7.rs", include_str!("../src/inkling2/p7.rs")),
    ("inkling2/ptx7.rs", include_str!("../src/inkling2/ptx7.rs")),
    (
        "inkling2/dspark.rs",
        include_str!("../src/inkling2/dspark.rs"),
    ),
    (
        "inkling2/tests7.rs",
        include_str!("../src/inkling2/tests7.rs"),
    ),
    (
        "inkling2/speculate.rs",
        include_str!("../src/inkling2/speculate.rs"),
    ),
    (
        "inkling2/engine7.rs",
        include_str!("../src/inkling2/engine7.rs"),
    ),
    (
        "inkling2/tests_engine7.rs",
        include_str!("../src/inkling2/tests_engine7.rs"),
    ),
    ("inkling2/p8.rs", include_str!("../src/inkling2/p8.rs")),
    ("inkling2/ptx8.rs", include_str!("../src/inkling2/ptx8.rs")),
    ("inkling2/p9.rs", include_str!("../src/inkling2/p9.rs")),
    ("inkling2/ptx9.rs", include_str!("../src/inkling2/ptx9.rs")),
    (
        "inkling2/tests9.rs",
        include_str!("../src/inkling2/tests9.rs"),
    ),
    ("inkling2/p10.rs", include_str!("../src/inkling2/p10.rs")),
    (
        "inkling2/ptx10.rs",
        include_str!("../src/inkling2/ptx10.rs"),
    ),
    (
        "inkling2/tests10.rs",
        include_str!("../src/inkling2/tests10.rs"),
    ),
    ("inkling2/p11.rs", include_str!("../src/inkling2/p11.rs")),
    (
        "inkling2/ptx11.rs",
        include_str!("../src/inkling2/ptx11.rs"),
    ),
    (
        "inkling2/tests11.rs",
        include_str!("../src/inkling2/tests11.rs"),
    ),
    ("inkling2/p12.rs", include_str!("../src/inkling2/p12.rs")),
    (
        "inkling2/ptx12.rs",
        include_str!("../src/inkling2/ptx12.rs"),
    ),
    (
        "inkling2/tests12.rs",
        include_str!("../src/inkling2/tests12.rs"),
    ),
    (
        "inkling2/vision_cuda.rs",
        include_str!("../src/inkling2/vision_cuda.rs"),
    ),
    (
        "inkling2/tests8.rs",
        include_str!("../src/inkling2/tests8.rs"),
    ),
    (
        "inkling2/engine8.rs",
        include_str!("../src/inkling2/engine8.rs"),
    ),
    (
        "inkling2/serve.rs",
        include_str!("../src/inkling2/serve.rs"),
    ),
    (
        "inkling2/tests_serve.rs",
        include_str!("../src/inkling2/tests_serve.rs"),
    ),
    (
        "inkling2/tests_stop.rs",
        include_str!("../src/inkling2/tests_stop.rs"),
    ),
    (
        "inkling2/schema.rs",
        include_str!("../src/inkling2/schema.rs"),
    ),
    (
        "inkling2/tests_schema.rs",
        include_str!("../src/inkling2/tests_schema.rs"),
    ),
    (
        "inkling2/schema_fast.rs",
        include_str!("../src/inkling2/schema_fast.rs"),
    ),
    (
        "inkling2/tests_schema_fast.rs",
        include_str!("../src/inkling2/tests_schema_fast.rs"),
    ),
    (
        "inkling2/vision.rs",
        include_str!("../src/inkling2/vision.rs"),
    ),
    (
        "inkling2/tests_vision.rs",
        include_str!("../src/inkling2/tests_vision.rs"),
    ),
    ("inkling2/jpeg.rs", include_str!("../src/inkling2/jpeg.rs")),
    (
        "inkling2/tests_jpeg.rs",
        include_str!("../src/inkling2/tests_jpeg.rs"),
    ),
    (
        "cli/cuda/run/serve.rs",
        include_str!("../../cli/src/cuda/run/serve.rs"),
    ),
    ("inkling2/tree.rs", include_str!("../src/inkling2/tree.rs")),
    (
        "inkling2/tests_tree.rs",
        include_str!("../src/inkling2/tests_tree.rs"),
    ),
    (
        "inkling2/ram_cache.rs",
        include_str!("../src/inkling2/ram_cache.rs"),
    ),
    (
        "inkling2/tests_ram_cache.rs",
        include_str!("../src/inkling2/tests_ram_cache.rs"),
    ),
    (
        "inkling2/metal/mod.rs",
        include_str!("../src/inkling2/metal/mod.rs"),
    ),
    (
        "inkling2/metal/msl.rs",
        include_str!("../src/inkling2/metal/msl.rs"),
    ),
    (
        "inkling2/metal/params.rs",
        include_str!("../src/inkling2/metal/params.rs"),
    ),
    (
        "inkling2/metal/engine.rs",
        include_str!("../src/inkling2/metal/engine.rs"),
    ),
    (
        "inkling2/metal/tests.rs",
        include_str!("../src/inkling2/metal/tests.rs"),
    ),
    (
        "inkling2/metal/tests_source.rs",
        include_str!("../src/inkling2/metal/tests_source.rs"),
    ),
    (
        "inkling2/dflash2_ref.rs",
        include_str!("../src/inkling2/dflash2_ref.rs"),
    ),
    (
        "inkling2/metal/msl_dflash2.rs",
        include_str!("../src/inkling2/metal/msl_dflash2.rs"),
    ),
    (
        "inkling2/metal/dflash2.rs",
        include_str!("../src/inkling2/metal/dflash2.rs"),
    ),
    (
        "inkling2/metal/tests_dflash2.rs",
        include_str!("../src/inkling2/metal/tests_dflash2.rs"),
    ),
    (
        "inkling2/metal/msl_dspark.rs",
        include_str!("../src/inkling2/metal/msl_dspark.rs"),
    ),
    (
        "inkling2/dflash2_ref.rs",
        include_str!("../src/inkling2/dflash2_ref.rs"),
    ),
    (
        "inkling2/metal/msl_dflash2.rs",
        include_str!("../src/inkling2/metal/msl_dflash2.rs"),
    ),
    (
        "inkling2/metal/dflash2.rs",
        include_str!("../src/inkling2/metal/dflash2.rs"),
    ),
    (
        "inkling2/metal/dspark.rs",
        include_str!("../src/inkling2/metal/dspark.rs"),
    ),
    (
        "inkling2/metal/speculate.rs",
        include_str!("../src/inkling2/metal/speculate.rs"),
    ),
    (
        "inkling2/metal/tests_dspark.rs",
        include_str!("../src/inkling2/metal/tests_dspark.rs"),
    ),
    (
        "inkling2/metal/msl_vision.rs",
        include_str!("../src/inkling2/metal/msl_vision.rs"),
    ),
    (
        "inkling2/metal/vision.rs",
        include_str!("../src/inkling2/metal/vision.rs"),
    ),
    (
        "inkling2/metal/tests_vision.rs",
        include_str!("../src/inkling2/metal/tests_vision.rs"),
    ),
    (
        "cli/metal/run.rs",
        include_str!("../../cli/src/metal/run.rs"),
    ),
    (
        "cli/metal/images.rs",
        include_str!("../../cli/src/metal/images.rs"),
    ),
    (
        "cli/metal/vision_bench.rs",
        include_str!("../../cli/src/metal/vision_bench.rs"),
    ),
    (
        "cli/metal/serve.rs",
        include_str!("../../cli/src/metal/serve.rs"),
    ),
    ("sha256.rs", include_str!("../src/sha256.rs")),
    ("trace.rs", include_str!("../src/trace.rs")),
    (
        "cli/trace_cli.rs",
        include_str!("../../cli/src/trace_cli.rs"),
    ),
    ("sampling.rs", include_str!("../src/sampling.rs")),
    (
        "tests_sampling.rs",
        include_str!("../src/tests_sampling.rs"),
    ),
    ("recurloop/mod.rs", include_str!("../src/recurloop/mod.rs")),
    (
        "recurloop/config.rs",
        include_str!("../src/recurloop/config.rs"),
    ),
    (
        "recurloop/cuda.rs",
        include_str!("../src/recurloop/cuda.rs"),
    ),
    ("recurloop/kv.rs", include_str!("../src/recurloop/kv.rs")),
    ("recurloop/num.rs", include_str!("../src/recurloop/num.rs")),
    (
        "recurloop/packing.rs",
        include_str!("../src/recurloop/packing.rs"),
    ),
    ("recurloop/ptx.rs", include_str!("../src/recurloop/ptx.rs")),
    (
        "recurloop/reference.rs",
        include_str!("../src/recurloop/reference.rs"),
    ),
    (
        "recurloop/schema.rs",
        include_str!("../src/recurloop/schema.rs"),
    ),
    (
        "recurloop/weights.rs",
        include_str!("../src/recurloop/weights.rs"),
    ),
    (
        "recurloop/tests.rs",
        include_str!("../src/recurloop/tests.rs"),
    ),
    ("recurloop/msl.rs", include_str!("../src/recurloop/msl.rs")),
    (
        "recurloop/metal.rs",
        include_str!("../src/recurloop/metal.rs"),
    ),
    (
        "recurloop/tests_metal.rs",
        include_str!("../src/recurloop/tests_metal.rs"),
    ),
    ("embed/mod.rs", include_str!("../src/embed/mod.rs")),
    ("embed/gemma2.rs", include_str!("../src/embed/gemma2.rs")),
    ("embed/ptx.rs", include_str!("../src/embed/ptx.rs")),
    ("embed/cuda.rs", include_str!("../src/embed/cuda.rs")),
    ("embed/msl.rs", include_str!("../src/embed/msl.rs")),
    ("embed/metal.rs", include_str!("../src/embed/metal.rs")),
    (
        "cli/embed_cli.rs",
        include_str!("../../cli/src/embed_cli.rs"),
    ),
    ("nanbeige/mod.rs", include_str!("../src/nanbeige/mod.rs")),
    (
        "nanbeige/config.rs",
        include_str!("../src/nanbeige/config.rs"),
    ),
    (
        "nanbeige/quant.rs",
        include_str!("../src/nanbeige/quant.rs"),
    ),
    ("nanbeige/tok.rs", include_str!("../src/nanbeige/tok.rs")),
    (
        "nanbeige/reference.rs",
        include_str!("../src/nanbeige/reference.rs"),
    ),
    (
        "nanbeige/ptx_quant.rs",
        include_str!("../src/nanbeige/ptx_quant.rs"),
    ),
    (
        "nanbeige/ptx_ops.rs",
        include_str!("../src/nanbeige/ptx_ops.rs"),
    ),
    ("nanbeige/cuda.rs", include_str!("../src/nanbeige/cuda.rs")),
    ("nanbeige/msl.rs", include_str!("../src/nanbeige/msl.rs")),
    (
        "nanbeige/metal.rs",
        include_str!("../src/nanbeige/metal.rs"),
    ),
    (
        "nanbeige/serve.rs",
        include_str!("../src/nanbeige/serve.rs"),
    ),
    (
        "cli/nanbeige_cli.rs",
        include_str!("../../cli/src/nanbeige_cli.rs"),
    ),
    ("qwen4/mod.rs", include_str!("../src/qwen4/mod.rs")),
    ("qwen4/config.rs", include_str!("../src/qwen4/config.rs")),
    (
        "qwen4/iq_tables.rs",
        include_str!("../src/qwen4/iq_tables.rs"),
    ),
    ("qwen4/quant.rs", include_str!("../src/qwen4/quant.rs")),
    ("qwen4/split.rs", include_str!("../src/qwen4/split.rs")),
    (
        "qwen4/reference.rs",
        include_str!("../src/qwen4/reference.rs"),
    ),
    ("qwen4/ptx_ops.rs", include_str!("../src/qwen4/ptx_ops.rs")),
    ("qwen4/ptx_moe.rs", include_str!("../src/qwen4/ptx_moe.rs")),
    ("qwen4/cuda.rs", include_str!("../src/qwen4/cuda.rs")),
    ("qwen4/msl.rs", include_str!("../src/qwen4/msl.rs")),
    ("qwen4/metal.rs", include_str!("../src/qwen4/metal.rs")),
    ("qwen4/serve.rs", include_str!("../src/qwen4/serve.rs")),
    (
        "cli/qwen4_cli.rs",
        include_str!("../../cli/src/qwen4_cli.rs"),
    ),
    ("nemochonk/mod.rs", include_str!("../src/nemochonk/mod.rs")),
    (
        "nemochonk/config.rs",
        include_str!("../src/nemochonk/config.rs"),
    ),
    (
        "nemochonk/quant.rs",
        include_str!("../src/nemochonk/quant.rs"),
    ),
    (
        "nemochonk/tekken.rs",
        include_str!("../src/nemochonk/tekken.rs"),
    ),
    (
        "nemochonk/reference.rs",
        include_str!("../src/nemochonk/reference.rs"),
    ),
    ("nemochonk/ptx.rs", include_str!("../src/nemochonk/ptx.rs")),
    (
        "nemochonk/cuda.rs",
        include_str!("../src/nemochonk/cuda.rs"),
    ),
    ("nemochonk/msl.rs", include_str!("../src/nemochonk/msl.rs")),
    (
        "nemochonk/metal.rs",
        include_str!("../src/nemochonk/metal.rs"),
    ),
    (
        "nemochonk/serve.rs",
        include_str!("../src/nemochonk/serve.rs"),
    ),
    (
        "cli/nemochonk_cli.rs",
        include_str!("../../cli/src/nemochonk_cli.rs"),
    ),
];

/// Every CUDA handle's release status reaches the fault latch, as
/// `cuMemFree_v2`'s does, so a sticky code met in teardown still poisons the
/// driver; and the event constructor refuses a null handle, as the stream's
/// and the module's do.
#[test]
fn every_cuda_release_status_reaches_the_latch() {
    let cuda = include_str!("../src/ffi/cuda.rs");
    let compact: String = cuda.chars().filter(|c| !c.is_whitespace()).collect();
    for (call, invoke_pat) in [
        ("cuMemFree_v2", ".mem_free)("),
        ("cuDevicePrimaryCtxRelease_v2", ".primary_ctx_release)("),
        ("cuModuleUnload", ".module_unload)("),
        ("cuEventDestroy_v2", ".event_destroy)("),
        ("cuStreamDestroy_v2", ".stream_destroy)("),
        ("cuGraphDestroy", ".graph_destroy)("),
        ("cuGraphExecDestroy", ".graph_exec_destroy)("),
        ("cuMemFreeHost", "free(self.ptr)"),
    ] {
        let wanted = format!("check(\"{call}\",status)");
        let calls = compact.matches(invoke_pat).count();
        let checks = compact.matches(&wanted).count();
        assert!(
            calls >= 1 && checks >= calls,
            "{call} status unchecked: {calls} call site(s) ({invoke_pat}) vs {checks} latch check(s)"
        );
    }
    for call in ["cuEventCreate", "cuStreamCreate", "cuModuleLoadDataEx"] {
        assert!(
            cuda.contains(&format!("call: \"{call}\",")),
            "{call} null handle unrefused"
        );
    }
    assert!(cuda.contains("struct CaptureScope<'s>"));
    // An upload waits for its copy to land (the legacy stream) before it
    // returns, so a launch on a non-blocking stream never runs first.
    let upload = cuda
        .split("pub fn upload(&self, source: &[u8])")
        .nth(1)
        .and_then(|rest| rest.split("pub fn download(").next())
        .unwrap_or("");
    assert!(upload.contains("(self.alloc.ctx.table().stream_synchronize)(core::ptr::null_mut())"));
    assert!(cuda.contains("impl Drop for CaptureScope<'_>"));
}

/// The CUDA driver is opened resident on both routes (never `dlclose`d),
/// and the hardened route takes only the verifier's witness.
#[test]
fn the_cuda_driver_is_never_unloaded() {
    let cuda = include_str!("../src/ffi/cuda.rs");
    assert!(!cuda.contains("Library::open("), "a closable CUDA open");
    assert!(cuda.contains("Library::open_resident(LIBRARY)"));
    assert!(cuda.contains("Library::open_verified(&verified)"));
    assert!(!cuda.contains("dlclose("), "a CUDA dlclose call");
    let dl = include_str!("../src/ffi/dl.rs");
    let resident = dl.find("if self.resident {").unwrap_or(usize::MAX);
    let close = dl.find("dlclose(self.handle)").unwrap_or(0);
    assert!(resident < close, "the resident check precedes dlclose");
    assert!(dl.contains("verified: &crate::loader::VerifiedCudaLibrary"));
}

/// Every `.rs` file under `dir`, recursively. An unreadable directory or
/// entry, or a symbolic link, fails the test rather than being passed over.
#[allow(clippy::panic, reason = "a test helper: a tree it cannot read fails")]
fn rust_files(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
    let entries =
        std::fs::read_dir(dir).unwrap_or_else(|e| panic!("{}: unreadable: {e}", dir.display()));
    for entry in entries {
        let entry = entry.unwrap_or_else(|e| panic!("{}: unreadable entry: {e}", dir.display()));
        let path = entry.path();
        let kind = entry
            .file_type()
            .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        if kind.is_symlink() {
            panic!("{}: a symbolic link in the source tree", path.display());
        } else if kind.is_dir() {
            rust_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

/// `src` with every comment, string literal (plain, byte, C and raw, any
/// number of `#`s) and character literal blanked to spaces (newlines kept),
/// so that a search sees only code tokens: an `unsafe` in a comment or a
/// test's string is not code, and an `unsafe` split by a comment or a line
/// break still is.
#[allow(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    reason = "a byte scanner over one in-memory file, every index checked against its length"
)]
fn code_only(src: &str) -> String {
    let b = src.as_bytes();
    let n = b.len();
    let mut out: Vec<u8> = Vec::with_capacity(n);
    let blank = |out: &mut Vec<u8>, from: usize, to: usize| {
        for &c in &b[from..to.min(n)] {
            out.push(if c == b'\n' { b'\n' } else { b' ' });
        }
    };
    let ident = |c: u8| c.is_ascii_alphanumeric() || c == b'_' || c >= 0x80;
    let mut i = 0;
    while i < n {
        let c = b[i];
        let next = b.get(i + 1).copied();
        let after_ident = i > 0 && ident(b[i - 1]);
        if c == b'/' && next == Some(b'/') {
            let end = b[i..].iter().position(|&x| x == b'\n').map_or(n, |p| i + p);
            blank(&mut out, i, end);
            i = end;
            continue;
        }
        if c == b'/' && next == Some(b'*') {
            let (start, mut depth) = (i, 0_usize);
            while i < n {
                if b[i] == b'/' && b.get(i + 1) == Some(&b'*') {
                    depth += 1;
                    i += 2;
                } else if b[i] == b'*' && b.get(i + 1) == Some(&b'/') {
                    depth -= 1;
                    i += 2;
                    if depth == 0 {
                        break;
                    }
                } else {
                    i += 1;
                }
            }
            blank(&mut out, start, i);
            continue;
        }
        // A string's prefix: r, br, cr (raw) or b, c (escaped).
        if !after_ident && matches!(c, b'r' | b'b' | b'c' | b'"') {
            let mut j = i;
            if c != b'"' && matches!(b.get(j + 1), Some(b'r')) && c != b'r' {
                j += 1;
            }
            let raw = b[j] == b'r';
            if c != b'"' {
                j += 1;
            }
            let mut hashes = 0_usize;
            if raw {
                while b.get(j) == Some(&b'#') {
                    hashes += 1;
                    j += 1;
                }
            }
            if b.get(j) == Some(&b'"') && (c == b'"' || j > i) {
                let mut k = j + 1;
                loop {
                    if k >= n {
                        break;
                    }
                    if !raw && b[k] == b'\\' {
                        k += 2;
                        continue;
                    }
                    if b[k] == b'"'
                        && b[k + 1..].iter().take_while(|&&h| h == b'#').count() >= hashes
                    {
                        k += 1 + hashes;
                        break;
                    }
                    k += 1;
                }
                blank(&mut out, i, k);
                i = k;
                continue;
            }
        }
        // A character literal ('x', '\n', '\u{..}'), not a lifetime ('a).
        if c == b'\'' {
            if next == Some(b'\\') {
                let mut k = i + 3;
                while k < n && b[k] != b'\'' {
                    k += 1;
                }
                blank(&mut out, i, k + 1);
                i = k + 1;
                continue;
            }
            let width = match next {
                Some(x) if x < 0x80 => 1,
                Some(x) if x >= 0xf0 => 4,
                Some(x) if x >= 0xe0 => 3,
                Some(_) => 2,
                None => 0,
            };
            if width > 0 && b.get(i + 1 + width) == Some(&b'\'') {
                blank(&mut out, i, i + 2 + width);
                i += 2 + width;
                continue;
            }
        }
        out.push(c);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// How many times the keyword `unsafe` stands as a token in `code`.
fn unsafe_tokens(code: &str) -> usize {
    let ident = |c: char| c.is_alphanumeric() || c == '_';
    code.match_indices("unsafe")
        .filter(|(at, w)| {
            let before = code.get(..*at).and_then(|s| s.chars().next_back());
            let after = code
                .get(at.saturating_add(w.len())..)
                .and_then(|s| s.chars().next());
            !before.is_some_and(ident) && !after.is_some_and(ident)
        })
        .count()
}

/// Whether `code` names the `unsafe_code` lint anywhere but in a
/// `forbid(..)` or `deny(..)` of it alone (an `allow`, `expect` or `warn`,
/// or the lint in a list, is caught however it is spaced).
fn loosens_unsafe_code(code: &str) -> bool {
    let ident = |c: char| c.is_alphanumeric() || c == '_';
    let tight: String = code.chars().filter(|c| !c.is_whitespace()).collect();
    tight.match_indices("unsafe_code").any(|(at, w)| {
        let before = tight.get(..at).unwrap_or("");
        let after = tight.get(at.saturating_add(w.len())..).unwrap_or("");
        let token = !before.chars().next_back().is_some_and(ident)
            && !after.chars().next().is_some_and(ident);
        token && !(before.ends_with("forbid(") || before.ends_with("deny("))
    })
}

#[test]
fn the_scanner_sees_code_not_text() {
    assert_eq!(
        unsafe_tokens(&code_only("let s = \"unsafe {\"; // unsafe {")),
        0
    );
    assert_eq!(
        unsafe_tokens(&code_only("r#\"unsafe\"# /* unsafe /* nested */ unsafe */")),
        0
    );
    assert_eq!(unsafe_tokens(&code_only("let c = '\"'; unsafe{ x }")), 1);
    assert_eq!(
        unsafe_tokens(&code_only("fn f<'a>(x: &'a u8) { unsafe\n{ } }")),
        1
    );
    assert_eq!(unsafe_tokens(&code_only("unsafe/* gap */fn f() {}")), 1);
    assert_eq!(
        unsafe_tokens(&code_only("unsafe_code; is_unsafe; br\"unsafe\"; b'u'")),
        0
    );
    assert!(!loosens_unsafe_code(&code_only(
        "#![forbid(unsafe_code)] #![deny( unsafe_code )]"
    )));
    assert!(loosens_unsafe_code(&code_only(
        "#![allow(\n  unsafe_code,\n reason = \"x\")]"
    )));
    assert!(loosens_unsafe_code(&code_only(
        "#[expect(dead_code, unsafe_code)]"
    )));
    assert!(!loosens_unsafe_code(&code_only(
        "// allow(unsafe_code)\nlet s = \"allow(unsafe_code\";"
    )));
    assert!(!loosens_unsafe_code(&code_only(
        "fn loosens_unsafe_code() {}"
    )));
}

/// No file outside the engine's src/ffi/ uses or allows unsafe code: every
/// `.rs` file of the three crates' src/, tests/, examples/ and benches/ and
/// any build.rs, read as code (comments and literals aside, whatever the
/// spacing). The crates deny or forbid it as well; this keeps a file-level
/// allow from slipping past that.
#[test]
#[allow(clippy::panic, reason = "an unreadable file fails the test")]
fn unsafe_lives_only_in_ffi() {
    let engine = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let ffi = engine.join("src").join("ffi");
    let mut files = Vec::new();
    for krate in ["engine", "cli", "text"] {
        let root = engine.join("..").join(krate);
        assert!(root.join("Cargo.toml").is_file(), "no crate {krate}");
        for sub in ["src", "tests", "examples", "benches"] {
            let dir = root.join(sub);
            if std::fs::symlink_metadata(&dir).is_ok() {
                rust_files(&dir, &mut files);
            }
        }
        let build = root.join("build.rs");
        if std::fs::symlink_metadata(&build).is_ok() {
            files.push(build);
        }
    }
    assert!(files.len() > 150, "found only {} files", files.len());
    assert!(
        files.iter().any(|f| f.ends_with("tests/lints.rs"))
            && files
                .iter()
                .any(|f| f.ends_with("examples/text_fixture.rs")),
        "the tests and examples were not read"
    );
    let ffi = ffi
        .canonicalize()
        .unwrap_or_else(|e| panic!("{}: {e}", ffi.display()));
    let mut in_ffi = 0_usize;
    for f in &files {
        let text = std::fs::read_to_string(f)
            .unwrap_or_else(|e| panic!("{}: unreadable: {e}", f.display()));
        let code = code_only(&text);
        let inside = f.canonicalize().is_ok_and(|c| c.starts_with(&ffi));
        if inside {
            in_ffi = in_ffi.saturating_add(unsafe_tokens(&code));
            continue;
        }
        assert_eq!(unsafe_tokens(&code), 0, "{} uses unsafe", f.display());
        assert!(
            !loosens_unsafe_code(&code),
            "{} loosens the unsafe_code lint",
            f.display()
        );
    }
    assert!(in_ffi > 0, "the FFI's unsafe blocks were not found");
}
