//! `slipstone doctor`: what slipstone would run on, and whether it can.
//!
//! On Linux it opens the CUDA driver the way the runners do (the loader's
//! environment, ownership and mapping checks, then the SHA-256 of the file
//! it opened), lists each GPU, and compiles and runs one tiny kernel on the
//! first. On an Apple Silicon Mac it opens the Metal device and reports its
//! GPU family and memory.
#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "a command-line report"
)]

use std::process::ExitCode;

use slipstone_text::go_json::quote;

/// The PTX ISA and target every CUDA kernel is written for: the driver must
/// accept PTX 7.8 (CUDA 11.8 or newer) and the GPU must be compute
/// capability 8.0 (Ampere) or newer.
#[cfg(target_os = "linux")]
const PTX_DRIVER_MIN: i32 = 11_080;
#[cfg(target_os = "linux")]
const COMPUTE_MIN: (i32, i32) = (8, 0);

/// One report line: `name`, the value, and whether it is fine.
struct Check {
    name: String,
    value: String,
    ok: bool,
}

fn check(name: impl Into<String>, value: impl Into<String>, ok: bool) -> Check {
    Check {
        name: name.into(),
        value: value.into(),
        ok,
    }
}

#[cfg(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
fn mib(bytes: u64) -> String {
    format!("{} MiB", bytes >> 20)
}

/// Write the checks as a Markdown table (and JSON to `out`); exit 0 when
/// every check is fine.
fn finish(backend: &str, checks: &[Check], out: Option<&str>) -> ExitCode {
    let ok = checks.iter().all(|c| c.ok);
    println!("| check | value | ok |\n|---|---|---|");
    for c in checks {
        println!(
            "| {} | {} | {} |",
            c.name,
            c.value.replace('|', "\\|"),
            if c.ok { "yes" } else { "**no**" }
        );
    }
    println!(
        "\n{backend}: {}",
        if ok {
            "ready"
        } else {
            "not ready (see the rows marked no; docs/troubleshooting.md lists common fixes, and CPU-only `slipstone trace` works without a GPU)"
        }
    );
    if let Some(path) = out {
        let rows: Vec<String> = checks
            .iter()
            .map(|c| {
                format!(
                    "{{\"check\":{},\"value\":{},\"ok\":{}}}",
                    quote(&c.name, false),
                    quote(&c.value, false),
                    c.ok
                )
            })
            .collect();
        let json = format!(
            "{{\"backend\":{},\"ready\":{ok},\"checks\":[{}]}}\n",
            quote(backend, false),
            rows.join(",")
        );
        if let Err(e) = std::fs::write(path, json) {
            eprintln!("slipstone doctor: --out {path}: {e}");
            return ExitCode::from(2);
        }
    }
    if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

/// `--cuda-driver` and `--out`.
fn parse(args: &[String]) -> Result<(Option<String>, Option<String>), String> {
    let (mut driver, mut out) = (None, None);
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        let v = it.next().ok_or_else(|| format!("{flag} needs a value"));
        match flag.as_str() {
            "--cuda-driver" => driver = Some(v?.clone()),
            "--out" => out = Some(v?.clone()),
            _ => return Err(format!("unknown argument {flag}")),
        }
    }
    Ok((driver, out))
}

pub(crate) fn main(args: &[String]) -> ExitCode {
    match parse(args) {
        Ok((driver, out)) => run(driver.as_deref(), out.as_deref()),
        Err(e) => {
            eprintln!(
                "slipstone doctor: {e}\nusage: slipstone doctor [--cuda-driver <path>] [--out <json>]"
            );
            ExitCode::from(2)
        }
    }
}

#[cfg(target_os = "linux")]
fn run(driver: Option<&str>, out: Option<&str>) -> ExitCode {
    let mut checks = Vec::new();
    checks.push(check(
        "CPU SIMD",
        slipstone_engine::ffi::simd::caps().summary(),
        true,
    ));
    cuda(driver, &mut checks);
    finish("CUDA", &checks, out)
}

#[cfg(target_os = "linux")]
#[allow(
    clippy::too_many_lines,
    reason = "one report, a row a check, in the order they depend on each other"
)]
fn cuda(driver: Option<&str>, checks: &mut Vec<Check>) {
    use slipstone_engine::ffi::cuda::{Arg, Cuda};
    use slipstone_engine::loader::{DRIVER_ENV, FORBIDDEN_LD_ENV_VARS, driver_path, hex};
    use slipstone_engine::param::{Access, Elem, ParamKind};

    let set: Vec<&str> = FORBIDDEN_LD_ENV_VARS
        .iter()
        .copied()
        .filter(|v| std::env::var_os(v).is_some())
        .collect();
    checks.push(check(
        "loader variables",
        if set.is_empty() {
            "none set".to_owned()
        } else {
            format!(
                "{} set: unset them, the driver open refuses them",
                set.join(", ")
            )
        },
        set.is_empty(),
    ));
    let path = driver.map_or_else(driver_path, std::path::PathBuf::from);
    let source = if driver.is_some() {
        "--cuda-driver"
    } else if std::env::var_os(DRIVER_ENV).is_some_and(|v| !v.is_empty()) {
        DRIVER_ENV
    } else {
        "searched"
    };
    let cuda = match Cuda::load_hardened(&path) {
        Ok(c) => c,
        Err(e) => {
            checks.push(check(
                "driver library",
                format!(
                    "{} ({source}): {e} (override with --cuda-driver or {DRIVER_ENV})",
                    path.display()
                ),
                false,
            ));
            return;
        }
    };
    if let Some(id) = cuda.identity() {
        checks.push(check(
            "driver library",
            format!("{} ({source}), {} bytes", id.path.display(), id.bytes),
            true,
        ));
        checks.push(check("driver SHA-256", hex(&id.sha256), true));
    }
    match cuda.driver_version() {
        Ok(v) => checks.push(check(
            "driver CUDA version",
            format!(
                "{}.{} (PTX 7.8 needs 11.8 or newer)",
                v.div_euclid(1000),
                v.rem_euclid(1000).div_euclid(10)
            ),
            v >= PTX_DRIVER_MIN,
        )),
        Err(e) => checks.push(check("driver CUDA version", e.to_string(), false)),
    }
    let count = match cuda.device_count() {
        Ok(n) => n,
        Err(e) => {
            checks.push(check("GPUs", e.to_string(), false));
            return;
        }
    };
    checks.push(check("GPUs", count.to_string(), count > 0));
    for i in 0..count {
        let Ok(device) = cuda.device(i) else {
            checks.push(check(format!("GPU {i}"), "would not open", false));
            continue;
        };
        let name = device.name().unwrap_or_else(|e| e.to_string());
        let cc = device.compute_capability().unwrap_or((0, 0));
        checks.push(check(
            format!("GPU {i}"),
            format!(
                "{name}, compute capability {}.{} (8.0 or newer)",
                cc.0, cc.1
            ),
            cc >= COMPUTE_MIN,
        ));
        if let Ok(total) = device.total_memory() {
            checks.push(check(
                format!("GPU {i} memory"),
                mib(u64::try_from(total).unwrap_or(u64::MAX)),
                true,
            ));
        }
        if i != 0 {
            continue;
        }
        let smoke = || -> Result<(u64, u32), slipstone_engine::Refusal> {
            let ctx = device.context()?;
            let (free, _) = ctx.memory()?;
            let module = ctx.module(SMOKE_PTX)?;
            let f = module.function(
                "slipstone_doctor",
                vec![
                    ParamKind::Buffer {
                        elem: Elem::U32,
                        access: Access::Write,
                    },
                    ParamKind::U32,
                ],
            )?;
            let buf = ctx.alloc(4)?;
            f.launch(1, 1, &[Arg::Buffer(&buf), Arg::U32(SMOKE_WORD)])?;
            ctx.synchronize()?;
            let mut word = [0u8; 4];
            buf.download(&mut word)?;
            Ok((
                u64::try_from(free).unwrap_or(u64::MAX),
                u32::from_le_bytes(word),
            ))
        };
        match smoke() {
            Ok((free, word)) => {
                checks.push(check("GPU 0 free memory", mib(free), true));
                checks.push(check(
                    "kernel JIT and launch",
                    if word == SMOKE_WORD {
                        "a PTX kernel compiled, ran and wrote its word".to_owned()
                    } else {
                        format!("the kernel wrote {word:#x}, not {SMOKE_WORD:#x}")
                    },
                    word == SMOKE_WORD,
                ));
            }
            Err(e) => checks.push(check("kernel JIT and launch", e.to_string(), false)),
        }
    }
}

/// The word the smoke kernel writes: a neutral bit pattern that reads as
/// no text (its first byte is a control character).
#[cfg(target_os = "linux")]
const SMOKE_WORD: u32 = 0x1357_2468;

/// One thread writes its second argument to its first.
#[cfg(target_os = "linux")]
const SMOKE_PTX: &str = "\
.version 7.8
.target sm_80
.address_size 64

.visible .entry slipstone_doctor(.param .u64 out, .param .u32 word)
{
    .reg .b64 %rd<3>;
    .reg .b32 %r<2>;
    ld.param.u64 %rd1, [out];
    ld.param.u32 %r1, [word];
    cvta.to.global.u64 %rd2, %rd1;
    st.global.u32 [%rd2], %r1;
    ret;
}
";

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn run(driver: Option<&str>, out: Option<&str>) -> ExitCode {
    use slipstone_engine::ffi::metal::Device;

    let mut checks = Vec::new();
    checks.push(check(
        "CPU SIMD",
        slipstone_engine::ffi::simd::caps().summary(),
        true,
    ));
    if driver.is_some() {
        checks.push(check("--cuda-driver", "CUDA is Linux only; ignored", true));
    }
    match Device::open() {
        Err(e) => checks.push(check("Metal device", e.to_string(), false)),
        Ok(d) => {
            checks.push(check(
                "Metal device",
                d.name().unwrap_or_else(|e| e.to_string()),
                true,
            ));
            match d.words() {
                Ok(w) => {
                    checks.push(check(
                        "GPU family",
                        format!(
                            "Apple {}, Metal {} (Metal 4 needed)",
                            w.apple_family, w.metal_family
                        ),
                        w.metal_family >= 4,
                    ));
                    checks.push(check(
                        "unified memory",
                        w.unified_memory.to_string(),
                        w.unified_memory,
                    ));
                    checks.push(check("working set", mib(w.working_set), true));
                    checks.push(check("largest buffer", mib(w.max_buffer_length), true));
                    checks.push(check(
                        "threadgroup memory",
                        format!("{} bytes", w.threadgroup_memory),
                        true,
                    ));
                }
                Err(e) => checks.push(check("GPU family", e.to_string(), false)),
            }
            checks.push(check("kernel math", d.math(), true));
        }
    }
    finish("Metal", &checks, out)
}

#[cfg(not(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64"))))]
fn run(_driver: Option<&str>, out: Option<&str>) -> ExitCode {
    finish(
        "none",
        &[check(
            "backend",
            "slipstone runs on Linux with an NVIDIA GPU or on an Apple Silicon Mac",
            false,
        )],
        out,
    )
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "test assertions")]
mod tests {
    use super::parse;

    #[test]
    fn flags() {
        let a: Vec<String> = ["--cuda-driver", "/x/libcuda.so.1", "--out", "d.json"]
            .iter()
            .map(|s| (*s).to_owned())
            .collect();
        assert_eq!(
            parse(&a).unwrap(),
            (
                Some("/x/libcuda.so.1".to_owned()),
                Some("d.json".to_owned())
            )
        );
        assert!(parse(&["--nope".to_owned()]).is_err());
        assert!(parse(&["--out".to_owned()]).is_err());
    }

    /// The smoke kernel's word is a plain bit pattern: it holds a byte that
    /// is no printable character, so in neither order is it four letters.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_smoke_word_spells_nothing() {
        assert_eq!(super::SMOKE_WORD, 0x1357_2468);
        for bytes in [
            super::SMOKE_WORD.to_be_bytes(),
            super::SMOKE_WORD.to_le_bytes(),
        ] {
            assert!(bytes.iter().any(|b| !b.is_ascii_graphic()), "{bytes:?}");
        }
        assert!(super::SMOKE_PTX.contains("st.global.u32 [%rd2], %r1;"));
    }
}
