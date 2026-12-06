//! The CUDA driver library's one verifier, in safe Rust over `std`: the
//! loader-variable refusals, path hardening, ownership and mode checks over
//! the file and every ancestor, a streaming FIPS 180-4 SHA-256 digest
//! ([`crate::sha256`]), and the `/proc/self/maps` checks before and after
//! `dlopen`.
//!
//! Its only consumer is `ffi/dl.rs`'s `Library::open_verified`, which takes
//! nothing but a [`VerifiedCudaLibrary`], so no safe function in the crate
//! can hand an unverified path to `dlopen` on the hardened path.
//!
//! # What this defends against, and what it does not
//!
//! It refuses a **hijacked load**: `LD_PRELOAD`, `LD_LIBRARY_PATH` or
//! `LD_AUDIT` in the environment, a relative or dotted path, a library or
//! ancestor directory another user can write, a `libcuda` already mapped
//! before the open, or one mapped afterwards from a path other than the
//! verified file. It records the digest of the bytes it hashed; it does
//! **not** pin a digest (a driver update legitimately changes it), and it
//! does not defend against root or this process's own user rewriting the
//! file between hash and map: whoever can write it as this user can replace
//! the engine itself.
#![forbid(unsafe_code)]

use std::fs::File;
use std::io::Read as _;
use std::os::unix::ffi::OsStrExt as _;
use std::os::unix::fs::MetadataExt as _;
use std::path::{Path, PathBuf};

use crate::sha256::Sha256;

use crate::Refusal;

/// Where Arch Linux installs the driver library; the first of
/// [`DRIVER_PATHS`].
pub const DEFAULT_DRIVER_PATH: &str = "/usr/lib/libcuda.so.1";

/// Where distributions' NVIDIA packages install the driver library, in the
/// order [`driver_path`] tries them: Arch, Debian and Ubuntu, Fedora and
/// RHEL, 64-bit Arm Ubuntu, WSL 2, NixOS.
pub const DRIVER_PATHS: &[&str] = &[
    DEFAULT_DRIVER_PATH,
    "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
    "/usr/lib64/libcuda.so.1",
    "/usr/lib/aarch64-linux-gnu/libcuda.so.1",
    "/usr/lib/wsl/lib/libcuda.so.1",
    "/run/opengl-driver/lib/libcuda.so.1",
];

/// The environment variable that names the driver library to open instead
/// (an absolute path; it is verified like any other).
pub const DRIVER_ENV: &str = "SLIPSTONE_CUDA_DRIVER";

/// The driver library to open: [`DRIVER_ENV`] when set, else the first of
/// [`DRIVER_PATHS`] that exists, else [`DEFAULT_DRIVER_PATH`] (whose open
/// then reports the missing file).
#[must_use]
pub fn driver_path() -> PathBuf {
    if let Some(p) = std::env::var_os(DRIVER_ENV).filter(|p| !p.is_empty()) {
        return PathBuf::from(p);
    }
    DRIVER_PATHS
        .iter()
        .map(Path::new)
        .find(|p| p.exists())
        .unwrap_or(Path::new(DEFAULT_DRIVER_PATH))
        .to_path_buf()
}

/// Loader variables that let another library into, or redirect the
/// dependencies of, the driver's `dlopen`; any of them set (even empty)
/// refuses the open.
pub const FORBIDDEN_LD_ENV_VARS: &[&str] = &["LD_PRELOAD", "LD_LIBRARY_PATH", "LD_AUDIT"];

/// The file-name prefix of the NVIDIA driver library's images.
const LIBCUDA_PREFIX: &[u8] = b"libcuda.so";

/// Streaming read size for the digest (1 MiB).
const HASH_READ_CHUNK_BYTES: usize = 1 << 20;

/// Group- and other-write permission bits.
const GROUP_OTHER_WRITE: u32 = 0o022;

fn refuse(check: &'static str, detail: impl Into<String>) -> Refusal {
    Refusal::Loader {
        check,
        detail: detail.into(),
    }
}

/// The facts about one file or directory that the trust checks read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FileFacts {
    pub(crate) is_file: bool,
    pub(crate) is_dir: bool,
    pub(crate) mode: u32,
    pub(crate) uid: u32,
    pub(crate) dev: u64,
    pub(crate) ino: u64,
    pub(crate) len: u64,
    pub(crate) mtime: i64,
    pub(crate) mtime_nsec: i64,
}

impl FileFacts {
    fn from_metadata(m: &std::fs::Metadata) -> Self {
        Self {
            is_file: m.is_file(),
            is_dir: m.is_dir(),
            mode: m.mode(),
            uid: m.uid(),
            dev: m.dev(),
            ino: m.ino(),
            len: m.len(),
            mtime: m.mtime(),
            mtime_nsec: m.mtime_nsec(),
        }
    }

    /// Same file, same size, same modification time.
    fn same_content_identity(&self, other: &Self) -> bool {
        self.dev == other.dev
            && self.ino == other.ino
            && self.len == other.len
            && self.mtime == other.mtime
            && self.mtime_nsec == other.mtime_nsec
    }
}

/// `stat(2)` (following links) of `path`.
fn stat(path: &Path) -> Result<FileFacts, Refusal> {
    std::fs::metadata(path)
        .map(|m| FileFacts::from_metadata(&m))
        .map_err(|e| refuse("stat", format!("{}: {e}", path.display())))
}

/// A driver library that passed every check before `dlopen`, with the
/// digest of the bytes hashed. Constructed only by
/// [`verify_driver_library`]; `Library::open_verified` takes nothing else.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerifiedCudaLibrary {
    canonical: PathBuf,
    sha256: [u8; 32],
    len: u64,
}

impl VerifiedCudaLibrary {
    /// The canonical path `dlopen` is given.
    #[must_use]
    pub fn canonical_path(&self) -> &Path {
        &self.canonical
    }

    /// SHA-256 of the bytes hashed.
    #[must_use]
    pub const fn sha256(&self) -> &[u8; 32] {
        &self.sha256
    }

    /// The library's size in bytes.
    #[must_use]
    pub const fn len(&self) -> u64 {
        self.len
    }

    /// Whether the library was empty (never, for a real driver).
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Refuse if any [`FORBIDDEN_LD_ENV_VARS`] entry is set, as `is_set` says.
pub(crate) fn check_ld_env_with(is_set: impl Fn(&str) -> bool) -> Result<(), Refusal> {
    for &var in FORBIDDEN_LD_ENV_VARS {
        if is_set(var) {
            return Err(refuse(
                "loader environment",
                format!("refusing to load the driver while {var} is set"),
            ));
        }
    }
    Ok(())
}

/// [`check_ld_env_with`] over this process's environment.
pub(crate) fn check_ld_env() -> Result<(), Refusal> {
    check_ld_env_with(|var| std::env::var_os(var).is_some())
}

/// Refuse a relative path or one with any `.` or `..` segment (checked on
/// the raw bytes: `Path::components` silently drops interior `.`).
pub(crate) fn check_lexical(requested: &Path) -> Result<(), Refusal> {
    if !requested.is_absolute() {
        return Err(refuse(
            "absolute path",
            format!("{} is relative", requested.display()),
        ));
    }
    let dotted = requested
        .as_os_str()
        .as_bytes()
        .split(|&b| b == b'/')
        .any(|segment| segment == b"." || segment == b"..");
    if dotted {
        return Err(refuse(
            "no dot segments",
            format!("{} has a . or .. segment", requested.display()),
        ));
    }
    Ok(())
}

/// Refuse `facts` if group or others may write it, or if neither root nor
/// `euid` owns it.
pub(crate) fn check_trust(path: &Path, facts: &FileFacts, euid: u32) -> Result<(), Refusal> {
    if facts.mode & GROUP_OTHER_WRITE != 0 {
        return Err(refuse(
            "not writable by others",
            format!(
                "{} has mode {:o} (group or other may write)",
                path.display(),
                facts.mode & 0o7777
            ),
        ));
    }
    if facts.uid != 0 && facts.uid != euid {
        return Err(refuse(
            "trusted owner",
            format!(
                "{} is owned by uid {}, neither root nor this user",
                path.display(),
                facts.uid
            ),
        ));
    }
    Ok(())
}

/// Check the canonical file and every ancestor directory up to `/` with
/// `stat_fn`, returning the file's facts.
pub(crate) fn check_chain(
    canonical: &Path,
    euid: u32,
    stat_fn: &impl Fn(&Path) -> Result<FileFacts, Refusal>,
) -> Result<FileFacts, Refusal> {
    let file = stat_fn(canonical)?;
    if !file.is_file {
        return Err(refuse(
            "regular file",
            format!("{} is not a regular file", canonical.display()),
        ));
    }
    check_trust(canonical, &file, euid)?;
    for ancestor in canonical.ancestors().skip(1) {
        let facts = stat_fn(ancestor)?;
        if !facts.is_dir {
            return Err(refuse(
                "ancestor directory",
                format!("{} is not a directory", ancestor.display()),
            ));
        }
        check_trust(ancestor, &facts, euid)?;
    }
    Ok(file)
}

/// The effective uid from the `Uid:` line of a `/proc/<pid>/status` text
/// (real, effective, saved, filesystem).
pub(crate) fn parse_effective_uid(status: &str) -> Option<u32> {
    let line = status.lines().find(|l| l.starts_with("Uid:"))?;
    line.split_whitespace().nth(2)?.parse().ok()
}

/// This process's effective uid, from `/proc/self/status` (no `geteuid`
/// FFI).
fn effective_uid() -> Result<u32, Refusal> {
    let status = std::fs::read_to_string("/proc/self/status")
        .map_err(|e| refuse("effective uid", format!("/proc/self/status: {e}")))?;
    parse_effective_uid(&status).ok_or_else(|| {
        refuse(
            "effective uid",
            "no effective uid on the Uid: line of /proc/self/status",
        )
    })
}

/// Stream `path` through SHA-256, refusing if the open file is not the one
/// `expected` describes or if it changed while being read.
pub(crate) fn hash_file(path: &Path, expected: &FileFacts) -> Result<[u8; 32], Refusal> {
    let io = |what: &'static str| move |e: std::io::Error| refuse("digest", format!("{what}: {e}"));
    let mut file = File::open(path).map_err(io("open"))?;
    let before = FileFacts::from_metadata(&file.metadata().map_err(io("fstat"))?);
    if !before.same_content_identity(expected) {
        return Err(refuse(
            "unchanged while hashed",
            format!("{} is not the file that was checked", path.display()),
        ));
    }
    let mut hasher = Sha256::new();
    let mut buf = vec![0_u8; HASH_READ_CHUNK_BYTES];
    loop {
        let n = file.read(&mut buf).map_err(io("read"))?;
        if n == 0 {
            break;
        }
        hasher.update(buf.get(..n).unwrap_or_default());
    }
    let after = FileFacts::from_metadata(&file.metadata().map_err(io("fstat"))?);
    if !after.same_content_identity(&before) {
        return Err(refuse(
            "unchanged while hashed",
            format!("{} changed while it was hashed", path.display()),
        ));
    }
    Ok(hasher.finalize())
}

/// Every check before `dlopen`, in order: lexical, canonicalize, the file
/// and its ancestors, the digest.
///
/// # Errors
///
/// `Loader` naming the first check that failed.
pub fn verify_driver_library(requested: &Path) -> Result<VerifiedCudaLibrary, Refusal> {
    check_lexical(requested)?;
    let canonical = std::fs::canonicalize(requested)
        .map_err(|e| refuse("canonical path", format!("{}: {e}", requested.display())))?;
    let euid = effective_uid()?;
    let facts = check_chain(&canonical, euid, &stat)?;
    let sha256 = hash_file(&canonical, &facts)?;
    Ok(VerifiedCudaLibrary {
        canonical,
        sha256,
        len: facts.len,
    })
}

/// The path of every file-backed mapping in a `/proc/<pid>/maps` text (the
/// sixth field to the end of the line; anonymous and pseudo mappings such
/// as `[heap]` are skipped).
pub(crate) fn parse_mapped_paths(maps: &str) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = Vec::new();
    for line in maps.lines() {
        let mut rest = line;
        let mut fields = 0_usize;
        while fields < 5 {
            rest = rest.trim_start();
            let Some(end) = rest.find(char::is_whitespace) else {
                rest = "";
                break;
            };
            rest = rest.get(end..).unwrap_or_default();
            fields = fields.saturating_add(1);
        }
        let path = rest.trim();
        if path.starts_with('/') {
            let path = PathBuf::from(path);
            if !out.contains(&path) {
                out.push(path);
            }
        }
    }
    out
}

fn is_libcuda(path: &Path) -> bool {
    path.file_name()
        .is_some_and(|name| name.as_bytes().starts_with(LIBCUDA_PREFIX))
}

/// Refuse if any `libcuda.so*` image is already mapped.
pub(crate) fn check_not_mapped(mapped: &[PathBuf]) -> Result<(), Refusal> {
    match mapped.iter().find(|p| is_libcuda(p)) {
        Some(path) => Err(refuse(
            "not already mapped",
            format!("{} is mapped before the verified open", path.display()),
        )),
        None => Ok(()),
    }
}

/// Refuse unless `canonical` is mapped and every mapped `libcuda.so*` image
/// is `canonical`.
pub(crate) fn check_mapped_only_from(mapped: &[PathBuf], canonical: &Path) -> Result<(), Refusal> {
    if let Some(found) = mapped
        .iter()
        .find(|p| is_libcuda(p) && p.as_path() != canonical)
    {
        return Err(refuse(
            "mapped only from the verified file",
            format!(
                "{} is mapped beside the verified {}",
                found.display(),
                canonical.display()
            ),
        ));
    }
    if !mapped.iter().any(|p| p.as_path() == canonical) {
        return Err(refuse(
            "mapped only from the verified file",
            format!("the verified {} is not mapped", canonical.display()),
        ));
    }
    Ok(())
}

/// This process's file-backed mappings, from `/proc/self/maps`.
pub(crate) fn mapped_paths() -> Result<Vec<PathBuf>, Refusal> {
    let maps = std::fs::read_to_string("/proc/self/maps")
        .map_err(|e| refuse("process mappings", format!("/proc/self/maps: {e}")))?;
    Ok(parse_mapped_paths(&maps))
}

/// Lower-case hexadecimal of `bytes`.
#[must_use]
pub fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len().saturating_mul(2));
    for &b in bytes {
        out.push(char::from(
            DIGITS.get(usize::from(b >> 4)).copied().unwrap_or(b'0'),
        ));
        out.push(char::from(
            DIGITS.get(usize::from(b & 0xf)).copied().unwrap_or(b'0'),
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::unwrap_used,
        clippy::panic,
        clippy::indexing_slicing,
        reason = "test"
    )]

    use super::*;

    fn facts(is_dir: bool, mode: u32, uid: u32) -> FileFacts {
        FileFacts {
            is_file: !is_dir,
            is_dir,
            mode,
            uid,
            dev: 1,
            ino: 2,
            len: 3,
            mtime: 4,
            mtime_nsec: 5,
        }
    }

    fn check_of(r: Result<impl core::fmt::Debug, Refusal>) -> &'static str {
        match r {
            Err(Refusal::Loader { check, .. }) => check,
            other => panic!("not a loader refusal: {other:?}"),
        }
    }

    #[test]
    fn ld_environment_hijack_variables_are_refused() {
        for var in ["LD_PRELOAD", "LD_LIBRARY_PATH", "LD_AUDIT"] {
            let r = check_ld_env_with(|v| v == var);
            assert_eq!(check_of(r.clone()), "loader environment");
            let Err(Refusal::Loader { detail, .. }) = r else {
                panic!("refused")
            };
            assert!(detail.contains(var), "{detail}");
        }
        assert!(check_ld_env_with(|v| v == "LD_BIND_NOW").is_ok());
        assert!(check_ld_env_with(|_| false).is_ok());
    }

    #[test]
    fn relative_and_dotted_paths_are_refused() {
        assert_eq!(
            check_of(check_lexical(Path::new("libcuda.so.1"))),
            "absolute path"
        );
        for p in [
            "/usr/lib/./libcuda.so.1",
            "/usr/lib/../lib/libcuda.so.1",
            "/usr/./lib/libcuda.so.1",
            "/usr/lib/libcuda.so.1/.",
        ] {
            assert_eq!(
                check_of(check_lexical(Path::new(p))),
                "no dot segments",
                "{p}"
            );
        }
        assert!(check_lexical(Path::new("/usr/lib/libcuda.so.1")).is_ok());
        assert!(check_lexical(Path::new("/usr/lib/..libcuda.so.1")).is_ok());
    }

    #[test]
    fn writable_or_foreign_files_and_ancestors_are_refused() {
        let p = Path::new("/x");
        assert!(check_trust(p, &facts(false, 0o100_755, 0), 1000).is_ok());
        assert!(check_trust(p, &facts(false, 0o100_755, 1000), 1000).is_ok());
        assert_eq!(
            check_of(check_trust(p, &facts(false, 0o100_775, 0), 1000)),
            "not writable by others"
        );
        assert_eq!(
            check_of(check_trust(p, &facts(false, 0o100_757, 0), 1000)),
            "not writable by others"
        );
        assert_eq!(
            check_of(check_trust(p, &facts(false, 0o100_755, 7), 1000)),
            "trusted owner"
        );
        let lib = Path::new("/usr/lib/libcuda.so.1");
        let good = |path: &Path| -> Result<FileFacts, Refusal> {
            Ok(if path == lib {
                facts(false, 0o100_755, 0)
            } else {
                facts(true, 0o40_755, 0)
            })
        };
        assert!(check_chain(lib, 1000, &good).is_ok());
        let open_dir = |path: &Path| -> Result<FileFacts, Refusal> {
            Ok(if path == lib {
                facts(false, 0o100_755, 0)
            } else if path == Path::new("/usr") {
                facts(true, 0o40_777, 0)
            } else {
                facts(true, 0o40_755, 0)
            })
        };
        assert_eq!(
            check_of(check_chain(lib, 1000, &open_dir)),
            "not writable by others"
        );
        let dir_as_lib = |_: &Path| -> Result<FileFacts, Refusal> { Ok(facts(true, 0o40_755, 0)) };
        assert_eq!(
            check_of(check_chain(lib, 1000, &dir_as_lib)),
            "regular file"
        );
    }

    #[test]
    fn status_and_maps_parse() {
        let status = "Name:\tx\nUid:\t1000\t1001\t1002\t1003\nGid:\t1\t1\t1\t1\n";
        assert_eq!(parse_effective_uid(status), Some(1001));
        assert_eq!(parse_effective_uid("Name:\tx\n"), None);
        let maps = "7f00-7f01 r-xp 00000000 103:02 123 /usr/lib/libcuda.so.620.73.04\n\
                    7f01-7f02 r--p 00001000 103:02 123 /usr/lib/libcuda.so.620.73.04\n\
                    7f02-7f03 rw-p 00000000 00:00 0 \n\
                    7f03-7f04 rw-p 00000000 00:00 0 [heap]\n\
                    7f04-7f05 r-xp 00000000 103:02 9 /usr/lib/lib with space.so\n";
        let paths = parse_mapped_paths(maps);
        assert_eq!(
            paths,
            vec![
                PathBuf::from("/usr/lib/libcuda.so.620.73.04"),
                PathBuf::from("/usr/lib/lib with space.so")
            ]
        );
        assert_eq!(check_of(check_not_mapped(&paths)), "not already mapped");
        assert!(check_not_mapped(&paths[1..]).is_ok());
        let canonical = Path::new("/usr/lib/libcuda.so.620.73.04");
        assert!(check_mapped_only_from(&paths, canonical).is_ok());
        let shadow = [
            PathBuf::from("/usr/lib/libcuda.so.620.73.04"),
            PathBuf::from("/tmp/evil/libcuda.so.1"),
        ];
        assert_eq!(
            check_of(check_mapped_only_from(&shadow, canonical)),
            "mapped only from the verified file"
        );
        assert_eq!(
            check_of(check_mapped_only_from(&paths[1..], canonical)),
            "mapped only from the verified file"
        );
    }

    #[test]
    fn digest_matches_fips_and_refuses_a_changed_identity() {
        let dir = std::env::temp_dir().join(format!("slipstone-loader-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("abc.bin");
        std::fs::write(&file, b"abc").unwrap();
        let f = stat(&file).unwrap();
        assert_eq!(
            hex(&hash_file(&file, &f).unwrap()),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let mut moved = f;
        moved.ino = moved.ino.wrapping_add(1);
        assert_eq!(check_of(hash_file(&file, &moved)), "unchanged while hashed");
        std::fs::remove_file(&file).unwrap();
        std::fs::remove_dir(&dir).unwrap();
    }
}
