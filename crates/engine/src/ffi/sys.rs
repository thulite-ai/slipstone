//! Process shutdown signals and non-consuming TCP disconnect checks.

use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

#[cfg(any(target_os = "linux", target_os = "macos"))]
use std::{io, os::fd::AsRawFd};

static SHUTDOWN_REQUESTED: AtomicBool = AtomicBool::new(false);

#[cfg(any(target_os = "linux", target_os = "macos"))]
static PREV_SIGINT: AtomicUsize = AtomicUsize::new(SIG_DFL);
#[cfg(any(target_os = "linux", target_os = "macos"))]
static PREV_SIGTERM: AtomicUsize = AtomicUsize::new(SIG_DFL);

#[cfg(any(target_os = "linux", target_os = "macos"))]
const SIGINT: i32 = 2;
#[cfg(any(target_os = "linux", target_os = "macos"))]
const SIGTERM: i32 = 15;
#[cfg(any(target_os = "linux", target_os = "macos"))]
const SIG_DFL: usize = 0;
#[cfg(any(target_os = "linux", target_os = "macos"))]
const SIG_ERR: usize = usize::MAX;

#[cfg(any(target_os = "linux", target_os = "macos"))]
unsafe extern "C" {
    // POSIX signal takes a handler function pointer or SIG_DFL (0) and returns
    // the previous disposition or SIG_ERR (usize::MAX). Using usize admits all
    // standard sentinels and function pointers uniformly on 64-bit Unix.
    fn signal(sig: i32, handler: usize) -> usize;
    fn recv(fd: i32, buf: *mut core::ffi::c_void, len: usize, flags: i32) -> isize;
    fn geteuid() -> u32;
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
extern "C" fn on_signal(_: i32) {
    request_shutdown();
    // Restore default disposition so a second SIGINT/SIGTERM terminates a long
    // drain immediately instead of being ignored. POSIX guarantees signal() is
    // async-signal-safe.
    // SAFETY: SIGINT and SIGTERM are valid catchable signals and SIG_DFL (0) is
    // the standard default disposition sentinel.
    unsafe {
        let _ = signal(SIGINT, SIG_DFL);
        let _ = signal(SIGTERM, SIG_DFL);
    }
}

/// Install the process-wide SIGINT and SIGTERM graceful-shutdown handlers.
///
/// The first signal sets [`shutdown_requested`] and restores the OS default
/// disposition so a second signal exits immediately.
///
/// # Errors
///
/// A handler could not be installed on this platform.
#[cfg(any(target_os = "linux", target_os = "macos"))]
pub fn install_shutdown_signals() -> Result<(), String> {
    reset_shutdown_signal();
    let handler = on_signal as *const () as usize;
    // SAFETY: SIGINT is a catchable signal and on_signal has the C ABI with
    // static lifetime; it only touches a lock-free atomic and async-signal-safe
    // signal(SIG_DFL).
    let prev_int = unsafe { signal(SIGINT, handler) };
    if prev_int == SIG_ERR {
        return Err(format!("signal {SIGINT}: {}", io::Error::last_os_error()));
    }
    // SAFETY: same as SIGINT above.
    let prev_term = unsafe { signal(SIGTERM, handler) };
    if prev_term == SIG_ERR {
        let err = io::Error::last_os_error();
        // Roll back SIGINT so partial installation never leaks.
        // SAFETY: prev_int is the exact disposition returned by signal(SIGINT).
        unsafe {
            let _ = signal(SIGINT, prev_int);
        }
        return Err(format!("signal {SIGTERM}: {err}"));
    }
    PREV_SIGINT.store(prev_int, Ordering::Release);
    PREV_SIGTERM.store(prev_term, Ordering::Release);
    Ok(())
}

/// Restore the previously installed dispositions for SIGINT and SIGTERM.
#[cfg(any(target_os = "linux", target_os = "macos"))]
pub fn restore_default_shutdown_signals() {
    let prev_int = PREV_SIGINT.swap(SIG_DFL, Ordering::AcqRel);
    let prev_term = PREV_SIGTERM.swap(SIG_DFL, Ordering::AcqRel);
    // SAFETY: prev_int and prev_term are either SIG_DFL or the exact
    // dispositions returned by signal() during install_shutdown_signals().
    unsafe {
        let _ = signal(SIGINT, prev_int);
        let _ = signal(SIGTERM, prev_term);
    }
}

/// Install the process-wide SIGINT and SIGTERM handlers.
///
/// # Errors
///
/// This platform does not support these handlers.
#[cfg(not(any(target_os = "linux", target_os = "macos")))]
pub fn install_shutdown_signals() -> Result<(), String> {
    Err("shutdown signals are unavailable on this platform".to_owned())
}

/// Restore the default OS disposition (`SIG_DFL`) for SIGINT and SIGTERM.
#[cfg(not(any(target_os = "linux", target_os = "macos")))]
pub fn restore_default_shutdown_signals() {}

/// Whether shutdown was requested by a signal or by the process itself.
#[must_use]
pub fn shutdown_requested() -> bool {
    SHUTDOWN_REQUESTED.load(Ordering::Acquire)
}

/// Request shutdown. This only stores to a lock-free atomic.
pub fn request_shutdown() {
    SHUTDOWN_REQUESTED.store(true, Ordering::Release);
}

/// Clear the process-wide shutdown flag.
pub fn reset_shutdown_signal() {
    SHUTDOWN_REQUESTED.store(false, Ordering::Release);
}

/// Check whether the peer closed its sending side or the socket failed.
/// Peeking never consumes data or changes the socket's blocking mode.
#[must_use]
#[cfg(any(target_os = "linux", target_os = "macos"))]
pub fn peer_disconnected(stream: &TcpStream) -> bool {
    const MSG_PEEK: i32 = 0x2;
    #[cfg(target_os = "linux")]
    const MSG_DONTWAIT: i32 = 0x40;
    #[cfg(target_os = "macos")]
    const MSG_DONTWAIT: i32 = 0x80;

    let mut byte = 0_u8;
    // SAFETY: the borrowed stream keeps its fd open, byte is writable for
    // one byte, and these flags apply only to this recv call.
    let n = unsafe {
        recv(
            stream.as_raw_fd(),
            (&raw mut byte).cast(),
            1,
            MSG_PEEK | MSG_DONTWAIT,
        )
    };
    n == 0
        || (n < 0
            && !matches!(
                io::Error::last_os_error().kind(),
                io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted
            ))
}

/// Platforms without the per-call peek flags detect disconnects on writes.
#[must_use]
#[cfg(not(any(target_os = "linux", target_os = "macos")))]
pub const fn peer_disconnected(_stream: &TcpStream) -> bool {
    false
}

/// Resident and physical-footprint memory reported for the current process.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProcessMemory {
    /// Current resident set size in bytes, when available from the OS.
    pub rss_bytes: Option<u64>,
    /// macOS `ri_phys_footprint` in bytes (the Activity Monitor / jetsam
    /// footprint metric, including compressed & GPU-mapped private pages).
    pub phys_footprint_bytes: Option<u64>,
}

/// Read the current process's resident memory without spawning a subprocess.
#[must_use]
#[cfg(target_os = "linux")]
pub fn process_memory() -> ProcessMemory {
    let rss_bytes = std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| parse_linux_vm_rss_bytes(&s));
    ProcessMemory {
        rss_bytes,
        phys_footprint_bytes: None,
    }
}

#[cfg(any(target_os = "linux", test))]
fn parse_linux_vm_rss_bytes(status: &str) -> Option<u64> {
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return kb.checked_mul(1024);
        }
    }
    None
}

/// Read the current process's resident size and physical footprint via
/// `proc_pid_rusage(getpid(), RUSAGE_INFO_V2, &info)` (no subprocess spawn).
#[must_use]
#[cfg(target_os = "macos")]
pub fn process_memory() -> ProcessMemory {
    const RUSAGE_INFO_V2: core::ffi::c_int = 2;
    const RUSAGE_INFO_V2_SIZE: usize = 160;
    const RESIDENT_SIZE_OFFSET: usize = 64;
    const PHYS_FOOTPRINT_OFFSET: usize = 72;

    /// `struct rusage_info_v2` from macOS SDK `<sys/resource.h>`.
    #[repr(C)]
    #[derive(Default)]
    #[allow(
        clippy::struct_field_names,
        reason = "matches Apple SDK rusage_info_v2 field names"
    )]
    struct RusageInfoV2 {
        ri_uuid: [u8; 16],
        ri_user_time: u64,
        ri_system_time: u64,
        ri_pkg_idle_wkups: u64,
        ri_interrupt_wkups: u64,
        ri_pageins: u64,
        ri_wired_size: u64,
        ri_resident_size: u64,
        ri_phys_footprint: u64,
        ri_proc_start_abstime: u64,
        ri_proc_exit_abstime: u64,
        ri_child_user_time: u64,
        ri_child_system_time: u64,
        ri_child_pkg_idle_wkups: u64,
        ri_child_interrupt_wkups: u64,
        ri_child_pageins: u64,
        ri_child_elapsed_abstime: u64,
        ri_diskio_bytesread: u64,
        ri_diskio_byteswritten: u64,
    }

    const _: () = assert!(size_of::<RusageInfoV2>() == RUSAGE_INFO_V2_SIZE);
    const _: () =
        assert!(core::mem::offset_of!(RusageInfoV2, ri_resident_size) == RESIDENT_SIZE_OFFSET);
    const _: () =
        assert!(core::mem::offset_of!(RusageInfoV2, ri_phys_footprint) == PHYS_FOOTPRINT_OFFSET);

    unsafe extern "C" {
        fn proc_pid_rusage(
            pid: core::ffi::c_int,
            flavor: core::ffi::c_int,
            buffer: *mut core::ffi::c_void,
        ) -> core::ffi::c_int;
    }

    let Ok(pid) = core::ffi::c_int::try_from(std::process::id()) else {
        return ProcessMemory::default();
    };
    let mut info = RusageInfoV2::default();
    // SAFETY: `info` is a stack-allocated `RusageInfoV2` matching macOS's
    // `struct rusage_info_v2` (160 bytes) for `RUSAGE_INFO_V2`, and `pid` is
    // this process's own ID.
    let rc = unsafe {
        proc_pid_rusage(
            pid,
            RUSAGE_INFO_V2,
            (&raw mut info).cast::<core::ffi::c_void>(),
        )
    };
    if rc == 0 {
        ProcessMemory {
            rss_bytes: Some(info.ri_resident_size),
            phys_footprint_bytes: Some(info.ri_phys_footprint),
        }
    } else {
        ProcessMemory::default()
    }
}

/// Process memory telemetry is unavailable on unsupported platforms.
#[must_use]
#[cfg(not(any(target_os = "linux", target_os = "macos")))]
pub const fn process_memory() -> ProcessMemory {
    ProcessMemory {
        rss_bytes: None,
        phys_footprint_bytes: None,
    }
}

/// Return the effective user ID of the running process on Unix platforms.
#[must_use]
#[cfg(any(target_os = "linux", target_os = "macos"))]
pub fn effective_uid() -> u32 {
    // SAFETY: POSIX `geteuid()` takes no arguments, has no preconditions, and never fails.
    unsafe { geteuid() }
}

/// Open an existing regular file or directory read-only without following a final
/// symlink (`O_NOFOLLOW`) and without blocking on a planted FIFO (`O_NONBLOCK`),
/// preventing symlink-swap TOCTOU and FIFO-hang attacks.
///
/// # Errors
///
/// Returns an [`std::io::Error`] if `path` does not exist, is a symlink (`ELOOP`),
/// or cannot be opened read-only.
#[cfg(any(
    all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ),
    target_os = "macos"
))]
pub fn open_nofollow_readonly(path: &std::path::Path) -> io::Result<std::fs::File> {
    use std::os::unix::fs::OpenOptionsExt as _;
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    const FLAGS: i32 = 0o100_000 | 0o4000; // O_NOFOLLOW (0x8000) | O_NONBLOCK (0x800) (linux-aarch64)
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    const FLAGS: i32 = 0o400_000 | 0o4000; // O_NOFOLLOW (0x20000) | O_NONBLOCK (0x800) (linux-x86_64)
    #[cfg(target_os = "macos")]
    const FLAGS: i32 = 0x0100 | 0x0004; // O_NOFOLLOW | O_NONBLOCK (darwin)

    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(FLAGS)
        .open(path)
}

/// Open an existing file read-only on platforms without pinned `O_NOFOLLOW` constants.
///
/// # Errors
///
/// Returns an [`std::io::Error`] if `path` is a symlink or cannot be opened.
#[cfg(not(any(
    all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ),
    target_os = "macos"
)))]
pub fn open_nofollow_readonly(path: &std::path::Path) -> std::io::Result<std::fs::File> {
    let meta = std::fs::symlink_metadata(path)?;
    if meta.file_type().is_symlink() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "refusing to follow symlink",
        ));
    }
    std::fs::File::open(path)
}

/// Open a directory read-only and call `sync_all()` so an atomic rename inside
/// it is durable on disk.
///
/// # Errors
///
/// Returns an [`io::Error`] if `dir` cannot be opened without following symlinks
/// or if `sync_all` fails.
#[cfg(any(target_os = "linux", target_os = "macos"))]
pub fn sync_dir(dir: &std::path::Path) -> io::Result<()> {
    let f = open_nofollow_readonly(dir)?;
    f.sync_all()
}

/// Directory fsync is a no-op on non-Unix platforms.
///
/// # Errors
///
/// Never fails on non-Unix targets.
#[cfg(not(any(target_os = "linux", target_os = "macos")))]
pub fn sync_dir(_dir: &std::path::Path) -> std::io::Result<()> {
    Ok(())
}

#[cfg(all(test, any(target_os = "linux", target_os = "macos")))]
mod tests {
    #![allow(clippy::unwrap_used, reason = "loopback and signal test fixtures")]

    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    unsafe extern "C" {
        fn raise(sig: i32) -> i32;
    }

    #[test]
    fn shutdown_flag_can_be_set_and_reset() {
        reset_shutdown_signal();
        assert!(!shutdown_requested());
        for sig in [SIGINT, SIGTERM] {
            use crate::inkling2::serve::{Control, ShutdownWatcher};

            let (tx, rx) = mpsc::channel();
            // ShutdownWatcher::spawn installs the handlers and Drop restores SIG_DFL.
            let watcher = ShutdownWatcher::spawn(tx).unwrap();
            // SAFETY: both signals now have the process's flag-only handler.
            assert_eq!(unsafe { raise(sig) }, 0);
            assert!(shutdown_requested());
            assert!(matches!(
                rx.recv_timeout(Duration::from_secs(2)),
                Ok(Control::Shutdown)
            ));
            // Confirm on_signal restored SIG_DFL so a second signal would exit.
            // SAFETY: re-installing SIG_DFL returns the current disposition.
            assert_eq!(unsafe { signal(sig, SIG_DFL) }, SIG_DFL);
            drop(watcher);
            reset_shutdown_signal();
            assert!(!shutdown_requested());
        }
        request_shutdown();
        assert!(shutdown_requested());
        reset_shutdown_signal();
        restore_default_shutdown_signals();
    }

    #[test]
    fn peek_sees_fin_and_leaves_pending_bytes_in_place() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut peer = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut stream, _) = listener.accept().unwrap();
        assert!(!peer_disconnected(&stream));
        peer.write_all(b"x").unwrap();
        drop(peer);
        assert!(!peer_disconnected(&stream));
        let mut byte = [0];
        stream.read_exact(&mut byte).unwrap();
        assert_eq!(byte, *b"x");
        let started = Instant::now();
        while !peer_disconnected(&stream) {
            assert!(started.elapsed() < Duration::from_secs(2));
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn process_memory_reports_nonzero_rss() {
        let m = process_memory();
        assert!(m.rss_bytes.is_some_and(|b| b > 0));
        #[cfg(target_os = "macos")]
        assert!(m.phys_footprint_bytes.is_some_and(|b| b > 0));
        assert_eq!(
            parse_linux_vm_rss_bytes("Name:\tslipstone\nVmRSS:\t   12345 kB\n"),
            Some(12_345 * 1024)
        );
    }
}
