//! Process shutdown signals and non-consuming TCP disconnect checks.

use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};

#[cfg(any(target_os = "linux", target_os = "macos"))]
use std::{io, os::fd::AsRawFd};

static SHUTDOWN_REQUESTED: AtomicBool = AtomicBool::new(false);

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
    for sig in [SIGINT, SIGTERM] {
        // SAFETY: sig names a catchable signal and on_signal has the C ABI with
        // static lifetime; it only touches a lock-free atomic and async-signal-safe
        // signal(SIG_DFL).
        if unsafe { signal(sig, handler) } == SIG_ERR {
            return Err(format!("signal {sig}: {}", io::Error::last_os_error()));
        }
    }
    Ok(())
}

/// Restore the default OS disposition (`SIG_DFL`) for SIGINT and SIGTERM.
#[cfg(any(target_os = "linux", target_os = "macos"))]
pub fn restore_default_shutdown_signals() {
    for sig in [SIGINT, SIGTERM] {
        // SAFETY: sig is catchable and SIG_DFL (0) restores the default action.
        unsafe {
            let _ = signal(sig, SIG_DFL);
        }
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
}
