//! The platform's dynamic loader: `dlopen`, `dlsym`, `dlerror` and
//! `dlclose` from the C library (glibc 2.34 and later, and macOS's
//! libSystem, carry them; no `-ldl`). A vendor runtime is opened by its
//! soname at run time, so nothing vendor-made is linked at build time.
//!
//! # Process-lifetime loading for the CUDA driver (no `dlclose`)
//!
//! Once `libcuda` is mapped, the driver's worker threads, its thread-local
//! context stacks and its `atexit` teardown have lifetimes Rust cannot
//! observe or drain, so a CUDA driver library is opened **resident**
//! ([`Library::open_resident`], [`Library::open_verified`]): its drop
//! releases only Rust-side state and never calls `dlclose`. HIP and Metal
//! keep [`Library::open`], closed on drop.

use core::ffi::{c_char, c_int, c_void};
use std::ffi::{CStr, CString};

use crate::limits::MESSAGE_BYTES;

#[cfg(unix)]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *mut c_char;
    fn dlclose(handle: *mut c_void) -> c_int;
}

/// `RTLD_NOW`: resolve every symbol at open, so a broken library fails here.
#[cfg(unix)]
const RTLD_NOW: c_int = 2;

/// `RTLD_LOCAL`: keep the library's symbols out of the global namespace
/// (glibc's `0`, its default, spelled out for the reader).
#[cfg(target_os = "linux")]
const RTLD_LOCAL: c_int = 0;

/// An open shared library, closed on drop unless it is resident.
#[derive(Debug)]
pub(crate) struct Library {
    handle: *mut c_void,
    /// Never `dlclose`d (the CUDA driver).
    resident: bool,
}

/// The loader's last message, clipped to `MESSAGE_BYTES`.
#[cfg(unix)]
fn last_error() -> String {
    // SAFETY: dlerror takes no arguments and returns either null or a
    // NUL-terminated string the loader owns until the next dl* call on this
    // thread; it is copied out at once below.
    let message = unsafe { dlerror() };
    if message.is_null() {
        return String::from("no message");
    }
    // SAFETY: non-null, so a NUL-terminated string (see above), read before
    // any other dl* call.
    let text = unsafe { CStr::from_ptr(message) }.to_string_lossy();
    text.chars().take(MESSAGE_BYTES).collect()
}

impl Library {
    /// Open `name` (a soname such as `libcuda.so.1`).
    #[cfg(unix)]
    pub(crate) fn open(name: &str) -> Result<Library, String> {
        let c = CString::new(name).map_err(|_| String::from("a NUL in the library's name"))?;
        // SAFETY: `c` is a NUL-terminated string that outlives the call;
        // dlopen runs the library's initialisers, which is the vendor
        // runtime's documented way to be loaded.
        let handle = unsafe { dlopen(c.as_ptr(), RTLD_NOW) };
        if handle.is_null() {
            Err(last_error())
        } else {
            Ok(Library {
                handle,
                resident: false,
            })
        }
    }

    /// [`Library::open`], kept mapped for the life of the process: its drop
    /// never calls `dlclose`.
    #[cfg(unix)]
    pub(crate) fn open_resident(name: &str) -> Result<Library, String> {
        let mut library = Library::open(name)?;
        library.resident = true;
        Ok(library)
    }

    /// No dynamic loader on this platform.
    #[cfg(not(unix))]
    pub(crate) fn open_resident(_name: &str) -> Result<Library, String> {
        Err(String::from("no dynamic loader on this platform"))
    }

    /// Open the driver library the crate's one verifier checked, by its
    /// canonical path, with `RTLD_NOW | RTLD_LOCAL`, resident. Taking the
    /// witness (never a path) means no safe function can hand `dlopen` an
    /// unverified path on the hardened route.
    #[cfg(target_os = "linux")]
    pub(crate) fn open_verified(
        verified: &crate::loader::VerifiedCudaLibrary,
    ) -> Result<Library, String> {
        use std::os::unix::ffi::OsStrExt as _;
        let path = verified.canonical_path();
        let c = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| String::from("a NUL in the library's path"))?;
        // SAFETY: `c` is a live NUL-terminated canonical absolute path the
        // verifier checked (owner, mode, ancestors, digest); the flags are
        // glibc's; the driver's initialisers run here, its documented load.
        let handle = unsafe { dlopen(c.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
        if handle.is_null() {
            Err(last_error())
        } else {
            Ok(Library {
                handle,
                resident: true,
            })
        }
    }

    /// No dynamic loader on this platform.
    #[cfg(not(unix))]
    pub(crate) fn open(_name: &str) -> Result<Library, String> {
        Err(String::from("no dynamic loader on this platform"))
    }

    /// The address of `symbol`, or `None`.
    #[cfg(unix)]
    pub(crate) fn symbol(&self, symbol: &CStr) -> Option<*mut c_void> {
        // SAFETY: the handle is live (closed only on drop) and `symbol` is
        // NUL-terminated.
        let p = unsafe { dlsym(self.handle, symbol.as_ptr()) };
        if p.is_null() { None } else { Some(p) }
    }

    /// No dynamic loader on this platform.
    #[cfg(not(unix))]
    pub(crate) fn symbol(&self, _symbol: &CStr) -> Option<*mut c_void> {
        None
    }
}

impl Drop for Library {
    #[cfg(unix)]
    fn drop(&mut self) {
        if self.resident {
            return;
        }
        // SAFETY: the handle came from dlopen and is closed once, here; every
        // function pointer taken from it lives in a value that holds this
        // Library and is dropped with it.
        unsafe {
            dlclose(self.handle);
        }
    }

    #[cfg(not(unix))]
    fn drop(&mut self) {}
}
