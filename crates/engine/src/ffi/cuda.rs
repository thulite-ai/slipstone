//! The CUDA driver API, opened from `libcuda.so.1` at run time (never
//! linked at build time), and the owning types that make it safe to call.
//!
//! Every entry point is the ABI symbol `cuda.h` (CUDA 13.4) maps its name to
//! (`cuMemAlloc` is `cuMemAlloc_v2`, and so on); each returns a `CUresult`,
//! and every non-zero one becomes a [`Refusal::Driver`] naming the call and
//! the code. No Rust function is ever handed to the driver, so no panic can
//! cross the boundary.
//!
//! Soundness rests on ownership: a handle lives only inside the type that
//! created it ([`Context`], [`Buffer`], [`Module`], [`Function`], [`Event`],
//! [`Stream`], [`GraphExec`]), is released once in its `Drop`, and each
//! holds an `Rc` to what it needs alive (the library, its context, its
//! module). Host memory crosses only as a Rust slice whose length bounds the
//! copy, and a launch's argument block is built here from typed arguments
//! checked against the kernel's own parameter list. A kernel's device-side
//! fault is the driver's to report; it cannot reach host memory, since
//! nothing here maps any to the device.
//!
//! **The driver library is resident**: neither open ever `dlclose`s it
//! (`ffi/dl.rs`). [`Cuda::load_hardened`] opens it only after the safe
//! verifier in `loader.rs` (loader variables, path, owners and modes, a
//! SHA-256 digest, `/proc/self/maps` before and after).
//!
//! **The fault latch** (`latch.rs`, `LATCH-FREE-1`): every status passes
//! through the driver's [`FaultLatch`]; after a sticky code every call is
//! refused with [`Refusal::Poisoned`] before it reaches the driver, and
//! every `Drop` leaks its handle instead of freeing it. The latch also
//! counts live allocations and refuses allocations, synchronous copies,
//! synchronises and module loads while a stream captures.
//!
//! **Captures keep their inputs alive**: each launch recorded into a graph
//! clones an `Rc` of every buffer it names and of its module into the
//! capture, and the [`GraphExec`] holds them, so no captured address or
//! function is freed while the graph can replay.

use core::cell::RefCell;
use core::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::ffi::CString;
use std::rc::Rc;

use crate::limits::{DEVICE_NAME_BYTES, JIT_LOG_BYTES};
use crate::param::ParamKind;

use super::dl::Library;
use crate::latch::{Fault, FaultLatch};
use crate::{Refusal, codes};

thread_local! {
    /// Lab profiling only: while `Some`, every kernel launched on a stream that is
    /// not capturing gets a timed event recorded right after it, named for the
    /// kernel and its grid. Off unless [`launch_profile_begin`] is called; graph
    /// launches and captures never record.
    static LAUNCH_PROFILE: RefCell<Option<Vec<ProfiledLaunch>>> = const { RefCell::new(None) };
}

/// Start recording one timed event after each direct kernel launch on this thread.
pub fn launch_profile_begin() {
    LAUNCH_PROFILE.with(|p| *p.borrow_mut() = Some(Vec::new()));
}

/// One profiled launch: kernel name, grid, and an event recorded right after it.
pub type ProfiledLaunch = (&'static str, [u32; 3], Event);

/// Stop recording and return the profiled launches in launch order.
#[must_use]
pub fn launch_profile_take() -> Vec<ProfiledLaunch> {
    LAUNCH_PROFILE.with(|p| p.borrow_mut().take().unwrap_or_default())
}

#[cfg(not(target_endian = "little"))]
compile_error!("kernel argument slots assume a little-endian host");

type Handle = *mut c_void;
type Status = c_int;

/// The driver's soname.
const LIBRARY: &str = "libcuda.so.1";

/// `CU_JIT_ERROR_LOG_BUFFER` and `CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES`.
const JIT_ERROR_LOG: c_int = 5;
const JIT_ERROR_LOG_SIZE: c_int = 6;
/// `CU_FUNC_ATTRIBUTE_NUM_REGS`.
const FUNC_NUM_REGS: c_int = 4;
/// `CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES` (spilled and local bytes a thread).
const FUNC_LOCAL_SIZE_BYTES: c_int = 3;
/// `CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR` and `_MINOR`.
const COMPUTE_CAPABILITY_MAJOR: c_int = 75;
const COMPUTE_CAPABILITY_MINOR: c_int = 76;

struct Table {
    init: unsafe extern "C" fn(c_uint) -> Status,
    driver_get_version: unsafe extern "C" fn(*mut c_int) -> Status,
    device_get_count: unsafe extern "C" fn(*mut c_int) -> Status,
    device_get: unsafe extern "C" fn(*mut c_int, c_int) -> Status,
    device_get_name: unsafe extern "C" fn(*mut c_char, c_int, c_int) -> Status,
    device_get_attribute: unsafe extern "C" fn(*mut c_int, c_int, c_int) -> Status,
    device_total_mem: unsafe extern "C" fn(*mut usize, c_int) -> Status,
    primary_ctx_retain: unsafe extern "C" fn(*mut Handle, c_int) -> Status,
    primary_ctx_release: unsafe extern "C" fn(c_int) -> Status,
    ctx_set_current: unsafe extern "C" fn(Handle) -> Status,
    ctx_synchronize: unsafe extern "C" fn() -> Status,
    mem_alloc: unsafe extern "C" fn(*mut u64, usize) -> Status,
    mem_free: unsafe extern "C" fn(u64) -> Status,
    memcpy_htod: unsafe extern "C" fn(u64, *const c_void, usize) -> Status,
    memcpy_dtoh: unsafe extern "C" fn(*mut c_void, u64, usize) -> Status,
    mem_get_info: unsafe extern "C" fn(*mut usize, *mut usize) -> Status,
    module_load_data_ex: unsafe extern "C" fn(
        *mut Handle,
        *const c_void,
        c_uint,
        *mut c_int,
        *mut *mut c_void,
    ) -> Status,
    module_unload: unsafe extern "C" fn(Handle) -> Status,
    module_get_function: unsafe extern "C" fn(*mut Handle, Handle, *const c_char) -> Status,
    #[allow(clippy::type_complexity, reason = "cuLaunchKernel's own signature")]
    launch_kernel: unsafe extern "C" fn(
        Handle,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        Handle,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> Status,
    event_create: unsafe extern "C" fn(*mut Handle, c_uint) -> Status,
    event_record: unsafe extern "C" fn(Handle, Handle) -> Status,
    event_synchronize: unsafe extern "C" fn(Handle) -> Status,
    event_elapsed_time: unsafe extern "C" fn(*mut f32, Handle, Handle) -> Status,
    event_destroy: unsafe extern "C" fn(Handle) -> Status,
    func_get_attribute: unsafe extern "C" fn(*mut c_int, c_int, Handle) -> Status,
    stream_create: unsafe extern "C" fn(*mut Handle, c_uint) -> Status,
    stream_destroy: unsafe extern "C" fn(Handle) -> Status,
    stream_synchronize: unsafe extern "C" fn(Handle) -> Status,
    stream_begin_capture: unsafe extern "C" fn(Handle, c_int) -> Status,
    stream_end_capture: unsafe extern "C" fn(Handle, *mut Handle) -> Status,
    graph_instantiate: unsafe extern "C" fn(*mut Handle, Handle, u64) -> Status,
    graph_launch: unsafe extern "C" fn(Handle, Handle) -> Status,
    graph_exec_destroy: unsafe extern "C" fn(Handle) -> Status,
    graph_destroy: unsafe extern "C" fn(Handle) -> Status,
    /// The pinned staging and stream-ordering entry points: optional, so a
    /// driver without one still opens and only the call that needs it is
    /// refused ([`Refusal::Symbol`]).
    mem_alloc_host: Option<unsafe extern "C" fn(*mut *mut c_void, usize) -> Status>,
    mem_free_host: Option<unsafe extern "C" fn(*mut c_void) -> Status>,
    memcpy_htod_async: Option<unsafe extern "C" fn(u64, *const c_void, usize, Handle) -> Status>,
    memcpy_dtoh_async: Option<unsafe extern "C" fn(*mut c_void, u64, usize, Handle) -> Status>,
    stream_wait_event: Option<unsafe extern "C" fn(Handle, Handle, c_uint) -> Status>,
}

/// The first of `names` the library exports, as the function-pointer type
/// the caller names.
macro_rules! entry {
    ($lib:expr, $ty:ty, $($name:literal),+) => {{
        let mut found = None;
        $(
            if found.is_none() {
                found = $lib.symbol($name);
            }
        )+
        let first = [$($name),+][0].to_str().unwrap_or("?");
        match found {
            // SAFETY: the symbol is the CUDA driver API entry point `cuda.h`
            // (CUDA 13.4) declares with exactly this signature (checked by
            // hand against the header, one line per entry in this table);
            // the pointer stays valid while the Library it came from is
            // open, and Driver keeps both together (the library is resident).
            Some(p) => unsafe { core::mem::transmute::<*mut c_void, $ty>(p) },
            None => return Err(Refusal::Symbol { name: first }),
        }
    }};
}

/// The library's `name`, if it exports it, as the function-pointer type the
/// caller names (`None` when it does not: an optional entry point).
macro_rules! optional_entry {
    ($lib:expr, $ty:ty, $name:literal) => {{
        match $lib.symbol($name) {
            // SAFETY: as entry!: the symbol is the CUDA driver API entry point
            // `cuda.h` (CUDA 13.4) declares with exactly this signature (checked
            // by hand against the header, one line per entry in this table); the
            // pointer stays valid while the resident Library is open.
            Some(p) => Some(unsafe { core::mem::transmute::<*mut c_void, $ty>(p) }),
            None => None,
        }
    }};
}

/// What the hardened open verified: the canonical path, the digest of the
/// bytes hashed, and their length.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DriverIdentity {
    /// The canonical path `dlopen` was given.
    pub path: std::path::PathBuf,
    /// SHA-256 of the library's bytes, hashed before `dlopen`.
    pub sha256: [u8; 32],
    /// The library's size in bytes.
    pub bytes: u64,
}

/// The open driver library, its entry points and its fault latch.
pub(crate) struct Driver {
    table: Table,
    latch: FaultLatch,
    identity: Option<DriverIdentity>,
    _library: Library,
}

impl core::fmt::Debug for Driver {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("Driver(libcuda.so.1)")
    }
}

impl Driver {
    /// Refuse once poisoned.
    fn gate(&self) -> Result<(), Refusal> {
        self.latch.gate()
    }

    /// A status through the fault latch.
    fn check(&self, call: &'static str, status: Status) -> Result<(), Refusal> {
        self.latch.check(call, status)
    }

    /// The table of entry points, resolved from `library`.
    #[allow(
        clippy::too_many_lines,
        reason = "one table: each field is one driver entry point"
    )]
    fn resolve(library: &Library) -> Result<Table, Refusal> {
        Ok(Table {
            init: entry!(library, unsafe extern "C" fn(c_uint) -> Status, c"cuInit"),
            driver_get_version: entry!(
                library,
                unsafe extern "C" fn(*mut c_int) -> Status,
                c"cuDriverGetVersion"
            ),
            device_get_count: entry!(
                library,
                unsafe extern "C" fn(*mut c_int) -> Status,
                c"cuDeviceGetCount"
            ),
            device_get: entry!(
                library,
                unsafe extern "C" fn(*mut c_int, c_int) -> Status,
                c"cuDeviceGet"
            ),
            device_get_name: entry!(
                library,
                unsafe extern "C" fn(*mut c_char, c_int, c_int) -> Status,
                c"cuDeviceGetName"
            ),
            device_get_attribute: entry!(
                library,
                unsafe extern "C" fn(*mut c_int, c_int, c_int) -> Status,
                c"cuDeviceGetAttribute"
            ),
            device_total_mem: entry!(
                library,
                unsafe extern "C" fn(*mut usize, c_int) -> Status,
                c"cuDeviceTotalMem_v2"
            ),
            primary_ctx_retain: entry!(
                library,
                unsafe extern "C" fn(*mut Handle, c_int) -> Status,
                c"cuDevicePrimaryCtxRetain"
            ),
            primary_ctx_release: entry!(
                library,
                unsafe extern "C" fn(c_int) -> Status,
                c"cuDevicePrimaryCtxRelease_v2"
            ),
            ctx_set_current: entry!(
                library,
                unsafe extern "C" fn(Handle) -> Status,
                c"cuCtxSetCurrent"
            ),
            ctx_synchronize: entry!(
                library,
                unsafe extern "C" fn() -> Status,
                c"cuCtxSynchronize"
            ),
            mem_alloc: entry!(
                library,
                unsafe extern "C" fn(*mut u64, usize) -> Status,
                c"cuMemAlloc_v2"
            ),
            mem_free: entry!(
                library,
                unsafe extern "C" fn(u64) -> Status,
                c"cuMemFree_v2"
            ),
            memcpy_htod: entry!(
                library,
                unsafe extern "C" fn(u64, *const c_void, usize) -> Status,
                c"cuMemcpyHtoD_v2"
            ),
            memcpy_dtoh: entry!(
                library,
                unsafe extern "C" fn(*mut c_void, u64, usize) -> Status,
                c"cuMemcpyDtoH_v2"
            ),
            mem_get_info: entry!(
                library,
                unsafe extern "C" fn(*mut usize, *mut usize) -> Status,
                c"cuMemGetInfo_v2"
            ),
            module_load_data_ex: entry!(
                library,
                unsafe extern "C" fn(
                    *mut Handle,
                    *const c_void,
                    c_uint,
                    *mut c_int,
                    *mut *mut c_void,
                ) -> Status,
                c"cuModuleLoadDataEx"
            ),
            module_unload: entry!(
                library,
                unsafe extern "C" fn(Handle) -> Status,
                c"cuModuleUnload"
            ),
            module_get_function: entry!(
                library,
                unsafe extern "C" fn(*mut Handle, Handle, *const c_char) -> Status,
                c"cuModuleGetFunction"
            ),
            launch_kernel: entry!(
                library,
                unsafe extern "C" fn(
                    Handle,
                    c_uint,
                    c_uint,
                    c_uint,
                    c_uint,
                    c_uint,
                    c_uint,
                    c_uint,
                    Handle,
                    *mut *mut c_void,
                    *mut *mut c_void,
                ) -> Status,
                c"cuLaunchKernel"
            ),
            event_create: entry!(
                library,
                unsafe extern "C" fn(*mut Handle, c_uint) -> Status,
                c"cuEventCreate"
            ),
            event_record: entry!(
                library,
                unsafe extern "C" fn(Handle, Handle) -> Status,
                c"cuEventRecord"
            ),
            event_synchronize: entry!(
                library,
                unsafe extern "C" fn(Handle) -> Status,
                c"cuEventSynchronize"
            ),
            event_elapsed_time: entry!(
                library,
                unsafe extern "C" fn(*mut f32, Handle, Handle) -> Status,
                c"cuEventElapsedTime_v2",
                c"cuEventElapsedTime"
            ),
            event_destroy: entry!(
                library,
                unsafe extern "C" fn(Handle) -> Status,
                c"cuEventDestroy_v2"
            ),
            func_get_attribute: entry!(
                library,
                unsafe extern "C" fn(*mut c_int, c_int, Handle) -> Status,
                c"cuFuncGetAttribute"
            ),
            stream_create: entry!(
                library,
                unsafe extern "C" fn(*mut Handle, c_uint) -> Status,
                c"cuStreamCreate"
            ),
            stream_destroy: entry!(
                library,
                unsafe extern "C" fn(Handle) -> Status,
                c"cuStreamDestroy_v2"
            ),
            stream_synchronize: entry!(
                library,
                unsafe extern "C" fn(Handle) -> Status,
                c"cuStreamSynchronize"
            ),
            stream_begin_capture: entry!(
                library,
                unsafe extern "C" fn(Handle, c_int) -> Status,
                c"cuStreamBeginCapture_v2"
            ),
            stream_end_capture: entry!(
                library,
                unsafe extern "C" fn(Handle, *mut Handle) -> Status,
                c"cuStreamEndCapture"
            ),
            graph_instantiate: entry!(
                library,
                unsafe extern "C" fn(*mut Handle, Handle, u64) -> Status,
                c"cuGraphInstantiateWithFlags"
            ),
            graph_launch: entry!(
                library,
                unsafe extern "C" fn(Handle, Handle) -> Status,
                c"cuGraphLaunch"
            ),
            graph_exec_destroy: entry!(
                library,
                unsafe extern "C" fn(Handle) -> Status,
                c"cuGraphExecDestroy"
            ),
            graph_destroy: entry!(
                library,
                unsafe extern "C" fn(Handle) -> Status,
                c"cuGraphDestroy"
            ),
            mem_alloc_host: optional_entry!(
                library,
                unsafe extern "C" fn(*mut *mut c_void, usize) -> Status,
                c"cuMemAllocHost_v2"
            ),
            mem_free_host: optional_entry!(
                library,
                unsafe extern "C" fn(*mut c_void) -> Status,
                c"cuMemFreeHost"
            ),
            memcpy_htod_async: optional_entry!(
                library,
                unsafe extern "C" fn(u64, *const c_void, usize, Handle) -> Status,
                c"cuMemcpyHtoDAsync_v2"
            ),
            memcpy_dtoh_async: optional_entry!(
                library,
                unsafe extern "C" fn(*mut c_void, u64, usize, Handle) -> Status,
                c"cuMemcpyDtoHAsync_v2"
            ),
            stream_wait_event: optional_entry!(
                library,
                unsafe extern "C" fn(Handle, Handle, c_uint) -> Status,
                c"cuStreamWaitEvent"
            ),
        })
    }

    /// Open `libcuda.so.1` by soname, resident (never `dlclose`d).
    fn open() -> Result<Driver, Refusal> {
        let library = Library::open_resident(LIBRARY).map_err(|message| Refusal::Library {
            name: LIBRARY,
            message,
        })?;
        Ok(Driver {
            table: Driver::resolve(&library)?,
            latch: FaultLatch::new(),
            identity: None,
            _library: library,
        })
    }

    /// Open the driver library at the absolute `path` after every check of
    /// `loader.rs`, in order: refuse `LD_PRELOAD`, `LD_LIBRARY_PATH` and
    /// `LD_AUDIT`; refuse a relative or dotted path; canonicalize; refuse a
    /// file or ancestor owned by anyone but root or this user, or writable
    /// by group or others; hash it, refusing a change meanwhile; refuse a
    /// `libcuda` already mapped; `dlopen` the canonical path, resident;
    /// refuse a `libcuda` then mapped from any other path; resolve.
    #[cfg(target_os = "linux")]
    fn open_hardened(path: &std::path::Path) -> Result<Driver, Refusal> {
        use crate::loader;
        loader::check_ld_env()?;
        let verified = loader::verify_driver_library(path)?;
        loader::check_not_mapped(&loader::mapped_paths()?)?;
        let library = Library::open_verified(&verified).map_err(|message| Refusal::Library {
            name: LIBRARY,
            message,
        })?;
        loader::check_mapped_only_from(&loader::mapped_paths()?, verified.canonical_path())?;
        Ok(Driver {
            table: Driver::resolve(&library)?,
            latch: FaultLatch::new(),
            identity: Some(DriverIdentity {
                path: verified.canonical_path().to_path_buf(),
                sha256: *verified.sha256(),
                bytes: verified.len(),
            }),
            _library: library,
        })
    }

    /// The digest the hardened open recorded (`None` after a soname open).
    pub(crate) fn driver_sha256(&self) -> Option<[u8; 32]> {
        self.identity.as_ref().map(|i| i.sha256)
    }
}

/// The loaded and initialised driver.
#[derive(Debug, Clone)]
pub struct Cuda(Rc<Driver>);

impl Cuda {
    /// Open `libcuda.so.1` by soname (resident), resolve every entry point,
    /// and `cuInit(0)`.
    ///
    /// # Errors
    ///
    /// `Library`, `Symbol`, or `Driver` from `cuInit`.
    pub fn load() -> Result<Cuda, Refusal> {
        Cuda::init(Driver::open()?)
    }

    /// Verify, hash and open the driver library at the absolute `path` (see
    /// [`crate::loader::DEFAULT_DRIVER_PATH`]), resolve, and `cuInit(0)`.
    ///
    /// # Errors
    ///
    /// `Loader` naming the first failed check, `Library`, `Symbol`, or
    /// `Driver` from `cuInit`.
    #[cfg(target_os = "linux")]
    pub fn load_hardened(path: &std::path::Path) -> Result<Cuda, Refusal> {
        Cuda::init(Driver::open_hardened(path)?)
    }

    fn init(driver: Driver) -> Result<Cuda, Refusal> {
        // SAFETY: cuInit takes flags by value; 0 is the only defined value.
        let status = unsafe { (driver.table.init)(0) };
        driver.check("cuInit", status)?;
        Ok(Cuda(Rc::new(driver)))
    }

    /// What the hardened open verified (`None` after [`Cuda::load`]).
    #[must_use]
    pub fn identity(&self) -> Option<&DriverIdentity> {
        self.0.identity.as_ref()
    }

    /// The SHA-256 of the driver library's bytes, recorded by the hardened
    /// open before `dlopen` (`None` after [`Cuda::load`]).
    #[must_use]
    pub fn driver_sha256(&self) -> Option<[u8; 32]> {
        self.0.driver_sha256()
    }

    /// `(allocations, bytes)` live through this driver (device buffers and
    /// page-locked host staging both).
    #[must_use]
    pub fn live_allocations(&self) -> (usize, usize) {
        self.0.latch.live()
    }

    /// `(allocations, bytes)` of page-locked host staging live through this
    /// driver (a part of [`Cuda::live_allocations`]).
    #[must_use]
    pub fn live_pinned(&self) -> (usize, usize) {
        self.0.latch.pinned_live()
    }

    /// Whether a sticky fault has poisoned this driver.
    #[must_use]
    pub fn is_poisoned(&self) -> bool {
        self.0.latch.is_poisoned()
    }

    /// The sticky fault that poisoned it, if any.
    #[must_use]
    pub fn first_fault(&self) -> Option<Fault> {
        self.0.latch.first_fault()
    }

    /// `cuDriverGetVersion`: 1000 * major + 10 * minor.
    ///
    /// # Errors
    ///
    /// `Poisoned` or `Driver`.
    pub fn driver_version(&self) -> Result<i32, Refusal> {
        self.0.gate()?;
        let mut v: c_int = 0;
        // SAFETY: a valid out-pointer to a c_int on our stack.
        self.0.check("cuDriverGetVersion", unsafe {
            (self.0.table.driver_get_version)(&raw mut v)
        })?;
        Ok(v)
    }

    /// `cuDeviceGetCount`.
    ///
    /// # Errors
    ///
    /// `Poisoned` or `Driver`.
    pub fn device_count(&self) -> Result<i32, Refusal> {
        self.0.gate()?;
        let mut n: c_int = 0;
        // SAFETY: a valid out-pointer to a c_int on our stack.
        self.0.check("cuDeviceGetCount", unsafe {
            (self.0.table.device_get_count)(&raw mut n)
        })?;
        Ok(n)
    }

    /// The device of `ordinal`.
    ///
    /// # Errors
    ///
    /// `Poisoned` or `Driver` (`CUDA_ERROR_INVALID_DEVICE` past the count).
    pub fn device(&self, ordinal: i32) -> Result<Device, Refusal> {
        self.0.gate()?;
        let mut dev: c_int = 0;
        // SAFETY: a valid out-pointer; the ordinal is checked by the driver.
        self.0.check("cuDeviceGet", unsafe {
            (self.0.table.device_get)(&raw mut dev, ordinal)
        })?;
        Ok(Device {
            driver: Rc::clone(&self.0),
            dev,
        })
    }
}

/// A device: its words, its name and memory, and its primary context.
#[derive(Debug, Clone)]
pub struct Device {
    driver: Rc<Driver>,
    dev: c_int,
}

impl Device {
    /// `cuDeviceGetAttribute(attribute)`.
    ///
    /// # Errors
    ///
    /// `Poisoned` or `Driver` (`CUDA_ERROR_INVALID_VALUE` for an attribute
    /// it does not know).
    pub fn attribute(&self, attribute: i32) -> Result<i32, Refusal> {
        self.driver.gate()?;
        let mut v: c_int = 0;
        // SAFETY: a valid out-pointer; the device came from cuDeviceGet and
        // the attribute is a plain integer the driver validates.
        self.driver.check("cuDeviceGetAttribute", unsafe {
            (self.driver.table.device_get_attribute)(&raw mut v, attribute, self.dev)
        })?;
        Ok(v)
    }

    /// The compute capability `(major, minor)` (`12, 0` on Blackwell
    /// consumer parts such as the RTX 5070 Ti).
    ///
    /// # Errors
    ///
    /// As [`Device::attribute`].
    pub fn compute_capability(&self) -> Result<(i32, i32), Refusal> {
        Ok((
            self.attribute(COMPUTE_CAPABILITY_MAJOR)?,
            self.attribute(COMPUTE_CAPABILITY_MINOR)?,
        ))
    }

    /// `cuDeviceGetName`, at most `DEVICE_NAME_BYTES`.
    ///
    /// # Errors
    ///
    /// `Poisoned` or `Driver`.
    pub fn name(&self) -> Result<String, Refusal> {
        self.driver.gate()?;
        let mut buf = [0 as c_char; DEVICE_NAME_BYTES];
        // One byte short, so the name stays NUL-terminated whatever is written.
        let len = c_int::try_from(buf.len().saturating_sub(1)).unwrap_or(c_int::MAX);
        // SAFETY: the buffer is DEVICE_NAME_BYTES long and the length passed
        // is one less; the driver writes a NUL-terminated name within it.
        self.driver.check("cuDeviceGetName", unsafe {
            (self.driver.table.device_get_name)(buf.as_mut_ptr(), len, self.dev)
        })?;
        let bytes: Vec<u8> = buf
            .iter()
            .take_while(|c| **c != 0)
            .map(|c| u8::from_ne_bytes(c.to_ne_bytes()))
            .collect();
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    /// `cuDeviceTotalMem`, bytes.
    ///
    /// # Errors
    ///
    /// `Poisoned` or `Driver`.
    pub fn total_memory(&self) -> Result<usize, Refusal> {
        self.driver.gate()?;
        let mut v: usize = 0;
        // SAFETY: a valid out-pointer to a size_t.
        self.driver.check("cuDeviceTotalMem_v2", unsafe {
            (self.driver.table.device_total_mem)(&raw mut v, self.dev)
        })?;
        Ok(v)
    }

    /// Retain the device's primary context and make it this thread's current.
    ///
    /// # Errors
    ///
    /// `Poisoned` or `Driver`.
    pub fn context(&self) -> Result<Context, Refusal> {
        self.driver.gate()?;
        let mut handle: Handle = core::ptr::null_mut();
        // SAFETY: a valid out-pointer; the device came from cuDeviceGet.
        self.driver.check("cuDevicePrimaryCtxRetain", unsafe {
            (self.driver.table.primary_ctx_retain)(&raw mut handle, self.dev)
        })?;
        let inner = Rc::new(ContextInner {
            driver: Rc::clone(&self.driver),
            dev: self.dev,
        });
        // SAFETY: the handle was just retained and is held by `inner`.
        self.driver.check("cuCtxSetCurrent", unsafe {
            (self.driver.table.ctx_set_current)(handle)
        })?;
        Ok(Context(inner))
    }
}

struct ContextInner {
    driver: Rc<Driver>,
    dev: c_int,
}

impl ContextInner {
    fn table(&self) -> &Table {
        &self.driver.table
    }

    fn latch(&self) -> &FaultLatch {
        &self.driver.latch
    }
}

impl Drop for ContextInner {
    fn drop(&mut self) {
        if self.driver.latch.frees_blocked() {
            return;
        }
        // SAFETY: the primary context was retained once by Device::context
        // and is released once, here, after every Buffer, Module and Event
        // holding this inner value has been dropped (they hold an Rc to it).
        let status = unsafe { (self.driver.table.primary_ctx_release)(self.dev) };
        // Through the latch, as Allocation::drop does: a sticky code met in
        // teardown still poisons the driver.
        let _ = self
            .driver
            .latch
            .check("cuDevicePrimaryCtxRelease_v2", status);
    }
}

/// A device's primary context, current on the thread that opened it.
#[derive(Clone)]
pub struct Context(Rc<ContextInner>);

impl core::fmt::Debug for Context {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "Context(device {})", self.0.dev)
    }
}

/// One of this crate's built-in PTX texts, approved for JIT loading. It has
/// no public constructor: only the crate's own kernel modules (the Inkling2
/// suite) make one, so [`Context::load_approved`] loads nothing else.
#[derive(Clone, Copy, Debug)]
pub struct ApprovedPtx {
    label: &'static str,
    source: &'static CStr,
}

impl ApprovedPtx {
    pub(crate) const fn new(label: &'static str, source: &'static CStr) -> ApprovedPtx {
        ApprovedPtx { label, source }
    }

    /// The module's name.
    #[must_use]
    pub const fn label(&self) -> &'static str {
        self.label
    }

    /// The PTX text (ASCII; empty if it were not UTF-8).
    #[must_use]
    pub fn text(&self) -> &'static str {
        self.source.to_str().unwrap_or_default()
    }
}

impl Context {
    fn table(&self) -> &Table {
        self.0.table()
    }

    fn latch(&self) -> &FaultLatch {
        self.0.latch()
    }

    /// `(allocations, bytes)` live through this context's driver.
    #[must_use]
    pub fn live_allocations(&self) -> (usize, usize) {
        self.latch().live()
    }

    /// `(allocations, bytes)` of page-locked host staging live through
    /// this context's driver.
    #[must_use]
    pub fn live_pinned(&self) -> (usize, usize) {
        self.latch().pinned_live()
    }

    /// Whether a sticky fault has poisoned the driver.
    #[must_use]
    pub fn is_poisoned(&self) -> bool {
        self.latch().is_poisoned()
    }

    /// `cuDeviceGetAttribute(attribute)` for this context's device.
    ///
    /// # Errors
    ///
    /// As [`Device::attribute`].
    pub fn attribute(&self, attribute: i32) -> Result<i32, Refusal> {
        Device {
            driver: Rc::clone(&self.0.driver),
            dev: self.0.dev,
        }
        .attribute(attribute)
    }

    /// `cuMemGetInfo`: (free, total) bytes.
    ///
    /// # Errors
    ///
    /// `Poisoned` or `Driver`.
    pub fn memory(&self) -> Result<(usize, usize), Refusal> {
        self.latch().gate()?;
        let (mut free, mut total) = (0_usize, 0_usize);
        // SAFETY: two valid out-pointers; this context is current.
        self.latch().check("cuMemGetInfo_v2", unsafe {
            (self.table().mem_get_info)(&raw mut free, &raw mut total)
        })?;
        Ok((free, total))
    }

    /// `cuCtxSynchronize`: wait for every queued launch.
    ///
    /// # Errors
    ///
    /// `Poisoned`, `Capture`, or `Driver`, including a launched kernel's own
    /// fault.
    pub fn synchronize(&self) -> Result<(), Refusal> {
        self.latch().gate()?;
        self.latch().refuse_while_capturing("cuCtxSynchronize")?;
        // SAFETY: no arguments; this context is current.
        self.latch().check("cuCtxSynchronize", unsafe {
            (self.table().ctx_synchronize)()
        })
    }

    /// A device buffer of `bytes` (not zeroed), counted live until freed.
    ///
    /// # Errors
    ///
    /// `Poisoned`, `Capture`, `Driver` (`CUDA_ERROR_OUT_OF_MEMORY`), or
    /// `Nil` for a null address returned with success.
    pub fn alloc(&self, bytes: usize) -> Result<Buffer, Refusal> {
        self.latch().gate()?;
        self.latch().refuse_while_capturing("cuMemAlloc_v2")?;
        let mut ptr: u64 = 0;
        // SAFETY: a valid out-pointer; the driver allocates `bytes` in this
        // context and returns its device address.
        self.latch().check("cuMemAlloc_v2", unsafe {
            (self.table().mem_alloc)(&raw mut ptr, bytes)
        })?;
        if ptr == 0 {
            return Err(Refusal::Nil {
                call: "cuMemAlloc_v2",
            });
        }
        let end_ok = u64::try_from(bytes)
            .ok()
            .and_then(|b| ptr.checked_add(b))
            .is_some();
        if !end_ok {
            // SAFETY: free the just-allocated pointer whose end address overflows u64.
            let status = unsafe { (self.table().mem_free)(ptr) };
            let _ = self.latch().check("cuMemFree_v2", status);
            return Err(Refusal::Size);
        }
        self.latch().allocated(bytes);
        Ok(Buffer {
            alloc: Rc::new(Allocation {
                ctx: Rc::clone(&self.0),
                ptr,
                bytes,
            }),
            offset: 0,
            bytes,
        })
    }

    /// Load a PTX module through the driver's JIT, keeping its error log.
    ///
    /// # Errors
    ///
    /// `Poisoned`, `Capture`, `Jit` with the driver's code and log; `Name`
    /// for a NUL in the text.
    pub fn module(&self, ptx: &str) -> Result<Module, Refusal> {
        let text = CString::new(ptx).map_err(|_| Refusal::Name)?;
        self.load_c(&text)
    }

    /// Load one of the crate's approved PTX texts ([`ApprovedPtx`]).
    ///
    /// # Errors
    ///
    /// As [`Context::module`].
    pub fn load_approved(&self, ptx: &ApprovedPtx) -> Result<Module, Refusal> {
        self.load_c(ptx.source)
    }

    fn load_c(&self, text: &CStr) -> Result<Module, Refusal> {
        self.latch().gate()?;
        self.latch().refuse_while_capturing("cuModuleLoadDataEx")?;
        let mut log = vec![0_u8; JIT_LOG_BYTES];
        let mut options = [JIT_ERROR_LOG, JIT_ERROR_LOG_SIZE];
        // One byte short, so the log stays NUL-terminated whatever is written.
        let mut values: [*mut c_void; 2] = [
            log.as_mut_ptr().cast(),
            core::ptr::without_provenance_mut(JIT_LOG_BYTES.saturating_sub(1)),
        ];
        let mut handle: Handle = core::ptr::null_mut();
        // SAFETY: `text` is NUL-terminated PTX (the driver's documented image
        // form); the options name a log buffer of JIT_LOG_BYTES (living to
        // the end of this function) and a size one less, passed by value in
        // the pointer slot as cuModuleLoadDataEx specifies; arrays of 2 for 2.
        let status = unsafe {
            (self.table().module_load_data_ex)(
                &raw mut handle,
                text.as_ptr().cast(),
                2,
                options.as_mut_ptr(),
                values.as_mut_ptr(),
            )
        };
        if status != 0 {
            // Through the latch, so a sticky code still poisons the driver.
            let _ = self.latch().check("cuModuleLoadDataEx", status);
            let end = log.iter().position(|b| *b == 0).unwrap_or(log.len());
            log.truncate(end);
            return Err(Refusal::Jit {
                code: status,
                name: codes::name(status),
                log: String::from_utf8_lossy(&log).into_owned(),
            });
        }
        if handle.is_null() {
            return Err(Refusal::Nil {
                call: "cuModuleLoadDataEx",
            });
        }
        Ok(Module(Rc::new(ModuleInner {
            ctx: Rc::clone(&self.0),
            handle,
        })))
    }

    /// An event for timing.
    ///
    /// # Errors
    ///
    /// `Poisoned` or `Driver`.
    pub fn event(&self) -> Result<Event, Refusal> {
        self.latch().gate()?;
        let mut handle: Handle = core::ptr::null_mut();
        // SAFETY: a valid out-pointer; flags 0 is the default event.
        self.latch().check("cuEventCreate", unsafe {
            (self.table().event_create)(&raw mut handle, 0)
        })?;
        if handle.is_null() {
            return Err(Refusal::Nil {
                call: "cuEventCreate",
            });
        }
        Ok(Event {
            ctx: Rc::clone(&self.0),
            handle,
        })
    }

    /// An event without timing (`CU_EVENT_DISABLE_TIMING`): the cheaper
    /// kind for ordering streams and fencing copies; [`Event::elapsed_ms`]
    /// refuses it.
    ///
    /// # Errors
    ///
    /// `Poisoned` or `Driver`.
    pub fn event_untimed(&self) -> Result<Event, Refusal> {
        self.latch().gate()?;
        let mut handle: Handle = core::ptr::null_mut();
        // SAFETY: a valid out-pointer; CU_EVENT_DISABLE_TIMING is a valid
        // flag of cuEventCreate.
        self.latch().check("cuEventCreate", unsafe {
            (self.table().event_create)(&raw mut handle, EVENT_DISABLE_TIMING)
        })?;
        if handle.is_null() {
            return Err(Refusal::Nil {
                call: "cuEventCreate",
            });
        }
        Ok(Event {
            ctx: Rc::clone(&self.0),
            handle,
        })
    }

    /// `bytes` of page-locked host memory (`cuMemAllocHost`, zeroed here),
    /// the staging the asynchronous copies read and write; counted live
    /// (and as pinned) until freed.
    ///
    /// # Errors
    ///
    /// `Symbol` when the driver lacks `cuMemAllocHost_v2` or
    /// `cuMemFreeHost`; `Shape`-free `Size` for zero bytes; `Poisoned`,
    /// `Capture`, `Driver`, or `Nil` for a null address returned with
    /// success; as [`Context::event_untimed`] for its fence.
    pub fn pinned(&self, bytes: usize) -> Result<PinnedBytes, Refusal> {
        self.latch().gate()?;
        self.latch().refuse_while_capturing("cuMemAllocHost_v2")?;
        if bytes == 0 {
            return Err(Refusal::Size);
        }
        let alloc = self.table().mem_alloc_host.ok_or(Refusal::Symbol {
            name: "cuMemAllocHost_v2",
        })?;
        if self.table().mem_free_host.is_none() {
            return Err(Refusal::Symbol {
                name: "cuMemFreeHost",
            });
        }
        let fence = self.event_untimed()?;
        let mut ptr: *mut c_void = core::ptr::null_mut();
        // SAFETY: a valid out-pointer; the driver allocates `bytes` of
        // page-locked host memory for this (current) context.
        let status = unsafe { alloc(&raw mut ptr, bytes) };
        self.latch().check("cuMemAllocHost_v2", status)?;
        if ptr.is_null() {
            return Err(Refusal::Nil {
                call: "cuMemAllocHost_v2",
            });
        }
        self.latch().allocated(bytes);
        self.latch().pinned_allocated(bytes);
        let host = PinnedAlloc {
            ctx: Rc::clone(&self.0),
            ptr,
            bytes,
        };
        // SAFETY: the allocation above is `bytes` long, writable and owned by
        // `host` alone; no copy can be in flight on memory just allocated.
        unsafe { core::ptr::write_bytes(host.ptr.cast::<u8>(), 0, bytes) };
        Ok(PinnedBytes {
            host,
            fence,
            pending: core::cell::Cell::new(None),
        })
    }

    /// A new non-blocking stream.
    ///
    /// # Errors
    ///
    /// `Poisoned` or `Driver`.
    pub fn stream(&self) -> Result<Stream, Refusal> {
        self.latch().gate()?;
        let mut handle: Handle = core::ptr::null_mut();
        // SAFETY: a valid out-pointer; the context is current (made so at
        // open and kept by this value).
        self.latch().check("cuStreamCreate", unsafe {
            (self.table().stream_create)(&raw mut handle, STREAM_NON_BLOCKING)
        })?;
        if handle.is_null() {
            return Err(Refusal::Nil {
                call: "cuStreamCreate",
            });
        }
        Ok(Stream {
            ctx: Rc::clone(&self.0),
            handle,
            capture: RefCell::new(None),
        })
    }
}

/// One device allocation, freed when its last holder (a [`Buffer`] or a
/// [`GraphExec`] that captured it) drops.
struct Allocation {
    ctx: Rc<ContextInner>,
    ptr: u64,
    bytes: usize,
}

impl Drop for Allocation {
    fn drop(&mut self) {
        if self.ctx.latch().frees_blocked() {
            // LATCH-FREE-1: leak into a poisoned driver; it stays counted.
            return;
        }
        // SAFETY: the address came from cuMemAlloc in the context this value
        // keeps alive, and is freed once, here, after every holder dropped.
        let status = unsafe { (self.ctx.table().mem_free)(self.ptr) };
        if self.ctx.latch().check("cuMemFree_v2", status).is_ok() {
            self.ctx.latch().freed(self.bytes);
        }
    }
}

/// A device buffer (or 256-byte-aligned sub-range view of a shared device
/// allocation), freed when the last view and the last captured graph drop.
pub struct Buffer {
    alloc: Rc<Allocation>,
    offset: usize,
    bytes: usize,
}

impl core::fmt::Debug for Buffer {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "Buffer({} bytes)", self.bytes)
    }
}

impl Buffer {
    /// Device base address of this buffer view (validated non-overflowing at
    /// construction).
    #[inline]
    fn ptr(&self) -> u64 {
        self.alloc.ptr.wrapping_add(self.offset as u64)
    }

    /// Its size in bytes.
    #[must_use]
    pub const fn bytes(&self) -> usize {
        self.bytes
    }

    /// Create a 256-byte-aligned sub-range view of this allocation (`offset..offset + bytes`).
    ///
    /// Keeps the parent `cuMemAlloc_v2` allocation alive until the last view and
    /// captured graph drop, avoiding NVIDIA's 2 MiB per-allocation page rounding
    /// across hundreds of model weight and state tensors.
    ///
    /// # Errors
    ///
    /// Returns [`Refusal::Size`] if `bytes == 0`, `offset` is not 256-byte aligned,
    /// or address arithmetic overflows; [`Refusal::BufferTooSmall`] if
    /// `offset + bytes > self.bytes()`.
    pub fn subslice(&self, offset: usize, bytes: usize) -> Result<Self, Refusal> {
        if bytes == 0 || !offset.is_multiple_of(256) {
            return Err(Refusal::Size);
        }
        let end = offset.checked_add(bytes).ok_or(Refusal::Size)?;
        if end > self.bytes {
            return Err(Refusal::BufferTooSmall {
                needs: end,
                has: self.bytes,
            });
        }
        let new_offset = self.offset.checked_add(offset).ok_or(Refusal::Size)?;
        let new_end = new_offset.checked_add(bytes).ok_or(Refusal::Size)?;
        let new_end_u64 = u64::try_from(new_end).map_err(|_| Refusal::Size)?;
        if self.alloc.ptr.checked_add(new_end_u64).is_none() {
            return Err(Refusal::Size);
        }
        Ok(Self {
            alloc: Rc::clone(&self.alloc),
            offset: new_offset,
            bytes,
        })
    }

    /// Whether `other` overlaps this buffer view (a launch can refuse an output
    /// that aliases an input another block still reads, while allowing disjoint
    /// sub-slices of one arena allocation).
    #[must_use]
    pub fn is_same(&self, other: &Buffer) -> bool {
        Rc::ptr_eq(&self.alloc, &other.alloc)
            && self.offset < other.offset.saturating_add(other.bytes)
            && other.offset < self.offset.saturating_add(self.bytes)
    }

    /// Whether byte range `self_off..self_off + self_len` in `self` overlaps
    /// `other_off..other_off + other_len` in `other` inside the underlying
    /// `cuMemAlloc_v2` allocation (using absolute allocation offsets so
    /// sub-slices with different base offsets are checked accurately).
    ///
    /// Empty ranges (`len == 0`) never overlap; arithmetic overflow on two
    /// views sharing an allocation fails closed (`true`).
    #[must_use]
    pub fn overlaps(
        &self,
        self_off: usize,
        self_len: usize,
        other: &Buffer,
        other_off: usize,
        other_len: usize,
    ) -> bool {
        if self_len == 0 || other_len == 0 || !Rc::ptr_eq(&self.alloc, &other.alloc) {
            return false;
        }
        let Some(a_start) = self.offset.checked_add(self_off) else {
            return true;
        };
        let Some(a_end) = a_start.checked_add(self_len) else {
            return true;
        };
        let Some(b_start) = other.offset.checked_add(other_off) else {
            return true;
        };
        let Some(b_end) = b_start.checked_add(other_len) else {
            return true;
        };
        a_start < b_end && b_start < a_end
    }

    /// Copy `source` to the buffer's start, and wait until the bytes are in
    /// device memory: a copy from pageable host memory may return before
    /// its DMA lands, and that DMA runs on the legacy default stream, which
    /// the non-blocking streams kernels launch on do not wait for. Without
    /// the wait, a kernel queued next could run first and its writes be
    /// overwritten by the copy (a zeroed output kept thousands of zeros on
    /// the RTX 5070 Ti; `an_upload_lands_before_a_launch_on_a_non_blocking_stream`).
    ///
    /// # Errors
    ///
    /// `Poisoned`, `Capture`, `BufferTooSmall`, or `Driver`.
    pub fn upload(&self, source: &[u8]) -> Result<(), Refusal> {
        let latch = self.alloc.ctx.latch();
        latch.gate()?;
        latch.refuse_while_capturing("cuMemcpyHtoD_v2")?;
        if source.len() > self.bytes {
            return Err(Refusal::BufferTooSmall {
                needs: source.len(),
                has: self.bytes,
            });
        }
        // SAFETY: the host side is a live slice of source.len() bytes; the
        // device side is this buffer view, at least that long (checked above).
        latch.check("cuMemcpyHtoD_v2", unsafe {
            (self.alloc.ctx.table().memcpy_htod)(
                self.ptr(),
                source.as_ptr().cast(),
                source.len(),
            )
        })?;
        // SAFETY: the null stream is this current context's legacy default
        // stream, the one the copy above was queued on; no capture runs
        // (refused above), so synchronising it is allowed.
        latch.check("cuStreamSynchronize", unsafe {
            (self.alloc.ctx.table().stream_synchronize)(core::ptr::null_mut())
        })
    }

    /// Copy the buffer's first `out.len()` bytes to `out`.
    ///
    /// The copy is ordered after the legacy default stream only. The
    /// kernels' streams are `CU_STREAM_NON_BLOCKING`, so a kernel queued on
    /// one may still be writing this buffer while the copy reads it:
    /// synchronise that stream first ([`Stream::synchronize`]), or read
    /// with [`Buffer::download_on`], which does.
    ///
    /// # Errors
    ///
    /// `Poisoned`, `Capture`, `BufferTooSmall`, or `Driver` (including an
    /// earlier launch's fault).
    pub fn download(&self, out: &mut [u8]) -> Result<(), Refusal> {
        let latch = self.alloc.ctx.latch();
        latch.gate()?;
        latch.refuse_while_capturing("cuMemcpyDtoH_v2")?;
        if out.len() > self.bytes {
            return Err(Refusal::BufferTooSmall {
                needs: out.len(),
                has: self.bytes,
            });
        }
        // SAFETY: the host side is a live, exclusively borrowed slice of
        // out.len() bytes; the device side is at least that long.
        latch.check("cuMemcpyDtoH_v2", unsafe {
            (self.alloc.ctx.table().memcpy_dtoh)(
                out.as_mut_ptr().cast(),
                self.ptr(),
                out.len(),
            )
        })
    }

    /// Wait for everything queued on `stream` (the stream whose kernels
    /// wrote this buffer), then copy the first `out.len()` bytes to `out`:
    /// the race-free read after a launch on a non-blocking stream.
    ///
    /// # Errors
    ///
    /// As [`Stream::synchronize`] and [`Buffer::download`].
    pub fn download_on(&self, stream: &Stream, out: &mut [u8]) -> Result<(), Refusal> {
        stream.synchronize()?;
        self.download(out)
    }

    /// The byte range `off..off + bytes` of this buffer, checked.
    fn word_range(&self, off: usize, bytes: usize) -> Result<u64, Refusal> {
        let end = off.checked_add(bytes).ok_or(Refusal::Size)?;
        if end > self.bytes {
            return Err(Refusal::BufferTooSmall {
                needs: end,
                has: self.bytes,
            });
        }
        self.ptr().checked_add(off as u64).ok_or(Refusal::Size)
    }

    /// Copy `source`'s words to the buffer at byte `off`, then wait until
    /// they are in device memory, as [`Buffer::upload`] does (the copy
    /// straight from the words, with no byte staging): a host state or a
    /// weight matrix of 16- or 32-bit words.
    ///
    /// # Errors
    ///
    /// `Poisoned`, `Capture`, `Size`, `BufferTooSmall`, or `Driver`.
    pub fn upload_words<T: HostWord>(&self, off: usize, source: &[T]) -> Result<(), Refusal> {
        let latch = self.alloc.ctx.latch();
        latch.gate()?;
        latch.refuse_while_capturing("cuMemcpyHtoD_v2")?;
        let bytes = size_of_val(source);
        let dst = self.word_range(off, bytes)?;
        // SAFETY: the host side is a live slice of exactly `bytes` bytes of
        // plain words (HostWord: no padding); the device side is this
        // buffer's range off..off + bytes, inside it (checked above).
        latch.check("cuMemcpyHtoD_v2", unsafe {
            (self.alloc.ctx.table().memcpy_htod)(dst, source.as_ptr().cast(), bytes)
        })?;
        // SAFETY: the null stream is this current context's legacy default
        // stream, the one the copy above was queued on; no capture runs
        // (refused above), so synchronising it is allowed.
        latch.check("cuStreamSynchronize", unsafe {
            (self.alloc.ctx.table().stream_synchronize)(core::ptr::null_mut())
        })
    }

    /// Copy `out.len()` words of the buffer from byte `off` into `out`
    /// (ordered after the legacy default stream only, as
    /// [`Buffer::download`]: synchronise the kernels' stream first).
    ///
    /// # Errors
    ///
    /// `Poisoned`, `Capture`, `Size`, `BufferTooSmall`, or `Driver`.
    pub fn download_words<T: HostWord>(&self, off: usize, out: &mut [T]) -> Result<(), Refusal> {
        let latch = self.alloc.ctx.latch();
        latch.gate()?;
        latch.refuse_while_capturing("cuMemcpyDtoH_v2")?;
        let bytes = size_of_val(out);
        let src = self.word_range(off, bytes)?;
        // SAFETY: the host side is a live, exclusively borrowed slice of
        // exactly `bytes` bytes of words every bit pattern of which is valid
        // (HostWord); the device side is this buffer's range, inside it.
        latch.check("cuMemcpyDtoH_v2", unsafe {
            (self.alloc.ctx.table().memcpy_dtoh)(out.as_mut_ptr().cast(), src, bytes)
        })
    }
}

mod host_word {
    pub trait Sealed {}
    impl Sealed for u16 {}
    impl Sealed for u32 {}
    impl Sealed for f32 {}
}

/// A host word a device copy reads or writes in place
/// ([`Buffer::upload_words`], [`Buffer::download_words`]): no padding and
/// every bit pattern valid (`u16`, `u32`, `f32`).
pub trait HostWord: Copy + host_word::Sealed {}
impl HostWord for u16 {}
impl HostWord for u32 {}
impl HostWord for f32 {}

impl Buffer {
    /// Queue a copy of `len` bytes from `src` (at `src_off`) to this buffer
    /// (at `dst_off`) on `stream` (`cuMemcpyHtoDAsync`), ordered with the
    /// stream's launches and fenced in `src`: `src`'s next host access
    /// waits for the copy, so the bytes copied are the ones written before
    /// this call.
    ///
    /// # Errors
    ///
    /// `Poisoned`; `Capture` while any stream captures; `Arguments` for a
    /// stream or staging of another context; `BufferTooSmall` for a range
    /// past either side; `Symbol` without `cuMemcpyHtoDAsync_v2`; `Driver`.
    pub fn upload_async(
        &self,
        stream: &Stream,
        dst_off: usize,
        (src, src_off): (&PinnedBytes, usize),
        len: usize,
    ) -> Result<(), Refusal> {
        let latch = self.alloc.ctx.latch();
        latch.gate()?;
        latch.refuse_while_capturing("cuMemcpyHtoDAsync_v2")?;
        self.check_async(stream, src, (dst_off, src_off), len)?;
        let copy = self
            .alloc
            .ctx
            .table()
            .memcpy_htod_async
            .ok_or(Refusal::Symbol {
                name: "cuMemcpyHtoDAsync_v2",
            })?;
        src.before_copy_on(stream)?;
        let dst = self
            .ptr()
            .checked_add(dst_off as u64)
            .ok_or(Refusal::Size)?;
        // SAFETY: the device range dst_off..+len lies in this live buffer and
        // the host range src_off..+len in the live page-locked `src` (both
        // checked above); `src` is fenced right after, so its memory is not
        // touched by the host (every access settles the fence first) nor freed
        // (its Drop settles it) before the copy has run.
        latch.check("cuMemcpyHtoDAsync_v2", unsafe {
            copy(
                dst,
                src.host.ptr.cast::<u8>().add(src_off).cast(),
                len,
                stream.handle,
            )
        })?;
        src.fence_on(stream)
    }

    /// Queue a copy of `len` bytes of this buffer (from `src_off`) into
    /// `dst` (at `dst_off`) on `stream` (`cuMemcpyDtoHAsync`), ordered after
    /// the stream's launches before it and fenced in `dst`: reading `dst`
    /// waits for the copy, not for the whole stream.
    ///
    /// # Errors
    ///
    /// As [`Buffer::upload_async`] (`Symbol` without
    /// `cuMemcpyDtoHAsync_v2`).
    pub fn download_async(
        &self,
        stream: &Stream,
        src_off: usize,
        (dst, dst_off): (&PinnedBytes, usize),
        len: usize,
    ) -> Result<(), Refusal> {
        let latch = self.alloc.ctx.latch();
        latch.gate()?;
        latch.refuse_while_capturing("cuMemcpyDtoHAsync_v2")?;
        self.check_async(stream, dst, (src_off, dst_off), len)?;
        let copy = self
            .alloc
            .ctx
            .table()
            .memcpy_dtoh_async
            .ok_or(Refusal::Symbol {
                name: "cuMemcpyDtoHAsync_v2",
            })?;
        dst.before_copy_on(stream)?;
        let src = self
            .ptr()
            .checked_add(src_off as u64)
            .ok_or(Refusal::Size)?;
        // SAFETY: the device range src_off..+len lies in this live buffer and
        // the host range dst_off..+len in the live page-locked `dst` (both
        // checked above); `dst` is fenced right after, so the host neither
        // reads it (every access settles the fence first) nor frees it (its
        // Drop settles it) before the copy has landed.
        latch.check("cuMemcpyDtoHAsync_v2", unsafe {
            copy(
                dst.host.ptr.cast::<u8>().add(dst_off).cast(),
                src,
                len,
                stream.handle,
            )
        })?;
        dst.fence_on(stream)
    }

    /// One context for the buffer, the stream and the staging; both ranges
    /// (`buf_off` here, `host_off` in the staging) in bounds.
    fn check_async(
        &self,
        stream: &Stream,
        host: &PinnedBytes,
        (buf_off, host_off): (usize, usize),
        len: usize,
    ) -> Result<(), Refusal> {
        if !Rc::ptr_eq(&stream.ctx, &self.alloc.ctx) || !Rc::ptr_eq(&host.host.ctx, &self.alloc.ctx)
        {
            return Err(Refusal::Arguments { kernel: "copy" });
        }
        let buf_end = buf_off.checked_add(len).ok_or(Refusal::Size)?;
        if buf_end > self.bytes {
            return Err(Refusal::BufferTooSmall {
                needs: buf_end,
                has: self.bytes,
            });
        }
        let host_end = host_off.checked_add(len).ok_or(Refusal::Size)?;
        if host_end > host.host.bytes {
            return Err(Refusal::BufferTooSmall {
                needs: host_end,
                has: host.host.bytes,
            });
        }
        Ok(())
    }
}

/// One page-locked host allocation, freed once in its `Drop`.
struct PinnedAlloc {
    ctx: Rc<ContextInner>,
    ptr: *mut c_void,
    bytes: usize,
}

impl Drop for PinnedAlloc {
    fn drop(&mut self) {
        if self.ctx.latch().frees_blocked() {
            // LATCH-FREE-1: leak into a poisoned driver; it stays counted.
            return;
        }
        let Some(free) = self.ctx.table().mem_free_host else {
            return;
        };
        // SAFETY: the address came from cuMemAllocHost in the context this
        // value keeps alive and is freed once, here; PinnedBytes's Drop has
        // settled its fence first, so no queued copy still reads or writes it.
        let status = unsafe { free(self.ptr) };
        if self.ctx.latch().check("cuMemFreeHost", status).is_ok() {
            self.ctx.latch().freed(self.bytes);
            self.ctx.latch().pinned_freed(self.bytes);
        }
    }
}

/// Page-locked host memory ([`Context::pinned`]) for the asynchronous
/// copies [`Buffer::upload_async`] and [`Buffer::download_async`], with
/// one fence: every copy queued from or into it records the fence on its
/// stream, and every host access ([`PinnedBytes::write`],
/// [`PinnedBytes::read`]) and the `Drop` wait for the fence first, so the
/// host never touches bytes a copy has yet to read or write. Copies on a
/// second stream wait (on the host) for the first stream's to settle, so
/// the one fence covers every copy in flight.
pub struct PinnedBytes {
    host: PinnedAlloc,
    fence: Event,
    /// The stream the fence was last recorded on while copies are in
    /// flight (`None`: settled).
    pending: core::cell::Cell<Option<Handle>>,
}

impl core::fmt::Debug for PinnedBytes {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "PinnedBytes({} bytes)", self.host.bytes)
    }
}

impl PinnedBytes {
    /// Its size in bytes.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.host.bytes
    }

    /// Whether a queued copy may still read or write it.
    #[must_use]
    pub fn in_flight(&self) -> bool {
        self.pending.get().is_some()
    }

    /// Wait until every queued copy from or into it has run.
    ///
    /// # Errors
    ///
    /// As [`Event::synchronize`] (an earlier launch's fault among them).
    pub fn settle(&self) -> Result<(), Refusal> {
        if self.pending.get().is_some() {
            self.fence.synchronize()?;
            self.pending.set(None);
        }
        Ok(())
    }

    /// Copy `src` to offset `off`, after every queued copy has run.
    ///
    /// # Errors
    ///
    /// `Poisoned`; `BufferTooSmall` past the end; as [`PinnedBytes::settle`].
    pub fn write(&self, off: usize, src: &[u8]) -> Result<(), Refusal> {
        self.host.ctx.latch().gate()?;
        self.range(off, src.len())?;
        self.settle()?;
        // SAFETY: off..+src.len() lies in this live allocation (checked
        // above); no copy is in flight (settled), the memory is reached only
        // through this value (no reference into it is ever handed out) and
        // the value is neither Send nor Sync, so nothing else touches it.
        unsafe {
            core::ptr::copy_nonoverlapping(
                src.as_ptr(),
                self.host.ptr.cast::<u8>().add(off),
                src.len(),
            );
        }
        Ok(())
    }

    /// Copy the bytes at offset `off` into `out`, after every queued copy
    /// has run.
    ///
    /// # Errors
    ///
    /// As [`PinnedBytes::write`].
    pub fn read(&self, off: usize, out: &mut [u8]) -> Result<(), Refusal> {
        self.host.ctx.latch().gate()?;
        self.range(off, out.len())?;
        self.settle()?;
        // SAFETY: as in write: the range is in bounds, nothing is in flight
        // and nothing else reaches the memory; `out` is a distinct, exclusive
        // Rust slice, so the ranges do not overlap.
        unsafe {
            core::ptr::copy_nonoverlapping(
                self.host.ptr.cast::<u8>().add(off),
                out.as_mut_ptr(),
                out.len(),
            );
        }
        Ok(())
    }

    fn range(&self, off: usize, len: usize) -> Result<(), Refusal> {
        let end = off.checked_add(len).ok_or(Refusal::Size)?;
        if end > self.host.bytes {
            return Err(Refusal::BufferTooSmall {
                needs: end,
                has: self.host.bytes,
            });
        }
        Ok(())
    }

    /// Before a copy on `stream`: copies in flight on another stream are
    /// settled first, so the fence recorded after it covers them all.
    fn before_copy_on(&self, stream: &Stream) -> Result<(), Refusal> {
        match self.pending.get() {
            Some(h) if h != stream.handle => self.settle(),
            _ => Ok(()),
        }
    }

    /// After a copy queued on `stream`: the fence recorded behind it.
    fn fence_on(&self, stream: &Stream) -> Result<(), Refusal> {
        // A failed record leaves the copy unfenced: settle the stream itself,
        // so the host still never touches bytes in flight.
        if let Err(e) = self.fence.record_on(stream) {
            let _ = stream.synchronize();
            self.pending.set(None);
            return Err(e);
        }
        self.pending.set(Some(stream.handle));
        Ok(())
    }
}

impl Drop for PinnedBytes {
    fn drop(&mut self) {
        // Every queued copy runs before the memory is freed (PinnedAlloc's
        // Drop, next); a poisoned driver leaks it instead.
        if !self.host.ctx.latch().frees_blocked() {
            let _ = self.settle();
        }
    }
}

struct ModuleInner {
    ctx: Rc<ContextInner>,
    handle: Handle,
}

impl Drop for ModuleInner {
    fn drop(&mut self) {
        if self.ctx.latch().frees_blocked() {
            return;
        }
        // SAFETY: the module came from cuModuleLoadDataEx in the context this
        // value keeps alive; every Function and graph holds an Rc to it, so
        // none outlives the unload, which happens once, here.
        let status = unsafe { (self.ctx.table().module_unload)(self.handle) };
        let _ = self.ctx.latch().check("cuModuleUnload", status);
    }
}

/// A loaded module.
#[derive(Clone)]
pub struct Module(Rc<ModuleInner>);

impl core::fmt::Debug for Module {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("Module")
    }
}

/// One kernel parameter's kind, as its PTX `.entry` declares it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelParam {
    /// `.u64`: taken only as a live buffer of the kernel's context.
    Pointer,
    /// `.u32`.
    U32,
    /// `.s32`.
    I32,
    /// `.f32`.
    F32,
}

impl Module {
    /// The entry point `name`, launched with arguments checked against
    /// `params` (the kernel's own list).
    ///
    /// # Errors
    ///
    /// `Poisoned`; `Name` for a NUL in the name; `Driver`
    /// (`CUDA_ERROR_NOT_FOUND`).
    pub fn function(
        &self,
        name: &'static str,
        params: Vec<ParamKind>,
    ) -> Result<Function, Refusal> {
        let params = params
            .into_iter()
            .map(|p| match p {
                ParamKind::Buffer { .. } => KernelParam::Pointer,
                ParamKind::U32 => KernelParam::U32,
            })
            .collect();
        self.function_typed(name, params)
    }

    /// The entry point `name` with the typed parameter list `params`.
    ///
    /// # Errors
    ///
    /// As [`Module::function`].
    pub fn function_typed(
        &self,
        name: &'static str,
        params: Vec<KernelParam>,
    ) -> Result<Function, Refusal> {
        let c = CString::new(name).map_err(|_| Refusal::Name)?;
        let latch = self.0.ctx.latch();
        latch.gate()?;
        let mut handle: Handle = core::ptr::null_mut();
        // SAFETY: a valid out-pointer, a live module, a NUL-terminated name.
        latch.check("cuModuleGetFunction", unsafe {
            (self.0.ctx.table().module_get_function)(&raw mut handle, self.0.handle, c.as_ptr())
        })?;
        if handle.is_null() {
            return Err(Refusal::Nil {
                call: "cuModuleGetFunction",
            });
        }
        Ok(Function {
            module: Rc::clone(&self.0),
            handle,
            name,
            params,
        })
    }
}

/// One launch argument.
#[derive(Clone, Copy, Debug)]
pub enum Arg<'a> {
    /// A buffer, for a pointer parameter.
    Buffer(&'a Buffer),
    /// A scalar, for a `.u32` parameter.
    U32(u32),
    /// A scalar, for a `.s32` parameter.
    I32(i32),
    /// A scalar, for a `.f32` parameter.
    F32(f32),
}

/// A launch's grid and block (x, y, z) and its dynamic shared memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LaunchDims {
    /// Blocks in x, y and z.
    pub grid: [u32; 3],
    /// Threads per block in x, y and z.
    pub block: [u32; 3],
    /// Dynamic shared memory per block, bytes.
    pub shared_mem_bytes: u32,
}

impl LaunchDims {
    /// `grid` blocks of `block` threads, both in x, no dynamic shared memory.
    #[must_use]
    pub const fn linear(grid: u32, block: u32) -> LaunchDims {
        LaunchDims {
            grid: [grid, 1, 1],
            block: [block, 1, 1],
            shared_mem_bytes: 0,
        }
    }

    /// The same launch with `bytes` of dynamic shared memory.
    #[must_use]
    pub const fn with_shared(self, bytes: u32) -> LaunchDims {
        LaunchDims {
            shared_mem_bytes: bytes,
            ..self
        }
    }

    fn nonzero(&self) -> bool {
        self.grid.iter().chain(&self.block).all(|d| *d != 0)
    }
}

/// A kernel entry point.
pub struct Function {
    module: Rc<ModuleInner>,
    handle: Handle,
    name: &'static str,
    params: Vec<KernelParam>,
}

impl core::fmt::Debug for Function {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "Function({})", self.name)
    }
}

impl Function {
    /// The entry's name.
    #[must_use]
    pub fn name(&self) -> &'static str {
        self.name
    }

    fn attribute(&self, attribute: c_int) -> Result<i32, Refusal> {
        let latch = self.module.ctx.latch();
        latch.gate()?;
        let mut v: c_int = 0;
        // SAFETY: a valid out-pointer and a live function handle.
        latch.check("cuFuncGetAttribute", unsafe {
            (self.module.ctx.table().func_get_attribute)(&raw mut v, attribute, self.handle)
        })?;
        Ok(v)
    }

    /// Registers per thread the driver's JIT gave it.
    ///
    /// # Errors
    ///
    /// `Poisoned` or `Driver`.
    pub fn registers(&self) -> Result<i32, Refusal> {
        self.attribute(FUNC_NUM_REGS)
    }

    /// Local (spilled and stack) bytes per thread the driver's JIT gave it;
    /// zero means no spills.
    ///
    /// # Errors
    ///
    /// `Poisoned` or `Driver`.
    pub fn local_bytes(&self) -> Result<i32, Refusal> {
        self.attribute(FUNC_LOCAL_SIZE_BYTES)
    }

    /// Queue one launch of `grid` blocks of `block` threads on the default
    /// stream.
    ///
    /// # Errors
    ///
    /// `Arguments` when `args` differ from the kernel's parameters in number,
    /// kind or context; `Launch`, `Capture`, `Poisoned`, `Driver`.
    pub fn launch(&self, grid: u32, block: u32, args: &[Arg<'_>]) -> Result<(), Refusal> {
        self.launch_on(None, grid, block, args)
    }

    /// Queue one launch on `stream` (the default stream for `None`); during
    /// a capture the launch is recorded into the stream's graph instead.
    ///
    /// # Errors
    ///
    /// As [`Function::launch`]; `Arguments` also for a stream of another
    /// context.
    pub fn launch_on(
        &self,
        stream: Option<&Stream>,
        grid: u32,
        block: u32,
        args: &[Arg<'_>],
    ) -> Result<(), Refusal> {
        self.launch_dims(stream, LaunchDims::linear(grid, block), args)
    }

    /// Queue one launch of `dims` on `stream` (the default stream for
    /// `None`; refused while any stream captures, as the legacy stream would
    /// invalidate the capture). During a capture the launch is recorded, and
    /// every buffer it names and its module are kept alive by the graph.
    ///
    /// # Errors
    ///
    /// `Arguments` for arguments that differ from the parameters in number
    /// or kind, a buffer or stream of another context; `Launch` for a zero
    /// grid or block dimension; `Capture`, `Poisoned`, `Driver`.
    pub fn launch_dims(
        &self,
        stream: Option<&Stream>,
        dims: LaunchDims,
        args: &[Arg<'_>],
    ) -> Result<(), Refusal> {
        let ctx = &self.module.ctx;
        ctx.latch().gate()?;
        if stream.is_some_and(|s| !Rc::ptr_eq(&s.ctx, ctx)) {
            return Err(Refusal::Arguments { kernel: self.name });
        }
        if stream.is_none() {
            ctx.latch().refuse_while_capturing("cuLaunchKernel")?;
        }
        if !dims.nonzero() {
            return Err(Refusal::Launch { kernel: self.name });
        }
        let matches = args.len() == self.params.len()
            && args.iter().zip(&self.params).all(|(a, p)| match (a, p) {
                (Arg::Buffer(b), KernelParam::Pointer) => Rc::ptr_eq(&b.alloc.ctx, ctx),
                (Arg::U32(_), KernelParam::U32)
                | (Arg::I32(_), KernelParam::I32)
                | (Arg::F32(_), KernelParam::F32) => true,
                _ => false,
            });
        if !matches {
            return Err(Refusal::Arguments { kernel: self.name });
        }
        // Each argument's bytes, 8-aligned, at the start of its own slot.
        let low = |bytes: [u8; 4]| {
            let [b0, b1, b2, b3] = bytes;
            u64::from_ne_bytes([b0, b1, b2, b3, 0, 0, 0, 0])
        };
        let mut slots: Vec<u64> = args
            .iter()
            .map(|a| match a {
                Arg::Buffer(b) => b.ptr(),
                Arg::U32(v) => low(v.to_ne_bytes()),
                Arg::I32(v) => low(v.to_ne_bytes()),
                Arg::F32(v) => low(v.to_ne_bytes()),
            })
            .collect();
        let mut pointers: Vec<*mut c_void> = slots
            .iter_mut()
            .map(|s| core::ptr::from_mut(s).cast())
            .collect();
        let handle = stream.map_or(core::ptr::null_mut(), |s| s.handle);
        let [gx, gy, gz] = dims.grid;
        let [bx, by, bz] = dims.block;
        // SAFETY: the argument array has one pointer per kernel parameter,
        // in order (checked above), each to an 8-byte slot holding a device
        // address or a 4-byte scalar at its start; every slot lives until
        // the call returns, which copies them; the function and its module
        // are live; the stream is null or live of this context; no `extra`.
        let status = unsafe {
            (ctx.table().launch_kernel)(
                self.handle,
                gx,
                gy,
                gz,
                bx,
                by,
                bz,
                dims.shared_mem_bytes,
                handle,
                pointers.as_mut_ptr(),
                core::ptr::null_mut(),
            )
        };
        ctx.latch().check("cuLaunchKernel", status)?;
        if let Some(s) = stream {
            s.keep_alive(&self.module, args);
            if s.capture.borrow().is_none() {
                let on = LAUNCH_PROFILE.with(|p| p.borrow().is_some());
                if on {
                    let ev = Context(Rc::clone(ctx)).event()?;
                    ev.record_on(s)?;
                    LAUNCH_PROFILE.with(|p| {
                        if let Some(v) = p.borrow_mut().as_mut() {
                            v.push((self.name, dims.grid, ev));
                        }
                    });
                }
            }
        }
        Ok(())
    }
}

/// A timing event.
pub struct Event {
    ctx: Rc<ContextInner>,
    handle: Handle,
}

impl core::fmt::Debug for Event {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("Event")
    }
}

impl Event {
    /// Record on `stream`.
    ///
    /// # Errors
    ///
    /// `Poisoned`, `Arguments` for a stream of another context, `Driver`.
    pub fn record_on(&self, stream: &Stream) -> Result<(), Refusal> {
        self.ctx.latch().gate()?;
        if !Rc::ptr_eq(&stream.ctx, &self.ctx) {
            return Err(Refusal::Arguments { kernel: "event" });
        }
        // SAFETY: a live event handle and a live stream of its context.
        self.ctx.latch().check("cuEventRecord", unsafe {
            (self.ctx.table().event_record)(self.handle, stream.handle)
        })
    }

    /// Record on the default stream.
    ///
    /// # Errors
    ///
    /// `Poisoned`, `Capture`, `Driver`.
    pub fn record(&self) -> Result<(), Refusal> {
        self.ctx.latch().gate()?;
        self.ctx.latch().refuse_while_capturing("cuEventRecord")?;
        // SAFETY: a live event handle; the null stream is the default stream.
        self.ctx.latch().check("cuEventRecord", unsafe {
            (self.ctx.table().event_record)(self.handle, core::ptr::null_mut())
        })
    }

    /// Wait for the event.
    ///
    /// # Errors
    ///
    /// `Poisoned`, `Capture`, `Driver`, including a launched kernel's fault.
    pub fn synchronize(&self) -> Result<(), Refusal> {
        self.ctx.latch().gate()?;
        self.ctx
            .latch()
            .refuse_while_capturing("cuEventSynchronize")?;
        // SAFETY: a live event handle.
        self.ctx.latch().check("cuEventSynchronize", unsafe {
            (self.ctx.table().event_synchronize)(self.handle)
        })
    }

    /// Milliseconds from `self` to `end`, both recorded and complete.
    ///
    /// # Errors
    ///
    /// `Poisoned`, `Arguments` for an `end` of another context, or `Driver`.
    pub fn elapsed_ms(&self, end: &Event) -> Result<f32, Refusal> {
        self.ctx.latch().gate()?;
        if !Rc::ptr_eq(&end.ctx, &self.ctx) {
            return Err(Refusal::Arguments { kernel: "event" });
        }
        let mut ms = 0.0_f32;
        // SAFETY: a valid out-pointer and two live event handles.
        self.ctx.latch().check("cuEventElapsedTime", unsafe {
            (self.ctx.table().event_elapsed_time)(&raw mut ms, self.handle, end.handle)
        })?;
        Ok(ms)
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        if self.ctx.latch().frees_blocked() {
            return;
        }
        // SAFETY: the event came from cuEventCreate in the context this value
        // keeps alive and is destroyed once, here.
        let status = unsafe { (self.ctx.table().event_destroy)(self.handle) };
        let _ = self.ctx.latch().check("cuEventDestroy_v2", status);
    }
}

/// What a captured launch keeps alive: a buffer's allocation or a module.
enum KeepAlive {
    Allocation(#[allow(dead_code, reason = "held, never read")] Rc<Allocation>),
    Module(#[allow(dead_code, reason = "held, never read")] Rc<ModuleInner>),
}

/// A stream that does not synchronise with the default stream
/// (`CU_STREAM_NON_BLOCKING`), the only kind a capture may use.
pub struct Stream {
    ctx: Rc<ContextInner>,
    handle: Handle,
    /// While capturing, what the recorded launches keep alive.
    capture: RefCell<Option<Vec<KeepAlive>>>,
}

impl core::fmt::Debug for Stream {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("Stream")
    }
}

/// `CU_STREAM_NON_BLOCKING`.
const STREAM_NON_BLOCKING: c_uint = 1;
/// `CU_EVENT_DISABLE_TIMING`.
const EVENT_DISABLE_TIMING: c_uint = 2;
/// `CU_STREAM_CAPTURE_MODE_THREAD_LOCAL`.
const CAPTURE_THREAD_LOCAL: c_int = 1;

impl Stream {
    /// Whether the stream is capturing.
    #[must_use]
    pub fn is_capturing(&self) -> bool {
        self.capture.borrow().is_some()
    }

    fn keep_alive(&self, module: &Rc<ModuleInner>, args: &[Arg<'_>]) {
        if let Some(kept) = self.capture.borrow_mut().as_mut() {
            kept.push(KeepAlive::Module(Rc::clone(module)));
            for a in args {
                if let Arg::Buffer(b) = a {
                    kept.push(KeepAlive::Allocation(Rc::clone(&b.alloc)));
                }
            }
        }
    }

    /// Wait for everything queued on the stream.
    ///
    /// # Errors
    ///
    /// `Poisoned`, `Capture`, `Driver`, including a launched kernel's fault.
    pub fn synchronize(&self) -> Result<(), Refusal> {
        self.ctx.latch().gate()?;
        self.ctx
            .latch()
            .refuse_while_capturing("cuStreamSynchronize")?;
        // SAFETY: a live stream handle.
        self.ctx.latch().check("cuStreamSynchronize", unsafe {
            (self.ctx.table().stream_synchronize)(self.handle)
        })
    }

    /// Make every launch queued on this stream after this call wait for
    /// `event`'s last record (on any stream of the context): the ordering
    /// of one stream's work after another's without a host wait
    /// (`cuStreamWaitEvent`).
    ///
    /// # Errors
    ///
    /// `Poisoned`; `Arguments` for an event of another context; `Capture`
    /// while this stream captures; `Symbol` without `cuStreamWaitEvent`;
    /// `Driver`.
    pub fn wait_event(&self, event: &Event) -> Result<(), Refusal> {
        self.ctx.latch().gate()?;
        if !Rc::ptr_eq(&event.ctx, &self.ctx) {
            return Err(Refusal::Arguments { kernel: "event" });
        }
        if self.is_capturing() {
            return Err(Refusal::Capture {
                call: "cuStreamWaitEvent",
            });
        }
        let wait = self.ctx.table().stream_wait_event.ok_or(Refusal::Symbol {
            name: "cuStreamWaitEvent",
        })?;
        // SAFETY: a live stream and a live event of the same context; flags 0
        // is the only flag value outside a capture.
        self.ctx.latch().check("cuStreamWaitEvent", unsafe {
            wait(self.handle, event.handle, 0)
        })
    }

    /// Record every launch `record` queues on this stream into a graph,
    /// and instantiate it. Nothing runs while it records; allocations,
    /// copies, synchronises and module loads are refused meanwhile.
    ///
    /// # Errors
    ///
    /// `Capture` for a stream already capturing; `Poisoned`, `Driver`, or
    /// `record`'s own refusal (the capture is ended and its graph freed
    /// first).
    pub fn capture(
        &self,
        record: impl FnOnce(&Stream) -> Result<(), Refusal>,
    ) -> Result<GraphExec, Refusal> {
        let latch = self.ctx.latch();
        latch.gate()?;
        if self.is_capturing() {
            return Err(Refusal::Capture {
                call: "cuStreamBeginCapture_v2",
            });
        }
        let t = self.ctx.table();
        // SAFETY: a live stream, not the default one, not capturing.
        latch.check("cuStreamBeginCapture_v2", unsafe {
            (t.stream_begin_capture)(self.handle, CAPTURE_THREAD_LOCAL)
        })?;
        *self.capture.borrow_mut() = Some(Vec::new());
        latch.capture_started();
        // From here the scope ends the capture exactly once: below on the
        // normal path, or in its Drop if `record` panics, so an unwinding
        // closure never leaves the stream capturing or the latch counting a
        // capture that is gone.
        let mut scope = CaptureScope {
            stream: self,
            open: true,
        };
        let recorded = record(self);
        let (ended, owned, kept) = scope.end();
        recorded?;
        ended?;
        if owned.handle.is_null() {
            return Err(Refusal::Nil {
                call: "cuStreamEndCapture",
            });
        }
        let mut exec: Handle = core::ptr::null_mut();
        // SAFETY: a valid out-pointer and the live graph just captured.
        latch.check("cuGraphInstantiateWithFlags", unsafe {
            (t.graph_instantiate)(&raw mut exec, owned.handle, 0)
        })?;
        if exec.is_null() {
            return Err(Refusal::Nil {
                call: "cuGraphInstantiateWithFlags",
            });
        }
        Ok(GraphExec {
            ctx: Rc::clone(&self.ctx),
            exec,
            source: Some(owned),
            kept,
        })
    }
}

/// One open capture of a stream, ended exactly once by [`CaptureScope::end`]
/// or, if the recording closure unwinds, by its `Drop`.
struct CaptureScope<'s> {
    stream: &'s Stream,
    open: bool,
}

impl CaptureScope<'_> {
    /// End the capture: `cuStreamEndCapture`, the latch's capture count, and
    /// the stream's keep-alive list, returning the status, the captured
    /// graph (owned, destroyed on drop) and what its launches named.
    fn end(&mut self) -> (Result<(), Refusal>, GraphOwned, Vec<KeepAlive>) {
        self.open = false;
        let s = self.stream;
        let latch = s.ctx.latch();
        let mut graph: Handle = core::ptr::null_mut();
        // SAFETY: the stream began capturing in Stream::capture and this scope
        // is still open (each scope ends once); a valid out-pointer.
        let ended = latch.check("cuStreamEndCapture", unsafe {
            (s.ctx.table().stream_end_capture)(s.handle, &raw mut graph)
        });
        latch.capture_ended();
        // try_borrow_mut: this also runs while unwinding, where a panic of
        // its own would abort.
        let kept = s
            .capture
            .try_borrow_mut()
            .ok()
            .and_then(|mut c| c.take())
            .unwrap_or_default();
        let owned = GraphOwned {
            ctx: Rc::clone(&s.ctx),
            handle: graph,
        };
        (ended, owned, kept)
    }
}

impl Drop for CaptureScope<'_> {
    fn drop(&mut self) {
        if self.open {
            // Unwinding out of the recording closure: end the capture, then
            // drop its graph and keep-alives.
            let _ = self.end();
        }
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        if self.ctx.latch().frees_blocked() {
            return;
        }
        // SAFETY: the stream came from cuStreamCreate in the context this
        // value keeps alive and is destroyed once, here.
        let status = unsafe { (self.ctx.table().stream_destroy)(self.handle) };
        let _ = self.ctx.latch().check("cuStreamDestroy_v2", status);
    }
}

struct GraphOwned {
    ctx: Rc<ContextInner>,
    handle: Handle,
}

impl Drop for GraphOwned {
    fn drop(&mut self) {
        if self.handle.is_null() || self.ctx.latch().frees_blocked() {
            return;
        }
        // SAFETY: the graph came from cuStreamEndCapture and is destroyed
        // once, here.
        let status = unsafe { (self.ctx.table().graph_destroy)(self.handle) };
        let _ = self.ctx.latch().check("cuGraphDestroy", status);
    }
}

/// A captured, instantiated graph of launches, replayed whole. It holds
/// every buffer and module its launches named, so none is freed while it
/// can replay.
pub struct GraphExec {
    ctx: Rc<ContextInner>,
    exec: Handle,
    source: Option<GraphOwned>,
    kept: Vec<KeepAlive>,
}

/// The name this type had before captures kept their inputs alive.
pub type Graph = GraphExec;

impl core::fmt::Debug for GraphExec {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "GraphExec({} kept)", self.kept.len())
    }
}

impl GraphExec {
    /// How many buffers and modules the graph keeps alive (one module and
    /// each buffer argument per captured launch).
    #[must_use]
    pub fn kept(&self) -> usize {
        self.kept.len()
    }

    /// Queue one replay of every recorded launch on `stream`.
    ///
    /// # Errors
    ///
    /// `Poisoned`, `Driver`; `Arguments` for a stream of another context;
    /// `Capture` for a stream that is capturing.
    pub fn launch(&self, stream: &Stream) -> Result<(), Refusal> {
        self.ctx.latch().gate()?;
        if !Rc::ptr_eq(&stream.ctx, &self.ctx) {
            return Err(Refusal::Arguments { kernel: "graph" });
        }
        if stream.is_capturing() {
            return Err(Refusal::Capture {
                call: "cuGraphLaunch",
            });
        }
        // SAFETY: a live executable graph and a live stream of its context.
        self.ctx.latch().check("cuGraphLaunch", unsafe {
            (self.ctx.table().graph_launch)(self.exec, stream.handle)
        })
    }
}

impl Drop for GraphExec {
    fn drop(&mut self) {
        if !self.ctx.latch().frees_blocked() {
            // SAFETY: the executable graph came from cuGraphInstantiate-
            // WithFlags and is destroyed once, here, before the graph it
            // came from and before the buffers and modules it keeps.
            let status = unsafe { (self.ctx.table().graph_exec_destroy)(self.exec) };
            let _ = self.ctx.latch().check("cuGraphExecDestroy", status);
        }
        // Then the source graph, then (field drop) the kept inputs.
        self.source = None;
    }
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::unwrap_used,
        clippy::panic,
        clippy::expect_used,
        reason = "test fixtures; the driver tests skip on a host without CUDA"
    )]

    use super::*;

    /// The driver and device 0, or `None` (with a note) on a host without
    /// them, where the tests below have nothing to drive.
    fn device() -> Option<(Cuda, Device)> {
        let Ok(cuda) = Cuda::load() else {
            eprintln!("no CUDA driver: skipped");
            return None;
        };
        match cuda.device(0) {
            Ok(dev) => Some((cuda, dev)),
            Err(e) => {
                eprintln!("no CUDA device ({e}): skipped");
                None
            }
        }
    }

    #[test]
    fn a_panic_inside_capture_still_ends_it() {
        let Some((cuda, dev)) = device() else {
            return;
        };
        let ctx = dev.context().unwrap();
        let stream = ctx.stream().unwrap();
        let unwound = std::panic::catch_unwind(core::panic::AssertUnwindSafe(|| {
            let _ = stream.capture(|_| panic!("inside the recording closure"));
        }));
        assert!(unwound.is_err(), "the closure's panic reaches the caller");
        // The scope's Drop ended the capture: the stream is not capturing,
        // the latch counts no capture (an allocation is allowed again), and
        // a fresh capture begins and ends cleanly.
        assert!(!stream.is_capturing());
        assert!(ctx.latch().refuse_while_capturing("test").is_ok());
        let buffer = ctx.alloc(64).unwrap();
        let graph = stream.capture(|_| Ok(())).unwrap();
        assert_eq!(graph.kept(), 0);
        drop((graph, buffer));
        stream.synchronize().unwrap();
        assert!(!cuda.is_poisoned());
        // An error from the closure ends it the same way.
        let refused = stream.capture(|_| Err(Refusal::Size));
        assert!(matches!(refused, Err(Refusal::Size)));
        assert!(!stream.is_capturing());
        assert!(ctx.latch().refuse_while_capturing("test").is_ok());
    }

    /// Pinned staging: an asynchronous upload, a launch-free device copy
    /// round trip and a download land the bytes written before each call;
    /// a second stream waits on the first by an event; ranges past either
    /// side and another context's stream are refused; nothing leaks.
    #[test]
    fn pinned_copies_are_fenced_and_ordered_by_events() {
        let Some((cuda, dev)) = device() else {
            return;
        };
        let ctx = dev.context().unwrap();
        let (a, b) = (ctx.stream().unwrap(), ctx.stream().unwrap());
        let host = ctx.pinned(256).unwrap();
        assert_eq!(cuda.live_pinned(), (1, 256));
        let buf = ctx.alloc(128).unwrap();
        let bytes: Vec<u8> = (0..128_u8).collect();
        host.write(0, &bytes).unwrap();
        buf.upload_async(&a, 0, (&host, 0), 128).unwrap();
        assert!(host.in_flight());
        // The write waits for the upload above to read the first bytes.
        host.write(0, &[0xEE; 128]).unwrap();
        assert!(!host.in_flight());
        // Ordered after the upload on stream a; stream b waits on it.
        let done = ctx.event_untimed().unwrap();
        done.record_on(&a).unwrap();
        b.wait_event(&done).unwrap();
        buf.download_async(&b, 16, (&host, 128), 64).unwrap();
        let mut out = vec![0_u8; 64];
        host.read(128, &mut out).unwrap();
        assert_eq!(Some(&out[..]), bytes.get(16..80));
        assert!(matches!(
            buf.upload_async(&a, 100, (&host, 0), 29),
            Err(Refusal::BufferTooSmall { needs: 129, .. })
        ));
        assert!(matches!(
            buf.download_async(&a, 0, (&host, 200), 57),
            Err(Refusal::BufferTooSmall { needs: 257, .. })
        ));
        assert!(matches!(
            host.write(250, &[0; 7]),
            Err(Refusal::BufferTooSmall { .. })
        ));
        let other = dev.context().unwrap();
        let foreign = other.stream().unwrap();
        assert_eq!(
            buf.upload_async(&foreign, 0, (&host, 0), 4),
            Err(Refusal::Arguments { kernel: "copy" })
        );
        assert_eq!(
            foreign.wait_event(&done),
            Err(Refusal::Arguments { kernel: "event" })
        );
        // An untimed event has no elapsed time.
        assert!(done.elapsed_ms(&done).is_err());
        assert!(matches!(ctx.pinned(0), Err(Refusal::Size)));
        // A copy still in flight at the drop is settled first.
        buf.download_async(&a, 0, (&host, 0), 128).unwrap();
        drop((host, buf, done, foreign, other, a, b, ctx));
        assert!(!cuda.is_poisoned());
        assert_eq!(cuda.live_pinned(), (0, 0));
        assert_eq!(cuda.live_allocations(), (0, 0));
    }

    #[test]
    fn elapsed_time_refuses_an_event_of_another_context() {
        let Some((cuda, dev)) = device() else {
            return;
        };
        let ctx = dev.context().unwrap();
        let other = dev.context().unwrap();
        let stream = ctx.stream().unwrap();
        let (start, end) = (ctx.event().unwrap(), ctx.event().unwrap());
        let foreign = other.event().unwrap();
        start.record_on(&stream).unwrap();
        end.record_on(&stream).unwrap();
        end.synchronize().unwrap();
        assert!(start.elapsed_ms(&end).unwrap() >= 0.0);
        assert_eq!(
            start.elapsed_ms(&foreign),
            Err(Refusal::Arguments { kernel: "event" })
        );
        drop((start, end, foreign, stream, other, ctx));
        assert!(!cuda.is_poisoned());
        assert_eq!(cuda.live_allocations(), (0, 0));
    }
}
