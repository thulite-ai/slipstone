//! Metal, reached through the Objective-C runtime's C entry points. Both
//! are opened at run time by path (`libobjc.A.dylib` and Metal.framework,
//! from the system's shared cache): nothing Apple-made is linked at build
//! time and no third-party crate is used. Apple silicon (arm64) only.
//!
//! Every message is `objc_msgSend` cast to the method's exact C signature
//! by [`send!`] (on arm64 one trampoline serves every return type: there is
//! no `_stret` or `_fpret` variant). Before an object is first sent a
//! selector, the runtime is asked whether its class responds to it
//! (`class_respondsToSelector`), so a missing method is a named refusal,
//! never an Objective-C exception unwinding through Rust. No Rust function
//! or block is handed to Metal (completion is waited for, not called back),
//! so no panic can cross the boundary.
//!
//! Ownership follows Cocoa's rule: an object from `new…`, `alloc`/`init…` or
//! a `Create` function is ours to `release`, once, in its owner's `Drop`;
//! every other object returned (a command buffer, an encoder, an `NSError`,
//! a name) is autoreleased and used only inside an autorelease pool pushed
//! and popped around the call. Host memory crosses only through a shared
//! buffer's `contents`, bounded by a Rust slice's length and touched only
//! when no command buffer is in flight ([`Device::run`] and
//! [`Device::run_batch`] wait for their own; a [`CommandBatch`] counts the
//! buffers it commits and every host access refuses until they are waited
//! for). Command buffers and encoders a batch holds across calls are
//! retained (+1) and released by the batch, never left to a pool.

use core::cell::Cell;
use core::ffi::{c_char, c_void};
use std::ffi::CStr;
use std::rc::Rc;

use crate::limits::{JIT_LOG_BYTES, MESSAGE_BYTES};
use crate::param::MetalWords;
use crate::param::ParamKind;

use super::dl::Library;
use crate::Refusal;

type Id = *mut c_void;
type Sel = *const c_void;

const OBJC: &str = "/usr/lib/libobjc.A.dylib";
const METAL: &str = "/System/Library/Frameworks/Metal.framework/Metal";

/// `NSUTF8StringEncoding`.
const UTF8: usize = 4;
/// `MTLResourceStorageModeShared`, default cache mode and hazard tracking.
const SHARED_STORAGE: usize = 0;
/// `MTLMathModeSafe`: IEEE-conforming, no contraction or reassociation.
const MATH_MODE_SAFE: isize = 0;
/// `MTLMathModeFast`: contraction, reassociation and fast intrinsics.
const MATH_MODE_FAST: isize = 2;
/// The most bytes `setBytes:length:atIndex:` takes (Metal's documented
/// limit for inline constant data).
pub const MAX_INLINE_BYTES: usize = 4 << 10;
/// `MTLCommandBufferStatusCompleted`.
const STATUS_COMPLETED: usize = 4;
/// `MTLGPUFamilyApple1`; `MTLGPUFamilyAppleN` is this plus `N - 1`.
const FAMILY_APPLE1: isize = 1001;
/// `MTLGPUFamilyMetal3`; Metal 4 is the next value [I].
const FAMILY_METAL3: isize = 5001;
/// The highest Apple family and Metal family asked about.
const FAMILY_PROBE_MAX: u32 = 20;

/// `MTLSize`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct MtlSize {
    width: usize,
    height: usize,
    depth: usize,
}

macro_rules! selectors {
    ($($field:ident = $name:literal),* $(,)?) => {
        /// Every selector this module sends, registered once.
        struct Sels {
            $($field: Sel,)*
        }

        impl Sels {
            fn register(
                register: unsafe extern "C" fn(*const c_char) -> Sel,
            ) -> Result<Sels, Refusal> {
                Ok(Sels {
                    $($field: {
                        // SAFETY: sel_registerName takes a NUL-terminated
                        // name and returns the runtime's unique selector.
                        let s = unsafe { register($name.as_ptr()) };
                        if s.is_null() {
                            return Err(Refusal::Selector { name: stringify!($field) });
                        }
                        s
                    },)*
                })
            }

            fn name(&self, sel: Sel) -> &'static str {
                $(if sel == self.$field {
                    return $name.to_str().unwrap_or("?");
                })*
                "?"
            }
        }
    };
}

selectors! {
    alloc = c"alloc",
    init = c"init",
    retain = c"retain",
    release = c"release",
    responds_to = c"respondsToSelector:",
    init_with_bytes = c"initWithBytes:length:encoding:",
    utf8 = c"UTF8String",
    code = c"code",
    description = c"localizedDescription",
    name = c"name",
    threadgroup_memory = c"maxThreadgroupMemoryLength",
    buffer_length = c"maxBufferLength",
    working_set = c"recommendedMaxWorkingSetSize",
    unified = c"hasUnifiedMemory",
    supports_family = c"supportsFamily:",
    new_queue = c"newCommandQueue",
    new_library = c"newLibraryWithSource:options:error:",
    new_function = c"newFunctionWithName:",
    new_pipeline = c"newComputePipelineStateWithFunction:error:",
    new_buffer = c"newBufferWithLength:options:",
    set_language = c"setLanguageVersion:",
    set_math_mode = c"setMathMode:",
    set_fast_math = c"setFastMathEnabled:",
    execution_width = c"threadExecutionWidth",
    max_threads = c"maxTotalThreadsPerThreadgroup",
    static_memory = c"staticThreadgroupMemoryLength",
    contents = c"contents",
    length = c"length",
    command_buffer = c"commandBuffer",
    compute_encoder = c"computeCommandEncoder",
    commit = c"commit",
    wait = c"waitUntilCompleted",
    status = c"status",
    error = c"error",
    gpu_start = c"GPUStartTime",
    gpu_end = c"GPUEndTime",
    set_pipeline = c"setComputePipelineState:",
    set_buffer = c"setBuffer:offset:atIndex:",
    set_bytes = c"setBytes:length:atIndex:",
    dispatch = c"dispatchThreadgroups:threadsPerThreadgroup:",
    set_tg_memory = c"setThreadgroupMemoryLength:atIndex:",
    end_encoding = c"endEncoding",
}

/// Send `$sel` to `$obj` through `objc_msgSend` cast to the method's C
/// signature: the receiver, the selector, then each `type = argument`.
/// Expands to unsafe operations; every use sits in an `unsafe` block whose
/// `// SAFETY:` note names the method's signature.
macro_rules! send {
    ($rt:expr, $obj:expr, $sel:ident $(, $t:ty = $a:expr)* => $ret:ty) => {{
        let f = core::mem::transmute::<*mut c_void, unsafe extern "C" fn(Id, Sel $(, $t)*) -> $ret>(
            $rt.msg_send,
        );
        f($obj, $rt.sels.$sel $(, $a)*)
    }};
}

/// The open runtime libraries and their entry points.
pub(crate) struct Runtime {
    get_class: unsafe extern "C" fn(*const c_char) -> Id,
    object_get_class: unsafe extern "C" fn(Id) -> Id,
    responds: unsafe extern "C" fn(Id, Sel) -> bool,
    msg_send: *mut c_void,
    pool_push: unsafe extern "C" fn() -> *mut c_void,
    pool_pop: unsafe extern "C" fn(*mut c_void),
    create_device: unsafe extern "C" fn() -> Id,
    sels: Sels,
    _metal: Library,
    _objc: Library,
}

macro_rules! entry {
    ($lib:expr, $ty:ty, $name:literal) => {{
        match $lib.symbol($name) {
            // SAFETY: the symbol is the libobjc or Metal C function of this
            // exact signature (objc/runtime.h, objc/message.h, MTLDevice.h);
            // it stays valid while its Library, kept in Runtime, is open.
            Some(p) => unsafe { core::mem::transmute::<*mut c_void, $ty>(p) },
            None => {
                return Err(Refusal::Symbol {
                    name: $name.to_str().unwrap_or("?"),
                });
            }
        }
    }};
}

fn open(path: &'static str) -> Result<Library, Refusal> {
    Library::open(path).map_err(|message| Refusal::Library {
        name: path,
        message,
    })
}

impl Runtime {
    fn load() -> Result<Runtime, Refusal> {
        let objc = open(OBJC)?;
        let metal = open(METAL)?;
        let register = entry!(
            objc,
            unsafe extern "C" fn(*const c_char) -> Sel,
            c"sel_registerName"
        );
        let msg_send = objc.symbol(c"objc_msgSend").ok_or(Refusal::Symbol {
            name: "objc_msgSend",
        })?;
        Ok(Runtime {
            get_class: entry!(
                objc,
                unsafe extern "C" fn(*const c_char) -> Id,
                c"objc_getClass"
            ),
            object_get_class: entry!(objc, unsafe extern "C" fn(Id) -> Id, c"object_getClass"),
            responds: entry!(
                objc,
                unsafe extern "C" fn(Id, Sel) -> bool,
                c"class_respondsToSelector"
            ),
            msg_send,
            pool_push: entry!(
                objc,
                unsafe extern "C" fn() -> *mut c_void,
                c"objc_autoreleasePoolPush"
            ),
            pool_pop: entry!(
                objc,
                unsafe extern "C" fn(*mut c_void),
                c"objc_autoreleasePoolPop"
            ),
            create_device: entry!(
                metal,
                unsafe extern "C" fn() -> Id,
                c"MTLCreateSystemDefaultDevice"
            ),
            sels: Sels::register(register)?,
            _metal: metal,
            _objc: objc,
        })
    }

    /// Whether `obj` (an object or a class) responds to `sel`: its class
    /// implements it, or the object says it does (`respondsToSelector:`,
    /// which Metal's forwarding wrappers answer for what they forward).
    fn responds(&self, obj: Id, sel: Sel) -> bool {
        // SAFETY: `obj` is a live, non-null object or class (every caller
        // checks for nil first); object_getClass and
        // class_respondsToSelector only read the runtime's tables.
        let (class, own, asks) = unsafe {
            let class = (self.object_get_class)(obj);
            if class.is_null() {
                return false;
            }
            (
                class,
                (self.responds)(class, sel),
                (self.responds)(class, self.sels.responds_to),
            )
        };
        if own || !asks || class.is_null() {
            return own;
        }
        // SAFETY: `-(BOOL)respondsToSelector:(SEL)`, which the class
        // implements (checked just above).
        unsafe { send!(self, obj, responds_to, Sel = sel => bool) }
    }

    /// `obj` must respond to every one of `sels`.
    fn require(&self, obj: Id, wanted: &[Sel]) -> Result<(), Refusal> {
        for &sel in wanted {
            if !self.responds(obj, sel) {
                return Err(Refusal::Selector {
                    name: self.sels.name(sel),
                });
            }
        }
        Ok(())
    }

    /// A class by name.
    fn class(&self, name: &'static CStr) -> Result<Id, Refusal> {
        // SAFETY: objc_getClass takes a NUL-terminated name and returns
        // the class or nil; it retains nothing.
        let c = unsafe { (self.get_class)(name.as_ptr()) };
        if c.is_null() {
            Err(Refusal::Nil {
                call: name.to_str().unwrap_or("objc_getClass"),
            })
        } else {
            Ok(c)
        }
    }

    /// Release an object we own (+1), once.
    fn release(&self, obj: Id) {
        if !obj.is_null() && self.responds(obj, self.sels.release) {
            // SAFETY: `obj` is an object this module owns (from new…,
            // alloc/init… or Create) and releases exactly once, here;
            // `-(oneway void)release`, checked just above.
            unsafe { send!(self, obj, release => ()) }
        }
    }

    /// A copy of an `NSString`'s text, at most `limit` bytes; inside a pool.
    fn string(&self, s: Id, limit: usize) -> String {
        if s.is_null() || !self.responds(s, self.sels.utf8) {
            return String::from("(no text)");
        }
        // SAFETY: `-(const char *)UTF8String`, on a live NSString (checked
        // above); the pointer lives as long as the enclosing pool.
        let p = unsafe { send!(self, s, utf8 => *const c_char) };
        if p.is_null() {
            return String::from("(no text)");
        }
        // SAFETY: non-null, so a NUL-terminated string owned by the
        // autoreleased string, read at once, inside the pool.
        let text = unsafe { CStr::from_ptr(p) }.to_string_lossy();
        text.chars().take(limit).collect()
    }

    /// An `NSError`'s code and description, if it is one; inside a pool.
    fn error_text(&self, err: Id, limit: usize) -> Option<(i64, String)> {
        if err.is_null()
            || self
                .require(err, &[self.sels.code, self.sels.description])
                .is_err()
        {
            return None;
        }
        // SAFETY: `-(NSInteger)code` and `-(NSString *)localizedDescription`
        // on a live NSError (checked above); the string is autoreleased.
        let (code, text) = unsafe {
            (
                send!(self, err, code => isize),
                send!(self, err, description => Id),
            )
        };
        Some((
            i64::try_from(code).unwrap_or(i64::MAX),
            self.string(text, limit),
        ))
    }

    /// The refusal for a nil result and its `NSError`; inside a pool.
    fn error(&self, call: &'static str, err: Id, limit: usize) -> Refusal {
        match self.error_text(err, limit) {
            Some((code, message)) => Refusal::Metal {
                call,
                code,
                message,
            },
            None => Refusal::Nil { call },
        }
    }

    /// A new, initialised `MTLCompileOptions` (+1, the caller releases
    /// it) that answers `release` and `setLanguageVersion:`.
    ///
    /// The setters are asked of the instance, not the class:
    /// `MTLCompileOptions` may hand back a private subclass from `init`, and
    /// on macOS 27 the class itself answers NO for its property setters.
    fn compile_options(&self) -> Result<Id, Refusal> {
        let s = &self.sels;
        let class = self.class(c"MTLCompileOptions")?;
        self.require(class, &[s.alloc])?;
        // SAFETY: `+alloc` on the MTLCompileOptions class (+1 before init).
        let blank = unsafe { send!(self, class, alloc => Id) };
        if blank.is_null() {
            return Err(Refusal::Nil {
                call: "MTLCompileOptions alloc",
            });
        }
        if let Err(e) = self.require(blank, &[s.init]) {
            self.release(blank);
            return Err(e);
        }
        // SAFETY: `-(instancetype)init`, consuming `blank`; the result is
        // +1 and the caller's to release.
        let options = unsafe { send!(self, blank, init => Id) };
        if options.is_null() {
            return Err(Refusal::Nil {
                call: "MTLCompileOptions init",
            });
        }
        if let Err(e) = self.require(options, &[s.release, s.set_language]) {
            self.release(options);
            return Err(e);
        }
        Ok(options)
    }

    /// How the compile options turn fast math off: `setMathMode:` (macOS
    /// 15 and later) when an `MTLCompileOptions` instance answers it, else
    /// the older `setFastMathEnabled:`.
    fn math_mode(&self) -> Result<&'static str, Refusal> {
        let options = self.compile_options()?;
        let mode = if self.responds(options, self.sels.set_math_mode) {
            Ok("MTLMathModeSafe")
        } else if self.responds(options, self.sels.set_fast_math) {
            Ok("fastMathEnabled NO")
        } else {
            Err(Refusal::Selector {
                name: "setMathMode: or setFastMathEnabled:",
            })
        };
        self.release(options);
        mode
    }

    /// A new `NSString` holding `text` (+1, the caller releases it).
    fn ns_string(&self, text: &str) -> Result<Id, Refusal> {
        let class = self.class(c"NSString")?;
        self.require(class, &[self.sels.alloc])?;
        // SAFETY: `+(instancetype)alloc` on the NSString class.
        let blank = unsafe { send!(self, class, alloc => Id) };
        if blank.is_null() {
            return Err(Refusal::Nil {
                call: "NSString alloc",
            });
        }
        if let Err(e) = self.require(blank, &[self.sels.init_with_bytes, self.sels.release]) {
            self.release(blank);
            return Err(e);
        }
        // SAFETY: `-(instancetype)initWithBytes:(const void *)
        // length:(NSUInteger) encoding:(NSStringEncoding)`; it copies the
        // bytes, which live through the call, and consumes `blank`.
        let s = unsafe {
            send!(self, blank, init_with_bytes,
                *const c_void = text.as_ptr().cast(),
                usize = text.len(),
                usize = UTF8
                => Id)
        };
        if s.is_null() {
            return Err(Refusal::Nil {
                call: "NSString initWithBytes:length:encoding:",
            });
        }
        Ok(s)
    }
}

/// An autorelease pool, popped on drop.
struct Pool<'a> {
    rt: &'a Runtime,
    token: *mut c_void,
}

impl<'a> Pool<'a> {
    fn push(rt: &'a Runtime) -> Pool<'a> {
        // SAFETY: objc_autoreleasePoolPush takes nothing and returns the
        // pool's token, popped once by this guard's Drop.
        let token = unsafe { (rt.pool_push)() };
        Pool { rt, token }
    }
}

impl Drop for Pool<'_> {
    fn drop(&mut self) {
        // SAFETY: the token is this guard's own push; pools are scoped by
        // these guards, so they pop in the reverse order of their pushes.
        unsafe { (self.rt.pool_pop)(self.token) }
    }
}

struct DeviceInner {
    rt: Rc<Runtime>,
    device: Id,
    queue: Id,
    math: &'static str,
    /// Command buffers committed and not yet waited for (a
    /// [`CommandBatch`]'s flushed ones); every host access to a buffer's
    /// contents refuses while it is nonzero.
    in_flight: Cell<usize>,
    /// `maxThreadgroupMemoryLength`, read at open.
    max_threadgroup_memory: usize,
}

impl Drop for DeviceInner {
    fn drop(&mut self) {
        self.rt.release(self.queue);
        self.rt.release(self.device);
    }
}

/// The system's default Metal device and one command queue on it.
pub struct Device(Rc<DeviceInner>);

impl core::fmt::Debug for Device {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("metal::Device")
    }
}

/// A kernel argument.
#[derive(Clone, Copy, Debug)]
pub enum Arg<'a> {
    /// A buffer, bound whole at offset 0.
    Buffer(&'a Buffer),
    /// A `u32` scalar, copied into the command (`setBytes`).
    U32(u32),
    /// A buffer bound at a byte offset (a multiple of 4, at most its
    /// length).
    BufferOffset(&'a Buffer, usize),
    /// Up to [`MAX_INLINE_BYTES`] bytes (a parameter struct), copied into
    /// the command (`setBytes`).
    Bytes(&'a [u8]),
}

/// One dispatch of a raw pipeline (or a typed one): `grid` threadgroups of
/// `block` threads in three dimensions, its arguments at indices `0..`,
/// and `threadgroup_mem` lengths `(index, bytes)` for its threadgroup
/// arguments.
#[derive(Clone, Copy, Debug)]
pub struct RawDispatch<'a> {
    /// The pipeline.
    pub pipeline: &'a Pipeline,
    /// Threadgroups per dimension.
    pub grid: [u32; 3],
    /// Threads per threadgroup per dimension.
    pub block: [u32; 3],
    /// Its arguments, at buffer indices `0..args.len()`.
    pub args: &'a [Arg<'a>],
    /// `(threadgroup index, bytes)` pairs.
    pub threadgroup_mem: &'a [(usize, usize)],
}

/// One dispatch: `grid` threadgroups of `block` threads.
#[derive(Clone, Copy, Debug)]
pub struct Dispatch<'a> {
    /// The pipeline.
    pub pipeline: &'a Pipeline,
    /// Threadgroups.
    pub grid: u32,
    /// Threads per threadgroup.
    pub block: u32,
    /// Its arguments, in the kernel's parameter order.
    pub args: &'a [Arg<'a>],
}

impl Device {
    /// Open the runtime and the system's default device, and make its
    /// command queue.
    ///
    /// # Errors
    ///
    /// `Library`, `Symbol`, `Selector`, `NoDevice` or `Nil`.
    pub fn open() -> Result<Device, Refusal> {
        let rt = Rc::new(Runtime::load()?);
        let _pool = Pool::push(&rt);
        // SAFETY: MTLCreateSystemDefaultDevice takes nothing and returns a
        // +1 device or nil (Create rule); released by DeviceInner's Drop.
        let device = unsafe { (rt.create_device)() };
        if device.is_null() {
            return Err(Refusal::NoDevice);
        }
        let s = &rt.sels;
        if let Err(e) = rt.require(
            device,
            &[
                s.release,
                s.name,
                s.threadgroup_memory,
                s.buffer_length,
                s.working_set,
                s.unified,
                s.supports_family,
                s.new_queue,
                s.new_library,
                s.new_pipeline,
                s.new_buffer,
            ],
        ) {
            rt.release(device);
            return Err(e);
        }
        let math = match rt.math_mode() {
            Ok(m) => m,
            Err(e) => {
                rt.release(device);
                return Err(e);
            }
        };
        // SAFETY: `-(NSUInteger)maxThreadgroupMemoryLength` (checked just
        // above), then `-(id<MTLCommandQueue>)newCommandQueue` (+1, released
        // by DeviceInner's Drop).
        let (max_threadgroup_memory, queue) = unsafe {
            (
                send!(rt, device, threadgroup_memory => usize),
                send!(rt, device, new_queue => Id),
            )
        };
        let inner = DeviceInner {
            rt: Rc::clone(&rt),
            device,
            queue,
            math,
            in_flight: Cell::new(0),
            max_threadgroup_memory,
        };
        if queue.is_null() {
            return Err(Refusal::Nil {
                call: "newCommandQueue",
            });
        }
        rt.require(queue, &[s.command_buffer])?;
        Ok(Device(Rc::new(inner)))
    }

    /// The device's name.
    ///
    /// # Errors
    ///
    /// None in practice; a nil name reads as "(no text)".
    pub fn name(&self) -> Result<String, Refusal> {
        let rt = &self.0.rt;
        let _pool = Pool::push(rt);
        // SAFETY: `-(NSString *)name` (checked at open); autoreleased,
        // copied out inside the pool.
        let s = unsafe { send!(rt, self.0.device, name => Id) };
        Ok(rt.string(s, MESSAGE_BYTES))
    }

    /// How kernels are compiled: the math mode the options set.
    #[must_use]
    pub fn math(&self) -> &'static str {
        self.0.math
    }

    /// The words the probe decides on.
    ///
    /// # Errors
    ///
    /// None in practice (every selector was checked at open).
    pub fn words(&self) -> Result<MetalWords, Refusal> {
        let rt = &self.0.rt;
        let d = self.0.device;
        let supports = |family: isize| {
            // SAFETY: `-(BOOL)supportsFamily:(MTLGPUFamily)`, checked at
            // open; an unknown family answers NO.
            unsafe { send!(rt, d, supports_family, isize = family => bool) }
        };
        let highest = |base: isize, first: u32| {
            (first..=FAMILY_PROBE_MAX)
                .rev()
                .find(|&n| {
                    let offset = isize::try_from(n.saturating_sub(first)).unwrap_or(0);
                    supports(base.saturating_add(offset))
                })
                .unwrap_or(0)
        };
        // SAFETY: four getters of the signatures named, checked at open:
        // `-(NSUInteger)maxThreadgroupMemoryLength`, `-(NSUInteger)
        // maxBufferLength`, `-(uint64_t)recommendedMaxWorkingSetSize`,
        // `-(BOOL)hasUnifiedMemory`.
        let (tg, buf, ws, unified) = unsafe {
            (
                send!(rt, d, threadgroup_memory => usize),
                send!(rt, d, buffer_length => usize),
                send!(rt, d, working_set => u64),
                send!(rt, d, unified => bool),
            )
        };
        Ok(MetalWords {
            apple_family: highest(FAMILY_APPLE1, 1),
            metal_family: highest(FAMILY_METAL3, 3),
            threadgroup_memory: u64::try_from(tg).unwrap_or(u64::MAX),
            max_buffer_length: u64::try_from(buf).unwrap_or(u64::MAX),
            working_set: ws,
            unified_memory: unified,
        })
    }

    /// Compile MSL `source` in language `version` with fast math off.
    ///
    /// # Errors
    ///
    /// `Metal` with Metal's compile log when the source does not compile;
    /// `Nil` or `Selector`.
    pub fn library(&self, source: &str, version: (u32, u32)) -> Result<MetalLibrary, Refusal> {
        self.library_with_fast_math(source, version, false)
    }

    /// Compile MSL `source` in language `version`, with fast math on
    /// (`MTLMathModeFast`, or `fastMathEnabled YES`) or off.
    ///
    /// # Errors
    ///
    /// As [`Device::library`].
    pub fn library_with_fast_math(
        &self,
        source: &str,
        version: (u32, u32),
        fast_math: bool,
    ) -> Result<MetalLibrary, Refusal> {
        let rt = &self.0.rt;
        let s = &rt.sels;
        let _pool = Pool::push(rt);
        let options = rt.compile_options()?;
        let language = usize::try_from((version.0 << 16) | version.1).unwrap_or(0);
        // SAFETY: `-(void)setLanguageVersion:(MTLLanguageVersion)`, an
        // NSUInteger enum: major << 16 | minor.
        unsafe { send!(rt, options, set_language, usize = language => ()) };
        if self.0.math == "MTLMathModeSafe" {
            let mode = if fast_math {
                MATH_MODE_FAST
            } else {
                MATH_MODE_SAFE
            };
            // SAFETY: `-(void)setMathMode:(MTLMathMode)`, an NSInteger enum
            // (answered by an instance, checked at open).
            unsafe { send!(rt, options, set_math_mode, isize = mode => ()) };
        } else {
            // SAFETY: `-(void)setFastMathEnabled:(BOOL)` (answered by an
            // instance, checked at open).
            unsafe { send!(rt, options, set_fast_math, bool = fast_math => ()) };
        }
        let text = match rt.ns_string(source) {
            Ok(t) => t,
            Err(e) => {
                rt.release(options);
                return Err(e);
            }
        };
        let mut err: Id = core::ptr::null_mut();
        // SAFETY: `-(id<MTLLibrary>)newLibraryWithSource:(NSString *)
        // options:(MTLCompileOptions *) error:(NSError **)`, checked at
        // open; the library is +1, the error autoreleased into this pool.
        let library = unsafe {
            send!(rt, self.0.device, new_library,
                Id = text,
                Id = options,
                *mut Id = &raw mut err
                => Id)
        };
        rt.release(text);
        rt.release(options);
        if library.is_null() {
            return Err(rt.error("newLibraryWithSource:options:error:", err, JIT_LOG_BYTES));
        }
        let owned = MetalLibrary {
            inner: Rc::new(LibraryInner {
                device: Rc::clone(&self.0),
                library,
            }),
            warnings: rt.error_text(err, JIT_LOG_BYTES).map(|(_, text)| text),
        };
        rt.require(library, &[s.new_function, s.release])?;
        Ok(owned)
    }

    /// A shared-storage buffer of `bytes` bytes, zero-filled.
    ///
    /// # Errors
    ///
    /// `Nil` when Metal refuses the allocation; `Selector`.
    pub fn buffer(&self, bytes: usize) -> Result<Buffer, Refusal> {
        let rt = &self.0.rt;
        // SAFETY: `-(id<MTLBuffer>)newBufferWithLength:(NSUInteger)
        // options:(MTLResourceOptions)` (+1), checked at open.
        let id = unsafe {
            send!(rt, self.0.device, new_buffer, usize = bytes.max(1), usize = SHARED_STORAGE => Id)
        };
        if id.is_null() {
            return Err(Refusal::Nil {
                call: "newBufferWithLength:options:",
            });
        }
        let mut buffer = Buffer {
            device: Rc::clone(&self.0),
            id,
            contents: core::ptr::null_mut(),
            bytes,
        };
        rt.require(id, &[rt.sels.contents, rt.sels.length, rt.sels.release])?;
        // SAFETY: `-(void *)contents` and `-(NSUInteger)length` on a live
        // shared buffer: its CPU address, valid while the buffer lives.
        let (contents, length) = unsafe {
            (
                send!(rt, id, contents => *mut c_void),
                send!(rt, id, length => usize),
            )
        };
        if contents.is_null() || length < bytes {
            return Err(Refusal::Nil { call: "contents" });
        }
        buffer.contents = contents.cast();
        // SAFETY: `contents` holds at least `bytes` bytes (checked above)
        // and nothing else uses the new buffer yet.
        unsafe { core::ptr::write_bytes(buffer.contents, 0, bytes) };
        Ok(buffer)
    }

    fn check(&self, d: &Dispatch<'_>) -> Result<(), Refusal> {
        let p = d.pipeline;
        let matches = Rc::ptr_eq(&p.library.device, &self.0)
            && p.params.as_ref().is_some_and(|params| {
                d.args.len() == params.len()
                    && d.args.iter().zip(params).all(|(a, k)| match (a, k) {
                        (Arg::Buffer(b), ParamKind::Buffer { .. }) => {
                            Rc::ptr_eq(&b.device, &self.0)
                        }
                        (Arg::U32(_), ParamKind::U32) => true,
                        _ => false,
                    })
            })
            && d.grid > 0
            && d.block > 0
            && u64::from(d.block) <= p.max_threads;
        if matches {
            Ok(())
        } else {
            Err(Refusal::Arguments { kernel: p.name })
        }
    }

    /// Whether a raw dispatch is well formed: the pipeline and every buffer
    /// on this device, at most 31 arguments, offsets in their buffers and
    /// 4-byte aligned, inline bytes nonempty and at most
    /// [`MAX_INLINE_BYTES`], no dimension zero, the threadgroup within the
    /// pipeline's limit, and the threadgroup indices below 31 and lengths
    /// multiples of 16 within the device's memory.
    fn check_raw(&self, d: &RawDispatch<'_>) -> Result<(), Refusal> {
        let p = d.pipeline;
        let args_ok = d.args.iter().all(|a| match a {
            Arg::Buffer(b) => Rc::ptr_eq(&b.device, &self.0),
            Arg::U32(_) => true,
            Arg::BufferOffset(b, offset) => {
                Rc::ptr_eq(&b.device, &self.0) && *offset <= b.bytes && offset.is_multiple_of(4)
            }
            Arg::Bytes(bytes) => !bytes.is_empty() && bytes.len() <= MAX_INLINE_BYTES,
        });
        let threads = d
            .block
            .iter()
            .try_fold(1_u64, |acc, &n| acc.checked_mul(u64::from(n)));
        let tg_total = d
            .threadgroup_mem
            .iter()
            .try_fold(0_usize, |acc, &(_, n)| acc.checked_add(n));
        // Metal's argument tables: 31 buffer and 31 threadgroup indices.
        let tg_ok = d
            .threadgroup_mem
            .iter()
            .all(|&(i, n)| i < 31 && n > 0 && n.is_multiple_of(16))
            && tg_total
                .and_then(|t| t.checked_add(usize::try_from(p.static_memory).ok()?))
                .is_some_and(|t| t <= self.0.max_threadgroup_memory);
        let ok = Rc::ptr_eq(&p.library.device, &self.0)
            && d.args.len() <= 31
            && args_ok
            && d.grid.iter().all(|&n| n > 0)
            && d.block.iter().all(|&n| n > 0)
            && threads.is_some_and(|t| t <= p.max_threads)
            && tg_ok;
        if ok {
            Ok(())
        } else {
            Err(Refusal::Arguments { kernel: p.name })
        }
    }

    /// Encode `dispatches` in order into one command buffer, commit it and
    /// wait for it; the GPU's own start-to-end time, in seconds.
    ///
    /// # Errors
    ///
    /// `Arguments` when a dispatch's arguments differ from its kernel's
    /// parameters (checked before anything is encoded); `Nil`, `Selector`;
    /// `Metal` with the command buffer's error.
    pub fn run(&self, dispatches: &[Dispatch<'_>]) -> Result<f64, Refusal> {
        for d in dispatches {
            self.check(d)?;
        }
        let mut batch = self.batch()?;
        for d in dispatches {
            batch.encode(d.pipeline, [d.grid, 1, 1], [d.block, 1, 1], d.args, &[]);
        }
        batch.finish()
    }

    /// Encode every one of `dispatches` (each checked first, as
    /// [`CommandBatch::dispatch`]) into ONE command buffer and ONE compute
    /// encoder, commit it and wait for it; the GPU's start-to-end time, in
    /// seconds.
    ///
    /// # Errors
    ///
    /// `Arguments` for a malformed dispatch (nothing is committed); as
    /// [`CommandBatch::finish`].
    pub fn run_batch(&self, dispatches: &[RawDispatch<'_>]) -> Result<f64, Refusal> {
        for d in dispatches {
            self.check_raw(d)?;
        }
        let mut batch = self.batch()?;
        for d in dispatches {
            batch.encode(d.pipeline, d.grid, d.block, d.args, d.threadgroup_mem);
        }
        batch.finish()
    }

    /// A new command buffer and compute encoder on the device's queue, to
    /// encode dispatches into one at a time ([`CommandBatch::dispatch`]).
    ///
    /// # Errors
    ///
    /// `Nil` or `Selector`.
    pub fn batch(&self) -> Result<CommandBatch<'_>, Refusal> {
        let (cb, enc) = self.open_encoder()?;
        Ok(CommandBatch {
            device: self,
            cb,
            enc,
            committed: Vec::new(),
            dispatches: 0,
        })
    }

    /// A retained (+1) command buffer and compute encoder, each answering
    /// every selector a batch sends it.
    fn open_encoder(&self) -> Result<(Id, Id), Refusal> {
        let rt = &self.0.rt;
        let s = &rt.sels;
        let _pool = Pool::push(rt);
        // SAFETY: `-(id<MTLCommandBuffer>)commandBuffer` (checked at open),
        // autoreleased into this pool.
        let cb = unsafe { send!(rt, self.0.queue, command_buffer => Id) };
        if cb.is_null() {
            return Err(Refusal::Nil {
                call: "commandBuffer",
            });
        }
        rt.require(
            cb,
            &[
                s.retain,
                s.release,
                s.compute_encoder,
                s.commit,
                s.wait,
                s.status,
                s.error,
                s.gpu_start,
                s.gpu_end,
            ],
        )?;
        // SAFETY: `-(id<MTLComputeCommandEncoder>)computeCommandEncoder`,
        // autoreleased into this pool.
        let enc = unsafe { send!(rt, cb, compute_encoder => Id) };
        if enc.is_null() {
            return Err(Refusal::Nil {
                call: "computeCommandEncoder",
            });
        }
        if let Err(e) = rt.require(
            enc,
            &[
                s.retain,
                s.release,
                s.set_pipeline,
                s.set_buffer,
                s.set_bytes,
                s.set_tg_memory,
                s.dispatch,
                s.end_encoding,
            ],
        ) {
            if rt.responds(enc, s.end_encoding) {
                // SAFETY: `-(void)endEncoding`: an encoder must be ended
                // before it is released (here, by the pool).
                unsafe { send!(rt, enc, end_encoding => ()) };
            }
            return Err(e);
        }
        // SAFETY: `-(instancetype)retain` on both (checked above): each is
        // then +1 ours, released once by the batch, and outlives the pool.
        unsafe {
            send!(rt, cb, retain => Id);
            send!(rt, enc, retain => Id);
        }
        Ok((cb, enc))
    }

    /// Wait for a committed command buffer, take its GPU times, release it
    /// and count it out of flight; `Metal` with its error unless it
    /// completed.
    fn wait_release(&self, cb: Id) -> Result<(f64, f64), Refusal> {
        let rt = &self.0.rt;
        let _pool = Pool::push(rt);
        // SAFETY: `-(void)waitUntilCompleted` and `-(MTLCommandBufferStatus)
        // status` on our retained, committed buffer (checked at creation).
        let status = unsafe {
            send!(rt, cb, wait => ());
            send!(rt, cb, status => usize)
        };
        self.0
            .in_flight
            .set(self.0.in_flight.get().saturating_sub(1));
        let result = if status == STATUS_COMPLETED {
            // SAFETY: `-(CFTimeInterval)GPUStartTime` and `GPUEndTime`
            // (doubles, seconds), valid once the buffer completed.
            Ok(unsafe {
                (
                    send!(rt, cb, gpu_start => f64),
                    send!(rt, cb, gpu_end => f64),
                )
            })
        } else {
            // SAFETY: `-(NSError *)error`, autoreleased into this pool.
            let err = unsafe { send!(rt, cb, error => Id) };
            Err(rt.error("command buffer", err, MESSAGE_BYTES))
        };
        rt.release(cb);
        result
    }
}

/// A command buffer being encoded: dispatches go into its one compute
/// encoder as they are given ([`CommandBatch::dispatch`]), and
/// [`CommandBatch::finish`] commits and waits. [`CommandBatch::flush`]
/// commits what is encoded so far without waiting (the GPU starts on it
/// while the rest is encoded) and opens the next buffer; while any flushed
/// buffer is in flight every buffer's host access refuses, and finish (or
/// drop) waits for them all, so host memory is never touched while the GPU
/// may use it.
pub struct CommandBatch<'d> {
    device: &'d Device,
    cb: Id,
    enc: Id,
    committed: Vec<Id>,
    dispatches: usize,
}

impl core::fmt::Debug for CommandBatch<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "metal::CommandBatch({} dispatches)", self.dispatches)
    }
}

impl CommandBatch<'_> {
    /// Check `d` (as [`Device::run_batch`]) and encode it.
    ///
    /// # Errors
    ///
    /// `Arguments` for a malformed dispatch (nothing is encoded); `Nil`
    /// after a flush that could not open the next buffer.
    pub fn dispatch(&mut self, d: &RawDispatch<'_>) -> Result<(), Refusal> {
        if self.enc.is_null() {
            return Err(Refusal::Nil {
                call: "computeCommandEncoder",
            });
        }
        self.device.check_raw(d)?;
        self.encode(d.pipeline, d.grid, d.block, d.args, d.threadgroup_mem);
        Ok(())
    }

    /// Dispatches encoded so far.
    #[must_use]
    pub const fn dispatches(&self) -> usize {
        self.dispatches
    }

    /// Encode one checked dispatch.
    fn encode(
        &mut self,
        pipeline: &Pipeline,
        grid: [u32; 3],
        block: [u32; 3],
        args: &[Arg<'_>],
        threadgroup_mem: &[(usize, usize)],
    ) {
        let rt = &self.device.0.rt;
        let enc = self.enc;
        let size = |n: [u32; 3]| MtlSize {
            width: usize::try_from(n[0]).unwrap_or(0),
            height: usize::try_from(n[1]).unwrap_or(0),
            depth: usize::try_from(n[2]).unwrap_or(0),
        };
        let (grid, block) = (size(grid), size(block));
        // The messages: setComputePipelineState:(id), setBuffer:(id) offset:
        // atIndex:(NSUInteger x2), setBytes:(const void *) length:atIndex:,
        // setThreadgroupMemoryLength:atIndex:(NSUInteger x2) and
        // dispatchThreadgroups:threadsPerThreadgroup:(MTLSize x2).
        // SAFETY: the encoder answers each (checked when opened); every object
        // is live (borrowed, and Metal retains what a buffer references), each
        // offset lies in its buffer and setBytes copies at most
        // MAX_INLINE_BYTES at once from a live slice (checked by the caller).
        unsafe {
            send!(rt, enc, set_pipeline, Id = pipeline.id => ());
            for (i, a) in args.iter().enumerate() {
                match a {
                    Arg::Buffer(b) => {
                        send!(rt, enc, set_buffer, Id = b.id, usize = 0, usize = i => ());
                    }
                    Arg::BufferOffset(b, offset) => {
                        send!(rt, enc, set_buffer, Id = b.id, usize = *offset, usize = i => ());
                    }
                    Arg::U32(v) => {
                        let p: *const u32 = v;
                        send!(rt, enc, set_bytes,
                            *const c_void = p.cast(),
                            usize = 4,
                            usize = i
                            => ());
                    }
                    Arg::Bytes(bytes) => {
                        send!(rt, enc, set_bytes,
                            *const c_void = bytes.as_ptr().cast(),
                            usize = bytes.len(),
                            usize = i
                            => ());
                    }
                }
            }
            for &(index, bytes) in threadgroup_mem {
                send!(rt, enc, set_tg_memory, usize = bytes, usize = index => ());
            }
            send!(rt, enc, dispatch, MtlSize = grid, MtlSize = block => ());
        }
        self.dispatches = self.dispatches.saturating_add(1);
    }

    /// End the encoder, release it and commit the buffer (counted in
    /// flight).
    fn commit_current(&mut self) {
        let rt = &self.device.0.rt;
        // SAFETY: `-(void)endEncoding` then `-(void)commit`, answered by
        // the encoder and the buffer (checked when they were opened), in
        // the order Metal requires; the encoder is ours (+1) and released
        // once, here.
        unsafe {
            send!(rt, self.enc, end_encoding => ());
            send!(rt, self.cb, commit => ());
        }
        rt.release(self.enc);
        self.enc = core::ptr::null_mut();
        let inner = &self.device.0;
        inner.in_flight.set(inner.in_flight.get().saturating_add(1));
        self.committed.push(self.cb);
        self.cb = core::ptr::null_mut();
    }

    /// Commit what is encoded so far without waiting and open the next
    /// command buffer (the queue runs them in order).
    ///
    /// # Errors
    ///
    /// As [`Device::batch`]; the batch is then empty and finish only waits.
    pub fn flush(&mut self) -> Result<(), Refusal> {
        if !self.enc.is_null() {
            self.commit_current();
        }
        let (cb, enc) = self.device.open_encoder()?;
        self.cb = cb;
        self.enc = enc;
        Ok(())
    }

    /// Commit what is encoded so far, wait on and release the oldest committed
    /// command buffers whenever more than `max_in_flight` are queued, and open
    /// the next encoder. Keeps memory and GPU error latency bounded during long
    /// prefills.
    ///
    /// # Errors
    ///
    /// Returns the first GPU fault observed while retiring older buffers or any
    /// error opening the next encoder.
    pub fn flush_bounded(&mut self, max_in_flight: usize) -> Result<(), Refusal> {
        if !self.enc.is_null() {
            self.commit_current();
        }
        let keep = max_in_flight.max(1);
        while self.committed.len() > keep {
            let oldest = self.committed.remove(0);
            let _ = self.device.wait_release(oldest)?;
        }
        let (cb, enc) = self.device.open_encoder()?;
        self.cb = cb;
        self.enc = enc;
        Ok(())
    }

    /// Commit the batch and wait for every buffer it committed; the GPU's
    /// time from the first buffer's start to the last one's end, seconds.
    ///
    /// # Errors
    ///
    /// `Metal` with a command buffer's error (after every one is waited
    /// for).
    pub fn finish(mut self) -> Result<f64, Refusal> {
        if !self.enc.is_null() {
            self.commit_current();
        }
        let mut first: Option<f64> = None;
        let mut last = 0.0_f64;
        let mut fault = None;
        for cb in core::mem::take(&mut self.committed) {
            match self.device.wait_release(cb) {
                Ok((start, end)) => {
                    first.get_or_insert(start);
                    last = end;
                }
                Err(e) => {
                    fault.get_or_insert(e);
                }
            }
        }
        match fault {
            Some(e) => Err(e),
            None => Ok(last - first.unwrap_or(last)),
        }
    }
}

impl CommandBatch<'_> {
    /// [`CommandBatch::finish`], each committed buffer's own GPU time
    /// (start to end) in commit order: a profile when every dispatch was
    /// flushed into a buffer of its own.
    ///
    /// # Errors
    ///
    /// As [`CommandBatch::finish`].
    pub fn finish_each(mut self) -> Result<Vec<f64>, Refusal> {
        if !self.enc.is_null() {
            self.commit_current();
        }
        let mut times = Vec::new();
        let mut fault = None;
        for cb in core::mem::take(&mut self.committed) {
            match self.device.wait_release(cb) {
                Ok((start, end)) => times.push(end - start),
                Err(e) => {
                    fault.get_or_insert(e);
                }
            }
        }
        match fault {
            Some(e) => Err(e),
            None => Ok(times),
        }
    }
}

impl Drop for CommandBatch<'_> {
    fn drop(&mut self) {
        let rt = &self.device.0.rt;
        if !self.enc.is_null() {
            // SAFETY: `-(void)endEncoding` on our retained encoder (checked
            // when opened): it must be ended before it is released; the
            // buffer is released uncommitted.
            unsafe { send!(rt, self.enc, end_encoding => ()) };
            rt.release(self.enc);
        }
        rt.release(self.cb);
        for cb in core::mem::take(&mut self.committed) {
            // A dropped batch still waits for what it committed.
            let _ = self.device.wait_release(cb);
        }
    }
}

/// A compiled library's handle, shared by its pipelines.
struct LibraryInner {
    device: Rc<DeviceInner>,
    library: Id,
}

impl Drop for LibraryInner {
    fn drop(&mut self) {
        self.device.rt.release(self.library);
    }
}

/// A compiled MSL library.
pub struct MetalLibrary {
    inner: Rc<LibraryInner>,
    /// Metal's warnings, when it compiled with any.
    pub warnings: Option<String>,
}

impl core::fmt::Debug for MetalLibrary {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("metal::MetalLibrary")
    }
}

impl MetalLibrary {
    /// The compute pipeline for the library's function `name`, whose
    /// parameters are `params`.
    ///
    /// # Errors
    ///
    /// `Name`; `Nil` when the library has no such function; `Metal` when
    /// the pipeline is refused.
    pub fn pipeline(self, name: &'static str, params: Vec<ParamKind>) -> Result<Pipeline, Refusal> {
        self.make_pipeline(name, Some(params))
    }

    /// The compute pipeline for the library's function `name`, for
    /// [`RawDispatch`]es (no parameter list: each dispatch is checked for
    /// its buffers' device, offsets and inline lengths); the library may
    /// make any number.
    ///
    /// # Errors
    ///
    /// As [`MetalLibrary::pipeline`].
    pub fn raw_pipeline(&self, name: &'static str) -> Result<Pipeline, Refusal> {
        self.make_pipeline(name, None)
    }

    fn make_pipeline(
        &self,
        name: &'static str,
        params: Option<Vec<ParamKind>>,
    ) -> Result<Pipeline, Refusal> {
        let device = &self.inner.device;
        let rt = Rc::clone(&device.rt);
        let s = &rt.sels;
        let _pool = Pool::push(&rt);
        let text = rt.ns_string(name)?;
        // SAFETY: `-(id<MTLFunction>)newFunctionWithName:(NSString *)`
        // (+1, released below), checked at compile.
        let function = unsafe { send!(rt, self.inner.library, new_function, Id = text => Id) };
        rt.release(text);
        if function.is_null() {
            return Err(Refusal::Nil {
                call: "newFunctionWithName:",
            });
        }
        let mut err: Id = core::ptr::null_mut();
        // SAFETY: `-(id<MTLComputePipelineState>)
        // newComputePipelineStateWithFunction:error:` (+1), checked at
        // open; the error is autoreleased into this pool.
        let id = unsafe {
            send!(rt, device.device, new_pipeline, Id = function, *mut Id = &raw mut err => Id)
        };
        rt.release(function);
        if id.is_null() {
            return Err(rt.error(
                "newComputePipelineStateWithFunction:error:",
                err,
                JIT_LOG_BYTES,
            ));
        }
        let mut pipeline = Pipeline {
            library: Rc::clone(&self.inner),
            warnings: self.warnings.clone(),
            id,
            name,
            params,
            execution_width: 0,
            max_threads: 0,
            static_memory: 0,
        };
        rt.require(
            id,
            &[s.execution_width, s.max_threads, s.static_memory, s.release],
        )?;
        // SAFETY: three NSUInteger getters on a live pipeline, checked above.
        let (w, m, st) = unsafe {
            (
                send!(rt, id, execution_width => usize),
                send!(rt, id, max_threads => usize),
                send!(rt, id, static_memory => usize),
            )
        };
        pipeline.execution_width = u64::try_from(w).unwrap_or(0);
        pipeline.max_threads = u64::try_from(m).unwrap_or(0);
        pipeline.static_memory = u64::try_from(st).unwrap_or(0);
        Ok(pipeline)
    }
}

/// A compute pipeline, holding its library.
pub struct Pipeline {
    library: Rc<LibraryInner>,
    warnings: Option<String>,
    id: Id,
    name: &'static str,
    /// The typed parameter list (`None` for a raw pipeline).
    params: Option<Vec<ParamKind>>,
    /// `threadExecutionWidth`: the SIMD-group's lanes.
    pub execution_width: u64,
    /// `maxTotalThreadsPerThreadgroup`.
    pub max_threads: u64,
    /// `staticThreadgroupMemoryLength`, bytes.
    pub static_memory: u64,
}

impl core::fmt::Debug for Pipeline {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "metal::Pipeline({})", self.name)
    }
}

impl Pipeline {
    /// Metal's compile warnings, if any.
    #[must_use]
    pub fn warnings(&self) -> Option<&str> {
        self.warnings.as_deref()
    }

    /// The kernel function's name.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        self.name
    }
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        self.library.device.rt.release(self.id);
    }
}

/// A shared-storage buffer.
pub struct Buffer {
    device: Rc<DeviceInner>,
    id: Id,
    contents: *mut u8,
    bytes: usize,
}

impl core::fmt::Debug for Buffer {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "metal::Buffer({} bytes)", self.bytes)
    }
}

impl Buffer {
    /// Its length in bytes.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// `offset..offset + len` when it lies in the buffer and no command
    /// buffer is in flight on the device.
    fn span(&self, offset: usize, len: usize) -> Result<(), Refusal> {
        if self.device.in_flight.get() != 0 {
            return Err(Refusal::Nil {
                call: "buffer contents while a command buffer is in flight",
            });
        }
        match offset.checked_add(len) {
            Some(end) if end <= self.bytes => Ok(()),
            _ => Err(Refusal::BufferTooSmall {
                needs: offset.saturating_add(len),
                has: self.bytes,
            }),
        }
    }

    /// Copy `source` to the buffer's start.
    ///
    /// # Errors
    ///
    /// `BufferTooSmall`; `Nil` while a command buffer is in flight.
    pub fn upload(&self, source: &[u8]) -> Result<(), Refusal> {
        self.upload_at(0, source)
    }

    /// Copy `source` into the buffer at byte `offset`.
    ///
    /// # Errors
    ///
    /// `BufferTooSmall` past the end; `Nil` while a command buffer is in
    /// flight.
    pub fn upload_at(&self, offset: usize, source: &[u8]) -> Result<(), Refusal> {
        self.span(offset, source.len())?;
        // SAFETY: `contents` is the live buffer's CPU address of at least
        // `bytes` bytes and `offset + len <= bytes` (checked by span); no
        // command buffer is in flight (span checks the device's count, and
        // every batch waits for its own), and a Rust slice never overlaps
        // a Metal allocation.
        unsafe {
            core::ptr::copy_nonoverlapping(
                source.as_ptr(),
                self.contents.add(offset),
                source.len(),
            );
        };
        Ok(())
    }

    /// Copy the buffer's start into `out`.
    ///
    /// # Errors
    ///
    /// `BufferTooSmall`; `Nil` while a command buffer is in flight.
    pub fn download(&self, out: &mut [u8]) -> Result<(), Refusal> {
        self.download_at(0, out)
    }

    /// Copy `out.len()` bytes from byte `offset` of the buffer into `out`.
    ///
    /// # Errors
    ///
    /// As [`Buffer::upload_at`].
    pub fn download_at(&self, offset: usize, out: &mut [u8]) -> Result<(), Refusal> {
        self.span(offset, out.len())?;
        // SAFETY: as for upload_at, in the other direction.
        unsafe {
            core::ptr::copy_nonoverlapping(self.contents.add(offset), out.as_mut_ptr(), out.len());
        };
        Ok(())
    }

    /// Zero the whole buffer.
    ///
    /// # Errors
    ///
    /// `Nil` while a command buffer is in flight.
    pub fn zero(&self) -> Result<(), Refusal> {
        self.zero_range(0, self.bytes)
    }

    /// Zero `len` bytes from byte `offset`.
    ///
    /// # Errors
    ///
    /// As [`Buffer::upload_at`].
    pub fn zero_range(&self, offset: usize, len: usize) -> Result<(), Refusal> {
        self.span(offset, len)?;
        // SAFETY: the range lies in the live buffer's contents (checked by
        // span) and no command buffer is in flight.
        unsafe { core::ptr::write_bytes(self.contents.add(offset), 0, len) };
        Ok(())
    }

    /// Copy `len` bytes from byte `src_off` of `src` to byte `dst_off` of
    /// this buffer (host memory on unified memory; the two may be one
    /// buffer, and the ranges may overlap).
    ///
    /// # Errors
    ///
    /// As [`Buffer::upload_at`], for either range.
    pub fn copy_from(
        &self,
        dst_off: usize,
        src: &Buffer,
        src_off: usize,
        len: usize,
    ) -> Result<(), Refusal> {
        self.span(dst_off, len)?;
        src.span(src_off, len)?;
        // SAFETY: both ranges lie in their live buffers' contents (checked
        // by span) and no command buffer is in flight on either device;
        // `copy` permits overlap (the same buffer).
        unsafe { core::ptr::copy(src.contents.add(src_off), self.contents.add(dst_off), len) };
        Ok(())
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        self.device.rt.release(self.id);
    }
}
