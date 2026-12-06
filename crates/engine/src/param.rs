//! The two small types the CUDA and Metal bindings take from a kernel's
//! description: a launch parameter's kind and the words Metal reports for a
//! device.

/// A buffer's element type, as the host lays it out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Elem {
    /// IEEE binary32.
    F32,
    /// IEEE binary16.
    F16,
    /// Raw bytes (a quantized block layout such as GGUF's `Q8_0`).
    Bytes,
    /// 32-bit words.
    U32,
}

/// How a kernel uses a buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    /// Read only, for the whole launch.
    Read,
    /// Written (and possibly read).
    Write,
}

/// A kernel parameter: what the host's argument check compares a launch's
/// arguments against.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParamKind {
    /// A device buffer's address.
    Buffer {
        /// Its element type.
        elem: Elem,
        /// Its use.
        access: Access,
    },
    /// A 32-bit unsigned scalar.
    U32,
}

/// The words Metal itself reports for a device (`MTLDevice`), zero where it
/// reports none.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MetalWords {
    /// The highest N for which `supportsFamily:` answers yes to
    /// `MTLGPUFamilyAppleN` (`1000 + N`); 0 for none.
    pub apple_family: u32,
    /// The highest N for which it answers yes to `MTLGPUFamilyMetalN`
    /// (`5000 + N - 2`: Metal 3 is 5001, Metal 4 is 5002); 0 for none.
    pub metal_family: u32,
    /// `maxThreadgroupMemoryLength`, bytes.
    pub threadgroup_memory: u64,
    /// `maxBufferLength`, bytes.
    pub max_buffer_length: u64,
    /// `recommendedMaxWorkingSetSize`, bytes.
    pub working_set: u64,
    /// `hasUnifiedMemory`.
    pub unified_memory: bool,
}
