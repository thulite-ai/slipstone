//! Fixed size limits the bindings and file readers hold every input to.
//!
//! Each is a ceiling on bytes copied out of a driver or read from a file
//! header, so a hostile or corrupt input is refused before anything large is
//! allocated for it.

/// Bytes of a device name buffer passed to `cuDeviceGetName`.
pub const DEVICE_NAME_BYTES: usize = 256;

/// Bytes of the driver JIT's (and Metal's compiler's) error log kept in a
/// refusal.
pub const JIT_LOG_BYTES: usize = 8 * 1024;

/// Bytes of a loader or runtime message kept in a refusal.
pub const MESSAGE_BYTES: usize = 512;

/// The largest safetensors JSON header read (4 MiB). Inkling 2 Mini's largest
/// shard header is well under 1 MiB.
pub const SAFETENSORS_HEADER_BYTES_MAX: usize = 4 * 1024 * 1024;

/// The largest tensor count in one safetensors header.
pub const SAFETENSORS_TENSORS_MAX: usize = 16_384;

/// The largest tensor rank in a safetensors header.
pub const SAFETENSORS_RANK_MAX: usize = 8;

/// The longest tensor name in a safetensors header, bytes.
pub const SAFETENSORS_NAME_BYTES_MAX: usize = 512;

/// The largest `__metadata__` entry count in one safetensors header.
pub const SAFETENSORS_METADATA_MAX: usize = 4_096;
