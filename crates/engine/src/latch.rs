//! The CUDA driver's sticky fault latch (`LATCH-FREE-1`) and its live
//! allocation count, in safe Rust.
//!
//! After one of [`STICKY_CODES`] the driver, in `cuda.h`'s own words,
//! leaves "the process in an inconsistent state and any further CUDA work
//! will return the same error". The latch trips on the first such code and
//! stays tripped: every later call is refused with [`Refusal::Poisoned`]
//! before it reaches the driver, and every `Drop` leaks its handle instead
//! of freeing it into a driver that has failed.
#![forbid(unsafe_code)]

use core::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::{Refusal, codes};

/// `CUresult` codes that poison the process (CUDA 13 `cuda.h`): 226
/// (`CONTAINED`), 700 (`ILLEGAL_ADDRESS`), 702 (`LAUNCH_TIMEOUT`), 710
/// (`ASSERT`), 714 to 719 (`HARDWARE_STACK_ERROR` .. `LAUNCH_FAILED`), 721
/// (`TENSOR_MEMORY_LEAK`), 810 (`MPS_CLIENT_TERMINATED`) and 911
/// (`EXTERNAL_DEVICE`).
pub const STICKY_CODES: &[i32] = &[
    226, 700, 702, 710, 714, 715, 716, 717, 718, 719, 721, 810, 911,
];

/// The first fault that tripped a latch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fault {
    /// The call that returned it.
    pub call: &'static str,
    /// Its `CUresult`.
    pub code: i32,
}

/// A sticky fail-stop latch and a live device-allocation count, one per
/// opened driver.
#[derive(Debug, Default)]
pub struct FaultLatch {
    tripped: AtomicBool,
    first: Cell<Option<Fault>>,
    live: Cell<usize>,
    live_bytes: Cell<usize>,
    pinned: Cell<usize>,
    pinned_bytes: Cell<usize>,
    capturing: Cell<usize>,
}

impl FaultLatch {
    /// An open latch with nothing allocated.
    #[must_use]
    pub fn new() -> FaultLatch {
        FaultLatch::default()
    }

    /// Whether a sticky fault has tripped the latch.
    #[must_use]
    pub fn is_poisoned(&self) -> bool {
        self.tripped.load(Ordering::Acquire)
    }

    /// The fault that tripped it, if any.
    #[must_use]
    pub fn first_fault(&self) -> Option<Fault> {
        self.first.get()
    }

    /// Refuse every operation once tripped.
    ///
    /// # Errors
    ///
    /// `Poisoned`, naming the first fault.
    pub fn gate(&self) -> Result<(), Refusal> {
        if !self.is_poisoned() {
            return Ok(());
        }
        let first = self.first.get().unwrap_or(Fault {
            call: "unknown",
            code: -1,
        });
        Err(Refusal::Poisoned {
            call: first.call,
            code: first.code,
            name: codes::name(first.code),
        })
    }

    /// Whether `Drop`s must leak rather than free (the latch is tripped).
    #[must_use]
    pub fn frees_blocked(&self) -> bool {
        self.is_poisoned()
    }

    fn trip(&self, fault: Fault) {
        if self.first.get().is_none() {
            self.first.set(Some(fault));
        }
        self.tripped.store(true, Ordering::Release);
    }

    /// Map a driver status to `Ok` or `Driver`, tripping on a sticky code.
    ///
    /// # Errors
    ///
    /// `Driver` for any non-zero status.
    pub fn check(&self, call: &'static str, status: i32) -> Result<(), Refusal> {
        if status == 0 {
            return Ok(());
        }
        if STICKY_CODES.contains(&status) {
            self.trip(Fault { call, code: status });
        }
        Err(Refusal::Driver {
            call,
            code: status,
            name: codes::name(status),
        })
    }

    /// Count an allocation of `bytes`.
    pub fn allocated(&self, bytes: usize) {
        self.live.set(self.live.get().saturating_add(1));
        self.live_bytes
            .set(self.live_bytes.get().saturating_add(bytes));
    }

    /// Count a free of `bytes`.
    pub fn freed(&self, bytes: usize) {
        self.live.set(self.live.get().saturating_sub(1));
        self.live_bytes
            .set(self.live_bytes.get().saturating_sub(bytes));
    }

    /// `(allocations, bytes)` live: allocated and not yet freed (a buffer
    /// the latch leaked stays counted).
    #[must_use]
    pub fn live(&self) -> (usize, usize) {
        (self.live.get(), self.live_bytes.get())
    }

    /// Count a page-locked host allocation of `bytes` (also counted by
    /// [`FaultLatch::allocated`]: [`FaultLatch::live`] covers both kinds).
    pub fn pinned_allocated(&self, bytes: usize) {
        self.pinned.set(self.pinned.get().saturating_add(1));
        self.pinned_bytes
            .set(self.pinned_bytes.get().saturating_add(bytes));
    }

    /// Count a page-locked host free of `bytes`.
    pub fn pinned_freed(&self, bytes: usize) {
        self.pinned.set(self.pinned.get().saturating_sub(1));
        self.pinned_bytes
            .set(self.pinned_bytes.get().saturating_sub(bytes));
    }

    /// `(allocations, bytes)` of page-locked host memory live (a part of
    /// [`FaultLatch::live`]).
    #[must_use]
    pub fn pinned_live(&self) -> (usize, usize) {
        (self.pinned.get(), self.pinned_bytes.get())
    }

    /// A stream began capturing.
    pub fn capture_started(&self) {
        self.capturing.set(self.capturing.get().saturating_add(1));
    }

    /// A stream's capture ended.
    pub fn capture_ended(&self) {
        self.capturing.set(self.capturing.get().saturating_sub(1));
    }

    /// Refuse `call` while any stream of this driver is capturing: an
    /// allocation, a synchronous copy or a synchronise would invalidate the
    /// capture.
    ///
    /// # Errors
    ///
    /// `Capture`.
    pub fn refuse_while_capturing(&self, call: &'static str) -> Result<(), Refusal> {
        if self.capturing.get() == 0 {
            Ok(())
        } else {
            Err(Refusal::Capture { call })
        }
    }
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

    #[test]
    fn every_sticky_code_is_named_in_cuda_h_order() {
        assert!(STICKY_CODES.windows(2).all(|p| p[0] < p[1]));
        assert_eq!(STICKY_CODES.len(), 13);
        for code in [
            226, 700, 702, 710, 714, 715, 716, 717, 718, 719, 721, 810, 911,
        ] {
            assert!(STICKY_CODES.contains(&code), "{code}");
        }
        for code in [1, 2, 200, 218, 400, 701, 713, 720, 999] {
            assert!(!STICKY_CODES.contains(&code), "{code}");
        }
    }

    #[test]
    fn sticky_fault_poisons_and_blocks_frees() {
        let latch = FaultLatch::new();
        assert!(latch.gate().is_ok());
        assert!(!latch.frees_blocked());
        // A plain error does not trip it.
        assert!(matches!(
            latch.check("cuMemAlloc_v2", 2),
            Err(Refusal::Driver { code: 2, .. })
        ));
        assert!(!latch.is_poisoned());
        assert!(latch.gate().is_ok());
        // An illegal address does, and stays tripped.
        assert!(matches!(
            latch.check("cuStreamSynchronize", 700),
            Err(Refusal::Driver { code: 700, .. })
        ));
        assert!(latch.is_poisoned());
        assert!(latch.frees_blocked());
        assert!(latch.check("cuLaunchKernel", 0).is_ok());
        assert!(latch.check("cuCtxSynchronize", 719).is_err());
        assert_eq!(
            latch.first_fault(),
            Some(Fault {
                call: "cuStreamSynchronize",
                code: 700
            })
        );
        match latch.gate() {
            Err(Refusal::Poisoned { call, code, name }) => {
                assert_eq!((call, code), ("cuStreamSynchronize", 700));
                assert_eq!(name, "CUDA_ERROR_ILLEGAL_ADDRESS");
            }
            other => panic!("not poisoned: {other:?}"),
        }
    }

    #[test]
    fn every_sticky_code_trips_a_fresh_latch() {
        for &code in STICKY_CODES {
            let latch = FaultLatch::new();
            assert!(latch.check("call", code).is_err());
            assert!(latch.is_poisoned(), "{code}");
        }
    }

    #[test]
    fn live_allocations_count_and_capture_refuses() {
        let latch = FaultLatch::new();
        latch.allocated(64);
        latch.allocated(32);
        assert_eq!(latch.live(), (2, 96));
        latch.freed(64);
        assert_eq!(latch.live(), (1, 32));
        latch.freed(32);
        latch.freed(32);
        assert_eq!(latch.live(), (0, 0));
        latch.pinned_allocated(16);
        assert_eq!(latch.pinned_live(), (1, 16));
        latch.pinned_freed(16);
        latch.pinned_freed(16);
        assert_eq!(latch.pinned_live(), (0, 0));
        assert!(latch.refuse_while_capturing("cuMemAlloc_v2").is_ok());
        latch.capture_started();
        assert_eq!(
            latch.refuse_while_capturing("cuMemAlloc_v2"),
            Err(Refusal::Capture {
                call: "cuMemAlloc_v2"
            })
        );
        latch.capture_ended();
        latch.capture_ended();
        assert!(latch.refuse_while_capturing("cuMemAlloc_v2").is_ok());
    }
}
