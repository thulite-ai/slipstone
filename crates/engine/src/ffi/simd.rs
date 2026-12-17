//! Runtime-dispatched CPU SIMD micro-kernels (`AVX-512F`/`VNNI`, `AVX2+FMA`,
//! `NEON`, `DotProd`, `I8MM`) with deterministic scalar fallbacks.
//!
//! Lives inside `crates/engine/src/ffi/` so every `unsafe` intrinsic call stays
//! within the workspace's single audited `unsafe` boundary (`tests/lints.rs`).
//! All public entry points are safe, bounds-checked, and never require callers
//! to align slices or pad lengths to vector widths.

use std::sync::OnceLock;

/// Detected host CPU SIMD capabilities (queried once per process).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "direct 1:1 mirror of hardware ISA feature flags"
)]
pub struct CpuSimdCaps {
    /// Target architecture label (`"x86_64"`, `"aarch64"`, etc.).
    pub arch: &'static str,
    /// x86-64 AVX-512 Foundation (512-bit FP32/FP64 FMA).
    pub avx512f: bool,
    /// x86-64 AVX-512 Byte/Word (512-bit integer loads/shuffles).
    pub avx512bw: bool,
    /// x86-64 AVX-512 Vector Neural Network Instructions (`vpdpbusd`).
    pub avx512_vnni: bool,
    /// x86-64 AVX-512 BF16 (`vdpbf16ps`).
    pub avx512_bf16: bool,
    /// x86-64 AVX2 + FMA3 (256-bit FP32/FP64 FMA & INT8).
    pub avx2_fma: bool,
    /// `AArch64` Advanced SIMD (`NEON`).
    pub neon: bool,
    /// `AArch64` `FEAT_DotProd` (`sdot`).
    pub dotprod: bool,
    /// `AArch64` `FEAT_I8MM` (`smmla` 2x8x2 INT8 matrix multiply).
    pub i8mm: bool,
    /// `AArch64` `FEAT_BF16` (`bfdot` / `bfmmla`).
    pub arm_bf16: bool,
    /// `AArch64` `FEAT_SME2` (Scalable Matrix Extension 2, e.g. Apple M4/M5/M6).
    pub sme2: bool,
}

impl CpuSimdCaps {
    /// Short active micro-kernel tier label for telemetry and `slipstone doctor`.
    #[must_use]
    pub const fn active_tier(&self) -> &'static str {
        if self.avx512f && self.avx512_vnni {
            "AVX-512F + AVX-512 VNNI"
        } else if self.avx512f {
            "AVX-512F"
        } else if self.avx2_fma {
            "AVX2 + FMA"
        } else if self.neon && self.i8mm && self.dotprod {
            "NEON + DotProd + I8MM"
        } else if self.neon && self.dotprod {
            "NEON + DotProd"
        } else if self.neon {
            "NEON"
        } else {
            "scalar"
        }
    }

    /// Detailed human-readable capability string for `slipstone doctor`.
    #[must_use]
    pub fn summary(&self) -> String {
        let mut feats = Vec::new();
        if self.avx512f {
            feats.push("AVX-512F");
        }
        if self.avx512bw {
            feats.push("AVX-512BW");
        }
        if self.avx512_vnni {
            feats.push("AVX-512 VNNI");
        }
        if self.avx512_bf16 {
            feats.push("AVX-512 BF16");
        }
        if self.avx2_fma {
            feats.push("AVX2+FMA");
        }
        if self.neon {
            feats.push("NEON");
        }
        if self.dotprod {
            feats.push("DotProd");
        }
        if self.i8mm {
            feats.push("I8MM");
        }
        if self.arm_bf16 {
            feats.push("BF16");
        }
        if self.sme2 {
            feats.push("SME2");
        }
        if feats.is_empty() {
            format!("{} (scalar)", self.arch)
        } else {
            format!(
                "{} ({}; active: {})",
                self.arch,
                feats.join(", "),
                self.active_tier()
            )
        }
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn macos_sysctl_bool(name: &std::ffi::CStr) -> bool {
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const std::ffi::c_char,
            oldp: *mut std::ffi::c_void,
            oldlenp: *mut usize,
            newp: *const std::ffi::c_void,
            newlen: usize,
        ) -> std::ffi::c_int;
    }
    let mut val: i32 = 0;
    let mut len: usize = size_of::<i32>();
    // SAFETY: `name` is a NUL-terminated CStr; `val` and `len` are valid writable
    // stack locals matching `len = size_of::<i32>()`, and `newp` is null (read-only).
    let rc = unsafe {
        sysctlbyname(
            name.as_ptr(),
            (&raw mut val).cast(),
            &raw mut len,
            std::ptr::null(),
            0,
        )
    };
    rc == 0 && val != 0
}

fn detect_caps() -> CpuSimdCaps {
    #[cfg(target_arch = "x86_64")]
    {
        CpuSimdCaps {
            arch: "x86_64",
            avx512f: std::arch::is_x86_feature_detected!("avx512f"),
            avx512bw: std::arch::is_x86_feature_detected!("avx512bw"),
            avx512_vnni: std::arch::is_x86_feature_detected!("avx512vnni"),
            avx512_bf16: std::arch::is_x86_feature_detected!("avx512bf16"),
            avx2_fma: std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma"),
            neon: false,
            dotprod: false,
            i8mm: false,
            arm_bf16: false,
            sme2: false,
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        #[cfg(target_os = "macos")]
        let sme2 = macos_sysctl_bool(c"hw.optional.arm.FEAT_SME2");
        // SME2 probing is currently macOS-only (`sysctlbyname`); Linux AArch64 reports `false`.
        #[cfg(not(target_os = "macos"))]
        let sme2 = false;
        CpuSimdCaps {
            arch: "aarch64",
            avx512f: false,
            avx512bw: false,
            avx512_vnni: false,
            avx512_bf16: false,
            avx2_fma: false,
            neon: std::arch::is_aarch64_feature_detected!("neon"),
            dotprod: std::arch::is_aarch64_feature_detected!("dotprod"),
            i8mm: std::arch::is_aarch64_feature_detected!("i8mm"),
            arm_bf16: std::arch::is_aarch64_feature_detected!("bf16"),
            sme2,
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        CpuSimdCaps {
            arch: std::env::consts::ARCH,
            avx512f: false,
            avx512bw: false,
            avx512_vnni: false,
            avx512_bf16: false,
            avx2_fma: false,
            neon: false,
            dotprod: false,
            i8mm: false,
            arm_bf16: false,
            sme2: false,
        }
    }
}

/// Return cached runtime-detected CPU SIMD capabilities.
#[must_use]
pub fn caps() -> CpuSimdCaps {
    static CAPS: OnceLock<CpuSimdCaps> = OnceLock::new();
    *CAPS.get_or_init(detect_caps)
}

// ============================================================================
// Scalar reference implementations (also used for tails and oracle tests)
// ============================================================================

#[inline]
fn dot_f64_scalar(a: &[f64], b: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    for (&x, &y) in a.iter().zip(b) {
        sum = x.mul_add(y, sum);
    }
    sum
}

#[inline]
fn axpy_f64_scalar(dst: &mut [f64], alpha: f64, x: &[f64]) {
    for (d, &v) in dst.iter_mut().zip(x) {
        *d = alpha.mul_add(v, *d);
    }
}

#[inline]
#[allow(
    clippy::many_single_char_names,
    reason = "standard Givens rotation parameters (p, q, c, s)"
)]
fn givens_rotate_f64_scalar(p: &mut [f64], q: &mut [f64], c: f64, s: f64) {
    for (pv, qv) in p.iter_mut().zip(q.iter_mut()) {
        let a = *pv;
        let b = *qv;
        *pv = c.mul_add(a, -(s * b));
        *qv = s.mul_add(a, c * b);
    }
}

#[inline]
fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0_f32;
    for (&x, &y) in a.iter().zip(b) {
        sum = x.mul_add(y, sum);
    }
    sum
}

#[inline]
fn axpy_f32_scalar(dst: &mut [f32], alpha: f32, x: &[f32]) {
    for (d, &v) in dst.iter_mut().zip(x) {
        *d = alpha.mul_add(v, *d);
    }
}

#[inline]
fn bf16_to_f32_scalar(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

#[inline]
fn bf16_dot_f32_scalar(w_bf16: &[u16], x: &[f32]) -> f32 {
    let mut sum = 0.0_f32;
    for (&w, &v) in w_bf16.iter().zip(x) {
        sum = bf16_to_f32_scalar(w).mul_add(v, sum);
    }
    sum
}

#[inline]
fn i8_dot_i32_scalar(a: &[i8], b: &[i8]) -> i32 {
    let mut sum = 0_i32;
    for (&x, &y) in a.iter().zip(b) {
        sum = sum.wrapping_add(i32::from(x).wrapping_mul(i32::from(y)));
    }
    sum
}

// ============================================================================
// x86_64 micro-kernels (AVX-512F / AVX-512 VNNI / AVX2 + FMA)
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[allow(
    clippy::arithmetic_side_effects,
    clippy::many_single_char_names,
    reason = "loop bounds ensure pointer offsets stay strictly within slice length; standard Givens/GEMV notation"
)]
mod x86 {
    use std::arch::x86_64::{
        __m128i, __m256, __m256d, __m256i, __m512, __m512d, __m512i, _mm_add_epi32, _mm_add_pd,
        _mm_add_ps, _mm_cvtsd_f64, _mm_cvtsi128_si32, _mm_cvtss_f32, _mm_hadd_epi32,
        _mm_loadu_si128, _mm_movehl_ps, _mm_shuffle_ps, _mm_unpackhi_pd, _mm256_add_epi32,
        _mm256_add_pd, _mm256_add_ps, _mm256_castpd256_pd128, _mm256_castps256_ps128,
        _mm256_castsi256_ps, _mm256_castsi256_si128, _mm256_cvtepi8_epi16, _mm256_cvtepu16_epi32,
        _mm256_extractf128_pd, _mm256_extractf128_ps, _mm256_extracti128_si256, _mm256_fmadd_pd,
        _mm256_fmadd_ps, _mm256_fnmadd_pd, _mm256_loadu_pd, _mm256_loadu_ps, _mm256_loadu_si256,
        _mm256_madd_epi16, _mm256_mul_pd, _mm256_set1_pd, _mm256_set1_ps, _mm256_setzero_pd,
        _mm256_setzero_ps, _mm256_setzero_si256, _mm256_slli_epi32, _mm256_storeu_pd,
        _mm256_storeu_ps, _mm512_add_pd, _mm512_add_ps, _mm512_castsi512_ps, _mm512_cvtepu16_epi32,
        _mm512_dpbusd_epi32, _mm512_fmadd_pd, _mm512_fmadd_ps, _mm512_fnmadd_pd, _mm512_loadu_pd,
        _mm512_loadu_ps, _mm512_loadu_si512, _mm512_mul_pd, _mm512_reduce_add_epi32,
        _mm512_reduce_add_pd, _mm512_reduce_add_ps, _mm512_set1_epi8, _mm512_set1_pd,
        _mm512_set1_ps, _mm512_setzero_pd, _mm512_setzero_ps, _mm512_setzero_si512,
        _mm512_slli_epi32, _mm512_storeu_pd, _mm512_storeu_ps, _mm512_xor_si512,
    };

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn hsum256_pd(v: __m256d) -> f64 {
        let hi = _mm256_extractf128_pd::<1>(v);
        let lo = _mm256_castpd256_pd128(v);
        let sum2 = _mm_add_pd(lo, hi);
        let hi1 = _mm_unpackhi_pd(sum2, sum2);
        _mm_cvtsd_f64(_mm_add_pd(sum2, hi1))
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn hsum256_ps(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps::<1>(v);
        let lo = _mm256_castps256_ps128(v);
        let sum4 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehl_ps(sum4, sum4);
        let sum2 = _mm_add_ps(sum4, shuf);
        let shuf2 = _mm_shuffle_ps::<0x55>(sum2, sum2);
        _mm_cvtss_f32(_mm_add_ps(sum2, shuf2))
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn dot_f64_avx512(a: &[f64], b: &[f64]) -> f64 {
        let n = a.len().min(b.len());
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let mut acc0: __m512d = _mm512_setzero_pd();
        let mut acc1: __m512d = _mm512_setzero_pd();
        let mut i = 0_usize;
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n <= a.len()` and `b.len()`.
            unsafe {
                let va0 = _mm512_loadu_pd(ap.add(i));
                let vb0 = _mm512_loadu_pd(bp.add(i));
                let va1 = _mm512_loadu_pd(ap.add(i + 8));
                let vb1 = _mm512_loadu_pd(bp.add(i + 8));
                acc0 = _mm512_fmadd_pd(va0, vb0, acc0);
                acc1 = _mm512_fmadd_pd(va1, vb1, acc1);
            }
            i += 16;
        }
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n <= a.len()` and `b.len()`.
            unsafe {
                let va0 = _mm512_loadu_pd(ap.add(i));
                let vb0 = _mm512_loadu_pd(bp.add(i));
                acc0 = _mm512_fmadd_pd(va0, vb0, acc0);
            }
            i += 8;
        }
        let mut sum = _mm512_reduce_add_pd(_mm512_add_pd(acc0, acc1));
        while i < n {
            // SAFETY: `i < n <= a.len()` and `b.len()`.
            unsafe {
                sum = (*ap.add(i)).mul_add(*bp.add(i), sum);
            }
            i += 1;
        }
        sum
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot_f64_avx2(a: &[f64], b: &[f64]) -> f64 {
        let n = a.len().min(b.len());
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let mut acc0: __m256d = _mm256_setzero_pd();
        let mut acc1: __m256d = _mm256_setzero_pd();
        let mut i = 0_usize;
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n <= a.len()` and `b.len()`.
            unsafe {
                acc0 =
                    _mm256_fmadd_pd(_mm256_loadu_pd(ap.add(i)), _mm256_loadu_pd(bp.add(i)), acc0);
                acc1 = _mm256_fmadd_pd(
                    _mm256_loadu_pd(ap.add(i + 4)),
                    _mm256_loadu_pd(bp.add(i + 4)),
                    acc1,
                );
            }
            i += 8;
        }
        while i + 4 <= n {
            // SAFETY: `i + 4 <= n <= a.len()` and `b.len()`.
            unsafe {
                acc0 =
                    _mm256_fmadd_pd(_mm256_loadu_pd(ap.add(i)), _mm256_loadu_pd(bp.add(i)), acc0);
            }
            i += 4;
        }
        // SAFETY: `avx2` is enabled on this function.
        let mut sum = unsafe { hsum256_pd(_mm256_add_pd(acc0, acc1)) };
        while i < n {
            // SAFETY: `i < n`.
            unsafe {
                sum = (*ap.add(i)).mul_add(*bp.add(i), sum);
            }
            i += 1;
        }
        sum
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn axpy_f64_avx512(dst: &mut [f64], alpha: f64, x: &[f64]) {
        let n = dst.len().min(x.len());
        let dp = dst.as_mut_ptr();
        let xp = x.as_ptr();
        let va = _mm512_set1_pd(alpha);
        let mut i = 0_usize;
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n`, `dst` is uniquely borrowed and non-aliasing `x`.
            unsafe {
                let d0 = _mm512_loadu_pd(dp.add(i));
                let x0 = _mm512_loadu_pd(xp.add(i));
                let d1 = _mm512_loadu_pd(dp.add(i + 8));
                let x1 = _mm512_loadu_pd(xp.add(i + 8));
                _mm512_storeu_pd(dp.add(i), _mm512_fmadd_pd(va, x0, d0));
                _mm512_storeu_pd(dp.add(i + 8), _mm512_fmadd_pd(va, x1, d1));
            }
            i += 16;
        }
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n`.
            unsafe {
                let d0 = _mm512_loadu_pd(dp.add(i));
                let x0 = _mm512_loadu_pd(xp.add(i));
                _mm512_storeu_pd(dp.add(i), _mm512_fmadd_pd(va, x0, d0));
            }
            i += 8;
        }
        while i < n {
            // SAFETY: `i < n`.
            unsafe {
                let slot = dp.add(i);
                *slot = alpha.mul_add(*xp.add(i), *slot);
            }
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn axpy_f64_avx2(dst: &mut [f64], alpha: f64, x: &[f64]) {
        let n = dst.len().min(x.len());
        let dp = dst.as_mut_ptr();
        let xp = x.as_ptr();
        let va = _mm256_set1_pd(alpha);
        let mut i = 0_usize;
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n`.
            unsafe {
                let d0 = _mm256_loadu_pd(dp.add(i));
                let x0 = _mm256_loadu_pd(xp.add(i));
                let d1 = _mm256_loadu_pd(dp.add(i + 4));
                let x1 = _mm256_loadu_pd(xp.add(i + 4));
                _mm256_storeu_pd(dp.add(i), _mm256_fmadd_pd(va, x0, d0));
                _mm256_storeu_pd(dp.add(i + 4), _mm256_fmadd_pd(va, x1, d1));
            }
            i += 8;
        }
        while i + 4 <= n {
            // SAFETY: `i + 4 <= n`.
            unsafe {
                let d0 = _mm256_loadu_pd(dp.add(i));
                let x0 = _mm256_loadu_pd(xp.add(i));
                _mm256_storeu_pd(dp.add(i), _mm256_fmadd_pd(va, x0, d0));
            }
            i += 4;
        }
        while i < n {
            // SAFETY: `i < n`.
            unsafe {
                let slot = dp.add(i);
                *slot = alpha.mul_add(*xp.add(i), *slot);
            }
            i += 1;
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn givens_rotate_f64_avx512(p: &mut [f64], q: &mut [f64], c: f64, s: f64) {
        let n = p.len().min(q.len());
        let pp = p.as_mut_ptr();
        let qp = q.as_mut_ptr();
        let vc = _mm512_set1_pd(c);
        let vs = _mm512_set1_pd(s);
        let mut i = 0_usize;
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n`, `p` and `q` are distinct mutable slices.
            unsafe {
                let vp = _mm512_loadu_pd(pp.add(i));
                let vq = _mm512_loadu_pd(qp.add(i));
                let np = _mm512_fnmadd_pd(vs, vq, _mm512_mul_pd(vc, vp));
                let nq = _mm512_fmadd_pd(vs, vp, _mm512_mul_pd(vc, vq));
                _mm512_storeu_pd(pp.add(i), np);
                _mm512_storeu_pd(qp.add(i), nq);
            }
            i += 8;
        }
        while i < n {
            // SAFETY: `i < n`.
            unsafe {
                let a = *pp.add(i);
                let b = *qp.add(i);
                *pp.add(i) = c.mul_add(a, -(s * b));
                *qp.add(i) = s.mul_add(a, c * b);
            }
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn givens_rotate_f64_avx2(p: &mut [f64], q: &mut [f64], c: f64, s: f64) {
        let n = p.len().min(q.len());
        let pp = p.as_mut_ptr();
        let qp = q.as_mut_ptr();
        let vc = _mm256_set1_pd(c);
        let vs = _mm256_set1_pd(s);
        let mut i = 0_usize;
        while i + 4 <= n {
            // SAFETY: `i + 4 <= n`, `p` and `q` are distinct mutable slices.
            unsafe {
                let vp = _mm256_loadu_pd(pp.add(i));
                let vq = _mm256_loadu_pd(qp.add(i));
                let np = _mm256_fnmadd_pd(vs, vq, _mm256_mul_pd(vc, vp));
                let nq = _mm256_fmadd_pd(vs, vp, _mm256_mul_pd(vc, vq));
                _mm256_storeu_pd(pp.add(i), np);
                _mm256_storeu_pd(qp.add(i), nq);
            }
            i += 4;
        }
        while i < n {
            // SAFETY: `i < n`.
            unsafe {
                let a = *pp.add(i);
                let b = *qp.add(i);
                *pp.add(i) = c.mul_add(a, -(s * b));
                *qp.add(i) = s.mul_add(a, c * b);
            }
            i += 1;
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn dot_f32_avx512(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let mut acc0: __m512 = _mm512_setzero_ps();
        let mut acc1: __m512 = _mm512_setzero_ps();
        let mut i = 0_usize;
        while i + 32 <= n {
            // SAFETY: `i + 32 <= n`.
            unsafe {
                acc0 =
                    _mm512_fmadd_ps(_mm512_loadu_ps(ap.add(i)), _mm512_loadu_ps(bp.add(i)), acc0);
                acc1 = _mm512_fmadd_ps(
                    _mm512_loadu_ps(ap.add(i + 16)),
                    _mm512_loadu_ps(bp.add(i + 16)),
                    acc1,
                );
            }
            i += 32;
        }
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n`.
            unsafe {
                acc0 =
                    _mm512_fmadd_ps(_mm512_loadu_ps(ap.add(i)), _mm512_loadu_ps(bp.add(i)), acc0);
            }
            i += 16;
        }
        let mut sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
        while i < n {
            // SAFETY: `i < n`.
            unsafe {
                sum = (*ap.add(i)).mul_add(*bp.add(i), sum);
            }
            i += 1;
        }
        sum
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let mut acc0: __m256 = _mm256_setzero_ps();
        let mut acc1: __m256 = _mm256_setzero_ps();
        let mut i = 0_usize;
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n`.
            unsafe {
                acc0 =
                    _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), acc0);
                acc1 = _mm256_fmadd_ps(
                    _mm256_loadu_ps(ap.add(i + 8)),
                    _mm256_loadu_ps(bp.add(i + 8)),
                    acc1,
                );
            }
            i += 16;
        }
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n`.
            unsafe {
                acc0 =
                    _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), acc0);
            }
            i += 8;
        }
        // SAFETY: `avx2` is enabled on this function.
        let mut sum = unsafe { hsum256_ps(_mm256_add_ps(acc0, acc1)) };
        while i < n {
            // SAFETY: `i < n`.
            unsafe {
                sum = (*ap.add(i)).mul_add(*bp.add(i), sum);
            }
            i += 1;
        }
        sum
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn axpy_f32_avx512(dst: &mut [f32], alpha: f32, x: &[f32]) {
        let n = dst.len().min(x.len());
        let dp = dst.as_mut_ptr();
        let xp = x.as_ptr();
        let va = _mm512_set1_ps(alpha);
        let mut i = 0_usize;
        while i + 32 <= n {
            // SAFETY: `i + 32 <= n`.
            unsafe {
                let d0 = _mm512_loadu_ps(dp.add(i));
                let x0 = _mm512_loadu_ps(xp.add(i));
                let d1 = _mm512_loadu_ps(dp.add(i + 16));
                let x1 = _mm512_loadu_ps(xp.add(i + 16));
                _mm512_storeu_ps(dp.add(i), _mm512_fmadd_ps(va, x0, d0));
                _mm512_storeu_ps(dp.add(i + 16), _mm512_fmadd_ps(va, x1, d1));
            }
            i += 32;
        }
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n`.
            unsafe {
                let d0 = _mm512_loadu_ps(dp.add(i));
                let x0 = _mm512_loadu_ps(xp.add(i));
                _mm512_storeu_ps(dp.add(i), _mm512_fmadd_ps(va, x0, d0));
            }
            i += 16;
        }
        while i < n {
            // SAFETY: `i < n`.
            unsafe {
                let slot = dp.add(i);
                *slot = alpha.mul_add(*xp.add(i), *slot);
            }
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn axpy_f32_avx2(dst: &mut [f32], alpha: f32, x: &[f32]) {
        let n = dst.len().min(x.len());
        let dp = dst.as_mut_ptr();
        let xp = x.as_ptr();
        let va = _mm256_set1_ps(alpha);
        let mut i = 0_usize;
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n`.
            unsafe {
                let d0 = _mm256_loadu_ps(dp.add(i));
                let x0 = _mm256_loadu_ps(xp.add(i));
                let d1 = _mm256_loadu_ps(dp.add(i + 8));
                let x1 = _mm256_loadu_ps(xp.add(i + 8));
                _mm256_storeu_ps(dp.add(i), _mm256_fmadd_ps(va, x0, d0));
                _mm256_storeu_ps(dp.add(i + 8), _mm256_fmadd_ps(va, x1, d1));
            }
            i += 16;
        }
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n`.
            unsafe {
                let d0 = _mm256_loadu_ps(dp.add(i));
                let x0 = _mm256_loadu_ps(xp.add(i));
                _mm256_storeu_ps(dp.add(i), _mm256_fmadd_ps(va, x0, d0));
            }
            i += 8;
        }
        while i < n {
            // SAFETY: `i < n`.
            unsafe {
                let slot = dp.add(i);
                *slot = alpha.mul_add(*xp.add(i), *slot);
            }
            i += 1;
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn load_bf16x16_as_f32(ptr: *const u16) -> __m512 {
        // SAFETY: caller guarantees `ptr` points to 16 readable `u16` elements.
        let raw: __m256i = unsafe { _mm256_loadu_si256(ptr.cast()) };
        let widened: __m512i = _mm512_cvtepu16_epi32(raw);
        let shifted: __m512i = _mm512_slli_epi32::<16>(widened);
        _mm512_castsi512_ps(shifted)
    }

    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn bf16_dot_f32_avx512(w_bf16: &[u16], x: &[f32]) -> f32 {
        let n = w_bf16.len().min(x.len());
        let wp = w_bf16.as_ptr();
        let xp = x.as_ptr();
        let mut acc0: __m512 = _mm512_setzero_ps();
        let mut acc1: __m512 = _mm512_setzero_ps();
        let mut i = 0_usize;
        while i + 32 <= n {
            // SAFETY: `i + 32 <= n`.
            unsafe {
                acc0 = _mm512_fmadd_ps(
                    load_bf16x16_as_f32(wp.add(i)),
                    _mm512_loadu_ps(xp.add(i)),
                    acc0,
                );
                acc1 = _mm512_fmadd_ps(
                    load_bf16x16_as_f32(wp.add(i + 16)),
                    _mm512_loadu_ps(xp.add(i + 16)),
                    acc1,
                );
            }
            i += 32;
        }
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n`.
            unsafe {
                acc0 = _mm512_fmadd_ps(
                    load_bf16x16_as_f32(wp.add(i)),
                    _mm512_loadu_ps(xp.add(i)),
                    acc0,
                );
            }
            i += 16;
        }
        let mut sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
        while i < n {
            // SAFETY: `i < n`.
            unsafe {
                let wf = f32::from_bits(u32::from(*wp.add(i)) << 16);
                sum = wf.mul_add(*xp.add(i), sum);
            }
            i += 1;
        }
        sum
    }

    /// 4-row-blocked BF16 GEMV keeping `x` in ZMM registers across 4 rows.
    #[target_feature(enable = "avx512f")]
    pub(super) unsafe fn bf16_gemv_f32_avx512(
        w_bf16: &[u16],
        rows: usize,
        cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) {
        let wp = w_bf16.as_ptr();
        let xp = x.as_ptr();
        let op = out.as_mut_ptr();
        let mut r = 0_usize;
        while r + 4 <= rows {
            // SAFETY: dispatcher verified `rows * cols <= w_bf16.len()` and `r + 4 <= rows`,
            // so all four row starts stay strictly within `w_bf16`.
            let (w0, w1, w2, w3) = unsafe {
                (
                    wp.add(r * cols),
                    wp.add((r + 1) * cols),
                    wp.add((r + 2) * cols),
                    wp.add((r + 3) * cols),
                )
            };
            let mut a0 = _mm512_setzero_ps();
            let mut a1 = _mm512_setzero_ps();
            let mut a2 = _mm512_setzero_ps();
            let mut a3 = _mm512_setzero_ps();
            let mut c = 0_usize;
            while c + 16 <= cols {
                // SAFETY: caller verified `w_bf16.len() >= rows * cols`, `x.len() >= cols`.
                unsafe {
                    let vx = _mm512_loadu_ps(xp.add(c));
                    a0 = _mm512_fmadd_ps(load_bf16x16_as_f32(w0.add(c)), vx, a0);
                    a1 = _mm512_fmadd_ps(load_bf16x16_as_f32(w1.add(c)), vx, a1);
                    a2 = _mm512_fmadd_ps(load_bf16x16_as_f32(w2.add(c)), vx, a2);
                    a3 = _mm512_fmadd_ps(load_bf16x16_as_f32(w3.add(c)), vx, a3);
                }
                c += 16;
            }
            let mut s0 = _mm512_reduce_add_ps(a0);
            let mut s1 = _mm512_reduce_add_ps(a1);
            let mut s2 = _mm512_reduce_add_ps(a2);
            let mut s3 = _mm512_reduce_add_ps(a3);
            while c < cols {
                // SAFETY: `c < cols` and `r + 4 <= rows`.
                unsafe {
                    let xv = *xp.add(c);
                    s0 = f32::from_bits(u32::from(*w0.add(c)) << 16).mul_add(xv, s0);
                    s1 = f32::from_bits(u32::from(*w1.add(c)) << 16).mul_add(xv, s1);
                    s2 = f32::from_bits(u32::from(*w2.add(c)) << 16).mul_add(xv, s2);
                    s3 = f32::from_bits(u32::from(*w3.add(c)) << 16).mul_add(xv, s3);
                }
                c += 1;
            }
            // SAFETY: caller verified `out.len() >= rows`.
            unsafe {
                *op.add(r) = s0;
                *op.add(r + 1) = s1;
                *op.add(r + 2) = s2;
                *op.add(r + 3) = s3;
            }
            r += 4;
        }
        while r < rows {
            let row = w_bf16.get(r * cols..(r + 1) * cols).unwrap_or(&[]);
            // SAFETY: `avx512f` enabled and `r < rows <= out.len()`.
            unsafe {
                *op.add(r) = bf16_dot_f32_avx512(row, x);
            }
            r += 1;
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn load_bf16x8_as_f32(ptr: *const u16) -> __m256 {
        // SAFETY: caller guarantees `ptr` points to 8 readable `u16` elements.
        let raw: __m128i = unsafe { _mm_loadu_si128(ptr.cast()) };
        let widened: __m256i = _mm256_cvtepu16_epi32(raw);
        let shifted: __m256i = _mm256_slli_epi32::<16>(widened);
        _mm256_castsi256_ps(shifted)
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn bf16_dot_f32_avx2(w_bf16: &[u16], x: &[f32]) -> f32 {
        let n = w_bf16.len().min(x.len());
        let wp = w_bf16.as_ptr();
        let xp = x.as_ptr();
        let mut acc0: __m256 = _mm256_setzero_ps();
        let mut acc1: __m256 = _mm256_setzero_ps();
        let mut i = 0_usize;
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n`.
            unsafe {
                acc0 = _mm256_fmadd_ps(
                    load_bf16x8_as_f32(wp.add(i)),
                    _mm256_loadu_ps(xp.add(i)),
                    acc0,
                );
                acc1 = _mm256_fmadd_ps(
                    load_bf16x8_as_f32(wp.add(i + 8)),
                    _mm256_loadu_ps(xp.add(i + 8)),
                    acc1,
                );
            }
            i += 16;
        }
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n`.
            unsafe {
                acc0 = _mm256_fmadd_ps(
                    load_bf16x8_as_f32(wp.add(i)),
                    _mm256_loadu_ps(xp.add(i)),
                    acc0,
                );
            }
            i += 8;
        }
        // SAFETY: `avx2` enabled on this function.
        let mut sum = unsafe { hsum256_ps(_mm256_add_ps(acc0, acc1)) };
        while i < n {
            // SAFETY: `i < n`.
            unsafe {
                let wf = f32::from_bits(u32::from(*wp.add(i)) << 16);
                sum = wf.mul_add(*xp.add(i), sum);
            }
            i += 1;
        }
        sum
    }

    /// Exact signed `i8` dot product via AVX-512 VNNI (`vpdpbusd` with `a ^ 0x80` bias correction).
    ///
    /// Identity: `a_i8 = (a_i8 ^ 0x80)_u8 - 128`, so
    /// `sum(a_i8 * b_i8) = sum((a_i8 ^ 0x80)_u8 * b_i8) - 128 * sum(b_i8)`.
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    pub(super) unsafe fn i8_dot_i32_avx512_vnni(a: &[i8], b: &[i8]) -> i32 {
        let n = a.len().min(b.len());
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let sign_flip: __m512i = _mm512_set1_epi8(i8::MIN);
        let ones_u8: __m512i = _mm512_set1_epi8(1);
        let mut prod_acc: __m512i = _mm512_setzero_si512();
        let mut bsum_acc: __m512i = _mm512_setzero_si512();
        let mut i = 0_usize;
        while i + 64 <= n {
            // SAFETY: `i + 64 <= n`.
            unsafe {
                let va = _mm512_loadu_si512(ap.add(i).cast());
                let vb = _mm512_loadu_si512(bp.add(i).cast());
                let va_u8 = _mm512_xor_si512(va, sign_flip);
                prod_acc = _mm512_dpbusd_epi32(prod_acc, va_u8, vb);
                bsum_acc = _mm512_dpbusd_epi32(bsum_acc, ones_u8, vb);
            }
            i += 64;
        }
        let prod = _mm512_reduce_add_epi32(prod_acc);
        let bsum = _mm512_reduce_add_epi32(bsum_acc);
        let mut sum = prod.wrapping_sub(bsum.wrapping_shl(7));
        while i < n {
            // SAFETY: `i < n`.
            unsafe {
                sum = sum.wrapping_add(i32::from(*ap.add(i)).wrapping_mul(i32::from(*bp.add(i))));
            }
            i += 1;
        }
        sum
    }

    /// Exact signed `i8` dot product via AVX2 (`_mm256_cvtepi8_epi16` + `_mm256_madd_epi16`).
    ///
    /// Widens each 16-byte chunk to signed `i16` before pairwise multiply-add directly
    /// into signed `i32` (`(-128)*(-128)*2 = 32768`), avoiding `_mm256_maddubs_epi16`
    /// 16-bit saturation across all signed `i8` inputs.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn i8_dot_i32_avx2(a: &[i8], b: &[i8]) -> i32 {
        let n = a.len().min(b.len());
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let mut acc = _mm256_setzero_si256();
        let mut i = 0_usize;
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n <= a.len()` and `b.len()`.
            unsafe {
                let lhs_raw = _mm_loadu_si128(ap.add(i).cast());
                let rhs_raw = _mm_loadu_si128(bp.add(i).cast());
                let lhs_i16 = _mm256_cvtepi8_epi16(lhs_raw);
                let rhs_i16 = _mm256_cvtepi8_epi16(rhs_raw);
                let prod32 = _mm256_madd_epi16(lhs_i16, rhs_i16);
                acc = _mm256_add_epi32(acc, prod32);
            }
            i += 16;
        }
        let hi = _mm256_extracti128_si256::<1>(acc);
        let lo = _mm256_castsi256_si128(acc);
        let s4 = _mm_add_epi32(lo, hi);
        let s2 = _mm_hadd_epi32(s4, s4);
        let s1 = _mm_hadd_epi32(s2, s2);
        let mut sum = _mm_cvtsi128_si32(s1);
        while i < n {
            // SAFETY: `i < n`.
            unsafe {
                sum = sum.wrapping_add(i32::from(*ap.add(i)).wrapping_mul(i32::from(*bp.add(i))));
            }
            i += 1;
        }
        sum
    }
}

// ============================================================================
// AArch64 micro-kernels (NEON / FEAT_DotProd / FEAT_I8MM)
// ============================================================================

#[cfg(target_arch = "aarch64")]
#[allow(
    clippy::arithmetic_side_effects,
    clippy::many_single_char_names,
    reason = "loop bounds ensure pointer offsets stay strictly within slice length; standard Givens/GEMV notation"
)]
mod arm {
    use std::arch::aarch64::{
        vaddq_f32, vaddq_f64, vaddvq_f32, vaddvq_f64, vaddvq_s32, vdupq_n_f32, vdupq_n_f64,
        vdupq_n_s32, vfmaq_f32, vfmaq_f64, vfmsq_f64, vget_high_s8, vget_high_u16, vget_low_s8,
        vget_low_u16, vld1q_f32, vld1q_f64, vld1q_s8, vld1q_u16, vmull_s8, vmulq_f64, vpadalq_s16,
        vpaddlq_s16, vreinterpretq_f32_u32, vshll_n_u16, vst1q_f32, vst1q_f64,
    };

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn dot_f64_neon(a: &[f64], b: &[f64]) -> f64 {
        let n = a.len().min(b.len());
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let mut acc0 = vdupq_n_f64(0.0);
        let mut acc1 = vdupq_n_f64(0.0);
        let mut acc2 = vdupq_n_f64(0.0);
        let mut acc3 = vdupq_n_f64(0.0);
        let mut i = 0_usize;
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n`.
            unsafe {
                acc0 = vfmaq_f64(acc0, vld1q_f64(ap.add(i)), vld1q_f64(bp.add(i)));
                acc1 = vfmaq_f64(acc1, vld1q_f64(ap.add(i + 2)), vld1q_f64(bp.add(i + 2)));
                acc2 = vfmaq_f64(acc2, vld1q_f64(ap.add(i + 4)), vld1q_f64(bp.add(i + 4)));
                acc3 = vfmaq_f64(acc3, vld1q_f64(ap.add(i + 6)), vld1q_f64(bp.add(i + 6)));
            }
            i += 8;
        }
        while i + 2 <= n {
            // SAFETY: `i + 2 <= n`.
            unsafe {
                acc0 = vfmaq_f64(acc0, vld1q_f64(ap.add(i)), vld1q_f64(bp.add(i)));
            }
            i += 2;
        }
        let mut sum = vaddvq_f64(vaddq_f64(vaddq_f64(acc0, acc1), vaddq_f64(acc2, acc3)));
        while i < n {
            // SAFETY: `i < n`.
            unsafe {
                sum = (*ap.add(i)).mul_add(*bp.add(i), sum);
            }
            i += 1;
        }
        sum
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn axpy_f64_neon(dst: &mut [f64], alpha: f64, x: &[f64]) {
        let n = dst.len().min(x.len());
        let dp = dst.as_mut_ptr();
        let xp = x.as_ptr();
        let va = vdupq_n_f64(alpha);
        let mut i = 0_usize;
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n`.
            unsafe {
                vst1q_f64(
                    dp.add(i),
                    vfmaq_f64(vld1q_f64(dp.add(i)), va, vld1q_f64(xp.add(i))),
                );
                vst1q_f64(
                    dp.add(i + 2),
                    vfmaq_f64(vld1q_f64(dp.add(i + 2)), va, vld1q_f64(xp.add(i + 2))),
                );
                vst1q_f64(
                    dp.add(i + 4),
                    vfmaq_f64(vld1q_f64(dp.add(i + 4)), va, vld1q_f64(xp.add(i + 4))),
                );
                vst1q_f64(
                    dp.add(i + 6),
                    vfmaq_f64(vld1q_f64(dp.add(i + 6)), va, vld1q_f64(xp.add(i + 6))),
                );
            }
            i += 8;
        }
        while i + 2 <= n {
            // SAFETY: `i + 2 <= n`.
            unsafe {
                vst1q_f64(
                    dp.add(i),
                    vfmaq_f64(vld1q_f64(dp.add(i)), va, vld1q_f64(xp.add(i))),
                );
            }
            i += 2;
        }
        while i < n {
            // SAFETY: `i < n`.
            unsafe {
                let slot = dp.add(i);
                *slot = alpha.mul_add(*xp.add(i), *slot);
            }
            i += 1;
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn givens_rotate_f64_neon(p: &mut [f64], q: &mut [f64], c: f64, s: f64) {
        let n = p.len().min(q.len());
        let pp = p.as_mut_ptr();
        let qp = q.as_mut_ptr();
        let vc = vdupq_n_f64(c);
        let vs = vdupq_n_f64(s);
        let mut i = 0_usize;
        while i + 2 <= n {
            // SAFETY: `i + 2 <= n`.
            unsafe {
                let vp = vld1q_f64(pp.add(i));
                let vq = vld1q_f64(qp.add(i));
                let np = vfmsq_f64(vmulq_f64(vc, vp), vs, vq);
                let nq = vfmaq_f64(vmulq_f64(vc, vq), vs, vp);
                vst1q_f64(pp.add(i), np);
                vst1q_f64(qp.add(i), nq);
            }
            i += 2;
        }
        while i < n {
            // SAFETY: `i < n`.
            unsafe {
                let a = *pp.add(i);
                let b = *qp.add(i);
                *pp.add(i) = c.mul_add(a, -(s * b));
                *qp.add(i) = s.mul_add(a, c * b);
            }
            i += 1;
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn dot_f32_neon(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut acc2 = vdupq_n_f32(0.0);
        let mut acc3 = vdupq_n_f32(0.0);
        let mut i = 0_usize;
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n`.
            unsafe {
                acc0 = vfmaq_f32(acc0, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
                acc1 = vfmaq_f32(acc1, vld1q_f32(ap.add(i + 4)), vld1q_f32(bp.add(i + 4)));
                acc2 = vfmaq_f32(acc2, vld1q_f32(ap.add(i + 8)), vld1q_f32(bp.add(i + 8)));
                acc3 = vfmaq_f32(acc3, vld1q_f32(ap.add(i + 12)), vld1q_f32(bp.add(i + 12)));
            }
            i += 16;
        }
        while i + 4 <= n {
            // SAFETY: `i + 4 <= n`.
            unsafe {
                acc0 = vfmaq_f32(acc0, vld1q_f32(ap.add(i)), vld1q_f32(bp.add(i)));
            }
            i += 4;
        }
        let mut sum = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
        while i < n {
            // SAFETY: `i < n`.
            unsafe {
                sum = (*ap.add(i)).mul_add(*bp.add(i), sum);
            }
            i += 1;
        }
        sum
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn axpy_f32_neon(dst: &mut [f32], alpha: f32, x: &[f32]) {
        let n = dst.len().min(x.len());
        let dp = dst.as_mut_ptr();
        let xp = x.as_ptr();
        let va = vdupq_n_f32(alpha);
        let mut i = 0_usize;
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n`.
            unsafe {
                vst1q_f32(
                    dp.add(i),
                    vfmaq_f32(vld1q_f32(dp.add(i)), va, vld1q_f32(xp.add(i))),
                );
                vst1q_f32(
                    dp.add(i + 4),
                    vfmaq_f32(vld1q_f32(dp.add(i + 4)), va, vld1q_f32(xp.add(i + 4))),
                );
                vst1q_f32(
                    dp.add(i + 8),
                    vfmaq_f32(vld1q_f32(dp.add(i + 8)), va, vld1q_f32(xp.add(i + 8))),
                );
                vst1q_f32(
                    dp.add(i + 12),
                    vfmaq_f32(vld1q_f32(dp.add(i + 12)), va, vld1q_f32(xp.add(i + 12))),
                );
            }
            i += 16;
        }
        while i + 4 <= n {
            // SAFETY: `i + 4 <= n`.
            unsafe {
                vst1q_f32(
                    dp.add(i),
                    vfmaq_f32(vld1q_f32(dp.add(i)), va, vld1q_f32(xp.add(i))),
                );
            }
            i += 4;
        }
        while i < n {
            // SAFETY: `i < n`.
            unsafe {
                let slot = dp.add(i);
                *slot = alpha.mul_add(*xp.add(i), *slot);
            }
            i += 1;
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn bf16_dot_f32_neon(w_bf16: &[u16], x: &[f32]) -> f32 {
        let n = w_bf16.len().min(x.len());
        let wp = w_bf16.as_ptr();
        let xp = x.as_ptr();
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut i = 0_usize;
        while i + 8 <= n {
            // SAFETY: `i + 8 <= n`.
            unsafe {
                let raw = vld1q_u16(wp.add(i));
                let w_lo = vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(raw)));
                let w_hi = vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_high_u16(raw)));
                acc0 = vfmaq_f32(acc0, w_lo, vld1q_f32(xp.add(i)));
                acc1 = vfmaq_f32(acc1, w_hi, vld1q_f32(xp.add(i + 4)));
            }
            i += 8;
        }
        let mut sum = vaddvq_f32(vaddq_f32(acc0, acc1));
        while i < n {
            // SAFETY: `i < n`.
            unsafe {
                let wf = f32::from_bits(u32::from(*wp.add(i)) << 16);
                sum = wf.mul_add(*xp.add(i), sum);
            }
            i += 1;
        }
        sum
    }

    #[allow(
        clippy::too_many_lines,
        reason = "4-row-blocked NEON BF16 GEMV plus scalar tail rows"
    )]
    #[target_feature(enable = "neon")]
    pub(super) unsafe fn bf16_gemv_f32_neon(
        w_bf16: &[u16],
        rows: usize,
        cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) {
        let wp = w_bf16.as_ptr();
        let xp = x.as_ptr();
        let op = out.as_mut_ptr();
        let mut r = 0_usize;
        while r + 4 <= rows {
            // SAFETY: dispatcher verified `rows * cols <= w_bf16.len()` and `r + 4 <= rows`,
            // so all four row starts stay strictly within `w_bf16`.
            let (w0, w1, w2, w3) = unsafe {
                (
                    wp.add(r * cols),
                    wp.add((r + 1) * cols),
                    wp.add((r + 2) * cols),
                    wp.add((r + 3) * cols),
                )
            };
            let mut a0_lo = vdupq_n_f32(0.0);
            let mut a0_hi = vdupq_n_f32(0.0);
            let mut a1_lo = vdupq_n_f32(0.0);
            let mut a1_hi = vdupq_n_f32(0.0);
            let mut a2_lo = vdupq_n_f32(0.0);
            let mut a2_hi = vdupq_n_f32(0.0);
            let mut a3_lo = vdupq_n_f32(0.0);
            let mut a3_hi = vdupq_n_f32(0.0);
            let mut c = 0_usize;
            while c + 8 <= cols {
                // SAFETY: caller verified `w_bf16.len() >= rows * cols`, `x.len() >= cols`.
                unsafe {
                    let x_lo = vld1q_f32(xp.add(c));
                    let x_hi = vld1q_f32(xp.add(c + 4));
                    let r0 = vld1q_u16(w0.add(c));
                    let r1 = vld1q_u16(w1.add(c));
                    let r2 = vld1q_u16(w2.add(c));
                    let r3 = vld1q_u16(w3.add(c));
                    a0_lo = vfmaq_f32(
                        a0_lo,
                        vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(r0))),
                        x_lo,
                    );
                    a0_hi = vfmaq_f32(
                        a0_hi,
                        vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_high_u16(r0))),
                        x_hi,
                    );
                    a1_lo = vfmaq_f32(
                        a1_lo,
                        vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(r1))),
                        x_lo,
                    );
                    a1_hi = vfmaq_f32(
                        a1_hi,
                        vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_high_u16(r1))),
                        x_hi,
                    );
                    a2_lo = vfmaq_f32(
                        a2_lo,
                        vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(r2))),
                        x_lo,
                    );
                    a2_hi = vfmaq_f32(
                        a2_hi,
                        vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_high_u16(r2))),
                        x_hi,
                    );
                    a3_lo = vfmaq_f32(
                        a3_lo,
                        vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(r3))),
                        x_lo,
                    );
                    a3_hi = vfmaq_f32(
                        a3_hi,
                        vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_high_u16(r3))),
                        x_hi,
                    );
                }
                c += 8;
            }
            let mut s0 = vaddvq_f32(vaddq_f32(a0_lo, a0_hi));
            let mut s1 = vaddvq_f32(vaddq_f32(a1_lo, a1_hi));
            let mut s2 = vaddvq_f32(vaddq_f32(a2_lo, a2_hi));
            let mut s3 = vaddvq_f32(vaddq_f32(a3_lo, a3_hi));
            while c < cols {
                // SAFETY: `c < cols`.
                unsafe {
                    let xv = *xp.add(c);
                    s0 = f32::from_bits(u32::from(*w0.add(c)) << 16).mul_add(xv, s0);
                    s1 = f32::from_bits(u32::from(*w1.add(c)) << 16).mul_add(xv, s1);
                    s2 = f32::from_bits(u32::from(*w2.add(c)) << 16).mul_add(xv, s2);
                    s3 = f32::from_bits(u32::from(*w3.add(c)) << 16).mul_add(xv, s3);
                }
                c += 1;
            }
            // SAFETY: caller verified `out.len() >= rows`.
            unsafe {
                *op.add(r) = s0;
                *op.add(r + 1) = s1;
                *op.add(r + 2) = s2;
                *op.add(r + 3) = s3;
            }
            r += 4;
        }
        while r < rows {
            let row = w_bf16.get(r * cols..(r + 1) * cols).unwrap_or(&[]);
            // SAFETY: `neon` enabled and `r < rows <= out.len()`.
            unsafe {
                *op.add(r) = bf16_dot_f32_neon(row, x);
            }
            r += 1;
        }
    }

    #[target_feature(enable = "neon,dotprod")]
    pub(super) unsafe fn i8_dot_i32_dotprod(a: &[i8], b: &[i8]) -> i32 {
        let n = a.len().min(b.len());
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let mut acc0 = vdupq_n_s32(0);
        let mut acc1 = vdupq_n_s32(0);
        let mut i = 0_usize;
        while i + 32 <= n {
            // SAFETY: `i + 32 <= n`, and `FEAT_DotProd` verified via runtime detection.
            unsafe {
                let va0 = vld1q_s8(ap.add(i));
                let vb0 = vld1q_s8(bp.add(i));
                let va1 = vld1q_s8(ap.add(i + 16));
                let vb1 = vld1q_s8(bp.add(i + 16));
                std::arch::asm!(
                    "sdot {acc0:v}.4s, {va0:v}.16b, {vb0:v}.16b",
                    "sdot {acc1:v}.4s, {va1:v}.16b, {vb1:v}.16b",
                    acc0 = inout(vreg) acc0,
                    acc1 = inout(vreg) acc1,
                    va0 = in(vreg) va0,
                    vb0 = in(vreg) vb0,
                    va1 = in(vreg) va1,
                    vb1 = in(vreg) vb1,
                    options(pure, nomem, nostack),
                );
            }
            i += 32;
        }
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n`, and `FEAT_DotProd` verified via runtime detection.
            unsafe {
                let va0 = vld1q_s8(ap.add(i));
                let vb0 = vld1q_s8(bp.add(i));
                std::arch::asm!(
                    "sdot {acc0:v}.4s, {va0:v}.16b, {vb0:v}.16b",
                    acc0 = inout(vreg) acc0,
                    va0 = in(vreg) va0,
                    vb0 = in(vreg) vb0,
                    options(pure, nomem, nostack),
                );
            }
            i += 16;
        }
        let mut sum = vaddvq_s32(acc0).wrapping_add(vaddvq_s32(acc1));
        while i < n {
            // SAFETY: `i < n`.
            unsafe {
                sum = sum.wrapping_add(i32::from(*ap.add(i)).wrapping_mul(i32::from(*bp.add(i))));
            }
            i += 1;
        }
        sum
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn i8_dot_i32_neon(a: &[i8], b: &[i8]) -> i32 {
        let n = a.len().min(b.len());
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        let mut acc = vdupq_n_s32(0);
        let mut i = 0_usize;
        while i + 16 <= n {
            // SAFETY: `i + 16 <= n`.
            unsafe {
                let va = vld1q_s8(ap.add(i));
                let vb = vld1q_s8(bp.add(i));
                let lo = vmull_s8(vget_low_s8(va), vget_low_s8(vb));
                let hi = vmull_s8(vget_high_s8(va), vget_high_s8(vb));
                acc = vpadalq_s16(acc, lo);
                acc = vpadalq_s16(acc, hi);
            }
            i += 16;
        }
        let _ = vpaddlq_s16;
        let mut sum = vaddvq_s32(acc);
        while i < n {
            // SAFETY: `i < n`.
            unsafe {
                sum = sum.wrapping_add(i32::from(*ap.add(i)).wrapping_mul(i32::from(*bp.add(i))));
            }
            i += 1;
        }
        sum
    }

    /// 2x2 INT8 matrix-tile dot product using ARMv8.6 `FEAT_I8MM` (`vmmlaq_s32`).
    /// Computes `[dot(a0,b0), dot(a0,b1), dot(a1,b0), dot(a1,b1)]`.
    #[target_feature(enable = "neon,i8mm")]
    pub(super) unsafe fn i8_gemm_2x2_i32_i8mm(
        a0: &[i8],
        a1: &[i8],
        b0: &[i8],
        b1: &[i8],
    ) -> [i32; 4] {
        let n = a0.len().min(a1.len()).min(b0.len()).min(b1.len());
        let a0p = a0.as_ptr();
        let a1p = a1.as_ptr();
        let b0p = b0.as_ptr();
        let b1p = b1.as_ptr();
        let mut acc = vdupq_n_s32(0);
        let mut i = 0_usize;
        while i + 8 <= n {
            let mut a_tile = [0_i8; 16];
            let mut b_tile = [0_i8; 16];
            // SAFETY: `i + 8 <= n`, destination arrays are 16 bytes each.
            unsafe {
                std::ptr::copy_nonoverlapping(a0p.add(i), a_tile.as_mut_ptr(), 8);
                std::ptr::copy_nonoverlapping(a1p.add(i), a_tile.as_mut_ptr().add(8), 8);
                std::ptr::copy_nonoverlapping(b0p.add(i), b_tile.as_mut_ptr(), 8);
                std::ptr::copy_nonoverlapping(b1p.add(i), b_tile.as_mut_ptr().add(8), 8);
                let va = vld1q_s8(a_tile.as_ptr());
                let vb = vld1q_s8(b_tile.as_ptr());
                // Hardware ARMv8.6 FEAT_I8MM 2x8x2 signed INT8 matrix-multiply accumulate
                // (`smmla Vd.4S, Vn.16B, Vm.16B`), guarded by `is_aarch64_feature_detected!("i8mm")`.
                std::arch::asm!(
                    "smmla {acc:v}.4s, {va:v}.16b, {vb:v}.16b",
                    acc = inout(vreg) acc,
                    va = in(vreg) va,
                    vb = in(vreg) vb,
                    options(pure, nomem, nostack),
                );
            }
            i += 8;
        }
        let mut out = [0_i32; 4];
        // SAFETY: `out` has 4 `i32` lanes matching `int32x4_t`.
        unsafe {
            std::arch::aarch64::vst1q_s32(out.as_mut_ptr(), acc);
        }
        while i < n {
            // SAFETY: `i < n`.
            unsafe {
                let x0 = i32::from(*a0p.add(i));
                let x1 = i32::from(*a1p.add(i));
                let y0 = i32::from(*b0p.add(i));
                let y1 = i32::from(*b1p.add(i));
                out[0] = out[0].wrapping_add(x0.wrapping_mul(y0));
                out[1] = out[1].wrapping_add(x0.wrapping_mul(y1));
                out[2] = out[2].wrapping_add(x1.wrapping_mul(y0));
                out[3] = out[3].wrapping_add(x1.wrapping_mul(y1));
            }
            i += 1;
        }
        out
    }
}

// ============================================================================
// Public safe dispatched API
// ============================================================================

/// Hardware-accelerated `f64` dot product (`sum_i a[i] * b[i]`).
#[must_use]
#[inline]
pub fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    #[cfg(target_arch = "x86_64")]
    {
        let c = caps();
        if c.avx512f {
            // SAFETY: `caps().avx512f` confirmed via CPUID.
            return unsafe { x86::dot_f64_avx512(a, b) };
        }
        if c.avx2_fma {
            // SAFETY: `caps().avx2_fma` confirmed via CPUID.
            return unsafe { x86::dot_f64_avx2(a, b) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if caps().neon {
            // SAFETY: `caps().neon` confirmed on AArch64.
            return unsafe { arm::dot_f64_neon(a, b) };
        }
    }
    dot_f64_scalar(a, b)
}

/// Hardware-accelerated `f64` AXPY (`dst[i] += alpha * x[i]`).
#[inline]
pub fn axpy_f64(dst: &mut [f64], alpha: f64, x: &[f64]) {
    #[cfg(target_arch = "x86_64")]
    {
        let c = caps();
        if c.avx512f {
            // SAFETY: `caps().avx512f` confirmed via CPUID.
            unsafe { x86::axpy_f64_avx512(dst, alpha, x) };
            return;
        }
        if c.avx2_fma {
            // SAFETY: `caps().avx2_fma` confirmed via CPUID.
            unsafe { x86::axpy_f64_avx2(dst, alpha, x) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if caps().neon {
            // SAFETY: `caps().neon` confirmed on AArch64.
            unsafe { arm::axpy_f64_neon(dst, alpha, x) };
            return;
        }
    }
    axpy_f64_scalar(dst, alpha, x);
}

/// Hardware-accelerated `f64` Givens rotation:
/// `(p[i], q[i]) = (c * p[i] - s * q[i], s * p[i] + c * q[i])`.
#[inline]
pub fn givens_rotate_f64(p: &mut [f64], q: &mut [f64], c: f64, s: f64) {
    #[cfg(target_arch = "x86_64")]
    {
        let c_isa = caps();
        if c_isa.avx512f {
            // SAFETY: `caps().avx512f` confirmed via CPUID.
            unsafe { x86::givens_rotate_f64_avx512(p, q, c, s) };
            return;
        }
        if c_isa.avx2_fma {
            // SAFETY: `caps().avx2_fma` confirmed via CPUID.
            unsafe { x86::givens_rotate_f64_avx2(p, q, c, s) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if caps().neon {
            // SAFETY: `caps().neon` confirmed on AArch64.
            unsafe { arm::givens_rotate_f64_neon(p, q, c, s) };
            return;
        }
    }
    givens_rotate_f64_scalar(p, q, c, s);
}

/// Hardware-accelerated `f32` dot product (`sum_i a[i] * b[i]`).
#[must_use]
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        let c = caps();
        if c.avx512f {
            // SAFETY: `caps().avx512f` confirmed via CPUID.
            return unsafe { x86::dot_f32_avx512(a, b) };
        }
        if c.avx2_fma {
            // SAFETY: `caps().avx2_fma` confirmed via CPUID.
            return unsafe { x86::dot_f32_avx2(a, b) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if caps().neon {
            // SAFETY: `caps().neon` confirmed on AArch64.
            return unsafe { arm::dot_f32_neon(a, b) };
        }
    }
    dot_f32_scalar(a, b)
}

/// Hardware-accelerated `f32` AXPY (`dst[i] += alpha * x[i]`).
#[inline]
pub fn axpy_f32(dst: &mut [f32], alpha: f32, x: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        let c = caps();
        if c.avx512f {
            // SAFETY: `caps().avx512f` confirmed via CPUID.
            unsafe { x86::axpy_f32_avx512(dst, alpha, x) };
            return;
        }
        if c.avx2_fma {
            // SAFETY: `caps().avx2_fma` confirmed via CPUID.
            unsafe { x86::axpy_f32_avx2(dst, alpha, x) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if caps().neon {
            // SAFETY: `caps().neon` confirmed on AArch64.
            unsafe { arm::axpy_f32_neon(dst, alpha, x) };
            return;
        }
    }
    axpy_f32_scalar(dst, alpha, x);
}

/// Hardware-accelerated BF16-weight × FP32-activation dot product (`f32` accumulator).
#[must_use]
#[inline]
pub fn bf16_dot_f32(w_bf16: &[u16], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        let c = caps();
        if c.avx512f {
            // SAFETY: `caps().avx512f` confirmed via CPUID.
            return unsafe { x86::bf16_dot_f32_avx512(w_bf16, x) };
        }
        if c.avx2_fma {
            // SAFETY: `caps().avx2_fma` confirmed via CPUID.
            return unsafe { x86::bf16_dot_f32_avx2(w_bf16, x) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if caps().neon {
            // SAFETY: `caps().neon` confirmed on AArch64.
            return unsafe { arm::bf16_dot_f32_neon(w_bf16, x) };
        }
    }
    bf16_dot_f32_scalar(w_bf16, x)
}

/// Hardware-accelerated 4-row-blocked BF16 matrix-vector multiply:
/// `out[r] = dot(w_bf16[r * cols .. (r + 1) * cols], x[..cols])`.
///
/// Silently bounds-clamps `rows` to `out.len()` and `w_bf16.len() / cols` (returns
/// immediately if `cols == 0` or `x.len() < cols`).
pub fn bf16_gemv_f32(w_bf16: &[u16], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    if cols == 0 || x.len() < cols {
        return;
    }
    #[allow(
        clippy::arithmetic_side_effects,
        clippy::integer_division,
        reason = "cols > 0 checked above"
    )]
    let max_rows = (w_bf16.len() / cols).min(rows).min(out.len());
    if max_rows == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if caps().avx512f {
            // SAFETY: `max_rows * cols <= w_bf16.len()`, `cols <= x.len()`, `max_rows <= out.len()`,
            // and `caps().avx512f` confirmed via CPUID.
            unsafe { x86::bf16_gemv_f32_avx512(w_bf16, max_rows, cols, x, out) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if caps().neon {
            // SAFETY: bounds verified above and `caps().neon` confirmed on AArch64.
            unsafe { arm::bf16_gemv_f32_neon(w_bf16, max_rows, cols, x, out) };
            return;
        }
    }
    for (r, dst) in out.iter_mut().take(max_rows).enumerate() {
        let start = r.saturating_mul(cols);
        let row = w_bf16.get(start..start.saturating_add(cols)).unwrap_or(&[]);
        *dst = bf16_dot_f32(row, x);
    }
}

/// Hardware-accelerated exact signed `i8` dot product (`i32` wrapping sum).
#[must_use]
#[inline]
pub fn i8_dot_i32(a: &[i8], b: &[i8]) -> i32 {
    #[cfg(target_arch = "x86_64")]
    {
        let c = caps();
        if c.avx512f && c.avx512bw && c.avx512_vnni {
            // SAFETY: `avx512f + avx512bw + avx512vnni` confirmed via CPUID.
            return unsafe { x86::i8_dot_i32_avx512_vnni(a, b) };
        }
        if c.avx2_fma {
            // SAFETY: `avx2` confirmed via CPUID.
            return unsafe { x86::i8_dot_i32_avx2(a, b) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        let c = caps();
        if c.neon && c.dotprod {
            // SAFETY: `neon + dotprod` confirmed on AArch64.
            return unsafe { arm::i8_dot_i32_dotprod(a, b) };
        }
        if c.neon {
            // SAFETY: `neon` confirmed on AArch64.
            return unsafe { arm::i8_dot_i32_neon(a, b) };
        }
    }
    i8_dot_i32_scalar(a, b)
}

/// Hardware-accelerated 2x2 INT8 matrix-tile dot product:
/// returns `[dot(a0, b0), dot(a0, b1), dot(a1, b0), dot(a1, b1)]`.
/// Uses ARMv8.6 `FEAT_I8MM` (`vmmlaq_s32`) on supporting Apple Silicon / ARM CPUs.
#[must_use]
#[inline]
pub fn i8_gemm_2x2_i32(a0: &[i8], a1: &[i8], b0: &[i8], b1: &[i8]) -> [i32; 4] {
    #[cfg(target_arch = "aarch64")]
    {
        let c = caps();
        // Fast I8MM 2x2 tile assumes a shared inner dimension `k` across all four operands;
        // uneven slice lengths fall back to independent pairwise dot products for exact parity.
        if c.neon && c.i8mm && a0.len() == a1.len() && b0.len() == b1.len() && a0.len() == b0.len()
        {
            // SAFETY: `neon + i8mm` confirmed on AArch64 and all four slices share equal length.
            return unsafe { arm::i8_gemm_2x2_i32_i8mm(a0, a1, b0, b1) };
        }
    }
    [
        i8_dot_i32(a0, b0),
        i8_dot_i32(a0, b1),
        i8_dot_i32(a1, b0),
        i8_dot_i32(a1, b1),
    ]
}

#[cfg(test)]
#[allow(
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::indexing_slicing,
    reason = "unit tests comparing SIMD kernels against f64/scalar oracles across tail lengths"
)]
mod tests {
    use super::*;

    #[test]
    fn simd_kernels_match_scalar_oracles_across_every_tail_length() {
        let _ = caps().summary();
        for n in [
            0_usize, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 128, 257, 519,
        ] {
            let a64: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.137).sin()).collect();
            let b64: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.293 + 0.5).cos()).collect();
            let got64 = dot_f64(&a64, &b64);
            let ref64 = dot_f64_scalar(&a64, &b64);
            assert!(
                (got64 - ref64).abs() <= 1e-12,
                "dot_f64 mismatch at n={n}: got={got64} ref={ref64}"
            );

            let mut dst64 = a64.clone();
            let mut ref_dst64 = a64.clone();
            axpy_f64(&mut dst64, -1.75, &b64);
            axpy_f64_scalar(&mut ref_dst64, -1.75, &b64);
            for (g, r) in dst64.iter().zip(&ref_dst64) {
                assert!((g - r).abs() <= 1e-13, "axpy_f64 mismatch at n={n}");
            }

            let mut p = a64.clone();
            let mut q = b64.clone();
            let mut rp = a64.clone();
            let mut rq = b64.clone();
            let c = 0.6_f64;
            let s = 0.8_f64;
            givens_rotate_f64(&mut p, &mut q, c, s);
            givens_rotate_f64_scalar(&mut rp, &mut rq, c, s);
            for i in 0..n {
                assert!((p[i] - rp[i]).abs() <= 1e-13, "givens p mismatch at n={n}");
                assert!((q[i] - rq[i]).abs() <= 1e-13, "givens q mismatch at n={n}");
            }

            let a32: Vec<f32> = a64.iter().map(|&v| v as f32).collect();
            let b32: Vec<f32> = b64.iter().map(|&v| v as f32).collect();
            let got32 = dot_f32(&a32, &b32);
            let ref32 = dot_f32_scalar(&a32, &b32);
            assert!(
                (got32 - ref32).abs() <= 1e-4,
                "dot_f32 mismatch at n={n}: got={got32} ref={ref32}"
            );

            let mut dst32 = a32.clone();
            let mut ref_dst32 = a32.clone();
            axpy_f32(&mut dst32, 0.375, &b32);
            axpy_f32_scalar(&mut ref_dst32, 0.375, &b32);
            for (g, r) in dst32.iter().zip(&ref_dst32) {
                assert!((g - r).abs() <= 1e-5, "axpy_f32 mismatch at n={n}");
            }

            let w_bf16: Vec<u16> = a32.iter().map(|v| (v.to_bits() >> 16) as u16).collect();
            let got_bf = bf16_dot_f32(&w_bf16, &b32);
            let ref_bf = bf16_dot_f32_scalar(&w_bf16, &b32);
            assert!(
                (got_bf - ref_bf).abs() <= 1e-4,
                "bf16_dot_f32 mismatch at n={n}: got={got_bf} ref={ref_bf}"
            );

            // Include extreme i8::MIN (-128) and i8::MAX (+127) values to verify exact
            // signed arithmetic without overflow or sign-negation bugs.
            let ai8: Vec<i8> = (0..n)
                .map(|i| match i % 5 {
                    0 => i8::MIN,
                    1 => i8::MAX,
                    _ => ((i.wrapping_mul(37) % 255) as i32 - 127) as i8,
                })
                .collect();
            let bi8: Vec<i8> = (0..n)
                .map(|i| match i % 7 {
                    0 => i8::MIN,
                    1 => i8::MAX,
                    _ => ((i.wrapping_mul(53) % 255) as i32 - 127) as i8,
                })
                .collect();
            assert_eq!(
                i8_dot_i32(&ai8, &bi8),
                i8_dot_i32_scalar(&ai8, &bi8),
                "i8_dot n={n}"
            );
            let ci8: Vec<i8> = ai8.iter().rev().copied().collect();
            let di8: Vec<i8> = bi8.iter().rev().copied().collect();
            assert_eq!(
                i8_gemm_2x2_i32(&ai8, &ci8, &bi8, &di8),
                [
                    i8_dot_i32_scalar(&ai8, &bi8),
                    i8_dot_i32_scalar(&ai8, &di8),
                    i8_dot_i32_scalar(&ci8, &bi8),
                    i8_dot_i32_scalar(&ci8, &di8),
                ],
                "i8_gemm_2x2 n={n}"
            );
        }
    }

    #[test]
    fn bf16_gemv_matches_scalar_across_blocked_and_tail_rows() {
        for (rows, cols) in [(1, 1), (4, 16), (7, 512), (9, 259)] {
            let w: Vec<u16> = (0..rows * cols)
                .map(|i| ((((i as f32) * 0.013).sin()).to_bits() >> 16) as u16)
                .collect();
            let x: Vec<f32> = (0..cols)
                .map(|i| ((i as f32) * 0.071 + 0.2).cos())
                .collect();
            let mut got = vec![0.0_f32; rows];
            bf16_gemv_f32(&w, rows, cols, &x, &mut got);
            for r in 0..rows {
                let want = bf16_dot_f32_scalar(&w[r * cols..(r + 1) * cols], &x);
                assert!(
                    (got[r] - want).abs() <= 1e-4,
                    "bf16_gemv ({rows}x{cols}) row {r}: got={} want={want}",
                    got[r]
                );
            }
        }
    }

    #[test]
    fn i8_dot_and_2x2_gemm_cover_saturation_extremes_and_unequal_lengths() {
        let max32 = [i8::MAX; 32];
        let min32 = [i8::MIN; 32];
        assert_eq!(i8_dot_i32(&max32, &max32), 32 * 127 * 127);
        assert_eq!(i8_dot_i32(&min32, &min32), 32 * (-128) * (-128));
        assert_eq!(i8_dot_i32(&max32, &min32), 32 * 127 * (-128));

        // Directly exercise the AVX2 path even on AVX-512 VNNI hosts.
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: `avx2` confirmed immediately above.
            unsafe {
                assert_eq!(x86::i8_dot_i32_avx2(&max32, &max32), 516_128);
                assert_eq!(x86::i8_dot_i32_avx2(&min32, &min32), 524_288);
                assert_eq!(x86::i8_dot_i32_avx2(&max32, &min32), -520_192);
                for n in [0_usize, 1, 15, 16, 17, 31, 32, 33, 64, 65, 128, 257, 519] {
                    let a: Vec<i8> = (0..n)
                        .map(|i| ((i.wrapping_mul(37) % 255) as i32 - 127) as i8)
                        .collect();
                    let b: Vec<i8> = (0..n)
                        .map(|i| match i % 5 {
                            0 => i8::MIN,
                            1 => i8::MAX,
                            _ => ((i.wrapping_mul(53) % 255) as i32 - 127) as i8,
                        })
                        .collect();
                    assert_eq!(
                        x86::i8_dot_i32_avx2(&a, &b),
                        i8_dot_i32_scalar(&a, &b),
                        "direct avx2 i8_dot n={n}"
                    );
                }
            }
        }

        // Unequal operand lengths must match independent pairwise minima on every arch (incl. I8MM).
        let a0 = [2_i8; 16];
        let a1: [i8; 0] = [];
        let b0 = [3_i8; 16];
        let b1 = [5_i8; 8];
        assert_eq!(
            i8_gemm_2x2_i32(&a0, &a1, &b0, &b1),
            [
                i8_dot_i32_scalar(&a0, &b0),
                i8_dot_i32_scalar(&a0, &b1),
                i8_dot_i32_scalar(&a1, &b0),
                i8_dot_i32_scalar(&a1, &b1),
            ]
        );
    }
}
