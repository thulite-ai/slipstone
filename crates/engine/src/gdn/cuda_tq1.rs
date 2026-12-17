//! Safe, typed, length-checked CUDA launch wrappers for [`TQ1_PTX`]
//! (`TQ1_0`, `Q2_K`, `Q3_K`, and generalized `FWHT_1024` sign-mode kernels).
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::integer_division,
    clippy::many_single_char_names,
    clippy::missing_errors_doc,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::doc_markdown,
    reason = "bounds checked explicitly before every CUDA launch"
)]

use super::cuda_ptq1::Ptq1CudaKernels;
use super::ptq1::{
    FWHT_BLOCK, HadamardSignMode, Q2_K_BLOCK_BYTES, Q3_K_BLOCK_BYTES, QK_K, QK_PTQ1_0,
    TQ1_0_BLOCK_BYTES,
};
use super::ptx_tq1;
use crate::Refusal;
use crate::ffi::cuda::{
    ApprovedPtx, Arg, Context, Function, KernelParam, LaunchDims, Module, Stream,
};
use crate::inkling2::{DeviceSlice, EntrySpec, exact_len, parse_entries, shape};

use KernelParam::{Pointer as P, U32};

/// Approved PTX module for `TQ1_0` / `Q2_K` / `Q3_K` / `prism.hadamard` models.
pub const TQ1_PTX: ApprovedPtx = ApprovedPtx::new("bonsai-tq1-v1", ptx_tq1::TEXT);

/// Every `.entry` of [`TQ1_PTX`], in source order.
pub const TQ1_ENTRIES: [EntrySpec; 8] = [
    EntrySpec {
        name: "fwht_1024_mode_f32",
        params: &[P, P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "embed_lookup_q2_k_f32",
        params: &[P, P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "q3_k_gemv_f32",
        params: &[P, P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "tq1_0_gemv_f32",
        params: &[P, P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "tq1_0_gemm_tc_f32",
        params: &[P, P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "gdn_alpha_beta_decay_f16",
        params: &[P, P, P, P, P, P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "fwht_1024_mode_quant_ptq1_f32",
        params: &[P, P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "fwht_1024_mode_swiglu_quant_ptq1_f32",
        params: &[P, P, P, P, U32, U32, U32],
    },
];

const FWHT_MODE: usize = 0;
const EMBED_Q2_K: usize = 1;
const Q3_K_GEMV: usize = 2;
const TQ1_GEMV: usize = 3;
const TQ1_GEMM_TC: usize = 4;
const GDN_ALPHA_BETA_F16: usize = 5;
const FWHT_MODE_QUANT_PTQ1: usize = 6;
const FWHT_MODE_SWIGLU_QUANT_PTQ1: usize = 7;

/// Bitmask flags passed to `fwht_1024_mode_f32`.
const MODE_PRE_SIGN: u32 = 1 << 0;
const MODE_POST_SIGN: u32 = 1 << 1;
const MODE_GDN_V_PERM: u32 = 1 << 2;

fn u32_of(v: usize) -> Result<u32, Refusal> {
    u32::try_from(v).map_err(|_| Refusal::Size)
}

/// Convert `(HadamardSignMode, gdn_perm)` into the `fwht_1024_mode_f32` bitmask.
#[must_use]
pub const fn hadamard_mode_flags(sign_mode: HadamardSignMode, gdn_perm: bool) -> u32 {
    let base = match sign_mode {
        HadamardSignMode::Identity => 0,
        HadamardSignMode::Explicit => MODE_PRE_SIGN,
        HadamardSignMode::ExplicitPost => MODE_POST_SIGN,
    };
    if gdn_perm {
        base | MODE_GDN_V_PERM
    } else {
        base
    }
}

/// Loaded CUDA module holding the `TQ1_0`, `Q2_K`, `Q3_K`, and `FWHT_1024` sign-mode kernels.
#[derive(Debug)]
pub struct Tq1CudaKernels {
    module: Module,
    f: Vec<Function>,
}

impl Tq1CudaKernels {
    /// Validate [`TQ1_PTX`] against [`TQ1_ENTRIES`], JIT-compile it, and bind every entry.
    pub fn load(ctx: &Context) -> Result<Self, Refusal> {
        let declared = parse_entries(TQ1_PTX.text())?;
        let expected: Vec<(String, Vec<KernelParam>)> = TQ1_ENTRIES
            .iter()
            .map(|e| (e.name.to_owned(), e.params.to_vec()))
            .collect();
        if declared != expected {
            return Err(shape("tq1_ptx", "the .entry lists differ from TQ1_ENTRIES"));
        }
        let module = ctx.load_approved(&TQ1_PTX)?;
        let f = TQ1_ENTRIES
            .iter()
            .map(|e| module.function_typed(e.name, e.params.to_vec()))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self { module, f })
    }

    /// Underlying loaded CUDA module.
    #[must_use]
    pub const fn module(&self) -> &Module {
        &self.module
    }

    fn go(
        &self,
        index: usize,
        stream: &Stream,
        dims: LaunchDims,
        args: &[Arg<'_>],
    ) -> Result<(), Refusal> {
        self.f
            .get(index)
            .ok_or(Refusal::Size)?
            .launch_dims(Some(stream), dims, args)
    }

    /// Launch normalized Sylvester `FWHT_1024` with configurable `sign_mode`
    /// (`Identity` / `Explicit` / `ExplicitPost`) and optional `gdn_v_grouped`
    /// permutation (`k == 6144`).
    pub fn fwht_1024_mode(
        &self,
        stream: &Stream,
        x: &DeviceSlice<f32>,
        signs: &DeviceSlice<f32>,
        out: &mut DeviceSlice<f32>,
        k: usize,
        batch: usize,
        sign_mode: HadamardSignMode,
        gdn_perm: bool,
    ) -> Result<(), Refusal> {
        if k == 0 || !k.is_multiple_of(FWHT_BLOCK) || batch == 0 {
            return Err(shape(
                "fwht_1024_mode",
                "k must be a positive multiple of 1024 and batch > 0",
            ));
        }
        if gdn_perm && k != 6144 {
            return Err(shape("fwht_1024_mode", "gdn_perm requires k == 6144"));
        }
        let elems = batch.checked_mul(k).ok_or(Refusal::Size)?;
        if x.len() < elems || out.len() < elems {
            return Err(shape("fwht_1024_mode", "x or out too small for batch * k"));
        }
        if sign_mode != HadamardSignMode::Identity {
            exact_len("fwht_1024_mode", "signs", Some(k), signs.len())?;
        }
        let chunks = k / FWHT_BLOCK;
        let flags = hadamard_mode_flags(sign_mode, gdn_perm);
        let dims = LaunchDims {
            grid: [u32_of(chunks)?, u32_of(batch)?, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            FWHT_MODE,
            stream,
            dims,
            &[
                x.arg(),
                signs.arg(),
                out.arg(),
                Arg::U32(u32_of(k)?),
                Arg::U32(u32_of(batch)?),
                Arg::U32(flags),
            ],
        )
    }

    /// Launch `Q2_K` (`84 B/256`) embedding lookup into `out[batch, hidden]`.
    pub fn embed_lookup_q2_k(
        &self,
        stream: &Stream,
        w_q2k: &DeviceSlice<u8>,
        tok_ids: &DeviceSlice<u32>,
        out: &mut DeviceSlice<f32>,
        vocab: usize,
        hidden: usize,
        batch: usize,
    ) -> Result<(), Refusal> {
        if vocab == 0 || hidden == 0 || !hidden.is_multiple_of(QK_K) || batch == 0 {
            return Err(shape(
                "embed_lookup_q2_k",
                "vocab > 0, hidden positive multiple of 256, batch > 0",
            ));
        }
        let nb = hidden / QK_K;
        let w_bytes = vocab
            .checked_mul(nb)
            .and_then(|v| v.checked_mul(Q2_K_BLOCK_BYTES))
            .ok_or(Refusal::Size)?;
        if w_q2k.len() < w_bytes {
            return Err(shape("embed_lookup_q2_k", "w_q2k too small"));
        }
        if tok_ids.len() < batch {
            return Err(shape("embed_lookup_q2_k", "tok_ids too small"));
        }
        let out_elems = batch.checked_mul(hidden).ok_or(Refusal::Size)?;
        if out.len() < out_elems {
            return Err(shape("embed_lookup_q2_k", "out too small"));
        }
        let dims = LaunchDims {
            grid: [u32_of(nb)?, u32_of(batch)?, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            EMBED_Q2_K,
            stream,
            dims,
            &[
                w_q2k.arg(),
                tok_ids.arg(),
                out.arg(),
                Arg::U32(u32_of(vocab)?),
                Arg::U32(u32_of(hidden)?),
                Arg::U32(u32_of(batch)?),
            ],
        )
    }

    /// Launch warp-parallel `Q3_K` (`110 B/256`) GEMV for `batch >= 1`.
    pub fn q3_k_gemv(
        &self,
        stream: &Stream,
        w_q3k: &DeviceSlice<u8>,
        x: &DeviceSlice<f32>,
        y: &mut DeviceSlice<f32>,
        rows: usize,
        k: usize,
        batch: usize,
    ) -> Result<(), Refusal> {
        if rows == 0 || k == 0 || !k.is_multiple_of(QK_K) || batch == 0 {
            return Err(shape(
                "q3_k_gemv",
                "rows > 0, k positive multiple of 256, batch > 0",
            ));
        }
        let nb = k / QK_K;
        let w_bytes = rows
            .checked_mul(nb)
            .and_then(|v| v.checked_mul(Q3_K_BLOCK_BYTES))
            .ok_or(Refusal::Size)?;
        let x_elems = batch.checked_mul(k).ok_or(Refusal::Size)?;
        let y_elems = batch.checked_mul(rows).ok_or(Refusal::Size)?;
        if w_q3k.len() < w_bytes || x.len() < x_elems || y.len() < y_elems {
            return Err(shape("q3_k_gemv", "w_q3k, x, or y too small"));
        }
        let dims = LaunchDims {
            grid: [u32_of(rows.div_ceil(4))?, u32_of(batch)?, 1],
            block: [128, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            Q3_K_GEMV,
            stream,
            dims,
            &[
                w_q3k.arg(),
                x.arg(),
                y.arg(),
                Arg::U32(u32_of(rows)?),
                Arg::U32(u32_of(k)?),
                Arg::U32(u32_of(batch)?),
            ],
        )
    }

    /// Launch high-bandwidth `TQ1_0` (`54 B/256`) decode GEMV (`batch >= 1`).
    pub fn tq1_0_gemv(
        &self,
        stream: &Stream,
        w_tq1: &DeviceSlice<u8>,
        x: &DeviceSlice<f32>,
        y: &mut DeviceSlice<f32>,
        rows: usize,
        k: usize,
        batch: usize,
    ) -> Result<(), Refusal> {
        if rows == 0 || k == 0 || !k.is_multiple_of(QK_K) || batch == 0 {
            return Err(shape(
                "tq1_0_gemv",
                "rows > 0, k positive multiple of 256, batch > 0",
            ));
        }
        let nb = k / QK_K;
        let w_bytes = rows
            .checked_mul(nb)
            .and_then(|v| v.checked_mul(TQ1_0_BLOCK_BYTES))
            .ok_or(Refusal::Size)?;
        let x_elems = batch.checked_mul(k).ok_or(Refusal::Size)?;
        let y_elems = batch.checked_mul(rows).ok_or(Refusal::Size)?;
        if w_tq1.len() < w_bytes || x.len() < x_elems || y.len() < y_elems {
            return Err(shape("tq1_0_gemv", "w_tq1, x, or y too small"));
        }
        let dims = LaunchDims {
            grid: [u32_of(rows.div_ceil(8))?, u32_of(batch)?, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            TQ1_GEMV,
            stream,
            dims,
            &[
                w_tq1.arg(),
                x.arg(),
                y.arg(),
                Arg::U32(u32_of(rows)?),
                Arg::U32(u32_of(k)?),
                Arg::U32(u32_of(batch)?),
            ],
        )
    }

    /// Launch Tensor Core `mma.sync.aligned.m16n8k16` BF16 prefill GEMM over raw
    /// `TQ1_0` weights with exact FP32 per-block `d` scaling (`rows % 64 == 0`,
    /// `k % 256 == 0`, `batch >= 1`).
    pub fn tq1_0_gemm_tc(
        &self,
        stream: &Stream,
        w_tq1: &DeviceSlice<u8>,
        x: &DeviceSlice<f32>,
        y: &mut DeviceSlice<f32>,
        rows: usize,
        k: usize,
        batch: usize,
    ) -> Result<(), Refusal> {
        if rows == 0 || !rows.is_multiple_of(64) || k == 0 || !k.is_multiple_of(QK_K) || batch == 0
        {
            return Err(shape(
                "tq1_0_gemm_tc",
                "rows positive multiple of 64, k positive multiple of 256, batch > 0",
            ));
        }
        let nb = k / QK_K;
        let w_bytes = rows
            .checked_mul(nb)
            .and_then(|v| v.checked_mul(TQ1_0_BLOCK_BYTES))
            .ok_or(Refusal::Size)?;
        let x_elems = batch.checked_mul(k).ok_or(Refusal::Size)?;
        let y_elems = batch.checked_mul(rows).ok_or(Refusal::Size)?;
        if w_tq1.len() < w_bytes || x.len() < x_elems || y.len() < y_elems {
            return Err(shape("tq1_0_gemm_tc", "w_tq1, x, or y too small"));
        }
        let dims = LaunchDims {
            grid: [u32_of(rows / 64)?, u32_of(batch.div_ceil(64))?, 1],
            block: [128, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            TQ1_GEMM_TC,
            stream,
            dims,
            &[
                w_tq1.arg(),
                x.arg(),
                y.arg(),
                Arg::U32(u32_of(rows)?),
                Arg::U32(u32_of(k)?),
                Arg::U32(u32_of(batch)?),
            ],
        )
    }

    /// Dispatch `TQ1_0` linear projection: `tq1_0_gemv` for small decode batches
    /// (`batch < 16` or `rows % 64 != 0`), `tq1_0_gemm_tc` Tensor Core GEMM for
    /// prefill batches (`batch >= 16` and `rows % 64 == 0`).
    pub fn tq1_0_linear(
        &self,
        stream: &Stream,
        w_tq1: &DeviceSlice<u8>,
        x: &DeviceSlice<f32>,
        y: &mut DeviceSlice<f32>,
        rows: usize,
        k: usize,
        batch: usize,
    ) -> Result<(), Refusal> {
        if batch >= 16 && rows.is_multiple_of(64) {
            self.tq1_0_gemm_tc(stream, w_tq1, x, y, rows, k, batch)
        } else {
            self.tq1_0_gemv(stream, w_tq1, x, y, rows, k, batch)
        }
    }

    /// Launch fused native-`F16` `ssm_alpha` + `ssm_beta` GEMV + GDN decay/beta gates.
    pub fn gdn_alpha_beta_decay_f16(
        &self,
        stream: &Stream,
        w_alpha_f16: &DeviceSlice<u8>,
        w_beta_f16: &DeviceSlice<u8>,
        x: &DeviceSlice<f32>,
        ssm_a: &DeviceSlice<f32>,
        dt_bias: &DeviceSlice<f32>,
        decay_out: &mut DeviceSlice<f32>,
        beta_out: &mut DeviceSlice<f32>,
        nv: usize,
        k: usize,
        batch: usize,
    ) -> Result<(), Refusal> {
        let kn = "gdn_alpha_beta_decay_f16";
        if nv == 0 || k == 0 || !k.is_multiple_of(4) || batch == 0 {
            return Err(shape(kn, "nv > 0, k positive multiple of 4, batch > 0"));
        }
        let w_bytes = nv
            .checked_mul(k)
            .and_then(|v| v.checked_mul(2))
            .ok_or(Refusal::Size)?;
        let x_elems = batch.checked_mul(k).ok_or(Refusal::Size)?;
        let out_elems = batch.checked_mul(nv).ok_or(Refusal::Size)?;
        if w_alpha_f16.len() < w_bytes
            || w_beta_f16.len() < w_bytes
            || x.len() < x_elems
            || ssm_a.len() < nv
            || dt_bias.len() < nv
            || decay_out.len() < out_elems
            || beta_out.len() < out_elems
        {
            return Err(shape(kn, "buffer too small"));
        }
        let dims = LaunchDims {
            grid: [u32_of(nv)?, u32_of(batch)?, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            GDN_ALPHA_BETA_F16,
            stream,
            dims,
            &[
                w_alpha_f16.arg(),
                w_beta_f16.arg(),
                x.arg(),
                ssm_a.arg(),
                dt_bias.arg(),
                decay_out.arg(),
                beta_out.arg(),
                Arg::U32(u32_of(nv)?),
                Arg::U32(u32_of(k)?),
                Arg::U32(u32_of(batch)?),
            ],
        )
    }

    /// Launch fused normalized Sylvester `FWHT_1024` (with `Identity` / `Explicit` /
    /// `ExplicitPost` sign mode and optional `gdn_v_grouped` permutation) + lane-packed
    /// `Q8_PTQ` quantization directly for `PTQ1_0_PACK16` Tensor Core kernels.
    pub fn fwht_1024_mode_quant_ptq1(
        &self,
        stream: &Stream,
        x: &DeviceSlice<f32>,
        signs: &DeviceSlice<f32>,
        out_q8: &mut DeviceSlice<u8>,
        k: usize,
        batch: usize,
        sign_mode: HadamardSignMode,
        gdn_perm: bool,
    ) -> Result<(), Refusal> {
        let kn = "fwht_1024_mode_quant_ptq1";
        if k == 0 || !k.is_multiple_of(FWHT_BLOCK) || batch == 0 {
            return Err(shape(
                kn,
                "k must be a positive multiple of 1024 and batch > 0",
            ));
        }
        if gdn_perm && k != 6144 {
            return Err(shape(kn, "gdn_perm requires k == 6144"));
        }
        let x_elems = batch.checked_mul(k).ok_or(Refusal::Size)?;
        let need_q8 = Ptq1CudaKernels::pack16_x_bytes(k / QK_PTQ1_0, batch);
        if x.len() < x_elems || out_q8.len() < need_q8 {
            return Err(shape(kn, "x or out_q8 too small"));
        }
        exact_len(kn, "signs", Some(k), signs.len())?;
        let flags = hadamard_mode_flags(sign_mode, gdn_perm);
        let dims = LaunchDims {
            grid: [u32_of(k / FWHT_BLOCK)?, u32_of(batch)?, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            FWHT_MODE_QUANT_PTQ1,
            stream,
            dims,
            &[
                x.arg(),
                signs.arg(),
                out_q8.arg(),
                Arg::U32(u32_of(k)?),
                Arg::U32(u32_of(batch)?),
                Arg::U32(flags),
            ],
        )
    }

    /// Launch fused `SwiGLU(gate, up)` + normalized Sylvester `FWHT_1024` (with
    /// `Identity` / `Explicit` / `ExplicitPost` sign mode) + lane-packed `Q8_PTQ`
    /// quantization directly for `PTQ1_0_PACK16` Tensor Core kernels.
    pub fn fwht_1024_mode_swiglu_quant_ptq1(
        &self,
        stream: &Stream,
        gate: &DeviceSlice<f32>,
        up: &DeviceSlice<f32>,
        signs: &DeviceSlice<f32>,
        out_q8: &mut DeviceSlice<u8>,
        k: usize,
        batch: usize,
        sign_mode: HadamardSignMode,
    ) -> Result<(), Refusal> {
        let kn = "fwht_1024_mode_swiglu_quant_ptq1";
        if k == 0 || !k.is_multiple_of(FWHT_BLOCK) || batch == 0 {
            return Err(shape(
                kn,
                "k must be a positive multiple of 1024 and batch > 0",
            ));
        }
        let x_elems = batch.checked_mul(k).ok_or(Refusal::Size)?;
        let need_q8 = Ptq1CudaKernels::pack16_x_bytes(k / QK_PTQ1_0, batch);
        if gate.len() < x_elems || up.len() < x_elems || out_q8.len() < need_q8 {
            return Err(shape(kn, "gate, up, or out_q8 too small"));
        }
        exact_len(kn, "signs", Some(k), signs.len())?;
        let flags = hadamard_mode_flags(sign_mode, false);
        let dims = LaunchDims {
            grid: [u32_of(k / FWHT_BLOCK)?, u32_of(batch)?, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            FWHT_MODE_SWIGLU_QUANT_PTQ1,
            stream,
            dims,
            &[
                gate.arg(),
                up.arg(),
                signs.arg(),
                out_q8.arg(),
                Arg::U32(u32_of(k)?),
                Arg::U32(u32_of(batch)?),
                Arg::U32(flags),
            ],
        )
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::panic,
    reason = "GPU kernel verification against CPU f64 reference oracles"
)]
mod tests {
    use super::*;
    use crate::ffi::cuda::Cuda;
    use crate::gdn::ptq1::{
        dequantize_row_q2_k, hadamard_forward_with_mode, q3_k_gemv_ref, quantize_block_tq1_0,
        tq1_0_gemv_ref,
    };

    fn cuda_ctx() -> Option<(Context, Stream)> {
        let required = std::env::var_os("SLIPSTONE_REQUIRE_CUDA").is_some();
        match Cuda::load()
            .and_then(|c| c.device(0))
            .and_then(|d| d.context())
        {
            Ok(ctx) => {
                let s = ctx.stream().unwrap();
                Some((ctx, s))
            }
            Err(e) if required => panic!("SLIPSTONE_REQUIRE_CUDA set but CUDA failed: {e:?}"),
            Err(_) => None,
        }
    }

    fn pseudo_f32(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let u = ((*seed >> 40) as f32) / ((1_u32 << 24) as f32);
        (u - 0.5) * 2.0
    }

    fn pseudo_u8(seed: &mut u64) -> u8 {
        *seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (*seed >> 56) as u8
    }

    #[test]
    fn cuda_fwht_1024_mode_matches_cpu_for_all_sign_modes_and_gdn_perm() {
        let Some((ctx, stream)) = cuda_ctx() else {
            return;
        };
        let k = Tq1CudaKernels::load(&ctx).unwrap();
        let mut seed = 0x51a0_0001_u64;

        for (width, gdn_perm) in [(2048_usize, false), (6144, true)] {
            let batch = 3_usize;
            let x: Vec<f32> = (0..batch * width).map(|_| pseudo_f32(&mut seed)).collect();
            let signs: Vec<f32> = (0..width)
                .map(|_| {
                    if pseudo_u8(&mut seed) & 1 == 0 {
                        1.0
                    } else {
                        -1.0
                    }
                })
                .collect();
            let d_x = DeviceSlice::upload(&ctx, &x).unwrap();
            let d_s = DeviceSlice::upload(&ctx, &signs).unwrap();
            let mut d_out = DeviceSlice::<f32>::zeroed(&ctx, batch * width).unwrap();

            for mode in [
                HadamardSignMode::Identity,
                HadamardSignMode::Explicit,
                HadamardSignMode::ExplicitPost,
            ] {
                k.fwht_1024_mode(
                    &stream, &d_x, &d_s, &mut d_out, width, batch, mode, gdn_perm,
                )
                .unwrap();
                let got = d_out.read_on(&stream).unwrap();

                for b in 0..batch {
                    let want = hadamard_forward_with_mode(
                        &x[b * width..(b + 1) * width],
                        &signs,
                        gdn_perm.then_some((128, 16, 3)),
                        mode,
                    )
                    .unwrap();
                    let max_err = got[b * width..(b + 1) * width]
                        .iter()
                        .zip(&want)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0_f32, f32::max);
                    assert!(
                        max_err < 1e-5,
                        "fwht mode={mode:?} gdn_perm={gdn_perm} b={b} max_err={max_err}"
                    );
                }
            }
        }
    }

    #[test]
    fn cuda_embed_lookup_q2_k_matches_cpu_exact() {
        let Some((ctx, stream)) = cuda_ctx() else {
            return;
        };
        let k = Tq1CudaKernels::load(&ctx).unwrap();
        let vocab = 19_usize;
        let hidden = 1024_usize;
        let nb = hidden / QK_K;
        let row_bytes = nb * Q2_K_BLOCK_BYTES;
        let mut seed = 0x9202_u64;
        let mut raw = vec![0_u8; vocab * row_bytes];
        for r in 0..vocab {
            for b in 0..nb {
                let off = r * row_bytes + b * Q2_K_BLOCK_BYTES;
                for byte in &mut raw[off..off + 80] {
                    *byte = pseudo_u8(&mut seed);
                }
                // Clean normal FP16 scales for d and dmin
                let d_bits = crate::gdn::ptq1::f32_to_f16(0.01 + pseudo_f32(&mut seed).abs() * 0.2);
                let dm_bits =
                    crate::gdn::ptq1::f32_to_f16(0.005 + pseudo_f32(&mut seed).abs() * 0.1);
                raw[off + 80..off + 82].copy_from_slice(&d_bits.to_le_bytes());
                raw[off + 82..off + 84].copy_from_slice(&dm_bits.to_le_bytes());
            }
        }

        let tok_ids = vec![0_u32, 7, 18, 3, 999]; // includes OOB token -> zero row
        let d_w = DeviceSlice::upload(&ctx, &raw).unwrap();
        let d_ids = DeviceSlice::upload(&ctx, &tok_ids).unwrap();
        let mut d_out = DeviceSlice::<f32>::scratch(&ctx, tok_ids.len() * hidden).unwrap();

        k.embed_lookup_q2_k(
            &stream,
            &d_w,
            &d_ids,
            &mut d_out,
            vocab,
            hidden,
            tok_ids.len(),
        )
        .unwrap();
        let got = d_out.read_on(&stream).unwrap();

        for (bi, &tid) in tok_ids.iter().enumerate() {
            let slice = &got[bi * hidden..(bi + 1) * hidden];
            if (tid as usize) >= vocab {
                assert!(
                    slice.iter().all(|&v| v == 0.0),
                    "OOB token must yield zeros"
                );
            } else {
                let row = &raw[tid as usize * row_bytes..(tid as usize + 1) * row_bytes];
                let want = dequantize_row_q2_k(row, hidden).unwrap();
                let max_err = slice
                    .iter()
                    .zip(&want)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(max_err < 1e-6, "q2_k embed tid={tid} max_err={max_err}");
            }
        }
    }

    #[test]
    fn cuda_q3_k_gemv_matches_cpu_f64_oracle() {
        let Some((ctx, stream)) = cuda_ctx() else {
            return;
        };
        let k_mod = Tq1CudaKernels::load(&ctx).unwrap();
        let rows = 131_usize; // deliberately non-multiple of 4
        let k = 1024_usize;
        let batch = 5_usize;
        let nb = k / QK_K;
        let row_bytes = nb * Q3_K_BLOCK_BYTES;
        let mut seed = 0x3333_u64;
        let mut raw = vec![0_u8; rows * row_bytes];
        for r in 0..rows {
            for b in 0..nb {
                let off = r * row_bytes + b * Q3_K_BLOCK_BYTES;
                for byte in &mut raw[off..off + 108] {
                    *byte = pseudo_u8(&mut seed);
                }
                let d_bits =
                    crate::gdn::ptq1::f32_to_f16(0.002 + pseudo_f32(&mut seed).abs() * 0.05);
                raw[off + 108..off + 110].copy_from_slice(&d_bits.to_le_bytes());
            }
        }
        let x: Vec<f32> = (0..batch * k).map(|_| pseudo_f32(&mut seed)).collect();

        let d_w = DeviceSlice::upload(&ctx, &raw).unwrap();
        let d_x = DeviceSlice::upload(&ctx, &x).unwrap();
        let mut d_y = DeviceSlice::<f32>::zeroed(&ctx, batch * rows).unwrap();

        k_mod
            .q3_k_gemv(&stream, &d_w, &d_x, &mut d_y, rows, k, batch)
            .unwrap();
        let got = d_y.read_on(&stream).unwrap();

        for b in 0..batch {
            let want = q3_k_gemv_ref(&raw, rows, k, &x[b * k..(b + 1) * k]).unwrap();
            let max_err = got[b * rows..(b + 1) * rows]
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            let max_mag = want.iter().map(|v| v.abs()).fold(1.0_f32, f32::max);
            assert!(
                max_err / max_mag < 1e-5,
                "q3_k gemv b={b} max_err={max_err} max_mag={max_mag}"
            );
        }
    }

    #[test]
    fn cuda_tq1_0_gemv_and_tensor_core_gemm_match_cpu_f64_oracle() {
        let Some((ctx, stream)) = cuda_ctx() else {
            return;
        };
        let k_mod = Tq1CudaKernels::load(&ctx).unwrap();
        let mut seed = 0x7171_u64;

        // 1. Test GEMV on non-multiple-of-8 rows and odd block count (nb = 5 -> k = 1280)
        {
            let rows = 133_usize;
            let k = 1280_usize;
            let batch = 3_usize;
            let nb = k / QK_K;
            let mut raw = Vec::with_capacity(rows * nb * TQ1_0_BLOCK_BYTES);
            for _ in 0..rows * nb {
                let mut blk = [0.0_f32; QK_K];
                for v in &mut blk {
                    *v = pseudo_f32(&mut seed);
                }
                raw.extend_from_slice(&quantize_block_tq1_0(&blk));
            }
            let x: Vec<f32> = (0..batch * k).map(|_| pseudo_f32(&mut seed)).collect();
            let d_w = DeviceSlice::upload(&ctx, &raw).unwrap();
            let d_x = DeviceSlice::upload(&ctx, &x).unwrap();
            let mut d_y = DeviceSlice::<f32>::zeroed(&ctx, batch * rows).unwrap();

            k_mod
                .tq1_0_gemv(&stream, &d_w, &d_x, &mut d_y, rows, k, batch)
                .unwrap();
            let got = d_y.read_on(&stream).unwrap();

            for b in 0..batch {
                let want = tq1_0_gemv_ref(&raw, rows, k, &x[b * k..(b + 1) * k]).unwrap();
                let max_err = got[b * rows..(b + 1) * rows]
                    .iter()
                    .zip(&want)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                let max_mag = want.iter().map(|v| v.abs()).fold(1.0_f32, f32::max);
                assert!(
                    max_err / max_mag < 1e-5,
                    "tq1_0 gemv b={b} max_err={max_err} max_mag={max_mag}"
                );
            }
        }

        // 2. Test Tensor Core GEMM across tail and multi-tile batches (1, 7, 17, 64, 73)
        let rows = 192_usize; // 3 x 64
        let k = 1024_usize; // 4 x 256
        let nb = k / QK_K;
        let mut raw = Vec::with_capacity(rows * nb * TQ1_0_BLOCK_BYTES);
        for _ in 0..rows * nb {
            let mut blk = [0.0_f32; QK_K];
            for v in &mut blk {
                *v = pseudo_f32(&mut seed);
            }
            raw.extend_from_slice(&quantize_block_tq1_0(&blk));
        }
        let d_w = DeviceSlice::upload(&ctx, &raw).unwrap();

        for batch in [1_usize, 7, 17, 64, 73] {
            let x: Vec<f32> = (0..batch * k).map(|_| pseudo_f32(&mut seed)).collect();
            let d_x = DeviceSlice::upload(&ctx, &x).unwrap();
            let mut d_y = DeviceSlice::<f32>::zeroed(&ctx, batch * rows).unwrap();

            k_mod
                .tq1_0_gemm_tc(&stream, &d_w, &d_x, &mut d_y, rows, k, batch)
                .unwrap();
            let got = d_y.read_on(&stream).unwrap();

            for b in 0..batch {
                let want = tq1_0_gemv_ref(&raw, rows, k, &x[b * k..(b + 1) * k]).unwrap();
                let mut sum_sq_err = 0.0_f64;
                let mut sum_sq_ref = 0.0_f64;
                let mut max_err = 0.0_f32;
                for (&g, &w) in got[b * rows..(b + 1) * rows].iter().zip(&want) {
                    let e = (g - w).abs();
                    max_err = max_err.max(e);
                    sum_sq_err += f64::from(e) * f64::from(e);
                    sum_sq_ref += f64::from(w) * f64::from(w);
                }
                let rel_l2 = (sum_sq_err / sum_sq_ref.max(1e-12)).sqrt();
                assert!(
                    rel_l2 < 3e-3,
                    "tq1_0 gemm_tc batch={batch} b={b} rel_l2={rel_l2:.5} max_err={max_err:.4}"
                );
            }
        }
    }

    #[test]
    fn cuda_gdn_alpha_beta_decay_f16_matches_cpu_f64_oracle() {
        let Some((ctx, stream)) = cuda_ctx() else {
            return;
        };
        let k_mod = Tq1CudaKernels::load(&ctx).unwrap();
        let nv = 48_usize;
        let k = 1024_usize;
        let batch = 5_usize;
        let mut seed = 0xab16_u64;

        let mut wa_bytes = Vec::with_capacity(nv * k * 2);
        let mut wb_bytes = Vec::with_capacity(nv * k * 2);
        let mut wa_f32 = Vec::with_capacity(nv * k);
        let mut wb_f32 = Vec::with_capacity(nv * k);
        for _ in 0..nv * k {
            let a_bits = crate::gdn::ptq1::f32_to_f16(pseudo_f32(&mut seed) * 0.05);
            let b_bits = crate::gdn::ptq1::f32_to_f16(pseudo_f32(&mut seed) * 0.05);
            wa_bytes.extend_from_slice(&a_bits.to_le_bytes());
            wb_bytes.extend_from_slice(&b_bits.to_le_bytes());
            wa_f32.push(crate::gdn::ptq1::f16_to_f32(a_bits));
            wb_f32.push(crate::gdn::ptq1::f16_to_f32(b_bits));
        }
        let x: Vec<f32> = (0..batch * k).map(|_| pseudo_f32(&mut seed)).collect();
        let ssm_a: Vec<f32> = (0..nv)
            .map(|_| -(0.1 + pseudo_f32(&mut seed).abs()))
            .collect();
        let dt_bias: Vec<f32> = (0..nv).map(|_| pseudo_f32(&mut seed) * 0.5).collect();

        let d_wa = DeviceSlice::upload(&ctx, &wa_bytes).unwrap();
        let d_wb = DeviceSlice::upload(&ctx, &wb_bytes).unwrap();
        let d_x = DeviceSlice::upload(&ctx, &x).unwrap();
        let d_a = DeviceSlice::upload(&ctx, &ssm_a).unwrap();
        let d_dt = DeviceSlice::upload(&ctx, &dt_bias).unwrap();
        let mut d_dec = DeviceSlice::<f32>::zeroed(&ctx, batch * nv).unwrap();
        let mut d_bet = DeviceSlice::<f32>::zeroed(&ctx, batch * nv).unwrap();

        k_mod
            .gdn_alpha_beta_decay_f16(
                &stream, &d_wa, &d_wb, &d_x, &d_a, &d_dt, &mut d_dec, &mut d_bet, nv, k, batch,
            )
            .unwrap();
        let got_dec = d_dec.read_on(&stream).unwrap();
        let got_bet = d_bet.read_on(&stream).unwrap();

        for b in 0..batch {
            for h in 0..nv {
                let mut dot_a = 0.0_f64;
                let mut dot_b = 0.0_f64;
                for i in 0..k {
                    let xv = f64::from(x[b * k + i]);
                    dot_a += f64::from(wa_f32[h * k + i]) * xv;
                    dot_b += f64::from(wb_f32[h * k + i]) * xv;
                }
                let sp = crate::gdn::softplus_f64(dot_a + f64::from(dt_bias[h]));
                let want_dec = (f64::from(ssm_a[h]) * sp).exp() as f32;
                let want_bet = crate::gdn::sigmoid_f64(dot_b) as f32;
                let ed = (got_dec[b * nv + h] - want_dec).abs();
                let eb = (got_bet[b * nv + h] - want_bet).abs();
                assert!(ed < 1e-5, "decay b={b} h={h} err={ed}");
                assert!(eb < 1e-5, "beta b={b} h={h} err={eb}");
            }
        }
    }

    #[test]
    fn cuda_buffer_subslice_and_device_arena_enforce_bounds_aliasing_and_cleanup() {
        let Some((ctx, stream)) = cuda_ctx() else {
            return;
        };
        let (before_cnt, before_bytes) = ctx.live_allocations();

        // 1. Direct Buffer::subslice alignment, bounds, overlap, and disjoint isolation.
        let parent = ctx.alloc(1024).unwrap();
        assert!(
            parent.subslice(1, 256).is_err(),
            "unaligned offset must fail"
        );
        assert!(
            parent.subslice(0, 0).is_err(),
            "zero-length subslice must fail"
        );
        assert!(
            parent.subslice(768, 512).is_err(),
            "past-end subslice must fail"
        );
        let a = parent.subslice(0, 200).unwrap();
        let b = parent.subslice(256, 200).unwrap();
        let overlap = parent.subslice(0, 512).unwrap();
        assert!(
            !a.is_same(&b),
            "disjoint subslices must not report aliasing"
        );
        assert!(a.is_same(&overlap) && b.is_same(&overlap));
        assert!(a.is_same(&parent));
        // Absolute-offset range overlap across sub-views with different base offsets:
        // `a` is [0..200), `b` is [256..456), `overlap` is [0..512).
        assert!(!a.overlaps(0, 64, &overlap, 256, 64));
        assert!(b.overlaps(0, 64, &overlap, 256, 64));
        assert!(!b.overlaps(0, 64, &overlap, 0, 64));
        assert!(!b.overlaps(0, 0, &overlap, 256, 64));
        assert!(b.overlaps(usize::MAX, 4, &overlap, 0, 4));
        // `P8::copy_words` rejects overlapping sub-views with different base offsets and
        // accepts disjoint sub-views inside the same parent allocation.
        let p8 = crate::inkling2::p8::Inkling2P8Kernels::load(&ctx).unwrap();
        assert!(
            p8.copy_words(&stream, (&b, 0), (&overlap, 64), 16).is_err(),
            "b[0..16 words] = parent[256..320) overlaps overlap[64..80 words] = parent[256..320)"
        );
        assert!(
            p8.copy_words(&stream, (&b, 0), (&overlap, 0), 16).is_ok(),
            "b[0..16 words] = parent[256..320) is disjoint from overlap[0..16 words] = parent[0..64)"
        );
        stream.synchronize().unwrap();
        let data_a = vec![0xA5_u8; 200];
        let data_b = vec![0x5A_u8; 200];
        a.upload(&data_a).unwrap();
        b.upload(&data_b).unwrap();
        drop(parent);
        drop(overlap);
        let mut got_a = vec![0_u8; 200];
        let mut got_b = vec![0_u8; 200];
        a.download_on(&stream, &mut got_a).unwrap();
        b.download_on(&stream, &mut got_b).unwrap();
        assert_eq!(got_a, data_a);
        assert_eq!(got_b, data_b);
        drop(a);
        drop(b);
        assert_eq!(
            ctx.live_allocations(),
            (before_cnt, before_bytes),
            "parent allocation must free cleanly once last subslice drops"
        );

        // 2. DeviceArenaPlan + DeviceArena multi-slab packing + kernel execution.
        let mut plan = crate::inkling2::DeviceArenaPlan::new(1024);
        plan.reserve_elems::<f32>(100).unwrap(); // 400 -> aligned 512
        plan.reserve_elems::<f32>(100).unwrap(); // 400 -> aligned 512 (fits slab 0 = 1024)
        plan.reserve_elems::<f32>(64).unwrap(); // 256 -> slab 1 = 256
        let mut arena = plan.allocate(&ctx).unwrap();
        let (mid_cnt, mid_bytes) = ctx.live_allocations();
        assert_eq!(mid_cnt - before_cnt, 2, "expected exactly 2 arena slabs");
        assert_eq!(mid_bytes - before_bytes, 1280);

        let s0: DeviceSlice<f32> = arena.upload(&vec![1.5_f32; 100]).unwrap();
        let s1: DeviceSlice<f32> = arena.upload(&vec![-2.25_f32; 100]).unwrap();
        let s2: DeviceSlice<f32> = arena.upload(&vec![3.75_f32; 64]).unwrap();
        drop(arena);
        assert!(!s0.buffer().is_same(s1.buffer()));
        assert!(!s1.buffer().is_same(s2.buffer()));
        assert_eq!(s0.read_on(&stream).unwrap(), vec![1.5_f32; 100]);
        assert_eq!(s1.read_on(&stream).unwrap(), vec![-2.25_f32; 100]);
        assert_eq!(s2.read_on(&stream).unwrap(), vec![3.75_f32; 64]);
        drop(s0);
        drop(s1);
        drop(s2);
        assert_eq!(ctx.live_allocations(), (before_cnt, before_bytes));
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "end-to-end GPU test comparing fused FWHT+Q8_PTQ and fused SwiGLU+FWHT+Q8_PTQ across all 4 sign modes"
    )]
    fn cuda_fwht_mode_quant_ptq1_and_swiglu_match_two_stage_reference() {
        let Some((ctx, stream)) = cuda_ctx() else {
            return;
        };
        let tq1 = Tq1CudaKernels::load(&ctx).unwrap();
        let ptq1 = Ptq1CudaKernels::load(&ctx).unwrap();

        // 1. Verify fwht_1024_mode_quant_ptq1 across Identity, Explicit, ExplicitPost, and GDN_V_PERM.
        for &(k, batch, mode, gdn_perm) in &[
            (1024_usize, 1_usize, HadamardSignMode::Identity, false),
            (1024_usize, 9_usize, HadamardSignMode::Explicit, false),
            (2048_usize, 11_usize, HadamardSignMode::ExplicitPost, false),
            (6144_usize, 3_usize, HadamardSignMode::ExplicitPost, true),
        ] {
            let x: Vec<f32> = (0..batch * k)
                .map(|i| ((i as f32) * 0.017).sin() * 1.9 + ((i as f32) * 0.005).cos() * 0.4)
                .collect();
            let signs: Vec<f32> = (0..k)
                .map(|i| if (i * 19 + 5) % 5 < 2 { -1.0 } else { 1.0 })
                .collect();
            let q8_bytes = Ptq1CudaKernels::pack16_x_bytes(k / QK_PTQ1_0, batch);

            let d_x = DeviceSlice::upload(&ctx, &x).unwrap();
            let d_s = DeviceSlice::upload(&ctx, &signs).unwrap();
            let mut d_rot = DeviceSlice::<f32>::zeroed(&ctx, batch * k).unwrap();
            let mut d_q8_ref = DeviceSlice::<u8>::zeroed(&ctx, q8_bytes).unwrap();
            let mut d_q8_fused = DeviceSlice::<u8>::zeroed(&ctx, q8_bytes).unwrap();

            tq1.fwht_1024_mode(&stream, &d_x, &d_s, &mut d_rot, k, batch, mode, gdn_perm)
                .unwrap();
            ptq1.quantize_x_ptq1(&stream, &d_rot, &mut d_q8_ref, k, batch)
                .unwrap();
            tq1.fwht_1024_mode_quant_ptq1(
                &stream,
                &d_x,
                &d_s,
                &mut d_q8_fused,
                k,
                batch,
                mode,
                gdn_perm,
            )
            .unwrap();

            // Check end-to-end matmul parity against repacked TQ1_0 -> PTQ1_0_PACK16 weights!
            let rows = 32_usize;
            let nb_tq = k / QK_K;
            let mut raw_tq = vec![0_u8; rows * nb_tq * TQ1_0_BLOCK_BYTES];
            let mut seed = 0x517C_C1B7_2722_0A95_u64 ^ (k as u64);
            for b in &mut raw_tq {
                seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                *b = (seed >> 56) as u8;
            }
            // Use clean normal f16 scales (0x3800 = 0.5) so outputs stay well-conditioned.
            for r in 0..rows {
                for blk in 0..nb_tq {
                    let off = (r * nb_tq + blk) * TQ1_0_BLOCK_BYTES + 52;
                    raw_tq[off..off + 2].copy_from_slice(&0x3800_u16.to_le_bytes());
                }
            }
            let packed = crate::gdn::ptq1::repack_tq1_0_to_ptq1_pack16(&raw_tq, rows, k).unwrap();
            let d_w = DeviceSlice::upload(&ctx, &packed).unwrap();
            let mut d_y_ref = DeviceSlice::<f32>::zeroed(&ctx, batch * rows).unwrap();
            let mut d_y_fused = DeviceSlice::<f32>::zeroed(&ctx, batch * rows).unwrap();
            let mut d_split = DeviceSlice::<f32>::zeroed(&ctx, 4 * 128 * rows).unwrap();

            ptq1.ptq1_0_mma_pack16_auto_b(
                &stream,
                &d_w,
                &d_q8_ref,
                &mut d_y_ref,
                &mut d_split,
                rows,
                k,
                batch,
            )
            .unwrap();
            ptq1.ptq1_0_mma_pack16_auto_b(
                &stream,
                &d_w,
                &d_q8_fused,
                &mut d_y_fused,
                &mut d_split,
                rows,
                k,
                batch,
            )
            .unwrap();
            let y_ref = d_y_ref.read_on(&stream).unwrap();
            let y_fused = d_y_fused.read_on(&stream).unwrap();
            let max_diff = y_ref
                .iter()
                .zip(y_fused.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff < 1e-4,
                "fwht_mode_quant_ptq1 mismatch mode={mode:?} perm={gdn_perm} max_diff={max_diff}"
            );
        }

        // 2. Verify fwht_1024_mode_swiglu_quant_ptq1 against bonsai_swiglu + fwht_mode_quant_ptq1.
        let k = 2048_usize;
        let batch = 10_usize;
        let gate: Vec<f32> = (0..batch * k)
            .map(|i| ((i as f32) * 0.013).sin() * 2.1)
            .collect();
        let up: Vec<f32> = (0..batch * k)
            .map(|i| ((i as f32) * 0.019).cos() * 1.5)
            .collect();
        let signs: Vec<f32> = (0..k)
            .map(|i| if (i * 11 + 3) % 3 == 0 { -1.0 } else { 1.0 })
            .collect();
        let q8_bytes = Ptq1CudaKernels::pack16_x_bytes(k / QK_PTQ1_0, batch);
        let d_g = DeviceSlice::upload(&ctx, &gate).unwrap();
        let d_u = DeviceSlice::upload(&ctx, &up).unwrap();
        let d_s = DeviceSlice::upload(&ctx, &signs).unwrap();
        let mut d_mid = DeviceSlice::<f32>::zeroed(&ctx, batch * k).unwrap();
        let mut d_q8_ref = DeviceSlice::<u8>::zeroed(&ctx, q8_bytes).unwrap();
        let mut d_q8_fused = DeviceSlice::<u8>::zeroed(&ctx, q8_bytes).unwrap();

        ptq1.swiglu(&stream, &d_g, &d_u, &mut d_mid, batch * k)
            .unwrap();
        tq1.fwht_1024_mode_quant_ptq1(
            &stream,
            &d_mid,
            &d_s,
            &mut d_q8_ref,
            k,
            batch,
            HadamardSignMode::ExplicitPost,
            false,
        )
        .unwrap();
        tq1.fwht_1024_mode_swiglu_quant_ptq1(
            &stream,
            &d_g,
            &d_u,
            &d_s,
            &mut d_q8_fused,
            k,
            batch,
            HadamardSignMode::ExplicitPost,
        )
        .unwrap();
        let got_ref = d_q8_ref.read_on(&stream).unwrap();
        let got_fused = d_q8_fused.read_on(&stream).unwrap();
        assert_eq!(
            got_ref, got_fused,
            "swiglu+fwht+quant must be bit-identical"
        );
    }
}
