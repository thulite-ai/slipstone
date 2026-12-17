//! Safe, typed, length-checked CUDA launch wrappers for the `Ternary-Bonsai-2.5`
//! `PTQ1_0` + `FWHT_1024` + `Q4_0` PTX module ([`PTQ1_PTX`]).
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

use super::ptq1::{FWHT_BLOCK, PTQ1_0_BLOCK_BYTES, Q4_0_BLOCK_BYTES, QK_PTQ1_0, QK4_0};
use super::ptx_ptq1;
use crate::Refusal;
use crate::ffi::cuda::{
    ApprovedPtx, Arg, Context, Function, KernelParam, LaunchDims, Module, Stream,
};
use crate::inkling2::{DeviceSlice, EntrySpec, exact_len, parse_entries, shape};

use KernelParam::{F32, Pointer as P, U32};

/// Approved PTX module for `Ternary-Bonsai-2.5` (`PTQ1_0` + `FWHT_1024` + `Q4_0`).
pub const PTQ1_PTX: ApprovedPtx = ApprovedPtx::new("bonsai-ptq1-v1", ptx_ptq1::TEXT);

/// Bytes per `(block, token)` slot of the older `DP4A` kernels' activation buffer
/// (the values by weight byte, then the step).
pub const Q8_PTQ_SLOT_BYTES: usize = 160;

/// Tokens to a tile of a `PACK16` activation buffer: the columns of one tensor-core step.
pub const Q8_PTQ_TILE_TOKENS: usize = 8;

/// Bytes per `(block, tile)` of a `PACK16` activation buffer: four chunks of the 32
/// lanes' word pairs (1,024), the tile's eight steps (32), the rest to keep tiles on
/// whole cache lines. A warp reads a chunk of a tile as 256 bytes together; with a
/// slot a token it read 8 slots, 8 cache lines, and the 32-token kernel was bound by
/// that (`quantize_x_ptq1_f32` in the PTX has the layout).
pub const Q8_PTQ_TILE_BYTES: usize = 1152;

/// Bytes per `(block, token)` slot in a `Q8_Q4` activation buffer (`32 s8 + 4 B f32 dx`).
pub const Q8_Q4_SLOT_BYTES: usize = 36;

/// Every `.entry` of [`PTQ1_PTX`], in source order.
pub const PTQ1_ENTRIES: [EntrySpec; 35] = [
    EntrySpec {
        name: "fwht_1024_sign_f32",
        params: &[P, P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "ptq1_0_gemv_b_f32",
        params: &[P, P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "q4_0_gemv_b_f32",
        params: &[P, P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "bonsai_rmsnorm_f32",
        params: &[P, P, P, U32, F32],
    },
    EntrySpec {
        name: "bonsai_swiglu_f32",
        params: &[P, P, P, U32],
    },
    EntrySpec {
        name: "bonsai_add_f32",
        params: &[P, P, U32],
    },
    EntrySpec {
        name: "ptq1_0_gemm_b16_f32",
        params: &[P, P, P, U32, U32],
    },
    EntrySpec {
        name: "quantize_x_ptq1_f32",
        params: &[P, P, U32, U32],
    },
    EntrySpec {
        name: "ptq1_0_dp4a_gemv_f32",
        params: &[P, P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "ptq1_0_dp4a_gemm_b16_f32",
        params: &[P, P, P, U32, U32],
    },
    EntrySpec {
        name: "ptq1_0_mma_pack16_n8_f32",
        params: &[P, P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "ptq1_0_mma_pack16_n32_f32",
        params: &[P, P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "bonsai_splitk_reduce_f32",
        params: &[P, P, U32, U32],
    },
    EntrySpec {
        name: "fwht_1024_quant_ptq1_f32",
        params: &[P, P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "bonsai_add_rmsnorm_f32",
        params: &[P, P, P, P, U32, F32],
    },
    EntrySpec {
        name: "ptq1_0_mma_pack16_swiglu_n8_f32",
        params: &[P, P, P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "quantize_x_q4_f32",
        params: &[P, P, U32, U32],
    },
    EntrySpec {
        name: "q4_0_mma_pack16_n8_f32",
        params: &[P, P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "bonsai_read_xor_u32",
        params: &[P, P, U32],
    },
    EntrySpec {
        name: "ptq1_0_mma_pack16_n64_f32",
        params: &[P, P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "ptq1_0_mma_pack16_n128_f32",
        params: &[P, P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "fwht_1024_swiglu_quant_ptq1_f32",
        params: &[P, P, P, P, U32, U32],
    },
    EntrySpec {
        name: "bonsai_splitk_add_rmsnorm_f32",
        params: &[P, P, P, P, U32, F32, U32, U32],
    },
    EntrySpec {
        name: "bonsai_splitk_add_rmsnorm_5120_f32",
        params: &[P, P, P, P, U32, F32, U32, U32],
    },
    EntrySpec {
        name: "fwht_1024_gdn_norm_gate_quant_ptq1_f32",
        params: &[P, P, P, P, P, U32, F32, U32, U32],
    },
    EntrySpec {
        name: "fwht_1024_gqa_combine_gate_quant_ptq1_f32",
        params: &[P, P, P, P, P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "bonsai_splitk_add_rmsnorm_fwht_reg_f32",
        params: &[P, P, P, P, P, P, F32, U32, U32, U32],
    },
    EntrySpec {
        name: "bonsai_splitk_add_rmsnorm_fwht_low_f32",
        params: &[P, P, P, P, P, P, F32, U32, U32, U32],
    },
    EntrySpec {
        name: "q4_0_mma_pack16_swiglu_n8_f32",
        params: &[P, P, P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "ptq1_0_mma_pack16_n128_ovl",
        params: &[P, P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "bonsai_splitk_add_rmsnorm_fwht_g5_f32",
        params: &[P, P, P, P, P, P, P, F32, U32, U32, U32],
    },
    EntrySpec {
        name: "bonsai_splitk_rmsnorm_quant_q4_f32",
        params: &[P, P, P, P, F32, U32, U32, U32],
    },
    EntrySpec {
        name: "q4_0_mma_pack16_swiglu_q4_n8_f32",
        params: &[P, P, P, P, U32, U32],
    },
    EntrySpec {
        name: "lora_project_a_f32",
        params: &[P, P, P, U32, U32, U32, F32],
    },
    EntrySpec {
        name: "lora_project_b_add_f32",
        params: &[P, P, P, U32, U32, U32],
    },
];

const FWHT_1024: usize = 0;
const PTQ1_GEMV: usize = 1;
const Q4_GEMV: usize = 2;
const RMSNORM: usize = 3;
const SWIGLU: usize = 4;
const ADD: usize = 5;
const PTQ1_GEMM_B16: usize = 6;
const QUANTIZE_X_PTQ1: usize = 7;
const PTQ1_DP4A_GEMV: usize = 8;
const PTQ1_DP4A_GEMM_B16: usize = 9;
const PTQ1_MMA_PACK16_N8: usize = 10;
const PTQ1_MMA_PACK16_N32: usize = 11;
const SPLITK_REDUCE: usize = 12;
const FWHT_1024_QUANT: usize = 13;
const ADD_RMSNORM: usize = 14;
const PTQ1_MMA_SWIGLU_N8: usize = 15;
const QUANTIZE_X_Q4: usize = 16;
const Q4_MMA_PACK16_N8: usize = 17;
const READ_XOR: usize = 18;
const PTQ1_MMA_PACK16_N64: usize = 19;
const PTQ1_MMA_PACK16_N128: usize = 20;
const FWHT_1024_SWIGLU_QUANT: usize = 21;
const SPLITK_ADD_RMSNORM: usize = 22;
const SPLITK_ADD_RMSNORM_5120: usize = 23;
const FWHT_GDN_NORM_GATE_QUANT: usize = 24;
const FWHT_GQA_COMBINE_GATE_QUANT: usize = 25;
const SPLITK_ADD_RMSNORM_FWHT_REG: usize = 26;
const SPLITK_ADD_RMSNORM_FWHT_LOW: usize = 27;
const Q4_MMA_SWIGLU_N8: usize = 28;
const PTQ1_MMA_PACK16_N128_OVL: usize = 29;
const SPLITK_ADD_RMSNORM_FWHT_G5: usize = 30;
const SPLITK_RMSNORM_QUANT_Q4: usize = 31;
const Q4_MMA_SWIGLU_Q4_N8: usize = 32;
const LORA_PROJECT_A: usize = 33;
const LORA_PROJECT_B_ADD: usize = 34;

/// Threads in a CTA of [`Ptq1CudaKernels::read_xor`], each storing one word.
pub const READ_XOR_THREADS: usize = 128;

fn u32_of(v: usize) -> Result<u32, Refusal> {
    u32::try_from(v).map_err(|_| Refusal::Size)
}

/// Direction & permutation mode for [`Ptq1CudaKernels::fwht_1024`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HadamardMode {
    /// Forward transform: multiply by `signs`, then apply normalized `FWHT_1024`.
    Forward = 0,
    /// Inverse transform (for `token_embd.weight`): apply `FWHT_1024`, then multiply by `signs`.
    Inverse = 1,
    /// Forward transform with `gdn_v_grouped` gather (`[3, 16, 128] -> [16, 3, 128]`, width `6144`).
    ForwardGdnPerm = 2,
}

/// Loaded CUDA module holding all six `PTQ1_0` / `FWHT_1024` / `Q4_0` kernels.
#[derive(Debug)]
pub struct Ptq1CudaKernels {
    module: Module,
    f: Vec<Function>,
}

impl Ptq1CudaKernels {
    /// Validate [`PTQ1_PTX`] against [`PTQ1_ENTRIES`], JIT-compile it, and bind every entry.
    pub fn load(ctx: &Context) -> Result<Self, Refusal> {
        let declared = parse_entries(PTQ1_PTX.text())?;
        let expected: Vec<(String, Vec<KernelParam>)> = PTQ1_ENTRIES
            .iter()
            .map(|e| (e.name.to_owned(), e.params.to_vec()))
            .collect();
        if declared != expected {
            return Err(shape(
                "ptq1_ptx",
                "the .entry lists differ from PTQ1_ENTRIES",
            ));
        }
        let module = ctx.load_approved(&PTQ1_PTX)?;
        let f = PTQ1_ENTRIES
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

    /// Lab: the registers a thread of each entry holds, as the driver's JIT built it.
    /// How many CTAs an SM can hold at once follows from it.
    ///
    /// # Errors
    ///
    /// [`Refusal`] when the driver refuses the query.
    pub fn registers(&self) -> Result<Vec<(&'static str, i32)>, Refusal> {
        self.f
            .iter()
            .map(|f| Ok((f.name(), f.registers()?)))
            .collect()
    }

    /// Lab probe of what the device can read: `ctas` CTAs each XOR their own
    /// `words` u32 words of `src` (a multiple of 512) and store one word a thread
    /// in `out` (`ctas * READ_XOR_THREADS` words). Thread `t` of CTA `c` gets the
    /// XOR of the words `c * words + t + 128 * i`.
    ///
    /// # Errors
    ///
    /// [`Refusal`] when `words` is no multiple of 512, a buffer is too small, or
    /// the launch fails.
    pub fn read_xor(
        &self,
        stream: &Stream,
        src: &DeviceSlice<u8>,
        out: &mut DeviceSlice<u32>,
        ctas: usize,
        words: usize,
    ) -> Result<(), Refusal> {
        if ctas == 0 || words == 0 || !words.is_multiple_of(512) {
            return Err(shape(
                "read_xor",
                "words must be a positive multiple of 512 and ctas > 0",
            ));
        }
        if src.len() < ctas * words * 4 || out.len() < ctas * READ_XOR_THREADS {
            return Err(shape("read_xor", "src or out too small"));
        }
        let dims = LaunchDims {
            grid: [u32_of(ctas)?, 1, 1],
            block: [128, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            READ_XOR,
            stream,
            dims,
            &[src.arg(), out.arg(), Arg::U32(u32_of(words)?)],
        )
    }

    /// Launch normalized Sylvester `FWHT_1024` + explicit signs (+ optional GDN perm).
    pub fn fwht_1024(
        &self,
        stream: &Stream,
        x: &DeviceSlice<f32>,
        signs: &DeviceSlice<f32>,
        out: &mut DeviceSlice<f32>,
        k: usize,
        batch: usize,
        mode: HadamardMode,
    ) -> Result<(), Refusal> {
        if k == 0 || !k.is_multiple_of(FWHT_BLOCK) || batch == 0 {
            return Err(shape(
                "fwht_1024",
                "k must be a positive multiple of 1024 and batch > 0",
            ));
        }
        if mode == HadamardMode::ForwardGdnPerm && k != 6144 {
            return Err(shape("fwht_1024", "ForwardGdnPerm requires k == 6144"));
        }
        if x.len() < batch * k || out.len() < batch * k {
            return Err(shape("fwht_1024", "x or out too small for batch * k"));
        }
        exact_len("fwht_1024", "signs", Some(k), signs.len())?;
        let chunks = k / FWHT_BLOCK;
        let dims = LaunchDims {
            grid: [u32_of(chunks)?, u32_of(batch)?, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            FWHT_1024,
            stream,
            dims,
            &[
                x.arg(),
                signs.arg(),
                out.arg(),
                Arg::U32(u32_of(k)?),
                Arg::U32(u32_of(batch)?),
                Arg::U32(mode as u32),
            ],
        )
    }

    /// Launch warp-parallel `PTQ1_0` ternary GEMV/GEMM for `batch in 1..=4` or `batch == 16`.
    pub fn ptq1_0_gemv_b(
        &self,
        stream: &Stream,
        w: &DeviceSlice<u8>,
        x: &DeviceSlice<f32>,
        y: &mut DeviceSlice<f32>,
        rows: usize,
        k: usize,
        batch: usize,
    ) -> Result<(), Refusal> {
        if rows == 0
            || k == 0
            || !k.is_multiple_of(QK_PTQ1_0)
            || !((1..=4).contains(&batch) || batch == 16)
        {
            return Err(shape(
                "ptq1_0_gemv_b",
                "invalid rows, k, or batch (must be 1..=4 or 16)",
            ));
        }
        let row_bytes = (k / QK_PTQ1_0) * PTQ1_0_BLOCK_BYTES;
        exact_len("ptq1_0_gemv_b", "w", Some(rows * row_bytes), w.len())?;
        if x.len() < batch * k || y.len() < batch * rows {
            return Err(shape("ptq1_0_gemv_b", "x or y too small for batch"));
        }
        let dims = LaunchDims::linear(u32_of(rows.div_ceil(8))?, 256);
        if batch == 16 {
            return self.go(
                PTQ1_GEMM_B16,
                stream,
                dims,
                &[
                    w.arg(),
                    x.arg(),
                    y.arg(),
                    Arg::U32(u32_of(rows)?),
                    Arg::U32(u32_of(k)?),
                ],
            );
        }
        self.go(
            PTQ1_GEMV,
            stream,
            dims,
            &[
                w.arg(),
                x.arg(),
                y.arg(),
                Arg::U32(u32_of(rows)?),
                Arg::U32(u32_of(k)?),
                Arg::U32(u32_of(batch)?),
            ],
        )
    }

    /// Quantize `f32` activations `[batch, k]` into lane-packed `Q8_PTQ` `[k/128, batch, 160 B]`.
    pub fn quantize_x_ptq1(
        &self,
        stream: &Stream,
        x: &DeviceSlice<f32>,
        out_q8: &mut DeviceSlice<u8>,
        k: usize,
        batch: usize,
    ) -> Result<(), Refusal> {
        if k == 0 || !k.is_multiple_of(QK_PTQ1_0) || batch == 0 {
            return Err(shape(
                "quantize_x_ptq1",
                "k must be multiple of 128 and batch > 0",
            ));
        }
        let nb = k / QK_PTQ1_0;
        let need_bytes = Self::pack16_x_bytes(nb, batch);
        if x.len() < batch * k || out_q8.len() < need_bytes {
            return Err(shape("quantize_x_ptq1", "x or out_q8 too small"));
        }
        let dims = LaunchDims {
            grid: [u32_of(nb)?, u32_of(batch)?, 1],
            block: [128, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            QUANTIZE_X_PTQ1,
            stream,
            dims,
            &[
                x.arg(),
                out_q8.arg(),
                Arg::U32(u32_of(k)?),
                Arg::U32(u32_of(batch)?),
            ],
        )
    }

    /// Launch `dp4a.s32.s32` INT8-activation `PTQ1_0` GEMV/GEMM (4 rows/warp, arbitrary `batch >= 1`).
    pub fn ptq1_0_dp4a_gemv_b(
        &self,
        stream: &Stream,
        w: &DeviceSlice<u8>,
        x_q8: &DeviceSlice<u8>,
        y: &mut DeviceSlice<f32>,
        rows: usize,
        k: usize,
        batch: usize,
    ) -> Result<(), Refusal> {
        if rows == 0 || k == 0 || !k.is_multiple_of(QK_PTQ1_0) || batch == 0 {
            return Err(shape("ptq1_0_dp4a_gemv_b", "invalid rows, k, or batch"));
        }
        let nb = k / QK_PTQ1_0;
        let row_bytes = nb * PTQ1_0_BLOCK_BYTES;
        exact_len("ptq1_0_dp4a_gemv_b", "w", Some(rows * row_bytes), w.len())?;
        if x_q8.len() < nb * batch * Q8_PTQ_SLOT_BYTES || y.len() < batch * rows {
            return Err(shape("ptq1_0_dp4a_gemv_b", "x_q8 or y too small for batch"));
        }
        let dims = LaunchDims {
            grid: [u32_of(rows.div_ceil(32))?, u32_of(batch.div_ceil(4))?, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        let _ = PTQ1_DP4A_GEMM_B16;
        self.go(
            PTQ1_DP4A_GEMV,
            stream,
            dims,
            &[
                w.arg(),
                x_q8.arg(),
                y.arg(),
                Arg::U32(u32_of(rows)?),
                Arg::U32(u32_of(k)?),
                Arg::U32(u32_of(batch)?),
            ],
        )
    }

    /// Launch coalesced `PACK16` Tensor Core `mma.sync.aligned.m16n8k32` `PTQ1_0` GEMV/GEMM.
    /// Uses `n8` (`43` regs) for `batch <= 8` and `n32` (`32` tokens per weight load!) for `batch > 8`.
    pub fn ptq1_0_mma_pack16_b(
        &self,
        stream: &Stream,
        w_pack16: &DeviceSlice<u8>,
        x_q8: &DeviceSlice<u8>,
        y: &mut DeviceSlice<f32>,
        rows: usize,
        k: usize,
        batch: usize,
    ) -> Result<(), Refusal> {
        if rows == 0
            || !rows.is_multiple_of(16)
            || k == 0
            || !k.is_multiple_of(QK_PTQ1_0)
            || batch == 0
        {
            return Err(shape(
                "ptq1_0_mma_pack16_b",
                "requires rows % 16 == 0, k % 128 == 0, batch > 0",
            ));
        }
        let nb = k / QK_PTQ1_0;
        let row_bytes = nb * PTQ1_0_BLOCK_BYTES;
        exact_len(
            "ptq1_0_mma_pack16_b",
            "w_pack16",
            Some(rows * row_bytes),
            w_pack16.len(),
        )?;
        if x_q8.len() < Self::pack16_x_bytes(nb, batch) || y.len() < batch * rows {
            return Err(shape(
                "ptq1_0_mma_pack16_b",
                "x_q8 or y too small for batch",
            ));
        }
        if !Self::pack16_offsets_fit(w_pack16.len(), Self::pack16_x_bytes(nb, batch)) {
            return Err(shape(
                "ptq1_0_mma_pack16_b",
                "weights or x_q8 past the kernel's 32-bit offsets",
            ));
        }
        let (entry, n_tile) = Self::pack16_mma_shape(rows, batch);
        let dims = LaunchDims {
            grid: if entry == PTQ1_MMA_PACK16_N8 {
                [
                    u32_of(rows.div_ceil(64))?,
                    u32_of(batch.div_ceil(n_tile))?,
                    1,
                ]
            } else {
                [
                    u32_of(batch.div_ceil(n_tile))?,
                    u32_of(rows.div_ceil(64))?,
                    1,
                ]
            },
            block: [128, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            entry,
            stream,
            dims,
            &[
                w_pack16.arg(),
                x_q8.arg(),
                y.arg(),
                Arg::U32(u32_of(rows)?),
                Arg::U32(u32_of(k)?),
                Arg::U32(u32_of(batch)?),
            ],
        )
    }

    /// Kernel index and token tile width for a `PACK16` Tensor Core MMA launch.
    /// Decode (`<= 8`) uses `n8`, small prefill (`9..=32`) uses `n32`, medium prefill
    /// (`33..=64`) uses `n64`, single-tile wide prefill (`65..=128`) uses `n128_ovl`
    /// (interleaved SWAR unpack inside tile-pair 0..1 MMAs), and multi-tile wide prefill
    /// (`> 128`) uses `n128_ovl` for tall projections (`rows >= 6144`, where `sk = 1`
    /// benefits from longer K-loop latency hiding) and `n128` for shorter split-K shapes.
    /// All five compute identical bits for the same split-K factor.
    const fn pack16_mma_shape(rows: usize, batch: usize) -> (usize, usize) {
        if batch <= 8 {
            (PTQ1_MMA_PACK16_N8, 8)
        } else if batch <= 32 {
            (PTQ1_MMA_PACK16_N32, 32)
        } else if batch <= 64 {
            (PTQ1_MMA_PACK16_N64, 64)
        } else if batch <= 128 || rows >= 6144 {
            (PTQ1_MMA_PACK16_N128_OVL, 128)
        } else {
            (PTQ1_MMA_PACK16_N128, 128)
        }
    }

    /// Bytes of a `PACK16` activation buffer for `nb` blocks of `batch` tokens.
    #[must_use]
    pub const fn pack16_x_bytes(nb: usize, batch: usize) -> usize {
        nb * batch.div_ceil(Q8_PTQ_TILE_TOKENS) * Q8_PTQ_TILE_BYTES
    }

    /// Whether a launch lies within the `PACK16` decode kernel's reach: it addresses the
    /// weights and `x_q8` by 32-bit offsets from their starts (fewer registers a thread
    /// than pointers, and so more CTAs an SM takes at once).
    #[must_use]
    pub const fn pack16_offsets_fit(w_bytes: usize, x_bytes: usize) -> bool {
        w_bytes as u64 <= u32::MAX as u64 && x_bytes as u64 <= u32::MAX as u64
    }

    /// Optimal deterministic split-K factor (depends ONLY on `(rows, k)` so `B=1` and `B=4`
    /// accumulate in identical FP32 order for 100% bit-exact MTP parity!).
    #[must_use]
    pub const fn pack16_split_k(rows: usize, k: usize) -> usize {
        let nb = k / QK_PTQ1_0;
        let sk = if rows <= 1024 {
            8
        } else if rows <= 5120 {
            if nb >= 96 { 8 } else { 6 }
        } else if rows <= 10240 {
            4
        } else if rows <= 12288 {
            2
        } else {
            1
        };
        if nb < sk { 1 } else { sk }
    }

    /// Batch-aware split-K factor for [`Self::ptq1_0_mma_pack16_auto_b`]. Keeps `batch <= 64`
    /// identical to [`Self::pack16_split_k`] (100% bit-exact decode & MTP verify parity!) and
    /// trims excess split-K + `bonsai_splitk_reduce_f32` overhead on wide prefill batches
    /// (`65..=128` and `> 128`, where 2 token tiles already saturate the RTX 5070 Ti SMs).
    #[must_use]
    pub const fn pack16_split_k_for_batch(rows: usize, k: usize, batch: usize) -> usize {
        if batch <= 64 {
            return Self::pack16_split_k(rows, k);
        }
        let nb = k / QK_PTQ1_0;
        // 4 CTAs/SM on 70 SMs = 280 CTAs/wave: `sk = 3` at B=256 (`2*80*3 = 480` CTAs = 1.71 waves)
        // and `sk = 6` at B=128 (`1*80*6 = 480` CTAs = 1.71 waves) avoid the 320-CTA (1.14-wave)
        // tail cliff while staying within the existing `4 * 128 * 10240` split_buf (`15 <= 20 MiB`).
        let sk = if batch > 128 {
            if rows <= 1024 {
                4
            } else if rows <= 5120 {
                3
            } else {
                1
            }
        } else if rows <= 1024 {
            8
        } else if rows <= 5120 {
            6
        } else if rows <= 6144 {
            4
        } else if rows <= 10240 {
            2
        } else {
            1
        };
        if nb < sk { 1 } else { sk }
    }

    /// Launch raw coalesced `PACK16` Split-K Tensor Core MMA into `split_buf` (`sk * batch * rows`
    /// `f32` partials) without running the standalone reduction kernel, so fused consumers
    /// (`gdn_splitk_conv_silu_batch`, `fwht_1024_gdn_norm_gate_quant_ptq1_sk`,
    /// `splitk_add_rmsnorm*`) can reduce `split_buf` directly on the fly.
    pub fn ptq1_0_mma_pack16_splitk_raw(
        &self,
        stream: &Stream,
        w_pack16: &DeviceSlice<u8>,
        x_q8: &DeviceSlice<u8>,
        split_buf: &mut DeviceSlice<f32>,
        rows: usize,
        k: usize,
        batch: usize,
        sk: usize,
    ) -> Result<(), Refusal> {
        if rows == 0
            || !rows.is_multiple_of(16)
            || k == 0
            || !k.is_multiple_of(QK_PTQ1_0)
            || batch == 0
            || sk == 0
        {
            return Err(shape(
                "ptq1_0_mma_pack16_auto_b",
                "invalid rows, k, batch, or sk",
            ));
        }
        let nb = k / QK_PTQ1_0;
        let row_bytes = nb * PTQ1_0_BLOCK_BYTES;
        exact_len(
            "ptq1_0_mma_pack16_auto_b",
            "w_pack16",
            Some(rows * row_bytes),
            w_pack16.len(),
        )?;
        let n_out = batch.checked_mul(rows).ok_or(Refusal::Size)?;
        if x_q8.len() < Self::pack16_x_bytes(nb, batch)
            || split_buf.len() < sk.checked_mul(n_out).ok_or(Refusal::Size)?
        {
            return Err(shape(
                "ptq1_0_mma_pack16_auto_b",
                "x_q8 or split_buf too small",
            ));
        }
        if !Self::pack16_offsets_fit(w_pack16.len(), Self::pack16_x_bytes(nb, batch)) {
            return Err(shape(
                "ptq1_0_mma_pack16_auto_b",
                "weights or x_q8 past the kernel's 32-bit offsets",
            ));
        }
        let (entry, n_tile) = Self::pack16_mma_shape(rows, batch);
        // The wide prefill kernels take token tiles on x and row groups on y.
        let (row_groups, tiles) = (u32_of(rows.div_ceil(64))?, u32_of(batch.div_ceil(n_tile))?);
        let dims = LaunchDims {
            grid: if entry == PTQ1_MMA_PACK16_N8 {
                [row_groups, tiles, u32_of(sk)?]
            } else {
                [tiles, row_groups, u32_of(sk)?]
            },
            block: [128, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            entry,
            stream,
            dims,
            &[
                w_pack16.arg(),
                x_q8.arg(),
                split_buf.arg(),
                Arg::U32(u32_of(rows)?),
                Arg::U32(u32_of(k)?),
                Arg::U32(u32_of(batch)?),
            ],
        )
    }

    fn launch_splitk_reduce(
        &self,
        stream: &Stream,
        part: &DeviceSlice<f32>,
        out: &mut DeviceSlice<f32>,
        n_out: usize,
        sk: usize,
    ) -> Result<(), Refusal> {
        if n_out == 0 || !n_out.is_multiple_of(4) || sk == 0 {
            return Err(shape(
                "bonsai_splitk_reduce",
                "n_out must be a positive multiple of 4 and sk > 0",
            ));
        }
        let n_v4 = n_out / 4;
        let bx: usize = if n_v4 <= 4096 { 128 } else { 256 };
        let rdims = LaunchDims::linear(u32_of(n_v4.div_ceil(bx))?, u32_of(bx)?);
        self.go(
            SPLITK_REDUCE,
            stream,
            rdims,
            &[
                part.arg(),
                out.arg(),
                Arg::U32(u32_of(n_out)?),
                Arg::U32(u32_of(sk)?),
            ],
        )
    }

    /// Launch coalesced `PACK16` Tensor Core MMA with automatic deterministic Split-K to
    /// saturate all RTX 5070 Ti SMs on small-row matrices (`attn_k/v`, `ssm_out`, `ffn_down`).
    pub fn ptq1_0_mma_pack16_auto_b(
        &self,
        stream: &Stream,
        w_pack16: &DeviceSlice<u8>,
        x_q8: &DeviceSlice<u8>,
        y: &mut DeviceSlice<f32>,
        split_buf: &mut DeviceSlice<f32>,
        rows: usize,
        k: usize,
        batch: usize,
    ) -> Result<(), Refusal> {
        let sk = Self::pack16_split_k_for_batch(rows, k, batch);
        if sk <= 1 {
            return self.ptq1_0_mma_pack16_b(stream, w_pack16, x_q8, y, rows, k, batch);
        }
        let n_out = batch.checked_mul(rows).ok_or(Refusal::Size)?;
        if y.len() < n_out {
            return Err(shape("ptq1_0_mma_pack16_auto_b", "y too small"));
        }
        self.ptq1_0_mma_pack16_splitk_raw(stream, w_pack16, x_q8, split_buf, rows, k, batch, sk)?;
        self.launch_splitk_reduce(stream, split_buf, y, n_out, sk)
    }

    /// Launch coalesced `PACK16` Tensor Core MMA followed by fused residual add + `RMSNorm`.
    /// When `sk > 1` and CTA parallelism favors fusion (`batch >= 16 || (batch >= 8 && sk <= 4)`),
    /// skips `bonsai_splitk_reduce_f32` and `proj_out` completely by reducing `split_buf` inside
    /// [`Self::splitk_add_rmsnorm`] (bit-for-bit identical!).
    pub fn ptq1_0_mma_pack16_add_rmsnorm_b(
        &self,
        stream: &Stream,
        w_pack16: &DeviceSlice<u8>,
        x_q8: &DeviceSlice<u8>,
        proj_out: &mut DeviceSlice<f32>,
        split_buf: &mut DeviceSlice<f32>,
        h: &mut DeviceSlice<f32>,
        norm_w: &DeviceSlice<f32>,
        norm_out: &mut DeviceSlice<f32>,
        rows: usize,
        k: usize,
        eps: f32,
        batch: usize,
    ) -> Result<(), Refusal> {
        let sk = Self::pack16_split_k_for_batch(rows, k, batch);
        if sk > 1 && (batch >= 16 || (batch >= 8 && sk <= 4)) {
            self.ptq1_0_mma_pack16_splitk_raw(
                stream, w_pack16, x_q8, split_buf, rows, k, batch, sk,
            )?;
            self.splitk_add_rmsnorm(stream, h, split_buf, norm_w, norm_out, rows, eps, batch, sk)
        } else {
            self.ptq1_0_mma_pack16_auto_b(
                stream, w_pack16, x_q8, proj_out, split_buf, rows, k, batch,
            )?;
            self.add_rmsnorm(stream, h, proj_out, norm_w, norm_out, rows, eps, batch)
        }
    }

    /// Launch coalesced `PACK16` Tensor Core MMA followed by fused Split-K reduce +
    /// residual add + `RMSNorm` + optional `norm_out` store + `FWHT_1024 (Forward)` +
    /// `Q8_PTQ` quantization (`rows == 5120`), reading `x_q8` during the MMA and
    /// overwriting `x_q8` in place on the same CUDA stream.
    ///
    /// - For decode/verify batches (`batch <= 8`), dispatches the 5-CTA cooperative
    ///   `bonsai_splitk_add_rmsnorm_fwht_g5_f32` kernel (`<= 40` resident CTAs, monotone
    ///   zero-reset `g5_sync` buffer, 100% CUDA-Graph safe and `B=1` vs `B=8` bit-exact),
    ///   collapsing `splitk_reduce + add_rmsnorm + fwht_1024_quant_ptq1` into ONE launch
    ///   and skipping `norm_out` DRAM writes when `write_norm == false`.
    /// - For prefill batches (`batch >= 16`), dispatches the single-CTA-per-token fused
    ///   `REG`/`LOW` kernel.
    /// - For intermediate batches (`9..=15`), falls back to the 3-kernel chain.
    pub fn ptq1_0_mma_pack16_add_rmsnorm_fwht_b(
        &self,
        stream: &Stream,
        w_pack16: &DeviceSlice<u8>,
        x_q8: &mut DeviceSlice<u8>,
        proj_out: &mut DeviceSlice<f32>,
        split_buf: &mut DeviceSlice<f32>,
        h: &mut DeviceSlice<f32>,
        norm_w: &DeviceSlice<f32>,
        norm_out: &mut DeviceSlice<f32>,
        signs: &DeviceSlice<f32>,
        g5_sync: &mut DeviceSlice<u32>,
        rows: usize,
        k: usize,
        eps: f32,
        batch: usize,
        write_norm: bool,
    ) -> Result<(), Refusal> {
        let sk = Self::pack16_split_k_for_batch(rows, k, batch);
        if batch <= 8 && rows == 5120 {
            if sk > 1 {
                self.ptq1_0_mma_pack16_splitk_raw(
                    stream, w_pack16, x_q8, split_buf, rows, k, batch, sk,
                )?;
                return self.splitk_add_rmsnorm_fwht_g5(
                    stream, h, split_buf, norm_w, norm_out, signs, x_q8, g5_sync, rows, eps, batch,
                    sk, write_norm,
                );
            }
            self.ptq1_0_mma_pack16_b(stream, w_pack16, x_q8, proj_out, rows, k, batch)?;
            return self.splitk_add_rmsnorm_fwht_g5(
                stream, h, proj_out, norm_w, norm_out, signs, x_q8, g5_sync, rows, eps, batch, 1,
                write_norm,
            );
        }
        if batch < 16 {
            self.ptq1_0_mma_pack16_add_rmsnorm_b(
                stream, w_pack16, x_q8, proj_out, split_buf, h, norm_w, norm_out, rows, k, eps,
                batch,
            )?;
            return self.fwht_1024_quant_ptq1(
                stream,
                norm_out,
                signs,
                x_q8,
                rows,
                batch,
                HadamardMode::Forward,
            );
        }
        if sk > 1 {
            self.ptq1_0_mma_pack16_splitk_raw(
                stream, w_pack16, x_q8, split_buf, rows, k, batch, sk,
            )?;
            self.splitk_add_rmsnorm_fwht_quant_ptq1(
                stream, h, split_buf, norm_w, norm_out, signs, x_q8, rows, eps, batch, sk,
                write_norm,
            )
        } else {
            self.ptq1_0_mma_pack16_b(stream, w_pack16, x_q8, proj_out, rows, k, batch)?;
            self.splitk_add_rmsnorm_fwht_quant_ptq1(
                stream, h, proj_out, norm_w, norm_out, signs, x_q8, rows, eps, batch, 1, write_norm,
            )
        }
    }

    /// Launch warp-parallel `Q4_0` GEMV for arbitrary `batch >= 1` tokens (MTP `blk.64`).
    pub fn q4_0_gemv_b(
        &self,
        stream: &Stream,
        w: &DeviceSlice<u8>,
        x: &DeviceSlice<f32>,
        y: &mut DeviceSlice<f32>,
        rows: usize,
        k: usize,
        batch: usize,
    ) -> Result<(), Refusal> {
        if rows == 0 || k == 0 || !k.is_multiple_of(QK4_0 * 2) || batch == 0 {
            return Err(shape(
                "q4_0_gemv_b",
                "invalid rows, k (multiple of 64), or batch",
            ));
        }
        let row_bytes = (k / QK4_0) * Q4_0_BLOCK_BYTES;
        exact_len("q4_0_gemv_b", "w", Some(rows * row_bytes), w.len())?;
        if x.len() < batch * k || y.len() < batch * rows {
            return Err(shape("q4_0_gemv_b", "x or y too small for batch"));
        }
        let dims = LaunchDims {
            grid: [u32_of(rows.div_ceil(8))?, u32_of(batch.div_ceil(4))?, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            Q4_GEMV,
            stream,
            dims,
            &[
                w.arg(),
                x.arg(),
                y.arg(),
                Arg::U32(u32_of(rows)?),
                Arg::U32(u32_of(k)?),
                Arg::U32(u32_of(batch)?),
            ],
        )
    }

    /// Launch batched RMSNorm over `batch` rows of width `dim`.
    pub fn rmsnorm(
        &self,
        stream: &Stream,
        x: &DeviceSlice<f32>,
        w: &DeviceSlice<f32>,
        out: &mut DeviceSlice<f32>,
        dim: usize,
        eps: f32,
        batch: usize,
    ) -> Result<(), Refusal> {
        if dim == 0 || batch == 0 {
            return Err(shape("bonsai_rmsnorm", "dim and batch must be positive"));
        }
        if x.len() < batch * dim || out.len() < batch * dim {
            return Err(shape(
                "bonsai_rmsnorm",
                "x or out too small for batch * dim",
            ));
        }
        exact_len("bonsai_rmsnorm", "w", Some(dim), w.len())?;
        let dims = LaunchDims::linear(u32_of(batch)?, 256);
        self.go(
            RMSNORM,
            stream,
            dims,
            &[
                x.arg(),
                w.arg(),
                out.arg(),
                Arg::U32(u32_of(dim)?),
                Arg::F32(eps),
            ],
        )
    }

    /// Launch fused SwiGLU over the first `n` elements: `out[i] = silu(gate[i]) * up[i]`.
    pub fn swiglu(
        &self,
        stream: &Stream,
        gate: &DeviceSlice<f32>,
        up: &DeviceSlice<f32>,
        out: &mut DeviceSlice<f32>,
        n: usize,
    ) -> Result<(), Refusal> {
        if n == 0 || gate.len() < n || up.len() < n || out.len() < n {
            return Err(shape("bonsai_swiglu", "invalid n or buffer too small"));
        }
        let dims = LaunchDims::linear(u32_of(n.div_ceil(256))?, 256);
        self.go(
            SWIGLU,
            stream,
            dims,
            &[gate.arg(), up.arg(), out.arg(), Arg::U32(u32_of(n)?)],
        )
    }

    /// Launch in-place residual add over the first `n` elements: `y[i] += x[i]`.
    pub fn add_inplace(
        &self,
        stream: &Stream,
        y: &mut DeviceSlice<f32>,
        x: &DeviceSlice<f32>,
        n: usize,
    ) -> Result<(), Refusal> {
        if n == 0 || y.len() < n || x.len() < n {
            return Err(shape("bonsai_add", "invalid n or buffer too small"));
        }
        let dims = LaunchDims::linear(u32_of(n.div_ceil(256))?, 256);
        self.go(ADD, stream, dims, &[y.arg(), x.arg(), Arg::U32(u32_of(n)?)])
    }

    /// Fused `FWHT_1024 + Q8_PTQ` quantization directly from shared memory (`Forward` or
    /// `ForwardGdnPerm`). Eliminates all intermediate `rot_*` global writes/reads.
    pub fn fwht_1024_quant_ptq1(
        &self,
        stream: &Stream,
        x: &DeviceSlice<f32>,
        signs: &DeviceSlice<f32>,
        out_q8: &mut DeviceSlice<u8>,
        k: usize,
        batch: usize,
        mode: HadamardMode,
    ) -> Result<(), Refusal> {
        if k == 0 || !k.is_multiple_of(FWHT_BLOCK) || batch == 0 || mode == HadamardMode::Inverse {
            return Err(shape(
                "fwht_1024_quant_ptq1",
                "k must be multiple of 1024, batch > 0, mode != Inverse",
            ));
        }
        if mode == HadamardMode::ForwardGdnPerm && k != 6144 {
            return Err(shape(
                "fwht_1024_quant_ptq1",
                "ForwardGdnPerm requires k == 6144",
            ));
        }
        let nb = k / QK_PTQ1_0;
        if x.len() < batch * k || out_q8.len() < Self::pack16_x_bytes(nb, batch) {
            return Err(shape("fwht_1024_quant_ptq1", "x or out_q8 too small"));
        }
        exact_len("fwht_1024_quant_ptq1", "signs", Some(k), signs.len())?;
        let dims = LaunchDims {
            grid: [u32_of(k / FWHT_BLOCK)?, u32_of(batch)?, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            FWHT_1024_QUANT,
            stream,
            dims,
            &[
                x.arg(),
                signs.arg(),
                out_q8.arg(),
                Arg::U32(u32_of(k)?),
                Arg::U32(u32_of(batch)?),
                Arg::U32(mode as u32),
            ],
        )
    }

    /// Fused `SwiGLU(gate, up) + FWHT_1024 (Forward) + Q8_PTQ` quantization in one barrier.
    /// Bit-for-bit identical to [`Self::swiglu`] followed by [`Self::fwht_1024_quant_ptq1`],
    /// eliminating the `ffn_mid_b` DRAM write/read round-trip on prefill batches.
    pub fn fwht_1024_swiglu_quant_ptq1(
        &self,
        stream: &Stream,
        gate: &DeviceSlice<f32>,
        up: &DeviceSlice<f32>,
        signs: &DeviceSlice<f32>,
        out_q8: &mut DeviceSlice<u8>,
        k: usize,
        batch: usize,
    ) -> Result<(), Refusal> {
        if k == 0 || !k.is_multiple_of(FWHT_BLOCK) || batch == 0 {
            return Err(shape(
                "fwht_1024_swiglu_quant_ptq1",
                "k must be a positive multiple of 1024 and batch > 0",
            ));
        }
        let nb = k / QK_PTQ1_0;
        if gate.len() < batch * k
            || up.len() < batch * k
            || out_q8.len() < Self::pack16_x_bytes(nb, batch)
        {
            return Err(shape(
                "fwht_1024_swiglu_quant_ptq1",
                "gate, up, or out_q8 too small",
            ));
        }
        exact_len("fwht_1024_swiglu_quant_ptq1", "signs", Some(k), signs.len())?;
        let dims = LaunchDims {
            grid: [
                u32_of(k / FWHT_BLOCK)?,
                u32_of(batch.div_ceil(Q8_PTQ_TILE_TOKENS))?,
                1,
            ],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            FWHT_1024_SWIGLU_QUANT,
            stream,
            dims,
            &[
                gate.arg(),
                up.arg(),
                signs.arg(),
                out_q8.arg(),
                Arg::U32(u32_of(k)?),
                Arg::U32(u32_of(batch)?),
            ],
        )
    }

    /// Fused GDN per-head `RMSNorm(y) * norm_w * silu(z)`, `ForwardGdnPerm`, `FWHT_1024`,
    /// and `Q8_PTQ` quantization in one barrier (`nv == 48`, `head_dim == 128`, width `6144`).
    /// Bit-for-bit identical to `gdn_norm_gate_batch` followed by
    /// `fwht_1024_quant_ptq1(ForwardGdnPerm)`.
    pub fn fwht_1024_gdn_norm_gate_quant_ptq1(
        &self,
        stream: &Stream,
        y_b: &DeviceSlice<f32>,
        z_b: &DeviceSlice<f32>,
        norm_w: &DeviceSlice<f32>,
        signs: &DeviceSlice<f32>,
        out_q8: &mut DeviceSlice<u8>,
        nv: usize,
        head_dim: usize,
        eps: f32,
        batch: usize,
    ) -> Result<(), Refusal> {
        self.fwht_1024_gdn_norm_gate_quant_ptq1_sk(
            stream, y_b, z_b, norm_w, signs, out_q8, nv, head_dim, eps, batch, 1,
        )
    }

    /// Fused Split-K `z` reduction (`z_sk >= 1` slices of `batch * nv * head_dim`) +
    /// GDN per-head `RMSNorm(y) * norm_w * silu(z)` + `ForwardGdnPerm` + `FWHT_1024` +
    /// `Q8_PTQ` quantization in one barrier (`nv == 48`, `head_dim == 128`, width `6144`).
    /// Bit-for-bit identical to `bonsai_splitk_reduce_f32` on `z_part` followed by
    /// [`Self::fwht_1024_gdn_norm_gate_quant_ptq1`].
    pub fn fwht_1024_gdn_norm_gate_quant_ptq1_sk(
        &self,
        stream: &Stream,
        y_b: &DeviceSlice<f32>,
        z_part: &DeviceSlice<f32>,
        norm_w: &DeviceSlice<f32>,
        signs: &DeviceSlice<f32>,
        out_q8: &mut DeviceSlice<u8>,
        nv: usize,
        head_dim: usize,
        eps: f32,
        batch: usize,
        z_sk: usize,
    ) -> Result<(), Refusal> {
        let kn = "fwht_1024_gdn_norm_gate_quant_ptq1";
        if nv != 48 || head_dim != 128 || batch == 0 || z_sk == 0 {
            return Err(shape(
                kn,
                "requires nv == 48, head_dim == 128, batch > 0, z_sk > 0",
            ));
        }
        let k = nv * head_dim;
        let nb = k / QK_PTQ1_0;
        let bk = batch.checked_mul(k).ok_or(Refusal::Size)?;
        let z_need = z_sk.checked_mul(bk).ok_or(Refusal::Size)?;
        if y_b.len() < bk || z_part.len() < z_need || out_q8.len() < Self::pack16_x_bytes(nb, batch)
        {
            return Err(shape(kn, "y_b, z_part, or out_q8 too small"));
        }
        exact_len(kn, "norm_w", Some(head_dim), norm_w.len())?;
        exact_len(kn, "signs", Some(k), signs.len())?;
        let dims = LaunchDims {
            grid: [u32_of(k / FWHT_BLOCK)?, u32_of(batch)?, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            FWHT_GDN_NORM_GATE_QUANT,
            stream,
            dims,
            &[
                y_b.arg(),
                z_part.arg(),
                norm_w.arg(),
                signs.arg(),
                out_q8.arg(),
                Arg::U32(u32_of(nv)?),
                Arg::F32(eps),
                Arg::U32(u32_of(batch)?),
                Arg::U32(u32_of(z_sk)?),
            ],
        )
    }

    /// Fused GQA split-K combine + `sigmoid(gate)` + `FWHT_1024 (Forward)` + `Q8_PTQ`
    /// quantization (`head_dim == 256`, `n_heads % 4 == 0`, `n_splits % 4 == 0`, `n_splits <= 128`).
    /// Bit-for-bit identical to `combine_v2` followed by `fwht_1024_quant_ptq1(Forward)`.
    pub fn fwht_1024_gqa_combine_gate_quant_ptq1(
        &self,
        stream: &Stream,
        part_m: &DeviceSlice<f32>,
        part_l: &DeviceSlice<f32>,
        part_o: &DeviceSlice<f32>,
        gate: &DeviceSlice<f32>,
        signs: &DeviceSlice<f32>,
        out_q8: &mut DeviceSlice<u8>,
        n_heads: usize,
        head_dim: usize,
        n_splits: usize,
        batch: usize,
    ) -> Result<(), Refusal> {
        let kn = "fwht_1024_gqa_combine_gate_quant_ptq1";
        if head_dim != 256
            || n_heads == 0
            || !n_heads.is_multiple_of(4)
            || n_splits == 0
            || !n_splits.is_multiple_of(4)
            || n_splits > 128
            || batch == 0
        {
            return Err(shape(
                kn,
                "requires head_dim == 256, n_heads % 4 == 0, n_splits in 4..=128 (mult of 4), batch > 0",
            ));
        }
        let k = n_heads * head_dim;
        let nb = k / QK_PTQ1_0;
        let bh = batch.checked_mul(n_heads).ok_or(Refusal::Size)?;
        let p_cnt = bh.checked_mul(n_splits).ok_or(Refusal::Size)?;
        if part_m.len() < p_cnt
            || part_l.len() < p_cnt
            || part_o.len() < p_cnt * head_dim
            || gate.len() < batch * k
            || out_q8.len() < Self::pack16_x_bytes(nb, batch)
        {
            return Err(shape(kn, "part_m/l/o, gate, or out_q8 too small"));
        }
        exact_len(kn, "signs", Some(k), signs.len())?;
        let dims = LaunchDims {
            grid: [u32_of(k / FWHT_BLOCK)?, u32_of(batch)?, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            FWHT_GQA_COMBINE_GATE_QUANT,
            stream,
            dims,
            &[
                part_m.arg(),
                part_l.arg(),
                part_o.arg(),
                gate.arg(),
                signs.arg(),
                out_q8.arg(),
                Arg::U32(u32_of(n_heads)?),
                Arg::U32(u32_of(n_splits)?),
                Arg::U32(u32_of(batch)?),
            ],
        )
    }

    /// Fused `y += x` residual add + batched `RMSNorm(y, w) -> out` (`dim % 4 == 0`, `v4.f32`).
    pub fn add_rmsnorm(
        &self,
        stream: &Stream,
        y: &mut DeviceSlice<f32>,
        x: &DeviceSlice<f32>,
        w: &DeviceSlice<f32>,
        out: &mut DeviceSlice<f32>,
        dim: usize,
        eps: f32,
        batch: usize,
    ) -> Result<(), Refusal> {
        if dim == 0 || !dim.is_multiple_of(4) || batch == 0 {
            return Err(shape(
                "bonsai_add_rmsnorm",
                "dim must be multiple of 4 and batch > 0",
            ));
        }
        let n = batch * dim;
        if y.len() < n || x.len() < n || out.len() < n {
            return Err(shape("bonsai_add_rmsnorm", "y/x/out too small"));
        }
        exact_len("bonsai_add_rmsnorm", "w", Some(dim), w.len())?;
        let dims = LaunchDims::linear(u32_of(batch)?, 256);
        self.go(
            ADD_RMSNORM,
            stream,
            dims,
            &[
                y.arg(),
                x.arg(),
                w.arg(),
                out.arg(),
                Arg::U32(u32_of(dim)?),
                Arg::F32(eps),
            ],
        )
    }

    /// Fused Split-K reduction (`part[0..sk]`) + residual add `y += sum(part)` +
    /// batched `RMSNorm(y, w) -> out` (`dim % 4 == 0`, `sk >= 1`). Bit-for-bit identical
    /// to `bonsai_splitk_reduce_f32` followed by [`Self::add_rmsnorm`].
    pub fn splitk_add_rmsnorm(
        &self,
        stream: &Stream,
        y: &mut DeviceSlice<f32>,
        part: &DeviceSlice<f32>,
        w: &DeviceSlice<f32>,
        out: &mut DeviceSlice<f32>,
        dim: usize,
        eps: f32,
        batch: usize,
        sk: usize,
    ) -> Result<(), Refusal> {
        if dim == 0 || !dim.is_multiple_of(4) || batch == 0 || sk == 0 {
            return Err(shape(
                "bonsai_splitk_add_rmsnorm",
                "dim must be a positive multiple of 4, batch > 0, sk > 0",
            ));
        }
        let n = batch.checked_mul(dim).ok_or(Refusal::Size)?;
        let part_need = sk.checked_mul(n).ok_or(Refusal::Size)?;
        if y.len() < n || part.len() < part_need || out.len() < n {
            return Err(shape(
                "bonsai_splitk_add_rmsnorm",
                "y, part, or out too small",
            ));
        }
        exact_len("bonsai_splitk_add_rmsnorm", "w", Some(dim), w.len())?;
        let entry = if dim == 5120 && batch <= 64 {
            SPLITK_ADD_RMSNORM_5120
        } else {
            SPLITK_ADD_RMSNORM
        };
        let dims = LaunchDims::linear(u32_of(batch)?, 256);
        self.go(
            entry,
            stream,
            dims,
            &[
                y.arg(),
                part.arg(),
                w.arg(),
                out.arg(),
                Arg::U32(u32_of(dim)?),
                Arg::F32(eps),
                Arg::U32(u32_of(batch)?),
                Arg::U32(u32_of(sk)?),
            ],
        )
    }

    /// Fused Split-K reduction (`part[0..sk]`) + residual add `y += sum(part)` +
    /// batched `RMSNorm(y, w)` + optional `out_norm` store (`write_norm`) +
    /// `FWHT_1024 (Forward)` + `Q8_PTQ` pack16 quantization in ONE launch (`dim == 5120`, `sk >= 1`).
    ///
    /// 100% bit-for-bit identical to [`Self::splitk_add_rmsnorm`] followed by
    /// [`Self::fwht_1024_quant_ptq1`] (`HadamardMode::Forward`), using the register-kept
    /// kernel (`62` regs) for `batch <= 128` and the 4-slice low-reg kernel (`45` regs)
    /// for `batch > 128`.
    pub fn splitk_add_rmsnorm_fwht_quant_ptq1(
        &self,
        stream: &Stream,
        y: &mut DeviceSlice<f32>,
        part: &DeviceSlice<f32>,
        w: &DeviceSlice<f32>,
        out_norm: &mut DeviceSlice<f32>,
        signs: &DeviceSlice<f32>,
        out_q8: &mut DeviceSlice<u8>,
        dim: usize,
        eps: f32,
        batch: usize,
        sk: usize,
        write_norm: bool,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_splitk_add_rmsnorm_fwht_quant_ptq1";
        if dim != 5120 || batch == 0 || sk == 0 {
            return Err(shape(kn, "requires dim == 5120, batch > 0, sk > 0"));
        }
        let n = batch.checked_mul(dim).ok_or(Refusal::Size)?;
        let part_need = sk.checked_mul(n).ok_or(Refusal::Size)?;
        let nb = dim / QK_PTQ1_0;
        if y.len() < n
            || part.len() < part_need
            || (write_norm && out_norm.len() < n)
            || out_q8.len() < Self::pack16_x_bytes(nb, batch)
        {
            return Err(shape(kn, "y, part, out_norm, or out_q8 too small"));
        }
        exact_len(kn, "w", Some(dim), w.len())?;
        exact_len(kn, "signs", Some(dim), signs.len())?;
        let entry = if batch <= 128 {
            SPLITK_ADD_RMSNORM_FWHT_REG
        } else {
            SPLITK_ADD_RMSNORM_FWHT_LOW
        };
        let dims = LaunchDims::linear(u32_of(batch)?, 256);
        self.go(
            entry,
            stream,
            dims,
            &[
                y.arg(),
                part.arg(),
                w.arg(),
                out_norm.arg(),
                signs.arg(),
                out_q8.arg(),
                Arg::F32(eps),
                Arg::U32(u32_of(batch)?),
                Arg::U32(u32_of(sk)?),
                Arg::U32(u32::from(write_norm)),
            ],
        )
    }

    /// 5-CTA cooperative Split-K reduce, residual add `y += sum(part)`, `RMSNorm(y, w)`,
    /// optional `out_norm` store (`write_norm`), `FWHT_1024 (Forward)`, and `Q8_PTQ` pack16
    /// quantization in ONE launch for decode/verify batches (`dim == 5120`, `1 <= batch <= 8`,
    /// `sk >= 1`). Uses a zero-initialized monotone generation-counter `g5_sync` scratch slice
    /// (`>= batch * 16` `u32` words; never needs resetting between calls or CUDA Graph replays).
    pub fn splitk_add_rmsnorm_fwht_g5(
        &self,
        stream: &Stream,
        y: &mut DeviceSlice<f32>,
        part: &DeviceSlice<f32>,
        w: &DeviceSlice<f32>,
        out_norm: &mut DeviceSlice<f32>,
        signs: &DeviceSlice<f32>,
        out_q8: &mut DeviceSlice<u8>,
        g5_sync: &mut DeviceSlice<u32>,
        dim: usize,
        eps: f32,
        batch: usize,
        sk: usize,
        write_norm: bool,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_splitk_add_rmsnorm_fwht_g5";
        if dim != 5120 || batch == 0 || batch > 8 || sk == 0 {
            return Err(shape(kn, "requires dim == 5120, batch in 1..=8, sk > 0"));
        }
        let n = batch.checked_mul(dim).ok_or(Refusal::Size)?;
        let part_need = sk.checked_mul(n).ok_or(Refusal::Size)?;
        let nb = dim / QK_PTQ1_0;
        if y.len() < n
            || part.len() < part_need
            || (write_norm && out_norm.len() < n)
            || out_q8.len() < Self::pack16_x_bytes(nb, batch)
            || g5_sync.len() < batch * 16
        {
            return Err(shape(kn, "y, part, out_norm, out_q8, or g5_sync too small"));
        }
        exact_len(kn, "w", Some(dim), w.len())?;
        exact_len(kn, "signs", Some(dim), signs.len())?;
        let dims = LaunchDims {
            grid: [5, u32_of(batch)?, 1],
            block: [256, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            SPLITK_ADD_RMSNORM_FWHT_G5,
            stream,
            dims,
            &[
                y.arg(),
                part.arg(),
                w.arg(),
                out_norm.arg(),
                signs.arg(),
                out_q8.arg(),
                g5_sync.arg(),
                Arg::F32(eps),
                Arg::U32(u32_of(batch)?),
                Arg::U32(u32_of(sk)?),
                Arg::U32(u32::from(write_norm)),
            ],
        )
    }

    /// Fused `FFN Gate + Up` Tensor Core `PACK16` MMA + register `SwiGLU` epilogue (`batch >= 1`).
    /// Reads `x_q8` ONCE for both gate & up and writes `ffn_mid_b` directly.
    pub fn ptq1_0_mma_pack16_swiglu_b(
        &self,
        stream: &Stream,
        w_gate: &DeviceSlice<u8>,
        w_up: &DeviceSlice<u8>,
        x_q8: &DeviceSlice<u8>,
        y_mid: &mut DeviceSlice<f32>,
        rows: usize,
        k: usize,
        batch: usize,
    ) -> Result<(), Refusal> {
        if rows == 0
            || !rows.is_multiple_of(16)
            || k == 0
            || !k.is_multiple_of(QK_PTQ1_0)
            || batch == 0
        {
            return Err(shape(
                "ptq1_0_mma_pack16_swiglu_b",
                "invalid rows, k, or batch",
            ));
        }
        let nb = k / QK_PTQ1_0;
        let row_bytes = nb * PTQ1_0_BLOCK_BYTES;
        exact_len(
            "ptq1_0_mma_pack16_swiglu_b",
            "w_gate",
            Some(rows * row_bytes),
            w_gate.len(),
        )?;
        exact_len(
            "ptq1_0_mma_pack16_swiglu_b",
            "w_up",
            Some(rows * row_bytes),
            w_up.len(),
        )?;
        if x_q8.len() < Self::pack16_x_bytes(nb, batch) || y_mid.len() < batch * rows {
            return Err(shape(
                "ptq1_0_mma_pack16_swiglu_b",
                "x_q8 or y_mid too small",
            ));
        }
        if !Self::pack16_offsets_fit(w_gate.len(), Self::pack16_x_bytes(nb, batch)) {
            return Err(shape(
                "ptq1_0_mma_pack16_swiglu_b",
                "weights or x_q8 past the kernel's 32-bit offsets",
            ));
        }
        let dims = LaunchDims {
            grid: [u32_of(rows.div_ceil(64))?, u32_of(batch.div_ceil(8))?, 1],
            block: [128, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            PTQ1_MMA_SWIGLU_N8,
            stream,
            dims,
            &[
                w_gate.arg(),
                w_up.arg(),
                x_q8.arg(),
                y_mid.arg(),
                Arg::U32(u32_of(rows)?),
                Arg::U32(u32_of(k)?),
                Arg::U32(u32_of(batch)?),
            ],
        )
    }

    /// Quantize `f32` activations `[batch, k]` into `[k/32, batch, 36 B]` for `Q4_0` Tensor Core MMA.
    pub fn quantize_x_q4(
        &self,
        stream: &Stream,
        x: &DeviceSlice<f32>,
        out_q8: &mut DeviceSlice<u8>,
        k: usize,
        batch: usize,
    ) -> Result<(), Refusal> {
        if k == 0 || !k.is_multiple_of(QK4_0) || batch == 0 {
            return Err(shape(
                "quantize_x_q4",
                "k must be multiple of 32 and batch > 0",
            ));
        }
        let nb = k / QK4_0;
        if x.len() < batch * k || out_q8.len() < nb * batch * Q8_Q4_SLOT_BYTES {
            return Err(shape("quantize_x_q4", "x or out_q8 too small"));
        }
        let dims = LaunchDims {
            grid: [u32_of(nb)?, u32_of(batch)?, 1],
            block: [32, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            QUANTIZE_X_Q4,
            stream,
            dims,
            &[
                x.arg(),
                out_q8.arg(),
                Arg::U32(u32_of(k)?),
                Arg::U32(u32_of(batch)?),
            ],
        )
    }

    /// Return the Split-K factor used by [`Self::q4_0_mma_pack16_auto_b`] and
    /// [`Self::q4_0_mma_pack16_splitk_raw`] for `(rows, k, batch)`.
    #[must_use]
    pub const fn q4_0_mma_pack16_split_k_for_batch(rows: usize, k: usize, batch: usize) -> usize {
        let nb = k / QK4_0;
        let raw = if batch > 32 {
            1
        } else if rows <= 1024 {
            8
        } else if rows <= 5120 {
            if nb >= 320 { 8 } else { 4 }
        } else if rows <= 12288 {
            2
        } else {
            1
        };
        let cap = if nb == 0 { 1 } else { nb };
        if raw < cap { raw } else { cap }
    }

    /// Zero-smem coalesced `Q4_PACK16` Tensor Core MMA (`m16n8k32`) with automatic Split-K for `blk.64` MTP.
    pub fn q4_0_mma_pack16_auto_b(
        &self,
        stream: &Stream,
        w_q4p16: &DeviceSlice<u8>,
        x_q8: &DeviceSlice<u8>,
        y: &mut DeviceSlice<f32>,
        split_buf: &mut DeviceSlice<f32>,
        rows: usize,
        k: usize,
        batch: usize,
    ) -> Result<(), Refusal> {
        if rows == 0 || !rows.is_multiple_of(16) || k == 0 || !k.is_multiple_of(QK4_0) || batch == 0
        {
            return Err(shape("q4_0_mma_pack16_auto_b", "invalid rows, k, or batch"));
        }
        let nb = k / QK4_0;
        let row_bytes = nb * Q4_0_BLOCK_BYTES;
        exact_len(
            "q4_0_mma_pack16_auto_b",
            "w_q4p16",
            Some(rows * row_bytes),
            w_q4p16.len(),
        )?;
        let n_out = batch.checked_mul(rows).ok_or(Refusal::Size)?;
        if x_q8.len() < nb * batch * Q8_Q4_SLOT_BYTES || y.len() < n_out {
            return Err(shape("q4_0_mma_pack16_auto_b", "x_q8 or y too small"));
        }
        let sk = Self::q4_0_mma_pack16_split_k_for_batch(rows, k, batch);

        let dims = LaunchDims {
            grid: [
                u32_of(rows.div_ceil(64))?,
                u32_of(batch.div_ceil(8))?,
                u32_of(sk)?,
            ],
            block: [128, 1, 1],
            shared_mem_bytes: 0,
        };
        if sk <= 1 {
            return self.go(
                Q4_MMA_PACK16_N8,
                stream,
                dims,
                &[
                    w_q4p16.arg(),
                    x_q8.arg(),
                    y.arg(),
                    Arg::U32(u32_of(rows)?),
                    Arg::U32(u32_of(k)?),
                    Arg::U32(u32_of(batch)?),
                ],
            );
        }
        if split_buf.len() < sk.checked_mul(n_out).ok_or(Refusal::Size)? {
            return Err(shape("q4_0_mma_pack16_auto_b", "split_buf too small"));
        }
        self.go(
            Q4_MMA_PACK16_N8,
            stream,
            dims,
            &[
                w_q4p16.arg(),
                x_q8.arg(),
                split_buf.arg(),
                Arg::U32(u32_of(rows)?),
                Arg::U32(u32_of(k)?),
                Arg::U32(u32_of(batch)?),
            ],
        )?;
        self.launch_splitk_reduce(stream, split_buf, y, n_out, sk)
    }

    /// Launch `q4_0_mma_pack16_n8_f32` writing raw `[sk, batch, rows]` Split-K partials into
    /// `part` without reducing, returning `sk >= 1` so downstream fused consumers can reduce
    /// directly in registers.
    pub fn q4_0_mma_pack16_splitk_raw(
        &self,
        stream: &Stream,
        w_q4p16: &DeviceSlice<u8>,
        x_q8: &DeviceSlice<u8>,
        part: &mut DeviceSlice<f32>,
        rows: usize,
        k: usize,
        batch: usize,
    ) -> Result<usize, Refusal> {
        let kn = "q4_0_mma_pack16_splitk_raw";
        if rows == 0 || !rows.is_multiple_of(16) || k == 0 || !k.is_multiple_of(QK4_0) || batch == 0
        {
            return Err(shape(kn, "invalid rows, k, or batch"));
        }
        let nb = k / QK4_0;
        let row_bytes = nb * Q4_0_BLOCK_BYTES;
        exact_len(kn, "w_q4p16", Some(rows * row_bytes), w_q4p16.len())?;
        let n_out = batch.checked_mul(rows).ok_or(Refusal::Size)?;
        let sk = Self::q4_0_mma_pack16_split_k_for_batch(rows, k, batch);
        let part_need = sk.checked_mul(n_out).ok_or(Refusal::Size)?;
        if x_q8.len() < nb * batch * Q8_Q4_SLOT_BYTES || part.len() < part_need {
            return Err(shape(kn, "x_q8 or part too small"));
        }
        let dims = LaunchDims {
            grid: [
                u32_of(rows.div_ceil(64))?,
                u32_of(batch.div_ceil(8))?,
                u32_of(sk)?,
            ],
            block: [128, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            Q4_MMA_PACK16_N8,
            stream,
            dims,
            &[
                w_q4p16.arg(),
                x_q8.arg(),
                part.arg(),
                Arg::U32(u32_of(rows)?),
                Arg::U32(u32_of(k)?),
                Arg::U32(u32_of(batch)?),
            ],
        )?;
        Ok(sk)
    }

    /// Fused Split-K reduce (`sk >= 1`) + optional residual add (`add_y`: if `false`,
    /// `y = sum(part)`; if `true`, `y += sum(part)`) + `RMSNorm(y, w)` + `Q4_0` activation
    /// quantization (`dim == 5120`) in ONE launch (`16` warps, `40` regs, `0` spills).
    pub fn splitk_rmsnorm_quant_q4(
        &self,
        stream: &Stream,
        y: &mut DeviceSlice<f32>,
        part: &DeviceSlice<f32>,
        w: &DeviceSlice<f32>,
        out_q4: &mut DeviceSlice<u8>,
        dim: usize,
        eps: f32,
        batch: usize,
        sk: usize,
        add_y: bool,
    ) -> Result<(), Refusal> {
        let kn = "bonsai_splitk_rmsnorm_quant_q4";
        if dim != 5120 || batch == 0 || sk == 0 {
            return Err(shape(kn, "requires dim == 5120, batch > 0, sk > 0"));
        }
        let n = batch.checked_mul(dim).ok_or(Refusal::Size)?;
        let part_need = sk.checked_mul(n).ok_or(Refusal::Size)?;
        let nb = dim / QK4_0;
        let q4_need = nb
            .checked_mul(batch)
            .and_then(|v| v.checked_mul(Q8_Q4_SLOT_BYTES))
            .ok_or(Refusal::Size)?;
        if y.len() < n || part.len() < part_need || out_q4.len() < q4_need {
            return Err(shape(kn, "y, part, or out_q4 too small"));
        }
        exact_len(kn, "w", Some(dim), w.len())?;
        let dims = LaunchDims::linear(u32_of(batch)?, 512);
        self.go(
            SPLITK_RMSNORM_QUANT_Q4,
            stream,
            dims,
            &[
                y.arg(),
                part.arg(),
                w.arg(),
                out_q4.arg(),
                Arg::F32(eps),
                Arg::U32(u32_of(batch)?),
                Arg::U32(u32_of(sk)?),
                Arg::U32(u32::from(add_y)),
            ],
        )
    }

    /// Fused `Q4_PACK16` Gate + Up Tensor Core MMA + `SwiGLU` + direct `Q4_0` activation
    /// quantization for `blk.64` MTP (`batch == 1`, `rows % 64 == 0`, `k % 32 == 0`).
    /// Bit-for-bit identical to [`Self::q4_0_mma_pack16_swiglu_b`] (`batch == 1`) followed by
    /// [`Self::quantize_x_q4`].
    pub fn q4_0_mma_pack16_swiglu_q4_b1(
        &self,
        stream: &Stream,
        w_gate: &DeviceSlice<u8>,
        w_up: &DeviceSlice<u8>,
        x_q8: &DeviceSlice<u8>,
        out_q4: &mut DeviceSlice<u8>,
        rows: usize,
        k: usize,
    ) -> Result<(), Refusal> {
        let kn = "q4_0_mma_pack16_swiglu_q4_b1";
        if rows == 0 || !rows.is_multiple_of(64) || k == 0 || !k.is_multiple_of(QK4_0) {
            return Err(shape(kn, "requires rows % 64 == 0, k % 32 == 0"));
        }
        let nb_in = k / QK4_0;
        let nb_out = rows / QK4_0;
        let row_bytes = nb_in * Q4_0_BLOCK_BYTES;
        exact_len(kn, "w_gate", Some(rows * row_bytes), w_gate.len())?;
        exact_len(kn, "w_up", Some(rows * row_bytes), w_up.len())?;
        if x_q8.len() < nb_in * Q8_Q4_SLOT_BYTES || out_q4.len() < nb_out * Q8_Q4_SLOT_BYTES {
            return Err(shape(kn, "x_q8 or out_q4 too small"));
        }
        let dims = LaunchDims {
            grid: [u32_of(rows / 64)?, 1, 1],
            block: [128, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            Q4_MMA_SWIGLU_Q4_N8,
            stream,
            dims,
            &[
                w_gate.arg(),
                w_up.arg(),
                x_q8.arg(),
                out_q4.arg(),
                Arg::U32(u32_of(rows)?),
                Arg::U32(u32_of(k)?),
            ],
        )
    }

    /// Fused `Q4_PACK16` Gate + Up Tensor Core MMA + register `SwiGLU` epilogue for `blk.64` MTP.
    /// Reads `x_q8` once for both projections and writes `y_mid` directly (`rows % 16 == 0`,
    /// `k % 32 == 0`, `batch > 0`), bit-for-bit identical to two [`Self::q4_0_mma_pack16_auto_b`]
    /// calls (`sk = 1`) followed by [`Self::swiglu`].
    pub fn q4_0_mma_pack16_swiglu_b(
        &self,
        stream: &Stream,
        w_gate: &DeviceSlice<u8>,
        w_up: &DeviceSlice<u8>,
        x_q8: &DeviceSlice<u8>,
        y_mid: &mut DeviceSlice<f32>,
        rows: usize,
        k: usize,
        batch: usize,
    ) -> Result<(), Refusal> {
        let kn = "q4_0_mma_pack16_swiglu_b";
        if rows == 0 || !rows.is_multiple_of(16) || k == 0 || !k.is_multiple_of(QK4_0) || batch == 0
        {
            return Err(shape(kn, "invalid rows, k, or batch"));
        }
        let nb = k / QK4_0;
        let row_bytes = nb * Q4_0_BLOCK_BYTES;
        exact_len(kn, "w_gate", Some(rows * row_bytes), w_gate.len())?;
        exact_len(kn, "w_up", Some(rows * row_bytes), w_up.len())?;
        let n_out = batch.checked_mul(rows).ok_or(Refusal::Size)?;
        if x_q8.len() < nb * batch * Q8_Q4_SLOT_BYTES || y_mid.len() < n_out {
            return Err(shape(kn, "x_q8 or y_mid too small"));
        }
        let dims = LaunchDims {
            grid: [u32_of(rows.div_ceil(64))?, u32_of(batch.div_ceil(8))?, 1],
            block: [128, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            Q4_MMA_SWIGLU_N8,
            stream,
            dims,
            &[
                w_gate.arg(),
                w_up.arg(),
                x_q8.arg(),
                y_mid.arg(),
                Arg::U32(u32_of(rows)?),
                Arg::U32(u32_of(k)?),
                Arg::U32(u32_of(batch)?),
            ],
        )
    }

    /// Add a hot-swappable LoRA delta `y[b, o] += scale * sum_r B[o, r] * (sum_k A[r, k] * x[b, k])`
    /// in FP32 without mutating immutable base weights.
    pub fn lora_add_f32(
        &self,
        stream: &Stream,
        x: &DeviceSlice<f32>,
        a_w: &DeviceSlice<f32>,
        b_w: &DeviceSlice<f32>,
        h_scratch: &mut DeviceSlice<f32>,
        y: &mut DeviceSlice<f32>,
        batch: usize,
        in_dim: usize,
        out_dim: usize,
        rank: usize,
        scale: f32,
    ) -> Result<(), Refusal> {
        let kn = "lora_add_f32";
        if batch == 0
            || in_dim == 0
            || out_dim == 0
            || rank == 0
            || rank > crate::lora::MAX_LORA_RANK
            || !scale.is_finite()
        {
            return Err(shape(kn, "invalid batch, dims, rank, or scale"));
        }
        exact_len(kn, "a_w", rank.checked_mul(in_dim), a_w.len())?;
        exact_len(kn, "b_w", out_dim.checked_mul(rank), b_w.len())?;
        let need_x = batch.checked_mul(in_dim).ok_or(Refusal::Size)?;
        let need_h = batch.checked_mul(rank).ok_or(Refusal::Size)?;
        let need_y = batch.checked_mul(out_dim).ok_or(Refusal::Size)?;
        if x.len() < need_x || h_scratch.len() < need_h || y.len() < need_y {
            return Err(shape(kn, "x, h_scratch, or y buffer too small"));
        }
        self.go(
            LORA_PROJECT_A,
            stream,
            LaunchDims {
                grid: [u32_of(rank)?, u32_of(batch)?, 1],
                block: [256, 1, 1],
                shared_mem_bytes: 0,
            },
            &[
                x.arg(),
                a_w.arg(),
                h_scratch.arg(),
                Arg::U32(u32_of(batch)?),
                Arg::U32(u32_of(in_dim)?),
                Arg::U32(u32_of(rank)?),
                Arg::F32(scale),
            ],
        )?;
        self.go(
            LORA_PROJECT_B_ADD,
            stream,
            LaunchDims {
                grid: [u32_of(out_dim.div_ceil(256))?, u32_of(batch)?, 1],
                block: [256, 1, 1],
                shared_mem_bytes: 0,
            },
            &[
                h_scratch.arg(),
                b_w.arg(),
                y.arg(),
                Arg::U32(u32_of(batch)?),
                Arg::U32(u32_of(out_dim)?),
                Arg::U32(u32_of(rank)?),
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
    clippy::too_many_lines,
    clippy::items_after_statements,
    clippy::unreadable_literal,
    clippy::needless_range_loop,
    clippy::cast_possible_wrap,
    clippy::cast_lossless,
    clippy::chunks_exact_to_as_chunks,
    reason = "GPU kernel verification tests against reference oracle"
)]
mod tests {
    use super::*;

    /// A test weight for row `r`, block `blk`, column `j` of the block: -1, 0 or 1,
    /// differing from column to column and row to row with no pattern a kernel's
    /// lanes share, so a kernel that paired a weight with another column's value,
    /// or another row's, sums something else.
    fn test_trit(r: usize, blk: usize, j: usize) -> f32 {
        match test_mix(r, blk, j) % 3 {
            0 => -1.0,
            1 => 0.0,
            _ => 1.0,
        }
    }

    /// A test value in `-1.0..=1.0` for place `i`, with no pattern from place to
    /// place: a smooth input rotates to a few large values and many alike, and
    /// values that are alike hide the order a quantizer wrote them in.
    fn test_noise(i: usize) -> f32 {
        (test_mix(i, 0, 0) % 20_001) as f32 / 10_000.0 - 1.0
    }

    fn test_mix(r: usize, blk: usize, j: usize) -> u32 {
        let mut h = (r as u32)
            .wrapping_mul(0x9e37_79b1)
            .wrapping_add((blk as u32).wrapping_mul(0x85eb_ca6b))
            .wrapping_add((j as u32).wrapping_mul(0xc2b2_ae35));
        h ^= h >> 15;
        h = h.wrapping_mul(0x2c1b_3c6d);
        h ^= h >> 12;
        h
    }

    /// One block's quantized values and step, as the quantizer kernels compute them.
    fn quantize_block_ref(x: &[f32]) -> ([i8; QK_PTQ1_0], f32) {
        let max = x.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
        let inv = if max > 0.0 { 127.0_f32 / max } else { 0.0 };
        let mut q = [0_i8; QK_PTQ1_0];
        for (slot, &v) in q.iter_mut().zip(x) {
            *slot = (v * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
        }
        (q, max / 127.0)
    }

    /// The quantizer kernels' output for `x` (`[batch, k]`), built on the host: a
    /// block's values in the `PACK16` kernels' order
    /// ([`super::super::ptq1::pack16_x_source`]) and its step, laid out by tile of eight
    /// tokens as the weight kernels' warps read them: word `c * 8 + h * 4 + t` of the
    /// tile's token `g` at `c * 256 + (g * 4 + t) * 8 + h * 4`, the step at `1024 + g * 4`.
    fn pack16_slots_ref(x: &[f32], k: usize, batch: usize) -> Vec<u8> {
        let nb = k / QK_PTQ1_0;
        let tiles = batch.div_ceil(Q8_PTQ_TILE_TOKENS);
        let mut out = vec![0_u8; Ptq1CudaKernels::pack16_x_bytes(nb, batch)];
        for blk in 0..nb {
            for tok in 0..batch {
                let (q, dx) = quantize_block_ref(&x[tok * k + blk * QK_PTQ1_0..][..QK_PTQ1_0]);
                let (tile, g) = (tok / Q8_PTQ_TILE_TOKENS, tok % Q8_PTQ_TILE_TOKENS);
                let base = (blk * tiles + tile) * Q8_PTQ_TILE_BYTES;
                for word in 0..32 {
                    let (c, h, t) = (word / 8, (word / 4) % 2, word % 4);
                    let at = base + c * 256 + (g * 4 + t) * 8 + h * 4;
                    for byte in 0..4 {
                        out[at + byte] =
                            q[super::super::ptq1::pack16_x_source(word, byte)].cast_unsigned();
                    }
                }
                out[base + 1024 + g * 4..][..4].copy_from_slice(&dx.to_le_bytes());
            }
        }
        out
    }

    /// The same values laid out by weight byte, as the older `DP4A` kernels (kept
    /// as a second reference in these tests) read them: 26 words of a byte's first
    /// four trits' values, then the 24 values of the fifth trits, then the step.
    fn byte_order_slots_ref(x: &[f32], k: usize, batch: usize) -> Vec<u8> {
        let nb = k / QK_PTQ1_0;
        let mut out = vec![0_u8; nb * batch * Q8_PTQ_SLOT_BYTES];
        for blk in 0..nb {
            for tok in 0..batch {
                let (q, dx) = quantize_block_ref(&x[tok * k + blk * QK_PTQ1_0..][..QK_PTQ1_0]);
                let slot = &mut out[(blk * batch + tok) * Q8_PTQ_SLOT_BYTES..][..Q8_PTQ_SLOT_BYTES];
                for byte in 0..26_usize {
                    let (base, stride) = match byte {
                        0..=15 => (byte, 16),
                        16..=23 => (80 + (byte - 16), 8),
                        _ => (120 + (byte - 24), 2),
                    };
                    for n in 0..4 {
                        slot[4 * byte + n] = q[base + n * stride].cast_unsigned();
                    }
                    if byte < 24 {
                        slot[104 + byte] = q[base + 4 * stride].cast_unsigned();
                    }
                }
                slot[128..132].copy_from_slice(&dx.to_le_bytes());
            }
        }
        out
    }

    #[test]
    fn ptx_entries_match_declared_table() {
        let declared = parse_entries(PTQ1_PTX.text()).unwrap();
        let expected: Vec<(String, Vec<KernelParam>)> = PTQ1_ENTRIES
            .iter()
            .map(|e| (e.name.to_owned(), e.params.to_vec()))
            .collect();
        assert_eq!(declared, expected);
    }

    #[test]
    #[ignore = "requires free CUDA GPU; run explicitly after evals finish"]
    fn cuda_read_xor_folds_each_threads_words() {
        use crate::ffi::cuda::Cuda;

        let cuda = Cuda::load().unwrap();
        let dev = cuda.device(0).unwrap();
        let ctx = dev.context().unwrap();
        let stream = ctx.stream().unwrap();
        let kern = Ptq1CudaKernels::load(&ctx).unwrap();

        let (ctas, words) = (3_usize, 1024_usize);
        let host: Vec<u32> = (0..ctas * words)
            .map(|i| (i as u32).wrapping_mul(2_654_435_761).rotate_left(7) ^ 0x5bd1_e995)
            .collect();
        let bytes: Vec<u8> = host.iter().flat_map(|w| w.to_le_bytes()).collect();
        let d_src = DeviceSlice::upload(&ctx, &bytes).unwrap();
        let mut d_out = DeviceSlice::<u32>::zeroed(&ctx, ctas * READ_XOR_THREADS).unwrap();
        kern.read_xor(&stream, &d_src, &mut d_out, ctas, words)
            .unwrap();
        let got = d_out.read_on(&stream).unwrap();
        for c in 0..ctas {
            for t in 0..READ_XOR_THREADS {
                let want = (0..words / READ_XOR_THREADS).fold(0_u32, |acc, i| {
                    acc ^ host[c * words + t + READ_XOR_THREADS * i]
                });
                assert_eq!(got[c * READ_XOR_THREADS + t], want, "cta {c} thread {t}");
            }
        }
        // Refused: a word count that is no multiple of 512, a source too short.
        assert!(
            kern.read_xor(&stream, &d_src, &mut d_out, ctas, 1000)
                .is_err()
        );
        assert!(
            kern.read_xor(&stream, &d_src, &mut d_out, ctas + 1, words)
                .is_err()
        );
    }

    #[test]
    #[ignore = "requires free CUDA GPU; run explicitly after evals finish"]
    fn cuda_ptq1_and_fwht_match_f64_reference() {
        use super::super::ptq1::{
            hadamard_forward, hadamard_inverse, ptq1_0_gemv_ref, q4_0_gemv_ref,
            quantize_block_ptq1_0,
        };
        use crate::ffi::cuda::Cuda;

        let cuda = Cuda::load().unwrap();
        let dev = cuda.device(0).unwrap();
        let ctx = dev.context().unwrap();
        let stream = ctx.stream().unwrap();
        let kern = Ptq1CudaKernels::load(&ctx).unwrap();

        // 1. FWHT_1024 forward, inverse, and gdn_v_grouped permutation (k=6144, batch=2)
        let k = 6144_usize;
        let batch = 2_usize;
        let x: Vec<f32> = (0..batch * k)
            .map(|i| ((i as f32) * 0.031).sin() * 0.8)
            .collect();
        let signs: Vec<f32> = (0..k)
            .map(|i| if (i * 13 + 5) % 2 == 0 { 1.0 } else { -1.0 })
            .collect();

        let d_x = DeviceSlice::upload(&ctx, &x).unwrap();
        let d_signs = DeviceSlice::upload(&ctx, &signs).unwrap();
        let mut d_out = DeviceSlice::<f32>::zeroed(&ctx, batch * k).unwrap();

        for (mode, perm) in [
            (HadamardMode::Forward, None),
            (HadamardMode::ForwardGdnPerm, Some((128, 16, 3))),
        ] {
            kern.fwht_1024(&stream, &d_x, &d_signs, &mut d_out, k, batch, mode)
                .unwrap();
            let got = d_out.read_on(&stream).unwrap();
            for b in 0..batch {
                let want = hadamard_forward(&x[b * k..(b + 1) * k], &signs, perm).unwrap();
                let max_err = got[b * k..(b + 1) * k]
                    .iter()
                    .zip(&want)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(max_err < 1e-4, "fwht mode={mode:?} b={b} max_err={max_err}");
            }
        }
        kern.fwht_1024(
            &stream,
            &d_x,
            &d_signs,
            &mut d_out,
            k,
            batch,
            HadamardMode::Inverse,
        )
        .unwrap();
        let got_inv = d_out.read_on(&stream).unwrap();
        for b in 0..batch {
            let want = hadamard_inverse(&x[b * k..(b + 1) * k], &signs).unwrap();
            let max_err = got_inv[b * k..(b + 1) * k]
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(max_err < 1e-4, "fwht inverse b={b} max_err={max_err}");
        }

        // 2. PTQ1_0 GEMV for batch = 1..=4
        let rows = 37_usize;
        let k_g = 1024_usize;
        let mut raw_w = Vec::with_capacity(rows * (k_g / QK_PTQ1_0) * PTQ1_0_BLOCK_BYTES);
        for r in 0..rows {
            for blk_i in 0..(k_g / QK_PTQ1_0) {
                let mut v = [0.0_f32; QK_PTQ1_0];
                let sc = 0.25_f32 + 0.0625_f32 * ((r + blk_i) % 4) as f32;
                for (j, slot) in v.iter_mut().enumerate() {
                    let t = test_trit(r, blk_i, j);
                    *slot = t * sc;
                }
                raw_w.extend_from_slice(&quantize_block_ptq1_0(&v));
            }
        }
        let d_w = DeviceSlice::upload(&ctx, &raw_w).unwrap();
        for b_sz in [1_usize, 2, 3, 4, 16] {
            let xb: Vec<f32> = (0..b_sz * k_g)
                .map(|i| ((i as f32) * 0.113).cos() * 0.5)
                .collect();
            let d_xb = DeviceSlice::upload(&ctx, &xb).unwrap();
            let mut d_yb = DeviceSlice::<f32>::zeroed(&ctx, b_sz * rows).unwrap();
            kern.ptq1_0_gemv_b(&stream, &d_w, &d_xb, &mut d_yb, rows, k_g, b_sz)
                .unwrap();
            let got = d_yb.read_on(&stream).unwrap();
            // The DP4A kernel reads its input laid out by weight byte: built on the host.
            let d_xq8 = DeviceSlice::upload(&ctx, &byte_order_slots_ref(&xb, k_g, b_sz)).unwrap();
            let mut d_ydp = DeviceSlice::<f32>::zeroed(&ctx, b_sz * rows).unwrap();
            kern.ptq1_0_dp4a_gemv_b(&stream, &d_w, &d_xq8, &mut d_ydp, rows, k_g, b_sz)
                .unwrap();
            let got_dp = d_ydp.read_on(&stream).unwrap();
            for t in 0..b_sz {
                let want = ptq1_0_gemv_ref(&raw_w, rows, k_g, &xb[t * k_g..(t + 1) * k_g]).unwrap();
                let max_err = got[t * rows..(t + 1) * rows]
                    .iter()
                    .zip(&want)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    max_err < 1e-4,
                    "ptq1_0 batch={b_sz} t={t} max_err={max_err}"
                );
                let max_dp_err = got_dp[t * rows..(t + 1) * rows]
                    .iter()
                    .zip(&want)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    max_dp_err < 0.05,
                    "ptq1_0_dp4a batch={b_sz} t={t} max_dp_err={max_dp_err}"
                );
            }
        }

        // 2b. Coalesced PACK16 Tensor Core MMA (`n8` for B<=8, `n32` for B>8) vs f64 reference.
        //     Three row groups and up to three token tiles (one of them part full), so a
        //     kernel that mistook a tile for a row group would write the wrong rows.
        let rows_m = 192_usize;
        let mut raw_wm = Vec::with_capacity(rows_m * (k_g / QK_PTQ1_0) * PTQ1_0_BLOCK_BYTES);
        for r in 0..rows_m {
            for blk_i in 0..(k_g / QK_PTQ1_0) {
                let mut v = [0.0_f32; QK_PTQ1_0];
                let sc = 0.25_f32 + 0.0625_f32 * ((r + blk_i) % 4) as f32;
                for (j, slot) in v.iter_mut().enumerate() {
                    let t = test_trit(r, blk_i, j);
                    *slot = t * sc;
                }
                raw_wm.extend_from_slice(&quantize_block_ptq1_0(&v));
            }
        }
        let pack16 = super::super::ptq1::repack_ptq1_0_pack16(&raw_wm, rows_m, k_g).unwrap();
        let d_wp16 = DeviceSlice::upload(&ctx, &pack16).unwrap();
        //     Each token has its own size (a power of two, so the quantized values stay
        //     as they were and only the step moves): two tokens share a step only when
        //     they are a multiple of seven apart, so a step read from another token's
        //     place in a tile, or from the tile before, shows.
        let token_size = [1.0_f32, 0.25, 0.0625, 0.5, 0.125, 0.03125, 0.015_625];
        for b_sz in [1_usize, 2, 3, 4, 16, 32, 40, 64, 96] {
            let xb: Vec<f32> = (0..b_sz * k_g)
                .map(|i| ((i as f32) * 0.113).cos() * 0.5 * token_size[(i / k_g) % 7])
                .collect();
            let d_xb = DeviceSlice::upload(&ctx, &xb).unwrap();
            let mut d_xq8 = DeviceSlice::<u8>::zeroed(
                &ctx,
                Ptq1CudaKernels::pack16_x_bytes(k_g / QK_PTQ1_0, b_sz),
            )
            .unwrap();
            kern.quantize_x_ptq1(&stream, &d_xb, &mut d_xq8, k_g, b_sz)
                .unwrap();
            // The quantizer writes each slot in the PACK16 kernels' order, to the byte.
            assert_eq!(
                d_xq8.read_on(&stream).unwrap(),
                pack16_slots_ref(&xb, k_g, b_sz),
                "quantize_x_ptq1 batch={b_sz}"
            );
            let mut d_ymma = DeviceSlice::<f32>::zeroed(&ctx, b_sz * rows_m).unwrap();
            kern.ptq1_0_mma_pack16_b(&stream, &d_wp16, &d_xq8, &mut d_ymma, rows_m, k_g, b_sz)
                .unwrap();
            let got_mma = d_ymma.read_on(&stream).unwrap();
            let mut d_ysplit = DeviceSlice::<f32>::zeroed(&ctx, 8 * b_sz * rows_m).unwrap();
            let mut d_yauto = DeviceSlice::<f32>::zeroed(&ctx, b_sz * rows_m).unwrap();
            kern.ptq1_0_mma_pack16_auto_b(
                &stream,
                &d_wp16,
                &d_xq8,
                &mut d_yauto,
                &mut d_ysplit,
                rows_m,
                k_g,
                b_sz,
            )
            .unwrap();
            let got_auto = d_yauto.read_on(&stream).unwrap();
            for t in 0..b_sz {
                let want =
                    ptq1_0_gemv_ref(&raw_wm, rows_m, k_g, &xb[t * k_g..(t + 1) * k_g]).unwrap();
                let max_err = got_mma[t * rows_m..(t + 1) * rows_m]
                    .iter()
                    .zip(&want)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    max_err < 0.05,
                    "ptq1_0_mma_pack16 batch={b_sz} t={t} max_err={max_err}"
                );
                let max_auto = got_auto[t * rows_m..(t + 1) * rows_m]
                    .iter()
                    .zip(&want)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    max_auto < 0.05,
                    "ptq1_0_mma_pack16_auto batch={b_sz} t={t} max_auto={max_auto}"
                );
            }
            // 2c. Fused Gate+Up+SwiGLU MMA (`ptq1_0_mma_pack16_swiglu_b`) vs exact silu(want)*want.
            //     At every batch: the engine launches it for a decode batch (8 or fewer),
            //     and the launcher takes more, a tile of eight tokens to a row of CTAs.
            let mut d_ysw = DeviceSlice::<f32>::zeroed(&ctx, b_sz * rows_m).unwrap();
            kern.ptq1_0_mma_pack16_swiglu_b(
                &stream, &d_wp16, &d_wp16, &d_xq8, &mut d_ysw, rows_m, k_g, b_sz,
            )
            .unwrap();
            let got_sw = d_ysw.read_on(&stream).unwrap();
            // (i) Against the unfused GPU path on the SAME quantized input: the integer
            // block dots are exact, so only the f32 order of the per-block partial sums
            // may differ; the two must agree to f32 rounding of the largest output.
            let mut d_mid = DeviceSlice::<f32>::zeroed(&ctx, b_sz * rows_m).unwrap();
            kern.swiglu(&stream, &d_yauto, &d_yauto, &mut d_mid, b_sz * rows_m)
                .unwrap();
            let unfused = d_mid.read_on(&stream).unwrap();
            let scale_u = unfused.iter().fold(1.0_f32, |m, v| m.max(v.abs()));
            let max_fu = got_sw
                .iter()
                .zip(&unfused)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_fu <= 1e-5 * scale_u,
                "ptq1_0_mma_swiglu vs unfused batch={b_sz} max_err={max_fu} scale={scale_u}"
            );
            // (ii) Against the f64 reference: silu(w)*w magnifies the matmul's own error
            // by its slope |d/dw silu(w)*w| <= 2|w|+1, so the bound is the matmul's 0.05
            // times that slope at each output.
            for t in 0..b_sz {
                let want =
                    ptq1_0_gemv_ref(&raw_wm, rows_m, k_g, &xb[t * k_g..(t + 1) * k_g]).unwrap();
                for (&g, &w) in got_sw[t * rows_m..(t + 1) * rows_m].iter().zip(&want) {
                    let ref_sw = (w / (1.0 + (-w).exp())) * w;
                    let bound = 0.05 * (2.0 * w.abs() + 1.0) + 1e-3;
                    assert!(
                        (g - ref_sw).abs() <= bound,
                        "ptq1_0_mma_swiglu batch={b_sz} t={t} got={g} ref={ref_sw} w={w} bound={bound}"
                    );
                }
            }
        }

        // 2d. Fused FWHT_1024 + Q8_PTQ (`fwht_1024_quant_ptq1`) exact byte-for-byte match vs separate,
        //     and against the host's slot order, on an input with no two values alike in a block:
        //     for two tokens, and for twelve (every column of a tile, and a second tile).
        for fb in [batch, 12] {
            let rough: Vec<f32> = (0..fb * k).map(test_noise).collect();
            let d_rough = DeviceSlice::upload(&ctx, &rough).unwrap();
            for mode in [HadamardMode::Forward, HadamardMode::ForwardGdnPerm] {
                let q8_bytes = Ptq1CudaKernels::pack16_x_bytes(k / QK_PTQ1_0, fb);
                let mut d_rot = DeviceSlice::<f32>::zeroed(&ctx, fb * k).unwrap();
                let mut d_q8_sep = DeviceSlice::<u8>::zeroed(&ctx, q8_bytes).unwrap();
                let mut d_q8_fus = DeviceSlice::<u8>::zeroed(&ctx, q8_bytes).unwrap();
                kern.fwht_1024(&stream, &d_rough, &d_signs, &mut d_rot, k, fb, mode)
                    .unwrap();
                kern.quantize_x_ptq1(&stream, &d_rot, &mut d_q8_sep, k, fb)
                    .unwrap();
                kern.fwht_1024_quant_ptq1(&stream, &d_rough, &d_signs, &mut d_q8_fus, k, fb, mode)
                    .unwrap();
                let sep = d_q8_sep.read_on(&stream).unwrap();
                let fus = d_q8_fus.read_on(&stream).unwrap();
                assert_eq!(
                    sep, fus,
                    "fwht_1024_quant_ptq1 mode={mode:?} batch={fb} must be bit-identical!"
                );
                assert_eq!(
                    fus,
                    pack16_slots_ref(&d_rot.read_on(&stream).unwrap(), k, fb),
                    "fwht_1024_quant_ptq1 mode={mode:?} batch={fb} against the host's slot order"
                );
            }
        }

        // 2e. Fused add_rmsnorm exact match vs add_inplace + rmsnorm.
        let mut d_y_sep = DeviceSlice::upload(&ctx, &x).unwrap();
        let mut d_y_fus = DeviceSlice::upload(&ctx, &x).unwrap();
        let d_w_rms = DeviceSlice::upload(&ctx, &signs).unwrap();
        let mut d_out_sep = DeviceSlice::<f32>::zeroed(&ctx, batch * k).unwrap();
        let mut d_out_fus = DeviceSlice::<f32>::zeroed(&ctx, batch * k).unwrap();
        kern.add_inplace(&stream, &mut d_y_sep, &d_x, batch * k)
            .unwrap();
        kern.rmsnorm(&stream, &d_y_sep, &d_w_rms, &mut d_out_sep, k, 1e-6, batch)
            .unwrap();
        kern.add_rmsnorm(
            &stream,
            &mut d_y_fus,
            &d_x,
            &d_w_rms,
            &mut d_out_fus,
            k,
            1e-6,
            batch,
        )
        .unwrap();
        let err_arms = d_out_sep
            .read_on(&stream)
            .unwrap()
            .iter()
            .zip(d_out_fus.read_on(&stream).unwrap())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(err_arms < 1e-5, "add_rmsnorm max_err={err_arms}");

        // 3. Q4_0 GEMV + Coalesced Q4_PACK16 Tensor Core MMA for batch = 1, 4, 16 (MTP head weights)
        let mut raw_q4m = Vec::with_capacity(rows_m * (k_g / QK4_0) * Q4_0_BLOCK_BYTES);
        for r in 0..rows_m {
            for blk_i in 0..(k_g / QK4_0) {
                let scale_bits: u16 = 0x3400 + ((r + blk_i) % 4) as u16 * 0x0100;
                raw_q4m.extend_from_slice(&scale_bits.to_le_bytes());
                for j in 0..16_usize {
                    let lo = ((r * 3 + blk_i + j) & 0x0f) as u8;
                    let hi = ((r * 5 + blk_i * 2 + j + 7) & 0x0f) as u8;
                    raw_q4m.push(lo | (hi << 4));
                }
            }
        }
        let q4_p16 = super::super::ptq1::repack_q4_0_pack16(&raw_q4m, rows_m, k_g).unwrap();
        let d_q4p16 = DeviceSlice::upload(&ctx, &q4_p16).unwrap();
        for b_sz in [1_usize, 4, 16] {
            let xb: Vec<f32> = (0..b_sz * k_g)
                .map(|i| ((i as f32) * 0.073).sin() * 0.4)
                .collect();
            let d_xb = DeviceSlice::upload(&ctx, &xb).unwrap();
            let mut d_xq4 =
                DeviceSlice::<u8>::zeroed(&ctx, (k_g / QK4_0) * b_sz * Q8_Q4_SLOT_BYTES).unwrap();
            let mut d_yq4 = DeviceSlice::<f32>::zeroed(&ctx, b_sz * rows_m).unwrap();
            let mut d_sq4 = DeviceSlice::<f32>::zeroed(&ctx, 8 * b_sz * rows_m).unwrap();
            kern.quantize_x_q4(&stream, &d_xb, &mut d_xq4, k_g, b_sz)
                .unwrap();
            kern.q4_0_mma_pack16_auto_b(
                &stream, &d_q4p16, &d_xq4, &mut d_yq4, &mut d_sq4, rows_m, k_g, b_sz,
            )
            .unwrap();
            let got = d_yq4.read_on(&stream).unwrap();
            // The MMA path rounds x to int8 per 32-block (scale amax/127), so each output may
            // differ from the exact f64 dot by at most sum_b (amax_b/127/2) * sum_i |w_bi|,
            // plus f32 rounding of the result. That bound is derived per output, not picked.
            let nb_q4 = k_g / QK4_0;
            let row_bytes_q4 = nb_q4 * Q4_0_BLOCK_BYTES;
            for t in 0..b_sz {
                let x_t = &xb[t * k_g..(t + 1) * k_g];
                let want = q4_0_gemv_ref(&raw_q4m, rows_m, k_g, x_t).unwrap();
                for r in 0..rows_m {
                    let row = &raw_q4m[r * row_bytes_q4..(r + 1) * row_bytes_q4];
                    let mut bound = 0.0_f64;
                    for b in 0..nb_q4 {
                        let blk = &row[b * Q4_0_BLOCK_BYTES..(b + 1) * Q4_0_BLOCK_BYTES];
                        let d = f64::from(super::super::ptq1::f16_to_f32(u16::from_le_bytes([
                            blk[0], blk[1],
                        ])));
                        let w_abs: f64 = blk[2..]
                            .iter()
                            .map(|&q| {
                                f64::from((i16::from(q & 0x0f) - 8).unsigned_abs())
                                    + f64::from((i16::from(q >> 4) - 8).unsigned_abs())
                            })
                            .sum::<f64>()
                            * d.abs();
                        let amax = x_t[b * QK4_0..(b + 1) * QK4_0]
                            .iter()
                            .fold(0.0_f32, |m, v| m.max(v.abs()));
                        bound += f64::from(amax) / 127.0 / 2.0 * w_abs;
                    }
                    let bound = bound as f32 + 1e-4 * want[r].abs() + 1e-3;
                    let err = (got[t * rows_m + r] - want[r]).abs();
                    assert!(
                        err <= bound,
                        "q4_0_mma_pack16 batch={b_sz} t={t} r={r} err={err} bound={bound}"
                    );
                }
            }
        }

        // 3. Q4_0 GEMV for batch = 1..=4 (MTP head weights)
        let mut raw_q4 = Vec::with_capacity(rows * (k_g / QK4_0) * Q4_0_BLOCK_BYTES);
        for r in 0..rows {
            for blk_i in 0..(k_g / QK4_0) {
                let scale_bits: u16 = 0x3400 + ((r + blk_i) % 4) as u16 * 0x0100;
                raw_q4.extend_from_slice(&scale_bits.to_le_bytes());
                for j in 0..16_usize {
                    let lo = ((r * 3 + blk_i + j) & 0x0f) as u8;
                    let hi = ((r * 5 + blk_i * 2 + j + 7) & 0x0f) as u8;
                    raw_q4.push(lo | (hi << 4));
                }
            }
        }
        let d_q4 = DeviceSlice::upload(&ctx, &raw_q4).unwrap();
        for b_sz in [1_usize, 2, 3, 4, 16] {
            let xb: Vec<f32> = (0..b_sz * k_g)
                .map(|i| ((i as f32) * 0.073).sin() * 0.4)
                .collect();
            let d_xb = DeviceSlice::upload(&ctx, &xb).unwrap();
            let mut d_yb = DeviceSlice::<f32>::zeroed(&ctx, b_sz * rows).unwrap();
            kern.q4_0_gemv_b(&stream, &d_q4, &d_xb, &mut d_yb, rows, k_g, b_sz)
                .unwrap();
            let got = d_yb.read_on(&stream).unwrap();
            for t in 0..b_sz {
                let want = q4_0_gemv_ref(&raw_q4, rows, k_g, &xb[t * k_g..(t + 1) * k_g]).unwrap();
                let max_err = got[t * rows..(t + 1) * rows]
                    .iter()
                    .zip(&want)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(max_err < 1e-3, "q4_0 batch={b_sz} t={t} max_err={max_err}");
            }
        }
    }

    #[test]
    fn pack16_offsets_reach_four_gib_and_no_further() {
        let most = u32::MAX as usize;
        assert!(Ptq1CudaKernels::pack16_offsets_fit(0, 0));
        assert!(Ptq1CudaKernels::pack16_offsets_fit(most, most));
        #[cfg(target_pointer_width = "64")]
        {
            assert!(!Ptq1CudaKernels::pack16_offsets_fit(most + 1, 0));
            assert!(!Ptq1CudaKernels::pack16_offsets_fit(0, most + 1));
        }
    }

    /// The activation buffer of the `PACK16` kernels holds whole tiles of eight tokens,
    /// a part-full tile counted as one: the quantizers write and the weight kernels
    /// read by `ceil(batch / 8)` tiles a block, each of 1152 bytes.
    #[test]
    fn pack16_x_buffer_holds_whole_tiles() {
        assert_eq!(Ptq1CudaKernels::pack16_x_bytes(1, 1), 1152);
        assert_eq!(Ptq1CudaKernels::pack16_x_bytes(1, 8), 1152);
        assert_eq!(Ptq1CudaKernels::pack16_x_bytes(1, 9), 2304);
        assert_eq!(Ptq1CudaKernels::pack16_x_bytes(40, 16), 40 * 2 * 1152);
        assert_eq!(Ptq1CudaKernels::pack16_x_bytes(136, 128), 136 * 16 * 1152);
        assert_eq!(Ptq1CudaKernels::pack16_x_bytes(8, 0), 0);
    }

    /// A decode pass's split launches fit the device in one wave. A CTA that does not
    /// fit runs when the others are done, by itself, at the memory's latency: with 640
    /// CTAs where 630 fitted (54 registers a thread, 70 SMs of 65,536) the FFN down
    /// projection took 37 us a call against 31. The split rule and the decode kernel's
    /// registers are tuned to the RTX 5070 Ti; on a card with fewer SMs this fails and
    /// the rule wants another look.
    #[test]
    #[ignore = "requires a CUDA GPU (no memory to speak of): the JIT's register count"]
    fn cuda_decode_split_launches_fit_one_wave() {
        use crate::ffi::cuda::Cuda;

        // CUDA driver attribute numbers: the SMs, and the 32-bit registers of an SM.
        const SMS: i32 = 16;
        const REGISTERS_PER_SM: i32 = 82;
        // Ternary Bonsai 2.5 27B's projections that decode through the split kernel (rows, k):
        // FFN down, the GDN layers' three, attention's q with its gate, attention's k and v.
        const SHAPES: [(usize, usize); 6] = [
            (5120, 17408),
            (10240, 5120),
            (5120, 5120),
            (6144, 5120),
            (12288, 5120),
            (1024, 5120),
        ];

        let cuda = Cuda::load().unwrap();
        let dev = cuda.device(0).unwrap();
        let ctx = dev.context().unwrap();
        let kern = Ptq1CudaKernels::load(&ctx).unwrap();
        let name = PTQ1_ENTRIES[PTQ1_MMA_PACK16_N8].name;
        let regs = kern
            .registers()
            .unwrap()
            .into_iter()
            .find(|(n, _)| *n == name)
            .unwrap()
            .1;
        // The kernel's CTA is 128 threads.
        let an_sm = dev.attribute(REGISTERS_PER_SM).unwrap() / (128 * regs);
        let fit = usize::try_from(dev.attribute(SMS).unwrap() * an_sm).unwrap();
        println!("{name}: {regs} registers a thread, {an_sm} CTAs an SM, {fit} at once");
        for (rows, k) in SHAPES {
            let ctas = rows.div_ceil(64) * Ptq1CudaKernels::pack16_split_k(rows, k);
            assert!(
                ctas <= fit,
                "{rows}x{k}: {ctas} CTAs where {fit} fit at once ({regs} registers a thread)"
            );
        }
    }

    #[test]
    #[ignore = "microbenchmark: prints real RTX 5070 Ti GB/s for PTQ1_0, Q4_0, FWHT, and GDN"]
    fn cuda_bonsai_kernel_bandwidth_profile() {
        use super::super::cuda_bonsai_attn::BonsaiAttnCudaKernels;
        use crate::ffi::cuda::Cuda;
        use std::time::Instant;

        let cuda = Cuda::load().unwrap();
        let dev = cuda.device(0).unwrap();
        let ctx = dev.context().unwrap();
        let stream = ctx.stream().unwrap();
        let ptq = Ptq1CudaKernels::load(&ctx).unwrap();
        let attn = BonsaiAttnCudaKernels::load(&ctx).unwrap();

        for (name, rows, k) in [
            ("ffn_gate", 17408_usize, 5120_usize),
            ("ffn_down", 5120, 17408),
            ("lm_head", 248320, 5120),
        ] {
            let bytes = rows * (k / QK_PTQ1_0) * PTQ1_0_BLOCK_BYTES;
            // Non-zero pseudo-random bytes so sm_lut0 bank conflicts reflect real GGUF weights.
            let rand_w: Vec<u8> = (0..bytes)
                .map(|i| ((i.wrapping_mul(1103515245).wrapping_add(12345)) >> 16) as u8)
                .collect();
            let d_w = DeviceSlice::upload(&ctx, &rand_w).unwrap();
            let d_x = DeviceSlice::<f32>::zeroed(&ctx, 16 * k).unwrap();
            let mut d_xq8 =
                DeviceSlice::<u8>::zeroed(&ctx, (k / QK_PTQ1_0) * 16 * Q8_PTQ_SLOT_BYTES).unwrap();
            let mut d_y = DeviceSlice::<f32>::zeroed(&ctx, 16 * rows).unwrap();
            for b in [1_usize, 4, 16] {
                ptq.quantize_x_ptq1(&stream, &d_x, &mut d_xq8, k, b)
                    .unwrap();
                for _ in 0..5 {
                    ptq.ptq1_0_dp4a_gemv_b(&stream, &d_w, &d_xq8, &mut d_y, rows, k, b)
                        .unwrap();
                }
                stream.synchronize().unwrap();
                let iters = 20;
                let t0 = Instant::now();
                for _ in 0..iters {
                    ptq.ptq1_0_dp4a_gemv_b(&stream, &d_w, &d_xq8, &mut d_y, rows, k, b)
                        .unwrap();
                }
                stream.synchronize().unwrap();
                let ms = t0.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);
                let gbps = (bytes as f64) / (ms * 1e6);
                println!("DP4A-R {name:8} [{rows}x{k}] B={b:2}: {ms:.3} ms | {gbps:.1} GB/s");
            }
        }
        // Measure Q4_0 GEMV (blk.64 MTP) + quantize_x_ptq1 + f32_gemv_b + rmsnorm.
        let q4_bytes = 17408 * (5120 / QK4_0) * Q4_0_BLOCK_BYTES;
        let d_q4 = DeviceSlice::<u8>::zeroed(&ctx, q4_bytes).unwrap();
        let d_x5 = DeviceSlice::<f32>::zeroed(&ctx, 16 * 5120).unwrap();
        let mut d_y17 = DeviceSlice::<f32>::zeroed(&ctx, 16 * 17408).unwrap();
        ptq.q4_0_gemv_b(&stream, &d_q4, &d_x5, &mut d_y17, 17408, 5120, 1)
            .unwrap();
        stream.synchronize().unwrap();
        let t0 = Instant::now();
        for _ in 0..20 {
            ptq.q4_0_gemv_b(&stream, &d_q4, &d_x5, &mut d_y17, 17408, 5120, 1)
                .unwrap();
        }
        stream.synchronize().unwrap();
        let q4_ms = t0.elapsed().as_secs_f64() * 1000.0 / 20.0;
        println!(
            "Q4_0   ffn_gate [17408x5120] B= 1: {q4_ms:.3} ms | {:.1} GB/s",
            (q4_bytes as f64) / (q4_ms * 1e6)
        );

        let mut d_xq =
            DeviceSlice::<u8>::zeroed(&ctx, (17408 / QK_PTQ1_0) * 16 * Q8_PTQ_SLOT_BYTES).unwrap();
        let d_x17_q = DeviceSlice::<f32>::zeroed(&ctx, 16 * 17408).unwrap();
        for b in [1_usize, 4, 16] {
            ptq.quantize_x_ptq1(&stream, &d_x17_q, &mut d_xq, 17408, b)
                .unwrap();
            stream.synchronize().unwrap();
            let t0 = Instant::now();
            for _ in 0..256 {
                ptq.quantize_x_ptq1(&stream, &d_x17_q, &mut d_xq, 17408, b)
                    .unwrap();
            }
            stream.synchronize().unwrap();
            println!(
                "QuantX 17408 x256 B={b:2}: {:.3} ms",
                t0.elapsed().as_secs_f64() * 1000.0
            );
        }
        // Also measure FWHT_1024 + GDN step_tiled.
        let d_x17 = DeviceSlice::<f32>::zeroed(&ctx, 16 * 17408).unwrap();
        let d_s17 = DeviceSlice::<f32>::zeroed(&ctx, 17408).unwrap();
        let mut d_o17 = DeviceSlice::<f32>::zeroed(&ctx, 16 * 17408).unwrap();
        for b in [1_usize, 4, 16] {
            ptq.fwht_1024(
                &stream,
                &d_x17,
                &d_s17,
                &mut d_o17,
                17408,
                b,
                HadamardMode::Forward,
            )
            .unwrap();
            stream.synchronize().unwrap();
            let t0 = Instant::now();
            for _ in 0..64 {
                ptq.fwht_1024(
                    &stream,
                    &d_x17,
                    &d_s17,
                    &mut d_o17,
                    17408,
                    b,
                    HadamardMode::Forward,
                )
                .unwrap();
            }
            stream.synchronize().unwrap();
            println!(
                "FWHT 17408 x64 B={b:2}: {:.3} ms",
                t0.elapsed().as_secs_f64() * 1000.0
            );
        }
        let mut st = DeviceSlice::<f32>::zeroed(&ctx, 48 * 128 * 128).unwrap();
        let q = DeviceSlice::<f32>::zeroed(&ctx, 16 * 128).unwrap();
        let k = DeviceSlice::<f32>::zeroed(&ctx, 16 * 128).unwrap();
        let v = DeviceSlice::<f32>::zeroed(&ctx, 48 * 128).unwrap();
        let dec = DeviceSlice::<f32>::zeroed(&ctx, 48).unwrap();
        let bet = DeviceSlice::<f32>::zeroed(&ctx, 48).unwrap();
        let mut y = DeviceSlice::<f32>::zeroed(&ctx, 48 * 128).unwrap();
        attn.gdn_step_tiled(
            &stream, &mut st, &q, &k, &v, &dec, &bet, &mut y, 16, 48, 128,
        )
        .unwrap();
        stream.synchronize().unwrap();
        let t0 = Instant::now();
        for _ in 0..48 {
            attn.gdn_step_tiled(
                &stream, &mut st, &q, &k, &v, &dec, &bet, &mut y, 16, 48, 128,
            )
            .unwrap();
        }
        stream.synchronize().unwrap();
        println!(
            "GDN step_tiled x48 (1 tok): {:.3} ms",
            t0.elapsed().as_secs_f64() * 1000.0
        );
    }

    #[test]
    #[ignore = "microbenchmark: exact 64-layer stage breakdown inside CUDA graphs on RTX 5070 Ti"]
    fn cuda_bonsai_stage_breakdown() {
        use super::super::cuda::GdnCudaKernels;
        use super::super::cuda_bonsai_attn::{
            ARGMAX_STAGE1_BLOCKS, BONSAI_KV_Q4_ROW_BYTES, BonsaiAttnCudaKernels,
            rope_inv_freq_f64_bytes,
        };
        use crate::ffi::cuda::Cuda;
        use std::time::Instant;

        let cuda = Cuda::load().unwrap();
        let dev = cuda.device(0).unwrap();
        let ctx = dev.context().unwrap();
        let stream = ctx.stream().unwrap();
        let ptq = Ptq1CudaKernels::load(&ctx).unwrap();
        let attn = BonsaiAttnCudaKernels::load(&ctx).unwrap();
        let gdn = GdnCudaKernels::load(&ctx).unwrap();

        let bench_graph = |label: &str, f: &mut dyn FnMut(&Stream)| {
            let g = stream
                .capture(|s| {
                    f(s);
                    Ok(())
                })
                .unwrap();
            for _ in 0..3 {
                g.launch(&stream).unwrap();
            }
            stream.synchronize().unwrap();
            let iters = 10_u32;
            let t0 = Instant::now();
            for _ in 0..iters {
                g.launch(&stream).unwrap();
            }
            stream.synchronize().unwrap();
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);
            println!("{label:44}: {ms:7.3} ms");
            ms
        };

        // Shared random weight buffer big enough for lm_head [248320 x 5120] (~278 MiB)
        let mk_w = |rows: usize, k: usize| {
            let bytes = rows * (k / QK_PTQ1_0) * PTQ1_0_BLOCK_BYTES;
            let raw: Vec<u8> = (0..bytes)
                .map(|i| ((i.wrapping_mul(1103515245).wrapping_add(12345)) >> 16) as u8)
                .collect();
            DeviceSlice::upload(&ctx, &raw).unwrap()
        };
        let w_10240_5120 = mk_w(10240, 5120);
        let w_6144_5120 = mk_w(6144, 5120);
        let w_5120_6144 = mk_w(5120, 6144);
        let w_12288_5120 = mk_w(12288, 5120);
        let w_1024_5120 = mk_w(1024, 5120);
        let w_17408_5120 = mk_w(17408, 5120);
        let w_5120_17408 = mk_w(5120, 17408);
        let w_lm = mk_w(248320, 5120);

        let mut d_xq8 =
            DeviceSlice::<u8>::zeroed(&ctx, (17408 / QK_PTQ1_0) * 32 * Q8_PTQ_SLOT_BYTES).unwrap();
        let d_h = DeviceSlice::<f32>::zeroed(&ctx, 32 * 5120).unwrap();
        let mut d_h_mut = DeviceSlice::<f32>::zeroed(&ctx, 32 * 5120).unwrap();
        let mut d_norm = DeviceSlice::<f32>::zeroed(&ctx, 32 * 5120).unwrap();
        let d_w5 = DeviceSlice::<f32>::zeroed(&ctx, 5120).unwrap();
        let d_s5 = DeviceSlice::<f32>::zeroed(&ctx, 5120).unwrap();
        let d_s6 = DeviceSlice::<f32>::zeroed(&ctx, 6144).unwrap();
        let d_s17 = DeviceSlice::<f32>::zeroed(&ctx, 17408).unwrap();
        let mut d_rot5 = DeviceSlice::<f32>::zeroed(&ctx, 32 * 5120).unwrap();
        let mut d_rot6 = DeviceSlice::<f32>::zeroed(&ctx, 32 * 6144).unwrap();
        let mut d_rot17 = DeviceSlice::<f32>::zeroed(&ctx, 32 * 17408).unwrap();
        let mut d_y = DeviceSlice::<f32>::zeroed(&ctx, 32 * 248320).unwrap();
        let d_fg = DeviceSlice::<f32>::zeroed(&ctx, 32 * 17408).unwrap();
        let d_fu = DeviceSlice::<f32>::zeroed(&ctx, 32 * 17408).unwrap();
        let mut d_fm = DeviceSlice::<f32>::zeroed(&ctx, 32 * 17408).unwrap();
        let d_proj = DeviceSlice::<f32>::zeroed(&ctx, 32 * 5120).unwrap();

        // GDN buffers (batched zero-copy)
        let w_ab = DeviceSlice::<f32>::zeroed(&ctx, 48 * 5120).unwrap();
        let d_a48 = DeviceSlice::<f32>::zeroed(&ctx, 48).unwrap();
        let mut d_dec_b = DeviceSlice::<f32>::zeroed(&ctx, 32 * 48).unwrap();
        let mut d_bet_b = DeviceSlice::<f32>::zeroed(&ctx, 32 * 48).unwrap();
        let d_qkv_b = DeviceSlice::<f32>::zeroed(&ctx, 32 * 10240).unwrap();
        let d_z_b = DeviceSlice::<f32>::zeroed(&ctx, 32 * 6144).unwrap();
        let mut d_conv_b = DeviceSlice::<f32>::zeroed(&ctx, 32 * 10240).unwrap();
        let mut d_qn_b = DeviceSlice::<f32>::zeroed(&ctx, 32 * 2048).unwrap();
        let mut d_kn_b = DeviceSlice::<f32>::zeroed(&ctx, 32 * 2048).unwrap();
        let mut d_y_b = DeviceSlice::<f32>::zeroed(&ctx, 32 * 6144).unwrap();
        let mut d_aout = DeviceSlice::<f32>::zeroed(&ctx, 32 * 6144).unwrap();
        let d_conv_w = DeviceSlice::<f32>::zeroed(&ctx, 10240 * 4).unwrap();
        let d_snorm = DeviceSlice::<f32>::zeroed(&ctx, 128).unwrap();
        let mut d_chist = DeviceSlice::<f32>::zeroed(&ctx, 3 * 10240).unwrap();
        let mut d_chist_snap = DeviceSlice::<f32>::zeroed(&ctx, 3 * 10240).unwrap();
        let mut d_ssm = DeviceSlice::<f32>::zeroed(&ctx, 48 * 128 * 128).unwrap();
        let mut d_ssm_snap = DeviceSlice::<f32>::zeroed(&ctx, 48 * 128 * 128).unwrap();
        let mut d_rqkv = DeviceSlice::<f32>::zeroed(&ctx, 3 * 10240).unwrap();
        let mut d_rdec = DeviceSlice::<f32>::zeroed(&ctx, 3 * 48).unwrap();
        let mut d_rbet = DeviceSlice::<f32>::zeroed(&ctx, 3 * 48).unwrap();

        // Full-attn buffers (max_seq = 2048, pos = 512)
        let max_seq = 2048_usize;
        let d_pos = DeviceSlice::upload(&ctx, &[512_u32]).unwrap();
        let inv_f = DeviceSlice::upload(&ctx, &rope_inv_freq_f64_bytes(64, 1e7)).unwrap();
        let d_qfull = DeviceSlice::<f32>::zeroed(&ctx, 32 * 12288).unwrap();
        let d_qnorm = DeviceSlice::<f32>::zeroed(&ctx, 256).unwrap();
        let mut d_qb = DeviceSlice::<f32>::zeroed(&ctx, 32 * 6144).unwrap();
        let mut d_gb = DeviceSlice::<f32>::zeroed(&ctx, 32 * 6144).unwrap();
        let d_kr = DeviceSlice::<f32>::zeroed(&ctx, 32 * 1024).unwrap();
        let d_vr = DeviceSlice::<f32>::zeroed(&ctx, 32 * 1024).unwrap();
        let mut d_kkv =
            DeviceSlice::<u8>::zeroed(&ctx, 4 * max_seq * BONSAI_KV_Q4_ROW_BYTES).unwrap();
        let mut d_vkv =
            DeviceSlice::<u8>::zeroed(&ctx, 4 * max_seq * BONSAI_KV_Q4_ROW_BYTES).unwrap();
        let mut d_pm = DeviceSlice::<f32>::zeroed(&ctx, 32 * 24 * 16).unwrap();
        let mut d_pl = DeviceSlice::<f32>::zeroed(&ctx, 32 * 24 * 16).unwrap();
        let mut d_po = DeviceSlice::<f32>::zeroed(&ctx, 32 * 24 * 16 * 256).unwrap();
        let mut d_amv = DeviceSlice::<f32>::zeroed(&ctx, 4 * ARGMAX_STAGE1_BLOCKS).unwrap();
        let mut d_ami = DeviceSlice::<u32>::zeroed(&ctx, 4 * ARGMAX_STAGE1_BLOCKS).unwrap();
        let mut d_amo = DeviceSlice::<u32>::zeroed(&ctx, 4).unwrap();

        let _ = gdn;
        let mut d_split = DeviceSlice::<f32>::zeroed(&ctx, 8 * 32 * 10240).unwrap();
        // Per-shape PACK16 MMA Split-K GB/s diagnostic
        for (name, w, rows, k) in [
            ("attn_k   ", &w_1024_5120, 1024_usize, 5120_usize),
            ("ssm_out  ", &w_5120_6144, 5120, 6144),
            ("attn_gate", &w_6144_5120, 6144, 5120),
            ("attn_qkv ", &w_10240_5120, 10240, 5120),
            ("ffn_gate ", &w_17408_5120, 17408, 5120),
            ("ffn_down ", &w_5120_17408, 5120, 17408),
            ("lm_head  ", &w_lm, 248320, 5120),
        ] {
            let bytes = (rows * (k / QK_PTQ1_0) * PTQ1_0_BLOCK_BYTES) as f64;
            let sk = Ptq1CudaKernels::pack16_split_k(rows, k);
            for b in [1_usize, 4, 16, 32] {
                let g = stream
                    .capture(|s| {
                        for _ in 0..10 {
                            ptq.ptq1_0_mma_pack16_auto_b(
                                s,
                                w,
                                &d_xq8,
                                &mut d_y,
                                &mut d_split,
                                rows,
                                k,
                                b,
                            )
                            .unwrap();
                        }
                        Ok(())
                    })
                    .unwrap();
                g.launch(&stream).unwrap();
                stream.synchronize().unwrap();
                let t0 = Instant::now();
                for _ in 0..5 {
                    g.launch(&stream).unwrap();
                }
                stream.synchronize().unwrap();
                let ms = t0.elapsed().as_secs_f64() * 1000.0 / 50.0;
                println!(
                    "MMA-SK{sk} {name} [{rows:6}x{k:5}] B={b:2}: {ms:6.3} ms | {:6.1} GB/s",
                    bytes / (ms * 1e6)
                );
            }
        }
        for (b, rec) in [(1_usize, false), (4, true), (16, false), (32, false)] {
            println!("\n=== BATCH={b} record_spec={rec} (PACK16 Split-K MMA + Fused GDN) ===");
            let t_gemv = bench_graph("1. All 64L PTQ1_0 Split-K MMA (no lm_head)", &mut |s| {
                for _ in 0..48 {
                    ptq.ptq1_0_mma_pack16_auto_b(
                        s,
                        &w_10240_5120,
                        &d_xq8,
                        &mut d_y,
                        &mut d_split,
                        10240,
                        5120,
                        b,
                    )
                    .unwrap();
                    ptq.ptq1_0_mma_pack16_auto_b(
                        s,
                        &w_6144_5120,
                        &d_xq8,
                        &mut d_y,
                        &mut d_split,
                        6144,
                        5120,
                        b,
                    )
                    .unwrap();
                    ptq.ptq1_0_mma_pack16_auto_b(
                        s,
                        &w_5120_6144,
                        &d_xq8,
                        &mut d_y,
                        &mut d_split,
                        5120,
                        6144,
                        b,
                    )
                    .unwrap();
                }
                for _ in 0..16 {
                    ptq.ptq1_0_mma_pack16_auto_b(
                        s,
                        &w_12288_5120,
                        &d_xq8,
                        &mut d_y,
                        &mut d_split,
                        12288,
                        5120,
                        b,
                    )
                    .unwrap();
                    ptq.ptq1_0_mma_pack16_auto_b(
                        s,
                        &w_1024_5120,
                        &d_xq8,
                        &mut d_y,
                        &mut d_split,
                        1024,
                        5120,
                        b,
                    )
                    .unwrap();
                    ptq.ptq1_0_mma_pack16_auto_b(
                        s,
                        &w_1024_5120,
                        &d_xq8,
                        &mut d_y,
                        &mut d_split,
                        1024,
                        5120,
                        b,
                    )
                    .unwrap();
                    ptq.ptq1_0_mma_pack16_auto_b(
                        s,
                        &w_5120_6144,
                        &d_xq8,
                        &mut d_y,
                        &mut d_split,
                        5120,
                        6144,
                        b,
                    )
                    .unwrap();
                }
                for _ in 0..64 {
                    ptq.ptq1_0_mma_pack16_auto_b(
                        s,
                        &w_17408_5120,
                        &d_xq8,
                        &mut d_y,
                        &mut d_split,
                        17408,
                        5120,
                        b,
                    )
                    .unwrap();
                    ptq.ptq1_0_mma_pack16_auto_b(
                        s,
                        &w_17408_5120,
                        &d_xq8,
                        &mut d_y,
                        &mut d_split,
                        17408,
                        5120,
                        b,
                    )
                    .unwrap();
                    ptq.ptq1_0_mma_pack16_auto_b(
                        s,
                        &w_5120_17408,
                        &d_xq8,
                        &mut d_y,
                        &mut d_split,
                        5120,
                        17408,
                        b,
                    )
                    .unwrap();
                }
            });
            let t_lm = if b <= 4 {
                bench_graph("2. LM head [248320x5120] MMA + argmax", &mut |s| {
                    ptq.ptq1_0_mma_pack16_b(s, &w_lm, &d_xq8, &mut d_y, 248320, 5120, b)
                        .unwrap();
                    attn.argmax(s, &d_y, &mut d_amv, &mut d_ami, &mut d_amo, 248320, b)
                        .unwrap();
                })
            } else {
                0.0
            };
            let t_norm = bench_graph("3. 129x rmsnorm + 64x swiglu + 128x add", &mut |s| {
                for _ in 0..129 {
                    ptq.rmsnorm(s, &d_h, &d_w5, &mut d_norm, 5120, 1e-6, b)
                        .unwrap();
                }
                for _ in 0..64 {
                    ptq.swiglu(s, &d_fg, &d_fu, &mut d_fm, b * 17408).unwrap();
                }
                for _ in 0..128 {
                    ptq.add_inplace(s, &mut d_h_mut, &d_proj, b * 5120).unwrap();
                }
            });
            let t_fwht = bench_graph("4. All FWHT_1024 + QuantX (257x each)", &mut |s| {
                for _ in 0..129 {
                    ptq.fwht_1024(
                        s,
                        &d_norm,
                        &d_s5,
                        &mut d_rot5,
                        5120,
                        b,
                        HadamardMode::Forward,
                    )
                    .unwrap();
                    ptq.quantize_x_ptq1(s, &d_rot5, &mut d_xq8, 5120, b)
                        .unwrap();
                }
                for _ in 0..64 {
                    ptq.fwht_1024(
                        s,
                        &d_aout,
                        &d_s6,
                        &mut d_rot6,
                        6144,
                        b,
                        HadamardMode::ForwardGdnPerm,
                    )
                    .unwrap();
                    ptq.quantize_x_ptq1(s, &d_rot6, &mut d_xq8, 6144, b)
                        .unwrap();
                }
                for _ in 0..64 {
                    ptq.fwht_1024(
                        s,
                        &d_fm,
                        &d_s17,
                        &mut d_rot17,
                        17408,
                        b,
                        HadamardMode::Forward,
                    )
                    .unwrap();
                    ptq.quantize_x_ptq1(s, &d_rot17, &mut d_xq8, 17408, b)
                        .unwrap();
                }
            });
            let t_ab = bench_graph("5. 48x FUSED alpha/beta/decay", &mut |s| {
                for _ in 0..48 {
                    attn.gdn_alpha_beta_decay(
                        s,
                        &w_ab,
                        &w_ab,
                        &d_norm,
                        &d_a48,
                        &d_a48,
                        &mut d_dec_b,
                        &mut d_bet_b,
                        48,
                        5120,
                        b,
                    )
                    .unwrap();
                    if rec && b > 1 {
                        attn.copy_f32(s, &mut d_rdec, &d_dec_b, 0, 48, (b - 1) * 48)
                            .unwrap();
                        attn.copy_f32(s, &mut d_rbet, &d_bet_b, 0, 48, (b - 1) * 48)
                            .unwrap();
                    }
                }
            });
            let t_gdn = bench_graph("6. 48x FUSED batched GDN (4 launches)", &mut |s| {
                let mode = if rec {
                    crate::gdn::cuda_bonsai_attn::GdnRecMode::RecordSpec
                } else {
                    crate::gdn::cuda_bonsai_attn::GdnRecMode::Normal
                };
                for _ in 0..48 {
                    attn.gdn_conv_silu_batch(
                        s,
                        &d_qkv_b,
                        &mut d_chist,
                        &d_conv_w,
                        &mut d_conv_b,
                        &mut d_chist_snap,
                        &mut d_rqkv,
                        10240,
                        b,
                        mode,
                    )
                    .unwrap();
                    attn.gdn_qk_l2norm_batch(
                        s,
                        &d_conv_b,
                        &mut d_qn_b,
                        &mut d_kn_b,
                        10240,
                        16,
                        128,
                        1e-6,
                        0.088388,
                        b,
                    )
                    .unwrap();
                    attn.gdn_step_tiled_batch(
                        s,
                        &mut d_ssm,
                        &mut d_ssm_snap,
                        &d_qn_b,
                        &d_kn_b,
                        &d_conv_b,
                        &d_dec_b,
                        &d_bet_b,
                        &mut d_y_b,
                        10240,
                        16,
                        48,
                        128,
                        b,
                        mode,
                    )
                    .unwrap();
                    attn.gdn_norm_gate_batch(
                        s,
                        &d_y_b,
                        &d_z_b,
                        &d_snorm,
                        &mut d_aout,
                        48,
                        128,
                        1e-6,
                        b,
                    )
                    .unwrap();
                }
            });
            let t_attn = bench_graph("7. 16x FullAttn (rope+kv_write+gqa512)", &mut |s| {
                for _ in 0..16 {
                    attn.q_split_norm_rope(
                        s, &d_qfull, &d_qnorm, &inv_f, &mut d_qb, &mut d_gb, 24, 256, 64, &d_pos,
                        1e-6, b,
                    )
                    .unwrap();
                    attn.kv_norm_rope_q4_write(
                        s, &d_kr, &d_vr, &d_qnorm, &inv_f, &mut d_kkv, &mut d_vkv, 4, 256, 64,
                        &d_pos, max_seq, 1e-6, b,
                    )
                    .unwrap();
                    attn.gqa_q4_gated(
                        s,
                        &d_qb,
                        &d_kkv,
                        &d_vkv,
                        &d_gb,
                        &mut d_pm,
                        &mut d_pl,
                        &mut d_po,
                        &mut d_aout,
                        24,
                        4,
                        256,
                        &d_pos,
                        max_seq,
                        16,
                        b,
                    )
                    .unwrap();
                }
            });
            let sum = t_gemv + t_lm + t_norm + t_fwht + t_ab + t_gdn + t_attn;
            println!(
                "TOTAL SUM (B={b:2})                           : {sum:7.3} ms ({:.1} tok/s @ B={b})",
                (b as f64) * 1000.0 / sum
            );
        }
    }

    /// A warp's 32 lane sums as `shfl.sync.bfly` 16, 8, 4, 2, 1 apart leaves them in lane 0.
    fn arms_lane_tree(mut p: [f32; 32]) -> f32 {
        for d in [16_usize, 8, 4, 2, 1] {
            let q = p;
            for (l, v) in p.iter_mut().enumerate() {
                *v = q[l] + q[l ^ d];
            }
        }
        p[0]
    }

    /// One row of `bonsai_add_rmsnorm_f32` in the kernel's own order: the residual sums,
    /// then the normed outputs.
    fn arms_host_row(y: &[f32], x: &[f32], w: &[f32], eps: f32) -> (Vec<f32>, Vec<f32>) {
        let dim = y.len();
        let sum: Vec<f32> = y.iter().zip(x).map(|(a, b)| a + b).collect();
        let mut warps = [0.0_f32; 8];
        for (wi, slot) in warps.iter_mut().enumerate() {
            let mut p = [0.0_f32; 32];
            for (l, acc) in p.iter_mut().enumerate() {
                let mut i = wi * 32 + l;
                while i < dim / 4 {
                    for c in 4 * i..4 * i + 4 {
                        *acc = sum[c].mul_add(sum[c], *acc);
                    }
                    i += 256;
                }
            }
            *slot = arms_lane_tree(p);
        }
        let total = warps[1..].iter().fold(warps[0], |s, v| s + v);
        let scale = 1.0 / (total / dim as f32 + eps).sqrt();
        let out = sum.iter().zip(w).map(|(s, wi)| (s * scale) * wi).collect();
        (sum, out)
    }

    #[test]
    #[ignore = "requires free CUDA GPU; run explicitly after evals finish"]
    fn cuda_add_rmsnorm_matches_the_host_bit_for_bit() {
        use crate::ffi::cuda::Cuda;

        let cuda = Cuda::load().unwrap();
        let dev = cuda.device(0).unwrap();
        let ctx = dev.context().unwrap();
        let stream = ctx.stream().unwrap();
        let kern = Ptq1CudaKernels::load(&ctx).unwrap();

        let mut seed = 0x0a11_ce55_u32;
        let mut noise = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / 8_388_608.0 - 1.0
        };
        const MARGIN: f32 = 7.0;
        let eps = 1e-6_f32;
        for (dim, batch) in [
            (5120_usize, 1_usize),
            (5120, 8),
            (5120, 37),
            (5120, 64),
            (5120, 65),
            (1024, 3),
            (4096, 5),
            (5124, 2),
            (8, 2),
            (2052, 9),
            (6144, 3),
        ] {
            let what = format!("{dim} wide, {batch} rows");
            let n = batch * dim;
            let y: Vec<f32> = (0..n).map(|_| 3.0 * noise()).collect();
            let x: Vec<f32> = (0..n).map(|_| noise()).collect();
            let w: Vec<f32> = (0..dim).map(|_| 2.0 * noise()).collect();
            let mut want_sum = Vec::with_capacity(n);
            let mut want_out = Vec::with_capacity(n);
            for (yr, xr) in y.chunks(dim).zip(x.chunks(dim)) {
                let (s, o) = arms_host_row(yr, xr, &w, eps);
                want_sum.extend(s);
                want_out.extend(o);
            }
            let room = n + 64;
            let mut y_room = y.clone();
            y_room.resize(room, MARGIN);
            let mut d_y = DeviceSlice::upload(&ctx, &y_room).unwrap();
            let d_x = DeviceSlice::upload(&ctx, &x).unwrap();
            let d_w = DeviceSlice::upload(&ctx, &w).unwrap();
            let mut d_out = DeviceSlice::upload(&ctx, &vec![MARGIN; room]).unwrap();
            kern.add_rmsnorm(&stream, &mut d_y, &d_x, &d_w, &mut d_out, dim, eps, batch)
                .unwrap();
            for (name, got, want) in [
                (
                    "the residual sums",
                    d_y.read_on(&stream).unwrap(),
                    &want_sum,
                ),
                (
                    "the normed outputs",
                    d_out.read_on(&stream).unwrap(),
                    &want_out,
                ),
            ] {
                let at = (0..n).find(|&i| got[i].to_bits() != want[i].to_bits());
                assert_eq!(
                    at.map(|i| (i / dim, i % dim, got[i], want[i])),
                    None,
                    "{what}: {name}: first row, column, the kernel's value, the host's"
                );
                assert!(
                    got[n..].iter().all(|v| v.to_bits() == MARGIN.to_bits()),
                    "{what}: {name}: a store past the rows"
                );
            }
            // The norm took real sums: the outputs are not the sums times one number a column.
            assert!(
                want_out.iter().any(|v| *v != 0.0),
                "{what}: all outputs zero"
            );
        }
    }

    #[test]
    #[ignore = "requires free CUDA GPU; run explicitly after evals finish"]
    fn cuda_fwht_1024_quant_matches_reference_bit_for_bit() {
        use crate::ffi::cuda::Cuda;

        let cuda = Cuda::load().unwrap();
        let dev = cuda.device(0).unwrap();
        let ctx = dev.context().unwrap();
        let stream = ctx.stream().unwrap();
        let kern = Ptq1CudaKernels::load(&ctx).unwrap();

        const MARGIN: u8 = 0xA5;
        for (k, batch, mode) in [
            (1024_usize, 1_usize, HadamardMode::Forward),
            (1024, 9, HadamardMode::Forward),
            (5120, 1, HadamardMode::Forward),
            (5120, 8, HadamardMode::Forward),
            (5120, 9, HadamardMode::Forward),
            (5120, 37, HadamardMode::Forward),
            (5120, 128, HadamardMode::Forward),
            (6144, 1, HadamardMode::Forward),
            (6144, 1, HadamardMode::ForwardGdnPerm),
            (6144, 9, HadamardMode::ForwardGdnPerm),
            (6144, 37, HadamardMode::ForwardGdnPerm),
            (6144, 128, HadamardMode::ForwardGdnPerm),
            (17408, 1, HadamardMode::Forward),
            (17408, 9, HadamardMode::Forward),
            (17408, 128, HadamardMode::Forward),
        ] {
            let what = format!("k={k} batch={batch} mode={mode:?}");
            let mut x: Vec<f32> = (0..batch * k)
                .map(|i| test_noise(i + k * 3 + batch * 17))
                .collect();
            // Exercise zero-row edge case (max == 0 -> dx = 0, inv_dx = 0) on last row when batch > 1
            if batch >= 9 {
                for v in &mut x[(batch - 1) * k..batch * k] {
                    *v = 0.0;
                }
            }
            let signs: Vec<f32> = (0..k)
                .map(|i| {
                    if test_mix(i, k, 11) & 1 == 0 {
                        1.0
                    } else {
                        -1.0
                    }
                })
                .collect();
            let d_x = DeviceSlice::upload(&ctx, &x).unwrap();
            let d_s = DeviceSlice::upload(&ctx, &signs).unwrap();

            let out_bytes = Ptq1CudaKernels::pack16_x_bytes(k / QK_PTQ1_0, batch);
            let mut d_rot = DeviceSlice::<f32>::zeroed(&ctx, batch * k).unwrap();
            let mut d_ref = DeviceSlice::<u8>::zeroed(&ctx, out_bytes).unwrap();
            kern.fwht_1024(&stream, &d_x, &d_s, &mut d_rot, k, batch, mode)
                .unwrap();
            kern.quantize_x_ptq1(&stream, &d_rot, &mut d_ref, k, batch)
                .unwrap();
            let ref_bytes = d_ref.read_on(&stream).unwrap();
            let rot_host = d_rot.read_on(&stream).unwrap();
            let host_bytes = pack16_slots_ref(&rot_host, k, batch);
            assert_eq!(
                ref_bytes, host_bytes,
                "{what}: separate fwht+quant vs host pack16_slots_ref"
            );

            let mut d_got = DeviceSlice::upload(&ctx, &vec![MARGIN; out_bytes + 128]).unwrap();
            kern.fwht_1024_quant_ptq1(&stream, &d_x, &d_s, &mut d_got, k, batch, mode)
                .unwrap();
            let got = d_got.read_on(&stream).unwrap();

            // Check ONLY valid token slots inside tiles (padding tokens inside partial 8-token tiles stay untouched!)
            let nb = k / QK_PTQ1_0;
            let tiles = batch.div_ceil(Q8_PTQ_TILE_TOKENS);
            for blk in 0..nb {
                for tok in 0..batch {
                    let (tile, g) = (tok / Q8_PTQ_TILE_TOKENS, tok % Q8_PTQ_TILE_TOKENS);
                    let base = (blk * tiles + tile) * Q8_PTQ_TILE_BYTES;
                    for c in 0..4 {
                        let off = base + c * 256 + g * 32;
                        assert_eq!(
                            &got[off..off + 32],
                            &ref_bytes[off..off + 32],
                            "{what}: mismatch at blk={blk} tok={tok} chunk={c}"
                        );
                    }
                    let doff = base + 1024 + g * 4;
                    assert_eq!(
                        &got[doff..doff + 4],
                        &ref_bytes[doff..doff + 4],
                        "{what}: dx mismatch at blk={blk} tok={tok}"
                    );
                }
            }
            assert!(
                got[out_bytes..].iter().all(|&b| b == MARGIN),
                "{what}: stray store past output buffer"
            );
        }
    }

    #[test]
    #[ignore = "requires CUDA GPU; bitwise check of n64 and n128 prefill MMA kernels against n32"]
    fn cuda_ptq1_prefill_n64_n128_match_n32_bits() {
        use super::super::ptq1::{quantize_block_ptq1_0, repack_ptq1_0_pack16};
        use crate::ffi::cuda::Cuda;
        const MARGIN: f32 = -777.25;

        let cuda = Cuda::load().unwrap();
        let dev = cuda.device(0).unwrap();
        let ctx = dev.context().unwrap();
        let stream = ctx.stream().unwrap();
        let kern = Ptq1CudaKernels::load(&ctx).unwrap();

        let token_size = [1.0_f32, 0.25, 0.0625, 0.5, 0.125, 0.03125, 0.015_625];
        for &(rows, k, batch, sk) in &[
            (128_usize, 128_usize, 17_usize, 1_usize),
            (192, 512, 63, 1),
            (192, 512, 65, 2),
            (256, 1024, 95, 4),
            (128, 256, 127, 1),
            (320, 512, 128, 2),
            (192, 640, 137, 4),
            (128, 256, 201, 1),
        ] {
            let nb = k / QK_PTQ1_0;
            let mut raw = Vec::with_capacity(rows * nb * PTQ1_0_BLOCK_BYTES);
            for r in 0..rows {
                for blk in 0..nb {
                    let scale = 0.05 + 0.01 * ((r + blk) % 7) as f32;
                    let mut vals = [0.0_f32; QK_PTQ1_0];
                    for (j, slot) in vals.iter_mut().enumerate() {
                        *slot = test_trit(r, blk, j) * scale;
                    }
                    raw.extend_from_slice(&quantize_block_ptq1_0(&vals));
                }
            }
            let p16 = repack_ptq1_0_pack16(&raw, rows, k).unwrap();
            let d_w = DeviceSlice::upload(&ctx, &p16).unwrap();
            let x: Vec<f32> = (0..batch * k)
                .map(|i| {
                    (((i + rows * 7 + batch) as f32) * 0.113).cos() * 0.5 * token_size[(i / k) % 7]
                })
                .collect();
            let d_xq8 = DeviceSlice::upload(&ctx, &pack16_slots_ref(&x, k, batch)).unwrap();

            let n_out = sk * batch * rows;
            let d_ref = DeviceSlice::<f32>::zeroed(&ctx, n_out).unwrap();
            let rdims = LaunchDims {
                grid: [
                    u32_of(batch.div_ceil(32)).unwrap(),
                    u32_of(rows.div_ceil(64)).unwrap(),
                    u32_of(sk).unwrap(),
                ],
                block: [128, 1, 1],
                shared_mem_bytes: 0,
            };
            kern.go(
                PTQ1_MMA_PACK16_N32,
                &stream,
                rdims,
                &[
                    d_w.arg(),
                    d_xq8.arg(),
                    d_ref.arg(),
                    Arg::U32(u32_of(rows).unwrap()),
                    Arg::U32(u32_of(k).unwrap()),
                    Arg::U32(u32_of(batch).unwrap()),
                ],
            )
            .unwrap();
            let want = d_ref.read_on(&stream).unwrap();

            for &(name, entry, n_tile) in &[
                ("n64", PTQ1_MMA_PACK16_N64, 64_usize),
                ("n128", PTQ1_MMA_PACK16_N128, 128_usize),
                ("n128_ovl", PTQ1_MMA_PACK16_N128_OVL, 128_usize),
            ] {
                let d_got = DeviceSlice::upload(&ctx, &vec![MARGIN; n_out + 64]).unwrap();
                let dims = LaunchDims {
                    grid: [
                        u32_of(batch.div_ceil(n_tile)).unwrap(),
                        u32_of(rows.div_ceil(64)).unwrap(),
                        u32_of(sk).unwrap(),
                    ],
                    block: [128, 1, 1],
                    shared_mem_bytes: 0,
                };
                kern.go(
                    entry,
                    &stream,
                    dims,
                    &[
                        d_w.arg(),
                        d_xq8.arg(),
                        d_got.arg(),
                        Arg::U32(u32_of(rows).unwrap()),
                        Arg::U32(u32_of(k).unwrap()),
                        Arg::U32(u32_of(batch).unwrap()),
                    ],
                )
                .unwrap();
                let got = d_got.read_on(&stream).unwrap();
                let bad = (0..n_out).find(|&i| got[i].to_bits() != want[i].to_bits());
                assert_eq!(
                    bad.map(|i| (i, got[i], want[i])),
                    None,
                    "{name}: bit mismatch rows={rows} k={k} batch={batch} sk={sk}"
                );
                assert!(
                    got[n_out..]
                        .iter()
                        .all(|&v| v.to_bits() == MARGIN.to_bits()),
                    "{name}: stray store past output rows={rows} k={k} batch={batch} sk={sk}"
                );
            }
        }
    }

    #[test]
    fn pack16_split_k_for_batch_keeps_decode_exact_and_caps_prefill() {
        let shapes = [
            (1024_usize, 5120_usize),
            (5120, 6144),
            (5120, 17408),
            (6144, 5120),
            (10240, 5120),
            (12288, 5120),
            (17408, 5120),
        ];
        // Decode & small prefill (<= 64) match pack16_split_k identically.
        for batch in [1_usize, 4, 8, 32, 64] {
            for &(rows, k) in &shapes {
                assert_eq!(
                    Ptq1CudaKernels::pack16_split_k_for_batch(rows, k, batch),
                    Ptq1CudaKernels::pack16_split_k(rows, k),
                    "batch={batch} rows={rows} k={k}"
                );
            }
        }
        // Wide prefill (128 and 256) matches measured-optimal sk and stays within 4*128*10240.
        let split_cap = 4 * 128 * 10_240_usize;
        for (rows, k, want128, want256) in [
            (1024_usize, 5120_usize, 8_usize, 4_usize),
            (5120, 6144, 6, 3),
            (5120, 17408, 6, 3),
            (6144, 5120, 4, 1),
            (10240, 5120, 2, 1),
            (12288, 5120, 1, 1),
            (17408, 5120, 1, 1),
        ] {
            assert_eq!(
                Ptq1CudaKernels::pack16_split_k_for_batch(rows, k, 128),
                want128
            );
            assert_eq!(
                Ptq1CudaKernels::pack16_split_k_for_batch(rows, k, 256),
                want256
            );
            for batch in [64_usize, 128, 160, 192, 224, 256] {
                let sk = Ptq1CudaKernels::pack16_split_k_for_batch(rows, k, batch);
                if sk > 1 {
                    assert!(
                        sk * batch * rows <= split_cap,
                        "split_buf overflow for batch={batch} rows={rows} k={k} sk={sk}"
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "requires a CUDA GPU (a few MiB; runs beside a loaded model)"]
    fn cuda_fwht_swiglu_quant_matches_unfused_bits() {
        use crate::ffi::cuda::Cuda;

        let cuda = Cuda::load().unwrap();
        let dev = cuda.device(0).unwrap();
        let ctx = dev.context().unwrap();
        let stream = ctx.stream().unwrap();
        let kern = Ptq1CudaKernels::load(&ctx).unwrap();

        let mut seed = 0x9182_7364_u32;
        let mut next = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((seed >> 8) as f32 / 8_388_608.0 - 1.0) * 3.5
        };
        const MARGIN: u8 = 0xa5;
        for (k, batch) in [
            (1024_usize, 1_usize),
            (1024, 9),
            (5120, 17),
            (17408, 33),
            (17408, 128),
            (17408, 256),
        ] {
            let n = batch * k;
            let nb = k / QK_PTQ1_0;
            let out_bytes = Ptq1CudaKernels::pack16_x_bytes(nb, batch);
            let gate: Vec<f32> = (0..n).map(|_| next()).collect();
            let up: Vec<f32> = (0..n).map(|_| next()).collect();
            let signs: Vec<f32> = (0..k)
                .map(|i| {
                    if test_mix(i, 1, 7).is_multiple_of(2) {
                        1.0
                    } else {
                        -1.0
                    }
                })
                .collect();

            let d_gate = DeviceSlice::upload(&ctx, &gate).unwrap();
            let d_up = DeviceSlice::upload(&ctx, &up).unwrap();
            let d_signs = DeviceSlice::upload(&ctx, &signs).unwrap();
            let mut d_mid = DeviceSlice::<f32>::zeroed(&ctx, n).unwrap();
            let mut d_ref = DeviceSlice::<u8>::zeroed(&ctx, out_bytes).unwrap();
            let mut d_got = DeviceSlice::upload(&ctx, &vec![MARGIN; out_bytes + 4096]).unwrap();

            kern.swiglu(&stream, &d_gate, &d_up, &mut d_mid, n).unwrap();
            kern.fwht_1024_quant_ptq1(
                &stream,
                &d_mid,
                &d_signs,
                &mut d_ref,
                k,
                batch,
                HadamardMode::Forward,
            )
            .unwrap();
            kern.fwht_1024_swiglu_quant_ptq1(
                &stream, &d_gate, &d_up, &d_signs, &mut d_got, k, batch,
            )
            .unwrap();

            let want = d_ref.read_on(&stream).unwrap();
            let got = d_got.read_on(&stream).unwrap();
            // Compare only live token columns within each 8-token tile (padded lanes remain untouched/zeroed).
            let tiles = batch.div_ceil(Q8_PTQ_TILE_TOKENS);
            for blk in 0..nb {
                for tok in 0..batch {
                    let tile = tok / Q8_PTQ_TILE_TOKENS;
                    let g = tok % Q8_PTQ_TILE_TOKENS;
                    let base = (blk * tiles + tile) * Q8_PTQ_TILE_BYTES;
                    for c in 0..4 {
                        let off = base + c * 256 + g * 32;
                        assert_eq!(
                            &got[off..off + 32],
                            &want[off..off + 32],
                            "q8 byte mismatch k={k} batch={batch} blk={blk} tok={tok} c={c}"
                        );
                    }
                    let soff = base + 1024 + g * 4;
                    assert_eq!(
                        &got[soff..soff + 4],
                        &want[soff..soff + 4],
                        "dx mismatch k={k} batch={batch} blk={blk} tok={tok}"
                    );
                }
            }
            assert!(
                got[out_bytes..].iter().all(|&b| b == MARGIN),
                "margin clobbered k={k} batch={batch}"
            );
        }
    }

    #[test]
    #[ignore = "requires a CUDA GPU (a few MiB; runs beside a loaded model)"]
    fn cuda_splitk_add_rmsnorm_matches_unfused_bits() {
        use crate::ffi::cuda::Cuda;

        let cuda = Cuda::load().unwrap();
        let dev = cuda.device(0).unwrap();
        let ctx = dev.context().unwrap();
        let stream = ctx.stream().unwrap();
        let kern = Ptq1CudaKernels::load(&ctx).unwrap();

        let eps = 1e-6_f32;
        const MARGIN: f32 = 7.0;
        let mut seed = 0x9e37_79b9_u32;
        let mut rng = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / 8_388_608.0 - 1.0
        };

        // Cover BOTH entries:
        // - SPLITK_ADD_RMSNORM_5120 (`dim == 5120 && batch <= 64`): odd/even/large `sk` + `-0.0`
        // - SPLITK_ADD_RMSNORM (`dim != 5120 || batch > 64`): non-5120 dims + B=128/256 + odd/even `sk`
        for &(dim, batch, sk) in &[
            (5120_usize, 1_usize, 1_usize),
            (5120, 1, 3),
            (5120, 8, 4),
            (5120, 8, 5),
            (5120, 32, 8),
            (5120, 64, 6),
            (5120, 65, 3),
            (5120, 128, 6),
            (5120, 256, 3),
            (256, 7, 5),
            (1028, 16, 4),
            (1028, 16, 7),
        ] {
            let n = batch * dim;
            let w_h: Vec<f32> = (0..dim).map(|_| 0.5 + 0.5 * rng()).collect();
            let y_h: Vec<f32> = (0..n).map(|_| 0.6 * rng()).collect();
            let mut part_h: Vec<f32> = (0..sk * n).map(|_| 0.35 * rng()).collect();
            for i in 0..8.min(n) {
                for s in 0..sk {
                    part_h[s * n + i] = -0.0_f32;
                }
            }
            let d_w = DeviceSlice::upload(&ctx, &w_h).unwrap();
            let d_part = DeviceSlice::upload(&ctx, &part_h).unwrap();

            let mut d_ref_x = DeviceSlice::<f32>::zeroed(&ctx, n).unwrap();
            let mut d_ref_y = DeviceSlice::upload(&ctx, &y_h).unwrap();
            let mut d_ref_o = DeviceSlice::<f32>::zeroed(&ctx, n).unwrap();
            kern.launch_splitk_reduce(&stream, &d_part, &mut d_ref_x, n, sk)
                .unwrap();
            kern.add_rmsnorm(
                &stream,
                &mut d_ref_y,
                &d_ref_x,
                &d_w,
                &mut d_ref_o,
                dim,
                eps,
                batch,
            )
            .unwrap();
            let ref_y = d_ref_y.read_on(&stream).unwrap();
            let ref_o = d_ref_o.read_on(&stream).unwrap();

            let mut y_pad = y_h.clone();
            y_pad.resize(n + 64, MARGIN);
            let mut d_got_y = DeviceSlice::upload(&ctx, &y_pad).unwrap();
            let mut d_got_o = DeviceSlice::upload(&ctx, &vec![MARGIN; n + 64]).unwrap();
            kern.splitk_add_rmsnorm(
                &stream,
                &mut d_got_y,
                &d_part,
                &d_w,
                &mut d_got_o,
                dim,
                eps,
                batch,
                sk,
            )
            .unwrap();
            let got_y = d_got_y.read_on(&stream).unwrap();
            let got_o = d_got_o.read_on(&stream).unwrap();
            let bad_y = (0..n).find(|&i| got_y[i].to_bits() != ref_y[i].to_bits());
            assert_eq!(
                bad_y.map(|i| (i, got_y[i], ref_y[i])),
                None,
                "splitk_add_rmsnorm y bit mismatch dim={dim} batch={batch} sk={sk}"
            );
            let bad_o = (0..n).find(|&i| got_o[i].to_bits() != ref_o[i].to_bits());
            assert_eq!(
                bad_o.map(|i| (i, got_o[i], ref_o[i])),
                None,
                "splitk_add_rmsnorm out bit mismatch dim={dim} batch={batch} sk={sk}"
            );
            assert!(
                got_y[n..]
                    .iter()
                    .chain(&got_o[n..])
                    .all(|&v| v.to_bits() == MARGIN.to_bits()),
                "margin clobbered dim={dim} batch={batch} sk={sk}"
            );
        }

        // Shape-error guards
        let mut d_y = DeviceSlice::<f32>::zeroed(&ctx, 5120).unwrap();
        let d_part = DeviceSlice::<f32>::zeroed(&ctx, 5120).unwrap();
        let d_w = DeviceSlice::<f32>::zeroed(&ctx, 5120).unwrap();
        let mut d_o = DeviceSlice::<f32>::zeroed(&ctx, 5120).unwrap();
        assert!(matches!(
            kern.splitk_add_rmsnorm(&stream, &mut d_y, &d_part, &d_w, &mut d_o, 5120, eps, 1, 0),
            Err(Refusal::Shape { .. })
        ));
        assert!(matches!(
            kern.splitk_add_rmsnorm(&stream, &mut d_y, &d_part, &d_w, &mut d_o, 5120, eps, 1, 2),
            Err(Refusal::Shape { .. })
        ));
    }

    #[test]
    #[ignore = "requires a CUDA GPU (a few MiB; runs beside a loaded model)"]
    fn cuda_fwht_gdn_norm_gate_and_gqa_combine_match_unfused_bits() {
        use crate::ffi::cuda::Cuda;
        use crate::gdn::cuda_bonsai_attn::BonsaiAttnCudaKernels;

        let cuda = Cuda::load().unwrap();
        let dev = cuda.device(0).unwrap();
        let ctx = dev.context().unwrap();
        let stream = ctx.stream().unwrap();
        let ptq = Ptq1CudaKernels::load(&ctx).unwrap();
        let attn = BonsaiAttnCudaKernels::load(&ctx).unwrap();

        let k = 6144_usize;
        let nb = k / QK_PTQ1_0;
        let nv = 48_usize;
        let nh = 24_usize;
        let eps = 1e-6_f32;
        const MARGIN: u8 = 0xa5;
        let mut seed = 0x55aa_1357_u32;
        let mut rng = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / 8_388_608.0 - 1.0
        };
        let signs_h: Vec<f32> = (0..k)
            .map(|_| if rng() >= 0.0 { 1.0 } else { -1.0 })
            .collect();
        let norm_w_h: Vec<f32> = (0..128).map(|_| 0.5 + 0.5 * rng()).collect();
        let d_signs = DeviceSlice::upload(&ctx, &signs_h).unwrap();
        let d_nw = DeviceSlice::upload(&ctx, &norm_w_h).unwrap();

        // 1. GDN norm_gate + ForwardGdnPerm + FWHT_1024 + Q8_PTQ across partial & full batches
        for batch in [1_usize, 5, 8, 17, 32, 128, 256] {
            let y_h: Vec<f32> = (0..batch * k).map(|_| 1.5 * rng()).collect();
            let z_h: Vec<f32> = (0..batch * k).map(|_| 2.0 * rng()).collect();
            let d_y = DeviceSlice::upload(&ctx, &y_h).unwrap();
            let d_z = DeviceSlice::upload(&ctx, &z_h).unwrap();
            let mut d_mid = DeviceSlice::<f32>::zeroed(&ctx, batch * k).unwrap();
            let qbytes = Ptq1CudaKernels::pack16_x_bytes(nb, batch);
            let mut d_ref = DeviceSlice::upload(&ctx, &vec![MARGIN; qbytes]).unwrap();
            let mut d_got = DeviceSlice::upload(&ctx, &vec![MARGIN; qbytes + 64]).unwrap();

            attn.gdn_norm_gate_batch(&stream, &d_y, &d_z, &d_nw, &mut d_mid, nv, 128, eps, batch)
                .unwrap();
            ptq.fwht_1024_quant_ptq1(
                &stream,
                &d_mid,
                &d_signs,
                &mut d_ref,
                k,
                batch,
                HadamardMode::ForwardGdnPerm,
            )
            .unwrap();
            ptq.fwht_1024_gdn_norm_gate_quant_ptq1(
                &stream, &d_y, &d_z, &d_nw, &d_signs, &mut d_got, nv, 128, eps, batch,
            )
            .unwrap();

            let want = d_ref.read_on(&stream).unwrap();
            let got = d_got.read_on(&stream).unwrap();
            let tiles = batch.div_ceil(Q8_PTQ_TILE_TOKENS);
            for blk in 0..nb {
                for tok in 0..batch {
                    let tile = tok / Q8_PTQ_TILE_TOKENS;
                    let g = tok % Q8_PTQ_TILE_TOKENS;
                    let base = (blk * tiles + tile) * Q8_PTQ_TILE_BYTES;
                    for c in 0..4 {
                        let off = base + c * 256 + g * 32;
                        assert_eq!(
                            &got[off..off + 32],
                            &want[off..off + 32],
                            "gdn fused q8 mismatch B={batch} blk={blk} tok={tok} c={c}"
                        );
                    }
                    let soff = base + 1024 + g * 4;
                    assert_eq!(
                        &got[soff..soff + 4],
                        &want[soff..soff + 4],
                        "gdn fused dx mismatch B={batch} blk={blk} tok={tok}"
                    );
                }
            }
            assert!(
                got[qbytes..].iter().all(|&b| b == MARGIN),
                "gdn fused margin clobbered B={batch}"
            );
        }

        // 2. GQA combine_gate + FWHT_1024 + Q8_PTQ across split counts (including > 64 -> 2-iter stage loop!)
        for &(batch, n_splits) in &[
            (1_usize, 8_usize),
            (1, 52),
            (5, 52),
            (7, 52),
            (16, 16),
            (19, 80),
            (32, 16),
            (128, 16),
            (256, 8),
        ] {
            let bh = batch * nh;
            let mut pm_h = vec![0.0_f32; bh * n_splits];
            let mut pl_h = vec![0.0_f32; bh * n_splits];
            let po_h: Vec<f32> = (0..bh * n_splits * 256).map(|_| 0.4 * rng()).collect();
            let gate_h: Vec<f32> = (0..batch * k).map(|_| 2.0 * rng()).collect();
            for h in 0..bh {
                for s in 0..n_splits {
                    if s % 7 == 3 && s > 0 {
                        pm_h[h * n_splits + s] = -1e30;
                        pl_h[h * n_splits + s] = 0.0;
                    } else {
                        pm_h[h * n_splits + s] = -2.0 + 4.0 * rng();
                        pl_h[h * n_splits + s] = 0.5 + rng().abs();
                    }
                }
            }
            let d_pm = DeviceSlice::upload(&ctx, &pm_h).unwrap();
            let d_pl = DeviceSlice::upload(&ctx, &pl_h).unwrap();
            let d_po = DeviceSlice::upload(&ctx, &po_h).unwrap();
            let d_gate = DeviceSlice::upload(&ctx, &gate_h).unwrap();
            let mut d_mid = DeviceSlice::<f32>::zeroed(&ctx, batch * k).unwrap();
            let qbytes = Ptq1CudaKernels::pack16_x_bytes(nb, batch);
            let mut d_ref = DeviceSlice::upload(&ctx, &vec![MARGIN; qbytes]).unwrap();
            let mut d_got = DeviceSlice::upload(&ctx, &vec![MARGIN; qbytes + 64]).unwrap();

            attn.combine_v2(
                &stream, &d_pm, &d_pl, &d_po, &d_gate, &mut d_mid, nh, 256, n_splits, batch,
            )
            .unwrap();
            ptq.fwht_1024_quant_ptq1(
                &stream,
                &d_mid,
                &d_signs,
                &mut d_ref,
                k,
                batch,
                HadamardMode::Forward,
            )
            .unwrap();
            ptq.fwht_1024_gqa_combine_gate_quant_ptq1(
                &stream, &d_pm, &d_pl, &d_po, &d_gate, &d_signs, &mut d_got, nh, 256, n_splits,
                batch,
            )
            .unwrap();

            let want = d_ref.read_on(&stream).unwrap();
            let got = d_got.read_on(&stream).unwrap();
            let tiles = batch.div_ceil(Q8_PTQ_TILE_TOKENS);
            for blk in 0..nb {
                for tok in 0..batch {
                    let tile = tok / Q8_PTQ_TILE_TOKENS;
                    let g = tok % Q8_PTQ_TILE_TOKENS;
                    let base = (blk * tiles + tile) * Q8_PTQ_TILE_BYTES;
                    for c in 0..4 {
                        let off = base + c * 256 + g * 32;
                        assert_eq!(
                            &got[off..off + 32],
                            &want[off..off + 32],
                            "gqa fused q8 mismatch B={batch} s={n_splits} blk={blk} tok={tok} c={c}"
                        );
                    }
                    let soff = base + 1024 + g * 4;
                    assert_eq!(
                        &got[soff..soff + 4],
                        &want[soff..soff + 4],
                        "gqa fused dx mismatch B={batch} s={n_splits} blk={blk} tok={tok}"
                    );
                }
            }
            assert!(
                got[qbytes..].iter().all(|&b| b == MARGIN),
                "gqa fused margin clobbered B={batch} s={n_splits}"
            );
        }

        // Shape-error guards
        let d_f = DeviceSlice::<f32>::zeroed(&ctx, k).unwrap();
        let mut d_q =
            DeviceSlice::<u8>::zeroed(&ctx, Ptq1CudaKernels::pack16_x_bytes(nb, 1)).unwrap();
        assert!(matches!(
            ptq.fwht_1024_gdn_norm_gate_quant_ptq1(
                &stream, &d_f, &d_f, &d_nw, &d_signs, &mut d_q, 32, 128, eps, 1
            ),
            Err(Refusal::Shape { .. })
        ));
        assert!(matches!(
            ptq.fwht_1024_gqa_combine_gate_quant_ptq1(
                &stream, &d_f, &d_f, &d_f, &d_f, &d_signs, &mut d_q, nh, 256, 132, 1
            ),
            Err(Refusal::Shape { .. })
        ));
    }

    #[test]
    #[ignore = "requires a CUDA GPU (a few MiB; runs beside a loaded model)"]
    fn cuda_splitk_add_rmsnorm_fwht_matches_unfused_bits() {
        use crate::ffi::cuda::Cuda;

        let cuda = Cuda::load().unwrap();
        let dev = cuda.device(0).unwrap();
        let ctx = dev.context().unwrap();
        let stream = ctx.stream().unwrap();
        let ptq = Ptq1CudaKernels::load(&ctx).unwrap();

        let dim = 5120_usize;
        let nb = dim / QK_PTQ1_0;
        let eps = 1e-6_f32;
        const MARGIN_F32: f32 = -13.75;
        const MARGIN_U8: u8 = 0x5a;
        let mut seed = 0x1234_5678_u32;
        let mut rng = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / 8_388_608.0 - 1.0
        };
        let w_h: Vec<f32> = (0..dim).map(|_| 0.5 + 0.5 * rng()).collect();
        let signs_h: Vec<f32> = (0..dim)
            .map(|_| if rng() >= 0.0 { 1.0 } else { -1.0 })
            .collect();
        let d_w = DeviceSlice::upload(&ctx, &w_h).unwrap();
        let d_signs = DeviceSlice::upload(&ctx, &signs_h).unwrap();

        for &(batch, sk) in &[
            (1_usize, 1_usize),
            (1, 6),
            (1, 8),
            (7, 3),
            (8, 6),
            (8, 8),
            (32, 4),
            (64, 6),
            (128, 6),
            (129, 5),
            (256, 3),
        ] {
            let n = batch * dim;
            let y0_h: Vec<f32> = (0..n).map(|_| 1.5 * rng()).collect();
            let part_h: Vec<f32> = (0..sk * n).map(|_| 0.5 * rng()).collect();
            let d_part = DeviceSlice::upload(&ctx, &part_h).unwrap();

            let mut d_y_ref = DeviceSlice::upload(&ctx, &y0_h).unwrap();
            let mut d_norm_ref = DeviceSlice::<f32>::zeroed(&ctx, n).unwrap();
            let qbytes = Ptq1CudaKernels::pack16_x_bytes(nb, batch);
            let mut d_q8_ref = DeviceSlice::<u8>::zeroed(&ctx, qbytes).unwrap();

            ptq.splitk_add_rmsnorm(
                &stream,
                &mut d_y_ref,
                &d_part,
                &d_w,
                &mut d_norm_ref,
                dim,
                eps,
                batch,
                sk,
            )
            .unwrap();
            ptq.fwht_1024_quant_ptq1(
                &stream,
                &d_norm_ref,
                &d_signs,
                &mut d_q8_ref,
                dim,
                batch,
                HadamardMode::Forward,
            )
            .unwrap();
            let want_y = d_y_ref.read_on(&stream).unwrap();
            let want_norm = d_norm_ref.read_on(&stream).unwrap();
            let want_q8 = d_q8_ref.read_on(&stream).unwrap();

            for write_norm in [true, false] {
                let mut d_y_got = DeviceSlice::upload(&ctx, &y0_h).unwrap();
                let mut d_norm_got = DeviceSlice::upload(&ctx, &vec![MARGIN_F32; n + 64]).unwrap();
                let mut d_q8_got =
                    DeviceSlice::upload(&ctx, &vec![MARGIN_U8; qbytes + 64]).unwrap();
                ptq.splitk_add_rmsnorm_fwht_quant_ptq1(
                    &stream,
                    &mut d_y_got,
                    &d_part,
                    &d_w,
                    &mut d_norm_got,
                    &d_signs,
                    &mut d_q8_got,
                    dim,
                    eps,
                    batch,
                    sk,
                    write_norm,
                )
                .unwrap();

                let got_y = d_y_got.read_on(&stream).unwrap();
                let got_norm = d_norm_got.read_on(&stream).unwrap();
                let got_q8 = d_q8_got.read_on(&stream).unwrap();
                assert!(
                    got_y
                        .iter()
                        .zip(&want_y)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "y bit mismatch B={batch} sk={sk} wn={write_norm}"
                );
                if write_norm {
                    assert!(
                        got_norm[..n]
                            .iter()
                            .zip(&want_norm)
                            .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "norm_x bit mismatch B={batch} sk={sk}"
                    );
                    assert!(
                        got_norm[n..]
                            .iter()
                            .all(|v| v.to_bits() == MARGIN_F32.to_bits()),
                        "norm_x margin clobbered B={batch} sk={sk}"
                    );
                } else {
                    assert!(
                        got_norm.iter().all(|v| v.to_bits() == MARGIN_F32.to_bits()),
                        "write_norm=false clobbered out_norm B={batch} sk={sk}"
                    );
                }
                let tiles = batch.div_ceil(Q8_PTQ_TILE_TOKENS);
                for blk in 0..nb {
                    for tok in 0..batch {
                        let tile = tok / Q8_PTQ_TILE_TOKENS;
                        let g = tok % Q8_PTQ_TILE_TOKENS;
                        let base = (blk * tiles + tile) * Q8_PTQ_TILE_BYTES;
                        for c in 0..4 {
                            let off = base + c * 256 + g * 32;
                            assert_eq!(
                                &got_q8[off..off + 32],
                                &want_q8[off..off + 32],
                                "q8 mismatch B={batch} sk={sk} wn={write_norm} blk={blk} tok={tok} c={c}"
                            );
                        }
                        let soff = base + 1024 + g * 4;
                        assert_eq!(
                            &got_q8[soff..soff + 4],
                            &want_q8[soff..soff + 4],
                            "dx mismatch B={batch} sk={sk} wn={write_norm} blk={blk} tok={tok}"
                        );
                    }
                }
                assert!(
                    got_q8[qbytes..].iter().all(|&b| b == MARGIN_U8),
                    "q8 margin clobbered B={batch} sk={sk} wn={write_norm}"
                );
            }
        }

        // Shape-error guards
        let mut d_f = DeviceSlice::<f32>::zeroed(&ctx, dim).unwrap();
        let d_p = DeviceSlice::<f32>::zeroed(&ctx, dim).unwrap();
        let mut d_n = DeviceSlice::<f32>::zeroed(&ctx, 16).unwrap();
        let mut d_q =
            DeviceSlice::<u8>::zeroed(&ctx, Ptq1CudaKernels::pack16_x_bytes(nb, 1)).unwrap();
        assert!(matches!(
            ptq.splitk_add_rmsnorm_fwht_quant_ptq1(
                &stream, &mut d_f, &d_p, &d_w, &mut d_n, &d_signs, &mut d_q, 4096, eps, 1, 1, false
            ),
            Err(Refusal::Shape { .. })
        ));
        assert!(matches!(
            ptq.splitk_add_rmsnorm_fwht_quant_ptq1(
                &stream, &mut d_f, &d_p, &d_w, &mut d_n, &d_signs, &mut d_q, dim, eps, 1, 0, false
            ),
            Err(Refusal::Shape { .. })
        ));
        assert!(matches!(
            ptq.splitk_add_rmsnorm_fwht_quant_ptq1(
                &stream, &mut d_f, &d_p, &d_w, &mut d_n, &d_signs, &mut d_q, dim, eps, 1, 1, true
            ),
            Err(Refusal::Shape { .. })
        ));
    }

    #[test]
    #[ignore = "requires a CUDA GPU (a few MiB; runs beside a loaded model)"]
    fn cuda_q4_mma_pack16_swiglu_matches_unfused_bits() {
        use crate::ffi::cuda::Cuda;

        let cuda = Cuda::load().unwrap();
        let dev = cuda.device(0).unwrap();
        let ctx = dev.context().unwrap();
        let stream = ctx.stream().unwrap();
        let ptq = Ptq1CudaKernels::load(&ctx).unwrap();

        const MARGIN_F32: f32 = -19.25;
        let mut seed = 0x51a7_9e31_u32;
        let mut rng_u32 = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed
        };

        for &(rows, k, batch) in &[
            (48_usize, 32_usize, 1_usize),
            (64, 64, 3),
            (192, 256, 8),
            (144, 128, 9),
        ] {
            let nb = k / QK4_0;
            let nrg = rows / 16;
            let w_len = nrg * nb * 288;
            let mut mk_w = || {
                let mut buf = vec![0_u8; w_len];
                for rg in 0..nrg {
                    for blk in 0..nb {
                        let base = (rg * nb + blk) * 288;
                        for b in &mut buf[base..base + 256] {
                            *b = (rng_u32() >> 24) as u8;
                        }
                        for r in 0..16 {
                            // Normal IEEE-754 binary16 scale in [-0.25, +0.25] (exponent 8..13)
                            let sign = ((rng_u32() >> 31) as u16) << 15;
                            let exp = (8_u16 + ((rng_u32() >> 24) % 6) as u16) << 10;
                            let frac = ((rng_u32() >> 22) & 0x3ff) as u16;
                            let h = (sign | exp | frac).to_le_bytes();
                            buf[base + 256 + 2 * r] = h[0];
                            buf[base + 256 + 2 * r + 1] = h[1];
                        }
                    }
                }
                buf
            };
            let wg = mk_w();
            let wu = mk_w();
            let x_f32: Vec<f32> = (0..batch * k)
                .map(|_| (rng_u32() >> 8) as f32 / 8_388_608.0 - 1.0)
                .collect();

            let d_wg = DeviceSlice::upload(&ctx, &wg).unwrap();
            let d_wu = DeviceSlice::upload(&ctx, &wu).unwrap();
            let d_xf = DeviceSlice::upload(&ctx, &x_f32).unwrap();
            let mut d_xq4 = DeviceSlice::<u8>::zeroed(&ctx, nb * batch * Q8_Q4_SLOT_BYTES).unwrap();
            ptq.quantize_x_q4(&stream, &d_xf, &mut d_xq4, k, batch)
                .unwrap();

            let n_out = batch * rows;
            let d_yg = DeviceSlice::<f32>::zeroed(&ctx, n_out).unwrap();
            let d_yu = DeviceSlice::<f32>::zeroed(&ctx, n_out).unwrap();
            let mut d_ym_ref = DeviceSlice::<f32>::zeroed(&ctx, n_out).unwrap();
            let mut d_ym_got = DeviceSlice::upload(&ctx, &vec![MARGIN_F32; n_out + 64]).unwrap();

            // Reference: direct sk=1 q4_0_mma_pack16_n8_f32 + q4_0_mma_pack16_n8_f32 + swiglu
            let dims = LaunchDims {
                grid: [
                    u32_of(rows.div_ceil(64)).unwrap(),
                    u32_of(batch.div_ceil(8)).unwrap(),
                    1,
                ],
                block: [128, 1, 1],
                shared_mem_bytes: 0,
            };
            ptq.go(
                Q4_MMA_PACK16_N8,
                &stream,
                dims,
                &[
                    d_wg.arg(),
                    d_xq4.arg(),
                    d_yg.arg(),
                    Arg::U32(u32_of(rows).unwrap()),
                    Arg::U32(u32_of(k).unwrap()),
                    Arg::U32(u32_of(batch).unwrap()),
                ],
            )
            .unwrap();
            ptq.go(
                Q4_MMA_PACK16_N8,
                &stream,
                dims,
                &[
                    d_wu.arg(),
                    d_xq4.arg(),
                    d_yu.arg(),
                    Arg::U32(u32_of(rows).unwrap()),
                    Arg::U32(u32_of(k).unwrap()),
                    Arg::U32(u32_of(batch).unwrap()),
                ],
            )
            .unwrap();
            ptq.swiglu(&stream, &d_yg, &d_yu, &mut d_ym_ref, n_out)
                .unwrap();

            ptq.q4_0_mma_pack16_swiglu_b(
                &stream,
                &d_wg,
                &d_wu,
                &d_xq4,
                &mut d_ym_got,
                rows,
                k,
                batch,
            )
            .unwrap();

            let want = d_ym_ref.read_on(&stream).unwrap();
            let got = d_ym_got.read_on(&stream).unwrap();
            let yg_got = d_yg.read_on(&stream).unwrap();
            let xq4_host = d_xq4.read_on(&stream).unwrap();
            // Independent host f64 check on q4_0_mma_pack16_n8_f32 (catches any nibble-unpack bias)
            for tok in 0..batch {
                for r in 0..rows {
                    let rg = r / 16;
                    let rloc = r % 16;
                    let g = rloc & 7;
                    let hi_row = (rloc >> 3) & 1;
                    let mut acc = 0.0_f64;
                    for blk in 0..nb {
                        let wbase = (rg * nb + blk) * 288;
                        let s_bits = u16::from_le_bytes([
                            wg[wbase + 256 + 2 * (g * 2 + hi_row)],
                            wg[wbase + 256 + 2 * (g * 2 + hi_row) + 1],
                        ]);
                        let dw = f64::from(super::super::ptq1::f16_to_f32(s_bits));
                        let xbase = (blk * batch + tok) * Q8_Q4_SLOT_BYTES;
                        let dx = f64::from(f32::from_le_bytes([
                            xq4_host[xbase + 32],
                            xq4_host[xbase + 33],
                            xq4_host[xbase + 34],
                            xq4_host[xbase + 35],
                        ]));
                        let mut idot = 0_i64;
                        for t in 0..4 {
                            let lane = g * 4 + t;
                            let off = wbase + lane * 8 + hi_row * 4;
                            for bi in 0..4 {
                                let byte = wg[off + bi];
                                let q_lo = i64::from(byte & 0x0f) - 8;
                                let q_hi = i64::from(byte >> 4) - 8;
                                let x_lo = i64::from(xq4_host[xbase + t * 4 + bi] as i8);
                                let x_hi = i64::from(xq4_host[xbase + 16 + t * 4 + bi] as i8);
                                idot += q_lo * x_lo + q_hi * x_hi;
                            }
                        }
                        acc += (idot as f64) * (dw * dx);
                    }
                    let diff = (f64::from(yg_got[tok * rows + r]) - acc).abs();
                    assert!(
                        diff < 1e-4,
                        "q4_0_mma_pack16_n8 host mismatch rows={rows} k={k} B={batch} tok={tok} r={r}: got={} want={acc} diff={diff}",
                        yg_got[tok * rows + r]
                    );
                }
            }
            assert!(
                got[..n_out]
                    .iter()
                    .zip(&want)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "q4_0_mma_pack16_swiglu bit mismatch rows={rows} k={k} B={batch}"
            );
            assert!(
                got[n_out..]
                    .iter()
                    .all(|v| v.to_bits() == MARGIN_F32.to_bits()),
                "q4_0_mma_pack16_swiglu clobbered margin rows={rows} k={k} B={batch}"
            );
        }

        // Shape-error guards
        let d_w = DeviceSlice::<u8>::zeroed(&ctx, 16 * 18).unwrap();
        let d_x = DeviceSlice::<u8>::zeroed(&ctx, Q8_Q4_SLOT_BYTES).unwrap();
        let mut d_y = DeviceSlice::<f32>::zeroed(&ctx, 16).unwrap();
        assert!(matches!(
            ptq.q4_0_mma_pack16_swiglu_b(&stream, &d_w, &d_w, &d_x, &mut d_y, 12, 32, 1),
            Err(Refusal::Shape { .. })
        ));
        assert!(matches!(
            ptq.q4_0_mma_pack16_swiglu_b(&stream, &d_w, &d_w, &d_x, &mut d_y, 16, 48, 1),
            Err(Refusal::Shape { .. })
        ));
        assert!(matches!(
            ptq.q4_0_mma_pack16_swiglu_b(&stream, &d_w, &d_w, &d_x, &mut d_y, 16, 32, 0),
            Err(Refusal::Shape { .. })
        ));
    }

    #[test]
    #[ignore = "requires a CUDA GPU (a few MiB; runs beside a loaded model)"]
    fn cuda_fwht_gdn_norm_gate_quant_sk_matches_splitk_reduce_bit_for_bit() {
        use crate::ffi::cuda::Cuda;
        use crate::gdn::cuda_bonsai_attn::BonsaiAttnCudaKernels;

        let cuda = Cuda::load().unwrap();
        let dev = cuda.device(0).unwrap();
        let ctx = dev.context().unwrap();
        let stream = ctx.stream().unwrap();
        let ptq = Ptq1CudaKernels::load(&ctx).unwrap();
        let attn = BonsaiAttnCudaKernels::load(&ctx).unwrap();

        let k = 6144_usize;
        let nb = k / QK_PTQ1_0;
        let nv = 48_usize;
        let eps = 1e-6_f32;
        const MARGIN: u8 = 0x5a;
        let mut seed = 0x71c3_99ab_u32;
        let mut rng = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / 8_388_608.0 - 1.0
        };
        let signs_h: Vec<f32> = (0..k)
            .map(|_| if rng() >= 0.0 { 1.0 } else { -1.0 })
            .collect();
        let norm_w_h: Vec<f32> = (0..128).map(|_| 0.5 + 0.5 * rng()).collect();
        let d_signs = DeviceSlice::upload(&ctx, &signs_h).unwrap();
        let d_nw = DeviceSlice::upload(&ctx, &norm_w_h).unwrap();

        for (batch, z_sk) in [(1_usize, 1_usize), (1, 4), (8, 4), (17, 3), (64, 2)] {
            let bk = batch * k;
            let y_h: Vec<f32> = (0..bk).map(|_| 1.4 * rng()).collect();
            let mut z_part_h: Vec<f32> = (0..z_sk * bk).map(|_| 0.7 * rng()).collect();
            for i in 0..16.min(bk) {
                for s in 0..z_sk {
                    z_part_h[s * bk + i] = -0.0_f32;
                }
            }
            let d_y = DeviceSlice::upload(&ctx, &y_h).unwrap();
            let d_zpart = DeviceSlice::upload(&ctx, &z_part_h).unwrap();
            let mut d_zred = DeviceSlice::<f32>::zeroed(&ctx, bk).unwrap();
            let mut d_mid = DeviceSlice::<f32>::zeroed(&ctx, bk).unwrap();
            let qbytes = Ptq1CudaKernels::pack16_x_bytes(nb, batch);
            let mut d_ref = DeviceSlice::upload(&ctx, &vec![MARGIN; qbytes]).unwrap();
            let mut d_got = DeviceSlice::upload(&ctx, &vec![MARGIN; qbytes + 64]).unwrap();

            ptq.launch_splitk_reduce(&stream, &d_zpart, &mut d_zred, bk, z_sk)
                .unwrap();
            attn.gdn_norm_gate_batch(
                &stream, &d_y, &d_zred, &d_nw, &mut d_mid, nv, 128, eps, batch,
            )
            .unwrap();
            ptq.fwht_1024_quant_ptq1(
                &stream,
                &d_mid,
                &d_signs,
                &mut d_ref,
                k,
                batch,
                HadamardMode::ForwardGdnPerm,
            )
            .unwrap();
            ptq.fwht_1024_gdn_norm_gate_quant_ptq1_sk(
                &stream, &d_y, &d_zpart, &d_nw, &d_signs, &mut d_got, nv, 128, eps, batch, z_sk,
            )
            .unwrap();

            let want = d_ref.read_on(&stream).unwrap();
            let got = d_got.read_on(&stream).unwrap();
            assert_eq!(
                &got[..qbytes],
                &want[..],
                "fwht_1024_gdn_norm_gate_quant_ptq1_sk mismatch batch={batch} z_sk={z_sk}"
            );
            assert!(
                got[qbytes..].iter().all(|&b| b == MARGIN),
                "fwht_1024_gdn_norm_gate_quant_ptq1_sk clobbered margin batch={batch} z_sk={z_sk}"
            );
        }

        // Shape-error guards for z_sk == 0 and undersized z_part
        let d_y = DeviceSlice::<f32>::zeroed(&ctx, k).unwrap();
        let d_z = DeviceSlice::<f32>::zeroed(&ctx, k).unwrap();
        let mut d_q =
            DeviceSlice::<u8>::zeroed(&ctx, Ptq1CudaKernels::pack16_x_bytes(nb, 1)).unwrap();
        assert!(matches!(
            ptq.fwht_1024_gdn_norm_gate_quant_ptq1_sk(
                &stream, &d_y, &d_z, &d_nw, &d_signs, &mut d_q, nv, 128, eps, 1, 0
            ),
            Err(Refusal::Shape { .. })
        ));
        assert!(matches!(
            ptq.fwht_1024_gdn_norm_gate_quant_ptq1_sk(
                &stream, &d_y, &d_z, &d_nw, &d_signs, &mut d_q, nv, 128, eps, 1, 2
            ),
            Err(Refusal::Shape { .. })
        ));
    }

    #[test]
    #[ignore = "requires a CUDA GPU (a few MiB; runs beside a loaded model)"]
    fn cuda_splitk_add_rmsnorm_fwht_g5_parity_graph_and_batch_invariance() {
        use crate::ffi::cuda::Cuda;
        const MARGIN_F32: f32 = 13.5;
        const MARGIN_U8: u8 = 0x5a;

        let cuda = Cuda::load().unwrap();
        let dev = cuda.device(0).unwrap();
        let ctx = dev.context().unwrap();
        let stream = ctx.stream().unwrap();
        let ptq = Ptq1CudaKernels::load(&ctx).unwrap();

        let dim = 5120_usize;
        let nb = dim / QK_PTQ1_0;
        let eps = 1e-6_f32;
        let mut seed = 0x51a7_2b19_u32;
        let mut rng = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / 8_388_608.0 - 1.0
        };
        let nw_h: Vec<f32> = (0..dim).map(|_| 0.5 + 0.5 * rng()).collect();
        let signs_h: Vec<f32> = (0..dim)
            .map(|_| if rng() >= 0.0 { 1.0 } else { -1.0 })
            .collect();
        let d_nw = DeviceSlice::upload(&ctx, &nw_h).unwrap();
        let d_signs = DeviceSlice::upload(&ctx, &signs_h).unwrap();
        // Persistent zeroed sync buffer reused across varying batches AND graph replays.
        let mut d_sync = DeviceSlice::<u32>::zeroed(&ctx, 8 * 16).unwrap();

        for &(batch, sk, write_norm) in &[
            (1_usize, 1_usize, true),
            (1, 6, false),
            (1, 8, true),
            (4, 3, true),
            (8, 6, false),
            (8, 8, true),
        ] {
            let n = batch * dim;
            let h0: Vec<f32> = (0..n).map(|_| 0.9 * rng()).collect();
            let part_h: Vec<f32> = (0..sk * n).map(|_| 0.4 * rng()).collect();
            let qbytes = Ptq1CudaKernels::pack16_x_bytes(nb, batch);

            let d_part = DeviceSlice::upload(&ctx, &part_h).unwrap();
            let mut d_h_ref = DeviceSlice::upload(&ctx, &h0).unwrap();
            let mut d_nout_ref = DeviceSlice::<f32>::zeroed(&ctx, n).unwrap();
            let mut d_q_ref = DeviceSlice::upload(&ctx, &vec![MARGIN_U8; qbytes]).unwrap();
            ptq.splitk_add_rmsnorm(
                &stream,
                &mut d_h_ref,
                &d_part,
                &d_nw,
                &mut d_nout_ref,
                dim,
                eps,
                batch,
                sk,
            )
            .unwrap();
            ptq.fwht_1024_quant_ptq1(
                &stream,
                &d_nout_ref,
                &d_signs,
                &mut d_q_ref,
                dim,
                batch,
                HadamardMode::Forward,
            )
            .unwrap();

            let mut d_h_got = DeviceSlice::upload(&ctx, &h0).unwrap();
            let mut d_nout_got = DeviceSlice::upload(&ctx, &vec![MARGIN_F32; n + 64]).unwrap();
            let mut d_q_got = DeviceSlice::upload(&ctx, &vec![MARGIN_U8; qbytes + 64]).unwrap();
            ptq.splitk_add_rmsnorm_fwht_g5(
                &stream,
                &mut d_h_got,
                &d_part,
                &d_nw,
                &mut d_nout_got,
                &d_signs,
                &mut d_q_got,
                &mut d_sync,
                dim,
                eps,
                batch,
                sk,
                write_norm,
            )
            .unwrap();

            let h_ref = d_h_ref.read_on(&stream).unwrap();
            let h_got = d_h_got.read_on(&stream).unwrap();
            assert!(
                h_ref
                    .iter()
                    .zip(&h_got)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "g5 residual h mismatch batch={batch} sk={sk}"
            );
            let nout_ref = d_nout_ref.read_on(&stream).unwrap();
            let nout_got = d_nout_got.read_on(&stream).unwrap();
            if write_norm {
                let md = nout_ref
                    .iter()
                    .zip(&nout_got[..n])
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(md <= 2e-6, "g5 norm_out md={md} batch={batch} sk={sk}");
                assert!(
                    nout_got[n..]
                        .iter()
                        .all(|&v| v.to_bits() == MARGIN_F32.to_bits()),
                    "g5 norm_out clobbered margin"
                );
            } else {
                assert!(
                    nout_got
                        .iter()
                        .all(|&v| v.to_bits() == MARGIN_F32.to_bits()),
                    "g5 wrote norm_out when write_norm == false"
                );
            }
            let q_ref = d_q_ref.read_on(&stream).unwrap();
            let q_got = d_q_got.read_on(&stream).unwrap();
            assert!(
                q_got[qbytes..].iter().all(|&b| b == MARGIN_U8),
                "g5 out_q8 clobbered margin"
            );
            // Spot-check Q8 scale agreement (<= 2e-6) and bounded quantization delta (<= 1 LSB)
            let tiles = batch.div_ceil(Q8_PTQ_TILE_TOKENS);
            for blk in 0..nb {
                for tl in 0..tiles {
                    let base = (blk * tiles + tl) * Q8_PTQ_TILE_BYTES;
                    for t in 0..batch.min(8) {
                        let s_ref = f32::from_le_bytes(
                            q_ref[base + 1024 + t * 4..base + 1024 + t * 4 + 4]
                                .try_into()
                                .unwrap(),
                        );
                        let s_got = f32::from_le_bytes(
                            q_got[base + 1024 + t * 4..base + 1024 + t * 4 + 4]
                                .try_into()
                                .unwrap(),
                        );
                        assert!(
                            (s_ref - s_got).abs() <= 2e-6,
                            "g5 scale diff batch={batch} sk={sk} blk={blk} t={t}: {s_ref} vs {s_got}"
                        );
                    }
                    for b in 0..1024 {
                        let d = (i16::from(i8::from_ne_bytes([q_ref[base + b]]))
                            - i16::from(i8::from_ne_bytes([q_got[base + b]])))
                        .abs();
                        assert!(
                            d <= 1,
                            "g5 q8 diff={d} batch={batch} sk={sk} blk={blk} b={b}"
                        );
                    }
                }
            }
        }

        // B=1 vs B=8 token-0 exact bit identity + CUDA Graph multi-replay invariance.
        let sk = 6_usize;
        let h8: Vec<f32> = (0..8 * dim).map(|_| 0.8 * rng()).collect();
        let p8: Vec<f32> = (0..sk * 8 * dim).map(|_| 0.3 * rng()).collect();
        let mut p1 = Vec::with_capacity(sk * dim);
        for s in 0..sk {
            p1.extend_from_slice(&p8[s * 8 * dim..s * 8 * dim + dim]);
        }
        let d_p1 = DeviceSlice::upload(&ctx, &p1).unwrap();
        let d_p8 = DeviceSlice::upload(&ctx, &p8).unwrap();
        let mut d_h1 = DeviceSlice::upload(&ctx, &h8[..dim]).unwrap();
        let mut d_h8 = DeviceSlice::upload(&ctx, &h8).unwrap();
        let mut d_n1 = DeviceSlice::<f32>::zeroed(&ctx, dim).unwrap();
        let mut d_n8 = DeviceSlice::<f32>::zeroed(&ctx, 8 * dim).unwrap();
        let qbytes = Ptq1CudaKernels::pack16_x_bytes(nb, 8);
        let mut d_q1 = DeviceSlice::<u8>::zeroed(&ctx, qbytes).unwrap();
        let mut d_q8 = DeviceSlice::<u8>::zeroed(&ctx, qbytes).unwrap();

        ptq.splitk_add_rmsnorm_fwht_g5(
            &stream,
            &mut d_h1,
            &d_p1,
            &d_nw,
            &mut d_n1,
            &d_signs,
            &mut d_q1,
            &mut d_sync,
            dim,
            eps,
            1,
            sk,
            true,
        )
        .unwrap();
        let g = stream
            .capture(|s| {
                ptq.splitk_add_rmsnorm_fwht_g5(
                    s,
                    &mut d_h8,
                    &d_p8,
                    &d_nw,
                    &mut d_n8,
                    &d_signs,
                    &mut d_q8,
                    &mut d_sync,
                    dim,
                    eps,
                    8,
                    sk,
                    true,
                )
            })
            .unwrap();
        // First replay computes exact token 0 == B=1; 16 more replays prove monotone sync never hangs.
        g.launch(&stream).unwrap();
        let n1 = d_n1.read_on(&stream).unwrap();
        let n8 = d_n8.read_on(&stream).unwrap();
        assert!(
            n1.iter()
                .zip(&n8[..dim])
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "g5 B=1 vs B=8 token 0 norm_out not bit-exact!"
        );
        let q1 = d_q1.read_on(&stream).unwrap();
        let q8 = d_q8.read_on(&stream).unwrap();
        for blk in 0..nb {
            let base = blk * Q8_PTQ_TILE_BYTES;
            assert_eq!(
                &q1[base + 1024..base + 1028],
                &q8[base + 1024..base + 1028],
                "g5 B=1 vs B=8 token 0 scale not bit-exact!"
            );
            for chunk in 0..4 {
                let off = base + chunk * 256;
                assert_eq!(
                    &q1[off..off + 32],
                    &q8[off..off + 32],
                    "g5 B=1 vs B=8 token 0 q8 not bit-exact!"
                );
            }
        }
        for _ in 0..16 {
            g.launch(&stream).unwrap();
        }
        stream.synchronize().unwrap();

        // Shape-error guards
        assert!(matches!(
            ptq.splitk_add_rmsnorm_fwht_g5(
                &stream,
                &mut d_h8,
                &d_p8,
                &d_nw,
                &mut d_n8,
                &d_signs,
                &mut d_q8,
                &mut d_sync,
                dim,
                eps,
                9,
                sk,
                true,
            ),
            Err(Refusal::Shape { .. })
        ));
        assert!(matches!(
            ptq.splitk_add_rmsnorm_fwht_g5(
                &stream,
                &mut d_h1,
                &d_p1,
                &d_nw,
                &mut d_n1,
                &d_signs,
                &mut d_q1,
                &mut d_sync,
                dim,
                eps,
                1,
                0,
                true,
            ),
            Err(Refusal::Shape { .. })
        ));
    }

    #[test]
    #[ignore = "requires a CUDA GPU (a few MiB; runs beside a loaded model)"]
    fn cuda_v39a_splitk_rmsnorm_quant_q4_and_swiglu_q4_match_reference() {
        use crate::ffi::cuda::Cuda;

        let cuda = Cuda::load().unwrap();
        let dev = cuda.device(0).unwrap();
        let ctx = dev.context().unwrap();
        let stream = ctx.stream().unwrap();
        let ptq = Ptq1CudaKernels::load(&ctx).unwrap();

        let dim = 5_120_usize;
        let nb = dim / QK4_0;
        let eps = 1e-6_f32;
        let nw: Vec<f32> = (0..dim)
            .map(|i| 0.65 + 0.5 * ((i as f32 * 0.19).sin()))
            .collect();
        let d_nw = DeviceSlice::upload(&ctx, &nw).unwrap();

        for (batch, sk, add_y) in [
            (1_usize, 8_usize, false),
            (1, 4, true),
            (7, 8, false),
            (4, 1, true),
        ] {
            let n = batch * dim;
            let h0: Vec<f32> = (0..n)
                .map(|i| ((i.wrapping_mul(37) % 101) as f32 - 50.0) * 0.025)
                .collect();
            let part: Vec<f32> = (0..sk * n)
                .map(|i| ((i.wrapping_mul(53) % 97) as f32 - 48.0) * 0.017)
                .collect();
            let d_part = DeviceSlice::upload(&ctx, &part).unwrap();

            // Reference path: splitk_reduce(part[0..sk]) -> optional residual add -> rmsnorm -> quantize_x_q4
            let mut y_ref = vec![0.0_f32; n];
            for s in 0..sk {
                for i in 0..n {
                    y_ref[i] += part[s * n + i];
                }
            }
            if add_y {
                for i in 0..n {
                    y_ref[i] += h0[i];
                }
            }
            let d_y_ref = DeviceSlice::upload(&ctx, &y_ref).unwrap();
            let mut d_norm_ref = DeviceSlice::<f32>::zeroed(&ctx, n).unwrap();
            let mut d_q4_ref =
                DeviceSlice::<u8>::zeroed(&ctx, nb * batch * Q8_Q4_SLOT_BYTES).unwrap();
            ptq.rmsnorm(&stream, &d_y_ref, &d_nw, &mut d_norm_ref, dim, eps, batch)
                .unwrap();
            ptq.quantize_x_q4(&stream, &d_norm_ref, &mut d_q4_ref, dim, batch)
                .unwrap();

            // Fused v39a kernel
            let mut d_y_got = DeviceSlice::upload(&ctx, &h0).unwrap();
            let mut d_q4_got =
                DeviceSlice::<u8>::zeroed(&ctx, nb * batch * Q8_Q4_SLOT_BYTES).unwrap();
            ptq.splitk_rmsnorm_quant_q4(
                &stream,
                &mut d_y_got,
                &d_part,
                &d_nw,
                &mut d_q4_got,
                dim,
                eps,
                batch,
                sk,
                add_y,
            )
            .unwrap();

            let y_got = d_y_got.read_on(&stream).unwrap();
            let q4_ref = d_q4_ref.read_on(&stream).unwrap();
            let q4_got = d_q4_got.read_on(&stream).unwrap();
            assert!(
                y_got
                    .iter()
                    .zip(&y_ref)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "splitk_rmsnorm_quant_q4 y mismatch (batch={batch}, sk={sk}, add_y={add_y})"
            );
            for slot in 0..(nb * batch) {
                let off = slot * Q8_Q4_SLOT_BYTES;
                assert_eq!(
                    &q4_got[off..off + 32],
                    &q4_ref[off..off + 32],
                    "splitk_rmsnorm_quant_q4 q8 mismatch slot={slot} (batch={batch}, sk={sk}, add_y={add_y})"
                );
                let dg = f32::from_le_bytes(q4_got[off + 32..off + 36].try_into().unwrap());
                let dr = f32::from_le_bytes(q4_ref[off + 32..off + 36].try_into().unwrap());
                assert!(
                    (dg - dr).abs() <= 1e-6,
                    "splitk_rmsnorm_quant_q4 d mismatch slot={slot}: got={dg} ref={dr}"
                );
            }
        }

        // Fused q4_0_mma_pack16_swiglu_q4_b1 vs q4_0_mma_pack16_swiglu_b(B=1) + quantize_x_q4
        for (rows, k) in [(256_usize, 512_usize), (512, 5_120)] {
            let nb_k = k / QK4_0;
            let nb_out = rows / QK4_0;
            let mut rng = 0x9E37_79B9_7F4A_7C15_u64;
            let mut next_u8 = || -> u8 {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                (rng & 0xFF) as u8
            };
            let w_bytes = rows * nb_k * Q4_0_BLOCK_BYTES;
            let mut wg = vec![0_u8; w_bytes];
            let mut wu = vec![0_u8; w_bytes];
            for grp in 0..(rows / 16) {
                for blk in 0..nb_k {
                    let base = (grp * nb_k + blk) * (16 * Q4_0_BLOCK_BYTES);
                    for j in 0..256 {
                        wg[base + j] = next_u8();
                        wu[base + j] = next_u8();
                    }
                    // Valid f16 scales in 0.01..0.05 (exponent 10..11)
                    for r in 0..16 {
                        let s0 = 0x2400_u16 | ((next_u8() as u16) & 0x03FF);
                        let s1 = 0x2400_u16 | ((next_u8() as u16) & 0x03FF);
                        wg[base + 256 + 2 * r..base + 258 + 2 * r]
                            .copy_from_slice(&s0.to_le_bytes());
                        wu[base + 256 + 2 * r..base + 258 + 2 * r]
                            .copy_from_slice(&s1.to_le_bytes());
                    }
                }
            }
            let x: Vec<f32> = (0..k)
                .map(|i| ((i.wrapping_mul(29) % 83) as f32 - 41.0) * 0.02)
                .collect();
            let d_wg = DeviceSlice::upload(&ctx, &wg).unwrap();
            let d_wu = DeviceSlice::upload(&ctx, &wu).unwrap();
            let d_x = DeviceSlice::upload(&ctx, &x).unwrap();
            let mut d_xq4 = DeviceSlice::<u8>::zeroed(&ctx, nb_k * Q8_Q4_SLOT_BYTES).unwrap();
            ptq.quantize_x_q4(&stream, &d_x, &mut d_xq4, k, 1).unwrap();

            let mut d_mid = DeviceSlice::<f32>::zeroed(&ctx, rows).unwrap();
            let mut d_q4_ref = DeviceSlice::<u8>::zeroed(&ctx, nb_out * Q8_Q4_SLOT_BYTES).unwrap();
            ptq.q4_0_mma_pack16_swiglu_b(&stream, &d_wg, &d_wu, &d_xq4, &mut d_mid, rows, k, 1)
                .unwrap();
            ptq.quantize_x_q4(&stream, &d_mid, &mut d_q4_ref, rows, 1)
                .unwrap();

            let mut d_q4_got = DeviceSlice::<u8>::zeroed(&ctx, nb_out * Q8_Q4_SLOT_BYTES).unwrap();
            ptq.q4_0_mma_pack16_swiglu_q4_b1(&stream, &d_wg, &d_wu, &d_xq4, &mut d_q4_got, rows, k)
                .unwrap();

            let ref_bytes = d_q4_ref.read_on(&stream).unwrap();
            let got_bytes = d_q4_got.read_on(&stream).unwrap();
            assert_eq!(
                got_bytes, ref_bytes,
                "q4_0_mma_pack16_swiglu_q4_b1 not bit-exact (rows={rows}, k={k})"
            );
        }

        // Shape-error guards
        let mut dummy_f = DeviceSlice::<f32>::zeroed(&ctx, dim).unwrap();
        let dummy_f2 = DeviceSlice::<f32>::zeroed(&ctx, dim).unwrap();
        let mut dummy_u = DeviceSlice::<u8>::zeroed(&ctx, nb * Q8_Q4_SLOT_BYTES).unwrap();
        let dummy_u2 = DeviceSlice::<u8>::zeroed(&ctx, nb * Q8_Q4_SLOT_BYTES).unwrap();
        assert!(matches!(
            ptq.splitk_rmsnorm_quant_q4(
                &stream,
                &mut dummy_f,
                &dummy_f2,
                &d_nw,
                &mut dummy_u,
                4_096,
                eps,
                1,
                1,
                false,
            ),
            Err(Refusal::Shape { .. })
        ));
        assert!(matches!(
            ptq.q4_0_mma_pack16_swiglu_q4_b1(
                &stream,
                &dummy_u2,
                &dummy_u2,
                &dummy_u2,
                &mut dummy_u,
                48,
                64,
            ),
            Err(Refusal::Shape { .. })
        ));
    }

    #[test]
    #[ignore = "requires CUDA GPU"]
    fn cuda_v40a_swiglu_n8_and_pack16_shape_match_references() {
        use crate::ffi::cuda::Cuda;
        use crate::gdn::ptq1::repack_ptq1_0_pack16;

        // Verify selective B=256 n128_ovl shape rule
        assert_eq!(
            Ptq1CudaKernels::pack16_mma_shape(5_120, 256),
            (PTQ1_MMA_PACK16_N128, 128)
        );
        assert_eq!(
            Ptq1CudaKernels::pack16_mma_shape(6_144, 256),
            (PTQ1_MMA_PACK16_N128_OVL, 128)
        );
        assert_eq!(
            Ptq1CudaKernels::pack16_mma_shape(17_408, 256),
            (PTQ1_MMA_PACK16_N128_OVL, 128)
        );
        assert_eq!(
            Ptq1CudaKernels::pack16_mma_shape(5_120, 128),
            (PTQ1_MMA_PACK16_N128_OVL, 128)
        );

        let cuda = Cuda::load().unwrap();
        let dev = cuda.device(0).unwrap();
        let ctx = dev.context().unwrap();
        let stream = ctx.stream().unwrap();
        let ptq = Ptq1CudaKernels::load(&ctx).unwrap();

        let mut st = 0x243f_6a88_85a3_08d3_u64;
        let mut next_u8 = || -> u8 {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            (st & 0xff) as u8
        };
        let make_ptq1 = |rows: usize, k: usize, next: &mut dyn FnMut() -> u8| -> Vec<u8> {
            let nb = k / QK_PTQ1_0;
            let mut raw = vec![0_u8; rows * nb * PTQ1_0_BLOCK_BYTES];
            for blk in raw.chunks_exact_mut(PTQ1_0_BLOCK_BYTES) {
                for b in &mut blk[..26] {
                    *b = next();
                }
                let s = 0x2800_u16 | (u16::from(next()) & 0x03ff);
                blk[26..28].copy_from_slice(&s.to_le_bytes());
            }
            repack_ptq1_0_pack16(&raw, rows, k).unwrap()
        };

        for &(rows, k) in &[(80_usize, 512_usize), (256, 768)] {
            let nb = k / QK_PTQ1_0;
            let wg = make_ptq1(rows, k, &mut next_u8);
            let wu = make_ptq1(rows, k, &mut next_u8);
            let d_wg = DeviceSlice::upload(&ctx, &wg).unwrap();
            let d_wu = DeviceSlice::upload(&ctx, &wu).unwrap();
            for &batch in &[1_usize, 2, 3, 7, 8] {
                let x: Vec<f32> = (0..batch * k)
                    .map(|i| ((i.wrapping_mul(37) % 101) as f32 - 50.0) * 0.03)
                    .collect();
                let d_x = DeviceSlice::upload(&ctx, &x).unwrap();
                let mut d_xq8 =
                    DeviceSlice::<u8>::zeroed(&ctx, Ptq1CudaKernels::pack16_x_bytes(nb, batch))
                        .unwrap();
                ptq.quantize_x_ptq1(&stream, &d_x, &mut d_xq8, k, batch)
                    .unwrap();

                let mut d_g = DeviceSlice::<f32>::zeroed(&ctx, batch * rows).unwrap();
                let mut d_u = DeviceSlice::<f32>::zeroed(&ctx, batch * rows).unwrap();
                let mut d_ref = DeviceSlice::<f32>::zeroed(&ctx, batch * rows).unwrap();
                let mut d_got = DeviceSlice::<f32>::zeroed(&ctx, batch * rows).unwrap();
                ptq.ptq1_0_mma_pack16_b(&stream, &d_wg, &d_xq8, &mut d_g, rows, k, batch)
                    .unwrap();
                ptq.ptq1_0_mma_pack16_b(&stream, &d_wu, &d_xq8, &mut d_u, rows, k, batch)
                    .unwrap();
                ptq.swiglu(&stream, &d_g, &d_u, &mut d_ref, batch * rows)
                    .unwrap();
                ptq.ptq1_0_mma_pack16_swiglu_b(
                    &stream, &d_wg, &d_wu, &d_xq8, &mut d_got, rows, k, batch,
                )
                .unwrap();

                let ref_v = d_ref.read_on(&stream).unwrap();
                let got_v = d_got.read_on(&stream).unwrap();
                assert!(
                    got_v
                        .iter()
                        .zip(&ref_v)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "swiglu_n8 v2 not bit-exact vs unfused (rows={rows}, k={k}, batch={batch})"
                );
            }
        }
    }

    #[test]
    fn cuda_lora_matches_f64_oracle() {
        let Ok(cuda) = crate::ffi::cuda::Cuda::load() else {
            return;
        };
        let Ok(dev) = cuda.device(0) else {
            return;
        };
        let ctx = dev.context().unwrap();
        let stream = ctx.stream().unwrap();
        let ptq = Ptq1CudaKernels::load(&ctx).unwrap();

        for &(batch_n, in_dim, out_dim, rank) in &[
            (1_usize, 512_usize, 384_usize, 4_usize),
            (1_usize, 1024, 512, 32),
            (4_usize, 768, 512, 64),
            // Odd `in_dim` + non-multiple-of-4 `out_dim` exercises the unaligned
            // scalar fallback path alongside the 128-bit `v4.f32` fast path above.
            (2_usize, 259, 131, 8),
        ] {
            let scale = 16.0_f32 / (rank as f32);
            let x: Vec<f32> = (0..batch_n * in_dim)
                .map(|i| (((i * 37) % 101) as f32 - 50.0) * 0.02)
                .collect();
            let a_w: Vec<f32> = (0..rank * in_dim)
                .map(|i| (((i * 19) % 89) as f32 - 44.0) * 0.015)
                .collect();
            let b_w: Vec<f32> = (0..out_dim * rank)
                .map(|i| (((i * 23) % 83) as f32 - 41.0) * 0.015)
                .collect();
            let y0: Vec<f32> = (0..batch_n * out_dim)
                .map(|i| (((i * 11) % 53) as f32 - 26.0) * 0.05)
                .collect();

            let pair = crate::lora::LoraPair {
                layer: 0,
                target: crate::lora::LoraTarget::QProj,
                rank,
                in_dim,
                out_dim,
                scale,
                a: a_w.clone(),
                b: b_w.clone(),
            };
            let mut y_ref = y0.clone();
            crate::lora::lora_apply_ref_f64(&pair, &x, &mut y_ref, batch_n).unwrap();

            let d_x = DeviceSlice::upload(&ctx, &x).unwrap();
            let d_a = DeviceSlice::upload(&ctx, &a_w).unwrap();
            let d_b = DeviceSlice::upload(&ctx, &b_w).unwrap();
            let mut d_h = DeviceSlice::<f32>::zeroed(&ctx, batch_n * rank).unwrap();
            let mut d_y = DeviceSlice::upload(&ctx, &y0).unwrap();

            ptq.lora_add_f32(
                &stream, &d_x, &d_a, &d_b, &mut d_h, &mut d_y, batch_n, in_dim, out_dim, rank,
                scale,
            )
            .unwrap();
            let y_gpu = d_y.read_on(&stream).unwrap();
            assert!(
                y_gpu.iter().all(|v| v.is_finite()),
                "CUDA LoRA produced non-finite output for B={batch_n} in={in_dim} out={out_dim} r={rank}"
            );
            let max_err = y_gpu
                .iter()
                .zip(y_ref.iter())
                .map(|(g, r)| (g - r).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_err < 1e-4,
                "CUDA LoRA mismatch for B={batch_n} in={in_dim} out={out_dim} r={rank}: max_err={max_err}"
            );

            // Zero-B identity: zero B weights must leave y bit-exact with y0.
            let d_b_zero = DeviceSlice::upload(&ctx, &vec![0.0_f32; out_dim * rank]).unwrap();
            let mut d_y_zero = DeviceSlice::upload(&ctx, &y0).unwrap();
            ptq.lora_add_f32(
                &stream,
                &d_x,
                &d_a,
                &d_b_zero,
                &mut d_h,
                &mut d_y_zero,
                batch_n,
                in_dim,
                out_dim,
                rank,
                scale,
            )
            .unwrap();
            let y_zero_gpu = d_y_zero.read_on(&stream).unwrap();
            assert!(
                y_zero_gpu
                    .iter()
                    .zip(y0.iter())
                    .all(|(g, orig)| g.to_bits() == orig.to_bits()),
                "CUDA LoRA zero-B identity failed for B={batch_n} in={in_dim} out={out_dim} r={rank}"
            );

            // VRAM zeroization check (`DeviceSlice::zero_all_words`).
            d_a.zero_all_words().unwrap();
            d_b.zero_all_words().unwrap();
            d_h.zero_all_words().unwrap();
            assert!(d_a.read_on(&stream).unwrap().iter().all(|&v| v == 0.0));
            assert!(d_b.read_on(&stream).unwrap().iter().all(|&v| v == 0.0));
            assert!(d_h.read_on(&stream).unwrap().iter().all(|&v| v == 0.0));
        }
    }
}
