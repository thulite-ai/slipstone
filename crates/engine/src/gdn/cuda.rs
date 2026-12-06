//! Safe, typed, length-checked CUDA launch wrappers for the reusable
//! Gated DeltaNet + Sparse MoE PTX module ([`GDN_PTX`]).
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::integer_division,
    clippy::doc_markdown,
    reason = "shapes are checked with checked arithmetic at entry; grids are rounded-up quotients"
)]

use super::ptx;
use crate::Refusal;
use crate::ffi::cuda::{
    ApprovedPtx, Arg, Context, Function, KernelParam, LaunchDims, Module, Stream,
};
use crate::inkling2::{DeviceSlice, EntrySpec, exact_len, parse_entries, shape};

use KernelParam::{F32, Pointer as P, U32};

/// The reusable Gated DeltaNet + Sparse MoE PTX module.
pub const GDN_PTX: ApprovedPtx = ApprovedPtx::new("gdn-moe-v1", ptx::TEXT);

/// Every `.entry` of [`GDN_PTX`], in source order.
pub const GDN_ENTRIES: [EntrySpec; 5] = [
    EntrySpec {
        name: "gdn_conv_silu_f32",
        params: &[P, P, P, P, U32, U32],
    },
    EntrySpec {
        name: "gdn_qk_l2norm_f32",
        params: &[P, P, U32, U32, F32, F32],
    },
    EntrySpec {
        name: "gdn_step_f32",
        params: &[P, P, P, P, P, P, P, U32, U32, U32],
    },
    EntrySpec {
        name: "gdn_norm_gate_f32",
        params: &[P, P, P, P, U32, U32, F32],
    },
    EntrySpec {
        name: "moe_router_topk_softmax_f32",
        params: &[P, P, P, U32, U32],
    },
];

const CONV_SILU: usize = 0;
const QK_L2NORM: usize = 1;
const GDN_STEP: usize = 2;
const NORM_GATE: usize = 3;
const MOE_ROUTER: usize = 4;

fn u32_of(value: usize) -> Result<u32, Refusal> {
    u32::try_from(value).map_err(|_| Refusal::Size)
}

/// Loaded CUDA module holding all five reusable Gated DeltaNet + MoE kernels.
#[derive(Debug)]
pub struct GdnCudaKernels {
    module: Module,
    f: Vec<Function>,
}

impl GdnCudaKernels {
    /// Validate [`GDN_PTX`] against [`GDN_ENTRIES`], JIT-compile it for the
    /// active CUDA context, and bind every typed kernel entry.
    ///
    /// # Errors
    ///
    /// `Shape` if the PTX entries diverge from [`GDN_ENTRIES`]; driver JIT or
    /// symbol lookup failures as [`Refusal`].
    pub fn load(ctx: &Context) -> Result<Self, Refusal> {
        let declared = parse_entries(GDN_PTX.text())?;
        let expected: Vec<(String, Vec<KernelParam>)> = GDN_ENTRIES
            .iter()
            .map(|e| (e.name.to_owned(), e.params.to_vec()))
            .collect();
        if declared != expected {
            return Err(shape("gdn_ptx", "the .entry lists differ from GDN_ENTRIES"));
        }
        let module = ctx.load_approved(&GDN_PTX)?;
        let f = GDN_ENTRIES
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

    /// Launch causal depthwise 1D convolution (`kernel_size = keep + 1`) + SiLU,
    /// shifting `conv_hist` (`[keep, channels]`) in place.
    ///
    /// # Errors
    ///
    /// `Shape` if any buffer length mismatches `(channels, keep)` or `out`
    /// aliases an input; CUDA launch errors as [`Refusal`].
    pub fn conv_silu(
        &self,
        stream: &Stream,
        qkv_in: &DeviceSlice<f32>,
        conv_hist: &DeviceSlice<f32>,
        weights: &DeviceSlice<f32>,
        out: &DeviceSlice<f32>,
        channels: usize,
        keep: usize,
    ) -> Result<(), Refusal> {
        let kn = "gdn_conv_silu_f32";
        if channels == 0 {
            return Err(shape(kn, "channels must be non-zero"));
        }
        let kernel_size = keep.checked_add(1).ok_or(Refusal::Size)?;
        exact_len(kn, "qkv_in", Some(channels), qkv_in.len())?;
        if keep > 0 {
            exact_len(kn, "conv_hist", keep.checked_mul(channels), conv_hist.len())?;
        }
        exact_len(
            kn,
            "weights",
            channels.checked_mul(kernel_size),
            weights.len(),
        )?;
        exact_len(kn, "out", Some(channels), out.len())?;
        if out.is_same(qkv_in) || out.is_same(conv_hist) || out.is_same(weights) {
            return Err(shape(kn, "out aliases an input"));
        }
        let blocks = u32_of(channels.div_ceil(256))?;
        self.go(
            CONV_SILU,
            stream,
            LaunchDims::linear(blocks, 256),
            &[
                qkv_in.arg(),
                conv_hist.arg(),
                weights.arg(),
                out.arg(),
                Arg::U32(u32_of(channels)?),
                Arg::U32(u32_of(keep)?),
            ],
        )
    }

    /// Launch per-head L2 normalization:
    /// `out[h, i] = x[h, i] * scale / sqrt(sum(x[h]^2) + eps)`.
    ///
    /// # Errors
    ///
    /// `Shape` on dimension mismatch or non-positive `eps`; CUDA launch errors.
    pub fn qk_l2norm(
        &self,
        stream: &Stream,
        x: &DeviceSlice<f32>,
        out: &DeviceSlice<f32>,
        num_heads: usize,
        head_dim: usize,
        eps: f32,
        scale: f32,
    ) -> Result<(), Refusal> {
        let kn = "gdn_qk_l2norm_f32";
        if num_heads == 0 || head_dim == 0 || !eps.is_finite() || eps <= 0.0 || !scale.is_finite() {
            return Err(shape(kn, "invalid head shape, eps, or scale"));
        }
        let total = num_heads.checked_mul(head_dim);
        exact_len(kn, "x", total, x.len())?;
        exact_len(kn, "out", total, out.len())?;
        self.go(
            QK_L2NORM,
            stream,
            LaunchDims::linear(u32_of(num_heads)?, 32),
            &[
                x.arg(),
                out.arg(),
                Arg::U32(u32_of(num_heads)?),
                Arg::U32(u32_of(head_dim)?),
                Arg::F32(eps),
                Arg::F32(scale),
            ],
        )
    }

    /// Launch one Gated DeltaNet recurrent step updating `state` (`[nv, d, d]`)
    /// in place and writing `y` (`[nv, d]`).
    ///
    /// # Errors
    ///
    /// `Shape` on dimension/divisibility mismatch or aliasing; CUDA launch errors.
    pub fn step(
        &self,
        stream: &Stream,
        state: &DeviceSlice<f32>,
        q: &DeviceSlice<f32>,
        k: &DeviceSlice<f32>,
        v: &DeviceSlice<f32>,
        decay: &DeviceSlice<f32>,
        beta: &DeviceSlice<f32>,
        y: &DeviceSlice<f32>,
        num_k_heads: usize,
        num_v_heads: usize,
        head_dim: usize,
    ) -> Result<(), Refusal> {
        let kn = "gdn_step_f32";
        if num_k_heads == 0
            || num_v_heads == 0
            || head_dim == 0
            || !num_v_heads.is_multiple_of(num_k_heads)
        {
            return Err(shape(kn, "invalid head counts or head_dim"));
        }
        let state_len = num_v_heads
            .checked_mul(head_dim)
            .and_then(|v| v.checked_mul(head_dim));
        exact_len(kn, "state", state_len, state.len())?;
        exact_len(kn, "q", num_k_heads.checked_mul(head_dim), q.len())?;
        exact_len(kn, "k", num_k_heads.checked_mul(head_dim), k.len())?;
        exact_len(kn, "v", num_v_heads.checked_mul(head_dim), v.len())?;
        exact_len(kn, "decay", Some(num_v_heads), decay.len())?;
        exact_len(kn, "beta", Some(num_v_heads), beta.len())?;
        exact_len(kn, "y", num_v_heads.checked_mul(head_dim), y.len())?;
        if y.is_same(state) || y.is_same(q) || y.is_same(k) || y.is_same(v) {
            return Err(shape(kn, "y aliases an input"));
        }
        let dims = LaunchDims {
            grid: [u32_of(head_dim.div_ceil(4))?, u32_of(num_v_heads)?, 1],
            block: [128, 1, 1],
            shared_mem_bytes: 0,
        };
        self.go(
            GDN_STEP,
            stream,
            dims,
            &[
                state.arg(),
                q.arg(),
                k.arg(),
                v.arg(),
                decay.arg(),
                beta.arg(),
                y.arg(),
                Arg::U32(u32_of(num_k_heads)?),
                Arg::U32(u32_of(num_v_heads)?),
                Arg::U32(u32_of(head_dim)?),
            ],
        )
    }

    /// Launch fused per-head RMSNorm + SiLU output gate:
    /// `out[hv, i] = RMSNorm(y[hv], w, eps)[i] * SiLU(z[hv, i])`.
    ///
    /// # Errors
    ///
    /// `Shape` on dimension mismatch or non-positive `eps`; CUDA launch errors.
    pub fn norm_gate(
        &self,
        stream: &Stream,
        y: &DeviceSlice<f32>,
        z: &DeviceSlice<f32>,
        w: &DeviceSlice<f32>,
        out: &DeviceSlice<f32>,
        num_v_heads: usize,
        head_dim: usize,
        eps: f32,
    ) -> Result<(), Refusal> {
        let kn = "gdn_norm_gate_f32";
        if num_v_heads == 0 || head_dim == 0 || !eps.is_finite() || eps <= 0.0 {
            return Err(shape(kn, "invalid shape or eps"));
        }
        let total = num_v_heads.checked_mul(head_dim);
        exact_len(kn, "y", total, y.len())?;
        exact_len(kn, "z", total, z.len())?;
        exact_len(kn, "w", Some(head_dim), w.len())?;
        exact_len(kn, "out", total, out.len())?;
        self.go(
            NORM_GATE,
            stream,
            LaunchDims::linear(u32_of(num_v_heads)?, 32),
            &[
                y.arg(),
                z.arg(),
                w.arg(),
                out.arg(),
                Arg::U32(u32_of(num_v_heads)?),
                Arg::U32(u32_of(head_dim)?),
                Arg::F32(eps),
            ],
        )
    }

    /// Launch deterministic softmax + top-k MoE router across `rows` tokens
    /// (`n_experts <= 512`, `1 <= top_k <= n_experts`).
    ///
    /// # Errors
    ///
    /// `Shape` on dimension/limit mismatch; CUDA launch errors.
    pub fn moe_router_topk_softmax(
        &self,
        stream: &Stream,
        logits: &DeviceSlice<f32>,
        out_ids: &DeviceSlice<u32>,
        out_weights: &DeviceSlice<f32>,
        rows: usize,
        n_experts: usize,
        top_k: usize,
    ) -> Result<(), Refusal> {
        let kn = "moe_router_topk_softmax_f32";
        if rows == 0 || n_experts == 0 || n_experts > 512 || top_k == 0 || top_k > n_experts {
            return Err(shape(kn, "invalid rows, n_experts (<= 512), or top_k"));
        }
        exact_len(kn, "logits", rows.checked_mul(n_experts), logits.len())?;
        exact_len(kn, "out_ids", rows.checked_mul(top_k), out_ids.len())?;
        exact_len(
            kn,
            "out_weights",
            rows.checked_mul(top_k),
            out_weights.len(),
        )?;
        self.go(
            MOE_ROUTER,
            stream,
            LaunchDims::linear(u32_of(rows)?, 1),
            &[
                logits.arg(),
                out_ids.arg(),
                out_weights.arg(),
                Arg::U32(u32_of(n_experts)?),
                Arg::U32(u32_of(top_k)?),
            ],
        )
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "GPU kernel verification tests against reference oracle"
)]
mod tests {
    use super::*;
    use crate::gdn::reference::{
        gdn_conv_silu_step, gdn_decay_gate, gdn_norm_gate, gdn_qk_l2norm, gdn_recurrence_step,
        moe_route_topk_softmax,
    };

    fn cuda_device() -> Option<(Context, Stream)> {
        let Ok(cuda) = crate::ffi::cuda::Cuda::load() else {
            eprintln!("no CUDA driver: skipped");
            return None;
        };
        let Ok(dev) = cuda.device(0) else {
            eprintln!("no CUDA device: skipped");
            return None;
        };
        let ctx = dev.context().unwrap();
        let stream = ctx.stream().unwrap();
        Some((ctx, stream))
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f32, f32::max)
    }

    fn pattern(len: usize, seed: usize, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let x = ((i
                    .wrapping_mul(1_103_515_245)
                    .wrapping_add(seed * 97 + 12_345)
                    >> 16)
                    & 0x7fff) as f32
                    / 32768.0_f32;
                (x * 2.0 - 1.0) * scale
            })
            .collect()
    }

    #[test]
    fn gdn_ptx_header_and_entries_match() {
        let text = GDN_PTX.text();
        assert!(text.contains("\n.version 7.8\n.target sm_80\n.address_size 64\n"));
        assert_eq!(text.matches(".visible .entry ").count(), GDN_ENTRIES.len());
        assert_eq!(text.matches("\tret;").count(), GDN_ENTRIES.len());
        assert!(!text.contains("\texit;"));
        for line in text.lines().filter(|l| !l.trim_start().starts_with("//")) {
            if line.contains(".approx") {
                assert!(
                    line.contains("ex2.approx.f32"),
                    "unexpected approx instruction: {line}"
                );
            }
        }
        let parsed = parse_entries(text).unwrap();
        let expected: Vec<(String, Vec<KernelParam>)> = GDN_ENTRIES
            .iter()
            .map(|e| (e.name.to_owned(), e.params.to_vec()))
            .collect();
        assert_eq!(parsed, expected);
    }

    #[test]
    fn cuda_gdn_kernels_match_reference_at_qwen36_dimensions() {
        let Some((ctx, stream)) = cuda_device() else {
            return;
        };
        let kernels = GdnCudaKernels::load(&ctx).unwrap();

        // Exact Qwen 3.6 35B-A3B-MTP Gated DeltaNet + MoE dimensions:
        // nk = 16, nv = 32, head_dim = 128, conv_kernel = 4 (conv_c = 8192),
        // experts = 256, top_k = 8.
        let nk = 16_usize;
        let nv = 32_usize;
        let d = 128_usize;
        let conv_kernel = 4_usize;
        let keep = conv_kernel - 1;
        let conv_c = 2 * nk * d + nv * d; // 8192
        let eps = 1e-6_f32;

        // 1) Conv1D + SiLU over 6 sequential tokens (verifies rolling history).
        let weights_h = pattern(conv_c * conv_kernel, 1, 0.35);
        let mut hist_ref = vec![0.0_f32; keep * conv_c];
        let d_weights = DeviceSlice::upload(&ctx, &weights_h).unwrap();
        let d_hist = DeviceSlice::zeroed(&ctx, keep * conv_c).unwrap();
        let d_qkv_in = DeviceSlice::scratch(&ctx, conv_c).unwrap();
        let d_conv_out = DeviceSlice::scratch(&ctx, conv_c).unwrap();
        let mut worst_conv = 0.0_f32;
        for step in 0..6_usize {
            let qkv = pattern(conv_c, 10 + step, 1.2);
            let want = gdn_conv_silu_step(&qkv, &mut hist_ref, &weights_h, conv_kernel);
            d_qkv_in.write(&qkv).unwrap();
            kernels
                .conv_silu(
                    &stream,
                    &d_qkv_in,
                    &d_hist,
                    &d_weights,
                    &d_conv_out,
                    conv_c,
                    keep,
                )
                .unwrap();
            let got = d_conv_out.read_on(&stream).unwrap();
            worst_conv = worst_conv.max(max_abs_diff(&got, &want));
        }
        let got_hist = d_hist.read_on(&stream).unwrap();
        assert!(
            worst_conv < 1e-4,
            "gdn_conv_silu_f32 drift too large: {worst_conv}"
        );
        assert_eq!(got_hist, hist_ref, "conv history mismatch");

        // 2) Per-head Q/K L2 norm + 1/sqrt(d) scaling on Q.
        let q_in = pattern(nk * d, 30, 1.5);
        let k_in = pattern(nk * d, 31, 1.5);
        let (q_want, k_want) = gdn_qk_l2norm(&q_in, &k_in, nk, d, eps);
        let d_q_in = DeviceSlice::upload(&ctx, &q_in).unwrap();
        let d_k_in = DeviceSlice::upload(&ctx, &k_in).unwrap();
        let d_q_out = DeviceSlice::scratch(&ctx, nk * d).unwrap();
        let d_k_out = DeviceSlice::scratch(&ctx, nk * d).unwrap();
        kernels
            .qk_l2norm(
                &stream,
                &d_q_in,
                &d_q_out,
                nk,
                d,
                eps,
                1.0 / (d as f32).sqrt(),
            )
            .unwrap();
        kernels
            .qk_l2norm(&stream, &d_k_in, &d_k_out, nk, d, eps, 1.0)
            .unwrap();
        let q_got = d_q_out.read_on(&stream).unwrap();
        let k_got = d_k_out.read_on(&stream).unwrap();
        assert!(
            max_abs_diff(&q_got, &q_want) < 1e-5,
            "q l2norm diff: {}",
            max_abs_diff(&q_got, &q_want)
        );
        assert!(
            max_abs_diff(&k_got, &k_want) < 1e-5,
            "k l2norm diff: {}",
            max_abs_diff(&k_got, &k_want)
        );

        // 3) 16-token multi-step Gated DeltaNet recurrence across full [32, 128, 128] state.
        let mut state_ref = vec![0.0_f32; nv * d * d];
        let d_state = DeviceSlice::zeroed(&ctx, nv * d * d).unwrap();
        let d_v = DeviceSlice::scratch(&ctx, nv * d).unwrap();
        let d_decay = DeviceSlice::scratch(&ctx, nv).unwrap();
        let d_beta = DeviceSlice::scratch(&ctx, nv).unwrap();
        let d_y = DeviceSlice::scratch(&ctx, nv * d).unwrap();
        let ssm_a = vec![-0.4_f32; nv];
        let dt_bias = vec![0.25_f32; nv];
        let mut worst_y = 0.0_f32;
        for step in 0..16_usize {
            let (q_s, k_s) = gdn_qk_l2norm(
                &pattern(nk * d, 100 + step * 3, 1.0),
                &pattern(nk * d, 101 + step * 3, 1.0),
                nk,
                d,
                eps,
            );
            let v_s = pattern(nv * d, 102 + step * 3, 0.8);
            let alpha = pattern(nv, 200 + step, 0.5);
            let beta_raw = pattern(nv, 250 + step, 0.7);
            let (decay, beta) = gdn_decay_gate(&alpha, &beta_raw, &ssm_a, &dt_bias);

            let y_want =
                gdn_recurrence_step(&mut state_ref, &q_s, &k_s, &v_s, &decay, &beta, nk, nv, d);

            d_q_out.write(&q_s).unwrap();
            d_k_out.write(&k_s).unwrap();
            d_v.write(&v_s).unwrap();
            d_decay.write(&decay).unwrap();
            d_beta.write(&beta).unwrap();
            kernels
                .step(
                    &stream, &d_state, &d_q_out, &d_k_out, &d_v, &d_decay, &d_beta, &d_y, nk, nv, d,
                )
                .unwrap();
            let y_got = d_y.read_on(&stream).unwrap();
            worst_y = worst_y.max(max_abs_diff(&y_got, &y_want));
        }
        let state_got = d_state.read_on(&stream).unwrap();
        let state_diff = max_abs_diff(&state_got, &state_ref);
        assert!(worst_y < 1e-4, "16-step gdn_step_f32 y diff: {worst_y}");
        assert!(
            state_diff < 1e-4,
            "16-step gdn_step_f32 state diff: {state_diff}"
        );

        // 4) Per-head RMSNorm + SiLU gate.
        let y_in = pattern(nv * d, 300, 1.2);
        let z_in = pattern(nv * d, 301, 1.5);
        let norm_w = pattern(d, 302, 0.5)
            .into_iter()
            .map(|v| v + 1.0)
            .collect::<Vec<_>>();
        let ng_want = gdn_norm_gate(&y_in, &z_in, &norm_w, nv, d, eps);
        let d_y_in = DeviceSlice::upload(&ctx, &y_in).unwrap();
        let d_z_in = DeviceSlice::upload(&ctx, &z_in).unwrap();
        let d_norm_w = DeviceSlice::upload(&ctx, &norm_w).unwrap();
        let d_ng_out = DeviceSlice::scratch(&ctx, nv * d).unwrap();
        kernels
            .norm_gate(&stream, &d_y_in, &d_z_in, &d_norm_w, &d_ng_out, nv, d, eps)
            .unwrap();
        let ng_got = d_ng_out.read_on(&stream).unwrap();
        assert!(
            max_abs_diff(&ng_got, &ng_want) < 1e-4,
            "gdn_norm_gate_f32 diff: {}",
            max_abs_diff(&ng_got, &ng_want)
        );

        // 5) 256-expert top-8 softmax router across 4 rows.
        let rows = 4_usize;
        let n_experts = 256_usize;
        let top_k = 8_usize;
        let logits = pattern(rows * n_experts, 400, 3.0);
        let d_logits = DeviceSlice::upload(&ctx, &logits).unwrap();
        let d_ids: DeviceSlice<u32> = DeviceSlice::scratch(&ctx, rows * top_k).unwrap();
        let d_w: DeviceSlice<f32> = DeviceSlice::scratch(&ctx, rows * top_k).unwrap();
        kernels
            .moe_router_topk_softmax(&stream, &d_logits, &d_ids, &d_w, rows, n_experts, top_k)
            .unwrap();
        let got_ids = d_ids.read_on(&stream).unwrap();
        let got_w = d_w.read_on(&stream).unwrap();
        for r in 0..rows {
            let row_logits = &logits[r * n_experts..(r + 1) * n_experts];
            let (want_ids, want_w) = moe_route_topk_softmax(row_logits, top_k);
            let row_got_ids = &got_ids[r * top_k..(r + 1) * top_k];
            let row_got_w = &got_w[r * top_k..(r + 1) * top_k];
            assert_eq!(row_got_ids, want_ids.as_slice(), "router ids row {r}");
            assert!(
                max_abs_diff(row_got_w, &want_w) < 1e-5,
                "router weights row {r} diff: {}",
                max_abs_diff(row_got_w, &want_w)
            );
        }
    }
}
