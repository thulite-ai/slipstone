//! Phase 12's kernels against host references (the tensor-core GEMM's
//! three epilogues over partial tiles, the `f32` GEMM, layer norm, the 2D
//! RoPE, attention, the row add, gather and scatter, and the wrappers'
//! refusals), a synthetic tower with 64-wide heads on the device against
//! [`encode_cpu`], and (with `SLIPSTONE_TEST_MMPROJ_GGUF`) the real Inkling 2 Mini
//! tower on 40, 80 and 120 pixel PNG and JPEG images: every token's cosine
//! with the CPU encoder's at least 0.9999, no device allocation left, and
//! a 640 x 640 image's time. Skips on a host without CUDA.
#![forbid(unsafe_code)]
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::integer_division,
    clippy::many_single_char_names,
    clippy::float_cmp,
    reason = "test fixtures over small constant shapes"
)]

use super::super::DeviceSlice;
use super::super::engine::Noise;
use super::super::host::{bf16_to_f32, f32_to_bf16};
use super::super::vision::{
    Bf16Rows, MmprojWeights, PreprocessedImage, RgbImage, VisionBlock, VisionEmbeddings,
    VisionSpec, adler32, crc32, decode_data_url, encode_cpu, gelu_erf, layer_norm,
    preprocess_image,
};
use super::super::vision_cuda::{VisionCuda, merge_rows, rope_table};
use super::{GemmEpilogue, Inkling2P12Kernels, P12_ENTRIES};
use crate::ffi::cuda::{Context, Cuda, Stream};

fn device() -> Option<(Cuda, Context, Stream)> {
    let Ok(cuda) = Cuda::load() else {
        eprintln!("no CUDA driver: skipped");
        return None;
    };
    let Ok(dev) = cuda.device(0) else {
        eprintln!("no CUDA device: skipped");
        return None;
    };
    let ctx = dev.context().unwrap();
    let s = ctx.stream().unwrap();
    Some((cuda, ctx, s))
}

fn draw(noise: &mut Noise, n: usize, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|_| ((noise.next_u64() >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0 * scale)
        .collect()
}

fn bf16s(noise: &mut Noise, n: usize, scale: f32) -> Vec<u16> {
    draw(noise, n, scale).into_iter().map(f32_to_bf16).collect()
}

/// Whether `got` is within `rel` of `want` relative to `mag` (each
/// value's sum of absolute terms), or `abs`.
fn close(got: &[f32], want: &[f64], mag: &[f64], rel: f64, abs: f64) {
    assert_eq!(got.len(), want.len());
    for (i, ((&g, &w), &m)) in got.iter().zip(want).zip(mag).enumerate() {
        let err = (f64::from(g) - w).abs();
        assert!(err <= rel * m + abs, "{i}: {g} against {w} (scale {m})");
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let (mut ab, mut aa, mut bb) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (f64::from(x), f64::from(y));
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    ab / (aa.sqrt() * bb.sqrt())
}

/// The lowest token cosine of `gpu` against `cpu` (same shape).
fn worst_cosine(gpu: &VisionEmbeddings, cpu: &VisionEmbeddings) -> f64 {
    assert_eq!(
        (gpu.tokens(), gpu.dim(), gpu.merged_w()),
        (cpu.tokens(), cpu.dim(), cpu.merged_w())
    );
    let d = cpu.dim();
    (0..cpu.tokens())
        .map(|t| {
            cosine(
                &gpu.values()[t * d..(t + 1) * d],
                &cpu.values()[t * d..(t + 1) * d],
            )
        })
        .fold(f64::INFINITY, f64::min)
}

#[test]
fn the_module_declares_its_entries_and_compiles() {
    let declared = super::super::parse_entries(super::INKLING2_P12_PTX.text()).unwrap();
    assert_eq!(declared.len(), P12_ENTRIES.len());
    for ((name, params), e) in declared.iter().zip(&P12_ENTRIES) {
        assert_eq!((name.as_str(), params.as_slice()), (e.name, e.params));
    }
    let Some((cuda, ctx, _s)) = device() else {
        return;
    };
    {
        let k = Inkling2P12Kernels::load(&ctx).unwrap();
        for f in k.functions() {
            assert_eq!(f.local_bytes().unwrap(), 0, "{}: local memory", f.name());
            assert!(f.registers().unwrap() <= 255, "{}", f.name());
        }
        drop(k);
    }
    drop(ctx);
    assert_eq!(cuda.live_allocations(), (0, 0));
}

/// The tensor-core GEMM over a partial row tile and two column tiles,
/// strided and offset rows, each epilogue, with and without a bias: the
/// host's sums of the bf16-rounded activations times the weights.
#[test]
fn the_tensor_core_gemm_is_the_rounded_product() {
    let Some((cuda, ctx, s)) = device() else {
        return;
    };
    {
        let k = Inkling2P12Kernels::load(&ctx).unwrap();
        let mut noise = Noise(0x0012_6e44);
        let (m, n, kk) = (37, 128, 48);
        let (ldx, xoff, ldy, yoff) = (kk + 6, 4, n + 2, 2);
        let x = draw(&mut noise, xoff + m * ldx, 2.0);
        let w = bf16s(&mut noise, n * kk, 0.5);
        let bias = draw(&mut noise, n, 1.0);
        let ls = draw(&mut noise, n, 1.5);
        let y0 = draw(&mut noise, yoff + m * ldy, 1.0);
        let xd = DeviceSlice::upload(&ctx, &x).unwrap();
        let wd = DeviceSlice::upload(&ctx, &w).unwrap();
        let bd = DeviceSlice::upload(&ctx, &bias).unwrap();
        let lsd = DeviceSlice::upload(&ctx, &ls).unwrap();
        for (epi, with_bias) in [
            (GemmEpilogue::Plain, true),
            (GemmEpilogue::Plain, false),
            (GemmEpilogue::Gelu, true),
            (GemmEpilogue::Residual, true),
        ] {
            let yd = DeviceSlice::upload(&ctx, &y0).unwrap();
            k.gemm_bf16(
                &s,
                (&xd, ldx, xoff),
                (&wd, with_bias.then_some(&bd)),
                (&yd, ldy, yoff),
                (m, n, kk),
                (epi, Some(&lsd)),
            )
            .unwrap();
            let got = yd.read_on(&s).unwrap();
            let (mut want, mut mag, mut gv) = (Vec::new(), Vec::new(), Vec::new());
            for r in 0..m {
                for c in 0..n {
                    let mut acc = 0.0_f64;
                    let mut sz = 0.0_f64;
                    for q in 0..kk {
                        let a = f64::from(bf16_to_f32(f32_to_bf16(x[xoff + r * ldx + q])));
                        let b = f64::from(bf16_to_f32(w[c * kk + q]));
                        acc += a * b;
                        sz += (a * b).abs();
                    }
                    if with_bias {
                        acc += f64::from(bias[c]);
                        sz += f64::from(bias[c]).abs();
                    }
                    let at = yoff + r * ldy + c;
                    let v = match epi {
                        GemmEpilogue::Plain => acc,
                        GemmEpilogue::Gelu => f64::from(gelu_erf(acc as f32)),
                        GemmEpilogue::Residual => {
                            sz = sz * f64::from(ls[c]).abs() + f64::from(y0[at]).abs();
                            f64::from(y0[at]) + f64::from(ls[c]) * acc
                        }
                    };
                    want.push(v);
                    mag.push(sz);
                    gv.push(got[at]);
                }
            }
            close(&gv, &want, &mag, 2e-6, 1e-6);
            // The padding around the rows is untouched.
            for (i, (&g, &o)) in got.iter().zip(&y0).enumerate() {
                let (r, c) = ((i.max(yoff) - yoff) / ldy, (i.max(yoff) - yoff) % ldy);
                if i < yoff || r >= m || c >= n {
                    assert_eq!(g, o, "{i} outside the product");
                }
            }
        }
        // Refused: a partial column tile, a k off the step, an odd offset,
        // a residual without its scale, an output that is the input, rows
        // past the buffer.
        let yd = DeviceSlice::upload(&ctx, &y0).unwrap();
        let go = |x: (&DeviceSlice<f32>, usize, usize),
                  y: (&DeviceSlice<f32>, usize, usize),
                  mnk: (usize, usize, usize),
                  e: (GemmEpilogue, Option<&DeviceSlice<f32>>)| {
            k.gemm_bf16(&s, x, (&wd, None), y, mnk, e).is_err()
        };
        let plain = (GemmEpilogue::Plain, None);
        assert!(go((&xd, ldx, xoff), (&yd, ldy, yoff), (m, 96, kk), plain));
        assert!(go((&xd, ldx, xoff), (&yd, ldy, yoff), (m, n, 40), plain));
        assert!(go((&xd, ldx, 3), (&yd, ldy, yoff), (m, n, kk), plain));
        assert!(go(
            (&xd, ldx, xoff),
            (&yd, ldy, yoff),
            (m, n, kk),
            (GemmEpilogue::Residual, None)
        ));
        assert!(go((&xd, ldx, xoff), (&xd, ldx, xoff), (m, n, kk), plain));
        assert!(go(
            (&xd, ldx, xoff),
            (&yd, ldy, yoff),
            (m + 1, n, kk),
            plain
        ));
        drop((k, xd, wd, bd, lsd, yd));
    }
    drop((s, ctx));
    assert_eq!(cuda.live_allocations(), (0, 0));
}

/// The `f32` GEMM, layer norm (in place and not), the RoPE, attention, the
/// row add, gather and scatter against host references.
#[test]
fn the_tower_kernels_are_their_references() {
    let Some((cuda, ctx, s)) = device() else {
        return;
    };
    {
        let k = Inkling2P12Kernels::load(&ctx).unwrap();
        let mut noise = Noise(0x0012_7a11);
        let up = |v: &[f32]| DeviceSlice::upload(&ctx, v).unwrap();

        // f32 GEMM into rows from the second, 21 rows, k 40 (no full tile).
        let (m, n, kk) = (21, 32, 40);
        let x = draw(&mut noise, m * kk, 1.0);
        let w = draw(&mut noise, n * kk, 1.0);
        let b = draw(&mut noise, n, 1.0);
        let yd = DeviceSlice::<f32>::zeroed(&ctx, (m + 1) * n).unwrap();
        k.gemm_f32(
            &s,
            &up(&x),
            (&up(&w), Some(&up(&b))),
            (&yd, n, n),
            (m, n, kk),
        )
        .unwrap();
        let got = yd.read_on(&s).unwrap();
        assert!(got[..n].iter().all(|&v| v == 0.0), "row 0 untouched");
        let (mut want, mut mag) = (Vec::new(), Vec::new());
        for r in 0..m {
            for c in 0..n {
                let mut acc = f64::from(b[c]);
                let mut sz = acc.abs();
                for q in 0..kk {
                    let p = f64::from(x[r * kk + q]) * f64::from(w[c * kk + q]);
                    acc += p;
                    sz += p.abs();
                }
                want.push(acc);
                mag.push(sz);
            }
        }
        close(&got[n..], &want, &mag, 1e-6, 1e-7);

        // Layer norm: 5 rows of 300 (a partial pass of 256 threads).
        let (rows, d) = (5, 300);
        let x = draw(&mut noise, rows * d, 3.0)
            .iter()
            .map(|v| v + 1.5)
            .collect::<Vec<_>>();
        let (lw, lb) = (draw(&mut noise, d, 1.0), draw(&mut noise, d, 1.0));
        let want = layer_norm(&x, d, &lw, &lb, 1e-6);
        let xd = up(&x);
        let yd = DeviceSlice::<f32>::zeroed(&ctx, rows * d).unwrap();
        k.layernorm(&s, &xd, (&up(&lw), &up(&lb)), &yd, (rows, d), 1e-6)
            .unwrap();
        let got = yd.read_on(&s).unwrap();
        k.layernorm(&s, &xd, (&up(&lw), &up(&lb)), &xd, (rows, d), 1e-6)
            .unwrap();
        assert_eq!(xd.read_on(&s).unwrap(), got, "in place the same");
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() <= 2e-5 * (1.0 + w.abs()), "{g} against {w}");
        }

        // RoPE: 3 tokens, 2 heads of 64, q and k turned, v not.
        let (nt, heads, hd) = (3, 2, 64);
        let dd = heads * hd;
        let qkv = draw(&mut noise, nt * 3 * dd, 1.0);
        let pos = [(0, 0), (1, 1), (2, 1)];
        let table = rope_table(&pos, hd);
        assert_eq!(table.len(), nt * hd);
        let qd = up(&qkv);
        k.rope2d(&s, (&qd, 3 * dd, dd), &up(&table), (nt, heads, hd))
            .unwrap();
        let got = qd.read_on(&s).unwrap();
        for t in 0..nt {
            for part in 0..3 {
                for h in 0..heads {
                    for i in 0..hd / 2 {
                        let at = t * 3 * dd + part * dd + h * hd + 2 * i;
                        let (e0, o0) = (qkv[at], qkv[at + 1]);
                        let (c, sn) =
                            (table[(t * hd / 2 + i) * 2], table[(t * hd / 2 + i) * 2 + 1]);
                        let want = if part == 2 {
                            (e0, o0)
                        } else {
                            (e0 * c - o0 * sn, e0 * sn + o0 * c)
                        };
                        assert_eq!((got[at], got[at + 1]), want, "{t} {part} {h} {i}");
                    }
                }
            }
        }
        // An odd stride or key offset is refused (8-byte pair loads).
        let tb = up(&table);
        let wide = up(&vec![0.0; nt * (3 * dd + 1) + 1]);
        assert!(
            k.rope2d(&s, (&wide, 3 * dd + 1, dd), &tb, (nt, heads, hd))
                .is_err()
        );
        assert!(
            k.rope2d(&s, (&wide, 3 * dd, dd + 1), &tb, (nt, heads, hd))
                .is_err()
        );
        // The class token at 0 is not turned; position 1's first angle is 1.
        assert_eq!((table[0], table[1]), (1.0, 0.0));
        assert_eq!((table[hd], table[hd + 1]), (1.0_f32.cos(), 1.0_f32.sin()));

        // Attention: 45 tokens (a partial lane pass), 3 heads.
        let (nt, heads) = (45, 3);
        let dd = heads * 64;
        let qkv = draw(&mut noise, nt * 3 * dd, 1.5);
        let out = DeviceSlice::<f32>::zeroed(&ctx, nt * dd).unwrap();
        let scale = 0.125_f32;
        k.attention(
            &s,
            (&up(&qkv), 3 * dd, dd, 2 * dd),
            &out,
            (nt, heads),
            scale,
        )
        .unwrap();
        // A stride or offset not a multiple of 4 is refused (16-byte loads).
        let wide = up(&vec![0.0; nt * (3 * dd + 2) + 2]);
        for (ld, ko, vo) in [
            (3 * dd + 2, dd, 2 * dd),
            (3 * dd, dd + 2, 2 * dd + 4),
            (3 * dd, dd, 2 * dd + 2),
        ] {
            assert!(
                k.attention(&s, (&wide, ld, ko, vo), &out, (nt, heads), scale)
                    .is_err(),
                "{ld} {ko} {vo}"
            );
        }
        let got = out.read_on(&s).unwrap();
        for i in 0..nt {
            for h in 0..heads {
                let q = &qkv[i * 3 * dd + h * 64..][..64];
                let sc: Vec<f64> = (0..nt)
                    .map(|j| {
                        let kr = &qkv[j * 3 * dd + dd + h * 64..][..64];
                        q.iter()
                            .zip(kr)
                            .map(|(a, b)| f64::from(*a) * f64::from(*b))
                            .sum::<f64>()
                            * f64::from(scale)
                    })
                    .collect();
                let mx = sc.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let ex: Vec<f64> = sc.iter().map(|v| (v - mx).exp()).collect();
                let z: f64 = ex.iter().sum();
                for e in 0..64 {
                    let want: f64 = (0..nt)
                        .map(|j| ex[j] / z * f64::from(qkv[j * 3 * dd + 2 * dd + h * 64 + e]))
                        .sum();
                    let g = f64::from(got[i * dd + h * 64 + e]);
                    assert!((g - want).abs() < 2e-5, "{i} {h} {e}: {g} against {want}");
                }
            }
        }

        // Add (the first row set), gather and scatter.
        let a = draw(&mut noise, 40, 1.0);
        let y0 = draw(&mut noise, 40, 1.0);
        let yd = up(&y0);
        k.add_rows(&s, &yd, &up(&a), (40, 8)).unwrap();
        let got = yd.read_on(&s).unwrap();
        for i in 0..40 {
            let want = if i < 8 { a[i] } else { y0[i] + a[i] };
            assert_eq!(got[i], want, "{i}");
        }
        let src = draw(&mut noise, 6 * 8, 1.0);
        let idx = [5_u32, 0, 3, 3];
        let outd = DeviceSlice::<f32>::zeroed(&ctx, 4 * 8).unwrap();
        let sd = up(&src);
        k.gather_rows(
            &s,
            (&sd, 6),
            (&DeviceSlice::upload(&ctx, &idx).unwrap(), &idx),
            &outd,
            8,
        )
        .unwrap();
        let got = outd.read_on(&s).unwrap();
        for (r, &i) in idx.iter().enumerate() {
            assert_eq!(
                &got[r * 8..r * 8 + 8],
                &src[i as usize * 8..i as usize * 8 + 8]
            );
        }
        assert!(
            k.gather_rows(
                &s,
                (&sd, 6),
                (&DeviceSlice::upload(&ctx, &[6_u32]).unwrap(), &[6]),
                &outd,
                8
            )
            .is_err(),
            "an index past x"
        );
        let dst0 = draw(&mut noise, 7 * 12, 1.0);
        let dd = up(&dst0);
        k.rows_scatter(&s, (&sd, 1), (&dd, 2, 12), (3, 8)).unwrap();
        let got = dd.read_on(&s).unwrap();
        for r in 0..7 {
            for c in 0..12 {
                let want = if (2..5).contains(&r) && c < 8 {
                    src[(r - 1) * 8 + c]
                } else {
                    dst0[r * 12 + c]
                };
                assert_eq!(got[r * 12 + c], want, "{r} {c}");
            }
        }
        assert!(k.rows_scatter(&s, (&sd, 4), (&dd, 2, 12), (3, 8)).is_err());
        assert!(k.rows_scatter(&s, (&sd, 0), (&dd, 5, 12), (3, 8)).is_err());
        drop(k);
    }
    drop((s, ctx));
    assert_eq!(cuda.live_allocations(), (0, 0));
}

/// The merge gathers each window row-major, the class row skipped.
#[test]
fn the_merge_rows_are_the_cpu_merges() {
    // A 4 x 2 grid, merge 2: two tokens, each its window's rows.
    assert_eq!(merge_rows(4, 2, 2), vec![1, 2, 5, 6, 3, 4, 7, 8]);
}

/// A synthetic tower of Inkling 2's form at small widths (128 wide, two
/// heads of 64, an FFN of 256, two blocks, a projector of 256 then 128).
fn synthetic(seed: u64) -> MmprojWeights {
    let mut noise = Noise(seed);
    let (d, f, proj, inner) = (128, 256, 128, 256);
    let spec = VisionSpec {
        projection_dim: proj,
        image_size: 80,
        patch_size: 20,
        embed_dim: d,
        ffn_dim: f,
        blocks: 2,
        heads: 2,
        spatial_merge: 2,
        layer_norm_eps: 1e-6,
        image_mean: [0.5, 0.5, 0.5],
        image_std: [0.5, 0.5, 0.5],
    };
    let mut v = |n: usize, sc: f32| draw(&mut noise, n, sc);
    let mut blocks = Vec::new();
    for _ in 0..2 {
        let mut mat = |rows: usize, k: usize, sc: f32| {
            Bf16Rows::new(
                rows,
                k,
                v(rows * k, sc).into_iter().map(f32_to_bf16).collect(),
            )
            .unwrap()
        };
        let (q, kk, vv, out) = (
            mat(d, d, 0.15),
            mat(d, d, 0.15),
            mat(d, d, 0.15),
            mat(d, d, 0.1),
        );
        let (upm, down) = (mat(f, d, 0.1), mat(d, f, 0.08));
        blocks.push(VisionBlock {
            ln1_w: v(d, 0.3).iter().map(|x| 1.0 + x).collect(),
            ln1_b: v(d, 0.1),
            ln2_w: v(d, 0.3).iter().map(|x| 1.0 + x).collect(),
            ln2_b: v(d, 0.1),
            ls1: v(d, 0.5),
            ls2: v(d, 0.5),
            q,
            q_b: v(d, 0.1),
            k: kk,
            k_b: v(d, 0.1),
            v: vv,
            v_b: v(d, 0.1),
            out,
            out_b: v(d, 0.1),
            up: upm,
            up_b: v(f, 0.1),
            down,
            down_b: v(d, 0.1),
        });
    }
    let side = 4;
    let mut mat = |rows: usize, k: usize, sc: f32| {
        Bf16Rows::new(
            rows,
            k,
            v(rows * k, sc).into_iter().map(f32_to_bf16).collect(),
        )
        .unwrap()
    };
    let mm1 = mat(inner, 4 * d, 0.08);
    let mm2 = mat(proj, inner, 0.1);
    MmprojWeights {
        class_embd: v(d, 0.5),
        class_pos: v(d, 0.5),
        patch_embd: v(d * 1200, 0.05),
        patch_bias: Some(v(d, 0.1)),
        position: v(side * side * d, 0.3),
        blocks,
        pre_ln_w: v(d, 0.3).iter().map(|x| 1.0 + x).collect(),
        pre_ln_b: v(d, 0.1),
        mm1,
        mm1_b: Some(v(inner, 0.1)),
        mm2,
        mm2_b: None,
        tensors: 0,
        spec,
    }
}

fn pattern(w: u32, h: u32) -> Vec<u8> {
    let mut v = Vec::new();
    for y in 0..h {
        for x in 0..w {
            for c in 0..3 {
                v.push(((x * 37 + y * 91 + c * 53 + (x * y) % 17 + (x ^ y) * 5) & 255) as u8);
            }
        }
    }
    v
}

#[test]
fn a_synthetic_tower_on_the_device_is_the_cpu_encoders() {
    let Some((cuda, ctx, s)) = device() else {
        return;
    };
    let w = synthetic(0x0012_5eed);
    {
        let vc = VisionCuda::load(&ctx).unwrap();
        let held = ctx.live_allocations();
        // 80 x 40 (a 4 x 2 grid, two tokens, the table resized) and 80 x 80
        // (the table's own grid).
        for (wd, ht) in [(80, 40), (80, 80), (120, 80)] {
            let img = RgbImage::new(wd, ht, pattern(wd, ht)).unwrap();
            let p = preprocess_image(&w.spec, &img).unwrap();
            let cpu = encode_cpu(&w, &p).unwrap();
            let (gpu, stats) = vc.encode_to_host(&ctx, &s, &w, &p).unwrap();
            let c = worst_cosine(&gpu, &cpu);
            eprintln!(
                "synthetic {wd}x{ht}: {} tokens, worst cosine {c:.7}, {stats:?}",
                cpu.tokens()
            );
            assert!(c >= 0.9999, "{wd}x{ht}: cosine {c}");
            assert_eq!(ctx.live_allocations(), held, "{wd}x{ht}: scratch left");
        }
        // An image made for another tower (another merge) is refused.
        let mut other = w.spec.clone();
        other.spatial_merge = 4;
        let img = RgbImage::new(80, 80, pattern(80, 80)).unwrap();
        let p1 = preprocess_image(&other, &img).unwrap();
        assert!(vc.encode(&ctx, &s, &w, &p1).is_err());
        assert_eq!(ctx.live_allocations(), held);
        drop(vc);
    }
    drop((s, ctx));
    assert_eq!(cuda.live_allocations(), (0, 0));
}

/// `img` as a PNG of stored deflate blocks (filter 0 rows), through its
/// `data:` URL.
fn png_url(w: u32, h: u32, rgb: &[u8]) -> String {
    let mut raw = Vec::new();
    for row in rgb.chunks(w as usize * 3) {
        raw.push(0);
        raw.extend_from_slice(row);
    }
    let mut z = vec![0x78, 0x01];
    let blocks: Vec<&[u8]> = raw.chunks(65_535).collect();
    for (i, b) in blocks.iter().enumerate() {
        z.push(u8::from(i + 1 == blocks.len()));
        let n = b.len() as u16;
        z.extend_from_slice(&n.to_le_bytes());
        z.extend_from_slice(&(!n).to_le_bytes());
        z.extend_from_slice(b);
    }
    z.extend_from_slice(&adler32(&raw).to_be_bytes());
    let chunk = |ty: &[u8; 4], body: &[u8]| {
        let mut out = (body.len() as u32).to_be_bytes().to_vec();
        out.extend_from_slice(ty);
        out.extend_from_slice(body);
        out.extend_from_slice(&crc32(&[ty, body]).to_be_bytes());
        out
    };
    let mut ihdr = w.to_be_bytes().to_vec();
    ihdr.extend_from_slice(&h.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    let mut png = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
    png.extend(chunk(b"IHDR", &ihdr));
    png.extend(chunk(b"IDAT", &z));
    png.extend(chunk(b"IEND", &[]));
    format!("data:image/png;base64,{}", base64(&png))
}

fn base64(bytes: &[u8]) -> String {
    const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for c in bytes.chunks(3) {
        let n = (u32::from(c[0]) << 16)
            | (u32::from(*c.get(1).unwrap_or(&0)) << 8)
            | u32::from(*c.get(2).unwrap_or(&0));
        for k in 0..4 {
            if k <= c.len() {
                out.push(char::from(A[((n >> (18 - 6 * k)) & 63) as usize]));
            } else {
                out.push('=');
            }
        }
    }
    out
}

/// A 40 x 40 JPEG (PIL 13.0.0, quality 90, 4:2:0; sha256 5a9174fe…947af47).
const JPEG_40: &str = concat!(
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAMCAgMCAgMDAwMEAwMEBQgFBQQEBQoHBwYIDAoMDAsKCwsNDhIQDQ4R",
    "DgsLEBYQERMUFRUVDA8XGBYUGBIUFRT/2wBDAQMEBAUEBQkFBQkUDQsNFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQU",
    "FBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBT/wAARCAAoACgDASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAA",
    "AAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAk",
    "M2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKT",
    "lJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QA",
    "HwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdh",
    "cRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hp",
    "anN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk",
    "5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwD4G03w50+T9K6nTfDnT5a6nTfDnT5a0tUe18MWST3CGR3JWOJS",
    "AWOM9+3TJ5xkV+5SxlXFVVRormlLZHm5FnVkm2Z2m+HOny11Wm+HOnyfpXDQfEfUIPu2tkfqj/8AxVetfC3xHaeN",
    "43gEX2fUbeNWmiyNrgkjcnOSBgZyONwGT1rkznKs0y7DvFVoe4t2ne3qfvPDvFWHqVo0Oa0ntfqWNN8OdPlor1LT",
    "fDnT5f0or8qq5p725/ReBzn9ytTyrTvDnT5f0rzT40WX2DxPZx4xmyRv/Ikn+FfTum+HOnyfpWV8SfgSnxH0uE2s",
    "kNjq9vnyrmSMkSLhsRMQeFLEHdhtvOByc/W8OcSYXLc1hWxkrQaab3tfr6H+SHDOdU+dKq9GfHFejfs8232v4w+H",
    "4sZ3faP/AEnkNXo/2XvidN9zwyT/ANv1t/8AHK+mP2bv2YJPh4Rr3iAQXXiC4hURQKm7+z87t6h9xDMylQWAGMMA",
    "WDEn9W4u4yyTC5NiYU8VCpOpGUIxhJSd5Jq7s3ZK923bayu2k/23LqsHiadSEk7NP7nc9F03w50+SivUtN8OdPko",
    "r+IKuae9uf0dgc5/crU8q03w50+Suq03w50+Q0UV04rEVNdT/JjIcVV01Op03w50+T9K6rTfDnT5KKK+QxWIqdz+",
    "jMhxVXTU6rTfDnT5P0ooor5eriKnNufvGBxVX2K1P//Z",
);

/// An 80 x 80 JPEG (sha256 f727e63d…5fb5), the same gradient and disc.
const JPEG_80: &str = concat!(
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAMCAgMCAgMDAwMEAwMEBQgFBQQEBQoHBwYIDAoMDAsKCwsNDhIQDQ4R",
    "DgsLEBYQERMUFRUVDA8XGBYUGBIUFRT/2wBDAQMEBAUEBQkFBQkUDQsNFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQU",
    "FBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBT/wAARCABQAFADASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAA",
    "AAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAk",
    "M2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKT",
    "lJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QA",
    "HwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdh",
    "cRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hp",
    "anN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk",
    "5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwD86rbTvatW207pxWpbad0+WtS207p8tf0XVxR5GAxm2pl22nHj",
    "itW207pxWpbad0+WtS203pxXkVcV5n6LgMZtqZdtp3tWrbaceOK1LbTv9mtS207p8teRVxR+i4DGbamZbad04rUt",
    "tO6cVqW2ndPlrVttO6fLXj1cUfouAxm2pl22ndOK1bbTjxxWnbad0+WtW207p8teRVxR+i4DGbanzdbab04rVttO",
    "6cVp22m9OK1bbTenFfX1cUf5ZYDGbamXbad0+WtFbWK2iMszpFGvV5G2gfia0/s0dpbyTynZFEhd2xnAAyTXlfiD",
    "X59bvJGMji1DfuoegAGcEjON2Dyff0r0cnyutndWSjLlhHd/ovP8j9BwmOcI8y1OvPjjSLaUoFuJ1H8ccYwfzIP6",
    "VctfiPovmIrxXcakgF2jXC+5wxP5CvL6K/RXwdljjZ83rzf8Cx61LPsbSd4tfcfRuiPaaxarcWU8dzCcDdG2cHAO",
    "COxwRwea37bTenFfM/h7xLqHhi+S6sJ2jIYF4iSY5QM8Ovccn3GeMHmvq/wre2nijRrTVLEu1tcKSu9drAgkEEeo",
    "II9OOCRX45xVkNbIJRqRlzUpOyfVPs+l+3ez0Vj9Y4c4hjmF4SXLOO67ruv17DbbTeny1qW2ndPlrUttN6cVq22n",
    "dOK/L6uK8z9kwGM21Pm6207pxWpbad04rUttO6cfpWrbad04r7Crij/LLAYzbU81+KiyWPhRAh2rNcpG4x1XDNj8",
    "1H5V4/XvHxv02RfBcEiRs6x3iNIyqSEXY4yfQZIH1I9a8Hr954GlGeUcy/mlf8P0sfrWWVPa4dSCiiiv0I9UK+iP",
    "2Upp7yz8RWbPm2gkgmRNo4dw4Y568iNPy9zXzvX01+xrpk0sHiu5aGQW7vaxpMUOxmUSllB6EgMpI7bh6ivznxCl",
    "GPDeJlLdclvXnjt8r/K59BkNR0sxpyXn+TPd7bTunFattp3TitS207pxWrbad04r+LauKP6FwGM21Pm6207pxWpb",
    "ad04rUttN6fLWpbad04r6+rivM/yxwGM21Oe1PwpbeIdHu9NvE3W9zGY2wASuejDII3A4IOOCAa+QvGnhG98EeIr",
    "vSb6N1aJiYpWXaJ4snbIvJGCB6nByDyDX3nbab04pNe8BaT4z0o6brNil9Zs6vsYlSrDoyspBU9RkEcEjoTX1PC3",
    "GkuHK0o1YudGe6W6f8yvpe3TS+mqsfq+S5v9X92WsX/Vz88aK+qr79ia2ub2RtP8Uz2tocbIrmyWaReBnLq6A85P",
    "3Rxxz1M+n/sLRm6ga68YSS2wdTLHDpoR2TPIVjKwUkZwSpx6HpX7l/xEnhdQ5nirPtyTv6fDb8beZ+i08bQq/BI+",
    "XtA0DUfFOs2mk6TaSX2o3T+XDBEOWPU8ngAAEknAABJIANfov8LfhjZ/DXwhZaHZt9oMWXnumjVGnlY5ZyB+AGSS",
    "FVRk4zWj8NfhB4e+GOltZaDY+R52w3FzKxea4ZVwGdj+J2jCgs2AMmu+ttN6fLX86cd8f/6yuOFwkXDDwd9d5Pu+",
    "yWtld73b2S+oyypCnPn6mXbad04rVttN6cVqW2ndPlrUttN6fLX4lVxR+oYDGbanzdbab0+WtW207p8taltpvTit",
    "W203pxX19XFeZ/llgMZtqZdtp3T5a1LbTeny1qW2ndOK1bbTunFeRVxR+i4DGbamXbad0+WtW207p8tadtpvTitW",
    "2032ryKuKP0TAYzbUy7bTuny1qW2m9OK1LbTunFattpvTivIq4rzP0XAYzbUy7bTuny1q22ndPlrUttN6cVqW2nd",
    "OK8erij9FwGM21P/2Q==",
);

/// A 120 x 120 JPEG (sha256 8a354971…3fdcb796f), the same.
const JPEG_120: &str = concat!(
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAMCAgMCAgMDAwMEAwMEBQgFBQQEBQoHBwYIDAoMDAsKCwsNDhIQDQ4R",
    "DgsLEBYQERMUFRUVDA8XGBYUGBIUFRT/2wBDAQMEBAUEBQkFBQkUDQsNFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQU",
    "FBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBT/wAARCAB4AHgDASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAA",
    "AAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAk",
    "M2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKT",
    "lJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QA",
    "HwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdh",
    "cRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hp",
    "anN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk",
    "5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwD84YbT2q9Dae1XYbTpxV6G09q/padY8fC4gpQ2ntV2G09qvQ2n",
    "tV2G09q8+dc+twuI2KUNp7VehtParsNp7VdhtPauCdY+uwuIKUNp04q9Dae1XYbT2q9DZ9OK8+dY+uwuIKUNp04q",
    "7Dae1XobTpxV2G09q4J1j67C4gpQ2ntV6G09quw2ntV6Gz9q4J1j63C4gow2ntV6G09quw2ntV6Gz9q8+dc+uwuI",
    "KUNp04orbhs+nFFcUq2p9RSxHuny1DZ+1XobPpxV2Gzq7DZ+1fpk65/k9hcQUobP2q9DZ+1XYbP2q9DZ1586x9dh",
    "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",
);

/// With `SLIPSTONE_TEST_MMPROJ_GGUF` naming `mmproj-Inkling-2-Mini-BF16.gguf`: the
/// real tower on the device for 40, 80 and 120 pixel PNG and JPEG images
/// (each through its `data:` URL) against the CPU encoder, every token's
/// cosine at least 0.9999; a 640 x 640 image's encode timed (no CPU run:
/// it takes tens of seconds); no device allocation left after any encode
/// but the rows it returns, none at all after the drop. Skipped without
/// it.
#[test]
fn the_real_tower_on_the_device_is_the_cpu_encoders() {
    let Some(path) = std::env::var_os("SLIPSTONE_TEST_MMPROJ_GGUF") else {
        eprintln!("SLIPSTONE_TEST_MMPROJ_GGUF unset: the real tower's parity test is skipped");
        return;
    };
    let Some((cuda, ctx, s)) = device() else {
        return;
    };
    let w = MmprojWeights::open(std::path::Path::new(&path)).unwrap();
    {
        let vc = VisionCuda::load(&ctx).unwrap();
        let held = ctx.live_allocations();
        let mut urls: Vec<(String, String)> = Vec::new();
        for n in [40, 80, 120] {
            urls.push((format!("{n} PNG"), png_url(n, n, &pattern(n, n))));
        }
        for (name, b) in [
            ("40 JPEG", JPEG_40),
            ("80 JPEG", JPEG_80),
            ("120 JPEG", JPEG_120),
        ] {
            urls.push((name.to_owned(), format!("data:image/jpeg;base64,{b}")));
        }
        for (name, url) in &urls {
            let img = decode_data_url(url).unwrap();
            let p: PreprocessedImage = preprocess_image(&w.spec, &img).unwrap();
            let t = std::time::Instant::now();
            let cpu = encode_cpu(&w, &p).unwrap();
            let cpu_ms = t.elapsed().as_secs_f64() * 1000.0;
            let (gpu, stats) = vc.encode_to_host(&ctx, &s, &w, &p).unwrap();
            assert_eq!(ctx.live_allocations(), held, "{name}: scratch left");
            let c = worst_cosine(&gpu, &cpu);
            eprintln!(
                "real {name}: {} tokens, worst cosine {c:.7}; GPU {:.1} ms ({:.1} ms copying weights), CPU {cpu_ms:.0} ms",
                cpu.tokens(),
                stats.total_ms,
                stats.upload_ms
            );
            assert!(c >= 0.9999, "{name}: cosine {c}");
        }
        let big = RgbImage::new(640, 640, pattern(640, 640)).unwrap();
        let p = preprocess_image(&w.spec, &big).unwrap();
        let mut times = Vec::new();
        for _ in 0..3 {
            let (out, stats) = vc.encode(&ctx, &s, &w, &p).unwrap();
            assert_eq!(out.len(), 256 * 2304);
            assert!(out.read_on(&s).unwrap().iter().all(|v| v.is_finite()));
            times.push((stats.total_ms, stats.upload_ms, stats.scratch_bytes));
        }
        assert_eq!(ctx.live_allocations(), held, "640: scratch left");
        eprintln!(
            "real 640x640: 256 tokens, 1025 positions; (ms, copy ms, peak bytes) {times:.1?}"
        );
        drop(vc);
    }
    drop((s, ctx));
    assert_eq!(cuda.live_allocations(), (0, 0));
}
