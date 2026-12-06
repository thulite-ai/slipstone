//! The Metal vision tower's kernels on the device against `f64` references
//! (every product epilogue over bf16 and f32 weights, batched and partial
//! tiles; the layer norm; the 2D `RoPE` split against the host reference's
//! own stepped angles; the softmax with its padding; the merge), the
//! engine's image-row kernel, and the whole tower against
//! [`super::super::vision::encode_cpu`] on the real `mmproj` when present.
#![forbid(unsafe_code)]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::float_cmp,
    clippy::print_stderr,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::integer_division,
    clippy::needless_range_loop,
    clippy::cast_lossless,
    clippy::cast_sign_loss,
    reason = "device tests over fixed drawn shapes"
)]

use super::super::engine::Noise;
use super::super::host::{bf16_to_f32, f32_to_bf16};
use super::super::vision::{MmprojWeights, RgbImage, encode_cpu, preprocess_image};
use super::engine::{put_f32, read_f32};
use super::vision::{
    Epilogue, MetalVision, VsPipes, gemm, p_merge, p_norm, p_qkv, p_soft, rope_table,
};
use super::{msl, params as prm};
use crate::ffi::metal::{Arg, Buffer, Device, Pipeline, RawDispatch};

#[test]
fn every_parameter_struct_matches_its_builder() {
    use super::msl_vision::VISION_SOURCE;
    use super::tests_source::struct_words_in;
    use super::vision::p_gemm;
    let one = 1;
    let cases = [
        (
            "VsGemmP",
            p_gemm(
                (one, one, one),
                (one, one),
                (one, one, one),
                (Epilogue::Store, true, 1.0),
            )
            .len_words(),
        ),
        ("VsNormP", p_norm(one, one, 0.0).len_words()),
        ("VsQkvP", p_qkv(one, one, one, one, one).len_words()),
        ("VsSoftP", p_soft(one, one, one, one).len_words()),
        ("VsMergeP", p_merge(one, one, one, one, one).len_words()),
    ];
    for (name, words) in cases {
        assert_eq!(struct_words_in(VISION_SOURCE, name), words, "{name}");
    }
    assert_eq!(VISION_SOURCE.matches("\nstruct Vs").count(), cases.len());
}

fn device() -> Device {
    Device::open().expect("a Metal device")
}

fn run(dev: &Device, p: &Pipeline, grid: [u32; 3], block: u32, args: &[Arg<'_>]) {
    dev.run_batch(&[RawDispatch {
        pipeline: p,
        grid,
        block: [block, 1, 1],
        args,
        threadgroup_mem: &[],
    }])
    .unwrap();
}

fn u32_buf(dev: &Device, v: &[u32]) -> Buffer {
    let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    let buf = dev.buffer(b.len().max(4)).unwrap();
    buf.upload(&b).unwrap();
    buf
}

#[derive(Default)]
struct Rel {
    worst: f64,
}

impl Rel {
    fn add(&mut self, got: f32, want: f64, mag: f64) {
        let d = (f64::from(got) - want).abs() / (1.0 + mag);
        self.worst = self
            .worst
            .max(if d.is_finite() { d } else { f64::INFINITY });
    }

    fn check(&self, what: &str, tol: f64) {
        eprintln!("{what}: worst relative {:.3e}", self.worst);
        assert!(self.worst <= tol, "{what}: {:.3e} > {tol:.1e}", self.worst);
    }
}

fn gelu(x: f64) -> f64 {
    // erf by its series to f64 accuracy for |x| <= 6, else its sign.
    let erf = |z: f64| -> f64 {
        if z.abs() > 6.0 {
            return z.signum();
        }
        let (mut term, mut sum) = (z, z);
        for n in 1..200 {
            term *= -z * z / n as f64;
            sum += term / (2 * n + 1) as f64;
        }
        sum * 2.0 / core::f64::consts::PI.sqrt()
    };
    0.5 * x * (1.0 + erf(x / core::f64::consts::SQRT_2))
}

#[test]
fn the_products_and_their_epilogues_match_f64() {
    let dev = device();
    let k = VsPipes::load(&dev).unwrap();
    let mut n = Noise(71);
    // 70 rows and 37 tokens: partial tiles both ways; k = 96, three steps;
    // two batches at strides past the matrices.
    let (rows, kk, nb, z) = (70_usize, 96_usize, 37_usize, 2_usize);
    let (x_st, y_st) = (kk + 4, rows + 6);
    let (w_z, x_z, y_z) = (rows * kk + 32, nb * x_st + 8, nb * y_st + 4);
    let wf: Vec<f32> = n.vec(z * w_z, 0.5);
    let wb: Vec<u16> = wf.iter().map(|&v| f32_to_bf16(v)).collect();
    let x = n.vec(z * x_z, 1.0);
    let bias = n.vec(rows, 1.0);
    let ls = n.vec(rows, 1.0);
    let y0 = n.vec(z * y_z + y_st, 1.0);
    let aux = n.vec(z * y_z + y_st, 1.0);
    let wfb = put_f32(&dev, &wf).unwrap();
    let wbb = {
        let raw: Vec<u8> = wb.iter().flat_map(|v| v.to_le_bytes()).collect();
        let b = dev.buffer(raw.len()).unwrap();
        b.upload(&raw).unwrap();
        b
    };
    let (xb, bb, lsb, auxb) = (
        put_f32(&dev, &x).unwrap(),
        put_f32(&dev, &bias).unwrap(),
        put_f32(&dev, &ls).unwrap(),
        put_f32(&dev, &aux).unwrap(),
    );
    for (bf16, wbuf) in [(true, &wbb), (false, &wfb)] {
        let weight = |i: usize| -> f64 {
            if bf16 {
                f64::from(bf16_to_f32(wb[i]))
            } else {
                f64::from(wf[i])
            }
        };
        for mode in [
            Epilogue::Store,
            Epilogue::Gelu,
            Epilogue::Residual,
            Epilogue::AddRows,
        ] {
            for has_bias in [false, true] {
                let alpha = 0.75_f32;
                let yb = put_f32(&dev, &y0).unwrap();
                let pipe = if bf16 { &k.gemm_bf16 } else { &k.gemm_f32 };
                let mut b = dev.batch().unwrap();
                let extra = if mode == Epilogue::Residual {
                    &lsb
                } else {
                    &auxb
                };
                gemm(
                    &mut b,
                    pipe,
                    (wbuf, Arg::Buffer(&xb), Arg::Buffer(&yb)),
                    (&bb, extra),
                    (
                        (rows, kk, nb),
                        (x_st, y_st),
                        (w_z, x_z, y_z),
                        (mode, has_bias, alpha),
                    ),
                    z,
                )
                .unwrap();
                b.finish().unwrap();
                let got = read_f32(&yb, 0, y0.len()).unwrap();
                let mut rel = Rel::default();
                for bz in 0..z {
                    for m in 0..nb {
                        for r in 0..rows {
                            let (mut acc, mut mag) = (0.0_f64, 0.0_f64);
                            for c in 0..kk {
                                let v = weight(bz * w_z + r * kk + c)
                                    * f64::from(x[bz * x_z + m * x_st + c]);
                                acc += v;
                                mag += v.abs();
                            }
                            let v = f64::from(alpha) * acc
                                + if has_bias { f64::from(bias[r]) } else { 0.0 };
                            let at = bz * y_z + m * y_st + r;
                            let want = match mode {
                                Epilogue::Store => v,
                                Epilogue::Gelu => gelu(v),
                                Epilogue::Residual => f64::from(y0[at]) + v * f64::from(ls[r]),
                                Epilogue::AddRows => v + f64::from(aux[at - bz * y_z]),
                            };
                            rel.add(got[at], want, mag);
                        }
                        // Columns past the rows untouched.
                        for r in rows..y_st {
                            let at = bz * y_z + m * y_st + r;
                            assert_eq!(got[at], y0[at], "padding written");
                        }
                    }
                }
                rel.check(
                    &format!("vs_gemm bf16 {bf16} {mode:?} bias {has_bias}"),
                    2e-6,
                );
            }
        }
    }
}

#[test]
fn the_layer_norm_matches_f64() {
    let dev = device();
    let k = VsPipes::load(&dev).unwrap();
    let mut n = Noise(73);
    // 96, the tower's width, and the widest row the layer norm takes (16 values a thread).
    for d in [96_usize, 4 * 256, 16 * 256] {
        let rows = 5;
        let x: Vec<f32> = (0..rows * d)
            .map(|i| n.uniform(3.0) + (i % 7) as f32)
            .collect();
        let w = n.ones(d, 0.3);
        let bv = n.vec(d, 0.5);
        let (xb, wb, bb) = (
            put_f32(&dev, &x).unwrap(),
            put_f32(&dev, &w).unwrap(),
            put_f32(&dev, &bv).unwrap(),
        );
        let eps = 1e-5_f32;
        let p = p_norm(d, rows, eps);
        // In place.
        run(
            &dev,
            &k.norm,
            [rows as u32, 1, 1],
            256,
            &[
                Arg::Buffer(&xb),
                Arg::Buffer(&xb),
                Arg::Buffer(&wb),
                Arg::Buffer(&bb),
                Arg::Bytes(p.bytes()),
            ],
        );
        let got = read_f32(&xb, 0, rows * d).unwrap();
        let mut rel = Rel::default();
        for r in 0..rows {
            let row: Vec<f64> = x[r * d..(r + 1) * d]
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            let mean = row.iter().sum::<f64>() / d as f64;
            let var = row.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / d as f64;
            let inv = 1.0 / (var + f64::from(eps)).sqrt();
            for c in 0..d {
                rel.add(
                    got[r * d + c],
                    (row[c] - mean) * inv * f64::from(w[c]) + f64::from(bv[c]),
                    0.0,
                );
            }
        }
        rel.check(&format!("vs_layer_norm d {d}"), 2e-6);
    }
}

/// The host reference's `rope` (ggml's normal mode, angles stepped in f32).
fn rope_ref(head: &mut [f32], offset: usize, n_dims: usize, pos: usize) {
    let theta_scale = 10_000.0_f32.powf(-2.0 / n_dims as f32);
    let mut theta = pos as f32;
    for i in (0..n_dims).step_by(2) {
        let (s, c) = theta.sin_cos();
        let (even, odd) = (head[offset + i], head[offset + i + 1]);
        head[offset + i] = even * c - odd * s;
        head[offset + i + 1] = even * s + odd * c;
        theta *= theta_scale;
    }
}

#[test]
fn the_head_split_turns_q_and_k_by_the_references_2d_rope_and_transposes_v() {
    let dev = device();
    let k = VsPipes::load(&dev).unwrap();
    let mut n = Noise(79);
    let (heads, hd) = (3_usize, 64_usize);
    let d = heads * hd;
    let (gw, gh) = (7_usize, 5_usize);
    let tokens = gw * gh + 1;
    let n_pad = tokens.div_ceil(32) * 32;
    let qkv = n.vec(tokens * 3 * d, 1.0);
    let mut pos = vec![0_u32, 0];
    for y in 0..gh {
        for c in 0..gw {
            pos.extend_from_slice(&[(c + 1) as u32, (y + 1) as u32]);
        }
    }
    let table = rope_table(hd, gw.max(gh) + 1);
    let (qb, pb, tb) = (
        put_f32(&dev, &qkv).unwrap(),
        u32_buf(&dev, &pos),
        put_f32(&dev, &table).unwrap(),
    );
    let zero = vec![0.0_f32; heads * n_pad * hd];
    // V's transpose starts stale (a larger image's values), as a reused
    // scratch does.
    let (qo, ko, vo) = (
        put_f32(&dev, &zero).unwrap(),
        put_f32(&dev, &zero).unwrap(),
        put_f32(&dev, &vec![7.0_f32; zero.len()]).unwrap(),
    );
    let p = p_qkv(d, heads, tokens, n_pad, hd / 4);
    run(
        &dev,
        &k.qkv,
        [heads as u32, n_pad as u32, 1],
        hd as u32,
        &[
            Arg::Buffer(&qb),
            Arg::Buffer(&pb),
            Arg::Buffer(&tb),
            Arg::Buffer(&qo),
            Arg::Buffer(&ko),
            Arg::Buffer(&vo),
            Arg::Bytes(p.bytes()),
        ],
    );
    let (gq, gk, gv) = (
        read_f32(&qo, 0, zero.len()).unwrap(),
        read_f32(&ko, 0, zero.len()).unwrap(),
        read_f32(&vo, 0, zero.len()).unwrap(),
    );
    let mut worst = 0.0_f32;
    for t in 0..tokens {
        let (pw, ph) = (pos[2 * t] as usize, pos[2 * t + 1] as usize);
        for h in 0..heads {
            for (which, got) in [(0, &gq), (1, &gk)] {
                let mut head: Vec<f32> = qkv[t * 3 * d + which * d + h * hd..][..hd].to_vec();
                rope_ref(&mut head, 0, hd / 2, pw);
                rope_ref(&mut head, hd / 2, hd / 2, ph);
                for e in 0..hd {
                    worst = worst.max((got[(h * n_pad + t) * hd + e] - head[e]).abs());
                }
            }
            for e in 0..hd {
                assert_eq!(
                    gv[(h * hd + e) * n_pad + t],
                    qkv[t * 3 * d + 2 * d + h * hd + e],
                    "v [{t}, {h}, {e}]"
                );
            }
        }
    }
    eprintln!("vs_qkv_post: worst {worst:.3e}");
    assert!(worst <= 2e-6, "{worst}");
    // Q's padding rows untouched; V's padding columns zeroed.
    assert!(gq[tokens * hd..n_pad * hd].iter().all(|&v| v == 0.0));
    for row in 0..heads * hd {
        assert!(
            gv[row * n_pad + tokens..(row + 1) * n_pad]
                .iter()
                .all(|&v| v == 0.0),
            "vt row {row}'s padding"
        );
    }
}

#[test]
fn the_softmax_matches_f64_and_zeroes_its_padding() {
    let dev = device();
    let k = VsPipes::load(&dev).unwrap();
    let mut n = Noise(83);
    let (cols, n_pad, rows, heads) = (1025_usize, 1056_usize, 9_usize, 2_usize);
    let stride = rows * n_pad + 32;
    let s = n.vec(heads * stride, 8.0);
    let sb = put_f32(&dev, &s).unwrap();
    let p = p_soft(cols, n_pad, rows, stride);
    run(
        &dev,
        &k.softmax,
        [rows as u32, heads as u32, 1],
        256,
        &[Arg::Buffer(&sb), Arg::Bytes(p.bytes())],
    );
    let got = read_f32(&sb, 0, s.len()).unwrap();
    let mut rel = Rel::default();
    for h in 0..heads {
        for r in 0..rows {
            let row = &s[h * stride + r * n_pad..][..cols];
            let m = row.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            let z: f64 = row.iter().map(|&v| f64::from(v - m).exp()).sum();
            for j in 0..cols {
                rel.add(
                    got[h * stride + r * n_pad + j],
                    f64::from(row[j] - m).exp() / z,
                    0.0,
                );
            }
            assert!(
                got[h * stride + r * n_pad + cols..][..n_pad - cols]
                    .iter()
                    .all(|&v| v == 0.0)
            );
        }
        assert_eq!(
            &got[h * stride + rows * n_pad..][..32],
            &s[h * stride + rows * n_pad..][..32]
        );
    }
    rel.check("vs_softmax", 1e-7);
}

#[test]
fn the_merge_concatenates_each_window_after_the_class_token() {
    let dev = device();
    let k = VsPipes::load(&dev).unwrap();
    let mut n = Noise(89);
    let (d, gw, gh, m) = (40_usize, 6_usize, 4_usize, 2_usize);
    let (mw, mh) = (gw / m, gh / m);
    let x = n.vec((gw * gh + 1) * d, 1.0);
    let xb = put_f32(&dev, &x).unwrap();
    let ob = put_f32(&dev, &vec![0.0; mw * mh * m * m * d]).unwrap();
    let p = p_merge(d, gw, mw, m, mw * mh);
    run(
        &dev,
        &k.merge,
        [(mw * mh) as u32, (m * m) as u32, 1],
        256,
        &[Arg::Buffer(&xb), Arg::Buffer(&ob), Arg::Bytes(p.bytes())],
    );
    let got = read_f32(&ob, 0, mw * mh * m * m * d).unwrap();
    for ty in 0..mh {
        for tx in 0..mw {
            for dy in 0..m {
                for dx in 0..m {
                    let p = (ty * m + dy) * gw + tx * m + dx;
                    let at = ((ty * mw + tx) * m * m + dy * m + dx) * d;
                    assert_eq!(&got[at..at + d], &x[(p + 1) * d..(p + 2) * d]);
                }
            }
        }
    }
}

#[test]
fn image_rows_take_their_store_rows_as_they_are_and_leave_tokens() {
    let dev = device();
    let lib = dev.library(msl::SOURCE, msl::MSL_LANGUAGE).unwrap();
    let pipe = lib.raw_pipeline("image_rows").unwrap();
    let mut n = Noise(97);
    let (h, store_rows) = (2304_usize, 5_usize);
    let store = n.vec(store_rows * h, 2.0);
    let base = super::IMAGE_BASE;
    let ids = [7_u32, base, base + 3, 200_057, base + 9, base - 1];
    let out0 = n.vec(ids.len() * h, 1.0);
    let (sb, tb, ob) = (
        put_f32(&dev, &store).unwrap(),
        u32_buf(&dev, &ids),
        put_f32(&dev, &out0).unwrap(),
    );
    let p = prm::image(h, ids.len(), base, store_rows);
    run(
        &dev,
        &pipe,
        [ids.len() as u32, 1, 1],
        256,
        &[
            Arg::Buffer(&sb),
            Arg::Buffer(&tb),
            Arg::Buffer(&ob),
            Arg::Bytes(p.bytes()),
        ],
    );
    let got = read_f32(&ob, 0, out0.len()).unwrap();
    for (b, &id) in ids.iter().enumerate() {
        let want = if id >= base {
            let r = ((id - base) as usize) % store_rows;
            &store[r * h..(r + 1) * h]
        } else {
            &out0[b * h..(b + 1) * h]
        };
        assert_eq!(&got[b * h..(b + 1) * h], want, "row {b}");
    }
}

fn mmproj() -> Option<std::path::PathBuf> {
    let p = std::path::PathBuf::from(std::env::var_os("SLIPSTONE_TEST_MMPROJ_GGUF")?);
    p.exists().then_some(p)
}

/// A drawn picture: smooth gradients, a disc and noise.
pub(super) fn picture(w: u32, h: u32, seed: u64) -> RgbImage {
    let mut n = Noise(seed);
    let mut px = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            let (fx, fy) = (x as f32 / w as f32, y as f32 / h as f32);
            let disc = ((fx - 0.6).powi(2) + (fy - 0.4).powi(2)).sqrt() < 0.2;
            for c in 0..3 {
                let base = match c {
                    0 => 255.0 * fx,
                    1 => 255.0 * fy,
                    _ => 128.0 + 100.0 * (fx * 9.0).sin(),
                };
                let v = if disc { 255.0 - base } else { base } + n.uniform(12.0);
                px.push(v.clamp(0.0, 255.0) as u8);
            }
        }
    }
    RgbImage::new(w, h, px).unwrap()
}

/// The two embeddings' cosine and largest difference over the largest
/// magnitude.
pub(super) fn compare(a: &[f32], b: &[f32]) -> (f64, f64) {
    let (mut dot, mut na, mut nb, mut worst, mut top) =
        (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (f64::from(x), f64::from(y));
        dot += x * y;
        na += x * x;
        nb += y * y;
        worst = worst.max((x - y).abs());
        top = top.max(y.abs());
    }
    (dot / (na.sqrt() * nb.sqrt()), worst / top)
}

#[test]
fn the_metal_tower_matches_the_host_reference_on_the_real_mmproj() {
    let Some(path) = mmproj() else {
        eprintln!("no mmproj: skipped");
        return;
    };
    let dev = device();
    let mut tower = MetalVision::open(&dev, &path).unwrap();
    let host = MmprojWeights::open(&path).unwrap();
    // 200 x 120: a 10 x 6 grid (61 tokens with the class token), positions
    // resized from the learned 32 x 32; then a tall one.
    for (w, h, seed) in [(200_u32, 120_u32, 5_u64), (80, 160, 6)] {
        let img = preprocess_image(host.spec(), &picture(w, h, seed)).unwrap();
        let want = encode_cpu(&host, &img).unwrap();
        let got = tower.encode(&dev, &img).unwrap();
        assert_eq!((got.tokens, got.dim), (want.tokens(), want.dim()));
        let (cos, rel) = compare(&got.values, want.values());
        eprintln!(
            "{w} x {h}: {} tokens, cosine {cos:.7}, worst {rel:.2e} of the largest, gpu {:.1} ms",
            got.tokens,
            got.gpu_seconds * 1e3
        );
        assert!(cos >= 0.9999, "cosine {cos}");
        // Row by row too: no token far off.
        for t in 0..got.tokens {
            let r = t * got.dim..(t + 1) * got.dim;
            let (c, _) = compare(&got.values[r.clone()], &want.values()[r]);
            assert!(c >= 0.9999, "token {t}: cosine {c}");
        }
    }
}
