//! The `dspark` drafter's Metal kernels on the device against `f64`
//! references: the GGML GEMVs and SIMD-group-matrix products of every kind
//! (drawn blocks, and the real drafter GGUF's tensors when present, whose
//! host dequantization is checked against the crate's own k-quant and
//! `Q8_0` readers), the tap mix, the head norms with `RoPE` at positions
//! across the tables' seams, the ring store and the unmasked attention over
//! a wrapped ring, the bf16-stored residual, `SiLU`, and the selector's
//! joint input and gates.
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
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::needless_range_loop,
    reason = "device tests over fixed drawn shapes"
)]

use std::path::Path;

use super::super::HEAD_DIM;
use super::super::engine::Noise;
use super::super::host::{bf16_to_f32, f32_to_bf16};
use super::super::p9::{GgmlKHostMatrix, KQuant};
use super::super::weights::{GgmlType, GgufFile, f16_to_f32};
use super::dspark::{
    DsPipes, dequant_rows, p_attn, p_ew, p_gate, p_gemv, p_mix, p_prep, p_rope, p_store, repack,
    rope_tables,
};
use super::engine::{put_f32, read_f32};
use crate::ffi::metal::{Arg, Buffer, Device, Pipeline, RawDispatch};

#[test]
fn every_parameter_struct_matches_its_builder() {
    use super::msl_dspark::DSPARK_SOURCE;
    use super::tests_source::struct_words_in;
    let one = 1;
    let cases = [
        (
            "DsGemvP",
            p_gemv(one, one, one, one, one, (true, true, one)).len_words(),
        ),
        (
            "DsMixP",
            p_mix(one, one, [one; 3], one, (one, one), 0.0).len_words(),
        ),
        ("DsRopeP", p_rope(one, one, one, one, one, 0.0).len_words()),
        (
            "DsStoreP",
            p_store(one, one, one, one, one, one).len_words(),
        ),
        (
            "DsAttnP",
            p_attn((one, one, one), (one, one), one, one, 0.0).len_words(),
        ),
        ("DsEwP", p_ew(one).len_words()),
        ("DsPrepP", p_prep(one, one, one, one, one).len_words()),
        ("DsGateP", p_gate(one).len_words()),
    ];
    for (name, words) in cases {
        assert_eq!(struct_words_in(DSPARK_SOURCE, name), words, "{name}");
    }
    assert_eq!(DSPARK_SOURCE.matches("\nstruct Ds").count(), cases.len());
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

fn bytes_buf(dev: &Device, b: &[u8]) -> Buffer {
    let buf = dev.buffer(b.len().max(4)).unwrap();
    buf.upload(b).unwrap();
    buf
}

fn u32_buf(dev: &Device, v: &[u32]) -> Buffer {
    let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    bytes_buf(dev, &b)
}

/// binary16 bits of `x` (normal, in range), the mantissa truncated.
fn f16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
    assert!((1..31).contains(&e), "{x} is not a normal binary16");
    sign | ((e as u16) << 10) | ((b >> 13) & 0x3ff) as u16
}

/// A drawn GGML matrix of `kind` (0 `Q8_0`, 1 `Q4_K`, 2 `Q6_K`, 3 `F32`)
/// in its file's own bytes.
fn drawn(kind: usize, rows: usize, k: usize, n: &mut Noise) -> Vec<u8> {
    let mut out = Vec::new();
    let byte = |n: &mut Noise| (n.next_u64() >> 24) as u8;
    let scale = |n: &mut Noise, lo: f32, hi: f32| lo + (hi - lo) * (n.uniform(1.0).abs());
    for _ in 0..rows {
        match kind {
            0 => {
                for _ in 0..k / 32 {
                    out.extend_from_slice(&f16_bits(scale(n, 0.004, 0.02)).to_le_bytes());
                    for _ in 0..32 {
                        out.push(byte(n));
                    }
                }
            }
            1 => {
                for _ in 0..k / 256 {
                    out.extend_from_slice(&f16_bits(scale(n, 0.002, 0.02)).to_le_bytes());
                    out.extend_from_slice(&f16_bits(scale(n, 0.001, 0.01)).to_le_bytes());
                    for _ in 0..140 {
                        out.push(byte(n));
                    }
                }
            }
            2 => {
                for _ in 0..k / 256 {
                    for _ in 0..192 {
                        out.push(byte(n));
                    }
                    for _ in 0..16 {
                        out.push(((byte(n) % 128) as i8 - 64) as u8);
                    }
                    out.extend_from_slice(&f16_bits(scale(n, 0.0005, 0.004)).to_le_bytes());
                }
            }
            _ => {
                for _ in 0..k {
                    out.extend_from_slice(&n.uniform(0.5).to_le_bytes());
                }
            }
        }
    }
    out
}

/// The largest error over the scale of the products' magnitudes.
#[derive(Default)]
struct Rel {
    worst: f64,
}

impl Rel {
    fn add(&mut self, got: f32, want: f64, mag: f64) {
        let d = (f64::from(got) - want).abs() / (1.0 + mag);
        let d = if d.is_finite() { d } else { f64::INFINITY };
        self.worst = self.worst.max(d);
    }

    fn check(&self, what: &str, tol: f64) {
        eprintln!("{what}: worst relative {:.3e}", self.worst);
        assert!(self.worst <= tol, "{what}: {:.3e} > {tol:.1e}", self.worst);
    }
}

/// `W x (+ bias) (+ add)` of a GGML matrix (its file's bytes) by the
/// drafter's GEMV (one row of x) or SIMD-group-matrix product (two to
/// eight) at strided inputs and outputs, against `f64` over the host
/// dequantization; the outputs' padding stays zero.
fn check_gemv(
    dev: &Device,
    k: &DsPipes,
    kind: usize,
    raw: &[u8],
    (rows, kk): (usize, usize),
    n: &mut Noise,
    what: &str,
) {
    let deq = dequant_rows(kind, raw, rows, kk).unwrap();
    let w = bytes_buf(dev, &repack(kind, raw).unwrap());
    let bias: Vec<f32> = n.vec(rows, 1.0);
    let bb = put_f32(dev, &bias).unwrap();
    let mut rel = Rel::default();
    for nb in [1_usize, 2, 5, 8] {
        let (x_st, y_st, a_st) = (kk + 16, rows + 8, rows + 4);
        let x = n.vec(nb * x_st, 1.0);
        let add = n.vec(nb * a_st, 2.0);
        let (xb, ab) = (put_f32(dev, &x).unwrap(), put_f32(dev, &add).unwrap());
        let yb = put_f32(dev, &vec![0.0; nb * y_st]).unwrap();
        for (with_bias, with_add) in [(false, false), (true, true)] {
            yb.zero().unwrap();
            let p = p_gemv(rows, kk, nb, x_st, y_st, (with_bias, with_add, a_st));
            let (pipe, grid, block) = if nb == 1 {
                (&k.gemv[kind], rows.div_ceil(8), 256)
            } else {
                (&k.gemm[kind], rows.div_ceil(32), 128)
            };
            run(
                dev,
                pipe,
                [grid as u32, 1, 1],
                block,
                &[
                    Arg::Buffer(&w),
                    Arg::Buffer(&xb),
                    Arg::Buffer(&yb),
                    Arg::Buffer(&bb),
                    Arg::Buffer(&ab),
                    Arg::Bytes(p.bytes()),
                ],
            );
            let got = read_f32(&yb, 0, nb * y_st).unwrap();
            for b in 0..nb {
                for r in 0..rows {
                    let (mut want, mut mag) = (0.0_f64, 0.0_f64);
                    for c in 0..kk {
                        let v = f64::from(deq[r * kk + c]) * f64::from(x[b * x_st + c]);
                        want += v;
                        mag += v.abs();
                    }
                    if with_bias {
                        want += f64::from(bias[r]);
                    }
                    if with_add {
                        want += f64::from(add[b * a_st + r]);
                    }
                    rel.add(got[b * y_st + r], want, mag);
                }
                assert!(
                    got[b * y_st + rows..(b + 1) * y_st]
                        .iter()
                        .all(|&v| v == 0.0),
                    "{what}: padding written"
                );
            }
        }
    }
    rel.check(&format!("{what} ({rows} x {kk})"), 2e-6);
}

#[test]
fn the_ggml_products_match_f64_on_drawn_blocks() {
    let dev = device();
    let k = DsPipes::load(&dev).unwrap();
    let mut n = Noise(41);
    for (kind, what) in [(0, "Q8_0"), (1, "Q4_K"), (2, "Q6_K"), (3, "F32")] {
        // 40 rows: a partial threadgroup of both kernels; k = 512, two
        // super-blocks and eight steps of 64.
        let raw = drawn(kind, 40, 512, &mut n);
        check_gemv(&dev, &k, kind, &raw, (40, 512), &mut n, what);
    }
}

/// The drafter GGUFs, when present.
fn dspark_ggufs() -> Vec<std::path::PathBuf> {
    let Ok(dir) = std::env::var("SLIPSTONE_TEST_DSPARK_DIR") else {
        return Vec::new();
    };
    [
        "dspark-Inkling-2-Mini-Q4_K_M.gguf",
        "dspark-Inkling-2-Mini-Q8_0.gguf",
    ]
    .iter()
    .map(|f| Path::new(&dir).join(f))
    .filter(|p| p.exists())
    .collect()
}

#[test]
fn the_real_drafter_tensors_dequantize_as_the_crates_readers_and_multiply_as_f64() {
    let files = dspark_ggufs();
    if files.is_empty() {
        eprintln!("no dspark GGUF: skipped");
        return;
    }
    let dev = device();
    let k = DsPipes::load(&dev).unwrap();
    let mut n = Noise(43);
    for path in files {
        let mut f = GgufFile::open(&path).unwrap();
        let mut seen = [false; 3];
        let names: Vec<(String, GgmlType, (u64, u64))> = f
            .tensors()
            .iter()
            .map(|t| (t.name().to_owned(), t.ggml_type(), t.matrix()))
            .collect();
        for (name, ty, (rows, kk)) in names {
            let kind = match ty {
                GgmlType::Q8_0 => 0,
                GgmlType::Q4_K => 1,
                GgmlType::Q6_K => 2,
                _ => continue,
            };
            if seen[kind] || !name.starts_with("blk.") {
                continue;
            }
            seen[kind] = true;
            let (rows, kk) = (rows as usize, kk as usize);
            let raw = f.read_tensor_bytes(&name).unwrap();
            let deq = dequant_rows(kind, &raw, rows, kk).unwrap();
            // The crate's own readers, row for row and bit for bit.
            let check_rows: Vec<usize> = (0..rows).step_by(97).collect();
            if kind == 0 {
                let m = f.read_q8_0(&name).unwrap();
                for &r in &check_rows {
                    for c in 0..kk {
                        let i = r * kk + c;
                        let want = f16_to_f32(m.d()[i / 32]) * f32::from(m.qs()[i] as i8);
                        assert_eq!(deq[i].to_bits(), want.to_bits(), "{name} [{r}, {c}]");
                    }
                }
            } else {
                let kq = if kind == 1 { KQuant::Q4K } else { KQuant::Q6K };
                let m = GgmlKHostMatrix::from_ggml_bytes(kq, rows, kk, raw.clone()).unwrap();
                for &r in &check_rows {
                    let want = m.row(r);
                    for c in 0..kk {
                        assert_eq!(
                            deq[r * kk + c].to_bits(),
                            want[c].to_bits(),
                            "{name} [{r}, {c}]"
                        );
                    }
                }
            }
            // The first 96 rows through the kernels.
            let take = rows.min(96);
            let row_bytes = raw.len() / rows;
            check_gemv(
                &dev,
                &k,
                kind,
                &raw[..take * row_bytes],
                (take, kk),
                &mut n,
                &format!("{} {name}", path.display()),
            );
        }
    }
}

#[test]
fn the_tap_mix_matches_f64() {
    let dev = device();
    let k = DsPipes::load(&dev).unwrap();
    let mut n = Noise(47);
    let (h, rows, nmix, mr) = (2304_usize, 5_usize, 4_usize, 7_usize);
    // Three slots of a 7-row arena, the taps from row 1 on.
    let arena = n.vec(6 * mr * h, 3.0);
    let hid = n.vec(mr * h, 1.5);
    let mixw = n.vec(4 * nmix, 1.0);
    let norms: Vec<f32> = (0..nmix * h).map(|_| 1.0 + n.uniform(0.3)).collect();
    let slots = [1_usize, 4, 5];
    let taps = slots.map(|s| (s * mr + 1) * h);
    let out_mix = mr * h;
    let (ab, hb, mb, nb) = (
        put_f32(&dev, &arena).unwrap(),
        put_f32(&dev, &hid).unwrap(),
        put_f32(&dev, &mixw).unwrap(),
        put_f32(&dev, &norms).unwrap(),
    );
    let ob = put_f32(&dev, &vec![0.0; nmix * out_mix]).unwrap();
    let eps = 1e-6_f32;
    let p = p_mix(h, rows, taps, h, (out_mix, h), eps);
    run(
        &dev,
        &k.mix,
        [rows as u32, nmix as u32, 1],
        256,
        &[
            Arg::Buffer(&ab),
            Arg::BufferOffset(&hb, h * 4),
            Arg::Buffer(&mb),
            Arg::Buffer(&nb),
            Arg::Buffer(&ob),
            Arg::Bytes(p.bytes()),
        ],
    );
    let got = read_f32(&ob, 0, nmix * out_mix).unwrap();
    let mut rel = Rel::default();
    for j in 0..nmix {
        for t in 0..rows {
            let v: Vec<f64> = (0..h)
                .map(|c| {
                    let tap = |i: usize| f64::from(arena[taps[i] + t * h + c]);
                    let w = |i: usize| f64::from(mixw[4 * j + i]);
                    w(0) * tap(0)
                        + w(1) * tap(1)
                        + w(2) * tap(2)
                        + w(3) * f64::from(hid[(t + 1) * h + c])
                })
                .collect();
            let ms = v.iter().map(|x| x * x).sum::<f64>() / h as f64;
            let rs = 1.0 / (ms + f64::from(eps)).sqrt();
            for c in 0..h {
                rel.add(
                    got[j * out_mix + t * h + c],
                    v[c] * rs * f64::from(norms[j * h + c]),
                    0.0,
                );
            }
        }
    }
    rel.check("ds_mix_rms", 2e-6);
}

#[test]
fn the_head_norms_and_rope_match_f64_across_the_tables_seams() {
    let dev = device();
    let k = DsPipes::load(&dev).unwrap();
    let mut n = Noise(53);
    let base = 1e6_f64;
    let positions = 262_144 + 8;
    let (lo, hi, hi_len) = rope_tables(positions, base);
    let (lb, hb) = (put_f32(&dev, &lo).unwrap(), put_f32(&dev, &hi).unwrap());
    let heads = 3;
    let rows = 8;
    let stride = heads * HEAD_DIM + 4;
    let w: Vec<f32> = (0..HEAD_DIM).map(|_| 1.0 + n.uniform(0.2)).collect();
    let wb = put_f32(&dev, &w).unwrap();
    let eps = 1e-6_f32;
    for p0 in [0_usize, 1020, 131_070, 262_140] {
        let x = n.vec(rows * stride, 2.0);
        let xb = put_f32(&dev, &x).unwrap();
        let p = p_rope(heads, rows, stride, p0, hi_len, eps);
        run(
            &dev,
            &k.rope,
            [heads as u32, rows as u32, 1],
            128,
            &[
                Arg::Buffer(&xb),
                Arg::Buffer(&wb),
                Arg::Buffer(&lb),
                Arg::Buffer(&hb),
                Arg::Bytes(p.bytes()),
            ],
        );
        let got = read_f32(&xb, 0, rows * stride).unwrap();
        let mut rel = Rel::default();
        for t in 0..rows {
            let pos = (p0 + t) as f64;
            for hd in 0..heads {
                let o = t * stride + hd * HEAD_DIM;
                let row = &x[o..o + HEAD_DIM];
                let ms = row.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / 128.0;
                let rs = 1.0 / (ms + f64::from(eps)).sqrt();
                let v: Vec<f64> = (0..HEAD_DIM)
                    .map(|d| f64::from(row[d]) * rs * f64::from(w[d]))
                    .collect();
                for d in 0..64 {
                    let a = pos * base.powf(-((2 * d) as f64) / 128.0);
                    let (sn, cs) = a.sin_cos();
                    rel.add(got[o + d], v[d] * cs - v[d + 64] * sn, 0.0);
                    rel.add(got[o + d + 64], v[d + 64] * cs + v[d] * sn, 0.0);
                }
            }
            let tail = t * stride + heads * HEAD_DIM;
            assert_eq!(
                &got[tail..tail + 4],
                &x[tail..tail + 4],
                "the stride's tail is untouched"
            );
        }
        rel.check(&format!("ds_qk_rope from position {p0}"), 5e-6);
    }
}

#[test]
fn the_ring_and_its_unmasked_attention_match_f64_across_a_wrap() {
    let dev = device();
    let k = DsPipes::load(&dev).unwrap();
    let mut n = Noise(59);
    let (heads, kvh, cap) = (24_usize, 8_usize, 40_usize);
    let (kvw, qw) = (kvh * HEAD_DIM, heads * HEAD_DIM);
    let kc = put_f32(&dev, &vec![0.0; kvh * cap * HEAD_DIM]).unwrap();
    let vc = put_f32(&dev, &vec![0.0; kvh * cap * HEAD_DIM]).unwrap();
    // Positions 0 .. 70 stored 7 at a time: the ring wraps.
    let mut keys = vec![vec![0.0_f32; kvw]; 70];
    let mut vals = vec![vec![0.0_f32; kvw]; 70];
    for p0 in (0..70).step_by(7) {
        let kx = n.vec(7 * kvw, 1.0);
        let vx = n.vec(7 * kvw, 1.0);
        for t in 0..7 {
            keys[p0 + t].copy_from_slice(&kx[t * kvw..(t + 1) * kvw]);
            vals[p0 + t].copy_from_slice(&vx[t * kvw..(t + 1) * kvw]);
        }
        let (kb, vb) = (put_f32(&dev, &kx).unwrap(), put_f32(&dev, &vx).unwrap());
        let p = p_store(kvh, 7, kvw, kvw, cap, p0);
        run(
            &dev,
            &k.store,
            [kvh as u32, 7, 1],
            128,
            &[
                Arg::Buffer(&kb),
                Arg::Buffer(&vb),
                Arg::Buffer(&kc),
                Arg::Buffer(&vc),
                Arg::Bytes(p.bytes()),
            ],
        );
    }
    let ring = read_f32(&kc, 0, kvh * cap * HEAD_DIM).unwrap();
    for p in 30..70 {
        for h in 0..kvh {
            let at = (h * cap + p % cap) * HEAD_DIM;
            assert_eq!(
                &ring[at..at + HEAD_DIM],
                &keys[p][h * HEAD_DIM..(h + 1) * HEAD_DIM],
                "ring row {p}"
            );
        }
    }
    let rows = 8;
    let q = n.vec(rows * qw, 1.0);
    let qb = put_f32(&dev, &q).unwrap();
    let ob = put_f32(&dev, &vec![0.0; rows * qw]).unwrap();
    let scale = (1.0 / (HEAD_DIM as f64).sqrt()) as f32;
    for (start, end) in [(34_usize, 70_usize), (69, 70), (31, 70)] {
        let p = p_attn((heads, kvh, cap), (start, end), rows, qw, scale);
        run(
            &dev,
            &k.attn,
            [heads as u32, rows as u32, 1],
            128,
            &[
                Arg::Buffer(&qb),
                Arg::Buffer(&kc),
                Arg::Buffer(&vc),
                Arg::Buffer(&ob),
                Arg::Bytes(p.bytes()),
            ],
        );
        let got = read_f32(&ob, 0, rows * qw).unwrap();
        let mut rel = Rel::default();
        for b in 0..rows {
            for h in 0..heads {
                let kv = h / (heads / kvh);
                let qv = &q[b * qw + h * HEAD_DIM..b * qw + (h + 1) * HEAD_DIM];
                let s: Vec<f64> = (start..end)
                    .map(|p| {
                        let kr = &keys[p][kv * HEAD_DIM..(kv + 1) * HEAD_DIM];
                        f64::from(scale)
                            * qv.iter()
                                .zip(kr)
                                .map(|(a, b)| f64::from(*a) * f64::from(*b))
                                .sum::<f64>()
                    })
                    .collect();
                let m = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let e: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
                let z: f64 = e.iter().sum();
                for d in 0..HEAD_DIM {
                    let want: f64 = (start..end)
                        .zip(&e)
                        .map(|(p, w)| w * f64::from(vals[p][kv * HEAD_DIM + d]))
                        .sum::<f64>()
                        / z;
                    rel.add(got[b * qw + h * HEAD_DIM + d], want, 0.0);
                }
            }
        }
        rel.check(&format!("ds_attn over {start} .. {end}"), 2e-6);
    }
}

#[test]
fn the_residual_silu_copy_and_selector_kernels_match_f64() {
    let dev = device();
    let k = DsPipes::load(&dev).unwrap();
    let mut n = Noise(61);
    let len = 3000;
    let x = n.vec(len, 8.0);
    let y = n.vec(len, 2.0);
    let (xb, yb) = (put_f32(&dev, &x).unwrap(), put_f32(&dev, &y).unwrap());
    let ob = put_f32(&dev, &vec![0.0; len]).unwrap();
    let pe = p_ew(len);
    let grid = [len.div_ceil(256) as u32, 1, 1];
    run(
        &dev,
        &k.resid,
        grid,
        256,
        &[
            Arg::Buffer(&xb),
            Arg::Buffer(&yb),
            Arg::Buffer(&ob),
            Arg::Bytes(pe.bytes()),
        ],
    );
    let got = read_f32(&ob, 0, len).unwrap();
    for i in 0..len {
        // bf16(x) + y in f32, ties to even: bit for bit.
        let want = bf16_to_f32(f32_to_bf16(x[i])) + y[i];
        assert_eq!(got[i].to_bits(), want.to_bits(), "ds_resid [{i}]");
    }
    run(
        &dev,
        &k.silu,
        grid,
        256,
        &[
            Arg::Buffer(&xb),
            Arg::Buffer(&yb),
            Arg::Buffer(&ob),
            Arg::Bytes(pe.bytes()),
        ],
    );
    let got = read_f32(&ob, 0, len).unwrap();
    let mut rel = Rel::default();
    for i in 0..len {
        let g = f64::from(x[i]);
        let want = g / (1.0 + (-g).exp()) * f64::from(y[i]);
        rel.add(got[i], want, want.abs());
    }
    rel.check("ds_silu_mul", 1e-6);
    run(
        &dev,
        &k.copy,
        grid,
        256,
        &[Arg::Buffer(&yb), Arg::Buffer(&ob), Arg::Bytes(pe.bytes())],
    );
    assert_eq!(read_f32(&ob, 0, len).unwrap(), y, "ds_copy");
    // The selector's joint input: (state, w1[toks[at]], xn row at + 1,
    // feature), w1 in each kind (vocab 600, rank 256), exact.
    let (rank, width, vocab) = (256_usize, 2304_usize, 600_usize);
    let state = n.vec(rank, 1.0);
    let xn = n.vec(8 * width, 2.0);
    let feat = n.vec(width, 2.0);
    let toks: Vec<u32> = vec![17, 599, 3, 0, 250, 1, 2, 9];
    let (sb, xnb, fb, tb) = (
        put_f32(&dev, &state).unwrap(),
        put_f32(&dev, &xn).unwrap(),
        put_f32(&dev, &feat).unwrap(),
        u32_buf(&dev, &toks),
    );
    let ob = put_f32(&dev, &vec![0.0; 2 * (rank + width)]).unwrap();
    for kind in 0..4 {
        let raw = drawn(kind, vocab, rank, &mut n);
        let deq = dequant_rows(kind, &raw, vocab, rank).unwrap();
        let w1 = bytes_buf(&dev, &repack(kind, &raw).unwrap());
        for at in [0_usize, 1, 6] {
            let p = p_prep(rank, width, at, kind, vocab);
            run(
                &dev,
                &k.prep,
                [1, 1, 1],
                256,
                &[
                    Arg::Buffer(&sb),
                    Arg::Buffer(&w1),
                    Arg::Buffer(&tb),
                    Arg::Buffer(&xnb),
                    Arg::Buffer(&fb),
                    Arg::Buffer(&ob),
                    Arg::Bytes(p.bytes()),
                ],
            );
            let got = read_f32(&ob, 0, 2 * (rank + width)).unwrap();
            let t = toks[at] as usize;
            let mut want = state.clone();
            want.extend_from_slice(&deq[t * rank..(t + 1) * rank]);
            want.extend_from_slice(&xn[(at + 1) * width..(at + 2) * width]);
            want.extend_from_slice(&feat);
            assert_eq!(got, want, "ds_markov_prep kind {kind} at {at}");
        }
    }
    // The gates: keep = sigmoid, update = tanh, latent = tanh.
    let gates = n.vec(3 * rank, 6.0);
    let gb = put_f32(&dev, &gates).unwrap();
    let lb = put_f32(&dev, &vec![0.0; rank]).unwrap();
    let pg = p_gate(rank);
    run(
        &dev,
        &k.gate,
        [1, 1, 1],
        256,
        &[
            Arg::Buffer(&gb),
            Arg::Buffer(&sb),
            Arg::Buffer(&lb),
            Arg::Bytes(pg.bytes()),
        ],
    );
    let (st, lt) = (
        read_f32(&sb, 0, rank).unwrap(),
        read_f32(&lb, 0, rank).unwrap(),
    );
    let mut rel = Rel::default();
    for j in 0..rank {
        let keep = 1.0 / (1.0 + (-f64::from(gates[j])).exp());
        let update = f64::from(gates[rank + j]).tanh();
        rel.add(
            st[j],
            keep * f64::from(state[j]) + (1.0 - keep) * update,
            0.0,
        );
        rel.add(lt[j], f64::from(gates[2 * rank + j]).tanh(), 0.0);
    }
    rel.check("ds_markov_gate", 1e-6);
}
