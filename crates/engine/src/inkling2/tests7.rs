//! The Phase 7 drafter kernels on the device: the module's form (its
//! entries, ISA, target and exponentials, the Phase 6 texts untouched), and
//! every kernel against an `f64` reference: the batched GGML `Q8_0` GEMV,
//! the tap mixes, the head norms with `RoPE` at large positions, the bf16
//! residual, the block's split-K attention and merge over a ring cache, the
//! batched head (bit for bit the decode head's), and the Markov selector's
//! input, gates and folded head. Each runs on drawn weights, and again on
//! the real `dspark` GGUF's tensors when `SLIPSTONE_TEST_DSPARK_GGUF` names it. Skips
//! on a host without CUDA.
#![forbid(unsafe_code)]
#![allow(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::integer_division,
    clippy::cast_possible_wrap,
    reason = "test fixtures over small constant shapes"
)]

use super::engine::Noise;
use super::{
    BatchParts, BatchSplit, Bf16Matrix, CursorAttention, DecodeCursor, DeviceSlice,
    GgmlQ8HostMatrix, GgmlQ8Matrix, GgufFile, HEAD_DIM, HeadParts, INKLING2_P6_PTX,
    INKLING2_P6P_PTX, INKLING2_P7_PTX, Inkling2P6Kernels, Inkling2P6pKernels, Inkling2P7Kernels,
    KvRef, P7_ENTRIES, ProjRef, Q8HostMatrix, Q8KvCache, Q8Matrix, RopePairs, TapSource,
    bf16_to_f32, f16_to_f32, f32_to_bf16,
};
use crate::ffi::cuda::{Context, Stream};

/// The bound every `f64` comparison holds: `|got - want| / (1 + |want|)`.
const BOUND: f64 = 1e-4;

fn hex(bytes: &[u8]) -> String {
    use core::fmt::Write as _;
    bytes.iter().fold(String::new(), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    })
}

/// The largest absolute and scaled errors seen.
#[derive(Default)]
struct Worst {
    abs: f64,
    scaled: f64,
}

impl Worst {
    fn add(&mut self, got: f32, want: f64) {
        let e = (f64::from(got) - want).abs();
        assert!(e.is_finite(), "got {got}, want {want}");
        self.abs = self.abs.max(e);
        self.scaled = self.scaled.max(e / (1.0 + want.abs()));
    }

    fn check(&self, what: &str) {
        eprintln!(
            "{what}: max abs error {:e}, max scaled error {:e}",
            self.abs, self.scaled
        );
        assert!(self.scaled <= BOUND, "{what}: {:e}", self.scaled);
    }
}

/// A drawn GGML `Q8_0` matrix: scales near 2^-7, quants over the whole
/// signed range.
fn ggml_q8(n: &mut Noise, rows: usize, k: usize) -> GgmlQ8HostMatrix {
    let mut bytes = Vec::with_capacity(rows * k / 32 * 34);
    for _ in 0..rows * k / 32 {
        let d = 0x2000_u16 + (n.next_u64() % 0x400) as u16;
        bytes.extend_from_slice(&d.to_le_bytes());
        for _ in 0..32 {
            bytes.push((n.next_u64() % 255) as u8 ^ 0x80);
        }
    }
    GgmlQ8HostMatrix::from_ggml_bytes(rows, k, &bytes).unwrap()
}

/// Row `r` of a GGML `Q8_0` matrix's values.
fn ggml_row(m: &GgmlQ8HostMatrix, r: usize) -> Vec<f64> {
    let k = m.k();
    (r * k..(r + 1) * k)
        .map(|i| f64::from(f16_to_f32(m.d()[i / 32])) * f64::from(m.qs()[i] as i8))
        .collect()
}

/// The real `dspark` GGUF, when `SLIPSTONE_TEST_DSPARK_GGUF` names one that opens.
fn dspark_gguf() -> Option<GgufFile<std::io::BufReader<std::fs::File>>> {
    let path = std::env::var_os("SLIPSTONE_TEST_DSPARK_GGUF")?;
    match GgufFile::open(std::path::Path::new(&path)) {
        Ok(f) => Some(f),
        Err(e) => {
            eprintln!("SLIPSTONE_TEST_DSPARK_GGUF does not open ({e}): the real weights skipped");
            None
        }
    }
}

/// The module's form: its 23 entries, ISA 7.8 for `sm_80`, the base-2
/// exponential its only approximate instruction; and the Phase 6 decode and
/// prefill texts exactly as the prefill commit left them.
#[test]
fn p7_ptx_is_isa_7_8_sm_80_with_only_ex2_approx() {
    let text = INKLING2_P7_PTX.text();
    assert!(text.contains("\n.version 7.8\n.target sm_80\n.address_size 64\n"));
    assert_eq!(text.matches(".visible .entry ").count(), P7_ENTRIES.len());
    for e in &P7_ENTRIES {
        assert!(
            text.contains(&format!(".visible .entry {}(", e.name)),
            "{}",
            e.name
        );
    }
    for l in text.lines().filter(|l| !l.trim_start().starts_with("//")) {
        if l.contains(".approx") {
            assert!(l.contains("ex2.approx.ftz.f32"), "{l}");
        }
    }
    let p6 = INKLING2_P6_PTX.text();
    assert_eq!(p6.len(), 217_915);
    assert_eq!(
        hex(&crate::sha256::sha256(p6.as_bytes())),
        "b81f429db5e3ad3830f5ee4452f93995ddc2cc918970925b279ea90a28d8c3bf"
    );
    let p6p = INKLING2_P6P_PTX.text();
    assert_eq!(p6p.len(), 766_623);
    assert_eq!(
        hex(&crate::sha256::sha256(p6p.as_bytes())),
        "758327d6cb749d9b29f11110fc38e4381c9172a06b796e4f0b5e98c21985a40b"
    );
}

/// `ggml_gemvb` over `m` (and `bias`) for 1, 3 and 8 tokens at strided,
/// offset inputs and outputs, against `f64` dot products; the rows outside
/// the written ones stay zero.
fn check_gemvb(
    ctx: &Context,
    s: &Stream,
    k7: &Inkling2P7Kernels,
    m: &GgmlQ8HostMatrix,
    bias: Option<&[f32]>,
    noise: &mut Noise,
    what: &str,
) {
    let (rows, k) = (m.rows(), m.k());
    let dm = GgmlQ8Matrix::upload(ctx, m).unwrap();
    let db = bias.map(|b| DeviceSlice::upload(ctx, b).unwrap());
    let mut worst = Worst::default();
    for n in [1, 3, 8] {
        let (x_ts, xoff, y_ts, yoff) = (k + 8, 4, rows + 3, 2);
        let x = noise.vec(n * x_ts, 1.0);
        let xd = DeviceSlice::upload(ctx, &x).unwrap();
        let y = DeviceSlice::<f32>::zeroed(ctx, n * y_ts).unwrap();
        k7.ggml_gemvb(s, &dm, (&xd, x_ts, xoff), (&y, y_ts, yoff), db.as_ref(), n)
            .unwrap();
        let got = y.read_on(s).unwrap();
        for t in 0..n {
            for r in 0..rows {
                let wr = ggml_row(m, r);
                let mut want: f64 = (0..k)
                    .map(|c| wr[c] * f64::from(x[t * x_ts + xoff + c]))
                    .sum();
                if let Some(b) = bias {
                    want += f64::from(b[r]);
                }
                worst.add(got[t * y_ts + yoff + r], want);
            }
            assert!(got[t * y_ts..t * y_ts + yoff].iter().all(|&v| v == 0.0));
            assert!(
                got[t * y_ts + yoff + rows..(t + 1) * y_ts]
                    .iter()
                    .all(|&v| v == 0.0)
            );
        }
    }
    worst.check(&format!("ggml_gemvb {what} ({rows} x {k})"));
    // Refused: no tokens, nine, an offset not a multiple of 4, y aliasing x.
    let x = DeviceSlice::<f32>::zeroed(ctx, 9 * (k + 8)).unwrap();
    let y = DeviceSlice::<f32>::zeroed(ctx, 9 * rows).unwrap();
    for (n, xoff) in [(0, 0), (9, 0), (1, 2)] {
        assert!(
            k7.ggml_gemvb(s, &dm, (&x, k + 8, xoff), (&y, rows, 0), None, n)
                .is_err()
        );
    }
    assert!(
        k7.ggml_gemvb(s, &dm, (&x, k + 8, 0), (&x, rows, 0), None, 1)
            .is_err()
    );
}

/// `mix_rms`: `nmix` mixes of four taps (three arena rows, the hidden row)
/// for 8 tokens, each RMS normed, against `f64`.
fn check_mix_rms(
    ctx: &Context,
    s: &Stream,
    k7: &Inkling2P7Kernels,
    (mixw, norms): (&[f32], &[f32]),
    h: usize,
    noise: &mut Noise,
    what: &str,
) {
    let nmix = mixw.len() / 4;
    let n = 8;
    let (a_ts, rows, hid_ts) = (5 * h + 8, [h, 2 * h + 4, 4 * h], h + 4);
    let arena = noise.vec(n * a_ts, 3.0);
    let hid = noise.vec(n * hid_ts + 4, 1.5);
    let (ad, hd) = (
        DeviceSlice::upload(ctx, &arena).unwrap(),
        DeviceSlice::upload(ctx, &hid).unwrap(),
    );
    let (mw, nw) = (
        DeviceSlice::upload(ctx, mixw).unwrap(),
        DeviceSlice::upload(ctx, norms).unwrap(),
    );
    let (out_ts, out_ms) = (h + 4, n * (h + 4) + 4);
    let out = DeviceSlice::<f32>::zeroed(ctx, nmix * out_ms).unwrap();
    let taps = TapSource {
        arena: &ad,
        a_ts,
        rows,
        hid: &hd,
        hid_ts,
        hid_off: 4,
    };
    let eps = 1e-6;
    k7.mix_rms(
        s,
        taps,
        (&mw, &nw),
        (&out, out_ts, out_ms),
        (h, n, nmix),
        eps,
    )
    .unwrap();
    let got = out.read_on(s).unwrap();
    let mut worst = Worst::default();
    for j in 0..nmix {
        for t in 0..n {
            let v: Vec<f64> = (0..h)
                .map(|c| {
                    let tap = |i: usize| f64::from(arena[t * a_ts + rows[i] + c]);
                    let w = |i: usize| f64::from(mixw[4 * j + i]);
                    w(0) * tap(0)
                        + w(1) * tap(1)
                        + w(2) * tap(2)
                        + w(3) * f64::from(hid[t * hid_ts + 4 + c])
                })
                .collect();
            let ms = v.iter().map(|x| x * x).sum::<f64>() / h as f64;
            let rs = 1.0 / (ms + f64::from(eps)).sqrt();
            for c in 0..h {
                worst.add(
                    got[j * out_ms + t * out_ts + c],
                    v[c] * rs * f64::from(norms[j * h + c]),
                );
            }
        }
    }
    worst.check(&format!("mix_rms {what}"));
}

/// `qk_norm_rope` for 8 rows of `heads` heads at positions `p0 + 3 + t`
/// (the cursor at `p0`, offset 3), against the per-head RMS norm and the
/// `NeoX` rotation at the exact `f64` angle.
fn check_rope(
    ctx: &Context,
    s: &Stream,
    k7: &Inkling2P7Kernels,
    w: &[f32],
    heads: usize,
    p0s: &[usize],
    noise: &mut Noise,
    what: &str,
) {
    let base = 1e6_f64;
    let top = p0s.iter().max().copied().unwrap_or(0) + 16;
    let rope = RopePairs::new(ctx, top, base).unwrap();
    assert!(rope.positions() >= top);
    let wd = DeviceSlice::upload(ctx, w).unwrap();
    let cursor = DecodeCursor::new(ctx).unwrap();
    let (n, x_ts) = (8, heads * HEAD_DIM + 4);
    let eps = 1e-6_f32;
    for &p0 in p0s {
        let mut worst = Worst::default();
        let x = noise.vec(n * x_ts, 2.0);
        let xd = DeviceSlice::upload(ctx, &x).unwrap();
        cursor.set(p0).unwrap();
        k7.qk_norm_rope(s, (&xd, x_ts), &wd, &rope, (&cursor, 3), (heads, n), eps)
            .unwrap();
        let got = xd.read_on(s).unwrap();
        for t in 0..n {
            let p = (p0 + 3 + t) as f64;
            for hd in 0..heads {
                let row = &x[t * x_ts + hd * HEAD_DIM..t * x_ts + (hd + 1) * HEAD_DIM];
                let ms = row.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / 128.0;
                let rs = 1.0 / (ms + f64::from(eps)).sqrt();
                let v: Vec<f64> = (0..HEAD_DIM)
                    .map(|d| f64::from(row[d]) * rs * f64::from(w[d]))
                    .collect();
                for d in 0..64 {
                    let a = p * base.powf(-((2 * d) as f64) / 128.0);
                    let (sn, cs) = a.sin_cos();
                    let o = t * x_ts + hd * HEAD_DIM;
                    worst.add(got[o + d], v[d] * cs - v[d + 64] * sn);
                    worst.add(got[o + d + 64], v[d + 64] * cs + v[d] * sn);
                }
            }
            // The stride's tail is untouched.
            let tail = t * x_ts + heads * HEAD_DIM;
            assert_eq!(&got[tail..tail + 4], &x[tail..tail + 4]);
        }
        worst.check(&format!("qk_norm_rope {what} from position {}", p0 + 3));
    }
}

/// The Markov selector's three kernels: `markov_prep`'s joint input (exact:
/// a copy and a `Q8_0` row), `markov_gate`'s gates, and `markov_head`'s
/// corrected scores with `argmax_at`'s choice, against `f64`.
fn check_markov(
    ctx: &Context,
    s: &Stream,
    k7: &Inkling2P7Kernels,
    (w1, w2, w2_bias): (&GgmlQ8HostMatrix, &GgmlQ8HostMatrix, &[f32]),
    h: usize,
    noise: &mut Noise,
    what: &str,
) {
    let (vocab, rank) = (w1.rows(), w1.k());
    // markov_prep: (state, w1[toks[at]], xn row, feature).
    let state = noise.vec(rank, 1.0);
    let toks: Vec<u32> = (0..8)
        .map(|_| (noise.next_u64() % vocab as u64) as u32)
        .collect();
    let xn = noise.vec(8 * h, 2.0);
    let feat = noise.vec(h + 8, 2.0);
    let (sd, w1d, td, xd, fd) = (
        DeviceSlice::upload(ctx, &state).unwrap(),
        GgmlQ8Matrix::upload(ctx, w1).unwrap(),
        DeviceSlice::upload(ctx, &toks).unwrap(),
        DeviceSlice::upload(ctx, &xn).unwrap(),
        DeviceSlice::upload(ctx, &feat).unwrap(),
    );
    let out = DeviceSlice::<f32>::zeroed(ctx, 2 * (rank + h)).unwrap();
    let (at, xn_off, feat_off) = (5, 6 * h, 8);
    k7.markov_prep(
        s,
        (&sd, &w1d),
        (&td, at),
        (&xd, xn_off),
        (&fd, feat_off),
        &out,
        h,
    )
    .unwrap();
    let got = out.read_on(s).unwrap();
    let tok = toks[at] as usize;
    let mut want: Vec<f32> = state.clone();
    want.extend(ggml_row(w1, tok).iter().map(|&v| v as f32));
    want.extend_from_slice(&xn[xn_off..xn_off + h]);
    want.extend_from_slice(&feat[feat_off..feat_off + h]);
    assert_eq!(got, want, "markov_prep {what}");
    // markov_gate: keep = sigmoid, update = tanh, latent = tanh.
    let gates = noise.vec(3 * rank, 6.0);
    let gd = DeviceSlice::upload(ctx, &gates).unwrap();
    let latent = DeviceSlice::<f32>::zeroed(ctx, rank).unwrap();
    k7.markov_gate(s, &gd, &sd, &latent).unwrap();
    let (st, lt) = (sd.read_on(s).unwrap(), latent.read_on(s).unwrap());
    let mut worst = Worst::default();
    for j in 0..rank {
        let keep = 1.0 / (1.0 + (-f64::from(gates[j])).exp());
        let update = f64::from(gates[rank + j]).tanh();
        worst.add(st[j], keep * f64::from(state[j]) + (1.0 - keep) * update);
        worst.add(lt[j], f64::from(gates[2 * rank + j]).tanh());
    }
    worst.check(&format!("markov_gate {what}"));
    // markov_head: base + bias + w2 latent, its greedy choice at toks[at].
    let lat: Vec<f32> = (0..rank).map(|_| noise.uniform(1.0)).collect();
    let ld = DeviceSlice::upload(ctx, &lat).unwrap();
    let base_off = 3 * vocab + 4;
    let mut base = noise.vec(base_off + vocab, 4.0);
    // A planted maximum so the choice is clear of ties.
    let planted = vocab / 3 + 1;
    base[base_off + planted] = 60.0;
    let bd = DeviceSlice::upload(ctx, &base).unwrap();
    let (w2d, w2b) = (
        GgmlQ8Matrix::upload(ctx, w2).unwrap(),
        DeviceSlice::upload(ctx, w2_bias).unwrap(),
    );
    let parts = BatchParts::new(ctx, vocab, 16, 1).unwrap();
    let best = DeviceSlice::<u32>::zeroed(ctx, 8).unwrap();
    let best_logit = DeviceSlice::<f32>::zeroed(ctx, 8).unwrap();
    for (round, planted_on) in [(0, false), (1, true)] {
        if planted_on {
            bd.write(&base).unwrap();
        } else {
            let mut flat = base.clone();
            flat[base_off + planted] = 0.0;
            bd.write(&flat).unwrap();
        }
        k7.markov_head(s, (&w2d, &w2b), (&bd, base_off), &ld, &parts)
            .unwrap();
        k7.argmax_at(s, &parts, (&best, &best_logit), 2 + round)
            .unwrap();
        let (id, val) = (best.read_on(s).unwrap(), best_logit.read_on(s).unwrap());
        let score = |r: usize| -> f64 {
            let b = if planted_on || r != planted {
                f64::from(base[base_off + r])
            } else {
                0.0
            };
            b + f64::from(w2_bias[r])
                + ggml_row(w2, r)
                    .iter()
                    .zip(&lat)
                    .map(|(w, l)| w * f64::from(*l))
                    .sum::<f64>()
        };
        let scores: Vec<f64> = (0..vocab).map(score).collect();
        let (mut top, mut second) = (0, usize::MAX);
        for r in 1..vocab {
            if scores[r] > scores[top] {
                second = top;
                top = r;
            } else if second == usize::MAX || scores[r] > scores[second] {
                second = r;
            }
        }
        let got_id = id[2 + round] as usize;
        let mut w = Worst::default();
        w.add(val[2 + round], scores[got_id]);
        w.check(&format!("markov_head {what} score"));
        if scores[top] - scores[second] > 1e-3 {
            assert_eq!(got_id, top, "markov_head {what}: the choice");
        } else {
            assert!(scores[top] - scores[got_id] <= 1e-3, "markov_head {what}");
        }
        if planted_on {
            assert_eq!(got_id, planted);
        }
    }
}

/// The bf16-stored residual: `out = bf16(x) + y`, bit for bit, ties to
/// even, and every length refused but the matching one.
#[test]
fn bf16_residual_rounds_to_nearest_even() {
    let Ok(cuda) = crate::ffi::cuda::Cuda::load() else {
        eprintln!("no CUDA driver: skipped");
        return;
    };
    let Ok(dev) = cuda.device(0) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    {
        let ctx = dev.context().unwrap();
        let s = ctx.stream().unwrap();
        let k7 = Inkling2P7Kernels::load(&ctx).unwrap();
        let mut noise = Noise(0x0007_0001);
        let n = 5000;
        let mut x = noise.vec(n, 40.0);
        // Exact ties: halfway between two bf16 values (even and odd).
        x[0] = f32::from_bits(0x3f80_8000);
        x[1] = f32::from_bits(0x3f81_8000);
        x[2] = -0.0;
        let y = noise.vec(n, 3.0);
        let (xd, yd) = (
            DeviceSlice::upload(&ctx, &x).unwrap(),
            DeviceSlice::upload(&ctx, &y).unwrap(),
        );
        let out = DeviceSlice::<f32>::zeroed(&ctx, n).unwrap();
        k7.bf16_residual(&s, &xd, &yd, &out).unwrap();
        let got = out.read_on(&s).unwrap();
        for i in 0..n {
            let want = bf16_to_f32(f32_to_bf16(x[i])) + y[i];
            assert_eq!(got[i].to_bits(), want.to_bits(), "{i}: {} {}", x[i], y[i]);
        }
        assert_eq!(bf16_to_f32(f32_to_bf16(x[0])).to_bits(), 0x3f80_0000);
        assert_eq!(bf16_to_f32(f32_to_bf16(x[1])).to_bits(), 0x3f82_0000);
        let short = DeviceSlice::<f32>::zeroed(&ctx, n - 1).unwrap();
        assert!(k7.bf16_residual(&s, &xd, &short, &out).is_err());
        assert!(k7.bf16_residual(&s, &xd, &yd, &short).is_err());
    }
    assert_eq!(cuda.live_allocations(), (0, 0));
}

/// Every drafter kernel on drawn weights: the GEMV with and without a bias
/// (the drafter's shapes and the joint projection's), the mixes, the head
/// norms and `RoPE` from position 0 to past 262,144, and the selector.
#[test]
fn p7_kernels_match_f64_on_drawn_weights() {
    let Ok(cuda) = crate::ffi::cuda::Cuda::load() else {
        eprintln!("no CUDA driver: skipped");
        return;
    };
    let Ok(dev) = cuda.device(0) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    {
        let ctx = dev.context().unwrap();
        let s = ctx.stream().unwrap();
        let k7 = Inkling2P7Kernels::load(&ctx).unwrap();
        let mut n = Noise(0x0007_0002);
        // the drafter's context-projection shape (1024 x 2304)
        for (rows, k, bias) in [(300, 256, false), (1024, 2304, false), (96, 5120, true)] {
            let m = ggml_q8(&mut n, rows, k);
            let b = n.vec(rows, 2.0);
            check_gemvb(&ctx, &s, &k7, &m, bias.then_some(&b[..]), &mut n, "drawn");
        }
        let h = 1000;
        let mixw: Vec<f32> = n.vec(4 * 4, 1.0);
        let norms = n.ones(4 * h, 0.5);
        check_mix_rms(&ctx, &s, &k7, (&mixw, &norms), h, &mut n, "drawn");
        let w = n.ones(HEAD_DIM, 0.5);
        check_rope(
            &ctx,
            &s,
            &k7,
            &w,
            3,
            &[0, 509, 70_001, 262_140],
            &mut n,
            "drawn",
        );
        let (vocab, rank) = (40_009, 256);
        let w1 = ggml_q8(&mut n, vocab, rank);
        let w2 = ggml_q8(&mut n, vocab, rank);
        let b2 = n.vec(vocab, 1.0);
        check_markov(&ctx, &s, &k7, (&w1, &w2, &b2), h, &mut n, "drawn");
    }
    assert_eq!(cuda.live_allocations(), (0, 0));
}

/// The same kernels on the real `dspark` GGUF's tensors (when
/// `SLIPSTONE_TEST_DSPARK_GGUF` names it): `attn_k_ctx`, `attn_v_ctx`, `attn_q`,
/// `ffn_down` and `joint_proj` with its bias; the real tap mixes and norms
/// with a 2,304-wide hidden state; `attn_k_ctx_norm` and `attn_q_norm` with
/// `RoPE` to position 262,150; and the real Markov head (`markov_w1`,
/// `markov_w2` and its bias, 200,058 rows).
#[test]
fn p7_kernels_match_f64_on_the_dspark_weights() {
    let Some(mut file) = dspark_gguf() else {
        eprintln!("SLIPSTONE_TEST_DSPARK_GGUF unset: skipped");
        return;
    };
    let Ok(cuda) = crate::ffi::cuda::Cuda::load() else {
        eprintln!("no CUDA driver: skipped");
        return;
    };
    let Ok(dev) = cuda.device(0) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    {
        let ctx = dev.context().unwrap();
        let s = ctx.stream().unwrap();
        let k7 = Inkling2P7Kernels::load(&ctx).unwrap();
        let mut n = Noise(0x0007_0003);
        for name in [
            "blk.0.attn_k_ctx.weight",
            "blk.1.attn_v_ctx.weight",
            "blk.2.attn_q.weight",
            "blk.2.ffn_down.weight",
        ] {
            let m = file.read_q8_0(name).unwrap();
            check_gemvb(&ctx, &s, &k7, &m, None, &mut n, name);
        }
        let joint = file.read_q8_0("joint_proj.weight").unwrap();
        let jb = file.read_f32("joint_proj.bias").unwrap();
        check_gemvb(&ctx, &s, &k7, &joint, Some(&jb), &mut n, "joint_proj");
        let h = 2304;
        let (mut mixw, mut norms) = (Vec::new(), Vec::new());
        for (mix, norm) in [
            ("blk.0.ctx_mix.weight", "blk.0.ctx_norm.weight"),
            ("blk.1.ctx_mix.weight", "blk.1.ctx_norm.weight"),
            ("blk.2.ctx_mix.weight", "blk.2.ctx_norm.weight"),
            ("markov_ctx_mix.weight", "markov_ctx_norm.weight"),
        ] {
            mixw.extend(file.read_f32(mix).unwrap());
            norms.extend(file.read_f32(norm).unwrap());
        }
        assert_eq!((mixw.len(), norms.len()), (16, 4 * h));
        check_mix_rms(&ctx, &s, &k7, (&mixw, &norms), h, &mut n, "dspark");
        for (name, heads) in [
            ("blk.0.attn_k_ctx_norm.weight", 8),
            ("blk.1.attn_q_norm.weight", 24),
        ] {
            let w = file.read_f32(name).unwrap();
            check_rope(&ctx, &s, &k7, &w, heads, &[0, 4093, 262_140], &mut n, name);
        }
        let w1 = file.read_q8_0("markov_w1.weight").unwrap();
        let w2 = file.read_q8_0("markov_w2.weight").unwrap();
        let b2 = file.read_f32("markov_w2.bias").unwrap();
        assert_eq!(
            (w1.rows(), w1.k(), w2.rows(), b2.len()),
            (200_058, 256, 200_058, 200_058)
        );
        check_markov(&ctx, &s, &k7, (&w1, &w2, &b2), h, &mut n, "dspark");
    }
    assert_eq!(cuda.live_allocations(), (0, 0));
}

/// The batched head against the decode head, bit for bit: every row's
/// logits (soft-capped and not) equal `head_argmax`'s for that row alone,
/// and row 0's choice by `argmax_at` its choice; `q8` (affine) and
/// BF16 heads past 640 blocks of rows.
#[test]
fn batched_head_is_the_decode_head_bit_for_bit() {
    let Ok(cuda) = crate::ffi::cuda::Cuda::load() else {
        eprintln!("no CUDA driver: skipped");
        return;
    };
    let Ok(dev) = cuda.device(0) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    {
        let ctx = dev.context().unwrap();
        let s = ctx.stream().unwrap();
        let k6 = Inkling2P6Kernels::load(&ctx).unwrap();
        let k7 = Inkling2P7Kernels::load(&ctx).unwrap();
        let mut noise = Noise(0x0007_0004);
        let (rows, k, ntok) = (6011, 512, 7);
        let w = noise.dense(rows, k, 3.0);
        let q8 = Q8Matrix::upload(&ctx, &Q8HostMatrix::quantize(rows, k, &w).unwrap()).unwrap();
        let bits: Vec<u16> = w.iter().map(|&v| f32_to_bf16(v)).collect();
        let bf = Bf16Matrix::upload(&ctx, rows, k, &bits).unwrap();
        let x_ts = k + 4;
        let x = noise.vec(ntok * x_ts, 2.0);
        let xd = DeviceSlice::upload(&ctx, &x).unwrap();
        let l_ts = rows + 5;
        let logits = DeviceSlice::<f32>::zeroed(&ctx, ntok * l_ts).unwrap();
        let parts = BatchParts::new(&ctx, rows, 8, 8).unwrap();
        let hp = HeadParts::new(&ctx, rows).unwrap();
        let (best, best_logit) = (
            DeviceSlice::<u32>::zeroed(&ctx, 1).unwrap(),
            DeviceSlice::<f32>::zeroed(&ctx, 1).unwrap(),
        );
        let (bid, blog) = (
            DeviceSlice::<u32>::zeroed(&ctx, 4).unwrap(),
            DeviceSlice::<f32>::zeroed(&ctx, 4).unwrap(),
        );
        let one = DeviceSlice::<f32>::zeroed(&ctx, rows).unwrap();
        for (head, fmt) in [(ProjRef::Q8(&q8), "q8"), (ProjRef::Bf16(&bf), "bf16")] {
            for cap in [0.0_f32, 30.0] {
                k7.head_b(&s, head, (&xd, x_ts), (&logits, l_ts), &parts, ntok, cap)
                    .unwrap();
                k7.argmax_at(&s, &parts, (&bid, &blog), 3).unwrap();
                let got = logits.read_on(&s).unwrap();
                for t in 0..ntok {
                    let xt = DeviceSlice::upload(&ctx, &x[t * x_ts..t * x_ts + k]).unwrap();
                    k6.head_argmax(&s, head, &xt, &one, &hp, (&best, &best_logit), cap)
                        .unwrap();
                    let want = one.read_on(&s).unwrap();
                    for r in 0..rows {
                        assert_eq!(
                            got[t * l_ts + r].to_bits(),
                            want[r].to_bits(),
                            "{fmt} cap {cap}: token {t}, row {r}"
                        );
                    }
                    if t == 0 {
                        assert_eq!(bid.read_on(&s).unwrap()[3], best.read_on(&s).unwrap()[0]);
                        assert_eq!(
                            blog.read_on(&s).unwrap()[3].to_bits(),
                            best_logit.read_on(&s).unwrap()[0].to_bits()
                        );
                    }
                }
            }
        }
        // Refused: parts of another head, more tokens than the parts hold.
        let other = BatchParts::new(&ctx, 800, 8, 8).unwrap();
        assert!(
            k7.head_b(
                &s,
                ProjRef::Q8(&q8),
                (&xd, x_ts),
                (&logits, l_ts),
                &other,
                1,
                0.0
            )
            .is_err()
        );
        let few = BatchParts::new(&ctx, rows, 8, 2).unwrap();
        assert!(
            k7.head_b(
                &s,
                ProjRef::Q8(&q8),
                (&xd, x_ts),
                (&logits, l_ts),
                &few,
                3,
                0.0
            )
            .is_err()
        );
    }
    assert_eq!(cuda.live_allocations(), (0, 0));
}

/// `f64` attention of `q` (`[heads, 128]`) over positions `start .. len` of
/// a downloaded ring cache (`cap` a head), with a sink logit (`None`: no
/// sink).
fn attention_f64(
    q: &[f32],
    (kv, vv): (&[f64], &[f64]),
    (heads, kv_heads, cap): (usize, usize, usize),
    (start, len): (usize, usize),
    sink: Option<&[f32]>,
) -> Vec<f64> {
    let group = heads / kv_heads;
    let scale = 1.0 / (HEAD_DIM as f64).sqrt();
    let mut out = vec![0.0; heads * HEAD_DIM];
    for h in 0..heads {
        let kh = h / group;
        let qh = &q[h * HEAD_DIM..(h + 1) * HEAD_DIM];
        let scores: Vec<f64> = (start..len)
            .map(|p| {
                let row = (kh * cap + p % cap) * HEAD_DIM;
                scale
                    * (0..HEAD_DIM)
                        .map(|d| f64::from(qh[d]) * kv[row + d])
                        .sum::<f64>()
            })
            .collect();
        let sk = sink.map(|s| f64::from(s[h]));
        let m = scores
            .iter()
            .copied()
            .chain(sk)
            .fold(f64::NEG_INFINITY, f64::max);
        let e: Vec<f64> = scores.iter().map(|s| (s - m).exp()).collect();
        let denom: f64 = e.iter().sum::<f64>() + sk.map_or(0.0, |s| (s - m).exp());
        for (i, p) in (start..len).enumerate() {
            let row = (kh * cap + p % cap) * HEAD_DIM;
            for d in 0..HEAD_DIM {
                out[h * HEAD_DIM + d] += e[i] / denom * vv[row + d];
            }
        }
    }
    out
}

/// The block's attention: rows appended to a ring cache (window 16 plus
/// the 8-row block, so the ring wraps), 8 queries at one length (`zstep`
/// 0, the drafter's block) and at causal lengths (`zstep` 1), the split-K
/// partials merged with no sink and with a sink a head; and a global cache
/// (window 0). Against `f64` attention over the cache read back.
#[test]
fn block_attention_matches_f64_over_a_ring_cache() {
    let Ok(cuda) = crate::ffi::cuda::Cuda::load() else {
        eprintln!("no CUDA driver: skipped");
        return;
    };
    let Ok(dev) = cuda.device(0) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    {
        let ctx = dev.context().unwrap();
        let s = ctx.stream().unwrap();
        let kp = Inkling2P6pKernels::load(&ctx).unwrap();
        let k7 = Inkling2P7Kernels::load(&ctx).unwrap();
        let mut noise = Noise(0x0007_0005);
        let (heads, kv_heads, n) = (24, 8, 8);
        let (qw, kvw) = (heads * HEAD_DIM, kv_heads * HEAD_DIM);
        for (window, cap, total) in [(24, 24, 61), (0, 64, 45)] {
            let cache = Q8KvCache::zeroed(&ctx, kv_heads, cap).unwrap();
            let cursor = DecodeCursor::new(&ctx).unwrap();
            let mut pos = 0;
            while pos < total {
                let m = (total - pos).min(8);
                let kn = DeviceSlice::upload(&ctx, &noise.vec(m * kvw, 2.0)).unwrap();
                let vn = DeviceSlice::upload(&ctx, &noise.vec(m * kvw, 2.0)).unwrap();
                cursor.set(pos).unwrap();
                kp.kv_append_tok(&s, &kn, &vn, KvRef::Q8(&cache), &cursor, m)
                    .unwrap();
                s.synchronize().unwrap();
                pos += m;
            }
            let (kh, vh) = cache.download().unwrap();
            let (kv, vv) = (kh.dequantize(), vh.dequantize());
            let q = noise.vec(n * qw, 1.5);
            let qd = DeviceSlice::upload(&ctx, &q).unwrap();
            let rel = DeviceSlice::<f32>::zeroed(&ctx, 1).unwrap();
            let split = BatchSplit::new(&ctx, 8, heads, 4).unwrap();
            let cs = CursorAttention {
                heads,
                kv_heads,
                capacity: cap,
                distances: 0,
                scale: (1.0 / (HEAD_DIM as f64).sqrt()) as f32,
                window,
            };
            let sinks = noise.vec(n * heads, 2.0);
            let no_sink = DeviceSlice::upload(&ctx, &vec![-1e30_f32; heads]).unwrap();
            let sd = DeviceSlice::upload(&ctx, &sinks).unwrap();
            let out = DeviceSlice::<f32>::zeroed(&ctx, n * (qw + 4)).unwrap();
            let mut worst = Worst::default();
            for zstep in [0_u32, 1] {
                // zstep 0: every row at length total; 1: row t at total - 7 + t.
                let len0 = if zstep == 0 { total } else { total - 7 };
                cursor.set(len0 - 1).unwrap();
                k7.attn_tok(
                    &s,
                    (&qd, qw),
                    KvRef::Q8(&cache),
                    (&rel, 0),
                    &split,
                    cs,
                    (&cursor, n, zstep),
                )
                .unwrap();
                for with_sink in [false, true] {
                    let (sink, sink_ts) = if with_sink {
                        (&sd, heads)
                    } else {
                        (&no_sink, 0)
                    };
                    k7.merge_tok(&s, &split, (sink, sink_ts), (&out, qw + 4), n)
                        .unwrap();
                    let got = out.read_on(&s).unwrap();
                    for t in 0..n {
                        let len = len0 + t * zstep as usize;
                        let start = len - super::attended(len, window);
                        let sk = with_sink.then(|| &sinks[t * heads..(t + 1) * heads]);
                        let want = attention_f64(
                            &q[t * qw..(t + 1) * qw],
                            (&kv, &vv),
                            (heads, kv_heads, cap),
                            (start, len),
                            sk,
                        );
                        for (i, w) in want.iter().enumerate() {
                            worst.add(got[t * (qw + 4) + i], *w);
                        }
                    }
                }
            }
            worst.check(&format!("block attention, window {window}, capacity {cap}"));
        }
        // Refused: a window past the capacity, a split of other heads, a q4 cache's form.
        let cache = Q8KvCache::zeroed(&ctx, kv_heads, 16).unwrap();
        let cursor = DecodeCursor::new(&ctx).unwrap();
        let q = DeviceSlice::<f32>::zeroed(&ctx, n * qw).unwrap();
        let rel = DeviceSlice::<f32>::zeroed(&ctx, 1).unwrap();
        let split = BatchSplit::new(&ctx, 8, heads, 4).unwrap();
        let cs = CursorAttention {
            heads,
            kv_heads,
            capacity: 16,
            distances: 0,
            scale: 0.1,
            window: 17,
        };
        assert!(
            k7.attn_tok(
                &s,
                (&q, qw),
                KvRef::Q8(&cache),
                (&rel, 0),
                &split,
                cs,
                (&cursor, n, 0)
            )
            .is_err()
        );
        let other = BatchSplit::new(&ctx, 8, heads / 2, 4).unwrap();
        let cs = CursorAttention { window: 16, ..cs };
        assert!(
            k7.attn_tok(
                &s,
                (&q, qw),
                KvRef::Q8(&cache),
                (&rel, 0),
                &other,
                cs,
                (&cursor, n, 0)
            )
            .is_err()
        );
        assert!(BatchSplit::new(&ctx, 9, heads, 4).is_err());
    }
    assert_eq!(cuda.live_allocations(), (0, 0));
}

/// The taps the batched prefill hands a drafter are the decode steps':
/// the small test model's 13-token prompt prefilled 5 tokens a step (two steps by
/// graph, one eager) with every chunk's tapped arena rows and final hidden
/// rows read back, against the same prompt stepped token by token with each
/// step's taps read back; every value within 5e-3 of the largest (a bf16
/// step); with Phase 10's tensor-core prefill the first tap's (the later
/// ones finite). Taps at
/// the plan's visits 1, 3 (the loop's second pass) and 5, and its length
/// (the final normed hidden state). Skips on a host without CUDA.
#[test]
fn prefill_taps_are_the_decode_steps_taps() {
    use super::engine::{
        EngineKernels, EngineOptions, Inkling2ArchConfig, Inkling2CudaEngine,
        Inkling2DeviceWeights, Inkling2HostWeights, KvPrecision,
    };
    use std::rc::Rc;
    let Ok(cuda) = crate::ffi::cuda::Cuda::load() else {
        eprintln!("no CUDA driver: skipped");
        return;
    };
    let Ok(dev) = cuda.device(0) else {
        eprintln!("no CUDA device: skipped");
        return;
    };
    let cfg = Inkling2ArchConfig::gate_model();
    let mut noise = Noise(0x0007_0006);
    let prompt: Vec<u32> = (0..13)
        .map(|_| (noise.next_u64() % cfg.vocab_size as u64) as u32)
        .collect();
    // Phase 6's f32 prefill (Phase 10's module off): every tap; then Phase
    // 10's tensor-core prefill: the first tap only (the small test model's drawn
    // weights grow any rounding about tenfold every two visits: its f16
    // roundings, under 4e-3 of the largest at visit 1, reach the largest by
    // visit 5), the others finite.
    for tc in [false, true] {
        let mut hw = Inkling2HostWeights::synthetic(&cfg, 0x5eed_0007).unwrap();
        super::tests6p::lowbit_layers(&cfg, &mut hw);
        let ctx = dev.context().unwrap();
        let s = ctx.stream().unwrap();
        let mut loaded = EngineKernels::load_speculative(&ctx).unwrap();
        assert!(loaded.k10.is_some());
        if !tc {
            loaded.k10 = None;
        }
        let kernels = Rc::new(loaded);
        let k6 = kernels.k6.as_ref().unwrap();
        let weights =
            Rc::new(Inkling2DeviceWeights::upload_turbo(&ctx, k6, &cfg, &hw, true).unwrap());
        let base = EngineOptions::persistent(KvPrecision::Q4, 3);
        let new = |o| {
            Inkling2CudaEngine::with_options(
                &ctx,
                Rc::clone(&kernels),
                &cfg,
                Rc::clone(&weights),
                o,
            )
            .unwrap()
        };
        let (mut fast, mut slow) = (new(base.with_prefill(5)), new(base));
        let visits = cfg.plan().unwrap().len();
        let taps = [1, 3, 5, visits];
        let rows = fast.tap_rows(&taps).unwrap();
        assert_eq!(slow.tap_rows(&taps).unwrap(), rows);
        assert!(fast.tap_rows(&[1, 3, 5, visits - 1]).is_err());
        assert!(fast.tap_rows(&[1, 3, visits, visits]).is_err());
        let h = cfg.hidden;
        let read = |t: TapSource<'_>, tok: usize| -> Vec<f32> {
            let (arena, hid) = (t.arena.read_on(&s).unwrap(), t.hid.read_on(&s).unwrap());
            let mut out = Vec::with_capacity(4 * h);
            for r in t.rows {
                let o = tok * t.a_ts + r;
                out.extend_from_slice(&arena[o..o + h]);
            }
            let o = t.hid_off + tok * t.hid_ts;
            out.extend_from_slice(&hid[o..o + h]);
            out
        };
        let pgraph = fast.capture_prefill(&s).unwrap();
        let mut batched: Vec<Vec<f32>> = Vec::new();
        let mut positions = Vec::new();
        let mut on_step = |_: &Stream, t: TapSource<'_>, pos: usize, len: usize| {
            positions.push((pos, len));
            for tok in 0..len {
                batched.push(read(t, tok));
                // A later token's view of the same taps.
                assert_eq!(read(t.from_token(tok), 0), batched[batched.len() - 1]);
            }
            Ok(())
        };
        fast.prefill_with_taps(&s, Some(&pgraph), &prompt[..10], false, rows, &mut on_step)
            .unwrap();
        fast.prefill_with_taps(&s, None, &prompt[10..], false, rows, &mut on_step)
            .unwrap();
        assert_eq!(positions, [(0, 5), (5, 5), (10, 3)]);
        let sgraph = slow.capture_persistent(&s).unwrap();
        let mut worst = 0.0_f64;
        for (i, &t) in prompt.iter().enumerate() {
            slow.step_persistent(&s, &sgraph, t, false).unwrap();
            let stepped = read(slow.decode_taps(rows), 0);
            let checked = if tc { h } else { stepped.len() };
            assert!(batched[i].iter().all(|v| v.is_finite()));
            let top = stepped[..checked]
                .iter()
                .fold(0.0_f64, |m, v| m.max(f64::from(*v).abs()));
            let err = stepped[..checked]
                .iter()
                .zip(&batched[i])
                .map(|(a, b)| (f64::from(*a) - f64::from(*b)).abs())
                .fold(0.0, f64::max);
            // Within a bf16 step of the largest (the prefill's sums run in
            // another order, and a stored bf16 residual may round apart).
            assert!(
                err <= 5e-3 * (1.0 + top),
                "tensor cores {tc}, token {i}: {err:e} (largest {top})"
            );
            worst = worst.max(err / (1.0 + top));
            // The four taps differ (no row is read twice).
            assert!(stepped[..h] != stepped[h..2 * h] && stepped[2 * h..3 * h] != stepped[3 * h..]);
        }
        eprintln!("tensor cores {tc}: prefill taps within {worst:e} of the decode steps'");
        drop((fast, slow, pgraph, sgraph, weights, kernels, s, ctx));
    }
    assert_eq!(cuda.live_allocations(), (0, 0));
}
