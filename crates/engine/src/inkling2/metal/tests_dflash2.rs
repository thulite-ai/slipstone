//! Lightweight Apple Silicon Metal GPU unit tests for `DFlash2` kernels and
//! the scalarized `q8_gemv_r8` `nb = 5..=8` paths (< 4 MiB total GPU memory,
//! safe to run even alongside a live serving instance).
#![forbid(unsafe_code)]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::integer_division,
    reason = "small-tensor kernel verification against exact CPU/f64 references"
)]

use super::super::dflash2_ref::{
    bf16_gemv_cpu, bf16_to_f32, df2_conv_cpu, df2_topk_cpu, df2_walk_cpu, head_norm_rope_cpu,
    nvfp4_gemv_cpu, rmsnorm_bf16_cpu,
};
use super::super::engine::Bf16Host;
use super::super::{Nvfp4HostMatrix, Q8HostMatrix};
use super::Words;
use super::dflash2::{DFlash2MetalPipelines, MetalNvfp4Matrix, validate_head_shape};
use super::engine::{MetalKernels, Q8Dev, go, read_f32, read_u32};
use super::params as prm;
use crate::ffi::metal::{Arg, Buffer, Device};

fn f2bf(x: f32) -> u16 {
    let bits = x.to_bits();
    let lsb = (bits >> 16) & 1;
    ((bits.wrapping_add(0x7FFF + lsb)) >> 16) as u16
}

fn synth(n: usize, seed: u32, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(1);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let v = ((s >> 8) as f32 / 8_388_608.0) - 1.0;
            v * scale
        })
        .collect()
}

fn put_f32(dev: &Device, vals: &[f32]) -> Buffer {
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let b = dev.buffer(bytes.len().max(4)).unwrap();
    b.upload(&bytes).unwrap();
    b
}

fn put_u16(dev: &Device, vals: &[u16]) -> Buffer {
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let b = dev.buffer(bytes.len().max(4)).unwrap();
    b.upload(&bytes).unwrap();
    b
}

fn put_u32(dev: &Device, vals: &[u32]) -> Buffer {
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let b = dev.buffer(bytes.len().max(4)).unwrap();
    b.upload(&bytes).unwrap();
    b
}

fn pw(w: &Words) -> Arg<'_> {
    Arg::Bytes(w.bytes())
}

#[test]
fn metal_df2_slice_q8_head_and_q8_gemv_r8_all_row_counts_match_f64() {
    let Ok(dev) = Device::open() else {
        return;
    };
    let kern = MetalKernels::load(&dev).unwrap();
    let df2 = DFlash2MetalPipelines::load(&dev).unwrap();

    let vocab = 64_usize;
    let k = 256_usize;
    let shortlist_ids: Vec<u32> = vec![61, 0, 17, 33, 5, 42, 19, 63, 12, 27, 8, 55, 3, 29, 48, 1];
    let n_short = shortlist_ids.len();

    let w_dense = synth(vocab * k, 11, 0.5);
    let q8_host = Q8HostMatrix::quantize(vocab, k, &w_dense).unwrap();
    let q8_full = Q8Dev::stack(&dev, &[&q8_host]).unwrap();
    let q8_short = Q8Dev::alloc(&dev, n_short, k).unwrap();
    let ids_buf = put_u32(&dev, &shortlist_ids);

    // 1) Slice shortlist rows on GPU
    let p_slice = Words::new().u(n_short).u(k).u(vocab);
    let mut b = dev.batch().unwrap();
    go(
        &mut b,
        &df2.slice_q8_head,
        [n_short as u32, 1, 1],
        256,
        &[
            Arg::Buffer(&q8_full.buf),
            q8_full.s_arg(),
            q8_full.b_arg(),
            Arg::Buffer(&ids_buf),
            Arg::Buffer(&q8_short.buf),
            q8_short.s_arg(),
            q8_short.b_arg(),
            pw(&p_slice),
        ],
    )
    .unwrap();
    b.finish().unwrap();

    // 2) Verify q8_gemv_r8 on the sliced matrix across nb = 1..=10 (covers <=4, 5..=7, ==8, >8!)
    let deq_full = q8_host.dequantize();
    for nb in [1_usize, 2, 4, 5, 6, 7, 8, 9, 10] {
        let x = synth(nb * k, 100 + nb as u32, 0.7);
        let x_buf = put_f32(&dev, &x);
        let y_buf = dev.buffer(4 * nb * n_short).unwrap();
        let p_g = prm::gemv(n_short, k, nb, k, n_short, (n_short, n_short), 0, 0, 0);
        let mut b = dev.batch().unwrap();
        go(
            &mut b,
            &kern.q8_gemv_r8,
            [n_short.div_ceil(64) as u32, 1, 1],
            256,
            &[
                Arg::Buffer(&q8_short.buf),
                q8_short.s_arg(),
                q8_short.b_arg(),
                Arg::Buffer(&x_buf),
                Arg::Buffer(&x_buf),
                Arg::Buffer(&x_buf),
                Arg::Buffer(&y_buf),
                pw(&p_g),
            ],
        )
        .unwrap();
        b.finish().unwrap();
        let got = read_f32(&y_buf, 0, nb * n_short).unwrap();
        let mut max_err = 0.0_f64;
        for row_b in 0..nb {
            for (sr, &vid) in shortlist_ids.iter().enumerate() {
                let mut acc = 0.0_f64;
                let w_off = (vid as usize) * k;
                let x_off = row_b * k;
                for c in 0..k {
                    acc += deq_full[w_off + c] * f64::from(x[x_off + c]);
                }
                let err = (f64::from(got[row_b * n_short + sr]) - acc).abs();
                if err > max_err {
                    max_err = err;
                }
            }
        }
        assert!(max_err < 1e-4, "q8_gemv_r8 nb={nb} max_err={max_err}");
    }
}

#[test]
fn metal_df2_nvfp4_and_bf16_gemms_match_cpu_all_m() {
    let Ok(dev) = Device::open() else {
        return;
    };
    let pipes = DFlash2MetalPipelines::load(&dev).unwrap();

    let rows = 19_usize; // non-multiple of 4 to test tail guard
    let k = 128_usize;
    let w_fp4 = Nvfp4HostMatrix::quantize(rows, k, &synth(rows * k, 21, 0.8)).unwrap();
    let w_fp4_dev = MetalNvfp4Matrix::upload(&dev, &w_fp4).unwrap();

    for m in [1_usize, 3, 4, 5, 6, 7, 8, 10] {
        let x = synth(m * k, 300 + m as u32, 0.6);
        let x_buf = put_f32(&dev, &x);
        let y_buf = dev.buffer(4 * m * rows).unwrap();
        let p = Words::new()
            .u(rows)
            .u(k)
            .u(m)
            .u(rows)
            .f(w_fp4.global_scale());
        let mut b = dev.batch().unwrap();
        go(
            &mut b,
            &pipes.nvfp4_gemm,
            [rows.div_ceil(16) as u32, 1, 1],
            128,
            &[
                Arg::Buffer(&w_fp4_dev.packed),
                Arg::Buffer(&w_fp4_dev.scales),
                Arg::Buffer(&x_buf),
                Arg::Buffer(&y_buf),
                pw(&p),
            ],
        )
        .unwrap();
        b.finish().unwrap();
        let got = read_f32(&y_buf, 0, m * rows).unwrap();
        for r_m in 0..m {
            let expected = nvfp4_gemv_cpu(&w_fp4, &x[r_m * k..(r_m + 1) * k]);
            for r in 0..rows {
                let err = (got[r_m * rows + r] - expected[r]).abs();
                assert!(err < 1e-4, "df2_nvfp4_gemm m={m} b={r_m} r={r} err={err}");
            }
        }
    }

    // Test bf16_gemm for both k%4==0 and k%4!=0
    for k_bf in [128_usize, 130] {
        let bits: Vec<u16> = synth(rows * k_bf, 41 + k_bf as u32, 0.5)
            .into_iter()
            .map(f2bf)
            .collect();
        let w_bf = Bf16Host {
            rows,
            k: k_bf,
            bits: bits.clone(),
        };
        let w_buf = put_u16(&dev, &bits);
        for m in [1_usize, 4, 7, 8, 9] {
            let x = synth(m * k_bf, 500 + m as u32, 0.5);
            let x_buf = put_f32(&dev, &x);
            let y_buf = dev.buffer(4 * m * rows).unwrap();
            let p = Words::new().u(rows).u(k_bf).u(m);
            let mut b = dev.batch().unwrap();
            go(
                &mut b,
                &pipes.bf16_gemm,
                [rows.div_ceil(4) as u32, 1, 1],
                128,
                &[
                    Arg::Buffer(&w_buf),
                    Arg::Buffer(&x_buf),
                    Arg::Buffer(&y_buf),
                    pw(&p),
                ],
            )
            .unwrap();
            b.finish().unwrap();
            let got = read_f32(&y_buf, 0, m * rows).unwrap();
            for r_m in 0..m {
                let expected = bf16_gemv_cpu(&w_bf, &x[r_m * k_bf..(r_m + 1) * k_bf]);
                for r in 0..rows {
                    let err = (got[r_m * rows + r] - expected[r]).abs();
                    assert!(
                        err < 1e-4,
                        "df2_bf16_gemm k={k_bf} m={m} b={r_m} r={r} err={err}"
                    );
                }
            }
        }
    }
}

#[test]
fn metal_df2_norm_conv_rope_attend_topk_walk_match_cpu() {
    let Ok(dev) = Device::open() else {
        return;
    };
    let pipes = DFlash2MetalPipelines::load(&dev).unwrap();

    // 1) rmsnorm_add (both add_resid=0 and add_resid=1)
    let h = 256_usize;
    let rows = 8_usize;
    let eps = 1e-6_f32;
    let resid_in = synth(rows * h, 61, 1.0);
    let add_in = synth(rows * h, 62, 0.5);
    let w_norm: Vec<u16> = synth(h, 63, 1.2).into_iter().map(f2bf).collect();
    let resid_buf = put_f32(&dev, &resid_in);
    let add_buf = put_f32(&dev, &add_in);
    let w_buf = put_u16(&dev, &w_norm);
    let out_buf = dev.buffer(4 * rows * h).unwrap();
    let p_n = Words::new().u(h).u(rows).u(1).f(eps);
    let mut b = dev.batch().unwrap();
    go(
        &mut b,
        &pipes.rmsnorm_add,
        [rows as u32, 1, 1],
        256,
        &[
            Arg::Buffer(&resid_buf),
            Arg::Buffer(&add_buf),
            Arg::Buffer(&w_buf),
            Arg::Buffer(&out_buf),
            pw(&p_n),
        ],
    )
    .unwrap();
    b.finish().unwrap();
    let got_out = read_f32(&out_buf, 0, rows * h).unwrap();
    let got_res = read_f32(&resid_buf, 0, rows * h).unwrap();
    for r in 0..rows {
        let sum: Vec<f32> = (0..h)
            .map(|i| resid_in[r * h + i] + add_in[r * h + i])
            .collect();
        let expected = rmsnorm_bf16_cpu(&sum, &w_norm, eps);
        for i in 0..h {
            assert!((got_res[r * h + i] - sum[i]).abs() < 1e-6);
            assert!((got_out[r * h + i] - expected[i]).abs() < 1e-5);
        }
    }

    // 2) df2_conv (side 0 and side 1)
    let groups = 16_usize;
    let dyn_c = synth(rows * 4 * groups, 71, 0.3);
    let base_k: Vec<u16> = synth(4 * h, 72, 0.4).into_iter().map(f2bf).collect();
    let x_conv = synth(rows * h, 73, 0.8);
    let x_cbuf = put_f32(&dev, &x_conv);
    let dyn_buf = put_f32(&dev, &dyn_c);
    let base_buf = put_u16(&dev, &base_k);
    let y_cbuf = dev.buffer(4 * rows * h).unwrap();
    for side in [0_usize, 1] {
        let p_c = Words::new().u(h).u(rows).u(rows).u(groups).u(side);
        let mut b = dev.batch().unwrap();
        go(
            &mut b,
            &pipes.conv,
            [h.div_ceil(256) as u32, rows as u32, 1],
            256,
            &[
                Arg::Buffer(&x_cbuf),
                Arg::Buffer(&dyn_buf),
                Arg::Buffer(&base_buf),
                Arg::Buffer(&y_cbuf),
                pw(&p_c),
            ],
        )
        .unwrap();
        b.finish().unwrap();
        let got = read_f32(&y_cbuf, 0, rows * h).unwrap();
        let expected = df2_conv_cpu(&x_conv, &dyn_c, &base_k, rows, h, rows, groups, side);
        for i in 0..rows * h {
            assert!(
                (got[i] - expected[i]).abs() < 1e-5,
                "conv side={side} i={i}"
            );
        }
    }

    // 3) df2_ctx_kv + df2_block_qkv + df2_attend (with ring wrap-around!)
    let q_heads = 8_usize;
    let kv_heads = 2_usize;
    let d = 128_usize;
    let ring = 16_usize;
    let window = 10_usize;
    let ctx_pos0 = 12_usize; // wraps past ring=16!
    let ctx_rows = 7_usize; // positions 12..19
    let anchor = ctx_pos0 + ctx_rows; // 19
    let blk_rows = 4_usize;
    let theta = 10_000.0_f32;
    let scale = 1.0_f32 / (d as f32).sqrt();

    let k_ctx_raw = synth(ctx_rows * kv_heads * d, 81, 0.6);
    let v_ctx_raw = synth(ctx_rows * kv_heads * d, 82, 0.6);
    let q_blk_raw = synth(blk_rows * q_heads * d, 83, 0.6);
    let k_blk_raw = synth(blk_rows * kv_heads * d, 84, 0.6);
    let v_blk_raw = synth(blk_rows * kv_heads * d, 85, 0.6);
    let qn_w: Vec<u16> = synth(d, 86, 1.0).into_iter().map(f2bf).collect();
    let kn_w: Vec<u16> = synth(d, 87, 1.0).into_iter().map(f2bf).collect();

    let k_ring_buf = dev.buffer(4 * ring * kv_heads * d).unwrap();
    let v_ring_buf = dev.buffer(4 * ring * kv_heads * d).unwrap();
    let q_out_buf = dev.buffer(4 * blk_rows * q_heads * d).unwrap();
    let k_blk_buf = dev.buffer(4 * blk_rows * kv_heads * d).unwrap();
    let v_blk_buf = dev.buffer(4 * blk_rows * kv_heads * d).unwrap();
    let att_out_buf = dev.buffer(4 * blk_rows * q_heads * d).unwrap();

    let mut b = dev.batch().unwrap();
    let p_ctx = Words::new()
        .u(ctx_rows)
        .u(kv_heads)
        .u(ctx_pos0)
        .u(ring)
        .f(eps)
        .f(theta);
    go(
        &mut b,
        &pipes.ctx_kv,
        [kv_heads as u32, ctx_rows as u32, 1],
        32,
        &[
            Arg::Buffer(&put_f32(&dev, &k_ctx_raw)),
            Arg::Buffer(&put_f32(&dev, &v_ctx_raw)),
            Arg::Buffer(&put_u16(&dev, &kn_w)),
            Arg::Buffer(&k_ring_buf),
            Arg::Buffer(&v_ring_buf),
            pw(&p_ctx),
        ],
    )
    .unwrap();
    let p_bq = Words::new()
        .u(blk_rows)
        .u(q_heads)
        .u(kv_heads)
        .u(anchor)
        .f(eps)
        .f(theta);
    go(
        &mut b,
        &pipes.block_qkv,
        [(q_heads + kv_heads) as u32, blk_rows as u32, 1],
        32,
        &[
            Arg::Buffer(&put_f32(&dev, &q_blk_raw)),
            Arg::Buffer(&put_f32(&dev, &k_blk_raw)),
            Arg::Buffer(&put_f32(&dev, &v_blk_raw)),
            Arg::Buffer(&put_u16(&dev, &qn_w)),
            Arg::Buffer(&put_u16(&dev, &kn_w)),
            Arg::Buffer(&q_out_buf),
            Arg::Buffer(&k_blk_buf),
            Arg::Buffer(&v_blk_buf),
            pw(&p_bq),
        ],
    )
    .unwrap();
    let p_att = Words::new()
        .u(blk_rows)
        .u(q_heads)
        .u(kv_heads)
        .u(anchor)
        .u(anchor)
        .u(window)
        .u(ring)
        .f(scale);
    go(
        &mut b,
        &pipes.attend,
        [q_heads as u32, blk_rows as u32, 1],
        32,
        &[
            Arg::Buffer(&q_out_buf),
            Arg::Buffer(&k_blk_buf),
            Arg::Buffer(&v_blk_buf),
            Arg::Buffer(&k_ring_buf),
            Arg::Buffer(&v_ring_buf),
            Arg::Buffer(&att_out_buf),
            pw(&p_att),
        ],
    )
    .unwrap();
    b.finish().unwrap();

    // CPU reference for attend
    let mut k_ring_cpu = vec![0.0_f32; ring * kv_heads * d];
    let mut v_ring_cpu = vec![0.0_f32; ring * kv_heads * d];
    for r in 0..ctx_rows {
        let pos = ctx_pos0 + r;
        let slot = pos % ring;
        let kn = head_norm_rope_cpu(
            &k_ctx_raw[r * kv_heads * d..(r + 1) * kv_heads * d],
            &kn_w,
            kv_heads,
            pos,
            eps,
            theta,
        );
        k_ring_cpu[slot * kv_heads * d..(slot + 1) * kv_heads * d].copy_from_slice(&kn);
        v_ring_cpu[slot * kv_heads * d..(slot + 1) * kv_heads * d]
            .copy_from_slice(&v_ctx_raw[r * kv_heads * d..(r + 1) * kv_heads * d]);
    }
    let mut q_cpu = vec![0.0_f32; blk_rows * q_heads * d];
    let mut k_blk_cpu = vec![0.0_f32; blk_rows * kv_heads * d];
    for r in 0..blk_rows {
        let pos = anchor + r;
        q_cpu[r * q_heads * d..(r + 1) * q_heads * d].copy_from_slice(&head_norm_rope_cpu(
            &q_blk_raw[r * q_heads * d..(r + 1) * q_heads * d],
            &qn_w,
            q_heads,
            pos,
            eps,
            theta,
        ));
        k_blk_cpu[r * kv_heads * d..(r + 1) * kv_heads * d].copy_from_slice(&head_norm_rope_cpu(
            &k_blk_raw[r * kv_heads * d..(r + 1) * kv_heads * d],
            &kn_w,
            kv_heads,
            pos,
            eps,
            theta,
        ));
    }
    let got_att = read_f32(&att_out_buf, 0, blk_rows * q_heads * d).unwrap();
    for r in 0..blk_rows {
        let reach = anchor + r + 1;
        let row_lo = reach.saturating_sub(window);
        for qh in 0..q_heads {
            let kh = qh / (q_heads / kv_heads);
            let qv = &q_cpu[(r * q_heads + qh) * d..((r * q_heads + qh) + 1) * d];
            let mut scores = Vec::new();
            let mut vals: Vec<&[f32]> = Vec::new();
            for pos in row_lo..anchor {
                let slot = pos % ring;
                let kv = &k_ring_cpu[(slot * kv_heads + kh) * d..((slot * kv_heads + kh) + 1) * d];
                let vv = &v_ring_cpu[(slot * kv_heads + kh) * d..((slot * kv_heads + kh) + 1) * d];
                let dot: f64 = qv
                    .iter()
                    .zip(kv)
                    .map(|(&a, &c)| f64::from(a) * f64::from(c))
                    .sum();
                scores.push(dot * f64::from(scale));
                vals.push(vv);
            }
            for br in 0..blk_rows {
                let kv = &k_blk_cpu[(br * kv_heads + kh) * d..((br * kv_heads + kh) + 1) * d];
                let vv = &v_blk_raw[(br * kv_heads + kh) * d..((br * kv_heads + kh) + 1) * d];
                let dot: f64 = qv
                    .iter()
                    .zip(kv)
                    .map(|(&a, &c)| f64::from(a) * f64::from(c))
                    .sum();
                scores.push(dot * f64::from(scale));
                vals.push(vv);
            }
            let mx = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let ws: Vec<f64> = scores.iter().map(|&s| (s - mx).exp()).collect();
            let sum_w: f64 = ws.iter().sum();
            let dst_off = (r * q_heads + qh) * d;
            for dim in 0..d {
                let mut acc = 0.0_f64;
                for (w, vv) in ws.iter().zip(&vals) {
                    acc += w * f64::from(vv[dim]);
                }
                let exp_v = (acc / sum_w) as f32;
                let err = (got_att[dst_off + dim] - exp_v).abs();
                assert!(err < 1e-4, "attend r={r} qh={qh} dim={dim} err={err}");
            }
        }
    }

    // 4) df2_topk16 + df2_walk (both softcap=0.0 and softcap=30.0)
    let slots = 7_usize;
    let n_short = 512_usize;
    let top_k = 16_usize;
    let vocab = 1024_usize;
    let rank = 256_usize;
    let shortlist_ids: Vec<u32> = (0..n_short).map(|i| (i * 2) as u32).collect();
    let logits = synth(slots * n_short, 91, 8.0);
    let hp = synth(slots * rank, 92, 0.5);
    let pred_cb: Vec<u16> = synth(vocab * rank, 93, 0.4).into_iter().map(f2bf).collect();
    let succ_cb: Vec<u16> = synth(vocab * rank, 94, 0.4).into_iter().map(f2bf).collect();

    let uv_buf = dev.buffer(4 * slots * top_k).unwrap();
    let ui_buf = dev.buffer(4 * slots * top_k).unwrap();
    let p_tk = Words::new().u(slots).u(n_short).u(top_k);
    let mut b = dev.batch().unwrap();
    go(
        &mut b,
        &pipes.topk16,
        [slots as u32, 1, 1],
        256,
        &[
            Arg::Buffer(&put_f32(&dev, &logits)),
            Arg::Buffer(&put_u32(&dev, &shortlist_ids)),
            Arg::Buffer(&uv_buf),
            Arg::Buffer(&ui_buf),
            pw(&p_tk),
        ],
    )
    .unwrap();
    b.finish().unwrap();
    let got_uv = read_f32(&uv_buf, 0, slots * top_k).unwrap();
    let got_ui = read_u32(&ui_buf, 0, slots * top_k).unwrap();
    let (exp_uv, exp_ui) = df2_topk_cpu(&logits, &shortlist_ids, slots, top_k);
    assert_eq!(got_ui, exp_ui);
    for i in 0..slots * top_k {
        assert!((got_uv[i] - exp_uv[i]).abs() < 1e-6);
    }

    let anchor_tok = 42_u32;
    let hp_buf = put_f32(&dev, &hp);
    let pred_buf = put_u16(&dev, &pred_cb);
    let succ_buf = put_u16(&dev, &succ_cb);
    for softcap in [0.0_f32, 30.0] {
        let seq_buf = put_u32(&dev, &[anchor_tok; 8]);
        let p_w = Words::new().u(slots).u(rank).u(top_k).u(vocab).f(softcap);
        let mut b = dev.batch().unwrap();
        go(
            &mut b,
            &pipes.walk,
            [1, 1, 1],
            rank as u32,
            &[
                Arg::Buffer(&uv_buf),
                Arg::Buffer(&ui_buf),
                Arg::Buffer(&hp_buf),
                Arg::Buffer(&pred_buf),
                Arg::Buffer(&succ_buf),
                Arg::Buffer(&seq_buf),
                pw(&p_w),
            ],
        )
        .unwrap();
        b.finish().unwrap();
        let got_seq = read_u32(&seq_buf, 0, 1 + slots).unwrap();
        let exp_seq = df2_walk_cpu(
            anchor_tok, &exp_uv, &exp_ui, &hp, &pred_cb, &succ_cb, slots, rank, top_k, vocab,
            softcap,
        );
        assert_eq!(got_seq, exp_seq, "df2_walk mismatch at softcap={softcap}");
    }
    // Touch bf16_to_f32 to confirm round-trip sanity
    assert!((bf16_to_f32(f2bf(1.5)) - 1.5).abs() < 1e-6);
}

#[test]
fn metal_df2_head_shape_allows_trimmed_head_and_rejects_invalid() {
    assert_eq!(
        validate_head_shape((200_058, 2304), 201_024, 2304),
        Ok(200_058)
    );
    assert_eq!(
        validate_head_shape((201_024, 2304), 201_024, 2304),
        Ok(201_024)
    );
    assert!(validate_head_shape((0, 2304), 201_024, 2304).is_err());
    assert!(validate_head_shape((201_025, 2304), 201_024, 2304).is_err());
    assert!(validate_head_shape((200_058, 2048), 201_024, 2304).is_err());
}

#[test]
fn metal_df2_nvfp4_sgh16_mpp_and_topk_ties_match_cpu() {
    let Ok(dev) = Device::open() else {
        return;
    };
    let pipes = DFlash2MetalPipelines::load(&dev).unwrap();

    // Non-multiple-of-64 rows to exercise BN=64 tail guard across m=1,3,4,7,8,10.
    let rows = 71_usize;
    let k = 128_usize;
    let w_fp4 = Nvfp4HostMatrix::quantize(rows, k, &synth(rows * k, 131, 0.7)).unwrap();
    let w_dev = MetalNvfp4Matrix::upload(&dev, &w_fp4).unwrap();
    for m in [1_usize, 3, 4, 7, 8, 10] {
        let x = synth(m * k, 700 + m as u32, 0.6);
        let x_buf = put_f32(&dev, &x);
        let p = Words::new()
            .u(rows)
            .u(k)
            .u(m)
            .u(rows)
            .f(w_fp4.global_scale());
        let expected: Vec<Vec<f32>> = (0..m)
            .map(|r_m| nvfp4_gemv_cpu(&w_fp4, &x[r_m * k..(r_m + 1) * k]))
            .collect();

        // Check both MSL 3.2 simdgroup_half8x8 and Metal 4 MPP (when supported).
        let mut candidates: Vec<(&str, &crate::ffi::metal::Pipeline)> =
            vec![("df2_nvfp4_sgh16", &pipes.nvfp4_sgh16)];
        if let Some(mpp) = pipes.nvfp4_mpp.as_ref() {
            candidates.push(("df2_nvfp4_mpp", mpp));
        }
        for (label, pipe) in candidates {
            let y_buf = dev.buffer(4 * m * rows).unwrap();
            let mut b = dev.batch().unwrap();
            go(
                &mut b,
                pipe,
                [rows.div_ceil(64) as u32, 1, 1],
                128,
                &[
                    Arg::Buffer(&w_dev.packed),
                    Arg::Buffer(&w_dev.scales),
                    Arg::Buffer(&x_buf),
                    Arg::Buffer(&y_buf),
                    pw(&p),
                ],
            )
            .unwrap();
            b.finish().unwrap();
            let got = read_f32(&y_buf, 0, m * rows).unwrap();
            for (r_m, exp_row) in expected.iter().enumerate() {
                for (r, &exp_v) in exp_row.iter().enumerate() {
                    let err = (got[r_m * rows + r] - exp_v).abs();
                    assert!(err < 1e-2, "{label} m={m} b={r_m} r={r} err={err}");
                }
            }
        }
    }

    // Exercise df2_topk16 tail (n % 4 != 0) and exact smallest-index tie-breaking
    // even when all top-16 entries land on the same thread (stride 256).
    let n_odd = 515_usize;
    let top_k = 16_usize;
    let shortlist_ids: Vec<u32> = (0..n_odd).map(|i| (i * 3 + 7) as u32).collect();
    let mut logits = vec![-10.0_f32; n_odd];
    logits[..20].fill(42.0); // exact ties in first 20 slots!
    logits[514] = 99.0; // tail element beyond n4!
    let uv_buf = dev.buffer(4 * top_k).unwrap();
    let ui_buf = dev.buffer(4 * top_k).unwrap();
    let p_tk = Words::new().u(1).u(n_odd).u(top_k);
    let mut b = dev.batch().unwrap();
    go(
        &mut b,
        &pipes.topk16,
        [1, 1, 1],
        256,
        &[
            Arg::Buffer(&put_f32(&dev, &logits)),
            Arg::Buffer(&put_u32(&dev, &shortlist_ids)),
            Arg::Buffer(&uv_buf),
            Arg::Buffer(&ui_buf),
            pw(&p_tk),
        ],
    )
    .unwrap();
    b.finish().unwrap();
    let (exp_uv, exp_ui) = df2_topk_cpu(&logits, &shortlist_ids, 1, top_k);
    assert_eq!(read_u32(&ui_buf, 0, top_k).unwrap(), exp_ui);
    assert_eq!(read_f32(&uv_buf, 0, top_k).unwrap(), exp_uv);
}
