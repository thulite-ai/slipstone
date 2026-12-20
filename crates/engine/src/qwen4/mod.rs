//! Native **`Qwen4-35B-A3B`** / **`Thulite 35B-A3B`** (`general.architecture = "qwen4exp"`)
//! inference engine — 4-stream Hyper-Connections, 3:1 hybrid Gated DeltaNet +
//! Qwen Sparse Attention (QSA), zero-VRAM host `pread` PLE Engram N-gram table
//! (`blk.1`, `20.48B` params) with optional `0700` Sovereign Engram Overlay,
//! 256-expert top-8 Sparse MoE (`TQ1_0` ternary + GGML `IQ2_XS`/`IQ2_S`/
//! `IQ3_XXS`/`IQ3_S`/`IQ4_NL`/`IQ4_XS`/`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`BF16`),
//! and optional `blk.40` native MTP speculative decoding.
//!
//! Pure-Rust, zero-dependency implementation:
#![forbid(unsafe_code)]

pub mod config;
#[cfg(target_os = "linux")]
pub mod cuda;
pub mod iq_tables;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod metal;
pub mod msl;
pub mod ptx_moe;
pub mod ptx_ops;
pub mod quant;
pub mod reference;
pub mod serve;
pub mod split;

pub use config::{Qwen4Config, Qwen4HadamardConfig, Qwen4PleConfig};
pub use quant::Qwen4QuantKind;
pub use split::{PleTableReader, SovereignEngramOverlay, SplitGguf, SplitTensorInfo};

#[cfg(test)]
#[allow(
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::chunks_exact_to_as_chunks,
    clippy::indexing_slicing,
    clippy::integer_division,
    clippy::items_after_statements,
    clippy::too_many_lines,
    clippy::unwrap_used,
    reason = "unit and real-GGUF integration tests"
)]
mod tests {
    use std::path::Path;

    use super::*;
    use crate::gdn::bonsai_tok::BonsaiTokenizer;

    #[test]
    fn real_qwen4_split_gguf_parses_config_tokenizer_and_ple_pread() {
        let p = Path::new(
            "/home/nate/dev/inkling-5070ti-lab/models/bakeoff/Qwen4-35B-A3B-GGUF/UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf",
        );
        if !p.is_file() {
            return;
        }
        let split = SplitGguf::open(p).unwrap();
        assert_eq!(split.split_count(), 2);

        let cfg = Qwen4Config::from_split_gguf(&split).unwrap();
        assert_eq!(cfg.trunk_layers, 40);
        assert_eq!(cfg.mtp_layers, 1);
        assert_eq!(cfg.hidden_size, 2048);
        assert_eq!(cfg.vocab_size, 248_320);
        assert_eq!(cfg.hc_mult, 4);
        assert_eq!(cfg.hc_low_rank, 256);
        assert_eq!(cfg.gdn_trunk_count(), 30);
        assert_eq!(cfg.qsa_trunk_count(), 10);
        assert_eq!(cfg.expert_count, 256);
        assert_eq!(cfg.expert_used_count, 8);
        assert_eq!(cfg.indexer_kpool, 4);
        assert_eq!(cfg.indexer_top_k, 2048);

        let ple_cfg = cfg.ple.as_ref().unwrap();
        assert_eq!(ple_cfg.layer, 1);
        assert_eq!(ple_cfg.n_heads, 16);
        assert_eq!(ple_cfg.ple_dim, 128);

        let ple_reader = split
            .open_ple_reader(ple_cfg.ple_dim, ple_cfg.min_table_rows, None)
            .unwrap();
        assert_eq!(ple_reader.kind(), Qwen4QuantKind::Iq4Nl);
        let mut rows = vec![0_u32; ple_cfg.n_heads];
        ple_cfg.hash_rows(760, &[271, 248_069], &mut rows);
        let mut out = vec![0.0_f32; ple_cfg.n_heads * ple_cfg.ple_dim];
        ple_reader.gather_rows_into(&rows, &mut out).unwrap();
        assert!(out.iter().all(|v| v.is_finite()));
        assert!(out.iter().any(|&v| v != 0.0));

        let tok = BonsaiTokenizer::from_gguf(p).unwrap();
        let prompt = "<|im_start|>user\nWhat is the capital of France? Answer in one short sentence.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        let got = tok.encode(prompt);
        let expected: &[u32] = &[
            248_045, 846, 198, 3710, 369, 279, 6511, 314, 9338, 30, 21134, 303, 799, 2716, 11316,
            13, 248_046, 198, 248_045, 74455, 198, 248_068, 271, 248_069, 271,
        ];
        assert_eq!(got.as_slice(), expected, "Qwen4 tokenizer mismatch vs llama.cpp");
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "live 24 GB RTX 5070 Ti CUDA parity test against llama.cpp-qwen4 oracle"]
    fn live_cuda_qwen4_35b_matches_llama_cpp_oracle() {
        use std::time::Instant;
        let p = Path::new(
            "/home/nate/dev/inkling-5070ti-lab/models/bakeoff/Qwen4-35B-A3B-GGUF/UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf",
        );
        assert!(p.is_file(), "missing local Qwen4-35B-A3B-UD-IQ2_XS GGUF");
        let cuda_lib = crate::ffi::cuda::Cuda::load().unwrap();
        let dev = cuda_lib.device(0).unwrap();
        let ctx = dev.context().unwrap();

        let t_load = Instant::now();
        let mut eng = cuda::Qwen4CudaEngine::load(&ctx, p, 2048, None).unwrap();
        eprintln!("Qwen4-35B-A3B loaded in {:.2}s", t_load.elapsed().as_secs_f64());

        let tok = BonsaiTokenizer::from_gguf(p).unwrap();
        let prompt = "<|im_start|>user\nWhat is the capital of France? Answer in one short sentence.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        let prompt_ids = tok.encode(prompt);

        let t_pre = Instant::now();
        let mut next = 0_u32;
        let mut step0_logits = None;
        for (i, &tid) in prompt_ids.iter().enumerate() {
            let last = i + 1 == prompt_ids.len();
            let (pred, lg) = eng.step_token(tid, last).unwrap();
            next = pred;
            if last {
                step0_logits = lg;
            }
        }
        eprintln!(
            "Prefill {} tokens in {:.1} ms ({:.1} tok/s)",
            prompt_ids.len(),
            t_pre.elapsed().as_secs_f64() * 1000.0,
            prompt_ids.len() as f64 / t_pre.elapsed().as_secs_f64()
        );

        let logits = step0_logits.unwrap();
        let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let lse = max_l
            + logits
                .iter()
                .map(|&v| f64::from(v - max_l).exp())
                .sum::<f64>()
                .ln() as f32;
        let mut ranked: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        eprintln!("Step-0 top-5:");
        for &(id, lg) in ranked.iter().take(5) {
            eprintln!("  id={id} tok={:?} logprob={:.6}", tok.decode(&[id as u32]), lg - lse);
        }

        let t_gen = Instant::now();
        let mut out_ids = vec![next];
        for _ in 0..23 {
            if next == tok.special.im_end || next == tok.special.endoftext {
                break;
            }
            let (pred, _) = eng.step_token(next, false).unwrap();
            next = pred;
            if next == tok.special.im_end || next == tok.special.endoftext {
                break;
            }
            out_ids.push(next);
        }
        let gen_s = t_gen.elapsed().as_secs_f64();
        let reply = tok.decode(&out_ids);
        eprintln!(
            "Generated {} tokens in {:.1} ms ({:.1} tok/s): {:?}",
            out_ids.len(),
            gen_s * 1000.0,
            out_ids.len() as f64 / gen_s.max(1e-6),
            reply
        );
        assert_eq!(ranked[0].0, 760, "step-0 argmax mismatch vs llama.cpp-qwen4");
        assert_eq!(reply, "The capital of France is Paris.");
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "live 24 GB RTX 5070 Ti CUDA blk.40 native MTP smoke test"]
    fn live_cuda_qwen4_35b_mtp_draft_step() {
        let p = Path::new(
            "/home/nate/dev/inkling-5070ti-lab/models/bakeoff/Qwen4-35B-A3B-GGUF/UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf",
        );
        assert!(p.is_file(), "missing local Qwen4-35B-A3B-UD-IQ2_XS GGUF");
        let cuda_lib = crate::ffi::cuda::Cuda::load().unwrap();
        let dev = cuda_lib.device(0).unwrap();
        let ctx = dev.context().unwrap();

        let mut eng = cuda::Qwen4CudaEngine::load_with_opts(&ctx, p, 2048, None, true).unwrap();
        assert!(eng.has_mtp(), "expected embedded blk.40 MTP to load");
        let tok = BonsaiTokenizer::from_gguf(p).unwrap();
        let prompt = "<|im_start|>user\nWhat is the capital of France? Answer in one short sentence.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        let prompt_ids = tok.encode(prompt);
        let mut pred = 0_u32;
        for (i, &tid) in prompt_ids.iter().enumerate() {
            let (p_id, _) = eng.step_token(tid, false).unwrap();
            pred = p_id;
            if let Some(&next_prompt_tok) = prompt_ids.get(i + 1) {
                let _ = eng.mtp_draft_step(next_prompt_tok, i).unwrap();
            }
        }
        assert_eq!(pred, 760, "trunk step-0 argmax");
        let draft1 = eng.mtp_draft_step(pred, prompt_ids.len() - 1).unwrap();
        let (trunk_next, _) = eng.step_token(pred, false).unwrap();
        let draft2 = eng.mtp_draft_step(trunk_next, prompt_ids.len()).unwrap();
        let (trunk_next2, _) = eng.step_token(trunk_next, false).unwrap();
        eprintln!(
            "Qwen4 blk.40 MTP: VRAM={:.2} GiB, pred={:?} ({pred}), mtp_draft1={:?} ({draft1}) vs trunk_next={:?} ({trunk_next}), mtp_draft2={:?} ({draft2}) vs trunk_next2={:?} ({trunk_next2})",
            eng.used_vram_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
            tok.decode(&[pred]),
            tok.decode(&[draft1]),
            tok.decode(&[trunk_next]),
            tok.decode(&[draft2]),
            tok.decode(&[trunk_next2]),
        );
        assert!((draft1 as usize) < eng.config().vocab_size);
        assert!((draft2 as usize) < eng.config().vocab_size);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn cuda_moe_kernels_match_cpu_dequant_all_11_formats() {
        let Ok(cuda_lib) = crate::ffi::cuda::Cuda::load() else {
            return;
        };
        let Ok(dev) = cuda_lib.device(0) else {
            return;
        };
        let ctx = dev.context().unwrap();
        cuda::verify_moe_gemv_all_formats(&ctx).unwrap();
    }

    #[cfg(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
    fn emit_rust_synthetic_qwen4_fixture(out_dir: &Path) -> (std::path::PathBuf, std::path::PathBuf) {
        use std::io::Write as _;

        struct SynthBuilder {
            rng: u64,
            tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)>,
        }

        impl SynthBuilder {
            fn next_f32(&mut self, scale: f32) -> f32 {
                self.rng ^= self.rng << 13;
                self.rng ^= self.rng >> 7;
                self.rng ^= self.rng << 17;
                let u = ((self.rng >> 40) as f32) / 16_777_216.0 - 0.5;
                u * 2.0 * scale
            }

            fn f32_bytes(xs: &[f32]) -> Vec<u8> {
                let mut b = Vec::with_capacity(xs.len() * 4);
                for &v in xs {
                    b.extend_from_slice(&v.to_le_bytes());
                }
                b
            }

            fn push_f32(&mut self, name: String, dims: Vec<u64>, scale: f32, ones: bool) {
                let n: usize = dims.iter().map(|&d| d as usize).product();
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(if ones {
                        1.0 + self.next_f32(0.02)
                    } else {
                        self.next_f32(scale)
                    });
                }
                self.tensors.push((name, dims, 0, Self::f32_bytes(&v)));
            }

            fn push_f32_vec(&mut self, name: String, dims: Vec<u64>, xs: &[f32]) {
                self.tensors.push((name, dims, 0, Self::f32_bytes(xs)));
            }

            fn push_tq1_exps(&mut self, name: String, cols: usize, rows: usize, exps: usize) {
                let nb = cols / 256;
                let mut raw = vec![0_u8; exps * rows * nb * 54];
                let scale_f16 = crate::gdn::ptq1::f32_to_f16(0.04).to_le_bytes();
                for blk in raw.chunks_exact_mut(54) {
                    for b in &mut blk[..52] {
                        self.rng = self
                            .rng
                            .wrapping_mul(6_364_136_223_846_793_005)
                            .wrapping_add(1);
                        *b = ((self.rng >> 32) % 243) as u8;
                    }
                    blk[52] = scale_f16[0];
                    blk[53] = scale_f16[1];
                }
                self.tensors
                    .push((name, vec![cols as u64, rows as u64, exps as u64], 34, raw));
            }
        }

        std::fs::create_dir_all(out_dir).unwrap();
        let mut b = SynthBuilder {
            rng: 0x1234_5678_9ABC_DEF0_u64,
            tensors: Vec::new(),
        };

        let hidden = 1024_usize;
        let hc = 4_usize;
        let hc_dim = hc * hidden;
        let hc_lr = 64_usize;
        let vocab = 128_usize;
        let trunk_layers = 4_usize;
        let (nh, nkv, hd, rope_dim) = (8_usize, 2_usize, 128_usize, 64_usize);
        let (nk, nv, ssm_d, conv_k) = (4_usize, 8_usize, 128_usize, 4_usize);
        let conv_ch = 2 * nk * ssm_d + nv * ssm_d;
        let (n_exp, k_used, exp_ffn, sh_ffn) = (8_usize, 4_usize, 512_usize, 256_usize);
        let (idx_h, idx_d, idx_topk, kpool) = (2_usize, 64_usize, 16_usize, 4_usize);
        let (ple_ngram, ple_hpn, ple_dim, ple_ck) = (3_usize, 4_usize, 128_usize, 4_usize);
        let ple_vocabs: [u64; 8] = [31, 37, 41, 43, 47, 53, 59, 61];
        let mut ple_offsets = [0_u64; 8];
        let mut acc = 0_u64;
        for (i, &pv) in ple_vocabs.iter().enumerate() {
            ple_offsets[i] = acc;
            acc += pv;
        }
        let ple_rows = acc as usize;

        enum Kv {
            U32(u32),
            F32(f32),
            Str(&'static str),
            ArrU32(Vec<u32>),
            ArrU64(Vec<u64>),
            ArrBool(Vec<bool>),
        }

        fn write_gguf(
            path: &Path,
            kvs: &[(&str, Kv)],
            tensors: &[(String, Vec<u64>, u32, Vec<u8>)],
        ) {
            let mut hdr = Vec::new();
            hdr.extend_from_slice(b"GGUF");
            hdr.extend_from_slice(&3_u32.to_le_bytes());
            hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
            hdr.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
            let push_str = |buf: &mut Vec<u8>, s: &str| {
                buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
                buf.extend_from_slice(s.as_bytes());
            };
            for (k, v) in kvs {
                push_str(&mut hdr, k);
                match v {
                    Kv::U32(x) => {
                        hdr.extend_from_slice(&4_u32.to_le_bytes());
                        hdr.extend_from_slice(&x.to_le_bytes());
                    }
                    Kv::F32(x) => {
                        hdr.extend_from_slice(&6_u32.to_le_bytes());
                        hdr.extend_from_slice(&x.to_le_bytes());
                    }
                    Kv::Str(s) => {
                        hdr.extend_from_slice(&8_u32.to_le_bytes());
                        push_str(&mut hdr, s);
                    }
                    Kv::ArrU32(xs) => {
                        hdr.extend_from_slice(&9_u32.to_le_bytes());
                        hdr.extend_from_slice(&4_u32.to_le_bytes());
                        hdr.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                        for &x in xs {
                            hdr.extend_from_slice(&x.to_le_bytes());
                        }
                    }
                    Kv::ArrU64(xs) => {
                        hdr.extend_from_slice(&9_u32.to_le_bytes());
                        hdr.extend_from_slice(&10_u32.to_le_bytes());
                        hdr.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                        for &x in xs {
                            hdr.extend_from_slice(&x.to_le_bytes());
                        }
                    }
                    Kv::ArrBool(xs) => {
                        hdr.extend_from_slice(&9_u32.to_le_bytes());
                        hdr.extend_from_slice(&7_u32.to_le_bytes());
                        hdr.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                        for &x in xs {
                            hdr.push(u8::from(x));
                        }
                    }
                }
            }
            let mut off = 0_u64;
            for (name, dims, gtype, data) in tensors {
                push_str(&mut hdr, name);
                hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
                for &d in dims {
                    hdr.extend_from_slice(&d.to_le_bytes());
                }
                hdr.extend_from_slice(&gtype.to_le_bytes());
                hdr.extend_from_slice(&off.to_le_bytes());
                let aligned = (data.len() as u64).div_ceil(32) * 32;
                off += aligned;
            }
            let pad_hdr = (32 - (hdr.len() % 32)) % 32;
            hdr.resize(hdr.len() + pad_hdr, 0);
            let mut f = std::fs::File::create(path).unwrap();
            f.write_all(&hdr).unwrap();
            for (_, _, _, data) in tensors {
                f.write_all(data).unwrap();
                let p = (32 - (data.len() % 32)) % 32;
                if p > 0 {
                    f.write_all(&vec![0_u8; p]).unwrap();
                }
            }
        }

        b.push_f32("token_embd.weight".into(), vec![hidden as u64, vocab as u64], 0.1, false);
        b.push_f32("output.weight".into(), vec![hidden as u64, vocab as u64], 0.1, false);
        b.push_f32("output_hc_norm.weight".into(), vec![hc_dim as u64], 0.0, true);
        b.push_f32("output_hc_down.weight".into(), vec![hc_dim as u64, hc_lr as u64], 0.03, false);
        b.push_f32("output_hc_up.weight".into(), vec![hc_lr as u64, hc_dim as u64], 0.03, false);

        for il in 0..trunk_layers {
            for pref in ["hc_attn", "hc_ffn"] {
                b.push_f32(format!("blk.{il}.{pref}_norm.weight"), vec![hc_dim as u64], 0.0, true);
                b.push_f32(
                    format!("blk.{il}.{pref}_down_inject.weight"),
                    vec![hc_dim as u64, (hc_lr + hc) as u64],
                    0.03,
                    false,
                );
                b.push_f32(format!("blk.{il}.{pref}_up.weight"), vec![hc_lr as u64, hc_dim as u64], 0.03, false);
            }
            if il == 1 {
                b.push_f32("blk.1.ple_key.weight".into(), vec![hidden as u64, hc_dim as u64], 0.03, false);
                b.push_f32("blk.1.ple_value.weight".into(), vec![hidden as u64, hidden as u64], 0.03, false);
                b.push_f32("blk.1.ple_norm_key.weight".into(), vec![hc_dim as u64], 0.0, true);
                b.push_f32("blk.1.ple_norm_query.weight".into(), vec![hc_dim as u64], 0.0, true);
                b.push_f32("blk.1.ple_norm_conv.weight".into(), vec![hc_dim as u64], 0.0, true);
                b.push_f32("blk.1.ple_conv1d.weight".into(), vec![ple_ck as u64, hc_dim as u64], 0.05, false);
            }
            if il == 3 {
                b.push_f32(format!("blk.{il}.attn_q.weight"), vec![hidden as u64, (nh * 2 * hd) as u64], 0.03, false);
                b.push_f32(format!("blk.{il}.attn_k.weight"), vec![hidden as u64, (nkv * hd) as u64], 0.03, false);
                b.push_f32(format!("blk.{il}.attn_v.weight"), vec![hidden as u64, (nkv * hd) as u64], 0.03, false);
                b.push_f32(format!("blk.{il}.attn_output.weight"), vec![(nh * hd) as u64, hidden as u64], 0.03, false);
                b.push_f32(format!("blk.{il}.attn_q_norm.weight"), vec![hd as u64], 0.0, true);
                b.push_f32(format!("blk.{il}.attn_k_norm.weight"), vec![hd as u64], 0.0, true);
                b.push_f32(format!("blk.{il}.indexer.q_proj.weight"), vec![hidden as u64, (idx_h * idx_d) as u64], 0.03, false);
                b.push_f32(format!("blk.{il}.indexer.k_proj.weight"), vec![hidden as u64, idx_d as u64], 0.03, false);
                b.push_f32(format!("blk.{il}.indexer.q_norm.weight"), vec![idx_d as u64], 0.0, true);
                b.push_f32(format!("blk.{il}.indexer.k_norm.weight"), vec![idx_d as u64], 0.0, true);
            } else {
                b.push_f32(
                    format!("blk.{il}.attn_qkv_gate.weight"),
                    vec![hidden as u64, (conv_ch + nv * ssm_d) as u64],
                    0.03,
                    false,
                );
                b.push_f32(format!("blk.{il}.ssm_conv1d.weight"), vec![conv_k as u64, conv_ch as u64], 0.05, false);
                b.push_f32(format!("blk.{il}.ssm_dt.bias"), vec![nv as u64], 0.1, false);
                let a_vals: Vec<f32> = (0..nv).map(|_| -b.next_f32(0.4).abs() - 0.1).collect();
                b.push_f32_vec(format!("blk.{il}.ssm_a"), vec![nv as u64], &a_vals);
                b.push_f32(format!("blk.{il}.ssm_beta_alpha.weight"), vec![hidden as u64, (2 * nv) as u64], 0.03, false);
                b.push_f32(format!("blk.{il}.ssm_norm.weight"), vec![ssm_d as u64], 0.0, true);
                b.push_f32(format!("blk.{il}.ssm_out.weight"), vec![(nv * ssm_d) as u64, hidden as u64], 0.03, false);
            }
            b.push_f32(format!("blk.{il}.ffn_gate_inp.weight"), vec![hidden as u64, n_exp as u64], 0.05, false);
            let signs_in: Vec<f32> = (0..hidden).map(|j| if (j + il) % 2 == 0 { 1.0 } else { -1.0 }).collect();
            let signs_down: Vec<f32> = (0..exp_ffn).map(|j| if (j + il) % 3 == 0 { -1.0 } else { 1.0 }).collect();
            b.push_f32_vec(format!("blk.{il}.hadamard_moe_in.signs"), vec![hidden as u64], &signs_in);
            b.push_f32_vec(format!("blk.{il}.hadamard_moe_down.signs"), vec![exp_ffn as u64], &signs_down);
            b.push_tq1_exps(format!("blk.{il}.ffn_gate_exps.weight"), hidden, exp_ffn, n_exp);
            b.push_tq1_exps(format!("blk.{il}.ffn_up_exps.weight"), hidden, exp_ffn, n_exp);
            b.push_tq1_exps(format!("blk.{il}.ffn_down_exps.weight"), exp_ffn, hidden, n_exp);
            b.push_f32(format!("blk.{il}.ffn_gate_inp_shexp.weight"), vec![hidden as u64], 0.05, false);
            b.push_f32(format!("blk.{il}.ffn_gate_shexp.weight"), vec![hidden as u64, sh_ffn as u64], 0.04, false);
            b.push_f32(format!("blk.{il}.ffn_up_shexp.weight"), vec![hidden as u64, sh_ffn as u64], 0.04, false);
            b.push_f32(format!("blk.{il}.ffn_down_shexp.weight"), vec![sh_ffn as u64, hidden as u64], 0.04, false);
        }

        let total_tensors = (b.tensors.len() + 1) as u32;
        let kvs0 = vec![
            ("general.architecture", Kv::Str("qwen4exp")),
            ("qwen4exp.block_count", Kv::U32(trunk_layers as u32)),
            ("qwen4exp.nextn_predict_layers", Kv::U32(0)),
            ("qwen4exp.context_length", Kv::U32(4096)),
            ("qwen4exp.embedding_length", Kv::U32(hidden as u32)),
            ("qwen4exp.attention.head_count", Kv::U32(nh as u32)),
            ("qwen4exp.attention.head_count_kv", Kv::U32(nkv as u32)),
            ("qwen4exp.attention.key_length", Kv::U32(hd as u32)),
            ("qwen4exp.attention.value_length", Kv::U32(hd as u32)),
            ("qwen4exp.rope.dimension_count", Kv::U32(rope_dim as u32)),
            ("qwen4exp.rope.dimension_sections", Kv::ArrU32(vec![11, 11, 10, 0])),
            ("qwen4exp.rope.freq_base", Kv::F32(10_000_000.0)),
            ("qwen4exp.attention.layer_norm_rms_epsilon", Kv::F32(1e-6)),
            ("qwen4exp.hyper_connection.count", Kv::U32(hc as u32)),
            ("qwen4exp.hyper_connection.low_rank", Kv::U32(hc_lr as u32)),
            ("qwen4exp.attention.recurrent_layers", Kv::ArrBool(vec![true, true, true, false])),
            ("qwen4exp.attention.indexer.head_count", Kv::U32(idx_h as u32)),
            ("qwen4exp.attention.indexer.key_length", Kv::U32(idx_d as u32)),
            ("qwen4exp.attention.indexer.top_k", Kv::U32(idx_topk as u32)),
            ("qwen4exp.attention.compress_ratios", Kv::ArrU32(vec![0, 0, 0, kpool as u32])),
            ("qwen4exp.ssm.conv_kernel", Kv::U32(conv_k as u32)),
            ("qwen4exp.ssm.state_size", Kv::U32(ssm_d as u32)),
            ("qwen4exp.ssm.group_count", Kv::U32(nk as u32)),
            ("qwen4exp.ssm.time_step_rank", Kv::U32(nv as u32)),
            ("qwen4exp.ssm.inner_size", Kv::U32((nv * ssm_d) as u32)),
            ("qwen4exp.expert_count", Kv::U32(n_exp as u32)),
            ("qwen4exp.expert_used_count", Kv::U32(k_used as u32)),
            ("qwen4exp.expert_feed_forward_length", Kv::U32(exp_ffn as u32)),
            ("qwen4exp.expert_shared_feed_forward_length", Kv::U32(sh_ffn as u32)),
            ("qwen4exp.ple.layers", Kv::ArrU32(vec![1])),
            ("qwen4exp.ple.ngram_size", Kv::U32(ple_ngram as u32)),
            ("qwen4exp.ple.heads_per_ngram", Kv::U32(ple_hpn as u32)),
            ("qwen4exp.ple.conv_kernel", Kv::U32(ple_ck as u32)),
            ("qwen4exp.ple.eos_token_id", Kv::U32(2)),
            ("qwen4exp.ple.image_token_id", Kv::U32(3)),
            ("qwen4exp.embedding_length_per_layer_input", Kv::U32(ple_dim as u32)),
            (
                "qwen4exp.ple.layer_multipliers",
                Kv::ArrU64(vec![23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071]),
            ),
            ("qwen4exp.ple.head_offsets", Kv::ArrU64(ple_offsets.to_vec())),
            ("qwen4exp.ple.head_vocab_sizes", Kv::ArrU64(ple_vocabs.to_vec())),
            ("prism.hadamard.block_size", Kv::U32(1024)),
            ("prism.hadamard.sign_mode", Kv::Str("explicit-post")),
            ("split.no", Kv::U32(0)),
            ("split.count", Kv::U32(2)),
            ("split.tensors.count", Kv::U32(total_tensors)),
        ];

        let shard0 = out_dir.join("qwen4-synth-00001-of-00002.gguf");
        let shard1 = out_dir.join("qwen4-synth-00002-of-00002.gguf");
        write_gguf(&shard0, &kvs0, &b.tensors);

        let ple_vals: Vec<f32> = (0..ple_rows * ple_dim).map(|_| b.next_f32(0.08)).collect();
        let kvs1 = vec![
            ("split.no", Kv::U32(1)),
            ("split.count", Kv::U32(2)),
            ("split.tensors.count", Kv::U32(total_tensors)),
        ];
        write_gguf(
            &shard1,
            &kvs1,
            &[(
                "per_layer_token_embd.weight".into(),
                vec![ple_dim as u64, ple_rows as u64],
                0,
                SynthBuilder::f32_bytes(&ple_vals),
            )],
        );

        let overlay = out_dir.join("sovereign.slipengr");
        let mut ov = Vec::new();
        ov.extend_from_slice(b"SLIPENGR");
        ov.extend_from_slice(&1_u32.to_le_bytes());
        ov.extend_from_slice(&(ple_dim as u32).to_le_bytes());
        ov.extend_from_slice(&2_u32.to_le_bytes());
        for row in [0_u32, 7_u32] {
            ov.extend_from_slice(&row.to_le_bytes());
            for _ in 0..ple_dim {
                ov.extend_from_slice(&0.05_f32.to_le_bytes());
            }
        }
        std::fs::write(&overlay, &ov).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::set_permissions(&overlay, std::fs::Permissions::from_mode(0o600)).unwrap();
        }
        (shard0, overlay)
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn synthetic_tq1_hadamard_engram_lora_cuda_matches_cpu_ref() {
        let Ok(cuda_lib) = crate::ffi::cuda::Cuda::load() else {
            return;
        };
        let Ok(dev) = cuda_lib.device(0) else {
            return;
        };
        let ctx = dev.context().unwrap();

        let tmp_dir = std::env::temp_dir().join(format!("slipstone-qwen4-synth-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        let (shard0, overlay) = emit_rust_synthetic_qwen4_fixture(&tmp_dir);

        // 1) Base TQ1_0 + explicit-post Hadamard + PLE + QSA sparse top-k (> 16 tokens!)
        let mut ref_model = reference::Qwen4RefModel::from_split_gguf(&shard0, Some(&overlay)).unwrap();
        let mut ref_state = reference::Qwen4RefState::new(&ref_model.cfg);
        let mut gpu = cuda::Qwen4CudaEngine::load(&ctx, &shard0, 64, Some(&overlay)).unwrap();

        let tokens: Vec<u32> = (0..20).map(|i| ((i * 19 + 7) % 120) as u32).collect();
        let mut max_diff = 0.0_f32;
        for (step, &tid) in tokens.iter().enumerate() {
            let (ref_logits, _) = ref_model.step(&mut ref_state, tid).unwrap();
            let (gpu_arg, gpu_logits_opt) = gpu.step_token(tid, true).unwrap();
            let gpu_logits = gpu_logits_opt.unwrap();
            let ref_arg = ref_logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as u32;
            let step_diff = ref_logits
                .iter()
                .zip(gpu_logits.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            if step_diff > max_diff {
                max_diff = step_diff;
            }
            assert!(
                step_diff < 2e-3,
                "step {step} CUDA vs CPU ref max logit diff = {step_diff}"
            );
            assert_eq!(gpu_arg, ref_arg, "step {step} argmax mismatch");
        }
        eprintln!("Synthetic 4L TQ1_0+Hadamard+PLE+Overlay+QSA-sparse CUDA 20-tok max_diff={max_diff:.6}");

        // 2) Hot-swap rank-4 QSA LoRA on layer 3 (Q/K/V/O) parity check.
        let cfg = ref_model.cfg.clone();
        let hidden = cfg.hidden_size;
        let q_out = cfg.attn_heads * 2 * cfg.attn_head_dim;
        let kv_out = cfg.attn_kv_heads * cfg.attn_head_dim;
        let o_in = cfg.attn_heads * cfg.attn_head_dim;
        let rank = 4_usize;
        let scale = 0.5_f32;
        let make_vec = |n: usize, salt: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 29 + salt * 13) % 89) as f32 - 44.0) * 0.002)
                .collect()
        };
        let qa = make_vec(rank * hidden, 1);
        let qb = make_vec(q_out * rank, 2);
        let ka = make_vec(rank * hidden, 3);
        let kb = make_vec(kv_out * rank, 4);
        let va = make_vec(rank * hidden, 5);
        let vb = make_vec(kv_out * rank, 6);
        let oa = make_vec(rank * o_in, 7);
        let ob = make_vec(hidden * rank, 8);

        gpu.reset().unwrap();
        gpu.set_qsa_lora(&ctx, 3, "q", rank, scale, &qa, &qb).unwrap();
        gpu.set_qsa_lora(&ctx, 3, "k", rank, scale, &ka, &kb).unwrap();
        gpu.set_qsa_lora(&ctx, 3, "v", rank, scale, &va, &vb).unwrap();
        gpu.set_qsa_lora(&ctx, 3, "o", rank, scale, &oa, &ob).unwrap();

        ref_model.qsa_lora[0] = reference::RefQsaLora {
            q: Some(reference::RefLoraPair { rank, scale, a: qa, b: qb }),
            k: Some(reference::RefLoraPair { rank, scale, a: ka, b: kb }),
            v: Some(reference::RefLoraPair { rank, scale, a: va, b: vb }),
            o: Some(reference::RefLoraPair { rank, scale, a: oa, b: ob }),
        };
        let mut lora_state = reference::Qwen4RefState::new(&ref_model.cfg);
        let mut max_lora_diff = 0.0_f32;
        for &tid in &tokens[..6] {
            let (rl, _) = ref_model.step(&mut lora_state, tid).unwrap();
            let (_, gl) = gpu.step_token(tid, true).unwrap();
            let d = rl
                .iter()
                .zip(gl.unwrap().iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            if d > max_lora_diff {
                max_lora_diff = d;
            }
        }
        assert!(
            max_lora_diff < 2e-3,
            "QSA hot-swap LoRA CUDA vs CPU max_diff={max_lora_diff}"
        );
        eprintln!("Synthetic QSA hot-swap LoRA CUDA 6-tok max_diff={max_lora_diff:.6}");
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn synthetic_tq1_hadamard_engram_lora_metal_matches_cpu_ref() {
        let Ok(dev) = crate::ffi::metal::Device::open() else {
            return;
        };
        let tmp_dir = std::env::temp_dir().join(format!("slipstone-qwen4-metal-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        let (shard0, overlay) = emit_rust_synthetic_qwen4_fixture(&tmp_dir);

        let mut ref_model = reference::Qwen4RefModel::from_split_gguf(&shard0, Some(&overlay)).unwrap();
        let mut ref_state = reference::Qwen4RefState::new(&ref_model.cfg);
        let mut gpu = metal::Qwen4MetalEngine::load(dev, &shard0, 64, Some(&overlay)).unwrap();

        let tokens: Vec<u32> = (0..20).map(|i| ((i * 19 + 7) % 120) as u32).collect();
        let mut max_diff = 0.0_f32;
        for (step, &tid) in tokens.iter().enumerate() {
            let (ref_logits, _) = ref_model.step(&mut ref_state, tid).unwrap();
            let (gpu_arg, gpu_logits_opt) = gpu.step_token(tid, true).unwrap();
            let gpu_logits = gpu_logits_opt.unwrap();
            let ref_arg = ref_logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as u32;
            let step_diff = ref_logits
                .iter()
                .zip(gpu_logits.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            if step_diff > max_diff {
                max_diff = step_diff;
            }
            assert!(
                step_diff < 2e-3,
                "step {step} Metal 4 vs CPU ref max logit diff = {step_diff}"
            );
            assert_eq!(gpu_arg, ref_arg, "step {step} Metal 4 argmax mismatch");
        }
        eprintln!("Synthetic 4L TQ1_0+Hadamard+PLE+Overlay+QSA-sparse Metal 4 20-tok max_diff={max_diff:.6}");

        // Hot-swap rank-4 QSA LoRA on Metal 4
        let cfg = ref_model.cfg.clone();
        let hidden = cfg.hidden_size;
        let q_out = cfg.attn_heads * 2 * cfg.attn_head_dim;
        let kv_out = cfg.attn_kv_heads * cfg.attn_head_dim;
        let o_in = cfg.attn_heads * cfg.attn_head_dim;
        let rank = 4_usize;
        let scale = 0.5_f32;
        let make_vec = |n: usize, salt: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 29 + salt * 13) % 89) as f32 - 44.0) * 0.002)
                .collect()
        };
        let qa = make_vec(rank * hidden, 1);
        let qb = make_vec(q_out * rank, 2);
        let ka = make_vec(rank * hidden, 3);
        let kb = make_vec(kv_out * rank, 4);
        let va = make_vec(rank * hidden, 5);
        let vb = make_vec(kv_out * rank, 6);
        let oa = make_vec(rank * o_in, 7);
        let ob = make_vec(hidden * rank, 8);

        gpu.reset().unwrap();
        gpu.set_qsa_lora(3, "q", rank, scale, &qa, &qb).unwrap();
        gpu.set_qsa_lora(3, "k", rank, scale, &ka, &kb).unwrap();
        gpu.set_qsa_lora(3, "v", rank, scale, &va, &vb).unwrap();
        gpu.set_qsa_lora(3, "o", rank, scale, &oa, &ob).unwrap();

        ref_model.qsa_lora[0] = reference::RefQsaLora {
            q: Some(reference::RefLoraPair { rank, scale, a: qa, b: qb }),
            k: Some(reference::RefLoraPair { rank, scale, a: ka, b: kb }),
            v: Some(reference::RefLoraPair { rank, scale, a: va, b: vb }),
            o: Some(reference::RefLoraPair { rank, scale, a: oa, b: ob }),
        };
        let mut lora_state = reference::Qwen4RefState::new(&ref_model.cfg);
        let mut max_lora_diff = 0.0_f32;
        for &tid in &tokens[..6] {
            let (rl, _) = ref_model.step(&mut lora_state, tid).unwrap();
            let (_, gl) = gpu.step_token(tid, true).unwrap();
            let d = rl
                .iter()
                .zip(gl.unwrap().iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            if d > max_lora_diff {
                max_lora_diff = d;
            }
        }
        assert!(
            max_lora_diff < 2e-3,
            "QSA hot-swap LoRA Metal 4 vs CPU max_diff={max_lora_diff}"
        );
        eprintln!("Synthetic QSA hot-swap LoRA Metal 4 6-tok max_diff={max_lora_diff:.6}");
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}
