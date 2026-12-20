//! Native **`Qwen4-35B-A3B`** / **`Thulite 35B-A3B`** (`general.architecture = "qwen4exp"`)
//! inference engine — 4-stream Hyper-Connections, 3:1 hybrid Gated DeltaNet +
//! Qwen Sparse Attention (QSA), zero-VRAM host `pread` PLE Engram N-gram table
//! (`blk.1`, `20.48B` params) with optional `0700` Sovereign Engram Overlay,
//! 256-expert top-8 Sparse MoE (11 CUDA MoE formats: `IQ2_XS`/`IQ2_S`/`IQ3_XXS`/
//! `IQ3_S`/`IQ4_XS`/`TQ1_0`/`Q4_K`/`Q6_K`/`Q8_0`/`BF16`/`F32`; 15 Metal 4 dense/MoE
//! formats adding `Q2_K`/`Q3_K`/`Q5_K`/`F16`), and optional preloaded embedded
//! `blk.40` MTP layer (`mtp_draft_step` / `mtp_draft_step_with_logits` engine API).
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

pub use config::{
    Qwen4Config, Qwen4HadamardConfig, Qwen4MtpSnapshot, Qwen4PleConfig, Qwen4StateSnapshot,
};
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

    fn env_qwen4_gguf() -> Option<std::path::PathBuf> {
        let p = std::path::PathBuf::from(std::env::var_os("SLIPSTONE_TEST_QWEN4_GGUF")?);
        p.is_file().then_some(p)
    }

    #[test]
    #[ignore = "requires SLIPSTONE_TEST_QWEN4_GGUF pointing to Qwen4-35B-A3B split GGUF"]
    fn real_qwen4_split_gguf_parses_config_tokenizer_and_ple_pread() {
        let Some(p) = env_qwen4_gguf() else {
            return;
        };
        let split = SplitGguf::open(&p).unwrap();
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

        let tok = BonsaiTokenizer::from_gguf(&p).unwrap();
        let prompt = "<|im_start|>user\nWhat is the capital of France? Answer in one short sentence.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        let got = tok.encode(prompt);
        let expected: &[u32] = &[
            248_045, 846, 198, 3710, 369, 279, 6511, 314, 9338, 30, 21134, 303, 799, 2716, 11316,
            13, 248_046, 198, 248_045, 74455, 198, 248_068, 271, 248_069, 271,
        ];
        assert_eq!(
            got.as_slice(),
            expected,
            "Qwen4 tokenizer mismatch vs llama.cpp"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires SLIPSTONE_TEST_QWEN4_GGUF and CUDA GPU for live Qwen4-35B-A3B oracle check"]
    fn live_cuda_qwen4_35b_matches_llama_cpp_oracle() {
        use std::time::Instant;
        let p_opt = env_qwen4_gguf();
        assert!(
            p_opt.is_some(),
            "set SLIPSTONE_TEST_QWEN4_GGUF to Qwen4-35B-A3B split GGUF"
        );
        let p = p_opt.unwrap();
        let cuda_lib = crate::ffi::cuda::Cuda::load().unwrap();
        let dev = cuda_lib.device(0).unwrap();
        let ctx = dev.context().unwrap();

        let t_load = Instant::now();
        let mut eng = cuda::Qwen4CudaEngine::load(&ctx, &p, 2048, None).unwrap();
        eprintln!(
            "Qwen4-35B-A3B loaded in {:.2}s",
            t_load.elapsed().as_secs_f64()
        );

        let tok = BonsaiTokenizer::from_gguf(&p).unwrap();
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
        assert!(
            logits.iter().all(|v| v.is_finite()),
            "non-finite live logits"
        );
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
            eprintln!(
                "  id={id} tok={:?} logprob={:.6}",
                tok.decode(&[id as u32]),
                lg - lse
            );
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
        assert_eq!(
            ranked[0].0, 760,
            "step-0 argmax mismatch vs llama.cpp-qwen4"
        );
        assert_eq!(reply, "The capital of France is Paris.");
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires SLIPSTONE_TEST_QWEN4_GGUF and CUDA GPU for live blk.40 MTP check"]
    fn live_cuda_qwen4_35b_mtp_draft_step() {
        let p_opt = env_qwen4_gguf();
        assert!(
            p_opt.is_some(),
            "set SLIPSTONE_TEST_QWEN4_GGUF to Qwen4-35B-A3B split GGUF"
        );
        let p = p_opt.unwrap();
        let cuda_lib = crate::ffi::cuda::Cuda::load().unwrap();
        let dev = cuda_lib.device(0).unwrap();
        let ctx = dev.context().unwrap();

        let mut eng = cuda::Qwen4CudaEngine::load_with_opts(&ctx, &p, 2048, None, true).unwrap();
        assert!(eng.has_mtp(), "expected embedded blk.40 MTP to load");
        let tok = BonsaiTokenizer::from_gguf(&p).unwrap();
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

    fn emit_rust_synthetic_qwen4_fixture(
        out_dir: &Path,
        hadamard_block_size: usize,
    ) -> (std::path::PathBuf, std::path::PathBuf) {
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
        let mtp_il = trunk_layers;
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

        b.push_f32(
            "token_embd.weight".into(),
            vec![hidden as u64, vocab as u64],
            0.1,
            false,
        );
        b.push_f32(
            "output.weight".into(),
            vec![hidden as u64, vocab as u64],
            0.1,
            false,
        );
        b.push_f32(
            "output_hc_norm.weight".into(),
            vec![hc_dim as u64],
            0.0,
            true,
        );
        b.push_f32(
            "output_hc_down.weight".into(),
            vec![hc_dim as u64, hc_lr as u64],
            0.03,
            false,
        );
        b.push_f32(
            "output_hc_up.weight".into(),
            vec![hc_lr as u64, hc_dim as u64],
            0.03,
            false,
        );

        for il in 0..=trunk_layers {
            if il == mtp_il {
                b.push_f32(
                    format!("blk.{il}.nextn.eh_proj.weight"),
                    vec![(2 * hidden) as u64, hidden as u64],
                    0.03,
                    false,
                );
                b.push_f32(
                    format!("blk.{il}.nextn.enorm.weight"),
                    vec![hidden as u64],
                    0.0,
                    true,
                );
                b.push_f32(
                    format!("blk.{il}.nextn.hnorm.weight"),
                    vec![hc_dim as u64],
                    0.0,
                    true,
                );
                b.push_f32(
                    format!("blk.{il}.nextn.hc_head_norm.weight"),
                    vec![hc_dim as u64],
                    0.0,
                    true,
                );
                b.push_f32(
                    format!("blk.{il}.nextn.hc_head_down.weight"),
                    vec![hc_dim as u64, hc_lr as u64],
                    0.03,
                    false,
                );
                b.push_f32(
                    format!("blk.{il}.nextn.hc_head_up.weight"),
                    vec![hc_lr as u64, hc_dim as u64],
                    0.03,
                    false,
                );
            }
            for pref in ["hc_attn", "hc_ffn"] {
                b.push_f32(
                    format!("blk.{il}.{pref}_norm.weight"),
                    vec![hc_dim as u64],
                    0.0,
                    true,
                );
                b.push_f32(
                    format!("blk.{il}.{pref}_down_inject.weight"),
                    vec![hc_dim as u64, (hc_lr + hc) as u64],
                    0.03,
                    false,
                );
                b.push_f32(
                    format!("blk.{il}.{pref}_up.weight"),
                    vec![hc_lr as u64, hc_dim as u64],
                    0.03,
                    false,
                );
            }
            if il == 1 {
                b.push_f32(
                    "blk.1.ple_key.weight".into(),
                    vec![hidden as u64, hc_dim as u64],
                    0.03,
                    false,
                );
                b.push_f32(
                    "blk.1.ple_value.weight".into(),
                    vec![hidden as u64, hidden as u64],
                    0.03,
                    false,
                );
                b.push_f32(
                    "blk.1.ple_norm_key.weight".into(),
                    vec![hc_dim as u64],
                    0.0,
                    true,
                );
                b.push_f32(
                    "blk.1.ple_norm_query.weight".into(),
                    vec![hc_dim as u64],
                    0.0,
                    true,
                );
                b.push_f32(
                    "blk.1.ple_norm_conv.weight".into(),
                    vec![hc_dim as u64],
                    0.0,
                    true,
                );
                b.push_f32(
                    "blk.1.ple_conv1d.weight".into(),
                    vec![ple_ck as u64, hc_dim as u64],
                    0.05,
                    false,
                );
            }
            if il == 3 || il == mtp_il {
                b.push_f32(
                    format!("blk.{il}.attn_q.weight"),
                    vec![hidden as u64, (nh * 2 * hd) as u64],
                    0.03,
                    false,
                );
                b.push_f32(
                    format!("blk.{il}.attn_k.weight"),
                    vec![hidden as u64, (nkv * hd) as u64],
                    0.03,
                    false,
                );
                b.push_f32(
                    format!("blk.{il}.attn_v.weight"),
                    vec![hidden as u64, (nkv * hd) as u64],
                    0.03,
                    false,
                );
                b.push_f32(
                    format!("blk.{il}.attn_output.weight"),
                    vec![(nh * hd) as u64, hidden as u64],
                    0.03,
                    false,
                );
                b.push_f32(
                    format!("blk.{il}.attn_q_norm.weight"),
                    vec![hd as u64],
                    0.0,
                    true,
                );
                b.push_f32(
                    format!("blk.{il}.attn_k_norm.weight"),
                    vec![hd as u64],
                    0.0,
                    true,
                );
                b.push_f32(
                    format!("blk.{il}.indexer.q_proj.weight"),
                    vec![hidden as u64, (idx_h * idx_d) as u64],
                    0.03,
                    false,
                );
                b.push_f32(
                    format!("blk.{il}.indexer.k_proj.weight"),
                    vec![hidden as u64, idx_d as u64],
                    0.03,
                    false,
                );
                b.push_f32(
                    format!("blk.{il}.indexer.q_norm.weight"),
                    vec![idx_d as u64],
                    0.0,
                    true,
                );
                b.push_f32(
                    format!("blk.{il}.indexer.k_norm.weight"),
                    vec![idx_d as u64],
                    0.0,
                    true,
                );
            } else {
                b.push_f32(
                    format!("blk.{il}.attn_qkv_gate.weight"),
                    vec![hidden as u64, (conv_ch + nv * ssm_d) as u64],
                    0.03,
                    false,
                );
                b.push_f32(
                    format!("blk.{il}.ssm_conv1d.weight"),
                    vec![conv_k as u64, conv_ch as u64],
                    0.05,
                    false,
                );
                b.push_f32(format!("blk.{il}.ssm_dt.bias"), vec![nv as u64], 0.1, false);
                let a_vals: Vec<f32> = (0..nv).map(|_| -b.next_f32(0.4).abs() - 0.1).collect();
                b.push_f32_vec(format!("blk.{il}.ssm_a"), vec![nv as u64], &a_vals);
                if il == 1 {
                    // Exercise split ssm_beta + ssm_alpha path alongside fused layers 0 & 2.
                    b.push_f32(
                        format!("blk.{il}.ssm_beta.weight"),
                        vec![hidden as u64, nv as u64],
                        0.03,
                        false,
                    );
                    b.push_f32(
                        format!("blk.{il}.ssm_alpha.weight"),
                        vec![hidden as u64, nv as u64],
                        0.03,
                        false,
                    );
                } else {
                    b.push_f32(
                        format!("blk.{il}.ssm_beta_alpha.weight"),
                        vec![hidden as u64, (2 * nv) as u64],
                        0.03,
                        false,
                    );
                }
                b.push_f32(
                    format!("blk.{il}.ssm_norm.weight"),
                    vec![ssm_d as u64],
                    0.0,
                    true,
                );
                b.push_f32(
                    format!("blk.{il}.ssm_out.weight"),
                    vec![(nv * ssm_d) as u64, hidden as u64],
                    0.03,
                    false,
                );
            }
            b.push_f32(
                format!("blk.{il}.ffn_gate_inp.weight"),
                vec![hidden as u64, n_exp as u64],
                0.05,
                false,
            );
            let signs_in: Vec<f32> = (0..hidden)
                .map(|j| if (j + il) % 2 == 0 { 1.0 } else { -1.0 })
                .collect();
            let signs_down: Vec<f32> = (0..exp_ffn)
                .map(|j| if (j + il) % 3 == 0 { -1.0 } else { 1.0 })
                .collect();
            b.push_f32_vec(
                format!("blk.{il}.hadamard_moe_in.signs"),
                vec![hidden as u64],
                &signs_in,
            );
            b.push_f32_vec(
                format!("blk.{il}.hadamard_moe_down.signs"),
                vec![exp_ffn as u64],
                &signs_down,
            );
            b.push_tq1_exps(
                format!("blk.{il}.ffn_gate_exps.weight"),
                hidden,
                exp_ffn,
                n_exp,
            );
            b.push_tq1_exps(
                format!("blk.{il}.ffn_up_exps.weight"),
                hidden,
                exp_ffn,
                n_exp,
            );
            b.push_tq1_exps(
                format!("blk.{il}.ffn_down_exps.weight"),
                exp_ffn,
                hidden,
                n_exp,
            );
            b.push_f32(
                format!("blk.{il}.ffn_gate_inp_shexp.weight"),
                vec![hidden as u64],
                0.05,
                false,
            );
            b.push_f32(
                format!("blk.{il}.ffn_gate_shexp.weight"),
                vec![hidden as u64, sh_ffn as u64],
                0.04,
                false,
            );
            b.push_f32(
                format!("blk.{il}.ffn_up_shexp.weight"),
                vec![hidden as u64, sh_ffn as u64],
                0.04,
                false,
            );
            b.push_f32(
                format!("blk.{il}.ffn_down_shexp.weight"),
                vec![sh_ffn as u64, hidden as u64],
                0.04,
                false,
            );
        }

        // Include non-unit per_layer_token_embd.scale (0.85) in shard 1 alongside PLE table.
        let total_tensors = (b.tensors.len() + 2) as u32;
        let kvs0 = vec![
            ("general.architecture", Kv::Str("qwen4exp")),
            ("qwen4exp.block_count", Kv::U32((trunk_layers + 1) as u32)),
            ("qwen4exp.nextn_predict_layers", Kv::U32(1)),
            ("qwen4exp.context_length", Kv::U32(4096)),
            ("qwen4exp.embedding_length", Kv::U32(hidden as u32)),
            ("qwen4exp.attention.head_count", Kv::U32(nh as u32)),
            ("qwen4exp.attention.head_count_kv", Kv::U32(nkv as u32)),
            ("qwen4exp.attention.key_length", Kv::U32(hd as u32)),
            ("qwen4exp.attention.value_length", Kv::U32(hd as u32)),
            ("qwen4exp.rope.dimension_count", Kv::U32(rope_dim as u32)),
            (
                "qwen4exp.rope.dimension_sections",
                Kv::ArrU32(vec![11, 11, 10, 0]),
            ),
            ("qwen4exp.rope.freq_base", Kv::F32(10_000_000.0)),
            ("qwen4exp.attention.layer_norm_rms_epsilon", Kv::F32(1e-6)),
            ("qwen4exp.hyper_connection.count", Kv::U32(hc as u32)),
            ("qwen4exp.hyper_connection.low_rank", Kv::U32(hc_lr as u32)),
            (
                "qwen4exp.attention.recurrent_layers",
                Kv::ArrBool(vec![true, true, true, false, false]),
            ),
            (
                "qwen4exp.attention.indexer.head_count",
                Kv::U32(idx_h as u32),
            ),
            (
                "qwen4exp.attention.indexer.key_length",
                Kv::U32(idx_d as u32),
            ),
            ("qwen4exp.attention.indexer.top_k", Kv::U32(idx_topk as u32)),
            (
                "qwen4exp.attention.compress_ratios",
                Kv::ArrU32(vec![0, 0, 0, kpool as u32, kpool as u32]),
            ),
            ("qwen4exp.ssm.conv_kernel", Kv::U32(conv_k as u32)),
            ("qwen4exp.ssm.state_size", Kv::U32(ssm_d as u32)),
            ("qwen4exp.ssm.group_count", Kv::U32(nk as u32)),
            ("qwen4exp.ssm.time_step_rank", Kv::U32(nv as u32)),
            ("qwen4exp.ssm.inner_size", Kv::U32((nv * ssm_d) as u32)),
            ("qwen4exp.expert_count", Kv::U32(n_exp as u32)),
            ("qwen4exp.expert_used_count", Kv::U32(k_used as u32)),
            (
                "qwen4exp.expert_feed_forward_length",
                Kv::U32(exp_ffn as u32),
            ),
            (
                "qwen4exp.expert_shared_feed_forward_length",
                Kv::U32(sh_ffn as u32),
            ),
            ("qwen4exp.expert_weights_scale", Kv::F32(1.75)),
            ("qwen4exp.ple.layers", Kv::ArrU32(vec![1])),
            ("qwen4exp.ple.ngram_size", Kv::U32(ple_ngram as u32)),
            ("qwen4exp.ple.heads_per_ngram", Kv::U32(ple_hpn as u32)),
            ("qwen4exp.ple.conv_kernel", Kv::U32(ple_ck as u32)),
            ("qwen4exp.ple.eos_token_id", Kv::U32(2)),
            ("qwen4exp.ple.image_token_id", Kv::U32(3)),
            (
                "qwen4exp.embedding_length_per_layer_input",
                Kv::U32(ple_dim as u32),
            ),
            (
                "qwen4exp.ple.layer_multipliers",
                Kv::ArrU64(vec![
                    23_703_573_157_769,
                    20_109_073_645_365,
                    8_052_911_324_071,
                ]),
            ),
            (
                "qwen4exp.ple.head_offsets",
                Kv::ArrU64(ple_offsets.to_vec()),
            ),
            (
                "qwen4exp.ple.head_vocab_sizes",
                Kv::ArrU64(ple_vocabs.to_vec()),
            ),
            (
                "prism.hadamard.block_size",
                Kv::U32(hadamard_block_size as u32),
            ),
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
            &[
                (
                    "per_layer_token_embd.weight".into(),
                    vec![ple_dim as u64, ple_rows as u64],
                    0,
                    SynthBuilder::f32_bytes(&ple_vals),
                ),
                (
                    "per_layer_token_embd.scale".into(),
                    vec![1],
                    0,
                    SynthBuilder::f32_bytes(&[0.85_f32]),
                ),
            ],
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

    #[test]
    fn synthetic_split_gguf_config_fingerprint_ple_and_cpu_ref() {
        let tmp_dir =
            std::env::temp_dir().join(format!("slipstone-qwen4-cpu-synth-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        let (shard0, overlay) = emit_rust_synthetic_qwen4_fixture(&tmp_dir, 1024);

        let split = SplitGguf::open(&shard0).unwrap();
        assert_eq!(split.split_count(), 2);
        let fp1 = split.fingerprint_sha256().unwrap();
        let fp2 = split.fingerprint_sha256().unwrap();
        assert_eq!(fp1, fp2, "split GGUF fingerprint must be deterministic");
        assert_ne!(fp1, [0_u8; 32]);

        let cfg = Qwen4Config::from_split_gguf(&split).unwrap();
        assert_eq!(cfg.trunk_layers, 4);
        assert_eq!(cfg.mtp_layers, 1);
        assert!((cfg.expert_weights_scale - 1.75).abs() < 1e-6);

        let ref_model = reference::Qwen4RefModel::from_split_gguf(&shard0, Some(&overlay)).unwrap();
        assert!(ref_model.mtp.is_some());
        let mut st = reference::Qwen4RefState::new(&ref_model.cfg);
        let mut last_h = Vec::new();
        let mut last_logits = Vec::new();
        for tid in [7_u32, 26, 45, 64, 83, 102] {
            let (lg, h) = ref_model.step(&mut st, tid).unwrap();
            assert!(lg.iter().all(|v| v.is_finite()));
            last_logits = lg;
            last_h = h;
        }
        // MTP position validation: starting at pos=1 on empty cache must fail closed,
        // and repeating pos=0 must overwrite slot 0 without reading stale KV.
        assert!(
            ref_model.step_mtp(&mut st, 11, 1, &last_h).is_err(),
            "step_mtp skipping ahead to pos=1 on empty MTP cache must fail closed"
        );
        let (m1, h1) = ref_model.step_mtp(&mut st, 11, 0, &last_h).unwrap();
        let (m2, _) = ref_model.step_mtp(&mut st, 22, 1, &h1).unwrap();
        let (m1_repeat, _) = ref_model.step_mtp(&mut st, 11, 0, &last_h).unwrap();
        assert_eq!(
            m1, m1_repeat,
            "repeating mtp_pos=0 must overwrite slot 0 without stale KV"
        );
        assert!(m1.iter().all(|v| v.is_finite()));
        assert!(m2.iter().all(|v| v.is_finite()));
        assert_eq!(last_logits.len(), cfg.vocab_size);
        let _ = std::fs::remove_dir_all(&tmp_dir);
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

        let tmp_dir =
            std::env::temp_dir().join(format!("slipstone-qwen4-synth-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        let (shard0, overlay) = emit_rust_synthetic_qwen4_fixture(&tmp_dir, 1024);

        // 1) Base TQ1_0 + explicit-post Hadamard + PLE (scale=0.85) + Overlay + split ssm_beta/alpha
        //    + expert_weights_scale=1.75 + QSA sparse top-k with non-empty tail (23 = 5*4 + 3 tokens!)
        let mut ref_model =
            reference::Qwen4RefModel::from_split_gguf(&shard0, Some(&overlay)).unwrap();
        let mut ref_state = reference::Qwen4RefState::new(&ref_model.cfg);
        let mut gpu =
            cuda::Qwen4CudaEngine::load_for_serve(&ctx, &shard0, 64, Some(&overlay), true).unwrap();
        assert!(gpu.has_mtp());
        assert!(gpu.model_fingerprint().is_some());

        let tokens: Vec<u32> = (0..23).map(|i| ((i * 19 + 7) % 120) as u32).collect();
        let mut max_diff = 0.0_f32;
        let mut last_ref_h = Vec::new();
        for (step, &tid) in tokens.iter().enumerate() {
            let (ref_logits, h_nextn) = ref_model.step(&mut ref_state, tid).unwrap();
            let (gpu_arg, gpu_logits_opt) = gpu.step_token(tid, true).unwrap();
            let gpu_logits = gpu_logits_opt.unwrap();
            assert!(
                ref_logits.iter().all(|v| v.is_finite())
                    && gpu_logits.iter().all(|v| v.is_finite()),
                "step {step}: non-finite logits detected"
            );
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
            last_ref_h = h_nextn;
        }
        eprintln!(
            "Synthetic 4L TQ1_0+Hadamard+PLE+Overlay+QSA-sparse(tail) CUDA 23-tok max_diff={max_diff:.6}"
        );

        // 2) Chained 2-step blk.4 MTP full-logits parity + OOB token rejection + reset() reproducibility.
        assert!(
            gpu.mtp_draft_step(9999, 0).is_err(),
            "OOB MTP token must fail closed"
        );
        let (ref_m1, ref_next_h1) = ref_model
            .step_mtp(&mut ref_state, 15, 0, &last_ref_h)
            .unwrap();
        let (gpu_m1_arg, gpu_m1) = gpu.mtp_draft_step_with_logits(15, 0).unwrap();
        let (ref_m2, _) = ref_model
            .step_mtp(&mut ref_state, 33, 1, &ref_next_h1)
            .unwrap();
        let (gpu_m2_arg, gpu_m2) = gpu.mtp_draft_step_with_logits(33, 1).unwrap();
        for (k, (rl, gl, ga)) in [
            (1, (&ref_m1, &gpu_m1, gpu_m1_arg)),
            (2, (&ref_m2, &gpu_m2, gpu_m2_arg)),
        ] {
            assert!(rl.iter().all(|v| v.is_finite()) && gl.iter().all(|v| v.is_finite()));
            let d = rl
                .iter()
                .zip(gl.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            let ra = rl
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as u32;
            assert!(d < 2e-3, "CUDA MTP step {k} max_diff={d}");
            assert_eq!(ga, ra, "CUDA MTP step {k} argmax mismatch");
        }
        eprintln!("Synthetic chained 2-step blk.4 MTP CUDA parity PASS");

        // Verify reset() clears trunk & MTP caches identically.
        gpu.reset().unwrap();
        for &tid in &tokens {
            let _ = gpu.step_token(tid, false).unwrap();
        }
        let (_, gpu_m1_repeat) = gpu.mtp_draft_step_with_logits(15, 0).unwrap();
        assert_eq!(
            gpu_m1, gpu_m1_repeat,
            "CUDA reset() must reproduce identical MTP logits"
        );

        // 3) Negative LoRA bounds & finiteness checks + hot-swap rank-4 QSA LoRA (Q/K/V/O) parity.
        let cfg = ref_model.cfg.clone();
        let hidden = cfg.hidden_size;
        let q_out = cfg.attn_heads * 2 * cfg.attn_head_dim;
        let kv_out = cfg.attn_kv_heads * cfg.attn_head_dim;
        let o_in = cfg.attn_heads * cfg.attn_head_dim;
        let rank = 4_usize;
        let scale = 0.5_f32;
        assert!(
            gpu.set_qsa_lora(&ctx, 3, "q", rank, scale, &[0.0_f32; 8], &[0.0_f32; 8])
                .is_err()
        );
        assert!(
            gpu.set_qsa_lora(
                &ctx,
                3,
                "q",
                rank,
                f32::NAN,
                &vec![0.0_f32; rank * hidden],
                &vec![0.0_f32; q_out * rank]
            )
            .is_err()
        );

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
        gpu.set_qsa_lora(&ctx, 3, "q", rank, scale, &qa, &qb)
            .unwrap();
        gpu.set_qsa_lora(&ctx, 3, "k", rank, scale, &ka, &kb)
            .unwrap();
        gpu.set_qsa_lora(&ctx, 3, "v", rank, scale, &va, &vb)
            .unwrap();
        gpu.set_qsa_lora(&ctx, 3, "o", rank, scale, &oa, &ob)
            .unwrap();

        ref_model.qsa_lora[0] = reference::RefQsaLora {
            q: Some(reference::RefLoraPair {
                rank,
                scale,
                a: qa,
                b: qb,
            }),
            k: Some(reference::RefLoraPair {
                rank,
                scale,
                a: ka,
                b: kb,
            }),
            v: Some(reference::RefLoraPair {
                rank,
                scale,
                a: va,
                b: vb,
            }),
            o: Some(reference::RefLoraPair {
                rank,
                scale,
                a: oa,
                b: ob,
            }),
        };
        let mut lora_state = reference::Qwen4RefState::new(&ref_model.cfg);
        let mut max_lora_diff = 0.0_f32;
        for &tid in &tokens[..6] {
            let (rl, _) = ref_model.step(&mut lora_state, tid).unwrap();
            let (_, gl) = gpu.step_token(tid, true).unwrap();
            let gl = gl.unwrap();
            assert!(rl.iter().all(|v| v.is_finite()) && gl.iter().all(|v| v.is_finite()));
            let d = rl
                .iter()
                .zip(gl.iter())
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
        gpu.clear_lora();
        let _ = std::fs::remove_dir_all(&tmp_dir);

        // 4) Verify prism.hadamard.block_size = 512 across hidden = 1024 (2 blocks of 512).
        let tmp_dir_512 =
            std::env::temp_dir().join(format!("slipstone-qwen4-synth512-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir_512);
        let (shard0_512, overlay_512) = emit_rust_synthetic_qwen4_fixture(&tmp_dir_512, 512);
        let ref512 =
            reference::Qwen4RefModel::from_split_gguf(&shard0_512, Some(&overlay_512)).unwrap();
        let mut st512 = reference::Qwen4RefState::new(&ref512.cfg);
        let mut gpu512 =
            cuda::Qwen4CudaEngine::load(&ctx, &shard0_512, 32, Some(&overlay_512)).unwrap();
        let mut max512 = 0.0_f32;
        for &tid in &tokens[..4] {
            let (rl, _) = ref512.step(&mut st512, tid).unwrap();
            let (_, gl) = gpu512.step_token(tid, true).unwrap();
            let gl = gl.unwrap();
            assert!(rl.iter().all(|v| v.is_finite()) && gl.iter().all(|v| v.is_finite()));
            let d = rl
                .iter()
                .zip(gl.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            max512 = max512.max(d);
        }
        assert!(max512 < 2e-3, "CUDA 512-wide Hadamard max_diff={max512}");
        eprintln!("Synthetic 512-wide Hadamard CUDA 4-tok max_diff={max512:.6}");
        let _ = std::fs::remove_dir_all(&tmp_dir_512);
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn synthetic_tq1_hadamard_engram_lora_metal_matches_cpu_ref() {
        let Ok(dev) = crate::ffi::metal::Device::open() else {
            return;
        };
        let tmp_dir =
            std::env::temp_dir().join(format!("slipstone-qwen4-metal-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        let (shard0, overlay) = emit_rust_synthetic_qwen4_fixture(&tmp_dir, 1024);

        let mut ref_model =
            reference::Qwen4RefModel::from_split_gguf(&shard0, Some(&overlay)).unwrap();
        let mut ref_state = reference::Qwen4RefState::new(&ref_model.cfg);
        let mut gpu =
            metal::Qwen4MetalEngine::load_for_serve(dev, &shard0, 64, Some(&overlay), true)
                .unwrap();
        assert!(gpu.has_mtp());
        assert!(gpu.model_fingerprint().is_some());

        let tokens: Vec<u32> = (0..23).map(|i| ((i * 19 + 7) % 120) as u32).collect();
        let mut max_diff = 0.0_f32;
        let mut last_ref_h = Vec::new();
        for (step, &tid) in tokens.iter().enumerate() {
            let (ref_logits, h_nextn) = ref_model.step(&mut ref_state, tid).unwrap();
            let (gpu_arg, gpu_logits_opt) = gpu.step_token(tid, true).unwrap();
            let gpu_logits = gpu_logits_opt.unwrap();
            assert!(
                ref_logits.iter().all(|v| v.is_finite())
                    && gpu_logits.iter().all(|v| v.is_finite()),
                "step {step}: non-finite Metal logits detected"
            );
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
            last_ref_h = h_nextn;
        }
        eprintln!(
            "Synthetic 4L TQ1_0+Hadamard+PLE+Overlay+QSA-sparse(tail) Metal 4 23-tok max_diff={max_diff:.6}"
        );

        // Chained 2-step blk.4 MTP full-logits parity + OOB rejection + reset() reproducibility.
        assert!(
            gpu.mtp_draft_step(9999, 0).is_err(),
            "OOB MTP token must fail closed"
        );
        let (ref_m1, ref_next_h1) = ref_model
            .step_mtp(&mut ref_state, 15, 0, &last_ref_h)
            .unwrap();
        let (gpu_m1_arg, gpu_m1) = gpu.mtp_draft_step_with_logits(15, 0).unwrap();
        let (ref_m2, _) = ref_model
            .step_mtp(&mut ref_state, 33, 1, &ref_next_h1)
            .unwrap();
        let (gpu_m2_arg, gpu_m2) = gpu.mtp_draft_step_with_logits(33, 1).unwrap();
        for (k, (rl, gl, ga)) in [
            (1, (&ref_m1, &gpu_m1, gpu_m1_arg)),
            (2, (&ref_m2, &gpu_m2, gpu_m2_arg)),
        ] {
            assert!(rl.iter().all(|v| v.is_finite()) && gl.iter().all(|v| v.is_finite()));
            let d = rl
                .iter()
                .zip(gl.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            let ra = rl
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as u32;
            assert!(d < 2e-3, "Metal 4 MTP step {k} max_diff={d}");
            assert_eq!(ga, ra, "Metal 4 MTP step {k} argmax mismatch");
        }
        eprintln!("Synthetic chained 2-step blk.4 MTP Metal 4 parity PASS");

        gpu.reset().unwrap();
        for &tid in &tokens {
            let _ = gpu.step_token(tid, false).unwrap();
        }
        let (_, gpu_m1_repeat) = gpu.mtp_draft_step_with_logits(15, 0).unwrap();
        assert_eq!(
            gpu_m1, gpu_m1_repeat,
            "Metal 4 reset() must reproduce identical MTP logits"
        );

        // Negative LoRA bounds & finiteness checks + hot-swap rank-4 QSA LoRA on Metal 4.
        let cfg = ref_model.cfg.clone();
        let hidden = cfg.hidden_size;
        let q_out = cfg.attn_heads * 2 * cfg.attn_head_dim;
        let kv_out = cfg.attn_kv_heads * cfg.attn_head_dim;
        let o_in = cfg.attn_heads * cfg.attn_head_dim;
        let rank = 4_usize;
        let scale = 0.5_f32;
        assert!(
            gpu.set_qsa_lora(3, "q", rank, scale, &[0.0_f32; 8], &[0.0_f32; 8])
                .is_err()
        );
        assert!(
            gpu.set_qsa_lora(
                3,
                "q",
                rank,
                f32::NAN,
                &vec![0.0_f32; rank * hidden],
                &vec![0.0_f32; q_out * rank]
            )
            .is_err()
        );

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
            q: Some(reference::RefLoraPair {
                rank,
                scale,
                a: qa,
                b: qb,
            }),
            k: Some(reference::RefLoraPair {
                rank,
                scale,
                a: ka,
                b: kb,
            }),
            v: Some(reference::RefLoraPair {
                rank,
                scale,
                a: va,
                b: vb,
            }),
            o: Some(reference::RefLoraPair {
                rank,
                scale,
                a: oa,
                b: ob,
            }),
        };
        let mut lora_state = reference::Qwen4RefState::new(&ref_model.cfg);
        let mut max_lora_diff = 0.0_f32;
        for &tid in &tokens[..6] {
            let (rl, _) = ref_model.step(&mut lora_state, tid).unwrap();
            let (_, gl) = gpu.step_token(tid, true).unwrap();
            let gl = gl.unwrap();
            assert!(rl.iter().all(|v| v.is_finite()) && gl.iter().all(|v| v.is_finite()));
            let d = rl
                .iter()
                .zip(gl.iter())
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
        gpu.clear_lora();
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn synthetic_v013_batch_prefill_mtp_spec_and_snapshots_cuda() {
        let Ok(cuda_lib) = crate::ffi::cuda::Cuda::load() else {
            return;
        };
        let Ok(dev) = cuda_lib.device(0) else {
            return;
        };
        let ctx = dev.context().unwrap();

        let tmp_dir =
            std::env::temp_dir().join(format!("slipstone-qwen4-v013-cuda-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        let (shard0, overlay) = emit_rust_synthetic_qwen4_fixture(&tmp_dir, 1024);

        let ref_model = reference::Qwen4RefModel::from_split_gguf(&shard0, Some(&overlay)).unwrap();
        let mut gpu =
            cuda::Qwen4CudaEngine::load_with_opts(&ctx, &shard0, 128, Some(&overlay), true)
                .unwrap();

        // 1) Sequential `B = 1` baseline over 23 prompt tokens + 12 greedy decode tokens.
        let prompt: Vec<u32> = (0..23).map(|i| ((i * 19 + 7) % 120) as u32).collect();
        let mut ref_state = reference::Qwen4RefState::new(&ref_model.cfg);
        let mut ref_last_logits = Vec::new();
        for &tid in &prompt {
            let (rl, _) = ref_model.step(&mut ref_state, tid).unwrap();
            ref_last_logits = rl;
        }
        let mut seq_first_arg = 0_u32;
        let mut seq_first_logits = Vec::new();
        for (i, &tid) in prompt.iter().enumerate() {
            let is_last = i + 1 == prompt.len();
            let (arg, lg) = gpu.step_token(tid, is_last).unwrap();
            if is_last {
                seq_first_arg = arg;
                seq_first_logits = lg.unwrap();
            }
        }
        let mut seq_gen = vec![seq_first_arg];
        let mut cur = seq_first_arg;
        for _ in 0..11 {
            let (nxt, _) = gpu.step_token(cur, false).unwrap();
            seq_gen.push(nxt);
            cur = nxt;
        }

        // 2) Batched prefill (`B = 8` chunks: 8 + 8 + 7) with MTP KV priming:
        //    must match sequential `B = 1` AND `f64` CPU oracle!
        gpu.reset().unwrap();
        let (batch_arg, batch_lg) = gpu.prefill_tokens(&prompt, true, true).unwrap();
        let batch_lg = batch_lg.unwrap();
        let diff_vs_seq = seq_first_logits
            .iter()
            .zip(batch_lg.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let diff_vs_ref = ref_last_logits
            .iter()
            .zip(batch_lg.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert_eq!(batch_arg, seq_first_arg, "batched prefill argmax mismatch");
        assert!(
            batch_lg
                .iter()
                .zip(seq_first_logits.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "batched prefill vs B=1 CUDA must be bit-identical (max_diff={diff_vs_seq})"
        );
        assert!(
            diff_vs_ref < 2e-3,
            "batched prefill vs CPU oracle max_diff={diff_vs_ref}"
        );

        // 3) Export snapshot right after primed prefill (pos = 23, mtp_pos = 22).
        let snap = gpu.export_state_snapshot().unwrap();
        assert_eq!(snap.pos, 23);
        assert_eq!(snap.mtp.as_ref().unwrap().mtp_pos, 22);
        assert!(snap.approx_bytes() > 0);

        // 4) Lossless native `blk.4` MTP speculative greedy decode (`draft_len = 3`):
        //    must produce the EXACT same 12-token greedy sequence as standalone `step_token`!
        let mut spec_gen = vec![batch_arg];
        let mut cur_s = batch_arg;
        let mut total_drafted = 0_usize;
        let mut total_accepted = 0_usize;
        while spec_gen.len() < seq_gen.len() {
            let rem = seq_gen.len() - spec_gen.len();
            let d = 3_usize.min(rem.saturating_sub(1)).max(1);
            let (chunk, drafted, accepted) = gpu.step_speculative_greedy(cur_s, d, &[]).unwrap();
            total_drafted += drafted;
            total_accepted += accepted;
            for &t in &chunk {
                if spec_gen.len() < seq_gen.len() {
                    spec_gen.push(t);
                }
            }
            cur_s = *chunk.last().unwrap();
        }
        assert!(total_drafted > 0, "expected speculative drafts to execute");
        assert_eq!(
            spec_gen, seq_gen,
            "MTP speculative greedy decode must match B=1 token-for-token"
        );
        eprintln!(
            "Synthetic CUDA v0.13 batched prefill (diff={diff_vs_seq:.6}) + MTP spec 12/12 EXACT (accepted={total_accepted}/{total_drafted})"
        );

        // 5) Snapshot fail-closed validation + exact restore, dirty-MTP guard, & continuation.
        let mut bad_snap = snap.clone();
        bad_snap.pos = 999;
        assert!(gpu.import_state_snapshot(&bad_snap).is_err());
        let mut bad_tok = snap.clone();
        bad_tok.tokens_hist[0] = 99_999;
        assert!(gpu.import_state_snapshot(&bad_tok).is_err());
        let mut bad_kv = snap.clone();
        bad_kv.qsa_k_cache[0].pop();
        assert!(gpu.import_state_snapshot(&bad_kv).is_err());
        let mut bad_nan = snap.clone();
        bad_nan.gdn_state[0][0] = f32::NAN;
        assert!(gpu.import_state_snapshot(&bad_nan).is_err());
        let mut bad_mpos = snap.clone();
        bad_mpos.mtp.as_mut().unwrap().mtp_pos = bad_mpos.pos;
        assert!(gpu.import_state_snapshot(&bad_mpos).is_err());

        gpu.reset().unwrap();
        gpu.import_state_snapshot(&snap).unwrap();
        assert_eq!(gpu.pos(), 23);
        let roundtrip = gpu.export_state_snapshot().unwrap();
        assert_eq!(
            roundtrip, snap,
            "restored CUDA snapshot must round-trip bit-identically"
        );

        // Uncommitted direct public `mtp_draft_step` marks MTP dirty and fails closed on export.
        let _ = gpu.mtp_draft_step(batch_arg, 22).unwrap();
        assert!(
            gpu.export_state_snapshot().is_err(),
            "export_state_snapshot must reject uncommitted public mtp_draft_step state"
        );
        gpu.reset().unwrap();
        gpu.import_state_snapshot(&snap).unwrap();

        let mut restored_gen = vec![batch_arg];
        let mut cur_r = batch_arg;
        while restored_gen.len() < seq_gen.len() {
            let (chunk, _, _) = gpu.step_speculative_greedy(cur_r, 3, &[]).unwrap();
            for &t in &chunk {
                if restored_gen.len() < seq_gen.len() {
                    restored_gen.push(t);
                }
            }
            cur_r = *chunk.last().unwrap();
        }
        assert_eq!(
            restored_gen, seq_gen,
            "restored snapshot + MTP spec must reproduce identical sequence"
        );
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    fn synthetic_v013_batch_prefill_mtp_spec_and_snapshots_metal() {
        let Ok(dev) = crate::ffi::metal::Device::open() else {
            assert!(
                std::env::var_os("SLIPSTONE_REQUIRE_METAL").is_none(),
                "SLIPSTONE_REQUIRE_METAL is set but Metal device open failed"
            );
            return;
        };

        // 0) Direct bit-exact (`to_bits()`) Metal quantized B=1 GEMV vs B=2,5,8 GEMM check
        //    across Q4_K, Q5_K, Q6_K, Q8_0 including adversarial x=1+2^-23, q=3, min=3.
        metal::verify_metal_exact_quant_batch_parity(&dev).unwrap();

        let tmp_dir =
            std::env::temp_dir().join(format!("slipstone-qwen4-v013-metal-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        let (shard0, overlay) = emit_rust_synthetic_qwen4_fixture(&tmp_dir, 1024);

        let ref_model = reference::Qwen4RefModel::from_split_gguf(&shard0, Some(&overlay)).unwrap();
        let mut gpu =
            metal::Qwen4MetalEngine::load_with_opts(dev, &shard0, 128, Some(&overlay), true)
                .unwrap();

        let prompt: Vec<u32> = (0..23).map(|i| ((i * 19 + 7) % 120) as u32).collect();
        let mut ref_state = reference::Qwen4RefState::new(&ref_model.cfg);
        let mut ref_last_logits = Vec::new();
        for &tid in &prompt {
            let (rl, _) = ref_model.step(&mut ref_state, tid).unwrap();
            ref_last_logits = rl;
        }
        let mut seq_first_arg = 0_u32;
        let mut seq_first_logits = Vec::new();
        for (i, &tid) in prompt.iter().enumerate() {
            let is_last = i + 1 == prompt.len();
            let (arg, lg) = gpu.step_token(tid, is_last).unwrap();
            if is_last {
                seq_first_arg = arg;
                seq_first_logits = lg.unwrap();
            }
        }
        let mut seq_gen = vec![seq_first_arg];
        let mut cur = seq_first_arg;
        for _ in 0..11 {
            let (nxt, _) = gpu.step_token(cur, false).unwrap();
            seq_gen.push(nxt);
            cur = nxt;
        }

        gpu.reset().unwrap();
        let (batch_arg, batch_lg) = gpu.prefill_tokens(&prompt, true, true).unwrap();
        let batch_lg = batch_lg.unwrap();
        let diff_vs_seq = seq_first_logits
            .iter()
            .zip(batch_lg.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let diff_vs_ref = ref_last_logits
            .iter()
            .zip(batch_lg.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert_eq!(
            batch_arg, seq_first_arg,
            "Metal batched prefill argmax mismatch"
        );
        assert!(
            batch_lg
                .iter()
                .zip(seq_first_logits.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "Metal batched prefill vs B=1 must be bit-identical (max_diff={diff_vs_seq})"
        );
        assert!(
            diff_vs_ref < 2e-3,
            "Metal batched prefill vs CPU oracle max_diff={diff_vs_ref}"
        );

        let snap = gpu.export_state_snapshot().unwrap();
        assert_eq!(snap.pos, 23);
        assert_eq!(snap.mtp.as_ref().unwrap().mtp_pos, 22);

        let mut spec_gen = vec![batch_arg];
        let mut cur_s = batch_arg;
        let mut total_drafted = 0_usize;
        let mut total_accepted = 0_usize;
        while spec_gen.len() < seq_gen.len() {
            let rem = seq_gen.len() - spec_gen.len();
            let d = 3_usize.min(rem.saturating_sub(1)).max(1);
            let (chunk, drafted, accepted) = gpu.step_speculative_greedy(cur_s, d, &[]).unwrap();
            total_drafted += drafted;
            total_accepted += accepted;
            for &t in &chunk {
                if spec_gen.len() < seq_gen.len() {
                    spec_gen.push(t);
                }
            }
            cur_s = *chunk.last().unwrap();
        }
        assert!(total_drafted > 0);
        assert_eq!(
            spec_gen, seq_gen,
            "Metal 4 MTP speculative greedy decode must match B=1 token-for-token"
        );
        eprintln!(
            "Synthetic Metal 4 v0.13 batched prefill (diff={diff_vs_seq:.6}) + MTP spec 12/12 EXACT (accepted={total_accepted}/{total_drafted})"
        );

        let mut bad_snap = snap.clone();
        bad_snap.pos = 999;
        assert!(gpu.import_state_snapshot(&bad_snap).is_err());
        let mut bad_nan = snap.clone();
        bad_nan.gdn_state[0][0] = f32::NAN;
        assert!(gpu.import_state_snapshot(&bad_nan).is_err());
        let mut bad_mpos = snap.clone();
        bad_mpos.mtp.as_mut().unwrap().mtp_pos = bad_mpos.pos;
        assert!(gpu.import_state_snapshot(&bad_mpos).is_err());

        gpu.reset().unwrap();
        gpu.import_state_snapshot(&snap).unwrap();
        let roundtrip = gpu.export_state_snapshot().unwrap();
        assert_eq!(
            roundtrip, snap,
            "restored Metal 4 snapshot must round-trip bit-identically"
        );
        let _ = gpu.mtp_draft_step(batch_arg, 22).unwrap();
        assert!(
            gpu.export_state_snapshot().is_err(),
            "Metal 4 export_state_snapshot must reject uncommitted public mtp_draft_step state"
        );
        gpu.reset().unwrap();
        gpu.import_state_snapshot(&snap).unwrap();
        let mut restored_gen = vec![batch_arg];
        let mut cur_r = batch_arg;
        while restored_gen.len() < seq_gen.len() {
            let (chunk, _, _) = gpu.step_speculative_greedy(cur_r, 3, &[]).unwrap();
            for &t in &chunk {
                if restored_gen.len() < seq_gen.len() {
                    restored_gen.push(t);
                }
            }
            cur_r = *chunk.last().unwrap();
        }
        assert_eq!(
            restored_gen, seq_gen,
            "Metal 4 restored snapshot + MTP spec must reproduce identical sequence"
        );
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires SLIPSTONE_TEST_QWEN4_GGUF and CUDA GPU for live v0.13.0 MTP & prefix parity"]
    fn live_cuda_qwen4_35b_v013_mtp_spec_and_prefix_parity() {
        let Some(p) = std::env::var_os("SLIPSTONE_TEST_QWEN4_GGUF") else {
            return;
        };
        let path = std::path::PathBuf::from(p);
        let cuda_lib = crate::ffi::cuda::Cuda::load().unwrap();
        let dev = cuda_lib.device(0).unwrap();
        let ctx = dev.context().unwrap();

        let tok = BonsaiTokenizer::from_gguf(&path).unwrap();
        let segs = serve::render_qwen4_single_turn_segments(
            "Write a concise, idiomatic pure-safe Rust function that computes an iterative binary search over a sorted slice.",
            "off",
        );
        let prompt_ids = tok.encode_segments(&segs);
        let mut eng = cuda::Qwen4CudaEngine::load_with_opts(&ctx, &path, 2048, None, true).unwrap();

        // 1) Baseline sequential B=1 prefill + 64 greedy decode tokens.
        let mut seq_first = 0_u32;
        let mut seq_lg = Vec::new();
        for (i, &tid) in prompt_ids.iter().enumerate() {
            let is_last = i + 1 == prompt_ids.len();
            let (arg, lg) = eng.step_token(tid, is_last).unwrap();
            if is_last {
                seq_first = arg;
                seq_lg = lg.unwrap();
            }
        }
        let mut seq_out = vec![seq_first];
        let mut cur = seq_first;
        while seq_out.len() < 64 {
            let (nxt, _) = eng.step_token(cur, false).unwrap();
            seq_out.push(nxt);
            cur = nxt;
        }

        // 2) Batched prefill (B=8) + native blk.40 MTP speculative decode (draft_len=3).
        eng.reset().unwrap();
        let t_pre = std::time::Instant::now();
        let (batch_first, batch_lg) = eng.prefill_tokens(&prompt_ids, true, true).unwrap();
        let pre_s = t_pre.elapsed().as_secs_f64();
        let batch_lg = batch_lg.unwrap();
        let max_diff = seq_lg
            .iter()
            .zip(batch_lg.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert_eq!(
            batch_first, seq_first,
            "live batched prefill argmax mismatch"
        );
        assert!(
            batch_lg
                .iter()
                .zip(seq_lg.iter())
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "live batched prefill vs B=1 must be bit-identical (max_diff={max_diff})"
        );

        let snap = eng.export_state_snapshot().unwrap();
        let t_dec = std::time::Instant::now();
        let mut spec_out = vec![batch_first];
        let mut cur_s = batch_first;
        let mut drafted = 0_usize;
        let mut accepted = 0_usize;
        while spec_out.len() < 64 {
            let rem = 64 - spec_out.len();
            let d = 3_usize.min(rem.saturating_sub(1)).max(1);
            let (chunk, dr, ac) = eng.step_speculative_greedy(cur_s, d, &[]).unwrap();
            drafted += dr;
            accepted += ac;
            for &t in &chunk {
                if spec_out.len() < 64 {
                    spec_out.push(t);
                }
            }
            cur_s = *chunk.last().unwrap();
        }
        let dec_s = t_dec.elapsed().as_secs_f64();
        assert!(
            drafted > 0 && accepted > 0,
            "expected live MTP drafts & acceptances"
        );
        assert_eq!(
            spec_out, seq_out,
            "live 64/64 greedy MTP speculative tokens must match B=1 bit-for-bit!"
        );

        // 3) Snapshot restore + full 16-token speculative continuation.
        eng.reset().unwrap();
        eng.import_state_snapshot(&snap).unwrap();
        let mut restored_out = vec![batch_first];
        let mut cur_r = batch_first;
        while restored_out.len() < 16 {
            let (chunk_r, _, _) = eng.step_speculative_greedy(cur_r, 3, &[]).unwrap();
            for &tok_id in &chunk_r {
                if restored_out.len() < 16 {
                    restored_out.push(tok_id);
                }
            }
            cur_r = *chunk_r.last().unwrap();
        }
        assert_eq!(
            restored_out.as_slice(),
            &seq_out[..16],
            "restored snapshot must reproduce 16/16 tokens identically"
        );
        eprintln!(
            "LIVE Qwen4-35B-A3B v0.13 CUDA PASS: 64/64 bit-exact MTP parity! prefill={:.1} tok/s (diff={max_diff:.6}), decode={:.1} tok/s, accept={accepted}/{drafted} ({:.1}%)",
            prompt_ids.len() as f64 / pre_s.max(1e-6),
            64.0 / dec_s.max(1e-6),
            100.0 * (accepted as f64) / (drafted.max(1) as f64)
        );
    }
}
