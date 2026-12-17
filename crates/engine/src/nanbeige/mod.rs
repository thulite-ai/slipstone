//! Native Parameter-Free Looped Transformer (**`Nanbeige4.3-3B`** /
//! **`Thulite 3B`**) and **`DFlash2`** block-diffusion speculative drafter
//! engine on NVIDIA CUDA PTX (`sm_80`) and Apple Silicon Metal 4 MSL.
//!
//! Zero external crates, zero build scripts, safe Rust across
//! all engine, tokenizer, quant decoder, and kernel wrapper modules.
//!
//! ## Architecture
//! - **Parameter-Free Looped Transformer (`general.architecture = "nanbeige"`):**
//!   Executes `n_layers` physical Llama-family GQA decoder blocks `num_loops`
//!   times per token (`total_kv_layers = n_layers * num_loops`, e.g. `22 x 2 = 44`),
//!   allocating an independent KV cache slot `loop_idx * n_layers + layer_idx`
//!   for every logical depth. When `skip_loop_final_norm` is `false` (default),
//!   `output_norm.weight` is applied at every inter-loop boundary as well as
//!   after the final loop.
//! - **Native GGML Quantization:** Streams `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`,
//!   `F16`, `BF16`, and `F32` tensors directly from official GGUF files without
//!   repacking or host-memory bloat.
//! - **`DFlash2` Block-Diffusion Speculative Drafter (`general.architecture = "dflash"`):**
//!   Reads official `Nanbeige4.3-3B-Dflash2-*.gguf` drafters directly, taps the
//!   target's `dflash.target_layers` logical hidden states, runs 5 bidirectional
//!   dynamic-conv layers (`block_size = 8`, proposing 7 tokens in one forward
//!   pass) with a low-rank candidate selector, and verifies all 8 tokens in a
//!   single batched target pass for exact target-distribution preservation.
#![forbid(unsafe_code)]

use std::fs::File;
use std::io::{BufReader, Read as _, Seek as _, SeekFrom};
use std::path::Path;

use crate::Refusal;
use crate::inkling2::shape;
use crate::inkling2::weights::GgufFile;

pub mod config;
#[cfg(target_os = "linux")]
pub mod cuda;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod metal;
pub mod msl;
pub mod ptx_ops;
pub mod ptx_quant;
pub mod quant;
pub mod reference;
pub mod serve;
pub mod tok;

pub use config::{DFlash2GgufConfig, NanbeigeConfig, NanbeigeKvQuant, NanbeigeSamplingDefaults};
pub use quant::{
    GGML_Q4_K_BLOCK_BYTES, GGML_Q5_K_BLOCK_BYTES, GGML_Q6_K_BLOCK_BYTES, GGML_Q8_0_BLOCK_BYTES,
    GgmlQuantKind, GgmlQuantMatrix, QK_K, QK8_0,
};
pub use tok::{NanbeigeSpecialTokens, NanbeigeTokenizer};

/// Exact KV cache snapshot for warm `.slipsnap` prefix reuse across both
/// NVIDIA CUDA and Apple Silicon Metal 4 backends (tagged by [`NanbeigeKvQuant`]
/// so `f16` and `q8_0` snapshots never cross-restore).
#[derive(Clone, Debug)]
pub struct NanbeigeKvSnapshot {
    /// Number of tokens captured in this snapshot.
    pub seq_len: usize,
    /// Logical KV layers (`n_layers * num_loops`).
    pub total_layers: usize,
    /// Elements per position per layer (`n_kv_heads * head_dim`).
    pub kv_width: usize,
    /// Storage format (`F16` or `Q8_0`) of `k_bytes` and `v_bytes`.
    pub kv_quant: NanbeigeKvQuant,
    /// Packed K bytes (`total_layers * seq_len * kv_quant.row_bytes(kv_width)`).
    pub k_bytes: Vec<u8>,
    /// Packed V bytes (`total_layers * seq_len * kv_quant.row_bytes(kv_width)`).
    pub v_bytes: Vec<u8>,
}

/// One sampled `DFlash2` draft slot proposal together with the exact normalized
/// proposal distribution `Q` over its `top_k` shortlist for exact Leviathan/Chen
/// rejection sampling.
#[derive(Clone, Debug)]
pub struct DraftSlotProposal {
    /// Sampled draft token ID for this slot.
    pub token: u32,
    /// Candidate token IDs sorted descending by corrected drafter logit.
    pub cand_ids: Vec<u32>,
    /// Normalized proposal probabilities `Q(cand_ids[i])` in `f64`.
    pub probs: Vec<f64>,
}

/// Shared exact `f64` host low-rank candidate selector walk used by both CUDA
/// and Metal 4 `DFlash2` drafters (`~15 µs` for 7 slots × 16 candidates × rank 256).
///
/// # Errors
/// Returns [`Refusal::Shape`] on dimension mismatch or out-of-range anchor token.
#[allow(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    reason = "slice lengths validated up front against cfg dimensions"
)]
pub fn dflash2_selector_walk_host(
    cfg: &DFlash2GgufConfig,
    anchor_token: u32,
    unary_vals: &[f32],
    cand_ids: &[u32],
    gates: &[f32],
    pred_mat: &GgmlQuantMatrix,
    succ_mat: &GgmlQuantMatrix,
) -> Result<Vec<u32>, Refusal> {
    let n_slots = cfg
        .block_size
        .checked_sub(1)
        .filter(|&n| n > 0)
        .ok_or_else(|| shape("dflash2 selector", "block_size must be >= 2"))?;
    let top_k = cfg.selector_top_k;
    let rank = cfg.selector_rank;
    let vocab = pred_mat.rows;
    if succ_mat.rows != vocab || pred_mat.cols != rank || succ_mat.cols != rank {
        return Err(shape(
            "dflash2 selector",
            "selector codebook shape mismatch",
        ));
    }
    let want_cands = n_slots.checked_mul(top_k).ok_or(Refusal::Size)?;
    let want_gates = n_slots.checked_mul(rank).ok_or(Refusal::Size)?;
    if unary_vals.len() < want_cands || cand_ids.len() < want_cands || gates.len() < want_gates {
        return Err(shape("dflash2 selector", "selector input slice too short"));
    }

    let mut pred_row = vec![0.0_f32; rank];
    let mut succ_row = vec![0.0_f32; rank];
    let mut prev = anchor_token;
    let mut draft = Vec::with_capacity(n_slots);

    for slot in 0..n_slots {
        let g = &gates[slot * rank..(slot + 1) * rank];
        if (prev as usize) >= vocab {
            return Err(shape(
                "dflash2 selector",
                format!("prev token {prev} >= vocab {vocab}"),
            ));
        }
        pred_mat.dequant_row_into(prev as usize, &mut pred_row)?;

        let mut best_score = f64::NEG_INFINITY;
        let mut best_id = 0_u32;
        let mut found = false;
        for c in 0..top_k {
            let cid = cand_ids[slot * top_k + c];
            if (cid as usize) >= vocab {
                continue;
            }
            let mut u = f64::from(unary_vals[slot * top_k + c]);
            if !u.is_finite() {
                continue;
            }
            if cfg.logit_scale != 0.0 {
                u *= f64::from(cfg.logit_scale);
            }
            if cfg.final_logit_softcapping > 0.0 && !cfg.softcap_after_correction {
                let cap = f64::from(cfg.final_logit_softcapping);
                u = cap * (u / cap).tanh();
            }
            succ_mat.dequant_row_into(cid as usize, &mut succ_row)?;
            let mut dot = 0.0_f64;
            for d in 0..rank {
                dot += f64::from(pred_row[d]) * f64::from(g[d]) * f64::from(succ_row[d]);
            }
            let mut score = u + dot;
            if cfg.final_logit_softcapping > 0.0 && cfg.softcap_after_correction {
                let cap = f64::from(cfg.final_logit_softcapping);
                score = cap * (score / cap).tanh();
            }
            if score.is_finite()
                && (!found
                    || score > best_score
                    || (score.to_bits() == best_score.to_bits() && cid < best_id))
            {
                best_score = score;
                best_id = cid;
                found = true;
            }
        }
        draft.push(best_id);
        prev = best_id;
    }
    Ok(draft)
}

/// Shared exact `f64` host low-rank candidate selector sampler used by both
/// CUDA and Metal 4 `DFlash2` drafters for lossless sampled speculative decoding
/// (`--sampled-draft`).
///
/// For each draft slot, computes exact corrected `f64` candidate scores over the
/// GPU `top_k` shortlist, builds the normalized proposal distribution `Q` under
/// `sampler`, draws a token with domain-separated `SplitMix64` (`DRAFT_SEED_MASK`),
/// and returns both the sampled token and exact `(cand_ids, probs)` for
/// Leviathan/Chen verification against the target model's full-vocabulary `P`.
///
/// # Errors
/// Returns [`Refusal::Shape`] on dimension mismatch or out-of-range anchor token.
#[allow(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "slice lengths validated up front against cfg dimensions"
)]
pub fn dflash2_selector_sample_host(
    cfg: &DFlash2GgufConfig,
    anchor_token: u32,
    unary_vals: &[f32],
    cand_ids: &[u32],
    gates: &[f32],
    pred_mat: &GgmlQuantMatrix,
    succ_mat: &GgmlQuantMatrix,
    sampler: &crate::sampling::Sampler,
    start_pos: u64,
) -> Result<Vec<DraftSlotProposal>, Refusal> {
    use crate::gdn::bonsai_sample::{DRAFT_SEED_MASK, uniform};

    let n_slots = cfg
        .block_size
        .checked_sub(1)
        .filter(|&n| n > 0)
        .ok_or_else(|| shape("dflash2 selector", "block_size must be >= 2"))?;
    let top_k = cfg.selector_top_k;
    let rank = cfg.selector_rank;
    let vocab = pred_mat.rows;
    if succ_mat.rows != vocab || pred_mat.cols != rank || succ_mat.cols != rank {
        return Err(shape(
            "dflash2 selector",
            "selector codebook shape mismatch",
        ));
    }
    let want_cands = n_slots.checked_mul(top_k).ok_or(Refusal::Size)?;
    let want_gates = n_slots.checked_mul(rank).ok_or(Refusal::Size)?;
    if unary_vals.len() < want_cands || cand_ids.len() < want_cands || gates.len() < want_gates {
        return Err(shape("dflash2 selector", "selector input slice too short"));
    }

    let mut pred_row = vec![0.0_f32; rank];
    let mut succ_row = vec![0.0_f32; rank];
    let mut prev = anchor_token;
    let mut proposals = Vec::with_capacity(n_slots);

    for slot in 0..n_slots {
        let g = &gates[slot * rank..(slot + 1) * rank];
        if (prev as usize) >= vocab {
            return Err(shape(
                "dflash2 selector",
                format!("prev token {prev} >= vocab {vocab}"),
            ));
        }
        pred_mat.dequant_row_into(prev as usize, &mut pred_row)?;

        let mut scored: Vec<(u32, f64)> = Vec::with_capacity(top_k);
        for c in 0..top_k {
            let cid = cand_ids[slot * top_k + c];
            if (cid as usize) >= vocab || scored.iter().any(|&(id, _)| id == cid) {
                continue;
            }
            let mut u = f64::from(unary_vals[slot * top_k + c]);
            if !u.is_finite() {
                continue;
            }
            if cfg.logit_scale != 0.0 {
                u *= f64::from(cfg.logit_scale);
            }
            if cfg.final_logit_softcapping > 0.0 && !cfg.softcap_after_correction {
                let cap = f64::from(cfg.final_logit_softcapping);
                u = cap * (u / cap).tanh();
            }
            succ_mat.dequant_row_into(cid as usize, &mut succ_row)?;
            let mut dot = 0.0_f64;
            for d in 0..rank {
                dot += f64::from(pred_row[d]) * f64::from(g[d]) * f64::from(succ_row[d]);
            }
            let mut score = u + dot;
            if cfg.final_logit_softcapping > 0.0 && cfg.softcap_after_correction {
                let cap = f64::from(cfg.final_logit_softcapping);
                score = cap * (score / cap).tanh();
            }
            if score.is_finite() {
                scored.push((cid, score));
            }
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let sorted_ids: Vec<u32> = scored.iter().map(|&(id, _)| id).collect();
        let sorted_vals: Vec<f64> = scored.iter().map(|&(_, s)| s).collect();
        let probs = sampler.probs_over_sorted_f64(&sorted_vals);
        let picked_tok = if sorted_ids.is_empty() || probs.is_empty() {
            0_u32
        } else if sampler.greedy() {
            sorted_ids[0]
        } else {
            let u = uniform(
                sampler.seed ^ DRAFT_SEED_MASK,
                start_pos.saturating_add(slot as u64),
            );
            let sum: f64 = probs.iter().sum();
            let aim = u * sum;
            let mut run = 0.0_f64;
            let mut idx = 0_usize;
            for (i, &p) in probs.iter().enumerate() {
                if p > 0.0 {
                    idx = i;
                }
                run += p;
                if aim < run {
                    idx = i;
                    break;
                }
            }
            sorted_ids[idx]
        };
        let keep_ids = sorted_ids.into_iter().take(probs.len()).collect();
        proposals.push(DraftSlotProposal {
            token: picked_tok,
            cand_ids: keep_ids,
            probs,
        });
        prev = picked_tok;
    }
    Ok(proposals)
}

/// File identity & size/mtime stamp captured from an open GGUF descriptor so
/// header parsing, tensor upload, and optional SHA-256 fingerprinting all stay
/// pinned to the exact same regular-file inode and fail closed on mutation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct PinnedGgufStamp {
    len: u64,
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
    mtime_sec: i64,
    mtime_nsec: i64,
}

impl PinnedGgufStamp {
    pub(crate) fn capture(file: &File) -> Result<Self, Refusal> {
        let meta = file
            .metadata()
            .map_err(|_| shape("nanbeige gguf", "file metadata failed"))?;
        if !meta.is_file() {
            return Err(shape("nanbeige gguf", "gguf path must be a regular file"));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt as _;
            Ok(Self {
                len: meta.len(),
                dev: meta.dev(),
                ino: meta.ino(),
                mtime_sec: meta.mtime(),
                mtime_nsec: meta.mtime_nsec(),
            })
        }
        #[cfg(not(unix))]
        {
            let (mtime_sec, mtime_nsec) = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map_or((0, 0), |d| {
                    (
                        i64::try_from(d.as_secs()).unwrap_or(i64::MAX),
                        i64::from(d.subsec_nanos()),
                    )
                });
            Ok(Self {
                len: meta.len(),
                mtime_sec,
                mtime_nsec,
            })
        }
    }
}

/// Open a regular GGUF file once, capture its initial [`PinnedGgufStamp`], and
/// parse the GGUF header over that exact descriptor.
#[cfg_attr(
    not(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64"))),
    allow(dead_code, reason = "used by GPU backends and unit tests")
)]
pub(crate) fn open_pinned_gguf(
    path: &Path,
) -> Result<(GgufFile<BufReader<File>>, PinnedGgufStamp), Refusal> {
    let file = File::open(path)
        .map_err(|e| shape("nanbeige gguf", format!("open {}: {e}", path.display())))?;
    let stamp = PinnedGgufStamp::capture(&file)?;
    let gguf = GgufFile::parse(BufReader::new(file)).map_err(Refusal::from)?;
    Ok((gguf, stamp))
}

/// Verify `file`'s stamp has not changed since `expected` and optionally compute
/// a deterministic parallel chunked SHA-256 fingerprint over the exact same
/// open file descriptor (matching `SLIPSNP1-GGUF-V1` chunk structure so CUDA
/// and Metal 4 emit the exact same 32-byte `X-Slipstone-Base-Digest`).
#[cfg_attr(
    not(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64"))),
    allow(dead_code, reason = "used by GPU backends and unit tests")
)]
#[allow(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    clippy::too_many_lines,
    reason = "chunk count and buffer lengths are validated from file_len"
)]
pub(crate) fn verify_and_fingerprint_pinned_gguf(
    file: &mut File,
    data_start: u64,
    expected: &PinnedGgufStamp,
    compute_digest: bool,
) -> Result<Option<[u8; 32]>, Refusal> {
    const CHUNK_BYTES: u64 = 16 * 1024 * 1024;
    const CHUNK_USIZE: usize = 16 * 1024 * 1024;

    let before = PinnedGgufStamp::capture(file)?;
    if &before != expected {
        return Err(shape(
            "nanbeige gguf",
            "gguf file changed between open and weight load",
        ));
    }
    if !compute_digest {
        return Ok(None);
    }

    let file_len = expected.len;
    file.seek(SeekFrom::Start(0))
        .map_err(|_| shape("nanbeige gguf", "seek failed during fingerprint"))?;

    let n_chunks = usize::try_from(file_len.div_ceil(CHUNK_BYTES))
        .map_err(|_| shape("nanbeige gguf", "gguf chunk count overflow"))?;
    let workers = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .clamp(1, 8)
        .min(n_chunks.max(1));

    let mut chunk_hashes = vec![[0_u8; 32]; n_chunks];
    if workers <= 1 || n_chunks <= 1 {
        let cap = CHUNK_USIZE.min(usize::try_from(file_len).unwrap_or(CHUNK_USIZE));
        let mut buf = vec![0_u8; cap];
        let mut rem = file_len;
        for slot in &mut chunk_hashes {
            let take = usize::try_from(rem.min(CHUNK_BYTES)).map_err(|_| Refusal::Size)?;
            let dst = buf.get_mut(..take).ok_or(Refusal::Size)?;
            file.read_exact(dst)
                .map_err(|_| shape("nanbeige gguf", "read failed during fingerprint"))?;
            *slot = crate::sha256::sha256(dst);
            rem = rem.saturating_sub(take as u64);
        }
        let mut extra = [0_u8; 1];
        if file
            .read(&mut extra)
            .map_err(|_| shape("nanbeige gguf", "eof check failed during fingerprint"))?
            != 0
        {
            return Err(shape("nanbeige gguf", "gguf file grew during fingerprint"));
        }
    } else {
        use std::sync::{Mutex, mpsc};

        let (tx, rx) = mpsc::sync_channel::<(usize, Vec<u8>)>(workers.saturating_add(2));
        let rx = Mutex::new(rx);
        let results = Mutex::new(chunk_hashes);
        std::thread::scope(|scope| -> Result<(), Refusal> {
            let mut handles = Vec::with_capacity(workers);
            for _ in 0..workers {
                let rx_ref = &rx;
                let res_ref = &results;
                handles.push(scope.spawn(move || {
                    loop {
                        let job = {
                            let Ok(guard) = rx_ref.lock() else {
                                break;
                            };
                            guard.recv()
                        };
                        let Ok((idx, data)) = job else {
                            break;
                        };
                        let digest = crate::sha256::sha256(&data);
                        if let Ok(mut out) = res_ref.lock()
                            && let Some(slot) = out.get_mut(idx)
                        {
                            *slot = digest;
                        }
                    }
                }));
            }

            let mut rem = file_len;
            let mut read_res: Result<(), Refusal> = Ok(());
            for idx in 0..n_chunks {
                let Ok(take) = usize::try_from(rem.min(CHUNK_BYTES)) else {
                    read_res = Err(Refusal::Size);
                    break;
                };
                let mut buf = vec![0_u8; take];
                if file.read_exact(&mut buf).is_err() {
                    read_res = Err(shape("nanbeige gguf", "read failed during fingerprint"));
                    break;
                }
                if tx.send((idx, buf)).is_err() {
                    read_res = Err(shape("nanbeige gguf", "fingerprint worker exited early"));
                    break;
                }
                rem = rem.saturating_sub(take as u64);
            }
            if read_res.is_ok() {
                let mut extra = [0_u8; 1];
                match file.read(&mut extra) {
                    Ok(0) => {}
                    Ok(_) => {
                        read_res = Err(shape("nanbeige gguf", "gguf file grew during fingerprint"));
                    }
                    Err(_) => {
                        read_res = Err(shape(
                            "nanbeige gguf",
                            "eof check failed during fingerprint",
                        ));
                    }
                }
            }
            drop(tx);
            for h in handles {
                if h.join().is_err() && read_res.is_ok() {
                    read_res = Err(shape("nanbeige gguf", "fingerprint worker panicked"));
                }
            }
            read_res
        })?;
        chunk_hashes = results
            .into_inner()
            .map_err(|_| shape("nanbeige gguf", "fingerprint mutex poisoned"))?;
    }

    let after = PinnedGgufStamp::capture(file)?;
    if &after != expected {
        return Err(shape(
            "nanbeige gguf",
            "gguf file modified during fingerprint",
        ));
    }

    let mut root = crate::sha256::Sha256::new();
    root.update(b"SLIPSNP1-GGUF-V1\0");
    root.update(&file_len.to_le_bytes());
    root.update(&CHUNK_BYTES.to_le_bytes());
    root.update(&data_start.to_le_bytes());
    for ch in chunk_hashes {
        root.update(&ch);
    }
    Ok(Some(root.finalize()))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "unit tests over controlled temp files")]
mod pinned_tests {
    use std::io::Write as _;

    use super::*;

    #[test]
    fn pinned_gguf_fingerprint_survives_pathname_swap_and_rejects_mutation() {
        let dir = std::env::temp_dir().join(format!(
            "slipstone_nb_pin_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path_a = dir.join("model.gguf");
        let path_b = dir.join("swap.gguf");
        std::fs::write(&path_a, vec![0x41_u8; 4096]).unwrap();
        std::fs::write(&path_b, vec![0x42_u8; 4096]).unwrap();

        let mut f_a = File::open(&path_a).unwrap();
        let stamp_a = PinnedGgufStamp::capture(&f_a).unwrap();
        let d_orig = verify_and_fingerprint_pinned_gguf(&mut f_a, 64, &stamp_a, true)
            .unwrap()
            .unwrap();

        std::fs::rename(&path_b, &path_a).unwrap();
        let d_after_swap = verify_and_fingerprint_pinned_gguf(&mut f_a, 64, &stamp_a, true)
            .unwrap()
            .unwrap();
        assert_eq!(d_orig, d_after_swap);

        let mut f_new = File::open(&path_a).unwrap();
        let stamp_new = PinnedGgufStamp::capture(&f_new).unwrap();
        let d_new = verify_and_fingerprint_pinned_gguf(&mut f_new, 64, &stamp_new, true)
            .unwrap()
            .unwrap();
        assert_ne!(d_orig, d_new);

        let mut f_rw = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path_a)
            .unwrap();
        let stamp_mut = PinnedGgufStamp::capture(&f_rw).unwrap();
        f_rw.write_all(&[0x99_u8]).unwrap();
        f_rw.set_len(4097).unwrap();
        assert!(verify_and_fingerprint_pinned_gguf(&mut f_rw, 64, &stamp_mut, false).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
