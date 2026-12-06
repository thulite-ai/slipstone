//! Safe Apple Silicon Metal 4 runner for the NVFP4 **`DFlash2`** speculative
//! drafter on `Inkling2MetalEngine` (`Q3-attn8` / `1M` ctx):
//! - Post-`embed_norm` target embeddings (`engine.embed_norm_pipe()`, `RightNow` fix #1)
//! - Exact `[5, 23, 41, 48]` target layer taps (`visit_in_slot` + `hfin`, `RightNow` fix #2)
//! - Configurable selector softcap defaulting to `0.0` (`RightNow` fix #3)
//! - GPU-sliced `32K` `q8_0` shortlist head directly from `engine.lm_head()` (`76.5 MiB`, zero host copies)
//! - O(1) window-bounded prefill absorb (only absorbs the final `sliding_window` tokens)
//! - Compact active-window checkpointing for warm prefix cache hits in `serve`
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::integer_division,
    clippy::too_many_arguments,
    reason = "shapes validated at load against DFlash2Config and engine geometry"
)]

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use super::super::dflash2_ref::{DFlash2Config, DFlash2HostWeights, DFlash2ShortlistIds};
use super::super::schema::AnswerGuide;
use super::super::schema_fast::{SpeculativeGuide, VocabIndex};
use super::super::{Nvfp4HostMatrix, shape};
use super::engine::{Inkling2MetalEngine, Q8Dev, go, read_u32};
use super::params as prm;
use super::speculate::{DraftLen, DraftModel, GuidedStats, SpecStats};
use super::{Words, msl, msl_dflash2};
use crate::Refusal;
use crate::ffi::metal::{Arg, Buffer, CommandBatch, Device, MetalLibrary, Pipeline};

fn bad(detail: impl Into<String>) -> Refusal {
    shape("metal dflash2", detail)
}

/// Validate a target engine's `lm_head` shape against `DFlash2`'s config:
/// checkpoints may trim unused zero-padded tail vocabulary rows (`200,058` vs
/// `201,024` padded `vocab_size`), so `1 <= head_rows <= vocab_size` with
/// matching `hidden` is valid.
pub(crate) fn validate_head_shape(
    (head_rows, head_cols): (usize, usize),
    vocab_size: usize,
    hidden: usize,
) -> Result<usize, Refusal> {
    if head_cols != hidden || head_rows == 0 || head_rows > vocab_size {
        return Err(bad(format!(
            "engine head ({head_rows}, {head_cols}) incompatible with dflash2 ({vocab_size}, {hidden})"
        )));
    }
    Ok(head_rows)
}

fn u32_of(v: usize) -> Result<u32, Refusal> {
    u32::try_from(v).map_err(|_| Refusal::Size)
}

fn groups(n: usize, per: usize) -> Result<u32, Refusal> {
    u32_of(n.div_ceil(per.max(1)).max(1))
}

fn put_u16(dev: &Device, vals: &[u16]) -> Result<Buffer, Refusal> {
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let b = dev.buffer(bytes.len().max(4))?;
    b.upload(&bytes)?;
    Ok(b)
}

fn put_u32(dev: &Device, vals: &[u32]) -> Result<Buffer, Refusal> {
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let b = dev.buffer(bytes.len().max(4))?;
    b.upload(&bytes)?;
    Ok(b)
}

fn pw(w: &Words) -> Arg<'_> {
    Arg::Bytes(w.bytes())
}

/// Options controlling [`MetalDFlash2Drafter`] behaviour.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MetalDFlash2Options {
    /// Override `dflash_config.final_logit_softcapping`.
    /// Defaults to `Some(0.0)` (disabled, avoiding softcap compression/saturation);
    /// pass `None` to use `config.json`'s value verbatim.
    pub softcap: Option<f32>,
}

impl Default for MetalDFlash2Options {
    fn default() -> Self {
        Self { softcap: Some(0.0) }
    }
}

/// Compiled Metal compute pipelines for `DFlash2`.
#[derive(Debug)]
pub struct DFlash2MetalPipelines {
    pub(crate) slice_q8_head: Pipeline,
    pub(crate) gather_taps: Pipeline,
    pub(crate) nvfp4_gemm: Pipeline,
    pub(crate) nvfp4_sgh16: Pipeline,
    pub(crate) nvfp4_mpp: Option<Pipeline>,
    pub(crate) bf16_gemm: Pipeline,
    pub(crate) rmsnorm_add: Pipeline,
    pub(crate) conv: Pipeline,
    pub(crate) ctx_kv: Pipeline,
    pub(crate) block_qkv: Pipeline,
    pub(crate) attend: Pipeline,
    pub(crate) attend_tile: Pipeline,
    pub(crate) silu_mul: Pipeline,
    pub(crate) topk16: Pipeline,
    pub(crate) walk: Pipeline,
}

impl DFlash2MetalPipelines {
    /// Compile [`msl_dflash2::DFLASH2_SOURCE`] with `MTLMathModeSafe`, plus
    /// optional Metal 4 [`msl_dflash2::DFLASH2_MPP_SOURCE`] matrix-unit GEMM
    /// when the device supports MSL 4.
    ///
    /// # Errors
    ///
    /// Metal compilation or pipeline lookup errors as [`Refusal`].
    pub fn load(dev: &Device) -> Result<Self, Refusal> {
        let lib: MetalLibrary = dev.library(msl_dflash2::DFLASH2_SOURCE, msl::MSL_LANGUAGE)?;
        let mpp_src = [msl_dflash2::DFLASH2_SOURCE, msl_dflash2::DFLASH2_MPP_SOURCE].concat();
        let nvfp4_mpp = dev
            .library(&mpp_src, msl::MPP_LANGUAGE)
            .ok()
            .and_then(|ml| ml.raw_pipeline("df2_nvfp4_mpp").ok());
        Ok(Self {
            slice_q8_head: lib.raw_pipeline("df2_slice_q8_head")?,
            gather_taps: lib.raw_pipeline("df2_gather_taps")?,
            nvfp4_gemm: lib.raw_pipeline("df2_nvfp4_gemm")?,
            nvfp4_sgh16: lib.raw_pipeline("df2_nvfp4_sgh16")?,
            nvfp4_mpp,
            bf16_gemm: lib.raw_pipeline("df2_bf16_gemm")?,
            rmsnorm_add: lib.raw_pipeline("df2_rmsnorm_add")?,
            conv: lib.raw_pipeline("df2_conv")?,
            ctx_kv: lib.raw_pipeline("df2_ctx_kv")?,
            block_qkv: lib.raw_pipeline("df2_block_qkv")?,
            attend: lib.raw_pipeline("df2_attend")?,
            attend_tile: lib.raw_pipeline("df2_attend_tile")?,
            silu_mul: lib.raw_pipeline("df2_silu_mul")?,
            topk16: lib.raw_pipeline("df2_topk16")?,
            walk: lib.raw_pipeline("df2_walk")?,
        })
    }
}

/// `ModelOpt` NVFP4 matrix in unified Metal memory.
#[derive(Debug)]
pub struct MetalNvfp4Matrix {
    pub(crate) rows: usize,
    pub(crate) k: usize,
    pub(crate) global_scale: f32,
    pub(crate) packed: Buffer,
    pub(crate) scales: Buffer,
}

impl MetalNvfp4Matrix {
    /// Upload a validated [`Nvfp4HostMatrix`] to unified Metal memory.
    ///
    /// # Errors
    ///
    /// Metal allocation/upload errors.
    pub fn upload(dev: &Device, host: &Nvfp4HostMatrix) -> Result<Self, Refusal> {
        let packed = put_u32(dev, host.packed())?;
        let scales = dev.buffer(host.scales().len().max(4))?;
        scales.upload(host.scales())?;
        Ok(Self {
            rows: host.rows(),
            k: host.k(),
            global_scale: host.global_scale(),
            packed,
            scales,
        })
    }

    fn bytes(&self) -> usize {
        self.packed.bytes() + self.scales.bytes()
    }
}

#[derive(Debug)]
struct MetalDf2Conv {
    base: Buffer,
    proj: Buffer,
    proj_rows: usize,
}

#[derive(Debug)]
struct MetalDf2Layer {
    input_norm: Buffer,
    post_norm: Buffer,
    q_norm: Buffer,
    k_norm: Buffer,
    attn_conv: MetalDf2Conv,
    mlp_conv: MetalDf2Conv,
    q_proj: MetalNvfp4Matrix,
    k_proj: MetalNvfp4Matrix,
    v_proj: MetalNvfp4Matrix,
    o_proj: MetalNvfp4Matrix,
    gate_proj: MetalNvfp4Matrix,
    up_proj: MetalNvfp4Matrix,
    down_proj: MetalNvfp4Matrix,
    k_ring: Buffer,
    v_ring: Buffer,
}

#[derive(Debug)]
struct MetalDf2Scratch {
    taps: Buffer,
    ctx_raw: Buffer,
    ctx_h: Buffer,
    ids: Buffer,
    seq: Buffer,
    resid: Buffer,
    x: Buffer,
    dyn_buf: Buffer,
    xc: Buffer,
    q_raw: Buffer,
    k_raw: Buffer,
    v_raw: Buffer,
    q: Buffer,
    k_blk: Buffer,
    v_blk: Buffer,
    attn: Buffer,
    y: Buffer,
    yc: Buffer,
    gate: Buffer,
    up: Buffer,
    act: Buffer,
    logits: Buffer,
    uv: Buffer,
    ui: Buffer,
    hp: Buffer,
}

/// Active-window checkpoint of [`MetalDFlash2Drafter`] for warm prefix cache
/// hits across turns. Holds only the retained `[ctx_len - count .. ctx_len)`
/// rows (`count <= sliding_window`), keeping short prompts small and capping
/// long prompts at `sliding_window` rows.
#[derive(Clone, Debug)]
pub struct DFlash2MetalCheckpoint {
    ctx_len: usize,
    pos0: usize,
    count: usize,
    row_bytes: usize,
    rings: Vec<(Vec<u8>, Vec<u8>)>,
}

impl DFlash2MetalCheckpoint {
    /// Context position this checkpoint resumes at.
    #[must_use]
    pub const fn pos(&self) -> usize {
        self.ctx_len
    }

    /// Host bytes held by this checkpoint.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.rings.iter().map(|(k, v)| k.len() + v.len()).sum()
    }
}

/// Unified-memory Apple Silicon Metal 4 `DFlash2` speculative drafter wired to
/// [`Inkling2MetalEngine`] (`Q3-attn8` / `q8_0` head).
#[derive(Debug)]
pub struct MetalDFlash2Drafter {
    cfg: DFlash2Config,
    softcap: f32,
    tap_slots: [usize; 3],
    pipes: DFlash2MetalPipelines,
    fc: MetalNvfp4Matrix,
    hidden_norm: Buffer,
    norm: Buffer,
    layers: Vec<MetalDf2Layer>,
    selector_proj: MetalNvfp4Matrix,
    pred_codebook: Buffer,
    succ_codebook: Buffer,
    shortlist_ids: Buffer,
    shortlist_len: usize,
    shortlist_head: Q8Dev,
    s: MetalDf2Scratch,
    ctx_len: usize,
    weight_bytes: usize,
    kv_bytes: usize,
}

impl MetalDFlash2Drafter {
    /// Load NVFP4 `DFlash2` from `dflash_dir` (`config.json`, `model.safetensors`,
    /// `df2-vocab-32k.u32`) and slice the `32K` `q8_0` shortlist head directly
    /// from `engine.lm_head()` on GPU.
    ///
    /// # Errors
    ///
    /// I/O, shape mismatch, safetensors, or Metal errors as [`Refusal`].
    pub fn open(
        engine: &Inkling2MetalEngine,
        dflash_dir: &Path,
        opts: MetalDFlash2Options,
    ) -> Result<Self, Refusal> {
        let host = DFlash2HostWeights::load(dflash_dir)?;
        let c = &host.cfg;
        let ec = engine.config();
        let visits = ec.plan()?.len();
        if ec.hidden != c.hidden || ec.vocab_size != c.vocab_size {
            return Err(bad(format!(
                "engine ({}, {}) != dflash2 ({}, {})",
                ec.hidden, ec.vocab_size, c.hidden, c.vocab_size
            )));
        }
        let head_rows = validate_head_shape(engine.head_shape(), c.vocab_size, c.hidden)?;
        if c.target_layer_ids[3] != visits {
            return Err(bad(format!(
                "target_layer_ids[3]={} != engine visits {visits}",
                c.target_layer_ids[3]
            )));
        }
        let tap_slots = [
            engine
                .visit_in_slot(c.target_layer_ids[0])
                .ok_or_else(|| bad("tap slot 0 out of range"))?,
            engine
                .visit_in_slot(c.target_layer_ids[1])
                .ok_or_else(|| bad("tap slot 1 out of range"))?,
            engine
                .visit_in_slot(c.target_layer_ids[2])
                .ok_or_else(|| bad("tap slot 2 out of range"))?,
        ];

        let shortlist = DFlash2ShortlistIds::load(dflash_dir, head_rows)?;
        let shortlist_len = shortlist.vocab_ids.len();
        let dev = engine.device();
        let pipes = DFlash2MetalPipelines::load(dev)?;
        let ring = c.kv_ring();
        let kvw = c.num_kv_heads * c.head_dim;

        let fc = MetalNvfp4Matrix::upload(dev, &host.fc)?;
        let hidden_norm = put_u16(dev, &host.hidden_norm)?;
        let norm = put_u16(dev, &host.norm)?;

        let mut weight_bytes = fc.bytes() + hidden_norm.bytes() + norm.bytes();
        let mut kv_bytes = 0_usize;
        let mut layers = Vec::with_capacity(c.num_layers);
        for l in &host.layers {
            let attn_conv = MetalDf2Conv {
                base: put_u16(dev, &l.attn_conv.base_kernel)?,
                proj: put_u16(dev, &l.attn_conv.kernel_proj.bits)?,
                proj_rows: l.attn_conv.kernel_proj.rows,
            };
            let mlp_conv = MetalDf2Conv {
                base: put_u16(dev, &l.mlp_conv.base_kernel)?,
                proj: put_u16(dev, &l.mlp_conv.kernel_proj.bits)?,
                proj_rows: l.mlp_conv.kernel_proj.rows,
            };
            let q_proj = MetalNvfp4Matrix::upload(dev, &l.q_proj)?;
            let k_proj = MetalNvfp4Matrix::upload(dev, &l.k_proj)?;
            let v_proj = MetalNvfp4Matrix::upload(dev, &l.v_proj)?;
            let o_proj = MetalNvfp4Matrix::upload(dev, &l.o_proj)?;
            let gate_proj = MetalNvfp4Matrix::upload(dev, &l.gate_proj)?;
            let up_proj = MetalNvfp4Matrix::upload(dev, &l.up_proj)?;
            let down_proj = MetalNvfp4Matrix::upload(dev, &l.down_proj)?;
            let input_norm = put_u16(dev, &l.input_norm)?;
            let post_norm = put_u16(dev, &l.post_norm)?;
            let q_norm = put_u16(dev, &l.q_norm)?;
            let k_norm = put_u16(dev, &l.k_norm)?;
            let k_ring = dev.buffer(4 * ring * kvw)?;
            let v_ring = dev.buffer(4 * ring * kvw)?;
            kv_bytes += k_ring.bytes() + v_ring.bytes();

            weight_bytes += q_proj.bytes()
                + k_proj.bytes()
                + v_proj.bytes()
                + o_proj.bytes()
                + gate_proj.bytes()
                + up_proj.bytes()
                + down_proj.bytes()
                + attn_conv.base.bytes()
                + attn_conv.proj.bytes()
                + mlp_conv.base.bytes()
                + mlp_conv.proj.bytes()
                + input_norm.bytes()
                + post_norm.bytes()
                + q_norm.bytes()
                + k_norm.bytes();

            layers.push(MetalDf2Layer {
                input_norm,
                post_norm,
                q_norm,
                k_norm,
                attn_conv,
                mlp_conv,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                gate_proj,
                up_proj,
                down_proj,
                k_ring,
                v_ring,
            });
        }

        let selector_proj = MetalNvfp4Matrix::upload(dev, &host.selector_proj)?;
        let pred_codebook = put_u16(dev, &host.pred_codebook)?;
        let succ_codebook = put_u16(dev, &host.succ_codebook)?;
        let shortlist_ids = put_u32(dev, &shortlist.vocab_ids)?;

        // Slice the 32K shortlist head directly from engine.lm_head() on GPU.
        let shortlist_head = Q8Dev::alloc(dev, shortlist_len, c.hidden)?;
        {
            let lm = engine.lm_head();
            let p_slice = Words::new().u(shortlist_len).u(c.hidden).u(head_rows);
            let mut b = dev.batch()?;
            go(
                &mut b,
                &pipes.slice_q8_head,
                [u32_of(shortlist_len)?, 1, 1],
                256,
                &[
                    Arg::Buffer(&lm.buf),
                    lm.s_arg(),
                    lm.b_arg(),
                    Arg::Buffer(&shortlist_ids),
                    Arg::Buffer(&shortlist_head.buf),
                    shortlist_head.s_arg(),
                    shortlist_head.b_arg(),
                    pw(&p_slice),
                ],
            )?;
            b.finish()?;
        }

        weight_bytes += selector_proj.bytes()
            + pred_codebook.bytes()
            + succ_codebook.bytes()
            + shortlist_ids.bytes()
            + shortlist_head.bytes();

        let h = c.hidden;
        let n = c.block_size;
        let qw = c.num_heads * c.head_dim;
        let ffn = c.ffn;
        let slots = c.draft_slots();
        let fl = |cnt: usize| dev.buffer(4 * cnt.max(1));

        let s = MetalDf2Scratch {
            taps: fl(n * 4 * h)?,
            ctx_raw: fl(n * h)?,
            ctx_h: fl(n * h)?,
            ids: fl(n)?,
            seq: fl(n)?,
            resid: fl(n * h)?,
            x: fl(n * h)?,
            dyn_buf: fl(n * 4 * c.conv_groups())?,
            xc: fl(n * h)?,
            q_raw: fl(n * qw)?,
            k_raw: fl(n * kvw)?,
            v_raw: fl(n * kvw)?,
            q: fl(n * qw)?,
            k_blk: fl(n * kvw)?,
            v_blk: fl(n * kvw)?,
            attn: fl(n * qw)?,
            y: fl(n * h)?,
            yc: fl(n * h)?,
            gate: fl(n * ffn)?,
            up: fl(n * ffn)?,
            act: fl(n * ffn)?,
            logits: fl(slots * shortlist_len)?,
            uv: fl(slots * c.selector_top_k)?,
            ui: fl(slots * c.selector_top_k)?,
            hp: fl(slots * c.selector_rank)?,
        };

        let softcap = opts.softcap.unwrap_or(c.selector_softcap);

        Ok(Self {
            cfg: host.cfg,
            softcap,
            tap_slots,
            pipes,
            fc,
            hidden_norm,
            norm,
            layers,
            selector_proj,
            pred_codebook,
            succ_codebook,
            shortlist_ids,
            shortlist_len,
            shortlist_head,
            s,
            ctx_len: 0,
            weight_bytes,
            kv_bytes,
        })
    }

    /// Parsed `DFlash2` configuration.
    #[must_use]
    pub const fn config(&self) -> &DFlash2Config {
        &self.cfg
    }

    /// Effective selector softcap (`0.0` = disabled).
    #[must_use]
    pub const fn softcap(&self) -> f32 {
        self.softcap
    }

    /// Total unified-memory weight bytes (including 32K `q8_0` shortlist head and codebooks).
    #[must_use]
    pub const fn weight_bytes(&self) -> usize {
        self.weight_bytes
    }

    /// Total unified-memory KV ring bytes across all 5 layers.
    #[must_use]
    pub const fn kv_bytes(&self) -> usize {
        self.kv_bytes
    }

    /// Number of context positions retained in the sliding attention window.
    #[must_use]
    pub const fn context_rows(&self) -> usize {
        self.cfg.sliding_window
    }

    /// Current absorbed sequence position.
    #[must_use]
    pub const fn position(&self) -> usize {
        self.ctx_len
    }

    /// Reset context ring cursor to position 0.
    pub const fn reset(&mut self) {
        self.ctx_len = 0;
    }

    /// Advance the position cursor over tokens outside the sliding window
    /// (O(1) skip during long prefills).
    pub const fn skip(&mut self, n: usize) {
        self.ctx_len += n;
    }

    /// Snapshot the active sliding-window KV ring (`<= sliding_window` rows)
    /// for warm prefix cache reuse in `serve`.
    ///
    /// # Errors
    ///
    /// Metal buffer download errors as [`Refusal`].
    pub fn checkpoint(&self) -> Result<DFlash2MetalCheckpoint, Refusal> {
        let ring = self.cfg.kv_ring();
        let row_bytes = 4 * self.cfg.num_kv_heads * self.cfg.head_dim;
        let count = self.ctx_len.min(self.cfg.sliding_window);
        let pos0 = self.ctx_len - count;
        let mut rings = Vec::with_capacity(self.layers.len());
        if count == 0 {
            for _ in &self.layers {
                rings.push((Vec::new(), Vec::new()));
            }
            return Ok(DFlash2MetalCheckpoint {
                ctx_len: self.ctx_len,
                pos0,
                count,
                row_bytes,
                rings,
            });
        }
        let start = pos0 % ring;
        let first_rows = count.min(ring - start);
        let second_rows = count - first_rows;
        let first_bytes = first_rows * row_bytes;
        let second_bytes = second_rows * row_bytes;
        let total_bytes = count * row_bytes;

        for l in &self.layers {
            let mut kb = vec![0_u8; total_bytes];
            let mut vb = vec![0_u8; total_bytes];
            l.k_ring
                .download_at(start * row_bytes, &mut kb[..first_bytes])?;
            l.v_ring
                .download_at(start * row_bytes, &mut vb[..first_bytes])?;
            if second_bytes > 0 {
                l.k_ring.download_at(0, &mut kb[first_bytes..])?;
                l.v_ring.download_at(0, &mut vb[first_bytes..])?;
            }
            rings.push((kb, vb));
        }
        Ok(DFlash2MetalCheckpoint {
            ctx_len: self.ctx_len,
            pos0,
            count,
            row_bytes,
            rings,
        })
    }

    /// Restore the active sliding-window KV ring from `cp`.
    ///
    /// # Errors
    ///
    /// `Shape` on incompatible checkpoint; Metal upload errors as [`Refusal`].
    pub fn restore(&mut self, cp: &DFlash2MetalCheckpoint) -> Result<(), Refusal> {
        let ring = self.cfg.kv_ring();
        let row_bytes = 4 * self.cfg.num_kv_heads * self.cfg.head_dim;
        if cp.rings.len() != self.layers.len() || cp.row_bytes != row_bytes {
            return Err(bad("checkpoint of another DFlash2 drafter"));
        }
        if cp.count > 0 {
            let start = cp.pos0 % ring;
            let first_rows = cp.count.min(ring - start);
            let first_bytes = first_rows * row_bytes;
            let second_bytes = (cp.count - first_rows) * row_bytes;
            for (l, (kb, vb)) in self.layers.iter().zip(&cp.rings) {
                if kb.len() != cp.count * row_bytes || vb.len() != cp.count * row_bytes {
                    return Err(bad("corrupt DFlash2 checkpoint ring size"));
                }
                l.k_ring.upload_at(start * row_bytes, &kb[..first_bytes])?;
                l.v_ring.upload_at(start * row_bytes, &vb[..first_bytes])?;
                if second_bytes > 0 {
                    l.k_ring.upload_at(0, &kb[first_bytes..])?;
                    l.v_ring.upload_at(0, &vb[first_bytes..])?;
                }
            }
        }
        self.ctx_len = cp.ctx_len;
        Ok(())
    }

    fn encode_nvfp4(
        &self,
        b: &mut CommandBatch<'_>,
        w: &MetalNvfp4Matrix,
        x: Arg<'_>,
        y: Arg<'_>,
        m: usize,
        y_stride: usize,
    ) -> Result<(), Refusal> {
        let p = Words::new()
            .u(w.rows)
            .u(w.k)
            .u(m)
            .u(y_stride)
            .f(w.global_scale);
        let (pipe, tile_n) = if m >= 3 && w.k.is_multiple_of(64) {
            if let Some(mpp) = self.pipes.nvfp4_mpp.as_ref() {
                (mpp, 64_usize)
            } else {
                (&self.pipes.nvfp4_sgh16, 64_usize)
            }
        } else {
            (&self.pipes.nvfp4_gemm, 16_usize)
        };
        go(
            b,
            pipe,
            [groups(w.rows, tile_n)?, 1, 1],
            128,
            &[Arg::Buffer(&w.packed), Arg::Buffer(&w.scales), x, y, pw(&p)],
        )
    }

    fn encode_bf16(
        &self,
        b: &mut CommandBatch<'_>,
        w: &Buffer,
        rows: usize,
        k: usize,
        x: Arg<'_>,
        y: Arg<'_>,
        m: usize,
    ) -> Result<(), Refusal> {
        let p = Words::new().u(rows).u(k).u(m);
        go(
            b,
            &self.pipes.bf16_gemm,
            [groups(rows, 4)?, 1, 1],
            128,
            &[Arg::Buffer(w), x, y, pw(&p)],
        )
    }

    fn encode_absorb_chunk(
        &self,
        b: &mut CommandBatch<'_>,
        engine: &Inkling2MetalEngine,
        cur_pos: usize,
        cur_off: usize,
        m: usize,
    ) -> Result<(), Refusal> {
        let [slot0, slot1, slot2] = self.tap_slots;
        let h = self.cfg.hidden;
        let kvw = self.cfg.num_kv_heads * self.cfg.head_dim;
        let ring = self.cfg.kv_ring();
        let max_rows = engine.max_rows();

        let p_tap = Words::new()
            .u(h)
            .u(max_rows)
            .u(m)
            .u(cur_off)
            .u(slot0)
            .u(slot1)
            .u(slot2);
        go(
            b,
            &self.pipes.gather_taps,
            [groups(h, 256)?, u32_of(m)?, 1],
            256,
            &[
                Arg::Buffer(engine.arena()),
                Arg::Buffer(engine.hfin()),
                Arg::Buffer(&self.s.taps),
                pw(&p_tap),
            ],
        )?;

        self.encode_nvfp4(
            b,
            &self.fc,
            Arg::Buffer(&self.s.taps),
            Arg::Buffer(&self.s.ctx_raw),
            m,
            h,
        )?;

        let p_norm = Words::new().u(h).u(m).u(0).f(self.cfg.rms_norm_eps);
        go(
            b,
            &self.pipes.rmsnorm_add,
            [u32_of(m)?, 1, 1],
            256,
            &[
                Arg::Buffer(&self.s.ctx_raw),
                Arg::Buffer(&self.s.ctx_raw),
                Arg::Buffer(&self.hidden_norm),
                Arg::Buffer(&self.s.ctx_h),
                pw(&p_norm),
            ],
        )?;

        for l in &self.layers {
            self.encode_nvfp4(
                b,
                &l.k_proj,
                Arg::Buffer(&self.s.ctx_h),
                Arg::Buffer(&self.s.k_raw),
                m,
                kvw,
            )?;
            self.encode_nvfp4(
                b,
                &l.v_proj,
                Arg::Buffer(&self.s.ctx_h),
                Arg::Buffer(&self.s.v_raw),
                m,
                kvw,
            )?;
            let p_kv = Words::new()
                .u(m)
                .u(self.cfg.num_kv_heads)
                .u(cur_pos)
                .u(ring)
                .f(self.cfg.rms_norm_eps)
                .f(self.cfg.rope_theta);
            go(
                b,
                &self.pipes.ctx_kv,
                [u32_of(self.cfg.num_kv_heads)?, u32_of(m)?, 1],
                32,
                &[
                    Arg::Buffer(&self.s.k_raw),
                    Arg::Buffer(&self.s.v_raw),
                    Arg::Buffer(&l.k_norm),
                    Arg::Buffer(&l.k_ring),
                    Arg::Buffer(&l.v_ring),
                    pw(&p_kv),
                ],
            )?;
        }
        Ok(())
    }

    /// Absorb `rows` verified target-model hidden taps (starting at `row_off`
    /// inside `engine`'s last forward pass, corresponding to sequence positions
    /// `pos0..pos0 + rows`) into all 5 `DFlash2` context KV rings.
    ///
    /// # Errors
    ///
    /// Shape or Metal command-buffer errors as [`Refusal`].
    pub fn absorb_from_engine(
        &mut self,
        engine: &Inkling2MetalEngine,
        pos0: usize,
        row_off: usize,
        rows: usize,
    ) -> Result<f64, Refusal> {
        if rows == 0 {
            return Ok(0.0);
        }
        let dev = engine.device();
        let mut total_s = 0.0_f64;
        let mut done = 0_usize;
        while done < rows {
            let m = (rows - done).min(self.cfg.block_size);
            let mut b = dev.batch()?;
            self.encode_absorb_chunk(&mut b, engine, pos0 + done, row_off + done, m)?;
            total_s += b.finish()?;
            done += m;
        }
        self.ctx_len = pos0 + rows;
        Ok(total_s)
    }

    fn encode_draft_block(
        &self,
        b: &mut CommandBatch<'_>,
        engine: &Inkling2MetalEngine,
        anchor: usize,
        want_slots: usize,
        mut names: Option<&mut Vec<&'static str>>,
    ) -> Result<(), Refusal> {
        let c = &self.cfg;
        let n = c.block_size;
        let slots = want_slots.clamp(1, c.draft_slots());
        let h = c.hidden;
        let qw = c.num_heads * c.head_dim;
        let kvw = c.num_kv_heads * c.head_dim;
        let ffn = c.ffn;
        let conv_groups = c.conv_groups();
        let ring = c.kv_ring();
        let scale = 1.0_f32 / (c.head_dim as f32).sqrt();

        let mut note = |b: &mut CommandBatch<'_>, name: &'static str| -> Result<(), Refusal> {
            if let Some(ref mut list) = names {
                list.push(name);
                b.flush()?;
            }
            Ok(())
        };

        // 1) Shared target BF16 embedding + embed_norm -> s.resid [n, h] (RightNow fix #1).
        let p_emb = prm::embed(h, engine.config().vocab_size, n, engine.config().norm_eps);
        go(
            b,
            engine.embed_norm_pipe(),
            [u32_of(n)?, 1, 1],
            256,
            &[
                Arg::Buffer(engine.embed_table()),
                Arg::Buffer(&self.s.ids),
                Arg::Buffer(engine.embed_norm_weight()),
                Arg::Buffer(&self.s.resid),
                pw(&p_emb),
            ],
        )?;
        note(b, "embed_norm")?;

        // 2) Five bidirectional sliding-window layers with 2-tap dynamic conv.
        for (li, l) in self.layers.iter().enumerate() {
            let p_in = Words::new()
                .u(h)
                .u(n)
                .u(usize::from(li > 0))
                .f(c.rms_norm_eps);
            go(
                b,
                &self.pipes.rmsnorm_add,
                [u32_of(n)?, 1, 1],
                256,
                &[
                    Arg::Buffer(&self.s.resid),
                    Arg::Buffer(&self.s.yc),
                    Arg::Buffer(&l.input_norm),
                    Arg::Buffer(&self.s.x),
                    pw(&p_in),
                ],
            )?;
            note(b, "df2_rmsnorm_add")?;

            self.encode_bf16(
                b,
                &l.attn_conv.proj,
                l.attn_conv.proj_rows,
                h,
                Arg::Buffer(&self.s.x),
                Arg::Buffer(&self.s.dyn_buf),
                n,
            )?;
            note(b, "df2_bf16_gemm")?;
            let p_c0 = Words::new().u(h).u(n).u(n).u(conv_groups).u(0);
            go(
                b,
                &self.pipes.conv,
                [groups(h, 256)?, u32_of(n)?, 1],
                256,
                &[
                    Arg::Buffer(&self.s.x),
                    Arg::Buffer(&self.s.dyn_buf),
                    Arg::Buffer(&l.attn_conv.base),
                    Arg::Buffer(&self.s.xc),
                    pw(&p_c0),
                ],
            )?;
            note(b, "df2_conv")?;

            self.encode_nvfp4(
                b,
                &l.q_proj,
                Arg::Buffer(&self.s.xc),
                Arg::Buffer(&self.s.q_raw),
                n,
                qw,
            )?;
            note(b, "df2_nvfp4_gemm")?;
            self.encode_nvfp4(
                b,
                &l.k_proj,
                Arg::Buffer(&self.s.xc),
                Arg::Buffer(&self.s.k_raw),
                n,
                kvw,
            )?;
            note(b, "df2_nvfp4_gemm")?;
            self.encode_nvfp4(
                b,
                &l.v_proj,
                Arg::Buffer(&self.s.xc),
                Arg::Buffer(&self.s.v_raw),
                n,
                kvw,
            )?;
            note(b, "df2_nvfp4_gemm")?;

            let p_bq = Words::new()
                .u(n)
                .u(c.num_heads)
                .u(c.num_kv_heads)
                .u(anchor)
                .f(c.rms_norm_eps)
                .f(c.rope_theta);
            go(
                b,
                &self.pipes.block_qkv,
                [u32_of(c.num_heads + c.num_kv_heads)?, u32_of(n)?, 1],
                32,
                &[
                    Arg::Buffer(&self.s.q_raw),
                    Arg::Buffer(&self.s.k_raw),
                    Arg::Buffer(&self.s.v_raw),
                    Arg::Buffer(&l.q_norm),
                    Arg::Buffer(&l.k_norm),
                    Arg::Buffer(&self.s.q),
                    Arg::Buffer(&self.s.k_blk),
                    Arg::Buffer(&self.s.v_blk),
                    pw(&p_bq),
                ],
            )?;
            note(b, "df2_block_qkv")?;

            let p_att = Words::new()
                .u(n)
                .u(c.num_heads)
                .u(c.num_kv_heads)
                .u(anchor)
                .u(self.ctx_len)
                .u(c.sliding_window)
                .u(ring)
                .f(scale);
            let (att_pipe, att_grid, att_block) =
                if c.num_heads == c.num_kv_heads * 4 && self.ctx_len > 64 {
                    (
                        &self.pipes.attend_tile,
                        [u32_of(c.num_kv_heads)?, groups(n, 2)?, 1],
                        256_u32,
                    )
                } else {
                    (
                        &self.pipes.attend,
                        [u32_of(c.num_heads)?, u32_of(n)?, 1],
                        32_u32,
                    )
                };
            go(
                b,
                att_pipe,
                att_grid,
                att_block,
                &[
                    Arg::Buffer(&self.s.q),
                    Arg::Buffer(&self.s.k_blk),
                    Arg::Buffer(&self.s.v_blk),
                    Arg::Buffer(&l.k_ring),
                    Arg::Buffer(&l.v_ring),
                    Arg::Buffer(&self.s.attn),
                    pw(&p_att),
                ],
            )?;
            note(b, "df2_attend")?;

            self.encode_nvfp4(
                b,
                &l.o_proj,
                Arg::Buffer(&self.s.attn),
                Arg::Buffer(&self.s.y),
                n,
                h,
            )?;
            note(b, "df2_nvfp4_gemm")?;
            let p_c1 = Words::new().u(h).u(n).u(n).u(conv_groups).u(1);
            go(
                b,
                &self.pipes.conv,
                [groups(h, 256)?, u32_of(n)?, 1],
                256,
                &[
                    Arg::Buffer(&self.s.y),
                    Arg::Buffer(&self.s.dyn_buf),
                    Arg::Buffer(&l.attn_conv.base),
                    Arg::Buffer(&self.s.yc),
                    pw(&p_c1),
                ],
            )?;
            note(b, "df2_conv")?;

            let p_post = Words::new().u(h).u(n).u(1).f(c.rms_norm_eps);
            go(
                b,
                &self.pipes.rmsnorm_add,
                [u32_of(n)?, 1, 1],
                256,
                &[
                    Arg::Buffer(&self.s.resid),
                    Arg::Buffer(&self.s.yc),
                    Arg::Buffer(&l.post_norm),
                    Arg::Buffer(&self.s.x),
                    pw(&p_post),
                ],
            )?;
            note(b, "df2_rmsnorm_add")?;

            self.encode_bf16(
                b,
                &l.mlp_conv.proj,
                l.mlp_conv.proj_rows,
                h,
                Arg::Buffer(&self.s.x),
                Arg::Buffer(&self.s.dyn_buf),
                n,
            )?;
            note(b, "df2_bf16_gemm")?;
            go(
                b,
                &self.pipes.conv,
                [groups(h, 256)?, u32_of(n)?, 1],
                256,
                &[
                    Arg::Buffer(&self.s.x),
                    Arg::Buffer(&self.s.dyn_buf),
                    Arg::Buffer(&l.mlp_conv.base),
                    Arg::Buffer(&self.s.xc),
                    pw(&p_c0),
                ],
            )?;
            note(b, "df2_conv")?;

            self.encode_nvfp4(
                b,
                &l.gate_proj,
                Arg::Buffer(&self.s.xc),
                Arg::Buffer(&self.s.gate),
                n,
                ffn,
            )?;
            note(b, "df2_nvfp4_gemm")?;
            self.encode_nvfp4(
                b,
                &l.up_proj,
                Arg::Buffer(&self.s.xc),
                Arg::Buffer(&self.s.up),
                n,
                ffn,
            )?;
            note(b, "df2_nvfp4_gemm")?;
            let p_silu = Words::new().u(n * ffn);
            go(
                b,
                &self.pipes.silu_mul,
                [groups(n * ffn, 256)?, 1, 1],
                256,
                &[
                    Arg::Buffer(&self.s.gate),
                    Arg::Buffer(&self.s.up),
                    Arg::Buffer(&self.s.act),
                    pw(&p_silu),
                ],
            )?;
            note(b, "df2_silu_mul")?;
            self.encode_nvfp4(
                b,
                &l.down_proj,
                Arg::Buffer(&self.s.act),
                Arg::Buffer(&self.s.y),
                n,
                h,
            )?;
            note(b, "df2_nvfp4_gemm")?;
            go(
                b,
                &self.pipes.conv,
                [groups(h, 256)?, u32_of(n)?, 1],
                256,
                &[
                    Arg::Buffer(&self.s.y),
                    Arg::Buffer(&self.s.dyn_buf),
                    Arg::Buffer(&l.mlp_conv.base),
                    Arg::Buffer(&self.s.yc),
                    pw(&p_c1),
                ],
            )?;
            note(b, "df2_conv")?;
        }

        // 3) Final residual add + RMSNorm -> s.x [n, h]; rows 1..n are the 7 draft slots.
        let p_fin = Words::new().u(h).u(n).u(1).f(c.rms_norm_eps);
        go(
            b,
            &self.pipes.rmsnorm_add,
            [u32_of(n)?, 1, 1],
            256,
            &[
                Arg::Buffer(&self.s.resid),
                Arg::Buffer(&self.s.yc),
                Arg::Buffer(&self.norm),
                Arg::Buffer(&self.s.x),
                pw(&p_fin),
            ],
        )?;
        note(b, "df2_rmsnorm_add")?;

        // 4) 32K shortlist q8_0 head on the requested draft slots (`1..=slots`).
        let x_slots = Arg::BufferOffset(&self.s.x, 4 * h);
        let p_head = prm::gemv(
            self.shortlist_len,
            h,
            slots,
            h,
            self.shortlist_len,
            (self.shortlist_len, self.shortlist_len),
            0,
            0,
            0,
        );
        let (head_pipe, head_grid) = if (2..=5).contains(&slots) {
            (
                engine.q8_gemv_r5_pipe(),
                [groups(self.shortlist_len, 32)?, 1, 1],
            )
        } else {
            (
                engine.q8_gemv_r8_pipe(),
                [groups(self.shortlist_len, 64)?, 1, 1],
            )
        };
        go(
            b,
            head_pipe,
            head_grid,
            256,
            &[
                Arg::Buffer(&self.shortlist_head.buf),
                self.shortlist_head.s_arg(),
                self.shortlist_head.b_arg(),
                x_slots,
                x_slots,
                x_slots,
                Arg::Buffer(&self.s.logits),
                pw(&p_head),
            ],
        )?;
        note(b, "q8_shortlist_head")?;

        // 5) Top-16 unary candidates mapped to real vocab IDs.
        let p_topk = Words::new()
            .u(slots)
            .u(self.shortlist_len)
            .u(c.selector_top_k);
        go(
            b,
            &self.pipes.topk16,
            [u32_of(slots)?, 1, 1],
            256,
            &[
                Arg::Buffer(&self.s.logits),
                Arg::Buffer(&self.shortlist_ids),
                Arg::Buffer(&self.s.uv),
                Arg::Buffer(&self.s.ui),
                pw(&p_topk),
            ],
        )?;
        note(b, "df2_topk16")?;

        // 6) Candidate selector hidden projection (NVFP4, [256, 2304]) + greedy walk.
        self.encode_nvfp4(
            b,
            &self.selector_proj,
            Arg::BufferOffset(&self.s.x, 4 * h),
            Arg::Buffer(&self.s.hp),
            slots,
            c.selector_rank,
        )?;
        note(b, "df2_nvfp4_gemm")?;
        let p_walk = Words::new()
            .u(slots)
            .u(c.selector_rank)
            .u(c.selector_top_k)
            .u(c.vocab_size)
            .f(self.softcap);
        go(
            b,
            &self.pipes.walk,
            [1, 1, 1],
            u32_of(c.selector_rank)?,
            &[
                Arg::Buffer(&self.s.uv),
                Arg::Buffer(&self.s.ui),
                Arg::Buffer(&self.s.hp),
                Arg::Buffer(&self.pred_codebook),
                Arg::Buffer(&self.succ_codebook),
                Arg::Buffer(&self.s.seq),
                pw(&p_walk),
            ],
        )?;
        note(b, "df2_walk")?;
        Ok(())
    }

    /// Draft one complete block `[pending, d0, d1, d2, d3, d4, d5, d6]` at
    /// `anchor` in a single Metal command buffer.
    ///
    /// # Errors
    ///
    /// Shape or Metal dispatch errors as [`Refusal`].
    pub fn draft_block(
        &mut self,
        engine: &Inkling2MetalEngine,
        pending: u32,
        anchor: usize,
    ) -> Result<(Vec<u32>, f64), Refusal> {
        self.absorb_and_draft_block(engine, None, pending, anchor)
    }

    /// Optionally absorb `pending_absorb` (`(pos0, rows)`, `rows <= block_size`)
    /// from `engine`'s last pass AND draft the next block at `anchor` inside ONE
    /// Metal command buffer (eliminates 1 GPU->CPU sync per speculation round).
    ///
    /// # Errors
    ///
    /// Shape or Metal dispatch errors as [`Refusal`].
    pub fn absorb_and_draft_block(
        &mut self,
        engine: &Inkling2MetalEngine,
        pending_absorb: Option<(usize, usize)>,
        pending: u32,
        anchor: usize,
    ) -> Result<(Vec<u32>, f64), Refusal> {
        self.absorb_and_draft_slots(
            engine,
            pending_absorb,
            pending,
            anchor,
            self.cfg.draft_slots(),
        )
    }

    /// Like [`Self::absorb_and_draft_block`], but only runs the 32K shortlist
    /// head, top-k, selector projection, and greedy walk on the first
    /// `want_slots` (`1..=draft_slots`) positions. Because the walk is greedy
    /// left-to-right, the returned `[pending, d0..d_{slots-1}]` prefix matches
    /// drafting all slots and slicing.
    ///
    /// # Errors
    ///
    /// Shape or Metal dispatch errors as [`Refusal`].
    pub fn absorb_and_draft_slots(
        &mut self,
        engine: &Inkling2MetalEngine,
        pending_absorb: Option<(usize, usize)>,
        pending: u32,
        anchor: usize,
        want_slots: usize,
    ) -> Result<(Vec<u32>, f64), Refusal> {
        let n = self.cfg.block_size;
        let slots = want_slots.clamp(1, self.cfg.draft_slots());
        let mut ids = vec![self.cfg.mask_token_id; n];
        ids[0] = pending;
        let id_bytes: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.s.ids.upload(&id_bytes)?;
        self.s.seq.upload(&pending.to_le_bytes())?;

        let mut b = engine.device().batch()?;
        if let Some((abs_pos0, abs_rows)) = pending_absorb
            && abs_rows > 0
        {
            if abs_rows > n {
                return Err(bad(format!("absorb_and_draft_block rows {abs_rows} > {n}")));
            }
            self.encode_absorb_chunk(&mut b, engine, abs_pos0, 0, abs_rows)?;
            self.ctx_len = abs_pos0 + abs_rows;
        }
        self.encode_draft_block(&mut b, engine, anchor, slots, None)?;
        let gpu_s = b.finish()?;
        let seq = read_u32(&self.s.seq, 0, 1 + slots)?;
        Ok((seq, gpu_s))
    }

    /// Profile one `DFlash2` draft round per kernel `(name, seconds, dispatches)`,
    /// sorted slowest-first.
    ///
    /// # Errors
    ///
    /// Shape or Metal dispatch errors as [`Refusal`].
    pub fn profile_round(
        &mut self,
        engine: &Inkling2MetalEngine,
        pending: u32,
        anchor: usize,
    ) -> Result<Vec<(&'static str, f64, usize)>, Refusal> {
        let n = self.cfg.block_size;
        let mut ids = vec![self.cfg.mask_token_id; n];
        ids[0] = pending;
        let id_bytes: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.s.ids.upload(&id_bytes)?;
        self.s.seq.upload(&pending.to_le_bytes())?;

        let mut names = Vec::new();
        let mut b = engine.device().batch()?;
        self.encode_draft_block(
            &mut b,
            engine,
            anchor,
            self.cfg.draft_slots(),
            Some(&mut names),
        )?;
        let times = b.finish_each()?;
        let mut by: BTreeMap<&'static str, (f64, usize)> = BTreeMap::new();
        for (&name, &t) in names.iter().zip(&times) {
            let e = by.entry(name).or_insert((0.0, 0));
            e.0 += t;
            e.1 += 1;
        }
        let mut out: Vec<(&'static str, f64, usize)> =
            by.into_iter().map(|(k, (s, c))| (k, s, c)).collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1));
        Ok(out)
    }
}

/// Prefill `prompt` on `engine` and absorb ONLY the tokens within `drafter`'s
/// sliding window (`O(1)` absorb work even at `64K`–`1M` context), skipping
/// earlier tokens. Returns the first greedy token after the prompt.
///
/// # Errors
///
/// `Shape` when engine and drafter positions differ; as forward/absorb.
pub fn prefill_dflash2(
    engine: &mut Inkling2MetalEngine,
    drafter: &mut MetalDFlash2Drafter,
    prompt: &[u32],
) -> Result<Option<u32>, Refusal> {
    if engine.pos() != drafter.position() {
        return Err(bad(format!(
            "engine at {} and dflash2 at {}",
            engine.pos(),
            drafter.position()
        )));
    }
    let end = engine.pos() + prompt.len();
    let keep_from = end.saturating_sub(drafter.context_rows());
    let mut next = None;
    for chunk in prompt.chunks(engine.max_rows()) {
        let p0 = engine.pos();
        next = engine.forward(chunk, false)?.tokens.first().copied();
        let lo = keep_from.max(p0);
        let hi = p0 + chunk.len();
        if drafter.position() < lo {
            drafter.skip(lo - drafter.position());
        }
        if lo < hi {
            drafter.absorb_from_engine(engine, lo, lo - p0, hi - lo)?;
        }
    }
    Ok(next)
}

/// Lossless greedy speculative decoding with [`MetalDFlash2Drafter`] using
/// either a fixed draft length or [`DraftLen::Adaptive`] via [`DraftModel`].
/// Every kept token equals plain greedy decoding's token at that position.
///
/// # Errors
///
/// As engine forward/rewind and drafter draft/absorb.
pub fn speculate_dflash2(
    (engine, drafter): (&mut Inkling2MetalEngine, &mut MetalDFlash2Drafter),
    anchor: u32,
    (max, len): (usize, DraftLen),
    model: &mut DraftModel,
    eos: &dyn Fn(u32) -> bool,
    each: &mut dyn FnMut(&[u32]) -> bool,
) -> Result<(Vec<u32>, SpecStats), Refusal> {
    let mut st = SpecStats::default();
    let mut out: Vec<u32> = Vec::new();
    let max_draft = drafter.config().draft_slots();
    let mut pending = anchor;
    let mut pos = engine.pos();
    // Deferred absorb `(prev_pos, prev_keep)` from the previous target pass,
    // fused into the next round's `draft_block` command buffer (1 CB/round!).
    let mut pending_absorb: Option<(usize, usize)> = None;

    loop {
        out.push(pending);
        if !each(&[pending]) || eos(pending) || out.len() >= max {
            break;
        }
        let room = (max - out.len()).saturating_sub(1);
        let n = match len {
            DraftLen::Fixed(k) => k,
            DraftLen::Adaptive { max: m } => model.choose(m),
        }
        .min(room)
        .min(max_draft);

        if n == 0 {
            if let Some((ap, ak)) = pending_absorb.take() {
                let t_abs = Instant::now();
                drafter.absorb_from_engine(engine, ap, 0, ak)?;
                st.flush_s += t_abs.elapsed().as_secs_f64();
            }
            let t = Instant::now();
            let step = engine.forward(&[pending], false)?;
            let vs = t.elapsed().as_secs_f64();
            pending_absorb = Some((pos, 1));
            pos += 1;
            st.rounds += 1;
            st.plain += 1;
            st.by_len[0] += 1;
            st.verify_s += vs;
            model.record_step(vs);
            pending = *step
                .tokens
                .first()
                .ok_or_else(|| bad("plain step without token"))?;
            continue;
        }

        let t_draft = Instant::now();
        let (full_block, _) =
            drafter.absorb_and_draft_slots(engine, pending_absorb.take(), pending, pos, n)?;
        let ds = t_draft.elapsed().as_secs_f64();
        let cand_len = (1 + n).min(full_block.len());
        let block = &full_block[..cand_len];

        let t_ver = Instant::now();
        let step = engine.forward(block, true)?;
        let vs = t_ver.elapsed().as_secs_f64();

        let mut accepted = 0_usize;
        for j in 0..block.len().saturating_sub(1) {
            if block[1 + j] == step.tokens[j] {
                accepted += 1;
            } else {
                break;
            }
        }
        let bonus = *step
            .tokens
            .get(accepted)
            .ok_or_else(|| bad("verify pass without bonus token"))?;
        let keep = accepted + 1;

        if keep < block.len() {
            engine.rewind(keep)?;
        }
        pending_absorb = Some((pos, keep));
        pos += keep;

        let drafted_n = block.len() - 1;
        st.rounds += 1;
        st.drafted += drafted_n;
        st.accepted += accepted;
        st.draft_s += ds;
        st.verify_s += vs;
        if drafted_n < st.by_len.len() {
            st.by_len[drafted_n] += 1;
        }
        model.record(drafted_n, accepted, ds, vs);

        let mut stop = false;
        for &t in &block[1..=accepted] {
            out.push(t);
            if !each(&[t]) || eos(t) || out.len() >= max {
                stop = true;
                break;
            }
        }
        if stop {
            break;
        }
        pending = bonus;
    }

    if let Some((ap, ak)) = pending_absorb.take() {
        let t_abs = Instant::now();
        drafter.absorb_from_engine(engine, ap, 0, ak)?;
        st.flush_s += t_abs.elapsed().as_secs_f64();
    }
    Ok((out, st))
}

/// Lossless guided (`json_schema`) speculative decoding with
/// [`MetalDFlash2Drafter`]: produces the exact token sequence of step-by-step
/// [`AnswerGuide::pick`], using forced schema drafts when available and
/// `DFlash2` drafts otherwise.
///
/// # Errors
///
/// As engine forward/rewind/logits and drafter draft/absorb.
pub fn speculate_guided_dflash2(
    (engine, drafter): (&mut Inkling2MetalEngine, &mut MetalDFlash2Drafter),
    first: u32,
    (max, len): (usize, DraftLen),
    (guide, vocab): (&mut AnswerGuide, &VocabIndex),
    model: &mut DraftModel,
    eos: &dyn Fn(u32) -> bool,
    each: &mut dyn FnMut(&[u32]) -> bool,
) -> Result<(Vec<u32>, GuidedStats), Refusal> {
    let mut st = GuidedStats::default();
    let mut out: Vec<u32> = Vec::new();
    let mut sg = SpeculativeGuide::new(guide.clone());
    let none = || bad("no token the schema allows");
    let max_draft = drafter.config().draft_slots();

    let mut pending = if sg.take(first, vocab) {
        first
    } else {
        st.readbacks += 1;
        sg.pick_fast(&engine.logits(0)?, vocab).ok_or_else(none)?
    };
    let mut pos = engine.pos();
    let mut pending_absorb: Option<(usize, usize)> = None;

    loop {
        out.push(pending);
        if !each(&[pending]) || eos(pending) || out.len() >= max {
            break;
        }
        let room = (max - out.len()).saturating_sub(1).min(max_draft);
        let forced = sg.forced_draft_tokens(vocab, room);
        let (draft, drafted_n, ds) = if forced.is_empty() {
            let n = match len {
                DraftLen::Fixed(k) => k,
                DraftLen::Adaptive { max: m } => model.choose(m),
            }
            .min(room);
            if n == 0 {
                if let Some((ap, ak)) = pending_absorb.take() {
                    drafter.absorb_from_engine(engine, ap, 0, ak)?;
                }
                (Vec::new(), 0_usize, 0.0_f64)
            } else {
                let t_d = Instant::now();
                let (full_block, _) = drafter.absorb_and_draft_slots(
                    engine,
                    pending_absorb.take(),
                    pending,
                    pos,
                    n,
                )?;
                let d_s = t_d.elapsed().as_secs_f64();
                let take_n = n.min(full_block.len().saturating_sub(1));
                let mut guess = full_block[1..=take_n].to_vec();
                guess.truncate(sg.check_draft_tokens(&guess, vocab));
                (guess, take_n, d_s)
            }
        } else {
            if let Some((ap, ak)) = pending_absorb.take() {
                drafter.absorb_from_engine(engine, ap, 0, ak)?;
            }
            st.forced_rounds += 1;
            (forced, 0_usize, 0.0_f64)
        };

        let mut rows = Vec::with_capacity(1 + draft.len());
        rows.push(pending);
        rows.extend_from_slice(&draft);
        let t_v = Instant::now();
        let pass = engine.forward(&rows, true)?;
        let vs = t_v.elapsed().as_secs_f64();

        let mut j = 0_usize;
        let mut stop = false;
        let chosen = loop {
            let tok = *pass
                .tokens
                .get(j)
                .ok_or_else(|| bad("guided pass without token"))?;
            let c = if sg.take(tok, vocab) {
                tok
            } else {
                st.readbacks += 1;
                sg.pick_fast(&engine.logits(j)?, vocab).ok_or_else(none)?
            };
            if draft.get(j) == Some(&c) {
                j += 1;
                out.push(c);
                if !each(&[c]) || eos(c) || out.len() >= max {
                    stop = true;
                    break c;
                }
                continue;
            }
            break c;
        };
        let keep = 1 + j;
        if keep < rows.len() {
            engine.rewind(keep)?;
        }
        pending_absorb = Some((pos, keep));
        pos += keep;

        st.rounds += 1;
        st.drafted += draft.len();
        st.accepted += j;
        if drafted_n > 0 {
            model.record_verified((drafted_n, draft.len()), j, ds, vs);
        } else if draft.is_empty() {
            model.record_step(vs);
        }
        if stop {
            break;
        }
        pending = chosen;
    }

    if let Some((ap, ak)) = pending_absorb.take() {
        drafter.absorb_from_engine(engine, ap, 0, ak)?;
    }
    *guide = sg.into_guide();
    Ok((out, st))
}
