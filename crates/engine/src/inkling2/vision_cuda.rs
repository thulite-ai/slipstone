//! The `inkling2v` vision tower on the device: [`super::vision::encode_cpu`]'s
//! graph run by Phase 12's kernels ([`super::p12`]), the `mmproj` weights
//! kept in host memory ([`MmprojWeights`], loaded once) and streamed to the
//! device a block at a time while an image is encoded. Nothing stays on
//! the device between images: every buffer but the output rows is dropped
//! when [`VisionCuda::encode`] returns.
//!
//! The order is the CPU encoder's:
//!
//! 1. the patch embedding (an `f32` GEMM, as the file's `f32` weights), the
//!    class row `class_embd + class_position_embd` set first and the
//!    bilinearly resized position table added (the host's [`positions`]);
//! 2. `v.pre_ln`;
//! 3. each block: `ln1`, Q, K and V (one GEMM over the three, with their
//!    biases), the 2D RoPE (the host's angles, exactly the CPU's `f32`
//!    steps), attention, the output projection added times `ls1`, `ln2`,
//!    `ffn_up` with erf-GELU, `ffn_down` added times `ls2`;
//! 4. the class row dropped and each `m x m` window gathered (row-major in
//!    the window), `mm.1` with erf-GELU, `mm.2`.
//!
//! The block GEMMs run on the tensor cores with the activations rounded to
//! bf16 at the product (as ggml's bf16 matmuls round them), so the output
//! is close to the CPU's `f32` one, not equal (`tests12.rs` bounds it).
//!
//! Two weight sets alternate: block `i + 1`'s weights upload while block
//! `i` runs, and a set is written again only after an event shows the
//! block that read it has finished.
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    clippy::cast_precision_loss,
    clippy::integer_division,
    clippy::many_single_char_names,
    reason = "shapes the checked spec and image fix; positions at most the image's tokens; grid halves and merge windows are whole quotients; the CPU encoder's short names"
)]

use std::rc::Rc;
use std::time::Instant;

use super::p12::{ATTN_HEAD_DIM, GemmEpilogue, Inkling2P12Kernels};
use super::vision::{
    Bf16Rows, INKLING2V_ROPE_BASE, MmprojWeights, PreprocessedImage, VisionBlock, VisionEmbeddings,
    positions,
};
use super::{DeviceSlice, shape};
use crate::Refusal;
use crate::ffi::cuda::{Context, Event, Stream};

/// The tower's kernels, loaded once (a server's start).
#[derive(Debug)]
pub struct VisionCuda {
    kernels: Rc<Inkling2P12Kernels>,
}

/// One encode's figures.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VisionStats {
    /// Image tokens (the output rows).
    pub tokens: usize,
    /// Positions through the blocks (the patches and the class row).
    pub positions: usize,
    /// Milliseconds from the call to the output's last row on the device.
    pub total_ms: f64,
    /// Of them, milliseconds the host spent copying weights.
    pub upload_ms: f64,
    /// The device bytes the encode held at its peak (the output's among
    /// them), all but the output freed when it returns.
    pub scratch_bytes: usize,
}

/// One block's weights on the device.
struct BlockSet {
    qkv: DeviceSlice<u16>,
    out: DeviceSlice<u16>,
    up: DeviceSlice<u16>,
    down: DeviceSlice<u16>,
    qkv_b: DeviceSlice<f32>,
    out_b: DeviceSlice<f32>,
    up_b: DeviceSlice<f32>,
    down_b: DeviceSlice<f32>,
    ln1: (DeviceSlice<f32>, DeviceSlice<f32>),
    ln2: (DeviceSlice<f32>, DeviceSlice<f32>),
    ls1: DeviceSlice<f32>,
    ls2: DeviceSlice<f32>,
    /// Recorded after the last launch that reads this set.
    done: Event,
    used: bool,
}

fn bytes_of<T>(n: usize) -> usize {
    n * size_of::<T>()
}

impl BlockSet {
    fn new(ctx: &Context, d: usize, f: usize) -> Result<BlockSet, Refusal> {
        let v = |n: usize| DeviceSlice::<f32>::scratch(ctx, n);
        let m = |n: usize| DeviceSlice::<u16>::scratch(ctx, n);
        Ok(BlockSet {
            qkv: m(3 * d * d)?,
            out: m(d * d)?,
            up: m(f * d)?,
            down: m(d * f)?,
            qkv_b: v(3 * d)?,
            out_b: v(d)?,
            up_b: v(f)?,
            down_b: v(d)?,
            ln1: (v(d)?, v(d)?),
            ln2: (v(d)?, v(d)?),
            ls1: v(d)?,
            ls2: v(d)?,
            done: ctx.event_untimed()?,
            used: false,
        })
    }

    fn bytes(d: usize, f: usize) -> usize {
        bytes_of::<u16>(4 * d * d + 2 * d * f) + bytes_of::<f32>(13 * d + f)
    }

    /// Block `b`'s weights in, once the launches that read this set before
    /// have run.
    fn fill(&mut self, b: &VisionBlock, d: usize) -> Result<(), Refusal> {
        if self.used {
            self.done.synchronize()?;
        }
        let mat = |dst: &DeviceSlice<u16>, off: usize, m: &Bf16Rows| {
            dst.buffer().upload_words(bytes_of::<u16>(off), &m.bits)
        };
        mat(&self.qkv, 0, &b.q)?;
        mat(&self.qkv, d * d, &b.k)?;
        mat(&self.qkv, 2 * d * d, &b.v)?;
        mat(&self.out, 0, &b.out)?;
        mat(&self.up, 0, &b.up)?;
        mat(&self.down, 0, &b.down)?;
        let vec = |dst: &DeviceSlice<f32>, off: usize, v: &[f32]| {
            dst.buffer().upload_words(bytes_of::<f32>(off), v)
        };
        vec(&self.qkv_b, 0, &b.q_b)?;
        vec(&self.qkv_b, d, &b.k_b)?;
        vec(&self.qkv_b, 2 * d, &b.v_b)?;
        vec(&self.out_b, 0, &b.out_b)?;
        vec(&self.up_b, 0, &b.up_b)?;
        vec(&self.down_b, 0, &b.down_b)?;
        vec(&self.ln1.0, 0, &b.ln1_w)?;
        vec(&self.ln1.1, 0, &b.ln1_b)?;
        vec(&self.ln2.0, 0, &b.ln2_w)?;
        vec(&self.ln2.1, 0, &b.ln2_b)?;
        vec(&self.ls1, 0, &b.ls1)?;
        vec(&self.ls2, 0, &b.ls2)?;
        self.used = true;
        Ok(())
    }
}

/// The RoPE angles of every position, as the CPU's [`super::vision`] rope
/// steps them (`f32` products from the position, `sin_cos` each): for
/// token `t` at `(column, row)`, the head's first `hd / 4` pairs by its
/// column and the last `hd / 4` by its row, `(cos, sin)` a pair.
#[must_use]
pub fn rope_table(pos: &[(usize, usize)], hd: usize) -> Vec<f32> {
    let half = hd / 2;
    let theta_scale = INKLING2V_ROPE_BASE.powf(-2.0 / half as f32);
    let mut out = Vec::with_capacity(pos.len() * hd);
    for &(pw, ph) in pos {
        for p in [pw, ph] {
            let mut theta = p as f32;
            for _ in (0..half).step_by(2) {
                let (s, c) = theta.sin_cos();
                out.extend([c, s]);
                theta *= theta_scale;
            }
        }
    }
    out
}

/// The merge's gather: for each merged token (row-major), its `m x m`
/// window's rows in the block output (the class row at 0), row-major in
/// the window.
#[must_use]
pub fn merge_rows(gw: usize, gh: usize, m: usize) -> Vec<u32> {
    let (mw, mh) = (gw / m, gh / m);
    let mut idx = Vec::with_capacity(mw * mh * m * m);
    for ty in 0..mh {
        for tx in 0..mw {
            for dy in 0..m {
                for dx in 0..m {
                    let p = (ty * m + dy) * gw + tx * m + dx;
                    idx.push(u32::try_from(p + 1).unwrap_or(u32::MAX));
                }
            }
        }
    }
    idx
}

impl VisionCuda {
    /// Load the Phase 12 kernels.
    ///
    /// # Errors
    ///
    /// As [`Inkling2P12Kernels::load`].
    pub fn load(ctx: &Context) -> Result<VisionCuda, Refusal> {
        Ok(VisionCuda {
            kernels: Rc::new(Inkling2P12Kernels::load(ctx)?),
        })
    }

    /// The kernels.
    #[must_use]
    pub fn kernels(&self) -> &Inkling2P12Kernels {
        &self.kernels
    }

    /// The kernels, shared (the engine's image rows copy with them:
    /// [`crate::inkling2::engine::Inkling2CudaEngine::set_images`]).
    #[must_use]
    pub fn shared_kernels(&self) -> Rc<Inkling2P12Kernels> {
        Rc::clone(&self.kernels)
    }

    /// The device bytes an encode of an image of `patches` patches holds
    /// at its peak with these weights (a server's check before it tries).
    #[must_use]
    pub fn peak_bytes(w: &MmprojWeights, patches: usize) -> usize {
        let s = &w.spec;
        let (d, f) = (s.embed_dim, s.ffn_dim);
        let m2 = s.spatial_merge * s.spatial_merge;
        let n = patches + 1;
        let tokens = patches / m2.max(1);
        let proj = w.mm2.rows;
        let inner = w.mm1.rows;
        let blocks = bytes_of::<f32>(n * (6 * d + f) + patches * s.patch_values())
            + 2 * BlockSet::bytes(d, f)
            + bytes_of::<f32>(n * ATTN_HEAD_DIM);
        let projector = bytes_of::<f32>(n * d + tokens * (m2 * d + inner))
            + bytes_of::<u16>(inner * w.mm1.k + proj * w.mm2.k)
            + bytes_of::<f32>(inner + proj);
        blocks.max(projector) + bytes_of::<f32>(tokens * proj)
    }

    /// Encode `img` on the device: `[tokens, projection_dim]` `f32` rows
    /// (token-major), left on the device for the language model, and the
    /// encode's figures. Everything else it allocated is freed.
    ///
    /// # Errors
    ///
    /// `Shape` for an image made for another tower, a grid of partial merge
    /// windows, a head width other than 64 or widths the kernels cannot
    /// tile; as the allocations, the copies and the launches.
    #[allow(
        clippy::too_many_lines,
        reason = "the tower's stages in the CPU encoder's order"
    )]
    pub fn encode(
        &self,
        ctx: &Context,
        stream: &Stream,
        w: &MmprojWeights,
        img: &PreprocessedImage,
    ) -> Result<(DeviceSlice<f32>, VisionStats), Refusal> {
        let k = "vision encode";
        let t0 = Instant::now();
        let s = &w.spec;
        let (d, f, heads, eps) = (s.embed_dim, s.ffn_dim, s.heads, s.layer_norm_eps);
        let m = s.spatial_merge;
        let (gw, gh) = (img.grid_w(), img.grid_h());
        if img.patch_size != s.patch_size || img.spatial_merge != m {
            return Err(shape(k, "an image made for another tower"));
        }
        if gw == 0 || gh == 0 || gw % m != 0 || gh % m != 0 {
            return Err(shape(k, "a grid that is not whole merge windows"));
        }
        if s.head_dim() != ATTN_HEAD_DIM || heads * ATTN_HEAD_DIM != d {
            return Err(shape(k, "a head width other than 64"));
        }
        let per = s.patch_values();
        let patches = gw * gh;
        if img.patches.len() != patches * per {
            return Err(shape(k, "the patch values"));
        }
        let n = patches + 1;
        let (mw, mh) = (gw / m, gh / m);
        let tokens = mw * mh;
        let wide = d * m * m;
        let (inner, proj) = (w.mm1.rows, w.mm2.rows);
        if w.mm1.k != wide || w.mm2.k != inner {
            return Err(shape(k, "a projector of another width"));
        }
        let peak = Self::peak_bytes(w, patches);
        let kn = &self.kernels;
        let mut upload_ms = 0.0;
        let timed = |ms: &mut f64, t: Instant| *ms += t.elapsed().as_secs_f64() * 1000.0;

        // The class row and the positions, added to the patch embedding.
        let mut add = Vec::with_capacity(n * d);
        add.extend(w.class_embd.iter().zip(&w.class_pos).map(|(c, p)| c + p));
        add.extend(positions(&w.position, s.position_side(), d, gw, gh));
        let mut pos = Vec::with_capacity(n);
        pos.push((0, 0));
        for y in 0..gh {
            for c in 0..gw {
                pos.push((c + 1, y + 1));
            }
        }
        let t = Instant::now();
        let patch_in = DeviceSlice::upload(ctx, &img.patches)?;
        let patch_w = DeviceSlice::upload(ctx, &w.patch_embd)?;
        let patch_b = match &w.patch_bias {
            Some(b) => Some(DeviceSlice::upload(ctx, b)?),
            None => None,
        };
        let add_dev = DeviceSlice::upload(ctx, &add)?;
        let table = DeviceSlice::upload(ctx, &rope_table(&pos, ATTN_HEAD_DIM))?;
        let pre = (
            DeviceSlice::upload(ctx, &w.pre_ln_w)?,
            DeviceSlice::upload(ctx, &w.pre_ln_b)?,
        );
        timed(&mut upload_ms, t);
        let x = DeviceSlice::<f32>::scratch(ctx, n * d)?;
        let h = DeviceSlice::<f32>::scratch(ctx, n * d)?;
        let qkv = DeviceSlice::<f32>::scratch(ctx, n * 3 * d)?;
        let attn = DeviceSlice::<f32>::scratch(ctx, n * d)?;
        let ff = DeviceSlice::<f32>::scratch(ctx, n * f)?;
        kn.gemm_f32(
            stream,
            &patch_in,
            (&patch_w, patch_b.as_ref()),
            (&x, d, d),
            (patches, d, per),
        )?;
        kn.add_rows(stream, &x, &add_dev, (n * d, d))?;
        kn.layernorm(stream, &x, (&pre.0, &pre.1), &x, (n, d), eps)?;
        drop((patch_in, patch_w, patch_b, add_dev, pre));

        let mut sets = [BlockSet::new(ctx, d, f)?, BlockSet::new(ctx, d, f)?];
        let scale = 1.0 / (ATTN_HEAD_DIM as f32).sqrt();
        for (i, b) in w.blocks.iter().enumerate() {
            let set = &mut sets[i % 2];
            let t = Instant::now();
            set.fill(b, d)?;
            timed(&mut upload_ms, t);
            kn.layernorm(stream, &x, (&set.ln1.0, &set.ln1.1), &h, (n, d), eps)?;
            kn.gemm_bf16(
                stream,
                (&h, d, 0),
                (&set.qkv, Some(&set.qkv_b)),
                (&qkv, 3 * d, 0),
                (n, 3 * d, d),
                (GemmEpilogue::Plain, None),
            )?;
            kn.rope2d(stream, (&qkv, 3 * d, d), &table, (n, heads, ATTN_HEAD_DIM))?;
            kn.attention(stream, (&qkv, 3 * d, d, 2 * d), &attn, (n, heads), scale)?;
            kn.gemm_bf16(
                stream,
                (&attn, d, 0),
                (&set.out, Some(&set.out_b)),
                (&x, d, 0),
                (n, d, d),
                (GemmEpilogue::Residual, Some(&set.ls1)),
            )?;
            kn.layernorm(stream, &x, (&set.ln2.0, &set.ln2.1), &h, (n, d), eps)?;
            kn.gemm_bf16(
                stream,
                (&h, d, 0),
                (&set.up, Some(&set.up_b)),
                (&ff, f, 0),
                (n, f, d),
                (GemmEpilogue::Gelu, None),
            )?;
            kn.gemm_bf16(
                stream,
                (&ff, f, 0),
                (&set.down, Some(&set.down_b)),
                (&x, d, 0),
                (n, d, f),
                (GemmEpilogue::Residual, Some(&set.ls2)),
            )?;
            set.done.record_on(stream)?;
        }
        // The blocks' buffers go before the projector's come.
        stream.synchronize()?;
        drop((sets, h, qkv, attn, ff, table));

        let host_idx = merge_rows(gw, gh, m);
        let t = Instant::now();
        let idx = DeviceSlice::upload(ctx, &host_idx)?;
        let mm1 = DeviceSlice::upload(ctx, &w.mm1.bits)?;
        let mm2 = DeviceSlice::upload(ctx, &w.mm2.bits)?;
        let mm1_b = match &w.mm1_b {
            Some(b) => Some(DeviceSlice::upload(ctx, b)?),
            None => None,
        };
        let mm2_b = match &w.mm2_b {
            Some(b) => Some(DeviceSlice::upload(ctx, b)?),
            None => None,
        };
        timed(&mut upload_ms, t);
        let merged = DeviceSlice::<f32>::scratch(ctx, tokens * wide)?;
        let hidden = DeviceSlice::<f32>::scratch(ctx, tokens * inner)?;
        let out = DeviceSlice::<f32>::scratch(ctx, tokens * proj)?;
        kn.gather_rows(stream, (&x, n), (&idx, &host_idx), &merged, d)?;
        kn.gemm_bf16(
            stream,
            (&merged, wide, 0),
            (&mm1, mm1_b.as_ref()),
            (&hidden, inner, 0),
            (tokens, inner, wide),
            (GemmEpilogue::Gelu, None),
        )?;
        kn.gemm_bf16(
            stream,
            (&hidden, inner, 0),
            (&mm2, mm2_b.as_ref()),
            (&out, proj, 0),
            (tokens, proj, inner),
            (GemmEpilogue::Plain, None),
        )?;
        stream.synchronize()?;
        drop((x, idx, mm1, mm2, mm1_b, mm2_b, merged, hidden));
        let stats = VisionStats {
            tokens,
            positions: n,
            total_ms: t0.elapsed().as_secs_f64() * 1000.0,
            upload_ms,
            scratch_bytes: peak,
        };
        Ok((out, stats))
    }

    /// [`VisionCuda::encode`] read back to the host as the CPU encoder's
    /// [`VisionEmbeddings`] (tests and checks).
    ///
    /// # Errors
    ///
    /// As [`VisionCuda::encode`] and the read.
    pub fn encode_to_host(
        &self,
        ctx: &Context,
        stream: &Stream,
        w: &MmprojWeights,
        img: &PreprocessedImage,
    ) -> Result<(VisionEmbeddings, VisionStats), Refusal> {
        let (out, stats) = self.encode(ctx, stream, w, img)?;
        let values = out.read_on(stream)?;
        Ok((
            VisionEmbeddings {
                merged_w: img.merged_w(),
                merged_h: img.merged_h(),
                dim: w.mm2.rows,
                values,
            },
            stats,
        ))
    }
}
