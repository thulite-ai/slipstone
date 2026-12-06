//! Inkling 2 Mini's `inkling2v` vision tower on Metal: the forward pass of
//! [`super::super::vision::encode_cpu`] (`mtmd_graph_inkling2v`) in the
//! kernels of [`super::msl_vision`], every product on the f32 SIMD-group
//! matrices with the file's bf16 weights widened exactly.
//!
//! The `mmproj` GGUF is read and checked tensor by tensor by
//! [`MmprojWeights::load_gguf`] (its spec, shapes and finiteness), then its
//! tensors are uploaded: each block's Q, K and V rows fused into one
//! product, the patch embedding's rows padded to whole 32-value steps. An
//! image ([`PreprocessedImage`]) is encoded in one command batch: the patch
//! embedding with the learned positions resized on the host (ggml's
//! bilinear `upscale`, half-pixel centres) and the class token first,
//! `v.pre_ln`, then per block `ln1`, the fused projection, the 2D `RoPE`
//! (angles stepped in f32 on the host as ggml's cache does), attention in
//! chunks of query rows (scores, softmax, probabilities by the transposed
//! values; the chunk sized to share the FFN's buffer), the output scaled by
//! `ls1` and added, `ln2`, the erf-GELU FFN scaled by `ls2` and added; then
//! the `m x m` merge, `mm.1`, erf-GELU and `mm.2`.
#![forbid(unsafe_code)]
#![allow(
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    clippy::integer_division,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    reason = "the reference's one-letter names; one command batch for the whole tower; sizes bounded by the checked spec and image: widths at most 8192, patches at most \
              2^14 + 1 by the image-token limit, every division exact or meant to floor"
)]

use std::fs::File;
use std::io::{BufReader, Read, Seek};
use std::path::Path;
use std::time::Instant;

use super::super::vision::{
    INKLING2V_ROPE_BASE, MmprojWeights, PreprocessedImage, VisionRefusal, VisionSpec,
};
use super::super::weights::GgufFile;
use super::engine::put_f32;
use super::{Words, msl, msl_vision};
use crate::Refusal;
use crate::ffi::metal::{Arg, Buffer, CommandBatch, Device, MetalLibrary, Pipeline, RawDispatch};

fn bad(detail: impl Into<String>) -> Refusal {
    super::super::shape("metal vision", detail)
}

fn vis(e: &VisionRefusal) -> Refusal {
    bad(e.to_string())
}

/// The widest tower row the layer norm takes (16 values a thread).
const NORM_WIDTH_MAX: usize = 16 * 256;

/// The tower's pipelines.
#[derive(Debug)]
pub(crate) struct VsPipes {
    pub(crate) gemm_bf16: Pipeline,
    pub(crate) gemm_f32: Pipeline,
    pub(crate) norm: Pipeline,
    pub(crate) qkv: Pipeline,
    pub(crate) softmax: Pipeline,
    pub(crate) merge: Pipeline,
}

impl VsPipes {
    pub(crate) fn load(dev: &Device) -> Result<VsPipes, Refusal> {
        let src = format!("{}{}", msl::SOURCE, msl_vision::VISION_SOURCE);
        let lib: MetalLibrary = dev.library(&src, msl::MSL_LANGUAGE)?;
        let p = |n: &'static str| lib.raw_pipeline(n);
        Ok(VsPipes {
            gemm_bf16: p("vs_gemm_bf16")?,
            gemm_f32: p("vs_gemm_f32")?,
            norm: p("vs_layer_norm")?,
            qkv: p("vs_qkv_post")?,
            softmax: p("vs_softmax")?,
            merge: p("vs_merge")?,
        })
    }
}

/// A product's epilogue (`VsGemmP.mode`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Epilogue {
    /// `y = alpha acc + bias`.
    Store,
    /// `y = gelu(alpha acc + bias)`.
    Gelu,
    /// `y += (alpha acc + bias) aux[n]`.
    Residual,
    /// `y = alpha acc + bias + aux[m y_stride + n]`.
    AddRows,
}

/// `VsGemmP`: `(rows, k, nb)`, `(x_stride, y_stride)`, the batch strides
/// `(w_z, x_z, y_z)`, the epilogue, a bias, `alpha`.
#[must_use]
pub fn p_gemm(
    (rows, k, nb): (usize, usize, usize),
    (x_stride, y_stride): (usize, usize),
    (w_z, x_z, y_z): (usize, usize, usize),
    (mode, has_bias, alpha): (Epilogue, bool, f32),
) -> Words {
    let mode = match mode {
        Epilogue::Store => 0,
        Epilogue::Gelu => 1,
        Epilogue::Residual => 2,
        Epilogue::AddRows => 3,
    };
    Words::new()
        .u(rows)
        .u(k)
        .u(nb)
        .u(x_stride)
        .u(y_stride)
        .u(w_z)
        .u(x_z)
        .u(y_z)
        .u(mode)
        .u(usize::from(has_bias))
        .f(alpha)
}

/// `VsNormP`.
#[must_use]
pub fn p_norm(d: usize, rows: usize, eps: f32) -> Words {
    Words::new().u(d).u(rows).f(eps)
}

/// `VsQkvP`.
#[must_use]
pub fn p_qkv(d: usize, heads: usize, n: usize, n_pad: usize, pairs: usize) -> Words {
    Words::new().u(d).u(heads).u(n).u(n_pad).u(pairs)
}

/// `VsSoftP`.
#[must_use]
pub fn p_soft(n: usize, n_pad: usize, rows: usize, head_stride: usize) -> Words {
    Words::new().u(n).u(n_pad).u(rows).u(head_stride)
}

/// `VsMergeP`.
#[must_use]
pub fn p_merge(d: usize, gw: usize, mw: usize, m: usize, tokens: usize) -> Words {
    Words::new().u(d).u(gw).u(mw).u(m).u(tokens)
}

/// ggml's normal-mode `RoPE` angles for one half of a head of `hd`: per
/// position `0 ..= max_pos`, the `hd / 4` pairs' `(cos, sin)`, each angle
/// stepped `theta *= base^(-2 / (hd / 2))` in f32 from `pos`, as the host
/// reference.
#[must_use]
pub fn rope_table(hd: usize, max_pos: usize) -> Vec<f32> {
    let n_dims = hd / 2;
    let theta_scale = INKLING2V_ROPE_BASE.powf(-2.0 / n_dims as f32);
    let mut out = Vec::with_capacity((max_pos + 1) * n_dims);
    for pos in 0..=max_pos {
        let mut theta = pos as f32;
        for _ in (0..n_dims).step_by(2) {
            let (s, c) = theta.sin_cos();
            out.push(c);
            out.push(s);
            theta *= theta_scale;
        }
    }
    out
}

/// The learned position table (`side x side` rows of `d`) resized to `gw x
/// gh` as ggml's bilinear `upscale` (half-pixel centres, edges clamped), or
/// as is when the grid is the table's: the host reference's rule.
#[must_use]
pub fn positions(table: &[f32], side: usize, d: usize, gw: usize, gh: usize) -> Vec<f32> {
    if gw == side && gh == side {
        return table.to_vec();
    }
    let sf0 = gw as f32 / side as f32;
    let sf1 = gh as f32 / side as f32;
    let last = side as i64 - 1;
    let at = |x: i64, y: i64| (x as usize + side * y as usize) * d;
    let mut out = vec![0.0_f32; gw * gh * d];
    for i1 in 0..gh {
        let y = (i1 as f32 + 0.5) / sf1 - 0.5;
        let y0 = (y.floor() as i64).clamp(0, last);
        let below = (y.floor() as i64 + 1).clamp(0, last);
        let dy = (y - y0 as f32).clamp(0.0, 1.0);
        for i0 in 0..gw {
            let x = (i0 as f32 + 0.5) / sf0 - 0.5;
            let left = (x.floor() as i64).clamp(0, last);
            let right = (x.floor() as i64 + 1).clamp(0, last);
            let dx = (x - left as f32).clamp(0.0, 1.0);
            let (pa, pb, pc, pd) = (
                at(left, y0),
                at(right, y0),
                at(left, below),
                at(right, below),
            );
            let dst = (i0 + gw * i1) * d;
            for e in 0..d {
                let (a, b, c, dd) = (table[pa + e], table[pb + e], table[pc + e], table[pd + e]);
                out[dst + e] = a * (1.0 - dx) * (1.0 - dy)
                    + b * dx * (1.0 - dy)
                    + c * (1.0 - dx) * dy
                    + dd * dx * dy;
            }
        }
    }
    out
}

#[derive(Debug)]
struct VsBlock {
    ln1: (Buffer, Buffer),
    ln2: (Buffer, Buffer),
    ls1: Buffer,
    ls2: Buffer,
    qkv: Buffer,
    qkv_b: Buffer,
    out: Buffer,
    out_b: Buffer,
    up: Buffer,
    up_b: Buffer,
    down: Buffer,
    down_b: Buffer,
}

/// The per-image buffers, kept for the largest image so far.
#[derive(Debug)]
struct VsScratch {
    n_pad: usize,
    x: Buffer,
    h: Buffer,
    qkv: Buffer,
    q: Buffer,
    k: Buffer,
    vt: Buffer,
    attn: Buffer,
    f: Buffer,
    patches: Buffer,
    pos_rows: Buffer,
    pos: Buffer,
    table: Buffer,
    merged: Buffer,
    hidden: Buffer,
    out: Buffer,
}

/// An image's embeddings from the Metal tower.
#[derive(Clone, Debug, PartialEq)]
pub struct MetalVisionEmbeddings {
    /// Image tokens (after the merge).
    pub tokens: usize,
    /// Each token's width (the language model's embedding).
    pub dim: usize,
    /// `tokens x dim` values, row-major.
    pub values: Vec<f32>,
    /// The command batch's GPU seconds.
    pub gpu_seconds: f64,
    /// Wall seconds, host preparation and read-back included.
    pub wall_seconds: f64,
}

/// The `inkling2v` tower on the GPU.
#[derive(Debug)]
pub struct MetalVision {
    k: VsPipes,
    spec: VisionSpec,
    hidden: usize,
    k_patch: usize,
    patch_w: Buffer,
    patch_b: Option<Buffer>,
    class_row: Vec<f32>,
    position: Vec<f32>,
    pre_ln: (Buffer, Buffer),
    blocks: Vec<VsBlock>,
    mm1: Buffer,
    mm1_b: Option<Buffer>,
    mm2: Buffer,
    mm2_b: Option<Buffer>,
    scratch: Option<VsScratch>,
    uploaded: usize,
}

/// Uploads counted.
struct Uploads<'d> {
    dev: &'d Device,
    bytes: usize,
}

impl Uploads<'_> {
    fn floats(&mut self, v: &[f32]) -> Result<Buffer, Refusal> {
        self.bytes += 4 * v.len();
        put_f32(self.dev, v)
    }

    fn tensor<R: Read + Seek>(
        &mut self,
        f: &mut GgufFile<R>,
        name: &str,
    ) -> Result<Buffer, Refusal> {
        let v = f.read_f32(name).map_err(Refusal::from)?;
        self.floats(&v)
    }

    fn optional<R: Read + Seek>(
        &mut self,
        f: &mut GgufFile<R>,
        name: &str,
    ) -> Result<Option<Buffer>, Refusal> {
        if f.tensor(name).is_ok() {
            self.tensor(f, name).map(Some)
        } else {
            Ok(None)
        }
    }

    /// bf16 tensors' bytes as they are, concatenated (rows after rows).
    fn bf16<R: Read + Seek>(
        &mut self,
        f: &mut GgufFile<R>,
        names: &[String],
    ) -> Result<Buffer, Refusal> {
        let mut bytes = Vec::new();
        for n in names {
            bytes.extend_from_slice(&f.read_tensor_bytes(n).map_err(Refusal::from)?);
        }
        let b = self.dev.buffer(bytes.len().max(4))?;
        b.upload(&bytes)?;
        self.bytes += bytes.len();
        Ok(b)
    }
}

impl MetalVision {
    /// The tower from an `mmproj` GGUF at `path`.
    ///
    /// # Errors
    ///
    /// As [`MetalVision::load_gguf`] and the file's opening.
    pub fn open(dev: &Device, path: &Path) -> Result<MetalVision, Refusal> {
        let mut f: GgufFile<BufReader<File>> = GgufFile::open(path).map_err(Refusal::from)?;
        MetalVision::load_gguf(dev, &mut f)
    }

    /// The tower from an `mmproj` GGUF: checked whole by
    /// [`MmprojWeights::load_gguf`], then uploaded.
    ///
    /// # Errors
    ///
    /// `Shape` for a file the host reader refuses, a head width the
    /// kernels do not take (a multiple of 32 up to 256) or a width past
    /// [`NORM_WIDTH_MAX`]; as the uploads and the library.
    pub fn load_gguf<R: Read + Seek>(
        dev: &Device,
        f: &mut GgufFile<R>,
    ) -> Result<MetalVision, Refusal> {
        let host = MmprojWeights::load_gguf(f).map_err(|e| vis(&e))?;
        let spec = host.spec().clone();
        drop(host);
        let (d, hd) = (spec.embed_dim, spec.head_dim());
        if !hd.is_multiple_of(32) || hd > 256 || d > NORM_WIDTH_MAX || spec.ffn_dim > NORM_WIDTH_MAX
        {
            return Err(bad(format!(
                "a tower of width {d}, heads of {hd}, FFN {}",
                spec.ffn_dim
            )));
        }
        let (hidden, merged_k) = f.tensor("mm.1.weight").map_err(Refusal::from)?.matrix();
        let hidden = hidden as usize;
        if merged_k as usize != d * spec.spatial_merge * spec.spatial_merge
            || !hidden.is_multiple_of(32)
            || !spec.ffn_dim.is_multiple_of(32)
        {
            return Err(bad(format!("mm.1 of {hidden} x {merged_k}")));
        }
        let k = VsPipes::load(dev)?;
        let mut up = Uploads { dev, bytes: 0 };
        let per = spec.patch_values();
        let k_patch = per.div_ceil(32) * 32;
        let raw = f.read_f32("v.patch_embd.weight").map_err(Refusal::from)?;
        let mut padded = vec![0.0_f32; d * k_patch];
        for e in 0..d {
            padded[e * k_patch..e * k_patch + per].copy_from_slice(&raw[e * per..(e + 1) * per]);
        }
        let patch_w = up.floats(&padded)?;
        let patch_b = up.optional(f, "v.patch_embd.bias")?;
        let class: Vec<f32> = f.read_f32("v.class_embd").map_err(Refusal::from)?;
        let class_pos = f
            .read_f32("v.class_position_embd.weight")
            .map_err(Refusal::from)?;
        let class_row: Vec<f32> = class.iter().zip(&class_pos).map(|(a, b)| a + b).collect();
        let position = f
            .read_f32("v.position_embd.weight")
            .map_err(Refusal::from)?;
        let pre_ln = (
            up.tensor(f, "v.pre_ln.weight")?,
            up.tensor(f, "v.pre_ln.bias")?,
        );
        let mut blocks = Vec::with_capacity(spec.blocks);
        for b in 0..spec.blocks {
            let n = |s: &str| format!("v.blk.{b}.{s}");
            let mut qkv_b = Vec::with_capacity(3 * d);
            for s in ["attn_q.bias", "attn_k.bias", "attn_v.bias"] {
                qkv_b.extend_from_slice(&f.read_f32(&n(s)).map_err(Refusal::from)?);
            }
            blocks.push(VsBlock {
                ln1: (
                    up.tensor(f, &n("ln1.weight"))?,
                    up.tensor(f, &n("ln1.bias"))?,
                ),
                ln2: (
                    up.tensor(f, &n("ln2.weight"))?,
                    up.tensor(f, &n("ln2.bias"))?,
                ),
                ls1: up.tensor(f, &n("ls1.weight"))?,
                ls2: up.tensor(f, &n("ls2.weight"))?,
                qkv: up.bf16(
                    f,
                    &[n("attn_q.weight"), n("attn_k.weight"), n("attn_v.weight")],
                )?,
                qkv_b: up.floats(&qkv_b)?,
                out: up.bf16(f, &[n("attn_out.weight")])?,
                out_b: up.tensor(f, &n("attn_out.bias"))?,
                up: up.bf16(f, &[n("ffn_up.weight")])?,
                up_b: up.tensor(f, &n("ffn_up.bias"))?,
                down: up.bf16(f, &[n("ffn_down.weight")])?,
                down_b: up.tensor(f, &n("ffn_down.bias"))?,
            });
        }
        let mm1 = up.bf16(f, &["mm.1.weight".to_owned()])?;
        let mm1_b = up.optional(f, "mm.1.bias")?;
        let mm2 = up.bf16(f, &["mm.2.weight".to_owned()])?;
        let mm2_b = up.optional(f, "mm.2.bias")?;
        let uploaded = up.bytes;
        Ok(MetalVision {
            k,
            spec,
            hidden,
            k_patch,
            patch_w,
            patch_b,
            class_row,
            position,
            pre_ln,
            blocks,
            mm1,
            mm1_b,
            mm2,
            mm2_b,
            scratch: None,
            uploaded,
        })
    }

    /// The tower's spec.
    #[must_use]
    pub const fn spec(&self) -> &VisionSpec {
        &self.spec
    }

    /// Bytes of weights uploaded.
    #[must_use]
    pub const fn uploaded(&self) -> usize {
        self.uploaded
    }

    /// The attention chunk's query rows: the FFN's buffer (`n_pad x ffn`)
    /// holds every head's scores for them.
    fn chunk_rows(&self) -> usize {
        ((self.spec.ffn_dim / self.spec.heads) / 32 * 32).max(32)
    }

    fn scratch(&mut self, dev: &Device, n: usize) -> Result<(), Refusal> {
        let n_pad = n.div_ceil(32) * 32;
        if self.scratch.as_ref().is_some_and(|s| s.n_pad >= n_pad) {
            return Ok(());
        }
        let s = &self.spec;
        let (d, m2) = (s.embed_dim, s.spatial_merge * s.spatial_merge);
        let f_len = (n_pad * s.ffn_dim).max(s.heads * self.chunk_rows() * n_pad);
        let fl = |len: usize| -> Result<Buffer, Refusal> {
            let b = dev.buffer(4 * len.max(1))?;
            b.zero()?;
            Ok(b)
        };
        // Merged tokens are at most the patches (n - 1) over m^2.
        let max_tokens = (n_pad / m2).max(1);
        let max_pos = n_pad + 1;
        self.scratch = Some(VsScratch {
            n_pad,
            x: fl(n_pad * d)?,
            h: fl(n_pad * d)?,
            qkv: fl(n_pad * 3 * d)?,
            q: fl(n_pad * d)?,
            k: fl(n_pad * d)?,
            vt: fl(n_pad * d)?,
            attn: fl(n_pad * d)?,
            f: fl(f_len)?,
            patches: fl(n_pad * self.k_patch)?,
            pos_rows: fl(n_pad * d)?,
            pos: fl(2 * n_pad)?,
            table: fl((max_pos + 1) * s.head_dim() / 2)?,
            merged: fl(max_tokens * m2 * d)?,
            hidden: fl(max_tokens * self.hidden)?,
            out: fl(max_tokens * s.projection_dim)?,
        });
        Ok(())
    }

    /// `img`'s embeddings (`tokens x projection_dim`).
    ///
    /// # Errors
    ///
    /// `Shape` when `img` was preprocessed for another patch size or merge
    /// or its grid is not whole merge windows; as the command batch.
    pub fn encode(
        &mut self,
        dev: &Device,
        img: &PreprocessedImage,
    ) -> Result<MetalVisionEmbeddings, Refusal> {
        let t0 = Instant::now();
        let spec = self.spec.clone();
        let (gw, gh, m) = (img.grid_w(), img.grid_h(), spec.spatial_merge);
        if img.patches().len() != img.patch_count() * spec.patch_values()
            || gw == 0
            || gh == 0
            || !gw.is_multiple_of(m)
            || !gh.is_multiple_of(m)
            || img.width() != gw * spec.patch_size
        {
            return Err(bad("an image not preprocessed for this tower"));
        }
        let (d, hd, heads, ffn) = (spec.embed_dim, spec.head_dim(), spec.heads, spec.ffn_dim);
        let np = gw * gh;
        let n = np + 1;
        let (mw, mh) = (gw / m, gh / m);
        let tokens = mw * mh;
        self.scratch(dev, n)?;
        let s = self.scratch.as_ref().ok_or_else(|| bad("no scratch"))?;
        let n_pad = n.div_ceil(32) * 32;
        // The host's parts: the class row, the padded patches, the resized
        // positions, the RoPE table and each token's (column, row).
        s.x.upload(&f32_bytes(&self.class_row))?;
        let per = spec.patch_values();
        let mut padded = vec![0.0_f32; np * self.k_patch];
        for p in 0..np {
            padded[p * self.k_patch..p * self.k_patch + per]
                .copy_from_slice(&img.patches()[p * per..(p + 1) * per]);
        }
        s.patches.upload(&f32_bytes(&padded))?;
        s.pos_rows.upload(&f32_bytes(&positions(
            &self.position,
            spec.position_side(),
            d,
            gw,
            gh,
        )))?;
        s.table
            .upload(&f32_bytes(&rope_table(hd, gw.max(gh) + 1)))?;
        let mut pos = Vec::with_capacity(2 * n);
        pos.extend_from_slice(&[0_u32, 0]);
        for y in 0..gh {
            for c in 0..gw {
                pos.extend_from_slice(&[(c + 1) as u32, (y + 1) as u32]);
            }
        }
        s.pos.upload(
            &pos.iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        )?;
        let k = &self.k;
        let eps = spec.layer_norm_eps;
        let mut b = dev.batch()?;
        // The patch embedding, its bias and positions, from row 1.
        let pg: Shape = (
            (d, self.k_patch, np),
            (self.k_patch, d),
            (0, 0, 0),
            (Epilogue::AddRows, self.patch_b.is_some(), 1.0),
        );
        gemm(
            &mut b,
            &k.gemm_f32,
            (&self.patch_w, Arg::Buffer(&s.patches), at(&s.x, d)),
            (self.patch_b.as_ref().unwrap_or(&s.pos_rows), &s.pos_rows),
            pg,
            1,
        )?;
        norm(&mut b, k, (&s.x, &s.x), &self.pre_ln, (d, n, eps))?;
        let chunk = self.chunk_rows();
        let scale = 1.0 / (hd as f32).sqrt();
        for (bi, blk) in self.blocks.iter().enumerate() {
            norm(&mut b, k, (&s.x, &s.h), &blk.ln1, (d, n, eps))?;
            let pq: Shape = (
                (3 * d, d, n),
                (d, 3 * d),
                (0, 0, 0),
                (Epilogue::Store, true, 1.0),
            );
            gemm(
                &mut b,
                &k.gemm_bf16,
                (&blk.qkv, Arg::Buffer(&s.h), Arg::Buffer(&s.qkv)),
                (&blk.qkv_b, &blk.qkv_b),
                pq,
                1,
            )?;
            let pp = p_qkv(d, heads, n, n_pad, hd / 4);
            go(
                &mut b,
                &k.qkv,
                [heads as u32, n_pad as u32, 1],
                hd as u32,
                &[
                    Arg::Buffer(&s.qkv),
                    Arg::Buffer(&s.pos),
                    Arg::Buffer(&s.table),
                    Arg::Buffer(&s.q),
                    Arg::Buffer(&s.k),
                    Arg::Buffer(&s.vt),
                    Arg::Bytes(pp.bytes()),
                ],
            )?;
            let mut c0 = 0;
            while c0 < n {
                let cr = chunk.min(n - c0);
                let ps: Shape = (
                    (n_pad, hd, cr),
                    (hd, n_pad),
                    (n_pad * hd, n_pad * hd, chunk * n_pad),
                    (Epilogue::Store, false, scale),
                );
                gemm(
                    &mut b,
                    &k.gemm_f32,
                    (&s.k, at(&s.q, c0 * hd), Arg::Buffer(&s.f)),
                    (&s.f, &s.f),
                    ps,
                    heads,
                )?;
                let pm = p_soft(n, n_pad, cr, chunk * n_pad);
                go(
                    &mut b,
                    &k.softmax,
                    [cr as u32, heads as u32, 1],
                    256,
                    &[Arg::Buffer(&s.f), Arg::Bytes(pm.bytes())],
                )?;
                let pv: Shape = (
                    (hd, n_pad, cr),
                    (n_pad, d),
                    (hd * n_pad, chunk * n_pad, hd),
                    (Epilogue::Store, false, 1.0),
                );
                gemm(
                    &mut b,
                    &k.gemm_f32,
                    (&s.vt, Arg::Buffer(&s.f), at(&s.attn, c0 * d)),
                    (&s.f, &s.f),
                    pv,
                    heads,
                )?;
                c0 += cr;
            }
            let po: Shape = (
                (d, d, n),
                (d, d),
                (0, 0, 0),
                (Epilogue::Residual, true, 1.0),
            );
            gemm(
                &mut b,
                &k.gemm_bf16,
                (&blk.out, Arg::Buffer(&s.attn), Arg::Buffer(&s.x)),
                (&blk.out_b, &blk.ls1),
                po,
                1,
            )?;
            norm(&mut b, k, (&s.x, &s.h), &blk.ln2, (d, n, eps))?;
            let pu: Shape = (
                (ffn, d, n),
                (d, ffn),
                (0, 0, 0),
                (Epilogue::Gelu, true, 1.0),
            );
            gemm(
                &mut b,
                &k.gemm_bf16,
                (&blk.up, Arg::Buffer(&s.h), Arg::Buffer(&s.f)),
                (&blk.up_b, &blk.up_b),
                pu,
                1,
            )?;
            let pd: Shape = (
                (d, ffn, n),
                (ffn, d),
                (0, 0, 0),
                (Epilogue::Residual, true, 1.0),
            );
            gemm(
                &mut b,
                &k.gemm_bf16,
                (&blk.down, Arg::Buffer(&s.f), Arg::Buffer(&s.x)),
                (&blk.down_b, &blk.ls2),
                pd,
                1,
            )?;
            if bi % 4 == 3 {
                b.flush()?;
            }
        }
        let pm = p_merge(d, gw, mw, m, tokens);
        go(
            &mut b,
            &k.merge,
            [tokens as u32, (m * m) as u32, 1],
            256,
            &[
                Arg::Buffer(&s.x),
                Arg::Buffer(&s.merged),
                Arg::Bytes(pm.bytes()),
            ],
        )?;
        let wide = d * m * m;
        let p1: Shape = (
            (self.hidden, wide, tokens),
            (wide, self.hidden),
            (0, 0, 0),
            (Epilogue::Gelu, self.mm1_b.is_some(), 1.0),
        );
        let b1 = self.mm1_b.as_ref().unwrap_or(&s.merged);
        gemm(
            &mut b,
            &k.gemm_bf16,
            (&self.mm1, Arg::Buffer(&s.merged), Arg::Buffer(&s.hidden)),
            (b1, b1),
            p1,
            1,
        )?;
        let pdim = spec.projection_dim;
        let p2: Shape = (
            (pdim, self.hidden, tokens),
            (self.hidden, pdim),
            (0, 0, 0),
            (Epilogue::Store, self.mm2_b.is_some(), 1.0),
        );
        let b2 = self.mm2_b.as_ref().unwrap_or(&s.hidden);
        gemm(
            &mut b,
            &k.gemm_bf16,
            (&self.mm2, Arg::Buffer(&s.hidden), Arg::Buffer(&s.out)),
            (b2, b2),
            p2,
            1,
        )?;
        let gpu_seconds = b.finish()?;
        let values = super::engine::read_f32(&s.out, 0, tokens * pdim)?;
        Ok(MetalVisionEmbeddings {
            tokens,
            dim: pdim,
            values,
            gpu_seconds,
            wall_seconds: t0.elapsed().as_secs_f64(),
        })
    }
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// `buf` at float `elems`.
fn at(buf: &Buffer, elems: usize) -> Arg<'_> {
    Arg::BufferOffset(buf, elems * 4)
}

fn go(
    b: &mut CommandBatch<'_>,
    p: &Pipeline,
    grid: [u32; 3],
    block: u32,
    args: &[Arg<'_>],
) -> Result<(), Refusal> {
    b.dispatch(&RawDispatch {
        pipeline: p,
        grid,
        block: [block, 1, 1],
        args,
        threadgroup_mem: &[],
    })
}

/// One product of `(rows, k, nb)`: `(w, x, y)`, `(bias, aux)` (any buffer
/// when unused), its strides and epilogue, `batches` along the grid's third
/// dimension (`VsGemmP`'s batch strides).
/// A product's `p_gemm` arguments.
pub(crate) type Shape = (
    (usize, usize, usize),
    (usize, usize),
    (usize, usize, usize),
    (Epilogue, bool, f32),
);

pub(crate) fn gemm(
    b: &mut CommandBatch<'_>,
    pipe: &Pipeline,
    (w, x, y): (&Buffer, Arg<'_>, Arg<'_>),
    (bias, aux): (&Buffer, &Buffer),
    (shape, strides, z, epi): Shape,
    batches: usize,
) -> Result<(), Refusal> {
    let (rows, _, nb) = shape;
    let p = p_gemm(shape, strides, z, epi);
    go(
        b,
        pipe,
        [
            rows.div_ceil(64) as u32,
            nb.div_ceil(32) as u32,
            batches as u32,
        ],
        128,
        &[
            Arg::Buffer(w),
            x,
            y,
            Arg::Buffer(bias),
            Arg::Buffer(aux),
            Arg::Bytes(p.bytes()),
        ],
    )
}

fn norm(
    b: &mut CommandBatch<'_>,
    k: &VsPipes,
    (x, y): (&Buffer, &Buffer),
    (w, bb): &(Buffer, Buffer),
    (d, rows, eps): (usize, usize, f32),
) -> Result<(), Refusal> {
    let p = p_norm(d, rows, eps);
    go(
        b,
        &k.norm,
        [rows as u32, 1, 1],
        256,
        &[
            Arg::Buffer(x),
            Arg::Buffer(y),
            Arg::Buffer(w),
            Arg::Buffer(bb),
            Arg::Bytes(p.bytes()),
        ],
    )
}
