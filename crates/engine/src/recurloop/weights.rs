//! Deterministic synthetic weights. Nothing here is loaded from a file.
#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    clippy::integer_division,
    clippy::similar_names,
    reason = "synthetic fill is bounded by a validated config"
)]

use super::config::{RecurloopConfig, RecurloopError, mul_usize};
use super::num;

#[derive(Clone, Debug)]
pub(crate) struct HcW {
    pub ln_w: Vec<f32>,
    pub ln_b: Vec<f32>,
    pub static_alpha: Vec<f32>,
    pub static_beta: Vec<f32>,
    pub dyn_alpha: Vec<f32>,
    pub dyn_beta: Vec<f32>,
    pub alpha_scale: f32,
    pub beta_scale: f32,
}

#[derive(Clone, Debug)]
pub(crate) struct BlockW {
    pub norm1: Vec<f32>,
    pub norm2: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub o: Vec<f32>,
    pub fc: Vec<f32>,
    pub proj: Vec<f32>,
    pub hc_attn: HcW,
    pub hc_mlp: HcW,
}

#[derive(Clone, Debug)]
pub(crate) struct ModelWeights {
    pub embed: Vec<f32>,
    pub lm_head: Option<Vec<f32>>,
    pub g: Vec<f32>,
    pub u: Vec<f32>,
    pub c: Vec<f32>,
    pub b: Vec<f32>,
    pub ln_prelude: Vec<f32>,
    pub ln_f: Vec<f32>,
    pub freqs: Vec<f32>,
    pub a_log: Vec<f32>,
    pub dt_bias: Vec<f32>,
    pub dt: Vec<f32>,
    pub decay: Vec<f32>,
    pub prelude: Vec<BlockW>,
    pub core: Vec<BlockW>,
    pub coda: Vec<BlockW>,
}

pub(crate) fn synthetic(
    cfg: &RecurloopConfig,
    seed: u64,
) -> Result<(ModelWeights, Vec<f32>), RecurloopError> {
    cfg.validate()?;
    let mut rng = Rng::new(seed);
    let d = cfg.hidden_size;
    let kv_width = mul_usize("kv width", cfg.num_kv_heads, cfg.head_dim)?;
    let a_log = (0..d)
        .map(|_| -0.7 + rng.signed() * 0.1)
        .collect::<Vec<_>>();
    let dt_bias = (0..d).map(|_| rng.signed() * 0.1).collect::<Vec<_>>();
    let (dt, decay) = decay_tables(&a_log, &dt_bias);
    let weights = ModelWeights {
        embed: fill_uniform(&mut rng, mul_usize("embed", cfg.vocab_size, d)?, 0.05),
        lm_head: if cfg.tie_word_embeddings {
            None
        } else {
            Some(fill_matrix(&mut rng, cfg.vocab_size, d))
        },
        g: fill_matrix(&mut rng, d, d),
        u: fill_matrix(&mut rng, d, d),
        c: fill_matrix(&mut rng, d, d),
        b: fill_matrix(&mut rng, d, d),
        ln_prelude: vec![1.0; d],
        ln_f: vec![1.0; d],
        freqs: frequencies(cfg),
        a_log,
        dt_bias,
        dt,
        decay,
        prelude: stage(&mut rng, cfg, kv_width),
        core: stage(&mut rng, cfg, kv_width),
        coda: stage(&mut rng, cfg, kv_width),
    };
    Ok((weights, init_bank(cfg)?))
}

fn stage(rng: &mut Rng, cfg: &RecurloopConfig, kv_width: usize) -> Vec<BlockW> {
    let mut blocks = Vec::with_capacity(cfg.stage_depth);
    for _ in 0..cfg.stage_depth {
        blocks.push(block(rng, cfg, kv_width));
    }
    blocks
}

fn block(rng: &mut Rng, cfg: &RecurloopConfig, kv_width: usize) -> BlockW {
    let d = cfg.hidden_size;
    BlockW {
        norm1: vec![1.0; d],
        norm2: vec![1.0; d],
        q: fill_matrix(rng, d, d),
        k: fill_matrix(rng, kv_width, d),
        v: fill_matrix(rng, kv_width, d),
        o: fill_matrix(rng, d, d),
        fc: fill_matrix(rng, cfg.mlp_size, d),
        proj: fill_matrix(rng, d, cfg.mlp_size),
        hc_attn: hc(rng, d, 0.05, 0.04),
        hc_mlp: hc(rng, d, 0.04, 0.03),
    }
}

fn hc(rng: &mut Rng, d: usize, alpha_scale: f32, beta_scale: f32) -> HcW {
    let mut static_alpha = vec![1.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    for value in &mut static_alpha {
        *value += rng.signed() * 0.02;
    }
    let mut static_beta = vec![1.0, 1.0];
    for value in &mut static_beta {
        *value += rng.signed() * 0.02;
    }
    HcW {
        ln_w: vec![1.0; d],
        ln_b: vec![0.0; d],
        static_alpha,
        static_beta,
        dyn_alpha: fill_matrix(rng, d, 3),
        dyn_beta: fill_matrix(rng, d, 1),
        alpha_scale,
        beta_scale,
    }
}

fn frequencies(cfg: &RecurloopConfig) -> Vec<f32> {
    let pairs = cfg.head_dim / 2;
    let mut out = Vec::with_capacity(
        cfg.max_position_embeddings
            .saturating_mul(pairs.saturating_mul(2)),
    );
    for pos in 0..cfg.max_position_embeddings {
        for pair in 0..pairs {
            let angle = (pos as f64 + 1.0) * (pair as f64 + 1.0) * 0.017;
            out.push(num::narrow(angle.cos()));
            out.push(num::narrow(angle.sin()));
        }
    }
    out
}

fn decay_tables(a_log: &[f32], dt_bias: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let mut dt = Vec::with_capacity(a_log.len());
    let mut decay = Vec::with_capacity(a_log.len());
    for (&log_a, &bias) in a_log.iter().zip(dt_bias) {
        let step = num::softplus(f64::from(bias));
        let gate = (-step * f64::from(log_a).exp()).exp();
        dt.push(num::narrow(step));
        decay.push(num::narrow(gate));
    }
    (dt, decay)
}

fn init_bank(cfg: &RecurloopConfig) -> Result<Vec<f32>, RecurloopError> {
    let row = mul_usize("init row", cfg.max_position_embeddings, cfg.hidden_size)?;
    let n = mul_usize("init bank", cfg.passes, row)?;
    let mut out = Vec::with_capacity(n);
    for pass in 0..cfg.passes {
        for pos in 0..cfg.max_position_embeddings {
            for dim in 0..cfg.hidden_size {
                out.push(init_at(pass, pos, dim));
            }
        }
    }
    Ok(out)
}

fn init_at(pass: usize, pos: usize, dim: usize) -> f32 {
    let bits = pass
        .wrapping_mul(0x9E37)
        .wrapping_add(pos.wrapping_mul(0x85EB))
        .wrapping_add(dim.wrapping_mul(0xC2B2));
    let unit = f64::from(u32::try_from(bits & 1023).unwrap_or(0)) / 1023.0;
    num::narrow((unit - 0.5) * 0.08)
}

fn fill_matrix(rng: &mut Rng, rows: usize, cols: usize) -> Vec<f32> {
    let scale = 0.2 / (cols as f64).sqrt();
    fill_uniform(rng, rows.saturating_mul(cols), scale as f32)
}

fn fill_uniform(rng: &mut Rng, n: usize, scale: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(rng.signed() * scale);
    }
    out
}

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        let mut x = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        x ^= x >> 30;
        x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^= x >> 31;
        Self(x | 1)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn signed(&mut self) -> f32 {
        let mant = (self.next_u64() >> 40) & 0x00FF_FFFF;
        let unit = (mant as f32) / 16_777_216.0;
        unit * 2.0 - 1.0
    }
}
