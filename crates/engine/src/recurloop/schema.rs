//! Safetensors name and shape contract. No tensor bytes are read or written.
#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use super::config::{RecurloopConfig, RecurloopError, mul_usize};

/// One tensor the checkpoint contract requires.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorSpec {
    /// Dotted tensor name.
    pub name: String,
    /// Rank and extents, in contract order.
    pub shape: Vec<usize>,
}

/// A tensor a caller wants checked against [`tensor_schema`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeclaredTensor<'a> {
    /// Dotted tensor name.
    pub name: &'a str,
    /// Rank and extents.
    pub shape: &'a [usize],
}

/// Names and shapes for `cfg`, including grouped-query K and V widths.
///
/// Square projections stay `[d, d]`. K and V are `[num_kv_heads * head_dim, d]`,
/// which is `[d, d]` only when every query head has its own KV head. The
/// frequency tensor is `[1, max_position_embeddings, 1, head_dim / 2, 2]`.
/// A tied embedding omits `base.lm_head.weight`.
///
/// # Errors
///
/// Returns [`RecurloopError`] when `cfg` is invalid or a shape overflows.
pub fn tensor_schema(cfg: &RecurloopConfig) -> Result<Vec<TensorSpec>, RecurloopError> {
    cfg.validate()?;
    let d = cfg.hidden_size;
    let kv_width = mul_usize("kv width", cfg.num_kv_heads, cfg.head_dim)?;
    let pairs = cfg
        .head_dim
        .checked_div(2)
        .ok_or(RecurloopError::Overflow {
            what: "frequency pairs",
        })?;
    let mut specs = vec![
        spec("G.weight", vec![d, d]),
        spec("U.weight", vec![d, d]),
        spec("base.transformer.C.weight", vec![d, d]),
        spec("base.transformer.adapter.B", vec![d, d]),
        spec("base.transformer.adapter.A_log", vec![d]),
        spec("base.transformer.adapter.dt_bias", vec![d]),
        spec("base.transformer.ln_prelude.weight", vec![d]),
        spec("base.transformer.ln_f.weight", vec![d]),
        spec(
            "base.freqs_cis",
            vec![1, cfg.max_position_embeddings, 1, pairs, 2],
        ),
        spec("base.transformer.wte.weight", vec![cfg.vocab_size, d]),
    ];
    if !cfg.tie_word_embeddings {
        specs.push(spec("base.lm_head.weight", vec![cfg.vocab_size, d]));
    }
    for section in ["prelude", "core_block", "coda"] {
        for block in 0..cfg.stage_depth {
            push_block(&mut specs, cfg, section, block, kv_width)?;
        }
    }
    Ok(specs)
}

/// Require `tensors` to be exactly [`tensor_schema`], in any order.
///
/// # Errors
///
/// Returns [`RecurloopError::Schema`] for a missing, extra, duplicate, or
/// misshapen tensor.
pub fn validate_schema(
    cfg: &RecurloopConfig,
    tensors: &[DeclaredTensor<'_>],
) -> Result<(), RecurloopError> {
    let expected = tensor_schema(cfg)?;
    let mut want: BTreeMap<&str, &[usize]> = BTreeMap::new();
    for spec in &expected {
        want.insert(spec.name.as_str(), spec.shape.as_slice());
    }
    let mut seen = BTreeSet::new();
    for tensor in tensors {
        if !seen.insert(tensor.name) {
            return Err(schema(format!("duplicate tensor {}", tensor.name)));
        }
        match want.get(tensor.name) {
            None => {
                return Err(schema(format!("unexpected tensor {}", tensor.name)));
            }
            Some(shape) if *shape != tensor.shape => {
                return Err(schema(format!(
                    "tensor {} shape {:?} does not match {:?}",
                    tensor.name, tensor.shape, shape
                )));
            }
            Some(_) => {}
        }
    }
    for name in want.keys() {
        if !seen.contains(name) {
            return Err(schema(format!("missing tensor {name}")));
        }
    }
    Ok(())
}

fn push_block(
    specs: &mut Vec<TensorSpec>,
    cfg: &RecurloopConfig,
    section: &str,
    block: usize,
    kv_width: usize,
) -> Result<(), RecurloopError> {
    let d = cfg.hidden_size;
    let prefix = format!("base.transformer.{section}.{block}");
    let q_width = mul_usize("query width", cfg.num_heads, cfg.head_dim)?;
    specs.push(spec(format!("{prefix}.norm_1.weight"), vec![d]));
    specs.push(spec(format!("{prefix}.norm_2.weight"), vec![d]));
    specs.push(spec(format!("{prefix}.attn.c_q.weight"), vec![q_width, d]));
    specs.push(spec(format!("{prefix}.attn.c_k.weight"), vec![kv_width, d]));
    specs.push(spec(format!("{prefix}.attn.c_v.weight"), vec![kv_width, d]));
    specs.push(spec(
        format!("{prefix}.attn.c_proj.weight"),
        vec![d, q_width],
    ));
    specs.push(spec(
        format!("{prefix}.mlp.fc.weight"),
        vec![cfg.mlp_size, d],
    ));
    specs.push(spec(
        format!("{prefix}.mlp.proj.weight"),
        vec![d, cfg.mlp_size],
    ));
    for side in ["hc_attn", "hc_mlp"] {
        let hc = format!("{prefix}.{side}");
        specs.push(spec(format!("{hc}.layer_norm.weight"), vec![d]));
        specs.push(spec(format!("{hc}.layer_norm.bias"), vec![d]));
        specs.push(spec(format!("{hc}.static_alpha"), vec![2, 3]));
        specs.push(spec(format!("{hc}.static_beta"), vec![2]));
        specs.push(spec(format!("{hc}.dynamic_alpha_fn"), vec![d, 3]));
        specs.push(spec(format!("{hc}.dynamic_beta_fn"), vec![d]));
        specs.push(spec(format!("{hc}.dynamic_alpha_scale"), vec![1]));
        specs.push(spec(format!("{hc}.dynamic_beta_scale"), vec![1]));
    }
    Ok(())
}

fn spec(name: impl Into<String>, shape: Vec<usize>) -> TensorSpec {
    TensorSpec {
        name: name.into(),
        shape,
    }
}

fn schema(detail: String) -> RecurloopError {
    RecurloopError::Schema { detail }
}
