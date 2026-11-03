//! Clean-room Qwen3Next (`qwen3_next`) SafeTensors -> internal tensor mapping.
//!
//! Derived from inspecting the published `Qwen/Qwen3-Coder-Next` checkpoint
//! (`model.safetensors.index.json` + `config.json`) and a tiny HuggingFace
//! `Qwen3NextForCausalLM` oracle (`tests/fixtures/qwen3next/hf_reference/`),
//! against the tensor contract the shared DeltaNet / gated-attention / MoE
//! builders already consume for GGUF `qwen3next` files.
//!
//! Most names go through the generic mapper (attention, norms, shared expert,
//! router, per-expert routed weights). This module owns what is specific to
//! Qwen3Next:
//!
//! * The Gated DeltaNet's two fused input projections. HF stores
//!   `linear_attn.in_proj_qkvz` and `linear_attn.in_proj_ba` with their rows
//!   grouped **per key head**: for each of the `num_k_heads` groups,
//!   `[q (dk) | k (dk) | v (r*dv) | z (r*dv)]` and `[b (r) | a (r)]`, where
//!   `r = num_v_heads / num_k_heads`. The builder wants the flat
//!   `attn_qkv = [q_all | k_all | v_all]`, `attn_gate = z_all`,
//!   `ssm_beta = b_all`, `ssm_alpha = a_all` layout (value heads in natural
//!   order, `g * r + i`), so the loader copies the contiguous row ranges
//!   that [`qkvz_rows`] / [`ba_rows`] return.
//! * The transformers-5 fused routed experts (`mlp.experts.gate_up_proj`,
//!   `mlp.experts.down_proj`), which a `save_pretrained` from transformers 5
//!   writes instead of the per-expert names the hub checkpoints use.
//! * Element transforms: Qwen3Next's RMSNorm computes `x_hat * (1 + w)` (the
//!   gamma is stored zero-centred), the port's `RMSNorm` computes
//!   `x_hat * w`, so those gammas load as `1 + w`; the DeltaNet decay is
//!   stored as `A_log` and loads as `-exp(A_log)`. The gated output norm
//!   (`linear_attn.norm`) multiplies its weight directly and is copied.

use std::ops::Range;

use crate::model::hf_config::HfConfig;
use crate::model::{ModelError, ModelResult};

/// Ceiling on any single DeltaNet head-geometry value read from
/// `config.json`. Real Qwen3-Coder-Next: 16 key heads, 32 value heads, head
/// dims 128.
const MAX_LINEAR_DIM: usize = 1 << 16;

/// Ceiling on the rows of a fused DeltaNet projection implied by the config
/// (the product of the fields above, which each pass on their own). The
/// loader sizes its output from the source tensor, which must carry these
/// rows, but bounding the product keeps the config itself from describing an
/// absurd model (CWE-789). Real Qwen3-Coder-Next: 12288 rows.
const MAX_FUSED_ROWS: usize = 1 << 22;

/// Per-key-head grouping of the fused DeltaNet projections.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Qwen3NextGeometry {
    pub num_k_heads: usize,
    pub head_k_dim: usize,
    /// Value heads per key head (`num_v_heads / num_k_heads`).
    pub kv_ratio: usize,
    pub head_v_dim: usize,
}

impl Qwen3NextGeometry {
    pub(crate) fn from_hf(cfg: &HfConfig) -> ModelResult<Self> {
        let field = |name: &str, v: Option<usize>| -> ModelResult<usize> {
            match v {
                None | Some(0) => Err(ModelError::ConfigError(format!(
                    "qwen3_next: {name} is missing or zero in config.json"
                ))),
                Some(v) if v > MAX_LINEAR_DIM => Err(ModelError::ConfigError(format!(
                    "qwen3_next: {name} {v} exceeds {MAX_LINEAR_DIM}"
                ))),
                Some(v) => Ok(v),
            }
        };
        let num_k_heads = field("linear_num_key_heads", cfg.linear_num_key_heads)?;
        let num_v_heads = field("linear_num_value_heads", cfg.linear_num_value_heads)?;
        let head_k_dim = field("linear_key_head_dim", cfg.linear_key_head_dim)?;
        let head_v_dim = field("linear_value_head_dim", cfg.linear_value_head_dim)?;
        if !num_v_heads.is_multiple_of(num_k_heads) {
            return Err(ModelError::ConfigError(format!(
                "qwen3_next: linear_num_value_heads {num_v_heads} is not a multiple of \
                 linear_num_key_heads {num_k_heads}"
            )));
        }
        let kv_ratio = num_v_heads / num_k_heads;
        let total = kv_ratio
            .checked_mul(head_v_dim)
            .and_then(|vr| vr.checked_add(head_k_dim))
            .and_then(|g| g.checked_mul(2))
            .and_then(|g| g.checked_mul(num_k_heads));
        match total {
            Some(t) if t <= MAX_FUSED_ROWS => {}
            _ => {
                return Err(ModelError::ConfigError(format!(
                    "qwen3_next: DeltaNet geometry ({num_k_heads} key heads x {head_k_dim}, \
                     {num_v_heads} value heads x {head_v_dim}) exceeds {MAX_FUSED_ROWS} \
                     fused projection rows"
                )));
            }
        }
        Ok(Self {
            num_k_heads,
            head_k_dim,
            kv_ratio,
            head_v_dim,
        })
    }

    /// Rows of one key-head group of `in_proj_qkvz`.
    fn qkvz_group_rows(&self) -> usize {
        2 * self.head_k_dim + 2 * self.kv_ratio * self.head_v_dim
    }

    /// Total rows of `in_proj_qkvz`.
    pub(crate) fn qkvz_rows_total(&self) -> usize {
        self.num_k_heads * self.qkvz_group_rows()
    }

    /// Total rows of `in_proj_ba`.
    pub(crate) fn ba_rows_total(&self) -> usize {
        self.num_k_heads * 2 * self.kv_ratio
    }
}

/// Source row ranges of `in_proj_qkvz` that make up `attn_qkv` (`[q_all |
/// k_all | v_all]`) and `attn_gate` (`z_all`), in output order. Ranges, not
/// row indices, so the cost is `O(num_k_heads)` whatever the head dims.
pub(crate) fn qkvz_rows(g: &Qwen3NextGeometry) -> (Vec<Range<usize>>, Vec<Range<usize>>) {
    let dk = g.head_k_dim;
    let vr = g.kv_ratio * g.head_v_dim;
    let group = g.qkvz_group_rows();
    let base = |h: usize| h * group;
    let heads = 0..g.num_k_heads;
    let qkv = heads
        .clone()
        .map(|h| base(h)..base(h) + dk)
        .chain(heads.clone().map(|h| base(h) + dk..base(h) + 2 * dk))
        .chain(
            heads
                .clone()
                .map(|h| base(h) + 2 * dk..base(h) + 2 * dk + vr),
        )
        .collect();
    let z = heads
        .map(|h| base(h) + 2 * dk + vr..base(h) + group)
        .collect();
    (qkv, z)
}

/// Source row ranges of `in_proj_ba` that make up `ssm_beta` and
/// `ssm_alpha`, in output (natural value-head) order.
pub(crate) fn ba_rows(g: &Qwen3NextGeometry) -> (Vec<Range<usize>>, Vec<Range<usize>>) {
    let r = g.kv_ratio;
    let beta = (0..g.num_k_heads)
        .map(|h| h * 2 * r..h * 2 * r + r)
        .collect();
    let alpha = (0..g.num_k_heads)
        .map(|h| h * 2 * r + r..(h + 1) * 2 * r)
        .collect();
    (beta, alpha)
}

/// Internal name for a Qwen3Next-specific HF tensor (the DeltaNet block and
/// the transformers-5 fused experts). Everything else is left to the generic
/// mapper. For the two fused DeltaNet sources this returns the primary half;
/// [`companion`] names the other.
pub(crate) fn map_hf_to_internal(hf_name: &str) -> Option<String> {
    let rest = hf_name.strip_prefix("model.layers.")?;
    let (layer, tail) = rest.split_once('.')?;
    let layer: usize = layer.parse().ok()?;
    let internal = match tail {
        "linear_attn.in_proj_qkvz.weight" => "attn_qkv.weight",
        "linear_attn.in_proj_ba.weight" => "ssm_beta.weight",
        "linear_attn.conv1d.weight" => "ssm_conv1d.weight",
        "linear_attn.A_log" => "ssm_a",
        "linear_attn.dt_bias" => "ssm_dt.bias",
        "linear_attn.norm.weight" => "ssm_norm.weight",
        "linear_attn.out_proj.weight" => "ssm_out.weight",
        "mlp.experts.gate_up_proj" => "ffn_gate_exps.weight",
        "mlp.experts.down_proj" => "ffn_down_exps.weight",
        _ => return None,
    };
    Some(format!("blk.{layer}.{internal}"))
}

/// The second internal name a fused HF source splits into.
pub(crate) fn companion(internal: &str) -> Option<String> {
    if let Some(stem) = internal.strip_suffix(".attn_qkv.weight") {
        return Some(format!("{stem}.attn_gate.weight"));
    }
    if let Some(stem) = internal.strip_suffix(".ssm_beta.weight") {
        return Some(format!("{stem}.ssm_alpha.weight"));
    }
    if let Some(stem) = internal.strip_suffix(".ffn_gate_exps.weight") {
        return Some(format!("{stem}.ffn_up_exps.weight"));
    }
    None
}

/// Element transform applied after the tensor is read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Transform {
    Copy,
    /// Zero-centred RMSNorm gamma: store `1 + w`.
    AddOne,
    /// `A_log -> -exp(A_log)`.
    NegExp,
}

/// The element transform for an internal name.
pub(crate) fn transform_for(internal: &str) -> Transform {
    const ADD_ONE: &[&str] = &[
        ".attn_norm.weight",
        ".ffn_norm.weight",
        ".attn_q_norm.weight",
        ".attn_k_norm.weight",
    ];
    if internal == "output_norm.weight" || ADD_ONE.iter().any(|s| internal.ends_with(s)) {
        return Transform::AddOne;
    }
    if internal.ends_with(".ssm_a") {
        return Transform::NegExp;
    }
    Transform::Copy
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat(ranges: &[Range<usize>]) -> Vec<usize> {
        ranges.iter().flat_map(Clone::clone).collect()
    }

    fn geom(nk: usize, dk: usize, r: usize, dv: usize) -> Qwen3NextGeometry {
        Qwen3NextGeometry {
            num_k_heads: nk,
            head_k_dim: dk,
            kv_ratio: r,
            head_v_dim: dv,
        }
    }

    /// Two key-head groups, dk=1, r=2, dv=1: each group is
    /// `[q, k, v0, v1, z0, z1]`, so group 0 is rows 0..6 and group 1 is 6..12.
    #[test]
    fn qkvz_rows_degroup_per_key_head() {
        let (qkv, z) = qkvz_rows(&geom(2, 1, 2, 1));
        let (qkv, z) = (flat(&qkv), flat(&z));
        assert_eq!(qkv, vec![0, 6, 1, 7, 2, 3, 8, 9]);
        assert_eq!(z, vec![4, 5, 10, 11]);
    }

    #[test]
    fn qkvz_rows_cover_every_source_row_once() {
        let g = geom(3, 4, 2, 5);
        let (qkv, z) = qkvz_rows(&g);
        let (qkv, z) = (flat(&qkv), flat(&z));
        let mut all: Vec<usize> = qkv.iter().chain(&z).copied().collect();
        all.sort_unstable();
        assert_eq!(all, (0..g.qkvz_rows_total()).collect::<Vec<_>>());
        assert_eq!(z.len(), 3 * 2 * 5);
    }

    /// Group `h` of `in_proj_ba` is `[b_{h*r..}, a_{h*r..}]`.
    #[test]
    fn ba_rows_degroup_per_key_head() {
        let g = geom(2, 4, 3, 4);
        let (beta, alpha) = ba_rows(&g);
        let (beta, alpha) = (flat(&beta), flat(&alpha));
        assert_eq!(beta, vec![0, 1, 2, 6, 7, 8]);
        assert_eq!(alpha, vec![3, 4, 5, 9, 10, 11]);
        assert_eq!(g.ba_rows_total(), 12);
    }

    #[test]
    fn maps_linear_attn_and_fused_expert_names() {
        assert_eq!(
            map_hf_to_internal("model.layers.7.linear_attn.in_proj_qkvz.weight").as_deref(),
            Some("blk.7.attn_qkv.weight")
        );
        assert_eq!(
            map_hf_to_internal("model.layers.0.linear_attn.A_log").as_deref(),
            Some("blk.0.ssm_a")
        );
        assert_eq!(
            map_hf_to_internal("model.layers.2.mlp.experts.down_proj").as_deref(),
            Some("blk.2.ffn_down_exps.weight")
        );
        assert_eq!(
            map_hf_to_internal("model.layers.0.self_attn.q_proj.weight"),
            None
        );
        assert_eq!(
            companion("blk.7.attn_qkv.weight").as_deref(),
            Some("blk.7.attn_gate.weight")
        );
        assert_eq!(
            companion("blk.1.ssm_beta.weight").as_deref(),
            Some("blk.1.ssm_alpha.weight")
        );
        assert_eq!(companion("blk.1.ssm_a"), None);
    }

    #[test]
    fn transforms_target_only_zero_centred_norms_and_decay() {
        assert_eq!(transform_for("output_norm.weight"), Transform::AddOne);
        assert_eq!(transform_for("blk.3.attn_q_norm.weight"), Transform::AddOne);
        assert_eq!(transform_for("blk.0.ffn_norm.weight"), Transform::AddOne);
        assert_eq!(transform_for("blk.0.ssm_norm.weight"), Transform::Copy);
        assert_eq!(transform_for("blk.0.ssm_a"), Transform::NegExp);
        assert_eq!(transform_for("blk.0.ssm_dt.bias"), Transform::Copy);
    }

    #[test]
    fn geometry_rejects_bad_configs() {
        let parse = |extra: &str| {
            let json = format!(
                r#"{{"model_type":"qwen3_next","linear_num_key_heads":2,
                    "linear_key_head_dim":4,"linear_value_head_dim":4{extra}}}"#
            );
            Qwen3NextGeometry::from_hf(&HfConfig::from_json(&json).unwrap())
        };
        assert!(parse("").is_err(), "missing value heads");
        assert!(
            parse(r#","linear_num_value_heads":3"#).is_err(),
            "not a multiple"
        );
        assert!(
            parse(r#","linear_num_value_heads":131072"#).is_err(),
            "too large"
        );
        let g = parse(r#","linear_num_value_heads":4"#).unwrap();
        assert_eq!(g.kv_ratio, 2);
    }
}
