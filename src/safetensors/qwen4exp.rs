//! Clean-room Qwen4Exp SafeTensors -> GGUF mapping for the offline converter.
//!
//! The mapping is derived from the HuggingFace `transformers` `qwen4_exp`
//! reference state dict and the port's own GGUF tensor contract, and is
//! mirrored by `tests/fixtures/qwen4exp/hf_reference/MAPPING.md`. It is
//! deliberately a flat name table: every HF tensor name has exactly one GGUF
//! name, except the two fused sources (`mlp.experts.gate_up_proj` and
//! `self_attn.indexer.index_qk_proj`) which split into a primary plus a
//! [`companion`]. Nothing here branches on layer type or PLE membership --
//! the checkpoint decides which tensors exist, not how they are named.

use crate::model::hf_config::HfConfig;
use crate::model::{ModelError, ModelResult};

/// Ceiling on `num_hidden_layers` for a conversion. The converter builds
/// several vectors sized from this value, so an unbounded one is a
/// memory-amplification vector (CWE-789).
pub(crate) const MAX_QWEN4EXP_LAYERS: usize = 1024;

/// Converter geometry needed to split the two fused tensors.
#[derive(Debug, Clone)]
pub(crate) struct Qwen4ExpGeometry {
    /// Indexer query rows (`indexer_n_heads * indexer_head_dim`), the split
    /// point of `self_attn.indexer.index_qk_proj.weight`.
    pub index_q_rows: usize,
}

impl Qwen4ExpGeometry {
    pub(crate) fn from_hf(cfg: &HfConfig) -> ModelResult<Self> {
        let layers = cfg.num_hidden_layers.unwrap_or(0);
        if layers == 0 {
            return Err(ModelError::ConfigError(
                "qwen4exp: num_hidden_layers is missing or zero".into(),
            ));
        }
        if layers > MAX_QWEN4EXP_LAYERS {
            return Err(ModelError::ConfigError(format!(
                "qwen4exp: num_hidden_layers {layers} exceeds {MAX_QWEN4EXP_LAYERS}"
            )));
        }
        let index_n_heads = cfg
            .indexer_n_heads
            .ok_or_else(|| ModelError::ConfigError("qwen4exp: missing indexer_n_heads".into()))?;
        let index_head_dim = cfg
            .indexer_head_dim
            .ok_or_else(|| ModelError::ConfigError("qwen4exp: missing indexer_head_dim".into()))?;
        Ok(Self {
            index_q_rows: index_n_heads.checked_mul(index_head_dim).ok_or_else(|| {
                ModelError::ConfigError("qwen4exp: indexer head geometry overflows".into())
            })?,
        })
    }
}

/// Per-tensor element transform the converter bakes into the GGUF.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Transform {
    /// Bytes unchanged; only the declared dims are swapped.
    Copy,
    /// HF `Qwen4ExpTextRMSNorm` computes `x_hat * (1 + weight)` while the
    /// port's `RMSNorm` computes `x_hat * weight`, so store `1 + weight`.
    AddOne,
    /// `A_log -> -exp(A_log)`; the port folds `-exp` into the decay.
    NegExp,
}

/// Primary internal (GGUF) name for an HF qwen4exp tensor.
///
/// `None` for the three PLE hash buffers, which are emitted as GGUF
/// metadata rather than tensors (see [`is_metadata_buffer`]).
pub(crate) fn map_hf_to_internal(hf_name: &str) -> Option<String> {
    match hf_name {
        "model.embed_tokens.weight" => return Some("token_embd.weight".into()),
        "lm_head.weight" => return Some("output.weight".into()),
        "model.hyper_connection_mixer.hc_norm.weight" => {
            return Some("output_hc_norm.weight".into());
        }
        "model.hyper_connection_mixer.input_mix_weight_down.weight" => {
            return Some("output_hc_down.weight".into());
        }
        "model.hyper_connection_mixer.input_mix_weight_up.weight" => {
            return Some("output_hc_up.weight".into());
        }
        _ => {}
    }

    let rest = hf_name.strip_prefix("model.layers.")?;
    let (layer, tail) = rest.split_once('.')?;
    let layer: usize = layer.parse().ok()?;
    // The PLE n-gram table is global (one set of hash constants for the
    // whole model), so it has no `blk.N.` prefix.
    if tail == "ple.ple_embedding.ngram_embedding.weight" {
        return Some("per_layer_token_embd.weight".into());
    }
    let internal = match tail {
        "attn_hyper_connection.hc_norm.weight" => "hc_attn_norm.weight",
        "attn_hyper_connection.input_mix_weight_down.weight" => "hc_attn_down.weight",
        "attn_hyper_connection.input_mix_weight_up.weight" => "hc_attn_up.weight",
        "attn_hyper_connection.block_inject_weight.weight" => "hc_attn_inject.weight",
        "mlp_hyper_connection.hc_norm.weight" => "hc_ffn_norm.weight",
        "mlp_hyper_connection.input_mix_weight_down.weight" => "hc_ffn_down.weight",
        "mlp_hyper_connection.input_mix_weight_up.weight" => "hc_ffn_up.weight",
        "mlp_hyper_connection.block_inject_weight.weight" => "hc_ffn_inject.weight",

        "mlp.gate.weight" => "ffn_gate_inp.weight",
        "mlp.experts.gate_up_proj" => "ffn_gate_exps.weight",
        "mlp.experts.down_proj" => "ffn_down_exps.weight",
        "mlp.shared_expert.gate_proj.weight" => "ffn_gate_shexp.weight",
        "mlp.shared_expert.up_proj.weight" => "ffn_up_shexp.weight",
        "mlp.shared_expert.down_proj.weight" => "ffn_down_shexp.weight",
        "mlp.shared_expert_gate.weight" => "ffn_gate_inp_shexp.weight",

        "linear_attn.in_proj_qkv.weight" => "attn_qkv.weight",
        "linear_attn.in_proj_z.weight" => "attn_gate.weight",
        "linear_attn.in_proj_b.weight" => "ssm_beta.weight",
        "linear_attn.in_proj_a.weight" => "ssm_alpha.weight",
        "linear_attn.conv1d.weight" => "ssm_conv1d.weight",
        "linear_attn.A_log" => "ssm_a",
        "linear_attn.dt_bias" => "ssm_dt.bias",
        "linear_attn.norm.weight" => "ssm_norm.weight",
        "linear_attn.out_proj.weight" => "ssm_out.weight",

        "self_attn.q_proj.weight" => "attn_q.weight",
        "self_attn.k_proj.weight" => "attn_k.weight",
        "self_attn.v_proj.weight" => "attn_v.weight",
        "self_attn.o_proj.weight" => "attn_output.weight",
        "self_attn.q_norm.weight" => "attn_q_norm.weight",
        "self_attn.k_norm.weight" => "attn_k_norm.weight",
        "self_attn.indexer.index_qk_proj.weight" => "indexer.q_proj.weight",
        "self_attn.indexer.q_layernorm.weight" => "indexer.q_norm.weight",
        "self_attn.indexer.k_layernorm.weight" => "indexer.k_norm.weight",

        "ple.key_proj.weight" => "ple_key.weight",
        "ple.value_proj.weight" => "ple_value.weight",
        "ple.norm_key.weight" => "ple_norm_key.weight",
        "ple.norm_query.weight" => "ple_norm_query.weight",
        "ple.norm_conv.weight" => "ple_norm_conv.weight",
        "ple.conv1d.weight" => "ple_conv1d.weight",

        _ => return None,
    };
    Some(format!("blk.{layer}.{internal}"))
}

/// The companion internal name a fused source splits into.
pub(crate) fn companion(internal: &str) -> Option<String> {
    if let Some(stem) = internal.strip_suffix(".ffn_gate_exps.weight") {
        return Some(format!("{stem}.ffn_up_exps.weight"));
    }
    if let Some(stem) = internal.strip_suffix(".indexer.q_proj.weight") {
        return Some(format!("{stem}.indexer.k_proj.weight"));
    }
    None
}

/// HF state-dict buffers that become GGUF metadata rather than tensors.
pub(crate) fn is_metadata_buffer(hf_name: &str) -> bool {
    hf_name.ends_with(".ple.ple_embedding.layer_multipliers")
        || hf_name.ends_with(".ple.ple_embedding.ngram_heads_offsets")
        || hf_name.ends_with(".ple.ple_embedding.ngram_heads_vocab_sizes")
}

/// The element transform for a non-fused internal name.
pub(crate) fn transform_for(internal: &str) -> Transform {
    const ADD_ONE: &[&str] = &[
        ".hc_attn_norm.weight",
        ".hc_ffn_norm.weight",
        ".attn_q_norm.weight",
        ".attn_k_norm.weight",
        ".indexer.q_norm.weight",
        ".indexer.k_norm.weight",
        ".ple_norm_key.weight",
        ".ple_norm_query.weight",
        ".ple_norm_conv.weight",
    ];
    if internal == "output_hc_norm.weight" || ADD_ONE.iter().any(|s| internal.ends_with(s)) {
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

    /// The layer count sizes the converter's per-layer vectors, so the
    /// SafeTensors-side ceiling (`MAX_QWEN4EXP_LAYERS`) is pinned here exactly
    /// as the GGUF parser's `block_count` ceiling is.
    #[test]
    fn from_hf_rejects_out_of_range_layer_counts() {
        for (layers, needle) in [
            (0usize, "missing or zero"),
            (MAX_QWEN4EXP_LAYERS + 1, "exceeds"),
        ] {
            let json = format!(
                r#"{{"model_type":"qwen4_exp","num_hidden_layers":{layers},
                    "indexer_n_heads":2,"indexer_head_dim":8}}"#
            );
            let hf = HfConfig::from_json(&json).unwrap();
            match Qwen4ExpGeometry::from_hf(&hf) {
                Err(ModelError::ConfigError(m)) => assert!(m.contains(needle), "{m}"),
                other => panic!("expected ConfigError for {layers} layers, got {other:?}"),
            }
        }
        let json = r#"{"model_type":"qwen4_exp","num_hidden_layers":1024,
            "indexer_n_heads":2,"indexer_head_dim":8}"#;
        let hf = HfConfig::from_json(json).unwrap();
        assert!(Qwen4ExpGeometry::from_hf(&hf).is_ok());
    }

    #[test]
    fn fixture_keys_map_or_are_metadata_buffers() {
        let keys = [
            "lm_head.weight",
            "model.embed_tokens.weight",
            "model.hyper_connection_mixer.hc_norm.weight",
            "model.hyper_connection_mixer.input_mix_weight_down.weight",
            "model.hyper_connection_mixer.input_mix_weight_up.weight",
            "model.layers.0.attn_hyper_connection.block_inject_weight.weight",
            "model.layers.0.attn_hyper_connection.hc_norm.weight",
            "model.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
            "model.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
            "model.layers.0.linear_attn.A_log",
            "model.layers.0.linear_attn.conv1d.weight",
            "model.layers.0.linear_attn.dt_bias",
            "model.layers.0.linear_attn.in_proj_a.weight",
            "model.layers.0.linear_attn.in_proj_b.weight",
            "model.layers.0.linear_attn.in_proj_qkv.weight",
            "model.layers.0.linear_attn.in_proj_z.weight",
            "model.layers.0.linear_attn.norm.weight",
            "model.layers.0.linear_attn.out_proj.weight",
            "model.layers.0.mlp.experts.down_proj",
            "model.layers.0.mlp.experts.gate_up_proj",
            "model.layers.0.mlp.gate.weight",
            "model.layers.0.mlp.shared_expert.down_proj.weight",
            "model.layers.0.mlp.shared_expert.gate_proj.weight",
            "model.layers.0.mlp.shared_expert.up_proj.weight",
            "model.layers.0.mlp.shared_expert_gate.weight",
            "model.layers.0.mlp_hyper_connection.block_inject_weight.weight",
            "model.layers.0.mlp_hyper_connection.hc_norm.weight",
            "model.layers.0.mlp_hyper_connection.input_mix_weight_down.weight",
            "model.layers.0.mlp_hyper_connection.input_mix_weight_up.weight",
            "model.layers.2.ple.conv1d.weight",
            "model.layers.2.ple.key_proj.weight",
            "model.layers.2.ple.norm_conv.weight",
            "model.layers.2.ple.norm_key.weight",
            "model.layers.2.ple.norm_query.weight",
            "model.layers.2.ple.ple_embedding.layer_multipliers",
            "model.layers.2.ple.ple_embedding.ngram_embedding.weight",
            "model.layers.2.ple.ple_embedding.ngram_heads_offsets",
            "model.layers.2.ple.ple_embedding.ngram_heads_vocab_sizes",
            "model.layers.2.ple.value_proj.weight",
            "model.layers.3.self_attn.indexer.index_qk_proj.weight",
            "model.layers.3.self_attn.indexer.k_layernorm.weight",
            "model.layers.3.self_attn.indexer.q_layernorm.weight",
            "model.layers.3.self_attn.k_norm.weight",
            "model.layers.3.self_attn.k_proj.weight",
            "model.layers.3.self_attn.o_proj.weight",
            "model.layers.3.self_attn.q_norm.weight",
            "model.layers.3.self_attn.q_proj.weight",
            "model.layers.3.self_attn.v_proj.weight",
        ];
        for k in keys {
            assert!(
                map_hf_to_internal(k).is_some() || is_metadata_buffer(k),
                "{k} has no GGUF mapping"
            );
        }
    }

    #[test]
    fn fused_sources_split_into_a_primary_and_a_companion() {
        assert_eq!(
            map_hf_to_internal("model.layers.3.mlp.experts.gate_up_proj").as_deref(),
            Some("blk.3.ffn_gate_exps.weight")
        );
        assert_eq!(
            companion("blk.3.ffn_gate_exps.weight").as_deref(),
            Some("blk.3.ffn_up_exps.weight")
        );
        assert_eq!(
            map_hf_to_internal("model.layers.3.self_attn.indexer.index_qk_proj.weight").as_deref(),
            Some("blk.3.indexer.q_proj.weight")
        );
        assert_eq!(
            companion("blk.3.indexer.q_proj.weight").as_deref(),
            Some("blk.3.indexer.k_proj.weight")
        );
    }

    #[test]
    fn norm_gammas_are_offset_and_rmsnormgated_is_not() {
        assert_eq!(
            transform_for("blk.0.hc_attn_norm.weight"),
            Transform::AddOne
        );
        assert_eq!(transform_for("output_hc_norm.weight"), Transform::AddOne);
        assert_eq!(
            transform_for("blk.3.indexer.q_norm.weight"),
            Transform::AddOne
        );
        // `RMSNormGated` multiplies its weight directly and must stay as-is.
        assert_eq!(transform_for("blk.0.ssm_norm.weight"), Transform::Copy);
        assert_eq!(transform_for("blk.0.ssm_a"), Transform::NegExp);
        assert_eq!(transform_for("blk.0.attn_q.weight"), Transform::Copy);
    }
}
