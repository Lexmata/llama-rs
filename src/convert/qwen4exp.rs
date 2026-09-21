//! Qwen4Exp SafeTensors -> GGUF metadata, emitted from the HF config.
//!
//! `model_config_to_metadata` is driven from `ModelConfig` so the two sides
//! can round-trip. Qwen4Exp breaks that: its schedule (per-layer QSA block
//! sizes and recurrent flags), hyper-connection and indexer geometry, PLE
//! hash constants and GatedDeltaNet dimensions are not all representable in
//! `ModelConfig`, and three of them live in the SafeTensors buffers rather
//! than `config.json`. So this module emits the keys
//! `ModelLoader::parse_qwen4exp_config` (and the surrounding `qwen4exp`
//! reads) actually consume, straight from the HF config.
//!
//! Every rule here is the Python oracle's
//! (`tests/fixtures/qwen4exp/hf_reference/make_hf_gguf.py`), which is the
//! validated HF -> GGUF mapping.

use crate::gguf::{GgufError, MetadataArray, MetadataValue};
use crate::model::hf_config::HfConfig;
use crate::safetensors::{SafeTensorsDtype, SafeTensorsLoader};

/// The three PLE hash constants, read from the SafeTensors buffers.
pub(crate) struct PleConsts {
    pub layer_multipliers: Vec<u64>,
    pub head_offsets: Vec<u64>,
    pub head_vocab_sizes: Vec<u64>,
}

/// Read the PLE hash constants for the first PLE layer, if the checkpoint
/// has one. They are `int64` buffers, kept wide so the hash arithmetic is
/// not routed through float32.
pub(crate) fn ple_consts(loader: &SafeTensorsLoader) -> Result<Option<PleConsts>, GgufError> {
    let ids = loader.hf_config().ple_layer_ids.clone().unwrap_or_default();
    let Some(first) = ids.first().copied() else {
        return Ok(None);
    };
    // `ple_layer_ids` is one-indexed (the fixture's `[3]` is layer 2).
    let layer = first.checked_sub(1).ok_or_else(|| {
        GgufError::InvalidData(
            "qwen4exp: ple_layer_ids is one-indexed, so 0 is not a valid layer".into(),
        )
    })?;
    let prefix = format!("model.layers.{layer}.ple.ple_embedding");
    Ok(Some(PleConsts {
        layer_multipliers: read_u64_buffer(loader, &format!("{prefix}.layer_multipliers"))?,
        head_offsets: read_u64_buffer(loader, &format!("{prefix}.ngram_heads_offsets"))?,
        head_vocab_sizes: read_u64_buffer(loader, &format!("{prefix}.ngram_heads_vocab_sizes"))?,
    }))
}

fn read_u64_buffer(loader: &SafeTensorsLoader, hf_name: &str) -> Result<Vec<u64>, GgufError> {
    let info = loader
        .files()
        .tensor_info(hf_name)
        .ok_or_else(|| GgufError::InvalidData(format!("qwen4exp: missing {hf_name}")))?;
    if info.dtype != SafeTensorsDtype::I64 {
        return Err(GgufError::InvalidData(format!(
            "qwen4exp: {hf_name} is {:?}, expected int64",
            info.dtype
        )));
    }
    let data = loader
        .files()
        .tensor_data(hf_name)
        .ok_or_else(|| GgufError::InvalidData(format!("qwen4exp: cannot read {hf_name}")))?;
    let elements = info
        .shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| GgufError::InvalidData(format!("qwen4exp: {hf_name} shape overflows")))?;
    let bytes = elements
        .checked_mul(8)
        .ok_or_else(|| GgufError::InvalidData(format!("qwen4exp: {hf_name} size overflows")))?;
    if data.len() != bytes {
        return Err(GgufError::InvalidData(format!(
            "qwen4exp: {hf_name} has {} bytes for {elements} int64 elements",
            data.len()
        )));
    }
    Ok(data
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| i64::from_le_bytes(*c) as u64)
        .collect())
}

pub(crate) fn u32_array(vals: &[u32]) -> MetadataValue {
    MetadataValue::Array(MetadataArray {
        values: vals.iter().map(|&v| MetadataValue::Uint32(v)).collect(),
    })
}

pub(crate) fn i32_array(vals: &[i32]) -> MetadataValue {
    MetadataValue::Array(MetadataArray {
        values: vals.iter().map(|&v| MetadataValue::Int32(v)).collect(),
    })
}

pub(crate) fn u64_array(vals: &[u64]) -> MetadataValue {
    MetadataValue::Array(MetadataArray {
        values: vals.iter().map(|&v| MetadataValue::Uint64(v)).collect(),
    })
}

fn eos_token_id(hf: &HfConfig) -> Result<u32, GgufError> {
    let v = hf
        .eos_token_id
        .as_ref()
        .ok_or_else(|| GgufError::InvalidData("qwen4exp: missing eos_token_id".into()))?;
    // HF accepts a scalar or a list; the PLE reset token is the first.
    let n = match v {
        serde_json::Value::Number(n) => n.as_u64(),
        serde_json::Value::Array(a) => a.first().and_then(|x| x.as_u64()),
        _ => None,
    };
    n.map(|n| n as u32)
        .ok_or_else(|| GgufError::InvalidData("qwen4exp: eos_token_id is not an integer".into()))
}

/// Fill the PLE hash buffers into an already-built `ModelConfig.qwen4exp`.
/// The buffers are the only qwen4exp values not in `config.json`, so the
/// converter injects them before the canonical emitter runs; every other key
/// comes from `ModelConfig` (built by `HfConfig::to_model_config`).
pub(crate) fn inject_ple(
    config: &mut crate::model::ModelConfig,
    loader: &SafeTensorsLoader,
) -> Result<(), GgufError> {
    let Some(consts) = ple_consts(loader)? else {
        return Ok(());
    };
    let Some(qe) = config.qwen4exp.as_mut() else {
        return Ok(());
    };
    let narrow = |vals: &[u64], what: &str| -> Result<Vec<u32>, GgufError> {
        vals.iter()
            .map(|&v| {
                u32::try_from(v).map_err(|_| {
                    GgufError::InvalidData(format!("qwen4exp: PLE {what} {v} exceeds u32"))
                })
            })
            .collect()
    };
    qe.ple_layer_multipliers = consts.layer_multipliers;
    qe.ple_head_offsets = narrow(&consts.head_offsets, "head offset")?;
    qe.ple_head_vocab_sizes = narrow(&consts.head_vocab_sizes, "head vocab size")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A minimal but complete qwen4exp config, with `extra` spliced in.
    fn config(extra: &str) -> HfConfig {
        let json = format!(
            r#"{{"model_type":"qwen4_exp","hidden_size":64,"vocab_size":128,
                "num_hidden_layers":4,"num_attention_heads":4,"head_dim":16,
                "hc_count":4,"hc_lowrank":8,"indexer_n_heads":2,"indexer_head_dim":8,
                "indexer_budget":8,"indexer_compress_ratio":2,"num_experts":4,
                "num_experts_per_tok":2,"moe_intermediate_size":16,
                "linear_conv_kernel_dim":4,"linear_num_value_heads":4,
                "linear_value_head_dim":8,"linear_key_head_dim":8,
                "linear_num_key_heads":2,"ple_layer_ids":[]{extra}}}"#
        );
        HfConfig::from_json(&json).unwrap()
    }

    fn err(hf: &HfConfig) -> String {
        match crate::model::qwen4exp::qwen4exp_from_hf(hf, 4) {
            Err(crate::model::ModelError::ConfigError(m)) => m,
            other => panic!("expected ConfigError, got {other:?}"),
        }
    }

    /// An unrecognised sparse-layer spelling must be refused, not silently
    /// emitted as a zero block schedule (which disables QSA).
    #[test]
    fn refuses_an_unknown_layer_type() {
        let m = err(&config(
            r#","layer_types":["linear_attention","mystery","linear_attention","linear_attention"]"#,
        ));
        assert!(
            m.contains("neither linear_attention nor qwen_sparse_attention"),
            "{m}"
        );
    }

    /// A zero interval would divide by zero in the derived schedule.
    #[test]
    fn refuses_a_zero_attention_interval() {
        let m = err(&config(r#","full_attention_interval":0"#));
        assert!(m.contains("full_attention_interval must be nonzero"), "{m}");
    }

    /// A `layer_types` array that does not cover every layer is refused.
    #[test]
    fn refuses_a_layer_types_length_mismatch() {
        let m = err(&config(r#","layer_types":["linear_attention"]"#));
        assert!(m.contains("layer_types has 1 entries, expected 4"), "{m}");
    }

    /// Missing `ple_layer_ids` is an error, not "no PLE": defaulting it would
    /// silently drop the per-layer embedding path from a checkpoint that has
    /// the tensors.
    #[test]
    fn refuses_a_missing_ple_layer_ids() {
        let json = r#"{"model_type":"qwen4_exp","hidden_size":64,"vocab_size":128,
            "num_hidden_layers":4,"num_attention_heads":4,"head_dim":16,"hc_count":4,
            "hc_lowrank":8,"indexer_n_heads":2,"indexer_head_dim":8,"indexer_budget":8,
            "indexer_compress_ratio":2,"num_experts":4,"num_experts_per_tok":2,
            "moe_intermediate_size":16,
            "linear_conv_kernel_dim":4,"linear_num_value_heads":4,
            "linear_value_head_dim":8,"linear_key_head_dim":8,"linear_num_key_heads":2}"#;
        let hf = HfConfig::from_json(json).unwrap();
        assert!(err(&hf).contains("missing ple_layer_ids"), "{}", err(&hf));
    }
}
