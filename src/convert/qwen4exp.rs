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

fn u32_kv(kv: &mut Vec<(String, MetadataValue)>, arch: &str, key: &str, v: usize) {
    kv.push((format!("{arch}.{key}"), MetadataValue::Uint32(v as u32)));
}

fn u32_array(vals: &[u32]) -> MetadataValue {
    MetadataValue::Array(MetadataArray {
        values: vals.iter().map(|&v| MetadataValue::Uint32(v)).collect(),
    })
}

fn i32_array(vals: &[i32]) -> MetadataValue {
    MetadataValue::Array(MetadataArray {
        values: vals.iter().map(|&v| MetadataValue::Int32(v)).collect(),
    })
}

fn u64_array(vals: &[u64]) -> MetadataValue {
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

/// Emit the `qwen4exp.*` metadata `parse_qwen4exp_config` and the shared
/// `parse_config` reads require, plus `general.architecture`.
pub(crate) fn metadata(
    hf: &HfConfig,
    arch: &str,
    ple: Option<&PleConsts>,
) -> Result<Vec<(String, MetadataValue)>, GgufError> {
    let missing = |k: &str| GgufError::InvalidData(format!("qwen4exp: missing {k} in config.json"));

    let hidden = hf.hidden_size.ok_or_else(|| missing("hidden_size"))?;
    let vocab = hf.vocab_size.ok_or_else(|| missing("vocab_size"))?;
    let n_layers = hf
        .num_hidden_layers
        .ok_or_else(|| missing("num_hidden_layers"))?;
    let n_heads = hf
        .num_attention_heads
        .ok_or_else(|| missing("num_attention_heads"))?;
    let n_kv = hf.num_key_value_heads.unwrap_or(n_heads);
    let head_dim = hf.head_dim.ok_or_else(|| missing("head_dim"))?;
    let ctx = hf.max_position_embeddings.unwrap_or(0);
    let eps = hf.rms_norm_eps.unwrap_or(1e-5);

    let hc_count = hf.hc_count.ok_or_else(|| missing("hc_count"))?;
    let hc_low_rank = hf.hc_lowrank.ok_or_else(|| missing("hc_lowrank"))?;
    let idx_n_heads = hf
        .indexer_n_heads
        .ok_or_else(|| missing("indexer_n_heads"))?;
    let idx_head_dim = hf
        .indexer_head_dim
        .ok_or_else(|| missing("indexer_head_dim"))?;
    let idx_top_k = hf.indexer_budget.ok_or_else(|| missing("indexer_budget"))?;
    let idx_ratio = hf.indexer_compress_ratio.unwrap_or(0);

    let n_experts = hf.num_experts.ok_or_else(|| missing("num_experts"))?;
    let used_experts = hf
        .num_experts_per_tok
        .ok_or_else(|| missing("num_experts_per_tok"))?;
    let expert_ff = hf
        .moe_intermediate_size
        .ok_or_else(|| missing("moe_intermediate_size"))?;
    let shared_ff = hf.shared_expert_intermediate_size.unwrap_or(0);

    let conv = hf
        .linear_conv_kernel_dim
        .ok_or_else(|| missing("linear_conv_kernel_dim"))?;
    let v_heads = hf
        .linear_num_value_heads
        .ok_or_else(|| missing("linear_num_value_heads"))?;
    let v_head_dim = hf
        .linear_value_head_dim
        .ok_or_else(|| missing("linear_value_head_dim"))?;
    let k_head_dim = hf
        .linear_key_head_dim
        .ok_or_else(|| missing("linear_key_head_dim"))?;
    let k_heads = hf
        .linear_num_key_heads
        .ok_or_else(|| missing("linear_num_key_heads"))?;

    let rope_base = hf.rope_theta.unwrap_or(10000.0);
    let prf = hf.partial_rotary_factor.unwrap_or(1.0);
    let rope_dims = (head_dim as f32 * prf) as usize;

    // ---- layer schedule ----
    // HF `layer_types` when present, else derived from the attention stride.
    // `attention.compress_ratios` MUST carry the per-layer QSA block size
    // (`indexer_compress_ratio` on sparse layers, 0 elsewhere); emitting all
    // zeros silently skips QSA.
    let layer_types: Vec<String> = match &hf.layer_types {
        Some(t) if t.len() == n_layers => t.clone(),
        Some(t) => {
            return Err(GgufError::InvalidData(format!(
                "qwen4exp: layer_types has {} entries, expected {n_layers}",
                t.len()
            )));
        }
        None => {
            let interval = hf.full_attention_interval.unwrap_or(4);
            if interval == 0 {
                return Err(GgufError::InvalidData(
                    "qwen4exp: full_attention_interval must be nonzero".into(),
                ));
            }
            (0..n_layers)
                .map(|i| {
                    if (i + 1) % interval == 0 {
                        "qwen_sparse_attention"
                    } else {
                        "linear_attention"
                    }
                    .to_string()
                })
                .collect()
        }
    };
    // A sparse layer needs its block size. Refusing a missing ratio keeps the
    // converter from emitting the all-zero schedule the loader now warns about.
    if layer_types.iter().any(|t| t == "qwen_sparse_attention")
        && hf.indexer_compress_ratio.is_none()
    {
        return Err(GgufError::InvalidData(
            "qwen4exp: missing indexer_compress_ratio for a qwen_sparse_attention layer".into(),
        ));
    }
    // A type this build does not know is refused rather than silently treated
    // as dense: an unrecognized sparse-layer spelling would otherwise emit a
    // zero block schedule and disable QSA without a word.
    for (i, t) in layer_types.iter().enumerate() {
        if t != "linear_attention" && t != "qwen_sparse_attention" {
            return Err(GgufError::InvalidData(format!(
                "qwen4exp: layer_types[{i}] = {t:?} is neither linear_attention nor qwen_sparse_attention"
            )));
        }
    }
    let recurrent: Vec<u32> = layer_types
        .iter()
        .map(|t| u32::from(t == "linear_attention"))
        .collect();
    let compress: Vec<u32> = layer_types
        .iter()
        .map(|t| {
            if t == "qwen_sparse_attention" {
                idx_ratio as u32
            } else {
                0
            }
        })
        .collect();

    let mut kv: Vec<(String, MetadataValue)> = Vec::new();
    kv.push((
        "general.architecture".to_string(),
        MetadataValue::String(arch.to_string()),
    ));

    u32_kv(&mut kv, arch, "vocab_size", vocab);
    u32_kv(&mut kv, arch, "embedding_length", hidden);
    u32_kv(&mut kv, arch, "block_count", n_layers);
    u32_kv(&mut kv, arch, "context_length", ctx);
    u32_kv(&mut kv, arch, "attention.head_count", n_heads);
    u32_kv(&mut kv, arch, "attention.head_count_kv", n_kv);
    u32_kv(&mut kv, arch, "attention.key_length", head_dim);
    u32_kv(&mut kv, arch, "attention.value_length", head_dim);
    kv.push((
        format!("{arch}.attention.layer_norm_rms_epsilon"),
        MetadataValue::Float32(eps),
    ));
    kv.push((
        format!("{arch}.rope.freq_base"),
        MetadataValue::Float32(rope_base),
    ));
    u32_kv(&mut kv, arch, "rope.dimension_count", rope_dims);
    // Text-only M-RoPE is standard RoPE; the oracle pins the four-section
    // form regardless of the multimodal `mrope_section`.
    kv.push((
        format!("{arch}.rope.dimension_sections"),
        i32_array(&[1, 1, 1, 1]),
    ));

    u32_kv(&mut kv, arch, "hyper_connection.count", hc_count);
    u32_kv(&mut kv, arch, "hyper_connection.low_rank", hc_low_rank);
    u32_kv(&mut kv, arch, "attention.indexer.head_count", idx_n_heads);
    u32_kv(&mut kv, arch, "attention.indexer.key_length", idx_head_dim);
    u32_kv(&mut kv, arch, "attention.indexer.top_k", idx_top_k);
    kv.push((
        format!("{arch}.attention.compress_ratios"),
        u32_array(&compress),
    ));
    kv.push((
        format!("{arch}.attention.recurrent_layers"),
        u32_array(&recurrent),
    ));
    u32_kv(
        &mut kv,
        arch,
        "full_attention_interval",
        hf.full_attention_interval.unwrap_or(4),
    );

    u32_kv(&mut kv, arch, "expert_count", n_experts);
    u32_kv(&mut kv, arch, "expert_used_count", used_experts);
    u32_kv(&mut kv, arch, "expert_feed_forward_length", expert_ff);
    u32_kv(
        &mut kv,
        arch,
        "expert_shared_feed_forward_length",
        shared_ff,
    );
    if hf.norm_topk_prob == Some(true) {
        kv.push((
            format!("{arch}.expert_weights_norm"),
            MetadataValue::Bool(true),
        ));
    }

    u32_kv(&mut kv, arch, "ssm.conv_kernel", conv);
    let inner = v_heads
        .checked_mul(v_head_dim)
        .ok_or_else(|| GgufError::InvalidData("qwen4exp: ssm.inner_size overflows".into()))?;
    u32_kv(&mut kv, arch, "ssm.inner_size", inner);
    u32_kv(&mut kv, arch, "ssm.state_size", k_head_dim);
    u32_kv(&mut kv, arch, "ssm.time_step_rank", v_heads);
    u32_kv(&mut kv, arch, "ssm.group_count", k_heads);

    // ---- PLE ----
    // Required, not defaulted: absent and empty are indistinguishable under
    // `unwrap_or_default()`, and treating a missing key as "no PLE" silently
    // drops the per-layer embedding path from a checkpoint that has the
    // tensors. The HuggingFace oracle reads this key directly and fails loudly.
    let ple_ids = hf
        .ple_layer_ids
        .clone()
        .ok_or_else(|| missing("ple_layer_ids"))?;
    let ple_layers: Vec<u32> = (0..n_layers)
        .filter(|i| ple_ids.contains(&(i + 1)))
        .map(|i| i as u32)
        .collect();
    kv.push((format!("{arch}.ple.layers"), u32_array(&ple_layers)));
    if !ple_layers.is_empty() {
        let ngram = hf.ngram_size.ok_or_else(|| missing("ngram_size"))?;
        let per_ngram = hf
            .heads_per_ngram
            .ok_or_else(|| missing("heads_per_ngram"))?;
        let ple_conv = hf
            .ple_conv_kernel_size
            .ok_or_else(|| missing("ple_conv_kernel_size"))?;
        let total_ngram_heads = ngram
            .checked_sub(1)
            .and_then(|n| n.checked_mul(per_ngram))
            .ok_or_else(|| {
                GgufError::InvalidData(format!(
                    "qwen4exp: ngram_size {ngram} * heads_per_ngram {per_ngram} is invalid"
                ))
            })?;
        if total_ngram_heads == 0 {
            return Err(GgufError::InvalidData(
                "qwen4exp: (ngram_size - 1) * heads_per_ngram is zero".into(),
            ));
        }
        let row_width = hf.ple_embed_dim.unwrap_or(hidden) / total_ngram_heads;
        u32_kv(&mut kv, arch, "ple.ngram_size", ngram);
        u32_kv(&mut kv, arch, "ple.heads_per_ngram", per_ngram);
        u32_kv(&mut kv, arch, "ple.conv_kernel", ple_conv);
        u32_kv(
            &mut kv,
            arch,
            "ple.eos_token_id",
            eos_token_id(hf)? as usize,
        );
        u32_kv(&mut kv, arch, "embedding_length_per_layer_input", row_width);
        let consts = ple.ok_or_else(|| {
            GgufError::InvalidData("qwen4exp: PLE layer declared but constants missing".into())
        })?;
        kv.push((
            format!("{arch}.ple.layer_multipliers"),
            u64_array(&consts.layer_multipliers),
        ));
        kv.push((
            format!("{arch}.ple.head_offsets"),
            u64_array(&consts.head_offsets),
        ));
        kv.push((
            format!("{arch}.ple.head_vocab_sizes"),
            u64_array(&consts.head_vocab_sizes),
        ));
    }

    Ok(kv)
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
        match metadata(hf, "qwen4exp", None) {
            Err(GgufError::InvalidData(m)) => m,
            other => panic!("expected InvalidData, got {other:?}"),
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
