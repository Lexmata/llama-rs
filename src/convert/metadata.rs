//! `ModelConfig` -> GGUF metadata key/value pairs.
//!
//! The offline converter writes GGUF files, and a GGUF with tensors but no
//! architecture metadata is unloadable: `ModelLoader::parse_config` reads
//! every structural dimension out of `<arch>.*` keys and errors on the first
//! one missing.
//!
//! The emitter is deliberately driven from [`ModelConfig`] rather than from
//! `HfConfig`. `ModelConfig` is the normalized form that BOTH sides already
//! produce -- `HfConfig::to_model_config` on the way in, `parse_config` on
//! the way out -- so emitting from it gives an exact round-trip oracle:
//! `HfConfig -> ModelConfig -> GGUF -> ModelConfig` must be the identity.
//! Emitting from `HfConfig` instead would mean re-deriving every
//! architecture quirk a second time, with nothing to check it against.
//!
//! Keys are only emitted for values `parse_config` actually reads back.
//! Writing a key nothing consumes is not free: it becomes a de-facto part of
//! the file format that a future reader may start trusting.

use crate::gguf::MetadataValue;
use crate::model::{ModelConfig, RopeScalingType};

/// GGUF metadata key prefix for an architecture.
///
/// This is the string the file's own `general.architecture` declares, which
/// is not always `Architecture::as_str()`. GLM-5.2's real GGUF declares
/// `glm-dsa` and namespaces its keys under that, while the HF `model_type`
/// is `glm_moe_dsa`; `parse_config` special-cases the same way, and the two
/// must agree or nothing round-trips.
pub(crate) fn arch_key_prefix(architecture: &crate::model::Architecture) -> &'static str {
    if matches!(architecture, crate::model::Architecture::GlmMoeDsa) {
        "glm-dsa"
    } else {
        architecture.as_str()
    }
}

/// Emit the architecture metadata for `config`.
///
/// `arch` must be the prefix from [`arch_key_prefix`], and is also written as
/// `general.architecture`.
pub(crate) fn model_config_to_metadata(
    config: &ModelConfig,
    arch: &str,
) -> Vec<(String, MetadataValue)> {
    let mut kv: Vec<(String, MetadataValue)> = Vec::new();

    kv.push((
        "general.architecture".to_string(),
        MetadataValue::String(arch.to_string()),
    ));

    // Core dimensions. `block_count` is the count parse_config subtracts
    // nextn_predict_layers from, so it must be written INCLUSIVE of the MTP
    // block -- writing num_layers here would silently drop a layer on
    // reload for any model with an MTP head.
    push_u32(&mut kv, arch, "vocab_size", config.vocab_size);
    push_u32(&mut kv, arch, "embedding_length", config.hidden_size);
    push_u32(
        &mut kv,
        arch,
        "feed_forward_length",
        config.intermediate_size,
    );
    push_u32(
        &mut kv,
        arch,
        "block_count",
        config.num_layers + config.num_nextn_predict_layers,
    );
    push_u32(&mut kv, arch, "attention.head_count", config.num_heads);
    push_u32(
        &mut kv,
        arch,
        "attention.head_count_kv",
        config.num_kv_heads,
    );
    push_u32(&mut kv, arch, "context_length", config.max_seq_len);
    push_u32(&mut kv, arch, "attention.key_length", config.key_length);
    push_u32(&mut kv, arch, "attention.value_length", config.value_length);

    kv.push((
        format!("{arch}.attention.layer_norm_rms_epsilon"),
        MetadataValue::Float32(config.norm_eps),
    ));

    // RoPE.
    kv.push((
        format!("{arch}.rope.freq_base"),
        MetadataValue::Float32(config.rope_config.freq_base),
    ));
    // For an MLA model this key is the PARTIAL-RoPE dim, not the full head
    // dim: `parse_config` reads it back both as `rope_config.n_dims` and as
    // `mla.qk_rope_head_dim`, and derives `qk_nope = key_length_mla - it`.
    // Emitting `n_dims` (which `to_model_config` sets to head_dim) made that
    // subtraction saturate to zero -- silently, since nothing downstream
    // rejects a zero head dim.
    let rope_dims = if config.mla.kv_lora_rank > 0 && config.mla.qk_rope_head_dim > 0 {
        config.mla.qk_rope_head_dim
    } else {
        config.rope_config.n_dims
    };
    push_u32(&mut kv, arch, "rope.dimension_count", rope_dims);
    if config.rope_config.scaling_type != RopeScalingType::None {
        kv.push((
            format!("{arch}.rope.scaling.type"),
            MetadataValue::String(rope_scaling_name(config.rope_config.scaling_type).to_string()),
        ));
        kv.push((
            format!("{arch}.rope.scaling.factor"),
            MetadataValue::Float32(config.rope_config.freq_scale),
        ));
        push_u32(
            &mut kv,
            arch,
            "rope.scaling.original_context_length",
            config.rope_config.original_max_position_embeddings,
        );
    }

    // MoE. Emitted only when the model actually has experts: a dense model
    // with `expert_count = 0` written out reads back as a MoE model with no
    // experts, which is a different (and broken) thing.
    if config.num_experts > 0 {
        push_u32(&mut kv, arch, "expert_count", config.num_experts);
        push_u32(
            &mut kv,
            arch,
            "expert_used_count",
            config.num_experts_per_token,
        );
        push_u32(
            &mut kv,
            arch,
            "expert_feed_forward_length",
            config.expert_intermediate_size,
        );
        push_u32(
            &mut kv,
            arch,
            "expert_shared_count",
            config.deepseek_moe.n_shared_experts,
        );
        push_u32(
            &mut kv,
            arch,
            "leading_dense_block_count",
            config.deepseek_moe.first_k_dense_replace,
        );
        push_u32(
            &mut kv,
            arch,
            "expert_group_count",
            config.deepseek_moe.n_group,
        );
        // The GGUF loader reads this key back into the MLA router's
        // `deepseek_moe.norm_topk_prob` for MLA families and into
        // `moe_renormalize_topk` for every other MoE (Qwen2/3-MoE,
        // Qwen3Next, ...), so write the flag that family actually uses.
        let renormalize = if crate::model::Architecture::from_gguf_str(arch).uses_mla() {
            config.deepseek_moe.norm_topk_prob
        } else {
            config.moe_renormalize_topk
        };
        kv.push((
            format!("{arch}.expert_weights_norm"),
            MetadataValue::Bool(renormalize),
        ));
    }

    // MLA (DeepSeek / GLM family). kv_lora_rank of 0 means the model does
    // not use MLA at all.
    if config.mla.kv_lora_rank > 0 {
        push_u32(
            &mut kv,
            arch,
            "attention.kv_lora_rank",
            config.mla.kv_lora_rank,
        );
        if let Some(q) = config.mla.q_lora_rank {
            push_u32(&mut kv, arch, "attention.q_lora_rank", q);
        }
        // The full per-head key dim, not just the nope part: the reader
        // recovers `qk_nope` by subtracting the rope dim from this. Writing
        // `qk_nope_head_dim` here made it come back as `qk_nope - qk_rope`,
        // or zero once the subtraction saturated -- which is exactly what
        // the round-trip assertions caught.
        push_u32(
            &mut kv,
            arch,
            "attention.key_length_mla",
            config.mla.qk_nope_head_dim + config.mla.qk_rope_head_dim,
        );
        push_u32(
            &mut kv,
            arch,
            "attention.value_length_mla",
            config.mla.v_head_dim,
        );
    }

    if config.num_nextn_predict_layers > 0 {
        push_u32(
            &mut kv,
            arch,
            "nextn_predict_layers",
            config.num_nextn_predict_layers,
        );
    }

    if config.sliding_window > 0 {
        push_u32(
            &mut kv,
            arch,
            "attention.sliding_window",
            config.sliding_window,
        );
    }

    if let Some(qe) = &config.qwen4exp {
        use super::qwen4exp::{i32_array, u32_array, u64_array};
        // Text-only M-RoPE is standard RoPE; the four-section form is pinned
        // regardless of the multimodal `mrope_section`.
        kv.push((
            format!("{arch}.rope.dimension_sections"),
            i32_array(&[1, 1, 1, 1]),
        ));
        push_u32(&mut kv, arch, "hyper_connection.count", qe.hc_count);
        push_u32(&mut kv, arch, "hyper_connection.low_rank", qe.hc_low_rank);
        if let Some(q) = &config.qsa {
            push_u32(
                &mut kv,
                arch,
                "attention.indexer.head_count",
                q.index_n_heads,
            );
            push_u32(
                &mut kv,
                arch,
                "attention.indexer.key_length",
                q.index_head_dim,
            );
            push_u32(&mut kv, arch, "attention.indexer.top_k", q.index_top_k);
        }
        kv.push((
            format!("{arch}.attention.compress_ratios"),
            u32_array(&qe.compress_ratios),
        ));
        let recurrent: Vec<u32> = qe.recurrent_layers.iter().map(|&b| u32::from(b)).collect();
        kv.push((
            format!("{arch}.attention.recurrent_layers"),
            u32_array(&recurrent),
        ));
        push_u32(
            &mut kv,
            arch,
            "full_attention_interval",
            qe.full_attention_interval,
        );
        push_u32(
            &mut kv,
            arch,
            "expert_shared_feed_forward_length",
            qe.shared_expert_ff,
        );
        push_u32(&mut kv, arch, "ssm.conv_kernel", config.ssm_conv_kernel);
        push_u32(&mut kv, arch, "ssm.inner_size", config.ssm_d_inner);
        push_u32(&mut kv, arch, "ssm.state_size", config.ssm_d_state);
        push_u32(&mut kv, arch, "ssm.time_step_rank", config.ssm_dt_rank);
        push_u32(&mut kv, arch, "ssm.group_count", config.ssm_n_group);

        let ple_layers: Vec<u32> = qe
            .ple_layers
            .iter()
            .enumerate()
            .filter(|&(_, &b)| b)
            .map(|(i, _)| i as u32)
            .collect();
        kv.push((format!("{arch}.ple.layers"), u32_array(&ple_layers)));
        if !ple_layers.is_empty() {
            push_u32(&mut kv, arch, "ple.ngram_size", qe.ple_ngram_size);
            push_u32(&mut kv, arch, "ple.heads_per_ngram", qe.ple_heads_per_ngram);
            push_u32(&mut kv, arch, "ple.conv_kernel", qe.ple_conv_kernel);
            push_u32(
                &mut kv,
                arch,
                "ple.eos_token_id",
                qe.ple_eos_token_id as usize,
            );
            push_u32(
                &mut kv,
                arch,
                "embedding_length_per_layer_input",
                qe.ple_head_dim,
            );
            kv.push((
                format!("{arch}.ple.layer_multipliers"),
                u64_array(&qe.ple_layer_multipliers),
            ));
            let offsets: Vec<u64> = qe.ple_head_offsets.iter().map(|&v| v as u64).collect();
            kv.push((format!("{arch}.ple.head_offsets"), u64_array(&offsets)));
            let sizes: Vec<u64> = qe.ple_head_vocab_sizes.iter().map(|&v| v as u64).collect();
            kv.push((format!("{arch}.ple.head_vocab_sizes"), u64_array(&sizes)));
        }
    }

    kv
}

/// Push a `<arch>.<key>` u32. A free function rather than a closure so it
/// does not hold a mutable borrow of `kv` across the direct pushes.
fn push_u32(kv: &mut Vec<(String, MetadataValue)>, arch: &str, key: &str, value: usize) {
    kv.push((format!("{arch}.{key}"), MetadataValue::Uint32(value as u32)));
}

fn rope_scaling_name(t: RopeScalingType) -> &'static str {
    match t {
        RopeScalingType::None => "none",
        RopeScalingType::Linear => "linear",
        RopeScalingType::Yarn => "yarn",
        RopeScalingType::DynamicNtk => "dynamic",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{GgufBuilder, GgufFile, TensorToWrite};
    use crate::model::HfConfig;

    /// A DeepSeek-V2-shaped config.json, which exercises the MLA and
    /// DeepSeek-MoE branches as well as the dense core.
    fn deepseek_config_json() -> &'static str {
        r#"{
            "model_type": "deepseek_v2",
            "vocab_size": 1024,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "max_position_embeddings": 512,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "kv_lora_rank": 16,
            "q_lora_rank": 32,
            "qk_nope_head_dim": 16,
            "qk_rope_head_dim": 8,
            "v_head_dim": 16,
            "moe_intermediate_size": 32,
            "n_routed_experts": 8,
            "num_experts_per_tok": 2,
            "n_shared_experts": 1,
            "first_k_dense_replace": 1,
            "moe_layer_freq": 1,
            "n_group": 2,
            "norm_topk_prob": true,
            "scoring_func": "softmax",
            "topk_method": "greedy"
        }"#
    }

    /// The load-bearing property of the whole emitter: what
    /// `HfConfig::to_model_config` produces must survive a trip through GGUF
    /// metadata and come back out of `ModelLoader`'s own reader unchanged.
    ///
    /// Emitting from `ModelConfig` is what makes this checkable at all --
    /// both sides speak the same type, so the assertion is an equality
    /// rather than a hand-maintained list of keys that drifts.
    #[test]
    fn model_config_survives_a_round_trip_through_gguf_metadata() {
        let hf = HfConfig::from_json(deepseek_config_json()).unwrap();
        let original = hf.to_model_config().unwrap();
        let arch = "deepseek2";

        let mut b = GgufBuilder::new().version(3).architecture(arch);
        for (k, v) in model_config_to_metadata(&original, arch) {
            b = b.metadata(k, v);
        }
        // A GGUF with no tensors is legal but pointless; give it one so the
        // file exercises the real writer path.
        b = b.tensor(TensorToWrite::new(
            "token_embd.weight",
            vec![64, 1024],
            crate::gguf::GgmlType::F32,
            vec![0u8; 64 * 1024 * 4],
        ));

        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("model.gguf");
        b.write_to_file(&path).unwrap();

        let gguf = GgufFile::open(&path).unwrap();
        let reparsed =
            crate::model::ModelLoader::parse_config(&gguf, &crate::model::Architecture::DeepSeekV2)
                .unwrap();

        assert_eq!(reparsed.vocab_size, original.vocab_size);
        assert_eq!(reparsed.hidden_size, original.hidden_size);
        assert_eq!(reparsed.intermediate_size, original.intermediate_size);
        assert_eq!(reparsed.num_layers, original.num_layers);
        assert_eq!(reparsed.num_heads, original.num_heads);
        assert_eq!(reparsed.num_kv_heads, original.num_kv_heads);
        assert_eq!(reparsed.max_seq_len, original.max_seq_len);
        assert_eq!(reparsed.num_experts, original.num_experts);
        assert_eq!(
            reparsed.num_experts_per_token,
            original.num_experts_per_token
        );
        assert_eq!(
            reparsed.expert_intermediate_size,
            original.expert_intermediate_size
        );
        assert_eq!(reparsed.mla.kv_lora_rank, original.mla.kv_lora_rank);
        assert_eq!(reparsed.mla.q_lora_rank, original.mla.q_lora_rank);
        assert_eq!(
            reparsed.deepseek_moe.n_shared_experts,
            original.deepseek_moe.n_shared_experts
        );
        assert_eq!(
            reparsed.deepseek_moe.first_k_dense_replace,
            original.deepseek_moe.first_k_dense_replace
        );
        // Everything below was emitted but unasserted, and `parse_config`
        // DEFAULTS every one of these when the key is absent -- so dropping
        // the emitter's `push_u32` for any of them was a silent no-op that
        // this round-trip still passed. Verified: commenting out
        // `attention.key_length` left the suite green before these landed.
        //
        // The DeepSeek fixture is chosen so these differ from the reader's
        // defaults: `key_length` is qk_nope + qk_rope = 24, where the default
        // would be hidden_size / head_count = 16, so the assertion is
        // load-bearing rather than accidentally-equal.
        assert_eq!(reparsed.key_length, original.key_length);
        assert_eq!(reparsed.value_length, original.value_length);
        // `rope_config.n_dims` is deliberately NOT asserted here: on an MLA
        // model the GGUF key carries the partial-RoPE dim while
        // `to_model_config` sets n_dims to head_dim, so the two paths
        // legitimately differ about that one field. What matters for MLA is
        // that the head dims below survive, and they do.
        assert_eq!(reparsed.mla.qk_rope_head_dim, original.mla.qk_rope_head_dim);
        assert_eq!(reparsed.deepseek_moe.n_group, original.deepseek_moe.n_group);
        assert_eq!(
            reparsed.deepseek_moe.norm_topk_prob,
            original.deepseek_moe.norm_topk_prob
        );
        assert_eq!(reparsed.mla.qk_nope_head_dim, original.mla.qk_nope_head_dim);
        assert_eq!(reparsed.mla.v_head_dim, original.mla.v_head_dim);

        assert!((reparsed.norm_eps - original.norm_eps).abs() < 1e-9);
        assert!((reparsed.rope_config.freq_base - original.rope_config.freq_base).abs() < 1e-3);
    }

    /// `block_count` is written inclusive of the MTP block because
    /// `parse_config` subtracts `nextn_predict_layers` from it. Writing
    /// `num_layers` instead silently drops a transformer layer on reload for
    /// every model with an MTP head.
    #[test]
    fn block_count_includes_the_nextn_block() {
        let hf = HfConfig::from_json(deepseek_config_json()).unwrap();
        let mut cfg = hf.to_model_config().unwrap();
        cfg.num_nextn_predict_layers = 1;

        let kv = model_config_to_metadata(&cfg, "deepseek2");
        let block_count = kv
            .iter()
            .find(|(k, _)| k == "deepseek2.block_count")
            .map(|(_, v)| v.clone())
            .expect("block_count must be emitted");
        assert!(
            matches!(block_count, MetadataValue::Uint32(n) if n as usize == cfg.num_layers + 1),
            "block_count must include the nextn block, got {block_count:?}"
        );
    }

    /// A dense model must not acquire MoE or MLA keys. Emitting
    /// `expert_count = 0` reads back as "a MoE model with no experts", which
    /// is a different and broken thing from "not a MoE model".
    #[test]
    fn a_dense_model_emits_no_moe_or_mla_keys() {
        let hf = HfConfig::from_json(
            r#"{
                "model_type": "llama",
                "vocab_size": 1024,
                "hidden_size": 64,
                "intermediate_size": 128,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 4,
                "max_position_embeddings": 512,
                "rms_norm_eps": 1e-6
            }"#,
        )
        .unwrap();
        let cfg = hf.to_model_config().unwrap();
        let keys: Vec<String> = model_config_to_metadata(&cfg, "llama")
            .into_iter()
            .map(|(k, _)| k)
            .collect();

        for forbidden in [
            "llama.expert_count",
            "llama.expert_used_count",
            "llama.attention.kv_lora_rank",
            "llama.nextn_predict_layers",
        ] {
            assert!(
                !keys.contains(&forbidden.to_string()),
                "dense model must not emit {forbidden}; got {keys:?}"
            );
        }
    }
}

#[cfg(test)]
mod tokenizer_tests {
    use crate::gguf::{GgmlType, GgufBuilder, GgufFile, TensorToWrite};
    use crate::tokenizer::Tokenizer;

    /// A small but real BPE tokenizer.json: byte-level vocab plus merges, so
    /// the merge-ordering path is exercised rather than skipped.
    fn tokenizer_json() -> String {
        // Vocabulary must contain every merge operand and result.
        let vocab = [
            "<unk>", "<s>", "</s>", "a", "b", "c", "ab", "bc", "abc", "Ġ", "Ġa",
            // A byte-fallback token, so TokenType::Byte's numbering (6) is
            // reachable at all -- without one, swapping 6 for any other
            // value in the emitter's match is invisible.
            "<0x0A>",
        ];
        let vocab_entries: Vec<String> = vocab
            .iter()
            .enumerate()
            .map(|(i, t)| format!("\"{t}\":{i}"))
            .collect();
        // Order matters: index == merge priority. "Ġ a" is deliberately
        // FIRST even though its operand ids (9, 3) are the highest, so
        // priority order and operand-id order disagree. With the natural
        // ordering they coincide, and sorting the emitted merges by operand
        // id instead of by priority becomes an undetectable no-op.
        let merges = ["Ġ a", "a b", "b c", "ab c"];
        let merge_entries: Vec<String> = merges.iter().map(|m| format!("\"{m}\"")).collect();
        format!(
            r#"{{
                "model": {{
                    "type": "BPE",
                    "vocab": {{{}}},
                    "merges": [{}]
                }},
                "added_tokens": [
                    {{"id": 1, "content": "<s>", "special": true}},
                    {{"id": 2, "content": "</s>", "special": true}}
                ]
            }}"#,
            vocab_entries.join(","),
            merge_entries.join(",")
        )
    }

    fn write_gguf_with(
        kv: Vec<(String, crate::gguf::MetadataValue)>,
    ) -> (tempfile::TempDir, std::path::PathBuf) {
        let mut b = GgufBuilder::new().version(3).architecture("llama");
        for (k, v) in kv {
            b = b.metadata(k, v);
        }
        b = b.tensor(TensorToWrite::new(
            "token_embd.weight",
            vec![4, 11],
            GgmlType::F32,
            vec![0u8; 4 * 11 * 4],
        ));
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("t.gguf");
        b.write_to_file(&path).unwrap();
        (dir, path)
    }

    /// The tokenizer must survive `tokenizer.json -> GGUF -> Tokenizer` and
    /// still produce the SAME token ids. Comparing vocabularies is not
    /// enough: merge priority is carried by array ORDER, so a tokenizer with
    /// identical tokens and shuffled merges encodes differently while
    /// looking correct in every field-by-field check.
    #[test]
    fn tokenizer_encodes_identically_after_a_gguf_round_trip() {
        let src = Tokenizer::from_hf_json_str(&tokenizer_json()).unwrap();
        let (_dir, path) = write_gguf_with(src.to_gguf_metadata());
        let gguf = GgufFile::open(&path).unwrap();
        let restored = Tokenizer::from_gguf(&gguf).unwrap();

        for text in ["abc", "a b c", "ab", "Ġa", "cba", ""] {
            let a = src.encode(text, false).unwrap();
            let b = restored.encode(text, false).unwrap();
            assert_eq!(a, b, "encoding of {text:?} changed across the round trip");
        }

        assert_eq!(restored.vocab_size, src.vocab_size);
        assert_eq!(
            restored.special_tokens.bos_token_id,
            src.special_tokens.bos_token_id
        );
        assert_eq!(
            restored.special_tokens.eos_token_id,
            src.special_tokens.eos_token_id
        );
    }

    /// A tokenizer with no BOS/EOS whose vocab holds plain `<s>`/`</s>`
    /// pieces must not gain them on reload: export omits the id keys and
    /// the pieces stay `Normal`, so the GGUF fallback (control-typed
    /// markers only) does not pick them.
    #[test]
    fn missing_bos_eos_survive_a_gguf_round_trip() {
        let json = r#"{
            "model": {"type": "BPE", "vocab": {"a": 0, "<s>": 1, "</s>": 2}, "merges": []},
            "added_tokens": []
        }"#;
        let mut src = Tokenizer::from_hf_json_str(json).unwrap();
        src.special_tokens.bos_token_id = crate::tokenizer::NO_TOKEN;
        src.special_tokens.eos_token_id = crate::tokenizer::NO_TOKEN;
        let (_dir, path) = write_gguf_with(src.to_gguf_metadata());
        let gguf = GgufFile::open(&path).unwrap();
        let restored = Tokenizer::from_gguf(&gguf).unwrap();
        assert_eq!(restored.special_tokens.bos(), None);
        assert_eq!(restored.special_tokens.eos(), None);
    }

    /// A removed BOS/EOS stays removed through export even when `<s>`/`</s>`
    /// are declared special (control-typed): only a legacy `"llama"` file
    /// falls back to them, and export never writes that model name.
    #[test]
    fn removed_bos_eos_with_control_markers_survive_a_gguf_round_trip() {
        let json = r#"{
            "model": {"type": "BPE", "vocab": {"a": 0, "<s>": 1, "</s>": 2}, "merges": []},
            "added_tokens": [
                {"id": 1, "content": "<s>", "special": true},
                {"id": 2, "content": "</s>", "special": true}
            ]
        }"#;
        let mut src = Tokenizer::from_hf_json_str(json).unwrap();
        assert_eq!(src.special_tokens.bos(), Some(1), "fixture names <s>");
        src.special_tokens.bos_token_id = crate::tokenizer::NO_TOKEN;
        src.special_tokens.eos_token_id = crate::tokenizer::NO_TOKEN;
        let kv = src.to_gguf_metadata();
        let (_dir, path) = write_gguf_with(kv);
        let restored = Tokenizer::from_gguf(&GgufFile::open(&path).unwrap()).unwrap();
        assert_eq!(restored.special_tokens.bos(), None);
        assert_eq!(restored.special_tokens.eos(), None);
    }

    /// A legacy LLaMA SentencePiece GGUF that omits the id keys still finds
    /// its control-typed `<s>`/`</s>`.
    #[test]
    fn legacy_llama_gguf_without_id_keys_finds_its_markers() {
        let json = r#"{
            "model": {"type": "BPE", "vocab": {"a": 0, "<s>": 1, "</s>": 2}, "merges": []},
            "added_tokens": [
                {"id": 1, "content": "<s>", "special": true},
                {"id": 2, "content": "</s>", "special": true}
            ]
        }"#;
        let src = Tokenizer::from_hf_json_str(json).unwrap();
        let kv: Vec<_> = src
            .to_gguf_metadata()
            .into_iter()
            .filter(|(k, _)| {
                k != "tokenizer.ggml.bos_token_id" && k != "tokenizer.ggml.eos_token_id"
            })
            .map(|(k, v)| {
                if k == "tokenizer.ggml.model" {
                    (k, crate::gguf::MetadataValue::String("llama".to_string()))
                } else {
                    (k, v)
                }
            })
            .collect();
        let (_dir, path) = write_gguf_with(kv);
        let restored = Tokenizer::from_gguf(&GgufFile::open(&path).unwrap()).unwrap();
        assert_eq!(restored.special_tokens.bos(), Some(1));
        assert_eq!(restored.special_tokens.eos(), Some(2));
    }

    /// A legacy `"llama"` file with neither id keys nor a token_type array
    /// still finds `<s>`/`</s>` by content.
    #[test]
    fn legacy_llama_gguf_without_token_types_finds_its_markers() {
        let json = r#"{
            "model": {"type": "BPE", "vocab": {"a": 0, "<s>": 1, "</s>": 2}, "merges": []},
            "added_tokens": []
        }"#;
        let src = Tokenizer::from_hf_json_str(json).unwrap();
        let kv: Vec<_> = src
            .to_gguf_metadata()
            .into_iter()
            .filter(|(k, _)| {
                !matches!(
                    k.as_str(),
                    "tokenizer.ggml.bos_token_id"
                        | "tokenizer.ggml.eos_token_id"
                        | "tokenizer.ggml.token_type"
                )
            })
            .map(|(k, v)| {
                if k == "tokenizer.ggml.model" {
                    (k, crate::gguf::MetadataValue::String("llama".to_string()))
                } else {
                    (k, v)
                }
            })
            .collect();
        let (_dir, path) = write_gguf_with(kv);
        let restored = Tokenizer::from_gguf(&GgufFile::open(&path).unwrap()).unwrap();
        assert_eq!(restored.special_tokens.bos(), Some(1));
        assert_eq!(restored.special_tokens.eos(), Some(2));
    }

    /// Export pins the BOS policy as `default_add_bos`: an explicit
    /// SentencePiece BOS prepends, a fallback-only BOS does not, and a
    /// template that starts with the BOS prepends even in a byte-level vocab.
    #[test]
    fn export_writes_the_tokenizers_bos_policy() {
        let add_bos = |json: &str| {
            let tok = Tokenizer::from_hf_json_str(json).unwrap();
            let kv = tok.to_gguf_metadata();
            let v = kv
                .iter()
                .find(|(k, _)| k == "tokenizer.ggml.add_bos_token")
                .map(|(_, v)| matches!(v, crate::gguf::MetadataValue::Bool(true)))
                .expect("add_bos_token written");
            assert_eq!(v, tok.default_add_bos());
            v
        };
        assert!(add_bos(
            r#"{
            "model": {"type": "BPE", "vocab": {"a": 0, "<s>": 1}, "merges": []},
            "added_tokens": [{"id": 1, "content": "<s>", "special": true}]
        }"#
        ));
        assert!(!add_bos(
            r#"{
            "model": {"type": "BPE", "vocab": {"a": 0, "<s>": 1}, "merges": []},
            "added_tokens": []
        }"#
        ));
        assert!(add_bos(
            r#"{
            "model": {"type": "BPE", "vocab": {"a": 0, "<|begin_of_text|>": 1}, "merges": []},
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
            "added_tokens": [{"id": 1, "content": "<|begin_of_text|>", "special": true}],
            "post_processor": {
                "type": "TemplateProcessing",
                "single": [{"SpecialToken": {"id": "<|begin_of_text|>", "type_id": 0}},
                           {"Sequence": {"id": "A", "type_id": 0}}],
                "pair": []
            }
        }"#
        ));
    }

    /// A WordPiece embedding tokenizer keeps its `[CLS] $A [SEP]` wrapping
    /// through GGUF (as the cls/sep ids), so GGUF embeddings match.
    #[test]
    fn wordpiece_template_survives_a_gguf_round_trip() {
        let json = r#"{
            "model": {"type": "WordPiece", "vocab": {"[CLS]": 0, "[SEP]": 1, "a": 2, "[UNK]": 3}, "unk_token": "[UNK]"},
            "pre_tokenizer": {"type": "Whitespace"},
            "added_tokens": [
                {"id": 0, "content": "[CLS]", "special": true},
                {"id": 1, "content": "[SEP]", "special": true}
            ],
            "post_processor": {
                "type": "TemplateProcessing",
                "single": [{"SpecialToken": {"id": "[CLS]", "type_id": 0}},
                           {"Sequence": {"id": "A", "type_id": 0}},
                           {"SpecialToken": {"id": "[SEP]", "type_id": 0}}],
                "pair": []
            }
        }"#;
        let src = Tokenizer::from_hf_json_str(json).unwrap();
        let want = src.encode_with_template("a").unwrap();
        assert_eq!(want, vec![0, 2, 1]);
        let (_dir, path) = write_gguf_with(src.to_gguf_metadata());
        let restored = Tokenizer::from_gguf(&GgufFile::open(&path).unwrap()).unwrap();
        assert!(restored.has_post_processor_template());
        assert_eq!(restored.encode_with_template("a").unwrap(), want);
    }

    /// A fallback (ordinary-piece) EOS still decodes as its text after a
    /// GGUF round trip.
    #[test]
    fn plain_eos_decodes_as_text_after_a_gguf_round_trip() {
        let json = r#"{
            "model": {"type": "BPE", "vocab": {"a": 0, "</s>": 1}, "merges": []},
            "added_tokens": []
        }"#;
        let src = Tokenizer::from_hf_json_str(json).unwrap();
        assert_eq!(src.decode(&[0, 1]).unwrap(), "a</s>");
        let (_dir, path) = write_gguf_with(src.to_gguf_metadata());
        let restored = Tokenizer::from_gguf(&GgufFile::open(&path).unwrap()).unwrap();
        assert_eq!(restored.special_tokens.eos(), Some(1));
        assert_eq!(restored.decode(&[0, 1]).unwrap(), "a</s>");
    }

    /// Merge priority is carried by ARRAY ORDER, and the internal store is a
    /// HashMap keyed by pair, so the emitter has to sort. Assert the emitted
    /// sequence equals the source order directly.
    ///
    /// The encoding round-trip above does catch a reversed order, but it is
    /// hostage to the fixture: sorting by first-token-id instead of priority
    /// survives it, because these merges happen to have ascending operand
    /// ids. This assertion does not depend on that coincidence.
    #[test]
    fn emitted_merges_are_in_priority_order() {
        use crate::gguf::MetadataValue;
        let src = Tokenizer::from_hf_json_str(&tokenizer_json()).unwrap();
        let kv = src.to_gguf_metadata();

        let merges = match kv
            .iter()
            .find(|(k, _)| k == "tokenizer.ggml.merges")
            .map(|(_, v)| v)
        {
            Some(MetadataValue::Array(a)) => a
                .values
                .iter()
                .map(|v| match v {
                    MetadataValue::String(s) => s.clone(),
                    other => panic!("merge entry is not a string: {other:?}"),
                })
                .collect::<Vec<_>>(),
            other => panic!("merges missing or not an array: {other:?}"),
        };

        // Exactly the order declared in `tokenizer_json`.
        assert_eq!(
            merges,
            vec![
                "\u{120} a".to_string(),
                "a b".to_string(),
                "b c".to_string(),
                "ab c".to_string(),
            ],
            "emitted merges must preserve the source priority order"
        );
    }

    /// The token-type ARRAY VALUES, not just its length.
    ///
    /// `emitted_vocabulary_arrays_are_parallel_and_present` checks lengths,
    /// and the encode round-trip does not depend on the numbering, so the
    /// 1/2/3/6 mapping had no coverage: changing `Byte => 6` to any other
    /// number, or exchanging `Byte` and `Unknown`, failed nothing.
    #[test]
    fn emitted_token_types_use_the_readers_numbering() {
        use crate::gguf::MetadataValue;
        let src = Tokenizer::from_hf_json_str(&tokenizer_json()).unwrap();
        let kv = src.to_gguf_metadata();

        let types: Vec<i32> = match kv
            .iter()
            .find(|(k, _)| k == "tokenizer.ggml.token_type")
            .map(|(_, v)| v)
        {
            Some(MetadataValue::Array(a)) => a
                .values
                .iter()
                .map(|v| match v {
                    MetadataValue::Int32(n) => *n,
                    other => panic!("token_type entry is not an Int32: {other:?}"),
                })
                .collect(),
            other => panic!("token_type missing or not an array: {other:?}"),
        };

        // Every value must be one the reader's match arms actually handle;
        // anything else silently becomes Normal on reload.
        for (i, t) in types.iter().enumerate() {
            assert!(
                matches!(t, 1 | 2 | 3 | 6),
                "token {i} has type {t}, which `load_token_types` does not map"
            );
        }
        // And the vocabulary must contain more than one distinct type, or the
        // assertion above would hold for a constant emitter.
        let distinct: std::collections::BTreeSet<i32> = types.iter().copied().collect();
        assert!(
            distinct.len() > 1,
            "fixture has only one token type ({distinct:?}), so this proves nothing"
        );
    }

    /// `tokenizer.ggml.tokens` is a hard requirement of `from_gguf`; a GGUF
    /// without it is unloadable no matter how good its weights are. Pin that
    /// the emitter always produces it, and that the parallel arrays agree in
    /// length -- a scores/tokens mismatch silently truncates the vocabulary.
    #[test]
    fn emitted_vocabulary_arrays_are_parallel_and_present() {
        use crate::gguf::MetadataValue;
        let src = Tokenizer::from_hf_json_str(&tokenizer_json()).unwrap();
        let kv = src.to_gguf_metadata();

        let arr_len = |key: &str| -> usize {
            match kv.iter().find(|(k, _)| k == key).map(|(_, v)| v) {
                Some(MetadataValue::Array(a)) => a.values.len(),
                other => panic!("{key} missing or not an array: {other:?}"),
            }
        };

        let n = arr_len("tokenizer.ggml.tokens");
        assert_eq!(n, src.vocab_size, "tokens array must cover the vocabulary");
        assert_eq!(
            arr_len("tokenizer.ggml.scores"),
            n,
            "scores must be parallel"
        );
        assert_eq!(
            arr_len("tokenizer.ggml.token_type"),
            n,
            "token_type must be parallel"
        );
    }
}
