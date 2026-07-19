//! End-to-end test: GLM-5.2 loads through the full public `Engine::load`
//! path (not just the internal `build_deepseek_model`/`build_glm_model`
//! builder) and greedy-decodes deterministically, on a tiny synthetic
//! SafeTensors GLM fixture. DSA is off in this milestone (short context).
//!
//! This mirrors the fixture built by
//! `crate::model::glm::write_tiny_glm_safetensors` (which is `#[cfg(test)]`
//! and thus not visible to this integration-test crate), plus a minimal
//! synthetic `tokenizer.json` so the model can be reached via
//! `Engine::load` (which requires a tokenizer for the SafeTensors path).

use std::io::Write as _;

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|f| f.to_le_bytes()).collect()
}

/// Deterministic, non-uniform, small-magnitude values decorrelated by
/// `seed` -- avoids the tied-logit argmax nondeterminism uniform weights
/// caused in a phase-5 test.
fn gen_vals(n: usize, seed: u32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = (i as f32) * 0.7 + (seed as f32) * 1.3;
            0.02 * x.sin()
        })
        .collect()
}

type Entry = (String, Vec<usize>, &'static str, Vec<u8>);

fn write_safetensors(path: &std::path::Path, entries: &[Entry]) {
    let mut data_buf = Vec::new();
    let mut header = serde_json::Map::new();

    for (name, shape, dtype, bytes) in entries {
        let start = data_buf.len();
        data_buf.extend_from_slice(bytes);
        let end = data_buf.len();

        let shape_json: Vec<serde_json::Value> = shape
            .iter()
            .map(|&d| serde_json::Value::Number(serde_json::Number::from(d)))
            .collect();

        let mut obj = serde_json::Map::new();
        obj.insert("dtype".into(), (*dtype).into());
        obj.insert("shape".into(), serde_json::Value::Array(shape_json));
        obj.insert("data_offsets".into(), serde_json::json!([start, end]));
        header.insert(name.clone(), serde_json::Value::Object(obj));
    }

    let header_str = serde_json::to_string(&serde_json::Value::Object(header)).unwrap();
    let header_bytes = header_str.as_bytes();

    let mut f = std::fs::File::create(path).unwrap();
    f.write_all(&(header_bytes.len() as u64).to_le_bytes())
        .unwrap();
    f.write_all(header_bytes).unwrap();
    f.write_all(&data_buf).unwrap();
}

/// Mirrors `crate::model::glm::write_tiny_glm_safetensors` (4-layer: 1 dense
/// + 3 MoE), plus a minimal `tokenizer.json` so the model is reachable
/// through the public `Engine::load` SafeTensors path.
fn build_tiny_glm_dir() -> (tempfile::TempDir, std::path::PathBuf) {
    const HIDDEN: usize = 32;
    const N_LAYERS: usize = 4;
    const N_HEADS: usize = 2;
    const VOCAB: usize = 12;
    const Q_LORA: usize = 16;
    const KV_LORA: usize = 16;
    const QK_NOPE: usize = 8;
    const QK_ROPE: usize = 8;
    const V_HEAD: usize = 16;
    const N_ROUTED_EXPERTS: usize = 8;
    const TOP_K: usize = 2;
    const N_SHARED_EXPERTS: usize = 1;
    const MOE_FFN: usize = 16;
    const DENSE_FFN: usize = 24;
    const FIRST_K_DENSE: usize = 1;

    let dir = tempfile::TempDir::new().unwrap();
    let dir_path = dir.path().to_path_buf();

    let config = serde_json::json!({
        "model_type": "glm_moe_dsa",
        "architectures": ["GlmMoeDsaForCausalLM"],
        "hidden_size": HIDDEN,
        "num_hidden_layers": N_LAYERS,
        "num_attention_heads": N_HEADS,
        "num_key_value_heads": N_HEADS,
        "q_lora_rank": Q_LORA,
        "kv_lora_rank": KV_LORA,
        "qk_nope_head_dim": QK_NOPE,
        "qk_rope_head_dim": QK_ROPE,
        "v_head_dim": V_HEAD,
        "head_dim": QK_NOPE + QK_ROPE,
        "n_routed_experts": N_ROUTED_EXPERTS,
        "num_experts_per_tok": TOP_K,
        "n_shared_experts": N_SHARED_EXPERTS,
        "moe_intermediate_size": MOE_FFN,
        "intermediate_size": DENSE_FFN,
        "first_k_dense_replace": FIRST_K_DENSE,
        "moe_layer_freq": 1,
        "scoring_func": "sigmoid",
        "topk_method": "noaux_tc",
        "norm_topk_prob": true,
        "routed_scaling_factor": 2.5,
        "n_group": 1,
        "topk_group": 1,
        "rms_norm_eps": 1e-5,
        "vocab_size": VOCAB,
        "max_position_embeddings": 128,
        "rope_interleave": true,
        "index_n_heads": 4,
        "index_head_dim": 8,
        "index_topk": 64,
        "index_topk_freq": 4,
        "index_skip_topk_offset": 1,
    });
    std::fs::write(
        dir_path.join("config.json"),
        serde_json::to_string_pretty(&config).unwrap(),
    )
    .unwrap();

    // Minimal HF "fast" tokenizer: 12 single-character vocab entries (0..12)
    // matching the fixture's VOCAB=12 embedding/lm_head row count exactly,
    // so every token id produced by encoding stays in range. Ids 1/2 double
    // as the tokenizer's default bos/eos (unwrap_or(1)/unwrap_or(2)).
    let tokenizer_json = serde_json::json!({
        "version": "1.0",
        "model": {
            "type": "BPE",
            "vocab": {
                "<unk>": 0,
                "<s>": 1,
                "</s>": 2,
                "h": 3,
                "e": 4,
                "l": 5,
                "o": 6,
                "w": 7,
                "r": 8,
                "d": 9,
                " ": 10,
                "!": 11
            },
            "merges": []
        }
    });
    std::fs::write(
        dir_path.join("tokenizer.json"),
        serde_json::to_string_pretty(&tokenizer_json).unwrap(),
    )
    .unwrap();

    let mut entries: Vec<Entry> = Vec::new();

    entries.push((
        "model.embed_tokens.weight".into(),
        vec![VOCAB, HIDDEN],
        "F32",
        f32_bytes(&gen_vals(VOCAB * HIDDEN, 1)),
    ));
    entries.push((
        "model.norm.weight".into(),
        vec![HIDDEN],
        "F32",
        f32_bytes(&vec![1.0f32; HIDDEN]),
    ));

    // lm_head: dominant column (index 3) so greedy argmax is deterministic
    // even under rayon reduction order -- avoid uniform weights, which tie
    // logits and make argmax nondeterministic.
    {
        let mut lm_head = gen_vals(VOCAB * HIDDEN, 2);
        for row in 0..VOCAB {
            lm_head[row * HIDDEN + 3] += 5.0 + row as f32 * 0.01;
        }
        entries.push((
            "lm_head.weight".into(),
            vec![VOCAB, HIDDEN],
            "F32",
            f32_bytes(&lm_head),
        ));
    }

    let qk_head_dim = QK_NOPE + QK_ROPE;

    for l in 0..N_LAYERS {
        let seed = 100 * (l as u32 + 1);
        let p = format!("model.layers.{l}");

        entries.push((
            format!("{p}.input_layernorm.weight"),
            vec![HIDDEN],
            "F32",
            f32_bytes(&vec![1.0f32; HIDDEN]),
        ));
        entries.push((
            format!("{p}.post_attention_layernorm.weight"),
            vec![HIDDEN],
            "F32",
            f32_bytes(&vec![1.0f32; HIDDEN]),
        ));

        // MLA attention: Q-LoRA triple + compressed KV.
        entries.push((
            format!("{p}.self_attn.q_a_proj.weight"),
            vec![Q_LORA, HIDDEN],
            "F32",
            f32_bytes(&gen_vals(Q_LORA * HIDDEN, seed + 1)),
        ));
        entries.push((
            format!("{p}.self_attn.q_a_layernorm.weight"),
            vec![Q_LORA],
            "F32",
            f32_bytes(&vec![1.0f32; Q_LORA]),
        ));
        entries.push((
            format!("{p}.self_attn.q_b_proj.weight"),
            vec![N_HEADS * qk_head_dim, Q_LORA],
            "F32",
            f32_bytes(&gen_vals(N_HEADS * qk_head_dim * Q_LORA, seed + 2)),
        ));
        entries.push((
            format!("{p}.self_attn.kv_a_proj_with_mqa.weight"),
            vec![KV_LORA + QK_ROPE, HIDDEN],
            "F32",
            f32_bytes(&gen_vals((KV_LORA + QK_ROPE) * HIDDEN, seed + 3)),
        ));
        entries.push((
            format!("{p}.self_attn.kv_a_layernorm.weight"),
            vec![KV_LORA],
            "F32",
            f32_bytes(&vec![1.0f32; KV_LORA]),
        ));
        entries.push((
            format!("{p}.self_attn.kv_b_proj.weight"),
            vec![N_HEADS * (QK_NOPE + V_HEAD), KV_LORA],
            "F32",
            f32_bytes(&gen_vals(N_HEADS * (QK_NOPE + V_HEAD) * KV_LORA, seed + 4)),
        ));
        entries.push((
            format!("{p}.self_attn.o_proj.weight"),
            vec![HIDDEN, N_HEADS * V_HEAD],
            "F32",
            f32_bytes(&gen_vals(HIDDEN * N_HEADS * V_HEAD, seed + 5)),
        ));

        if l < FIRST_K_DENSE {
            // Dense layer: plain gate/up/down FFN.
            entries.push((
                format!("{p}.mlp.gate_proj.weight"),
                vec![DENSE_FFN, HIDDEN],
                "F32",
                f32_bytes(&gen_vals(DENSE_FFN * HIDDEN, seed + 20)),
            ));
            entries.push((
                format!("{p}.mlp.up_proj.weight"),
                vec![DENSE_FFN, HIDDEN],
                "F32",
                f32_bytes(&gen_vals(DENSE_FFN * HIDDEN, seed + 21)),
            ));
            entries.push((
                format!("{p}.mlp.down_proj.weight"),
                vec![HIDDEN, DENSE_FFN],
                "F32",
                f32_bytes(&gen_vals(HIDDEN * DENSE_FFN, seed + 22)),
            ));
            continue;
        }

        // MoE layer: router + shared experts + routed experts.
        entries.push((
            format!("{p}.mlp.gate.weight"),
            vec![N_ROUTED_EXPERTS, HIDDEN],
            "F32",
            f32_bytes(&gen_vals(N_ROUTED_EXPERTS * HIDDEN, seed + 30)),
        ));
        entries.push((
            format!("{p}.mlp.gate.e_score_correction_bias"),
            vec![N_ROUTED_EXPERTS],
            "F32",
            f32_bytes(&vec![0.0f32; N_ROUTED_EXPERTS]),
        ));

        entries.push((
            format!("{p}.mlp.shared_experts.gate_proj.weight"),
            vec![N_SHARED_EXPERTS * MOE_FFN, HIDDEN],
            "F32",
            f32_bytes(&gen_vals(N_SHARED_EXPERTS * MOE_FFN * HIDDEN, seed + 40)),
        ));
        entries.push((
            format!("{p}.mlp.shared_experts.up_proj.weight"),
            vec![N_SHARED_EXPERTS * MOE_FFN, HIDDEN],
            "F32",
            f32_bytes(&gen_vals(N_SHARED_EXPERTS * MOE_FFN * HIDDEN, seed + 41)),
        ));
        entries.push((
            format!("{p}.mlp.shared_experts.down_proj.weight"),
            vec![HIDDEN, N_SHARED_EXPERTS * MOE_FFN],
            "F32",
            f32_bytes(&gen_vals(HIDDEN * N_SHARED_EXPERTS * MOE_FFN, seed + 42)),
        ));

        for e in 0..N_ROUTED_EXPERTS {
            let expert_seed = seed + 50 + (e as u32) * 1000;
            entries.push((
                format!("{p}.mlp.experts.{e}.gate_proj.weight"),
                vec![MOE_FFN, HIDDEN],
                "F32",
                f32_bytes(&gen_vals(MOE_FFN * HIDDEN, expert_seed)),
            ));
            entries.push((
                format!("{p}.mlp.experts.{e}.up_proj.weight"),
                vec![MOE_FFN, HIDDEN],
                "F32",
                f32_bytes(&gen_vals(MOE_FFN * HIDDEN, expert_seed + 1)),
            ));
            entries.push((
                format!("{p}.mlp.experts.{e}.down_proj.weight"),
                vec![HIDDEN, MOE_FFN],
                "F32",
                f32_bytes(&gen_vals(HIDDEN * MOE_FFN, expert_seed + 2)),
            ));
        }
    }

    write_safetensors(&dir_path.join("model.safetensors"), &entries);

    (dir, dir_path)
}

#[test]
fn glm_tiny_engine_load_greedy_is_deterministic() {
    let (_dir, path) = build_tiny_glm_dir();
    let engine = llama_rs::Engine::load(llama_rs::EngineConfig {
        model_path: path.to_string_lossy().into_owned(),
        temperature: 0.0,
        max_tokens: 8,
        use_gpu: false,
        ..Default::default()
    })
    .expect("GLM tiny model must load via Engine::load");

    let a = engine.generate("hello", 8).unwrap();
    let b = engine.generate("hello", 8).unwrap();
    eprintln!("generated: {a:?}");
    assert_eq!(a, b, "greedy GLM decode must be deterministic run-to-run");
}
