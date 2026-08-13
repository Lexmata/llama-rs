use llama_rs::model::AttentionLayerType;
use llama_rs::model::ModelLoader;

/// Resolves the test model from `MODEL_PATH`, falling back to the
/// conventional local checkout location. Returns `None` (test skips) when
/// neither exists.
fn model_path() -> Option<String> {
    let candidates = std::env::var("MODEL_PATH").into_iter().chain(
        std::env::var("HOME")
            .ok()
            .map(|home| format!("{home}/Models/gemma-4-E2B-it-UD-IQ2_M.gguf")),
    );
    for path in candidates {
        if std::path::Path::new(&path).exists() {
            return Some(path);
        }
    }
    eprintln!(
        "Skipping: no test model. Set MODEL_PATH to a Gemma 4 E2B-it \
         UD-IQ2_M GGUF, or place one at ~/Models/gemma-4-E2B-it-UD-IQ2_M.gguf"
    );
    None
}

#[test]
fn test_gemma4_e2b_config_parsing() {
    let Some(path) = model_path() else {
        return;
    };
    let loader = ModelLoader::load(&path).unwrap();
    let config = loader.config();

    assert_eq!(config.num_layers, 35);
    assert_eq!(config.hidden_size, 1536);
    assert_eq!(config.num_heads, 8);
    assert_eq!(config.head_dim, 512); // global (default)
    assert_eq!(config.num_kv_heads, 1);
    assert!(config.uses_gelu);
    assert_eq!(config.final_logit_softcap, 30.0);

    // Heterogeneous layer configs
    let lcs = config
        .attention_layer_configs
        .as_ref()
        .expect("layer configs");
    assert_eq!(lcs.len(), 35);

    // Pattern: 4 SWA + 1 global, repeating (layers 4,9,14,19,24,29,34 are global)
    for (i, lc) in lcs.iter().enumerate() {
        if i % 5 == 4 {
            assert_eq!(lc.layer_type, AttentionLayerType::Global, "layer {i}");
            assert_eq!(lc.head_dim, 512, "layer {i}");
            assert_eq!(lc.sliding_window, 0, "layer {i}");
            assert_eq!(lc.rope_freq_base, 1_000_000.0, "layer {i}");
        } else {
            assert_eq!(lc.layer_type, AttentionLayerType::Sliding, "layer {i}");
            assert_eq!(lc.head_dim, 256, "layer {i}");
            assert_eq!(lc.sliding_window, 512, "layer {i}");
            assert_eq!(lc.rope_freq_base, 10_000.0, "layer {i}");
        }
    }

    // KV shared layers
    let kv_map = config.kv_source_layer.as_ref().expect("kv_source_layer");
    assert_eq!(kv_map.len(), 35);
    // shared_kv_layers=20, anchor = 35-20-1 = 14
    assert_eq!(kv_map[14], 14); // anchor
    assert_eq!(kv_map[15], 14); // shared
    assert_eq!(kv_map[34], 14); // shared

    eprintln!("Gemma 4 E2B config parsing: ALL CHECKS PASSED");
}
