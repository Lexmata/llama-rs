//! Shared fixture builder for streaming integration tests: a tiny
//! Qwen3-MoE-shaped GGUF small enough to load and generate from in
//! milliseconds, plus a greedy-decode helper with no sampling.

use llama_rs::gguf::{GgmlType, GgufBuilder, MetadataValue, TensorToWrite};
use llama_rs::model::{LlamaModel, Model};

/// Fixture shape (kept in sync with `write_tiny_moe_gguf`). Exposed so
/// `floor_budget` can replicate `ExpertStore::validate_budget`'s formula
/// without depending on crate-internal state.
const HIDDEN: usize = 32;
const N_HEADS: usize = 4;
const N_LAYERS: usize = 2;
const VOCAB: usize = 48;
const NUM_EXPERTS: usize = 4;
const TOP_K: usize = 2;
const EXPERT_FFN: usize = 16;

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|f| f.to_le_bytes()).collect()
}

/// Deterministic small-magnitude values so the forward pass stays finite
/// regardless of how many layers/tokens are chained. `seed` decorrelates
/// different tensors so weights aren't accidentally identical.
fn gen_vals(n: usize, seed: u32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = (i as f32) * 0.7 + (seed as f32) * 1.3;
            0.02 * x.sin()
        })
        .collect()
}

/// Writes a tiny synthetic Qwen3-MoE-style GGUF: 2 layers, hidden=32,
/// 4 heads, 4 routed experts (top-2), F32 throughout. Exercises the generic
/// `load_moe_layer` path (not DeepSeek's MLA/shared-expert path).
///
/// Returns the owning `TempDir` (keep it alive for the file's lifetime) and
/// the GGUF path.
pub fn write_tiny_moe_gguf() -> (tempfile::TempDir, std::path::PathBuf) {
    let dir = tempfile::TempDir::new().unwrap();
    let path = dir.path().join("tiny_moe.gguf");

    let head_dim = HIDDEN / N_HEADS;
    let arch = "qwen3moe";

    let mut b = GgufBuilder::new()
        .version(3)
        .architecture(arch)
        .metadata(
            format!("{arch}.embedding_length"),
            MetadataValue::Uint32(HIDDEN as u32),
        )
        .metadata(
            format!("{arch}.block_count"),
            MetadataValue::Uint32(N_LAYERS as u32),
        )
        .metadata(
            format!("{arch}.attention.head_count"),
            MetadataValue::Uint32(N_HEADS as u32),
        )
        .metadata(
            format!("{arch}.attention.head_count_kv"),
            MetadataValue::Uint32(N_HEADS as u32),
        )
        .metadata(
            format!("{arch}.feed_forward_length"),
            MetadataValue::Uint32((HIDDEN * 2) as u32),
        )
        .metadata(
            format!("{arch}.expert_count"),
            MetadataValue::Uint32(NUM_EXPERTS as u32),
        )
        .metadata(
            format!("{arch}.expert_used_count"),
            MetadataValue::Uint32(TOP_K as u32),
        )
        .metadata(
            format!("{arch}.expert_feed_forward_length"),
            MetadataValue::Uint32(EXPERT_FFN as u32),
        );

    // Global tensors.
    b = b.tensor(TensorToWrite::new(
        "token_embd.weight",
        vec![HIDDEN as u64, VOCAB as u64],
        GgmlType::F32,
        f32_bytes(&gen_vals(HIDDEN * VOCAB, 1)),
    ));
    b = b.tensor(TensorToWrite::new(
        "output_norm.weight",
        vec![HIDDEN as u64],
        GgmlType::F32,
        f32_bytes(&vec![1.0f32; HIDDEN]),
    ));
    b = b.tensor(TensorToWrite::new(
        "output.weight",
        vec![HIDDEN as u64, VOCAB as u64],
        GgmlType::F32,
        f32_bytes(&gen_vals(HIDDEN * VOCAB, 2)),
    ));

    for l in 0..N_LAYERS {
        let seed = 100 * (l as u32 + 1);
        b = b.tensor(TensorToWrite::new(
            format!("blk.{l}.attn_norm.weight"),
            vec![HIDDEN as u64],
            GgmlType::F32,
            f32_bytes(&vec![1.0f32; HIDDEN]),
        ));
        b = b.tensor(TensorToWrite::new(
            format!("blk.{l}.attn_q.weight"),
            vec![HIDDEN as u64, (N_HEADS * head_dim) as u64],
            GgmlType::F32,
            f32_bytes(&gen_vals(HIDDEN * N_HEADS * head_dim, seed + 1)),
        ));
        b = b.tensor(TensorToWrite::new(
            format!("blk.{l}.attn_k.weight"),
            vec![HIDDEN as u64, (N_HEADS * head_dim) as u64],
            GgmlType::F32,
            f32_bytes(&gen_vals(HIDDEN * N_HEADS * head_dim, seed + 2)),
        ));
        b = b.tensor(TensorToWrite::new(
            format!("blk.{l}.attn_v.weight"),
            vec![HIDDEN as u64, (N_HEADS * head_dim) as u64],
            GgmlType::F32,
            f32_bytes(&gen_vals(HIDDEN * N_HEADS * head_dim, seed + 3)),
        ));
        b = b.tensor(TensorToWrite::new(
            format!("blk.{l}.attn_output.weight"),
            vec![(N_HEADS * head_dim) as u64, HIDDEN as u64],
            GgmlType::F32,
            f32_bytes(&gen_vals(HIDDEN * N_HEADS * head_dim, seed + 4)),
        ));
        b = b.tensor(TensorToWrite::new(
            format!("blk.{l}.ffn_norm.weight"),
            vec![HIDDEN as u64],
            GgmlType::F32,
            f32_bytes(&vec![1.0f32; HIDDEN]),
        ));
        b = b.tensor(TensorToWrite::new(
            format!("blk.{l}.ffn_gate_inp.weight"),
            vec![HIDDEN as u64, NUM_EXPERTS as u64],
            GgmlType::F32,
            f32_bytes(&gen_vals(HIDDEN * NUM_EXPERTS, seed + 5)),
        ));

        // Fused batched expert tensors: expert-major contiguous layout
        // (byte math must match `TensorSpec::expert_slice` /
        // `extract_expert_tensor`).
        let gate_vals: Vec<f32> = (0..NUM_EXPERTS)
            .flat_map(|e| gen_vals(HIDDEN * EXPERT_FFN, seed + 10 + e as u32))
            .collect();
        let up_vals: Vec<f32> = (0..NUM_EXPERTS)
            .flat_map(|e| gen_vals(HIDDEN * EXPERT_FFN, seed + 20 + e as u32))
            .collect();
        let down_vals: Vec<f32> = (0..NUM_EXPERTS)
            .flat_map(|e| gen_vals(EXPERT_FFN * HIDDEN, seed + 30 + e as u32))
            .collect();

        b = b.tensor(TensorToWrite::new(
            format!("blk.{l}.ffn_gate_exps.weight"),
            vec![HIDDEN as u64, EXPERT_FFN as u64, NUM_EXPERTS as u64],
            GgmlType::F32,
            f32_bytes(&gate_vals),
        ));
        b = b.tensor(TensorToWrite::new(
            format!("blk.{l}.ffn_up_exps.weight"),
            vec![HIDDEN as u64, EXPERT_FFN as u64, NUM_EXPERTS as u64],
            GgmlType::F32,
            f32_bytes(&up_vals),
        ));
        b = b.tensor(TensorToWrite::new(
            format!("blk.{l}.ffn_down_exps.weight"),
            vec![EXPERT_FFN as u64, HIDDEN as u64, NUM_EXPERTS as u64],
            GgmlType::F32,
            f32_bytes(&down_vals),
        ));
    }

    b.write_to_file(&path).expect("write tiny MoE gguf");
    (dir, path)
}

/// The exact floor `ExpertStore::validate_budget(top_k)` computes for this
/// fixture: `top_k * largest_expert_bytes * 2`. Used to pick a
/// pathologically tiny-but-valid LRU budget that forces eviction on every
/// layer switch (2 layers x 4 experts compete for room for ~4 experts).
pub fn floor_budget() -> u64 {
    let per_expert_bytes = 3 * HIDDEN * EXPERT_FFN * std::mem::size_of::<f32>();
    (TOP_K as u64) * (per_expert_bytes as u64) * 2
}

/// Greedy-decode `n` tokens from `prompt` (prefill + n-1 autoregressive
/// steps), argmax only — no sampling. Serializes the chosen token ids as
/// little-endian u32 bytes for byte-identity comparison across runs.
pub fn greedy_tokens_bytes(model: &LlamaModel, prompt: &[u32], n: usize) -> Vec<u8> {
    let backend: std::sync::Arc<dyn llama_rs::backend::Backend> =
        std::sync::Arc::new(llama_rs::backend::cpu::CpuBackend::default());
    let mut ctx = model.create_context(backend.clone());
    let mut out = Vec::with_capacity(n);

    let argmax = |logits: &llama_rs::tensor::Tensor| -> u32 {
        let data = logits.as_f32().unwrap();
        data.iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0 as u32
    };

    let mut logits = model.forward(prompt, &mut ctx).unwrap();
    let mut next = argmax(&logits);
    out.push(next);

    for _ in 1..n {
        logits = model.forward(&[next], &mut ctx).unwrap();
        next = argmax(&logits);
        out.push(next);
    }

    let mut bytes = Vec::with_capacity(out.len() * 4);
    for t in out {
        bytes.extend_from_slice(&t.to_le_bytes());
    }
    bytes
}

// ---------------------------------------------------------------------
// SafeTensors phase-2 oracle fixture.
//
// SafeTensors expert-weight streaming is currently wired only through the
// DeepSeek/MLA model path (`build_deepseek_model`): `HfConfig::to_model_config`
// only sets `num_experts` when `architecture.uses_mla()` is true, and
// `register_streamed_layer` is only called from `deepseek.rs`. So — unlike
// the GGUF oracle's plain `qwen3moe` MoE fixture — a real streamed-MoE
// SafeTensors fixture must be DeepSeek-V2-Lite-shaped (direct `q_proj`, no
// Q-LoRA, no shared experts, softmax/greedy routing) to actually exercise
// per-expert streaming during a forward pass.
// ---------------------------------------------------------------------

const ST_HIDDEN: usize = 8;
const ST_N_HEADS: usize = 2;
const ST_N_LAYERS: usize = 2;
const ST_VOCAB: usize = 16;
const ST_NUM_EXPERTS: usize = 4;
const ST_TOP_K: usize = 2;
const ST_EXPERT_FFN: usize = 8;
const ST_KV_LORA: usize = 4;
const ST_QK_NOPE: usize = 4;
const ST_QK_ROPE: usize = 2;
const ST_V_HEAD: usize = 4;

fn st_f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|f| f.to_le_bytes()).collect()
}

fn st_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|f| half::bf16::from_f32(*f).to_le_bytes())
        .collect()
}

/// Deterministic small-magnitude values, decorrelated per tensor via `seed`
/// (same convention as `gen_vals` above) — keeps the forward pass finite
/// regardless of how many layers/experts/tokens are chained.
fn st_gen_vals(n: usize, seed: u32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = (i as f32) * 0.7 + (seed as f32) * 1.3;
            0.02 * x.sin()
        })
        .collect()
}

/// One tensor entry destined for the SafeTensors file: HF name, shape
/// (as stored, PyTorch `[out, in]` convention for 2D weights), dtype tag,
/// and raw little-endian bytes.
type StEntry = (String, Vec<usize>, &'static str, Vec<u8>);

fn write_mixed_safetensors(path: &std::path::Path, entries: &[StEntry]) {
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
    std::io::Write::write_all(&mut f, &(header_bytes.len() as u64).to_le_bytes()).unwrap();
    std::io::Write::write_all(&mut f, header_bytes).unwrap();
    std::io::Write::write_all(&mut f, &data_buf).unwrap();
}

/// Writes a tiny synthetic DeepSeek-V2-Lite-shaped SafeTensors checkpoint:
/// 2 layers (both MoE — `first_k_dense_replace` defaults to 0), hidden=8,
/// 2 heads, MLA (kv_lora=4, qk_nope=4, qk_rope=2, v_head=4), 4 routed
/// experts (top-2, no shared experts), BF16 per-expert projections.
///
/// Returns the owning `TempDir` (keep it alive for the file's lifetime) and
/// the model directory path (an `Engine`/`SafeTensorsLoader`-style directory
/// containing `config.json` + `model.safetensors`).
pub fn write_tiny_moe_safetensors() -> (tempfile::TempDir, std::path::PathBuf) {
    let dir = tempfile::TempDir::new().unwrap();

    let config = serde_json::json!({
        "model_type": "deepseek_v2",
        "hidden_size": ST_HIDDEN,
        "intermediate_size": ST_HIDDEN * 2,
        "num_hidden_layers": ST_N_LAYERS,
        "num_attention_heads": ST_N_HEADS,
        "num_key_value_heads": ST_N_HEADS,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6,
        "vocab_size": ST_VOCAB,
        "kv_lora_rank": ST_KV_LORA,
        "qk_nope_head_dim": ST_QK_NOPE,
        "qk_rope_head_dim": ST_QK_ROPE,
        "v_head_dim": ST_V_HEAD,
        "moe_intermediate_size": ST_EXPERT_FFN,
        "n_routed_experts": ST_NUM_EXPERTS,
        "num_experts_per_tok": ST_TOP_K,
        "n_shared_experts": 0,
        "first_k_dense_replace": 0,
        "moe_layer_freq": 1,
        "scoring_func": "softmax",
        "topk_method": "greedy",
    });
    std::fs::write(
        dir.path().join("config.json"),
        serde_json::to_string_pretty(&config).unwrap(),
    )
    .unwrap();

    let qk_head_dim = ST_QK_NOPE + ST_QK_ROPE;
    let mut entries: Vec<StEntry> = Vec::new();

    entries.push((
        "model.embed_tokens.weight".into(),
        vec![ST_VOCAB, ST_HIDDEN],
        "F32",
        st_f32_bytes(&st_gen_vals(ST_VOCAB * ST_HIDDEN, 1)),
    ));
    entries.push((
        "model.norm.weight".into(),
        vec![ST_HIDDEN],
        "F32",
        st_f32_bytes(&vec![1.0f32; ST_HIDDEN]),
    ));
    entries.push((
        "lm_head.weight".into(),
        vec![ST_VOCAB, ST_HIDDEN],
        "F32",
        st_f32_bytes(&st_gen_vals(ST_VOCAB * ST_HIDDEN, 2)),
    ));

    for l in 0..ST_N_LAYERS {
        let seed = 100 * (l as u32 + 1);
        let p = format!("model.layers.{l}");

        entries.push((
            format!("{p}.input_layernorm.weight"),
            vec![ST_HIDDEN],
            "F32",
            st_f32_bytes(&vec![1.0f32; ST_HIDDEN]),
        ));
        entries.push((
            format!("{p}.post_attention_layernorm.weight"),
            vec![ST_HIDDEN],
            "F32",
            st_f32_bytes(&vec![1.0f32; ST_HIDDEN]),
        ));

        // Direct (non-LoRA) Q projection: HF [out, in] = [heads*qk_head_dim, hidden].
        entries.push((
            format!("{p}.self_attn.q_proj.weight"),
            vec![ST_N_HEADS * qk_head_dim, ST_HIDDEN],
            "F32",
            st_f32_bytes(&st_gen_vals(ST_N_HEADS * qk_head_dim * ST_HIDDEN, seed + 1)),
        ));
        // KV-A (compressed latent + rope) projection: [out, in] = [lora+qk_rope, hidden].
        entries.push((
            format!("{p}.self_attn.kv_a_proj_with_mqa.weight"),
            vec![ST_KV_LORA + ST_QK_ROPE, ST_HIDDEN],
            "F32",
            st_f32_bytes(&st_gen_vals((ST_KV_LORA + ST_QK_ROPE) * ST_HIDDEN, seed + 2)),
        ));
        entries.push((
            format!("{p}.self_attn.kv_a_layernorm.weight"),
            vec![ST_KV_LORA],
            "F32",
            st_f32_bytes(&vec![1.0f32; ST_KV_LORA]),
        ));
        // KV-B (decompressed nope-K + V) projection: [out, in] = [heads*(nope+v), lora].
        entries.push((
            format!("{p}.self_attn.kv_b_proj.weight"),
            vec![ST_N_HEADS * (ST_QK_NOPE + ST_V_HEAD), ST_KV_LORA],
            "F32",
            st_f32_bytes(&st_gen_vals(
                ST_N_HEADS * (ST_QK_NOPE + ST_V_HEAD) * ST_KV_LORA,
                seed + 3,
            )),
        ));
        // Output projection: [out, in] = [hidden, heads*v_head].
        entries.push((
            format!("{p}.self_attn.o_proj.weight"),
            vec![ST_HIDDEN, ST_N_HEADS * ST_V_HEAD],
            "F32",
            st_f32_bytes(&st_gen_vals(ST_HIDDEN * ST_N_HEADS * ST_V_HEAD, seed + 4)),
        ));

        // Router: HF [out, in] = [n_experts, hidden] (expert-major).
        entries.push((
            format!("{p}.mlp.gate.weight"),
            vec![ST_NUM_EXPERTS, ST_HIDDEN],
            "F32",
            st_f32_bytes(&st_gen_vals(ST_NUM_EXPERTS * ST_HIDDEN, seed + 5)),
        ));

        // Per-expert projections, BF16, distinct per-expert values (phase-1
        // fixture convention: seed the small-magnitude generator with
        // `e * 1000` so experts are distinguishable without blowing up the
        // forward pass with raw weight magnitudes of that size).
        for e in 0..ST_NUM_EXPERTS {
            let expert_seed = seed + 10 + (e as u32) * 1000;
            entries.push((
                format!("{p}.mlp.experts.{e}.gate_proj.weight"),
                vec![ST_EXPERT_FFN, ST_HIDDEN],
                "BF16",
                st_bf16_bytes(&st_gen_vals(ST_EXPERT_FFN * ST_HIDDEN, expert_seed)),
            ));
            entries.push((
                format!("{p}.mlp.experts.{e}.up_proj.weight"),
                vec![ST_EXPERT_FFN, ST_HIDDEN],
                "BF16",
                st_bf16_bytes(&st_gen_vals(ST_EXPERT_FFN * ST_HIDDEN, expert_seed + 1)),
            ));
            entries.push((
                format!("{p}.mlp.experts.{e}.down_proj.weight"),
                vec![ST_HIDDEN, ST_EXPERT_FFN],
                "BF16",
                st_bf16_bytes(&st_gen_vals(ST_HIDDEN * ST_EXPERT_FFN, expert_seed + 2)),
            ));
        }
    }

    write_mixed_safetensors(&dir.path().join("model.safetensors"), &entries);
    let path = dir.path().to_path_buf();
    (dir, path)
}

/// The exact floor `ExpertStore::validate_budget(top_k)` computes for this
/// fixture: `top_k * largest_expert_bytes * 2`, where `largest_expert_bytes`
/// sums gate+up+down BF16 byte lengths (2 bytes/element — per-expert
/// projections stay BF16 through the streaming path, never converted to F32).
pub fn safetensors_floor_budget() -> u64 {
    let per_expert_bytes = 3 * ST_HIDDEN * ST_EXPERT_FFN * 2;
    (ST_TOP_K as u64) * (per_expert_bytes as u64) * 2
}

/// Load `path` as a SafeTensors DeepSeek/MLA MoE model (optionally with
/// streaming enabled) and greedy-decode `n` tokens from `prompt`, mirroring
/// `greedy_tokens_bytes`'s approach but going through
/// `SafeTensorsLoader` + `build_deepseek_model` instead of the GGUF
/// `ModelLoader`.
pub fn greedy_tokens_bytes_safetensors(
    path: &std::path::Path,
    streaming: Option<llama_rs::model::streaming::StreamingConfig>,
    prompt: &[u32],
    n: usize,
) -> Vec<u8> {
    use llama_rs::model::Model;
    use llama_rs::safetensors::SafeTensorsLoader;

    let mut loader = SafeTensorsLoader::load(path).unwrap();
    if let Some(cfg) = streaming {
        loader.set_streaming(cfg);
    }
    let model = llama_rs::model::deepseek::build_deepseek_model(&loader).unwrap();
    greedy_tokens_bytes_from_model(&model, prompt, n)
}

/// Load `path` as a SafeTensors non-MLA MoE model (Qwen2/Qwen3-MoE family,
/// optionally with streaming enabled) and greedy-decode `n` tokens from
/// `prompt`, going through `SafeTensorsLoader` + `build_llama_model` — the
/// same generic, name-driven path the engine uses for any non-MLA
/// architecture (`engine.rs`'s `architecture.uses_mla()` branch).
pub fn greedy_tokens_bytes_safetensors_llama(
    path: &std::path::Path,
    streaming: Option<llama_rs::model::streaming::StreamingConfig>,
    prompt: &[u32],
    n: usize,
) -> Vec<u8> {
    use llama_rs::model::build_llama_model;
    use llama_rs::safetensors::SafeTensorsLoader;

    let mut loader = SafeTensorsLoader::load(path).unwrap();
    if let Some(cfg) = streaming {
        loader.set_streaming(cfg);
    }
    let model = build_llama_model(&loader).unwrap();
    greedy_tokens_bytes_from_model(&model, prompt, n)
}

fn greedy_tokens_bytes_from_model<M: llama_rs::model::Model + ?Sized>(
    model: &M,
    prompt: &[u32],
    n: usize,
) -> Vec<u8> {
    use llama_rs::model::Model;

    let backend: std::sync::Arc<dyn llama_rs::backend::Backend> =
        std::sync::Arc::new(llama_rs::backend::cpu::CpuBackend::default());
    let mut ctx = model.create_context(backend.clone());
    let mut out = Vec::with_capacity(n);

    let argmax = |logits: &llama_rs::tensor::Tensor| -> u32 {
        let data = logits.as_f32().unwrap();
        data.iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap()
            .0 as u32
    };

    let mut logits = model.forward(prompt, &mut ctx).unwrap();
    let mut next = argmax(&logits);
    out.push(next);

    for _ in 1..n {
        logits = model.forward(&[next], &mut ctx).unwrap();
        next = argmax(&logits);
        out.push(next);
    }

    let mut bytes = Vec::with_capacity(out.len() * 4);
    for t in out {
        bytes.extend_from_slice(&t.to_le_bytes());
    }
    bytes
}

// ---------------------------------------------------------------------
// Qwen3-MoE (non-MLA) SafeTensors oracle fixture.
//
// Unlike the DeepSeek-shaped fixture above, this exercises the generic
// `build_llama_model` path: direct (non-LoRA) Q/K/V/O projections, Qwen3
// qk-norm, and the same per-expert HF tensor layout
// (`mlp.experts.{E}.{gate,up,down}_proj.weight` + `mlp.gate.weight` router)
// that `map_deepseek_expert` now maps for any `Architecture::is_moe()`.
// ---------------------------------------------------------------------

const QW_HIDDEN: usize = 8;
const QW_N_HEADS: usize = 2;
const QW_HEAD_DIM: usize = QW_HIDDEN / QW_N_HEADS;
const QW_N_LAYERS: usize = 2;
const QW_VOCAB: usize = 16;
const QW_NUM_EXPERTS: usize = 4;
const QW_TOP_K: usize = 2;
const QW_EXPERT_FFN: usize = 8;

/// Writes a tiny synthetic Qwen3-MoE-shaped SafeTensors checkpoint: 2
/// layers (all MoE), hidden=8, 2 heads (no GQA), qk-norm, 4 routed experts
/// (top-2, no shared experts, plain softmax router), BF16 per-expert
/// projections. Mirrors `write_tiny_moe_safetensors`'s DeepSeek fixture but
/// with Qwen3's direct attention projections and no MLA/shared-expert
/// tensors.
///
/// Returns the owning `TempDir` (keep it alive for the file's lifetime) and
/// the model directory path.
pub fn write_tiny_qwen3_moe_safetensors() -> (tempfile::TempDir, std::path::PathBuf) {
    let dir = tempfile::TempDir::new().unwrap();

    let config = serde_json::json!({
        "model_type": "qwen3_moe",
        "hidden_size": QW_HIDDEN,
        "intermediate_size": QW_HIDDEN * 2,
        "num_hidden_layers": QW_N_LAYERS,
        "num_attention_heads": QW_N_HEADS,
        "num_key_value_heads": QW_N_HEADS,
        "head_dim": QW_HEAD_DIM,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-6,
        "vocab_size": QW_VOCAB,
        "num_experts": QW_NUM_EXPERTS,
        "num_experts_per_tok": QW_TOP_K,
        "moe_intermediate_size": QW_EXPERT_FFN,
        "rope_theta": 1000000.0,
    });
    std::fs::write(
        dir.path().join("config.json"),
        serde_json::to_string_pretty(&config).unwrap(),
    )
    .unwrap();

    let mut entries: Vec<StEntry> = Vec::new();

    entries.push((
        "model.embed_tokens.weight".into(),
        vec![QW_VOCAB, QW_HIDDEN],
        "F32",
        st_f32_bytes(&st_gen_vals(QW_VOCAB * QW_HIDDEN, 1)),
    ));
    entries.push((
        "model.norm.weight".into(),
        vec![QW_HIDDEN],
        "F32",
        st_f32_bytes(&vec![1.0f32; QW_HIDDEN]),
    ));
    entries.push((
        "lm_head.weight".into(),
        vec![QW_VOCAB, QW_HIDDEN],
        "F32",
        st_f32_bytes(&st_gen_vals(QW_VOCAB * QW_HIDDEN, 2)),
    ));

    for l in 0..QW_N_LAYERS {
        let seed = 100 * (l as u32 + 1);
        let p = format!("model.layers.{l}");

        entries.push((
            format!("{p}.input_layernorm.weight"),
            vec![QW_HIDDEN],
            "F32",
            st_f32_bytes(&vec![1.0f32; QW_HIDDEN]),
        ));
        entries.push((
            format!("{p}.post_attention_layernorm.weight"),
            vec![QW_HIDDEN],
            "F32",
            st_f32_bytes(&vec![1.0f32; QW_HIDDEN]),
        ));

        // Direct (non-LoRA) Q/K/V projections: HF [out, in] = [heads*head_dim, hidden].
        entries.push((
            format!("{p}.self_attn.q_proj.weight"),
            vec![QW_N_HEADS * QW_HEAD_DIM, QW_HIDDEN],
            "F32",
            st_f32_bytes(&st_gen_vals(QW_N_HEADS * QW_HEAD_DIM * QW_HIDDEN, seed + 1)),
        ));
        entries.push((
            format!("{p}.self_attn.k_proj.weight"),
            vec![QW_N_HEADS * QW_HEAD_DIM, QW_HIDDEN],
            "F32",
            st_f32_bytes(&st_gen_vals(QW_N_HEADS * QW_HEAD_DIM * QW_HIDDEN, seed + 2)),
        ));
        entries.push((
            format!("{p}.self_attn.v_proj.weight"),
            vec![QW_N_HEADS * QW_HEAD_DIM, QW_HIDDEN],
            "F32",
            st_f32_bytes(&st_gen_vals(QW_N_HEADS * QW_HEAD_DIM * QW_HIDDEN, seed + 3)),
        ));
        entries.push((
            format!("{p}.self_attn.o_proj.weight"),
            vec![QW_HIDDEN, QW_N_HEADS * QW_HEAD_DIM],
            "F32",
            st_f32_bytes(&st_gen_vals(QW_HIDDEN * QW_N_HEADS * QW_HEAD_DIM, seed + 4)),
        ));

        // Qwen3 per-head qk-norm: shape [head_dim].
        entries.push((
            format!("{p}.self_attn.q_norm.weight"),
            vec![QW_HEAD_DIM],
            "F32",
            st_f32_bytes(&vec![1.0f32; QW_HEAD_DIM]),
        ));
        entries.push((
            format!("{p}.self_attn.k_norm.weight"),
            vec![QW_HEAD_DIM],
            "F32",
            st_f32_bytes(&vec![1.0f32; QW_HEAD_DIM]),
        ));

        // Router: HF [out, in] = [n_experts, hidden] (expert-major).
        entries.push((
            format!("{p}.mlp.gate.weight"),
            vec![QW_NUM_EXPERTS, QW_HIDDEN],
            "F32",
            st_f32_bytes(&st_gen_vals(QW_NUM_EXPERTS * QW_HIDDEN, seed + 5)),
        ));

        // Per-expert projections, BF16, distinct per-expert values (same
        // convention as `write_tiny_moe_safetensors`).
        for e in 0..QW_NUM_EXPERTS {
            let expert_seed = seed + 10 + (e as u32) * 1000;
            entries.push((
                format!("{p}.mlp.experts.{e}.gate_proj.weight"),
                vec![QW_EXPERT_FFN, QW_HIDDEN],
                "BF16",
                st_bf16_bytes(&st_gen_vals(QW_EXPERT_FFN * QW_HIDDEN, expert_seed)),
            ));
            entries.push((
                format!("{p}.mlp.experts.{e}.up_proj.weight"),
                vec![QW_EXPERT_FFN, QW_HIDDEN],
                "BF16",
                st_bf16_bytes(&st_gen_vals(QW_EXPERT_FFN * QW_HIDDEN, expert_seed + 1)),
            ));
            entries.push((
                format!("{p}.mlp.experts.{e}.down_proj.weight"),
                vec![QW_HIDDEN, QW_EXPERT_FFN],
                "BF16",
                st_bf16_bytes(&st_gen_vals(QW_HIDDEN * QW_EXPERT_FFN, expert_seed + 2)),
            ));
        }
    }

    write_mixed_safetensors(&dir.path().join("model.safetensors"), &entries);
    let path = dir.path().to_path_buf();
    (dir, path)
}

/// The exact floor `ExpertStore::validate_budget(top_k)` computes for the
/// Qwen3-MoE fixture: `top_k * largest_expert_bytes * 2`, BF16 (2
/// bytes/element), mirroring `safetensors_floor_budget`.
pub fn qwen3_moe_floor_budget() -> u64 {
    let per_expert_bytes = 3 * QW_HIDDEN * QW_EXPERT_FFN * 2;
    (QW_TOP_K as u64) * (per_expert_bytes as u64) * 2
}
