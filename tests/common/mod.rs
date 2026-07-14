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
