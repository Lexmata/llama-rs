# GLM-5.2 Phase 6a — Load + Dense/MoE Forward Parity Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Load GLM-5.2 (`GlmMoeDsaForCausalLM`) and run its dense + MoE forward to numeric parity with a reference, DSA **off**, short context — reusing the existing MLA + DeepSeek-MoE machinery.

**Architecture:** GLM-5.2 is DeepSeek-V3.2-shaped (MLA attention + sigmoid `noaux_tc` MoE + shared expert + `first_k_dense_replace`). 6a adds a new `Architecture::GlmMoeDsa`, maps GLM's config onto the existing `MlaConfig`/`DeepSeekMoeConfig`, routes GLM through the existing DeepSeek builder/forward via a thin `model/glm.rs` wrapper, and pins the GGUF tensor/metadata names by inspecting the downloading unsloth Q8_0. The DSA "lightning indexer" is **parsed into a `DsaConfig` but left unused** — attention runs dense in 6a.

**Tech Stack:** Rust; existing `src/model/{mla.rs,deepseek.rs,deepseek_moe.rs,config.rs,hf_config.rs,architecture.rs,loader.rs}`; GGUF reader/writer; `llama-rs-inspect`.

## Global Constraints

- Clean-room: design only from `zai-org/GLM-5.2` `config.json`, the GLM-5.2/DeepSeek-V3.2 model card, and GGUF inspection. Never read any external inference-engine source.
- Reuse existing DeepSeek MLA/MoE code; do not fork it. GLM-specific bits live in `model/glm.rs` / `config.rs` additions.
- No behavior change to existing DeepSeek/other architectures — every existing test stays green.
- Errors are `Result` (`ModelError`/`ConfigError`), never panics on bad config/tensors.
- Verification gates (run per task): `cargo test --lib`; `cargo check`. GGUF-name pinning is gated on the first Q8_0 shard landing in `/home/joseph/models/GLM-5.2-Q8_0/Q8_0/`.
- Target config values (verbatim from `config.json`): hidden 6144, 78 layers, vocab 154880, 64 heads; MLA `q_lora_rank` 2048, `kv_lora_rank` 512, `qk_nope_head_dim` 192, `qk_rope_head_dim` 64, `v_head_dim` 256, `rope_interleave` true; MoE `n_routed_experts` 256, `num_experts_per_tok` 8, `n_shared_experts` 1, `moe_intermediate_size` 2048, dense `intermediate_size` 12288, `first_k_dense_replace` 3, `scoring_func` sigmoid, `topk_method` noaux_tc, `norm_topk_prob` true, `routed_scaling_factor` 2.5, `n_group`/`topk_group` 1; DSA `index_n_heads` 32, `index_head_dim` 128, `index_topk` 2048, `index_topk_freq` 4, `index_skip_topk_offset` 3, per-layer `indexer_types` (full/shared); MTP `num_nextn_predict_layers` 1.

---

## File Structure

- `src/model/architecture.rs` — add `GlmMoeDsa` variant + `glm_moe_dsa`/`GlmMoeDsaForCausalLM` detection; include in the MLA-family predicate.
- `src/model/config.rs` — add `DsaConfig` struct + `IndexerType` enum; add optional `dsa: Option<DsaConfig>` to the DeepSeek/MLA config carrier.
- `src/model/hf_config.rs` — map GLM `config.json` fields → `ModelConfig` + `MlaConfig` + `DeepSeekMoeConfig` + `DsaConfig`.
- `src/model/glm.rs` (new) — thin `build_glm_model(source) -> ModelResult<DeepSeekModel>` that reuses the DeepSeek builder with GLM config + records the GGUF/SafeTensors name conventions; re-exported from `src/model/mod.rs`.
- `src/model/loader.rs` — GLM GGUF metadata-key + tensor-name mapping (pinned from inspection).
- `src/engine.rs` — route `Architecture::GlmMoeDsa` to the GLM builder.
- `tests/glm_load.rs` (new) — synthetic-fixture structural load test + config-mapping assertions; download-gated layer-0 parity test behind a `model_path()` guard.

---

### Task 1: Architecture variant + detection

**Files:**
- Modify: `src/model/architecture.rs`
- Test: `src/model/architecture.rs` (`#[cfg(test)]`)

**Interfaces:**
- Produces: `Architecture::GlmMoeDsa`; `Architecture::from_str("glm_moe_dsa") == GlmMoeDsa`; `GlmMoeDsa.is_mla()` (or the existing MLA-family predicate) returns true.

- [ ] **Step 1: Write the failing test**
```rust
#[test]
fn glm_moe_dsa_detected_and_is_mla() {
    assert_eq!(Architecture::from_str("glm_moe_dsa"), Architecture::GlmMoeDsa);
    assert_eq!(Architecture::from_str("GlmMoeDsaForCausalLM"), Architecture::GlmMoeDsa);
    assert_eq!(Architecture::GlmMoeDsa.as_str(), "glm_moe_dsa");
    assert!(Architecture::GlmMoeDsa.is_mla_family());
}
```
Note: read `architecture.rs` first to confirm the exact predicate name used to group DeepSeek/MLA archs (grep for how `DeepSeek*` variants are grouped; the file already has an MLA/DeepSeek grouping predicate around line 486). Use that predicate's real name in the assertion.

- [ ] **Step 2: Run to verify it fails** — `cargo test --lib architecture::tests::glm_moe_dsa` → FAIL (no `GlmMoeDsa`).

- [ ] **Step 3: Implement**
Add `GlmMoeDsa` to the `Architecture` enum. In `from_str`, map `"glm_moe_dsa" => Self::GlmMoeDsa` and `"glmmoedsaforcausallm" => Self::GlmMoeDsa` (match the file's existing lowercasing convention). In `as_str`, `Self::GlmMoeDsa => "glm_moe_dsa"`. Add `Self::GlmMoeDsa` to the MLA-family predicate arm (the same `|`-chain that lists the DeepSeek variants). Remove the stale bare `GlmDsa` enum stub only if nothing references it (grep first); otherwise leave it.

- [ ] **Step 4: Run to verify it passes** — `cargo test --lib architecture::tests::glm_moe_dsa` → PASS.

- [ ] **Step 5: Commit** — `git add src/model/architecture.rs && git commit -m "LR: feat(glm): Architecture::GlmMoeDsa detection + MLA-family membership"`

---

### Task 2: `DsaConfig` + `IndexerType` (parsed, unused in 6a)

**Files:**
- Modify: `src/model/config.rs`
- Test: `src/model/config.rs` (`#[cfg(test)]`)

**Interfaces:**
- Produces:
```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndexerType { Full, Shared }

#[derive(Debug, Clone, PartialEq)]
pub struct DsaConfig {
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    pub index_topk_freq: usize,
    pub index_skip_topk_offset: usize,
    pub rope_interleave: bool,
    pub layer_types: Vec<IndexerType>,
}
```

- [ ] **Step 1: Write the failing test**
```rust
#[test]
fn dsa_config_layer_types_roundtrip() {
    let d = DsaConfig {
        index_n_heads: 32, index_head_dim: 128, index_topk: 2048,
        index_topk_freq: 4, index_skip_topk_offset: 3, rope_interleave: true,
        layer_types: vec![IndexerType::Full, IndexerType::Shared, IndexerType::Shared, IndexerType::Shared],
    };
    assert_eq!(d.layer_types[0], IndexerType::Full);
    assert_eq!(d.layer_types.iter().filter(|t| **t == IndexerType::Full).count(), 1);
}
```

- [ ] **Step 2: Run to verify it fails** — FAIL (types undefined).
- [ ] **Step 3: Implement** — add the two types above to `config.rs`. Do NOT wire them into any forward path yet.
- [ ] **Step 4: Run to verify it passes** — PASS.
- [ ] **Step 5: Commit** — `git commit -m "LR: feat(glm): DsaConfig/IndexerType (parsed, unused in 6a)"`

---

### Task 3: HF config → GLM `ModelConfig`/`MlaConfig`/`DeepSeekMoeConfig`/`DsaConfig` mapping

**Files:**
- Modify: `src/model/hf_config.rs`
- Test: `src/model/hf_config.rs` (`#[cfg(test)]`)

**Interfaces:**
- Consumes: `MlaConfig { q_lora_rank: Option<usize>, kv_lora_rank, qk_nope_head_dim, qk_rope_head_dim, v_head_dim }`, `DeepSeekMoeConfig { n_shared_experts, first_k_dense_replace, moe_layer_freq, routed_scaling_factor, scoring_func: ScoringFunc, topk_method: TopkMethod, norm_topk_prob, n_group, topk_group }`, `ScoringFunc::{Softmax,Sigmoid}`, `TopkMethod` (confirm the `noaux_tc` variant's exact name in `config.rs` — grep `TopkMethod`; DeepSeek V3 already uses it).
- Produces: the GLM branch of `HfConfig::to_model_config` populates all of the above from GLM field names, and populates `dsa: Some(DsaConfig{..})`.

- [ ] **Step 1: Write the failing test** (use a minimal GLM-shaped `HfConfig` built from the real field names)
```rust
#[test]
fn glm52_config_maps_to_mla_and_moe() {
    // Build an HfConfig from GLM-5.2's config.json fields (subset).
    let hf = HfConfig::from_json_str(r#"{
      "architectures":["GlmMoeDsaForCausalLM"], "model_type":"glm_moe_dsa",
      "hidden_size":6144, "num_hidden_layers":78, "vocab_size":154880,
      "num_attention_heads":64, "num_key_value_heads":64,
      "q_lora_rank":2048, "kv_lora_rank":512, "qk_nope_head_dim":192,
      "qk_rope_head_dim":64, "v_head_dim":256, "rope_interleave":true,
      "n_routed_experts":256, "num_experts_per_tok":8, "n_shared_experts":1,
      "moe_intermediate_size":2048, "intermediate_size":12288,
      "first_k_dense_replace":3, "scoring_func":"sigmoid", "topk_method":"noaux_tc",
      "norm_topk_prob":true, "routed_scaling_factor":2.5, "n_group":1, "topk_group":1,
      "index_n_heads":32, "index_head_dim":128, "index_topk":2048,
      "index_topk_freq":4, "index_skip_topk_offset":3, "indexer_rope_interleave":true,
      "mlp_layer_types":["dense","dense","dense","sparse"],
      "rms_norm_eps":1e-5, "max_position_embeddings":1048576
    }"#).unwrap();
    let cfg = hf.to_model_config().unwrap();
    let mla = cfg.mla.as_ref().expect("GLM must produce an MlaConfig");
    assert_eq!(mla.q_lora_rank, Some(2048));
    assert_eq!(mla.kv_lora_rank, 512);
    assert_eq!((mla.qk_nope_head_dim, mla.qk_rope_head_dim, mla.v_head_dim), (192, 64, 256));
    let moe = cfg.deepseek_moe.as_ref().expect("GLM must produce a DeepSeekMoeConfig");
    assert_eq!(moe.n_shared_experts, 1);
    assert_eq!(moe.first_k_dense_replace, 3);
    assert_eq!(moe.scoring_func, ScoringFunc::Sigmoid);
    assert!(moe.norm_topk_prob);
    assert!((moe.routed_scaling_factor - 2.5).abs() < 1e-6);
    let dsa = cfg.dsa.as_ref().expect("GLM must produce a DsaConfig");
    assert_eq!(dsa.index_topk, 2048);
    assert_eq!(dsa.layer_types.len(), 78); // one per layer, derived from indexer_types/pattern
}
```
Note: read `hf_config.rs` first for the exact `HfConfig` field names, the `from_json_str`/`to_model_config` signatures, and how the DeepSeek branch already fills `mla`/`deepseek_moe` (GLM reuses that path with GLM field names). Match the real accessor/constructor names — the test above uses illustrative names; adjust to the file's actual API. Confirm where `dsa`/`deepseek_moe`/`mla` live on the config carrier (Task 2 added `dsa`).

- [ ] **Step 2: Run to verify it fails** — FAIL (no GLM branch; `cfg.dsa` None).

- [ ] **Step 3: Implement**
Add `HfConfig` fields for the GLM/DSA keys (serde-optional). In `to_model_config`, detect the GLM arch (`model_type == "glm_moe_dsa"` or architectures contains `GlmMoeDsaForCausalLM`) and fill: `MlaConfig` from the q/kv-lora + head-dim fields; `DeepSeekMoeConfig` from the MoE fields (`scoring_func` "sigmoid" → `ScoringFunc::Sigmoid`; `topk_method` "noaux_tc" → the real `TopkMethod` variant; `moe_layer_freq` from `moe_layer_freq` default 1); `DsaConfig` with `layer_types` expanded to one entry per layer. Derive `layer_types`: prefer the config's explicit `indexer_types` array when present; else synthesize the documented pattern — first `index_skip_topk_offset` layers `Full`, then repeating `[Full, Shared×(index_topk_freq-1)]`. Reject (ConfigError) if `num_experts_per_tok`/`n_routed_experts` are missing (mirror the existing DeepSeek hard-error).

- [ ] **Step 4: Run to verify it passes** — PASS.

- [ ] **Step 5: Commit** — `git commit -m "LR: feat(glm): map GLM-5.2 config to MLA + DeepSeek-MoE + DsaConfig"`

---

### Task 4: Pin GLM GGUF metadata + tensor names from the Q8_0 (download-gated)

**Files:**
- Modify: `src/model/loader.rs` (GLM metadata-key + tensor-name mapping)
- Modify: `docs/superpowers/plans/2026-07-19-glm52-phase6a-load-moe-parity.md` (record the pinned names inline in this task as they're discovered)

**Interfaces:**
- Produces: GLM GGUF `general.architecture` string + the metadata keys for hidden/layers/heads/experts/MLA/DSA, and the per-layer tensor-name templates (attn q_a/q_b/kv_a/kv_b/o, ffn gate/up/down, expert names, shared-expert names, indexer names), wired into the loader's GLM path.

- [ ] **Step 1: Wait for shard 1** — confirm `ls -la /home/joseph/models/GLM-5.2-Q8_0/Q8_0/GLM-5.2-Q8_0-00001-of-00017.gguf` exists and is complete (size ≈ 48 GB, no `.incomplete`). If not yet present, this task BLOCKS; do Tasks 5–7 first (they don't need it) and return.

- [ ] **Step 2: Inspect** — `cargo run --release --bin llama-rs-inspect -- metadata /home/joseph/models/GLM-5.2-Q8_0/Q8_0/GLM-5.2-Q8_0-00001-of-00017.gguf` and `... dump <path> --tensor blk.0` (or the tensor-list flag). Record: the `general.architecture` value, every `glm*.`/`deepseek*.` metadata key with its value, and the exact `blk.0.*` tensor names (attn, ffn, experts, shared expert, and any indexer/`*index*` tensors). Paste the recorded names into this task as a table.

- [ ] **Step 3: Implement** — in `loader.rs`, map the recorded GGUF metadata keys into the same `ModelConfig`/`MlaConfig`/`DeepSeekMoeConfig`/`DsaConfig` fields as Task 3 (GGUF path parallels the SafeTensors path), and register the tensor-name templates for the GLM builder (Task 5). Follow the existing DeepSeek GGUF mapping in `loader.rs` as the pattern.

- [ ] **Step 4: Verify** — `cargo test --lib` stays green; add an ignored-by-default `#[test]` that, when the shard is present, opens it via `GgufFile::open` and asserts `to_model_config()` yields the Task-3 values (hidden 6144, 78 layers, kv_lora 512, 256 experts). Gate with `if !shard_present() { return; }`.

- [ ] **Step 5: Commit** — `git commit -m "LR: feat(glm): pin GLM-5.2 GGUF metadata + tensor names from Q8_0"`

---

### Task 5: `build_glm_model` — reuse the DeepSeek builder with GLM config

**Files:**
- Create: `src/model/glm.rs`
- Modify: `src/model/mod.rs` (add `pub mod glm;` + re-export `build_glm_model`)
- Modify: `src/engine.rs` (route `Architecture::GlmMoeDsa` → `build_glm_model`)
- Test: `src/model/glm.rs` (`#[cfg(test)]`)

**Interfaces:**
- Consumes: `build_deepseek_model(source: &dyn ModelSource) -> ModelResult<DeepSeekModel>` (deepseek.rs:801) and the GLM config from Tasks 3/4. Read `build_deepseek_model` first — determine whether it already reads `mla`/`deepseek_moe`/`rope_interleave` generically from `ModelConfig` (then `build_glm_model` is a thin arch-gate + name-convention selection), or whether it hard-codes DeepSeek tensor names (then `build_glm_model` supplies GLM name templates).
- Produces: `pub fn build_glm_model(source: &dyn ModelSource) -> ModelResult<DeepSeekModel>`.

- [ ] **Step 1: Write the failing test** — structural build on the synthetic fixture from Task 6 (so this test depends on Task 6's `write_tiny_glm_moe_gguf`; if implementing 5 before 6, write the fixture helper first). 
```rust
#[test]
fn build_glm_from_tiny_fixture() {
    let (_dir, path) = crate::model::glm::tests::write_tiny_glm_moe_gguf();
    let gguf = crate::gguf::GgufFile::open(&path).unwrap();
    let model = build_glm_model(&gguf).unwrap();
    assert_eq!(model.config().num_layers, 4);
    assert!(model.config().mla.is_some());
    // forward one token → vocab-sized logits, no panic (DSA off / dense path).
    let mut ctx = model.create_inference_context();
    let logits = model.forward(&[1u32], &mut ctx).unwrap();
    assert_eq!(logits.as_f32().unwrap().len(), model.config().vocab_size);
}
```

- [ ] **Step 2: Run to verify it fails** — FAIL (`build_glm_model` undefined).

- [ ] **Step 3: Implement** — `build_glm_model`: assert the source's architecture is `GlmMoeDsa`, then delegate to `build_deepseek_model` if it is name-generic; otherwise construct the `DeepSeekModel` via the same layer-builder passing GLM tensor-name templates (Task 4) + the GLM `MlaConfig`/`DeepSeekMoeConfig`. Honor `rope_interleave` (GLM=true; confirm DeepSeek path already interleaves rope pairs `(2i,2i+1)` per the MLA module — if so it's a no-op; if the MLA rope path is configurable, thread the flag). In `engine.rs`, add the `Architecture::GlmMoeDsa => build_glm_model(&loader)?` arm next to the DeepSeek arm (engine.rs:566).

- [ ] **Step 4: Run to verify it passes** — PASS; `cargo test --lib` green.

- [ ] **Step 5: Commit** — `git commit -m "LR: feat(glm): build_glm_model reusing DeepSeek forward; route GlmMoeDsa in engine"`

---

### Task 6: Tiny synthetic GLM-MoE GGUF fixture

**Files:**
- Modify: `src/model/glm.rs` (`#[cfg(test)]` helper `write_tiny_glm_moe_gguf`)

**Interfaces:**
- Produces: `pub(crate) fn write_tiny_glm_moe_gguf() -> (tempfile::TempDir, std::path::PathBuf)` — a 4-layer GLM-MoE GGUF (hidden 32, 2 heads, kv_lora 16, qk_nope 8/qk_rope 8/v_head 16, 8 experts top-2, 1 shared, first_k_dense_replace 1, sigmoid noaux_tc) with all `blk.*` tensors the GLM builder resolves, using the metadata keys pinned in Task 4. Deterministic non-uniform weights (avoid tied-logit argmax nondeterminism — see the phase-5 server-test lesson: give `output.weight` a dominant column).

- [ ] **Step 1: Write the failing test** — the Task-5 `build_glm_from_tiny_fixture` already exercises it; add a focused one:
```rust
#[test]
fn tiny_glm_fixture_loads_config() {
    let (_d, path) = write_tiny_glm_moe_gguf();
    let gguf = crate::gguf::GgufFile::open(&path).unwrap();
    let cfg = gguf.to_model_config().unwrap();
    assert_eq!(cfg.num_layers, 4);
    assert_eq!(cfg.mla.as_ref().unwrap().kv_lora_rank, 16);
    assert_eq!(cfg.deepseek_moe.as_ref().unwrap().first_k_dense_replace, 1);
}
```

- [ ] **Step 2: Run to verify it fails** — FAIL (helper undefined).

- [ ] **Step 3: Implement** — use `GgufBuilder` (see the phase-5 `write_tiny_dense_gguf` in `src/server/handlers.rs` tests as the pattern) to emit GLM metadata keys (from Task 4) + all per-layer tensors: `token_embd`, `output_norm`, `output`, and per `blk.i`: attn norm, q_a/q_b (or q_proj if q_lora omitted — here q_lora present), kv_a_proj_with_mqa, kv_b, attn_output, ffn_norm; layer 0 dense ffn (gate/up/down); layers 1..4 MoE (`ffn_gate_exps`/`ffn_up_exps`/`ffn_down_exps` fused 3D or per-expert per the pinned convention) + shared-expert ffn + router `ffn_gate_inp`. Use small deterministic weights with a dominant output column.

- [ ] **Step 4: Run to verify it passes** — PASS.

- [ ] **Step 5: Commit** — `git commit -m "LR: test(glm): tiny synthetic GLM-MoE GGUF fixture"`

---

### Task 7: Structural + config-mapping integration test

**Files:**
- Create: `tests/glm_load.rs`

**Interfaces:**
- Consumes: `build_glm_model`, `write_tiny_glm_moe_gguf` (expose via a tiny `pub` test-only re-export or rebuild the fixture inline in the integration test).

- [ ] **Step 1: Write the failing test**
```rust
#[test]
fn glm_tiny_end_to_end_greedy_is_deterministic() {
    let (_d, path) = build_tiny_glm_gguf(); // inline builder mirroring Task 6
    let engine = llama_rs::Engine::load(llama_rs::EngineConfig {
        model_path: path, temperature: 0.0, max_tokens: 8, use_gpu: false,
        ..Default::default()
    }).unwrap();
    let a = engine.generate("hello", 8).unwrap();
    let b = engine.generate("hello", 8).unwrap();
    assert_eq!(a, b, "greedy GLM decode must be deterministic");
    assert!(!a.is_empty());
}
```

- [ ] **Step 2: Run to verify it fails** — FAIL (until Tasks 1–6 land).
- [ ] **Step 3: Implement** — inline `build_tiny_glm_gguf` (or re-export the Task-6 helper for integration use). No new production code beyond Tasks 1–6.
- [ ] **Step 4: Run to verify it passes** — `cargo test --test glm_load` → PASS.
- [ ] **Step 5: Commit** — `git commit -m "LR: test(glm): end-to-end tiny GLM greedy determinism"`

---

### Task 8: Real GLM-5.2 layer-0 parity (download-gated capstone)

**Files:**
- Modify: `tests/glm_load.rs`

**Interfaces:**
- Consumes: the completed Q8_0 download at `/home/joseph/models/GLM-5.2-Q8_0/Q8_0/` (all 17 shards) and a reference layer-0 hidden-state dump.

- [ ] **Step 1: Gate** — a `glm52_model_path()` helper returns `None` (test early-returns) unless all 17 shards are present. Same pattern as the DeepSeek e2e `model_path()` guard.

- [ ] **Step 2: Reference** — obtain a layer-0 post-attention (or post-layer-0) hidden-state reference for a fixed short prompt. Options in priority: (a) a `scripts/` reference dump produced from the HF model config + a minimal numpy MLA+MoE recompute; (b) if unavailable, assert internal consistency instead: CPU forward of the real Q8_0 is deterministic across runs and the first generated token matches a recorded golden token id (record it once, on first green run, into the test). Document which oracle is used.

- [ ] **Step 3: Implement the test** — load the real Q8_0 via `Engine::load` (CPU, DSA off is the only path in 6a), forward the fixed prompt, and assert the chosen oracle (hidden-state to 6+ decimals, or golden-token determinism). This is the milestone-6a acceptance gate.

- [ ] **Step 4: Run** — `cargo test --test glm_load -- --ignored` (or the guard makes it a no-op until shards land) → PASS when the model is present.

- [ ] **Step 5: Commit** — `git commit -m "LR: test(glm): GLM-5.2 real-checkpoint layer-0 parity (download-gated)"`

---

## Out of scope for 6a (later milestones)

- DSA sparse attention (indexer, top-k, gather, full/shared sharing) — **6b**. `DsaConfig` is parsed now but attention runs dense.
- CUDA GLM forward + DSA kernels + VRAM streaming — **6c**.
- GLM MTP (nextn head + speculative loop) — **6d**.
