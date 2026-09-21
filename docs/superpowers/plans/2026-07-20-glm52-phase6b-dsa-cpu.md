# GLM-5.2 Phase 6b — DSA Sparse Attention (CPU) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run GLM-5.2 end-to-end on CPU with its **DSA (lightning-indexer) sparse attention** active, verified against the real `unsloth/GLM-5.2-GGUF` Q8_0 checkpoint.

**Architecture:** Phase 6a landed GLM config mapping + `build_glm_model` delegating to the DeepSeek forward (DSA off, dense attention). 6b adds: the GGUF loader path for the real `glm-dsa.*` metadata, the lightning indexer (`I_{t,s} = Σ_j W_j·ReLU(Q^I_{t,j}·K^I_s)`), top-k selection, gathered MLA attention, and the full/shared indexer-sharing schedule — wired in at the `build_glm_model` seam so DeepSeek is untouched.

**Tech Stack:** Rust; `src/model/{mla.rs, glm.rs, config.rs, loader.rs}`; new `src/model/dsa.rs`; `llama-rs-inspect`.

## Global Constraints

- **Clean-room.** Design only from the GLM-5.2 `config.json`, the published DSA description, and our own GGUF inspection. Never read any external inference-engine source.
- **Do not regress DeepSeek.** MLA/MoE are shared; every DeepSeek/Kimi/Hunyuan test stays green. DSA is GLM-only, opt-out via `--dsa off`.
- `Result<T>` over panics; `thiserror`/`tracing`; validate untrusted model input.
- **Verified real values** (from `llama-rs-inspect` on the Q8_0, namespace `glm-dsa.*`): `block_count 79` (**78 transformer + 1 MTP `nextn` block**), `embedding_length 6144`, `attention.head_count 64`, `attention.head_count_kv 1`, `attention.q_lora_rank 2048`, `attention.kv_lora_rank 512`, `attention.key_length 576`, `attention.key_length_mla 256`, `attention.value_length 512`, `attention.value_length_mla 256`, `attention.indexer.head_count 32`, `attention.indexer.key_length 128`, `attention.indexer.top_k 2048`, `leading_dense_block_count 3`, `expert_count 256`, `expert_used_count 8`, `expert_shared_count 1`, `expert_gating_func 2` (sigmoid), `expert_weights_norm true`, `expert_weights_scale 2.5`, `expert_group_count 1`, `rope.dimension_count 64`, `rope.freq_base 8000000`, `nextn_predict_layers 1`, `vocab_size 154880`, `attention.layer_norm_rms_epsilon 1e-5`.
- **DSA algorithm (pinned, clean-room):** per query `t`, per past key `s`:
  `I_{t,s} = Σ_{j=1..H_I} W_{t,j} · ReLU( Q^I_{t,j} · K^I_s )`
  where `H_I = 32` indexer heads of dim `128`, `K^I_s` is a **single MQA key vector** per token (shared across heads), `W_{t,j}` are per-head weights from `weights_proj`. Then take the **top-`k`** (`k = 2048`) scoring causal positions.
- **Per-layer indexer tensors** (HF names; GGUF equivalents pinned in Task 1): `self_attn.indexer.wq_b` (→`Q^I`, from the q-LoRA compressed rep), `self_attn.indexer.wk` (→`K^I`), `self_attn.indexer.k_norm` (weight **and bias** — normalizes `K^I`), `self_attn.indexer.weights_proj` (→`W_j`). Interleaved RoPE on the indexer q/k (`indexer_rope_interleave: true`).
- **Correctness oracle:** when `seq_len ≤ top_k`, every causal position is selected, so **DSA output must be bit-identical to dense MLA attention**. This is the primary test.

---

## File Structure

- `src/model/loader.rs` — map `glm-dsa.*` GGUF metadata → `ModelConfig`/`MlaConfig`/`DeepSeekMoeConfig`/`DsaConfig`; skip/park the MTP `nextn` block; load the four per-layer indexer tensors.
- `src/model/config.rs` — `DsaConfig` exists from 6a; add the resolved per-layer schedule + a `dsa_enabled` toggle.
- `src/model/dsa.rs` (**new**) — `DsaIndexer` (weights + forward → scores), `select_topk`, `Selection`. One responsibility: turn a hidden state + cached indexer keys into a set of selected positions.
- `src/model/mla.rs` — `MlaLayer::forward` gains an optional `selection: Option<&[u32]>`; when `Some`, the attention loop iterates only those cached positions. `None` = today's dense behavior (DeepSeek path unchanged).
- `src/model/glm.rs` — `build_glm_model` stops delegating blindly: builds a GLM model that owns `DsaIndexer`s + the layer schedule and drives the DSA seam.
- `tests/glm_dsa.rs` (**new**) — bit-identity oracle, indexer unit tests, sharing/bypass tests; real-checkpoint parity behind a path guard.

---

### Task 1: GGUF loader for `glm-dsa.*` + MTP block handling

**Files:** Modify `src/model/loader.rs`; Test: `src/model/loader.rs` `#[cfg(test)]` + `tests/glm_load.rs`

**Interfaces:**
- Produces: a GGUF-sourced `ModelConfig` for GLM equal to the SafeTensors-sourced one from 6a (same `MlaConfig`/`DeepSeekMoeConfig`/`DsaConfig` values), with `num_layers = 78` (not 79).

- [ ] **Step 1: Inspect and record the real names.** Run:
  `./target/release/llama-rs-inspect metadata /home/joseph/models/GLM-5.2-Q8_0/Q8_0/GLM-5.2-Q8_0-00001-of-00017.gguf`
  Record every `glm-dsa.*` key (the verified list is in Global Constraints). Then determine the **tensor** names — the inspect default prints a count but not names, so add a `--tensors` flag to `src/bin/inspect.rs` (or grep the GGUF) and record the `blk.N.*` names, especially the four indexer tensors and whether `blk.78.*` (the MTP block) differs. Paste the recorded names into this task as a table before coding.

- [ ] **Step 2: Write the failing test**
```rust
#[test]
fn glm_gguf_metadata_maps_like_safetensors() {
    let Some(path) = glm52_gguf_path() else { return }; // guard: real model present
    let gguf = crate::gguf::GgufFile::open(&path).unwrap();
    let cfg = gguf.to_model_config().unwrap();
    assert_eq!(cfg.num_layers, 78, "MTP nextn block must not count as a transformer layer");
    assert_eq!(cfg.hidden_size, 6144);
    let mla = &cfg.mla;
    assert_eq!(mla.q_lora_rank, Some(2048));
    assert_eq!(mla.kv_lora_rank, 512);
    let dsa = cfg.dsa.as_ref().expect("GLM GGUF must produce DsaConfig");
    assert_eq!((dsa.index_n_heads, dsa.index_head_dim, dsa.index_topk), (32, 128, 2048));
    assert_eq!(dsa.layer_types.len(), 78);
}
```
Adjust accessor names to the real API (read `loader.rs`'s existing `deepseek2.*` GGUF mapping as the pattern).

- [ ] **Step 3: Run to verify it fails** — `cargo test --lib glm_gguf_metadata` → FAIL (no `glm-dsa` mapping).

- [ ] **Step 4: Implement** — add a `glm-dsa` arm to the GGUF metadata mapping mirroring the `deepseek2.*` arm, reading the keys from Global Constraints. Map `attention.indexer.*` → `DsaConfig`. **`block_count 79` minus `nextn_predict_layers 1` = 78 transformer layers**; the MTP block is loaded-but-unused in 6b (park it exactly as the DeepSeek MTP head is parked — read how `deepseek.rs` handles `has_mtp`). `leading_dense_block_count` → `first_k_dense_replace`. `expert_gating_func 2` → `ScoringFunc::Sigmoid`; `expert_weights_scale` → `routed_scaling_factor`; `expert_weights_norm` → `norm_topk_prob`.

- [ ] **Step 5: Run to verify it passes**, then `cargo test --lib` full green.

- [ ] **Step 6: Commit** — `git commit -m "LR: feat(glm): GGUF loader mapping for glm-dsa metadata (+ MTP block excluded from layer count)"`

---

### Task 2: Resolve the layer schedule — every GGUF layer indexes (drop the heuristic)

**Files:** Modify `src/model/loader.rs`, `src/model/config.rs`; Test: `tests/glm_gguf_load.rs`

**Rationale (empirically settled — do NOT re-litigate):** inspection of the real Q8_0 shows
(a) **all 79 layers carry a complete indexer weight set** (`blk.N.indexer.{attn_q_b, attn_k, k_norm.weight, k_norm.bias, proj}` for every `N`), and
(b) the GGUF metadata contains **no** `indexer_types` / `topk_freq` / `skip_offset` key — the only indexer keys are `attention.indexer.{head_count, key_length, top_k}`.
Therefore, in the GGUF representation **every layer computes its own index and attends sparsely**; there is no full/shared sharing to honor. 6a's synthesized `layer_types` heuristic (`Full` at 0,1,2,3,7,11…) was wrong *and* is unnecessary. The HF `config.json` `indexer_types` array is an HF-side detail the GGUF conversion does not carry; keep it parsed (6a) but treat it as **not required for inference**, and do not build sharing machinery we cannot validate against the real artifact.

**Interfaces:** `DsaConfig` keeps `index_n_heads`/`index_head_dim`/`index_topk`. `layer_types` becomes advisory-only: `Option<Vec<IndexerType>>` (populated from HF `indexer_types` when present, `None` for GGUF). Nothing in the forward path reads it.

- [ ] **Step 1: Write the failing test**
```rust
#[test]
fn glm_gguf_every_layer_carries_its_own_indexer() {
    let Some(path) = glm52_gguf_path() else { return };
    let gguf = crate::gguf::GgufFile::open(&path).unwrap();
    let n = gguf.data.get_u32("glm-dsa.block_count").unwrap() as usize;
    for layer in 0..n {
        assert!(
            gguf.data.tensors.iter().any(|t| t.name == format!("blk.{layer}.indexer.attn_k.weight")),
            "layer {layer} must carry its own indexer (GGUF has no sharing schedule)"
        );
    }
    let cfg = gguf.to_model_config().unwrap();
    let dsa = cfg.dsa.as_ref().unwrap();
    assert!(dsa.layer_types.is_none(), "GGUF carries no indexer schedule; layer_types must be None");
}
```

- [ ] **Step 2: Run to verify it fails** (currently `layer_types` is a length-78 all-`Full` vec).

- [ ] **Step 3: Implement** — change `DsaConfig.layer_types` to `Option<Vec<IndexerType>>`; GGUF sets `None`; the HF path sets `Some(parsed)` when `indexer_types` is present (keep the existing length validation) and `None` when absent. **Delete the synthesis fallback and the `RECONCILE-6b` marker entirely** (resolved: no schedule is needed). Update the 6a tests that asserted the synthesized pattern — they now assert `None`/`Some(explicit)` instead. Document on `DsaConfig` that every layer indexes and `layer_types` is advisory metadata only.

- [ ] **Step 4: Verify** — test passes with the real model; `cargo test --lib` fully green (the 6a synthesis tests must be updated, not deleted wholesale — preserve any that still assert real behavior).

- [ ] **Step 5: Commit** — `git commit -m "LR: fix(glm): every GGUF layer owns its indexer; drop the unusable full/shared schedule heuristic"`

---

### Task 3: The lightning indexer (scores)

**Files:** Create `src/model/dsa.rs`; Modify `src/model/mod.rs`; Test: `src/model/dsa.rs` `#[cfg(test)]`

**Interfaces:**
- Produces:
```rust
pub struct DsaIndexer { /* wq_b, wk, k_norm(weight+bias), weights_proj, cfg dims, rope inv_freq */ }
impl DsaIndexer {
    /// Project + cache this position's indexer key. Call once per token.
    pub fn write_key(&self, hidden: &Tensor, position: usize, key_cache: &mut Tensor,
                     backend: &dyn Backend) -> ModelResult<()>;
    /// Score every cached key `0..=position` against this query.
    /// Returns `scores[s]` for `s in 0..=position`.
    pub fn scores(&self, q_compressed: &Tensor, hidden: &Tensor, position: usize,
                  key_cache: &Tensor, backend: &dyn Backend) -> ModelResult<Vec<f32>>;
}
```
`key_cache` is `[max_seq_len, index_head_dim]` (MQA: one key per token).

- [ ] **Step 1: Write the failing test** — hand-computed, tiny dims (`H_I=2`, `d_I=4`, 3 positions), identity-ish weights so the expected scores are computable by hand:
```rust
#[test]
fn indexer_scores_match_hand_computed_relu_gated_sum() {
    // Build a DsaIndexer with known small weights; write 3 keys; score at position 2.
    // Expected: scores[s] = sum_j w_j * relu(dot(q_j, k_s))
    let idx = tiny_indexer();                    // helper in this test module
    let (mut kc, backend) = (key_cache(3, 4), CpuBackend::new());
    for (p, h) in hiddens.iter().enumerate() { idx.write_key(h, p, &mut kc, &backend).unwrap(); }
    let got = idx.scores(&q_comp, &hiddens[2], 2, &kc, &backend).unwrap();
    assert_eq!(got.len(), 3);
    for (s, expected) in hand_computed.iter().enumerate() {
        assert!((got[s] - expected).abs() < 1e-5, "score[{s}]: got {} want {expected}", got[s]);
    }
    // ReLU gate is real: a q·k that is negative must contribute exactly 0.
    assert_eq!(got[negative_dot_position], 0.0);
}
```

- [ ] **Step 2: Run to verify it fails** (no `DsaIndexer`).

- [ ] **Step 3: Implement** `src/model/dsa.rs`:
  - `write_key`: `k = wk(hidden)` → `[index_head_dim]`; apply `k_norm` (LayerNorm **with bias** — verify weight+bias are both present per the real tensor list); apply interleaved RoPE at `position`; store into `key_cache[position]`.
  - `scores`: `q = wq_b(q_compressed)` → `[H_I, index_head_dim]`, interleaved RoPE at `position`; `w = weights_proj(hidden)` → `[H_I]`; then for each `s in 0..=position`: `score[s] = Σ_j w[j] * relu(dot(q[j], key_cache[s]))`.
  - Reuse the crate's existing RoPE helper (read `mla.rs`'s rope application for the interleaved `(2i, 2i+1)` pairing convention already pinned for DeepSeek).
  - No allocation in the per-token loop beyond the scores `Vec` (AGENTS.md hot-path rule): reuse a scratch buffer where practical.

- [ ] **Step 4: Verify** — test passes; `cargo test --lib dsa` green.

- [ ] **Step 5: Commit** — `git commit -m "LR: feat(glm): DSA lightning indexer (ReLU-gated multi-head scores)"`

---

### Task 4: Top-k selection

**Files:** Modify `src/model/dsa.rs`; Test: same file

**Interfaces:** Produces `pub fn select_topk(scores: &[f32], top_k: usize) -> Vec<u32>` — returns selected positions **in ascending position order** (so downstream attention keeps cache order), all positions when `scores.len() <= top_k`.

- [ ] **Step 1: Write the failing test**
```rust
#[test]
fn select_topk_picks_highest_and_preserves_order() {
    let scores = [0.1, 5.0, 0.2, 4.0, 0.3];
    let sel = select_topk(&scores, 2);
    assert_eq!(sel, vec![1, 3], "must pick the 2 highest, in ascending position order");
}
#[test]
fn select_topk_returns_all_when_seq_len_le_topk() {
    let scores = [0.5, 0.1, 0.9];
    assert_eq!(select_topk(&scores, 8), vec![0, 1, 2]);
    assert_eq!(select_topk(&scores, 3), vec![0, 1, 2]);
}
```

- [ ] **Step 2: Run to verify it fails.**

- [ ] **Step 3: Implement** — partial selection (e.g. `select_nth_unstable_by` on an index vec) for O(n) rather than a full sort, then sort the chosen indices ascending. Early-return `(0..n)` when `n <= top_k` (this is the bypass fast path and the bit-identity guarantee).

- [ ] **Step 4: Verify** — tests pass.

- [ ] **Step 5: Commit** — `git commit -m "LR: feat(glm): DSA top-k position selection"`

---

### Task 5: Gathered MLA attention (+ bit-identity oracle)

**Files:** Modify `src/model/mla.rs`; Test: `src/model/mla.rs` `#[cfg(test)]`

**Interfaces:** `MlaLayer::forward` gains a trailing `selection: Option<&[u32]>` parameter. `None` → today's dense loop over `0..=position` (DeepSeek path, byte-identical). `Some(sel)` → attend only over the cached positions in `sel`. Update the DeepSeek call sites to pass `None`.

- [ ] **Step 1: Write the failing test — THE ORACLE**
```rust
#[test]
fn mla_selection_of_all_positions_is_bit_identical_to_dense() {
    // Same layer, same cache, same inputs; run dense vs selection=[0..=pos].
    let dense = layer.forward(&x, pos, &mut kc.clone(), &mut vc.clone(), &backend, None).unwrap();
    let all: Vec<u32> = (0..=pos as u32).collect();
    let sel = layer.forward(&x, pos, &mut kc.clone(), &mut vc.clone(), &backend, Some(&all)).unwrap();
    assert_eq!(dense.as_f32().unwrap(), sel.as_f32().unwrap(),
        "selecting every position must be bit-identical to dense attention");
}
#[test]
fn mla_selection_subset_ignores_unselected_positions() {
    // Poison an unselected cache row with huge values; output must be unchanged.
}
```

- [ ] **Step 2: Run to verify it fails** (signature).

- [ ] **Step 3: Implement** — thread `selection` into the attention score/softmax/weighted-sum loops: where the code iterates `0..=position`, iterate `selection.iter().copied()` instead (keeping causal order). Softmax normalizes over the selected set only. Do **not** change any math for the `None` path.

- [ ] **Step 4: Verify** — both tests pass; **all DeepSeek/Kimi tests still green** (`cargo test --lib`), proving no regression.

- [ ] **Step 5: Commit** — `git commit -m "LR: feat(mla): optional position-selection for sparse attention (dense path unchanged)"`

---

### Task 6: Wire DSA into the GLM forward (the 6b seam)

**Files:** Modify `src/model/glm.rs`, `src/model/loader.rs`; Test: `tests/glm_dsa.rs` (new)

**Interfaces:** `build_glm_model` constructs a `DsaIndexer` **per layer** (every layer owns one — see Task 2) plus a per-layer indexer key cache. The GLM forward, for each layer: `write_key` → `scores` → `select_topk` → pass the `Selection` to `MlaLayer::forward`. `--dsa off` and `seq_len <= top_k` → pass `None` (dense). No cross-layer index sharing (the GGUF carries no schedule).

- [ ] **Step 1: Write the failing test**
```rust
#[test]
fn glm_dsa_matches_dense_when_seq_len_below_topk() {
    // Tiny synthetic GLM with top_k larger than the prompt length.
    let out_dsa   = run_tiny_glm(/*dsa=*/true,  "hello world");
    let out_dense = run_tiny_glm(/*dsa=*/false, "hello world");
    assert_eq!(out_dsa, out_dense, "with seq_len <= top_k, DSA must equal dense");
}
#[test]
fn glm_dsa_sparsifies_above_topk() {
    // With a deliberately tiny top_k (e.g. 2) and a longer prompt, DSA must
    // (a) still run and (b) differ from dense — proving selection engages.
    let out_dsa   = run_tiny_glm_topk(2, "a b c d e f");
    let out_dense = run_tiny_glm(/*dsa=*/false, "a b c d e f");
    assert_ne!(out_dsa, out_dense, "above top_k, sparse attention must diverge from dense");
}
```
Extend the 6a fixture (`tests/common::write_tiny_glm_safetensors`) with the **five** indexer tensors per layer (`indexer.{attn_q_b, attn_k, k_norm.weight, k_norm.bias, proj}`) and a configurable `index_topk` so both branches are exercisable.

- [ ] **Step 2: Run to verify it fails.**

- [ ] **Step 3: Implement** — GLM forward owns the schedule loop; `build_glm_model` diverges from `build_deepseek_model` here (this is the seam 6a deliberately left live in `engine.rs`). Load the four indexer tensors per `Full` layer. Honor `--dsa off` / `--dsa-topk` CLI flags (add them to `main.rs` + `EngineConfig`).

- [ ] **Step 4: Verify** — tests pass; `cargo test --lib` + `cargo test --test glm_dsa` + `--test glm_load` green; DeepSeek untouched.

- [ ] **Step 5: Commit** — `git commit -m "LR: feat(glm): wire DSA sparse attention into the GLM forward (full/shared sharing + dense bypass)"`

---

### Task 7: Real GLM-5.2 parity (capstone)

**Files:** Modify `tests/glm_dsa.rs`

- [ ] **Step 1: Guard** — `glm52_gguf_path()` returns `None` unless all 17 shards exist; test early-returns.

- [ ] **Step 2: DSA-off baseline first** — greedy-decode a fixed short prompt on the real Q8_0 with `--dsa off`; record the token ids as the golden baseline (this also closes 6a's parked Task 8).

- [ ] **Step 3: DSA-on equality at short context** — same prompt with DSA on. Because the prompt is far shorter than `top_k = 2048`, output **must be identical** to the baseline. This is the real-model bit-identity oracle.

- [ ] **Step 4: Long-context smoke** — a prompt longer than `top_k` (or a temporarily lowered `--dsa-topk`, e.g. 8) so sparsity genuinely engages: assert it runs, is deterministic across two runs, and produces non-empty coherent output. (No golden string — sparse output legitimately differs from dense above `top_k`.)

- [ ] **Step 5: Commit** — `git commit -m "LR: test(glm): real GLM-5.2 DSA parity on Q8_0 (dense-equality below top_k)"`

---

## Out of scope for 6b (later milestones)

- **6c** — CUDA DSA kernels (indexer, top-k, gathered attention) + GPU streaming for GLM.
- **6d** — GLM MTP (the `nextn` block is loaded-but-parked in 6b; `index_share_for_mtp_iteration` reuses the DSA selection across draft iterations).
- FP8, the offline converter, KV persistence (phases 7–9).
