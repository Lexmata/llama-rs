# Hunyuan-v1-MoE Implementation Plan (Phase 2 of 3)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make `Architecture::HunyuanMoe` (`hunyuan_v1_moe` / GGUF `hunyuan-moe`,
e.g. `tencent/Hunyuan-A13B-Instruct`) load and run coherently from both GGUF
and SafeTensors, by giving the generic decoder a softmax-gated MoE FFN that
reuses `DeepSeekMoeLayer`'s already-tested gating math.

**Architecture:** Hunyuan-v1-MoE reuses 100% of Phase 1's attention block
(GQA, `qk_norm_after_rope`, CLA, NTK-alpha RoPE — no changes needed there).
The new work is the MoE FFN: add a `FfnLayer::DeepSeekMoe` variant wrapping
the existing (currently loader-less) `DeepSeekMoeLayer` type, and write the
**first real GGUF/SafeTensors loader this codebase has ever had for
`DeepSeekMoeLayer`** — today it only exists via hand-built unit-test
fixtures in `deepseek_moe.rs`/`deepseek.rs`, with no code path that
constructs one from actual model files. This plan builds that loading path
for Hunyuan's shape (softmax, no bias, 1 shared + 64 routed experts,
top-8); Hy3 (Phase 3) will reuse the exact same `FfnLayer::DeepSeekMoe`
variant and loader function with different config values (sigmoid + bias).

**Tech Stack:** Rust. No new dependencies.

**This is Phase 2 of 3** (see
`docs/superpowers/specs/2026-07-06-hunyuan-support-design.md`, §Phase 2).
Phase 1 (Hunyuan-Dense) already landed on `feature/LR-hunyuan-dense`
(PR #15, not yet merged) — this plan's worktree is branched from that
branch, not `develop`, since it depends on Phase 1's `qk_norm_after_rope`
and CLA plumbing. Rebase onto `develop` once PR #15 merges.

---

## File Structure

| File | Change |
|---|---|
| `src/model/layers.rs` | New `FfnLayer::DeepSeekMoe(DeepSeekMoeLayer)` variant; wire it into the 3 existing `ffn()`/`moe()`/`no_gate_ffn()` accessors and the 4 existing FFN-dispatch match sites in `forward`/`forward_turboquant`. |
| `src/model/loader.rs` | New `load_hunyuan_moe_layer` function (GGUF), mirroring the existing `load_moe_layer`'s batched-expert-loading pattern but constructing a `DeepSeekMoeLayer` instead of a `moe::MoeLayer`. Dispatch on `Architecture::HunyuanMoe` inside the existing `if config.is_moe() { ... }` branch. New GGUF metadata keys read in `parse_config` for `deepseek_moe` fields. |
| `src/model/hf_config.rs` | New `HfConfig` fields for Hunyuan-MoE's `config.json` shape (which differs from DeepSeek's field names/types — several are per-layer arrays). New `hunyuan_v1_moe` architecture-detection arm. New MoE-wiring block (parallel to the existing MLA-gated DeepSeek block, but gated on `Architecture::HunyuanMoe` instead). |
| `src/safetensors/names.rs` | New `map_hunyuan_moe_expert` function (Hunyuan's HF names differ from DeepSeek's for the router and shared-expert tensors, even though routed-expert naming is identical) and a broadened dispatch condition in `from_tensor_names` to also try it for `HunyuanMoe`. |

No new files — every change lands in an existing file already touched by
Phase 1 or by the (test-only) DeepSeek MoE work.

---

### Task 1: `FfnLayer::DeepSeekMoe` variant

**Files:**
- Modify: `src/model/layers.rs:1184-1193` (enum), `:1253-1273` (3 accessor methods), `:1392-1454` and `:1661-1711` (4 FFN-dispatch match sites inside `forward`/`forward_turboquant`)
- Test: `src/model/layers.rs` (inline test module)

`DeepSeekMoeLayer` (in `src/model/deepseek_moe.rs`) already implements
softmax/sigmoid gating, optional expert-routing bias, shared experts, and
`routed_scaling_factor` — it's fully built and unit-tested, just never
wired into the generic `TransformerLayer` FFN dispatch that `llama.rs`'s
decoder loop uses. This task adds that wiring only; no changes to
`DeepSeekMoeLayer` itself.

- [ ] **Step 1: Write the failing test**

Add to `src/model/layers.rs`'s existing `#[cfg(test)] mod tests` block:

```rust
#[test]
fn ffn_layer_deepseek_moe_variant_routes_through_forward() {
    use crate::model::config::{DeepSeekMoeConfig, ScoringFunc, TopkMethod};
    use crate::model::deepseek_moe::DeepSeekMoeLayer;
    use crate::model::moe::MoeExpert;

    let hidden = 4usize;
    let num_experts = 2usize;

    let cfg = DeepSeekMoeConfig {
        n_shared_experts: 0,
        first_k_dense_replace: 0,
        moe_layer_freq: 1,
        routed_scaling_factor: 1.0,
        scoring_func: ScoringFunc::Softmax,
        topk_method: TopkMethod::Greedy,
        norm_topk_prob: true,
        n_group: 1,
        topk_group: 1,
    };

    let router_weight =
        Tensor::from_f32(&[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], vec![num_experts, hidden])
            .unwrap();
    let experts: Vec<MoeExpert> = (0..num_experts)
        .map(|_| MoeExpert::new(hidden, hidden))
        .collect();
    let moe = DeepSeekMoeLayer::new(cfg, hidden, num_experts, 1, router_weight, None, experts, vec![])
        .unwrap();

    let attn_norm = NormLayer::RMS(
        RMSNorm::new(Tensor::from_f32(&[1.0; 4], vec![4]).unwrap(), 1e-5).unwrap(),
    );
    let ffn_norm = NormLayer::RMS(
        RMSNorm::new(Tensor::from_f32(&[1.0; 4], vec![4]).unwrap(), 1e-5).unwrap(),
    );
    let wq = Linear::new(Tensor::zeros(vec![4, 4], DType::F32), None).unwrap();
    let wk = Linear::new(Tensor::zeros(vec![4, 4], DType::F32), None).unwrap();
    let wv = Linear::new(Tensor::zeros(vec![4, 4], DType::F32), None).unwrap();
    let wo = Linear::new(Tensor::zeros(vec![4, 4], DType::F32), None).unwrap();
    let attn = Attention::new(wq, wk, wv, wo, 1, 1, 4);

    let layer = TransformerLayer {
        attn_norm,
        attn_layer: AttentionLayer::FullAttention(attn),
        post_attn_norm: None,
        ffn_norm,
        ffn_layer: FfnLayer::DeepSeekMoe(moe),
        post_ffn_norm: None,
        layer_idx: 0,
        use_parallel_residual: false,
        rope_freq_base_override: 0.0,
        plie_inp_gate: None,
        plie_proj: None,
        plie_post_norm: None,
        layer_output_scale: None,
    };

    let backend = crate::backend::cpu::CpuBackend::new();
    let mut k_cache = Tensor::zeros(vec![1, 8, 4], DType::F32);
    let mut v_cache = Tensor::zeros(vec![1, 8, 4], DType::F32);
    let x = Tensor::from_f32(&[1.0, 0.5, -0.5, 0.25], vec![4]).unwrap();

    let out = layer
        .forward(&x, &mut k_cache, &mut v_cache, 0, 10000.0, 1.0, &backend, None, None, false)
        .unwrap();

    assert_eq!(out.shape(), &[4]);
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --lib ffn_layer_deepseek_moe_variant_routes_through_forward -- --nocapture`
Expected: FAIL to compile — `FfnLayer::DeepSeekMoe` doesn't exist yet.

- [ ] **Step 3: Add the enum variant**

In `src/model/layers.rs:1184-1193`, current code:

```rust
pub enum FfnLayer {
    /// Standard gated feed-forward network (LLaMA, Mistral, etc.)
    Dense(FeedForward),
    /// Non-gated feed-forward network (GPT-2, BLOOM, GPT-NeoX, etc.)
    NoGate(NoGateFeedForward),
    /// Mixture of Experts
    Moe(super::moe::MoeLayer),
    /// No FFN (pure SSM layers like Mamba)
    Identity,
}
```

Add a new variant:

```rust
pub enum FfnLayer {
    /// Standard gated feed-forward network (LLaMA, Mistral, etc.)
    Dense(FeedForward),
    /// Non-gated feed-forward network (GPT-2, BLOOM, GPT-NeoX, etc.)
    NoGate(NoGateFeedForward),
    /// Mixture of Experts
    Moe(super::moe::MoeLayer),
    /// Mixture of Experts with DeepSeek-style gating (softmax/sigmoid
    /// scoring, optional expert-routing bias, routed_scaling_factor).
    /// Used by Hunyuan-v1-MoE and Hy3, not just DeepSeek.
    DeepSeekMoe(super::deepseek_moe::DeepSeekMoeLayer),
    /// No FFN (pure SSM layers like Mamba)
    Identity,
}
```

- [ ] **Step 4: Wire the 3 accessor methods**

In `src/model/layers.rs`, the `ffn()`, `moe()`, `no_gate_ffn()` methods each
have a `match` over `FfnLayer` variants. Update each to include the new
variant in the "not this kind" arm (i.e. it's not a `Dense`, not the generic
`Moe`, not `NoGate` — it's its own kind, so none of these three accessors
should return `Some` for it):

```rust
    pub fn ffn(&self) -> Option<&FeedForward> {
        match &self.ffn_layer {
            FfnLayer::Dense(ffn) => Some(ffn),
            FfnLayer::NoGate(_) | FfnLayer::Moe(_) | FfnLayer::DeepSeekMoe(_) | FfnLayer::Identity => {
                None
            }
        }
    }
```

```rust
    pub fn moe(&self) -> Option<&super::moe::MoeLayer> {
        match &self.ffn_layer {
            FfnLayer::Dense(_) | FfnLayer::NoGate(_) | FfnLayer::DeepSeekMoe(_) | FfnLayer::Identity => {
                None
            }
            FfnLayer::Moe(moe) => Some(moe),
        }
    }
```

```rust
    pub fn no_gate_ffn(&self) -> Option<&NoGateFeedForward> {
        match &self.ffn_layer {
            FfnLayer::Dense(_) | FfnLayer::Moe(_) | FfnLayer::DeepSeekMoe(_) | FfnLayer::Identity => {
                None
            }
            FfnLayer::NoGate(ffn) => Some(ffn),
        }
    }
```

(Add a 4th accessor `deepseek_moe()` for symmetry — not strictly required by
this task's test, but needed by later tasks/consumers that want to inspect
the MoE gating config directly, e.g. diagnostics tooling. Place it right
after `moe()`:)

```rust
    /// Get the DeepSeek-style MoE layer (Hunyuan-MoE, Hy3) if this is not a
    /// dense, generic-MoE, or NoGate FFN layer
    pub fn deepseek_moe(&self) -> Option<&super::deepseek_moe::DeepSeekMoeLayer> {
        match &self.ffn_layer {
            FfnLayer::Dense(_) | FfnLayer::Moe(_) | FfnLayer::NoGate(_) | FfnLayer::Identity => None,
            FfnLayer::DeepSeekMoe(moe) => Some(moe),
        }
    }
```

- [ ] **Step 5: Wire the 4 FFN-dispatch match sites**

There are two near-identical `match &self.ffn_layer { ... }` blocks inside
`forward` (around lines 1392 and 1443 — one for the parallel-residual
branch, one for sequential) and the same two again inside
`forward_turboquant` (around lines 1661 and 1710). Each currently ends with:

```rust
                FfnLayer::Moe(moe) => moe.forward(&norm_out, backend)?,
                FfnLayer::Identity => unreachable!(),
```

(or `&ffn_norm_out` instead of `&norm_out` in the sequential-residual
variant). In **all 4** match blocks, add a new arm right after the
`FfnLayer::Moe(...)` arm, using whichever local variable
(`norm_out`/`ffn_norm_out`) that specific match block already uses:

```rust
                FfnLayer::Moe(moe) => moe.forward(&norm_out, backend)?,
                FfnLayer::DeepSeekMoe(moe) => moe.forward(&norm_out, backend)?,
                FfnLayer::Identity => unreachable!(),
```

(For the two `ffn_norm_out`-based match blocks, use
`FfnLayer::DeepSeekMoe(moe) => moe.forward(&ffn_norm_out, backend)?,`
instead — match the variable the surrounding block already uses.)

- [ ] **Step 6: Run test to verify it passes**

Run: `cargo test --lib ffn_layer_deepseek_moe_variant_routes_through_forward -- --nocapture`
Expected: PASS

- [ ] **Step 7: Run the full layers.rs test suite to check for regressions**

Run: `cargo test --lib model::layers::`
Expected: all PASS.

- [ ] **Step 8: Commit**

```bash
git add src/model/layers.rs
git commit -m "$(cat <<'EOF'
LR: feat(model): FfnLayer::DeepSeekMoe variant for non-MLA MoE decoders

Wires the already-implemented, already-tested DeepSeekMoeLayer gating
(softmax/sigmoid scoring, optional expert-routing bias, shared experts,
routed_scaling_factor) into the generic TransformerLayer FFN dispatch
used by llama.rs's non-MLA decoder loop. Needed so Hunyuan-v1-MoE (and
later Hy3) can reuse this gating without going through DeepSeekModel's
MLA-only runner, and without duplicating the gating math in a third
MoE implementation.
EOF
)"
```

---

### Task 2: GGUF loader — `load_hunyuan_moe_layer`

**Files:**
- Modify: `src/model/loader.rs` (new function, plus dispatch inside the existing `if config.is_moe() { ... }` branch around line 993, plus new metadata parsing in `parse_config`, plus new imports)
- Test: `src/model/loader.rs`'s inline `mod tests` (using the existing `MockSource` pattern)

This is the first GGUF loader for `DeepSeekMoeLayer` anywhere in this
codebase — `DeepSeekMoeLayer` currently only gets constructed in hand-built
unit-test fixtures. `load_hunyuan_moe_layer` mirrors the structure of the
existing `load_moe_layer` (same file — builds the generic `moe::MoeLayer`
for Mixtral/Qwen/etc.) almost exactly: same batched-expert-tensor
extraction via the existing `extract_expert_tensor` helper, same tensor
naming convention (`ffn_gate_inp.weight`, `ffn_{gate,up,down}_exps.weight`,
`ffn_{gate,up,down}_shexp.weight`), but builds a `DeepSeekMoeLayer` instead.

- [ ] **Step 1: Add new GGUF metadata parsing for `DeepSeekMoeConfig` fields**

In `src/model/loader.rs`'s `parse_config` function, `config.num_experts`,
`config.num_experts_per_token`, and `config.expert_intermediate_size` are
**already read generically** for every architecture (search for
`get_u32(&format!("{}.expert_count", arch))` — this already populates the
right fields for `hunyuan-moe` with no changes needed, since GGUF metadata
keys are architecture-prefixed automatically).

What's missing is `config.deepseek_moe` (shared-expert count and
leading-dense-layer count aren't in the generic `ModelConfig` fields at
all). Find where the CLA block was added in Phase 1 (search for the comment
`// Hunyuan CLA: cross-layer KV sharing (v1 dense/MoE only).` — it's near
the end of `parse_config`, right after the Gemma-4 heterogeneous-attention
block). Add a new block right after it, still before the function's final
`Ok(config)`:

```rust
        // Hunyuan-v1-MoE: softmax-gated MoE with 1 shared + N routed
        // experts, no bias, no expert grouping. Reuses DeepSeekMoeLayer's
        // gating math (Task 2 of the Hunyuan-v1-MoE plan) rather than a
        // third MoE implementation.
        if matches!(architecture, Architecture::HunyuanMoe) {
            config.deepseek_moe = DeepSeekMoeConfig {
                n_shared_experts: get_u32(&format!("{}.expert_shared_count", arch)).unwrap_or(0)
                    as usize,
                first_k_dense_replace: get_u32(&format!("{}.leading_dense_block_count", arch))
                    .unwrap_or(0) as usize,
                moe_layer_freq: 1,
                routed_scaling_factor: 1.0,
                scoring_func: ScoringFunc::Softmax,
                topk_method: TopkMethod::Greedy,
                norm_topk_prob: true,
                n_group: 1,
                topk_group: 1,
            };
        }
```

Add `DeepSeekMoeConfig, ScoringFunc, TopkMethod` to the existing `use
super::config::{...}` import at the top of `src/model/loader.rs` (currently
`use super::config::{ActivationType, ModelConfig, RopeConfig,
RopeScalingType, RopeType, hunyuan_ntk_alpha_freq_base};` — add the three
new names to that list).

- [ ] **Step 2: Write the failing test for `load_hunyuan_moe_layer`**

Add to `src/model/loader.rs`'s test module, following the exact
`MockSource` construction pattern used by the existing
`test_load_full_attention_sets_qk_norm_after_rope_for_hunyuan` test (added
in Phase 1):

```rust
#[test]
fn test_load_hunyuan_moe_layer_builds_deepseek_moe_ffn() {
    let hidden = 8usize;
    let num_experts = 2usize;
    let expert_ffn_dim = 4usize;

    let mut tensors = HashMap::new();
    tensors.insert(
        "blk.0.ffn_gate_inp.weight".to_string(),
        Tensor::zeros(vec![hidden, num_experts], DType::F32),
    );
    tensors.insert(
        "blk.0.ffn_gate_exps.weight".to_string(),
        Tensor::zeros(vec![hidden, expert_ffn_dim, num_experts], DType::F32),
    );
    tensors.insert(
        "blk.0.ffn_up_exps.weight".to_string(),
        Tensor::zeros(vec![hidden, expert_ffn_dim, num_experts], DType::F32),
    );
    tensors.insert(
        "blk.0.ffn_down_exps.weight".to_string(),
        Tensor::zeros(vec![expert_ffn_dim, hidden, num_experts], DType::F32),
    );
    tensors.insert(
        "blk.0.ffn_gate_shexp.weight".to_string(),
        Tensor::zeros(vec![hidden, expert_ffn_dim], DType::F32),
    );
    tensors.insert(
        "blk.0.ffn_up_shexp.weight".to_string(),
        Tensor::zeros(vec![hidden, expert_ffn_dim], DType::F32),
    );
    tensors.insert(
        "blk.0.ffn_down_shexp.weight".to_string(),
        Tensor::zeros(vec![expert_ffn_dim, hidden], DType::F32),
    );

    let mut config = ModelConfig::default();
    config.hidden_size = hidden;
    config.num_experts = num_experts;
    config.num_experts_per_token = 1;
    config.expert_intermediate_size = expert_ffn_dim;
    config.deepseek_moe = DeepSeekMoeConfig {
        n_shared_experts: 1,
        first_k_dense_replace: 0,
        moe_layer_freq: 1,
        routed_scaling_factor: 1.0,
        scoring_func: ScoringFunc::Softmax,
        topk_method: TopkMethod::Greedy,
        norm_topk_prob: true,
        n_group: 1,
        topk_group: 1,
    };

    let source = MockSource {
        tensors,
        config,
        arch: Architecture::HunyuanMoe,
    };

    let ffn_layer = load_hunyuan_moe_layer(&source, 0).unwrap();
    match ffn_layer {
        FfnLayer::DeepSeekMoe(_) => {}
        other => panic!("expected FfnLayer::DeepSeekMoe, got {other:?}"),
    }
}
```

- [ ] **Step 3: Run test to verify it fails**

Run: `cargo test --lib test_load_hunyuan_moe_layer_builds_deepseek_moe_ffn -- --nocapture`
Expected: FAIL to compile — `load_hunyuan_moe_layer` doesn't exist yet.

- [ ] **Step 4: Implement `load_hunyuan_moe_layer`**

Add this function near the existing `load_moe_layer` in `src/model/loader.rs`
(same file, right after it):

```rust
/// Load a Hunyuan-v1-MoE FFN layer: softmax-gated MoE with 1 shared expert
/// + N routed experts, no expert-routing bias, no expert grouping. Reuses
/// `DeepSeekMoeLayer` for the gating math — this is the first GGUF loader
/// for that type; Hy3 (Phase 3) will reuse this function's structure with
/// different `DeepSeekMoeConfig` values (sigmoid scoring + bias).
fn load_hunyuan_moe_layer(source: &dyn ModelSource, layer_idx: usize) -> ModelResult<FfnLayer> {
    let prefix = format!("blk.{}", layer_idx);
    let config = source.config();
    let num_experts = config.num_experts;
    let hidden_dim = config.hidden_size;

    let router_weight = source.load_tensor(&format!("{}.ffn_gate_inp.weight", prefix))?;

    let gate_exps = source.load_tensor(&format!("{}.ffn_gate_exps.weight", prefix))?;
    let up_exps = source.load_tensor(&format!("{}.ffn_up_exps.weight", prefix))?;
    let down_exps = source.load_tensor(&format!("{}.ffn_down_exps.weight", prefix))?;

    let mut routed_experts = Vec::with_capacity(num_experts);
    for e in 0..num_experts {
        let mut gate_proj = extract_expert_tensor(&gate_exps, e)?;
        let mut up_proj = extract_expert_tensor(&up_exps, e)?;
        let mut down_proj = extract_expert_tensor(&down_exps, e)?;

        gate_proj.set_name(format!("blk.{}.ffn_gate.{}.weight", layer_idx, e));
        up_proj.set_name(format!("blk.{}.ffn_up.{}.weight", layer_idx, e));
        down_proj.set_name(format!("blk.{}.ffn_down.{}.weight", layer_idx, e));

        routed_experts.push(MoeExpert {
            gate_proj,
            up_proj,
            down_proj,
            use_gelu: config.uses_gelu,
        });
    }

    let mut shared_experts = Vec::new();
    if let (Some(mut gate_shexp), Some(mut up_shexp), Some(mut down_shexp)) = (
        source.try_load_tensor(&format!("{}.ffn_gate_shexp.weight", prefix)),
        source.try_load_tensor(&format!("{}.ffn_up_shexp.weight", prefix)),
        source.try_load_tensor(&format!("{}.ffn_down_shexp.weight", prefix)),
    ) {
        gate_shexp.set_name(format!("blk.{}.ffn_gate_shexp.0.weight", layer_idx));
        up_shexp.set_name(format!("blk.{}.ffn_up_shexp.0.weight", layer_idx));
        down_shexp.set_name(format!("blk.{}.ffn_down_shexp.0.weight", layer_idx));
        shared_experts.push(MoeExpert {
            gate_proj: gate_shexp,
            up_proj: up_shexp,
            down_proj: down_shexp,
            use_gelu: config.uses_gelu,
        });
    }

    let moe = DeepSeekMoeLayer::new(
        config.deepseek_moe.clone(),
        hidden_dim,
        num_experts,
        config.num_experts_per_token,
        router_weight,
        None, // Hunyuan-v1-MoE has no expert-routing bias (that's Hy3/NoauxTc)
        routed_experts,
        shared_experts,
    )?;

    Ok(FfnLayer::DeepSeekMoe(moe))
}
```

Add `DeepSeekMoeLayer` to the imports at the top of `src/model/loader.rs`:
`use super::deepseek_moe::DeepSeekMoeLayer;`

- [ ] **Step 5: Wire the dispatch**

Find the existing FFN-loading dispatch in `load_transformer_layer` (search
for `let ffn_layer = if config.is_moe() {` — currently `load_moe_layer(source,
layer_idx)?` is called unconditionally when `config.is_moe()` is true).
Change it to check architecture first:

```rust
    let ffn_layer = if config.is_moe() {
        if matches!(source.architecture(), Architecture::HunyuanMoe) {
            load_hunyuan_moe_layer(source, layer_idx)?
        } else {
            load_moe_layer(source, layer_idx)?
        }
    } else if is_mamba
```

- [ ] **Step 6: Run test to verify it passes**

Run: `cargo test --lib test_load_hunyuan_moe_layer_builds_deepseek_moe_ffn -- --nocapture`
Expected: PASS

- [ ] **Step 7: Run the full workspace test suite to check for regressions**

Run: `cargo test --lib`
Expected: all PASS, no regressions (Mixtral/Qwen2Moe/Qwen3Moe/etc. still go
through `load_moe_layer` unchanged since the new branch only triggers for
`Architecture::HunyuanMoe`).

- [ ] **Step 8: Commit**

```bash
git add src/model/loader.rs
git commit -m "$(cat <<'EOF'
LR: feat(gguf): Hunyuan-v1-MoE FFN loading via DeepSeekMoeLayer

First GGUF loader for DeepSeekMoeLayer in this codebase (previously
only constructed in unit-test fixtures). Mirrors load_moe_layer's
batched-expert-tensor extraction but builds a DeepSeekMoeLayer
(softmax gating, 1 shared + N routed experts, no bias) instead of the
generic moe::MoeLayer, dispatched only for Architecture::HunyuanMoe.
EOF
)"
```

---

### Task 3: SafeTensors tensor naming — `map_hunyuan_moe_expert`

**Files:**
- Modify: `src/safetensors/names.rs` (new function, plus the dispatch condition in `from_tensor_names`)
- Test: `src/safetensors/names.rs`'s inline test module

Hunyuan's HF names for the MoE router and shared expert differ from
DeepSeek's (`mlp.gate.wg.weight` vs DeepSeek's `mlp.gate.weight`;
`mlp.shared_mlp.{gate,up,down}_proj.weight` vs DeepSeek's
`mlp.shared_experts.{gate,up,down}_proj.weight`), so the existing
`map_deepseek_expert` function's arms for those two don't match. The
**routed-expert** naming (`mlp.experts.{E}.{gate,up,down}_proj.weight`) is
byte-identical between the two families, so this task reuses that shape
directly rather than duplicating it.

Internal target names are chosen to match the GGUF convention already used
by `load_hunyuan_moe_layer` (Task 2) and by the generic `load_moe_layer`
(`ffn_gate_inp.weight`, `ffn_{gate,up,down}_shexp.weight`) — deliberately
**not** DeepSeek's differently-named internal convention
(`ffn_gate.weight`/`ffn_shared_gate.weight`), so both loading paths agree on
one tensor-naming scheme for this layer type.

- [ ] **Step 1: Write the failing test**

Add to `src/safetensors/names.rs`'s test module:

```rust
#[test]
fn maps_hunyuan_moe_router_shared_and_routed_experts() {
    let names = vec![
        "model.layers.0.mlp.gate.wg.weight",
        "model.layers.0.mlp.shared_mlp.gate_proj.weight",
        "model.layers.0.mlp.shared_mlp.up_proj.weight",
        "model.layers.0.mlp.shared_mlp.down_proj.weight",
        "model.layers.0.mlp.experts.0.gate_proj.weight",
        "model.layers.0.mlp.experts.0.up_proj.weight",
        "model.layers.0.mlp.experts.0.down_proj.weight",
    ];
    let m = make_mapper(&names, Architecture::HunyuanMoe);
    assert_eq!(
        m.to_internal("model.layers.0.mlp.gate.wg.weight"),
        Some("blk.0.ffn_gate_inp.weight")
    );
    assert_eq!(
        m.to_internal("model.layers.0.mlp.shared_mlp.gate_proj.weight"),
        Some("blk.0.ffn_gate_shexp.weight")
    );
    assert_eq!(
        m.to_internal("model.layers.0.mlp.shared_mlp.up_proj.weight"),
        Some("blk.0.ffn_up_shexp.weight")
    );
    assert_eq!(
        m.to_internal("model.layers.0.mlp.shared_mlp.down_proj.weight"),
        Some("blk.0.ffn_down_shexp.weight")
    );
    assert_eq!(
        m.to_internal("model.layers.0.mlp.experts.0.gate_proj.weight"),
        Some("blk.0.ffn_gate_exps.weight")
    );
    assert_eq!(
        m.to_internal("model.layers.0.mlp.experts.0.up_proj.weight"),
        Some("blk.0.ffn_up_exps.weight")
    );
    assert_eq!(
        m.to_internal("model.layers.0.mlp.experts.0.down_proj.weight"),
        Some("blk.0.ffn_down_exps.weight")
    );
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --lib maps_hunyuan_moe_router_shared_and_routed_experts -- --nocapture`
Expected: FAIL — mapper returns `None` for all of these (Hunyuan-MoE isn't
routed through the DeepSeek-expert path at all yet, and no Hunyuan-MoE-
specific arms exist).

- [ ] **Step 3: Add `map_hunyuan_moe_expert`**

Add this function to `src/safetensors/names.rs`, right after the existing
`map_deepseek_expert` function (same `impl TensorNameMapper` block):

```rust
    /// Handle Hunyuan-v1-MoE (and Hy3) tensor naming. Routed-expert naming
    /// is identical to DeepSeek's (`mlp.experts.{E}.*`), but the router and
    /// shared-expert names differ, and internal target names follow the
    /// GGUF/generic-MoE convention (`ffn_gate_inp`/`ffn_*_shexp`) rather
    /// than DeepSeek's own differently-named internal convention
    /// (`ffn_gate`/`ffn_shared_*`), so both loaders agree on one scheme.
    pub fn map_hunyuan_moe_expert(hf_name: &str) -> Option<String> {
        let normalized = hf_name
            .strip_prefix("language_model.model.")
            .or_else(|| hf_name.strip_prefix("model."))
            .unwrap_or(hf_name);

        let rest = normalized.strip_prefix("layers.")?;
        let dot_pos = rest.find('.')?;
        let layer_num: usize = rest[..dot_pos].parse().ok()?;
        let suffix = &rest[dot_pos + 1..];

        if let Some(expert_suffix) = suffix.strip_prefix("mlp.experts.") {
            let dot_pos = expert_suffix.find('.')?;
            let _expert_num: usize = expert_suffix[..dot_pos].parse().ok()?;
            let proj_name = &expert_suffix[dot_pos + 1..];
            let internal_suffix = match proj_name {
                "gate_proj.weight" => "ffn_gate_exps.weight",
                "up_proj.weight" => "ffn_up_exps.weight",
                "down_proj.weight" => "ffn_down_exps.weight",
                _ => return None,
            };
            return Some(format!("blk.{}.{}", layer_num, internal_suffix));
        }

        match suffix {
            "mlp.gate.wg.weight" => Some(format!("blk.{}.ffn_gate_inp.weight", layer_num)),
            "mlp.shared_mlp.gate_proj.weight" => {
                Some(format!("blk.{}.ffn_gate_shexp.weight", layer_num))
            }
            "mlp.shared_mlp.up_proj.weight" => {
                Some(format!("blk.{}.ffn_up_shexp.weight", layer_num))
            }
            "mlp.shared_mlp.down_proj.weight" => {
                Some(format!("blk.{}.ffn_down_shexp.weight", layer_num))
            }
            _ => None,
        }
    }
```

- [ ] **Step 4: Wire the dispatch condition**

In `from_tensor_names` (top of `impl TensorNameMapper`), find:

```rust
        let is_gemma = architecture.is_gemma();
        // MLA family (DeepSeek V2/V3 + Kimi K2) all share the same MLA tensor
        // naming, expert batching, and shared-expert layout.
        let is_deepseek = architecture.uses_mla();

        for hf_name in hf_names {
            // Try DeepSeek-specific patterns first (V2/V3 only)
            if is_deepseek && let Some(internal) = Self::map_deepseek_expert(hf_name) {
```

Add a Hunyuan-MoE branch as a sibling check (not nested inside the
`is_deepseek` branch — Hunyuan-MoE doesn't use MLA, so `is_deepseek` is
`false` for it):

```rust
        let is_gemma = architecture.is_gemma();
        // MLA family (DeepSeek V2/V3 + Kimi K2) all share the same MLA tensor
        // naming, expert batching, and shared-expert layout.
        let is_deepseek = architecture.uses_mla();
        // Hunyuan-v1-MoE (and Hy3) reuse DeepSeek's routed-expert batching
        // shape but have their own router/shared-expert naming.
        let is_hunyuan_moe = matches!(architecture, Architecture::HunyuanMoe);

        for hf_name in hf_names {
            // Try DeepSeek-specific patterns first (V2/V3 only)
            if is_deepseek && let Some(internal) = Self::map_deepseek_expert(hf_name) {
                hf_to_internal.insert(hf_name.clone(), internal.clone());
                if !is_batched_expert_internal(&internal) {
                    internal_to_hf.insert(internal, hf_name.clone());
                }
                continue;
            }

            if is_hunyuan_moe && let Some(internal) = Self::map_hunyuan_moe_expert(hf_name) {
                hf_to_internal.insert(hf_name.clone(), internal.clone());
                if !is_batched_expert_internal(&internal) {
                    internal_to_hf.insert(internal, hf_name.clone());
                }
                continue;
            }
```

(The rest of the loop — the standard `map_hf_to_internal` fallback — stays
unchanged below this. Note: this must go before the loop's final `if let
Some(internal) = Self::map_hf_to_internal(hf_name, is_gemma) { ... }` call,
as a new `if` block between the existing DeepSeek check and it — read the
existing loop body to place it correctly relative to the closing brace of
the `is_deepseek` block.)

- [ ] **Step 5: Run test to verify it passes**

Run: `cargo test --lib maps_hunyuan_moe_router_shared_and_routed_experts -- --nocapture`
Expected: PASS

- [ ] **Step 6: Run the full names.rs test suite to check for regressions**

Run: `cargo test --lib safetensors::names::`
Expected: all PASS (existing DeepSeek/Kimi expert-mapping tests unaffected —
`is_hunyuan_moe` is `false` for those architectures).

- [ ] **Step 7: Commit**

```bash
git add src/safetensors/names.rs
git commit -m "$(cat <<'EOF'
LR: feat(safetensors): Hunyuan-v1-MoE tensor naming (router/shared/routed)

Routed-expert naming reuses DeepSeek's mlp.experts.{E}.* shape as-is;
router (mlp.gate.wg) and shared-expert (mlp.shared_mlp.*) naming differ
from DeepSeek's and map to the GGUF/generic-MoE internal convention
(ffn_gate_inp/ffn_*_shexp) rather than DeepSeek's own, so both loading
paths agree on one tensor-naming scheme for this layer type.
EOF
)"
```

---

### Task 4: SafeTensors config — Hunyuan-MoE `model_type` + MoE wiring

**Files:**
- Modify: `src/model/hf_config.rs` (new fields, new architecture arm, new MoE-wiring block, new custom deserializer)
- Test: `src/model/hf_config.rs`'s inline test module

Hunyuan-A13B-Instruct's `config.json` uses several field names/shapes that
don't match DeepSeek's: `num_experts` (scalar, new field — DeepSeek's
analogous field is `n_routed_experts`), `moe_topk` (a per-layer array of
uniform values, e.g. `[8, 8, ..., 8]` — new field), `num_shared_expert`
(per-layer array of uniform values, e.g. `[1, 1, ..., 1]` — new field),
`moe_layer_num_skipped` (scalar — DeepSeek's analogous field is
`first_k_dense_replace`, different name). One field genuinely collides:
`moe_intermediate_size` is the **same JSON key name** DeepSeek already uses
(as a plain scalar `Option<usize>`), but Hunyuan's real config stores it as
a **per-layer array** (e.g. `[3072, 3072, ...]`). This task makes that one
existing field accept either shape via a custom deserializer, without
changing its Rust-side type (`Option<usize>`) or touching any existing
DeepSeek call site.

- [ ] **Step 1: Write the failing config fixture test**

Add to `src/model/hf_config.rs`'s test module, near
`HUNYUAN_7B_DENSE_CONFIG` (from Phase 1):

```rust
/// Trimmed real tencent/Hunyuan-A13B-Instruct config.json. Uniform
/// per-layer arrays (moe_topk, num_shared_expert, moe_intermediate_size)
/// collapse to their single repeated value in the real file.
const HUNYUAN_A13B_MOE_CONFIG: &str = r#"{
    "architectures": ["HunYuanMoEV1ForCausalLM"],
    "model_type": "hunyuan_v1_moe",
    "hidden_size": 4096,
    "intermediate_size": 3072,
    "num_hidden_layers": 32,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "max_position_embeddings": 32768,
    "rms_norm_eps": 1e-05,
    "rope_theta": 10000.0,
    "vocab_size": 128167,
    "tie_word_embeddings": true,
    "use_qk_norm": true,
    "use_cla": false,
    "cla_share_factor": 2,
    "num_experts": 64,
    "moe_topk": [8, 8, 8, 8],
    "num_shared_expert": [1, 1, 1, 1],
    "moe_intermediate_size": [3072, 3072, 3072, 3072],
    "moe_layer_num_skipped": 0,
    "norm_topk_prob": true,
    "routed_scaling_factor": 1.0,
    "rope_scaling": {
        "type": "dynamic",
        "alpha": 1000.0,
        "beta_fast": 32,
        "beta_slow": 1,
        "factor": 1.0,
        "mscale": 1.0,
        "mscale_all_dim": 1.0
    }
}"#;

#[test]
fn hunyuan_a13b_moe_detects_architecture_and_config() {
    let config = HfConfig::from_json(HUNYUAN_A13B_MOE_CONFIG).unwrap();
    assert_eq!(config.architecture(), Architecture::HunyuanMoe);

    let model_config = config.to_model_config().unwrap();
    assert_eq!(model_config.num_experts, 64);
    assert_eq!(model_config.num_experts_per_token, 8);
    assert_eq!(model_config.expert_intermediate_size, 3072);
    assert_eq!(model_config.deepseek_moe.n_shared_experts, 1);
    assert_eq!(model_config.deepseek_moe.first_k_dense_replace, 0);
    assert_eq!(model_config.deepseek_moe.scoring_func, ScoringFunc::Softmax);
    assert_eq!(model_config.deepseek_moe.topk_method, TopkMethod::Greedy);
    assert!(model_config.deepseek_moe.norm_topk_prob);
    assert_eq!(model_config.deepseek_moe.routed_scaling_factor, 1.0);
    assert_eq!(model_config.deepseek_moe.n_group, 1);
    assert_eq!(model_config.deepseek_moe.topk_group, 1);

    // CLA still inactive (use_cla: false), same as the Phase 1 fix.
    assert!(model_config.kv_source_layer.is_none());
}

#[test]
fn hunyuan_moe_intermediate_size_accepts_scalar_or_array() {
    let array_json = r#"{"model_type": "hunyuan_v1_moe", "moe_intermediate_size": [512, 512]}"#;
    let config = HfConfig::from_json(array_json).unwrap();
    assert_eq!(config.moe_intermediate_size, Some(512));

    let scalar_json = r#"{"model_type": "deepseek_v2", "moe_intermediate_size": 1408}"#;
    let config = HfConfig::from_json(scalar_json).unwrap();
    assert_eq!(config.moe_intermediate_size, Some(1408));
}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --lib hunyuan_a13b_moe -- --nocapture`
Run: `cargo test --lib hunyuan_moe_intermediate_size -- --nocapture`
Expected: both FAIL — `Architecture::HunyuanMoe` not detected (currently
`Unknown`), `moe_topk`/`num_shared_expert`/`num_experts`/
`moe_layer_num_skipped` fields don't exist yet (compile error), and the
existing `moe_intermediate_size: Option<usize>` field will fail to
deserialize (or error) against a JSON array value.

- [ ] **Step 3: Add the custom scalar-or-array deserializer**

Add this free function near the top of `src/model/hf_config.rs` (outside
any `impl` block, alongside other free helper functions if any exist, or
just above the `HfConfig` struct definition):

```rust
/// Some Hunyuan config.json fields (e.g. `moe_intermediate_size`) are
/// stored as a per-layer array of uniform values instead of DeepSeek's
/// plain scalar for the same field name. Accept either shape and collapse
/// an array to its first element (Hunyuan's real configs are uniform
/// across layers for these fields).
fn deserialize_scalar_or_first_of_array<'de, D>(
    deserializer: D,
) -> Result<Option<usize>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(serde::Deserialize)]
    #[serde(untagged)]
    enum ScalarOrArray {
        Scalar(usize),
        Array(Vec<usize>),
    }

    Ok(Option::<ScalarOrArray>::deserialize(deserializer)?.map(|v| match v {
        ScalarOrArray::Scalar(n) => n,
        ScalarOrArray::Array(arr) => arr.first().copied().unwrap_or(0),
    }))
}
```

- [ ] **Step 4: Make `moe_intermediate_size` use it, add the new Hunyuan-MoE fields**

Find the existing field in `HfConfig`:

```rust
    /// Per-expert FFN intermediate dimension (DeepSeek V2-Lite: 1408, Kimi K2: 2048).
    #[serde(default)]
    pub moe_intermediate_size: Option<usize>,
```

Change to:

```rust
    /// Per-expert FFN intermediate dimension (DeepSeek V2-Lite: 1408, Kimi K2: 2048).
    /// Hunyuan stores this as a per-layer array of a uniform value instead
    /// of a scalar — accept either shape.
    #[serde(default, deserialize_with = "deserialize_scalar_or_first_of_array")]
    pub moe_intermediate_size: Option<usize>,
```

Add new fields to `HfConfig` (anywhere among the other MoE fields, e.g.
right after `topk_group`):

```rust
    /// Hunyuan-v1-MoE: total number of routed experts (plain scalar, unlike
    /// DeepSeek's `n_routed_experts`).
    #[serde(default)]
    pub num_experts: Option<usize>,
    /// Hunyuan-v1-MoE: top-k routed experts per token, per-layer array of a
    /// uniform value in real configs.
    #[serde(default)]
    pub moe_topk: Option<Vec<usize>>,
    /// Hunyuan-v1-MoE: number of shared experts, per-layer array of a
    /// uniform value in real configs.
    #[serde(default)]
    pub num_shared_expert: Option<Vec<usize>>,
    /// Hunyuan-v1-MoE: number of leading dense layers before MoE starts
    /// (DeepSeek's analogous field is `first_k_dense_replace`).
    #[serde(default)]
    pub moe_layer_num_skipped: Option<usize>,
```

- [ ] **Step 5: Add the `hunyuan_v1_moe` architecture arm**

In `architecture()`, add before the trailing `_ => Architecture::Unknown`:

```rust
            Some("hunyuan_v1_moe") => Architecture::HunyuanMoe,
```

- [ ] **Step 6: Add the Hunyuan-MoE wiring block in `to_model_config`**

Find the existing DeepSeek MoE-wiring block (search for `// DeepSeek V2/V3
/ Kimi K2 — wire MLA dims and DeepSeek-style MoE.` — it's gated on `if
architecture.uses_mla()`). Add a new, parallel block right after that whole
`if` block closes, still before `Ok(config)`:

```rust
        // Hunyuan-v1-MoE: softmax-gated MoE, no bias, no expert grouping.
        // Field names/shapes differ from DeepSeek's (see HfConfig field
        // docs) even though the underlying DeepSeekMoeConfig shape is the
        // same gating math.
        if matches!(architecture, Architecture::HunyuanMoe)
            && let Some(num_experts) = self.num_experts
            && num_experts > 0
        {
            config.num_experts = num_experts;
            config.num_experts_per_token = self
                .moe_topk
                .as_ref()
                .and_then(|v| v.first().copied())
                .unwrap_or(config.num_experts_per_token);
            if let Some(expert_intermediate) = self.moe_intermediate_size {
                config.expert_intermediate_size = expert_intermediate;
            }

            config.deepseek_moe = DeepSeekMoeConfig {
                n_shared_experts: self
                    .num_shared_expert
                    .as_ref()
                    .and_then(|v| v.first().copied())
                    .unwrap_or(0),
                first_k_dense_replace: self.moe_layer_num_skipped.unwrap_or(0),
                moe_layer_freq: 1,
                routed_scaling_factor: self.routed_scaling_factor.unwrap_or(1.0),
                scoring_func: ScoringFunc::Softmax,
                topk_method: TopkMethod::Greedy,
                norm_topk_prob: self.norm_topk_prob.unwrap_or(true),
                n_group: 1,
                topk_group: 1,
            };
        }
```

- [ ] **Step 7: Run tests to verify they pass**

Run: `cargo test --lib hunyuan_a13b_moe -- --nocapture`
Run: `cargo test --lib hunyuan_moe_intermediate_size -- --nocapture`
Expected: both PASS

- [ ] **Step 8: Run the full hf_config.rs test suite to check for regressions**

Run: `cargo test --lib model::hf_config::`
Expected: all PASS — in particular, re-run the existing DeepSeek V2-Lite
fixture test to confirm the `deserialize_with` change to
`moe_intermediate_size` didn't break scalar parsing for DeepSeek's own
config shape (already covered by
`hunyuan_moe_intermediate_size_accepts_scalar_or_array`'s second assertion,
but double-check the pre-existing DeepSeek fixture test file-wide too).

- [ ] **Step 9: Run the full workspace test suite**

Run: `cargo test --lib`
Expected: all PASS, no regressions.

- [ ] **Step 10: Commit**

```bash
git add src/model/hf_config.rs
git commit -m "$(cat <<'EOF'
LR: feat(model): hunyuan_v1_moe HF config detection + MoE wiring

Hunyuan-A13B-Instruct's config.json uses different field names/shapes
than DeepSeek's for several MoE parameters (num_experts vs
n_routed_experts, moe_topk/num_shared_expert/moe_intermediate_size as
per-layer arrays instead of scalars, moe_layer_num_skipped vs
first_k_dense_replace). Adds those fields plus a custom deserializer
so the pre-existing moe_intermediate_size field accepts either shape
without touching DeepSeek's existing scalar usage.
EOF
)"
```

---

### Task 5: Full workspace check

**Files:** none (verification only)

- [ ] **Step 1: Run the full test suite**

Run: `cargo test --lib`
Expected: all PASS, no regressions in any other architecture's tests.

- [ ] **Step 2: Run clippy on the touched files**

Run: `cargo clippy --lib --tests 2>&1 | grep -A5 "model/layers.rs\|model/loader.rs\|model/hf_config.rs\|safetensors/names.rs"`
Expected: no new warnings attributable to this plan's changes. (Per Phase
1's precedent, this repo has pre-existing unrelated clippy debt in other
files under `-D warnings` — that's out of scope here too; only check for
NEW warnings in the 4 files this plan touches.)

- [ ] **Step 3: Commit if anything needed fixing**

```bash
git add -A
git commit -m "LR: fix(model): clippy fixes for Hunyuan-v1-MoE support

Co-Authored-By: Claude Sonnet 5 <noreply@anthropic.com>"
```

(Skip this commit if Step 2 was already clean.)

---

### Task 6: Runtime verification against real Hunyuan-A13B-Instruct weights

**Files:** none (manual verification, not code)

- [ ] **Step 1: Check host capacity**

Hunyuan-A13B-Instruct is 80B params total (13B active). A Q4_K_M GGUF is
roughly 50GB (per `bartowski/tencent_Hunyuan-A13B-Instruct-GGUF`); bf16
SafeTensors would be roughly 160GB. Check available disk and RAM before
downloading:

```bash
df -h /tmp
free -h
```

If the host can't hold the Q4_K_M GGUF (50GB) with room to spare, fall back
to **config-parse-only verification** using the trimmed
`tencent/Tencent-Hunyuan-Large` config (389B/52B-active, same v1-MoE shape)
as a fixture test instead of a real download — same fallback pattern used
for Kimi K2.5 full-scale in this project's CAI-17 work. Note in the PR
description which verification tier was actually reached.

- [ ] **Step 2: If capacity allows — download and verify GGUF**

```bash
mkdir -p /tmp/hunyuan-a13b-gguf
./target/release/llama-rs download bartowski/tencent_Hunyuan-A13B-Instruct-GGUF \
  -f "tencent_Hunyuan-A13B-Instruct-Q4_K_M.gguf" -o /tmp/hunyuan-a13b-gguf
```

Then confirm the architecture and MoE metadata are read correctly:

```bash
./target/release/llama-rs-inspect /tmp/hunyuan-a13b-gguf/*/*.gguf 2>&1 | grep -i "architecture\|expert"
```

Then run generation and confirm coherent output (same bar as Phase 1):

```bash
echo -e "What is the capital of France? Answer in one short sentence.\n/exit" \
  | timeout 400 ./target/release/llama-rs chat /tmp/hunyuan-a13b-gguf/*/*.gguf -n 60 -t 0.0
```

Expected: coherent answer mentioning "Paris".

- [ ] **Step 3: Clean up the downloaded model**

```bash
rm -rf /tmp/hunyuan-a13b-gguf
```

(Keep disk usage down — same practice as Phase 1.)

- [ ] **Step 4: Record the verification result**

Note the result (which tier was reached, model, prompt, output, pass/fail)
before considering this plan complete, per this project's
verification-before-completion convention.

---

## Self-Review Notes

- **Spec coverage:** Task 1 covers spec §2.1's `FfnLayer::DeepSeekMoe`
  requirement. Task 2 covers the GGUF half of §2.1 and all of §2.3's GGUF
  tensor naming (`blk.N.ffn_gate_inp.weight` etc. — these already match the
  generic `load_moe_layer` convention, confirmed no new naming needed
  beyond what Task 2's loader already uses). Task 3 covers §2.3's SafeTensors
  tensor naming. Task 4 covers the SafeTensors/HF-config half of §2.1 and
  the "Config fixture" bullet of §2.4. §2.2 ("CLA carries over unchanged")
  needed no task — confirmed by inspection that Phase 1's CLA/QK-norm/
  NTK-alpha wiring in `load_full_attention`/`parse_config`/`to_model_config`
  is architecture-gated on `HunyuanDense | HunyuanMoe` already, so it
  automatically applies to Hunyuan-MoE with no changes. Task 6 covers
  §2.4's runtime verification bullet.
- **Placeholder scan:** no TBD/TODO; every code step has literal code.
- **Type consistency:** `FfnLayer::DeepSeekMoe(DeepSeekMoeLayer)` used
  identically across Tasks 1, 2, and their tests. `load_hunyuan_moe_layer`
  signature (`&dyn ModelSource, usize -> ModelResult<FfnLayer>`) matches the
  existing `load_moe_layer`'s signature exactly, used consistently in Task 2
  and its test. `map_hunyuan_moe_expert(hf_name: &str) -> Option<String>`
  matches `map_deepseek_expert`'s signature, used consistently in Task 3.
