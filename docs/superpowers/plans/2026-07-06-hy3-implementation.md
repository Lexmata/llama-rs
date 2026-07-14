# Hy3 Implementation Plan (Phase 3 of 3)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make `Architecture::Hy3` (`hy_v3` / GGUF arch string TBD, e.g.
`tencent/Hy3`, 295B total/21B active) load and parse correctly from
SafeTensors (GGUF has no public release yet), reusing nearly all of Phase
1/2's machinery.

**Architecture:** Hy3 needs almost no new attention-side code — it uses the
same GQA + pre-RoPE QK-norm ordering already generic in this codebase
(confirmed against the real `transformers` reference implementation; see
the revised Phase 3 section of `docs/superpowers/specs/2026-07-06-hunyuan-
support-design.md`), no CLA, and plain RoPE (parsed from a differently-
shaped nested `rope_parameters` config field). The only real new work is:
(1) generalizing Phase 2's `load_hunyuan_moe_layer`/`DeepSeekMoeConfig`
wiring to also carry an optional expert-routing bias tensor (Hy3 uses
`NoauxTc` + `Sigmoid`, Hunyuan-v1-MoE uses `Greedy` + `Softmax` + no bias —
same `DeepSeekMoeLayer`, different config), (2) a handful of new/aliased
`HfConfig` fields for Hy3's differently-named config.json keys, and (3) two
new SafeTensors tensor-name arms (Hy3's router/bias naming differs from
Hunyuan-v1-MoE's; routed/shared-expert naming is identical and already
handled). MTP is explicitly out of scope (see spec revision — the real
reference implementation never loads it for inference).

**Tech Stack:** Rust. No new dependencies.

**This is Phase 3 of 3** (final phase — see
`docs/superpowers/specs/2026-07-06-hunyuan-support-design.md`). Branched
from `feature/LR-hunyuan-moe` (Phase 2, itself unmerged and stacked on
Phase 1's `feature/LR-hunyuan-dense`), since this depends on Phase 2's
`FfnLayer::DeepSeekMoe`/`load_hunyuan_moe_layer`/`map_hunyuan_moe_expert`.

---

## File Structure

| File | Change |
|---|---|
| `src/model/architecture.rs` | New `Architecture::Hy3` variant; GGUF string mapping (provisional); add to `uses_qk_norm()`. |
| `src/model/loader.rs` | Generalize `load_hunyuan_moe_layer` to also try-load an optional `ffn_expert_bias` tensor (architecture-agnostic — `DeepSeekMoeLayer::new`'s own `NoauxTc` validation already enforces it's required only when the config says so); broaden its dispatch to include `Architecture::Hy3`; new GGUF metadata parsing for Hy3's `DeepSeekMoeConfig` shape in `parse_config`. |
| `src/model/hf_config.rs` | Two new boolean fields (`moe_router_use_sigmoid`, `moe_router_enable_expert_bias`); three field aliases for Hy3's renamed-but-equivalent DeepSeek-shaped fields; flat `rope_parameters.rope_theta` handling (Hy3's shape differs from Gemma-4's existing nested sliding/full split); new `hy_v3` architecture arm; new Hy3 MoE-wiring block. |
| `src/safetensors/names.rs` | Two new arms in `map_hunyuan_moe_expert` (router, expert bias); broaden its dispatch flag to include `Architecture::Hy3`. |

No new files — this phase is entirely incremental on Phase 1/2's existing
files.

---

### Task 1: `Architecture::Hy3` registration

**Files:**
- Modify: `src/model/architecture.rs` (enum, `from_gguf_str`, `as_str`, `uses_qk_norm`)
- Test: `src/model/architecture.rs`'s inline test module

- [ ] **Step 1: Write the failing test**

Add to `src/model/architecture.rs`'s test module (near the existing
`hunyuan_variants_use_qk_norm` test from Phase 1):

```rust
#[test]
fn hy3_uses_qk_norm_and_round_trips_gguf_string() {
    assert!(Architecture::Hy3.uses_qk_norm());
    assert_eq!(Architecture::from_gguf_str("hy3"), Architecture::Hy3);
    assert_eq!(Architecture::Hy3.as_str(), "hy3");
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --lib hy3_uses_qk_norm_and_round_trips_gguf_string -- --nocapture`
Expected: FAIL to compile — `Architecture::Hy3` doesn't exist yet.

- [ ] **Step 3: Add the enum variant**

In `src/model/architecture.rs`, find `HunyuanMoe,` / `HunyuanDense,` in the
enum body (around line 136-137) and add a new variant right after:

```rust
    HunyuanMoe,
    HunyuanDense,
    /// Tencent Hy3 (Hunyuan 3): 295B/21B-active MoE, no public GGUF yet —
    /// the "hy3" arch string below is provisional pending one existing.
    Hy3,
```

- [ ] **Step 4: Wire `from_gguf_str` and `as_str`**

Find `"hunyuan-moe" => Self::HunyuanMoe,` / `"hunyuan-dense" =>
Self::HunyuanDense,` (around line 280-281) and add:

```rust
            "hunyuan-moe" => Self::HunyuanMoe,
            "hunyuan-dense" => Self::HunyuanDense,
            "hy3" => Self::Hy3,
```

Find `Self::HunyuanMoe => "hunyuan-moe",` / `Self::HunyuanDense =>
"hunyuan-dense",` (around line 421-422) and add:

```rust
            Self::HunyuanMoe => "hunyuan-moe",
            Self::HunyuanDense => "hunyuan-dense",
            Self::Hy3 => "hy3",
```

- [ ] **Step 5: Add `Hy3` to `uses_qk_norm()`**

Find the `uses_qk_norm` match (already includes `Self::HunyuanDense |
Self::HunyuanMoe` from Phase 1) and add `Self::Hy3`:

```rust
    pub fn uses_qk_norm(&self) -> bool {
        matches!(
            self,
            Self::Qwen3
                | Self::Qwen35
                | Self::Qwen35Moe
                | Self::Qwen3Moe
                | Self::Qwen3Next
                | Self::Gemma2
                | Self::Gemma3
                | Self::Gemma3N
                | Self::Gemma4
                | Self::Cohere2
                | Self::Olmo2
                | Self::HunyuanDense
                | Self::HunyuanMoe
                | Self::Hy3
        )
    }
```

Do **NOT** add `Hy3` anywhere that gates `qk_norm_after_rope` or CLA or
NTK-alpha (those live in `loader.rs`/`hf_config.rs` and are already
correctly scoped to `HunyuanDense | HunyuanMoe` only — Hy3 must not be added
to those, since it uses plain pre-RoPE QK-norm, no CLA, and plain RoPE, per
the revised design).

- [ ] **Step 6: Run test to verify it passes**

Run: `cargo test --lib hy3_uses_qk_norm_and_round_trips_gguf_string -- --nocapture`
Expected: PASS

- [ ] **Step 7: Run the full architecture.rs test suite and full workspace suite**

Run: `cargo test --lib model::architecture::`
Run: `cargo test --lib`
Expected: all PASS, no regressions (376 or more, matching the current count
plus 1).

- [ ] **Step 8: Also confirm the GPU backends still compile**

Adding a new `Architecture` variant (unlike the `FfnLayer` variant added in
Phase 2) should NOT require any GPU backend changes, since nothing matches
exhaustively on `Architecture` the way `FfnLayer` was matched. Confirm this
assumption:

```bash
cargo check --no-default-features --features cpu,huggingface,vulkan --lib
cargo check --no-default-features --features cpu,huggingface,cuda --lib
```

Expected: both clean (0 errors). If either fails with a new
`Architecture::Hy3` non-exhaustiveness error, treat it the same way Phase
2's final review handled the `FfnLayer` case — find every match site and
add an appropriate arm — and report this back as a concern rather than
proceeding silently.

- [ ] **Step 9: Commit**

```bash
git add src/model/architecture.rs
git commit -m "$(cat <<'EOF'
LR: feat(model): Architecture::Hy3 registration

Adds the Hy3 (Hunyuan 3) architecture variant: GGUF string "hy3"
(provisional — no public GGUF exists yet to confirm against) and
uses_qk_norm() support. Deliberately NOT added to the qk_norm_after_rope/
CLA/NTK-alpha gates in loader.rs/hf_config.rs — Hy3 uses plain pre-RoPE
QK-norm, no CLA, and plain RoPE, confirmed against the real reference
implementation (see the revised Phase 3 design doc).
EOF
)"
```

---

### Task 2: GGUF loader — generalize `load_hunyuan_moe_layer` for optional expert-routing bias

**Files:**
- Modify: `src/model/loader.rs` (`load_hunyuan_moe_layer`, its dispatch site, `parse_config`)
- Test: `src/model/loader.rs`'s inline `mod tests`

Hy3's MoE gating (`Sigmoid` + `NoauxTc`) requires an expert-routing bias
tensor; Hunyuan-v1-MoE's (`Softmax` + `Greedy`) doesn't have one.
`DeepSeekMoeLayer::new` already validates this itself (`topk_method ==
NoauxTc && expert_routing_bias.is_none()` is a construction error) — so
`load_hunyuan_moe_layer` doesn't need an architecture check at all here, it
can just unconditionally *try* to load the bias tensor and pass through
whatever it finds; the config (wired per-architecture in Task 4/GGUF
metadata below) determines whether it's actually required.

- [ ] **Step 1: Write the failing test**

Add to `src/model/loader.rs`'s test module, extending the existing
`test_load_hunyuan_moe_layer_builds_deepseek_moe_ffn` test's `MockSource`
pattern (from Phase 2) with a bias tensor present, and asserting the
resulting `DeepSeekMoeLayer` actually has it. Since `FfnLayer::DeepSeekMoe`
already exposes a `deepseek_moe()` accessor (Task 1 of Phase 2) and
`DeepSeekMoeLayer` has a public `expert_routing_bias: Option<Tensor>`
field (confirmed in `src/model/deepseek_moe.rs`), write:

```rust
#[test]
fn test_load_hunyuan_moe_layer_loads_optional_expert_bias() {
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
    tensors.insert(
        "blk.0.ffn_expert_bias".to_string(),
        Tensor::zeros(vec![num_experts], DType::F32),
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
        routed_scaling_factor: 2.826,
        scoring_func: ScoringFunc::Sigmoid,
        topk_method: TopkMethod::NoauxTc,
        norm_topk_prob: true,
        n_group: 1,
        topk_group: 1,
    };

    let source = MockSource {
        tensors,
        config,
        arch: Architecture::Hy3,
    };

    let ffn_layer = load_hunyuan_moe_layer(&source, 0).unwrap();
    let FfnLayer::DeepSeekMoe(moe) = ffn_layer else {
        panic!("expected FfnLayer::DeepSeekMoe");
    };
    assert!(
        moe.expert_routing_bias.is_some(),
        "Hy3-shaped MockSource must produce Some(expert_routing_bias)"
    );
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --lib test_load_hunyuan_moe_layer_loads_optional_expert_bias -- --nocapture`
Expected: FAIL — `load_hunyuan_moe_layer` currently hardcodes `None` for
`expert_routing_bias`, so this test fails on the `assert!` (function
compiles fine, just returns wrong data — this is a real behavioral test,
not a compile-error test like most `_ -- --nocapture` steps in earlier
phases).

- [ ] **Step 3: Update `load_hunyuan_moe_layer` to try-load the bias tensor**

In `src/model/loader.rs`, find the line:

```rust
        None, // Hunyuan-v1-MoE has no expert-routing bias (that's Hy3/NoauxTc)
```

inside the `DeepSeekMoeLayer::new(...)` call. Replace the whole call site.
Currently:

```rust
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
```

Change to:

```rust
    // Expert-routing bias: present for Hy3 (NoauxTc), absent for
    // Hunyuan-v1-MoE (Greedy). Try-load unconditionally — DeepSeekMoeLayer::new
    // itself validates that NoauxTc requires this tensor, so no architecture
    // check is needed here.
    let expert_routing_bias = source.try_load_tensor(&format!("{}.ffn_expert_bias", prefix));

    let moe = DeepSeekMoeLayer::new(
        config.deepseek_moe.clone(),
        hidden_dim,
        num_experts,
        config.num_experts_per_token,
        router_weight,
        expert_routing_bias,
        routed_experts,
        shared_experts,
    )?;
```

Also update the function's doc comment (currently says "no expert-routing
bias" implying it's Hunyuan-v1-only) to reflect that it's now shared by both
architectures:

```rust
/// Load a Hunyuan-family (v1-MoE and Hy3) MoE FFN layer: 1 shared expert +
/// N routed experts, reusing `DeepSeekMoeLayer` for the gating math.
/// Hunyuan-v1-MoE uses softmax/greedy/no-bias; Hy3 uses sigmoid/noaux_tc/
/// bias — both are expressed via `config.deepseek_moe`, and the
/// expert-routing bias tensor (present only for Hy3) is try-loaded
/// unconditionally since `DeepSeekMoeLayer::new` itself enforces it's
/// required only when the config's topk_method needs it.
fn load_hunyuan_moe_layer(source: &dyn ModelSource, layer_idx: usize) -> ModelResult<FfnLayer> {
```

- [ ] **Step 4: Broaden the dispatch site**

Find `if matches!(source.architecture(), Architecture::HunyuanMoe) {` in
`load_transformer_layer`'s `if config.is_moe() { ... }` branch (added in
Phase 2 Task 2) and broaden it:

```rust
    let ffn_layer = if config.is_moe() {
        if matches!(source.architecture(), Architecture::HunyuanMoe | Architecture::Hy3) {
            load_hunyuan_moe_layer(source, layer_idx)?
        } else {
            load_moe_layer(source, layer_idx)?
        }
    } else if is_mamba
```

- [ ] **Step 5: Add GGUF metadata parsing for Hy3's `DeepSeekMoeConfig`**

In `parse_config`, find the Phase 2 Hunyuan-MoE block (search for `// Hunyuan-v1-MoE: softmax-gated MoE with 1 shared + N routed`). Add a
sibling block right after it, still before `Ok(config)`:

```rust
        // Hy3: sigmoid-gated MoE with an aux-loss-free expert-routing bias
        // (NoauxTc), 1 shared + N routed experts, no expert grouping.
        if matches!(architecture, Architecture::Hy3) {
            config.deepseek_moe = DeepSeekMoeConfig {
                n_shared_experts: get_u32(&format!("{}.expert_shared_count", arch)).unwrap_or(0)
                    as usize,
                first_k_dense_replace: get_u32(&format!("{}.leading_dense_block_count", arch))
                    .unwrap_or(0) as usize,
                moe_layer_freq: 1,
                // Hy3's routed_scaling_factor (2.826) has no known GGUF
                // metadata key convention yet (no public Hy3 GGUF exists to
                // confirm one against) — hardcoded like Hunyuan-v1-MoE's
                // block above hardcodes its own scaling factor. Replace
                // with a real metadata-key read once a GGUF exists.
                routed_scaling_factor: 2.826,
                scoring_func: ScoringFunc::Sigmoid,
                topk_method: TopkMethod::NoauxTc,
                norm_topk_prob: true,
                n_group: 1,
                topk_group: 1,
            };
        }
```

(`expert_shared_count`/`leading_dense_block_count` follow the same
`{arch}.*` convention already established and confirmed correct in Phase 2;
`routed_scaling_factor` is hardcoded since no real GGUF exists yet to
confirm a metadata key spelling against — same provisional caveat as Task
1's arch string.)

- [ ] **Step 6: Run test to verify it passes**

Run: `cargo test --lib test_load_hunyuan_moe_layer_loads_optional_expert_bias -- --nocapture`
Expected: PASS

- [ ] **Step 7: Run the full workspace test suite**

Run: `cargo test --lib`
Expected: all PASS, no regressions — in particular, re-run
`test_load_hunyuan_moe_layer_builds_deepseek_moe_ffn` (Phase 2's original
test, which has no `ffn_expert_bias` tensor in its `MockSource`) to confirm
`try_load_tensor` correctly returns `None` when the tensor is absent and
`Softmax`/`Greedy` config (no bias required) still constructs successfully.

- [ ] **Step 8: Commit**

```bash
git add src/model/loader.rs
git commit -m "$(cat <<'EOF'
LR: feat(gguf): Hy3 MoE loading — optional expert-routing bias

Generalizes load_hunyuan_moe_layer (Phase 2) to try-load an optional
ffn_expert_bias tensor, needed for Hy3's sigmoid/noaux_tc gating but
absent for Hunyuan-v1-MoE's softmax/greedy gating. No architecture
branch needed in the loader itself — DeepSeekMoeLayer::new already
validates that NoauxTc requires the bias tensor, so the config (set
per-architecture) is what actually enforces correctness. Also adds
GGUF metadata parsing for Hy3's DeepSeekMoeConfig shape (provisional
key names — no public Hy3 GGUF exists yet to confirm against).
EOF
)"
```

---

### Task 3: SafeTensors tensor naming — Hy3 router and expert-bias

**Files:**
- Modify: `src/safetensors/names.rs` (`map_hunyuan_moe_expert`, its dispatch condition)
- Test: `src/safetensors/names.rs`'s inline test module

Confirmed directly against the real `tencent/Hy3/model.safetensors.index.json`
(fetched during design revision): router is `mlp.router.gate.weight` (not
Hunyuan-v1-MoE's `mlp.gate.wg.weight`), expert bias is the flat
`mlp.expert_bias`. Shared-expert (`mlp.shared_mlp.*`) and routed-expert
(`mlp.experts.{E}.*`) naming is byte-identical to Hunyuan-v1-MoE and already
handled by the existing `map_hunyuan_moe_expert` — no changes needed there.

- [ ] **Step 1: Write the failing test**

Add to `src/safetensors/names.rs`'s test module, near
`maps_hunyuan_moe_router_shared_and_routed_experts` (Phase 2):

```rust
#[test]
fn maps_hy3_router_and_expert_bias() {
    let names = vec![
        "model.layers.1.mlp.router.gate.weight",
        "model.layers.1.mlp.expert_bias",
        "model.layers.1.mlp.shared_mlp.gate_proj.weight",
        "model.layers.1.mlp.experts.0.gate_proj.weight",
    ];
    let m = make_mapper(&names, Architecture::Hy3);
    assert_eq!(
        m.to_internal("model.layers.1.mlp.router.gate.weight"),
        Some("blk.1.ffn_gate_inp.weight")
    );
    assert_eq!(
        m.to_internal("model.layers.1.mlp.expert_bias"),
        Some("blk.1.ffn_expert_bias")
    );
    // Shared/routed-expert naming already worked for HunyuanMoe (Phase 2) —
    // confirm it also works when the architecture is Hy3.
    assert_eq!(
        m.to_internal("model.layers.1.mlp.shared_mlp.gate_proj.weight"),
        Some("blk.1.ffn_gate_shexp.weight")
    );
    assert_eq!(
        m.to_internal("model.layers.1.mlp.experts.0.gate_proj.weight"),
        Some("blk.1.ffn_gate_exps.weight")
    );
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --lib maps_hy3_router_and_expert_bias -- --nocapture`
Expected: FAIL — `Architecture::Hy3` isn't recognized by the `is_hunyuan_moe`
dispatch flag yet, so all 4 assertions return `None`.

- [ ] **Step 3: Add the two new match arms**

In `src/safetensors/names.rs`'s `map_hunyuan_moe_expert`, find the non-expert
`match suffix { ... }` block (the one with `"mlp.gate.wg.weight" =>
Some(format!("blk.{}.ffn_gate_inp.weight", layer_num)),`) and add two new
arms:

```rust
        match suffix {
            "mlp.gate.wg.weight" => Some(format!("blk.{}.ffn_gate_inp.weight", layer_num)),
            // Hy3 names its router differently from Hunyuan-v1-MoE, but
            // both map to the same internal ffn_gate_inp.weight convention.
            "mlp.router.gate.weight" => Some(format!("blk.{}.ffn_gate_inp.weight", layer_num)),
            // Hy3-only: aux-loss-free expert-routing bias (NoauxTc).
            "mlp.expert_bias" => Some(format!("blk.{}.ffn_expert_bias", layer_num)),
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
```

- [ ] **Step 4: Broaden the dispatch flag**

Find `let is_hunyuan_moe = matches!(architecture, Architecture::HunyuanMoe);`
in `from_tensor_names` and broaden it:

```rust
        // Hunyuan-v1-MoE and Hy3 both reuse this expert-tensor-naming path
        // (routed/shared-expert naming is identical between them; the
        // router and expert-bias arms inside map_hunyuan_moe_expert
        // disambiguate the rest).
        let is_hunyuan_moe = matches!(architecture, Architecture::HunyuanMoe | Architecture::Hy3);
```

- [ ] **Step 5: Run test to verify it passes**

Run: `cargo test --lib maps_hy3_router_and_expert_bias -- --nocapture`
Expected: PASS

- [ ] **Step 6: Run the full names.rs test suite and full workspace suite**

Run: `cargo test --lib safetensors::names::`
Run: `cargo test --lib`
Expected: all PASS, no regressions.

- [ ] **Step 7: Commit**

```bash
git add src/safetensors/names.rs
git commit -m "$(cat <<'EOF'
LR: feat(safetensors): Hy3 router/expert-bias tensor naming

Confirmed against the real tencent/Hy3 safetensors index: router is
mlp.router.gate.weight (not Hunyuan-v1-MoE's mlp.gate.wg.weight),
expert bias is the flat mlp.expert_bias. Shared/routed-expert naming
is identical to Hunyuan-v1-MoE and already handled by the existing
map_hunyuan_moe_expert — broadened its dispatch to cover Hy3 too.
EOF
)"
```

---

### Task 4: SafeTensors config — Hy3 `model_type` + MoE/RoPE wiring

**Files:**
- Modify: `src/model/hf_config.rs` (new fields, aliases, rope_parameters handling, architecture arm, MoE-wiring block)
- Test: `src/model/hf_config.rs`'s inline test module

Hy3's `config.json` reuses several of DeepSeek's exact field names
(`first_k_dense_replace`, `num_experts_per_tok`) but renames three others
that mean the same thing (`num_shared_experts` vs `n_shared_experts`,
`router_scaling_factor` vs `routed_scaling_factor`, `route_norm` vs
`norm_topk_prob`) — handled via `#[serde(alias = ...)]` rather than new
fields, since both spellings are plain scalars of the same type. It also
introduces two new boolean flags (`moe_router_use_sigmoid`,
`moe_router_enable_expert_bias`) with no DeepSeek equivalent (DeepSeek
infers scoring/topk method from string fields; Hy3 uses booleans), and
nests `rope_theta` inside a flat `rope_parameters` object instead of the
top-level `rope_theta` field DeepSeek/Hunyuan use.

- [ ] **Step 1: Write the failing config fixture test**

Add to `src/model/hf_config.rs`'s test module, near
`HUNYUAN_A13B_MOE_CONFIG` (Phase 2):

```rust
/// Trimmed real tencent/Hy3/config.json (confirmed against the actual
/// released file during Phase 3 design revision — not a guess).
const HY3_CONFIG: &str = r#"{
    "architectures": ["HYV3ForCausalLM"],
    "model_type": "hy_v3",
    "hidden_size": 4096,
    "intermediate_size": 13312,
    "moe_intermediate_size": 1536,
    "num_hidden_layers": 80,
    "num_attention_heads": 64,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "max_position_embeddings": 262144,
    "rms_norm_eps": 1e-05,
    "vocab_size": 120832,
    "tie_word_embeddings": false,
    "first_k_dense_replace": 1,
    "num_experts": 192,
    "num_experts_per_tok": 8,
    "num_shared_experts": 1,
    "moe_router_enable_expert_bias": true,
    "moe_router_use_sigmoid": true,
    "route_norm": true,
    "router_scaling_factor": 2.826,
    "rope_parameters": {
        "rope_theta": 11158840.0,
        "rope_type": "default"
    }
}"#;

#[test]
fn hy3_detects_architecture_and_config() {
    let config = HfConfig::from_json(HY3_CONFIG).unwrap();
    assert_eq!(config.architecture(), Architecture::Hy3);

    let model_config = config.to_model_config().unwrap();
    assert_eq!(model_config.num_experts, 192);
    assert_eq!(model_config.num_experts_per_token, 8);
    assert_eq!(model_config.expert_intermediate_size, 1536);
    assert_eq!(model_config.deepseek_moe.n_shared_experts, 1);
    assert_eq!(model_config.deepseek_moe.first_k_dense_replace, 1);
    assert_eq!(model_config.deepseek_moe.scoring_func, ScoringFunc::Sigmoid);
    assert_eq!(model_config.deepseek_moe.topk_method, TopkMethod::NoauxTc);
    assert!(model_config.deepseek_moe.norm_topk_prob);
    assert_eq!(model_config.deepseek_moe.routed_scaling_factor, 2.826);
    assert_eq!(model_config.deepseek_moe.n_group, 1);
    assert_eq!(model_config.deepseek_moe.topk_group, 1);

    // rope_theta is nested under rope_parameters for Hy3, not top-level.
    assert_eq!(model_config.rope_config.freq_base, 11158840.0);

    // No CLA field exists for Hy3 at all — must stay inactive.
    assert!(model_config.kv_source_layer.is_none());
}

#[test]
fn hy3_field_aliases_accept_renamed_deepseek_shaped_keys() {
    let json = r#"{
        "model_type": "hy_v3",
        "num_experts": 4,
        "num_shared_experts": 2,
        "router_scaling_factor": 1.5,
        "route_norm": false
    }"#;
    let config = HfConfig::from_json(json).unwrap();
    assert_eq!(config.n_shared_experts, Some(2));
    assert_eq!(config.routed_scaling_factor, Some(1.5));
    assert_eq!(config.norm_topk_prob, Some(false));
}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --lib hy3_detects_architecture_and_config -- --nocapture`
Run: `cargo test --lib hy3_field_aliases_accept_renamed_deepseek_shaped_keys -- --nocapture`
Expected: both FAIL — `Architecture::Hy3` isn't detected yet (from Task 1 it
exists as an enum variant, but `HfConfig::architecture()` doesn't map
`"hy_v3"` to it yet), the two new boolean fields don't exist (compile
error), and the aliases aren't wired up.

- [ ] **Step 3: Add the two new boolean fields**

Add to `HfConfig`, near the other MoE fields (e.g. right after
`moe_layer_num_skipped` from Phase 2):

```rust
    /// Hy3: whether the MoE router uses sigmoid scoring (DeepSeek infers
    /// this from a `scoring_func` string field instead; Hy3 uses a bool).
    #[serde(default)]
    pub moe_router_use_sigmoid: Option<bool>,
    /// Hy3: whether the MoE router has an aux-loss-free expert-routing bias
    /// (DeepSeek infers this from a `topk_method` string field instead;
    /// Hy3 uses a bool).
    #[serde(default)]
    pub moe_router_enable_expert_bias: Option<bool>,
```

- [ ] **Step 4: Add the three field aliases**

Find each of these three existing fields and add `alias = "..."` to their
`#[serde(default)]` attribute:

```rust
    /// Number of shared experts (V2-Lite: 2, Kimi K2: 1). Hy3's config.json
    /// spells this `num_shared_experts` instead.
    #[serde(default, alias = "num_shared_experts")]
    pub n_shared_experts: Option<usize>,
```

```rust
    /// Output scale on routed-expert sum (V2-Lite: 1.0, Kimi K2: 2.827).
    /// Hy3's config.json spells this `router_scaling_factor` instead.
    #[serde(default, alias = "router_scaling_factor")]
    pub routed_scaling_factor: Option<f32>,
```

```rust
    /// Renormalize the chosen top-k weights to sum to 1. Hy3's config.json
    /// spells this `route_norm` instead.
    #[serde(default, alias = "route_norm")]
    pub norm_topk_prob: Option<bool>,
```

- [ ] **Step 5: Add flat `rope_parameters.rope_theta` handling**

In `from_json`'s manual post-processing block, find the existing comment
`// rope_parameters: { "sliding_attention": { "rope_theta": 10000 },
"full_attention": { "rope_theta": 1000000, "partial_rotary_factor": 0.25 }
}` (Gemma 4's nested split) and add a new, separate check right after that
whole `if` block closes:

```rust
            // Hy3: rope_parameters is a FLAT object (not the Gemma 4
            // sliding/full split above): { "rope_theta": 11158840.0,
            // "rope_type": "default" }. Only fires if the top-level
            // rope_theta field (and the Gemma 4 nested form above) didn't
            // already set it.
            if config.rope_theta.is_none()
                && let Some(rp) = obj.get("rope_parameters").and_then(|v| v.as_object())
                && let Some(theta) = rp.get("rope_theta").and_then(|v| v.as_f64())
            {
                config.rope_theta = Some(theta as f32);
            }
```

- [ ] **Step 6: Add the `hy_v3` architecture arm**

In `architecture()`, add before the trailing `_ => Architecture::Unknown`
(alongside the existing `hunyuan_v1_dense`/`hunyuan_v1_moe` arms):

```rust
            Some("hy_v3") => Architecture::Hy3,
```

- [ ] **Step 7: Add the Hy3 MoE-wiring block**

Find the Hunyuan-v1-MoE wiring block from Phase 2 (search for `// Hunyuan-
v1-MoE: softmax-gated MoE, no bias, no expert grouping.`) and add a sibling
block right after it, still before `Ok(config)`:

```rust
        // Hy3: sigmoid-gated MoE with an aux-loss-free expert-routing bias
        // (NoauxTc). Unlike Hunyuan-v1-MoE, scoring_func/topk_method come
        // from booleans (moe_router_use_sigmoid/moe_router_enable_expert_bias)
        // rather than being hardcoded, since Hy3's config.json could in
        // principle express either — though in practice both are always
        // true for this architecture.
        if matches!(architecture, Architecture::Hy3)
            && let Some(num_experts) = self.num_experts
            && num_experts > 0
        {
            config.num_experts = num_experts;
            config.num_experts_per_token = self
                .num_experts_per_tok
                .unwrap_or(config.num_experts_per_token);
            if let Some(expert_intermediate) = self.moe_intermediate_size {
                config.expert_intermediate_size = expert_intermediate;
            }

            let scoring_func = if self.moe_router_use_sigmoid.unwrap_or(true) {
                ScoringFunc::Sigmoid
            } else {
                ScoringFunc::Softmax
            };
            let topk_method = if self.moe_router_enable_expert_bias.unwrap_or(true) {
                TopkMethod::NoauxTc
            } else {
                TopkMethod::Greedy
            };

            config.deepseek_moe = DeepSeekMoeConfig {
                n_shared_experts: self.n_shared_experts.unwrap_or(0),
                first_k_dense_replace: self.first_k_dense_replace.unwrap_or(0),
                moe_layer_freq: 1,
                routed_scaling_factor: self.routed_scaling_factor.unwrap_or(1.0),
                scoring_func,
                topk_method,
                norm_topk_prob: self.norm_topk_prob.unwrap_or(true),
                n_group: 1,
                topk_group: 1,
            };
        }
```

- [ ] **Step 8: Run tests to verify they pass**

Run: `cargo test --lib hy3_detects_architecture_and_config -- --nocapture`
Run: `cargo test --lib hy3_field_aliases_accept_renamed_deepseek_shaped_keys -- --nocapture`
Expected: both PASS

- [ ] **Step 9: Run the full hf_config.rs test suite to check for regressions**

Run: `cargo test --lib model::hf_config::`
Expected: all PASS — in particular, re-run the existing DeepSeek V2-Lite and
Hunyuan-A13B-MoE fixture tests to confirm the three new `alias` attributes
didn't break their existing (differently-spelled) field parsing, and that
DeepSeek's config still resolves `scoring_func`/`topk_method` from its own
string fields unaffected by Hy3's new boolean fields.

- [ ] **Step 10: Run the full workspace test suite**

Run: `cargo test --lib`
Expected: all PASS, no regressions.

- [ ] **Step 11: Commit**

```bash
git add src/model/hf_config.rs
git commit -m "$(cat <<'EOF'
LR: feat(model): hy_v3 HF config detection + MoE/RoPE wiring

Hy3's config.json reuses several DeepSeek-shaped field names as-is
(first_k_dense_replace, num_experts_per_tok) but renames three others
meaning the same thing (num_shared_experts/router_scaling_factor/
route_norm vs n_shared_experts/routed_scaling_factor/norm_topk_prob),
handled via serde aliases rather than new fields. Adds two new
booleans (moe_router_use_sigmoid/moe_router_enable_expert_bias) since
Hy3 expresses scoring/topk method as flags rather than DeepSeek's
strings, and flat rope_parameters.rope_theta handling (Hy3's shape
differs from Gemma 4's existing nested sliding/full split).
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

Run: `cargo clippy --lib --tests 2>&1 | grep -A5 "model/architecture.rs\|model/loader.rs\|model/hf_config.rs\|safetensors/names.rs"`
Expected: no NEW warnings attributable to this plan's changes (this repo has
pre-existing, unrelated clippy debt elsewhere under `-D warnings` — out of
scope, per Phase 1/2 precedent).

- [ ] **Step 3: Re-confirm GPU backends still compile**

```bash
cargo check --no-default-features --features cpu,huggingface,vulkan --lib
cargo check --no-default-features --features cpu,huggingface,cuda --lib
cargo check --no-default-features --features cpu,huggingface,hailo --lib
```

Expected: vulkan/cuda clean; hailo has only the pre-existing, unrelated
`AttentionLayer::Mamba2` error (same as Phase 2's final state) — no NEW
errors from this phase's changes.

- [ ] **Step 4: Commit if anything needed fixing**

```bash
git add -A
git commit -m "LR: fix(model): clippy fixes for Hy3 support

Co-Authored-By: Claude Sonnet 5 <noreply@anthropic.com>"
```

(Skip this commit if Steps 2-3 were already clean.)

---

### Task 6: Verification against real Hy3 data

**Files:** none (manual verification, not code)

Hy3 is 295B params (~590GB bf16, ~295GB FP8) — too large for any available
host (including the `spark` GB10 machine, 119GB unified memory) to run
end-to-end, and no GGUF/quantized release exists yet to shrink it. This
task's bar is config/tensor-manifest-level verification against the real
released files, not full generation — already partially done during design
revision (see the spec doc's Phase 3 section), formalized here as a
checklist.

- [ ] **Step 1: Re-confirm the config fixture matches the real file**

```bash
curl -sL https://huggingface.co/tencent/Hy3/raw/main/config.json | python3 -m json.tool
```

Diff the real fields against `HY3_CONFIG` in Task 4's test — confirm no
drift since design time (the model may have been updated). If any field
changed, update the fixture and re-run the Task 4 tests.

- [ ] **Step 2: Re-confirm tensor names via the real safetensors index**

If `ssh spark` is available (per the earlier session — `Host spark` in
`~/.ssh/config`, NVIDIA GB10, confirm connectivity first with `ssh -o
ConnectTimeout=8 spark hostname`), re-fetch and grep the index the same way
this design revision did:

```bash
ssh spark "mkdir -p ~/hy3-verify && cd ~/hy3-verify && \
  curl -sL -o model.safetensors.index.json \
  https://huggingface.co/tencent/Hy3/resolve/main/model.safetensors.index.json"

ssh spark 'cd ~/hy3-verify && python3 -c "
import json
d = json.load(open(\"model.safetensors.index.json\"))
keys = list(d[\"weight_map\"].keys())
for k in sorted(k for k in keys if k.startswith(\"model.layers.1.\") and \".experts.\" not in k):
    print(k)
"'
```

Expected output includes exactly: `input_layernorm.weight`,
`mlp.expert_bias`, `mlp.router.gate.weight`,
`mlp.shared_mlp.{gate,up,down}_proj.weight`,
`post_attention_layernorm.weight`, `self_attn.{q,k}_norm.weight`,
`self_attn.{q,k,v,o}_proj.weight` — matching Task 3's tensor-name mapping
exactly. If anything differs, update Task 3's `map_hunyuan_moe_expert` arms
and re-run its tests.

- [ ] **Step 3: Clean up the SSH scratch directory**

```bash
ssh spark "rm -rf ~/hy3-verify"
```

- [ ] **Step 4: Record the verification result**

Note in the PR description that this phase's verification ceiling is
config/tensor-manifest confirmation against the real released files (not
full generation, which isn't feasible given the model's size vs. any
available host), consistent with this project's established precedent for
oversized models (Kimi K2.5's config-parse ceiling, Phase 2's partial-GGUF-
metadata verification).

---

## Self-Review Notes

- **Spec coverage:** Task 1 covers spec §3.1/§3.2's architecture registration
  and QK-norm point. Task 2 covers §3.3's GGUF-side gating (bias tensor) and
  the GGUF half of the metadata. Task 3 covers §3.5's SafeTensors tensor
  naming. Task 4 covers §3.5's HF config detection and the HF half of
  §3.3's gating config. §3.4 (MTP) needed no task — explicitly out of scope
  per the revised design, confirmed by reading the real reference
  implementation. Task 6 covers §3.6's verification bar.
- **Placeholder scan:** no TBD/TODO; every code step has literal code. The
  GGUF metadata key names in Task 2 Step 5 are explicitly flagged as
  provisional (no real GGUF exists to confirm against) — this is a stated,
  known limitation, not a placeholder.
- **Type consistency:** `load_hunyuan_moe_layer`'s signature is unchanged
  from Phase 2 (`&dyn ModelSource, usize -> ModelResult<FfnLayer>`) — Task 2
  only changes its body, not its signature, so Task 2's test and the
  existing Phase 2 dispatch site both still compile against the same
  function identity. `map_hunyuan_moe_expert`'s signature is likewise
  unchanged in Task 3. `DeepSeekMoeConfig` field names used across Tasks 2
  and 4 (`n_shared_experts`, `first_k_dense_replace`, `routed_scaling_factor`,
  `scoring_func`, `topk_method`, `norm_topk_prob`, `n_group`, `topk_group`)
  match the existing struct defined in `src/model/config.rs` (Phase 1/2),
  used consistently.
