# Hunyuan-Dense Implementation Plan (Phase 1 of 3)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make `Architecture::HunyuanDense` (`hunyuan_v1_dense` / GGUF `hunyuan-dense`,
e.g. `tencent/Hunyuan-7B-Instruct`) load and run coherently from both GGUF and
SafeTensors, via the existing generic (non-MLA) decoder path.

**Architecture:** Hunyuan-Dense is a plain GQA transformer that needs three
small additions to shared, format-agnostic code (`src/model/layers.rs`,
`src/model/config.rs`, `src/model/loader.rs`) plus two small format-specific
config-parsing additions (GGUF metadata in `loader.rs`, HF JSON in
`hf_config.rs`) and one tensor-naming addition (`src/safetensors/names.rs`).
No new model-runner struct and no new per-format loader function are needed —
`src/model/loader.rs`'s `ModelSource` trait already abstracts GGUF vs
SafeTensors, and its generic `load_full_attention`/`build_layer` functions
already build ordinary dense GQA layers; we only need to make them aware of
three new toggles: QK-norm-after-RoPE ordering, CLA (cross-layer KV sharing),
and NTK-alpha RoPE rescaling.

**Tech Stack:** Rust. No new dependencies.

**This is Phase 1 of 3** (see
`docs/superpowers/specs/2026-07-06-hunyuan-support-design.md`). Phase 2
(Hunyuan-v1-MoE) and Phase 3 (Hy3) get their own plans once this lands and is
verified against real Hunyuan-7B weights.

---

## File Structure

| File | Change |
|---|---|
| `src/model/layers.rs` | New `qk_norm_after_rope` field/setter on `Attention`; refactor existing pre-RoPE QK-norm block into a reusable private method; call it post-RoPE when the flag is set. |
| `src/model/architecture.rs` | Add `HunyuanDense`/`HunyuanMoe` to `uses_qk_norm()`. |
| `src/model/config.rs` | New `ModelConfig::build_cla_kv_source_mapping`. |
| `src/model/loader.rs` (GGUF) | In `parse_config`: NTK-alpha `freq_base` rescale + CLA `kv_source_layer` wiring, gated on `Architecture::HunyuanDense`. In `load_full_attention`: call `set_qk_norm_after_rope(true)` for the same gate. |
| `src/model/hf_config.rs` (SafeTensors config) | New `alpha` field on `RopeScalingConfig`; new `cla_share_factor`/`use_qk_norm` fields on `HfConfig`; `"hunyuan_v1_dense"` arm in `architecture()`; NTK-alpha rescale + CLA wiring in `to_model_config`; config fixture test. |
| `src/safetensors/names.rs` | `self_attn.query_layernorm.weight`/`self_attn.key_layernorm.weight` → `attn_q_norm.weight`/`attn_k_norm.weight` mapping. |

No new files. Every change lands in an existing, already-generic file — this
is the payoff of Hunyuan-Dense fitting the existing GQA decoder shape exactly.

---

### Task 1: `qk_norm_after_rope` toggle on `Attention`

**Files:**
- Modify: `src/model/layers.rs:300-430` (struct + constructors), `src/model/layers.rs:516-549` (existing pre-RoPE norm block), `src/model/layers.rs:703-711` (post-RoPE insertion point)
- Test: `src/model/layers.rs` (inline `#[cfg(test)] mod tests`)

Hunyuan applies its per-head Q/K RMSNorm **after** RoPE; the existing
`q_norm`/`k_norm` plumbing (used by Qwen3) applies it **before** RoPE. RoPE
preserves each head's L2 norm exactly (it's a set of orthogonal 2D
rotations), so the RMS *scalar* is identical either way — but the learned
per-channel `weight` in `RMSNorm` is applied to *rotated* components when
done after RoPE, which is not equivalent to applying it before. This needs a
real branch, not a replacement.

- [ ] **Step 1: Write the failing test**

Add to the existing `#[cfg(test)] mod tests` block at the bottom of
`src/model/layers.rs` (check the file's end for the module name/imports
already in scope — reuse them):

```rust
#[test]
fn qk_norm_after_rope_differs_from_before_rope_with_nonuniform_weight() {
    // head_dim=4 so RoPE has 2 rotation pairs. Non-uniform norm weight
    // ([2.0, 1.0, 2.0, 1.0]) makes pre- vs post-RoPE norm application
    // produce different results: RoPE mixes pairs (0,2) and (1,3) BEFORE
    // the per-channel weight would be applied in the post-rope case, but
    // the weight is applied to already-rotated components either way — the
    // difference shows up because rotate_half pairs (i, i+d/2), and the
    // weight is not the same at index i and i+d/2 here.
    let head_dim = 4usize;
    let num_heads = 1usize;
    let num_kv_heads = 1usize;
    let hidden = head_dim;

    let make_attn = |after_rope: bool| {
        let wq = Linear::new(
            Tensor::from_f32(&[1.0, 0.0, 0.0, 0.0,
                               0.0, 1.0, 0.0, 0.0,
                               0.0, 0.0, 1.0, 0.0,
                               0.0, 0.0, 0.0, 1.0], vec![hidden, head_dim]).unwrap(),
            None,
        ).unwrap();
        let wk = Linear::new(
            Tensor::from_f32(&[1.0, 0.0, 0.0, 0.0,
                               0.0, 1.0, 0.0, 0.0,
                               0.0, 0.0, 1.0, 0.0,
                               0.0, 0.0, 0.0, 1.0], vec![hidden, head_dim]).unwrap(),
            None,
        ).unwrap();
        let wv = Linear::new(Tensor::zeros(vec![hidden, head_dim], DType::F32), None).unwrap();
        let wo = Linear::new(Tensor::zeros(vec![head_dim, hidden], DType::F32), None).unwrap();
        let mut attn = Attention::with_rope_type(wq, wk, wv, wo, num_heads, num_kv_heads, head_dim, false);
        let norm_w = Tensor::from_f32(&[2.0, 1.0, 2.0, 1.0], vec![head_dim]).unwrap();
        let q_norm = RMSNorm::new(norm_w.clone(), 1e-6).unwrap();
        let k_norm = RMSNorm::new(norm_w, 1e-6).unwrap();
        attn.set_qk_norms(q_norm, k_norm);
        attn.set_qk_norm_after_rope(after_rope);
        attn
    };

    let backend = crate::backend::cpu::CpuBackend::new();
    let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], vec![hidden]).unwrap();

    let attn_before = make_attn(false);
    let mut k_cache_before = Tensor::zeros(vec![num_kv_heads, 8, head_dim], DType::F32);
    let mut v_cache_before = Tensor::zeros(vec![num_kv_heads, 8, head_dim], DType::F32);
    let out_before = attn_before
        .forward(&x, &mut k_cache_before, &mut v_cache_before, 2, 10000.0, 1.0, &backend, false)
        .unwrap();

    let attn_after = make_attn(true);
    let mut k_cache_after = Tensor::zeros(vec![num_kv_heads, 8, head_dim], DType::F32);
    let mut v_cache_after = Tensor::zeros(vec![num_kv_heads, 8, head_dim], DType::F32);
    let out_after = attn_after
        .forward(&x, &mut k_cache_after, &mut v_cache_after, 2, 10000.0, 1.0, &backend, false)
        .unwrap();

    let before_data = out_before.as_f32().unwrap();
    let after_data = out_after.as_f32().unwrap();
    assert_ne!(
        before_data, after_data,
        "qk_norm_after_rope=false and true must produce different output with a non-uniform norm weight"
    );
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --lib qk_norm_after_rope_differs -- --nocapture`
Expected: FAIL to compile — `set_qk_norm_after_rope` doesn't exist yet.

- [ ] **Step 3: Add the field, constructors, and setter**

In `src/model/layers.rs`, add the field next to `k_norm` (around line 308):

```rust
    /// Optional per-head K normalization (Qwen3)
    pub k_norm: Option<RMSNorm>,
    /// Whether QK normalization is applied AFTER RoPE instead of before
    /// (Hunyuan). Qwen3-style QK-norm (the default) applies it before RoPE.
    pub qk_norm_after_rope: bool,
```

Add `qk_norm_after_rope: false,` to both struct-literal constructors (`new`/
`with_rope_type` around line 397 and `with_kv_dims` around line 425 — both
already build the full `Self { ... }` literal).

Add the setter next to `set_qk_norms` (around line 426):

```rust
    /// Set whether QK normalization is applied after RoPE instead of before
    /// (Hunyuan; default is before-RoPE, used by Qwen3).
    pub fn set_qk_norm_after_rope(&mut self, after_rope: bool) {
        self.qk_norm_after_rope = after_rope;
    }
```

- [ ] **Step 4: Extract the existing pre-RoPE norm block into a private helper**

Find the existing block in `forward()` (currently around
`src/model/layers.rs:516-549`, starting at `// Per-head QK normalization
before RoPE` through the end of the `k_norm` `if` block, just before `// V
normalization`). Replace that whole block with a call to a new private
method, and move the extracted code into that method:

```rust
        // Per-head QK normalization — applied before RoPE (Qwen3) unless
        // qk_norm_after_rope is set (Hunyuan applies it after).
        if !self.qk_norm_after_rope {
            self.apply_qk_norm(&mut q_reshaped, &mut k_reshaped, skip_kv)?;
        }
```

New private method (add it right after `forward`'s closing brace, still
inside `impl Attention`):

```rust
    /// Apply per-head Q/K RMSNorm in place. Called either before or after
    /// RoPE depending on `qk_norm_after_rope`.
    fn apply_qk_norm(
        &self,
        q_reshaped: &mut Tensor,
        k_reshaped: &mut Tensor,
        skip_kv: bool,
    ) -> ModelResult<()> {
        let kl = self.key_length;
        if let Some(ref q_norm) = self.q_norm {
            let q_data = q_reshaped.as_f32()?.to_vec();
            let q_out = q_reshaped.as_f32_mut()?;
            let norm_w = q_norm.weight.as_f32()?;
            let norm_dim = norm_w.len();
            for h in 0..self.num_heads {
                let offset = h * kl;
                let head_slice = &q_data[offset..offset + kl];
                let ss: f32 =
                    head_slice[..norm_dim].iter().map(|x| x * x).sum::<f32>() / norm_dim as f32;
                let rms = (ss + q_norm.eps).sqrt();
                for d in 0..norm_dim.min(kl) {
                    q_out[offset + d] = head_slice[d] / rms * norm_w[d];
                }
            }
        }
        if !skip_kv && let Some(ref k_norm) = self.k_norm {
            let k_data = k_reshaped.as_f32()?.to_vec();
            let k_out = k_reshaped.as_f32_mut()?;
            let norm_w = k_norm.weight.as_f32()?;
            let norm_dim = norm_w.len();
            for h in 0..self.num_kv_heads {
                let offset = h * kl;
                let head_slice = &k_data[offset..offset + kl];
                let ss: f32 =
                    head_slice[..norm_dim].iter().map(|x| x * x).sum::<f32>() / norm_dim as f32;
                let rms = (ss + k_norm.eps).sqrt();
                for d in 0..norm_dim.min(kl) {
                    k_out[offset + d] = head_slice[d] / rms * norm_w[d];
                }
            }
        }
        Ok(())
    }
```

This is a byte-for-byte move of the existing code into a method taking
`q_reshaped`/`k_reshaped`/`skip_kv` instead of reading `self`-scoped locals —
no behavior change yet for existing callers (Qwen3 etc.), since it's still
called at the same point for `qk_norm_after_rope == false`.

- [ ] **Step 5: Call the helper after RoPE when the flag is set**

Find the single point right after the `if self.rope_dims > 0 && self.rope_dims
< kl { ... } else { /* Standard: RoPE on all dimensions */ backend.rope(...)?;
}` block concludes (currently ending around `src/model/layers.rs:711`, right
before `let max_seq_len = k_cache.shape()[1];`). Insert:

```rust
        if self.qk_norm_after_rope {
            self.apply_qk_norm(&mut q_reshaped, &mut k_reshaped, skip_kv)?;
        }
```

- [ ] **Step 6: Run the test to verify it passes**

Run: `cargo test --lib qk_norm_after_rope_differs -- --nocapture`
Expected: PASS

- [ ] **Step 7: Run the full layers.rs test suite to check for regressions**

Run: `cargo test --lib model::layers::`
Expected: all PASS (existing Qwen3 QK-norm tests must still pass unchanged,
since `qk_norm_after_rope` defaults to `false` everywhere except where we
explicitly set it in Task 4).

- [ ] **Step 8: Commit**

```bash
git add src/model/layers.rs
git commit -m "$(cat <<'EOF'
LR: feat(model): qk_norm_after_rope toggle for Hunyuan-style QK norm

Hunyuan applies its per-head Q/K RMSNorm after RoPE rather than before
(the existing Qwen3 convention). RoPE preserves the RMS scalar exactly
(it's an orthogonal rotation) but not the learned per-channel weight's
interaction with rotated components, so this needs a real branch.
EOF
)"
```

---

### Task 2: `Architecture::uses_qk_norm()` includes Hunyuan

**Files:**
- Modify: `src/model/architecture.rs:537-552`
- Test: `src/model/architecture.rs` (inline test module)

- [ ] **Step 1: Write the failing test**

Add near any existing `uses_qk_norm` test in `src/model/architecture.rs`'s
test module (search the file for `mod tests` — add alongside similar
`assert!`/`assert!(!...)` architecture-predicate tests):

```rust
#[test]
fn hunyuan_variants_use_qk_norm() {
    assert!(Architecture::HunyuanDense.uses_qk_norm());
    assert!(Architecture::HunyuanMoe.uses_qk_norm());
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --lib hunyuan_variants_use_qk_norm -- --nocapture`
Expected: FAIL — assertion fails (currently `false`).

- [ ] **Step 3: Add the variants to the match**

In `src/model/architecture.rs:537-552`:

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
        )
    }
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cargo test --lib hunyuan_variants_use_qk_norm -- --nocapture`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/model/architecture.rs
git commit -m "LR: feat(model): HunyuanDense/HunyuanMoe use QK-norm

Co-Authored-By: Claude Sonnet 5 <noreply@anthropic.com>"
```

---

### Task 3: CLA cross-layer KV-source mapping builder

**Files:**
- Modify: `src/model/config.rs` (add function next to `build_kv_source_mapping`)
- Test: `src/model/config.rs` (inline test module)

CLA (cross-layer attention): every `cla_share_factor`-th layer computes and
caches its own K/V; the layers in between reuse the most recent owning
layer's K/V instead of projecting new ones. Owner of layer `i` is
`i - (i % cla_share_factor)`.

- [ ] **Step 1: Write the failing tests**

Add to `src/model/config.rs`'s `#[cfg(test)] mod tests` block:

```rust
#[test]
fn cla_kv_source_mapping_factor_two() {
    // 6 layers, share_factor=2: layer 0 owns, layer 1 shares layer 0;
    // layer 2 owns, layer 3 shares layer 2; layer 4 owns, layer 5 shares layer 4.
    let mapping = ModelConfig::build_cla_kv_source_mapping(6, 2);
    assert_eq!(mapping, vec![0, 0, 2, 2, 4, 4]);
}

#[test]
fn cla_kv_source_mapping_factor_one_is_identity() {
    // share_factor=1 means every layer owns its own KV (no sharing).
    let mapping = ModelConfig::build_cla_kv_source_mapping(4, 1);
    assert_eq!(mapping, vec![0, 1, 2, 3]);
}

#[test]
fn cla_kv_source_mapping_factor_equals_num_layers() {
    // Only layer 0 owns; all others share it.
    let mapping = ModelConfig::build_cla_kv_source_mapping(5, 5);
    assert_eq!(mapping, vec![0, 0, 0, 0, 0]);
}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --lib cla_kv_source_mapping -- --nocapture`
Expected: FAIL to compile — `build_cla_kv_source_mapping` doesn't exist yet.

- [ ] **Step 3: Implement the function**

Add to `impl ModelConfig` in `src/model/config.rs`, next to
`build_kv_source_mapping`:

```rust
    /// Build the CLA (cross-layer attention) KV-source mapping: every
    /// `cla_share_factor`-th layer (starting at 0) owns its own KV cache
    /// slot; the layers in between reuse the most recent owning layer's
    /// slot instead of projecting new K/V. `cla_share_factor <= 1` means no
    /// sharing (identity mapping).
    pub fn build_cla_kv_source_mapping(num_layers: usize, cla_share_factor: usize) -> Vec<usize> {
        if cla_share_factor <= 1 {
            return (0..num_layers).collect();
        }
        (0..num_layers)
            .map(|i| i - (i % cla_share_factor))
            .collect()
    }
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test --lib cla_kv_source_mapping -- --nocapture`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/model/config.rs
git commit -m "LR: feat(model): CLA cross-layer KV-source mapping builder

Co-Authored-By: Claude Sonnet 5 <noreply@anthropic.com>"
```

---

### Task 4: GGUF loader — NTK-alpha RoPE, CLA wiring, QK-norm-after-RoPE gate

**Files:**
- Modify: `src/model/loader.rs:167-247` (`parse_config`, RoPE + `Ok(config)` region), `src/model/loader.rs` (`load_full_attention`, near the existing `arch.uses_qk_norm()` block and `set_rope_partial_at_end` call)
- Test: `src/model/loader.rs`'s inline `mod tests` (using the existing `MockSource` pattern)

- [ ] **Step 1: Write the failing test for NTK-alpha rescale**

`parse_config` takes a real `GgufFile`, which is awkward to construct in a
unit test. Instead, extract the NTK-alpha rescale into a small standalone
pure function first (testable in isolation), then wire it into
`parse_config`. Add to `src/model/loader.rs`'s test module:

```rust
#[test]
fn hunyuan_ntk_alpha_rescale_matches_dynamic_ntk_formula() {
    // Hunyuan-7B: rope_theta=10000, alpha=1000, head_dim=128.
    // base = base * alpha^(dim / (dim - 2))
    let rescaled = hunyuan_ntk_alpha_freq_base(10000.0, 1000.0, 128);
    let expected = 10000.0_f32 * 1000.0_f32.powf(128.0 / 126.0);
    assert!((rescaled - expected).abs() < 1.0, "got {rescaled}, expected {expected}");
}

#[test]
fn hunyuan_ntk_alpha_rescale_is_noop_at_alpha_one() {
    assert_eq!(hunyuan_ntk_alpha_freq_base(10000.0, 1.0, 128), 10000.0);
}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --lib hunyuan_ntk_alpha -- --nocapture`
Expected: FAIL to compile — `hunyuan_ntk_alpha_freq_base` doesn't exist yet.

- [ ] **Step 3: Add the standalone rescale function**

Add near the top of `src/model/loader.rs`, outside `impl ModelLoader` (a
free function, alongside other free helper functions in the file):

```rust
/// Hunyuan's "dynamic" RoPE scaling is NTK-alpha rescaling of the RoPE base,
/// NOT YaRN despite the shared config field names (`beta_fast`/`beta_slow`/
/// `mscale` are present in Hunyuan's config.json but unused by its
/// `HunYuanDynamicNTKAlphaRotaryEmbedding` — confirmed against the actual
/// modeling source). `alpha == 1.0` is a no-op.
fn hunyuan_ntk_alpha_freq_base(base: f32, alpha: f32, head_dim: usize) -> f32 {
    base * alpha.powf(head_dim as f32 / (head_dim as f32 - 2.0))
}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test --lib hunyuan_ntk_alpha -- --nocapture`
Expected: PASS

- [ ] **Step 5: Wire the rescale and CLA mapping into `parse_config`**

In `src/model/loader.rs`, the `RopeConfig` literal is built starting at line
237 (`let rope_config = RopeConfig { freq_base, ... };`). Change the
`freq_base` computation immediately before it — currently:

```rust
        let freq_base = get_f32_or(&format!("{}.rope.freq_base", arch), 10000.0);
        let freq_scale = get_f32_or(&format!("{}.rope.scale_linear", arch), 1.0);
```

becomes:

```rust
        let mut freq_base = get_f32_or(&format!("{}.rope.freq_base", arch), 10000.0);
        let freq_scale = get_f32_or(&format!("{}.rope.scale_linear", arch), 1.0);

        // Hunyuan NTK-alpha RoPE rescale (v1 dense/MoE only — Hy3 uses plain RoPE).
        if matches!(architecture, Architecture::HunyuanDense | Architecture::HunyuanMoe) {
            let alpha = get_f32_or(&format!("{}.rope.scaling.alpha", arch), 1.0);
            if alpha != 1.0 {
                freq_base = hunyuan_ntk_alpha_freq_base(freq_base, alpha, head_dim);
            }
        }
```

(This must come after `head_dim` is computed, which happens earlier in the
function at the `let (num_heads, num_kv_heads, head_dim) = ...` block — the
existing `rope_n_dims`/`mrope_sections` computations already sit between
that and the `RopeConfig` literal, so this new block slots in right next to
them, before line 237.)

Then, in the same function, find the Gemma 4 shared-KV block (currently
around `src/model/loader.rs:462-470`, the `if shared_layers > 0 {
config.kv_source_layer = Some(ModelConfig::build_kv_source_mapping(...)); }`
inside the `if let Some(ref layer_configs) = ...` block guarded by
`architecture.has_heterogeneous_attention()`). Add a sibling branch after
that whole `if` block closes (still before `Ok(config)` at line 476):

```rust
        // Hunyuan CLA: cross-layer KV sharing (v1 dense/MoE only).
        if matches!(architecture, Architecture::HunyuanDense | Architecture::HunyuanMoe) {
            let cla_share_factor =
                get_u32(&format!("{}.attention.cla_share_factor", arch)).unwrap_or(1) as usize;
            if cla_share_factor > 1 {
                config.kv_source_layer = Some(ModelConfig::build_cla_kv_source_mapping(
                    config.num_layers,
                    cla_share_factor,
                ));
            }
        }
```

- [ ] **Step 6: Wire `qk_norm_after_rope` in `load_full_attention`**

In `load_full_attention` (same file), find the existing pattern that gates a
setter on architecture right after the `attention.set_qk_norms(...)` block:

```rust
    // Qwen3Next/Qwen35Moe use [nope | rope] layout; all others use [rope | nope]
    if matches!(arch, Architecture::Qwen3Next | Architecture::Qwen35Moe) {
        attention.set_rope_partial_at_end(true);
    }
```

Add immediately after it:

```rust
    // Hunyuan applies per-head QK-norm AFTER RoPE (Qwen3-style is before).
    if matches!(arch, Architecture::HunyuanDense | Architecture::HunyuanMoe) {
        attention.set_qk_norm_after_rope(true);
    }
```

- [ ] **Step 7: Write a `MockSource`-based test for the CLA wiring**

Add to `src/model/loader.rs`'s test module, following the exact pattern of
`test_load_full_attention_aliases_v_to_k_when_v_absent`:

```rust
#[test]
fn test_load_full_attention_sets_qk_norm_after_rope_for_hunyuan() {
    let hidden = 64usize;
    let num_heads = 4usize;
    let kv_heads = 4usize;
    let head_dim = 16usize;

    let mut tensors = HashMap::new();
    tensors.insert(
        "blk.0.attn_q.weight".to_string(),
        Tensor::zeros(vec![hidden, num_heads * head_dim], DType::F32),
    );
    tensors.insert(
        "blk.0.attn_k.weight".to_string(),
        Tensor::zeros(vec![hidden, kv_heads * head_dim], DType::F32),
    );
    tensors.insert(
        "blk.0.attn_v.weight".to_string(),
        Tensor::zeros(vec![hidden, kv_heads * head_dim], DType::F32),
    );
    tensors.insert(
        "blk.0.attn_output.weight".to_string(),
        Tensor::zeros(vec![num_heads * head_dim, hidden], DType::F32),
    );

    let mut config = ModelConfig::default();
    config.num_heads = num_heads;
    config.num_kv_heads = kv_heads;
    config.head_dim = head_dim;
    config.key_length = head_dim;
    config.value_length = head_dim;
    config.hidden_size = hidden;

    let source = MockSource {
        tensors,
        config,
        arch: Architecture::HunyuanDense,
    };

    let attn = load_full_attention(
        &source,
        0,
        source.tensors.get("blk.0.attn_q.weight").unwrap().clone(),
    )
    .unwrap();

    assert!(attn.qk_norm_after_rope, "HunyuanDense must set qk_norm_after_rope");
}
```

- [ ] **Step 8: Run the new test and the full loader test suite**

Run: `cargo test --lib test_load_full_attention_sets_qk_norm_after_rope_for_hunyuan model::loader:: -- --nocapture`
Expected: all PASS

- [ ] **Step 9: Commit**

```bash
git add src/model/loader.rs
git commit -m "$(cat <<'EOF'
LR: feat(gguf): Hunyuan NTK-alpha RoPE, CLA, and QK-norm-after-RoPE wiring

Wires the three Hunyuan-specific attention behaviors into the generic
GGUF config parser and attention loader: NTK-alpha RoPE base rescale,
CLA cross-layer KV-source mapping, and post-RoPE QK normalization.
EOF
)"
```

---

### Task 5: SafeTensors config — Hunyuan `model_type`, NTK-alpha, CLA

**Files:**
- Modify: `src/model/hf_config.rs` (struct fields, `architecture()`, `to_model_config()`)
- Test: `src/model/hf_config.rs`'s inline test module

- [ ] **Step 1: Write the failing config fixture test**

Add near the other trimmed-config test fixtures (e.g. `V2_LITE_CONFIG`) in
`src/model/hf_config.rs`'s test module:

```rust
/// Trimmed real tencent/Hunyuan-7B-Instruct config.json.
const HUNYUAN_7B_DENSE_CONFIG: &str = r#"{
    "architectures": ["HunYuanDenseV1ForCausalLM"],
    "model_type": "hunyuan_v1_dense",
    "hidden_size": 4096,
    "intermediate_size": 14336,
    "num_hidden_layers": 32,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "attention_head_dim": 128,
    "max_position_embeddings": 32768,
    "rms_norm_eps": 1e-05,
    "rope_theta": 10000.0,
    "vocab_size": 128167,
    "tie_word_embeddings": true,
    "use_qk_norm": true,
    "use_cla": true,
    "cla_share_factor": 2,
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
fn hunyuan_7b_dense_detects_architecture_and_config() {
    let config = HfConfig::from_json(HUNYUAN_7B_DENSE_CONFIG).unwrap();
    assert_eq!(config.architecture(), Architecture::HunyuanDense);

    let model_config = config.to_model_config().unwrap();
    assert_eq!(model_config.hidden_size, 4096);
    assert_eq!(model_config.num_layers, 32);
    assert_eq!(model_config.num_heads, 32);
    assert_eq!(model_config.num_kv_heads, 8);
    assert_eq!(model_config.tie_word_embeddings, true);

    // NTK-alpha: base = 10000 * 1000^(128/126), rescaled since alpha != 1.0.
    let expected_base = 10000.0_f32 * 1000.0_f32.powf(128.0 / 126.0);
    assert!(
        (model_config.rope_config.freq_base - expected_base).abs() < 1.0,
        "got {}, expected {}",
        model_config.rope_config.freq_base,
        expected_base
    );

    // CLA: cla_share_factor=2 over 32 layers -> even layers own, odd layers share.
    let kv_source = model_config.kv_source_layer.expect("CLA mapping must be set");
    assert_eq!(kv_source[0], 0);
    assert_eq!(kv_source[1], 0);
    assert_eq!(kv_source[2], 2);
    assert_eq!(kv_source[3], 2);
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --lib hunyuan_7b_dense_detects_architecture_and_config -- --nocapture`
Expected: FAIL — `Architecture::HunyuanDense` not returned (currently
`Unknown`), and the new `HfConfig` fields don't exist yet (compile error).

- [ ] **Step 3: Add new fields to `HfConfig` and `RopeScalingConfig`**

In `src/model/hf_config.rs`, add to `RopeScalingConfig` (next to `mscale_all_dim`):

```rust
    /// NTK-alpha scaling factor (Hunyuan `dynamic` rope_scaling.alpha).
    /// Distinct from YaRN's `factor` — this rescales the RoPE base directly.
    #[serde(default)]
    pub alpha: Option<f32>,
```

Add to `HfConfig` (next to the DeepSeek MoE fields, or any convenient spot —
these are independent, ungrouped fields):

```rust
    /// Hunyuan CLA: number of layers per KV-owning group (e.g. 2 = every
    /// other layer owns its KV; the rest reuse it).
    #[serde(default)]
    pub cla_share_factor: Option<usize>,
```

- [ ] **Step 4: Add the `hunyuan_v1_dense` architecture arm**

In `src/model/hf_config.rs`'s `architecture()` method (around line 313),
add before the trailing `_ => Architecture::Unknown` arm:

```rust
            Some("hunyuan_v1_dense") => Architecture::HunyuanDense,
```

- [ ] **Step 5: Wire NTK-alpha and CLA into `to_model_config`**

In `to_model_config`, the `freq_base`/`rope_config` computation starts around
line 368. Change:

```rust
        let freq_base = self.rope_theta.unwrap_or(10000.0);
```

to:

```rust
        let mut freq_base = self.rope_theta.unwrap_or(10000.0);
```

Then, immediately after the `rope_config` `let` binding is fully built and
before the final `let mut config = ModelConfig { ... };` literal (i.e. right
after the `original_max_position_embeddings`/`yarn_*` locals are computed,
same region as lines 368-410), insert the Hunyuan NTK-alpha rescale — but
since `rope_config` captures `freq_base` by value in its literal, do the
rescale before constructing `rope_config`:

```rust
        // Hunyuan NTK-alpha RoPE rescale (v1 dense/MoE only).
        if matches!(architecture, Architecture::HunyuanDense | Architecture::HunyuanMoe) {
            let alpha = self.rope_scaling.as_ref().and_then(|s| s.alpha).unwrap_or(1.0);
            if alpha != 1.0 {
                freq_base = freq_base * alpha.powf(head_dim as f32 / (head_dim as f32 - 2.0));
            }
        }
```

(Place this directly above the existing `let rope_config = RopeConfig { ...
};` literal at line 428, so `freq_base` is already rescaled when captured.)

Then, after the final `config` is built (same location as the existing
Gemma-4 `sliding_window_pattern` post-construction block, i.e. right after
that whole `if let Some(ref pattern) = ...` block closes, still before
`Ok(config)`), add:

```rust
        // Hunyuan CLA: cross-layer KV sharing (v1 dense/MoE only).
        if matches!(architecture, Architecture::HunyuanDense | Architecture::HunyuanMoe)
            && let Some(cla_share_factor) = self.cla_share_factor
            && cla_share_factor > 1
        {
            config.kv_source_layer = Some(ModelConfig::build_cla_kv_source_mapping(
                config.num_layers,
                cla_share_factor,
            ));
        }
```

- [ ] **Step 6: Run test to verify it passes**

Run: `cargo test --lib hunyuan_7b_dense_detects_architecture_and_config -- --nocapture`
Expected: PASS

- [ ] **Step 7: Run the full hf_config.rs test suite to check for regressions**

Run: `cargo test --lib model::hf_config::`
Expected: all PASS

- [ ] **Step 8: Commit**

```bash
git add src/model/hf_config.rs
git commit -m "$(cat <<'EOF'
LR: feat(model): hunyuan_v1_dense HF config detection + NTK-alpha/CLA

Adds tencent/Hunyuan-7B-Instruct's model_type to architecture detection
and wires its NTK-alpha RoPE rescale and CLA KV-sharing into
HfConfig::to_model_config, mirroring the GGUF-path wiring.
EOF
)"
```

---

### Task 6: SafeTensors tensor naming — `query_layernorm`/`key_layernorm`

**Files:**
- Modify: `src/safetensors/names.rs:117-165` (`map_hf_to_internal`, layer-suffix match)
- Test: `src/safetensors/names.rs`'s inline test module

Hunyuan's HF checkpoint names its per-head QK-norm weights
`self_attn.query_layernorm.weight`/`self_attn.key_layernorm.weight` (per
`modeling_hunyuan.py`), not `self_attn.q_norm.weight`/`k_norm.weight` like
Qwen3 (already handled). Everything else in Hunyuan-Dense's naming
(`embed_tokens`, `norm`, `lm_head`, `self_attn.{q,k,v,o}_proj`,
`mlp.{gate,up,down}_proj`, `input_layernorm`, `post_attention_layernorm`)
already matches the existing generic mapping — only this one pair is new.

- [ ] **Step 1: Write the failing test**

Add to `src/safetensors/names.rs`'s test module (follow the existing
`make_mapper`/`Architecture::Llama3` pattern used by nearby tests):

```rust
#[test]
fn maps_hunyuan_query_key_layernorm_to_attn_qk_norm() {
    let names = vec![
        "model.layers.0.self_attn.query_layernorm.weight".to_string(),
        "model.layers.0.self_attn.key_layernorm.weight".to_string(),
    ];
    let m = make_mapper(&names, Architecture::HunyuanDense);
    assert_eq!(
        m.to_internal("model.layers.0.self_attn.query_layernorm.weight"),
        Some("blk.0.attn_q_norm.weight")
    );
    assert_eq!(
        m.to_internal("model.layers.0.self_attn.key_layernorm.weight"),
        Some("blk.0.attn_k_norm.weight")
    );
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --lib maps_hunyuan_query_key_layernorm -- --nocapture`
Expected: FAIL — mapper returns `None` for both (unrecognized suffix).

- [ ] **Step 3: Add the match arms**

In `src/safetensors/names.rs`, inside `map_hf_to_internal`'s layer-suffix
`match` (around line 128, right next to the existing
`"self_attn.q_norm.weight" => "attn_q_norm.weight"` arm):

```rust
                "self_attn.q_norm.weight" => "attn_q_norm.weight",
                "self_attn.k_norm.weight" => "attn_k_norm.weight",
                // Hunyuan names its per-head QK-norm weights differently
                // from Qwen3's q_norm/k_norm.
                "self_attn.query_layernorm.weight" => "attn_q_norm.weight",
                "self_attn.key_layernorm.weight" => "attn_k_norm.weight",
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cargo test --lib maps_hunyuan_query_key_layernorm -- --nocapture`
Expected: PASS

- [ ] **Step 5: Run the full names.rs test suite to check for regressions**

Run: `cargo test --lib safetensors::names::`
Expected: all PASS

- [ ] **Step 6: Commit**

```bash
git add src/safetensors/names.rs
git commit -m "LR: feat(safetensors): map Hunyuan query/key_layernorm to attn qk-norm

Co-Authored-By: Claude Sonnet 5 <noreply@anthropic.com>"
```

---

### Task 7: Full workspace check

**Files:** none (verification only)

- [ ] **Step 1: Run the full test suite**

Run: `cargo test --lib`
Expected: all PASS, no regressions in any other architecture's tests.

- [ ] **Step 2: Run clippy**

Run: `cargo clippy --all-targets -- -D warnings`
Expected: no warnings (fix any that appear from the new code before
proceeding — in particular check the `too_many_arguments` lint doesn't newly
trigger on `apply_qk_norm`; if it does, add `#[allow(clippy::too_many_arguments)]`
matching the convention already used on `forward` and other multi-arg
methods in this file).

- [ ] **Step 3: Commit if anything needed fixing**

```bash
git add -A
git commit -m "LR: fix(model): clippy fixes for Hunyuan-Dense support

Co-Authored-By: Claude Sonnet 5 <noreply@anthropic.com>"
```

(Skip this commit if Step 2 was already clean.)

---

### Task 8: Runtime verification against real Hunyuan-7B weights

**Files:** none (manual verification, not code)

This is the bar the spec sets for Phase 1 — config-parsing and unit tests
passing is necessary but not sufficient; coherent generation must be
observed.

- [ ] **Step 1: Download a small Hunyuan-Dense GGUF**

```bash
huggingface-cli download bartowski/tencent_Hunyuan-7B-Instruct-GGUF \
  --include "tencent_Hunyuan-7B-Instruct-Q4_K_M.gguf" \
  --local-dir /tmp/hunyuan-7b-gguf
```

(Substitute the project's existing CLI binary/test harness for loading a
GGUF and generating — check `src/bin/` for the existing inference CLI used
to verify prior architectures, e.g. however DeepSeek/Kimi verification in
`f0e9f33`/`cdd1d8b` was run, and reuse the same invocation pattern.)

- [ ] **Step 2: Run greedy generation and confirm coherent output**

Run the project's CLI against a short prompt (e.g. "The capital of France
is") at greedy/low temperature and confirm the output is coherent English
that answers the prompt, with a clean EOS stop — same bar used for the
Kimi-VL verification in CAI-17.

- [ ] **Step 3: Download the SafeTensors release and repeat**

```bash
huggingface-cli download tencent/Hunyuan-7B-Instruct --local-dir /tmp/hunyuan-7b-hf
```

Run the same prompt through the SafeTensors loading path and confirm
matching (or near-matching, accounting for quantization in the GGUF case)
coherent output.

- [ ] **Step 4: Record the verification result**

Note the result (model, prompt, output, pass/fail) in the Phase 1 ticket
before closing it — do not close the ticket without this evidence, per the
project's verification-before-completion convention.

---

## Self-Review Notes

- **Spec coverage:** Task 1 covers spec §1.1's QK-norm-after-RoPE
  requirement; Task 3+4 cover CLA; Task 4+5 cover NTK-alpha RoPE; Task 2
  covers `uses_qk_norm()`; Task 5 covers SafeTensors config detection; Task 6
  covers SafeTensors tensor naming; Task 8 covers the spec's "coherent
  end-to-end output" bar for Phase 1. GGUF tensor naming (§1.3) needed no
  code change — it already works generically via the existing `blk.N.*`
  loader and `arch.uses_qk_norm()` (Task 2) — so there is no separate task
  for it; Task 8 is where that gets exercised end-to-end.
- **Placeholder scan:** no TBD/TODO; every code step has literal code.
- **Type consistency:** `qk_norm_after_rope: bool` field name and
  `set_qk_norm_after_rope` setter name are used identically across Tasks 1,
  4, and the Task 4 test. `build_cla_kv_source_mapping(num_layers,
  cla_share_factor) -> Vec<usize>` signature is identical across Tasks 3, 4,
  and 5.
