# Hunyuan Support (Dense, v1-MoE, Hy3)

**Date:** 2026-07-06
**Scope:** Add full inference support for Tencent's Hunyuan model family:
Hunyuan-Dense (0.5B/1.8B/4B/7B), Hunyuan-v1-MoE (A13B/Large), and Hy3
(Hunyuan 3, 295B-A21B preview). Both GGUF and SafeTensors loading paths, one
architecture per phase. Coherent end-to-end output is the bar for Dense and
v1-MoE (weights are public and runnable). Hy3 has no public weights or GGUF
yet, so its bar is config-parsing + unit-test correctness, matching how Kimi
K2.5 full-scale was validated in CAI-17.
**Out of scope:** Hy3 vision/multimodal tensors (v1-MoE's config carries ViT
fields for a VL sibling; text-only for this pass), MTP reconciliation with
the DeepSeek V3 MTP work landing separately on `feature/CAI-18-deepseek-gguf`
(built independently here per explicit decision; may get unified later),
GPU backend ops beyond whatever the generic decoder path already dispatches.

## Background

`Architecture::HunyuanMoe` / `Architecture::HunyuanDense` enum variants exist
in `src/model/architecture.rs` (GGUF arch strings `hunyuan-moe`/`hunyuan-dense`
recognized at `architecture.rs:280-281`), but no loader, attention, or FFN
code exists for either — they parse and then hit `MissingTensor`/fall through
to no-op behavior. Hy3 isn't recognized as an architecture at all.

Three distinct HF `model_type` families map onto this:

- `hunyuan_v1_dense` (Hunyuan-7B-Instruct and smaller): standard GQA decoder,
  per-head QK RMSNorm applied **after** RoPE, a cross-layer-attention (CLA)
  KV-sharing scheme, NTK-alpha RoPE scaling, dense FFN throughout.
- `hunyuan_v1_moe` (Hunyuan-A13B-Instruct, Hunyuan-Large): same attention
  block as dense, plus a softmax-gated MoE FFN (1 shared expert + 64 routed,
  top-8, no expert bias) on every layer past `moe_layer_num_skipped`.
- `hy_v3` (Hy3-preview): a newer, unrelated generation. 80 layers, 192 routed
  experts (top-8) + 1 shared, **sigmoid** gating with an aux-loss-free
  per-expert routing bias (DeepSeek-V3-style `noaux_tc`), `routed_scaling_factor
  = 2.826`, `first_k_dense_replace = 1`, plain RoPE (theta 11158840, no NTK
  scaling), no CLA, and a `num_nextn_predict_layers = 1` MTP head.

Config fixtures pulled directly from the public HF repos
(`tencent/Hunyuan-7B-Instruct`, `tencent/Hunyuan-A13B-Instruct`,
`tencent/Hy3-preview`) and modeling source (`modeling_hunyuan.py`) during
design — see field values cited throughout this doc.

## Approach

**Three-phase staged delivery, one Jira ticket each under `LR`.**

Phase 1 (Hunyuan-Dense) builds the shared attention primitives (QK-norm-after-
RoPE, CLA, NTK-alpha RoPE) against the simplest member of the family — a
plain dense decoder with real small (0.5B–7B) weights to verify against.

Phase 2 (Hunyuan-v1-MoE) adds the MoE FFN on top of Phase 1's attention block,
reusing `DeepSeekMoeLayer` for gating rather than writing a new MoE
implementation. Verifiable against Hunyuan-A13B (80B-A13B, plausibly
runnable) or at minimum config-parsing against Hunyuan-Large.

Phase 3 (Hy3) is architecturally distinct — no CLA, sigmoid+bias gating, MTP
— and gets its own phase since almost nothing except the generic decoder
shell and `DeepSeekMoeLayer` gating carries over from Phase 1/2. Includes the
standalone MTP layer + `SpeculativeMode::MultiTokenPrediction`.

Each phase lands both GGUF and SafeTensors loaders together (unlike DeepSeek,
where GGUF followed SafeTensors in a separate ticket) — the two loaders here
are small deltas on each other, not worth splitting.

## Phase 1 — Hunyuan-Dense

### 1.1 Config surface

New fields/additions in `src/model/config.rs`:

- `ModelConfig::build_cla_kv_source_mapping(num_layers: usize, cla_share_factor: usize) -> Vec<usize>`,
  alongside the existing `build_kv_source_mapping`. Owner of layer `i` is
  `i - (i % cla_share_factor)`. Feeds the *existing* `kv_source_layer` /
  `skip_kv` mechanism already consumed generically in `llama.rs:504-506` and
  `mod.rs` (used today for Gemma-family shared-KV patterns) — no new
  cache/attention plumbing needed, just a new mapping builder.
- New bool on `Attention` (`layers.rs`), e.g. `qk_norm_after_rope: bool`.
  Existing QK-norm code at `layers.rs:517-548` normalizes **before** RoPE
  (Qwen3 convention); Hunyuan's `HunYuanRMSNorm` on Q/K is applied **after**
  rotary embeddings per `modeling_hunyuan.py`. This needs a branch, not a
  replacement, since Qwen3/Qwen3Moe/etc. must keep the pre-RoPE order.
- New `RopeScalingType::NtkAlpha { alpha: f32 }`: at load time, compute
  `effective_base = rope_theta * alpha.powf(dim as f32 / (dim as f32 - 2.0))`
  once and store it as `rope_config.freq_base` — this is NOT the YaRN
  `beta_fast`/`beta_slow`/`mscale` machinery in `rope_yarn.rs` despite the HF
  config's `rope_scaling.type == "dynamic"` naming; those fields
  (`beta_fast=32, beta_slow=1, mscale=1.0, mscale_all_dim=1.0`) are present in
  the config but unused by `HunYuanDynamicNTKAlphaRotaryEmbedding` — confirmed
  from `_set_cos_sin_cache`: `base = self.base * self.scaling_alpha ** (self.dim / (self.dim - 2))`,
  no mscale term applied to cos/sin or output.

### 1.2 Model assembly

New `src/model/hunyuan.rs`: a config-driven layer builder producing
`Vec<TransformerLayer>` for `llama.rs`'s existing generic decoder runner —
**no new model-runner struct** (unlike `deepseek.rs`, which needs its own
runner because of MLA-specific caching; Hunyuan uses plain GQA, so the
generic runner already fits). Each layer: `AttentionLayer::FullAttention`
with `qk_norm_after_rope=true` and GQA (`num_key_value_heads=8`,
`num_attention_heads=32`, `head_dim=128` for 7B), `FfnLayer::Dense`.

### 1.3 Tensor naming

SafeTensors/HF (`hf_config.rs` dispatch on `model_type == "hunyuan_v1_dense"`
at the `hf_config.rs:313` match):
`model.embed_tokens`, `model.layers.N.self_attn.{q,k,v,o}_proj`,
`model.layers.N.self_attn.query_layernorm` / `.key_layernorm`,
`model.layers.N.mlp.{gate,up,down}_proj`, `model.layers.N.{input,post_attention}_layernorm`,
`model.norm`, `lm_head` (note: `tie_word_embeddings: true` for 7B — `lm_head`
may be absent and must fall back to `embed_tokens`).

GGUF: standard `blk.N.attn_{q,k,v,o}.weight`, `blk.N.attn_q_norm.weight` /
`attn_k_norm.weight` (already handled generically at `loader.rs:1221-1229`),
`blk.N.ffn_{gate,up,down}.weight`, `token_embd.weight`, `output_norm.weight`,
`output.weight`. New metadata keys: `hunyuan.attention.cla_share_factor`,
`hunyuan.rope.scaling.alpha`. No public Hunyuan-Dense GGUF metadata key dump
was accessible during design (HF's GGUF viewer needs live JS interaction);
key names follow the same `{arch}.*` convention used by every other
architecture in `loader.rs` and will be confirmed against a real downloaded
GGUF (`bartowski/tencent_Hunyuan-7B-Instruct-GGUF`) during implementation.

### 1.4 Testing

- Config fixture test: trimmed real `tencent/Hunyuan-7B-Instruct/config.json`.
- Unit tests for `build_cla_kv_source_mapping`: `cla_share_factor=1` (every
  layer owns, identity mapping), `cla_share_factor == num_layers` (only layer
  0 owns), typical `cla_share_factor=2`.
- Regression test for `qk_norm_after_rope`: hand-computed small case
  confirming norm-after-rope gives a different result than norm-before-rope
  when the RMSNorm has non-uniform learned per-channel weights (RoPE
  preserves the L2 norm the RMS scalar is computed from, but not the
  per-channel weight's interaction with rotated components — order is not a
  no-op).
- Runtime: download `tencent/Hunyuan-7B-Instruct` (or the 0.5B/1.8B for a
  faster loop) and `bartowski/tencent_Hunyuan-7B-Instruct-GGUF`, verify
  coherent greedy-decoded output on both loading paths.

## Phase 2 — Hunyuan-v1-MoE

### 2.1 MoE gating — reuse `DeepSeekMoeLayer`

Add `FfnLayer::DeepSeekMoe(super::deepseek_moe::DeepSeekMoeLayer)` to the
enum at `layers.rs:1177`, handled in `TransformerLayer`'s forward alongside
`Dense`/`NoGate`/`Moe`/`Identity`. Hunyuan-v1-MoE's gating
(`num_experts=64`, `moe_topk=8` uniform, `num_shared_expert=1`,
`norm_topk_prob=true`, no bias) maps directly onto
`DeepSeekMoeConfig { scoring_func: Softmax, topk_method: Greedy, n_group: 1,
topk_group: 1, n_shared_experts: 1, routed_scaling_factor: 1.0,
first_k_dense_replace: <moe_layer_num_skipped>, .. }` — no new MoE math,
`n_group=1`/`topk_group=1` degenerates `Greedy` to plain top-k. This is the
exact same layer type Hy3 will use in Phase 3 with different config values —
one MoE implementation for the whole Hunyuan family, not three.

`moe::MoeLayer` (generic, used by Mixtral/Qwen2Moe/Qwen3Moe/etc.) is
untouched — it doesn't support sigmoid scoring, expert bias, or
`routed_scaling_factor`, and extending it to do so would duplicate
`DeepSeekMoeLayer`'s already-tested logic rather than reuse it.

### 2.2 CLA carries over unchanged from Phase 1's attention block.

### 2.3 Tensor naming

SafeTensors: adds `model.layers.N.mlp.gate.wg` (router, shape
`[num_experts, hidden_size]`), `model.layers.N.mlp.shared_mlp.{gate,up,down}_proj`
(shared expert), `model.layers.N.mlp.experts.{E}.{gate,up,down}_proj` (routed
experts, `E` in `0..64`).

GGUF: `blk.N.ffn_gate_inp.weight` (router), `blk.N.ffn_{gate,up,down}_exps.weight`
(batched routed experts), `blk.N.ffn_{gate,up,down}_shexp.weight` (shared
expert) — same convention already used for every other MoE arch's batched
expert tensors in `loader.rs`. New metadata keys: `hunyuan.expert_count`,
`hunyuan.expert_used_count`, `hunyuan.expert_shared_count`,
`hunyuan.leading_dense_block_count`.

### 2.4 Testing

- Config fixture: trimmed `tencent/Hunyuan-A13B-Instruct/config.json`.
- Reuses Phase 1's CLA/QK-norm/NTK-alpha tests unchanged (same attention
  block).
- Runtime: Hunyuan-A13B-Instruct (80B-A13B) if the host can hold it (Q4_K_M
  GGUF is ~50GB per `bartowski/tencent_Hunyuan-A13B-Instruct-GGUF`); fall back
  to config-parse-only verification against Hunyuan-Large if not, same
  fallback pattern as Kimi K2.5 full-scale in CAI-17.

## Phase 3 — Hy3

**Revised 2026-07-06** against real released weights (`tencent/Hy3`, public
since 2026-04-23 — the design below was originally written when only
`Hy3-preview` was known and no real checkpoint existed to confirm tensor
names or the reference forward-pass logic against; that gap is now closed).
Ground truth pulled directly from the real `model.safetensors.index.json`
(fetched to the `spark` GB10 host, 47,138 tensor entries, grepped
structurally) and from `transformers`' own native `HYV3ForCausalLM`
reference implementation (`transformers/models/hy_v3/modeling_hy_v3.py`,
installed via pip on `spark` — this is the model's own reference
implementation, not a competing inference engine, so consulting it is
consistent with the clean-room policy the same way a published paper or
model card would be).

### 3.1 Architecture registration

New `Architecture::Hy3` variant. GGUF arch string: still no public Hy3 GGUF
or community quantization exists (confirmed again during this revision) —
remains provisional, to be confirmed against a real file's
`general.architecture` key once one exists. SafeTensors dispatch on
`model_type == "hy_v3"` added to the `hf_config.rs` architecture match.

### 3.2 Attention block

Same GQA attention as Phase 1/2, but with **two corrections from the
original design**:

- **QK-norm is applied BEFORE RoPE**, not after. Confirmed literally from
  `HYV3Attention.forward`: `query_states = self.q_norm(query_states)` /
  `key_states = self.k_norm(key_states)` happen, then
  `apply_rotary_pos_emb(...)` is called afterward. This is the **existing**
  Qwen3-style ordering already generic in this codebase (`qk_norm_after_rope`
  defaults to `false`) — Hy3 needs `Architecture::Hy3` added to
  `uses_qk_norm()` but does **NOT** need `set_qk_norm_after_rope(true)`
  (unlike Hunyuan-Dense/MoE, which do). Zero new attention-ordering code.
- **No CLA** (`kv_source_layer` stays `None` — Hy3's config has no
  `cla_share_factor` field at all) and **plain RoPE**
  (`rope_theta=11158840.0`, `rope_type: "default"` — no `NtkAlpha` scaling
  variant applied), as originally designed.

### 3.3 MoE gating

Confirmed literally from `HYV3MoE`/`HYV3TopKRouter.forward` (quoted from the
real reference implementation):
```python
routing_weights = torch.sigmoid(router_logits)
scores_for_choice = routing_weights + e_score_correction_bias
_, top_k_index = torch.topk(scores_for_choice, self.top_k, dim=-1, sorted=False)
top_k_weights = routing_weights.gather(1, top_k_index)          # unbiased weights
top_k_weights = top_k_weights / (top_k_weights.sum(-1, keepdim=True) + 1e-20)  # always renorm
top_k_weights = top_k_weights * self.router_scaling_factor       # scale after renorm
...
hidden_states = routed_output + self.shared_experts(hidden_states)  # plain addition
```
This is **exactly** `DeepSeekMoeLayer`'s existing `NoauxTc` + `Sigmoid` +
`norm_topk_prob=true` + `routed_scaling_factor` path, already implemented
and tested (bias affects only which experts get selected, not their
weight — confirmed identical to the V3/Kimi-K2 convention this codebase's
`deepseek_moe.rs` already encodes). Config:
`DeepSeekMoeConfig { scoring_func: Sigmoid, topk_method: NoauxTc, n_group: 1,
topk_group: 1, n_shared_experts: 1, routed_scaling_factor: 2.826,
first_k_dense_replace: 1, norm_topk_prob: true }`. `mlp_layer_types[0] ==
"dense"` (all other layers `"sparse"`) confirms layer 0 is the one dense
layer matching `first_k_dense_replace: 1`, exactly like Phase 2's
`moe_layer_num_skipped`.

### 3.4 MTP — dropped from scope

**Original design built a standalone `MtpLayer` + `SpeculativeMode::
MultiTokenPrediction`. This is now out of scope**, confirmed by reading the
real reference implementation: `HYV3Model.__init__` only builds
`config.num_hidden_layers` (80) `HYV3DecoderLayer`s; there is no MTP class,
no `enorm`/`hnorm`/`eh_proj` reference, and no `nextn`/`mtp` string anywhere
in `modeling_hy_v3.py`. The checkpoint's `model.layers.80.*` tensors
(`enorm.weight`, `hnorm.weight`, `eh_proj.weight`, `final_layernorm.weight`,
plus a full extra decoder layer's worth of attention+MoE weights) are
training-time-only auxiliary weights that even Tencent's own inference code
never loads. Implementation should simply **not attempt to load layer index
80** — only `num_hidden_layers` (80, i.e. indices 0-79) layers are part of
the model actually used for generation.

### 3.5 Tensor naming

Confirmed directly from the real `tencent/Hy3/model.safetensors.index.json`
(not guessed):

- `model.embed_tokens.weight`, `model.norm.weight`, `lm_head.weight`
  (present since `tie_word_embeddings: false`).
- Attention: `model.layers.N.self_attn.{q,k,v,o}_proj.weight`,
  `self_attn.q_norm.weight` / `self_attn.k_norm.weight` — **same naming as
  Qwen3/Phase 2's generic `q_norm`/`k_norm` arms, already handled by the
  existing generic `map_hf_to_internal`**. No `query_layernorm`/
  `key_layernorm` naming (that's Hunyuan v1-specific, confirmed NOT shared
  by Hy3) — no new tensor-name mapping needed for attention at all.
- Layer 0 (dense): `model.layers.0.mlp.{gate,up,down}_proj.weight` — plain
  dense FFN naming, already handled generically.
- Layers 1-79 (MoE): `model.layers.N.mlp.router.gate.weight` (router — new
  name, not DeepSeek's `mlp.gate.weight` nor the `mlp.gate.wg.weight` this
  design originally guessed), `model.layers.N.mlp.expert_bias` (flat name,
  not nested under `mlp.gate.*`), `model.layers.N.mlp.shared_mlp.
  {gate,up,down}_proj.weight` and `model.layers.N.mlp.experts.{E}.
  {gate,up,down}_proj.weight` — **both identical to Phase 2's Hunyuan-v1-MoE
  naming**, so `map_hunyuan_moe_expert`'s routed/shared-expert arms are
  directly reusable; only the router arm's HF-side match string needs
  updating/adding (`mlp.router.gate.weight`, not `mlp.gate.wg.weight`) plus a
  new arm for `mlp.expert_bias` → an internal name `DeepSeekMoeLayer`'s
  loader can read as the `expert_routing_bias` tensor.
- Layer 80 (MTP): exists in the checkpoint but must NOT be loaded (see 3.4).

GGUF: still no public quantization exists (re-confirmed) — naming will
follow the same `blk.N.*`/`{arch}.*` conventions as Phase 1/2, confirmed
once a real GGUF exists.

### 3.6 Testing

- Config fixture: trimmed real `tencent/Hy3/config.json` (re-fetched during
  this revision, includes the corrected field set).
- Unit tests for the `DeepSeekMoeConfig` values above (sigmoid scoring +
  bias + `routed_scaling_factor=2.826` combination) — largely covered by
  existing `deepseek_moe.rs` tests already exercising this exact combination
  for DeepSeek V3/Kimi K2.
- Runtime verification ceiling: full model (~590GB bf16 / ~295GB FP8) is
  too large even for the `spark` GB10 host (119GB unified memory) — no
  end-to-end generation is possible without a quantization/conversion
  pipeline this codebase doesn't have yet for Hy3. Verification bar is
  config-parse + real-tensor-name/shape confirmation (via the safetensors
  index, already done for this revision) — stronger than pure config-fixture
  testing (Kimi K2.5's ceiling in CAI-17) since it's checked against the
  actual real file's tensor manifest, but still short of full generation.

## Risks / open items

- Hy3's GGUF arch string remains provisional — no public GGUF exists yet
  (re-confirmed 2026-07-06). SafeTensors tensor naming is now confirmed
  against the real checkpoint (see Phase 3 revision), so only the GGUF-side
  key/tensor-name convention still needs confirmation once a GGUF exists.
- CLA's `skip_kv` mechanism is verified generically (Gemma sliding-window
  sharing) but not yet exercised with MoE FFN layers in between — Phase 2
  should add a test combining CLA-shared attention with an MoE (not dense)
  FFN layer to confirm the two features compose cleanly.
- MTP is out of scope for Phase 3 (revised 2026-07-06) — confirmed via the
  real reference implementation that inference never uses it, so this is no
  longer a risk to track.
