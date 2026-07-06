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

### 3.1 Architecture registration

New `Architecture::Hy3` (or similarly named) variant. GGUF arch string: no
public Hy3 GGUF exists yet (Hy3-preview is HF-only, no community
quantization found during design) — the string will be confirmed against a
real file's `general.architecture` key once one exists; provisionally
`hy3`/`hunyuan-v3` pending that confirmation. SafeTensors dispatch on
`model_type == "hy_v3"` added to the `hf_config.rs:313` match.

### 3.2 Attention block

Same GQA + `qk_norm_after_rope` attention as Phase 1, but **no CLA**
(`kv_source_layer` stays `None` — Hy3's config has no `cla_share_factor`
field at all) and **plain RoPE** (`rope_theta=11158840.0`, `rope_type:
"default"` — no `NtkAlpha` scaling variant applied).

### 3.3 MoE gating

`DeepSeekMoeConfig { scoring_func: Sigmoid, topk_method: NoauxTc, n_group: 1,
topk_group: 1, n_shared_experts: 1, routed_scaling_factor: 2.826,
first_k_dense_replace: 1, norm_topk_prob: <route_norm> }`. Requires an
`expert_routing_bias` tensor per `DeepSeekMoeLayer`'s existing `NoauxTc`
contract (`deepseek_moe.rs:100-102`) — Hy3's `moe_router_enable_expert_bias:
true` confirms this tensor exists in the checkpoint.

### 3.4 MTP layer (standalone, per DeepSeek-V3 paper convention)

New `MtpLayer` in `hunyuan.rs`:
- `input_proj: Linear` (`2 * hidden_size -> hidden_size`) combining the final
  hidden state at position `t` with `embed(token_{t+1})`.
- One `TransformerLayer` (same shape as the main decoder's layers).
- Reuses the main model's `output_norm` and `lm_head` (no separate output
  head — matches `num_nextn_predict_layers: 1` being a single extra layer,
  not a full separate model).

New `SpeculativeMode::MultiTokenPrediction` variant in `speculative.rs`
alongside `DraftModel`/`SelfSpeculative`: draft phase runs the cheap `MtpLayer`
instead of the current `SelfSpeculative` stub (which doesn't actually do
early-exit today — see the `let _ = effective_draft_layers; // will be used
when partial forward is supported` TODO at the top of
`generate_self_speculative`); verify phase runs the full 80-layer model
unchanged.

Built independently of the DeepSeek V3 MTP work landing on
`feature/CAI-18-deepseek-gguf` (per explicit decision — that branch isn't
merged to `develop` yet). Flagged as a likely future reconciliation point:
once that branch merges, `SpeculativeMode::MultiTokenPrediction` may end up
shared across both architectures rather than duplicated, but that's an
explicitly separate follow-up ticket, not blocking this one.

### 3.5 Tensor naming

SafeTensors: `model.embed_tokens`, `model.layers.N.self_attn.*` (as Phase 1,
no `query_layernorm`/`key_layernorm` naming difference expected but to be
confirmed once real Hy3 weights exist), `model.layers.N.mlp.gate.wg`,
`.expert_bias` (or similarly named correction-bias tensor — exact name TBC
against real weights), shared/routed expert tensors as Phase 2, plus
`model.mtp_layers.0.*` (or similar — exact naming TBC; no real checkpoint to
confirm against yet). `lm_head` present since `tie_word_embeddings: false`
for Hy3.

GGUF: no public quantization exists; naming will follow the same
`blk.N.*`/`{arch}.*` conventions as Phase 1/2 plus new keys for
`hy3.expert_bias` and MTP tensor names, confirmed once a real GGUF exists.

### 3.6 Testing

- Config fixture: trimmed `tencent/Hy3-preview/config.json` (already pulled
  during design — see Background).
- Unit tests for the `DeepSeekMoeConfig` values above (sigmoid scoring +
  bias + `routed_scaling_factor=2.826` combination) — largely covered by
  existing `deepseek_moe.rs` tests already exercising this exact combination
  for DeepSeek V3/Kimi K2; add a Hy3-shaped fixture case for the specific
  `n_group=1` (no grouping) path if not already covered.
- No runtime verification possible (no public weights/GGUF) — config-parse +
  unit-test correctness is the bar, matching Kimi K2.5's validation ceiling
  in CAI-17.

## Risks / open items

- Hy3 tensor and GGUF-arch-string naming is provisional throughout Phase 3 —
  there's nothing to confirm it against yet. Implementation should re-check
  against any newly published Hy3 GGUF or weight release before finalizing
  tensor-name constants.
- CLA's `skip_kv` mechanism is verified generically (Gemma sliding-window
  sharing) but not yet exercised with MoE FFN layers in between — Phase 2
  should add a test combining CLA-shared attention with an MoE (not dense)
  FFN layer to confirm the two features compose cleanly.
- MTP (Phase 3) will very likely need rework once
  `feature/CAI-18-deepseek-gguf` merges; scoped as an explicit known
  duplication, not an oversight.
