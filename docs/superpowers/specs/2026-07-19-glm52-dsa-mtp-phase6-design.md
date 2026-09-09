# GLM-5.2 + DSA + MTP (Streaming Phase 6) — Design

**Status:** Design (approved for planning)
**Date:** 2026-07-19
**Depends on:** phases 1–5 (streaming engine, SafeTensors streaming, learning cache, async prefetch + batch-union, CUDA hybrid VRAM tier), all merged.
**Parent spec:** `docs/superpowers/specs/2026-07-13-expert-weight-streaming-design.md` §4 (GLM enablement) + §5 (MTP).

## Clean-room note

Designed from the published GLM-5.2 `config.json` (`zai-org/GLM-5.2`), the
GLM-5.2 / DeepSeek-V3.2 model cards' description of DSA ("lightning
indexer" sparse attention), the DeepSeek-V2/V3 MLA + MoE machinery already
implemented in this crate, and GGUF inspection of the downloaded quant. No
inference-engine source is consulted (per `.claude/CLAUDE.md`).

## Goal

Run **GLM-5.2 (744B, `GlmMoeDsaForCausalLM`)** end-to-end on this engine —
CPU for the correctness oracle and CUDA (streamed on a 24 GB RTX 4090 via
the phase-5 hybrid tier) for speed — including its new **DSA sparse
attention** and its **MTP** head. Correctness bar: **streamed-GPU ==
resident/CPU** greedy output on the same weights (GPU is not bit-identical
to CPU; unchanged).

## Target model (real config, `zai-org/GLM-5.2`)

| Group | Values |
|---|---|
| Core | hidden 6144, 78 layers, vocab 154880, 64 heads, bf16, ctx 1,048,576 |
| MLA | `q_lora_rank` 2048, `kv_lora_rank` 512, `qk_nope_head_dim` 192, `qk_rope_head_dim` 64, `qk_head_dim` 256, `v_head_dim` 256, `rope_interleave` true |
| MoE | `n_routed_experts` 256, `num_experts_per_tok` 8, `n_shared_experts` 1, `moe_intermediate_size` 2048, dense `intermediate_size` 12288, `first_k_dense_replace` 3, `scoring_func` sigmoid, `topk_method` noaux_tc, `norm_topk_prob` true, `routed_scaling_factor` 2.5, `n_group`/`topk_group` 1 (no group routing) |
| DSA | `index_n_heads` 32, `index_head_dim` 128, `index_topk` 2048, `index_topk_freq` 4, `index_skip_topk_offset` 3, `indexer_rope_interleave` true, per-layer `indexer_types` (`full` on every 4th layer, `shared` otherwise), `index_share_for_mtp_iteration` true |
| MTP | `num_nextn_predict_layers` 1 |

Reference/parity artifact: `unsloth/GLM-5.2-GGUF` **Q8_0** (~800 GB, 17
shards; near-lossless, all quant types supported by our loader — the
smaller `UD-*` tiers embed unsupported IQ1_S/IQ1_M and are excluded).
Downloading to `/home/joseph/models/GLM-5.2-Q8_0`.

## What already exists vs. what's new

**Reused verbatim:** `MlaLayer`/`MlaKvCache` (MLA attention + compressed KV),
`deepseek_moe.rs` (sigmoid `noaux_tc` routing, shared expert, per-expert
correction bias, top-k norm, routed scaling), `first_k_dense_replace`
handling, the phases-1–5 `ExpertStore`/VRAM streaming, and the DeepSeek MTP
speculative loop in `speculative.rs`.

**New:**
1. `Architecture::GlmMoeDsa` + config mapping (`glm_moe_dsa` model_type,
   `GlmMoeDsaForCausalLM` architecture string; GGUF metadata keys).
2. A thin `model/glm.rs` `GlmModel` that owns GLM config + DSA wiring +
   `rope_interleave`, delegating MLA/MoE to the shared code.
3. `model/attn_indexer.rs`: the DSA lightning indexer + top-k selection +
   gathered attention, with full/shared indexer sharing.
4. CUDA kernels for the DSA path, folded into the phase-5 fused GPU forward
   generalized for GLM.
5. GLM MTP: load the nextn head, run the draft/verify loop reusing DeepSeek
   MTP mechanics, sharing the DSA selection across draft iterations.

## Component: architecture + config mapping

- Add `Architecture::GlmMoeDsa`; detect `glm_moe_dsa` / `GlmMoeDsaForCausalLM`
  (SafeTensors) and the equivalent GGUF `general.architecture`.
- Map into the internal `ModelConfig` + `MlaConfig` + MoE config. The
  DeepSeek path already carries every field except the DSA block; add a
  `DsaConfig { index_n_heads, index_head_dim, index_topk, index_topk_freq,
  index_skip_topk_offset, rope_interleave, layer_types: Vec<IndexerType> }`
  where `IndexerType ∈ {Full, Shared}`.
- GGUF metadata keys (exact spellings pinned during 6a by inspecting the
  downloaded Q8_0 with `llama-rs-inspect metadata`): `glm.*`-namespaced
  equivalents of the config fields; indexer tensor names likewise pinned by
  a tensor dump.
- Tunables: `--dsa-topk N` (default = model metadata value, else 2048),
  `--dsa off` (force dense; documented as non-parity for `seq_len > topk`).

## Component: DSA sparse attention (`model/attn_indexer.rs`)

DSA replaces dense attention on GLM layers to keep long-context attention
cost sub-quadratic. Per query position `t`:

1. **Lightning indexer.** A lightweight scorer with `index_n_heads` (32)
   heads of `index_head_dim` (128): project the current hidden into indexer
   query/key spaces (interleaved RoPE per `indexer_rope_interleave`), and
   score every causal key `s ≤ t` as the indexer query·key dot (summed/
   reduced across index heads). Exact reduction/normalization pinned in 6b
   from the config semantics + model card; unit-tested against
   hand-computed values on the synthetic fixture.
2. **Top-k selection.** Keep the top `index_topk` (2048) keys by score for
   query `t` (all keys when `t+1 ≤ topk`). Selection indices are per query.
3. **Gather + attend.** Gather the selected keys/values from the
   MLA-compressed KV cache and run the existing MLA attention math over the
   gathered subset only.
4. **Full/shared sharing (parity-critical).** Compute a fresh indexer +
   selection only on `IndexerType::Full` layers (every 4th, per
   `index_topk_freq` and the `indexer_types` array); `Shared` layers reuse
   the most recent `Full` layer's selection. Recomputing per layer would
   select different keys and **diverge from the reference** — sharing is
   required, not an optimization.
5. **Bypass.** When `seq_len ≤ topk`, skip the indexer and run dense MLA
   attention. This is numerically identical (all keys selected) and is the
   test oracle (§Testing). `index_skip_topk_offset` (3) is a phase offset
   added to `first_k_dense_replace`: layers 0-2 sparsify as the dense-FFN
   prefix, then every `index_topk_freq`-th layer starting at
   `first_k_dense_replace + index_skip_topk_offset` is `Full`.

Interface: `attn_indexer` produces `Selection { per_query_key_indices }`;
attention consumes a `Selection` (or `None` = dense). The selection is
owned by the layer loop so `Full` layers publish and `Shared` layers read.

## Component: CUDA + streaming

- New kernels: indexer score, top-k selection (GPU top-k, or CPU-side
  selection over a downloaded score buffer when `topk`≪`seq_len` makes the
  transfer cheap — chosen in 6c by measurement), and gathered MLA attention
  (reuse `mla_attn` over gathered indices).
- Fold into the phase-5 `deepseek_gpu.rs` fused forward, generalized for
  GLM dims. The 256-expert VRAM streaming (LRU + heat-pin + staging ring)
  is unchanged from phase 5.
- `--dsa off` and the `seq_len ≤ topk` bypass both route to the existing
  dense `mla_attn`, so short-context GPU runs need no new kernel.

## Component: GLM MTP (`speculative.rs` extension)

- Load GLM's single nextn head (`num_nextn_predict_layers` 1).
- Draft/verify loop reuses the DeepSeek MTP mechanics: draft up to `depth`
  tokens from the MTP head, verify in one batched forward (rides
  batch-union), commit the longest accepted prefix, roll back the rest
  (position counter + KV truncation).
- `index_share_for_mtp_iteration` true → the DSA `Selection` computed for
  the verify step is reused across the MTP draft iterations (no re-index per
  draft token).
- Constraints (adopted from §5 / measured colibri findings): MTP head kept
  **≥8-bit** (the Q8_0 artifact satisfies this; loader warns/errors if the
  MTP head is <8-bit). MTP is a **warm-cache optimization** (drafts route to
  extra expert loads), so **off by default** (`--mtp <depth>`, default off)
  and measured separately warm.

## Error handling (inherits §6)

- Loader: `Result` from `get_many`; one bounded retry then fail with a clear
  error; no panics in pool threads.
- Budget floor: minimum = largest single-layer working set (top-k × largest
  expert + headroom). DSA does not raise the floor (selection buffers are
  `O(topk)`, tiny vs. an expert).
- DSA degradation: `--dsa off` and the `seq_len ≤ topk` bypass are always
  available; a selection-buffer alloc failure falls back to dense for that
  layer (advisory, never fails a generation) — dense is a correctness
  superset when it attends to all keys, so this only affects speed, and only
  above `topk` where it would change output; therefore fall back to dense
  **only** when `seq_len ≤ topk` (safe), else surface an error rather than
  silently changing output. MTP failures never affect committed output
  (verify is authoritative).

## Testing (§7 pattern)

- **Bit-identity oracle:** a tiny synthetic GLM-DSA GGUF fixture (writer);
  with `seq_len ≤ topk`, DSA output is **bit-identical** to dense MLA
  attention (proves the indexer/gather/attention plumbing is transparent
  when all keys are selected).
- **Indexer unit tests:** indexer scores and top-k selection vs.
  hand-computed values on a fixture where `seq_len > topk`, so sparsity
  actually engages and the *right* keys are selected.
- **Sharing test:** `Full`/`Shared` layers select identically within a
  4-layer group; a `Shared` layer never recomputes.
- **MoE/config parity (6a):** GLM dense+MoE forward (DSA off, short context)
  matches a reference layer-0 hidden-state dump to 6+ decimals.
- **End-to-end (6c/6d):** streamed-GPU == resident/CPU greedy on the real
  Q8_0 (few tokens); CPU == CUDA parity on the DSA path; `--mtp` output ==
  plain greedy (MTP changes speed, not output).

## Milestones (one spec, staged)

- **6a — GLM load + dense/MoE forward parity** (CPU, short context, DSA off).
  Config mapping, `GlmModel`, loader tensor-name mapping, `first_k_dense_replace`,
  shared expert. Proves the reused DeepSeek machinery on GLM dims.
- **6b — DSA on CPU.** `attn_indexer` (indexer + top-k + gather + sharing +
  bypass), `--dsa-topk`/`--dsa off`, bit-identity + indexer unit tests.
- **6c — DSA CUDA + GPU streaming.** CUDA kernels, fused-forward integration,
  runnable on the 4090 via streaming; streamed-GPU == resident/CPU.
- **6d — GLM MTP.** nextn head + speculative loop + DSA index-share across
  drafts; `--mtp` off by default; ≥8-bit head enforcement; output-identity
  test.

## Explicitly out of scope (deferred)

- FP8 (`DType::FP8E4M3`) and FP8 SafeTensors streaming (§4b) — Q8_0 GGUF is
  the phase-6 artifact.
- Offline FP8→GGUF converter (§5b).
- KV-cache persistence `--kv-save` (§5) — independent decode feature.
