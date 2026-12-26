# Requirements — Distributed Inference Latency & KV-Cache Distribution

**Status:** Planning artifact only. No implementation is authorized by this document.
**Spec owner:** distributed / model teams
**Scope focus:** maximize response time (latency + throughput) for distributed inference across all supported models, distribute the KV cache, with DeepSeek V4.1-Flash as the priority model.

## Context and grounding

This spec is written against `develop` (commit at authoring: `0468888`) and reconciled
against the in-flight worktree branches:

| Branch | Contents (verified via `git log develop..<branch>`) |
|--------|------------------------------------------------------|
| `feature/v41-plan1-arch-config` | already merged into `develop` (no delta) — V4.1 enum/config/loader detection/distributed refusal |
| `feature/v41-plan2-forward` | V4.1 **CPU forward** (CSA2 attention, MoE + `ExpertExecutor`, streamed experts, block/engine dispatch, IQ2_XXS dequant) |
| `feature/v41-plan3-expert-parallel` | plan2 **plus** expert-parallel distributed mode: `ExpertService` proto, `ShardedExpertExecutor`, `expert.rs`, `expert_shard.rs`, coordinator wiring, worker CLI, bit-identical selection-order combine |
| `feature/v41-plan4-engram-dspark` | plan3 **plus** V4.1 engram tables + DSpark draft/verify (MTP), MXFP8 decode |

Branches stack: `plan2 ⊂ plan3 ⊂ plan4`. **The V4.1 forward and expert-parallel
distribution already exist as code on these branches.** Tier 3 of this spec is
therefore reconciliation/merge planning, NOT reimplementation.

Current-state facts that drive these requirements (verified in code):

- `src/distributed/pipeline.rs` `PipelineExecutor::forward` awaits each shard's
  `Forward` RPC fully before contacting the next → N serial network round-trips
  per decoded token for a single sequence.
- `src/distributed/tensor_transfer.rs` `tensor_to_proto` does
  `tensor.data().to_vec()`; `split_rows`/`join_rows` in `shard.rs` assert F32.
  Hidden states cross the wire uncompressed as F32 (reason `MAX_MESSAGE_BYTES` = 256 MiB).
- `src/model/paged.rs` (`PageAllocator`, `PagedKVPool`, `PagedSequence`, `BlockTable`)
  is fully implemented but referenced only in its own unit tests — unused by inference.
- KV quantization (`KVCacheType::TurboQuant*`, `src/model/kv_turboquant.rs`) rides on
  CPU-side `InferenceContext.tq_cache`; not exercised on the CUDA `gpu_only` or shard path.
- Distributed mode is pipeline-parallel only; `AllReduce`/`tensor_parallel_distributed.rs`
  is inert scaffolding (shard `all_reduce` echoes input unreduced).
- DeepSeek V4 and V4.1 are hard-refused in distributed mode on `develop`
  (`reject_v4_distributed` / `reject_v41_distributed` in `shard.rs`).

## Global non-negotiable constraints (apply to every requirement)

- **GGUF/llama.cpp compatibility must not break** (per AGENTS.md "Do Not").
- **Any optimization that changes numerics must offer a byte-identical fallback**
  and default to correctness. Existing CPU + per-op paths are the correctness oracle.
- **Failures are loud**: version/range/shape mismatches error and name the offending
  node/layer; never silently degrade or return partial results.
- **No new external tokenizer deps; no committing model files; no `println!`/`eprintln!`
  in library code** (use `tracing`); clippy-clean or `#[allow]` with justification.
- **Do not duplicate or fork work already implemented on `feature/v41-plan*`.**
  Where this spec's goals overlap those branches, the requirement is to reconcile/merge,
  not rebuild.

---

## Tier 1 — Model-agnostic latency & KV distribution (safe, self-contained)

### Requirement 1.1 — Reduced-precision activations on the wire

**User story:** As an operator running pipeline-parallel inference, I want hidden-state
activations transferred at reduced precision, so that per-hop network cost drops without
changing model output beyond acceptable tolerance.

#### Acceptance criteria
1. WHEN the coordinator serializes a hidden-state tensor for a `Forward` RPC THEN the system SHALL support encoding it as BF16 or F16 in addition to F32.
2. WHEN a shard receives a reduced-precision hidden state THEN the system SHALL reconstruct it via the existing `dtype`-aware `tensor_from_proto` path with no shape or ordering change.
3. WHEN the wire precision is configured THEN the system SHALL apply it symmetrically to both the coordinator→shard request and the shard→shard/coordinator response.
4. IF wire precision is unset THEN the system SHALL default to F32 (current behavior preserved).
5. WHEN reduced precision is enabled THEN measured mean absolute error of final logits against the F32 path SHALL remain within a documented tolerance, and a byte-identical F32 mode SHALL remain available.
6. WHEN F32 is selected THEN transferred bytes SHALL be unchanged from current behavior (no regression for the safe default).

### Requirement 1.2 — Paged KV cache wired into inference

**User story:** As an operator, I want the existing paged KV cache used by real inference
(single-node and distributed shards), so that a node holds more concurrent sequences in
the same memory and can share common prefixes.

#### Acceptance criteria
1. WHEN a sequence's KV cache is allocated THEN the system SHALL support a paged backing (`PagedKVPool`/`PagedSequence`) as an alternative to the fixed pre-allocated `KVCache`.
2. WHEN paged KV is active on a distributed shard THEN the shard's `SequenceTable` SHALL allocate blocks on demand instead of a full per-sequence pre-allocation.
3. WHEN two sequences share a common prefix AND copy-on-write is enabled THEN the system SHALL share prefix blocks until a write diverges.
4. IF paged KV is disabled THEN the system SHALL use the current fixed `KVCache` with identical numerics.
5. WHEN a paged block pool is exhausted THEN the system SHALL fail loudly (or evict per a defined policy) rather than corrupt cache state.
6. WHEN paged KV is enabled THEN attention read/write results SHALL match the fixed-cache path within byte-identical tolerance for the same inputs.

### Requirement 1.3 — KV-cache quantization on the shard / GPU path

**User story:** As an operator, I want KV-cache quantization available on distributed shards
and the CUDA path, so that longer contexts and more sequences fit in the same VRAM.

#### Acceptance criteria
1. WHEN a shard is configured with a `KVCacheType` of `TurboQuantMSE`/`TurboQuantProd` THEN the shard SHALL store its per-layer KV in the quantized form.
2. WHEN attention reads a quantized KV entry THEN the system SHALL dequantize on read with results within the documented quantization tolerance.
3. IF the KV type is `F32` THEN the system SHALL use the current unquantized path (default).
4. WHEN KV quantization is enabled THEN measured KV memory per sequence SHALL decrease by the documented factor (target 5–8× for 2–3-bit) and this SHALL be reported.
5. WHEN a backend does not support the requested KV quantization THEN the system SHALL refuse loudly at configure time, not silently fall back mid-inference.

### Requirement 1.4 — Micro-batch pipelining across concurrent sequences

**User story:** As an operator serving multiple concurrent requests, I want decode steps from
different in-flight sequences coalesced into a single shard forward, so that N serial
round-trips amortize into higher throughput without hurting single-request latency
beyond a bounded window.

#### Acceptance criteria
1. WHEN multiple sequences have a decode step ready within a configurable coalescing window THEN the coordinator SHALL batch them into one `[B, hidden]` `Forward` request per shard.
2. WHEN a batched forward returns THEN the system SHALL demultiplex per-row outputs (and per-row DSA `carried` selections) back to their originating sequences correctly.
3. WHEN only one sequence is in flight THEN the coalescing window SHALL not increase its latency beyond a documented bound (window may be zero for latency-sensitive single-stream).
4. WHEN sequences in a batch have different positions THEN the shard SHALL honor per-row positions when writing KV (the MLA arm already loops row-major).
5. IF a batched row fails (e.g. `SequenceEvicted`) THEN the system SHALL isolate that row's failure without failing the whole batch, and report it per-sequence.

---

## Tier 2 — DeepSeek V4 sharded forward (moderate; new distributed code)

### Requirement 2.1 — Pipeline-parallel forward for DeepSeek V4

**User story:** As an operator with a V4-Flash model too large for one node, I want to run it
pipeline-parallel, so that it fits and serves.

#### Acceptance criteria
1. WHEN a V4 model is loaded with `--distributed` THEN the system SHALL provide a sharded forward path instead of the current `reject_v4_distributed` refusal — gated behind explicit opt-in until validated.
2. WHEN V4 layers are split across shards THEN hyper-connection stream state (the `hc_mult`=4 parallel residual streams) SHALL be transported or reconstructed correctly across a shard boundary.
3. WHEN a hash-MoE layer executes on a shard THEN the token id required by `forward_with_token` SHALL be available on that shard.
4. WHEN the compressed MLA V4 KV cache is used per shard THEN each shard SHALL hold only its layers' compressed cache (ring + `max_seq/ratio+1` pooled region), never expanded per-head K/V.
5. WHEN the sharded V4 forward runs THEN its output SHALL match the single-node V4 CPU forward within byte-identical tolerance for the same input, OR the path SHALL remain refused.
6. IF any V4-specific layer feature cannot be safely sharded THEN the system SHALL refuse loudly with a message naming the feature, not silently produce wrong output.

---

## Tier 3 — DeepSeek V4.1-Flash (reconcile existing branches; priority model)

> These requirements are satisfied primarily by **merging/reconciling**
> `feature/v41-plan2-forward` → `plan3-expert-parallel` (→ `plan4` optional),
> not by new implementation. Acceptance is defined against the merged result.

### Requirement 3.1 — DeepSeek V4.1 single-node forward available on `develop`

**User story:** As a user, I want V4.1-Flash to actually generate on a single node, so that the
`DeepSeekV41Stub` error is replaced by a working forward.

#### Acceptance criteria
1. WHEN a V4.1 GGUF is loaded and generation is requested on `develop` THEN the system SHALL run the V4.1 CPU forward instead of returning `UnsupportedArchitecture("...lands in Plan 2")`.
2. WHEN V4.1 is detected THEN loader promotion (`detect_v41`) SHALL continue to distinguish V4 vs V4.1 by schedule discriminator with no regression to V4 loading.
3. WHEN V4.1 CSA2 attention, MoE routing, and streamed experts run THEN outputs SHALL match the plan2 branch's validated reference within its documented tolerance.
4. WHEN the plan2 branch is merged THEN existing V4 and dense-model behavior SHALL be unchanged (no cross-arch regression), verified by the existing test suite.

### Requirement 3.2 — DeepSeek V4.1 expert-parallel distributed inference

**User story:** As an operator, I want V4.1 MoE experts distributed across worker nodes, so that
expert compute and VRAM scale horizontally — the preferred distribution mode for this MoE model.

#### Acceptance criteria
1. WHEN V4.1 runs distributed THEN the system SHALL dispatch MoE experts across expert workers via the `ExpertService` gRPC (`DispatchExperts`/`GetCapabilities`) from the plan3 branch.
2. WHEN experts are grouped by owner THEN the coordinator SHALL run its local expert range directly and RPC the remaining ranges concurrently, combining results in **selection order** to preserve bit-identical output vs a single-node run (per plan3's `1f31026` fix).
3. WHEN a worker's version or expert range does not match the coordinator's expectation THEN the system SHALL refuse at the `GetCapabilities` handshake BEFORE any dispatch.
4. WHEN a worker fails or times out mid-dispatch THEN the system SHALL fail loudly naming the worker and layer, and SHALL NOT return a partial expert result.
5. WHEN the expert-parallel path is merged THEN it SHALL coexist with the existing pipeline-parallel path and the `EXPERT_PROTOCOL_VERSION` SHALL be enforced independently of the pipeline `PROTOCOL_VERSION`.

### Requirement 3.3 — Reconciliation and merge integrity for the v41 branch stack

**User story:** As a maintainer, I want the v41 branches merged in dependency order without losing
work or double-implementing, so that `develop` gains V4.1 cleanly.

#### Acceptance criteria
1. WHEN planning the merge THEN the system/plan SHALL respect the stack order `plan2 → plan3 → (optional plan4)` since each branch contains its predecessor.
2. WHEN a Tier-1 change (wire precision, paged KV, KV quant) touches shared files (`tensor_transfer.rs`, `shard.rs`, `pipeline.rs`, proto) THEN the plan SHALL sequence it relative to the v41 merges to minimize conflict, and SHALL document which lands first.
3. WHEN reconciliation completes THEN the untracked `spark1lama-rs/`, `spark2lama-rs/`, `spark3lama-rs/` working-tree copies SHALL be identified for cleanup and SHALL NOT be committed.
4. WHEN each branch is merged THEN CI (`cargo build`, `cargo clippy`, `cargo test --release`) SHALL pass before the next branch in the stack is merged.
5. IF plan4 (engram/DSpark/MTP) is out of scope for this cycle THEN the plan SHALL explicitly defer it and ensure plan3 merges without requiring plan4 artifacts.

---

## Out of scope (this spec)

- Implementing real tensor parallelism (the `AllReduce` scaffolding) — noted as future work only.
- Metal/DX12/Vulkan bespoke resident KV stores.
- plan4 engram/DSpark/MTP feature work beyond deciding whether to defer it.
- Any change to GGUF on-disk format.
