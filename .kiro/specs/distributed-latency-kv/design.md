# Design — Distributed Inference Latency & KV-Cache Distribution

**Status:** Planning artifact only. No implementation is authorized by this document.
**Traces:** requirements.md (Requirements 1.1–3.3).

## 1. Overview

The distributed subsystem today is **pipeline-parallel only**: transformer layers are cut
into contiguous ranges across N shards, hidden states stream shard→shard over gRPC, and each
shard owns the complete KV cache for its own layer range. This design targets three tiers:

- **Tier 1** — model-agnostic latency & KV wins that need no new model math.
- **Tier 2** — a pipeline-parallel forward for DeepSeek V4 (currently refused).
- **Tier 3** — landing DeepSeek V4.1-Flash (forward + expert-parallel), which **already exists
  on the `feature/v41-plan*` branch stack** and needs reconciliation/merge, not reimplementation.

The guiding principle throughout: **every numeric-changing optimization ships behind a flag and
defaults to a byte-identical correctness path.** The existing CPU / per-op-CUDA forward is the oracle.

## 2. Current-state architecture (grounded)

### 2.1 Pipeline forward (the latency hot path)

`src/distributed/pipeline.rs` — `PipelineExecutor::forward(hidden, position, sequence_id)`:

```
for shard in &self.shards {           // SEQUENTIAL
    request = ForwardRequest { hidden_state: tensor_to_proto(&current_hidden), position,
                               seq_len: position+rows, sequence_id, row_selections }
    response = timeout(budget, client.forward(request)).await?   // BLOCKS on this stage
    current_hidden = tensor_from_proto(&response.hidden_state)?
    carried = selections_from_proto(response.row_selections)
}
```

Consequences (all confirmed in code):
- **N serial network round-trips per decoded token.** No overlap between stages; `&self` means
  multiple *sequences* can pipeline, but a single sequence pays `Σ(stage compute) + N RTT` per token.
- Prefill is amortized: the whole prompt goes as one `[T, hidden]` request per stage.
- Per-shard forwards serialize behind one `Arc<Mutex>` on `ShardState` (`shard.rs`).

### 2.2 Wire format

`src/distributed/tensor_transfer.rs`:

```rust
pub fn tensor_to_proto(tensor: &Tensor) -> TensorData {
    TensorData { shape, dtype: dtype_to_u32(tensor.dtype()),
                 data: tensor.data().to_vec(),   // full copy
                 name }
}
```

`tensor_from_proto` is already `dtype`-generic (reads `u32_to_dtype`, rebuilds a `Tensor`).
`split_rows`/`join_rows` in `shard.rs` assert **F32**. `MAX_MESSAGE_BYTES = 256 MiB` exists
because F32 hidden states for long prefills are large. So the wire is F32-only today, but the
decode side is already precision-generic — the constraint is purely the sender + the F32 asserts.

### 2.3 KV cache

- Standard dense cache `KVCache` (`src/model/mod.rs`), pre-allocated
  `[num_kv_heads, max_seq_len, head_dim]` per layer, GQA-sized by KV heads. Never grown.
- Distributed shards keep one cache per `sequence_id` in an LRU `SequenceTable` (`shard.rs`),
  lazily built on first appearance at position 0. **KV is already distributed by layer** across shards.
- CUDA `gpu_only.rs` keeps KV in VRAM (`gpu_k_caches`/`gpu_v_caches` `CudaSlice`).
- **Paged cache** (`src/model/paged.rs`): `PageAllocator` (free-list, 16-token blocks, CoW refcounts),
  `PagedKVPool`, `PagedSequence`, `BlockTable` — fully implemented, **used only in its own tests.**
- **KV quantization** (`KVCacheType::TurboQuant{MSE,Prod}`, `src/model/kv_turboquant.rs`): 2–3-bit
  Hadamard-rotated scalar quant; carried on CPU `InferenceContext.tq_cache`; **not on the shard/CUDA path.**
- DeepSeek MLA caches: V2/V3 `MlaKvCache` stores *expanded* per-head K/V; **V4 `MlaV4Cache`
  (`src/model/mla_v4.rs`) genuinely shrinks KV** — one shared 512-dim compressed vector per position,
  a `[window_size=128, head_dim]` ring, plus a `max_seq/ratio+1` pooled region per compressed layer.

### 2.4 Model support & refusals

- Distributed = pipeline-parallel only; `AllReduce`/`tensor_parallel_distributed.rs` is inert
  (shard `all_reduce` echoes input unreduced). `plan_assignments` rejects non-pipeline modes.
- `reject_v4_distributed` / `reject_v41_distributed` (`shard.rs`) refuse both DeepSeek models,
  mirrored at load in `engine.rs`. V4.1 has no single-node forward on `develop`
  (`DeepSeekV41Stub` → `UnsupportedArchitecture("...lands in Plan 2")`).

### 2.5 The v41 branch stack (verified via `git log develop..<branch>`)

```
develop
  └─ plan1-arch-config        (already in develop: 0 delta)
       └─ plan2-forward        V4.1 CPU forward: CSA2 attn, MoE + ExpertExecutor,
       │                       streamed experts (ExpertStore), V41 Block + engine dispatch,
       │                       rope/vocab/FFN sidecar fallbacks, IQ2_XXS dequant
       └─ plan3-expert-parallel  (⊃ plan2) ExpertService proto + EXPERT_PROTOCOL_VERSION,
       │                       ShardedExpertExecutor + RemoteExpert client (expert.rs),
       │                       expert-shard worker server + CLI (expert_shard.rs),
       │                       coordinator expert-parallel wiring + validation,
       │                       selection-order combine (bit-identical, 1f31026)
       └─ plan4-engram-dspark   (⊃ plan3) V41 engram hash tables + block wiring,
                               DSpark draft/verify (MTP), MXFP8 (E4M3 + UE8M0) decode
```

`ExpertExecutor` is a **frozen trait**; `LocalExpertExecutor` and `ShardedExpertExecutor` are two
implementations. The `spark1/2/3lama-rs` directories in the working tree are untracked full-repo
copies (not git worktrees) and must be excluded from commits and cleaned up (Req 3.3.3).

## 3. Tier 1 design — model-agnostic

### 3.1 Reduced-precision activations (Req 1.1)

**Approach.** Add a wire-precision setting to the cluster/forward config (`F32` default, `BF16`, `F16`).
Change three points only:

1. `tensor_to_proto` → `tensor_to_proto_as(tensor, wire_dtype)`: convert to the target dtype before
   `.to_vec()`. F32 keeps the current exact copy.
2. Replace the F32 `assert`s in `split_rows`/`join_rows` (`shard.rs`) with dtype-aware handling that
   accepts F32/BF16/F16 and converts to the shard's compute dtype on entry.
3. Thread `wire_dtype` through `ConfigureRequest` so both ends agree (bump `PROTOCOL_VERSION`, since a
   mixed-version cluster must not silently mismatch — the existing `Configure` version guard is the hook).

**Why safe.** `tensor_from_proto` is already dtype-generic. F32 path is byte-identical. BF16 halves
bytes; error is bounded and measured against the F32 logits oracle (Req 1.1.5). No layout/order change.

**Interaction with Tier 3.** `tensor_transfer.rs` and the proto are also touched by plan3
(`ExpertService` messages reuse `tensor_to_proto`). Sequence Tier 1.1 **after** the plan3 merge, or
land it first and let plan3 rebase onto the new signature — decided in §6.

### 3.2 Paged KV into inference (Req 1.2)

**Approach.** Introduce a `KvCacheBacking` abstraction with two implementors: `Fixed(KVCache)` (today)
and `Paged(PagedKVPool + PagedSequence)`. The shard `SequenceTable` holds a backing per sequence.
`admit` allocates a `PagedSequence` (blocks on demand) instead of a full pre-alloc. Attention
read/write goes through the backing's block-indexed accessor (`block_id*stride + head*(block*hd) + off*hd + d`,
already in `paged.rs`).

**CoW / prefix sharing.** `PageAllocator`'s atomic refcounts already support copy-on-write; expose a
`fork_prefix` on admit when a new sequence shares a known prefix. Optional in first cut (Req 1.2.3
gated on CoW enabled).

**Safety.** Default `Fixed` → identical numerics. Pool exhaustion errors loudly (Req 1.2.5).
Correctness validated by comparing paged vs fixed attention outputs (Req 1.2.6).

**Scope note.** First target the **CPU/shard** path (host `Vec<f32>` pools). CUDA paged KV (device
block pool) is a larger follow-on and is explicitly deferred to keep this tier "safe."

### 3.3 KV quantization on the shard path (Req 1.3)

**Approach.** The shard already selects a cache type via geometry at `Configure`. Extend
`ShardLayers::Dense` to carry either an f32 `KVCache` or a `TurboQuantKVCache` (from `kv_turboquant.rs`),
chosen by a `KVCacheType` field added to `ConfigureRequest`. Attention reads dequantize on read
(the engine already does this on the CPU `tq_cache` path — reuse that code).

**Safety.** `F32` default unchanged. Unsupported backend/type combos refuse at `Configure`
(Req 1.3.5) — do **not** fall back mid-inference. Report the achieved memory factor (Req 1.3.4).

**Deliberately not** wiring TurboQuant into CUDA `gpu_only` in this tier (dequant-in-kernel is a
separate effort); shard CPU path first.

### 3.4 Micro-batch pipelining (Req 1.4)

**Approach.** Add a coordinator-side `DecodeBatcher` that collects ready decode steps from distinct
sequences within a `coalesce_window` (default 0 = off, preserving single-stream latency). It packs
them into a `[B, hidden]` hidden tensor with a parallel `positions: Vec<u32>` and `sequence_ids: Vec<u64>`,
issues one `Forward` per shard, then demultiplexes rows + `carried` back to owners.

**Wire changes.** `ForwardRequest` gains repeated `positions` and `sequence_ids` (batched form);
single-sequence remains a B=1 special case. Per-row failure isolation (Req 1.4.5): the response marks
per-row status so one evicted sequence doesn't fail the batch.

**Shard side.** The MLA arm already loops row-major writing KV at `position+t`; generalize the dense
arm to accept per-row positions. Serialization behind the shard mutex is unchanged (one batched forward
per shard is still one critical section).

**Interaction.** This is the largest Tier-1 change and overlaps plan3's batching assumptions least
(plan3 is expert-parallel, orthogonal to pipeline batching). Can land independently.

## 4. Tier 2 design — DeepSeek V4 sharded forward (Req 2.1)

**Challenge.** V4's forward (`src/model/deepseek_v4.rs::run_token`) is not a plain layer stack:
- **Hyper-connections (mHC):** the residual is `hc_mult`=4 parallel streams (`MhcBlock`/`MhcHead`).
  A naive layer cut breaks stream continuity — the 4 streams must cross the shard boundary, not a
  single collapsed hidden state.
- **Hash-MoE:** early layers use a `tid2eid` table keyed by **token id**; `forward_with_token` needs
  the token id on the shard executing that layer.
- **Per-layer compress schedule** (dense/CSA/HCA) → each shard's `MlaV4Cache` must be sized per its
  own layers' ratios.

**Design.**
1. **Transport the 4 HC streams** as the wire hidden state for V4 shards: the `[T, hidden]` payload
   becomes `[T, hc_mult, hidden]` (or a documented flattened equivalent), with the `hc_head` collapse
   staying coordinator-local at the end (mirrors embedding/norm/output locality today).
2. **Thread token ids** to shards via `ForwardRequest` (add `token_ids` for hash-MoE layers; only
   populated when a shard owns a hash layer). Reuse the same field introduced for micro-batching if
   sequencing allows.
3. **Per-shard compressed cache**: each shard builds `MlaV4Cache` for its layer range only, sized by
   that range's ratios (`create_cache` logic, restricted to the range). KV stays compressed on-wire-never.
4. **Refusal preserved as default**: the sharded V4 path is opt-in (`--distributed-v4-experimental`
   or similar) until byte-identical validation vs single-node passes (Req 2.1.5); otherwise
   `reject_v4_distributed` stays.
5. **Loud refusal** for any V4 sub-feature that can't be sharded safely (Req 2.1.6).

**Relationship to Tier 3.** V4.1's expert-parallel mode (plan3) is a *different* distribution axis
(experts, not layers). Tier 2 pipeline-parallel V4 and Tier 3 expert-parallel V4.1 can coexist;
where V4.1 also wants layer-pipelining, this V4 design is the template — but V4.1's landing does NOT
depend on Tier 2.

## 5. Tier 3 design — DeepSeek V4.1 (reconcile & merge)

This tier is **merge engineering**, guided by what already exists on the branches.

### 5.1 Single-node forward (Req 3.1) — from `plan2-forward`

Merging `plan2` replaces `DeepSeekV41Stub` with the real `V41 Block + forward + engine dispatch`
(commit `00537d1`), backed by:
- `CSA2 attention` (`b3478ec`): window/compress/indexer/grouped-O.
- `V41 MoE + ExpertExecutor` (`4fb1a38`) with streamed routed experts via `ExpertStore` (`43d5dd6`).
- Robustness fallbacks: rope n_dims (`df676f9`), vocab_size (`2a29f0e`), expert FFN length
  (`f09855e`), BF16 experts through `vec_mat_q` (`9e4b471`), U32 split.count/no in GGUF (`a7b7a3b`),
  IQ2_XXS dequant (`9662a19`).

**Reconcile risks:** loader `detect_v41` and `engine.rs` dispatch already exist on `develop` (plan1);
verify the plan2 diff applies cleanly over current `develop` (it was branched from plan1). Run the
full suite to confirm no V4/dense regression (Req 3.1.4).

### 5.2 Expert-parallel distribution (Req 3.2) — from `plan3-expert-parallel`

Merging `plan3` (which contains plan2) adds:
- `ExpertService` proto + `EXPERT_PROTOCOL_VERSION` (`a7aeccd`) — independent of pipeline `PROTOCOL_VERSION`.
- `ShardedExpertExecutor` + `RemoteExpert` client (`fbcee05`, `expert.rs`): groups selected experts by
  owner, runs local range directly, RPCs remote ranges concurrently, **combines in selection order**
  for bit-identical output (`1f31026`).
- Expert-shard worker server + CLI (`0929cc8`, `expert_shard.rs`).
- Coordinator wiring + validation (`8a14942`), coordinator materializes only its local expert range
  (`6bef165`), `GetCapabilities` handshake refuses version/range mismatch before dispatch.

**Coexistence:** expert-parallel dispatches experts over `ExpertService` while the rest of the model
runs locally (or pipeline-parallel). The two protocol versions are enforced separately (Req 3.2.5).

### 5.3 Reconciliation & merge integrity (Req 3.3)

**Merge order (dependency-forced):** `plan2 → plan3`. Because plan3 ⊃ plan2 and plan4 ⊃ plan3, the
minimal path to satisfy Req 3.1 + 3.2 is **merge `plan3` (it carries plan2)**. plan4
(engram/DSpark/MTP) is **deferred** (Req 3.3.5) unless separately prioritized.

**Tier-1 vs Tier-3 file collisions.** Shared touch points: `tensor_transfer.rs`, `shard.rs`,
`pipeline.rs`, `proto/distributed.proto`, `mod.rs` (`PROTOCOL_VERSION`/`EXPERT_PROTOCOL_VERSION`,
`MAX_MESSAGE_BYTES`, `multi_thread_runtime`).

Recommended sequence (see §6): **merge `plan3` first** (large, already-validated, self-contained),
**then** layer Tier-1 changes on top, because Tier-1 edits are small and easier to rebase than the
plan3 delta is to re-derive. Tier-2 (V4 sharding) lands last.

**Working-tree hygiene:** identify `spark1lama-rs/`, `spark2lama-rs/`, `spark3lama-rs/` as untracked
strays; ensure `.gitignore`/staging never includes them (Req 3.3.3). Do not delete without user OK.

## 6. Cross-cutting sequencing (recommended)

| Order | Work | Rationale | Req |
|-------|------|-----------|-----|
| 0 | Establish latency/throughput + KV-memory benchmark harness on `develop` | Need a baseline to prove every later claim | all |
| 1 | Merge `plan3` (carries plan2) → `develop`; CI green | Largest, already validated; unblocks V4.1 (priority) | 3.1, 3.2, 3.3 |
| 2 | Tier 1.1 reduced-precision wire (rebased over plan3) | Smallest safe latency win; touches shared proto once | 1.1 |
| 3 | Tier 1.3 KV quant on shard | Independent KV-memory win | 1.3 |
| 4 | Tier 1.2 paged KV (CPU/shard) | Concurrency/prefix win; larger | 1.2 |
| 5 | Tier 1.4 micro-batch pipelining | Throughput; largest Tier-1 change | 1.4 |
| 6 | Tier 2 V4 sharded forward (opt-in) | New model-specific distributed code | 2.1 |
| 7 | (Optional) plan4 engram/DSpark/MTP | Deferred feature | 3.3.5 |

Each step gates on `cargo build && cargo clippy && cargo test --release` (Req 3.3.4) plus the
byte-identical/tolerance checks named in the relevant requirement.

## 7. Verification strategy

- **Correctness oracle:** single-node CPU (and per-op CUDA) forward. Every distributed/quantized/
  reduced-precision path is diffed against it — byte-identical where the requirement says so
  (F32 wire, paged vs fixed, selection-order expert combine), within documented tolerance otherwise
  (BF16 wire, KV quant).
- **Regression:** full `cargo test --release`; V4 and dense models must be unchanged by V4.1 merges.
- **Distributed integration:** loopback multi-shard / multi-expert-worker tests (plan3 already ships
  ephemeral-loopback fake-worker tests, `e66d0e4` — extend the pattern).
- **Perf:** the §6-step-0 harness reports tokens/s, per-token latency, RTT count, wire bytes/token,
  and KV bytes/sequence before/after each change.

## 8. Risks & mitigations

| Risk | Mitigation |
|------|------------|
| Merging plan3 conflicts with `develop` drift | Merge early (step 1) before Tier-1 edits touch the same files; CI gate |
| BF16 wire changes numerics unacceptably | Flagged, F32 default, measured tolerance, oracle diff |
| Paged KV correctness bugs vs fixed cache | Default off; direct output diff; loud pool-exhaustion |
| Micro-batching breaks per-row DSA `carried`/positions | Explicit per-row demux tests; single-stream (B=1) path unchanged |
| V4 HC-stream transport wrong | Opt-in only; byte-identical gate vs single-node or stay refused |
| Two protocol versions drift | Independent version consts, handshake refusal before dispatch |
| Untracked `spark*lama-rs` copies committed by accident | Flag for cleanup; never `git add .` |
| Scope creep into tensor parallelism | Explicitly out of scope; `AllReduce` stays inert |
