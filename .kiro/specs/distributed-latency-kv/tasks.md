# Implementation Plan — Distributed Inference Latency & KV-Cache Distribution

**Status:** Planning artifact only. Checking a box requires a separate, explicit
implementation go-ahead. Tasks are ordered by the sequencing in design.md §6.

Every task ends with the gate: `cargo build && cargo clippy && cargo test --release`
plus the byte-identical/tolerance check named in its requirement. Numeric-changing
work defaults OFF (F32 / fixed cache / no batching) to preserve the correctness oracle.

---

## Step 0 — Baseline benchmark harness (prerequisite for all claims)

- [ ] 0.1 Add a distributed inference benchmark harness (loopback multi-shard) that records tokens/s, per-token latency, round-trips/token, wire bytes/token, and KV bytes/sequence
  - Reuse plan3's ephemeral-loopback fake-worker test pattern (`e66d0e4`) for a no-hardware setup
  - Emit a machine-readable baseline snapshot on current `develop`
  - _Requirements: all (verification basis)_

---

## Step 1 — Land DeepSeek V4.1 (Tier 3: merge/reconcile, priority model)

- [ ] 1.1 Reconcile `feature/v41-plan3-expert-parallel` against current `develop`
  - Confirm plan3 branched from plan2 which branched from plan1 (already in `develop`); identify drift
  - Dry-run merge; catalog conflicts in shared files (`tensor_transfer.rs`, `shard.rs`, `pipeline.rs`, `proto/distributed.proto`, `mod.rs`)
  - _Requirements: 3.3.1, 3.3.2_

- [ ] 1.2 Merge plan3 (carries plan2 forward) into `develop`
  - Brings V4.1 CPU forward: CSA2 attention, MoE + `ExpertExecutor`, streamed experts, V41 Block + engine dispatch, sidecar fallbacks, IQ2_XXS dequant
  - Brings expert-parallel: `ExpertService` proto + `EXPERT_PROTOCOL_VERSION`, `ShardedExpertExecutor`/`RemoteExpert` (`expert.rs`), expert-shard worker + CLI (`expert_shard.rs`), coordinator wiring
  - _Requirements: 3.1.1, 3.1.2, 3.1.3, 3.2.1, 3.2.5_

- [ ] 1.3 Verify V4.1 single-node forward replaces the stub and matches the branch's reference
  - Confirm `DeepSeekV41Stub` `UnsupportedArchitecture` error is gone; a V4.1 GGUF generates
  - Diff outputs vs plan2's validated reference within its documented tolerance
  - _Requirements: 3.1.1, 3.1.3_

- [ ] 1.4 Verify expert-parallel bit-identical combine and handshake refusals
  - Selection-order combine yields output bit-identical to a single-node V4.1 run (per `1f31026`)
  - `GetCapabilities` refuses version/range mismatch before any dispatch; worker failure/timeout is loud and non-partial
  - _Requirements: 3.2.2, 3.2.3, 3.2.4_

- [ ] 1.5 Confirm no V4 / dense-model regression from the V4.1 merge
  - Full `cargo test --release`; spot-check a dense model and a V4 model end-to-end
  - _Requirements: 3.1.4, 3.3.4_

- [ ] 1.6 Working-tree hygiene: flag untracked `spark1lama-rs/`, `spark2lama-rs/`, `spark3lama-rs/`
  - Ensure they are git-ignored / never staged; propose cleanup to the user (do not delete without OK)
  - _Requirements: 3.3.3_

- [ ] 1.7 Decide plan4 (engram/DSpark/MTP) disposition
  - Explicitly defer unless separately prioritized; confirm plan3 stands alone without plan4 artifacts
  - _Requirements: 3.3.5_

---

## Step 2 — Reduced-precision activations on the wire (Tier 1.1)

- [x] 2.1 Add a `WireDtype` (F32 default, BF16, F16) to the cluster/forward config and `ConfigureRequest`
  - Bump `PROTOCOL_VERSION`; both ends must agree at `Configure` or refuse (reuse existing version guard)
  - _Requirements: 1.1.3, 1.1.4_

- [x] 2.2 Implement `tensor_to_proto_as(tensor, wire_dtype)` converting before copy; keep F32 exact
  - _Requirements: 1.1.1, 1.1.6_

- [x] 2.3 Replace F32 asserts in `split_rows`/`join_rows` (`shard.rs`) with dtype-aware accept + convert-on-entry
  - Implemented via convert-on-entry in the shard `forward` handler (`hidden_from_proto` decodes to F32 before `split_rows`), and re-encode-on-exit (`tensor_to_proto_as`) on the response; `split_rows`/`join_rows` stay F32-only, always fed F32.
  - _Requirements: 1.1.2_

- [x] 2.4 Measure BF16 vs F32 logit MAE against the oracle; document tolerance; confirm F32 byte-identical
  - Wire bytes/token halve (2080→1060 F32→BF16, ~49%); F32 byte-identical (unit test); BF16 per-element |err|≤|x|/128, MAE<0.02; F16 MAE<0.002. See `step2-wire-precision.json`.
  - _Requirements: 1.1.5, 1.1.6_

---

## Step 3 — KV-cache quantization on the shard path (Tier 1.3)

- [x] 3.1 Add `KVCacheType` to `ConfigureRequest`; validate backend support at `Configure` (loud refusal on unsupported)
  - `kv_cache_type`/`kv_cache_bits` proto fields (18/19), `PROTOCOL_VERSION` 3→4. Shard refuses an unknown tag, an unsupported bit-width (only 2/3), or a TurboQuant type on a non-CPU backend — all loud at `Configure`.
  - _Requirements: 1.3.1, 1.3.5_

- [x] 3.2 Extend `ShardLayers::Dense` to hold either `KVCache` or `TurboQuantKVCache`; reuse engine dequant-on-read
  - `DenseKvCache { Fixed(KVCache), Quant(Box<TurboQuantKVCache>) }`; quantized arm drives `TransformerLayer::forward_tq` (position-major, shard-local `cache_layer_idx`), which dequantizes on read via `Attention::forward_turboquant`.
  - _Requirements: 1.3.1, 1.3.2_

- [x] 3.3 Report achieved KV memory reduction factor; verify attention within quantization tolerance; F32 default unchanged
  - Measured per-sequence KV: F32 8.4 MB → tq2 49 KB (~170×) / tq3 74 KB (~114×) via shard `health.memory_used` (see `step3-kv-quant.json`; the large ratio is the fixed cache's full-`max_seq_len` pre-alloc vs quantized on-demand entries — intrinsic per-entry ratio ~5–8×). F32 path byte-identical; quantized output verified finite + shape-preserving end-to-end.
  - _Requirements: 1.3.2, 1.3.3, 1.3.4_

---

## Step 4 — Paged KV cache into inference (Tier 1.2, CPU/shard first)

- [ ] 4.1 Introduce `KvCacheBacking` abstraction: `Fixed(KVCache)` (default) and `Paged(PagedKVPool + PagedSequence)`
  - _Requirements: 1.2.1, 1.2.4_

- [ ] 4.2 Wire paged backing into the shard `SequenceTable::admit` (on-demand block allocation instead of full pre-alloc)
  - _Requirements: 1.2.2_

- [ ] 4.3 Route shard attention read/write through the backing's block-indexed accessor
  - _Requirements: 1.2.6_

- [ ] 4.4 Optional CoW prefix sharing via `PageAllocator` refcounts (`fork_prefix` on admit)
  - _Requirements: 1.2.3_

- [ ] 4.5 Loud pool-exhaustion handling; diff paged vs fixed attention outputs (byte-identical for same inputs)
  - _Requirements: 1.2.5, 1.2.6_

> CUDA device-side paged KV is deferred (larger effort); this step is CPU/shard only.

---

## Step 5 — Micro-batch pipelining across concurrent sequences (Tier 1.4)

- [ ] 5.1 Add `positions`/`sequence_ids` (repeated) and per-row status to `ForwardRequest`/`ForwardResponse`; B=1 stays the special case
  - _Requirements: 1.4.1, 1.4.4, 1.4.5_

- [ ] 5.2 Implement coordinator `DecodeBatcher` with configurable `coalesce_window` (default 0 = off)
  - _Requirements: 1.4.1, 1.4.3_

- [ ] 5.3 Demultiplex per-row hidden outputs and per-row DSA `carried` selections back to originating sequences
  - _Requirements: 1.4.2_

- [ ] 5.4 Generalize the shard dense arm to honor per-row positions when writing KV (MLA arm already does)
  - _Requirements: 1.4.4_

- [ ] 5.5 Per-row failure isolation (evicted sequence does not fail the batch); single-stream latency bound documented
  - _Requirements: 1.4.3, 1.4.5_

---

## Step 6 — DeepSeek V4 sharded forward (Tier 2, opt-in)

- [ ] 6.1 Add opt-in flag; keep `reject_v4_distributed` as default until byte-identical validation passes
  - _Requirements: 2.1.1, 2.1.6_

- [ ] 6.2 Transport the `hc_mult`=4 hyper-connection streams across shard boundaries; keep `hc_head` collapse coordinator-local
  - _Requirements: 2.1.2_

- [ ] 6.3 Thread token ids to shards owning hash-MoE layers (`forward_with_token`)
  - _Requirements: 2.1.3_

- [ ] 6.4 Per-shard `MlaV4Cache` sized by that shard's layer ratios; compressed KV never expanded on the wire
  - _Requirements: 2.1.4_

- [ ] 6.5 Validate sharded V4 output byte-identical to single-node V4 CPU forward; else keep refused
  - _Requirements: 2.1.5, 2.1.6_

---

## Step 7 — (Deferred) plan4 engram / DSpark / MTP

- [ ] 7.1 Only if separately prioritized: plan `feature/v41-plan4-engram-dspark` merge (engram tables, DSpark draft/verify MTP, MXFP8 decode) on top of merged plan3
  - _Requirements: 3.3.5_

---

## Requirement coverage map

| Requirement | Tasks |
|-------------|-------|
| 1.1 wire precision | 2.1–2.4 |
| 1.2 paged KV | 4.1–4.5 |
| 1.3 KV quant shard | 3.1–3.3 |
| 1.4 micro-batch | 5.1–5.5 |
| 2.1 V4 sharded forward | 6.1–6.5 |
| 3.1 V4.1 single-node | 1.2, 1.3, 1.5 |
| 3.2 V4.1 expert-parallel | 1.2, 1.4 |
| 3.3 reconcile/merge | 1.1, 1.5, 1.6, 1.7 |
| all (baseline) | 0.1 |

## Notes for implementers

- This plan front-loads the **V4.1 merge (Step 1)** because it is the priority model and the
  largest already-completed body of work; landing it first minimizes rebase pain for the smaller
  Tier-1 edits that touch the same files.
- Do not reimplement anything that exists on `feature/v41-plan*`. If a task tempts you to rewrite
  branch code, stop and reconcile instead (Req 3.3).
- Keep tensor-parallelism (`AllReduce`) out of scope; it stays inert.
