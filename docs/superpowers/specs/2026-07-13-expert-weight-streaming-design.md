# Expert Weight Streaming — Design

**Date:** 2026-07-13
**Status:** Approved design, pre-implementation
**Scope:** Umbrella spec — full integration of disk-streamed MoE inference
(colibri-style methodology) into llama-rs.

## Goal

Run very large Mixture-of-Experts models on machines with far less RAM than
the model size by keeping the dense core resident and streaming routed
experts from disk on demand, with caching, pinning, and prefetch.

**Acceptance targets (both required):**

1. **DeepSeek V3 or R1 671B** (community Q4_K split GGUF)
2. **GLM-5.2 744B** (converted via our offline converter)

Each must, on the reference box (64 GB RAM, i9-13900K/32T, RTX 4090 24 GB,
Samsung 990 PRO NVMe): load under a fixed RAM budget, generate coherent
multi-sentence completions, and produce a documented perf report (cold/warm
tok/s, cache hit rates, bytes/token from disk, CPU vs CUDA hybrid, MTP
on/off warm). **No tok/s floor** — this is a "runs the frontier model at
all" capability; speed is measured and reported, not gated.

**Hard requirement — opt-in only.** Streaming is enabled by `--streaming`
(CLI) / `StreamingConfig` (API). With it off, the load path, memory
behavior, and outputs are byte-for-byte unchanged from today. The eager
resident path is never replaced.

**Out of scope:** Vulkan/Metal/DX12 streaming tiers, training/fine-tuning,
grammar-forced speculative drafts, cross-machine KV-cache portability,
streaming of dense (non-expert) weights.

## Clean-room statement

Colibri (github.com/JustVugg/colibri) is a third-party C inference engine.
Per repo policy, **its source was not read**. This design derives from its
README/published write-ups (methodology level only), GGUF/SafeTensors
inspection via `llama-rs-inspect`, model cards/tech reports, the DeepSeek
sparse-attention paper, and first-principles reasoning. GLM-5.2 enablement
follows the same rule: inspection dumps + model card + papers only.

## Background: what exists in llama-rs today

- **mmap'd multi-shard GGUF** with zero-copy slices into the file
  (`GgufFile::tensor_data`, `src/gguf/mod.rs:220`; shards in
  `src/gguf/split.rs`). But every tensor is **copied to owned RAM** at load
  (`gguf_load_tensor`, `src/model/loader.rs:815`) and the mmap is dropped
  after `build_model()`.
- **Per-expert owned copies**: `load_moe_layer` (`loader.rs:1796`) /
  `extract_expert_tensor` (`loader.rs:1914`) and DeepSeek `split_experts`
  (`src/model/deepseek.rs:655`) slice fused 3D expert tensors into owned
  per-expert tensors.
- **Zero-copy storage variant exists**: `TensorStorage::View`
  (`src/tensor/storage.rs:7`), used by SafeTensors.
- **Quantized-direct kernels**: CPU matmul consumes K-quant blocks without
  dequantizing (`src/backend/cpu/simd.rs:923`), so streamed experts stay
  quantized end-to-end.
- **Per-token expert access**: `MoeLayer::forward` (`src/model/moe.rs:338`)
  touches only routed experts, by index.
- **Working precedent one tier up**: the CUDA DeepSeek path streams only
  active experts RAM→VRAM per token (`upload_expert_weight_to_store`,
  `src/backend/cuda/dequant_weights.rs:609`;
  `src/backend/cuda/deepseek_gpu.rs`).
- **MLA implemented** (`src/model/mla.rs`, `MlaKvCache` in `deepseek.rs`),
  DeepSeek V2/V3 validated on CPU, fused DeepSeek forward on CUDA.
- The DeepSeek V3/V4 spec (2026-04-25) rejected full-dequant-in-RAM and
  flagged 671B as "no host has the RAM" — this spec is the answer.

## Approach decision

**Chosen: explicit `ExpertStore` with owned cache buffers (Approach B),
with pure mmap Views (Approach A) as its internal bring-up milestone.**

- **A — pure mmap Views, kernel-owned caching:** minimal code, zero-copy,
  but no enforceable RAM budget (page cache is global, evicts by page),
  no home for pinning/learning cache, page-fault stalls on the compute
  thread, no staging point for CUDA or SafeTensors dequant. Kept as
  milestone 1a and as a debug mode; rejected as the final architecture.
- **B — explicit ExpertStore (chosen):** lazy expert handles; bounded
  loader pool copies expert byte ranges out of retained mmaps into owned
  buffers in a budget-accounted LRU; pinned tier above; OS page cache
  below as free L2. Deterministic budget, per-expert eviction, first-class
  metrics, natural CUDA/SafeTensors staging. Cost: one memcpy per miss —
  noise next to the disk read it accompanies.
- **C — mmap + mlock/madvise tiering:** zero-copy with explicit control,
  but RLIMIT_MEMLOCK burden, poor portability, page-granular accounting,
  and it still needs owned staging buffers for CUDA — converging on B
  anyway. Rejected.

## §1 Core streaming engine

### Configuration

`StreamingConfig` on model load options; CLI:

| Flag | Default | Meaning |
|---|---|---|
| `--streaming` | off | Master switch |
| `--streaming-budget <bytes\|%>` | ~50% of available RAM | Hard cap for RAM expert cache |
| `--streaming-io-threads <n>` | 8 | Loader pool size |
| `--streaming-cache <lru\|off>` | `lru` | `off` = View-only debug mode (1a) |
| `--streaming-pin-budget <bytes>` | remainder of budget after working-set headroom | Pinned tier size |
| `--streaming-usage-file <path>` | `<model-stem>.llrs-usage` | Routing-stats persistence |
| `--streaming-repin <n>` | 0 (off) | Max pin swaps per generation boundary |
| `--streaming-prefetch <off\|lookahead>` | off | Speculative next-layer prefetch |
| `--streaming-vram-budget <bytes>` | free VRAM after dense+KV+workspace | VRAM expert cache (CUDA hybrid) |
| `--streaming-requant <q8_0>` | off | Requant BF16 SafeTensors experts into cache |

### Retained weight source

`WeightSource` wraps the open mmaps (multi-shard `GgufFile` or SafeTensors
maps) and lives in the model as `Arc<WeightSource>` for the model's
lifetime. This is the single lifetime change versus today (mmap currently
dies after `build_model()`), and it happens only under `--streaming`.

### Lazy expert handles

In streaming mode, `load_moe_layer` / `split_experts` do not materialize
per-expert copies. Each routed expert's gate/up/down projection is recorded
as `TensorSpec { shard, offset, len, dtype, shape, name }` — offsets
computed exactly as `extract_expert_tensor` computes its copy ranges today,
minus the copy. `MoeExpert` weights become a two-variant enum:
`Resident(Tensor)` (default path, unchanged) | `Streamed(TensorSpec)`.
Dense weights, shared experts, routers, norms, embeddings are always
`Resident` (~10–16 GB quantized for both targets).

### ExpertStore

One per model, `Arc`-shared, mirroring the name-keyed `GpuWeightStore`
pattern.

- **API:** `get_many(layer, &[expert_ids]) -> Result<Vec<Arc<CachedExpert>>>`
  — the only call the forward pass makes. `CachedExpert` holds the three
  tensors ready for `vec_mat_q`.
- **Internals:** pinned map (§2) → global LRU with per-entry byte
  accounting against the budget → bounded loader pool. Misses within one
  `get_many` load in parallel; eviction pops LRU tail until under budget;
  pinned entries are never evicted.
- **Load = memcpy** of the expert's byte range from the retained mmap into
  an owned buffer; the OS page cache underneath is the implicit L2.
- **Accounting semantics:** the budget counts all live entries, including
  evicted-but-still-referenced ones (an `Arc<CachedExpert>` held by an
  in-flight forward keeps its memory alive until the last ref drops, so
  reclamation completes on ref-drop, not at eviction time). The §6 budget
  floor's headroom covers this bounded transient.
- **Stats are first-class:** hits, misses, bytes read, stall time —
  required by the acceptance perf report.

### Milestones inside phase 1

- **1a (View milestone):** `get_many` returns `TensorStorage::View`
  tensors into the mmap. No cache, no budget; the kernel does all caching.
  Proves the entire lazy plumbing end-to-end. Retained afterwards as
  `--streaming-cache off`.
- **1b:** real store — owned-buffer LRU, budget enforcement, loader pool.

### Forward integration and determinism

`MoeLayer::forward` (and the DeepSeek equivalent) changes in one place:
after routing, if experts are `Streamed`, call `get_many` with the selected
indices, then run the existing per-token expert loop on the returned
tensors. Streamed bytes are the same quantized blocks the eager path copies
at load and feed the same kernels, so **streamed CPU output is bit-identical
to resident output** — the primary correctness oracle.

## §2 Learning cache, prefetch, batch-union

### Routing statistics

`ExpertStore` keeps a per-`(layer, expert)` exponentially-decayed route
count, updated from router outputs — **committed tokens only**: routing
from rejected MTP drafts and speculative lookahead prefetch does not
update heats (it would bias pinning toward experts the model never
actually used). Persisted to the usage file at graceful
shutdown and generation boundaries; loaded at startup. Format: small
versioned binary table (header + layer×expert f32 heats), checksummed.

### Auto-pin

At load, if a usage file exists and pin budget > 0, hottest experts load
up-front into the pinned tier, warmest first, until the pin budget fills
("fill spare RAM").

### Live repin (opt-in)

At generation boundaries only: if a streamed expert's decayed session heat
exceeds the coldest pinned expert's by ≥25%, swap them; at most
`--streaming-repin` swaps per boundary (suggested 4). Hysteresis + cap
prevent thrashing.

### Deferred fetch pipeline (decode)

Within a layer, `get_many` issues all misses to the pool at once, computes
hits while misses land — I/O overlaps compute inside the layer.

### Router-lookahead prefetch (experimental)

After layer L's attention output, run layer L+1's router (tiny resident
matmul) on that hidden state and issue speculative low-priority loads for
the predicted experts (colibri measured ~72% next-layer predictability).
Mispredictions only warm the cache; correctness unaffected. Off by default;
the spec treats it as a measured optimization with a bail-out.

### Batch-union MoE

Whenever a forward covers multiple positions (prefill; MTP verification):
route all positions first, then fetch the per-layer **union of unique
selected experts** in one `get_many`, and apply each expert to every
position that routed to it. Cost drops from `positions × k` fetches to
`≤ unique experts` — the single biggest cold-start win.

The union is processed in **budget-sized chunks**, never held resident at
once: on a long prompt the per-layer union can approach the full expert
set (far above any sane budget), so `get_many` for unions streams — fetch
a chunk that fits the budget, apply each of its experts to all positions
routing to it, release, fetch the next chunk. Only one chunk is resident
at a time; the §6 budget floor (sized for the decode working set) remains
valid for prefill.

### Loader-pool priority

Two queues: **demand** (blocking the current layer) preempts
**speculative** (lookahead); speculative loads are cancellable once their
target layer routes differently.

## §3 CUDA hybrid tier

Hierarchy under `--streaming` + CUDA: NVMe → OS page cache → ExpertStore
(RAM) → **VRAM expert cache** → compute.

- **Integration point:** the existing per-token expert upload
  (`upload_expert_weight_to_store` / `DeepSeekGpuInference`) sources expert
  bytes from `ExpertStore::get_many` instead of resident model tensors.
- **Dense core placement:** dense weights, routers, shared experts, and
  MLA-compressed KV upload to VRAM at load (existing behavior). DeepSeek
  V3's dense core at Q4 (~10 GB) + MLA KV + workspace fits the 4090. If a
  dense core doesn't fit, the existing layer-split mechanism applies — no
  new placement machinery.
- **VRAM expert cache:** `GpuWeightStore` grows an LRU tier keyed
  `(layer, expert)` with `--streaming-vram-budget`; pinned-hot sub-tier fed
  by the same heat map; misses fall through to the RAM store. VRAM hits
  skip disk and H2D entirely.
- **Async upload:** in hybrid mode, a small bounded ring of page-locked
  **staging buffers** (a few hundred MB total, constant footprint) feeds a
  dedicated copy stream: cache entries stay pageable and are memcpy'd into
  a staging slot for async H2D, overlapping upload with GPU compute. The
  cache itself is never page-locked — pinning tens of GB on a shared
  64 GB desktop is unswappable and starves the system. Speculative
  prefetch may flow to VRAM at low priority.
- **Scope guard:** CUDA hybrid is specified and validated on the DeepSeek
  path. GLM-5.2 on CUDA (incl. DSA kernels) is a stretch goal; GLM
  validates on CPU first. Determinism oracle remains the CPU path (GPU is
  not bit-identical to CPU today; unchanged).

## §4 GLM-5.2 enablement + SafeTensors streaming

### GLM-5.2

Building blocks map onto existing machinery: MLA with q/kv-LoRA and partial
RoPE → `MlaLayer`/`MlaKvCache` parameterized for GLM dims; sigmoid routing
with shared experts → `deepseek_moe.rs` variants; fused 3D expert tensors →
`load_moe_layer`. `Glm4Moe`/`GlmDsa` architecture entries already exist.
Enablement = config mapping + forward assembly, verified against
`llama-rs-inspect` dumps.

**New op — DSA sparse attention:** a lightning-indexer pass scores keys per
query, selects top-k causal keys per layer (reference: top-2048); full
attention runs only over the gathered subset of the (MLA-compressed) KV
cache. Module: `attn_indexer` producing indices → gather → existing
attention math. Tunables `--dsa-topk` (default: the model's own metadata
value if present, else 2048) and `--dsa off`; when `seq_len ≤ topk`, bypass
the indexer (dense attention, zero short-context risk). CPU in-spec; CUDA port is the §3 stretch goal.

### SafeTensors streaming

Same `TensorSpec` + ExpertStore against SafeTensors mmaps (`View` already
works there — 1a nearly free). Differences owned by this spec:

1. Experts are BF16/FP8, not K-quants. BF16 feeds existing half-precision
   kernels and is the **phase-2 deliverable**. FP8 (E4M3, 128×128 block
   scales) depends on `DType::FP8E4M3` + block-scale metadata — designed
   in the DeepSeek V3/V4 spec but **not yet implemented**; it is an
   explicit dependency of FP8 streaming here and of the converter (§5),
   not an assumption. If it hasn't landed, phase 2 ships BF16-only.
2. Per-expert reads are 2–4× larger than Q4 GGUF. Honest math documented:
   **GGUF quants are the recommended streaming format**; SafeTensors is
   supported-but-slower.
3. Optional `--streaming-requant q8_0`: requantize BF16 experts into Q8_0
   as they enter the cache — halves cache footprint, speeds matmul; costs a
   one-time convert per miss and loses bit-exactness versus the eager
   SafeTensors path. Opt-in, documented.

## §5 MTP, offline converter, KV persistence

### MTP speculative decoding (`--mtp <depth>`, default off)

Both targets ship MTP heads (extra transformer block + head). Loop: draft
up to `depth` tokens greedily from the MTP head; verify all drafts in one
batched forward (rides batch-union); commit the longest accepted prefix to
KV; roll back the rest (position counter + cache truncation, extending the
existing `speculative.rs` mechanics). Requirements adopted from measured
colibri findings: **MTP head kept at ≥8-bit** (int4 MTP ≈ 0% acceptance;
converter enforces), and **MTP is a warm-cache optimization** (drafts route
to ~1.7× extra expert loads; net slower cold) — hence off by default and
measured separately warm in the perf report.

### Offline converter (`llama-rs convert --streaming-friendly`)

HF FP8 checkpoint (~756 GB) → split-GGUF K-quants without ever holding the
full checkpoint: download one shard (~5 GB, existing HF client) →
dequantize FP8 128×128 block scales → requantize (default Q4_K; MTP head
and router weights forced Q8_0) → append via existing split-GGUF writer →
delete shard → advance resumable manifest. Peak disk = output + one shard.
**Resume granularity is per output shard**: GGUF headers carry tensor
counts/offsets up front, so the one-shot writer is not resumable mid-shard;
after a crash, at most one output shard is redone. New code: FP8
block-scale dequant (shared dependency with §4) + orchestration/resume
loop. Depends on `DType::FP8E4M3` per §4.

### KV persistence (`--kv-save <path>`, default off)

Append each committed token's MLA-compressed KV rows to a versioned file.
Each fixed-size record stores **the token ID alongside its KV rows** (4
bytes/token overhead — prefix matching is impossible without the IDs);
the header carries model hash + token count; a torn tail record truncates
cleanly on load. On startup, if the model hash matches and the stored
token-ID sequence is a prefix of the new prompt's tokens, load warm and
skip that prefill prefix. Scope: CLI chat sessions, and server sessions
with **one file per session, named by session ID** under a `--kv-save`
directory. Cross-machine portability: non-goal.

## §6 Error handling

- **Loader I/O errors:** `Result` from `get_many`; one bounded retry per
  read, then fail the generation with a clear error. No panics in pool
  threads.
- **Budget floor at load:** minimum = largest single-layer working set
  (top-k × largest expert + headroom, where headroom also absorbs the
  in-flight-reference transient from §1). Below it → immediate load
  failure stating the computed minimum. Never a mid-generation deadlock —
  prefill's batch-union never needs more than the floor either, because
  unions process in budget-sized chunks (§2).
- **mmap hazards:** shard sizes validated against headers at open;
  SIGBUS-if-truncated documented; warning when streaming from network
  filesystems (local NVMe expected).
- **Graceful degradation:** VRAM cache alloc failure → RAM tier; corrupt
  usage file → start cold; KV file mismatch/torn tail → cold prefill;
  prefetch and repin are advisory and can never fail a generation.

## §7 Testing

- **Oracle — bit-identity:** tiny synthetic MoE GGUF fixture (writer
  exists); same prompt through resident and streamed paths must be
  byte-identical on CPU across cache configs: View-only (1a), full LRU,
  pathologically tiny budget (evictions every layer), pinned tier active.
  The harness pins **greedy decoding** (or a fixed sampling seed) — byte
  identity is only meaningful under deterministic sampling.
- **Unit:** `TensorSpec` offsets vs `extract_expert_tensor` copy ranges;
  LRU byte accounting + eviction order; heat decay, auto-pin selection,
  repin hysteresis; usage-file and KV-file round-trips incl. torn tail;
  batch-union dedup; FP8 block-scale dequant vs hand-computed references;
  MTP accept/rollback bookkeeping.
- **Concurrency stress:** `get_many` under rayon-parallel expert loops with
  tiny budget; no deadlocks; accounting invariants hold.
- **Bounded-memory integration:** validated small MoE (DeepSeek V2-Lite /
  Moonlight-16B) under `systemd-run --property=MemoryMax=` with tight
  budget — proves real RSS bounds, not just accounting.
- **CI:** unit + fixture tests only; model-scale tests manual.
- **Acceptance:** both target models per the Goal section; perf report
  committed to `docs/`.

## Phases

1. **Core streaming (CPU, GGUF, DeepSeek path):** retained `WeightSource`,
   `TensorSpec` handles, `MoeExpert::Streamed`, ExpertStore 1a (Views) then
   1b (LRU + budget + pool), forward integration, bit-identity tests.
2. **SafeTensors streaming backend** (+ optional Q8_0 cache requant).
3. **Learning cache:** routing stats, usage file, auto-pin, live repin.
4. **Async prefetch:** deferred pipeline, batch-union prefill,
   router-lookahead (experimental), priority queues.
5. **CUDA hybrid:** ExpertStore-sourced uploads, VRAM LRU tier, pinned host
   buffers + copy-stream overlap. DeepSeek-path validation.
6. **GLM-5.2 enablement:** config/forward assembly + DSA sparse attention
   (CPU). CUDA DSA = stretch.
7. **MTP speculative decoding** (both targets, warm-cache).
8. **Offline converter** (FP8 → split-GGUF, resumable).
9. **KV persistence** + final acceptance runs and perf report.

Each phase is independently landable behind `--streaming`; phases 1 and 6
are the critical path to the two acceptance targets (V3 needs 1; GLM needs
1+6+8).

## Risks

- **NVMe random-read reality:** cold decode is disk-bound (~11 GB/token
  cold for GLM-scale models per published colibri math). The 990 PRO is
  fast but the perf report, not optimism, settles what warm/cold tok/s we
  get. No speed floor in acceptance for exactly this reason.
- **Disk footprint:** both models (~380 GB each) must live on `/`
  (990 PRO, 3.3 TB free) — not `/home` (210 GB free) or NAS.
- **GLM-5.2 metadata unknowns:** design assumes DeepSeek-family MLA/MoE
  shapes; `llama-rs-inspect` dumps may surface surprises (e.g., indexer
  tensor layout). DSA and MTP details are pinned only after inspection.
- **64 GB shared desktop:** budget defaults must leave the machine usable;
  hence hard budget + floor validation rather than "use everything".
- **Umbrella breadth:** nine phases is a lot of surface; mitigated by each
  phase being independently landable and the flag isolating all risk.
