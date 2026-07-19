# Async Prefetch + Batch-Union (Phase 4) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Overlap expert disk I/O with compute (background loader pool +
prefetch), collapse prefill's `positions × top_k` fetches into one
per-layer union of unique experts (batch-union), and speculatively warm
the next layer's experts from the current layer's output (experimental
router-lookahead) — cutting cold-start and streaming decode latency.

**Architecture:** Spec §2 (prefetch, batch-union, loader-pool priority).
Three pieces, layered by blast radius: (1) a self-contained background
loader pool inside `ExpertStore` (std::thread workers + a two-priority
queue + epoch cancellation; reuses the heat-free `materialize_owned`
primitive so speculative loads never bump routing heat); (2) a **batched
MoE fetch path** engaged ONLY for streamed MoE layers during multi-token
prefill — the single-token per-token forward path (all resident models,
all decode) stays byte-for-byte unchanged; (3) a router-lookahead hook in
`Model::forward` that runs layer L+1's resident router on layer L's output
and issues speculative prefetches, gated off by default.

**Tech Stack:** Rust 2024, existing crates only. **No tokio** in the CPU
streaming build (feature-gated to server/rag/distributed only) — the pool
uses `std::thread` + `std::sync::{Mutex, Condvar}`. No crossbeam (not a
dependency). No new deps.

## Global Constraints

- **Bit-identity is the load-bearing guardrail** (this is the first phase
  touching shared inference code). Streamed output — decode AND prefill,
  with prefetch and batch-union ON — must be byte-identical to resident
  output, for every architecture. The existing oracles
  (`tests/streaming_bit_identity.rs`, `tests/streaming_safetensors.rs`)
  plus a new longer-prompt prefill oracle are the net.
- **The single-token per-token forward path stays unchanged.** Resident
  (non-streaming) models and all single-token decode take the exact
  pre-phase-4 code path — no reordering, no new allocations. Batch-union
  is a NEW branch engaged only when `(FfnLayer is streamed MoE) AND
  (forward covers >1 position)`.
- **Speculative loads never bump heat** (spec §2: committed tokens only).
  Prefetch uses `materialize_owned` + a heat-free insert; it never calls
  `get_many`. Verified by a stats assertion.
- **Prefetch/batch-union are advisory for correctness**: a prefetch that
  fails or is cancelled just means the demand path fetches it later; never
  fails a generation. The demand `get_many` remains the correctness path.
- Shared-budget invariant from phase 3 holds: prefetched entries live in
  the same `entries` map under the same `budget_bytes` ceiling and are
  evictable (they are NOT pinned).
- Poison-recovery convention `.unwrap_or_else(|p| p.into_inner())` on every
  lock; pool threads must never panic-propagate (catch_unwind as in
  `get_many_lru`).
- Pool shuts down cleanly on `ExpertStore` drop (no leaked threads, no hang).
- Clean room; commit prefix `LR: <type>(streaming): <subject>`; stage files
  BY NAME (never `git add -A`); never `--all-features` (pre-existing
  Windows-crate failure). Gates per task: `cargo test --lib <module>`;
  before commit `cargo test --lib`; oracle-touching tasks also run
  `cargo test --test streaming_bit_identity --test streaming_safetensors`;
  final `cargo check --features cuda`.

## File Structure

- Create: `src/model/streaming/prefetch.rs` — `LoaderPool` (workers, queue,
  epoch), `PrefetchRequest`, `Priority`
- Modify: `src/model/streaming/store.rs` — `prefetch()`/`prefetch_wait()`
  API, heat-free insert helper, pool lifecycle, `StoreStats` prefetch
  counters
- Modify: `src/model/streaming/config.rs` — `prefetch: PrefetchMode` field
  + flags
- Modify: `src/model/streaming/mod.rs` — module + re-exports
- Modify: `src/model/moe.rs` — `MoeLayer::forward_batch` (batched MoE)
- Modify: `src/model/deepseek_moe.rs` — `DeepSeekMoeLayer::forward_batch`
- Modify: `src/model/layers.rs` — `TransformerLayer` attention/ffn split
  for the batched path
- Modify: `src/model/llama.rs` — batched-prefill branch in `Model::forward`
  + lookahead hook
- Modify: `src/main.rs` — `--streaming-prefetch` flag
- Test: unit tests inline; `tests/streaming_prefetch.rs` (new integration
  oracle)
- Docs: `README.md`, `CHANGELOG.md`

---

### Task 1: Loader pool — workers, two-priority queue, epoch cancellation

**Files:**
- Create: `src/model/streaming/prefetch.rs`
- Modify: `src/model/streaming/config.rs` (add the `PrefetchMode` enum + `StreamingConfig.prefetch` field so later tasks can name them; the CLI flag + flags-fn param come in Task 3)
- Modify: `src/model/streaming/mod.rs` (`mod prefetch;` + `pub use config::PrefetchMode;` + `pub(crate) use prefetch::{LoaderPool, Priority, PrefetchRequest};`)

**Interfaces:**
- Consumes: nothing from the store yet (pure infra); `std::thread`, `std::sync::{Arc, Mutex, Condvar, atomic::AtomicU64}`
- Produces:
  - `pub enum PrefetchMode { Off, Deferred, Lookahead }` (config.rs), `Default = Off`; `StreamingConfig.prefetch: PrefetchMode` field added to the struct + its `Default` impl (all existing `..Default::default()` test literals keep compiling). NOTE: `streaming_config_from_flags` and the CLI flag are NOT touched here — Task 3 owns those; this task only makes the enum + field exist so Tasks 2/4-9 can reference `PrefetchMode`.
  - `pub(crate) enum Priority { Demand, Speculative }`
  - `pub(crate) struct PrefetchRequest { pub layer: usize, pub expert: usize, pub epoch: u64, pub priority: Priority }`
  - `pub(crate) struct LoaderPool` with:
    - `fn new(n_workers: usize, run: F) -> Self where F: Fn(usize, usize) + Send + Sync + 'static` — `run(layer, expert)` is the per-request fetch callback (Task 2 passes a closure that materializes + inserts heat-free); workers call it. Demand requests are drained before speculative.
    - `fn submit(&self, req: PrefetchRequest)` — enqueue; dedups against currently-queued + in-flight `(layer,expert)`
    - `fn bump_epoch(&self) -> u64` — increments the epoch; speculative requests with `epoch < current` are dropped by workers before running (cancellation). Demand requests ignore the epoch (never cancelled).
    - `Drop` — signals shutdown, joins all workers (no hang, no leak)

- [ ] **Step 1: Write the failing test** (in `prefetch.rs` `#[cfg(test)]`)

```rust
#[test]
fn pool_runs_demand_before_speculative_and_cancels_stale() {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};
    let order = Arc::new(Mutex::new(Vec::<(usize, usize)>::new()));
    let ran = Arc::new(AtomicU64::new(0));
    let o2 = Arc::clone(&order);
    let r2 = Arc::clone(&ran);
    // Single worker so ordering is deterministic; the callback records and counts.
    let pool = LoaderPool::new(1, move |layer, expert| {
        o2.lock().unwrap().push((layer, expert));
        r2.fetch_add(1, Ordering::SeqCst);
    });
    let epoch0 = 0;
    // Submit speculative first, then demand: demand must run first.
    pool.submit(PrefetchRequest { layer: 0, expert: 9, epoch: epoch0, priority: Priority::Speculative });
    pool.submit(PrefetchRequest { layer: 0, expert: 1, epoch: epoch0, priority: Priority::Demand });
    // Dedup: a duplicate demand for (0,1) must not run twice.
    pool.submit(PrefetchRequest { layer: 0, expert: 1, epoch: epoch0, priority: Priority::Demand });
    // Cancel the speculative one by bumping the epoch before it runs (best-effort:
    // the test asserts the pool CAN drop stale specs, using a large batch below).
    drop(pool); // joins workers
    let recorded = order.lock().unwrap().clone();
    // Demand (0,1) ran; ran exactly once for it (dedup); speculative may or may
    // not have run depending on timing, but (0,1) appears before any (0,9).
    assert!(recorded.contains(&(0, 1)));
    let pos_demand = recorded.iter().position(|&k| k == (0, 1)).unwrap();
    if let Some(pos_spec) = recorded.iter().position(|&k| k == (0, 9)) {
        assert!(pos_demand < pos_spec, "demand must precede speculative");
    }
    // dedup: (0,1) recorded at most once
    assert_eq!(recorded.iter().filter(|&&k| k == (0, 1)).count(), 1);
}

#[test]
fn pool_drops_stale_speculative_after_epoch_bump() {
    use std::sync::{Arc, Mutex};
    let ran = Arc::new(Mutex::new(Vec::<(usize, usize)>::new()));
    let r2 = Arc::clone(&ran);
    let pool = LoaderPool::new(1, move |l, e| {
        std::thread::sleep(std::time::Duration::from_millis(1));
        r2.lock().unwrap().push((l, e));
    });
    // Flood speculative at epoch 0, then bump to epoch 1: epoch-0 specs still
    // queued must be dropped, not run.
    for e in 0..50 {
        pool.submit(PrefetchRequest { layer: 0, expert: e, epoch: 0, priority: Priority::Speculative });
    }
    let _new_epoch = pool.bump_epoch(); // = 1
    drop(pool);
    // Not all 50 ran (many dropped as stale); this asserts cancellation happened.
    assert!(ran.lock().unwrap().len() < 50, "stale speculative must be dropped");
}
```

(The timing-dependent legs use `<`/best-effort assertions — deterministic
where it matters, tolerant of the scheduler where it doesn't. Do not use
`Date::now`/sleep for the ordering assertion; the single-worker dedup+order
check is deterministic.)

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --lib streaming::prefetch`
Expected: FAIL — types not found.

- [ ] **Step 3: Implement.** Structure: a shared `Mutex<PoolState>` +
`Condvar`. `PoolState { demand: VecDeque<(usize,usize)>, speculative:
VecDeque<PrefetchRequest>, queued: HashSet<(usize,usize)>, epoch:
AtomicU64 or plain u64 under the mutex, shutdown: bool }`. Workers loop:
lock, wait on condvar while both queues empty and not shutdown; pop demand
first, else pop speculative and skip-if `req.epoch < state.epoch`; remove
from `queued`; unlock; call `run(layer, expert)` (wrapped in
`catch_unwind`, ignore panic — advisory); repeat. `submit` inserts into
`queued` (dedup: return early if already queued), pushes to the right
queue, notifies one. `bump_epoch` increments under lock, returns new value.
`Drop` sets `shutdown`, `notify_all`, joins handles. Use poison-recovery on
the lock.

- [ ] **Step 4: Run tests** → PASS. Also `cargo test --lib` (no regressions; nothing wired yet).

- [ ] **Step 5: Commit**

```bash
git add src/model/streaming/prefetch.rs src/model/streaming/mod.rs
git commit -m "LR: feat(streaming): background loader pool with priority queue and epoch cancellation"
```

---

### Task 2: ExpertStore prefetch API + heat-free insert + pool lifecycle

**Files:**
- Modify: `src/model/streaming/store.rs`

**Interfaces:**
- Consumes: `LoaderPool`/`PrefetchRequest`/`Priority` (Task 1); `materialize_owned` (store.rs:1233), the insert/evict block (store.rs:1181-1214), `CacheState` (store.rs:197), `StoreStats` (store.rs:153)
- Produces:
  - `ExpertStore.pool: Option<LoaderPool>` — created in `new` ONLY when prefetch is enabled (Task 3 adds the config gate; for this task gate on a temporary `config.io_threads > 0 && cache == Lru` plus a `prefetch_enabled` bool you thread through — align with Task 3's field). The pool's `run` closure is `move |layer, expert| self_weak.upgrade().map(|s| s.fetch_and_insert_speculative(layer, expert))` — use an `Arc<ExpertStoreInner>` split OR a `Weak` back-reference so the pool closure can reach the cache without a reference cycle (document the chosen structure).
  - `StoreStats` gains `pub prefetch_hits: u64` (a demand `get_many` finding a key a prefetch already inserted) and `pub prefetch_loads: u64` (experts the pool materialized). Neither counts as a `miss`.
  - `ExpertStore::prefetch(&self, layer_idx: usize, expert_ids: &[usize], priority: Priority)` — for each id not already resident/pinned/queued, `pool.submit(...)` at the current epoch. No-op if no pool. Never bumps heat.
  - `ExpertStore::new_generation_epoch(&self) -> u64` — calls `pool.bump_epoch()` (used by the forward loop to cancel last-layer's speculative loads); no-op returning 0 without a pool.
  - private `fetch_and_insert_speculative(&self, layer, expert)` — resolve the spec, `materialize_owned`, then under the cache lock insert into `entries` reusing the SAME first-writer-wins + `evict_to_budget` logic as the demand path, but: NO heat bump, NO `misses` bump; DO `prefetch_loads += 1` and `bytes_read += disk`. If the key is already resident (raced by demand), drop the fetched Arc.
  - `get_many_lru`'s classify loop: when a key is found resident that was inserted by prefetch (track via a per-entry `from_prefetch: bool` or a `prefetched: HashSet` drained on hit), count `prefetch_hits += 1` in addition to the normal `hits += 1`. Keep it simple: a `HashSet<(usize,usize)>` on CacheState that `fetch_and_insert_speculative` adds to and the demand hit-path removes+counts.

- [ ] **Step 1: Write the failing test** (store.rs tests, `test_fixture_n(4)`)

```rust
#[test]
fn prefetch_populates_cache_without_heat_and_demand_gets_prefetch_hit() {
    let (_dir, f, specs) = test_fixture_n(4);
    let store = ExpertStore::new(
        Arc::new(WeightSource::Gguf(f)),
        StreamingConfig {
            enabled: true, cache: CacheMode::Lru, budget_bytes: Some(1 << 20),
            prefetch: PrefetchMode::Deferred, // enum + field defined in Task 1
            ..Default::default()
        },
    );
    store.register_layer(0, specs);

    store.prefetch(0, &[2, 3], crate::model::streaming::Priority::Speculative);
    // Wait for the pool to land them (bounded spin; the pool is real threads).
    let mut waited = 0;
    while store.stats().prefetch_loads < 2 && waited < 2000 {
        std::thread::sleep(std::time::Duration::from_millis(1));
        waited += 1;
    }
    let s = store.stats();
    assert_eq!(s.prefetch_loads, 2);
    assert_eq!(s.misses, 0, "prefetch is not a demand miss");
    // Heat NOT bumped by prefetch (learning_active is false here anyway; assert heats empty).
    assert!(store.heat_snapshot().is_empty(), "prefetch must not record heat");

    // Demand now hits the prefetched entries.
    let got = store.get_many(0, &[2, 3]).unwrap();
    assert_eq!(got.len(), 2);
    let s = store.stats();
    assert_eq!(s.prefetch_hits, 2);
    assert_eq!(s.misses, 0, "served from prefetch, no demand miss");
    // Data correct (fixture value convention: expert e gate[0] == e*1000).
    assert_eq!(got[0].expert.gate_proj.as_f32().unwrap()[0], 2000.0);
}
```

- [ ] **Step 2: Run to verify FAIL** (`cargo test --lib streaming::store::tests::prefetch_populates`)

- [ ] **Step 3: Implement** per the interface block. Resolve the
Weak/Arc back-reference cleanly (document it in the report — the pool
closure needs to reach the store's cache + source + layers). Ensure the
pool is `None` (fully inert, zero threads) when prefetch is off.

- [ ] **Step 4: Run** `cargo test --lib streaming::store` + `cargo test --lib` + `cargo test --test streaming_bit_identity` (prefetch off in oracles → unchanged). Also run `get_many_parallel_stress_holds_invariants` 3× (the new insert path shares the cache lock).

- [ ] **Step 5: Commit**

```bash
git add src/model/streaming/store.rs
git commit -m "LR: feat(streaming): ExpertStore prefetch API with heat-free background insert"
```

---

### Task 3: `--streaming-prefetch` CLI flag + flags-fn plumbing

**Files:**
- Modify: `src/model/streaming/config.rs` (`streaming_config_from_flags` only — the `PrefetchMode` enum + `StreamingConfig.prefetch` field already exist from Task 1), `src/main.rs`

**Interfaces:**
- Consumes: `PrefetchMode` + `StreamingConfig.prefetch` (Task 1)
- Produces:
  - `streaming_config_from_flags` gains a `prefetch: &str` param → parse `"off"|"deferred"|"lookahead"` into `PrefetchMode` (error otherwise), set `config.prefetch`; update ALL callers/tests (pass `"off"`). Verify the CURRENT arity first (phase 3 added usage_file/pin_budget/repin) and insert `prefetch` in a consistent position.
  - CLI flag `--streaming-prefetch <off|deferred|lookahead>` on `run` (default `off`); help: "deferred = background-fetch this layer's misses; lookahead = also speculatively fetch the next layer's predicted experts (experimental)"

- [ ] **Step 1: Write the failing test** (config.rs)

```rust
#[test]
fn prefetch_flag_parses() {
    let c = streaming_config_from_flags(true, None, 8, "lru", None, None, None, 0, "lookahead", 1000).unwrap();
    assert_eq!(c.prefetch, PrefetchMode::Lookahead);
    let d = streaming_config_from_flags(true, None, 8, "lru", None, None, None, 0, "off", 1000).unwrap();
    assert_eq!(d.prefetch, PrefetchMode::Off);
    assert!(streaming_config_from_flags(true, None, 8, "lru", None, None, None, 0, "bogus", 1000).is_err());
}
```

(Match the ACTUAL current `streaming_config_from_flags` arity — phase 3
added usage_file/pin_budget/repin params; insert `prefetch` in a
consistent position and update every caller. Verify the signature first.)

- [ ] **Step 2: Run to verify FAIL**, **Step 3: Implement** (all callers + `flags_to_config`/`requant_flag_parses`/`phase3_flags_parse` tests updated), **Step 4:** `cargo test --lib && cargo test --test streaming_cli && cargo build --features cli` PASS.

- [ ] **Step 5: Commit**

```bash
git add src/model/streaming/config.rs src/model/streaming/mod.rs src/main.rs
git commit -m "LR: feat(streaming): --streaming-prefetch flag (off/deferred/lookahead)"
```

---

### Task 4: `MoeLayer::forward_batch` — batched MoE with union fetch

**Files:**
- Modify: `src/model/moe.rs`

**Interfaces:**
- Consumes: `MoeRouter::route` (already batch-capable, moe.rs:231), `ExpertBank::resolve`/`get_many`, the existing per-token compute at moe.rs:559-634 as the REFERENCE for numeric equivalence
- Produces:
  - `MoeLayer::forward_batch(&self, hidden_states: &[&Tensor], backend: &dyn Backend) -> Result<Vec<Tensor>, BackendError>` — processes N post-attention hidden states for one layer: (1) route all N (batch the router or loop `route` per token — either, as long as output matches the per-token path exactly); (2) collect the UNION of selected expert ids across all N tokens; (3) for the Streamed bank, fetch the union in BUDGET-SIZED CHUNKS via `get_many` (spec §2: never hold the whole union resident — chunk so each `get_many` fits the working-set budget, apply that chunk's experts to all positions routing to them, release, next chunk); for the Resident bank, no chunking; (4) for each token, combine its selected experts' outputs with the SAME weight math as the per-token path. Output token i == the per-token `forward` output for token i, exactly.
  - Because bit-identity is required, the per-expert compute and weight combination MUST be numerically identical to moe.rs:559-634 (same accumulation order per token). The union/chunk only changes FETCH order and grouping, never the math applied to a given token.

- [ ] **Step 1: Write the failing equivalence test** (moe.rs tests)

```rust
#[test]
fn forward_batch_equals_per_token_forward() {
    // Build a small resident MoE layer (deterministic weights) and 3 distinct
    // hidden states; assert forward_batch(&[h0,h1,h2]) == [forward(h0),forward(h1),forward(h2)]
    // byte-for-byte (f32 bit patterns).
    let layer = test_moe_layer_resident(); // helper: 4 experts, top-2, fixed weights
    let backend = crate::backend::cpu::CpuBackend::new();
    let h: Vec<Tensor> = (0..3).map(|i| {
        Tensor::from_f32(&(0..HIDDEN).map(|j| ((i*7 + j) as f32).sin()).collect::<Vec<_>>(), vec![HIDDEN]).unwrap()
    }).collect();
    let refs: Vec<&Tensor> = h.iter().collect();

    let per_token: Vec<Tensor> = h.iter().map(|x| layer.forward(x, &backend).unwrap()).collect();
    let batched = layer.forward_batch(&refs, &backend).unwrap();

    assert_eq!(batched.len(), 3);
    for (b, p) in batched.iter().zip(per_token.iter()) {
        assert_eq!(b.as_f32().unwrap(), p.as_f32().unwrap(), "batched must equal per-token exactly");
    }
}
```

(`test_moe_layer_resident` + `HIDDEN` const: build with deterministic
router + expert weights so the equivalence is exact, not statistical.)

- [ ] **Step 2: Run to verify FAIL** (`forward_batch` missing)

- [ ] **Step 3: Implement.** Derive `forward_batch` by lifting the
per-token loop out: route all → for each token compute exactly as today,
but pull the token's experts from a union-fetched map instead of a
per-token `get_many`. Keep the per-token accumulation order identical. For
Streamed, implement the budget-chunked union (a chunk is a subset of the
union whose bytes fit `budget_bytes`; process token contributions for that
chunk's experts, accumulate into per-token output buffers, next chunk).
Resident path: one pass, no fetch.

- [ ] **Step 4: Run** `cargo test --lib moe` → PASS (equivalence exact).

- [ ] **Step 5: Commit**

```bash
git add src/model/moe.rs
git commit -m "LR: feat(streaming): MoeLayer::forward_batch with union-fetch and budget chunking"
```

---

### Task 5: `DeepSeekMoeLayer::forward_batch`

**Files:**
- Modify: `src/model/deepseek_moe.rs`

**Interfaces:**
- Consumes: `select_experts` (deepseek_moe.rs:158), `forward_selected` (:257) as the per-token reference; the Task-4 union/chunk pattern
- Produces: `DeepSeekMoeLayer::forward_batch(&self, hidden_states: &[&Tensor], backend) -> Result<Vec<Tensor>, BackendError>` — same contract as Task 4 for the DeepSeek routed-expert path (sigmoid/group routing via `select_experts`, shared experts applied per-token as today). Output token i == `forward` (select+forward_selected) for token i, exactly. Shared experts and the routed scaling stay per-token-identical.

- [ ] **Step 1: Write the failing equivalence test** (deepseek_moe.rs tests, mirroring Task 4's shape against a small resident DeepSeekMoeLayer).
- [ ] **Step 2: Run to verify FAIL.**
- [ ] **Step 3: Implement** by lifting `select_experts`+`forward_selected` per-token into a batched union path (routed experts union-fetched+chunked; shared experts unchanged per token).
- [ ] **Step 4: Run** `cargo test --lib deepseek` → PASS.
- [ ] **Step 5: Commit**

```bash
git add src/model/deepseek_moe.rs
git commit -m "LR: feat(streaming): DeepSeekMoeLayer::forward_batch"
```

---

### Task 6: TransformerLayer attention/FFN split for the batched path

**Files:**
- Modify: `src/model/layers.rs` (`TransformerLayer::forward` at :1311)

**Interfaces:**
- Consumes: the existing monolithic `forward` (attention → residual → ffn_norm → FFN → residual, in-place)
- Produces (ADDITIVE — the existing `forward` stays byte-identical and remains the default):
  - `TransformerLayer::forward_attention(&self, x, k_cache, v_cache, pos, freq_base, freq_scale, backend, recurrent_state, skip_kv) -> Result<Tensor, ...>` — runs attn_norm + attention + the attention residual, returning the post-attention residual state (i.e. everything the current `forward` does UP TO the ffn_norm). Same math as `forward`'s first half.
  - `TransformerLayer::forward_ffn_batch(&self, post_attn: &[&Tensor], per_layer_inputs: &[Option<&[f32]>], backend) -> Result<Vec<Tensor>, ...>` — for MoE FFN layers, applies ffn_norm per token then ONE `MoeLayer::forward_batch`/`DeepSeekMoeLayer::forward_batch` across all tokens, then the ffn residual per token; returns final per-token outputs. For non-MoE FFN (dense/identity), falls back to per-token (loop the existing ffn half). This is the seam batch-union needs.
  - `TransformerLayer::is_streamed_moe(&self) -> bool` — true iff the FFN is `FfnLayer::Moe`/`DeepSeekMoe` whose `ExpertBank`/routed bank is `Streamed` (so the caller only takes the batched path when it actually helps). Add an `ExpertBank::is_streamed()` accessor on moe.rs if needed.
- **CRITICAL:** `forward_attention` + `forward_ffn_batch` composed for a SINGLE token must equal the monolithic `forward` for that token, byte-for-byte. Prove it with a test.

- [ ] **Step 1: Write the failing test** (layers.rs tests): build a small MoE `TransformerLayer`, one token; assert `forward(x)` == compose(`forward_attention` then `forward_ffn_batch(&[post_attn])`)[0], byte-identical. (This guards the split before any caller uses it.)
- [ ] **Step 2: Run to verify FAIL.**
- [ ] **Step 3: Implement** by carefully extracting the two halves of `forward` (preserve the in-place residual accumulation semantics; the split must not change allocation-order-visible math — verify via the test). `forward` itself may be re-expressed as `forward_ffn_batch(&[forward_attention(x)])[0]` ONLY IF that stays byte-identical; if the in-place optimization makes that risky, keep `forward` as-is verbatim and duplicate the halves — correctness over DRY here (note the duplication for the final review).
- [ ] **Step 4: Run** `cargo test --lib layers` + `cargo test --lib` + both bit-identity oracles (nothing calls the new methods yet; forward unchanged) → PASS.
- [ ] **Step 5: Commit**

```bash
git add src/model/layers.rs src/model/moe.rs
git commit -m "LR: feat(streaming): TransformerLayer attention/ffn split for batched prefill"
```

---

### Task 7: Batched-prefill branch in `Model::forward`

**Files:**
- Modify: `src/model/llama.rs` (`Model::forward` loop at :491-519)

**Interfaces:**
- Consumes: `forward_attention`/`forward_ffn_batch`/`is_streamed_moe` (Task 6)
- Produces: the forward loop, PER LAYER, chooses:
  - **Default (unchanged):** if `hiddens.len() == 1` (decode) OR the layer is NOT `is_streamed_moe()` (resident, or non-MoE) → the existing per-token `layer.forward(...)` loop, byte-for-byte as today.
  - **Batched (new):** if `hiddens.len() > 1` AND `layer.is_streamed_moe()` → run `forward_attention` for each token (collecting post-attention states, still per-token: attention is genuinely sequential due to KV/RoPE/position), then ONE `forward_ffn_batch(&post_attn_refs, &pl_slices, backend)` for the whole layer, writing results back into `hiddens`.
  - Recurrent-state and PLIE (`pl_slice`) handling preserved per token in both paths (recurrent layers are never streamed MoE, so they always take the default path — assert/guard this).

- [ ] **Step 1: Write the failing test** — this is guarded by the EXISTING bit-identity oracles plus a NEW longer-prompt prefill test in Task 9; for THIS task, add a focused `llama.rs` unit test (or reuse the tiny-MoE-GGUF fixture) that loads the tiny streamed MoE model, runs a 3-token prefill `forward`, and asserts the output equals the same model loaded RESIDENT (non-streaming) 3-token prefill, byte-identical. (If a full model forward is too heavy for a lib unit test, defer the assertion to Task 9's integration oracle and make this task's "test" the existing oracles staying green — state that explicitly.)
- [ ] **Step 2: Run to verify** the batched branch is exercised (add a debug counter or assert the model actually took the batched path for the streamed layer — e.g. a test-only atomic the branch bumps).
- [ ] **Step 3: Implement** the branch. Keep the default path a verbatim copy of the current loop body (do not refactor it). The batched branch is additive.
- [ ] **Step 4: Run** `cargo test --lib` + `cargo test --test streaming_bit_identity --test streaming_safetensors` — the streamed prefill now goes through the batched path and MUST stay byte-identical to resident. Run `cargo test --test streaming_learning` (heat still recorded correctly — the batched path's `get_many` is the demand path, so heats/misses count as before).
- [ ] **Step 5: Commit**

```bash
git add src/model/llama.rs
git commit -m "LR: feat(streaming): batch-union prefill path in Model::forward (streamed MoE only)"
```

---

### Task 8: Deferred prefetch wiring + experimental router-lookahead

**Files:**
- Modify: `src/model/llama.rs` (forward loop), `src/model/moe.rs` (router-peek helper if needed)

**Interfaces:**
- Consumes: `ExpertStore::prefetch`/`new_generation_epoch` (Task 2), `PrefetchMode` (Task 3), `MoeRouter::route` for lookahead
- Produces, gated on the streamed store's `config.prefetch`:
  - **Deferred (PrefetchMode::Deferred and Lookahead):** at the START of processing layer L (before its compute), if L is a streamed MoE layer, issue `store.prefetch(L, <this token/batch's routed ids>, Priority::Demand)` for the ids the layer is ABOUT to need, so the pool starts fetching while attention runs. Wait: attention runs before MoE within the layer, so prefetching L's experts at L's attention start overlaps attention compute with the fetch. For decode (single token) this is the deferred pipeline; for prefill the batched path already unions — issue the union as a demand prefetch at attention start, then `forward_ffn_batch`'s `get_many` finds them landed (prefetch_hit). The demand `get_many` remains the correctness fallback for anything not yet landed.
  - **Lookahead (PrefetchMode::Lookahead only):** after layer L's output is computed, run layer L+1's resident router (`self.layers[L+1]` router) on L's output hidden (an APPROXIMATION of L+1's post-attention input), take the predicted top-k union, and `store.prefetch(L+1, predicted, Priority::Speculative)`. Mispredictions only warm cache. Call `store.new_generation_epoch()` at the start of each `forward` (generation step) so last step's stale speculative loads are cancelled. Speculative loads never bump heat (guaranteed by Task 2's heat-free path).
  - Both are strictly best-effort: any prefetch failure is ignored; correctness is unchanged (demand path still fetches). Cross-layer access to `self.layers[L+1]` is available in `Model::forward` (the loop owns `self.layers`).

- [ ] **Step 1: Write the failing test** (integration, in Task 9's file, referenced here): a streamed-MoE model run with `PrefetchMode::Deferred` produces byte-identical output to `PrefetchMode::Off` AND records `prefetch_hits > 0` (proving the pool served some demand). A `Lookahead` run is also byte-identical and records `prefetch_loads > 0`. For THIS task, a focused assertion that `store.prefetch` is invoked from the forward loop when prefetch is on (test-only counter) and NOT invoked when off.
- [ ] **Step 2: Run to verify FAIL/exercised.**
- [ ] **Step 3: Implement** the two gated hooks. Keep them zero-cost when `PrefetchMode::Off` (no pool exists, `prefetch`/`new_generation_epoch` are no-ops).
- [ ] **Step 4: Run** `cargo test --lib` + both bit-identity oracles with prefetch forced on (add a test variant) — output identical, `prefetch_hits`/`prefetch_loads` > 0. `cargo test --test streaming_learning` (lookahead must NOT perturb heats — assert heat snapshot after a lookahead run matches a no-lookahead run).
- [ ] **Step 5: Commit**

```bash
git add src/model/llama.rs src/model/moe.rs
git commit -m "LR: feat(streaming): deferred prefetch wiring + experimental router-lookahead"
```

---

### Task 9: Prefetch + batch-union integration oracle

**Files:**
- Create: `tests/streaming_prefetch.rs`
- Modify: `tests/common/mod.rs` if a longer-prompt helper is needed (prefer reuse of `greedy_tokens_bytes_from_model`)

**Interfaces:**
- Consumes: the whole stack; `write_tiny_moe_gguf`, `write_tiny_qwen3_moe_safetensors`, the resident-vs-streamed comparison pattern from `streaming_bit_identity.rs`

- [ ] **Step 1: Write the tests** (oracle — expected to pass; failures are real bugs):

```rust
//! Phase-4 oracle: prefetch + batch-union stay byte-identical to resident,
//! across a LONG prompt (exercises the batched union path) and every mode.

mod common;
use llama_rs::model::streaming::{CacheMode, PrefetchMode, StreamingConfig};

#[test]
fn prefetch_and_batch_union_bit_identical_all_modes() {
    let (dir, path) = common::write_tiny_moe_gguf();
    let _keep = &dir;
    // Long-ish prompt so prefill is genuinely multi-position (batch-union path).
    let prompt: Vec<u32> = (1u32..=16).collect();

    let resident = common::greedy_run_streaming(&path, None, &prompt, 8);
    for mode in [PrefetchMode::Off, PrefetchMode::Deferred, PrefetchMode::Lookahead] {
        let cfg = StreamingConfig {
            enabled: true, cache: CacheMode::Lru,
            budget_bytes: Some(common::floor_budget()),
            prefetch: mode,
            ..Default::default()
        };
        let (out, stats) = common::greedy_run_streaming_with_stats(&path, Some(cfg), &prompt, 8);
        assert_eq!(resident, out, "prefetch mode {:?} must be byte-identical to resident", mode);
        if mode != PrefetchMode::Off {
            assert!(stats.prefetch_loads > 0, "mode {:?} should engage the pool", mode);
        }
    }
}

#[test]
fn batch_union_reduces_fetch_count_vs_naive() {
    // A multi-position prefill where several positions route to overlapping
    // experts: batch-union's bytes_read for prefill must be <= the per-token
    // sum (union <= positions*k). Compare a wide-prompt streamed run's
    // bytes_read against positions*k*expert_bytes upper bound.
    // (Assert union effect: distinct experts fetched once.)
    let (dir, path) = common::write_tiny_moe_gguf();
    let _keep = &dir;
    let prompt: Vec<u32> = (1u32..=16).collect();
    let cfg = StreamingConfig { enabled: true, cache: CacheMode::Lru,
        budget_bytes: Some(1 << 20), // generous: whole union fits, so each expert fetched once
        ..Default::default() };
    let (_out, stats) = common::greedy_run_streaming_with_stats(&path, Some(cfg), &prompt, 1);
    // With a budget holding all 4 experts, the 2-layer model fetches each
    // expert at most once across the whole prefill (union + cache), not 16*2 times.
    assert!(stats.misses <= 8, "batch-union: union fetch, not per-token (got {})", stats.misses);
}
```

`common::greedy_run_streaming[_with_stats]` = the loader→set_streaming→build→
decode→(bytes[,stats]) helper (generalize the phase-3 `greedy_run_with_store`).
Add a SafeTensors twin of the bit-identity test.

- [ ] **Step 2: Run** `cargo test --test streaming_prefetch` — make it pass (fix product bugs if surfaced; never weaken assertions).
- [ ] **Step 3: Full gates:** `cargo test --lib && cargo test --test streaming_bit_identity --test streaming_safetensors --test streaming_learning --test streaming_engine_autopin && cargo check --features cuda`.
- [ ] **Step 4: Commit**

```bash
git add tests/streaming_prefetch.rs tests/common/mod.rs
git commit -m "LR: test(streaming): prefetch + batch-union bit-identity and union-fetch oracle"
```

---

### Task 10: Docs + changelog

**Files:**
- Modify: `README.md` (streaming section: `--streaming-prefetch` row; explain deferred overlaps fetch with compute, lookahead is experimental cross-layer speculation, batch-union collapses prefill fetches; note batch-union engages only for streamed MoE prefill and is bit-identical to resident)
- Modify: `CHANGELOG.md` (`[Unreleased]` Added: async prefetch loader pool, batch-union prefill, experimental `--streaming-prefetch lookahead`)

- [ ] **Step 1: Write the docs** (tight, matching the section's tone).
- [ ] **Step 2: Final verification:** `cargo test` (full) + `cargo check --features cuda` + `cargo build --features cli`.
- [ ] **Step 3: Commit**

```bash
git add README.md CHANGELOG.md
git commit -m "LR: docs(streaming): async prefetch and batch-union documentation"
```

---

## Verification checklist (end of phase 4)

- [ ] Both existing bit-identity oracles green; new prefetch oracle green (all three modes, GGUF + SafeTensors, long prompt)
- [ ] With `PrefetchMode::Off` (default), NO pool threads spawn, forward path byte-for-byte unchanged for resident AND streamed, decode AND prefill
- [ ] Single-token decode and all resident models take the unchanged per-token path (batch-union never engages)
- [ ] Speculative lookahead never perturbs heats (assert vs no-lookahead run)
- [ ] Pool shuts down cleanly on store drop (no leaked threads — a test that drops a prefetch-enabled store and returns)
- [ ] Concurrency stress test green (pool inserts share the cache lock)
- [ ] Do NOT merge/PR without user sign-off

## Out of scope (later phases)

CUDA hybrid VRAM prefetch (phase 5), GLM-5.2 + DSA (6), MTP (7), FP8
converter (8), KV persistence (9). MTP-verification batch-union reuse is a
phase-7 concern (no MTP streaming caller exists yet).

## Risks

- **Core-forward blast radius:** Tasks 6-7 touch `TransformerLayer::forward`
  / `Model::forward`, shared by every model. Mitigated by: the default
  per-token path staying a verbatim copy, batch-union engaging ONLY for
  streamed-MoE multi-token prefill, and bit-identity oracles across
  architectures as the gate. If the attention/FFN split can't be made
  byte-identical for a single token (Task 6 test fails), STOP and report —
  do not ship a split that changes resident output.
- **Thread lifecycle:** the pool must join on drop without hanging (a
  worker blocked on the condvar must wake on shutdown). Test the drop path.
- **Weak/Arc back-reference:** the pool closure reaching back into the
  store risks a reference cycle (store owns pool owns closure owns store).
  Use `Weak` and document; a cycle would leak the store + its mmaps.
- **Lookahead approximation:** predicting L+1's experts from L's output is
  inherently imperfect (~72% per spec); it only warms cache and never
  affects correctness, but measure hit-rate in the perf report before
  claiming benefit. Off by default.
