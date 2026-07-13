# SafeTensors Expert Streaming (Phase 2) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extend `--streaming` to SafeTensors checkpoints: routed experts
stream from the retained SafeTensors mmaps (BF16/F16/F32), with an opt-in
`--streaming-requant q8_0` that quantizes experts as they enter the LRU
cache.

**Architecture:** Spec §4 of
`docs/superpowers/specs/2026-07-13-expert-weight-streaming-design.md`.
Reuses the phase-1 `ExpertStore`/`ExpertBank` unchanged. New pieces: a
`WeightSource::SafeTensors(Arc<ShardedSafeTensors>)` variant with a
bounds-checked `tensor_slice`; **per-expert spec resolution** (HF stores
`model.layers.{L}.mlp.experts.{E}.{gate|up|down}_proj.weight` as separate
2D tensors — no fused blob exists, so no slicing: each expert's three
`TensorSpec`s are resolved by name, and cross-shard expert placement works
naturally since every spec carries its own shard index); streaming fields +
`set_streaming` on `SafeTensorsLoader` mirroring `ModelLoader`; engine
wiring; and the requant-on-insert path in `materialize_owned`.

**Tech Stack:** Rust 2024, existing crates only. FP8 is OUT OF SCOPE
(`DType::FP8E4M3` unimplemented — spec: phase 2 ships BF16-only).

## Global Constraints

- Streaming stays opt-in; with it off, the SafeTensors load path is
  byte-for-byte unchanged (the `Arc<ShardedSafeTensors>` field change must
  be behaviorally inert, mirroring phase 1's `Arc<GgufFile>`).
- Clean room: no llama.cpp/colibri or other inference-engine source.
- Correctness oracle: streamed SafeTensors CPU output (ViewOnly and LRU,
  requant OFF) is byte-identical to the resident eager-loaded SafeTensors
  path. Requant ON is NOT bit-identical to resident (documented); its
  oracle is: streamed-requant output == a resident forward over the same
  eagerly-quantized weights.
- Streamed fetches copy raw bytes; no per-element conversion inside the
  fetch (BF16 stays BF16) EXCEPT the explicit requant path.
- Specs must stamp the SAME transposed shapes the eager loader produces
  (2D `[out,in]`→`[in,out]` restamp; bytes unmoved).
- File-controlled arithmetic uses checked math (phase-1 audit standard).
- No panics in fetch paths; `Result` everywhere; poison-recovery lock
  pattern as in store.rs.
- Never `git add -A` (untracked docs exist); stage files by name.
- Build gates per task: `cargo test --lib <module>`; before each commit
  `cargo test --lib`; never `--all-features` (pre-existing Windows-crate
  failure on Linux); final: `cargo test --test streaming_bit_identity`,
  `cargo check --features cuda`.
- Commit prefix: `LR: <type>(streaming): <subject>`.
- Branch: stack on `feature/streaming-phase1` (or its merge result).

## File Structure

- Modify: `src/safetensors/reader.rs` — `tensor_slice`, `shard_of`,
  `data_offset` exposure, `SafeTensorsDtype→DType` map, `tensor_spec`
- Modify: `src/model/streaming/store.rs` — `WeightSource::SafeTensors`
  variant + `bytes()` arm; requant in `materialize_owned`
- Modify: `src/model/streaming/config.rs` — `requant: Option<RequantMode>`
  + flag parsing
- Modify: `src/model/streaming/mod.rs` — per-expert fallback in
  `register_streamed_layer`
- Modify: `src/model/loader.rs` — `ModelSource::try_per_expert_spec`
  defaulted method
- Modify: `src/safetensors/loader.rs` — `Arc<ShardedSafeTensors>`,
  streaming fields, `set_streaming`, ModelSource overrides
- Modify: `src/engine.rs` — `load_safetensors` streaming wiring
- Modify: `src/main.rs` — `--streaming-requant` flag
- Test: `tests/common/mod.rs` (+ safetensors fixture),
  `tests/streaming_safetensors.rs` (new)
- Docs: `README.md`, `CHANGELOG.md`

---

### Task 1: SafeTensors spec resolution — `tensor_slice`, dtype map, `tensor_spec`

**Files:**
- Modify: `src/safetensors/reader.rs` (around `SafeTensorsFile` at :77 and `ShardedSafeTensors` at :224)

**Interfaces:**
- Consumes: `SafeTensorsFile { mmap, tensors, data_offset }` (reader.rs:77-81), `SafeTensorInfo { dtype, shape, data_start, data_end }` (:58-64), `ShardedSafeTensors { shards, tensor_to_shard }` (:224-227), `crate::model::streaming::TensorSpec` (spec.rs:8-20)
- Produces:
  - `SafeTensorsDtype::to_dtype(&self) -> Option<crate::tensor::DType>` (BF16/F16/F32 only; None otherwise)
  - `ShardedSafeTensors::shard_of(&self, name: &str) -> Option<usize>`
  - `ShardedSafeTensors::tensor_slice(&self, shard: usize, offset: u64, len: usize) -> Option<&[u8]>` — bounds-checked (checked_add; offset relative to the shard's data section, resolver adds `data_offset` — same convention as `GgufFile::tensor_slice`)
  - `ShardedSafeTensors::tensor_spec(&self, name: &str) -> Option<TensorSpec>` — stamps the TRANSPOSED shape (2D `[out,in]`→`[in,out]`; 1D unchanged), `offset = info.data_start as u64`, `len = info.byte_size()`, dtype via `to_dtype` (None for unsupported dtypes)

- [ ] **Step 1: Write the failing test** (in `src/safetensors/reader.rs`'s existing `#[cfg(test)]` module; use whatever in-memory/file fixture helper the module already has for building a tiny .safetensors file — if none exists, write `fn write_test_safetensors(dir: &Path, tensors: &[(&str, Vec<usize>, SafeTensorsDtype, Vec<u8>)])` constructing the 8-byte header-size + JSON header + data section by hand, it's ~25 lines)

```rust
#[test]
fn tensor_spec_and_slice_roundtrip() {
    let dir = tempfile::TempDir::new().unwrap();
    // one BF16 2D tensor [out=3, in=4] => 24 bytes, and one F32 1D [4]
    let bf16_bytes: Vec<u8> = (0..24).collect();
    let f32_bytes: Vec<u8> = (0..16).collect();
    write_test_safetensors(
        dir.path(),
        &[
            ("w2d", vec![3, 4], SafeTensorsDtype::BF16, bf16_bytes.clone()),
            ("w1d", vec![4], SafeTensorsDtype::F32, f32_bytes.clone()),
        ],
    );
    let st = ShardedSafeTensors::open(dir.path()).unwrap();

    let spec = st.tensor_spec("w2d").unwrap();
    assert_eq!(spec.shape, vec![4, 3]); // transposed [out,in] -> [in,out]
    assert_eq!(spec.dtype, crate::tensor::DType::BF16);
    assert_eq!(spec.len, 24);
    assert_eq!(spec.name, "w2d");
    // spec-addressed bytes == tensor_data bytes
    assert_eq!(
        st.tensor_slice(spec.shard, spec.offset, spec.len).unwrap(),
        st.tensor_data("w2d").unwrap()
    );
    // 1D not transposed
    assert_eq!(st.tensor_spec("w1d").unwrap().shape, vec![4]);
    // bounds-checked, never panics
    assert!(st.tensor_slice(spec.shard, spec.offset, usize::MAX).is_none());
    assert!(st.tensor_slice(99, 0, 4).is_none());
    // unknown name / unsupported dtype -> None
    assert!(st.tensor_spec("nope").is_none());
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --lib safetensors::reader::tests::tensor_spec_and_slice_roundtrip`
Expected: FAIL — `tensor_spec`/`tensor_slice`/`shard_of`/`to_dtype` not found.

- [ ] **Step 3: Write minimal implementation**

In `impl SafeTensorsDtype` (reader.rs, near `element_size` at :47):

```rust
    /// Map to the crate's DType. Only the dtypes streaming supports;
    /// FP8 etc. return None (spec: phase 2 is BF16/F16/F32 only).
    pub fn to_dtype(&self) -> Option<crate::tensor::DType> {
        match self {
            Self::BF16 => Some(crate::tensor::DType::BF16),
            Self::F16 => Some(crate::tensor::DType::F16),
            Self::F32 => Some(crate::tensor::DType::F32),
            _ => None,
        }
    }
```

In `impl ShardedSafeTensors` (reader.rs, near `tensor_data` at :316):

```rust
    pub fn shard_of(&self, name: &str) -> Option<usize> {
        self.tensor_to_shard.get(name).copied()
    }

    /// Bounds-checked raw slice by (shard, data-relative offset, len).
    /// The streaming layer's only byte-access path for SafeTensors,
    /// mirroring `GgufFile::tensor_slice`.
    pub fn tensor_slice(&self, shard: usize, offset: u64, len: usize) -> Option<&[u8]> {
        let file = self.shards.get(shard)?;
        let start = usize::try_from(offset).ok()?.checked_add(file.data_offset)?;
        let end = start.checked_add(len)?;
        if end > file.mmap.len() {
            return None;
        }
        Some(&file.mmap[start..end])
    }

    /// Lazy handle for a named tensor. Stamps the SAME transposed shape
    /// the eager loader produces (2D [out,in] -> [in,out]; bytes unmoved).
    pub fn tensor_spec(&self, name: &str) -> Option<crate::model::streaming::TensorSpec> {
        let shard = self.shard_of(name)?;
        let info = self.shards.get(shard)?.tensor_info(name)?;
        let dtype = info.dtype.to_dtype()?;
        let shape = match info.shape.as_slice() {
            [out, inn] => vec![*inn, *out],
            other => other.to_vec(),
        };
        Some(crate::model::streaming::TensorSpec {
            shard,
            offset: info.data_start as u64,
            len: info.byte_size(),
            dtype,
            shape,
            name: name.to_string(),
        })
    }
```

(`SafeTensorsFile.mmap`/`data_offset` are private to the module — these
methods live in the same module, so no visibility change is needed; if the
struct is in a submodule, add `pub(crate)` accessors instead of `pub`
fields.)

- [ ] **Step 4: Run test to verify it passes**

Run: `cargo test --lib safetensors::reader`
Expected: PASS (all existing + new)

- [ ] **Step 5: Commit**

```bash
git add src/safetensors/reader.rs
git commit -m "LR: feat(streaming): SafeTensors tensor_spec and bounds-checked tensor_slice"
```

---

### Task 2: `WeightSource::SafeTensors` variant

**Files:**
- Modify: `src/model/streaming/store.rs:19-32` (the `WeightSource` enum and `bytes()`)

**Interfaces:**
- Consumes: `ShardedSafeTensors::tensor_slice` (Task 1)
- Produces: `WeightSource::SafeTensors(Arc<crate::safetensors::ShardedSafeTensors>)`; `bytes()` arm resolving through `tensor_slice` with the same out-of-range error shape as the Gguf arm

- [ ] **Step 1: Write the failing test** (in store.rs's test module; build a tiny .safetensors file with the Task-1 test helper — move/duplicate a minimal `write_test_safetensors` into a `#[cfg(test)] pub(crate)` helper in `src/safetensors/reader.rs` so both test modules share it)

```rust
#[test]
fn safetensors_source_resolves_bytes() {
    let dir = tempfile::TempDir::new().unwrap();
    let payload: Vec<u8> = (0..24).collect();
    crate::safetensors::reader::write_test_safetensors(
        dir.path(),
        &[("w", vec![3, 4], crate::safetensors::SafeTensorsDtype::BF16, payload.clone())],
    );
    let st = Arc::new(crate::safetensors::ShardedSafeTensors::open(dir.path()).unwrap());
    let spec = st.tensor_spec("w").unwrap();
    let source = WeightSource::SafeTensors(Arc::clone(&st));
    assert_eq!(source.bytes(&spec).unwrap(), payload.as_slice());
    let mut bad = spec.clone();
    bad.len = usize::MAX;
    assert!(source.bytes(&bad).is_err());
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --lib streaming::store::tests::safetensors_source_resolves_bytes`
Expected: FAIL — no `SafeTensors` variant.

- [ ] **Step 3: Implement** — replace the phase-2 placeholder comment:

```rust
pub enum WeightSource {
    Gguf(Arc<GgufFile>),
    SafeTensors(Arc<crate::safetensors::ShardedSafeTensors>),
}

impl WeightSource {
    pub fn bytes(&self, spec: &TensorSpec) -> Result<&[u8], String> {
        let slice = match self {
            Self::Gguf(f) => f.tensor_slice(spec.shard, spec.offset, spec.len),
            Self::SafeTensors(f) => f.tensor_slice(spec.shard, spec.offset, spec.len),
        };
        slice.ok_or_else(|| format!("tensor bytes out of range for {}", spec.name))
    }
}
```

(Check `ShardedSafeTensors`'s re-export path — `crate::safetensors::...`
per `src/safetensors/mod.rs`; adjust import to what compiles.)

- [ ] **Step 4: Run tests**

Run: `cargo test --lib streaming::store`
Expected: PASS (all existing store tests + new)

- [ ] **Step 5: Commit**

```bash
git add src/model/streaming/store.rs src/safetensors/reader.rs
git commit -m "LR: feat(streaming): WeightSource::SafeTensors variant"
```

---

### Task 3: Per-expert spec resolution — `ModelSource::try_per_expert_spec` + registration fallback

**Files:**
- Modify: `src/model/loader.rs` (the `ModelSource` trait, near the phase-1 defaulted methods at :51-67)
- Modify: `src/model/streaming/mod.rs:24-76` (`register_streamed_layer`)

**Interfaces:**
- Consumes: `TensorSpec`, `ExpertSpec`, `ExpertStore::register_layer`, `ExpertBank::Streamed`
- Produces:
  - Trait method (defaulted): `fn try_per_expert_spec(&self, _layer_idx: usize, _expert_idx: usize, _proj: ExpertProj) -> Option<TensorSpec> { None }` with `pub enum ExpertProj { Gate, Up, Down }` (define in `src/model/streaming/spec.rs`, re-export from streaming's mod.rs)
  - `register_streamed_layer` fallback: when any fused spec is missing, try the per-expert path for ALL experts × three projections; only error (naming layer + first missing item) if that also fails

- [ ] **Step 1: Write the failing test** (in `src/model/streaming/mod.rs` `#[cfg(test)]` — a `MockSource` implementing `ModelSource` with per-expert specs over the store's existing GGUF `test_fixture_n` mmap: reuse `test_fixture_n(2)`'s per-expert `ExpertSpec`s and hand their individual `TensorSpec`s out via `try_per_expert_spec`, returning `None` from `try_tensor_spec` so the fused path misses)

```rust
#[test]
fn register_streamed_layer_falls_back_to_per_expert_specs() {
    let (_dir, gguf, specs) = crate::model::streaming::store::test_fixture_n(2);
    let store = Arc::new(ExpertStore::new(
        Arc::new(WeightSource::Gguf(gguf)),
        StreamingConfig { enabled: true, cache: CacheMode::ViewOnly, ..Default::default() },
    ));

    struct PerExpertSource {
        cfg: crate::model::ModelConfig,
        specs: Vec<ExpertSpec>,
    }
    impl crate::model::loader::ModelSource for PerExpertSource {
        fn config(&self) -> &crate::model::ModelConfig { &self.cfg }
        fn config_mut(&mut self) -> &mut crate::model::ModelConfig { &mut self.cfg }
        fn architecture(&self) -> crate::model::Architecture {
            crate::model::Architecture::Llama
        }
        fn load_tensor(&self, name: &str) -> crate::model::ModelResult<crate::tensor::Tensor> {
            Err(crate::model::ModelError::MissingTensor(name.into()))
        }
        fn try_load_tensor(&self, _name: &str) -> Option<crate::tensor::Tensor> { None }
        // fused path misses (default try_tensor_spec -> None)
        fn try_per_expert_spec(
            &self, _layer: usize, e: usize, proj: ExpertProj,
        ) -> Option<TensorSpec> {
            let s = self.specs.get(e)?;
            Some(match proj {
                ExpertProj::Gate => s.gate.clone(),
                ExpertProj::Up => s.up.clone(),
                ExpertProj::Down => s.down.clone(),
            })
        }
    }

    let src = PerExpertSource { cfg: Default::default(), specs: specs.clone() };
    let bank = register_streamed_layer(
        &src, Arc::clone(&store), 0, "blk.0", 2, false, |s, e| s.expert_slice(e),
    )
    .unwrap();
    assert!(matches!(bank, crate::model::moe::ExpertBank::Streamed { num_experts: 2, .. }));
    // The store actually serves the registered experts.
    let got = store.get_many(0, &[0, 1]).unwrap();
    assert_eq!(got.len(), 2);
}
```

(If `ModelConfig: Default` doesn't hold, construct the minimal config the
way other tests in the repo do — grep an existing `ModelConfig {`. The
`ModelSource` trait has more required methods than shown if phase 1 added
any; implement whatever the compiler demands with inert bodies.)

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --lib streaming::register_streamed_layer_falls_back`
Expected: FAIL — `ExpertProj`/`try_per_expert_spec` not found.

- [ ] **Step 3: Implement**

In `src/model/streaming/spec.rs`:

```rust
/// Which of an expert's three projections a per-expert spec addresses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertProj {
    Gate,
    Up,
    Down,
}
```

In the `ModelSource` trait (loader.rs, beside `try_tensor_spec`):

```rust
    /// Per-expert lazy handle for sources that store experts as separate
    /// tensors (SafeTensors/HF layout) instead of fused 3D blobs (GGUF).
    /// Default: not supported.
    fn try_per_expert_spec(
        &self,
        _layer_idx: usize,
        _expert_idx: usize,
        _proj: crate::model::streaming::ExpertProj,
    ) -> Option<crate::model::streaming::TensorSpec> {
        None
    }
```

In `register_streamed_layer` (mod.rs), replace the missing-fused-tensor
error arm: when the fused triple is incomplete, attempt

```rust
            let specs: Result<Vec<ExpertSpec>, String> = (0..num_experts)
                .map(|e| {
                    let get = |proj: ExpertProj, label: &str| {
                        source.try_per_expert_spec(layer_idx, e, proj).ok_or_else(|| {
                            format!(
                                "streaming enabled but no fused or per-expert spec for \
                                 layer {layer_idx} expert {e} ({label})"
                            )
                        })
                    };
                    Ok(ExpertSpec {
                        gate: get(ExpertProj::Gate, "gate")?,
                        up: get(ExpertProj::Up, "up")?,
                        down: get(ExpertProj::Down, "down")?,
                        use_gelu,
                    })
                })
                .collect();
```

on success `store.register_layer(...)` + `ExpertBank::Streamed` exactly as
the fused path does; on failure return the error via
`ModelError::ConfigError`. The fused path and its `slice` closure stay
untouched (GGUF behavior byte-identical).

- [ ] **Step 4: Run tests**

Run: `cargo test --lib streaming && cargo test --lib loader && cargo test --lib deepseek`
Expected: PASS (fused-path tests untouched and green)

- [ ] **Step 5: Commit**

```bash
git add src/model/streaming/spec.rs src/model/streaming/mod.rs src/model/loader.rs
git commit -m "LR: feat(streaming): per-expert spec resolution fallback for HF layouts"
```

---

### Task 4: `SafeTensorsLoader` streaming support

**Files:**
- Modify: `src/safetensors/loader.rs` (`SafeTensorsLoader` struct :40-45, `load` :51, `ModelSource` impl :143-242)

**Interfaces:**
- Consumes: everything above; `ExpertStore::new`, `StreamingConfig`
- Produces:
  - `SafeTensorsLoader.files` becomes `Arc<ShardedSafeTensors>` (internal; all existing `self.files.` call sites work through the `Deref`)
  - New fields: `streaming: StreamingConfig` (default disabled), `expert_store: Option<Arc<ExpertStore>>`
  - `pub fn set_streaming(&mut self, config: StreamingConfig)` — mirrors `ModelLoader::set_streaming` (loader.rs:119-127): when `config.enabled`, `expert_store = Some(Arc::new(ExpertStore::new(Arc::new(WeightSource::SafeTensors(Arc::clone(&self.files))), config)))`; when disabled, `None`
  - `ModelSource` overrides: `streaming_config()` → `&self.streaming`; `expert_store()` → clone of the option; `try_tensor_spec(name)` → `self.files.tensor_spec(&mapped)` where `mapped` runs the same name mapping `load_tensor` uses for non-expert names; `try_per_expert_spec(layer, e, proj)` → resolve the HF per-expert name with the SAME prefix probing `load_batched_expert_tensor` uses (loader.rs:288-291: try `model.` then `language_model.model.`), i.e. `{prefix}layers.{layer}.mlp.experts.{e}.{gate|up|down}_proj.weight`, then `self.files.tensor_spec(&hf_name)`

**Note for the implementer:** factor the prefix probing into a small
`fn expert_tensor_name(&self, layer: usize, expert: usize, proj: &str) -> Option<String>`
used by BOTH `load_batched_expert_tensor` and `try_per_expert_spec`, so the
two paths can never drift. The per-expert spec's transposed 2D shape from
`tensor_spec` matches what the fused eager path stamps per-expert
(`[n_experts, in, out]` sliced to `[in, out]`) — add a debug_assert or
test comparing both for one expert.

- [ ] **Step 1: Write the failing test** (in `src/safetensors/loader.rs`'s test module; build a minimal MoE-shaped safetensors dir: config.json + model.safetensors containing per-expert tensors for one layer (2 experts, tiny dims) plus whatever minimum the loader's `load` requires — mirror the smallest existing loader test fixture in this module; if the module has none, use the reader's `write_test_safetensors` + a hand-written minimal `config.json` for a DeepSeek-ish MoE config)

```rust
#[test]
fn safetensors_loader_provides_per_expert_specs_when_streaming() {
    let (dir, n_experts) = write_tiny_moe_safetensors_fixture(); // helper in this test module
    let mut loader = SafeTensorsLoader::load(dir.path()).unwrap();
    loader.set_streaming(StreamingConfig {
        enabled: true,
        cache: CacheMode::ViewOnly,
        ..Default::default()
    });
    assert!(loader.expert_store().is_some());
    for e in 0..n_experts {
        for proj in [ExpertProj::Gate, ExpertProj::Up, ExpertProj::Down] {
            let spec = loader.try_per_expert_spec(0, e, proj);
            assert!(spec.is_some(), "missing spec for expert {e} {proj:?}");
        }
    }
    // Disabled config clears the store.
    loader.set_streaming(StreamingConfig::default());
    assert!(loader.expert_store().is_none());
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --lib safetensors::loader`
Expected: FAIL — `set_streaming`/overrides missing.

- [ ] **Step 3: Implement** per the interface block. `files: Arc<ShardedSafeTensors>` (wrap at construction in `load`); existing internal uses need no changes beyond autoderef. Keep `load_tensor`/`try_load_tensor` untouched.

- [ ] **Step 4: Run tests**

Run: `cargo test --lib safetensors && cargo test --lib`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/safetensors/loader.rs
git commit -m "LR: feat(streaming): SafeTensorsLoader set_streaming and per-expert specs"
```

---

### Task 5: Engine wiring + budget floor on the SafeTensors path

**Files:**
- Modify: `src/engine.rs` (`load_safetensors`, :544-606 region)

**Interfaces:**
- Consumes: `SafeTensorsLoader::set_streaming` (Task 4)
- Produces: `load_safetensors` mirrors `load_gguf`'s streaming wiring (engine.rs:449-459): when `config.streaming` is `Some(cfg)` with `cfg.enabled`, call `loader.set_streaming(cfg.clone())` BEFORE model build; after build, if an expert store exists, `store.validate_budget(model_config.num_experts_per_token)` mapping `Err` → the engine's config-error type (exactly as `build_deepseek_model`/`build_model` do — check whether the SafeTensors build path routes through one of those and already validates; if it does, do NOT add a second call — verify with a grep and note in the report)

- [ ] **Step 1: Write the failing test** (engine.rs test module, following the pattern of the existing streaming tests there; reuse Task 4's fixture helper — promote it to `pub(crate)` in `src/safetensors/loader.rs`'s test module or duplicate the ~20 lines):

```rust
#[test]
fn safetensors_streaming_load_engages_store() {
    let (dir, _n) = crate::safetensors::loader::tests::write_tiny_moe_safetensors_fixture();
    let mut config = EngineConfig::default();
    config.model_path = dir.path().to_path_buf(); // match the actual field name
    config.streaming = Some(StreamingConfig {
        enabled: true,
        cache: CacheMode::ViewOnly,
        ..Default::default()
    });
    let engine = Engine::load(config).unwrap();
    assert!(engine.expert_store().is_some());
}
```

(Match `EngineConfig`'s real field names against the existing engine tests.
The negative path — default config → `expert_store().is_none()` — is
already covered by `non_streaming_load_has_no_expert_store`; extend that
test to also cover a safetensors dir only if it's cheap, otherwise leave it.)

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --lib engine`
Expected: FAIL — store never set on the safetensors path.

- [ ] **Step 3: Implement** the wiring. Note the streaming+GPU guard at engine.rs:398-402 already covers all formats (it runs before format dispatch) — do not duplicate it.

- [ ] **Step 4: Run tests**

Run: `cargo test --lib engine && cargo test --lib`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/engine.rs
git commit -m "LR: feat(streaming): wire streaming into the SafeTensors engine path"
```

---

### Task 6: Bit-identity integration test (SafeTensors oracle)

**Files:**
- Create: `tests/streaming_safetensors.rs`
- Modify: `tests/common/mod.rs` (add `write_tiny_moe_safetensors() -> (TempDir, PathBuf)` and reuse `greedy_tokens_bytes`)

**Interfaces:**
- Consumes: the whole stack (Tasks 1-5); `tests/common`'s `greedy_tokens_bytes(model, prompt, n)`
- Produces: the phase-2 oracle test

- [ ] **Step 1: Write the test** (this is the oracle — expected to pass once Tasks 1-5 are correct; a failure is a real bug)

```rust
//! Phase-2 oracle: streamed SafeTensors CPU output is byte-identical to
//! the resident eager-loaded SafeTensors path. Greedy decoding only.

mod common;

use llama_rs::model::streaming::{CacheMode, StreamingConfig};

#[test]
fn safetensors_streamed_generation_bit_identical_to_resident() {
    let (dir, path) = common::write_tiny_moe_safetensors(); // BF16 per-expert weights, 2 layers, 4 experts, top-2
    let _keep = dir;

    let run = |streaming: Option<StreamingConfig>| -> Vec<u8> {
        common::greedy_tokens_bytes_safetensors(&path, streaming, &[1, 2, 3], 8)
    };

    let resident = run(None);
    let view = run(Some(StreamingConfig {
        enabled: true,
        cache: CacheMode::ViewOnly,
        ..Default::default()
    }));
    let lru_tiny = run(Some(StreamingConfig {
        enabled: true,
        cache: CacheMode::Lru,
        budget_bytes: Some(common::safetensors_floor_budget()),
        ..Default::default()
    }));

    assert_eq!(resident, view, "SafeTensors ViewOnly must be bit-identical");
    assert_eq!(resident, lru_tiny, "SafeTensors LRU under eviction must be bit-identical");
}
```

`common::write_tiny_moe_safetensors` writes: `config.json` (the smallest
MoE config the SafeTensors loader accepts — copy the shape of Task 4's
fixture), per-expert BF16 tensors with distinct per-expert values (the
phase-1 fixture-value convention: expert `e` value base `e*1000`), plus
router/norm/embedding tensors the loader requires.
`greedy_tokens_bytes_safetensors` mirrors the existing GGUF helper but
loads via the SafeTensors path (`Engine::load` or
`SafeTensorsLoader::load` + `set_streaming` + `build`, whichever the
existing helper's structure supports — match `greedy_tokens_bytes`'s
approach). `safetensors_floor_budget()` computes `top_k × per-expert bytes
× 2` from the fixture dims — same formula as the GGUF `floor_budget()`.

- [ ] **Step 2: Run it**

Run: `cargo test --test streaming_safetensors`
Expected: PASS. If output differs, the likely culprits (in order): shape
transposition mismatch between `tensor_spec` and the eager loader; wrong
`data_offset` addition in `tensor_slice`; per-expert name prefix drift.
Fix the product code, never weaken the assertion.

- [ ] **Step 3: Run the full gates**

Run: `cargo test --lib && cargo test --test streaming_bit_identity && cargo check --features cuda`
Expected: all green (GGUF oracle unaffected).

- [ ] **Step 4: Commit**

```bash
git add tests/streaming_safetensors.rs tests/common/mod.rs
git commit -m "LR: test(streaming): SafeTensors bit-identity oracle"
```

---

### Task 7: `--streaming-requant q8_0` (opt-in cache requantization)

**Files:**
- Modify: `src/model/streaming/config.rs` (`StreamingConfig` + flag parsing)
- Modify: `src/model/streaming/store.rs` (`materialize_owned`, `validate_budget`)
- Modify: `src/main.rs` (flag)

**Interfaces:**
- Consumes: `quantize_q8_0(input: &[f32; 32]) -> BlockQ8_0` (src/tensor/quant/dequant.rs:429), `BlockQ8_0` (blocks.rs:63, 34 bytes/block), bf16/f16→f32 widening helpers (reader.rs:341/350 — re-export or duplicate the 3-line conversion locally in store.rs; do NOT import safetensors from streaming if it creates a cycle — check module graph, and if cyclic, put the widening in `src/tensor/` where it belongs)
- Produces:
  - `StreamingConfig.requant: Option<RequantMode>` (default `None`); `pub enum RequantMode { Q8_0 }` in config.rs
  - `streaming_config_from_flags(..., requant: Option<&str>, ...)` accepting `"q8_0"` (error on anything else); CLI flag `--streaming-requant <MODE>` on the run command. **Signature change ripples:** update the existing callers — `src/main.rs` (pass the new flag) and every existing `streaming_config_from_flags(...)` test in config.rs (pass `None`). Re-export `RequantMode` from `src/model/streaming/mod.rs` beside `CacheMode`.
  - `materialize_owned`: when `config.requant == Some(Q8_0)` AND `spec.dtype` is BF16/F16 AND `numel % 32 == 0`: widen bytes→f32, quantize per 32-block into a `Vec<u8>` of `BlockQ8_0` bytes, build the tensor as `DType::Q8_0` (shape unchanged); `CachedExpert.bytes` = the quantized size (budget accounting shrinks accordingly). When numel isn't 32-aligned or dtype is F32/quantized: fall through to the raw copy (no error — requant is best-effort per tensor, log once via a `warned` AtomicBool)
  - Validation: `requant: Some(_)` + `CacheMode::ViewOnly` rejected in `validate_budget` (views can't requant) with message "requant requires the LRU cache (--streaming-cache lru)"

- [ ] **Step 1: Write the failing tests** (store.rs + config.rs test modules)

```rust
// config.rs
#[test]
fn requant_flag_parses() {
    let c = streaming_config_from_flags(true, None, 8, "lru", Some("q8_0"), 1000).unwrap();
    assert_eq!(c.requant, Some(RequantMode::Q8_0));
    assert!(streaming_config_from_flags(true, None, 8, "lru", Some("q4_k"), 1000).is_err());
    let d = streaming_config_from_flags(true, None, 8, "lru", None, 1000).unwrap();
    assert_eq!(d.requant, None);
}

// store.rs
#[test]
fn requant_q8_0_quantizes_bf16_experts_into_cache() {
    // safetensors fixture with BF16 experts, dims divisible by 32
    let (_dir, st, specs) = safetensors_test_fixture(); // helper added in this task: 2 experts, gate/up [32,4], down [4,32] BF16
    let store = ExpertStore::new(
        Arc::new(WeightSource::SafeTensors(st)),
        StreamingConfig {
            enabled: true,
            cache: CacheMode::Lru,
            budget_bytes: Some(1 << 20),
            requant: Some(RequantMode::Q8_0),
            ..Default::default()
        },
    );
    store.register_layer(0, specs);
    let got = store.get_many(0, &[0]).unwrap();
    assert_eq!(got[0].expert.gate_proj.dtype(), crate::tensor::DType::Q8_0);
    // Quantized cache entry is smaller than the BF16 original:
    // 128 elems BF16 = 256 bytes -> 4 blocks * 34 = 136 bytes per tensor.
    assert!(got[0].bytes < 3 * 256);
}

#[test]
fn requant_with_viewonly_is_rejected() {
    let (_dir, st, specs) = safetensors_test_fixture();
    let store = ExpertStore::new(
        Arc::new(WeightSource::SafeTensors(st)),
        StreamingConfig {
            enabled: true,
            cache: CacheMode::ViewOnly,
            requant: Some(RequantMode::Q8_0),
            ..Default::default()
        },
    );
    store.register_layer(0, specs);
    assert!(store.validate_budget(2).unwrap_err().contains("requant"));
}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --lib streaming`
Expected: FAIL — `RequantMode`/`requant` missing.

- [ ] **Step 3: Implement** per the interface block. The quantize loop:

```rust
fn requant_bf16_to_q8_0(raw: &[u8], is_f16: bool) -> Vec<u8> {
    use crate::tensor::quant::{quantize_q8_0, BlockQ8_0};
    let f32s: Vec<f32> = raw
        .chunks_exact(2)
        .map(|c| {
            let bits = u16::from_le_bytes([c[0], c[1]]);
            if is_f16 {
                half::f16::from_bits(bits).to_f32()
            } else {
                f32::from_bits((bits as u32) << 16)
            }
        })
        .collect();
    let mut out = Vec::with_capacity((f32s.len() / 32) * std::mem::size_of::<BlockQ8_0>());
    for block in f32s.chunks_exact(32) {
        let arr: &[f32; 32] = block.try_into().unwrap();
        let q = quantize_q8_0(arr);
        out.extend_from_slice(bytemuck::bytes_of(&q));
    }
    out
}
```

(Verify `BlockQ8_0: Pod` for bytemuck — the repo's block types generally
are; if not, serialize `d` + `qs` manually, 34 bytes/block. Verify the
actual re-export paths for `quantize_q8_0`/`BlockQ8_0` from
`src/tensor/quant/mod.rs`.)

- [ ] **Step 4: Run tests**

Run: `cargo test --lib streaming && cargo test --lib`
Expected: PASS

- [ ] **Step 5: Add the requant oracle to `tests/streaming_safetensors.rs`** — streamed-requant output equals a resident forward over eagerly-quantized weights is impractical to arrange through the public API; instead assert the DOCUMENTED weaker property: requant ON produces coherent deterministic output (same tokens across two identical runs) and differs-or-equals resident without asserting which:

```rust
#[test]
fn safetensors_requant_is_deterministic() {
    let (dir, path) = common::write_tiny_moe_safetensors();
    let _keep = dir;
    let cfg = || StreamingConfig {
        enabled: true,
        cache: CacheMode::Lru,
        budget_bytes: Some(1 << 20),
        requant: Some(llama_rs::model::streaming::RequantMode::Q8_0),
        ..Default::default()
    };
    let a = common::greedy_tokens_bytes_safetensors(&path, Some(cfg()), &[1, 2, 3], 8);
    let b = common::greedy_tokens_bytes_safetensors(&path, Some(cfg()), &[1, 2, 3], 8);
    assert_eq!(a, b, "requant path must be deterministic");
}
```

Run: `cargo test --test streaming_safetensors` → PASS.

- [ ] **Step 6: Commit**

```bash
git add src/model/streaming/config.rs src/model/streaming/store.rs src/main.rs tests/streaming_safetensors.rs tests/common/mod.rs
git commit -m "LR: feat(streaming): opt-in --streaming-requant q8_0 cache requantization"
```

---

### Task 8: Docs + changelog

**Files:**
- Modify: `README.md` (streaming section: SafeTensors now supported; the honest math from spec §4 — per-expert reads are 2-4× larger than Q4 GGUF, GGUF quants remain the recommended streaming format; `--streaming-requant q8_0` documented with the not-bit-identical caveat)
- Modify: `CHANGELOG.md` (`[Unreleased]` → Added: SafeTensors expert streaming (BF16/F16/F32) + `--streaming-requant q8_0`; note FP8 checkpoints still unsupported pending `DType::FP8E4M3`)

- [ ] **Step 1: Write the docs** per above (keep the README subsection tight — a paragraph and a flag table row).

- [ ] **Step 2: Final verification**

Run: `cargo test && cargo check --features cuda && cargo build --features cli`
Expected: full suite green.

- [ ] **Step 3: Commit**

```bash
git add README.md CHANGELOG.md
git commit -m "LR: docs(streaming): SafeTensors streaming and requant documentation"
```

---

## Verification checklist (end of phase 2)

- [ ] GGUF oracle (`tests/streaming_bit_identity.rs`) unchanged and green
- [ ] SafeTensors oracle green: resident == ViewOnly == tiny-budget LRU
- [ ] Requant determinism test green; requant+ViewOnly rejected
- [ ] `--streaming` off → SafeTensors path byte-for-byte unchanged
- [ ] Manual (optional, needs a real HF MoE checkpoint on disk, e.g.
      DeepSeek V2-Lite safetensors): `llama-rs run <dir> --streaming
      --streaming-budget 4G` produces coherent output + stats line;
      with `--streaming-requant q8_0` cache footprint drops ~4× vs BF16
- [ ] Do NOT merge/PR without user sign-off

## Out of scope (later phases)

FP8 experts (needs `DType::FP8E4M3` — spec §4 dependency, also blocks the
phase-8 converter), learning cache/pinning (phase 3), prefetch/batch-union
(phase 4), CUDA hybrid (phase 5).

## Risks

- **Fixture cost:** the SafeTensors MoE fixture (config.json + weights)
  is the largest unknown; Task 4's loader test builds it first at unit
  scale — if the loader demands substantially more config surface than
  expected, grow the fixture there, not in the integration test.
- **Name-prefix drift:** per-expert HF names vary (`model.` vs
  `language_model.model.`); mitigated by sharing `expert_tensor_name`
  between eager fusion and spec resolution (Task 4 note).
- **Requant module cycle:** streaming → safetensors import for widening
  helpers may cycle; the plan pre-authorizes moving the 3-line widening
  into `src/tensor/` if so.
