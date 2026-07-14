# Expert Weight Streaming — Phase 1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Opt-in `--streaming` mode that keeps routed MoE expert weights on
disk (retained GGUF mmap) and loads only routed experts per token through a
budget-accounted `ExpertStore`, so models far larger than RAM can run on CPU.

**Architecture:** Spec §1 of
`docs/superpowers/specs/2026-07-13-expert-weight-streaming-design.md`
(Approach B with View milestone 1a). New `src/model/streaming/` module:
`TensorSpec`/`ExpertSpec` lazy handles, `WeightSource` (retained
`Arc<GgufFile>`), `ExpertStore` (ViewOnly mode first, then LRU + budget +
bounded parallel fetch + stats). `MoeLayer.experts` becomes an `ExpertBank`
enum (Resident | Streamed); DeepSeek's routed experts wire through the same
bank. Correctness oracle: streamed CPU output is byte-identical to resident.

**Tech Stack:** Rust 2024, existing crates only (memmap2, rayon, thiserror,
clap). No new dependencies.

## Global Constraints

- Streaming is opt-in: with `--streaming` off, load path and outputs are
  byte-for-byte unchanged (spec: "Hard requirement — opt-in only").
- Clean room: never read llama.cpp/colibri or any inference-engine source.
- Dense weights, routers, norms, shared experts always load eagerly.
- CPU + GGUF only in this plan (SafeTensors = phase 2, CUDA = phase 5).
- Budget floor: largest single-layer working set (top-k × largest expert
  + headroom); below it → immediate load failure naming the minimum.
- Accounting counts live entries including evicted-but-referenced Arcs.
- No panics in fetch paths: `Result` everywhere; one bounded retry is NOT
  in scope for mmap reads (reads from mmap don't fail recoverably; retry
  logic arrives with real file I/O in phase 4).
- Commit prefix style: `LR: <type>(streaming): <subject>`.
- Run `cargo test --lib` (fast) per task; full `cargo test` before final commit.

## File Structure

- Create: `src/model/streaming/mod.rs` — module root, re-exports
- Create: `src/model/streaming/config.rs` — `StreamingConfig`, budget parsing
- Create: `src/model/streaming/spec.rs` — `TensorSpec`, `ExpertSpec`, expert offset math
- Create: `src/model/streaming/store.rs` — `WeightSource`, `ExpertStore`, `CachedExpert`, `StoreStats`
- Modify: `src/gguf/mod.rs` — `GgufFile::tensor_slice` + `tensor_spec`
- Modify: `src/model/loader.rs` — `Arc<GgufFile>`, `ModelSource` spec/store accessors, streamed branch in `load_moe_layer`
- Modify: `src/model/moe.rs` — `ExpertBank`, forward integration
- Modify: `src/model/deepseek.rs` — streamed branch for routed experts
- Modify: `src/model/mod.rs` — `pub mod streaming;`
- Modify: `src/backend/mod.rs` — `BackendError::Streaming(String)` variant
- Modify: `src/main.rs` — CLI flags; `src/engine.rs` — thread config to loader
- Test: unit tests inline per module; integration in `tests/streaming_bit_identity.rs`

---

### Task 1: TensorSpec + GgufFile::tensor_slice

**Files:**
- Create: `src/model/streaming/mod.rs`
- Create: `src/model/streaming/spec.rs`
- Modify: `src/model/mod.rs` (add `pub mod streaming;` next to the other `pub mod` lines)
- Modify: `src/gguf/mod.rs:220-241` (new methods beside `tensor_bytes`)

**Interfaces:**
- Consumes: `GgufFile` (`src/gguf/mod.rs:23`), `TensorInfo` (has `dims: Vec<u64>`, `dtype`, `offset: u64`, `shard`, `data_size()`), `DType`
- Produces:
  - `TensorSpec { shard: usize, offset: u64, len: usize, dtype: DType, shape: Vec<usize>, name: String }`
  - `GgufFile::tensor_slice(&self, shard: usize, offset: u64, len: usize) -> Option<&[u8]>`
  - `GgufFile::tensor_spec(&self, name: &str) -> Option<TensorSpec>`

- [ ] **Step 1: Write the failing test** (in `src/gguf/mod.rs` `#[cfg(test)] mod tests`, reusing the existing `write_single_shard` helper pattern at `src/gguf/mod.rs:249`)

```rust
#[test]
fn tensor_spec_slice_matches_tensor_data() {
    let dir = TempDir::new().unwrap();
    let bytes: Vec<u8> = (0..16).collect(); // 4 f32 values
    let mut b = GgufBuilder::new().version(3).architecture("llama");
    b = b.tensor(TensorToWrite::new(
        "blk.0.ffn_gate_exps.weight",
        vec![4],
        GgmlType::F32,
        bytes.clone(),
    ));
    b.write_to_file(dir.path().join("m.gguf")).unwrap();

    let f = GgufFile::open(dir.path().join("m.gguf")).unwrap();
    let spec = f.tensor_spec("blk.0.ffn_gate_exps.weight").unwrap();
    assert_eq!(spec.len, 16);
    assert_eq!(spec.shape, vec![4]);
    // The spec-addressed slice must be the same bytes tensor_data returns.
    assert_eq!(
        f.tensor_slice(spec.shard, spec.offset, spec.len).unwrap(),
        f.tensor_data("blk.0.ffn_gate_exps.weight").unwrap()
    );
    // Out-of-bounds reads return None, never panic.
    assert!(f.tensor_slice(spec.shard, spec.offset, usize::MAX).is_none());
    assert!(f.tensor_slice(99, 0, 4).is_none());
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --lib tensor_spec_slice_matches_tensor_data`
Expected: FAIL — `tensor_spec` / `tensor_slice` not found, and `TensorSpec` unresolved.

- [ ] **Step 3: Write minimal implementation**

`src/model/streaming/spec.rs`:

```rust
//! Lazy tensor handles for weight streaming (spec §1).

use crate::tensor::DType;

/// Location of one tensor's bytes inside a (possibly multi-shard) weight
/// file. Resolved against the retained mmap by `WeightSource`.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorSpec {
    /// Shard index into `GgufFile::mmaps`.
    pub shard: usize,
    /// Byte offset relative to the shard's tensor-data section
    /// (same convention as `TensorInfo::offset`).
    pub offset: u64,
    /// Total byte length of the tensor.
    pub len: usize,
    pub dtype: DType,
    pub shape: Vec<usize>,
    /// GGUF tensor name (kept for GPU weight-store dispatch and errors).
    pub name: String,
}
```

`src/model/streaming/mod.rs`:

```rust
//! Opt-in expert weight streaming (design:
//! docs/superpowers/specs/2026-07-13-expert-weight-streaming-design.md).

mod spec;

pub use spec::TensorSpec;
```

In `src/model/mod.rs`, add `pub mod streaming;` beside the existing module
declarations.

In `src/gguf/mod.rs`, below `tensor_bytes` (line ~231):

```rust
    /// Bounds-checked raw slice by (shard, data-relative offset, len).
    /// The streaming layer's only byte-access path (spec §1).
    pub fn tensor_slice(&self, shard: usize, offset: u64, len: usize) -> Option<&[u8]> {
        let mmap = self.mmaps.get(shard)?;
        let data_offset = *self.data_offsets.get(shard)?;
        let start = usize::try_from(data_offset.checked_add(offset)?).ok()?;
        let end = start.checked_add(len)?;
        if end > mmap.len() {
            return None;
        }
        Some(&mmap[start..end])
    }

    /// Build a lazy handle for a tensor without copying its data.
    pub fn tensor_spec(&self, name: &str) -> Option<crate::model::streaming::TensorSpec> {
        let info = self.data.get_tensor(name)?;
        Some(crate::model::streaming::TensorSpec {
            shard: info.shard as usize,
            offset: info.offset,
            len: info.data_size(),
            dtype: crate::tensor::DType::from(info.dtype),
            shape: info.dims.iter().map(|&d| d as usize).collect(),
            name: name.to_string(),
        })
    }
```

(If `TensorInfo::shard`'s integer type differs, coerce with `as usize` —
match whatever `tensor_bytes` at `src/gguf/mod.rs:232` does.)

- [ ] **Step 4: Run test to verify it passes**

Run: `cargo test --lib tensor_spec_slice_matches_tensor_data`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/model/streaming src/model/mod.rs src/gguf/mod.rs
git commit -m "LR: feat(streaming): TensorSpec lazy handles + GgufFile::tensor_slice"
```

---

### Task 2: ExpertSpec — per-expert offset math

**Files:**
- Modify: `src/model/streaming/spec.rs`
- Modify: `src/model/streaming/mod.rs` (re-export `ExpertSpec`)

**Interfaces:**
- Consumes: `TensorSpec` (Task 1); `DType::{is_quantized, block_size, block_bytes, size_for_elements}`
- Produces:
  - `TensorSpec::expert_slice(&self, expert_idx: usize) -> Result<TensorSpec, String>` — sub-spec for one expert of a fused 3D `[ne0, ne1, n_expert]` tensor, mirroring `extract_expert_tensor` (`src/model/loader.rs:1914`) byte math exactly
  - `ExpertSpec { gate: TensorSpec, up: TensorSpec, down: TensorSpec, use_gelu: bool }`

- [ ] **Step 1: Write the failing test** (in `src/model/streaming/spec.rs` `#[cfg(test)]`)

```rust
#[cfg(test)]
mod tests {
    use super::*;

    fn fused_spec(ne0: usize, ne1: usize, n_expert: usize, dtype: DType) -> TensorSpec {
        let numel = ne0 * ne1 * n_expert;
        TensorSpec {
            shard: 0,
            offset: 1024, // non-zero to catch offset math bugs
            len: dtype.size_for_elements(numel),
            dtype,
            shape: vec![ne0, ne1, n_expert],
            name: "blk.0.ffn_gate_exps.weight".into(),
        }
    }

    #[test]
    fn expert_slice_f32_offsets() {
        let spec = fused_spec(8, 4, 3, DType::F32);
        let e1 = spec.expert_slice(1).unwrap();
        let per_expert = DType::F32.size_for_elements(8 * 4);
        assert_eq!(e1.offset, 1024 + per_expert as u64);
        assert_eq!(e1.len, per_expert);
        assert_eq!(e1.shape, vec![8, 4]);
        assert_eq!(e1.name, "blk.0.ffn_gate_exps.weight.expert.1");
    }

    #[test]
    fn expert_slice_quantized_offsets() {
        // Q8_0: block_size 32, block_bytes 34.
        let spec = fused_spec(64, 2, 4, DType::Q8_0);
        let e3 = spec.expert_slice(3).unwrap();
        let blocks = (64 * 2) / DType::Q8_0.block_size();
        let per_expert = blocks * DType::Q8_0.block_bytes();
        assert_eq!(e3.offset, 1024 + (3 * per_expert) as u64);
        assert_eq!(e3.len, per_expert);
    }

    #[test]
    fn expert_slice_rejects_bad_input() {
        let spec = fused_spec(8, 4, 3, DType::F32);
        assert!(spec.expert_slice(3).is_err()); // index out of bounds
        let mut bad = spec.clone();
        bad.shape = vec![8, 12]; // not 3D
        assert!(bad.expert_slice(0).is_err());
    }
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --lib streaming::spec`
Expected: FAIL — `expert_slice` not found.

- [ ] **Step 3: Write minimal implementation** (in `spec.rs`)

```rust
/// Lazy handles for one routed expert's three projections.
#[derive(Debug, Clone)]
pub struct ExpertSpec {
    pub gate: TensorSpec,
    pub up: TensorSpec,
    pub down: TensorSpec,
    pub use_gelu: bool,
}

impl TensorSpec {
    /// Sub-spec addressing one expert inside a fused 3D `[ne0, ne1, n_expert]`
    /// tensor. Byte math must stay identical to `extract_expert_tensor`
    /// (loader.rs) — the bit-identity oracle depends on it.
    pub fn expert_slice(&self, expert_idx: usize) -> Result<TensorSpec, String> {
        if self.shape.len() != 3 {
            return Err(format!(
                "expected 3D fused expert tensor for {}, got {:?}",
                self.name, self.shape
            ));
        }
        let (ne0, ne1, n_expert) = (self.shape[0], self.shape[1], self.shape[2]);
        if expert_idx >= n_expert {
            return Err(format!(
                "expert index {expert_idx} out of bounds ({n_expert}) for {}",
                self.name
            ));
        }
        let expert_numel = ne0 * ne1;
        let bytes_per_expert = if self.dtype.is_quantized() {
            let bs = self.dtype.block_size();
            if !expert_numel.is_multiple_of(bs) {
                return Err(format!(
                    "expert numel {expert_numel} not block-aligned ({bs}) for {}",
                    self.name
                ));
            }
            (expert_numel / bs) * self.dtype.block_bytes()
        } else {
            self.dtype.size_for_elements(expert_numel)
        };
        Ok(TensorSpec {
            shard: self.shard,
            offset: self.offset + (expert_idx * bytes_per_expert) as u64,
            len: bytes_per_expert,
            dtype: self.dtype,
            shape: vec![ne0, ne1],
            name: format!("{}.expert.{}", self.name, expert_idx),
        })
    }
}
```

Re-export in `mod.rs`: `pub use spec::{ExpertSpec, TensorSpec};`

- [ ] **Step 4: Run test to verify it passes**

Run: `cargo test --lib streaming::spec`
Expected: PASS (3 tests)

- [ ] **Step 5: Commit**

```bash
git add src/model/streaming
git commit -m "LR: feat(streaming): ExpertSpec per-expert offset math"
```

---

### Task 3: StreamingConfig + budget parsing

**Files:**
- Create: `src/model/streaming/config.rs`
- Modify: `src/model/streaming/mod.rs`

**Interfaces:**
- Produces:
  - `StreamingConfig { enabled: bool, budget_bytes: Option<u64>, io_threads: usize, cache: CacheMode }`
  - `CacheMode::{Lru, ViewOnly}`
  - `StreamingConfig::default()` → `enabled: false, budget_bytes: None, io_threads: 8, cache: CacheMode::Lru`
  - `parse_budget(s: &str, available_ram: u64) -> Result<u64, String>` — accepts `"50%"`, `"24G"`, `"512M"`, plain bytes `"1073741824"`

- [ ] **Step 1: Write the failing test** (in `config.rs` `#[cfg(test)]`)

```rust
#[test]
fn parse_budget_forms() {
    let ram = 64 * 1024 * 1024 * 1024u64;
    assert_eq!(parse_budget("50%", ram).unwrap(), ram / 2);
    assert_eq!(parse_budget("24G", ram).unwrap(), 24 * 1024 * 1024 * 1024);
    assert_eq!(parse_budget("512M", ram).unwrap(), 512 * 1024 * 1024);
    assert_eq!(parse_budget("1073741824", ram).unwrap(), 1073741824);
    assert!(parse_budget("0%", ram).is_err());
    assert!(parse_budget("150%", ram).is_err());
    assert!(parse_budget("abc", ram).is_err());
}

#[test]
fn default_is_disabled() {
    let c = StreamingConfig::default();
    assert!(!c.enabled);
    assert_eq!(c.io_threads, 8);
    assert!(matches!(c.cache, CacheMode::Lru));
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --lib streaming::config`
Expected: FAIL — module/functions not found.

- [ ] **Step 3: Write minimal implementation**

```rust
//! Streaming configuration (spec §1 table).

/// Which cache implementation the ExpertStore runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheMode {
    /// Budget-accounted LRU of owned buffers (milestone 1b, default).
    Lru,
    /// Zero-copy mmap views, no cache, no budget — debug/bring-up (1a).
    ViewOnly,
}

#[derive(Debug, Clone)]
pub struct StreamingConfig {
    pub enabled: bool,
    /// RAM cap for the expert cache. None = 50% of available RAM at load.
    pub budget_bytes: Option<u64>,
    pub io_threads: usize,
    pub cache: CacheMode,
}

impl Default for StreamingConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            budget_bytes: None,
            io_threads: 8,
            cache: CacheMode::Lru,
        }
    }
}

/// Parse `--streaming-budget` values: `"50%"`, `"24G"`, `"512M"`, or bytes.
pub fn parse_budget(s: &str, available_ram: u64) -> Result<u64, String> {
    let s = s.trim();
    if let Some(pct) = s.strip_suffix('%') {
        let p: u64 = pct.parse().map_err(|_| format!("bad percent: {s}"))?;
        if p == 0 || p > 100 {
            return Err(format!("budget percent must be 1-100, got {p}"));
        }
        return Ok(available_ram * p / 100);
    }
    let (num, mult) = match s.chars().last() {
        Some('G') | Some('g') => (&s[..s.len() - 1], 1024u64 * 1024 * 1024),
        Some('M') | Some('m') => (&s[..s.len() - 1], 1024u64 * 1024),
        _ => (s, 1),
    };
    num.parse::<u64>()
        .map(|n| n * mult)
        .map_err(|_| format!("bad budget value: {s}"))
}
```

`mod.rs`: add `mod config;` + `pub use config::{CacheMode, StreamingConfig, parse_budget};`

- [ ] **Step 4: Run test to verify it passes**

Run: `cargo test --lib streaming::config`
Expected: PASS (2 tests)

- [ ] **Step 5: Commit**

```bash
git add src/model/streaming
git commit -m "LR: feat(streaming): StreamingConfig and budget parsing"
```

---

### Task 4: WeightSource + ExpertStore (ViewOnly mode) + CachedExpert

**Files:**
- Create: `src/model/streaming/store.rs`
- Modify: `src/model/streaming/mod.rs`
- Modify: `src/backend/mod.rs` (add `Streaming(String)` variant to `BackendError` — a thiserror enum; add `#[error("streaming: {0}")] Streaming(String)`)

**Interfaces:**
- Consumes: `Arc<GgufFile>`, `TensorSpec::expert_slice`, `ExpertSpec`, `StreamingConfig`, `MoeExpert` (`src/model/moe.rs:207` — three public `Tensor` fields + `use_gelu`), `unsafe Tensor::from_storage` (`src/tensor/core.rs:61`), `unsafe TensorStorage::view` (`src/tensor/storage.rs:25`)
- Produces:
  - `WeightSource::Gguf(Arc<GgufFile>)` with `fn bytes(&self, spec: &TensorSpec) -> Result<&[u8], String>`
  - `CachedExpert { pub expert: MoeExpert, bytes: usize, _source: Arc<WeightSource> }` (the `_source` Arc keeps the mmap alive for View-backed tensors)
  - `ExpertStore::new(source: Arc<WeightSource>, config: StreamingConfig) -> Self`
  - `ExpertStore::register_layer(&self, layer_idx: usize, specs: Vec<ExpertSpec>)`
  - `ExpertStore::get_many(&self, layer_idx: usize, expert_ids: &[usize]) -> Result<Vec<Arc<CachedExpert>>, String>` (ViewOnly path in this task; LRU in Task 6)

- [ ] **Step 1: Write the failing test** (in `store.rs` `#[cfg(test)]`; helper builds a real single-shard GGUF via `GgufBuilder` so views point at a genuine mmap)

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{GgufBuilder, GgufFile, GgmlType, TensorToWrite};
    use crate::model::streaming::{CacheMode, StreamingConfig};
    use tempfile::TempDir;

    /// Writes a GGUF holding fused gate/up/down expert tensors for ONE layer:
    /// 2 experts, hidden=4, ffn=8, F32. Returns (dir, file, per-expert f32 data).
    fn fixture() -> (TempDir, Arc<GgufFile>, Vec<Vec<f32>>) {
        let dir = TempDir::new().unwrap();
        let hidden = 4usize;
        let ffn = 8usize;
        let n_exp = 2usize;
        // Distinct recognizable values per expert.
        let expert_vals: Vec<Vec<f32>> = (0..n_exp)
            .map(|e| (0..hidden * ffn).map(|i| (e * 1000 + i) as f32).collect())
            .collect();
        let fused: Vec<f32> = expert_vals.concat();
        let fused_bytes: Vec<u8> = fused.iter().flat_map(|f| f.to_le_bytes()).collect();
        let down: Vec<f32> = fused.clone(); // reuse same payload, shape [ffn, hidden, n_exp]
        let down_bytes: Vec<u8> = down.iter().flat_map(|f| f.to_le_bytes()).collect();

        let mut b = GgufBuilder::new().version(3).architecture("llama");
        for name in ["blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight"] {
            b = b.tensor(TensorToWrite::new(
                name,
                vec![hidden, ffn, n_exp],
                GgmlType::F32,
                fused_bytes.clone(),
            ));
        }
        b = b.tensor(TensorToWrite::new(
            "blk.0.ffn_down_exps.weight",
            vec![ffn, hidden, n_exp],
            GgmlType::F32,
            down_bytes,
        ));
        b.write_to_file(dir.path().join("m.gguf")).unwrap();
        let f = Arc::new(GgufFile::open(dir.path().join("m.gguf")).unwrap());
        (dir, f, expert_vals)
    }

    fn layer0_specs(f: &GgufFile) -> Vec<ExpertSpec> {
        let gate = f.tensor_spec("blk.0.ffn_gate_exps.weight").unwrap();
        let up = f.tensor_spec("blk.0.ffn_up_exps.weight").unwrap();
        let down = f.tensor_spec("blk.0.ffn_down_exps.weight").unwrap();
        (0..2)
            .map(|e| ExpertSpec {
                gate: gate.expert_slice(e).unwrap(),
                up: up.expert_slice(e).unwrap(),
                down: down.expert_slice(e).unwrap(),
                use_gelu: false,
            })
            .collect()
    }

    #[test]
    fn view_mode_returns_correct_expert_bytes() {
        let (_dir, f, expert_vals) = fixture();
        let specs = layer0_specs(&f);
        let source = Arc::new(WeightSource::Gguf(f));
        let store = ExpertStore::new(
            source,
            StreamingConfig { enabled: true, cache: CacheMode::ViewOnly, ..Default::default() },
        );
        store.register_layer(0, specs);

        let got = store.get_many(0, &[1, 0]).unwrap();
        assert_eq!(got.len(), 2);
        // Order matches request order; bytes match the fixture's per-expert data.
        let e1_gate = got[0].expert.gate_proj.as_f32().unwrap();
        assert_eq!(e1_gate, expert_vals[1].as_slice());
        let e0_gate = got[1].expert.gate_proj.as_f32().unwrap();
        assert_eq!(e0_gate, expert_vals[0].as_slice());
        // Unknown layer / expert id -> Err, not panic.
        assert!(store.get_many(7, &[0]).is_err());
        assert!(store.get_many(0, &[5]).is_err());
    }
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --lib streaming::store`
Expected: FAIL — types not found.

- [ ] **Step 3: Write minimal implementation** (`store.rs`)

```rust
//! ExpertStore: budget-accounted expert cache over a retained mmap (spec §1).

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use crate::gguf::GgufFile;
use crate::model::moe::MoeExpert;
use crate::tensor::{Tensor, TensorStorage};

use super::config::{CacheMode, StreamingConfig};
use super::spec::{ExpertSpec, TensorSpec};

/// Retained, mmap-backed weight file. Lives in an Arc for the model's
/// lifetime — the single lifetime change streaming makes (spec §1).
#[derive(Debug)]
pub enum WeightSource {
    Gguf(Arc<GgufFile>),
    // SafeTensors variant arrives in phase 2.
}

impl WeightSource {
    pub fn bytes(&self, spec: &TensorSpec) -> Result<&[u8], String> {
        match self {
            Self::Gguf(f) => f
                .tensor_slice(spec.shard, spec.offset, spec.len)
                .ok_or_else(|| format!("tensor bytes out of range for {}", spec.name)),
        }
    }
}

/// One routed expert, materialized and ready for `MoeExpert::forward`.
#[derive(Debug)]
pub struct CachedExpert {
    pub expert: MoeExpert,
    /// Accounted byte size (0 in ViewOnly mode — views own nothing).
    pub bytes: usize,
    /// Keeps the mmap alive while View-backed tensors reference it.
    _source: Arc<WeightSource>,
}

#[derive(Debug)]
pub struct ExpertStore {
    source: Arc<WeightSource>,
    config: StreamingConfig,
    /// Per-layer expert specs, registered at load time.
    layers: Mutex<HashMap<usize, Vec<ExpertSpec>>>,
}

impl ExpertStore {
    pub fn new(source: Arc<WeightSource>, config: StreamingConfig) -> Self {
        Self { source, config, layers: Mutex::new(HashMap::new()) }
    }

    pub fn register_layer(&self, layer_idx: usize, specs: Vec<ExpertSpec>) {
        self.layers.lock().unwrap().insert(layer_idx, specs);
    }

    /// Fetch the requested experts, in request order (spec §1: the only
    /// API the forward pass uses).
    pub fn get_many(
        &self,
        layer_idx: usize,
        expert_ids: &[usize],
    ) -> Result<Vec<Arc<CachedExpert>>, String> {
        let layers = self.layers.lock().unwrap();
        let specs = layers
            .get(&layer_idx)
            .ok_or_else(|| format!("no experts registered for layer {layer_idx}"))?;
        expert_ids
            .iter()
            .map(|&e| {
                let spec = specs
                    .get(e)
                    .ok_or_else(|| format!("expert {e} out of range in layer {layer_idx}"))?;
                self.materialize_view(spec)
            })
            .collect()
    }

    /// ViewOnly (1a): zero-copy tensors pointing into the mmap.
    fn materialize_view(&self, spec: &ExpertSpec) -> Result<Arc<CachedExpert>, String> {
        let mk = |ts: &TensorSpec| -> Result<Tensor, String> {
            let bytes = self.source.bytes(ts)?;
            // SAFETY: `bytes` points into the mmap held by `self.source`;
            // CachedExpert carries an Arc to that source, so the view cannot
            // outlive the mapping.
            let storage = unsafe { TensorStorage::view(bytes.as_ptr(), bytes.len()) };
            let mut t = unsafe {
                Tensor::from_storage(storage, ts.shape.clone(), ts.dtype, 0)
            }
            .map_err(|e| format!("view tensor for {}: {e}", ts.name))?;
            t.set_name(ts.name.clone());
            Ok(t)
        };
        Ok(Arc::new(CachedExpert {
            expert: MoeExpert {
                gate_proj: mk(&spec.gate)?,
                up_proj: mk(&spec.up)?,
                down_proj: mk(&spec.down)?,
                use_gelu: spec.use_gelu,
            },
            bytes: 0,
            _source: Arc::clone(&self.source),
        }))
    }
}
```

`mod.rs`: `mod store;` + `pub use store::{CachedExpert, ExpertStore, WeightSource};`

In `src/backend/mod.rs`, add to the `BackendError` enum:

```rust
    #[error("streaming: {0}")]
    Streaming(String),
```

(Note: `self.config` is read in Task 6; if clippy flags it unused here,
allow `dead_code` on the field temporarily rather than removing it.)

- [ ] **Step 4: Run test to verify it passes**

Run: `cargo test --lib streaming::store`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/model/streaming src/backend/mod.rs
git commit -m "LR: feat(streaming): ExpertStore with zero-copy ViewOnly mode"
```

---

### Task 5: ExpertBank + MoeLayer forward integration

**Files:**
- Modify: `src/model/moe.rs` (`MoeLayer` struct ~line 290, `forward` ~line 338, plus `MoeLayer::new` ~line 305)

**Interfaces:**
- Consumes: `ExpertStore::get_many`, `CachedExpert` (Task 4)
- Produces:
  - `pub enum ExpertBank { Resident(Vec<MoeExpert>), Streamed { store: Arc<crate::model::streaming::ExpertStore>, layer_idx: usize, num_experts: usize } }`
  - `MoeLayer.experts: ExpertBank` (was `Vec<MoeExpert>`)
  - `ExpertBank::len(&self) -> usize`, `ExpertBank::as_resident(&self) -> Option<&Vec<MoeExpert>>` and `as_resident_mut` (compat accessors for existing call sites, e.g. the CUDA path and tests that index experts directly)

**Note for the implementer:** `MoeLayer.experts` is a public field. After
changing its type, run `cargo check --all-features 2>&1 | head -50` and fix
every use site: sites that *construct* (`moe_layer.experts = experts;` in
`loader.rs:1902` and `deepseek.rs` ~line 931-935 region) wrap in
`ExpertBank::Resident(...)`; sites that *read* go through `as_resident()`
(they are all resident-path code today — GPU upload, tests). Do not change
their behavior.

- [ ] **Step 1: Write the failing test** (in `src/model/moe.rs` `#[cfg(test)]`; reuses Task 4's GGUF fixture pattern — factor the fixture builder into `src/model/streaming/store.rs` as `#[cfg(test)] pub(crate) fn test_fixture()` returning `(TempDir, Arc<GgufFile>, Vec<ExpertSpec>)` so both test modules share it)

```rust
#[test]
fn streamed_forward_bit_identical_to_resident() {
    use crate::model::streaming::{
        store::test_fixture, CacheMode, ExpertStore, StreamingConfig, WeightSource,
    };
    let (_dir, f, specs) = test_fixture();
    let backend = crate::backend::cpu::CpuBackend::new();

    // Resident bank: load experts eagerly via extract-style copies.
    let resident: Vec<MoeExpert> = specs
        .iter()
        .map(|s| MoeExpert {
            gate_proj: {
                let b = f.tensor_slice(s.gate.shard, s.gate.offset, s.gate.len).unwrap();
                Tensor::new(b.to_vec(), s.gate.shape.clone(), s.gate.dtype).unwrap()
            },
            up_proj: {
                let b = f.tensor_slice(s.up.shard, s.up.offset, s.up.len).unwrap();
                Tensor::new(b.to_vec(), s.up.shape.clone(), s.up.dtype).unwrap()
            },
            down_proj: {
                let b = f.tensor_slice(s.down.shard, s.down.offset, s.down.len).unwrap();
                Tensor::new(b.to_vec(), s.down.shape.clone(), s.down.dtype).unwrap()
            },
            use_gelu: false,
        })
        .collect();

    let store = Arc::new(ExpertStore::new(
        Arc::new(WeightSource::Gguf(Arc::clone(&f))),
        StreamingConfig { enabled: true, cache: CacheMode::ViewOnly, ..Default::default() },
    ));
    store.register_layer(0, specs.clone());

    let mut layer_r = test_moe_layer(); // helper below: fixed router weights
    layer_r.experts = ExpertBank::Resident(resident);
    let mut layer_s = test_moe_layer();
    layer_s.experts = ExpertBank::Streamed {
        store,
        layer_idx: 0,
        num_experts: specs.len(),
    };

    let x = Tensor::from_f32(&[0.5, -1.0, 2.0, 0.25], vec![4]).unwrap();
    let out_r = layer_r.forward(&x, &backend).unwrap();
    let out_s = layer_s.forward(&x, &backend).unwrap();
    // THE oracle: byte-identical output (spec §7).
    assert_eq!(out_r.data(), out_s.data());
}
```

Include the helper in the same test module (a 4-dim, 2-expert, top-2 layer
with deterministic router weights):

```rust
fn test_moe_layer() -> MoeLayer {
    let config = MoeConfig {
        num_experts: 2,
        num_experts_per_token: 2,
        expert_hidden_dim: 8,
        num_shared_experts: 0,
        aux_loss_coef: 0.0,
        normalize_router_logits: false,
    };
    let mut layer = MoeLayer::new(4, config);
    let router_w: Vec<f32> = (0..4 * 2).map(|i| (i as f32) * 0.1).collect();
    layer.router = MoeRouter::from_weight(
        Tensor::from_f32(&router_w, vec![4, 2]).unwrap(),
        2,
        false,
    );
    layer
}
```

(If `MoeRouter::from_weight`'s expected shape is `[num_experts, hidden]`
rather than `[hidden, num_experts]`, match whatever `load_moe_layer` at
`loader.rs:1811-1816` produces — the test only needs determinism.)

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --lib streamed_forward_bit_identical_to_resident`
Expected: FAIL — `ExpertBank` not found.

- [ ] **Step 3: Write the implementation**

In `src/model/moe.rs`:

```rust
/// Routed experts: fully resident (default) or streamed from disk on
/// demand through an ExpertStore (spec §1). Dense/shared experts are
/// always resident.
#[derive(Debug)]
pub enum ExpertBank {
    Resident(Vec<MoeExpert>),
    Streamed {
        store: Arc<crate::model::streaming::ExpertStore>,
        layer_idx: usize,
        num_experts: usize,
    },
}

impl ExpertBank {
    pub fn len(&self) -> usize {
        match self {
            Self::Resident(v) => v.len(),
            Self::Streamed { num_experts, .. } => *num_experts,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn as_resident(&self) -> Option<&Vec<MoeExpert>> {
        match self {
            Self::Resident(v) => Some(v),
            Self::Streamed { .. } => None,
        }
    }

    pub fn as_resident_mut(&mut self) -> Option<&mut Vec<MoeExpert>> {
        match self {
            Self::Resident(v) => Some(v),
            Self::Streamed { .. } => None,
        }
    }
}
```

Change `MoeLayer.experts` to `pub experts: ExpertBank` and in
`MoeLayer::new` wrap the constructed vec: `experts: ExpertBank::Resident(experts)`.

In `MoeLayer::forward`, replace the per-token expert loop (currently
`self.experts[expert_idx].forward(...)` inside the `par_iter` at
`moe.rs:369-378`) with a bank-dispatched fetch **before** the rayon loop:

```rust
            // Resolve this token's routed experts once, up front. For the
            // streamed bank this is the get_many fetch (spec §1); for the
            // resident bank it borrows in place. `fetched` keeps streamed
            // Arcs alive across the parallel compute below.
            let fetched: Vec<std::sync::Arc<crate::model::streaming::CachedExpert>>;
            let expert_refs: Vec<&MoeExpert> = match &self.experts {
                ExpertBank::Resident(v) => indices.iter().map(|&i| &v[i]).collect(),
                ExpertBank::Streamed { store, layer_idx, .. } => {
                    fetched = store
                        .get_many(*layer_idx, indices)
                        .map_err(crate::backend::BackendError::Streaming)?;
                    fetched.iter().map(|c| &c.expert).collect()
                }
            };

            let expert_results: Vec<(Vec<f32>, f32)> = expert_refs
                .par_iter()
                .zip(weights.par_iter())
                .map(|(expert, &weight)| {
                    let out = expert
                        .forward(&token_input, backend)
                        .expect("expert forward failed");
                    (out.as_f32().unwrap().to_vec(), weight)
                })
                .collect();
```

(`indices: &Vec<usize>` per token from `selection.indices` — adjust the
borrow to `indices.as_slice()` as needed.)

Then fix all compile errors at other `experts` use sites per the task note
(wrap constructors in `ExpertBank::Resident`, readers via `as_resident()`).

- [ ] **Step 4: Run tests to verify pass**

Run: `cargo test --lib` then `cargo check --all-features`
Expected: all lib tests PASS including `streamed_forward_bit_identical_to_resident`; all features compile.

- [ ] **Step 5: Commit**

```bash
git add -A src/
git commit -m "LR: feat(streaming): ExpertBank with streamed forward dispatch in MoeLayer"
```

---

### Task 6: LRU cache mode with budget accounting and stats

**Files:**
- Modify: `src/model/streaming/store.rs`

**Interfaces:**
- Consumes: everything from Task 4
- Produces:
  - LRU path inside `ExpertStore::get_many` when `config.cache == CacheMode::Lru`
  - `ExpertStore::stats(&self) -> StoreStats` where `StoreStats { pub hits: u64, pub misses: u64, pub bytes_read: u64, pub evictions: u64, pub resident_bytes: u64 }`
  - Semantics (spec §1): budget counts all live entries including
    evicted-but-referenced; eviction pops LRU tail until under budget;
    fetches within one `get_many` run in parallel bounded by `io_threads`

**Implementation notes (agreed design, not optional):**
- Cache state: `Mutex<CacheState>` with `entries: HashMap<(usize, usize), Arc<CachedExpert>>` and `order: Vec<(usize, usize)>` (front = LRU; a `Vec` with retain is fine at phase-1 scale — thousands of entries, not millions).
- `resident_bytes` accounting: increment on insert; on eviction decrement
  only `Arc::strong_count == 1` entries' bytes immediately — otherwise move
  the key to an `evicted_pending: Vec<Arc<CachedExpert>>` drained (bytes
  decremented for entries whose refcount reached 1) at the top of each
  `get_many`. This implements "reclaim on last-ref drop" observably.
- Miss fetch: collect misses, drop the lock, copy bytes out of the mmap in
  parallel via `std::thread::scope` with at most `io_threads` concurrent
  chunks, re-lock, insert (if a racing `get_many` inserted first, keep the
  existing entry and count a hit).
- Owned materialization: same as `materialize_view` but with
  `Tensor::new(bytes.to_vec(), ...)` and `bytes: <sum of 3 tensor lens>`.

- [ ] **Step 1: Write the failing tests** (in `store.rs` tests; extend `test_fixture` to take `n_experts: usize` so eviction tests can use 4 experts)

```rust
#[test]
fn lru_hits_misses_and_eviction() {
    let (_dir, f, specs) = test_fixture_n(4);
    let per_expert_bytes: usize = specs[0].gate.len + specs[0].up.len + specs[0].down.len;
    let source = Arc::new(WeightSource::Gguf(f));
    // Budget fits exactly 2 experts.
    let store = ExpertStore::new(
        source,
        StreamingConfig {
            enabled: true,
            cache: CacheMode::Lru,
            budget_bytes: Some((per_expert_bytes * 2) as u64),
            ..Default::default()
        },
    );
    store.register_layer(0, specs);

    let a = store.get_many(0, &[0, 1]).unwrap(); // 2 misses
    drop(a);
    let s = store.stats();
    assert_eq!(s.misses, 2);
    assert_eq!(s.resident_bytes, (per_expert_bytes * 2) as u64);

    let b = store.get_many(0, &[0]).unwrap(); // hit
    drop(b);
    assert_eq!(store.stats().hits, 1);

    let c = store.get_many(0, &[2]).unwrap(); // miss -> evicts LRU (expert 1)
    drop(c);
    let s = store.stats();
    assert_eq!(s.misses, 3);
    assert_eq!(s.evictions, 1);
    assert!(s.resident_bytes <= (per_expert_bytes * 2) as u64);

    let d = store.get_many(0, &[1]).unwrap(); // evicted -> miss again
    drop(d);
    assert_eq!(store.stats().misses, 4);
}

#[test]
fn evicted_entry_stays_valid_while_referenced() {
    let (_dir, f, specs) = test_fixture_n(4);
    let per_expert_bytes: usize = specs[0].gate.len + specs[0].up.len + specs[0].down.len;
    let source = Arc::new(WeightSource::Gguf(f));
    let store = ExpertStore::new(
        source,
        StreamingConfig {
            enabled: true,
            cache: CacheMode::Lru,
            budget_bytes: Some(per_expert_bytes as u64), // fits exactly 1
            ..Default::default()
        },
    );
    store.register_layer(0, specs);

    let held = store.get_many(0, &[0]).unwrap();
    let _evictor = store.get_many(0, &[1]).unwrap(); // forces eviction of 0
    // Held Arc still reads valid data (spec §1 accounting semantics)...
    let gate = held[0].expert.gate_proj.as_f32().unwrap();
    assert_eq!(gate[0], 0.0); // expert 0's first fixture value
    // ...and its bytes remain accounted until dropped.
    assert!(store.stats().resident_bytes >= per_expert_bytes as u64);
    drop(held);
    let _touch = store.get_many(0, &[1]).unwrap(); // drains pending reclaim
    assert!(store.stats().resident_bytes <= (per_expert_bytes * 2) as u64);
}

#[test]
fn lru_bit_identical_to_view_mode() {
    let (_dir, f, specs) = test_fixture_n(2);
    let mk = |mode| {
        let store = ExpertStore::new(
            Arc::new(WeightSource::Gguf(Arc::clone(&f))),
            StreamingConfig { enabled: true, cache: mode, ..Default::default() },
        );
        store.register_layer(0, specs.clone());
        store
    };
    let view = mk(CacheMode::ViewOnly);
    let lru = mk(CacheMode::Lru);
    let a = view.get_many(0, &[0, 1]).unwrap();
    let b = lru.get_many(0, &[0, 1]).unwrap();
    for (x, y) in a.iter().zip(b.iter()) {
        assert_eq!(x.expert.gate_proj.data(), y.expert.gate_proj.data());
        assert_eq!(x.expert.up_proj.data(), y.expert.up_proj.data());
        assert_eq!(x.expert.down_proj.data(), y.expert.down_proj.data());
    }
}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --lib streaming::store`
Expected: FAIL — `stats`/`StoreStats`/`test_fixture_n` missing; LRU asserts fail.

- [ ] **Step 3: Implement** per the implementation notes above. Stats struct:

```rust
/// Snapshot of streaming cache counters (spec §1: stats are first-class —
/// the acceptance perf report reads these).
#[derive(Debug, Clone, Copy, Default)]
pub struct StoreStats {
    pub hits: u64,
    pub misses: u64,
    pub bytes_read: u64,
    pub evictions: u64,
    pub resident_bytes: u64,
}
```

Keep counters as plain fields inside the `Mutex<CacheState>` (no atomics
needed while all mutation happens under the lock; the bounded parallel
fetch happens outside the lock and reports back).

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test --lib streaming::store`
Expected: PASS (all store tests, old and new)

- [ ] **Step 5: Commit**

```bash
git add src/model/streaming
git commit -m "LR: feat(streaming): LRU cache with budget accounting and stats"
```

---

### Task 7: Budget floor validation

**Files:**
- Modify: `src/model/streaming/store.rs`

**Interfaces:**
- Produces: `ExpertStore::validate_budget(&self, top_k: usize) -> Result<(), String>` — computes floor = `top_k × max expert bytes across registered layers × 2` (the ×2 is the in-flight-reference headroom, spec §6) and errors with the computed minimum if `budget_bytes` is below it. Called once after all layers are registered (wired in Task 8). ViewOnly mode always passes.

- [ ] **Step 1: Write the failing test**

```rust
#[test]
fn budget_floor_rejects_tiny_budget() {
    let (_dir, f, specs) = test_fixture_n(2);
    let per_expert: usize = specs[0].gate.len + specs[0].up.len + specs[0].down.len;
    let mk = |budget: u64| {
        let store = ExpertStore::new(
            Arc::new(WeightSource::Gguf(Arc::clone(&f))),
            StreamingConfig {
                enabled: true,
                cache: CacheMode::Lru,
                budget_bytes: Some(budget),
                ..Default::default()
            },
        );
        store.register_layer(0, specs.clone());
        store
    };
    // top_k=2 -> floor = 2 * per_expert * 2.
    let err = mk(1024).validate_budget(2).unwrap_err();
    assert!(err.contains(&format!("{}", 2 * per_expert * 2)), "err was: {err}");
    assert!(mk((2 * per_expert * 2) as u64).validate_budget(2).is_ok());
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --lib budget_floor_rejects_tiny_budget`
Expected: FAIL — method missing.

- [ ] **Step 3: Implement**

```rust
    /// Spec §6: fail fast at load if the budget can't hold the largest
    /// single-layer working set. Floor = top_k × largest expert × 2
    /// (headroom absorbs the in-flight-reference transient).
    pub fn validate_budget(&self, top_k: usize) -> Result<(), String> {
        if self.config.cache == CacheMode::ViewOnly {
            return Ok(());
        }
        let Some(budget) = self.config.budget_bytes else { return Ok(()) };
        let layers = self.layers.lock().unwrap();
        let max_expert = layers
            .values()
            .flat_map(|specs| specs.iter())
            .map(|s| s.gate.len + s.up.len + s.down.len)
            .max()
            .unwrap_or(0);
        let floor = (top_k * max_expert * 2) as u64;
        if budget < floor {
            return Err(format!(
                "--streaming-budget {budget} is below the minimum working set: \
                 need at least {floor} bytes (top_k={top_k} × largest expert \
                 {max_expert} bytes × 2 headroom)"
            ));
        }
        Ok(())
    }
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cargo test --lib budget_floor_rejects_tiny_budget`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/model/streaming
git commit -m "LR: feat(streaming): budget floor validation with computed minimum"
```

---

### Task 8: Loader integration — streamed GGUF load path

**Files:**
- Modify: `src/model/loader.rs` — `ModelLoader` struct (~line 26 region: change `gguf: GgufFile` field to `gguf: Arc<GgufFile>`; add `streaming: StreamingConfig` and `expert_store: Mutex<Option<Arc<ExpertStore>>>` fields), `load_moe_layer` (~line 1796), and the `ModelSource` trait (~lines 842-862 region)

**Interfaces:**
- Consumes: everything above
- Produces:
  - `ModelSource` gains two defaulted methods:
    - `fn streaming_config(&self) -> &StreamingConfig` (default: a `static` disabled config via `std::sync::LazyLock`)
    - `fn expert_store(&self) -> Option<Arc<ExpertStore>>` (default `None`)
    - `fn try_tensor_spec(&self, _name: &str) -> Option<TensorSpec>` (default `None`)
  - `ModelLoader::set_streaming(&mut self, config: StreamingConfig)` — must be called before `build_model`; creates the `Arc<ExpertStore>` over `Arc<WeightSource::Gguf>`
  - `load_moe_layer` streamed branch: when `source.streaming_config().enabled` and all three fused specs resolve, build `ExpertBank::Streamed` (registering `ExpertSpec`s with the store) instead of copying experts
  - After `build_llama_model` returns (inside `ModelLoader`'s build entry), call `store.validate_budget(config.num_experts_per_token)` and surface `Err` as `ModelError::ConfigError`

**The streamed branch in `load_moe_layer`** (replaces lines 1818-1840 when
streaming is on; the resident `else` branch keeps the existing code verbatim):

```rust
    let store = source.expert_store();
    let streaming = source.streaming_config().enabled && store.is_some();

    let experts = if streaming {
        let store = store.unwrap();
        let gate_spec = source.try_tensor_spec(&format!("{prefix}.ffn_gate_exps.weight"));
        let up_spec = source.try_tensor_spec(&format!("{prefix}.ffn_up_exps.weight"));
        let down_spec = source.try_tensor_spec(&format!("{prefix}.ffn_down_exps.weight"));
        match (gate_spec, up_spec, down_spec) {
            (Some(g), Some(u), Some(d)) => {
                let specs: Vec<ExpertSpec> = (0..num_experts)
                    .map(|e| -> ModelResult<ExpertSpec> {
                        Ok(ExpertSpec {
                            gate: g.expert_slice(e).map_err(ModelError::ConfigError)?,
                            up: u.expert_slice(e).map_err(ModelError::ConfigError)?,
                            down: d.expert_slice(e).map_err(ModelError::ConfigError)?,
                            use_gelu: config.uses_gelu,
                        })
                    })
                    .collect::<ModelResult<_>>()?;
                store.register_layer(layer_idx, specs);
                ExpertBank::Streamed { store, layer_idx, num_experts }
            }
            _ => {
                return Err(ModelError::ConfigError(format!(
                    "streaming enabled but fused expert tensors missing for layer {layer_idx}"
                )));
            }
        }
    } else {
        // ... existing eager per-expert copy loop, unchanged, ending in
        // ExpertBank::Resident(experts)
    };
```

GGUF `try_tensor_spec` impl on `ModelLoader` delegates to
`self.gguf.tensor_spec(name)`. Shared experts / router / norms stay on the
existing eager path untouched.

- [ ] **Step 1: Write the failing test** (integration test `tests/streaming_bit_identity.rs` — a full synthetic MoE model. Build the GGUF with `GgufBuilder` including the minimum metadata `ModelLoader` needs for a tiny Qwen3-MoE-style config. Copy the metadata key set from the existing synthetic-GGUF test in `src/model/deepseek.rs` (~line 1368 test module, which already writes a loadable MoE GGUF) — reuse its builder helper if it is `pub(crate)`, otherwise lift the key list. Model shape: 2 layers, hidden 32, 4 experts, top-2, F32.)

```rust
//! Spec §7 oracle: streamed CPU output is byte-identical to resident.
//! Greedy decoding only — byte identity is meaningless under sampling.

use llama_rs::model::streaming::{CacheMode, StreamingConfig};

mod common; // fixture builder shared with future streaming tests

#[test]
fn streamed_generation_bit_identical_to_resident() {
    let (dir, gguf_path) = common::write_tiny_moe_gguf(); // 2 layers, 4 experts, top-2, F32
    let _keep = dir;

    let run = |streaming: Option<StreamingConfig>| -> Vec<u8> {
        let mut loader = llama_rs::model::ModelLoader::open(&gguf_path).unwrap();
        if let Some(cfg) = streaming {
            loader.set_streaming(cfg);
        }
        let model = loader.build_model().unwrap();
        // Greedy-decode 8 tokens from a fixed prompt of token ids.
        common::greedy_tokens_bytes(&model, &[1, 2, 3], 8)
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
        // Pathologically tiny-but-valid budget: floor exactly (forces
        // eviction every layer). common computes it from the fixture.
        budget_bytes: Some(common::floor_budget()),
        ..Default::default()
    }));

    assert_eq!(resident, view, "ViewOnly must be bit-identical");
    assert_eq!(resident, lru_tiny, "LRU under eviction pressure must be bit-identical");
}
```

`tests/common/mod.rs` provides `write_tiny_moe_gguf()`, `floor_budget()`,
and `greedy_tokens_bytes(model, prompt, n) -> Vec<u8>` (runs the model's
forward + argmax loop directly — no sampling; serialize chosen token ids
as LE bytes). The implementer writes these against the actual
`ModelLoader`/`LlamaModel` public API (`ModelLoader::open` /
`build_model` names may differ slightly — match the constructor used by
`src/main.rs`; the deepseek synthetic test shows the working pattern).

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --test streaming_bit_identity`
Expected: FAIL — `set_streaming` missing / `ExpertBank` never streamed.

- [ ] **Step 3: Implement** the loader changes per the interface block:
`Arc<GgufFile>`, `set_streaming` (constructs `Arc<ExpertStore>` with
`WeightSource::Gguf(Arc::clone(&self.gguf))`), the three `ModelSource`
methods (+ GGUF impls), the streamed branch in `load_moe_layer`, and the
`validate_budget` call after layer loading (map `Err(msg)` to
`ModelError::ConfigError(msg)`).

- [ ] **Step 4: Run tests**

Run: `cargo test --test streaming_bit_identity && cargo test --lib && cargo check --all-features`
Expected: all PASS / compile clean.

- [ ] **Step 5: Commit**

```bash
git add -A src/ tests/
git commit -m "LR: feat(streaming): streamed GGUF load path with bit-identity oracle test"
```

---

### Task 9: DeepSeek path wiring

**Files:**
- Modify: `src/model/deepseek.rs` (the MoE assembly at ~lines 907-960 where `split_experts` builds `Vec<MoeExpert>`)

**Interfaces:**
- Consumes: `ExpertBank`, `ExpertSpec`, `source.expert_store()` / `try_tensor_spec()` (Task 8)
- Produces: DeepSeek routed experts honor streaming exactly like `load_moe_layer`; shared experts remain eager (they are dense-core by spec §1)

**Note:** DeepSeek's fused tensors are expert-major `[n_experts, out, in]`
(see the `split_experts` doc comment at `deepseek.rs:650` and the byte math
at `:675`: `per_bytes = bytes.len() / n_experts`, contiguous per-expert
chunks). `TensorSpec::expert_slice` from Task 2 assumes the expert dim is
`shape[2]` — DeepSeek specs from `try_tensor_spec` carry GGUF dims where
the expert-major layout means the *byte* math (contiguous equal chunks) is
identical; add `TensorSpec::expert_slice_major(&self, expert_idx, n_experts)`
that splits `len` into `n_experts` equal chunks (mirroring `split_experts`'s
`per_bytes` computation, including its divisibility error) and sets shape to
the per-expert 2D shape. Use it here.

- [ ] **Step 1: Write the failing test** (unit test in `deepseek.rs`'s existing test module, next to the synthetic-GGUF test at ~line 1368: load the existing synthetic DeepSeek MoE GGUF twice — resident vs `set_streaming(ViewOnly)` — run the existing forward used by that test, assert byte-equal outputs)

```rust
#[test]
fn deepseek_streamed_forward_bit_identical() {
    // Reuses the synthetic DeepSeek GGUF fixture from the test above.
    let (dir, path) = write_synthetic_deepseek_gguf(); // existing helper in this module
    let _keep = dir;
    let out_resident = load_and_forward(&path, None);
    let out_streamed = load_and_forward(
        &path,
        Some(crate::model::streaming::StreamingConfig {
            enabled: true,
            cache: crate::model::streaming::CacheMode::ViewOnly,
            ..Default::default()
        }),
    );
    assert_eq!(out_resident, out_streamed);
}
```

(`load_and_forward` is a small local helper: open loader, optionally
`set_streaming`, build, run one forward on a fixed token, return
`out.data().to_vec()`. If the existing fixture helper has a different name,
use it — the pattern at deepseek.rs:1368+ is the source of truth.)

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --lib deepseek_streamed_forward_bit_identical`
Expected: FAIL — DeepSeek path still materializes experts eagerly, so it
passes trivially ONLY if the streamed branch is unreachable; assert first
that streaming actually engaged: add to the test
`assert!(model_uses_streamed_bank(&model))` via a small
`#[cfg(test)]` accessor, so the un-wired state fails.

- [ ] **Step 3: Implement**: add `expert_slice_major` to `spec.rs` (with a
unit test mirroring Task 2's, asserting equal-chunk offsets and the
divisibility error), then wrap the DeepSeek routed-expert assembly in the
same `if streaming` branch shape as Task 8, building `ExpertBank::Streamed`
and registering specs. Shared experts stay eager.

- [ ] **Step 4: Run tests**

Run: `cargo test --lib deepseek && cargo test --lib streaming`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/model/deepseek.rs src/model/streaming
git commit -m "LR: feat(streaming): DeepSeek routed experts through ExpertBank"
```

---

### Task 10: Concurrency stress test

**Files:**
- Modify: `src/model/streaming/store.rs` (test only — plus any bug fixes it exposes)

- [ ] **Step 1: Write the test**

```rust
#[test]
fn get_many_parallel_stress_holds_invariants() {
    let (_dir, f, specs) = test_fixture_n(8);
    let per_expert: usize = specs[0].gate.len + specs[0].up.len + specs[0].down.len;
    let store = Arc::new(ExpertStore::new(
        Arc::new(WeightSource::Gguf(f)),
        StreamingConfig {
            enabled: true,
            cache: CacheMode::Lru,
            budget_bytes: Some((per_expert * 3) as u64), // heavy eviction pressure
            io_threads: 4,
            ..Default::default()
        },
    ));
    store.register_layer(0, specs.clone());

    std::thread::scope(|s| {
        for t in 0..8 {
            let store = Arc::clone(&store);
            s.spawn(move || {
                for i in 0..200 {
                    let ids = [(t + i) % 8, (t + i + 3) % 8];
                    let got = store.get_many(0, &ids).unwrap();
                    // Data correctness under contention: first value of
                    // expert e's gate is (e * 1000) per the fixture.
                    for (arc, &e) in got.iter().zip(ids.iter()) {
                        let v = arc.expert.gate_proj.as_f32().unwrap();
                        assert_eq!(v[0], (e * 1000) as f32);
                    }
                }
            });
        }
    });

    let s = store.stats();
    assert_eq!(s.hits + s.misses, 8 * 200 * 2);
    // With nothing held, resident bytes must be back within budget.
    let _drain = store.get_many(0, &[0]).unwrap();
    assert!(store.stats().resident_bytes <= (per_expert * 4) as u64);
}
```

- [ ] **Step 2: Run it (this test should pass if Task 6 is correct — a failure here is a real bug to fix, not a red-green step)**

Run: `cargo test --lib get_many_parallel_stress_holds_invariants -- --nocapture`
Expected: PASS with no deadlock (if it hangs or fails, fix the store — the
usual suspects are lock-held-across-fetch and double-insert accounting).

- [ ] **Step 3: Commit**

```bash
git add src/model/streaming
git commit -m "LR: test(streaming): parallel get_many stress with eviction pressure"
```

---

### Task 11: CLI + engine wiring, docs, changelog

**Files:**
- Modify: `src/main.rs` — add to the existing clap `Parser`/`Args` struct that holds model-load flags (locate with `grep -n "gpu\|threads" src/main.rs | head`):

```rust
    /// Stream MoE expert weights from disk instead of loading them into RAM
    /// (for models larger than RAM). Opt-in; see docs.
    #[arg(long, default_value_t = false)]
    streaming: bool,

    /// RAM budget for the streaming expert cache: "50%", "24G", "512M", or bytes.
    /// Default: 50% of available RAM.
    #[arg(long, value_name = "SIZE")]
    streaming_budget: Option<String>,

    /// Loader threads for streaming fetches.
    #[arg(long, default_value_t = 8)]
    streaming_io_threads: usize,

    /// Streaming cache mode: "lru" (default) or "off" (zero-copy debug mode).
    #[arg(long, default_value = "lru")]
    streaming_cache: String,
```

- Modify: `src/engine.rs` — the engine's model-load path (locate the
  `ModelLoader` construction with `grep -n "ModelLoader" src/engine.rs`):
  accept an `Option<StreamingConfig>` in the engine's load options struct
  (follow whatever options pattern already carries e.g. GPU choice) and call
  `loader.set_streaming(cfg)` when present. Available RAM for the budget
  default/percent: read `/proc/meminfo` `MemAvailable` on Linux, falling
  back to `50% of total` — put this helper in `streaming/config.rs` as
  `available_ram_bytes() -> u64` with a unit test asserting it returns > 0.
- Modify: `CHANGELOG.md` — add an Unreleased entry:
  `- feat(streaming): opt-in --streaming mode streams MoE expert weights from disk (phase 1: CPU + GGUF; LRU cache, budget accounting, bit-identical to resident)`
- Modify: `README.md` — short "Weight streaming (experimental)" subsection
  under the features/usage area: what it does, the four flags, the honest
  cold-performance caveat, pointer to the spec doc.

- [ ] **Step 1: Write the failing test** (CLI parse test — in `src/main.rs`'s test module if one exists, else a unit test on a small `fn streaming_config_from_flags(streaming: bool, budget: Option<&str>, io_threads: usize, cache: &str, available_ram: u64) -> Result<StreamingConfig, String>` placed in `streaming/config.rs` and called from main)

```rust
#[test]
fn flags_to_config() {
    let c = streaming_config_from_flags(true, Some("10%"), 4, "off", 1000).unwrap();
    assert!(c.enabled);
    assert_eq!(c.budget_bytes, Some(100));
    assert_eq!(c.io_threads, 4);
    assert_eq!(c.cache, CacheMode::ViewOnly);
    let d = streaming_config_from_flags(false, None, 8, "lru", 1000).unwrap();
    assert!(!d.enabled);
    assert!(streaming_config_from_flags(true, None, 8, "bogus", 1000).is_err());
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --lib flags_to_config`
Expected: FAIL — function missing.

- [ ] **Step 3: Implement** `streaming_config_from_flags` + `available_ram_bytes` in `config.rs`, the clap fields, and the engine plumbing. Update CHANGELOG.md and README.md as specified.

- [ ] **Step 4: Verify end-to-end**

Run: `cargo test --lib && cargo test --test streaming_bit_identity && cargo build --features cli && cargo test`
Expected: all PASS; full suite green.

Then a manual smoke (any small local MoE GGUF, if one is on disk):
`target/debug/llama-rs --model <path> --streaming --streaming-budget 4G --prompt "hello" -n 8`
Expected: coherent tokens; log line with final `StoreStats`. (Add a
`tracing::info!` dump of `store.stats()` at end of generation as part of
this task — the perf report needs it.)

- [ ] **Step 5: Commit**

```bash
git add -A
git commit -m "LR: feat(streaming): --streaming CLI flags, engine wiring, docs"
```

---

## Verification checklist (end of phase 1)

- [ ] `cargo test` fully green, `cargo check --all-features` clean
- [ ] Bit-identity holds across ViewOnly / LRU / tiny-budget (Task 8 test)
- [ ] `--streaming` off → `git diff`-level zero behavior change (existing test suite is the regression net)
- [ ] Stats logged at generation end
- [ ] Bounded-memory check (manual, needs a small real MoE GGUF on disk,
      e.g. DeepSeek V2-Lite): run under
      `systemd-run --user --scope --property=MemoryMax=<dense+budget+1G> -- target/release/llama-rs --model <path> --streaming --streaming-budget 2G --prompt "..." -n 32`
      — process must not be OOM-killed and output must match the
      non-streaming run of the same prompt (spec §7)
- [ ] Do NOT merge/PR without user sign-off (user rule: window for audit commands first)

## Out of scope (later phases per spec)

Learning cache/pinning (phase 3), async prefetch + batch-union (phase 4),
SafeTensors (phase 2), CUDA hybrid (phase 5), GLM/DSA (6), MTP (7),
converter (8), KV persistence (9). The 671B acceptance run happens once
phases 1+3+4 make it practical; phase 1's deliverable is correctness +
bounded memory, proven on small MoE models.
