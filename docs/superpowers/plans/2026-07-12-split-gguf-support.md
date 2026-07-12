# Split GGUF Support Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Load and write multi-shard ("split") GGUF models (`model-00001-of-00005.gguf` ...), transparently through the existing `GgufFile`/`GgufBuilder` APIs.

**Architecture:** `GgufFile::open` gains directory-input and multi-shard-merge logic (new private helpers + a new `TensorInfo.shard` field); a small standalone `split` module owns the filename convention (parse + build); `GgufBuilder` gains an opt-in `write_to_file_split` that bins tensors across shard files; `quantize_model` threads an optional shard-size limit through to it. No public struct shapes change except one new field on `TensorInfo` and one new method each on `GgufData`/`GgufWriter`/`GgufBuilder`.

**Tech Stack:** Rust, `memmap2` (already a dependency), no new crates.

## Global Constraints

- Clean room: do not read/reference llama.cpp or any other inference engine source. Design is from the GGUF format's own documented split conventions (filename `{stem}-{NNNNN}-of-{MMMMM}.gguf`, metadata keys `split.no`/`split.count` as UINT16, `split.tensors.count` as INT32).
- Zero behavior change for non-split files and for `write_to_file`/`write_to_file_split(_, None)` — this is the existing regression surface (~8 call sites of `GgufFile::open`) and must stay untouched.
- No new public wrapper type. `GgufFile`, `GgufData`, `GgufBuilder` keep their existing public shape (additive only).
- Directory-path input to `GgufFile::open` resolves to: the file matching `*-00001-of-*.gguf` if present, else the sole `.gguf` file, else an error naming the ambiguous candidates.

---

### Task 1: `TensorInfo.shard` field + `GgufData::get_u16`

**Files:**
- Modify: `src/gguf/types.rs`
- Modify: `src/gguf/reader.rs:311-339` (`read_tensor_info`, the sole place `TensorInfo` is constructed)

**Interfaces:**
- Produces: `TensorInfo.shard: u32` (which physical shard, within a `GgufFile`'s internal shard list, a tensor's bytes live in; `0` for the common single-file case). `GgufData::get_u16(&self, key: &str) -> Option<u16>`.

- [ ] **Step 1: Write the failing test**

Add to the `tests` module at the bottom of `src/gguf/types.rs`:

```rust
    #[test]
    fn test_get_u16_reads_uint16() {
        let d = data_with("split.count", MetadataValue::Uint16(5));
        assert_eq!(d.get_u16("split.count"), Some(5));
        assert_eq!(d.get_u16("missing"), None);
        // Wrong variant must not be silently coerced.
        let d2 = data_with("split.count", MetadataValue::Uint32(5));
        assert_eq!(d2.get_u16("split.count"), None);
    }
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --lib gguf::types::tests::test_get_u16_reads_uint16`
Expected: FAIL with "no method named `get_u16`"

- [ ] **Step 3: Implement**

In `src/gguf/types.rs`, add the `shard` field to `TensorInfo`:

```rust
pub struct TensorInfo {
    pub name: String,
    pub n_dims: u32,
    pub dims: Vec<u64>,
    pub dtype: GgmlType,
    pub offset: u64,
    /// Index into the owning `GgufFile`'s internal shard list. `0` for an
    /// ordinary single-file GGUF.
    pub shard: u32,
}
```

Add `get_u16` next to `get_u32` on `GgufData`:

```rust
    pub fn get_u16(&self, key: &str) -> Option<u16> {
        match self.metadata.get(key)? {
            MetadataValue::Uint16(v) => Some(*v),
            _ => None,
        }
    }
```

In `src/gguf/reader.rs`, update the `TensorInfo` construction in `read_tensor_info` (around line 332):

```rust
        Ok(TensorInfo {
            name,
            n_dims,
            dims,
            dtype,
            offset,
            shard: 0,
        })
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test --lib gguf::types::tests`
Expected: PASS (all tests in the module, including the new one)

Run: `cargo build --lib`
Expected: builds cleanly (confirms the new `TensorInfo` field didn't break the one construction site)

- [ ] **Step 5: Commit**

```bash
git add src/gguf/types.rs src/gguf/reader.rs
git commit -m "LR: feat(gguf): add TensorInfo.shard field and GgufData::get_u16"
```

---

### Task 2: Split filename convention module

**Files:**
- Create: `src/gguf/split.rs`
- Modify: `src/gguf/mod.rs` (add `mod split;` declaration)

**Interfaces:**
- Produces:
  - `pub(crate) struct SplitName { pub stem: String, pub no: u32, pub count: u32 }`
  - `pub(crate) fn parse_split_name(path: &Path) -> Option<SplitName>`
  - `pub(crate) fn split_file_name(stem: &str, no: u32, count: u32) -> String`
  - `pub(crate) fn sibling_shard_path(dir: &Path, stem: &str, no: u32, count: u32) -> PathBuf`

- [ ] **Step 1: Write the failing tests**

Create `src/gguf/split.rs` with just the test module first:

```rust
//! Split-GGUF filename convention: `{stem}-{NNNNN}-of-{MMMMM}.gguf`.

use std::path::{Path, PathBuf};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_split_name_basic() {
        let s = parse_split_name(Path::new("/models/model-00002-of-00005.gguf")).unwrap();
        assert_eq!(s.stem, "model");
        assert_eq!(s.no, 2);
        assert_eq!(s.count, 5);
    }

    #[test]
    fn test_parse_split_name_rejects_non_split_names() {
        assert!(parse_split_name(Path::new("/models/model.gguf")).is_none());
        assert!(parse_split_name(Path::new("/models/model-of-00005.gguf")).is_none());
        assert!(parse_split_name(Path::new("/models/model-00002-of-5.gguf")).is_none());
        assert!(parse_split_name(Path::new("/models/model-00002-of-00005.bin")).is_none());
    }

    #[test]
    fn test_split_file_name_pads_to_five_digits() {
        assert_eq!(split_file_name("model", 1, 12), "model-00001-of-00012.gguf");
    }

    #[test]
    fn test_sibling_shard_path_joins_dir() {
        let p = sibling_shard_path(Path::new("/models"), "model", 3, 5);
        assert_eq!(p, Path::new("/models/model-00003-of-00005.gguf"));
    }
}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --lib gguf::split::tests`
Expected: FAIL to compile — "cannot find function `parse_split_name`" etc.

- [ ] **Step 3: Implement**

Add above the `#[cfg(test)]` block in `src/gguf/split.rs`:

```rust
/// A filename matching the split-GGUF convention.
pub(crate) struct SplitName {
    pub stem: String,
    pub no: u32,
    pub count: u32,
}

/// Parse a split-convention filename. Returns `None` if `path`'s file name
/// doesn't match `{stem}-{NNNNN}-of-{MMMMM}.gguf` (exactly 5 ASCII digits in
/// each numeric field).
pub(crate) fn parse_split_name(path: &Path) -> Option<SplitName> {
    let file_name = path.file_name()?.to_str()?;
    let stem_and_suffix = file_name.strip_suffix(".gguf")?;

    let of_idx = stem_and_suffix.rfind("-of-")?;
    let (prefix, count_part) = (
        &stem_and_suffix[..of_idx],
        &stem_and_suffix[of_idx + 4..],
    );
    if count_part.len() != 5 || !count_part.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }

    if prefix.len() < 6 {
        return None;
    }
    let (base, no_part) = prefix.split_at(prefix.len() - 6);
    let no_part = no_part.strip_prefix('-')?;
    if no_part.len() != 5 || !no_part.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }

    Some(SplitName {
        stem: base.to_string(),
        no: no_part.parse().ok()?,
        count: count_part.parse().ok()?,
    })
}

/// Build the filename for shard `no` of `count`, e.g. `("model", 1, 5)` ->
/// `"model-00001-of-00005.gguf"`.
pub(crate) fn split_file_name(stem: &str, no: u32, count: u32) -> String {
    format!("{stem}-{no:05}-of-{count:05}.gguf")
}

/// Build the path to sibling shard `no` of `count` in `dir`.
pub(crate) fn sibling_shard_path(dir: &Path, stem: &str, no: u32, count: u32) -> PathBuf {
    dir.join(split_file_name(stem, no, count))
}
```

Add `mod split;` to `src/gguf/mod.rs`'s module declarations (alongside `mod reader;` / `mod types;`), keeping alphabetical order:

```rust
mod constants;
mod error;
mod quantize;
mod reader;
mod split;
mod types;
mod writer;
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test --lib gguf::split::tests`
Expected: PASS (4 tests)

- [ ] **Step 5: Commit**

```bash
git add src/gguf/split.rs src/gguf/mod.rs
git commit -m "LR: feat(gguf): add split-filename parse/build helpers"
```

---

### Task 3: Multi-shard reading in `GgufFile::open`

**Files:**
- Modify: `src/gguf/mod.rs`

**Interfaces:**
- Consumes: `TensorInfo.shard` (Task 1), `split::{parse_split_name, sibling_shard_path}` (Task 2), `GgufData::get_u16` (Task 1).
- Produces: `GgufFile::open` now accepts a directory or any shard path and transparently merges split shards. `GgufFile::tensor_data`/`tensor_data_by_index` keep their existing signatures.

- [ ] **Step 1: Write the failing tests**

Add a `tests` module at the bottom of `src/gguf/mod.rs` (create one if none exists — check first: none currently exists in this file):

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::writer::{GgufBuilder, TensorToWrite};
    use std::fs;
    use tempfile::TempDir;

    fn write_single_shard(dir: &std::path::Path, name: &str, no: u32, count: u32, tensor_name: &str, bytes: &[u8]) {
        let mut b = GgufBuilder::new().version(3).architecture("llama");
        if no == 1 {
            b = b.metadata("split.tensors.count", MetadataValue::Int32(2));
        }
        b = b
            .metadata("split.no", MetadataValue::Uint16(no as u16))
            .metadata("split.count", MetadataValue::Uint16(count as u16))
            .tensor(TensorToWrite::new(tensor_name, vec![4], GgmlType::F32, bytes.to_vec()));
        b.write_to_file(dir.join(name)).unwrap();
    }

    #[test]
    fn test_open_merges_split_shards() {
        let dir = TempDir::new().unwrap();
        let a = vec![1.0f32, 2.0, 3.0, 4.0];
        let b = vec![5.0f32, 6.0, 7.0, 8.0];
        write_single_shard(dir.path(), "model-00001-of-00002.gguf", 1, 2, "a.weight", bytemuck::cast_slice(&a));
        write_single_shard(dir.path(), "model-00002-of-00002.gguf", 2, 2, "b.weight", bytemuck::cast_slice(&b));

        // Opening the *second* shard directly must still discover shard 1
        // and merge both.
        let gguf = GgufFile::open(dir.path().join("model-00002-of-00002.gguf")).unwrap();
        assert_eq!(gguf.data.tensors.len(), 2);

        let a_bytes = gguf.tensor_data("a.weight").unwrap();
        assert_eq!(bytemuck::cast_slice::<u8, f32>(a_bytes), &a[..]);
        let b_bytes = gguf.tensor_data("b.weight").unwrap();
        assert_eq!(bytemuck::cast_slice::<u8, f32>(b_bytes), &b[..]);
    }

    #[test]
    fn test_open_directory_resolves_to_shard_one() {
        let dir = TempDir::new().unwrap();
        let a = vec![1.0f32, 2.0, 3.0, 4.0];
        let b = vec![5.0f32, 6.0, 7.0, 8.0];
        write_single_shard(dir.path(), "model-00001-of-00002.gguf", 1, 2, "a.weight", bytemuck::cast_slice(&a));
        write_single_shard(dir.path(), "model-00002-of-00002.gguf", 2, 2, "b.weight", bytemuck::cast_slice(&b));

        let gguf = GgufFile::open(dir.path()).unwrap();
        assert_eq!(gguf.data.tensors.len(), 2);
    }

    #[test]
    fn test_open_missing_sibling_shard_errors() {
        let dir = TempDir::new().unwrap();
        let a = vec![1.0f32, 2.0, 3.0, 4.0];
        write_single_shard(dir.path(), "model-00001-of-00002.gguf", 1, 2, "a.weight", bytemuck::cast_slice(&a));
        // shard 2 deliberately not written

        let err = GgufFile::open(dir.path().join("model-00001-of-00002.gguf")).unwrap_err();
        assert!(matches!(err, GgufError::InvalidData(_) | GgufError::Io(_)));
    }

    #[test]
    fn test_open_non_split_file_unaffected() {
        let dir = TempDir::new().unwrap();
        let mut b = GgufBuilder::new().version(3).architecture("llama");
        b = b.tensor(TensorToWrite::new("a.weight", vec![4], GgmlType::F32, vec![0u8; 16]));
        let path = dir.path().join("model.gguf");
        b.write_to_file(&path).unwrap();

        let gguf = GgufFile::open(&path).unwrap();
        assert_eq!(gguf.data.tensors.len(), 1);
        assert_eq!(gguf.data.tensors[0].shard, 0);
    }
}
```

This test module needs `tempfile` as a dev-dependency. Check `Cargo.toml`'s `[dev-dependencies]` section first — if `tempfile` isn't already there, add it:

```toml
[dev-dependencies]
tempfile = "3"
```

(Run `grep -n "dev-dependencies" -A 5 Cargo.toml` first; if `tempfile` is already listed, skip this edit.)

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --lib gguf::tests::test_open_merges_split_shards`
Expected: FAIL — either a compile error (if `tests` module doesn't exist yet, this step creates it) or, once compiling, an assertion failure / wrong tensor count, since `GgufFile::open` doesn't yet know about `split.count`.

- [ ] **Step 3: Implement**

Replace the whole `GgufFile` impl block in `src/gguf/mod.rs` with:

```rust
use std::path::{Path, PathBuf};

/// High-level GGUF file handle with memory-mapped tensor data. Transparently
/// merges split shards (`{stem}-{NNNNN}-of-{MMMMM}.gguf`) when present.
pub struct GgufFile {
    pub data: GgufData,
    mmaps: Vec<memmap2::Mmap>,
    data_offsets: Vec<u64>,
}

impl GgufFile {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, GgufError> {
        let resolved = Self::resolve_entry_path(path.as_ref())?;
        let (opened_data, opened_mmap) = Self::open_shard(&resolved)?;

        let split_count = opened_data.get_u16("split.count").unwrap_or(0);
        if split_count <= 1 {
            let data_offset = opened_data.data_offset;
            let mut data = opened_data;
            for t in &mut data.tensors {
                t.shard = 0;
            }
            return Ok(Self {
                data,
                mmaps: vec![opened_mmap],
                data_offsets: vec![data_offset],
            });
        }

        let split_no = opened_data.get_u16("split.no").ok_or_else(|| {
            GgufError::InvalidData("split.count present without split.no".into())
        })?;
        let split_name = split::parse_split_name(&resolved).ok_or_else(|| {
            GgufError::InvalidData(format!(
                "{} has split.count metadata but its name doesn't match the \
                 '<stem>-NNNNN-of-MMMMM.gguf' split convention",
                resolved.display()
            ))
        })?;
        let dir = resolved
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));

        let mut pending = Some((split_no, opened_data, opened_mmap));
        let mut shard_datas: Vec<Option<GgufData>> = (0..split_count).map(|_| None).collect();
        let mut mmaps: Vec<Option<memmap2::Mmap>> = (0..split_count).map(|_| None).collect();

        for shard_no in 1..=split_count {
            let idx = (shard_no - 1) as usize;
            let (shard_data, shard_mmap) = match pending.take() {
                Some((n, d, m)) if n == shard_no => (d, m),
                other => {
                    pending = other;
                    let shard_path =
                        split::sibling_shard_path(&dir, &split_name.stem, shard_no, split_count);
                    Self::open_shard(&shard_path).map_err(|e| {
                        GgufError::InvalidData(format!(
                            "failed to open split shard {}: {e}",
                            shard_path.display()
                        ))
                    })?
                }
            };
            shard_datas[idx] = Some(shard_data);
            mmaps[idx] = Some(shard_mmap);
        }

        let mut data_offsets = Vec::with_capacity(split_count as usize);
        let mut all_tensors = Vec::new();
        let mut canonical_header = None;
        let mut canonical_metadata = None;

        for (idx, shard_data) in shard_datas.into_iter().enumerate() {
            let shard_data = shard_data.expect("every shard index populated by the loop above");
            data_offsets.push(shard_data.data_offset);
            if idx == 0 {
                canonical_header = Some(shard_data.header);
                canonical_metadata = Some(shard_data.metadata);
            }
            for mut t in shard_data.tensors {
                t.shard = idx as u32;
                all_tensors.push(t);
            }
        }

        let metadata = canonical_metadata.expect("shard 1 always populated");
        if let Some(expected) = metadata.get("split.tensors.count").and_then(|v| match v {
            MetadataValue::Int32(n) => Some(*n as usize),
            MetadataValue::Uint32(n) => Some(*n as usize),
            _ => None,
        }) {
            if expected != all_tensors.len() {
                return Err(GgufError::InvalidData(format!(
                    "split.tensors.count says {expected} tensors but {split_count} shards contain {}",
                    all_tensors.len()
                )));
            }
        }

        let data = GgufData {
            header: canonical_header.expect("shard 1 always populated"),
            metadata,
            tensors: all_tensors,
            data_offset: data_offsets[0],
        };

        Ok(Self {
            data,
            mmaps: mmaps
                .into_iter()
                .map(|m| m.expect("every shard index populated by the loop above"))
                .collect(),
            data_offsets,
        })
    }

    /// Resolve a user-supplied path to a concrete GGUF file: pass a file
    /// path through unchanged; for a directory, prefer the file matching
    /// `*-00001-of-*.gguf`, else the sole `.gguf` file, else error.
    fn resolve_entry_path(path: &Path) -> Result<PathBuf, GgufError> {
        if !path.is_dir() {
            return Ok(path.to_path_buf());
        }

        let mut candidates = Vec::new();
        for entry in std::fs::read_dir(path)? {
            let p = entry?.path();
            if p.extension().and_then(|e| e.to_str()) == Some("gguf") {
                candidates.push(p);
            }
        }

        if let Some(shard_one) = candidates
            .iter()
            .find(|p| split::parse_split_name(p).is_some_and(|s| s.no == 1))
        {
            return Ok(shard_one.clone());
        }

        match candidates.len() {
            1 => Ok(candidates.into_iter().next().unwrap()),
            0 => Err(GgufError::InvalidData(format!(
                "no .gguf files found in {}",
                path.display()
            ))),
            _ => {
                let names: Vec<_> = candidates
                    .iter()
                    .filter_map(|p| p.file_name()?.to_str())
                    .collect();
                Err(GgufError::InvalidData(format!(
                    "multiple .gguf files found in {} and none is shard 1 of a split set: {}",
                    path.display(),
                    names.join(", ")
                )))
            }
        }
    }

    fn open_shard(path: &Path) -> Result<(GgufData, memmap2::Mmap), GgufError> {
        let file = std::fs::File::open(path)?;
        let data = GgufReader::open(path)?.read()?;
        // SAFETY: memmap2::Mmap ensures safe memory access. The file handle is kept
        // alive for the lifetime of this struct. External modifications to the file
        // could cause undefined behavior, but this is documented in memmap2.
        let mmap = unsafe { memmap2::Mmap::map(&file)? };
        Ok((data, mmap))
    }

    pub fn tensor_data(&self, name: &str) -> Option<&[u8]> {
        let info = self.data.get_tensor(name)?;
        self.tensor_bytes(info)
    }

    /// Get raw tensor data by index.
    pub fn tensor_data_by_index(&self, index: usize) -> Option<&[u8]> {
        let info = self.data.tensors.get(index)?;
        self.tensor_bytes(info)
    }

    fn tensor_bytes(&self, info: &TensorInfo) -> Option<&[u8]> {
        let mmap = self.mmaps.get(info.shard as usize)?;
        let data_offset = *self.data_offsets.get(info.shard as usize)?;
        let start = (data_offset + info.offset) as usize;
        let end = start.checked_add(info.data_size())?;
        if end > mmap.len() {
            return None;
        }
        Some(&mmap[start..end])
    }
}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test --lib gguf::tests`
Expected: PASS (all 4 new tests)

Run: `cargo test --lib gguf::`
Expected: PASS (no regressions in `reader`/`types`/`writer`/`quantize` tests)

- [ ] **Step 5: Commit**

```bash
git add src/gguf/mod.rs Cargo.toml
git commit -m "LR: feat(gguf): merge split GGUF shards transparently in GgufFile::open"
```

---

### Task 4: Writer split support

**Files:**
- Modify: `src/gguf/writer.rs`

**Interfaces:**
- Consumes: `split::{split_file_name}` (Task 2).
- Produces: `GgufWriter::add_u16(&mut self, key, value: u16) -> &mut Self`. `GgufBuilder::write_to_file_split(self, path, max_shard_bytes: Option<u64>) -> Result<(), GgufError>`. `GgufBuilder::write_to_file` unchanged signature, now delegates with `None`.

- [ ] **Step 1: Write the failing tests**

Add to the `tests` module at the bottom of `src/gguf/writer.rs`:

```rust
    #[test]
    fn test_write_to_file_split_none_matches_write_to_file() {
        let dir = std::env::temp_dir().join(format!("gguf-split-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        let make_builder = || {
            GgufBuilder::new()
                .version(3)
                .architecture("llama")
                .tensor(TensorToWrite::new("a.weight", vec![4], GgmlType::F32, vec![0u8; 16]))
        };

        let p1 = dir.join("plain.gguf");
        make_builder().write_to_file(&p1).unwrap();
        let p2 = dir.join("split_none.gguf");
        make_builder().write_to_file_split(&p2, None).unwrap();

        assert_eq!(std::fs::read(&p1).unwrap(), std::fs::read(&p2).unwrap());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn test_write_to_file_split_produces_numbered_shards() {
        let dir = std::env::temp_dir().join(format!("gguf-split-test2-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        // Two 16-byte tensors, max_shard_bytes=16 forces one tensor per shard.
        let builder = GgufBuilder::new()
            .version(3)
            .architecture("llama")
            .tensor(TensorToWrite::new("a.weight", vec![4], GgmlType::F32, vec![1u8; 16]))
            .tensor(TensorToWrite::new("b.weight", vec![4], GgmlType::F32, vec![2u8; 16]));

        let out = dir.join("model.gguf");
        builder.write_to_file_split(&out, Some(16)).unwrap();

        let shard1 = dir.join("model-00001-of-00002.gguf");
        let shard2 = dir.join("model-00002-of-00002.gguf");
        assert!(shard1.exists(), "shard 1 should exist");
        assert!(shard2.exists(), "shard 2 should exist");
        assert!(!out.exists(), "unsplit filename should not be written when split occurs");

        std::fs::remove_dir_all(&dir).ok();
    }
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --lib gguf::writer::tests::test_write_to_file_split_none_matches_write_to_file`
Expected: FAIL — "no method named `write_to_file_split`"

- [ ] **Step 3: Implement**

Add `add_u16` to `GgufWriter`'s impl block, next to `add_u32`:

```rust
    /// Add u16 metadata
    pub fn add_u16(&mut self, key: impl Into<String>, value: u16) -> &mut Self {
        self.add_metadata(key, MetadataValue::Uint16(value))
    }
```

Replace `GgufBuilder::write_to_file` and add `write_to_file_split` in its impl block:

```rust
    /// Write to a file. Never splits — equivalent to
    /// `write_to_file_split(path, None)`.
    pub fn write_to_file<P: AsRef<Path>>(self, path: P) -> Result<(), GgufError> {
        self.write_to_file_split(path, None)
    }

    /// Write to a file, splitting into multiple shard files if
    /// `max_shard_bytes` is set and the tensor data exceeds it.
    ///
    /// Tensors are binned greedily, in insertion order, into shards under
    /// `max_shard_bytes` each (a single oversized tensor gets its own
    /// shard). If binning yields exactly one shard, output is identical to
    /// `write_to_file` (no split metadata, no filename suffix). Otherwise
    /// each shard is written as `{stem}-{NNNNN}-of-{MMMMM}.gguf` next to
    /// `path`; shard 1 carries the full metadata plus `split.no` /
    /// `split.count` / `split.tensors.count`, later shards carry only the
    /// three `split.*` keys.
    pub fn write_to_file_split<P: AsRef<Path>>(
        self,
        path: P,
        max_shard_bytes: Option<u64>,
    ) -> Result<(), GgufError> {
        let path = path.as_ref();
        let GgufBuilder {
            version,
            alignment,
            metadata,
            tensors,
        } = self;
        let shards = bin_tensors(tensors, max_shard_bytes);

        if shards.len() <= 1 {
            let mut writer = GgufWriter::create(path)?;
            writer.set_version(version);
            writer.set_alignment(alignment);
            for (key, value) in metadata {
                writer.add_metadata(key, value);
            }
            for tensor in shards.into_iter().flatten() {
                writer.add_tensor(tensor);
            }
            return writer.write();
        }

        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .ok_or_else(|| GgufError::InvalidData("output path has no file stem".into()))?
            .to_string();
        let dir = path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));
        let count = shards.len() as u32;
        let total_tensor_count: usize = shards.iter().map(Vec::len).sum();

        for (i, shard_tensors) in shards.into_iter().enumerate() {
            let no = (i + 1) as u32;
            let shard_path = dir.join(super::split::split_file_name(&stem, no, count));
            let mut writer = GgufWriter::create(&shard_path)?;
            writer.set_version(version);
            writer.set_alignment(alignment);

            if no == 1 {
                for (key, value) in &metadata {
                    writer.add_metadata(key.clone(), value.clone());
                }
            }
            writer.add_u16("split.no", no as u16);
            writer.add_u16("split.count", count as u16);
            writer.add_metadata(
                "split.tensors.count",
                MetadataValue::Int32(total_tensor_count as i32),
            );

            for tensor in shard_tensors {
                writer.add_tensor(tensor);
            }
            writer.write()?;
        }

        Ok(())
    }
```

Add the binning helper as a free function in `writer.rs` (outside any impl block):

```rust
/// Greedily bin tensors, in order, into shards under `max_shard_bytes`
/// each. `None` returns everything as a single "shard" (no splitting).
fn bin_tensors(
    tensors: Vec<TensorToWrite>,
    max_shard_bytes: Option<u64>,
) -> Vec<Vec<TensorToWrite>> {
    let Some(max_shard_bytes) = max_shard_bytes else {
        return vec![tensors];
    };

    let mut shards: Vec<Vec<TensorToWrite>> = Vec::new();
    let mut current: Vec<TensorToWrite> = Vec::new();
    let mut current_bytes: u64 = 0;

    for tensor in tensors {
        let size = tensor.data_size() as u64;
        if !current.is_empty() && current_bytes + size > max_shard_bytes {
            shards.push(std::mem::take(&mut current));
            current_bytes = 0;
        }
        current_bytes += size;
        current.push(tensor);
    }
    if !current.is_empty() || shards.is_empty() {
        shards.push(current);
    }
    shards
}
```

Add `use std::path::PathBuf;` to the existing `use std::path::Path;` import line at the top of `writer.rs`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test --lib gguf::writer::tests`
Expected: PASS (all tests including the 2 new ones)

- [ ] **Step 5: Commit**

```bash
git add src/gguf/writer.rs
git commit -m "LR: feat(gguf): add split-file output to GgufBuilder"
```

---

### Task 5: Wire `max_shard_bytes` through `quantize_model`

**Files:**
- Modify: `src/gguf/quantize.rs`

**Interfaces:**
- Consumes: `GgufBuilder::write_to_file_split` (Task 4).
- Produces: `QuantizeOptions.max_shard_bytes: Option<u64>` (default `None`).

- [ ] **Step 1: Write the failing test**

Add to the `tests` module in `src/gguf/quantize.rs` (create one if none exists — check first with `grep -n "mod tests" src/gguf/quantize.rs`; if absent, add `#[cfg(test)] mod tests { use super::*; ... }` at the end of the file):

```rust
    #[test]
    fn test_quantize_model_splits_when_max_shard_bytes_set() {
        use crate::gguf::writer::{GgufBuilder, TensorToWrite};

        let dir = std::env::temp_dir().join(format!("quantize-split-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        let input = dir.join("in.gguf");
        GgufBuilder::new()
            .version(3)
            .architecture("llama")
            .tensor(TensorToWrite::new(
                "layer.weight",
                vec![256],
                GgmlType::F32,
                vec![0u8; 1024],
            ))
            .tensor(TensorToWrite::new(
                "layer2.weight",
                vec![256],
                GgmlType::F32,
                vec![0u8; 1024],
            ))
            .write_to_file(&input)
            .unwrap();

        let output = dir.join("out.gguf");
        let options = QuantizeOptions {
            weights_only: false,
            max_shard_bytes: Some(1024),
            ..Default::default()
        };
        quantize_model(&input, &output, &options, None).unwrap();

        assert!(dir.join("out-00001-of-00002.gguf").exists());
        assert!(dir.join("out-00002-of-00002.gguf").exists());

        std::fs::remove_dir_all(&dir).ok();
    }
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --lib gguf::quantize::tests::test_quantize_model_splits_when_max_shard_bytes_set`
Expected: FAIL — "no field `max_shard_bytes` on type `QuantizeOptions`"

- [ ] **Step 3: Implement**

In `src/gguf/quantize.rs`, add the field to `QuantizeOptions` and its `Default` impl:

```rust
pub struct QuantizeOptions {
    /// Target quantization type
    pub target_type: GgmlType,
    /// Number of threads for parallel quantization
    pub threads: usize,
    /// Only quantize weight tensors (skip embeddings, norms)
    pub weights_only: bool,
    /// Minimum tensor elements to quantize (small tensors stay F32)
    pub min_elements: usize,
    /// If set, split output across multiple shard files so no single file
    /// exceeds this many tensor-data bytes. `None` (default) writes a
    /// single output file, matching prior behavior.
    pub max_shard_bytes: Option<u64>,
}

impl Default for QuantizeOptions {
    fn default() -> Self {
        Self {
            target_type: GgmlType::Q4_0,
            threads: 4,
            weights_only: true,
            min_elements: 256,
            max_shard_bytes: None,
        }
    }
}
```

Change the final write step (currently `builder.write_to_file(output_path)?;`) to:

```rust
    // 4. Write output file(s)
    builder.write_to_file_split(output_path, options.max_shard_bytes)?;
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test --lib gguf::quantize::tests`
Expected: PASS

Run: `cargo test --lib gguf::`
Expected: PASS (full module regression check)

- [ ] **Step 5: Commit**

```bash
git add src/gguf/quantize.rs
git commit -m "LR: feat(gguf): add QuantizeOptions.max_shard_bytes for split output"
```

---

### Task 6: End-to-end round trip + full test suite

**Files:**
- Modify: `src/gguf/mod.rs` (add one more test to the `tests` module from Task 3)

**Interfaces:**
- Consumes: everything from Tasks 1-5.

- [ ] **Step 1: Write the failing test**

Add to the `tests` module in `src/gguf/mod.rs` (from Task 3):

```rust
    #[test]
    fn test_write_split_then_read_round_trip() {
        use crate::gguf::writer::{GgufBuilder, TensorToWrite};

        let dir = TempDir::new().unwrap();
        let a: Vec<f32> = (0..64).map(|i| i as f32).collect();
        let b: Vec<f32> = (0..64).map(|i| (i * 2) as f32).collect();

        let builder = GgufBuilder::new()
            .version(3)
            .architecture("llama")
            .tensor(TensorToWrite::new(
                "a.weight",
                vec![64],
                GgmlType::F32,
                bytemuck::cast_slice(&a).to_vec(),
            ))
            .tensor(TensorToWrite::new(
                "b.weight",
                vec![64],
                GgmlType::F32,
                bytemuck::cast_slice(&b).to_vec(),
            ));

        let out = dir.path().join("roundtrip.gguf");
        builder.write_to_file_split(&out, Some(256)).unwrap();

        // Open via the directory, not a specific shard.
        let gguf = GgufFile::open(dir.path()).unwrap();
        assert_eq!(gguf.data.tensors.len(), 2);

        let a_bytes = gguf.tensor_data("a.weight").unwrap();
        assert_eq!(bytemuck::cast_slice::<u8, f32>(a_bytes), &a[..]);
        let b_bytes = gguf.tensor_data("b.weight").unwrap();
        assert_eq!(bytemuck::cast_slice::<u8, f32>(b_bytes), &b[..]);
    }
```

- [ ] **Step 2: Run test to verify it fails (or passes if prior tasks already cover it)**

Run: `cargo test --lib gguf::tests::test_write_split_then_read_round_trip`
Expected: PASS if Tasks 1-5 are correctly implemented (this is a pure integration check, not new production code) — if it fails, that means a gap between the writer's split convention and the reader's expectations; debug before proceeding.

- [ ] **Step 3: Run the full workspace test suite**

Run: `cargo test --lib gguf::`
Expected: PASS, all tests in `gguf::{types, reader, writer, quantize, split, mod}` green

Run: `cargo build --lib && cargo build --bins`
Expected: builds cleanly (confirms none of the ~8 `GgufFile::open` call sites broke)

- [ ] **Step 4: Commit**

```bash
git add src/gguf/mod.rs
git commit -m "LR: test(gguf): add split GGUF write/read round-trip coverage"
```

---

## Post-plan note

`git stash pop` the unrelated pre-existing WIP change to `src/model/deepseek_moe.rs` (stashed before this plan's work began, message "WIP: broken MOE debug instrumentation (undefined h/logits)") once you're ready to continue that separately — it's unrelated to split GGUF support and was broken/uncommitted when this plan started.
