# Split GGUF Support — Design

## Problem

llama-rs's GGUF loader (`src/gguf/`) only understands a single `.gguf` file:
`GgufFile::open` opens exactly one `File`, mmaps it, and parses its header,
metadata, and tensor table in isolation. Very large models are commonly
distributed as multiple shard files (e.g. `model-00001-of-00005.gguf` ...
`model-00005-of-00005.gguf`), each carrying a subset of the tensors. llama-rs
currently cannot load these at all — there is no multi-file discovery, no
recognition of the `split.*` metadata keys, and no shard-aware tensor lookup.

We also want llama-rs's own GGUF writer (used by `quantize_model` and
`GgufBuilder`) to be able to *produce* split output for very large exports,
rather than always writing one monolithic file.

Prior art in this codebase: `safetensors::ShardedSafeTensors` already solves
an analogous problem for SafeTensors (index-JSON-driven sharding). GGUF's
convention is different (filename + in-file metadata driven, no separate
index file), so the mechanism differs, but the shape of the problem —
"logical tensor set spans N physical files" — is the same.

## Goals

- Load a split GGUF model given the path to **any one shard**, or the path to
  the **containing directory**.
- Fully transparent to existing callers: `GgufFile`'s public API and
  `GgufData`'s shape do not change. All ~8 existing call sites
  (`engine.rs`, `main.rs`, `server/api.rs`, `server/handlers.rs`,
  `model/lora.rs`, `gguf/quantize.rs`, `diagnostics/model_source.rs`,
  `bin/inspect.rs`) keep working with zero code changes.
- Support writing split output from `GgufBuilder`/`quantize_model`, opt-in via
  an explicit max-shard-size parameter. Default behavior (no param) is
  unchanged single-file output.
- Non-split files continue to load exactly as today, with no added overhead
  beyond one metadata lookup.

## Non-goals

- No support for split output triggered automatically by a hardcoded size
  threshold — splitting on write is always an explicit, caller-supplied
  option.
- No change to the SafeTensors sharding path — this is GGUF-only.

## Design

### Filename convention

`{stem}-{NNNNN}-of-{MMMMM}.gguf`, 5-digit zero-padded, 1-indexed, siblings
live in the same directory as the shard that was opened.

### Split metadata keys

Per the GGUF format's documented split convention:

- `split.no` (u16) — this shard's 1-indexed position.
- `split.count` (u16) — total number of shards.
- `split.tensors.count` (i32) — total tensor count across all shards (used
  only as an optional sanity check after merging).

A file with no `split.count` key (or `split.count <= 1`) is treated as an
ordinary single-shard file — today's exact behavior.

### Reading: `GgufFile`

`TensorInfo` (`src/gguf/types.rs`) gains one field:

```rust
pub struct TensorInfo {
    pub name: String,
    pub n_dims: u32,
    pub dims: Vec<u64>,
    pub dtype: GgmlType,
    pub offset: u64,   // unchanged: offset within its own shard's data section
    pub shard: u32,    // NEW: index into GgufFile's shard list, default 0
}
```

`GgufFile` (`src/gguf/mod.rs`) changes its private storage from a single
`mmap`/relies-on-`data.data_offset` to:

```rust
pub struct GgufFile {
    pub data: GgufData,       // unchanged shape; metadata/header/tensors merged
    mmaps: Vec<memmap2::Mmap>,
    data_offsets: Vec<u64>,   // parallel to mmaps
}
```

`tensor_data` / `tensor_data_by_index` resolve via
`mmaps[info.shard]` and `data_offsets[info.shard] + info.offset`, instead of
the single `self.mmap`/`self.data.data_offset` used today. Public signatures
are unchanged.

`GgufFile::open<P: AsRef<Path>>(path)`:

1. If `path` is a directory: scan for `*.gguf` files.
   - If one matches `*-00001-of-*.gguf`, use it as the opened path.
   - Else if exactly one `.gguf` file exists in the directory, use it.
   - Else return `GgufError` naming the ambiguous candidates (or "no .gguf
     files found").
2. Open and parse the resolved file as today (`GgufReader::open(...).read()`).
3. If its metadata has no `split.count`, or `split.count <= 1`: today's exact
   single-shard path (one mmap, `shard: 0` on every `TensorInfo`, no extra
   I/O).
4. Otherwise: derive all sibling filenames 1..=`split.count` from the
   resolved path (regardless of which shard number was actually opened),
   open + parse each one, and merge:
   - Canonical `header`/`metadata` come from shard `00001` (per convention,
     only the first shard carries the full KV block).
   - `tensors` is the concatenation of every shard's tensor list, each tagged
     with its source shard index.
   - `mmaps`/`data_offsets` collect one entry per shard, same order.
   - If `split.tensors.count` is present, sanity-check it against the merged
     tensor count (mismatch → `GgufError`, since it indicates a truncated or
     mismatched shard set).
   - Missing sibling file, or a filename that doesn't match the split pattern
     → `GgufError`.

### Writing: `GgufBuilder` / `quantize_model`

- `QuantizeOptions` (`src/gguf/quantize.rs`) gains `max_shard_bytes:
  Option<u64>` (default `None`).
- `GgufBuilder` gains `write_to_file_split(self, path, max_shard_bytes:
  Option<u64>) -> Result<(), GgufError>`. `write_to_file` becomes a thin
  wrapper calling this with `None` — no behavior change for existing callers.
- Splitting algorithm: bin tensors greedily, in existing insertion order,
  into shards, closing a shard once adding the next tensor would exceed
  `max_shard_bytes` (a single tensor larger than the limit gets its own
  shard rather than erroring).
- If binning produces exactly 1 shard: write exactly as today — no
  `split.*` metadata, no filename suffix.
- If it produces >1 shards: write each as an independent, fully-valid GGUF
  file named per the convention above (derived from the caller's requested
  output path as the stem). Shard 1 carries the full metadata plus
  `split.no`/`split.count`/`split.tensors.count`; shards 2..N carry only the
  three `split.*` keys.
- `quantize_model` threads `options.max_shard_bytes` through to
  `write_to_file_split`.

## Error handling

All failure modes surface as `GgufError` (existing error enum, no new
variant needed beyond reusing `InvalidData`/`Io` as appropriate):

- Directory given with zero or multiple ambiguous `.gguf` candidates.
- A shard file named per the split pattern is missing from disk.
- A resolved shard's filename doesn't parse against `{stem}-NNNNN-of-MMMMM`.
- Merged tensor count disagrees with `split.tensors.count` when present.

## Testing

- Unit tests in `src/gguf/mod.rs` / `reader.rs`: open a synthetic 3-shard set
  (built with the writer's own split path — round-trip test), verify merged
  tensor count, verify `tensor_data` reads the correct bytes from the correct
  shard for tensors on shard 0, 1, and 2.
- Unit test: opening a directory resolves to shard 1 and produces the same
  `GgufData` as opening shard 1 directly.
- Unit test: non-split file still loads with `shard: 0` and identical
  behavior to pre-change code (regression guard).
- Unit test: missing sibling shard → error.
- Unit test: `write_to_file_split` with a tiny `max_shard_bytes` produces N
  files with correct `split.*` metadata and tensor partitioning; round-trips
  through `GgufFile::open`.
- Unit test: `write_to_file_split(_, None)` byte-for-byte matches
  `write_to_file` output (confirms zero behavior change for existing
  callers).
