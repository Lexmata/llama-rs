//! GGUF file format parser and writer

mod constants;
mod error;
pub(crate) mod quantize;
mod reader;
pub(crate) mod split;
mod types;
mod writer;

pub use constants::{GGUF_DEFAULT_ALIGNMENT, GGUF_MAGIC, GgmlType, GgufMetadataValueType};
pub use error::GgufError;
pub use quantize::{QuantizeOptions, QuantizeStats, quantize_model};
pub use reader::GgufReader;
pub use types::{GgufData, GgufHeader, MetadataArray, MetadataValue, TensorInfo};
pub use writer::{GgufBuilder, GgufWriter, TensorToWrite};

use std::path::{Path, PathBuf};

/// Read a GGUF split-shard index field (`split.count` / `split.no`).
///
/// Accepts `Uint16` (the Unsloth convention) or `Uint32` (V41 packer
/// writes U32) iff it fits in `u16`. Returns `Ok(None)` when the key is
/// absent so non-split files still take the single-shard path; a
/// present-but-wrong-typed value errors loudly instead of silently
/// degrading to single-shard (a String/Int/`split.tensors.count`-shaped
/// `split.count` next to real shards would otherwise merge nothing and
/// report success on a partial model). An out-of-range `Uint32` likewise
/// errors instead of degrading.
fn get_split_field(data: &GgufData, key: &str) -> Result<Option<u16>, GgufError> {
    match data.metadata.get(key) {
        None => Ok(None),
        Some(MetadataValue::Uint16(v)) => Ok(Some(*v)),
        Some(MetadataValue::Uint32(v)) if *v <= u16::MAX as u32 => Ok(Some(*v as u16)),
        Some(MetadataValue::Uint32(v)) => Err(GgufError::InvalidData(format!(
            "{key} value {v} exceeds u16 range"
        ))),
        Some(other) => Err(GgufError::InvalidData(format!(
            "{key} has type {} (expected Uint16 or Uint32)",
            metadata_value_type_name(other)
        ))),
    }
}

/// Variant name of a [`MetadataValue`] for diagnostics.
fn metadata_value_type_name(value: &MetadataValue) -> &'static str {
    match value {
        MetadataValue::Uint8(_) => "Uint8",
        MetadataValue::Int8(_) => "Int8",
        MetadataValue::Uint16(_) => "Uint16",
        MetadataValue::Int16(_) => "Int16",
        MetadataValue::Uint32(_) => "Uint32",
        MetadataValue::Int32(_) => "Int32",
        MetadataValue::Float32(_) => "Float32",
        MetadataValue::Bool(_) => "Bool",
        MetadataValue::String(_) => "String",
        MetadataValue::Array(_) => "Array",
        MetadataValue::Uint64(_) => "Uint64",
        MetadataValue::Int64(_) => "Int64",
        MetadataValue::Float64(_) => "Float64",
    }
}

/// High-level GGUF file handle with memory-mapped tensor data. Transparently
/// merges split shards (`{stem}-{NNNNN}-of-{MMMMM}.gguf`) when present.
#[derive(Debug)]
pub struct GgufFile {
    pub data: GgufData,
    mmaps: Vec<memmap2::Mmap>,
    data_offsets: Vec<u64>,
    /// The open file behind each mmap, kept for positional reads. Copying a
    /// tensor out of the mmap is driven by page faults and runs at a fraction
    /// of what the device can deliver; `read_exact_at` on the file issues the
    /// whole range as one request. Same file, same bytes, one syscall.
    files: Vec<std::fs::File>,
}

impl GgufFile {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, GgufError> {
        let resolved = Self::resolve_entry_path(path.as_ref())?;
        let (opened_data, opened_mmap, opened_file) = Self::open_shard(&resolved)?;

        let split_count = get_split_field(&opened_data, "split.count")?.unwrap_or(0);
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
                files: vec![opened_file],
            });
        }

        let split_no = get_split_field(&opened_data, "split.no")?
            .ok_or_else(|| GgufError::InvalidData("split.count present without split.no".into()))?;
        let split_name = split::parse_split_name(&resolved).ok_or_else(|| {
            GgufError::InvalidData(format!(
                "{} has split.count metadata but its name doesn't match the \
                 '<stem>-NNNNN-of-MMMMM.gguf' split convention",
                resolved.display()
            ))
        })?;
        if split_name.count != split_count as u32 {
            return Err(GgufError::InvalidData(format!(
                "{} names itself as shard {} of {} but its split.count metadata says {split_count}",
                resolved.display(),
                split_name.no,
                split_name.count
            )));
        }
        let dir = resolved
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));

        let mut pending = Some((split_no, opened_data, opened_mmap, opened_file));
        let mut shard_datas: Vec<Option<GgufData>> = (0..split_count).map(|_| None).collect();
        let mut mmaps: Vec<Option<memmap2::Mmap>> = (0..split_count).map(|_| None).collect();
        let mut files: Vec<Option<std::fs::File>> = (0..split_count).map(|_| None).collect();

        // `split.no` is 0-indexed per the GGUF split convention, while the
        // shard filename number (`-NNNNN-of-`) is 1-indexed — the first file
        // `-00001-of-` carries `split.no=0`. So `split_idx` (0-indexed) drives
        // the metadata slot + `split.no` validation, and `file_no =
        // split_idx + 1` drives the sibling filename.
        for split_idx in 0..split_count {
            let file_no = (split_idx + 1) as u32;
            let idx = split_idx as usize;
            let (shard_data, shard_mmap, shard_file, shard_path) = match pending.take() {
                Some((n, d, m, f)) if n == split_idx => (d, m, f, resolved.clone()),
                other => {
                    pending = other;
                    let shard_path = split::sibling_shard_path(
                        &dir,
                        &split_name.stem,
                        file_no,
                        split_count as u32,
                    );
                    let (data, mmap, file) = Self::open_shard(&shard_path).map_err(|e| {
                        GgufError::InvalidData(format!(
                            "failed to open split shard {}: {e}",
                            shard_path.display()
                        ))
                    })?;
                    (data, mmap, file, shard_path)
                }
            };

            // Every shard in a well-formed split set must self-report its
            // own `split.no`/`split.count`, matching this shard's slot in
            // the set. This catches a stray/corrupted file that happens to
            // match the naming convention but isn't actually part of this
            // split set from silently being merged in.
            let self_no = get_split_field(&shard_data, "split.no")?;
            let self_count = get_split_field(&shard_data, "split.count")?;
            if self_no != Some(split_idx) || self_count != Some(split_count) {
                return Err(GgufError::InvalidData(format!(
                    "{} is expected to be split shard {file_no} of {split_count} \
                     (split.no={split_idx}) but its own metadata reports \
                     split.no={self_no:?}, split.count={self_count:?}",
                    shard_path.display()
                )));
            }

            shard_datas[idx] = Some(shard_data);
            mmaps[idx] = Some(shard_mmap);
            files[idx] = Some(shard_file);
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
        if let Some(expected) = metadata
            .get("split.tensors.count")
            .and_then(|v| match v {
                MetadataValue::Int32(n) => Some(*n as usize),
                MetadataValue::Uint32(n) => Some(*n as usize),
                _ => None,
            })
            .filter(|expected| *expected != all_tensors.len())
        {
            return Err(GgufError::InvalidData(format!(
                "split.tensors.count says {expected} tensors but {split_count} shards contain {}",
                all_tensors.len()
            )));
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
            files: files
                .into_iter()
                .map(|f| f.expect("every shard index populated by the loop above"))
                .collect(),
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

    fn open_shard(path: &Path) -> Result<(GgufData, memmap2::Mmap, std::fs::File), GgufError> {
        let file = std::fs::File::open(path)?;
        let data = GgufReader::open(path)?.read()?;
        // SAFETY: memmap2::Mmap ensures safe memory access. The file handle is kept
        // alive for the lifetime of this struct. External modifications to the file
        // could cause undefined behavior, but this is documented in memmap2.
        let mmap = unsafe { memmap2::Mmap::map(&file)? };
        Ok((data, mmap, file))
    }

    /// Read a tensor's bytes straight from the file into `buf` with one
    /// positional read, bypassing the mmap.
    ///
    /// Copying out of the mmap is driven by 4 KiB page faults and the kernel's
    /// readahead, and on the three-Spark GLM-5.2 run it delivered 400-750
    /// MB/s per node from drives that do 6.7 GB/s on one stream. Expert
    /// streaming is bound by exactly this copy, so it goes through the file.
    /// Returns `None` if the range is out of bounds; the caller falls back to
    /// the mmap on an I/O error so behaviour never regresses, only speed.
    pub fn read_tensor_range(
        &self,
        shard: usize,
        offset: u64,
        buf: &mut [u8],
    ) -> Option<std::io::Result<()>> {
        let file = self.files.get(shard)?;
        let mmap_len = self.mmaps.get(shard)?.len();
        let data_offset = *self.data_offsets.get(shard)?;
        let start = data_offset.checked_add(offset)?;
        let end = start.checked_add(buf.len() as u64)?;
        if end > mmap_len as u64 {
            return None;
        }
        crate::io::read_exact_at(file, buf, start)
    }

    /// [`Self::read_tensor_range`] into a freshly allocated, never
    /// zero-filled buffer of `len` bytes, as parallel `piece`-byte reads on
    /// the current rayon pool (see [`crate::io::read_vec_at_parallel`];
    /// `usize::MAX` = one read).
    pub fn read_tensor_vec(
        &self,
        shard: usize,
        offset: u64,
        len: usize,
        piece: usize,
    ) -> Option<std::io::Result<Vec<u8>>> {
        let file = self.files.get(shard)?;
        let mmap_len = self.mmaps.get(shard)?.len();
        let data_offset = *self.data_offsets.get(shard)?;
        let start = data_offset.checked_add(offset)?;
        let end = start.checked_add(len as u64)?;
        if end > mmap_len as u64 {
            return None;
        }
        crate::io::read_vec_at_parallel(file, len, start, piece)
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
        let (resolved, info) = self.data.get_tensor_resolved(name)?;
        Some(crate::model::streaming::TensorSpec {
            shard: info.shard as usize,
            offset: info.offset,
            len: info.data_size(),
            dtype: crate::tensor::DType::from(info.dtype),
            shape: info.dims.iter().map(|&d| d as usize).collect(),
            name: resolved.to_string(),
            nvfp4: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::writer::{GgufBuilder, TensorToWrite};
    use tempfile::TempDir;

    fn write_single_shard(
        dir: &std::path::Path,
        name: &str,
        no: u32,
        count: u32,
        tensor_name: &str,
        bytes: &[u8],
    ) {
        let mut b = GgufBuilder::new().version(3).architecture("llama");
        if no == 1 {
            b = b.metadata("split.tensors.count", MetadataValue::Int32(2));
        }
        // `split.no` is 0-indexed per the GGUF split convention while `no`
        // (the filename shard number) is 1-indexed, so emit `no - 1`.
        b = b
            .metadata("split.no", MetadataValue::Uint16((no - 1) as u16))
            .metadata("split.count", MetadataValue::Uint16(count as u16))
            .tensor(TensorToWrite::new(
                tensor_name,
                vec![4],
                GgmlType::F32,
                bytes.to_vec(),
            ));
        b.write_to_file(dir.join(name)).unwrap();
    }

    #[test]
    fn test_open_merges_split_shards() {
        let dir = TempDir::new().unwrap();
        let a = vec![1.0f32, 2.0, 3.0, 4.0];
        let b = vec![5.0f32, 6.0, 7.0, 8.0];
        write_single_shard(
            dir.path(),
            "model-00001-of-00002.gguf",
            1,
            2,
            "a.weight",
            bytemuck::cast_slice(&a),
        );
        write_single_shard(
            dir.path(),
            "model-00002-of-00002.gguf",
            2,
            2,
            "b.weight",
            bytemuck::cast_slice(&b),
        );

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
        write_single_shard(
            dir.path(),
            "model-00001-of-00002.gguf",
            1,
            2,
            "a.weight",
            bytemuck::cast_slice(&a),
        );
        write_single_shard(
            dir.path(),
            "model-00002-of-00002.gguf",
            2,
            2,
            "b.weight",
            bytemuck::cast_slice(&b),
        );

        let gguf = GgufFile::open(dir.path()).unwrap();
        assert_eq!(gguf.data.tensors.len(), 2);
    }

    #[test]
    fn test_open_missing_sibling_shard_errors() {
        let dir = TempDir::new().unwrap();
        let a = vec![1.0f32, 2.0, 3.0, 4.0];
        write_single_shard(
            dir.path(),
            "model-00001-of-00002.gguf",
            1,
            2,
            "a.weight",
            bytemuck::cast_slice(&a),
        );
        // shard 2 deliberately not written

        let err = GgufFile::open(dir.path().join("model-00001-of-00002.gguf")).unwrap_err();
        assert!(matches!(err, GgufError::InvalidData(_) | GgufError::Io(_)));
    }

    #[test]
    fn test_open_non_split_file_unaffected() {
        let dir = TempDir::new().unwrap();
        let mut b = GgufBuilder::new().version(3).architecture("llama");
        b = b.tensor(TensorToWrite::new(
            "a.weight",
            vec![4],
            GgmlType::F32,
            vec![0u8; 16],
        ));
        let path = dir.path().join("model.gguf");
        b.write_to_file(&path).unwrap();

        let gguf = GgufFile::open(&path).unwrap();
        assert_eq!(gguf.data.tensors.len(), 1);
        assert_eq!(gguf.data.tensors[0].shard, 0);
    }

    #[test]
    fn test_open_split_count_mismatch_errors() {
        let dir = TempDir::new().unwrap();
        let data = vec![1.0f32, 2.0, 3.0, 4.0];

        // File named as "model-00001-of-00002.gguf" (implies count=2 from filename)
        // but with split.count metadata set to 3 (mismatch)
        let mut b = GgufBuilder::new().version(3).architecture("llama");
        b = b
            .metadata("split.no", MetadataValue::Uint16(0))
            .metadata("split.count", MetadataValue::Uint16(3)) // Mismatch: filename says 2, metadata says 3
            .tensor(TensorToWrite::new(
                "a.weight",
                vec![4],
                GgmlType::F32,
                bytemuck::cast_slice(&data).to_vec(),
            ));
        b.write_to_file(dir.path().join("model-00001-of-00002.gguf"))
            .unwrap();

        let err = GgufFile::open(dir.path().join("model-00001-of-00002.gguf")).unwrap_err();
        assert!(matches!(err, GgufError::InvalidData(_)));
    }

    #[test]
    fn test_open_directory_with_ambiguous_non_split_files_errors() {
        let dir = TempDir::new().unwrap();

        // Two independent, non-split single-file GGUF models in the same
        // directory. Neither matches the shard-1 naming convention, so
        // `resolve_entry_path` can't disambiguate and must error, naming
        // both files.
        let mut b1 = GgufBuilder::new().version(3).architecture("llama");
        b1 = b1.tensor(TensorToWrite::new(
            "a.weight",
            vec![4],
            GgmlType::F32,
            vec![0u8; 16],
        ));
        b1.write_to_file(dir.path().join("model-one.gguf")).unwrap();

        let mut b2 = GgufBuilder::new().version(3).architecture("llama");
        b2 = b2.tensor(TensorToWrite::new(
            "b.weight",
            vec![4],
            GgmlType::F32,
            vec![0u8; 16],
        ));
        b2.write_to_file(dir.path().join("model-two.gguf")).unwrap();

        let err = GgufFile::open(dir.path()).unwrap_err();
        let GgufError::InvalidData(msg) = &err else {
            panic!("expected InvalidData, got {err:?}");
        };
        assert!(
            msg.contains("model-one.gguf"),
            "message should name model-one.gguf: {msg}"
        );
        assert!(
            msg.contains("model-two.gguf"),
            "message should name model-two.gguf: {msg}"
        );
    }

    #[test]
    fn test_open_split_tensors_count_mismatch_errors() {
        let dir = TempDir::new().unwrap();
        let a = vec![1.0f32, 2.0, 3.0, 4.0];
        let b = vec![5.0f32, 6.0, 7.0, 8.0];

        // Shard 1 deliberately claims 5 tensors via split.tensors.count,
        // but only 2 tensors actually exist across the 2 shards.
        let mut b1 = GgufBuilder::new().version(3).architecture("llama");
        b1 = b1
            .metadata("split.tensors.count", MetadataValue::Int32(5))
            .metadata("split.no", MetadataValue::Uint16(0))
            .metadata("split.count", MetadataValue::Uint16(2))
            .tensor(TensorToWrite::new(
                "a.weight",
                vec![4],
                GgmlType::F32,
                bytemuck::cast_slice(&a).to_vec(),
            ));
        b1.write_to_file(dir.path().join("model-00001-of-00002.gguf"))
            .unwrap();

        let mut b2 = GgufBuilder::new().version(3).architecture("llama");
        b2 = b2
            .metadata("split.no", MetadataValue::Uint16(1))
            .metadata("split.count", MetadataValue::Uint16(2))
            .tensor(TensorToWrite::new(
                "b.weight",
                vec![4],
                GgmlType::F32,
                bytemuck::cast_slice(&b).to_vec(),
            ));
        b2.write_to_file(dir.path().join("model-00002-of-00002.gguf"))
            .unwrap();

        let err = GgufFile::open(dir.path().join("model-00001-of-00002.gguf")).unwrap_err();
        assert!(matches!(err, GgufError::InvalidData(_)));
    }

    #[test]
    fn test_open_sibling_shard_with_mismatched_split_metadata_errors() {
        let dir = TempDir::new().unwrap();
        let a = vec![1.0f32, 2.0, 3.0, 4.0];
        let b = vec![5.0f32, 6.0, 7.0, 8.0];
        let c = vec![9.0f32, 10.0, 11.0, 12.0];

        let mut b1 = GgufBuilder::new().version(3).architecture("llama");
        b1 = b1
            .metadata("split.tensors.count", MetadataValue::Int32(3))
            .metadata("split.no", MetadataValue::Uint16(0))
            .metadata("split.count", MetadataValue::Uint16(3))
            .tensor(TensorToWrite::new(
                "a.weight",
                vec![4],
                GgmlType::F32,
                bytemuck::cast_slice(&a).to_vec(),
            ));
        b1.write_to_file(dir.path().join("model-00001-of-00003.gguf"))
            .unwrap();

        // Middle shard is a stray/corrupted file: its filename matches the
        // convention for slot 2 of 3, but its own metadata claims to be
        // shard 5 of 9 instead.
        let mut b2 = GgufBuilder::new().version(3).architecture("llama");
        b2 = b2
            .metadata("split.no", MetadataValue::Uint16(5))
            .metadata("split.count", MetadataValue::Uint16(9))
            .tensor(TensorToWrite::new(
                "b.weight",
                vec![4],
                GgmlType::F32,
                bytemuck::cast_slice(&b).to_vec(),
            ));
        b2.write_to_file(dir.path().join("model-00002-of-00003.gguf"))
            .unwrap();

        let mut b3 = GgufBuilder::new().version(3).architecture("llama");
        b3 = b3
            .metadata("split.no", MetadataValue::Uint16(2))
            .metadata("split.count", MetadataValue::Uint16(3))
            .tensor(TensorToWrite::new(
                "c.weight",
                vec![4],
                GgmlType::F32,
                bytemuck::cast_slice(&c).to_vec(),
            ));
        b3.write_to_file(dir.path().join("model-00003-of-00003.gguf"))
            .unwrap();

        let err = GgufFile::open(dir.path().join("model-00001-of-00003.gguf")).unwrap_err();
        assert!(matches!(err, GgufError::InvalidData(_)));

        let err_dir = GgufFile::open(dir.path()).unwrap_err();
        assert!(matches!(err_dir, GgufError::InvalidData(_)));
    }

    #[test]
    fn test_open_split_uint32_count_no_merges() {
        let dir = TempDir::new().unwrap();
        let a = vec![1.0f32, 2.0, 3.0, 4.0];
        let b = vec![5.0f32, 6.0, 7.0, 8.0];

        // V41 packer writes split.count/split.no as UINT32 instead of UINT16.
        let mut b1 = GgufBuilder::new().version(3).architecture("llama");
        b1 = b1
            .metadata("split.tensors.count", MetadataValue::Int32(2))
            .metadata("split.no", MetadataValue::Uint32(0))
            .metadata("split.count", MetadataValue::Uint32(2))
            .tensor(TensorToWrite::new(
                "a.weight",
                vec![4],
                GgmlType::F32,
                bytemuck::cast_slice(&a).to_vec(),
            ));
        b1.write_to_file(dir.path().join("model-00001-of-00002.gguf"))
            .unwrap();

        let mut b2 = GgufBuilder::new().version(3).architecture("llama");
        b2 = b2
            .metadata("split.no", MetadataValue::Uint32(1))
            .metadata("split.count", MetadataValue::Uint32(2))
            .tensor(TensorToWrite::new(
                "b.weight",
                vec![4],
                GgmlType::F32,
                bytemuck::cast_slice(&b).to_vec(),
            ));
        b2.write_to_file(dir.path().join("model-00002-of-00002.gguf"))
            .unwrap();

        let gguf = GgufFile::open(dir.path().join("model-00001-of-00002.gguf")).unwrap();
        assert_eq!(gguf.data.tensors.len(), 2);

        let a_bytes = gguf.tensor_data("a.weight").unwrap();
        assert_eq!(bytemuck::cast_slice::<u8, f32>(a_bytes), &a[..]);
        let b_bytes = gguf.tensor_data("b.weight").unwrap();
        assert_eq!(bytemuck::cast_slice::<u8, f32>(b_bytes), &b[..]);
    }

    #[test]
    fn test_open_split_uint32_out_of_range_errors() {
        let dir = TempDir::new().unwrap();
        let data = vec![1.0f32, 2.0, 3.0, 4.0];

        let mut b = GgufBuilder::new().version(3).architecture("llama");
        b = b
            .metadata("split.no", MetadataValue::Uint32(0))
            .metadata("split.count", MetadataValue::Uint32(u16::MAX as u32 + 1))
            .tensor(TensorToWrite::new(
                "a.weight",
                vec![4],
                GgmlType::F32,
                bytemuck::cast_slice(&data).to_vec(),
            ));
        b.write_to_file(dir.path().join("model-00001-of-00002.gguf"))
            .unwrap();

        let err = GgufFile::open(dir.path().join("model-00001-of-00002.gguf")).unwrap_err();
        let GgufError::InvalidData(msg) = &err else {
            panic!("expected InvalidData, got {err:?}");
        };
        assert!(
            msg.contains("split.count"),
            "message should name split.count: {msg}"
        );
    }

    #[test]
    fn test_open_split_count_wrong_type_errors() {
        let dir = TempDir::new().unwrap();
        let data = vec![1.0f32, 2.0, 3.0, 4.0];

        // A present-but-wrong-typed split.count (String here; Int/Float
        // take the same arm) must fail loudly, never silently degrade to
        // single-shard on a partial model.
        let mut b = GgufBuilder::new().version(3).architecture("llama");
        b = b
            .metadata("split.no", MetadataValue::Uint16(0))
            .metadata("split.count", MetadataValue::String("2".to_string()))
            .tensor(TensorToWrite::new(
                "a.weight",
                vec![4],
                GgmlType::F32,
                bytemuck::cast_slice(&data).to_vec(),
            ));
        b.write_to_file(dir.path().join("model.gguf")).unwrap();

        let err = GgufFile::open(dir.path().join("model.gguf")).unwrap_err();
        let GgufError::InvalidData(msg) = &err else {
            panic!("expected InvalidData, got {err:?}");
        };
        assert!(
            msg.contains("split.count") && msg.contains("String"),
            "message should name the key and the wrong type: {msg}"
        );
    }

    #[test]
    fn test_write_split_then_read_round_trip() {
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
        // A bare-name query resolves through the `.weight` fallback and
        // echoes the stored canonical name.
        assert_eq!(
            f.tensor_spec("blk.0.ffn_gate_exps").unwrap().name,
            "blk.0.ffn_gate_exps.weight"
        );
        // The spec-addressed slice must be the same bytes tensor_data returns.
        assert_eq!(
            f.tensor_slice(spec.shard, spec.offset, spec.len).unwrap(),
            f.tensor_data("blk.0.ffn_gate_exps.weight").unwrap()
        );
        // Out-of-bounds reads return None, never panic.
        assert!(
            f.tensor_slice(spec.shard, spec.offset, usize::MAX)
                .is_none()
        );
        assert!(f.tensor_slice(99, 0, 4).is_none());
    }
}
