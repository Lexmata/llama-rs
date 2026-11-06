use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use memmap2::Mmap;
use serde_json::Value;

use super::{SafeTensorsError, SafeTensorsResult};

/// SafeTensors data types
///
/// `#[non_exhaustive]` for the same reason as [`crate::tensor::DType`]: the
/// set grows with the on-disk format (F8_E4M3 was the most recent), and a
/// downstream exhaustive match should not break each time. In-crate matches
/// stay exhaustive, which is what forces `element_size` and `to_dtype` to
/// make a deliberate decision per wire dtype.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum SafeTensorsDtype {
    F32,
    F16,
    BF16,
    F64,
    I8,
    I16,
    I32,
    I64,
    U8,
    Bool,
    /// OCP E4M3FN 8-bit float, wire tag `"F8_E4M3"`. Carried by the
    /// block-scaled FP8 checkpoints (DeepSeek-V3/V3.1/V3.2, Kimi-K2.x,
    /// GLM-5.2-FP8), always paired with an F32 `*.weight_scale_inv`
    /// companion — see `safetensors::fp8`. Never enters the tensor
    /// system: the eager loader dequantizes it to BF16 at load time.
    F8E4M3,
    /// OCP UE8M0 biased-exponent scale byte, wire tag `"F8_E8M0"`
    /// (torch `float8_e8m0fnu`). Carried by the DeepSeek-V4.1 engram
    /// tables (`*.engram.embed.scale`, `*.engram.wkv.scale`) as the
    /// per-block scales for MXFP8 E4M3 weights. Opaque single bytes:
    /// read raw by the engram tables, never decoded as a tensor (hence
    /// `to_dtype` stays `None`, like `F8E4M3`).
    F8E8M0,
}

impl SafeTensorsDtype {
    /// Parse dtype from string (e.g., "F32", "BF16")
    // Keeping the inherent method: implementing FromStr would break existing callers
    // that rely on the fallible SafeTensorsResult signature without a use-import.
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(s: &str) -> SafeTensorsResult<Self> {
        match s {
            "F32" => Ok(Self::F32),
            "F16" => Ok(Self::F16),
            "BF16" => Ok(Self::BF16),
            "F64" => Ok(Self::F64),
            "I8" => Ok(Self::I8),
            "I16" => Ok(Self::I16),
            "I32" => Ok(Self::I32),
            "I64" => Ok(Self::I64),
            "U8" => Ok(Self::U8),
            "BOOL" => Ok(Self::Bool),
            // Without this arm a single FP8 tensor aborts the whole
            // `SafeTensorsFile::open` below (the `?` on line ~141 runs per
            // header entry), which is what made every DeepSeek-V3-class
            // checkpoint unopenable.
            "F8_E4M3" => Ok(Self::F8E4M3),
            "F8_E8M0" => Ok(Self::F8E8M0),
            _ => Err(SafeTensorsError::UnsupportedDtype(s.to_string())),
        }
    }

    /// Get the size in bytes of a single element of this dtype
    pub fn element_size(&self) -> usize {
        match self {
            Self::F32 | Self::I32 => 4,
            Self::F16 | Self::BF16 | Self::I16 => 2,
            Self::F64 | Self::I64 => 8,
            Self::I8 | Self::U8 | Self::Bool | Self::F8E4M3 | Self::F8E8M0 => 1,
        }
    }

    /// Map to the crate's DType. Only the dtypes the streaming layer can
    /// address by (shard, offset, len) map to something; everything else
    /// returns None, which is how `tensor_spec` refuses to hand the
    /// streaming layer a tensor it cannot slice.
    ///
    /// Deliberately exhaustive rather than `_ => None`: a new wire dtype
    /// must make an explicit decision here instead of silently inheriting
    /// "unstreamable".
    pub fn to_dtype(&self) -> Option<crate::tensor::DType> {
        match self {
            Self::BF16 => Some(crate::tensor::DType::BF16),
            Self::F16 => Some(crate::tensor::DType::F16),
            Self::F32 => Some(crate::tensor::DType::F32),
            // FP8 stays out of the streaming layer on purpose, and it is
            // NOT because `DType::FP8E4M3` is missing -- that variant
            // exists. `TensorSpec` addresses a tensor as (shard, offset,
            // len), which is enough to slice the E4M3 element stream but
            // not to find its `*.weight_scale_inv` companion; an element
            // without its tile scale is unusable, so handing the streaming
            // layer a spec here would yield silently garbage experts rather
            // than an error. FP8 tensors are dequantized eagerly to BF16 by
            // `safetensors::fp8` instead; `SafeTensorsLoader::set_streaming`
            // warns when this bites. Revisit only when `TensorSpec` can
            // carry the companion grid.
            Self::F8E4M3 => None,
            // UE8M0 scales are opaque bytes, not tensors: the engram
            // tables slice them alongside their E4M3 weights (see the
            // variant docs), so they stay out of the streaming layer too.
            Self::F8E8M0 => None,
            Self::F64 | Self::I8 | Self::I16 | Self::I32 | Self::I64 | Self::U8 | Self::Bool => {
                None
            }
        }
    }
}

/// Metadata about a single tensor in a SafeTensors file
#[derive(Debug, Clone)]
pub struct SafeTensorInfo {
    pub dtype: SafeTensorsDtype,
    pub shape: Vec<usize>,
    pub data_start: usize, // byte offset relative to data section start
    pub data_end: usize,   // byte offset relative to data section start
}

impl SafeTensorInfo {
    pub fn byte_size(&self) -> usize {
        self.data_end - self.data_start
    }

    /// Element count of the declared shape, saturating at `usize::MAX` (the
    /// header is untrusted; see [`Self::checked_n_elements`]).
    pub fn n_elements(&self) -> usize {
        self.checked_n_elements().unwrap_or(usize::MAX)
    }

    /// Element count of the declared shape, or `None` when the product
    /// overflows (a wrapped count could otherwise match a short or empty
    /// data span).
    pub fn checked_n_elements(&self) -> Option<usize> {
        self.shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
    }
}

/// A parsed SafeTensors file with memory-mapped data
#[derive(Debug)]
pub struct SafeTensorsFile {
    mmap: Mmap,
    /// Kept for positional reads; see `GgufFile::read_tensor_range`.
    file: File,
    tensors: HashMap<String, SafeTensorInfo>,
    data_offset: usize, // = 8 + header_size
}

impl SafeTensorsFile {
    /// Open and parse a SafeTensors file
    pub fn open(path: impl AsRef<Path>) -> SafeTensorsResult<Self> {
        let file = File::open(path.as_ref())?;
        let mmap = unsafe { Mmap::map(&file)? };

        // Read 8-byte header size (u64 little-endian)
        if mmap.len() < 8 {
            return Err(SafeTensorsError::InvalidFormat(
                "File too small for header".to_string(),
            ));
        }

        let header_size = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;

        // Validate header size
        if header_size > mmap.len() - 8 {
            return Err(SafeTensorsError::InvalidFormat(format!(
                "Header size {} exceeds file size {}",
                header_size,
                mmap.len() - 8
            )));
        }

        let data_offset = 8 + header_size;

        // Parse JSON header
        let header_bytes = &mmap[8..data_offset];
        let header_json: HashMap<String, Value> = serde_json::from_slice(header_bytes)?;

        let mut tensors = HashMap::new();

        for (name, value) in header_json.iter() {
            // Skip metadata entries
            if name == "__metadata__" {
                continue;
            }

            let obj = value.as_object().ok_or_else(|| {
                SafeTensorsError::InvalidFormat(format!("Tensor {} is not an object", name))
            })?;

            // Parse dtype
            let dtype_str = obj.get("dtype").and_then(|v| v.as_str()).ok_or_else(|| {
                SafeTensorsError::InvalidFormat(format!("Missing dtype for tensor {}", name))
            })?;
            let dtype = SafeTensorsDtype::from_str(dtype_str)?;

            // Parse shape
            let shape_array = obj.get("shape").and_then(|v| v.as_array()).ok_or_else(|| {
                SafeTensorsError::InvalidFormat(format!("Missing shape for tensor {}", name))
            })?;
            let shape: Vec<usize> = shape_array
                .iter()
                .map(|v| {
                    v.as_u64()
                        .ok_or_else(|| {
                            SafeTensorsError::InvalidFormat(format!(
                                "Invalid shape value for tensor {}",
                                name
                            ))
                        })
                        .map(|x| x as usize)
                })
                .collect::<SafeTensorsResult<_>>()?;

            // Parse data_offsets
            let data_offsets = obj
                .get("data_offsets")
                .and_then(|v| v.as_array())
                .ok_or_else(|| {
                    SafeTensorsError::InvalidFormat(format!(
                        "Missing data_offsets for tensor {}",
                        name
                    ))
                })?;

            if data_offsets.len() != 2 {
                return Err(SafeTensorsError::InvalidFormat(format!(
                    "Expected 2 data_offsets for tensor {}, got {}",
                    name,
                    data_offsets.len()
                )));
            }

            let data_start = data_offsets[0].as_u64().ok_or_else(|| {
                SafeTensorsError::InvalidFormat(format!("Invalid data_start for tensor {}", name))
            })? as usize;

            let data_end = data_offsets[1].as_u64().ok_or_else(|| {
                SafeTensorsError::InvalidFormat(format!("Invalid data_end for tensor {}", name))
            })? as usize;

            // Offsets are file-controlled, and this is the ONLY place that can
            // make them trustworthy. `tensor_info` hands out `&SafeTensorInfo`
            // to callers that do arithmetic on `data_end` -- the batched-expert
            // path in `loader.rs` sizes a `Vec::with_capacity` from it, and
            // `Vec::with_capacity` aborts the process rather than returning an
            // error on an absurd request. Those callers cannot tell a checked
            // offset from a forged one, so a tensor whose offsets are reversed
            // or run past the payload is dropped here instead.
            //
            // Dropped, not fatal: a malformed entry has always presented to
            // callers as an absent tensor (`tensor_data`/`tensor_spec` return
            // `None`), and a checkpoint with one unreadable tensor must still
            // open so the caller reports which tensor is missing.
            let payload_len = mmap.len().saturating_sub(data_offset);
            if data_start > data_end || data_end > payload_len {
                tracing::warn!(
                    "safetensors: tensor {name} declares data_offsets \
                     [{data_start}, {data_end}] outside the file's \
                     {payload_len}-byte payload; ignoring it"
                );
                continue;
            }

            tensors.insert(
                name.clone(),
                SafeTensorInfo {
                    dtype,
                    shape,
                    data_start,
                    data_end,
                },
            );
        }

        Ok(Self {
            file,
            mmap,
            tensors,
            data_offset,
        })
    }

    /// Drop this process's mapping of `name`'s bytes (`MADV_DONTNEED`) once
    /// they have been copied out, so a streaming load does not accumulate
    /// the whole checkpoint as file-backed resident memory. The file stays
    /// mapped: a later read faults the pages back in from the page cache
    /// with the same contents. A no-op for unknown names and on platforms
    /// without `madvise`.
    pub fn release_pages(&self, name: &str) {
        let Some(info) = self.tensors.get(name) else {
            return;
        };
        let (Some(start), Some(end)) = (
            self.data_offset.checked_add(info.data_start),
            self.data_offset.checked_add(info.data_end),
        ) else {
            return;
        };
        if start >= end || end > self.mmap.len() {
            return;
        }
        #[cfg(unix)]
        {
            // SAFETY: the mapping is a read-only, shared mapping of a file
            // opened read-only, so MADV_DONTNEED cannot discard data: it only
            // unmaps the pages from this process, and any later access
            // (including through a slice still borrowed from `tensor_data`)
            // refaults the identical file contents. memmap2 rounds the range
            // out to page boundaries; a neighbouring tensor sharing a page
            // just refaults too.
            let _ = unsafe {
                self.mmap.unchecked_advise_range(
                    memmap2::UncheckedAdvice::DontNeed,
                    start,
                    end - start,
                )
            };
        }
    }

    /// Get the raw bytes for a tensor
    pub fn tensor_data(&self, name: &str) -> Option<&[u8]> {
        let info = self.tensors.get(name)?;
        // A file-controlled header can claim `data_start > data_end` (or
        // offsets large enough to overflow the `usize` addition below); both
        // must be rejected here rather than producing a reversed/OOB slice
        // or panicking on overflow.
        if info.data_start > info.data_end {
            return None;
        }
        let start = self.data_offset.checked_add(info.data_start)?;
        let end = self.data_offset.checked_add(info.data_end)?;

        if end > self.mmap.len() {
            return None;
        }

        Some(&self.mmap[start..end])
    }

    /// Get tensor metadata
    pub fn tensor_info(&self, name: &str) -> Option<&SafeTensorInfo> {
        self.tensors.get(name)
    }

    /// Iterator over all tensor names
    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(|s| s.as_str())
    }

    /// Get the number of tensors in this file
    pub fn num_tensors(&self) -> usize {
        self.tensors.len()
    }
}

/// Manages a sharded SafeTensors model
#[derive(Debug)]
pub struct ShardedSafeTensors {
    shards: Vec<SafeTensorsFile>,
    tensor_to_shard: HashMap<String, usize>, // tensor name -> shard index
}

impl ShardedSafeTensors {
    /// Open a sharded or single-file SafeTensors model
    ///
    /// First looks for model.safetensors.index.json, then falls back to model.safetensors
    pub fn open(dir: impl AsRef<Path>) -> SafeTensorsResult<Self> {
        let dir = dir.as_ref();
        let index_path = dir.join("model.safetensors.index.json");
        let single_path = dir.join("model.safetensors");

        if index_path.exists() {
            // Sharded model
            let index_file = File::open(&index_path)?;
            let index_json: Value = serde_json::from_reader(index_file)?;

            let weight_map = index_json
                .get("weight_map")
                .and_then(|v| v.as_object())
                .ok_or_else(|| {
                    SafeTensorsError::InvalidFormat(
                        "Missing or invalid weight_map in index.json".to_string(),
                    )
                })?;

            // Collect unique shard filenames
            let mut shard_filenames: Vec<String> = weight_map
                .values()
                .filter_map(|v| v.as_str())
                .map(|s| s.to_string())
                .collect();
            shard_filenames.sort();
            shard_filenames.dedup();

            // Open each shard
            let mut shards = Vec::new();
            let mut shard_name_to_idx = HashMap::new();

            for (idx, filename) in shard_filenames.iter().enumerate() {
                let shard_path = dir.join(filename);
                let shard = SafeTensorsFile::open(&shard_path)?;
                shards.push(shard);
                shard_name_to_idx.insert(filename.clone(), idx);
            }

            // Build tensor -> shard index mapping
            let mut tensor_to_shard = HashMap::new();
            for (tensor_name, shard_filename) in weight_map.iter() {
                let shard_filename_str = shard_filename.as_str().ok_or_else(|| {
                    SafeTensorsError::InvalidFormat(format!(
                        "Invalid shard filename for tensor {}",
                        tensor_name
                    ))
                })?;

                let shard_idx = shard_name_to_idx.get(shard_filename_str).ok_or_else(|| {
                    SafeTensorsError::InvalidFormat(format!(
                        "Shard {} not found for tensor {}",
                        shard_filename_str, tensor_name
                    ))
                })?;

                tensor_to_shard.insert(tensor_name.clone(), *shard_idx);
            }

            Ok(Self {
                shards,
                tensor_to_shard,
            })
        } else if single_path.exists() {
            // Single-file model
            let shard = SafeTensorsFile::open(&single_path)?;
            let tensor_to_shard: HashMap<String, usize> = shard
                .tensor_names()
                .map(|name| (name.to_string(), 0))
                .collect();

            Ok(Self {
                shards: vec![shard],
                tensor_to_shard,
            })
        } else {
            Err(SafeTensorsError::InvalidFormat(
                "No model.safetensors or model.safetensors.index.json found".to_string(),
            ))
        }
    }

    /// Get the raw bytes for a tensor
    pub fn tensor_data(&self, name: &str) -> Option<&[u8]> {
        let shard_idx = self.tensor_to_shard.get(name)?;
        let shard = self.shards.get(*shard_idx)?;
        shard.tensor_data(name)
    }

    /// [`SafeTensorsFile::release_pages`] on the shard holding `name`.
    pub fn release_pages(&self, name: &str) {
        if let Some(shard) = self
            .tensor_to_shard
            .get(name)
            .and_then(|&i| self.shards.get(i))
        {
            shard.release_pages(name);
        }
    }

    /// Get tensor metadata
    pub fn tensor_info(&self, name: &str) -> Option<&SafeTensorInfo> {
        let shard_idx = self.tensor_to_shard.get(name)?;
        let shard = self.shards.get(*shard_idx)?;
        shard.tensor_info(name)
    }

    /// Get all tensor names across all shards
    pub fn tensor_names(&self) -> Vec<String> {
        self.tensor_to_shard.keys().cloned().collect()
    }

    /// Every tensor's name and header across all shards, borrowed from the
    /// already-parsed headers (no clone, no re-parse).
    pub fn tensor_infos(&self) -> impl Iterator<Item = (&str, &SafeTensorInfo)> {
        self.shards
            .iter()
            .flat_map(|shard| shard.tensors.iter().map(|(n, i)| (n.as_str(), i)))
    }

    /// Get the number of tensors across all shards
    pub fn num_tensors(&self) -> usize {
        self.tensor_to_shard.len()
    }

    /// Whether any tensor in any shard is stored as `dtype`.
    ///
    /// Used by `SafeTensorsLoader::set_streaming` to explain why an FP8
    /// checkpoint gets no expert streaming. Walks the per-shard maps
    /// directly rather than going through `tensor_names()`, which clones
    /// every key (91,991 `String`s on DeepSeek-V3).
    pub fn contains_dtype(&self, dtype: SafeTensorsDtype) -> bool {
        self.shards
            .iter()
            .any(|shard| shard.tensors.values().any(|info| info.dtype == dtype))
    }

    /// Total bytes of every tensor stored as `dtype`, across all shards.
    ///
    /// Used to size the eager FP8 fallback before taking it: the fallback
    /// materialises these tensors as BF16, and on a real FP8 checkpoint
    /// that is hundreds of gigabytes.
    pub fn bytes_with_dtype(&self, dtype: SafeTensorsDtype) -> u64 {
        self.shards
            .iter()
            .flat_map(|shard| shard.tensors.values())
            .filter(|info| info.dtype == dtype)
            .map(|info| {
                info.shape
                    .iter()
                    .try_fold(1u64, |acc, &d| acc.checked_mul(d as u64))
                    .and_then(|n| n.checked_mul(dtype.element_size() as u64))
                    .unwrap_or(u64::MAX)
            })
            .fold(0u64, |acc, n| acc.saturating_add(n))
    }

    pub fn shard_of(&self, name: &str) -> Option<usize> {
        self.tensor_to_shard.get(name).copied()
    }

    /// Positional read of a tensor range; see `GgufFile::read_tensor_range`.
    pub fn read_tensor_range(
        &self,
        shard: usize,
        offset: u64,
        buf: &mut [u8],
    ) -> Option<std::io::Result<()>> {
        let f = self.shards.get(shard)?;
        let start = offset.checked_add(f.data_offset as u64)?;
        let end = start.checked_add(buf.len() as u64)?;
        if end > f.mmap.len() as u64 {
            return None;
        }
        crate::io::read_exact_at(&f.file, buf, start)
    }

    /// Bounds-checked raw slice by (shard, data-relative offset, len).
    /// The streaming layer's only byte-access path for SafeTensors,
    /// mirroring `GgufFile::tensor_slice`.
    pub fn tensor_slice(&self, shard: usize, offset: u64, len: usize) -> Option<&[u8]> {
        let file = self.shards.get(shard)?;
        let start = usize::try_from(offset)
            .ok()?
            .checked_add(file.data_offset)?;
        let end = start.checked_add(len)?;
        if end > file.mmap.len() {
            return None;
        }
        Some(&file.mmap[start..end])
    }

    /// Lazy handle for a named tensor. Stamps the SAME transposed shape
    /// the eager loader produces (2D `[out,in]` -> `[in,out]`; bytes unmoved).
    pub fn tensor_spec(&self, name: &str) -> Option<crate::model::streaming::TensorSpec> {
        let shard = self.shard_of(name)?;
        let info = self.shards.get(shard)?.tensor_info(name)?;
        let dtype = info.dtype.to_dtype()?;
        let shape = match info.shape.as_slice() {
            [out, inn] => vec![*inn, *out],
            other => other.to_vec(),
        };
        let len = info.data_end.checked_sub(info.data_start)?;
        // A lying header can claim a byte length that disagrees with its own
        // shape/dtype (e.g. shape says 128 BF16 elements but data_offsets
        // span only 200 bytes instead of 256). Reject the spec outright
        // rather than handing the streaming layer a slice whose length
        // doesn't match what its shape/dtype imply.
        let expected_len = info
            .checked_n_elements()?
            .checked_mul(info.dtype.element_size())?;
        if len != expected_len {
            return None;
        }
        Some(crate::model::streaming::TensorSpec {
            shard,
            offset: info.data_start as u64,
            len,
            dtype,
            shape,
            name: name.to_string(),
            nvfp4: None,
        })
    }
}

/// Convert BF16 bytes to F32 vec.
///
/// A4: reads via `chunks_exact(2)` + `from_le_bytes` rather than
/// `bytemuck::cast_slice`, which requires 2-byte alignment and panics
/// otherwise. A mmap-view tensor's data offset is an arbitrary sum of
/// preceding tensors' sizes and is not guaranteed to be 2-byte aligned
/// (the same reasoning documented on safetensors/loader.rs's F32 arm,
/// which avoids `cast_slice` for exactly this reason). Any trailing odd
/// byte (a malformed input) is silently ignored, matching
/// `cast_slice`'s behavior of operating only on whole elements.
pub fn bf16_to_f32(data: &[u8]) -> Vec<f32> {
    data.as_chunks::<2>()
        .0
        .iter()
        .map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32())
        .collect()
}

/// Convert F16 bytes to F32 vec. See `bf16_to_f32` for the alignment
/// rationale (A4).
pub fn f16_to_f32(data: &[u8]) -> Vec<f32> {
    data.as_chunks::<2>()
        .0
        .iter()
        .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
        .collect()
}

/// Test helper: write a minimal SafeTensors file to disk.
/// Used by both store.rs and reader.rs tests.
#[cfg(test)]
pub(crate) fn write_test_safetensors(
    dir: &Path,
    tensors: &[(&str, Vec<usize>, SafeTensorsDtype, Vec<u8>)],
) {
    use std::fs;
    use std::io::Write;

    fs::create_dir_all(dir).unwrap();

    let mut header_obj = serde_json::json!({});
    let mut data_offset = 0;

    for (name, shape, dtype, data) in tensors {
        let data_start = data_offset;
        let data_end = data_offset + data.len();
        data_offset = data_end;

        let dtype_str = match dtype {
            SafeTensorsDtype::F32 => "F32",
            SafeTensorsDtype::F16 => "F16",
            SafeTensorsDtype::BF16 => "BF16",
            SafeTensorsDtype::F64 => "F64",
            SafeTensorsDtype::I8 => "I8",
            SafeTensorsDtype::I16 => "I16",
            SafeTensorsDtype::I32 => "I32",
            SafeTensorsDtype::I64 => "I64",
            SafeTensorsDtype::U8 => "U8",
            SafeTensorsDtype::Bool => "BOOL",
            SafeTensorsDtype::F8E4M3 => "F8_E4M3",
            SafeTensorsDtype::F8E8M0 => "F8_E8M0",
        };

        header_obj[name] = serde_json::json!({
            "dtype": dtype_str,
            "shape": shape,
            "data_offsets": [data_start, data_end]
        });
    }

    let header_str = serde_json::to_string(&header_obj).unwrap();
    let header_bytes = header_str.as_bytes();

    let mut file = std::fs::File::create(dir.join("model.safetensors")).unwrap();
    file.write_all(&(header_bytes.len() as u64).to_le_bytes())
        .unwrap();
    file.write_all(header_bytes).unwrap();

    for (_, _, _, data) in tensors {
        file.write_all(data).unwrap();
    }
    file.flush().unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::NamedTempFile;

    /// A4: `bf16_to_f32`/`f16_to_f32` must tolerate a 2-byte-misaligned
    /// input slice (e.g. a mmap view whose data offset isn't a multiple of
    /// 2), rather than panicking via `bytemuck::cast_slice`'s alignment
    /// requirement — the deleted inline code this replaced tolerated any
    /// alignment, and safetensors/loader.rs's F32 arm deliberately avoids
    /// `cast_slice` for exactly this reason.
    #[test]
    fn test_bf16_to_f32_tolerates_misaligned_slice() {
        // 34-byte buffer; &buf[1..33] is 32 bytes (16 bf16 values) starting
        // at an odd offset relative to the allocation.
        let vals: Vec<half::bf16> = (0..17)
            .map(|i| half::bf16::from_f32(i as f32 * 0.5))
            .collect();
        let mut buf = Vec::with_capacity(34);
        buf.push(0xAAu8); // pad byte to force misalignment
        for v in &vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        assert_eq!(buf.len(), 1 + 17 * 2);

        let misaligned = &buf[1..33]; // 16 values, odd start offset
        let out = std::panic::catch_unwind(|| bf16_to_f32(misaligned));
        assert!(
            out.is_ok(),
            "bf16_to_f32 must not panic on misaligned input"
        );
        let out = out.unwrap();
        assert_eq!(out.len(), 16);
        for (i, &f) in out.iter().enumerate() {
            assert_eq!(f, vals[i].to_f32());
        }
    }

    /// A4: same alignment tolerance for `f16_to_f32`.
    #[test]
    fn test_f16_to_f32_tolerates_misaligned_slice() {
        let vals: Vec<half::f16> = (0..17)
            .map(|i| half::f16::from_f32(i as f32 * 0.25))
            .collect();
        let mut buf = Vec::with_capacity(34);
        buf.push(0xAAu8);
        for v in &vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }

        let misaligned = &buf[1..33];
        let out = std::panic::catch_unwind(|| f16_to_f32(misaligned));
        assert!(out.is_ok(), "f16_to_f32 must not panic on misaligned input");
        let out = out.unwrap();
        assert_eq!(out.len(), 16);
        for (i, &f) in out.iter().enumerate() {
            assert_eq!(f, vals[i].to_f32());
        }
    }

    #[test]
    fn test_dtype_from_str() {
        assert_eq!(
            SafeTensorsDtype::from_str("F32").unwrap(),
            SafeTensorsDtype::F32
        );
        assert_eq!(
            SafeTensorsDtype::from_str("F16").unwrap(),
            SafeTensorsDtype::F16
        );
        assert_eq!(
            SafeTensorsDtype::from_str("BF16").unwrap(),
            SafeTensorsDtype::BF16
        );
        assert_eq!(
            SafeTensorsDtype::from_str("F64").unwrap(),
            SafeTensorsDtype::F64
        );
        assert_eq!(
            SafeTensorsDtype::from_str("I8").unwrap(),
            SafeTensorsDtype::I8
        );
        assert_eq!(
            SafeTensorsDtype::from_str("I16").unwrap(),
            SafeTensorsDtype::I16
        );
        assert_eq!(
            SafeTensorsDtype::from_str("I32").unwrap(),
            SafeTensorsDtype::I32
        );
        assert_eq!(
            SafeTensorsDtype::from_str("I64").unwrap(),
            SafeTensorsDtype::I64
        );
        assert_eq!(
            SafeTensorsDtype::from_str("U8").unwrap(),
            SafeTensorsDtype::U8
        );
        assert_eq!(
            SafeTensorsDtype::from_str("BOOL").unwrap(),
            SafeTensorsDtype::Bool
        );
        assert_eq!(
            SafeTensorsDtype::from_str("F8_E4M3").unwrap(),
            SafeTensorsDtype::F8E4M3
        );
        assert!(SafeTensorsDtype::from_str("INVALID").is_err());
    }

    #[test]
    fn fp8_dtype_properties() {
        // One byte per element, so `tensor_spec`'s shape/dtype byte-length
        // check and `SafeTensorInfo::byte_size` both work unchanged.
        assert_eq!(SafeTensorsDtype::F8E4M3.element_size(), 1);
        // Deliberately unstreamable: `TensorSpec` cannot carry a
        // block-scale companion grid, so FP8 must go through the eager
        // dequant path in `safetensors::fp8`.
        // Not for want of a DType: `DType::FP8E4M3` exists. The refusal is
        // about `TensorSpec` being unable to carry the block-scale
        // companion, so this must stay None even though a mapping is now
        // expressible.
        assert!(SafeTensorsDtype::F8E4M3.to_dtype().is_none());
    }

    /// Regression test for the core CAI-46 bug: `SafeTensorsFile::open`
    /// parses dtypes with `?` inside its per-entry loop, so before
    /// `F8_E4M3` was a known tag a SINGLE fp8 tensor aborted the whole
    /// file open with `UnsupportedDtype` — i.e. every DeepSeek-V3-class
    /// checkpoint was unopenable, not merely unloadable.
    #[test]
    fn open_accepts_fp8_tensors_and_their_scale_companions() {
        let dir = tempfile::TempDir::new().unwrap();
        write_test_safetensors(
            dir.path(),
            &[
                (
                    "w.weight",
                    vec![4, 4],
                    SafeTensorsDtype::F8E4M3,
                    vec![0x38u8; 16],
                ),
                (
                    "w.weight_scale_inv",
                    vec![1, 1],
                    SafeTensorsDtype::F32,
                    1.0f32.to_le_bytes().to_vec(),
                ),
                ("norm.weight", vec![4], SafeTensorsDtype::BF16, vec![0u8; 8]),
            ],
        );

        let st = ShardedSafeTensors::open(dir.path()).unwrap();
        let info = st.tensor_info("w.weight").unwrap();
        assert_eq!(info.dtype, SafeTensorsDtype::F8E4M3);
        assert_eq!(info.shape, vec![4, 4]);
        assert_eq!(info.byte_size(), 16);
        assert_eq!(st.tensor_data("w.weight").unwrap().len(), 16);
        // ...but FP8 still gets no streaming spec.
        assert!(st.tensor_spec("w.weight").is_none());
        assert!(st.tensor_spec("norm.weight").is_some());

        assert!(st.contains_dtype(SafeTensorsDtype::F8E4M3));
        assert!(st.contains_dtype(SafeTensorsDtype::BF16));
        assert!(!st.contains_dtype(SafeTensorsDtype::F16));
    }

    #[test]
    fn test_parse_single_file() {
        // Create a temp SafeTensors file with 2 F32 tensors
        let mut tmpfile = NamedTempFile::new().unwrap();

        // Tensor 1: [2, 3] F32 with values [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        // Tensor 2: [4] F32 with values [10.0, 20.0, 30.0, 40.0]

        let tensor1_data: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let tensor2_data: Vec<f32> = vec![10.0, 20.0, 30.0, 40.0];

        let tensor1_bytes: Vec<u8> = tensor1_data.iter().flat_map(|f| f.to_le_bytes()).collect();
        let tensor2_bytes: Vec<u8> = tensor2_data.iter().flat_map(|f| f.to_le_bytes()).collect();

        // Build JSON header
        let header_json = serde_json::json!({
            "__metadata__": {"format": "pt"},
            "tensor1": {
                "dtype": "F32",
                "shape": [2, 3],
                "data_offsets": [0, tensor1_bytes.len()]
            },
            "tensor2": {
                "dtype": "F32",
                "shape": [4],
                "data_offsets": [tensor1_bytes.len(), tensor1_bytes.len() + tensor2_bytes.len()]
            }
        });

        let header_str = serde_json::to_string(&header_json).unwrap();
        let header_bytes = header_str.as_bytes();

        // Write file: 8-byte header size, JSON header, tensor data
        tmpfile
            .write_all(&(header_bytes.len() as u64).to_le_bytes())
            .unwrap();
        tmpfile.write_all(header_bytes).unwrap();
        tmpfile.write_all(&tensor1_bytes).unwrap();
        tmpfile.write_all(&tensor2_bytes).unwrap();
        tmpfile.flush().unwrap();

        // Parse
        let st = SafeTensorsFile::open(tmpfile.path()).unwrap();

        // Verify tensor count
        assert_eq!(st.num_tensors(), 2);

        // Verify tensor1
        let info1 = st.tensor_info("tensor1").unwrap();
        assert_eq!(info1.dtype, SafeTensorsDtype::F32);
        assert_eq!(info1.shape, vec![2, 3]);
        assert_eq!(info1.n_elements(), 6);
        assert_eq!(info1.byte_size(), 24);

        let data1 = st.tensor_data("tensor1").unwrap();
        // Convert bytes to f32 safely (handles potential alignment issues)
        let f32_data1: Vec<f32> = data1
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();
        assert_eq!(f32_data1, tensor1_data);

        // Verify tensor2
        let info2 = st.tensor_info("tensor2").unwrap();
        assert_eq!(info2.dtype, SafeTensorsDtype::F32);
        assert_eq!(info2.shape, vec![4]);
        assert_eq!(info2.n_elements(), 4);
        assert_eq!(info2.byte_size(), 16);

        let data2 = st.tensor_data("tensor2").unwrap();
        // Convert bytes to f32 safely (handles potential alignment issues)
        let f32_data2: Vec<f32> = data2
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();
        assert_eq!(f32_data2, tensor2_data);
    }

    #[test]
    fn test_bf16_to_f32() {
        // BF16 representation of 1.0 is 0x3F80
        // In little-endian bytes: [0x80, 0x3F]
        let bf16_bytes: Vec<u8> = vec![0x80, 0x3F, 0x00, 0x40]; // 1.0, 2.0 in BF16
        let f32_vec = bf16_to_f32(&bf16_bytes);

        assert_eq!(f32_vec.len(), 2);
        assert!((f32_vec[0] - 1.0).abs() < 1e-6);
        assert!((f32_vec[1] - 2.0).abs() < 1e-6);
    }

    #[test]
    fn test_f16_to_f32() {
        // F16 representation of 1.0
        let one_f16 = half::f16::from_f32(1.0);
        let two_f16 = half::f16::from_f32(2.0);

        let f16_bytes: Vec<u8> = vec![
            one_f16.to_bits().to_le_bytes()[0],
            one_f16.to_bits().to_le_bytes()[1],
            two_f16.to_bits().to_le_bytes()[0],
            two_f16.to_bits().to_le_bytes()[1],
        ];

        let f32_vec = f16_to_f32(&f16_bytes);

        assert_eq!(f32_vec.len(), 2);
        assert!((f32_vec[0] - 1.0).abs() < 1e-3);
        assert!((f32_vec[1] - 2.0).abs() < 1e-3);
    }

    #[test]
    fn test_tensor_not_found() {
        let mut tmpfile = NamedTempFile::new().unwrap();

        let header_json = serde_json::json!({
            "tensor1": {
                "dtype": "F32",
                "shape": [2],
                "data_offsets": [0, 8]
            }
        });

        let header_str = serde_json::to_string(&header_json).unwrap();
        let header_bytes = header_str.as_bytes();

        tmpfile
            .write_all(&(header_bytes.len() as u64).to_le_bytes())
            .unwrap();
        tmpfile.write_all(header_bytes).unwrap();
        tmpfile.write_all(&[0u8; 8]).unwrap(); // dummy data
        tmpfile.flush().unwrap();

        let st = SafeTensorsFile::open(tmpfile.path()).unwrap();

        assert!(st.tensor_info("nonexistent").is_none());
        assert!(st.tensor_data("nonexistent").is_none());
    }

    #[test]
    fn tensor_spec_and_slice_roundtrip() {
        let dir = tempfile::TempDir::new().unwrap();
        // one BF16 2D tensor [out=3, in=4] => 24 bytes, and one F32 1D [4]
        let bf16_bytes: Vec<u8> = (0..24).collect();
        let f32_bytes: Vec<u8> = (0..16).collect();
        write_test_safetensors(
            dir.path(),
            &[
                (
                    "w2d",
                    vec![3, 4],
                    SafeTensorsDtype::BF16,
                    bf16_bytes.clone(),
                ),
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
        assert!(
            st.tensor_slice(spec.shard, spec.offset, usize::MAX)
                .is_none()
        );
        assert!(st.tensor_slice(99, 0, 4).is_none());
        // unknown name / unsupported dtype -> None
        assert!(st.tensor_spec("nope").is_none());
    }

    #[test]
    fn tensor_spec_malformed_reversed_offsets() {
        // Regression test: malformed file with reversed offsets (data_end < data_start)
        // must not panic in tensor_spec, should return None gracefully.
        let dir = tempfile::TempDir::new().unwrap();
        use std::fs;
        use std::io::Write;

        fs::create_dir_all(dir.path()).unwrap();

        // Manually construct a malformed header with reversed offsets
        // data_offsets: [100, 50] (end < start)
        let header_json = serde_json::json!({
            "bad_tensor": {
                "dtype": "F32",
                "shape": [2, 3],
                "data_offsets": [100, 50]
            }
        });

        let header_str = serde_json::to_string(&header_json).unwrap();
        let header_bytes = header_str.as_bytes();

        let mut file = std::fs::File::create(dir.path().join("model.safetensors")).unwrap();
        file.write_all(&(header_bytes.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(header_bytes).unwrap();
        // Write minimal data padding (reversed offsets will be out of bounds anyway)
        file.write_all(&[0u8; 200]).unwrap();
        file.flush().unwrap();

        let st = ShardedSafeTensors::open(dir.path()).unwrap();

        // tensor_spec must return None for malformed offsets, never panic
        assert!(st.tensor_spec("bad_tensor").is_none());
    }

    #[test]
    fn tensor_spec_rejects_shape_dtype_byte_length_mismatch() {
        // A lying header: shape says [4, 32] BF16 (128 elements * 2 bytes =
        // 256 bytes) but data_offsets only spans 200 bytes. tensor_spec must
        // return None rather than handing out a spec whose `len` disagrees
        // with what its own shape/dtype imply.
        let dir = tempfile::TempDir::new().unwrap();
        use std::fs;
        use std::io::Write;

        fs::create_dir_all(dir.path()).unwrap();

        let header_json = serde_json::json!({
            "lying_tensor": {
                "dtype": "BF16",
                "shape": [4, 32],
                "data_offsets": [0, 200]
            }
        });

        let header_str = serde_json::to_string(&header_json).unwrap();
        let header_bytes = header_str.as_bytes();

        let mut file = std::fs::File::create(dir.path().join("model.safetensors")).unwrap();
        file.write_all(&(header_bytes.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(header_bytes).unwrap();
        file.write_all(&[0u8; 200]).unwrap();
        file.flush().unwrap();

        let st = ShardedSafeTensors::open(dir.path()).unwrap();
        assert!(st.tensor_spec("lying_tensor").is_none());
    }

    /// `tensor_info` is the accessor that sizes buffers: `loader.rs`'s
    /// batched-expert path reads `data_end` from it and feeds the product
    /// into `Vec::with_capacity`, which ABORTS rather than erroring on an
    /// absurd request. So an out-of-bounds tensor must be gone from the map
    /// entirely, not merely refused by the byte-slicing accessors.
    #[test]
    fn a_tensor_claiming_bytes_past_the_payload_is_dropped_at_open() {
        let dir = tempfile::TempDir::new().unwrap();
        use std::fs;
        use std::io::Write;

        fs::create_dir_all(dir.path()).unwrap();

        let header_json = serde_json::json!({
            "honest": {
                "dtype": "F32",
                "shape": [2],
                "data_offsets": [0, 8]
            },
            // 200 bytes of payload follow, so this runs a long way past it.
            "past_the_end": {
                "dtype": "F32",
                "shape": [1u64 << 40, 1u64 << 20],
                "data_offsets": [0, usize::MAX / 2]
            }
        });

        let header_str = serde_json::to_string(&header_json).unwrap();
        let header_bytes = header_str.as_bytes();

        let mut file = std::fs::File::create(dir.path().join("model.safetensors")).unwrap();
        file.write_all(&(header_bytes.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(header_bytes).unwrap();
        file.write_all(&[0u8; 200]).unwrap();
        file.flush().unwrap();

        let st = SafeTensorsFile::open(dir.path().join("model.safetensors")).unwrap();

        // The honest tensor is unaffected -- this must not reject whole files.
        assert!(st.tensor_info("honest").is_some());
        assert_eq!(st.tensor_data("honest").map(|d| d.len()), Some(8));

        // The forged one is absent from the map, so no caller can size a
        // buffer from its `data_end`.
        assert!(
            st.tensor_info("past_the_end").is_none(),
            "a tensor claiming bytes past the payload survived into tensor_info"
        );
        assert!(st.tensor_data("past_the_end").is_none());
    }

    #[test]
    fn tensor_data_rejects_reversed_and_overflowing_offsets() {
        // Regression test for the rollup finding: `tensor_data`'s
        // `data_start..data_end` slice must be bounds/ordering-checked, not
        // sliced unchecked from a file-controlled header.
        let dir = tempfile::TempDir::new().unwrap();
        use std::fs;
        use std::io::Write;

        fs::create_dir_all(dir.path()).unwrap();

        let header_json = serde_json::json!({
            "reversed": {
                "dtype": "F32",
                "shape": [2, 3],
                "data_offsets": [100, 50]
            },
            "overflowing": {
                "dtype": "F32",
                "shape": [2, 3],
                "data_offsets": [0, usize::MAX]
            }
        });

        let header_str = serde_json::to_string(&header_json).unwrap();
        let header_bytes = header_str.as_bytes();

        let mut file = std::fs::File::create(dir.path().join("model.safetensors")).unwrap();
        file.write_all(&(header_bytes.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(header_bytes).unwrap();
        file.write_all(&[0u8; 200]).unwrap();
        file.flush().unwrap();

        let st = SafeTensorsFile::open(dir.path().join("model.safetensors")).unwrap();
        assert!(st.tensor_data("reversed").is_none());
        assert!(st.tensor_data("overflowing").is_none());
    }

    /// V41 engram scales ride the `F8_E8M0` wire tag (torch
    /// `float8_e8m0fnu`): one opaque byte per scale, so it parses with
    /// element size 1 and stays out of the streaming dtype map (scales
    /// are read as raw bytes by the engram tables, never as tensors).
    #[test]
    fn f8_e8m0_parses_with_size_1() {
        assert_eq!(
            SafeTensorsDtype::from_str("F8_E8M0").unwrap(),
            SafeTensorsDtype::F8E8M0
        );
        assert_eq!(SafeTensorsDtype::F8E8M0.element_size(), 1);
        assert_eq!(SafeTensorsDtype::F8E8M0.to_dtype(), None);

        let dir = tempfile::TempDir::new().unwrap();
        write_test_safetensors(
            dir.path(),
            &[("scale", vec![2], SafeTensorsDtype::F8E8M0, vec![127u8, 128])],
        );
        let st = SafeTensorsFile::open(dir.path().join("model.safetensors")).unwrap();
        assert_eq!(st.tensor_data("scale"), Some([127u8, 128].as_slice()));
    }

    /// Resident kB of this process's mappings of `path` (Linux smaps).
    #[cfg(target_os = "linux")]
    fn mapped_rss_kb(path: &Path) -> u64 {
        let smaps = std::fs::read_to_string("/proc/self/smaps").unwrap();
        let want = path.to_string_lossy().into_owned();
        let mut in_map = false;
        let mut total = 0;
        for line in smaps.lines() {
            let first = line.split_whitespace().next().unwrap_or("");
            if first.contains('-') && first.chars().all(|c| c.is_ascii_hexdigit() || c == '-') {
                in_map = line.trim_end().ends_with(want.as_str());
            } else if in_map && let Some(rest) = line.strip_prefix("Rss:") {
                total += rest
                    .trim()
                    .trim_end_matches("kB")
                    .trim()
                    .parse::<u64>()
                    .unwrap();
            }
        }
        total
    }

    /// `release_pages` drops a tensor's pages from this process's RSS and
    /// the bytes read back unchanged afterwards.
    #[cfg(target_os = "linux")]
    #[test]
    fn release_pages_drops_resident_pages_keeps_contents() {
        let dir = tempfile::TempDir::new().unwrap();
        let n = 8 << 20;
        let big: Vec<u8> = (0..n).map(|i| (i * 31 % 251) as u8).collect();
        write_test_safetensors(
            dir.path(),
            &[("big", vec![n], SafeTensorsDtype::U8, big.clone())],
        );
        let path = dir.path().join("model.safetensors");
        let st = SafeTensorsFile::open(&path).unwrap();

        assert_eq!(st.tensor_data("big").unwrap(), big.as_slice());
        let touched = mapped_rss_kb(&path);
        assert!(
            touched >= 7 * 1024,
            "reading 8 MiB left only {touched} kB resident"
        );

        st.release_pages("big");
        let released = mapped_rss_kb(&path);
        assert!(
            released < 1024,
            "after release_pages {released} kB of the mapping is still resident"
        );
        assert_eq!(
            st.tensor_data("big").unwrap(),
            big.as_slice(),
            "contents changed after release_pages"
        );
        // Unknown names are a no-op.
        st.release_pages("missing");
    }

    /// A header whose shape product overflows must not wrap to a small
    /// element count that matches its (empty) span and yield a spec.
    #[test]
    fn overflowing_shape_yields_no_streaming_spec() {
        let dir = tempfile::TempDir::new().unwrap();
        let header = serde_json::json!({
            "w": { "dtype": "F32", "shape": [8589934592u64, 8589934592u64], "data_offsets": [0, 0] }
        })
        .to_string();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        let path = dir.path().join("model.safetensors");
        std::fs::write(&path, bytes).unwrap();
        let files = ShardedSafeTensors::open(dir.path()).unwrap();
        assert!(files.tensor_spec("w").is_none());
    }
}
