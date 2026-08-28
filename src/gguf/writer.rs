//! GGUF file writer for model export and quantization
//!
//! This module provides functionality to write GGUF files, enabling:
//! - Model quantization and export
//! - Metadata modification
//! - Tensor conversion between formats

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Seek, Write};
use std::path::{Path, PathBuf};

use super::GgufError;
use super::constants::{GGUF_DEFAULT_ALIGNMENT, GGUF_MAGIC, GgmlType, GgufMetadataValueType};
use super::types::{MetadataArray, MetadataValue};

/// GGUF file writer
pub struct GgufWriter<W: Write + Seek> {
    writer: BufWriter<W>,
    version: u32,
    alignment: usize,
    metadata: HashMap<String, MetadataValue>,
    tensors: Vec<TensorToWrite>,
    data_written: bool,
}

/// Tensor information for writing
#[derive(Debug, Clone)]
pub struct TensorToWrite {
    /// Tensor name
    pub name: String,
    /// Dimensions
    pub dims: Vec<u64>,
    /// Data type
    pub dtype: GgmlType,
    /// Raw tensor data
    pub data: Vec<u8>,
}

impl TensorToWrite {
    /// Create a new tensor to write
    pub fn new(name: impl Into<String>, dims: Vec<u64>, dtype: GgmlType, data: Vec<u8>) -> Self {
        Self {
            name: name.into(),
            dims,
            dtype,
            data,
        }
    }

    /// Get the number of elements
    pub fn num_elements(&self) -> usize {
        self.dims.iter().map(|&d| d as usize).product()
    }

    /// Get the data size in bytes
    pub fn data_size(&self) -> usize {
        self.data.len()
    }
}

impl GgufWriter<File> {
    /// Create a new GGUF writer for a file path
    pub fn create<P: AsRef<Path>>(path: P) -> Result<Self, GgufError> {
        let file = File::create(path)?;
        Ok(Self::new(file))
    }
}

impl<W: Write + Seek> GgufWriter<W> {
    /// Create a new GGUF writer
    pub fn new(writer: W) -> Self {
        Self {
            writer: BufWriter::new(writer),
            version: 3,
            alignment: GGUF_DEFAULT_ALIGNMENT,
            metadata: HashMap::new(),
            tensors: Vec::new(),
            data_written: false,
        }
    }

    /// Set GGUF version (2 or 3)
    pub fn set_version(&mut self, version: u32) -> &mut Self {
        self.version = version;
        self
    }

    /// Set data alignment
    pub fn set_alignment(&mut self, alignment: usize) -> &mut Self {
        self.alignment = alignment;
        self
    }

    /// Add metadata value
    pub fn add_metadata(&mut self, key: impl Into<String>, value: MetadataValue) -> &mut Self {
        self.metadata.insert(key.into(), value);
        self
    }

    /// Add string metadata
    pub fn add_string(&mut self, key: impl Into<String>, value: impl Into<String>) -> &mut Self {
        self.add_metadata(key, MetadataValue::String(value.into()))
    }

    /// Add u16 metadata
    pub fn add_u16(&mut self, key: impl Into<String>, value: u16) -> &mut Self {
        self.add_metadata(key, MetadataValue::Uint16(value))
    }

    /// Add u32 metadata
    pub fn add_u32(&mut self, key: impl Into<String>, value: u32) -> &mut Self {
        self.add_metadata(key, MetadataValue::Uint32(value))
    }

    /// Add u64 metadata
    pub fn add_u64(&mut self, key: impl Into<String>, value: u64) -> &mut Self {
        self.add_metadata(key, MetadataValue::Uint64(value))
    }

    /// Add f32 metadata
    pub fn add_f32(&mut self, key: impl Into<String>, value: f32) -> &mut Self {
        self.add_metadata(key, MetadataValue::Float32(value))
    }

    /// Add bool metadata
    pub fn add_bool(&mut self, key: impl Into<String>, value: bool) -> &mut Self {
        self.add_metadata(key, MetadataValue::Bool(value))
    }

    /// Add a tensor
    pub fn add_tensor(&mut self, tensor: TensorToWrite) -> &mut Self {
        self.tensors.push(tensor);
        self
    }

    /// Write the GGUF file
    pub fn write(mut self) -> Result<(), GgufError> {
        if self.data_written {
            return Err(GgufError::InvalidData("Data already written".into()));
        }

        // Write header
        self.write_header()?;

        // Write metadata
        self.write_metadata()?;

        // Write tensor infos
        let tensor_offsets = self.write_tensor_infos()?;

        // Align to data section
        self.align_to(self.alignment)?;

        // Write tensor data
        self.write_tensor_data(&tensor_offsets)?;

        self.writer.flush()?;
        self.data_written = true;

        Ok(())
    }

    fn write_header(&mut self) -> Result<(), GgufError> {
        // Magic number
        self.writer.write_all(&GGUF_MAGIC.to_le_bytes())?;

        // Version
        self.writer.write_all(&self.version.to_le_bytes())?;

        // Tensor count
        let tensor_count = self.tensors.len() as u64;
        self.writer.write_all(&tensor_count.to_le_bytes())?;

        // Metadata count
        let metadata_count = self.metadata.len() as u64;
        self.writer.write_all(&metadata_count.to_le_bytes())?;

        Ok(())
    }

    fn write_metadata(&mut self) -> Result<(), GgufError> {
        // Sort keys for consistent output and clone values to avoid borrow issues
        let mut items: Vec<_> = self
            .metadata
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        items.sort_by(|a, b| a.0.cmp(&b.0));

        for (key, value) in items {
            self.write_string(&key)?;
            self.write_metadata_value(&value)?;
        }

        Ok(())
    }

    fn write_metadata_value(&mut self, value: &MetadataValue) -> Result<(), GgufError> {
        match value {
            MetadataValue::Uint8(v) => {
                self.write_u32(GgufMetadataValueType::Uint8 as u32)?;
                self.writer.write_all(&[*v])?;
            }
            MetadataValue::Int8(v) => {
                self.write_u32(GgufMetadataValueType::Int8 as u32)?;
                self.writer.write_all(&v.to_le_bytes())?;
            }
            MetadataValue::Uint16(v) => {
                self.write_u32(GgufMetadataValueType::Uint16 as u32)?;
                self.writer.write_all(&v.to_le_bytes())?;
            }
            MetadataValue::Int16(v) => {
                self.write_u32(GgufMetadataValueType::Int16 as u32)?;
                self.writer.write_all(&v.to_le_bytes())?;
            }
            MetadataValue::Uint32(v) => {
                self.write_u32(GgufMetadataValueType::Uint32 as u32)?;
                self.write_u32(*v)?;
            }
            MetadataValue::Int32(v) => {
                self.write_u32(GgufMetadataValueType::Int32 as u32)?;
                self.writer.write_all(&v.to_le_bytes())?;
            }
            MetadataValue::Uint64(v) => {
                self.write_u32(GgufMetadataValueType::Uint64 as u32)?;
                self.write_u64(*v)?;
            }
            MetadataValue::Int64(v) => {
                self.write_u32(GgufMetadataValueType::Int64 as u32)?;
                self.writer.write_all(&v.to_le_bytes())?;
            }
            MetadataValue::Float32(v) => {
                self.write_u32(GgufMetadataValueType::Float32 as u32)?;
                self.writer.write_all(&v.to_le_bytes())?;
            }
            MetadataValue::Float64(v) => {
                self.write_u32(GgufMetadataValueType::Float64 as u32)?;
                self.writer.write_all(&v.to_le_bytes())?;
            }
            MetadataValue::Bool(v) => {
                self.write_u32(GgufMetadataValueType::Bool as u32)?;
                self.writer.write_all(&[if *v { 1 } else { 0 }])?;
            }
            MetadataValue::String(v) => {
                self.write_u32(GgufMetadataValueType::String as u32)?;
                self.write_string(v)?;
            }
            MetadataValue::Array(arr) => {
                self.write_u32(GgufMetadataValueType::Array as u32)?;
                self.write_array(arr)?;
            }
        }

        Ok(())
    }

    fn write_array(&mut self, arr: &MetadataArray) -> Result<(), GgufError> {
        // Infer element type from first value
        let elem_type = if let Some(first) = arr.values.first() {
            match first {
                MetadataValue::Uint8(_) => GgufMetadataValueType::Uint8,
                MetadataValue::Int8(_) => GgufMetadataValueType::Int8,
                MetadataValue::Uint16(_) => GgufMetadataValueType::Uint16,
                MetadataValue::Int16(_) => GgufMetadataValueType::Int16,
                MetadataValue::Uint32(_) => GgufMetadataValueType::Uint32,
                MetadataValue::Int32(_) => GgufMetadataValueType::Int32,
                MetadataValue::Uint64(_) => GgufMetadataValueType::Uint64,
                MetadataValue::Int64(_) => GgufMetadataValueType::Int64,
                MetadataValue::Float32(_) => GgufMetadataValueType::Float32,
                MetadataValue::Float64(_) => GgufMetadataValueType::Float64,
                MetadataValue::Bool(_) => GgufMetadataValueType::Bool,
                MetadataValue::String(_) => GgufMetadataValueType::String,
                MetadataValue::Array(_) => GgufMetadataValueType::Array,
            }
        } else {
            GgufMetadataValueType::Uint32 // Default for empty arrays
        };

        // Write element type
        self.write_u32(elem_type as u32)?;

        // Write count
        self.write_u64(arr.values.len() as u64)?;

        // Write values
        for value in &arr.values {
            // Write value without type prefix (array elements don't have individual type tags)
            self.write_metadata_value_raw(value)?;
        }

        Ok(())
    }

    fn write_metadata_value_raw(&mut self, value: &MetadataValue) -> Result<(), GgufError> {
        match value {
            MetadataValue::Uint8(v) => self.writer.write_all(&[*v])?,
            MetadataValue::Int8(v) => self.writer.write_all(&v.to_le_bytes())?,
            MetadataValue::Uint16(v) => self.writer.write_all(&v.to_le_bytes())?,
            MetadataValue::Int16(v) => self.writer.write_all(&v.to_le_bytes())?,
            MetadataValue::Uint32(v) => self.write_u32(*v)?,
            MetadataValue::Int32(v) => self.writer.write_all(&v.to_le_bytes())?,
            MetadataValue::Uint64(v) => self.write_u64(*v)?,
            MetadataValue::Int64(v) => self.writer.write_all(&v.to_le_bytes())?,
            MetadataValue::Float32(v) => self.writer.write_all(&v.to_le_bytes())?,
            MetadataValue::Float64(v) => self.writer.write_all(&v.to_le_bytes())?,
            MetadataValue::Bool(v) => self.writer.write_all(&[if *v { 1 } else { 0 }])?,
            MetadataValue::String(v) => self.write_string(v)?,
            MetadataValue::Array(_) => {
                return Err(GgufError::InvalidData("Nested arrays not supported".into()));
            }
        }
        Ok(())
    }

    fn write_tensor_infos(&mut self) -> Result<Vec<u64>, GgufError> {
        // Clone tensor info to avoid borrow issues
        let tensor_infos: Vec<_> = self
            .tensors
            .iter()
            .map(|t| (t.name.clone(), t.dims.clone(), t.dtype, t.data_size()))
            .collect();

        let mut offsets = Vec::with_capacity(tensor_infos.len());
        let mut current_offset = 0u64;
        let alignment = self.alignment as u64;

        for (name, dims, dtype, data_size) in tensor_infos {
            // Name
            self.write_string(&name)?;

            // Number of dimensions
            self.write_u32(dims.len() as u32)?;

            // Dimensions
            for dim in &dims {
                self.write_u64(*dim)?;
            }

            // Type
            self.write_u32(dtype as u32)?;

            // Offset (will be relative to data section start)
            self.write_u64(current_offset)?;

            offsets.push(current_offset);

            // Compute next offset with alignment
            let size = data_size as u64;
            current_offset += size;
            let remainder = current_offset % alignment;
            if remainder != 0 {
                current_offset += alignment - remainder;
            }
        }

        Ok(offsets)
    }

    fn write_tensor_data(&mut self, _offsets: &[u64]) -> Result<(), GgufError> {
        // Clone tensor data to avoid borrow issues
        let tensor_data: Vec<_> = self.tensors.iter().map(|t| t.data.clone()).collect();
        let alignment = self.alignment;

        for data in tensor_data {
            self.writer.write_all(&data)?;

            // Align to next tensor
            self.align_to(alignment)?;
        }

        Ok(())
    }

    fn write_string(&mut self, s: &str) -> Result<(), GgufError> {
        let bytes = s.as_bytes();
        self.write_u64(bytes.len() as u64)?;
        self.writer.write_all(bytes)?;
        Ok(())
    }

    fn write_u32(&mut self, v: u32) -> Result<(), GgufError> {
        self.writer.write_all(&v.to_le_bytes())?;
        Ok(())
    }

    fn write_u64(&mut self, v: u64) -> Result<(), GgufError> {
        self.writer.write_all(&v.to_le_bytes())?;
        Ok(())
    }

    fn align_to(&mut self, alignment: usize) -> Result<(), GgufError> {
        let pos = self.writer.stream_position()? as usize;
        let remainder = pos % alignment;
        if remainder != 0 {
            let padding = alignment - remainder;
            for _ in 0..padding {
                self.writer.write_all(&[0])?;
            }
        }
        Ok(())
    }
}

/// Builder for creating GGUF files
pub struct GgufBuilder {
    version: u32,
    alignment: usize,
    metadata: HashMap<String, MetadataValue>,
    tensors: Vec<TensorToWrite>,
}

impl Default for GgufBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl GgufBuilder {
    /// Create a new GGUF builder
    pub fn new() -> Self {
        Self {
            version: 3,
            alignment: GGUF_DEFAULT_ALIGNMENT,
            metadata: HashMap::new(),
            tensors: Vec::new(),
        }
    }

    /// Set GGUF version
    pub fn version(mut self, version: u32) -> Self {
        self.version = version;
        self
    }

    /// Set data alignment
    pub fn alignment(mut self, alignment: usize) -> Self {
        self.alignment = alignment;
        self
    }

    /// Add general architecture metadata
    pub fn architecture(mut self, arch: &str) -> Self {
        self.metadata.insert(
            "general.architecture".to_string(),
            MetadataValue::String(arch.to_string()),
        );
        self
    }

    /// Add model name
    pub fn name(mut self, name: &str) -> Self {
        self.metadata.insert(
            "general.name".to_string(),
            MetadataValue::String(name.to_string()),
        );
        self
    }

    /// Add metadata
    pub fn metadata(mut self, key: impl Into<String>, value: MetadataValue) -> Self {
        self.metadata.insert(key.into(), value);
        self
    }

    /// Add a tensor
    pub fn tensor(mut self, tensor: TensorToWrite) -> Self {
        self.tensors.push(tensor);
        self
    }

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
            // `split.no` is 0-indexed per the GGUF split convention (the first
            // shard file `-00001-of-` carries `split.no=0`), while the filename
            // number `no` is 1-indexed. Emit the 0-indexed value.
            writer.add_u16("split.no", i as u16);
            writer.add_u16("split.count", count as u16);
            // Written identically into every shard so each file is
            // self-describing (useful for external tooling that only sees
            // one shard in isolation), but only shard 1's copy is
            // authoritative: `GgufFile::open` reads `split.tensors.count`
            // solely from the canonical (shard-1) metadata.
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
}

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

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn test_gguf_writer_basic() {
        let mut buffer = Cursor::new(Vec::new());

        {
            let mut writer = GgufWriter::new(&mut buffer);
            writer.add_string("general.architecture", "llama");
            writer.add_u32("llama.block_count", 32);

            let tensor = TensorToWrite::new(
                "test.weight",
                vec![4, 4],
                GgmlType::F32,
                vec![0u8; 64], // 16 f32s = 64 bytes
            );
            writer.add_tensor(tensor);

            writer.write().unwrap();
        }

        let data = buffer.into_inner();
        assert!(!data.is_empty());

        // Check magic number
        let magic = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
        assert_eq!(magic, GGUF_MAGIC);

        // Check version
        let version = u32::from_le_bytes([data[4], data[5], data[6], data[7]]);
        assert_eq!(version, 3);
    }

    #[test]
    fn test_gguf_builder() {
        let builder = GgufBuilder::new()
            .version(3)
            .architecture("llama")
            .name("test-model")
            .metadata("test.key", MetadataValue::Uint32(42));

        assert!(builder.metadata.contains_key("general.architecture"));
        assert!(builder.metadata.contains_key("general.name"));
    }

    #[test]
    fn test_tensor_to_write() {
        let tensor = TensorToWrite::new(
            "layer.0.weight",
            vec![1024, 4096],
            GgmlType::Q4_0,
            vec![0u8; 1024 * 4096 / 2], // Q4_0 is 4 bits per element
        );

        assert_eq!(tensor.num_elements(), 1024 * 4096);
        assert_eq!(tensor.dims.len(), 2);
    }

    #[test]
    fn test_write_to_file_split_none_matches_write_to_file() {
        let dir = std::env::temp_dir().join(format!("gguf-split-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        let make_builder = || {
            GgufBuilder::new()
                .version(3)
                .architecture("llama")
                .tensor(TensorToWrite::new(
                    "a.weight",
                    vec![4],
                    GgmlType::F32,
                    vec![0u8; 16],
                ))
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
            .tensor(TensorToWrite::new(
                "a.weight",
                vec![4],
                GgmlType::F32,
                vec![1u8; 16],
            ))
            .tensor(TensorToWrite::new(
                "b.weight",
                vec![4],
                GgmlType::F32,
                vec![2u8; 16],
            ));

        let out = dir.join("model.gguf");
        builder.write_to_file_split(&out, Some(16)).unwrap();

        let shard1 = dir.join("model-00001-of-00002.gguf");
        let shard2 = dir.join("model-00002-of-00002.gguf");
        assert!(shard1.exists(), "shard 1 should exist");
        assert!(shard2.exists(), "shard 2 should exist");
        assert!(
            !out.exists(),
            "unsplit filename should not be written when split occurs"
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn test_write_to_file_split_oversized_tensor_gets_own_shard() {
        let dir = std::env::temp_dir().join(format!("gguf-split-test3-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        // The first tensor alone (32 bytes) already exceeds max_shard_bytes
        // (16), so binning must still place it in a shard by itself rather
        // than erroring or looping forever. The second (16-byte) tensor
        // fits under the limit and gets its own shard too.
        let builder = GgufBuilder::new()
            .version(3)
            .architecture("llama")
            .tensor(TensorToWrite::new(
                "big.weight",
                vec![8],
                GgmlType::F32,
                vec![7u8; 32],
            ))
            .tensor(TensorToWrite::new(
                "small.weight",
                vec![4],
                GgmlType::F32,
                vec![9u8; 16],
            ));

        let out = dir.join("model.gguf");
        builder.write_to_file_split(&out, Some(16)).unwrap();

        let shard1 = dir.join("model-00001-of-00002.gguf");
        let shard2 = dir.join("model-00002-of-00002.gguf");
        assert!(
            shard1.exists(),
            "oversized tensor should still get its own shard"
        );
        assert!(
            shard2.exists(),
            "remaining tensor should get the second shard"
        );
        assert!(
            !out.exists(),
            "unsplit filename should not be written when split occurs"
        );

        // Round-trip through GgufFile to confirm both tensors are intact.
        let gguf = super::super::GgufFile::open(&dir).unwrap();
        assert_eq!(gguf.data.tensors.len(), 2);
        assert_eq!(gguf.tensor_data("big.weight").unwrap(), &[7u8; 32][..]);
        assert_eq!(gguf.tensor_data("small.weight").unwrap(), &[9u8; 16][..]);

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn test_write_to_file_split_empty_tensor_list_writes_single_file() {
        let dir = std::env::temp_dir().join(format!("gguf-split-test4-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        let builder = GgufBuilder::new().version(3).architecture("llama");
        let out = dir.join("empty.gguf");
        builder.write_to_file_split(&out, Some(16)).unwrap();

        assert!(out.exists(), "should write a single non-split file");
        assert!(
            !dir.join("empty-00001-of-00001.gguf").exists(),
            "should not use a split filename suffix for a single shard"
        );

        let gguf = super::super::GgufFile::open(&out).unwrap();
        assert_eq!(gguf.data.tensors.len(), 0);
        assert_eq!(
            gguf.data.get_u16("split.count"),
            None,
            "no split metadata expected"
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn test_write_to_file_split_no_file_stem_errors() {
        // A >1-shard split forces the code past the single-shard branch
        // (which writes straight to `path` without needing a stem) and
        // into the guard that requires `path.file_stem()` to succeed. A
        // path like `.../model/..` has no file_name (and thus no stem) per
        // `std::path::Path` semantics, so this guard is reachable without
        // ever touching the filesystem (the error fires before any file is
        // created).
        let dir = std::env::temp_dir().join(format!("gguf-split-test5-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        let builder = GgufBuilder::new()
            .version(3)
            .architecture("llama")
            .tensor(TensorToWrite::new(
                "a.weight",
                vec![4],
                GgmlType::F32,
                vec![1u8; 16],
            ))
            .tensor(TensorToWrite::new(
                "b.weight",
                vec![4],
                GgmlType::F32,
                vec![2u8; 16],
            ));

        let out = dir.join("model").join("..");
        assert!(
            out.file_stem().is_none(),
            "test setup must produce a stem-less path"
        );

        let err = builder.write_to_file_split(&out, Some(16)).unwrap_err();
        assert!(matches!(err, GgufError::InvalidData(msg) if msg.contains("file stem")));

        std::fs::remove_dir_all(&dir).ok();
    }
}
