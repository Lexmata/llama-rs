//! GGUF model quantization API
//!
//! Provides functions to re-quantize GGUF models from one format to another.

use std::path::Path;

use bytemuck;
use half::f16;

use super::constants::GGUF_DEFAULT_ALIGNMENT;
use super::types::MetadataValue;
use super::{GgmlType, GgufBuilder, GgufError, GgufFile, TensorToWrite};
use crate::tensor::quant::{
    BlockQ2K, BlockQ3K, BlockQ4_0, BlockQ4_1, BlockQ4K, BlockQ5_0, BlockQ5_1, BlockQ5K, BlockQ6K,
    BlockQ8_0, BlockQ8_1, BlockQ8K,
};
use crate::tensor::quant::{
    dequantize_q2_k, dequantize_q3_k, dequantize_q4_0_blocks, dequantize_q4_1, dequantize_q4_k,
    dequantize_q5_0, dequantize_q5_1, dequantize_q5_k, dequantize_q6_k, dequantize_q8_0_blocks,
    dequantize_q8_1, dequantize_q8_k, quantize_q2_k, quantize_q3_k, quantize_q4_0, quantize_q4_1,
    quantize_q4_k, quantize_q5_0, quantize_q5_1, quantize_q5_k, quantize_q6_k, quantize_q8_0,
    quantize_q8_1,
};

/// Quantization options
#[derive(Debug, Clone)]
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

/// Progress callback for quantization
pub type QuantizeProgressFn = Box<dyn Fn(usize, usize, &str) + Send>;

/// Quantization statistics
#[derive(Debug, Clone, Default)]
pub struct QuantizeStats {
    pub tensors_total: usize,
    pub tensors_quantized: usize,
    pub tensors_skipped: usize,
    pub bytes_original: usize,
    pub bytes_quantized: usize,
}

/// Quantize a GGUF model file to a new format
pub fn quantize_model(
    input_path: impl AsRef<Path>,
    output_path: impl AsRef<Path>,
    options: &QuantizeOptions,
    progress: Option<QuantizeProgressFn>,
) -> Result<QuantizeStats, GgufError> {
    // `options.threads` existed as a public field with no reader: block
    // encoding was sequential, so nothing could honour it. Now that it is
    // parallel, installing the pool here makes the field mean what its name
    // has always promised. Zero is treated as unset rather than failing.
    // Resolve the `impl AsRef<Path>` arguments to concrete `&Path` before
    // crossing into the pool: `rayon::install` requires a `Send` closure, and
    // an opaque `impl AsRef` carries no such bound.
    let input_path = input_path.as_ref();
    let output_path = output_path.as_ref();
    crate::convert::run::with_thread_pool((options.threads > 0).then_some(options.threads), || {
        quantize_model_inner(input_path, output_path, options, progress)
    })
}

fn quantize_model_inner(
    input_path: &Path,
    output_path: &Path,
    options: &QuantizeOptions,
    progress: Option<QuantizeProgressFn>,
) -> Result<QuantizeStats, GgufError> {
    // 1. Open input GGUF file
    let gguf = GgufFile::open(input_path)?;
    let total_tensors = gguf.data.tensors.len();

    let alignment = gguf
        .data
        .metadata
        .get("general.alignment")
        .and_then(|v| match v {
            MetadataValue::Uint32(a) => Some(*a as usize),
            MetadataValue::Uint64(a) => Some(*a as usize),
            _ => None,
        })
        .unwrap_or(GGUF_DEFAULT_ALIGNMENT);

    // 2. Create GgufBuilder with same metadata
    let mut builder = GgufBuilder::new()
        .version(gguf.data.header.version)
        .alignment(alignment);

    for (key, value) in &gguf.data.metadata {
        builder = builder.metadata(key.clone(), value.clone());
    }

    let mut stats = QuantizeStats {
        tensors_total: total_tensors,
        tensors_quantized: 0,
        tensors_skipped: 0,
        bytes_original: 0,
        bytes_quantized: 0,
    };

    // 3. For each tensor: process and add to builder
    for (idx, tensor_info) in gguf.data.tensors.iter().enumerate() {
        if let Some(ref prog) = progress {
            prog(idx, total_tensors, &tensor_info.name);
        }

        let raw_data = gguf.tensor_data(&tensor_info.name).ok_or_else(|| {
            GgufError::InvalidData(format!("Missing tensor data: {}", tensor_info.name))
        })?;

        let n_elements = tensor_info.n_elements() as usize;
        stats.bytes_original += raw_data.len();

        let should_quantize = should_quantize_tensor(&tensor_info.name, options)
            && n_elements >= options.min_elements
            && options.target_type != tensor_info.dtype;

        let (output_data, output_dtype) = if should_quantize {
            let f32_data = dequantize_to_f32(raw_data, tensor_info.dtype, n_elements)?;
            let quantized = quantize_from_f32(&f32_data, options.target_type)?;
            stats.tensors_quantized += 1;
            stats.bytes_quantized += quantized.len();
            (quantized, options.target_type)
        } else {
            stats.tensors_skipped += 1;
            stats.bytes_quantized += raw_data.len();
            (raw_data.to_vec(), tensor_info.dtype)
        };

        let tensor = TensorToWrite::new(
            tensor_info.name.clone(),
            tensor_info.dims.clone(),
            output_dtype,
            output_data,
        );
        builder = builder.tensor(tensor);
    }

    // 4. Write output file(s)
    builder.write_to_file_split(output_path, options.max_shard_bytes)?;

    Ok(stats)
}

/// Check if a tensor should be quantized based on its name
fn should_quantize_tensor(name: &str, options: &QuantizeOptions) -> bool {
    if !options.weights_only {
        return true;
    }
    // Only quantize weight matrices, skip norms, embeddings, biases
    name.contains("weight")
        && !name.contains("norm")
        && !name.contains("embed")
        && !name.contains("bias")
}

/// Dequantize raw tensor data to F32
fn dequantize_to_f32(
    data: &[u8],
    dtype: GgmlType,
    n_elements: usize,
) -> Result<Vec<f32>, GgufError> {
    let mut output = vec![0.0f32; n_elements];

    match dtype {
        GgmlType::F32 => {
            if data.len() < n_elements * 4 {
                return Err(GgufError::InvalidData("F32 data too short".into()));
            }
            let f32_slice = bytemuck::cast_slice::<u8, f32>(data);
            output.copy_from_slice(&f32_slice[..n_elements]);
        }
        GgmlType::F16 => {
            if data.len() < n_elements * 2 {
                return Err(GgufError::InvalidData("F16 data too short".into()));
            }
            let f16_slice = bytemuck::cast_slice::<u8, f16>(data);
            for (i, &h) in f16_slice.iter().take(n_elements).enumerate() {
                output[i] = h.to_f32();
            }
        }
        GgmlType::BF16 => {
            if data.len() < n_elements * 2 {
                return Err(GgufError::InvalidData("BF16 data too short".into()));
            }
            for (o, c) in output
                .iter_mut()
                .zip(data.as_chunks::<2>().0.iter().take(n_elements))
            {
                let bits = u16::from_le_bytes([c[0], c[1]]);
                *o = half::bf16::from_bits(bits).to_f32();
            }
        }
        GgmlType::Q4_0 => {
            let blocks: &[BlockQ4_0] = bytemuck::cast_slice(data);
            if blocks.len() * 32 != n_elements {
                return Err(GgufError::InvalidData("Q4_0 block count mismatch".into()));
            }
            dequantize_q4_0_blocks(blocks, &mut output);
        }
        GgmlType::Q4_1 => {
            let blocks: &[BlockQ4_1] = bytemuck::cast_slice(data);
            if blocks.len() * 32 != n_elements {
                return Err(GgufError::InvalidData("Q4_1 block count mismatch".into()));
            }
            for (i, block) in blocks.iter().enumerate() {
                let out_slice: &mut [f32; 32] = (&mut output[i * 32..(i + 1) * 32])
                    .try_into()
                    .map_err(|_| GgufError::InvalidData("Slice conversion failed".into()))?;
                dequantize_q4_1(block, out_slice);
            }
        }
        GgmlType::Q5_0 => {
            let blocks: &[BlockQ5_0] = bytemuck::cast_slice(data);
            if blocks.len() * 32 != n_elements {
                return Err(GgufError::InvalidData("Q5_0 block count mismatch".into()));
            }
            for (i, block) in blocks.iter().enumerate() {
                let out_slice: &mut [f32; 32] = (&mut output[i * 32..(i + 1) * 32])
                    .try_into()
                    .map_err(|_| GgufError::InvalidData("Slice conversion failed".into()))?;
                dequantize_q5_0(block, out_slice);
            }
        }
        GgmlType::Q5_1 => {
            let blocks: &[BlockQ5_1] = bytemuck::cast_slice(data);
            if blocks.len() * 32 != n_elements {
                return Err(GgufError::InvalidData("Q5_1 block count mismatch".into()));
            }
            for (i, block) in blocks.iter().enumerate() {
                let out_slice: &mut [f32; 32] = (&mut output[i * 32..(i + 1) * 32])
                    .try_into()
                    .map_err(|_| GgufError::InvalidData("Slice conversion failed".into()))?;
                dequantize_q5_1(block, out_slice);
            }
        }
        GgmlType::Q8_0 => {
            let blocks: &[BlockQ8_0] = bytemuck::cast_slice(data);
            if blocks.len() * 32 != n_elements {
                return Err(GgufError::InvalidData("Q8_0 block count mismatch".into()));
            }
            dequantize_q8_0_blocks(blocks, &mut output);
        }
        GgmlType::Q8_1 => {
            let blocks: &[BlockQ8_1] = bytemuck::cast_slice(data);
            if blocks.len() * 32 != n_elements {
                return Err(GgufError::InvalidData("Q8_1 block count mismatch".into()));
            }
            for (i, block) in blocks.iter().enumerate() {
                let out_slice: &mut [f32; 32] = (&mut output[i * 32..(i + 1) * 32])
                    .try_into()
                    .map_err(|_| GgufError::InvalidData("Slice conversion failed".into()))?;
                dequantize_q8_1(block, out_slice);
            }
        }
        GgmlType::Q2K => {
            let blocks: &[BlockQ2K] = bytemuck::cast_slice(data);
            if blocks.len() * 256 != n_elements {
                return Err(GgufError::InvalidData("Q2K block count mismatch".into()));
            }
            for (i, block) in blocks.iter().enumerate() {
                let out_slice: &mut [f32; 256] =
                    (&mut output[i * 256..(i + 1) * 256])
                        .try_into()
                        .map_err(|_| GgufError::InvalidData("Slice conversion failed".into()))?;
                dequantize_q2_k(block, out_slice);
            }
        }
        GgmlType::Q3K => {
            let blocks: &[BlockQ3K] = bytemuck::cast_slice(data);
            if blocks.len() * 256 != n_elements {
                return Err(GgufError::InvalidData("Q3K block count mismatch".into()));
            }
            for (i, block) in blocks.iter().enumerate() {
                let out_slice: &mut [f32; 256] =
                    (&mut output[i * 256..(i + 1) * 256])
                        .try_into()
                        .map_err(|_| GgufError::InvalidData("Slice conversion failed".into()))?;
                dequantize_q3_k(block, out_slice);
            }
        }
        GgmlType::Q4K => {
            let blocks: &[BlockQ4K] = bytemuck::cast_slice(data);
            if blocks.len() * 256 != n_elements {
                return Err(GgufError::InvalidData("Q4K block count mismatch".into()));
            }
            for (i, block) in blocks.iter().enumerate() {
                let out_slice: &mut [f32; 256] =
                    (&mut output[i * 256..(i + 1) * 256])
                        .try_into()
                        .map_err(|_| GgufError::InvalidData("Slice conversion failed".into()))?;
                dequantize_q4_k(block, out_slice);
            }
        }
        GgmlType::Q5K => {
            let blocks: &[BlockQ5K] = bytemuck::cast_slice(data);
            if blocks.len() * 256 != n_elements {
                return Err(GgufError::InvalidData("Q5K block count mismatch".into()));
            }
            for (i, block) in blocks.iter().enumerate() {
                let out_slice: &mut [f32; 256] =
                    (&mut output[i * 256..(i + 1) * 256])
                        .try_into()
                        .map_err(|_| GgufError::InvalidData("Slice conversion failed".into()))?;
                dequantize_q5_k(block, out_slice);
            }
        }
        GgmlType::Q6K => {
            let blocks: &[BlockQ6K] = bytemuck::cast_slice(data);
            if blocks.len() * 256 != n_elements {
                return Err(GgufError::InvalidData("Q6K block count mismatch".into()));
            }
            for (i, block) in blocks.iter().enumerate() {
                let out_slice: &mut [f32; 256] =
                    (&mut output[i * 256..(i + 1) * 256])
                        .try_into()
                        .map_err(|_| GgufError::InvalidData("Slice conversion failed".into()))?;
                dequantize_q6_k(block, out_slice);
            }
        }
        GgmlType::Q8K => {
            let blocks: &[BlockQ8K] = bytemuck::cast_slice(data);
            if blocks.len() * 256 != n_elements {
                return Err(GgufError::InvalidData("Q8K block count mismatch".into()));
            }
            for (i, block) in blocks.iter().enumerate() {
                let out_slice: &mut [f32; 256] =
                    (&mut output[i * 256..(i + 1) * 256])
                        .try_into()
                        .map_err(|_| GgufError::InvalidData("Slice conversion failed".into()))?;
                dequantize_q8_k(block, out_slice);
            }
        }
        _ => {
            return Err(GgufError::InvalidData(format!(
                "Unsupported input type for dequantization: {:?}",
                dtype
            )));
        }
    }

    Ok(output)
}

/// Quantize F32 data to target format
/// `pub(crate)` so `crate::convert` can quantize a tensor it has already
/// dequantized from the source, without going through `quantize_model`
/// (which only accepts a whole GGUF file as input).
pub(crate) fn quantize_from_f32(data: &[f32], target: GgmlType) -> Result<Vec<u8>, GgufError> {
    let n_elements = data.len();
    let block_size = target.block_size();

    if !n_elements.is_multiple_of(block_size) {
        return Err(GgufError::InvalidData(format!(
            "Element count {} not divisible by block size {}",
            n_elements, block_size
        )));
    }

    let output = match target {
        GgmlType::F32 => {
            return Err(GgufError::InvalidData(
                "Target type F32 cannot be used for quantization".into(),
            ));
        }
        GgmlType::Q4_0 => quantize_blocks::<32, _, _>(data, BlockQ4_0::TYPE_SIZE, quantize_q4_0),
        GgmlType::Q4_1 => quantize_blocks::<32, _, _>(data, BlockQ4_1::TYPE_SIZE, quantize_q4_1),
        GgmlType::Q5_0 => quantize_blocks::<32, _, _>(data, BlockQ5_0::TYPE_SIZE, quantize_q5_0),
        GgmlType::Q5_1 => quantize_blocks::<32, _, _>(data, BlockQ5_1::TYPE_SIZE, quantize_q5_1),
        GgmlType::Q8_0 => quantize_blocks::<32, _, _>(data, BlockQ8_0::TYPE_SIZE, quantize_q8_0),
        GgmlType::Q8_1 => quantize_blocks::<32, _, _>(data, BlockQ8_1::TYPE_SIZE, quantize_q8_1),
        GgmlType::Q2K => quantize_blocks::<256, _, _>(data, BlockQ2K::TYPE_SIZE, quantize_q2_k),
        GgmlType::Q3K => quantize_blocks::<256, _, _>(data, BlockQ3K::TYPE_SIZE, quantize_q3_k),
        GgmlType::Q4K => quantize_blocks::<256, _, _>(data, BlockQ4K::TYPE_SIZE, quantize_q4_k),
        GgmlType::Q5K => quantize_blocks::<256, _, _>(data, BlockQ5K::TYPE_SIZE, quantize_q5_k),
        GgmlType::Q6K => quantize_blocks::<256, _, _>(data, BlockQ6K::TYPE_SIZE, quantize_q6_k),
        // MXFP4 is decode-only (missing: quantize_mxfp4 +
        // quantize_blocks wiring + streaming-requant support; done when a
        // roundtrip test passes). GGUF rewrite/requant of V4 routed
        // experts fails loudly here today.
        _ => {
            return Err(GgufError::InvalidData(format!(
                "Unsupported target quantization type: {:?}",
                target
            )));
        }
    };

    Ok(output)
}

/// Blocks per parallel work unit.
///
/// One rayon task per block would spend more time in the scheduler than in
/// the encoder -- a Q4_K block is 256 floats. Batching amortizes that while
/// staying small enough that a tensor of any realistic size still splits
/// across every core.
const QUANTIZE_BATCH_BLOCKS: usize = 512;

/// Encode `data` block by block, in parallel, preserving block order.
///
/// Every quantizer has the same shape -- `&[f32; N] -> Block` -- so the
/// eleven arms above were eleven copies of one loop. Collapsing them means
/// the parallelism, the capacity reservation, and the ordering guarantee are
/// written once rather than eleven times, which is also why they were
/// previously all sequential: nobody was going to parallelize the same loop
/// eleven times by hand.
///
/// Ordering is load-bearing: block `i` must land at byte `i * type_size` or
/// the tensor decodes as noise. Rayon's indexed `collect` preserves input
/// order regardless of completion order, so this is safe -- but it is the
/// reason this uses `collect` rather than any form of unordered reduction.
///
/// Which threads run it is the caller's business: rayon uses the ambient
/// pool, so a caller that needs a bounded thread count wraps the call in
/// `ThreadPool::install`.
fn quantize_blocks<const N: usize, B, F>(data: &[f32], type_size: usize, encode: F) -> Vec<u8>
where
    B: bytemuck::Pod,
    F: Fn(&[f32; N]) -> B + Sync + Send,
{
    use rayon::prelude::*;

    data.par_chunks(N * QUANTIZE_BATCH_BLOCKS)
        .map(|batch| {
            let (blocks, tail) = batch.as_chunks::<N>();
            // The caller checked `data.len() % N == 0`, and every batch is a
            // whole number of blocks, so the tail is always empty. Asserting
            // it rather than ignoring it: a silently dropped tail would
            // produce a short tensor whose byte count the caller then
            // rejects, several layers away from the cause.
            debug_assert!(tail.is_empty(), "batch was not a whole number of blocks");
            let mut out = Vec::with_capacity(blocks.len() * type_size);
            for block in blocks {
                out.extend_from_slice(bytemuck::bytes_of(&encode(block)));
            }
            out
        })
        .collect::<Vec<_>>()
        .concat()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Block order must survive parallelism.
    ///
    /// The encoders run on a rayon pool, so block `i` is produced by whichever
    /// worker gets there first -- but it must still land at byte
    /// `i * type_size`. If ordering slipped, the tensor would decode as noise,
    /// and no structural check downstream would notice: the byte count would
    /// be exactly right.
    ///
    /// Checked against a SEQUENTIAL reference rather than by comparing two
    /// thread counts against each other. Two pools running the same reordering
    /// bug agree with each other perfectly -- a self-comparison only catches
    /// NONDETERMINISTIC reordering, and a deterministic one (a reversed
    /// collect, a swapped index) walks straight through it. Verified: reversing
    /// the collect leaves a thread-count comparison green and turns this red.
    #[test]
    fn parallel_encoding_matches_a_sequential_reference() {
        // Size is load-bearing. `quantize_blocks` splits at
        // `N * QUANTIZE_BATCH_BLOCKS` -- 131072 floats for the 256-wide
        // K-quants -- and an input below that yields one chunk, so nothing
        // parallel happens and the comparison proves nothing.
        //
        // Deliberately not a ramp: a monotonic input makes many block
        // orderings look plausible. This varies fast enough that a swapped
        // pair of blocks changes the bytes.
        let data: Vec<f32> = (0..256 * 600)
            .map(|i| ((i * 7919) % 1000) as f32 / 250.0 - 2.0)
            .collect();

        for target in [GgmlType::Q4_0, GgmlType::Q8_0, GgmlType::Q4K, GgmlType::Q6K] {
            assert!(
                data.len() > target.block_size() * QUANTIZE_BATCH_BLOCKS,
                "{target:?}: input fits in one batch, so this test proves nothing"
            );

            // The reference: every block encoded in order, one at a time, by
            // the same per-block entry point the parallel path uses.
            let bs = target.block_size();
            let mut expected = Vec::with_capacity(data.len() / bs * target.type_size());
            for i in 0..data.len() / bs {
                let block = &data[i * bs..(i + 1) * bs];
                expected.extend_from_slice(&quantize_from_f32(block, target).unwrap());
            }

            for threads in [1usize, 8] {
                let got = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap()
                    .install(|| quantize_from_f32(&data, target).unwrap());
                assert_eq!(
                    got.len(),
                    expected.len(),
                    "{target:?} at {threads} threads: wrong byte count"
                );
                assert!(
                    got == expected,
                    "{target:?} at {threads} threads: block order or content \
                     differs from encoding the same blocks sequentially"
                );
            }
        }
    }

    /// More blocks than one batch, and a count that is not a batch multiple.
    ///
    /// `QUANTIZE_BATCH_BLOCKS` splits the input; a tensor whose block count
    /// straddles that boundary unevenly is where an off-by-one in the
    /// chunking would show up, and real tensors are not round numbers.
    #[test]
    fn a_ragged_final_batch_is_encoded_too() {
        let blocks = QUANTIZE_BATCH_BLOCKS + 3;
        let data: Vec<f32> = (0..32 * blocks).map(|i| (i % 17) as f32 - 8.0).collect();
        let out = quantize_from_f32(&data, GgmlType::Q8_0).unwrap();
        assert_eq!(out.len(), blocks * BlockQ8_0::TYPE_SIZE);
        // The trailing blocks must be real output, not zero padding.
        let tail = &out[(blocks - 3) * BlockQ8_0::TYPE_SIZE..];
        assert!(
            tail.iter().any(|b| *b != 0),
            "the final partial batch was never encoded"
        );
    }

    #[test]
    fn test_quantize_model_splits_when_max_shard_bytes_set() {
        use crate::gguf::writer::{GgufBuilder, TensorToWrite};

        let dir = std::env::temp_dir().join(format!("quantize-split-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        let input = dir.join("in.gguf");
        // Use larger tensors (4096 elements = 16KB each in F32).
        // After Q4_0 quantization, each becomes ~2.3KB (within max_shard_bytes=1024 limits forcing split).
        GgufBuilder::new()
            .version(3)
            .architecture("llama")
            .tensor(TensorToWrite::new(
                "layer.weight",
                vec![4096],
                GgmlType::F32,
                vec![0u8; 16384],
            ))
            .tensor(TensorToWrite::new(
                "layer2.weight",
                vec![4096],
                GgmlType::F32,
                vec![0u8; 16384],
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

    /// Encode -> serialized block bytes -> decode, which is the path the
    /// offline converter actually takes.
    ///
    /// The unit tests in `tensor::quant::dequant` pair each encoder with its
    /// sibling decoder in memory; nothing exercised the byte form, so a
    /// `TYPE_SIZE` or struct-repr drift on `BlockQ4K`/`BlockQ5K`/`BlockQ6K`
    /// would be invisible there and corrupt every written file here.
    #[test]
    fn k_quant_tensors_round_trip_through_the_serialized_byte_form() {
        // 512 elements = two 256-element super-blocks, at realistic weight
        // magnitudes rather than a ramp.
        let data: Vec<f32> = (0..512)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) * 4e-4)
            .collect();
        let rms: f32 = (data.iter().map(|v| v * v).sum::<f32>() / data.len() as f32).sqrt();

        for (ty, bound) in [
            (GgmlType::Q4K, 0.12f32),
            (GgmlType::Q5K, 0.07),
            (GgmlType::Q6K, 0.04),
        ] {
            let bytes = quantize_from_f32(&data, ty)
                .unwrap_or_else(|e| panic!("{ty:?} quantize failed: {e}"));
            assert_eq!(
                bytes.len(),
                (data.len() / ty.block_size()) * ty.type_size(),
                "{ty:?} produced the wrong number of bytes for its block count"
            );

            let back = dequantize_to_f32(&bytes, ty, data.len())
                .unwrap_or_else(|e| panic!("{ty:?} dequantize failed: {e}"));
            let mse: f32 = data
                .iter()
                .zip(&back)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f32>()
                / data.len() as f32;
            let rel = mse.sqrt() / rms;
            assert!(
                rel < bound,
                "{ty:?} byte-form round trip: relative RMSE {rel:.4} exceeds {bound}"
            );
        }
    }
}
