//! Weight storage for GPU acceleration
//!
//! Supports two storage modes:
//! - **F32 (dequantized)**: Small weights (norms, biases) stored as f32
//! - **Quantized**: Large weight matrices kept in their compressed format
//!   and dequantized on-the-fly during matmul via CUDA kernels
//!
//! The quantized path uses ~5-8× less VRAM than f32, enabling larger models
//! on memory-constrained GPUs.
//!
//! An opt-in third mode, **bf16-resident** ([`GpuWeightStore::set_keep_bf16`]),
//! keeps 2-D BF16 matmul weights as raw bf16 on the device (half the f32
//! footprint) for the `matvec_bf16` kernels. It is off by default, so every
//! existing model keeps its f32/quantized layout.

use cudarc::driver::{CudaSlice, CudaStream};
use std::collections::HashMap;
use std::sync::Arc;

use crate::backend::{BackendError, BackendResult};
use crate::tensor::{DType, Tensor};

/// Storage for weights on GPU (both f32 and quantized)
pub struct GpuWeightStore {
    stream: Arc<CudaStream>,
    /// F32 weights stored by GGUF tensor name (norms, biases, small tensors)
    weights: HashMap<String, GpuWeight>,
    /// Quantized weights stored by GGUF tensor name (large weight matrices)
    quantized_weights: HashMap<String, QuantizedGpuWeight>,
    /// bf16-resident weights (large 2-D BF16 matrices, only with `keep_bf16`)
    bf16_weights: HashMap<String, Bf16GpuWeight>,
    /// Route 2-D BF16 matmul weights to [`Self::upload_bf16`] instead of
    /// widening them to f32. Off by default.
    keep_bf16: bool,
    /// Total bytes allocated on GPU
    total_bytes: usize,
}

/// A bf16 weight matrix kept in bf16 on the GPU.
pub struct Bf16GpuWeight {
    /// Raw bf16 bits in the tensor's own byte order: for an internal `[in,
    /// out]` linear weight these are the HF `[out, in]` row-major values, so
    /// output row `o` is the `in` contiguous values at `o * in`.
    pub data: CudaSlice<u16>,
    /// Internal tensor shape (`[in, out]` for a linear weight)
    pub shape: Vec<usize>,
    /// Number of elements
    pub numel: usize,
}

/// A single f32 weight stored on GPU
pub struct GpuWeight {
    /// GPU memory containing dequantized F32 weights
    pub data: CudaSlice<f32>,
    /// Shape of the weight
    pub shape: Vec<usize>,
    /// Number of elements
    pub numel: usize,
}

/// A quantized weight stored on GPU in its compressed format
pub struct QuantizedGpuWeight {
    /// Raw quantized bytes on GPU, transposed to kernel-expected layout:
    /// `[num_blocks_per_col, n_cols, block_bytes]`
    pub data: CudaSlice<u8>,
    /// Original tensor shape (e.g. [k, n] for a weight matrix)
    pub shape: Vec<usize>,
    /// Quantization type
    pub dtype: DType,
    /// Number of logical elements
    pub numel: usize,
}

impl GpuWeightStore {
    /// Create a new empty weight store
    pub fn new(stream: Arc<CudaStream>) -> Self {
        Self {
            stream,
            weights: HashMap::new(),
            quantized_weights: HashMap::new(),
            bf16_weights: HashMap::new(),
            keep_bf16: false,
            total_bytes: 0,
        }
    }

    /// Keep 2-D BF16 matmul weights bf16-resident (via [`Self::upload_bf16`])
    /// instead of widening them to f32. Norms, biases and other tensors
    /// uploaded with [`Self::upload`] stay f32 either way. Affects only
    /// uploads made after the call.
    pub fn set_keep_bf16(&mut self, on: bool) {
        self.keep_bf16 = on;
    }

    /// Whether 2-D BF16 matmul weights are kept bf16-resident.
    pub fn keep_bf16(&self) -> bool {
        self.keep_bf16
    }

    /// Upload a 2-D BF16 tensor to the GPU as raw bf16 bits, without
    /// widening. The bytes go up in the tensor's own order (see
    /// [`Bf16GpuWeight::data`]).
    pub fn upload_bf16(&mut self, name: &str, tensor: &Tensor) -> BackendResult<()> {
        if tensor.dtype() != DType::BF16 || tensor.shape().len() != 2 {
            return Err(BackendError::OperationFailed(format!(
                "upload_bf16 needs a 2-D BF16 tensor, {} is {:?} {:?}",
                name,
                tensor.dtype(),
                tensor.shape()
            )));
        }
        let numel = tensor.numel();
        let bytes = tensor.data();
        if bytes.len() < numel * 2 {
            return Err(BackendError::OperationFailed(format!(
                "upload_bf16: {} has {} bytes, expected {}",
                name,
                bytes.len(),
                numel * 2
            )));
        }
        let bits: Vec<u16> = bytes[..numel * 2]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .collect();
        let data = self
            .stream
            .clone_htod(&bits)
            .map_err(|e| BackendError::AllocationFailed(format!("{}", e)))?;

        self.remove(name);
        self.total_bytes += numel * 2;
        self.bf16_weights.insert(
            name.to_string(),
            Bf16GpuWeight {
                data,
                shape: tensor.shape().to_vec(),
                numel,
            },
        );
        Ok(())
    }

    /// Get a bf16-resident weight by name
    pub fn get_bf16(&self, name: &str) -> Option<&Bf16GpuWeight> {
        self.bf16_weights.get(name)
    }

    /// Upload a tensor to GPU as f32 (dequantizing if needed).
    /// Used for small weights like norms and biases.
    pub fn upload(&mut self, name: &str, tensor: &Tensor) -> BackendResult<()> {
        let numel = tensor.numel();
        let shape = tensor.shape().to_vec();

        let key = name.to_string();

        let f32_data: Vec<f32> = if tensor.dtype() == DType::F32 {
            tensor.as_f32()?.to_vec()
        } else {
            let mut dequant = Tensor::zeros(vec![numel], DType::F32);
            crate::backend::cpu::ops::dequantize(tensor, &mut dequant)?;
            dequant.as_f32()?.to_vec()
        };

        let gpu_data = self
            .stream
            .clone_htod(&f32_data)
            .map_err(|e| BackendError::AllocationFailed(format!("{}", e)))?;

        self.total_bytes += numel * 4;
        self.weights.insert(
            key,
            GpuWeight {
                data: gpu_data,
                shape,
                numel,
            },
        );

        Ok(())
    }

    /// Upload a quantized tensor to GPU in its compressed format.
    ///
    /// The block data is transposed from GGUF layout `[n_cols, blocks_per_col, block_bytes]`
    /// to the kernel-expected layout `[blocks_per_col, n_cols, block_bytes]` for coalesced
    /// memory access in the matmul kernels.
    pub fn upload_quantized(&mut self, name: &str, tensor: &Tensor) -> BackendResult<()> {
        let (transposed, shape, dtype, numel) = transpose_quantized_bytes(name, tensor)?;

        let gpu_data = self
            .stream
            .clone_htod(&transposed)
            .map_err(|e| BackendError::AllocationFailed(format!("{}", e)))?;

        self.insert_quantized_slice(name, gpu_data, shape, dtype, numel);
        Ok(())
    }

    /// Insert an already-uploaded quantized `CudaSlice<u8>` under `name`,
    /// updating VRAM accounting. Used by both [`Self::upload_quantized`]
    /// (synchronous `clone_htod` on this store's stream) and the async
    /// staging-ring path (`upload_expert_weight_via_ring`), which uploads
    /// via a dedicated copy stream and hands back the resulting device
    /// buffer here.
    pub fn insert_quantized_slice(
        &mut self,
        name: &str,
        data: CudaSlice<u8>,
        shape: Vec<usize>,
        dtype: DType,
        numel: usize,
    ) {
        self.total_bytes += data.len();
        self.quantized_weights.insert(
            name.to_string(),
            QuantizedGpuWeight {
                data,
                shape,
                dtype,
                numel,
            },
        );
    }

    /// Get an f32 weight by name
    pub fn get(&self, name: &str) -> Option<&GpuWeight> {
        self.weights.get(name)
    }

    /// Get a quantized weight by name
    pub fn get_quantized(&self, name: &str) -> Option<&QuantizedGpuWeight> {
        self.quantized_weights.get(name)
    }

    /// Check if a weight exists (f32, quantized or bf16)
    pub fn contains(&self, name: &str) -> bool {
        self.weights.contains_key(name)
            || self.quantized_weights.contains_key(name)
            || self.bf16_weights.contains_key(name)
    }

    /// The dtype the store actually holds `name` at, or `None` if the name is
    /// not resident.
    ///
    /// This is the *stored* dtype, not the source tensor's: an f32 entry is
    /// [`DType::F32`] even when it was uploaded from a quantized tensor after
    /// a host-side dequantize (the IQ/TQ families and any dtype without a
    /// device matmul kernel take that fallback), while a quantized entry
    /// reports its real block dtype. It is what lets a test distinguish a
    /// genuinely quantized device store from one that silently dequantized to
    /// f32 and exercised only the dense kernels -- a distinction
    /// [`Self::contains`] cannot make.
    pub fn weight_dtype(&self, name: &str) -> Option<DType> {
        if self.weights.contains_key(name) {
            return Some(DType::F32);
        }
        if self.bf16_weights.contains_key(name) {
            return Some(DType::BF16);
        }
        self.quantized_weights.get(name).map(|w| w.dtype)
    }

    /// Remove a previously-uploaded weight (f32 or quantized) and decrement
    /// the VRAM accounting. Used by `GpuExpertUploader::free` to reclaim a
    /// streamed expert's scratch slots on VRAM cache eviction. No-op if the
    /// name isn't present.
    pub fn remove(&mut self, name: &str) {
        if let Some(w) = self.weights.remove(name) {
            self.total_bytes = self.total_bytes.saturating_sub(w.numel * 4);
        } else if let Some(w) = self.quantized_weights.remove(name) {
            self.total_bytes = self.total_bytes.saturating_sub(w.data.len());
        } else if let Some(w) = self.bf16_weights.remove(name) {
            self.total_bytes = self.total_bytes.saturating_sub(w.numel * 2);
        }
    }

    /// Get total VRAM usage in bytes
    pub fn vram_usage(&self) -> usize {
        self.total_bytes
    }

    /// Get the stream this store uploads through
    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }

    /// Get number of weights stored (f32, quantized and bf16)
    pub fn len(&self) -> usize {
        self.weights.len() + self.quantized_weights.len() + self.bf16_weights.len()
    }

    /// Check if empty
    pub fn is_empty(&self) -> bool {
        self.weights.is_empty() && self.quantized_weights.is_empty() && self.bf16_weights.is_empty()
    }
}

/// Supported quantized types that have GPU matmul kernels.
///
/// MXFP4 rides the quantized path via `vec_mat_qmxfp4` (E2M1 decode +
/// dot in one kernel, matching the CPU `dequantize_mxfp4` codebook
/// bit-for-bit); the IQ/TQ families still take the host-dequantize +
/// F32 upload fallback in `upload_weight`.
fn has_quantized_kernel(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::Q4K | DType::Q6K | DType::Q5K | DType::Q4_0 | DType::Q8_0 | DType::MXFP4
    )
}

/// Whether `tensor` takes the quantized upload path in [`upload_weight`]
/// (2D + a quantization type with a GPU matmul kernel). Exposed so the async
/// staging-ring path (`upload_expert_weight_via_ring`) can decide, without
/// duplicating `upload_weight`'s branch, whether a tensor is eligible for the
/// ring (only the quantized `CudaSlice<u8>` path is ring-eligible; f32
/// experts always take the synchronous fallback).
fn is_quantized_kernel_eligible(tensor: &Tensor) -> bool {
    let dtype = tensor.dtype();
    tensor.shape().len() >= 2 && dtype.is_quantized() && has_quantized_kernel(dtype)
}

/// Re-lay out a quantized tensor's raw GGUF bytes into the kernel-expected
/// `[blocks_per_col, n_cols, block_bytes]` layout. Shared by
/// [`GpuWeightStore::upload_quantized`] (synchronous `clone_htod`) and
/// `upload_expert_weight_via_ring` (async staging-ring `clone_htod` on the
/// copy stream) — both need the identical transposed byte buffer, just
/// copied to the device via a different stream.
///
/// Returns `(transposed_bytes, shape, dtype, numel)`.
pub(crate) fn transpose_quantized_bytes(
    name: &str,
    tensor: &Tensor,
) -> BackendResult<(Vec<u8>, Vec<usize>, DType, usize)> {
    let dtype = tensor.dtype();
    let shape = tensor.shape().to_vec();
    let numel = tensor.numel();

    if !dtype.is_quantized() {
        return Err(BackendError::OperationFailed(format!(
            "upload_quantized called on non-quantized tensor {} ({:?})",
            name, dtype
        )));
    }

    let raw_bytes = tensor.data();
    let block_size = dtype.block_size();
    let block_bytes = dtype.block_bytes();

    // For a 2D weight tensor with shape [k, n] (GGUF: first dim varies fastest):
    // - k = shape[0] (input dimension, innermost)
    // - n = shape[1] (output dimension, outermost)
    // - Each column has k/block_size blocks
    // GGUF stores: all blocks for col 0, then col 1, etc.
    // Kernel expects: block[row_block][col] i.e. all cols for row_block 0, etc.
    let k = shape[0];
    let n = if shape.len() >= 2 { shape[1] } else { 1 };
    let blocks_per_col = k / block_size;

    let total_blocks = blocks_per_col * n;
    let total_raw_bytes = total_blocks * block_bytes;

    if raw_bytes.len() < total_raw_bytes {
        return Err(BackendError::OperationFailed(format!(
            "Tensor {} has {} bytes but expected {} ({} blocks × {} bytes)",
            name,
            raw_bytes.len(),
            total_raw_bytes,
            total_blocks,
            block_bytes
        )));
    }

    // Transpose blocks from [n, blocks_per_col, block_bytes]
    // to [blocks_per_col, n, block_bytes]
    let mut transposed = vec![0u8; total_raw_bytes];
    for col in 0..n {
        for j in 0..blocks_per_col {
            let src_offset = (col * blocks_per_col + j) * block_bytes;
            let dst_offset = (j * n + col) * block_bytes;
            transposed[dst_offset..dst_offset + block_bytes]
                .copy_from_slice(&raw_bytes[src_offset..src_offset + block_bytes]);
        }
    }

    Ok((transposed, shape, dtype, numel))
}

/// Upload a single expert weight via the async staging ring when eligible;
/// otherwise fall back to the synchronous `upload_weight` path (spec §3:
/// the ring is an optimization, never a correctness requirement).
///
/// Ring-eligible: a 2D quantized tensor with a GPU matmul kernel (the common
/// case for real GGUF MoE experts) whose transposed byte size fits in one
/// ring slot. Everything else (f32 experts, unsupported quant types,
/// oversized tensors) uploads synchronously via `store`'s own stream, the
/// same path a non-ring upload takes.
pub fn upload_expert_weight_via_ring(
    store: &mut GpuWeightStore,
    ring: &mut super::vram_uploader::StagingRing,
    name: &str,
    tensor: &Tensor,
) -> BackendResult<()> {
    if !is_quantized_kernel_eligible(tensor) {
        return upload_weight(store, name, tensor);
    }

    let (transposed, shape, dtype, numel) = transpose_quantized_bytes(name, tensor)?;

    if transposed.len() > ring.slot_bytes() {
        // Oversized for the ring's fixed-size slots: synchronous fallback,
        // correctness preserved.
        return store.upload_quantized(name, tensor);
    }

    let gpu_data = ring
        .upload_bytes(&transposed)
        .map_err(BackendError::AllocationFailed)?;

    store.insert_quantized_slice(name, gpu_data, shape, dtype, numel);
    Ok(())
}

/// Upload a weight tensor to GPU, choosing quantized, bf16 or f32 path automatically.
///
/// Large 2D weight matrices with supported quantization are kept compressed;
/// 2-D BF16 matrices stay bf16 when the store has `keep_bf16` on; everything
/// else (norms, biases, unsupported quant types) is dequantized to f32.
fn upload_weight(store: &mut GpuWeightStore, name: &str, tensor: &Tensor) -> BackendResult<()> {
    if is_quantized_kernel_eligible(tensor) {
        store.upload_quantized(name, tensor)
    } else if store.keep_bf16 && tensor.dtype() == DType::BF16 && tensor.shape().len() == 2 {
        store.upload_bf16(name, tensor)
    } else {
        store.upload(name, tensor)
    }
}

/// Upload ALL model weights to GPU for full GPU inference.
///
/// Permanently uploads:
/// - Attention layer weights (Q/K/V/O projections + biases)
/// - DeltaNet layer weights (QKV, gate, ssm_ba, ssm_out, conv1d, ssm_a, dt_bias, ssm_norm)
/// - MoE router weights + shared expert weights
/// - All normalization weights, embeddings, output projection
///
/// MoE expert weights (512 per layer) are NOT pre-uploaded — they are streamed
/// on-the-fly (only the 10 active experts per token per layer) via
/// `upload_expert_weight`.
/// Upload one transformer block's weights (norms, MLA projections, DSA
/// indexer, dense FFN or shared experts, and RESIDENT routed experts) into
/// `store`. Streamed routed experts (`ExpertBank::Streamed`) stay host-side:
/// the fused forward fetches them per token through the VRAM expert cache.
/// Shared by [`upload_deepseek_weights`] (every block of a full model) and
/// [`upload_deepseek_layer_weights`] (a pipeline shard's layer range).
fn upload_deepseek_block(
    store: &mut GpuWeightStore,
    layer: &crate::model::deepseek::DeepSeekLayer,
) -> BackendResult<()> {
    let mut up = |t: &Tensor| -> BackendResult<()> {
        match t.name() {
            Some(name) => {
                let name = name.to_string();
                upload_weight(store, &name, t)
            }
            None => Ok(()), // unnamed tensors stay CPU-side
        }
    };
    let up_linear = |store_up: &mut dyn FnMut(&Tensor) -> BackendResult<()>,
                     l: &crate::model::layers::Linear|
     -> BackendResult<()> { store_up(&l.weight) };

    // Norm weights (F32, small) — needed by the fused GPU forward.
    up(&layer.input_layernorm.weight)?;
    up(&layer.post_attention_layernorm.weight)?;
    let mla = &layer.mla;
    up(&mla.kv_a_norm.weight)?;
    if let Some(ref qn) = mla.q_a_norm {
        up(&qn.weight)?;
    }
    if let Some(ref q) = mla.q_proj {
        up_linear(&mut up, q)?;
    }
    if let Some(ref qa) = mla.q_a_proj {
        up_linear(&mut up, qa)?;
    }
    if let Some(ref qb) = mla.q_b_proj {
        up_linear(&mut up, qb)?;
    }
    up_linear(&mut up, &mla.kv_a_proj_with_mqa)?;
    up_linear(&mut up, &mla.kv_b_proj)?;
    up_linear(&mut up, &mla.o_proj)?;

    // DSA lightning indexer (GLM-5.2 only; `None` on every plain
    // DeepSeek/Kimi layer, so this block is inert there). The fused
    // forward resolves these by GGUF name, exactly like the MLA weights.
    if let Some(dsa) = &layer.dsa {
        up_linear(&mut up, &dsa.attn_q_b)?;
        up_linear(&mut up, &dsa.attn_k)?;
        up(&dsa.k_norm.weight)?;
        // The bias is what makes `norm_gpu` pick the LayerNorm kernel
        // rather than RMSNorm for `k_norm` — the indexer's key norm is a
        // true LayerNorm (mean/var + scale/shift).
        up(&dsa.k_norm.bias)?;
        up_linear(&mut up, &dsa.proj)?;
    }

    match &layer.ffn {
        crate::model::deepseek::DeepSeekFfn::Dense(ffn) => {
            up_linear(&mut up, &ffn.w_gate)?;
            up_linear(&mut up, &ffn.w_up)?;
            up_linear(&mut up, &ffn.w_down)?;
        }
        crate::model::deepseek::DeepSeekFfn::Moe(moe) => {
            // Streaming (spec §3): routed experts are streamed into the
            // VRAM expert cache on demand during the forward pass, NOT
            // pre-uploaded here. A `Streamed` bank returns `None`; skip
            // its pre-upload. A `Resident` bank (streaming off) keeps the
            // existing eager pre-upload — unchanged.
            if let Some(routed) = moe.routed_experts.as_resident() {
                for e in routed {
                    up(&e.gate_proj)?;
                    up(&e.up_proj)?;
                    up(&e.down_proj)?;
                }
            }
            // Shared experts are part of the dense core — always resident
            // (they run on every token; streaming buys nothing there).
            for e in &moe.shared_experts {
                up(&e.gate_proj)?;
                up(&e.up_proj)?;
                up(&e.down_proj)?;
            }
        }
    }

    Ok(())
}

/// GPU weight store for a pipeline shard's layer range: `layers` only, no
/// embedding, output head or MTP head (the shard has none). See
/// [`upload_deepseek_weights`] for the full-model form.
pub fn upload_deepseek_layer_weights(
    stream: Arc<CudaStream>,
    layers: &[crate::model::deepseek::DeepSeekLayer],
) -> BackendResult<GpuWeightStore> {
    let mut store = GpuWeightStore::new(stream);
    for layer in layers {
        upload_deepseek_block(&mut store, layer)?;
    }
    Ok(store)
}

/// Upload one V4 transformer block's matmul weights: norms, MLA Q/KV/O
/// projections, compressor + indexer projections, and the MoE experts.
///
/// Only `Linear` weights upload: the grouped-`output_a` tensor, `ape`
/// biases, sinks, rope tables, hash-routing table, router (host
/// `as_f32` matmul), and every hyper-connection projection run on the
/// host through plain F32 slices, so uploading them would be pure wasted
/// VRAM. Streamed routed experts stay host-side like the V2/V3 path
/// (a `Streamed` bank returns `None`); resident MXFP4 experts upload
/// quantized through the `vec_mat_qmxfp4` kernel.
fn upload_deepseek_v4_block(
    store: &mut GpuWeightStore,
    layer: &crate::model::deepseek_v4::DeepSeekV4Layer,
) -> BackendResult<()> {
    let mut up = |t: &Tensor| -> BackendResult<()> {
        match t.name() {
            Some(name) => {
                let name = name.to_string();
                upload_weight(store, &name, t)
            }
            None => Ok(()), // unnamed tensors stay CPU-side
        }
    };
    let up_linear = |store_up: &mut dyn FnMut(&Tensor) -> BackendResult<()>,
                     l: &crate::model::layers::Linear|
     -> BackendResult<()> { store_up(&l.weight) };

    up(&layer.attn_norm.weight)?;
    up(&layer.ffn_norm.weight)?;
    let mla = &layer.mla;
    up(&mla.q_a_norm.weight)?;
    up_linear(&mut up, &mla.q_a_proj)?;
    up_linear(&mut up, &mla.q_b_proj)?;
    up(&mla.kv_norm.weight)?;
    up_linear(&mut up, &mla.kv_proj)?;
    up_linear(&mut up, &mla.output_b)?;
    if let Some(ref comp) = mla.compressor {
        up_linear(&mut up, &comp.wkv)?;
        up_linear(&mut up, &comp.wgate)?;
        up(&comp.norm.weight)?;
    }
    if let Some(ref idxr) = mla.indexer {
        up_linear(&mut up, &idxr.wq_b)?;
        up_linear(&mut up, &idxr.weights_proj)?;
        up_linear(&mut up, &idxr.compressor.wkv)?;
        up_linear(&mut up, &idxr.compressor.wgate)?;
        up(&idxr.compressor.norm.weight)?;
    }
    let moe = &layer.ffn;
    if let Some(routed) = moe.routed_experts.as_resident() {
        for e in routed {
            up(&e.gate_proj)?;
            up(&e.up_proj)?;
            up(&e.down_proj)?;
        }
    }
    for e in &moe.shared_experts {
        up(&e.gate_proj)?;
        up(&e.up_proj)?;
        up(&e.down_proj)?;
    }
    Ok(())
}

/// Upload every matmul weight of a DeepSeek-V4 model to the GPU store.
/// Same contract as [`upload_deepseek_weights`]: the model stays
/// CPU-orchestrated; named-dispatch `vec_mat`/`vec_mat_q` find these by
/// tensor name, so matmul FLOPs run on GPU with activation-sized
/// transfers. No MTP block exists on V4 (the draft model ships
/// separately); embedding and HC weights stay host-side (nothing on the
/// device consumes them).
pub fn upload_deepseek_v4_weights(
    stream: Arc<CudaStream>,
    model: &crate::model::deepseek_v4::DeepSeekV4Model,
) -> BackendResult<GpuWeightStore> {
    let mut store = GpuWeightStore::new(stream);
    for layer in model.layers() {
        upload_deepseek_v4_block(&mut store, layer)?;
    }
    let mut up = |t: &Tensor| -> BackendResult<()> {
        match t.name() {
            Some(name) => {
                let name = name.to_string();
                upload_weight(&mut store, &name, t)
            }
            None => Ok(()), // unnamed tensors stay CPU-side
        }
    };
    let up_linear = |store_up: &mut dyn FnMut(&Tensor) -> BackendResult<()>,
                     l: &crate::model::layers::Linear|
     -> BackendResult<()> { store_up(&l.weight) };
    up_linear(&mut up, model.lm_head())?;
    up(&model.output_norm().weight)?;
    Ok(store)
}

/// Upload a DeepSeek-V4.1 model's matmul weights to the GPU store for the
/// dispatched fused engine (CAI-65). The model stays CPU-orchestrated; the
/// forward runs on a [`CudaBackend`](crate::backend::cuda::CudaBackend) that
/// finds these by tensor name at `vec_mat`/`vec_mat_q` time, so the matmul
/// FLOPs — the bulk of the work, and the routed-expert matmuls that
/// otherwise hit the CPU fallback — run on the GPU with only
/// activation-sized transfers.
///
/// Weights are keyed by each tensor's own `name()` (the same name
/// `Linear::forward` presents to the backend), so an unnamed tensor simply
/// stays host-side rather than being mis-keyed. Resident routed experts are
/// uploaded per-expert under the `ffn_{gate,up,down}_exps.{e}.weight` names
/// the split path assigns; streamed layers hold no fused tensors and are
/// skipped (they resolve through the expert bank).
pub fn upload_deepseek_v41_weights(
    stream: Arc<CudaStream>,
    model: &crate::model::deepseek_v41::DeepSeekV41Model,
) -> BackendResult<GpuWeightStore> {
    let mut store = GpuWeightStore::new(stream);
    let mut up = |t: &Tensor| -> BackendResult<()> {
        match t.name() {
            Some(name) => {
                let name = name.to_string();
                upload_weight(&mut store, &name, t)
            }
            None => Ok(()), // unnamed tensors stay CPU-side
        }
    };

    up(&model.token_embd)?;
    up(&model.output_weight.weight)?;
    up(&model.output_norm.weight)?;

    for layer in &model.layers {
        // Attention projections.
        up(&layer.attn_q_a)?;
        up(&layer.attn_q_b)?;
        up(&layer.attn_kv)?;
        up(&layer.attn_output_a)?;
        up(&layer.attn_output_b)?;
        // MoE router + shared expert.
        up(&layer.ffn_gate_inp)?;
        up(&layer.ffn_gate_shexp)?;
        up(&layer.ffn_up_shexp)?;
        up(&layer.ffn_down_shexp)?;
        // NOTE: routed experts are NOT pre-uploaded here. The resident path
        // splits the fused `[hidden, inter, n_exp]` tensors per token into
        // per-expert weights named `...ffn_{gate,up,down}_exps.{e}.weight`
        // (see `v41_split_experts`); the fused tensor's own name never
        // reaches a matmul, so uploading it would only waste VRAM. Resident
        // expert matmuls stay on the CPU fallback until a per-expert
        // resident upload (or the streamed VRAM expert cache) is wired —
        // the next residency slice. Dense projections, the router, the
        // shared expert, and the head are the immediate GPU-resident win.
    }
    Ok(store)
}

/// Upload a weight the `qwen4exp` forward will dispatch by tensor name. An
/// unnamed matmul weight is a bug — its `vec_mat`/`vec_mat_q` lookup would fall
/// through to the CPU forever — so this fails the upload rather than skipping
/// it quietly. Named tensors land in the store under their own name, the key
/// the backend resolves at call time.
fn upload_required(store: &mut GpuWeightStore, t: &Tensor) -> BackendResult<()> {
    match t.name() {
        Some(name) => {
            let name = name.to_string();
            upload_weight(store, &name, t)
        }
        None => Err(BackendError::OperationFailed(
            "qwen4exp weight upload: a matmul weight has no tensor name; the \
             forward would silently fall back to the CPU"
                .to_string(),
        )),
    }
}

/// Best-effort upload: an unnamed tensor (or a host-only one, e.g. an F32
/// norm) simply stays CPU-side. Shared by the single-node and range uploads.
fn qwen4exp_up_best_effort(store: &mut GpuWeightStore, t: &Tensor) -> BackendResult<()> {
    match t.name() {
        Some(name) => {
            let name = name.to_string();
            upload_weight(store, &name, t)
        }
        None => Ok(()),
    }
}

/// Upload a `Linear`'s weight. A weight `vec_mat`/`vec_mat_q` will dispatch by
/// name, so it must be named and must land in the store under that name (see
/// `upload_required`). Shared by the single-node and range uploads.
fn qwen4exp_up_linear(
    store: &mut GpuWeightStore,
    l: &crate::model::layers::Linear,
) -> BackendResult<()> {
    upload_required(store, &l.weight)
}

/// Upload one hyper-connection block's projections (required) and norm
/// (best-effort). Shared by the single-node and range uploads.
fn qwen4exp_up_hc(
    store: &mut GpuWeightStore,
    hc: &crate::model::qwen4exp::HcBlock,
) -> BackendResult<()> {
    upload_required(store, &hc.down.weight)?;
    upload_required(store, &hc.up.weight)?;
    if let Some(ref inject) = hc.inject {
        upload_required(store, &inject.weight)?;
    }
    qwen4exp_up_best_effort(store, &hc.norm.weight)
}

/// Upload a Qwen3.8-Flash-Next (`qwen4exp`) model's matmul weights to the GPU
/// store for the per-op CUDA path. The model stays CPU-orchestrated; the
/// forward reads every projection through the `Backend` trait, so
/// `vec_mat`/`vec_mat_q` resolve these by tensor name at call time and the
/// matmul FLOPs run on the GPU with activation-sized transfers.
///
/// Every tensor is keyed by its own `name()` — the name `Linear::forward`
/// presents to the backend. Unlike the V4.1 upload, routed experts here are
/// **not** skipped: qwen4exp's CPU forward splits the fused expert tensors at
/// load time into per-expert `MoeExpert`s named
/// `blk.{l}.ffn_{gate,up,down}.{e}.weight` (see `loader::load_moe_layer`), and
/// `MoeExpert::forward` presents exactly those names to `vec_mat_q`. There is
/// no fused/streamed expert path on this architecture, so an expert left
/// unuploaded would silently fall back to the CPU on every token — the point
/// of this path is to avoid that. (A streamed `ExpertBank`, from the opt-in
/// `--streaming` path, holds no resident tensors and is skipped, exactly as
/// V4.1 skips its streamed layers; those expert matmuls stay on the CPU until
/// a streamed VRAM upload lands.) A matmul weight that carries no name is a
/// bug (its `vec_mat` dispatch would fall through to the CPU forever), so
/// `upload_required` fails the upload rather than skipping it quietly; norms
/// and other host-computed tensors are uploaded best-effort and never gate the
/// load.
pub fn upload_qwen4exp_weights(
    stream: Arc<CudaStream>,
    model: &crate::model::qwen4exp::Qwen4ExpModel,
) -> BackendResult<GpuWeightStore> {
    let mut store = GpuWeightStore::new(stream);

    // The token embedding is deliberately NOT uploaded: the forward gathers it
    // host-side (`Qwen4ExpModel::embed_tokens`), so it never reaches a
    // `vec_mat`/`vec_mat_q` dispatch by name. Uploading it would waste VRAM on
    // an untied checkpoint and double-count it on a tied one (there
    // `token_embedding` and `output().weight` share the tensor name, and
    // `GpuWeightStore` replaces the entry but still adds its bytes again). The
    // head IS required: the final logits matmul resolves `output.weight` by
    // name, tied or not.
    qwen4exp_up_linear(&mut store, model.output())?;
    qwen4exp_up_hc(&mut store, model.hc_head())?;

    upload_qwen4exp_layers_into(&mut store, model.layers())?;

    Ok(store)
}

/// Upload one contiguous range of `qwen4exp` layers' weights into `store`.
///
/// Shared by the single-node upload (every layer) and a pipeline shard's
/// range-aware upload (its own slice), so the two cannot drift: both walk the
/// identical tensor set through the identical dispatch rules. Layer tensors are
/// named `blk.{absolute_layer}...`, so uploading a range uploads exactly the
/// names that range's forward will dispatch and never the whole model.
fn upload_qwen4exp_layers_into(
    store: &mut GpuWeightStore,
    layers: &[crate::model::qwen4exp::Qwen4ExpLayer],
) -> BackendResult<()> {
    use crate::model::deltanet::BetaAlphaProjection;
    use crate::model::layers::FfnLayer;
    use crate::model::qwen4exp::Qwen4ExpMixer;

    let up = qwen4exp_up_best_effort;
    let up_linear = qwen4exp_up_linear;
    let up_hc = qwen4exp_up_hc;

    for layer in layers {
        up_hc(&mut *store, &layer.hc_attn)?;
        up_hc(&mut *store, &layer.hc_ffn)?;

        match &layer.mixer {
            Qwen4ExpMixer::Gdn(dn) => {
                up_linear(&mut *store, &dn.attn_qkv)?;
                up_linear(&mut *store, &dn.attn_gate)?;
                match &dn.ssm_ba {
                    BetaAlphaProjection::Combined(l) => up_linear(&mut *store, l)?,
                    BetaAlphaProjection::Separate { beta, alpha } => {
                        up_linear(&mut *store, beta)?;
                        up_linear(&mut *store, alpha)?;
                    }
                }
                up_linear(&mut *store, &dn.ssm_out)?;
                // Host-computed recurrent inputs/decays: upload best-effort.
                up(&mut *store, &dn.ssm_conv1d_weight)?;
                up(&mut *store, &dn.ssm_a)?;
                up(&mut *store, &dn.ssm_dt_bias)?;
                up(&mut *store, &dn.ssm_norm.weight)?;
            }
            Qwen4ExpMixer::Attn(a) => {
                up_linear(&mut *store, &a.wq)?;
                up_linear(&mut *store, &a.wk)?;
                up_linear(&mut *store, &a.wv)?;
                up_linear(&mut *store, &a.wo)?;
                up(&mut *store, &a.q_norm.weight)?;
                up(&mut *store, &a.k_norm.weight)?;
                if let Some(idx) = &a.indexer {
                    up_linear(&mut *store, &idx.index_q_proj)?;
                    up_linear(&mut *store, &idx.index_k_proj)?;
                    up(&mut *store, &idx.index_q_norm.weight)?;
                    up(&mut *store, &idx.index_k_norm.weight)?;
                }
            }
        }

        match &layer.ffn {
            FfnLayer::Moe(moe) => {
                // Router runs on the host (`MoeRouter::route` does its own
                // dot products), but upload it anyway so the weight is
                // reachable if a GPU router lands.
                up(&mut *store, &moe.router.weight)?;
                // Routed experts: resident per-expert tensors the CPU forward
                // presents to `vec_mat_q` by name — required.
                if let Some(routed) = moe.experts.as_resident() {
                    for e in routed {
                        upload_required(&mut *store, &e.gate_proj)?;
                        upload_required(&mut *store, &e.up_proj)?;
                        upload_required(&mut *store, &e.down_proj)?;
                    }
                }
                // Shared experts run on every token — required.
                for e in &moe.shared_experts {
                    upload_required(&mut *store, &e.gate_proj)?;
                    upload_required(&mut *store, &e.up_proj)?;
                    upload_required(&mut *store, &e.down_proj)?;
                }
                if let Some(ref gate) = moe.shared_expert_gate {
                    up(&mut *store, gate)?;
                }
            }
            other => {
                return Err(BackendError::OperationFailed(format!(
                    "qwen4exp weight upload: unexpected FFN variant {other:?}; \
                     qwen4exp layers are MoE"
                )));
            }
        }

        if let Some(ple) = &layer.ple {
            up_linear(&mut *store, &ple.key)?;
            up_linear(&mut *store, &ple.value)?;
            up(&mut *store, &ple.norm_key.weight)?;
            up(&mut *store, &ple.norm_query.weight)?;
            up(&mut *store, &ple.norm_conv.weight)?;
            up(&mut *store, &ple.conv1d)?;
        }
    }

    Ok(())
}

/// Upload just a contiguous layer range's matmul weights for a `qwen4exp`
/// pipeline shard's per-op CUDA path.
///
/// A shard owns only its range of `Qwen4ExpLayer`s (`load_qwen4exp_layers_in`)
/// and never the `hc_head`/`output` (the coordinator holds those), so this
/// uploads the layers and nothing else. Layer tensors are named
/// `blk.{absolute_layer}...`, so a shard's range uploads exactly the names its
/// forward will dispatch and never all 48.
pub fn upload_qwen4exp_layer_weights(
    stream: Arc<CudaStream>,
    layers: &[crate::model::qwen4exp::Qwen4ExpLayer],
) -> BackendResult<GpuWeightStore> {
    let mut store = GpuWeightStore::new(stream);
    upload_qwen4exp_layers_into(&mut store, layers)?;
    Ok(store)
}

/// Upload every matmul weight of a DeepSeek model to the GPU store. The
/// model stays CPU-orchestrated; CudaBackend's vec_mat/vec_mat_q find these
/// by tensor name at call time, so the matmul FLOPs (the bulk of the work)
/// run on GPU with only activation-sized transfers.
pub fn upload_deepseek_weights(
    stream: Arc<CudaStream>,
    model: &crate::model::deepseek::DeepSeekModel,
) -> BackendResult<GpuWeightStore> {
    let mut store = GpuWeightStore::new(stream);
    // The main stack, then the MTP draft block when one is loaded. The
    // draft block is stored at `blk.{num_layers}` and carries the identical
    // tensor set any other block does (attention, indexer, FFN), so it
    // uploads through the same helper rather than a parallel copy of it.
    // Gated on a LOADED head, not on `num_nextn_predict_layers > 0`: a head
    // dropped at load time (e.g. quantized below the MTP floor) will never
    // be drafted from, and uploading its block would be pure wasted VRAM.
    let mtp_block = model.mtp().map(|m| &m.block);
    for layer in model.layers().iter().chain(mtp_block) {
        upload_deepseek_block(&mut store, layer)?;
    }
    let mut up = |t: &Tensor| -> BackendResult<()> {
        match t.name() {
            Some(name) => {
                let name = name.to_string();
                upload_weight(&mut store, &name, t)
            }
            None => Ok(()), // unnamed tensors stay CPU-side
        }
    };
    let up_linear = |store_up: &mut dyn FnMut(&Tensor) -> BackendResult<()>,
                     l: &crate::model::layers::Linear|
     -> BackendResult<()> { store_up(&l.weight) };

    up_linear(&mut up, model.lm_head())?;
    up(&model.output_norm().weight)?;

    // The MTP draft head's own tensors (everything outside its transformer
    // block, which the loop above already covered).
    //
    // `mtp.token_embd` is deliberately NOT here. On GLM-5.2's shape it is a
    // clone of the main `token_embd`, which the fused path reads host-side
    // through `embed_token_pub` and never needs on the device; on a full-MTP
    // shape it would be a distinct vocab x hidden table (3.7 GB f32 at GLM's
    // dimensions) that no kernel here consumes. `DeepSeekGpuInference::
    // from_model` rejects that second shape outright rather than letting the
    // draft embed from the wrong table — see its `shares_main_token_embd`
    // guard.
    if let Some(mtp) = model.mtp() {
        up(&mtp.enorm.weight)?;
        up(&mtp.hnorm.weight)?;
        up_linear(&mut up, &mtp.eh_proj)?;
        up(&mtp.head_norm.weight)?;
        // On GLM-5.2's partial-block shape `mtp.head` IS a clone of the main
        // `lm_head` (same Arc, same `output.weight` name), already uploaded
        // above; re-uploading it would put a second copy of a
        // vocab x hidden matrix in VRAM under the same key. Only a
        // full-MTP block's own `nextn.shared_head` needs uploading, and it
        // is distinguishable by exactly this: a different tensor name.
        if mtp.head.weight.name() != model.lm_head().weight.name() {
            up_linear(&mut up, &mtp.head)?;
        }
    }

    Ok(store)
}

pub fn upload_model_weights(
    stream: Arc<CudaStream>,
    layers: &[crate::model::TransformerLayer],
    embedding: &Tensor,
    output: &crate::model::layers::Linear,
    norm: &crate::model::layers::NormLayer,
) -> BackendResult<GpuWeightStore> {
    use crate::model::layers::AttentionLayer;

    let mut store = GpuWeightStore::new(stream);

    store.upload("token_embd.weight", embedding)?;

    for (i, layer) in layers.iter().enumerate() {
        if i % 4 == 0 {
            tracing::debug!("layer {}/{}", i + 1, layers.len());
        }

        match &layer.attn_layer {
            AttentionLayer::FullAttention(attn) => {
                upload_weight(
                    &mut store,
                    &format!("blk.{}.attn_q.weight", i),
                    &attn.wq.weight,
                )?;
                upload_weight(
                    &mut store,
                    &format!("blk.{}.attn_k.weight", i),
                    &attn.wk.weight,
                )?;
                upload_weight(
                    &mut store,
                    &format!("blk.{}.attn_v.weight", i),
                    &attn.wv.weight,
                )?;
                upload_weight(
                    &mut store,
                    &format!("blk.{}.attn_output.weight", i),
                    &attn.wo.weight,
                )?;

                if let Some(ref bias) = attn.wq.bias {
                    store.upload(&format!("blk.{}.attn_q.bias", i), bias)?;
                }
                if let Some(ref bias) = attn.wk.bias {
                    store.upload(&format!("blk.{}.attn_k.bias", i), bias)?;
                }
                if let Some(ref bias) = attn.wv.bias {
                    store.upload(&format!("blk.{}.attn_v.bias", i), bias)?;
                }
            }
            AttentionLayer::Mamba(mb) => {
                upload_weight(
                    &mut store,
                    &format!("blk.{}.ssm_in.weight", i),
                    &mb.ssm_in.weight,
                )?;
                if let Some(ref bias) = mb.ssm_in.bias {
                    store.upload(&format!("blk.{}.ssm_in.bias", i), bias)?;
                }
                store.upload(
                    &format!("blk.{}.ssm_conv1d.weight", i),
                    &mb.ssm_conv1d_weight,
                )?;
                if let Some(ref bias) = mb.ssm_conv1d_bias {
                    store.upload(&format!("blk.{}.ssm_conv1d.bias", i), bias)?;
                }
                upload_weight(
                    &mut store,
                    &format!("blk.{}.ssm_x.weight", i),
                    &mb.ssm_x.weight,
                )?;
                upload_weight(
                    &mut store,
                    &format!("blk.{}.ssm_dt.weight", i),
                    &mb.ssm_dt.weight,
                )?;
                store.upload(&format!("blk.{}.ssm_dt.bias", i), &mb.ssm_dt_bias)?;
                store.upload(&format!("blk.{}.ssm_a", i), &mb.ssm_a)?;
                if let Some(ref d) = mb.ssm_d {
                    store.upload(&format!("blk.{}.ssm_d", i), d)?;
                }
                if let Some(ref norm) = mb.ssm_norm {
                    store.upload(&format!("blk.{}.ssm_norm.weight", i), &norm.weight)?;
                }
                upload_weight(
                    &mut store,
                    &format!("blk.{}.ssm_out.weight", i),
                    &mb.ssm_out.weight,
                )?;
                if let Some(ref bias) = mb.ssm_out.bias {
                    store.upload(&format!("blk.{}.ssm_out.bias", i), bias)?;
                }
            }
            AttentionLayer::Mamba2(mb) => {
                upload_weight(
                    &mut store,
                    &format!("blk.{}.ssm_in.weight", i),
                    &mb.ssm_in.weight,
                )?;
                store.upload(
                    &format!("blk.{}.ssm_conv1d.weight", i),
                    &mb.ssm_conv1d_weight,
                )?;
                if let Some(ref bias) = mb.ssm_conv1d_bias {
                    store.upload(&format!("blk.{}.ssm_conv1d.bias", i), bias)?;
                }
                store.upload(&format!("blk.{}.ssm_dt.bias", i), &mb.ssm_dt_bias)?;
                store.upload(&format!("blk.{}.ssm_a", i), &mb.ssm_a)?;
                if let Some(ref d) = mb.ssm_d {
                    store.upload(&format!("blk.{}.ssm_d", i), d)?;
                }
                store.upload(&format!("blk.{}.ssm_norm.weight", i), &mb.ssm_norm.weight)?;
                upload_weight(
                    &mut store,
                    &format!("blk.{}.ssm_out.weight", i),
                    &mb.ssm_out.weight,
                )?;
            }
            AttentionLayer::DeltaNet(dn) => {
                upload_weight(
                    &mut store,
                    &format!("blk.{}.attn_qkv.weight", i),
                    &dn.attn_qkv.weight,
                )?;
                upload_weight(
                    &mut store,
                    &format!("blk.{}.attn_gate.weight", i),
                    &dn.attn_gate.weight,
                )?;
                match &dn.ssm_ba {
                    crate::model::deltanet::BetaAlphaProjection::Combined(linear) => {
                        upload_weight(
                            &mut store,
                            &format!("blk.{}.ssm_ba.weight", i),
                            &linear.weight,
                        )?;
                    }
                    crate::model::deltanet::BetaAlphaProjection::Separate { beta, alpha } => {
                        upload_weight(
                            &mut store,
                            &format!("blk.{}.ssm_beta.weight", i),
                            &beta.weight,
                        )?;
                        upload_weight(
                            &mut store,
                            &format!("blk.{}.ssm_alpha.weight", i),
                            &alpha.weight,
                        )?;
                    }
                }
                upload_weight(
                    &mut store,
                    &format!("blk.{}.ssm_out.weight", i),
                    &dn.ssm_out.weight,
                )?;
                store.upload(
                    &format!("blk.{}.ssm_conv1d.weight", i),
                    &dn.ssm_conv1d_weight,
                )?;
                store.upload(&format!("blk.{}.ssm_a", i), &dn.ssm_a)?;
                store.upload(&format!("blk.{}.ssm_dt.bias", i), &dn.ssm_dt_bias)?;
                store.upload(&format!("blk.{}.ssm_norm.weight", i), &dn.ssm_norm.weight)?;
            }
        }

        store.upload(
            &format!("blk.{}.attn_norm.weight", i),
            layer.attn_norm.weight(),
        )?;
        if let Some(bias) = layer.attn_norm.bias() {
            store.upload(&format!("blk.{}.attn_norm.bias", i), bias)?;
        }

        if let Some(ref pan) = layer.post_attn_norm {
            store.upload(
                &format!("blk.{}.post_attention_norm.weight", i),
                pan.weight(),
            )?;
            if let Some(bias) = pan.bias() {
                store.upload(&format!("blk.{}.post_attention_norm.bias", i), bias)?;
            }
        }

        // Dense FFN weights
        if let Some(ffn) = layer.ffn() {
            upload_weight(
                &mut store,
                &format!("blk.{}.ffn_gate.weight", i),
                &ffn.w_gate.weight,
            )?;
            upload_weight(
                &mut store,
                &format!("blk.{}.ffn_up.weight", i),
                &ffn.w_up.weight,
            )?;
            upload_weight(
                &mut store,
                &format!("blk.{}.ffn_down.weight", i),
                &ffn.w_down.weight,
            )?;
        }

        // NoGate FFN weights (ffn_up, ffn_down + biases)
        if let Some(ffn) = layer.no_gate_ffn() {
            upload_weight(
                &mut store,
                &format!("blk.{}.ffn_up.weight", i),
                &ffn.w_up.weight,
            )?;
            if let Some(ref bias) = ffn.w_up.bias {
                store.upload(&format!("blk.{}.ffn_up.bias", i), bias)?;
            }
            upload_weight(
                &mut store,
                &format!("blk.{}.ffn_down.weight", i),
                &ffn.w_down.weight,
            )?;
            if let Some(ref bias) = ffn.w_down.bias {
                store.upload(&format!("blk.{}.ffn_down.bias", i), bias)?;
            }
        }

        // MoE router + shared expert weights
        if let Some(moe) = layer.moe() {
            store.upload(
                &format!("blk.{}.ffn_gate_inp.weight", i),
                &moe.router.weight,
            )?;
            for (se_idx, se) in moe.shared_experts.iter().enumerate() {
                upload_weight(
                    &mut store,
                    &format!("blk.{}.ffn_gate_shexp.{}.weight", i, se_idx),
                    &se.gate_proj,
                )?;
                upload_weight(
                    &mut store,
                    &format!("blk.{}.ffn_up_shexp.{}.weight", i, se_idx),
                    &se.up_proj,
                )?;
                upload_weight(
                    &mut store,
                    &format!("blk.{}.ffn_down_shexp.{}.weight", i, se_idx),
                    &se.down_proj,
                )?;
            }
            if let Some(ref gate_w) = moe.shared_expert_gate {
                store.upload(&format!("blk.{}.ffn_gate_shexp_gate", i), gate_w)?;
            }
        }

        if !matches!(layer.ffn_layer, crate::model::layers::FfnLayer::Identity) {
            store.upload(
                &format!("blk.{}.ffn_norm.weight", i),
                layer.ffn_norm.weight(),
            )?;
            if let Some(bias) = layer.ffn_norm.bias() {
                store.upload(&format!("blk.{}.ffn_norm.bias", i), bias)?;
            }
        }

        // Gemma post-FFN ("post_feedforward") norm.
        if let Some(ref pfn) = layer.post_ffn_norm {
            store.upload(&format!("blk.{}.post_ffw_norm.weight", i), pfn.weight())?;
            if let Some(bias) = pfn.bias() {
                store.upload(&format!("blk.{}.post_ffw_norm.bias", i), bias)?;
            }
        }
    }

    store.upload("output_norm.weight", norm.weight())?;
    if let Some(bias) = norm.bias() {
        store.upload("output_norm.bias", bias)?;
    }

    upload_weight(&mut store, "output.weight", &output.weight)?;
    if let Some(ref bias) = output.bias {
        store.upload("output.bias", bias)?;
    }

    let vram_mb = store.vram_usage() as f64 / (1024.0 * 1024.0);
    tracing::info!(
        "upload complete: {} weights, {:.1} MB VRAM",
        store.len(),
        vram_mb,
    );

    Ok(store)
}

/// Upload a single expert weight to GPU for on-the-fly MoE streaming.
///
/// Returns a `QuantizedGpuWeight` or `GpuWeight` that can be used for one
/// matmul, then dropped. The caller should reuse a name-keyed scratch slot
/// to avoid repeated allocations.
pub fn upload_expert_weight_to_store(
    store: &mut GpuWeightStore,
    name: &str,
    tensor: &Tensor,
) -> BackendResult<()> {
    upload_weight(store, name, tensor)
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;

    /// `upload_required` is the seam that turns "a matmul weight has no name"
    /// from a silent per-token CPU fallback into an upload failure. The named
    /// path is exercised by every `upload_qwen4exp_weights` call; the no-name
    /// branch needs its own pin, so this drives the helper directly.
    #[test]
    fn upload_required_rejects_an_unnamed_matmul_weight() {
        let ctx = match cudarc::driver::CudaContext::new(0) {
            Ok(ctx) => ctx,
            Err(e) => {
                assert!(
                    std::env::var("LLAMA_RS_REQUIRE_CUDA").ok().as_deref() != Some("1"),
                    "LLAMA_RS_REQUIRE_CUDA=1 but no CUDA device: {e}"
                );
                eprintln!("Skipping: no CUDA device available ({e})");
                return;
            }
        };
        let mut store = GpuWeightStore::new(ctx.default_stream());

        let unnamed = Tensor::zeros(vec![4], DType::F32);
        assert!(unnamed.name().is_none(), "fixture tensor must be unnamed");
        let err = upload_required(&mut store, &unnamed)
            .expect_err("an unnamed matmul weight must fail the upload");
        let msg = err.to_string();
        assert!(
            msg.contains("no tensor name"),
            "the error must name the cause, got: {msg}"
        );

        let named = Tensor::zeros(vec![4], DType::F32).with_name("blk.0.test.weight");
        upload_required(&mut store, &named).expect("a named weight must upload");
        assert!(
            store.get("blk.0.test.weight").is_some(),
            "the weight must land under the name the forward dispatches on"
        );
    }

    fn cuda_stream_or_skip(
        what: &str,
    ) -> Option<(Arc<cudarc::driver::CudaContext>, Arc<CudaStream>)> {
        match cudarc::driver::CudaContext::new(0) {
            Ok(ctx) => {
                let stream = ctx.default_stream();
                Some((ctx, stream))
            }
            Err(e) => {
                assert!(
                    std::env::var("LLAMA_RS_REQUIRE_CUDA").ok().as_deref() != Some("1"),
                    "LLAMA_RS_REQUIRE_CUDA=1 but no CUDA device for {what}: {e}"
                );
                eprintln!("Skipping {what}: no CUDA device available ({e})");
                None
            }
        }
    }

    /// A named BF16 tensor with internal shape `shape` whose bytes are
    /// `values` rounded to bf16 in order (the HF `[out, in]` row-major bytes
    /// for a 2-D `[in, out]` linear weight).
    fn bf16_tensor(name: &str, values: &[f32], shape: Vec<usize>) -> Tensor {
        let mut bytes = Vec::with_capacity(values.len() * 2);
        for v in values {
            let bits = v.to_bits();
            let lsb = (bits >> 16) & 1;
            let b = ((bits + 0x7fff + lsb) >> 16) as u16;
            bytes.extend_from_slice(&b.to_le_bytes());
        }
        Tensor::new(bytes, shape, DType::BF16)
            .expect("bf16 tensor")
            .with_name(name)
    }

    fn ramp(n: usize, seed: u32) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let h = (i as u32).wrapping_mul(2_654_435_761).wrapping_add(seed);
                ((h >> 8) % 2001) as f32 / 1000.0 - 1.0
            })
            .collect()
    }

    /// The default store must keep today's behaviour: a 2-D BF16 matmul
    /// weight is widened to f32 on the device, so every existing model's
    /// VRAM layout and kernels are unchanged until a caller opts in.
    #[test]
    fn keep_bf16_off_by_default_preserves_f32_upload() {
        let Some((_ctx, stream)) = cuda_stream_or_skip("keep_bf16 default") else {
            return;
        };
        let mut store = GpuWeightStore::new(stream);
        assert!(!store.keep_bf16(), "keep_bf16 must default to off");

        let (inp, out) = (16usize, 8usize);
        let w = bf16_tensor("blk.0.ffn_up.weight", &ramp(inp * out, 1), vec![inp, out]);
        upload_weight(&mut store, "blk.0.ffn_up.weight", &w).expect("upload");

        assert_eq!(store.weight_dtype("blk.0.ffn_up.weight"), Some(DType::F32));
        assert!(store.get("blk.0.ffn_up.weight").is_some());
        assert!(store.get_bf16("blk.0.ffn_up.weight").is_none());
        assert_eq!(store.vram_usage(), inp * out * 4);
    }

    /// With `keep_bf16` on, 2-D BF16 matmul weights stay bf16 on the device
    /// (half the bytes); 1-D BF16 tensors and non-BF16 weights still take the
    /// f32 path, and `remove` returns the bf16 bytes to the accounting.
    #[test]
    fn keep_bf16_on_routes_only_2d_bf16_matmul_weights() {
        let Some((_ctx, stream)) = cuda_stream_or_skip("keep_bf16 routing") else {
            return;
        };
        let mut store = GpuWeightStore::new(stream);
        store.set_keep_bf16(true);
        assert!(store.keep_bf16());

        let (inp, out) = (16usize, 8usize);
        let w = bf16_tensor("blk.0.ffn_up.weight", &ramp(inp * out, 2), vec![inp, out]);
        upload_weight(&mut store, "blk.0.ffn_up.weight", &w).expect("bf16 upload");
        assert_eq!(store.weight_dtype("blk.0.ffn_up.weight"), Some(DType::BF16));
        assert!(store.contains("blk.0.ffn_up.weight"));
        assert!(store.get("blk.0.ffn_up.weight").is_none());
        let bw = store.get_bf16("blk.0.ffn_up.weight").expect("bf16 entry");
        assert_eq!(bw.shape, vec![inp, out]);
        assert_eq!(bw.data.len(), inp * out);
        assert_eq!(store.vram_usage(), inp * out * 2);

        let norm = bf16_tensor("blk.0.attn_norm.weight", &ramp(inp, 3), vec![inp]);
        upload_weight(&mut store, "blk.0.attn_norm.weight", &norm).expect("1-D upload");
        assert_eq!(
            store.weight_dtype("blk.0.attn_norm.weight"),
            Some(DType::F32)
        );

        let f = Tensor::from_f32(&ramp(inp * out, 4), vec![inp, out])
            .expect("f32 tensor")
            .with_name("blk.0.ffn_gate.weight");
        upload_weight(&mut store, "blk.0.ffn_gate.weight", &f).expect("f32 upload");
        assert_eq!(
            store.weight_dtype("blk.0.ffn_gate.weight"),
            Some(DType::F32)
        );
        assert_eq!(store.len(), 3);

        let before = store.vram_usage();
        store.remove("blk.0.ffn_up.weight");
        assert_eq!(store.vram_usage(), before - inp * out * 2);
        assert!(!store.contains("blk.0.ffn_up.weight"));

        let bad = Tensor::from_f32(&ramp(4, 5), vec![4]).expect("f32");
        assert!(
            store.upload_bf16("x", &bad).is_err(),
            "upload_bf16 must reject a non-BF16 tensor"
        );
    }

    /// `linear_gpu_rows` must give the same answer whether a BF16 weight is
    /// resident as f32 (default) or bf16 (`keep_bf16`), including the bias,
    /// row offsets and a row count above the batched kernel's 16-row chunk.
    #[test]
    fn linear_gpu_rows_bf16_matches_f32_store() {
        let Some((ctx, stream)) = cuda_stream_or_skip("bf16 linear dispatch") else {
            return;
        };
        let kernels = super::super::kernels::CudaKernels::new(Arc::clone(&ctx)).expect("kernels");
        let (inp, out) = (96usize, 40usize);
        let w = bf16_tensor("blk.0.attn_q.weight", &ramp(inp * out, 6), vec![inp, out]);
        let bias = Tensor::from_f32(&ramp(out, 7), vec![out]).expect("bias");

        let mut f32_store = GpuWeightStore::new(Arc::clone(&stream));
        upload_weight(&mut f32_store, "blk.0.attn_q.weight", &w).expect("f32 upload");
        f32_store.upload("blk.0.attn_q.bias", &bias).expect("bias");
        let mut bf16_store = GpuWeightStore::new(Arc::clone(&stream));
        bf16_store.set_keep_bf16(true);
        upload_weight(&mut bf16_store, "blk.0.attn_q.weight", &w).expect("bf16 upload");
        bf16_store.upload("blk.0.attn_q.bias", &bias).expect("bias");
        assert_eq!(
            bf16_store.weight_dtype("blk.0.attn_q.weight"),
            Some(DType::BF16)
        );

        let total_rows = 24usize;
        let x = ramp(total_rows * inp, 8);
        let d_x = stream.clone_htod(&x).expect("x");
        // (x_row_offset, out_row_offset, n_rows): full batch over the 16-row
        // chunk boundary, and a single offset row into a one-row scratch.
        for &(xo, oo, n_rows, out_rows) in &[
            (0usize, 0usize, 21usize, 24usize),
            (5, 0, 1, 1),
            (2, 3, 4, 8),
        ] {
            let run = |store: &GpuWeightStore| -> Vec<f32> {
                let mut d_out = stream.alloc_zeros::<f32>(out_rows * out).expect("out");
                super::super::gpu_only::linear_gpu_rows(
                    &kernels,
                    store,
                    &stream,
                    "blk.0.attn_q.weight",
                    Some("blk.0.attn_q.bias"),
                    xo,
                    oo,
                    n_rows,
                    &d_x,
                    &mut d_out,
                )
                .expect("linear");
                stream.clone_dtoh(&d_out).expect("dtoh")
            };
            let want = run(&f32_store);
            let got = run(&bf16_store);
            let scale = want.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-30);
            let err = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max)
                / scale;
            assert!(
                err <= 1e-5,
                "bf16 vs f32 linear (xo={xo}, oo={oo}, n_rows={n_rows}): rel err {err}"
            );
            // Rows outside the written window must stay zero.
            for r in (0..out_rows).filter(|r| *r < oo || *r >= oo + n_rows) {
                assert!(got[r * out..(r + 1) * out].iter().all(|v| *v == 0.0));
            }
        }
    }
}
