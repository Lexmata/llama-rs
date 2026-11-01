//! Weight storage for GPU acceleration
//!
//! Supports two storage modes:
//! - **F32 (dequantized)**: Small weights (norms, biases) stored as f32
//! - **Quantized**: Large weight matrices kept in their compressed format
//!   and dequantized on-the-fly during matmul via CUDA kernels
//!
//! The quantized path uses ~5-8× less VRAM than f32, enabling larger models
//! on memory-constrained GPUs.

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
    /// Total bytes allocated on GPU
    total_bytes: usize,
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
            total_bytes: 0,
        }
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

    /// Check if a weight exists (either f32 or quantized)
    pub fn contains(&self, name: &str) -> bool {
        self.weights.contains_key(name) || self.quantized_weights.contains_key(name)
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

    /// Get number of weights stored (both f32 and quantized)
    pub fn len(&self) -> usize {
        self.weights.len() + self.quantized_weights.len()
    }

    /// Check if empty
    pub fn is_empty(&self) -> bool {
        self.weights.is_empty() && self.quantized_weights.is_empty()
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

/// Whether [`upload_weight`] can upload `tensor` at all: kept quantized
/// for a GPU matmul kernel, uploaded as f32, or dequantized to f32 by the
/// CPU `dequantize` (which covers every other dtype it knows). A dtype
/// outside all three always fails, so the VRAM cache rejects it up front
/// rather than treating the failure as memory pressure.
pub(crate) fn upload_supported(tensor: &Tensor) -> bool {
    is_quantized_kernel_eligible(tensor)
        || matches!(
            tensor.dtype(),
            DType::F32
                | DType::F16
                | DType::BF16
                | DType::Q4_0
                | DType::Q4_1
                | DType::Q5_0
                | DType::Q5_1
                | DType::Q8_0
                | DType::Q8_1
                | DType::MXFP4
                | DType::Q2K
                | DType::Q3K
                | DType::Q4K
                | DType::Q5K
                | DType::Q6K
                | DType::Q8K
                | DType::IQ2XXS
        )
}

/// Device bytes [`upload_weight`] (and the staging-ring path) allocate for
/// `tensor`: its own bytes when it stays quantized, `numel * 4` when it is
/// dequantized to f32 (BF16/F16, and quantized types without a GPU kernel —
/// Q2_K/Q3_K/Q4_1/Q5_0/IQ*, which expand 2-12x).
pub(crate) fn uploaded_device_bytes(tensor: &Tensor) -> u64 {
    if is_quantized_kernel_eligible(tensor) || tensor.dtype() == DType::F32 {
        tensor.data().len() as u64
    } else {
        tensor.numel() as u64 * 4
    }
}

/// Geometry of a quantized 2D weight's kernel layout: `(shape, dtype,
/// numel, total_bytes)`, after validating that the tensor is quantized and
/// holds every block the layout needs.
fn quantized_layout(
    name: &str,
    tensor: &Tensor,
) -> BackendResult<(Vec<usize>, DType, usize, usize)> {
    let dtype = tensor.dtype();
    if !dtype.is_quantized() {
        return Err(BackendError::OperationFailed(format!(
            "upload_quantized called on non-quantized tensor {} ({:?})",
            name, dtype
        )));
    }
    let shape = tensor.shape().to_vec();
    let k = shape[0];
    let n = if shape.len() >= 2 { shape[1] } else { 1 };
    let total_blocks = (k / dtype.block_size()) * n;
    let total_raw_bytes = total_blocks * dtype.block_bytes();
    let have = tensor.data().len();
    if have < total_raw_bytes {
        return Err(BackendError::OperationFailed(format!(
            "Tensor {} has {} bytes but expected {} ({} blocks × {} bytes)",
            name,
            have,
            total_raw_bytes,
            total_blocks,
            dtype.block_bytes()
        )));
    }
    Ok((shape, dtype, tensor.numel(), total_raw_bytes))
}

/// Write `tensor`'s raw GGUF blocks into `dst` (exactly
/// `quantized_layout(..).3` bytes) in the kernel-expected
/// `[blocks_per_col, n_cols, block_bytes]` layout.
///
/// For a 2D weight with shape `[k, n]` (GGUF: first dim varies fastest)
/// GGUF stores all blocks of column 0, then column 1, …; the kernels read
/// block row `j` of every column contiguously. The loop walks the SOURCE in
/// order (sequential reads, strided writes): splitting it across cores by
/// destination row was measured ~4x slower, because every task then reads
/// the same source cache lines.
fn transpose_quantized_into(tensor: &Tensor, dst: &mut [std::mem::MaybeUninit<u8>]) {
    let dtype = tensor.dtype();
    let shape = tensor.shape();
    let raw = tensor.data();
    let block_bytes = dtype.block_bytes();
    let n = if shape.len() >= 2 { shape[1] } else { 1 };
    let blocks_per_col = shape[0] / dtype.block_size();
    // A hard check: callers hand in uninitialized buffers and then
    // `set_len`, so a short destination must never be accepted silently.
    assert_eq!(dst.len(), blocks_per_col * n * block_bytes);
    for col in 0..n {
        for j in 0..blocks_per_col {
            let src = (col * blocks_per_col + j) * block_bytes;
            let out = (j * n + col) * block_bytes;
            dst[out..out + block_bytes].write_copy_of_slice(&raw[src..src + block_bytes]);
        }
    }
}

/// Re-lay out a quantized tensor's raw GGUF bytes into the kernel-expected
/// `[blocks_per_col, n_cols, block_bytes]` layout (see
/// [`transpose_quantized_into`]). Shared by
/// [`GpuWeightStore::upload_quantized`] (synchronous `clone_htod`) and the
/// V4 paths. The async staging-ring path transposes straight into its
/// pinned slot instead (`upload_expert_weight_via_ring`).
///
/// Returns `(transposed_bytes, shape, dtype, numel)`.
pub(crate) fn transpose_quantized_bytes(
    name: &str,
    tensor: &Tensor,
) -> BackendResult<(Vec<u8>, Vec<usize>, DType, usize)> {
    let (shape, dtype, numel, total) = quantized_layout(name, tensor)?;
    // Every byte is written by the transpose, so the buffer is not
    // zero-filled first (that was a whole extra pass per upload).
    let mut transposed: Vec<u8> = Vec::with_capacity(total);
    transpose_quantized_into(tensor, &mut transposed.spare_capacity_mut()[..total]);
    // SAFETY: `transpose_quantized_into` wrote every one of the `total`
    // bytes (each of the `blocks_per_col * n` destination blocks once).
    unsafe { transposed.set_len(total) };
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

    let (shape, dtype, numel, total) = quantized_layout(name, tensor)?;

    if total > ring.slot_bytes() {
        // Oversized for the ring's fixed-size slots: synchronous fallback,
        // correctness preserved.
        return store.upload_quantized(name, tensor);
    }

    // Transpose straight into the pinned staging slot: one host pass
    // instead of zero-fill + transpose into a temporary + copy into the slot.
    let gpu_data = ring
        .upload_with(total, |slot| {
            // SAFETY: `[u8]` and `[MaybeUninit<u8>]` share layout, and the
            // transpose only ever writes initialized bytes through it.
            let slot = unsafe { &mut *(slot as *mut [u8] as *mut [std::mem::MaybeUninit<u8>]) };
            transpose_quantized_into(tensor, slot)
        })
        .map_err(BackendError::AllocationFailed)?;

    store.insert_quantized_slice(name, gpu_data, shape, dtype, numel);
    Ok(())
}

/// Upload a weight tensor to GPU, choosing quantized or f32 path automatically.
///
/// Large 2D weight matrices with supported quantization are kept compressed;
/// everything else (norms, biases, unsupported quant types) is dequantized to f32.
fn upload_weight(store: &mut GpuWeightStore, name: &str, tensor: &Tensor) -> BackendResult<()> {
    if is_quantized_kernel_eligible(tensor) {
        store.upload_quantized(name, tensor)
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

    /// The straightforward block transpose the production one must match.
    fn reference_transpose(tensor: &Tensor) -> Vec<u8> {
        let (raw, dtype) = (tensor.data(), tensor.dtype());
        let (bb, k, n) = (dtype.block_bytes(), tensor.shape()[0], tensor.shape()[1]);
        let bpc = k / dtype.block_size();
        let mut out = vec![0u8; bpc * n * bb];
        for col in 0..n {
            for j in 0..bpc {
                let (src, dst) = ((col * bpc + j) * bb, (j * n + col) * bb);
                out[dst..dst + bb].copy_from_slice(&raw[src..src + bb]);
            }
        }
        out
    }

    /// `upload_supported` accepts what `upload_weight` can upload (the CPU
    /// `dequantize`'s dtypes plus the kernel-eligible ones) and nothing else.
    #[test]
    fn upload_supported_matches_what_dequantize_handles() {
        let q2 = Tensor::new(
            vec![0u8; DType::Q2K.size_for_elements(256)],
            vec![256, 1],
            DType::Q2K,
        )
        .unwrap();
        assert!(upload_supported(&q2));
        let mut out = Tensor::zeros(vec![256], DType::F32);
        assert!(crate::backend::cpu::ops::dequantize(&q2, &mut out).is_ok());
        let i8t = Tensor::new(vec![0u8; 64], vec![64], DType::I8).unwrap();
        assert!(!upload_supported(&i8t));
        let mut out = Tensor::zeros(vec![64], DType::F32);
        assert!(
            crate::backend::cpu::ops::dequantize(&i8t, &mut out).is_err(),
            "a dtype upload_supported rejects must be one dequantize rejects"
        );
    }

    /// Device bytes follow the upload rule: kernel-eligible quantized
    /// tensors stay compressed, everything else becomes f32.
    #[test]
    fn uploaded_device_bytes_counts_the_f32_fallback() {
        let q8 = Tensor::new(
            vec![0u8; DType::Q8_0.size_for_elements(64 * 4)],
            vec![64, 4],
            DType::Q8_0,
        )
        .unwrap();
        assert_eq!(uploaded_device_bytes(&q8), q8.data().len() as u64);
        let bf = Tensor::new(vec![0u8; 64 * 4 * 2], vec![64, 4], DType::BF16).unwrap();
        assert_eq!(uploaded_device_bytes(&bf), 64 * 4 * 4);
        let q2 = Tensor::new(
            vec![0u8; DType::Q2K.size_for_elements(256 * 2)],
            vec![256, 2],
            DType::Q2K,
        )
        .unwrap();
        assert_eq!(
            uploaded_device_bytes(&q2),
            256 * 2 * 4,
            "Q2_K has no GPU kernel"
        );
        let f = Tensor::zeros(vec![8, 8], DType::F32);
        assert_eq!(uploaded_device_bytes(&f), 256);
    }

    /// The write-once transpose (into an uninitialized buffer) produces
    /// exactly the kernel layout the reference one does, for block sizes 32 and 256 and odd column counts.
    #[test]
    fn transpose_quantized_bytes_matches_the_reference_layout() {
        for (dtype, k, n) in [
            (DType::Q8_0, 256, 37),
            (DType::Q4_0, 64, 5),
            (DType::Q4K, 512, 23),
            (DType::Q6K, 256, 1),
            (DType::MXFP4, 128, 300),
        ] {
            let bytes: Vec<u8> = (0..dtype.size_for_elements(k * n))
                .map(|i| (i * 131 % 251) as u8)
                .collect();
            let t = Tensor::new(bytes, vec![k, n], dtype).unwrap();
            let (got, shape, dt, numel) = transpose_quantized_bytes("t", &t).unwrap();
            assert_eq!(got, reference_transpose(&t), "{dtype:?} [{k}, {n}]");
            assert_eq!((shape, dt, numel), (vec![k, n], dtype, k * n));
        }
    }

    /// A streamed quantized expert uploaded through the staging ring (host
    /// transpose straight into the pinned slot) lands in VRAM in the kernel
    /// layout byte for byte.
    #[test]
    fn ring_uploads_land_in_the_kernel_layout() {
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
        {
            let mut ring =
                crate::backend::cuda::vram_uploader::StagingRing::new(&ctx, 2, 4 << 20).unwrap();
            let mut store = GpuWeightStore::new(ctx.default_stream());
            for (i, (dtype, k, n)) in [
                (DType::Q8_0, 256, 37),
                (DType::Q4K, 512, 300),
                (DType::MXFP4, 128, 7),
            ]
            .into_iter()
            .enumerate()
            {
                let bytes: Vec<u8> = (0..dtype.size_for_elements(k * n))
                    .map(|b| (b * 197 % 253) as u8)
                    .collect();
                let name = format!("t{i}");
                let t = Tensor::new(bytes, vec![k, n], dtype)
                    .unwrap()
                    .with_name(&name);
                upload_expert_weight_via_ring(&mut store, &mut ring, &name, &t).unwrap();
                let q = store.get_quantized(&name).expect("uploaded as quantized");
                let got = ctx.default_stream().clone_dtoh(&q.data).unwrap();
                assert_eq!(got, reference_transpose(&t), "{dtype:?} [{k}, {n}]");
            }
        }
    }
}
