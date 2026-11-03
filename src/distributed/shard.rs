//! Shard server for distributed inference
//!
//! Each shard runs a gRPC server that receives model layers from the
//! coordinator and executes forward passes on its local backend.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use tokio::sync::Mutex;
use tonic::{Request, Response, Status, Streaming};

use crate::backend::Backend;
#[cfg(feature = "cuda")]
use crate::backend::cuda::deepseek_gpu::{DeepSeekGpuInference, GpuSequenceCache};
use crate::model::ModelSource;
use crate::model::layers::{
    Attention, AttentionLayer, FeedForward, FfnLayer, Linear, NormLayer, RMSNorm, TransformerLayer,
};
use crate::model::qwen4exp::{
    Qwen4ExpEnvParts, Qwen4ExpLayer, Qwen4ExpSequenceState, qwen4exp_forward_range,
};
use crate::model::streaming::StreamingConfig;
use crate::model::{
    KVCache, KVCacheType, ModelConfig, ModelLoader, RopeConfig, RopeScalingType, RopeType,
};
use crate::tensor::Tensor;

use super::proto::shard_service_server::{ShardService, ShardServiceServer};
use super::proto::{
    AllReduceRequest, AllReduceResponse, CapabilitiesRequest, CapabilitiesResponse,
    ConfigureRequest, ConfigureResponse, ForwardRequest, ForwardResponse, HealthRequest,
    HealthResponse, LayerData, LoadLocalRequest, LoadResponse, ResetRequest, ResetResponse,
};
use super::tensor_transfer::{
    hidden_from_proto, selections_from_proto, selections_to_proto, tensor_from_proto,
    tensor_to_proto, tensor_to_proto_as,
};

/// Refuse an architecture whose configuration the shard's loader can read
/// but whose forward path is not implemented.
///
/// The coordinator makes the same refusal, but a shard is a separate
/// process driven over gRPC by whatever connects to it, so it cannot
/// assume the check already happened. `invalid_argument`, not `internal`:
/// the fault is in what the caller asked for, not in this shard.
fn reject_unimplemented_forward_path(arch: crate::model::Architecture) -> Result<(), Status> {
    match arch.unimplemented_forward_path_reason() {
        Some(reason) => Err(Status::invalid_argument(reason)),
        None => Ok(()),
    }
}

/// V4 has a local forward path but no sharded one: a shard holding V4
/// layers would fail deep in the V2/V3 builder, so refuse by name.
/// Pure (no loader needed) so the refusal itself is unit-testable.
/// Loan term: remove once a sharded V4 forward exists that partitions
/// the hybrid attention and hash-MoE state across stages.
fn reject_v4_distributed(arch: crate::model::Architecture) -> Result<(), Status> {
    if arch == crate::model::Architecture::DeepSeekV4 {
        return Err(Status::invalid_argument(
            crate::model::deepseek_v4::V4_DISTRIBUTED_UNSUPPORTED.to_string(),
        ));
    }
    Ok(())
}

/// Compare the checkpoint on this node against the coordinator's plan by
/// `Architecture` VALUE, not by `as_str()` string (R1/H4b).
///
/// `as_str()` is the GGUF key namespace, not an identity: V4.1 shares
/// V4's `"deepseek4"`, so a string gate waves a V4 plan through on a V41
/// shard and vice versa — two models with different attention schedules
/// spliced silently into one pipeline. The coordinator ships the planned
/// value's V41 bit alongside (`expected_is_v41`); reconstruct the expected
/// value the same way here and compare values.
///
/// An empty `expected_arch` skips the check (a coordinator older than the
/// identity fields sends nothing); the bit is only meaningful inside the
/// `deepseek4` namespace and ignored elsewhere. Pure (no loader needed)
/// so the mismatch itself is unit-testable.
fn check_expected_architecture(
    actual: crate::model::Architecture,
    expected_arch: &str,
    expected_is_v41: bool,
) -> Result<(), Status> {
    if expected_arch.is_empty() {
        return Ok(());
    }
    let base = crate::model::Architecture::from_gguf_str(expected_arch);
    let expected = if base == crate::model::Architecture::DeepSeekV4 && expected_is_v41 {
        crate::model::Architecture::DeepSeekV41
    } else {
        base
    };
    if actual != expected {
        return Err(Status::invalid_argument(format!(
            "this shard holds a {actual:?} model but the coordinator planned a {expected:?} model"
        )));
    }
    Ok(())
}

/// V4.1 has no forward path yet (Plan 2) and no sharded one (Plan 3): a
/// shard holding V41 layers would fail deep in a layer builder, so refuse
/// by name. Pure (no loader needed) so the refusal itself is unit-testable.
/// Loan term: remove once a sharded V41 forward exists.
fn reject_v41_distributed(arch: crate::model::Architecture) -> Result<(), Status> {
    if arch == crate::model::Architecture::DeepSeekV41 {
        return Err(Status::invalid_argument(
            crate::model::V41_DISTRIBUTED_UNSUPPORTED.to_string(),
        ));
    }
    Ok(())
}

/// Qwen3.8-Flash-Next (`qwen4exp`) runs on a shard through `local_load`
/// only: its layers are built by its own builder from the shard's checkpoint
/// copy, and the streamed/generic paths cannot carry them (no MoE experts or
/// QK-norm on that wire, and `qwen4exp`'s layers are not
/// `TransformerLayer`s). This gate is *separate* from
/// [`reject_unimplemented_forward_path`] on purpose: the streamed
/// `LoadLayers` path and the generic dense builder must keep refusing
/// `qwen4exp` even though the local-load path now accepts it. Pure (no
/// loader needed) so the refusal itself is unit-testable.
fn reject_qwen4exp_distributed(arch: crate::model::Architecture) -> Result<(), Status> {
    if arch == crate::model::Architecture::Qwen4Exp {
        return Err(Status::invalid_argument(
            crate::model::qwen4exp::QWEN4EXP_DISTRIBUTED_UNSUPPORTED.to_string(),
        ));
    }
    Ok(())
}

/// Split a `[width]` or `[T, width]` f32 tensor into T row tensors. The
/// caller has already checked that `width` divides the data; `width` is the
/// stage-boundary element width (`hidden_size`, or `hc * hidden_size` for
/// `qwen4exp` — see [`super::wire_element_width`]).
fn split_rows(hidden: &Tensor, width: usize) -> Result<Vec<Tensor>, Status> {
    let data = hidden
        .as_f32()
        .map_err(|e| Status::internal(format!("hidden must be f32: {e}")))?;
    if width == 0 || !data.len().is_multiple_of(width) {
        return Err(Status::invalid_argument(format!(
            "{} values do not split into rows of {width}",
            data.len()
        )));
    }
    data.chunks_exact(width)
        .map(|r| Tensor::from_f32(r, vec![width]))
        .collect::<Result<_, _>>()
        .map_err(|e| Status::internal(format!("row tensor: {e}")))
}

/// Reassemble rows into `[T, width]`, or `[width]` for a single row, for
/// the wire. `width` is the stage-boundary element width (see
/// [`split_rows`]).
fn join_rows(rows: &[Tensor], width: usize) -> Result<Tensor, Status> {
    let flat: Vec<f32> = rows
        .iter()
        .map(|r| r.as_f32())
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| Status::internal(format!("row readback: {e}")))?
        .into_iter()
        .flatten()
        .copied()
        .collect();
    if rows.len() == 1 {
        Tensor::from_f32(&flat, vec![width])
    } else {
        Tensor::from_f32(&flat, vec![rows.len(), width])
    }
    .map_err(|e| Status::internal(format!("reassemble hidden: {e}")))
}

/// Transpose a `[T, hc*n_embd]` wire tensor into the `[n_embd, hc, T]`
/// hyper-connection residual [`qwen4exp_forward_range`] expects.
///
/// The wire's element `d` of token `t` is `d = e*hc + c`; the internal
/// residual is `[e][c][t]` at `(e*hc + c)*T + t`. The two orders therefore
/// differ by a transpose of the `hc*n_embd` axis against the token axis, not
/// a reshape.
fn qwen4exp_wire_to_residual(
    hidden: &Tensor,
    n_embd: usize,
    hc: usize,
    rows: usize,
) -> Result<Tensor, Status> {
    let width = n_embd
        .checked_mul(hc)
        .ok_or_else(|| Status::internal("qwen4exp width overflow"))?;
    let data = hidden
        .as_f32()
        .map_err(|e| Status::invalid_argument(format!("hidden must be f32: {e}")))?;
    if data.len() != width * rows {
        return Err(Status::invalid_argument(format!(
            "qwen4exp residual: {} values for {rows} row(s) of width {width}",
            data.len()
        )));
    }
    let mut out = vec![0.0f32; width * rows];
    for t in 0..rows {
        for d in 0..width {
            out[d * rows + t] = data[t * width + d];
        }
    }
    Tensor::from_f32(&out, vec![n_embd, hc, rows])
        .map_err(|e| Status::internal(format!("qwen4exp residual: {e}")))
}

/// Inverse of [`qwen4exp_wire_to_residual`]: a `[n_embd, hc, T]` residual back
/// to the `[T, hc*n_embd]` (or `[hc*n_embd]` for one row) wire shape.
fn qwen4exp_residual_to_wire(
    residual: &Tensor,
    n_embd: usize,
    hc: usize,
    rows: usize,
) -> Result<Tensor, Status> {
    let width = n_embd
        .checked_mul(hc)
        .ok_or_else(|| Status::internal("qwen4exp width overflow"))?;
    let data = residual
        .as_f32()
        .map_err(|e| Status::internal(format!("residual must be f32: {e}")))?;
    if data.len() != width * rows {
        return Err(Status::internal(format!(
            "qwen4exp residual: {} values for {rows} row(s) of width {width}",
            data.len()
        )));
    }
    let mut out = vec![0.0f32; width * rows];
    for t in 0..rows {
        for d in 0..width {
            out[t * width + d] = data[d * rows + t];
        }
    }
    if rows == 1 {
        Tensor::from_f32(&out, vec![width])
    } else {
        Tensor::from_f32(&out, vec![rows, width])
    }
    .map_err(|e| Status::internal(format!("qwen4exp wire: {e}")))
}

/// A dense shard's per-sequence KV cache: either the fixed F32 cache (the
/// byte-identical default) or a TurboQuant-quantized cache (Req 1.3). The
/// enum keeps `ShardLayers::Dense` a single variant while letting a shard
/// choose the cache kind at `Configure` from the negotiated `KVCacheType`.
enum DenseKvCache {
    /// Fixed F32 cache; numerically identical to the pre-quantization path.
    Fixed(KVCache),
    /// TurboQuant-quantized cache; dequantized on read for attention.
    Quant(Box<crate::model::kv_turboquant::TurboQuantKVCache>),
}

impl DenseKvCache {
    /// Build the configured cache kind for `geometry`. `kv_cache_type`
    /// decides fixed vs quantized; the head dim seeds the TurboQuant config.
    /// Both caches are indexed by SHARD-LOCAL layer (0..local_count): the
    /// fixed cache via `k_cache[local_idx]`, the quantized cache via the
    /// `cache_layer_idx` passed to `forward_tq`. So both are sized by the
    /// local layer count from `geometry`.
    fn build(
        geometry: Option<(usize, usize, usize, usize)>,
        kv_cache_type: KVCacheType,
    ) -> Result<Self, Status> {
        let (layers, kv_heads, max_seq, head_dim) =
            geometry.ok_or_else(|| Status::failed_precondition("shard not configured"))?;
        match kv_cache_type.to_tq_config(head_dim) {
            None => Ok(DenseKvCache::Fixed(KVCache::new(
                layers, kv_heads, max_seq, head_dim,
            ))),
            Some(tq) => Ok(DenseKvCache::Quant(Box::new(
                crate::model::kv_turboquant::TurboQuantKVCache::new(
                    layers, kv_heads, max_seq, head_dim, tq,
                ),
            ))),
        }
    }

    fn memory_usage(&self) -> usize {
        match self {
            DenseKvCache::Fixed(c) => c.memory_usage(),
            DenseKvCache::Quant(c) => c.memory_usage(),
        }
    }
}

/// One sequence's attention state on this shard.
struct Sequence<C> {
    /// Tick of the last forward that used it; the eviction key.
    last_used: u64,
    cache: C,
}

/// The sequences a shard holds KV state for, keyed by the coordinator's
/// sequence id. Bounded by `max_sequences`, least recently used out. Typed
/// by cache kind, so a cache can never be paired with the wrong layers.
struct SequenceTable<C> {
    map: HashMap<u64, Sequence<C>>,
    /// Sequences evicted to make room since this table was created; the
    /// number that says whether `max_sequences` is too small.
    evicted: u64,
}

impl<C> SequenceTable<C> {
    fn new() -> Self {
        Self {
            map: HashMap::new(),
            evicted: 0,
        }
    }

    /// The cache for `seq_id` at `position`. Position 0 starts the sequence:
    /// whatever the id held is dropped, a slot is freed if the table is
    /// already at `max_sequences`, and only THEN is the new cache built.
    /// `build` is handed the number of sequences resident at the moment it
    /// runs, which is the only way a caller (or a test) can observe that
    /// ordering.
    ///
    /// Evicting first is what lets a shard sized so that exactly
    /// `max_sequences` device cache sets fit rotate at all -- see the
    /// comment in the body. The cost of the new order is real and is
    /// accepted deliberately: the LRU victim is already dropped by the time
    /// `build` returns `Err`, so an out-of-memory admission loses TWO
    /// sequences, the victim and the arrival. The alternative (build first,
    /// evict only on failure, retry) keeps the victim but needs
    /// `max_sequences + 1` cache sets to exist simultaneously on the happy
    /// path, which is the deadlock this ordering exists to remove; and the
    /// slot the failed admission freed is exactly what makes the client's
    /// retry succeed, rather than failing forever.
    ///
    /// Any other position must find the sequence, or the request fails
    /// rather than continuing on an empty cache.
    fn admit(
        &mut self,
        seq_id: u64,
        position: usize,
        tick: u64,
        max_sequences: usize,
        shard: &str,
        build: impl FnOnce(usize) -> Result<C, Status>,
    ) -> Result<&mut C, Status> {
        if position == 0 {
            // Evict BEFORE building. `build` is cheap for a host-side
            // `KVCache` but on the CUDA shard path it is
            // `take_sequence_cache`, which allocates a whole per-block K/V
            // and DSA-key set on the device -- gigabytes at GLM scale.
            // Building first meant a shard needed `max_sequences + 1` of
            // those sets to rotate at all: size it so exactly
            // `max_sequences` fit and the allocation for sequence
            // `max_sequences + 1` fails, the victim is never evicted
            // because eviction was downstream of a successful build, and
            // every subsequent new sequence fails the same way. Freeing the
            // slot first also halves peak VRAM when a live `seq_id`
            // restarts at position 0 without a preceding Reset.
            self.map.remove(&seq_id);
            if self.map.len() >= max_sequences {
                let (victim, age) = self
                    .map
                    .iter()
                    .min_by_key(|(_, s)| s.last_used)
                    .map(|(id, s)| (*id, tick.saturating_sub(s.last_used)))
                    .expect("non-empty");
                self.map.remove(&victim);
                self.evicted += 1;
                // A victim that forwarded within the last `max_sequences`
                // ticks was live -- that is a session killed by an undersized
                // cap. An older one is a context that went away and aged out.
                if age <= max_sequences as u64 {
                    tracing::error!(
                        "Shard '{shard}': evicted LIVE sequence {victim} (last used {age} \
                         forwards ago) to start {seq_id}; raise max_sequences ({max_sequences})"
                    );
                } else {
                    tracing::info!(
                        "Shard '{shard}': aged out sequence {victim} (idle {age} forwards) \
                         to start {seq_id}"
                    );
                }
            }
            let cache = build(self.map.len())?;
            self.map.insert(
                seq_id,
                Sequence {
                    last_used: tick,
                    cache,
                },
            );
        }
        match self.map.get_mut(&seq_id) {
            Some(seq) => {
                seq.last_used = tick;
                Ok(&mut seq.cache)
            }
            None => Err(Status::not_found(format!(
                "sequence {seq_id} has no KV state on this shard at position {position}: it \
                 never started here at position 0, or it was evicted because more than \
                 max_sequences ({max_sequences}) were in flight"
            ))),
        }
    }

    /// Forget one sequence, or all of them for id 0.
    fn forget(&mut self, seq_id: u64) {
        if seq_id == 0 {
            self.map.clear();
        } else {
            self.map.remove(&seq_id);
        }
    }

    fn memory_used(&self, bytes: impl Fn(&C) -> usize) -> u64 {
        self.map.values().map(|s| bytes(&s.cache) as u64).sum()
    }
}

/// The layers a shard holds, with the per-sequence caches that go with
/// them. Two shapes, because `DeepSeekLayer` (MLA, and with it every model
/// this work is for) is a different type from `TransformerLayer` with a
/// different cache and a different forward. A load replaces the whole
/// variant, so the caches always match the layers by construction.
enum ShardLayers {
    Dense {
        layers: Vec<TransformerLayer>,
        sequences: SequenceTable<DenseKvCache>,
    },
    Mla {
        layers: Vec<crate::model::deepseek::DeepSeekLayer>,
        sequences: SequenceTable<crate::model::deepseek::MlaKvCache>,
    },
    /// `qwen4exp` layers run on the CPU with their own per-sequence state:
    /// the QSA caches and PLE history live in `Qwen4ExpState`, the gated
    /// DeltaNet state in `RecurrentState`. The stage boundary is not the
    /// hidden state but the widened hyper-connection residual
    /// (`hc * hidden_size` f32/token), so this variant's `forward_on` arm
    /// reshapes the wire tensor to/from `[n_embd, hc, T]` around
    /// `qwen4exp_forward_range`. `env` holds the model-wide PLE geometry/table
    /// and RoPE table the range forward needs.
    Qwen4Exp {
        layers: Vec<Qwen4ExpLayer>,
        sequences: SequenceTable<Qwen4ExpSequenceState>,
        env: Box<Qwen4ExpEnvParts>,
    },
    /// MLA layers resident on the device, run through the fused CUDA
    /// forward (`DeepSeekGpuInference::process_hidden_in`) -- the same
    /// engine a single-node `--gpu` run uses, holding this shard's layer
    /// range only. Chosen over `Mla` whenever the shard's backend is CUDA:
    /// driving the CPU layer code through `CudaBackend` re-uploads every
    /// weight per op and is slower than the CPU itself.
    ///
    /// The engine holds the weights, which every sequence shares; the KV and
    /// DSA indexer key caches are per sequence, exactly as on the CPU paths,
    /// and swapped into the engine for the duration of one forward.
    #[cfg(feature = "cuda")]
    MlaGpu {
        gpu: Box<DeepSeekGpuInference>,
        sequences: SequenceTable<GpuSequenceCache>,
    },
}

/// The shard's KV cache is one geometry for K, V and every layer (the wire
/// carries a single head width and KV head count), so a dense layer that
/// differs is refused rather than written past its cache. Unknown geometry
/// (not configured yet) is checked again when the first sequence arrives.
fn check_dense_layers_fit(
    layers: &[crate::model::layers::TransformerLayer],
    kv_geometry: Option<(usize, usize, usize, usize)>,
    shard: &str,
) -> Result<(), Status> {
    let Some((_, cache_kv_heads, _, cache_head_dim)) = kv_geometry else {
        return Ok(());
    };
    if let Some((idx, a)) = layers
        .iter()
        .enumerate()
        .filter_map(|(i, l)| l.attention().map(|a| (i, a)))
        .find(|(_, a)| {
            a.key_length != a.value_length
                || a.key_length != cache_head_dim
                || a.num_kv_heads != cache_kv_heads
        })
    {
        return Err(Status::failed_precondition(format!(
            "shard '{shard}': local layer {idx} ({} KV heads, key width {}, value width {}) \
             does not fit this shard's KV cache ({cache_kv_heads} heads x {cache_head_dim})",
            a.num_kv_heads, a.key_length, a.value_length
        )));
    }
    Ok(())
}

impl ShardLayers {
    fn none() -> Self {
        ShardLayers::Dense {
            layers: Vec::new(),
            sequences: SequenceTable::new(),
        }
    }
    fn len(&self) -> usize {
        match self {
            ShardLayers::Dense { layers, .. } => layers.len(),
            ShardLayers::Mla { layers, .. } => layers.len(),
            ShardLayers::Qwen4Exp { layers, .. } => layers.len(),
            #[cfg(feature = "cuda")]
            ShardLayers::MlaGpu { gpu, .. } => gpu.device_block_count(),
        }
    }
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn sequences_live(&self) -> usize {
        match self {
            ShardLayers::Dense { sequences, .. } => sequences.map.len(),
            ShardLayers::Mla { sequences, .. } => sequences.map.len(),
            ShardLayers::Qwen4Exp { sequences, .. } => sequences.map.len(),
            #[cfg(feature = "cuda")]
            ShardLayers::MlaGpu { sequences, .. } => sequences.map.len(),
        }
    }
    fn sequences_evicted(&self) -> u64 {
        match self {
            ShardLayers::Dense { sequences, .. } => sequences.evicted,
            ShardLayers::Mla { sequences, .. } => sequences.evicted,
            ShardLayers::Qwen4Exp { sequences, .. } => sequences.evicted,
            #[cfg(feature = "cuda")]
            ShardLayers::MlaGpu { sequences, .. } => sequences.evicted,
        }
    }
    fn forget(&mut self, seq_id: u64) {
        match self {
            ShardLayers::Dense { sequences, .. } => sequences.forget(seq_id),
            ShardLayers::Mla { sequences, .. } => sequences.forget(seq_id),
            // Dropping the slot drops the whole `Qwen4ExpSequenceState` with
            // it -- QSA caches, PLE history and DeltaNet recurrent state -- so
            // a forgotten sequence releases every byte it held and a later
            // `max_sequences` count does not include it.
            ShardLayers::Qwen4Exp { sequences, .. } => sequences.forget(seq_id),
            // Dropping the slot frees its device buffers, so a released
            // sequence gives its VRAM back rather than pinning a cache the
            // coordinator will never ask about again.
            #[cfg(feature = "cuda")]
            ShardLayers::MlaGpu { sequences, .. } => sequences.forget(seq_id),
        }
    }
    fn memory_used(&self) -> u64 {
        match self {
            ShardLayers::Dense { sequences, .. } => {
                sequences.memory_used(DenseKvCache::memory_usage)
            }
            ShardLayers::Mla { sequences, .. } => sequences.memory_used(|c| c.memory_usage()),
            ShardLayers::Qwen4Exp { sequences, .. } => {
                sequences.memory_used(Qwen4ExpSequenceState::memory_usage)
            }
            #[cfg(feature = "cuda")]
            ShardLayers::MlaGpu { sequences, .. } => {
                sequences.memory_used(GpuSequenceCache::memory_usage)
            }
        }
    }
}

/// What a local load produced, handed from the blocking task back to the
/// state lock. Constructed once per load and consumed immediately, so the
/// variant size difference clippy flags is irrelevant here.
#[allow(clippy::large_enum_variant)]
enum Loaded {
    Dense {
        layers: Vec<TransformerLayer>,
        config: ModelConfig,
    },
    Mla {
        layers: Vec<crate::model::deepseek::DeepSeekLayer>,
        top_k: Option<usize>,
        config: ModelConfig,
    },
    Qwen4Exp {
        layers: Vec<Qwen4ExpLayer>,
        env: Box<Qwen4ExpEnvParts>,
        config: ModelConfig,
        /// The per-op CUDA backend carrying this range's uploaded matmul
        /// weights, when the shard selected CUDA and the upload succeeded.
        /// `None` means the shard keeps the CPU backend (upload not
        /// requested, not compiled, or failed) — a load never fails on GPU.
        backend: Option<Arc<dyn Backend>>,
    },
    #[cfg(feature = "cuda")]
    MlaGpu {
        gpu: Box<DeepSeekGpuInference>,
        config: ModelConfig,
    },
}

/// Internal state of a shard server, protected by a mutex for concurrent access.
struct ShardState {
    /// Layers assigned to this shard, with their per-sequence caches
    layers: ShardLayers,
    /// Cap on sequences holding KV state at once
    max_sequences: usize,
    /// Advances once per forward; stamps `Sequence::last_used`.
    tick: u64,
    /// DSA top-k in force; `None` = dense attention on every layer
    dsa_top_k: Option<usize>,
    /// A `LoadLocal` is in flight. A second load on the same node would run
    /// concurrently -- `spawn_blocking` cannot be cancelled -- and double the
    /// peak memory; it is refused instead.
    loading: bool,
    /// Dense KV geometry from `Configure`, so the cache can be allocated when
    /// (and only if) dense layers are actually loaded.
    kv_geometry: Option<(usize, usize, usize, usize)>,
    /// Computation backend (CPU or GPU)
    backend: Arc<dyn Backend>,
    /// Layer range this shard is responsible for
    layer_range: Range<usize>,
    /// Model configuration (set during Configure)
    model_config: Option<ModelConfig>,
    /// The coordinator's planned architecture code (set during Configure from
    /// `ConfigureRequest.architecture_code`). The layers a shard builds are
    /// architecture-specific, and `Configure` carries only flat dimensions, so
    /// this is the identity the streamed `LoadLayers` path gates on.
    /// [`super::arch_code::UNSPECIFIED`] when the coordinator sent nothing
    /// (an older peer) or the generic path handles the model.
    architecture_code: u32,
    /// Whether configuration has been received
    configured: bool,
    /// Precision hidden states take on the wire, negotiated at `Configure`.
    /// Incoming hidden states are decoded to F32 for compute; the response is
    /// re-encoded to this same precision. Default F32 = byte-identical wire.
    wire_dtype: super::tensor_transfer::WireDtype,
    /// KV-cache quantization for dense layers, negotiated at `Configure`.
    /// Default `F32` = the fixed unquantized cache (byte-identical). A
    /// quantized type is only accepted when the backend supports it (CPU in
    /// this tier); otherwise `Configure` refuses.
    kv_cache_type: KVCacheType,
}

/// A gRPC shard server that participates in distributed pipeline-parallel inference.
pub struct ShardServer {
    state: Arc<Mutex<ShardState>>,
    name: String,
    use_gpu: bool,
}

/// Select the best available GPU backend for this shard node.
///
/// Priority: CUDA > Metal > DX12 > Vulkan > CPU fallback.
/// Unlike `Engine::select_gpu_backend`, this doesn't need a `LlamaModel`
/// reference since shard nodes receive layers over gRPC, not from a local
/// GGUF file. GPU weight preloading (e.g. CUDA `load_model_weights`) is
/// skipped — the per-op compute path is used instead.
#[allow(unused_variables)]
fn select_shard_gpu_backend() -> Arc<dyn Backend> {
    #[cfg(feature = "cuda")]
    {
        match crate::backend::cuda::CudaBackend::new() {
            Ok(cuda) => {
                tracing::info!("Shard using CUDA backend: {}", cuda.device_name());
                return Arc::new(cuda);
            }
            Err(e) => {
                tracing::info!("CUDA not available on shard ({}), trying Metal...", e);
            }
        }
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        match crate::backend::metal::MetalBackend::new() {
            Ok(metal) => {
                tracing::info!("Shard using Metal backend: {}", metal.device_name());
                return Arc::new(metal);
            }
            Err(e) => {
                tracing::info!("Metal not available on shard ({}), trying DX12...", e);
            }
        }
    }

    #[cfg(all(feature = "dx12", target_os = "windows"))]
    {
        match crate::backend::dx12::Dx12Backend::new() {
            Ok(dx12) => {
                tracing::info!("Shard using DX12 backend: {}", dx12.device_name());
                return Arc::new(dx12);
            }
            Err(e) => {
                tracing::info!("DX12 not available on shard ({}), trying Vulkan...", e);
            }
        }
    }

    #[cfg(feature = "vulkan")]
    {
        match crate::backend::vulkan::VulkanBackend::new() {
            Ok(vk) => {
                tracing::info!("Shard using Vulkan backend: {}", vk.device_name());
                return Arc::new(vk);
            }
            Err(e) => {
                tracing::warn!("Vulkan not available on shard ({}), falling back to CPU", e);
            }
        }
    }

    tracing::info!("Shard using CPU backend");
    Arc::new(crate::backend::cpu::CpuBackend::new())
}

/// Build the per-op CUDA backend for a `qwen4exp` shard, uploading only the
/// layer range it owns.
///
/// Returns `None` — never an error — when CUDA was not selected, is not
/// compiled in, or init/upload fails. The caller installs the CPU backend in
/// that case, so a GPU problem degrades the shard to CPU rather than failing
/// the load. The fused `qwen4exp` engine consumes a whole assembled model, so
/// there is no fused tier for a layer range: the CPU forward is driven through
/// this backend, whose `vec_mat`/`vec_mat_q` resolve the range's weights by
/// tensor name.
#[cfg(feature = "cuda")]
fn qwen4exp_shard_gpu_backend(
    layers: &[Qwen4ExpLayer],
    cuda_selected: bool,
) -> Option<Arc<dyn Backend>> {
    if !cuda_selected || layers.is_empty() {
        return None;
    }
    let mut cuda = match crate::backend::cuda::CudaBackend::new() {
        Ok(b) => b,
        Err(e) => {
            tracing::warn!("qwen4exp shard CUDA init failed ({e}); falling back to CPU");
            return None;
        }
    };
    match cuda.load_qwen4exp_layer_weights(layers) {
        Ok(()) => {
            tracing::info!(
                "Shard qwen4exp layers uploaded to CUDA (per-op path, {} layers)",
                layers.len()
            );
            Some(Arc::new(cuda))
        }
        Err(e) => {
            tracing::warn!("qwen4exp shard CUDA weight upload failed ({e}); falling back to CPU");
            None
        }
    }
}

/// Non-CUDA build: there is no per-op device backend to upload to, so the
/// shard stays on whatever `Backend` `Configure` selected (CPU in practice).
#[cfg(not(feature = "cuda"))]
fn qwen4exp_shard_gpu_backend(
    _layers: &[Qwen4ExpLayer],
    _cuda_selected: bool,
) -> Option<Arc<dyn Backend>> {
    None
}

impl ShardServer {
    /// Create a new shard server.
    pub fn new(name: impl Into<String>, use_gpu: bool) -> Self {
        let backend: Arc<dyn Backend> = Arc::new(crate::backend::cpu::CpuBackend::new());

        Self {
            state: Arc::new(Mutex::new(ShardState {
                layers: ShardLayers::none(),
                max_sequences: 1,
                tick: 0,
                dsa_top_k: None,
                loading: false,
                kv_geometry: None,
                backend,
                layer_range: 0..0,
                model_config: None,
                architecture_code: super::arch_code::UNSPECIFIED,
                configured: false,
                wire_dtype: super::tensor_transfer::WireDtype::F32,
                kv_cache_type: KVCacheType::F32,
            })),
            name: name.into(),
            use_gpu,
        }
    }

    /// Convert into a tonic service for serving.
    pub fn into_service(self) -> ShardServiceServer<Self> {
        // A prefill carries [T, hidden] f32 -- tens of MB for a long prompt on
        // a 6144-wide model. tonic's 4 MB default would reject it.
        ShardServiceServer::new(self)
            .max_decoding_message_size(256 * 1024 * 1024)
            .max_encoding_message_size(256 * 1024 * 1024)
    }

    /// Start the shard server on the given address.
    pub async fn serve(
        self,
        addr: impl Into<std::net::SocketAddr>,
    ) -> Result<(), tonic::transport::Error> {
        let addr = addr.into();
        tracing::info!("Shard '{}' listening on {}", self.name, addr);

        tonic::transport::Server::builder()
            .add_service(self.into_service())
            .serve(addr)
            .await
    }

    /// Serve on an already-bound listener. Binding first and serving second
    /// is how a caller holds a port from the moment it picks it: `serve` on a
    /// port chosen earlier races anyone else choosing ports in the meantime,
    /// and a shard that lost that race silently serves nobody while a
    /// coordinator talks to whoever won.
    pub async fn serve_on(
        self,
        listener: tokio::net::TcpListener,
    ) -> Result<(), tonic::transport::Error> {
        if let Ok(addr) = listener.local_addr() {
            tracing::info!("Shard '{}' listening on {}", self.name, addr);
        }
        tonic::transport::Server::builder()
            .add_service(self.into_service())
            .serve_with_incoming(tonic::transport::server::TcpIncoming::from(listener))
            .await
    }
}

/// Reconstruct a `TransformerLayer` from streamed tensor data.
fn build_layer_from_tensors(
    layer_idx: usize,
    tensors: &std::collections::HashMap<String, Tensor>,
    config: &ModelConfig,
) -> Result<TransformerLayer, Status> {
    // Every name looked up -- present or not -- is recorded, so the
    // "unplaced tensor" check below is derived from what this function
    // actually consumes rather than from a second list that could drift.
    let consumed = std::cell::RefCell::new(std::collections::HashSet::new());
    let get = |name: &str| -> Result<Tensor, Status> {
        consumed.borrow_mut().insert(name.to_string());
        tensors
            .get(name)
            .cloned()
            .ok_or_else(|| Status::invalid_argument(format!("missing tensor: {}", name)))
    };
    let get_opt = |name: &str| -> Option<Tensor> {
        consumed.borrow_mut().insert(name.to_string());
        tensors.get(name).cloned()
    };

    // Attention norm
    let attn_norm = NormLayer::RMS(
        RMSNorm::new(get("attn_norm.weight")?, config.norm_eps)
            .map_err(|e| Status::internal(format!("failed to build attn_norm: {}", e)))?,
    );

    // Attention projections
    let wq = Linear::new(get("attn_q.weight")?, get_opt("attn_q.bias"))
        .map_err(|e| Status::internal(format!("failed to build wq: {}", e)))?;
    let wk = Linear::new(get("attn_k.weight")?, get_opt("attn_k.bias"))
        .map_err(|e| Status::internal(format!("failed to build wk: {}", e)))?;
    let wv = Linear::new(get("attn_v.weight")?, get_opt("attn_v.bias"))
        .map_err(|e| Status::internal(format!("failed to build wv: {}", e)))?;
    let wo = Linear::new(get("attn_output.weight")?, get_opt("attn_output.bias"))
        .map_err(|e| Status::internal(format!("failed to build wo: {}", e)))?;

    let use_neox_rope = matches!(config.rope_config.rope_type, RopeType::NeoX);
    let attention = Attention::with_rope_type(
        wq,
        wk,
        wv,
        wo,
        config.num_heads,
        config.num_kv_heads,
        config.head_dim,
        use_neox_rope,
    );

    // FFN norm
    let ffn_norm = NormLayer::RMS(
        RMSNorm::new(get("ffn_norm.weight")?, config.norm_eps)
            .map_err(|e| Status::internal(format!("failed to build ffn_norm: {}", e)))?,
    );

    // Feed-forward
    let w_gate = Linear::new(get("ffn_gate.weight")?, None)
        .map_err(|e| Status::internal(format!("failed to build ffn_gate: {}", e)))?;
    let w_up = Linear::new(get("ffn_up.weight")?, None)
        .map_err(|e| Status::internal(format!("failed to build ffn_up: {}", e)))?;
    let w_down = Linear::new(get("ffn_down.weight")?, None)
        .map_err(|e| Status::internal(format!("failed to build ffn_down: {}", e)))?;

    let ffn = FeedForward::new(w_gate, w_up, w_down);

    // Every tensor the coordinator sent must have been placed. A name this
    // function does not consume is a weight that silently never reaches the
    // model, which is indistinguishable from never having been sent -- and
    // the whole class of bug this protocol has to be immune to before it can
    // carry MoE, MLA or DSA layers, where a dropped expert tensor changes the
    // output without changing anything observable at load time.
    //
    // Refusing here rather than warning: a shard that has silently discarded
    // a weight is not serving the model the operator asked for, and a
    // multi-hour run should not start.
    let consumed = consumed.into_inner();
    let unplaced: Vec<&str> = tensors
        .keys()
        .map(|k| k.as_str())
        .filter(|k| !consumed.contains(*k))
        .collect();
    if !unplaced.is_empty() {
        let mut names: Vec<&str> = unplaced;
        names.sort_unstable();
        return Err(Status::invalid_argument(format!(
            "layer carries {} tensor(s) this shard cannot place: {}. Every \
             weight must be consumed or the model served here is not the model \
             that was sent",
            names.len(),
            names.join(", ")
        )));
    }

    Ok(TransformerLayer {
        attn_norm,
        attn_layer: AttentionLayer::FullAttention(attention),
        post_attn_norm: None,
        ffn_norm,
        ffn_layer: FfnLayer::Dense(ffn),
        post_ffn_norm: None,
        layer_idx,
        use_parallel_residual: false,
        rope_freq_base_override: 0.0,
        plie_inp_gate: None,
        plie_proj: None,
        plie_post_norm: None,
        layer_output_scale: None,
    })
}

/// A stage's output rows and the per-row DSA selections for the next stage.
type StageOutput = (Tensor, Vec<Option<Vec<u32>>>);

/// The whole of a forward, run on a blocking thread with the state guard.
fn forward_on(
    mut state: tokio::sync::OwnedMutexGuard<ShardState>,
    shard: &str,
    hidden: Tensor,
    req: &ForwardRequest,
) -> Result<StageOutput, Status> {
    if state.layers.is_empty() {
        return Err(Status::failed_precondition("no layers loaded"));
    }
    let config = state
        .model_config
        .clone()
        .ok_or_else(|| Status::failed_precondition("shard not configured"))?;

    // The wire decides nothing about shape: [hidden] or [T, hidden], exactly
    // this model's stage-boundary width, at least one row, inside the
    // configured context. Anything else is rejected before it can index a
    // cache or panic a split. The width is `hidden_size` for every
    // architecture but `qwen4exp`, whose inter-layer state is the widened
    // hyper-connection residual (`hc * hidden_size`).
    let shape = hidden.shape();
    if shape.is_empty() || shape.len() > 2 {
        return Err(Status::invalid_argument(format!(
            "hidden_state must be [hidden] or [T, hidden], got {shape:?}"
        )));
    }
    let width = shape[shape.len() - 1];
    let expected_width = super::wire_element_width(&config);
    if width != expected_width {
        return Err(Status::invalid_argument(format!(
            "hidden_state width {width} but this shard's model is {expected_width} wide"
        )));
    }
    let rows = if shape.len() == 2 { shape[0] } else { 1 };
    if rows == 0 {
        return Err(Status::invalid_argument("hidden_state has no rows"));
    }
    let position = req.position as usize;
    let end = position
        .checked_add(rows)
        .ok_or_else(|| Status::invalid_argument("position + rows overflows"))?;
    if end > config.max_seq_len {
        return Err(Status::invalid_argument(format!(
            "rows {position}..{end} exceed the configured context of {}",
            config.max_seq_len
        )));
    }
    // Per-row DSA selections from the previous stage; none at all means
    // none in force on any row.
    let mut carried: Vec<Option<Vec<u32>>> = if req.row_selections.is_empty() {
        vec![None; rows]
    } else if req.row_selections.len() != rows {
        return Err(Status::invalid_argument(format!(
            "{} row_selections for {rows} hidden rows",
            req.row_selections.len()
        )));
    } else {
        selections_from_proto(req.row_selections.clone())
    };

    let seq_id = req.sequence_id;
    state.tick += 1;
    let ShardState {
        ref mut layers,
        ref backend,
        dsa_top_k,
        layer_range: ref range,
        kv_geometry,
        max_sequences,
        tick,
        kv_cache_type,
        ..
    } = *state;
    let freq_base = config.rope_config.freq_base;
    let freq_scale = config.rope_config.freq_scale;

    // Split lazily per arm: the qwen4exp arm builds its own rows from a
    // reversed transpose and never reads the wire rows, so splitting up front
    // would be T wasted allocations on every forward.
    let mut row_tensors;
    match layers {
        ShardLayers::Dense { layers, sequences } => {
            check_dense_layers_fit(layers, kv_geometry, shard)?;
            // Refuse before admitting a TurboQuant cache for layers it would
            // mis-compute, rather than mid-forward.
            if kv_cache_type.is_turboquant() {
                // Unknown geometry means the shard is not configured yet;
                // refuse rather than check against a guessed cache.
                let (_, kv_heads, max_seq, head_dim) = kv_geometry
                    .ok_or_else(|| Status::failed_precondition("shard not configured"))?;
                if let Some((idx, reason)) = layers.iter().enumerate().find_map(|(i, l)| {
                    l.attention()
                        .and_then(|a| a.turboquant_unsupported(max_seq, head_dim, kv_heads))
                        .map(|r| (i, r))
                }) {
                    return Err(Status::failed_precondition(format!(
                        "shard '{shard}': TurboQuant KV does not support {reason} (local layer {idx})"
                    )));
                }
            }
            row_tensors = split_rows(&hidden, width)?;
            let kv_cache = sequences.admit(seq_id, position, tick, max_sequences, shard, |_| {
                DenseKvCache::build(kv_geometry, kv_cache_type)
            })?;
            // Per row, layer-major. `TransformerLayer::forward` on a
            // [T, hidden] input runs the FFN for the LAST row only and
            // returns one row -- the single-node prefill shortcut, valid
            // when only final logits are wanted. Between pipeline stages
            // every row must travel on, so rows are run one at a time at
            // their own positions. Causality holds: row t writes its KV at
            // position+t before row t+1 attends.
            match kv_cache {
                DenseKvCache::Fixed(kv_cache) => {
                    for (local_idx, layer) in layers.iter().enumerate() {
                        for (t, row) in row_tensors.iter_mut().enumerate() {
                            *row = layer
                                .forward(
                                    row,
                                    &mut kv_cache.k_cache[local_idx],
                                    &mut kv_cache.v_cache[local_idx],
                                    position + t,
                                    freq_base,
                                    freq_scale,
                                    backend.as_ref(),
                                    None,
                                    None,  // PLIE not supported in distributed shard path
                                    false, // skip_kv: shards always update their local KV cache
                                )
                                .map_err(|e| {
                                    Status::internal(format!(
                                        "forward failed at layer {}, row {t}: {}",
                                        layer.layer_idx, e
                                    ))
                                })?;
                        }
                    }
                    kv_cache.seq_len = end;
                }
                DenseKvCache::Quant(tq_cache) => {
                    // TurboQuant path: attention runs inside the cache
                    // (compress on write, dequantize on read), exactly as the
                    // single-node engine's `forward_tq`. `forward_tq` still
                    // takes two `&mut Tensor` cache placeholders it ignores;
                    // hand it throwaway 1-element tensors.
                    //
                    // POSITION-MAJOR, not layer-major: `TurboQuantKVCache`
                    // appends one entry per `write_kv` and advances its shared
                    // `seq_len` on local layer 0, and `attention_head` reads
                    // `k_entries[..seq_len]`. A layer-major loop would drive
                    // seq_len to T after layer 0's T rows, then have layer 1
                    // read T entries when it has written only one -- an
                    // out-of-range slice. Feeding each position through every
                    // layer before the next keeps every layer's entry count in
                    // step with seq_len. (Causality holds either way; the fixed
                    // arm above is layer-major only because its per-layer
                    // Tensor cache indexes by absolute position.)
                    let mut dummy_k = Tensor::zeros(vec![1], crate::tensor::DType::F32);
                    let mut dummy_v = Tensor::zeros(vec![1], crate::tensor::DType::F32);
                    for (t, row) in row_tensors.iter_mut().enumerate() {
                        for (local_idx, layer) in layers.iter().enumerate() {
                            *row = layer
                                .forward_tq(
                                    row,
                                    tq_cache,
                                    local_idx,
                                    &mut dummy_k,
                                    &mut dummy_v,
                                    position + t,
                                    freq_base,
                                    freq_scale,
                                    backend.as_ref(),
                                    None,
                                    None, // PLIE not supported in distributed shard path
                                )
                                .map_err(|e| {
                                    Status::internal(format!(
                                        "turboquant forward failed at layer {} \
                                         (local {local_idx}), row {t}: {}",
                                        layer.layer_idx, e
                                    ))
                                })?;
                        }
                    }
                    // seq_len is advanced inside write_kv (on layer 0); nothing
                    // to set here. Guard the invariant so a future refactor that
                    // breaks the per-layer append order is caught loudly.
                    debug_assert_eq!(
                        tq_cache.seq_len(),
                        end,
                        "turboquant cache seq_len should track position+rows"
                    );
                }
            }
        }
        ShardLayers::Mla { layers, sequences } => {
            row_tensors = split_rows(&hidden, width)?;
            let cache = sequences.admit(seq_id, position, tick, max_sequences, shard, |_| {
                Ok(crate::model::deepseek::mla_cache_for_layers(
                    layers,
                    range.start,
                    &config,
                ))
            })?;
            let crate::model::deepseek::MlaKvCache {
                k_cache,
                v_cache,
                dsa_key_cache,
                dsa_scratch,
                ..
            } = cache;
            // Layer-major over the rows: every row goes through layer L
            // before any row reaches L+1. The MLA path is per position, so
            // this costs nothing in compute, and it means a layer's experts
            // are fetched for all T prompt tokens back to back -- one pass
            // over the LRU per layer instead of T -- which is where a
            // streamed prefill's time goes. Causality holds because row t
            // writes its KV slot at position+t before row t+1 attends.
            for (local_idx, layer) in layers.iter().enumerate() {
                let abs_idx = range.start + local_idx;
                for (t, row) in row_tensors.iter_mut().enumerate() {
                    crate::model::deepseek::forward_deepseek_layer_gated(
                        layer,
                        row,
                        &mut k_cache[local_idx],
                        &mut v_cache[local_idx],
                        &mut dsa_key_cache[local_idx],
                        dsa_scratch,
                        position + t,
                        backend.as_ref(),
                        &config,
                        abs_idx,
                        dsa_top_k,
                        &mut carried[t],
                    )
                    .map_err(|e| {
                        Status::internal(format!("forward failed at layer {abs_idx}, row {t}: {e}"))
                    })?;
                }
                // Router lookahead on the whole batch: warm the union of the
                // next layer's predicted experts across every row while its
                // attention computes. No-op unless the store is in Lookahead.
                // Speculative, so a failure here is logged, never fatal --
                // but logged, or a lookahead that never fires looks exactly
                // like the I/O stall it exists to hide.
                if let Some(next) = layers.get(local_idx + 1) {
                    match join_rows(&row_tensors, width) {
                        Ok(batch) => crate::model::deepseek::lookahead_prefetch(
                            next,
                            &batch,
                            backend.as_ref(),
                        ),
                        Err(e) => tracing::debug!(
                            "Shard '{shard}': lookahead skipped after layer {abs_idx}: {e}"
                        ),
                    }
                }
            }
            cache.seq_len = end;
        }
        ShardLayers::Qwen4Exp {
            layers,
            sequences,
            env,
        } => {
            let qe = config.qwen4exp.as_ref().ok_or_else(|| {
                Status::failed_precondition("qwen4exp shard without a qwen4exp config")
            })?;
            let n_embd = config.hidden_size;
            let hc = qe.hc_count;
            let seq = sequences.admit(seq_id, position, tick, max_sequences, shard, |_| {
                Qwen4ExpSequenceState::for_layers(
                    layers,
                    &config,
                    hc,
                    qe.ple_conv_kernel,
                    env.ple_geometry.ngram_size,
                )
                .map_err(|e| Status::internal(format!("qwen4exp sequence state: {e}")))
            })?;
            // A forward that died partway wrote some of this sequence's QSA
            // and PLE caches and its DeltaNet recurrence but only commits
            // `ple_tokens` on success, so continuing would re-apply the aborted
            // attempt's updates. `aborted` is the honest code: the state is
            // gone and the coordinator must restart the sequence at position
            // 0, which `admit` rebuilds fresh. Mirrors the fused GPU arm.
            if seq.is_poisoned() {
                return Err(Status::aborted(format!(
                    "sequence {seq_id}'s qwen4exp state on layers {}..{} is inconsistent \
                     after a failed forward; restart the sequence at position 0",
                    range.start, range.end
                )));
            }
            // The chunk's own token ids, one per row. `Qwen4ExpState` appends
            // them to its per-sequence PLE history, so only the current chunk
            // travels the wire -- the accumulated n-gram window stays on the
            // shard that owns the layer.
            if req.tokens.len() != rows {
                return Err(Status::invalid_argument(format!(
                    "{} tokens for {rows} hidden rows",
                    req.tokens.len()
                )));
            }
            let residual = qwen4exp_wire_to_residual(&hidden, n_embd, hc, rows)?;
            // One call over the whole chunk: `qwen4exp_forward_range` runs each
            // row at its own position, exactly as the single-node forward
            // does, so causality holds across the rows.
            let fwd_env = env.env();
            let out = match qwen4exp_forward_range(
                &fwd_env,
                layers,
                &req.tokens,
                position,
                residual,
                &mut seq.qwen4exp,
                &mut seq.recurrent,
                backend.as_ref(),
            ) {
                Ok(out) => out,
                Err(e) => {
                    // The caches and recurrence may hold a partial write; a
                    // retry must rebuild rather than resume over it. The
                    // poison bit is never cleared here: the `is_poisoned`
                    // guard above refuses the next forward, and only a
                    // rebuild at position 0 (or `reset`) starts clean again.
                    seq.poison();
                    return Err(Status::internal(format!(
                        "qwen4exp forward failed at layers {}..{}: {e}",
                        range.start, range.end
                    )));
                }
            };
            let widened = qwen4exp_residual_to_wire(&out, n_embd, hc, rows)?;
            row_tensors = split_rows(&widened, width)?;
        }
        // The fused device path. Unlike the arms above it does NOT run
        // row by row: the engine's kernels are batched over rows and it
        // takes the whole `[T, hidden]` block, so `row_tensors` is rebuilt
        // from what comes back rather than mutated in place.
        #[cfg(feature = "cuda")]
        ShardLayers::MlaGpu { gpu, sequences } => {
            let cache = sequences.admit(seq_id, position, tick, max_sequences, shard, |_| {
                gpu.take_sequence_cache().map_err(|e| {
                    Status::resource_exhausted(format!(
                        "no device KV state for sequence {seq_id} on layers {}..{}: {e}",
                        range.start, range.end
                    ))
                })
            })?;
            // A forward that died partway wrote some of this sequence's KV
            // and left `seq_len` pointing before it, so continuing would
            // attend over a mix of two attempts' keys and answer plausibly
            // but wrongly. `aborted` is the honest code: the sequence's
            // state is gone and the coordinator must restart it at position
            // 0 (or `Reset` it), which drops this cache for a fresh one.
            if cache.is_poisoned() {
                return Err(Status::aborted(format!(
                    "sequence {seq_id}'s GPU KV state on layers {}..{} is inconsistent after a \
                     failed forward; restart the sequence at position 0",
                    range.start, range.end
                )));
            }
            let flat = hidden
                .as_f32()
                .map_err(|e| Status::invalid_argument(format!("hidden must be f32: {e}")))?;
            let (out, carried_out) = gpu
                .process_hidden_in(cache, flat, position, &carried)
                .map_err(|e| {
                    Status::internal(format!(
                        "fused GPU forward failed at layers {}..{}: {e}",
                        range.start, range.end
                    ))
                })?;
            if out.len() != rows * width {
                return Err(Status::internal(format!(
                    "fused GPU forward returned {} values for {rows} rows of {width}",
                    out.len()
                )));
            }
            row_tensors = out
                .chunks_exact(width)
                .map(|r| Tensor::from_f32(r, vec![width]))
                .collect::<Result<_, _>>()
                .map_err(|e| Status::internal(format!("row tensor: {e}")))?;
            carried = carried_out;
        }
    }
    let hidden = join_rows(&row_tensors, width)?;
    Ok((hidden, carried))
}

#[tonic::async_trait]
impl ShardService for ShardServer {
    async fn configure(
        &self,
        request: Request<ConfigureRequest>,
    ) -> Result<Response<ConfigureResponse>, Status> {
        let req = request.into_inner();
        // Refuse a coordinator speaking another protocol before touching any
        // state. proto3 would let it through with default-valued fields and
        // the shard would compute a different model than it was asked for.
        if req.protocol_version != super::PROTOCOL_VERSION {
            return Err(Status::failed_precondition(format!(
                "coordinator speaks distributed protocol {} but this shard speaks {}; \
                 upgrade the coordinator (mixed versions would produce wrong output)",
                req.protocol_version,
                super::PROTOCOL_VERSION
            )));
        }
        // Decode the negotiated wire precision before touching state: an
        // unrecognized value is a loud configuration error, not a silent
        // fall back to F32. The `protocol_version` guard above guarantees a
        // peer that does not set this field at all is already refused.
        let wire_dtype = super::tensor_transfer::WireDtype::from_u32(req.wire_dtype)
            .map_err(|e| Status::invalid_argument(e.to_string()))?;
        let mut state = self.state.lock().await;
        state.wire_dtype = wire_dtype;

        let rope_config = RopeConfig {
            freq_base: req.rope_freq_base,
            freq_scale: req.rope_freq_scale,
            n_dims: req.head_dim as usize,
            scaling_type: RopeScalingType::None,
            original_max_position_embeddings: req.max_seq_len as usize,
            rope_type: if req.use_neox_rope {
                RopeType::NeoX
            } else {
                RopeType::Normal
            },
            mrope_sections: None,
            // YaRN fields are irrelevant for a distributed shard (RopeScalingType::None);
            // take their defaults so this construction stays in sync with RopeConfig's
            // fields without hardcoding the YaRN values here.
            ..RopeConfig::default()
        };

        let model_config = ModelConfig {
            vocab_size: 0, // Not needed on shard
            hidden_size: req.hidden_size as usize,
            intermediate_size: req.intermediate_size as usize,
            num_layers: req.num_layers as usize,
            num_heads: req.num_heads as usize,
            num_kv_heads: req.num_kv_heads as usize,
            head_dim: req.head_dim as usize,
            max_seq_len: req.max_seq_len as usize,
            norm_eps: req.norm_eps,
            rope_config,
            ..Default::default()
        };

        // Initialize KV cache for assigned layers
        if req.layer_end <= req.layer_start {
            return Err(Status::invalid_argument(format!(
                "layer range {}..{} is empty or inverted",
                req.layer_start, req.layer_end
            )));
        }
        let layer_count = (req.layer_end - req.layer_start) as usize;
        let max_seq = req.max_seq_len as usize;

        // A re-Configure describes a NEW assignment. Anything loaded for the
        // old one -- layers, caches, DSA state -- must go, or a failed follow-up
        // load leaves stale layers bound to new absolute indices.
        state.layers = ShardLayers::none();
        state.max_sequences = (req.max_sequences as usize).max(1);
        state.dsa_top_k = None;
        // Remember the geometry; allocate when dense layers arrive. Allocating
        // here sized a multi-GiB cache before the layer kind was known, and an
        // MLA load never used it.
        state.kv_geometry = Some((
            layer_count,
            req.num_kv_heads as usize,
            max_seq,
            req.head_dim as usize,
        ));

        // Select backend: GPU if both the shard and the coordinator request it
        let backend: Arc<dyn Backend> = if self.use_gpu && req.use_gpu {
            select_shard_gpu_backend()
        } else {
            tracing::info!(
                "Shard '{}' using CPU backend (GPU not requested)",
                self.name
            );
            Arc::new(crate::backend::cpu::CpuBackend::new())
        };

        let backend_name = backend.name().to_string();

        // Decode the negotiated KV-cache quantization. Validate it against the
        // selected backend HERE and refuse loudly on an unsupported combination
        // (Req 1.3.5) rather than discovering it mid-inference. This tier
        // supports TurboQuant only on the CPU dense path; a GPU shard keeps its
        // resident F32/compressed caches and refuses a TurboQuant request.
        let kv_cache_type = KVCacheType::from_wire(req.kv_cache_type, req.kv_cache_bits)
            .map_err(Status::invalid_argument)?;
        if kv_cache_type.is_turboquant() && backend_name != "cpu" {
            return Err(Status::failed_precondition(format!(
                "shard '{}' selected the {backend_name} backend, which does not support \
                 TurboQuant KV-cache quantization; only the CPU dense path does in this \
                 release (configure with kv_cache_type f32, or run this shard on CPU)",
                self.name
            )));
        }
        state.kv_cache_type = kv_cache_type;

        state.model_config = Some(model_config);
        state.architecture_code = req.architecture_code;
        state.backend = backend;
        state.layer_range = (req.layer_start as usize)..(req.layer_end as usize);
        state.configured = true;

        tracing::info!(
            "Shard '{}' configured: layers {}..{}, backend: {}",
            self.name,
            req.layer_start,
            req.layer_end,
            backend_name
        );

        Ok(Response::new(ConfigureResponse {
            success: true,
            message: format!(
                "Configured for layers {}..{} with {} backend",
                req.layer_start, req.layer_end, backend_name
            ),
            backend_name,
            protocol_version: super::PROTOCOL_VERSION,
        }))
    }

    async fn load_layers(
        &self,
        request: Request<Streaming<LayerData>>,
    ) -> Result<Response<LoadResponse>, Status> {
        let mut stream = request.into_inner();
        let mut layers_loaded = 0u32;

        let mut state = self.state.lock().await;
        if !state.configured {
            return Err(Status::failed_precondition(
                "shard must be configured before loading layers",
            ));
        }

        // A `qwen4exp` shard is only ever built by `LoadLocal`, from its own
        // checkpoint: its layers are not `TransformerLayer`s and the wire
        // carries neither MoE experts nor QK-norm. Refuse the streamed path
        // by name here rather than letting a generic layer build fail
        // obscurely (or, worse, build something that loads and computes a
        // different model).
        if state.architecture_code == super::arch_code::QWEN4EXP {
            reject_qwen4exp_distributed(crate::model::Architecture::Qwen4Exp)?;
        }
        // A LoadLayers call REPLACES this shard's layers; it does not add to
        // them. Without this, a retry -- which the coordinator is free to do
        // after a transport error, and which a fault-recovery path would do
        // deliberately -- appends a second copy of every layer.
        // `sort_by_key` then interleaves the duplicates and `forward` runs
        // each layer twice against a KV cache sized for one pass: silently
        // doubled computation and wrong output, with `layers_loaded`
        // reporting a plausible number.
        let mut built: Vec<TransformerLayer> = Vec::new();

        while let Some(layer_data) = stream
            .message()
            .await
            .map_err(|e| Status::internal(format!("stream error: {}", e)))?
        {
            let layer_idx = layer_data.layer_index as usize;

            // A layer outside this shard's assigned range is a coordinator
            // bug, and accepting it would put a layer here that the pipeline
            // expects another node to run.
            if !state.layer_range.contains(&layer_idx) {
                return Err(Status::invalid_argument(format!(
                    "layer {layer_idx} is outside this shard's assigned range \
                     {}..{}",
                    state.layer_range.start, state.layer_range.end
                )));
            }

            // Deserialize all tensors for this layer
            let mut tensors = std::collections::HashMap::new();
            for named in &layer_data.tensors {
                let tensor = tensor_from_proto(named.tensor.as_ref().ok_or_else(|| {
                    Status::invalid_argument(format!(
                        "layer {} tensor '{}' has no data",
                        layer_idx, named.name
                    ))
                })?)
                .map_err(|e| Status::internal(format!("tensor deserialization failed: {}", e)))?;

                tensors.insert(named.name.clone(), tensor);
            }

            // Build the transformer layer from tensors
            let config = state
                .model_config
                .as_ref()
                .ok_or_else(|| Status::internal("model config not available"))?;
            built.push(build_layer_from_tensors(layer_idx, &tensors, config)?);
            layers_loaded += 1;

            tracing::debug!(
                "Shard '{}': loaded layer {} ({} tensors)",
                self.name,
                layer_idx,
                tensors.len()
            );
        }

        // Install atomically: a failure above leaves the previous layers in
        // place rather than a half-loaded set. Sort for execution order.
        built.sort_by_key(|l| l.layer_idx);
        check_dense_layers_fit(&built, state.kv_geometry, &self.name)?;
        state.layers = ShardLayers::Dense {
            layers: built,
            sequences: SequenceTable::new(),
        };
        state.dsa_top_k = None;

        tracing::info!(
            "Shard '{}': loaded {} layers ({}..{})",
            self.name,
            layers_loaded,
            state.layer_range.start,
            state.layer_range.end
        );

        Ok(Response::new(LoadResponse {
            success: true,
            message: format!("loaded {} layers", layers_loaded),
            layers_loaded,
        }))
    }

    async fn load_local(
        &self,
        request: Request<LoadLocalRequest>,
    ) -> Result<Response<LoadResponse>, Status> {
        let req = request.into_inner();

        // Snapshot what the load must agree with, then release the lock: a
        // 26-layer MoE range is minutes of I/O, and holding the state mutex
        // across it would stall health checks for the whole duration.
        let (expected, range, cuda_selected) = {
            let mut state = self.state.lock().await;
            if !state.configured {
                return Err(Status::failed_precondition(
                    "shard must be configured before loading layers",
                ));
            }
            if state.loading {
                return Err(Status::unavailable(
                    "a load is already in progress on this shard; a second one would run \
                     concurrently and double peak memory",
                ));
            }
            state.loading = true;
            let cfg = state
                .model_config
                .clone()
                .ok_or_else(|| Status::internal("model config not available"))?;
            // CUDA-only: the fused device path (MLA) and the `qwen4exp` per-op
            // weight upload both need it. Every other GPU backend keeps driving
            // the layer code through the generic `Backend` trait.
            let cuda_selected = cfg!(feature = "cuda") && state.backend.name() == "cuda";
            (cfg, state.layer_range.clone(), cuda_selected)
        };
        // Clear the in-progress flag on every exit path.
        struct Done(Arc<Mutex<ShardState>>);
        impl Drop for Done {
            fn drop(&mut self) {
                if let Ok(mut s) = self.0.try_lock() {
                    s.loading = false;
                } else if let Ok(h) = tokio::runtime::Handle::try_current() {
                    let m = Arc::clone(&self.0);
                    h.spawn(async move {
                        m.lock().await.loading = false;
                    });
                }
            }
        }
        let _done = Done(Arc::clone(&self.state));

        let path = std::path::PathBuf::from(&req.model_path);
        // The LRU expert cache requires a budget; the loader rejects `None`.
        // Refuse here with a message about the REQUEST rather than letting
        // that surface later as a loader error about cache modes.
        if req.streaming && req.streaming_budget_bytes == 0 {
            return Err(Status::invalid_argument(
                "streaming requires streaming_budget_bytes > 0; the expert cache has \
                 no default size",
            ));
        }
        let streaming = if req.streaming {
            use crate::model::streaming::{CacheMode, PrefetchMode, RequantMode};
            let defaults = StreamingConfig::default();
            Some(StreamingConfig {
                enabled: true,
                budget_bytes: Some(req.streaming_budget_bytes),
                io_threads: if req.streaming_io_threads > 0 {
                    req.streaming_io_threads as usize
                } else {
                    defaults.io_threads
                },
                cache: match req.streaming_cache.as_str() {
                    "view" => CacheMode::ViewOnly,
                    _ => CacheMode::Lru,
                },
                requant: match req.streaming_requant.as_str() {
                    "q8_0" => Some(RequantMode::Q8_0),
                    "" => None,
                    other => {
                        return Err(Status::invalid_argument(format!(
                            "unknown streaming_requant {other:?}"
                        )));
                    }
                },
                prefetch: match req.streaming_prefetch.as_str() {
                    "deferred" => PrefetchMode::Deferred,
                    "lookahead" => PrefetchMode::Lookahead,
                    _ => PrefetchMode::Off,
                },
                pin_budget: (req.streaming_pin_budget > 0).then_some(req.streaming_pin_budget),
                repin: req.streaming_repin as usize,
                vram_budget: (req.streaming_vram_budget > 0).then_some(req.streaming_vram_budget),
                // Per-node heat file, beside the shard's own checkpoint copy.
                usage_file: Some(
                    std::path::PathBuf::from(&req.model_path).with_extension("llrs-usage"),
                ),
            })
        } else {
            None
        };
        let (expected_arch, expected_is_v41, expected_vocab) = (
            req.expected_architecture.clone(),
            req.expected_is_v41,
            req.expected_vocab_size as usize,
        );
        let range_for_task = range.clone();
        let name = self.name.clone();
        let (dsa_enabled, dsa_top_k) = (req.dsa_enabled, req.dsa_top_k);

        let loaded = tokio::task::spawn_blocking(move || -> Result<Loaded, Status> {
            let mut loader = ModelLoader::load(&path)
                .map_err(|e| Status::not_found(format!("cannot open {}: {e}", path.display())))?;

            // The Configure call described the model the coordinator planned
            // from. If the file on this node is a different model, building
            // its layers would succeed and the pipeline would run two models
            // spliced together. Check the dimensions that would make that
            // splice silent rather than a shape error.
            let actual = loader.config();
            // By VALUE, not by string: V4 and V41 share the `"deepseek4"`
            // namespace, so `as_str()` cannot tell a V4 plan from a V41
            // plan (H4b). The coordinator ships the planned value's V41
            // bit; compare values or refuse the splice.
            check_expected_architecture(loader.architecture(), &expected_arch, expected_is_v41)
                .map_err(|e| {
                    Status::invalid_argument(format!("{}: {}", path.display(), e.message()))
                })?;
            if expected_vocab > 0 && actual.vocab_size != expected_vocab {
                return Err(Status::invalid_argument(format!(
                    "{}: vocab_size {} differs from the coordinator's {expected_vocab}",
                    path.display(),
                    actual.vocab_size
                )));
            }
            let mismatches: Vec<String> = [
                ("num_layers", actual.num_layers, expected.num_layers),
                ("hidden_size", actual.hidden_size, expected.hidden_size),
                ("num_heads", actual.num_heads, expected.num_heads),
                ("num_kv_heads", actual.num_kv_heads, expected.num_kv_heads),
                ("head_dim", actual.head_dim, expected.head_dim),
            ]
            .iter()
            .filter(|(_, a, e)| a != e)
            .map(|(n, a, e)| format!("{n}: file has {a}, coordinator configured {e}"))
            .collect();
            if !mismatches.is_empty() {
                return Err(Status::invalid_argument(format!(
                    "{} is not the model this shard was configured for ({})",
                    path.display(),
                    mismatches.join("; ")
                )));
            }

            #[cfg(feature = "cuda")]
            let vram_budget = streaming.as_ref().and_then(|s| s.vram_budget);
            if let Some(cfg) = streaming {
                loader.set_streaming(cfg);
            }
            tracing::info!(
                "Shard '{name}': loading layers {}..{} from {}",
                range_for_task.start,
                range_for_task.end,
                path.display()
            );

            // The shard has the whole GGUF, so it takes the whole config from
            // it -- MLA dims, the DSA schedule, YaRN -- rather than the flat
            // subset `Configure` carries. Only `max_seq_len` comes from the
            // coordinator: that is a serving decision, not a property of the
            // checkpoint.
            let mut full_config = loader.config().clone();
            full_config.max_seq_len = expected.max_seq_len;

            // A shard is a separate process: the coordinator's refusal
            // never ran here, and any coordinator (or a hand-driven gRPC
            // client) can reach this call. Without this the `uses_mla()`
            // arm below would hand a Glm5Next stack to the DeepSeek layer
            // builder, which fails deep in a tensor lookup for one of the
            // KDA layers and surfaces as an opaque internal error on the
            // far side of the wire.
            reject_unimplemented_forward_path(loader.architecture())?;
            // V4 runs locally but has no pipeline-parallel sharding yet:
            // refuse here rather than falling into the V2/V3 layer
            // builder below, which would fail deep in a tensor lookup.
            reject_v4_distributed(loader.architecture())?;
            // V4.1 has no forward path (Plan 2) and no sharded one
            // (Plan 3): refuse here rather than falling into a layer
            // builder below, which would fail deep in a tensor lookup.
            reject_v41_distributed(loader.architecture())?;

            if loader.architecture() == crate::model::Architecture::Qwen4Exp {
                // `qwen4exp` has its own per-layer builder and a range
                // forward. It is refused on the STREAMED `LoadLayers` path
                // (the coordinator never builds one), so `local_load` is the
                // only way a qwen4exp range reaches a shard.
                let layers = crate::model::qwen4exp::load_qwen4exp_layers_in(
                    &loader,
                    range_for_task.clone(),
                    &full_config,
                )
                .map_err(|e| {
                    Status::internal(format!(
                        "failed to build qwen4exp layers {}..{}: {e}",
                        range_for_task.start, range_for_task.end
                    ))
                })?;
                let env = Qwen4ExpEnvParts::from_source(&loader, &full_config).map_err(|e| {
                    Status::internal(format!(
                        "failed to build the qwen4exp forward env for layers {}..{}: {e}",
                        range_for_task.start, range_for_task.end
                    ))
                })?;
                // The per-op CUDA backend for this range, when CUDA was
                // selected. Any failure (init or upload) returns `None`: the
                // load still succeeds and the install below keeps the shard on
                // CPU rather than failing — a GPU shard degrades, never dies.
                let backend = qwen4exp_shard_gpu_backend(&layers, cuda_selected);
                Ok(Loaded::Qwen4Exp {
                    layers,
                    env: Box::new(env),
                    config: full_config,
                    backend,
                })
            } else if loader.architecture().uses_mla() {
                let layers = crate::model::deepseek::load_deepseek_layers_in(
                    &loader,
                    range_for_task.clone(),
                )
                .map_err(|e| Status::internal(format!("failed to build MLA layers: {e}")))?;
                if let Some(store) = loader.expert_store() {
                    store
                        .validate_budget(full_config.num_experts_per_token)
                        .map_err(Status::invalid_argument)?;
                }
                // Mirrors the CLI: `--dsa off` forces dense attention on every
                // layer, `--dsa-topk` overrides the model's own top-k.
                let top_k = if !dsa_enabled {
                    None
                } else if dsa_top_k > 0 {
                    Some(dsa_top_k as usize)
                } else {
                    full_config.dsa.as_ref().map(|d| d.index_topk)
                };
                #[cfg(feature = "cuda")]
                if cuda_selected {
                    let store = loader.expert_store();
                    let gpu = DeepSeekGpuInference::from_layer_range(
                        layers,
                        range_for_task.start,
                        full_config.clone(),
                        full_config.max_seq_len,
                        store,
                        vram_budget,
                        top_k,
                    )
                    .map_err(|e| {
                        Status::internal(format!(
                            "failed to build the fused GPU path for layers {}..{}: {e}",
                            range_for_task.start, range_for_task.end
                        ))
                    })?;
                    return Ok(Loaded::MlaGpu {
                        gpu: Box::new(gpu),
                        config: full_config,
                    });
                }
                Ok(Loaded::Mla {
                    layers,
                    top_k,
                    config: full_config,
                })
            } else {
                let layers = loader
                    .build_layers(range_for_task.clone())
                    .map_err(|e| Status::internal(format!("failed to build layers: {e}")))?;
                // The loader builds whatever the checkpoint has; refuse what
                // this forward cannot run faithfully. Narrower than the wire
                // guard: a locally built layer keeps its experts and biases.
                for layer in &layers {
                    super::coordinator::check_layer_runs_locally(layer)
                        .map_err(|e| Status::invalid_argument(e.to_string()))?;
                }
                Ok(Loaded::Dense {
                    layers,
                    config: full_config,
                })
            }
        })
        .await
        .map_err(|e| Status::internal(format!("load task failed: {e}")))??;

        let mut state = self.state.lock().await;
        // The load ran without the lock. If a Configure landed meanwhile, the
        // layers just built belong to an assignment this shard no longer has.
        if state.layer_range != range || !state.configured {
            return Err(Status::aborted(format!(
                "shard was re-configured during the load (now {}..{}, loaded {}..{}); \
                 discarding the loaded layers",
                state.layer_range.start, state.layer_range.end, range.start, range.end
            )));
        }
        // Replace, never append -- see `load_layers` for why. Caches are
        // per sequence and allocated when a sequence starts (a Configure or
        // load sized one eagerly before; on a real checkpoint that is tens of
        // GiB per shard for a sequence that may never come).
        let n = match loaded {
            Loaded::Dense { layers, config } => {
                let n = layers.len() as u32;
                check_dense_layers_fit(&layers, state.kv_geometry, &self.name)?;
                state.layers = ShardLayers::Dense {
                    layers,
                    sequences: SequenceTable::new(),
                };
                state.dsa_top_k = None;
                state.model_config = Some(config);
                n
            }
            Loaded::Mla {
                layers,
                top_k,
                config,
            } => {
                let n = layers.len() as u32;
                state.layers = ShardLayers::Mla {
                    layers,
                    sequences: SequenceTable::new(),
                };
                state.dsa_top_k = top_k;
                state.model_config = Some(config);
                n
            }
            Loaded::Qwen4Exp {
                layers,
                env,
                config,
                backend,
            } => {
                let n = layers.len() as u32;
                // Swap in the per-op CUDA backend carrying this range's
                // weights. On a failed/unsupported GPU path (`backend == None`)
                // a shard that had selected a GPU backend is dropped to CPU so
                // it computes correctly rather than dispatching through a
                // backend with no `qwen4exp` weights.
                if let Some(backend) = backend {
                    state.backend = backend;
                } else if state.backend.name() != "cpu" {
                    tracing::warn!(
                        "Shard '{}': qwen4exp GPU weights unavailable; running layers {}..{} \
                         on the CPU backend",
                        self.name,
                        range.start,
                        range.end
                    );
                    state.backend = Arc::new(crate::backend::cpu::CpuBackend::new());
                }
                state.layers = ShardLayers::Qwen4Exp {
                    layers,
                    sequences: SequenceTable::new(),
                    env,
                };
                // Qwen4Exp has no DSA top-k; it carries its own QSA budget in
                // the layer's indexer.
                state.dsa_top_k = None;
                state.model_config = Some(config);
                n
            }
            #[cfg(feature = "cuda")]
            Loaded::MlaGpu { gpu, config } => {
                let n = gpu.device_block_count() as u32;
                state.layers = ShardLayers::MlaGpu {
                    gpu,
                    sequences: SequenceTable::new(),
                };
                // The engine holds the top-k it was built with; the shard's
                // copy would only be a second, unread source of truth.
                state.dsa_top_k = None;
                state.model_config = Some(config);
                n
            }
        };

        Ok(Response::new(LoadResponse {
            success: true,
            message: format!("loaded {n} layers from local checkpoint"),
            layers_loaded: n,
        }))
    }

    async fn forward(
        &self,
        request: Request<ForwardRequest>,
    ) -> Result<Response<ForwardResponse>, Status> {
        let start = std::time::Instant::now();
        let mut req = request.into_inner();
        let hidden_proto = req
            .hidden_state
            .take()
            .ok_or_else(|| Status::invalid_argument("missing hidden_state"))?;
        // Decode to F32 on entry: hidden states may arrive at reduced wire
        // precision (F16/BF16), but the whole layer stack computes in F32.
        let hidden = hidden_from_proto(&hidden_proto)
            .map_err(|e| Status::invalid_argument(format!("hidden_state: {e}")))?;

        // Take the lock here, then compute on a blocking thread with the
        // guard moved in. The layer loop is seconds to minutes of synchronous
        // work; run inline it would pin a runtime worker and never yield, so
        // the client's grpc-timeout deadline -- which tonic's server applies
        // when the handler yields -- could never fire, and every other
        // connection's RPCs would wait on that worker.
        let state = Arc::clone(&self.state).lock_owned().await;
        // The precision to re-encode the response at, negotiated at Configure.
        // Read under the guard so a concurrent re-Configure cannot race it.
        let wire_dtype = state.wire_dtype;
        let name = self.name.clone();
        let (hidden, carried) =
            tokio::task::spawn_blocking(move || forward_on(state, &name, hidden, &req))
                .await
                .map_err(|e| Status::internal(format!("forward task failed: {e}")))??;

        // Re-encode the response at the negotiated wire precision (symmetric
        // with the incoming direction). F32 is the byte-identical default.
        let hidden_state = tensor_to_proto_as(&hidden, wire_dtype)
            .map_err(|e| Status::internal(format!("encode response hidden: {e}")))?;
        Ok(Response::new(ForwardResponse {
            row_selections: selections_to_proto(&carried),
            hidden_state: Some(hidden_state),
            success: true,
            error: String::new(),
            forward_latency_us: start.elapsed().as_micros() as u64,
        }))
    }

    async fn reset_kv_cache(
        &self,
        request: Request<ResetRequest>,
    ) -> Result<Response<ResetResponse>, Status> {
        let seq_id = request.into_inner().sequence_id;
        let mut state = self.state.lock().await;
        state.layers.forget(seq_id);
        tracing::debug!("Shard '{}': KV cache reset (sequence {seq_id})", self.name);

        Ok(Response::new(ResetResponse { success: true }))
    }

    async fn health(
        &self,
        _request: Request<HealthRequest>,
    ) -> Result<Response<HealthResponse>, Status> {
        let state = self.state.lock().await;

        Ok(Response::new(HealthResponse {
            healthy: true,
            shard_name: self.name.clone(),
            backend_name: state.backend.name().to_string(),
            layer_start: state.layer_range.start as u32,
            layer_end: state.layer_range.end as u32,
            layers_loaded: state.layers.len() as u32,
            memory_used: state.layers.memory_used(),
            gpu_available: state.backend.name() != "cpu",
            sequences_live: state.layers.sequences_live() as u32,
            max_sequences: state.max_sequences as u32,
            sequences_evicted: state.layers.sequences_evicted(),
        }))
    }

    async fn get_capabilities(
        &self,
        _request: Request<CapabilitiesRequest>,
    ) -> Result<Response<CapabilitiesResponse>, Status> {
        let state = self.state.lock().await;
        let backend_name = state.backend.name().to_string();
        // Only read under `cfg(feature = "cuda")` below.
        #[cfg_attr(not(feature = "cuda"), allow(unused_variables))]
        let gpu_available = backend_name != "cpu";

        #[allow(unused_mut)]
        let mut total_vram: u64 = 0;
        #[allow(unused_mut)]
        let mut free_vram: u64 = 0;
        #[allow(unused_mut)]
        let mut gpu_name = String::new();
        #[allow(unused_mut)]
        let mut num_devices: u32 = 0;
        #[allow(unused_mut)]
        let mut vram_probe_failed = false;

        #[cfg(feature = "cuda")]
        if gpu_available && let Ok(cuda) = crate::backend::cuda::CudaBackend::new() {
            gpu_name = cuda.device_name().to_string();
            num_devices = 1;
            // One snapshot: independent `total_memory()`/`free_memory()` calls
            // are separate driver queries and can tear, reporting a free above
            // total, which underflows any `used = total - free` downstream.
            match cuda.mem_info() {
                Some((free, total)) => {
                    total_vram = total as u64;
                    free_vram = free as u64;
                }
                // Byte counts stay 0, but say the reading FAILED: otherwise the
                // coordinator cannot tell a broken driver from an empty device.
                None => vram_probe_failed = true,
            }
        }

        let sys_info = sys_memory_info();

        Ok(Response::new(CapabilitiesResponse {
            total_vram_bytes: total_vram,
            free_vram_bytes: free_vram,
            gpu_name,
            backend_name,
            num_gpu_devices: num_devices,
            total_ram_bytes: sys_info.0,
            free_ram_bytes: sys_info.1,
            vram_probe_failed,
        }))
    }

    async fn all_reduce(
        &self,
        request: Request<AllReduceRequest>,
    ) -> Result<Response<AllReduceResponse>, Status> {
        let req = request.into_inner();

        let tensor_proto = req
            .tensor
            .ok_or_else(|| Status::invalid_argument("missing tensor in AllReduceRequest"))?;

        let tensor = tensor_from_proto(&tensor_proto)
            .map_err(|e| Status::internal(format!("tensor deserialization failed: {}", e)))?;

        let output_proto = tensor_to_proto(&tensor);

        Ok(Response::new(AllReduceResponse {
            tensor: Some(output_proto),
            success: true,
            error: String::new(),
        }))
    }
}

/// Get system RAM info (total, free) in bytes. Reports `(0, 0)` when the
/// platform query fails, with a warning so a fabricated `(0, 0)` is
/// distinguishable from a real reading in the logs.
fn sys_memory_info() -> (u64, u64) {
    match crate::sys_mem::memory_info() {
        Some(info) => info,
        None => {
            tracing::warn!("could not determine host RAM; reporting (0, 0) to the planner");
            (0, 0)
        }
    }
}

#[cfg(test)]
mod sequence_table_tests {
    use super::*;
    use std::cell::Cell;

    /// `admit`'s `build` callback, recording the resident-sequence count it
    /// was handed. `admit` reports that count itself rather than the test
    /// reaching into `table.map` while `admit` holds `&mut self` -- which
    /// would need a raw-pointer alias that is undefined behaviour under
    /// Stacked Borrows, and which Miri rejects.
    fn recording_build<'a, T: Copy + 'a>(
        seen: &'a Cell<usize>,
        value: T,
    ) -> impl FnOnce(usize) -> Result<T, Status> + 'a {
        move |resident| {
            seen.set(resident);
            Ok(value)
        }
    }

    /// Admission must free a slot BEFORE allocating the new sequence's
    /// state. On the CUDA path `build` allocates a whole per-block K/V and
    /// DSA-key set on the device, so building first meant a shard needed
    /// `max_sequences + 1` of them to rotate at all — and once the
    /// allocation for one past the cap failed, the victim was never evicted
    /// (eviction sat downstream of a successful build) and every later
    /// sequence failed the same way.
    #[test]
    fn admit_evicts_before_it_builds() {
        let mut table: SequenceTable<u64> = SequenceTable::new();
        let max = 2;
        // Fill to capacity.
        for id in 1..=max as u64 {
            table
                .admit(id, 0, id, max, "t", |_| Ok(id))
                .expect("admit within capacity");
        }
        assert_eq!(table.map.len(), max);

        // The third sequence: `build` must observe a table already reduced
        // to `max - 1`, i.e. the slot was freed first.
        let seen = Cell::new(usize::MAX);
        table
            .admit(99, 0, 99, max, "t", recording_build(&seen, 99))
            .expect("admit past capacity must evict, not fail");
        assert_eq!(
            seen.get(),
            max - 1,
            "the victim must be gone before the new state is allocated"
        );
        assert_eq!(table.map.len(), max);
        assert_eq!(table.evicted, 1);
        assert!(table.map.contains_key(&99));
    }

    /// A failed build must not leave the evicted slot occupied by a
    /// half-admitted sequence -- and the table must be left admitting again,
    /// not wedged.
    ///
    /// Run at capacity so the eviction branch is actually reached, which is
    /// where the ordering change bites: the LRU victim is already dropped
    /// when `build` fails, so an out-of-memory admission costs two
    /// sequences. That is documented on `admit` and asserted here rather
    /// than left to be discovered in production -- and the freed slot is
    /// what makes the retry below succeed.
    #[test]
    fn a_failed_build_admits_nothing() {
        let mut table: SequenceTable<u64> = SequenceTable::new();
        let max = 2;
        for id in 1..=max as u64 {
            table.admit(id, 0, id, max, "t", |_| Ok(id)).unwrap();
        }
        assert_eq!(table.map.len(), max);

        let err = table
            .admit(3, 0, 3, max, "t", |_| {
                Err(Status::resource_exhausted("no device memory"))
            })
            .unwrap_err();
        assert_eq!(err.code(), tonic::Code::ResourceExhausted);
        assert!(!table.map.contains_key(&3), "nothing may be half-admitted");
        assert!(
            !table.map.contains_key(&1),
            "the LRU victim is dropped before the build runs; a failed build \
             therefore costs it too"
        );
        assert!(table.map.contains_key(&2), "a newer sequence is untouched");
        assert_eq!(table.evicted, 1);
        assert_eq!(table.map.len(), max - 1, "the freed slot stays free");

        // The point of freeing first: the retry fits without evicting again.
        let seen = Cell::new(usize::MAX);
        table
            .admit(3, 0, 4, max, "t", recording_build(&seen, 3))
            .expect("the slot the failed build freed must admit the retry");
        assert_eq!(seen.get(), max - 1, "the retry evicts nobody");
        assert_eq!(table.evicted, 1, "the retry is not a second eviction");
        assert!(table.map.contains_key(&3));
    }

    /// Restarting a live sequence at position 0 must reuse its slot rather
    /// than hold two states for the same id at once.
    #[test]
    fn restarting_a_sequence_frees_its_old_state_first() {
        let mut table: SequenceTable<u64> = SequenceTable::new();
        let max = 2;
        table.admit(7, 0, 1, max, "t", |_| Ok(7)).unwrap();
        table.admit(8, 0, 2, max, "t", |_| Ok(8)).unwrap();

        let seen = Cell::new(usize::MAX);
        table
            .admit(7, 0, 3, max, "t", recording_build(&seen, 70))
            .unwrap();
        assert_eq!(
            seen.get(),
            1,
            "sequence 7's old state must be dropped before its new one is built"
        );
        assert_eq!(table.map.len(), 2);
        assert_eq!(table.evicted, 0, "reusing your own slot is not an eviction");
    }
}

#[cfg(test)]
mod unimplemented_forward_path_tests {
    use super::{
        check_expected_architecture, reject_qwen4exp_distributed,
        reject_unimplemented_forward_path, reject_v4_distributed, reject_v41_distributed,
    };
    use crate::model::Architecture;

    /// The coordinator refuses Glm5Next before it ever configures a shard,
    /// but a shard is a separate process reached over gRPC: it must refuse
    /// on its own account, or the `uses_mla()` dispatch in `load_local`
    /// hands the stack to the DeepSeek layer builder and the failure comes
    /// back as an opaque missing-tensor error from the far side of the wire.
    #[test]
    fn a_hybrid_linear_attention_architecture_is_refused_by_name() {
        let status = reject_unimplemented_forward_path(Architecture::Glm5Next)
            .expect_err("Glm5Next has no forward path yet and must be refused");
        assert_eq!(status.code(), tonic::Code::InvalidArgument);
        let msg = status.message();
        assert!(
            msg.contains("glm5_next"),
            "the refusal must name the architecture: {msg}"
        );
        assert!(
            msg.contains("linear-attention"),
            "the refusal must say why: {msg}"
        );
    }

    #[test]
    fn architectures_with_a_forward_path_are_not_refused() {
        for arch in [
            Architecture::GlmMoeDsa,
            Architecture::DeepSeekV3,
            Architecture::DeepSeekV4,
            Architecture::KimiK2,
            Architecture::Llama,
            // qwen4exp has a single-node CPU forward: its
            // unimplemented-forward refusal is lifted (the shard's own
            // distributed refusal is a separate gate, below).
            Architecture::Qwen4Exp,
        ] {
            assert!(
                reject_unimplemented_forward_path(arch).is_ok(),
                "{arch:?} has a forward path and must load"
            );
        }
    }

    /// Qwen4Exp runs on a shard through `local_load` only. The streamed
    /// `LoadLayers` path and the generic dense builder still refuse it — the
    /// gate names the model and the required mode, and leaves every other
    /// architecture alone.
    #[test]
    fn qwen4exp_streamed_distributed_is_refused() {
        let status = reject_qwen4exp_distributed(Architecture::Qwen4Exp)
            .expect_err("qwen4exp has no streamed sharded path and must be refused");
        assert_eq!(status.code(), tonic::Code::InvalidArgument);
        let msg = status.message();
        assert!(
            msg.contains("qwen4exp"),
            "the refusal must name the model: {msg}"
        );
        assert!(
            msg.contains("local_load"),
            "the refusal must name the only supported mode: {msg}"
        );
        assert!(reject_qwen4exp_distributed(Architecture::DeepSeekV4).is_ok());
        assert!(reject_qwen4exp_distributed(Architecture::Llama).is_ok());
    }

    /// V4 loads locally but must never reach the sharded V2/V3 builder:
    /// the refusal names the model and the mode, and non-V4 passes through.
    #[test]
    fn v4_is_refused_distributed_by_name() {
        let status = reject_v4_distributed(Architecture::DeepSeekV4)
            .expect_err("V4 has no sharded path and must be refused");
        assert_eq!(status.code(), tonic::Code::InvalidArgument);
        let msg = status.message();
        assert!(
            msg.contains("DeepSeek-V4") && msg.contains("distributed"),
            "the refusal must name the model and the mode: {msg}"
        );
        assert!(reject_v4_distributed(Architecture::DeepSeekV3).is_ok());
        assert!(reject_v4_distributed(Architecture::Llama).is_ok());
    }

    /// V41 has no forward path yet (Plan 2) and no sharded one (Plan 3):
    /// the refusal names the model and the plan, and non-V41 passes through.
    #[test]
    fn v41_distributed_is_refused() {
        let status = reject_v41_distributed(Architecture::DeepSeekV41).unwrap_err();
        assert_eq!(status.code(), tonic::Code::InvalidArgument);
        let msg = status.message();
        assert!(
            msg.contains("DeepSeek-V4.1"),
            "the refusal must name the model: {msg}"
        );
        assert!(
            msg.contains("Plan 3"),
            "the refusal must name the plan: {msg}"
        );
        assert!(reject_v41_distributed(Architecture::DeepSeekV4).is_ok());
        assert!(reject_v41_distributed(Architecture::Llama).is_ok());
    }

    /// The coordinator→shard arch gate compares `Architecture` VALUES, not
    /// `as_str()` strings: V4 and V41 share the `"deepseek4"` namespace, so
    /// a string gate waves a V4 plan through on a V41 shard and vice versa.
    /// Both mismatch directions refuse; exact matches (either family) and
    /// an empty plan string (an older coordinator sends no identity) pass.
    #[test]
    fn expected_architecture_compares_values_not_strings() {
        // Both mismatch directions: the H4b splice, each way round.
        let err = check_expected_architecture(Architecture::DeepSeekV41, "deepseek4", false)
            .expect_err("a V4 plan must not match a V41 shard");
        assert_eq!(err.code(), tonic::Code::InvalidArgument);
        assert!(
            err.message().contains("DeepSeekV41"),
            "the refusal must name the shard's value: {}",
            err.message()
        );
        let err = check_expected_architecture(Architecture::DeepSeekV4, "deepseek4", true)
            .expect_err("a V41 plan must not match a V4 shard");
        assert_eq!(err.code(), tonic::Code::InvalidArgument);
        assert!(
            err.message().contains("DeepSeekV41"),
            "the refusal must name the planned value: {}",
            err.message()
        );
        // Exact matches pass, in both families and outside them.
        assert!(check_expected_architecture(Architecture::DeepSeekV4, "deepseek4", false).is_ok());
        assert!(check_expected_architecture(Architecture::DeepSeekV41, "deepseek4", true).is_ok());
        assert!(check_expected_architecture(Architecture::Llama, "llama", false).is_ok());
        // The bit is meaningless outside the `deepseek4` namespace.
        assert!(check_expected_architecture(Architecture::Llama, "llama", true).is_ok());
        // Cross-family string mismatches still refuse.
        assert!(check_expected_architecture(Architecture::Llama, "deepseek4", false).is_err());
        // Empty plan string: back-compat with coordinators older than the
        // identity fields.
        assert!(check_expected_architecture(Architecture::DeepSeekV41, "", false).is_ok());
    }
}
