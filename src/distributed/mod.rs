//! Distributed pipeline-parallel inference
//!
//! This module implements pipeline parallelism for LLM inference across
//! multiple machines. A coordinator node splits a model's transformer layers
//! across shard nodes, streaming hidden states between them over gRPC.
//!
//! # Architecture
//!
//! - **Coordinator**: Partitions layers across shards, holds token embedding
//!   and output projection locally, orchestrates the forward pass pipeline.
//!   With `local_load` it plans from the GGUF header alone and never
//!   materializes the model.
//! - **Shard**: Either receives dense layers from the coordinator
//!   (`LoadLayers`) or, with `local_load`, builds its assigned range from a
//!   copy of the checkpoint on its own disk (`LoadLocal`) -- the only path
//!   that carries MoE, MLA and DSA layers. Runs forward passes on its local
//!   backend (CPU/GPU), manages its own KV cache.
//!
//! # Usage
//!
//! Start shard servers on worker nodes:
//! ```bash
//! llama-rs shard --port 50051 --gpu
//! ```
//!
//! Run distributed inference from the coordinator:
//! ```bash
//! llama-rs run model.gguf --distributed cluster.toml -p "Hello"
//! ```

pub mod auto_shard;
pub mod config;
pub mod coordinator;
pub mod discovery;
pub mod expert;
pub mod expert_shard;
pub mod fault;
pub(crate) mod join_auth;
pub mod load_balancer;
pub mod model;
pub mod pipeline;
pub mod secret;
pub mod shard;
pub mod shard_auth;
pub mod tensor_parallel_distributed;
pub mod tensor_transfer;
pub mod transport;

#[allow(clippy::all)]
pub mod proto {
    tonic::include_proto!("distributed");
}

pub use auto_shard::{
    ModelMemoryEstimate, ShardCapabilities, auto_shard, compute_vram_assignments,
    estimate_model_memory, probe_all_shards,
};
pub use config::{ClusterConfig, ExpertWorkerSpec, ShardSpec};
pub use coordinator::Coordinator;
pub use discovery::{DiscoveryConfig, JoinPlan, RootAdvertisement, ShardIdentity, ShardJoiner};
pub use expert::{
    RemoteExpert, ShardedExpertExecutor, connect_expert_workers, expert_dispatch_timeout,
};
pub use expert_shard::{ExpertShardData, ExpertShardServer, load_expert_range, parse_expert_range};
pub use fault::{
    ClusterHealth, FaultConfig, HealthMonitor, RecoveredShard, RecoveryManager, ShardHealthState,
    ShardStatus,
};
pub use load_balancer::{LoadBalanceConfig, LoadBalancer, RebalanceDecision, ShardMetrics};
pub use model::DistributedModel;
pub use pipeline::PipelineExecutor;
pub use shard::ShardServer;
pub use tensor_parallel_distributed::{
    DistributedTP, ParallelismMode, TPGroup, TPGroupMember, compute_tp_groups,
};

/// The wire protocol version both ends of `Configure` must agree on.
///
/// 1: one KV cache per shard, single-row DSA selection fields.
/// 2: per-sequence KV caches (`sequence_id`), per-row `row_selections`
///    only, the shard resets a sequence itself at position 0.
/// 3: `ConfigureRequest.wire_dtype` — hidden-state activations may cross the
///    wire as F16/BF16 (F32 default is byte-identical to 2). A version-2 peer
///    ignores the field and would send/expect F32 while the other side used
///    reduced precision, so the bump forces a loud refusal instead.
/// 4: `ConfigureRequest.kv_cache_type`/`kv_cache_bits` — a shard's dense KV
///    cache may be TurboQuant-quantized (F32 default is byte-identical to 3).
///    A version-3 peer ignores the fields and would keep an F32 cache while
///    the coordinator believed it quantized, so the bump forces refusal.
/// 5: the widened `qwen4exp` stage-boundary element. A `qwen4exp` pipeline's
///    inter-layer state is the hyper-connection residual (`hc * hidden_size`
///    f32/token), not `hidden_size`, and `ForwardRequest.tokens` carries the
///    current chunk so a shard's PLE n-gram hash has its input. A version-4
///    peer reads the widened tensor as `[T, hidden_size]` and its PLE layer
///    hashes a token window it never received — both are wrong output rather
///    than an error, so the bump forces a loud refusal.
///
/// # `qwen4exp` token/PLE contract (v5)
///
/// `ForwardRequest.tokens` carries the token ids of the **current chunk only**,
/// one per hidden row. A shard owning a PLE layer appends them to its
/// per-sequence `Qwen4ExpState::ple_tokens`, so the accumulated n-gram window
/// stays shard-side and is never re-sent. Consequences that are deliberate and
/// NOT covered by this protocol:
///
/// * A shard that starts at a position other than 0 for a PLE layer has no
///   history to hash with — its sequence state is admitted at position 0 or
///   the shard answers `NotFound` (see `SequenceTable::admit`), never a
///   plausible-but-wrong window.
/// * The QSA indexer is not transported: QSA selection does not cross layers,
///   so it never needed to. A layer sharded away from its attention head would
///   be a separate design.
pub const PROTOCOL_VERSION: u32 = 5;

/// `ConfigureRequest.architecture_code` values.
///
/// The streamed `LoadLayers` path builds generic `TransformerLayer`s, which
/// only some architectures have. `Configure` carries flat dimensions, so a
/// `qwen4exp` plan and a plain dense plan can look identical; this code is the
/// identity the shard gates that path on. Only the architectures the generic
/// builder cannot run need a code — everything else (including a peer too old
/// to send one, value 0) takes the permissive default, exactly as before.
pub mod arch_code {
    /// Unspecified: an older coordinator, or an architecture the generic
    /// streamed builder handles. Permissive.
    pub const UNSPECIFIED: u32 = 0;
    /// Qwen3.8-Flash-Next: has its own layer type and refuses the streamed
    /// path (use `local_load`).
    pub const QWEN4EXP: u32 = 1;

    /// The code for `arch`, or [`UNSPECIFIED`] when the generic streamed path
    /// handles it.
    pub fn of(arch: crate::model::Architecture) -> u32 {
        if arch == crate::model::Architecture::Qwen4Exp {
            QWEN4EXP
        } else {
            UNSPECIFIED
        }
    }
}

/// Wire protocol version for `ExpertService` (V41 expert-parallel, Plan 3).
///
/// The coordinator checks this in the `GetCapabilities` handshake before any
/// `DispatchExperts` call and refuses on mismatch. Bumped only with a
/// wire-incompatible change to the expert contract.
pub const EXPERT_PROTOCOL_VERSION: u32 = 1;

/// gRPC message cap for every channel in the cluster. A prefill carries
/// `[T, hidden]` f32 -- tens of MB for a long prompt on a 6144-wide model --
/// and the wire-transfer load path carries whole layers; tonic's 4 MB
/// default rejects both. One constant so client and server never disagree.
pub const MAX_MESSAGE_BYTES: usize = 256 * 1024 * 1024;

/// The number of f32 values one token contributes at a pipeline stage
/// boundary.
///
/// Every architecture but `qwen4exp` moves its `hidden_size`-wide hidden
/// state. `qwen4exp`'s inter-layer state is the *widened* hyper-connection
/// residual: `hyper_connection.count * hidden_size` values per token. The
/// proto carries a 2-D `[T, width]` shape, so the width itself needs no new
/// field -- but every shape check that assumed `hidden_size` must ask here
/// instead.
pub(crate) fn wire_element_width(config: &crate::model::ModelConfig) -> usize {
    match &config.qwen4exp {
        Some(qe) => qe.hc_count.saturating_mul(config.hidden_size),
        None => config.hidden_size,
    }
}

/// The current tokio runtime handle, only if it is the multi-thread flavor.
///
/// `Handle::try_current()` also succeeds inside a `current_thread` runtime,
/// where `block_in_place` -- which the coordinator and `DistributedModel`
/// use to bridge into async from sync `Model::forward` -- panics. Every
/// bridge point checks THIS, so the predicate exists once.
pub fn multi_thread_runtime() -> Option<tokio::runtime::Handle> {
    tokio::runtime::Handle::try_current()
        .ok()
        .filter(|h| h.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread)
}

/// Errors that can occur during distributed inference.
#[derive(thiserror::Error, Debug)]
pub enum DistributedError {
    #[error("gRPC transport error: {0}")]
    Transport(#[from] tonic::transport::Error),

    #[error("gRPC status error: {0}")]
    Status(#[from] tonic::Status),

    /// A shard has no KV state for the sequence a forward continued: it was
    /// evicted to make room (`max_sequences`), or never started there. The
    /// sequence has to restart from position 0; nothing else recovers it.
    #[error("sequence {sequence_id} has no KV state on shard '{shard}': {message}")]
    SequenceLost {
        sequence_id: u64,
        shard: String,
        message: String,
    },

    #[error("shard error: {0}")]
    Shard(String),

    #[error("coordinator error: {0}")]
    Coordinator(String),

    #[error("configuration error: {0}")]
    Config(String),

    #[error("tensor serialization error: {0}")]
    TensorTransfer(String),

    #[error("model error: {0}")]
    Model(#[from] crate::model::ModelError),

    #[error("backend error: {0}")]
    Backend(#[from] crate::backend::BackendError),

    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),

    #[error("GGUF error: {0}")]
    Gguf(#[from] crate::gguf::GgufError),

    #[error("pipeline has no shards")]
    NoShards,

    #[error("shard {name} failed health check: {reason}")]
    HealthCheckFailed { name: String, reason: String },

    #[error(
        "layer assignment mismatch: model has {model_layers} layers but shards cover {assigned_layers}"
    )]
    LayerMismatch {
        model_layers: usize,
        assigned_layers: usize,
    },
}

pub type DistributedResult<T> = std::result::Result<T, DistributedError>;

/// Lock `m`, recovering the data if a panicking holder poisoned it: every
/// lock here guards plain bookkeeping that stays consistent across a panic.
pub(crate) fn lock<T>(m: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// [`lock`] for an `RwLock` read.
pub(crate) fn read_lock<T>(l: &std::sync::RwLock<T>) -> std::sync::RwLockReadGuard<'_, T> {
    l.read().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// [`lock`] for an `RwLock` write.
pub(crate) fn write_lock<T>(l: &std::sync::RwLock<T>) -> std::sync::RwLockWriteGuard<'_, T> {
    l.write().unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[cfg(test)]
mod tests {
    use super::EXPERT_PROTOCOL_VERSION;
    use super::proto::{
        DispatchExpertsRequest, DispatchExpertsResponse, ExpertCapabilitiesRequest,
        ExpertCapabilitiesResponse,
    };

    /// Handshake shape: the version const and the generated `ExpertService`
    /// message types exist with the frozen field layout. The live
    /// client/server loopback test lands in Task 2.
    #[test]
    fn expert_contract_shape() {
        assert_eq!(EXPERT_PROTOCOL_VERSION, 1);

        let caps = ExpertCapabilitiesResponse {
            expert_protocol_version: EXPERT_PROTOCOL_VERSION,
            expert_start: 128,
            expert_end: 256,
            num_layers: 61,
        };
        assert_eq!(caps.expert_protocol_version, 1);
        assert_eq!(caps.expert_start, 128);
        assert_eq!(caps.expert_end, 256);

        let req = DispatchExpertsRequest {
            layer_idx: 0,
            expert_ids: vec![128, 129],
            hidden: None,
        };
        assert_eq!(req.expert_ids, vec![128, 129]);

        let resp = DispatchExpertsResponse { outputs: vec![] };
        assert!(resp.outputs.is_empty());

        let _ping = ExpertCapabilitiesRequest {};
    }
}
