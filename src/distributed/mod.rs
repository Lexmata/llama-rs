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
pub mod expert;
pub mod expert_shard;
pub mod fault;
pub mod load_balancer;
pub mod model;
pub mod pipeline;
pub mod shard;
pub mod tensor_parallel_distributed;
pub mod tensor_transfer;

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
pub use expert::{
    RemoteExpert, ShardedExpertExecutor, connect_expert_workers, expert_dispatch_timeout,
};
pub use expert_shard::{ExpertShardData, ExpertShardServer, load_expert_range, parse_expert_range};
pub use fault::{
    ClusterHealth, FaultConfig, HealthMonitor, RecoveryManager, ShardHealthState, ShardStatus,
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
pub const PROTOCOL_VERSION: u32 = 4;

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
