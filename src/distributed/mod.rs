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
pub use config::{ClusterConfig, ShardSpec};
pub use coordinator::Coordinator;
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
