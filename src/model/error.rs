//! Model-related error types

use crate::tensor::DType;

#[derive(thiserror::Error, Debug)]
pub enum ModelError {
    #[error("Unsupported architecture: {0}")]
    UnsupportedArchitecture(String),

    #[error("Missing tensor: {0}")]
    MissingTensor(String),

    #[error("Tensor shape mismatch for {name}: expected {expected:?}, got {got:?}")]
    TensorShapeMismatch {
        name: String,
        expected: Vec<usize>,
        got: Vec<usize>,
    },

    #[error("Tensor dtype mismatch for {name}: expected {expected:?}, got {got:?}")]
    TensorDTypeMismatch {
        name: String,
        expected: DType,
        got: DType,
    },

    #[error("Missing metadata: {0}")]
    MissingMetadata(String),

    #[error("Invalid metadata value for {key}: {message}")]
    InvalidMetadata { key: String, message: String },

    #[error("Configuration error: {0}")]
    ConfigError(String),

    #[error("Unsupported capability: {0}")]
    UnsupportedCapability(String),

    #[error("Context length exceeded: {current} > {max}")]
    ContextLengthExceeded { current: usize, max: usize },

    /// A distributed forward failed on the wire or on a shard. Distinct from
    /// `ConfigError` so a server can tell a transient shard fault from a
    /// misconfiguration.
    #[error("Distributed inference failed: {0}")]
    Distributed(String),

    /// The shards no longer hold this sequence's KV state (evicted under
    /// `max_sequences`, or never started there). The session must restart
    /// from position 0; retrying the same token cannot succeed.
    #[error(
        "sequence {sequence_id} was evicted from the shards' KV caches; restart it from \
         position 0 or raise max_sequences"
    )]
    SequenceEvicted { sequence_id: u64 },

    #[error("KV cache error: {0}")]
    KVCacheError(String),

    #[error("Backend error: {0}")]
    Backend(#[from] crate::backend::BackendError),

    #[error("GGUF error: {0}")]
    Gguf(#[from] crate::gguf::GgufError),

    #[error("Tensor error: {0}")]
    Tensor(#[from] crate::tensor::TensorError),

    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),
}

pub type ModelResult<T> = Result<T, ModelError>;
