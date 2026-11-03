//! Local Jev-compatible `SystemOne` classification endpoint support.

pub mod answer;
pub mod head;
pub mod prompt;
pub mod protocol;
pub mod runtime;

use protocol::RequestError;

/// Errors produced by the Jev pipeline.
#[derive(Debug, thiserror::Error)]
pub enum JevError {
    /// The request was invalid (HTTP 400).
    #[error("invalid request: {0}")]
    InvalidRequest(#[from] RequestError),
    /// A model or head file could not be loaded or is inconsistent.
    #[error("load error: {0}")]
    Load(String),
    /// Inference failed (HTTP 500).
    #[error("inference error: {0}")]
    Inference(String),
    /// The caller gave up (the client disconnected) before the request finished.
    #[error("request cancelled")]
    Cancelled,
}
