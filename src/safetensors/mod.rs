//! SafeTensors file format support
//!
//! Parses HuggingFace SafeTensors files for model weight loading.
//! Supports both single-file and sharded (multi-file) models.

pub(crate) mod fp8;
pub(crate) mod loader;
mod names;
pub(crate) mod reader;

pub use loader::SafeTensorsLoader;
pub use names::TensorNameMapper;
pub use reader::{SafeTensorInfo, SafeTensorsDtype, SafeTensorsFile, ShardedSafeTensors};

use thiserror::Error;

#[derive(Error, Debug)]
pub enum SafeTensorsError {
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON parse error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("Invalid SafeTensors file: {0}")]
    InvalidFormat(String),

    #[error("Tensor not found: {0}")]
    TensorNotFound(String),

    #[error("Unsupported dtype: {0}")]
    UnsupportedDtype(String),
}

pub type SafeTensorsResult<T> = Result<T, SafeTensorsError>;
