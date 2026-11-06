//! SafeTensors file format support
//!
//! Parses HuggingFace SafeTensors files for model weight loading.
//! Supports both single-file and sharded (multi-file) models.

pub(crate) mod fp8;
pub(crate) mod loader;
mod names;
pub(crate) mod nvfp4;
pub(crate) mod qwen3next;
pub(crate) mod qwen4exp;
pub(crate) mod reader;

pub use loader::SafeTensorsLoader;

pub use names::{TensorNameMapper, hf_to_internal};
pub use reader::{SafeTensorInfo, SafeTensorsDtype, SafeTensorsFile, ShardedSafeTensors};

/// Whether `hf_name` is a quantization scale companion rather than a
/// weight in its own right.
///
/// Companions are consumed by the FP8 / NVFP4 dequantization paths and
/// have no GGUF counterpart, so the converter's "not converted" report
/// must not list them — a real dropped weight would be buried in tens of
/// thousands of lines of noise (a DeepSeek-V3 checkpoint carries 45,808
/// `_scale_inv` companions; `GLM-5.3-Flash-NVFP4` carries two per
/// quantized weight).
///
/// The suffixes are exact and anchored on `weight`. A bare `_scale` test
/// was tried first and would also swallow a genuinely dropped weight whose
/// own name happens to end that way, which is the failure the report
/// exists to catch.
pub(crate) fn is_quant_scale_companion(hf_name: &str) -> bool {
    hf_name.ends_with(fp8::SCALE_INV_SUFFIX)
        || hf_name.ends_with(".weight_scale")
        || hf_name.ends_with(".weight_scale_2")
}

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
