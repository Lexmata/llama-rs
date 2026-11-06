//! Tensor error types

#[derive(thiserror::Error, Debug)]
pub enum TensorError {
    #[error("Shape mismatch: expected {expected} elements, got {got}")]
    ShapeMismatch { expected: usize, got: usize },

    #[error("Size mismatch: expected {expected} bytes, got {got}")]
    SizeMismatch { expected: usize, got: usize },

    #[error("Invalid dtype for operation")]
    InvalidDType,

    #[error("Tensor is not contiguous")]
    NotContiguous,

    #[error(
        "MXFP8 scale byte is 0xFF (UE8M0 NaN); a microscaled block scale must be a finite power of two"
    )]
    InvalidMxfp8Scale,

    #[error("Tensor data is not aligned for a {align}-byte element type")]
    Misaligned { align: usize },
}
