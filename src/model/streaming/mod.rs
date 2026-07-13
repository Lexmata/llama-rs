//! Opt-in expert weight streaming (design:
//! docs/superpowers/specs/2026-07-13-expert-weight-streaming-design.md).

mod config;
mod spec;

pub use config::{parse_budget, CacheMode, StreamingConfig};
pub use spec::{ExpertSpec, TensorSpec};
