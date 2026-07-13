//! Opt-in expert weight streaming (design:
//! docs/superpowers/specs/2026-07-13-expert-weight-streaming-design.md).

mod config;
mod spec;
pub(crate) mod store;

pub use config::{parse_budget, CacheMode, StreamingConfig};
pub use spec::{ExpertSpec, TensorSpec};
pub use store::{CachedExpert, ExpertStore, WeightSource};
