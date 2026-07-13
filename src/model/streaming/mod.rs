//! Opt-in expert weight streaming (design:
//! docs/superpowers/specs/2026-07-13-expert-weight-streaming-design.md).

mod config;
mod spec;
pub(crate) mod store;

pub use config::{
    available_ram_bytes, parse_budget, streaming_config_from_flags, CacheMode, StreamingConfig,
};
pub use spec::{ExpertSpec, TensorSpec};
pub use store::{CachedExpert, ExpertStore, WeightSource};
