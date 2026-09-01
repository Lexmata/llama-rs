//! Offline conversion of HuggingFace checkpoints to split GGUF.
//!
//! The converter exists so a checkpoint far larger than local RAM or local
//! disk headroom can be turned into a GGUF this crate can stream: it walks
//! the source one shard at a time, quantizes, appends to the output, and
//! releases the shard before taking the next. Peak disk is the output plus
//! one input shard.

// The emitters land before the orchestration that drives them, so nothing
// outside their own tests calls them yet. The allow is scoped to this module
// and comes off in the same ticket, when `run_convert` wires them up --
// making them `pub` instead would silence the lint by committing to API
// stability on a half-built feature.
#![allow(dead_code)]

pub(crate) mod manifest;
pub(crate) mod metadata;
pub(crate) mod plan;
pub mod run;
