//! Offline conversion of HuggingFace checkpoints to split GGUF.
//!
//! The converter exists so a checkpoint far larger than local RAM or local
//! disk headroom can be turned into a GGUF this crate can stream: it walks
//! the source one shard at a time, quantizes, appends to the output, and
//! releases the shard before taking the next. Peak disk is the output plus
//! one input shard.

// Narrower than it looks, and the reason matters for knowing when it comes
// off. Everything with behaviour here -- `model_config_to_metadata`,
// `plan_output_shards`, the `Manifest` methods -- is called from
// `run::convert_directory`. What is genuinely unread is a pair of
// `SourceTensor` fields, `dtype` and `shard`, which exist for the hub
// download path: `shard` is what tells that loop which input shard a tensor
// came from, and therefore when a shard can be deleted. Until that path
// lands they are written and never read.
//
// Scoped to this module so it cannot mask dead code elsewhere, and it comes
// off when `convert_from_hub` reads those fields.
#![allow(dead_code)]

// Only the hub path needs an HTTP client. Local conversion
// (`run::convert_directory`) works in a `--no-default-features` build, and
// gating the whole module would take that away for no reason.
#[cfg(feature = "huggingface")]
pub mod hub;
pub(crate) mod manifest;
pub(crate) mod metadata;
pub(crate) mod plan;
pub(crate) mod qwen4exp;
pub(crate) mod rope_order;
pub mod run;
