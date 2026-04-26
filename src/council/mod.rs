//! Council of Experts — multi-agent debate orchestration.
//!
//! A council coordinates a structured multi-round debate across N expert
//! agents on the network and produces a synthesized final answer. Agents
//! may be llama-rs servers reached via gRPC or any OpenAI-compatible
//! HTTP endpoint reached via the fallback adapter.

pub mod agent;
pub mod builder;
pub mod config;
pub mod convergence;
pub mod embedder;
pub mod event;
pub mod grpc_agent;
pub mod http_agent;
pub mod local_embedder;
pub mod orchestrator;
pub mod transcript;

#[allow(clippy::all)]
pub mod proto {
    tonic::include_proto!("council");
}

pub use orchestrator::{Council, CouncilError, CouncilParams};
