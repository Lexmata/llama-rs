//! HTTP server with OpenAI-compatible and Anthropic-compatible APIs
//!
//! This module provides an HTTP server that implements the OpenAI API format
//! for chat completions, text completions, and embeddings, the Anthropic
//! Messages API (`POST /v1/messages`, so Claude Code can target it through
//! `ANTHROPIC_BASE_URL`), plus AWS Bedrock-style RAG APIs.
//!
//! # Features
//!
//! - **Embeddings** (`POST /v1/embeddings`) — OpenAI-compatible embedding extraction
//! - **Function calling** — Tool definitions in chat completions with prompt injection + JSON grammar
//! - **Token usage** — Reported in all responses including streaming
//! - **Request queuing** — FIFO queue with configurable depth; rejects with 429 when full
//! - **Model hot-swap** — `POST /v1/models/load` or `SIGHUP` to reload without restart
//!
//! # RAG Endpoints
//!
//! When the server is started with `--rag-database-url`, the following
//! Bedrock-style Knowledge Base endpoints are available:
//!
//! - `POST /v1/rag/retrieve` - Retrieve relevant chunks from a knowledge base
//! - `POST /v1/rag/retrieveAndGenerate` - Full RAG pipeline
//! - `POST /v1/rag/ingest` - Ingest documents into a knowledge base
//! - `POST /v1/rag/knowledgebases` - List knowledge bases
//! - `GET /v1/rag/knowledgebases/:id` - Get knowledge base details
//! - `DELETE /v1/rag/knowledgebases/:id` - Delete a knowledge base

mod anthropic;
mod api;
pub mod batch;
#[cfg(feature = "council")]
pub mod council_handlers;
mod handlers;
#[allow(unused_imports)]
pub(crate) use handlers::{EMPTY_PROMPT, PROMPT_NOT_TOKENIZABLE};
pub mod jev;
mod types;

pub use api::{DistributedServing, ServerConfig, build_app_state, build_router, run_server};
pub use batch::{
    BatchConfig, BatchScheduler, FinishReason, GenerationEvent, GenerationRequest, RequestId,
    SharedBatchScheduler, new_batch_scheduler,
};
pub use handlers::{AppState, QueueFull, RequestQueue};
pub use jev::{JevState, build_jev_router};
pub use types::*;

// Shared with `crate::cluster`'s gateway: the gateway calls the real OpenAI
// handler in its parity test and reuses the chat-template, stop helpers and the
// chunk framer, so its SSE output cannot drift from the server's. `cfg(test)`
// keeps the aliased handler out of the library itself (it is only ever called
// from the gateway's tests).
#[cfg(all(feature = "cluster", test))]
pub(crate) use handlers::chat_completions as handlers_chat_completions;
#[cfg(feature = "cluster")]
pub(crate) use handlers::{
    chunk_event, forced_function, parse_tool_calls, render_chat_prompt, send_bounded,
    send_with_stall_timeout,
};

#[cfg(feature = "rag")]
pub use handlers::RagState;
