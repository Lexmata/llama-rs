//! HTTP request handlers

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use futures::stream::{self, Stream};
use tokio::sync::{OwnedSemaphorePermit, RwLock, Semaphore, mpsc};

#[cfg(feature = "rag")]
use axum::extract::Path;
#[cfg(feature = "rag")]
use std::collections::HashMap;

use crate::engine::ChatTemplate;
use crate::model::ModelConfig;
use crate::model::embeddings::{EmbeddingConfig, EmbeddingExtractor};
use crate::sampling::grammar::{Grammar, GrammarSampler, JsonGrammar};
use crate::sampling::{Sampler, SamplerConfig};
use crate::tokenizer::Tokenizer;
use crate::{Backend, Model};

use super::types::*;

/// JSON grammar over the tokenizer's decoded vocabulary.
///
/// The mask must be built from the same text `GrammarSampler::record_token`
/// sees, so each piece goes through `Tokenizer::grammar_piece` (decoded for
/// `Normal`/`Byte` tokens).
fn json_grammar_sampler(tokenizer: &Tokenizer, vocab_size: usize) -> GrammarSampler {
    let vocab: Vec<String> = (0..vocab_size as u32)
        .map(|id| tokenizer.grammar_piece(id))
        .collect();
    GrammarSampler::new(Grammar::Json(JsonGrammar::any()), vocab)
}

// =============================================================================
// Application State
// =============================================================================

/// Shared application state.
///
/// `#[non_exhaustive]`: only [`build_app_state`](super::api::build_app_state)
/// constructs one, and it grows a field whenever the server grows a knob.
/// Out-of-crate callers get it from there, never by struct literal.
#[non_exhaustive]
pub struct AppState {
    /// Model behind RwLock for hot-swapping
    pub model: RwLock<Arc<dyn Model>>,
    pub tokenizer: RwLock<Arc<Tokenizer>>,
    pub config: RwLock<ModelConfig>,
    pub model_name: RwLock<String>,
    pub model_path: RwLock<String>,
    pub chat_template: RwLock<ChatTemplate>,
    pub backend: RwLock<Arc<dyn Backend>>,
    /// Whether this node's own tensor work runs on a GPU. Needed here (not
    /// just at startup) because a hot-swap rebuilds the model and must make
    /// the same choice the first load did.
    pub use_gpu: bool,
    /// The cluster TOML this server was started with, when its model runs
    /// across gRPC shards. `None` for a locally loaded model.
    ///
    /// A distributed model is not something this process can rebuild on the
    /// fly: the shards each hold a range of a checkpoint they loaded from
    /// their own disk, and swapping it means re-running `LoadLocal`
    /// everywhere with a new topology. So hot-reload is refused rather than
    /// half-done -- see `reload_model_from_path`.
    pub distributed_cluster: Option<String>,
    /// Semaphore for concurrency control (replaces inference_lock)
    pub inference_semaphore: Arc<Semaphore>,
    /// Request queue
    pub request_queue: RequestQueue,
    /// Compiled GGUF Jinja chat template; `None` when the model has none.
    pub renderer: RwLock<Option<Arc<crate::chat::PromptRenderer>>>,
    /// How this model spells tool calls in its output.
    pub tool_format: RwLock<crate::chat::ToolFormat>,
    /// Token ids that end a turn (eos/eot/eom and role-switch markers).
    pub eog_ids: RwLock<Vec<u32>>,
    /// Whether prompts get a BOS token prepended (`tokenizer.ggml.add_bos_token`).
    pub add_bos: RwLock<bool>,
    /// Held for the whole of a model reload, so reloads never overlap (see
    /// `reload_model_from_path`).
    pub reload_lock: tokio::sync::Mutex<()>,
    /// Makes a reload's swap atomic for requests: the reload holds it for
    /// writing while it replaces the model, tokenizer, config, template and
    /// the rest; a request holds it for reading only while it copies their
    /// handles out (`ModelSnapshot::take` and the like), so it never pairs
    /// the new model with the old tokenizer or template — and a reload's
    /// swap (with the requests queued behind it) waits for those brief
    /// copies, never for a generation. Taken before any of the fields' own
    /// locks, never while holding one, and never twice by one task.
    pub swap_lock: RwLock<()>,
    /// `--max-context-len` (0 = each model's native length), applied to a
    /// reloaded model exactly as to the one loaded at startup.
    pub max_context_len: usize,
    /// Test seam: this many of the next reload load attempts fail as if the
    /// GPU engine's init had.
    #[cfg(test)]
    pub(crate) fail_reload_loads: std::sync::atomic::AtomicUsize,
    /// Test seam: reloads entering/leaving the reload lock, in order.
    #[cfg(test)]
    pub(crate) reload_events: std::sync::Mutex<Vec<&'static str>>,
}

/// An [`InferenceContext`] that releases its sequence when it goes away.
///
/// A local model keeps a sequence's whole state inside the context, so
/// dropping it frees everything. A distributed model does not: the shards
/// hold one KV cache per `sequence_id`, capped at the cluster's
/// `max_sequences`, and they only learn a sequence is over when the
/// coordinator says so. Without this guard every served request would leak a
/// slot until the shards' LRU evicted it -- and with `max_sequences` requests
/// in flight, eviction lands on sequences that are still generating.
///
/// A guard rather than a call at the end of each handler because the paths
/// that must release are exactly the ones that do not reach the end: a client
/// that hangs up mid-stream drops the worker's channel and returns early, and
/// a failed forward breaks out of the loop. `Drop` covers all of them,
/// including a panic.
pub(super) struct SequenceGuard {
    model: Arc<dyn Model>,
    ctx: crate::model::InferenceContext,
}

impl SequenceGuard {
    pub(super) fn new(model: Arc<dyn Model>, backend: Arc<dyn Backend>) -> Self {
        let ctx = model.create_context(backend);
        Self { model, ctx }
    }
}

impl std::ops::Deref for SequenceGuard {
    type Target = crate::model::InferenceContext;
    fn deref(&self) -> &Self::Target {
        &self.ctx
    }
}

impl std::ops::DerefMut for SequenceGuard {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.ctx
    }
}

impl Drop for SequenceGuard {
    fn drop(&mut self) {
        // Advisory: the sequence is finished either way, and the shards'
        // LRU reclaims a slot we failed to hand back. Never panic in drop.
        //
        // A distributed release asks every shard and aggregates, so `e`
        // names each shard that refused or timed out -- which is the
        // operational signal here, since a shard that keeps failing is
        // leaking a `max_sequences` slot per request.
        if let Err(e) = self.model.release_sequence(&self.ctx) {
            tracing::warn!(
                sequence_id = self.ctx.sequence_id,
                "releasing the sequence failed: {e}"
            );
        }
    }
}

/// Every queue slot is taken, so a new request cannot be admitted.
///
/// Carries the depth it was refused against, and the `Display` impl states
/// it -- the 429 body is `e.to_string()`, so a client is told what the limit
/// actually is rather than just "busy".
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("request queue is full ({max_queue_depth} waiting)")]
pub struct QueueFull {
    /// The configured `max_queue_depth` this request was refused against.
    pub max_queue_depth: usize,
}

/// FIFO request queue with configurable depth.
///
/// The two counters are `AtomicUsize`, not `Mutex<usize>`. `Drop` cannot
/// await, so the guards used to decrement through `try_lock` and simply skip
/// the decrement when another task held the lock -- a lost decrement that
/// never came back, ratcheting `queue_depth` upward until every request got
/// a 429 for the life of the process. Contention on these counters became
/// reachable the moment `max_concurrent` stopped being hardcoded to 1.
/// `fetch_sub` cannot fail and needs no lock.
pub struct RequestQueue {
    pub max_queue_depth: usize,
    pub max_concurrent: usize,
    // Atomics, not mutexes: these are decremented from `Drop`, which cannot
    // await. A `try_lock` there silently skipped the decrement whenever the
    // lock was contended, permanently leaking a queue slot until the process
    // was restarted.
    active: AtomicUsize,
    queue_depth: AtomicUsize,
}

impl RequestQueue {
    pub fn new(max_queue_depth: usize, max_concurrent: usize) -> Self {
        Self {
            max_queue_depth,
            max_concurrent,
            active: AtomicUsize::new(0),
            queue_depth: AtomicUsize::new(0),
        }
    }

    /// Reserve one queue slot, or report the queue full.
    ///
    /// A CAS loop rather than `fetch_add`-then-check: incrementing first and
    /// backing out lets a burst of rejected requests push the observed depth
    /// past `max_queue_depth`, which `/v1/queue/status` would then report.
    /// Compare-and-swap rather than a lock for the same reason the counters
    /// are atomics: `Drop` releases the slot and cannot await, so the two
    /// sides have to agree without one.
    fn reserve_slot(&self) -> Result<(), QueueFull> {
        let mut depth = self.queue_depth.load(Ordering::Acquire);
        loop {
            if depth >= self.max_queue_depth {
                return Err(QueueFull {
                    max_queue_depth: self.max_queue_depth,
                });
            }
            match self.queue_depth.compare_exchange_weak(
                depth,
                depth + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Ok(()),
                Err(observed) => depth = observed,
            }
        }
    }

    /// Give back a queue slot. Saturating, so a double release can never
    /// wrap the counter to `usize::MAX` and wedge the server.
    fn release_slot(&self) {
        let _ = self
            .queue_depth
            .try_update(Ordering::AcqRel, Ordering::Acquire, |d| d.checked_sub(1));
    }

    fn promote_to_active(&self) {
        self.active.fetch_add(1, Ordering::AcqRel);
    }

    fn release_active(&self) {
        let _ = self
            .active
            .try_update(Ordering::AcqRel, Ordering::Acquire, |a| a.checked_sub(1));
    }

    /// Try to enqueue a request, returning the guard that owns the slot.
    ///
    /// The guard is returned rather than the reservation being tracked by
    /// hand: the caller then cannot await anything without the slot already
    /// having an owner, which is what stops a cancelled request leaking it.
    ///
    /// The error is a named type rather than `()` because `RequestQueue` is
    /// re-exported from the crate root: a `Result<_, ()>` on a public API
    /// tells a caller nothing about why it failed, and `clippy` refuses it
    /// on externally reachable items.
    pub fn try_enqueue(&self) -> Result<QueueGuard<'_>, QueueFull> {
        self.reserve_slot()?;
        Ok(QueueGuard {
            queue: self,
            promoted: false,
        })
    }

    pub fn active_count(&self) -> usize {
        self.active.load(Ordering::Acquire)
    }

    pub fn queued_count(&self) -> usize {
        self.queue_depth.load(Ordering::Acquire)
    }
}

pub struct QueueGuard<'a> {
    queue: &'a RequestQueue,
    promoted: bool,
}

impl QueueGuard<'_> {
    pub fn promote(&mut self) {
        self.queue.promote_to_active();
        self.promoted = true;
    }
}

impl Drop for QueueGuard<'_> {
    fn drop(&mut self) {
        self.queue.release_slot();
        if self.promoted {
            self.queue.release_active();
        }
    }
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Owned analogue of [`QueueGuard`] that holds an `Arc<AppState>` instead of
/// borrowing it, so a request's queue slot can travel with the blocking task
/// that does its work (see `InferenceSlot`) rather than live and die with the
/// handler. On drop it
/// releases both the queue-depth and active-request counters, mirroring
/// `QueueGuard`'s post-`promote` accounting.
pub struct OwnedQueueGuard {
    state: Arc<AppState>,
    /// Whether the request reached the active set. A guard that is dropped
    /// while still parked on the semaphore -- an SSE client that disconnects
    /// before its turn, which drops the whole handler future -- never
    /// incremented `active`, so its `Drop` must not decrement it.
    promoted: bool,
}

impl OwnedQueueGuard {
    fn promote(&mut self) {
        self.state
            .request_queue
            .active
            .fetch_add(1, Ordering::AcqRel);
        self.promoted = true;
    }
}

impl Drop for OwnedQueueGuard {
    fn drop(&mut self) {
        self.state.request_queue.release_slot();
        if self.promoted {
            self.state.request_queue.release_active();
        }
    }
}

/// Acquire a queue slot and the inference semaphore, returning an owned
/// permit and an [`OwnedQueueGuard`] so both can be moved into the `'static`
/// blocking work that uses them (see `InferenceSlot`), which may keep
/// running after the handler has returned.
// `Response` is axum's own type and is genuinely large, but it IS the error
// here: these helpers return an already-rendered HTTP response for the
// failure path. Boxing it to satisfy the lint would add an allocation on
// every rejected request -- the hot path for the 429 this exists to send --
// and every caller would have to unbox before returning it to axum.
#[allow(clippy::result_large_err)]
pub(super) async fn acquire_inference_slot_owned(
    state: Arc<AppState>,
) -> Result<(OwnedSemaphorePermit, OwnedQueueGuard), Response> {
    // Enqueue (bounded by max_queue_depth). The guard is constructed from the
    // reservation IMMEDIATELY, before the `.await` below: axum drops the
    // handler future when a client disconnects, and a reservation that is not
    // owned by a guard at that moment is leaked for the lifetime of the
    // process. Enough of those and `max_queue_depth` is exhausted by clients
    // that are no longer connected, so the server 429s everything until it is
    // restarted. This is why `RequestQueue::try_enqueue` returns its guard
    // before awaiting, and the two paths must stay symmetric.
    if let Err(e) = state.request_queue.reserve_slot() {
        let error = ErrorResponse::new(format!("Server overloaded: {e}"), "rate_limit_exceeded");
        return Err((StatusCode::TOO_MANY_REQUESTS, Json(error)).into_response());
    }
    let mut guard = OwnedQueueGuard {
        state: Arc::clone(&state),
        promoted: false,
    };

    // Wait for a semaphore permit (FIFO by tokio Semaphore fairness).
    // Dropping `guard` on either exit gives the queue slot back; releasing it
    // by hand here would double-release and steal another request's slot.
    let permit = match state.inference_semaphore.clone().acquire_owned().await {
        Ok(p) => p,
        Err(_) => {
            let error = ErrorResponse::new("Server shutting down", "server_error");
            return Err((StatusCode::SERVICE_UNAVAILABLE, Json(error)).into_response());
        }
    };

    guard.promote();

    Ok((permit, guard))
}

// =============================================================================
// Health & Models
// =============================================================================

pub async fn health(State(state): State<Arc<AppState>>) -> Json<HealthResponse> {
    let (max_seq_len, model_name) = {
        let _swap = state.swap_lock.read().await;
        (
            state.config.read().await.max_seq_len,
            state.model_name.read().await.clone(),
        )
    };
    Json(HealthResponse {
        status: "ok".to_string(),
        model: model_name,
        context_size: max_seq_len,
    })
}

pub async fn list_models(State(state): State<Arc<AppState>>) -> Json<ModelsResponse> {
    let model_name = state.model_name.read().await;
    Json(ModelsResponse {
        object: "list".to_string(),
        data: vec![ModelInfo {
            id: model_name.clone(),
            object: "model".to_string(),
            created: now_secs(),
            owned_by: "llama-rs".to_string(),
        }],
    })
}

// =============================================================================
// Queue Status
// =============================================================================

pub async fn queue_status(State(state): State<Arc<AppState>>) -> Json<QueueStatusResponse> {
    Json(QueueStatusResponse {
        active_requests: state.request_queue.active_count(),
        queued_requests: state.request_queue.queued_count(),
        max_queue_depth: state.request_queue.max_queue_depth,
        max_concurrent: state.request_queue.max_concurrent,
    })
}

// =============================================================================
// Embeddings
// =============================================================================

pub async fn embeddings(
    State(state): State<Arc<AppState>>,
    Json(request): Json<EmbeddingRequest>,
) -> Response {
    // Validate encoding_format up front, before taking a queue slot: "float"
    // (default) returns raw arrays, "base64" returns little-endian f32 bytes
    // as base64; anything else is a 400.
    match request.encoding_format.as_str() {
        "float" | "base64" => {}
        other => {
            let error = ErrorResponse::new(
                format!("Unknown encoding_format: {}", other),
                "invalid_request_error",
            );
            return (StatusCode::BAD_REQUEST, Json(error)).into_response();
        }
    }

    let slot = match acquire_inference_slot_owned(Arc::clone(&state)).await {
        Ok(v) => v,
        Err(r) => return r,
    };

    let texts = match request.input {
        EmbeddingInput::Single(ref s) => vec![s.as_str()],
        EmbeddingInput::Batch(ref v) => v.iter().map(|s| s.as_str()).collect(),
    };

    let snap = ModelSnapshot::take(&state).await;
    let texts: Vec<String> = texts.iter().map(|s| s.to_string()).collect();
    // Every forward is blocking work: run the batch on tokio's blocking
    // pool, holding the inference slot for as long as it runs (see
    // `InferenceSlot`) and stopping between texts if the client goes away.
    let cancel = CancelOnDrop::new();
    let cancelled = cancel.flag();
    let computed = tokio::task::spawn_blocking(
        move || -> Result<(Vec<EmbeddingData>, usize, String), (StatusCode, ErrorResponse)> {
            let _slot = slot;
            let ModelSnapshot {
                model,
                tokenizer,
                config,
                backend,
                model_name,
                ..
            } = &snap;
            let extractor = EmbeddingExtractor::new(EmbeddingConfig::default(), config);
            let mut results = Vec::with_capacity(texts.len());
            let mut total_prompt_tokens = 0usize;
            for (i, text) in texts.iter().enumerate() {
                if cancelled.load(std::sync::atomic::Ordering::Relaxed) {
                    return Err((
                        StatusCode::INTERNAL_SERVER_ERROR,
                        ErrorResponse::new(
                            "the request was cancelled (client disconnected)",
                            "server_error",
                        ),
                    ));
                }
                let tokens = tokenizer.encode(text, true).map_err(|e| {
                    (
                        StatusCode::BAD_REQUEST,
                        ErrorResponse::new(
                            format!("Tokenization failed: {}", e),
                            "invalid_request_error",
                        ),
                    )
                })?;
                total_prompt_tokens += tokens.len();

                // One sequence per text, released as soon as its embedding
                // is out.
                let mut ctx = SequenceGuard::new(Arc::clone(model), backend.clone());
                let embedding = extractor
                    .embed_text(model.as_ref(), tokenizer, &mut ctx, text)
                    .map_err(|e| {
                        (
                            StatusCode::INTERNAL_SERVER_ERROR,
                            ErrorResponse::new(format!("Embedding failed: {}", e), "server_error"),
                        )
                    })?;
                results.push(EmbeddingData {
                    object: "embedding".to_string(),
                    embedding,
                    index: i,
                });
            }
            Ok((results, total_prompt_tokens, model_name.clone()))
        },
    )
    .await;
    drop(cancel);
    let (results, total_prompt_tokens, model_name) = match computed {
        Ok(Ok(done)) => done,
        Ok(Err((status, error))) => {
            return (status, Json(error)).into_response();
        }
        Err(e) => {
            let error = ErrorResponse::new(format!("embedding task failed: {e}"), "server_error");
            return (StatusCode::INTERNAL_SERVER_ERROR, Json(error)).into_response();
        }
    };

    if request.encoding_format == "base64" {
        // base64 format: the `embedding` field becomes a base64 string of the
        // little-endian f32 bytes instead of a JSON number array. Built as a
        // serde_json::Value since EmbeddingData::embedding is typed Vec<f32>.
        let data: Vec<serde_json::Value> = results
            .into_iter()
            .map(|d| {
                serde_json::json!({
                    "object": d.object,
                    "embedding": encode_f32_base64(&d.embedding),
                    "index": d.index,
                })
            })
            .collect();

        Json(serde_json::json!({
            "object": "list",
            "data": data,
            "model": model_name.clone(),
            "usage": {
                "prompt_tokens": total_prompt_tokens,
                "total_tokens": total_prompt_tokens,
            },
        }))
        .into_response()
    } else {
        Json(EmbeddingResponse {
            object: "list".to_string(),
            data: results,
            model: model_name.clone(),
            usage: EmbeddingUsage {
                prompt_tokens: total_prompt_tokens,
                total_tokens: total_prompt_tokens,
            },
        })
        .into_response()
    }
}

/// Encode f32 values as little-endian bytes, then standard (padded) base64.
/// Matches OpenAI's `encoding_format: "base64"` embedding representation. The
/// repo has no base64 dependency, so this is a small self-contained encoder.
fn encode_f32_base64(values: &[f32]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

    let mut bytes = Vec::with_capacity(values.len() * 4);
    for v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }

    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(ALPHABET[((n >> 18) & 0x3f) as usize] as char);
        out.push(ALPHABET[((n >> 12) & 0x3f) as usize] as char);
        out.push(if chunk.len() > 1 {
            ALPHABET[((n >> 6) & 0x3f) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            ALPHABET[(n & 0x3f) as usize] as char
        } else {
            '='
        });
    }
    out
}

// =============================================================================
// Chat Completions (with function calling)
// =============================================================================

pub async fn chat_completions(
    State(state): State<Arc<AppState>>,
    Json(request): Json<ChatCompletionRequest>,
) -> Response {
    // Real per-token streaming lives on its own path: it acquires an *owned*
    // queue slot and drives generation inside a blocking task, emitting SSE
    // deltas as each token is produced (rather than generating to completion
    // first). See `stream_chat_completion`.
    if request.stream {
        return match stream_chat_completion(state, request).await {
            Ok(resp) => resp,
            Err(resp) => resp,
        };
    }

    let slot = match acquire_inference_slot_owned(Arc::clone(&state)).await {
        Ok(v) => v,
        Err(r) => return r,
    };

    let created = now_secs();
    let request_id = format!("chatcmpl-{}", created);

    let snap = ModelSnapshot::take(&state).await;

    let prompt = render_chat_prompt(
        &request.messages,
        &snap.chat_template,
        request.tools.as_deref(),
    );

    let sampler_config = SamplerConfig {
        temperature: request.temperature,
        top_p: request.top_p,
        frequency_penalty: request.frequency_penalty,
        presence_penalty: request.presence_penalty,
        ..Default::default()
    };

    let has_tools = request.tools.is_some();
    let forced_function = forced_function(&request.tool_choice);

    let model_name = snap.model_name.clone();
    match generate_response(
        snap,
        slot,
        prompt,
        request.max_tokens,
        sampler_config,
        request.stop.clone(),
        has_tools,
    )
    .await
    {
        Ok((response_text, prompt_tokens, completion_tokens, gen_finish)) => {
            let (message, finish_reason) = if has_tools {
                match parse_tool_calls(&response_text, forced_function.as_deref()) {
                    Some(tool_calls) => (
                        ChatMessage {
                            role: Role::Assistant,
                            content: String::new(),
                            tool_calls: Some(tool_calls),
                            tool_call_id: None,
                        },
                        "tool_calls".to_string(),
                    ),
                    None => (
                        ChatMessage {
                            role: Role::Assistant,
                            content: response_text.clone(),
                            tool_calls: None,
                            tool_call_id: None,
                        },
                        gen_finish.clone(),
                    ),
                }
            } else {
                (
                    ChatMessage {
                        role: Role::Assistant,
                        content: response_text.clone(),
                        tool_calls: None,
                        tool_call_id: None,
                    },
                    gen_finish.clone(),
                )
            };

            // Streaming (`request.stream == true`) is handled earlier by
            // `stream_chat_completion`; this path is the non-streaming JSON body.
            let response = ChatCompletionResponse {
                id: request_id,
                object: "chat.completion".to_string(),
                created,
                model: model_name.clone(),
                choices: vec![ChatCompletionChoice {
                    index: 0,
                    message,
                    finish_reason,
                }],
                usage: Usage {
                    prompt_tokens,
                    completion_tokens,
                    total_tokens: prompt_tokens + completion_tokens,
                },
            };
            Json(response).into_response()
        }
        Err(e) => {
            let error = ErrorResponse::new(e.to_string(), "server_error");
            (StatusCode::INTERNAL_SERVER_ERROR, Json(error)).into_response()
        }
    }
}

// =============================================================================
// Text Completions
// =============================================================================

pub async fn completions(
    State(state): State<Arc<AppState>>,
    Json(request): Json<CompletionRequest>,
) -> Response {
    // Streaming is not wired for /v1/completions: the chat SSE helper emits
    // `chat.completion.chunk` objects, which are the wrong schema for a text
    // completion. Rather than silently downgrade `stream:true` to a non-SSE
    // body, reject it explicitly so clients don't wait forever for SSE frames.
    if request.stream {
        let error = ErrorResponse::new(
            "Streaming is not supported on /v1/completions; set \"stream\": false",
            "invalid_request_error",
        );
        return (StatusCode::BAD_REQUEST, Json(error)).into_response();
    }

    let slot = match acquire_inference_slot_owned(Arc::clone(&state)).await {
        Ok(v) => v,
        Err(r) => return r,
    };

    let created = now_secs();
    let request_id = format!("cmpl-{}", created);
    let snap = ModelSnapshot::take(&state).await;

    let sampler_config = SamplerConfig {
        temperature: request.temperature,
        top_p: request.top_p,
        ..Default::default()
    };

    let model_name = snap.model_name.clone();
    match generate_response(
        snap,
        slot,
        request.prompt.clone(),
        request.max_tokens,
        sampler_config,
        request.stop.clone(),
        false,
    )
    .await
    {
        Ok((response_text, prompt_tokens, completion_tokens, finish_reason)) => {
            let response = CompletionResponse {
                id: request_id,
                object: "text_completion".to_string(),
                created,
                model: model_name.clone(),
                choices: vec![CompletionChoice {
                    text: response_text,
                    index: 0,
                    finish_reason,
                }],
                usage: Usage {
                    prompt_tokens,
                    completion_tokens,
                    total_tokens: prompt_tokens + completion_tokens,
                },
            };
            Json(response).into_response()
        }
        Err(e) => {
            let error = ErrorResponse::new(e.to_string(), "server_error");
            (StatusCode::INTERNAL_SERVER_ERROR, Json(error)).into_response()
        }
    }
}

// =============================================================================
// Model Hot-Swap
// =============================================================================

/// The one wording for "this server serves a distributed model, so it cannot
/// reload one".
///
/// Both the `/v1/models/load` 409 and `reload_model_from_path`'s `Err` say
/// this, and two copies of a paragraph drift. It deliberately does NOT name
/// the cluster TOML: `/v1/models/load` is unauthenticated, and a filesystem
/// path discloses the deployment layout to anyone who can reach the port.
/// The path is logged server-side at the two call sites instead.
fn distributed_reload_refusal() -> &'static str {
    "this server runs its model across a shard cluster; hot-reload is not supported for a \
     distributed model. Restart llama-rs-server (and the shards) with the checkpoint and \
     cluster TOML you want."
}

pub async fn load_model(
    State(state): State<Arc<AppState>>,
    Json(request): Json<LoadModelRequest>,
) -> Response {
    tracing::info!("Hot-swap: loading model from {}", request.model_path);

    // A distributed server cannot swap its model (see
    // `reload_model_from_path`). Answer 409 rather than 500: nothing failed,
    // the request is impossible for this server's configuration.
    if let Some(cluster) = &state.distributed_cluster {
        // The cluster TOML's path is deployment layout and this endpoint is
        // unauthenticated, so it goes in the log, not the response body.
        tracing::warn!(
            cluster = %cluster,
            "hot-reload refused: this server serves a distributed model"
        );
        let error = ErrorResponse::new(distributed_reload_refusal(), "invalid_request_error");
        return (StatusCode::CONFLICT, Json(error)).into_response();
    }

    match reload_model_from_path(&state, &request.model_path).await {
        Ok((name, ctx_size)) => Json(LoadModelResponse {
            status: "loaded".to_string(),
            model: name,
            context_size: ctx_size,
        })
        .into_response(),
        Err(e) => {
            let error = ErrorResponse::new(format!("Model load failed: {}", e), "server_error");
            (StatusCode::INTERNAL_SERVER_ERROR, Json(error)).into_response()
        }
    }
}

/// Reload model, swapping all state atomically.
///
/// Refused outright on a distributed server. The model there is not this
/// process's to rebuild: its layers live on shards that loaded them from
/// their own copies of a checkpoint, sized by a cluster TOML read at
/// startup, and every in-flight request holds a sequence on all of them.
/// Swapping the local half while the shards keep serving the old weights
/// would answer with silent garbage, so this says so instead -- an operator
/// reconfigures a cluster by restarting the server (and the shards) against
/// a new TOML.
///
/// The reload runs as its own task, so it finishes (or fails cleanly) even
/// if the caller's future is dropped mid-way — e.g. an HTTP client that
/// times out during the load. Cancelling it part-way would leave the
/// current model's device caches released for good, or the swap half-done.
/// Reloads are serialised (`AppState::reload_lock`).
pub async fn reload_model_from_path(
    state: &Arc<AppState>,
    model_path: &str,
) -> Result<(String, usize), Box<dyn std::error::Error + Send + Sync>> {
    spawn_reload(state, Some(model_path.to_string())).await
}

/// Reload the checkpoint the server is serving now (SIGHUP). "Now" is read
/// once this reload holds the reload lock, so a reload already in flight to
/// another checkpoint is not undone by a stale path read before it.
pub async fn reload_current_model(
    state: &Arc<AppState>,
) -> Result<(String, usize), Box<dyn std::error::Error + Send + Sync>> {
    spawn_reload(state, None).await
}

/// Run a reload of `model_path` (`None` = the current model's path) as its
/// own task, holding the reload lock throughout.
async fn spawn_reload(
    state: &Arc<AppState>,
    model_path: Option<String>,
) -> Result<(String, usize), Box<dyn std::error::Error + Send + Sync>> {
    if let Some(cluster) = &state.distributed_cluster {
        tracing::warn!(
            cluster = %cluster,
            "model reload refused: this server serves a distributed model"
        );
        return Err(distributed_reload_refusal().into());
    }
    let state = Arc::clone(state);
    tokio::spawn(async move {
        // One reload at a time: two overlapping reloads (SIGHUP and
        // `/v1/models/load`) would each release and restore the current
        // model's caches, and one's restore could refill the cache while
        // the other is still building its replacement.
        let _reload = state.reload_lock.lock().await;
        #[cfg(test)]
        let _event = ReloadEvent::enter(&state);
        let model_path = match model_path {
            Some(path) => path,
            None => state.model_path.read().await.clone(),
        };
        reload_model_locked(&state, &model_path).await
    })
    .await
    .map_err(|e| format!("model reload task failed: {e}"))?
}

/// Test-only record of reloads entering and leaving the reload lock's
/// critical section, so a test can check they never overlap.
#[cfg(test)]
struct ReloadEvent<'a>(&'a AppState);

#[cfg(test)]
impl<'a> ReloadEvent<'a> {
    fn enter(state: &'a AppState) -> Self {
        state.reload_events.lock().unwrap().push("enter");
        Self(state)
    }
}

#[cfg(test)]
impl Drop for ReloadEvent<'_> {
    fn drop(&mut self) {
        self.0.reload_events.lock().unwrap().push("exit");
    }
}

/// The body of a reload; the caller holds `AppState::reload_lock`.
async fn reload_model_locked(
    state: &AppState,
    model_path: &str,
) -> Result<(String, usize), Box<dyn std::error::Error + Send + Sync>> {
    // The current model stays loaded — and keeps serving — until the swap
    // below, so the new one is built next to it.
    //
    // Open and parse the checkpoint first (cheap: header and tensor index):
    // a reload that fails that — a mistyped path, not a GGUF — fails before
    // anything else happens.
    let probe_path = model_path.to_string();
    let architecture = tokio::task::spawn_blocking(move || {
        crate::gguf::GgufFile::open(&probe_path).map(|g| {
            g.data
                .get_string("general.architecture")
                .map(crate::model::Architecture::from_gguf_str)
        })
    })
    .await
    .map_err(|e| format!("model reload check failed: {e}"))??;
    let current = state.model.read().await.clone();
    // A qwen4exp checkpoint's GPU load does not fail when VRAM runs short:
    // its engine tiers degrade (fused → per-op → CPU) and still return a
    // model. Building it next to a full cache would quietly land it on a
    // slower tier, so give the cache back up front for it.
    let release_first = state.use_gpu && architecture == Some(crate::model::Architecture::Qwen4Exp);
    if release_first {
        run_blocking_on_model(&current, |m| m.release_device_caches()).await;
    }

    // Build the replacement while the current model keeps its device
    // caches, so it serves at full speed meanwhile. Only if its GPU engine
    // fails to initialise (`GpuInitError` — e.g. it could not allocate
    // because the current model's VRAM expert cache holds the memory) have
    // the current model give back what it holds only as a re-fillable
    // cache, keep it given back (so requests still decoding on it cannot
    // refill it), and try once more — but only if that freed something: a
    // model with nothing to give back (a CPU model, a dense GPU engine, an
    // empty cache) would repeat a long load just to fail the same way, so
    // its hold is lifted again and the failure returned. Any other failure
    // would just repeat too, so it is returned as is. If the retry fails,
    // restore the cache and keep serving. (While the first build runs, the current model's budget
    // was derived before the replacement allocated; a decode refilling its
    // cache then may hit its degrade-and-retry once — a brief slowdown, and
    // the next sequence re-derives it.)
    let loaded = match load_replacement(state, model_path).await {
        Ok(loaded) => loaded,
        Err(first) if release_first || !first.is::<super::api::GpuInitError>() => {
            if release_first {
                tracing::error!("model reload failed, keeping the current model: {first}");
                run_blocking_on_model(&current, |m| m.restore_device_caches()).await;
            }
            return Err(first);
        }
        Err(first) => {
            let freed = run_blocking_on_model(&current, |m| m.release_device_caches())
                .await
                .unwrap_or(0);
            if freed == 0 {
                tracing::error!(
                    "model reload failed, keeping the current model (it had no device \
                     cache to release, so a retry would fail the same way): {first}"
                );
                // The release may still have put an (empty) cache on hold.
                run_blocking_on_model(&current, |m| m.restore_device_caches()).await;
                return Err(first);
            }
            tracing::warn!(
                "model reload: building the replacement failed ({first}); released {freed} \
                 bytes of the current model's device caches, retrying once"
            );
            match load_replacement(state, model_path).await {
                Ok(loaded) => loaded,
                Err(e) => {
                    tracing::error!("model reload failed, keeping the current model: {e}");
                    run_blocking_on_model(&current, |m| m.restore_device_caches()).await;
                    return Err(e);
                }
            }
        }
    };
    drop(current);

    let name = std::path::Path::new(model_path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("llama")
        .to_string();
    let ctx_size = loaded.config.max_seq_len;

    // Swap atomically: requests read these under `swap_lock` (read), so
    // none sees a mix of the old and new model's parts.
    #[cfg(test)]
    state.reload_events.lock().unwrap().push("swap_wait");
    let swap = state.swap_lock.write().await;
    let old_model = std::mem::replace(&mut *state.model.write().await, loaded.model);
    *state.tokenizer.write().await = Arc::new(loaded.tokenizer);
    *state.config.write().await = loaded.config;
    *state.model_name.write().await = name.clone();
    *state.model_path.write().await = model_path.to_string();
    *state.chat_template.write().await = loaded.chat_template;
    *state.backend.write().await = loaded.backend;
    *state.renderer.write().await = loaded.chat_setup.renderer;
    *state.tool_format.write().await = loaded.chat_setup.tool_format;
    *state.eog_ids.write().await = loaded.chat_setup.eog_ids;
    *state.add_bos.write().await = loaded.chat_setup.add_bos;
    drop(swap);
    // Dropping the last handle to the old model frees its whole engine
    // (device buffers and host weights): blocking work, off the executor.
    if let Err(e) = tokio::task::spawn_blocking(move || drop(old_model)).await {
        tracing::warn!("dropping the replaced model panicked: {e}");
    }

    // The new model's default expert-cache budget was sized while the old
    // model was still resident. Re-size it now that the swap has dropped
    // this server's handle to the old one (requests still holding it delay
    // that; a later sequence start re-sizes again once they finish).
    let current = state.model.read().await.clone();
    run_blocking_on_model(&current, |m| m.restore_device_caches()).await;

    tracing::info!("Hot-swap complete: {} (ctx={})", name, ctx_size);
    Ok((name, ctx_size))
}

/// Load `model_path` exactly as startup does (context clamp,
/// per-architecture builder, GPU engine choice): blocking work, on tokio's
/// blocking pool.
async fn load_replacement(
    state: &AppState,
    model_path: &str,
) -> Result<super::api::LoadedModel, Box<dyn std::error::Error + Send + Sync>> {
    #[cfg(test)]
    let injected_failure = state
        .fail_reload_loads
        .try_update(
            std::sync::atomic::Ordering::SeqCst,
            std::sync::atomic::Ordering::SeqCst,
            |n| n.checked_sub(1),
        )
        .is_ok();
    #[cfg(not(test))]
    let injected_failure = false;
    let (path, max_context_len, use_gpu) =
        (model_path.to_string(), state.max_context_len, state.use_gpu);
    tokio::task::spawn_blocking(move || {
        if injected_failure {
            let injected: Box<dyn std::error::Error + Send + Sync> = Box::new(
                super::api::GpuInitError("injected GPU init failure (test seam)".to_string()),
            );
            return Err(injected);
        }
        super::api::load_local_model_from(&path, max_context_len, use_gpu)
    })
    .await
    .map_err(|e| -> Box<dyn std::error::Error + Send + Sync> {
        format!("model load task failed: {e}").into()
    })
    .and_then(|r| r)
}

/// Run a blocking `Model` call (one that may wait on the engine's lock and
/// synchronize the device) on tokio's blocking pool, not on an executor
/// thread. `None` if the call panicked.
async fn run_blocking_on_model<T: Send + 'static>(
    model: &Arc<dyn Model>,
    f: fn(&dyn Model) -> T,
) -> Option<T> {
    let model = Arc::clone(model);
    match tokio::task::spawn_blocking(move || f(model.as_ref())).await {
        Ok(v) => Some(v),
        Err(e) => {
            tracing::warn!("device-cache call on the model panicked: {e}");
            None
        }
    }
}

// =============================================================================
// Internal helpers
// =============================================================================

/// The BOS policy a direct OpenAI request encodes with.
///
/// The server's handlers call `tokenizer.encode(prompt, true)` unconditionally
/// rather than consulting `state.add_bos`: the `tokenizer.ggml.add_bos_token`
/// key is already folded into `Tokenizer::encode`'s byte-level-BPE / explicit
/// BOS handling, so the handler's literal `true` is the effective policy. The
/// cluster router shares this constant so its parity with the direct path is
/// real rather than test-only configuration.
#[cfg(feature = "cluster")]
pub(crate) const OPENAI_ADD_BOS: bool = true;

/// Render a chat request exactly as the direct OpenAI handler does, so the
/// gateway router and `POST /v1/chat/completions` cannot drift: the gateway
/// calls this same function, so their prompts agree by construction.
///
/// # Pre-existing discrepancy, deliberately not fixed here
///
/// The OpenAI path has never evaluated a checkpoint's Jinja
/// `tokenizer.chat_template`. Before this helper existed the handler called
/// [`format_chat_messages`] directly and only the Anthropic endpoint read
/// `AppState::renderer`, so a template-carrying checkpoint gets the hard-coded
/// dialect from [`crate::chat::legacy`] on this path. Making the handler
/// Jinja-aware would change every direct-server user's prompt and is out of
/// scope for the cluster work; this helper reproduces the shipped behaviour
/// instead, and the gateway inherits it.
pub(crate) fn render_chat_prompt(
    messages: &[ChatMessage],
    template: &ChatTemplate,
    tools: Option<&[ToolDefinition]>,
) -> String {
    format_chat_messages(messages, template, tools)
}

/// Format chat messages into a prompt string, optionally injecting tool definitions.
///
/// Thin adapter over [`crate::chat::legacy`], which is shared with the
/// Anthropic Messages endpoint so both fallback prompts stay identical. The
/// OpenAI handler reaches it through [`render_chat_prompt`].
pub(crate) fn format_chat_messages(
    messages: &[ChatMessage],
    template: &ChatTemplate,
    tools: Option<&[ToolDefinition]>,
) -> String {
    let mut hf: Vec<serde_json::Value> = messages
        .iter()
        .map(|m| {
            // `Role` is `#[serde(rename_all = "lowercase")]`, so serializing
            // it gives exactly the strings the HF shape wants.
            let mut v = serde_json::json!({"role": m.role, "content": m.content});
            if let Some(calls) = &m.tool_calls {
                v["tool_calls"] = serde_json::Value::Array(
                    calls
                        .iter()
                        .map(|c| {
                            let args: serde_json::Value =
                                serde_json::from_str(&c.function.arguments).unwrap_or_else(|_| {
                                    serde_json::Value::String(c.function.arguments.clone())
                                });
                            serde_json::json!({"id": c.id, "type": "function",
                                "function": {"name": c.function.name, "arguments": args}})
                        })
                        .collect(),
                );
            }
            if let Some(id) = &m.tool_call_id {
                v["tool_call_id"] = serde_json::Value::String(id.clone());
            }
            v
        })
        .collect();
    if let Some(tools) = tools
        && !tools.is_empty()
    {
        let hf_tools: Vec<serde_json::Value> = tools
            .iter()
            .map(|t| {
                serde_json::json!({"type": t.tool_type, "function": {
                    "name": t.function.name,
                    "description": t.function.description,
                    "parameters": t.function.parameters,
                }})
            })
            .collect();
        crate::chat::legacy::inject_system_section(
            &mut hf,
            &crate::chat::legacy::tools_section(&hf_tools),
        );
    }
    crate::chat::legacy::render(template, &hf)
}

/// The function name a request's `tool_choice` forces, if it names one.
///
/// Shared with the cluster gateway so a routed tools request resolves the same
/// forced name the direct handler would.
pub(crate) fn forced_function(tool_choice: &Option<ToolChoice>) -> Option<String> {
    match tool_choice {
        Some(ToolChoice::Specific { function, .. }) => Some(function.name.clone()),
        _ => None,
    }
}

/// Try to parse tool calls from the model's output.
/// Looks for JSON with a "tool_calls" array, or a single function call object.
pub(crate) fn parse_tool_calls(text: &str, forced_name: Option<&str>) -> Option<Vec<ToolCall>> {
    let trimmed = text.trim();

    // Try to find JSON in the response
    let json_str = extract_json_from_text(trimmed)?;
    let value: serde_json::Value = serde_json::from_str(&json_str).ok()?;

    let mut calls = Vec::new();

    if let Some(arr) = value.get("tool_calls").and_then(|v| v.as_array()) {
        for (i, item) in arr.iter().enumerate() {
            let name = forced_name
                .map(String::from)
                .or_else(|| item.get("name").and_then(|v| v.as_str()).map(String::from))?;
            let args = item
                .get("arguments")
                .map(|v| serde_json::to_string(v).unwrap_or_default())
                .unwrap_or_else(|| "{}".to_string());
            calls.push(ToolCall {
                id: format!("call_{}", i),
                call_type: "function".to_string(),
                function: FunctionCall {
                    name,
                    arguments: args,
                },
            });
        }
    } else if value.get("name").is_some() || forced_name.is_some() {
        let name = forced_name
            .map(String::from)
            .or_else(|| value.get("name").and_then(|v| v.as_str()).map(String::from))?;
        let args = value
            .get("arguments")
            .map(|v| serde_json::to_string(v).unwrap_or_default())
            .unwrap_or_else(|| "{}".to_string());
        calls.push(ToolCall {
            id: "call_0".to_string(),
            call_type: "function".to_string(),
            function: FunctionCall {
                name,
                arguments: args,
            },
        });
    }

    if calls.is_empty() { None } else { Some(calls) }
}

/// Extract the first JSON object from text (handles markdown code blocks, etc.)
fn extract_json_from_text(text: &str) -> Option<String> {
    // Try the whole text first
    if text.starts_with('{') && serde_json::from_str::<serde_json::Value>(text).is_ok() {
        return Some(text.to_string());
    }

    // Look for JSON inside code blocks
    if let Some(start) = text.find("```json") {
        let after = &text[start + 7..];
        if let Some(end) = after.find("```") {
            let candidate = after[..end].trim();
            if serde_json::from_str::<serde_json::Value>(candidate).is_ok() {
                return Some(candidate.to_string());
            }
        }
    }

    // Find first { and matching }
    let mut depth = 0i32;
    let mut start_idx = None;
    for (i, ch) in text.char_indices() {
        match ch {
            '{' => {
                if depth == 0 {
                    start_idx = Some(i);
                }
                depth += 1;
            }
            '}' => {
                depth -= 1;
                if depth == 0
                    && let Some(s) = start_idx
                {
                    let candidate = &text[s..=i];
                    if serde_json::from_str::<serde_json::Value>(candidate).is_ok() {
                        return Some(candidate.to_string());
                    }
                }
            }
            _ => {}
        }
    }

    None
}

/// The parts of the served model one request uses, read together under a
/// brief `AppState::swap_lock` read: handles and clones only, so the lock is
/// released before any work — a reload waiting to swap (and the requests
/// queued behind it, `/health` included) waits for snapshots, never for a
/// generation.
struct ModelSnapshot {
    model: BlockingDrop,
    tokenizer: Arc<Tokenizer>,
    config: ModelConfig,
    backend: Arc<dyn Backend>,
    chat_template: ChatTemplate,
    eog_ids: Vec<u32>,
    model_name: String,
}

/// A model handle whose drop runs on tokio's blocking pool: a request that
/// outlives a reload may hold the last handle to the model the reload
/// replaced, and dropping that frees the whole engine (device buffers, host
/// weights) — blocking work, kept off the executor. Every drop is handed
/// off (a non-last one is just a cheap decrement there): checking for the
/// last handle first would race with another holder dropping at the same
/// time, leaving the real last drop on the executor.
pub(super) struct BlockingDrop(Option<Arc<dyn Model>>);

impl BlockingDrop {
    pub(super) fn new(model: Arc<dyn Model>) -> Self {
        Self(Some(model))
    }
}

impl std::ops::Deref for BlockingDrop {
    type Target = Arc<dyn Model>;
    fn deref(&self) -> &Arc<dyn Model> {
        self.0
            .as_ref()
            .expect("a BlockingDrop holds its model until dropped")
    }
}

impl Drop for BlockingDrop {
    fn drop(&mut self) {
        if let Some(model) = self.0.take()
            && let Ok(handle) = tokio::runtime::Handle::try_current()
        {
            handle.spawn_blocking(move || drop(model));
        }
    }
}

impl ModelSnapshot {
    async fn take(state: &AppState) -> Self {
        let _swap = state.swap_lock.read().await;
        Self {
            model: BlockingDrop::new(state.model.read().await.clone()),
            tokenizer: state.tokenizer.read().await.clone(),
            config: state.config.read().await.clone(),
            backend: state.backend.read().await.clone(),
            chat_template: state.chat_template.read().await.clone(),
            eog_ids: state.eog_ids.read().await.clone(),
            model_name: state.model_name.read().await.clone(),
        }
    }
}

/// A request's inference slot: its semaphore permit and queue entry. It is
/// moved into the blocking task that does the request's work, so the slot is
/// held for exactly as long as that work runs — not for as long as the
/// handler future lives. A client that disconnects drops the handler, but a
/// blocking task cannot be aborted; were the slot released then, the next
/// request would be admitted while this one still drives the (single, on the
/// GPU engines) device sequence, and both would decode garbage.
type InferenceSlot = (OwnedSemaphorePermit, OwnedQueueGuard);

/// A client that keeps its connection open but stops reading fills a
/// worker's channel and would park the blocking thread -- holding an
/// inference slot, which on a GPU server is the only one -- for as long as
/// the socket lives. A streaming worker gives up on a send that stalls this
/// long.
pub(super) const SEND_STALL_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(120);

/// `blocking_send` bounded by [`SEND_STALL_TIMEOUT`]. Returns false when the
/// client is gone or has stopped consuming, which is the worker's cue to stop.
pub(super) fn send_bounded<T>(tx: &mpsc::Sender<T>, msg: T) -> bool {
    send_bounded_within(tx, msg, SEND_STALL_TIMEOUT)
}

/// [`send_bounded`] with an explicit stall limit.
fn send_bounded_within<T>(tx: &mpsc::Sender<T>, msg: T, stall: std::time::Duration) -> bool {
    use tokio::sync::mpsc::error::TrySendError;
    let deadline = std::time::Instant::now() + stall;
    let mut msg = msg;
    loop {
        match tx.try_send(msg) {
            Ok(()) => {
                return true;
            }
            Err(TrySendError::Closed(_)) => {
                return false;
            }
            Err(TrySendError::Full(returned)) => {
                if std::time::Instant::now() >= deadline {
                    tracing::warn!("client stopped reading; abandoning generation");
                    return false;
                }
                msg = returned;
                std::thread::sleep(std::time::Duration::from_millis(20));
            }
        }
    }
}

/// Set when dropped — held by a handler future, so it fires when the client
/// disconnects (axum drops the future) — and polled by the request's
/// blocking work, which then stops early instead of running to `max_tokens`.
struct CancelOnDrop(Arc<std::sync::atomic::AtomicBool>);

impl CancelOnDrop {
    fn new() -> Self {
        Self(Arc::new(std::sync::atomic::AtomicBool::new(false)))
    }

    fn flag(&self) -> Arc<std::sync::atomic::AtomicBool> {
        Arc::clone(&self.0)
    }
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Generate a text response with the model parts in `snap`. The prefill and
/// decode loop are blocking work (every forward), so they run on tokio's
/// blocking pool — an executor thread stays free for `/health`, other
/// requests and a reload's own steps while a long generation runs. `slot`
/// travels with that work; if the caller is dropped, the work stops before
/// its prefill or at the next token (the prefill itself is one forward call
/// and is not interrupted once started).
#[allow(clippy::too_many_arguments)]
async fn generate_response(
    snap: ModelSnapshot,
    slot: InferenceSlot,
    prompt: String,
    max_tokens: usize,
    sampler_config: SamplerConfig,
    stop_sequences: Option<Vec<String>>,
    use_json_grammar: bool,
) -> Result<(String, usize, usize, String), Box<dyn std::error::Error + Send + Sync>> {
    let cancel = CancelOnDrop::new();
    let cancelled = cancel.flag();
    let result = tokio::task::spawn_blocking(move || {
        let _slot = slot;
        generate_response_blocking(
            &snap,
            &prompt,
            max_tokens,
            sampler_config,
            stop_sequences.as_deref(),
            use_json_grammar,
            &cancelled,
        )
    })
    .await
    .map_err(|e| format!("generation task failed: {e}"))?;
    drop(cancel);
    result
}

/// The body of [`generate_response`], on a blocking thread.
fn generate_response_blocking(
    snap: &ModelSnapshot,
    prompt: &str,
    max_tokens: usize,
    sampler_config: SamplerConfig,
    stop_sequences: Option<&[String]>,
    use_json_grammar: bool,
    cancelled: &std::sync::atomic::AtomicBool,
) -> Result<(String, usize, usize, String), Box<dyn std::error::Error + Send + Sync>> {
    let ModelSnapshot {
        model,
        tokenizer,
        config,
        backend,
        chat_template,
        eog_ids,
        ..
    } = snap;

    let mut ctx = SequenceGuard::new(Arc::clone(model), backend.clone());
    let mut sampler = Sampler::new(sampler_config, config.vocab_size);

    // Optional grammar sampler for structured JSON output
    let mut grammar_sampler = if use_json_grammar {
        Some(json_grammar_sampler(tokenizer, config.vocab_size))
    } else {
        None
    };

    let prompt_tokens = tokenizer.encode(prompt, true)?;
    let prompt_len = prompt_tokens.len();
    let mut all_tokens = prompt_tokens.clone();

    // A caller that went away while this waited for a blocking thread gets
    // no prefill: that is one forward over the whole prompt, which cannot be
    // interrupted once started.
    if cancelled.load(std::sync::atomic::Ordering::Relaxed) {
        return Err("the request was cancelled (client disconnected)".into());
    }

    // Prefill: run a single batched forward pass over every prompt token except
    // the last one so the KV cache advances correctly. Errors are propagated
    // (previously each token was forwarded individually with `let _ =`, which
    // swallowed errors and could mis-advance the cache).
    if prompt_tokens.len() > 1 {
        let prefill_len = (prompt_tokens.len() - 1).min(config.max_seq_len);
        if prefill_len > 0 {
            model.forward(&prompt_tokens[..prefill_len], &mut ctx)?;
        }
    }

    let stop_patterns = chat_template.stop_patterns();
    let user_stops: &[String] = stop_sequences.unwrap_or(&[]);

    // Earliest index at which any stop sequence (chat-template pattern or
    // caller-supplied `stop`) occurs in `text`, if any.
    let earliest_stop = |text: &str| -> Option<usize> {
        stop_patterns
            .iter()
            .map(|p| &**p)
            .chain(user_stops.iter().map(|s| s.as_str()))
            .filter(|p| !p.is_empty())
            .filter_map(|p| text.find(p))
            .min()
    };

    let mut response_text = String::new();
    let mut completion_tokens = 0;
    // Defaults to "length": if the loop exhausts `max_tokens` without hitting
    // EOS or a stop sequence, the response was truncated by the token budget.
    let mut finish_reason = "length";

    for _ in 0..max_tokens {
        if cancelled.load(std::sync::atomic::Ordering::Relaxed) {
            return Err("the request was cancelled (client disconnected)".into());
        }
        let last_token = *all_tokens
            .last()
            .unwrap_or(&tokenizer.special_tokens.bos_token_id);

        let logits = model.forward(&[last_token], &mut ctx)?;

        // Apply grammar constraint if active, otherwise sample directly.
        let next_token = if let Some(ref gs) = grammar_sampler {
            let mut logit_data = logits.as_f32()?.to_vec();
            gs.apply_mask(&mut logit_data);
            let masked_logits =
                crate::tensor::Tensor::from_f32(&logit_data, logits.shape().to_vec())
                    .map_err(|e| -> Box<dyn std::error::Error + Send + Sync> { Box::new(e) })?;
            sampler.sample(&masked_logits, &all_tokens)
        } else {
            sampler.sample(&logits, &all_tokens)
        };

        // Every id that ends a turn for this model, not just `eos`: Llama 3
        // ends on `<|eot_id|>`, GLM on `<|user|>`, Gemma on `<end_of_turn>`,
        // and those decode to "" so no stop *pattern* can catch them either.
        if eog_ids.contains(&next_token) {
            finish_reason = "stop";
            break;
        }

        if let Ok(text) = tokenizer.decode(&[next_token]) {
            if let Some(ref mut gs) = grammar_sampler {
                gs.record_token(&text);
            }
            let combined = format!("{}{}", response_text, text);
            if let Some(idx) = earliest_stop(&combined) {
                response_text = combined[..idx].to_string();
                return Ok((
                    response_text.trim().to_string(),
                    prompt_len,
                    completion_tokens,
                    "stop".to_string(),
                ));
            }
            response_text.push_str(&text);
        }

        all_tokens.push(next_token);
        completion_tokens += 1;

        if grammar_sampler.as_ref().is_some_and(|gs| gs.is_complete()) {
            finish_reason = "stop";
            break;
        }
    }

    Ok((
        response_text.trim().to_string(),
        prompt_len,
        completion_tokens,
        finish_reason.to_string(),
    ))
}

// =============================================================================
// Real per-token chat streaming
// =============================================================================

/// A finished streaming turn's terminal metadata, sent from the generation
/// worker to the stream after the last content delta.
struct StreamFinal {
    finish_reason: String,
    tool_calls: Option<Vec<ToolCall>>,
    prompt_tokens: usize,
    completion_tokens: usize,
}

/// Message passed over the channel from the blocking generation worker to the
/// async SSE stream.
enum StreamMsg {
    /// One content delta (a chunk of decoded text) as it is produced.
    Delta(String),
    /// Terminal metadata: finish reason, any post-hoc tool calls, and usage.
    Final(StreamFinal),
}

/// Build one `chat.completion.chunk` SSE event.
pub(crate) fn chunk_event(
    id: &str,
    model: &str,
    created: u64,
    delta: ChatCompletionDelta,
    finish_reason: Option<String>,
    usage: Option<Usage>,
) -> Event {
    let has_choice = delta.role.is_some()
        || delta.content.is_some()
        || delta.tool_calls.is_some()
        || finish_reason.is_some();
    let chunk = ChatCompletionChunk {
        id: id.to_string(),
        object: "chat.completion.chunk".to_string(),
        created,
        model: model.to_string(),
        // A usage-only terminal chunk carries an empty `choices` array.
        choices: if has_choice {
            vec![ChatCompletionChunkChoice {
                index: 0,
                delta,
                finish_reason,
            }]
        } else {
            Vec::new()
        },
        usage,
    };
    let data = serde_json::to_string(&chunk).unwrap_or_default();
    Event::default().data(data)
}

/// Decide how much of the not-yet-flushed buffer is safe to emit now given the
/// active stop sequences.
///
/// Returns `(emit_end, full_stop)`:
/// - if `full_stop` is `Some(idx)`, a stop sequence completed at byte `idx`;
///   emit `buf[..idx]` and end generation.
/// - otherwise emit `buf[..emit_end]` and retain `buf[emit_end..]`, which is the
///   longest suffix that could still become the start of a stop sequence on the
///   next token. `emit_end` is always a UTF-8 char boundary.
///
/// This buffering is what makes streaming stop-sequence handling correct: unlike
/// the non-stream path (which can retro-actively truncate its accumulated
/// string), an emitted delta cannot be recalled, so any suffix that might be a
/// partial stop match must be held back until it is disambiguated.
pub(crate) fn stop_boundary(buf: &str, stops: &[&str]) -> (usize, Option<usize>) {
    // Earliest full stop-sequence occurrence, if any.
    let mut full: Option<usize> = None;
    for p in stops {
        if p.is_empty() {
            continue;
        }
        if let Some(i) = buf.find(p) {
            full = Some(full.map_or(i, |e| e.min(i)));
        }
    }
    if let Some(i) = full {
        return (i, Some(i));
    }

    // Longest suffix of `buf` that is a proper prefix of some stop pattern.
    let mut hold = 0usize;
    for p in stops {
        if p.is_empty() {
            continue;
        }
        // A full match was already excluded above, so only prefixes shorter
        // than the whole pattern matter here.
        let max_k = (p.len() - 1).min(buf.len());
        let mut k = max_k;
        while k > 0 {
            let split = buf.len() - k;
            if buf.is_char_boundary(split) && buf.as_bytes()[split..] == p.as_bytes()[..k] {
                hold = hold.max(k);
                break;
            }
            k -= 1;
        }
    }
    (buf.len() - hold, None)
}

/// Real per-token streaming chat completion.
///
/// Lifetime/threading: `Engine::generate_streaming` yields `GenerationStream<'_>`
/// borrowing the engine, and it re-applies its own chat template + lacks the
/// server's tool grammar and user stop sequences — so it is unsuitable here.
/// Instead we mirror `generate_response`'s decode loop inside a
/// `spawn_blocking` task, streaming each decoded token over a bounded
/// `mpsc` channel. The model/tokenizer/backend are cloned out of the
/// `RwLock`s as `Arc`s (all `Send + Sync`), so no lock guard crosses into the
/// blocking thread and a concurrent hot-swap cannot invalidate an in-flight
/// generation. The inference slot (owned semaphore permit + queue guard) is
/// held by the blocking worker, not the SSE stream, and is released only when
/// the worker returns: a client that disconnects drops the stream (and the
/// channel's receiver) at once, and the worker notices before its prefill and
/// at every decode step (`tx.is_closed()`) or at a failed send, then stops.
/// A send to a client that keeps its socket open but stops reading gives up
/// after [`SEND_STALL_TIMEOUT`], so the worker never parks holding the slot.
// `Response` is axum's own type and is genuinely large, but it IS the error
// here: these helpers return an already-rendered HTTP response for the
// failure path. Boxing it to satisfy the lint would add an allocation on
// every rejected request -- the hot path for the 429 this exists to send --
// and every caller would have to unbox before returning it to axum.
#[allow(clippy::result_large_err)]
async fn stream_chat_completion(
    state: Arc<AppState>,
    request: ChatCompletionRequest,
) -> Result<Response, Response> {
    let (permit, guard) = acquire_inference_slot_owned(state.clone()).await?;

    let created = now_secs();
    let request_id = format!("chatcmpl-{}", created);

    // Clone everything the worker needs out of the shared state up front so no
    // lock guard has to cross into the blocking thread — all under one
    // `swap_lock` read, so a reload cannot swap the model in between.
    let swap = state.swap_lock.read().await;
    let prompt = {
        let chat_template = state.chat_template.read().await;
        render_chat_prompt(&request.messages, &chat_template, request.tools.as_deref())
    };
    let stops: Vec<String> = {
        let chat_template = state.chat_template.read().await;
        let mut v: Vec<String> = chat_template
            .stop_patterns()
            .iter()
            .map(|s| s.to_string())
            .collect();
        if let Some(user) = request.stop.as_ref() {
            v.extend(user.iter().cloned());
        }
        v
    };

    let model = state.model.read().await.clone();
    let tokenizer = state.tokenizer.read().await.clone();
    let backend = state.backend.read().await.clone();
    let model_name = state.model_name.read().await.clone();
    let eog_ids = state.eog_ids.read().await.clone();
    let (vocab_size, max_seq_len) = {
        let config = state.config.read().await;
        (config.vocab_size, config.max_seq_len)
    };
    drop(swap);

    let sampler_config = SamplerConfig {
        temperature: request.temperature,
        top_p: request.top_p,
        frequency_penalty: request.frequency_penalty,
        presence_penalty: request.presence_penalty,
        ..Default::default()
    };

    let has_tools = request.tools.is_some();
    let forced_function = forced_function(&request.tool_choice);
    let max_tokens = request.max_tokens;
    let include_usage = request
        .stream_options
        .as_ref()
        .map(|o| o.include_usage)
        .unwrap_or(false);

    // Bounded channel applies backpressure: the worker's `send_bounded` waits
    // when the client is slow, so generation cannot outrun consumption (and
    // gives up on a client that stopped reading altogether).
    let (tx, rx) = mpsc::channel::<StreamMsg>(32);

    tokio::task::spawn_blocking(move || {
        // The inference slot travels with the worker, not the SSE stream: a
        // client that hangs up drops the stream at once, but this worker
        // only notices at its next send — the slot must stay held until it
        // has actually stopped driving the device sequence.
        let _slot = (permit, guard);
        // The guard releases the shards' sequence on EVERY exit from this
        // worker: a finished answer, a stop sequence, a failed forward, or a
        // client that hung up (seen as a closed channel or a failed send,
        // and the worker returns early).
        let mut ctx = SequenceGuard::new(model.clone(), backend);
        let mut sampler = Sampler::new(sampler_config, vocab_size);

        // Optional JSON grammar for tool calling (mirrors `generate_response`).
        let mut grammar: Option<GrammarSampler> = if has_tools {
            Some(json_grammar_sampler(&tokenizer, vocab_size))
        } else {
            None
        };

        let prompt_tokens = tokenizer.encode(&prompt, true).unwrap_or_default();
        let prompt_len = prompt_tokens.len();
        let mut all_tokens = prompt_tokens.clone();

        // A client that left while the request waited for its slot (or while
        // the prompt was tokenised) gets no prefill: that is one forward over
        // the whole prompt, which cannot be interrupted once started.
        if tx.is_closed() {
            return;
        }

        // Prefill every prompt token except the last so the KV cache advances.
        if prompt_tokens.len() > 1 {
            let prefill_len = (prompt_tokens.len() - 1).min(max_seq_len);
            if prefill_len > 0
                && model
                    .forward(&prompt_tokens[..prefill_len], &mut ctx)
                    .is_err()
            {
                send_bounded(
                    &tx,
                    StreamMsg::Final(StreamFinal {
                        finish_reason: "stop".to_string(),
                        tool_calls: None,
                        prompt_tokens: prompt_len,
                        completion_tokens: 0,
                    }),
                );
                return;
            }
        }

        let stop_refs: Vec<&str> = stops.iter().map(|s| s.as_str()).collect();
        let bos = tokenizer.special_tokens.bos_token_id;

        let mut pending_bytes: Vec<u8> = Vec::new();
        // Text generated but not yet flushed: it may be the start of a stop seq.
        let mut leftover = String::new();
        // Full generated text, used to resolve tool calls post-generation.
        let mut full_text = String::new();
        let mut completion_tokens = 0usize;
        let mut finish_reason = "length";
        let mut first_emit = true;

        // Send a content delta, returning false if the client has gone away.
        let mut emit = |tx: &mpsc::Sender<StreamMsg>, text: String| -> bool {
            let out = if first_emit {
                first_emit = false;
                text.trim_start().to_string()
            } else {
                text
            };
            if out.is_empty() {
                return true;
            }
            send_bounded(tx, StreamMsg::Delta(out))
        };

        for _ in 0..max_tokens {
            // A tool-call turn sends nothing until the end, and a stop
            // sequence's held-back prefix may withhold text for many tokens:
            // `emit` alone would not see a departed client until then. The
            // check is an atomic load, so do it every step.
            if tx.is_closed() {
                return; // client disconnected
            }
            let last = *all_tokens.last().unwrap_or(&bos);
            let logits = match model.forward(&[last], &mut ctx) {
                Ok(l) => l,
                Err(e) => {
                    tracing::error!("streaming forward pass failed: {}", e);
                    finish_reason = "stop";
                    break;
                }
            };

            // Sample, applying the grammar mask when tool calling is active.
            let next_token = if let Some(ref gs) = grammar {
                match logits.as_f32() {
                    Ok(ld) => {
                        let mut logit_data = ld.to_vec();
                        gs.apply_mask(&mut logit_data);
                        match crate::tensor::Tensor::from_f32(&logit_data, logits.shape().to_vec())
                        {
                            Ok(masked) => sampler.sample(&masked, &all_tokens),
                            Err(_) => sampler.sample(&logits, &all_tokens),
                        }
                    }
                    Err(_) => sampler.sample(&logits, &all_tokens),
                }
            } else {
                sampler.sample(&logits, &all_tokens)
            };

            if eog_ids.contains(&next_token) {
                finish_reason = "stop";
                break;
            }

            let piece = tokenizer
                .decode_token_streaming(next_token, &mut pending_bytes)
                .unwrap_or_default();

            all_tokens.push(next_token);
            completion_tokens += 1;

            if !piece.is_empty() {
                if let Some(ref mut gs) = grammar {
                    gs.record_token(&piece);
                }
                full_text.push_str(&piece);

                // Tool-call turns accumulate silently; the JSON is parsed and
                // surfaced as `tool_calls` in the final chunk (below) rather
                // than streamed as content deltas.
                if !has_tools {
                    let mut buf = std::mem::take(&mut leftover);
                    buf.push_str(&piece);
                    let (emit_end, full_stop) = stop_boundary(&buf, &stop_refs);
                    if emit_end > 0 && !emit(&tx, buf[..emit_end].to_string()) {
                        return; // client disconnected
                    }
                    if full_stop.is_some() {
                        finish_reason = "stop";
                        leftover.clear();
                        break;
                    }
                    leftover = buf[emit_end..].to_string();
                }
            }

            if grammar.as_ref().is_some_and(|gs| gs.is_complete()) {
                finish_reason = "stop";
                break;
            }
        }

        // Flush any held-back tail that never became a stop sequence.
        if !has_tools && !leftover.is_empty() && !emit(&tx, leftover.clone()) {
            return;
        }

        // Resolve the terminal metadata.
        let (tool_calls, final_reason) = if has_tools {
            match parse_tool_calls(&full_text, forced_function.as_deref()) {
                Some(tc) => (Some(tc), "tool_calls".to_string()),
                None => {
                    // No tool call was produced: emit the accumulated text as a
                    // single content delta so the client still sees the reply.
                    let content = full_text.trim().to_string();
                    if !content.is_empty() && !emit(&tx, content) {
                        return;
                    }
                    (None, finish_reason.to_string())
                }
            }
        } else {
            (None, finish_reason.to_string())
        };

        send_bounded(
            &tx,
            StreamMsg::Final(StreamFinal {
                finish_reason: final_reason,
                tool_calls,
                prompt_tokens: prompt_len,
                completion_tokens,
            }),
        );
    });

    let stream = build_sse_stream(request_id, model_name, created, include_usage, rx);
    Ok(Sse::new(stream).into_response())
}

/// SSE emission phases.
enum SseStage {
    /// Leading `role: assistant` delta.
    Role,
    /// Content deltas and the terminal finish/usage chunk(s).
    Body,
    /// Emit the closing `[DONE]` sentinel.
    Sentinel,
    /// Stream exhausted; yield `None`.
    Ended,
}

/// State threaded through the SSE `unfold`. (The inference slot is held by the
/// generation worker, which outlives a stream its client dropped.)
struct SseState {
    stage: SseStage,
    rx: mpsc::Receiver<StreamMsg>,
    id: String,
    model: String,
    created: u64,
    include_usage: bool,
    // Any terminal usage chunk queued after the finish chunk.
    pending_usage: Option<Event>,
}

/// Build the OpenAI-compatible SSE stream: a leading role chunk, per-token
/// content deltas, a terminal finish chunk (with `tool_calls`/usage), an
/// optional usage-only chunk when `stream_options.include_usage` is set, and
/// the closing `[DONE]` sentinel.
#[allow(clippy::too_many_arguments)]
fn build_sse_stream(
    id: String,
    model: String,
    created: u64,
    include_usage: bool,
    rx: mpsc::Receiver<StreamMsg>,
) -> impl Stream<Item = Result<Event, std::convert::Infallible>> {
    let init = SseState {
        stage: SseStage::Role,
        rx,
        id,
        model,
        created,
        include_usage,
        pending_usage: None,
    };

    stream::unfold(init, |mut st| async move {
        match st.stage {
            SseStage::Role => {
                st.stage = SseStage::Body;
                let ev = chunk_event(
                    &st.id,
                    &st.model,
                    st.created,
                    ChatCompletionDelta {
                        role: Some(Role::Assistant),
                        content: None,
                        tool_calls: None,
                    },
                    None,
                    None,
                );
                Some((Ok(ev), st))
            }
            SseStage::Body => {
                // Drain a queued usage-only chunk first, if any: it is the last
                // frame before the sentinel.
                if let Some(ev) = st.pending_usage.take() {
                    st.stage = SseStage::Sentinel;
                    return Some((Ok(ev), st));
                }
                match st.rx.recv().await {
                    Some(StreamMsg::Delta(text)) => {
                        let ev = chunk_event(
                            &st.id,
                            &st.model,
                            st.created,
                            ChatCompletionDelta {
                                role: None,
                                content: Some(text),
                                tool_calls: None,
                            },
                            None,
                            None,
                        );
                        Some((Ok(ev), st))
                    }
                    Some(StreamMsg::Final(f)) => {
                        let usage = Usage {
                            prompt_tokens: f.prompt_tokens,
                            completion_tokens: f.completion_tokens,
                            total_tokens: f.prompt_tokens + f.completion_tokens,
                        };
                        // OpenAI semantics: with `include_usage`, the finish
                        // chunk carries `usage: null` and a separate final chunk
                        // (empty `choices`) carries usage. Without it we keep
                        // prior behavior: usage rides the finish chunk.
                        let finish_usage = if st.include_usage {
                            st.pending_usage = Some(chunk_event(
                                &st.id,
                                &st.model,
                                st.created,
                                ChatCompletionDelta {
                                    role: None,
                                    content: None,
                                    tool_calls: None,
                                },
                                None,
                                Some(usage),
                            ));
                            None
                        } else {
                            st.stage = SseStage::Sentinel;
                            Some(usage)
                        };
                        // tool_calls are only resolvable once the whole JSON
                        // body is generated, so they ride the final chunk here
                        // rather than being streamed incrementally.
                        let ev = chunk_event(
                            &st.id,
                            &st.model,
                            st.created,
                            ChatCompletionDelta {
                                role: None,
                                content: None,
                                tool_calls: f.tool_calls,
                            },
                            Some(f.finish_reason),
                            finish_usage,
                        );
                        Some((Ok(ev), st))
                    }
                    None => {
                        // Worker dropped the sender without a Final message
                        // (e.g. an early return / client disconnect). Emit the
                        // sentinel and end.
                        st.stage = SseStage::Ended;
                        Some((Ok(Event::default().data("[DONE]")), st))
                    }
                }
            }
            SseStage::Sentinel => {
                st.stage = SseStage::Ended;
                Some((Ok(Event::default().data("[DONE]")), st))
            }
            SseStage::Ended => None,
        }
    })
}

// =============================================================================
// RAG / Knowledge Base Handlers
// =============================================================================

#[cfg(feature = "rag")]
pub struct RagState {
    pub knowledge_bases: tokio::sync::RwLock<HashMap<String, crate::rag::KnowledgeBaseConfig>>,
    pub rag_config: crate::rag::RagConfig,
}

#[cfg(feature = "rag")]
impl RagState {
    pub fn new(rag_config: crate::rag::RagConfig) -> Self {
        Self {
            knowledge_bases: tokio::sync::RwLock::new(HashMap::new()),
            rag_config,
        }
    }
}

#[cfg(feature = "rag")]
pub async fn retrieve(
    State(rag_state): State<Arc<RagState>>,
    Json(request): Json<RetrieveRequest>,
) -> Response {
    use crate::rag::{KnowledgeBase, KnowledgeBaseConfig, RetrievalConfig};

    let kb_config = {
        let kbs = rag_state.knowledge_bases.read().await;
        kbs.get(&request.knowledge_base_id)
            .cloned()
            .unwrap_or_else(|| KnowledgeBaseConfig {
                name: request.knowledge_base_id.clone(),
                storage: rag_state.rag_config.clone(),
                ..Default::default()
            })
    };

    let kb = match KnowledgeBase::connect(kb_config).await {
        Ok(kb) => kb,
        Err(e) => {
            let error = ErrorResponse::new(
                format!("Failed to connect to knowledge base: {}", e),
                "knowledge_base_error",
            );
            return (StatusCode::INTERNAL_SERVER_ERROR, Json(error)).into_response();
        }
    };

    let mut retrieval_config = RetrievalConfig::default();

    if let Some(ref config) = request.retrieval_configuration
        && let Some(ref vs_config) = config.vector_search_configuration
    {
        retrieval_config.max_results = vs_config.number_of_results;

        // Map overrideSearchType onto the retrieval config's search strategy.
        // The engine supports semantic/vector and hybrid; anything else
        // (including keyword-only, which has no backing variant) is rejected.
        if let Some(ref st) = vs_config.override_search_type {
            match st.to_ascii_lowercase().as_str() {
                "semantic" | "vector" => {
                    retrieval_config.search_type = crate::rag::SearchType::Semantic;
                }
                "hybrid" => {
                    retrieval_config.search_type = crate::rag::SearchType::Hybrid;
                }
                other => {
                    let error = ErrorResponse::new(
                        format!("Unsupported overrideSearchType: {}", other),
                        "invalid_request_error",
                    );
                    return (StatusCode::BAD_REQUEST, Json(error)).into_response();
                }
            }
        }

        if let Some(ref filter) = vs_config.filter {
            retrieval_config.filter = convert_filter(filter);
        }
    }

    match kb.retrieve(&request.query, Some(retrieval_config)).await {
        Ok(response) => {
            let results: Vec<RetrievalResult> = response
                .chunks
                .into_iter()
                .map(|chunk| RetrievalResult {
                    content: RetrievalResultContent {
                        text: chunk.content,
                    },
                    location: RetrievalResultLocation {
                        location_type: "CUSTOM".to_string(),
                        s3_location: None,
                        custom_location: Some(CustomLocation {
                            uri: chunk.source.uri,
                        }),
                    },
                    score: chunk.score,
                    metadata: chunk.metadata,
                })
                .collect();

            Json(RetrieveResponse {
                retrieval_results: results,
                next_token: None,
            })
            .into_response()
        }
        Err(e) => {
            let error = ErrorResponse::new(format!("Retrieval failed: {}", e), "retrieval_error");
            (StatusCode::INTERNAL_SERVER_ERROR, Json(error)).into_response()
        }
    }
}

#[cfg(feature = "rag")]
pub async fn retrieve_and_generate(
    State((app_state, rag_state)): State<(Arc<AppState>, Arc<RagState>)>,
    Json(request): Json<RetrieveAndGenerateRequest>,
) -> Response {
    use crate::rag::{KnowledgeBase, KnowledgeBaseConfig, RetrievalConfig};

    let kb_id = &request
        .retrieve_and_generate_configuration
        .knowledge_base_configuration
        .knowledge_base_id;

    let kb_config = {
        let kbs = rag_state.knowledge_bases.read().await;
        kbs.get(kb_id)
            .cloned()
            .unwrap_or_else(|| KnowledgeBaseConfig {
                name: kb_id.clone(),
                storage: rag_state.rag_config.clone(),
                ..Default::default()
            })
    };

    let kb = match KnowledgeBase::connect(kb_config).await {
        Ok(kb) => kb,
        Err(e) => {
            let error = ErrorResponse::new(
                format!("Failed to connect to knowledge base: {}", e),
                "knowledge_base_error",
            );
            return (StatusCode::INTERNAL_SERVER_ERROR, Json(error)).into_response();
        }
    };

    let mut retrieval_config = RetrievalConfig::default();

    if let Some(ref config) = request
        .retrieve_and_generate_configuration
        .knowledge_base_configuration
        .retrieval_configuration
        && let Some(ref vs_config) = config.vector_search_configuration
    {
        retrieval_config.max_results = vs_config.number_of_results;
    }

    if let Some(ref gen_config) = request
        .retrieve_and_generate_configuration
        .knowledge_base_configuration
        .generation_configuration
        && let Some(ref template) = gen_config.prompt_template
    {
        let converted = template
            .text_prompt_template
            .replace("$query$", "{query}")
            .replace("$search_results$", "{context}");
        retrieval_config.prompt_template = Some(converted);
    }

    let rag_response = match kb
        .retrieve_and_generate(&request.input.text, Some(retrieval_config))
        .await
    {
        Ok(resp) => resp,
        Err(e) => {
            let error = ErrorResponse::new(format!("RAG failed: {}", e), "rag_error");
            return (StatusCode::INTERNAL_SERVER_ERROR, Json(error)).into_response();
        }
    };

    let (temperature, top_p, max_tokens) = if let Some(ref gen_config) = request
        .retrieve_and_generate_configuration
        .knowledge_base_configuration
        .generation_configuration
    {
        if let Some(ref inf_config) = gen_config.inference_config {
            if let Some(ref text_config) = inf_config.text_inference_config {
                (
                    text_config.temperature,
                    text_config.top_p,
                    text_config.max_tokens,
                )
            } else {
                (0.7, 0.9, 256)
            }
        } else {
            (0.7, 0.9, 256)
        }
    } else {
        (0.7, 0.9, 256)
    };

    let slot = match acquire_inference_slot_owned(Arc::clone(&app_state)).await {
        Ok(v) => v,
        Err(r) => return r,
    };

    let sampler_config = SamplerConfig {
        temperature,
        top_p,
        ..Default::default()
    };

    let snap = ModelSnapshot::take(&app_state).await;
    let generated_text = match generate_response(
        snap,
        slot,
        rag_response.output.clone(),
        max_tokens,
        sampler_config,
        None,
        false,
    )
    .await
    {
        Ok((text, _, _, _)) => text,
        Err(e) => {
            let error = ErrorResponse::new(format!("Generation failed: {}", e), "generation_error");
            return (StatusCode::INTERNAL_SERVER_ERROR, Json(error)).into_response();
        }
    };

    let citations: Vec<Citation> = rag_response
        .citations
        .into_iter()
        .map(|c| Citation {
            generated_response_part: None,
            retrieved_references: vec![RetrievedReference {
                content: RetrievalResultContent { text: c.content },
                location: RetrievalResultLocation {
                    location_type: "CUSTOM".to_string(),
                    s3_location: None,
                    custom_location: Some(CustomLocation { uri: c.source.uri }),
                },
                metadata: None,
            }],
        })
        .collect();

    Json(RetrieveAndGenerateResponse {
        output: RetrieveAndGenerateOutput {
            text: generated_text,
        },
        citations,
        session_id: request.session_id,
    })
    .into_response()
}

#[cfg(feature = "rag")]
pub async fn ingest(
    State(rag_state): State<Arc<RagState>>,
    Json(request): Json<IngestRequest>,
) -> Response {
    use crate::rag::{DataSource, KnowledgeBase, KnowledgeBaseConfig};

    let kb_config = {
        let kbs = rag_state.knowledge_bases.read().await;
        kbs.get(&request.knowledge_base_id)
            .cloned()
            .unwrap_or_else(|| KnowledgeBaseConfig {
                name: request.knowledge_base_id.clone(),
                storage: rag_state.rag_config.clone(),
                ..Default::default()
            })
    };

    let kb = match KnowledgeBase::connect(kb_config).await {
        Ok(kb) => kb,
        Err(e) => {
            let error = ErrorResponse::new(
                format!("Failed to connect to knowledge base: {}", e),
                "knowledge_base_error",
            );
            return (StatusCode::INTERNAL_SERVER_ERROR, Json(error)).into_response();
        }
    };

    let mut total_docs = 0;
    let mut total_chunks = 0;
    let mut failures = Vec::new();

    for doc in request.documents {
        let source = DataSource::Text {
            content: doc.content.text,
            source_id: doc.document_id.clone(),
            metadata: doc.metadata,
        };

        match kb.ingest(source).await {
            Ok(result) => {
                total_docs += result.documents_processed;
                total_chunks += result.chunks_created;
                for (id, err) in result.failures {
                    failures.push(IngestFailure {
                        document_id: id,
                        error_message: err,
                    });
                }
            }
            Err(e) => {
                failures.push(IngestFailure {
                    document_id: doc.document_id,
                    error_message: e.to_string(),
                });
            }
        }
    }

    Json(IngestResponse {
        documents_ingested: total_docs,
        chunks_created: total_chunks,
        failures,
    })
    .into_response()
}

#[cfg(feature = "rag")]
pub async fn list_knowledge_bases(
    State(rag_state): State<Arc<RagState>>,
    Json(_request): Json<ListKnowledgeBasesRequest>,
) -> Response {
    let kbs = rag_state.knowledge_bases.read().await;

    let summaries: Vec<KnowledgeBaseSummary> = kbs
        .iter()
        .map(|(id, config)| KnowledgeBaseSummary {
            knowledge_base_id: id.clone(),
            name: config.name.clone(),
            description: config.description.clone(),
            status: "ACTIVE".to_string(),
            updated_at: current_timestamp(),
        })
        .collect();

    Json(ListKnowledgeBasesResponse {
        knowledge_base_summaries: summaries,
        next_token: None,
    })
    .into_response()
}

#[cfg(feature = "rag")]
pub async fn get_knowledge_base(
    State(rag_state): State<Arc<RagState>>,
    Path(kb_id): Path<String>,
) -> Response {
    use crate::rag::{KnowledgeBase, KnowledgeBaseConfig};

    let kb_config = {
        let kbs = rag_state.knowledge_bases.read().await;
        kbs.get(&kb_id)
            .cloned()
            .unwrap_or_else(|| KnowledgeBaseConfig {
                name: kb_id.clone(),
                storage: rag_state.rag_config.clone(),
                ..Default::default()
            })
    };

    match KnowledgeBase::connect(kb_config.clone()).await {
        Ok(kb) => match kb.stats().await {
            Ok(stats) => Json(GetKnowledgeBaseResponse {
                knowledge_base: KnowledgeBaseDetail {
                    knowledge_base_id: kb_id,
                    name: stats.name,
                    description: kb_config.description,
                    status: "ACTIVE".to_string(),
                    storage_configuration: StorageConfigurationResponse {
                        storage_type: "PGVECTOR".to_string(),
                        vector_dimension: stats.embedding_dimension,
                    },
                    updated_at: current_timestamp(),
                },
            })
            .into_response(),
            Err(e) => {
                let error = ErrorResponse::new(
                    format!("Failed to get stats: {}", e),
                    "knowledge_base_error",
                );
                (StatusCode::INTERNAL_SERVER_ERROR, Json(error)).into_response()
            }
        },
        Err(e) => {
            let error = ErrorResponse::new(format!("Knowledge base not found: {}", e), "not_found");
            (StatusCode::NOT_FOUND, Json(error)).into_response()
        }
    }
}

#[cfg(feature = "rag")]
pub async fn delete_knowledge_base(
    State(rag_state): State<Arc<RagState>>,
    Path(kb_id): Path<String>,
) -> Response {
    use crate::rag::{KnowledgeBase, KnowledgeBaseConfig};

    let kb_config = {
        let mut kbs = rag_state.knowledge_bases.write().await;
        kbs.remove(&kb_id).unwrap_or_else(|| KnowledgeBaseConfig {
            name: kb_id.clone(),
            storage: rag_state.rag_config.clone(),
            ..Default::default()
        })
    };

    match KnowledgeBase::connect(kb_config).await {
        Ok(kb) => match kb.delete().await {
            Ok(_) => Json(serde_json::json!({
                "knowledgeBaseId": kb_id,
                "status": "DELETING"
            }))
            .into_response(),
            Err(e) => {
                let error = ErrorResponse::new(format!("Failed to delete: {}", e), "delete_error");
                (StatusCode::INTERNAL_SERVER_ERROR, Json(error)).into_response()
            }
        },
        Err(e) => {
            let error = ErrorResponse::new(format!("Knowledge base not found: {}", e), "not_found");
            (StatusCode::NOT_FOUND, Json(error)).into_response()
        }
    }
}

#[cfg(feature = "rag")]
fn convert_filter(filter: &RetrievalFilter) -> Option<crate::rag::MetadataFilter> {
    use crate::rag::MetadataFilter;

    if let Some(ref and_filters) = filter.and_all {
        let converted: Vec<_> = and_filters.iter().filter_map(convert_filter).collect();
        if !converted.is_empty() {
            return Some(MetadataFilter::and(converted));
        }
    }

    if let Some(ref or_filters) = filter.or_all {
        let converted: Vec<_> = or_filters.iter().filter_map(convert_filter).collect();
        if !converted.is_empty() {
            return Some(MetadataFilter::or(converted));
        }
    }

    if let Some(ref cond) = filter.equals {
        return Some(MetadataFilter::eq(&cond.key, cond.value.clone()));
    }

    if let Some(ref cond) = filter.not_equals {
        return Some(MetadataFilter::ne(&cond.key, cond.value.clone()));
    }

    if let Some(ref cond) = filter.greater_than {
        return Some(MetadataFilter::gt(&cond.key, cond.value.clone()));
    }

    if let Some(ref cond) = filter.less_than {
        return Some(MetadataFilter::lt(&cond.key, cond.value.clone()));
    }

    if let Some(ref cond) = filter.string_contains
        && let Some(s) = cond.value.as_str()
    {
        return Some(MetadataFilter::contains(&cond.key, s));
    }

    if let Some(ref cond) = filter.starts_with
        && let Some(s) = cond.value.as_str()
    {
        return Some(MetadataFilter::starts_with(&cond.key, s));
    }

    None
}

#[cfg(feature = "rag")]
fn current_timestamp() -> String {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    format!("{}Z", now)
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
pub(in crate::server) mod tests {
    use super::*;
    use axum::Router;
    use axum::body::Body;
    use axum::http::{Request, StatusCode};
    use axum::routing::post;
    use tower::ServiceExt; // for `oneshot`

    // -------------------------------------------------------------------------
    // Tool-call JSON grammar
    // -------------------------------------------------------------------------

    /// Contract test for the tool-call path: the JSON grammar must not report
    /// completeness until the payload is balanced, and once it does the text
    /// must parse into a tool call.
    ///
    /// The decode loops stop on `GrammarSampler::is_complete` (see the
    /// `grammar_sampler.as_ref().is_some_and(|gs| gs.is_complete())` checks in
    /// this module) and route the accumulated text through `parse_tool_calls`;
    /// this exercises that pair for the nested shape every OpenAI tool call
    /// has. It does not run the model.
    #[test]
    fn a_nested_tool_call_is_not_complete_until_balanced_and_then_parses() {
        use crate::sampling::grammar::{JsonGrammar, NESTED_TOOL_CALL_TOKENS};

        let mut gs = GrammarSampler::new(Grammar::Json(JsonGrammar::any()), Vec::new());
        let mut text = String::new();
        for token in NESTED_TOOL_CALL_TOKENS {
            gs.record_token(token);
            text.push_str(token);
            if gs.is_complete() {
                let calls = parse_tool_calls(&text, None).expect("tool call must parse");
                assert_eq!(calls[0].function.name, "bash");
                assert!(calls[0].function.arguments.contains("ls /tmp"));
                return;
            }
        }
        panic!("grammar never reported completion for {text}");
    }

    #[test]
    fn json_grammar_sampler_masks_structural_tokens() {
        use crate::tokenizer::{TokenType, Tokenizer};

        let vocab = ["<s>", "</s>", "<pad>", "{", "}", "a"];
        let tokenizer = Tokenizer::for_test(&vocab, vec![TokenType::Normal; vocab.len()]);

        let mask = json_grammar_sampler(&tokenizer, vocab.len()).get_token_mask();
        assert!(mask[3], "an object opener may start the document");
        assert!(!mask[4], "a closer may not start the document");
        assert!(!mask[5], "a bare scalar may not start the document");
    }

    // -------------------------------------------------------------------------
    // Admission control
    // -------------------------------------------------------------------------

    /// `RequestQueue` is the server's only backpressure. Its counters are
    /// plain atomics with no lock to serialize them, so the properties that
    /// matter are arithmetic ones: the depth never exceeds the configured
    /// bound, a rejected request leaves it untouched, and every path that
    /// takes a slot gives it back. Nothing here needs a model or a socket.
    mod request_queue {
        use super::*;

        #[tokio::test]
        async fn a_full_queue_rejects_without_inflating_the_depth() {
            let q = RequestQueue::new(2, 1);
            let a = q.try_enqueue().expect("first slot");
            let b = q.try_enqueue().expect("second slot");
            assert_eq!(q.queued_count(), 2);

            // The rejection must not increment. `reserve_slot` uses a CAS loop
            // rather than fetch-add-then-back-out precisely so a burst of
            // rejected requests cannot push the depth `/v1/queue/status`
            // reports past the configured maximum.
            for _ in 0..16 {
                let Err(err) = q.try_enqueue() else {
                    panic!("the queue is full; admission must refuse");
                };
                assert_eq!(err.max_queue_depth, 2);
                assert_eq!(q.queued_count(), 2, "a rejection took a slot");
            }

            drop(a);
            assert_eq!(q.queued_count(), 1);
            drop(b);
            assert_eq!(q.queued_count(), 0);
        }

        /// A guard dropped before `promote` never joined the active set, so it
        /// must not decrement `active`. `release_active` saturates at zero, so
        /// an unguarded decrement would not be visible here -- it would be
        /// visible as another request's completion going missing.
        #[tokio::test]
        async fn an_unpromoted_guard_releases_the_slot_but_not_an_active_count() {
            let q = RequestQueue::new(4, 4);
            let mut promoted = q.try_enqueue().expect("slot");
            promoted.promote();
            let unpromoted = q.try_enqueue().expect("slot");
            assert_eq!(q.active_count(), 1);
            assert_eq!(q.queued_count(), 2);

            drop(unpromoted);
            assert_eq!(q.active_count(), 1, "an unpromoted drop hit active");
            assert_eq!(q.queued_count(), 1);

            drop(promoted);
            assert_eq!(q.active_count(), 0);
            assert_eq!(q.queued_count(), 0);
        }

        /// The counters are only correct if concurrent admission is. Without
        /// the CAS loop the observed depth transiently exceeds the bound.
        #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
        async fn concurrent_admission_never_exceeds_the_bound() {
            let q = Arc::new(RequestQueue::new(4, 4));
            let mut tasks = Vec::new();
            for _ in 0..64 {
                let q = Arc::clone(&q);
                tasks.push(tokio::spawn(async move {
                    if let Ok(guard) = q.try_enqueue() {
                        assert!(
                            q.queued_count() <= 4,
                            "admission let the depth past max_queue_depth"
                        );
                        drop(guard);
                    }
                }));
            }
            for t in tasks {
                t.await.expect("no task panicked");
            }
            assert_eq!(q.queued_count(), 0);
            assert_eq!(q.active_count(), 0);
        }

        /// The streaming path's owned guard must take ownership of the
        /// reservation BEFORE it parks on the semaphore. Axum drops the
        /// handler future when a client disconnects, so a reservation held by
        /// nothing at that instant is leaked for the life of the process --
        /// and `max_queue_depth` disconnects later the server 429s every
        /// request until it is restarted.
        ///
        /// This drops the acquire future while it is parked, which is exactly
        /// what that disconnect does.
        #[tokio::test]
        async fn a_cancelled_streaming_acquire_gives_its_queue_slot_back() {
            // `build_state` gives a one-permit semaphore, which is what makes
            // the acquire below park.
            let (state, _dir) = super::build_state(2, None);

            // Hold the only permit so the next acquire has to park.
            let held = Arc::clone(&state.inference_semaphore)
                .acquire_owned()
                .await
                .expect("the semaphore is open");

            {
                let mut parked = Box::pin(acquire_inference_slot_owned(Arc::clone(&state)));
                // Poll once so it reserves the slot and parks on the semaphore.
                let poll = futures::poll!(parked.as_mut());
                assert!(poll.is_pending(), "the permit is held, so this must park");
                assert_eq!(state.request_queue.queued_count(), 1);
                // Dropping here is the client disconnect.
            }

            assert_eq!(
                state.request_queue.queued_count(),
                0,
                "a cancelled acquire leaked its queue slot"
            );
            assert_eq!(state.request_queue.active_count(), 0);
            drop(held);
        }
    }

    // -------------------------------------------------------------------------
    // Sequence lifecycle
    // -------------------------------------------------------------------------

    /// A distributed model's shards hold one KV cache per sequence id and only
    /// free it when the coordinator releases it, so every path out of a
    /// handler has to release -- including the ones that never reach the end.
    /// These pin that `SequenceGuard` does it on drop, on early return and on
    /// unwind, because those are the paths a served request actually takes
    /// when a client hangs up or a forward fails.
    mod sequence_guard {
        use crate::backend::cpu::CpuBackend;
        use crate::model::{Architecture, InferenceContext, Model, ModelConfig, ModelResult};
        use crate::tensor::Tensor;
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        use super::super::SequenceGuard;

        /// Counts `release_sequence` calls. Nothing else about the model
        /// matters here.
        struct CountingModel {
            config: ModelConfig,
            released: Arc<AtomicUsize>,
        }

        impl Model for CountingModel {
            fn forward(&self, _tokens: &[u32], _ctx: &mut InferenceContext) -> ModelResult<Tensor> {
                Ok(Tensor::from_f32(&[0.0f32; 4], vec![4]).unwrap())
            }
            fn config(&self) -> &ModelConfig {
                &self.config
            }
            fn architecture(&self) -> Architecture {
                Architecture::Llama
            }
            fn release_sequence(&self, _ctx: &InferenceContext) -> ModelResult<()> {
                self.released.fetch_add(1, Ordering::SeqCst);
                Ok(())
            }
        }

        /// Releasing is advisory -- the shards' LRU reclaims the slot anyway --
        /// so a failure must not escape `Drop`.
        struct FailingModel {
            config: ModelConfig,
            released: Arc<AtomicUsize>,
        }

        impl Model for FailingModel {
            fn forward(&self, _tokens: &[u32], _ctx: &mut InferenceContext) -> ModelResult<Tensor> {
                Ok(Tensor::from_f32(&[0.0f32; 4], vec![4]).unwrap())
            }
            fn config(&self) -> &ModelConfig {
                &self.config
            }
            fn architecture(&self) -> Architecture {
                Architecture::Llama
            }
            fn release_sequence(&self, _ctx: &InferenceContext) -> ModelResult<()> {
                self.released.fetch_add(1, Ordering::SeqCst);
                Err(crate::model::ModelError::ConfigError(
                    "shard is gone".into(),
                ))
            }
        }

        fn tiny_config() -> ModelConfig {
            ModelConfig {
                vocab_size: 4,
                hidden_size: 4,
                num_layers: 1,
                num_heads: 1,
                num_kv_heads: 1,
                head_dim: 4,
                max_seq_len: 16,
                ..Default::default()
            }
        }

        fn counting() -> (Arc<dyn Model>, Arc<AtomicUsize>) {
            let released = Arc::new(AtomicUsize::new(0));
            let model = Arc::new(CountingModel {
                config: tiny_config(),
                released: Arc::clone(&released),
            });
            (model as Arc<dyn Model>, released)
        }

        #[test]
        fn releases_once_when_the_guard_goes_out_of_scope() {
            let (model, released) = counting();
            let backend = Arc::new(CpuBackend::new());
            {
                let guard = SequenceGuard::new(Arc::clone(&model), backend);
                // Reachable through Deref, i.e. handlers use it as a context.
                let _ = guard.sequence_id;
                assert_eq!(released.load(Ordering::SeqCst), 0, "not until drop");
            }
            assert_eq!(released.load(Ordering::SeqCst), 1);
        }

        #[test]
        fn releases_on_an_early_return() {
            let (model, released) = counting();
            let backend = Arc::new(CpuBackend::new());
            fn hang_up(_guard: SequenceGuard) -> Option<()> {
                // The shape of a client disconnect: return before the end.
                None?;
                unreachable!("the early return is the point of this test")
            }
            assert!(hang_up(SequenceGuard::new(model, backend)).is_none());
            assert_eq!(released.load(Ordering::SeqCst), 1);
        }

        #[test]
        fn releases_while_unwinding_from_a_panic() {
            let (model, released) = counting();
            let backend = Arc::new(CpuBackend::new());
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _guard = SequenceGuard::new(model, backend);
                panic!("forward blew up");
            }));
            assert!(result.is_err());
            assert_eq!(released.load(Ordering::SeqCst), 1);
        }

        #[test]
        fn a_failing_release_does_not_panic_in_drop() {
            let released = Arc::new(AtomicUsize::new(0));
            let model: Arc<dyn Model> = Arc::new(FailingModel {
                config: tiny_config(),
                released: Arc::clone(&released),
            });
            let backend = Arc::new(CpuBackend::new());
            drop(SequenceGuard::new(model, backend));
            assert_eq!(released.load(Ordering::SeqCst), 1, "it did try");
        }

        #[test]
        fn each_guard_gets_its_own_sequence() {
            let (model, released) = counting();
            let backend = Arc::new(CpuBackend::new());
            let a = SequenceGuard::new(Arc::clone(&model), Arc::clone(&backend) as _);
            let b = SequenceGuard::new(Arc::clone(&model), backend);
            assert_ne!(
                a.sequence_id, b.sequence_id,
                "concurrent requests must not share a shard KV slot"
            );
            drop(a);
            drop(b);
            assert_eq!(released.load(Ordering::SeqCst), 2);
        }
    }

    // -------------------------------------------------------------------------
    // Pure helper tests (no model, no async runtime required)
    // -------------------------------------------------------------------------

    /// `encode_f32_base64` must serialize each f32 as little-endian bytes and
    /// then standard padded base64 — the exact byte layout OpenAI clients decode
    /// when `encoding_format: "base64"`. Reference strings were produced from
    /// Python's `base64.b64encode(struct.pack('<f', ...))`, so this fails if the
    /// encoder's endianness, padding, or alphabet ever regresses.
    #[test]
    fn encode_f32_base64_matches_little_endian_reference() {
        // 1.0f32 -> [0,0,128,63], 2.0f32 -> [0,0,0,64]
        assert_eq!(encode_f32_base64(&[1.0, 2.0]), "AACAPwAAAEA=");
        // 0.0f32 -> [0,0,0,0]
        assert_eq!(encode_f32_base64(&[0.0]), "AAAAAA==");
        // -1.5, 3.25, 0.0
        assert_eq!(encode_f32_base64(&[-1.5, 3.25, 0.0]), "AADAvwAAUEAAAAAA");
        // Empty input -> empty string.
        assert_eq!(encode_f32_base64(&[]), "");
    }

    /// A single f32 base64-round-trips to exactly its 4 little-endian bytes.
    #[test]
    fn encode_f32_base64_single_value_exact_bytes() {
        // 3.5f32 little-endian is [0x00, 0x00, 0x60, 0x40].
        let s = encode_f32_base64(&[3.5]);
        // Decode by hand from the known alphabet to confirm we get those bytes.
        let bytes = decode_base64_for_test(&s);
        assert_eq!(bytes, 3.5f32.to_le_bytes());
    }

    /// Minimal base64 decoder used only to prove the encoder is not vacuous.
    fn decode_base64_for_test(s: &str) -> Vec<u8> {
        const ALPHABET: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let idx = |c: u8| ALPHABET.iter().position(|&a| a == c).unwrap() as u32;
        let mut out = Vec::new();
        let chars: Vec<u8> = s.bytes().collect();
        for chunk in chars.chunks(4) {
            let pad = chunk.iter().filter(|&&c| c == b'=').count();
            let n = (idx(chunk[0]) << 18)
                | (idx(chunk[1]) << 12)
                | (if chunk[2] == b'=' { 0 } else { idx(chunk[2]) } << 6)
                | (if chunk[3] == b'=' { 0 } else { idx(chunk[3]) });
            out.push((n >> 16) as u8);
            if pad < 2 {
                out.push((n >> 8) as u8);
            }
            if pad < 1 {
                out.push(n as u8);
            }
        }
        out
    }

    /// `stop_boundary` must report the earliest byte at which a full stop
    /// sequence completes so the caller emits only the text before it.
    #[test]
    fn stop_boundary_reports_earliest_full_match() {
        let (emit_end, full_stop) = stop_boundary("hello<end>world", &["<end>"]);
        assert_eq!(full_stop, Some(5));
        assert_eq!(emit_end, 5);
        // With two candidates, the earliest wins.
        let (emit_end, full_stop) = stop_boundary("aXbYc", &["Y", "X"]);
        assert_eq!(full_stop, Some(1)); // "X" at index 1 is earlier than "Y" at 3
        assert_eq!(emit_end, 1);
    }

    /// A trailing partial prefix of a stop sequence must be held back (not
    /// emitted yet) because the next token could complete the stop sequence.
    #[test]
    fn stop_boundary_holds_back_partial_suffix() {
        // "<e" is a proper prefix of "<end>" — hold those 2 bytes.
        let (emit_end, full_stop) = stop_boundary("hello<e", &["<end>"]);
        assert_eq!(full_stop, None);
        assert_eq!(emit_end, "hello".len()); // 5 -> holds "<e"
        // The held-back tail is exactly the partial-match suffix.
        assert_eq!(&"hello<e"[emit_end..], "<e");
    }

    /// No stop sequence and no partial suffix means the whole buffer is safe to
    /// emit immediately.
    #[test]
    fn stop_boundary_emits_all_when_no_match() {
        let (emit_end, full_stop) = stop_boundary("just some text", &["<end>"]);
        assert_eq!(full_stop, None);
        assert_eq!(emit_end, "just some text".len());
        // Empty stop patterns never truncate.
        let (emit_end, full_stop) = stop_boundary("abc", &[""]);
        assert_eq!(full_stop, None);
        assert_eq!(emit_end, 3);
    }

    // -------------------------------------------------------------------------
    // Shared chat render helper (the gateway router and the OpenAI handler)
    // -------------------------------------------------------------------------

    /// The OpenAI path renders with the legacy dialect, never the checkpoint's
    /// Jinja template (the discrepancy `render_chat_prompt` documents). This
    /// pins the shipped bytes so making the handler Jinja-aware would have to
    /// be a deliberate change that updates this test.
    #[test]
    fn render_chat_prompt_uses_the_legacy_dialect_the_handler_ships() {
        let messages = vec![ChatMessage {
            role: Role::User,
            content: "hi".to_string(),
            tool_calls: None,
            tool_call_id: None,
        }];
        assert_eq!(
            render_chat_prompt(&messages, &ChatTemplate::ChatML, None),
            "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    // -------------------------------------------------------------------------
    // Route-level tests against a real (tiny) in-memory model
    // -------------------------------------------------------------------------

    /// Write a minimal but genuinely loadable dense LLaMA GGUF (1 layer,
    /// hidden=8, vocab=12) with enough tokenizer metadata for
    /// `Tokenizer::from_gguf`. `eos_id` lets a test pick an EOS token the model
    /// will or won't emit, so generation length is controllable.
    ///
    /// `dominant` optionally forces a deterministic argmax: the LM-head
    /// (`output.weight`, column-major `[hidden, vocab]`, so each vocab row is a
    /// contiguous `hidden`-length block) row for `(token, weight)` is filled
    /// with `weight` while every other row stays a small constant. Choosing a
    /// `weight` whose sign matches the sign of the normed hidden's component sum
    /// makes that token's logit the unambiguous maximum, by a margin far larger
    /// than floating-point reduction noise — eliminating the tied-argmax
    /// nondeterminism a uniform LM head would produce.
    fn write_tiny_dense_gguf(
        eos_id: u32,
        dominant: Option<(usize, f32)>,
    ) -> (tempfile::TempDir, std::path::PathBuf) {
        use crate::gguf::{GgmlType, GgufBuilder, MetadataArray, MetadataValue, TensorToWrite};

        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("tiny_dense.gguf");

        let hidden = 8usize;
        let heads = 2usize;
        let head_dim = hidden / heads;
        let inter = 16usize;
        let vocab = 12usize;

        let const_bytes = |n: usize, value: f32| -> Vec<u8> {
            vec![value; n]
                .iter()
                .flat_map(|f| f.to_le_bytes())
                .collect()
        };

        // LM head: uniform 0.01 unless a dominant token is requested, in which
        // case that token's contiguous `hidden`-length row gets `weight`.
        let output_weight_bytes = {
            let mut vals = vec![0.01f32; hidden * vocab];
            if let Some((tok, weight)) = dominant {
                for h in 0..hidden {
                    vals[tok * hidden + h] = weight;
                }
            }
            vals.iter()
                .flat_map(|f| f.to_le_bytes())
                .collect::<Vec<u8>>()
        };

        // Vocabulary: index 0 decodes to "A" (used by the stop-sequence test),
        // 1 = <s>, 2 = </s>, then single ASCII letters.
        let token_strings = [
            "A", "<s>", "</s>", "b", "c", "d", "e", "f", "g", "h", "i", "j",
        ];
        assert_eq!(token_strings.len(), vocab);
        let tokens = MetadataValue::Array(MetadataArray {
            values: token_strings
                .iter()
                .map(|s| MetadataValue::String(s.to_string()))
                .collect(),
        });

        let mut b = GgufBuilder::new()
            .version(3)
            .architecture("llama")
            .metadata(
                "llama.embedding_length",
                MetadataValue::Uint32(hidden as u32),
            )
            .metadata("llama.block_count", MetadataValue::Uint32(1))
            .metadata(
                "llama.attention.head_count",
                MetadataValue::Uint32(heads as u32),
            )
            .metadata(
                "llama.attention.head_count_kv",
                MetadataValue::Uint32(heads as u32),
            )
            .metadata(
                "llama.feed_forward_length",
                MetadataValue::Uint32(inter as u32),
            )
            .metadata(
                "tokenizer.ggml.model",
                MetadataValue::String("llama".into()),
            )
            .metadata("tokenizer.ggml.tokens", tokens)
            .metadata("tokenizer.ggml.bos_token_id", MetadataValue::Uint32(1))
            .metadata("tokenizer.ggml.eos_token_id", MetadataValue::Uint32(eos_id));

        b = b
            .tensor(TensorToWrite::new(
                "token_embd.weight",
                vec![hidden as u64, vocab as u64],
                GgmlType::F32,
                const_bytes(hidden * vocab, 0.01),
            ))
            .tensor(TensorToWrite::new(
                "output_norm.weight",
                vec![hidden as u64],
                GgmlType::F32,
                const_bytes(hidden, 1.0),
            ))
            .tensor(TensorToWrite::new(
                "output.weight",
                vec![hidden as u64, vocab as u64],
                GgmlType::F32,
                output_weight_bytes,
            ))
            .tensor(TensorToWrite::new(
                "blk.0.attn_norm.weight",
                vec![hidden as u64],
                GgmlType::F32,
                const_bytes(hidden, 1.0),
            ))
            .tensor(TensorToWrite::new(
                "blk.0.attn_q.weight",
                vec![hidden as u64, (heads * head_dim) as u64],
                GgmlType::F32,
                const_bytes(hidden * heads * head_dim, 0.02),
            ))
            .tensor(TensorToWrite::new(
                "blk.0.attn_k.weight",
                vec![hidden as u64, (heads * head_dim) as u64],
                GgmlType::F32,
                const_bytes(hidden * heads * head_dim, 0.02),
            ))
            .tensor(TensorToWrite::new(
                "blk.0.attn_v.weight",
                vec![hidden as u64, (heads * head_dim) as u64],
                GgmlType::F32,
                const_bytes(hidden * heads * head_dim, 0.02),
            ))
            .tensor(TensorToWrite::new(
                "blk.0.attn_output.weight",
                vec![(heads * head_dim) as u64, hidden as u64],
                GgmlType::F32,
                const_bytes(hidden * heads * head_dim, 0.02),
            ))
            .tensor(TensorToWrite::new(
                "blk.0.ffn_norm.weight",
                vec![hidden as u64],
                GgmlType::F32,
                const_bytes(hidden, 1.0),
            ))
            .tensor(TensorToWrite::new(
                "blk.0.ffn_gate.weight",
                vec![hidden as u64, inter as u64],
                GgmlType::F32,
                const_bytes(hidden * inter, 0.03),
            ))
            .tensor(TensorToWrite::new(
                "blk.0.ffn_up.weight",
                vec![hidden as u64, inter as u64],
                GgmlType::F32,
                const_bytes(hidden * inter, 0.03),
            ))
            .tensor(TensorToWrite::new(
                "blk.0.ffn_down.weight",
                vec![inter as u64, hidden as u64],
                GgmlType::F32,
                const_bytes(hidden * inter, 0.03),
            ));

        b.write_to_file(&path).unwrap();
        (dir, path)
    }

    /// Build a fully-populated `AppState` from a tiny on-disk GGUF. Returns the
    /// `TempDir` so the caller keeps the backing file alive for the mmap.
    pub(in crate::server) fn build_state(
        eos_id: u32,
        dominant: Option<(usize, f32)>,
    ) -> (Arc<AppState>, tempfile::TempDir) {
        use crate::gguf::GgufFile;
        use crate::model::ModelLoader;

        let (dir, path) = write_tiny_dense_gguf(eos_id, dominant);

        let gguf = GgufFile::open(&path).unwrap();
        let tokenizer = Tokenizer::from_gguf(&gguf).unwrap();
        let chat_template = ChatTemplate::detect(&gguf);
        let chat_setup = crate::chat::ChatSetup::from_gguf(&gguf, &tokenizer);

        let loader = ModelLoader::load(&path).unwrap();
        let model_config = loader.config().clone();
        let model = loader.build_model().unwrap();

        let state = Arc::new(AppState {
            model: RwLock::new(Arc::new(model)),
            tokenizer: RwLock::new(Arc::new(tokenizer)),
            config: RwLock::new(model_config),
            model_name: RwLock::new("tiny-test".to_string()),
            model_path: RwLock::new(path.to_string_lossy().to_string()),
            chat_template: RwLock::new(chat_template),
            backend: RwLock::new(Arc::new(crate::backend::cpu::CpuBackend::new())),
            use_gpu: false,
            distributed_cluster: None,
            inference_semaphore: Arc::new(Semaphore::new(1)),
            request_queue: RequestQueue::new(8, 1),
            renderer: RwLock::new(chat_setup.renderer),
            tool_format: RwLock::new(chat_setup.tool_format),
            eog_ids: RwLock::new(chat_setup.eog_ids),
            add_bos: RwLock::new(chat_setup.add_bos),
            reload_lock: tokio::sync::Mutex::new(()),
            swap_lock: RwLock::new(()),
            max_context_len: 0,
            fail_reload_loads: std::sync::atomic::AtomicUsize::new(0),
            reload_events: std::sync::Mutex::new(Vec::new()),
        });
        (state, dir)
    }

    fn openai_router(state: Arc<AppState>) -> Router {
        Router::new()
            .route("/v1/chat/completions", post(chat_completions))
            .route("/v1/completions", post(completions))
            .route("/v1/embeddings", post(embeddings))
            .with_state(state)
    }

    pub(in crate::server) fn post_json(uri: &str, body: serde_json::Value) -> Request<Body> {
        Request::builder()
            .method("POST")
            .uri(uri)
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap()
    }

    pub(in crate::server) async fn body_string(resp: Response) -> String {
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        String::from_utf8_lossy(&bytes).to_string()
    }

    /// `/v1/completions` with `stream: true` is rejected up front (400) because
    /// the SSE frame schema is chat-shaped and would never satisfy a text
    /// completion client. The check happens before any model work.
    #[tokio::test]
    async fn completions_rejects_streaming_with_400() {
        let (state, _dir) = build_state(2, None);
        let app = openai_router(state);

        let resp = app
            .oneshot(post_json(
                "/v1/completions",
                serde_json::json!({ "prompt": "A", "stream": true }),
            ))
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let body: serde_json::Value = serde_json::from_str(&body_string(resp).await).unwrap();
        assert_eq!(body["error"]["type"], "invalid_request_error");
    }

    /// An unknown `encoding_format` on `/v1/embeddings` is a 400 before the
    /// model is ever consulted; only "float" and "base64" are accepted.
    #[tokio::test]
    async fn embeddings_rejects_unknown_encoding_format_with_400() {
        let (state, _dir) = build_state(2, None);
        let app = openai_router(state);

        let resp = app
            .oneshot(post_json(
                "/v1/embeddings",
                serde_json::json!({ "input": "hi", "encoding_format": "protobuf" }),
            ))
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let body: serde_json::Value = serde_json::from_str(&body_string(resp).await).unwrap();
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap()
                .contains("protobuf"),
            "error should name the bad format"
        );
    }

    /// A streaming chat completion emits real SSE: a leading role chunk, at
    /// least one `chat.completion.chunk` object carrying a `finish_reason`, and
    /// the terminal `[DONE]` sentinel. The `[DONE]` frame and finish chunk are
    /// always emitted regardless of what the tiny model samples, so this asserts
    /// the streaming wire protocol, not token content.
    #[tokio::test]
    async fn chat_completions_streams_sse_chunks_and_done() {
        let (state, _dir) = build_state(2, None);
        let app = openai_router(state);

        let resp = app
            .oneshot(post_json(
                "/v1/chat/completions",
                serde_json::json!({
                    "messages": [{ "role": "user", "content": "A" }],
                    "stream": true,
                    "max_tokens": 4
                }),
            ))
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::OK);
        let ct = resp
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string();
        assert!(
            ct.starts_with("text/event-stream"),
            "expected SSE content-type, got {ct}"
        );

        let body = body_string(resp).await;
        // At least the role chunk + finish chunk are chat.completion.chunk frames.
        let chunk_frames = body.matches("chat.completion.chunk").count();
        assert!(
            chunk_frames >= 2,
            "expected multiple chunk frames, got {chunk_frames}:\n{body}"
        );
        assert!(
            body.contains("\"finish_reason\""),
            "finish chunk must carry a finish_reason:\n{body}"
        );
        assert!(
            body.contains("[DONE]"),
            "stream must terminate with [DONE]:\n{body}"
        );
        // The role delta is sent first.
        assert!(
            body.contains("\"role\":\"assistant\""),
            "stream must open with an assistant role delta:\n{body}"
        );
    }

    /// Non-streaming generation that never emits EOS or a stop sequence reports
    /// `finish_reason: "length"` when it exhausts `max_tokens`. Determinism is
    /// guaranteed two ways: `eos_id = 999` is outside the 12-token vocab so EOS
    /// can never be sampled, and the LM head makes token 3 ("b") the dominant
    /// argmax so the model emits a fixed "bbb" rather than a tied/random token.
    /// The token budget is therefore the only possible terminator.
    #[tokio::test]
    async fn completions_reports_length_when_max_tokens_exhausted() {
        let (state, _dir) = build_state(999, Some((3, 4.0)));
        let app = openai_router(state);

        let resp = app
            .oneshot(post_json(
                "/v1/completions",
                serde_json::json!({ "prompt": "A", "stream": false, "max_tokens": 3 }),
            ))
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::OK);
        let body: serde_json::Value = serde_json::from_str(&body_string(resp).await).unwrap();
        assert_eq!(
            body["choices"][0]["finish_reason"], "length",
            "budget exhaustion must map to length:\n{body}"
        );
        // The dominant-token LM head makes generation deterministic.
        assert_eq!(body["choices"][0]["text"], "bbb");
    }

    /// A caller-supplied `stop` sequence terminates non-streaming generation
    /// with `finish_reason: "stop"` and truncates at the stop. The LM head makes
    /// token 3 ("b") the dominant argmax, so the model deterministically emits
    /// "b" on the first generated token; `stop: ["b"]` then triggers immediately
    /// and truncates to the empty string before it. `eos_id = 999` (out of
    /// vocab) rules out an EOS-driven "stop" so only the stop sequence can fire.
    #[tokio::test]
    async fn completions_honors_stop_sequence_with_stop_reason() {
        let (state, _dir) = build_state(999, Some((3, 4.0)));
        let app = openai_router(state);

        let resp = app
            .oneshot(post_json(
                "/v1/completions",
                serde_json::json!({
                    "prompt": "A",
                    "stream": false,
                    "max_tokens": 8,
                    "stop": ["b"]
                }),
            ))
            .await
            .unwrap();

        assert_eq!(resp.status(), StatusCode::OK);
        let body: serde_json::Value = serde_json::from_str(&body_string(resp).await).unwrap();
        assert_eq!(
            body["choices"][0]["finish_reason"], "stop",
            "a matched stop sequence must map to stop:\n{body}"
        );
        // Text before the stop match is emitted; the stop token itself is cut.
        assert!(
            !body["choices"][0]["text"].as_str().unwrap().contains("b"),
            "generated text must be truncated before the stop sequence:\n{body}"
        );
    }

    // -------------------------------------------------------------------------
    // The real router, assembled the way `run_server` assembles it
    // -------------------------------------------------------------------------

    /// `build_app_state` + `build_router` are `pub` so an embedder can serve
    /// the same API without binding a port, and their docs say so. These
    /// drive exactly that pair -- not a hand-rolled router over a hand-built
    /// `AppState` like the tests above -- so the claim is checked rather
    /// than asserted, and the assembly (clamps, semaphore sizing, route
    /// table) is covered end to end against a real, tiny GGUF.
    mod in_process_router {
        use super::write_tiny_dense_gguf;
        use crate::server::api::{ServerConfig, build_app_state, build_router};
        use axum::Router;
        use axum::body::Body;
        use axum::http::{Request, StatusCode};
        use std::sync::Arc;
        use tower::ServiceExt;

        /// A server config pointing at a freshly written tiny GGUF. The
        /// `TempDir` comes back so the caller keeps the mmap's backing file
        /// alive.
        fn config_for_tiny_model(
            eos_id: u32,
            dominant: Option<(usize, f32)>,
            max_concurrent: usize,
        ) -> (ServerConfig, tempfile::TempDir) {
            let (dir, path) = write_tiny_dense_gguf(eos_id, dominant);
            // In-crate, so functional-update syntax past `#[non_exhaustive]`
            // is available here; the binary has to assign field by field.
            let config = ServerConfig {
                model_path: path.to_string_lossy().to_string(),
                max_concurrent,
                max_queue_depth: 8,
                ..Default::default()
            };
            (config, dir)
        }

        fn router_for(config: &ServerConfig) -> Router {
            build_router(build_app_state(config).unwrap())
        }

        fn post_json(uri: &str, body: serde_json::Value) -> Request<Body> {
            Request::builder()
                .method("POST")
                .uri(uri)
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap()
        }

        async fn body_string(resp: axum::response::Response) -> String {
            let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
                .await
                .unwrap();
            String::from_utf8_lossy(&bytes).to_string()
        }

        /// A non-streaming chat completion through the real route table.
        /// `eos_id = 999` is out of the 12-token vocab and token 3 is the
        /// dominant argmax, so the budget is the only terminator and the
        /// text is deterministic.
        #[tokio::test(flavor = "multi_thread")]
        async fn serves_a_chat_completion_through_the_real_router() {
            let (config, _dir) = config_for_tiny_model(999, Some((3, 4.0)), 1);
            let app = router_for(&config);

            let resp = app
                .oneshot(post_json(
                    "/v1/chat/completions",
                    serde_json::json!({
                        "messages": [{ "role": "user", "content": "A" }],
                        "stream": false,
                        "max_tokens": 3
                    }),
                ))
                .await
                .unwrap();

            assert_eq!(resp.status(), StatusCode::OK);
            let body: serde_json::Value = serde_json::from_str(&body_string(resp).await).unwrap();
            assert_eq!(body["object"], "chat.completion");
            assert_eq!(body["choices"][0]["message"]["role"], "assistant");
            assert_eq!(body["choices"][0]["message"]["content"], "bbb");
            assert_eq!(body["choices"][0]["finish_reason"], "length");
            // The model name is the GGUF's file stem, as `build_app_state`
            // derives it.
            assert_eq!(body["model"], "tiny_dense");
        }

        /// The streaming path, which is where a request's `SequenceGuard`
        /// lives: the worker holds it for the whole generation and drops it
        /// when the stream ends. A stream that terminates with `[DONE]`
        /// proves the guard was released rather than deadlocking behind the
        /// single-permit semaphore -- the next request in the same process
        /// then goes through.
        #[tokio::test(flavor = "multi_thread")]
        async fn streams_then_frees_the_slot_for_the_next_request() {
            let (config, _dir) = config_for_tiny_model(999, Some((3, 4.0)), 1);
            let state = build_app_state(&config).unwrap();
            // One permit: a leaked slot would hang the second request.
            assert_eq!(state.inference_semaphore.available_permits(), 1);

            for attempt in 0..2 {
                let app = build_router(Arc::clone(&state));
                let resp = app
                    .oneshot(post_json(
                        "/v1/chat/completions",
                        serde_json::json!({
                            "messages": [{ "role": "user", "content": "A" }],
                            "stream": true,
                            "max_tokens": 2
                        }),
                    ))
                    .await
                    .unwrap();
                assert_eq!(resp.status(), StatusCode::OK, "attempt {attempt}");
                let body = body_string(resp).await;
                assert!(body.contains("[DONE]"), "attempt {attempt}:\n{body}");
            }
        }

        /// A locally loaded model shares one KV cache, so `build_app_state`
        /// clamps concurrency to 1 however much the caller asked for, and
        /// the semaphore and the queue both have to agree with the clamp --
        /// a semaphore of 4 over a one-cache model is the silent-garbage
        /// case the clamp exists to prevent.
        #[tokio::test(flavor = "multi_thread")]
        async fn a_local_model_is_clamped_to_one_concurrent_request() {
            let (config, _dir) = config_for_tiny_model(2, None, 4);
            let state = build_app_state(&config).unwrap();
            assert_eq!(state.inference_semaphore.available_permits(), 1);
            assert_eq!(state.request_queue.max_concurrent, 1);
            assert_eq!(state.request_queue.max_queue_depth, 8);
            assert!(state.distributed_cluster.is_none());
        }

        /// `/health` and `/v1/models` are part of the same table, and an
        /// embedder that calls `build_router` gets them too.
        #[tokio::test(flavor = "multi_thread")]
        async fn the_router_carries_health_and_model_listing() {
            let (config, _dir) = config_for_tiny_model(2, None, 1);
            let state = build_app_state(&config).unwrap();

            let resp = build_router(Arc::clone(&state))
                .oneshot(
                    Request::builder()
                        .uri("/health")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK);

            let resp = build_router(state)
                .oneshot(
                    Request::builder()
                        .uri("/v1/models")
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
            let body: serde_json::Value = serde_json::from_str(&body_string(resp).await).unwrap();
            assert_eq!(body["data"][0]["id"], "tiny_dense");
        }
    }

    // -------------------------------------------------------------------------
    // Model reload and device caches
    // -------------------------------------------------------------------------

    mod reload {
        use super::*;
        use std::sync::Mutex;

        /// A stand-in current model that records the device-cache calls a
        /// reload makes on it, and reports `freed` bytes released.
        struct Recorder {
            config: ModelConfig,
            calls: Arc<Mutex<Vec<&'static str>>>,
            freed: u64,
        }

        impl Model for Recorder {
            fn forward(
                &self,
                _tokens: &[u32],
                _ctx: &mut crate::model::InferenceContext,
            ) -> crate::model::ModelResult<crate::tensor::Tensor> {
                Err(crate::model::ModelError::UnsupportedArchitecture(
                    "recorder".into(),
                ))
            }
            fn config(&self) -> &ModelConfig {
                &self.config
            }
            fn architecture(&self) -> crate::model::Architecture {
                crate::model::Architecture::Llama
            }
            fn release_device_caches(&self) -> u64 {
                self.calls.lock().unwrap().push("release");
                self.freed
            }
            fn restore_device_caches(&self) {
                self.calls.lock().unwrap().push("restore");
            }
        }

        /// The test state's reload pieces: the state, the recorder serving
        /// in it, the recorder's call log, the path of a loadable
        /// replacement checkpoint, and the directory backing it.
        type Recorded = (
            Arc<AppState>,
            Arc<dyn Model>,
            Arc<Mutex<Vec<&'static str>>>,
            String,
            tempfile::TempDir,
        );

        /// A state serving a `Recorder` that has a device cache to give
        /// back (it reports 1 MiB released).
        async fn recorded_state() -> Recorded {
            recorded_state_freeing(1 << 20).await
        }

        /// A state serving a `Recorder` whose release frees `freed` bytes.
        async fn recorded_state_freeing(freed: u64) -> Recorded {
            let (state, dir) = build_state(2, None);
            let calls = Arc::new(Mutex::new(Vec::new()));
            let recorder: Arc<dyn Model> = Arc::new(Recorder {
                config: state.config.read().await.clone(),
                calls: Arc::clone(&calls),
                freed,
            });
            *state.model.write().await = Arc::clone(&recorder);
            let path = state.model_path.read().await.clone();
            (state, recorder, calls, path, dir)
        }

        /// A reload whose replacement builds first time never touches the
        /// serving model's device caches (it keeps serving at full speed
        /// while the replacement loads), then swaps it in.
        #[tokio::test]
        async fn a_reload_that_builds_first_time_leaves_the_caches_alone() {
            let (state, recorder, calls, path, _dir) = recorded_state().await;
            reload_model_from_path(&state, &path).await.unwrap();
            assert!(
                calls.lock().unwrap().is_empty(),
                "{:?}",
                calls.lock().unwrap()
            );
            assert!(!Arc::ptr_eq(&*state.model.read().await, &recorder));
        }

        /// When the replacement fails to build once (e.g. its GPU engine
        /// could not allocate next to the serving model's VRAM cache), the
        /// reload releases that cache, retries, and swaps the retry in.
        #[tokio::test]
        async fn a_reload_releases_the_caches_and_retries_after_a_failed_build() {
            let (state, recorder, calls, path, _dir) = recorded_state().await;
            state
                .fail_reload_loads
                .store(1, std::sync::atomic::Ordering::SeqCst);
            reload_model_from_path(&state, &path).await.unwrap();
            assert_eq!(*calls.lock().unwrap(), ["release"]);
            assert!(!Arc::ptr_eq(&*state.model.read().await, &recorder));
        }

        /// A failed GPU init on a model with nothing to release (a CPU model,
        /// a dense GPU engine, an empty cache) is not retried — the same long
        /// load would fail the same way — and the reload fails, the current
        /// model keeps serving, and the release's (empty) hold is lifted.
        #[tokio::test]
        async fn a_failed_build_with_nothing_to_release_is_not_retried() {
            let (state, recorder, calls, path, _dir) = recorded_state_freeing(0).await;
            // One injected failure: a retry would load the replacement.
            state
                .fail_reload_loads
                .store(1, std::sync::atomic::Ordering::SeqCst);
            let err = reload_model_from_path(&state, &path).await.unwrap_err();
            assert!(err.is::<super::super::super::api::GpuInitError>(), "{err}");
            assert_eq!(*calls.lock().unwrap(), ["release", "restore"]);
            assert!(Arc::ptr_eq(&*state.model.read().await, &recorder));
        }

        /// A reload of a checkpoint that cannot even be opened fails before
        /// touching the serving model: its warm device caches stay as they
        /// were (no release, nothing to restore).
        #[tokio::test]
        async fn a_reload_of_an_unopenable_checkpoint_leaves_the_caches_alone() {
            let (state, recorder, calls, _path, dir) = recorded_state().await;
            let missing = dir.path().join("no-such-model.gguf");
            assert!(
                reload_model_from_path(&state, &missing.to_string_lossy())
                    .await
                    .is_err()
            );
            assert!(
                calls.lock().unwrap().is_empty(),
                "{:?}",
                calls.lock().unwrap()
            );
            assert!(Arc::ptr_eq(&*state.model.read().await, &recorder));
        }

        /// A replacement that fails to build for a reason freeing device
        /// memory cannot fix (here: a GGUF that opens but has no tensors)
        /// fails the reload at once — no release of the serving model's
        /// cache, no second load.
        #[tokio::test]
        async fn a_reload_that_cannot_build_does_not_retry_or_release() {
            let (state, recorder, calls, _path, dir) = recorded_state().await;
            let empty = dir.path().join("no-tensors.gguf");
            crate::gguf::GgufBuilder::new()
                .version(3)
                .architecture("llama")
                .write_to_file(&empty)
                .unwrap();
            let err = reload_model_from_path(&state, &empty.to_string_lossy())
                .await
                .unwrap_err();
            assert!(!err.is::<super::super::super::api::GpuInitError>(), "{err}");
            assert!(
                calls.lock().unwrap().is_empty(),
                "{:?}",
                calls.lock().unwrap()
            );
            assert!(Arc::ptr_eq(&*state.model.read().await, &recorder));
        }

        /// When the replacement's GPU engine fails to initialise even after
        /// the release, the reload fails, the current model keeps serving,
        /// and its caches are restored — rather than the process exiting.
        #[tokio::test]
        async fn a_failed_reload_keeps_the_current_model_and_restores_its_caches() {
            let (state, recorder, calls, path, _dir) = recorded_state().await;
            state
                .fail_reload_loads
                .store(2, std::sync::atomic::Ordering::SeqCst);
            let err = reload_model_from_path(&state, &path).await.unwrap_err();
            assert!(err.to_string().contains("injected"), "{err}");
            assert_eq!(*calls.lock().unwrap(), ["release", "restore"]);
            assert!(Arc::ptr_eq(&*state.model.read().await, &recorder));
        }

        /// Dropping the caller's future part-way (a client that hangs up)
        /// does not cancel the reload: it still completes the swap, so the
        /// current model is never left released without being replaced.
        #[tokio::test]
        async fn a_dropped_reload_still_completes() {
            let (state, recorder, calls, path, _dir) = recorded_state().await;
            let mut reload = Box::pin(reload_model_from_path(&state, &path));
            assert!(futures::poll!(&mut reload).is_pending());
            drop(reload);
            let t0 = std::time::Instant::now();
            while Arc::ptr_eq(&*state.model.read().await, &recorder) {
                assert!(
                    t0.elapsed() < std::time::Duration::from_secs(30),
                    "the dropped reload never completed"
                );
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            }
            // Wait for the task to release the reload lock (it is done).
            drop(state.reload_lock.lock().await);
            assert!(
                calls.lock().unwrap().is_empty(),
                "{:?}",
                calls.lock().unwrap()
            );
        }

        /// Concurrent reloads never overlap: each enters and leaves the
        /// reload lock's critical section before the next enters.
        #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
        async fn concurrent_reloads_are_serialised() {
            let (state, _recorder, _calls, path, _dir) = recorded_state().await;
            let reloads: Vec<_> = (0..4)
                .map(|_| {
                    let state = Arc::clone(&state);
                    let path = path.clone();
                    tokio::spawn(async move { reload_model_from_path(&state, &path).await.is_ok() })
                })
                .collect();
            for r in reloads {
                assert!(r.await.unwrap());
            }
            let events: Vec<&str> = state
                .reload_events
                .lock()
                .unwrap()
                .iter()
                .copied()
                .filter(|e| *e != "swap_wait")
                .collect();
            assert_eq!(
                events,
                [
                    "enter", "exit", "enter", "exit", "enter", "exit", "enter", "exit"
                ]
            );
        }

        /// A SIGHUP reload reloads the path current once it holds the reload
        /// lock — not one read before a reload in flight changed it.
        #[tokio::test]
        async fn a_current_model_reload_reads_the_path_under_the_lock() {
            let (state, _recorder, _calls, path, dir) = recorded_state().await;
            let other = dir.path().join("other.gguf");
            std::fs::copy(&path, &other).unwrap();
            let held = state.reload_lock.lock().await;
            let reload = tokio::spawn({
                let state = Arc::clone(&state);
                async move { reload_current_model(&state).await }
            });
            // Let the reload run until it parks on the held lock (this is a
            // current-thread runtime: a yield runs every ready task to its
            // next await). A path read before taking the lock would have
            // happened by now, and would see the old path.
            for _ in 0..16 {
                tokio::task::yield_now().await;
            }
            assert!(!reload.is_finished(), "the reload waits for the lock");
            // A reload holding the lock moved the server to `other`.
            *state.model_path.write().await = other.to_string_lossy().into_owned();
            drop(held);
            let (name, _) = reload.await.unwrap().unwrap();
            assert_eq!(name, "other");
        }

        /// The swap waits for requests reading the model's parts under
        /// `swap_lock`, so none of them sees a mix of the old and the new.
        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn the_swap_waits_for_a_request_snapshotting_the_model() {
            let (state, recorder, calls, path, _dir) = recorded_state().await;
            let snapshot = state.swap_lock.read().await;
            let reload = tokio::spawn({
                let state = Arc::clone(&state);
                async move { reload_model_from_path(&state, &path).await.is_ok() }
            });
            // Wait (bounded) until the reload has loaded the replacement and
            // reached the swap (the `swap_wait` test event, recorded just
            // before it takes `swap_lock` for writing).
            let t0 = std::time::Instant::now();
            while !state.reload_events.lock().unwrap().contains(&"swap_wait") {
                assert!(t0.elapsed() < std::time::Duration::from_secs(30));
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            }
            assert!(calls.lock().unwrap().is_empty());
            // Give a swap that ignored the lock ample time to happen.
            tokio::time::sleep(std::time::Duration::from_millis(200)).await;
            assert!(
                Arc::ptr_eq(&*state.model.read().await, &recorder),
                "the model was swapped under a request's snapshot"
            );
            assert!(!reload.is_finished());
            drop(snapshot);
            assert!(reload.await.unwrap());
            assert!(!Arc::ptr_eq(&*state.model.read().await, &recorder));
        }

        /// A reload loads exactly as startup does: an architecture with its
        /// own engine (qwen4exp, no `build_model` arm) reloads, and the
        /// server's `--max-context-len` clamp applies.
        #[tokio::test]
        async fn a_reload_loads_like_startup() {
            let (mut state, _dir) = build_state(2, None);
            Arc::get_mut(&mut state).unwrap().max_context_len = 8;
            let dir = tempfile::TempDir::new().unwrap();
            let q = dir.path().join("q4e.gguf");
            crate::model::qwen4exp::tests::write_qwen4exp_model_gguf(&q, 8, 1, 2);
            let (_, ctx) = reload_model_from_path(&state, &q.to_string_lossy())
                .await
                .unwrap();
            assert_eq!(
                state.model.read().await.architecture(),
                crate::model::Architecture::Qwen4Exp
            );
            // The fixture's native context is 64.
            assert_eq!(ctx, 8, "the context clamp applied");
        }
    }

    // -------------------------------------------------------------------------
    // Inference slot lifetime
    // -------------------------------------------------------------------------

    mod slot {
        use super::*;
        use futures::StreamExt;
        use std::time::Duration;

        /// A test-controlled latch a [`SlowModel`] pass parks at while it is
        /// closed, so a test can drop its client while the worker is known
        /// to be inside a forward (it cannot have released its slot yet)
        /// instead of racing the worker's between-token cancellation check.
        #[derive(Default)]
        struct Gate {
            /// `true` while passes must park.
            closed: std::sync::Mutex<bool>,
            changed: std::sync::Condvar,
            /// Passes parked at the gate right now.
            parked: AtomicUsize,
        }

        impl Gate {
            /// Makes every later pass park until [`Gate::open`].
            fn close(&self) {
                *self.closed.lock().unwrap_or_else(|e| e.into_inner()) = true;
            }

            /// Lets parked (and later) passes through.
            fn open(&self) {
                *self.closed.lock().unwrap_or_else(|e| e.into_inner()) = false;
                self.changed.notify_all();
            }

            /// Called by a pass: parks while the gate is closed (at most
            /// 30 s, so a failing test cannot wedge a blocking thread).
            fn pass(&self) {
                let closed = self.closed.lock().unwrap_or_else(|e| e.into_inner());
                if !*closed {
                    return;
                }
                self.parked.fetch_add(1, Ordering::SeqCst);
                let (closed, _) = self
                    .changed
                    .wait_timeout_while(closed, Duration::from_secs(30), |closed| *closed)
                    .unwrap_or_else(|e| e.into_inner());
                self.parked.fetch_sub(1, Ordering::SeqCst);
                drop(closed);
            }

            /// Closes the gate and waits (at most 10 s) until a pass is
            /// parked at it: the worker is then stuck inside a forward.
            async fn close_and_wait_parked(&self) {
                self.close();
                let t0 = std::time::Instant::now();
                while self.parked.load(Ordering::SeqCst) == 0 {
                    assert!(
                        t0.elapsed() < Duration::from_secs(10),
                        "the worker never reached a forward"
                    );
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            }
        }

        /// Opens its gate when dropped, so a failed assertion does not leave
        /// a blocking thread parked.
        struct OpenOnDrop(Arc<Gate>);

        impl Drop for OpenOnDrop {
            fn drop(&mut self) {
                self.0.open();
            }
        }

        /// A model whose every forward (and hidden-state pass) takes 20 ms,
        /// so a generation is long enough to observe mid-flight. Its logits
        /// overwhelmingly favour `favour`'s tokens in order (by default only
        /// token 0, which is not the fixture's EOS, 2), so a generation runs
        /// to `max_tokens` unless cancelled. With a `gate`, each pass first
        /// waits at it (see [`Gate`]).
        struct SlowModel {
            config: ModelConfig,
            favour: Vec<(usize, f32)>,
            gate: Option<Arc<Gate>>,
        }

        impl SlowModel {
            fn new(config: ModelConfig) -> Self {
                Self {
                    config,
                    favour: vec![(0, 100.0)],
                    gate: None,
                }
            }

            fn pass(&self) {
                std::thread::sleep(Duration::from_millis(20));
                if let Some(gate) = &self.gate {
                    gate.pass();
                }
            }
        }

        impl Model for SlowModel {
            fn forward(
                &self,
                _tokens: &[u32],
                _ctx: &mut crate::model::InferenceContext,
            ) -> crate::model::ModelResult<crate::tensor::Tensor> {
                self.pass();
                let mut logits = vec![-100.0f32; self.config.vocab_size];
                for &(token, logit) in &self.favour {
                    logits[token] = logit;
                }
                Ok(crate::tensor::Tensor::from_f32(
                    &logits,
                    vec![self.config.vocab_size],
                )?)
            }
            fn hidden_states(
                &self,
                _tokens: &[u32],
                _ctx: &mut crate::model::InferenceContext,
            ) -> crate::model::ModelResult<crate::tensor::Tensor> {
                self.pass();
                let hidden = vec![1.0f32; self.config.hidden_size];
                Ok(crate::tensor::Tensor::from_f32(
                    &hidden,
                    vec![self.config.hidden_size],
                )?)
            }
            fn config(&self) -> &ModelConfig {
                &self.config
            }
            fn architecture(&self) -> crate::model::Architecture {
                crate::model::Architecture::Llama
            }
        }

        /// A test state serving a default [`SlowModel`] behind an (open)
        /// [`Gate`], and a guard that opens the gate when dropped.
        async fn gated_slow_state() -> (Arc<AppState>, tempfile::TempDir, Arc<Gate>, OpenOnDrop) {
            let (state, dir) = build_state(2, None);
            let config = state.config.read().await.clone();
            let gate = Arc::new(Gate::default());
            *state.model.write().await = Arc::new(SlowModel {
                gate: Some(Arc::clone(&gate)),
                ..SlowModel::new(config)
            });
            let guard = OpenOnDrop(Arc::clone(&gate));
            (state, dir, gate, guard)
        }

        /// With the worker parked inside a forward, drops `client` (the
        /// caller, handler or stream), checks the work still holds its slot
        /// (deterministic: the worker cannot have released it), then lets
        /// the worker go and checks it gives the slot back promptly.
        async fn drop_while_parked<T>(state: &AppState, gate: &Gate, client: T) {
            gate.close_and_wait_parked().await;
            drop(client);
            assert_slot_held(state);
            gate.open();
            assert_slot_released_promptly(state).await;
        }

        /// Asserts that the one inference slot is taken right now (the
        /// permit and its queue entry), by work its caller already dropped.
        fn assert_slot_held(state: &AppState) {
            assert_eq!(
                state.inference_semaphore.available_permits(),
                0,
                "the slot was freed while the work still ran"
            );
            assert_eq!(state.request_queue.queued_count(), 1);
        }

        /// Waits (at most 5 s — far less than the work would take to run to
        /// completion) for the slot to come back in full: the permit, the
        /// queue entry and the active count.
        async fn assert_slot_released_promptly(state: &AppState) {
            let t0 = std::time::Instant::now();
            while state.inference_semaphore.available_permits() == 0
                || state.request_queue.queued_count() != 0
                || state.request_queue.active_count() != 0
            {
                assert!(
                    t0.elapsed() < Duration::from_secs(5),
                    "the cancelled work kept its slot (permits {}, queued {}, active {})",
                    state.inference_semaphore.available_permits(),
                    state.request_queue.queued_count(),
                    state.request_queue.active_count()
                );
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            assert_eq!(state.inference_semaphore.available_permits(), 1);
            assert_eq!(state.request_queue.queued_count(), 0);
            assert_eq!(state.request_queue.active_count(), 0);
        }

        /// Polls `fut` until the request holds the slot (bounded), then lets
        /// its blocking work run a little.
        async fn run_until_slot_taken<F: std::future::Future + Unpin>(
            state: &AppState,
            fut: &mut F,
        ) {
            let t0 = std::time::Instant::now();
            while state.inference_semaphore.available_permits() != 0 {
                assert!(
                    t0.elapsed() < Duration::from_secs(30),
                    "the request never took the slot"
                );
                assert!(futures::poll!(&mut *fut).is_pending());
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            assert!(futures::poll!(&mut *fut).is_pending());
            tokio::time::sleep(Duration::from_millis(100)).await;
        }

        /// A caller (handler) that is dropped mid-generation — a client that
        /// disconnected — does not free the inference slot while the
        /// blocking generation still runs (the next request would be
        /// admitted onto the same device sequence), and the generation stops
        /// early instead of running to `max_tokens`, releasing the slot.
        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn a_dropped_generation_keeps_its_slot_until_it_stops() {
            let (state, _dir, gate, _open) = gated_slow_state().await;
            let snap = ModelSnapshot::take(&state).await;
            let slot = acquire_inference_slot_owned(Arc::clone(&state))
                .await
                .expect("a free slot");
            assert_eq!(state.inference_semaphore.available_permits(), 0);
            let mut generation = Box::pin(generate_response(
                snap,
                slot,
                "hello".to_string(),
                // ~20 s at 20 ms a token, unless cancelled.
                1000,
                SamplerConfig::default(),
                None,
                false,
            ));
            assert!(futures::poll!(&mut generation).is_pending());
            // Let the blocking task get going, then hang up.
            tokio::time::sleep(Duration::from_millis(100)).await;
            // The generation notices the cancellation at its next token and
            // gives the slot back — well before `max_tokens` would.
            drop_while_parked(&state, &gate, generation).await;
        }

        /// A generation whose caller is gone before its blocking work starts
        /// does not prefill at all (the prefill is one uninterruptible
        /// forward, as long as the whole prompt).
        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn a_generation_cancelled_before_it_starts_skips_the_prefill() {
            let (state, _dir) = build_state(2, None);
            /// Counts forwards; the first (the prefill) blocks 3 s.
            struct SlowPrefill {
                config: ModelConfig,
                forwards: Arc<AtomicUsize>,
            }
            impl Model for SlowPrefill {
                fn forward(
                    &self,
                    tokens: &[u32],
                    _ctx: &mut crate::model::InferenceContext,
                ) -> crate::model::ModelResult<crate::tensor::Tensor> {
                    self.forwards.fetch_add(1, Ordering::SeqCst);
                    if tokens.len() > 1 {
                        std::thread::sleep(Duration::from_secs(3));
                    }
                    let mut logits = vec![-100.0f32; self.config.vocab_size];
                    logits[0] = 100.0;
                    Ok(crate::tensor::Tensor::from_f32(
                        &logits,
                        vec![self.config.vocab_size],
                    )?)
                }
                fn config(&self) -> &ModelConfig {
                    &self.config
                }
                fn architecture(&self) -> crate::model::Architecture {
                    crate::model::Architecture::Llama
                }
            }
            let forwards = Arc::new(AtomicUsize::new(0));
            let config = state.config.read().await.clone();
            *state.model.write().await = Arc::new(SlowPrefill {
                config,
                forwards: Arc::clone(&forwards),
            });
            let snap = ModelSnapshot::take(&state).await;
            let slot = acquire_inference_slot_owned(Arc::clone(&state))
                .await
                .expect("a free slot");
            let cancelled = std::sync::atomic::AtomicBool::new(true);
            let r = tokio::task::spawn_blocking(move || {
                let _slot = slot;
                generate_response_blocking(
                    &snap,
                    "A b c d e f",
                    1000,
                    SamplerConfig::default(),
                    None,
                    false,
                    &cancelled,
                )
            })
            .await
            .unwrap();
            assert!(r.is_err());
            assert_eq!(forwards.load(Ordering::SeqCst), 0, "it prefilled");
            assert_slot_released_promptly(&state).await;
        }

        /// An embeddings batch whose client hangs up keeps its slot while
        /// its blocking work runs, then stops between texts and gives it
        /// back — well before the whole batch would have run.
        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn a_dropped_embeddings_batch_keeps_its_slot_until_it_stops() {
            let (state, _dir, gate, _open) = gated_slow_state().await;
            // Hundreds of texts at >= 20 ms each: seconds, unless cancelled.
            let input: Vec<String> = (0..500).map(|_| "A b c".to_string()).collect();
            let request: EmbeddingRequest = serde_json::from_value(serde_json::json!({
                "input": input,
            }))
            .unwrap();
            let mut fut = Box::pin(embeddings(State(Arc::clone(&state)), Json(request)));
            run_until_slot_taken(&state, &mut fut).await;
            drop_while_parked(&state, &gate, fut).await;
        }

        /// The OpenAI streaming worker of a tool-calling request (which
        /// sends nothing until the end, so a failed send never tells it the
        /// client left) notices a dropped stream on its next step and gives
        /// its slot back, instead of decoding all of `max_tokens`.
        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn a_dropped_tool_call_stream_releases_its_slot_promptly() {
            let (state, _dir) = build_state(2, None);
            // A vocabulary in which the JSON grammar can run forever: `{`
            // opens the document, `"` a key, and inside it `{` again
            // (allowed in a string), greedily, never closing it.
            let vocab = [
                "<unk>", "<s>", "</s>", "{", "\"", "a", "b", "c", "d", "e", "f", "g",
            ];
            let config = state.config.read().await.clone();
            assert_eq!(config.vocab_size, vocab.len());
            *state.tokenizer.write().await = Arc::new(Tokenizer::for_test(
                &vocab,
                vec![crate::tokenizer::TokenType::Normal; vocab.len()],
            ));
            let gate = Arc::new(Gate::default());
            let _open = OpenOnDrop(Arc::clone(&gate));
            *state.model.write().await = Arc::new(SlowModel {
                config,
                favour: vec![(3, 100.0), (4, 50.0)],
                gate: Some(Arc::clone(&gate)),
            });
            let app = Router::new()
                .route("/v1/chat/completions", post(chat_completions))
                .with_state(Arc::clone(&state));
            let resp = app
                .oneshot(post_json(
                    "/v1/chat/completions",
                    serde_json::json!({
                        "messages": [{"role": "user", "content": "hi"}],
                        "stream": true,
                        "temperature": 0.0,
                        // ~20 s at 20 ms a token, unless the worker stops.
                        "max_tokens": 1000,
                        "tools": [{"type": "function", "function": {
                            "name": "f", "parameters": {"type": "object"}
                        }}],
                    }),
                ))
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
            let mut body = resp.into_body().into_data_stream();
            // The leading role chunk: the stream is live.
            let first = tokio::time::timeout(Duration::from_secs(30), body.next())
                .await
                .expect("the stream started")
                .expect("a first frame")
                .unwrap();
            assert!(String::from_utf8_lossy(&first).contains("assistant"));
            // Let the worker decode a few (silent) tool-call tokens.
            tokio::time::sleep(Duration::from_millis(200)).await;
            drop_while_parked(&state, &gate, body).await;
        }

        /// The Anthropic worker keeps its slot after its non-streaming
        /// handler is dropped, then notices and releases it promptly.
        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn a_dropped_anthropic_message_keeps_its_slot_until_it_stops() {
            let (state, _dir, gate, _open) = gated_slow_state().await;
            let app = Router::new()
                .route(
                    "/v1/messages",
                    post(super::super::super::anthropic::messages),
                )
                .with_state(Arc::clone(&state));
            let mut fut = Box::pin(app.oneshot(post_json(
                "/v1/messages",
                serde_json::json!({
                    // ~20 s at 20 ms a token, unless the worker stops.
                    "max_tokens": 1000,
                    "temperature": 0.0,
                    "messages": [{"role": "user", "content": "hi"}],
                }),
            )));
            run_until_slot_taken(&state, &mut fut).await;
            drop_while_parked(&state, &gate, fut).await;
        }

        /// The Anthropic worker keeps its slot after its SSE stream is
        /// dropped, then notices and releases it promptly.
        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn a_dropped_anthropic_stream_keeps_its_slot_until_it_stops() {
            let (state, _dir, gate, _open) = gated_slow_state().await;
            let app = Router::new()
                .route(
                    "/v1/messages",
                    post(super::super::super::anthropic::messages),
                )
                .with_state(Arc::clone(&state));
            let resp = app
                .oneshot(post_json(
                    "/v1/messages",
                    serde_json::json!({
                        "max_tokens": 1000,
                        "temperature": 0.0,
                        "stream": true,
                        "messages": [{"role": "user", "content": "hi"}],
                    }),
                ))
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
            let mut body = resp.into_body().into_data_stream();
            let first = tokio::time::timeout(Duration::from_secs(30), body.next())
                .await
                .expect("the stream started")
                .expect("a first frame")
                .unwrap();
            assert!(String::from_utf8_lossy(&first).contains("message_start"));
            tokio::time::sleep(Duration::from_millis(200)).await;
            drop_while_parked(&state, &gate, body).await;
        }

        /// A malformed embeddings request is rejected before it takes (or
        /// waits for) a queue slot: with the only slot busy it still gets
        /// its 400 at once.
        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn a_bad_encoding_format_is_rejected_without_a_slot() {
            let (state, _dir) = build_state(2, None);
            let busy = acquire_inference_slot_owned(Arc::clone(&state))
                .await
                .expect("a free slot");
            let request: EmbeddingRequest = serde_json::from_value(serde_json::json!({
                "input": "hi",
                "encoding_format": "protobuf",
            }))
            .unwrap();
            let resp = tokio::time::timeout(
                Duration::from_secs(5),
                embeddings(State(Arc::clone(&state)), Json(request)),
            )
            .await
            .expect("the bad request waited for the busy slot");
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
            assert_eq!(state.request_queue.queued_count(), 1, "only the busy one");
            drop(busy);
            assert_slot_released_promptly(&state).await;
        }

        /// The Anthropic worker hands its sequence back
        /// (`Model::release_sequence`, which frees a distributed model's
        /// shard-side KV slot) when it finishes.
        #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
        async fn an_anthropic_message_releases_its_sequence() {
            /// Records `release_sequence` calls; always samples token 0.
            struct Releases {
                config: ModelConfig,
                released: Arc<AtomicUsize>,
            }
            impl Model for Releases {
                fn forward(
                    &self,
                    _tokens: &[u32],
                    _ctx: &mut crate::model::InferenceContext,
                ) -> crate::model::ModelResult<crate::tensor::Tensor> {
                    let mut logits = vec![-100.0f32; self.config.vocab_size];
                    logits[0] = 100.0;
                    Ok(crate::tensor::Tensor::from_f32(
                        &logits,
                        vec![self.config.vocab_size],
                    )?)
                }
                fn release_sequence(
                    &self,
                    _ctx: &crate::model::InferenceContext,
                ) -> crate::model::ModelResult<()> {
                    self.released.fetch_add(1, Ordering::SeqCst);
                    Ok(())
                }
                fn config(&self) -> &ModelConfig {
                    &self.config
                }
                fn architecture(&self) -> crate::model::Architecture {
                    crate::model::Architecture::Llama
                }
            }
            let (state, _dir) = build_state(2, None);
            let released = Arc::new(AtomicUsize::new(0));
            let config = state.config.read().await.clone();
            *state.model.write().await = Arc::new(Releases {
                config,
                released: Arc::clone(&released),
            });
            let app = Router::new()
                .route(
                    "/v1/messages",
                    post(super::super::super::anthropic::messages),
                )
                .with_state(Arc::clone(&state));
            let resp = app
                .oneshot(post_json(
                    "/v1/messages",
                    serde_json::json!({
                        "max_tokens": 4,
                        "temperature": 0.0,
                        "messages": [{"role": "user", "content": "hi"}],
                    }),
                ))
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
            // The response is sent before the worker returns; wait for it.
            assert_slot_released_promptly(&state).await;
            assert_eq!(released.load(Ordering::SeqCst), 1);
        }

        /// A send to a client that keeps its channel open but never reads
        /// gives up after the stall limit instead of parking the worker.
        #[test]
        fn a_stalled_send_gives_up() {
            let (tx, rx) = mpsc::channel::<u32>(1);
            assert!(send_bounded_within(&tx, 1, Duration::from_millis(50)));
            let t0 = std::time::Instant::now();
            assert!(!send_bounded_within(&tx, 2, Duration::from_millis(200)));
            let waited = t0.elapsed();
            assert!(waited >= Duration::from_millis(200), "{waited:?}");
            assert!(waited < Duration::from_secs(10), "{waited:?}");
            drop(rx);
            assert!(!send_bounded_within(&tx, 3, Duration::from_secs(10)));
        }
    }
}
