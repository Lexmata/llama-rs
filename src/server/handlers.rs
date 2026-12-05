//! HTTP request handlers

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use futures::stream::{self, Stream};
use tokio::sync::{OwnedSemaphorePermit, RwLock, Semaphore, mpsc};

#[cfg(feature = "rag")]
use axum::extract::Path;

use crate::engine::ChatTemplate;
use crate::model::ModelConfig;
use crate::model::embeddings::{EmbeddingConfig, EmbeddingExtractor};
use crate::sampling::grammar::GrammarSampler;
use crate::sampling::{Sampler, SamplerConfig};
use crate::tokenizer::Tokenizer;
use crate::{Backend, Model};

use super::types::*;

/// JSON grammar over the tokenizer's decoded vocabulary.
///
/// The mask must be built from the same text `GrammarSampler::record_token`
/// sees, so the vocabulary comes from `Tokenizer::grammar_vocab` (decoded for
/// `Normal`/`Byte` tokens).
#[cfg(test)]
fn json_grammar_sampler(tokenizer: &Tokenizer, vocab_size: usize) -> GrammarSampler {
    GrammarSampler::json(&tokenizer.grammar_vocab(vocab_size))
}

/// [`json_grammar_sampler`] over the tokenizer's cached grammar vocabulary
/// (built once per tokenizer, see [`Tokenizer::grammar_vocab`]). The first
/// build runs off the async runtime; a hot-swap replaces the tokenizer and
/// with it the cache. `end_ids` (the server's end-of-generation ids) are
/// given to the sampler, which blocks them until the JSON is complete -- as
/// the engine's routed path does -- so an end id whose piece is text the
/// grammar would take never ends a tools turn mid-document.
async fn cached_json_grammar_sampler(
    tokenizer: &Arc<Tokenizer>,
    vocab_size: usize,
    end_ids: &[u32],
) -> Result<GrammarSampler, tokio::task::JoinError> {
    // Warm cache: no blocking-pool handoff for an `Arc` already built.
    let vocab = match tokenizer.cached_grammar_vocab(vocab_size) {
        Some(vocab) => vocab,
        None => {
            let tok = Arc::clone(tokenizer);
            tokio::task::spawn_blocking(move || tok.grammar_vocab(vocab_size)).await?
        }
    };
    Ok(GrammarSampler::json(&vocab).with_end_ids(end_ids.iter().copied()))
}

// =============================================================================
// Application State
// =============================================================================

/// Decrement `counter` unless it is already zero (a plain CAS loop, so it
/// needs neither `fetch_update`, deprecated, nor its newer replacement).
fn saturating_decrement(counter: &std::sync::atomic::AtomicUsize) {
    let mut current = counter.load(Ordering::Acquire);
    while current > 0 {
        match counter.compare_exchange_weak(
            current,
            current - 1,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => return,
            Err(actual) => current = actual,
        }
    }
}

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
    /// The server's `--max-context-len` (0 = each model's own context):
    /// kept so a hot-swapped model is clamped exactly as the first load was.
    pub max_context_len: usize,
    /// Serializes model hot-swaps (see `reload_model_from_path`). An `Arc`
    /// so the guard can move into the blocking load it covers.
    pub reload_lock: Arc<tokio::sync::Mutex<()>>,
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
    /// The last request's sequence, resumed by a request that shares its
    /// prompt prefix (see [`PrefixCache`]).
    pub(crate) prefix_cache: Arc<PrefixCache>,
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
struct SequenceGuard {
    model: Arc<dyn Model>,
    ctx: crate::model::InferenceContext,
}

impl SequenceGuard {
    fn new(model: Arc<dyn Model>, backend: Arc<dyn Backend>) -> Self {
        let ctx = model.create_context(backend);
        Self { model, ctx }
    }

    /// End this sequence and start a new one in the same context: the
    /// model's out-of-context state (a distributed model's shard KV) is
    /// released, the context reset (position 0, empty KV and recurrent
    /// state) and given a new sequence id, so one allocation of the context
    /// serves several independent sequences in turn. Self-contained: the
    /// guard never relies on a caller resetting the context (the reset is
    /// cheap, and an embedding pass resetting again is harmless).
    fn restart(&mut self) {
        if let Err(e) = self.model.release_sequence(&self.ctx) {
            tracing::warn!(
                sequence_id = self.ctx.sequence_id,
                "releasing the sequence failed: {e}"
            );
        }
        self.ctx.reset();
        self.ctx.sequence_id = crate::model::next_sequence_id();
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

/// The previous request's sequence, kept so the next request can resume it.
///
/// Agents and chat clients resend the whole conversation on every request,
/// and each prompt starts with the previous one. Prefill is the slow part on
/// a CPU, so re-reading the shared prefix on every turn makes a long agent
/// episode quadratic. This slot keeps the last finished sequence's context
/// and the tokens its KV cache holds; a request whose prompt shares a prefix
/// rewinds that context to the shared part and prefills only the rest.
///
/// One slot, because a local model is served one request at a time
/// (`max_concurrent` is forced to 1 unless the model is distributed, and a
/// distributed model does not support rollback). Only models reporting
/// [`Model::supports_speculative_rollback`] are cached: for them the generic
/// KV cache is the whole sequence state, so rewinding it is exact.
#[derive(Default)]
pub(crate) struct PrefixCache {
    slot: std::sync::Mutex<Option<CachedSequence>>,
}

struct CachedSequence {
    /// The tokens whose keys and values `guard`'s KV cache holds, in order.
    tokens: Vec<u32>,
    guard: SequenceGuard,
}

impl PrefixCache {
    /// The cached context rewound to the longest prefix it shares with
    /// `prompt`, if it belongs to `model` and shares at least one token. At
    /// least the prompt's last token is always left to forward, so the
    /// caller gets fresh logits. The slot is emptied either way: a context
    /// is never shared by two requests.
    fn take(&self, model: &Arc<dyn Model>, prompt: &[u32]) -> Option<(SequenceGuard, usize)> {
        let cached = self.slot.lock().ok()?.take()?;
        if !Arc::ptr_eq(&cached.guard.model, model) || !model.supports_speculative_rollback() {
            return None;
        }
        let shared = cached
            .tokens
            .iter()
            .zip(prompt)
            .take_while(|(a, b)| a == b)
            .count();
        let keep = shared.min(prompt.len().saturating_sub(1));
        if keep == 0 {
            return None;
        }
        let mut guard = cached.guard;
        guard.ctx.rewind_to(keep);
        Some((guard, keep))
    }

    /// Keep `guard` for the next request; `tokens` are the ones its KV cache
    /// holds (`guard.position` of them).
    fn put(&self, guard: SequenceGuard, tokens: Vec<u32>) {
        if !guard.model.supports_speculative_rollback() || tokens.is_empty() {
            return;
        }
        if let Ok(mut slot) = self.slot.lock() {
            *slot = Some(CachedSequence { tokens, guard });
        }
    }

    /// Drop the cached sequence (the served model changed).
    pub(crate) fn clear(&self) {
        if let Ok(mut slot) = self.slot.lock() {
            *slot = None;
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
        saturating_decrement(&self.queue_depth);
    }

    fn promote_to_active(&self) {
        self.active.fetch_add(1, Ordering::AcqRel);
    }

    fn release_active(&self) {
        saturating_decrement(&self.active);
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
/// borrowing it. Required by the streaming chat path, where the queue slot must
/// outlive the handler and travel into the `'static` SSE stream. On drop it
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
    /// Join the active set: the queue's own `promote_to_active`, the one
    /// increment [`QueueGuard::promote`] uses too (paired with the
    /// `release_active` both guards' `Drop` makes).
    fn promote(&mut self) {
        self.state.request_queue.promote_to_active();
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

/// Why an inference slot was not granted: each API surface renders its own
/// envelope from this (the OpenAI one in [`acquire_inference_slot_owned`]).
pub(super) enum SlotError {
    /// The request queue is full (a retryable overload).
    QueueFull(String),
    /// The server is shutting down (the semaphore closed): not retryable.
    ShuttingDown,
}

/// Acquires a queue slot (429 if full) and the inference semaphore (503 on
/// shutdown), returning an owned permit and an [`OwnedQueueGuard`] so both
/// can move into the blocking work (or `'static` SSE stream) they admit,
/// released when that work ends rather than when the handler returns.
// `Response` is axum's own type and is genuinely large, but it IS the error
// here: this returns an already-rendered HTTP response for the failure
// path. Boxing it to satisfy the lint would add an allocation on every
// rejected request -- the hot path for the 429 this exists to send -- and
// every caller would have to unbox before returning it to axum.
#[allow(clippy::result_large_err)]
pub(super) async fn acquire_inference_slot_owned(
    state: Arc<AppState>,
) -> Result<(OwnedSemaphorePermit, OwnedQueueGuard), Response> {
    acquire_inference_slot_typed(state)
        .await
        .map_err(|e| match e {
            SlotError::QueueFull(why) => {
                let error =
                    ErrorResponse::new(format!("Server overloaded: {why}"), "rate_limit_exceeded");
                (StatusCode::TOO_MANY_REQUESTS, Json(error)).into_response()
            }
            SlotError::ShuttingDown => {
                let error = ErrorResponse::new("Server shutting down", "server_error");
                (StatusCode::SERVICE_UNAVAILABLE, Json(error)).into_response()
            }
        })
}

/// [`acquire_inference_slot_owned`] with a typed refusal.
pub(super) async fn acquire_inference_slot_typed(
    state: Arc<AppState>,
) -> Result<(OwnedSemaphorePermit, OwnedQueueGuard), SlotError> {
    // Enqueue (bounded by max_queue_depth). The guard is constructed from the
    // reservation IMMEDIATELY, before the `.await` below: axum drops the
    // handler future when a client disconnects, and a reservation that is not
    // owned by a guard at that moment is leaked for the lifetime of the
    // process. Enough of those and `max_queue_depth` is exhausted by clients
    // that are no longer connected, so the server 429s everything until it is
    // restarted. (The public `RequestQueue::try_enqueue` returns its
    // `QueueGuard` before any await for the same reason.)
    if let Err(e) = state.request_queue.reserve_slot() {
        return Err(SlotError::QueueFull(e.to_string()));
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
        Err(_) => return Err(SlotError::ShuttingDown),
    };

    guard.promote();

    Ok((permit, guard))
}

// =============================================================================
// Health & Models
// =============================================================================

pub async fn health(State(state): State<Arc<AppState>>) -> Json<HealthResponse> {
    let config = state.config.read().await;
    let model_name = state.model_name.read().await;
    Json(HealthResponse {
        status: "ok".to_string(),
        model: model_name.clone(),
        context_size: config.max_seq_len,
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
    // An empty batch has nothing to embed: refused before admission.
    if matches!(&request.input, EmbeddingInput::Batch(v) if v.is_empty()) {
        let error = ErrorResponse::new(
            "input must contain at least one string",
            "invalid_request_error",
        );
        return (StatusCode::BAD_REQUEST, Json(error)).into_response();
    }
    // encoding_format is checked before admission (a request-only check: a
    // malformed request never takes queue depth or waits for a permit).
    // "float" (default) returns raw arrays, "base64" returns little-endian
    // f32 bytes as base64; anything else is a 400.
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

    // A model that does not produce sentence embeddings (per-token
    // outputs, a reranker) fails every request: said before any request
    // queues for a slot it could never use.
    if let Err(e) = EmbeddingConfig::for_model(&*state.config.read().await) {
        return embeddings_unsupported(&e);
    }

    // Owned: the slot moves into the blocking work below and is released
    // when that work ends, not when the client disconnects.
    let (permit, guard) = match acquire_inference_slot_owned(Arc::clone(&state)).await {
        Ok(v) => v,
        Err(r) => return r,
    };

    // Taken by value: the strings move into the blocking work, never copied
    // (only `encoding_format` is still needed from the request).
    let base64 = request.encoding_format == "base64";
    let texts: Vec<String> = match request.input {
        EmbeddingInput::Single(s) => vec![s],
        EmbeddingInput::Batch(v) => v,
    };

    // One consistent snapshot (the model and its own tokenizer, never a mix
    // across a hot-swap); values, not guards held across the embedding work.
    let ServingSnapshot {
        model,
        tokenizer,
        config,
        model_name,
        backend,
        ..
    } = snapshot(&state).await;

    // The model's own pooling (its GGUF `pooling_type`), as RAG uses: one
    // model embeds the same way on every route. Checked again on the
    // snapshot: a hot-swap may have loaded another model since.
    let embed_config = match EmbeddingConfig::for_model(&config) {
        Ok(embed_config) => embed_config,
        Err(e) => return embeddings_unsupported(&e),
    };

    // Tokenizing and the forward passes are CPU-bound: they run on the
    // blocking pool (holding the admitted slot), never on a reactor thread.
    // A client that disconnects drops this future; the flag stops the
    // blocking loop at the next input (one forward is not interruptible).
    let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let _cancel_on_drop = CancelOnDrop(Arc::clone(&cancelled));
    let joined = tokio::task::spawn_blocking(move || -> Result<_, Box<Response>> {
        // The admitted slot lives with the work it admitted.
        let _slot = (permit, guard);
        // The extractor caps the input length to the model's context (the
        // server's `--max-context-len` clamp included).
        let extractor = EmbeddingExtractor::new(embed_config, &config);
        // One context for the whole batch (see `SequenceGuard::restart`),
        // created when the first input is embedded: an input refused at
        // tokenization never pays for a full-context KV allocation.
        let mut ctx: Option<SequenceGuard> = None;
        let mut results = Vec::with_capacity(texts.len());
        let mut total_prompt_tokens = 0usize;
        for (i, text) in texts.iter().enumerate() {
            if cancelled.load(std::sync::atomic::Ordering::Acquire) {
                // Nobody reads the reply; the response is discarded.
                let error = ErrorResponse::new("request cancelled", "server_error");
                return Err(Box::new(
                    (StatusCode::INTERNAL_SERVER_ERROR, Json(error)).into_response(),
                ));
            }
            // The exact tokens embedded, so usage matches the work done.
            let tokens = match extractor.tokenize(&tokenizer, text) {
                Ok(t) => t,
                // A max_length the template alone fills is the server's
                // configuration, not the client's input.
                Err(e @ crate::model::embeddings::EmbeddingError::MaxLengthTooSmall { .. }) => {
                    tracing::error!("embedding configuration error: {e}");
                    let error = ErrorResponse::new(
                        "the server's embedding configuration cannot embed any input".to_string(),
                        "server_error",
                    );
                    return Err(Box::new(
                        (StatusCode::INTERNAL_SERVER_ERROR, Json(error)).into_response(),
                    ));
                }
                // The fixed text every path uses; the detail is logged.
                Err(e) => {
                    tracing::debug!("embedding input[{i}] could not be tokenized: {e}");
                    let error = ErrorResponse::new(PROMPT_NOT_TOKENIZABLE, "invalid_request_error");
                    return Err(Box::new(
                        (StatusCode::BAD_REQUEST, Json(error)).into_response(),
                    ));
                }
            };
            total_prompt_tokens += tokens.len();

            // One sequence per text, in the request's one context: the
            // previous text's sequence is released and the context reset
            // (never a fresh KV cache allocation per input).
            let ctx = match ctx.as_mut() {
                Some(c) => {
                    c.restart();
                    c
                }
                None => ctx.insert(SequenceGuard::new(model.clone(), backend.clone())),
            };
            match extractor.embed_tokens(model.as_ref(), ctx, &tokens) {
                Ok(embedding) => {
                    results.push(EmbeddingData {
                        object: "embedding".to_string(),
                        embedding,
                        index: i,
                    });
                }
                // An input with no tokens is the client's mistake, not ours.
                Err(crate::model::embeddings::EmbeddingError::EmptyInput) => {
                    let error = ErrorResponse::new(
                        format!(
                            "input[{i}] tokenizes to no tokens; embeddings need non-empty input"
                        ),
                        "invalid_request_error",
                    );
                    return Err(Box::new(
                        (StatusCode::BAD_REQUEST, Json(error)).into_response(),
                    ));
                }
                // A server fault: logged in full, a fixed text to the client.
                Err(e) => {
                    tracing::error!("embedding failed: {e}");
                    let error = ErrorResponse::new("embedding failed", "server_error");
                    return Err(Box::new(
                        (StatusCode::INTERNAL_SERVER_ERROR, Json(error)).into_response(),
                    ));
                }
            }
        }
        Ok((results, total_prompt_tokens))
    })
    .await;
    let (results, total_prompt_tokens) = match joined {
        Ok(Ok(v)) => v,
        Ok(Err(response)) => return *response,
        Err(e) => {
            tracing::error!("embedding task failed: {e}");
            let error = ErrorResponse::new("embedding failed", "server_error");
            return (StatusCode::INTERNAL_SERVER_ERROR, Json(error)).into_response();
        }
    };

    if base64 {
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
    if let Some(refusal) = invalid_sampling(
        request.temperature,
        request.top_p,
        request.frequency_penalty,
        request.presence_penalty,
    ) {
        return refusal;
    }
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

    // The slot travels into the generation, which runs on the blocking pool:
    // it is released when the work ends, not when the client goes away.
    let slot = match acquire_inference_slot_owned(state.clone()).await {
        Ok(v) => v,
        Err(r) => return r,
    };

    let created = now_secs();
    let request_id = format!("chatcmpl-{}", created);

    // One consistent snapshot (values, not guards held across the
    // generation, so a hot-swap writer never waits behind a long reply).
    let snap = snapshot(&state).await;
    let prompt = render_chat_prompt(
        &request.messages,
        &snap.chat_template,
        request.tools.as_deref(),
    );
    let model_name = snap.model_name.clone();

    let sampler_config = SamplerConfig {
        temperature: request.temperature,
        top_p: request.top_p,
        frequency_penalty: request.frequency_penalty,
        presence_penalty: request.presence_penalty,
        ..Default::default()
    };

    let has_tools = request.tools.is_some();
    let forced_function = forced_function(&request.tool_choice);

    match generate_response(
        snap,
        slot,
        &prompt,
        request.max_tokens,
        sampler_config,
        request.stop.as_deref(),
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
        Err(e) => generation_error_response(e.as_ref()),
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
    if let Some(refusal) = invalid_sampling(request.temperature, request.top_p, 0.0, 0.0) {
        return refusal;
    }

    // The slot travels into the generation, which runs on the blocking pool:
    // it is released when the work ends, not when the client goes away.
    let slot = match acquire_inference_slot_owned(state.clone()).await {
        Ok(v) => v,
        Err(r) => return r,
    };

    let created = now_secs();
    let request_id = format!("cmpl-{}", created);
    // One consistent snapshot (see chat).
    let snap = snapshot(&state).await;
    let model_name = snap.model_name.clone();

    let sampler_config = SamplerConfig {
        temperature: request.temperature,
        top_p: request.top_p,
        ..Default::default()
    };

    match generate_response(
        snap,
        slot,
        &request.prompt,
        request.max_tokens,
        sampler_config,
        request.stop.as_deref(),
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
        Err(e) => generation_error_response(e.as_ref()),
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
        // The detail (paths, OS and parser errors) is logged; this
        // unauthenticated endpoint answers with a fixed text, as everywhere.
        Err(e) => {
            tracing::error!(model_path = %request.model_path, "model load failed: {e}");
            let error = ErrorResponse::new("model load failed", "server_error");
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
pub async fn reload_model_from_path(
    state: &AppState,
    model_path: &str,
) -> Result<(String, usize), Box<dyn std::error::Error + Send + Sync>> {
    reload_model(state, Some(model_path)).await
}

/// Reload the checkpoint currently served (SIGHUP). Its path is read only
/// once the reload lock is held, so a reload queued behind a running
/// `/v1/models/load` reloads the model that load installed -- never the
/// path it read beforehand, which would revert the swap.
pub async fn reload_current_model(
    state: &AppState,
) -> Result<(String, usize), Box<dyn std::error::Error + Send + Sync>> {
    reload_model(state, None).await
}

/// [`reload_model_from_path`] / [`reload_current_model`]: `model_path`
/// `None` reloads the current path, read under the reload lock.
async fn reload_model(
    state: &AppState,
    model_path: Option<&str>,
) -> Result<(String, usize), Box<dyn std::error::Error + Send + Sync>> {
    if let Some(cluster) = &state.distributed_cluster {
        tracing::warn!(
            cluster = %cluster,
            "model reload refused: this server serves a distributed model"
        );
        return Err(distributed_reload_refusal().into());
    }

    // One reload at a time, for the whole load and swap: concurrent loads
    // would hold several extra models at once, and the one that finished
    // last (not the one requested last) would end up installed. The owned
    // guard moves into the blocking load and comes back with its result:
    // a client that disconnects mid-load drops this future, but the guard
    // stays held by the load still running, so no second load can start.
    let reloading = Arc::clone(&state.reload_lock).lock_owned().await;
    let model_path = match model_path {
        Some(p) => p.to_string(),
        None => state.model_path.read().await.clone(),
    };
    let model_path = model_path.as_str();

    // The startup loader itself (context clamp, qwen4exp engine route, GPU
    // tier choice), run on the blocking pool: opening and building a
    // multi-GB checkpoint never occupies a reactor thread.
    let (path, max_context_len, use_gpu) =
        (model_path.to_string(), state.max_context_len, state.use_gpu);
    let (loaded, _reloading) = tokio::task::spawn_blocking(move || {
        let loaded = super::api::load_local_checkpoint(&path, max_context_len, use_gpu);
        (loaded, reloading)
    })
    .await?;
    let loaded = loaded?;
    let model_config = loaded.config;
    let chat_setup = loaded.chat_setup;

    let name = super::api::model_name_for(model_path);
    let ctx_size = model_config.max_seq_len;

    // Swap atomically: every write lock is taken (in `snapshot`'s order)
    // before anything is assigned, so a reader sees either the whole old
    // model state or the whole new one, never a mix (the new model with the
    // old tokenizer).
    {
        let mut model_w = state.model.write().await;
        let mut tokenizer_w = state.tokenizer.write().await;
        let mut config_w = state.config.write().await;
        let mut model_name_w = state.model_name.write().await;
        let mut model_path_w = state.model_path.write().await;
        let mut chat_template_w = state.chat_template.write().await;
        let mut backend_w = state.backend.write().await;
        let mut renderer_w = state.renderer.write().await;
        let mut tool_format_w = state.tool_format.write().await;
        let mut eog_ids_w = state.eog_ids.write().await;
        let mut add_bos_w = state.add_bos.write().await;
        *model_w = loaded.model;
        *tokenizer_w = Arc::new(loaded.tokenizer);
        *config_w = model_config;
        *model_name_w = name.clone();
        *model_path_w = model_path.to_string();
        *chat_template_w = loaded.chat_template;
        *backend_w = loaded.backend;
        *renderer_w = chat_setup.renderer;
        *tool_format_w = chat_setup.tool_format;
        *eog_ids_w = chat_setup.eog_ids;
        *add_bos_w = chat_setup.add_bos;
    }
    // The cached sequence belongs to the old model (and holds it in memory).
    state.prefix_cache.clear();

    tracing::info!("Hot-swap complete: {} (ctx={})", name, ctx_size);
    Ok((name, ctx_size))
}

// =============================================================================
// Internal helpers
// =============================================================================

/// A consistent view of the loaded model for one request: everything a
/// generation or embedding needs, cloned out of [`AppState`].
pub(crate) struct ServingSnapshot {
    pub(crate) model: Arc<dyn Model>,
    pub(crate) tokenizer: Arc<Tokenizer>,
    pub(crate) config: ModelConfig,
    pub(crate) model_name: String,
    pub(crate) chat_template: ChatTemplate,
    pub(crate) backend: Arc<dyn Backend>,
    pub(crate) renderer: Option<Arc<crate::chat::PromptRenderer>>,
    pub(crate) tool_format: crate::chat::ToolFormat,
    pub(crate) eog_ids: Vec<u32>,
    pub(crate) add_bos: bool,
    pub(crate) prefix_cache: Arc<PrefixCache>,
}

/// The answer when the served model cannot produce sentence embeddings: a
/// property of the server's model, not of the request -- 501, the same for
/// every request until another model is loaded.
fn embeddings_unsupported(e: &crate::model::EmbeddingError) -> Response {
    let error = ErrorResponse::new(
        format!("the served model cannot produce embeddings: {e}"),
        "not_supported_error",
    );
    (StatusCode::NOT_IMPLEMENTED, Json(error)).into_response()
}

/// Take a [`ServingSnapshot`]: every read lock is held together while the
/// values are cloned, in the hot-swap's lock order (a subsequence of it, so
/// no deadlock), so a request never mixes the old and the new model.
pub(crate) async fn snapshot(state: &AppState) -> ServingSnapshot {
    let model = state.model.read().await;
    let tokenizer = state.tokenizer.read().await;
    let config = state.config.read().await;
    let model_name = state.model_name.read().await;
    let chat_template = state.chat_template.read().await;
    let backend = state.backend.read().await;
    let renderer = state.renderer.read().await;
    let tool_format = state.tool_format.read().await;
    let eog_ids = state.eog_ids.read().await;
    let add_bos = state.add_bos.read().await;
    ServingSnapshot {
        model: Arc::clone(&model),
        tokenizer: Arc::clone(&tokenizer),
        config: config.clone(),
        model_name: model_name.clone(),
        chat_template: chat_template.clone(),
        backend: Arc::clone(&backend),
        renderer: renderer.clone(),
        tool_format: *tool_format,
        eog_ids: eog_ids.clone(),
        add_bos: *add_bos,
        prefix_cache: Arc::clone(&state.prefix_cache),
    }
}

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

/// Generate a whole (non-streaming) reply from a consistent
/// [`ServingSnapshot`]. The prompt is encoded and checked off the async
/// runtime, the grammar (if any) is built after the checks, and the prefill
/// and decode loop run on the blocking pool with the inference slot moved
/// into them (released when the work ends, not when the client goes away;
/// a client that goes away only sets the cancel flag the loop checks).
async fn generate_response(
    snap: ServingSnapshot,
    slot: (OwnedSemaphorePermit, OwnedQueueGuard),
    prompt: &str,
    max_tokens: usize,
    sampler_config: SamplerConfig,
    stop_sequences: Option<&[String]>,
    use_json_grammar: bool,
) -> Result<(String, usize, usize, String), Box<dyn std::error::Error + Send + Sync>> {
    let ServingSnapshot {
        model,
        tokenizer,
        config,
        chat_template,
        backend,
        eog_ids,
        prefix_cache,
        ..
    } = snap;
    let (vocab_size, max_seq_len) = (config.vocab_size, config.max_seq_len);

    // The model's BOS policy, as for every other entry point, encoded off
    // the async runtime (CPU work proportional to the prompt). A prompt that
    // cannot be tokenized is the client's error (a 400), as when streaming.
    let prompt_tokens = tokio::task::spawn_blocking({
        let tokenizer = Arc::clone(&tokenizer);
        let prompt = prompt.to_string();
        move || tokenizer.encode(&prompt, tokenizer.default_add_bos())
    })
    .await?
    // The same fixed text on every path; the detail stays in the log.
    .map_err(|e| {
        tracing::debug!("prompt tokenization failed: {e}");
        Box::new(RequestRefused(PROMPT_NOT_TOKENIZABLE.to_string()))
    })?;
    // A prompt with no tokens is refused (as the gateway refuses it), never
    // generated from an arbitrary seed token; one the context cannot hold
    // is refused, never prefilled with a silently skipped middle.
    if prompt_tokens.is_empty() {
        return Err(Box::new(RequestRefused(EMPTY_PROMPT.to_string())));
    }
    if let Some(msg) = prompt_overflow(prompt_tokens.len(), max_seq_len) {
        return Err(Box::new(RequestRefused(msg)));
    }
    // Never decode past the context: the reply ends with "length" there.
    let max_tokens = max_tokens.min(max_seq_len - prompt_tokens.len());

    // Optional grammar sampler for structured JSON output, built only for a
    // prompt that passed its checks (a cold cache decodes the whole vocab).
    let grammar = if use_json_grammar {
        Some(cached_json_grammar_sampler(&tokenizer, vocab_size, &eog_ids).await?)
    } else {
        None
    };

    // Chat-template patterns plus the caller's `stop`. A tools (JSON
    // grammar) turn is not cut by stop sequences: its JSON is parsed whole,
    // exactly as on the streaming path.
    let stops: Vec<String> = if use_json_grammar {
        Vec::new()
    } else {
        chat_template
            .stop_patterns()
            .iter()
            .map(|p| p.to_string())
            .chain(stop_sequences.unwrap_or(&[]).iter().cloned())
            .collect()
    };

    let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let _cancel_on_drop = CancelOnDrop(Arc::clone(&cancelled));
    tokio::task::spawn_blocking(move || {
        let _slot = slot;
        generate_blocking(
            model,
            backend,
            &tokenizer,
            prompt_tokens,
            max_tokens,
            Sampler::new(sampler_config, vocab_size),
            grammar,
            &stops,
            &eog_ids,
            &cancelled,
            Some(prefix_cache),
        )
    })
    .await?
}

/// Sets its flag when dropped: the handler future is gone (a client that
/// disconnected), so detached work it started should stop. Shared by the
/// OpenAI handlers and `/v1/systemone`.
pub(super) struct CancelOnDrop(pub(super) Arc<std::sync::atomic::AtomicBool>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, std::sync::atomic::Ordering::Release);
    }
}

/// A server-side failure: the detail is logged, the client gets a fixed
/// message (never engine internals such as device errors or addresses).
fn server_fault(what: &str, e: &dyn std::fmt::Display) -> StepEnd {
    tracing::error!("{what} failed: {e}");
    StepEnd::Fail {
        message: "generation failed".to_string(),
        client: false,
    }
}

/// How one server decode step ended (see [`ServerDecoder::step`]).
pub(crate) enum StepEnd {
    /// The reply is over normally (end id, stop sequence, grammar done).
    Stop,
    /// The consumer went away: nobody reads the reply.
    Cancelled,
    /// Generation failed; `client` marks a failure the request caused.
    Fail { message: String, client: bool },
}

/// The one per-token decode step of the OpenAI server's generation loops
/// (non-streaming and streaming): forward the last token, mask the logits
/// in place with the grammar (one reused mask buffer), sample, stop on an
/// end-of-turn id, render the token (byte-safe decode, stop hold-back), and
/// record it in the grammar. Both loops drive this, so a grammar, stop or
/// decode rule cannot reach one path and miss the other.
pub(crate) struct ServerDecoder<'a> {
    model: Arc<dyn Model>,
    /// `Some` until drop, which hands it to `prefix_cache`.
    ctx: Option<SequenceGuard>,
    /// Where the finished sequence goes for the next request to resume.
    prefix_cache: Option<Arc<PrefixCache>>,
    /// Prompt tokens past a resumed prefix still to forward before the first
    /// sample (all but the last; `constrained_step` forwards that one).
    resume_gap: bool,
    /// A step failed: the context may be half-updated, so it is not cached.
    failed: bool,
    sampler: Sampler,
    grammar: Option<GrammarSampler>,
    render: crate::engine::ReplyRenderer,
    tokenizer: &'a Tokenizer,
    stop_refs: Vec<&'a str>,
    eog_ids: &'a [u32],
    all_tokens: Vec<u32>,
    mask: Vec<bool>,
    /// Generated tokens so far (the one completing a stop sequence counts).
    pub(crate) completion_tokens: usize,
    /// The token the last [`Self::step`] sampled and kept (`None` when the
    /// step sampled nothing, or an end id that ends the reply).
    pub(crate) sampled: Option<u32>,
}

impl<'a> ServerDecoder<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        model: Arc<dyn Model>,
        backend: Arc<dyn Backend>,
        tokenizer: &'a Tokenizer,
        prompt_tokens: Vec<u32>,
        sampler: Sampler,
        grammar: Option<GrammarSampler>,
        stops: &'a [String],
        eog_ids: &'a [u32],
        prefix_cache: Option<Arc<PrefixCache>>,
    ) -> Self {
        let resumed = prefix_cache
            .as_ref()
            .and_then(|cache| cache.take(&model, &prompt_tokens));
        let resume_gap = resumed
            .as_ref()
            .is_some_and(|(_, keep)| keep + 1 < prompt_tokens.len());
        let ctx = match resumed {
            Some((guard, keep)) => {
                tracing::debug!(
                    reused = keep,
                    prompt = prompt_tokens.len(),
                    "resuming cached prompt prefix"
                );
                guard
            }
            None => SequenceGuard::new(model.clone(), backend),
        };
        Self {
            model,
            ctx: Some(ctx),
            prefix_cache,
            resume_gap,
            failed: false,
            sampler,
            grammar,
            render: crate::engine::ReplyRenderer::default(),
            tokenizer,
            stop_refs: stops.iter().map(String::as_str).collect(),
            eog_ids,
            all_tokens: prompt_tokens,
            mask: Vec::new(),
            completion_tokens: 0,
            sampled: None,
        }
    }

    /// One token: the text it releases goes to `out`; `Some` ends the reply.
    /// The first step forwards the whole prompt (chunked, and abandoned at a
    /// chunk boundary once `cancelled` is set).
    pub(crate) fn step(
        &mut self,
        out: &mut String,
        cancelled: &dyn Fn() -> bool,
    ) -> Option<StepEnd> {
        let end = self.step_inner(out, cancelled);
        if matches!(end, Some(StepEnd::Fail { .. })) {
            self.failed = true;
        }
        end
    }

    /// Forward the prompt tokens between a resumed prefix and the last
    /// prompt token, leaving the context where a fresh one is after
    /// `constrained_step` forwarded all but the last token: one forward of
    /// the last token away from the first sample. `Ok(false)`: cancelled.
    fn forward_resume_gap(
        &mut self,
        cancelled: &dyn Fn() -> bool,
    ) -> crate::model::ModelResult<bool> {
        self.resume_gap = false;
        let ctx = self.ctx.as_deref_mut().expect("context present until drop");
        let gap = &self.all_tokens[ctx.position..self.all_tokens.len() - 1];
        if gap.is_empty() {
            return Ok(true);
        }
        if cancelled() {
            return Ok(false);
        }
        self.model.forward(gap, ctx)?;
        Ok(true)
    }

    fn step_inner(&mut self, out: &mut String, cancelled: &dyn Fn() -> bool) -> Option<StepEnd> {
        self.sampled = None;
        // Tokens that already end in EOS have nothing more to generate, as in
        // the engine's decode loop (a routed request), so the two paths
        // agree. Checked every step, like the engine's: it is O(1) (the last
        // token only), and besides the prompt it also ends a turn on a
        // sampled EOS that the end-id set does not list.
        if crate::engine::ends_in_eos(self.tokenizer, &self.all_tokens) {
            return Some(StepEnd::Stop);
        }
        if self.resume_gap {
            match self.forward_resume_gap(cancelled) {
                Ok(true) => {}
                Ok(false) => return Some(StepEnd::Cancelled),
                Err(e) => return Some(server_fault("prompt prefill", &e)),
            }
        }
        let core = crate::engine::constrained_step(
            self.model.as_ref(),
            self.ctx.as_deref_mut().expect("context present until drop"),
            &self.all_tokens,
            &mut self.sampler,
            self.grammar.as_ref(),
            &mut self.mask,
            cancelled,
        );
        let next = match core {
            Ok(crate::engine::CoreStep::Token(t)) => t,
            // Nobody reads the reply any more: end quietly.
            Ok(crate::engine::CoreStep::Cancelled) => return Some(StepEnd::Cancelled),
            Ok(crate::engine::CoreStep::GrammarComplete) => return Some(StepEnd::Stop),
            Err(crate::engine::EngineError::Grammar(crate::engine::GrammarError::DeadEnd)) => {
                return Some(StepEnd::Fail {
                    message: "the grammar admits no next token; generation cannot continue"
                        .to_string(),
                    client: true,
                });
            }
            Err(e) => return Some(server_fault("generation step", &e)),
        };
        // Every id that ends a turn for this model, not just `eos`: Llama 3
        // ends on `<|eot_id|>`, GLM on `<|user|>`, Gemma on `<end_of_turn>`,
        // and those decode to "" so no stop *pattern* can catch them either.
        if self.eog_ids.contains(&next) {
            return Some(StepEnd::Stop);
        }
        self.all_tokens.push(next);
        self.completion_tokens += 1;
        self.sampled = Some(next);
        // An undecodable token is an error, never silently dropped text.
        let stopped = match self.render.push(self.tokenizer, next, &self.stop_refs, out) {
            Ok(stopped) => stopped,
            Err(e) => return Some(server_fault("decode", &e)),
        };
        // Recorded by id: a split character is checked and recorded whole.
        if let Some(gs) = self.grammar.as_mut() {
            gs.record_token_id(next);
        }
        if stopped || self.grammar.as_ref().is_some_and(|gs| gs.is_complete()) {
            return Some(StepEnd::Stop);
        }
        None
    }

    /// Held-back text and a character the generation ended inside (as
    /// U+FFFD); nothing after a stop sequence or an undecodable token.
    pub(crate) fn finish(&mut self) -> Option<String> {
        self.render.finish(&self.stop_refs)
    }
}

impl Drop for ServerDecoder<'_> {
    /// Hand the sequence to the prefix cache unless a step failed or a panic
    /// is unwinding (either may have left the KV cache half-written).
    fn drop(&mut self) {
        let (Some(cache), Some(guard)) = (self.prefix_cache.take(), self.ctx.take()) else {
            return;
        };
        if self.failed || std::thread::panicking() {
            return;
        }
        let held = guard.position.min(self.all_tokens.len());
        cache.put(guard, self.all_tokens[..held].to_vec());
    }
}

/// The generation loop of [`generate_response`], run on the blocking pool.
#[allow(clippy::too_many_arguments)]
fn generate_blocking(
    model: Arc<dyn Model>,
    backend: Arc<dyn Backend>,
    tokenizer: &Tokenizer,
    prompt_tokens: Vec<u32>,
    max_tokens: usize,
    sampler: Sampler,
    grammar: Option<GrammarSampler>,
    stops: &[String],
    eog_ids: &[u32],
    cancelled: &std::sync::atomic::AtomicBool,
    prefix_cache: Option<Arc<PrefixCache>>,
) -> Result<(String, usize, usize, String), Box<dyn std::error::Error + Send + Sync>> {
    let prompt_len = prompt_tokens.len();
    let mut dec = ServerDecoder::new(
        model,
        backend,
        tokenizer,
        prompt_tokens,
        sampler,
        grammar,
        stops,
        eog_ids,
        prefix_cache,
    );
    let mut response_text = String::new();
    let is_cancelled = || cancelled.load(std::sync::atomic::Ordering::Acquire);
    // Defaults to "length": the loop exhausted `max_tokens` without an end.
    let mut finish_reason = "length";
    for _ in 0..max_tokens {
        // A client that went away ends the step (`StepEnd::Cancelled`).
        match dec.step(&mut response_text, &is_cancelled) {
            None => {}
            Some(StepEnd::Stop) => {
                finish_reason = "stop";
                break;
            }
            // The client went away: nobody reads the reply.
            Some(StepEnd::Cancelled) => break,
            Some(StepEnd::Fail {
                message,
                client: true,
            }) => {
                return Err(Box::new(RequestRefused(message)));
            }
            // Already logged in full by `server_fault`.
            Some(StepEnd::Fail {
                message,
                client: false,
            }) => return Err(Box::new(LoggedFault(message))),
        }
    }
    if let Some(rest) = dec.finish() {
        response_text.push_str(&rest);
    }
    Ok((
        response_text.trim().to_string(),
        prompt_len,
        dec.completion_tokens,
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
    /// Generation failed mid-stream: sent as an OpenAI-style `error` event,
    /// then the `[DONE]` sentinel. `client` marks a failure the request
    /// caused (a grammar dead end): `invalid_request_error`, as the
    /// non-streaming path and the gateway report it, not `server_error`.
    Error { message: String, client: bool },
}

/// A request the server cannot serve as asked (a prompt over the context,
/// a grammar with no admissible next token): the client's request, not a
/// server fault, so it is answered with a 4xx.
#[derive(Debug)]
struct RequestRefused(String);

impl std::fmt::Display for RequestRefused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for RequestRefused {}

/// The HTTP response for a failed `generate_response`: a 400
/// `invalid_request_error` for a [`RequestRefused`], else a 500.
fn generation_error_response(e: &(dyn std::error::Error + Send + Sync + 'static)) -> Response {
    if let Some(refused) = e.downcast_ref::<RequestRefused>() {
        let error = ErrorResponse::new(refused.0.clone(), "invalid_request_error");
        return (StatusCode::BAD_REQUEST, Json(error)).into_response();
    }
    // A failed helper task (tokenization, grammar setup): its panic text
    // stays in the log, the client gets a fixed message.
    if e.downcast_ref::<tokio::task::JoinError>().is_some() {
        tracing::error!("generation helper task failed: {e}");
        let error = ErrorResponse::new("internal task failed", "server_error");
        return (StatusCode::INTERNAL_SERVER_ERROR, Json(error)).into_response();
    }
    // Any other failure is the server's: logged in full (once: a
    // `LoggedFault` was logged where it happened), answered with a fixed
    // message (never device errors, addresses or paths).
    if e.downcast_ref::<LoggedFault>().is_none() {
        tracing::error!("generation failed: {e}");
    }
    let error = ErrorResponse::new("generation failed", "server_error");
    (StatusCode::INTERNAL_SERVER_ERROR, Json(error)).into_response()
}

/// A 500 with a fixed client-facing `message` for a server-side fault; the
/// `detail` (store errors carrying hosts, connection strings or SQL) is
/// logged, never returned -- the rule every handler follows.
#[cfg_attr(not(feature = "rag"), allow(dead_code))]
fn fault_response(
    message: &'static str,
    error_type: &'static str,
    detail: &dyn std::fmt::Display,
) -> Response {
    tracing::error!("{message}: {detail}");
    let error = ErrorResponse::new(message, error_type);
    (StatusCode::INTERNAL_SERVER_ERROR, Json(error)).into_response()
}

/// The refusal for a request that renders to no prompt tokens: the one text
/// every path (OpenAI, Anthropic, the cluster gateway) answers with.
pub(crate) const EMPTY_PROMPT: &str = "the request rendered to an empty prompt";

/// The refusal for a prompt that cannot be tokenized: the one text every
/// path (OpenAI, Anthropic, the cluster gateway, `/v1/systemone`) answers
/// with ([`crate::tokenizer::NOT_TOKENIZABLE`]).
pub(crate) const PROMPT_NOT_TOKENIZABLE: &str = crate::tokenizer::NOT_TOKENIZABLE;

/// A server fault whose detail was already logged where it happened; its
/// message is the fixed client-facing one.
#[derive(Debug)]
struct LoggedFault(String);

impl std::fmt::Display for LoggedFault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for LoggedFault {}

/// `Some(message)` when a `prompt_len`-token prompt does not fit a
/// `max_seq_len` context with room for at least one generated token (the
/// engine's [`crate::engine::check_prompt_fits`] rule and message).
pub(crate) fn prompt_overflow(prompt_len: usize, max_seq_len: usize) -> Option<String> {
    crate::engine::check_prompt_fits(prompt_len, max_seq_len)
        .err()
        .map(|e| e.to_string())
}

/// The data of a mid-stream error event: the OpenAI error envelope, so a
/// client can tell a failed generation from a normal `finish_reason`.
fn stream_error_body(message: &str, error_type: &str) -> String {
    serde_json::json!({
        "error": {"message": message, "type": error_type, "code": null}
    })
    .to_string()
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
/// generation. The owned semaphore permit + queue guard move into the blocking
/// worker and are released when the generation ends; a client that
/// disconnects drops the stream, which the worker sees at its next step (the
/// closed channel) and stops.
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

    // One consistent snapshot of the loaded model (never the new model with
    // the old tokenizer across a hot-swap); no lock guard crosses into the
    // blocking thread.
    let ServingSnapshot {
        model,
        tokenizer,
        config,
        model_name,
        chat_template,
        backend,
        eog_ids,
        prefix_cache,
        ..
    } = snapshot(&state).await;
    let prompt = render_chat_prompt(&request.messages, &chat_template, request.tools.as_deref());
    let stops: Vec<String> = chat_template
        .stop_patterns()
        .iter()
        .map(|s| s.to_string())
        .chain(request.stop.iter().flatten().cloned())
        .collect();
    let (vocab_size, max_seq_len) = (config.vocab_size, config.max_seq_len);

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

    // Tokenize and check the prompt before the response is committed, so an
    // invalid prompt is a 400 here exactly as on the non-streaming path,
    // not a 200 followed by an error event.
    // The encode is CPU work proportional to the prompt (up to the whole
    // context), so it runs off the async runtime's worker threads.
    let encoded = tokio::task::spawn_blocking({
        let tokenizer = tokenizer.clone();
        move || tokenizer.encode(&prompt, tokenizer.default_add_bos())
    })
    .await;
    let prompt_tokens = match encoded {
        Ok(Ok(t)) => t,
        Ok(Err(e)) => {
            tracing::debug!("prompt tokenization failed: {e}");
            let error = ErrorResponse::new(PROMPT_NOT_TOKENIZABLE, "invalid_request_error");
            return Err((StatusCode::BAD_REQUEST, Json(error)).into_response());
        }
        Err(e) => {
            tracing::error!("tokenization task failed: {e}");
            let error = ErrorResponse::new("tokenization failed", "server_error");
            return Err((StatusCode::INTERNAL_SERVER_ERROR, Json(error)).into_response());
        }
    };
    if prompt_tokens.is_empty() {
        let error = ErrorResponse::new(EMPTY_PROMPT, "invalid_request_error");
        return Err((StatusCode::BAD_REQUEST, Json(error)).into_response());
    }
    if let Some(msg) = prompt_overflow(prompt_tokens.len(), max_seq_len) {
        let error = ErrorResponse::new(msg, "invalid_request_error");
        return Err((StatusCode::BAD_REQUEST, Json(error)).into_response());
    }
    // Never decode past the context: the reply ends with "length" there.
    let max_tokens = max_tokens.min(max_seq_len - prompt_tokens.len());

    // Optional JSON grammar for tool calling (mirrors `generate_response`),
    // over the state's cached grammar vocabulary.
    let grammar: Option<GrammarSampler> = if has_tools {
        match cached_json_grammar_sampler(&tokenizer, vocab_size, &eog_ids).await {
            Ok(g) => Some(g),
            Err(e) => {
                // The panic text stays in the log; the client gets a fixed message.
                tracing::error!("grammar setup task failed: {e}");
                let error = ErrorResponse::new("grammar setup failed", "server_error");
                return Err((StatusCode::INTERNAL_SERVER_ERROR, Json(error)).into_response());
            }
        }
    } else {
        None
    };

    // Bounded channel applies backpressure: the worker's send waits when the
    // client is slow, so generation cannot outrun consumption, and gives up
    // (freeing the slot) on a client that stops reading entirely.
    let (tx, rx) = mpsc::channel::<StreamMsg>(32);
    // Set when the worker gives up on a send (a stalled or gone client), so
    // the stream reports a stream that ends early as abandoned, not a crash.
    let abandoned = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let worker_abandoned = Arc::clone(&abandoned);
    let dec_prompt_len = prompt_tokens.len();

    tokio::task::spawn_blocking(move || {
        // The inference slot lives here, with the work: it is released when
        // the generation ends, not when the SSE stream (the client) does.
        let _slot = (permit, guard);
        // Tool-call turns are not cut by stop sequences: their JSON is parsed
        // whole after generation.
        let stops: Vec<String> = if has_tools { Vec::new() } else { stops };
        // The shared decode step (forward, in-place grammar mask, sample, end
        // ids, render, grammar record); the sequence guard inside releases
        // the shards' sequence on every exit.
        let mut dec = ServerDecoder::new(
            model,
            backend,
            &tokenizer,
            prompt_tokens,
            Sampler::new(sampler_config, vocab_size),
            grammar,
            &stops,
            &eog_ids,
            Some(prefix_cache),
        );
        let prompt_len = dec_prompt_len;
        let gone = || tx.is_closed();
        // One text buffer for the whole reply (cleared each step).
        let mut out = String::new();

        // Full generated text, used to resolve tool calls post-generation.
        let mut full_text = String::new();
        let mut finish_reason = "length";
        // Set when generation fails mid-stream: the client gets the text
        // produced so far, then an error event instead of a normal finish.
        let mut failure: Option<(String, bool)> = None;

        // Every message goes out through this: false (and the abandoned flag
        // set for the stream) when the client is gone or stopped reading.
        let send = |msg: StreamMsg| send_or_abandon(&tx, msg, &worker_abandoned);
        // Send a content delta, returning false if the client has gone away.
        // Trimmed as the non-streaming reply is (`trim()`): leading
        // whitespace dropped, trailing whitespace held until more text
        // follows (and never sent at the end).
        let mut trim = crate::engine::ReplyTrim::default();
        let mut emit = |text: &str| -> bool {
            let out = trim.push(text);
            if out.is_empty() {
                return true;
            }
            send(StreamMsg::Delta(out))
        };

        for _ in 0..max_tokens {
            // A client that went away (the SSE stream dropped its receiver)
            // ends the step: checked every step inside `step`, since a tools
            // turn sends nothing until the end and would otherwise decode to
            // max_tokens unobserved.
            out.clear();
            let end = dec.step(&mut out, &gone);
            // Tool-call turns accumulate silently; the JSON is parsed and
            // surfaced as `tool_calls` in the final chunk (below) rather than
            // streamed as content deltas.
            if has_tools {
                full_text.push_str(&out);
            } else if !out.is_empty() && !emit(&out) {
                return; // client disconnected
            }
            match end {
                None => {}
                Some(StepEnd::Stop) => {
                    finish_reason = "stop";
                    break;
                }
                // The client went away: nobody reads the stream.
                Some(StepEnd::Cancelled) => return,
                Some(StepEnd::Fail { message, client }) => {
                    failure = Some((message, client));
                    break;
                }
            }
        }
        let completion_tokens = dec.completion_tokens;

        // Held-back text and a character the generation ended inside (as
        // U+FFFD) — at max_tokens, an end id, grammar completion or before an
        // error event alike (it is real output); nothing after a stop
        // sequence or an undecodable token (the renderer was aborted).
        if let Some(rest) = dec.finish() {
            if has_tools {
                full_text.push_str(&rest);
            } else if !emit(&rest) {
                return;
            }
        }
        if let Some(message) = failure {
            // The text produced so far is real output: a tools turn, which
            // streamed nothing yet, sends it as content (as its no-tool-call
            // finish does) before the error. A tool-call body is incomplete
            // by definition, so it is not resolved.
            if has_tools {
                let content = full_text.trim();
                if !content.is_empty() && !emit(content) {
                    return;
                }
            }
            send(StreamMsg::Error {
                message: message.0,
                client: message.1,
            });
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
                    if !content.is_empty() && !emit(&content) {
                        return;
                    }
                    (None, finish_reason.to_string())
                }
            }
        } else {
            (None, finish_reason.to_string())
        };

        send(StreamMsg::Final(StreamFinal {
            finish_reason: final_reason,
            tool_calls,
            prompt_tokens: prompt_len,
            completion_tokens,
        }));
    });

    let stream = build_sse_stream(
        request_id,
        model_name,
        created,
        include_usage,
        rx,
        abandoned,
    );
    Ok(Sse::new(stream).into_response())
}

/// A client that keeps its connection open but stops reading fills a
/// streaming worker's channel and would park the worker's blocking thread --
/// holding an inference slot -- for as long as the socket lives. A send that
/// stalls this long abandons the generation.
pub(crate) const SEND_STALL_TIMEOUT: Duration = Duration::from_secs(120);

/// A streaming worker's send: waits for channel room (waking as soon as the
/// consumer drains it, no polling) for at most [`SEND_STALL_TIMEOUT`].
/// Returns false when the receiver is gone or has stopped consuming, which is
/// the worker's cue to stop.
///
/// Called from the blocking pool (every streaming worker runs under
/// `spawn_blocking`), where blocking on the runtime handle is allowed; with
/// no runtime at all it falls back to an unbounded `blocking_send`.
pub(crate) fn send_bounded<T>(tx: &mpsc::Sender<T>, msg: T) -> bool {
    match tokio::runtime::Handle::try_current() {
        Ok(handle) => handle.block_on(send_with_stall_timeout(tx, msg)),
        Err(_) => tx.blocking_send(msg).is_ok(),
    }
}

/// The one stall policy for every stream send, async (the cluster
/// gateway awaits it; [`send_bounded`] blocks on it): wait for channel room
/// for at most [`SEND_STALL_TIMEOUT`]. False when the receiver is gone or
/// has stopped consuming.
pub(crate) async fn send_with_stall_timeout<T>(tx: &mpsc::Sender<T>, msg: T) -> bool {
    match tokio::time::timeout(SEND_STALL_TIMEOUT, tx.send(msg)).await {
        Ok(sent) => sent.is_ok(),
        Err(_) => {
            tracing::warn!("client stopped reading; abandoning generation");
            false
        }
    }
}

/// What a stream tells its client when the worker gave up on it (see
/// [`send_or_abandon`]): one text for every streaming surface.
pub(crate) const ABANDONED_STREAM: &str =
    "generation was abandoned because the client stopped reading";

/// [`send_bounded`], recording a failed send in `abandoned`: the stream that
/// later finds the channel closed without a final message then reports the
/// abandonment ([`ABANDONED_STREAM`]) rather than a worker failure.
pub(crate) fn send_or_abandon<T>(
    tx: &mpsc::Sender<T>,
    msg: T,
    abandoned: &std::sync::atomic::AtomicBool,
) -> bool {
    let sent = send_bounded(tx, msg);
    if !sent {
        abandoned.store(true, Ordering::Release);
    }
    sent
}

/// A 400 for sampling parameters the sampler cannot use, checked before
/// admission by the one shared rule set ([`crate::sampling::validate_sampling`]),
/// which the cluster gateway and worker apply to a routed request too.
fn invalid_sampling(
    temperature: f32,
    top_p: f32,
    frequency_penalty: f32,
    presence_penalty: f32,
) -> Option<Response> {
    let message =
        crate::sampling::validate_sampling(temperature, top_p, frequency_penalty, presence_penalty)
            .err()?;
    let error = ErrorResponse::new(message, "invalid_request_error");
    Some((StatusCode::BAD_REQUEST, Json(error)).into_response())
}

/// SSE emission phases.
enum SseStage {
    /// Leading `role: assistant` delta.
    Role,
    /// Content deltas and the terminal finish/usage chunk(s).
    Body,
    /// Emit the closing `[DONE]` sentinel.
    Sentinel,
    /// Stream exhausted; yield `None` (the worker, not the stream, holds the inference slot).
    Ended,
}

/// State threaded through the SSE `unfold`. It holds no inference slot: the
/// generation worker owns it, for exactly as long as the work runs.
struct SseState {
    stage: SseStage,
    rx: mpsc::Receiver<StreamMsg>,
    /// Set by the worker when it gave up on a send (see `send_bounded`).
    abandoned: Arc<std::sync::atomic::AtomicBool>,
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
fn build_sse_stream(
    id: String,
    model: String,
    created: u64,
    include_usage: bool,
    rx: mpsc::Receiver<StreamMsg>,
    abandoned: Arc<std::sync::atomic::AtomicBool>,
) -> impl Stream<Item = Result<Event, std::convert::Infallible>> {
    let init = SseState {
        stage: SseStage::Role,
        rx,
        abandoned,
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
                    Some(StreamMsg::Error { message, client }) => {
                        st.stage = SseStage::Sentinel;
                        let error_type = if client {
                            "invalid_request_error"
                        } else {
                            "server_error"
                        };
                        let body = stream_error_body(&message, error_type);
                        Some((Ok(Event::default().data(body)), st))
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
                        // Worker dropped the sender without a Final message:
                        // either it gave up on a send (a client that stopped
                        // reading past the stall timeout -- already logged)
                        // or it failed (a panic). Either way the reply is cut
                        // off, so say so rather than make it look complete.
                        st.stage = SseStage::Sentinel;
                        let message = if st.abandoned.load(std::sync::atomic::Ordering::Acquire) {
                            ABANDONED_STREAM
                        } else {
                            tracing::error!("streaming generation worker ended without finishing");
                            "generation ended unexpectedly"
                        };
                        let body = stream_error_body(message, "server_error");
                        Some((Ok(Event::default().data(body)), st))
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
    /// The declared knowledge bases, in declared order. Fixed at startup
    /// (declared ahead of time; a change is a config edit and a restart),
    /// so the map needs no lock.
    entries: indexmap::IndexMap<String, KbEntry>,
    /// The connection settings the one shared store is opened with.
    base: crate::rag::RagConfig,
    /// The one connection pool every knowledge base's store shares, opened
    /// on first use (a database down at startup is retried by the next
    /// request) and kept: no request pays for a new pool or connection.
    store: tokio::sync::OnceCell<crate::rag::RagStore>,
    /// Caps the index builds running at once, server-wide.
    index_builds: Arc<tokio::sync::Semaphore>,
    /// When opening the shared pool last failed: requests within
    /// [`CONNECT_BACKOFF`] of it fail at once instead of each waiting out
    /// its own connect timeout in turn behind the pool's init.
    connect_failed_at: std::sync::Mutex<Option<std::time::Instant>>,
    /// The one loaded embedding model every knowledge base embeds with.
    embedder: Arc<dyn crate::rag::TextEmbedder>,
    /// Caps the embedding jobs (query or ingest batches) running at once,
    /// server-wide: more wait, so a burst of RAG requests cannot take every
    /// core from chat inference.
    embed_permits: Arc<tokio::sync::Semaphore>,
}

/// How many embedding jobs run at once, server-wide (see
/// `RagState::embed_permits`): the one value the embedder's context pool is
/// sized from too.
#[cfg(feature = "rag")]
use crate::rag::MAX_EMBEDDING_JOBS;

/// How long a failed open of the shared pool answers requests at once.
#[cfg(feature = "rag")]
const CONNECT_BACKOFF: std::time::Duration = std::time::Duration::from_secs(5);
/// How often every opened knowledge base's indexes are checked again, so a
/// threshold crossed by another replica's (or the CLI's) ingest, or a
/// build that failed, is acted on here too.
#[cfg(feature = "rag")]
pub const INDEX_RECHECK: std::time::Duration = std::time::Duration::from_secs(600);

/// Index builds that may run at once, server-wide (each on a connection of
/// its own): enough to make progress, few enough not to load the database.
#[cfg(feature = "rag")]
const MAX_INDEX_BUILDS: usize = 2;
/// How often, and how long apart, a build waits on a table another session
/// is building before leaving it to that session (about ten minutes).
#[cfg(feature = "rag")]
const BUSY_RETRIES: u32 = 20;
#[cfg(feature = "rag")]
const BUSY_RETRY_PAUSE: std::time::Duration = std::time::Duration::from_secs(30);

/// One declared knowledge base: its config; its store on its own table,
/// built once from the shared pool with the table checked (a `OnceCell`:
/// concurrent first requests and the startup task wait for the one check,
/// and every later request takes the uncontended fast path); and whether
/// an index build is running for it (one at a time, in the background).
#[cfg(feature = "rag")]
struct KbEntry {
    config: Arc<crate::rag::KnowledgeBaseConfig>,
    store: tokio::sync::OnceCell<crate::rag::RagStore>,
    indexing: Arc<std::sync::atomic::AtomicBool>,
    /// Asks the running index build to look once more.
    rerun: Arc<std::sync::atomic::AtomicBool>,
}

#[cfg(feature = "rag")]
impl RagState {
    /// The knowledge bases `rag_config` declares (or the single
    /// [`crate::rag::DEFAULT_KNOWLEDGE_BASE`]), each registered under its id
    /// with its own table (`RagConfig::for_knowledge_base`): documents
    /// ingested into one are never seen by another. Every route resolves an
    /// id through [`Self::open`]; an undeclared id is a 404, never a
    /// fallback onto some shared table.
    ///
    /// Refused unless every id (the implicit `default` included) can name
    /// its own table, checked on the final settings -- after any
    /// environment override of the base table name -- so no two knowledge
    /// bases can ever resolve to one Postgres relation -- and unless
    /// `embedder`'s vectors are the tables' `embeddings.dimension` long.
    pub fn new(
        rag_config: crate::rag::RagConfig,
        embedder: Arc<dyn crate::rag::TextEmbedder>,
    ) -> Result<Self, crate::rag::RagError> {
        rag_config.validate_knowledge_bases()?;
        crate::rag::check_dimension(embedder.as_ref(), &rag_config)?;
        let entries = rag_config
            .knowledge_base_ids()
            .into_iter()
            .map(|id| {
                let storage = rag_config.for_knowledge_base(&id);
                let config = Arc::new(crate::rag::KnowledgeBaseConfig {
                    name: id.clone(),
                    retrieval: crate::rag::RetrievalConfig::for_store(&storage),
                    storage,
                    ..Default::default()
                });
                let entry = KbEntry {
                    config,
                    store: tokio::sync::OnceCell::new(),
                    indexing: Arc::new(std::sync::atomic::AtomicBool::new(false)),
                    rerun: Arc::new(std::sync::atomic::AtomicBool::new(false)),
                };
                (id, entry)
            })
            .collect();
        Ok(Self {
            entries,
            base: rag_config,
            store: tokio::sync::OnceCell::new(),
            index_builds: Arc::new(tokio::sync::Semaphore::new(MAX_INDEX_BUILDS)),
            connect_failed_at: std::sync::Mutex::new(None),
            embedder,
            embed_permits: Arc::new(tokio::sync::Semaphore::new(MAX_EMBEDDING_JOBS)),
        })
    }

    /// A knowledge base over an opened store (see [`Self::open`]), with the
    /// shared embedder attached.
    fn knowledge_base(
        &self,
        config: Arc<crate::rag::KnowledgeBaseConfig>,
        store: crate::rag::RagStore,
    ) -> crate::rag::KnowledgeBase {
        crate::rag::KnowledgeBase::with_store(config, store)
            .with_embedder(Arc::clone(&self.embedder))
            .with_embedding_limit(Arc::clone(&self.embed_permits))
    }

    /// The declared knowledge bases, in declared order.
    pub fn knowledge_bases(
        &self,
    ) -> impl Iterator<Item = (&String, &crate::rag::KnowledgeBaseConfig)> {
        self.entries.iter().map(|(id, entry)| (id, &*entry.config))
    }

    /// Whether `kb_id` is declared.
    pub fn is_declared(&self, kb_id: &str) -> bool {
        self.entries.contains_key(kb_id)
    }

    /// A retrieval request's settings for knowledge base `kb_id`, checked
    /// before any work -- no store, no embedding: the knowledge base's own
    /// search settings with the request's overrides (`vs_config`), refused
    /// as a 404 (undeclared id) or 400 (bad overrides or filter, an empty
    /// query, too many results, hybrid on a semantic store).
    // `Response` is axum's own (large) type and IS the error: the rendered
    // 404/400 the handler returns as is; boxing it would only add an
    // allocation on every refused request and an unbox at every caller.
    #[allow(clippy::result_large_err)]
    fn retrieval_request(
        &self,
        kb_id: &str,
        query: &str,
        vs_config: Option<&VectorSearchConfiguration>,
    ) -> Result<crate::rag::CheckedRetrieval, Response> {
        let entry = self
            .entries
            .get(kb_id)
            .ok_or_else(|| Self::not_found(kb_id))?;
        let storage = &entry.config.storage;
        let mut retrieval_config = crate::rag::RetrievalConfig::for_store(storage);
        if let Some(vs_config) = vs_config {
            apply_vector_search(&mut retrieval_config, vs_config)?;
        }
        crate::rag::validate_retrieval(storage, query, retrieval_config)
            .map_err(|e| rag_error_response(e, "retrieval failed", "retrieval_error"))
    }

    /// The 404 for an undeclared knowledge base.
    fn not_found(kb_id: &str) -> Response {
        let error = ErrorResponse::new(format!("knowledge base '{kb_id}' not found"), "not_found");
        (StatusCode::NOT_FOUND, Json(error)).into_response()
    }

    /// The shared store, connected on first use.
    async fn shared_store(&self) -> crate::rag::RagResult<crate::rag::RagStore> {
        self.store
            .get_or_try_init(|| async {
                let recent = self
                    .connect_failed_at
                    .lock()
                    .ok()
                    .and_then(|at| *at)
                    .is_some_and(|at| at.elapsed() < CONNECT_BACKOFF);
                if recent {
                    return Err(crate::rag::RagError::ConnectionFailed(
                        "the RAG database was unreachable moments ago; retrying shortly".into(),
                    ));
                }
                let opened = crate::rag::RagStore::connect(self.base.clone()).await;
                if opened.is_err()
                    && let Ok(mut at) = self.connect_failed_at.lock()
                {
                    *at = Some(std::time::Instant::now());
                }
                opened
            })
            .await
            .cloned()
    }

    /// Knowledge base `kb_id`'s config and its store (a cheap clone of one
    /// built once over the shared pool), its table checked -- created if
    /// missing, once per process -- so an empty declared knowledge base
    /// answers empty rather than failing; or the response to answer: 404
    /// for an undeclared id, 500 when the database cannot be reached.
    // `Response` is axum's own (large) type and IS the error here: the
    // rendered answer each handler returns as is; boxing it would only add
    // an allocation on the error path and an unbox at every caller.
    #[allow(clippy::result_large_err)]
    async fn open(
        &self,
        kb_id: &str,
    ) -> Result<(Arc<crate::rag::KnowledgeBaseConfig>, crate::rag::RagStore), Response> {
        let entry = self
            .entries
            .get(kb_id)
            .ok_or_else(|| Self::not_found(kb_id))?;
        let fault = |e: &crate::rag::RagError| {
            fault_response(
                "failed to open the knowledge base",
                "knowledge_base_error",
                e,
            )
        };
        let store = self.entry_store(entry).await.map_err(|e| fault(&e))?;
        Ok((Arc::clone(&entry.config), store))
    }

    /// `entry`'s store (built once from the shared pool), its table checked
    /// once in this process. A failed check leaves the cell empty, so the
    /// next request retries it.
    async fn entry_store(&self, entry: &KbEntry) -> crate::rag::RagResult<crate::rag::RagStore> {
        let mut opened_now = false;
        let store = entry
            .store
            .get_or_try_init(|| async {
                let store = self
                    .shared_store()
                    .await?
                    .for_table_config(entry.config.storage.clone());
                store.ensure_table().await?;
                opened_now = true;
                Ok::<_, crate::rag::RagError>(store)
            })
            .await?
            .clone();
        // Its indexes, in the background, once the table is first opened
        // (a table just created has none; one left half-built is repaired).
        if opened_now {
            self.after_ingest(&entry.config.name, &store);
        }
        Ok(store)
    }

    /// After an ingest that wrote rows, at startup, and once a table is
    /// first opened: build any index missing on a table the server created
    /// (an IVFFlat one once it has rows enough, or one whose build failed
    /// before) -- decided from the database, so it holds across restarts
    /// and replicas; an operator's own table is untouched. Always in the
    /// background (no request waits on a build; the build is concurrent and
    /// on a connection of its own, so inserts and the pool carry on), at
    /// most [`MAX_INDEX_BUILDS`] at once server-wide, one at a time per
    /// knowledge base: a call while one runs asks it to look once more, and
    /// a table another session is building is retried after a pause.
    fn after_ingest(&self, kb_id: &str, store: &crate::rag::RagStore) {
        use std::sync::atomic::Ordering;
        let Some(entry) = self.entries.get(kb_id) else {
            return;
        };
        entry.rerun.store(true, Ordering::Release);
        if entry.indexing.swap(true, Ordering::AcqRel) {
            return; // the running build will look again
        }
        /// Clears the busy flag however the task ends (a panic included),
        /// so a knowledge base never stops building indexes for good.
        struct Busy(Arc<std::sync::atomic::AtomicBool>);
        impl Drop for Busy {
            fn drop(&mut self) {
                self.0.store(false, std::sync::atomic::Ordering::Release);
            }
        }
        let indexing = Arc::clone(&entry.indexing);
        let rerun = Arc::clone(&entry.rerun);
        let builds = Arc::clone(&self.index_builds);
        let store = store.clone();
        let kb_id = kb_id.to_string();
        tokio::spawn(async move {
            loop {
                {
                    let _busy = Busy(Arc::clone(&indexing));
                    while rerun.swap(false, Ordering::AcqRel) {
                        let mut busy_tries = 0;
                        loop {
                            // A permit per attempt, never held across the
                            // pause below: a table another session builds
                            // must not keep other knowledge bases waiting.
                            let Ok(permit) = builds.acquire().await else {
                                return; // shutting down
                            };
                            let outcome = store.ensure_indexes().await;
                            drop(permit);
                            match outcome {
                                // Another session builds it now: look again
                                // once it may have finished (bounded).
                                Ok(crate::rag::IndexState::Busy) if busy_tries < BUSY_RETRIES => {
                                    busy_tries += 1;
                                    tokio::time::sleep(BUSY_RETRY_PAUSE).await;
                                }
                                Ok(_) => break,
                                Err(e) => {
                                    tracing::warn!(
                                        knowledge_base = %kb_id,
                                        "building the knowledge base's indexes failed \
                                         (retried after the next ingest): {e}"
                                    );
                                    break;
                                }
                            }
                        }
                    }
                }
                // The flag is clear: a request that arrived between the last
                // look and here (it saw the flag still set and left the work
                // to this task) is picked up rather than lost.
                if !rerun.load(Ordering::Acquire) || indexing.swap(true, Ordering::AcqRel) {
                    break;
                }
            }
        });
    }

    /// Every [`INDEX_RECHECK`], look again at each opened knowledge base's
    /// indexes (cheap when nothing is missing: catalog lookups on a pooled
    /// connection), so a replica that never ingests still builds an index
    /// once another replica or the CLI has filled the table.
    pub async fn watch_indexes(self: Arc<Self>) {
        let mut tick = tokio::time::interval(INDEX_RECHECK);
        tick.tick().await; // the first tick is immediate; startup covers it
        loop {
            tick.tick().await;
            for (id, entry) in &self.entries {
                if let Some(store) = entry.store.get() {
                    self.after_ingest(id, store);
                }
            }
        }
    }

    /// Check every declared knowledge base's table at startup (in the
    /// background). A database that cannot be reached is logged, not
    /// fatal: each request retries, and a table still missing is created by
    /// the first request that opens its knowledge base.
    pub async fn ensure_tables(&self) {
        for (id, entry) in &self.entries {
            match self.entry_store(entry).await {
                // Opening it also starts its index check (a build that
                // crashed mid-way, or a threshold crossed before a restart,
                // is repaired at startup).
                Ok(_) => {
                    tracing::info!(
                        knowledge_base = %id,
                        table = entry.config.storage.table_name(),
                        "RAG knowledge base ready"
                    );
                }
                Err(e) => {
                    tracing::warn!(knowledge_base = %id, "RAG knowledge base not ready yet: {e}");
                }
            }
        }
    }
}

#[cfg(feature = "rag")]
pub async fn retrieve(
    State(rag_state): State<Arc<RagState>>,
    Json(request): Json<RetrieveRequest>,
) -> Response {
    // The store's own search settings (its max_results, min_similarity and
    // search type) with the request's overrides, all checked before the
    // store is opened.
    let vs_config = request
        .retrieval_configuration
        .as_ref()
        .and_then(|config| config.vector_search_configuration.as_ref());
    let checked =
        match rag_state.retrieval_request(&request.knowledge_base_id, &request.query, vs_config) {
            Ok(config) => config,
            Err(refusal) => return refusal,
        };

    let kb = match rag_state.open(&request.knowledge_base_id).await {
        Ok((config, store)) => rag_state.knowledge_base(config, store),
        Err(response) => return response,
    };

    match kb.retrieve_checked(&request.query, checked).await {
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
        Err(e) => rag_error_response(e, "retrieval failed", "retrieval_error"),
    }
}

#[cfg(feature = "rag")]
pub async fn retrieve_and_generate(
    State((app_state, rag_state)): State<(Arc<AppState>, Arc<RagState>)>,
    Json(request): Json<RetrieveAndGenerateRequest>,
) -> Response {
    // The sampling values come from the request alone: checked first, so a
    // request refused for them never connects to the store or retrieves.
    // The request's text inference settings, or the one set of defaults
    // when any level of the configuration is absent.
    let (temperature, top_p, max_tokens) = request
        .retrieve_and_generate_configuration
        .knowledge_base_configuration
        .generation_configuration
        .as_ref()
        .and_then(|g| g.inference_config.as_ref())
        .and_then(|i| i.text_inference_config.as_ref())
        .map_or((0.7, 0.9, 256), |t| (t.temperature, t.top_p, t.max_tokens));
    if let Some(refusal) = invalid_sampling(temperature, top_p, 0.0, 0.0) {
        return refusal;
    }

    let kb_id = &request
        .retrieve_and_generate_configuration
        .knowledge_base_configuration
        .knowledge_base_id;

    // The knowledge base's search settings with the same overrides as
    // `/retrieve` (result count, search type, filter), all checked -- an
    // undeclared id a 404, a bad request a 400 -- before any work.
    let vs_config = request
        .retrieve_and_generate_configuration
        .knowledge_base_configuration
        .retrieval_configuration
        .as_ref()
        .and_then(|config| config.vector_search_configuration.as_ref());
    let mut checked = match rag_state.retrieval_request(kb_id, &request.input.text, vs_config) {
        Ok(config) => config,
        Err(refusal) => return refusal,
    };

    let kb = match rag_state.open(kb_id).await {
        Ok((config, store)) => rag_state.knowledge_base(config, store),
        Err(response) => return response,
    };

    if let Some(ref gen_config) = request
        .retrieve_and_generate_configuration
        .knowledge_base_configuration
        .generation_configuration
        && let Some(ref template) = gen_config.prompt_template
    {
        // Bedrock's placeholders are `$query$` / `$search_results$`; the
        // template's own braces are escaped (`{{`, `}}`) first, so text
        // that happens to read `{context}` or `{question}` -- or JSON --
        // stays as written.
        let converted = template
            .text_prompt_template
            .replace('{', "{{")
            .replace('}', "}}")
            .replace("$query$", "{query}")
            .replace("$search_results$", "{context}");
        checked = checked.with_prompt_template(converted);
    }

    // Retrieval (embedding the query, searching) runs under the embedding
    // limit, not an inference slot: chat requests are not held up while it
    // waits for an embedding permit.
    let rag_response = match kb
        .retrieve_and_generate_checked(&request.input.text, checked)
        .await
    {
        Ok(resp) => resp,
        Err(e) => return rag_error_response(e, "retrieval failed", "rag_error"),
    };

    // Admission for the generation, as on the chat paths. The slot travels
    // into the generation, which runs on the blocking pool: it is released
    // when the work ends, not when the client goes away.
    let slot = match acquire_inference_slot_owned(app_state.clone()).await {
        Ok(v) => v,
        Err(r) => return r,
    };

    let sampler_config = SamplerConfig {
        temperature,
        top_p,
        ..Default::default()
    };

    let generated_text = match generate_response(
        snapshot(&app_state).await,
        slot,
        &rag_response.output,
        max_tokens,
        sampler_config,
        None,
        false,
    )
    .await
    {
        Ok((text, _, _, _)) => text,
        // The same mapping as the chat paths: a refused prompt (one the
        // retrieved context pushed past the context window, an empty or
        // untokenizable one) is a 400, a server fault a fixed 500.
        Err(e) => return generation_error_response(e.as_ref()),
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
    use crate::rag::DataSource;

    // `open` creates the knowledge base's table if it is missing (a store
    // that was down at startup), once per process: an existing table gets
    // no DDL, so a role that may only read and write rows works.
    let request_kb_id = request.knowledge_base_id.clone();
    let (kb_config, store) = match rag_state.open(&request_kb_id).await {
        Ok(opened) => opened,
        Err(response) => return response,
    };
    let kb = rag_state.knowledge_base(kb_config, store.clone());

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
            // Per-document failures are reported with a fixed text; the
            // detail (store or embedding errors) is logged, never returned.
            Ok(result) => {
                total_docs += result.documents_processed;
                total_chunks += result.chunks_created;
                for (id, err) in result.failures {
                    tracing::warn!(document_id = %id, "ingesting a document failed: {err}");
                    failures.push(IngestFailure {
                        document_id: id,
                        error_message: "ingestion failed".to_string(),
                    });
                }
            }
            Err(e) => {
                tracing::warn!(document_id = %doc.document_id, "ingesting a document failed: {e}");
                failures.push(IngestFailure {
                    document_id: doc.document_id,
                    error_message: "ingestion failed".to_string(),
                });
            }
        }
    }
    // An IVFFlat index this server deferred on a table it created is built
    // once the table has rows.
    if total_chunks > 0 {
        rag_state.after_ingest(&request_kb_id, &store);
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
    let summaries: Vec<KnowledgeBaseSummary> = rag_state
        .knowledge_bases()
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
    let (kb_config, store) = match rag_state.open(&kb_id).await {
        Ok(opened) => opened,
        Err(response) => return response,
    };

    let kb = rag_state.knowledge_base(kb_config.clone(), store);
    match kb.stats().await {
        Ok(stats) => Json(GetKnowledgeBaseResponse {
            knowledge_base: KnowledgeBaseDetail {
                knowledge_base_id: kb_id,
                name: stats.name,
                description: kb_config.description.clone(),
                status: "ACTIVE".to_string(),
                storage_configuration: StorageConfigurationResponse {
                    storage_type: "PGVECTOR".to_string(),
                    vector_dimension: stats.embedding_dimension,
                },
                updated_at: current_timestamp(),
            },
        })
        .into_response(),
        Err(e) => fault_response(
            "failed to get knowledge base stats",
            "knowledge_base_error",
            &e,
        ),
    }
}

#[cfg(feature = "rag")]
pub async fn delete_knowledge_base(
    State(rag_state): State<Arc<RagState>>,
    Path(kb_id): Path<String>,
) -> Response {
    // Only a registered knowledge base is deleted (an unknown id is a 404,
    // never the shared store). Deleting clears its documents; it stays
    // registered -- it is the server's own store -- so a later ingest
    // repopulates it.
    let (kb_config, store) = match rag_state.open(&kb_id).await {
        Ok(opened) => opened,
        Err(response) => return response,
    };
    match rag_state.knowledge_base(kb_config, store).delete().await {
        Ok(_) => Json(serde_json::json!({
            "knowledgeBaseId": kb_id,
            "status": "DELETING"
        }))
        .into_response(),
        Err(e) => fault_response("failed to delete the knowledge base", "delete_error", &e),
    }
}

/// A request's `vectorSearchConfiguration` applied to the store's retrieval
/// defaults -- the one parser for `/retrieve` and `/retrieveAndGenerate`:
/// `numberOfResults` (omitted, the store's own), `overrideSearchType`
/// (`semantic`/`vector` or `hybrid`; anything else is a 400) and the
/// metadata filter. Whether the knowledge base supports the search asked
/// for is `crate::rag::validate_retrieval`'s to judge (see
/// [`RagState::retrieval_request`]).
#[cfg(feature = "rag")]
// `Response` is axum's own (large) type and IS the error: the rendered 400
// returned as is; boxing it would only add an allocation per refusal.
#[allow(clippy::result_large_err)]
fn apply_vector_search(
    retrieval_config: &mut crate::rag::RetrievalConfig,
    vs_config: &VectorSearchConfiguration,
) -> Result<(), Response> {
    if let Some(n) = vs_config.number_of_results {
        retrieval_config.max_results = n;
    }
    if let Some(ref st) = vs_config.override_search_type {
        retrieval_config.search_type = match st.to_ascii_lowercase().as_str() {
            "semantic" | "vector" => Some(crate::rag::SearchType::Semantic),
            "hybrid" => Some(crate::rag::SearchType::Hybrid),
            other => {
                let error = ErrorResponse::new(
                    format!("Unsupported overrideSearchType: {other}"),
                    "invalid_request_error",
                );
                return Err((StatusCode::BAD_REQUEST, Json(error)).into_response());
            }
        };
    }
    if let Some(ref filter) = vs_config.filter {
        match convert_filter(filter) {
            Ok(filter) => retrieval_config.filter = Some(filter),
            Err(message) => {
                let error = ErrorResponse::new(
                    format!("Invalid filter: {message}"),
                    "invalid_request_error",
                );
                return Err((StatusCode::BAD_REQUEST, Json(error)).into_response());
            }
        }
    }
    Ok(())
}

/// A retrieval error as an answer: a request the knowledge base cannot
/// serve (`RagError::Unsupported`, e.g. hybrid search on a semantic one) is
/// the client's 400; anything else a fixed-text 500.
#[cfg(feature = "rag")]
fn rag_error_response(
    e: crate::rag::RagError,
    message: &'static str,
    error_type: &'static str,
) -> Response {
    match e {
        crate::rag::RagError::Unsupported(reason) => {
            let error = ErrorResponse::new(reason, "invalid_request_error");
            (StatusCode::BAD_REQUEST, Json(error)).into_response()
        }
        e => fault_response(message, error_type, &e),
    }
}

#[cfg(feature = "rag")]
/// The most nodes (operators and `andAll` / `orAll` groups) one retrieval
/// filter may have, and how deep its groups may nest: each node is a SQL
/// predicate, so a request stays bounded.
#[cfg(feature = "rag")]
const MAX_FILTER_NODES: usize = 64;
#[cfg(feature = "rag")]
const MAX_FILTER_DEPTH: usize = 8;
/// The most values all of a filter's `in` / `notIn` lists may hold
/// together: each is a bind parameter (Postgres takes at most 65535).
#[cfg(feature = "rag")]
const MAX_FILTER_VALUES: usize = 1000;

/// A request's retrieval filter as a store filter. Each node must hold
/// exactly one operator, groups must be non-empty, a string operator needs
/// a string (a list operator an array, a comparison a number) and every key
/// must be a valid field name; anything else is an error, never dropped --
/// dropping a condition would widen what is returned.
#[cfg(feature = "rag")]
fn convert_filter(filter: &RetrievalFilter) -> Result<crate::rag::MetadataFilter, String> {
    let mut budget = FilterBudget::default();
    let converted = convert_filter_node(filter, 0, &mut budget)?;
    // The store's own SQL rendering validates what this does not model:
    // field names and comparison values. Its refusal is the client's 400
    // here, before any query runs.
    converted.to_sql(0).map_err(|e| match e {
        crate::rag::RagError::Unsupported(reason) => reason,
        other => other.to_string(),
    })?;
    Ok(converted)
}

/// What a filter has used of [`MAX_FILTER_NODES`] / [`MAX_FILTER_VALUES`].
#[cfg(feature = "rag")]
#[derive(Default)]
struct FilterBudget {
    nodes: usize,
    values: usize,
}

#[cfg(feature = "rag")]
fn convert_filter_node(
    filter: &RetrievalFilter,
    depth: usize,
    budget: &mut FilterBudget,
) -> Result<crate::rag::MetadataFilter, String> {
    use crate::rag::MetadataFilter;

    budget.nodes += 1;
    if budget.nodes > MAX_FILTER_NODES {
        return Err(format!(
            "filter has more than {MAX_FILTER_NODES} conditions"
        ));
    }
    if depth >= MAX_FILTER_DEPTH {
        return Err(format!(
            "filter nests deeper than {MAX_FILTER_DEPTH} levels"
        ));
    }
    let string = |cond: &FilterCondition, op: &str| -> Result<String, String> {
        cond.value
            .as_str()
            .map(str::to_string)
            .ok_or_else(|| format!("filter operator {op} needs a string value"))
    };
    let list = |cond: &FilterCondition,
                op: &str,
                budget: &mut FilterBudget|
     -> Result<Vec<serde_json::Value>, String> {
        let values = cond
            .value
            .as_array()
            .ok_or_else(|| format!("filter operator {op} needs an array value"))?;
        budget.values += values.len();
        if budget.values > MAX_FILTER_VALUES {
            return Err(format!(
                "filter lists hold more than {MAX_FILTER_VALUES} values"
            ));
        }
        Ok(values.clone())
    };
    let group = |filters: &[RetrievalFilter],
                 op: &str,
                 budget: &mut FilterBudget|
     -> Result<Vec<MetadataFilter>, String> {
        if filters.is_empty() {
            return Err(format!("filter operator {op} needs at least one condition"));
        }
        filters
            .iter()
            .map(|f| convert_filter_node(f, depth + 1, budget))
            .collect()
    };

    let mut converted = Vec::new();
    if let Some(ref fs) = filter.and_all {
        converted.push(MetadataFilter::and(group(fs, "andAll", budget)?));
    }
    if let Some(ref fs) = filter.or_all {
        converted.push(MetadataFilter::or(group(fs, "orAll", budget)?));
    }
    if let Some(ref c) = filter.equals {
        converted.push(MetadataFilter::eq(&c.key, c.value.clone()));
    }
    if let Some(ref c) = filter.not_equals {
        converted.push(MetadataFilter::ne(&c.key, c.value.clone()));
    }
    if let Some(ref c) = filter.greater_than {
        converted.push(MetadataFilter::gt(&c.key, c.value.clone()));
    }
    if let Some(ref c) = filter.greater_than_or_equals {
        converted.push(MetadataFilter::gte(&c.key, c.value.clone()));
    }
    if let Some(ref c) = filter.less_than {
        converted.push(MetadataFilter::lt(&c.key, c.value.clone()));
    }
    if let Some(ref c) = filter.less_than_or_equals {
        converted.push(MetadataFilter::lte(&c.key, c.value.clone()));
    }
    if let Some(ref c) = filter.in_list {
        converted.push(MetadataFilter::in_values(&c.key, list(c, "in", budget)?));
    }
    if let Some(ref c) = filter.not_in {
        converted.push(MetadataFilter::not_in(&c.key, list(c, "notIn", budget)?));
    }
    if let Some(ref c) = filter.list_contains {
        converted.push(MetadataFilter::in_array(&c.key, string(c, "listContains")?));
    }
    if let Some(ref c) = filter.string_contains {
        converted.push(MetadataFilter::contains(
            &c.key,
            string(c, "stringContains")?,
        ));
    }
    if let Some(ref c) = filter.starts_with {
        converted.push(MetadataFilter::starts_with(
            &c.key,
            string(c, "startsWith")?,
        ));
    }
    let Some(only) = converted.pop() else {
        return Err("filter condition has no operator".into());
    };
    if !converted.is_empty() {
        return Err("filter condition has more than one operator; combine with andAll".into());
    }
    Ok(only)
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

    /// `apply_vector_search` keeps the store's defaults for omitted fields,
    /// maps the override names, and rejects an unknown override with a 400.
    #[cfg(feature = "rag")]
    #[test]
    fn apply_vector_search_overrides_only_what_is_given() {
        let vs = |json: &str| -> VectorSearchConfiguration {
            serde_json::from_str(json).expect("valid vector search config")
        };
        let mut config = crate::rag::RetrievalConfig {
            max_results: 7,
            ..Default::default()
        };
        assert!(apply_vector_search(&mut config, &vs("{}")).is_ok());
        assert_eq!(config.max_results, 7);
        assert_eq!(config.search_type, None);

        assert!(
            apply_vector_search(
                &mut config,
                &vs(r#"{"numberOfResults": 3, "overrideSearchType": "HYBRID"}"#)
            )
            .is_ok()
        );
        assert_eq!(config.max_results, 3);
        assert_eq!(config.search_type, Some(crate::rag::SearchType::Hybrid));

        assert!(
            apply_vector_search(&mut config, &vs(r#"{"overrideSearchType": "vector"}"#)).is_ok()
        );
        assert_eq!(config.search_type, Some(crate::rag::SearchType::Semantic));

        let Err(response) =
            apply_vector_search(&mut config, &vs(r#"{"overrideSearchType": "fuzzy"}"#))
        else {
            panic!("an unknown override must be rejected");
        };
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    }

    /// A filter converts only when every node holds exactly one known
    /// operator: nothing is ever dropped (which would widen the results).
    #[cfg(feature = "rag")]
    #[test]
    fn convert_filter_refuses_what_it_cannot_express() {
        let filter = |json: &str| -> Result<RetrievalFilter, serde_json::Error> {
            serde_json::from_str(json)
        };
        let ok = filter(
            r#"{"andAll": [{"equals": {"key": "tenant", "value": "a"}},
                           {"in": {"key": "tag", "value": ["x", "y"]}},
                           {"greaterThanOrEquals": {"key": "v", "value": 2}}]}"#,
        )
        .expect("valid filter");
        assert!(convert_filter(&ok).is_ok());

        // An unknown operator is a parse error, not a dropped condition.
        assert!(filter(r#"{"fuzzy": {"key": "k", "value": "v"}}"#).is_err());

        for bad in [
            r#"{}"#,
            r#"{"andAll": []}"#,
            r#"{"equals": {"key": "a", "value": 1}, "notEquals": {"key": "b", "value": 2}}"#,
            r#"{"stringContains": {"key": "a", "value": 3}}"#,
            r#"{"in": {"key": "a", "value": "x"}}"#,
            r#"{"greaterThan": {"key": "year", "value": "abc"}}"#,
            r#"{"equals": {"key": "bad\u0000key", "value": "a"}}"#,
        ] {
            let parsed = filter(bad).expect("parses");
            assert!(convert_filter(&parsed).is_err(), "{bad} must be refused");
        }

        let mut deep = String::from(r#"{"equals": {"key": "a", "value": 1}}"#);
        for _ in 0..MAX_FILTER_DEPTH {
            deep = format!(r#"{{"andAll": [{deep}]}}"#);
        }
        let parsed = filter(&deep).expect("parses");
        assert!(convert_filter(&parsed).is_err(), "too deep must be refused");

        let values: Vec<String> = (0..=MAX_FILTER_VALUES)
            .map(|i| format!("\"v{i}\""))
            .collect();
        let parsed = filter(&format!(
            r#"{{"in": {{"key": "tag", "value": [{}]}}}}"#,
            values.join(",")
        ))
        .expect("parses");
        assert!(
            convert_filter(&parsed).is_err(),
            "too many list values must be refused"
        );
    }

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
        use crate::sampling::grammar::{Grammar, JsonGrammar, NESTED_TOOL_CALL_TOKENS};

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
    fn prompt_overflow_refuses_a_prompt_with_no_room_to_generate() {
        assert!(prompt_overflow(10, 16).is_none());
        assert!(
            prompt_overflow(15, 16).is_none(),
            "one token of room is enough"
        );
        assert!(prompt_overflow(16, 16).is_some());
        assert!(prompt_overflow(40, 16).unwrap().contains("40 tokens"));
    }

    #[test]
    fn stream_error_body_is_an_openai_error_envelope() {
        let v: serde_json::Value = serde_json::from_str(&stream_error_body(
            "grammar dead end",
            "invalid_request_error",
        ))
        .unwrap();
        assert_eq!(v["error"]["message"], "grammar dead end");
        assert_eq!(v["error"]["type"], "invalid_request_error");
        assert!(v.get("choices").is_none(), "not a completion chunk");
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
    /// The prefix cache must be invisible except for speed: a resumed
    /// request generates exactly what a fresh context would, however its
    /// prompt relates to the cached one.
    mod prefix_cache {
        use super::*;
        use crate::model::{Architecture, InferenceContext, Model, ModelConfig, ModelResult};
        use crate::sampling::{Sampler, SamplerConfig};
        use crate::tokenizer::{TokenType, Tokenizer};
        use crate::tensor::Tensor;
        use std::sync::atomic::{AtomicUsize, Ordering};

        const VOCAB: usize = 12;
        const KL: usize = 4;

        /// Keeps each token in its KV cache (as a real model keeps its keys)
        /// and returns logits that hash, in order, every token the cache
        /// holds up to the current position. A context rewound or resumed
        /// wrongly, or stale cells left past a rewind, change the output.
        struct HistoryModel {
            config: ModelConfig,
            forwarded: Arc<AtomicUsize>,
        }

        impl Model for HistoryModel {
            fn forward(&self, tokens: &[u32], ctx: &mut InferenceContext) -> ModelResult<Tensor> {
                {
                    let k = ctx.kv_cache.k_cache[0].as_f32_mut().unwrap();
                    for (i, &t) in tokens.iter().enumerate() {
                        k[(ctx.position + i) * KL] = t as f32;
                    }
                }
                ctx.position += tokens.len();
                ctx.kv_cache.seq_len = ctx.position;
                self.forwarded.fetch_add(tokens.len(), Ordering::SeqCst);
                let k = ctx.kv_cache.k_cache[0].as_f32().unwrap();
                let h = (0..ctx.position).fold(7u64, |h, p| {
                    h.wrapping_mul(31).wrapping_add(k[p * KL] as u64 + 1)
                });
                let mut logits = vec![0.0f32; VOCAB];
                logits[3 + (h % (VOCAB as u64 - 3)) as usize] = 1.0;
                Ok(Tensor::from_f32(&logits, vec![VOCAB]).unwrap())
            }
            fn config(&self) -> &ModelConfig {
                &self.config
            }
            fn architecture(&self) -> Architecture {
                Architecture::Llama
            }
            fn supports_speculative_rollback(&self) -> bool {
                true
            }
        }

        fn history_model() -> (Arc<dyn Model>, Arc<AtomicUsize>) {
            let forwarded = Arc::new(AtomicUsize::new(0));
            let model = HistoryModel {
                config: ModelConfig {
                    vocab_size: VOCAB,
                    hidden_size: KL,
                    num_layers: 1,
                    num_heads: 1,
                    num_kv_heads: 1,
                    head_dim: KL,
                    key_length: KL,
                    value_length: KL,
                    max_seq_len: 64,
                    ..Default::default()
                },
                forwarded: Arc::clone(&forwarded),
            };
            (Arc::new(model), forwarded)
        }

        /// Greedy-generate `n` tokens for `prompt` through `ServerDecoder`.
        fn generate(
            model: &Arc<dyn Model>,
            cache: Option<&Arc<PrefixCache>>,
            prompt: &[u32],
            n: usize,
        ) -> Vec<u32> {
            let vocab: Vec<String> = ["<s>", "</s>", "<pad>"]
                .into_iter()
                .map(String::from)
                .chain((3..VOCAB).map(|i| format!("t{i}")))
                .collect();
            let vocab_refs: Vec<&str> = vocab.iter().map(String::as_str).collect();
            let tokenizer = Tokenizer::for_test(&vocab_refs, vec![TokenType::Normal; VOCAB]);
            let backend: Arc<dyn Backend> = Arc::new(crate::backend::cpu::CpuBackend::new());
            let mut dec = ServerDecoder::new(
                Arc::clone(model),
                backend,
                &tokenizer,
                prompt.to_vec(),
                Sampler::new(SamplerConfig::greedy(), VOCAB),
                None,
                &[],
                &[],
                cache.cloned(),
            );
            let mut out = String::new();
            let mut sampled = Vec::new();
            for _ in 0..n {
                if dec.step(&mut out, &|| false).is_some() {
                    break;
                }
                sampled.extend(dec.sampled);
            }
            sampled
        }

        /// What a context that never saw a cache generates.
        fn fresh(prompt: &[u32], n: usize) -> (Vec<u32>, usize) {
            let (model, forwarded) = history_model();
            let out = generate(&model, None, prompt, n);
            (out, forwarded.load(Ordering::SeqCst))
        }

        #[test]
        fn a_follow_up_turn_resumes_and_generates_what_a_fresh_context_does() {
            let (model, forwarded) = history_model();
            let cache = Arc::new(PrefixCache::default());
            let turn1: Vec<u32> = vec![3, 4, 5, 6, 7, 8];
            let reply = generate(&model, Some(&cache), &turn1, 5);
            assert_eq!(reply, fresh(&turn1, 5).0);

            // The agent pattern: the next prompt is the whole previous turn,
            // its reply, and a new tool result.
            let turn2: Vec<u32> = turn1
                .iter()
                .chain(&reply)
                .chain(&[9, 10, 11])
                .copied()
                .collect();
            let before = forwarded.load(Ordering::SeqCst);
            let resumed = generate(&model, Some(&cache), &turn2, 5);
            let resumed_cost = forwarded.load(Ordering::SeqCst) - before;

            let (want, fresh_cost) = fresh(&turn2, 5);
            assert_eq!(resumed, want, "resuming changed the output");
            assert!(
                resumed_cost + turn1.len() <= fresh_cost,
                "the shared prefix was forwarded again ({resumed_cost} vs fresh {fresh_cost})"
            );
        }

        #[test]
        fn a_prompt_that_diverges_early_overwrites_the_stale_cells() {
            let (model, _) = history_model();
            let cache = Arc::new(PrefixCache::default());
            let first: Vec<u32> = vec![3, 4, 5, 6, 7, 8, 9, 10];
            generate(&model, Some(&cache), &first, 6);
            let diverging: Vec<u32> = vec![3, 4, 11, 10, 9];
            assert_eq!(
                generate(&model, Some(&cache), &diverging, 6),
                fresh(&diverging, 6).0
            );
        }

        #[test]
        fn repeating_a_prompt_still_forwards_its_last_token() {
            let (model, _) = history_model();
            let cache = Arc::new(PrefixCache::default());
            let prompt: Vec<u32> = vec![5, 6, 7, 8];
            let a = generate(&model, Some(&cache), &prompt, 4);
            let b = generate(&model, Some(&cache), &prompt, 4);
            assert_eq!(a, b);
            assert_eq!(b, fresh(&prompt, 4).0);
        }

        #[test]
        fn another_model_never_gets_the_cached_context() {
            let (model, _) = history_model();
            let (other, _) = history_model();
            let cache = Arc::new(PrefixCache::default());
            let prompt: Vec<u32> = vec![3, 4, 5, 6];
            generate(&model, Some(&cache), &prompt, 3);
            assert!(cache.take(&other, &prompt).is_none());
            // ...and the mismatch emptied the slot rather than keeping it.
            assert!(cache.take(&model, &prompt).is_none());
        }
    }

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
        build_state_with_ctx(eos_id, dominant, 0)
    }

    /// [`build_state`] for a server started with `--max-context-len
    /// max_context_len` (0 = the model's own).
    fn build_state_with_ctx(
        eos_id: u32,
        dominant: Option<(usize, f32)>,
        max_context_len: usize,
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
            max_context_len,
            reload_lock: Arc::new(tokio::sync::Mutex::new(())),
            distributed_cluster: None,
            inference_semaphore: Arc::new(Semaphore::new(1)),
            request_queue: RequestQueue::new(8, 1),
            renderer: RwLock::new(chat_setup.renderer),
            tool_format: RwLock::new(chat_setup.tool_format),
            eog_ids: RwLock::new(chat_setup.eog_ids),
            add_bos: RwLock::new(chat_setup.add_bos),
            prefix_cache: Default::default(),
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

    /// Sampling values the sampler cannot use are a 400 before admission
    /// on the direct paths, as the cluster worker refuses them when routed.
    #[tokio::test]
    async fn invalid_sampling_values_are_refused_before_admission() {
        let (state, _dir) = build_state(2, None);
        for (path, body) in [
            (
                "/v1/chat/completions",
                serde_json::json!({"messages": [{"role": "user", "content": "hi"}], "temperature": -0.5}),
            ),
            (
                "/v1/chat/completions",
                serde_json::json!({"messages": [{"role": "user", "content": "hi"}], "top_p": 0.0}),
            ),
            (
                "/v1/completions",
                serde_json::json!({"prompt": "hi", "top_p": 5.0}),
            ),
        ] {
            let resp = openai_router(Arc::clone(&state))
                .oneshot(post_json(path, body.clone()))
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "{path} {body}");
        }
        assert_eq!(state.request_queue.queued_count(), 0);
    }

    /// An embedder of `dim`-long constant vectors, for registry tests.
    #[cfg(feature = "rag")]
    fn test_embedder(dim: usize) -> Arc<dyn crate::rag::TextEmbedder> {
        struct Constant(usize);
        impl crate::rag::TextEmbedder for Constant {
            fn embed(&self, _text: &str) -> crate::rag::RagResult<Vec<f32>> {
                Ok(vec![0.5; self.0])
            }
            fn dimension(&self) -> usize {
                self.0
            }
        }
        Arc::new(Constant(dim))
    }

    /// Each declared knowledge base is registered with its own table; an
    /// undeclared id is a 404; with none declared there is one, `default`.
    #[cfg(feature = "rag")]
    #[tokio::test]
    async fn rag_state_isolates_each_declared_knowledge_base() {
        let config = crate::rag::RagConfig {
            knowledge_bases: vec!["hr".to_string(), "public".to_string()],
            ..Default::default()
        };
        let rag = RagState::new(config, test_embedder(384)).unwrap();
        let tables: Vec<(&str, &str)> = rag
            .knowledge_bases()
            .map(|(id, kb)| (id.as_str(), kb.storage.table_name()))
            .collect();
        assert_eq!(
            tables,
            [("hr", "embeddings_hr"), ("public", "embeddings_public")],
            "each with its own table, in declared order"
        );
        assert!(!rag.is_declared("typo"));
        let Err(missing) = rag.open("typo").await else {
            panic!("an undeclared id must be refused");
        };
        assert_eq!(missing.status(), StatusCode::NOT_FOUND);
        let bad = crate::rag::RagConfig {
            knowledge_bases: vec!["Bad-Id".to_string()],
            ..Default::default()
        };
        assert!(
            RagState::new(bad, test_embedder(384)).is_err(),
            "an invalid declaration is refused"
        );

        let single = RagState::new(crate::rag::RagConfig::default(), test_embedder(384)).unwrap();
        let only: Vec<&str> = single
            .knowledge_bases()
            .map(|(_, kb)| kb.storage.table_name())
            .collect();
        assert_eq!(only, ["embeddings_default"]);
    }

    /// Against a real store (when `RAG_TEST_DATABASE_URL` or
    /// `TEST_DATABASE_URL` names one; skipped
    /// otherwise): startup creates each declared knowledge base's table
    /// through the one shared pool, and a document in one is never counted
    /// in another.
    #[cfg(feature = "rag")]
    #[tokio::test]
    async fn rag_state_against_a_store_keeps_knowledge_bases_apart() {
        let Ok(url) =
            std::env::var("RAG_TEST_DATABASE_URL").or_else(|_| std::env::var("TEST_DATABASE_URL"))
        else {
            return;
        };
        let mut config = crate::rag::RagConfig::new(url);
        config.knowledge_bases = vec!["st_hr".to_string(), "st_public".to_string()];
        config.embeddings.dimension = 4;
        let rag = RagState::new(config, test_embedder(4)).unwrap();
        let (_, hr) = rag.open("st_hr").await.unwrap();
        let (_, public) = rag.open("st_public").await.unwrap();
        let _ = hr.clear().await;
        let _ = public.clear().await;
        rag.ensure_tables().await;
        hr.insert(crate::rag::NewDocument {
            content: "salary bands".to_string(),
            embedding: vec![0.5; 4],
            metadata: None,
        })
        .await
        .unwrap();
        assert_eq!(hr.count().await.unwrap(), 1);
        assert_eq!(public.count().await.unwrap(), 0, "kept apart");
        assert!(rag.open("undeclared").await.is_err());
        hr.clear().await.unwrap();
    }

    /// An empty batch is refused with a 400 before admission.
    #[tokio::test]
    async fn embeddings_refuses_an_empty_batch() {
        let (state, _dir) = build_state(2, None);
        let app = openai_router(Arc::clone(&state));
        let resp = app
            .oneshot(post_json(
                "/v1/embeddings",
                serde_json::json!({ "input": [] }),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        assert_eq!(state.request_queue.queued_count(), 0);
    }

    /// A hot-swap loads through the startup loader: the server's
    /// `--max-context-len` clamps the swapped-in model as it did the first,
    /// and a failed load answers with a fixed message.
    #[tokio::test]
    async fn hot_swap_applies_the_context_clamp_and_hides_load_errors() {
        let (state, dir) = build_state_with_ctx(2, None, 8);
        let path = state.model_path.read().await.clone();
        let (_, ctx) = reload_model_from_path(&state, &path).await.unwrap();
        assert_eq!(ctx, 8);
        assert_eq!(state.config.read().await.max_seq_len, 8);

        let app = Router::new()
            .route("/v1/models/load", post(load_model))
            .with_state(Arc::clone(&state));
        let missing = dir.path().join("missing.gguf");
        let resp = app
            .oneshot(post_json(
                "/v1/models/load",
                serde_json::json!({ "model_path": missing.to_string_lossy() }),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let body: serde_json::Value = serde_json::from_str(&body_string(resp).await).unwrap();
        assert_eq!(body["error"]["message"], "model load failed");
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
}
