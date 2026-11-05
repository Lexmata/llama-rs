//! Anthropic Messages API: `POST /v1/messages` and
//! `POST /v1/messages/count_tokens`.
//!
//! Exists so Claude Code can be pointed at this server with
//! `ANTHROPIC_BASE_URL`. The request is converted to HuggingFace-shaped
//! messages, rendered through the model's own chat template
//! ([`crate::chat::PromptRenderer`]), generated, and the output is run through
//! [`crate::chat::ToolCallParser`] so native `<tool_call>` markup and `<think>`
//! blocks come back as `tool_use` / `thinking` content blocks.
//!
//! Prompt caching is not implemented: `cache_control` is accepted and the
//! usage block reports zero cache tokens. Images, documents and Anthropic
//! server tools are rejected with `invalid_request_error`.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::extract::State;
use axum::extract::rejection::JsonRejection;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use futures::stream::{self, Stream};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::mpsc;

use crate::chat::{
    ParserEvent, PromptRenderer, RenderError, RenderOptions, SpecialTokenText, ToolCallParser,
    legacy,
};
use crate::engine::ChatTemplate;
use crate::sampling::{Sampler, SamplerConfig};

use super::handlers::{AppState, SlotError, acquire_inference_slot_typed, send_bounded};

// =============================================================================
// Wire types
// =============================================================================

/// `POST /v1/messages` body. Unknown fields (`metadata`, `betas`,
/// `service_tier`, `cache_control`, …) are accepted and ignored.
#[derive(Debug, Deserialize)]
pub struct MessagesRequest {
    #[serde(default)]
    pub model: String,
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub messages: Vec<InMessage>,
    #[serde(default)]
    pub system: Option<TextOrBlocks>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub stop_sequences: Option<Vec<String>>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub thinking: Option<Value>,
    #[serde(default)]
    pub output_config: Option<Value>,
}

#[derive(Debug, Deserialize)]
pub struct InMessage {
    pub role: String,
    pub content: TextOrBlocks,
}

/// Anthropic lets `system` and message `content` be a plain string or an
/// array of typed blocks.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum TextOrBlocks {
    Text(String),
    Blocks(Vec<Value>),
}

// =============================================================================
// Errors
// =============================================================================

fn api_error(status: StatusCode, kind: &str, message: impl Into<String>) -> Response {
    let body = json!({
        "type": "error",
        "error": { "type": kind, "message": message.into() }
    });
    (status, Json(body)).into_response()
}

fn invalid(message: impl Into<String>) -> Response {
    api_error(StatusCode::BAD_REQUEST, "invalid_request_error", message)
}

// =============================================================================
// Request -> HF-shaped conversation
// =============================================================================

/// The request after validation, in the shape chat templates consume.
#[derive(Debug)]
struct Prepared {
    messages: Vec<Value>,
    tools: Vec<Value>,
    /// tool name -> `input_schema`
    schemas: HashMap<String, Value>,
}

/// Placeholder text for a media block the model cannot see. The turn still
/// renders (the transcript stays usable, which matters because Claude Code
/// replays it on every request) and the model is told what it is missing.
fn media_placeholder(kind: &str) -> String {
    format!("[{kind} omitted: this server's model has no {kind} input]")
}

/// Text of one content block: `text` verbatim, `image`/`document` degraded to
/// a placeholder. Anything else is an error naming `ctx`.
fn block_text(b: &Value, ctx: &str, index: usize) -> Result<String, String> {
    match b.get("type").and_then(Value::as_str) {
        Some("text") => Ok(b
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string()),
        Some(kind @ ("image" | "document")) => Ok(media_placeholder(kind)),
        other => Err(format!(
            "{ctx}[{index}]: unsupported block type {:?}",
            other.unwrap_or("<missing>")
        )),
    }
}

/// Concatenate the text of `blocks` with `sep` (see [`block_text`]).
fn text_blocks(blocks: &[Value], sep: &str, ctx: &str) -> Result<String, String> {
    let mut parts = Vec::with_capacity(blocks.len());
    for (i, b) in blocks.iter().enumerate() {
        parts.push(block_text(b, ctx, i)?);
    }
    Ok(parts.join(sep))
}

/// `system` (top-level or mid-conversation): string, or text blocks joined
/// by a blank line.
fn system_text(content: &TextOrBlocks, ctx: &str) -> Result<String, String> {
    match content {
        TextOrBlocks::Text(t) => Ok(t.clone()),
        TextOrBlocks::Blocks(blocks) => text_blocks(blocks, "\n\n", ctx),
    }
}

fn prepare(req: &MessagesRequest) -> Result<Prepared, String> {
    let mut messages = Vec::new();

    if let Some(system) = &req.system {
        let text = system_text(system, "system")?;
        if !text.is_empty() {
            messages.push(json!({"role": "system", "content": text}));
        }
    }

    for (mi, m) in req.messages.iter().enumerate() {
        let ctx = format!("messages[{mi}].content");
        match m.role.as_str() {
            "user" => match &m.content {
                TextOrBlocks::Text(t) => messages.push(json!({"role": "user", "content": t})),
                TextOrBlocks::Blocks(blocks) => {
                    // Emit in the client's order: text runs and tool results
                    // interleave exactly as sent.
                    let before_len = messages.len();
                    let mut text = String::new();
                    for (bi, b) in blocks.iter().enumerate() {
                        match b.get("type").and_then(Value::as_str) {
                            Some("tool_result") => {
                                if !text.is_empty() {
                                    messages.push(json!({"role": "user", "content": std::mem::take(&mut text)}));
                                }
                                let id = b.get("tool_use_id").and_then(Value::as_str).unwrap_or("");
                                let mut content = match b.get("content") {
                                    None | Some(Value::Null) => String::new(),
                                    Some(Value::String(s)) => s.clone(),
                                    Some(Value::Array(inner)) => {
                                        text_blocks(inner, "\n", &format!("{ctx}[{bi}].content"))?
                                    }
                                    Some(other) => other.to_string(),
                                };
                                if b.get("is_error").and_then(Value::as_bool) == Some(true) {
                                    content = format!("[error] {content}");
                                }
                                messages.push(json!({
                                    "role": "tool",
                                    "tool_call_id": id,
                                    "content": content,
                                }));
                            }
                            _ => {
                                let piece = block_text(b, &ctx, bi)?;
                                if !text.is_empty() {
                                    text.push('\n');
                                }
                                text.push_str(&piece);
                            }
                        }
                    }
                    // An empty block list still means "the user spoke": drop
                    // the turn and the transcript reads as two assistant turns
                    // in a row, which no template renders sensibly.
                    let pushed_any = messages.len() > before_len;
                    if !text.is_empty() || !pushed_any {
                        messages.push(json!({"role": "user", "content": text}));
                    }
                }
            },
            "assistant" => {
                let (text, reasoning, tool_calls) = match &m.content {
                    TextOrBlocks::Text(t) => (t.clone(), String::new(), Vec::new()),
                    TextOrBlocks::Blocks(blocks) => {
                        let mut text = String::new();
                        let mut reasoning = String::new();
                        let mut calls = Vec::new();
                        for (bi, b) in blocks.iter().enumerate() {
                            match b.get("type").and_then(Value::as_str) {
                                Some("tool_use") => calls.push(json!({
                                    "id": b.get("id").cloned().unwrap_or(Value::Null),
                                    "type": "function",
                                    "function": {
                                        "name": b.get("name").cloned().unwrap_or(Value::Null),
                                        "arguments": b.get("input").cloned().unwrap_or_else(|| json!({})),
                                    }
                                })),
                                // Chat templates (GLM, Qwen3) keep the reasoning of
                                // assistant turns after the last user message, so a
                                // multi-step tool loop does not lose its own train of
                                // thought; they read it from `reasoning_content`.
                                Some("thinking") => {
                                    reasoning.push_str(b.get("thinking").and_then(Value::as_str).unwrap_or(""));
                                }
                                Some("redacted_thinking") => {}
                                _ => {
                                    let piece = block_text(b, &ctx, bi)?;
                                    if !text.is_empty() {
                                        text.push('\n');
                                    }
                                    text.push_str(&piece);
                                }
                            }
                        }
                        (text, reasoning, calls)
                    }
                };
                let mut msg = json!({"role": "assistant", "content": text});
                if !reasoning.is_empty() {
                    msg["reasoning_content"] = Value::String(reasoning);
                }
                if !tool_calls.is_empty() {
                    msg["tool_calls"] = Value::Array(tool_calls);
                }
                messages.push(msg);
            }
            // Mid-conversation operator instructions (Claude Code sends these).
            // Chat templates place a system turn wherever it appears; an
            // effort-only message has empty content and renders nothing.
            "system" => {
                let text = system_text(&m.content, &ctx)?;
                if !text.is_empty() {
                    messages.push(json!({"role": "system", "content": text}));
                }
            }
            other => return Err(format!("messages[{mi}]: unsupported role {other:?}")),
        }
    }

    let tool_choice = req
        .tool_choice
        .as_ref()
        .and_then(|tc| tc.get("type"))
        .and_then(Value::as_str);
    let tools_off = match tool_choice {
        None | Some("auto") => false,
        Some("none") => true,
        // No model family served here has a forced-call mechanism. Degrade to
        // auto the way Claude Code itself does when thinking is on, rather
        // than fail the whole request.
        Some(other) => {
            tracing::warn!("tool_choice {other:?} is not supported; treating as auto");
            false
        }
    };

    let mut tools = Vec::new();
    let mut schemas = HashMap::new();
    if !tools_off {
        for (i, t) in req.tools.iter().flatten().enumerate() {
            match t.get("type").and_then(Value::as_str) {
                None | Some("custom") => {}
                Some(other) => {
                    return Err(format!(
                        "tools[{i}]: tool type {other:?} is not supported; only custom tools with an input_schema are"
                    ));
                }
            }
            let name = t
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| format!("tools[{i}]: missing name"))?;
            let schema = t
                .get("input_schema")
                .cloned()
                .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
            let mut function = json!({"name": name});
            if let Some(d) = t.get("description") {
                function["description"] = d.clone();
            }
            function["parameters"] = schema.clone();
            tools.push(json!({"type": "function", "function": function}));
            schemas.insert(name.to_string(), schema);
        }
    }

    Ok(Prepared {
        messages,
        tools,
        schemas,
    })
}

// =============================================================================
// Prompt construction
// =============================================================================

/// True when the conversation ends on an assistant turn the model is meant to
/// continue (Anthropic's prefill contract).
fn is_prefill(req: &MessagesRequest) -> bool {
    req.messages.last().is_some_and(|m| m.role == "assistant")
}

fn render_options(req: &MessagesRequest, special: SpecialTokenText) -> RenderOptions {
    // Anthropic semantics: no `thinking` field means no thinking. Templates
    // that gate `<think>` on `enable_thinking` default it to on, so pass the
    // flag explicitly either way.
    let enable_thinking = req
        .thinking
        .as_ref()
        .and_then(|t| t.get("type"))
        .and_then(Value::as_str)
        .map(|t| t != "disabled")
        .unwrap_or(false);
    let reasoning_effort = req
        .output_config
        .as_ref()
        .and_then(|c| c.get("effort"))
        .and_then(Value::as_str)
        .map(String::from);
    let prefill = is_prefill(req);
    RenderOptions {
        // A prefill continues the final assistant turn instead of opening a
        // new one.
        add_generation_prompt: !prefill,
        continue_final_message: prefill,
        enable_thinking: Some(enable_thinking),
        reasoning_effort,
        special_tokens: special,
    }
}

/// Everything from `AppState` a request needs, read in one go so a concurrent
/// model hot-swap cannot hand us model A's token ids with model B's decoder.
struct Snapshot {
    model: Arc<dyn crate::Model>,
    backend: Arc<dyn crate::Backend>,
    tokenizer: Arc<crate::tokenizer::Tokenizer>,
    renderer: Option<Arc<PromptRenderer>>,
    template: ChatTemplate,
    tool_format: crate::chat::ToolFormat,
    eog_ids: Vec<u32>,
    add_bos: bool,
    special_tokens: SpecialTokenText,
    model_name: String,
    vocab_size: usize,
    max_seq_len: usize,
}

impl Snapshot {
    /// Built on the server's one consistent snapshot (every lock held
    /// together, in the hot-swap's order), so this path never mixes models
    /// either.
    async fn take(state: &AppState) -> Self {
        let snap = super::handlers::snapshot(state).await;
        Self {
            special_tokens: SpecialTokenText::from_tokenizer(&snap.tokenizer),
            vocab_size: snap.config.vocab_size,
            max_seq_len: snap.config.max_seq_len,
            tokenizer: snap.tokenizer,
            model: snap.model,
            backend: snap.backend,
            renderer: snap.renderer,
            template: snap.chat_template,
            tool_format: snap.tool_format,
            eog_ids: snap.eog_ids,
            add_bos: snap.add_bos,
            model_name: snap.model_name,
        }
    }
}

/// Rendered prompt, whether it ends inside a `<think>` block, and the stop
/// strings the parser must watch. With no Jinja template the legacy
/// hard-coded markers are used; tools are described in the system prompt
/// whenever the template will not lay them out itself.
fn render_prompt(
    renderer: Option<&PromptRenderer>,
    template: &ChatTemplate,
    mut prepared: Prepared,
    opts: &RenderOptions,
) -> Result<(String, bool, Vec<String>), RenderError> {
    let template_handles_tools = renderer.is_some_and(|r| r.supports_tools());
    if !prepared.tools.is_empty() && !template_handles_tools {
        legacy::inject_system_section(
            &mut prepared.messages,
            &legacy::tools_section(&prepared.tools),
        );
    }
    let (prompt, stops) = match renderer {
        Some(r) => (
            r.render(&prepared.messages, &prepared.tools, opts)?,
            Vec::new(),
        ),
        None => (
            legacy::render(template, &prepared.messages),
            // Role markers that are plain text for this template (e.g.
            // `User:`) never reach `eog_ids`; the parser has to stop on them.
            template
                .stop_patterns()
                .iter()
                .map(|s| s.to_string())
                .collect(),
        ),
    };
    let initial_thinking = prompt.trim_end().ends_with("<think>");
    Ok((prompt, initial_thinking, stops))
}

/// Tokenise, prepending BOS only when the model wants one and the template
/// did not already emit it.
fn tokenize_prompt(
    tokenizer: &crate::tokenizer::Tokenizer,
    prompt: &str,
    add_bos: bool,
) -> Result<Vec<u32>, crate::tokenizer::TokenizerError> {
    let bos = tokenizer
        .special_tokens
        .bos()
        .and_then(|id| tokenizer.get_token(id));
    let already = bos.is_some_and(|b| !b.is_empty() && prompt.starts_with(b));
    tokenizer.encode(prompt, add_bos && !already)
}

/// Render and tokenise off the async runtime: a Claude Code transcript is
/// hundreds of KB of JSON, and BPE over it is pure CPU for long enough to
/// stall every reactor thread if done inline.
// The `Err` is an already-rendered HTTP response; boxing it would only add an
// allocation on the 400 path (same reasoning as `acquire_inference_slot_owned`).
#[allow(clippy::result_large_err)]
async fn prompt_tokens(
    snap: &Snapshot,
    prepared: Prepared,
    req: &MessagesRequest,
) -> Result<(Vec<u32>, bool, Vec<String>), Response> {
    let renderer = snap.renderer.clone();
    let template = snap.template.clone();
    let tokenizer = snap.tokenizer.clone();
    let add_bos = snap.add_bos;
    let opts = render_options(req, snap.special_tokens.clone());
    let joined = tokio::task::spawn_blocking(move || {
        let (prompt, initial_thinking, stops) =
            render_prompt(renderer.as_deref(), &template, prepared, &opts)
                .map_err(|e| invalid(e.to_string()))?;
        // A prompt that cannot be tokenized is the client's (a 400, as on
        // the OpenAI paths); the detail stays in the log.
        let tokens = tokenize_prompt(&tokenizer, &prompt, add_bos).map_err(|e| {
            tracing::debug!("anthropic prompt tokenization failed: {e}");
            invalid(super::handlers::PROMPT_NOT_TOKENIZABLE.to_string())
        })?;
        Ok((tokens, initial_thinking, stops))
    })
    .await;
    match joined {
        Ok(r) => r,
        Err(e) => {
            tracing::error!("anthropic prompt task failed: {e}");
            Err(api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "api_error",
                "internal task failed",
            ))
        }
    }
}

static MSG_COUNTER: AtomicU64 = AtomicU64::new(0);

fn new_message_id() -> String {
    let ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let n = MSG_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("msg_{ms:x}{n:04x}")
}

// =============================================================================
// Handlers
// =============================================================================

#[allow(clippy::result_large_err)]
fn parse_body(
    body: Result<Json<MessagesRequest>, JsonRejection>,
) -> Result<MessagesRequest, Response> {
    body.map(|Json(r)| r).map_err(|e| invalid(e.body_text()))
}

/// `count_tokens` takes no inference slot, but a render plus BPE pass over a
/// whole transcript is not free either; bound how many run at once.
static COUNT_TOKENS_SLOTS: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(4);

/// `POST /v1/messages/count_tokens`
pub async fn count_tokens(
    State(state): State<Arc<AppState>>,
    body: Result<Json<MessagesRequest>, JsonRejection>,
) -> Response {
    let req = match parse_body(body) {
        Ok(r) => r,
        Err(r) => return r,
    };
    let prepared = match prepare(&req) {
        Ok(p) => p,
        Err(e) => return invalid(e),
    };
    let Ok(_permit) = COUNT_TOKENS_SLOTS.acquire().await else {
        return api_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "api_error",
            "server shutting down",
        );
    };
    let snap = Snapshot::take(&state).await;
    match prompt_tokens(&snap, prepared, &req).await {
        Ok((tokens, _, _)) => Json(json!({"input_tokens": tokens.len()})).into_response(),
        Err(r) => r,
    }
}

/// `POST /v1/messages`
pub async fn messages(
    State(state): State<Arc<AppState>>,
    body: Result<Json<MessagesRequest>, JsonRejection>,
) -> Response {
    let req = match parse_body(body) {
        Ok(r) => r,
        Err(r) => return r,
    };
    let Some(max_tokens) = req.max_tokens.filter(|n| *n > 0) else {
        return invalid("max_tokens: field required and must be greater than 0");
    };
    if req.messages.is_empty() {
        return invalid("messages: at least one message is required");
    }
    let mut prepared = match prepare(&req) {
        Ok(p) => p,
        Err(e) => return invalid(e),
    };
    let schemas = std::mem::take(&mut prepared.schemas);

    // Anthropic semantics: plain sampling at the requested temperature, no
    // repetition penalty. The engine's defaults (`repeat_penalty: 1.1`,
    // `top_k: 40`) are tuned for chat and wreck a coding agent's exact,
    // repetitive output (indentation, identifiers, JSON tool arguments).
    // Out-of-range values are rejected rather than clamped: silently sampling
    // from a mangled distribution looks like a bad model, not a bad request.
    // Checked before admission: they depend only on the request, so a
    // request that will be refused never takes a slot or a render pass.
    let temperature = req.temperature.unwrap_or(1.0);
    if !(0.0..=1.0).contains(&temperature) {
        return invalid(format!(
            "temperature: {temperature} is out of range; must be between 0 and 1"
        ));
    }
    let top_p = req.top_p.unwrap_or(1.0);
    if !(0.0..=1.0).contains(&top_p) {
        return invalid(format!(
            "top_p: {top_p} is out of range; must be between 0 and 1"
        ));
    }

    // Admission first: a request that is going to be turned away with 429
    // must not pay for a render and tokenise pass, and everything below reads
    // model state that a hot-swap could otherwise change under us.
    let (permit, guard) = match acquire_inference_slot_typed(state.clone()).await {
        Ok(v) => v,
        // A server shutting down (503) is not a full queue, and its type is
        // not the retryable `overloaded_error`: a client must not back off
        // and retry a server going away.
        Err(SlotError::ShuttingDown) => {
            return api_error(
                StatusCode::SERVICE_UNAVAILABLE,
                "api_error",
                "the server is shutting down",
            );
        }
        Err(SlotError::QueueFull(_)) => {
            return api_error(
                StatusCode::TOO_MANY_REQUESTS,
                "rate_limit_error",
                "request queue is full",
            );
        }
    };
    let snap = Snapshot::take(&state).await;

    let (prompt_tokens, initial_thinking, template_stops) =
        match prompt_tokens(&snap, prepared, &req).await {
            Ok(v) => v,
            Err(r) => return r,
        };
    // The same empty-prompt and prompt-fit rules (and texts) as every
    // other path.
    if prompt_tokens.is_empty() {
        return invalid(super::handlers::EMPTY_PROMPT.to_string());
    }
    if let Some(msg) = super::handlers::prompt_overflow(prompt_tokens.len(), snap.max_seq_len) {
        return invalid(format!(
            "{msg}; start llama-rs-server with a larger --max-context-len or shorten the conversation"
        ));
    }
    let max_tokens = max_tokens.min(snap.max_seq_len - prompt_tokens.len());

    let sampler_config = SamplerConfig {
        temperature,
        top_p,
        top_k: req.top_k.unwrap_or(0),
        repeat_penalty: 1.0,
        ..Default::default()
    };

    let mut stops = req.stop_sequences.clone().unwrap_or_default();
    stops.extend(template_stops);
    let parser = ToolCallParser::new(snap.tool_format, schemas, stops, initial_thinking);
    let model_name = if req.model.is_empty() {
        snap.model_name.clone()
    } else {
        req.model.clone()
    };
    let msg_id = new_message_id();
    let input_tokens = prompt_tokens.len();

    let worker = Worker {
        model: snap.model,
        backend: snap.backend,
        tokenizer: snap.tokenizer,
        eog_ids: snap.eog_ids,
        prompt_tokens,
        max_tokens,
        vocab_size: snap.vocab_size,
        sampler_config,
        parser,
        // Caller-supplied stop sequences end the turn with `stop_sequence`;
        // template role markers are the model's own end of turn.
        user_stops: req.stop_sequences.clone().unwrap_or_default(),
    };
    let (tx, rx) = mpsc::channel::<WorkerMsg>(64);
    // Set when the worker gives up on a send (a stalled or gone client), so
    // a stream that ends early is reported as abandoned, not a crash.
    let abandoned = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let worker_abandoned = Arc::clone(&abandoned);
    // The inference slot lives with the work: released when the generation
    // ends, not when the client (the stream, or this handler) goes away.
    tokio::task::spawn_blocking(move || {
        let _slot = (permit, guard);
        worker.run(tx, &worker_abandoned)
    });

    if req.stream {
        let emitter = SseEmitter::new(msg_id, model_name, input_tokens);
        let s = sse_stream(rx, emitter, abandoned);
        let ping = Event::default().event("ping").data(r#"{"type":"ping"}"#);
        return Sse::new(s)
            .keep_alive(
                KeepAlive::new()
                    .interval(Duration::from_secs(15))
                    .event(ping),
            )
            .into_response();
    }

    // Non-streaming: the worker holds the slot until it is done.
    let (events, finish) = match collect_worker(rx).await {
        Ok(v) => v,
        Err(e) => return api_error(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e),
    };
    let content = collect_blocks(events, &msg_id);
    let (stop_reason, stop_sequence) = if content.iter().any(|b| b["type"] == "tool_use") {
        ("tool_use", None)
    } else {
        (finish.stop_reason, finish.stop_sequence)
    };
    Json(json!({
        "id": msg_id,
        "type": "message",
        "role": "assistant",
        "model": model_name,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": stop_sequence,
        "usage": usage_json(input_tokens, finish.output_tokens),
    }))
    .into_response()
}

/// Drain the worker channel for a non-streaming response.
async fn collect_worker(
    mut rx: mpsc::Receiver<WorkerMsg>,
) -> Result<(Vec<ParserEvent>, Finish), String> {
    let mut events = Vec::new();
    loop {
        match rx.recv().await {
            Some(WorkerMsg::Event(e)) => events.push(e),
            Some(WorkerMsg::Done(f)) => return Ok((events, f)),
            Some(WorkerMsg::Error(e)) => return Err(e),
            None => return Err("generation ended unexpectedly".to_string()),
        }
    }
}

fn usage_json(input: usize, output: usize) -> Value {
    json!({
        "input_tokens": input,
        "output_tokens": output,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
    })
}

// =============================================================================
// Generation worker
// =============================================================================

struct Finish {
    stop_reason: &'static str,
    stop_sequence: Option<String>,
    output_tokens: usize,
}

enum WorkerMsg {
    Event(ParserEvent),
    Done(Finish),
    Error(String),
}

/// Decoded text for one token. Control tokens decode to `""`; when one spells
/// a marker the parser cares about (Kimi/DeepSeek call delimiters, `<think>`)
/// the marker text is substituted so the state machine still sees it.
#[cfg(test)]
fn decoded_piece(mut piece: String, token_text: Option<&str>, parser: &ToolCallParser) -> String {
    reinject_marker(&mut piece, token_text, parser);
    piece
}

/// In place: the literal text of a marker the parser watches for, appended
/// after whatever the token's decode produced (a U+FFFD for bytes it
/// flushed, say). The caller calls it only for a token that decodes to
/// nothing (special/control), so a marker is never doubled.
fn reinject_marker(piece: &mut String, token_text: Option<&str>, parser: &ToolCallParser) {
    if let Some(s) = token_text
        && parser.is_marker(s)
    {
        piece.push_str(s);
    }
}

/// The `(stop_reason, stop_sequence)` a parser `Stop` on `s` means: a
/// caller-supplied stop sequence, else a template role marker (the model
/// ended its turn).
fn stop_reason_for(s: &str, user_stops: &[String]) -> (&'static str, Option<String>) {
    if user_stops.iter().any(|u| u == s) {
        ("stop_sequence", Some(s.to_string()))
    } else {
        ("end_turn", None)
    }
}

struct Worker {
    model: Arc<dyn crate::Model>,
    backend: Arc<dyn crate::Backend>,
    tokenizer: Arc<crate::tokenizer::Tokenizer>,
    eog_ids: Vec<u32>,
    prompt_tokens: Vec<u32>,
    max_tokens: usize,
    vocab_size: usize,
    sampler_config: SamplerConfig,
    parser: ToolCallParser,
    user_stops: Vec<String>,
}

impl Worker {
    fn run(mut self, tx: mpsc::Sender<WorkerMsg>, abandoned: &std::sync::atomic::AtomicBool) {
        // Every message goes out through this: false (and the abandoned flag
        // set for the stream) when the client is gone or stopped reading.
        let send = |msg: WorkerMsg| -> bool {
            let sent = send_bounded(&tx, msg);
            if !sent {
                abandoned.store(true, Ordering::Release);
            }
            sent
        };
        // The OpenAI server's decode step, with no stop patterns (the tool
        // parser owns this path's stops): the same forward (chunked and
        // cancellable first step), end-id handling, byte-safe decode into a
        // reused buffer, fixed fault messages, and a sequence guard that
        // releases a distributed model's shard sequence on every exit.
        let no_stops: Vec<String> = Vec::new();
        let mut dec = super::handlers::ServerDecoder::new(
            Arc::clone(&self.model),
            Arc::clone(&self.backend),
            &self.tokenizer,
            std::mem::take(&mut self.prompt_tokens),
            Sampler::new(self.sampler_config.clone(), self.vocab_size),
            None,
            &no_stops,
            &self.eog_ids,
        );
        let gone = || tx.is_closed();
        let mut piece = String::new();
        let mut stop_reason = "max_tokens";
        let mut stop_sequence = None;
        let mut stopped_by_marker = false;
        // Set when a step fails: the held-back text still goes out, then an
        // error event instead of `message_stop`.
        let mut failure: Option<String> = None;
        // Raw decoded output, kept for the opt-in debug log below: the parsed
        // events are what the client sees, and when a model's tool-call
        // markup does not parse this is the only way to see what it wrote.
        let dump_raw = std::env::var_os("LLAMA_RS_DUMP_RAW").is_some();
        let mut raw = String::new();

        'generate: for _ in 0..self.max_tokens {
            // A client that went away ends the step (checked every step: a
            // turn still buffering a tool call sends nothing).
            piece.clear();
            let end = dec.step(&mut piece, &gone);
            // A marker token that decodes to nothing (special/control) is
            // re-injected as its literal text, after what the token did
            // produce (a U+FFFD for bytes it flushed, say); one that decodes
            // as text already reached the parser.
            if let Some(next) = dec.sampled
                && self.tokenizer.decodes_silently(next)
            {
                reinject_marker(&mut piece, self.tokenizer.get_token(next), &self.parser);
            }
            // The step's text reaches the parser before its end is acted on,
            // whatever the end (as in the OpenAI loop): text a stopping or
            // failing step produced is real output.
            if dump_raw {
                raw.push_str(&piece);
            }
            for ev in self.parser.push(&piece) {
                let is_stop = matches!(ev, ParserEvent::Stop(_));
                if let ParserEvent::Stop(ref s) = ev {
                    (stop_reason, stop_sequence) = stop_reason_for(s, &self.user_stops);
                }
                if !is_stop && !send(WorkerMsg::Event(ev)) {
                    return; // client went away
                }
                if is_stop {
                    stopped_by_marker = true;
                    break 'generate;
                }
            }
            match end {
                None => {}
                // No stop patterns here: a stop is the model's end id.
                Some(super::handlers::StepEnd::Stop) => {
                    stop_reason = "end_turn";
                    break;
                }
                // The client went away: nobody reads the reply.
                Some(super::handlers::StepEnd::Cancelled) => return,
                // The shared epilogue below flushes the held-back text, then
                // an error goes out instead of the finish.
                Some(super::handlers::StepEnd::Fail { message, .. }) => {
                    failure = Some(message);
                    break;
                }
            }
        }
        let output_tokens = dec.completion_tokens;

        // A character the generation ended inside comes out as U+FFFD,
        // never dropped (after a stop the text is already over).
        if !stopped_by_marker && let Some(tail) = dec.finish() {
            if dump_raw {
                raw.push_str(&tail);
            }
            for ev in self.parser.push(&tail) {
                // The tail can complete a stop too: report it the same way
                // as in the loop.
                if let ParserEvent::Stop(ref s) = ev {
                    (stop_reason, stop_sequence) = stop_reason_for(s, &self.user_stops);
                    break;
                }
                if !send(WorkerMsg::Event(ev)) {
                    return;
                }
            }
        }
        for ev in self.parser.finish() {
            if !send(WorkerMsg::Event(ev)) {
                return;
            }
        }
        if dump_raw {
            tracing::debug!(
                "[anthropic raw] stop={stop_reason} tokens={output_tokens} output={raw:?}"
            );
        }
        if let Some(message) = failure {
            send(WorkerMsg::Error(message));
            return;
        }
        send(WorkerMsg::Done(Finish {
            stop_reason,
            stop_sequence,
            output_tokens,
        }));
    }
}

// =============================================================================
// Content assembly
// =============================================================================

fn tool_id(msg_id: &str, n: usize) -> String {
    format!("toolu_{}_{n}", msg_id.trim_start_matches("msg_"))
}

/// Non-streaming: fold parser events into Anthropic content blocks.
fn collect_blocks(events: Vec<ParserEvent>, msg_id: &str) -> Vec<Value> {
    let mut blocks: Vec<Value> = Vec::new();
    let mut tools = 0;
    // Text / thinking accumulate into the block at `open` until something
    // else interrupts.
    let mut open: Option<OpenKind> = None;
    for ev in events {
        match ev {
            ParserEvent::Text(t) => {
                if open == Some(OpenKind::Text) {
                    let b = blocks.last_mut().expect("open text block");
                    if let Some(Value::String(s)) = b.get_mut("text") {
                        s.push_str(&t);
                    }
                } else {
                    blocks.push(json!({"type": "text", "text": t}));
                    open = Some(OpenKind::Text);
                }
            }
            ParserEvent::Thinking(t) => {
                if open == Some(OpenKind::Thinking) {
                    let b = blocks.last_mut().expect("open thinking block");
                    if let Some(Value::String(s)) = b.get_mut("thinking") {
                        s.push_str(&t);
                    }
                } else {
                    blocks.push(json!({"type": "thinking", "thinking": t, "signature": ""}));
                    open = Some(OpenKind::Thinking);
                }
            }
            // Mirror the streaming emitter: an empty `<think></think>` pair
            // must not split the surrounding text into two blocks, so only a
            // real thinking block closes.
            ParserEvent::ThinkingStart => {}
            ParserEvent::ThinkingEnd => {
                if open == Some(OpenKind::Thinking) {
                    open = None;
                }
            }
            ParserEvent::Stop(_) => {}
            ParserEvent::ToolCall { name, input } => {
                blocks.push(json!({
                    "type": "tool_use",
                    "id": tool_id(msg_id, tools),
                    "name": name,
                    "input": input,
                }));
                tools += 1;
                open = None;
            }
        }
    }
    // Mirror the streaming emitter: a text block starts at its first
    // non-whitespace character (drops the newline after `</think>` and the
    // layout between tool calls) and whitespace-only blocks do not exist.
    // Trailing whitespace is content and is kept.
    for b in blocks.iter_mut() {
        if b["type"] == "text" {
            let trimmed = b["text"].as_str().unwrap_or("").trim_start().to_string();
            b["text"] = Value::String(trimmed);
        }
    }
    blocks.retain(|b| b["type"] != "text" || !b["text"].as_str().unwrap_or("").is_empty());
    blocks
}

/// One SSE frame: event name plus JSON payload. Kept as data (not an axum
/// `Event`) so the emitter is unit-testable; [`sse_stream`] does the wrapping.
type Frame = (&'static str, Value);

fn to_event((name, data): Frame) -> Event {
    Event::default().event(name).data(data.to_string())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OpenKind {
    Text,
    Thinking,
}

/// Streaming: parser events -> Anthropic SSE frames. Text blocks open lazily
/// at the first non-whitespace character, so layout newlines between tool
/// calls (or after `</think>`) never become a block of their own.
struct SseEmitter {
    msg_id: String,
    model: String,
    input_tokens: usize,
    next_index: usize,
    open: Option<(usize, OpenKind)>,
    /// True until the open text block has received a non-whitespace delta.
    fresh: bool,
    tools: usize,
    started: bool,
}

impl SseEmitter {
    fn new(msg_id: String, model: String, input_tokens: usize) -> Self {
        Self {
            msg_id,
            model,
            input_tokens,
            next_index: 0,
            open: None,
            fresh: false,
            tools: 0,
            started: false,
        }
    }

    fn start(&mut self, out: &mut VecDeque<Frame>) {
        if self.started {
            return;
        }
        self.started = true;
        out.push_back((
            "message_start",
            json!({"type": "message_start", "message": {
                "id": self.msg_id, "type": "message", "role": "assistant",
                "model": self.model, "content": [], "stop_reason": Value::Null,
                "stop_sequence": Value::Null,
                "usage": usage_json(self.input_tokens, 0),
            }}),
        ));
    }

    fn close_open(&mut self, out: &mut VecDeque<Frame>) {
        if let Some((idx, kind)) = self.open.take() {
            if kind == OpenKind::Thinking {
                out.push_back((
                    "content_block_delta",
                    json!({"type": "content_block_delta", "index": idx,
                           "delta": {"type": "signature_delta", "signature": ""}}),
                ));
            }
            out.push_back((
                "content_block_stop",
                json!({"type": "content_block_stop", "index": idx}),
            ));
        }
    }

    fn open_block(&mut self, kind: OpenKind, out: &mut VecDeque<Frame>) -> usize {
        self.close_open(out);
        let idx = self.next_index;
        self.next_index += 1;
        let block = match kind {
            OpenKind::Text => json!({"type": "text", "text": ""}),
            OpenKind::Thinking => json!({"type": "thinking", "thinking": ""}),
        };
        out.push_back((
            "content_block_start",
            json!({"type": "content_block_start", "index": idx, "content_block": block}),
        ));
        self.open = Some((idx, kind));
        self.fresh = true;
        idx
    }

    fn on_event(&mut self, ev: ParserEvent, out: &mut VecDeque<Frame>) {
        self.start(out);
        match ev {
            ParserEvent::Text(t) => {
                let idx = match self.open {
                    Some((idx, OpenKind::Text)) => idx,
                    _ => {
                        if t.trim().is_empty() {
                            return; // layout whitespace, nothing to open for
                        }
                        self.open_block(OpenKind::Text, out)
                    }
                };
                let text = if self.fresh {
                    let trimmed = t.trim_start();
                    if trimmed.is_empty() {
                        return;
                    }
                    self.fresh = false;
                    trimmed.to_string()
                } else {
                    t
                };
                out.push_back((
                    "content_block_delta",
                    json!({"type": "content_block_delta", "index": idx,
                           "delta": {"type": "text_delta", "text": text}}),
                ));
            }
            ParserEvent::ThinkingStart => {}
            ParserEvent::Thinking(t) => {
                if t.is_empty() {
                    return;
                }
                let idx = match self.open {
                    Some((idx, OpenKind::Thinking)) => idx,
                    _ => self.open_block(OpenKind::Thinking, out),
                };
                self.fresh = false;
                out.push_back((
                    "content_block_delta",
                    json!({"type": "content_block_delta", "index": idx,
                           "delta": {"type": "thinking_delta", "thinking": t}}),
                ));
            }
            ParserEvent::ThinkingEnd => {
                if matches!(self.open, Some((_, OpenKind::Thinking))) {
                    self.close_open(out);
                }
            }
            ParserEvent::ToolCall { name, input } => {
                self.close_open(out);
                let idx = self.next_index;
                self.next_index += 1;
                let id = tool_id(&self.msg_id, self.tools);
                self.tools += 1;
                out.push_back((
                    "content_block_start",
                    json!({"type": "content_block_start", "index": idx,
                           "content_block": {"type": "tool_use", "id": id, "name": name, "input": {}}}),
                ));
                out.push_back((
                    "content_block_delta",
                    json!({"type": "content_block_delta", "index": idx,
                           "delta": {"type": "input_json_delta", "partial_json": input.to_string()}}),
                ));
                out.push_back((
                    "content_block_stop",
                    json!({"type": "content_block_stop", "index": idx}),
                ));
            }
            ParserEvent::Stop(_) => {}
        }
    }

    fn finish(&mut self, f: Finish, out: &mut VecDeque<Frame>) {
        self.start(out);
        self.close_open(out);
        let (stop_reason, stop_sequence) = if self.tools > 0 {
            ("tool_use", None)
        } else {
            (f.stop_reason, f.stop_sequence)
        };
        out.push_back((
            "message_delta",
            json!({"type": "message_delta",
                   "delta": {"stop_reason": stop_reason, "stop_sequence": stop_sequence},
                   "usage": {"output_tokens": f.output_tokens}}),
        ));
        out.push_back(("message_stop", json!({"type": "message_stop"})));
    }

    fn error(&mut self, message: String, out: &mut VecDeque<Frame>) {
        self.start(out);
        // Never leave a `content_block_start` without its `content_block_stop`:
        // a client tracking open indices would hang on it.
        self.close_open(out);
        out.push_back((
            "error",
            json!({"type": "error", "error": {"type": "api_error", "message": message}}),
        ));
    }
}

struct SseState {
    rx: mpsc::Receiver<WorkerMsg>,
    /// Set by the worker when it gave up on a send (see `send_bounded`).
    abandoned: Arc<std::sync::atomic::AtomicBool>,
    emitter: SseEmitter,
    queue: VecDeque<Frame>,
    done: bool,
}

fn sse_stream(
    rx: mpsc::Receiver<WorkerMsg>,
    emitter: SseEmitter,
    abandoned: Arc<std::sync::atomic::AtomicBool>,
) -> impl Stream<Item = Result<Event, std::convert::Infallible>> {
    // `message_start` goes out before the first token so the client has the
    // message id immediately and a long prefill shows as pings after it, as
    // on the real API, not before it.
    let mut queue = VecDeque::new();
    let mut emitter = emitter;
    emitter.start(&mut queue);
    let init = SseState {
        rx,
        abandoned,
        emitter,
        queue,
        done: false,
    };
    stream::unfold(init, |mut st| async move {
        loop {
            if let Some(frame) = st.queue.pop_front() {
                return Some((Ok(to_event(frame)), st));
            }
            if st.done {
                return None;
            }
            let msg = st.rx.recv().await;
            let abandoned = st.abandoned.load(Ordering::Acquire);
            st.done = apply_worker_msg(msg, abandoned, &mut st.emitter, &mut st.queue);
        }
    })
}

/// Feed one worker message (or channel closure, `None`) to the emitter.
/// `abandoned`: the worker gave up on a send (a client that stopped reading).
/// Returns true once the stream is finished.
fn apply_worker_msg(
    msg: Option<WorkerMsg>,
    abandoned: bool,
    emitter: &mut SseEmitter,
    queue: &mut VecDeque<Frame>,
) -> bool {
    match msg {
        Some(WorkerMsg::Event(ev)) => {
            emitter.on_event(ev, queue);
            false
        }
        Some(WorkerMsg::Done(f)) => {
            emitter.finish(f, queue);
            true
        }
        Some(WorkerMsg::Error(e)) => {
            emitter.error(e, queue);
            true
        }
        None => {
            // Worker dropped the sender without `Done`: it gave up on a
            // client that stopped reading (already logged), or it failed.
            // Never leave the client waiting on a half-open stream.
            if abandoned {
                emitter.error(
                    "generation was abandoned because the client stopped reading".into(),
                    queue,
                );
            } else {
                tracing::error!("anthropic generation worker ended without finishing");
                emitter.error("generation ended unexpectedly".into(), queue);
            }
            true
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req(body: Value) -> MessagesRequest {
        serde_json::from_value(body).unwrap()
    }

    #[test]
    fn system_string_and_blocks_become_one_system_message() {
        let p = prepare(&req(json!({
            "system": [{"type": "text", "text": "A", "cache_control": {"type": "ephemeral"}}, {"type": "text", "text": "B"}],
            "messages": [{"role": "user", "content": "hi"}]
        })))
        .unwrap();
        assert_eq!(
            p.messages[0],
            json!({"role": "system", "content": "A\n\nB"})
        );
        assert_eq!(p.messages[1], json!({"role": "user", "content": "hi"}));
    }

    #[test]
    fn tool_use_and_tool_result_round_trip_to_hf_shape() {
        let p = prepare(&req(json!({
            "tools": [{"name": "Bash", "description": "run", "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}}}],
            "messages": [
                {"role": "user", "content": "ls"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "…", "signature": "x"},
                    {"type": "text", "text": "ok"},
                    {"type": "tool_use", "id": "toolu_1", "name": "Bash", "input": {"command": "ls"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": [{"type": "text", "text": "a\nb"}], "is_error": true},
                    {"type": "text", "text": "and?"}
                ]}
            ]
        })))
        .unwrap();
        assert_eq!(
            p.messages[1],
            json!({"role": "assistant", "content": "ok", "reasoning_content": "…", "tool_calls": [
                {"id": "toolu_1", "type": "function", "function": {"name": "Bash", "arguments": {"command": "ls"}}}
            ]})
        );
        assert_eq!(
            p.messages[2],
            json!({"role": "tool", "tool_call_id": "toolu_1", "content": "[error] a\nb"})
        );
        assert_eq!(p.messages[3], json!({"role": "user", "content": "and?"}));
        assert_eq!(p.tools[0]["function"]["name"], "Bash");
        assert_eq!(p.tools[0]["function"]["parameters"]["type"], "object");
        assert!(p.schemas.contains_key("Bash"));
    }

    #[test]
    fn mid_conversation_system_messages_are_kept_in_place() {
        let p = prepare(&req(json!({
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "system", "content": [{"type": "text", "text": "Be brief."}]},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": "more"},
                {"role": "system", "content": []}
            ]
        })))
        .unwrap();
        assert_eq!(
            p.messages[1],
            json!({"role": "system", "content": "Be brief."})
        );
        assert_eq!(
            p.messages.len(),
            4,
            "effort-only system message renders nothing: {:?}",
            p.messages
        );
    }

    #[test]
    fn images_degrade_to_placeholders_and_server_tools_are_rejected() {
        // Claude Code's Read tool returns images/PDFs inside tool_result and
        // replays the transcript every turn; rejecting would wedge the session.
        let p = prepare(&req(json!({"messages": [
            {"role": "user", "content": [{"type": "image", "source": {}}, {"type": "text", "text": "what is this?"}]},
            {"role": "assistant", "content": "a picture"},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": [{"type": "document", "source": {}}]}]}
        ]})))
        .unwrap();
        assert_eq!(
            p.messages[0]["content"],
            "[image omitted: this server's model has no image input]\nwhat is this?"
        );
        assert_eq!(
            p.messages[2]["content"],
            "[document omitted: this server's model has no document input]"
        );
        let e = prepare(&req(
            json!({"messages": [{"role": "user", "content": [{"type": "video", "source": {}}]}]}),
        ))
        .unwrap_err();
        assert!(e.contains("video"), "{e}");
        let e = prepare(&req(json!({"tools": [{"type": "web_search_20260209", "name": "web_search"}], "messages": []}))).unwrap_err();
        assert!(e.contains("web_search_20260209"), "{e}");
    }

    #[test]
    fn forced_tool_choice_degrades_to_auto() {
        for tc in [
            json!({"type": "any"}),
            json!({"type": "tool", "name": "Bash"}),
        ] {
            let p = prepare(&req(json!({
                "tools": [{"name": "Bash", "input_schema": {}}],
                "tool_choice": tc,
                "messages": [{"role": "user", "content": "hi"}]
            })))
            .unwrap();
            assert_eq!(p.tools.len(), 1, "tools are still offered");
        }
    }

    #[test]
    fn user_text_before_tool_result_keeps_client_order() {
        let p = prepare(&req(json!({
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "first"},
                {"type": "tool_result", "tool_use_id": "t1", "content": "r"},
                {"type": "text", "text": "last"}
            ]}]
        })))
        .unwrap();
        let roles: Vec<&str> = p
            .messages
            .iter()
            .map(|m| m["role"].as_str().unwrap())
            .collect();
        assert_eq!(roles, ["user", "tool", "user"]);
        assert_eq!(p.messages[0]["content"], "first");
        assert_eq!(p.messages[2]["content"], "last");
    }

    #[test]
    fn decoded_piece_reinjects_control_token_markers() {
        let p = ToolCallParser::new(crate::chat::ToolFormat::Kimi, HashMap::new(), vec![], false);
        assert_eq!(
            decoded_piece(String::new(), Some("<|tool_call_begin|>"), &p),
            "<|tool_call_begin|>"
        );
        assert_eq!(decoded_piece(String::new(), Some("<think>"), &p), "<think>");
        assert_eq!(
            decoded_piece(String::new(), Some("<|im_end|>"), &p),
            "",
            "non-marker control tokens stay silent"
        );
        // A marker token that flushed pending bytes (U+FFFD) still reaches
        // the parser, after them.
        assert_eq!(
            decoded_piece("\u{FFFD}".into(), Some("<think>"), &p),
            "\u{FFFD}<think>"
        );
    }

    #[test]
    fn legacy_render_reports_template_stop_patterns() {
        let prepared = prepare(&req(
            json!({"messages": [{"role": "user", "content": "hi"}]}),
        ))
        .unwrap();
        let opts = render_options(&req(json!({"messages": []})), SpecialTokenText::default());
        let (prompt, thinking, stops) =
            render_prompt(None, &ChatTemplate::None, prepared, &opts).unwrap();
        assert!(prompt.ends_with("Assistant:"), "{prompt}");
        assert!(!thinking);
        assert_eq!(stops, ["User:", "\nUser:"]);
    }

    #[test]
    fn template_without_tools_variable_gets_tools_in_system_prompt() {
        let plain = PromptRenderer::new(
            "{% for m in messages %}[{{ m.role }}] {{ m.content }}\n{% endfor %}".into(),
        )
        .unwrap();
        let prepared = prepare(&req(json!({
            "tools": [{"name": "Bash", "description": "run", "input_schema": {"type": "object"}}],
            "messages": [{"role": "user", "content": "hi"}]
        })))
        .unwrap();
        let opts = render_options(&req(json!({"messages": []})), SpecialTokenText::default());
        let (prompt, _, stops) =
            render_prompt(Some(&plain), &ChatTemplate::None, prepared, &opts).unwrap();
        assert!(
            prompt.starts_with("[system] You have access to the following tools"),
            "{prompt}"
        );
        assert!(prompt.contains("- Bash: run"), "{prompt}");
        assert!(stops.is_empty(), "template path has no text role markers");
    }

    #[test]
    fn trailing_assistant_turn_is_treated_as_a_prefill() {
        let r = req(json!({"messages": [
            {"role": "user", "content": "2+2?"},
            {"role": "assistant", "content": "The answer is"}
        ]}));
        assert!(is_prefill(&r));
        let o = render_options(&r, SpecialTokenText::default());
        assert!(
            !o.add_generation_prompt,
            "a prefill must not open a new turn"
        );
        assert!(o.continue_final_message);

        let r = req(json!({"messages": [{"role": "user", "content": "hi"}]}));
        assert!(!is_prefill(&r));
        assert!(render_options(&r, SpecialTokenText::default()).add_generation_prompt);
    }

    #[test]
    fn empty_user_content_still_produces_a_turn() {
        // Dropping it would leave two assistant turns back to back, which no
        // template renders sensibly.
        let p = prepare(&req(json!({"messages": [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            {"role": "user", "content": []}
        ]})))
        .unwrap();
        let roles: Vec<&str> = p
            .messages
            .iter()
            .map(|m| m["role"].as_str().unwrap())
            .collect();
        assert_eq!(roles, ["user", "assistant", "user"]);
        assert_eq!(p.messages[2]["content"], "");
        // A block list that is only a tool_result does not gain an empty user
        // turn on top of it.
        let p = prepare(&req(json!({"messages": [
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "r"}]}
        ]})))
        .unwrap();
        assert_eq!(p.messages.len(), 1);
        assert_eq!(p.messages[0]["role"], "tool");
    }

    #[test]
    fn collect_blocks_matches_streaming_on_an_empty_thinking_pair() {
        // `<think></think>` mid-text must not split the text into two blocks.
        let events = vec![
            ParserEvent::Text("Let me think".into()),
            ParserEvent::ThinkingStart,
            ParserEvent::ThinkingEnd,
            ParserEvent::Text(" the answer is 4".into()),
        ];
        let blocks = collect_blocks(events.clone(), "msg_1");
        assert_eq!(
            blocks,
            vec![json!({"type": "text", "text": "Let me think the answer is 4"})]
        );

        // ...and the streaming emitter agrees.
        let mut em = SseEmitter::new("msg_1".into(), "m".into(), 1);
        let mut q = VecDeque::new();
        for ev in events {
            em.on_event(ev, &mut q);
        }
        let starts = q
            .iter()
            .filter(|(n, _)| *n == "content_block_start")
            .count();
        assert_eq!(starts, 1, "one text block, as in the non-streaming path");
    }

    #[test]
    fn sse_error_closes_an_open_block_first() {
        let mut em = SseEmitter::new("msg_1".into(), "m".into(), 1);
        let mut q = VecDeque::new();
        em.on_event(ParserEvent::Text("partial".into()), &mut q);
        em.error("boom".into(), &mut q);
        let n = names(&q);
        assert_eq!(
            n,
            vec![
                "message_start",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "error"
            ],
            "an error must not leave a content block open"
        );
    }

    #[test]
    fn collect_blocks_keeps_trailing_whitespace_like_streaming() {
        let blocks = collect_blocks(vec![ParserEvent::Text("\nfn main() {}\n".into())], "msg_1");
        assert_eq!(
            blocks,
            vec![json!({"type": "text", "text": "fn main() {}\n"})]
        );
    }

    #[test]
    fn tool_choice_none_drops_tools() {
        let p = prepare(&req(json!({
            "tools": [{"name": "Bash", "input_schema": {}}],
            "tool_choice": {"type": "none"},
            "messages": [{"role": "user", "content": "hi"}]
        })))
        .unwrap();
        assert!(p.tools.is_empty());
        assert!(p.schemas.is_empty());
    }

    #[test]
    fn render_options_follow_thinking_and_effort() {
        let o = render_options(
            &req(
                json!({"messages": [], "thinking": {"type": "disabled"}, "output_config": {"effort": "low"}}),
            ),
            SpecialTokenText::default(),
        );
        assert_eq!(o.enable_thinking, Some(false));
        assert_eq!(o.reasoning_effort.as_deref(), Some("low"));
        let o = render_options(
            &req(json!({"messages": [], "thinking": {"type": "adaptive"}})),
            SpecialTokenText::default(),
        );
        assert_eq!(o.enable_thinking, Some(true));
        assert!(o.reasoning_effort.is_none());
        // Anthropic semantics: no `thinking` field means thinking off, even
        // for templates whose own default is on.
        let o = render_options(&req(json!({"messages": []})), SpecialTokenText::default());
        assert_eq!(o.enable_thinking, Some(false));
    }

    #[test]
    fn collect_blocks_merges_text_and_trims_layout() {
        let blocks = collect_blocks(
            vec![
                ParserEvent::Thinking("plan".into()),
                ParserEvent::ThinkingEnd,
                ParserEvent::Text("\nHel".into()),
                ParserEvent::Text("lo".into()),
                ParserEvent::ToolCall {
                    name: "Bash".into(),
                    input: json!({"command": "ls"}),
                },
                ParserEvent::Text("\n".into()),
                ParserEvent::ToolCall {
                    name: "Bash".into(),
                    input: json!({"command": "pwd"}),
                },
            ],
            "msg_abc",
        );
        assert_eq!(blocks.len(), 4, "{blocks:?}");
        assert_eq!(
            blocks[0],
            json!({"type": "thinking", "thinking": "plan", "signature": ""})
        );
        assert_eq!(blocks[1], json!({"type": "text", "text": "Hello"}));
        assert_eq!(blocks[2]["id"], "toolu_abc_0");
        assert_eq!(blocks[3]["id"], "toolu_abc_1");
        assert_eq!(blocks[3]["input"], json!({"command": "pwd"}));
    }

    fn names(q: &VecDeque<Frame>) -> Vec<&'static str> {
        q.iter().map(|(n, _)| *n).collect()
    }

    #[test]
    fn sse_emitter_sequence_for_thinking_text_and_tool_use() {
        let mut em = SseEmitter::new("msg_1".into(), "m".into(), 7);
        let mut q = VecDeque::new();
        em.on_event(ParserEvent::Thinking("t".into()), &mut q);
        em.on_event(ParserEvent::ThinkingEnd, &mut q);
        em.on_event(ParserEvent::Text("\n".into()), &mut q); // layout, never a block
        em.on_event(ParserEvent::Text("\nHi".into()), &mut q);
        em.on_event(ParserEvent::Text(" there".into()), &mut q);
        em.on_event(
            ParserEvent::ToolCall {
                name: "Bash".into(),
                input: json!({"c": 1}),
            },
            &mut q,
        );
        em.finish(
            Finish {
                stop_reason: "end_turn",
                stop_sequence: None,
                output_tokens: 3,
            },
            &mut q,
        );
        assert_eq!(
            names(&q),
            vec![
                "message_start",
                "content_block_start", // thinking (index 0)
                "content_block_delta", // thinking_delta
                "content_block_delta", // signature_delta
                "content_block_stop",
                "content_block_start", // text (index 1)
                "content_block_delta", // "Hi"
                "content_block_delta", // " there"
                "content_block_stop",
                "content_block_start", // tool_use (index 2)
                "content_block_delta", // input_json_delta
                "content_block_stop",
                "message_delta",
                "message_stop",
            ]
        );
        assert_eq!(q[0].1["message"]["usage"]["input_tokens"], 7);
        assert_eq!(q[1].1["content_block"]["type"], "thinking");
        assert_eq!(q[5].1["index"], 1);
        assert_eq!(q[6].1["delta"]["text"], "Hi", "leading newline trimmed");
        assert_eq!(q[7].1["delta"]["text"], " there", "later deltas untouched");
        assert_eq!(q[9].1["content_block"]["id"], "toolu_1_0");
        assert_eq!(q[10].1["delta"]["partial_json"], "{\"c\":1}");
        assert_eq!(q[12].1["delta"]["stop_reason"], "tool_use");
        assert_eq!(q[12].1["usage"]["output_tokens"], 3);
    }

    #[test]
    fn sse_emitter_whitespace_only_output_yields_no_blocks() {
        let mut em = SseEmitter::new("msg_1".into(), "m".into(), 1);
        let mut q = VecDeque::new();
        em.on_event(ParserEvent::Text("\n\n".into()), &mut q);
        em.finish(
            Finish {
                stop_reason: "end_turn",
                stop_sequence: None,
                output_tokens: 1,
            },
            &mut q,
        );
        assert_eq!(
            names(&q),
            vec!["message_start", "message_delta", "message_stop"]
        );
        assert_eq!(q[1].1["delta"]["stop_reason"], "end_turn");
    }

    #[test]
    fn sse_emitter_stop_sequence_is_reported_unless_tool_use() {
        let mut em = SseEmitter::new("msg_1".into(), "m".into(), 1);
        let mut q = VecDeque::new();
        em.on_event(ParserEvent::Text("x".into()), &mut q);
        em.finish(
            Finish {
                stop_reason: "stop_sequence",
                stop_sequence: Some("END".into()),
                output_tokens: 1,
            },
            &mut q,
        );
        let delta = &q[q.len() - 2].1["delta"];
        assert_eq!(delta["stop_reason"], "stop_sequence");
        assert_eq!(delta["stop_sequence"], "END");

        let mut em = SseEmitter::new("msg_1".into(), "m".into(), 1);
        let mut q = VecDeque::new();
        em.on_event(
            ParserEvent::ToolCall {
                name: "Bash".into(),
                input: json!({}),
            },
            &mut q,
        );
        em.finish(
            Finish {
                stop_reason: "stop_sequence",
                stop_sequence: Some("END".into()),
                output_tokens: 1,
            },
            &mut q,
        );
        let delta = &q[q.len() - 2].1["delta"];
        assert_eq!(delta["stop_reason"], "tool_use");
        assert_eq!(
            delta["stop_sequence"],
            Value::Null,
            "stop_sequence is nulled when tool_use wins"
        );
    }

    #[test]
    fn worker_error_after_partial_output_ends_stream_with_error_frame() {
        let mut em = SseEmitter::new("msg_1".into(), "m".into(), 1);
        let mut q = VecDeque::new();
        assert!(!apply_worker_msg(
            Some(WorkerMsg::Event(ParserEvent::Text("par".into()))),
            false,
            &mut em,
            &mut q
        ));
        assert!(apply_worker_msg(
            Some(WorkerMsg::Error("forward pass failed: boom".into())),
            false,
            &mut em,
            &mut q
        ));
        let n = names(&q);
        assert_eq!(n[0], "message_start");
        assert_eq!(*n.last().unwrap(), "error");
        assert_eq!(q.back().unwrap().1["error"]["type"], "api_error");
        assert!(
            q.back().unwrap().1["error"]["message"]
                .as_str()
                .unwrap()
                .contains("boom")
        );
    }

    #[test]
    fn worker_channel_closed_without_done_ends_stream_with_error_frame() {
        let mut em = SseEmitter::new("msg_1".into(), "m".into(), 1);
        let mut q = VecDeque::new();
        assert!(apply_worker_msg(None, false, &mut em, &mut q));
        assert_eq!(names(&q), vec!["message_start", "error"]);
        // A worker that abandoned a stalled client says so.
        let mut em = SseEmitter::new("msg_1".into(), "m".into(), 1);
        let mut q = VecDeque::new();
        assert!(apply_worker_msg(None, true, &mut em, &mut q));
        assert!(
            q.back().unwrap().1["error"]["message"]
                .as_str()
                .unwrap()
                .contains("abandoned")
        );
    }

    #[test]
    fn sse_emitter_empty_thinking_opens_nothing() {
        let mut em = SseEmitter::new("msg_1".into(), "m".into(), 1);
        let mut q = VecDeque::new();
        em.on_event(ParserEvent::ThinkingEnd, &mut q);
        em.on_event(ParserEvent::Text("x".into()), &mut q);
        em.finish(
            Finish {
                stop_reason: "max_tokens",
                stop_sequence: None,
                output_tokens: 1,
            },
            &mut q,
        );
        assert_eq!(
            names(&q),
            vec![
                "message_start",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "message_delta",
                "message_stop"
            ]
        );
        assert_eq!(q[1].1["index"], 0);
    }
}

/// End-to-end handler tests on the tiny on-disk GGUF from the OpenAI handler
/// tests. That model has no Jinja template, so these exercise the legacy
/// fallback prompt path; the template path is covered in `crate::chat`.
#[cfg(test)]
mod handler_tests {
    use axum::Router;
    use axum::http::StatusCode;
    use axum::routing::post;
    use serde_json::{Value, json};
    use tower::ServiceExt;

    use super::super::handlers::tests::{body_string, build_state, post_json};

    fn app() -> (Router, tempfile::TempDir) {
        let (state, dir) = build_state(2, None);
        let app = Router::new()
            .route("/v1/messages", post(super::messages))
            .route("/v1/messages/count_tokens", post(super::count_tokens))
            .with_state(state);
        (app, dir)
    }

    #[tokio::test]
    async fn missing_max_tokens_is_an_anthropic_envelope_400() {
        let (app, _dir) = app();
        let resp = app
            .oneshot(post_json(
                "/v1/messages",
                json!({"messages": [{"role": "user", "content": "hi"}]}),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let body: Value = serde_json::from_str(&body_string(resp).await).unwrap();
        assert_eq!(body["type"], "error");
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap()
                .contains("max_tokens")
        );
    }

    #[tokio::test]
    async fn malformed_json_is_an_anthropic_envelope_400() {
        let (app, _dir) = app();
        let req = axum::http::Request::builder()
            .method("POST")
            .uri("/v1/messages")
            .header("content-type", "application/json")
            .body(axum::body::Body::from("{not json"))
            .unwrap();
        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let body: Value = serde_json::from_str(&body_string(resp).await).unwrap();
        assert_eq!(body["error"]["type"], "invalid_request_error");
    }

    #[tokio::test]
    async fn non_streaming_message_has_anthropic_shape() {
        let (app, _dir) = app();
        let resp = app
            .oneshot(post_json(
                "/v1/messages",
                json!({
                    "model": "claude-opus-5",
                    "max_tokens": 4,
                    "system": "You are terse.",
                    "messages": [{"role": "user", "content": [{"type": "text", "text": "A"}]}]
                }),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body: Value = serde_json::from_str(&body_string(resp).await).unwrap();
        assert_eq!(body["type"], "message");
        assert_eq!(body["role"], "assistant");
        assert_eq!(body["model"], "claude-opus-5");
        assert!(body["id"].as_str().unwrap().starts_with("msg_"));
        assert!(body["content"].is_array());
        for block in body["content"].as_array().unwrap() {
            assert_eq!(block["type"], "text");
        }
        assert!(
            matches!(
                body["stop_reason"].as_str(),
                Some("end_turn" | "max_tokens")
            ),
            "{body}"
        );
        assert!(body["usage"]["input_tokens"].as_u64().unwrap() > 0);
        assert!(body["usage"]["output_tokens"].as_u64().unwrap() <= 4);
        assert_eq!(body["usage"]["cache_read_input_tokens"], 0);
    }

    #[tokio::test]
    async fn streaming_emits_message_start_through_message_stop() {
        let (app, _dir) = app();
        let resp = app
            .oneshot(post_json(
                "/v1/messages",
                json!({
                    "max_tokens": 4,
                    "stream": true,
                    "messages": [{"role": "user", "content": "A"}]
                }),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert!(
            resp.headers()["content-type"]
                .to_str()
                .unwrap()
                .starts_with("text/event-stream")
        );
        let body = body_string(resp).await;
        let events: Vec<&str> = body
            .lines()
            .filter_map(|l| l.strip_prefix("event: "))
            .collect();
        assert_eq!(events.first(), Some(&"message_start"), "{body}");
        assert_eq!(events.last(), Some(&"message_stop"), "{body}");
        assert!(events.contains(&"message_delta"), "{body}");
        // Every content_block_start is matched by a content_block_stop.
        let starts = events
            .iter()
            .filter(|e| **e == "content_block_start")
            .count();
        let stops = events
            .iter()
            .filter(|e| **e == "content_block_stop")
            .count();
        assert_eq!(starts, stops, "{body}");
        // Frames are `event:` + `data:` JSON pairs.
        for data in body.lines().filter_map(|l| l.strip_prefix("data: ")) {
            let v: Value = serde_json::from_str(data).expect(data);
            assert!(v["type"].is_string(), "{data}");
        }
    }

    #[tokio::test]
    async fn count_tokens_returns_prompt_length() {
        let (app, _dir) = app();
        let resp = app
            .oneshot(post_json(
                "/v1/messages/count_tokens",
                json!({"messages": [{"role": "user", "content": "A B C"}]}),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body: Value = serde_json::from_str(&body_string(resp).await).unwrap();
        assert!(body["input_tokens"].as_u64().unwrap() > 0);
    }

    #[tokio::test]
    async fn prompt_longer_than_context_is_400_with_guidance() {
        let (state, _dir) = build_state(2, None);
        state.config.write().await.max_seq_len = 4;
        let app = Router::new()
            .route("/v1/messages", post(super::messages))
            .with_state(state);
        let resp = app
            .oneshot(post_json(
                "/v1/messages",
                json!({"max_tokens": 4, "messages": [{"role": "user", "content": "A B C D E F G H I J K L"}]}),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let body: Value = serde_json::from_str(&body_string(resp).await).unwrap();
        let msg = body["error"]["message"].as_str().unwrap();
        // The shared prompt-fit message, plus this path's guidance.
        assert!(msg.contains("4-token context"), "{msg}");
        assert!(msg.contains("--max-context-len"), "{msg}");
    }

    #[tokio::test]
    async fn count_tokens_rejects_unsupported_blocks_with_400() {
        let (app, _dir) = app();
        let resp = app
            .oneshot(post_json(
                "/v1/messages/count_tokens",
                json!({"messages": [{"role": "user", "content": [{"type": "video", "source": {}}]}]}),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let body: Value = serde_json::from_str(&body_string(resp).await).unwrap();
        assert_eq!(body["error"]["type"], "invalid_request_error");
        assert!(body["error"]["message"].as_str().unwrap().contains("video"));
    }

    #[tokio::test]
    async fn template_raise_exception_is_400_not_500() {
        let (state, _dir) = build_state(2, None);
        let raising = crate::chat::PromptRenderer::new(
            "{% if messages|length > 1 %}{{ raise_exception('roles must alternate') }}{% endif %}ok".into(),
        )
        .unwrap();
        *state.renderer.write().await = Some(std::sync::Arc::new(raising));
        let app = Router::new()
            .route("/v1/messages/count_tokens", post(super::count_tokens))
            .with_state(state);
        let resp = app
            .oneshot(post_json(
                "/v1/messages/count_tokens",
                json!({"messages": [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}]}),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let body: Value = serde_json::from_str(&body_string(resp).await).unwrap();
        assert!(
            body["error"]["message"]
                .as_str()
                .unwrap()
                .contains("roles must alternate"),
            "{body}"
        );
    }

    /// Tools on a model with no chat template drive the legacy system-prompt
    /// injection and the Generic parser end to end. The tiny model samples
    /// noise, so the assertion is on shape: a well-formed message whose blocks
    /// are text or tool_use, with a matching stop_reason.
    #[tokio::test]
    async fn generic_fallback_with_tools_yields_well_formed_message() {
        let (app, _dir) = app();
        let resp = app
            .oneshot(post_json(
                "/v1/messages",
                json!({
                    "max_tokens": 6,
                    "tools": [{"name": "Bash", "description": "run", "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}}}],
                    "messages": [
                        {"role": "user", "content": "ls"},
                        {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "ls"}}]},
                        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "a.rs"}]}
                    ]
                }),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body: Value = serde_json::from_str(&body_string(resp).await).unwrap();
        let blocks = body["content"].as_array().unwrap();
        let has_tool = blocks.iter().any(|b| b["type"] == "tool_use");
        for b in blocks {
            assert!(
                matches!(b["type"].as_str(), Some("text" | "tool_use")),
                "{b}"
            );
            if b["type"] == "tool_use" {
                assert_eq!(b["name"], "Bash");
                assert!(b["input"].is_object());
            }
        }
        if has_tool {
            assert_eq!(body["stop_reason"], "tool_use");
        } else {
            assert!(
                matches!(
                    body["stop_reason"].as_str(),
                    Some("end_turn" | "max_tokens")
                ),
                "{body}"
            );
        }
        assert!(body["usage"]["input_tokens"].as_u64().unwrap() > 0);
    }

    #[tokio::test]
    async fn out_of_range_sampling_parameters_are_400() {
        for body in [
            json!({"max_tokens": 4, "temperature": 1e40, "messages": [{"role": "user", "content": "A"}]}),
            json!({"max_tokens": 4, "temperature": -1, "messages": [{"role": "user", "content": "A"}]}),
            json!({"max_tokens": 4, "top_p": 2.5, "messages": [{"role": "user", "content": "A"}]}),
        ] {
            let (app, _dir) = app();
            let resp = app.oneshot(post_json("/v1/messages", body)).await.unwrap();
            assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
            let v: Value = serde_json::from_str(&body_string(resp).await).unwrap();
            assert_eq!(v["error"]["type"], "invalid_request_error");
        }
    }

    #[tokio::test]
    async fn unsupported_block_is_400_before_generation() {
        let (app, _dir) = app();
        let resp = app
            .oneshot(post_json(
                "/v1/messages",
                json!({
                    "max_tokens": 4,
                    "messages": [{"role": "user", "content": [{"type": "video", "source": {}}]}]
                }),
            ))
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let body: Value = serde_json::from_str(&body_string(resp).await).unwrap();
        assert!(body["error"]["message"].as_str().unwrap().contains("video"));
    }
}
