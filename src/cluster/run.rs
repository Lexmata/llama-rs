//! The `--role gateway|worker` entry points.
//!
//! `standalone` never reaches this module: the binary keeps its existing
//! local-model path untouched. A gateway holds the checkpoint's tokenizer and
//! chat metadata but **no weights**, serves the OpenAI HTTP surface, and routes
//! each request to a seed worker over `Peer.Generate`. A worker loads the
//! checkpoint, serves `Peer.Generate` over gRPC, and serves no HTTP at all.
//!
//! Both entry points are async and leave the runtime to the binary, matching
//! [`crate::server::run_server`].

use std::collections::VecDeque;
use std::path::Path;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::extract::State;
use axum::response::IntoResponse;
use axum::response::Response;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::routing::{get, post};
use tonic::Status;

use crate::engine::ChatTemplate;
use crate::gguf::GgufFile;
use crate::server::{
    ChatCompletionChoice, ChatCompletionRequest, ChatCompletionResponse, ChatMessage,
    ErrorResponse, ModelInfo, ModelsResponse, Role as ApiRole, Usage,
};
use crate::tokenizer::Tokenizer;

use super::config::ClusterSection;
use super::{ChatEvent, ChatStream, ClusterError, Router, WorkerService, proto};

/// Map the `--ctx-len` value onto the worker's `Option`.
///
/// `0` is the flag/config default and means "unset": the worker must inherit the
/// engine's memory-derived auto-sizing exactly as the standalone server does
/// (`EngineConfig::max_context_len` is `None`), so a bare `--role worker` cannot
/// OOM by taking the model's full advertised context with no memory bound. Any
/// other value is an explicit upper bound.
fn worker_context_window(requested: usize) -> Option<usize> {
    (requested > 0).then_some(requested)
}

/// Everything a role entry point needs beyond its loaded model. One struct so
/// two adjacent `u16` ports and a `usize` window cannot be transposed at a
/// call site.
pub struct RoleOptions<'a> {
    /// The resolved `[cluster]` section. The binary reads the `[cluster]`
    /// table from the config file and layers the role flags on top; the entry
    /// points only consume it.
    pub cfg: ClusterSection,
    pub model_path: &'a Path,
    /// Interface to bind. A gateway binds its HTTP listener here; a worker
    /// binds its peer gRPC listener here.
    pub host: &'a str,
    /// HTTP port for a gateway. Ignored by a worker, which uses
    /// [`ClusterSection::peer_port`].
    pub http_port: u16,
    /// Context window requested for a worker's KV. `0` means "unset": the
    /// worker auto-sizes from available memory exactly as the standalone
    /// server does (see [`worker_context_window`]).
    pub context_window: usize,
    /// Whether this role's own tensor work runs on the GPU. A worker runs the
    /// whole fused model, so this is the replica's tier (the spec's fused GPU
    /// replicas); a gateway holds no weights and ignores it.
    pub use_gpu: bool,
}

/// The OpenAI `model` name and the identity a worker reports in `Hello`,
/// derived from the checkpoint's file stem exactly as the standalone server
/// names the model it serves.
fn model_id_of(path: &Path) -> String {
    path.file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("llama")
        .to_string()
}

/// Run the gateway role: bind the OpenAI HTTP surface and route to seeds.
pub async fn run_gateway(opts: RoleOptions<'_>) -> Result<(), Box<dyn std::error::Error>> {
    let gateway = Arc::new(Gateway::load(opts.cfg, opts.model_path)?);
    let app = gateway_app(gateway);

    let listener = tokio::net::TcpListener::bind((opts.host, opts.http_port)).await?;
    let bound = listener.local_addr()?;
    // `tracing::warn!`, not a print macro (library code logs through
    // `tracing`): the binary's default filter is `warn`, so this still reaches
    // stderr, which is how a supervisor — and the e2e test — learns the port
    // when `--port 0` was requested.
    tracing::warn!("llama-rs-server: gateway listening on http://{}", bound);
    axum::serve(listener, app).await?;
    Ok(())
}

/// The gateway's HTTP surface, split from [`run_gateway`] so tests can drive
/// the real routes without binding a socket.
fn gateway_app(gateway: Arc<Gateway>) -> axum::Router {
    axum::Router::new()
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/models", get(list_models))
        .route("/health", get(|| async { "ok" }))
        .with_state(gateway)
}

/// `GET /v1/models` — the single model id this cluster serves.
///
/// The cluster is one logical model replicated across workers, so the list is
/// one entry named after the checkpoint's file stem (the same id the gateway
/// accepts in `model`). The shape mirrors the standalone server's response so
/// OpenAI clients discover the model the same way.
async fn list_models(State(gateway): State<Arc<Gateway>>) -> Json<ModelsResponse> {
    Json(models_response(&gateway.model_id))
}

/// Build the `/v1/models` body for `model_id`.
fn models_response(model_id: &str) -> ModelsResponse {
    ModelsResponse {
        object: "list".to_string(),
        data: vec![ModelInfo {
            id: model_id.to_string(),
            object: "model".to_string(),
            created: unix_secs(),
            owned_by: "llama-rs".to_string(),
        }],
    }
}

/// Run the worker role: load the checkpoint and serve `Peer.Generate`.
pub async fn run_worker(opts: RoleOptions<'_>) -> Result<(), Box<dyn std::error::Error>> {
    let model_id = model_id_of(opts.model_path);
    let context_window = worker_context_window(opts.context_window);
    let service = WorkerService::load(opts.model_path, context_window, &model_id, opts.use_gpu)?;

    let listener = tokio::net::TcpListener::bind((opts.host, opts.cfg.peer_port)).await?;
    let bound = listener.local_addr()?;
    // The worker serves no HTTP; this is its only startup line. `warn!` for the
    // same reason as the gateway's: visible past the default `warn` filter.
    tracing::warn!("llama-rs-server: worker peer listening on {}", bound);
    tonic::transport::Server::builder()
        .add_service(proto::peer_server::PeerServer::new(service))
        .serve_with_incoming(tonic::transport::server::TcpIncoming::from(listener))
        .await?;
    Ok(())
}

/// The gateway's loaded state: the router plus the served model's name. No
/// model weights live here — the router owns the tokenizer and chat metadata
/// and forwards token ids.
struct Gateway {
    router: Router,
    model_id: String,
}

impl Gateway {
    fn load(cfg: ClusterSection, model_path: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        // Only the GGUF's metadata is read: the tokenizer, chat template and
        // end-of-turn ids. Loading weights would defeat the gateway role.
        let gguf = GgufFile::open(model_path)?;
        let tokenizer = Tokenizer::from_gguf(&gguf)?;
        let template = ChatTemplate::detect(&gguf);
        let chat = crate::chat::ChatSetup::from_gguf(&gguf, &tokenizer);
        // `Router::new` refuses a non-gateway role, pipeline mode, and an empty
        // seed list, so the role's preconditions are enforced at the library
        // edge rather than duplicated here.
        let router = Router::new(cfg, tokenizer, template, chat)?;
        Ok(Self {
            router,
            model_id: model_id_of(model_path),
        })
    }
}

/// `POST /v1/chat/completions` for a gateway.
///
/// `stream: true` returns the OpenAI SSE framing the standalone server emits —
/// `data: {chunk}\n\n` for each `chat.completion.chunk`, then
/// `data: [DONE]\n\n` — reusing the server's own `chunk_event` framer so the two
/// cannot drift. `stream: false` drains the peer stream and returns one JSON
/// body. A mid-stream peer failure ends the SSE stream (the client already has a
/// 200); a failure before any peer work maps to 502.
///
/// The tool half of the OpenAI surface lives here too: a `tools` request is
/// shaped into `tool_calls` with `finish_reason: "tool_calls"` exactly as the
/// direct handler does, and (through the router) samples under the same JSON
/// grammar the direct handler applies.
async fn chat_completions(
    State(gateway): State<Arc<Gateway>>,
    Json(request): Json<ChatCompletionRequest>,
) -> Response {
    let created = unix_secs();
    let has_tools = request.tools.is_some();
    let forced = crate::server::forced_function(&request.tool_choice);
    // OpenAI semantics: only when the client asks does usage ride a separate
    // terminal chunk; otherwise it rides the finish chunk.
    let include_usage = request
        .stream_options
        .as_ref()
        .map(|o| o.include_usage)
        .unwrap_or(false);

    if request.stream {
        let stream = match gateway.router.chat(request).await {
            Ok(stream) => stream,
            Err(e) => return gateway_error(e),
        };
        return sse_response(
            gateway.model_id.clone(),
            created,
            stream,
            has_tools,
            forced,
            include_usage,
        );
    }

    match gateway.router.chat(request).await {
        Ok(stream) => match collect(stream).await {
            Ok(done) => {
                let (message, finish_reason) =
                    resolve_message(done.text, done.finish_reason, has_tools, forced.as_deref());
                Json(ChatCompletionResponse {
                    id: format!("chatcmpl-{created}"),
                    object: "chat.completion".to_string(),
                    created,
                    model: gateway.model_id.clone(),
                    choices: vec![ChatCompletionChoice {
                        index: 0,
                        message,
                        finish_reason,
                    }],
                    usage: Usage {
                        prompt_tokens: done.prompt_tokens,
                        completion_tokens: done.completion_tokens,
                        total_tokens: done.prompt_tokens + done.completion_tokens,
                    },
                })
                .into_response()
            }
            Err(e) => gateway_error(e),
        },
        Err(e) => gateway_error(e),
    }
}

/// Shape the terminal assistant message, mirroring the direct OpenAI handler: a
/// tools request whose output parses becomes `tool_calls` with empty content and
/// `finish_reason: "tool_calls"`; otherwise the text is the content and the
/// peer's finish reason stands.
fn resolve_message(
    text: String,
    finish_reason: String,
    has_tools: bool,
    forced: Option<&str>,
) -> (ChatMessage, String) {
    if has_tools && let Some(tool_calls) = crate::server::parse_tool_calls(&text, forced) {
        return (
            ChatMessage {
                role: ApiRole::Assistant,
                content: String::new(),
                tool_calls: Some(tool_calls),
                tool_call_id: None,
            },
            "tool_calls".to_string(),
        );
    }
    (
        ChatMessage {
            role: ApiRole::Assistant,
            content: text,
            tool_calls: None,
            tool_call_id: None,
        },
        finish_reason,
    )
}

/// Wrap a routed [`ChatStream`] as OpenAI SSE.
///
/// The stream opens with the `role: assistant` delta, then one content chunk per
/// [`ChatEvent::Delta`], a terminal finish chunk, the optional usage-only chunk
/// when `stream_options.include_usage` is set, and the `[DONE]` sentinel. A
/// mid-stream error cannot change the status (the response is already committed
/// as 200), so it is delivered as the spec's structured error event — a code and
/// the request id, never the peer's raw text — before the sentinel.
///
/// A `tools` request buffers its deltas and resolves them at the end exactly as
/// the direct streaming handler does: either a `tool_calls` finish chunk or the
/// whole text as one content delta.
#[allow(clippy::too_many_arguments)]
fn sse_response(
    model_id: String,
    created: u64,
    stream: ChatStream,
    has_tools: bool,
    forced: Option<String>,
    include_usage: bool,
) -> Response {
    let id = format!("chatcmpl-{created}");
    let state = SseState {
        id,
        model: model_id,
        created,
        stage: SseStage::Role,
        stream,
        has_tools,
        forced,
        include_usage,
        full_text: String::new(),
        queue: VecDeque::new(),
    };
    let sse = futures::stream::unfold(state, |mut state| async move {
        match state.stage {
            SseStage::Role => {
                state.stage = SseStage::Body;
                Some((
                    Ok::<Event, std::convert::Infallible>(crate::server::chunk_event(
                        &state.id,
                        &state.model,
                        state.created,
                        crate::server::ChatCompletionDelta {
                            role: Some(ApiRole::Assistant),
                            content: None,
                            tool_calls: None,
                        },
                        None,
                        None,
                    )),
                    state,
                ))
            }
            // Poll the peer until there is an event to emit. A tools delta is
            // buffered (not emitted) and the loop continues, so it cannot leak
            // as content ahead of the parsed `tool_calls`.
            SseStage::Body => loop {
                if let Some(event) = state.queue.pop_front() {
                    return Some((Ok(event), state));
                }
                match state.stream.next().await {
                    Some(Ok(ChatEvent::Delta(text))) => {
                        if state.has_tools {
                            state.full_text.push_str(&text);
                            continue;
                        }
                        let event = crate::server::chunk_event(
                            &state.id,
                            &state.model,
                            state.created,
                            crate::server::ChatCompletionDelta {
                                role: None,
                                content: Some(text),
                                tool_calls: None,
                            },
                            None,
                            None,
                        );
                        return Some((Ok(event), state));
                    }
                    Some(Ok(ChatEvent::Done {
                        finish_reason,
                        prompt_tokens,
                        completion_tokens,
                    })) => {
                        let usage = Usage {
                            prompt_tokens,
                            completion_tokens,
                            total_tokens: prompt_tokens + completion_tokens,
                        };
                        let (message, final_reason) = resolve_message(
                            std::mem::take(&mut state.full_text),
                            finish_reason,
                            state.has_tools,
                            state.forced.as_deref(),
                        );
                        let ChatMessage {
                            content,
                            tool_calls,
                            ..
                        } = message;
                        // A tools turn with no parsed call still shows its text;
                        // a parsed call carries no content, as in the direct
                        // handler.
                        if state.has_tools && !content.is_empty() {
                            state.queue.push_back(crate::server::chunk_event(
                                &state.id,
                                &state.model,
                                state.created,
                                crate::server::ChatCompletionDelta {
                                    role: None,
                                    content: Some(content),
                                    tool_calls: None,
                                },
                                None,
                                None,
                            ));
                        }
                        // With `include_usage` the finish chunk carries no usage
                        // and a separate usage-only chunk follows it; otherwise
                        // usage rides the finish chunk, matching the server.
                        let finish_usage = if state.include_usage {
                            None
                        } else {
                            Some(usage.clone())
                        };
                        state.queue.push_back(crate::server::chunk_event(
                            &state.id,
                            &state.model,
                            state.created,
                            crate::server::ChatCompletionDelta {
                                role: None,
                                content: None,
                                tool_calls,
                            },
                            Some(final_reason),
                            finish_usage,
                        ));
                        if state.include_usage {
                            state.queue.push_back(crate::server::chunk_event(
                                &state.id,
                                &state.model,
                                state.created,
                                crate::server::ChatCompletionDelta {
                                    role: None,
                                    content: None,
                                    tool_calls: None,
                                },
                                None,
                                Some(usage),
                            ));
                        }
                        state.stage = SseStage::Draining;
                        return Some((
                            Ok(state.queue.pop_front().expect("queued a finish chunk")),
                            state,
                        ));
                    }
                    // A mid-stream error or a stream without a Done event: the
                    // response is already committed as 200, so emit the
                    // structured error event (code + request id, no peer text)
                    // and then the sentinel.
                    // A peer's client error mid-stream (a grammar dead end
                    // after some tokens) is still the client's, not an
                    // outage: say so, with the locally defined message.
                    Some(Err(ClusterError::Status(s)))
                        if s.code() == tonic::Code::InvalidArgument =>
                    {
                        state.queue.push_back(sse_error_event_typed(
                            &state.id,
                            "invalid_request_error",
                            "invalid_request",
                            crate::cluster::client_errors::local_message(&s),
                        ));
                        state.stage = SseStage::Draining;
                        return Some((
                            Ok(state.queue.pop_front().expect("queued an error event")),
                            state,
                        ));
                    }
                    Some(Err(_)) | None => {
                        state.queue.push_back(sse_error_event(
                            &state.id,
                            "upstream_unavailable",
                            "the upstream peer failed before completing the request",
                        ));
                        state.stage = SseStage::Draining;
                        return Some((
                            Ok(state.queue.pop_front().expect("queued an error event")),
                            state,
                        ));
                    }
                }
            },
            SseStage::Draining => {
                if let Some(event) = state.queue.pop_front() {
                    Some((Ok(event), state))
                } else {
                    state.stage = SseStage::Ended;
                    Some((Ok(Event::default().data("[DONE]")), state))
                }
            }
            SseStage::Ended => None,
        }
    });
    Sse::new(sse)
        .keep_alive(KeepAlive::default())
        .into_response()
}

/// A structured SSE error event: a stable code and the request id, never the
/// peer's raw status text (which could carry another request's output).
fn sse_error_event(id: &str, code: &str, message: &str) -> Event {
    sse_error_event_typed(id, "server_error", code, message)
}

/// [`sse_error_event`] with an explicit OpenAI error `type`.
fn sse_error_event_typed(id: &str, error_type: &str, code: &str, message: &str) -> Event {
    let payload = serde_json::json!({
        "id": id,
        "error": {
            "message": message,
            "type": error_type,
            "code": code,
        },
    });
    Event::default().data(payload.to_string())
}

/// SSE emission phases, mirroring the standalone server's framing.
enum SseStage {
    /// Leading `role: assistant` delta.
    Role,
    /// Content deltas and the terminal chunk(s).
    Body,
    /// Emit any queued terminal events (usage chunk, error event) one by one.
    Draining,
    /// Stream exhausted.
    Ended,
}

/// State threaded through the SSE `unfold`.
struct SseState {
    id: String,
    model: String,
    created: u64,
    stage: SseStage,
    stream: ChatStream,
    /// Whether the request is a tools request (buffer, then resolve).
    has_tools: bool,
    /// The function name `tool_choice` forces, if any.
    forced: Option<String>,
    /// `stream_options.include_usage`: split usage into its own terminal chunk.
    include_usage: bool,
    /// Buffered content for a tools turn.
    full_text: String,
    /// Terminal events queued for the `Draining` stage.
    queue: VecDeque<Event>,
}

/// A drained routed completion.
struct Completion {
    text: String,
    finish_reason: String,
    prompt_tokens: usize,
    completion_tokens: usize,
}

/// Drain a routed token stream into the text and usage the OpenAI body needs.
///
/// A stream that ends without a `Done` event is an error rather than an empty
/// success: the peer failed silently, and returning 200 with no completion
/// would hide it.
async fn collect(mut stream: ChatStream) -> Result<Completion, ClusterError> {
    let mut text = String::new();
    while let Some(event) = stream.next().await {
        match event? {
            ChatEvent::Delta(delta) => text.push_str(&delta),
            ChatEvent::Done {
                finish_reason,
                prompt_tokens,
                completion_tokens,
            } => {
                return Ok(Completion {
                    // The router already trims each delta at the boundaries;
                    // this trims the assembled text, matching `collect_text`.
                    text: text.trim().to_string(),
                    finish_reason,
                    prompt_tokens,
                    completion_tokens,
                });
            }
        }
    }
    Err(ClusterError::Status(Status::internal(
        "the peer ended the stream without a completion event",
    )))
}

/// Map a routed failure onto an HTTP status.
///
/// An `InvalidArgument` — decided by the router (an empty or untokenizable
/// prompt) or by the peer (a prompt over its context, a grammar that does
/// not parse or admits no token) — is the client's fault, so it is a 400.
/// Its body is the locally defined
/// [`client_errors`](crate::cluster::client_errors) message for the stable
/// code the status carries in its details (`Kind::status` builds it; a
/// status without a known code gets the generic message), never the
/// status text. Every
/// other failure is downstream (an unreachable seed, a peer status, a
/// transport error) and is a bad gateway; its body carries a stable code,
/// never the peer's raw status text, which could carry another request's
/// output.
fn gateway_error(e: ClusterError) -> Response {
    match &e {
        ClusterError::Status(s) if s.code() == tonic::Code::InvalidArgument => (
            axum::http::StatusCode::BAD_REQUEST,
            Json(ErrorResponse::new(
                crate::cluster::client_errors::local_message(s),
                "invalid_request_error",
            )),
        )
            .into_response(),
        _ => {
            let mut body = ErrorResponse::new(
                "the upstream peer failed to serve the request",
                "server_error",
            );
            body.error.code = Some("upstream_unavailable".to_string());
            (axum::http::StatusCode::BAD_GATEWAY, Json(body)).into_response()
        }
    }
}

fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    use axum::body::Body;
    use axum::body::to_bytes;
    use axum::extract::State;
    use axum::http::Request;
    use axum::http::StatusCode;
    use tokio::net::TcpListener;
    use tower::ServiceExt;

    use crate::cluster::config::{ClusterSection, Mode, Role, Secret};
    use crate::cluster::proto::peer_server::PeerServer;
    use crate::cluster::{ChatEvent, ChatStream, ClusterError, Router, WorkerService};

    use super::{Gateway, chat_completions};

    fn tiny_qwen4exp_model() -> (tempfile::TempDir, PathBuf) {
        use crate::model::qwen4exp::tests::write_qwen4exp_model_gguf_for_chat as write_qwen4exp_model_gguf;
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("tiny_qwen4exp.gguf");
        write_qwen4exp_model_gguf(&path, 8, 1, 2);
        (dir, path)
    }

    async fn spawn_in_process_worker(path: &Path) -> String {
        spawn_in_process_worker_ctx(path, 64).await
    }

    async fn spawn_in_process_worker_ctx(path: &Path, ctx: usize) -> String {
        let svc = WorkerService::load(path, Some(ctx), "tiny-qwen4exp", false).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            tonic::transport::Server::builder()
                .add_service(PeerServer::new(svc))
                .serve_with_incoming(tonic::transport::server::TcpIncoming::from(listener))
                .await
                .unwrap();
        });
        addr.to_string()
    }

    /// A gateway whose peer is an in-process worker, built through the real
    /// `Gateway::load` path (metadata-only GGUF read + `Router::new`).
    async fn gateway_for(path: &Path, addr: &str) -> Arc<Gateway> {
        let section = ClusterSection {
            role: Role::Gateway,
            mode: Mode::Replica,
            secret: Secret::from_bytes(b"in-process-test-secret"),
            seeds: vec![addr.to_string()],
            peer_port: 0,
        };
        let gguf = crate::gguf::GgufFile::open(path).expect("fixture must open");
        let tokenizer = crate::tokenizer::Tokenizer::from_gguf(&gguf).expect("must tokenize");
        let template = crate::engine::ChatTemplate::detect(&gguf);
        let chat = crate::chat::ChatSetup::from_gguf(&gguf, &tokenizer);
        let router = Router::new(section, tokenizer, template, chat).unwrap();
        Arc::new(Gateway {
            router,
            model_id: "tiny-qwen4exp".to_string(),
        })
    }

    async fn post_chat(gateway: Arc<Gateway>, body: &str) -> (StatusCode, String) {
        let req: crate::server::ChatCompletionRequest = serde_json::from_str(body).unwrap();
        let response = chat_completions(State(gateway), axum::Json(req)).await;
        let status = response.status();
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        (status, String::from_utf8_lossy(&bytes).into_owned())
    }

    /// `GET /v1/models` lists the single model the cluster serves, in the same
    /// shape as the standalone server, so OpenAI clients can discover it.
    #[tokio::test(flavor = "multi_thread")]
    async fn models_lists_the_served_model() {
        let (_dir, path) = tiny_qwen4exp_model();
        let addr = spawn_in_process_worker(&path).await;
        let gateway = gateway_for(&path, &addr).await;
        let app = super::gateway_app(gateway);

        let request = Request::builder()
            .uri("/v1/models")
            .body(Body::empty())
            .unwrap();
        let response = app.oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);

        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["object"], "list");
        assert_eq!(body["data"][0]["id"], "tiny-qwen4exp");
        assert_eq!(body["data"][0]["object"], "model");
        assert_eq!(body["data"][0]["owned_by"], "llama-rs");
    }

    /// `stream: true` yields the server's SSE framing: `data: ` events ending
    /// with `data: [DONE]`, and the events are `chat.completion.chunk` objects.
    #[tokio::test(flavor = "multi_thread")]
    async fn streaming_chat_returns_openai_sse_framing() {
        let (_dir, path) = tiny_qwen4exp_model();
        let addr = spawn_in_process_worker(&path).await;
        let gateway = gateway_for(&path, &addr).await;

        let (status, body) = post_chat(
            gateway,
            r#"{"model":"tiny","messages":[{"role":"user","content":"hello"}],"max_tokens":8,"temperature":0.0,"stream":true}"#,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert!(
            body.contains("data: "),
            "SSE events must be `data: ` framed, got:\n{body}"
        );
        assert!(
            body.contains("chat.completion.chunk"),
            "chunks must be OpenAI chat.completion.chunk objects, got:\n{body}"
        );
        assert!(
            body.trim_end().ends_with("data: [DONE]"),
            "the stream must end with the [DONE] sentinel, got:\n{body}"
        );
    }

    /// `stream: false` (the default) still returns one JSON body, unchanged.
    #[tokio::test(flavor = "multi_thread")]
    async fn non_streaming_chat_still_returns_json() {
        let (_dir, path) = tiny_qwen4exp_model();
        let addr = spawn_in_process_worker(&path).await;
        let gateway = gateway_for(&path, &addr).await;

        let (status, body) = post_chat(
            gateway,
            r#"{"model":"tiny","messages":[{"role":"user","content":"hello"}],"max_tokens":8,"temperature":0.0}"#,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert!(
            body.contains("\"chat.completion\""),
            "the non-streaming body must stay a chat.completion JSON object, got:\n{body}"
        );
        assert!(
            !body.contains("data: "),
            "a non-streaming response must not be SSE-framed, got:\n{body}"
        );
    }

    /// A peer failure that arrives mid-stream must close the SSE exactly once.
    /// The error arm used to advance to `Sentinel`, whose own arm then emitted
    /// a second `data: [DONE]` on the next poll.
    #[tokio::test]
    async fn a_mid_stream_error_emits_the_done_sentinel_exactly_once() {
        let (tx, rx) = tokio::sync::mpsc::channel(4);
        tx.send(Ok(ChatEvent::Delta("hi".to_string())))
            .await
            .unwrap();
        tx.send(Err(ClusterError::Status(tonic::Status::internal(
            "peer died",
        ))))
        .await
        .unwrap();
        drop(tx);

        let response = super::sse_response(
            "tiny".to_string(),
            0,
            ChatStream::from_receiver(rx),
            false,
            None,
            false,
        );
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let body = String::from_utf8_lossy(&body);
        assert_eq!(
            body.matches("data: [DONE]").count(),
            1,
            "a mid-stream error must close the SSE with exactly one sentinel, got:\n{body}"
        );
    }

    /// A fault the gateway decides before any peer work (an invalid request)
    /// is the client's and maps to 400; a downstream peer or transport failure
    /// stays a 502.
    #[test]
    fn gateway_error_maps_client_faults_to_400_and_peer_faults_to_502() {
        let status = |e: ClusterError| super::gateway_error(e).status();
        assert_eq!(
            status(ClusterError::Status(tonic::Status::invalid_argument(
                "the request rendered to an empty prompt",
            ))),
            StatusCode::BAD_REQUEST,
        );
        assert_eq!(
            status(ClusterError::Status(tonic::Status::internal("peer died"))),
            StatusCode::BAD_GATEWAY,
        );
        assert_eq!(
            status(ClusterError::InvalidAddress {
                addr: "10.0.0.2:50060".to_string(),
                reason: "bad".to_string(),
            }),
            StatusCode::BAD_GATEWAY,
        );
    }

    /// The 502 body must not echo the peer's raw status text (it can carry
    /// another request's output); a stable code is the client-facing detail.
    #[tokio::test]
    async fn a_bad_gateway_body_carries_a_code_and_no_peer_text() {
        let response = super::gateway_error(ClusterError::Status(tonic::Status::internal(
            "SECRET peer output",
        )));
        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["error"]["code"], "upstream_unavailable");
        assert!(
            !body.to_string().contains("SECRET"),
            "the peer's raw text must not cross into a 502 body:\n{body}"
        );
    }

    /// The `--ctx-len` flag/config default is `0`, which must mean "unset" so
    /// the worker inherits the engine's memory-derived auto-sizing instead of
    /// taking the model's full advertised context with no memory bound.
    #[test]
    fn an_unset_context_window_maps_to_auto_sizing() {
        assert_eq!(
            super::worker_context_window(0),
            None,
            "0 (unset) must become `None` so the engine auto-sizes"
        );
        assert_eq!(super::worker_context_window(4096), Some(4096));
    }

    /// A pre-first-token peer failure leaves the SSE as a 200, so it must be
    /// delivered as the spec's structured error event (code + request id) and
    /// never the peer's raw text.
    #[tokio::test]
    async fn a_pre_first_token_error_emits_a_structured_error_event() {
        let (tx, rx) = tokio::sync::mpsc::channel(4);
        tx.send(Err(ClusterError::Status(tonic::Status::internal(
            "SECRET peer output",
        ))))
        .await
        .unwrap();
        drop(tx);

        let response = super::sse_response(
            "tiny".to_string(),
            7,
            ChatStream::from_receiver(rx),
            false,
            None,
            false,
        );
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let body = String::from_utf8_lossy(&body);
        assert!(
            body.contains("\"code\":\"upstream_unavailable\""),
            "the error event must carry a code:\n{body}"
        );
        assert!(
            body.contains("\"id\":\"chatcmpl-7\""),
            "the error event must carry the request id:\n{body}"
        );
        assert!(
            !body.contains("SECRET peer output"),
            "the peer's raw text must not cross into the SSE error event:\n{body}"
        );
        assert!(
            body.trim_end().ends_with("data: [DONE]"),
            "the error event must come before the sentinel:\n{body}"
        );
    }

    /// `stream_options.include_usage` must split usage into its own terminal
    /// chunk with empty `choices`, exactly as the direct server does, instead of
    /// always riding it on the finish chunk.
    #[tokio::test]
    async fn include_usage_emits_a_terminal_usage_only_chunk() {
        let (tx, rx) = tokio::sync::mpsc::channel(4);
        tx.send(Ok(ChatEvent::Delta("hi".to_string())))
            .await
            .unwrap();
        tx.send(Ok(ChatEvent::Done {
            finish_reason: "stop".to_string(),
            prompt_tokens: 5,
            completion_tokens: 2,
        }))
        .await
        .unwrap();
        drop(tx);

        let response = super::sse_response(
            "tiny".to_string(),
            0,
            ChatStream::from_receiver(rx),
            false,
            None,
            true,
        );
        let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        let body = String::from_utf8_lossy(&body);
        assert!(
            body.contains("\"choices\":[]"),
            "include_usage must emit a usage-only chunk with empty choices:\n{body}"
        );
        assert!(
            body.contains("\"completion_tokens\":2"),
            "the usage-only chunk must carry the usage:\n{body}"
        );
        assert_eq!(
            body.matches("\"usage\":{").count(),
            1,
            "usage must appear on exactly one chunk:\n{body}"
        );
    }

    /// Build the direct server's JSON response for a request, so a routed
    /// request can be compared against the shipped handler rather than a
    /// re-creation of it.
    async fn direct_chat_json(
        path: &Path,
        req: crate::server::ChatCompletionRequest,
    ) -> serde_json::Value {
        let state = crate::server::build_app_state(&crate::server::ServerConfig {
            model_path: path.to_string_lossy().into_owned(),
            ..Default::default()
        })
        .expect("the fixture must load into a direct server state");
        let response =
            crate::server::handlers_chat_completions(State(state), axum::Json(req)).await;
        let bytes = to_bytes(response.into_body(), usize::MAX).await.unwrap();
        serde_json::from_slice(&bytes).expect("the direct handler must return JSON")
    }

    /// The tiny checkpoint with JSON pieces in its vocabulary, so a tools
    /// turn can produce a JSON document.
    fn tiny_qwen4exp_json_model() -> (tempfile::TempDir, PathBuf) {
        use crate::model::qwen4exp::tests::write_qwen4exp_model_gguf_for_json_chat;
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("tiny_qwen4exp_json.gguf");
        write_qwen4exp_model_gguf_for_json_chat(&path, 8, 1, 2);
        (dir, path)
    }

    const TOOLS_BODY: &str = r#"{"model":"tiny","messages":[{"role":"user","content":"What is the weather in Paris?"}],"max_tokens":16,"temperature":0.0,"tools":[{"type":"function","function":{"name":"get_weather","description":"Get the weather for a city","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]}"#;

    /// The gateway owns the tool half of the OpenAI surface: a `tools` request
    /// must constrain sampling (same JSON grammar as the direct handler),
    /// parse the output, and set the message, `finish_reason` and usage
    /// identically.
    #[tokio::test(flavor = "multi_thread")]
    async fn gateway_tools_request_matches_the_direct_server() {
        let (_dir, path) = tiny_qwen4exp_json_model();
        let addr = spawn_in_process_worker_ctx(&path, 512).await;
        let gateway = gateway_for(&path, &addr).await;

        let (status, got) = post_chat(gateway, TOOLS_BODY).await;
        assert_eq!(status, StatusCode::OK, "{got}");
        let got: serde_json::Value = serde_json::from_str(&got).unwrap();

        let req: crate::server::ChatCompletionRequest = serde_json::from_str(TOOLS_BODY).unwrap();
        let direct = direct_chat_json(&path, req).await;

        assert_eq!(
            got["choices"][0]["message"], direct["choices"][0]["message"],
            "the routed tools message must match the direct handler"
        );
        assert_eq!(
            got["choices"][0]["finish_reason"],
            direct["choices"][0]["finish_reason"]
        );
        assert_eq!(got["usage"], direct["usage"]);
    }

    /// Over a vocabulary that cannot start a JSON document, the tools
    /// grammar admits no token: both paths refuse with a client error naming
    /// the grammar dead end, never emitting a forbidden token, and the
    /// gateway does not report it as a peer outage.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_tools_grammar_dead_end_is_a_client_error_on_both_paths() {
        let (_dir, path) = tiny_qwen4exp_model();
        let addr = spawn_in_process_worker(&path).await;
        let gateway = gateway_for(&path, &addr).await;

        let (status, got) = post_chat(gateway, TOOLS_BODY).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{got}");
        assert!(got.contains("grammar admits no next token"), "{got}");

        let req: crate::server::ChatCompletionRequest = serde_json::from_str(TOOLS_BODY).unwrap();
        let direct = direct_chat_json(&path, req).await;
        assert_eq!(direct["error"]["type"], "invalid_request_error", "{direct}");
        let message = direct["error"]["message"].as_str().unwrap_or_default();
        assert!(message.contains("grammar admits no next token"), "{direct}");
    }
}
