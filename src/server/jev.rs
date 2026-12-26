//! Jev-compatible `POST /v1/systemone` serving (`llama-rs-server --jev`).
//!
//! In Jev mode the server hosts a single [`JevRuntime`] and exposes only the
//! classification route plus `/health`; none of the chat, completion or
//! embedding routes are registered.
//!
//! One request runs at a time on the runtime. Up to
//! [`JevState::max_waiting`] more wait for it; beyond that a request is
//! refused at once with `503` and an `overloaded_error` envelope. A request
//! whose client disconnects stops before its next question, or, while still
//! waiting, leaves the queue and frees its slot.

use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use axum::Json;
use axum::Router;
use axum::body::Bytes;
use axum::extract::rejection::BytesRejection;
use axum::extract::{DefaultBodyLimit, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use serde_json::json;

use crate::jev::JevError;
use crate::jev::protocol::{error_body, parse_request};
use crate::jev::runtime::{JevLoadOptions, JevRuntime};

use super::api::ServerConfig;

/// Context length used when neither `--ctx-len` nor
/// `[generation].max_context_len` is set.
pub const DEFAULT_JEV_CTX: usize = 2048;

/// Requests allowed to wait behind the running one when neither
/// `--max-queue-depth` nor `[server].jev_max_queue_depth` sets it.
pub use crate::config::DEFAULT_JEV_QUEUE_DEPTH;

/// Largest accepted request body. The validated limits are 128 000
/// characters each for `state` and `questions`; the worst valid spelling is
/// every character a non-BMP one written as an escaped surrogate pair
/// (`\uD83D\uDE00`, 12 bytes), about 3.1 MB for both fields. 4 MiB leaves
/// room for that plus keys and whitespace, so nothing the validation would
/// accept is refused here, while anything absurd is refused before it is
/// buffered.
pub const JEV_MAX_BODY_BYTES: usize = 4 * 1024 * 1024;

/// Shared state for the Jev router.
pub struct JevState {
    /// The loaded runtime. Inference mutates it, so requests serialize on it.
    /// Requests take [`Self::turn`] first, so this lock is never contended;
    /// it stays a std mutex for its poison flag, which `/health` reports.
    pub runtime: Mutex<JevRuntime>,
    /// One permit: the right to run next. Tokio's semaphore hands permits out
    /// in arrival order, and a waiter whose client disconnects leaves the
    /// queue as soon as its handler future is dropped.
    turn: Arc<tokio::sync::Semaphore>,
    /// Model id reported by `/health`, kept outside the mutex so a health
    /// probe never waits behind (or is blocked by) a running request.
    pub model_id: String,
    /// Requests allowed to wait while one runs.
    pub max_waiting: usize,
    /// Requests admitted and not yet finished (running plus waiting).
    in_system: AtomicUsize,
}

impl JevState {
    /// Wrap a loaded runtime, allowing `max_waiting` requests to queue
    /// behind the one in flight.
    pub fn new(runtime: JevRuntime, max_waiting: usize) -> Self {
        Self {
            model_id: runtime.model_id().to_string(),
            runtime: Mutex::new(runtime),
            turn: Arc::new(tokio::sync::Semaphore::new(1)),
            max_waiting,
            in_system: AtomicUsize::new(0),
        }
    }

    /// Requests admitted and not yet finished (running plus waiting).
    pub fn in_flight(&self) -> usize {
        self.in_system.load(Ordering::Acquire)
    }

    /// Admit one request, or `None` when one is running and `max_waiting`
    /// are already waiting.
    fn try_admit(self: &Arc<Self>) -> Option<Admission> {
        let capacity = self.max_waiting.saturating_add(1);
        self.in_system
            .try_update(Ordering::AcqRel, Ordering::Acquire, |n| {
                (n < capacity).then_some(n + 1)
            })
            .ok()?;
        Some(Admission(Arc::clone(self)))
    }
}

/// One admitted request; releases its place when dropped. While the request
/// waits for its turn the handler owns it, so a disconnect frees the place at
/// once; once running it moves into the blocking task, so the place is held
/// until inference really ends, not merely until the client goes away.
struct Admission(Arc<JevState>);

impl Drop for Admission {
    fn drop(&mut self) {
        self.0.in_system.fetch_sub(1, Ordering::AcqRel);
    }
}

use super::handlers::CancelOnDrop;

fn error_response(
    status: StatusCode,
    error_type: &str,
    message: &str,
    param: Option<&str>,
) -> Response {
    (status, Json(error_body(message, error_type, param))).into_response()
}

/// `POST /v1/systemone`. The body is read as raw bytes so that `Content-Type`
/// and `Authorization` are never consulted.
async fn systemone(
    State(state): State<Arc<JevState>>,
    headers: HeaderMap,
    body: Result<Bytes, BytesRejection>,
) -> Response {
    // A browser always sends `Origin` on a cross-origin POST, including the
    // "simple" `text/plain` one that skips the CORS preflight; the API
    // clients this serves do not. Refusing it keeps a web page from
    // occupying the single inference slot from the operator's browser.
    if headers.contains_key(header::ORIGIN) {
        return error_response(
            StatusCode::FORBIDDEN,
            "permission_error",
            "browser-originated requests are not accepted",
            None,
        );
    }
    let body = match body {
        Ok(body) => body,
        Err(rejection) => {
            let status = rejection.status();
            let message = if status == StatusCode::PAYLOAD_TOO_LARGE {
                format!("request body exceeds {JEV_MAX_BODY_BYTES} bytes")
            } else {
                rejection.body_text()
            };
            return error_response(status, "invalid_request_error", &message, None);
        }
    };
    // Admission first: a request about to be refused as overloaded does not
    // pay for validating a body of up to `JEV_MAX_BODY_BYTES`.
    let Some(admission) = state.try_admit() else {
        return error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "overloaded_error",
            &format!(
                "server overloaded: one request running and {} waiting; retry later",
                state.max_waiting
            ),
            None,
        );
    };
    // Validation is several JSON passes over the body: off the async
    // runtime's worker threads. The admission travels with the parse and
    // comes back with its result, so a client that disconnects mid-parse
    // still holds its place until the parse ends (the queue counts work the
    // blocking pool is actually doing).
    let parsed = tokio::task::spawn_blocking(move || (parse_request(&body), admission)).await;
    let (request, admission) = match parsed {
        Ok((Ok(request), admission)) => (request, admission),
        Ok((Err(e), _admission)) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                &e.message,
                e.param.as_deref(),
            );
        }
        Err(e) => {
            tracing::error!("systemone request validation task failed: {e}");
            return error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "request validation failed",
                None,
            );
        }
    };
    // Wait for our turn in arrival order. If the client disconnects here,
    // this future is dropped together with `admission`, freeing the slot.
    let Ok(turn) = Arc::clone(&state.turn).acquire_owned().await else {
        // The semaphore is never closed.
        return error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "server_error",
            "request queue closed",
            None,
        );
    };
    let cancelled = Arc::new(AtomicBool::new(false));
    let _cancel_on_drop = CancelOnDrop(Arc::clone(&cancelled));
    let joined = tokio::task::spawn_blocking(move || {
        let admission = admission;
        let _turn = turn;
        let is_cancelled = || cancelled.load(Ordering::Acquire);
        let state = &admission.0;
        let (mut runtime, recovered) = match state.runtime.lock() {
            Ok(guard) => (guard, false),
            Err(poisoned) => {
                // A previous request panicked mid-inference. Every request
                // resets its per-call state first (the CPU context or the
                // GPU engine), so the runtime itself is still sound.
                tracing::warn!("Jev runtime lock was poisoned by a panic; recovering");
                (poisoned.into_inner(), true)
            }
        };
        let passes_before = runtime.forward_passes();
        let result = if is_cancelled() {
            Err(JevError::Cancelled)
        } else {
            runtime.decide_with_cancel(&request, &is_cancelled)
        };
        // The panic is behind us only once the encoder has run again and
        // returned, whatever the request's outcome (a later question's
        // client error or a cancellation still counts); a request rejected
        // before any forward pass proves nothing, so the poison stays.
        let encoder_ran = runtime.forward_passes() > passes_before;
        drop(runtime);
        if recovered && encoder_ran {
            state.runtime.clear_poison();
        }
        result
    })
    .await;
    match joined {
        Ok(Ok(response)) => (
            StatusCode::OK,
            [(header::CONTENT_TYPE, "application/json")],
            response.to_json_bytes(),
        )
            .into_response(),
        Ok(Err(JevError::InvalidRequest(e))) => error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            &e.message,
            e.param.as_deref(),
        ),
        Ok(Err(JevError::Cancelled)) => error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "server_error",
            "request cancelled",
            None,
        ),
        // The detail (a device error, a path) stays in the server log; the
        // client gets a fixed message, never engine internals.
        Ok(Err(e)) => {
            tracing::error!("systemone inference failed: {e}");
            error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "inference failed",
                None,
            )
        }
        Err(e) => {
            tracing::error!("systemone task failed: {e}");
            error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "inference task failed",
                None,
            )
        }
    }
}

/// `GET /health`. Never takes the runtime lock: `200 {"status":"ok"}`
/// normally, `503 {"status":"error"}` once a panic has poisoned the runtime
/// and no request has completed since.
async fn health(State(state): State<Arc<JevState>>) -> Response {
    if state.runtime.is_poisoned() {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({
                "status": "error",
                "model": state.model_id,
                "error": "the runtime panicked during a request; the next request whose forward pass completes clears this"
            })),
        )
            .into_response();
    }
    Json(json!({"status": "ok", "model": state.model_id})).into_response()
}

/// Build the Jev-only router: `POST /v1/systemone` and `GET /health`, with a
/// [`JEV_MAX_BODY_BYTES`] body limit.
pub fn build_jev_router(state: Arc<JevState>) -> Router {
    Router::new()
        .route("/v1/systemone", post(systemone))
        .route("/health", get(health))
        .layer(DefaultBodyLimit::max(JEV_MAX_BODY_BYTES))
        .with_state(state)
}

/// Runtime load options for `config`: `use_gpu`, and `max_context_len`
/// (0 = [`DEFAULT_JEV_CTX`]).
pub fn jev_load_options(config: &ServerConfig) -> JevLoadOptions {
    JevLoadOptions {
        use_gpu: config.use_gpu,
        max_seq_len: if config.max_context_len == 0 {
            DEFAULT_JEV_CTX
        } else {
            config.max_context_len
        },
        show_progress: false,
    }
}

/// Load (downloading if needed) the Jev model off the async runtime and wrap
/// it for serving with `max_waiting` queued requests.
pub async fn load_jev_state(
    source: String,
    opts: JevLoadOptions,
    max_waiting: usize,
) -> Result<Arc<JevState>, Box<dyn std::error::Error>> {
    let runtime = tokio::task::spawn_blocking(move || JevRuntime::load(&source, &opts)).await??;
    Ok(Arc::new(JevState::new(runtime, max_waiting)))
}

/// Resolve `config.host:config.port` to a socket address. Hostnames
/// (`localhost`) and bare IPv6 literals (`::1`) are accepted. Callers
/// resolve before the (minutes-long) model load, so a bad `--host` fails
/// at once; the socket itself is bound only after the load, so no client
/// connects to a half-ready server.
pub async fn resolve_jev_addr(
    config: &ServerConfig,
) -> Result<SocketAddr, Box<dyn std::error::Error>> {
    let host = config.host.trim_start_matches('[').trim_end_matches(']');
    let addrs: Vec<SocketAddr> = tokio::net::lookup_host((host, config.port))
        .await
        .map_err(|e| format!("cannot resolve --host {}:{}: {e}", config.host, config.port))?
        .collect();
    // One socket is bound. A name with both families (`localhost` usually
    // resolves to `::1` first) binds its IPv4 address, which clients and
    // health checks probing `127.0.0.1` reach; pass an IPv6 literal to
    // serve IPv6.
    let chosen = addrs
        .iter()
        .find(|a| a.is_ipv4())
        .or_else(|| addrs.first())
        .copied()
        .ok_or_else(|| format!("--host {} resolves to no address", config.host))?;
    if addrs.len() > 1 {
        tracing::info!(
            target: crate::logging::STARTUP_TARGET,
            "--host {} resolves to {} addresses; binding {chosen}",
            config.host,
            addrs.len()
        );
    }
    Ok(chosen)
}

/// Bind `addr` (from [`resolve_jev_addr`]) and serve `state` until the
/// process ends. `on_listening` runs once the socket is bound.
pub async fn serve_jev_at(
    state: Arc<JevState>,
    addr: SocketAddr,
    on_listening: impl FnOnce(SocketAddr),
) -> Result<(), Box<dyn std::error::Error>> {
    // No CORS layer: the classifier serves server-side API clients, and a
    // permissive policy would let any page in the operator's browser call
    // this localhost server and read its answers (see `systemone`'s
    // `Origin` refusal for requests a browser sends without a preflight).
    let app = build_jev_router(state);
    let listener = tokio::net::TcpListener::bind(addr).await?;
    let bound = listener.local_addr()?;
    // The caller logs the milestone (`run_jev_server_with` on the startup
    // target), so it is reported once.
    on_listening(bound);
    axum::serve(listener, app).await?;
    Ok(())
}

/// The Jev wait queue depth for `config`: `jev_max_queue_depth`, `None`
/// meaning [`DEFAULT_JEV_QUEUE_DEPTH`] (see
/// [`crate::config::jev_queue_depth_or_default`]).
pub fn jev_queue_depth(config: &ServerConfig) -> usize {
    crate::config::jev_queue_depth_or_default(config.jev_max_queue_depth)
}

/// Load the Jev model and serve it until the process ends.
///
/// The model loads inside `spawn_blocking` before the listener binds, so a
/// bad model fails fast and a client never connects to a half-ready server.
/// `config.jev_max_queue_depth` is the number of requests allowed to wait
/// (`None` = [`DEFAULT_JEV_QUEUE_DEPTH`], `0` = none); the chat queue's
/// `max_queue_depth` is not used. The `llama-rs-server` binary resolves it
/// from `--max-queue-depth`, then `[server].jev_max_queue_depth`.
pub async fn run_jev_server(
    source: String,
    config: &ServerConfig,
) -> Result<(), Box<dyn std::error::Error>> {
    run_jev_server_with(source, config, false).await
}

/// [`run_jev_server`] with per-file download progress optionally shown. The
/// one Jev startup sequence (the `llama-rs-server --jev` binary uses it too):
/// resolve `--host` before the long load so a bad address fails at once,
/// load, then bind and serve; each milestone is logged on the
/// [`crate::logging::STARTUP_TARGET`], which the default filter shows.
pub async fn run_jev_server_with(
    source: String,
    config: &ServerConfig,
    show_progress: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    use crate::logging::STARTUP_TARGET;
    let addr = resolve_jev_addr(config).await?;
    let mut opts = jev_load_options(config);
    opts.show_progress = show_progress;
    let max_waiting = jev_queue_depth(config);
    let local = std::path::Path::new(&source).is_dir();
    tracing::info!(
        target: STARTUP_TARGET,
        "Jev: loading {}{} on {} (requested context {})",
        source,
        if local {
            ""
        } else {
            " (downloading from Hugging Face unless cached)"
        },
        if config.use_gpu { "GPU" } else { "CPU" },
        opts.max_seq_len
    );
    let start = Instant::now();
    let state = load_jev_state(source, opts, max_waiting).await?;
    tracing::info!(
        target: STARTUP_TARGET,
        "Jev: model {} loaded in {:.1}s",
        state.model_id,
        start.elapsed().as_secs_f64()
    );
    serve_jev_at(state, addr, |addr| {
        tracing::info!(
            target: STARTUP_TARGET,
            "Jev: listening on http://{addr} (POST /v1/systemone, GET /health; up to \
             {max_waiting} queued requests)"
        );
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::Body;
    use axum::http::Request;
    use serde_json::Value;
    use tower::ServiceExt;

    fn app() -> Router {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/qwen35/hf_reference");
        let runtime = JevRuntime::load_dir(
            &dir,
            &JevLoadOptions {
                use_gpu: false,
                max_seq_len: 2048,
                show_progress: false,
            },
        )
        .expect("load fixture");
        build_jev_router(Arc::new(JevState::new(runtime, DEFAULT_JEV_QUEUE_DEPTH)))
    }

    async fn send(
        path: &str,
        content_type: Option<&str>,
        auth: Option<&str>,
        body: String,
    ) -> (StatusCode, Value) {
        let mut req = Request::builder().method("POST").uri(path);
        if let Some(ct) = content_type {
            req = req.header("content-type", ct);
        }
        if let Some(a) = auth {
            req = req.header("authorization", a);
        }
        let resp = app()
            .oneshot(req.body(Body::from(body)).expect("request"))
            .await
            .expect("response");
        let status = resp.status();
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .expect("body");
        let value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
        (status, value)
    }

    fn scaramucci() -> Value {
        json!({
            "model": "jev-1.13.0",
            "state": {"range": {"start": "2017-07-21", "end": "2017-07-31"}, "range_days": 11},
            "questions": {"is_scaramucci": {
                "type": "noul",
                "instructions": "Is the date range at least 1 Scaramucci long?",
                "criteria": {"true": "at least 11 days", "false": "shorter than 11 days"}
            }}
        })
    }

    #[tokio::test]
    async fn systemone_scaramucci_request_200_both_shapes() {
        let (status, v) = send(
            "/v1/systemone",
            Some("application/json"),
            Some("Bearer dev"),
            scaramucci().to_string(),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{v}");
        let nested = &v["answers"]["is_scaramucci"]["noul"];
        assert!(nested.is_number(), "{v}");
        assert_eq!(nested, &v["is_scaramucci"]["noul"]);
        assert_eq!(v["model"], "hf_reference-local");
    }

    #[tokio::test]
    async fn systemone_no_auth_header_ok() {
        let (status, _) = send(
            "/v1/systemone",
            Some("application/json"),
            None,
            scaramucci().to_string(),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
    }

    #[tokio::test]
    async fn systemone_text_plain_content_type_ok() {
        let (status, _) = send(
            "/v1/systemone",
            Some("text/plain"),
            None,
            scaramucci().to_string(),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
    }

    /// A request carrying `Origin` (one a browser sent) is refused before
    /// admission, whatever its content type.
    #[tokio::test]
    async fn systemone_refuses_browser_originated_requests() {
        let req = Request::builder()
            .method("POST")
            .uri("/v1/systemone")
            .header("content-type", "text/plain")
            .header("origin", "https://example.com")
            .body(Body::from(scaramucci().to_string()))
            .expect("request");
        let resp = app().oneshot(req).await.expect("response");
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);
        assert!(resp.headers().get("access-control-allow-origin").is_none());
    }

    #[tokio::test]
    async fn systemone_malformed_json_400_envelope() {
        let (status, v) = send("/v1/systemone", None, None, "{\"state\":".to_string()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(v["error"]["type"], "invalid_request_error");
        assert!(v["error"]["code"].is_null());
    }

    #[tokio::test]
    async fn systemone_missing_instructions_400() {
        let mut body = scaramucci();
        body["questions"]["is_scaramucci"]
            .as_object_mut()
            .expect("object")
            .remove("instructions");
        let (status, v) = send("/v1/systemone", None, None, body.to_string()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(v["error"]["type"], "invalid_request_error");
    }

    #[tokio::test]
    async fn systemone_reserved_name_400() {
        let mut body = scaramucci();
        let q = body["questions"]["is_scaramucci"].clone();
        body["questions"] = json!({"model": q});
        let (status, v) = send("/v1/systemone", None, None, body.to_string()).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(
            v["error"]["param"]
                .as_str()
                .is_some_and(|p| p.contains("model")),
            "{v}"
        );
    }

    #[tokio::test]
    async fn chat_routes_absent_in_jev_mode() {
        let (status, _) = send(
            "/v1/chat/completions",
            Some("application/json"),
            None,
            "{}".to_string(),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
    }

    // ---- request-path tests on a synthetic backbone (no checkpoint load) ----

    use crate::jev::head::{DecisionHead, KindTemperatures};
    use crate::jev::runtime::LastHidden;
    use std::sync::mpsc;
    use std::time::Duration;

    const HIDDEN: usize = 4;

    fn runtime_with(encoder: Box<dyn LastHidden>) -> JevRuntime {
        let tok = crate::tokenizer::Tokenizer::from_hf_json(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/qwen35/hf_reference/tokenizer.json"),
        )
        .expect("fixture tokenizer");
        let t = KindTemperatures {
            noul: 1.0,
            choice: 1.0,
            score: 1.0,
        };
        // Distinct per-slot biases so probabilities differ by option.
        let bias: Vec<f32> = (0..24).map(|i| i as f32 * 0.1).collect();
        let head = DecisionHead::from_parts(vec![0.0; 24 * HIDDEN], bias, HIDDEN, t).unwrap();
        JevRuntime::from_components(encoder, tok, head, "synthetic-local").unwrap()
    }

    struct Fixed;
    impl LastHidden for Fixed {
        fn last_hidden(&mut self, _tokens: &[u32]) -> Result<Vec<f32>, JevError> {
            Ok(vec![0.0; HIDDEN])
        }
    }

    struct Failing;
    impl LastHidden for Failing {
        fn last_hidden(&mut self, _tokens: &[u32]) -> Result<Vec<f32>, JevError> {
            Err(JevError::Inference("backbone exploded".into()))
        }
    }

    /// Panics on its first call, then behaves.
    struct PanicOnce(bool);
    impl LastHidden for PanicOnce {
        fn last_hidden(&mut self, _tokens: &[u32]) -> Result<Vec<f32>, JevError> {
            if !self.0 {
                self.0 = true;
                panic!("synthetic backbone panic");
            }
            Ok(vec![0.0; HIDDEN])
        }
    }

    /// Announces each call on `entered`, then blocks until `release` sends.
    struct Gate {
        calls: Arc<AtomicUsize>,
        entered: mpsc::Sender<()>,
        release: mpsc::Receiver<()>,
    }
    impl LastHidden for Gate {
        fn last_hidden(&mut self, _tokens: &[u32]) -> Result<Vec<f32>, JevError> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let _ = self.entered.send(());
            self.release
                .recv_timeout(Duration::from_secs(20))
                .map_err(|_| JevError::Inference("gate never released".into()))?;
            Ok(vec![0.0; HIDDEN])
        }
    }

    struct GateHandles {
        calls: Arc<AtomicUsize>,
        entered: mpsc::Receiver<()>,
        release: mpsc::Sender<()>,
    }

    fn gate() -> (Box<dyn LastHidden>, GateHandles) {
        let calls = Arc::new(AtomicUsize::new(0));
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        (
            Box::new(Gate {
                calls: Arc::clone(&calls),
                entered: entered_tx,
                release: release_rx,
            }),
            GateHandles {
                calls,
                entered: entered_rx,
                release: release_tx,
            },
        )
    }

    fn post_req(body: String) -> Request<Body> {
        Request::builder()
            .method("POST")
            .uri("/v1/systemone")
            .body(Body::from(body))
            .expect("request")
    }

    fn get_req(path: &str) -> Request<Body> {
        Request::builder()
            .method("GET")
            .uri(path)
            .body(Body::empty())
            .expect("request")
    }

    async fn call(router: &Router, req: Request<Body>) -> (StatusCode, String) {
        let resp = router.clone().oneshot(req).await.expect("response");
        let status = resp.status();
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .expect("body");
        (status, String::from_utf8_lossy(&bytes).into_owned())
    }

    fn noul_body(questions: usize) -> String {
        let qs: Vec<String> = (0..questions)
            .map(|i| format!(r#""q{i}":{{"type":"noul","instructions":"Q{i}?"}}"#))
            .collect();
        format!(r#"{{"state":"s","questions":{{{}}}}}"#, qs.join(","))
    }

    /// Wait (off the async runtime) for the gate to report a call.
    async fn wait_entered(h: &GateHandles) {
        tokio::task::block_in_place(|| {
            h.entered
                .recv_timeout(Duration::from_secs(20))
                .expect("encoder was never entered");
        });
    }

    async fn wait_until(mut cond: impl FnMut() -> bool) {
        for _ in 0..2000 {
            if cond() {
                return;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        panic!("condition not reached");
    }

    #[tokio::test]
    async fn inference_error_is_500_envelope() {
        let router = build_jev_router(Arc::new(JevState::new(runtime_with(Box::new(Failing)), 8)));
        let (status, body) = call(&router, post_req(noul_body(1))).await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR, "{body}");
        let v: Value = serde_json::from_str(&body).expect("json");
        assert_eq!(v["error"]["type"], "server_error");
        assert!(
            v["error"]["message"]
                .as_str()
                .is_some_and(|m| m == "inference failed"),
            "internals must not reach the client: {v}"
        );
        assert!(v["error"]["code"].is_null());
    }

    #[tokio::test]
    async fn oversized_body_is_413_envelope() {
        let router = build_jev_router(Arc::new(JevState::new(runtime_with(Box::new(Fixed)), 8)));
        let (status, body) = call(&router, post_req("x".repeat(JEV_MAX_BODY_BYTES + 1))).await;
        assert_eq!(status, StatusCode::PAYLOAD_TOO_LARGE, "{body}");
        let v: Value = serde_json::from_str(&body).expect("json envelope");
        assert_eq!(v["error"]["type"], "invalid_request_error");
        assert!(v["error"]["code"].is_null());
    }

    #[tokio::test]
    async fn duplicate_question_name_is_400() {
        let router = build_jev_router(Arc::new(JevState::new(runtime_with(Box::new(Fixed)), 8)));
        let body = r#"{"state":"s","questions":{"a":{"type":"noul","instructions":"x"},
            "a":{"type":"noul","instructions":"y"}}}"#;
        let (status, body) = call(&router, post_req(body.to_string())).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        let v: Value = serde_json::from_str(&body).expect("json");
        assert_eq!(v["error"]["param"], "questions.a");
    }

    #[tokio::test]
    async fn response_body_keeps_caller_order() {
        let router = build_jev_router(Arc::new(JevState::new(runtime_with(Box::new(Fixed)), 8)));
        let body = r#"{"state":"s","questions":{
            "zeta":{"type":"choice","instructions":"Pick","criteria":{"zulu":null,"alpha":null,"mike":null}},
            "beta":{"type":"noul","instructions":"Yes?"}}}"#;
        let resp = router
            .clone()
            .oneshot(post_req(body.to_string()))
            .await
            .expect("response");
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            resp.headers()[header::CONTENT_TYPE],
            "application/json",
            "content type"
        );
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .expect("body");
        let text = String::from_utf8(bytes.to_vec()).expect("utf8");
        let answers = text.find(r#""answers""#).expect("answers");
        let rel = |needle: &str| answers + text[answers..].find(needle).expect(needle);
        // Keys (with the colon), so the `"choice":"<name>"` value is not matched.
        assert!(rel(r#""zeta":"#) < rel(r#""beta":"#), "{text}");
        assert!(rel(r#""zulu":"#) < rel(r#""alpha":"#), "{text}");
        assert!(rel(r#""alpha":"#) < rel(r#""mike":"#), "{text}");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn health_does_not_wait_for_a_running_request() {
        let (encoder, h) = gate();
        let state = Arc::new(JevState::new(runtime_with(encoder), 8));
        let router = build_jev_router(Arc::clone(&state));
        let running = tokio::spawn({
            let router = router.clone();
            async move { call(&router, post_req(noul_body(1))).await }
        });
        wait_entered(&h).await;
        // The runtime mutex is held by the running request right now.
        let (status, body) =
            tokio::time::timeout(Duration::from_secs(5), call(&router, get_req("/health")))
                .await
                .expect("health blocked behind inference");
        assert_eq!(status, StatusCode::OK, "{body}");
        let v: Value = serde_json::from_str(&body).expect("json");
        assert_eq!(v["model"], "synthetic-local");
        h.release.send(()).unwrap();
        assert_eq!(running.await.unwrap().0, StatusCode::OK);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn poisoned_runtime_reports_503_then_recovers() {
        let state = Arc::new(JevState::new(runtime_with(Box::new(PanicOnce(false))), 8));
        let router = build_jev_router(Arc::clone(&state));
        let (status, _) = call(&router, post_req(noul_body(1))).await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        assert!(state.runtime.is_poisoned());
        let (status, body) = call(&router, get_req("/health")).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
        let v: Value = serde_json::from_str(&body).expect("json");
        assert_eq!(v["status"], "error");
        // The next request recovers the lock and clears the poison.
        let (status, body) = call(&router, post_req(noul_body(1))).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let (status, _) = call(&router, get_req("/health")).await;
        assert_eq!(status, StatusCode::OK);
    }

    /// A recovering request rejected before any forward pass proves
    /// nothing about the encoder: the poison stays until one runs.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn poison_stays_until_a_forward_pass_completes() {
        let state = Arc::new(JevState::new(runtime_with(Box::new(PanicOnce(false))), 8));
        let router = build_jev_router(Arc::clone(&state));
        let (status, _) = call(&router, post_req(noul_body(1))).await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        assert!(state.runtime.is_poisoned());
        // Valid JSON, but too long to prompt: rejected inside the runtime
        // (after the lock was recovered), not by request validation.
        let long = "word ".repeat(4000);
        let invalid = format!(
            r#"{{"state":"s","questions":{{"q0":{{"type":"noul","instructions":"{long}"}}}}}}"#
        );
        let (status, body) = call(&router, post_req(invalid)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        let (status, body) = call(&router, get_req("/health")).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
        // A request that runs the encoder clears it.
        let (status, body) = call(&router, post_req(noul_body(1))).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let (status, body) = call(&router, get_req("/health")).await;
        assert_eq!(status, StatusCode::OK, "{body}");
    }

    /// An encoder call that errors (a check or reset before any layer ran)
    /// is not a completed forward pass.
    #[test]
    fn a_failing_encoder_call_is_not_a_forward_pass() {
        let mut rt = runtime_with(Box::new(Failing));
        let req = crate::jev::protocol::parse_request(noul_body(1).as_bytes()).expect("request");
        assert!(rt.decide_with_cancel(&req, &|| false).is_err());
        assert_eq!(rt.forward_passes(), 0);
        let mut rt = runtime_with(Box::new(Fixed));
        rt.decide_with_cancel(&req, &|| false).expect("answer");
        assert_eq!(rt.forward_passes(), 1);
    }

    /// Hostnames and bare IPv6 literals resolve; garbage fails (callers do
    /// this before the model load).
    #[tokio::test]
    async fn jev_host_resolves_hostnames_and_ipv6() {
        let cfg = |host: &str| ServerConfig {
            host: host.to_string(),
            port: 8080,
            ..ServerConfig::default()
        };
        let local = resolve_jev_addr(&cfg("localhost")).await.unwrap();
        assert!(local.ip().is_loopback());
        assert!(local.is_ipv4(), "a dual-family name binds IPv4");
        assert_eq!(
            resolve_jev_addr(&cfg("::1")).await.unwrap(),
            "[::1]:8080".parse::<SocketAddr>().unwrap()
        );
        assert_eq!(
            resolve_jev_addr(&cfg("[::1]")).await.unwrap(),
            "[::1]:8080".parse::<SocketAddr>().unwrap()
        );
        assert!(resolve_jev_addr(&cfg("not a host!")).await.is_err());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn full_queue_is_503_overloaded() {
        let (encoder, h) = gate();
        let state = Arc::new(JevState::new(runtime_with(encoder), 1));
        let router = build_jev_router(Arc::clone(&state));
        let first = tokio::spawn({
            let router = router.clone();
            async move { call(&router, post_req(noul_body(1))).await }
        });
        wait_entered(&h).await;
        let second = tokio::spawn({
            let router = router.clone();
            async move { call(&router, post_req(noul_body(1))).await }
        });
        let probe = Arc::clone(&state);
        wait_until(move || probe.in_flight() == 2).await;
        let (status, body) = call(&router, post_req(noul_body(1))).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
        let v: Value = serde_json::from_str(&body).expect("json");
        assert_eq!(v["error"]["type"], "overloaded_error");
        assert!(v["error"]["code"].is_null());
        h.release.send(()).unwrap();
        h.release.send(()).unwrap();
        assert_eq!(first.await.unwrap().0, StatusCode::OK);
        assert_eq!(second.await.unwrap().0, StatusCode::OK);
        assert_eq!(state.in_flight(), 0);
        assert_eq!(h.calls.load(Ordering::SeqCst), 2);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn disconnected_client_stops_before_next_question() {
        let (encoder, h) = gate();
        let state = Arc::new(JevState::new(runtime_with(encoder), 8));
        let router = build_jev_router(Arc::clone(&state));
        let task = tokio::spawn({
            let router = router.clone();
            async move { call(&router, post_req(noul_body(3))).await }
        });
        wait_entered(&h).await;
        // The client goes away while question 1 of 3 is running.
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        h.release.send(()).unwrap();
        let probe = Arc::clone(&state);
        wait_until(move || probe.in_flight() == 0).await;
        assert_eq!(
            h.calls.load(Ordering::SeqCst),
            1,
            "kept running after disconnect"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn disconnected_waiter_frees_its_slot_while_queued() {
        let (encoder, h) = gate();
        let state = Arc::new(JevState::new(runtime_with(encoder), 1));
        let router = build_jev_router(Arc::clone(&state));
        let running = tokio::spawn({
            let router = router.clone();
            async move { call(&router, post_req(noul_body(1))).await }
        });
        wait_entered(&h).await;
        let waiter = tokio::spawn({
            let router = router.clone();
            async move { call(&router, post_req(noul_body(1))).await }
        });
        let probe = Arc::clone(&state);
        wait_until(move || probe.in_flight() == 2).await;
        // The waiting client goes away while the first request still holds
        // the runtime: its slot must come back without waiting for the lock.
        waiter.abort();
        assert!(waiter.await.unwrap_err().is_cancelled());
        let probe = Arc::clone(&state);
        wait_until(move || probe.in_flight() == 1).await;
        h.release.send(()).unwrap();
        assert_eq!(running.await.unwrap().0, StatusCode::OK);
        assert_eq!(
            h.calls.load(Ordering::SeqCst),
            1,
            "the cancelled waiter ran"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn waiters_run_in_arrival_order() {
        let (encoder, h) = gate();
        let state = Arc::new(JevState::new(runtime_with(encoder), 4));
        let router = build_jev_router(Arc::clone(&state));
        let spawn = || {
            let router = router.clone();
            tokio::spawn(async move { call(&router, post_req(noul_body(1))).await })
        };
        let running = spawn();
        wait_entered(&h).await;
        let mut waiters = Vec::new();
        for n in 2..=4 {
            waiters.push(spawn());
            let probe = Arc::clone(&state);
            wait_until(move || probe.in_flight() == n).await;
            // `in_flight` rises at admission, a moment before the handler
            // reaches the semaphore; give it time to park there so the next
            // waiter really arrives later.
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        h.release.send(()).unwrap();
        assert_eq!(running.await.unwrap().0, StatusCode::OK);
        // One release per step: only the request whose turn it is can finish,
        // and it must be the oldest one still waiting.
        for k in 0..waiters.len() {
            wait_entered(&h).await;
            h.release.send(()).unwrap();
            let done = &waiters[k];
            wait_until(|| done.is_finished()).await;
            assert!(
                waiters[k + 1..].iter().all(|w| !w.is_finished()),
                "a later waiter finished before waiter {k}"
            );
        }
        for w in waiters {
            assert_eq!(w.await.unwrap().0, StatusCode::OK);
        }
        assert_eq!(state.in_flight(), 0);
    }

    #[test]
    fn library_jev_queue_depth_ignores_the_chat_queue() {
        let mut config = ServerConfig::default();
        assert_eq!(
            config.max_queue_depth,
            crate::config::DEFAULT_MAX_QUEUE_DEPTH
        );
        assert_eq!(jev_queue_depth(&config), DEFAULT_JEV_QUEUE_DEPTH);
        config.jev_max_queue_depth = Some(0);
        assert_eq!(jev_queue_depth(&config), 0);
        config.jev_max_queue_depth = Some(3);
        assert_eq!(jev_queue_depth(&config), 3);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn zero_waiters_runs_one_and_refuses_the_rest() {
        let (encoder, h) = gate();
        let state = Arc::new(JevState::new(runtime_with(encoder), 0));
        let router = build_jev_router(Arc::clone(&state));
        let first = tokio::spawn({
            let router = router.clone();
            async move { call(&router, post_req(noul_body(1))).await }
        });
        // The first request is still admitted (capacity is 0 waiting + 1).
        wait_entered(&h).await;
        let (status, body) = call(&router, post_req(noul_body(1))).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{body}");
        let v: Value = serde_json::from_str(&body).expect("json");
        assert_eq!(v["error"]["type"], "overloaded_error");
        h.release.send(()).unwrap();
        assert_eq!(first.await.unwrap().0, StatusCode::OK);
        assert_eq!(state.in_flight(), 0);
        assert_eq!(h.calls.load(Ordering::SeqCst), 1);
    }
}
