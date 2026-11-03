//! Jev-compatible `POST /v1/systemone` serving (`llama-rs-server --jev`).
//!
//! In Jev mode the server hosts a single [`JevRuntime`] and exposes only the
//! classification route plus `/health`; none of the chat, completion or
//! embedding routes are registered.

use std::net::SocketAddr;
use std::sync::{Arc, Mutex};

use axum::Json;
use axum::Router;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use serde_json::json;
use tower_http::cors::{Any, CorsLayer};

use crate::jev::JevError;
use crate::jev::protocol::{error_body, parse_request};
use crate::jev::runtime::{JevLoadOptions, JevRuntime};

use super::api::ServerConfig;

/// Context length used when `--ctx-len` is not given.
const DEFAULT_JEV_CTX: usize = 2048;

/// Shared state for the Jev router.
pub struct JevState {
    /// The loaded runtime. Inference mutates it, so requests serialize on it.
    pub runtime: Mutex<JevRuntime>,
}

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
async fn systemone(State(state): State<Arc<JevState>>, body: Bytes) -> Response {
    let request = match parse_request(&body) {
        Ok(request) => request,
        Err(e) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                &e.message,
                e.param.as_deref(),
            );
        }
    };
    let joined = tokio::task::spawn_blocking(move || {
        let mut runtime = state
            .runtime
            .lock()
            .map_err(|_| JevError::Inference("runtime lock poisoned".to_string()))?;
        runtime.decide(&request)
    })
    .await;
    match joined {
        Ok(Ok(response)) => (StatusCode::OK, Json(response.to_json())).into_response(),
        Ok(Err(JevError::InvalidRequest(e))) => error_response(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            &e.message,
            e.param.as_deref(),
        ),
        Ok(Err(e)) => {
            tracing::error!("systemone inference failed: {e}");
            error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                &e.to_string(),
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

/// `GET /health`.
async fn health(State(state): State<Arc<JevState>>) -> Response {
    let model = state
        .runtime
        .lock()
        .map(|r| r.model_id().to_string())
        .unwrap_or_default();
    Json(json!({"status": "ok", "model": model})).into_response()
}

/// Build the Jev-only router: `POST /v1/systemone` and `GET /health`.
pub fn build_jev_router(state: Arc<JevState>) -> Router {
    Router::new()
        .route("/v1/systemone", post(systemone))
        .route("/health", get(health))
        .with_state(state)
}

/// Load the Jev model and serve it until the process ends.
///
/// The model loads inside `spawn_blocking` before the listener binds, so a
/// bad model fails fast and a client never connects to a half-ready server.
pub async fn run_jev_server(
    source: String,
    config: &ServerConfig,
) -> Result<(), Box<dyn std::error::Error>> {
    let opts = JevLoadOptions {
        use_gpu: config.use_gpu,
        max_seq_len: if config.max_context_len == 0 {
            DEFAULT_JEV_CTX
        } else {
            config.max_context_len
        },
    };
    tracing::info!("Loading Jev model from {source}");
    let runtime = tokio::task::spawn_blocking(move || JevRuntime::load(&source, &opts)).await??;
    tracing::info!("Jev model ready: {}", runtime.model_id());
    let state = Arc::new(JevState {
        runtime: Mutex::new(runtime),
    });
    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods(Any)
        .allow_headers(Any);
    let app = build_jev_router(state).layer(cors);
    let addr: SocketAddr = format!("{}:{}", config.host, config.port).parse()?;
    let listener = tokio::net::TcpListener::bind(addr).await?;
    tracing::info!("Jev server listening on http://{addr} (POST /v1/systemone)");
    axum::serve(listener, app).await?;
    Ok(())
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
            },
        )
        .expect("load fixture");
        build_jev_router(Arc::new(JevState {
            runtime: Mutex::new(runtime),
        }))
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
}
