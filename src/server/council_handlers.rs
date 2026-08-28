//! HTTP endpoints for the Council of Experts.
//!
//! Two endpoints:
//! - `POST /v1/council/completions` — returns the final synthesized
//!   answer as JSON.
//! - `POST /v1/council/transcript` — SSE stream of `CouncilEvent`s (one
//!   JSON object per `data:` frame).
//!
//! Each request body carries the full council config as a TOML string
//! plus the prompt. The orchestrator node itself stays stateless across
//! requests, but the two heavy per-request costs — loading the GGUF
//! embedder and connecting every gRPC/HTTP agent — are memoized in
//! process-wide caches keyed by the config that determines them (see
//! [`embedder_key`] / [`agents_key`]). Two requests with different
//! embedder or agent configs derive different keys and never share a
//! cached instance; identical configs reuse the already-loaded models
//! and live connections. A cache-miss embedder load runs on the blocking
//! pool so it can't stall a Tokio worker.

use std::collections::HashMap;
use std::collections::hash_map::DefaultHasher;
use std::convert::Infallible;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use futures::Stream;
use futures::stream::StreamExt;
use serde::{Deserialize, Serialize};

use crate::council::agent::Agent;
use crate::council::builder::build_agents;
use crate::council::config::{AgentConfig, CouncilConfig, EmbedderConfig};
use crate::council::embedder::Embedder;
use crate::council::event::CouncilEvent;
use crate::council::local_embedder::LocalGgufEmbedder;
use crate::council::{Council, CouncilParams};

/// A connected set of agents: `(experts, synthesizer)`. Clonable because
/// every element is an `Arc<dyn Agent>`, so caching hands out cheap
/// clones of the shared connections.
type AgentSet = (Vec<Arc<dyn Agent>>, Arc<dyn Agent>);

/// Process-wide cache of loaded embedders, keyed by [`embedder_key`].
/// Both the trait object and the map are `Send + Sync`, so the cache is
/// shared safely across concurrent axum handlers.
fn embedder_cache() -> &'static Mutex<HashMap<u64, Arc<dyn Embedder>>> {
    static CACHE: OnceLock<Mutex<HashMap<u64, Arc<dyn Embedder>>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Process-wide cache of connected agent sets, keyed by [`agents_key`].
fn agents_cache() -> &'static Mutex<HashMap<u64, AgentSet>> {
    static CACHE: OnceLock<Mutex<HashMap<u64, AgentSet>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Stable per-process key for the config fields that fully determine a
/// loaded embedder. Different embedder configs hash to different keys so
/// they never share a cached instance.
fn embedder_key(cfg: &EmbedderConfig) -> u64 {
    let mut h = DefaultHasher::new();
    match cfg {
        EmbedderConfig::LocalGguf { path } => {
            // Variant discriminant tag, so future variants can't collide
            // with a `LocalGguf` that happens to hash the same bytes.
            0u8.hash(&mut h);
            path.hash(&mut h);
        }
    }
    h.finish()
}

/// Stable per-process key for the config fields that fully determine the
/// connected agent set. Any change to endpoint/model/role/timeout, or to
/// the *resolved* API key value (so rotating a key without renaming its
/// env var still forces a fresh connect), yields a different key.
fn agents_key(agents: &[AgentConfig]) -> u64 {
    let mut h = DefaultHasher::new();
    agents.len().hash(&mut h);
    for a in agents {
        // `AgentRole` is a field-less enum, so the cast is a stable tag.
        (a.role as u8).hash(&mut h);
        a.endpoint.hash(&mut h);
        a.model.hash(&mut h);
        a.timeout_ms.hash(&mut h);
        let api_key = a.api_key_env.as_ref().and_then(|k| std::env::var(k).ok());
        api_key.hash(&mut h);
    }
    h.finish()
}

/// Return the cached embedder for `cfg`, loading and caching it on a
/// miss. The load runs on the blocking pool so a multi-second GGUF read
/// can't stall a Tokio worker. On a concurrent double-load the first
/// insert wins and both callers receive the same `Arc`.
async fn get_or_load_embedder(cfg: &EmbedderConfig) -> Result<Arc<dyn Embedder>, Response> {
    let key = embedder_key(cfg);
    // Fast path: cache hit. Drop the guard before doing any heavy work.
    let hit = embedder_cache().lock().unwrap().get(&key).cloned();
    if let Some(e) = hit {
        return Ok(e);
    }

    let cfg = cfg.clone();
    let loaded: Arc<dyn Embedder> = tokio::task::spawn_blocking(move || match &cfg {
        EmbedderConfig::LocalGguf { path } => {
            LocalGgufEmbedder::load(path).map(|e| Arc::new(e) as Arc<dyn Embedder>)
        }
    })
    .await
    .map_err(|e| upstream_error(format!("embedder load task: {e}")))?
    .map_err(|e| upstream_error(format!("embedder load: {e}")))?;

    let mut guard = embedder_cache().lock().unwrap();
    let stored = guard.entry(key).or_insert_with(|| loaded.clone()).clone();
    Ok(stored)
}

/// Return the cached agent set for `cfg`, connecting and caching it on a
/// miss. On a concurrent double-connect the first insert wins.
async fn get_or_build_agents(cfg: &CouncilConfig) -> Result<AgentSet, Response> {
    let key = agents_key(&cfg.agents);
    let hit = agents_cache().lock().unwrap().get(&key).cloned();
    if let Some(set) = hit {
        return Ok(set);
    }

    // Miss: connect outside the lock (the std Mutex must not be held
    // across the `.await`).
    let built = build_agents(cfg)
        .await
        .map_err(|e| upstream_error(e.to_string()))?;

    let mut guard = agents_cache().lock().unwrap();
    let stored = guard.entry(key).or_insert_with(|| built.clone()).clone();
    Ok(stored)
}

/// Body shared by both endpoints.
#[derive(Debug, Deserialize)]
pub struct CouncilRequest {
    /// The user prompt to deliberate on.
    pub prompt: String,
    /// Full council config, serialized as TOML.
    pub config_toml: String,
}

#[derive(Debug, Serialize)]
pub struct CouncilCompletion {
    pub id: String,
    pub object: &'static str,
    pub created: u64,
    pub answer: String,
}

#[derive(Debug, Serialize)]
pub struct ErrorBody {
    pub error: ErrorMessage,
}

#[derive(Debug, Serialize)]
pub struct ErrorMessage {
    pub message: String,
    #[serde(rename = "type")]
    pub kind: &'static str,
}

fn bad_request(msg: String) -> Response {
    (
        StatusCode::BAD_REQUEST,
        Json(ErrorBody {
            error: ErrorMessage {
                message: msg,
                kind: "invalid_request_error",
            },
        }),
    )
        .into_response()
}

fn upstream_error(msg: String) -> Response {
    (
        StatusCode::BAD_GATEWAY,
        Json(ErrorBody {
            error: ErrorMessage {
                message: msg,
                kind: "upstream_error",
            },
        }),
    )
        .into_response()
}

/// `POST /v1/council/completions`. Runs the council to completion and
/// returns the synthesized answer.
pub async fn council_completions(Json(req): Json<CouncilRequest>) -> Response {
    let (council, _embedder) = match build_council(&req).await {
        Ok(v) => v,
        Err(e) => return e,
    };
    let prompt = req.prompt;
    match council.deliberate(&prompt).await {
        Ok(answer) => Json(CouncilCompletion {
            id: format!("council-{}", now_secs()),
            object: "council.completion",
            created: now_secs(),
            answer,
        })
        .into_response(),
        Err(e) => upstream_error(e.to_string()),
    }
}

/// `POST /v1/council/transcript`. Streams a structured SSE feed of
/// every council event.
pub async fn council_transcript(
    Json(req): Json<CouncilRequest>,
) -> Result<Sse<impl Stream<Item = Result<Event, Infallible>>>, Response> {
    let (council, _embedder) = build_council(&req).await?;
    let prompt = req.prompt;

    // `deliberate_stream` spawns a tokio task and returns a
    // `'static` mpsc-backed stream — it does NOT borrow from `council`.
    // We still need to keep `council` alive for the duration of the
    // stream (so its `Arc<dyn Embedder>` and `Arc<dyn Agent>` clones
    // aren't dropped), which we do by moving it into the unfold state.
    let inner: std::pin::Pin<Box<dyn Stream<Item = CouncilEvent> + Send>> =
        Box::pin(council.deliberate_stream(&prompt));

    let stream = futures::stream::unfold((council, inner), |(council, mut inner)| async move {
        inner.next().await.map(|ev| {
            let json = serde_json::to_string(&ev).unwrap_or_else(|e| {
                format!(
                    r#"{{"type":"council_failed","error":{{"code":"internal","message":"{e}"}}}}"#
                )
            });
            (
                Ok::<_, Infallible>(Event::default().data(json)),
                (council, inner),
            )
        })
    });

    Ok(Sse::new(stream).keep_alive(KeepAlive::default()))
}

/// Build a `Council` (and a sentinel `Arc` that owns the embedder so it
/// survives as long as the returned stream / future).
///
/// The embedder and the connected agent set are both served from
/// process-wide caches ([`get_or_load_embedder`] / [`get_or_build_agents`]),
/// so repeat requests with the same config avoid reloading the GGUF model
/// and reconnecting every agent.
async fn build_council(req: &CouncilRequest) -> Result<(Council, Arc<dyn Embedder>), Response> {
    let cfg = CouncilConfig::from_toml_str(&req.config_toml)
        .map_err(|e| bad_request(format!("bad council config: {e}")))?;

    let (experts, synthesizer) = get_or_build_agents(&cfg).await?;
    let embedder = get_or_load_embedder(&cfg.embedder).await?;

    let council = Council::new(
        experts,
        synthesizer,
        embedder.clone(),
        CouncilParams::from_config(&cfg),
    );
    Ok((council, embedder))
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::council::config::AgentRole;
    use axum::body::Body;
    use axum::http::Request;
    use tower::ServiceExt;

    fn expert(endpoint: &str) -> AgentConfig {
        AgentConfig {
            role: AgentRole::Expert,
            endpoint: endpoint.to_string(),
            model: "m".to_string(),
            timeout_ms: 1000,
            api_key_env: None,
        }
    }

    #[test]
    fn embedder_key_is_stable_and_path_sensitive() {
        let a = EmbedderConfig::LocalGguf {
            path: "/models/a.gguf".into(),
        };
        let a2 = EmbedderConfig::LocalGguf {
            path: "/models/a.gguf".into(),
        };
        let b = EmbedderConfig::LocalGguf {
            path: "/models/b.gguf".into(),
        };
        assert_eq!(embedder_key(&a), embedder_key(&a2), "same path -> same key");
        assert_ne!(embedder_key(&a), embedder_key(&b), "diff path -> diff key");
    }

    #[test]
    fn agents_key_distinguishes_configs() {
        let set1 = vec![expert("grpc://a:1"), expert("grpc://b:1")];
        let set1_dup = vec![expert("grpc://a:1"), expert("grpc://b:1")];
        let set_endpoint = vec![expert("grpc://a:1"), expert("grpc://c:1")];
        let set_timeout = {
            let mut v = set1.clone();
            v[0].timeout_ms = 2000;
            v
        };

        assert_eq!(
            agents_key(&set1),
            agents_key(&set1_dup),
            "identical -> same"
        );
        assert_ne!(
            agents_key(&set1),
            agents_key(&set_endpoint),
            "endpoint change -> diff"
        );
        assert_ne!(
            agents_key(&set1),
            agents_key(&set_timeout),
            "timeout change -> diff"
        );
    }

    #[test]
    fn agents_key_is_order_sensitive() {
        // Expert letters are assigned in config order, so a reordered
        // expert set must not hit the same cache entry.
        let set1 = vec![expert("grpc://a:1"), expert("grpc://b:1")];
        let swapped = vec![expert("grpc://b:1"), expert("grpc://a:1")];
        assert_ne!(agents_key(&set1), agents_key(&swapped));
    }

    #[test]
    fn agents_key_tracks_resolved_api_key_value() {
        // SAFETY: test-local env var, no other test in this binary reads it.
        unsafe {
            std::env::set_var("LLAMA_RS_TEST_AGENT_KEY", "secret-a");
        }
        let mut with_key = expert("grpc://a:1");
        with_key.api_key_env = Some("LLAMA_RS_TEST_AGENT_KEY".to_string());
        let before = agents_key(std::slice::from_ref(&with_key));

        // Rotating the key's *value* (env var name unchanged) must still
        // force a fresh connect rather than silently reusing a stale one.
        unsafe {
            std::env::set_var("LLAMA_RS_TEST_AGENT_KEY", "secret-b");
        }
        let after = agents_key(std::slice::from_ref(&with_key));
        unsafe {
            std::env::remove_var("LLAMA_RS_TEST_AGENT_KEY");
        }
        assert_ne!(before, after, "rotated key value must change the cache key");
    }

    #[tokio::test]
    async fn embedder_cache_hit_skips_reload() {
        use crate::council::embedder::testing::MockEmbedder;

        // Unique path so this test's cache slot never collides with
        // another test running concurrently in the same process.
        let cfg = EmbedderConfig::LocalGguf {
            path: "/does-not-exist/cache-hit-test-model.gguf".into(),
        };
        let key = embedder_key(&cfg);
        let mock: Arc<dyn Embedder> = Arc::new(MockEmbedder::new(2, vec![vec![1.0, 0.0]]));
        embedder_cache().lock().unwrap().insert(key, mock.clone());

        // If caching weren't wired, this would try to load the missing
        // GGUF path and return an error instead of the cached instance.
        let got = get_or_load_embedder(&cfg)
            .await
            .expect("cache hit must not reload");
        assert!(Arc::ptr_eq(&got, &mock), "must return the cached Arc");
    }

    #[tokio::test]
    async fn completions_rejects_bad_config() {
        let app = axum::Router::new().route(
            "/v1/council/completions",
            axum::routing::post(council_completions),
        );
        let body = serde_json::to_string(&serde_json::json!({
            "prompt": "hi",
            "config_toml": "not-valid-toml {}{}",
        }))
        .unwrap();
        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/council/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn completions_rejects_missing_synthesizer() {
        let app = axum::Router::new().route(
            "/v1/council/completions",
            axum::routing::post(council_completions),
        );
        let cfg = r#"
            [embedder]
            kind = "local_gguf"
            path = "/nonexistent.gguf"

            [[agent]]
            role = "expert"
            endpoint = "grpc://a:1"
            model = "m1"
            timeout_ms = 1000

            [[agent]]
            role = "expert"
            endpoint = "grpc://b:1"
            model = "m2"
            timeout_ms = 1000
        "#;
        let body = serde_json::to_string(&serde_json::json!({
            "prompt": "hi",
            "config_toml": cfg,
        }))
        .unwrap();
        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/council/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    }
}
