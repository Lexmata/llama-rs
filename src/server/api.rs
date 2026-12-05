//! HTTP server setup and routing

use std::net::SocketAddr;
use std::sync::Arc;

use axum::Router;
use axum::routing::{get, post};
use tokio::sync::{RwLock, Semaphore};
use tower_http::cors::{Any, CorsLayer};

use crate::engine::{ChatTemplate, Engine, EngineConfig};
use crate::gguf::GgufFile;
use crate::model::{ModelConfig, ModelLoader};
use crate::tokenizer::Tokenizer;
use crate::{Backend, Model};

use super::handlers::{self, AppState, RequestQueue};

/// Server configuration.
///
/// `#[non_exhaustive]` plus [`Default`]: this struct grows a field whenever
/// the server grows a knob, and an out-of-crate caller that built it by
/// struct literal would break on every one of them. Start from
/// `ServerConfig::default()` and assign the fields you care about -- they
/// are all `pub`.
#[non_exhaustive]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub model_path: String,
    /// Maximum concurrent inference requests (default: 1)
    pub max_concurrent: usize,
    /// Maximum queued requests before rejecting with 429 (default: 64)
    pub max_queue_depth: usize,
    /// Override the model's native max context length (0 = use model default).
    /// Reduces KV cache VRAM usage for large-context models on constrained GPUs.
    pub max_context_len: usize,
    /// Run the model's transformer layers on a gRPC shard cluster instead of
    /// loading the checkpoint on this node. `None` serves locally, exactly as
    /// before.
    pub distributed: Option<DistributedServing>,
    /// Whether to run this node's own tensor work on a GPU. For a local model
    /// that is the whole forward pass; for a distributed one it is the LM head
    /// and final norm, the shards deciding for themselves via the cluster
    /// TOML's `use_gpu`.
    pub use_gpu: bool,
    /// Serve the Jev `POST /v1/systemone` route instead of the chat API. The
    /// value is a Hugging Face repo id or a local directory; `model_path` is
    /// ignored. `max_context_len` and `use_gpu` feed the Jev runtime.
    pub jev: Option<String>,
    /// Requests allowed to wait behind the running one in Jev mode. `None`
    /// means [`crate::config::DEFAULT_JEV_QUEUE_DEPTH`] and `0` means none
    /// (503 while busy); the chat queue's `max_queue_depth` does not apply.
    pub jev_max_queue_depth: Option<usize>,
    #[cfg(feature = "rag")]
    pub rag_database_url: Option<String>,
    /// The RAG settings from a `--rag-config` (or discovered) file: its
    /// declared knowledge bases and table settings. The connection string
    /// is always `rag_database_url`'s; `None` means the defaults (one
    /// knowledge base, [`crate::rag::DEFAULT_KNOWLEDGE_BASE`]).
    #[cfg(feature = "rag")]
    pub rag_config: Option<crate::rag::RagConfig>,
    /// The embedding model the knowledge bases embed with. `None` with RAG
    /// on loads the one `rag_config`'s `embeddings.model` names (before the
    /// chat model, so a bad one fails fast).
    #[cfg(feature = "rag")]
    pub rag_embedder: Option<Arc<dyn crate::rag::TextEmbedder>>,
}

impl Default for ServerConfig {
    /// The server's built-in defaults: loopback on 8080, one request at a
    /// time behind a 64-deep queue, the model's own context length, local
    /// (non-distributed) CPU serving. `model_path` has no sensible default
    /// and starts empty -- a caller must set it.
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 8080,
            model_path: String::new(),
            max_concurrent: crate::config::DEFAULT_MAX_CONCURRENT,
            max_queue_depth: crate::config::DEFAULT_MAX_QUEUE_DEPTH,
            max_context_len: 0,
            distributed: None,
            use_gpu: false,
            jev: None,
            jev_max_queue_depth: None,
            #[cfg(feature = "rag")]
            rag_database_url: None,
            #[cfg(feature = "rag")]
            rag_config: None,
            #[cfg(feature = "rag")]
            rag_embedder: None,
        }
    }
}

/// Everything a distributed server needs beyond the plain HTTP settings.
///
/// `engine` carries the flags a cluster run has to forward -- context length,
/// DSA, expert streaming -- because the model is built by [`Engine::load`],
/// the same entry point `llama-rs run --distributed` uses. Sampling fields in
/// it are ignored: a server samples per request.
pub struct DistributedServing {
    /// Path to the cluster TOML (`--distributed`).
    pub cluster_path: String,
    /// Engine options forwarded to the cluster setup.
    pub engine: EngineConfig,
}

/// The model-side state of a server, however it was loaded.
pub(crate) struct LoadedModel {
    pub(crate) model: Arc<dyn Model>,
    pub(crate) tokenizer: Tokenizer,
    pub(crate) config: ModelConfig,
    pub(crate) backend: Arc<dyn Backend>,
    pub(crate) chat_template: ChatTemplate,
    /// Jinja renderer, tool-call format and end-of-turn ids from the
    /// checkpoint. Carried here rather than rebuilt in `build_app_state`
    /// because only the load paths hold the `GgufFile` it comes from.
    pub(crate) chat_setup: crate::chat::ChatSetup,
    /// The shards' per-sequence KV cap, when this is a distributed model:
    /// the server must not admit more concurrent requests than the cluster
    /// can hold sequences for, or the extra ones evict each other mid-answer.
    pub(crate) max_sequences: Option<usize>,
}

/// Load the checkpoint on this node, exactly as the server always has.
fn load_local_model(config: &ServerConfig) -> Result<LoadedModel, Box<dyn std::error::Error>> {
    load_local_checkpoint(&config.model_path, config.max_context_len, config.use_gpu)
        .map_err(|e| -> Box<dyn std::error::Error> { e })
}

/// The served model's name for a checkpoint path: its file name less a
/// `.gguf` extension (any case), `llama` when there is none -- one rule for
/// startup and the hot-swap alike. Only that extension is stripped: a
/// dotted version in an extensionless name (`qwen2.5-7b-instruct`) is kept
/// whole, not cut at its last dot.
pub(crate) fn model_name_for(model_path: &str) -> String {
    let file = std::path::Path::new(model_path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or_default();
    let name = match file.len().checked_sub(".gguf".len()) {
        Some(cut) if file.is_char_boundary(cut) && file[cut..].eq_ignore_ascii_case(".gguf") => {
            &file[..cut]
        }
        _ => file,
    };
    if name.is_empty() {
        "llama".to_string()
    } else {
        name.to_string()
    }
}

/// Load `model_path` on this node: the one local loader, shared by startup
/// and the hot-swap (`reload_model_from_path`), so a swapped-in model gets
/// the same `max_context_len` clamp (0 = the model's own), the qwen4exp
/// engine route and the same GPU tier choice as the first load.
pub(crate) fn load_local_checkpoint(
    model_path: &str,
    max_context_len: usize,
    use_gpu: bool,
) -> Result<LoadedModel, Box<dyn std::error::Error + Send + Sync>> {
    let gguf = GgufFile::open(model_path)?;
    let log_chat_setup = |chat_setup: &crate::chat::ChatSetup| {
        tracing::info!(
            "Jinja chat template: {}, tool-call format: {:?}",
            if chat_setup.renderer.is_some() {
                "yes"
            } else {
                "no (legacy formats)"
            },
            chat_setup.tool_format
        );
    };

    // Architectures with their own builder and engine tiers (qwen4exp) have
    // no `build_model` arm; route them through `Engine::load`, which
    // dispatches to the arch's builder and picks fused/per-op/CPU exactly as
    // the CLI does, instead of failing here with a generic tensor lookup.
    // Decided from the header already open, before building a tokenizer:
    // the engine builds (and returns) its own.
    let arch = gguf
        .data
        .get_string("general.architecture")
        .map(crate::model::Architecture::from_gguf_str);
    if arch == Some(crate::model::Architecture::Qwen4Exp) {
        let engine_config = EngineConfig {
            model_path: model_path.to_string(),
            use_gpu,
            max_context_len: (max_context_len > 0).then_some(max_context_len),
            ..EngineConfig::default()
        };
        let parts = Engine::load(engine_config)?.into_parts();
        tracing::info!("Model loaded successfully (qwen4exp engine path)");
        let chat_setup = crate::chat::ChatSetup::from_gguf(&gguf, &parts.tokenizer);
        log_chat_setup(&chat_setup);
        return Ok(LoadedModel {
            model: parts.model,
            tokenizer: parts.tokenizer,
            config: parts.config,
            backend: parts.backend,
            chat_template: parts.chat_template,
            chat_setup,
            max_sequences: parts.cluster_max_sequences,
        });
    }

    let tokenizer = Tokenizer::from_gguf(&gguf)?;
    tracing::info!("Tokenizer loaded: {} tokens", tokenizer.vocab_size);

    let chat_template = ChatTemplate::detect(&gguf);
    tracing::info!("Chat template: {:?}", chat_template);
    let chat_setup = crate::chat::ChatSetup::from_gguf(&gguf, &tokenizer);
    log_chat_setup(&chat_setup);

    let mut loader = ModelLoader::load(model_path)?;

    if max_context_len > 0 {
        let ctx_len = max_context_len;
        let native = loader.config().max_seq_len;
        let clamped = ctx_len.min(native);
        loader.config_mut().max_seq_len = clamped;
        tracing::info!("Context size: {} (native: {})", clamped, native);
    }

    let model_config = loader.config().clone();
    tracing::info!(
        "Model config: {} layers, {} heads, {} dim",
        model_config.num_layers,
        model_config.num_heads,
        model_config.hidden_size
    );

    let model = loader.build_model()?;
    tracing::info!("Model loaded successfully");

    let (model, backend) = select_model_and_backend(model, &model_config, use_gpu)?;
    Ok(LoadedModel {
        model,
        tokenizer,
        config: model_config,
        backend,
        chat_template,
        chat_setup,
        max_sequences: None,
    })
}

/// Bring up the cluster ONCE and keep it warm for the life of the process.
///
/// The whole point of a distributed server: `llama-rs run --distributed`
/// re-runs `LoadLocal` on every shard for every invocation -- minutes of I/O
/// per prompt on a 460 GB checkpoint -- while this pays it once at startup and
/// then answers requests over the already-loaded shards.
///
/// Goes through [`Engine::load`] rather than talking to `Coordinator`
/// directly, so the server inherits every validation and flag merge the CLI
/// has (`--kv-cache-type` refusal, DSA/streaming forwarding, the GGUF-only
/// check) instead of a second copy that drifts.
///
/// Must be called from a multi-thread tokio runtime worker: cluster setup
/// bridges into async with `block_in_place`, which panics anywhere else.
fn load_distributed_model(
    config: &ServerConfig,
    serving: &DistributedServing,
) -> Result<LoadedModel, Box<dyn std::error::Error>> {
    let mut engine_config = EngineConfig {
        model_path: config.model_path.clone(),
        distributed_cluster: Some(serving.cluster_path.clone()),
        // OR, not overwrite: `serving.engine` is the already-merged
        // flags-over-TOML layer, so `[model] gpu = true` lives there while
        // `--gpu` lives in `config.use_gpu`. Assigning `config.use_gpu`
        // alone discarded the config file's request and started the
        // coordinator on CPU without saying so.
        use_gpu: config.use_gpu || serving.engine.use_gpu,
        ..serving.engine.clone()
    };
    // `--ctx-len` reaches the shards through the engine config; the server's
    // own `max_context_len` (which the local path applies to the loader) is
    // the same knob, so honour whichever was set.
    if engine_config.max_context_len.is_none() && config.max_context_len > 0 {
        engine_config.max_context_len = Some(config.max_context_len);
    }

    tracing::info!(
        "Distributed serving: setting up the cluster from {} (this happens once, not per request)",
        serving.cluster_path
    );
    let parts = Engine::load(engine_config)?.into_parts();

    // Straight out of the `ClusterConfig` the engine already parsed. Reading
    // the TOML a second time here could fail on its own -- and the only
    // answers to that were to fail open (dropping the concurrency clamp
    // entirely, which is what the clamp exists to prevent) or to fail a load
    // that had otherwise succeeded.
    let max_sequences = parts.cluster_max_sequences;

    // Re-open the coordinator's own copy of the checkpoint for the chat
    // template. `EngineParts` carries the detected `ChatTemplate` but not the
    // Jinja renderer, and a distributed server needs it as much as a local
    // one does -- it is what lets Claude Code drive the cluster through
    // /v1/messages. Cheap: the GGUF is mmapped and only its metadata is read.
    let chat_setup = {
        let gguf = GgufFile::open(&config.model_path)?;
        crate::chat::ChatSetup::from_gguf(&gguf, &parts.tokenizer)
    };

    tracing::info!(
        "Distributed model ready: {} layers, {} dim",
        parts.config.num_layers,
        parts.config.hidden_size
    );
    Ok(LoadedModel {
        model: parts.model,
        tokenizer: parts.tokenizer,
        config: parts.config,
        backend: parts.backend,
        chat_template: parts.chat_template,
        chat_setup,
        max_sequences,
    })
}

/// Load the model (locally or across a cluster) and assemble the shared state
/// every handler runs against.
///
/// Public so an embedder can drive the same router [`run_server`] serves
/// without binding a port; `handlers`' `in_process_router` tests do exactly
/// that against a tiny on-disk GGUF.
///
/// Call from a multi-thread tokio runtime: a distributed load needs one, and
/// so does every request it later serves.
pub fn build_app_state(config: &ServerConfig) -> Result<Arc<AppState>, Box<dyn std::error::Error>> {
    tracing::info!("Loading model from: {}", config.model_path);

    let loaded = match &config.distributed {
        Some(serving) => load_distributed_model(config, serving)?,
        None => load_local_model(config)?,
    };

    let model_name = model_name_for(&config.model_path);

    // `config.max_concurrent`/`max_queue_depth` arrive already resolved --
    // `resolve_max_concurrent`/`resolve_max_queue_depth` in `crate::config`
    // own the 0-means-default rule, and doing it twice invites the two
    // copies to disagree. What is left here is the two clamps that need the
    // loaded model to compute.
    let mut max_concurrent = config.max_concurrent.max(1);
    // Every in-flight request is one sequence on every shard, and the shards
    // evict the least recently used one past `max_sequences` -- an evicted
    // sequence's next token fails outright. Admitting more than the cluster
    // holds would therefore turn concurrency into random request failures, so
    // clamp, loudly.
    //
    // One slot of slack, not the full cap: a streaming request's semaphore
    // permit lives in `SseState._permit` and is dropped when the SSE stream
    // ends, but the shard-side sequence is released by the worker's
    // `SequenceGuard`, which is still finishing. In that window a newly
    // admitted request would be the `cap + 1`-th sequence on the shards and
    // evict one that is still generating. Leaving a slot free closes it.
    if let Some(cap) = loaded.max_sequences {
        let admissible = cap.saturating_sub(1).max(1);
        if max_concurrent > admissible {
            tracing::warn!(
                "max_concurrent {max_concurrent} exceeds what the cluster's \
                 max_sequences {cap} can hold with a slot of headroom; serving \
                 {admissible} at a time. Raise max_sequences in the cluster TOML \
                 to go higher."
            );
            max_concurrent = admissible;
        }
    }
    // A locally loaded model has no per-sequence isolation at all. The GPU
    // wrapper holds ONE device KV cache behind a mutex and resets it
    // whenever a request arrives at position 0, so a second concurrent
    // request wipes the first one's cache mid-generation and the first
    // keeps decoding against an empty one -- silent garbage, no error.
    // `max_concurrent` was hardcoded to 1 before it became configurable,
    // which is why this was previously unreachable.
    if config.distributed.is_none() && max_concurrent > 1 {
        tracing::warn!(
            "max_concurrent {max_concurrent} requested, but a \
             locally loaded model shares one KV cache across requests; \
             serving 1 at a time. Use --distributed to serve concurrently."
        );
        max_concurrent = 1;
    }
    // Already resolved by `resolve_max_queue_depth`; `.max(1)` is only the
    // floor a directly-built `ServerConfig` (an embedder, a test) needs so a
    // zero cannot 429 every request.
    let max_queue_depth = config.max_queue_depth.max(1);

    Ok(Arc::new(AppState {
        model: RwLock::new(loaded.model),
        tokenizer: RwLock::new(Arc::new(loaded.tokenizer)),
        config: RwLock::new(loaded.config),
        model_name: RwLock::new(model_name),
        model_path: RwLock::new(config.model_path.clone()),
        chat_template: RwLock::new(loaded.chat_template),
        backend: RwLock::new(loaded.backend),
        use_gpu: config.use_gpu,
        max_context_len: config.max_context_len,
        reload_lock: Arc::new(tokio::sync::Mutex::new(())),
        distributed_cluster: config.distributed.as_ref().map(|d| d.cluster_path.clone()),
        inference_semaphore: Arc::new(Semaphore::new(max_concurrent)),
        request_queue: RequestQueue::new(max_queue_depth, max_concurrent),
        renderer: RwLock::new(loaded.chat_setup.renderer),
        tool_format: RwLock::new(loaded.chat_setup.tool_format),
        eog_ids: RwLock::new(loaded.chat_setup.eog_ids),
        add_bos: RwLock::new(loaded.chat_setup.add_bos),
        prefix_cache: Default::default(),
    }))
}

/// The OpenAI-compatible and Anthropic routes plus health and management
/// endpoints.
///
/// Split out of [`run_server`] so a caller can drive the real router
/// in-process; `handlers`' `in_process_router` tests do. RAG routes are
/// added by [`run_server`] on top of this, since they need their own state.
pub fn build_router(state: Arc<AppState>) -> Router {
    let router = Router::new()
        // OpenAI-compatible endpoints
        .route("/v1/chat/completions", post(handlers::chat_completions))
        .route("/v1/completions", post(handlers::completions))
        .route("/v1/embeddings", post(handlers::embeddings))
        .route("/v1/models", get(handlers::list_models))
        // Anthropic Messages API (Claude Code via ANTHROPIC_BASE_URL). Claude
        // Code resends the whole transcript every turn, so the body can far
        // exceed axum's 2 MiB default; the context-window check gives a far
        // better error than a body-size rejection would.
        .route(
            "/v1/messages",
            post(super::anthropic::messages)
                .layer(axum::extract::DefaultBodyLimit::max(64 * 1024 * 1024)),
        )
        .route(
            "/v1/messages/count_tokens",
            post(super::anthropic::count_tokens)
                .layer(axum::extract::DefaultBodyLimit::max(64 * 1024 * 1024)),
        )
        // Server management
        .route("/v1/models/load", post(handlers::load_model))
        .route("/v1/queue/status", get(handlers::queue_status))
        // Health and status
        .route("/health", get(handlers::health))
        .route("/", get(|| async { "llama-rs server" }))
        .with_state(state);

    // Council of Experts endpoints — stateless (no AppState required)
    #[cfg(feature = "council")]
    {
        use super::council_handlers::{council_completions, council_transcript};
        return router
            .route("/v1/council/completions", post(council_completions))
            .route("/v1/council/transcript", post(council_transcript));
    }
    #[cfg(not(feature = "council"))]
    router
}

/// Run the HTTP server
pub async fn run_server(config: ServerConfig) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(source) = config.jev.clone() {
        return super::jev::run_jev_server(source, &config).await;
    }
    // The RAG embedding model first: it is small next to the chat model,
    // and a missing or mismatched one must stop the server before the long
    // load.
    #[cfg(feature = "rag")]
    let rag_embedder = match (&config.rag_database_url, &config.rag_embedder) {
        (None, _) => None,
        (Some(_), Some(embedder)) => Some(Arc::clone(embedder)),
        (Some(_), None) => {
            // The same settings the RAG state is built from below.
            let settings = match &config.rag_config {
                Some(settings) => settings.clone(),
                None => crate::rag::RagConfig::from_env()?,
            };
            tracing::info!("Loading the RAG embedding model");
            Some(tokio::task::spawn_blocking(move || crate::rag::load_embedder(&settings)).await??)
        }
    };
    let app_state = build_app_state(&config)?;
    let max_concurrent = app_state.request_queue.max_concurrent;
    let max_queue_depth = app_state.request_queue.max_queue_depth;

    // Spawn SIGHUP handler for model hot-reload (Unix only)
    #[cfg(unix)]
    {
        let state_for_signal = app_state.clone();
        tokio::spawn(async move {
            use tokio::signal::unix::{SignalKind, signal};

            let mut stream = match signal(SignalKind::hangup()) {
                Ok(s) => s,
                Err(e) => {
                    tracing::warn!("Failed to register SIGHUP handler: {}", e);
                    return;
                }
            };

            loop {
                stream.recv().await;
                tracing::info!("SIGHUP received: reloading model...");
                // The current path is read under the reload lock (see
                // `reload_current_model`), never ahead of a running swap.
                match handlers::reload_current_model(&state_for_signal).await {
                    Ok((name, ctx)) => {
                        tracing::info!("Model reloaded via SIGHUP: {} (ctx={})", name, ctx);
                    }
                    Err(e) => {
                        tracing::error!("Model reload via SIGHUP failed: {}", e);
                    }
                }
            }
        });
    }

    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods(Any)
        .allow_headers(Any);

    #[cfg_attr(not(feature = "rag"), allow(unused_mut))]
    let mut app = build_router(app_state.clone());

    // Add RAG endpoints if configured
    #[cfg(feature = "rag")]
    let rag_enabled = config.rag_database_url.is_some();
    #[cfg(not(feature = "rag"))]
    let rag_enabled = false;

    #[cfg(feature = "rag")]
    if let Some(ref db_url) = config.rag_database_url {
        use super::handlers::RagState;
        use crate::rag::RagConfig;

        tracing::info!("RAG enabled with database connection");

        // The file's settings (declared knowledge bases, table settings) with
        // the resolved connection string.
        // Without a file, the defaults with the RAG_* environment applied
        // (as the embedding model above was found).
        let mut rag_config = match &config.rag_config {
            Some(settings) => settings.clone(),
            None => RagConfig::from_env()?,
        };
        rag_config.database.connection_string = db_url.clone();
        // A declaration that cannot name its tables (checked on the final
        // settings) stops the server, as a bad config file does.
        let embedder = rag_embedder.ok_or("RAG is on but no embedding model was loaded")?;
        let rag_state = Arc::new(RagState::new(rag_config, embedder)?);
        // Each declared knowledge base's own table, created if missing, in
        // the background: a slow or unreachable store never delays binding
        // the port (every connect can wait out its timeout). A store that is
        // down is not fatal: the RAG routes answer 500 until it is
        // reachable, and an ingest creates a table still missing.
        let tables = Arc::clone(&rag_state);
        tokio::spawn(async move { tables.ensure_tables().await });
        tokio::spawn(Arc::clone(&rag_state).watch_indexes());

        let rag_routes = Router::new()
            .route("/knowledgebases", post(handlers::list_knowledge_bases))
            .route("/knowledgebases/:kb_id", get(handlers::get_knowledge_base))
            .route(
                "/knowledgebases/:kb_id",
                axum::routing::delete(handlers::delete_knowledge_base),
            )
            .route("/retrieve", post(handlers::retrieve))
            .route("/ingest", post(handlers::ingest))
            .with_state(rag_state.clone());

        let rag_gen_routes = Router::new()
            .route(
                "/retrieveAndGenerate",
                post(handlers::retrieve_and_generate),
            )
            .with_state((app_state.clone(), rag_state));

        app = app
            .nest("/v1/rag", rag_routes)
            .nest("/v1/rag", rag_gen_routes);
    }

    app = app.layer(cors);

    let addr = format!("{}:{}", config.host, config.port);
    let socket_addr: SocketAddr = addr.parse()?;

    // Assembled into one string and emitted as a single `info!` record: a
    // boxed banner split across two dozen tracing events would get two dozen
    // level/timestamp prefixes and stop being a box.
    let mut banner = String::new();
    banner.push_str("\n╭────────────────────────────────────────────────────────────────────╮\n");
    banner.push_str("│                        llama-rs Server                           │\n");
    banner.push_str("├────────────────────────────────────────────────────────────────────┤\n");
    banner.push_str(&format!("│ Listening on: http://{addr:<48}│\n"));
    banner.push_str(&format!(
        "│ Concurrency:  {max_concurrent} concurrent, {max_queue_depth} max queued{:<27}│\n",
        ""
    ));
    banner.push_str("├────────────────────────────────────────────────────────────────────┤\n");
    banner.push_str("│ Endpoints:                                                         │\n");
    banner.push_str("│   POST /v1/chat/completions  - Chat completions (OpenAI API)       │\n");
    banner.push_str("│   POST /v1/completions       - Text completions (OpenAI API)       │\n");
    banner.push_str("│   POST /v1/embeddings        - Embeddings (OpenAI API)             │\n");
    banner.push_str("│   POST /v1/messages          - Messages (Anthropic API)            │\n");
    banner.push_str("│   POST /v1/messages/count_tokens - Token count (Anthropic API)     │\n");
    banner.push_str("│   GET  /v1/models            - List models                         │\n");
    banner.push_str("│   POST /v1/models/load       - Hot-swap model                      │\n");
    banner.push_str("│   GET  /v1/queue/status      - Queue status                        │\n");
    banner.push_str("│   GET  /health               - Health check                        │\n");
    if rag_enabled {
        banner.push_str("├────────────────────────────────────────────────────────────────────┤\n");
        banner.push_str("│ RAG / Knowledge Base Endpoints (Bedrock-style):                    │\n");
        banner.push_str("│   POST /v1/rag/retrieve            - Retrieve from KB              │\n");
        banner.push_str("│   POST /v1/rag/retrieveAndGenerate - RAG pipeline                  │\n");
        banner.push_str("│   POST /v1/rag/ingest              - Ingest documents              │\n");
        banner.push_str("│   POST /v1/rag/knowledgebases      - List knowledge bases          │\n");
        banner.push_str("│   GET  /v1/rag/knowledgebases/:id  - Get KB details                │\n");
        banner.push_str("│   DEL  /v1/rag/knowledgebases/:id  - Delete KB                     │\n");
    }
    #[cfg(unix)]
    banner.push_str("├────────────────────────────────────────────────────────────────────┤\n");
    #[cfg(unix)]
    if app_state.distributed_cluster.is_some() {
        banner.push_str("│ Distributed server: SIGHUP and /v1/models/load are refused;       │\n");
        banner.push_str("│ restart with a new cluster TOML to reconfigure                    │\n");
    } else {
        banner.push_str("│ Send SIGHUP to reload model from the same path                    │\n");
    }
    banner.push_str("╰────────────────────────────────────────────────────────────────────╯");
    tracing::info!("{banner}");

    let listener = tokio::net::TcpListener::bind(socket_addr).await?;
    axum::serve(listener, app).await?;

    Ok(())
}

/// The model and backend the server serves with.
pub(crate) type ServedModel = (Arc<dyn Model>, Arc<dyn Backend>);

/// Select the model implementation and backend for a locally loaded model.
///
/// When GPU is available and enabled, creates a [`GpuModelWrapper`] that runs
/// the entire forward pass on device (attention, DeltaNet, MoE, FFN) with
/// pre-allocated scratch buffers. The returned backend is a no-op `CpuBackend`
/// because all compute lives inside the model wrapper.
///
/// When GPU is disabled (or unavailable), the raw `LlamaModel` is used with
/// a `CpuBackend` that performs every operation on the host.
pub(crate) fn select_model_and_backend(
    model: crate::model::LlamaModel,
    config: &ModelConfig,
    requested_gpu: bool,
) -> Result<ServedModel, String> {
    // `requested_gpu` is `ServerConfig::use_gpu`, which the binary builds
    // from `--gpu` OR `[model] gpu` -- both, because either one alone said
    // "run on the GPU" and honouring only the flag made a config file's
    // request a silent no-op. OR'd here with the environment variable this
    // path has always honoured, so an existing `LLAMA_GPU=1` deployment
    // keeps working.
    let use_gpu = requested_gpu
        || std::env::var("LLAMA_GPU")
            .map(|v| matches!(v.to_lowercase().as_str(), "1" | "true" | "yes"))
            .unwrap_or(false);

    if !use_gpu {
        tracing::info!("GPU disabled (no --gpu flag and LLAMA_GPU not set or 0)");
        return Ok((
            Arc::new(model),
            Arc::new(crate::backend::cpu::CpuBackend::new()),
        ));
    }

    #[allow(unused_variables)]
    let architecture = model.architecture();
    #[allow(unused_variables)]
    let max_seq_len = config.max_seq_len;

    #[cfg(feature = "cuda")]
    {
        if cudarc::driver::CudaContext::new(0).is_ok() {
            if let Some(reason) =
                crate::backend::cuda::gpu_only::GpuOnlyInference::unsupported_reason(&model)
            {
                tracing::warn!("fused CUDA engine skipped: {reason}; trying the next backend");
            } else {
                // No `reject_non_mla_gpu_streaming` call here (unlike
                // `Engine::load` in `engine.rs`): this server path has no
                // streaming config plumbing at all — `ModelConfig` carries no
                // `StreamingConfig` and `GpuOnlyInference::from_model` takes none,
                // so a non-MLA arch can never reach here with streaming enabled
                // via this entry point today. If streaming config is ever wired
                // into the server path, add the same rejection as `engine.rs`'s
                // `reject_non_mla_gpu_streaming` before this call. Until then,
                // the backstop is `gpu_only.rs`'s per-token `Err` ("CUDA MoE path
                // requires resident experts...") on an `ExpertBank::Streamed`,
                // which is a clean error rather than a panic (wave 1).
                match crate::backend::cuda::gpu_only::GpuOnlyInference::from_model(
                    model,
                    max_seq_len,
                ) {
                    Ok(gpu) => {
                        tracing::info!(
                            "Using full GPU inference (attention + DeltaNet + MoE all on CUDA)"
                        );
                        let wrapper =
                            crate::backend::GpuModelWrapper::new(gpu, config.clone(), architecture);
                        return Ok((
                            Arc::new(wrapper),
                            Arc::new(crate::backend::cpu::CpuBackend::new()),
                        ));
                    }
                    Err(e) => {
                        return Err(format!(
                            "CUDA GPU inference init failed: {e}; this model was consumed during init (a server reload keeps \
                             serving the previous model); load it without GPU (`--gpu`, `[model] gpu` or `LLAMA_GPU`)"
                        ));
                    }
                }
            }
        } else {
            tracing::warn!("LLAMA_GPU=1 but no CUDA device found");
        }
    }

    #[cfg(feature = "vulkan")]
    {
        if crate::backend::vulkan::VulkanBackend::new().is_ok() {
            if let Some(reason) = crate::backend::generic_gpu_unsupported(
                &model,
                "Vulkan",
                crate::backend::GenericGpuCaps::VULKAN,
                max_seq_len,
            ) {
                tracing::warn!("Vulkan GPU-only engine skipped: {reason}; trying the next backend");
            } else {
                match crate::backend::vulkan::gpu_only::VulkanGpuInference::from_model(
                    model,
                    max_seq_len,
                ) {
                    Ok(gpu) => {
                        tracing::info!("Using full GPU inference on Vulkan");
                        let wrapper =
                            crate::backend::GpuModelWrapper::new(gpu, config.clone(), architecture);
                        return Ok((
                            Arc::new(wrapper),
                            Arc::new(crate::backend::cpu::CpuBackend::new()),
                        ));
                    }
                    Err(e) => {
                        return Err(format!(
                            "Vulkan GPU inference init failed: {e}; this model was consumed during init (a server reload keeps \
                             serving the previous model); load it without GPU (`--gpu`, `[model] gpu` or `LLAMA_GPU`)"
                        ));
                    }
                }
            }
        }
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        if crate::backend::metal::MetalBackend::new().is_ok() {
            if let Some(reason) = crate::backend::generic_gpu_unsupported(
                &model,
                "Metal",
                crate::backend::GenericGpuCaps::METAL,
                max_seq_len,
            ) {
                tracing::warn!("Metal GPU-only engine skipped: {reason}; trying the next backend");
            } else {
                match crate::backend::metal::gpu_only::MetalGpuInference::from_model(
                    model,
                    max_seq_len,
                ) {
                    Ok(gpu) => {
                        tracing::info!("Using full GPU inference on Metal");
                        let wrapper =
                            crate::backend::GpuModelWrapper::new(gpu, config.clone(), architecture);
                        return Ok((
                            Arc::new(wrapper),
                            Arc::new(crate::backend::cpu::CpuBackend::new()),
                        ));
                    }
                    Err(e) => {
                        return Err(format!(
                            "Metal GPU inference init failed: {e}; this model was consumed during init (a server reload keeps \
                             serving the previous model); load it without GPU (`--gpu`, `[model] gpu` or `LLAMA_GPU`)"
                        ));
                    }
                }
            }
        }
    }

    #[cfg(all(feature = "dx12", target_os = "windows"))]
    {
        if crate::backend::dx12::Dx12Backend::new().is_ok() {
            if let Some(reason) = crate::backend::generic_gpu_unsupported(
                &model,
                "DX12",
                crate::backend::GenericGpuCaps::DX12,
                max_seq_len,
            ) {
                tracing::warn!("DX12 GPU-only engine skipped: {reason}; trying the next backend");
            } else {
                match crate::backend::dx12::gpu_only::Dx12GpuInference::from_model(
                    model,
                    max_seq_len,
                ) {
                    Ok(gpu) => {
                        tracing::info!("Using full GPU inference on DX12");
                        let wrapper =
                            crate::backend::GpuModelWrapper::new(gpu, config.clone(), architecture);
                        return Ok((
                            Arc::new(wrapper),
                            Arc::new(crate::backend::cpu::CpuBackend::new()),
                        ));
                    }
                    Err(e) => {
                        return Err(format!(
                            "DX12 GPU inference init failed: {e}; this model was consumed during init (a server reload keeps \
                             serving the previous model); load it without GPU (`--gpu`, `[model] gpu` or `LLAMA_GPU`)"
                        ));
                    }
                }
            }
        }
    }

    #[cfg(not(any(
        feature = "cuda",
        feature = "vulkan",
        all(feature = "metal", target_os = "macos"),
        all(feature = "dx12", target_os = "windows")
    )))]
    {
        tracing::warn!(
            "LLAMA_GPU=1 but no GPU backend compiled. Build with --features cuda/vulkan/metal/dx12"
        );
    }

    // No GPU-only engine took the model: fall back the way the engine does,
    // to the per-op GPU backend (which itself degrades to CPU).
    tracing::warn!("no GPU-only engine took the model; using the per-op backend");
    let backend = crate::engine::Engine::select_gpu_backend(&model);
    Ok((Arc::new(model), backend))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Only a `.gguf` extension is stripped from the served name.
    #[test]
    fn model_name_strips_only_a_gguf_extension() {
        assert_eq!(
            model_name_for("/m/Qwen2.5-7B.Q4_K_M.gguf"),
            "Qwen2.5-7B.Q4_K_M"
        );
        assert_eq!(
            model_name_for("/m/qwen2.5-7b-instruct"),
            "qwen2.5-7b-instruct"
        );
        assert_eq!(model_name_for("/m/x.GGUF"), "x");
        assert_eq!(model_name_for("/"), "llama");
    }
}
