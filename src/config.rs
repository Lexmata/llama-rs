//! TOML configuration file support for llama-rs.
//!
//! Provides a [`Config`] struct that maps all CLI arguments to a TOML configuration
//! file, enabling persistent and shareable inference setups.
//!
//! # Configuration Precedence (highest to lowest)
//!
//! 1. CLI arguments (always win)
//! 2. Environment variables
//! 3. TOML config file
//! 4. Default values
//!
//! # Example TOML
//!
//! ```toml
//! # llama-rs.toml
//!
//! [model]
//! path = "/path/to/model.gguf"
//! gpu = true
//!
//! [generation]
//! temperature = 0.7
//! top_k = 40
//! top_p = 0.95
//! repeat_penalty = 1.1
//! max_tokens = 512
//! seed = 42
//!
//! [chat]
//! system_prompt = "You are a helpful AI assistant."
//! max_tokens = 1024
//!
//! [server]
//! host = "0.0.0.0"
//! port = 8080
//!
//! [quantize]
//! output_type = "q4_k"
//! threads = 8
//!
//! [bench]
//! n_prompt = 512
//! n_gen = 128
//! repetitions = 3
//! threads = 4
//!
//! [embed]
//! format = "json"
//! ```

use serde::{Deserialize, Serialize};
use std::path::Path;

use crate::engine::EngineConfig;

// ============================================================================
// Error type
// ============================================================================

/// Errors that can occur during configuration loading.
#[derive(thiserror::Error, Debug)]
pub enum ConfigError {
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),

    #[error("TOML parse error: {0}")]
    Toml(#[from] toml::de::Error),

    #[error("TOML serialize error: {0}")]
    TomlSerialize(#[from] toml::ser::Error),

    #[error("Config error: {0}")]
    Other(String),
}

// ============================================================================
// Top-level configuration
// ============================================================================

/// Top-level TOML configuration covering all CLI arguments.
///
/// Each section corresponds to a subcommand or functional area.
/// All fields are optional and fall back to sensible defaults.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct Config {
    /// Model path and hardware settings.
    pub model: ModelSection,

    /// Generation/sampling parameters (shared by `run`, `chat`, `serve`).
    pub generation: GenerationSection,

    /// Chat-specific overrides.
    pub chat: ChatSection,

    /// HTTP server settings.
    pub server: ServerSection,

    /// Quantization settings.
    pub quantize: QuantizeSection,

    /// Benchmark settings.
    pub bench: BenchSection,

    /// Embedding extraction settings.
    pub embed: EmbedSection,
}

// ============================================================================
// Section structs
// ============================================================================

/// Model path and hardware configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
#[derive(Default)]
pub struct ModelSection {
    /// Path to the GGUF model file.
    pub path: Option<String>,

    /// Use GPU acceleration (CUDA/Metal/Vulkan).
    pub gpu: bool,

    /// KV cache type: "f32", "turboquant2", "turboquant3", "turboquant2-qjl", "turboquant3-qjl".
    pub kv_cache_type: String,
}

/// Generation and sampling parameters.
///
/// These are shared across `run`, `chat`, and `serve` commands.
/// Command-specific sections (like `[chat]`) can override individual values.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct GenerationSection {
    /// Temperature for sampling (0.0 = greedy, higher = more random).
    pub temperature: f32,

    /// Top-K sampling: only consider the K most likely tokens (0 = disabled).
    pub top_k: usize,

    /// Top-P (nucleus) sampling: cumulative probability cutoff.
    pub top_p: f32,

    /// Repetition penalty (1.0 = no penalty).
    pub repeat_penalty: f32,

    /// Default maximum tokens to generate.
    pub max_tokens: usize,

    /// Random seed for reproducible generation.
    pub seed: Option<u64>,

    /// Override the model's native max context length (0 = use model default).
    /// Reduces KV cache memory for large-context models on constrained hardware.
    pub max_context_len: usize,
}

impl Default for GenerationSection {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.95,
            repeat_penalty: 1.1,
            max_tokens: 512,
            seed: None,
            max_context_len: 0,
        }
    }
}

/// Chat-specific configuration overrides.
///
/// Values here override the corresponding `[generation]` values
/// when running the `chat` command.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct ChatSection {
    /// System prompt for chat sessions.
    pub system_prompt: Option<String>,

    /// Override max_tokens for chat (defaults to `generation.max_tokens`).
    pub max_tokens: Option<usize>,

    /// Override temperature for chat (defaults to `generation.temperature`).
    pub temperature: Option<f32>,

    /// Override top_p for chat (defaults to `generation.top_p`).
    pub top_p: Option<f32>,

    /// Override top_k for chat (defaults to `generation.top_k`).
    pub top_k: Option<usize>,

    /// Override repeat_penalty for chat (defaults to `generation.repeat_penalty`).
    pub repeat_penalty: Option<f32>,
}

/// HTTP server configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ServerSection {
    /// Host address to bind to.
    pub host: String,

    /// Port to listen on.
    pub port: u16,

    /// RAG database URL (PostgreSQL with pgvector).
    pub rag_database_url: Option<String>,

    /// Path to RAG configuration file.
    pub rag_config: Option<String>,

    /// Path to a cluster TOML. When set, the server serves the model
    /// pipeline-parallel across the gRPC shards it names instead of loading
    /// the checkpoint locally (`--distributed`).
    pub distributed: Option<String>,

    /// Inference requests served at once.
    ///
    /// A LOCALLY loaded model is forced to 1 regardless of what is set here:
    /// the model wrapper holds one KV cache and resets it whenever a request
    /// arrives at position 0, so a second concurrent request wipes the
    /// first's cache mid-generation. The server warns and clamps at startup.
    ///
    /// A distributed server does serve this many at once, but each request is
    /// its own sequence on the shards, so it is additionally capped by the
    /// cluster TOML's `max_sequences` (less a slot of headroom).
    pub max_concurrent: usize,

    /// Requests allowed to wait for a slot before the server answers 429.
    pub max_queue_depth: usize,

    /// Requests allowed to wait behind the running one in `--jev` mode
    /// before the server answers 503. Separate from `max_queue_depth`, which
    /// sizes the chat queue: `None` means [`DEFAULT_JEV_QUEUE_DEPTH`], `0`
    /// means no waiting (503 whenever a request is running).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub jev_max_queue_depth: Option<usize>,
}

impl Default for ServerSection {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 8080,
            rag_database_url: None,
            rag_config: None,
            distributed: None,
            max_concurrent: DEFAULT_MAX_CONCURRENT,
            max_queue_depth: DEFAULT_MAX_QUEUE_DEPTH,
            jev_max_queue_depth: None,
        }
    }
}

impl ServerSection {
    /// Build a full URL from host and port (e.g. `http://192.168.1.4:8080`).
    /// Returns `None` if host is localhost/default (i.e. no remote server configured).
    pub fn host_url(&self) -> Option<String> {
        // Only return a URL if the host is NOT localhost — a remote was explicitly configured
        if self.host == "127.0.0.1" || self.host == "localhost" || self.host == "0.0.0.0" {
            None
        } else {
            Some(format!("http://{}:{}", self.host, self.port))
        }
    }
}

/// Quantization settings.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct QuantizeSection {
    /// Target quantization type (q4_0, q4_1, q5_0, q5_1, q8_0, q2_k, q3_k, q4_k, q5_k, q6_k).
    pub output_type: String,

    /// Number of threads to use.
    pub threads: Option<usize>,
}

impl Default for QuantizeSection {
    fn default() -> Self {
        Self {
            output_type: "q4_0".to_string(),
            threads: None,
        }
    }
}

/// Benchmark settings.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct BenchSection {
    /// Number of prompt tokens to process.
    pub n_prompt: usize,

    /// Number of tokens to generate.
    pub n_gen: usize,

    /// Number of repetitions for averaging.
    pub repetitions: usize,

    /// Number of threads to use.
    pub threads: Option<usize>,
}

impl Default for BenchSection {
    fn default() -> Self {
        Self {
            n_prompt: 512,
            n_gen: 128,
            repetitions: 3,
            threads: None,
        }
    }
}

/// Embedding extraction settings.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct EmbedSection {
    /// Output format: "json" or "raw".
    pub format: String,
}

impl Default for EmbedSection {
    fn default() -> Self {
        Self {
            format: "json".to_string(),
        }
    }
}

// ============================================================================
// Config implementation
// ============================================================================

/// Default config file names to search for (in order).
pub const DEFAULT_CONFIG_PATHS: &[&str] =
    &["llama-rs.toml", "config/llama-rs.toml", ".llama-rs.toml"];

/// Inference requests served at once when nothing says otherwise -- what the
/// server did before `[server].max_concurrent` existed.
///
/// Named rather than repeated: [`ServerSection::default`], the embedded TOML
/// template and [`resolve_max_concurrent`] all have to state the same number,
/// and three literals drift.
pub const DEFAULT_MAX_CONCURRENT: usize = 1;

/// Requests allowed to wait for a slot before the server answers 429 when
/// nothing says otherwise. Shared by [`ServerSection::default`], the embedded
/// TOML template and [`resolve_max_queue_depth`].
pub const DEFAULT_MAX_QUEUE_DEPTH: usize = 64;

/// Requests allowed to wait behind the running one in `--jev` mode when
/// neither `--max-queue-depth` nor `[server].jev_max_queue_depth` sets it.
/// Applied by [`resolve_jev_queue_depth`].
pub const DEFAULT_JEV_QUEUE_DEPTH: usize = 8;

impl Config {
    /// Load configuration from a TOML file.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, ConfigError> {
        let content = std::fs::read_to_string(path.as_ref())?;
        let config: Self = toml::from_str(&content)?;
        Ok(config)
    }

    /// Load configuration with full precedence chain.
    ///
    /// 1. If `config_path` is provided, load from that file.
    /// 2. Otherwise, search default locations (`llama-rs.toml`, etc.).
    /// 3. Override with environment variables.
    pub fn load(config_path: Option<impl AsRef<Path>>) -> Result<Self, ConfigError> {
        let mut config = Self::default();

        // Try to load from explicit path
        if let Some(path) = config_path {
            let p = path.as_ref();
            if p.exists() {
                config = Self::from_file(p)?;
            } else {
                return Err(ConfigError::Other(format!(
                    "Config file not found: {}",
                    p.display()
                )));
            }
        } else {
            // Search default locations
            for path in DEFAULT_CONFIG_PATHS {
                if Path::new(path).exists() {
                    config = Self::from_file(path)?;
                    break;
                }
            }
        }

        // Apply environment variable overrides
        config.apply_env();

        Ok(config)
    }

    /// Apply environment variable overrides to the current configuration.
    ///
    /// Supported variables:
    /// - `LLAMA_MODEL_PATH` - Path to GGUF model file
    /// - `LLAMA_GPU` - Enable GPU acceleration ("1", "true", "yes")
    /// - `LLAMA_TEMPERATURE` - Sampling temperature
    /// - `LLAMA_TOP_K` - Top-K sampling value
    /// - `LLAMA_TOP_P` - Top-P sampling value
    /// - `LLAMA_REPEAT_PENALTY` - Repetition penalty
    /// - `LLAMA_MAX_TOKENS` - Maximum tokens to generate
    /// - `LLAMA_SEED` - Random seed
    /// - `LLAMA_HOST` - Server host address
    /// - `LLAMA_PORT` - Server port
    /// - `LLAMA_SYSTEM_PROMPT` - Default system prompt for chat
    pub fn apply_env(&mut self) {
        if let Ok(path) = std::env::var("LLAMA_MODEL_PATH") {
            self.model.path = Some(path);
        }
        if let Ok(gpu) = std::env::var("LLAMA_GPU") {
            self.model.gpu = matches!(gpu.to_lowercase().as_str(), "1" | "true" | "yes");
        }
        if let Ok(val) = std::env::var("LLAMA_TEMPERATURE")
            && let Ok(v) = val.parse()
        {
            self.generation.temperature = v;
        }
        if let Ok(val) = std::env::var("LLAMA_TOP_K")
            && let Ok(v) = val.parse()
        {
            self.generation.top_k = v;
        }
        if let Ok(val) = std::env::var("LLAMA_TOP_P")
            && let Ok(v) = val.parse()
        {
            self.generation.top_p = v;
        }
        if let Ok(val) = std::env::var("LLAMA_REPEAT_PENALTY")
            && let Ok(v) = val.parse()
        {
            self.generation.repeat_penalty = v;
        }
        if let Ok(val) = std::env::var("LLAMA_MAX_TOKENS")
            && let Ok(v) = val.parse()
        {
            self.generation.max_tokens = v;
        }
        if let Ok(val) = std::env::var("LLAMA_SEED")
            && let Ok(v) = val.parse()
        {
            self.generation.seed = Some(v);
        }
        if let Ok(val) = std::env::var("LLAMA_HOST") {
            self.server.host = val;
        }
        if let Ok(val) = std::env::var("LLAMA_PORT")
            && let Ok(v) = val.parse()
        {
            self.server.port = v;
        }
        if let Ok(val) = std::env::var("LLAMA_SYSTEM_PROMPT") {
            self.chat.system_prompt = Some(val);
        }
    }

    /// Save configuration to a TOML file.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), ConfigError> {
        let content = toml::to_string_pretty(self)?;
        std::fs::write(path, content)?;
        Ok(())
    }

    /// Convert to an [`EngineConfig`] using the model and generation sections.
    ///
    /// The `model_path_override` takes highest priority (from CLI positional arg).
    pub fn to_engine_config(&self, model_path_override: Option<&str>) -> EngineConfig {
        let model_path = model_path_override
            .map(|s| s.to_string())
            .or_else(|| self.model.path.clone())
            .unwrap_or_default();

        EngineConfig {
            model_path,
            tokenizer_path: None,
            temperature: self.generation.temperature,
            top_k: self.generation.top_k,
            top_p: self.generation.top_p,
            repeat_penalty: self.generation.repeat_penalty,
            max_tokens: self.generation.max_tokens,
            seed: self.generation.seed,
            use_gpu: self.model.gpu,
            max_context_len: None,
            #[cfg(feature = "hailo")]
            hailo_config: None,
            kv_cache_type: parse_kv_cache_type(&self.model.kv_cache_type),
            use_mtp: false,
            use_dspark: false,
            streaming: None,
            distributed_cluster: None,
            dsa_enabled: true,
            dsa_top_k: None,
        }
    }

    /// Convert to an [`EngineConfig`] using chat-specific overrides where present.
    ///
    /// Values from `[chat]` override `[generation]` when set.
    pub fn to_chat_engine_config(&self, model_path_override: Option<&str>) -> EngineConfig {
        let mut config = self.to_engine_config(model_path_override);

        // Apply chat-specific overrides
        if let Some(max_tokens) = self.chat.max_tokens {
            config.max_tokens = max_tokens;
        }
        if let Some(temperature) = self.chat.temperature {
            config.temperature = temperature;
        }
        if let Some(top_p) = self.chat.top_p {
            config.top_p = top_p;
        }
        if let Some(top_k) = self.chat.top_k {
            config.top_k = top_k;
        }
        if let Some(repeat_penalty) = self.chat.repeat_penalty {
            config.repeat_penalty = repeat_penalty;
        }

        config
    }
}

/// Resolve the model path: CLI positional arg wins, then config file, then empty.
pub fn resolve_model_path(cli_model: &str, cfg: &Config) -> String {
    if !cli_model.is_empty() {
        cli_model.to_string()
    } else {
        cfg.model.path.clone().unwrap_or_default()
    }
}

/// Resolve the server host: an explicit CLI value wins, otherwise the config
/// value is used (which itself defaults to `127.0.0.1` via
/// [`ServerSection::default`]).
pub fn resolve_host(cli_host: Option<String>, cfg: &Config) -> String {
    cli_host.unwrap_or_else(|| cfg.server.host.clone())
}

/// Resolve the server port: an explicit CLI value wins, otherwise the config
/// value is used (which itself defaults to `8080` via
/// [`ServerSection::default`]).
pub fn resolve_port(cli_port: Option<u16>, cfg: &Config) -> u16 {
    cli_port.unwrap_or(cfg.server.port)
}

/// Resolve the cluster TOML for a distributed server: an explicit
/// `--distributed` wins, otherwise `[server].distributed` from the config
/// file. `None` means serve the checkpoint from this node alone.
pub fn resolve_distributed_cluster(cli_cluster: Option<String>, cfg: &Config) -> Option<String> {
    cli_cluster.or_else(|| cfg.server.distributed.clone())
}

/// Resolve how many inference requests run at once. A flag wins; then
/// `[server].max_concurrent`; `0` is meaningless (it would admit nothing) and
/// is treated as [`DEFAULT_MAX_CONCURRENT`], matching what the server did
/// before the key existed.
///
/// This is the ONE place the zero-means-default rule lives: `build_app_state`
/// takes the resolved number and only applies the clamps that need a loaded
/// model (the local single-KV-cache clamp and the cluster's `max_sequences`).
pub fn resolve_max_concurrent(cli_value: Option<usize>, cfg: &Config) -> usize {
    match cli_value.unwrap_or(cfg.server.max_concurrent) {
        0 => DEFAULT_MAX_CONCURRENT,
        n => n,
    }
}

/// Resolve the queue depth. Same precedence; `0` falls back to
/// [`DEFAULT_MAX_QUEUE_DEPTH`] rather than rejecting every request that
/// cannot start immediately. Like [`resolve_max_concurrent`], the only owner
/// of that fallback.
pub fn resolve_max_queue_depth(cli_value: Option<usize>, cfg: &Config) -> usize {
    match cli_value.unwrap_or(cfg.server.max_queue_depth) {
        0 => DEFAULT_MAX_QUEUE_DEPTH,
        n => n,
    }
}

/// Resolve the `--jev` wait queue depth: `--max-queue-depth`, else
/// `[server].jev_max_queue_depth`, else [`DEFAULT_JEV_QUEUE_DEPTH`].
///
/// Unlike the chat queue, `0` is honoured as given: Jev answers `503` at once
/// instead of queueing, a real back-pressure mode behind a load balancer
/// (the chat server's 429-everything failure does not apply, since the
/// running request still completes). The chat key `[server].max_queue_depth`
/// is deliberately not consulted: configs written from earlier templates set
/// it to 64 explicitly, which would silently widen the Jev queue.
pub fn resolve_jev_queue_depth(cli_value: Option<usize>, cfg: &Config) -> usize {
    jev_queue_depth_or_default(cli_value.or(cfg.server.jev_max_queue_depth))
}

/// The one Jev queue-depth rule: a given value as is, `None` as
/// [`DEFAULT_JEV_QUEUE_DEPTH`]. Shared by [`resolve_jev_queue_depth`] and the
/// library's `ServerConfig::jev_max_queue_depth`.
pub fn jev_queue_depth_or_default(value: Option<usize>) -> usize {
    value.unwrap_or(DEFAULT_JEV_QUEUE_DEPTH)
}

/// Return the first default config file that exists on disk — the file
/// [`Config::load`] would pick up when no explicit path is given — or
/// `None` if no default config file is present.
///
/// Searches [`DEFAULT_CONFIG_PATHS`] in order, relative to the current
/// working directory.
pub fn discover_config_path() -> Option<std::path::PathBuf> {
    DEFAULT_CONFIG_PATHS
        .iter()
        .map(Path::new)
        .find(|p| p.exists())
        .map(Path::to_path_buf)
}

// ============================================================================
// Example config generator
// ============================================================================

/// Generate an example TOML configuration with all options documented.
pub fn example_config() -> &'static str {
    r#"# llama-rs configuration
# All values shown are defaults. Uncomment and modify as needed.
#
# Precedence: CLI arguments > environment variables > this file > defaults

# ─────────────────────────────────────────────────────────────────────
# Model
# ─────────────────────────────────────────────────────────────────────
[model]
# Path to the GGUF model file (can also use LLAMA_MODEL_PATH env var)
# path = "/path/to/model.gguf"

# Use GPU acceleration (CUDA/Metal/Vulkan)
# Also: LLAMA_GPU=1
gpu = false

# ─────────────────────────────────────────────────────────────────────
# Generation / Sampling Parameters
# Used by: run, chat, serve
# ─────────────────────────────────────────────────────────────────────
[generation]
# Sampling temperature (0.0 = greedy/deterministic, higher = more random)
# Also: LLAMA_TEMPERATURE
temperature = 0.7

# Top-K sampling: only consider the K most likely next tokens (0 = disabled)
# Also: LLAMA_TOP_K
top_k = 40

# Top-P (nucleus) sampling: cumulative probability cutoff
# Also: LLAMA_TOP_P
top_p = 0.95

# Repetition penalty (1.0 = no penalty, higher = less repetition)
# Also: LLAMA_REPEAT_PENALTY
repeat_penalty = 1.1

# Default maximum tokens to generate per request
# Also: LLAMA_MAX_TOKENS
max_tokens = 512

# Random seed for reproducible generation (comment out for random)
# Also: LLAMA_SEED
# seed = 42

# ─────────────────────────────────────────────────────────────────────
# Chat Mode Overrides
# Values here override [generation] when using the `chat` command.
# Omitted values fall back to [generation].
# ─────────────────────────────────────────────────────────────────────
[chat]
# Default system prompt for chat sessions
# Also: LLAMA_SYSTEM_PROMPT
# system_prompt = "You are a helpful AI assistant."

# Override generation settings for chat specifically
# max_tokens = 1024
# temperature = 0.7
# top_p = 0.9
# top_k = 40
# repeat_penalty = 1.1

# ─────────────────────────────────────────────────────────────────────
# HTTP Server (used by `serve` command)
# ─────────────────────────────────────────────────────────────────────
[server]
# Host address to bind to
# Also: LLAMA_HOST
host = "127.0.0.1"

# Port to listen on
# Also: LLAMA_PORT
port = 8080

# Serve the model pipeline-parallel across a gRPC shard cluster instead of
# loading it on this node (same file `llama-rs run --distributed` takes).
# Equivalent to `llama-rs-server --distributed`.
# distributed = "cluster.toml"

# Inference requests served at once. A LOCALLY loaded model is forced to 1
# whatever this says -- it has one KV cache, shared. A distributed server
# serves this many, capped by the cluster TOML's `max_sequences` less a slot
# of headroom.
max_concurrent = 1

# Requests allowed to wait for a slot before the server answers 429.
max_queue_depth = 64

# `llama-rs-server --jev` only: requests allowed to wait behind the running
# classifier request before the server answers 503 (default 8).
# jev_max_queue_depth = 8

# PostgreSQL/pgvector URL for RAG (requires `rag` feature)
# Also: RAG_DATABASE_URL
# rag_database_url = "postgres://user:pass@localhost:5432/mydb"

# Path to separate RAG config file
# rag_config = "rag.toml"

# ─────────────────────────────────────────────────────────────────────
# Quantization (used by `quantize` command)
# ─────────────────────────────────────────────────────────────────────
[quantize]
# Target quantization type
# Options: q4_0, q4_1, q5_0, q5_1, q8_0, q2_k, q3_k, q4_k, q5_k, q6_k
output_type = "q4_0"

# Number of threads (default: all available cores)
# threads = 8

# ─────────────────────────────────────────────────────────────────────
# Benchmarking (used by `bench` command)
# ─────────────────────────────────────────────────────────────────────
[bench]
# Number of prompt tokens to process
n_prompt = 512

# Number of tokens to generate
n_gen = 128

# Number of repetitions for averaging results
repetitions = 3

# Number of threads (default: all available cores)
# threads = 4

# ─────────────────────────────────────────────────────────────────────
# Embeddings (used by `embed` command)
# ─────────────────────────────────────────────────────────────────────
[embed]
# Output format: "json" or "raw"
format = "json"
"#
}

/// Parse a KV cache type string into a `KVCacheType` enum.
pub fn parse_kv_cache_type(s: &str) -> crate::model::KVCacheType {
    use crate::model::KVCacheType;
    match s.to_lowercase().as_str() {
        "turboquant2" | "tq2" => KVCacheType::TurboQuantMSE { bits: 2 },
        "turboquant3" | "tq3" => KVCacheType::TurboQuantMSE { bits: 3 },
        "turboquant2-qjl" | "tq2-qjl" => KVCacheType::TurboQuantProd { bits: 2 },
        "turboquant3-qjl" | "tq3-qjl" => KVCacheType::TurboQuantProd { bits: 3 },
        _ => KVCacheType::F32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distributed_cluster_prefers_the_flag_then_the_config() {
        let mut cfg = Config::default();
        // Neither: serve the checkpoint from this node alone.
        assert_eq!(resolve_distributed_cluster(None, &cfg), None);
        // Config file only.
        cfg.server.distributed = Some("/etc/cluster.toml".into());
        assert_eq!(
            resolve_distributed_cluster(None, &cfg).as_deref(),
            Some("/etc/cluster.toml")
        );
        // The flag wins over the config file.
        assert_eq!(
            resolve_distributed_cluster(Some("/tmp/other.toml".into()), &cfg).as_deref(),
            Some("/tmp/other.toml")
        );
    }

    #[test]
    fn max_concurrent_layers_flag_over_config_and_treats_zero_as_the_default() {
        let mut cfg = Config::default();
        // Built-in default: one request at a time, as before the key existed.
        assert_eq!(resolve_max_concurrent(None, &cfg), 1);
        cfg.server.max_concurrent = 4;
        assert_eq!(resolve_max_concurrent(None, &cfg), 4);
        assert_eq!(resolve_max_concurrent(Some(2), &cfg), 2);
        // Zero would admit nothing at all, so it means "use the default".
        cfg.server.max_concurrent = 0;
        assert_eq!(resolve_max_concurrent(None, &cfg), 1);
        assert_eq!(resolve_max_concurrent(Some(0), &cfg), 1);
    }

    #[test]
    fn max_queue_depth_layers_flag_over_config_and_treats_zero_as_the_default() {
        let mut cfg = Config::default();
        assert_eq!(resolve_max_queue_depth(None, &cfg), 64);
        cfg.server.max_queue_depth = 8;
        assert_eq!(resolve_max_queue_depth(None, &cfg), 8);
        assert_eq!(resolve_max_queue_depth(Some(16), &cfg), 16);
        // Zero would 429 every request that cannot start immediately.
        cfg.server.max_queue_depth = 0;
        assert_eq!(resolve_max_queue_depth(None, &cfg), 64);
        assert_eq!(resolve_max_queue_depth(Some(0), &cfg), 64);
    }

    #[test]
    fn jev_queue_depth_uses_flag_then_its_own_key_not_the_chat_key() {
        let mut cfg = Config::default();
        assert_eq!(resolve_jev_queue_depth(None, &cfg), DEFAULT_JEV_QUEUE_DEPTH);
        // A chat queue setting (even one written explicitly by an older
        // template) does not change the Jev queue.
        cfg.server.max_queue_depth = 64;
        assert_eq!(resolve_jev_queue_depth(None, &cfg), DEFAULT_JEV_QUEUE_DEPTH);
        cfg.server.jev_max_queue_depth = Some(2);
        assert_eq!(resolve_jev_queue_depth(None, &cfg), 2);
        assert_eq!(resolve_jev_queue_depth(Some(5), &cfg), 5);
        // An explicit 0 means "no waiters" from either source.
        assert_eq!(resolve_jev_queue_depth(Some(0), &cfg), 0);
        cfg.server.jev_max_queue_depth = Some(0);
        assert_eq!(resolve_jev_queue_depth(None, &cfg), 0);
        // The shipped template parses, keeps the chat key and leaves the Jev
        // key unset.
        let parsed: Config = toml::from_str(example_config()).unwrap();
        assert_eq!(parsed.server.max_queue_depth, DEFAULT_MAX_QUEUE_DEPTH);
        assert_eq!(parsed.server.jev_max_queue_depth, None);
        let parsed: Config = toml::from_str("[server]\njev_max_queue_depth = 3\n").unwrap();
        assert_eq!(resolve_jev_queue_depth(None, &parsed), 3);
    }

    #[test]
    fn server_section_defaults_match_the_pre_existing_server_behaviour() {
        let cfg = Config::default();
        assert_eq!(cfg.server.distributed, None);
        assert_eq!(cfg.server.max_concurrent, DEFAULT_MAX_CONCURRENT);
        assert_eq!(cfg.server.max_queue_depth, DEFAULT_MAX_QUEUE_DEPTH);

        // Omitted keys deserialize to the same values, so an existing config
        // file cannot start serving a cluster (or a different concurrency)
        // by accident.
        let parsed: Config = toml::from_str(
            "[server]
port = 9001
",
        )
        .unwrap();
        assert!(parsed.server.distributed.is_none());
        assert_eq!(parsed.server.max_concurrent, DEFAULT_MAX_CONCURRENT);
        assert_eq!(parsed.server.max_queue_depth, DEFAULT_MAX_QUEUE_DEPTH);
    }

    #[test]
    fn test_default_config() {
        let config = Config::default();
        assert_eq!(config.generation.temperature, 0.7);
        assert_eq!(config.generation.top_k, 40);
        assert_eq!(config.generation.top_p, 0.95);
        assert_eq!(config.generation.max_tokens, 512);
        assert_eq!(config.server.port, 8080);
        assert!(!config.model.gpu);
    }

    #[test]
    fn test_roundtrip_toml() {
        let config = Config {
            model: ModelSection {
                path: Some("/tmp/test.gguf".to_string()),
                gpu: true,
                ..Default::default()
            },
            generation: GenerationSection {
                temperature: 0.5,
                top_k: 50,
                seed: Some(42),
                ..Default::default()
            },
            ..Default::default()
        };

        let toml_str = toml::to_string_pretty(&config).unwrap();
        let parsed: Config = toml::from_str(&toml_str).unwrap();

        assert_eq!(parsed.model.path.as_deref(), Some("/tmp/test.gguf"));
        assert!(parsed.model.gpu);
        assert_eq!(parsed.generation.temperature, 0.5);
        assert_eq!(parsed.generation.top_k, 50);
        assert_eq!(parsed.generation.seed, Some(42));
    }

    #[test]
    fn test_to_engine_config() {
        let config = Config {
            model: ModelSection {
                path: Some("/models/llama.gguf".to_string()),
                gpu: true,
                ..Default::default()
            },
            generation: GenerationSection {
                temperature: 0.3,
                max_tokens: 1024,
                seed: Some(123),
                ..Default::default()
            },
            ..Default::default()
        };

        let engine = config.to_engine_config(None);
        assert_eq!(engine.model_path, "/models/llama.gguf");
        assert_eq!(engine.temperature, 0.3);
        assert_eq!(engine.max_tokens, 1024);
        assert_eq!(engine.seed, Some(123));
        assert!(engine.use_gpu);
    }

    #[test]
    fn test_model_path_override() {
        let config = Config {
            model: ModelSection {
                path: Some("/config/model.gguf".to_string()),
                ..Default::default()
            },
            ..Default::default()
        };

        // CLI override should win
        let engine = config.to_engine_config(Some("/cli/model.gguf"));
        assert_eq!(engine.model_path, "/cli/model.gguf");

        // Without override, config value is used
        let engine = config.to_engine_config(None);
        assert_eq!(engine.model_path, "/config/model.gguf");
    }

    #[test]
    fn test_chat_overrides() {
        let config = Config {
            generation: GenerationSection {
                temperature: 0.8,
                max_tokens: 256,
                ..Default::default()
            },
            chat: ChatSection {
                max_tokens: Some(1024),
                temperature: Some(0.5),
                ..Default::default()
            },
            ..Default::default()
        };

        let engine = config.to_chat_engine_config(None);
        assert_eq!(engine.max_tokens, 1024); // overridden by chat
        assert_eq!(engine.temperature, 0.5); // overridden by chat
        assert_eq!(engine.top_k, 40); // from generation defaults
    }

    #[test]
    fn test_parse_partial_toml() {
        let toml_str = r#"
[model]
path = "/my/model.gguf"

[generation]
temperature = 0.3
"#;

        let config: Config = toml::from_str(toml_str).unwrap();
        assert_eq!(config.model.path.as_deref(), Some("/my/model.gguf"));
        assert_eq!(config.generation.temperature, 0.3);
        // Defaults should fill in the rest
        assert_eq!(config.generation.top_k, 40);
        assert_eq!(config.server.port, 8080);
    }

    #[test]
    fn test_example_config_parses() {
        let example = example_config();
        assert!(example.contains("[model]"));
        assert!(example.contains("[generation]"));
        assert!(example.contains("[chat]"));
        assert!(example.contains("[server]"));
    }

    #[test]
    fn test_resolve_model_path() {
        let cfg = Config {
            model: ModelSection {
                path: Some("/config/model.gguf".to_string()),
                ..Default::default()
            },
            ..Default::default()
        };

        // CLI positional arg wins
        assert_eq!(
            resolve_model_path("/cli/model.gguf", &cfg),
            "/cli/model.gguf"
        );
        // Empty CLI arg falls back to the config value
        assert_eq!(resolve_model_path("", &cfg), "/config/model.gguf");
        // Empty CLI arg and no config value yields the empty string
        assert_eq!(resolve_model_path("", &Config::default()), "");
    }

    #[test]
    fn test_resolve_host() {
        let cfg = Config {
            server: ServerSection {
                host: "0.0.0.0".to_string(),
                ..Default::default()
            },
            ..Default::default()
        };

        // Explicit CLI value wins, even when it matches the built-in default
        assert_eq!(
            resolve_host(Some("127.0.0.1".to_string()), &cfg),
            "127.0.0.1"
        );
        // No CLI value takes the config value
        assert_eq!(resolve_host(None, &cfg), "0.0.0.0");
        // Unset everywhere yields the built-in default
        assert_eq!(resolve_host(None, &Config::default()), "127.0.0.1");
    }

    #[test]
    fn test_resolve_port() {
        let cfg = Config {
            server: ServerSection {
                port: 9999,
                ..Default::default()
            },
            ..Default::default()
        };

        // Explicit CLI value wins, even when it matches the built-in default
        assert_eq!(resolve_port(Some(8080), &cfg), 8080);
        // No CLI value takes the config value
        assert_eq!(resolve_port(None, &cfg), 9999);
        // Unset everywhere yields the built-in default
        assert_eq!(resolve_port(None, &Config::default()), 8080);
    }

    #[test]
    fn test_parse_kv_cache_type() {
        use crate::model::KVCacheType;
        assert_eq!(parse_kv_cache_type("f32"), KVCacheType::F32);
        assert_eq!(
            parse_kv_cache_type("turboquant2"),
            KVCacheType::TurboQuantMSE { bits: 2 }
        );
        assert_eq!(
            parse_kv_cache_type("turboquant3"),
            KVCacheType::TurboQuantMSE { bits: 3 }
        );
        assert_eq!(
            parse_kv_cache_type("turboquant2-qjl"),
            KVCacheType::TurboQuantProd { bits: 2 }
        );
        assert_eq!(
            parse_kv_cache_type("turboquant3-qjl"),
            KVCacheType::TurboQuantProd { bits: 3 }
        );
        assert_eq!(parse_kv_cache_type(""), KVCacheType::F32);
    }

    // ------------------------------------------------------------------
    // Server config layering (CAI-60)
    // ------------------------------------------------------------------

    /// A server section carrying the distributed keys must survive a TOML
    /// round-trip: the whole point of `[server].distributed` is that an
    /// operator writes it in a file instead of on the command line.
    #[test]
    fn server_section_roundtrips_the_distributed_keys() {
        let parsed: Config = toml::from_str(
            r#"
[server]
host = "0.0.0.0"
port = 9001
distributed = "/etc/llama-rs/cluster.toml"
max_concurrent = 3
max_queue_depth = 128
"#,
        )
        .unwrap();
        assert_eq!(parsed.server.host, "0.0.0.0");
        assert_eq!(parsed.server.port, 9001);
        assert_eq!(
            parsed.server.distributed.as_deref(),
            Some("/etc/llama-rs/cluster.toml")
        );
        assert_eq!(parsed.server.max_concurrent, 3);
        assert_eq!(parsed.server.max_queue_depth, 128);
    }
}
