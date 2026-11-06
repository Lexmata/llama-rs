//! RAG configuration with TOML and environment variable support
//!
//! Configuration precedence (highest to lowest):
//! 1. Explicit function arguments
//! 2. Environment variables
//! 3. TOML config file
//! 4. Default values

use serde::{Deserialize, Serialize};
use std::path::Path;

/// The suffixes of the relations Postgres and the store create beside each
/// knowledge base's table (`<table>_<suffix>`), which share the table
/// namespace: an id must not reproduce another one's.
const RELATION_SUFFIXES: [&str; 4] = ["_id_seq", "_pkey", "_embedding_idx", "_content_tsv_idx"];

/// The knowledge base a server serves when its config declares none.
pub const DEFAULT_KNOWLEDGE_BASE: &str = "default";

/// Configuration for RAG/pgvector connection
///
/// # Example TOML Configuration
///
/// ```toml
/// # rag.toml
/// # The server's knowledge bases, each in its own table
/// # (`<embeddings.table_name>_<id>`); omitted, a single one named `default`.
/// knowledge_bases = ["hr", "public"]
///
/// [database]
/// connection_string = "postgres://user:pass@localhost:5432/mydb"
/// pool_size = 10
///
/// [embeddings]
/// table_name = "embeddings"
/// dimension = 384
///
/// [search]
/// max_results = 5
/// min_similarity = 0.5
/// distance_metric = "cosine"  # cosine, l2, or inner_product
/// ```
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
#[derive(Default)]
pub struct RagConfig {
    /// The server's knowledge bases, declared by id ahead of time: each is
    /// isolated in its own table, `<embeddings.table_name>_<id>`, in the
    /// same database with the same settings. Empty means one knowledge base,
    /// [`DEFAULT_KNOWLEDGE_BASE`]. Ids are lowercase letters, digits and
    /// `_` (see [`Self::validate_knowledge_bases`]).
    #[serde(default)]
    pub knowledge_bases: Vec<String>,

    /// Database configuration
    #[serde(default)]
    pub database: DatabaseConfig,

    /// Embeddings configuration
    #[serde(default)]
    pub embeddings: EmbeddingsConfig,

    /// Search configuration
    #[serde(default)]
    pub search: SearchConfig,
}

/// Database connection configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct DatabaseConfig {
    /// PostgreSQL connection string
    /// Format: postgres://user:password@host:port/database
    #[serde(default)]
    pub connection_string: String,

    /// Connection pool size
    #[serde(default = "default_pool_size")]
    pub pool_size: usize,

    /// Connection timeout in seconds
    #[serde(default = "default_connect_timeout")]
    pub connect_timeout_secs: u64,

    /// Statement timeout in seconds (0 disables the timeout)
    ///
    /// Applied server-side to every pooled connection so a stuck query
    /// cannot wedge a connection indefinitely.
    #[serde(default = "default_statement_timeout")]
    pub statement_timeout_secs: u64,
}

/// Embeddings table configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct EmbeddingsConfig {
    /// Name of the embeddings table
    #[serde(default = "default_table_name")]
    pub table_name: String,

    /// Embedding vector dimension
    #[serde(default = "default_embedding_dim")]
    pub dimension: usize,

    /// Index type: "hnsw" (default), "ivfflat", or "none"
    #[serde(default = "default_index_type_str")]
    pub index_type: String,

    /// HNSW parameter: max number of connections per layer
    #[serde(default = "default_hnsw_m")]
    pub hnsw_m: u16,

    /// HNSW parameter: size of the dynamic candidate list for construction
    #[serde(default = "default_hnsw_ef_construction")]
    pub hnsw_ef_construction: u16,

    /// IVF-Flat parameter: number of inverted lists
    #[serde(default = "default_ivfflat_lists")]
    pub ivfflat_lists: u16,

    /// The GGUF embedding model that turns chunks and queries into vectors
    /// (see [`super::load_embedder`]); its output size must equal
    /// `dimension`. A relative path in a settings file is resolved against
    /// the file's directory. Required to ingest or retrieve.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
}

/// Search configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SearchConfig {
    /// Maximum number of results to return
    #[serde(default = "default_max_results")]
    pub max_results: usize,

    /// Minimum similarity score (0.0 - 1.0)
    #[serde(default = "default_min_similarity")]
    pub min_similarity: f32,

    /// Distance metric for similarity search
    #[serde(default)]
    pub distance_metric: DistanceMetric,

    /// Search type: semantic (default) or hybrid
    #[serde(default)]
    pub search_type: SearchType,

    /// Reciprocal Rank Fusion k parameter for hybrid search
    #[serde(default = "default_rrf_k")]
    pub rrf_k: u32,

    /// Oversampling factor for hybrid search candidate retrieval
    #[serde(default = "default_hybrid_oversampling")]
    pub hybrid_oversampling: u32,

    /// PostgreSQL text search language configuration
    #[serde(default = "default_text_search_language")]
    pub text_search_language: String,
}

fn default_table_name() -> String {
    "embeddings".to_string()
}

fn default_embedding_dim() -> usize {
    384
}

fn default_max_results() -> usize {
    5
}

fn default_min_similarity() -> f32 {
    0.5
}

fn default_pool_size() -> usize {
    10
}

fn default_connect_timeout() -> u64 {
    30
}

fn default_statement_timeout() -> u64 {
    300
}

fn default_index_type_str() -> String {
    "hnsw".to_string()
}

fn default_hnsw_m() -> u16 {
    16
}

fn default_hnsw_ef_construction() -> u16 {
    64
}

fn default_ivfflat_lists() -> u16 {
    100
}

fn default_rrf_k() -> u32 {
    60
}

fn default_hybrid_oversampling() -> u32 {
    2
}

fn default_text_search_language() -> String {
    "english".to_string()
}

impl Default for DatabaseConfig {
    fn default() -> Self {
        Self {
            connection_string: String::new(),
            pool_size: default_pool_size(),
            connect_timeout_secs: default_connect_timeout(),
            statement_timeout_secs: default_statement_timeout(),
        }
    }
}

impl Default for EmbeddingsConfig {
    fn default() -> Self {
        Self {
            table_name: default_table_name(),
            dimension: default_embedding_dim(),
            index_type: default_index_type_str(),
            hnsw_m: default_hnsw_m(),
            hnsw_ef_construction: default_hnsw_ef_construction(),
            ivfflat_lists: default_ivfflat_lists(),
            model: None,
        }
    }
}

impl EmbeddingsConfig {
    /// Construct an `IndexType` from the flat config fields.
    pub fn index_type(&self) -> IndexType {
        match self.index_type.to_lowercase().as_str() {
            "hnsw" => IndexType::Hnsw {
                m: self.hnsw_m,
                ef_construction: self.hnsw_ef_construction,
            },
            "ivfflat" => IndexType::IvfFlat {
                lists: self.ivfflat_lists,
            },
            "none" => IndexType::None,
            _ => IndexType::default(),
        }
    }
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            max_results: default_max_results(),
            min_similarity: default_min_similarity(),
            distance_metric: DistanceMetric::default(),
            search_type: SearchType::default(),
            rrf_k: default_rrf_k(),
            hybrid_oversampling: default_hybrid_oversampling(),
            text_search_language: default_text_search_language(),
        }
    }
}

/// Distance metric for vector similarity search
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum DistanceMetric {
    /// Cosine similarity (default, best for normalized embeddings)
    #[default]
    Cosine,
    /// L2 (Euclidean) distance
    L2,
    /// Inner product
    InnerProduct,
}

impl DistanceMetric {
    /// Get the pgvector operator for this metric
    pub fn operator(&self) -> &'static str {
        match self {
            DistanceMetric::Cosine => "<=>",
            DistanceMetric::L2 => "<->",
            DistanceMetric::InnerProduct => "<#>",
        }
    }

    /// Get the index operator class for this metric
    pub fn index_ops(&self) -> &'static str {
        match self {
            DistanceMetric::Cosine => "vector_cosine_ops",
            DistanceMetric::L2 => "vector_l2_ops",
            DistanceMetric::InnerProduct => "vector_ip_ops",
        }
    }
}

/// Type of vector index to create on the embeddings table
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum IndexType {
    /// HNSW index (recommended for most workloads)
    Hnsw {
        /// Maximum number of connections per layer (default: 16)
        m: u16,
        /// Size of the dynamic candidate list for construction (default: 64)
        ef_construction: u16,
    },
    /// IVF-Flat index (faster build, good for large datasets)
    IvfFlat {
        /// Number of inverted lists (default: 100)
        lists: u16,
    },
    /// No index (brute-force scan)
    None,
}

impl Default for IndexType {
    fn default() -> Self {
        Self::Hnsw {
            m: 16,
            ef_construction: 64,
        }
    }
}

impl IndexType {
    /// Generate the SQL components needed to create this index.
    ///
    /// Returns `(index_method, ops_class, with_clause)` where:
    /// - `index_method` is the PostgreSQL index method (e.g. `"hnsw"`)
    /// - `ops_class` is the operator class passed in via `ops`
    /// - `with_clause` is the `WITH (...)` parameters string
    ///
    /// For `IndexType::None`, all components are empty strings.
    pub fn index_sql<'a>(&self, ops: &'a str) -> (&'static str, &'a str, String) {
        match self {
            IndexType::Hnsw { m, ef_construction } => (
                "hnsw",
                ops,
                format!("WITH (m = {}, ef_construction = {})", m, ef_construction),
            ),
            IndexType::IvfFlat { lists } => ("ivfflat", ops, format!("WITH (lists = {})", lists)),
            IndexType::None => ("", "", String::new()),
        }
    }
}

/// Type of search to perform
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum SearchType {
    /// Pure semantic/vector search
    #[default]
    Semantic,
    /// Hybrid: combine semantic and keyword search
    Hybrid,
}

impl RagConfig {
    /// Create a new RAG configuration with just a connection string
    pub fn new(connection_string: impl Into<String>) -> Self {
        Self {
            database: DatabaseConfig {
                connection_string: connection_string.into(),
                ..Default::default()
            },
            ..Default::default()
        }
    }

    /// Load configuration from a TOML file
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, super::RagError> {
        let content = std::fs::read_to_string(path.as_ref()).map_err(|e| {
            super::RagError::ConfigError(format!("Failed to read config file: {}", e))
        })?;

        // Every section refuses unknown keys (`deny_unknown_fields`): a
        // typo (`knowledge_base = [...]`) or `knowledge_bases` written under
        // a [section] header is an error naming the key, never silently
        // dropped -- which would leave only `default` served.
        let raw: toml::Value = toml::from_str(&content)
            .map_err(|e| super::RagError::ConfigError(format!("Failed to parse TOML: {}", e)))?;
        let mut config: Self = raw
            .try_into()
            .map_err(|e| super::RagError::ConfigError(format!("Failed to parse TOML: {}", e)))?;
        // The embedding model's path is the file's, not the working
        // directory's: the same file works wherever a command is run.
        if let Some(model) = &config.embeddings.model
            && Path::new(model).is_relative()
            && let Some(dir) = path.as_ref().parent()
        {
            config.embeddings.model = Some(dir.join(model).to_string_lossy().into_owned());
        }
        Ok(config)
    }

    /// The store configuration of the declared knowledge base `id` (see
    /// [`Self::for_knowledge_base`]), or an error naming the declared ones:
    /// the CLI and the server reach the same table for the same id, and an
    /// undeclared id is refused rather than given a table of its own.
    pub fn declared_knowledge_base(&self, id: &str) -> Result<Self, super::RagError> {
        self.validate_knowledge_bases()?;
        let ids = self.knowledge_base_ids();
        if ids.iter().any(|known| known == id) {
            Ok(self.for_knowledge_base(id))
        } else {
            Err(super::RagError::ConfigError(format!(
                "knowledge base {id:?} is not declared (declared: {})",
                ids.join(", ")
            )))
        }
    }

    /// The declared knowledge-base ids, in order, or the single
    /// [`DEFAULT_KNOWLEDGE_BASE`] when none are declared.
    pub fn knowledge_base_ids(&self) -> Vec<String> {
        if self.knowledge_bases.is_empty() {
            vec![DEFAULT_KNOWLEDGE_BASE.to_string()]
        } else {
            self.knowledge_bases.clone()
        }
    }

    /// The store configuration of knowledge base `id`: these settings with
    /// its own table, `<embeddings.table_name>_<id>`, so no two knowledge
    /// bases ever share one.
    pub fn for_knowledge_base(&self, id: &str) -> Self {
        let mut config = self.clone();
        config.embeddings.table_name = format!("{}_{id}", self.embeddings.table_name);
        // A knowledge base's own settings need not carry every declared id.
        config.knowledge_bases.clear();
        config
    }

    /// Check the settings a store needs, apart from the connection string:
    /// a non-zero embedding dimension, `max_results` within
    /// `1..=`[`MAX_RETRIEVAL_RESULTS`](super::MAX_RETRIEVAL_RESULTS),
    /// `min_similarity` within `[-1, 1]`, and at least one IVFFlat list (`WITH (lists = 0)` is refused by
    /// Postgres, so every build would fail). Run at load, so a bad file
    /// stops a server at startup rather than failing its first request.
    pub fn validate_settings(&self) -> Result<(), super::RagError> {
        if self.embeddings.dimension == 0 {
            return Err(super::RagError::ConfigError(
                "Embedding dimension must be greater than 0".into(),
            ));
        }
        if !(1..=super::knowledge_base::MAX_RETRIEVAL_RESULTS).contains(&self.search.max_results) {
            return Err(super::RagError::ConfigError(format!(
                "search.max_results must be between 1 and {}",
                super::knowledge_base::MAX_RETRIEVAL_RESULTS
            )));
        }
        if !(-1.0..=1.0).contains(&self.search.min_similarity) {
            return Err(super::RagError::ConfigError(
                "min_similarity must be between -1.0 and 1.0".into(),
            ));
        }
        if self.embeddings.index_type.eq_ignore_ascii_case("ivfflat")
            && self.embeddings.ivfflat_lists == 0
        {
            return Err(super::RagError::ConfigError(
                "embeddings.ivfflat_lists must be at least 1".into(),
            ));
        }
        Ok(())
    }

    /// Refuse knowledge-base ids that cannot name a table safely: each must
    /// be non-empty lowercase ASCII letters, digits and `_` (it is spliced
    /// into SQL as part of an identifier), unique, and short enough that
    /// `<table_name>_<id>` (with its index-name suffixes) fits Postgres's
    /// 63-byte identifier limit.
    /// The store settings are checked too ([`Self::validate_settings`]).
    pub fn validate_knowledge_bases(&self) -> Result<(), super::RagError> {
        self.validate_settings()?;
        let mut seen = std::collections::HashSet::new();
        // The final id list: the implicit `default` too (its table name must
        // fit as well), built once.
        let ids = self.knowledge_base_ids();
        for id in &ids {
            if id.is_empty()
                || !id
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
            {
                return Err(super::RagError::ConfigError(format!(
                    "knowledge base id {id:?} must be lowercase letters, digits and _"
                )));
            }
            if !seen.insert(id.as_str()) {
                return Err(super::RagError::ConfigError(format!(
                    "knowledge base id {id:?} is declared twice"
                )));
            }
            // Postgres puts tables, sequences and indexes in one namespace,
            // and each table brings implicit relations named after it: an id
            // that spells another one's (`hr_id_seq` beside `hr`) would land
            // on that relation instead of a table of its own.
            // Nor may it spell one of the base table's own (`pkey` would be
            // `<table>_pkey`): an upgraded deployment still has the old
            // single table, with those relations, beside the new ones.
            if RELATION_SUFFIXES
                .iter()
                .any(|suffix| suffix.strip_prefix('_') == Some(id.as_str()))
            {
                return Err(super::RagError::ConfigError(format!(
                    "knowledge base id {id:?} names a relation of the base table \
                     ({}_{id}); choose another id",
                    self.embeddings.table_name
                )));
            }
            for suffix in RELATION_SUFFIXES {
                if let Some(base) = id.strip_suffix(suffix)
                    && ids.iter().any(|other| other == base)
                {
                    return Err(super::RagError::ConfigError(format!(
                        "knowledge base id {id:?} names a relation of knowledge base {base:?}'s \
                         table ({suffix}); choose another id"
                    )));
                }
            }
            // `<table>_<id>` plus the longest implicit relation suffix
            // (`_content_tsv_idx`, 16 bytes). Postgres limits each
            // identifier separately, so a schema prefix (`schema.table`) is
            // not counted: only the table's own name.
            let bare = self
                .embeddings
                .table_name
                .rsplit_once('.')
                .map_or(self.embeddings.table_name.as_str(), |(_, bare)| bare);
            let longest = bare.len() + 1 + id.len() + 16;
            if longest > 63 {
                return Err(super::RagError::ConfigError(format!(
                    "knowledge base id {id:?} makes a table or index name longer than \
                     Postgres's 63 bytes; shorten it or embeddings.table_name"
                )));
            }
        }
        Ok(())
    }

    /// Load configuration from environment variables
    ///
    /// Supported variables:
    /// - RAG_DATABASE_URL / DATABASE_URL - Connection string
    /// - RAG_POOL_SIZE - Connection pool size
    /// - RAG_STATEMENT_TIMEOUT - Statement timeout in seconds (0 disables)
    /// - RAG_TABLE_NAME - Embeddings table name
    /// - RAG_EMBEDDING_MODEL - Embedding model (GGUF path)
    /// - RAG_EMBEDDING_DIM - Embedding dimension
    /// - RAG_MAX_RESULTS - Maximum search results
    /// - RAG_MIN_SIMILARITY - Minimum similarity threshold
    /// - RAG_DISTANCE_METRIC - Distance metric (cosine, l2, inner_product)
    pub fn from_env() -> Result<Self, super::RagError> {
        let mut config = Self::default();

        // Database
        if let Ok(url) =
            std::env::var("RAG_DATABASE_URL").or_else(|_| std::env::var("DATABASE_URL"))
        {
            config.database.connection_string = url;
        }

        if let Ok(size) = std::env::var("RAG_POOL_SIZE") {
            config.database.pool_size = size
                .parse()
                .map_err(|_| super::RagError::ConfigError("Invalid RAG_POOL_SIZE".into()))?;
        }

        if let Ok(secs) = std::env::var("RAG_STATEMENT_TIMEOUT") {
            config.database.statement_timeout_secs = secs.parse().map_err(|_| {
                super::RagError::ConfigError("Invalid RAG_STATEMENT_TIMEOUT".into())
            })?;
        }

        // Embeddings
        if let Ok(table) = std::env::var("RAG_TABLE_NAME") {
            config.embeddings.table_name = table;
        }

        if let Ok(model) = std::env::var("RAG_EMBEDDING_MODEL") {
            config.embeddings.model = Some(model);
        }

        if let Ok(dim) = std::env::var("RAG_EMBEDDING_DIM") {
            config.embeddings.dimension = dim
                .parse()
                .map_err(|_| super::RagError::ConfigError("Invalid RAG_EMBEDDING_DIM".into()))?;
        }

        // Search
        if let Ok(max) = std::env::var("RAG_MAX_RESULTS") {
            config.search.max_results = max
                .parse()
                .map_err(|_| super::RagError::ConfigError("Invalid RAG_MAX_RESULTS".into()))?;
        }

        if let Ok(min) = std::env::var("RAG_MIN_SIMILARITY") {
            config.search.min_similarity = min
                .parse()
                .map_err(|_| super::RagError::ConfigError("Invalid RAG_MIN_SIMILARITY".into()))?;
        }

        if let Ok(metric) = std::env::var("RAG_DISTANCE_METRIC") {
            config.search.distance_metric = match metric.to_lowercase().as_str() {
                "cosine" => DistanceMetric::Cosine,
                "l2" | "euclidean" => DistanceMetric::L2,
                "inner_product" | "ip" | "dot" => DistanceMetric::InnerProduct,
                _ => {
                    return Err(super::RagError::ConfigError(format!(
                        "Invalid RAG_DISTANCE_METRIC: {}. Use: cosine, l2, or inner_product",
                        metric
                    )));
                }
            };
        }

        Ok(config)
    }

    /// Load an explicitly named settings file: a path that does not exist
    /// is an error (never a quiet fall back to defaults, which would serve
    /// the wrong tables), the file is read once, and the URL it states
    /// itself -- before environment overrides, so an unrelated
    /// `DATABASE_URL` never poses as it -- is returned beside the final
    /// settings (environment overrides applied, knowledge bases validated).
    pub fn load_explicit(
        path: impl AsRef<Path>,
    ) -> Result<(Self, Option<String>), super::RagError> {
        let path = path.as_ref();
        if !path.exists() {
            return Err(super::RagError::ConfigError(format!(
                "RAG config file {} does not exist",
                path.display()
            )));
        }
        let mut config = Self::from_file(path)?;
        let own_url = Some(config.connection_string().to_string()).filter(|u| !u.is_empty());
        config.apply_env()?;
        config.validate_knowledge_bases()?;
        Ok((config, own_url))
    }

    /// `--config` for the CLI: an explicit path through
    /// [`Self::load_explicit`] (a missing one is an error), else the usual
    /// discovery ([`Self::load`]).
    pub fn load_cli(path: Option<&str>) -> Result<Self, super::RagError> {
        match path {
            Some(path) => Ok(Self::load_explicit(path)?.0),
            None => Self::load(None::<&str>),
        }
    }

    /// The settings file found in the default locations (`rag.toml`,
    /// `config/rag.toml`, `.rag.toml`), with environment overrides applied,
    /// beside the URL that file states itself -- `None` when no file is
    /// found or it states none. Like [`Self::load_explicit`], only the
    /// file's own URL is returned: a `DATABASE_URL` set for some other
    /// application must never switch on (and create tables in) RAG.
    pub fn discover() -> Result<(Self, Option<String>), super::RagError> {
        Self::discover_among(&[
            Path::new("rag.toml"),
            Path::new("config/rag.toml"),
            Path::new(".rag.toml"),
        ])
    }

    /// [`Self::discover`] over the given candidate paths, first found wins.
    fn discover_among(candidates: &[&Path]) -> Result<(Self, Option<String>), super::RagError> {
        let found = candidates.iter().find(|path| path.exists());
        let mut config = match found {
            Some(path) => Self::from_file(path)?,
            None => Self::default(),
        };
        let own_url = Some(config.connection_string().to_string()).filter(|u| !u.is_empty());
        config.apply_env()?;
        Ok((config, own_url))
    }

    /// Load configuration with precedence: file -> env -> defaults
    ///
    /// If a config file path is provided and exists, it's loaded first.
    /// Environment variables override file settings.
    pub fn load(config_path: Option<impl AsRef<Path>>) -> Result<Self, super::RagError> {
        // Start with defaults
        let mut config = Self::default();

        // Try to load from file if provided
        if let Some(path) = config_path {
            if path.as_ref().exists() {
                config = Self::from_file(path)?;
            }
        } else {
            // Try default config locations
            let default_paths = ["rag.toml", "config/rag.toml", ".rag.toml"];

            for path in &default_paths {
                if Path::new(path).exists() {
                    config = Self::from_file(path)?;
                    break;
                }
            }
        }

        // Override with environment variables. Knowledge-base ids are not
        // validated here -- the low-level raw-table tools load this too and
        // never touch them -- but by every knowledge-base user, on its final
        // settings: `load_explicit`, `declared_knowledge_base` and the
        // server's registry.
        config.apply_env()?;

        Ok(config)
    }

    /// Apply environment variable overrides to existing config
    pub fn apply_env(&mut self) -> Result<(), super::RagError> {
        if let Ok(url) =
            std::env::var("RAG_DATABASE_URL").or_else(|_| std::env::var("DATABASE_URL"))
        {
            self.database.connection_string = url;
        }

        if let Ok(size) = std::env::var("RAG_POOL_SIZE") {
            self.database.pool_size = size
                .parse()
                .map_err(|_| super::RagError::ConfigError("Invalid RAG_POOL_SIZE".into()))?;
        }

        if let Ok(secs) = std::env::var("RAG_STATEMENT_TIMEOUT") {
            self.database.statement_timeout_secs = secs.parse().map_err(|_| {
                super::RagError::ConfigError("Invalid RAG_STATEMENT_TIMEOUT".into())
            })?;
        }

        if let Ok(table) = std::env::var("RAG_TABLE_NAME") {
            self.embeddings.table_name = table;
        }

        if let Ok(model) = std::env::var("RAG_EMBEDDING_MODEL") {
            self.embeddings.model = Some(model);
        }

        if let Ok(dim) = std::env::var("RAG_EMBEDDING_DIM") {
            self.embeddings.dimension = dim
                .parse()
                .map_err(|_| super::RagError::ConfigError("Invalid RAG_EMBEDDING_DIM".into()))?;
        }

        if let Ok(max) = std::env::var("RAG_MAX_RESULTS") {
            self.search.max_results = max
                .parse()
                .map_err(|_| super::RagError::ConfigError("Invalid RAG_MAX_RESULTS".into()))?;
        }

        if let Ok(min) = std::env::var("RAG_MIN_SIMILARITY") {
            self.search.min_similarity = min
                .parse()
                .map_err(|_| super::RagError::ConfigError("Invalid RAG_MIN_SIMILARITY".into()))?;
        }

        if let Ok(metric) = std::env::var("RAG_DISTANCE_METRIC") {
            self.search.distance_metric = match metric.to_lowercase().as_str() {
                "cosine" => DistanceMetric::Cosine,
                "l2" | "euclidean" => DistanceMetric::L2,
                "inner_product" | "ip" | "dot" => DistanceMetric::InnerProduct,
                _ => {
                    return Err(super::RagError::ConfigError(format!(
                        "Invalid RAG_DISTANCE_METRIC: {}",
                        metric
                    )));
                }
            };
        }

        Ok(())
    }

    /// Validate the configuration
    pub fn validate(&self) -> Result<(), super::RagError> {
        if self.database.connection_string.is_empty() {
            return Err(super::RagError::ConfigError(
                "Database connection string is required. Set RAG_DATABASE_URL or provide in config file.".into()
            ));
        }

        self.validate_settings()
    }

    /// Save configuration to a TOML file
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), super::RagError> {
        let content = toml::to_string_pretty(self).map_err(|e| {
            super::RagError::ConfigError(format!("Failed to serialize config: {}", e))
        })?;

        std::fs::write(path, content).map_err(|e| {
            super::RagError::ConfigError(format!("Failed to write config file: {}", e))
        })?;

        Ok(())
    }

    // Builder-style methods for backward compatibility

    /// Set the embeddings table name
    pub fn with_table(mut self, table_name: impl Into<String>) -> Self {
        self.embeddings.table_name = table_name.into();
        self
    }

    /// Set the embedding dimension
    pub fn with_dim(mut self, dim: usize) -> Self {
        self.embeddings.dimension = dim;
        self
    }

    /// Set the maximum number of search results
    pub fn with_max_results(mut self, max: usize) -> Self {
        self.search.max_results = max;
        self
    }

    /// Set the minimum similarity threshold
    pub fn with_min_similarity(mut self, min: f32) -> Self {
        self.search.min_similarity = min.clamp(-1.0, 1.0);
        self
    }

    /// Set the distance metric
    pub fn with_distance_metric(mut self, metric: DistanceMetric) -> Self {
        self.search.distance_metric = metric;
        self
    }

    /// Set the connection pool size
    pub fn with_pool_size(mut self, size: usize) -> Self {
        self.database.pool_size = size;
        self
    }

    // Accessors for backward compatibility

    pub fn connection_string(&self) -> &str {
        &self.database.connection_string
    }

    pub fn table_name(&self) -> &str {
        &self.embeddings.table_name
    }

    pub fn embedding_dim(&self) -> usize {
        self.embeddings.dimension
    }

    pub fn max_results(&self) -> usize {
        self.search.max_results
    }

    pub fn min_similarity(&self) -> f32 {
        self.search.min_similarity
    }

    pub fn distance_metric(&self) -> DistanceMetric {
        self.search.distance_metric
    }

    pub fn pool_size(&self) -> usize {
        self.database.pool_size
    }

    /// Get the statement timeout in seconds (0 means disabled)
    pub fn statement_timeout_secs(&self) -> u64 {
        self.database.statement_timeout_secs
    }

    /// Get the configured index type
    pub fn index_type(&self) -> IndexType {
        self.embeddings.index_type()
    }

    /// Get the configured search type
    pub fn search_type(&self) -> SearchType {
        self.search.search_type
    }

    /// Get the RRF k parameter for hybrid search
    pub fn rrf_k(&self) -> u32 {
        self.search.rrf_k
    }

    /// Get the hybrid search oversampling factor
    pub fn hybrid_oversampling(&self) -> u32 {
        self.search.hybrid_oversampling
    }

    /// Get the text search language configuration
    pub fn text_search_language(&self) -> &str {
        &self.search.text_search_language
    }
}

/// Generate an example configuration file
pub fn example_config() -> &'static str {
    r#"# RAG Configuration
# This file configures the Retrieval-Augmented Generation system

# The knowledge bases the server serves, each isolated in its own table
# named <embeddings.table_name>_<id> (ids: lowercase letters, digits, _).
# Must come before any [section]. Omitted, a single knowledge base named
# "default" is served (table embeddings_default).
knowledge_bases = ["default"]

[database]
# PostgreSQL connection string (required)
# Can also be set via RAG_DATABASE_URL or DATABASE_URL environment variable
connection_string = "postgres://user:password@localhost:5432/mydb"

# Connection pool size
pool_size = 10

# Connection timeout in seconds
connect_timeout_secs = 30

# Statement timeout in seconds applied to every pooled connection (0 disables)
# Can also be set via the RAG_STATEMENT_TIMEOUT environment variable
statement_timeout_secs = 300

[embeddings]
# Prefix of the knowledge bases' tables (each is <table_name>_<id>; the
# raw-table `llama-rs rag` tools use the name as is)
table_name = "embeddings"

# The GGUF embedding model that embeds chunks and queries (required to
# ingest or retrieve; relative to this file). Its output size must equal
# `dimension`. Can also be set via RAG_EMBEDDING_MODEL.
# model = "models/all-MiniLM-L6-v2.gguf"

# Dimension of embedding vectors: the embedding model's output size
# Common values:
#   - 384: all-MiniLM-L6-v2, all-MiniLM-L12-v2
#   - 768: all-mpnet-base-v2, BERT-base
#   - 2048: LLaMA-7B (hidden_size)
#   - 4096: LLaMA-13B/70B (hidden_size)
dimension = 384

# Index type: "hnsw" (default, recommended), "ivfflat", or "none"
index_type = "hnsw"

# HNSW parameters (only used when index_type = "hnsw")
hnsw_m = 16                  # Max connections per node (higher = better recall, more memory)
hnsw_ef_construction = 64    # Construction search depth (higher = better index, slower build)

# IVFFlat parameters (only used when index_type = "ivfflat")
# ivfflat_lists = 100        # Number of inverted lists

[search]
# Maximum number of results to return from similarity search
max_results = 5

# Minimum similarity score (0.0 to 1.0) for results to be included
min_similarity = 0.5

# Distance metric for similarity search
# Options: "cosine" (default), "l2", "inner_product"
distance_metric = "cosine"

# Search type: "semantic" (vector only) or "hybrid" (vector + keyword with RRF)
search_type = "semantic"

# RRF constant for hybrid search (higher = more weight to lower-ranked results)
rrf_k = 60

# Oversampling factor for hybrid search (fetch N * this many candidates before fusion)
hybrid_oversampling = 2

# PostgreSQL text search configuration language
text_search_language = "english"
"#
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Only a URL the discovered file states itself is returned (never an
    /// environment `DATABASE_URL`, which may be another application's);
    /// with no file found there is none.
    #[test]
    fn discover_returns_only_the_files_own_url() {
        let dir = std::env::temp_dir().join(format!("llama-rs-discover-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let with_url = dir.join("with_url.toml");
        std::fs::write(
            &with_url,
            "[database]\nconnection_string = \"postgres://file/db\"\n",
        )
        .unwrap();
        let without_url = dir.join("without_url.toml");
        std::fs::write(&without_url, "knowledge_bases = [\"hr\"]\n").unwrap();
        let missing = dir.join("missing.toml");

        let (_, url) = RagConfig::discover_among(&[&missing, &with_url]).unwrap();
        assert_eq!(url.as_deref(), Some("postgres://file/db"));
        let (config, url) = RagConfig::discover_among(&[&without_url]).unwrap();
        assert_eq!(url, None);
        assert_eq!(config.knowledge_bases, ["hr"]);
        let (_, url) = RagConfig::discover_among(&[&missing]).unwrap();
        assert_eq!(url, None);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A relative embedding model path is the settings file's, not the
    /// working directory's.
    #[test]
    fn a_relative_embedding_model_is_resolved_against_the_file() {
        let dir = std::env::temp_dir().join(format!("llama-rs-model-path-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("rag.toml");
        std::fs::write(&file, "[embeddings]\nmodel = \"models/e.gguf\"\n").unwrap();
        let config = RagConfig::from_file(&file).unwrap();
        assert_eq!(
            config.embeddings.model.as_deref().map(Path::new),
            Some(dir.join("models/e.gguf").as_path())
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Store settings are checked at load: dimension, result count and
    /// similarity bounds.
    #[test]
    fn validate_settings_refuses_unusable_values() {
        assert!(RagConfig::default().validate_settings().is_ok());
        assert!(
            RagConfig::default()
                .with_dim(0)
                .validate_settings()
                .is_err()
        );
        assert!(
            RagConfig::default()
                .with_max_results(0)
                .validate_settings()
                .is_err()
        );
        assert!(
            RagConfig::default()
                .with_max_results(super::super::MAX_RETRIEVAL_RESULTS + 1)
                .validate_settings()
                .is_err()
        );
        let mut out_of_range = RagConfig::default();
        out_of_range.search.min_similarity = 1.5;
        assert!(out_of_range.validate_settings().is_err());
    }

    /// Declared knowledge-base ids map to their own tables, and only ids
    /// that can safely name one are accepted.
    #[test]
    fn knowledge_bases_get_their_own_tables_and_valid_ids() {
        let mut config = RagConfig::default();
        assert_eq!(
            config.knowledge_base_ids(),
            vec![DEFAULT_KNOWLEDGE_BASE.to_string()]
        );
        config.knowledge_bases = vec!["hr".into(), "public_2".into()];
        assert!(config.validate_knowledge_bases().is_ok());
        assert_eq!(
            config.for_knowledge_base("hr").table_name(),
            "embeddings_hr"
        );
        assert_eq!(
            config.table_name(),
            "embeddings",
            "the base config is unchanged"
        );
        for bad in [
            vec!["HR".to_string()],
            vec!["a-b".to_string()],
            vec![String::new()],
            vec!["x; drop table y".to_string()],
            vec!["hr".to_string(), "hr".to_string()],
            vec!["k".repeat(50)],
            vec!["hr".to_string(), "hr_id_seq".to_string()],
            vec!["hr".to_string(), "hr_embedding_idx".to_string()],
            vec!["pkey".to_string()],
            vec!["id_seq".to_string()],
        ] {
            config.knowledge_bases = bad.clone();
            assert!(config.validate_knowledge_bases().is_err(), "{bad:?}");
        }
        // A schema prefix does not count toward the per-identifier limit.
        config.knowledge_bases = vec!["k".repeat(21)];
        config.embeddings.table_name = "knowledge_store.embeddings".to_string();
        assert!(config.validate_knowledge_bases().is_ok());
        config.embeddings.table_name = "embeddings".to_string();
        // The implicit `default` is checked too: a base table name long
        // enough to push its table past 63 bytes is refused.
        config.knowledge_bases.clear();
        config.embeddings.table_name = "t".repeat(45);
        assert!(config.validate_knowledge_bases().is_err());
    }

    /// The generated example config parses under the strict key rules and
    /// declares the default knowledge base.
    #[test]
    fn example_config_parses_and_declares_default() {
        let config: RagConfig = toml::from_str(example_config()).expect("example parses");
        assert_eq!(
            config.knowledge_base_ids(),
            vec![DEFAULT_KNOWLEDGE_BASE.to_string()]
        );
        assert!(config.validate_knowledge_bases().is_ok());
    }

    /// A config file's knowledge-base list is validated when it loads.
    #[test]
    fn a_bad_knowledge_base_list_fails_the_file_load() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("rag.toml");
        std::fs::write(&path, "knowledge_bases = [\"ok\", \"Not-OK\"]\n").unwrap();
        assert!(RagConfig::load_explicit(&path).is_err());
        assert!(
            RagConfig::load(Some(&path)).is_ok(),
            "the raw-table tools' load does not judge knowledge bases"
        );
        // Written under a section header, it is refused, not dropped.
        std::fs::write(
            &path,
            "[database]\nconnection_string = \"x\"\nknowledge_bases = [\"hr\"]\n",
        )
        .unwrap();
        let err = RagConfig::load(Some(&path)).unwrap_err().to_string();
        assert!(err.contains("knowledge_bases"), "{err}");
        // At any depth, and in an array of tables, too.
        std::fs::write(&path, "[database.extra]\nknowledge_bases = [\"hr\"]\n").unwrap();
        assert!(RagConfig::load(Some(&path)).is_err());
        std::fs::write(&path, "[[x]]\nknowledge_bases = [\"hr\"]\n").unwrap();
        assert!(RagConfig::load(Some(&path)).is_err());
        // A misspelled key is refused too, not dropped.
        std::fs::write(&path, "knowledge_base = [\"hr\"]\n").unwrap();
        assert!(RagConfig::load(Some(&path)).is_err());
        std::fs::write(&path, "knowledge_bases = [\"hr\"]\n").unwrap();
        let config = RagConfig::load(Some(&path)).unwrap();
        assert_eq!(config.knowledge_bases, vec!["hr".to_string()]);
        assert_eq!(
            config.declared_knowledge_base("hr").unwrap().table_name(),
            "embeddings_hr"
        );
        assert!(config.declared_knowledge_base("other").is_err());
    }

    #[test]
    fn test_index_type_default_is_hnsw() {
        let idx = IndexType::default();
        assert_eq!(
            idx,
            IndexType::Hnsw {
                m: 16,
                ef_construction: 64
            }
        );
    }

    #[test]
    fn test_index_type_hnsw_sql() {
        let idx = IndexType::Hnsw {
            m: 32,
            ef_construction: 128,
        };
        let (method, ops, with_clause) = idx.index_sql("vector_cosine_ops");
        assert_eq!(method, "hnsw");
        assert_eq!(ops, "vector_cosine_ops");
        assert_eq!(with_clause, "WITH (m = 32, ef_construction = 128)");
    }

    #[test]
    fn test_index_type_ivfflat_sql() {
        let idx = IndexType::IvfFlat { lists: 200 };
        let (method, ops, with_clause) = idx.index_sql("vector_l2_ops");
        assert_eq!(method, "ivfflat");
        assert_eq!(ops, "vector_l2_ops");
        assert_eq!(with_clause, "WITH (lists = 200)");
    }

    #[test]
    fn test_search_config_defaults() {
        let sc = SearchConfig::default();
        assert_eq!(sc.search_type, SearchType::Semantic);
        assert_eq!(sc.rrf_k, 60);
        assert_eq!(sc.hybrid_oversampling, 2);
        assert_eq!(sc.text_search_language, "english");
        assert_eq!(sc.max_results, 5);
        assert!((sc.min_similarity - 0.5).abs() < f32::EPSILON);
        assert_eq!(sc.distance_metric, DistanceMetric::Cosine);
    }

    #[test]
    fn test_config_toml_roundtrip() {
        let config = RagConfig::new("postgres://localhost/test")
            .with_table("docs")
            .with_dim(768)
            .with_max_results(10)
            .with_min_similarity(0.7)
            .with_distance_metric(DistanceMetric::L2);

        let toml_str = toml::to_string_pretty(&config).expect("serialize");
        let parsed: RagConfig = toml::from_str(&toml_str).expect("deserialize");

        assert_eq!(parsed.connection_string(), "postgres://localhost/test");
        assert_eq!(parsed.table_name(), "docs");
        assert_eq!(parsed.embedding_dim(), 768);
        assert_eq!(parsed.max_results(), 10);
        assert!((parsed.min_similarity() - 0.7).abs() < f32::EPSILON);
        assert_eq!(parsed.distance_metric(), DistanceMetric::L2);
        assert_eq!(parsed.search_type(), SearchType::Semantic);
        assert_eq!(parsed.rrf_k(), 60);
        assert_eq!(parsed.hybrid_oversampling(), 2);
        assert_eq!(parsed.text_search_language(), "english");
        assert_eq!(
            parsed.index_type(),
            IndexType::Hnsw {
                m: 16,
                ef_construction: 64
            }
        );
    }

    #[test]
    fn test_index_type_serde() {
        let toml_str = r#"
[database]
connection_string = "postgres://localhost/test"

[embeddings]
table_name = "embeddings"
dimension = 384
index_type = "ivfflat"
ivfflat_lists = 200

[search]
search_type = "hybrid"
rrf_k = 30
hybrid_oversampling = 4
text_search_language = "spanish"
"#;

        let config: RagConfig = toml::from_str(toml_str).expect("deserialize");
        assert_eq!(config.index_type(), IndexType::IvfFlat { lists: 200 });
        assert_eq!(config.search_type(), SearchType::Hybrid);
        assert_eq!(config.rrf_k(), 30);
        assert_eq!(config.hybrid_oversampling(), 4);
        assert_eq!(config.text_search_language(), "spanish");
    }
}
