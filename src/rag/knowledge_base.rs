//! Knowledge Base - AWS Bedrock-style RAG interface
//!
//! This module provides a high-level Knowledge Base abstraction similar to
//! AWS Bedrock Knowledge Bases, with features like:
//!
//! - Multiple data source types (files, directories, URLs)
//! - Configurable chunking strategies (fixed, semantic, hierarchical)
//! - Hybrid search (semantic + keyword)
//! - Result reranking
//! - Source citations
//! - Retrieve and Generate (RAG) pipeline
//!
//! # Example
//!
//! ```rust,ignore
//! use llama_rs::rag::{KnowledgeBase, KnowledgeBaseConfig, DataSource, ChunkingStrategy};
//!
//! // Create a knowledge base
//! let kb = KnowledgeBase::create(KnowledgeBaseConfig {
//!     name: "my-kb".into(),
//!     description: Some("My knowledge base".into()),
//!     chunking: ChunkingStrategy::FixedSize {
//!         max_tokens: 300,
//!         overlap_percentage: 20
//!     },
//!     ..Default::default()
//! }).await?;
//!
//! // Ingest data
//! kb.ingest(DataSource::Directory {
//!     path: "./docs".into(),
//!     pattern: Some("**/*.md".into()),
//! }).await?;
//!
//! // Retrieve and generate
//! let response = kb.retrieve_and_generate(
//!     "What is the main feature?",
//!     RetrievalConfig::default(),
//! ).await?;
//!
//! println!("Answer: {}", response.output);
//! for citation in response.citations {
//!     println!("Source: {} (score: {:.2})", citation.source, citation.score);
//! }
//! ```

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use crate::backend::Backend;
use crate::model::LlamaModel;
use crate::tokenizer::Tokenizer;

use super::{
    Document, EmbeddingGenerator, MetadataFilter, NewDocument, RagConfig, RagError, RagResult,
    RagStore, SearchType, TextChunker, TextEmbedder,
};

// =============================================================================
// Configuration Types
// =============================================================================

/// Knowledge base configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KnowledgeBaseConfig {
    /// Unique name for the knowledge base
    pub name: String,

    /// Optional description
    #[serde(default)]
    pub description: Option<String>,

    /// RAG store configuration
    #[serde(default)]
    pub storage: RagConfig,

    /// Chunking strategy for documents
    #[serde(default)]
    pub chunking: ChunkingStrategy,

    /// Search/retrieval configuration
    #[serde(default)]
    pub retrieval: RetrievalConfig,

    /// Whether to enable hybrid search (semantic + keyword): `true` makes
    /// [`KnowledgeBase::create`] / [`KnowledgeBase::connect`] use a hybrid
    /// store (`storage.search.search_type = hybrid`), whose table has the
    /// keyword column hybrid retrieval reads. `false` leaves the storage's
    /// own search type.
    #[serde(default)]
    pub hybrid_search: bool,

    /// Reranking configuration
    #[serde(default)]
    pub reranking: Option<RerankingConfig>,
}

impl Default for KnowledgeBaseConfig {
    fn default() -> Self {
        Self {
            name: "default".into(),
            description: None,
            storage: RagConfig::default(),
            chunking: ChunkingStrategy::default(),
            retrieval: RetrievalConfig::default(),
            hybrid_search: false,
            reranking: None,
        }
    }
}

impl KnowledgeBaseConfig {
    /// `hybrid_search` applied to the storage: a hybrid store when it is
    /// set, so the flag is what retrieval and the table's columns follow.
    fn with_hybrid_storage(mut self) -> Self {
        if self.hybrid_search {
            self.storage.search.search_type = SearchType::Hybrid;
        }
        self
    }
}

/// Chunking strategy for splitting documents
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ChunkingStrategy {
    /// No chunking - store documents as-is
    None,

    /// Fixed size chunks with optional overlap
    FixedSize {
        /// Maximum tokens per chunk (approximate, based on chars/4)
        max_tokens: usize,
        /// Overlap percentage between chunks (0-50)
        overlap_percentage: u8,
    },

    /// Semantic chunking - split on sentence/paragraph boundaries
    Semantic {
        /// Maximum tokens per chunk
        max_tokens: usize,
        /// Buffer size for boundary detection
        buffer_size: usize,
    },

    /// Hierarchical chunking - parent/child relationships
    Hierarchical {
        /// Parent chunk max tokens
        parent_max_tokens: usize,
        /// Child chunk max tokens
        child_max_tokens: usize,
        /// Overlap percentage for child chunks
        child_overlap_percentage: u8,
    },
}

impl Default for ChunkingStrategy {
    fn default() -> Self {
        Self::FixedSize {
            max_tokens: 300,
            overlap_percentage: 20,
        }
    }
}

/// Search/retrieval configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrievalConfig {
    /// Maximum number of results to retrieve
    #[serde(default = "default_max_results")]
    pub max_results: usize,

    /// Minimum similarity score (0.0-1.0)
    #[serde(default = "default_min_score")]
    pub min_score: f32,

    /// Search type to run; `None` runs the knowledge base's own
    /// (`storage.search.search_type`). An override can only ask for what
    /// the store supports: hybrid needs the table's keyword column.
    #[serde(default)]
    pub search_type: Option<SearchType>,

    /// Optional metadata filter
    #[serde(skip)]
    pub filter: Option<MetadataFilter>,

    /// Override prompt template for generation
    #[serde(default)]
    pub prompt_template: Option<String>,
}

fn default_max_results() -> usize {
    5
}
fn default_min_score() -> f32 {
    0.5
}

impl RetrievalConfig {
    /// The retrieval defaults a store's own settings give: its
    /// `search.max_results` and `search.min_similarity`, and its search type.
    pub fn for_store(storage: &RagConfig) -> Self {
        Self {
            max_results: storage.max_results(),
            min_score: storage.min_similarity(),
            ..Self::default()
        }
    }
}

impl Default for RetrievalConfig {
    fn default() -> Self {
        Self {
            max_results: 5,
            min_score: 0.5,
            search_type: None,
            filter: None,
            prompt_template: None,
        }
    }
}

/// Reranking configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RerankingConfig {
    /// Number of candidates to fetch before reranking
    pub num_candidates: usize,
    /// Reranking model/method
    pub method: RerankingMethod,
}

/// Reranking methods
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum RerankingMethod {
    /// Simple score-based reranking
    ScoreBased,
    /// Cross-encoder reranking (requires model)
    CrossEncoder { model_path: String },
    /// Reciprocal Rank Fusion for hybrid search
    RRF { k: usize },
}

// =============================================================================
// Data Sources
// =============================================================================

/// Data source for ingestion
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DataSource {
    /// Single file
    File { path: PathBuf },

    /// Directory of files
    Directory {
        path: PathBuf,
        /// Optional glob pattern (e.g., "**/*.md")
        pattern: Option<String>,
        /// Recursive search
        #[serde(default = "default_true")]
        recursive: bool,
        /// Also remove the chunks of files once ingested from under this
        /// directory that no longer exist on this host's disk (deleted
        /// since). Off by default: with a database shared by several
        /// hosts or pipelines, a file absent here may be another's. Only
        /// file-origin rows are ever pruned.
        #[serde(default)]
        prune: bool,
    },

    /// Raw text content
    Text {
        content: String,
        /// Source identifier for citations
        source_id: String,
        /// Optional metadata
        metadata: Option<serde_json::Value>,
    },

    /// Web URL (for future implementation)
    Url {
        url: String,
        /// Crawl depth (0 = single page)
        #[serde(default)]
        depth: usize,
    },

    /// S3-style object storage path
    ObjectStorage {
        /// Bucket/container name
        bucket: String,
        /// Object prefix/path
        prefix: String,
        /// Endpoint URL (for S3-compatible services)
        endpoint: Option<String>,
    },
}

fn default_true() -> bool {
    true
}

/// Result of data source ingestion
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IngestionResult {
    /// Number of documents processed
    pub documents_processed: usize,
    /// Number of chunks created
    pub chunks_created: usize,
    /// Failed documents (path/id -> error message)
    pub failures: HashMap<String, String>,
    /// Metadata about the ingestion
    pub metadata: IngestionMetadata,
}

/// Metadata about an ingestion job
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IngestionMetadata {
    /// Data source identifier
    pub source_id: String,
    /// Timestamp
    pub timestamp: String,
    /// Chunking strategy used
    pub chunking_strategy: String,
    /// Total characters processed
    pub total_characters: usize,
}

// =============================================================================
// Retrieval and Generation
// =============================================================================

/// Retrieved chunk with metadata
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrievedChunk {
    /// Chunk content
    pub content: String,
    /// Similarity/relevance score
    pub score: f32,
    /// Source document/location
    pub source: SourceLocation,
    /// Document metadata
    pub metadata: Option<serde_json::Value>,
}

/// Source location for citations
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceLocation {
    /// Source type (file, url, etc.)
    pub source_type: String,
    /// Source identifier (path, URL, etc.)
    pub uri: String,
    /// Optional location within source
    pub location: Option<TextLocation>,
}

/// Location within a text document
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TextLocation {
    /// Start character offset
    pub start: usize,
    /// End character offset
    pub end: usize,
}

/// Citation in a generated response
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Citation {
    /// Text span in the generated output that this citation supports
    pub generated_text_span: Option<TextLocation>,
    /// Source location
    pub source: SourceLocation,
    /// Relevance score
    pub score: f32,
    /// Retrieved content that supports this citation
    pub content: String,
}

/// Retrieve-only response
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrievalResponse {
    /// Retrieved chunks
    pub chunks: Vec<RetrievedChunk>,
    /// Query that was used
    pub query: String,
    /// Next token for pagination (if applicable)
    pub next_token: Option<String>,
}

/// Retrieve and Generate response
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrieveAndGenerateResponse {
    /// Generated output text
    pub output: String,
    /// Citations for the generated content
    pub citations: Vec<Citation>,
    /// Retrieved chunks used for generation
    pub retrieved_chunks: Vec<RetrievedChunk>,
    /// Guardrail action taken (if any)
    pub guardrail_action: Option<String>,
}

// =============================================================================
// Reranking
// =============================================================================

/// Rerank retrieved chunks according to the given reranking configuration.
///
/// - `ScoreBased` — sort by score descending.
/// - `RRF { k }` — sort by score descending (RRF scoring already happened at store level).
/// - `CrossEncoder { model_path }` — log a warning and fall back to score-based sort.
pub fn rerank(mut chunks: Vec<RetrievedChunk>, config: &RerankingConfig) -> Vec<RetrievedChunk> {
    match &config.method {
        RerankingMethod::ScoreBased => {
            chunks.sort_by(|a, b| {
                b.score
                    .partial_cmp(&a.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
        }
        RerankingMethod::RRF { k: _ } => {
            // RRF scoring already happened at the store level; just sort by score descending.
            chunks.sort_by(|a, b| {
                b.score
                    .partial_cmp(&a.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
        }
        RerankingMethod::CrossEncoder { model_path } => {
            tracing::warn!(
                "CrossEncoder reranking with model '{}' is not yet implemented; falling back to score-based sort",
                model_path
            );
            chunks.sort_by(|a, b| {
                b.score
                    .partial_cmp(&a.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
        }
    }
    chunks
}

// =============================================================================
// Knowledge Base Implementation
// =============================================================================

/// Knowledge Base - high-level RAG interface
pub struct KnowledgeBase {
    /// Shared (an `Arc`): a server opening one per request clones a pointer,
    /// not the config tree.
    config: Arc<KnowledgeBaseConfig>,
    store: RagStore,
    /// What embeds chunks and queries. Without one, ingesting and
    /// retrieving are errors (never a made-up vector).
    embedder: Option<Arc<dyn TextEmbedder>>,
    /// Caps the embedding jobs running at once (shared by everything that
    /// embeds with one model, e.g. a server's requests): each is a model
    /// forward pass per text on a blocking thread, so an unbounded burst
    /// would take every core and starve other work. `None`: unbounded.
    embed_permits: Option<Arc<tokio::sync::Semaphore>>,
}

impl KnowledgeBase {
    /// Create a new knowledge base: its table only if missing
    /// (`RagStore::ensure_table`, the server's own rule: an existing table
    /// gets no DDL, a created one is marked as the store's own), then its
    /// indexes (`RagStore::ensure_indexes`; a failed build is logged, not
    /// returned -- rows need no index). An IVFFlat index waits until
    /// the table has rows to train on, so after ingesting into one call
    /// [`Self::ensure_indexes`] again (the server does this after each
    /// ingest).
    pub async fn create(config: KnowledgeBaseConfig) -> RagResult<Self> {
        let config = config.with_hybrid_storage();
        let store = RagStore::connect(config.storage.clone()).await?;
        let created = store.ensure_table().await?;
        // A new (empty) table's indexes build at once; an existing table's
        // are left to `ensure_indexes` after an ingest -- a build on a large
        // table can take minutes and must never hold up the ingest itself.
        // Rows need no index: a build that cannot run now (a role without
        // CREATE, a transient failure) is reported, never a reason to refuse
        // the knowledge base.
        if created && let Err(e) = store.ensure_indexes().await {
            tracing::warn!(
                table = config.storage.table_name(),
                "building the knowledge base's indexes failed: {e}"
            );
        }

        Ok(Self {
            config: Arc::new(config),
            store,
            embedder: None,
            embed_permits: None,
        })
    }

    /// Rebuild every index of this knowledge base's table that differs from
    /// its configuration (see `RagStore::reindex`): what `kb-reindex` runs
    /// after the distance metric, index type or parameters changed.
    pub async fn reindex(&self) -> RagResult<super::store::IndexState> {
        self.store.reindex().await
    }

    /// Whether this knowledge base can serve hybrid search: a hybrid store
    /// whose table has the keyword column (one created as semantic has
    /// none, and is never altered to add it).
    pub async fn supports_keyword_search(&self) -> RagResult<bool> {
        self.store.supports_keyword_search().await
    }

    /// Build any index missing on this knowledge base's table, if the
    /// table is one a store created (see `RagStore::ensure_indexes`): what
    /// a CLI ingest calls when done, as the server does after each ingest.
    pub async fn ensure_indexes(&self) -> RagResult<super::store::IndexState> {
        self.store.ensure_indexes().await
    }

    /// Whether this knowledge base's table exists yet (no DDL): what a
    /// read-only command checks, reporting a missing table as empty
    /// instead of creating it.
    pub async fn table_exists(&self) -> RagResult<bool> {
        self.store.table_exists().await
    }

    /// A knowledge base over an already-connected store (one sharing a
    /// pool, see `RagStore::for_table_config`): no new connection.
    pub fn with_store(config: Arc<KnowledgeBaseConfig>, store: RagStore) -> Self {
        Self {
            config,
            store,
            embedder: None,
            embed_permits: None,
        }
    }

    /// Connect to an existing knowledge base
    pub async fn connect(config: KnowledgeBaseConfig) -> RagResult<Self> {
        let config = config.with_hybrid_storage();
        let store = RagStore::connect(config.storage.clone()).await?;
        Ok(Self {
            config: Arc::new(config),
            store,
            embedder: None,
            embed_permits: None,
        })
    }

    /// Attach an embedding generator to this knowledge base
    pub fn with_embedding_generator(self, emb_gen: EmbeddingGenerator) -> Self {
        self.with_embedder(Arc::new(emb_gen))
    }

    /// Attach the embedder that embeds this knowledge base's chunks and
    /// queries (shared: one loaded model serves every knowledge base). Its
    /// vectors must be `storage.embeddings.dimension` long.
    pub fn with_embedder(mut self, embedder: Arc<dyn TextEmbedder>) -> Self {
        self.embedder = Some(embedder);
        self
    }

    /// Run at most as many embedding jobs at once as `permits` allows,
    /// waiting for a permit before each (see `embed_permits`).
    pub fn with_embedding_limit(mut self, permits: Arc<tokio::sync::Semaphore>) -> Self {
        self.embed_permits = Some(permits);
        self
    }

    /// Get the knowledge base name
    pub fn name(&self) -> &str {
        &self.config.name
    }

    /// Get the knowledge base configuration
    pub fn config(&self) -> &KnowledgeBaseConfig {
        &self.config
    }

    /// Ingest data from a source
    pub async fn ingest(&self, source: DataSource) -> RagResult<IngestionResult> {
        let mut result = IngestionResult {
            documents_processed: 0,
            chunks_created: 0,
            failures: HashMap::new(),
            metadata: IngestionMetadata {
                source_id: self.source_id(&source),
                timestamp: chrono_now(),
                chunking_strategy: format!("{:?}", self.config.chunking),
                total_characters: 0,
            },
        };

        match source {
            DataSource::File { path } => {
                self.ingest_file(&path, file_source_id(&path), &mut result)
                    .await?;
            }
            DataSource::Directory {
                path,
                pattern,
                recursive,
                prune,
            } => {
                self.ingest_directory(&path, pattern.as_deref(), recursive, prune, &mut result)
                    .await?;
            }
            DataSource::Text {
                content,
                source_id,
                metadata,
            } => {
                self.ingest_text(&content, &source_id, ORIGIN_DOCUMENT, metadata, &mut result)
                    .await?;
                result.documents_processed += 1;
            }
            DataSource::Url { url, depth: _ } => {
                result
                    .failures
                    .insert(url, "URL ingestion not yet implemented".into());
            }
            DataSource::ObjectStorage {
                bucket,
                prefix,
                endpoint: _,
            } => {
                result.failures.insert(
                    format!("{}:{}", bucket, prefix),
                    "Object storage ingestion not yet implemented".into(),
                );
            }
        }

        Ok(result)
    }

    /// Retrieve relevant chunks for a query.
    ///
    /// Returns [`RagError::Unsupported`] for a hybrid request on a knowledge
    /// base whose store is not hybrid, an empty query, or `max_results`
    /// outside `1..=`[`MAX_RETRIEVAL_RESULTS`].
    pub async fn retrieve(
        &self,
        query: &str,
        config: Option<RetrievalConfig>,
    ) -> RagResult<RetrievalResponse> {
        let config = config.unwrap_or_else(|| self.config.retrieval.clone());
        let checked = validate_retrieval(&self.config.storage, query, config)?;
        self.retrieve_checked(query, checked).await
    }

    /// [`Self::retrieve`] for a request already checked by
    /// [`validate_retrieval`] (a server checks before opening the store):
    /// the checks are not run again.
    pub async fn retrieve_checked(
        &self,
        query: &str,
        checked: CheckedRetrieval,
    ) -> RagResult<RetrievalResponse> {
        let CheckedRetrieval {
            config,
            search_type,
        } = checked;
        // Whether the table can serve a hybrid search (one created as
        // semantic has no keyword column): refused before the query is
        // embedded.
        if search_type == SearchType::Hybrid && !self.store.supports_keyword_search().await? {
            return Err(RagError::Unsupported(
                super::store::NO_KEYWORD_COLUMN.into(),
            ));
        }

        let query_embedding = self.embed_query(query).await?;
        let docs = if search_type == SearchType::Hybrid {
            self.store
                .search_hybrid_with_threshold(
                    &query_embedding,
                    query,
                    Some(config.max_results),
                    config.filter,
                    config.min_score,
                )
                .await?
        } else {
            self.store
                .search_with_threshold(
                    &query_embedding,
                    Some(config.max_results),
                    config.filter,
                    config.min_score,
                )
                .await?
        };

        let mut chunks: Vec<RetrievedChunk> = docs
            .into_iter()
            .filter(|d| passes_min_score(search_type, d.score, config.min_score))
            .map(|d| self.doc_to_chunk(d))
            .collect();

        // Apply reranking if configured
        if let Some(reranking_config) = &self.config.reranking {
            chunks = rerank(chunks, reranking_config);
        }

        Ok(RetrievalResponse {
            chunks,
            query: query.to_string(),
            next_token: None,
        })
    }

    /// Retrieve and generate a response
    ///
    /// This combines retrieval with LLM generation. In practice, you would
    /// pass the retrieved context to your LLM for generation.
    pub async fn retrieve_and_generate(
        &self,
        query: &str,
        config: Option<RetrievalConfig>,
    ) -> RagResult<RetrieveAndGenerateResponse> {
        let config = config.unwrap_or_else(|| self.config.retrieval.clone());
        let checked = validate_retrieval(&self.config.storage, query, config)?;
        self.retrieve_and_generate_checked(query, checked).await
    }

    /// [`Self::retrieve_and_generate`] for a request already checked by
    /// [`validate_retrieval`].
    pub async fn retrieve_and_generate_checked(
        &self,
        query: &str,
        checked: CheckedRetrieval,
    ) -> RagResult<RetrieveAndGenerateResponse> {
        let config = checked.config.clone();

        // Retrieve relevant chunks
        let retrieval = self.retrieve_checked(query, checked).await?;

        // Build context from retrieved chunks
        let context = self.build_context(&retrieval.chunks);

        // Build prompt
        let prompt = if let Some(template) = &config.prompt_template {
            fill_template(template, &context, query)
        } else {
            self.default_prompt(&context, query)
        };

        // Create citations from retrieved chunks
        let citations: Vec<Citation> = retrieval
            .chunks
            .iter()
            .map(|chunk| Citation {
                generated_text_span: None, // Would be filled by actual generation
                source: chunk.source.clone(),
                score: chunk.score,
                content: chunk.content.clone(),
            })
            .collect();

        // Note: Actual LLM generation would happen here
        // For now, return the prompt as output (user should pass to LLM)
        Ok(RetrieveAndGenerateResponse {
            output: prompt,
            citations,
            retrieved_chunks: retrieval.chunks,
            guardrail_action: None,
        })
    }

    /// Sync the knowledge base (re-process all data sources)
    pub async fn sync(&self) -> RagResult<()> {
        // In a full implementation, this would track data sources
        // and re-ingest changed/new documents
        Ok(())
    }

    /// Delete the knowledge base
    pub async fn delete(&self) -> RagResult<()> {
        self.store.clear().await?;
        Ok(())
    }

    /// Delete the chunks stored under `source` exactly as stored -- a
    /// client's document id, or one file's source (as `kb-ingest` printed
    /// it) -- from either origin. Exact only: a source is a name, never a
    /// prefix (a document id that reads like a directory removes nothing
    /// else) and never resolved on the filesystem; for a file or directory
    /// path, see [`Self::delete_path`]. Removed under the lock a re-ingest
    /// takes. An empty source is refused. Returns how many chunks were
    /// removed.
    pub async fn delete_source(&self, source: &str) -> RagResult<u64> {
        if source.trim().is_empty() {
            return Err(RagError::Unsupported(
                "the source to delete is empty".into(),
            ));
        }
        self.remove_targets(vec![
            (source.to_string(), ORIGIN_FILE),
            (source.to_string(), ORIGIN_DOCUMENT),
        ])
        .await
    }

    /// Delete the chunks ingested from the file or directory at `path`,
    /// resolved as ingest stores it (see `file_source_id`; it need not
    /// exist any more): the file's chunks, or every file's under the
    /// directory. Files only -- a client document is never matched. An
    /// empty path is refused. Returns how many chunks were removed.
    pub async fn delete_path(&self, path: &std::path::Path) -> RagResult<u64> {
        if path.as_os_str().is_empty() {
            return Err(RagError::Unsupported("the path to delete is empty".into()));
        }
        let source = file_source_id(path);
        // The file itself, or every file under the directory: removed in
        // batches (see `RagStore::remove_sources`), not one transaction per
        // file.
        let mut sources = self.store.sources_with_prefix(&under(&source)).await?;
        sources.push(source);
        self.store.remove_sources(sources, ORIGIN_FILE, false).await
    }

    /// Remove each (source, origin), in order; on a failure, say what was
    /// already removed, so a partial delete is never silent.
    async fn remove_targets(&self, targets: Vec<(String, &str)>) -> RagResult<u64> {
        let total = targets.len();
        let mut removed = 0;
        for (done, (target, origin)) in targets.iter().enumerate() {
            match self.store.remove_source(target, origin).await {
                Ok(count) => removed += count,
                Err(e) => {
                    return Err(RagError::QueryFailed(format!(
                        "removing source {target:?} failed after {removed} chunks of {done} of \
                         {total} sources were removed: {e}"
                    )));
                }
            }
        }
        Ok(removed)
    }

    /// Get statistics about the knowledge base
    pub async fn stats(&self) -> RagResult<KnowledgeBaseStats> {
        let document_count = self.store.count().await? as usize;

        Ok(KnowledgeBaseStats {
            name: self.config.name.clone(),
            document_count,
            embedding_dimension: self.config.storage.embedding_dim(),
            chunking_strategy: format!("{:?}", self.config.chunking),
            // What retrieval actually runs: the store's search type (which
            // `hybrid_search` sets at create / connect).
            hybrid_search_enabled: self.config.storage.search_type() == SearchType::Hybrid,
        })
    }

    // =========================================================================
    // Private helpers
    // =========================================================================

    fn source_id(&self, source: &DataSource) -> String {
        match source {
            // What the rows are stored under (see `file_source_id`).
            DataSource::File { path } => file_source_id(path),
            DataSource::Directory { path, .. } => file_source_id(path),
            DataSource::Text { source_id, .. } => source_id.clone(),
            DataSource::Url { url, .. } => url.clone(),
            DataSource::ObjectStorage { bucket, prefix, .. } => {
                format!("s3://{}/{}", bucket, prefix)
            }
        }
    }

    async fn ingest_file(
        &self,
        path: &std::path::Path,
        source_id: String,
        result: &mut IngestionResult,
    ) -> RagResult<()> {
        match tokio::fs::read_to_string(path).await {
            Ok(content) => {
                let metadata = serde_json::json!({
                    "source": source_id,
                    "source_type": "file",
                    "filename": path.file_name().map(|n| n.to_string_lossy().to_string()),
                });

                self.ingest_text(&content, &source_id, ORIGIN_FILE, Some(metadata), result)
                    .await?;
                result.documents_processed += 1;
            }
            Err(e) => {
                result
                    .failures
                    .insert(path.to_string_lossy().to_string(), e.to_string());
            }
        }
        Ok(())
    }

    async fn ingest_directory(
        &self,
        path: &std::path::Path,
        pattern: Option<&str>,
        recursive: bool,
        prune: bool,
        result: &mut IngestionResult,
    ) -> RagResult<()> {
        // The walk is blocking filesystem work (a large or network-mounted
        // tree can take long): the blocking pool, never a runtime worker.
        let entries = {
            let path = path.to_path_buf();
            let pattern = pattern.map(str::to_string);
            tokio::task::spawn_blocking(move || {
                walk_directory(&path, pattern.as_deref(), recursive)
            })
            .await
            .map_err(|e| RagError::ConfigError(format!("directory walk failed: {e}")))??
        };
        // An entry the walk could not read is that entry's failure; the
        // rest of the directory is still ingested.
        let (entries, unreadable) = entries;
        // Sources under a path the walk could not read are never pruned.
        let unreadable_prefixes: Vec<(String, String)> = unreadable
            .iter()
            .map(|(path, _)| {
                let source = file_source_id(path);
                let below = under(&source);
                (source, below)
            })
            .collect();
        for (path, error) in unreadable {
            result
                .failures
                .insert(path.to_string_lossy().into_owned(), error);
        }

        // Each file under its path in the walk (see `file_source_id`: never
        // a symlink's target, outside the directory), so everything a
        // directory ingest stores lives under the directory's prefix, where
        // a re-ingest and a delete of the directory find it.
        let prefix = under(&file_source_id(path));
        let mut ingested = std::collections::HashSet::new();
        for entry in entries {
            let source = file_source_id(&entry);
            ingested.insert(source.clone());
            self.ingest_file(&entry, source, result).await?;
        }

        // With `prune`, chunks of files deleted from the directory since
        // go too: file-origin sources under the prefix that this walk did
        // not see and that no longer exist here. (A file that still exists
        // but this walk skipped -- another pattern, not recursive -- is
        // kept: it was ingested on purpose by another ingest; and rows of
        // no origin are another loader's, never pruned.)
        //
        // "Gone" means the filesystem said so (`try_exists` is `Ok(false)`,
        // in a directory it can read): a path it could not check (a
        // permission error, a stale network handle, a dangling symlink, an
        // unmounted share) is kept -- never pruned because it was
        // unreachable.
        if prune {
            let candidates: Vec<String> = self
                .store
                .file_sources_with_prefix(&prefix)
                .await?
                .into_iter()
                .filter(|source| !ingested.contains(source))
                .filter(|source| {
                    !unreadable_prefixes
                        .iter()
                        .any(|(bad, below)| source == bad || source.starts_with(below.as_str()))
                })
                .collect();
            // A file is gone when its directory is still there, readable and
            // not empty, but the file is not: a whole directory missing or
            // empty -- removed or emptied, or a share not mounted right now
            // (an empty mount point): the cases look alike -- is never
            // taken as its files' deletion; `kb-delete --path` removes it.
            let gone = tokio::task::spawn_blocking(move || {
                // Each directory checked once, however many candidates.
                let mut readable: HashMap<PathBuf, bool> = HashMap::new();
                candidates
                    .into_iter()
                    .filter(|source| {
                        let path = std::path::Path::new(source);
                        let parent_readable = path.parent().is_some_and(|dir| {
                            *readable.entry(dir.to_path_buf()).or_insert_with(|| {
                                std::fs::read_dir(dir)
                                    .is_ok_and(|mut entries| entries.next().is_some())
                            })
                        });
                        parent_readable && matches!(path.try_exists(), Ok(false))
                    })
                    .collect::<Vec<_>>()
            })
            .await
            .map_err(|e| RagError::ConfigError(format!("prune check failed: {e}")))?;
            // Strict: file-origin rows only, never another loader's
            // origin-less ones under the same source. Batched, and a
            // failure part-way says how much was already removed.
            let pruned = self.store.remove_sources(gone, ORIGIN_FILE, true).await?;
            if pruned > 0 {
                tracing::info!(chunks = pruned, "pruned the chunks of files deleted since");
            }
        }

        Ok(())
    }

    async fn ingest_text(
        &self,
        content: &str,
        source_id: &str,
        origin: &str,
        metadata: Option<serde_json::Value>,
        result: &mut IngestionResult,
    ) -> RagResult<()> {
        result.metadata.total_characters += content.len();

        // Chunk the content; a chunk with no text has nothing to embed. A
        // document with no text at all still replaces its earlier version
        // (with nothing).
        let mut chunks = self.chunk_text(content);
        chunks.retain(|chunk| !chunk.trim().is_empty());
        if chunks.is_empty() {
            self.store
                .replace_source(source_id, origin, Vec::new())
                .await?;
            return Ok(());
        }

        // Embed the chunks in permit-sized jobs (see `embed_texts`), then
        // replace the source's chunks with them in one transaction.
        let (chunks, embeddings) = self.embed_texts(chunks).await?;

        // Create documents for each chunk, preserving per-chunk metadata.
        let total_chunks = chunks.len();
        let docs: Vec<NewDocument> = chunks
            .iter()
            .zip(embeddings)
            .enumerate()
            .map(|(i, (chunk_text, embedding))| {
                // The caller's metadata at the top level, where a filter's
                // key finds it (`tenant`, or `a.b` for nested values); the
                // chunk's own keys -- `source`, `origin`, `chunk_index`,
                // `total_chunks` -- take precedence. Metadata that is not an object is kept
                // under `parent`.
                let mut chunk_metadata = match &metadata {
                    Some(serde_json::Value::Object(fields)) => fields.clone(),
                    Some(other) => {
                        serde_json::Map::from_iter([("parent".to_string(), other.clone())])
                    }
                    None => serde_json::Map::new(),
                };
                chunk_metadata.insert("source".into(), source_id.into());
                chunk_metadata.insert("origin".into(), origin.into());
                chunk_metadata.insert("chunk_index".into(), i.into());
                chunk_metadata.insert("total_chunks".into(), total_chunks.into());
                let chunk_metadata = serde_json::Value::Object(chunk_metadata);
                NewDocument {
                    content: chunk_text.clone(),
                    embedding,
                    metadata: Some(chunk_metadata),
                }
            })
            .collect();

        // The source's earlier chunks (a re-ingest of the same document)
        // are replaced, not kept beside the new ones.
        let inserted = docs.len();
        self.store.replace_source(source_id, origin, docs).await?;
        result.chunks_created += inserted;

        Ok(())
    }

    fn chunk_text(&self, text: &str) -> Vec<String> {
        match &self.config.chunking {
            ChunkingStrategy::None => vec![text.to_string()],

            ChunkingStrategy::FixedSize {
                max_tokens,
                overlap_percentage,
            } => {
                let char_size = max_tokens * 4; // Approximate chars per token
                let overlap = (char_size * *overlap_percentage as usize) / 100;

                let chunker = TextChunker::new(char_size).with_overlap(overlap);
                chunker.chunk(text)
            }

            ChunkingStrategy::Semantic {
                max_tokens,
                buffer_size: _,
            } => {
                // Semantic chunking: split on sentence boundaries
                let char_size = max_tokens * 4;
                let sentences: Vec<&str> = text
                    .split(['.', '!', '?'])
                    .filter(|s| !s.trim().is_empty())
                    .collect();

                let mut chunks = Vec::new();
                let mut current_chunk = String::new();

                for sentence in sentences {
                    let sentence = sentence.trim().to_string() + ".";

                    if current_chunk.len() + sentence.len() > char_size {
                        if !current_chunk.is_empty() {
                            chunks.push(current_chunk.trim().to_string());
                        }
                        current_chunk = sentence;
                    } else {
                        if !current_chunk.is_empty() {
                            current_chunk.push(' ');
                        }
                        current_chunk.push_str(&sentence);
                    }
                }

                if !current_chunk.is_empty() {
                    chunks.push(current_chunk.trim().to_string());
                }

                chunks
            }

            ChunkingStrategy::Hierarchical {
                parent_max_tokens,
                child_max_tokens,
                child_overlap_percentage,
            } => {
                // First create parent chunks
                let parent_char_size = parent_max_tokens * 4;
                let child_char_size = child_max_tokens * 4;
                let child_overlap = (child_char_size * *child_overlap_percentage as usize) / 100;

                let parent_chunker = TextChunker::new(parent_char_size);
                let child_chunker = TextChunker::new(child_char_size).with_overlap(child_overlap);

                let parents = parent_chunker.chunk(text);
                let mut all_chunks = Vec::new();

                for parent in parents {
                    let children = child_chunker.chunk(&parent);
                    all_chunks.extend(children);
                }

                all_chunks
            }
        }
    }

    /// The attached embedder, or the error a knowledge base without one
    /// gives instead of embedding.
    fn embedder(&self) -> RagResult<Arc<dyn TextEmbedder>> {
        self.embedder.clone().ok_or_else(|| {
            RagError::EmbeddingError(
                "no embedding model is attached to this knowledge base (set embeddings.model)"
                    .into(),
            )
        })
    }

    /// Embed `texts` on the blocking pool (a model forward pass per text
    /// must never stall the async runtime), handing them back beside their
    /// vectors; each vector must be the table's dimension.
    async fn embed_texts(&self, texts: Vec<String>) -> RagResult<(Vec<String>, Vec<Vec<f32>>)> {
        let embedder = self.embedder()?;
        let total = texts.len();
        let mut done_texts = Vec::with_capacity(total);
        let mut vectors = Vec::with_capacity(total);
        let mut pending = texts.into_iter().peekable();
        while pending.peek().is_some() {
            let job: Vec<String> = pending.by_ref().take(EMBED_JOB_TEXTS).collect();
            let permit = match &self.embed_permits {
                Some(permits) => Some(Arc::clone(permits).acquire_owned().await.map_err(|_| {
                    RagError::EmbeddingError("the embedding limit was closed".into())
                })?),
                None => None,
            };
            let embedder = Arc::clone(&embedder);
            let (job, embedded) = tokio::task::spawn_blocking(move || {
                // Held by the job itself: a caller that gives up (a dropped
                // request) does not free the slot while the job still runs.
                let _permit = permit;
                let refs: Vec<&str> = job.iter().map(String::as_str).collect();
                let embedded = embedder.embed_batch(&refs);
                (job, embedded)
            })
            .await
            .map_err(|e| RagError::EmbeddingError(format!("embedding task failed: {e}")))?;
            vectors.extend(embedded?);
            done_texts.extend(job);
        }
        let texts = done_texts;
        if vectors.len() != texts.len() {
            return Err(RagError::EmbeddingError(format!(
                "the embedder returned {} vectors for {} texts",
                vectors.len(),
                texts.len()
            )));
        }
        let dim = self.config.storage.embedding_dim();
        if let Some(bad) = vectors.iter().find(|v| v.len() != dim) {
            return Err(RagError::DimensionMismatch {
                expected: dim,
                actual: bad.len(),
            });
        }
        Ok((texts, vectors))
    }

    /// Embed one query (see [`Self::embed_texts`]).
    async fn embed_query(&self, query: &str) -> RagResult<Vec<f32>> {
        let (_, mut vectors) = self.embed_texts(vec![query.to_string()]).await?;
        vectors.pop().ok_or_else(|| {
            RagError::EmbeddingError("the embedder returned no vector for the query".into())
        })
    }

    fn doc_to_chunk(&self, doc: Document) -> RetrievedChunk {
        let source_uri = doc
            .metadata
            .as_ref()
            .and_then(|m| m.get("source"))
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
            .to_string();

        RetrievedChunk {
            content: doc.content,
            score: doc.score.unwrap_or(0.0),
            source: SourceLocation {
                source_type: "document".into(),
                uri: source_uri,
                location: None,
            },
            metadata: doc.metadata,
        }
    }

    fn build_context(&self, chunks: &[RetrievedChunk]) -> String {
        chunks
            .iter()
            .enumerate()
            .map(|(i, c)| format!("[{}] {}", i + 1, c.content))
            .collect::<Vec<_>>()
            .join("\n\n")
    }

    fn default_prompt(&self, context: &str, query: &str) -> String {
        format!(
            r#"Use the following pieces of context to answer the question at the end. If you don't know the answer, just say that you don't know, don't try to make up an answer.

Context:
{context}

Question: {query}

Helpful Answer:"#
        )
    }
}

/// Knowledge base statistics
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KnowledgeBaseStats {
    pub name: String,
    pub document_count: usize,
    pub embedding_dimension: usize,
    pub chunking_strategy: String,
    pub hybrid_search_enabled: bool,
}

/// Get current timestamp as string
fn chrono_now() -> String {
    // Simple timestamp without chrono dependency
    use std::time::{SystemTime, UNIX_EPOCH};
    let duration = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    format!("{}s", duration.as_secs())
}

/// Check whether a path string matches a glob pattern.
///
/// Uses the `glob` crate's `Pattern` for matching. Returns `false` if the
/// pattern is invalid.
/// An entry a directory walk could not read, with the reason.
type Unreadable = (PathBuf, String);

/// The files a directory ingest takes from `root` -- each matching
/// `pattern`, once, named by the route that reaches it -- and the entries
/// it could not read (skipped, with the reason). Two passes, so a file's
/// route is always the real one when it has one:
///
/// 1. every real (non-symlink) entry, recursively when `recursive`, in
///    sorted order -- symlinks are set aside;
/// 2. then the symlinks, in the order found, their own symlinks set aside
///    in turn.
///
/// A file is taken by the first route that both reaches it and matches the
/// pattern (identity: its canonical path), so a symlink route still counts
/// when the real one is filtered out, and a file symlink beside its target
/// adds no copy. Directories are not de-duplicated -- a directory reached
/// two ways is walked both ways, its files still taken once -- except that
/// a symlink back into its own chain of directories (a cycle) is never
/// followed.
fn walk_directory(
    root: &std::path::Path,
    pattern: Option<&str>,
    recursive: bool,
) -> RagResult<(Vec<PathBuf>, Vec<Unreadable>)> {
    struct Walk {
        recursive: bool,
        pattern: Option<glob::Pattern>,
        files: std::collections::HashSet<PathBuf>,
        found: Vec<PathBuf>,
        /// Symlinks to follow in pass 2, each with the canonical chain of
        /// directories it was found in (for cycle detection).
        symlinks: std::collections::VecDeque<(PathBuf, Vec<PathBuf>)>,
        failures: Vec<Unreadable>,
    }

    impl Walk {
        /// Walk `dir`, whose canonical path is not already in `chain`.
        fn dir(&mut self, dir: &std::path::Path, mut chain: Vec<PathBuf>) {
            let canonical = match std::fs::canonicalize(dir) {
                Ok(canonical) => canonical,
                Err(e) => return self.failures.push((dir.to_path_buf(), e.to_string())),
            };
            if chain.contains(&canonical) {
                return;
            }
            let entries = match std::fs::read_dir(dir) {
                Ok(entries) => entries,
                Err(e) => return self.failures.push((dir.to_path_buf(), e.to_string())),
            };
            let mut paths = Vec::new();
            for entry in entries {
                match entry {
                    Ok(entry) => paths.push(entry.path()),
                    Err(e) => self.failures.push((dir.to_path_buf(), e.to_string())),
                }
            }
            paths.sort_unstable();
            chain.push(canonical.clone());
            for path in paths {
                if path.is_symlink() {
                    self.symlinks.push_back((path, chain.clone()));
                } else if path.is_dir() {
                    if self.recursive {
                        self.dir(&path, chain.clone());
                    }
                } else if path.is_file() {
                    // A real file's identity is its real directory's plus
                    // its name: no per-file path resolution.
                    let identity = path
                        .file_name()
                        .map(|name| canonical.join(name))
                        .unwrap_or_else(|| path.clone());
                    self.file(path, identity);
                }
            }
        }

        /// Take `path` if it matches and its file is not taken yet.
        fn file(&mut self, path: PathBuf, identity: PathBuf) {
            let matches = self
                .pattern
                .as_ref()
                .is_none_or(|pattern| pattern.matches(&path.to_string_lossy()));
            if matches && self.files.insert(identity) {
                self.found.push(path);
            }
        }

        /// Follow one symlink found in `chain`.
        fn symlink(&mut self, link: PathBuf, chain: Vec<PathBuf>) {
            if link.is_dir() {
                if self.recursive {
                    self.dir(&link, chain);
                }
            } else if link.is_file() {
                match std::fs::canonicalize(&link) {
                    Ok(identity) => self.file(link, identity),
                    Err(e) => self.failures.push((link, e.to_string())),
                }
            } else if self
                .pattern
                .as_ref()
                .is_none_or(|pattern| pattern.matches(&link.to_string_lossy()))
            {
                // A link to nothing (a target removed, or not mounted right
                // now) that this ingest would have taken: recorded, so a
                // prune never takes its absence for a deletion. One the
                // pattern excludes (an editor's lock-file link) is not this
                // ingest's concern.
                self.failures
                    .push((link, "symlink target is missing or unreadable".into()));
            }
        }
    }

    // Compiled once; an invalid pattern is refused, never "matches
    // nothing".
    let pattern = pattern
        .map(glob::Pattern::new)
        .transpose()
        .map_err(|e| RagError::ConfigError(format!("invalid file pattern: {e}")))?;
    let mut walk = Walk {
        recursive,
        pattern,
        files: Default::default(),
        found: Vec::new(),
        symlinks: Default::default(),
        failures: Vec::new(),
    };
    // The root itself must be readable: that is the whole ingest.
    std::fs::read_dir(root)
        .map_err(|e| RagError::ConfigError(format!("Failed to read directory: {e}")))?;
    walk.dir(root, Vec::new());
    while let Some((link, chain)) = walk.symlinks.pop_front() {
        walk.symlink(link, chain);
    }
    Ok((walk.found, walk.failures))
}

/// Whether `path` matches the glob `pattern` (an invalid one matches
/// nothing). The walk compiles its pattern once instead.
#[cfg(test)]
fn matches_glob_pattern(path: &str, pattern: &str) -> bool {
    glob::Pattern::new(pattern)
        .map(|p| p.matches(path))
        .unwrap_or(false)
}

// =============================================================================
// Builder Pattern
// =============================================================================

/// Builder for KnowledgeBaseConfig
pub struct KnowledgeBaseBuilder {
    config: KnowledgeBaseConfig,
    model: Option<Arc<LlamaModel>>,
    tokenizer: Option<Arc<Tokenizer>>,
    backend: Option<Arc<dyn Backend>>,
}

impl KnowledgeBaseBuilder {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            config: KnowledgeBaseConfig {
                name: name.into(),
                ..Default::default()
            },
            model: None,
            tokenizer: None,
            backend: None,
        }
    }

    /// Set the model, tokenizer, and backend for real embedding generation
    pub fn with_model(
        mut self,
        model: Arc<LlamaModel>,
        tokenizer: Arc<Tokenizer>,
        backend: Arc<dyn Backend>,
    ) -> Self {
        self.model = Some(model);
        self.tokenizer = Some(tokenizer);
        self.backend = Some(backend);
        self
    }

    pub fn description(mut self, desc: impl Into<String>) -> Self {
        self.config.description = Some(desc.into());
        self
    }

    pub fn storage(mut self, storage: RagConfig) -> Self {
        self.config.storage = storage;
        self
    }

    pub fn chunking(mut self, strategy: ChunkingStrategy) -> Self {
        self.config.chunking = strategy;
        self
    }

    pub fn fixed_size_chunking(mut self, max_tokens: usize, overlap_pct: u8) -> Self {
        self.config.chunking = ChunkingStrategy::FixedSize {
            max_tokens,
            overlap_percentage: overlap_pct.min(50),
        };
        self
    }

    pub fn semantic_chunking(mut self, max_tokens: usize) -> Self {
        self.config.chunking = ChunkingStrategy::Semantic {
            max_tokens,
            buffer_size: 100,
        };
        self
    }

    pub fn hierarchical_chunking(
        mut self,
        parent_tokens: usize,
        child_tokens: usize,
        overlap_pct: u8,
    ) -> Self {
        self.config.chunking = ChunkingStrategy::Hierarchical {
            parent_max_tokens: parent_tokens,
            child_max_tokens: child_tokens,
            child_overlap_percentage: overlap_pct.min(50),
        };
        self
    }

    pub fn retrieval(mut self, retrieval: RetrievalConfig) -> Self {
        self.config.retrieval = retrieval;
        self
    }

    pub fn max_results(mut self, max: usize) -> Self {
        self.config.retrieval.max_results = max;
        self
    }

    pub fn min_score(mut self, min: f32) -> Self {
        self.config.retrieval.min_score = min.clamp(0.0, 1.0);
        self
    }

    pub fn hybrid_search(mut self, enabled: bool) -> Self {
        self.config.hybrid_search = enabled;
        self
    }

    pub fn reranking(mut self, config: RerankingConfig) -> Self {
        self.config.reranking = Some(config);
        self
    }

    pub fn build(self) -> KnowledgeBaseConfig {
        self.config
    }

    pub async fn create(self) -> RagResult<KnowledgeBase> {
        let mut kb = KnowledgeBase::create(self.config).await?;

        // Construct EmbeddingGenerator when model, tokenizer, and backend are all provided
        if let (Some(model), Some(tokenizer), Some(backend)) =
            (self.model, self.tokenizer, self.backend)
        {
            kb.embedder = Some(Arc::new(EmbeddingGenerator::new(
                model, tokenizer, backend,
            )?));
        }

        Ok(kb)
    }
}

// =============================================================================
// Tests
// =============================================================================

/// `template` with its `{context}`, `{query}` and `{question}` placeholders
/// (and `{{` / `}}`, literal braces) filled in one pass over the template: text inserted for one placeholder
/// is never scanned for another, so a retrieved chunk that happens to hold
/// `{query}` (code, or a planted document) is passed through as written,
/// not rewritten with the user's query.
fn fill_template(template: &str, context: &str, query: &str) -> String {
    let mut out = String::with_capacity(template.len() + context.len() + query.len());
    let mut rest = template;
    while let Some(at) = rest.find(['{', '}']) {
        out.push_str(&rest[..at]);
        let tail = &rest[at..];
        // `{{` and `}}` are literal braces (how a template from elsewhere
        // -- a Bedrock one -- carries its own braces through untouched); a
        // lone `}` is itself.
        if let Some(after) = tail.strip_prefix("{{").or_else(|| tail.strip_prefix("}}")) {
            out.push_str(&tail[..1]);
            rest = after;
            continue;
        }
        let filled = [
            ("{context}", context),
            ("{query}", query),
            ("{question}", query),
        ]
        .into_iter()
        .find(|(placeholder, _)| tail.starts_with(placeholder));
        match filled {
            Some((placeholder, value)) => {
                out.push_str(value);
                rest = &tail[placeholder.len()..];
            }
            None => {
                out.push_str(&tail[..1]);
                rest = &tail[1..];
            }
        }
    }
    out.push_str(rest);
    out
}

/// The `origin` of chunks ingested from a file (`DataSource::File` /
/// `Directory`): with the source, what a re-ingest replaces.
use super::store::ORIGIN_FILE;
/// The `origin` of chunks ingested as text (`DataSource::Text`, the
/// server's `/ingest` documents). Kept apart from files: a document id that
/// happens to name an ingested file never replaces (or deletes) its chunks.
const ORIGIN_DOCUMENT: &str = "document";

/// The source a file's chunks are stored under: its absolute path, made
/// lexically normal (`.` dropped, `..` removing the component before it)
/// but with symlinks left as written -- so one file is one source however
/// it was typed (`./docs/a.md`, `docs/a.md`, `/abs/docs/a.md`, also a
/// relative path to a file deleted since), a directory ingest and an
/// ingest of one of its files name a file the same, and a re-ingest
/// replaces its chunks instead of adding a copy. (A file reached through a
/// symlink is the source the symlinked path names.) Windows' verbatim
/// prefix is dropped (see [`displayed_path`]).
fn file_source_id(path: &std::path::Path) -> String {
    displayed_path(&lexical_absolute(path).unwrap_or_else(|_| path.to_path_buf()))
}

/// `path` made absolute against the working directory and lexically
/// normal, without touching the filesystem (no symlink resolution; works
/// for a path that no longer exists). An empty path is an error.
fn lexical_absolute(path: &std::path::Path) -> std::io::Result<PathBuf> {
    let absolute = std::path::absolute(path)?;
    let mut normal = PathBuf::new();
    for component in absolute.components() {
        match component {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                normal.pop();
            }
            other => normal.push(other),
        }
    }
    Ok(normal)
}

/// `path` as a user would write it: Windows' verbatim prefix dropped from
/// a drive path (a `\\?\UNC\server\share` path keeps it: stripped, it
/// would name a different path).
fn displayed_path(path: &std::path::Path) -> String {
    let text = path.to_string_lossy();
    match text.strip_prefix(r"\\?\") {
        Some(rest) if !rest.starts_with(r"UNC\") => rest.to_string(),
        _ => text.into_owned(),
    }
}

/// `source` followed by a separator: the prefix every source stored for
/// files under the directory `source` names.
fn under(source: &str) -> String {
    let mut prefix = source.to_string();
    if !prefix.ends_with(std::path::MAIN_SEPARATOR) {
        prefix.push(std::path::MAIN_SEPARATOR);
    }
    prefix
}

/// How many texts one embedding job embeds: a long document's chunks are
/// embedded in jobs of this size, each taking its own embedding permit, so
/// a large ingest never holds a permit for minutes while queries wait.
const EMBED_JOB_TEXTS: usize = 16;

/// A retrieval request [`validate_retrieval`] accepted: its settings and
/// the search type to run. Only that function makes one, so the checks run
/// once per request however many layers it passes through.
#[derive(Debug, Clone)]
pub struct CheckedRetrieval {
    config: RetrievalConfig,
    search_type: SearchType,
}

impl CheckedRetrieval {
    /// The checked settings.
    pub fn config(&self) -> &RetrievalConfig {
        &self.config
    }

    /// The search type to run.
    pub fn search_type(&self) -> SearchType {
        self.search_type
    }

    /// With a prompt template for generation (which no check concerns).
    pub fn with_prompt_template(mut self, template: String) -> Self {
        self.config.prompt_template = Some(template);
        self
    }
}

/// Check a retrieval request against the knowledge base's `storage`
/// before any work (no database, no embedding): a non-empty query,
/// `max_results` within `1..=`[`MAX_RETRIEVAL_RESULTS`], and a search type
/// the store is configured for.
pub fn validate_retrieval(
    storage: &RagConfig,
    query: &str,
    config: RetrievalConfig,
) -> RagResult<CheckedRetrieval> {
    if query.trim().is_empty() {
        return Err(RagError::Unsupported("the query is empty".into()));
    }
    if !(1..=MAX_RETRIEVAL_RESULTS).contains(&config.max_results) {
        return Err(RagError::Unsupported(format!(
            "the number of results must be between 1 and {MAX_RETRIEVAL_RESULTS}"
        )));
    }
    // The request's override, else the store's own type.
    let search_type = config.search_type.unwrap_or_else(|| storage.search_type());
    if search_type == SearchType::Hybrid && storage.search_type() != SearchType::Hybrid {
        return Err(RagError::Unsupported(
            "this knowledge base is not configured for hybrid search".into(),
        ));
    }
    Ok(CheckedRetrieval {
        config,
        search_type,
    })
}

/// The most results one retrieval may ask for: each is a row read, scored
/// and returned whole, so a request is bounded rather than reading a table.
pub const MAX_RETRIEVAL_RESULTS: usize = 1000;

/// Whether a search result clears the retrieval's `min_score`.
///
/// `min_score` is a similarity, so it applies to a semantic search's scores.
/// A hybrid search's scores are rank-fusion values (around 0.03 at most) that
/// no similarity threshold fits -- its vector leg already applied the
/// retrieval's `min_score` -- so they are not filtered again.
fn passes_min_score(search_type: SearchType, score: Option<f32>, min_score: f32) -> bool {
    search_type == SearchType::Hybrid || score.unwrap_or(0.0) >= min_score
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Placeholders are filled in one pass: a chunk holding `{query}` is
    /// passed through, never rewritten with the user's query.
    #[test]
    fn templates_fill_placeholders_once() {
        assert_eq!(
            fill_template(
                "C: {context} Q: {query} / {question} {other}",
                "x {query} y",
                "why"
            ),
            "C: x {query} y Q: why / why {other}"
        );
        assert_eq!(fill_template("{", "c", "q"), "{");
        // `{{` is a literal brace: an escaped template's own `{context}`.
        assert_eq!(
            fill_template("{{context}} {context}", "C", "q"),
            "{context} C"
        );
        assert_eq!(
            fill_template("JSON {{\"a\": 1}} } {query}", "C", "q"),
            "JSON {\"a\": 1} } q"
        );
    }

    /// A retrieval request is checked before any work: a query, a bounded
    /// result count, and a search type the store is configured for.
    #[test]
    fn validate_retrieval_refuses_unservable_requests() {
        let semantic = RagConfig::default();
        let ok = RetrievalConfig::for_store(&semantic);
        assert_eq!(
            validate_retrieval(&semantic, "q", ok.clone())
                .unwrap()
                .search_type(),
            SearchType::Semantic
        );
        assert!(validate_retrieval(&semantic, "  ", ok.clone()).is_err());
        let too_many = RetrievalConfig {
            max_results: MAX_RETRIEVAL_RESULTS + 1,
            ..ok.clone()
        };
        assert!(validate_retrieval(&semantic, "q", too_many).is_err());
        let hybrid = RetrievalConfig {
            search_type: Some(SearchType::Hybrid),
            ..ok
        };
        assert!(matches!(
            validate_retrieval(&semantic, "q", hybrid),
            Err(RagError::Unsupported(_))
        ));
    }

    #[test]
    fn min_score_filters_semantic_but_not_hybrid_scores() {
        assert!(passes_min_score(SearchType::Semantic, Some(0.8), 0.5));
        assert!(!passes_min_score(SearchType::Semantic, Some(0.3), 0.5));
        assert!(!passes_min_score(SearchType::Semantic, None, 0.5));
        // A rank-fusion score far below any similarity threshold is kept.
        assert!(passes_min_score(SearchType::Hybrid, Some(0.016), 0.5));
        assert!(passes_min_score(SearchType::Hybrid, None, 0.5));
    }

    #[test]
    fn test_rerank_score_based() {
        let low = RetrievedChunk {
            content: "low score chunk".into(),
            score: 0.3,
            source: SourceLocation {
                source_type: "document".into(),
                uri: "low.txt".into(),
                location: None,
            },
            metadata: None,
        };
        let high = RetrievedChunk {
            content: "high score chunk".into(),
            score: 0.9,
            source: SourceLocation {
                source_type: "document".into(),
                uri: "high.txt".into(),
                location: None,
            },
            metadata: None,
        };

        // Feed them in low-first order
        let chunks = vec![low, high];
        let config = RerankingConfig {
            num_candidates: 10,
            method: RerankingMethod::ScoreBased,
        };

        let result = rerank(chunks, &config);

        assert_eq!(result.len(), 2);
        assert_eq!(result[0].content, "high score chunk");
        assert_eq!(result[1].content, "low score chunk");
        assert!(result[0].score > result[1].score);
    }

    #[test]
    fn test_glob_pattern_matching() {
        // Markdown files match **/*.md
        assert!(matches_glob_pattern("docs/readme.md", "**/*.md"));

        // Rust source files match **/*.rs
        assert!(matches_glob_pattern("src/lib.rs", "**/*.rs"));

        // PNG file does NOT match **/*.md
        assert!(!matches_glob_pattern("image.png", "**/*.md"));

        // Edge cases
        assert!(matches_glob_pattern("a.md", "**/*.md"));
        assert!(!matches_glob_pattern("docs/readme.txt", "**/*.md"));
    }
}
