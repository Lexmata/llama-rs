//! Text embedders: what turns a knowledge base's chunks and queries into
//! vectors.
//!
//! A knowledge base never stores or searches with a made-up vector: without
//! an embedder, ingesting and retrieving are errors. The server and the CLI
//! load the GGUF embedding model `embeddings.model` names
//! ([`load_embedder`]), checked against `embeddings.dimension` once at load.

use std::path::Path;
use std::sync::Arc;

use super::{EmbeddingGenerator, RagConfig, RagError, RagResult};
use crate::engine::{Engine, EngineConfig};

/// Something that embeds text into fixed-size vectors. Shared across
/// requests (`Send + Sync`); calls are CPU-bound and blocking, so async
/// callers run them on the blocking pool.
pub trait TextEmbedder: Send + Sync {
    /// Embed one text.
    fn embed(&self, text: &str) -> RagResult<Vec<f32>>;

    /// Embed several texts, in order.
    fn embed_batch(&self, texts: &[&str]) -> RagResult<Vec<Vec<f32>>> {
        texts.iter().map(|text| self.embed(text)).collect()
    }

    /// The length of every vector this embedder produces.
    fn dimension(&self) -> usize;
}

impl TextEmbedder for EmbeddingGenerator {
    fn embed(&self, text: &str) -> RagResult<Vec<f32>> {
        EmbeddingGenerator::embed(self, text)
    }

    fn embed_batch(&self, texts: &[&str]) -> RagResult<Vec<Vec<f32>>> {
        EmbeddingGenerator::embed_batch(self, texts)
    }

    fn dimension(&self) -> usize {
        self.dim()
    }
}

/// How many embedding jobs a server runs at once (each a model forward
/// pass per text on a blocking thread): more wait, so a burst of RAG
/// requests cannot take every core from chat inference.
pub const MAX_EMBEDDING_JOBS: usize = 2;

/// How many inference contexts a [`GgufEmbedder`] keeps between jobs: one
/// per concurrent job, so steady traffic reuses them all.
const MAX_POOLED_CONTEXTS: usize = MAX_EMBEDDING_JOBS;

/// An embedding model loaded from a GGUF file (pooled, L2-normalized final
/// hidden states, through [`Engine::embed`]).
pub struct GgufEmbedder {
    engine: Engine,
    dimension: usize,
    /// The model's pooling (from its GGUF), decided once at load.
    config: crate::model::EmbeddingConfig,
    /// Inference contexts kept between jobs: a job takes one (or makes
    /// one), embeds its batch, and puts it back if fewer than
    /// [`MAX_POOLED_CONTEXTS`] are kept -- so steady traffic allocates no KV
    /// cache, and what stays resident is bounded: at most that many
    /// contexts, each sized to the embedding context (see `load`), never
    /// the model's full trained one.
    contexts: std::sync::Mutex<Vec<crate::model::InferenceContext>>,
}

impl std::fmt::Debug for GgufEmbedder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GgufEmbedder")
            .field("dimension", &self.dimension)
            .finish_non_exhaustive()
    }
}

impl GgufEmbedder {
    /// Load the GGUF embedding model at `path`.
    pub fn load(path: impl AsRef<Path>) -> RagResult<Self> {
        let path = path.as_ref();
        let engine = Engine::load(EngineConfig {
            model_path: path.to_string_lossy().into_owned(),
            // Embedding input is truncated to this many tokens, so a larger
            // context (a decoder's full trained one) would only be memory
            // allocated per call and never used.
            max_context_len: Some(crate::model::EmbeddingConfig::default().max_length),
            ..EngineConfig::default()
        })
        .map_err(|e| {
            RagError::EmbeddingError(format!("loading embedding model {}: {e}", path.display()))
        })?;
        let dimension = engine.model_config().hidden_size;
        let config = engine.embedding_config().map_err(|e| {
            RagError::EmbeddingError(format!("embedding model {}: {e}", path.display()))
        })?;
        Ok(Self {
            engine,
            dimension,
            config,
            contexts: std::sync::Mutex::new(Vec::new()),
        })
    }
}

impl TextEmbedder for GgufEmbedder {
    fn embed(&self, text: &str) -> RagResult<Vec<f32>> {
        let mut vectors = self.embed_batch(&[text])?;
        vectors
            .pop()
            .ok_or_else(|| RagError::EmbeddingError("no vector for the text".into()))
    }

    fn embed_batch(&self, texts: &[&str]) -> RagResult<Vec<Vec<f32>>> {
        // A poisoned pool (a job panicked holding it) only costs reuse.
        let pooled = self.contexts.lock().ok().and_then(|mut pool| pool.pop());
        let mut ctx = pooled.unwrap_or_else(|| self.engine.create_inference_context());
        let vectors = self.engine.embed_batch_in(&self.config, &mut ctx, texts);
        if let Ok(mut pool) = self.contexts.lock()
            && pool.len() < MAX_POOLED_CONTEXTS
        {
            pool.push(ctx);
        }
        vectors.map_err(|e| RagError::EmbeddingError(e.to_string()))
    }

    fn dimension(&self) -> usize {
        self.dimension
    }
}

/// The embedding model `config` names (`embeddings.model`), loaded and
/// checked: its vectors must be `embeddings.dimension` long, or every
/// insert and search would fail. Not set is an error -- RAG cannot work
/// without one.
pub fn load_embedder(config: &RagConfig) -> RagResult<Arc<dyn TextEmbedder>> {
    let path = configured_model(config)?;
    let embedder = GgufEmbedder::load(path)?;
    check_dimension(&embedder, config)?;
    Ok(Arc::new(embedder))
}

/// The embedding model path `config` names, which must exist: what a
/// server checks before loading anything else, so a missing setting stops
/// it at once.
pub fn configured_model(config: &RagConfig) -> RagResult<&str> {
    let Some(path) = config.embeddings.model.as_deref() else {
        return Err(RagError::ConfigError(
            "embeddings.model is not set: RAG needs an embedding model (a GGUF file) to turn \
             text into vectors (or set RAG_EMBEDDING_MODEL)"
                .into(),
        ));
    };
    if !Path::new(path).exists() {
        return Err(RagError::ConfigError(format!(
            "embedding model {path} does not exist"
        )));
    }
    Ok(path)
}

/// `embedder`'s vectors must match the table's `embeddings.dimension`.
pub fn check_dimension(embedder: &dyn TextEmbedder, config: &RagConfig) -> RagResult<()> {
    if embedder.dimension() != config.embedding_dim() {
        return Err(RagError::ConfigError(format!(
            "the embedding model produces {}-dimensional vectors but embeddings.dimension is {}",
            embedder.dimension(),
            config.embedding_dim()
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fixed(usize);

    impl TextEmbedder for Fixed {
        fn embed(&self, _text: &str) -> RagResult<Vec<f32>> {
            Ok(vec![1.0; self.0])
        }

        fn dimension(&self) -> usize {
            self.0
        }
    }

    #[test]
    fn a_missing_or_absent_model_is_a_config_error() {
        let mut config = RagConfig::default();
        assert!(matches!(
            configured_model(&config),
            Err(RagError::ConfigError(_))
        ));
        config.embeddings.model = Some("/nonexistent/embedder.gguf".into());
        assert!(matches!(
            configured_model(&config),
            Err(RagError::ConfigError(_))
        ));
    }

    #[test]
    fn the_dimension_must_match_the_table() {
        let config = RagConfig::default().with_dim(4);
        assert!(check_dimension(&Fixed(4), &config).is_ok());
        assert!(check_dimension(&Fixed(8), &config).is_err());
        assert_eq!(Fixed(3).embed_batch(&["a", "b"]).unwrap().len(), 2);
    }
}
