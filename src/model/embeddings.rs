//! Embedding extraction API
//!
//! This module provides real hidden-state embedding extraction for causal-LM
//! (`dyn Model`) models, plus pooling, normalization, and vector-similarity
//! helpers (cosine, Euclidean, dot-product, nearest-neighbor).
//!
//! [`EmbeddingExtractor`] produces true embeddings via
//! [`Model::hidden_states`], which returns the pre-LM-head, post-final-norm
//! hidden state (of length `hidden_size`) rather than the vocab-sized logits
//! that [`Model::forward`] emits. Tokens are fed through the model causally and
//! each token's final hidden state is collected, then reduced by the configured
//! [`PoolingStrategy`].
//!
//! Only the **final** transformer layer's hidden state is exposed through
//! [`Model::hidden_states`]; per-layer capture is not available, so
//! [`EmbeddingConfig::layer`] is honored only for the default value (`-1` =
//! final layer) and is otherwise ignored. Models that do not implement
//! [`Model::hidden_states`] (its default impl) surface an explicit
//! [`crate::model::ModelError::UnsupportedCapability`] error, propagated here as
//! [`EmbeddingError::Model`], rather than returning meaningless vectors.
//!
//! A bidirectional embedding model (BERT-family) is encoded whole through
//! [`Model::encode_sequence`] and its per-position states pooled the same
//! way. The similarity/pooling helpers below remain useful for any
//! externally-provided embedding vectors.

use crate::model::{InferenceContext, Model, ModelConfig};
use crate::tokenizer::Tokenizer;

/// Embedding extraction configuration
#[derive(Debug, Clone)]
pub struct EmbeddingConfig {
    /// Which layer to extract embeddings from (-1 = last layer).
    ///
    /// Only the final layer (`-1`) is currently supported: [`Model::hidden_states`]
    /// exposes no per-layer capture hook, so any other value is ignored and the
    /// final layer is used.
    pub layer: i32,
    /// Pooling strategy for sequence embeddings
    pub pooling: PoolingStrategy,
    /// Whether to normalize embeddings
    pub normalize: bool,
    /// Maximum sequence length
    pub max_length: usize,
    /// Truncation strategy
    pub truncation: TruncationStrategy,
}

impl Default for EmbeddingConfig {
    fn default() -> Self {
        Self {
            layer: -1,
            pooling: PoolingStrategy::Mean,
            normalize: true,
            max_length: 512,
            truncation: TruncationStrategy::Right,
        }
    }
}

impl EmbeddingConfig {
    /// The configuration a model's embeddings are made with: its own
    /// `pooling_type` (read from the GGUF at load, see
    /// [`ModelConfig::pooling_type`]) -- 1 mean, 2 the first (CLS) token,
    /// 3 the last token, absent (a generative model) mean -- so every path
    /// (`/v1/embeddings`, RAG, the CLI) pools one model the same way. 0
    /// (per-token outputs) and 4 (a reranker's score) are not sentence
    /// embeddings and are refused rather than pooled into meaningless
    /// vectors.
    pub fn for_model(model: &ModelConfig) -> Result<Self, EmbeddingError> {
        let pooling = match model.pooling_type {
            None | Some(1) => PoolingStrategy::Mean,
            Some(2) => PoolingStrategy::First,
            Some(3) => PoolingStrategy::Last,
            Some(0) => {
                return Err(EmbeddingError::NotAnEmbeddingModel(
                    "its pooling_type is 0 (per-token outputs)".into(),
                ));
            }
            Some(4) => {
                return Err(EmbeddingError::NotAnEmbeddingModel(
                    "its pooling_type is 4 (rank): a reranker".into(),
                ));
            }
            Some(other) => {
                return Err(EmbeddingError::NotAnEmbeddingModel(format!(
                    "its pooling_type {other} is not one this engine knows"
                )));
            }
        };
        Ok(Self {
            pooling,
            ..Self::default()
        })
    }
}

/// Pooling strategy for combining token embeddings
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolingStrategy {
    /// Use the last token's embedding (common for decoder models)
    Last,
    /// Use the first token's embedding (CLS token style)
    First,
    /// Average all token embeddings
    Mean,
    /// Max pooling across tokens
    Max,
    /// Weighted mean based on attention
    WeightedMean,
}

/// Truncation strategy for long sequences
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TruncationStrategy {
    /// Truncate from the right (keep beginning)
    Right,
    /// Truncate from the left (keep end)
    Left,
    /// Keep both ends, truncate middle
    Middle,
}

/// Embedding extractor for a model
pub struct EmbeddingExtractor {
    /// Embedding configuration
    config: EmbeddingConfig,
    /// Model hidden dimension
    hidden_dim: usize,
}

impl EmbeddingExtractor {
    /// Create a new embedding extractor
    /// `config.max_length` is capped to the model's context
    /// (`model_config.max_seq_len`) for every caller -- the server, the
    /// engine and RAG ingestion alike -- so an input is truncated to fit and
    /// never overruns the context's KV cache.
    pub fn new(mut config: EmbeddingConfig, model_config: &ModelConfig) -> Self {
        if model_config.max_seq_len > 0 {
            config.max_length = config.max_length.min(model_config.max_seq_len);
        }
        Self {
            config,
            hidden_dim: model_config.hidden_size,
        }
    }

    /// The exact tokens an embedding of `text` is computed from: the bare
    /// text (no BOS), truncated to `max_length`, then wrapped in the
    /// tokenizer's special-token template if it has one (BERT's
    /// `[CLS] $A [SEP]`, which CLS/mean pooling is trained on). The body is
    /// truncated *before* wrapping, as HuggingFace does, so the template's
    /// specials always survive. Callers that report token usage count these.
    pub fn tokenize(&self, tokenizer: &Tokenizer, text: &str) -> Result<Vec<u32>, EmbeddingError> {
        let body = tokenizer.encode(text, false)?;
        if !tokenizer.has_post_processor_template() {
            return Ok(self.truncate_to(&body, self.config.max_length));
        }
        let overhead = tokenizer.template_overhead();
        if self.config.max_length <= overhead {
            return Err(EmbeddingError::MaxLengthTooSmall {
                max_length: self.config.max_length,
                overhead,
            });
        }
        let budget = self.config.max_length - overhead;
        Ok(tokenizer.wrap_with_template(&self.truncate_to(&body, budget)))
    }

    /// Extract embedding for a single text
    pub fn embed_text(
        &self,
        model: &dyn Model,
        tokenizer: &Tokenizer,
        ctx: &mut InferenceContext,
        text: &str,
    ) -> Result<Vec<f32>, EmbeddingError> {
        let tokens = self.tokenize(tokenizer, text)?;
        self.embed_tokens(model, ctx, &tokens)
    }

    /// Embed already-tokenized input (see [`Self::tokenize`]; input over
    /// `max_length` is truncated here too).
    pub fn embed_tokens(
        &self,
        model: &dyn Model,
        ctx: &mut InferenceContext,
        tokens: &[u32],
    ) -> Result<Vec<f32>, EmbeddingError> {
        // Truncate if needed
        let tokens = self.truncate_tokens(tokens);

        // Get embeddings for all tokens
        let embeddings = self.get_token_embeddings(model, ctx, &tokens)?;

        // Pool to single embedding
        let pooled = self.pool_embeddings(&embeddings, tokens.len());

        // Normalize if requested
        if self.config.normalize {
            Ok(self.normalize_embedding(&pooled))
        } else {
            Ok(pooled)
        }
    }

    /// Extract embeddings for multiple texts (batched)
    pub fn embed_batch(
        &self,
        model: &dyn Model,
        tokenizer: &Tokenizer,
        ctx: &mut InferenceContext,
        texts: &[&str],
    ) -> Result<Vec<Vec<f32>>, EmbeddingError> {
        let mut results = Vec::with_capacity(texts.len());

        for text in texts {
            // Reset context for each text
            ctx.reset();
            let embedding = self.embed_text(model, tokenizer, ctx, text)?;
            results.push(embedding);
        }

        Ok(results)
    }

    /// Truncate tokens based on configuration
    fn truncate_tokens(&self, tokens: &[u32]) -> Vec<u32> {
        self.truncate_to(tokens, self.config.max_length)
    }

    /// Truncate `tokens` to `max` with the configured strategy.
    fn truncate_to(&self, tokens: &[u32], max: usize) -> Vec<u32> {
        if tokens.len() <= max {
            return tokens.to_vec();
        }

        match self.config.truncation {
            TruncationStrategy::Right => tokens[..max].to_vec(),
            TruncationStrategy::Left => tokens[tokens.len() - max..].to_vec(),
            TruncationStrategy::Middle => {
                // Head and tail together are exactly `max` (an odd length
                // keeps one more tail token).
                let head = max / 2;
                let tail = max - head;
                let mut truncated = tokens[..head].to_vec();
                truncated.extend_from_slice(&tokens[tokens.len() - tail..]);
                truncated
            }
        }
    }

    /// Get hidden-state embeddings for each token.
    ///
    /// Feeds `tokens` through `model` one at a time, resetting `ctx` first so
    /// the pass starts at position 0. After each token, the model's final
    /// hidden state (post-final-norm, pre-LM-head — the true embedding of
    /// length `hidden_size`) is captured via [`Model::hidden_states`]. Because
    /// tokens are fed causally, token *i*'s vector attends to tokens `0..=i`,
    /// giving genuine per-token contextual embeddings that the caller then
    /// pools.
    ///
    /// Only the final layer is captured (`config.layer` other than `-1` is not
    /// honored — the trait exposes no per-layer hook). Models without a
    /// [`Model::hidden_states`] override return
    /// [`crate::model::ModelError::UnsupportedCapability`], surfaced here as
    /// [`EmbeddingError::Model`].
    fn get_token_embeddings(
        &self,
        model: &dyn Model,
        ctx: &mut InferenceContext,
        tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>, EmbeddingError> {
        if tokens.is_empty() {
            return Err(EmbeddingError::EmptyInput);
        }

        // Fresh pass from position 0.
        ctx.reset();

        // A bidirectional encoder states the whole sequence at once; a
        // causal model (which does not offer that) is fed token by token.
        match model.encode_sequence(tokens, ctx) {
            Ok(states) => {
                return states
                    .iter()
                    .map(|state| Ok(state.as_f32()?.to_vec()))
                    .collect();
            }
            Err(crate::model::ModelError::UnsupportedCapability(_)) => {}
            Err(e) => return Err(e.into()),
        }

        let mut embeddings = Vec::with_capacity(tokens.len());
        for &token in tokens {
            let hidden = model.hidden_states(&[token], ctx)?;
            embeddings.push(hidden.as_f32()?.to_vec());
        }
        Ok(embeddings)
    }

    /// Pool token embeddings into a single embedding
    fn pool_embeddings(&self, embeddings: &[Vec<f32>], _seq_len: usize) -> Vec<f32> {
        if embeddings.is_empty() {
            return vec![0.0; self.hidden_dim];
        }

        let dim = embeddings[0].len();

        match self.config.pooling {
            PoolingStrategy::Last => embeddings.last().cloned().unwrap_or_else(|| vec![0.0; dim]),
            PoolingStrategy::First => embeddings
                .first()
                .cloned()
                .unwrap_or_else(|| vec![0.0; dim]),
            PoolingStrategy::Mean => {
                let mut mean = vec![0.0f32; dim];
                for emb in embeddings {
                    for (i, &v) in emb.iter().enumerate() {
                        mean[i] += v;
                    }
                }
                let n = embeddings.len() as f32;
                for v in &mut mean {
                    *v /= n;
                }
                mean
            }
            PoolingStrategy::Max => {
                let mut max = vec![f32::NEG_INFINITY; dim];
                for emb in embeddings {
                    for (i, &v) in emb.iter().enumerate() {
                        max[i] = max[i].max(v);
                    }
                }
                max
            }
            PoolingStrategy::WeightedMean => {
                // Simple linear weighting - later tokens get more weight
                let mut weighted = vec![0.0f32; dim];
                let mut total_weight = 0.0f32;

                for (pos, emb) in embeddings.iter().enumerate() {
                    let weight = (pos + 1) as f32;
                    total_weight += weight;
                    for (i, &v) in emb.iter().enumerate() {
                        weighted[i] += v * weight;
                    }
                }

                for v in &mut weighted {
                    *v /= total_weight;
                }
                weighted
            }
        }
    }

    /// L2 normalize an embedding
    fn normalize_embedding(&self, embedding: &[f32]) -> Vec<f32> {
        let norm: f32 = embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            embedding.iter().map(|x| x / norm).collect()
        } else {
            embedding.to_vec()
        }
    }

    /// Get embedding dimension
    pub fn embedding_dim(&self) -> usize {
        self.hidden_dim
    }
}

/// Embedding-specific error type
#[derive(thiserror::Error, Debug)]
pub enum EmbeddingError {
    #[error("Tokenization error: {0}")]
    Tokenization(#[from] crate::tokenizer::TokenizerError),

    #[error("Model error: {0}")]
    Model(#[from] crate::model::ModelError),

    #[error("Tensor error: {0}")]
    Tensor(#[from] crate::tensor::TensorError),

    #[error("Empty input")]
    EmptyInput,

    #[error("not a sentence embedding model: {0}")]
    NotAnEmbeddingModel(String),

    #[error(
        "max_length {max_length} leaves no room for text inside the tokenizer's \
         {overhead}-token special-token template"
    )]
    MaxLengthTooSmall { max_length: usize, overhead: usize },
}

/// Compute cosine similarity between two embeddings
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return 0.0;
    }

    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();

    if norm_a > 0.0 && norm_b > 0.0 {
        dot / (norm_a * norm_b)
    } else {
        0.0
    }
}

/// Compute Euclidean distance between two embeddings
pub fn euclidean_distance(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return f32::INFINITY;
    }

    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f32>()
        .sqrt()
}

/// Compute dot product between two embeddings
pub fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return 0.0;
    }

    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Find k nearest neighbors from a set of embeddings
pub fn find_nearest(query: &[f32], embeddings: &[Vec<f32>], k: usize) -> Vec<(usize, f32)> {
    let mut scores: Vec<(usize, f32)> = embeddings
        .iter()
        .enumerate()
        .map(|(i, emb)| (i, cosine_similarity(query, emb)))
        .collect();

    // Sort by similarity (descending)
    scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    scores.into_iter().take(k).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A long input is truncated *before* the template wraps it, so `[CLS]`
    /// and `[SEP]` survive for every strategy.
    #[test]
    fn template_specials_survive_truncation() {
        let json = r#"{
            "model": {"type": "WordLevel", "vocab": {"[CLS]": 0, "[SEP]": 1, "a": 2, "[UNK]": 3}, "unk_token": "[UNK]"},
            "pre_tokenizer": {"type": "Whitespace"},
            "added_tokens": [
                {"id": 0, "content": "[CLS]", "special": true},
                {"id": 1, "content": "[SEP]", "special": true}
            ],
            "post_processor": {
                "type": "TemplateProcessing",
                "single": [{"SpecialToken": {"id": "[CLS]", "type_id": 0}},
                           {"Sequence": {"id": "A", "type_id": 0}},
                           {"SpecialToken": {"id": "[SEP]", "type_id": 0}}],
                "pair": []
            }
        }"#;
        let tok = Tokenizer::from_hf_json_str(json).unwrap();
        assert_eq!(tok.template_overhead(), 2);
        let text = vec!["a"; 20].join(" ");
        for truncation in [
            TruncationStrategy::Right,
            TruncationStrategy::Left,
            TruncationStrategy::Middle,
        ] {
            let config = EmbeddingConfig {
                max_length: 6,
                truncation,
                ..Default::default()
            };
            let ex = EmbeddingExtractor::new(config, &crate::model::ModelConfig::default());
            let ids = ex.tokenize(&tok, &text).unwrap();
            assert_eq!(ids.len(), 6);
            assert_eq!(ids.first(), Some(&0), "[CLS] kept");
            assert_eq!(ids.last(), Some(&1), "[SEP] kept");
        }
    }

    /// A `max_length` the template alone fills is a configuration error,
    /// not a silently over-long input.
    #[test]
    fn max_length_must_exceed_the_template() {
        let json = r#"{
            "model": {"type": "WordLevel", "vocab": {"[CLS]": 0, "[SEP]": 1, "a": 2, "[UNK]": 3}, "unk_token": "[UNK]"},
            "pre_tokenizer": {"type": "Whitespace"},
            "added_tokens": [
                {"id": 0, "content": "[CLS]", "special": true},
                {"id": 1, "content": "[SEP]", "special": true}
            ],
            "post_processor": {
                "type": "TemplateProcessing",
                "single": [{"SpecialToken": {"id": "[CLS]", "type_id": 0}},
                           {"Sequence": {"id": "A", "type_id": 0}},
                           {"SpecialToken": {"id": "[SEP]", "type_id": 0}}],
                "pair": []
            }
        }"#;
        let tok = Tokenizer::from_hf_json_str(json).unwrap();
        let config = EmbeddingConfig {
            max_length: 2,
            ..Default::default()
        };
        let ex = EmbeddingExtractor::new(config, &crate::model::ModelConfig::default());
        assert!(matches!(
            ex.tokenize(&tok, "a a"),
            Err(EmbeddingError::MaxLengthTooSmall {
                max_length: 2,
                overhead: 2
            })
        ));
    }

    /// Truncation keeps exactly `max_length` tokens for every strategy.
    #[test]
    fn truncation_keeps_exactly_max_length() {
        for truncation in [
            TruncationStrategy::Right,
            TruncationStrategy::Left,
            TruncationStrategy::Middle,
        ] {
            let config = EmbeddingConfig {
                max_length: 5,
                truncation,
                ..Default::default()
            };
            let ex = EmbeddingExtractor::new(config, &crate::model::ModelConfig::default());
            let tokens: Vec<u32> = (0..12).collect();
            assert_eq!(ex.truncate_tokens(&tokens).len(), 5);
            assert_eq!(ex.truncate_tokens(&tokens[..3]).len(), 3);
        }
    }

    /// The input length is capped to the model's context for every caller.
    #[test]
    fn max_length_is_capped_to_the_model_context() {
        let model = crate::model::ModelConfig {
            max_seq_len: 4,
            ..Default::default()
        };
        let ex = EmbeddingExtractor::new(EmbeddingConfig::default(), &model);
        let tokens: Vec<u32> = (0..12).collect();
        assert_eq!(ex.truncate_tokens(&tokens).len(), 4);
    }

    #[test]
    fn test_embedding_config_default() {
        let config = EmbeddingConfig::default();
        assert_eq!(config.layer, -1);
        assert!(config.normalize);
        assert_eq!(config.pooling, PoolingStrategy::Mean);
    }

    #[test]
    fn test_cosine_similarity() {
        let a = vec![1.0, 0.0, 0.0];
        let b = vec![1.0, 0.0, 0.0];
        assert!((cosine_similarity(&a, &b) - 1.0).abs() < 0.001);

        let c = vec![0.0, 1.0, 0.0];
        assert!((cosine_similarity(&a, &c)).abs() < 0.001);
    }

    #[test]
    fn test_euclidean_distance() {
        let a = vec![0.0, 0.0];
        let b = vec![3.0, 4.0];
        assert!((euclidean_distance(&a, &b) - 5.0).abs() < 0.001);
    }

    #[test]
    fn test_find_nearest() {
        let query = vec![1.0, 0.0];
        let embeddings = vec![
            vec![1.0, 0.0], // Most similar
            vec![0.0, 1.0], // Orthogonal
            vec![0.7, 0.7], // Somewhat similar
        ];

        let nearest = find_nearest(&query, &embeddings, 2);
        assert_eq!(nearest.len(), 2);
        assert_eq!(nearest[0].0, 0); // First embedding is most similar
    }

    #[test]
    fn test_normalize() {
        let extractor = EmbeddingExtractor {
            config: EmbeddingConfig::default(),
            hidden_dim: 3,
        };

        let embedding = vec![3.0, 4.0, 0.0];
        let normalized = extractor.normalize_embedding(&embedding);

        let norm: f32 = normalized.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 0.001);
    }

    #[test]
    fn test_embeddings_are_hidden_states_not_logits() {
        use crate::backend::cpu::CpuBackend;
        use crate::model::{Architecture, InferenceContext, Model, ModelConfig, ModelResult};
        use crate::tensor::Tensor;
        use std::sync::Arc;

        // Tiny model where hidden_size (4) != vocab_size (8) so a hidden-state
        // vector is unambiguously distinguishable from a logits vector by
        // length alone.
        struct MockModel {
            config: ModelConfig,
        }

        impl Model for MockModel {
            fn forward(&self, _tokens: &[u32], _ctx: &mut InferenceContext) -> ModelResult<Tensor> {
                // vocab_size-length logits, all distinct from the hidden state.
                Ok(Tensor::from_f32(&[0.5f32; 8], vec![8]).unwrap())
            }

            fn hidden_states(
                &self,
                _tokens: &[u32],
                _ctx: &mut InferenceContext,
            ) -> ModelResult<Tensor> {
                // hidden_size-length real embedding.
                Ok(Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], vec![4]).unwrap())
            }

            fn config(&self) -> &ModelConfig {
                &self.config
            }

            fn architecture(&self) -> Architecture {
                Architecture::Llama
            }
        }

        let config = ModelConfig {
            vocab_size: 8,
            hidden_size: 4,
            num_layers: 1,
            num_heads: 1,
            num_kv_heads: 1,
            head_dim: 4,
            max_seq_len: 16,
            ..Default::default()
        };
        let model = MockModel {
            config: config.clone(),
        };

        let backend: Arc<dyn crate::backend::Backend> = Arc::new(CpuBackend::new());
        let mut ctx = InferenceContext::new(&config, backend);

        let extractor = EmbeddingExtractor::new(
            EmbeddingConfig {
                pooling: PoolingStrategy::Last,
                normalize: false,
                ..Default::default()
            },
            &config,
        );

        let tokens = [1u32, 2, 3];
        let per_token = extractor
            .get_token_embeddings(&model, &mut ctx, &tokens)
            .expect("hidden-state extraction should succeed");

        // Each vector is a hidden state: length == hidden_dim, not vocab_size.
        assert_eq!(per_token.len(), tokens.len());
        for v in &per_token {
            assert_eq!(v.len(), config.hidden_size);
            assert_ne!(v.len(), config.vocab_size);
        }

        // Pooled embedding is hidden_size, and differs from the logits vector
        // (both in length and in value).
        let pooled = extractor.pool_embeddings(&per_token, tokens.len());
        assert_eq!(pooled.len(), config.hidden_size);

        let logits = model.forward(&tokens, &mut ctx).unwrap();
        let logits = logits.as_f32().unwrap();
        assert_ne!(pooled.len(), logits.len());
        assert_eq!(pooled, vec![1.0, 2.0, 3.0, 4.0]);
    }

    /// A bidirectional encoder is embedded from its whole-sequence states
    /// (one call, every position), never fed token by token.
    #[test]
    fn an_encoder_is_embedded_from_its_whole_sequence() {
        use crate::backend::cpu::CpuBackend;
        use crate::model::{Architecture, InferenceContext, Model, ModelConfig, ModelResult};
        use crate::tensor::Tensor;
        use std::sync::Arc;

        struct Encoder {
            config: ModelConfig,
        }

        impl Model for Encoder {
            fn forward(&self, _tokens: &[u32], _ctx: &mut InferenceContext) -> ModelResult<Tensor> {
                unreachable!("an encoder is not run causally")
            }

            fn hidden_states(
                &self,
                _tokens: &[u32],
                _ctx: &mut InferenceContext,
            ) -> ModelResult<Tensor> {
                unreachable!("an encoder is not fed token by token")
            }

            fn encode_sequence(
                &self,
                tokens: &[u32],
                _ctx: &mut InferenceContext,
            ) -> ModelResult<Vec<Tensor>> {
                // Position i's state depends on the whole length.
                let n = tokens.len() as f32;
                Ok((0..tokens.len())
                    .map(|i| Tensor::from_f32(&[i as f32, n], vec![2]).unwrap())
                    .collect())
            }

            fn config(&self) -> &ModelConfig {
                &self.config
            }

            fn architecture(&self) -> Architecture {
                Architecture::Bert
            }
        }

        let config = ModelConfig {
            vocab_size: 8,
            hidden_size: 2,
            num_layers: 1,
            num_heads: 1,
            num_kv_heads: 1,
            head_dim: 2,
            max_seq_len: 16,
            ..Default::default()
        };
        let model = Encoder {
            config: config.clone(),
        };
        let backend: Arc<dyn crate::backend::Backend> = Arc::new(CpuBackend::new());
        let mut ctx = InferenceContext::new(&config, backend);
        let extractor = EmbeddingExtractor::new(
            EmbeddingConfig {
                pooling: PoolingStrategy::Mean,
                normalize: false,
                ..Default::default()
            },
            &config,
        );
        let embedding = extractor
            .embed_tokens(&model, &mut ctx, &[1, 2, 3])
            .unwrap();
        assert_eq!(embedding, vec![1.0, 3.0]);
    }

    #[test]
    fn test_pooling_mean() {
        let extractor = EmbeddingExtractor {
            config: EmbeddingConfig {
                pooling: PoolingStrategy::Mean,
                ..Default::default()
            },
            hidden_dim: 2,
        };

        let embeddings = vec![vec![1.0, 0.0], vec![0.0, 1.0]];

        let pooled = extractor.pool_embeddings(&embeddings, 2);
        assert!((pooled[0] - 0.5).abs() < 0.001);
        assert!((pooled[1] - 0.5).abs() < 0.001);
    }
}
