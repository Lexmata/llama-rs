//! Distributed model that implements the `Model` trait
//!
//! Wraps the pipeline executor to provide transparent distributed inference
//! through the same `Model` interface used by `Engine`.

use std::sync::Arc;

use crate::backend::Backend;
use crate::model::layers::{Linear, NormLayer};
use crate::model::{Architecture, InferenceContext, Model, ModelConfig, ModelError, ModelResult};
use crate::tensor::{DType, Tensor};

use super::pipeline::PipelineExecutor;

/// A model that distributes transformer layers across remote shards
/// while keeping embedding and output projection on the coordinator.
///
/// Implements the `Model` trait so it can be used transparently with `Engine`.
pub struct DistributedModel {
    /// Token embedding table (kept on coordinator)
    token_embedding: Tensor,
    /// Final normalization (kept on coordinator)
    norm: NormLayer,
    /// Output projection to vocab logits (kept on coordinator)
    output: Linear,
    /// Pipeline executor that chains forward passes across shards. Not
    /// locked: every context is its own sequence on the shards, so
    /// concurrent forwards pipeline through the stages instead of queueing
    /// here.
    pipeline: PipelineExecutor,
    /// Model configuration
    config: ModelConfig,
    /// Model architecture
    architecture: Architecture,
}

impl DistributedModel {
    /// Create a new distributed model.
    pub fn new(
        token_embedding: Tensor,
        norm: NormLayer,
        output: Linear,
        pipeline: PipelineExecutor,
        config: ModelConfig,
        architecture: Architecture,
    ) -> Self {
        Self {
            token_embedding,
            norm,
            output,
            pipeline,
            config,
            architecture,
        }
    }

    /// Dequantize the embedding table to f32 for token lookup.
    /// One embedding row, dequantized on its own.
    ///
    /// The table is `[vocab, hidden]` row-major and every GGUF quantization
    /// blocks along the last dimension, so row `t` is a contiguous byte span
    /// and can be dequantized without touching the other 150k rows. Earlier
    /// versions dequantized the whole table per token, then once and kept the
    /// f32 copy -- 4.7 GB resident for Kimi-class vocabularies, twice that
    /// while building it. A row is a few KB.
    fn embedding_row(&self, token: usize, backend: &dyn Backend) -> ModelResult<Vec<f32>> {
        let hidden = self.config.hidden_size;
        let dtype = self.token_embedding.dtype();
        let bs = dtype.block_size();
        if !hidden.is_multiple_of(bs) {
            return Err(ModelError::ConfigError(format!(
                "hidden_size {hidden} is not a multiple of the embedding block size {bs}"
            )));
        }
        let row_bytes = hidden / bs * dtype.block_bytes();
        let data = self.token_embedding.data();
        let (start, end) = (token * row_bytes, (token + 1) * row_bytes);
        // The metadata's vocab_size and the tensor's real row count can
        // disagree; the guard on the token id alone cannot see that.
        if end > data.len() {
            return Err(ModelError::InvalidMetadata {
                key: "token_embd.weight".into(),
                message: format!(
                    "token {token} needs bytes {start}..{end} but the table holds {}",
                    data.len()
                ),
            });
        }
        if dtype == DType::F32 {
            return Ok(data[start..end]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect());
        }
        let row = Tensor::new(data[start..end].to_vec(), vec![1, hidden], dtype)?;
        let mut out = Tensor::zeros(vec![1, hidden], DType::F32);
        backend.dequantize(&row, &mut out)?;
        Ok(out.as_f32()?.to_vec())
    }

    /// A context sized for what the coordinator actually runs: nothing.
    ///
    /// The trait default builds a full dense KV cache from `config()` -- for a
    /// 78-layer model at native context that is hundreds of GiB reserved on a
    /// node that runs no layers. The coordinator only reads
    /// `kv_cache.seq_len`, so a zero-layer cache carries everything it uses.
    fn empty_context(&self, backend: Arc<dyn Backend>) -> InferenceContext {
        let mut cfg = self.config.clone();
        cfg.num_layers = 0;
        cfg.kv_source_layer = None;
        // Otherwise `build_kv_cache` takes the heterogeneous branch with an
        // empty mapping and panics.
        cfg.attention_layer_configs = None;
        InferenceContext::new(&cfg, backend)
    }

    /// Free `ctx`'s sequence on every shard. A context that simply goes away
    /// otherwise holds one of `max_sequences` slots until it ages out; a
    /// server that knows a session is over should release it. The context
    /// can still be reused: its next forward at position 0 starts over.
    pub fn release_sequence(&self, ctx: &InferenceContext) -> ModelResult<()> {
        let handle = super::multi_thread_runtime().ok_or_else(|| {
            ModelError::ConfigError(
                "distributed model requires a multi-thread tokio runtime".into(),
            )
        })?;
        tokio::task::block_in_place(|| {
            handle.block_on(self.pipeline.release_sequence(ctx.sequence_id))
        })
        .map_err(|e| ModelError::Distributed(e.to_string()))
    }

    /// Compute logits from hidden state.
    fn compute_logits(&self, hidden: &Tensor, backend: &dyn Backend) -> ModelResult<Tensor> {
        let mut normed = Tensor::zeros(hidden.shape().to_vec(), DType::F32);
        self.norm.forward(hidden, &mut normed, backend)?;

        let mut logits = Tensor::zeros(vec![self.config.vocab_size], DType::F32);
        self.output.forward(&normed, &mut logits, backend)?;

        Ok(logits)
    }
}

impl Model for DistributedModel {
    fn create_context(&self, backend: Arc<dyn Backend>) -> InferenceContext {
        self.empty_context(backend)
    }

    fn forward(&self, tokens: &[u32], ctx: &mut InferenceContext) -> ModelResult<Tensor> {
        let hidden = self.run_pipeline(tokens, ctx)?;
        self.compute_logits(&hidden, ctx.backend.as_ref())
    }

    /// Final-layer hidden state after the final norm, as `LlamaModel` exposes
    /// it. Without this override the trait default refused, and `Engine::embed`
    /// on a distributed engine failed outright.
    fn hidden_states(&self, tokens: &[u32], ctx: &mut InferenceContext) -> ModelResult<Tensor> {
        let hidden = self.run_pipeline(tokens, ctx)?;
        let backend = ctx.backend.as_ref();
        let mut normed = Tensor::zeros(hidden.shape().to_vec(), DType::F32);
        self.norm.forward(&hidden, &mut normed, backend)?;
        Ok(normed)
    }
    fn config(&self) -> &ModelConfig {
        &self.config
    }

    fn architecture(&self) -> Architecture {
        self.architecture
    }
}

impl DistributedModel {
    /// Feed `tokens` through the pipeline one at a time and return the last
    /// token's output hidden state (before the final norm).
    fn run_pipeline(&self, tokens: &[u32], ctx: &mut InferenceContext) -> ModelResult<Tensor> {
        let backend = ctx.backend.as_ref();

        let new_pos = ctx.position + tokens.len();
        if new_pos > self.config.max_seq_len {
            return Err(ModelError::ContextLengthExceeded {
                current: new_pos,
                max: self.config.max_seq_len,
            });
        }

        let hidden_size = self.config.hidden_size;
        let vocab_size = self.config.vocab_size;

        // We need to call async pipeline.forward() from sync Model::forward().
        // Use the tokio runtime handle from the current async context.
        let handle = super::multi_thread_runtime().ok_or_else(|| {
            ModelError::ConfigError(
                "distributed model requires a multi-thread tokio runtime".into(),
            )
        })?;

        if tokens.is_empty() {
            return Err(ModelError::ConfigError("No tokens to process".into()));
        }
        // All tokens in ONE pipeline pass: T rows of embeddings go to stage 0
        // together, every stage processes them layer-major, and only the last
        // row comes back for logits. Per token that is three network crossings
        // for the whole prompt instead of three per token, and each shard sees
        // a layer's experts once per prompt instead of once per token.
        let mut flat: Vec<f32> = Vec::with_capacity(tokens.len() * hidden_size);
        for &token in tokens {
            let token_idx = token as usize;
            if token_idx >= vocab_size {
                return Err(ModelError::InvalidMetadata {
                    key: "token".into(),
                    message: format!("Token ID {} exceeds vocab size {}", token, vocab_size),
                });
            }
            flat.extend_from_slice(&self.embedding_row(token_idx, backend)?);
        }
        let hidden = if tokens.len() == 1 {
            Tensor::from_f32(&flat, vec![hidden_size])?
        } else {
            Tensor::from_f32(&flat, vec![tokens.len(), hidden_size])?
        };

        // The shards key their KV state by the context's sequence id, and a
        // request at position 0 starts that sequence over on every node -- so
        // `ctx.reset()` and a fresh context both begin clean without a
        // separate reset round-trip.
        let start_pos = ctx.position;
        let output = tokio::task::block_in_place(|| {
            handle.block_on(self.pipeline.forward(&hidden, start_pos, ctx.sequence_id))
        })
        .map_err(|e| match e {
            super::DistributedError::SequenceLost { sequence_id, .. } => {
                ModelError::SequenceEvicted { sequence_id }
            }
            other => ModelError::Distributed(other.to_string()),
        })?;

        // The wire decides the shape; validate it before indexing by ours.
        let expected: &[usize] = if tokens.len() == 1 {
            &[hidden_size]
        } else {
            &[tokens.len(), hidden_size]
        };
        if output.shape() != expected {
            return Err(ModelError::Distributed(format!(
                "pipeline returned a {:?} hidden state for {} token(s) of width {hidden_size}",
                output.shape(),
                tokens.len()
            )));
        }

        ctx.position = new_pos;
        ctx.kv_cache.seq_len = new_pos;

        // Last row only.
        if output.ndim() == 2 {
            let all = output.as_f32()?;
            let last = &all[all.len() - hidden_size..];
            Ok(Tensor::from_f32(last, vec![hidden_size])?)
        } else {
            Ok(output)
        }
    }
}
