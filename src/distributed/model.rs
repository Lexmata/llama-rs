//! Distributed model that implements the `Model` trait
//!
//! Wraps the pipeline executor to provide transparent distributed inference
//! through the same `Model` interface used by `Engine`.

use std::sync::Arc;

use crate::backend::Backend;
use crate::model::layers::{Linear, NormLayer};
use crate::model::qwen4exp::Qwen4ExpHead;
use crate::model::{Architecture, InferenceContext, Model, ModelConfig, ModelError, ModelResult};
use crate::tensor::{DType, Tensor};

use super::pipeline::PipelineExecutor;

/// The pieces a coordinator keeps while the layers run on shards, and how it
/// turns a token stream into shard 0's stage-boundary input and the last
/// stage's output back into logits.
///
/// Two shapes exist because the two model families disagree at *both* ends:
/// every other architecture embeds to `[T, hidden_size]`, runs the layers,
/// applies a final norm and projects; `qwen4exp` embeds to `[T, hidden_size]`,
/// **broadcasts** it to the `hc` hyper-connection streams as the widened
/// `[T, hc*hidden_size]` residual, and its final norm is the `hc_head` mixer,
/// which reads the widened residual back down to `[T, hidden_size]`.
///
/// The variant size difference is real (`Normed` carries two weight structs,
/// `Qwen4Exp` a boxed head), but this is built exactly once per model and
/// lives inside `DistributedModel`, so the boxing clippy suggests would add
/// indirection to a per-model struct for no benefit.
///
/// `pub(crate)`: only the coordinator constructs a head, so this is not part
/// of the crate's public API.
#[allow(clippy::large_enum_variant)]
pub(crate) enum CoordinatorHead {
    /// `output_norm` + output projection; the pre-`qwen4exp` path, unchanged.
    Normed {
        /// Final normalization (kept on coordinator)
        norm: NormLayer,
        /// Output projection to vocab logits (kept on coordinator)
        output: Linear,
    },
    /// `qwen4exp`: token embedding, `hc_head` (which *is* the final norm) and
    /// the output projection. The embedding is broadcast to the `hc` streams
    /// by [`DistributedModel::widen_embedding`].
    Qwen4Exp {
        /// The embedding, `hc_head` and output, in one builder's struct.
        head: Box<Qwen4ExpHead>,
    },
}

/// A model that distributes transformer layers across remote shards
/// while keeping embedding and output projection on the coordinator.
///
/// Implements the `Model` trait so it can be used transparently with `Engine`.
pub struct DistributedModel {
    /// Token embedding table (kept on coordinator)
    token_embedding: Tensor,
    /// Final norm + output projection, or qwen4exp's head bundle.
    head: CoordinatorHead,
    /// Pipeline executor that chains forward passes across shards. Not
    /// locked: every context is its own sequence on the shards, so
    /// concurrent forwards pipeline through the stages instead of queueing
    /// here.
    pipeline: PipelineExecutor,
    /// Model configuration
    config: ModelConfig,
    /// Model architecture
    architecture: Architecture,
    /// The Join service and mDNS advertisement of a cluster whose shards
    /// joined this root, held so the root stays discoverable (and withdraws
    /// cleanly) for the model's lifetime.
    discovery: Option<super::discovery::RootAdvertisement>,
    /// This root's proof to the shards that joined it (with discovery): what
    /// fault recovery or a tensor-parallel client needs to reach them.
    shard_credentials: Option<super::shard_auth::ShardCredentials>,
    /// The health monitor started for a cluster with `[fault_tolerance]`
    /// (stopped when the model is dropped).
    health: Option<super::fault::HealthMonitor>,
}

impl DistributedModel {
    /// Create a new distributed model with the `NormLayer + Linear` head.
    pub fn new(
        token_embedding: Tensor,
        norm: NormLayer,
        output: Linear,
        pipeline: PipelineExecutor,
        config: ModelConfig,
        architecture: Architecture,
    ) -> Self {
        Self::with_head(
            token_embedding,
            CoordinatorHead::Normed { norm, output },
            pipeline,
            config,
            architecture,
        )
    }

    /// Create a new distributed model with a caller-built head, so a
    /// `qwen4exp` coordinator can keep its `HcBlock + Linear` head instead.
    /// `pub(crate)`: the head enum is crate-internal, so only the coordinator
    /// calls this.
    pub(crate) fn with_head(
        token_embedding: Tensor,
        head: CoordinatorHead,
        pipeline: PipelineExecutor,
        config: ModelConfig,
        architecture: Architecture,
    ) -> Self {
        Self {
            token_embedding,
            head,
            pipeline,
            config,
            architecture,
            discovery: None,
            shard_credentials: None,
            health: None,
        }
    }

    /// Keep `ad` alive as long as this model.
    pub fn with_discovery(mut self, ad: Option<super::discovery::RootAdvertisement>) -> Self {
        self.discovery = ad;
        self
    }

    /// Keep `monitor` (already started) for the model's lifetime.
    pub fn with_health_monitor(mut self, monitor: super::fault::HealthMonitor) -> Self {
        self.health = Some(monitor);
        self
    }

    /// The health monitor watching this cluster's shards, when the cluster
    /// config has a `[fault_tolerance]` table: its
    /// [`super::fault::HealthMonitor::cluster_health`] reports each shard
    /// (a restarted shard reads as failed until it is recovered).
    pub fn health_monitor(&self) -> Option<&super::fault::HealthMonitor> {
        self.health.as_ref()
    }

    /// Record the root's proof to its shards (see [`Self::shard_credentials`]).
    pub fn with_shard_credentials(
        mut self,
        credentials: Option<super::shard_auth::ShardCredentials>,
    ) -> Self {
        self.shard_credentials = credentials;
        self
    }

    /// Re-admit joined shards that restart after the cluster formed, so they
    /// stay held by this root for a recovery to reach (see
    /// [`super::discovery::RootAdvertisement::readmit_restarted_shards`]).
    /// A no-op when every shard is listed.
    pub fn readmit_restarted_shards(&self) {
        if let Some(ad) = &self.discovery {
            ad.readmit_restarted_shards();
        }
    }

    /// Where joined shards that moved after the cluster formed are reached
    /// now (see [`super::shard_auth::MovedShards`]); empty when every shard
    /// is listed.
    pub fn moved_shards(&self) -> super::shard_auth::MovedShards {
        self.discovery
            .as_ref()
            .map(|ad| ad.moved_shards())
            .unwrap_or_default()
    }

    /// The root's proof to the shards that joined this cluster, `None` when
    /// every shard is listed. A shard that joined accepts state-changing
    /// calls only with it: pass it to [`super::fault::RecoveryManager::new`]
    /// (and to a tensor-parallel client) to reach these shards.
    pub fn shard_credentials(&self) -> Option<&super::shard_auth::ShardCredentials> {
        self.shard_credentials.as_ref()
    }

    /// Number of pipeline stages.
    pub fn num_shards(&self) -> usize {
        self.pipeline.num_shards()
    }

    /// Each stage's `(name, instance id)` as loaded: seed a
    /// [`super::fault::HealthMonitor`] with it
    /// ([`super::fault::HealthMonitor::with_loaded_instances`]).
    pub fn shard_instance_ids(&self) -> Vec<(String, String)> {
        self.pipeline.shard_instance_ids()
    }

    /// Cap the rows in a single pipeline message, overriding the
    /// [`MAX_MESSAGE_BYTES`](super::MAX_MESSAGE_BYTES)-derived default.
    ///
    /// Production leaves this unset: the default chunks a prefill only when it
    /// would exceed the message cap. A test sets it low to force the chunked
    /// path on a fixture too small to reach the real cap, and the over-cap
    /// parity test is what proves chunked == single-pass end to end.
    pub fn with_max_rows_per_message(mut self, rows: usize) -> Self {
        self.pipeline = self.pipeline.with_max_rows_per_message(rows);
        self
    }

    /// How many sub-chunks the pipeline has split payloads into over this
    /// model's lifetime.
    ///
    /// Delegates to [`PipelineExecutor::sub_chunk_count`]. An over-cap prefill
    /// of `T` rows at a cap of `r` contributes `ceil(T / r)`; a payload that
    /// fits the cap contributes one. The over-cap integration tests read this
    /// to prove the `with_max_rows_per_message` override actually forced the
    /// split, which the logit equality alone cannot establish.
    pub fn sub_chunk_count(&self) -> usize {
        self.pipeline.sub_chunk_count()
    }

    /// The pipeline this model drives, for callers that run hidden states
    /// through the shards directly (e.g. to read every row of a prefill
    /// with [`PipelineExecutor::forward_tokens`]).
    pub fn pipeline(&self) -> &PipelineExecutor {
        &self.pipeline
    }

    /// The stage-boundary element width for this model: `hidden_size` for
    /// every architecture but `qwen4exp`, whose inter-layer state is the
    /// widened hyper-connection residual.
    fn wire_width(&self) -> usize {
        super::wire_element_width(&self.config)
    }

    /// Broadcast a token-major `[T, hidden_size]` embedding into the widened
    /// `[T, hc*hidden_size]` hyper-connection residual for stage 0.
    ///
    /// The order is the inverse of the shard's
    /// `qwen4exp_wire_to_residual`: element `d = e*hc + c` of row `t` holds
    /// the embedding's `e`, identical for every stream `c`, exactly as the
    /// single-node [`Qwen4ExpModel::run`](crate::model::qwen4exp) widens it.
    fn widen_embedding(
        emb: &[f32],
        n_embd: usize,
        hc: usize,
        tokens: usize,
    ) -> ModelResult<Vec<f32>> {
        let width = n_embd.checked_mul(hc).ok_or_else(|| {
            ModelError::ConfigError("qwen4exp: hc * hidden_size overflows usize".into())
        })?;
        if emb.len() != tokens * n_embd {
            return Err(ModelError::ConfigError(format!(
                "qwen4exp embedding: {} values for {tokens} tokens of width {n_embd}",
                emb.len()
            )));
        }
        let mut out = vec![0.0f32; tokens * width];
        for t in 0..tokens {
            for e in 0..n_embd {
                let v = emb[t * n_embd + e];
                for c in 0..hc {
                    out[t * width + e * hc + c] = v;
                }
            }
        }
        Ok(out)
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
        // `row_bytes` is derived from the config, so a table narrower than
        // `hidden` silently gathers a prefix of each row. The buffer-length
        // guard below only catches rows past the end, so check the width here
        // as `gather_token_embeddings` does on the single-node path.
        let table_width = self.token_embedding.shape().first().copied().unwrap_or(0);
        if table_width != hidden {
            return Err(ModelError::InvalidMetadata {
                key: "token_embd.weight".into(),
                message: format!(
                    "token_embd.weight row width {table_width} does not match hidden_size \
                     {hidden}"
                ),
            });
        }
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

    /// Compute logits from a stage's output, applying whichever final norm
    /// this model has.
    ///
    /// A `qwen4exp` pipeline returns the widened `[T, hc*hidden_size]`
    /// residual; its final norm is `hc_head`, which mixes the streams down to
    /// `[n_embd, T]`. Every other architecture returns `[T, hidden_size]` and
    /// uses the plain norm.
    fn compute_logits(&self, hidden: &Tensor, backend: &dyn Backend) -> ModelResult<Tensor> {
        match &self.head {
            CoordinatorHead::Normed { norm, output } => {
                let mut normed = Tensor::zeros(hidden.shape().to_vec(), DType::F32);
                norm.forward(hidden, &mut normed, backend)?;

                let mut logits = Tensor::zeros(vec![self.config.vocab_size], DType::F32);
                output.forward(&normed, &mut logits, backend)?;

                Ok(logits)
            }
            CoordinatorHead::Qwen4Exp { head } => {
                let (normed, _inject) = self.hc_head_mix(hidden, backend)?;
                let last = crate::model::qwen4exp::Qwen4ExpModel::last_column(&normed)?;
                let mut logits = Tensor::zeros(vec![self.config.vocab_size], DType::F32);
                head.output.forward_no_bias(&last, &mut logits, backend)?;
                Ok(logits)
            }
        }
    }

    /// Apply the `qwen4exp` `hc_head` to a widened `[T, hc*n_embd]` stage
    /// output, returning `[n_embd, T]`. The shard's residual order is
    /// `[n_embd, hc, T]`, so the transposition matches
    /// `qwen4exp_wire_to_residual` on the shard side.
    fn hc_head_mix(&self, hidden: &Tensor, backend: &dyn Backend) -> ModelResult<(Tensor, Tensor)> {
        let CoordinatorHead::Qwen4Exp { head } = &self.head else {
            return Err(ModelError::ConfigError(
                "hc_head_mix called on a non-qwen4exp coordinator head".into(),
            ));
        };
        let qe = self.config.qwen4exp.as_ref().ok_or_else(|| {
            ModelError::ConfigError("qwen4exp head without a qwen4exp config".into())
        })?;
        let n_embd = self.config.hidden_size;
        let hc = qe.hc_count;
        let width = n_embd.checked_mul(hc).ok_or_else(|| {
            ModelError::ConfigError("qwen4exp: hc * hidden_size overflows usize".into())
        })?;
        let shape = hidden.shape();
        let rows = if shape.len() == 2 { shape[0] } else { 1 };
        if shape.last() != Some(&width) {
            return Err(ModelError::Distributed(format!(
                "the pipeline returned a {shape:?} tensor but qwen4exp's stage boundary is \
                 {width} wide"
            )));
        }
        let data = hidden.as_f32()?;
        let mut residual = vec![0.0f32; width * rows];
        for t in 0..rows {
            for d in 0..width {
                residual[d * rows + t] = data[t * width + d];
            }
        }
        let residual = Tensor::from_f32(&residual, vec![n_embd, hc, rows])?;
        head.hc_head.mix(&residual, hc, backend)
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
        match &self.head {
            CoordinatorHead::Normed { norm, .. } => {
                let mut normed = Tensor::zeros(hidden.shape().to_vec(), DType::F32);
                norm.forward(&hidden, &mut normed, backend)?;
                Ok(normed)
            }
            // The `hc_head` is qwen4exp's final norm; its `[n_embd, T]` output
            // is the equivalent post-norm stack. The trait contract is the
            // LAST token only, exactly as the single-node
            // `Qwen4ExpModel::hidden_states` returns, so take that column.
            CoordinatorHead::Qwen4Exp { .. } => {
                let (normed, _inject) = self.hc_head_mix(&hidden, backend)?;
                crate::model::qwen4exp::Qwen4ExpModel::last_column(&normed)
            }
        }
    }
    /// Free `ctx`'s sequence on every shard. A context that simply goes away
    /// otherwise holds one of `max_sequences` slots until it ages out; a
    /// server that knows a session is over should release it. The context
    /// can still be reused: its next forward at position 0 starts over.
    fn release_sequence(&self, ctx: &InferenceContext) -> ModelResult<()> {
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

    fn config(&self) -> &ModelConfig {
        &self.config
    }

    fn architecture(&self) -> Architecture {
        self.architecture
    }
}

impl DistributedModel {
    /// Feed `tokens` through the pipeline and return the last stage's output
    /// for the LAST position only (the stage trims it; only its logits are
    /// needed): `[hidden_size]` before the final norm for every architecture
    /// but `qwen4exp`, whose output is the widened `[hc*hidden_size]`
    /// hyper-connection residual, before `hc_head`. For every row, use
    /// [`PipelineExecutor::forward_tokens`] through [`Self::pipeline`].
    fn run_pipeline(&self, tokens: &[u32], ctx: &mut InferenceContext) -> ModelResult<Tensor> {
        let backend = ctx.backend.as_ref();

        let new_pos = ctx
            .position
            .checked_add(tokens.len())
            .ok_or_else(|| ModelError::ConfigError("distributed position overflow".into()))?;
        if new_pos > self.config.max_seq_len {
            return Err(ModelError::ContextLengthExceeded {
                current: new_pos,
                max: self.config.max_seq_len,
            });
        }

        let hidden_size = self.config.hidden_size;
        let width = self.wire_width();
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
        // `qwen4exp` broadcasts the embedding into its `hc` streams before
        // stage 0; every other architecture sends the embedding as-is.
        let (flat, width) = match &self.head {
            CoordinatorHead::Normed { .. } => (flat, width),
            CoordinatorHead::Qwen4Exp { .. } => {
                let qe = self.config.qwen4exp.as_ref().ok_or_else(|| {
                    ModelError::ConfigError("qwen4exp head without a qwen4exp config".into())
                })?;
                (
                    Self::widen_embedding(&flat, hidden_size, qe.hc_count, tokens.len())?,
                    width,
                )
            }
        };
        let hidden = if tokens.len() == 1 {
            Tensor::from_f32(&flat, vec![width])?
        } else {
            Tensor::from_f32(&flat, vec![tokens.len(), width])?
        };

        // The shards key their KV state by the context's sequence id, and a
        // request at position 0 starts that sequence over on every node -- so
        // `ctx.reset()` and a fresh context both begin clean without a
        // separate reset round-trip.
        let start_pos = ctx.position;
        // Only the last row is ever read here (logits, or the final-norm
        // hidden state), so the final stage is asked for just that row.
        let output = tokio::task::block_in_place(|| {
            handle.block_on(self.pipeline.forward_last_row(
                &hidden,
                // Only qwen4exp's PLE layers read the token ids: every other
                // architecture sends none (no copy, nothing on the wire).
                if matches!(self.head, CoordinatorHead::Qwen4Exp { .. }) {
                    tokens
                } else {
                    &[]
                },
                start_pos,
                ctx.sequence_id,
            ))
        })
        .map_err(|e| match e {
            super::DistributedError::SequenceLost { sequence_id, .. } => {
                ModelError::SequenceEvicted { sequence_id }
            }
            other => ModelError::Distributed(other.to_string()),
        })?;

        // The wire decides the shape; validate it before handing it on. Row
        // major `[width]`: deliberately NOT `Qwen4ExpModel::last_column`,
        // which indexes a column-major `[n_embd, T]` tensor.
        if output.shape() != [width] {
            return Err(ModelError::Distributed(format!(
                "pipeline returned a {:?} hidden state for the last of {} token(s) of width \
                 {width}",
                output.shape(),
                tokens.len()
            )));
        }

        ctx.position = new_pos;
        ctx.kv_cache.seq_len = new_pos;
        Ok(output)
    }
}

#[cfg(test)]
mod widen_tests {
    use super::DistributedModel;

    /// The coordinator's broadcast and the shard's
    /// `qwen4exp_wire_to_residual` must agree element for element: the
    /// element at wire index `e*hc + c` of row `t` must be the embedding's
    /// `e`, identical across `c`, which is exactly the widened residual the
    /// single-node model builds before stage 0.
    #[test]
    fn the_embedding_broadcasts_across_hc_streams_in_wire_order() {
        let n_embd = 3;
        let hc = 2;
        // Two tokens, token-major [T, n_embd].
        let emb = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let widened = DistributedModel::widen_embedding(&emb, n_embd, hc, 2).unwrap();
        assert_eq!(widened.len(), 2 * n_embd * hc);
        // Row 0: e=0 -> 1,1 ; e=1 -> 2,2 ; e=2 -> 3,3.
        assert_eq!(widened[0..6], [1.0, 1.0, 2.0, 2.0, 3.0, 3.0]);
        // Row 1 follows at the same stride.
        assert_eq!(widened[6..12], [4.0, 4.0, 5.0, 5.0, 6.0, 6.0]);
    }

    /// A width the shard will reject (wrong embedding length) fails here
    /// rather than building a wire tensor the shard then refuses.
    #[test]
    fn a_wrong_embedding_length_is_refused() {
        let err = DistributedModel::widen_embedding(&[1.0, 2.0], 2, 2, 2).unwrap_err();
        assert!(
            err.to_string().contains("embedding"),
            "the error must name the embedding: {err}"
        );
    }
}
