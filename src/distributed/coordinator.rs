//! Coordinator for distributed inference
//!
//! The coordinator loads the GGUF model, partitions layers across shards,
//! streams weight tensors to each shard, and builds the `DistributedModel`
//! for inference.

use std::ops::Range;

use crate::model::layers::{Attention, Linear, NormLayer, RMSNorm};
use crate::model::{LlamaModel, Model, ModelError, ModelLoader, RopeType};

use super::config::ClusterConfig;
use super::model::DistributedModel;
use super::pipeline::{PipelineExecutor, ShardConnection};
use super::proto::shard_service_client::ShardServiceClient;
use super::proto::{ConfigureRequest, HealthRequest, LayerData, LoadLocalRequest, NamedTensor};
use super::tensor_transfer::tensor_to_proto;
use super::{DistributedError, DistributedResult};

/// Orchestrates the distributed inference cluster.
///
/// Responsible for:
/// - Connecting to shard servers
/// - Loading the model and distributing layers
/// - Building the `DistributedModel` for use with `Engine`
pub struct Coordinator {
    config: ClusterConfig,
}

impl Coordinator {
    /// Create a new coordinator from cluster configuration.
    pub fn new(config: ClusterConfig) -> Self {
        Self { config }
    }

    /// Connect to all shards, load the model, distribute layers,
    /// and return a `DistributedModel` ready for inference.
    pub async fn setup(&self) -> DistributedResult<DistributedModel> {
        tracing::info!(
            "Setting up distributed cluster with {} shards",
            self.config.shards.len()
        );

        // Load the GGUF model on the coordinator
        let loader = ModelLoader::load(&self.config.model_path)?;
        let model = loader.build_model()?;
        let model_config = model.config().clone();

        let num_layers = model_config.num_layers;
        let architecture = model.architecture();

        // Compute layer assignments
        let assignments = self.config.compute_layer_assignments(num_layers)?;

        tracing::info!("Layer assignments:");
        for (i, range) in assignments.iter().enumerate() {
            tracing::info!(
                "  {} -> layers {}..{}",
                self.config.shards[i].name,
                range.start,
                range.end
            );
        }

        // Connect to all shards and configure them
        let mut shard_connections = Vec::new();

        for (i, shard_spec) in self.config.shards.iter().enumerate() {
            let range = &assignments[i];
            let mut client = self
                .connect_and_configure(shard_spec, range, &model_config, num_layers)
                .await?;

            // Stream layer weights to this shard
            self.send_layers(&model, &mut client, range).await?;

            shard_connections.push(ShardConnection {
                client,
                name: shard_spec.name.clone(),
                layer_start: range.start,
                layer_end: range.end,
            });
        }

        // Build the pipeline
        let pipeline = PipelineExecutor::new(shard_connections)?;

        // Extract coordinator-local components (embedding, norm, output)
        let token_embedding = model.token_embedding().clone();
        let norm = NormLayer::RMS(
            RMSNorm::new(model.norm().weight().clone(), model.norm().eps())
                .map_err(DistributedError::Model)?,
        );
        let output = Linear::new(model.output().weight.clone(), model.output().bias.clone())
            .map_err(DistributedError::Model)?;

        let distributed_model = DistributedModel::new(
            token_embedding,
            norm,
            output,
            pipeline,
            model_config,
            architecture,
        );

        tracing::info!("Distributed cluster setup complete");
        Ok(distributed_model)
    }

    /// Set up a cluster whose shards load their own layers from disk.
    ///
    /// This is the path for models that do not fit on the coordinator. It
    /// never calls `build_model`: the partition comes from `plan_only` (a
    /// header walk, no tensor reads), each shard receives a path and its
    /// range, and the coordinator loads only the embedding, final norm and
    /// output projection for itself. On a 744 GB checkpoint the coordinator's
    /// resident footprint is those three tensors.
    ///
    /// Auto-assignment partitions by BYTES, not layer count -- the DeepSeek
    /// and GLM families leave their first layers dense, and a count-balanced
    /// split would hand one node the dense prefix and almost no work.
    pub async fn setup_local(&self) -> DistributedResult<DistributedModel> {
        if self.config.streaming && self.config.streaming_budget_bytes == 0 {
            return Err(DistributedError::Config(
                "streaming requires streaming_budget_bytes > 0; the per-shard expert \
                 cache has no default size"
                    .into(),
            ));
        }
        let plan = ModelLoader::plan_only(&self.config.model_path)?;
        let num_layers = plan.config.num_layers;
        let model_config = plan.config.clone();
        let architecture = plan.architecture;

        let manual = self.config.shards.iter().all(|s| s.layer_range().is_some());
        let assignments = if manual {
            self.config.compute_layer_assignments(num_layers)?
        } else {
            plan.partition(self.config.shards.len())
        };
        if assignments.len() != self.config.shards.len() {
            return Err(DistributedError::Config(format!(
                "{} shards configured but the model partitions into {} stages; \
                 it has only {num_layers} layers",
                self.config.shards.len(),
                assignments.len()
            )));
        }

        tracing::info!(
            "Setting up distributed cluster with {} shards (local load, {} bytes of layers)",
            self.config.shards.len(),
            plan.total_bytes()
        );
        for (i, range) in assignments.iter().enumerate() {
            let bytes: u64 = plan.layers[range.clone()].iter().map(|l| l.bytes).sum();
            tracing::info!(
                "  {} -> layers {}..{} ({bytes} bytes)",
                self.config.shards[i].name,
                range.start,
                range.end
            );
        }

        let mut shard_connections = Vec::new();
        for (i, shard_spec) in self.config.shards.iter().enumerate() {
            let range = &assignments[i];
            let mut client = self
                .connect_and_configure(shard_spec, range, &model_config, num_layers)
                .await?;

            let response = client
                .load_local(LoadLocalRequest {
                    model_path: self.config.model_path.clone(),
                    streaming: self.config.streaming,
                    streaming_budget_bytes: self.config.streaming_budget_bytes,
                })
                .await
                .map_err(|e| {
                    DistributedError::Shard(format!(
                        "shard '{}' failed to load {} locally: {}",
                        shard_spec.name,
                        self.config.model_path,
                        e.message()
                    ))
                })?
                .into_inner();
            if response.layers_loaded as usize != range.len() {
                return Err(DistributedError::Shard(format!(
                    "shard '{}' was assigned {} layers but reports {} loaded",
                    shard_spec.name,
                    range.len(),
                    response.layers_loaded
                )));
            }

            shard_connections.push(ShardConnection {
                client,
                name: shard_spec.name.clone(),
                layer_start: range.start,
                layer_end: range.end,
            });
        }

        let pipeline = PipelineExecutor::new(shard_connections)?;

        // The coordinator's own share: three tensors, whatever the model size.
        let head = ModelLoader::load(&self.config.model_path)?.build_head_and_tail()?;

        Ok(DistributedModel::new(
            head.token_embedding,
            head.norm,
            head.output,
            pipeline,
            model_config,
            architecture,
        ))
    }

    /// Connect to one shard, check its health, and send it the model
    /// configuration for `range`. Shared by both setup paths so the two
    /// cannot drift in what they tell a shard about the model.
    async fn connect_and_configure(
        &self,
        shard_spec: &super::config::ShardSpec,
        range: &Range<usize>,
        model_config: &crate::model::ModelConfig,
        num_layers: usize,
    ) -> DistributedResult<ShardServiceClient<tonic::transport::Channel>> {
        tracing::info!(
            "Connecting to shard '{}' at {}",
            shard_spec.name,
            shard_spec.address
        );

        let endpoint =
            tonic::transport::Channel::from_shared(format!("http://{}", shard_spec.address))
                .map_err(|e| {
                    DistributedError::Config(format!(
                        "invalid shard address '{}': {}",
                        shard_spec.address, e
                    ))
                })?
                .connect_timeout(self.config.connect_timeout())
                .timeout(self.config.request_timeout());

        let channel = endpoint.connect().await.map_err(|e| {
            DistributedError::Shard(format!(
                "failed to connect to shard '{}' at {}: {}",
                shard_spec.name, shard_spec.address, e
            ))
        })?;

        let mut client = ShardServiceClient::new(channel)
            .max_decoding_message_size(256 * 1024 * 1024) // 256MB for weight transfer
            .max_encoding_message_size(256 * 1024 * 1024);

        // Health check
        let health = client.health(HealthRequest {}).await.map_err(|e| {
            DistributedError::HealthCheckFailed {
                name: shard_spec.name.clone(),
                reason: e.to_string(),
            }
        })?;

        let health_resp = health.into_inner();
        if !health_resp.healthy {
            return Err(DistributedError::HealthCheckFailed {
                name: shard_spec.name.clone(),
                reason: "shard reported unhealthy".into(),
            });
        }

        tracing::info!(
            "Shard '{}' healthy (backend: {})",
            shard_spec.name,
            health_resp.backend_name
        );

        // Configure the shard
        let use_neox = matches!(model_config.rope_config.rope_type, RopeType::NeoX);

        let max_seq = if self.config.max_seq_len > 0 {
            self.config.max_seq_len
        } else {
            model_config.max_seq_len
        };

        client
            .configure(ConfigureRequest {
                hidden_size: model_config.hidden_size as u32,
                intermediate_size: model_config.intermediate_size as u32,
                num_layers: num_layers as u32,
                num_heads: model_config.num_heads as u32,
                num_kv_heads: model_config.num_kv_heads as u32,
                head_dim: model_config.head_dim as u32,
                max_seq_len: max_seq as u32,
                norm_eps: model_config.norm_eps,
                rope_freq_base: model_config.rope_config.freq_base,
                rope_freq_scale: model_config.rope_config.freq_scale,
                use_neox_rope: use_neox,
                layer_start: range.start as u32,
                layer_end: range.end as u32,
                use_gpu: self.config.use_gpu,
            })
            .await
            .map_err(|e| {
                DistributedError::Shard(format!(
                    "failed to configure shard '{}': {}",
                    shard_spec.name, e
                ))
            })?;

        Ok(client)
    }

    /// Stream all layer tensors for the given range to a shard.
    async fn send_layers(
        &self,
        model: &LlamaModel,
        client: &mut ShardServiceClient<tonic::transport::Channel>,
        range: &Range<usize>,
    ) -> DistributedResult<()> {
        // Refuse up front anything this protocol cannot carry faithfully.
        // See `check_layer_is_sendable` for why each case is a refusal rather
        // than a silent drop.
        for layer in model
            .layers()
            .iter()
            .filter(|l| range.contains(&l.layer_idx))
        {
            check_layer_is_sendable(layer)?;
        }

        let layers: Vec<LayerData> = model
            .layers()
            .iter()
            .filter(|l| range.contains(&l.layer_idx))
            .map(|layer| {
                let mut tensors = Vec::new();

                tensors.push(NamedTensor {
                    name: "attn_norm.weight".into(),
                    tensor: Some(tensor_to_proto(layer.attn_norm.weight())),
                });

                if let Some(attn) = layer.attention() {
                    tensors.push(NamedTensor {
                        name: "attn_q.weight".into(),
                        tensor: Some(tensor_to_proto(&attn.wq.weight)),
                    });
                    if let Some(ref bias) = attn.wq.bias {
                        tensors.push(NamedTensor {
                            name: "attn_q.bias".into(),
                            tensor: Some(tensor_to_proto(bias)),
                        });
                    }

                    tensors.push(NamedTensor {
                        name: "attn_k.weight".into(),
                        tensor: Some(tensor_to_proto(&attn.wk.weight)),
                    });
                    if let Some(ref bias) = attn.wk.bias {
                        tensors.push(NamedTensor {
                            name: "attn_k.bias".into(),
                            tensor: Some(tensor_to_proto(bias)),
                        });
                    }

                    tensors.push(NamedTensor {
                        name: "attn_v.weight".into(),
                        tensor: Some(tensor_to_proto(&attn.wv.weight)),
                    });
                    if let Some(ref bias) = attn.wv.bias {
                        tensors.push(NamedTensor {
                            name: "attn_v.bias".into(),
                            tensor: Some(tensor_to_proto(bias)),
                        });
                    }

                    tensors.push(NamedTensor {
                        name: "attn_output.weight".into(),
                        tensor: Some(tensor_to_proto(&attn.wo.weight)),
                    });
                    if let Some(ref bias) = attn.wo.bias {
                        tensors.push(NamedTensor {
                            name: "attn_output.bias".into(),
                            tensor: Some(tensor_to_proto(bias)),
                        });
                    }
                }

                tensors.push(NamedTensor {
                    name: "ffn_norm.weight".into(),
                    tensor: Some(tensor_to_proto(layer.ffn_norm.weight())),
                });

                if let Some(ffn) = layer.ffn() {
                    tensors.push(NamedTensor {
                        name: "ffn_gate.weight".into(),
                        tensor: Some(tensor_to_proto(&ffn.w_gate.weight)),
                    });
                    tensors.push(NamedTensor {
                        name: "ffn_up.weight".into(),
                        tensor: Some(tensor_to_proto(&ffn.w_up.weight)),
                    });
                    tensors.push(NamedTensor {
                        name: "ffn_down.weight".into(),
                        tensor: Some(tensor_to_proto(&ffn.w_down.weight)),
                    });
                }

                LayerData {
                    layer_index: layer.layer_idx as u32,
                    tensors,
                }
            })
            .collect();

        let num_layers = layers.len();
        let stream = futures::stream::iter(layers);

        let response = client
            .load_layers(stream)
            .await
            .map_err(|e| DistributedError::Shard(format!("failed to stream layers: {}", e)))?
            .into_inner();

        // The reported count was previously discarded. A shard that loaded
        // fewer layers than were sent -- a truncated stream, a filter on the
        // send side, a partially failed batch -- then passed setup cleanly,
        // and `forward` later indexed a KV cache for a layer that was never
        // built. Confirming the count here turns that into a setup error
        // naming both numbers.
        if response.layers_loaded as usize != num_layers {
            return Err(DistributedError::Shard(format!(
                "sent {num_layers} layers but the shard reports {} loaded; the \
                 pipeline would run against a partial stage",
                response.layers_loaded
            )));
        }

        tracing::info!("Streamed {} layers to shard", num_layers);
        Ok(())
    }
}

/// Refuse any layer this protocol cannot carry FAITHFULLY.
///
/// The shard already refuses tensors it cannot place. That closes one
/// direction only. This side fails OPEN: `send_layers` emits a fixed seven
/// tensor kinds, so any weight or flag outside that set is dropped without a
/// word, and the shard cannot tell "never sent" from "does not exist". Every
/// case below is a real drop in the code as it stood, and each produces a
/// model that loads clean and computes something else:
///
///   * `Attention::q_norm`/`k_norm` -- Qwen3 runs with QK-norm off.
///   * a `NormLayer::Layer` variant -- only `.weight()` crosses the wire, so
///     a LayerNorm silently becomes an RMSNorm and its bias vanishes. That is
///     a different formula, not merely a missing tensor.
///   * dense-FFN biases -- the attention path checks for biases, the FFN path
///     does not; the asymmetry is an oversight rather than a design.
///   * `use_parallel_residual` -- a different residual equation.
///   * `rope_freq_base_override` -- per-layer RoPE collapses to the global.
///   * `use_gelu` -- the shard hardcodes SiLU, so the nonlinearity changes.
///   * post-attention/post-FFN norms and the Gemma PLIE tensors -- whole
///     sublayers with nowhere to go on the wire.
///
/// Refusing rather than extending the protocol here is deliberate: carrying
/// these correctly needs new proto fields AND shard-side reconstruction for
/// each, which is its own change. Until then a clear refusal beats silent
/// wrong math, and the caller learns before the first byte is streamed rather
/// than from a confusing `missing tensor` error raised on another machine.
fn check_layer_is_sendable(
    layer: &crate::model::layers::TransformerLayer,
) -> DistributedResult<()> {
    let idx = layer.layer_idx;
    let refuse = |what: &str| -> DistributedError {
        DistributedError::Model(ModelError::ConfigError(format!(
            "layer {idx}: distributed inference cannot carry {what}; sending it \
             would silently drop weights and serve a different model than the \
             one requested"
        )))
    };

    let (attn, ffn) = layer.kind_name();
    if attn != "full-attention" || ffn != "dense-ffn" {
        return Err(refuse(&format!("a {attn}/{ffn} layer")));
    }
    if !matches!(layer.attn_norm, NormLayer::RMS(_)) || !matches!(layer.ffn_norm, NormLayer::RMS(_))
    {
        return Err(refuse(
            "a non-RMS norm (the wire carries no norm variant tag)",
        ));
    }
    if layer.post_attn_norm.is_some() || layer.post_ffn_norm.is_some() {
        return Err(refuse("post-attention or post-FFN norms"));
    }
    if layer.use_parallel_residual {
        return Err(refuse("parallel residual"));
    }
    if layer.rope_freq_base_override != 0.0 {
        return Err(refuse("a per-layer RoPE freq_base override"));
    }
    if layer.plie_inp_gate.is_some() || layer.plie_proj.is_some() || layer.plie_post_norm.is_some()
    {
        return Err(refuse("Gemma PLIE per-layer projections"));
    }
    if let Some(a) = layer.attention() {
        // The shard rebuilds attention with `Attention::with_rope_type`, which
        // derives eleven fields from `head_dim` and hardcodes the rest. None
        // of them cross the wire, so any layer whose loader set something else
        // is rebuilt as a DIFFERENT attention -- a sliding-window layer as
        // full attention, a partial-RoPE layer as full-RoPE, a softcapped
        // layer without its cap. Every one loads perfectly and attends over
        // the wrong thing.
        //
        // Compared against the constructor's own defaults rather than a
        // hand-copied list, so this cannot drift out of agreement with the
        // reconstruction it is guarding.
        let rebuilt = Attention::with_rope_type(
            Linear::new(a.wq.weight.clone(), a.wq.bias.clone()).map_err(DistributedError::Model)?,
            Linear::new(a.wk.weight.clone(), a.wk.bias.clone()).map_err(DistributedError::Model)?,
            Linear::new(a.wv.weight.clone(), a.wv.bias.clone()).map_err(DistributedError::Model)?,
            Linear::new(a.wo.weight.clone(), a.wo.bias.clone()).map_err(DistributedError::Model)?,
            a.num_heads,
            a.num_kv_heads,
            a.head_dim,
            a.use_neox_rope,
        );

        let mismatched: Vec<&str> = [
            ("key_length", a.key_length != rebuilt.key_length),
            ("value_length", a.value_length != rebuilt.value_length),
            ("rope_dims", a.rope_dims != rebuilt.rope_dims),
            ("rope_freq_dim", a.rope_freq_dim != rebuilt.rope_freq_dim),
            ("scale", a.scale != rebuilt.scale),
            (
                "has_attention_gate",
                a.has_attention_gate != rebuilt.has_attention_gate,
            ),
            ("q_norm/k_norm", a.q_norm.is_some() || a.k_norm.is_some()),
            ("qk_norm_after_rope", a.qk_norm_after_rope),
            ("attn_logit_softcap", a.attn_logit_softcap != 0.0),
            ("rope_partial_at_end", a.rope_partial_at_end),
            ("sliding_window", a.sliding_window != 0),
            ("normalize_v", a.normalize_v),
            ("mrope_sections", a.mrope_sections.is_some()),
        ]
        .iter()
        .filter(|(_, differs)| *differs)
        .map(|(name, _)| *name)
        .collect();

        if !mismatched.is_empty() {
            return Err(refuse(&format!(
                "attention settings the wire does not carry ({})",
                mismatched.join(", ")
            )));
        }
    }
    if let Some(f) = layer.ffn()
        && (f.w_gate.bias.is_some() || f.w_up.bias.is_some() || f.w_down.bias.is_some())
    {
        return Err(refuse("dense-FFN biases"));
    }
    if let Some(f) = layer.ffn()
        && f.use_gelu
    {
        return Err(refuse("a GELU FFN activation (the shard hardcodes SiLU)"));
    }
    Ok(())
}

#[cfg(test)]
mod sendable_tests {
    use super::*;
    use crate::model::layers::{
        Attention, AttentionLayer, FeedForward, FfnLayer, TransformerLayer,
    };
    use crate::tensor::Tensor;

    const H: usize = 8;

    fn vec1(n: usize) -> Tensor {
        Tensor::from_f32(&vec![0.5f32; n], vec![n]).unwrap()
    }
    fn mat(r: usize, c: usize) -> Tensor {
        Tensor::from_f32(&vec![0.5f32; r * c], vec![r, c]).unwrap()
    }
    fn lin() -> Linear {
        Linear::new(mat(H, H), None).unwrap()
    }
    fn rms() -> NormLayer {
        NormLayer::RMS(RMSNorm::new(vec1(H), 1e-5).unwrap())
    }

    /// A plain dense layer, which the protocol CAN carry.
    fn dense_layer() -> TransformerLayer {
        TransformerLayer {
            attn_norm: rms(),
            attn_layer: AttentionLayer::FullAttention(Attention::with_rope_type(
                lin(),
                lin(),
                lin(),
                lin(),
                1,
                1,
                H,
                false,
            )),
            post_attn_norm: None,
            ffn_norm: rms(),
            ffn_layer: FfnLayer::Dense(FeedForward::new(lin(), lin(), lin())),
            post_ffn_norm: None,
            layer_idx: 0,
            use_parallel_residual: false,
            rope_freq_base_override: 0.0,
            plie_inp_gate: None,
            plie_proj: None,
            plie_post_norm: None,
            layer_output_scale: None,
        }
    }

    /// The baseline must pass, or every refusal below proves nothing.
    #[test]
    fn a_plain_dense_layer_is_sendable() {
        check_layer_is_sendable(&dense_layer()).expect("a dense RMS layer must be sendable");
    }

    /// Each of these was a SILENT drop: the layer went over the wire missing
    /// the feature, the shard rebuilt something that loads clean, and the
    /// model computed different math with no error anywhere. A refusal is the
    /// minimum acceptable behaviour until the wire can carry them.
    #[test]
    fn every_unrepresentable_feature_is_refused_by_name() {
        /// A mutation that makes a dense layer unrepresentable, paired with
        /// the word the refusal must contain.
        type Case = (Box<dyn Fn(&mut TransformerLayer)>, &'static str);

        let cases: Vec<Case> = vec![
            (
                Box::new(|l: &mut TransformerLayer| {
                    if let AttentionLayer::FullAttention(a) = &mut l.attn_layer {
                        a.q_norm = Some(RMSNorm::new(vec1(H), 1e-5).unwrap());
                    }
                }),
                "q_norm/k_norm",
            ),
            (
                Box::new(|l: &mut TransformerLayer| {
                    if let AttentionLayer::FullAttention(a) = &mut l.attn_layer {
                        a.sliding_window = 4096;
                    }
                }),
                "sliding_window",
            ),
            (
                Box::new(|l: &mut TransformerLayer| {
                    if let AttentionLayer::FullAttention(a) = &mut l.attn_layer {
                        a.attn_logit_softcap = 50.0;
                    }
                }),
                "attn_logit_softcap",
            ),
            (
                Box::new(|l: &mut TransformerLayer| {
                    if let AttentionLayer::FullAttention(a) = &mut l.attn_layer {
                        a.rope_dims = H / 2;
                    }
                }),
                "rope_dims",
            ),
            (
                Box::new(|l: &mut TransformerLayer| {
                    if let AttentionLayer::FullAttention(a) = &mut l.attn_layer {
                        a.scale = 0.125;
                    }
                }),
                "scale",
            ),
            (
                Box::new(|l: &mut TransformerLayer| {
                    if let AttentionLayer::FullAttention(a) = &mut l.attn_layer {
                        a.mrope_sections = Some(vec![16, 24, 24]);
                    }
                }),
                "mrope_sections",
            ),
            (
                Box::new(|l: &mut TransformerLayer| l.use_parallel_residual = true),
                "parallel residual",
            ),
            (
                Box::new(|l: &mut TransformerLayer| l.rope_freq_base_override = 500_000.0),
                "RoPE freq_base",
            ),
            (
                Box::new(|l: &mut TransformerLayer| l.post_attn_norm = Some(rms())),
                "post-attention",
            ),
            (
                Box::new(|l: &mut TransformerLayer| l.post_ffn_norm = Some(rms())),
                "post-attention or post-FFN",
            ),
            (
                Box::new(|l: &mut TransformerLayer| {
                    l.plie_post_norm = Some(RMSNorm::new(vec1(H), 1e-5).unwrap())
                }),
                "PLIE",
            ),
            (
                Box::new(|l: &mut TransformerLayer| {
                    if let FfnLayer::Dense(f) = &mut l.ffn_layer {
                        f.use_gelu = true;
                    }
                }),
                "GELU",
            ),
            (
                Box::new(|l: &mut TransformerLayer| {
                    if let FfnLayer::Dense(f) = &mut l.ffn_layer {
                        f.w_gate = Linear::new(mat(H, H), Some(vec1(H))).unwrap();
                    }
                }),
                "biases",
            ),
        ];

        for (mutate, expect) in cases {
            let mut layer = dense_layer();
            mutate(&mut layer);
            let err = check_layer_is_sendable(&layer)
                .expect_err(&format!("a layer with {expect} must be refused"));
            let msg = err.to_string();
            assert!(
                msg.contains(expect),
                "the refusal must name what it cannot carry; wanted {expect:?}, got: {msg}"
            );
        }
    }
}
