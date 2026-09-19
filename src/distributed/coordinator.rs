//! Coordinator for distributed inference
//!
//! The coordinator loads the GGUF model, partitions layers across shards,
//! streams weight tensors to each shard, and builds the `DistributedModel`
//! for inference.

use std::ops::Range;

use crate::model::layers::{Attention, Linear, NormLayer};
use crate::model::{
    Architecture, LlamaModel, Model, ModelError, ModelLoader, ModelPlan, RopeType,
    build_llama_model,
};

use super::config::ClusterConfig;
use super::model::{CoordinatorHead, DistributedModel};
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
        let model = build_llama_model(&loader)?;
        let mut model_config = model.config().clone();

        let num_layers = model_config.num_layers;
        let architecture = model.architecture();

        let plan = loader.plan();
        let (assignments, model_config_settled, _) = self.plan_assignments(&plan)?;
        model_config = model_config_settled;
        // Connect to all shards and configure them
        let mut shard_connections = Vec::new();

        for (i, shard_spec) in self.config.shards.iter().enumerate() {
            let range = &assignments[i];
            let mut client = self
                .connect_and_configure(shard_spec, range, &model_config, num_layers, architecture)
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
        let pipeline = PipelineExecutor::with_wire_dtype(
            shard_connections,
            self.config.request_timeout(),
            self.config.max_forward_timeout(),
            self.config.wire_dtype()?,
        )?
        .with_selection_bytes_per_row(self.config.dsa_top_k as usize * std::mem::size_of::<u32>());

        // Coordinator-local components from the loader itself, so a LayerNorm
        // final norm keeps its bias and mean-centering instead of being
        // flattened to an RMSNorm via `.weight()`.
        let distributed_model = self.build_model(loader, model_config, pipeline, architecture)?;

        tracing::info!("Distributed cluster setup complete");
        Ok(distributed_model)
    }

    /// Build the coordinator's `DistributedModel` with the head its
    /// architecture needs.
    ///
    /// Every architecture but `qwen4exp` keeps the historical
    /// `token_embd -> output_norm -> output` head. `qwen4exp` has no
    /// `output_norm`; its final norm is the `hc_head` hyper-connection mixer,
    /// which reads the widened residual its shard returns, so the coordinator
    /// builds a `Qwen4ExpHead` instead.
    fn build_model(
        &self,
        loader: ModelLoader,
        model_config: crate::model::ModelConfig,
        pipeline: PipelineExecutor,
        architecture: Architecture,
    ) -> DistributedResult<DistributedModel> {
        if architecture == Architecture::Qwen4Exp {
            let head = crate::model::qwen4exp::build_qwen4exp_head(&loader, &model_config)?;
            let token_embedding = head.token_embedding.clone();
            return Ok(DistributedModel::with_head(
                token_embedding,
                CoordinatorHead::Qwen4Exp {
                    head: Box::new(head),
                },
                pipeline,
                model_config,
                architecture,
            ));
        }
        let head = loader.build_head_and_tail()?;
        Ok(DistributedModel::new(
            head.token_embedding,
            head.norm,
            head.output,
            pipeline,
            model_config,
            architecture,
        ))
    }

    /// Validate the cluster, partition the model, and settle the config the
    /// coordinator will keep. Shared by both setup paths so they cannot
    /// drift -- they had already drifted in their error text.
    fn plan_assignments(
        &self,
        plan: &ModelPlan,
    ) -> DistributedResult<(Vec<Range<usize>>, crate::model::ModelConfig, usize)> {
        self.config.validate()?;
        if self.config.auto_shard {
            return Err(DistributedError::Config(
                "auto_shard = true is not honoured by this coordinator (layers are assigned \
                 by bytes, or by explicit ranges); remove it rather than rely on it"
                    .into(),
            ));
        }
        if self.config.parallelism != super::ParallelismMode::default() {
            return Err(DistributedError::Config(format!(
                "parallelism = {:?} is not honoured by this coordinator; only pipeline \
                 parallelism is implemented",
                self.config.parallelism
            )));
        }
        refuse_unsupported_for_local_load(plan)?;

        let num_layers = plan.config.num_layers;
        let native = plan.config.max_seq_len;
        // A configured length only ever shrinks the context: the shards size
        // their caches to it, and a value past the checkpoint's own maximum
        // would have every shard allocate for positions the model cannot
        // attend to.
        let max_seq = match self.config.max_seq_len {
            0 => native,
            n if n < native => n,
            n => {
                tracing::warn!("max_seq_len {n} exceeds the model's {native}; using {native}");
                native
            }
        };
        let mut model_config = plan.config.clone();
        model_config.max_seq_len = max_seq;

        let any_pinned = self.config.shards.iter().any(|s| s.layer_range().is_some());
        let assignments = if any_pinned {
            self.config.compute_layer_assignments(num_layers)?
        } else {
            plan.partition(self.config.shards.len())
        };
        if assignments.len() != self.config.shards.len() {
            return Err(DistributedError::Config(format!(
                "{} shards configured but the model partitions into {} stages; it has \
                 only {num_layers} layers",
                self.config.shards.len(),
                assignments.len()
            )));
        }
        Ok((assignments, model_config, max_seq))
    }

    /// Set up a cluster whose shards load their own layers from disk.
    ///
    /// This is the path for models that do not fit on the coordinator. It
    /// never builds the full model: the partition comes from `plan_only` (a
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
        let coordinator_path = &self.config.model_path;
        let loader = ModelLoader::load(coordinator_path)?;
        let plan = loader.plan();
        let (assignments, model_config, _max_seq) = self.plan_assignments(&plan)?;
        let num_layers = plan.config.num_layers;
        let architecture = plan.architecture;

        tracing::info!(
            "Setting up {} shards (local load, {} bytes of layers)",
            self.config.shards.len(),
            plan.total_bytes()
        );
        for (i, range) in assignments.iter().enumerate() {
            let bytes: u64 = plan.layers[range.clone()].iter().map(|l| l.bytes).sum();
            tracing::info!(
                "{} -> layers {}..{} ({bytes} bytes)",
                self.config.shards[i].name,
                range.start,
                range.end
            );
        }

        // Bring every shard up CONCURRENTLY. Each load is minutes of I/O on a
        // different machine; done one after another, setup time is the
        // per-node load time times the shard count.
        let request = self.load_request(&plan)?;
        let futures =
            self.config
                .shards
                .iter()
                .zip(assignments.iter())
                .map(|(shard_spec, range)| {
                    let request = request.clone();
                    let model_config = model_config.clone();
                    async move {
                        let client = self
                            .connect_and_configure(
                                shard_spec,
                                range,
                                &model_config,
                                num_layers,
                                architecture,
                            )
                            .await?;
                        tracing::info!(
                            "loading {}..{} on '{}'",
                            range.start,
                            range.end,
                            shard_spec.name
                        );
                        let mut req = tonic::Request::new(request);
                        if let Some(t) = self.config.load_timeout() {
                            req.set_timeout(t);
                        }
                        let response = self
                            .connect_for_load(shard_spec)
                            .await?
                            .load_local(req)
                            .await
                            .map_err(|e| {
                                DistributedError::Shard(format!(
                                    "shard '{}' failed to load locally: {}",
                                    shard_spec.name,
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
                        Ok(ShardConnection {
                            client,
                            name: shard_spec.name.clone(),
                            layer_start: range.start,
                            layer_end: range.end,
                        })
                    }
                });
        let shard_connections = futures::future::try_join_all(futures).await?;

        let pipeline = PipelineExecutor::with_wire_dtype(
            shard_connections,
            self.config.request_timeout(),
            self.config.max_forward_timeout(),
            self.config.wire_dtype()?,
        )?
        .with_selection_bytes_per_row(self.config.dsa_top_k as usize * std::mem::size_of::<u32>());

        self.build_model(loader, model_config, pipeline, architecture)
    }

    /// The `LoadLocal` request every shard receives.
    fn load_request(&self, plan: &ModelPlan) -> DistributedResult<LoadLocalRequest> {
        use crate::model::streaming::{CacheMode, PrefetchMode, RequantMode};
        let st = self.config.streaming_config.clone();
        let cache = match st.as_ref().map(|c| c.cache) {
            Some(CacheMode::ViewOnly) => "view",
            _ => "lru",
        };
        let requant = match st.as_ref().and_then(|c| c.requant) {
            Some(RequantMode::Q8_0) => "q8_0",
            None => "",
        };
        let prefetch = match st.as_ref().map(|c| c.prefetch) {
            Some(PrefetchMode::Deferred) => "deferred",
            Some(PrefetchMode::Lookahead) => "lookahead",
            _ => "off",
        };
        // The shards' checkpoint path: the TOML's `model_path` if given, else
        // the coordinator's own (same path on every node).
        let shard_path = if self.config.model_path.is_empty() {
            return Err(DistributedError::Config(
                "local load requires a non-empty model_path".into(),
            ));
        } else {
            self.config.model_path.clone()
        };
        Ok(LoadLocalRequest {
            model_path: shard_path,
            streaming: self.config.streaming,
            streaming_budget_bytes: self.config.streaming_budget_bytes,
            dsa_enabled: self.config.dsa_enabled,
            dsa_top_k: self.config.dsa_top_k,
            streaming_io_threads: st.as_ref().map(|c| c.io_threads as u32).unwrap_or(0),
            streaming_cache: cache.into(),
            streaming_requant: requant.into(),
            streaming_prefetch: prefetch.into(),
            streaming_pin_budget: st.as_ref().and_then(|c| c.pin_budget).unwrap_or(0),
            streaming_repin: st.as_ref().map(|c| c.repin as u32).unwrap_or(0),
            streaming_vram_budget: st.as_ref().and_then(|c| c.vram_budget).unwrap_or(0),
            expected_architecture: plan.architecture.as_str().to_string(),
            // `as_str()` is the GGUF key namespace, not an identity: V4.1
            // shares V4's `"deepseek4"`. The discriminator bit carries the
            // `Architecture` VALUE across so the shard can tell a V4 plan
            // from a V4.1 plan (R1).
            expected_is_v41: plan.architecture == Architecture::DeepSeekV41,
            expected_vocab_size: plan.config.vocab_size as u32,
        })
    }

    /// A second channel to `shard_spec` without the channel-wide request
    /// timeout, for `LoadLocal`; the load's own bound (`load_timeout_secs`)
    /// is set per request.
    ///
    /// The main channel carries `request_timeout` (default 30 s), which is
    /// right for a forward pass and fatal for a load: a 26-layer MoE range is
    /// minutes of I/O, so on that channel every real-size local load would be
    /// cancelled client-side at 30 s -- while the shard's detached blocking
    /// task kept reading the range into memory, and a retry doubled the
    /// node's peak. Fixtures load in milliseconds, which is why no test saw
    /// it.
    async fn connect_for_load(
        &self,
        shard_spec: &super::config::ShardSpec,
    ) -> DistributedResult<ShardServiceClient<tonic::transport::Channel>> {
        let endpoint =
            tonic::transport::Channel::from_shared(format!("http://{}", shard_spec.address))
                .map_err(|e| {
                    DistributedError::Config(format!(
                        "invalid shard address '{}': {}",
                        shard_spec.address, e
                    ))
                })?
                .connect_timeout(self.config.connect_timeout());
        let channel = endpoint.connect().await.map_err(|e| {
            DistributedError::Shard(format!(
                "failed to connect to shard '{}' at {} for loading: {}",
                shard_spec.name, shard_spec.address, e
            ))
        })?;
        Ok(ShardServiceClient::new(channel))
    }

    async fn connect_and_configure(
        &self,
        shard_spec: &super::config::ShardSpec,
        range: &Range<usize>,
        model_config: &crate::model::ModelConfig,
        num_layers: usize,
        architecture: Architecture,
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
                .connect_timeout(self.config.connect_timeout());
        // No channel-level request timeout: forwards are bounded per call,
        // scaled by the rows they carry (see `PipelineExecutor::forward`), and
        // every other RPC on this channel sets its own bound below.

        let channel = endpoint.connect().await.map_err(|e| {
            DistributedError::Shard(format!(
                "failed to connect to shard '{}' at {}: {}",
                shard_spec.name, shard_spec.address, e
            ))
        })?;

        let mut client = ShardServiceClient::new(channel)
            .max_decoding_message_size(super::MAX_MESSAGE_BYTES)
            .max_encoding_message_size(super::MAX_MESSAGE_BYTES);

        // Health check. A shard that accepts the connection and never
        // answers must fail setup, not hang it.
        let mut health_req = tonic::Request::new(HealthRequest {});
        health_req.set_timeout(self.config.request_timeout());
        let health =
            client
                .health(health_req)
                .await
                .map_err(|e| DistributedError::HealthCheckFailed {
                    name: shard_spec.name.clone(),
                    reason: e.to_string(),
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

        let mut configure = tonic::Request::new(ConfigureRequest {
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
            max_sequences: self.config.max_sequences as u32,
            protocol_version: super::PROTOCOL_VERSION,
            wire_dtype: self.config.wire_dtype()?.to_u32(),
            kv_cache_type: self.config.kv_cache_type()?.to_wire().0,
            kv_cache_bits: self.config.kv_cache_type()?.to_wire().1,
            architecture_code: super::arch_code::of(architecture),
        });
        configure.set_timeout(self.config.request_timeout());
        let configured = client
            .configure(configure)
            .await
            .map_err(|e| {
                DistributedError::Shard(format!(
                    "failed to configure shard '{}': {}",
                    shard_spec.name, e
                ))
            })?
            .into_inner();
        // A shard older than the version field answers 0. It would accept
        // every request and quietly run protocol 1 -- one shared KV cache,
        // no per-row selections -- which is wrong output, not an error.
        if configured.protocol_version != super::PROTOCOL_VERSION {
            return Err(DistributedError::Shard(format!(
                "shard '{}' speaks distributed protocol {} but this coordinator speaks {}; \
                 upgrade the shard binary (mixed versions would produce wrong output)",
                shard_spec.name,
                configured.protocol_version,
                super::PROTOCOL_VERSION
            )));
        }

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

        // Bounded like a local load: a wedged shard must fail setup.
        let mut stream = tonic::Request::new(stream);
        if let Some(t) = self.config.load_timeout() {
            stream.set_timeout(t);
        }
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

/// Refuse, from the plan alone, a model whose forward is not "embed -> layers
/// -> norm -> output" with dense or MLA layers.
///
/// The local-load path builds whatever layers the checkpoint has, and the
/// shard refuses layer KINDS it cannot run -- but some differences live above
/// the layers, where only the coordinator could notice: Gemma scales the
/// embedding by sqrt(hidden) and softcaps the final logits, `DistributedModel`
/// does neither; Hunyuan's cross-layer attention shares KV slots between
/// layers, the shard allocates one per layer; per-layer attention configs
/// change head geometry, the shard's `Configure` carries one. Each of those
/// loads clean and computes a different model. Refusing here costs one
/// header walk; discovering it costs a multi-minute load and wrong tokens.
fn refuse_unsupported_for_local_load(plan: &ModelPlan) -> DistributedResult<()> {
    let refuse = |what: &str| {
        Err(DistributedError::Config(format!(
            "distributed inference cannot run this model: {what}. The pipeline \
             implements plain dense and MLA layers between an unscaled embedding \
             and an uncapped output; anything else would load and compute a \
             different model."
        )))
    };
    let c = &plan.config;
    if plan.architecture.is_encoder_only() {
        return refuse("it is an encoder-only architecture");
    }
    if plan.architecture.is_gemma() {
        return refuse("Gemma scales embeddings by sqrt(hidden) and softcaps logits");
    }
    if c.final_logit_softcap > 0.0 {
        return refuse("it softcaps final logits");
    }
    if c.attention_layer_configs.is_some() {
        return refuse("it has per-layer attention configurations");
    }
    if c.kv_source_layer
        .as_ref()
        .is_some_and(|v| v.iter().enumerate().any(|(i, src)| *src != i))
    {
        return refuse("layers share KV caches (cross-layer attention)");
    }
    // `qwen4exp` is the one architecture whose layers are NOT reached through
    // the generic builder: it has its own layer type, its own range forward,
    // and its own head (`HcBlock`, not `output_norm`). Its coordinator path
    // is handled by kind, so it is deliberately not refused here.
    Ok(())
}

/// Refuse a locally built layer the shard's forward cannot run faithfully.
///
/// Narrower than `check_layer_is_sendable` on purpose. That guard is about
/// the WIRE: it refuses anything `send_layers` would drop, MoE included. A
/// locally loaded layer arrives whole -- experts, biases, norms, per-layer
/// RoPE, output scale are all on the struct and `TransformerLayer::forward`
/// applies them itself. What the shard's forward does NOT supply is
/// recurrent state (DeltaNet/Mamba), the PLIE per-layer input (passed as
/// `None`), and cross-layer KV sharing (`skip_kv` hardcoded false); and the
/// cache `Configure` allocated assumes `key_length == head_dim`. Those are
/// the refusals here.
pub(crate) fn check_layer_runs_locally(
    layer: &crate::model::layers::TransformerLayer,
) -> DistributedResult<()> {
    let idx = layer.layer_idx;
    let refuse = |what: &str| -> DistributedError {
        DistributedError::Model(ModelError::ConfigError(format!(
            "layer {idx}: the distributed shard cannot run {what}; it would load and \
             compute a different model than the one requested"
        )))
    };
    let (attn, _) = layer.kind_name();
    if attn != "full-attention" {
        return Err(refuse(&format!(
            "a {attn} layer (no recurrent state on the shard)"
        )));
    }
    if layer.plie_inp_gate.is_some() || layer.plie_proj.is_some() || layer.plie_post_norm.is_some()
    {
        return Err(refuse(
            "Gemma PLIE per-layer projections (no per-layer input on the shard)",
        ));
    }
    if let Some(a) = layer.attention()
        && (a.key_length != a.head_dim || a.value_length != a.head_dim)
    {
        return Err(refuse(
            "attention whose key/value length differs from head_dim (the shard's KV \
             cache is sized by head_dim)",
        ));
    }
    Ok(())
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
pub(crate) fn check_layer_is_sendable(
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
    // Loaded independently of PLIE; the wire never carries it and the shard
    // rebuilds with `None`, so every FFN output would go unscaled.
    if layer.layer_output_scale.is_some() {
        return Err(refuse("a per-layer output scale"));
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

        // `num_heads`/`num_kv_heads`/`head_dim`/`use_neox_rope` are inputs to
        // the rebuild and so cannot differ; they are deliberately absent.
        let mismatched: Vec<&str> = [
            ("key_length", a.key_length != rebuilt.key_length),
            ("value_length", a.value_length != rebuilt.value_length),
            ("rope_dims", a.rope_dims != rebuilt.rope_dims),
            ("rope_freq_dim", a.rope_freq_dim != rebuilt.rope_freq_dim),
            ("scale", a.scale != rebuilt.scale),
            ("has_attention_gate", a.has_attention_gate),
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
    use crate::model::layers::RMSNorm;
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

    /// A locally built MoE layer is fine: the experts are on the struct and
    /// `TransformerLayer::forward` runs them. Only what the shard's forward
    /// cannot supply is refused.
    #[test]
    fn the_local_run_guard_accepts_moe_but_refuses_recurrent_and_odd_kv() {
        let mut moe = dense_layer();
        moe.ffn_layer = FfnLayer::Identity; // stand-in for a non-dense FFN kind
        check_layer_runs_locally(&moe).expect("a non-dense FFN kind runs locally");

        let mut odd_kv = dense_layer();
        if let AttentionLayer::FullAttention(a) = &mut odd_kv.attn_layer {
            a.key_length = H * 2;
        }
        let err = check_layer_runs_locally(&odd_kv).expect_err("key_length != head_dim");
        assert!(err.to_string().contains("head_dim"), "{err}");

        let mut plie = dense_layer();
        plie.plie_post_norm = Some(RMSNorm::new(vec1(H), 1e-5).unwrap());
        assert!(check_layer_runs_locally(&plie).is_err());
    }

    /// Plan-level refusals: differences that live ABOVE the layers, where only
    /// the coordinator could notice them.
    #[test]
    fn the_plan_guard_refuses_softcap_and_shared_kv() {
        use crate::model::{Architecture, ModelConfig, ModelPlan};
        let plan = |mutate: &dyn Fn(&mut ModelConfig)| {
            let mut c = ModelConfig {
                num_layers: 2,
                ..Default::default()
            };
            mutate(&mut c);
            ModelPlan {
                architecture: Architecture::Llama,
                config: c,
                layers: Vec::new(),
                shared_bytes: 0,
                shared_tensors: 0,
            }
        };
        refuse_unsupported_for_local_load(&plan(&|_| {})).expect("a plain llama plan is fine");
        let err = refuse_unsupported_for_local_load(&plan(&|c| c.final_logit_softcap = 30.0))
            .expect_err("softcap must be refused");
        assert!(err.to_string().contains("softcap"), "{err}");
        let err =
            refuse_unsupported_for_local_load(&plan(&|c| c.kv_source_layer = Some(vec![0, 0])))
                .expect_err("shared KV must be refused");
        assert!(err.to_string().contains("share"), "{err}");
    }

    /// `load_request` ships the planned `Architecture` VALUE's V41 bit, not
    /// just the shared `"deepseek4"` namespace string, so the shard's value
    /// comparison can tell a V4 plan from a V41 plan (H4b/R1). The string
    /// itself is untouched: both families still send `"deepseek4"`.
    #[test]
    fn load_request_carries_the_v41_discriminator_bit() {
        use crate::model::{Architecture, ModelConfig, ModelPlan};

        let request_for = |arch: Architecture| {
            let coord = Coordinator::new(crate::distributed::config::ClusterConfig {
                model_path: "x.gguf".into(),
                ..Default::default()
            });
            coord
                .load_request(&ModelPlan {
                    architecture: arch,
                    config: ModelConfig {
                        num_layers: 2,
                        ..Default::default()
                    },
                    layers: Vec::new(),
                    shared_bytes: 0,
                    shared_tensors: 0,
                })
                .expect("a model_path is set")
        };

        let v4 = request_for(Architecture::DeepSeekV4);
        assert_eq!(v4.expected_architecture, "deepseek4");
        assert!(
            !v4.expected_is_v41,
            "a V4 plan must clear the discriminator bit"
        );
        let v41 = request_for(Architecture::DeepSeekV41);
        assert_eq!(
            v41.expected_architecture, "deepseek4",
            "the namespace string is shared by design; the bit disambiguates"
        );
        assert!(
            v41.expected_is_v41,
            "a V41 plan must set the discriminator bit"
        );
        let llama = request_for(Architecture::Llama);
        assert_eq!(llama.expected_architecture, "llama");
        assert!(!llama.expected_is_v41);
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
                Box::new(|l: &mut TransformerLayer| l.layer_output_scale = Some(0.5)),
                "output scale",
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
