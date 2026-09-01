//! SafeTensors model loader implementing the [`ModelSource`] trait.
//!
//! Loads HuggingFace SafeTensors model directories (config.json + *.safetensors)
//! and provides tensor data to the shared [`build_llama_model`] pipeline.
//!
//! Key differences from GGUF loading:
//!
//! - **Shape transposition**: SafeTensors stores 2D weight matrices as
//!   `[out_features, in_features]` (PyTorch convention). The internal GGML
//!   convention is `[in_features, out_features]`. The raw bytes are identical;
//!   only the shape metadata is swapped.
//!
//! - **Gemma norm weight offset**: HuggingFace Gemma models apply
//!   `(1 + weight) * rms_norm(x)` in RMSNorm, storing the raw weight.
//!   The GGUF converter pre-adds +1, so GGUF weights are final-form.
//!   For SafeTensors, we add +1 to norm weights at load time so the
//!   shared `RMSNorm::forward()` (which expects final-form weights) works
//!   correctly.

use std::path::Path;
use std::sync::Arc;

use crate::model::hf_config::HfConfig;
use crate::model::streaming::{ExpertProj, ExpertStore, StreamingConfig, TensorSpec, WeightSource};
use crate::model::{Architecture, ModelConfig, ModelError, ModelResult, ModelSource};
use crate::tensor::Tensor;

use super::fp8;
use super::reader::{SafeTensorsDtype, bf16_to_f32, f16_to_f32};
use super::{ShardedSafeTensors, TensorNameMapper};

/// Loads a HuggingFace SafeTensors model directory and implements [`ModelSource`].
///
/// Expected directory layout:
/// ```text
/// model_dir/
///   config.json
///   model.safetensors            (single-file)
///   model.safetensors.index.json (sharded, optional)
///   model-00001-of-00004.safetensors ...
///   tokenizer.json               (used by Engine, not by this loader)
/// ```
pub struct SafeTensorsLoader {
    files: Arc<ShardedSafeTensors>,
    name_mapper: TensorNameMapper,
    config: ModelConfig,
    architecture: Architecture,
    /// Expert-weight streaming configuration (disabled by default).
    streaming: StreamingConfig,
    /// Expert store constructed by `set_streaming`, if streaming is enabled.
    expert_store: Option<Arc<ExpertStore>>,
    /// `[block_rows, block_cols]` for block-scaled F8_E4M3 weights, from
    /// `config.json`'s `quantization_config.weight_block_size` (defaulting
    /// to `[128, 128]`). Threaded rather than hardcoded so a fixture can
    /// exercise real multi-block indexing and partial tail tiles at
    /// fixture scale.
    fp8_block: [usize; 2],
}

impl SafeTensorsLoader {
    /// Open a SafeTensors model directory and parse its configuration.
    ///
    /// `path` can be either a directory or any file inside the model directory.
    pub fn load(path: &Path) -> ModelResult<Self> {
        // 1. Determine model directory
        let dir = if path.is_dir() {
            path.to_path_buf()
        } else {
            path.parent().unwrap_or(Path::new(".")).to_path_buf()
        };

        // 2. Open SafeTensors files (handles both single and sharded)
        let files = ShardedSafeTensors::open(&dir)
            .map_err(|e| ModelError::ConfigError(format!("SafeTensors: {e}")))?;

        // 3. Load and parse config.json
        let config_path = dir.join("config.json");
        let config_str = std::fs::read_to_string(&config_path).map_err(|e| {
            ModelError::ConfigError(format!("Failed to read {}: {e}", config_path.display()))
        })?;
        let hf_config = HfConfig::from_json(&config_str)?;

        // 3b. Refuse an unsupported quantization scheme up front. Without
        // this, a legitimate GLM-4.5-FP8 / GLM-4.6-FP8 checkpoint
        // (llm-compressor / compressed-tensors, channel-wise `weight_scale`
        // companions of shape [out, 1]) fails as a confusing per-tensor
        // scale-grid shape mismatch tens of gigabytes into the load. The
        // per-tensor `{name}_scale` probe in `fp8::load_fp8_tensor` stays
        // as the backstop for a config that lies about itself.
        // Gate on the PAYLOAD, not on config.json alone. Keying off
        // `quantization_config` by itself rejected checkpoints that are
        // entirely loadable: a BF16 export whose config carries a
        // sparsity-only or KV-cache-only compressed-tensors block, or a
        // vestigial torchao/bnb block, has no FP8 tensor in it and nothing
        // to refuse. Conversely an absent `quant_method` alongside real FP8
        // tensors is not a pass -- it is an unidentified scheme, and
        // guessing block-scaled is how AutoFP8 got misdiagnosed as GLM
        // compressed-tensors.
        let has_fp8_payload = files.contains_dtype(SafeTensorsDtype::F8E4M3);
        let fp8_block = match hf_config.quantization_config.as_ref() {
            Some(quant) if has_fp8_payload => {
                match quant.quant_method.as_deref() {
                    Some("fp8") => {}
                    Some(method) => {
                        return Err(ModelError::ConfigError(format!(
                            "config.json declares quantization_config.quant_method=\"{method}\", \
                             which is not supported; only DeepSeek-style block-scaled FP8 \
                             (quant_method \"fp8\", fmt \"e4m3\", `*.weight_scale_inv` \
                             companions) is implemented"
                        )));
                    }
                    None => {
                        return Err(ModelError::ConfigError(
                            "checkpoint stores F8_E4M3 tensors but config.json's \
                             quantization_config declares no quant_method, so the FP8 \
                             scheme cannot be identified; only DeepSeek-style \
                             block-scaled FP8 (quant_method \"fp8\", fmt \"e4m3\", \
                             `*.weight_scale_inv` companions) is implemented"
                                .to_string(),
                        ));
                    }
                }
                if let Some(fmt) = quant.fmt.as_deref()
                    && fmt != "e4m3"
                {
                    return Err(ModelError::ConfigError(format!(
                        "quantization_config.fmt=\"{fmt}\" is not supported (expected \"e4m3\")"
                    )));
                }
                // An absent weight_block_size means the checkpoint is not
                // block-scaled at all -- per-tensor AutoFP8 is the common
                // case -- so defaulting to [128, 128] here sent it down the
                // block-scale path to die later blaming GLM's
                // compressed-tensors, a different vendor entirely. Name the
                // scheme its own config describes.
                if quant.weight_block_size.is_none() {
                    let scheme = quant.activation_scheme.as_deref().unwrap_or("unspecified");
                    return Err(ModelError::ConfigError(format!(
                        "config.json declares FP8 with no weight_block_size, i.e. \
                         per-tensor (AutoFP8-style, activation_scheme=\"{scheme}\") \
                         scaling; only block-scaled FP8 with `*.weight_scale_inv` \
                         companions is implemented"
                    )));
                }
                quant.weight_block()?
            }
            // No FP8 tensors: whatever the config says about quantization
            // describes something this loader never touches.
            _ => fp8::FP8_DEFAULT_BLOCK,
        };

        // 4. Detect architecture from model_type
        let architecture = hf_config.architecture();
        let architecture = if matches!(architecture, Architecture::Unknown) {
            // Fallback: try from_gguf_str for broader coverage
            let model_type = hf_config.model_type.as_deref().unwrap_or("llama");
            Architecture::from_gguf_str(model_type)
        } else {
            architecture
        };

        // 5. Build ModelConfig from HF config
        let config = hf_config.to_model_config()?;

        // 6. Build bidirectional name mapper from actual tensor names
        let tensor_names = files.tensor_names();
        let name_mapper = TensorNameMapper::from_tensor_names(&tensor_names, architecture);

        tracing::info!(
            "SafeTensors model: {} tensors, {} mapped, arch={:?}",
            files.num_tensors(),
            name_mapper.len(),
            architecture,
        );

        Ok(Self {
            files: Arc::new(files),
            name_mapper,
            config,
            architecture,
            streaming: StreamingConfig::default(),
            expert_store: None,
            fp8_block,
        })
    }

    /// Internal (GGUF-style) names of every tensor this checkpoint holds,
    /// in a stable order.
    ///
    /// The converter enumerates these rather than the HuggingFace names
    /// because `load_tensor` is keyed on the internal name and already
    /// applies the FP8 -> BF16 dequantization; a tensor the mapper cannot
    /// place has no GGUF name to be written under and is skipped by the
    /// caller with a warning rather than silently dropped here.
    pub fn internal_tensor_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self
            .files
            .tensor_names()
            .iter()
            .filter_map(|hf| self.name_mapper.to_internal(hf))
            .map(|s| s.to_string())
            .collect();
        names.sort();
        names.dedup();
        names
    }

    /// HuggingFace names with no internal mapping, so the caller can report
    /// what it is not converting instead of silently producing a smaller
    /// model.
    pub fn unmapped_tensor_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self
            .files
            .tensor_names()
            .into_iter()
            .filter(|hf| self.name_mapper.to_internal(hf).is_none())
            .collect();
        names.sort();
        names
    }

    /// Enable expert-weight streaming for this load. Mirrors
    /// `ModelLoader::set_streaming`: when `config.enabled`, constructs an
    /// `Arc<ExpertStore>` over the already-retained `Arc<ShardedSafeTensors>`
    /// (no re-open, no extra mmap). Must be called before `build_model`.
    /// Returns `Err` when streaming was requested for an FP8 checkpoint
    /// whose eager fallback would not fit in RAM -- see the guard below.
    pub fn set_streaming(&mut self, mut config: StreamingConfig) -> ModelResult<()> {
        // Streaming addresses a tensor as (shard, offset, len), which can
        // slice an E4M3 element stream but cannot locate its
        // `*.weight_scale_inv` companion, so `to_dtype()` returns None for
        // FP8 and no `TensorSpec` is ever produced. Leaving `enabled` set
        // would send `register_streamed_layer` looking for specs that
        // cannot exist and abort the load with "no fused or per-expert
        // spec for layer 0 expert 0 (gate)" -- the exact opposite of what
        // this warning promises. Turn streaming off so the eager
        // per-expert dequant in `load_batched_expert_tensor` runs instead.
        //
        // The probe is checkpoint-wide, so a checkpoint whose attention
        // projections are FP8 but whose experts are not loses streaming it
        // could technically have kept. That is the safe direction to err
        // in (a slower load, never a wrong one), and no such checkpoint is
        // known -- FP8 exports quantize the expert projections too.
        if config.enabled && self.files.contains_dtype(SafeTensorsDtype::F8E4M3) {
            // The fallback discards the user's memory budget: streaming
            // exists so a checkpoint larger than RAM can run, and the eager
            // path materialises every expert as BF16 with no cap. Estimate
            // it and refuse up front rather than being OOM-killed tens of
            // gigabytes in, which is what happens on a real FP8 checkpoint
            // (DeepSeek-V3-FP8 is ~671 GB on disk and ~1.3 TB as BF16).
            // FP8 is one byte per element; BF16 is two.
            let resident = self
                .files
                .bytes_with_dtype(SafeTensorsDtype::F8E4M3)
                .saturating_mul(2);
            let available = crate::model::streaming::available_ram_bytes();
            if resident > available {
                return Err(ModelError::ConfigError(format!(
                    "checkpoint stores F8_E4M3 tensors, and expert-weight streaming \
                     cannot address their block-scale companions, so it would fall \
                     back to eager BF16 dequantization needing about {:.1} GiB \
                     resident — more than the {:.1} GiB available. Streaming was \
                     requested precisely to avoid this, so failing here rather than \
                     silently ignoring --streaming-budget and being OOM-killed \
                     mid-load. Use a GGUF quantization of this model for streaming.",
                    resident as f64 / (1024.0 * 1024.0 * 1024.0),
                    available as f64 / (1024.0 * 1024.0 * 1024.0),
                )));
            }
            // eprintln (not tracing): the CLI installs no subscriber, so a
            // tracing::warn! here reaches nobody -- and this is the only
            // notice that the user's --streaming request was dropped.
            // Same reasoning as engine.rs and main.rs.
            eprintln!(
                "warning: checkpoint contains F8_E4M3 tensors; expert-weight \
                 streaming is unavailable for FP8 (block-scale companions cannot \
                 be expressed by TensorSpec) — falling back to eager BF16 \
                 dequantization for the whole checkpoint (~{:.1} GiB resident). \
                 --streaming-budget does not apply to this path.",
                resident as f64 / (1024.0 * 1024.0 * 1024.0)
            );
            config.enabled = false;
        }
        if config.enabled {
            let source = Arc::new(WeightSource::SafeTensors(Arc::clone(&self.files)));
            self.expert_store = Some(Arc::new(ExpertStore::new(source, config.clone())));
        } else {
            self.expert_store = None;
        }
        self.streaming = config;
        Ok(())
    }

    /// Resolve the HuggingFace per-expert tensor name for `{layer}/{expert}/{proj}`,
    /// probing the same `model.`/`language_model.model.` prefixes as
    /// `load_batched_expert_tensor`. Shared by both so the eager fusion path
    /// and the lazy per-expert spec path can never drift.
    fn expert_tensor_name(
        &self,
        layer_idx: usize,
        expert_idx: usize,
        proj: &str,
    ) -> Option<String> {
        let name_for =
            |prefix: &str| format!("{prefix}layers.{layer_idx}.mlp.experts.{expert_idx}.{proj}");
        ["model.", "language_model.model."]
            .into_iter()
            .map(name_for)
            .find(|name| self.files.tensor_info(name).is_some())
    }

    /// Whether this architecture requires Gemma-style norm weight offset (+1).
    ///
    /// HuggingFace Gemma models store raw norm weights and apply `(1 + w)` in
    /// the forward pass. GGUF bakes the +1 into the stored weights, so GGUF
    /// loading is a no-op. For SafeTensors we must add +1 ourselves.
    fn needs_gemma_norm_offset(&self) -> bool {
        // Disabled: empirically, both GGUF (unsloth) and SafeTensors (Google)
        // store identical raw norm weights. The GGUF converter does NOT add +1
        // for Gemma 4, and the downstream RMSNorm uses w * rms_norm(x) directly.
        false
    }

    /// Check whether an internal tensor name refers to a norm weight that
    /// needs the Gemma +1 offset.
    fn is_norm_weight(name: &str) -> bool {
        name.ends_with("_norm.weight") || name == "output_norm.weight"
    }

    /// Apply +1 to every element of a norm weight tensor (Gemma only).
    fn apply_norm_offset(data: &mut [f32]) {
        for v in data.iter_mut() {
            *v += 1.0;
        }
    }
}

/// Single source of truth for the HF per-expert projection filename suffix
/// (`model.layers.L.mlp.experts.E.{gate,up,down}_proj.weight`), shared by
/// `parse_batched_expert_name` (fused GGUF-style name -> suffix) and
/// `try_per_expert_spec` (per-expert SafeTensors/HF layout), so the two
/// match arms can't drift out of sync.
fn expert_proj_hf_suffix(proj: ExpertProj) -> &'static str {
    match proj {
        ExpertProj::Gate => "gate_proj.weight",
        ExpertProj::Up => "up_proj.weight",
        ExpertProj::Down => "down_proj.weight",
    }
}

/// Parse `blk.{L}.ffn_{gate|up|down}_exps.weight` into the layer number and
/// the per-expert HF projection filename.
fn parse_batched_expert_name(internal_name: &str) -> Option<(usize, &'static str)> {
    let rest = internal_name.strip_prefix("blk.")?;
    let (layer_str, suffix) = rest.split_once('.')?;
    let layer_num: usize = layer_str.parse().ok()?;
    let proj = match suffix {
        "ffn_gate_exps.weight" => ExpertProj::Gate,
        "ffn_up_exps.weight" => ExpertProj::Up,
        "ffn_down_exps.weight" => ExpertProj::Down,
        _ => return None,
    };
    Some((layer_num, expert_proj_hf_suffix(proj)))
}

impl ModelSource for SafeTensorsLoader {
    fn config(&self) -> &ModelConfig {
        &self.config
    }

    fn config_mut(&mut self) -> &mut ModelConfig {
        &mut self.config
    }

    fn architecture(&self) -> Architecture {
        self.architecture
    }

    fn load_tensor(&self, name: &str) -> ModelResult<Tensor> {
        // Check if this is a batched MoE expert tensor (DeepSeek V2/V3)
        if self.is_batched_expert_tensor(name) {
            return self.load_batched_expert_tensor(name);
        }

        // Map internal name (e.g. "blk.0.attn_q.weight") to HF name
        let hf_name = self.name_mapper.to_hf(name).ok_or_else(|| {
            ModelError::MissingTensor(format!("{name} (no HuggingFace mapping found)"))
        })?;

        let info = self
            .files
            .tensor_info(hf_name)
            .ok_or_else(|| ModelError::MissingTensor(hf_name.to_string()))?;
        let data = self
            .files
            .tensor_data(hf_name)
            .ok_or_else(|| ModelError::MissingTensor(hf_name.to_string()))?;

        // Block-scaled FP8: dequantize to BF16 here, before anything
        // touches `info.shape`. The grid must be built from the STORED
        // PyTorch [out, in] header shape; the [in, out] swap below is
        // metadata-only and applying it to the scale grid would transpose
        // the grid and silently corrupt every weight. FP8 tensors are 2-D
        // projections in every checkpoint inspected (embeddings and all
        // layernorms stay BF16 even inside FP8 shards), so this
        // deliberately bypasses the Gemma norm offset — which is a no-op
        // anyway, see `needs_gemma_norm_offset`.
        if info.dtype == SafeTensorsDtype::F8E4M3 {
            let bf16 = fp8::load_fp8_tensor(&self.files, hf_name, info, data, self.fp8_block)
                .map_err(|e| ModelError::ConfigError(e.to_string()))?;
            let shape = vec![info.shape[1], info.shape[0]];
            let mut tensor = Tensor::new(bf16, shape, crate::tensor::DType::BF16)?;
            tensor.set_name(name);
            return Ok(tensor);
        }

        // Keep 2D half-precision weights native: every matmul consumer
        // (Linear, MoeExpert) routes non-F32 dtypes through the
        // half-capable vec_mat_q, and converting a bf16 checkpoint to F32
        // doubles resident memory (OOM on 30 GB+ models). 1-D tensors
        // (norms, biases) are consumed as raw f32 slices, so they still
        // convert below.
        if info.shape.len() == 2 {
            let native = match info.dtype {
                SafeTensorsDtype::BF16 => Some(crate::tensor::DType::BF16),
                SafeTensorsDtype::F16 => Some(crate::tensor::DType::F16),
                _ => None,
            };
            if let Some(dtype) = native {
                let shape = vec![info.shape[1], info.shape[0]];
                let mut tensor = Tensor::new(data.to_vec(), shape, dtype)?;
                tensor.set_name(name);
                return Ok(tensor);
            }
        }

        // Convert to F32
        let mut f32_data = match info.dtype {
            SafeTensorsDtype::F32 => {
                // Parse F32 values from raw bytes. We avoid bytemuck::cast_slice
                // because the data offset within the mmap may not be 4-byte aligned,
                // causing an alignment panic.
                data.as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect()
            }
            SafeTensorsDtype::BF16 => bf16_to_f32(data),
            SafeTensorsDtype::F16 => f16_to_f32(data),
            other => {
                return Err(ModelError::ConfigError(format!(
                    "Unsupported SafeTensors dtype {:?} for tensor {name}",
                    other
                )));
            }
        };

        // Gemma norm weight offset: add +1 to raw HF norm weights so the
        // shared RMSNorm forward pass (which expects GGUF-style final-form
        // weights) produces correct results.
        if self.needs_gemma_norm_offset() && Self::is_norm_weight(name) {
            Self::apply_norm_offset(&mut f32_data);
        }

        // Swap 2D shape from PyTorch [out, in] to GGML [in, out].
        // GGML uses column-major storage: W[i,j] at index i + j*k.
        // PyTorch uses row-major [out, in]: W[o,i] at index o*k + i.
        // These produce identical memory layouts, so only the shape metadata
        // needs to change — no data reordering required.
        let shape = if info.shape.len() == 2 {
            vec![info.shape[1], info.shape[0]]
        } else {
            info.shape.clone()
        };

        let mut tensor = Tensor::from_f32(&f32_data, shape)?;
        tensor.set_name(name);
        Ok(tensor)
    }

    fn try_load_tensor(&self, name: &str) -> ModelResult<Option<Tensor>> {
        match self.load_tensor(name) {
            Ok(t) => Ok(Some(t)),
            // Absence is the question this method asks.
            Err(ModelError::MissingTensor(_)) => Ok(None),
            // Present but undecodable -- a damaged `_scale_inv`, a foreign
            // FP8 scheme, a shape mismatch. Reporting None here would make
            // the caller build a different model in silence.
            Err(e) => Err(e),
        }
    }

    fn streaming_config(&self) -> &StreamingConfig {
        &self.streaming
    }

    fn expert_store(&self) -> Option<Arc<ExpertStore>> {
        self.expert_store.clone()
    }

    fn try_tensor_spec(&self, name: &str) -> Option<TensorSpec> {
        if self.is_batched_expert_tensor(name) {
            // Batched (fused) MoE tensors have no single HF counterpart in
            // SafeTensors layout — per-expert specs are resolved via
            // `try_per_expert_spec` instead.
            return None;
        }
        let hf_name = self.name_mapper.to_hf(name)?;
        self.files.tensor_spec(hf_name)
    }

    fn try_per_expert_spec(
        &self,
        layer_idx: usize,
        expert_idx: usize,
        proj: ExpertProj,
    ) -> Option<TensorSpec> {
        let proj_name = expert_proj_hf_suffix(proj);
        let hf_name = self.expert_tensor_name(layer_idx, expert_idx, proj_name)?;
        self.files.tensor_spec(&hf_name)
    }
}

impl SafeTensorsLoader {
    /// Check if this internal tensor name represents a batched MoE expert tensor.
    ///
    /// DeepSeek V2/V3 HF models store 64 separate expert tensors:
    ///   model.layers.{L}.mlp.experts.{E}.gate_proj.weight (for E=0..63)
    /// but the internal format batches them into a single 3D tensor:
    ///   blk.{L}.ffn_gate_exps.weight [hidden_size, intermediate_size, n_experts] (ne-order)
    fn is_batched_expert_tensor(&self, name: &str) -> bool {
        name.contains(".ffn_gate_exps.weight")
            || name.contains(".ffn_up_exps.weight")
            || name.contains(".ffn_down_exps.weight")
    }

    /// Load and batch all expert tensors for a given layer/projection.
    ///
    /// For `blk.L.ffn_gate_exps.weight`, collects:
    ///   model.layers.L.mlp.experts.0.gate_proj.weight
    ///   model.layers.L.mlp.experts.1.gate_proj.weight
    ///   ...
    ///   model.layers.L.mlp.experts.63.gate_proj.weight
    /// and stacks them into a 3D tensor [hidden, intermediate, n_experts]
    /// (ne-order — see `is_batched_expert_tensor`).
    fn load_batched_expert_tensor(&self, internal_name: &str) -> ModelResult<Tensor> {
        let (layer_num, hf_proj_name) =
            parse_batched_expert_name(internal_name).ok_or_else(|| {
                ModelError::MissingTensor(format!(
                    "Invalid batched expert tensor name: {internal_name}"
                ))
            })?;
        // Determine number of experts from config
        let n_experts = self.config.num_experts;
        if n_experts == 0 {
            return Err(ModelError::ConfigError(
                "Model has batched expert tensors but num_experts=0 in config".to_string(),
            ));
        }

        // Load first expert to get dimensions. Kimi-VL / Kimi-K2.5 wrap the
        // text backbone under a "language_model." prefix (probed by
        // `expert_tensor_name`, shared with the streaming spec path).
        let first_hf_name = self
            .expert_tensor_name(layer_num, 0, hf_proj_name)
            .ok_or_else(|| {
                ModelError::MissingTensor(format!(
                    "model.layers.{layer_num}.mlp.experts.0.{hf_proj_name}"
                ))
            })?;
        let first_info = self
            .files
            .tensor_info(&first_hf_name)
            .ok_or_else(|| ModelError::MissingTensor(first_hf_name.clone()))?;

        if first_info.shape.len() != 2 {
            return Err(ModelError::ConfigError(format!(
                "Expert tensor {} has shape {:?}, expected 2D",
                first_hf_name, first_info.shape
            )));
        }

        let out_dim = first_info.shape[0];
        let in_dim = first_info.shape[1];
        let expert_size = out_dim * in_dim;
        let first_dtype = first_info.dtype;

        // Raw bytes, expert-major; dtype preserved (see below). FP8
        // experts are dequantized per expert to BF16 (2 bytes/element), so
        // the capacity hint uses the OUTPUT element size.
        let out_element_size = if first_dtype == SafeTensorsDtype::F8E4M3 {
            2
        } else {
            first_dtype.element_size()
        };
        let mut batched_data: Vec<u8> =
            Vec::with_capacity(n_experts * expert_size * out_element_size);

        // Load and concatenate all experts
        for expert_idx in 0..n_experts {
            let hf_name = self
                .expert_tensor_name(layer_num, expert_idx, hf_proj_name)
                .ok_or_else(|| {
                    ModelError::MissingTensor(format!(
                        "model.layers.{layer_num}.mlp.experts.{expert_idx}.{hf_proj_name}"
                    ))
                })?;

            let info = self
                .files
                .tensor_info(&hf_name)
                .ok_or_else(|| ModelError::MissingTensor(hf_name.clone()))?;
            let data = self
                .files
                .tensor_data(&hf_name)
                .ok_or_else(|| ModelError::MissingTensor(hf_name.clone()))?;

            // Rank first: only expert 0's rank was checked above, and `||`
            // short-circuits on the left, so an expert of shape [out_dim]
            // reaches `info.shape[1]` and panics on file-controlled data
            // three lines before the ConfigError below could catch it.
            if info.shape.len() != 2 {
                return Err(ModelError::ConfigError(format!(
                    "Expert {} has shape {:?}, expected 2D",
                    hf_name, info.shape
                )));
            }
            // Validate shape consistency
            if info.shape[0] != out_dim || info.shape[1] != in_dim {
                return Err(ModelError::ConfigError(format!(
                    "Expert {} has shape {:?}, expected [{}, {}]",
                    hf_name, info.shape, out_dim, in_dim
                )));
            }

            // Dtype must be uniform across experts; bytes are appended
            // as-is so half-precision checkpoints stay half-precision.
            if info.dtype != first_dtype {
                return Err(ModelError::ConfigError(format!(
                    "Expert {} dtype {:?} differs from first expert {:?}",
                    hf_name, info.dtype, first_dtype
                )));
            }
            if first_dtype == SafeTensorsDtype::F8E4M3 {
                // Every FP8 expert carries its OWN independent scale grid,
                // so the fused buffer cannot be dequantized after the fact
                // with a single companion — it has to happen here, per
                // expert, before the bytes are appended.
                let dequantized =
                    fp8::load_fp8_tensor(&self.files, &hf_name, info, data, self.fp8_block)
                        .map_err(|e| ModelError::ConfigError(e.to_string()))?;
                batched_data.extend_from_slice(&dequantized);
            } else {
                batched_data.extend_from_slice(data);
            }
        }

        let dtype = match first_dtype {
            SafeTensorsDtype::F32 => crate::tensor::DType::F32,
            SafeTensorsDtype::BF16 => crate::tensor::DType::BF16,
            SafeTensorsDtype::F16 => crate::tensor::DType::F16,
            // Dequantized above, per expert.
            SafeTensorsDtype::F8E4M3 => crate::tensor::DType::BF16,
            other => {
                return Err(ModelError::ConfigError(format!(
                    "Unsupported expert dtype {other:?} for {internal_name}"
                )));
            }
        };

        // GGML ne-order convention: [in_dim, out_dim, n_experts] — the
        // expert axis is shape[2] (GGML's slowest-varying axis), matching
        // GGUF's own batched expert tensors so `extract_expert_tensor` (the
        // sole consumer) needs only one convention. Each PyTorch row-major
        // [out, in] block is byte-identical to GGML [in, out]; bytes stay
        // expert-major (unchanged) — only the shape *metadata* changes here.
        let shape = vec![in_dim, out_dim, n_experts];
        let mut tensor = Tensor::new(batched_data, shape, dtype)?;
        tensor.set_name(internal_name);
        Ok(tensor)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::TempDir;

    /// The old parser split on '.' and required exactly 3 parts, rejecting
    /// every real batched name (`blk.1.ffn_gate_exps.weight` has 4) — the
    /// first V2-Lite load on Spark died on this.
    #[test]
    fn test_parse_batched_expert_name() {
        assert_eq!(
            parse_batched_expert_name("blk.1.ffn_gate_exps.weight"),
            Some((1, "gate_proj.weight"))
        );
        assert_eq!(
            parse_batched_expert_name("blk.25.ffn_up_exps.weight"),
            Some((25, "up_proj.weight"))
        );
        assert_eq!(
            parse_batched_expert_name("blk.0.ffn_down_exps.weight"),
            Some((0, "down_proj.weight"))
        );
        assert_eq!(parse_batched_expert_name("blk.1.ffn_gate.weight"), None);
        assert_eq!(
            parse_batched_expert_name("blk.x.ffn_gate_exps.weight"),
            None
        );
        assert_eq!(parse_batched_expert_name("token_embd.weight"), None);
    }

    /// Create a minimal SafeTensors file with the given tensors.
    fn write_safetensors_file(path: &std::path::Path, tensors: &[(&str, Vec<usize>, &[f32])]) {
        let mut data_buf = Vec::new();
        let mut header = serde_json::Map::new();

        for &(name, ref shape, values) in tensors {
            let start = data_buf.len();
            for &v in values {
                data_buf.extend_from_slice(&v.to_le_bytes());
            }
            let end = data_buf.len();

            let shape_json: Vec<serde_json::Value> = shape
                .iter()
                .map(|&d| serde_json::Value::Number(serde_json::Number::from(d)))
                .collect();

            let mut obj = serde_json::Map::new();
            obj.insert("dtype".into(), "F32".into());
            obj.insert("shape".into(), serde_json::Value::Array(shape_json));
            obj.insert("data_offsets".into(), serde_json::json!([start, end]));
            header.insert(name.to_string(), serde_json::Value::Object(obj));
        }

        let header_str = serde_json::to_string(&serde_json::Value::Object(header)).unwrap();
        let header_bytes = header_str.as_bytes();

        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(&(header_bytes.len() as u64).to_le_bytes())
            .unwrap();
        f.write_all(header_bytes).unwrap();
        f.write_all(&data_buf).unwrap();
    }

    /// Like `write_safetensors_file` but stores values as BF16.
    fn write_safetensors_file_bf16(path: &std::path::Path, tensors: &[(&str, Vec<usize>, &[f32])]) {
        let mut data_buf = Vec::new();
        let mut header = serde_json::Map::new();

        for &(name, ref shape, values) in tensors {
            let start = data_buf.len();
            for &v in values {
                data_buf.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes());
            }
            let end = data_buf.len();

            let shape_json: Vec<serde_json::Value> = shape
                .iter()
                .map(|&d| serde_json::Value::Number(serde_json::Number::from(d)))
                .collect();

            let mut obj = serde_json::Map::new();
            obj.insert("dtype".into(), "BF16".into());
            obj.insert("shape".into(), serde_json::Value::Array(shape_json));
            obj.insert("data_offsets".into(), serde_json::json!([start, end]));
            header.insert(name.to_string(), serde_json::Value::Object(obj));
        }

        let header_str = serde_json::to_string(&serde_json::Value::Object(header)).unwrap();
        let header_bytes = header_str.as_bytes();

        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(&(header_bytes.len() as u64).to_le_bytes())
            .unwrap();
        f.write_all(header_bytes).unwrap();
        f.write_all(&data_buf).unwrap();
    }

    /// 2D BF16 weights must stay BF16 in memory (matmuls route them through
    /// the half-capable vec_mat_q); converting a 30 GB checkpoint to F32
    /// doubles resident memory and OOM-killed the V2-Lite load on Spark.
    /// 1-D tensors (norm weights, biases) still convert to F32 because
    /// RMSNorm and friends consume raw f32 slices.
    #[test]
    fn test_bf16_2d_weights_stay_native() {
        let dir = TempDir::new().unwrap();
        write_config_json(dir.path(), "llama");
        write_safetensors_file_bf16(
            &dir.path().join("model.safetensors"),
            &[
                ("model.embed_tokens.weight", vec![8, 64], &[0.5; 512]),
                ("model.norm.weight", vec![64], &[1.0; 64]),
            ],
        );

        let loader = SafeTensorsLoader::load(dir.path()).unwrap();

        let embd = loader.load_tensor("token_embd.weight").unwrap();
        assert_eq!(embd.dtype(), crate::tensor::DType::BF16, "2D stays BF16");
        // PyTorch [8, 64] -> GGML [64, 8]
        assert_eq!(embd.shape(), &[64, 8]);
        assert_eq!(embd.data().len(), 512 * 2, "bf16 bytes, not f32");

        let norm = loader.load_tensor("output_norm.weight").unwrap();
        assert_eq!(
            norm.dtype(),
            crate::tensor::DType::F32,
            "1D converts to F32"
        );
        assert!(
            norm.as_f32()
                .unwrap()
                .iter()
                .all(|&v| (v - 1.0).abs() < 1e-2)
        );
    }

    /// Write a minimal config.json for testing.
    fn write_config_json(dir: &std::path::Path, model_type: &str) {
        let config = serde_json::json!({
            "model_type": model_type,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "max_position_embeddings": 128,
            "rms_norm_eps": 1e-5,
            "vocab_size": 8,
            "head_dim": 32,
        });
        let path = dir.join("config.json");
        std::fs::write(path, serde_json::to_string_pretty(&config).unwrap()).unwrap();
    }

    #[test]
    fn test_load_safetensors_basic() {
        let dir = TempDir::new().unwrap();
        let dir_path = dir.path();

        // Write config.json
        write_config_json(dir_path, "llama");

        // Write a minimal model.safetensors with an embedding tensor
        let embd_data: Vec<f32> = (0..512).map(|i| i as f32 * 0.01).collect(); // 8 x 64
        let norm_data: Vec<f32> = vec![1.0; 64];
        write_safetensors_file(
            &dir_path.join("model.safetensors"),
            &[
                ("model.embed_tokens.weight", vec![8, 64], &embd_data),
                ("model.norm.weight", vec![64], &norm_data),
            ],
        );

        let loader = SafeTensorsLoader::load(dir_path).unwrap();
        assert_eq!(loader.architecture(), Architecture::Llama);
        assert_eq!(loader.config().hidden_size, 64);
        assert_eq!(loader.config().vocab_size, 8);

        // Load the embedding tensor
        let embd = loader.load_tensor("token_embd.weight").unwrap();
        // SafeTensors shape [8, 64] -> GGML shape [64, 8] (transposed)
        assert_eq!(embd.shape(), &[64, 8]);

        // 1D norm tensor shape should not be transposed
        let norm = loader.load_tensor("output_norm.weight").unwrap();
        assert_eq!(norm.shape(), &[64]);
    }

    #[test]
    fn test_missing_tensor_returns_error() {
        let dir = TempDir::new().unwrap();
        let dir_path = dir.path();

        write_config_json(dir_path, "llama");
        write_safetensors_file(
            &dir_path.join("model.safetensors"),
            &[("model.embed_tokens.weight", vec![8, 64], &vec![0.0; 512])],
        );

        let loader = SafeTensorsLoader::load(dir_path).unwrap();
        assert!(loader.load_tensor("nonexistent.weight").is_err());
    }

    #[test]
    fn test_try_load_tensor_returns_none() {
        let dir = TempDir::new().unwrap();
        let dir_path = dir.path();

        write_config_json(dir_path, "llama");
        write_safetensors_file(
            &dir_path.join("model.safetensors"),
            &[("model.embed_tokens.weight", vec![8, 64], &vec![0.0; 512])],
        );

        let loader = SafeTensorsLoader::load(dir_path).unwrap();
        // Ok(None) for a genuinely absent tensor, Ok(Some) for a present
        // one. A decode failure is now a third, distinct outcome and would
        // panic this unwrap rather than masquerading as absence.
        assert!(
            loader
                .try_load_tensor("nonexistent.weight")
                .unwrap()
                .is_none()
        );
        assert!(
            loader
                .try_load_tensor("token_embd.weight")
                .unwrap()
                .is_some()
        );
    }

    #[test]
    fn test_gemma_norm_no_offset() {
        // Gemma 4 norm weights are stored identically in GGUF and SafeTensors
        // (both use raw values). No +1 offset is needed.
        let dir = TempDir::new().unwrap();
        let dir_path = dir.path();

        let config = serde_json::json!({
            "model_type": "gemma4",
            "hidden_size": 4,
            "intermediate_size": 8,
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "max_position_embeddings": 16,
            "rms_norm_eps": 1e-5,
            "vocab_size": 4,
            "head_dim": 4,
        });
        std::fs::write(
            dir_path.join("config.json"),
            serde_json::to_string_pretty(&config).unwrap(),
        )
        .unwrap();

        let norm_data = vec![9.375f32; 4];
        write_safetensors_file(
            &dir_path.join("model.safetensors"),
            &[
                ("model.norm.weight", vec![4], &norm_data),
                ("model.embed_tokens.weight", vec![4, 4], &[0.5; 16]),
            ],
        );

        let loader = SafeTensorsLoader::load(dir_path).unwrap();
        let norm = loader.load_tensor("output_norm.weight").unwrap();
        let norm_vals = norm.as_f32().unwrap();
        // Values should be unchanged (no +1 offset)
        for &v in norm_vals.iter() {
            assert!((v - 9.375).abs() < 1e-6, "Expected 9.375, got {v}");
        }
    }

    #[test]
    fn test_non_gemma_no_norm_offset() {
        let dir = TempDir::new().unwrap();
        let dir_path = dir.path();

        write_config_json(dir_path, "llama");

        let norm_data = vec![0.5f32; 64];
        write_safetensors_file(
            &dir_path.join("model.safetensors"),
            &[
                ("model.norm.weight", vec![64], &norm_data),
                ("model.embed_tokens.weight", vec![8, 64], &vec![0.0; 512]),
            ],
        );

        let loader = SafeTensorsLoader::load(dir_path).unwrap();
        assert!(!loader.architecture().is_gemma());

        let norm = loader.load_tensor("output_norm.weight").unwrap();
        let norm_vals = norm.as_f32().unwrap();
        // No offset for non-Gemma: values should remain 0.5
        for &v in norm_vals.iter() {
            assert!((v - 0.5).abs() < 1e-6, "Expected 0.5, got {v}");
        }
    }

    /// Minimal MoE-shaped SafeTensors dir: config.json (1 layer, 2 experts)
    /// plus per-expert gate/up/down tensors for layer 0. hidden=4, ffn=8.
    ///
    /// Also carries a full set of dense attention/FFN/norm tensors so the
    /// directory is loadable end-to-end via `Engine::load` (architecture is
    /// plain `llama`, which never routes to the per-expert tensors — those
    /// exist purely so streaming's per-expert spec resolution has something
    /// to find). Returns (dir, n_experts).
    pub(crate) fn write_tiny_moe_safetensors_fixture() -> (TempDir, usize) {
        let dir = TempDir::new().unwrap();

        let hidden = 4usize;
        let ffn = 8usize;
        let vocab = 8usize;
        let config = serde_json::json!({
            "model_type": "llama",
            "hidden_size": hidden,
            "intermediate_size": ffn,
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "max_position_embeddings": 128,
            "rms_norm_eps": 1e-5,
            "vocab_size": vocab,
            "head_dim": hidden,
        });
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::to_string_pretty(&config).unwrap(),
        )
        .unwrap();

        let n_experts = 2;
        let mut tensors: Vec<(&str, Vec<usize>, &[f32])> = Vec::new();

        // Base tensors so the loader has something non-expert to map too.
        let embd_data = vec![0.1f32; vocab * hidden];
        let norm_data = vec![1.0f32; hidden];
        tensors.push(("model.embed_tokens.weight", vec![vocab, hidden], &embd_data));
        tensors.push(("model.norm.weight", vec![hidden], &norm_data));

        // Dense attention block (llama architecture never routes through
        // the per-expert tensors below, so these are required for a full
        // `Engine::load` to succeed).
        let attn_norm_data = vec![1.0f32; hidden];
        let ffn_norm_data = vec![1.0f32; hidden];
        let q_data = vec![0.05f32; hidden * hidden];
        let k_data = vec![0.06f32; hidden * hidden];
        let v_data = vec![0.07f32; hidden * hidden];
        let o_data = vec![0.08f32; hidden * hidden];
        tensors.push((
            "model.layers.0.input_layernorm.weight",
            vec![hidden],
            &attn_norm_data,
        ));
        tensors.push((
            "model.layers.0.post_attention_layernorm.weight",
            vec![hidden],
            &ffn_norm_data,
        ));
        tensors.push((
            "model.layers.0.self_attn.q_proj.weight",
            vec![hidden, hidden],
            &q_data,
        ));
        tensors.push((
            "model.layers.0.self_attn.k_proj.weight",
            vec![hidden, hidden],
            &k_data,
        ));
        tensors.push((
            "model.layers.0.self_attn.v_proj.weight",
            vec![hidden, hidden],
            &v_data,
        ));
        tensors.push((
            "model.layers.0.self_attn.o_proj.weight",
            vec![hidden, hidden],
            &o_data,
        ));

        // Dense (non-expert) FFN, required because the fixture's
        // architecture (plain `llama`) is not detected as MoE.
        let dense_gate_data = vec![0.11f32; ffn * hidden];
        let dense_up_data = vec![0.12f32; ffn * hidden];
        let dense_down_data = vec![0.13f32; hidden * ffn];
        tensors.push((
            "model.layers.0.mlp.gate_proj.weight",
            vec![ffn, hidden],
            &dense_gate_data,
        ));
        tensors.push((
            "model.layers.0.mlp.up_proj.weight",
            vec![ffn, hidden],
            &dense_up_data,
        ));
        tensors.push((
            "model.layers.0.mlp.down_proj.weight",
            vec![hidden, ffn],
            &dense_down_data,
        ));

        // Per-expert projections: gate/up are [ffn, hidden] (out, in);
        // down is [hidden, ffn] (out, in), PyTorch convention.
        let gate_names: Vec<String> = (0..n_experts)
            .map(|e| format!("model.layers.0.mlp.experts.{e}.gate_proj.weight"))
            .collect();
        let up_names: Vec<String> = (0..n_experts)
            .map(|e| format!("model.layers.0.mlp.experts.{e}.up_proj.weight"))
            .collect();
        let down_names: Vec<String> = (0..n_experts)
            .map(|e| format!("model.layers.0.mlp.experts.{e}.down_proj.weight"))
            .collect();
        let gate_data = vec![[0.2f32; 32]; n_experts];
        let up_data = vec![[0.3f32; 32]; n_experts];
        let down_data = vec![[0.4f32; 32]; n_experts];

        for e in 0..n_experts {
            tensors.push((
                gate_names[e].as_str(),
                vec![ffn, hidden],
                gate_data[e].as_slice(),
            ));
            tensors.push((
                up_names[e].as_str(),
                vec![ffn, hidden],
                up_data[e].as_slice(),
            ));
            tensors.push((
                down_names[e].as_str(),
                vec![hidden, ffn],
                down_data[e].as_slice(),
            ));
        }

        write_safetensors_file(&dir.path().join("model.safetensors"), &tensors);
        (dir, n_experts)
    }

    #[test]
    fn safetensors_loader_provides_per_expert_specs_when_streaming() {
        use crate::model::streaming::{CacheMode, ExpertProj, StreamingConfig};

        let (dir, n_experts) = write_tiny_moe_safetensors_fixture();
        let mut loader = SafeTensorsLoader::load(dir.path()).unwrap();
        loader
            .set_streaming(StreamingConfig {
                enabled: true,
                cache: CacheMode::ViewOnly,
                ..Default::default()
            })
            .unwrap();
        assert!(loader.expert_store().is_some());
        for e in 0..n_experts {
            for proj in [ExpertProj::Gate, ExpertProj::Up, ExpertProj::Down] {
                let spec = loader.try_per_expert_spec(0, e, proj);
                assert!(spec.is_some(), "missing spec for expert {e} {proj:?}");
            }
        }

        // The per-expert spec's transposed 2D shape must match what the
        // fused eager path (`load_batched_expert_tensor`) stamps per-expert:
        // GGML ne-order [in_dim, out_dim, n_experts] sliced to [in_dim, out_dim].
        // gate/up: HF [out=8, in=4] -> transposed [in=4, out=8].
        let gate_spec = loader.try_per_expert_spec(0, 0, ExpertProj::Gate).unwrap();
        assert_eq!(gate_spec.shape, vec![4, 8]);
        // down: HF [out=4, in=8] -> transposed [in=8, out=4].
        let down_spec = loader.try_per_expert_spec(0, 0, ExpertProj::Down).unwrap();
        assert_eq!(down_spec.shape, vec![8, 4]);

        // Disabled config clears the store.
        loader.set_streaming(StreamingConfig::default()).unwrap();
        assert!(loader.expert_store().is_none());
    }
}
