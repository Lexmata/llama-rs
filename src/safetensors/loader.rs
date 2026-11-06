//! SafeTensors model loader implementing the [`ModelSource`] trait.
//!
//! Loads HuggingFace SafeTensors model directories (config.json + *.safetensors)
//! and provides tensor data to the shared [`build_llama_model`] pipeline.
//!
//! Key differences from GGUF loading:
//!
//! - **Shape transposition**: SafeTensors stores 2D weight matrices as
//!   `[out_features, in_features]` (PyTorch convention). The internal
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
use crate::model::streaming::{
    CacheMode, ExpertProj, ExpertStore, StreamingConfig, TensorSpec, WeightSource,
};
use crate::model::{Architecture, ModelConfig, ModelError, ModelResult, ModelSource};
use crate::tensor::Tensor;

use super::fp8;
use super::nvfp4;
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
    ///
    /// `None` on the NVFP4 arms: an NVFP4 checkpoint has no FP8
    /// block-scale geometry to resolve, and the value the neighbouring
    /// arm refuses BY NAME as "a GUESS" must not be quietly assigned
    /// here just to fill the field. The consumers therefore have to face
    /// the absence, and refusing is the honest answer -- see
    /// `fp8_block_or_refuse`.
    fp8_block: Option<[usize; 2]>,
    /// `Some(group_size)` when `config.json` declares NVIDIA ModelOpt
    /// NVFP4 (`quant_method: "modelopt"`, `quant_algo: "NVFP4"`) AND the
    /// checkpoint actually carries a packed `U8` payload.
    ///
    /// `None` means no tensor in this checkpoint is treated as NVFP4, no
    /// matter what companions happen to exist: the config gate comes
    /// first, so a `U8` tensor in an unrelated checkpoint is never
    /// reinterpreted as packed FP4.
    nvfp4_group_size: Option<usize>,
    /// The parsed `config.json`, retained for the qwen4exp converter path:
    /// its geometry is not fully represented in `ModelConfig` (indexer
    /// split rows, PLE hash constants), so the converter reads it directly.
    hf_config: HfConfig,
    /// Qwen4Exp converter geometry; `None` for every other architecture.
    qwen4exp: Option<super::qwen4exp::Qwen4ExpGeometry>,
    /// Qwen3Next DeltaNet grouping; `None` for every other architecture.
    qwen3next: Option<super::qwen3next::Qwen3NextGeometry>,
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
        //
        // NVFP4 is matched FIRST, and that ordering is load-bearing: an
        // NVFP4 checkpoint's `weight_scale` companions are themselves
        // F8_E4M3, so `has_fp8_payload` is true for every NVFP4 checkpoint
        // and the FP8 arm below would reject it with "quant_method
        // \"modelopt\" is not supported" — a true statement about the wrong
        // scheme. Nothing in an NVFP4 export stores FP8 *weights*: the
        // modules ModelOpt leaves alone (its `ignore` globs) stay BF16.
        let has_fp8_payload = files.contains_dtype(SafeTensorsDtype::F8E4M3);
        let has_packed_payload = files.contains_dtype(SafeTensorsDtype::U8);
        let mut nvfp4_group_size = None;
        let fp8_block = match hf_config.quantization_config.as_ref() {
            // Declared NVFP4 with a packed payload to go with it.
            Some(quant) if quant.is_nvfp4() && has_packed_payload => {
                nvfp4_group_size = Some(quant.nvfp4_group_size()?);
                None
            }
            // Declared NVFP4, no `U8` tensor, but F8_E4M3 tensors present.
            // The config and the payload disagree: a partially materialized
            // export, or weights re-quantized to FP8 without the config
            // being updated. Falling through to the FP8 arm would decode
            // them against FP8_DEFAULT_BLOCK -- a GUESS -- while skipping
            // every one of that arm's validations, so the scale grid would
            // be indexed with the wrong tile size and fail tens of
            // gigabytes into the load, or silently produce noise.
            Some(quant) if quant.is_nvfp4() && has_fp8_payload => {
                return Err(ModelError::ConfigError(format!(
                    "config.json declares quant_method=\"{}\" with \
                     quant_algo=\"{}\", but the checkpoint carries F8_E4M3 \
                     tensors and no packed U8 payload. NVFP4 weights are \
                     stored U8 (two E2M1 values per byte), so the config and \
                     the weights disagree; refusing rather than decoding \
                     FP8 against a guessed block size",
                    nvfp4::QUANT_METHOD,
                    nvfp4::QUANT_ALGO,
                )));
            }
            // Declared NVFP4 with no quantized payload at all. Not an
            // error: the same `text_config` wrapper can be reused for a
            // BF16 re-export, and there is nothing here to decode.
            Some(quant) if quant.is_nvfp4() => None,
            // ModelOpt, but some other algorithm. Named explicitly so the
            // error says which algorithm was found instead of blaming
            // DeepSeek's FP8 scheme for a checkpoint that never claimed it.
            Some(quant)
                if quant.quant_method.as_deref() == Some(nvfp4::QUANT_METHOD)
                    && (has_fp8_payload || has_packed_payload) =>
            {
                let algo = quant.quant_algo.as_deref().unwrap_or("unspecified");
                return Err(ModelError::ConfigError(format!(
                    "config.json declares quantization_config.quant_method=\"{}\" with \
                     quant_algo=\"{algo}\"; the only NVIDIA ModelOpt algorithm this \
                     loader implements is \"{}\" (U8-packed E2M1 weights with \
                     `*.weight_scale` and `*.weight_scale_2` companions)",
                    nvfp4::QUANT_METHOD,
                    nvfp4::QUANT_ALGO,
                )));
            }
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
                Some(quant.weight_block()?)
            }
            // No FP8 tensors: whatever the config says about quantization
            // describes something this loader never touches.
            _ => Some(fp8::FP8_DEFAULT_BLOCK),
        };

        // A packed NVFP4 payload with no config to identify it is refused,
        // not guessed. `U8` is a general-purpose dtype and the companion
        // names alone cannot say whether the payload is E2M1 (NVFP4),
        // E3M2/E2M3 (MXFP6) or INT4 — every one of which would decode
        // through a different table and produce plausible-looking noise
        // rather than an error.
        if nvfp4_group_size.is_none()
            && has_packed_payload
            && let Some(name) = files
                .tensor_names()
                .into_iter()
                .find(|n| nvfp4::is_nvfp4_weight(&files, n))
        {
            let declared = hf_config
                .quantization_config
                .as_ref()
                .and_then(|q| q.quant_method.clone());
            return Err(ModelError::ConfigError(format!(
                "{name} is stored U8 with both `{}` and `{}` companions, which is the \
                 NVFP4 layout, but config.json declares quant_method={} instead of \
                 quant_method=\"{}\" with quant_algo=\"{}\", so the packing of the \
                 4-bit payload cannot be identified; refusing to guess",
                nvfp4::block_scale_name(&name),
                nvfp4::global_scale_name(&name),
                declared
                    .as_deref()
                    .map(|m| format!("\"{m}\""))
                    .unwrap_or_else(|| "nothing".to_string()),
                nvfp4::QUANT_METHOD,
                nvfp4::QUANT_ALGO,
            )));
        }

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

        let qwen4exp = if architecture == Architecture::Qwen4Exp {
            Some(super::qwen4exp::Qwen4ExpGeometry::from_hf(&hf_config)?)
        } else {
            None
        };

        let qwen3next = if architecture == Architecture::Qwen3Next {
            Some(super::qwen3next::Qwen3NextGeometry::from_hf(&hf_config)?)
        } else {
            None
        };

        Ok(Self {
            files: Arc::new(files),
            name_mapper,
            config,
            architecture,
            hf_config,
            qwen4exp,
            qwen3next,
            streaming: StreamingConfig::default(),
            expert_store: None,
            fp8_block,
            nvfp4_group_size,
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
        if self.architecture == Architecture::Qwen4Exp {
            // The two fused HF sources split into a primary plus a
            // companion; the mapper holds the primary, so add the
            // companions here (the converter plans from this list).
            let extras: Vec<String> = names
                .iter()
                .filter_map(|n| super::qwen4exp::companion(n))
                .collect();
            names.extend(extras);
        }
        if self.architecture == Architecture::Qwen3Next {
            let extras: Vec<String> = names
                .iter()
                .filter_map(|n| super::qwen3next::companion(n))
                .collect();
            names.extend(extras);
        }
        names.sort();
        names.dedup();
        names
    }

    /// The parsed `config.json` (qwen4exp converter path).
    pub(crate) fn hf_config(&self) -> &HfConfig {
        &self.hf_config
    }

    /// Raw access to the sharded SafeTensors, for the qwen4exp converter's
    /// int64 PLE hash buffers.
    pub(crate) fn files(&self) -> &ShardedSafeTensors {
        &self.files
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
        // NVFP4 IS streamable, unlike block-scaled FP8: `TensorSpec`
        // carries an `Nvfp4Spec` locating both companions, and the fetch
        // path dequantizes per expert (see
        // `ExpertStore::dequantize_nvfp4`). The one thing it cannot do is
        // hand out zero-copy views of packed nibbles, so an explicit
        // `--streaming-cache off` is upgraded rather than silently
        // producing garbage experts.
        if config.enabled && self.nvfp4_group_size.is_some() {
            if config.cache == CacheMode::ViewOnly {
                tracing::warn!(
                    "--streaming-cache off requests zero-copy mmap views, which \
                     cannot represent this checkpoint's packed NVFP4 experts (they are \
                     dequantized to BF16 on fetch); using the LRU cache instead."
                );
                config.cache = CacheMode::Lru;
            }
        } else if config.enabled && self.files.contains_dtype(SafeTensorsDtype::F8E4M3) {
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
            // The binaries install a `tracing` subscriber (see
            // `install_tracing`), so this reaches an operator as a warning
            // record and an embedding process can route or suppress it --
            // which an `eprintln!` to the host's stderr could not.
            tracing::warn!(
                "checkpoint contains F8_E4M3 tensors; expert-weight \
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
    /// probing the same `model.`/`language_model.model.`/`model.language_model.` prefixes as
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
        // Three wrappers seen in the wild for the same text backbone:
        // plain (`model.layers.N`), Kimi-VL / Kimi-K2.5
        // (`language_model.model.layers.N`), and the GLM-5.3 multimodal
        // export (`model.language_model.layers.N`, which pairs with the
        // `text_config` nesting in its config.json).
        ["model.", "language_model.model.", "model.language_model."]
            .into_iter()
            .map(name_for)
            .find(|name| self.files.tensor_info(name).is_some())
    }

    /// Streaming spec for `hf_name`, or `None` when the tensor cannot be
    /// streamed at all.
    ///
    /// The NVFP4 branch is UNCONDITIONAL once the checkpoint has declared
    /// NVFP4 and `hf_name` is a packed (`U8`) payload: either
    /// `nvfp4_tensor_spec` produces a spec carrying an `Nvfp4Spec` that
    /// locates both companions, or there is no spec. It deliberately does
    /// NOT fall through to `ShardedSafeTensors::tensor_spec`.
    ///
    /// The fallthrough looked safe -- `SafeTensorsDtype::to_dtype()`
    /// returns `None` for `U8`, so `tensor_spec` yields `None` for a
    /// packed payload anyway -- but that made a refusal in THIS module
    /// depend on a dtype table in another one, with no test tying them
    /// together. The day `U8` gains a `to_dtype()` mapping, the
    /// fallthrough would hand the streaming layer a spec describing
    /// packed FP4 nibbles as a decoded dtype: silently wrong experts, no
    /// error anywhere. Refusing here removes the dependency.
    ///
    /// A malformed companion pairing therefore degrades to `None` rather
    /// than aborting, because the caller's contract (`try_tensor_spec`,
    /// `try_per_expert_spec`) is `Option` -- but it is not silent: the
    /// eager path is what runs next, and `load_tensor` re-resolves the
    /// same companions and fails there with the full structured message.
    /// The warning here exists so the reason streaming was skipped for
    /// this tensor is visible even in the case where the eager path
    /// happens to succeed.
    fn streaming_spec(&self, hf_name: &str) -> Option<TensorSpec> {
        if let Some(group_size) = self.nvfp4_group_size
            && nvfp4::is_nvfp4_payload(&self.files, hf_name)
        {
            return match nvfp4::nvfp4_tensor_spec(&self.files, hf_name, group_size) {
                Ok(spec) => spec,
                Err(e) => {
                    tracing::warn!("cannot stream NVFP4 tensor {hf_name}: {e}");
                    None
                }
            };
        }
        self.files.tensor_spec(hf_name)
    }

    /// The FP8 block-scale geometry, or a refusal naming why there is
    /// none.
    ///
    /// `fp8_block` is `None` exactly when `config.json` declared NVFP4, in
    /// which case nothing in the checkpoint is supposed to be an FP8
    /// *weight* (ModelOpt's `ignore` globs leave modules BF16, and the
    /// `weight_scale` companions are F8_E4M3 but are never loaded as
    /// tensors). Reaching here means the config and the payload disagree
    /// about a tensor that IS being loaded, and the only block size on
    /// offer would be the `[128, 128]` default -- the guess the NVFP4/FP8
    /// disagreement arm in `load` already refuses by name. Refuse it here
    /// too rather than decoding a scale grid against invented tiles.
    fn fp8_block_or_refuse(&self, name: &str) -> ModelResult<[usize; 2]> {
        self.fp8_block.ok_or_else(|| {
            ModelError::ConfigError(format!(
                "{name} is stored F8_E4M3, but config.json declares \
                 quant_method=\"{}\" with quant_algo=\"{}\", which resolves no FP8 \
                 block-scale geometry. Decoding it would mean guessing the \
                 {:?} default tile, which indexes the scale grid wrongly and \
                 produces noise rather than an error; refusing instead",
                nvfp4::QUANT_METHOD,
                nvfp4::QUANT_ALGO,
                fp8::FP8_DEFAULT_BLOCK,
            ))
        })
    }

    /// Whether this architecture requires Gemma-style norm weight offset (+1).
    ///
    /// HF Gemma 1 / 2 / 3 store zero-centred norm gammas and compute
    /// `x_hat * (1 + w)`; the shared `RMSNorm` computes `x_hat * w`, so those
    /// load as `1 + w` (GGUF bakes the +1 in at conversion). Gemma 3n and
    /// Gemma 4 compute `x_hat * w` with the stored gamma and load unchanged.
    /// Established by running each transformers `*RMSNorm` with a zero
    /// weight, and pinned by the `gemma` HF-parity fixture. A multimodal
    /// `gemma3` config resolves to `Gemma3` through the GGUF-name fallback;
    /// a text-only `gemma3_text` config does not (it loads as `Unknown`, an
    /// unsupported family), and `GemmaEmbedding` is only reached from GGUF.
    fn needs_gemma_norm_offset(&self) -> bool {
        matches!(
            self.architecture,
            Architecture::Gemma
                | Architecture::Gemma2
                | Architecture::Gemma3
                | Architecture::GemmaEmbedding
        )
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

/// GGUF dims for a qwen4exp `Copy` tensor: reverse a row-major HF shape,
/// dropping the depthwise-conv singleton and squeezing a `[1, H]` gate.
fn qwen4exp_gguf_dims(name: &str, shape: &[usize]) -> ModelResult<Vec<usize>> {
    if name.ends_with(".ssm_conv1d.weight") || name.ends_with(".ple_conv1d.weight") {
        // HF `(C, 1, K)` -> GGUF `[K, C]`.
        if shape.len() != 3 || shape[1] != 1 {
            return Err(ModelError::TensorShapeMismatch {
                name: name.to_string(),
                expected: vec![shape.first().copied().unwrap_or(0), 1, 0],
                got: shape.to_vec(),
            });
        }
        return Ok(vec![shape[2], shape[0]]);
    }
    if name.ends_with(".ffn_gate_inp_shexp.weight") {
        // HF `[1, H]` -> GGUF `[H]`.
        if shape.len() != 2 || shape[0] != 1 {
            return Err(ModelError::TensorShapeMismatch {
                name: name.to_string(),
                expected: vec![1, shape.last().copied().unwrap_or(0)],
                got: shape.to_vec(),
            });
        }
        return Ok(vec![shape[1]]);
    }
    if shape.len() >= 2 {
        return Ok(shape.iter().rev().copied().collect());
    }
    Ok(shape.to_vec())
}

/// SafeTensors dtype -> tensor dtype for the copy paths that keep the
/// source bytes (qwen4exp, qwen3next).
fn float_dtype(dtype: SafeTensorsDtype) -> ModelResult<crate::tensor::DType> {
    match dtype {
        SafeTensorsDtype::F32 => Ok(crate::tensor::DType::F32),
        SafeTensorsDtype::BF16 => Ok(crate::tensor::DType::BF16),
        SafeTensorsDtype::F16 => Ok(crate::tensor::DType::F16),
        other => Err(ModelError::ConfigError(format!(
            "source dtype {other:?} is not a float weight"
        ))),
    }
}

/// Whether `load_qwen3next_tensor` returns `name` as its HF bytes, unchanged
/// (only then may a byte-range spec stand in for it).
fn qwen3next_loads_raw(name: &str) -> bool {
    use super::qwen3next::{Transform, transform_for};
    let reshaped = [
        ".attn_qkv.weight",
        ".attn_gate.weight",
        ".ssm_beta.weight",
        ".ssm_alpha.weight",
        ".ssm_conv1d.weight",
        ".ffn_gate_inp_shexp.weight",
    ];
    !reshaped.iter().any(|s| name.ends_with(s)) && transform_for(name) == Transform::Copy
}

/// Dtype of a fused Qwen3Next DeltaNet projection, which the loader row-
/// gathers byte for byte. Quantized sources (the FP8 Qwen3-Coder-Next
/// release) would need their block scales gathered alongside, which this
/// path does not do, so they are refused by name instead of as a generic
/// "not a float weight".
fn fused_deltanet_dtype(
    hf_name: &str,
    dtype: SafeTensorsDtype,
) -> ModelResult<crate::tensor::DType> {
    float_dtype(dtype).map_err(|_| {
        ModelError::ConfigError(format!(
            "qwen3_next: {hf_name} is {dtype:?}; quantized (e.g. FP8) fused DeltaNet \
             projections are not supported, use the BF16 checkpoint"
        ))
    })
}

/// Read a SafeTensors payload as f32 for an element transform.
fn float_to_f32(data: &[u8], dtype: SafeTensorsDtype) -> ModelResult<Vec<f32>> {
    match dtype {
        SafeTensorsDtype::F32 => Ok(data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        SafeTensorsDtype::BF16 => Ok(bf16_to_f32(data)),
        SafeTensorsDtype::F16 => Ok(f16_to_f32(data)),
        other => Err(ModelError::ConfigError(format!(
            "cannot apply an element transform to dtype {other:?}"
        ))),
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

impl SafeTensorsLoader {
    /// [`ModelSource::load_tensor`] without releasing the source pages.
    fn load_tensor_mapped(&self, name: &str) -> ModelResult<Tensor> {
        // Qwen4Exp has its own flat naming, two fused sources and three
        // element transforms; it does not share the generic swap-only path.
        if self.architecture == Architecture::Qwen4Exp {
            return self.load_qwen4exp_tensor(name);
        }
        // Qwen3.5 shares the generic naming but needs element transforms
        // (zero-centred norms, `A_log`) and the depthwise-conv reshape.
        if self.architecture == Architecture::Qwen35
            && let Some(t) = self.load_qwen35_special(name)?
        {
            return Ok(t);
        }
        // Qwen3Next de-groups its fused DeltaNet projections and applies
        // the zero-centred-norm / A_log transforms on top of the generic path.
        if self.architecture == Architecture::Qwen3Next {
            return self.load_qwen3next_tensor(name);
        }
        self.load_tensor_generic(name)
    }

    /// The architecture-neutral load: name mapping, batched experts, FP8 /
    /// MXFP8 / NVFP4 decoding, native half-precision 2-D weights and the
    /// PyTorch `[out, in]` -> internal `[in, out]` shape swap.
    fn load_tensor_generic(&self, name: &str) -> ModelResult<Tensor> {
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

        // DeepSeek-V4.1 MXFP8, before the V3 block-FP8 arm below. V4.1 does
        // NOT use V3's block-FP8 convention: its companion is `<stem>.scale`
        // (the `.weight` suffix replaced, not `_scale_inv` appended), the
        // scales are UE8M0 rather than F32, and the tiling is 32x32 rather
        // than the declared 128x128 block. Measured on the real release:
        //
        //   layers.0.attn.wq_a.weight  [1280, 5120] F8_E4M3
        //   layers.0.attn.wq_a.scale   [40, 160]    F8_E8M0   (1280/40 = 32, 5120/160 = 32)
        //
        // Sent through the same `decode_mxfp8_2d` the engram tables and the
        // DSpark sidecar already use, so there is one MXFP8 decoder in the
        // crate rather than a second implementation to keep in step. Result is
        // narrowed to BF16 for the same reason the V3 arm does it: keeping a
        // 510 GB checkpoint's projections in F32 doubles resident memory.
        if self.architecture == Architecture::DeepSeekV41 && info.dtype == SafeTensorsDtype::F8E4M3
        {
            let stem = hf_name.strip_suffix(".weight").unwrap_or(hf_name);
            let scale_name = format!("{stem}.scale");
            let scale_info = self.files.tensor_info(&scale_name).ok_or_else(|| {
                ModelError::ConfigError(format!(
                    "{hf_name} is stored F8_E4M3 but its MXFP8 scale companion \
                     {scale_name} is not present in this checkpoint"
                ))
            })?;
            let scales = self
                .files
                .tensor_data(&scale_name)
                .ok_or_else(|| ModelError::MissingTensor(scale_name.clone()))?;
            if info.shape.len() != 2 || scale_info.shape.len() != 2 {
                return Err(ModelError::ConfigError(format!(
                    "{hf_name}: MXFP8 expects 2-D weight and scale, got {:?} and {:?}",
                    info.shape, scale_info.shape
                )));
            }
            // Grid built from the STORED [out, in] header shape, before the
            // metadata swap below — applying the swap first would transpose
            // the scale grid and silently corrupt every weight (the same trap
            // the V3 arm documents).
            let f32s = crate::model::engram::decode_mxfp8_2d(
                hf_name,
                data,
                scales,
                info.shape[0],
                info.shape[1],
                scale_info.shape[0],
                scale_info.shape[1],
            )
            .map_err(|e| ModelError::ConfigError(e.to_string()))?;
            let mut bytes = Vec::with_capacity(f32s.len() * 2);
            for v in &f32s {
                bytes.extend_from_slice(&half::bf16::from_f32(*v).to_bits().to_le_bytes());
            }
            let shape = vec![info.shape[1], info.shape[0]];
            let mut tensor = Tensor::new(bytes, shape, crate::tensor::DType::BF16)?;
            tensor.set_name(name);
            return Ok(tensor);
        }

        // Block-scaled FP8: dequantize to BF16 here, before anything
        // touches `info.shape`. The grid must be built from the STORED
        // PyTorch [out, in] header shape; the [in, out] swap below is
        // metadata-only and applying it to the scale grid would transpose
        // the grid and silently corrupt every weight. FP8 tensors are 2-D
        // projections in every checkpoint inspected (embeddings and all
        // layernorms stay BF16 even inside FP8 shards), so this
        // deliberately bypasses the Gemma norm offset (`needs_gemma_norm_offset`),
        // which only ever applies to 1-D norm gammas.
        if info.dtype == SafeTensorsDtype::F8E4M3 {
            let block = self.fp8_block_or_refuse(hf_name)?;
            let bf16 = fp8::load_fp8_tensor(&self.files, hf_name, info, data, block)
                .map_err(|e| ModelError::ConfigError(e.to_string()))?;
            let shape = vec![info.shape[1], info.shape[0]];
            let mut tensor = Tensor::new(bf16, shape, crate::tensor::DType::BF16)?;
            tensor.set_name(name);
            return Ok(tensor);
        }

        // Packed NVFP4: same discipline as the FP8 branch above, and for
        // the same reason it sits here — the scale grid is indexed in
        // STORED `[out, in]` orientation, so it must be built before the
        // metadata swap. The stored header shape is `[out, in / 2]`, so
        // the internal shape comes from the grid's own logical column count
        // rather than from `info.shape`, which would stamp a tensor half
        // as wide as the bytes it carries.
        if let Some(group_size) = self.nvfp4_group_size
            && info.dtype == SafeTensorsDtype::U8
            && nvfp4::is_nvfp4_payload(&self.files, hf_name)
        {
            let bf16 = nvfp4::load_nvfp4_tensor(&self.files, hf_name, info, data, group_size)
                .map_err(|e| ModelError::ConfigError(e.to_string()))?;
            let grid = nvfp4::Nvfp4Grid::new(hf_name, info.shape[0], info.shape[1], group_size)
                .map_err(|e| ModelError::ConfigError(e.to_string()))?;
            let mut tensor =
                Tensor::new(bf16, grid.ggml_shape().to_vec(), crate::tensor::DType::BF16)?;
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

        // Swap 2D shape from PyTorch [out, in] to [in, out].
        // Storage is column-major: W[i,j] at index i + j*k.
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
        let tensor = self.load_tensor_mapped(name)?;
        // The returned tensor owns a copy of its bytes, so this process's
        // mapping of the source range can go: without this, a streaming load
        // keeps every tensor it has read resident as file-backed RSS until
        // the loader is dropped (~3.8 GB of JEV-9B's 18 GB by the end of the
        // load on a 15 GB host, more on a host with more free memory).
        if let Some(hf_name) = self.name_mapper.to_hf(name) {
            self.files.release_pages(hf_name);
        }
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

    fn has_tensor(&self, name: &str) -> ModelResult<bool> {
        // Qwen4Exp splits fused sources and batched experts gather many HF
        // tensors; neither is a plain header lookup, so ask the full path.
        // Qwen3Next de-groups and transforms its DeltaNet tensors, so they
        // are not a plain header lookup either.
        if matches!(
            self.architecture,
            Architecture::Qwen4Exp | Architecture::Qwen3Next
        ) || self.is_batched_expert_tensor(name)
        {
            return Ok(self.try_load_tensor(name)?.is_some());
        }
        // Every other tensor (the Qwen3.5 transformed ones included) is
        // resolved exactly as `load_tensor` does: name map, then header.
        Ok(self
            .name_mapper
            .to_hf(name)
            .is_some_and(|hf| self.files.tensor_info(hf).is_some()))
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
        if self.architecture == Architecture::Qwen3Next && !qwen3next_loads_raw(name) {
            // The loader de-groups, reshapes or transforms these, so the raw
            // HF bytes are not the tensor `load_tensor` returns.
            return None;
        }
        let hf_name = self.name_mapper.to_hf(name)?;
        self.streaming_spec(hf_name)
    }

    fn try_per_expert_spec(
        &self,
        layer_idx: usize,
        expert_idx: usize,
        proj: ExpertProj,
    ) -> Option<TensorSpec> {
        let proj_name = expert_proj_hf_suffix(proj);
        match self.expert_tensor_name(layer_idx, expert_idx, proj_name) {
            Some(hf_name) => self.streaming_spec(&hf_name),
            None => self.fused_expert_spec(layer_idx, expert_idx, proj),
        }
    }
}

impl SafeTensorsLoader {
    /// Streaming spec for one expert's projection inside the transformers-5
    /// fused expert tensors (`mlp.experts.gate_up_proj` `[E, 2F, H]`, gate
    /// rows first, and `mlp.experts.down_proj` `[E, H, F]`).
    ///
    /// Every per-expert slice of those tensors is one contiguous byte range
    /// (gate = rows `[0, F)` of expert `e`, up = rows `[F, 2F)`, down = all
    /// of expert `e`), so it streams exactly like a hub checkpoint's
    /// separate `mlp.experts.{e}.*_proj.weight`: same dtype, same internal
    /// `[in, out]` shape, and the per-expert HF name for errors and GPU
    /// weight-store dispatch. `None` when the checkpoint has no fused
    /// tensor for this layer, or the pair's headers do not describe dense
    /// float `[E, 2F, H]` / `[E, H, F]` blocks with matching `E`, `F` and the
    /// model's `H`.
    ///
    /// Only Qwen3Next is read this way: it is the one architecture whose
    /// fused layout (gate rows before up rows, both `[out, in]`) is pinned
    /// against its HF reference, so another architecture's fused tensors are
    /// never sliced on an assumed layout.
    fn fused_expert_spec(
        &self,
        layer_idx: usize,
        expert_idx: usize,
        proj: ExpertProj,
    ) -> Option<TensorSpec> {
        if self.architecture != Architecture::Qwen3Next {
            return None;
        }
        // `tensor_spec` validates the header's byte span against its shape
        // and dtype and refuses non-float payloads.
        let layer = format!("model.layers.{layer_idx}.mlp.experts");
        let gate_up = self.files.tensor_spec(&format!("{layer}.gate_up_proj"))?;
        let down = self.files.tensor_spec(&format!("{layer}.down_proj"))?;
        let [experts, two_f, hidden] = gate_up.shape[..] else {
            return None;
        };
        let [down_experts, down_hidden, ff] = down.shape[..] else {
            return None;
        };
        let consistent = ff.checked_mul(2) == Some(two_f)
            && ff > 0
            && ff == self.config.expert_intermediate_size
            && experts == self.config.num_experts
            && down_experts == experts
            && hidden == self.config.hidden_size
            && down_hidden == hidden
            && gate_up.dtype == down.dtype;
        if !consistent || expert_idx >= experts {
            return None;
        }
        let whole = match proj {
            ExpertProj::Gate | ExpertProj::Up => gate_up,
            ExpertProj::Down => down,
        };
        let [_, rows, cols] = whole.shape[..] else {
            return None;
        };
        if whole.dtype.block_size() != 1 {
            return None;
        }
        let es = whole.dtype.size_for_elements(1);
        let expert_bytes = rows.checked_mul(cols)?.checked_mul(es)?;
        // The whole tensor must be exactly `E` experts of `expert_bytes`, so
        // every per-expert slice below stays inside its checked span.
        if experts.checked_mul(expert_bytes) != Some(whole.len) {
            return None;
        }
        let (row_start, out_rows) = match proj {
            ExpertProj::Down => (0, rows),
            ExpertProj::Gate => (0, ff),
            ExpertProj::Up => (ff, ff),
        };
        let offset = expert_idx
            .checked_mul(expert_bytes)?
            .checked_add(row_start.checked_mul(cols)?.checked_mul(es)?)?;
        let len = out_rows.checked_mul(cols)?.checked_mul(es)?;
        Some(TensorSpec {
            shard: whole.shard,
            offset: whole.offset.checked_add(u64::try_from(offset).ok()?)?,
            len,
            dtype: whole.dtype,
            shape: vec![cols, out_rows],
            name: format!(
                "model.layers.{layer_idx}.mlp.experts.{expert_idx}.{}",
                expert_proj_hf_suffix(proj)
            ),
            nvfp4: None,
        })
    }
}

impl SafeTensorsLoader {
    /// Load one qwen4exp tensor in GGUF form: split the two fused sources,
    /// apply the `1 + w` / `-exp` transforms, and declare the GGUF dims.
    fn load_qwen4exp_tensor(&self, name: &str) -> ModelResult<Tensor> {
        use super::qwen4exp::{Transform, transform_for};

        if name.ends_with(".ffn_gate_exps.weight") || name.ends_with(".ffn_up_exps.weight") {
            return self.load_fused_gate_up(name);
        }

        // Fused indexer q+k: HF `[Q + K, H]` -> q `[Q, H]`, k `[K, H]`,
        // each declared GGUF `[H, rows]`. Axis 0 is contiguous.
        if name.ends_with(".indexer.q_proj.weight") || name.ends_with(".indexer.k_proj.weight") {
            let hf = self.mapped_hf_name(name)?;
            let (dtype, shape, data) = self.checked_source(&hf)?;
            if shape.len() != 2 {
                return Err(ModelError::TensorShapeMismatch {
                    name: hf,
                    expected: vec![0, 0],
                    got: shape,
                });
            }
            let geom = self
                .qwen4exp
                .as_ref()
                .ok_or_else(|| ModelError::ConfigError("qwen4exp geometry missing".into()))?;
            let q_rows = geom.index_q_rows;
            if q_rows == 0 || q_rows >= shape[0] {
                return Err(ModelError::ConfigError(format!(
                    "qwen4exp: indexer q rows {q_rows} out of range for {shape:?}"
                )));
            }
            let es = dtype.element_size();
            let row = shape[1] * es;
            let (start, end) = if name.ends_with(".indexer.q_proj.weight") {
                (0, q_rows)
            } else {
                (q_rows, shape[0])
            };
            let mut t = Tensor::new(
                data[start * row..end * row].to_vec(),
                vec![shape[1], end - start],
                float_dtype(dtype)?,
            )?;
            t.set_name(name);
            return Ok(t);
        }

        let hf = self.mapped_hf_name(name)?;
        let (dtype, shape, data) = self.checked_source(&hf)?;
        match transform_for(name) {
            Transform::Copy => {
                let out_shape = qwen4exp_gguf_dims(name, &shape)?;
                let mut t = Tensor::new(data.to_vec(), out_shape, float_dtype(dtype)?)?;
                t.set_name(name);
                Ok(t)
            }
            Transform::AddOne => {
                let f32s = float_to_f32(data, dtype)?;
                let out: Vec<f32> = f32s.iter().map(|v| v + 1.0).collect();
                let mut t = Tensor::from_f32(&out, shape.clone())?;
                t.set_name(name);
                Ok(t)
            }
            Transform::NegExp => {
                let f32s = float_to_f32(data, dtype)?;
                let out: Vec<f32> = f32s.iter().map(|v| -v.exp()).collect();
                let mut t = Tensor::from_f32(&out, shape.clone())?;
                t.set_name(name);
                Ok(t)
            }
        }
    }

    /// Load a Qwen3.5 tensor that needs more than the generic path: the
    /// `1 + w` norms, `A_log -> -exp(A_log)`, and the depthwise conv
    /// `(C, 1, K)` -> GGUF `[K, C]`. `None` for every other tensor, which
    /// then takes the generic path unchanged.
    fn load_qwen35_special(&self, name: &str) -> ModelResult<Option<Tensor>> {
        use super::qwen4exp::Transform;

        let transform = super::names::qwen35_transform_for(name);
        let is_conv = name.ends_with(".ssm_conv1d.weight");
        if transform == Transform::Copy && !is_conv {
            return Ok(None);
        }
        let hf = self.mapped_hf_name(name)?;
        let (dtype, shape, data) = self.checked_source(&hf)?;
        let f32s = float_to_f32(data, dtype)?;
        let (out, out_shape): (Vec<f32>, Vec<usize>) = match transform {
            Transform::AddOne => (f32s.iter().map(|v| v + 1.0).collect(), shape),
            Transform::NegExp => (f32s.iter().map(|v| -v.exp()).collect(), shape),
            Transform::Copy => (f32s, qwen4exp_gguf_dims(name, &shape)?),
        };
        let mut t = Tensor::from_f32(&out, out_shape)?;
        t.set_name(name);
        Ok(Some(t))
    }

    /// Load one Qwen3Next tensor in internal form.
    ///
    /// The DeltaNet's fused `in_proj_qkvz` / `in_proj_ba` are de-grouped
    /// from per-key-head order into the flat `attn_qkv` / `attn_gate` /
    /// `ssm_beta` / `ssm_alpha` the builder reads; the zero-centred norms and
    /// `A_log` are transformed; everything else (attention, router, shared
    /// and per-expert routed weights) goes through the generic path.
    fn load_qwen3next_tensor(&self, name: &str) -> ModelResult<Tensor> {
        use super::qwen3next::{Transform, ba_rows, qkvz_rows, transform_for};

        let geom = self
            .qwen3next
            .ok_or_else(|| ModelError::ConfigError("qwen3next geometry missing".into()))?;

        let fused = if name.ends_with(".attn_qkv.weight") || name.ends_with(".attn_gate.weight") {
            let (qkv, z) = qkvz_rows(&geom);
            let rows = if name.ends_with(".attn_qkv.weight") {
                qkv
            } else {
                z
            };
            Some((rows, geom.qkvz_rows_total()))
        } else if name.ends_with(".ssm_beta.weight") || name.ends_with(".ssm_alpha.weight") {
            let (beta, alpha) = ba_rows(&geom);
            let rows = if name.ends_with(".ssm_beta.weight") {
                beta
            } else {
                alpha
            };
            Some((rows, geom.ba_rows_total()))
        } else {
            None
        };
        if let Some((ranges, total_rows)) = fused {
            let hf = self.mapped_hf_name(name)?;
            let (dtype, shape, data) = self.checked_source(&hf)?;
            if shape.len() != 2 || shape[0] != total_rows || shape[1] != self.config.hidden_size {
                return Err(ModelError::TensorShapeMismatch {
                    name: hf,
                    expected: vec![total_rows, shape.last().copied().unwrap_or(0)],
                    got: shape,
                });
            }
            let out_dtype = fused_deltanet_dtype(&hf, dtype)?;
            // `checked_source` reconciled `data` with `shape`, and every range
            // lies inside `0..total_rows`, so the slices below are in bounds
            // and the output is no larger than the source.
            let row = shape[1] * dtype.element_size();
            let out_rows: usize = ranges.iter().map(ExactSizeIterator::len).sum();
            let mut out = Vec::with_capacity(out_rows * row);
            for r in &ranges {
                out.extend_from_slice(&data[r.start * row..r.end * row]);
            }
            let mut t = Tensor::new(out, vec![shape[1], out_rows], out_dtype)?;
            t.set_name(name);
            return Ok(t);
        }

        // transformers-5 fused experts. Hub checkpoints ship per-expert
        // tensors instead, which the generic batched-expert path assembles.
        let fused_experts = self.name_mapper.to_hf(name).is_some_and(|hf| {
            hf.ends_with(".mlp.experts.gate_up_proj") || hf.ends_with(".mlp.experts.down_proj")
        });
        if fused_experts {
            if name.ends_with(".ffn_down_exps.weight") {
                // HF `[E, H, F]` -> internal `[F, H, E]`; bytes unchanged.
                let hf = self.mapped_hf_name(name)?;
                let (dtype, shape, data) = self.checked_source(&hf)?;
                let expected = vec![
                    self.config.num_experts,
                    self.config.hidden_size,
                    self.config.expert_intermediate_size,
                ];
                if shape != expected {
                    return Err(ModelError::TensorShapeMismatch {
                        name: hf,
                        expected,
                        got: shape,
                    });
                }
                let dims: Vec<usize> = shape.iter().rev().copied().collect();
                let mut t = Tensor::new(data.to_vec(), dims, float_dtype(dtype)?)?;
                t.set_name(name);
                return Ok(t);
            }
            return self.load_fused_gate_up(name);
        }

        if name.ends_with(".ssm_conv1d.weight") {
            // HF depthwise conv `(C, 1, K)` -> internal `[K, C]`; the bytes
            // are already channel-major with the K taps contiguous. The
            // channels are `[q_all | k_all | v_all]`, the same order the
            // de-grouped `attn_qkv` emits.
            let hf = self.mapped_hf_name(name)?;
            let (dtype, shape, data) = self.checked_source(&hf)?;
            let channels =
                geom.num_k_heads * (2 * geom.head_k_dim + geom.kv_ratio * geom.head_v_dim);
            let expected = vec![channels, 1, self.config.ssm_conv_kernel];
            if shape != expected {
                return Err(ModelError::TensorShapeMismatch {
                    name: hf,
                    expected,
                    got: shape,
                });
            }
            let mut t = Tensor::from_f32(&float_to_f32(data, dtype)?, vec![shape[2], shape[0]])?;
            t.set_name(name);
            return Ok(t);
        }

        if name.ends_with(".ffn_gate_inp_shexp.weight") {
            // HF `[1, H]` -> internal `[H]`, f32 (the shared-expert gate is
            // consumed as a raw f32 slice).
            let hf = self.mapped_hf_name(name)?;
            let (dtype, shape, data) = self.checked_source(&hf)?;
            if shape != [1, self.config.hidden_size] {
                return Err(ModelError::TensorShapeMismatch {
                    name: hf,
                    expected: vec![1, self.config.hidden_size],
                    got: shape,
                });
            }
            let mut t = Tensor::from_f32(&float_to_f32(data, dtype)?, vec![shape[1]])?;
            t.set_name(name);
            return Ok(t);
        }

        let transform = transform_for(name);
        if transform == Transform::Copy {
            return self.load_tensor_generic(name);
        }
        let hf = self.mapped_hf_name(name)?;
        let (dtype, shape, data) = self.checked_source(&hf)?;
        if shape.len() != 1 {
            return Err(ModelError::TensorShapeMismatch {
                name: hf,
                expected: vec![shape.iter().product()],
                got: shape,
            });
        }
        let f = float_to_f32(data, dtype)?;
        let out: Vec<f32> = if transform == Transform::NegExp {
            f.iter().map(|v| -v.exp()).collect()
        } else {
            f.iter().map(|v| v + 1.0).collect()
        };
        let mut t = Tensor::from_f32(&out, shape)?;
        t.set_name(name);
        Ok(t)
    }

    /// Fused routed-expert gate+up (transformers-5 layout, Qwen4Exp and
    /// Qwen3Next): HF `[E, 2F, H]` with the gate rows first -> gate/up
    /// `[E, F, H]`, each declared internal `[H, F, E]`. Axis 1 is strided,
    /// so gather the two halves per expert.
    fn load_fused_gate_up(&self, name: &str) -> ModelResult<Tensor> {
        let hf = self.mapped_hf_name(name)?;
        let (dtype, shape, data) = self.checked_source(&hf)?;
        let two_f = self
            .config
            .expert_intermediate_size
            .checked_mul(2)
            .ok_or_else(|| {
                ModelError::ConfigError(format!(
                    "expert intermediate size {} overflows",
                    self.config.expert_intermediate_size
                ))
            })?;
        let expected = vec![self.config.num_experts, two_f, self.config.hidden_size];
        if shape != expected || self.config.expert_intermediate_size == 0 {
            return Err(ModelError::TensorShapeMismatch {
                name: hf,
                expected,
                got: shape,
            });
        }
        let half = shape[1] / 2;
        let (start, end) = if name.ends_with(".ffn_gate_exps.weight") {
            (0, half)
        } else {
            (half, 2 * half)
        };
        let es = dtype.element_size();
        let (experts, mid, hidden) = (shape[0], shape[1], shape[2]);
        let row = hidden * es;
        let take = (end - start) * row;
        let mut out = Vec::with_capacity(experts * take);
        for e in 0..experts {
            let base = e * mid * row + start * row;
            out.extend_from_slice(&data[base..base + take]);
        }
        let mut t = Tensor::new(out, vec![hidden, end - start, experts], float_dtype(dtype)?)?;
        t.set_name(name);
        Ok(t)
    }

    fn mapped_hf_name(&self, internal: &str) -> ModelResult<String> {
        self.name_mapper
            .to_hf(internal)
            .map(|s| s.to_string())
            .ok_or_else(|| {
                ModelError::MissingTensor(format!("{internal} (no HuggingFace mapping found)"))
            })
    }

    fn checked_source(&self, hf_name: &str) -> ModelResult<(SafeTensorsDtype, Vec<usize>, &[u8])> {
        let info = self
            .files
            .tensor_info(hf_name)
            .ok_or_else(|| ModelError::MissingTensor(hf_name.to_string()))?;
        let data = self
            .files
            .tensor_data(hf_name)
            .ok_or_else(|| ModelError::MissingTensor(hf_name.to_string()))?;
        // The header's shape is untrusted: the SafeTensors reader only checks
        // that the data span lies inside the file, never that it matches the
        // declared shape. Every caller below slices `data` with indices derived
        // from `shape` (and one sizes a `Vec` from it), so reconcile the two
        // here, once, before any index or capacity arithmetic.
        let declared = info
            .shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .and_then(|n| n.checked_mul(info.dtype.element_size()))
            .ok_or_else(|| ModelError::ConfigError(format!("{hf_name}: shape overflows")))?;
        if declared != data.len() {
            return Err(ModelError::ConfigError(format!(
                "{hf_name} declares {declared} bytes for shape {:?} but carries {}",
                info.shape,
                data.len()
            )));
        }
        Ok((info.dtype, info.shape.clone(), data))
    }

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
        let first_dtype = first_info.dtype;

        // Raw bytes, expert-major; dtype preserved (see below).
        // NVFP4 experts are packed two elements per byte, so the header's
        // `in_dim` is half the logical width; resolve the geometry once
        // here so the capacity hint, the shape validation and the stamped
        // shape all speak in logical elements.
        let nvfp4_group_size = self
            .nvfp4_group_size
            .filter(|_| nvfp4::is_nvfp4_payload(&self.files, &first_hf_name));
        let logical_in_dim = match nvfp4_group_size {
            Some(_) => in_dim.checked_mul(2).ok_or_else(|| {
                ModelError::ConfigError(format!(
                    "NVFP4 expert {first_hf_name} declares {in_dim} packed columns, \
                     whose logical width overflows"
                ))
            })?,
            None => in_dim,
        };
        // Dequantized outputs are BF16 (2 bytes/element) regardless of how
        // narrow the source encoding was, so the capacity hint uses the
        // OUTPUT element size and the LOGICAL element count.
        let out_element_size =
            if first_dtype == SafeTensorsDtype::F8E4M3 || nvfp4_group_size.is_some() {
                2
            } else {
                first_dtype.element_size()
            };
        // Pin the declared shape to the bytes the header actually reserves
        // for the tensor BEFORE it is used to size anything. `out_dim`,
        // `in_dim` and `n_experts` all come from attacker-controlled
        // `config.json` / SafeTensors header input, and a crafted header
        // can claim any dimensions it likes; the `data_offsets` span is
        // the one number the rest of the file has to agree with. Checking
        // here also means the `checked_mul` chain below is bounding a
        // shape that is already known to be real.
        let declared_span = out_dim
            .checked_mul(in_dim)
            .and_then(|numel| numel.checked_mul(first_dtype.element_size()))
            .ok_or_else(|| {
                ModelError::ConfigError(format!(
                    "expert {first_hf_name} declares shape [{out_dim}, {in_dim}], \
                     whose byte size overflows"
                ))
            })?;
        let actual_span = first_info.data_end.saturating_sub(first_info.data_start);
        if declared_span != actual_span {
            return Err(ModelError::ConfigError(format!(
                "expert {first_hf_name} declares shape [{out_dim}, {in_dim}] of \
                 {first_dtype:?}, which needs {declared_span} bytes, but its \
                 data_offsets span {actual_span} bytes"
            )));
        }
        // Capacity for the DEQUANTIZED buffer. Every factor is
        // header-derived, so the product is chained through `checked_mul`:
        // `Vec::with_capacity` does not return a `Result` on an absurd
        // request, it calls `handle_alloc_error`, which ABORTS the process
        // -- turning a corrupt header into a crash with no diagnostic
        // instead of the `ModelError` every other malformed-input path
        // here produces.
        let capacity = out_dim
            .checked_mul(logical_in_dim)
            .and_then(|expert_size| expert_size.checked_mul(out_element_size))
            .and_then(|expert_bytes| expert_bytes.checked_mul(n_experts))
            .ok_or_else(|| {
                ModelError::ConfigError(format!(
                    "{n_experts} experts of [{out_dim}, {logical_in_dim}] at \
                     {out_element_size} bytes/element (from {first_hf_name}) overflow \
                     the addressable buffer size"
                ))
            })?;
        let mut batched_data: Vec<u8> = Vec::with_capacity(capacity);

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
            if let Some(group_size) = nvfp4_group_size {
                // Every NVFP4 expert carries its own `weight_scale` grid
                // AND its own `weight_scale_2` global scale, so the fused
                // buffer cannot be dequantized after the fact from a
                // single companion pair — it has to happen here, per
                // expert, before the bytes are appended.
                let dequantized =
                    nvfp4::load_nvfp4_tensor(&self.files, &hf_name, info, data, group_size)
                        .map_err(|e| ModelError::ConfigError(e.to_string()))?;
                batched_data.extend_from_slice(&dequantized);
            } else if first_dtype == SafeTensorsDtype::F8E4M3 {
                // Every FP8 expert carries its OWN independent scale grid,
                // so the fused buffer cannot be dequantized after the fact
                // with a single companion — it has to happen here, per
                // expert, before the bytes are appended.
                let block = self.fp8_block_or_refuse(&hf_name)?;
                let dequantized = fp8::load_fp8_tensor(&self.files, &hf_name, info, data, block)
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
            // Likewise, but only when the NVFP4 gate above actually fired;
            // a `U8` expert in a checkpoint that is not NVFP4 falls to the
            // unsupported arm below rather than being read as packed FP4.
            SafeTensorsDtype::U8 if nvfp4_group_size.is_some() => crate::tensor::DType::BF16,
            other => {
                return Err(ModelError::ConfigError(format!(
                    "Unsupported expert dtype {other:?} for {internal_name}"
                )));
            }
        };

        // The shape-vector convention is [in_dim, out_dim, n_experts] — the
        // expert axis is shape[2] (the slowest-varying axis), matching
        // GGUF's own batched expert tensors so `extract_expert_tensor` (the
        // sole consumer) needs only one convention. Each PyTorch row-major
        // [out, in] block is byte-identical to [in, out]; bytes stay
        // expert-major (unchanged) — only the shape *metadata* changes here.
        let shape = vec![logical_in_dim, out_dim, n_experts];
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
        // PyTorch [8, 64] -> [64, 8]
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
        // SafeTensors shape [8, 64] -> shape [64, 8] (transposed)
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

    /// `has_tensor` answers from the header alone and agrees with
    /// `try_load_tensor` on presence and absence.
    #[test]
    fn has_tensor_matches_try_load_without_reading() {
        let dir = TempDir::new().unwrap();
        write_config_json(dir.path(), "llama");
        write_safetensors_file(
            &dir.path().join("model.safetensors"),
            &[
                ("model.embed_tokens.weight", vec![8, 64], &vec![0.0; 512]),
                (
                    "model.layers.0.self_attn.q_proj.weight",
                    vec![64, 64],
                    &vec![0.0; 64 * 64],
                ),
            ],
        );
        let loader = SafeTensorsLoader::load(dir.path()).unwrap();
        for name in [
            "token_embd.weight",
            "blk.0.attn_q.weight",
            "blk.0.attn_k.weight",
            "nonexistent.weight",
        ] {
            assert_eq!(
                loader.has_tensor(name).unwrap(),
                loader.try_load_tensor(name).unwrap().is_some(),
                "{name}"
            );
        }
        assert!(loader.has_tensor("blk.0.attn_q.weight").unwrap());
        assert!(!loader.has_tensor("blk.0.attn_k.weight").unwrap());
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

    /// Write a SafeTensors file from raw `(name, dtype, shape, bytes)`.
    fn write_raw_safetensors(
        path: &std::path::Path,
        tensors: &[(&str, &str, Vec<usize>, Vec<u8>)],
    ) {
        let mut data = Vec::new();
        let mut header = serde_json::Map::new();
        for (name, dtype, shape, bytes) in tensors {
            let start = data.len();
            data.extend_from_slice(bytes);
            header.insert(
                (*name).to_string(),
                serde_json::json!({ "dtype": dtype, "shape": shape, "data_offsets": [start, data.len()] }),
            );
        }
        let h = serde_json::to_string(&serde_json::Value::Object(header)).unwrap();
        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(&(h.len() as u64).to_le_bytes()).unwrap();
        f.write_all(h.as_bytes()).unwrap();
        f.write_all(&data).unwrap();
    }

    fn f32_bytes(n: usize) -> Vec<u8> {
        (0..n)
            .flat_map(|i| (i as f32 * 0.01).to_le_bytes())
            .collect()
    }

    /// Tiny Qwen3Next (hidden 16; DeltaNet 2 key heads x 4, 4 value heads x
    /// 4, conv kernel 4 -> 32 conv channels, 48 qkvz rows; 4 experts, F 8)
    /// with the given tensors.
    fn qwen3next_loader(
        arch: &str,
        tensors: &[(&str, &str, Vec<usize>, Vec<u8>)],
    ) -> (TempDir, SafeTensorsLoader) {
        let dir = TempDir::new().unwrap();
        let config = serde_json::json!({
            "model_type": arch,
            "hidden_size": 16, "intermediate_size": 24, "num_hidden_layers": 4,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
            "partial_rotary_factor": 0.5, "rope_theta": 10000.0,
            "max_position_embeddings": 64, "rms_norm_eps": 1e-6, "vocab_size": 32,
            "full_attention_interval": 4, "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 4, "linear_value_head_dim": 4,
            "linear_num_key_heads": 2, "linear_num_value_heads": 4,
            "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 8,
            "shared_expert_intermediate_size": 8, "norm_topk_prob": true,
        });
        std::fs::write(dir.path().join("config.json"), config.to_string()).unwrap();
        write_raw_safetensors(&dir.path().join("model.safetensors"), tensors);
        let loader = SafeTensorsLoader::load(dir.path()).unwrap();
        (dir, loader)
    }

    /// The conv taps must match the config's kernel and the DeltaNet channel
    /// count. Each bad case breaks exactly one of the two (with a matching
    /// byte count), so dropping either check fails the test.
    #[test]
    fn qwen3next_conv1d_shape_is_checked_against_geometry() {
        let name = "model.layers.0.linear_attn.conv1d.weight";
        let (_d, ok) = qwen3next_loader(
            "qwen3_next",
            &[(name, "F32", vec![32, 1, 4], f32_bytes(128))],
        );
        let t = ok.load_tensor("blk.0.ssm_conv1d.weight").unwrap();
        assert_eq!(t.shape(), &[4, 32]);
        for bad_shape in [vec![32, 1, 2], vec![16, 1, 4]] {
            let (_d, bad) = qwen3next_loader(
                "qwen3_next",
                &[(name, "F32", bad_shape.clone(), f32_bytes(64))],
            );
            assert!(
                bad.load_tensor("blk.0.ssm_conv1d.weight").is_err(),
                "{bad_shape:?} must be refused"
            );
        }
    }

    /// A fused DeltaNet projection whose rows disagree with the config is a
    /// shape error, and a quantized one is refused by name.
    #[test]
    fn qwen3next_fused_deltanet_rejects_wrong_rows_and_quantized() {
        let name = "model.layers.0.linear_attn.in_proj_qkvz.weight";
        let (_d, ok) = qwen3next_loader(
            "qwen3_next",
            &[(name, "F32", vec![48, 16], f32_bytes(48 * 16))],
        );
        assert_eq!(
            ok.load_tensor("blk.0.attn_qkv.weight").unwrap().shape(),
            &[16, 32]
        );
        assert_eq!(
            ok.load_tensor("blk.0.attn_gate.weight").unwrap().shape(),
            &[16, 16]
        );

        let (_d, rows) = qwen3next_loader(
            "qwen3_next",
            &[(name, "F32", vec![44, 16], f32_bytes(44 * 16))],
        );
        assert!(matches!(
            rows.load_tensor("blk.0.attn_qkv.weight"),
            Err(ModelError::TensorShapeMismatch { .. })
        ));

        let (_d, fp8) = qwen3next_loader(
            "qwen3_next",
            &[(name, "F8_E4M3", vec![48, 16], vec![0u8; 48 * 16])],
        );
        let err = fp8
            .load_tensor("blk.0.attn_qkv.weight")
            .unwrap_err()
            .to_string();
        assert!(err.contains("not supported"), "{err}");
    }

    /// Fused-expert streaming specs: contiguous per-expert slices for a
    /// consistent `[E, 2F, H]` / `[E, H, F]` pair, `None` when the pair
    /// disagrees or the architecture's fused layout is not pinned.
    #[test]
    fn qwen3next_fused_expert_specs() {
        let gu = "model.layers.0.mlp.experts.gate_up_proj";
        let dn = "model.layers.0.mlp.experts.down_proj";
        let good = [
            (gu, "F32", vec![4, 16, 16], f32_bytes(4 * 16 * 16)),
            (dn, "F32", vec![4, 16, 8], f32_bytes(4 * 16 * 8)),
        ];
        let (_d, ok) = qwen3next_loader("qwen3_next", &good);
        let up = ok.try_per_expert_spec(0, 2, ExpertProj::Up).unwrap();
        let gate = ok.try_per_expert_spec(0, 2, ExpertProj::Gate).unwrap();
        let down = ok.try_per_expert_spec(0, 3, ExpertProj::Down).unwrap();
        assert_eq!(up.shape, vec![16, 8]);
        assert_eq!(up.len, 8 * 16 * 4);
        // Expert 2 of `[4, 16, 16]` f32 starts 2 * 16 * 16 * 4 bytes in; its
        // up half is F = 8 rows past its gate half. Expert 3 of `[4, 16, 8]`
        // down starts 3 * 16 * 8 * 4 bytes in.
        let gu_base = ok.files.tensor_spec(gu).unwrap().offset;
        let dn_base = ok.files.tensor_spec(dn).unwrap().offset;
        assert_eq!(gate.offset, gu_base + (2 * 16 * 16 * 4) as u64);
        assert_eq!(up.offset, gate.offset + (8 * 16 * 4) as u64);
        assert_eq!(down.offset, dn_base + (3 * 16 * 8 * 4) as u64);
        assert_eq!(down.shape, vec![8, 16]);
        assert!(ok.try_per_expert_spec(0, 4, ExpertProj::Gate).is_none());

        // down's F (6) disagrees with gate_up's 2F (16).
        let (_d, mismatch) = qwen3next_loader(
            "qwen3_next",
            &[
                (gu, "F32", vec![4, 16, 16], f32_bytes(4 * 16 * 16)),
                (dn, "F32", vec![4, 16, 6], f32_bytes(4 * 16 * 6)),
            ],
        );
        assert!(mismatch.try_per_expert_spec(0, 0, ExpertProj::Up).is_none());

        // The eager load cross-checks down's `[E, H, F]` against the config.
        assert_eq!(
            ok.load_tensor("blk.0.ffn_down_exps.weight")
                .unwrap()
                .shape(),
            &[8, 16, 4]
        );
        assert!(matches!(
            mismatch.load_tensor("blk.0.ffn_down_exps.weight"),
            Err(ModelError::TensorShapeMismatch { .. })
        ));

        // Same tensors under another architecture: not sliced.
        let (_d, other) = qwen3next_loader("qwen3_moe", &good);
        assert!(other.try_per_expert_spec(0, 0, ExpertProj::Gate).is_none());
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
        // The shape-vector order [in_dim, out_dim, n_experts] sliced to [in_dim, out_dim].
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
