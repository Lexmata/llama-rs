//! `JevRuntime`: load a JEV checkpoint (base + PEFT LoRA + decision head),
//! optionally downloading it from Hugging Face, and answer SystemOne requests.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use indexmap::IndexMap;

use super::JevError;
use super::answer::build_answer;
use super::head::DecisionHead;
use super::prompt::{
    Kind, MAX_PROMPT_TOKENS, encode_prompt_with, encode_state, render_question, render_state,
};
use super::protocol::{SystemOneRequest, SystemOneResponse, Usage};
use crate::backend::Backend;
use crate::backend::cpu::CpuBackend;
use crate::model::lora_merge::{LoraMergedSource, PeftLora};
use crate::model::{
    InferenceContext, LlamaModel, Model, ModelSource, build_llama_model_hidden_only,
    kv_cache_bytes, recurrent_config_for, recurrent_layer_mask,
};
use crate::safetensors::{SafeTensorsDtype, SafeTensorsLoader, hf_to_internal};
use crate::tokenizer::Tokenizer;

/// Hugging Face repository used when no source is given.
pub const DEFAULT_JEV_REPO: &str = "autotrust/JEV-9B";

/// Files a JEV checkpoint needs beyond the base SafeTensors bundle.
pub const JEV_EXTRA_FILES: [&str; 5] = [
    "adapter/adapter_config.json",
    "adapter/adapter_model.safetensors",
    "head.safetensors",
    "calibration.json",
    "judge_config.json",
];

use super::head::SCORE_LEVELS as MODEL_SCORE_LEVELS;

/// Computes the post-final-norm hidden state of the last prompt token.
pub trait LastHidden: Send {
    /// Run `tokens` from a fresh state and return the last token's hidden vector.
    fn last_hidden(&mut self, tokens: &[u32]) -> Result<Vec<f32>, JevError>;
}

/// Options for loading a [`JevRuntime`].
#[derive(Clone, Debug)]
pub struct JevLoadOptions {
    /// Run the backbone on the GPU (CUDA, needs the `cuda` feature). The
    /// merged layers are streamed to the device one at a time, bf16-resident,
    /// without the LM head.
    pub use_gpu: bool,
    /// Maximum sequence length the inference context is sized for. The
    /// effective length is the smaller of this and the model's own maximum,
    /// and must be at least `MAX_PROMPT_TOKENS`; loading fails below that.
    /// The context is then sized for at most `MAX_PROMPT_TOKENS`, the
    /// longest prompt the runtime ever builds.
    pub max_seq_len: usize,
    /// Show per-file download progress when fetching from Hugging Face.
    pub show_progress: bool,
}

impl Default for JevLoadOptions {
    fn default() -> Self {
        Self {
            use_gpu: false,
            max_seq_len: 2048,
            show_progress: false,
        }
    }
}

/// CPU encoder: the merged backbone with one inference context, allocated
/// at load and reset before every call (the KV cache is pre-allocated, not
/// rebuilt per question).
struct CpuEncoder {
    model: LlamaModel,
    ctx: InferenceContext,
    max_seq_len: usize,
}

impl LastHidden for CpuEncoder {
    fn last_hidden(&mut self, tokens: &[u32]) -> Result<Vec<f32>, JevError> {
        check_prompt(tokens, self.max_seq_len)?;
        // Reset first, so a call that failed or panicked part-way never
        // leaks its KV or recurrent state into the next one.
        self.ctx.reset();
        let hidden = self
            .model
            .hidden_states(tokens, &mut self.ctx)
            .map_err(|e| JevError::Inference(format!("forward pass failed: {e}")))?;
        let values = hidden
            .as_f32()
            .map_err(|e| JevError::Inference(format!("hidden state is not f32: {e}")))?;
        Ok(values.to_vec())
    }
}

/// Reject an empty prompt or one longer than `max_seq_len`.
fn check_prompt(tokens: &[u32], max_seq_len: usize) -> Result<(), JevError> {
    if tokens.is_empty() {
        return Err(JevError::Inference("empty prompt".into()));
    }
    if tokens.len() > max_seq_len {
        return Err(JevError::Inference(format!(
            "prompt has {} tokens, more than max_seq_len {}",
            tokens.len(),
            max_seq_len
        )));
    }
    Ok(())
}

/// CUDA encoder: the streaming, hidden-only, bf16-resident GPU engine.
#[cfg(feature = "cuda")]
struct CudaEncoder {
    engine: crate::backend::cuda::gpu_only::GpuOnlyInference,
    max_seq_len: usize,
}

#[cfg(feature = "cuda")]
impl LastHidden for CudaEncoder {
    fn last_hidden(&mut self, tokens: &[u32]) -> Result<Vec<f32>, JevError> {
        check_prompt(tokens, self.max_seq_len)?;
        self.engine
            .last_hidden(tokens)
            .map_err(|e| JevError::Inference(format!("GPU forward pass failed: {e}")))
    }
}

/// Build the encoder for `merged` on the requested device.
fn build_encoder(
    merged: &LoraMergedSource,
    use_gpu: bool,
    max_seq_len: usize,
) -> Result<Box<dyn LastHidden>, JevError> {
    if use_gpu {
        return build_gpu_encoder(merged, max_seq_len);
    }
    // The encoder reads only hidden states: skip the LM head.
    let model = build_llama_model_hidden_only(merged)
        .map_err(|e| load_err(format!("building merged model: {e}")))?;
    let backend: Arc<dyn Backend> = Arc::new(CpuBackend::new());
    let ctx = model.create_context(backend);
    Ok(Box::new(CpuEncoder {
        model,
        ctx,
        max_seq_len,
    }))
}

#[cfg(feature = "cuda")]
fn build_gpu_encoder(
    merged: &LoraMergedSource,
    max_seq_len: usize,
) -> Result<Box<dyn LastHidden>, JevError> {
    use crate::backend::cuda::gpu_only::{GpuOnlyInference, GpuOnlyOptions};

    let config = merged.config().clone();
    let engine = GpuOnlyInference::from_source(
        merged,
        &config,
        max_seq_len,
        GpuOnlyOptions {
            keep_bf16: true,
            hidden_only: true,
        },
    )
    .map_err(|e| load_err(format!("GPU engine: {e}")))?;
    tracing::info!(
        vram_mb = engine.vram_usage() / (1024 * 1024),
        "JEV backbone resident on GPU"
    );
    Ok(Box::new(CudaEncoder {
        engine,
        max_seq_len,
    }))
}

#[cfg(not(feature = "cuda"))]
fn build_gpu_encoder(
    _merged: &LoraMergedSource,
    _max_seq_len: usize,
) -> Result<Box<dyn LastHidden>, JevError> {
    Err(load_err(
        "GPU inference for JEV needs the `cuda` feature; rebuild with --features cuda or load without use_gpu",
    ))
}

/// A loaded JEV model ready to answer SystemOne requests.
pub struct JevRuntime {
    encoder: Box<dyn LastHidden>,
    tokenizer: Tokenizer,
    head: DecisionHead,
    model_id: String,
    /// Forward passes that produced a hidden state.
    forward_passes: u64,
}

fn load_err(msg: impl Into<String>) -> JevError {
    JevError::Load(msg.into())
}

/// Local model id derived from a repo id or directory: the last path
/// component, lowercased, plus `-local` (`"autotrust/JEV-9B"` -> `"jev-9b-local"`).
pub fn model_id_for(source: &str) -> String {
    let name = source
        .trim_end_matches(['/', '\\'])
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or_default();
    // A relative `.`/`..` (or nothing) names no checkpoint: the caller
    // canonicalizes a directory first, and this keeps the id meaningful.
    let name = if name.is_empty() || name == "." || name == ".." {
        "jev"
    } else {
        name
    };
    format!("{}-local", name.to_lowercase())
}

/// Random response id: `systemone-` plus 24 hex characters.
fn response_id() -> String {
    let bytes: [u8; 12] = rand::random();
    let hex: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
    format!("systemone-{hex}")
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// The base model's SafeTensors files in `dir`: `model.safetensors`, or
/// every shard the sharding index names (sorted, deduplicated).
fn weight_files(dir: &Path) -> Result<Vec<PathBuf>, JevError> {
    if dir.join("model.safetensors").is_file() {
        return Ok(vec![dir.join("model.safetensors")]);
    }
    let index = dir.join("model.safetensors.index.json");
    if !index.is_file() {
        return Err(load_err(format!(
            "{}: missing model.safetensors or model.safetensors.index.json",
            dir.display()
        )));
    }
    let raw = std::fs::read(&index)
        .map_err(|e| load_err(format!("model.safetensors.index.json: {e}")))?;
    let v: serde_json::Value = serde_json::from_slice(&raw)
        .map_err(|e| load_err(format!("model.safetensors.index.json: {e}")))?;
    let map = v
        .get("weight_map")
        .and_then(serde_json::Value::as_object)
        .ok_or_else(|| load_err("model.safetensors.index.json: missing weight_map"))?;
    let mut shards: Vec<&str> = map.values().filter_map(serde_json::Value::as_str).collect();
    shards.sort_unstable();
    shards.dedup();
    if shards.is_empty() {
        return Err(load_err("model.safetensors.index.json: empty weight_map"));
    }
    Ok(shards.into_iter().map(|f| dir.join(f)).collect())
}

/// Fail with a load error naming the first required file missing from `dir`
/// (including any shard the sharding index names).
fn check_required_files(dir: &Path) -> Result<(), JevError> {
    for shard in weight_files(dir)? {
        if !shard.is_file() {
            return Err(load_err(format!(
                "{}: missing weight shard {}",
                dir.display(),
                shard.file_name().unwrap_or_default().to_string_lossy()
            )));
        }
    }
    let required = ["config.json", "tokenizer.json"]
        .into_iter()
        .chain(JEV_EXTRA_FILES);
    for rel in required {
        if !dir.join(rel).is_file() {
            return Err(load_err(format!(
                "{}: missing required file {rel}",
                dir.display()
            )));
        }
    }
    Ok(())
}

/// The context length the runtime is actually sized for: the smaller of the
/// requested length and the model's own maximum. Fails when that is below
/// [`MAX_PROMPT_TOKENS`], since a full-length prompt could not run.
pub fn effective_max_seq_len(requested: usize, model_max: usize) -> Result<usize, JevError> {
    let effective = requested.min(model_max);
    if effective < MAX_PROMPT_TOKENS {
        let why = if requested <= model_max {
            format!("context length {requested}")
        } else {
            format!(
                "effective context length {effective} (requested {requested}, capped by the \
                 model's maximum of {model_max})"
            )
        };
        return Err(load_err(format!(
            "{why} is below the prompt cap of {MAX_PROMPT_TOKENS} tokens"
        )));
    }
    Ok(effective)
}

/// Bytes a CPU [`InferenceContext`] for `source` allocates up front: the
/// f32 KV cache for every attention layer at `max_seq_len`, plus the
/// conv/SSM state of every recurrent layer.
///
/// Layer kinds come from tensor metadata ([`recurrent_layer_mask`]), so
/// nothing is loaded; the sizes come from the helpers the context itself is
/// allocated with.
pub fn cpu_context_bytes(source: &dyn ModelSource) -> Result<u64, JevError> {
    let config = source.config();
    let mut recurrent =
        recurrent_layer_mask(source).map_err(|e| load_err(format!("base model: {e}")))?;
    let state = match recurrent_config_for(config, source.architecture()) {
        Some(rc) if recurrent.iter().any(|&r| r) => {
            recurrent.iter().filter(|&&r| r).count() as u64 * rc.layer_state_bytes()
        }
        _ => {
            // No recurrent state is built, so every layer keeps its KV slot.
            recurrent.fill(false);
            0
        }
    };
    Ok(kv_cache_bytes(config, &recurrent) + state)
}

/// Upper estimate of the transient f32 activations one CPU forward over a
/// `max_seq_len`-token prompt allocates on top of the context: the per-token
/// hidden states the layer loop carries (three `[T, hidden]` copies at the
/// widest point) plus one token's per-layer temporaries (gate/up/activation
/// rows, attention scores over the whole prompt, projections).
pub fn cpu_prefill_bytes(config: &crate::model::ModelConfig) -> u64 {
    let t = config.max_seq_len as u64;
    let hidden = config.hidden_size as u64;
    // Query projection width, doubled for gated attention (q_proj also
    // emits the gate) and taken at the widest of head_dim / key_length.
    let q_width = 2 * (config.num_heads * config.head_dim.max(config.key_length)) as u64;
    let per_token =
        3 * config.intermediate_size as u64 + config.num_heads as u64 * t + 4 * hidden.max(q_width);
    4 * (3 * t * hidden + per_token)
}

/// Estimated host RAM, in bytes, for the CPU backbone weights of the
/// checkpoint `loader` opened. [`JevRuntime::load_dir`] adds
/// [`cpu_context_bytes`] for the inference context and
/// [`cpu_prefill_bytes`] for the forward's activations on top.
///
/// The CPU loader keeps 2-D half-precision weights native (2 bytes per
/// element) and widens everything else to f32 (4 bytes). On top of the
/// weights the estimate adds 10 % plus 512 MiB for the merge, context,
/// tokenizer and scratch buffers.
///
/// Only tensors the hidden-only encoder loads are counted: names that map
/// to a backbone tensor for `architecture` ([`hf_to_internal`]), minus the
/// LM head. MTP draft stages, vision towers and other unmapped tensors in
/// the files are skipped, as the loader skips them.
pub fn estimate_cpu_footprint(loader: &SafeTensorsLoader) -> u64 {
    // The loader's own parsed shard headers: no shard is reopened.
    let architecture = loader.architecture();
    let mut weights: u64 = 0;
    for (name, info) in loader.files().tensor_infos() {
        match hf_to_internal(name, architecture) {
            // The encoder never loads the LM head.
            Some(internal) if internal != "output.weight" => {}
            _ => continue,
        }
        let numel: u64 = info.shape.iter().map(|&d| d as u64).product();
        let half = matches!(info.dtype, SafeTensorsDtype::BF16 | SafeTensorsDtype::F16);
        let bytes_per = if info.shape.len() == 2 && half { 2 } else { 4 };
        weights += numel * bytes_per;
    }
    weights + weights / 10 + 512 * 1024 * 1024
}

/// Host RAM available for a new allocation, when the platform reports it
/// (`None` where [`crate::sys_mem::memory_info`] has no query; the check is
/// then skipped with a warning).
fn available_host_ram() -> Option<u64> {
    crate::sys_mem::memory_info().map(|(_total, available)| available)
}

const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

/// Decide whether a CPU load needing `required` bytes may start, given
/// `available` bytes of host RAM (`None` = unknown: warn and allow).
pub fn check_host_ram(required: u64, available: Option<u64>) -> Result<(), JevError> {
    let Some(available) = available else {
        tracing::warn!(
            required_gib = required as f64 / GIB,
            "cannot determine available host RAM; skipping the JEV CPU memory check"
        );
        return Ok(());
    };
    if available < required {
        return Err(load_err(format!(
            "CPU inference needs about {:.1} GiB of RAM but only {:.1} GiB is available; \
             run the backbone on the GPU instead (--gpu)",
            required as f64 / GIB,
            available as f64 / GIB
        )));
    }
    Ok(())
}

impl JevRuntime {
    /// Resolve `source` to a local checkpoint directory.
    ///
    /// An existing directory is returned as is. Anything else is treated as a
    /// Hugging Face repo id: the SafeTensors bundle and [`JEV_EXTRA_FILES`]
    /// are downloaded into the cache (reusing cached files).
    pub fn resolve_source(source: &str) -> Result<PathBuf, JevError> {
        Self::resolve_source_with_progress(source, false)
    }

    /// [`JevRuntime::resolve_source`], optionally showing download progress.
    pub fn resolve_source_with_progress(
        source: &str,
        show_progress: bool,
    ) -> Result<PathBuf, JevError> {
        let path = Path::new(source);
        if path.is_dir() {
            return Ok(path.to_path_buf());
        }
        Self::download(source, show_progress)
    }

    #[cfg(feature = "huggingface")]
    fn download(source: &str, show_progress: bool) -> Result<PathBuf, JevError> {
        use crate::huggingface::HfClient;

        let repo = HfClient::parse_repo_id(source).map_err(|e| {
            load_err(format!(
                "{source} is neither a directory nor a Hugging Face repo id: {e}"
            ))
        })?;
        Self::download_with(&HfClient::new(), &repo, show_progress)
    }

    /// Fetch `repo` into `client`'s cache and return the checkpoint directory.
    ///
    /// A cache directory that already holds every required file is used as
    /// is, with no network access, so a cached model starts offline. Files
    /// are only promoted into the cache after verification, so a complete
    /// cache is a verified one. Otherwise the repository is listed (top level
    /// and `adapter/`) and every file — base bundle and each of
    /// [`JEV_EXTRA_FILES`] — is downloaded and checked against the listing's
    /// size and LFS sha256.
    #[cfg(feature = "huggingface")]
    fn download_with(
        client: &crate::huggingface::HfClient,
        repo: &str,
        show_progress: bool,
    ) -> Result<PathBuf, JevError> {
        use crate::huggingface::{FileIntegrity, is_safetensors_bundle_file};
        use std::collections::HashMap;

        let dir = client.cache_dir().join(repo.replace('/', "--"));
        let missing = match check_required_files(&dir) {
            Ok(()) => {
                tracing::info!(repo, dir = %dir.display(), "using cached JEV checkpoint");
                return Ok(dir);
            }
            Err(e) => e,
        };
        let listing_err = |e: &dyn std::fmt::Display| {
            load_err(format!(
                "listing {repo} failed ({e}), and the local cache is incomplete ({missing})"
            ))
        };
        let mut files = client.list_files(repo).map_err(|e| listing_err(&e))?;
        files.extend(
            client
                .list_files_at(repo, "adapter")
                .map_err(|e| listing_err(&e))?,
        );
        let listing: HashMap<&str, FileIntegrity> = files
            .iter()
            .filter(|f| f.is_file())
            .map(|f| (f.path.as_str(), f.integrity()))
            .collect();

        let mut wanted: Vec<(&str, FileIntegrity)> = listing
            .iter()
            .filter(|(path, _)| is_safetensors_bundle_file(path))
            .map(|(path, integrity)| (*path, integrity.clone()))
            .collect();
        wanted.sort_by(|a, b| a.0.cmp(b.0));
        if wanted.is_empty() {
            return Err(load_err(format!(
                "{repo}: no SafeTensors files in the repository"
            )));
        }
        for extra in JEV_EXTRA_FILES {
            let integrity = listing
                .get(extra)
                .ok_or_else(|| load_err(format!("{repo}: repository has no {extra}")))?;
            // `head.safetensors` is root-level, so the bundle already has it.
            if !wanted.iter().any(|(path, _)| *path == extra) {
                wanted.push((extra, integrity.clone()));
            }
        }
        tracing::info!(repo, files = wanted.len(), "downloading JEV checkpoint");
        for (file, integrity) in &wanted {
            tracing::info!(repo, file = %file, "fetching JEV checkpoint file");
            client
                .download_file_verified(repo, file, integrity, show_progress)
                .map_err(|e| load_err(format!("downloading {repo}/{file}: {e}")))?;
        }
        check_required_files(&dir)?;
        Ok(dir)
    }

    #[cfg(not(feature = "huggingface"))]
    fn download(source: &str, _show_progress: bool) -> Result<PathBuf, JevError> {
        Err(load_err(format!(
            "{source} is not a directory, and Hugging Face downloads need the `huggingface` feature"
        )))
    }

    /// Resolve `source` (directory or HF repo id) and load it.
    ///
    /// A directory keeps the id [`Self::load_dir`] derives from its
    /// canonical path (`--jev .` names the directory); a repo id names the
    /// model by the repo (`autotrust/JEV-9B` -> `jev-9b-local`), not by the
    /// cache directory it was downloaded into.
    pub fn load(source: &str, opts: &JevLoadOptions) -> Result<Self, JevError> {
        let is_dir = Path::new(source).is_dir();
        let dir = Self::resolve_source_with_progress(source, opts.show_progress)?;
        let mut rt = Self::load_dir(&dir, opts)?;
        if !is_dir {
            rt.model_id = model_id_for(source);
        }
        Ok(rt)
    }

    /// Load a checkpoint directory: base weights, `adapter/`, head files and tokenizer.
    ///
    /// Without `use_gpu`, the host's available RAM is checked against
    /// [`estimate_cpu_footprint`] first, so an over-large CPU load fails fast
    /// with a hint to use the GPU instead of being OOM-killed mid-load.
    pub fn load_dir(dir: &Path, opts: &JevLoadOptions) -> Result<Self, JevError> {
        // Reject an impossible request before touching the files.
        effective_max_seq_len(opts.max_seq_len, usize::MAX)?;
        let start = Instant::now();
        check_required_files(dir)?;

        // Opening the loader only maps the files and parses config.json, so
        // the RAM check can use the sized config and still run before any
        // weight is read.
        let mut loader =
            SafeTensorsLoader::load(dir).map_err(|e| load_err(format!("base model: {e}")))?;
        // Prompts never exceed MAX_PROMPT_TOKENS, so a larger context would
        // only size KV/state that is never read.
        let max_seq_len = effective_max_seq_len(opts.max_seq_len, loader.config().max_seq_len)?
            .min(MAX_PROMPT_TOKENS);
        loader.config_mut().max_seq_len = max_seq_len;
        if !opts.use_gpu {
            let required = estimate_cpu_footprint(&loader)
                + cpu_context_bytes(&loader)?
                + cpu_prefill_bytes(loader.config());
            check_host_ram(required, available_host_ram())?;
        }
        let hidden_size = loader.config().hidden_size;

        let adapter_dir = dir.join("adapter");
        let lora = PeftLora::load(&adapter_dir, loader.architecture())
            .map_err(|e| load_err(format!("adapter: {e}")))?;
        let merged =
            LoraMergedSource::new(&loader, &lora).map_err(|e| load_err(format!("adapter: {e}")))?;

        let head = DecisionHead::load(dir)?;
        if head.hidden_size() != hidden_size {
            return Err(load_err(format!(
                "judge_config.json: head hidden_size {} does not match model hidden_size {hidden_size}",
                head.hidden_size()
            )));
        }

        let tokenizer = Tokenizer::from_hf_json(dir.join("tokenizer.json"))
            .map_err(|e| load_err(format!("tokenizer.json: {e}")))?;

        let encoder = build_encoder(&merged, opts.use_gpu, max_seq_len)?;
        drop(merged);
        drop(loader);

        // Canonical, so `--jev .` reports the directory's own name.
        let canonical = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
        let model_id = model_id_for(&canonical.to_string_lossy());
        tracing::info!(
            dir = %dir.display(),
            lora_targets = lora.len(),
            hidden_size,
            device = if opts.use_gpu { "cuda" } else { "cpu" },
            elapsed_ms = start.elapsed().as_millis() as u64,
            "loaded JEV model"
        );
        Ok(Self {
            encoder,
            tokenizer,
            head,
            model_id,
            forward_passes: 0,
        })
    }

    /// Assemble a runtime from an already-built encoder, tokenizer and head.
    ///
    /// For custom backbones and for tests that exercise the request path
    /// without loading a checkpoint. Fails if the head was not built for a
    /// hidden size (`head.hidden_size() == 0`).
    pub fn from_components(
        encoder: Box<dyn LastHidden>,
        tokenizer: Tokenizer,
        head: DecisionHead,
        model_id: impl Into<String>,
    ) -> Result<Self, JevError> {
        if head.hidden_size() == 0 {
            return Err(load_err("decision head has hidden_size 0"));
        }
        Ok(Self {
            encoder,
            tokenizer,
            head,
            model_id: model_id.into(),
            forward_passes: 0,
        })
    }

    /// Encoder forward passes that have produced a hidden state. A
    /// caller recovering from a panic compares this before and after a
    /// request to learn whether the encoder has run cleanly since.
    pub fn forward_passes(&self) -> u64 {
        self.forward_passes
    }

    /// Model id reported in responses.
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    /// Answer every question in `req`, one forward pass per question.
    pub fn decide(&mut self, req: &SystemOneRequest) -> Result<SystemOneResponse, JevError> {
        self.decide_with_cancel(req, &|| false)
    }

    /// [`JevRuntime::decide`], checking `cancelled` before each question's
    /// forward pass and stopping with [`JevError::Cancelled`] once it is true
    /// (the server sets it when the client disconnects).
    pub fn decide_with_cancel(
        &mut self,
        req: &SystemOneRequest,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<SystemOneResponse, JevError> {
        let start = Instant::now();
        // The state does not depend on the question: tokenize it once. Every
        // prompt is rendered and encoded before the first forward pass, so a
        // question that cannot be prompted (too long, say) is refused without
        // spending the earlier questions' inference first.
        // A client gone before (or during) the encodes frees the turn without
        // paying for the rest: checked before the state and each prompt.
        if cancelled() {
            return Err(JevError::Cancelled);
        }
        let state = encode_state(&self.tokenizer, &render_state(req))?;
        let mut prompts = Vec::with_capacity(req.questions.len());
        for (name, question) in &req.questions {
            if cancelled() {
                return Err(JevError::Cancelled);
            }
            let rq = render_question(question);
            let tokens = encode_prompt_with(&self.tokenizer, name, &rq, &state)?;
            prompts.push((name, rq, tokens));
        }
        let mut answers = IndexMap::with_capacity(req.questions.len());
        let mut input_tokens = 0u64;
        for (name, rq, tokens) in prompts {
            if cancelled() {
                tracing::info!(
                    answered = answers.len(),
                    questions = req.questions.len(),
                    "systemone request cancelled by the client"
                );
                return Err(JevError::Cancelled);
            }
            input_tokens += tokens.len() as u64;
            // Count only a pass that produced a hidden state: an error may
            // come from a check or reset before any layer ran.
            let hidden = self.encoder.last_hidden(&tokens)?;
            self.forward_passes += 1;
            let n_options = match rq.kind {
                Kind::Noul => 2,
                Kind::Score => MODEL_SCORE_LEVELS,
                Kind::Choice => rq.labels.len(),
            };
            let probs = self.head.probabilities(rq.kind, &hidden, n_options);
            if probs.is_empty() {
                return Err(JevError::Inference(format!(
                    "decision head produced no probabilities for question {name}"
                )));
            }
            let answer = build_answer(&rq, &probs)?;
            answers.insert(name.clone(), answer);
        }
        tracing::info!(
            questions = req.questions.len(),
            input_tokens,
            elapsed_ms = start.elapsed().as_millis() as u64,
            "systemone request answered"
        );
        Ok(SystemOneResponse {
            id: response_id(),
            created: unix_now(),
            model: self.model_id.clone(),
            answers,
            usage: Usage {
                input_tokens,
                output_tokens: 0,
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safetensors::SafeTensorsFile;

    fn fixture() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen35/hf_reference")
    }

    /// Every file of the fixture checkpoint, relative to its root.
    const FIXTURE_FILES: [&str; 9] = [
        "model.safetensors",
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "head.safetensors",
        "calibration.json",
        "judge_config.json",
        "adapter/adapter_config.json",
        "adapter/adapter_model.safetensors",
    ];

    fn copy_fixture_to(dst: &Path) {
        std::fs::create_dir_all(dst.join("adapter")).unwrap();
        for f in FIXTURE_FILES {
            std::fs::copy(fixture().join(f), dst.join(f)).unwrap();
        }
    }

    #[test]
    fn effective_ctx_is_min_of_requested_and_model() {
        assert_eq!(effective_max_seq_len(2048, 32768).unwrap(), 2048);
        assert_eq!(effective_max_seq_len(4096, 1024).unwrap(), 1024);
        let e = effective_max_seq_len(2048, 512).unwrap_err().to_string();
        assert!(e.contains("512") && e.contains("2048"), "{e}");
        let e = effective_max_seq_len(512, 32768).unwrap_err().to_string();
        assert!(e.contains("512"), "{e}");
    }

    #[test]
    fn load_rejects_model_max_below_prompt_cap() {
        let tmp = tempfile::tempdir().unwrap();
        copy_fixture_to(tmp.path());
        let cfg_path = tmp.path().join("config.json");
        let mut cfg: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&cfg_path).unwrap()).unwrap();
        cfg["max_position_embeddings"] = 512.into();
        std::fs::write(&cfg_path, cfg.to_string()).unwrap();
        let err = match JevRuntime::load_dir(tmp.path(), &JevLoadOptions::default()) {
            Ok(_) => panic!("loaded a model whose context is below the prompt cap"),
            Err(e) => e.to_string(),
        };
        assert!(
            err.contains("effective context length 512") && err.contains("2048"),
            "{err}"
        );
    }

    #[test]
    fn cpu_prefill_bytes_scales_with_context_and_width() {
        let mut loader = SafeTensorsLoader::load(&fixture()).unwrap();
        loader.config_mut().max_seq_len = 1024;
        let short = cpu_prefill_bytes(loader.config());
        loader.config_mut().max_seq_len = 2048;
        let long = cpu_prefill_bytes(loader.config());
        let c = loader.config();
        assert!(long > short);
        // At least the three carried `[T, hidden]` f32 copies.
        assert!(long >= 3 * 2048 * c.hidden_size as u64 * 4);
    }

    #[test]
    fn host_ram_check_decision() {
        assert!(check_host_ram(10, Some(10)).is_ok());
        assert!(check_host_ram(10, Some(11)).is_ok());
        assert!(
            check_host_ram(10, None).is_ok(),
            "unknown RAM skips the check"
        );
        let gib = 1u64 << 30;
        let e = check_host_ram(20 * gib, Some(15 * gib))
            .unwrap_err()
            .to_string();
        assert!(e.contains("20.0 GiB") && e.contains("15.0 GiB"), "{e}");
        assert!(e.contains("--gpu"), "{e}");
    }

    #[test]
    fn cpu_context_bytes_matches_the_allocated_context() {
        let mut loader = SafeTensorsLoader::load(&fixture()).unwrap();
        loader.config_mut().max_seq_len = 2048;
        let estimate = cpu_context_bytes(&loader).unwrap();
        let model = crate::model::build_llama_model(&loader).unwrap();
        let ctx = model.create_context(Arc::new(CpuBackend::new()));
        let kv: u64 = ctx
            .kv_cache
            .k_cache
            .iter()
            .chain(&ctx.kv_cache.v_cache)
            .map(|t| t.data().len() as u64)
            .sum();
        let state: u64 = ctx
            .recurrent_state
            .as_ref()
            .expect("Qwen3.5 fixture has DeltaNet layers")
            .states
            .iter()
            .flatten()
            .map(|s| match s {
                crate::model::RecurrentLayerState::DeltaNet(d) => {
                    (d.conv_state.len() + d.ssm_state.len()) as u64 * 4
                }
                other => panic!("unexpected recurrent state {other:?}"),
            })
            .sum();
        assert!(kv > 0 && state > 0);
        assert_eq!(estimate, kv + state);
    }

    #[test]
    fn cpu_footprint_counts_native_half_matrices_and_f32_vectors() {
        let dir = fixture();
        let file = SafeTensorsFile::open(dir.join("model.safetensors")).unwrap();
        let mut want = 0u64;
        let arch = SafeTensorsLoader::load(&dir).unwrap().architecture();
        let mut saw_head = false;
        for name in file.tensor_names() {
            // The hidden-only encoder never loads the LM head.
            match hf_to_internal(name, arch).as_deref() {
                Some("output.weight") => {
                    saw_head = true;
                    continue;
                }
                None => continue,
                Some(_) => {}
            }
            let info = file.tensor_info(name).unwrap();
            let numel: u64 = info.shape.iter().map(|&d| d as u64).product();
            let half = matches!(info.dtype, SafeTensorsDtype::BF16 | SafeTensorsDtype::F16);
            want += numel * if info.shape.len() == 2 && half { 2 } else { 4 };
        }
        assert!(want > 0);
        assert!(saw_head, "fixture has an untied LM head to exclude");
        let got = estimate_cpu_footprint(&SafeTensorsLoader::load(&dir).unwrap());
        assert_eq!(got, want + want / 10 + 512 * 1024 * 1024);
    }

    #[test]
    fn sharded_index_requires_every_shard() {
        let tmp = tempfile::tempdir().unwrap();
        copy_fixture_to(tmp.path());
        std::fs::rename(
            tmp.path().join("model.safetensors"),
            tmp.path().join("model-00001-of-00002.safetensors"),
        )
        .unwrap();
        let index = serde_json::json!({"weight_map": {
            "a": "model-00001-of-00002.safetensors",
            "b": "model-00002-of-00002.safetensors"
        }});
        std::fs::write(
            tmp.path().join("model.safetensors.index.json"),
            index.to_string(),
        )
        .unwrap();
        let e = check_required_files(tmp.path()).unwrap_err().to_string();
        assert!(e.contains("model-00002-of-00002.safetensors"), "{e}");
        std::fs::copy(
            tmp.path().join("model-00001-of-00002.safetensors"),
            tmp.path().join("model-00002-of-00002.safetensors"),
        )
        .unwrap();
        check_required_files(tmp.path()).unwrap();
    }

    #[cfg(feature = "huggingface")]
    mod hub {
        use super::*;
        use crate::huggingface::HfClient;
        use std::collections::HashMap;
        use std::io::{BufRead, BufReader, Write};
        use std::net::{TcpListener, TcpStream};
        use std::sync::atomic::{AtomicUsize, Ordering};

        const REPO: &str = "org/jev";

        fn sha256(bytes: &[u8]) -> String {
            use sha2::Digest;
            sha2::Sha256::digest(bytes)
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect()
        }

        /// A file the stub serves, and what its listing entry claims.
        struct Served {
            bytes: Vec<u8>,
            listed_size: u64,
            listed_sha: Option<String>,
        }

        /// The fixture as a Hub repo: `.safetensors` files listed as LFS
        /// objects with their sha256, everything else with its size.
        fn fixture_repo() -> HashMap<String, Served> {
            FIXTURE_FILES
                .iter()
                .map(|f| {
                    let bytes = std::fs::read(fixture().join(f)).unwrap();
                    let listed_sha = f.ends_with(".safetensors").then(|| sha256(&bytes));
                    let served = Served {
                        listed_size: bytes.len() as u64,
                        listed_sha,
                        bytes,
                    };
                    (f.to_string(), served)
                })
                .collect()
        }

        fn listing(repo: &HashMap<String, Served>, dir: &str) -> String {
            let mut entries: Vec<serde_json::Value> = Vec::new();
            for (path, f) in repo {
                let parent = path.rsplit_once('/').map_or("", |(d, _)| d);
                if parent != dir {
                    continue;
                }
                let mut e =
                    serde_json::json!({"type": "file", "path": path, "size": f.listed_size});
                if let Some(sha) = &f.listed_sha {
                    e["lfs"] = serde_json::json!({"size": f.listed_size, "oid": sha});
                }
                entries.push(e);
            }
            if dir.is_empty() {
                entries.push(serde_json::json!({"type": "directory", "path": "adapter"}));
            }
            serde_json::Value::Array(entries).to_string()
        }

        fn respond(mut stream: TcpStream, repo: &HashMap<String, Served>) {
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut first = String::new();
            if reader.read_line(&mut first).unwrap_or(0) == 0 {
                return;
            }
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" {
                    break;
                }
            }
            let path = first.split_whitespace().nth(1).unwrap_or("/");
            let tree = format!("/api/models/{REPO}/tree/main");
            let resolve = format!("/{REPO}/resolve/main/");
            let body: Option<Vec<u8>> = if path == tree {
                Some(listing(repo, "").into_bytes())
            } else if let Some(sub) = path.strip_prefix(&format!("{tree}/")) {
                Some(listing(repo, sub).into_bytes())
            } else if let Some(file) = path.strip_prefix(&resolve) {
                repo.get(file).map(|f| f.bytes.clone())
            } else {
                None
            };
            let head = match &body {
                Some(b) => format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    b.len()
                ),
                None => "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    .to_string(),
            };
            let _ = stream.write_all(head.as_bytes());
            if let Some(b) = body {
                let _ = stream.write_all(&b);
            }
            let _ = stream.flush();
        }

        /// Serve `repo` on a local port; returns the endpoint and a request counter.
        fn serve(repo: HashMap<String, Served>) -> (String, Arc<AtomicUsize>) {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let hits = Arc::new(AtomicUsize::new(0));
            let counter = Arc::clone(&hits);
            std::thread::spawn(move || {
                for stream in listener.incoming() {
                    let Ok(stream) = stream else {
                        break;
                    };
                    counter.fetch_add(1, Ordering::SeqCst);
                    respond(stream, &repo);
                }
            });
            (format!("http://{addr}"), hits)
        }

        /// An endpoint nothing listens on.
        fn dead_endpoint() -> String {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            drop(listener);
            format!("http://{addr}")
        }

        #[test]
        fn download_fetches_and_verifies_every_file() {
            let cache = tempfile::tempdir().unwrap();
            let (endpoint, _hits) = serve(fixture_repo());
            let client = HfClient::with_endpoint(&endpoint, cache.path().to_path_buf());
            let dir = JevRuntime::download_with(&client, REPO, false).expect("download");
            assert_eq!(dir, cache.path().join("org--jev"));
            for f in FIXTURE_FILES {
                assert_eq!(
                    std::fs::read(dir.join(f)).unwrap(),
                    std::fs::read(fixture().join(f)).unwrap(),
                    "{f}"
                );
            }
            JevRuntime::load_dir(&dir, &JevLoadOptions::default()).expect("load downloaded");
        }

        #[test]
        fn download_rejects_extra_files_that_fail_verification() {
            for (bad, expect) in [
                ("adapter/adapter_model.safetensors", "sha256"),
                ("calibration.json", "size mismatch"),
            ] {
                let cache = tempfile::tempdir().unwrap();
                let mut repo = fixture_repo();
                let f = repo.get_mut(bad).unwrap();
                if f.listed_sha.is_some() {
                    f.listed_sha = Some("0".repeat(64));
                } else {
                    f.listed_size += 7;
                }
                let (endpoint, _hits) = serve(repo);
                let client = HfClient::with_endpoint(&endpoint, cache.path().to_path_buf());
                let err = JevRuntime::download_with(&client, REPO, false)
                    .expect_err(bad)
                    .to_string();
                assert!(
                    err.contains(bad) && err.to_lowercase().contains(expect),
                    "{bad}: {err}"
                );
                assert!(
                    !cache.path().join("org--jev").join(bad).exists(),
                    "{bad} was promoted into the cache"
                );
            }
        }

        #[test]
        fn download_requires_every_extra_file_in_listing() {
            let cache = tempfile::tempdir().unwrap();
            let mut repo = fixture_repo();
            repo.remove("judge_config.json");
            let (endpoint, _hits) = serve(repo);
            let client = HfClient::with_endpoint(&endpoint, cache.path().to_path_buf());
            let err = JevRuntime::download_with(&client, REPO, false)
                .expect_err("missing judge_config.json")
                .to_string();
            assert!(err.contains("judge_config.json"), "{err}");
        }

        #[test]
        fn cached_checkpoint_starts_without_network() {
            let cache = tempfile::tempdir().unwrap();
            copy_fixture_to(&cache.path().join("org--jev"));
            // A live stub that counts requests: none may arrive.
            let (endpoint, hits) = serve(fixture_repo());
            let client = HfClient::with_endpoint(&endpoint, cache.path().to_path_buf());
            let dir = JevRuntime::download_with(&client, REPO, false).expect("cached");
            assert_eq!(dir, cache.path().join("org--jev"));
            assert_eq!(
                hits.load(Ordering::SeqCst),
                0,
                "cached start touched the network"
            );
            // And with no network at all.
            let client = HfClient::with_endpoint(&dead_endpoint(), cache.path().to_path_buf());
            JevRuntime::download_with(&client, REPO, false).expect("offline");
        }

        #[test]
        fn listing_failure_with_incomplete_cache_explains_both() {
            let cache = tempfile::tempdir().unwrap();
            copy_fixture_to(&cache.path().join("org--jev"));
            std::fs::remove_file(cache.path().join("org--jev/calibration.json")).unwrap();
            let client = HfClient::with_endpoint(&dead_endpoint(), cache.path().to_path_buf());
            let err = JevRuntime::download_with(&client, REPO, false)
                .expect_err("offline with incomplete cache")
                .to_string();
            assert!(
                err.contains("listing") && err.contains("calibration.json"),
                "{err}"
            );
        }
    }
}
