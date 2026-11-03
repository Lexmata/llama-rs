//! `JevRuntime`: load a JEV checkpoint (base + PEFT LoRA + decision head),
//! optionally downloading it from Hugging Face, and answer SystemOne requests.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use indexmap::IndexMap;

use super::JevError;
use super::answer::build_answer;
use super::head::DecisionHead;
use super::prompt::{Kind, MAX_PROMPT_TOKENS, encode_prompt, render_question, render_state};
use super::protocol::{SystemOneRequest, SystemOneResponse, Usage};
use crate::backend::Backend;
use crate::backend::cpu::CpuBackend;
use crate::model::lora_merge::{LoraMergedSource, PeftLora};
use crate::model::{LlamaModel, Model, ModelSource, build_llama_model};
use crate::safetensors::{SafeTensorsFile, SafeTensorsLoader};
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

/// Number of score levels the head was trained on.
const MODEL_SCORE_LEVELS: usize = 6;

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
    /// Maximum sequence length the inference context is sized for (at least
    /// `MAX_PROMPT_TOKENS`; loading fails below that).
    pub max_seq_len: usize,
}

impl Default for JevLoadOptions {
    fn default() -> Self {
        Self {
            use_gpu: false,
            max_seq_len: 2048,
        }
    }
}

/// CPU encoder: the merged backbone with a fresh context per call.
struct CpuEncoder {
    model: LlamaModel,
    backend: Arc<dyn Backend>,
    max_seq_len: usize,
}

impl LastHidden for CpuEncoder {
    fn last_hidden(&mut self, tokens: &[u32]) -> Result<Vec<f32>, JevError> {
        check_prompt(tokens, self.max_seq_len)?;
        let mut ctx = self.model.create_context(Arc::clone(&self.backend));
        let hidden = self
            .model
            .hidden_states(tokens, &mut ctx)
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
    let model =
        build_llama_model(merged).map_err(|e| load_err(format!("building merged model: {e}")))?;
    Ok(Box::new(CpuEncoder {
        model,
        backend: Arc::new(CpuBackend::new()),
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
    let name = if name.is_empty() { "jev" } else { name };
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

/// Fail with a load error naming the first required file missing from `dir`.
fn check_required_files(dir: &Path) -> Result<(), JevError> {
    if !dir.join("model.safetensors").is_file()
        && !dir.join("model.safetensors.index.json").is_file()
    {
        return Err(load_err(format!(
            "{}: missing model.safetensors or model.safetensors.index.json",
            dir.display()
        )));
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

/// Number of `lora_A` tensors in the adapter file (one per LoRA pair).
fn adapter_pair_count(path: &Path) -> Result<usize, JevError> {
    let file = SafeTensorsFile::open(path)
        .map_err(|e| load_err(format!("adapter/adapter_model.safetensors: {e}")))?;
    Ok(file
        .tensor_names()
        .filter(|n| n.contains(".lora_A."))
        .count())
}

impl JevRuntime {
    /// Resolve `source` to a local checkpoint directory.
    ///
    /// An existing directory is returned as is. Anything else is treated as a
    /// Hugging Face repo id: the SafeTensors bundle and [`JEV_EXTRA_FILES`]
    /// are downloaded into the cache (reusing cached files).
    pub fn resolve_source(source: &str) -> Result<PathBuf, JevError> {
        let path = Path::new(source);
        if path.is_dir() {
            return Ok(path.to_path_buf());
        }
        Self::download(source)
    }

    #[cfg(feature = "huggingface")]
    fn download(source: &str) -> Result<PathBuf, JevError> {
        use crate::huggingface::HfClient;

        let repo = HfClient::parse_repo_id(source).map_err(|e| {
            load_err(format!(
                "{source} is neither a directory nor a Hugging Face repo id: {e}"
            ))
        })?;
        let client = HfClient::new();
        tracing::info!(repo = %repo, "downloading JEV checkpoint");
        let dir = client
            .download_safetensors_bundle(&repo, false)
            .map_err(|e| load_err(format!("downloading {repo}: {e}")))?;
        for file in JEV_EXTRA_FILES {
            tracing::info!(repo = %repo, file, "downloading JEV file");
            client
                .download_file(&repo, file, false)
                .map_err(|e| load_err(format!("downloading {repo}/{file}: {e}")))?;
        }
        Ok(dir)
    }

    #[cfg(not(feature = "huggingface"))]
    fn download(source: &str) -> Result<PathBuf, JevError> {
        Err(load_err(format!(
            "{source} is not a directory, and Hugging Face downloads need the `huggingface` feature"
        )))
    }

    /// Resolve `source` (directory or HF repo id) and load it.
    pub fn load(source: &str, opts: &JevLoadOptions) -> Result<Self, JevError> {
        let dir = Self::resolve_source(source)?;
        let mut rt = Self::load_dir(&dir, opts)?;
        rt.model_id = model_id_for(source);
        Ok(rt)
    }

    /// Load a checkpoint directory: base weights, `adapter/`, head files and tokenizer.
    pub fn load_dir(dir: &Path, opts: &JevLoadOptions) -> Result<Self, JevError> {
        if opts.max_seq_len < MAX_PROMPT_TOKENS {
            return Err(load_err(format!(
                "max_seq_len {} is below the prompt cap of {MAX_PROMPT_TOKENS} tokens",
                opts.max_seq_len
            )));
        }
        let start = Instant::now();
        check_required_files(dir)?;

        let mut loader =
            SafeTensorsLoader::load(dir).map_err(|e| load_err(format!("base model: {e}")))?;
        let max_seq_len = loader.config().max_seq_len.min(opts.max_seq_len);
        loader.config_mut().max_seq_len = max_seq_len;
        let hidden_size = loader.config().hidden_size;

        let adapter_dir = dir.join("adapter");
        let lora = PeftLora::load(&adapter_dir, loader.architecture())
            .map_err(|e| load_err(format!("adapter: {e}")))?;
        let pairs = adapter_pair_count(&adapter_dir.join("adapter_model.safetensors"))?;
        if lora.len() != pairs {
            return Err(load_err(format!(
                "adapter: merged {} targets but adapter_model.safetensors has {pairs} LoRA pairs",
                lora.len()
            )));
        }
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

        let model_id = model_id_for(&dir.to_string_lossy());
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
        })
    }

    /// Model id reported in responses.
    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    /// Answer every question in `req`, one forward pass per question.
    pub fn decide(&mut self, req: &SystemOneRequest) -> Result<SystemOneResponse, JevError> {
        let start = Instant::now();
        let state = render_state(req);
        let mut answers = IndexMap::with_capacity(req.questions.len());
        let mut input_tokens = 0u64;
        for (name, question) in &req.questions {
            let rq = render_question(question);
            let tokens = encode_prompt(&self.tokenizer, name, &rq, &state)?;
            input_tokens += tokens.len() as u64;
            let hidden = self.encoder.last_hidden(&tokens)?;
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
