//! Model loader for GGUF files
//!
//! This module provides functionality to load model weights from GGUF files
//! and construct model instances.

use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock};

use crate::gguf::{GgufData, GgufFile, MetadataValue};
use crate::tensor::{DType, Tensor};

use super::Architecture;
use super::bert::{BertLayer, BertModel};
use super::config::{
    ActivationType, DeepSeekMoeConfig, DsaConfig, ModelConfig, QsaConfig, Qwen4ExpConfig,
    RopeConfig, RopeScalingType, RopeType, ScoringFunc, TopkMethod, hunyuan_ntk_alpha_freq_base,
};
use super::deepseek::tensor_to_f32;
use super::deepseek_moe::DeepSeekMoeLayer;
use super::deltanet::{BetaAlphaProjection, DeltaNetConfig, DeltaNetGateActivation, DeltaNetLayer};
use super::error::{ModelError, ModelResult};
use super::hf_config::HfConfig;
use super::layers::{
    Attention, AttentionLayer, FeedForward, FfnLayer, LayerNorm, Linear, NoGateFeedForward,
    NormLayer, RMSNorm, TransformerLayer,
};
use super::llama::LlamaModel;
use super::mamba::{MambaConfig, MambaLayer};
use super::mamba2::{Mamba2Config, Mamba2Layer};
use super::moe::{ExpertBank, MoeConfig, MoeExpert, MoeLayer, MoeRouter};
use super::streaming::{ExpertStore, StreamingConfig, TensorSpec, WeightSource};

/// Trait for model weight sources (GGUF, ONNX, SafeTensors).
///
/// Implementors provide tensor loading and config access.
/// The shared model assembly functions use this trait to load weights
/// from any supported format.
pub trait ModelSource {
    /// Get parsed model configuration.
    fn config(&self) -> &ModelConfig;

    /// Get mutable reference to model configuration.
    fn config_mut(&mut self) -> &mut ModelConfig;

    /// Get detected architecture.
    fn architecture(&self) -> Architecture;

    /// Load a tensor by internal name (e.g., "blk.0.attn_q.weight").
    fn load_tensor(&self, name: &str) -> ModelResult<Tensor>;

    /// Try to load a tensor (None if not found).
    /// Load `name` if the checkpoint has it.
    ///
    /// `Ok(None)` means the tensor is genuinely absent -- the question this
    /// method exists to ask. `Err` means it is present but could not be
    /// decoded (damaged block-scale companion, foreign FP8 scheme, shape
    /// mismatch). Those must not collapse into `None`: callers read `None`
    /// as "the checkpoint does not have this" and silently build a
    /// different model, degrading a DSA indexer to dense attention or
    /// reporting a missing tensor the checkpoint never lacked.
    fn try_load_tensor(&self, name: &str) -> ModelResult<Option<Tensor>>;

    /// Whether the checkpoint has `name`, without reading its data.
    ///
    /// The default loads the tensor and drops it, which is correct but
    /// costly; sources that can answer from a header or index override it.
    /// Like [`ModelSource::try_load_tensor`], `Err` means the question could
    /// not be answered, never "absent".
    fn has_tensor(&self, name: &str) -> ModelResult<bool> {
        Ok(self.try_load_tensor(name)?.is_some())
    }

    /// Streaming configuration for this source. Defaults to a disabled
    /// static config; formats that don't support streaming never need to
    /// override this.
    fn streaming_config(&self) -> &StreamingConfig {
        static DISABLED: LazyLock<StreamingConfig> = LazyLock::new(StreamingConfig::default);
        &DISABLED
    }

    /// The expert store backing this source, if streaming was enabled via
    /// `ModelLoader::set_streaming`. Defaults to `None`.
    fn expert_store(&self) -> Option<Arc<ExpertStore>> {
        None
    }

    /// Try to resolve a lazy `TensorSpec` for `name` without materializing
    /// the tensor. Defaults to `None`; only sources with a retained mmap
    /// (currently GGUF) can implement this.
    fn try_tensor_spec(&self, _name: &str) -> Option<TensorSpec> {
        None
    }

    /// Per-expert lazy handle for sources that store experts as separate
    /// tensors (SafeTensors/HF layout) instead of fused 3D blobs (GGUF).
    /// Default: not supported.
    fn try_per_expert_spec(
        &self,
        _layer_idx: usize,
        _expert_idx: usize,
        _proj: crate::model::streaming::ExpertProj,
    ) -> Option<TensorSpec> {
        None
    }

    /// The retained GGUF mapping, for tensors that must stay mmap-backed
    /// rather than be copied into RAM (Qwen4Exp's `per_layer_token_embd`).
    /// Defaults to `None`; only GGUF sources can return one.
    fn gguf(&self) -> Option<Arc<GgufFile>> {
        None
    }
}

/// Ceilings for DSA "lightning indexer" geometry, shared by the
/// DeepSeek-V4 (`parse_v4_attn`), GLM-MoE-DSA and Qwen4Exp
/// (`parse_qwen4exp_config`) paths. These size per-layer
/// `[max_seq_len, index_head_dim]` selection buffers, so unbounded
/// metadata values let a crafted file request an arbitrarily large
/// allocation (CWE-789). Real checkpoints ship `index_head_dim: 128` /
/// `index_n_heads: 32`; these ceilings give an 8x/128x margin over that.
const MAX_INDEX_HEAD_DIM: usize = 1024;
const MAX_INDEX_N_HEADS: usize = 4096;
/// Ceiling for `attention.indexer.top_k`, used by the DeepSeek-V4 and
/// Qwen4Exp paths (the GLM path checks only `top_k != 0`, so this stays out
/// of the pair above).
const MAX_INDEX_TOP_K: usize = 65536;
/// Anti-absurdity ceiling for `hyper_connection.count` (real checkpoints: 4
/// for DeepSeek-V4 and 4 for Qwen4Exp). The count multiplies the residual
/// width of every layer (`count * n_embd`), so an unbounded value lets a
/// crafted file request an arbitrarily large allocation (CWE-789).
const MAX_MHC_MULT: usize = 64;
/// Anti-absurdity ceiling for Qwen4Exp's `hyper_connection.low_rank`
/// bottleneck (the released checkpoint uses 320). It sizes a
/// `[count * n_embd, low_rank]` projection; the bound is deliberately far
/// above any real checkpoint so it only rejects absurd metadata (CWE-789).
const MAX_HC_LOW_RANK: usize = 8192;
/// Ceiling for PLE's n-gram length. It multiplies the head count, which
/// sizes a `[n_head * n_tokens]` gather buffer, so an unbounded value would
/// let a crafted file request an arbitrarily large allocation (CWE-789).
const MAX_PLE_NGRAM: usize = 16;
/// Ceiling for the derived PLE head count
/// `(ngram_size - 1) * heads_per_ngram`. Same allocation rationale as
/// [`MAX_PLE_NGRAM`]; real checkpoints are two orders of magnitude below this.
const MAX_PLE_HEADS: usize = 4096;

/// Validated PLE hash geometry. Zeroed when no layer uses PLE, so a
/// non-PLE `qwen4exp` file leaves the fields inert.
#[derive(Default)]
struct PleGeometry {
    ngram_size: usize,
    heads_per_ngram: usize,
    conv_kernel: usize,
    layer_multipliers: Vec<u64>,
    head_offsets: Vec<u32>,
    head_vocab_sizes: Vec<u32>,
    eos_token_id: u32,
    head_dim: usize,
}
/// Generous slack for spare trailing schedule entries past the layer
/// count: schedules longer than `num_layers + slack` are rejected before
/// copying (M2), instead of being materialized twice and warned about.
const MAX_SCHEDULE_SLACK: usize = 1024;

/// Resolve the `deepseek4` GGUF arch string to its runtime architecture.
///
/// V4.1 reuses the `deepseek4` arch string, so the base mapping alone
/// cannot tell them apart: promote to `DeepSeekV41` iff the base maps to
/// `DeepSeekV4` AND the schedule discriminator fires. This is the single
/// promotion point shared by the loader and the engine's refusal site —
/// both must call this rather than re-implementing the two-step check,
/// or the two sites drift again (R5).
pub(crate) fn resolve_deepseek4_arch(data: &GgufData, arch_str: &str) -> Architecture {
    let base = Architecture::from_gguf_str(arch_str);
    if base == Architecture::DeepSeekV4 && detect_v41(data, arch_str) {
        Architecture::DeepSeekV41
    } else {
        base
    }
}

/// Normalize a V4.1 GGUF's metadata namespace: V4.1 GGUFs use the
/// `deepseek41` arch string with a `deepseek41.*` key namespace, while
/// the readers use `deepseek4.*`. Mirrors the namespace in place and
/// returns true when it was a known V4.1 arch spelling. Remove this
/// shim if/when every supported pack writes `deepseek4.*` keys.
pub(crate) fn normalize_v41_arch_keys(data: &mut GgufData, arch: &str) -> bool {
    if !arch.eq_ignore_ascii_case("deepseek41") {
        return false;
    }
    // `alias_key_prefix` never overwrites an existing target, so a pack
    // carrying both namespaces would silently keep the `deepseek4.*`
    // values. Count the source keys and warn when that conflict exists
    // rather than hiding it behind a partial mirror.
    let ds41_keys = data
        .metadata
        .keys()
        .filter(|k| k.starts_with("deepseek41."))
        .count();
    let ds4_present = data.metadata.keys().any(|k| k.starts_with("deepseek4."));
    let added = data.alias_key_prefix("deepseek41", "deepseek4");
    tracing::debug!(
        "normalize_v41_arch_keys: mirrored {added}/{ds41_keys} `deepseek41.*` keys onto `deepseek4.*`"
    );
    if ds4_present {
        tracing::warn!(
            "normalize_v41_arch_keys: GGUF carries both `deepseek41.*` and `deepseek4.*` keys; \
             existing `deepseek4.*` values win, so only {added} of {ds41_keys} `deepseek41.*` key(s) were mirrored"
        );
    }
    true
}

/// V4.1 discriminator: V4.1 GGUFs reuse arch `deepseek4`, so the
/// per-layer schedule decides. V4 uses only `{0,4,128}`; any `1` or `2`
/// means V4.1 (ratios 1 = Reuse-group, 2 = compressing layer).
///
/// Only the first `block_count` entries participate: the parser
/// validates and keeps exactly those, so a trailing spare `1`/`2` past
/// the layer count must not promote an otherwise-V4 file (H1). Absurdly
/// overlong schedules (`len > num_layers + slack`) return false here;
/// the parser rejects them loudly later (M2).
///
/// Some V4.1 packers (verified: apetersson MixedQ2, SHA256-clean) write a
/// single-element `[0]` placeholder schedule, so the schedule alone
/// cannot promote their files. Their files instead carry packer `v41.*`
/// informational keys (`v41.source_repo`, `v41.engram`, …) that no V4
/// file has — presence of any `v41.*` key also promotes. A V4 file has
/// neither signal and keeps loading as V4.
pub(crate) fn detect_v41(data: &GgufData, arch: &str) -> bool {
    let ratios_key = format!("{arch}.attention.compress_ratios");
    let raw = match data.metadata.get(&ratios_key) {
        Some(v) => v,
        None => return has_v41_pack_keys(data),
    };
    let num_layers = data
        .get_u32(&format!("{arch}.block_count"))
        .map(|v| v as usize)
        .unwrap_or(usize::MAX);
    let raw_len = match raw {
        MetadataValue::Array(arr) => arr.values.len(),
        _ => 1,
    };
    if raw_len > num_layers.saturating_add(MAX_SCHEDULE_SLACK) {
        return false;
    }
    // Strict element check mirroring `parse_v41_attn` (the shared
    // `get_u32_array` coerces Uint64/Int32 via `as u32`, so a crafted
    // wrapping value could promote-then-reject): accept only Uint32 /
    // non-negative Int32 / fitting Uint64, return false on any malformed
    // element (the parser rejects loudly later).
    let ratios = match validate_u32_entries(&ratios_key, raw) {
        Ok(v) => v,
        // Malformed schedule: the parser rejects loudly later, but pack
        // keys still identify the family so the error names V4.1, not V4.
        Err(_) => return has_v41_pack_keys(data),
    };
    ratios
        .into_iter()
        .take(num_layers)
        .any(|r| r == 1 || r == 2)
        || has_v41_pack_keys(data)
}

/// Packer `v41.*` informational keys (`v41.source_repo`, `v41.engram`,
/// …): no V4 file carries them. Verified present on the apetersson
/// MixedQ2 artifact whose schedule is a single-element `[0]`
/// placeholder, so the schedule alone cannot promote it.
fn has_v41_pack_keys(data: &GgufData) -> bool {
    data.metadata.keys().any(|k| k.starts_with("v41."))
}

/// Strict per-element u32 check shared by the V41 schedule and id-list
/// readers (H2a): the shared `get_u32_array` coerces Uint64/Int32 entries
/// via `as u32` (wrapping on overflow — `Int32(-1)` becomes `u32::MAX`),
/// which would silently corrupt a schedule or accept a bogus layer id.
/// Accept only Uint32 / non-negative Int32 / fitting Uint64; anything
/// else (including scalar mistypes) is `InvalidMetadata` naming `key`
/// and the element index.
fn validate_u32_entries(key: &str, raw: &MetadataValue) -> ModelResult<Vec<u32>> {
    match raw {
        MetadataValue::Array(arr) => arr
            .values
            .iter()
            .enumerate()
            .map(|(i, v)| match v {
                MetadataValue::Uint32(x) => Ok(*x),
                MetadataValue::Int32(x) if *x >= 0 => Ok(*x as u32),
                MetadataValue::Uint64(x) if *x <= u32::MAX as u64 => Ok(*x as u32),
                _ => Err(ModelError::InvalidMetadata {
                    key: key.to_owned(),
                    message: format!("{key}[{i}] = {v:?} is not a Uint32 entry"),
                }),
            })
            .collect(),
        MetadataValue::Uint32(x) => Ok(vec![*x]),
        _ => Err(ModelError::InvalidMetadata {
            key: key.to_owned(),
            message: "expected a Uint32 scalar or array of Uint32 entries".into(),
        }),
    }
}

/// V41 sidecar: the sibling `config.json` parsed via the shared
/// [`HfConfig::from_json`] (so `text_config` flattening is reused, not
/// reimplemented), plus the path it was read from for loud warnings.
///
/// Fallback-only: GGUF-present-and-valid keys always win (see the
/// `req_*` readers below); the sidecar only fills keys the GGUF lacks,
/// except the short-schedule placeholder rule in `parse_v41_schedule`.
pub(crate) struct V41Sidecar {
    /// Where the sidecar was found, named in every fallback warning.
    pub(crate) path: PathBuf,
    /// Parsed sidecar (V41 fields only; the rest is ignored here).
    pub(crate) hf: HfConfig,
}

/// Locate the V41 sidecar: `config.json` next to the loaded GGUF shard
/// file (or inside the directory, when a directory was opened).
/// `None` when absent — the V41 path then keeps its existing
/// `MissingMetadata` errors. A present-but-unparsable file warns loudly
/// and is treated as absent (never a silent misload, never a hard load
/// error for a file the GGUF alone might not need).
pub(crate) fn load_v41_sidecar(gguf_path: &Path) -> Option<V41Sidecar> {
    let dir = if gguf_path.is_dir() {
        gguf_path.to_path_buf()
    } else {
        gguf_path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."))
    };
    let path = dir.join("config.json");
    let raw = match std::fs::read_to_string(&path) {
        Ok(s) => s,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return None,
        Err(e) => {
            tracing::warn!(
                "V41 sidecar {} unreadable ({e}); ignoring — absent GGUF keys stay MissingMetadata",
                path.display()
            );
            return None;
        }
    };
    match HfConfig::from_json(&raw) {
        Ok(hf) => Some(V41Sidecar { path, hf }),
        Err(e) => {
            tracing::warn!(
                "V41 sidecar {} unparsable ({e}); ignoring — absent GGUF keys stay MissingMetadata",
                path.display()
            );
            None
        }
    }
}

/// Required-u32 reader for V41 metadata: absent is `MissingMetadata`,
/// present-but-wrong-typed is `InvalidMetadata`. `fallback` (a sidecar
/// value) is used iff the GGUF key is absent — never an override, and
/// never consulted for a present-but-corrupt key.
fn req_u32(data: &GgufData, arch: &str, suffix: &str, fallback: Option<u32>) -> ModelResult<u32> {
    let key = format!("{arch}.{suffix}");
    match data.get_u32(&key) {
        Some(v) => Ok(v),
        None if data.metadata.contains_key(&key) => Err(ModelError::InvalidMetadata {
            key,
            message: "expected a Uint32 value".into(),
        }),
        None => match fallback {
            Some(v) => Ok(v),
            None => Err(ModelError::MissingMetadata(key)),
        },
    }
}

/// Required-f32 reader for V41 metadata (tolerates numeric strings, like
/// the rest of the loader): absent is `MissingMetadata`,
/// present-but-unparseable is `InvalidMetadata`. `fallback` (a sidecar
/// value) is used iff the GGUF key is absent.
fn req_f32(data: &GgufData, arch: &str, suffix: &str, fallback: Option<f32>) -> ModelResult<f32> {
    let key = format!("{arch}.{suffix}");
    match data.get_f32_lossy(&key) {
        Some(v) => Ok(v),
        None if data.metadata.contains_key(&key) => Err(ModelError::InvalidMetadata {
            key,
            message: "expected a Float32 (or numeric string) value".into(),
        }),
        None => match fallback {
            Some(v) => Ok(v),
            None => Err(ModelError::MissingMetadata(key)),
        },
    }
}

/// Checked `usize` (sidecar JSON) → `u32` (GGUF-shaped reader)
/// conversion: an overflowing sidecar value is `InvalidMetadata` naming
/// the GGUF key it backs, never a silent `as`-truncation (a hostile
/// `index_n_heads: 2^32 + 32` must not become a valid-looking 32).
fn sc_u32(arch: &str, suffix: &str, value: Option<usize>) -> ModelResult<Option<u32>> {
    value
        .map(|v| {
            u32::try_from(v).map_err(|_| ModelError::InvalidMetadata {
                key: format!("{arch}.{suffix}"),
                message: format!("sidecar value {v} does not fit in a Uint32"),
            })
        })
        .transpose()
}

/// V41 expert-FFN length fallback.
///
/// The staged V41 GGUF carries `{arch}.feed_forward_length` (= 2304,
/// SHA-verified in shard-1 metadata) and no
/// `{arch}.expert_feed_forward_length`, so the shared MoE read below yields
/// 0 and `build_deepseek_v41_model` refuses the load before any token.
/// Controller ruling (binding): V41 is always MoE with no dense FFN, so
/// resolve `expert_intermediate_size` as GGUF `expert_feed_forward_length`
/// (nonzero wins) → GGUF `feed_forward_length` → sidecar
/// `moe_intermediate_size` → loud error, never a silent 0.
///
/// The GGUF `expert_feed_forward_length` value wins when nonzero (it was
/// already read by the shared line); this fallback only fires on 0, so
/// files that load today resolve byte-identically.
///
/// Present-but-unparseable GGUF keys are `InvalidMetadata` (the same
/// present-vs-absent rule as `req_u32`): falling back past corruption
/// would mask a damaged file. Absent-everywhere is `MissingMetadata`
/// naming all three keys.
pub(crate) fn resolve_v41_expert_ffn(
    data: &GgufData,
    arch: &str,
    expert_ffn: usize,
    sidecar: Option<&V41Sidecar>,
) -> ModelResult<usize> {
    if expert_ffn != 0 {
        return Ok(expert_ffn);
    }
    let ffn_key = format!("{arch}.feed_forward_length");
    if let Some(v) = data.get_u32(&ffn_key) {
        if v != 0 {
            tracing::warn!(
                "{arch}.expert_feed_forward_length absent; using {ffn_key} ({v}) as the V41 expert FFN length"
            );
            return Ok(v as usize);
        }
        // Present-but-zero: not a usable width; fall through to the
        // sidecar (absent-everywhere still errors loudly below).
    } else if data.metadata.contains_key(&ffn_key) {
        return Err(ModelError::InvalidMetadata {
            key: ffn_key,
            message: "expected a Uint32 value".into(),
        });
    }
    if let Some(m) = sidecar.and_then(|s| s.hf.moe_intermediate_size)
        && m != 0
    {
        tracing::warn!(
            "{arch}.expert_feed_forward_length and {ffn_key} absent; using sidecar {} moe_intermediate_size ({m}) as the V41 expert FFN length",
            sidecar
                .map(|s| s.path.display().to_string())
                .unwrap_or_default(),
        );
        return Ok(m);
    }
    Err(ModelError::MissingMetadata(format!(
        "{arch}.expert_feed_forward_length (V41 expert FFN length: {ffn_key} absent and sidecar moe_intermediate_size absent)"
    )))
}

/// Required layer-id-list reader for V41 metadata (H2b): strict element
/// re-check (no wrapping coercions), plus a length bound (`len <=
/// num_layers` — a 100M-entry array must not be materialized) and a
/// range check (every id `< num_layers` — `Int32(-1)` must not become
/// `u32::MAX`). Absent is `MissingMetadata`, anything malformed is
/// `InvalidMetadata`. `fallback` (a sidecar list) is used iff the GGUF
/// key is absent, and runs the same length/range checks.
fn req_arr(
    data: &GgufData,
    arch: &str,
    suffix: &str,
    num_layers: usize,
    fallback: Option<Vec<u32>>,
) -> ModelResult<Vec<u32>> {
    let key = format!("{arch}.{suffix}");
    let vals = match data.metadata.get(&key) {
        Some(raw) => validate_u32_entries(&key, raw)?,
        None => match fallback {
            Some(v) => v,
            None => return Err(ModelError::MissingMetadata(key)),
        },
    };
    if vals.len() > num_layers {
        return Err(ModelError::InvalidMetadata {
            key: key.clone(),
            message: format!("{key} len {} > num_layers {num_layers}", vals.len()),
        });
    }
    if let Some((i, v)) = vals
        .iter()
        .enumerate()
        .find(|(_, v)| (**v as usize) >= num_layers)
    {
        return Err(ModelError::InvalidMetadata {
            key: key.clone(),
            message: format!("{key}[{i}] = {v} is not a layer id below num_layers {num_layers}"),
        });
    }
    Ok(vals)
}

/// Ceilings for the V41 candidate-pool geometry (M1): these size
/// per-layer selection buffers, so unbounded metadata would let a
/// crafted file request an arbitrarily large allocation.
const MAX_CANDIDATE_TOPK_BLOCKS: usize = 65536;
const MAX_CANDIDATE_BLOCK_SIZE: usize = 1024;

/// V41 per-layer schedule: `compress_ratios` must cover every layer
/// (`len >= num_layers`) with entries in `{0, 1, 2}`.
/// A missing schedule is `MissingMetadata` — the per-layer mode is
/// unknowable without it, the same rationale as V4; a present-but-
/// wrong-typed value is `InvalidMetadata`. Absurdly overlong schedules
/// (`len > num_layers + slack`) are rejected before copying (M2).
///
/// Sidecar: an absent GGUF schedule falls back to the sidecar schedule
/// (absent there too keeps `MissingMetadata`); a present-but-short GGUF
/// schedule (the `[0]` placeholder the published GGUFs carry instead of
/// the real schedule) prefers a full sidecar schedule with a loud warn
/// naming the file. A present-but-corrupt GGUF schedule never falls
/// back — that would mask file corruption.
fn parse_v41_schedule(
    data: &GgufData,
    arch: &str,
    num_layers: usize,
    sidecar: Option<&V41Sidecar>,
) -> ModelResult<Vec<u32>> {
    let ratios_key = format!("{arch}.attention.compress_ratios");
    let Some(raw) = data.metadata.get(&ratios_key) else {
        if let Some(sched) = sidecar.and_then(|s| s.hf.compress_ratios.clone()) {
            let sched = check_v41_sidecar_schedule(&ratios_key, sched, num_layers, sidecar)?;
            tracing::warn!(
                "{ratios_key} absent from GGUF metadata; using sidecar {} schedule (len {})",
                sidecar
                    .map(|s| s.path.display().to_string())
                    .unwrap_or_default(),
                sched.len(),
            );
            return Ok(sched);
        }
        return Err(ModelError::MissingMetadata(ratios_key));
    };
    if let MetadataValue::Array(arr) = raw
        && arr.values.len() > num_layers.saturating_add(MAX_SCHEDULE_SLACK)
    {
        return Err(ModelError::InvalidMetadata {
            key: ratios_key.clone(),
            message: format!(
                "compress_ratios len {} exceeds num_layers {num_layers} + {MAX_SCHEDULE_SLACK} slack",
                arr.values.len()
            ),
        });
    }
    let ratios = validate_u32_entries(&ratios_key, raw)?;
    if ratios.len() < num_layers {
        if let Some(sched) = sidecar.and_then(|s| s.hf.compress_ratios.clone())
            && sched.len() >= num_layers
        {
            let sched = check_v41_sidecar_schedule(&ratios_key, sched, num_layers, sidecar)?;
            tracing::warn!(
                "{ratios_key} len {} < num_layers {num_layers} (placeholder); using sidecar {} schedule instead",
                ratios.len(),
                sidecar
                    .map(|s| s.path.display().to_string())
                    .unwrap_or_default(),
            );
            return Ok(sched);
        }
        return Err(ModelError::InvalidMetadata {
            key: ratios_key,
            message: format!(
                "compress_ratios len {} < num_layers {num_layers}",
                ratios.len()
            ),
        });
    }
    for (i, &r) in ratios.iter().enumerate().take(num_layers) {
        if r != 0 && r != 1 && r != 2 {
            return Err(ModelError::InvalidMetadata {
                key: ratios_key.clone(),
                message: format!("compress_ratios[{i}] = {r} (expected 0, 1, or 2)"),
            });
        }
    }
    Ok(ratios)
}

/// Validate a sidecar-sourced V41 schedule with the same strictness as
/// the GGUF path: absurdly overlong is rejected before use (M2), the
/// first `num_layers` entries must be in `{0, 1, 2}`, mildly overlong
/// warns (naming the sidecar file) and truncates — and the dropped
/// trailing entries must be all-zero padding, else `InvalidMetadata`
/// naming the first bad index/value (same rule as the GGUF path).
fn check_v41_sidecar_schedule(
    ratios_key: &str,
    sched: Vec<u32>,
    num_layers: usize,
    sidecar: Option<&V41Sidecar>,
) -> ModelResult<Vec<u32>> {
    if sched.len() > num_layers.saturating_add(MAX_SCHEDULE_SLACK) {
        return Err(ModelError::InvalidMetadata {
            key: ratios_key.to_owned(),
            message: format!(
                "compress_ratios len {} exceeds num_layers {num_layers} + {MAX_SCHEDULE_SLACK} slack",
                sched.len()
            ),
        });
    }
    if sched.len() < num_layers {
        return Err(ModelError::InvalidMetadata {
            key: ratios_key.to_owned(),
            message: format!(
                "compress_ratios len {} < num_layers {num_layers}",
                sched.len()
            ),
        });
    }
    for (i, &r) in sched.iter().enumerate().take(num_layers) {
        if r != 0 && r != 1 && r != 2 {
            return Err(ModelError::InvalidMetadata {
                key: ratios_key.to_owned(),
                message: format!("compress_ratios[{i}] = {r} (expected 0, 1, or 2)"),
            });
        }
    }
    if sched.len() > num_layers {
        if let Some((j, &v)) = sched
            .iter()
            .enumerate()
            .skip(num_layers)
            .find(|(_, v)| **v != 0)
        {
            return Err(ModelError::InvalidMetadata {
                key: ratios_key.to_owned(),
                message: format!(
                    "compress_ratios[{j}] = {v} (trailing entry past num_layers {num_layers} must be 0)"
                ),
            });
        }
        tracing::warn!(
            "sidecar {} compress_ratios len {} > num_layers {num_layers}; extra trailing entries ignored: {:?}",
            sidecar
                .map(|s| s.path.display().to_string())
                .unwrap_or_default(),
            sched.len(),
            &sched[num_layers..]
        );
    }
    Ok(sched.into_iter().take(num_layers).collect())
}

/// Validated V41 indexer + sharing geometry: everything between the
/// schedule and the grouped-O tail of `parse_v41_attn`.
struct V41IndexerParams {
    kv_source: Vec<u32>,
    index_source: Vec<u32>,
    candidate_source: u32,
    candidate_topk_blocks: usize,
    candidate_block_size: usize,
    index_n_heads: usize,
    index_head_dim: usize,
    index_top_k: usize,
    compress_rope_base: f32,
    engram_layer_ids: Vec<u32>,
    dspark_target_layers: Vec<u32>,
}

/// V41 sharing ids, candidate-pool geometry, indexer geometry, and the
/// compress-path rope base. Keeps the original field order so error
/// precedence is unchanged: sharing ids, candidate scalars, indexer,
/// rope base.
fn parse_v41_indexer(
    data: &GgufData,
    arch: &str,
    num_layers: usize,
    sidecar: Option<&V41Sidecar>,
) -> ModelResult<V41IndexerParams> {
    // Sidecar fallbacks, one per required key: used iff the GGUF key is
    // absent (see `req_*`). Names pinned by the real sidecar's
    // `text_config` — notably `index_n_heads`/`index_head_dim`/`index_topk`
    // and `compress_rope_theta`, which do not match the GGUF suffixes.
    let sc: Option<&HfConfig> = sidecar.map(|s| &s.hf);
    let kv_source = req_arr(
        data,
        arch,
        "attention.kv_source_layer_ids",
        num_layers,
        sc.and_then(|h| h.kv_source_layer_ids.clone()),
    )?;
    let index_source = req_arr(
        data,
        arch,
        "attention.index_source_layer_ids",
        num_layers,
        sc.and_then(|h| h.index_source_layer_ids.clone()),
    )?;
    let candidate_source = req_u32(
        data,
        arch,
        "attention.candidate_source_layer_id",
        sc.and_then(|h| h.candidate_source_layer_id),
    )?;
    let candidate_topk_blocks = req_u32(
        data,
        arch,
        "attention.candidate_topk_blocks",
        sc.and_then(|h| h.candidate_topk_blocks),
    )? as usize;
    let candidate_block_size = req_u32(
        data,
        arch,
        "attention.candidate_block_size",
        sc.and_then(|h| h.candidate_block_size),
    )? as usize;
    // Candidate-pool geometry must be nonzero and bounded (M1): it sizes
    // per-layer selection buffers.
    if candidate_topk_blocks == 0 || candidate_block_size == 0 {
        return Err(ModelError::InvalidMetadata {
            key: format!("{arch}.attention.candidate_topk_blocks"),
            message: format!(
                "candidate_topk_blocks {candidate_topk_blocks} and candidate_block_size \
                 {candidate_block_size} must both be nonzero"
            ),
        });
    }
    if candidate_topk_blocks > MAX_CANDIDATE_TOPK_BLOCKS {
        return Err(ModelError::InvalidMetadata {
            key: format!("{arch}.attention.candidate_topk_blocks"),
            message: format!(
                "candidate_topk_blocks {candidate_topk_blocks} exceeds supported maximum \
                 {MAX_CANDIDATE_TOPK_BLOCKS}"
            ),
        });
    }
    if candidate_block_size > MAX_CANDIDATE_BLOCK_SIZE {
        return Err(ModelError::InvalidMetadata {
            key: format!("{arch}.attention.candidate_block_size"),
            message: format!(
                "candidate_block_size {candidate_block_size} exceeds supported maximum \
                 {MAX_CANDIDATE_BLOCK_SIZE}"
            ),
        });
    }
    if candidate_topk_blocks
        .checked_mul(candidate_block_size)
        .is_none()
    {
        return Err(ModelError::InvalidMetadata {
            key: format!("{arch}.attention.candidate_topk_blocks"),
            message: format!(
                "candidate_topk_blocks {candidate_topk_blocks} * candidate_block_size \
                 {candidate_block_size} overflows"
            ),
        });
    }
    let engram_layer_ids = req_arr(
        data,
        arch,
        "attention.engram_layer_ids",
        num_layers,
        sc.and_then(|h| h.engram_layer_ids.clone()),
    )?;
    let dspark_target_layers = req_arr(
        data,
        arch,
        "attention.dspark_target_layer_ids",
        num_layers,
        sc.and_then(|h| h.dspark_target_layer_ids.clone()),
    )?;
    // Bound the indexer geometry the same way the V4/DSA indexer is
    // bounded: these size per-layer `[max_seq, dim]` selection buffers
    // (see the module-level MAX_INDEX_* ceilings shared with GlmMoeDsa).
    let index_n_heads = req_u32(
        data,
        arch,
        "attention.indexer.head_count",
        sc_u32(
            arch,
            "attention.indexer.head_count",
            sc.and_then(|h| h.index_n_heads),
        )?,
    )? as usize;
    let index_head_dim = req_u32(
        data,
        arch,
        "attention.indexer.key_length",
        sc_u32(
            arch,
            "attention.indexer.key_length",
            sc.and_then(|h| h.index_head_dim),
        )?,
    )? as usize;
    let index_top_k = req_u32(
        data,
        arch,
        "attention.indexer.top_k",
        sc_u32(
            arch,
            "attention.indexer.top_k",
            sc.and_then(|h| h.index_topk),
        )?,
    )? as usize;
    if index_head_dim > MAX_INDEX_HEAD_DIM || index_head_dim == 0 {
        return Err(ModelError::InvalidMetadata {
            key: format!("{arch}.attention.indexer.key_length"),
            message: format!("index_head_dim {index_head_dim} outside (0, {MAX_INDEX_HEAD_DIM}]"),
        });
    }
    if index_n_heads > MAX_INDEX_N_HEADS || index_n_heads == 0 {
        return Err(ModelError::InvalidMetadata {
            key: format!("{arch}.attention.indexer.head_count"),
            message: format!("index_n_heads {index_n_heads} outside (0, {MAX_INDEX_N_HEADS}]"),
        });
    }
    if index_top_k > MAX_INDEX_TOP_K || index_top_k == 0 {
        return Err(ModelError::InvalidMetadata {
            key: format!("{arch}.attention.indexer.top_k"),
            message: format!("index_top_k {index_top_k} outside (0, {MAX_INDEX_TOP_K}]"),
        });
    }
    let compress_rope_base = req_f32(
        data,
        arch,
        "attention.compress_rope_freq_base",
        sc.and_then(|h| h.compress_rope_theta),
    )?;
    if !compress_rope_base.is_finite() || compress_rope_base <= 0.0 {
        return Err(ModelError::InvalidMetadata {
            key: format!("{arch}.attention.compress_rope_freq_base"),
            message: format!("compress_rope_freq_base {compress_rope_base} must be finite and > 0"),
        });
    }
    Ok(V41IndexerParams {
        kv_source,
        index_source,
        candidate_source,
        candidate_topk_blocks,
        candidate_block_size,
        index_n_heads,
        index_head_dim,
        index_top_k,
        compress_rope_base,
        engram_layer_ids,
        dspark_target_layers,
    })
}

/// V41 grouped-O geometry: required on every V41 checkpoint (dense layers
/// need it too). Parsed last so schedule/indexer errors — which the
/// existing tests pin — keep firing first.
fn parse_v41_grouped_o(
    data: &GgufData,
    arch: &str,
    sidecar: Option<&V41Sidecar>,
) -> ModelResult<(usize, usize)> {
    let sc: Option<&HfConfig> = sidecar.map(|s| &s.hf);
    let o_groups = req_u32(
        data,
        arch,
        "attention.output_group_count",
        sc_u32(
            arch,
            "attention.output_group_count",
            sc.and_then(|h| h.o_groups),
        )?,
    )? as usize;
    let o_lora_rank = req_u32(
        data,
        arch,
        "attention.output_lora_rank",
        sc_u32(
            arch,
            "attention.output_lora_rank",
            sc.and_then(|h| h.o_lora_rank),
        )?,
    )? as usize;
    if o_groups == 0 || o_lora_rank == 0 {
        return Err(ModelError::InvalidMetadata {
            key: format!("{arch}.attention.output_group_count"),
            message: format!(
                "o_groups {o_groups} and o_lora_rank {o_lora_rank} must both be nonzero"
            ),
        });
    }
    // Anti-absurdity ceilings (real checkpoint: 8 / 1024): these size
    // the per-layer grouped-O projections, so unbounded metadata would
    // let a crafted file request an arbitrarily large allocation.
    const MAX_O_GROUPS: usize = 128;
    const MAX_O_LORA_RANK: usize = 8192;
    if o_groups > MAX_O_GROUPS {
        return Err(ModelError::InvalidMetadata {
            key: format!("{arch}.attention.output_group_count"),
            message: format!("o_groups {o_groups} exceeds supported maximum {MAX_O_GROUPS}"),
        });
    }
    if o_lora_rank > MAX_O_LORA_RANK {
        return Err(ModelError::InvalidMetadata {
            key: format!("{arch}.attention.output_lora_rank"),
            message: format!(
                "o_lora_rank {o_lora_rank} exceeds supported maximum {MAX_O_LORA_RANK}"
            ),
        });
    }
    Ok((o_groups, o_lora_rank))
}

/// Read DeepSeek-V4.1 CSA2 attention parameters.
///
/// Returns `None` for every other family (or, more precisely, for every
/// architecture that is not `DeepSeekV41`). When present: the schedule
/// must cover every layer (`len >= num_layers`) with
/// entries in `{0, 1, 2}` (`0` = dense, `1` = Reuse-group, `2` =
/// compressing layer). A missing schedule on a V41 arch is
/// `MissingMetadata` — the per-layer mode is unknowable without it, the
/// same rationale as V4; a present-but-wrong-typed value is
/// `InvalidMetadata`.
///
/// Sidecar (`parse_v41_attn_with_sidecar`): required keys absent from
/// GGUF metadata fall back to the sibling `config.json`; a successful
/// parse that used the sidecar warns once, naming the file and the keys.
///
/// Test-only shim: every non-test caller reaches the `with_sidecar`
/// variant through `parse_config_with_sidecar`, so this `None` wrapper
/// exists to keep the GGUF-only unit tests — which pin the no-sidecar
/// errors — calling the same shape they always have.
#[cfg(test)]
pub(crate) fn parse_v41_attn(
    data: &GgufData,
    arch: &str,
    architecture: &Architecture,
    num_layers: usize,
) -> ModelResult<Option<crate::model::V41AttnConfig>> {
    parse_v41_attn_with_sidecar(data, arch, architecture, num_layers, None)
}

/// Build a [`crate::model::V41AttnConfig`] from an [`HfConfig`] alone, for the
/// SafeTensors path where there is no GGUF metadata at all.
///
/// Deliberately reuses [`parse_v41_attn_with_sidecar`] against an EMPTY
/// `GgufData` rather than re-reading the fields here. Every V41 key already has
/// a sidecar fallback (see `parse_v41_schedule`, `parse_v41_indexer`,
/// `parse_v41_grouped_o`), so an empty GGUF makes the sidecar authoritative for
/// all of them — and the schedule/candidate/indexer/grouped-O validation stays
/// in exactly one place. Duplicating it would give the SafeTensors path its own
/// subtly different notion of a valid V4.1 config, which is how the two paths
/// would drift.
///
/// `arch` is the metadata namespace the (absent) GGUF keys would have used; it
/// only appears in error messages and fallback warnings.
///
/// # Errors
///
/// Returns the same `MissingMetadata` / `InvalidMetadata` errors the GGUF path
/// produces when a required field is absent from the config or fails
/// validation (bad ratios, short schedule, zero/oversize indexer or grouped-O
/// geometry, nonpositive rope base).
pub(crate) fn v41_attn_from_hf(
    hf: &HfConfig,
    num_layers: usize,
) -> ModelResult<Option<crate::model::V41AttnConfig>> {
    // An empty GGUF: no metadata, so every V41 key resolves through the
    // sidecar below. Constructed explicitly because `GgufData` has no
    // `Default` (it normally comes from a parsed file).
    let empty = GgufData {
        header: crate::gguf::GgufHeader {
            version: 3,
            tensor_count: 0,
            metadata_kv_count: 0,
        },
        metadata: std::collections::HashMap::new(),
        tensors: Vec::new(),
        data_offset: 0,
    };
    let sidecar = V41Sidecar {
        path: PathBuf::from("<config.json>"),
        hf: hf.clone(),
    };
    parse_v41_attn_with_sidecar(
        &empty,
        "deepseek41",
        &Architecture::DeepSeekV41,
        num_layers,
        Some(&sidecar),
    )
}

/// `parse_v41_attn` with an optional V41 sidecar (see [`V41Sidecar`]).
/// `ModelLoader::load` supplies the sibling `config.json` when one sits
/// next to the GGUF; pass `None` to keep strict GGUF-only semantics.
pub(crate) fn parse_v41_attn_with_sidecar(
    data: &GgufData,
    arch: &str,
    architecture: &Architecture,
    num_layers: usize,
    sidecar: Option<&V41Sidecar>,
) -> ModelResult<Option<crate::model::V41AttnConfig>> {
    if !matches!(architecture, Architecture::DeepSeekV41) {
        return Ok(None);
    }
    let ratios = parse_v41_schedule(data, arch, num_layers, sidecar)?;
    let indexer = parse_v41_indexer(data, arch, num_layers, sidecar)?;
    let (o_groups, o_lora_rank) = parse_v41_grouped_o(data, arch, sidecar)?;
    let V41IndexerParams {
        kv_source,
        index_source,
        candidate_source,
        candidate_topk_blocks,
        candidate_block_size,
        index_n_heads,
        index_head_dim,
        index_top_k,
        compress_rope_base,
        engram_layer_ids,
        dspark_target_layers,
    } = indexer;
    if ratios.len() > num_layers {
        // Overlong schedules are accepted with a warning, mirroring V4:
        // the real checkpoint may carry spare trailing entries past its
        // layer count. Those spares must be all-zero padding: a nonzero
        // trailing entry is a file bug the truncation would silently
        // amputate, so it refuses the load naming the first bad
        // index/value.
        let ratios_key = format!("{arch}.attention.compress_ratios");
        if let Some((j, &v)) = ratios
            .iter()
            .enumerate()
            .skip(num_layers)
            .find(|(_, v)| **v != 0)
        {
            return Err(ModelError::InvalidMetadata {
                key: ratios_key,
                message: format!(
                    "compress_ratios[{j}] = {v} (trailing entry past num_layers {num_layers} must be 0)"
                ),
            });
        }
        tracing::warn!(
            "compress_ratios len {} > num_layers {num_layers}; extra trailing entries ignored: {:?}",
            ratios.len(),
            &ratios[num_layers..]
        );
    }
    if let Some(sc) = sidecar {
        // One summary line for every non-schedule key filled from the
        // sidecar (the schedule warns at its own site, naming the file).
        // On a successful parse, GGUF-absent + sidecar-present ⟺ used:
        // GGUF-present keys always won, and absent-everywhere keys
        // already errored above.
        let used = v41_sidecar_used_suffixes(data, arch, &sc.hf);
        if !used.is_empty() {
            tracing::warn!(
                "{arch} GGUF metadata lacks {} V41 key(s) ({}); values filled from sidecar {}",
                used.len(),
                used.join(", "),
                sc.path.display()
            );
        }
    }
    Ok(Some(crate::model::V41AttnConfig {
        compress_ratios: ratios.into_iter().take(num_layers).collect(),
        kv_source,
        index_source,
        candidate_source,
        candidate_topk_blocks,
        candidate_block_size,
        index_n_heads,
        index_head_dim,
        index_top_k,
        compress_rope_base,
        o_groups,
        o_lora_rank,
        engram_layer_ids,
        dspark_target_layers,
    }))
}

/// GGUF suffixes filled from the sidecar on a successful V41 parse:
/// every required non-schedule key whose GGUF metadata entry is absent
/// while the sidecar carries a value. (The schedule is excluded — its
/// absent/placeholder cases warn at their own site, naming the file.)
fn v41_sidecar_used_suffixes(data: &GgufData, arch: &str, hf: &HfConfig) -> Vec<&'static str> {
    let absent = |suffix: &str| !data.metadata.contains_key(&format!("{arch}.{suffix}"));
    let mut used = Vec::new();
    // (GGUF suffix, sidecar-present) pairs, in `parse_v41_indexer` /
    // `parse_v41_grouped_o` read order so the warning reads stable.
    let checks: &[(&str, bool)] = &[
        (
            "attention.kv_source_layer_ids",
            hf.kv_source_layer_ids.is_some(),
        ),
        (
            "attention.index_source_layer_ids",
            hf.index_source_layer_ids.is_some(),
        ),
        (
            "attention.candidate_source_layer_id",
            hf.candidate_source_layer_id.is_some(),
        ),
        (
            "attention.candidate_topk_blocks",
            hf.candidate_topk_blocks.is_some(),
        ),
        (
            "attention.candidate_block_size",
            hf.candidate_block_size.is_some(),
        ),
        ("attention.engram_layer_ids", hf.engram_layer_ids.is_some()),
        (
            "attention.dspark_target_layer_ids",
            hf.dspark_target_layer_ids.is_some(),
        ),
        ("attention.indexer.head_count", hf.index_n_heads.is_some()),
        ("attention.indexer.key_length", hf.index_head_dim.is_some()),
        ("attention.indexer.top_k", hf.index_topk.is_some()),
        (
            "attention.compress_rope_freq_base",
            hf.compress_rope_theta.is_some(),
        ),
        ("attention.output_group_count", hf.o_groups.is_some()),
        ("attention.output_lora_rank", hf.o_lora_rank.is_some()),
    ];
    for (suffix, present) in checks {
        if *present && absent(suffix) {
            used.push(*suffix);
        }
    }
    used
}

/// Model loader for GGUF files
pub struct ModelLoader {
    /// Loaded GGUF file
    gguf: Arc<GgufFile>,
    /// Detected architecture
    architecture: Architecture,
    /// Parsed model configuration
    config: ModelConfig,
    /// Expert-weight streaming configuration (disabled by default).
    streaming: StreamingConfig,
    /// Expert store constructed by `set_streaming`, if streaming is enabled.
    expert_store: Option<Arc<ExpertStore>>,
}

impl ModelLoader {
    /// Load a model from a GGUF file path
    pub fn load<P: AsRef<Path>>(path: P) -> ModelResult<Self> {
        let path = path.as_ref();
        let mut gguf = GgufFile::open(path)?;

        // Detect architecture
        let arch_str = gguf
            .data
            .get_string("general.architecture")
            .ok_or_else(|| ModelError::MissingMetadata("general.architecture".into()))?
            .to_string();

        // V4.1 GGUFs use the `deepseek41` arch with a `deepseek41.*` metadata
        // namespace; the reader's keys are `deepseek4.*`. Mirror the namespace
        // so the V4/V4.1 parsers read these files unchanged (the schedule key
        // also promotes to V4.1).
        let was_v41_arch = normalize_v41_arch_keys(&mut gguf.data, &arch_str);

        // V4.1 reuses the `deepseek4` GGUF arch string: promotion goes
        // through `resolve_deepseek4_arch`, the same discriminator the
        // engine's refusal site uses, so the two cannot drift (R5). For a
        // `deepseek41` spelling the helper above mirrored its keys onto
        // the canonical `deepseek4.*` namespace, so read the discriminator
        // from there -- the exact namespace `load_expert_range` uses.
        let arch_ns = if was_v41_arch {
            "deepseek4"
        } else {
            arch_str.as_str()
        };
        let architecture = resolve_deepseek4_arch(&gguf.data, arch_ns);

        if matches!(architecture, Architecture::Unknown) {
            return Err(ModelError::UnsupportedArchitecture(arch_str.to_string()));
        }

        // V41 only: the published GGUFs omit most CSA2 keys, which the
        // sibling `config.json` next to the GGUF carries instead. Loaded
        // here (never for other families) and threaded into config
        // parsing as fallback-only values.
        let sidecar = if matches!(architecture, Architecture::DeepSeekV41) {
            load_v41_sidecar(path)
        } else {
            None
        };

        // Parse configuration from metadata
        let config = Self::parse_config_with_sidecar(&gguf, &architecture, sidecar.as_ref())?;

        Ok(Self {
            gguf: Arc::new(gguf),
            architecture,
            config,
            streaming: StreamingConfig::default(),
            expert_store: None,
        })
    }

    /// Describe the model's layer partition WITHOUT materializing it.
    ///
    /// `build_model` reads every tensor. For a 744 GB checkpoint that means
    /// the coordinator must hold the whole model before any shard receives a
    /// byte, which is the single reason distributed inference cannot reach
    /// the models expert streaming exists for.
    ///
    /// The GGUF is already mmapped and its tensor inventory -- name, shape,
    /// dtype, offset -- lives in the header. Sizes therefore come from
    /// metadata arithmetic and no tensor data is faulted in, the same move
    /// `convert::hub` uses to plan a 756 GB conversion from SafeTensors
    /// headers alone.
    pub fn plan_only<P: AsRef<Path>>(path: P) -> ModelResult<ModelPlan> {
        let loader = Self::load(path)?;
        Ok(loader.plan())
    }

    /// The plan for an already-opened loader.
    pub fn plan(&self) -> ModelPlan {
        let mut layers: Vec<LayerPlan> = (0..self.config.num_layers)
            .map(|index| LayerPlan {
                index,
                bytes: 0,
                tensors: 0,
            })
            .collect();
        let mut shared_bytes = 0u64;
        let mut shared_tensors = 0usize;

        for t in &self.gguf.data.tensors {
            let bytes = t.data_size() as u64;
            match layer_index_of(&t.name) {
                // A `blk.N.` tensor whose N is past the declared layer count
                // is counted as shared rather than dropped. Dropping it would
                // understate the model and silently leave a weight unassigned
                // -- the failure mode this plan exists to prevent.
                Some(i) if i < layers.len() => {
                    layers[i].bytes += bytes;
                    layers[i].tensors += 1;
                }
                _ => {
                    shared_bytes += bytes;
                    shared_tensors += 1;
                }
            }
        }

        ModelPlan {
            architecture: self.architecture,
            config: self.config.clone(),
            layers,
            shared_bytes,
            shared_tensors,
        }
    }

    /// Borrow the retained memory-mapped GGUF.
    ///
    /// The expert-parallel coordinator slices its local expert range
    /// straight from these bytes (never materializing the fused tensors),
    /// reusing the same mapping the dense weights load from rather than
    /// opening the file twice.
    #[cfg(feature = "distributed")]
    pub(crate) fn gguf_file(&self) -> &GgufFile {
        &self.gguf
    }

    /// Build only the layers in `range`, as a pipeline shard does.
    ///
    /// Runs the same expert-budget validation `build_model` does, so a
    /// streaming configuration the full build would refuse is refused here
    /// too rather than being discovered on the first forward.
    pub fn build_layers(
        &self,
        range: std::ops::Range<usize>,
    ) -> ModelResult<Vec<TransformerLayer>> {
        let layers = load_layers_in(self, range)?;
        if let Some(store) = &self.expert_store {
            store
                .validate_budget(self.config.num_experts_per_token)
                .map_err(ModelError::ConfigError)?;
        }
        Ok(layers)
    }

    /// Load the embedding, final norm and output projection -- the
    /// coordinator's share of a pipeline-parallel model.
    pub fn build_head_and_tail(&self) -> ModelResult<HeadAndTail> {
        load_head_and_tail(self)
    }

    /// Enable expert-weight streaming for this load. Must be called before
    /// `build_model`/`build_bert_model` — those consume `self` and the
    /// expert store is only wired into `load_moe_layer` at build time.
    ///
    /// When `config.enabled`, this constructs an `Arc<ExpertStore>` over the
    /// already-retained `Arc<GgufFile>` (no re-open, no extra mmap).
    pub fn set_streaming(&mut self, config: StreamingConfig) {
        if config.enabled {
            let source = Arc::new(WeightSource::Gguf(Arc::clone(&self.gguf)));
            self.expert_store = Some(Arc::new(ExpertStore::new(source, config.clone())));
        } else {
            self.expert_store = None;
        }
        self.streaming = config;
    }

    /// Parse model configuration from GGUF metadata
    /// `pub(crate)` so the GGUF metadata emitter in `crate::convert` can
    /// round-trip against the real reader rather than a reimplementation of
    /// it -- an emitter checked against a copy of the parser proves only
    /// that the copy agrees with itself.
    /// Read and validate DeepSeek-V4 clamped-SwiGLU limits.
    ///
    /// Absent keys (every non-V4 family) yield an empty, inert config.
    /// Present keys must be F32 scalars-or-arrays with exactly
    /// `num_layers` finite, non-negative entries each; anything else is
    /// `InvalidMetadata`. Rationale: a malformed clamp must fail load,
    /// not silently unclamp (clamping changes outputs by orders of
    /// magnitude, so "parse what you can" would corrupt inference
    /// quietly).
    fn parse_swiglu_clamp(
        data: &GgufData,
        arch: &str,
        architecture: &Architecture,
        num_layers: usize,
    ) -> ModelResult<crate::model::SwigluClampConfig> {
        let read = |suffix: &str| -> ModelResult<Vec<f32>> {
            let key = format!("{arch}.{suffix}");
            if !data.metadata.contains_key(&key) {
                return Ok(Vec::new());
            }
            let values = data
                .get_f32_array(&key)
                .ok_or_else(|| ModelError::InvalidMetadata {
                    key: key.clone(),
                    message: "expected an F32 scalar or array of per-layer clamp limits".into(),
                })?;
            if values.len() != num_layers {
                return Err(ModelError::InvalidMetadata {
                    key: key.clone(),
                    message: format!(
                        "clamp array len {} != num_layers {num_layers}",
                        values.len()
                    ),
                });
            }
            if let Some((i, v)) = values
                .iter()
                .enumerate()
                .find(|(_, v)| !v.is_finite() || **v < 0.0)
            {
                return Err(ModelError::InvalidMetadata {
                    key,
                    message: format!("clamp[{i}] = {v} is not a finite non-negative limit"),
                });
            }
            Ok(values)
        };
        let routed = read("swiglu_clamp_exp")?;
        let shared = read("swiglu_clamp_shexp")?;
        // A half-present pair (exactly one of the two keys) is malformed:
        // absence means "unclamped family", so one present + one absent
        // would silently unclamp half the experts.
        if matches!(architecture, Architecture::DeepSeekV4) {
            match (routed.is_empty(), shared.is_empty()) {
                (false, true) => {
                    return Err(ModelError::InvalidMetadata {
                        key: format!("{arch}.swiglu_clamp_shexp"),
                        message: "swiglu_clamp_exp is present but swiglu_clamp_shexp is \
                                  absent; both or neither must be present"
                            .into(),
                    });
                }
                (true, false) => {
                    return Err(ModelError::InvalidMetadata {
                        key: format!("{arch}.swiglu_clamp_exp"),
                        message: "swiglu_clamp_shexp is present but swiglu_clamp_exp is \
                                  absent; both or neither must be present"
                            .into(),
                    });
                }
                _ => {}
            }
        }
        Ok(crate::model::SwigluClampConfig { routed, shared })
    }

    /// Read and validate DeepSeek-V4 hybrid-attention parameters.
    ///
    /// Returns `None` for every other family (or when the checkpoint
    /// carries no `compress_ratios` key). When present: the schedule must
    /// cover every layer (`len >= num_layers`) with
    /// entries in `{0, 4, 128}`; the indexer keys are required iff any
    /// layer runs the indexer (ratio 4); the compress rope base is
    /// required iff any layer compresses at all.
    fn parse_v4_attn(
        data: &GgufData,
        arch: &str,
        architecture: &Architecture,
        num_layers: usize,
    ) -> ModelResult<Option<crate::model::V4AttnConfig>> {
        if !matches!(architecture, Architecture::DeepSeekV4) {
            return Ok(None);
        }
        let ratios_key = format!("{arch}.attention.compress_ratios");
        let Some(ratios) = data.get_u32_array(&ratios_key) else {
            // A V4 checkpoint without a schedule cannot be run (dense vs
            // CSA vs HCA per layer is unknowable), so its absence is a
            // load error, not a default-to-dense. A present-but-wrong-typed
            // value is InvalidMetadata, not MissingMetadata.
            return if data.metadata.contains_key(&ratios_key) {
                Err(ModelError::InvalidMetadata {
                    key: ratios_key,
                    message: "compress_ratios must be a Uint32 scalar or array of per-layer \
                              schedule entries"
                        .into(),
                })
            } else if matches!(architecture, Architecture::DeepSeekV4) {
                Err(ModelError::MissingMetadata(ratios_key))
            } else {
                Ok(None)
            };
        };
        // Strict element check, local to this parser: the shared
        // `get_u32_array` coerces Uint64/Int32 entries via `as u32`
        // (wrapping on overflow), which would silently corrupt the
        // schedule. Re-read the raw array and reject out-of-range
        // entries. Int32 is accepted iff non-negative and Uint64 iff it
        // fits: the real checkpoint stores this array as Int32.
        if let Some(MetadataValue::Array(arr)) = data.metadata.get(&ratios_key)
            && let Some((i, v)) = arr.values.iter().enumerate().find(|(_, v)| match v {
                MetadataValue::Uint32(_) => false,
                MetadataValue::Int32(x) => *x < 0,
                MetadataValue::Uint64(x) => *x > u32::MAX as u64,
                _ => true,
            })
        {
            return Err(ModelError::InvalidMetadata {
                key: ratios_key.clone(),
                message: format!("compress_ratios[{i}] = {v:?} is not a Uint32 entry"),
            });
        }
        if ratios.len() < num_layers {
            return Err(ModelError::InvalidMetadata {
                key: ratios_key,
                message: format!(
                    "compress_ratios len {} < num_layers {num_layers}",
                    ratios.len()
                ),
            });
        }
        for (i, &r) in ratios.iter().enumerate().take(num_layers) {
            if r != 0 && r != 4 && r != 128 {
                return Err(ModelError::InvalidMetadata {
                    key: ratios_key.clone(),
                    message: format!("compress_ratios[{i}] = {r} (expected 0, 4, or 128)"),
                });
            }
        }
        let needs_indexer = ratios.iter().take(num_layers).any(|&r| r == 4);
        let needs_compress = ratios.iter().take(num_layers).any(|&r| r != 0);
        let req = |suffix: &str| -> ModelResult<u32> {
            let key = format!("{arch}.{suffix}");
            match data.get_u32(&key) {
                Some(v) => Ok(v),
                None if data.metadata.contains_key(&key) => Err(ModelError::InvalidMetadata {
                    key,
                    message: "expected a Uint32 value".into(),
                }),
                None => Err(ModelError::MissingMetadata(key)),
            }
        };
        let req_f32 = |suffix: &str| -> ModelResult<f32> {
            let key = format!("{arch}.{suffix}");
            match data.get_f32_lossy(&key) {
                Some(v) => Ok(v),
                None if data.metadata.contains_key(&key) => Err(ModelError::InvalidMetadata {
                    key,
                    message: "expected a Float32 (or numeric string) value".into(),
                }),
                None => Err(ModelError::MissingMetadata(key)),
            }
        };
        // Bound the indexer geometry the same way the DSA indexer is
        // bounded: these size per-layer `[max_seq, dim]` selection buffers
        // (see the module-level MAX_INDEX_* ceilings shared with GlmMoeDsa).
        let (index_n_heads, index_head_dim, index_top_k) = if needs_indexer {
            let nh = req("attention.indexer.head_count")? as usize;
            let hd = req("attention.indexer.key_length")? as usize;
            let tk = req("attention.indexer.top_k")? as usize;
            if hd > MAX_INDEX_HEAD_DIM || hd == 0 {
                return Err(ModelError::InvalidMetadata {
                    key: format!("{arch}.attention.indexer.key_length"),
                    message: format!("index_head_dim {hd} outside (0, {MAX_INDEX_HEAD_DIM}]"),
                });
            }
            if nh > MAX_INDEX_N_HEADS || nh == 0 {
                return Err(ModelError::InvalidMetadata {
                    key: format!("{arch}.attention.indexer.head_count"),
                    message: format!("index_n_heads {nh} outside (0, {MAX_INDEX_N_HEADS}]"),
                });
            }
            if tk > MAX_INDEX_TOP_K || tk == 0 {
                return Err(ModelError::InvalidMetadata {
                    key: format!("{arch}.attention.indexer.top_k"),
                    message: format!("index_top_k {tk} outside (0, {MAX_INDEX_TOP_K}]"),
                });
            }
            (nh, hd, tk)
        } else {
            (0, 0, 0)
        };
        let compress_rope_base = if needs_compress {
            let base = req_f32("attention.compress_rope_freq_base")?;
            if !base.is_finite() || base <= 0.0 {
                return Err(ModelError::InvalidMetadata {
                    key: format!("{arch}.attention.compress_rope_freq_base"),
                    message: format!("compress_rope_freq_base {base} must be finite and > 0"),
                });
            }
            base
        } else {
            0.0
        };
        // Grouped-O geometry: required on every V4 checkpoint (dense
        // layers need it too), parsed last so schedule/indexer errors —
        // which the existing tests pin — keep firing first.
        let o_groups = req("attention.output_group_count")? as usize;
        let o_lora_rank = req("attention.output_lora_rank")? as usize;
        if o_groups == 0 || o_lora_rank == 0 {
            return Err(ModelError::InvalidMetadata {
                key: format!("{arch}.attention.output_group_count"),
                message: format!(
                    "o_groups {o_groups} and o_lora_rank {o_lora_rank} must both be nonzero"
                ),
            });
        }
        // Anti-absurdity ceilings (real checkpoint: 8 / 1024): these size
        // the per-layer grouped-O projections, so unbounded metadata would
        // let a crafted file request an arbitrarily large allocation.
        const MAX_O_GROUPS: usize = 128;
        const MAX_O_LORA_RANK: usize = 8192;
        if o_groups > MAX_O_GROUPS {
            return Err(ModelError::InvalidMetadata {
                key: format!("{arch}.attention.output_group_count"),
                message: format!("o_groups {o_groups} exceeds supported maximum {MAX_O_GROUPS}"),
            });
        }
        if o_lora_rank > MAX_O_LORA_RANK {
            return Err(ModelError::InvalidMetadata {
                key: format!("{arch}.attention.output_lora_rank"),
                message: format!(
                    "o_lora_rank {o_lora_rank} exceeds supported maximum {MAX_O_LORA_RANK}"
                ),
            });
        }
        if ratios.len() > num_layers {
            // The real checkpoint carries spare trailing entries past its
            // layer count, so overlong is accepted — but flag it, since a
            // wildly oversized schedule likely means the wrong key was read.
            tracing::warn!(
                "compress_ratios len {} > num_layers {num_layers}; extra trailing entries ignored",
                ratios.len()
            );
        }
        Ok(Some(crate::model::V4AttnConfig {
            compress_ratios: ratios.into_iter().take(num_layers).collect(),
            index_n_heads,
            index_head_dim,
            index_top_k,
            compress_rope_base,
            o_groups,
            o_lora_rank,
        }))
    }

    /// Read DeepSeek-V4 hyper-connection (residual-stream mixing)
    /// parameters. `None` for every other family. All three keys are
    /// required on V4: without the stream count the `hc_*` tensors cannot
    /// be shaped, and the reference runs 20 Sinkhorn iterations.
    fn parse_v4_mhc(
        data: &GgufData,
        arch: &str,
        architecture: &Architecture,
    ) -> ModelResult<Option<crate::model::MhcConfig>> {
        if !matches!(architecture, Architecture::DeepSeekV4) {
            return Ok(None);
        }
        let req_u32 = |suffix: &str| -> ModelResult<u32> {
            data.get_u32(&format!("{arch}.{suffix}"))
                .ok_or_else(|| ModelError::MissingMetadata(format!("{arch}.{suffix}")))
        };
        let mult = req_u32("hyper_connection.count")? as usize;
        let sinkhorn_iters = req_u32("hyper_connection.sinkhorn_iterations")? as usize;
        let eps = data
            .get_f32_lossy(&format!("{arch}.hyper_connection.epsilon"))
            .ok_or_else(|| {
                ModelError::MissingMetadata(format!("{arch}.hyper_connection.epsilon"))
            })?;
        if mult == 0 {
            return Err(ModelError::InvalidMetadata {
                key: format!("{arch}.hyper_connection.count"),
                message: "hyper_connection count must be nonzero".into(),
            });
        }
        // `MAX_MHC_MULT` multiplies the residual width of every layer, so an
        // unbounded value lets a crafted file request an arbitrarily large
        // allocation.
        if mult > MAX_MHC_MULT {
            return Err(ModelError::InvalidMetadata {
                key: format!("{arch}.hyper_connection.count"),
                message: format!(
                    "hyper_connection count {mult} exceeds supported maximum {MAX_MHC_MULT}"
                ),
            });
        }
        if !eps.is_finite() || eps < 0.0 {
            return Err(ModelError::InvalidMetadata {
                key: format!("{arch}.hyper_connection.epsilon"),
                message: format!("hyper_connection epsilon {eps} is not finite non-negative"),
            });
        }
        Ok(Some(crate::model::MhcConfig {
            mult,
            sinkhorn_iters,
            eps,
        }))
    }

    /// Parse the `qwen4exp` per-layer schedule, hyper-connection geometry,
    /// indexer geometry and PLE layer list:
    ///
    /// - Schedule: `attention.recurrent_layers` when present, else derived
    ///   from `full_attention_interval` as `(i + 1) % interval != 0`. The
    ///   interval key has no `.attention.` segment and is optional,
    ///   defaulting to 4.
    /// - Hyper-connection and indexer geometry are required.
    /// - PLE: `ple.layers` may name at most one layer. The PLE hash geometry
    ///   is required only when a layer is named, and its arrays are
    ///   length-checked against the n-gram length and the derived head count.
    fn parse_qwen4exp_config(
        data: &GgufData,
        arch: &str,
    ) -> ModelResult<(Qwen4ExpConfig, QsaConfig)> {
        let req_u32 = |suffix: &str| -> ModelResult<u32> {
            data.get_u32(&format!("{arch}.{suffix}"))
                .ok_or_else(|| ModelError::MissingMetadata(format!("{arch}.{suffix}")))
        };
        // PLE head ranges are stored at uint64 width and validated before
        // narrowing, so read them wide.
        let req_u64_arr = |suffix: &str| -> ModelResult<Vec<u64>> {
            let key = format!("{arch}.{suffix}");
            data.get_u64_array(&key)
                .ok_or(ModelError::MissingMetadata(key))
        };
        let n_layers = data
            .get_u32(&format!("{arch}.block_count"))
            .ok_or_else(|| ModelError::MissingMetadata(format!("{arch}.block_count")))?
            as usize;
        // The layer count sizes several vectors below, so a crafted file must
        // not be able to request a multi-gigabyte allocation from it (CWE-789).
        if n_layers > crate::safetensors::qwen4exp::MAX_QWEN4EXP_LAYERS {
            return Err(ModelError::InvalidMetadata {
                key: format!("{arch}.block_count"),
                message: format!(
                    "block_count {n_layers} exceeds the supported maximum {}",
                    crate::safetensors::qwen4exp::MAX_QWEN4EXP_LAYERS
                ),
            });
        }

        // ---- layer schedule ----
        let recurrent_layers: Vec<bool> =
            match data.get_u32_array(&format!("{arch}.attention.recurrent_layers")) {
                Some(arr) => {
                    if arr.len() != n_layers {
                        return Err(ModelError::InvalidMetadata {
                            key: format!("{arch}.attention.recurrent_layers"),
                            message: format!("has {} entries, expected {n_layers}", arr.len()),
                        });
                    }
                    arr.iter().map(|v| *v != 0).collect()
                }
                None => {
                    // `{arch}.full_attention_interval` — no `.attention.`
                    // segment. Optional, with a default of 4.
                    let interval = data
                        .get_u32(&format!("{arch}.full_attention_interval"))
                        .unwrap_or(4) as usize;
                    if interval == 0 {
                        return Err(ModelError::InvalidMetadata {
                            key: format!("{arch}.full_attention_interval"),
                            message: "must be nonzero".into(),
                        });
                    }
                    (0..n_layers).map(|i| (i + 1) % interval != 0).collect()
                }
            };

        // ---- hyper-connection ----
        let hc_count = req_u32("hyper_connection.count")? as usize;
        let hc_low_rank = req_u32("hyper_connection.low_rank")? as usize;
        if hc_count == 0 {
            return Err(ModelError::InvalidMetadata {
                key: format!("{arch}.hyper_connection.count"),
                message: "hyper_connection count must be nonzero".into(),
            });
        }
        if hc_count > MAX_MHC_MULT {
            return Err(ModelError::InvalidMetadata {
                key: format!("{arch}.hyper_connection.count"),
                message: format!(
                    "hyper_connection count {hc_count} exceeds supported maximum {MAX_MHC_MULT}"
                ),
            });
        }
        if hc_low_rank == 0 {
            return Err(ModelError::InvalidMetadata {
                key: format!("{arch}.hyper_connection.low_rank"),
                message: "hyper_connection low_rank must be nonzero".into(),
            });
        }
        if hc_low_rank > MAX_HC_LOW_RANK {
            return Err(ModelError::InvalidMetadata {
                key: format!("{arch}.hyper_connection.low_rank"),
                message: format!(
                    "hyper_connection low_rank {hc_low_rank} exceeds supported maximum \
                     {MAX_HC_LOW_RANK}"
                ),
            });
        }

        // ---- PLE ----
        let ple_layers: Vec<bool> = {
            let mut v = vec![false; n_layers];
            if let Some(arr) = data.get_u32_array(&format!("{arch}.ple.layers")) {
                // The model holds one set of hash constants, so several PLE
                // modules cannot be represented.
                if arr.len() > 1 {
                    return Err(ModelError::InvalidMetadata {
                        key: format!("{arch}.ple.layers"),
                        message: format!(
                            "lists {} layers, but only one PLE layer is supported",
                            arr.len()
                        ),
                    });
                }
                for l in arr {
                    let l = l as usize;
                    if l >= n_layers {
                        return Err(ModelError::InvalidMetadata {
                            key: format!("{arch}.ple.layers"),
                            message: format!("layer {l} out of range for {n_layers} layers"),
                        });
                    }
                    v[l] = true;
                }
            }
            v
        };
        if ple_layers
            .iter()
            .zip(&recurrent_layers)
            .any(|(p, r)| *p && !*r)
        {
            return Err(ModelError::InvalidMetadata {
                key: format!("{arch}.ple.layers"),
                message: "a PLE layer must also be a recurrent (GDN) layer".into(),
            });
        }

        // ---- PLE geometry ----
        // Required only once `ple.layers` names a layer; otherwise every hash
        // field stays zero.
        let mut ple = PleGeometry::default();
        if ple_layers.iter().any(|p| *p) {
            let ngram_size = req_u32("ple.ngram_size")? as usize;
            let heads_per_ngram = req_u32("ple.heads_per_ngram")? as usize;
            let conv_kernel = req_u32("ple.conv_kernel")? as usize;
            let eos_token_id = req_u32("ple.eos_token_id")?;
            let head_dim = req_u32("embedding_length_per_layer_input")? as usize;

            if conv_kernel < 2 {
                return Err(ModelError::InvalidMetadata {
                    key: format!("{arch}.ple.conv_kernel"),
                    message: format!(
                        "must be at least 2 (the PLE history depth is conv_kernel - 1), got {conv_kernel}"
                    ),
                });
            }
            if head_dim == 0 {
                return Err(ModelError::InvalidMetadata {
                    key: format!("{arch}.embedding_length_per_layer_input"),
                    message: "must be nonzero".into(),
                });
            }
            if !(2..=MAX_PLE_NGRAM).contains(&ngram_size) {
                return Err(ModelError::InvalidMetadata {
                    key: format!("{arch}.ple.ngram_size"),
                    message: format!("{ngram_size} outside [2, {MAX_PLE_NGRAM}]"),
                });
            }
            let n_heads = (ngram_size - 1)
                .checked_mul(heads_per_ngram)
                .ok_or_else(|| ModelError::InvalidMetadata {
                    key: format!("{arch}.ple.heads_per_ngram"),
                    message: "(ngram_size - 1) * heads_per_ngram overflows usize".into(),
                })?;
            if n_heads == 0 || n_heads > MAX_PLE_HEADS {
                return Err(ModelError::InvalidMetadata {
                    key: format!("{arch}.ple.heads_per_ngram"),
                    message: format!("derived head count {n_heads} outside (0, {MAX_PLE_HEADS}]"),
                });
            }

            // Only a *short* array is rejected: the hash reads the first
            // `ngram_size` multipliers and the first `n_heads` head entries, so
            // any trailing spare entries are dropped.
            let mut multipliers = req_u64_arr("ple.layer_multipliers")?;
            if multipliers.len() < ngram_size {
                return Err(ModelError::InvalidMetadata {
                    key: format!("{arch}.ple.layer_multipliers"),
                    message: format!(
                        "has {} entries, expected at least ngram_size {ngram_size}",
                        multipliers.len()
                    ),
                });
            }
            multipliers.truncate(ngram_size);

            let offsets = req_u64_arr("ple.head_offsets")?;
            let vocab_sizes = req_u64_arr("ple.head_vocab_sizes")?;
            for (name, arr) in [
                ("ple.head_offsets", &offsets),
                ("ple.head_vocab_sizes", &vocab_sizes),
            ] {
                if arr.len() < n_heads {
                    return Err(ModelError::InvalidMetadata {
                        key: format!("{arch}.{name}"),
                        message: format!(
                            "has {} entries, expected at least {n_heads} heads",
                            arr.len()
                        ),
                    });
                }
            }
            // The gather indexes rows as int32, so validate the range before
            // narrowing the uint64 file values.
            let i32_max = i32::MAX as u64;
            let mut head_offsets = Vec::with_capacity(n_heads);
            let mut head_vocab_sizes = Vec::with_capacity(n_heads);
            for h in 0..n_heads {
                let (off, voc) = (offsets[h], vocab_sizes[h]);
                if voc == 0 || off > i32_max || voc > i32_max || off + voc > i32_max {
                    let key = if voc == 0 {
                        "ple.head_vocab_sizes"
                    } else {
                        "ple.head_offsets"
                    };
                    return Err(ModelError::InvalidMetadata {
                        key: format!("{arch}.{key}"),
                        message: format!(
                            "head {h} range offset {off} + vocab {voc} does not fit the int32 row index"
                        ),
                    });
                }
                head_offsets.push(off as u32);
                head_vocab_sizes.push(voc as u32);
            }

            ple = PleGeometry {
                ngram_size,
                heads_per_ngram,
                conv_kernel,
                layer_multipliers: multipliers,
                head_offsets,
                head_vocab_sizes,
                eos_token_id,
                head_dim,
            };
        }

        // ---- QSA compress schedule ----
        // Optional: an absent key leaves every layer dense (all-zero ratios).
        // A present key must cover every layer; each entry is a block size in
        // tokens (`0` = dense). A nonzero ratio must divide the indexer token
        // budget — HF's only constraint on it (see the check after the budget
        // is parsed below).
        let compress_ratios: Vec<u32> = {
            let key = format!("{arch}.attention.compress_ratios");
            match data.metadata.get(&key) {
                None => vec![0u32; n_layers],
                Some(raw) => {
                    let ratios = validate_u32_entries(&key, raw)?;
                    if ratios.len() < n_layers {
                        return Err(ModelError::InvalidMetadata {
                            key,
                            message: format!(
                                "compress_ratios len {} < num_layers {n_layers}",
                                ratios.len()
                            ),
                        });
                    }
                    if ratios.len() > n_layers {
                        tracing::warn!(
                            "compress_ratios len {} > num_layers {n_layers}; extra trailing \
                             entries ignored",
                            ratios.len()
                        );
                    }
                    ratios.into_iter().take(n_layers).collect()
                }
            }
        };

        // ---- indexer ----
        // These are the same `attention.indexer.*` keys the DeepSeek DSA
        // paths bound, and they size the QSA selection buffer, so reuse
        // the shared ceilings: an unbounded value (CWE-789) would let a
        // crafted file request an arbitrarily large selection.
        let index_n_heads = req_u32("attention.indexer.head_count")? as usize;
        let index_head_dim = req_u32("attention.indexer.key_length")? as usize;
        let index_top_k = req_u32("attention.indexer.top_k")? as usize;
        if index_n_heads == 0 || index_n_heads > MAX_INDEX_N_HEADS {
            return Err(ModelError::InvalidMetadata {
                key: format!("{arch}.attention.indexer.head_count"),
                message: format!("index_n_heads {index_n_heads} outside (0, {MAX_INDEX_N_HEADS}]"),
            });
        }
        if index_head_dim == 0 || index_head_dim > MAX_INDEX_HEAD_DIM {
            return Err(ModelError::InvalidMetadata {
                key: format!("{arch}.attention.indexer.key_length"),
                message: format!(
                    "index_head_dim {index_head_dim} outside (0, {MAX_INDEX_HEAD_DIM}]"
                ),
            });
        }
        if index_top_k == 0 || index_top_k > MAX_INDEX_TOP_K {
            return Err(ModelError::InvalidMetadata {
                key: format!("{arch}.attention.indexer.top_k"),
                message: format!("index_top_k {index_top_k} outside (0, {MAX_INDEX_TOP_K}]"),
            });
        }
        // HF's `Qwen4ExpTextConfig.validate_architecture` is the only bound on
        // a QSA block size: it requires `indexer_budget % indexer_compress_ratio
        // == 0` (both positive), which also caps the ratio at the budget. A
        // dense layer's `0` is exempt. This replaces a former fixed 64 ceiling
        // (which claimed a 64-bit block-membership mask that does not exist:
        // selection pools whole blocks and top-k's `index_top_k / ratio` of
        // them). `index_top_k` is already ceilinged above, so this bound is
        // itself bounded (CWE-789).
        for (i, &r) in compress_ratios.iter().enumerate().take(n_layers) {
            let r = r as usize;
            if r != 0 && (r > index_top_k || !index_top_k.is_multiple_of(r)) {
                return Err(ModelError::InvalidMetadata {
                    key: format!("{arch}.attention.compress_ratios"),
                    message: format!(
                        "compress_ratios[{i}] = {r} must divide the indexer token \
                         budget {index_top_k} (HF indexer_budget % \
                         indexer_compress_ratio == 0)"
                    ),
                });
            }
        }

        // A model whose full-attention layers carry no QSA block size runs those
        // layers dense, silently skipping the indexer even though the file
        // supplies its geometry and weights (the ratio is not re-derivable from
        // the indexer keys alone: a global `indexer_compress_ratio` is not part
        // of this format). Dense is a valid mode -- the unit fixtures rely on it
        // -- so warn rather than refuse, but make the divergence visible.
        if let Some(attention_layers) =
            qwen4exp_dense_attention_layers(n_layers, &recurrent_layers, &compress_ratios)
        {
            tracing::warn!(
                arch = arch,
                attention_layers = attention_layers,
                index_top_k = index_top_k,
                "qwen4exp: full-attention layers present but every compress_ratio is 0; \
                 QSA is not engaged and those layers run dense attention"
            );
        }

        // ---- routed-expert scale ----
        // Qwen4Exp defines no routed-expert scale (HF's `Qwen4ExpTextTopKRouter`
        // softmaxes, top-k's and renormalizes; its config has no
        // `routed_scaling_factor`), and the released GGUF has no such key. The
        // key is still read defensively: an absent key leaves the MoE unscaled,
        // and a present-but-unparseable value is an error, not a silent 1.0. A
        // parseable non-unit value is refused at build.
        let expert_weights_scale = {
            let key = format!("{arch}.expert_weights_scale");
            match data.get_f32_lossy(&key) {
                Some(v) => v,
                None if data.metadata.contains_key(&key) => {
                    return Err(ModelError::InvalidMetadata {
                        key,
                        message: "expected a Float32 (or numeric string) value".into(),
                    });
                }
                None => 1.0,
            }
        };

        Ok((
            Qwen4ExpConfig {
                compress_ratios,
                recurrent_layers,
                ple_layers,
                hc_count,
                hc_low_rank,
                ple_ngram_size: ple.ngram_size,
                ple_heads_per_ngram: ple.heads_per_ngram,
                ple_conv_kernel: ple.conv_kernel,
                ple_layer_multipliers: ple.layer_multipliers,
                ple_head_offsets: ple.head_offsets,
                ple_head_vocab_sizes: ple.head_vocab_sizes,
                ple_eos_token_id: ple.eos_token_id,
                ple_head_dim: ple.head_dim,
                shared_expert_ff: data
                    .get_u32(&format!("{arch}.expert_shared_feed_forward_length"))
                    .unwrap_or(0) as usize,
                full_attention_interval: data
                    .get_u32(&format!("{arch}.full_attention_interval"))
                    .unwrap_or(4) as usize,
                expert_weights_scale,
            },
            QsaConfig {
                index_n_heads,
                index_head_dim,
                index_top_k,
            },
        ))
    }

    /// Strict GGUF-only entry point for the unit tests (including the GGUF
    /// emitter round-trip in `crate::convert`): `ModelLoader::load` goes
    /// through `parse_config_with_sidecar`, so this `None` wrapper is
    /// test-only.
    #[cfg(test)]
    pub(crate) fn parse_config(
        gguf: &GgufFile,
        architecture: &Architecture,
    ) -> ModelResult<ModelConfig> {
        Self::parse_config_with_sidecar(gguf, architecture, None)
    }

    /// [`parse_config`] with an optional V41 sidecar (see [`V41Sidecar`]).
    /// `ModelLoader::load` supplies the sibling `config.json` when one
    /// sits next to the GGUF; pass `None` to keep strict GGUF-only
    /// semantics.
    pub(crate) fn parse_config_with_sidecar(
        gguf: &GgufFile,
        architecture: &Architecture,
        sidecar: Option<&V41Sidecar>,
    ) -> ModelResult<ModelConfig> {
        // GLM-5.2's real GGUF (unsloth/GLM-5.2-GGUF) declares
        // `general.architecture = "glm-dsa"` and namespaces every key under
        // `glm-dsa.*` — that literal string, not `as_str()`'s HF-style
        // `"glm_moe_dsa"` model_type, is what GGUF metadata keys are
        // prefixed with (pinned by inspecting the real file).
        let arch = if matches!(architecture, Architecture::GlmMoeDsa) {
            "glm-dsa"
        } else {
            architecture.as_str()
        };

        // Helper to get u32 metadata
        let get_u32 = |key: &str| -> ModelResult<u32> {
            gguf.data
                .get_u32(key)
                .ok_or_else(|| ModelError::MissingMetadata(key.into()))
        };

        // Helper to get f32 metadata with default. Lossy: Unsloth
        // conversions (notably DeepSeek-V4-Flash) store several float
        // keys as strings ("160000.0"), which the strict getter skips.
        let get_f32_or =
            |key: &str, default: f32| -> f32 { gguf.data.get_f32_lossy(key).unwrap_or(default) };

        // Present-vs-absent variant of the above: a key that IS present
        // but does not parse as F32 (e.g. a garbage string) is
        // InvalidMetadata naming the key; only a truly absent key falls
        // back to `default`. Silently defaulting a present-but-corrupt
        // value would build a different model than the checkpoint
        // describes with no signal.
        let get_f32_or_present = |key: &str, default: f32| -> ModelResult<f32> {
            match gguf.data.get_f32_lossy(key) {
                Some(v) => Ok(v),
                None if gguf.data.metadata.contains_key(key) => Err(ModelError::InvalidMetadata {
                    key: key.into(),
                    message: "expected a Float32 (or numeric string) value".into(),
                }),
                None => Ok(default),
            }
        };

        // Get core configuration
        // Try multiple methods to determine vocab size
        let mut vocab_size = get_u32(&format!("{}.vocab_size", arch))
            .or_else(|_| get_u32("tokenizer.ggml.vocab_size"))
            .map(|v| v as usize)
            .unwrap_or_else(|_| {
                // Fallback: get vocab size from tokenizer tokens array length
                if let Some(tokens) = gguf.data.metadata.get("tokenizer.ggml.tokens")
                    && let MetadataValue::Array(arr) = tokens
                {
                    return arr.values.len();
                }
                // Last resort: infer from embedding tensor shape
                if let Some(emb_info) = gguf.data.get_tensor("token_embd.weight") {
                    // Shape is [hidden_size, vocab_size] in GGUF convention
                    if emb_info.dims.len() == 2 {
                        return emb_info.dims[1] as usize;
                    }
                }
                // Default
                32000
            });
        // V41 only: the staged file carries no tokenizer block at all, so
        // the shared chain above bottoms out at the 32000 default while the
        // sibling `config.json` carries the real vocab (129280). When none
        // of the three GGUF vocab sources exist AND the
        // `token_embd.weight`-shape probe misses, prefer the sidecar value.
        // The probe is a vocab source too: a file whose embedding shape
        // already fixed the vocab must keep it even with a sidecar on disk.
        // GGUF-present keys always win; other families keep the shared
        // chain untouched.
        if matches!(architecture, Architecture::DeepSeekV41)
            && !gguf
                .data
                .metadata
                .contains_key(&format!("{arch}.vocab_size"))
            && !gguf.data.metadata.contains_key("tokenizer.ggml.vocab_size")
            && !gguf.data.metadata.contains_key("tokenizer.ggml.tokens")
            && gguf
                .data
                .get_tensor("token_embd.weight")
                .is_none_or(|t| t.dims.len() != 2)
            && let Some(v) = sidecar.and_then(|s| s.hf.vocab_size)
        {
            tracing::warn!(
                "{arch}.vocab_size, tokenizer.ggml.vocab_size and tokenizer.ggml.tokens all absent; using sidecar {} vocab_size ({v})",
                sidecar
                    .map(|s| s.path.display().to_string())
                    .unwrap_or_default(),
            );
            vocab_size = v;
        }

        let hidden_size = get_u32(&format!("{}.embedding_length", arch))? as usize;

        let block_count = get_u32(&format!("{}.block_count", arch))? as usize;
        // GLM-5.2's `block_count` includes a trailing MTP ("nextn") block
        // that is not a real transformer layer (verified: block_count=79,
        // nextn_predict_layers=1 on the real GGUF → 78 transformer layers).
        // That block is parked the same way DeepSeek's MTP head is (see
        // `has_mtp` in deepseek.rs) rather than counted as layer 78.
        let nextn_predict_layers = if matches!(architecture, Architecture::GlmMoeDsa) {
            get_u32(&format!("{}.nextn_predict_layers", arch)).unwrap_or(0) as usize
        } else {
            0
        };
        // Both operands are independently-read metadata, so a malformed file
        // can invert them. Unchecked, that panics in debug and yields a
        // near-`usize::MAX` layer count in release; every other value here
        // surfaces bad metadata as an error, so this does too.
        let num_layers = block_count
            .checked_sub(nextn_predict_layers)
            .ok_or_else(|| ModelError::InvalidMetadata {
                key: format!("{}.nextn_predict_layers", arch),
                message: format!(
                    "nextn_predict_layers ({nextn_predict_layers}) exceeds block_count \
                     ({block_count})"
                ),
            })?;
        if num_layers == 0 {
            return Err(ModelError::InvalidMetadata {
                key: format!("{}.block_count", arch),
                message: format!(
                    "model has no transformer layers (block_count {block_count} minus \
                     nextn_predict_layers {nextn_predict_layers})"
                ),
            });
        }

        // Mamba/Mamba2 have no attention heads; use SSM params or defaults
        let (num_heads, num_kv_heads, head_dim) =
            if matches!(architecture, Architecture::Mamba | Architecture::Mamba2) {
                let nh = get_u32(&format!("{}.attention.head_count", arch)).unwrap_or(1) as usize;
                let nkv = get_u32(&format!("{}.attention.head_count_kv", arch)).unwrap_or(nh as u32)
                    as usize;
                let hd = get_u32(&format!("{}.attention.key_length", arch))
                    .unwrap_or_else(|_| (hidden_size / nh.max(1)) as u32)
                    as usize;
                (nh, nkv, hd)
            } else {
                let nh = get_u32(&format!("{}.attention.head_count", arch))? as usize;
                let nkv = get_u32(&format!("{}.attention.head_count_kv", arch)).unwrap_or(nh as u32)
                    as usize;
                let hd = get_u32(&format!("{}.attention.key_length", arch))
                    .map(|v| v as usize)
                    // `nh` is file-controlled; a zero would divide by zero.
                    .unwrap_or(hidden_size / nh.max(1));
                (nh, nkv, hd)
            };

        let intermediate_size =
            get_u32(&format!("{}.feed_forward_length", arch)).unwrap_or_else(|_| {
                if matches!(architecture, Architecture::Mamba | Architecture::Mamba2) {
                    hidden_size as u32 // Pure Mamba may have no FFN
                } else {
                    (hidden_size * 4 * 2 / 3) as u32
                }
            }) as usize;

        let max_seq_len = get_u32(&format!("{}.context_length", arch)).unwrap_or(2048) as usize;

        let norm_eps_key = format!("{}.attention.layer_norm_rms_epsilon", arch);
        let eps_key = format!("{}.attention.layer_norm_epsilon", arch);
        // Present-but-unparseable epsilon keys are InvalidMetadata (same
        // present-vs-absent rule as `get_f32_or_present`); only truly
        // absent keys take the default.
        for key in [&norm_eps_key, &eps_key] {
            if gguf.data.metadata.contains_key(key) && gguf.data.get_f32_lossy(key).is_none() {
                return Err(ModelError::InvalidMetadata {
                    key: key.clone(),
                    message: "expected a Float32 (or numeric string) value".into(),
                });
            }
        }
        let norm_eps = gguf
            .data
            .get_f32_lossy(&norm_eps_key)
            .or_else(|| gguf.data.get_f32_lossy(&eps_key))
            .unwrap_or(1e-5);

        // Parse RoPE configuration. Present-but-unparseable keys are a
        // loud error (see `get_f32_or_present`); non-finite or
        // non-positive values are rejected too — a zero base NaNs every
        // RoPE table, and a zero/negative linear scale collapses or
        // inverts positions.
        let freq_base_key = format!("{}.rope.freq_base", arch);
        let mut freq_base = get_f32_or_present(&freq_base_key, 10000.0)?;
        if !freq_base.is_finite() || freq_base <= 0.0 {
            return Err(ModelError::InvalidMetadata {
                key: freq_base_key,
                message: format!("rope freq_base {freq_base} must be finite and > 0"),
            });
        }
        let freq_scale_key = format!("{}.rope.scale_linear", arch);
        let freq_scale = get_f32_or_present(&freq_scale_key, 1.0)?;
        if !freq_scale.is_finite() || freq_scale <= 0.0 {
            return Err(ModelError::InvalidMetadata {
                key: freq_scale_key,
                message: format!("rope scale_linear {freq_scale} must be finite and > 0"),
            });
        }

        // Hunyuan NTK-alpha RoPE rescale (v1 dense/MoE only — Hy3 uses plain RoPE).
        if matches!(
            architecture,
            Architecture::HunyuanDense | Architecture::HunyuanMoe
        ) {
            let alpha = get_f32_or(&format!("{}.rope.scaling.alpha", arch), 1.0);
            if alpha != 1.0 {
                freq_base = hunyuan_ntk_alpha_freq_base(freq_base, alpha, head_dim);
            }
        }

        // Determine RoPE type based on architecture
        // NeoX-style RoPE pairs (x[i], x[i+d/2]) — most modern architectures.
        // Normal/LLaMA-style pairs consecutive elements (x[2i], x[2i+1]).
        let rope_type = gguf_rope_type(*architecture);

        // MoE configuration
        let num_experts = get_u32(&format!("{}.expert_count", arch)).unwrap_or(0) as usize;
        let num_experts_per_token =
            get_u32(&format!("{}.expert_used_count", arch)).unwrap_or(0) as usize;
        let expert_intermediate_size =
            get_u32(&format!("{}.expert_feed_forward_length", arch)).unwrap_or(0) as usize;
        // V41 only: the staged GGUFs carry the expert width under the
        // dense `{arch}.feed_forward_length` key (no `expert_*` variant),
        // so the shared read above yields 0 and the builder would refuse
        // the load. Resolve the controller-ruled chain here — this is the
        // only V41 load path with both the raw GGUF keys and the sidecar
        // in scope (`build_deepseek_v41_model` sees only the parsed
        // config). Every other architecture keeps the shared value.
        let expert_intermediate_size = if matches!(architecture, Architecture::DeepSeekV41) {
            resolve_v41_expert_ffn(&gguf.data, arch, expert_intermediate_size, sidecar)?
        } else {
            expert_intermediate_size
        };

        // Attention head dimensions (may differ from hidden_size / num_heads)
        let key_length =
            get_u32(&format!("{}.attention.key_length", arch)).unwrap_or(head_dim as u32) as usize;
        let value_length = get_u32(&format!("{}.attention.value_length", arch))
            .unwrap_or(head_dim as u32) as usize;

        let rope_key = format!("{}.rope.dimension_count", arch);
        let mut rope_n_dims = get_u32(&rope_key).unwrap_or(head_dim as u32) as usize;
        // V41 only: the staged file carries no `rope.dimension_count` key,
        // so the shared read above bottoms out at `head_dim` (512) while
        // the sibling `config.json` carries the real rotated width
        // (`qk_rope_head_dim = 64`). When the GGUF key is absent, prefer
        // the sidecar value. GGUF-present keys always win; other families
        // keep the shared fallback untouched.
        if matches!(architecture, Architecture::DeepSeekV41)
            && !gguf.data.metadata.contains_key(&rope_key)
            && let Some(v) = sidecar.and_then(|s| s.hf.qk_rope_head_dim)
        {
            tracing::warn!(
                "{rope_key} absent; using sidecar {} qk_rope_head_dim ({v})",
                sidecar
                    .map(|s| s.path.display().to_string())
                    .unwrap_or_default(),
            );
            rope_n_dims = v;
        }

        // MRoPE dimension sections (Qwen 3.6: [11, 11, 10, 0])
        let mrope_sections = if let Some(MetadataValue::Array(arr)) = gguf
            .data
            .metadata
            .get(&format!("{}.rope.dimension_sections", arch))
        {
            let sections: Vec<usize> = arr
                .values
                .iter()
                .filter_map(|v| match v {
                    MetadataValue::Int32(n) if *n > 0 => Some(*n as usize),
                    _ => None,
                })
                .collect();
            if sections.is_empty() {
                None
            } else {
                Some(sections)
            }
        } else {
            None
        };

        // DeepSeek-family GGUFs carry YaRN under rope.scaling.* with the
        // mscale folded into yarn_log_multiplier (= 0.1 * mscale; our
        // yarn_get_mscale computes 0.1 * mscale * ln(factor) + 1).
        let (scaling_type, freq_scale, rope_original_max) = if architecture.uses_mla()
            && gguf.data.get_string(&format!("{}.rope.scaling.type", arch)) == Some("yarn")
        {
            (
                RopeScalingType::Yarn,
                {
                    let scaling_factor_key = format!("{}.rope.scaling.factor", arch);
                    let scaling_factor = get_f32_or_present(&scaling_factor_key, 1.0)?;
                    if !scaling_factor.is_finite() || scaling_factor <= 0.0 {
                        return Err(ModelError::InvalidMetadata {
                            key: scaling_factor_key,
                            message: format!(
                                "rope scaling factor {scaling_factor} must be finite and > 0"
                            ),
                        });
                    }
                    scaling_factor
                },
                get_u32(&format!("{}.rope.scaling.original_context_length", arch))
                    .map(|v| v as usize)
                    .unwrap_or(max_seq_len),
            )
        } else {
            (RopeScalingType::None, freq_scale, max_seq_len)
        };
        let yarn_mscale =
            get_f32_or(&format!("{}.rope.scaling.yarn_log_multiplier", arch), 0.1) / 0.1;

        let rope_config = RopeConfig {
            freq_base,
            freq_scale,
            n_dims: rope_n_dims,
            scaling_type,
            original_max_position_embeddings: rope_original_max,
            rope_type,
            mrope_sections,
            yarn_beta_fast: 32.0,
            yarn_beta_slow: 1.0,
            yarn_mscale,
            yarn_mscale_all_dim: yarn_mscale,
        };

        // A1: `{arch}.expert_weights_norm` is read once and routed to
        // whichever field actually consumes it below — the MLA branch
        // (deepseek_moe.norm_topk_prob, absent-key default false) and the
        // non-MLA branch (moe_renormalize_topk, absent-key default is
        // per-family, mirroring hf_config.rs's HF-side rule) are mutually
        // exclusive per architecture, so one read suffices.
        let expert_weights_norm_raw = gguf.data.get_bool(&format!("{}.expert_weights_norm", arch));

        // DeepSeek family (MLA + DeepSeek MoE) metadata. Keys pinned by
        // inspecting mradermacher/DeepSeek-V2-Lite-GGUF: qk_nope is
        // key_length minus the rope dimension count; expert_weights_scale is
        // the routed scaling factor; leading_dense_block_count is
        // first_k_dense_replace. V2 GGUFs carry no scoring/topk keys
        // (softmax + greedy are the V2 semantics); V3 GGUF gating keys get
        // added when we can inspect one.
        let (mla, deepseek_moe) = if architecture.uses_mla() {
            let kv_lora_rank =
                get_u32(&format!("{}.attention.kv_lora_rank", arch)).unwrap_or(0) as usize;
            // Newer deepseek2 conversions (inspected on a Kimi-VL GGUF) put
            // the compressed MQA-view dims in key_length/value_length
            // (kv_lora_rank + rope / kv_lora_rank) and the real per-head
            // dims in key_length_mla/value_length_mla; older ones (our
            // V2-Lite file) store the per-head dims directly with no *_mla
            // keys. Prefer *_mla when present.
            let key_length_mla = get_u32(&format!("{}.attention.key_length_mla", arch))
                .or_else(|_| get_u32(&format!("{}.attention.key_length", arch)))
                .unwrap_or(0) as usize;
            let value_length_mla = get_u32(&format!("{}.attention.value_length_mla", arch))
                .or_else(|_| get_u32(&format!("{}.attention.value_length", arch)))
                .unwrap_or(0) as usize;
            let qk_rope = get_u32(&format!("{}.rope.dimension_count", arch)).unwrap_or(0) as usize;
            let mla = crate::model::MlaConfig {
                q_lora_rank: get_u32(&format!("{}.attention.q_lora_rank", arch))
                    .ok()
                    .map(|v| v as usize),
                kv_lora_rank,
                qk_nope_head_dim: key_length_mla.saturating_sub(qk_rope),
                qk_rope_head_dim: qk_rope,
                v_head_dim: value_length_mla,
            };
            // MLA/DeepSeek-family absent-key default is false (V2 semantics
            // — raw softmax weights, no renormalization).
            let norm_topk = expert_weights_norm_raw.unwrap_or(false);
            // expert_gating_func: 2 = sigmoid (V3 family, pinned from a real
            // GigaChat3 V3 GGUF), 4 = sqrtsoftplus (V4 family, pinned from a
            // real DeepSeek-V4-Flash-0731 UD-Q4_K_XL GGUF), absent = softmax
            // (V2). A present-but-unknown id is a loud error: silently
            // routing with the wrong scorer picks wrong experts with no
            // signal. Sigmoid and sqrtsoftplus always pair with noaux_tc
            // selection (the exp_probs_b bias).
            const GATING_SOFTMAX: u32 = 1;
            const GATING_SIGMOID: u32 = 2;
            const GATING_SQRTSOFTPLUS: u32 = 4;
            let gating_key = format!("{}.expert_gating_func", arch);
            let (scoring_func, topk_method) = match gguf.data.get_u32(&gating_key) {
                // Absent key (V2): softmax + greedy. A present-but-wrongly
                // typed key must NOT take this arm: silently routing V2 on
                // a corrupt id picks wrong experts with no signal.
                None if !gguf.data.metadata.contains_key(&gating_key) => (
                    crate::model::ScoringFunc::Softmax,
                    crate::model::TopkMethod::Greedy,
                ),
                None => {
                    return Err(ModelError::InvalidMetadata {
                        key: gating_key,
                        message: format!(
                            "expected Uint32 gating id ({}=softmax, {}=sigmoid, \
                             {}=sqrtsoftplus)",
                            GATING_SOFTMAX, GATING_SIGMOID, GATING_SQRTSOFTPLUS
                        ),
                    });
                }
                Some(GATING_SQRTSOFTPLUS) => (
                    crate::model::ScoringFunc::SqrtSoftplus,
                    crate::model::TopkMethod::NoauxTc,
                ),
                Some(GATING_SIGMOID) => (
                    crate::model::ScoringFunc::Sigmoid,
                    crate::model::TopkMethod::NoauxTc,
                ),
                Some(GATING_SOFTMAX) => (
                    crate::model::ScoringFunc::Softmax,
                    crate::model::TopkMethod::Greedy,
                ),
                Some(other) => {
                    return Err(ModelError::InvalidMetadata {
                        key: format!("{}.expert_gating_func", arch),
                        message: format!(
                            "unknown gating id {other} (expected \
                             {GATING_SOFTMAX}=softmax, {GATING_SIGMOID}=sigmoid, \
                             {GATING_SQRTSOFTPLUS}=sqrtsoftplus)"
                        ),
                    });
                }
            };
            let deepseek_moe = crate::model::DeepSeekMoeConfig {
                n_shared_experts: get_u32(&format!("{}.expert_shared_count", arch)).unwrap_or(0)
                    as usize,
                first_k_dense_replace: get_u32(&format!("{}.leading_dense_block_count", arch))
                    .unwrap_or(0) as usize,
                moe_layer_freq: 1,
                routed_scaling_factor: get_f32_or_present(
                    &format!("{}.expert_weights_scale", arch),
                    1.0,
                )?,
                scoring_func,
                topk_method,
                norm_topk_prob: norm_topk,
                // expert_group_count/expert_group_used_count (GLM-5.2's
                // routing-group keys — DeepSeek V2/V3 GGUFs we've inspected
                // don't carry these, so absent defaults to 1/1 = no
                // grouping, matching prior behavior for those families).
                n_group: get_u32(&format!("{}.expert_group_count", arch)).unwrap_or(1) as usize,
                topk_group: get_u32(&format!("{}.expert_group_used_count", arch)).unwrap_or(1)
                    as usize,
            };
            (mla, deepseek_moe)
        } else {
            (
                crate::model::MlaConfig::default(),
                crate::model::DeepSeekMoeConfig::default(),
            )
        };

        // Architecture-specific configuration
        let has_combined_qkv = architecture.has_combined_qkv();
        let uses_layer_norm = architecture.uses_layer_norm();
        let uses_gelu = architecture.uses_gelu();
        let has_ffn_gate = !architecture.has_no_gate_ffn();

        // Gemma2 logit softcapping
        let attn_logit_softcap = get_f32_or(&format!("{}.attn_logit_softcapping", arch), 0.0);
        let final_logit_softcap = get_f32_or(&format!("{}.final_logit_softcapping", arch), 0.0);
        let sliding_window =
            get_u32(&format!("{}.attention.sliding_window", arch)).unwrap_or(0) as usize;

        // Some architectures default to attention bias
        let attention_bias = matches!(
            architecture,
            Architecture::Qwen
                | Architecture::Qwen2
                | Architecture::Qwen2Moe
                | Architecture::Phi2
                | Architecture::Phi3
                | Architecture::PhiMoe
                | Architecture::GPTNeoX
                | Architecture::GPTJ
                | Architecture::Falcon
                | Architecture::BLOOM
                | Architecture::MPT
                | Architecture::OPT
                | Architecture::GPT2
                | Architecture::StableLM
                | Architecture::Baichuan
        );

        let mlp_bias = matches!(
            architecture,
            Architecture::GPT2
                | Architecture::GPTJ
                | Architecture::GPTNeoX
                | Architecture::BLOOM
                | Architecture::OPT
                | Architecture::StableLM
                | Architecture::Phi2
                | Architecture::Phi3
        );

        // Parallel residual: attention and FFN both computed from norm(x), added to residual.
        // Phi-3/Phi-4/PhiMoe use sequential residual (separate attn_norm + ffn_norm).
        // StableLM varies per checkpoint (HF `use_parallel_residual`: false
        // for StableLM-2 1.6B and 3B-4e1t, true for 12B), and the GGUF key
        // is unreliable (a sequential zephyr-3b file says true), so it is
        // decided by the file's own layout: a parallel block has no separate
        // FFN norm.
        let use_parallel_residual = matches!(
            architecture,
            Architecture::GPTNeoX
                | Architecture::GPTJ
                | Architecture::Phi
                | Architecture::Phi2
                | Architecture::CodeShell
        ) || (matches!(architecture, Architecture::StableLM)
            && stablelm_is_parallel(gguf.data.tensors.iter().map(|t| t.name.as_str())));

        // Activation type
        let hidden_act = if architecture.uses_gelu() {
            ActivationType::GELU
        } else {
            ActivationType::SiLU
        };

        // `qwen4exp` schedule, hyper-connection, indexer and PLE metadata.
        // Strict by design: every listed key is required and bad values are
        // named errors (see `parse_qwen4exp_config`). `None` for every other
        // family.
        let (qwen4exp_cfg, qsa_cfg) = if matches!(architecture, Architecture::Qwen4Exp) {
            let (q, s) = Self::parse_qwen4exp_config(&gguf.data, arch)?;
            (Some(q), Some(s))
        } else {
            (None, None)
        };

        let mut config = ModelConfig {
            vocab_size,
            hidden_size,
            intermediate_size,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            max_seq_len,
            norm_eps,
            rope_config,
            use_parallel_residual,
            hidden_act,
            attention_bias,
            mlp_bias,
            tie_word_embeddings: gguf
                .data
                .get_string("general.tie_word_embeddings")
                .map(|s| s == "true")
                .unwrap_or(false),
            num_experts,
            num_experts_per_token,
            expert_intermediate_size,
            // A1: for MLA architectures this field is inert (the MLA
            // branch's actual renormalize flag lives in
            // deepseek_moe.norm_topk_prob above) — stamp `true` as a
            // harmless placeholder rather than re-deriving a value nothing
            // reads. For non-MLA MoE, the absent-key default is per-family:
            // HF's Qwen2MoeConfig class defaults norm_topk_prob to False;
            // every other MoE family (Qwen3-MoE, etc.) defaults to True —
            // see hf_config.rs's mirror of this rule. C4: promote to an
            // Architecture method if a third family disagrees.
            moe_renormalize_topk: if architecture.uses_mla() {
                true
            } else {
                expert_weights_norm_raw.unwrap_or(!matches!(architecture, Architecture::Qwen2Moe))
            },
            // Limitation, by design: `mlp_only_layers` and
            // `decoder_sparse_step` are not read from GGUF metadata. HF's
            // `to_model_config` (hf_config.rs) reads both from config.json for
            // the same architectures, but no GGUF metadata key names for them
            // have been pinned by inspection of a real file — the clean-room
            // policy forbids inventing key names from a converter's source, so
            // the defaults below (every non-MLA MoE layer is unconditionally
            // MoE, no sparse stride) stand for GGUF-loaded models until a real
            // GGUF that carries these fields is inspected. SafeTensors-loaded
            // models of the same architectures get the real values.
            mlp_only_layers: Vec::new(),
            decoder_sparse_step: 1,
            key_length,
            value_length,
            ssm_d_inner: get_u32(&format!("{}.ssm.inner_size", arch)).unwrap_or(0) as usize,
            ssm_d_state: get_u32(&format!("{}.ssm.state_size", arch)).unwrap_or(0) as usize,
            ssm_n_group: {
                let g = get_u32(&format!("{}.ssm.group_count", arch)).unwrap_or(0) as usize;
                // Mamba1 has no group_count; default to 1
                if g == 0 && matches!(architecture, Architecture::Mamba | Architecture::Mamba2) {
                    1
                } else {
                    g
                }
            },
            ssm_dt_rank: get_u32(&format!("{}.ssm.time_step_rank", arch)).unwrap_or(0) as usize,
            ssm_conv_kernel: get_u32(&format!("{}.ssm.conv_kernel", arch)).unwrap_or(0) as usize,
            attn_logit_softcap,
            final_logit_softcap,
            sliding_window,
            pooling_type: gguf.data.get_integer(&format!("{arch}.pooling_type")),
            has_combined_qkv,
            uses_layer_norm,
            uses_gelu,
            has_ffn_gate,
            attention_layer_configs: None,
            kv_source_layer: None,
            mla,
            deepseek_moe,
            dsa: None,
            kda: None,
            v4_attn: Self::parse_v4_attn(&gguf.data, arch, architecture, num_layers)?,
            v41_attn: parse_v41_attn_with_sidecar(
                &gguf.data,
                arch,
                architecture,
                num_layers,
                sidecar,
            )?,
            // DeepSeek V4 clamped SwiGLU (`{arch}.swiglu_clamp_exp` for
            // routed experts, `{arch}.swiglu_clamp_shexp` for the shared
            // expert; pinned from the real V4-Flash-0731 GGUF, 43 entries
            // each). Absent on every other family -> empty -> unclamped.
            // A present-but-malformed key is a loud error, never a silent
            // unclamp: clamping changes outputs ~300x in the extreme, so
            // "parse what you can" would corrupt inference quietly.
            qsa: qsa_cfg,
            qwen4exp: qwen4exp_cfg,
            swiglu_clamp: Self::parse_swiglu_clamp(&gguf.data, arch, architecture, num_layers)?,
            // Evaluated after v4_attn/swiglu_clamp (struct fields run
            // top-to-bottom): schedule/clamp errors, pinned by tests,
            // fire before hyper-connection errors.
            mhc: Self::parse_v4_mhc(&gguf.data, arch, architecture)?,
            num_nextn_predict_layers: nextn_predict_layers,
        };

        // Gemma 4: heterogeneous attention layers.
        //
        // GGUF convention: unsuffixed keys = global attention, `_swa` = sliding window.
        // The per-layer pattern is an explicit bool array (sliding_window_pattern),
        // not a fixed period.
        if architecture.has_heterogeneous_attention() {
            // Global attention params (the GGUF "default" keys)
            let global_head_dim = config.head_dim; // key_length = 512
            let global_kv_heads = config.num_kv_heads; // head_count_kv = 1
            let global_rope_freq_base = config.rope_config.freq_base; // rope.freq_base = 1e6
            // Global RoPE dims: the GGUF dimension_count may report the full head_dim
            // (e.g., 512), but Gemma 4 uses rope_freqs.weight to mask out dimensions.
            // Entries with value ~1.0 are active; entries with 1e30 are frozen.
            // Count active pairs to get the actual rotated dimension count.
            // Global RoPE dims: the GGUF dimension_count may report the full head_dim
            // (e.g., 512), but Gemma 4 uses rope_freqs.weight to mask out dimensions.
            // Entries with value ~1.0 are active; entries with 1e30 are frozen.
            // Count active pairs to get the actual rotated dimension count.
            let global_rope_dims = if let Some(data) = gguf.tensor_data("rope_freqs.weight") {
                let floats: &[f32] = bytemuck::cast_slice(data);
                let active_pairs = floats.iter().filter(|&&v| v < 1e10).count();
                active_pairs * 2
            } else {
                get_u32(&format!("{}.rope.dimension_count", arch)).unwrap_or(global_head_dim as u32)
                    as usize
            };

            // Sliding window attention params (_swa suffix)
            let swa_head_dim = get_u32(&format!("{}.attention.key_length_swa", arch))
                .unwrap_or(global_head_dim as u32) as usize;
            let swa_kv_heads = get_u32(&format!("{}.attention.head_count_kv_swa", arch))
                .unwrap_or(global_kv_heads as u32) as usize;
            let swa_rope_freq_base = get_f32_or(
                &format!("{}.rope.freq_base_swa", arch),
                global_rope_freq_base,
            );
            let swa_rope_dims = get_u32(&format!("{}.rope.dimension_count_swa", arch))
                .unwrap_or(swa_head_dim as u32) as usize;
            let sliding_window = config.sliding_window;

            // Per-layer pattern: bool array where true = SWA, false = global
            let swa_pattern: Vec<bool> = if let Some(MetadataValue::Array(arr)) = gguf
                .data
                .metadata
                .get(&format!("{}.attention.sliding_window_pattern", arch))
            {
                arr.values
                    .iter()
                    .map(|v| matches!(v, MetadataValue::Bool(true)))
                    .collect()
            } else {
                // Fallback: 5 SWA + 1 global repeating pattern
                (0..config.num_layers).map(|i| i % 6 != 5).collect()
            };

            // `head_count_kv` may be a per-layer array (Gemma 4: 8 KV heads for
            // sliding layers, 1 for global). The scalar `get_u32` returns None for
            // an array, so `num_kv_heads` above fell back to `num_heads` and the
            // `_swa` scalar keys are absent. Recover the per-type counts from the
            // array, indexed by the sliding-window pattern.
            let (swa_kv_heads, global_kv_heads) = match gguf
                .data
                .get_u32_array(&format!("{}.attention.head_count_kv", arch))
                .filter(|v| v.len() == config.num_layers)
            {
                Some(per_layer) => {
                    let swa = swa_pattern
                        .iter()
                        .position(|&s| s)
                        .map(|i| per_layer[i] as usize)
                        .unwrap_or(swa_kv_heads);
                    let global = swa_pattern
                        .iter()
                        .position(|&s| !s)
                        .map(|i| per_layer[i] as usize)
                        .unwrap_or(global_kv_heads);
                    (swa, global)
                }
                None => (swa_kv_heads, global_kv_heads),
            };
            // Keep the scalar config consistent with the global ("default") layer.
            config.num_kv_heads = global_kv_heads;

            config.attention_layer_configs =
                Some(ModelConfig::build_attention_layer_configs_from_pattern(
                    &swa_pattern,
                    swa_head_dim,
                    swa_kv_heads,
                    swa_rope_freq_base,
                    swa_rope_dims,
                    sliding_window,
                    global_head_dim,
                    global_kv_heads,
                    global_rope_freq_base,
                    global_rope_dims,
                ));

            // Shared KV layers: type-specific mapping.
            // Shared SWA layers reuse the last KV-owning SWA layer's cache.
            // Shared global layers reuse the last KV-owning global layer's cache.
            let shared_layers =
                get_u32(&format!("{}.attention.shared_kv_layers", arch)).unwrap_or(0) as usize;
            if shared_layers > 0 {
                config.kv_source_layer = Some(ModelConfig::build_kv_source_mapping(
                    config.num_layers,
                    shared_layers,
                    config.attention_layer_configs.as_ref().unwrap(),
                ));
            }
        }

        // Hunyuan CLA: cross-layer KV sharing (v1 dense/MoE only).
        if matches!(
            architecture,
            Architecture::HunyuanDense | Architecture::HunyuanMoe
        ) {
            let cla_share_factor =
                get_u32(&format!("{}.attention.cla_share_factor", arch)).unwrap_or(1) as usize;
            if cla_share_factor > 1 {
                config.kv_source_layer = Some(ModelConfig::build_cla_kv_source_mapping(
                    config.num_layers,
                    cla_share_factor,
                ));
            }
        }

        config
            .validate_kv_source_layer()
            .map_err(ModelError::ConfigError)?;

        // Hunyuan-v1-MoE: softmax-gated MoE with 1 shared + N routed
        // experts, no bias, no expert grouping. Reuses DeepSeekMoeLayer's
        // gating math rather than a third MoE implementation.
        if matches!(architecture, Architecture::HunyuanMoe) {
            config.deepseek_moe = DeepSeekMoeConfig {
                n_shared_experts: get_u32(&format!("{}.expert_shared_count", arch)).unwrap_or(0)
                    as usize,
                first_k_dense_replace: get_u32(&format!("{}.leading_dense_block_count", arch))
                    .unwrap_or(0) as usize,
                moe_layer_freq: 1,
                routed_scaling_factor: 1.0,
                scoring_func: ScoringFunc::Softmax,
                topk_method: TopkMethod::Greedy,
                norm_topk_prob: true,
                n_group: 1,
                topk_group: 1,
            };
        }

        // Hy3: sigmoid-gated MoE with an aux-loss-free expert-routing bias
        // (NoauxTc), 1 shared + N routed experts, no expert grouping.
        // Hardcoded here (unlike hf_config.rs's Hy3 MoE-wiring block, which
        // derives scoring_func/topk_method from moe_router_use_sigmoid/
        // moe_router_enable_expert_bias) because GGUF metadata has no
        // boolean-equivalent keys yet to derive from — if a future Hy3
        // GGUF exposes such keys, update this block to read them the same
        // way hf_config.rs does, to keep the two loading paths consistent.
        if matches!(architecture, Architecture::Hy3) {
            config.deepseek_moe = DeepSeekMoeConfig {
                n_shared_experts: get_u32(&format!("{}.expert_shared_count", arch)).unwrap_or(0)
                    as usize,
                first_k_dense_replace: get_u32(&format!("{}.leading_dense_block_count", arch))
                    .unwrap_or(0) as usize,
                moe_layer_freq: 1,
                // Hy3's routed_scaling_factor (2.826) has no known GGUF
                // metadata key convention yet (no public Hy3 GGUF exists to
                // confirm one against) — hardcoded like Hunyuan-v1-MoE's
                // block above hardcodes its own scaling factor. Replace
                // with a real metadata-key read once a GGUF exists.
                routed_scaling_factor: 2.826,
                scoring_func: ScoringFunc::Sigmoid,
                topk_method: TopkMethod::NoauxTc,
                norm_topk_prob: true,
                n_group: 1,
                topk_group: 1,
            };
        }

        // GLM-5.2 DSA "lightning indexer" — layered on top of the
        // DeepSeek-V3.2-shaped MLA + MoE base filled above. Keys pinned by
        // inspecting the real unsloth/GLM-5.2-GGUF Q8_0 file.
        if matches!(architecture, Architecture::GlmMoeDsa) {
            let index_n_heads =
                get_u32(&format!("{}.attention.indexer.head_count", arch))? as usize;
            let index_head_dim =
                get_u32(&format!("{}.attention.indexer.key_length", arch))? as usize;

            // Same bound as the HF config.json path (hf_config.rs) — these
            // two GGUF metadata values are just as attacker-controlled as
            // their config.json counterparts and size the same per-layer
            // `[max_seq_len, index_head_dim]` DSA indexer buffer, so an
            // unbounded value lets a crafted GGUF request an arbitrarily
            // large allocation (CWE-789) whose sizing multiplication can
            // itself wrap in a release build (CWE-190). Real GLM-5.2 ships
            // `index_head_dim: 128` / `index_n_heads: 32`; the module-level
            // MAX_INDEX_* ceilings give an 8x/128x margin over that so no
            // real model can hit them.
            if index_head_dim > MAX_INDEX_HEAD_DIM {
                return Err(ModelError::InvalidMetadata {
                    key: format!("{}.attention.indexer.key_length", arch),
                    message: format!(
                        "index_head_dim {index_head_dim} exceeds supported maximum \
                         {MAX_INDEX_HEAD_DIM}"
                    ),
                });
            }
            if index_n_heads > MAX_INDEX_N_HEADS {
                return Err(ModelError::InvalidMetadata {
                    key: format!("{}.attention.indexer.head_count", arch),
                    message: format!(
                        "index_n_heads {index_n_heads} exceeds supported maximum \
                         {MAX_INDEX_N_HEADS}"
                    ),
                });
            }

            let index_topk = get_u32(&format!("{}.attention.indexer.top_k", arch))? as usize;

            // top-k 0 selects no positions at all, which makes every MLA
            // attention output exactly zero (empty selection => kv_len 0 =>
            // denom 0.0) and produces garbage logits with no error. The CLI
            // rejects `--dsa-topk 0` for the same reason; a model file must
            // not be able to smuggle the same value in behind that guard.
            if index_topk == 0 {
                return Err(ModelError::InvalidMetadata {
                    key: format!("{}.attention.indexer.top_k", arch),
                    message: "indexer top-k must be at least 1 (top-k 0 would select no \
                              positions at all, zeroing every attention output)"
                        .into(),
                });
            }

            // Every real GLM-5.2 GGUF seen so far (unsloth/GLM-5.2-GGUF)
            // drops the DSA schedule keys: no `indexer_types`, no
            // topk-frequency and no skip-offset metadata, only a complete
            // `blk.N.indexer.*` weight set for every layer. That complete
            // weight set is a conversion artifact of the GGUF format, not
            // evidence about the reference schedule: per arXiv 2603.12201
            // §3, a `Shared` layer has NO indexer at all in the reference
            // design, so "every layer carries indexer weights" cannot mean
            // "every layer runs the indexer" — that exact inference was made
            // once for this codebase and shipped as a bug (every layer was
            // sent through its own indexer instead of inheriting the
            // preceding `Full` layer's selection). So when the schedule keys
            // are absent, the schedule cannot be read off the file at all —
            // it falls back to the published `zai-org/GLM-5.2` `config.json`
            // (`index_topk_freq: 4`, `index_skip_topk_offset: 3`), which is
            // model-specific knowledge deliberately encoded for the
            // `glm-dsa` architecture. That published pattern is itself the
            // result of a per-checkpoint greedy search (arXiv 2603.12201
            // §3.1), not a formula GLM-5.2 derives from its own architecture,
            // so it is pinned here as GLM-5.2-specific fact, not generalized
            // to other `glm-dsa`-tagged checkpoints. Falling back to
            // `freq: 1, offset: 0` instead (what this did before CAI-41)
            // makes every layer compute its own selection, which selects
            // different keys per layer and diverges from the reference
            // model — and made the GGUF and SafeTensors paths disagree for
            // the same checkpoint, which matters because the real-model
            // parity capstone runs on the GGUF.
            //
            // A future conversion COULD start emitting these keys (or a
            // differently-cadenced `glm-dsa` checkpoint could ship one), so
            // they are attempted first and the GLM-5.2 pin is only the
            // fallback, not an override — silently forcing GLM-5.2's
            // schedule onto a file with a different cadence would produce
            // wrong attention, not merely extra work, with nothing in the
            // file to contradict it.
            //
            // `leading_dense_block_count` IS carried, and is already read
            // into `deepseek_moe.first_k_dense_replace` above; the schedule
            // needs the same number (see `DsaConfig::layer_is_scheduled`).
            const GLM52_INDEX_TOPK_FREQ: u32 = 4;
            const GLM52_INDEX_SKIP_TOPK_OFFSET: u32 = 3;
            let index_topk_freq = gguf
                .data
                .get_u32(&format!("{}.attention.indexer.topk_frequency", arch));
            let index_skip_topk_offset = gguf
                .data
                .get_u32(&format!("{}.attention.indexer.skip_topk_offset", arch));
            if index_topk_freq.is_none() || index_skip_topk_offset.is_none() {
                tracing::warn!(
                    "GGUF carries no `{arch}.attention.indexer.topk_frequency` / \
                     `.skip_topk_offset` metadata; falling back to GLM-5.2's \
                     published schedule (index_topk_freq: {GLM52_INDEX_TOPK_FREQ}, \
                     index_skip_topk_offset: {GLM52_INDEX_SKIP_TOPK_OFFSET}) — a \
                     different `glm-dsa` checkpoint with a different indexer \
                     cadence will silently get the wrong schedule"
                );
            }
            let index_topk_freq = index_topk_freq.unwrap_or(GLM52_INDEX_TOPK_FREQ) as usize;
            let index_skip_topk_offset =
                index_skip_topk_offset.unwrap_or(GLM52_INDEX_SKIP_TOPK_OFFSET) as usize;

            // `index_share_for_mtp_iteration` is pinned `true` from the same
            // published `zai-org/GLM-5.2` `config.json` as the freq/offset
            // values above — not inferred from whether the MTP block's
            // `blk.{num_layers}.indexer.*` weights are present. Those
            // weights are present either way (the GGUF always carries a
            // complete indexer for the MTP block), so their presence can't
            // distinguish "shares the main model's last selection" from
            // "runs its own indexer"; only the published config says which
            // one GLM-5.2 actually does. Output is unaffected regardless —
            // MTP is exact, every emitted token is the main model's own, so
            // a different draft path only changes the acceptance count —
            // but the schedule should still say what the reference model
            // does, not what happens to compile.
            config.dsa = Some(DsaConfig {
                index_n_heads,
                index_head_dim,
                index_topk,
                index_topk_freq,
                index_skip_topk_offset,
                first_k_dense_replace: config.deepseek_moe.first_k_dense_replace,
                rope_interleave: true,
                index_share_for_mtp_iteration: true,
                layer_types: None,
            });
        }

        Ok(config)
    }

    /// Get the model configuration
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Get mutable reference to model configuration (e.g., to clamp context length).
    pub fn config_mut(&mut self) -> &mut ModelConfig {
        &mut self.config
    }

    /// Get the detected architecture
    pub fn architecture(&self) -> Architecture {
        self.architecture
    }

    /// Build the model from loaded weights.
    ///
    /// Delegates to the format-independent [`build_llama_model`] free function
    /// via the [`ModelSource`] trait, so that SafeTensors and other loaders can
    /// reuse the same layer assembly logic.
    pub fn build_model(self) -> ModelResult<LlamaModel> {
        self.build_model_ref()
    }

    /// Build the model without consuming the loader, so it can be built again.
    ///
    /// A fused GPU engine consumes the model it is given, even when it fails
    /// to start; the engine builds a fresh copy to hand to the next backend.
    pub fn build_model_ref(&self) -> ModelResult<LlamaModel> {
        let model = build_llama_model(self)?;
        if let Some(store) = &self.expert_store {
            store
                .validate_budget(self.config.num_experts_per_token)
                .map_err(ModelError::ConfigError)?;
        }
        Ok(model)
    }

    /// Build a BERT encoder-only model from loaded weights
    pub fn build_bert_model(self) -> ModelResult<BertModel> {
        let token_embedding = self.load_tensor("token_embd.weight")?;

        let position_embedding = self.try_load_tensor("position_embd.weight")?;
        let token_type_embedding = self.try_load_tensor("token_types.weight")?;

        // Embedding normalization
        let embed_norm = if let Some(w) = self.try_load_tensor("token_embd_norm.weight")? {
            if let Some(b) = self.try_load_tensor("token_embd_norm.bias")? {
                Some(NormLayer::Layer(LayerNorm::new(
                    w,
                    b,
                    self.config.norm_eps,
                )?))
            } else {
                Some(NormLayer::RMS(RMSNorm::new(w, self.config.norm_eps)?))
            }
        } else {
            None
        };

        let mut layers = Vec::with_capacity(self.config.num_layers);
        for i in 0..self.config.num_layers {
            let prefix = format!("blk.{}", i);

            // Attention normalization: try attn_output_norm (BERT) then attn_norm
            let attn_norm_w =
                match self.try_load_tensor(&format!("{}.attn_output_norm.weight", prefix))? {
                    Some(t) => Some(t),
                    None => self.try_load_tensor(&format!("{}.attn_norm.weight", prefix))?,
                }
                .ok_or_else(|| ModelError::MissingTensor(format!("{}.attn_norm.weight", prefix)))?;
            let attn_norm_b =
                match self.try_load_tensor(&format!("{}.attn_output_norm.bias", prefix))? {
                    Some(t) => Some(t),
                    None => self.try_load_tensor(&format!("{}.attn_norm.bias", prefix))?,
                };
            let attn_norm = if let Some(b) = attn_norm_b {
                NormLayer::Layer(LayerNorm::new(attn_norm_w, b, self.config.norm_eps)?)
            } else {
                NormLayer::RMS(RMSNorm::new(attn_norm_w, self.config.norm_eps)?)
            };

            // Load Q, K, V (combined or separate)
            let (wq, wk, wv) =
                if let Some(qkv) = self.try_load_tensor(&format!("{}.attn_qkv.weight", prefix))? {
                    // Split combined QKV for BERT
                    let num_heads = self.config.num_heads;
                    let head_dim = self.config.head_dim;
                    let hidden = self.config.hidden_size;
                    let q_size = num_heads * head_dim;
                    let k_size = num_heads * head_dim;
                    let v_size = num_heads * head_dim;

                    let qkv_f32 = if qkv.dtype() == DType::F32 {
                        qkv.as_f32()?.to_vec()
                    } else {
                        let backend = crate::backend::default_backend();
                        let mut deq = Tensor::zeros(vec![qkv.numel()], DType::F32);
                        backend
                            .dequantize(&qkv, &mut deq)
                            .map_err(|e| ModelError::ConfigError(format!("Dequant QKV: {}", e)))?;
                        deq.as_f32()?.to_vec()
                    };

                    // GGUF layout: ne[0]=hidden (innermost), ne[1]=total (outer).
                    // Q/K/V occupy contiguous rows: first q_size rows, then k_size, then v_size.
                    let q_start = 0;
                    let k_start_off = q_size * hidden;
                    let v_start_off = (q_size + k_size) * hidden;

                    let qkv_bias = self.try_load_tensor(&format!("{}.attn_qkv.bias", prefix))?;
                    let (qb, kb, vb) = if let Some(ref b) = qkv_bias {
                        let bd = b.as_f32()?;
                        (
                            Some(Tensor::from_f32(&bd[..q_size], vec![q_size])?),
                            Some(Tensor::from_f32(
                                &bd[q_size..q_size + k_size],
                                vec![k_size],
                            )?),
                            Some(Tensor::from_f32(&bd[q_size + k_size..], vec![v_size])?),
                        )
                    } else {
                        (None, None, None)
                    };

                    (
                        Linear::new(
                            Tensor::from_f32(
                                &qkv_f32[q_start..q_start + q_size * hidden],
                                vec![hidden, q_size],
                            )?,
                            qb,
                        )?,
                        Linear::new(
                            Tensor::from_f32(
                                &qkv_f32[k_start_off..k_start_off + k_size * hidden],
                                vec![hidden, k_size],
                            )?,
                            kb,
                        )?,
                        Linear::new(
                            Tensor::from_f32(
                                &qkv_f32[v_start_off..v_start_off + v_size * hidden],
                                vec![hidden, v_size],
                            )?,
                            vb,
                        )?,
                    )
                } else {
                    let qb = self.try_load_tensor(&format!("{}.attn_q.bias", prefix))?;
                    let kb = self.try_load_tensor(&format!("{}.attn_k.bias", prefix))?;
                    let vb = self.try_load_tensor(&format!("{}.attn_v.bias", prefix))?;
                    (
                        Linear::new(self.load_tensor(&format!("{}.attn_q.weight", prefix))?, qb)?,
                        Linear::new(self.load_tensor(&format!("{}.attn_k.weight", prefix))?, kb)?,
                        Linear::new(self.load_tensor(&format!("{}.attn_v.weight", prefix))?, vb)?,
                    )
                };

            let wo_bias = self.try_load_tensor(&format!("{}.attn_output.bias", prefix))?;
            let wo = Linear::new(
                self.load_tensor(&format!("{}.attn_output.weight", prefix))?,
                wo_bias,
            )?;

            // FFN normalization: try layer_output_norm (BERT) then ffn_norm
            let ffn_norm_w =
                match self.try_load_tensor(&format!("{}.layer_output_norm.weight", prefix))? {
                    Some(t) => Some(t),
                    None => self.try_load_tensor(&format!("{}.ffn_norm.weight", prefix))?,
                }
                .ok_or_else(|| ModelError::MissingTensor(format!("{}.ffn_norm.weight", prefix)))?;
            let ffn_norm_b =
                match self.try_load_tensor(&format!("{}.layer_output_norm.bias", prefix))? {
                    Some(t) => Some(t),
                    None => self.try_load_tensor(&format!("{}.ffn_norm.bias", prefix))?,
                };
            let ffn_norm = if let Some(b) = ffn_norm_b {
                NormLayer::Layer(LayerNorm::new(ffn_norm_w, b, self.config.norm_eps)?)
            } else {
                NormLayer::RMS(RMSNorm::new(ffn_norm_w, self.config.norm_eps)?)
            };

            let ffn_up_bias = self.try_load_tensor(&format!("{}.ffn_up.bias", prefix))?;
            let ffn_up = Linear::new(
                self.load_tensor(&format!("{}.ffn_up.weight", prefix))?,
                ffn_up_bias,
            )?;
            let ffn_down_bias = self.try_load_tensor(&format!("{}.ffn_down.bias", prefix))?;
            let ffn_down = Linear::new(
                self.load_tensor(&format!("{}.ffn_down.weight", prefix))?,
                ffn_down_bias,
            )?;

            layers.push(BertLayer {
                attn_norm,
                wq,
                wk,
                wv,
                wo,
                num_heads: self.config.num_heads,
                head_dim: self.config.head_dim,
                ffn_norm,
                ffn_up,
                ffn_down,
            });
        }

        BertModel::new(
            self.config,
            token_embedding,
            position_embedding,
            token_type_embedding,
            embed_norm,
            layers,
            self.architecture,
        )
    }

    /// Get the DeltaNet config for creating recurrent state (Qwen3Next).
    /// Returns None if the model has no SSM layers or is Mamba.
    pub fn deltanet_config(&self) -> Option<DeltaNetConfig> {
        deltanet_config_from_source(self)
    }

    /// Get the recurrent config (DeltaNet or Mamba) for creating inference context.
    pub fn recurrent_config(&self) -> Option<super::deltanet::RecurrentConfig> {
        if !self.config.has_ssm() {
            return None;
        }
        if self.architecture == Architecture::Mamba2 {
            mamba2_config_from(&self.config)
                .ok()
                .map(super::deltanet::RecurrentConfig::Mamba2)
        } else if self.architecture == Architecture::Mamba {
            Some(super::deltanet::RecurrentConfig::Mamba(MambaConfig {
                d_inner: self.config.ssm_d_inner,
                d_state: self.config.ssm_d_state,
                dt_rank: self.config.ssm_dt_rank,
                conv_kernel: self.config.ssm_conv_kernel.max(1),
            }))
        } else {
            self.deltanet_config()
                .map(super::deltanet::RecurrentConfig::DeltaNet)
        }
    }

    /// Try to load a tensor from the GGUF file, returning None if not found.
    /// This is the GGUF-specific implementation used by the [`ModelSource`] trait.
    fn gguf_try_load_tensor(&self, name: &str) -> ModelResult<Option<Tensor>> {
        // Resolve the bare canonical name against both the bare and the
        // `.weight`-suffixed storage (the latter is what the files carry).
        let Some((resolved, tensor_info)) = self.gguf.data.get_tensor_resolved(name) else {
            return Ok(None);
        };
        let Some(tensor_data) = self.gguf.tensor_data(resolved) else {
            return Err(ModelError::ConfigError(format!(
                "tensor {resolved}: present in the index but its byte range is unreadable (missing or truncated shard?)"
            )));
        };

        let shape: Vec<usize> = tensor_info.dims.iter().map(|&d| d as usize).collect();
        let dtype = DType::from(tensor_info.dtype);

        // Present-but-undecodable is an error, never absence: callers
        // read `None` as "the checkpoint does not have this" and route
        // around it (a corrupt `ffn_gate_tid2eid` would silently fall
        // back to bias routing). Size/shape mismatches name the tensor.
        Tensor::new(tensor_data.to_vec(), shape, dtype)
            .map(|mut t| {
                t.set_name(resolved);
                Some(t)
            })
            .map_err(|e| ModelError::ConfigError(format!("tensor {name}: {e}")))
    }

    /// Load a tensor from the GGUF file.
    /// This is the GGUF-specific implementation used by the [`ModelSource`] trait.
    fn gguf_load_tensor(&self, name: &str) -> ModelResult<Tensor> {
        let (resolved, tensor_info) = self
            .gguf
            .data
            .get_tensor_resolved(name)
            .ok_or_else(|| ModelError::MissingTensor(name.into()))?;

        let tensor_data = self
            .gguf
            .tensor_data(resolved)
            .ok_or_else(|| ModelError::MissingTensor(name.into()))?;

        let shape: Vec<usize> = tensor_info.dims.iter().map(|&d| d as usize).collect();
        let dtype = DType::from(tensor_info.dtype);

        // Copy the tensor data to owned storage
        // This is necessary because the GGUF file is dropped after build_model() returns
        // and the memory-mapped data would become invalid
        let mut tensor = Tensor::new(tensor_data.to_vec(), shape, dtype)?;

        // Store the resolved GGUF tensor name for GPU weight lookup
        tensor.set_name(resolved);

        Ok(tensor)
    }
}

impl ModelSource for ModelLoader {
    fn config(&self) -> &ModelConfig {
        &self.config
    }

    fn config_mut(&mut self) -> &mut ModelConfig {
        &mut self.config
    }

    fn architecture(&self) -> Architecture {
        self.architecture
    }

    fn gguf(&self) -> Option<Arc<GgufFile>> {
        Some(self.gguf.clone())
    }

    fn load_tensor(&self, name: &str) -> ModelResult<Tensor> {
        self.gguf_load_tensor(name)
    }

    fn try_load_tensor(&self, name: &str) -> ModelResult<Option<Tensor>> {
        // GGUF has no block-scale companions, so absence is the only way
        // this can fail to produce a tensor.
        self.gguf_try_load_tensor(name)
    }

    fn has_tensor(&self, name: &str) -> ModelResult<bool> {
        Ok(self.gguf.data.get_tensor_resolved(name).is_some())
    }

    fn streaming_config(&self) -> &StreamingConfig {
        &self.streaming
    }

    fn expert_store(&self) -> Option<Arc<ExpertStore>> {
        self.expert_store.clone()
    }

    fn try_tensor_spec(&self, name: &str) -> Option<TensorSpec> {
        self.gguf.tensor_spec(name)
    }
}

// ---------------------------------------------------------------------------
// Format-independent model assembly functions
//
// These free functions accept `&dyn ModelSource` so that any weight format
// (GGUF, SafeTensors, ONNX) can reuse the same layer construction logic.
// ---------------------------------------------------------------------------

/// Build a LlamaModel from any [`ModelSource`].
///
/// This is the format-independent entry point for model assembly. It loads
/// token embeddings, transformer layers, output normalization, output
/// projection, and PLIE tensors from the given source.
pub fn build_llama_model(source: &dyn ModelSource) -> ModelResult<LlamaModel> {
    build_llama_model_with(source, true)
}

/// [`build_llama_model`] for a caller that only reads hidden states (an
/// encoder or classifier): the LM head is never loaded, and the model's
/// output projection shares the embedding's storage instead (no extra
/// memory). Its logits are meaningless; only `hidden_states` is valid.
pub fn build_llama_model_hidden_only(source: &dyn ModelSource) -> ModelResult<LlamaModel> {
    build_llama_model_with(source, false)
}

fn build_llama_model_with(source: &dyn ModelSource, with_head: bool) -> ModelResult<LlamaModel> {
    let config = source.config();
    let layers = load_layers_in(source, 0..config.num_layers)?;
    let HeadAndTail {
        token_embedding,
        norm,
        output,
    } = load_head_and_tail_with(source, with_head)?;

    // Log recurrent layer summary
    let recurrent_count = layers.iter().filter(|l| l.is_recurrent()).count();
    if recurrent_count > 0 {
        tracing::info!(
            "Model has {}/{} DeltaNet recurrent layers",
            recurrent_count,
            layers.len()
        );
    }

    // Gemma 4 PLIE: load shared per-layer embedding tensors
    let per_layer_token_embd = source.try_load_tensor("per_layer_token_embd.weight")?;
    let per_layer_model_proj = source
        .try_load_tensor("per_layer_model_proj.weight")?
        .map(|w| {
            // This tensor is often BF16; dequantize to F32 at load time
            if w.dtype() != DType::F32 {
                let backend = crate::backend::default_backend();
                let mut deq = Tensor::zeros(vec![w.numel()], DType::F32);
                backend.dequantize(&w, &mut deq).map_err(|e| {
                    ModelError::ConfigError(format!(
                        "Failed to dequantize per_layer_model_proj: {e}"
                    ))
                })?;
                let shape = w.shape().to_vec();
                let deq = deq.reshape(shape)?;
                Linear::new(deq, None)
            } else {
                Linear::new(w, None)
            }
        })
        .transpose()?;
    let per_layer_proj_norm = source
        .try_load_tensor("per_layer_proj_norm.weight")?
        .map(|w| RMSNorm::new(w, config.norm_eps))
        .transpose()?;

    // Determine n_epl from per_layer_proj_norm dimension (256 for Gemma 4)
    let n_epl = per_layer_proj_norm
        .as_ref()
        .map(|n| n.hidden_size)
        .unwrap_or(0);

    if n_epl > 0 {
        tracing::info!(
            "Gemma 4 PLIE active: n_epl={}, n_layers={}, total_pl_dim={}",
            n_epl,
            config.num_layers,
            n_epl * config.num_layers
        );
    }

    LlamaModel::new(
        config.clone(),
        token_embedding,
        layers,
        norm,
        output,
        source.architecture(),
        per_layer_token_embd,
        per_layer_model_proj,
        per_layer_proj_norm,
        n_epl,
    )
}

/// The pieces of a model that are not layers: embedding, final norm, output.
///
/// These are what a pipeline coordinator keeps locally while the layers live
/// on other nodes.
pub struct HeadAndTail {
    pub token_embedding: Tensor,
    pub norm: NormLayer,
    pub output: Linear,
}

/// Build the transformer layers in `range` and nothing else.
///
/// This is the whole of what a pipeline shard needs from a checkpoint, and
/// it is the same function `build_llama_model` uses for the full range -- so
/// a shard that loads layers 26..52 locally gets byte-identical layers to the
/// ones a single-node load would have built, MoE experts and expert
/// streaming included. There is deliberately no second code path.
pub fn load_layers_in(
    source: &dyn ModelSource,
    range: std::ops::Range<usize>,
) -> ModelResult<Vec<TransformerLayer>> {
    let num_layers = source.config().num_layers;
    if range.end > num_layers {
        return Err(ModelError::ConfigError(format!(
            "layer range {}..{} exceeds the model's {num_layers} layers",
            range.start, range.end
        )));
    }
    let mut layers = Vec::with_capacity(range.len());
    for i in range {
        layers.push(load_transformer_layer(source, i)?);
    }
    Ok(layers)
}

/// Load the token embedding, final norm and output projection.
///
/// Three tensors, whatever the model's size -- the coordinator's entire
/// resident footprint for a pipeline-parallel run.
pub fn load_head_and_tail(source: &dyn ModelSource) -> ModelResult<HeadAndTail> {
    load_head_and_tail_with(source, true)
}

/// [`load_head_and_tail`]; without `with_head` the output projection is the
/// embedding (shared storage) and `output.weight` is never read.
fn load_head_and_tail_with(source: &dyn ModelSource, with_head: bool) -> ModelResult<HeadAndTail> {
    let config = source.config();
    let token_embedding = source.load_tensor("token_embd.weight")?;

    // Final normalization: LayerNorm if a bias exists, else RMSNorm.
    let norm_weight = apply_gemma_norm_weight_offset(source.load_tensor("output_norm.weight")?)?;
    let norm = if let Some(bias) = source.try_load_tensor("output_norm.bias")? {
        NormLayer::Layer(LayerNorm::new(norm_weight, bias, config.norm_eps)?)
    } else {
        NormLayer::RMS(RMSNorm::new(norm_weight, config.norm_eps)?)
    };

    // Output projection, possibly tied to the embedding. Read once: the
    // untied weight is the tensor `try_load_tensor` already returned.
    if !with_head {
        let output = Linear::new(token_embedding.clone(), None)?;
        return Ok(HeadAndTail {
            token_embedding,
            norm,
            output,
        });
    }
    let output_bias = source.try_load_tensor("output.bias")?;
    let untied = if config.tie_word_embeddings {
        None
    } else {
        source.try_load_tensor("output.weight")?
    };
    let output = match untied {
        Some(w) => Linear::new(w, output_bias)?,
        None => Linear::new(token_embedding.clone(), output_bias)?,
    };

    Ok(HeadAndTail {
        token_embedding,
        norm,
        output,
    })
}

/// Load a single transformer layer from any [`ModelSource`].
fn load_transformer_layer(
    source: &dyn ModelSource,
    layer_idx: usize,
) -> ModelResult<TransformerLayer> {
    let prefix = format!("blk.{}", layer_idx);
    let config = source.config();
    let arch = source.architecture();
    let is_mamba = matches!(arch, Architecture::Mamba | Architecture::Mamba2);

    // Attention normalization (Mamba may use norm.weight or attn_norm.weight)
    let attn_norm_weight = match source.try_load_tensor(&format!("{}.attn_norm.weight", prefix))? {
        Some(t) => Some(t),
        None => source.try_load_tensor(&format!("{}.norm.weight", prefix))?,
    }
    .ok_or_else(|| ModelError::MissingTensor(format!("{}.attn_norm.weight", prefix)))?;
    let attn_norm_weight = apply_gemma_norm_weight_offset(attn_norm_weight)?;
    let attn_norm_bias = match source.try_load_tensor(&format!("{}.attn_norm.bias", prefix))? {
        Some(t) => Some(t),
        None => source.try_load_tensor(&format!("{}.norm.bias", prefix))?,
    };
    let attn_norm = if let Some(bias) = attn_norm_bias {
        NormLayer::Layer(LayerNorm::new(attn_norm_weight, bias, config.norm_eps)?)
    } else {
        NormLayer::RMS(RMSNorm::new(attn_norm_weight, config.norm_eps)?)
    };

    // Load attention based on available tensors
    let attn_layer = load_attention_layer(source, layer_idx)?;

    // Normalization between attention and FFN. Two conventions coexist:
    //
    //  * Gemma2/Cohere2: the `post_attention_norm` is applied to the attention
    //    output BEFORE the residual add (`h = x + post_attn_norm(attn_out)`),
    //    and a separate `ffn_norm` normalizes the residual before the FFN.
    //  * Qwen3.5/3.6 MoE: no `ffn_norm` tensor exists. The sole post-attention
    //    tensor (`post_attention_norm`) *is* the FFN normalization and is
    //    applied AFTER the residual (`ffn(post_attention_norm(h))`).
    //
    // We disambiguate by checking whether a dedicated `ffn_norm` tensor is
    // present: if both exist we follow the Gemma convention; if only
    // `post_attention_norm` exists we remap it to `ffn_norm`.
    let ffn_norm_weight = source.try_load_tensor(&format!("{}.ffn_norm.weight", prefix))?;
    let ffn_norm_bias = source.try_load_tensor(&format!("{}.ffn_norm.bias", prefix))?;
    let post_attn_w = source.try_load_tensor(&format!("{}.post_attention_norm.weight", prefix))?;
    let post_attn_b = source.try_load_tensor(&format!("{}.post_attention_norm.bias", prefix))?;

    let (ffn_norm, post_attn_norm) = if let Some(w) = ffn_norm_weight {
        let w = apply_gemma_norm_weight_offset(w)?;
        let ffn = if let Some(bias) = ffn_norm_bias {
            NormLayer::Layer(LayerNorm::new(w, bias, config.norm_eps)?)
        } else {
            NormLayer::RMS(RMSNorm::new(w, config.norm_eps)?)
        };
        let pan = post_attn_w
            .map(|w| -> ModelResult<NormLayer> {
                let w = apply_gemma_norm_weight_offset(w)?;
                Ok(if let Some(bias) = post_attn_b {
                    NormLayer::Layer(LayerNorm::new(w, bias, config.norm_eps)?)
                } else {
                    NormLayer::RMS(RMSNorm::new(w, config.norm_eps)?)
                })
            })
            .transpose()?;
        (ffn, pan)
    } else if let Some(w) = post_attn_w {
        // Qwen3.5/3.6 MoE: `post_attention_norm` is the FFN norm. Don't wire
        // it into `post_attn_norm` — that path normalizes pre-residual.
        let w = apply_gemma_norm_weight_offset(w)?;
        let ffn = if let Some(bias) = post_attn_b {
            NormLayer::Layer(LayerNorm::new(w, bias, config.norm_eps)?)
        } else {
            NormLayer::RMS(RMSNorm::new(w, config.norm_eps)?)
        };
        (ffn, None)
    } else if is_mamba || config.use_parallel_residual {
        // Parallel residual models (Phi-2, GPT-NeoX, GPT-J) share the
        // attention norm for both branches, so ffn_norm doesn't exist.
        // Mamba may lack a separate ffn_norm entirely. Use an identity norm.
        let hidden = config.hidden_size;
        let ffn = NormLayer::RMS(RMSNorm::new(
            Tensor::from_f32(&vec![1.0f32; hidden], vec![hidden])?,
            config.norm_eps,
        )?);
        (ffn, None)
    } else {
        return Err(ModelError::MissingTensor(format!(
            "{}.ffn_norm.weight",
            prefix
        )));
    };

    // Load FFN: MoE, dense, or dummy for pure Mamba without FFN
    let ffn_layer = if config.is_moe_layer(layer_idx) {
        if matches!(
            source.architecture(),
            Architecture::HunyuanMoe | Architecture::Hy3
        ) {
            load_hunyuan_moe_layer(source, layer_idx)?
        } else {
            load_moe_layer(source, layer_idx)?
        }
    } else if is_mamba
        && source
            .try_load_tensor(&format!("{}.ffn_up.weight", prefix))?
            .is_none()
    {
        FfnLayer::Identity
    } else if matches!(source.architecture(), Architecture::StableLM)
        && let Some(gate) = source.try_load_tensor(&format!("{}.ffn_gate.weight", prefix))?
    {
        // StableLM (2 / 3B-4e1t) is a gated SiLU MLP in HF, though the
        // architecture is listed as gate-less; a file that carries
        // `ffn_gate` is built gated rather than silently dropping it.
        let w_gate = Linear::new(
            gate,
            source.try_load_tensor(&format!("{}.ffn_gate.bias", prefix))?,
        )?;
        let w_up = Linear::new(
            source.load_tensor(&format!("{}.ffn_up.weight", prefix))?,
            source.try_load_tensor(&format!("{}.ffn_up.bias", prefix))?,
        )?;
        let w_down = Linear::new(
            source.load_tensor(&format!("{}.ffn_down.weight", prefix))?,
            source.try_load_tensor(&format!("{}.ffn_down.bias", prefix))?,
        )?;
        let mut ffn = FeedForward::new(w_gate, w_up, w_down);
        ffn.use_gelu = config.uses_gelu;
        FfnLayer::Dense(ffn)
    } else if !config.has_ffn_gate {
        let up_tensor = source.load_tensor(&format!("{}.ffn_up.weight", prefix))?;
        let up_out_dim = up_tensor.shape()[up_tensor.ndim() - 1];
        let intermediate = config.intermediate_size;

        if up_out_dim == 2 * intermediate {
            // Fused gate+up projection (Phi-3, Phi-4): split into separate gate and up
            let hidden = config.hidden_size;
            let up_f32 = if up_tensor.dtype() == DType::F32 {
                up_tensor.as_f32()?.to_vec()
            } else {
                let backend = crate::backend::default_backend();
                let mut deq = Tensor::zeros(vec![up_tensor.numel()], DType::F32);
                backend
                    .dequantize(&up_tensor, &mut deq)
                    .map_err(|e| ModelError::ConfigError(format!("Dequant ffn_up: {}", e)))?;
                deq.as_f32()?.to_vec()
            };

            let gate_data = &up_f32[..hidden * intermediate];
            let up_data = &up_f32[hidden * intermediate..];
            let w_gate = Linear::new(
                Tensor::from_f32(gate_data, vec![hidden, intermediate])?,
                None,
            )?;
            let w_up = Linear::new(Tensor::from_f32(up_data, vec![hidden, intermediate])?, None)?;
            let w_down = Linear::new(
                source.load_tensor(&format!("{}.ffn_down.weight", prefix))?,
                None,
            )?;
            let mut ffn = FeedForward::new(w_gate, w_up, w_down);
            ffn.use_gelu = config.uses_gelu;
            FfnLayer::Dense(ffn)
        } else {
            let w_up = Linear::new(
                up_tensor,
                source.try_load_tensor(&format!("{}.ffn_up.bias", prefix))?,
            )?;
            let w_down = Linear::new(
                source.load_tensor(&format!("{}.ffn_down.weight", prefix))?,
                source.try_load_tensor(&format!("{}.ffn_down.bias", prefix))?,
            )?;
            FfnLayer::NoGate(NoGateFeedForward::new(w_up, w_down, config.uses_gelu))
        }
    } else {
        // `mlp_bias` checkpoints (HF `mlp.{gate,up,down}_proj.bias`) carry
        // biases on all three projections; the host `Linear` adds them.
        let w_gate = Linear::new(
            source.load_tensor(&format!("{}.ffn_gate.weight", prefix))?,
            source.try_load_tensor(&format!("{}.ffn_gate.bias", prefix))?,
        )?;
        let w_up = Linear::new(
            source.load_tensor(&format!("{}.ffn_up.weight", prefix))?,
            source.try_load_tensor(&format!("{}.ffn_up.bias", prefix))?,
        )?;
        let w_down = Linear::new(
            source.load_tensor(&format!("{}.ffn_down.weight", prefix))?,
            source.try_load_tensor(&format!("{}.ffn_down.bias", prefix))?,
        )?;
        let mut ffn = FeedForward::new(w_gate, w_up, w_down);
        ffn.use_gelu = config.uses_gelu;
        FfnLayer::Dense(ffn)
    };

    // Post-FFN normalization (Gemma2, Cohere2)
    let post_ffn_norm =
        if let Some(w) = source.try_load_tensor(&format!("{}.post_ffw_norm.weight", prefix))? {
            let w = apply_gemma_norm_weight_offset(w)?;
            let b = source.try_load_tensor(&format!("{}.post_ffw_norm.bias", prefix))?;
            Some(if let Some(bias) = b {
                NormLayer::Layer(LayerNorm::new(w, bias, config.norm_eps)?)
            } else {
                NormLayer::RMS(RMSNorm::new(w, config.norm_eps)?)
            })
        } else {
            None
        };

    let rope_freq_base_override = config
        .attention_layer_configs
        .as_ref()
        .map(|cfgs| cfgs[layer_idx].rope_freq_base)
        .unwrap_or(0.0);

    // Gemma 4 PLIE per-layer tensors
    let plie_inp_gate = source
        .try_load_tensor(&format!("{}.inp_gate.weight", prefix))?
        .map(|w| Linear::new(w, None))
        .transpose()?;
    let plie_proj = source
        .try_load_tensor(&format!("{}.proj.weight", prefix))?
        .map(|w| Linear::new(w, None))
        .transpose()?;
    let plie_post_norm = source
        .try_load_tensor(&format!("{}.post_norm.weight", prefix))?
        .map(|w| RMSNorm::new(w, config.norm_eps))
        .transpose()?;
    let layer_output_scale = source
        .try_load_tensor(&format!("{}.layer_output_scale.weight", prefix))?
        .and_then(|t| {
            if t.dtype() == crate::tensor::DType::F32 {
                t.as_f32().ok().map(|d| d[0])
            } else {
                // BF16 scalar — convert manually
                let raw = t.data();
                if raw.len() >= 2 {
                    let bits = u16::from_le_bytes([raw[0], raw[1]]);
                    Some(f32::from_bits((bits as u32) << 16))
                } else {
                    None
                }
            }
        });

    Ok(TransformerLayer {
        attn_norm,
        attn_layer,
        post_attn_norm,
        ffn_norm,
        ffn_layer,
        post_ffn_norm,
        layer_idx,
        use_parallel_residual: config.use_parallel_residual,
        rope_freq_base_override,
        plie_inp_gate,
        plie_proj,
        plie_post_norm,
        layer_output_scale,
    })
}

/// Load attention for a layer: either full softmax or delta-net recurrent.
fn load_attention_layer(source: &dyn ModelSource, layer_idx: usize) -> ModelResult<AttentionLayer> {
    let prefix = format!("blk.{}", layer_idx);
    let config = source.config();

    if let Some(wq_weight) = source.try_load_tensor(&format!("{}.attn_q.weight", prefix))? {
        // Separate Q/K/V projections - standard LLaMA-like
        let attn = load_full_attention(source, layer_idx, wq_weight)?;
        Ok(AttentionLayer::FullAttention(attn))
    } else if let Some(qkv_weight) =
        source.try_load_tensor(&format!("{}.attn_qkv.weight", prefix))?
    {
        if config.has_ssm() {
            // DeltaNet recurrent layer (Qwen3Next hybrid)
            let dn = load_deltanet_layer_with_qkv(source, layer_idx, Some(qkv_weight))?;
            Ok(AttentionLayer::DeltaNet(Box::new(dn)))
        } else {
            // Combined QKV for regular attention (Phi2, GPT-NeoX, GPT-J, Falcon, etc.)
            let attn = load_combined_qkv_attention(source, layer_idx, qkv_weight)?;
            Ok(AttentionLayer::FullAttention(attn))
        }
    } else if config.has_ssm()
        && source
            .try_load_tensor(&format!("{}.ssm_in.weight", prefix))?
            .is_some()
    {
        // Pure Mamba/Mamba2 SSM layer (no attention tensors at all)
        if source.architecture() == Architecture::Mamba2 {
            let mamba2 = load_mamba2_layer(source, layer_idx)?;
            Ok(AttentionLayer::Mamba2(Box::new(mamba2)))
        } else {
            let mamba = load_mamba_layer(source, layer_idx)?;
            Ok(AttentionLayer::Mamba(Box::new(mamba)))
        }
    } else {
        Err(ModelError::MissingTensor(format!(
            "{}.attn_q.weight or {}.attn_qkv.weight or {}.ssm_in.weight",
            prefix, prefix, prefix
        )))
    }
}

/// Load a full softmax attention layer from separate Q/K/V/O tensors.
fn load_full_attention(
    source: &dyn ModelSource,
    layer_idx: usize,
    wq_weight: Tensor,
) -> ModelResult<Attention> {
    let prefix = format!("blk.{}", layer_idx);
    let config = source.config();
    let arch = source.architecture();
    let use_neox_rope = matches!(config.rope_config.rope_type, RopeType::NeoX);

    // Per-layer attention config overrides (Gemma 4 heterogeneous attention)
    let (num_kv_heads, head_dim, kl, vl, rope_dims) =
        if let Some(ref layer_configs) = config.attention_layer_configs {
            let lc = &layer_configs[layer_idx];
            (
                lc.num_kv_heads,
                lc.head_dim,
                lc.head_dim,
                lc.head_dim,
                lc.rope_dims,
            )
        } else {
            let kl = config.key_length;
            let vl = config.value_length;
            let rope_dims = config.rope_config.n_dims;
            (config.num_kv_heads, config.head_dim, kl, vl, rope_dims)
        };

    let wq_bias = source.try_load_tensor(&format!("{}.attn_q.bias", prefix))?;
    let actual_q_out = wq_weight.shape()[1];
    let has_attention_gate = actual_q_out == config.num_heads * (kl + vl);

    let wq = Linear::new(wq_weight, wq_bias)?;

    let wk_bias = source.try_load_tensor(&format!("{}.attn_k.bias", prefix))?;
    let wk = Linear::new(
        source.load_tensor(&format!("{}.attn_k.weight", prefix))?,
        wk_bias,
    )?;
    // Gemma 4 global layers set `attention_k_eq_v`: the value projection is tied
    // to the key projection and the GGUF omits `attn_v.weight`. When V is absent,
    // alias it to the key projection. The forward pass applies k-norm and RoPE only
    // to the K buffer and `normalize_v` only to the V buffer, so reusing `attn_k`
    // here reproduces `value = v_norm(k_proj(x))` with no k-norm or RoPE on V.
    let wv_bias = source.try_load_tensor(&format!("{}.attn_v.bias", prefix))?;
    let wv_weight = match source.try_load_tensor(&format!("{}.attn_v.weight", prefix))? {
        Some(w) => w,
        None => source.load_tensor(&format!("{}.attn_k.weight", prefix))?,
    };
    let wv = Linear::new(wv_weight, wv_bias)?;
    let wo_bias = source.try_load_tensor(&format!("{}.attn_output.bias", prefix))?;
    let wo = Linear::new(
        source.load_tensor(&format!("{}.attn_output.weight", prefix))?,
        wo_bias,
    )?;

    let mut attention = Attention::with_kv_dims(
        wq,
        wk,
        wv,
        wo,
        config.num_heads,
        num_kv_heads,
        head_dim,
        kl,
        vl,
        rope_dims,
        use_neox_rope,
        has_attention_gate,
    );

    if arch.uses_qk_norm()
        && let (Some(q_norm_w), Some(k_norm_w)) = (
            source.try_load_tensor(&format!("{}.attn_q_norm.weight", prefix))?,
            source.try_load_tensor(&format!("{}.attn_k_norm.weight", prefix))?,
        )
    {
        let q_norm = RMSNorm::new(q_norm_w, config.norm_eps)?;
        let k_norm = RMSNorm::new(k_norm_w, config.norm_eps)?;
        attention.set_qk_norms(q_norm, k_norm);
    }

    if config.attn_logit_softcap > 0.0 {
        attention.set_attn_logit_softcap(config.attn_logit_softcap);
    }

    // Partial RoPE rotates the LEADING `rope_dims` of each head ([rope |
    // nope]) for every architecture loaded here, Qwen3Next and Qwen3.5
    // included: the HF reference rotates `q[..., :rotary_dim]`, and the
    // official Qwen3-Coder-Next GGUF stores head dims in HF order (its
    // q/k-norm gammas and `attn_q` rows match the SafeTensors original
    // element for element), so no converter reordering moves them to the
    // end. `rope_partial_at_end` is therefore left at its default.

    // Hunyuan applies per-head QK-norm AFTER RoPE (Qwen3-style is before).
    if matches!(arch, Architecture::HunyuanDense | Architecture::HunyuanMoe) {
        attention.set_qk_norm_after_rope(true);
    }

    // MRoPE sections (Qwen 3.6)
    if let Some(ref sections) = config.rope_config.mrope_sections {
        attention.mrope_sections = Some(sections.clone());
    }

    // Mistral / Mixtral: a `sliding_window` applies to every layer (HF's
    // MistralForCausalLM slides on all layers when the config sets one and
    // lists no `layer_types`; the windowed `mistral` HF-parity fixture pins
    // it). Other families that carry the key either schedule it per layer
    // (Gemma 4, below) or gate it behind their own switches.
    if matches!(arch, Architecture::Mistral | Architecture::Mixtral) && config.sliding_window > 0 {
        attention.set_sliding_window(config.sliding_window);
    }

    // Per-layer sliding window, RoPE freq dim, V norm, attn scale (Gemma 4)
    if let Some(ref layer_configs) = config.attention_layer_configs {
        let lc = &layer_configs[layer_idx];
        // `KVCache::new_heterogeneous` allocates V at the layer's `head_dim`.
        if attention.value_length != lc.head_dim {
            return Err(ModelError::ConfigError(format!(
                "layer {layer_idx}: value width {} differs from the per-layer head width {}, \
                 which the heterogeneous KV cache cannot hold",
                attention.value_length, lc.head_dim
            )));
        }
        if lc.sliding_window > 0 {
            attention.set_sliding_window(lc.sliding_window);
        }
        if lc.rope_dims < lc.head_dim {
            attention.set_rope_freq_dim(lc.head_dim);
        }
        // Gemma 4: raw RMS norm on V values (no learned weights)
        attention.normalize_v = true;
        // Gemma 4 softmax scale is 1.0, NOT 1/sqrt(head_dim). The per-head QK
        // RMSNorm (with its learned weights) sets the dot-product magnitude, so
        // no additional 1/sqrt(head_dim) factor is applied. Verified against a
        // first-principles reconstruction from the GGUF weights: with scale=1.0
        // the layer-0 attention output matches; any 1/sqrt(d)-style scale does
        // not. (Position 0 hides this because a 1-element softmax is
        // scale-invariant.)
        attention.scale = 1.0;
    }

    Ok(attention)
}

/// Load attention from a combined QKV tensor by splitting it into separate Q, K, V.
fn load_combined_qkv_attention(
    source: &dyn ModelSource,
    layer_idx: usize,
    qkv_weight: Tensor,
) -> ModelResult<Attention> {
    let prefix = format!("blk.{}", layer_idx);
    let config = source.config();
    let use_neox_rope = matches!(config.rope_config.rope_type, RopeType::NeoX);
    let kl = config.key_length;
    let vl = config.value_length;
    let rope_dims = config.rope_config.n_dims;
    let num_heads = config.num_heads;
    let num_kv_heads = config.num_kv_heads;
    let head_dim = config.head_dim;

    // Combined QKV shape: [hidden_size, (num_heads + 2 * num_kv_heads) * head_dim]
    let qkv_shape = qkv_weight.shape();
    let in_features = qkv_shape[0];
    let q_size = num_heads * head_dim;
    let k_size = num_kv_heads * head_dim;
    let v_size = num_kv_heads * head_dim;

    // QKV bias
    let qkv_bias = source.try_load_tensor(&format!("{}.attn_qkv.bias", prefix))?;

    if qkv_weight.dtype() == DType::F32 {
        let qkv_f32 = qkv_weight.as_f32()?;

        // GGUF layout: ne[0]=in_features (innermost), ne[1]=total_out (outer).
        // Data has total_out rows of in_features elements each.
        // Q occupies the first q_size rows, K next k_size rows, V last v_size rows.
        let q_start = 0;
        let k_start = q_size * in_features;
        let v_start = (q_size + k_size) * in_features;

        let q_tensor = Tensor::from_f32(
            &qkv_f32[q_start..q_start + q_size * in_features],
            vec![in_features, q_size],
        )?;
        let k_tensor = Tensor::from_f32(
            &qkv_f32[k_start..k_start + k_size * in_features],
            vec![in_features, k_size],
        )?;
        let v_tensor = Tensor::from_f32(
            &qkv_f32[v_start..v_start + v_size * in_features],
            vec![in_features, v_size],
        )?;

        // Split bias if present
        let (q_bias, k_bias, v_bias) = if let Some(ref bias) = qkv_bias {
            let b = bias.as_f32()?;
            let qb = Tensor::from_f32(&b[..q_size], vec![q_size])?;
            let kb = Tensor::from_f32(&b[q_size..q_size + k_size], vec![k_size])?;
            let vb = Tensor::from_f32(&b[q_size + k_size..], vec![v_size])?;
            (Some(qb), Some(kb), Some(vb))
        } else {
            (None, None, None)
        };

        let wq = Linear::new(q_tensor, q_bias)?;
        let wk = Linear::new(k_tensor, k_bias)?;
        let wv = Linear::new(v_tensor, v_bias)?;

        let wo_bias = source.try_load_tensor(&format!("{}.attn_output.bias", prefix))?;
        let wo = Linear::new(
            source.load_tensor(&format!("{}.attn_output.weight", prefix))?,
            wo_bias,
        )?;

        Ok(Attention::with_kv_dims(
            wq,
            wk,
            wv,
            wo,
            num_heads,
            num_kv_heads,
            head_dim,
            kl,
            vl,
            rope_dims,
            use_neox_rope,
            false,
        ))
    } else {
        // For quantized combined QKV, we need to dequantize first, split, then use F32
        // This is less memory efficient but necessary for correctness
        let backend = crate::backend::default_backend();
        let numel = qkv_weight.numel();
        let mut dequant = Tensor::zeros(vec![numel], DType::F32);
        backend
            .dequantize(&qkv_weight, &mut dequant)
            .map_err(|e| ModelError::ConfigError(format!("Failed to dequantize QKV: {}", e)))?;
        let qkv_f32 = dequant.as_f32()?;

        // Same contiguous split as the F32 path
        let q_start = 0;
        let k_start = q_size * in_features;
        let v_start = (q_size + k_size) * in_features;

        let q_tensor = Tensor::from_f32(
            &qkv_f32[q_start..q_start + q_size * in_features],
            vec![in_features, q_size],
        )?;
        let k_tensor = Tensor::from_f32(
            &qkv_f32[k_start..k_start + k_size * in_features],
            vec![in_features, k_size],
        )?;
        let v_tensor = Tensor::from_f32(
            &qkv_f32[v_start..v_start + v_size * in_features],
            vec![in_features, v_size],
        )?;

        let (q_bias, k_bias, v_bias) = if let Some(ref bias) = qkv_bias {
            let b = bias.as_f32()?;
            let qb = Tensor::from_f32(&b[..q_size], vec![q_size])?;
            let kb = Tensor::from_f32(&b[q_size..q_size + k_size], vec![k_size])?;
            let vb = Tensor::from_f32(&b[q_size + k_size..], vec![v_size])?;
            (Some(qb), Some(kb), Some(vb))
        } else {
            (None, None, None)
        };

        let wq = Linear::new(q_tensor, q_bias)?;
        let wk = Linear::new(k_tensor, k_bias)?;
        let wv = Linear::new(v_tensor, v_bias)?;

        let wo_bias = source.try_load_tensor(&format!("{}.attn_output.bias", prefix))?;
        let wo = Linear::new(
            source.load_tensor(&format!("{}.attn_output.weight", prefix))?,
            wo_bias,
        )?;

        Ok(Attention::with_kv_dims(
            wq,
            wk,
            wv,
            wo,
            num_heads,
            num_kv_heads,
            head_dim,
            kl,
            vl,
            rope_dims,
            use_neox_rope,
            false,
        ))
    }
}

/// Validate the SSM geometry a DeltaNet layer divides by, returning
/// `InvalidMetadata` instead of panicking on a malformed checkpoint (e.g. a
/// `qwen4exp` GGUF with a recurrent layer but no `ssm.time_step_rank`, which
/// `parse_qwen4exp_config` does not require). `deltanet_config_from_source`
/// only clamps to 1, so this is the guard that keeps the division safe.
fn validate_deltanet_geometry(
    cfg: &ModelConfig,
    arch: Architecture,
    layer: usize,
) -> ModelResult<()> {
    let namespace = arch.as_str();
    let missing = |suffix: &str| ModelError::InvalidMetadata {
        key: format!("{namespace}.ssm.{suffix}"),
        message: format!("DeltaNet layer {layer} needs a nonzero {namespace}.ssm.{suffix}"),
    };
    if cfg.ssm_d_inner == 0 {
        return Err(missing("inner_size"));
    }
    if cfg.ssm_d_state == 0 {
        return Err(missing("state_size"));
    }
    if cfg.ssm_dt_rank == 0 {
        return Err(missing("time_step_rank"));
    }
    if cfg.ssm_n_group == 0 {
        return Err(missing("group_count"));
    }
    // `DeltaNetLayer::apply_conv1d` sizes its ring buffer as `conv_kernel - 1`
    // and indexes `(buf_len - 1) * channels`, so `conv_kernel < 2` underflows on
    // the first GDN token. The CUDA `deltanet_conv1d_silu` twin rejects the same
    // range; `deltanet_config_from_source` only clamps to 1, so this is the
    // guard that keeps the host/per-op path safe. A `conv_kernel == 1` GGUF
    // would otherwise load and panic on the first recurrent token.
    if cfg.ssm_conv_kernel < 2 {
        return Err(ModelError::InvalidMetadata {
            key: format!("{namespace}.ssm.conv_kernel"),
            message: format!(
                "DeltaNet layer {layer} needs {namespace}.ssm.conv_kernel >= 2, \
                 got {}",
                cfg.ssm_conv_kernel
            ),
        });
    }
    if !cfg.ssm_d_inner.is_multiple_of(cfg.ssm_dt_rank) {
        return Err(ModelError::InvalidMetadata {
            key: format!("{namespace}.ssm.inner_size"),
            message: format!(
                "DeltaNet layer {layer}: ssm.inner_size {} is not a multiple of \
                 ssm.time_step_rank {}",
                cfg.ssm_d_inner, cfg.ssm_dt_rank
            ),
        });
    }
    // `DeltaNetLayer::forward` computes `kv_ratio = num_v_heads / num_k_heads`
    // (integer) and tiles Q/K to `num_k_heads * kv_ratio` heads before
    // indexing that tile per value head. A `num_v_heads` that is not a
    // multiple of `num_k_heads` -- including `num_k_heads > num_v_heads`,
    // whose ratio floors to 0 -- leaves the tile shorter than
    // `num_v_heads * head_k_dim`, so the first recurrent token indexes past
    // its end. The fused device twin rejects the same shape
    // (`qwen4exp_gpu.rs` `DnDeviceState::new`).
    if !cfg.ssm_dt_rank.is_multiple_of(cfg.ssm_n_group) {
        return Err(ModelError::InvalidMetadata {
            key: format!("{namespace}.ssm.group_count"),
            message: format!(
                "DeltaNet layer {layer}: ssm.group_count {} must divide \
                 ssm.time_step_rank {} (num_v_heads must be a multiple of \
                 num_k_heads)",
                cfg.ssm_n_group, cfg.ssm_dt_rank
            ),
        });
    }
    Ok(())
}

/// Load a DeltaNet (recurrent) layer from SSM tensors.
pub(crate) fn load_deltanet_layer(
    source: &dyn ModelSource,
    layer_idx: usize,
) -> ModelResult<DeltaNetLayer> {
    load_deltanet_layer_with_qkv(source, layer_idx, None)
}

/// [`load_deltanet_layer`] reusing an `attn_qkv` weight the caller already
/// loaded (the layer-kind probe does), so a SafeTensors source does not
/// de-group the fused projection twice.
pub(crate) fn load_deltanet_layer_with_qkv(
    source: &dyn ModelSource,
    layer_idx: usize,
    qkv_weight: Option<Tensor>,
) -> ModelResult<DeltaNetLayer> {
    let prefix = format!("blk.{}", layer_idx);
    let cfg = source.config();
    let arch = source.architecture();
    validate_deltanet_geometry(cfg, arch, layer_idx)?;

    let d_inner = cfg.ssm_d_inner;
    let d_state = cfg.ssm_d_state;
    let num_v_heads = cfg.ssm_dt_rank;
    let num_k_heads = cfg.ssm_n_group;
    let head_v_dim = d_inner / num_v_heads;
    let head_k_dim = d_state;
    let conv_kernel = cfg.ssm_conv_kernel;
    let q_dim = num_k_heads * head_k_dim;
    let k_dim = num_k_heads * head_k_dim;
    let qkv_dim = q_dim + k_dim + d_inner;

    let dn_config = DeltaNetConfig {
        d_inner,
        d_state,
        num_v_heads,
        num_k_heads,
        head_v_dim,
        head_k_dim,
        conv_kernel,
        qkv_dim,
        gate_activation: if matches!(arch, Architecture::Qwen4Exp) {
            DeltaNetGateActivation::Sigmoid
        } else {
            DeltaNetGateActivation::Silu
        },
        // The GDN Q/K L2 norm's epsilon is the default `1e-6` for every
        // architecture: the reference's delta-rule kernels L2-normalize with a
        // hard-coded `eps=1e-6`, independent of the model's `rms_norm_eps`
        // (which only scales the post-recurrence gated output norm, built
        // below). Feeding `layer_norm_rms_epsilon` here would diverge from the
        // reference whenever the two differ.
        norm_eps: DeltaNetConfig::DEFAULT_NORM_EPS,
    };

    let qkv_weight = match qkv_weight {
        Some(w) => w,
        None => source.load_tensor(&format!("{}.attn_qkv.weight", prefix))?,
    };
    let attn_qkv = Linear::new(qkv_weight, None)?;

    let attn_gate = Linear::new(
        source.load_tensor(&format!("{}.attn_gate.weight", prefix))?,
        None,
    )?;

    let ssm_ba =
        if let Some(ba_weight) = source.try_load_tensor(&format!("{}.ssm_ba.weight", prefix))? {
            BetaAlphaProjection::Combined(Linear::new(ba_weight, None)?)
        } else {
            let beta_w = source.load_tensor(&format!("{}.ssm_beta.weight", prefix))?;
            let alpha_w = source.load_tensor(&format!("{}.ssm_alpha.weight", prefix))?;
            BetaAlphaProjection::Separate {
                beta: Linear::new(beta_w, None)?,
                alpha: Linear::new(alpha_w, None)?,
            }
        };

    // The recurrent forward and its fused device twin index these tensors by
    // element (`deltanet.rs` reads `num_v_heads` gates, `conv_kernel * qkv_dim`
    // conv taps and `head_v_dim` norm scales), so a short tensor would panic on
    // the host or out-of-bounds-read on the device. Mamba2 already validates
    // its SSM lengths via `check_numel`; DeltaNet was missed.
    let check_numel = |name: &str, t: &Tensor, expected: usize| -> ModelResult<()> {
        if t.numel() != expected {
            return Err(ModelError::TensorShapeMismatch {
                name: format!("{}.{}", prefix, name),
                expected: vec![expected],
                got: t.shape().to_vec(),
            });
        }
        Ok(())
    };

    let ssm_conv1d_weight = source.load_tensor(&format!("{}.ssm_conv1d.weight", prefix))?;
    check_numel(
        "ssm_conv1d.weight",
        &ssm_conv1d_weight,
        conv_kernel * qkv_dim,
    )?;
    let ssm_a = source.load_tensor(&format!("{}.ssm_a", prefix))?;
    check_numel("ssm_a", &ssm_a, num_v_heads)?;
    let ssm_dt_bias = source.load_tensor(&format!("{}.ssm_dt.bias", prefix))?;
    check_numel("ssm_dt.bias", &ssm_dt_bias, num_v_heads)?;

    let ssm_norm_weight = source.load_tensor(&format!("{}.ssm_norm.weight", prefix))?;
    // The DeltaNet norm is per-value-head (`deltanet.rs`: `norm_w[d]` for
    // `d in 0..head_v_dim`, shared across heads), unlike Mamba2's `d_inner`.
    check_numel("ssm_norm.weight", &ssm_norm_weight, head_v_dim)?;
    let ssm_norm = RMSNorm::new(ssm_norm_weight, cfg.norm_eps)?;

    let ssm_out = Linear::new(
        source.load_tensor(&format!("{}.ssm_out.weight", prefix))?,
        None,
    )?;

    tracing::info!(
        "Layer {}: loaded DeltaNet (d_inner={}, d_state={}, v_heads={}, k_heads={}, conv={})",
        layer_idx,
        d_inner,
        d_state,
        num_v_heads,
        num_k_heads,
        conv_kernel
    );

    Ok(DeltaNetLayer {
        config: dn_config,
        attn_qkv,
        attn_gate,
        ssm_ba,
        ssm_conv1d_weight,
        ssm_a,
        ssm_dt_bias,
        ssm_norm,
        ssm_out,
    })
}

/// Load a pure Mamba/Mamba2 SSM layer from Mamba-specific tensor names.
///
/// Mamba v1 uses: ssm_in, ssm_conv1d, ssm_x, ssm_dt, ssm_a, ssm_d, ssm_out.
fn load_mamba_layer(source: &dyn ModelSource, layer_idx: usize) -> ModelResult<MambaLayer> {
    let prefix = format!("blk.{}", layer_idx);
    let cfg = source.config();

    let d_inner = cfg.ssm_d_inner;
    let d_state = cfg.ssm_d_state;
    let dt_rank = cfg.ssm_dt_rank;
    let conv_kernel = cfg.ssm_conv_kernel.max(1);

    let mamba_config = MambaConfig {
        d_inner,
        d_state,
        dt_rank,
        conv_kernel,
    };

    let ssm_in = Linear::new(
        source.load_tensor(&format!("{}.ssm_in.weight", prefix))?,
        None,
    )?;

    let ssm_conv1d_weight = source.load_tensor(&format!("{}.ssm_conv1d.weight", prefix))?;
    let ssm_conv1d_bias = source.try_load_tensor(&format!("{}.ssm_conv1d.bias", prefix))?;

    let ssm_x = Linear::new(
        source.load_tensor(&format!("{}.ssm_x.weight", prefix))?,
        None,
    )?;

    let ssm_dt = Linear::new(
        source.load_tensor(&format!("{}.ssm_dt.weight", prefix))?,
        None,
    )?;

    let ssm_dt_bias = source.load_tensor(&format!("{}.ssm_dt.bias", prefix))?;
    let ssm_a = source.load_tensor(&format!("{}.ssm_a", prefix))?;
    let ssm_d = source.try_load_tensor(&format!("{}.ssm_d", prefix))?;

    let ssm_norm = match source.try_load_tensor(&format!("{}.ssm_norm.weight", prefix))? {
        Some(w) => Some(RMSNorm::new(w, cfg.norm_eps)?),
        None => None,
    };

    let ssm_out = Linear::new(
        source.load_tensor(&format!("{}.ssm_out.weight", prefix))?,
        None,
    )?;

    tracing::info!(
        "Layer {}: loaded Mamba SSM (d_inner={}, d_state={}, dt_rank={}, conv={})",
        layer_idx,
        d_inner,
        d_state,
        dt_rank,
        conv_kernel
    );

    Ok(MambaLayer {
        ssm_in,
        ssm_conv1d_weight,
        ssm_conv1d_bias,
        ssm_x,
        ssm_dt,
        ssm_dt_bias,
        ssm_a,
        ssm_d,
        ssm_norm,
        ssm_out,
        config: mamba_config,
    })
}

/// Build a Mamba2Config from GGUF metadata, validating divisibility.
///
/// GGUF convention (pinned by inspection of mamba2-2.7b and whiff-mamba2-50M):
/// `ssm.time_step_rank` holds the head count for mamba2; head_dim = d_inner / n_heads.
fn mamba2_config_from(cfg: &super::config::ModelConfig) -> ModelResult<Mamba2Config> {
    let d_inner = cfg.ssm_d_inner;
    let d_state = cfg.ssm_d_state;
    let n_heads = cfg.ssm_dt_rank;
    let n_groups = cfg.ssm_n_group.max(1);
    let conv_kernel = cfg.ssm_conv_kernel.max(1);

    if d_inner == 0 || d_state == 0 || n_heads == 0 {
        return Err(ModelError::ConfigError(format!(
            "Mamba2 requires nonzero ssm.inner_size, ssm.state_size, ssm.time_step_rank \
             (got {}, {}, {})",
            d_inner, d_state, n_heads
        )));
    }
    if !d_inner.is_multiple_of(n_heads) {
        return Err(ModelError::ConfigError(format!(
            "Mamba2 inner_size {} not divisible by head count {}",
            d_inner, n_heads
        )));
    }
    if !n_heads.is_multiple_of(n_groups) {
        return Err(ModelError::ConfigError(format!(
            "Mamba2 head count {} not divisible by group count {}",
            n_heads, n_groups
        )));
    }

    Ok(Mamba2Config {
        d_inner,
        d_state,
        n_heads,
        head_dim: d_inner / n_heads,
        n_groups,
        conv_kernel,
    })
}

/// Load a pure Mamba2 SSM layer.
///
/// Mamba2 uses: ssm_in, ssm_conv1d, ssm_dt.bias, ssm_a, ssm_d, ssm_norm, ssm_out.
/// Unlike Mamba1 there is no ssm_x/ssm_dt.weight (dt comes straight from ssm_in),
/// and ssm_a/ssm_d are per-head scalars.
fn load_mamba2_layer(source: &dyn ModelSource, layer_idx: usize) -> ModelResult<Mamba2Layer> {
    let prefix = format!("blk.{}", layer_idx);
    let cfg = source.config();
    let mamba2_config = mamba2_config_from(cfg)?;
    let n_heads = mamba2_config.n_heads;
    let d_inner = mamba2_config.d_inner;
    let conv_ch = mamba2_config.conv_channels();

    let check_numel = |name: &str, t: &Tensor, expected: usize| -> ModelResult<()> {
        if t.numel() != expected {
            return Err(ModelError::TensorShapeMismatch {
                name: format!("{}.{}", prefix, name),
                expected: vec![expected],
                got: t.shape().to_vec(),
            });
        }
        Ok(())
    };

    let ssm_in = Linear::new(
        source.load_tensor(&format!("{}.ssm_in.weight", prefix))?,
        None,
    )?;

    let ssm_conv1d_weight = source.load_tensor(&format!("{}.ssm_conv1d.weight", prefix))?;
    check_numel(
        "ssm_conv1d.weight",
        &ssm_conv1d_weight,
        mamba2_config.conv_kernel * conv_ch,
    )?;
    let ssm_conv1d_bias = source.try_load_tensor(&format!("{}.ssm_conv1d.bias", prefix))?;

    let ssm_dt_bias = source.load_tensor(&format!("{}.ssm_dt.bias", prefix))?;
    check_numel("ssm_dt.bias", &ssm_dt_bias, n_heads)?;

    let ssm_a = source.load_tensor(&format!("{}.ssm_a", prefix))?;
    check_numel("ssm_a", &ssm_a, n_heads)?;

    let ssm_d = source.try_load_tensor(&format!("{}.ssm_d", prefix))?;
    if let Some(ref d) = ssm_d {
        check_numel("ssm_d", d, n_heads)?;
    }

    // ssm_norm may be stored as [d_inner] or [d_inner, 1]; RMSNorm requires 1-D.
    let norm_w = source.load_tensor(&format!("{}.ssm_norm.weight", prefix))?;
    check_numel("ssm_norm.weight", &norm_w, d_inner)?;
    let norm_w = norm_w.reshape(vec![d_inner])?;
    let ssm_norm = RMSNorm::new(norm_w, cfg.norm_eps)?;

    let ssm_out = Linear::new(
        source.load_tensor(&format!("{}.ssm_out.weight", prefix))?,
        None,
    )?;

    tracing::info!(
        "Layer {}: loaded Mamba2 SSD (d_inner={}, d_state={}, n_heads={}, head_dim={}, groups={}, conv={})",
        layer_idx,
        d_inner,
        mamba2_config.d_state,
        n_heads,
        mamba2_config.head_dim,
        mamba2_config.n_groups,
        mamba2_config.conv_kernel
    );

    Ok(Mamba2Layer {
        ssm_in,
        ssm_conv1d_weight,
        ssm_conv1d_bias,
        ssm_dt_bias,
        ssm_a,
        ssm_d,
        ssm_norm,
        ssm_out,
        config: mamba2_config,
    })
}

/// Load MoE layer tensors for a given layer index.
pub(crate) fn load_moe_layer(source: &dyn ModelSource, layer_idx: usize) -> ModelResult<FfnLayer> {
    let prefix = format!("blk.{}", layer_idx);
    let config = source.config();
    let num_experts = config.num_experts;
    let hidden_dim = config.hidden_size;

    // Expert FFN dimension: use expert_intermediate_size if set,
    // otherwise fall back to intermediate_size / num_experts_per_token
    let expert_ffn_dim = if config.expert_intermediate_size > 0 {
        config.expert_intermediate_size
    } else {
        config
            .intermediate_size
            .checked_div(config.num_experts_per_token)
            .ok_or_else(|| {
                ModelError::ConfigError(format!(
                    "MoE layer {layer_idx}: expert_used_count is 0 and the expert width is absent, so it cannot be derived"
                ))
            })?
    };

    // Router/gate weights: [hidden_dim, num_experts]. `MoeRouter::route`
    // reads the weight as raw f32 (`as_f32`), so a quantized router -- what a
    // `--quantize q4_k`/`q8_0` conversion emits by policy -- must be widened
    // at load or the first route fails with `InvalidDType`. DeepSeek's loader
    // already does this via the same helper.
    let router_weight =
        tensor_to_f32(source.load_tensor(&format!("{}.ffn_gate_inp.weight", prefix))?)?;
    let router = MoeRouter::from_weight(
        router_weight,
        config.num_experts_per_token,
        false, // Qwen3 MoE uses softmax, not log-softmax normalization
        config.moe_renormalize_topk,
    );

    // Load batched expert weights and split into individual experts, or —
    // when streaming is enabled and the fused tensors resolve to lazy
    // specs — register them with the ExpertStore instead of copying.
    // GGUF stores these as 3D tensors: [n_expert, ffn_dim, hidden_dim] or similar
    let store = source.expert_store();
    let streaming = source.streaming_config().enabled && store.is_some();

    // A2: load-time expert-count agreement check, BEFORE any extraction is
    // attempted. `extract_expert_tensor` derives its own per-call expert
    // count from the fused tensor's own shape[2] rather than trusting the
    // caller's iteration bound, so a fused tensor whose encoded count
    // disagrees with `config.num_experts` must be caught here — checking
    // only `experts.len() == num_experts` post-loop is tautological (the
    // loop always iterates exactly `0..num_experts`, so it always produces
    // `num_experts` entries regardless of what the fused tensor actually
    // encodes) and silently truncates/drops experts, or mis-slices a
    // legacy expert-axis-first file whose router and config happen to
    // agree. Placing this before the loop also ensures a too-small fused
    // tensor surfaces this rich diagnostic instead of `extract_expert_tensor`'s
    // raw "out of bounds" error.
    let router_experts = router.num_experts();

    let experts = if streaming {
        let store = store.unwrap();
        super::streaming::register_streamed_layer(
            source,
            store,
            layer_idx,
            &prefix,
            num_experts,
            super::streaming::ExpertKnobs {
                use_gelu: config.uses_gelu,
                // Generic (non-DeepSeek-family) MoE path: no clamped SwiGLU.
                swiglu_limit: 0.0,
            },
            super::streaming::FusedLayoutConvention::NeOrderOnly,
            |s, e| s.expert_slice(e),
        )?
    } else {
        let gate_exps = source.load_tensor(&format!("{}.ffn_gate_exps.weight", prefix))?;
        let up_exps = source.load_tensor(&format!("{}.ffn_up_exps.weight", prefix))?;
        let down_exps = source.load_tensor(&format!("{}.ffn_down_exps.weight", prefix))?;

        if let Some(mismatch) = super::moe::check_fused_expert_count(gate_exps.shape(), num_experts)
        {
            let mut msg = format!(
                "MoE layer {layer_idx}: expert count mismatch — router declares {router_experts} experts, fused tensor encodes {} experts, config declares {num_experts} (all three must agree)",
                mismatch.encoded
            );
            if mismatch.legacy_axis_first_hint {
                msg.push_str(super::moe::LEGACY_AXIS_FIRST_HINT);
            }
            return Err(ModelError::ConfigError(msg));
        }

        let mut experts = Vec::with_capacity(num_experts);
        for e in 0..num_experts {
            let mut gate_proj = extract_expert_tensor(&gate_exps, e)?;
            let mut up_proj = extract_expert_tensor(&up_exps, e)?;
            let mut down_proj = extract_expert_tensor(&down_exps, e)?;

            gate_proj.set_name(format!("blk.{}.ffn_gate.{}.weight", layer_idx, e));
            up_proj.set_name(format!("blk.{}.ffn_up.{}.weight", layer_idx, e));
            down_proj.set_name(format!("blk.{}.ffn_down.{}.weight", layer_idx, e));

            experts.push(MoeExpert {
                gate_proj,
                up_proj,
                down_proj,
                use_gelu: config.uses_gelu,
                swiglu_limit: 0.0,
            });
        }
        ExpertBank::Resident(experts)
    };

    // S1: the fused-tensor-vs-config leg is validated above (pre-loop, for
    // the non-streaming path) and inside `register_streamed_layer`'s FUSED
    // branch (for the streaming path); the only remaining independent count
    // to check post-hoc is the router's, since a fused tensor with no
    // count-vs-config mismatch could still be paired with a router built
    // from a differently-shaped weight.
    if router_experts != num_experts {
        return Err(ModelError::ConfigError(format!(
            "MoE layer {layer_idx}: expert count mismatch — router declares {router_experts} experts, config declares {num_experts} (all three must agree)"
        )));
    }

    // Load shared experts if present (Qwen3Next)
    let mut shared_experts = Vec::new();
    if let (Some(mut gate_shexp), Some(mut up_shexp), Some(mut down_shexp)) = (
        source.try_load_tensor(&format!("{}.ffn_gate_shexp.weight", prefix))?,
        source.try_load_tensor(&format!("{}.ffn_up_shexp.weight", prefix))?,
        source.try_load_tensor(&format!("{}.ffn_down_shexp.weight", prefix))?,
    ) {
        gate_shexp.set_name(format!("blk.{}.ffn_gate_shexp.0.weight", layer_idx));
        up_shexp.set_name(format!("blk.{}.ffn_up_shexp.0.weight", layer_idx));
        down_shexp.set_name(format!("blk.{}.ffn_down_shexp.0.weight", layer_idx));
        shared_experts.push(MoeExpert {
            gate_proj: gate_shexp,
            up_proj: up_shexp,
            down_proj: down_shexp,
            use_gelu: config.uses_gelu,
            swiglu_limit: 0.0,
        });
    }

    // Load shared expert gate weight if present (Qwen3Next).
    // This tensor may be BF16/F16 — convert to F32 for inference.
    let shared_expert_gate = source
        .try_load_tensor(&format!("{}.ffn_gate_inp_shexp.weight", prefix))?
        .map(shared_expert_gate_to_f32);
    if shared_expert_gate.is_some() {
        tracing::debug!("Layer {}: loaded shared expert gate", layer_idx);
    }

    let num_shared = shared_experts.len();
    let moe_config = MoeConfig {
        num_experts,
        num_experts_per_token: config.num_experts_per_token,
        expert_hidden_dim: expert_ffn_dim,
        num_shared_experts: num_shared,
        aux_loss_coef: 0.0,
        normalize_router_logits: false,
        renormalize_topk: config.moe_renormalize_topk,
    };

    // `MoeLayer::new` builds its own zeroed `router`/`experts` from
    // `moe_config` (including `renormalize_topk`) — both get immediately
    // overwritten below with the real router/experts already loaded above.
    // That's not dead work, though: `moe_config` (and the `MoeLayer::config`
    // field it becomes) is the only place `num_experts_per_token`,
    // `expert_hidden_dim`, and `num_shared_experts` end up, and
    // `MoeLayer::forward` reads `self.config` directly for those at
    // inference time.
    let mut moe_layer = MoeLayer::new(hidden_dim, moe_config);
    moe_layer.router = router;
    moe_layer.experts = experts;
    moe_layer.shared_experts = shared_experts;
    moe_layer.shared_expert_gate = shared_expert_gate;

    Ok(FfnLayer::Moe(moe_layer))
}

/// Convert a shared-expert gate weight tensor to F32, dequantizing BF16/F16
/// in place if needed (F32 passes through unchanged). Unsupported dtypes are
/// zeroed with a warning rather than failing the whole load.
fn shared_expert_gate_to_f32(t: Tensor) -> Tensor {
    use crate::safetensors::reader::{bf16_to_f32, f16_to_f32};

    if t.dtype() == DType::F32 {
        return t;
    }
    let raw = t.data();
    let f32_vals: Vec<f32> = match t.dtype() {
        DType::BF16 => bf16_to_f32(raw),
        DType::F16 => f16_to_f32(raw),
        _ => {
            tracing::warn!("Unsupported dtype for shared expert gate, zeroing");
            vec![0.0f32; t.numel()]
        }
    };
    let shape = t.shape().to_vec();
    Tensor::from_f32(&f32_vals, shape).unwrap()
}

/// Load a Hunyuan-family (v1-MoE and Hy3) MoE FFN layer: 1 shared expert +
/// N routed experts, reusing `DeepSeekMoeLayer` for the gating math.
/// Hunyuan-v1-MoE uses softmax/greedy/no-bias; Hy3 uses sigmoid/noaux_tc/
/// bias — both are expressed via `config.deepseek_moe`, and the
/// expert-routing bias tensor (present only for Hy3) is try-loaded
/// unconditionally since `DeepSeekMoeLayer::new` itself enforces it's
/// required only when the config's topk_method needs it.
fn load_hunyuan_moe_layer(source: &dyn ModelSource, layer_idx: usize) -> ModelResult<FfnLayer> {
    let prefix = format!("blk.{}", layer_idx);
    let config = source.config();
    let num_experts = config.num_experts;
    let hidden_dim = config.hidden_size;

    // GGUF reports ffn_gate_inp.weight dims as [hidden_dim, num_experts]
    // (ne0 = hidden, ne1 = num_experts), but the underlying flat data is
    // already expert-major (row e occupies data[e*hidden_dim..(e+1)*hidden_dim]) —
    // the same layout `MoeRouter::from_weight` relies on elsewhere in this
    // file. `DeepSeekMoeLayer` expects the HF row-major convention
    // `[num_experts, hidden_dim]`, so just relabel the shape; no data
    // permutation is needed since the bytes are already in that order.
    let router_weight =
        tensor_to_f32(source.load_tensor(&format!("{}.ffn_gate_inp.weight", prefix))?)?
            .reshape(vec![num_experts, hidden_dim])
            .map_err(|e| {
                ModelError::ConfigError(format!("failed to reshape router weight: {:?}", e))
            })?;

    let gate_exps = source.load_tensor(&format!("{}.ffn_gate_exps.weight", prefix))?;
    let up_exps = source.load_tensor(&format!("{}.ffn_up_exps.weight", prefix))?;
    let down_exps = source.load_tensor(&format!("{}.ffn_down_exps.weight", prefix))?;

    let mut routed_experts = Vec::with_capacity(num_experts);
    for e in 0..num_experts {
        let mut gate_proj = extract_expert_tensor(&gate_exps, e)?;
        let mut up_proj = extract_expert_tensor(&up_exps, e)?;
        let mut down_proj = extract_expert_tensor(&down_exps, e)?;

        gate_proj.set_name(format!("blk.{}.ffn_gate.{}.weight", layer_idx, e));
        up_proj.set_name(format!("blk.{}.ffn_up.{}.weight", layer_idx, e));
        down_proj.set_name(format!("blk.{}.ffn_down.{}.weight", layer_idx, e));

        routed_experts.push(MoeExpert {
            gate_proj,
            up_proj,
            down_proj,
            use_gelu: config.uses_gelu,
            swiglu_limit: 0.0,
        });
    }

    let mut shared_experts = Vec::new();
    if let (Some(mut gate_shexp), Some(mut up_shexp), Some(mut down_shexp)) = (
        source.try_load_tensor(&format!("{}.ffn_gate_shexp.weight", prefix))?,
        source.try_load_tensor(&format!("{}.ffn_up_shexp.weight", prefix))?,
        source.try_load_tensor(&format!("{}.ffn_down_shexp.weight", prefix))?,
    ) {
        gate_shexp.set_name(format!("blk.{}.ffn_gate_shexp.0.weight", layer_idx));
        up_shexp.set_name(format!("blk.{}.ffn_up_shexp.0.weight", layer_idx));
        down_shexp.set_name(format!("blk.{}.ffn_down_shexp.0.weight", layer_idx));
        shared_experts.push(MoeExpert {
            gate_proj: gate_shexp,
            up_proj: up_shexp,
            down_proj: down_shexp,
            use_gelu: config.uses_gelu,
            swiglu_limit: 0.0,
        });
    }

    // Expert-routing bias: present for Hy3 (NoauxTc), absent for
    // Hunyuan-v1-MoE (Greedy). Try-load unconditionally — DeepSeekMoeLayer::new
    // itself validates that NoauxTc requires this tensor, so no architecture
    // check is needed here.
    let expert_routing_bias = source.try_load_tensor(&format!("{}.ffn_expert_bias", prefix))?;

    // V4 hash-routing table: present only on hash layers; probed so all
    // other families are unaffected.
    let hash_routing = source.try_load_tensor(&format!("{prefix}.ffn_gate_tid2eid.weight"))?;

    let moe = DeepSeekMoeLayer::new(
        config.deepseek_moe.clone(),
        hidden_dim,
        num_experts,
        config.num_experts_per_token,
        router_weight,
        expert_routing_bias,
        hash_routing,
        ExpertBank::Resident(routed_experts),
        shared_experts,
    )
    .map_err(|e| {
        ModelError::ConfigError(format!(
            "layer {layer_idx} (tried tensor '{prefix}.ffn_expert_bias' for expert-routing bias): {e}"
        ))
    })?;

    Ok(FfnLayer::DeepSeekMoe(moe))
}

/// Extract a single expert's weight tensor from a batched 3D expert tensor.
///
/// Two producer conventions coexist for this fused tensor, both expert-major
/// in raw byte layout (each expert's block is contiguous, in expert-index
/// order) but disagreeing on where the shape vector places the experts axis:
///  * GGUF: `[ne0, ne1, n_expert]` — the expert dim is `ne[2]`, the
///    slowest-varying axis (last in the shape vec).
///  * SafeTensors' `load_batched_expert_tensor` now normalizes its fused
///    tensor to the same `[ne0, ne1, n_expert]` shape at the
///    fusion site (bytes are already expert-major, unchanged) — so both
///    producers agree on a single convention: the expert axis is always
///    `shape[2]`, and the expert count is derived from the tensor's own
///    shape rather than trusted from the caller.
///
/// This single-convention assumption is scoped to *this* (non-streaming,
/// resident-expert) load path only. The streaming path's
/// `TensorSpec::expert_slice_major` (streaming/spec.rs) deliberately still
/// tolerates both the `[n_experts, out, in]` and GGUF `[in, out, n_experts]`
/// shape conventions — do not assume that one converged too.
fn extract_expert_tensor(batched: &Tensor, expert_idx: usize) -> ModelResult<Tensor> {
    let shape = batched.shape();
    if shape.len() != 3 {
        return Err(ModelError::ConfigError(format!(
            "Expected 3D batched expert tensor, got shape {:?}",
            shape
        )));
    }
    let ne0 = shape[0];
    let ne1 = shape[1];
    let num_experts = shape[2];
    let expert_numel = ne0 * ne1;

    if expert_idx >= num_experts {
        return Err(ModelError::ConfigError(format!(
            "Expert index {} out of bounds ({})",
            expert_idx, num_experts
        )));
    }

    let per_expert_shape = vec![ne0, ne1];

    // Slice raw bytes directly and preserve the source dtype (mirrors
    // DeepSeek's `split_experts`, which never dequantizes BF16/F16 experts
    // at load — matmul kernels consume half-precision weights directly).
    // `block_size`/`block_bytes` are well-defined (1 element / dtype's
    // element size) for F32/F16/BF16 too, so this one path correctly
    // handles plain floating-point experts (the common non-MLA MoE
    // SafeTensors case) and legacy/K-quant block formats (GGUF) alike —
    // unlike the old `as_f32()`-only fallback, which rejected any non-F32,
    // non-block-quantized dtype (e.g. BF16) with `InvalidDType`.
    let block_size = batched.dtype().block_size();
    let block_bytes = batched.dtype().block_bytes();

    if !expert_numel.is_multiple_of(block_size) {
        return Err(ModelError::ConfigError(format!(
            "Expert tensor elements ({}) not aligned to block size ({})",
            expert_numel, block_size
        )));
    }

    let blocks_per_expert = expert_numel / block_size;
    let bytes_per_expert = blocks_per_expert * block_bytes;
    let byte_offset = expert_idx * bytes_per_expert;

    let raw_data = batched.data();
    let expert_bytes = &raw_data[byte_offset..byte_offset + bytes_per_expert];

    let mut tensor = Tensor::new(expert_bytes.to_vec(), per_expert_shape, batched.dtype())?;
    tensor.set_name(format!("expert.{}", expert_idx));
    Ok(tensor)
}

/// Gemma's HuggingFace implementation uses `(1 + weight)` in RMS norm, but
/// the GGUF converter (`convert_hf_to_gguf.py`) already adds +1 to norm
/// weights during conversion. The GGUF file contains final-form weights,
/// so no adjustment is needed at load time. This function is kept as a no-op
/// identity for documentation.
fn apply_gemma_norm_weight_offset(weight: Tensor) -> ModelResult<Tensor> {
    Ok(weight)
}

/// Get the DeltaNet config from any [`ModelSource`].
/// Returns None if the model has no SSM layers or is Mamba.
pub fn deltanet_config_from_source(source: &dyn ModelSource) -> Option<DeltaNetConfig> {
    let config = source.config();
    let arch = source.architecture();
    if !config.has_ssm() || matches!(arch, Architecture::Mamba | Architecture::Mamba2) {
        return None;
    }
    let d_inner = config.ssm_d_inner;
    let d_state = config.ssm_d_state;
    let num_v_heads = config.ssm_dt_rank;
    let num_k_heads = config.ssm_n_group.max(1);
    let head_v_dim = d_inner / num_v_heads.max(1);
    let head_k_dim = d_state;
    let conv_kernel = config.ssm_conv_kernel;
    let q_dim = num_k_heads * head_k_dim;
    let k_dim = num_k_heads * head_k_dim;
    let qkv_dim = q_dim + k_dim + d_inner;

    Some(DeltaNetConfig {
        d_inner,
        d_state,
        num_v_heads,
        num_k_heads,
        head_v_dim,
        head_k_dim,
        conv_kernel,
        qkv_dim,
        // Qwen4Exp gates with sigmoid; every other DeltaNet architecture
        // (Qwen3Next/Qwen3.5) uses silu.
        gate_activation: if matches!(arch, Architecture::Qwen4Exp) {
            DeltaNetGateActivation::Sigmoid
        } else {
            DeltaNetGateActivation::Silu
        },
        // The Q/K L2 epsilon is the reference's hard-coded `1e-6` for every
        // architecture (see `load_deltanet_layer`).
        norm_eps: DeltaNetConfig::DEFAULT_NORM_EPS,
    })
}

/// Convenience function to load a LLaMA-like model from a GGUF file
///
/// Supports all LLaMA-compatible architectures including Qwen3 MoE.
pub fn load_llama_model<P: AsRef<Path>>(path: P) -> ModelResult<LlamaModel> {
    let loader = ModelLoader::load(path)?;

    if !loader.architecture().is_llama_like() {
        return Err(ModelError::UnsupportedArchitecture(
            loader.architecture().to_string(),
        ));
    }

    loader.build_model()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::config::{AttentionLayerConfig, AttentionLayerType, ExpertFamily};
    use std::collections::HashMap;

    /// Minimal in-memory ModelSource for exercising the assembly free functions
    /// without a real GGUF file.
    struct MockSource {
        tensors: HashMap<String, Tensor>,
        config: ModelConfig,
        arch: Architecture,
    }

    impl ModelSource for MockSource {
        fn config(&self) -> &ModelConfig {
            &self.config
        }
        fn config_mut(&mut self) -> &mut ModelConfig {
            &mut self.config
        }
        fn architecture(&self) -> Architecture {
            self.arch
        }
        fn load_tensor(&self, name: &str) -> ModelResult<Tensor> {
            self.tensors
                .get(name)
                .cloned()
                .ok_or_else(|| ModelError::MissingTensor(name.to_string()))
        }
        fn try_load_tensor(&self, name: &str) -> ModelResult<Option<Tensor>> {
            Ok(self.tensors.get(name).cloned())
        }
    }

    /// The gated DeltaNet's output gate is silu for every Qwen3Next/Qwen3.5
    /// model and sigmoid only for Qwen4Exp. Its Q/K L2 epsilon is the
    /// reference's hard-coded `1e-6` for every architecture.
    #[test]
    fn test_deltanet_gate_activation_and_norm_eps_by_architecture() {
        let config = ModelConfig {
            ssm_d_inner: 4,
            ssm_d_state: 2,
            ssm_n_group: 1,
            ssm_dt_rank: 1,
            ssm_conv_kernel: 4,
            ..Default::default()
        };

        let qwen3next = MockSource {
            tensors: HashMap::new(),
            config: config.clone(),
            arch: Architecture::Qwen3Next,
        };
        let dn_qwen3next =
            deltanet_config_from_source(&qwen3next).expect("Qwen3Next has SSM layers");
        assert_eq!(dn_qwen3next.gate_activation, DeltaNetGateActivation::Silu);
        assert_eq!(dn_qwen3next.norm_eps, DeltaNetConfig::DEFAULT_NORM_EPS);

        let qwen4exp = MockSource {
            tensors: HashMap::new(),
            config,
            arch: Architecture::Qwen4Exp,
        };
        let dn_qwen4exp = deltanet_config_from_source(&qwen4exp).expect("Qwen4Exp has SSM layers");
        assert_eq!(dn_qwen4exp.gate_activation, DeltaNetGateActivation::Sigmoid);
        assert_eq!(
            dn_qwen4exp.norm_eps,
            DeltaNetConfig::DEFAULT_NORM_EPS,
            "the reference's delta-rule kernels hard-code the Q/K L2 epsilon"
        );
    }

    /// A malformed DeltaNet metadata set (zero `time_step_rank`) must be an
    /// `InvalidMetadata` error, not a divide-by-zero panic. The loader's guard
    /// is what covers a `qwen4exp` GGUF whose recurrent schedule is present but
    /// whose `ssm.*` keys are absent, since `parse_qwen4exp_config` does not
    /// require them.
    #[test]
    fn deltanet_zero_time_step_rank_is_an_error_not_a_panic() {
        let mock = MockSource {
            tensors: HashMap::new(),
            config: ModelConfig {
                ssm_d_inner: 4,
                ssm_d_state: 2,
                ssm_n_group: 1,
                ssm_dt_rank: 0,
                ssm_conv_kernel: 4,
                ..Default::default()
            },
            arch: Architecture::Qwen4Exp,
        };
        match load_deltanet_layer(&mock, 0).unwrap_err() {
            ModelError::InvalidMetadata { key, .. } => {
                assert!(key.ends_with("time_step_rank"), "got key {key}");
            }
            other => panic!("expected InvalidMetadata, got {other:?}"),
        }
    }

    /// `conv_kernel == 1` makes `DeltaNetLayer::apply_conv1d`'s ring buffer
    /// empty, so `(buf_len - 1) * channels` underflows and panics on the first
    /// GDN token. The geometry guard must reject it at load, mirroring the
    /// device twin's `kernel_size >= 2`. Both `1` (the underflowing value) and
    /// the old accepted `0` must error; the previous guard only rejected `0`.
    #[test]
    fn deltanet_conv_kernel_below_two_is_an_error_not_a_panic() {
        for conv_kernel in [0usize, 1] {
            let mock = MockSource {
                tensors: HashMap::new(),
                config: ModelConfig {
                    ssm_d_inner: 4,
                    ssm_d_state: 2,
                    ssm_n_group: 1,
                    ssm_dt_rank: 1,
                    ssm_conv_kernel: conv_kernel,
                    ..Default::default()
                },
                arch: Architecture::Qwen4Exp,
            };
            match load_deltanet_layer(&mock, 0).unwrap_err() {
                ModelError::InvalidMetadata { key, message } => {
                    assert!(key.ends_with("conv_kernel"), "got key {key}");
                    assert!(
                        message.contains(">= 2"),
                        "the error must name the minimum: {message}"
                    );
                }
                other => {
                    panic!("conv_kernel {conv_kernel}: expected InvalidMetadata, got {other:?}")
                }
            }
        }
    }

    /// `DeltaNetLayer::forward` computes `kv_ratio = num_v_heads / num_k_heads`
    /// and tiles Q/K to `num_k_heads * kv_ratio`, so a `num_v_heads` that is
    /// not a multiple of `num_k_heads` (including `num_k_heads > num_v_heads`)
    /// leaves the tile too short and indexes past its end on the first
    /// recurrent token. The loader's geometry guard must mirror the fused
    /// device twin and reject it as `InvalidMetadata` naming `ssm.group_count`.
    #[test]
    fn deltanet_group_count_not_dividing_time_step_rank_is_an_error_not_a_panic() {
        // (d_inner, dt_rank, n_group): d_inner is a multiple of dt_rank so the
        // earlier inner_size check passes; 4 % 3 and 2 % 4 are both nonzero,
        // the second exercising the group-larger-than-v-heads (ratio 0) case.
        for (d_inner, dt_rank, n_group) in [(8usize, 4usize, 3usize), (4, 2, 4)] {
            let mock = MockSource {
                tensors: HashMap::new(),
                config: ModelConfig {
                    ssm_d_inner: d_inner,
                    ssm_d_state: 2,
                    ssm_n_group: n_group,
                    ssm_dt_rank: dt_rank,
                    ssm_conv_kernel: 4,
                    ..Default::default()
                },
                arch: Architecture::Qwen4Exp,
            };
            match load_deltanet_layer(&mock, 0).unwrap_err() {
                ModelError::InvalidMetadata { key, message } => {
                    assert!(key.ends_with("group_count"), "got key {key}");
                    assert!(
                        message.contains("group_count") && message.contains("time_step_rank"),
                        "the error must name both fields: {message}"
                    );
                }
                other => panic!(
                    "d_inner {d_inner}, dt_rank {dt_rank}, n_group {n_group}: \
                     expected InvalidMetadata, got {other:?}"
                ),
            }
        }
    }

    /// `load_deltanet_layer` must element-check each SSM tensor, as
    /// `load_mamba2_layer` does. Its forward indexes `ssm_a`/`ssm_dt.bias` per
    /// value head, `ssm_conv1d.weight` over `conv_kernel * qkv_dim` taps and
    /// `ssm_norm.weight` over `head_v_dim`; a short tensor would panic on the
    /// host and out-of-bounds-read in the fused device recurrence.
    #[test]
    fn deltanet_short_ssm_tensors_are_errors_not_panics() {
        // d_inner = 4, num_v_heads = ssm_dt_rank = 2, so head_v_dim = 2;
        // qkv_dim = 2 * (1 * 2) + 4 = 8 and conv taps = 4 * 8 = 32. The norm
        // check must key on head_v_dim (2), not d_inner (4): a [4] tensor is
        // the old wrong expectation and must be refused.
        let config = || ModelConfig {
            ssm_d_inner: 4,
            ssm_d_state: 2,
            ssm_n_group: 1,
            ssm_dt_rank: 2,
            ssm_conv_kernel: 4,
            ..Default::default()
        };
        // (tensor name, valid shape, a short/oversized shape)
        let checked: [(&str, Vec<usize>, Vec<usize>); 4] = [
            ("blk.0.ssm_conv1d.weight", vec![4, 8], vec![3, 8]),
            ("blk.0.ssm_a", vec![2], vec![1]),
            ("blk.0.ssm_dt.bias", vec![2], vec![1]),
            ("blk.0.ssm_norm.weight", vec![2], vec![4]),
        ];
        for (bad_name, good_shape, bad_shape) in checked {
            let mut tensors = HashMap::new();
            for name in [
                "blk.0.attn_qkv.weight",
                "blk.0.attn_gate.weight",
                "blk.0.ssm_ba.weight",
                "blk.0.ssm_out.weight",
            ] {
                tensors.insert(name.to_string(), Tensor::zeros(vec![2, 2], DType::F32));
            }
            tensors.insert(
                "blk.0.ssm_conv1d.weight".into(),
                Tensor::zeros(vec![4, 8], DType::F32),
            );
            tensors.insert("blk.0.ssm_a".into(), Tensor::zeros(vec![2], DType::F32));
            tensors.insert(
                "blk.0.ssm_dt.bias".into(),
                Tensor::zeros(vec![2], DType::F32),
            );
            tensors.insert(
                "blk.0.ssm_norm.weight".into(),
                Tensor::zeros(vec![2], DType::F32),
            );
            // Corrupt only the tensor under test; every earlier check passes.
            tensors.insert(
                bad_name.to_string(),
                Tensor::zeros(bad_shape.clone(), DType::F32),
            );
            let mock = MockSource {
                tensors,
                config: config(),
                arch: Architecture::Qwen4Exp,
            };
            match load_deltanet_layer(&mock, 0).unwrap_err() {
                ModelError::TensorShapeMismatch {
                    name,
                    expected,
                    got,
                } => {
                    assert_eq!(name, bad_name, "the error must name the short tensor");
                    assert_eq!(expected, vec![good_shape.iter().product::<usize>()]);
                    assert_eq!(got, bad_shape, "{bad_name}: got shape");
                }
                other => panic!("{bad_name}: expected TensorShapeMismatch, got {other:?}"),
            }
        }
    }

    /// `extract_expert_tensor` derives its own expert count from `shape[2]`
    /// rather than trusting a caller-supplied count — restores pre-regression
    /// acceptance of a fused tensor whose encoded expert count (`shape[2]`)
    /// exceeds whatever count the caller happens to iterate over (e.g. a
    /// fixture tensor with more experts than a config declares). Only
    /// `expert_idx` bounds are checked.
    #[test]
    fn test_extract_expert_tensor_accepts_shape2_exceeding_caller_count() {
        // ne0=4, ne1=8, encoded num_experts=6.
        let batched = Tensor::zeros(vec![4, 8, 6], DType::F32);

        let t = extract_expert_tensor(&batched, 5).unwrap();
        assert_eq!(t.shape(), &[4, 8]);

        // Still bounds-checks against the tensor's own encoded count.
        let err = extract_expert_tensor(&batched, 6).unwrap_err();
        assert!(err.to_string().contains("out of bounds"));
    }

    /// A quantized MoE router -- what `--quantize q8_0` emits by policy --
    /// must be widened to f32 at load, because `MoeRouter::route` reads the
    /// weight with `as_f32`. The assertion is at ROUTING, not load: without
    /// the widening `load_moe_layer` still succeeds and the first route fails
    /// with `InvalidDType`.
    #[test]
    fn test_load_moe_layer_dequantizes_a_quantized_router() {
        use crate::gguf::GgmlType;
        use crate::gguf::quantize::quantize_from_f32;

        let hidden = 32usize;
        let expert_ffn = 4usize;
        let num_experts = 4usize;

        let vals: Vec<f32> = (0..hidden * num_experts).map(|i| (i % 3) as f32).collect();
        let bytes = quantize_from_f32(&vals, GgmlType::Q8_0).unwrap();
        let mut tensors = HashMap::new();
        tensors.insert(
            "blk.0.ffn_gate_inp.weight".to_string(),
            Tensor::new(bytes, vec![hidden, num_experts], DType::Q8_0).unwrap(),
        );
        for name in [
            "blk.0.ffn_gate_exps.weight",
            "blk.0.ffn_up_exps.weight",
            "blk.0.ffn_down_exps.weight",
        ] {
            tensors.insert(
                name.to_string(),
                Tensor::zeros(vec![hidden, expert_ffn, num_experts], DType::F32),
            );
        }
        let src = MockSource {
            tensors,
            config: ModelConfig {
                hidden_size: hidden,
                num_experts,
                num_experts_per_token: 2,
                expert_intermediate_size: expert_ffn,
                ..Default::default()
            },
            arch: Architecture::Qwen3Moe,
        };

        let FfnLayer::Moe(moe) = load_moe_layer(&src, 0).unwrap() else {
            panic!("expected a MoE layer");
        };
        let input = Tensor::from_f32(&vec![1.0f32; hidden], vec![hidden]).unwrap();
        moe.router
            .route(&input)
            .expect("a quantized router must be widened to f32 at load");
    }

    /// C3: router declares a different expert count than `config.num_experts`
    /// (e.g. config=4 vs fused/router=8). Must be a load-time `ConfigError`
    /// naming all three counts, not a silent load that panics later when the
    /// router selects an out-of-range expert index into a 4-expert bank.
    #[test]
    fn test_load_moe_layer_router_config_mismatch_errors_at_load() {
        let hidden = 2usize;
        let expert_ffn = 3usize;
        let config_num_experts = 4usize;
        let router_num_experts = 8usize;

        let mut tensors = HashMap::new();
        tensors.insert(
            "blk.0.ffn_gate_inp.weight".to_string(),
            Tensor::zeros(vec![hidden, router_num_experts], DType::F32),
        );
        // Fused tensors: ne-order [in, out, n_experts]; encoded count (8)
        // agrees with the router, but NOT with config.num_experts (4).
        for name in [
            "blk.0.ffn_gate_exps.weight",
            "blk.0.ffn_up_exps.weight",
            "blk.0.ffn_down_exps.weight",
        ] {
            tensors.insert(
                name.to_string(),
                Tensor::zeros(vec![hidden, expert_ffn, router_num_experts], DType::F32),
            );
        }

        let config = ModelConfig {
            hidden_size: hidden,
            num_experts: config_num_experts,
            num_experts_per_token: 2,
            expert_intermediate_size: expert_ffn,
            ..Default::default()
        };
        let src = MockSource {
            tensors,
            config,
            arch: Architecture::Qwen3Moe,
        };

        let err = load_moe_layer(&src, 0).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("8"), "expected router count in message: {msg}");
        assert!(msg.contains('4'), "expected config count in message: {msg}");
        assert!(
            !msg.contains("expert-axis-first"),
            "no legacy-layout hint expected here (fused shape[0] != expected count): {msg}"
        );
    }

    /// C4: legacy-layout diagnostic. A fused tensor still shaped
    /// expert-axis-first (`[n_experts, in, out]`) gets mis-sliced by
    /// `extract_expert_tensor`'s single ne-order convention (which always
    /// reads `shape[2]` as the expert axis) — when that produces a count
    /// mismatch AND the tensor's `shape[0]` equals the expected expert
    /// count (the tell-tale sign of the legacy layout), the error should
    /// name that specific cause.
    #[test]
    fn test_load_moe_layer_legacy_expert_axis_first_gets_diagnostic_hint() {
        let hidden = 3usize;
        let config_num_experts = 4usize;
        let router_num_experts = 8usize;

        let mut tensors = HashMap::new();
        tensors.insert(
            "blk.0.ffn_gate_inp.weight".to_string(),
            Tensor::zeros(vec![hidden, router_num_experts], DType::F32),
        );
        // Legacy expert-axis-first layout: real shape is
        // [n_experts=4, in, out=8]. Our single-convention code reads
        // shape[2]=8 as the expert count (agreeing with the router's wrong
        // count of 8) while shape[0]=4 is actually the true expert count.
        for name in [
            "blk.0.ffn_gate_exps.weight",
            "blk.0.ffn_up_exps.weight",
            "blk.0.ffn_down_exps.weight",
        ] {
            tensors.insert(
                name.to_string(),
                Tensor::zeros(
                    vec![config_num_experts, hidden, router_num_experts],
                    DType::F32,
                ),
            );
        }

        let config = ModelConfig {
            hidden_size: hidden,
            num_experts: config_num_experts,
            num_experts_per_token: 2,
            expert_intermediate_size: hidden,
            ..Default::default()
        };
        let src = MockSource {
            tensors,
            config,
            arch: Architecture::Qwen3Moe,
        };

        let err = load_moe_layer(&src, 0).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("expert-axis-first"),
            "expected legacy-layout hint: {msg}"
        );
    }

    /// A2: fused tensor encodes MORE experts than config declares, while
    /// router and config agree (the "silent truncation" case: the old
    /// tautological `loaded_experts != num_experts` check could never catch
    /// this, since the extraction loop is bounded by `config.num_experts`
    /// and therefore always produces exactly that many entries).
    #[test]
    fn test_load_moe_layer_fused_shape2_exceeds_config_errors_at_load() {
        let hidden = 2usize;
        let expert_ffn = 3usize;
        let config_num_experts = 4usize;
        let fused_num_experts = 8usize;

        let mut tensors = HashMap::new();
        tensors.insert(
            "blk.0.ffn_gate_inp.weight".to_string(),
            Tensor::zeros(vec![hidden, config_num_experts], DType::F32),
        );
        for name in [
            "blk.0.ffn_gate_exps.weight",
            "blk.0.ffn_up_exps.weight",
            "blk.0.ffn_down_exps.weight",
        ] {
            tensors.insert(
                name.to_string(),
                Tensor::zeros(vec![hidden, expert_ffn, fused_num_experts], DType::F32),
            );
        }

        let config = ModelConfig {
            hidden_size: hidden,
            num_experts: config_num_experts,
            num_experts_per_token: 2,
            expert_intermediate_size: expert_ffn,
            ..Default::default()
        };
        let src = MockSource {
            tensors,
            config,
            arch: Architecture::Qwen3Moe,
        };

        let err = load_moe_layer(&src, 0).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains('8'), "expected fused count in message: {msg}");
        assert!(msg.contains('4'), "expected config count in message: {msg}");
    }

    /// A2: a self-consistent legacy expert-axis-first file ([n, in, out])
    /// where router and config both agree on `n` still gets caught, because
    /// the pre-loop check reads the fused tensor's own shape[2] (= out,
    /// which here is NOT n) rather than trusting the loop's iteration
    /// count.
    #[test]
    fn test_load_moe_layer_self_consistent_legacy_layout_errors_at_load() {
        let hidden = 3usize;
        let n_experts = 4usize;
        let legacy_out = 6usize; // deliberately != n_experts

        let mut tensors = HashMap::new();
        tensors.insert(
            "blk.0.ffn_gate_inp.weight".to_string(),
            Tensor::zeros(vec![hidden, n_experts], DType::F32),
        );
        // Legacy expert-axis-first layout: real shape [n_experts, hidden, out].
        // Router and config both agree on n_experts; only the fused
        // tensor's own shape[2] (= legacy_out) disagrees.
        for name in [
            "blk.0.ffn_gate_exps.weight",
            "blk.0.ffn_up_exps.weight",
            "blk.0.ffn_down_exps.weight",
        ] {
            tensors.insert(
                name.to_string(),
                Tensor::zeros(vec![n_experts, hidden, legacy_out], DType::F32),
            );
        }

        let config = ModelConfig {
            hidden_size: hidden,
            num_experts: n_experts,
            num_experts_per_token: 2,
            expert_intermediate_size: hidden,
            ..Default::default()
        };
        let src = MockSource {
            tensors,
            config,
            arch: Architecture::Qwen3Moe,
        };

        let err = load_moe_layer(&src, 0).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("expert-axis-first"),
            "expected legacy-layout hint: {msg}"
        );
    }

    /// A2: fused tensor encodes FEWER experts than config declares — must
    /// route through the rich three-count diagnostic, not
    /// `extract_expert_tensor`'s raw "out of bounds" error (which used to
    /// fire first because the count check ran after the extraction loop).
    #[test]
    fn test_load_moe_layer_fused_shape2_below_config_gets_rich_error_not_raw_bounds() {
        let hidden = 2usize;
        let expert_ffn = 3usize;
        let config_num_experts = 8usize;
        let fused_num_experts = 4usize;

        let mut tensors = HashMap::new();
        tensors.insert(
            "blk.0.ffn_gate_inp.weight".to_string(),
            Tensor::zeros(vec![hidden, config_num_experts], DType::F32),
        );
        for name in [
            "blk.0.ffn_gate_exps.weight",
            "blk.0.ffn_up_exps.weight",
            "blk.0.ffn_down_exps.weight",
        ] {
            tensors.insert(
                name.to_string(),
                Tensor::zeros(vec![hidden, expert_ffn, fused_num_experts], DType::F32),
            );
        }

        let config = ModelConfig {
            hidden_size: hidden,
            num_experts: config_num_experts,
            num_experts_per_token: 2,
            expert_intermediate_size: expert_ffn,
            ..Default::default()
        };
        let src = MockSource {
            tensors,
            config,
            arch: Architecture::Qwen3Moe,
        };

        let err = load_moe_layer(&src, 0).unwrap_err();
        let msg = err.to_string();
        assert!(
            !msg.contains("out of bounds"),
            "expected the rich mismatch diagnostic, not the raw bounds error: {msg}"
        );
        assert!(msg.contains('4'), "expected fused count in message: {msg}");
        assert!(msg.contains('8'), "expected config count in message: {msg}");
    }

    /// A2: F16 shared-expert gate tensors must dequantize to F32 with
    /// correct values, not silently zero (previously only BF16 was handled;
    /// F16 fell through to the "unsupported dtype, zeroing" arm).
    #[test]
    fn test_shared_expert_gate_to_f32_handles_f16() {
        let vals = [0.5f32, -1.25, 2.0, 0.0];
        let bytes: Vec<u8> = vals
            .iter()
            .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
            .collect();
        let t = Tensor::new(bytes, vec![4], DType::F16).unwrap();

        let out = shared_expert_gate_to_f32(t);
        assert_eq!(out.dtype(), DType::F32);
        let data = out.as_f32().unwrap();
        for (got, want) in data.iter().zip(vals.iter()) {
            assert!((got - want).abs() < 1e-3, "got {got}, want {want}");
        }
    }

    /// A2 regression guard: BF16 conversion must keep working (F16 arm was
    /// added alongside it, must not disturb this path).
    #[test]
    fn test_shared_expert_gate_to_f32_handles_bf16() {
        let vals = [0.5f32, -1.25, 2.0, 0.0];
        let bytes: Vec<u8> = vals
            .iter()
            .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
            .collect();
        let t = Tensor::new(bytes, vec![4], DType::BF16).unwrap();

        let out = shared_expert_gate_to_f32(t);
        let data = out.as_f32().unwrap();
        for (got, want) in data.iter().zip(vals.iter()) {
            assert!((got - want).abs() < 1e-2, "got {got}, want {want}");
        }
    }

    /// Gemma 4 global (full-attention) layers set `attention_k_eq_v`: the value
    /// projection is tied to the key projection, so the GGUF omits `attn_v.weight`
    /// entirely. The loader must alias V to K for those layers instead of failing
    /// with `MissingTensor`.
    #[test]
    fn test_load_full_attention_aliases_v_to_k_when_v_absent() {
        let hidden = 3840usize;
        let num_heads = 16usize;
        let kv_heads = 1usize; // global layer uses a single KV head
        let head_dim = 512usize; // global head_dim
        let kl = head_dim;
        let q_out = num_heads * kl; // no attention gate

        let mut tensors = HashMap::new();
        // GGUF convention: weight shape is [in_features, out_features].
        tensors.insert(
            "blk.1.attn_k.weight".to_string(),
            Tensor::zeros(vec![hidden, kv_heads * kl], DType::F32),
        );
        tensors.insert(
            "blk.1.attn_output.weight".to_string(),
            Tensor::zeros(vec![num_heads * head_dim, hidden], DType::F32),
        );
        // Deliberately NO "blk.1.attn_v.weight" — this is the global layer.

        let mut config = ModelConfig {
            num_heads,
            hidden_size: hidden,
            attn_logit_softcap: 0.0,
            ..Default::default()
        };
        config.attention_layer_configs = Some(vec![
            AttentionLayerConfig {
                layer_type: AttentionLayerType::Sliding,
                head_dim: 256,
                num_kv_heads: 8,
                rope_freq_base: 10_000.0,
                rope_dims: 256,
                sliding_window: 1024,
            },
            AttentionLayerConfig {
                layer_type: AttentionLayerType::Global,
                head_dim: 512,
                num_kv_heads: 1,
                rope_freq_base: 1_000_000.0,
                rope_dims: 128,
                sliding_window: 0,
            },
        ]);

        let src = MockSource {
            tensors,
            config,
            arch: Architecture::Gemma4,
        };
        let wq = Tensor::zeros(vec![hidden, q_out], DType::F32);

        let attn = load_full_attention(&src, 1, wq)
            .expect("global layer with tied K/V should load without attn_v");

        assert_eq!(
            attn.wv.out_features, attn.wk.out_features,
            "V projection must alias K projection when attn_v is absent"
        );
        assert_eq!(attn.wv.out_features, kv_heads * kl);
    }

    #[test]
    fn test_load_full_attention_sets_qk_norm_after_rope_for_hunyuan() {
        let hidden = 64usize;
        let num_heads = 4usize;
        let kv_heads = 4usize;
        let head_dim = 16usize;

        let mut tensors = HashMap::new();
        tensors.insert(
            "blk.0.attn_q.weight".to_string(),
            Tensor::zeros(vec![hidden, num_heads * head_dim], DType::F32),
        );
        tensors.insert(
            "blk.0.attn_k.weight".to_string(),
            Tensor::zeros(vec![hidden, kv_heads * head_dim], DType::F32),
        );
        tensors.insert(
            "blk.0.attn_v.weight".to_string(),
            Tensor::zeros(vec![hidden, kv_heads * head_dim], DType::F32),
        );
        tensors.insert(
            "blk.0.attn_output.weight".to_string(),
            Tensor::zeros(vec![num_heads * head_dim, hidden], DType::F32),
        );

        let config = ModelConfig {
            num_heads,
            num_kv_heads: kv_heads,
            head_dim,
            key_length: head_dim,
            value_length: head_dim,
            hidden_size: hidden,
            ..Default::default()
        };

        let source = MockSource {
            tensors,
            config,
            arch: Architecture::HunyuanDense,
        };

        let attn = load_full_attention(
            &source,
            0,
            source.tensors.get("blk.0.attn_q.weight").unwrap().clone(),
        )
        .unwrap();

        assert!(
            attn.qk_norm_after_rope,
            "HunyuanDense must set qk_norm_after_rope"
        );
    }

    #[test]
    fn test_load_hunyuan_moe_layer_builds_deepseek_moe_ffn() {
        let hidden = 8usize;
        let num_experts = 2usize;
        let expert_ffn_dim = 4usize;

        let mut tensors = HashMap::new();
        tensors.insert(
            "blk.0.ffn_gate_inp.weight".to_string(),
            Tensor::zeros(vec![hidden, num_experts], DType::F32),
        );
        tensors.insert(
            "blk.0.ffn_gate_exps.weight".to_string(),
            Tensor::zeros(vec![hidden, expert_ffn_dim, num_experts], DType::F32),
        );
        tensors.insert(
            "blk.0.ffn_up_exps.weight".to_string(),
            Tensor::zeros(vec![hidden, expert_ffn_dim, num_experts], DType::F32),
        );
        tensors.insert(
            "blk.0.ffn_down_exps.weight".to_string(),
            Tensor::zeros(vec![expert_ffn_dim, hidden, num_experts], DType::F32),
        );
        tensors.insert(
            "blk.0.ffn_gate_shexp.weight".to_string(),
            Tensor::zeros(vec![hidden, expert_ffn_dim], DType::F32),
        );
        tensors.insert(
            "blk.0.ffn_up_shexp.weight".to_string(),
            Tensor::zeros(vec![hidden, expert_ffn_dim], DType::F32),
        );
        tensors.insert(
            "blk.0.ffn_down_shexp.weight".to_string(),
            Tensor::zeros(vec![expert_ffn_dim, hidden], DType::F32),
        );

        let config = ModelConfig {
            hidden_size: hidden,
            num_experts,
            num_experts_per_token: 1,
            expert_intermediate_size: expert_ffn_dim,
            deepseek_moe: DeepSeekMoeConfig {
                n_shared_experts: 1,
                first_k_dense_replace: 0,
                moe_layer_freq: 1,
                routed_scaling_factor: 1.0,
                scoring_func: ScoringFunc::Softmax,
                topk_method: TopkMethod::Greedy,
                norm_topk_prob: true,
                n_group: 1,
                topk_group: 1,
            },
            ..Default::default()
        };

        let source = MockSource {
            tensors,
            config,
            arch: Architecture::HunyuanMoe,
        };

        let ffn_layer = load_hunyuan_moe_layer(&source, 0).unwrap();
        match ffn_layer {
            FfnLayer::DeepSeekMoe(_) => {}
            other => panic!("expected FfnLayer::DeepSeekMoe, got {other:?}"),
        }
    }

    #[test]
    fn test_load_hunyuan_moe_layer_loads_optional_expert_bias() {
        let hidden = 8usize;
        let num_experts = 2usize;
        let expert_ffn_dim = 4usize;

        let mut tensors = HashMap::new();
        tensors.insert(
            "blk.0.ffn_gate_inp.weight".to_string(),
            Tensor::zeros(vec![hidden, num_experts], DType::F32),
        );
        tensors.insert(
            "blk.0.ffn_gate_exps.weight".to_string(),
            Tensor::zeros(vec![hidden, expert_ffn_dim, num_experts], DType::F32),
        );
        tensors.insert(
            "blk.0.ffn_up_exps.weight".to_string(),
            Tensor::zeros(vec![hidden, expert_ffn_dim, num_experts], DType::F32),
        );
        tensors.insert(
            "blk.0.ffn_down_exps.weight".to_string(),
            Tensor::zeros(vec![expert_ffn_dim, hidden, num_experts], DType::F32),
        );
        tensors.insert(
            "blk.0.ffn_gate_shexp.weight".to_string(),
            Tensor::zeros(vec![hidden, expert_ffn_dim], DType::F32),
        );
        tensors.insert(
            "blk.0.ffn_up_shexp.weight".to_string(),
            Tensor::zeros(vec![hidden, expert_ffn_dim], DType::F32),
        );
        tensors.insert(
            "blk.0.ffn_down_shexp.weight".to_string(),
            Tensor::zeros(vec![expert_ffn_dim, hidden], DType::F32),
        );
        tensors.insert(
            "blk.0.ffn_expert_bias".to_string(),
            Tensor::zeros(vec![num_experts], DType::F32),
        );

        let config = ModelConfig {
            hidden_size: hidden,
            num_experts,
            num_experts_per_token: 1,
            expert_intermediate_size: expert_ffn_dim,
            deepseek_moe: DeepSeekMoeConfig {
                n_shared_experts: 1,
                first_k_dense_replace: 0,
                moe_layer_freq: 1,
                routed_scaling_factor: 2.826,
                scoring_func: ScoringFunc::Sigmoid,
                topk_method: TopkMethod::NoauxTc,
                norm_topk_prob: true,
                n_group: 1,
                topk_group: 1,
            },
            ..Default::default()
        };

        let source = MockSource {
            tensors,
            config,
            arch: Architecture::Hy3,
        };

        let ffn_layer = load_hunyuan_moe_layer(&source, 0).unwrap();
        let FfnLayer::DeepSeekMoe(moe) = ffn_layer else {
            panic!("expected FfnLayer::DeepSeekMoe");
        };
        assert!(
            moe.expert_routing_bias.is_some(),
            "Hy3-shaped MockSource must produce Some(expert_routing_bias)"
        );
    }

    #[test]
    fn test_load_hunyuan_moe_layer_missing_bias_error_names_layer_and_tensor() {
        let hidden = 8usize;
        let num_experts = 2usize;
        let expert_ffn_dim = 4usize;

        let mut tensors = HashMap::new();
        tensors.insert(
            "blk.3.ffn_gate_inp.weight".to_string(),
            Tensor::zeros(vec![hidden, num_experts], DType::F32),
        );
        tensors.insert(
            "blk.3.ffn_gate_exps.weight".to_string(),
            Tensor::zeros(vec![hidden, expert_ffn_dim, num_experts], DType::F32),
        );
        tensors.insert(
            "blk.3.ffn_up_exps.weight".to_string(),
            Tensor::zeros(vec![hidden, expert_ffn_dim, num_experts], DType::F32),
        );
        tensors.insert(
            "blk.3.ffn_down_exps.weight".to_string(),
            Tensor::zeros(vec![expert_ffn_dim, hidden, num_experts], DType::F32),
        );
        // Deliberately no ffn_expert_bias tensor, and no shared expert tensors either.

        let config = ModelConfig {
            hidden_size: hidden,
            num_experts,
            num_experts_per_token: 1,
            expert_intermediate_size: expert_ffn_dim,
            deepseek_moe: DeepSeekMoeConfig {
                n_shared_experts: 0,
                first_k_dense_replace: 0,
                moe_layer_freq: 1,
                routed_scaling_factor: 2.826,
                scoring_func: ScoringFunc::Sigmoid,
                topk_method: TopkMethod::NoauxTc,
                norm_topk_prob: true,
                n_group: 1,
                topk_group: 1,
            },
            ..Default::default()
        };

        let source = MockSource {
            tensors,
            config,
            arch: Architecture::Hy3,
        };

        let err = load_hunyuan_moe_layer(&source, 3).unwrap_err();
        let msg = format!("{err}");
        assert!(
            msg.contains("layer 3"),
            "error should name the layer index, got: {msg}"
        );
        assert!(
            msg.contains("blk.3.ffn_expert_bias"),
            "error should name the exact tensor key that was tried, got: {msg}"
        );
    }

    #[test]
    fn test_architecture_detection() {
        assert!(Architecture::Llama.is_llama_like());
        assert!(Architecture::Mistral.is_llama_like());
        assert!(Architecture::GPT2.is_llama_like());
        assert!(!Architecture::Bert.is_llama_like());
        assert!(!Architecture::Mamba.is_llama_like());
    }

    /// Writes a tiny dense (non-MoE) llama-shaped GGUF: 1 layer, hidden=8,
    /// 2 heads, plain (non-fused) `ffn_gate`/`ffn_up`/`ffn_down`, F32
    /// throughout, `expert_count` absent (defaults to 0 in `parse_config`).
    fn write_tiny_dense_gguf() -> (tempfile::TempDir, std::path::PathBuf) {
        use crate::gguf::{GgmlType, GgufBuilder, TensorToWrite};

        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("tiny_dense.gguf");

        let hidden = 8usize;
        let heads = 2usize;
        let head_dim = hidden / heads;
        let inter = 16usize;
        let vocab = 12usize;

        let const_bytes = |n: usize, value: f32| -> Vec<u8> {
            vec![value; n]
                .iter()
                .flat_map(|f| f.to_le_bytes())
                .collect()
        };

        let mut b = GgufBuilder::new()
            .version(3)
            .architecture("llama")
            .metadata(
                "llama.embedding_length",
                MetadataValue::Uint32(hidden as u32),
            )
            .metadata("llama.block_count", MetadataValue::Uint32(1))
            .metadata(
                "llama.attention.head_count",
                MetadataValue::Uint32(heads as u32),
            )
            .metadata(
                "llama.attention.head_count_kv",
                MetadataValue::Uint32(heads as u32),
            )
            .metadata(
                "llama.feed_forward_length",
                MetadataValue::Uint32(inter as u32),
            );

        b = b
            .tensor(TensorToWrite::new(
                "token_embd.weight",
                vec![hidden as u64, vocab as u64],
                GgmlType::F32,
                const_bytes(hidden * vocab, 0.01),
            ))
            .tensor(TensorToWrite::new(
                "output_norm.weight",
                vec![hidden as u64],
                GgmlType::F32,
                const_bytes(hidden, 1.0),
            ))
            .tensor(TensorToWrite::new(
                "output.weight",
                vec![hidden as u64, vocab as u64],
                GgmlType::F32,
                const_bytes(hidden * vocab, 0.01),
            ))
            .tensor(TensorToWrite::new(
                "blk.0.attn_norm.weight",
                vec![hidden as u64],
                GgmlType::F32,
                const_bytes(hidden, 1.0),
            ))
            .tensor(TensorToWrite::new(
                "blk.0.attn_q.weight",
                vec![hidden as u64, (heads * head_dim) as u64],
                GgmlType::F32,
                const_bytes(hidden * heads * head_dim, 0.02),
            ))
            .tensor(TensorToWrite::new(
                "blk.0.attn_k.weight",
                vec![hidden as u64, (heads * head_dim) as u64],
                GgmlType::F32,
                const_bytes(hidden * heads * head_dim, 0.02),
            ))
            .tensor(TensorToWrite::new(
                "blk.0.attn_v.weight",
                vec![hidden as u64, (heads * head_dim) as u64],
                GgmlType::F32,
                const_bytes(hidden * heads * head_dim, 0.02),
            ))
            .tensor(TensorToWrite::new(
                "blk.0.attn_output.weight",
                vec![(heads * head_dim) as u64, hidden as u64],
                GgmlType::F32,
                const_bytes(hidden * heads * head_dim, 0.02),
            ))
            .tensor(TensorToWrite::new(
                "blk.0.ffn_norm.weight",
                vec![hidden as u64],
                GgmlType::F32,
                const_bytes(hidden, 1.0),
            ))
            .tensor(TensorToWrite::new(
                "blk.0.ffn_gate.weight",
                vec![hidden as u64, inter as u64],
                GgmlType::F32,
                const_bytes(hidden * inter, 0.03),
            ))
            .tensor(TensorToWrite::new(
                "blk.0.ffn_up.weight",
                vec![hidden as u64, inter as u64],
                GgmlType::F32,
                const_bytes(hidden * inter, 0.03),
            ))
            .tensor(TensorToWrite::new(
                "blk.0.ffn_down.weight",
                vec![inter as u64, hidden as u64],
                GgmlType::F32,
                const_bytes(hidden * inter, 0.03),
            ));

        b.write_to_file(&path).unwrap();
        (dir, path)
    }

    /// Streaming is opt-in per format/model shape: enabling it via
    /// `set_streaming` on a dense (non-MoE) model must be inert. There are
    /// no fused expert tensors to register, so `load_moe_layer` is never
    /// entered (`config.is_moe()` is false when `expert_count` is absent),
    /// and `build_model` must succeed exactly as it would without streaming.
    #[test]
    fn test_streaming_enabled_is_inert_for_dense_model() {
        let (dir, path) = write_tiny_dense_gguf();
        let _keep = dir;

        let mut loader = ModelLoader::load(&path).unwrap();
        assert_eq!(
            loader.config().num_experts,
            0,
            "fixture must be dense (no expert_count metadata)"
        );

        loader.set_streaming(StreamingConfig {
            enabled: true,
            cache: crate::model::streaming::CacheMode::ViewOnly,
            ..Default::default()
        });
        let store = loader
            .expert_store
            .clone()
            .expect("set_streaming(enabled) always constructs a store");

        let model = loader.build_model();
        assert!(
            model.is_ok(),
            "dense model build must succeed with streaming enabled: {:?}",
            model.err()
        );

        // No MoE layer was ever loaded, so nothing was registered with the
        // store and no fetch ever happened — stats stay entirely at zero.
        let stats = store.stats();
        assert_eq!(stats.hits, 0);
        assert_eq!(stats.misses, 0);
        assert_eq!(stats.bytes_read, 0);
        assert_eq!(stats.evictions, 0);
        assert_eq!(stats.resident_bytes, 0);
    }

    /// A1: GGUF non-MLA MoE path must read `{arch}.expert_weights_norm` the
    /// same way the MLA branch already does (loader.rs:359-362), rather than
    /// hardcoding `moe_renormalize_topk: true`. When the key is present and
    /// false, config must come out false.
    #[test]
    fn test_gguf_expert_weights_norm_false_disables_renormalize() {
        use crate::gguf::GgufBuilder;

        let mut b = GgufBuilder::new()
            .version(3)
            .architecture("qwen2moe")
            .metadata("qwen2moe.vocab_size", MetadataValue::Uint32(8))
            .metadata("qwen2moe.embedding_length", MetadataValue::Uint32(8))
            .metadata("qwen2moe.block_count", MetadataValue::Uint32(1))
            .metadata("qwen2moe.attention.head_count", MetadataValue::Uint32(2))
            .metadata("qwen2moe.attention.head_count_kv", MetadataValue::Uint32(2))
            .metadata("qwen2moe.feed_forward_length", MetadataValue::Uint32(16))
            .metadata("qwen2moe.expert_count", MetadataValue::Uint32(4))
            .metadata("qwen2moe.expert_used_count", MetadataValue::Uint32(2))
            .metadata("qwen2moe.expert_weights_norm", MetadataValue::Bool(false));
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("qwen2moe.gguf");
        b = b.tensor(crate::gguf::TensorToWrite::new(
            "token_embd.weight",
            vec![8, 8],
            crate::gguf::GgmlType::F32,
            vec![0u8; 8 * 8 * 4],
        ));
        b.write_to_file(&path).unwrap();

        let gguf = GgufFile::open(&path).unwrap();
        let config = ModelLoader::parse_config(&gguf, &Architecture::Qwen2Moe).unwrap();
        assert!(!config.moe_renormalize_topk);
    }

    /// A1: absent `expert_weights_norm` must default per-family, matching
    /// the HF-side rule (hf_config.rs) rather than a single hardcoded
    /// default for every non-MLA MoE architecture. HF's `Qwen2MoeConfig`
    /// class defaults `norm_topk_prob` to `False`.
    #[test]
    fn test_gguf_qwen2moe_expert_weights_norm_absent_defaults_false() {
        use crate::gguf::GgufBuilder;

        let mut b = GgufBuilder::new()
            .version(3)
            .architecture("qwen2moe")
            .metadata("qwen2moe.vocab_size", MetadataValue::Uint32(8))
            .metadata("qwen2moe.embedding_length", MetadataValue::Uint32(8))
            .metadata("qwen2moe.block_count", MetadataValue::Uint32(1))
            .metadata("qwen2moe.attention.head_count", MetadataValue::Uint32(2))
            .metadata("qwen2moe.attention.head_count_kv", MetadataValue::Uint32(2))
            .metadata("qwen2moe.feed_forward_length", MetadataValue::Uint32(16))
            .metadata("qwen2moe.expert_count", MetadataValue::Uint32(4))
            .metadata("qwen2moe.expert_used_count", MetadataValue::Uint32(2));
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("qwen2moe.gguf");
        b = b.tensor(crate::gguf::TensorToWrite::new(
            "token_embd.weight",
            vec![8, 8],
            crate::gguf::GgmlType::F32,
            vec![0u8; 8 * 8 * 4],
        ));
        b.write_to_file(&path).unwrap();

        let gguf = GgufFile::open(&path).unwrap();
        let config = ModelLoader::parse_config(&gguf, &Architecture::Qwen2Moe).unwrap();
        assert!(!config.moe_renormalize_topk);
    }

    /// A1: HF's `Qwen3MoeConfig` class (and every other non-MLA MoE
    /// architecture) defaults `norm_topk_prob` to `True` when absent.
    #[test]
    fn test_gguf_qwen3moe_expert_weights_norm_absent_defaults_true() {
        use crate::gguf::GgufBuilder;

        let mut b = GgufBuilder::new()
            .version(3)
            .architecture("qwen3moe")
            .metadata("qwen3moe.vocab_size", MetadataValue::Uint32(8))
            .metadata("qwen3moe.embedding_length", MetadataValue::Uint32(8))
            .metadata("qwen3moe.block_count", MetadataValue::Uint32(1))
            .metadata("qwen3moe.attention.head_count", MetadataValue::Uint32(2))
            .metadata("qwen3moe.attention.head_count_kv", MetadataValue::Uint32(2))
            .metadata("qwen3moe.feed_forward_length", MetadataValue::Uint32(16))
            .metadata("qwen3moe.expert_count", MetadataValue::Uint32(4))
            .metadata("qwen3moe.expert_used_count", MetadataValue::Uint32(2));
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("qwen3moe.gguf");
        b = b.tensor(crate::gguf::TensorToWrite::new(
            "token_embd.weight",
            vec![8, 8],
            crate::gguf::GgmlType::F32,
            vec![0u8; 8 * 8 * 4],
        ));
        b.write_to_file(&path).unwrap();

        let gguf = GgufFile::open(&path).unwrap();
        let config = ModelLoader::parse_config(&gguf, &Architecture::Qwen3Moe).unwrap();
        assert!(config.moe_renormalize_topk);
    }

    /// A1: an explicit `expert_weights_norm` key always wins over the
    /// per-family default, in both directions.
    #[test]
    fn test_gguf_expert_weights_norm_explicit_key_wins_both_ways() {
        use crate::gguf::GgufBuilder;

        let build = |arch_name: &str, value: bool| {
            let mut b = GgufBuilder::new()
                .version(3)
                .architecture(arch_name)
                .metadata(format!("{arch_name}.vocab_size"), MetadataValue::Uint32(8))
                .metadata(
                    format!("{arch_name}.embedding_length"),
                    MetadataValue::Uint32(8),
                )
                .metadata(format!("{arch_name}.block_count"), MetadataValue::Uint32(1))
                .metadata(
                    format!("{arch_name}.attention.head_count"),
                    MetadataValue::Uint32(2),
                )
                .metadata(
                    format!("{arch_name}.attention.head_count_kv"),
                    MetadataValue::Uint32(2),
                )
                .metadata(
                    format!("{arch_name}.feed_forward_length"),
                    MetadataValue::Uint32(16),
                )
                .metadata(
                    format!("{arch_name}.expert_count"),
                    MetadataValue::Uint32(4),
                )
                .metadata(
                    format!("{arch_name}.expert_used_count"),
                    MetadataValue::Uint32(2),
                )
                .metadata(
                    format!("{arch_name}.expert_weights_norm"),
                    MetadataValue::Bool(value),
                );
            let dir = tempfile::TempDir::new().unwrap();
            let path = dir.path().join(format!("{arch_name}.gguf"));
            b = b.tensor(crate::gguf::TensorToWrite::new(
                "token_embd.weight",
                vec![8, 8],
                crate::gguf::GgmlType::F32,
                vec![0u8; 8 * 8 * 4],
            ));
            b.write_to_file(&path).unwrap();
            (dir, path)
        };

        // Qwen2-MoE (default false) with explicit true.
        let (_dir1, path) = build("qwen2moe", true);
        let gguf = GgufFile::open(&path).unwrap();
        let config = ModelLoader::parse_config(&gguf, &Architecture::Qwen2Moe).unwrap();
        assert!(config.moe_renormalize_topk);

        // Qwen3-MoE (default true) with explicit false.
        let (_dir2, path) = build("qwen3moe", false);
        let gguf = GgufFile::open(&path).unwrap();
        let config = ModelLoader::parse_config(&gguf, &Architecture::Qwen3Moe).unwrap();
        assert!(!config.moe_renormalize_topk);
    }

    /// A crafted GGUF with an absurdly large `glm-dsa.attention.indexer.key_length`
    /// (`index_head_dim`) must hard-error before it sizes the per-layer
    /// `[max_seq_len, index_head_dim]` DSA indexer buffer, rather than
    /// requesting a huge allocation (CWE-789) whose sizing multiplication
    /// could itself wrap (CWE-190).
    #[test]
    fn test_gguf_glm52_dsa_index_head_dim_bound_errors() {
        use crate::gguf::GgufBuilder;

        let mut b = GgufBuilder::new()
            .version(3)
            .architecture("glm-dsa")
            .metadata("glm-dsa.vocab_size", MetadataValue::Uint32(8))
            .metadata("glm-dsa.embedding_length", MetadataValue::Uint32(8))
            .metadata("glm-dsa.block_count", MetadataValue::Uint32(1))
            .metadata("glm-dsa.attention.head_count", MetadataValue::Uint32(2))
            .metadata("glm-dsa.attention.head_count_kv", MetadataValue::Uint32(2))
            .metadata("glm-dsa.feed_forward_length", MetadataValue::Uint32(16))
            .metadata(
                "glm-dsa.attention.indexer.head_count",
                MetadataValue::Uint32(32),
            )
            .metadata(
                "glm-dsa.attention.indexer.key_length",
                MetadataValue::Uint32(100_000_000),
            );
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("glm-dsa.gguf");
        b = b.tensor(crate::gguf::TensorToWrite::new(
            "token_embd.weight",
            vec![8, 8],
            crate::gguf::GgmlType::F32,
            vec![0u8; 8 * 8 * 4],
        ));
        b.write_to_file(&path).unwrap();

        let gguf = GgufFile::open(&path).unwrap();
        let err = ModelLoader::parse_config(&gguf, &Architecture::GlmMoeDsa).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("index_head_dim") && msg.contains("exceeds supported maximum"),
            "error must name index_head_dim and its ceiling, got: {msg}"
        );
    }

    /// Same bound, but for `glm-dsa.attention.indexer.head_count`
    /// (`index_n_heads`) instead of `key_length`.
    #[test]
    fn test_gguf_glm52_dsa_index_n_heads_bound_errors() {
        use crate::gguf::GgufBuilder;

        let mut b = GgufBuilder::new()
            .version(3)
            .architecture("glm-dsa")
            .metadata("glm-dsa.vocab_size", MetadataValue::Uint32(8))
            .metadata("glm-dsa.embedding_length", MetadataValue::Uint32(8))
            .metadata("glm-dsa.block_count", MetadataValue::Uint32(1))
            .metadata("glm-dsa.attention.head_count", MetadataValue::Uint32(2))
            .metadata("glm-dsa.attention.head_count_kv", MetadataValue::Uint32(2))
            .metadata("glm-dsa.feed_forward_length", MetadataValue::Uint32(16))
            .metadata(
                "glm-dsa.attention.indexer.head_count",
                MetadataValue::Uint32(100_000_000),
            )
            .metadata(
                "glm-dsa.attention.indexer.key_length",
                MetadataValue::Uint32(128),
            );
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("glm-dsa.gguf");
        b = b.tensor(crate::gguf::TensorToWrite::new(
            "token_embd.weight",
            vec![8, 8],
            crate::gguf::GgmlType::F32,
            vec![0u8; 8 * 8 * 4],
        ));
        b.write_to_file(&path).unwrap();

        let gguf = GgufFile::open(&path).unwrap();
        let err = ModelLoader::parse_config(&gguf, &Architecture::GlmMoeDsa).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("index_n_heads") && msg.contains("exceeds supported maximum"),
            "error must name index_n_heads and its ceiling, got: {msg}"
        );
    }

    /// DeepSeek-V4 GGUF metadata parses: `expert_gating_func = 4` selects
    /// sqrtsoftplus + noaux_tc, the MLA dims decompose into q_lora_rank /
    /// nope / rope / v_head_dim, and the MoE counts land. Key names and
    /// representative values pinned from the real
    /// `unsloth/DeepSeek-V4-Flash-0731-GGUF` UD-Q4_K_XL checkpoint
    /// (`general.architecture = "deepseek4"`); structural sizes are scaled
    /// down because `parse_config` reads metadata, not tensors.
    #[test]
    fn test_gguf_deepseek_v4_metadata_parses() {
        use crate::gguf::{GgmlType, GgufBuilder, TensorToWrite};

        let mut b = GgufBuilder::new()
            .version(3)
            .architecture("deepseek4")
            .metadata("deepseek4.vocab_size", MetadataValue::Uint32(64))
            .metadata("deepseek4.embedding_length", MetadataValue::Uint32(64))
            .metadata("deepseek4.block_count", MetadataValue::Uint32(2))
            .metadata("deepseek4.context_length", MetadataValue::Uint32(4096))
            .metadata(
                "deepseek4.attention.layer_norm_rms_epsilon",
                MetadataValue::Float32(1e-6),
            )
            .metadata("deepseek4.attention.head_count", MetadataValue::Uint32(4))
            .metadata(
                "deepseek4.attention.head_count_kv",
                MetadataValue::Uint32(1),
            )
            .metadata("deepseek4.attention.key_length", MetadataValue::Uint32(512))
            .metadata(
                "deepseek4.attention.value_length",
                MetadataValue::Uint32(512),
            )
            .metadata(
                "deepseek4.attention.q_lora_rank",
                MetadataValue::Uint32(1024),
            )
            .metadata(
                "deepseek4.attention.sliding_window",
                MetadataValue::Uint32(128),
            )
            .metadata("deepseek4.rope.dimension_count", MetadataValue::Uint32(64))
            .metadata(
                "deepseek4.rope.scaling.type",
                MetadataValue::String("yarn".to_string()),
            )
            .metadata(
                "deepseek4.rope.scaling.factor",
                MetadataValue::Float32(16.0),
            )
            .metadata(
                "deepseek4.rope.scaling.original_context_length",
                MetadataValue::Uint32(65536),
            )
            .metadata("deepseek4.expert_count", MetadataValue::Uint32(8))
            .metadata("deepseek4.expert_used_count", MetadataValue::Uint32(2))
            .metadata("deepseek4.expert_gating_func", MetadataValue::Uint32(4))
            .metadata(
                "deepseek4.expert_feed_forward_length",
                MetadataValue::Uint32(16),
            )
            .metadata("deepseek4.expert_shared_count", MetadataValue::Uint32(1))
            .metadata(
                "deepseek4.expert_weights_scale",
                MetadataValue::Float32(1.5),
            )
            .metadata("deepseek4.expert_weights_norm", MetadataValue::Bool(true))
            .metadata(
                "deepseek4.swiglu_clamp_exp",
                MetadataValue::Array(crate::gguf::MetadataArray {
                    values: vec![MetadataValue::Float32(10.0), MetadataValue::Float32(10.0)],
                }),
            )
            .metadata(
                "deepseek4.swiglu_clamp_shexp",
                MetadataValue::Array(crate::gguf::MetadataArray {
                    values: vec![MetadataValue::Float32(10.0), MetadataValue::Float32(10.0)],
                }),
            )
            .metadata(
                "deepseek4.attention.compress_ratios",
                MetadataValue::Array(crate::gguf::MetadataArray {
                    values: vec![MetadataValue::Uint32(0), MetadataValue::Uint32(4)],
                }),
            )
            .metadata(
                "deepseek4.attention.indexer.head_count",
                MetadataValue::Uint32(64),
            )
            .metadata(
                "deepseek4.attention.indexer.key_length",
                MetadataValue::Uint32(128),
            )
            .metadata(
                "deepseek4.attention.indexer.top_k",
                MetadataValue::Uint32(512),
            )
            .metadata(
                "deepseek4.attention.compress_rope_freq_base",
                MetadataValue::Float32(160000.0),
            )
            .metadata(
                "deepseek4.attention.output_group_count",
                MetadataValue::Uint32(8),
            )
            .metadata(
                "deepseek4.attention.output_lora_rank",
                MetadataValue::Uint32(1024),
            )
            .metadata("deepseek4.hyper_connection.count", MetadataValue::Uint32(4))
            .metadata(
                "deepseek4.hyper_connection.sinkhorn_iterations",
                MetadataValue::Uint32(20),
            )
            // The real checkpoint stores epsilon as a string; the lossy
            // reader must accept it.
            .metadata(
                "deepseek4.hyper_connection.epsilon",
                MetadataValue::String("9.999999974752427e-07".to_string()),
            );
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("deepseek4.gguf");
        b = b.tensor(TensorToWrite::new(
            "token_embd.weight",
            vec![64, 64],
            GgmlType::F32,
            vec![0u8; 64 * 64 * 4],
        ));
        b.write_to_file(&path).unwrap();

        let gguf = GgufFile::open(&path).unwrap();
        assert_eq!(
            Architecture::from_gguf_str(gguf.data.get_string("general.architecture").unwrap()),
            Architecture::DeepSeekV4
        );
        let config = ModelLoader::parse_config(&gguf, &Architecture::DeepSeekV4).unwrap();

        assert_eq!(config.num_experts, 8);
        assert_eq!(config.num_experts_per_token, 2);
        assert_eq!(config.expert_intermediate_size, 16);
        assert_eq!(config.deepseek_moe.scoring_func, ScoringFunc::SqrtSoftplus);
        assert_eq!(config.deepseek_moe.topk_method, TopkMethod::NoauxTc);
        assert!(config.deepseek_moe.norm_topk_prob);
        assert_eq!(config.deepseek_moe.routed_scaling_factor, 1.5);
        assert_eq!(config.deepseek_moe.n_shared_experts, 1);
        assert_eq!(config.mla.q_lora_rank, Some(1024));
        // qk_nope = key_length - rope dims.
        assert_eq!(config.mla.qk_nope_head_dim, 512 - 64);
        assert_eq!(config.mla.qk_rope_head_dim, 64);
        assert_eq!(config.mla.v_head_dim, 512);
        // Clamped SwiGLU limits ride per-layer; absent layers read 0.0.
        assert_eq!(config.swiglu_clamp.limit_for(0, ExpertFamily::Routed), 10.0);
        assert_eq!(config.swiglu_clamp.limit_for(1, ExpertFamily::Shared), 10.0);
        assert_eq!(config.swiglu_clamp.limit_for(7, ExpertFamily::Routed), 0.0);
        // Hybrid-attention schedule parses with the indexer geometry.
        let v4 = config.v4_attn.expect("deepseek4 must parse v4_attn");
        assert_eq!(v4.compress_ratios, vec![0, 4]);
        assert_eq!(v4.index_n_heads, 64);
        assert_eq!(v4.index_head_dim, 128);
        assert_eq!(v4.index_top_k, 512);
        assert_eq!(v4.compress_rope_base, 160000.0);
        assert_eq!(v4.o_groups, 8);
        assert_eq!(v4.o_lora_rank, 1024);
        // Hyper-connection parameters parse (epsilon arrives as a
        // string in the real checkpoint).
        let mhc = config.mhc.expect("deepseek4 must parse mhc");
        assert_eq!(mhc.mult, 4);
        assert_eq!(mhc.sinkhorn_iters, 20);
        assert!((mhc.eps - 1e-6).abs() < 1e-12);
    }

    /// Minimal `deepseek4` GGUF builder shared by the V4 / V4.1
    /// discriminator fixtures: only the keys `detect_v41` (plus the
    /// structural sizes a later `parse_config` needs) are present.
    /// Returns the temp dir alongside the opened file because `GgufFile`
    /// is mmap-backed — the dir must outlive the mapping.
    fn write_tiny_deepseek4_gguf(
        file_name: &str,
        block_count: u32,
        compress_ratios: Vec<u32>,
    ) -> (tempfile::TempDir, GgufFile) {
        write_tiny_deepseek4_gguf_raw(
            file_name,
            block_count,
            MetadataValue::Array(crate::gguf::MetadataArray {
                values: compress_ratios
                    .iter()
                    .map(|&r| MetadataValue::Uint32(r))
                    .collect(),
            }),
        )
    }

    /// Same builder but with a caller-supplied `compress_ratios` value, so
    /// hostile-typed schedules (negative Int32, overflowing Uint64,
    /// Float32/String elements, scalars) can be pinned without
    /// duplicating every other key.
    fn write_tiny_deepseek4_gguf_raw(
        file_name: &str,
        block_count: u32,
        ratios: MetadataValue,
    ) -> (tempfile::TempDir, GgufFile) {
        use crate::gguf::{GgmlType, GgufBuilder, TensorToWrite};
        // V4.1 sharing/candidate/indexer/rope/grouped-O/engram/dspark keys.
        // Present on both fixtures (the V4 schedule never reads them, and
        // `detect_v41` only looks at the ratios), so the truncation helper
        // below rebuilds "same builder, same keys otherwise" for free.
        let u32s = |vals: &[u32]| {
            MetadataValue::Array(crate::gguf::MetadataArray {
                values: vals.iter().map(|&v| MetadataValue::Uint32(v)).collect(),
            })
        };
        let b = GgufBuilder::new()
            .version(3)
            .architecture("deepseek4")
            .metadata("deepseek4.vocab_size", MetadataValue::Uint32(64))
            .metadata("deepseek4.embedding_length", MetadataValue::Uint32(64))
            .metadata("deepseek4.block_count", MetadataValue::Uint32(block_count))
            .metadata("deepseek4.context_length", MetadataValue::Uint32(4096))
            .metadata("deepseek4.attention.compress_ratios", ratios)
            .metadata("deepseek4.attention.kv_source_layer_ids", u32s(&[2]))
            .metadata("deepseek4.attention.index_source_layer_ids", u32s(&[4]))
            .metadata(
                "deepseek4.attention.candidate_source_layer_id",
                MetadataValue::Uint32(3),
            )
            .metadata(
                "deepseek4.attention.candidate_topk_blocks",
                MetadataValue::Uint32(2048),
            )
            .metadata(
                "deepseek4.attention.candidate_block_size",
                MetadataValue::Uint32(64),
            )
            .metadata(
                "deepseek4.attention.indexer.head_count",
                MetadataValue::Uint32(32),
            )
            .metadata(
                "deepseek4.attention.indexer.key_length",
                MetadataValue::Uint32(128),
            )
            .metadata(
                "deepseek4.attention.indexer.top_k",
                MetadataValue::Uint32(512),
            )
            .metadata(
                "deepseek4.attention.compress_rope_freq_base",
                MetadataValue::Float32(160000.0),
            )
            .metadata(
                "deepseek4.attention.output_group_count",
                MetadataValue::Uint32(8),
            )
            .metadata(
                "deepseek4.attention.output_lora_rank",
                MetadataValue::Uint32(1024),
            )
            .metadata("deepseek4.attention.engram_layer_ids", u32s(&[1]))
            .metadata("deepseek4.attention.dspark_target_layer_ids", u32s(&[4, 5]))
            .tensor(TensorToWrite::new(
                "token_embd.weight",
                vec![64, 64],
                GgmlType::F32,
                vec![0u8; 64 * 64 * 4],
            ));
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join(file_name);
        b.write_to_file(&path).unwrap();
        let gguf = GgufFile::open(&path).unwrap();
        (dir, gguf)
    }

    /// V4.1 schedule: any `1` (Reuse-group) or `2` (compressing layer)
    /// promotes `deepseek4` to `DeepSeekV41`.
    fn tiny_v41_gguf() -> (tempfile::TempDir, GgufFile) {
        write_tiny_deepseek4_gguf("deepseek41.gguf", 6, vec![0, 0, 2, 2, 1, 1])
    }

    /// V4 schedule: ratios stay inside `{0,4,128}`, so no promotion.
    fn tiny_v4_gguf() -> (tempfile::TempDir, GgufFile) {
        write_tiny_deepseek4_gguf("deepseek4.gguf", 2, vec![0, 4])
    }

    #[test]
    fn detect_v41_promotes_schedules_with_1_or_2() {
        let (_v41_dir, v41) = tiny_v41_gguf(); // arch "deepseek4", ratios [0,0,2,2,1,1]
        assert!(detect_v41(&v41.data, "deepseek4"));
        let (_v4_dir, v4) = tiny_v4_gguf(); // ratios subset of {0,4,128}
        assert!(!detect_v41(&v4.data, "deepseek4"));
        assert!(!detect_v41(&v41.data, "llama"));
    }

    /// Packer reality (verified on the SHA256-clean apetersson MixedQ2):
    /// a single-element `[0]` placeholder schedule plus `v41.*`
    /// informational keys must still promote — the schedule alone
    /// cannot identify these files.
    #[test]
    fn detect_v41_promotes_on_pack_keys_despite_placeholder_schedule() {
        use crate::gguf::{GgmlType, GgufBuilder, TensorToWrite};
        let ratios = MetadataValue::Array(crate::gguf::MetadataArray {
            values: vec![MetadataValue::Uint32(0)],
        });
        let mut b = GgufBuilder::new()
            .version(3)
            .architecture("deepseek4")
            .metadata("deepseek4.block_count", MetadataValue::Uint32(40))
            .metadata("deepseek4.attention.compress_ratios", ratios)
            .metadata(
                "v41.source_repo",
                MetadataValue::String("deepseek-ai/DeepSeek-V4.1-Flash".into()),
            );
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("v41pack.gguf");
        b = b.tensor(TensorToWrite::new(
            "token_embd.weight",
            vec![8, 8],
            GgmlType::F32,
            vec![0u8; 8 * 8 * 4],
        ));
        b.write_to_file(&path).unwrap();
        let gguf = GgufFile::open(&path).unwrap();
        assert!(detect_v41(&gguf.data, "deepseek4"));
        // Same file without the pack keys stays V4.
        let mut b2 = GgufBuilder::new()
            .version(3)
            .architecture("deepseek4")
            .metadata("deepseek4.block_count", MetadataValue::Uint32(40))
            .metadata(
                "deepseek4.attention.compress_ratios",
                MetadataValue::Array(crate::gguf::MetadataArray {
                    values: vec![MetadataValue::Uint32(0)],
                }),
            );
        let dir2 = tempfile::TempDir::new().unwrap();
        let path2 = dir2.path().join("v4dense.gguf");
        b2 = b2.tensor(TensorToWrite::new(
            "token_embd.weight",
            vec![8, 8],
            GgmlType::F32,
            vec![0u8; 8 * 8 * 4],
        ));
        b2.write_to_file(&path2).unwrap();
        let gguf2 = GgufFile::open(&path2).unwrap();
        assert!(!detect_v41(&gguf2.data, "deepseek4"));
    }

    /// Test-only helper: rebuilds the V41 fixture with `compress_ratios`
    /// cut to `n` entries (same builder, same keys otherwise).
    fn tiny_v41_gguf_truncated(n: usize) -> (tempfile::TempDir, GgufFile) {
        let full = [0, 0, 2, 2, 1, 1];
        write_tiny_deepseek4_gguf("deepseek41-short.gguf", 6, full[..n].to_vec())
    }

    #[test]
    fn parse_v41_attn_accepts_012_schedule_and_sharing_ids() {
        let (_dir, g) = tiny_v41_gguf(); // extended fixture carries kv_source/index_source/candidate/engram/dspark keys
        let cfg = parse_v41_attn(&g.data, "deepseek4", &Architecture::DeepSeekV41, 6)
            .unwrap()
            .unwrap();
        assert_eq!(cfg.compress_ratios, vec![0, 0, 2, 2, 1, 1]);
        assert_eq!(cfg.kv_source, vec![2]);
        assert_eq!(cfg.candidate_topk_blocks, 2048);
    }

    /// Bare V41 GGUF: core keys plus a schedule and the compress rope
    /// base, but NONE of the sidecar-covered aux keys
    /// (kv/index/candidate/engram/dspark/indexer-dims/grouped-O). Returns
    /// the file path; the caller keeps `dir` alive (mmap-backed) and
    /// drops a synthetic `config.json` next to it.
    fn write_v41_bare_gguf(
        dir: &tempfile::TempDir,
        file_name: &str,
        ratios: Vec<u32>,
    ) -> std::path::PathBuf {
        write_v41_bare_gguf_arch(dir, file_name, ratios, "deepseek4")
    }

    /// Same bare fixture under a caller-chosen arch string and key
    /// namespace, so the `deepseek41` spelling can be exercised without
    /// duplicating every key.
    fn write_v41_bare_gguf_arch(
        dir: &tempfile::TempDir,
        file_name: &str,
        ratios: Vec<u32>,
        arch: &str,
    ) -> std::path::PathBuf {
        use crate::gguf::{GgmlType, GgufBuilder, TensorToWrite};
        let b = GgufBuilder::new()
            .version(3)
            .architecture(arch)
            .metadata(format!("{arch}.vocab_size"), MetadataValue::Uint32(64))
            .metadata(
                format!("{arch}.embedding_length"),
                MetadataValue::Uint32(64),
            )
            .metadata(format!("{arch}.block_count"), MetadataValue::Uint32(6))
            .metadata(
                format!("{arch}.context_length"),
                MetadataValue::Uint32(4096),
            )
            .metadata(
                format!("{arch}.attention.head_count"),
                MetadataValue::Uint32(4),
            )
            // The staged V41 file carries the expert width here (no
            // `expert_*` variant); the bare fixture mirrors it so these
            // tests exercise their attn-fallback paths instead of the
            // expert-FFN fallback (pinned separately below).
            .metadata(
                format!("{arch}.feed_forward_length"),
                MetadataValue::Uint32(2304),
            )
            .metadata(
                format!("{arch}.attention.compress_ratios"),
                MetadataValue::Array(crate::gguf::MetadataArray {
                    values: ratios.iter().map(|&r| MetadataValue::Uint32(r)).collect(),
                }),
            )
            .metadata(
                format!("{arch}.attention.compress_rope_freq_base"),
                MetadataValue::Float32(160000.0),
            )
            .tensor(TensorToWrite::new(
                "token_embd.weight",
                vec![64, 64],
                GgmlType::F32,
                vec![0u8; 64 * 64 * 4],
            ));
        let path = dir.path().join(file_name);
        b.write_to_file(&path).unwrap();
        path
    }

    /// Synthetic sibling `config.json`, nested under `text_config` like
    /// the real sidecar, so the test exercises the shared `text_config`
    /// flattening. `schedule` is interpolated verbatim (a JSON array).
    fn write_v41_sidecar(dir: &tempfile::TempDir, schedule: &str) -> std::path::PathBuf {
        let json = format!(
            r#"{{
            "model_type": "deepseek_v41",
            "text_config": {{
                "compress_ratios": {schedule},
                "kv_source_layer_ids": [2],
                "index_source_layer_ids": [4],
                "candidate_source_layer_id": 3,
                "candidate_topk_blocks": 2048,
                "candidate_block_size": 64,
                "index_n_heads": 32,
                "index_head_dim": 128,
                "index_topk": 512,
                "compress_rope_theta": 160000.0,
                "o_groups": 8,
                "o_lora_rank": 1024,
                "engram_layer_ids": [1],
                "dspark_target_layer_ids": [4, 5]
            }}
        }}"#
        );
        let path = dir.path().join("config.json");
        std::fs::write(&path, json).unwrap();
        path
    }

    /// (a) V41 aux keys absent from the GGUF + synthetic sidecar on disk
    /// → `ModelLoader::load` succeeds with sidecar values, while
    /// GGUF-present keys (schedule, compress rope base) win.
    #[test]
    fn v41_sidecar_fallback_fills_absent_gguf_keys() {
        let dir = tempfile::TempDir::new().unwrap();
        let gguf_path = write_v41_bare_gguf(&dir, "model.gguf", vec![0, 0, 2, 2, 1, 1]);
        write_v41_sidecar(&dir, "[0, 0, 2, 2, 1, 1]");
        let loader = ModelLoader::load(&gguf_path).unwrap();
        assert_eq!(loader.architecture(), Architecture::DeepSeekV41);
        let attn = loader
            .config()
            .v41_attn
            .clone()
            .expect("V41 config must parse");
        // GGUF-present keys win over the sidecar.
        assert_eq!(attn.compress_ratios, vec![0, 0, 2, 2, 1, 1]);
        assert_eq!(attn.compress_rope_base, 160000.0);
        // Absent keys come from the sidecar.
        assert_eq!(attn.kv_source, vec![2]);
        assert_eq!(attn.index_source, vec![4]);
        assert_eq!(attn.candidate_source, 3);
        assert_eq!(attn.candidate_topk_blocks, 2048);
        assert_eq!(attn.candidate_block_size, 64);
        assert_eq!(attn.index_n_heads, 32);
        assert_eq!(attn.index_head_dim, 128);
        assert_eq!(attn.index_top_k, 512);
        assert_eq!(attn.o_groups, 8);
        assert_eq!(attn.o_lora_rank, 1024);
        assert_eq!(attn.engram_layer_ids, vec![1]);
        assert_eq!(attn.dspark_target_layers, vec![4, 5]);
    }

    /// (b) Sidecar absent too → the existing `MissingMetadata` error
    /// (first missing key in read order: `kv_source_layer_ids`).
    #[test]
    fn v41_sidecar_absent_keeps_missing_metadata() {
        let dir = tempfile::TempDir::new().unwrap();
        let gguf_path = write_v41_bare_gguf(&dir, "model.gguf", vec![0, 0, 2, 2, 1, 1]);
        match ModelLoader::load(&gguf_path).err() {
            Some(ModelError::MissingMetadata(key)) => {
                assert!(key.ends_with("kv_source_layer_ids"), "got key: {key}");
            }
            other => panic!("expected MissingMetadata, got: {other:?}"),
        }
    }

    /// (c) GGUF schedule present but shorter than `num_layers` (the
    /// placeholder case) + sidecar full schedule → sidecar wins. The
    /// single-`[2]` GGUF schedule still promotes to V41 (it contains a
    /// compressing layer), so this runs end-to-end through `load`.
    #[test]
    fn v41_short_gguf_schedule_prefers_sidecar() {
        let dir = tempfile::TempDir::new().unwrap();
        let gguf_path = write_v41_bare_gguf(&dir, "model.gguf", vec![2]);
        write_v41_sidecar(&dir, "[0, 0, 2, 2, 1, 1]");
        let loader = ModelLoader::load(&gguf_path).unwrap();
        assert_eq!(loader.architecture(), Architecture::DeepSeekV41);
        let attn = loader
            .config()
            .v41_attn
            .clone()
            .expect("V41 config must parse");
        assert_eq!(attn.compress_ratios, vec![0, 0, 2, 2, 1, 1]);
        assert_eq!(attn.kv_source, vec![2]);
    }

    /// (d) GGUF valid full schedule + sidecar present with a different
    /// full schedule → GGUF wins, while still-absent keys come from the
    /// sidecar (mixed precedence in one load).
    #[test]
    fn v41_full_gguf_schedule_beats_sidecar() {
        let dir = tempfile::TempDir::new().unwrap();
        let gguf_path = write_v41_bare_gguf(&dir, "model.gguf", vec![0, 0, 2, 2, 1, 1]);
        write_v41_sidecar(&dir, "[1, 1, 1, 1, 1, 1]");
        let loader = ModelLoader::load(&gguf_path).unwrap();
        let attn = loader
            .config()
            .v41_attn
            .clone()
            .expect("V41 config must parse");
        assert_eq!(attn.compress_ratios, vec![0, 0, 2, 2, 1, 1]);
        assert_eq!(attn.kv_source, vec![2]);
    }

    /// The `deepseek41` spelling with a `deepseek41.*` namespace: the loader
    /// must mirror the keys onto `deepseek4.*`, promote to
    /// `DeepSeekV41`, and parse the full config (the sidecar supplies the
    /// aux keys, exactly as for the `deepseek4`-spelled fixture).
    #[test]
    fn v41_deepseek41_arch_and_namespace_load_as_v41() {
        let dir = tempfile::TempDir::new().unwrap();
        let gguf_path =
            write_v41_bare_gguf_arch(&dir, "model.gguf", vec![0, 0, 2, 2, 1, 1], "deepseek41");
        write_v41_sidecar(&dir, "[0, 0, 2, 2, 1, 1]");
        let loader =
            ModelLoader::load(&gguf_path).expect("deepseek41-namespaced V4.1 GGUF must load");
        assert_eq!(loader.architecture(), Architecture::DeepSeekV41);
        let attn = loader
            .config()
            .v41_attn
            .clone()
            .expect("V41 config must parse");
        assert_eq!(attn.compress_ratios, vec![0, 0, 2, 2, 1, 1]);
    }

    /// V41 vocab fallback fixture: full attn geometry lives in the GGUF
    /// (so no sidecar is needed for the CSA2 keys), while the three GGUF
    /// vocab sources are all absent — no `{arch}.vocab_size`, no
    /// `tokenizer.ggml.*` keys — and the embedding tensor uses the bare
    /// `token_embd` name the staged file carries by default
    /// (`embed_name`), so the shared `token_embd.weight` shape probe
    /// misses too. Caller-chosen GGUF vocab (`None` omits the key).
    fn write_v41_vocab_gguf(
        dir: &tempfile::TempDir,
        file_name: &str,
        vocab: Option<u32>,
        embed_name: &str,
    ) -> std::path::PathBuf {
        use crate::gguf::{GgmlType, GgufBuilder, TensorToWrite};
        let u32s = |vals: &[u32]| {
            MetadataValue::Array(crate::gguf::MetadataArray {
                values: vals.iter().map(|&v| MetadataValue::Uint32(v)).collect(),
            })
        };
        let mut b = GgufBuilder::new()
            .version(3)
            .architecture("deepseek4")
            .metadata("deepseek4.embedding_length", MetadataValue::Uint32(64))
            .metadata("deepseek4.block_count", MetadataValue::Uint32(6))
            .metadata("deepseek4.context_length", MetadataValue::Uint32(4096))
            .metadata("deepseek4.attention.head_count", MetadataValue::Uint32(4))
            .metadata("deepseek4.feed_forward_length", MetadataValue::Uint32(2304))
            .metadata("deepseek4.expert_count", MetadataValue::Uint32(4))
            .metadata("deepseek4.expert_used_count", MetadataValue::Uint32(2))
            .metadata(
                "deepseek4.attention.compress_ratios",
                u32s(&[0, 0, 2, 2, 1, 1]),
            )
            .metadata("deepseek4.attention.kv_source_layer_ids", u32s(&[2]))
            .metadata("deepseek4.attention.index_source_layer_ids", u32s(&[4]))
            .metadata(
                "deepseek4.attention.candidate_source_layer_id",
                MetadataValue::Uint32(3),
            )
            .metadata(
                "deepseek4.attention.candidate_topk_blocks",
                MetadataValue::Uint32(2048),
            )
            .metadata(
                "deepseek4.attention.candidate_block_size",
                MetadataValue::Uint32(64),
            )
            .metadata(
                "deepseek4.attention.indexer.head_count",
                MetadataValue::Uint32(32),
            )
            .metadata(
                "deepseek4.attention.indexer.key_length",
                MetadataValue::Uint32(128),
            )
            .metadata(
                "deepseek4.attention.indexer.top_k",
                MetadataValue::Uint32(512),
            )
            .metadata(
                "deepseek4.attention.compress_rope_freq_base",
                MetadataValue::Float32(160000.0),
            )
            .metadata(
                "deepseek4.attention.output_group_count",
                MetadataValue::Uint32(8),
            )
            .metadata(
                "deepseek4.attention.output_lora_rank",
                MetadataValue::Uint32(1024),
            )
            .metadata("deepseek4.attention.engram_layer_ids", u32s(&[1]))
            .metadata("deepseek4.attention.dspark_target_layer_ids", u32s(&[4, 5]))
            .tensor(TensorToWrite::new(
                embed_name,
                vec![64, 64],
                GgmlType::F32,
                vec![0u8; 64 * 64 * 4],
            ));
        if let Some(v) = vocab {
            b = b.metadata("deepseek4.vocab_size", MetadataValue::Uint32(v));
        }
        let path = dir.path().join(file_name);
        b.write_to_file(&path).unwrap();
        path
    }

    /// Minimal sibling `config.json` carrying only a caller-chosen
    /// `vocab_size` (`None` omits the key). No `text_config` wrapper, so
    /// the value parses at the top level like the real sidecar's.
    fn write_v41_vocab_sidecar(dir: &tempfile::TempDir, vocab: Option<u32>) -> std::path::PathBuf {
        let vocab_line = vocab
            .map(|v| format!("\"vocab_size\": {v},"))
            .unwrap_or_default();
        let json = format!(
            r#"{{
            "model_type": "deepseek_v41",
            {vocab_line}
            "hidden_size": 5120
        }}"#
        );
        let path = dir.path().join("config.json");
        std::fs::write(&path, json).unwrap();
        path
    }

    /// (a) All GGUF vocab sources absent + sidecar `vocab_size: 129280`
    /// → the sidecar value wins over the 32000 default.
    #[test]
    fn v41_vocab_size_falls_back_to_sidecar() {
        let dir = tempfile::TempDir::new().unwrap();
        let gguf_path = write_v41_vocab_gguf(&dir, "model.gguf", None, "token_embd");
        write_v41_vocab_sidecar(&dir, Some(129280));
        let loader = ModelLoader::load(&gguf_path).unwrap();
        assert_eq!(loader.architecture(), Architecture::DeepSeekV41);
        assert_eq!(loader.config().vocab_size, 129280);
    }

    /// (b) Same fixture minus the sidecar → the shared 32000 default is
    /// preserved (never a silent 0 or an error).
    #[test]
    fn v41_vocab_size_defaults_without_sidecar() {
        let dir = tempfile::TempDir::new().unwrap();
        let gguf_path = write_v41_vocab_gguf(&dir, "model.gguf", None, "token_embd");
        let loader = ModelLoader::load(&gguf_path).unwrap();
        assert_eq!(loader.architecture(), Architecture::DeepSeekV41);
        assert_eq!(loader.config().vocab_size, 32000);
    }

    /// (c) GGUF `{arch}.vocab_size` present + sidecar present → the GGUF
    /// value wins (sidecar ignored).
    #[test]
    fn v41_vocab_size_gguf_beats_sidecar() {
        let dir = tempfile::TempDir::new().unwrap();
        let gguf_path = write_v41_vocab_gguf(&dir, "model.gguf", Some(64), "token_embd");
        write_v41_vocab_sidecar(&dir, Some(129280));
        let loader = ModelLoader::load(&gguf_path).unwrap();
        assert_eq!(loader.architecture(), Architecture::DeepSeekV41);
        assert_eq!(loader.config().vocab_size, 64);
    }

    /// (d) The `token_embd.weight`-shape probe is a vocab source too: the
    /// embedding tensor here carries the probe's name (`dims [64, 64]` →
    /// vocab 64) with all three metadata keys absent and a sidecar on
    /// disk → the GGUF-derived vocab wins over the sidecar (129280).
    #[test]
    fn v41_vocab_size_probe_beats_sidecar() {
        let dir = tempfile::TempDir::new().unwrap();
        let gguf_path = write_v41_vocab_gguf(&dir, "model.gguf", None, "token_embd.weight");
        write_v41_vocab_sidecar(&dir, Some(129280));
        let loader = ModelLoader::load(&gguf_path).unwrap();
        assert_eq!(loader.architecture(), Architecture::DeepSeekV41);
        assert_eq!(loader.config().vocab_size, 64);
    }

    /// V41 rope fallback fixture: same full-geometry `deepseek4` GGUF as
    /// [`write_v41_vocab_gguf`] (so no sidecar is needed for the CSA2
    /// keys) with a caller-chosen `rope.dimension_count` (`None` omits
    /// the key, reproducing the staged file). The fixture's head_dim is
    /// 16 (`embedding_length` 64 / `head_count` 4), so the shared
    /// fallback is distinguishable from the sidecar (64) and GGUF (32)
    /// values below.
    fn write_v41_rope_gguf(
        dir: &tempfile::TempDir,
        file_name: &str,
        rope_dims: Option<u32>,
    ) -> std::path::PathBuf {
        use crate::gguf::{GgmlType, GgufBuilder, TensorToWrite};
        let u32s = |vals: &[u32]| {
            MetadataValue::Array(crate::gguf::MetadataArray {
                values: vals.iter().map(|&v| MetadataValue::Uint32(v)).collect(),
            })
        };
        let mut b = GgufBuilder::new()
            .version(3)
            .architecture("deepseek4")
            .metadata("deepseek4.vocab_size", MetadataValue::Uint32(64))
            .metadata("deepseek4.embedding_length", MetadataValue::Uint32(64))
            .metadata("deepseek4.block_count", MetadataValue::Uint32(6))
            .metadata("deepseek4.context_length", MetadataValue::Uint32(4096))
            .metadata("deepseek4.attention.head_count", MetadataValue::Uint32(4))
            .metadata("deepseek4.feed_forward_length", MetadataValue::Uint32(2304))
            .metadata("deepseek4.expert_count", MetadataValue::Uint32(4))
            .metadata("deepseek4.expert_used_count", MetadataValue::Uint32(2))
            .metadata(
                "deepseek4.attention.compress_ratios",
                u32s(&[0, 0, 2, 2, 1, 1]),
            )
            .metadata("deepseek4.attention.kv_source_layer_ids", u32s(&[2]))
            .metadata("deepseek4.attention.index_source_layer_ids", u32s(&[4]))
            .metadata(
                "deepseek4.attention.candidate_source_layer_id",
                MetadataValue::Uint32(3),
            )
            .metadata(
                "deepseek4.attention.candidate_topk_blocks",
                MetadataValue::Uint32(2048),
            )
            .metadata(
                "deepseek4.attention.candidate_block_size",
                MetadataValue::Uint32(64),
            )
            .metadata(
                "deepseek4.attention.indexer.head_count",
                MetadataValue::Uint32(32),
            )
            .metadata(
                "deepseek4.attention.indexer.key_length",
                MetadataValue::Uint32(128),
            )
            .metadata(
                "deepseek4.attention.indexer.top_k",
                MetadataValue::Uint32(512),
            )
            .metadata(
                "deepseek4.attention.compress_rope_freq_base",
                MetadataValue::Float32(160000.0),
            )
            .metadata(
                "deepseek4.attention.output_group_count",
                MetadataValue::Uint32(8),
            )
            .metadata(
                "deepseek4.attention.output_lora_rank",
                MetadataValue::Uint32(1024),
            )
            .metadata("deepseek4.attention.engram_layer_ids", u32s(&[1]))
            .metadata("deepseek4.attention.dspark_target_layer_ids", u32s(&[4, 5]))
            .tensor(TensorToWrite::new(
                "token_embd.weight",
                vec![64, 64],
                GgmlType::F32,
                vec![0u8; 64 * 64 * 4],
            ));
        if let Some(v) = rope_dims {
            b = b.metadata("deepseek4.rope.dimension_count", MetadataValue::Uint32(v));
        }
        let path = dir.path().join(file_name);
        b.write_to_file(&path).unwrap();
        path
    }

    /// Minimal sibling `config.json` carrying only a caller-chosen
    /// `qk_rope_head_dim` (`None` omits the key). Top-level, like the
    /// real sidecar's placement of this key.
    fn write_v41_rope_sidecar(dir: &tempfile::TempDir, qk_rope: Option<u32>) -> std::path::PathBuf {
        let rope_line = qk_rope
            .map(|v| format!("\"qk_rope_head_dim\": {v},"))
            .unwrap_or_default();
        let json = format!(
            r#"{{
            "model_type": "deepseek_v41",
            {rope_line}
            "hidden_size": 5120
        }}"#
        );
        let path = dir.path().join("config.json");
        std::fs::write(&path, json).unwrap();
        path
    }

    /// (a) GGUF `rope.dimension_count` absent + sidecar
    /// `qk_rope_head_dim: 64` → the sidecar value wins over the
    /// `head_dim` (16) fallback.
    #[test]
    fn v41_rope_n_dims_falls_back_to_sidecar() {
        let dir = tempfile::TempDir::new().unwrap();
        let gguf_path = write_v41_rope_gguf(&dir, "model.gguf", None);
        write_v41_rope_sidecar(&dir, Some(64));
        let loader = ModelLoader::load(&gguf_path).unwrap();
        assert_eq!(loader.architecture(), Architecture::DeepSeekV41);
        assert_eq!(loader.config().rope_config.n_dims, 64);
    }

    /// (b) Same fixture minus the sidecar → the existing `head_dim`
    /// fallback (16) is preserved.
    #[test]
    fn v41_rope_n_dims_defaults_without_sidecar() {
        let dir = tempfile::TempDir::new().unwrap();
        let gguf_path = write_v41_rope_gguf(&dir, "model.gguf", None);
        let loader = ModelLoader::load(&gguf_path).unwrap();
        assert_eq!(loader.architecture(), Architecture::DeepSeekV41);
        assert_eq!(loader.config().rope_config.n_dims, 16);
    }

    /// (c) GGUF `rope.dimension_count` (= 32) present + sidecar present
    /// → the GGUF value wins (sidecar ignored).
    #[test]
    fn v41_rope_n_dims_gguf_beats_sidecar() {
        let dir = tempfile::TempDir::new().unwrap();
        let gguf_path = write_v41_rope_gguf(&dir, "model.gguf", Some(32));
        write_v41_rope_sidecar(&dir, Some(64));
        let loader = ModelLoader::load(&gguf_path).unwrap();
        assert_eq!(loader.architecture(), Architecture::DeepSeekV41);
        assert_eq!(loader.config().rope_config.n_dims, 32);
    }

    /// V41 expert-FFN fallback fixtures: minimal `deepseek4` GGUF (the
    /// schedule promotes to V41; attn geometry comes from the sidecar)
    /// with caller-chosen FFN keys, so each arm of the controller-ruled
    /// chain (`feed_forward_length` → `expert_feed_forward_length` →
    /// sidecar `moe_intermediate_size` → loud error) is pinned in
    /// isolation. `expert_count`/`expert_used_count` ride along so the
    /// resulting config is builder-plausible.
    fn write_v41_ffn_gguf(
        dir: &tempfile::TempDir,
        file_name: &str,
        feed_forward_length: Option<u32>,
        expert_feed_forward_length: Option<u32>,
    ) -> std::path::PathBuf {
        use crate::gguf::{GgmlType, GgufBuilder, TensorToWrite};
        let mut b = GgufBuilder::new()
            .version(3)
            .architecture("deepseek4")
            .metadata("deepseek4.vocab_size", MetadataValue::Uint32(64))
            .metadata("deepseek4.embedding_length", MetadataValue::Uint32(64))
            .metadata("deepseek4.block_count", MetadataValue::Uint32(6))
            .metadata("deepseek4.context_length", MetadataValue::Uint32(4096))
            .metadata("deepseek4.attention.head_count", MetadataValue::Uint32(4))
            .metadata(
                "deepseek4.attention.compress_ratios",
                MetadataValue::Array(crate::gguf::MetadataArray {
                    values: [0, 0, 2, 2, 1, 1]
                        .iter()
                        .map(|&r| MetadataValue::Uint32(r))
                        .collect(),
                }),
            )
            .metadata(
                "deepseek4.attention.compress_rope_freq_base",
                MetadataValue::Float32(160000.0),
            )
            .metadata("deepseek4.expert_count", MetadataValue::Uint32(4))
            .metadata("deepseek4.expert_used_count", MetadataValue::Uint32(2));
        if let Some(v) = feed_forward_length {
            b = b.metadata("deepseek4.feed_forward_length", MetadataValue::Uint32(v));
        }
        if let Some(v) = expert_feed_forward_length {
            b = b.metadata(
                "deepseek4.expert_feed_forward_length",
                MetadataValue::Uint32(v),
            );
        }
        b = b.tensor(TensorToWrite::new(
            "token_embd.weight",
            vec![64, 64],
            GgmlType::F32,
            vec![0u8; 64 * 64 * 4],
        ));
        let path = dir.path().join(file_name);
        b.write_to_file(&path).unwrap();
        path
    }

    /// Sibling `config.json` mirroring [`write_v41_sidecar`] (same
    /// `text_config` flattening exercise) plus a caller-chosen
    /// `moe_intermediate_size` (`None` omits the key).
    fn write_v41_ffn_sidecar(
        dir: &tempfile::TempDir,
        moe_intermediate_size: Option<u32>,
    ) -> std::path::PathBuf {
        let moe_line = moe_intermediate_size
            .map(|v| format!("\"moe_intermediate_size\": {v},"))
            .unwrap_or_default();
        let json = format!(
            r#"{{
            "model_type": "deepseek_v41",
            "text_config": {{
                {moe_line}
                "compress_ratios": [0, 0, 2, 2, 1, 1],
                "kv_source_layer_ids": [2],
                "index_source_layer_ids": [4],
                "candidate_source_layer_id": 3,
                "candidate_topk_blocks": 2048,
                "candidate_block_size": 64,
                "index_n_heads": 32,
                "index_head_dim": 128,
                "index_topk": 512,
                "compress_rope_theta": 160000.0,
                "o_groups": 8,
                "o_lora_rank": 1024,
                "engram_layer_ids": [1],
                "dspark_target_layer_ids": [4, 5]
            }}
        }}"#
        );
        let path = dir.path().join("config.json");
        std::fs::write(&path, json).unwrap();
        path
    }

    /// (a) GGUF carries ONLY `feed_forward_length` (= 2304, the staged
    /// file's SHA-verified value) while the sidecar carries a decoy
    /// `moe_intermediate_size` → GGUF wins (chain arm 1 pinned).
    #[test]
    fn v41_expert_ffn_falls_back_to_feed_forward_length() {
        let dir = tempfile::TempDir::new().unwrap();
        let gguf_path = write_v41_ffn_gguf(&dir, "model.gguf", Some(2304), None);
        write_v41_ffn_sidecar(&dir, Some(9999));
        let loader = ModelLoader::load(&gguf_path).unwrap();
        assert_eq!(loader.architecture(), Architecture::DeepSeekV41);
        assert_eq!(loader.config().expert_intermediate_size, 2304);
    }

    /// (b) GGUF carries ONLY `expert_feed_forward_length` → resolves via
    /// the shared read (chain arm 2 pinned; the fallback must not fire).
    #[test]
    fn v41_expert_ffn_prefers_expert_key_when_present() {
        let dir = tempfile::TempDir::new().unwrap();
        let gguf_path = write_v41_ffn_gguf(&dir, "model.gguf", None, Some(16));
        write_v41_ffn_sidecar(&dir, None);
        let loader = ModelLoader::load(&gguf_path).unwrap();
        assert_eq!(loader.architecture(), Architecture::DeepSeekV41);
        assert_eq!(loader.config().expert_intermediate_size, 16);
    }

    /// (c) Neither GGUF key + sidecar `moe_intermediate_size` → resolves
    /// via the sidecar (chain arm 3 pinned).
    #[test]
    fn v41_expert_ffn_falls_back_to_sidecar_moe_intermediate_size() {
        let dir = tempfile::TempDir::new().unwrap();
        let gguf_path = write_v41_ffn_gguf(&dir, "model.gguf", None, None);
        write_v41_ffn_sidecar(&dir, Some(48));
        let loader = ModelLoader::load(&gguf_path).unwrap();
        assert_eq!(loader.architecture(), Architecture::DeepSeekV41);
        assert_eq!(loader.config().expert_intermediate_size, 48);
    }

    /// (d) Neither GGUF key nor sidecar value → loud `MissingMetadata`
    /// naming every missing key (never a silent 0).
    #[test]
    fn v41_expert_ffn_absent_everywhere_is_loud() {
        let dir = tempfile::TempDir::new().unwrap();
        let gguf_path = write_v41_ffn_gguf(&dir, "model.gguf", None, None);
        write_v41_ffn_sidecar(&dir, None);
        match ModelLoader::load(&gguf_path).err() {
            Some(ModelError::MissingMetadata(msg)) => {
                assert!(
                    msg.contains("expert_feed_forward_length"),
                    "missing expert key name, got: {msg}"
                );
                assert!(
                    msg.contains("feed_forward_length"),
                    "missing fallback key name, got: {msg}"
                );
                assert!(
                    msg.contains("moe_intermediate_size"),
                    "missing sidecar key name, got: {msg}"
                );
            }
            other => panic!("expected MissingMetadata, got: {other:?}"),
        }
    }

    #[test]
    fn parse_v41_attn_rejects_v4_ratios_and_short_schedules() {
        let (_dir, g) = tiny_v4_gguf();
        assert!(parse_v41_attn(&g.data, "deepseek4", &Architecture::DeepSeekV41, 2).is_err());
        // A truncated schedule is InvalidMetadata (not Missing): the key
        // is present, it just covers fewer layers than `num_layers`.
        let (_sdir, short) = tiny_v41_gguf_truncated(3); // schedule shorter than num_layers
        match parse_v41_attn(&short.data, "deepseek4", &Architecture::DeepSeekV41, 6) {
            Err(ModelError::InvalidMetadata { key, .. }) => {
                assert!(key.ends_with("compress_ratios"), "got key: {key}")
            }
            other => panic!("expected InvalidMetadata, got: {other:?}"),
        }
    }

    /// Non-V41 architectures short-circuit to `Ok(None)` without touching
    /// the schedule.
    #[test]
    fn parse_v41_attn_returns_none_for_non_v41_arch() {
        let (_dir, g) = tiny_v41_gguf();
        let out = parse_v41_attn(&g.data, "deepseek4", &Architecture::DeepSeekV4, 6).unwrap();
        assert!(out.is_none());
    }

    /// A missing schedule on a V41 arch is `MissingMetadata` — the
    /// per-layer mode is unknowable without it.
    #[test]
    fn parse_v41_attn_missing_schedule_is_missing_metadata() {
        let (_dir, mut g) = tiny_v41_gguf();
        g.data
            .metadata
            .remove("deepseek4.attention.compress_ratios");
        match parse_v41_attn(&g.data, "deepseek4", &Architecture::DeepSeekV41, 6) {
            Err(ModelError::MissingMetadata(key)) => {
                assert!(key.ends_with("compress_ratios"), "got key: {key}")
            }
            other => panic!("expected MissingMetadata, got: {other:?}"),
        }
    }

    /// A present-but-wrong-typed schedule is `InvalidMetadata`, not
    /// `MissingMetadata`.
    #[test]
    fn parse_v41_attn_wrong_typed_schedule_is_invalid_metadata() {
        let (_dir, mut g) = tiny_v41_gguf();
        g.data.metadata.insert(
            "deepseek4.attention.compress_ratios".to_string(),
            MetadataValue::String("dense".to_string()),
        );
        match parse_v41_attn(&g.data, "deepseek4", &Architecture::DeepSeekV41, 6) {
            Err(ModelError::InvalidMetadata { key, .. }) => {
                assert!(key.ends_with("compress_ratios"), "got key: {key}")
            }
            other => panic!("expected InvalidMetadata, got: {other:?}"),
        }
    }

    /// The discriminator only reads the first `block_count` entries —
    /// the parser validates and keeps exactly those — so a spare
    /// trailing `1`/`2` past the layer count must not promote a V4 file
    /// (H1).
    #[test]
    fn detect_v41_ignores_trailing_entries_past_block_count() {
        // Valid V4 prefix [0,4] plus a spare trailing 1: stays V4.
        let (_dir, g) = write_tiny_deepseek4_gguf("deepseek4-trail1.gguf", 2, vec![0, 4, 1]);
        assert!(!detect_v41(&g.data, "deepseek4"));
        // Mirror image: [0,2] in-count promotes even with a trailing 4.
        let (_dir2, g2) = write_tiny_deepseek4_gguf("deepseek41-trail4.gguf", 2, vec![0, 2, 4]);
        assert!(detect_v41(&g2.data, "deepseek4"));
    }

    /// Malformed discriminator inputs never promote: missing key, empty
    /// or all-dense/V4 schedules, and hostile element types all read
    /// false, while a scalar `Uint32(2)` still promotes.
    #[test]
    fn detect_v41_returns_false_on_malformed_input() {
        let arr = |vals: Vec<MetadataValue>| {
            MetadataValue::Array(crate::gguf::MetadataArray { values: vals })
        };
        let u32s = |vals: &[u32]| arr(vals.iter().map(|&v| MetadataValue::Uint32(v)).collect());
        let overflowing = u64::from(u32::MAX) + 1;
        // Homogeneous schedules round-trip through a file; mixed-type
        // hostile arrays cannot (GGUF arrays are homogeneous on disk),
        // so those patch the loaded fixture's metadata in place.
        let cases: Vec<(&str, MetadataValue, bool)> = vec![
            ("empty", u32s(&[]), false),
            ("dense", u32s(&[0, 0]), false),
            ("v4-schedule", u32s(&[0, 4, 128]), false),
            ("scalar-zero", MetadataValue::Uint32(0), false),
            ("scalar-two", MetadataValue::Uint32(2), true),
            (
                "all-negative-int32",
                arr(vec![MetadataValue::Int32(-1), MetadataValue::Int32(-1)]),
                false,
            ),
            (
                "all-overflowing-uint64",
                arr(vec![
                    MetadataValue::Uint64(overflowing),
                    MetadataValue::Uint64(overflowing),
                ]),
                false,
            ),
            (
                "all-float",
                arr(vec![
                    MetadataValue::Float32(2.0),
                    MetadataValue::Float32(2.0),
                ]),
                false,
            ),
        ];
        for (name, ratios, expected) in cases {
            let (_dir, g) = write_tiny_deepseek4_gguf_raw("deepseek4-case.gguf", 6, ratios);
            assert_eq!(detect_v41(&g.data, "deepseek4"), expected, "case {name}");
        }
        // Mixed-type hostile elements, patched in place.
        for (name, values) in [
            (
                "negative-int32",
                vec![MetadataValue::Uint32(0), MetadataValue::Int32(-1)],
            ),
            (
                "overflowing-uint64",
                vec![MetadataValue::Uint32(0), MetadataValue::Uint64(overflowing)],
            ),
            (
                "float-element",
                vec![MetadataValue::Uint32(0), MetadataValue::Float32(2.0)],
            ),
            (
                "string-element",
                vec![
                    MetadataValue::Uint32(0),
                    MetadataValue::String("2".to_string()),
                ],
            ),
        ] {
            let (_dir, mut g) = tiny_v41_gguf();
            g.data.metadata.insert(
                "deepseek4.attention.compress_ratios".to_string(),
                MetadataValue::Array(crate::gguf::MetadataArray { values }),
            );
            assert!(!detect_v41(&g.data, "deepseek4"), "case {name}");
        }
        // Missing key reads false.
        let (_mdir, mut g) = tiny_v41_gguf();
        g.data
            .metadata
            .remove("deepseek4.attention.compress_ratios");
        assert!(!detect_v41(&g.data, "deepseek4"));
    }

    /// Hostile schedule elements fail with `InvalidMetadata` naming the
    /// element index (L6). Mixed-type arrays cannot round-trip through a
    /// GGUF file (arrays are homogeneous on disk), so each patches the
    /// fixture's `compress_ratios` in place with the hostile variant.
    fn v41_base_ratios() -> Vec<MetadataValue> {
        [0, 0, 2, 2, 1, 1]
            .iter()
            .map(|&r| MetadataValue::Uint32(r))
            .collect()
    }

    fn patch_v41_ratios_with(values: Vec<MetadataValue>) -> (tempfile::TempDir, GgufFile) {
        let (_dir, mut g) = tiny_v41_gguf();
        g.data.metadata.insert(
            "deepseek4.attention.compress_ratios".to_string(),
            MetadataValue::Array(crate::gguf::MetadataArray { values }),
        );
        (_dir, g)
    }

    fn assert_v41_ratio_rejected(name: &str, index: usize, g: &GgufFile) {
        match parse_v41_attn(&g.data, "deepseek4", &Architecture::DeepSeekV41, 6) {
            Err(ModelError::InvalidMetadata { key, message }) => {
                assert!(
                    key.ends_with("compress_ratios"),
                    "case {name}, got key: {key}"
                );
                assert!(
                    message.contains(&format!("[{index}]")),
                    "case {name}, index [{index}] missing from: {message}"
                );
            }
            other => panic!("case {name}: expected InvalidMetadata, got: {other:?}"),
        }
    }

    #[test]
    fn parse_v41_attn_rejects_negative_int32_ratio() {
        let mut values = v41_base_ratios();
        values[1] = MetadataValue::Int32(-1);
        let (_dir, g) = patch_v41_ratios_with(values);
        assert_v41_ratio_rejected("negative-int32", 1, &g);
    }

    #[test]
    fn parse_v41_attn_rejects_overflowing_uint64_ratio() {
        let mut values = v41_base_ratios();
        values[3] = MetadataValue::Uint64(u64::from(u32::MAX) + 1);
        let (_dir, g) = patch_v41_ratios_with(values);
        assert_v41_ratio_rejected("overflowing-uint64", 3, &g);
    }

    #[test]
    fn parse_v41_attn_rejects_float_ratio() {
        let mut values = v41_base_ratios();
        values[4] = MetadataValue::Float32(1.0);
        let (_dir, g) = patch_v41_ratios_with(values);
        assert_v41_ratio_rejected("float-element", 4, &g);
    }

    /// Id lists use strict element checks plus length and range bounds
    /// (H2): negative Int32 and overflowing Uint64 entries are rejected
    /// rather than wrapped, out-of-range ids are rejected, and absurdly
    /// long lists are rejected without being trusted.
    #[test]
    fn req_arr_rejects_negative_int32() {
        let (_dir, mut g) = tiny_v41_gguf();
        g.data.metadata.insert(
            "deepseek4.attention.kv_source_layer_ids".to_string(),
            MetadataValue::Array(crate::gguf::MetadataArray {
                values: vec![MetadataValue::Uint32(1), MetadataValue::Int32(-1)],
            }),
        );
        assert!(matches!(
            parse_v41_attn(&g.data, "deepseek4", &Architecture::DeepSeekV41, 6),
            Err(ModelError::InvalidMetadata { .. })
        ));
    }

    #[test]
    fn req_arr_rejects_overflowing_uint64() {
        let (_dir, mut g) = tiny_v41_gguf();
        g.data.metadata.insert(
            "deepseek4.attention.kv_source_layer_ids".to_string(),
            MetadataValue::Array(crate::gguf::MetadataArray {
                values: vec![
                    MetadataValue::Uint32(1),
                    MetadataValue::Uint64(u64::from(u32::MAX) + 1),
                ],
            }),
        );
        assert!(matches!(
            parse_v41_attn(&g.data, "deepseek4", &Architecture::DeepSeekV41, 6),
            Err(ModelError::InvalidMetadata { .. })
        ));
    }

    #[test]
    fn id_lists_reject_out_of_range() {
        let (_dir, mut g) = tiny_v41_gguf();
        g.data.metadata.insert(
            "deepseek4.attention.engram_layer_ids".to_string(),
            MetadataValue::Array(crate::gguf::MetadataArray {
                values: vec![MetadataValue::Uint32(999999)],
            }),
        );
        match parse_v41_attn(&g.data, "deepseek4", &Architecture::DeepSeekV41, 6) {
            Err(ModelError::InvalidMetadata { key, message }) => {
                assert!(key.contains("engram_layer_ids"), "got key: {key}");
                assert!(message.contains("num_layers"), "got: {message}");
            }
            other => panic!("expected InvalidMetadata, got: {other:?}"),
        }
    }

    #[test]
    fn id_lists_reject_absurd_length() {
        let (_dir, mut g) = tiny_v41_gguf();
        g.data.metadata.insert(
            "deepseek4.attention.dspark_target_layer_ids".to_string(),
            MetadataValue::Array(crate::gguf::MetadataArray {
                values: vec![MetadataValue::Uint32(1); 10_000],
            }),
        );
        assert!(matches!(
            parse_v41_attn(&g.data, "deepseek4", &Architecture::DeepSeekV41, 6),
            Err(ModelError::InvalidMetadata { .. })
        ));
    }

    /// A 200_000-entry valid schedule is rejected before copying (M2) —
    /// not materialized twice and warned about.
    #[test]
    fn parse_v41_attn_rejects_absurdly_overlong_schedule() {
        let (_dir, g) = write_tiny_deepseek4_gguf("deepseek41-huge.gguf", 6, vec![0u32; 200_000]);
        match parse_v41_attn(&g.data, "deepseek4", &Architecture::DeepSeekV41, 6) {
            Err(ModelError::InvalidMetadata { key, .. }) => {
                assert!(key.ends_with("compress_ratios"), "got key: {key}")
            }
            other => panic!("expected InvalidMetadata, got: {other:?}"),
        }
    }

    /// A mildly overlong schedule (spare trailing entries within slack)
    /// still parses and truncates to `num_layers` (M2).
    #[test]
    fn parse_v41_attn_truncates_mildly_overlong_schedule() {
        let (_dir, g) =
            write_tiny_deepseek4_gguf("deepseek41-spare.gguf", 6, vec![0, 0, 2, 2, 1, 1, 0, 0]);
        let cfg = parse_v41_attn(&g.data, "deepseek4", &Architecture::DeepSeekV41, 6)
            .unwrap()
            .unwrap();
        assert_eq!(cfg.compress_ratios, vec![0, 0, 2, 2, 1, 1]);
    }

    /// Dropped trailing entries must be all-zero padding: a nonzero spare
    /// is a file bug the truncation would silently amputate, so the load
    /// fails naming the first bad index/value.
    #[test]
    fn parse_v41_attn_rejects_nonzero_trailing_schedule_entry() {
        let (_dir, g) =
            write_tiny_deepseek4_gguf("deepseek41-badspare.gguf", 6, vec![0, 0, 2, 2, 1, 1, 0, 1]);
        match parse_v41_attn(&g.data, "deepseek4", &Architecture::DeepSeekV41, 6) {
            Err(ModelError::InvalidMetadata { key, message }) => {
                assert!(key.ends_with("compress_ratios"), "got key: {key}");
                assert!(
                    message.contains("[7]") && message.contains('1'),
                    "message must name index 7 and value 1: {message}"
                );
            }
            other => panic!("expected InvalidMetadata, got: {other:?}"),
        }
    }

    /// Candidate-pool geometry must be nonzero and bounded (M1): zero,
    /// `u32::MAX`, and ceiling-busting values all fail load.
    #[test]
    fn parse_v41_attn_rejects_bad_candidate_geometry() {
        for (name, topk, block) in [
            ("zero-topk", 0u32, 64u32),
            ("zero-block", 2048u32, 0u32),
            ("max-topk", u32::MAX, 64u32),
            ("max-block", 2048u32, u32::MAX),
        ] {
            let (_dir, mut g) = tiny_v41_gguf();
            g.data.metadata.insert(
                "deepseek4.attention.candidate_topk_blocks".to_string(),
                MetadataValue::Uint32(topk),
            );
            g.data.metadata.insert(
                "deepseek4.attention.candidate_block_size".to_string(),
                MetadataValue::Uint32(block),
            );
            match parse_v41_attn(&g.data, "deepseek4", &Architecture::DeepSeekV41, 6) {
                Err(ModelError::InvalidMetadata { key, .. }) => {
                    assert!(key.contains("candidate_"), "case {name}, got key: {key}");
                }
                other => panic!("case {name}: expected InvalidMetadata, got: {other:?}"),
            }
        }
    }

    /// Required V41 keys absent from the fixture are `MissingMetadata`
    /// naming the key (H6): each case rebuilds the tiny V41 fixture minus
    /// one key.
    #[test]
    fn parse_v41_attn_missing_required_keys_is_missing_metadata() {
        for (name, key, suffix) in [
            (
                "kv_source",
                "deepseek4.attention.kv_source_layer_ids",
                "kv_source_layer_ids",
            ),
            (
                "engram",
                "deepseek4.attention.engram_layer_ids",
                "engram_layer_ids",
            ),
            (
                "output_group_count",
                "deepseek4.attention.output_group_count",
                "output_group_count",
            ),
        ] {
            let (_dir, mut g) = tiny_v41_gguf();
            g.data.metadata.remove(key);
            match parse_v41_attn(&g.data, "deepseek4", &Architecture::DeepSeekV41, 6) {
                Err(ModelError::MissingMetadata(got)) => {
                    assert!(got.ends_with(suffix), "case {name}, got key: {got}");
                }
                other => panic!("case {name}: expected MissingMetadata, got: {other:?}"),
            }
        }
    }

    /// Present-but-wrong-typed required V41 keys are `InvalidMetadata`
    /// (H6): `candidate_source_layer_id` as a `String`, and
    /// `kv_source_layer_ids` as a `Float32` array.
    #[test]
    fn parse_v41_attn_wrong_typed_required_keys_is_invalid_metadata() {
        let (_dir, mut g) = tiny_v41_gguf();
        g.data.metadata.insert(
            "deepseek4.attention.candidate_source_layer_id".to_string(),
            MetadataValue::String("not-a-layer".to_string()),
        );
        match parse_v41_attn(&g.data, "deepseek4", &Architecture::DeepSeekV41, 6) {
            Err(ModelError::InvalidMetadata { key, .. }) => {
                assert!(key.ends_with("candidate_source_layer_id"), "got key: {key}");
            }
            other => panic!("expected InvalidMetadata, got: {other:?}"),
        }
        let (_dir2, mut g2) = tiny_v41_gguf();
        g2.data.metadata.insert(
            "deepseek4.attention.kv_source_layer_ids".to_string(),
            MetadataValue::Array(crate::gguf::MetadataArray {
                values: vec![MetadataValue::Float32(2.0)],
            }),
        );
        match parse_v41_attn(&g2.data, "deepseek4", &Architecture::DeepSeekV41, 6) {
            Err(ModelError::InvalidMetadata { key, .. }) => {
                assert!(key.ends_with("kv_source_layer_ids"), "got key: {key}");
            }
            other => panic!("expected InvalidMetadata, got: {other:?}"),
        }
    }

    /// Zero indexer dims are rejected (H7): a zero `head_count`,
    /// `key_length`, or `top_k` sizes an empty selection buffer.
    #[test]
    fn parse_v41_attn_rejects_zero_indexer_dims() {
        for (name, key, suffix) in [
            (
                "zero-head-count",
                "deepseek4.attention.indexer.head_count",
                "head_count",
            ),
            (
                "zero-key-length",
                "deepseek4.attention.indexer.key_length",
                "key_length",
            ),
            ("zero-top-k", "deepseek4.attention.indexer.top_k", "top_k"),
        ] {
            let (_dir, mut g) = tiny_v41_gguf();
            g.data
                .metadata
                .insert(key.to_string(), MetadataValue::Uint32(0));
            match parse_v41_attn(&g.data, "deepseek4", &Architecture::DeepSeekV41, 6) {
                Err(ModelError::InvalidMetadata { key: got, .. }) => {
                    assert!(got.ends_with(suffix), "case {name}, got key: {got}");
                }
                other => panic!("case {name}: expected InvalidMetadata, got: {other:?}"),
            }
        }
    }

    /// Absurd indexer dims are rejected (H7): they size per-layer
    /// `[max_seq_len, index_head_dim]` selection buffers.
    #[test]
    fn parse_v41_attn_rejects_oversize_indexer() {
        for (name, key, suffix, value) in [
            (
                "oversize-head-count",
                "deepseek4.attention.indexer.head_count",
                "head_count",
                5000u32,
            ),
            (
                "oversize-key-length",
                "deepseek4.attention.indexer.key_length",
                "key_length",
                5000u32,
            ),
            (
                "oversize-top-k",
                "deepseek4.attention.indexer.top_k",
                "top_k",
                70000u32,
            ),
        ] {
            let (_dir, mut g) = tiny_v41_gguf();
            g.data
                .metadata
                .insert(key.to_string(), MetadataValue::Uint32(value));
            match parse_v41_attn(&g.data, "deepseek4", &Architecture::DeepSeekV41, 6) {
                Err(ModelError::InvalidMetadata { key: got, .. }) => {
                    assert!(got.ends_with(suffix), "case {name}, got key: {got}");
                }
                other => panic!("case {name}: expected InvalidMetadata, got: {other:?}"),
            }
        }
    }

    /// A non-finite or non-positive compress rope base NaNs every RoPE
    /// table (H7).
    #[test]
    fn parse_v41_attn_rejects_nonpositive_rope_base() {
        for (name, value) in [
            ("zero", 0.0f32),
            ("negative", -1.0f32),
            ("nan", f32::NAN),
            ("inf", f32::INFINITY),
        ] {
            let (_dir, mut g) = tiny_v41_gguf();
            g.data.metadata.insert(
                "deepseek4.attention.compress_rope_freq_base".to_string(),
                MetadataValue::Float32(value),
            );
            match parse_v41_attn(&g.data, "deepseek4", &Architecture::DeepSeekV41, 6) {
                Err(ModelError::InvalidMetadata { key, .. }) => {
                    assert!(
                        key.ends_with("compress_rope_freq_base"),
                        "case {name}, got key: {key}"
                    );
                }
                other => panic!("case {name}: expected InvalidMetadata, got: {other:?}"),
            }
        }
    }

    /// Grouped-O geometry must be nonzero (H7): dense layers need it too.
    #[test]
    fn parse_v41_attn_rejects_zero_o_geometry() {
        let (_dir, mut g) = tiny_v41_gguf();
        g.data.metadata.insert(
            "deepseek4.attention.output_group_count".to_string(),
            MetadataValue::Uint32(0),
        );
        match parse_v41_attn(&g.data, "deepseek4", &Architecture::DeepSeekV41, 6) {
            Err(ModelError::InvalidMetadata { key, .. }) => {
                assert!(key.ends_with("output_group_count"), "got key: {key}");
            }
            other => panic!("expected InvalidMetadata, got: {other:?}"),
        }
    }

    /// Grouped-O geometry is ceiling-bounded (H7): it sizes the per-layer
    /// grouped-O projections (real checkpoint: 8 / 1024).
    #[test]
    fn parse_v41_attn_rejects_oversize_o_geometry() {
        for (name, key, suffix, value) in [
            (
                "oversize-groups",
                "deepseek4.attention.output_group_count",
                "output_group_count",
                129u32,
            ),
            (
                "oversize-rank",
                "deepseek4.attention.output_lora_rank",
                "output_lora_rank",
                8193u32,
            ),
        ] {
            let (_dir, mut g) = tiny_v41_gguf();
            g.data
                .metadata
                .insert(key.to_string(), MetadataValue::Uint32(value));
            match parse_v41_attn(&g.data, "deepseek4", &Architecture::DeepSeekV41, 6) {
                Err(ModelError::InvalidMetadata { key: got, .. }) => {
                    assert!(got.ends_with(suffix), "case {name}, got key: {got}");
                }
                other => panic!("case {name}: expected InvalidMetadata, got: {other:?}"),
            }
        }
    }

    /// A compress schedule shorter than the layer count fails load.
    #[test]
    fn test_gguf_v4_short_compress_schedule_errors() {
        use crate::gguf::{GgmlType, GgufBuilder, TensorToWrite};

        let mut b = GgufBuilder::new()
            .version(3)
            .architecture("deepseek4")
            .metadata("deepseek4.vocab_size", MetadataValue::Uint32(8))
            .metadata("deepseek4.embedding_length", MetadataValue::Uint32(8))
            .metadata("deepseek4.block_count", MetadataValue::Uint32(2))
            .metadata("deepseek4.attention.head_count", MetadataValue::Uint32(2))
            .metadata(
                "deepseek4.attention.compress_ratios",
                MetadataValue::Array(crate::gguf::MetadataArray {
                    values: vec![MetadataValue::Uint32(0)],
                }),
            );
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("deepseek4.gguf");
        b = b.tensor(TensorToWrite::new(
            "token_embd.weight",
            vec![8, 8],
            GgmlType::F32,
            vec![0u8; 8 * 8 * 4],
        ));
        b.write_to_file(&path).unwrap();

        let gguf = GgufFile::open(&path).unwrap();
        let err = ModelLoader::parse_config(&gguf, &Architecture::DeepSeekV4).unwrap_err();
        assert!(err.to_string().contains("compress_ratios"), "got: {err}");
    }

    /// A compress ratio outside {0, 4, 128} fails load.
    #[test]
    fn test_gguf_v4_bad_compress_ratio_errors() {
        use crate::gguf::{GgmlType, GgufBuilder, TensorToWrite};

        let mut b = GgufBuilder::new()
            .version(3)
            .architecture("deepseek4")
            .metadata("deepseek4.vocab_size", MetadataValue::Uint32(8))
            .metadata("deepseek4.embedding_length", MetadataValue::Uint32(8))
            .metadata("deepseek4.block_count", MetadataValue::Uint32(2))
            .metadata("deepseek4.attention.head_count", MetadataValue::Uint32(2))
            .metadata(
                "deepseek4.attention.compress_ratios",
                MetadataValue::Array(crate::gguf::MetadataArray {
                    values: vec![MetadataValue::Uint32(0), MetadataValue::Uint32(7)],
                }),
            );
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("deepseek4.gguf");
        b = b.tensor(TensorToWrite::new(
            "token_embd.weight",
            vec![8, 8],
            GgmlType::F32,
            vec![0u8; 8 * 8 * 4],
        ));
        b.write_to_file(&path).unwrap();

        let gguf = GgufFile::open(&path).unwrap();
        let err = ModelLoader::parse_config(&gguf, &Architecture::DeepSeekV4).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("compress_ratios[1]"), "got: {msg}");
    }

    /// A ratio-4 layer without indexer keys fails load (the indexer has
    /// nothing to score with).
    #[test]
    fn test_gguf_v4_missing_indexer_keys_errors() {
        use crate::gguf::{GgmlType, GgufBuilder, TensorToWrite};

        let mut b = GgufBuilder::new()
            .version(3)
            .architecture("deepseek4")
            .metadata("deepseek4.vocab_size", MetadataValue::Uint32(8))
            .metadata("deepseek4.embedding_length", MetadataValue::Uint32(8))
            .metadata("deepseek4.block_count", MetadataValue::Uint32(1))
            .metadata("deepseek4.attention.head_count", MetadataValue::Uint32(2))
            .metadata(
                "deepseek4.attention.compress_ratios",
                MetadataValue::Array(crate::gguf::MetadataArray {
                    values: vec![MetadataValue::Uint32(4)],
                }),
            );
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("deepseek4.gguf");
        b = b.tensor(TensorToWrite::new(
            "token_embd.weight",
            vec![8, 8],
            GgmlType::F32,
            vec![0u8; 8 * 8 * 4],
        ));
        b.write_to_file(&path).unwrap();

        let gguf = GgufFile::open(&path).unwrap();
        let err = ModelLoader::parse_config(&gguf, &Architecture::DeepSeekV4).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("indexer"), "got: {msg}");
    }

    /// Structural base keys for the V4 schedule/indexer/rope tests below.
    /// `extra` supplies the case-specific schedule/indexer/rope keys; the
    /// grouped-O + hyper-connection keys ride along so parses that should
    /// succeed can run to completion.
    fn write_v4_case(
        block_count: u32,
        extra: Vec<(&str, MetadataValue)>,
    ) -> (tempfile::TempDir, std::path::PathBuf) {
        use crate::gguf::{GgmlType, GgufBuilder, TensorToWrite};

        let mut b = GgufBuilder::new()
            .version(3)
            .architecture("deepseek4")
            .metadata("deepseek4.vocab_size", MetadataValue::Uint32(8))
            .metadata("deepseek4.embedding_length", MetadataValue::Uint32(8))
            .metadata("deepseek4.block_count", MetadataValue::Uint32(block_count))
            .metadata("deepseek4.attention.head_count", MetadataValue::Uint32(2))
            .metadata(
                "deepseek4.attention.output_group_count",
                MetadataValue::Uint32(2),
            )
            .metadata(
                "deepseek4.attention.output_lora_rank",
                MetadataValue::Uint32(4),
            )
            .metadata("deepseek4.hyper_connection.count", MetadataValue::Uint32(2))
            .metadata(
                "deepseek4.hyper_connection.sinkhorn_iterations",
                MetadataValue::Uint32(20),
            )
            .metadata(
                "deepseek4.hyper_connection.epsilon",
                MetadataValue::Float32(1e-6),
            );
        for (k, v) in extra {
            b = b.metadata(k, v);
        }
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("deepseek4.gguf");
        b = b.tensor(TensorToWrite::new(
            "token_embd.weight",
            vec![8, 8],
            GgmlType::F32,
            vec![0u8; 8 * 8 * 4],
        ));
        b.write_to_file(&path).unwrap();
        (dir, path)
    }

    fn v4_u32_array(vals: &[u32]) -> MetadataValue {
        MetadataValue::Array(crate::gguf::MetadataArray {
            values: vals.iter().map(|&v| MetadataValue::Uint32(v)).collect(),
        })
    }

    /// Indexer geometry bounds: zero or over-ceiling key_length/head_count/
    /// top_k fail load, naming the offending key.
    #[test]
    fn v4_indexer_bounds_rejected() {
        let over_hd = MAX_INDEX_HEAD_DIM as u32 + 1;
        let over_nh = MAX_INDEX_N_HEADS as u32 + 1;
        let over_tk = MAX_INDEX_TOP_K as u32 + 1;
        for (hc, kl, tk, key) in [
            (64u32, 0u32, 512u32, "attention.indexer.key_length"),
            (64, over_hd, 512, "attention.indexer.key_length"),
            (0, 128, 512, "attention.indexer.head_count"),
            (over_nh, 128, 512, "attention.indexer.head_count"),
            (64, 128, 0, "attention.indexer.top_k"),
            (64, 128, over_tk, "attention.indexer.top_k"),
        ] {
            let (_dir, path) = write_v4_case(
                1,
                vec![
                    ("deepseek4.attention.compress_ratios", v4_u32_array(&[4])),
                    (
                        "deepseek4.attention.indexer.head_count",
                        MetadataValue::Uint32(hc),
                    ),
                    (
                        "deepseek4.attention.indexer.key_length",
                        MetadataValue::Uint32(kl),
                    ),
                    (
                        "deepseek4.attention.indexer.top_k",
                        MetadataValue::Uint32(tk),
                    ),
                    (
                        "deepseek4.attention.compress_rope_freq_base",
                        MetadataValue::Float32(160000.0),
                    ),
                ],
            );
            let gguf = GgufFile::open(&path).unwrap();
            let err = ModelLoader::parse_config(&gguf, &Architecture::DeepSeekV4).unwrap_err();
            let msg = err.to_string();
            assert!(msg.contains(key), "hc={hc} kl={kl} tk={tk} got: {msg}");
        }
    }

    /// A compressing schedule without `compress_rope_freq_base` fails with
    /// MissingMetadata (not a silent zero base).
    #[test]
    fn v4_missing_compress_rope_base_errors() {
        let (_dir, path) = write_v4_case(
            2,
            vec![
                ("deepseek4.attention.compress_ratios", v4_u32_array(&[0, 4])),
                (
                    "deepseek4.attention.indexer.head_count",
                    MetadataValue::Uint32(64),
                ),
                (
                    "deepseek4.attention.indexer.key_length",
                    MetadataValue::Uint32(128),
                ),
                (
                    "deepseek4.attention.indexer.top_k",
                    MetadataValue::Uint32(512),
                ),
            ],
        );
        let gguf = GgufFile::open(&path).unwrap();
        let err = ModelLoader::parse_config(&gguf, &Architecture::DeepSeekV4).unwrap_err();
        match err {
            ModelError::MissingMetadata(k) => {
                assert!(k.contains("compress_rope_freq_base"), "got key: {k}")
            }
            other => panic!("expected MissingMetadata, got: {other}"),
        }
    }

    /// An all-dense schedule needs neither indexer nor rope keys and parses
    /// with zeroed indexer geometry.
    #[test]
    fn v4_all_dense_needs_no_indexer() {
        let (_dir, path) = write_v4_case(
            2,
            vec![("deepseek4.attention.compress_ratios", v4_u32_array(&[0, 0]))],
        );
        let gguf = GgufFile::open(&path).unwrap();
        let config = ModelLoader::parse_config(&gguf, &Architecture::DeepSeekV4).unwrap();
        let v4 = config.v4_attn.expect("all-dense V4 must parse v4_attn");
        assert_eq!(v4.compress_ratios, vec![0, 0]);
        assert_eq!(
            (v4.index_n_heads, v4.index_head_dim, v4.index_top_k),
            (0, 0, 0)
        );
        assert_eq!(v4.compress_rope_base, 0.0);
    }

    /// An HCA-only schedule needs the rope base but no indexer keys.
    #[test]
    fn v4_hca_only_needs_rope_not_indexer() {
        let (_dir, path) = write_v4_case(
            1,
            vec![
                ("deepseek4.attention.compress_ratios", v4_u32_array(&[128])),
                (
                    "deepseek4.attention.compress_rope_freq_base",
                    MetadataValue::Float32(160000.0),
                ),
            ],
        );
        let gguf = GgufFile::open(&path).unwrap();
        let config = ModelLoader::parse_config(&gguf, &Architecture::DeepSeekV4).unwrap();
        let v4 = config.v4_attn.expect("HCA-only V4 must parse v4_attn");
        assert_eq!(v4.compress_ratios, vec![128]);
        assert_eq!(
            (v4.index_n_heads, v4.index_head_dim, v4.index_top_k),
            (0, 0, 0)
        );
        assert_eq!(v4.compress_rope_base, 160000.0);
    }
}

/// One layer's contribution to the partition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerPlan {
    pub index: usize,
    /// On-disk bytes of every tensor belonging to this layer, experts
    /// included. Experts are ~99% of a MoE layer, so a partition computed
    /// without them balances on noise.
    pub bytes: u64,
    pub tensors: usize,
}

/// What a model looks like, without the model.
#[derive(Debug, Clone)]
pub struct ModelPlan {
    pub architecture: Architecture,
    pub config: ModelConfig,
    pub layers: Vec<LayerPlan>,
    /// Token embedding, final norm and output projection -- the pieces that
    /// stay on the coordinator rather than belonging to any stage.
    pub shared_bytes: u64,
    pub shared_tensors: usize,
}

impl ModelPlan {
    /// Total on-disk bytes of every tensor.
    pub fn total_bytes(&self) -> u64 {
        self.layers.iter().map(|l| l.bytes).sum::<u64>() + self.shared_bytes
    }

    /// Split the layers into `parts` contiguous ranges of roughly equal
    /// BYTES.
    ///
    /// Equal layer counts would be wrong for the architectures this targets:
    /// DeepSeek and GLM leave the first few layers dense, so those layers are
    /// a couple of orders of magnitude smaller than the MoE layers after
    /// them, and a count-balanced split hands one node the dense prefix and
    /// nearly nothing else.
    ///
    /// Contiguity is not negotiable -- the stages form a pipeline, so a stage
    /// must own a run of consecutive layers.
    pub fn partition(&self, parts: usize) -> Vec<std::ops::Range<usize>> {
        let n = self.layers.len();
        // Never return an empty stage: a node assigned zero layers is a
        // network hop that computes nothing.
        // `n.max(1)` keeps the clamp valid for a layerless model: parts
        // becomes 1, and the final-stage branch below emits `0..0`. No
        // special case needed.
        let parts = parts.clamp(1, n.max(1));
        let total: u64 = self.layers.iter().map(|l| l.bytes).sum();
        let mut ranges = Vec::with_capacity(parts);
        let mut start = 0usize;
        let mut acc = 0u64;

        for p in 0..parts {
            // Leave at least one layer for each remaining stage.
            let remaining_stages = parts - p - 1;
            let max_end = n - remaining_stages;
            if p == parts - 1 {
                ranges.push(start..n);
                break;
            }
            // Target the running cumulative share rather than a per-stage
            // quota, so rounding error cannot accumulate across stages.
            let target = total * (p as u64 + 1) / parts as u64;
            let mut end = start;
            // Stop at whichever boundary sits CLOSER to the target, rather
            // than at the first one past it. Stopping only after crossing
            // overshoots badly when layers are uneven -- with a dense prefix
            // and three huge MoE layers, "first past the target" swallowed
            // five of six layers. Always take at least one layer, or a stage
            // would be empty.
            while end < max_end {
                let after = acc + self.layers[end].bytes;
                let closer = target.abs_diff(after) < target.abs_diff(acc);
                if end > start && !closer {
                    break;
                }
                acc = after;
                end += 1;
            }
            ranges.push(start..end);
            start = end;
        }
        ranges
    }
}

/// Extract `N` from an internal tensor name like `blk.12.attn_q.weight`.
/// Delegates to the diagnostics parser so there is one `blk.N` grammar.
fn layer_index_of(name: &str) -> Option<usize> {
    crate::diagnostics::compare::layer_index_from_name(name).map(|n| n as usize)
}

/// Number of full-attention layers that run dense because no QSA block size
/// is scheduled for any layer, or `None` when QSA is engaged (or there are no
/// attention layers). `parse_config` warns when this is `Some`.
fn qwen4exp_dense_attention_layers(
    n_layers: usize,
    recurrent_layers: &[bool],
    compress_ratios: &[u32],
) -> Option<usize> {
    let attention_layers = (0..n_layers)
        .filter(|&i| !recurrent_layers.get(i).copied().unwrap_or(false))
        .count();
    let dense = compress_ratios.iter().take(n_layers).all(|&r| r == 0);
    (attention_layers > 0 && dense).then_some(attention_layers)
}

/// Whether a StableLM file is laid out as a parallel-residual block: it
/// then carries no separate FFN norm (`blk.0.ffn_norm.weight`), the
/// attention and FFN sharing the input norm.
fn stablelm_is_parallel<'a>(mut tensor_names: impl Iterator<Item = &'a str>) -> bool {
    !tensor_names.any(|n| n == "blk.0.ffn_norm.weight")
}

/// RoPE pairing the GGUF loader assigns `architecture`: NeoX (half-split
/// pairs) for the families whose GGUF files keep HF's head order, `Normal`
/// (interleaved) otherwise. The converter reads this too, so a file it
/// writes stores Q/K rows in the order this loader will rotate them.
pub(crate) fn gguf_rope_type(architecture: Architecture) -> RopeType {
    match architecture {
        Architecture::Qwen2
        | Architecture::Qwen2Moe
        | Architecture::Qwen3
        | Architecture::Qwen35
        | Architecture::Qwen35Moe
        | Architecture::Qwen3Moe
        | Architecture::Qwen3Next
        | Architecture::Qwen4Exp
        | Architecture::GPTNeoX
        | Architecture::Falcon
        | Architecture::Phi
        | Architecture::Phi2
        | Architecture::Phi3
        | Architecture::PhiMoe
        | Architecture::GPTJ
        | Architecture::StableLM
        | Architecture::Gemma
        | Architecture::Gemma2
        | Architecture::Gemma3
        | Architecture::Gemma3N
        | Architecture::Gemma4
        | Architecture::GemmaEmbedding => RopeType::NeoX,
        _ => RopeType::Normal,
    }
}

#[cfg(test)]
mod plan_tests {
    use super::*;

    /// StableLM's residual mode comes from the file's layout: a separate FFN
    /// norm means sequential (StableLM-2 1.6B / 3B), none means parallel
    /// (12B).
    #[test]
    fn stablelm_residual_mode_follows_the_ffn_norm() {
        let seq = [
            "blk.0.attn_norm.weight",
            "blk.0.ffn_norm.weight",
            "blk.0.ffn_gate.weight",
        ];
        assert!(!stablelm_is_parallel(seq.iter().copied()));
        let par = ["blk.0.attn_norm.weight", "blk.0.ffn_gate.weight"];
        assert!(stablelm_is_parallel(par.iter().copied()));
    }

    fn plan_with(sizes: &[u64]) -> ModelPlan {
        ModelPlan {
            architecture: Architecture::Llama,
            config: ModelConfig::default(),
            layers: sizes
                .iter()
                .enumerate()
                .map(|(index, &bytes)| LayerPlan {
                    index,
                    bytes,
                    tensors: 1,
                })
                .collect(),
            shared_bytes: 0,
            shared_tensors: 0,
        }
    }

    /// The split must follow BYTES, not layer counts.
    ///
    /// This is the whole reason the plan measures sizes. DeepSeek and GLM
    /// leave the first layers dense, so those layers are orders of magnitude
    /// smaller than the MoE layers behind them; a count-balanced split hands
    /// one node the dense prefix and almost no work.
    ///
    /// Six layers, with all the weight at the end: a count split would cut at
    /// layer 3 and give stage 0 three tiny layers against stage 1's three
    /// huge ones.
    #[test]
    fn the_partition_follows_bytes_not_layer_count() {
        let plan = plan_with(&[1, 1, 1, 1000, 1000, 1000]);
        let ranges = plan.partition(2);

        let bytes_of = |r: &std::ops::Range<usize>| -> u64 {
            plan.layers[r.clone()].iter().map(|l| l.bytes).sum()
        };
        let (a, b) = (bytes_of(&ranges[0]), bytes_of(&ranges[1]));

        assert_ne!(
            ranges[0],
            0..3,
            "cut at the midpoint by COUNT; the sizes were ignored"
        );
        // Perfect balance is impossible with these sizes; the requirement is
        // that the heavier side is not more than ~2x the lighter, which a
        // count split (3 vs 3000) violates by three orders of magnitude.
        let (hi, lo) = if a > b { (a, b) } else { (b, a) };
        assert!(
            hi <= lo * 2,
            "unbalanced split: {a} vs {b} bytes for {ranges:?}"
        );
    }

    /// Contiguity and coverage: a pipeline stage owns a run of consecutive
    /// layers, and no layer may be dropped or shared between stages.
    #[test]
    fn every_layer_lands_in_exactly_one_contiguous_stage() {
        for parts in 1..=5 {
            let plan = plan_with(&[5, 1, 9, 3, 7, 2, 8, 4]);
            let ranges = plan.partition(parts);
            assert_eq!(ranges[0].start, 0);
            assert_eq!(ranges.last().unwrap().end, 8);
            for w in ranges.windows(2) {
                assert_eq!(w[0].end, w[1].start, "gap or overlap in {ranges:?}");
            }
            assert!(
                ranges.iter().all(|r| r.end > r.start),
                "empty stage in {ranges:?}"
            );
        }
    }

    /// A layerless model yields one empty stage, not zero stages -- callers
    /// zipping stages against nodes would otherwise silently get nothing.
    #[test]
    fn a_layerless_model_still_yields_one_stage() {
        let ranges = plan_with(&[]).partition(4);
        assert_eq!(ranges, vec![0..0]);
    }

    /// More stages than layers must collapse, not emit empty stages.
    #[test]
    fn asking_for_more_stages_than_layers_collapses() {
        let plan = plan_with(&[1, 2, 3]);
        let ranges = plan.partition(10);
        assert_eq!(ranges.len(), 3);
        assert!(ranges.iter().all(|r| r.end == r.start + 1));
    }

    /// A layer whose index is past the declared count is counted as shared
    /// rather than dropped -- an unassigned weight is the failure this whole
    /// plan exists to prevent.
    #[test]
    fn a_tensor_name_without_a_layer_prefix_is_shared() {
        assert_eq!(layer_index_of("blk.12.attn_q.weight"), Some(12));
        assert_eq!(layer_index_of("token_embd.weight"), None);
        assert_eq!(layer_index_of("output_norm.weight"), None);
        assert_eq!(layer_index_of("blk.notanumber.weight"), None);
        assert_eq!(layer_index_of("blk."), None);
    }

    /// A present-but-short clamp array must fail load, not silently
    /// unclamp the tail layers.
    #[test]
    fn test_gguf_swiglu_clamp_short_array_errors() {
        use crate::gguf::{GgmlType, GgufBuilder, TensorToWrite};

        let mut b = GgufBuilder::new()
            .version(3)
            .architecture("deepseek4")
            .metadata("deepseek4.vocab_size", MetadataValue::Uint32(8))
            .metadata("deepseek4.embedding_length", MetadataValue::Uint32(8))
            .metadata("deepseek4.block_count", MetadataValue::Uint32(2))
            .metadata("deepseek4.attention.head_count", MetadataValue::Uint32(2))
            .metadata(
                "deepseek4.swiglu_clamp_exp",
                MetadataValue::Array(crate::gguf::MetadataArray {
                    values: vec![MetadataValue::Float32(10.0)],
                }),
            )
            // Dense schedule + grouped-O + hyper-connection keys so the
            // parse reaches the clamp check (v4_attn/mhc are required
            // before swiglu_clamp runs).
            .metadata(
                "deepseek4.attention.compress_ratios",
                MetadataValue::Array(crate::gguf::MetadataArray {
                    values: vec![MetadataValue::Uint32(0), MetadataValue::Uint32(0)],
                }),
            )
            .metadata(
                "deepseek4.attention.output_group_count",
                MetadataValue::Uint32(2),
            )
            .metadata(
                "deepseek4.attention.output_lora_rank",
                MetadataValue::Uint32(4),
            )
            .metadata("deepseek4.hyper_connection.count", MetadataValue::Uint32(2))
            .metadata(
                "deepseek4.hyper_connection.sinkhorn_iterations",
                MetadataValue::Uint32(20),
            )
            .metadata(
                "deepseek4.hyper_connection.epsilon",
                MetadataValue::Float32(1e-6),
            );
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("deepseek4.gguf");
        b = b.tensor(TensorToWrite::new(
            "token_embd.weight",
            vec![8, 8],
            GgmlType::F32,
            vec![0u8; 8 * 8 * 4],
        ));
        b.write_to_file(&path).unwrap();

        let gguf = GgufFile::open(&path).unwrap();
        let err = ModelLoader::parse_config(&gguf, &Architecture::DeepSeekV4).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("swiglu_clamp_exp") && msg.contains("num_layers"),
            "got: {msg}"
        );
    }

    /// A present-but-wrong-typed clamp key must fail load, not silently
    /// unclamp (absent keys still yield the inert default).
    #[test]
    fn test_gguf_swiglu_clamp_wrong_type_errors() {
        use crate::gguf::{GgmlType, GgufBuilder, TensorToWrite};

        let mut b = GgufBuilder::new()
            .version(3)
            .architecture("deepseek4")
            .metadata("deepseek4.vocab_size", MetadataValue::Uint32(8))
            .metadata("deepseek4.embedding_length", MetadataValue::Uint32(8))
            .metadata("deepseek4.block_count", MetadataValue::Uint32(2))
            .metadata("deepseek4.attention.head_count", MetadataValue::Uint32(2))
            .metadata("deepseek4.swiglu_clamp_exp", MetadataValue::Uint32(10))
            .metadata(
                "deepseek4.attention.compress_ratios",
                MetadataValue::Array(crate::gguf::MetadataArray {
                    values: vec![MetadataValue::Uint32(0), MetadataValue::Uint32(0)],
                }),
            )
            .metadata(
                "deepseek4.attention.output_group_count",
                MetadataValue::Uint32(2),
            )
            .metadata(
                "deepseek4.attention.output_lora_rank",
                MetadataValue::Uint32(4),
            )
            .metadata("deepseek4.hyper_connection.count", MetadataValue::Uint32(2))
            .metadata(
                "deepseek4.hyper_connection.sinkhorn_iterations",
                MetadataValue::Uint32(20),
            )
            .metadata(
                "deepseek4.hyper_connection.epsilon",
                MetadataValue::Float32(1e-6),
            );
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("deepseek4.gguf");
        b = b.tensor(TensorToWrite::new(
            "token_embd.weight",
            vec![8, 8],
            GgmlType::F32,
            vec![0u8; 8 * 8 * 4],
        ));
        b.write_to_file(&path).unwrap();

        let gguf = GgufFile::open(&path).unwrap();
        let err = ModelLoader::parse_config(&gguf, &Architecture::DeepSeekV4).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("swiglu_clamp_exp"), "got: {msg}");
    }

    /// A non-finite clamp entry must fail load.
    #[test]
    fn test_gguf_swiglu_clamp_nonfinite_errors() {
        use crate::gguf::{GgmlType, GgufBuilder, TensorToWrite};

        let mut b = GgufBuilder::new()
            .version(3)
            .architecture("deepseek4")
            .metadata("deepseek4.vocab_size", MetadataValue::Uint32(8))
            .metadata("deepseek4.embedding_length", MetadataValue::Uint32(8))
            .metadata("deepseek4.block_count", MetadataValue::Uint32(2))
            .metadata("deepseek4.attention.head_count", MetadataValue::Uint32(2))
            .metadata(
                "deepseek4.swiglu_clamp_exp",
                MetadataValue::Array(crate::gguf::MetadataArray {
                    values: vec![
                        MetadataValue::Float32(10.0),
                        MetadataValue::Float32(f32::NAN),
                    ],
                }),
            )
            .metadata(
                "deepseek4.attention.compress_ratios",
                MetadataValue::Array(crate::gguf::MetadataArray {
                    values: vec![MetadataValue::Uint32(0), MetadataValue::Uint32(0)],
                }),
            )
            .metadata(
                "deepseek4.attention.output_group_count",
                MetadataValue::Uint32(2),
            )
            .metadata(
                "deepseek4.attention.output_lora_rank",
                MetadataValue::Uint32(4),
            )
            .metadata("deepseek4.hyper_connection.count", MetadataValue::Uint32(2))
            .metadata(
                "deepseek4.hyper_connection.sinkhorn_iterations",
                MetadataValue::Uint32(20),
            )
            .metadata(
                "deepseek4.hyper_connection.epsilon",
                MetadataValue::Float32(1e-6),
            );
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("deepseek4.gguf");
        b = b.tensor(TensorToWrite::new(
            "token_embd.weight",
            vec![8, 8],
            GgmlType::F32,
            vec![0u8; 8 * 8 * 4],
        ));
        b.write_to_file(&path).unwrap();

        let gguf = GgufFile::open(&path).unwrap();
        let err = ModelLoader::parse_config(&gguf, &Architecture::DeepSeekV4).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("swiglu_clamp_exp"), "got: {msg}");
    }

    /// DeepSeek-V4 GGUF writer that reaches the clamp parser: dense schedule
    /// plus grouped-O plus hyper-connection keys so v4_attn parses cleanly
    /// and a malformed clamp pair is what fails the load.
    ///
    /// `block_count` is 2, so well-formed clamp arrays carry exactly 2 entries.
    fn write_v4_clamp_case(
        routed: MetadataValue,
        shared: MetadataValue,
    ) -> (tempfile::TempDir, std::path::PathBuf) {
        use crate::gguf::{GgmlType, GgufBuilder, TensorToWrite};

        let mut b = GgufBuilder::new()
            .version(3)
            .architecture("deepseek4")
            .metadata("deepseek4.vocab_size", MetadataValue::Uint32(8))
            .metadata("deepseek4.embedding_length", MetadataValue::Uint32(8))
            .metadata("deepseek4.block_count", MetadataValue::Uint32(2))
            .metadata("deepseek4.attention.head_count", MetadataValue::Uint32(2))
            .metadata("deepseek4.swiglu_clamp_exp", routed)
            .metadata("deepseek4.swiglu_clamp_shexp", shared)
            .metadata(
                "deepseek4.attention.compress_ratios",
                MetadataValue::Array(crate::gguf::MetadataArray {
                    values: vec![MetadataValue::Uint32(0), MetadataValue::Uint32(0)],
                }),
            )
            .metadata(
                "deepseek4.attention.output_group_count",
                MetadataValue::Uint32(2),
            )
            .metadata(
                "deepseek4.attention.output_lora_rank",
                MetadataValue::Uint32(4),
            )
            .metadata("deepseek4.hyper_connection.count", MetadataValue::Uint32(2))
            .metadata(
                "deepseek4.hyper_connection.sinkhorn_iterations",
                MetadataValue::Uint32(20),
            )
            .metadata(
                "deepseek4.hyper_connection.epsilon",
                MetadataValue::Float32(1e-6),
            );
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("deepseek4.gguf");
        b = b.tensor(TensorToWrite::new(
            "token_embd.weight",
            vec![8, 8],
            GgmlType::F32,
            vec![0u8; 8 * 8 * 4],
        ));
        b.write_to_file(&path).unwrap();
        (dir, path)
    }

    fn v4_f32_array(vals: &[f32]) -> MetadataValue {
        MetadataValue::Array(crate::gguf::MetadataArray {
            values: vals.iter().map(|&v| MetadataValue::Float32(v)).collect(),
        })
    }

    /// A negative clamp entry must fail load, not silently unclamp.
    #[test]
    fn test_gguf_swiglu_clamp_negative_errors() {
        let (_dir, path) =
            write_v4_clamp_case(v4_f32_array(&[10.0, -1.0]), v4_f32_array(&[10.0, 10.0]));
        let gguf = GgufFile::open(&path).unwrap();
        let err = ModelLoader::parse_config(&gguf, &Architecture::DeepSeekV4).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("swiglu_clamp_exp"), "got: {msg}");
    }

    /// An infinite clamp entry must fail load, not silently unclamp.
    #[test]
    fn test_gguf_swiglu_clamp_infinite_errors() {
        let (_dir, path) = write_v4_clamp_case(
            v4_f32_array(&[10.0, f32::INFINITY]),
            v4_f32_array(&[10.0, 10.0]),
        );
        let gguf = GgufFile::open(&path).unwrap();
        let err = ModelLoader::parse_config(&gguf, &Architecture::DeepSeekV4).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("swiglu_clamp_exp"), "got: {msg}");
    }

    /// A scalar clamp key wraps to a single entry, which mismatches
    /// block_count=2 and must fail load naming the key and num_layers.
    #[test]
    fn test_gguf_swiglu_clamp_scalar_length_mismatch_errors() {
        let (_dir, path) =
            write_v4_clamp_case(MetadataValue::Float32(10.0), v4_f32_array(&[10.0, 10.0]));
        let gguf = GgufFile::open(&path).unwrap();
        let err = ModelLoader::parse_config(&gguf, &Architecture::DeepSeekV4).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("swiglu_clamp_exp") && msg.contains("num_layers"),
            "got: {msg}"
        );
    }

    /// A short shared-expert clamp array must fail load naming the shexp key.
    #[test]
    fn test_gguf_swiglu_clamp_shexp_short_array_errors() {
        let (_dir, path) = write_v4_clamp_case(v4_f32_array(&[10.0, 10.0]), v4_f32_array(&[10.0]));
        let gguf = GgufFile::open(&path).unwrap();
        let err = ModelLoader::parse_config(&gguf, &Architecture::DeepSeekV4).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("swiglu_clamp_shexp") && msg.contains("num_layers"),
            "got: {msg}"
        );
    }

    /// A wrong-typed shared-expert clamp key must fail load naming the shexp
    /// key, not silently unclamp the shared expert.
    #[test]
    fn test_gguf_swiglu_clamp_shexp_wrong_type_errors() {
        let (_dir, path) =
            write_v4_clamp_case(v4_f32_array(&[10.0, 10.0]), MetadataValue::Uint32(10));
        let gguf = GgufFile::open(&path).unwrap();
        let err = ModelLoader::parse_config(&gguf, &Architecture::DeepSeekV4).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("swiglu_clamp_shexp"), "got: {msg}");
    }

    /// Single-key clamp writer for the half-present guard: writes exactly
    /// the keys given (`None` = absent) so a half-present pair must fail
    /// load naming the missing half. Base keys mirror
    /// `write_v4_clamp_case` so v4_attn/mhc parse cleanly and the clamp
    /// pair is what fails.
    fn write_v4_clamp_half_present(
        routed: Option<MetadataValue>,
        shared: Option<MetadataValue>,
    ) -> (tempfile::TempDir, std::path::PathBuf) {
        use crate::gguf::{GgmlType, GgufBuilder, TensorToWrite};

        let mut b = GgufBuilder::new()
            .version(3)
            .architecture("deepseek4")
            .metadata("deepseek4.vocab_size", MetadataValue::Uint32(8))
            .metadata("deepseek4.embedding_length", MetadataValue::Uint32(8))
            .metadata("deepseek4.block_count", MetadataValue::Uint32(2))
            .metadata("deepseek4.attention.head_count", MetadataValue::Uint32(2))
            .metadata(
                "deepseek4.attention.compress_ratios",
                MetadataValue::Array(crate::gguf::MetadataArray {
                    values: vec![MetadataValue::Uint32(0), MetadataValue::Uint32(0)],
                }),
            )
            .metadata(
                "deepseek4.attention.output_group_count",
                MetadataValue::Uint32(2),
            )
            .metadata(
                "deepseek4.attention.output_lora_rank",
                MetadataValue::Uint32(4),
            )
            .metadata("deepseek4.hyper_connection.count", MetadataValue::Uint32(2))
            .metadata(
                "deepseek4.hyper_connection.sinkhorn_iterations",
                MetadataValue::Uint32(20),
            )
            .metadata(
                "deepseek4.hyper_connection.epsilon",
                MetadataValue::Float32(1e-6),
            );
        if let Some(v) = routed {
            b = b.metadata("deepseek4.swiglu_clamp_exp", v);
        }
        if let Some(v) = shared {
            b = b.metadata("deepseek4.swiglu_clamp_shexp", v);
        }
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("deepseek4.gguf");
        b = b.tensor(TensorToWrite::new(
            "token_embd.weight",
            vec![8, 8],
            GgmlType::F32,
            vec![0u8; 8 * 8 * 4],
        ));
        b.write_to_file(&path).unwrap();
        (dir, path)
    }

    /// A routed-only clamp pair must fail load naming the absent shexp
    /// key, not silently unclamp the shared expert.
    #[test]
    fn test_gguf_swiglu_clamp_routed_only_errors_naming_shexp() {
        let (_dir, path) = write_v4_clamp_half_present(Some(v4_f32_array(&[10.0, 10.0])), None);
        let gguf = GgufFile::open(&path).unwrap();
        let err = ModelLoader::parse_config(&gguf, &Architecture::DeepSeekV4).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("swiglu_clamp_shexp") && msg.contains("absent"),
            "got: {msg}"
        );
    }

    /// A shared-only clamp pair must fail load naming the absent exp key,
    /// not silently unclamp the routed experts.
    #[test]
    fn test_gguf_swiglu_clamp_shared_only_errors_naming_exp() {
        let (_dir, path) = write_v4_clamp_half_present(None, Some(v4_f32_array(&[10.0, 10.0])));
        let gguf = GgufFile::open(&path).unwrap();
        let err = ModelLoader::parse_config(&gguf, &Architecture::DeepSeekV4).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("swiglu_clamp_exp") && msg.contains("absent"),
            "got: {msg}"
        );
    }

    /// An unknown-but-present gating id must fail load, not route V2.
    #[test]
    fn test_gguf_unknown_gating_id_errors() {
        use crate::gguf::{GgmlType, GgufBuilder, TensorToWrite};

        let mut b = GgufBuilder::new()
            .version(3)
            .architecture("deepseek4")
            .metadata("deepseek4.vocab_size", MetadataValue::Uint32(8))
            .metadata("deepseek4.embedding_length", MetadataValue::Uint32(8))
            .metadata("deepseek4.block_count", MetadataValue::Uint32(2))
            .metadata("deepseek4.attention.head_count", MetadataValue::Uint32(2))
            .metadata("deepseek4.expert_gating_func", MetadataValue::Uint32(99));
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("deepseek4.gguf");
        b = b.tensor(TensorToWrite::new(
            "token_embd.weight",
            vec![8, 8],
            GgmlType::F32,
            vec![0u8; 8 * 8 * 4],
        ));
        b.write_to_file(&path).unwrap();

        let gguf = GgufFile::open(&path).unwrap();
        let err = ModelLoader::parse_config(&gguf, &Architecture::DeepSeekV4).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("expert_gating_func"), "got: {msg}");
    }

    /// A present-but-wrongly-typed gating key must fail load, not
    /// silently route softmax (the `None` arm is for absent keys only).
    #[test]
    fn test_gguf_gating_wrong_type_errors() {
        use crate::gguf::{GgmlType, GgufBuilder, TensorToWrite};

        let mut b = GgufBuilder::new()
            .version(3)
            .architecture("deepseek4")
            .metadata("deepseek4.vocab_size", MetadataValue::Uint32(8))
            .metadata("deepseek4.embedding_length", MetadataValue::Uint32(8))
            .metadata("deepseek4.block_count", MetadataValue::Uint32(2))
            .metadata("deepseek4.attention.head_count", MetadataValue::Uint32(2))
            .metadata(
                "deepseek4.expert_gating_func",
                MetadataValue::String("sqrtsoftplus".to_string()),
            );
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("deepseek4.gguf");
        b = b.tensor(TensorToWrite::new(
            "token_embd.weight",
            vec![8, 8],
            GgmlType::F32,
            vec![0u8; 8 * 8 * 4],
        ));
        b.write_to_file(&path).unwrap();

        let gguf = GgufFile::open(&path).unwrap();
        let err = ModelLoader::parse_config(&gguf, &Architecture::DeepSeekV4).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("expert_gating_func"), "got: {msg}");
    }

    /// `attention.head_count` is file-controlled; a zero must not divide.
    #[test]
    fn test_gguf_zero_head_count_does_not_panic() {
        use crate::gguf::{GgmlType, GgufBuilder, GgufFile, TensorToWrite};
        let b = GgufBuilder::new()
            .version(3)
            .architecture("llama")
            .metadata("llama.vocab_size", MetadataValue::Uint32(8))
            .metadata("llama.embedding_length", MetadataValue::Uint32(8))
            .metadata("llama.block_count", MetadataValue::Uint32(1))
            .metadata("llama.attention.head_count", MetadataValue::Uint32(0))
            .tensor(TensorToWrite::new(
                "token_embd.weight",
                vec![8, 8],
                GgmlType::F32,
                vec![0u8; 8 * 8 * 4],
            ));
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("zero.gguf");
        b.write_to_file(&path).unwrap();
        let gguf = GgufFile::open(&path).unwrap();
        let cfg = ModelLoader::parse_config(&gguf, &Architecture::Llama).unwrap();
        assert_eq!(cfg.key_length, 8, "hidden_size / nh.max(1)");
    }

    /// Minimal llama GGUF writer for f32-knob validation: base keys plus
    /// any extra metadata, so present-but-unparseable values can be pinned
    /// to the key that carries them.
    fn write_llama_f32_case(
        extra: Vec<(&str, MetadataValue)>,
    ) -> (tempfile::TempDir, std::path::PathBuf) {
        use crate::gguf::{GgmlType, GgufBuilder, TensorToWrite};

        let mut b = GgufBuilder::new()
            .version(3)
            .architecture("llama")
            .metadata("llama.vocab_size", MetadataValue::Uint32(8))
            .metadata("llama.embedding_length", MetadataValue::Uint32(8))
            .metadata("llama.block_count", MetadataValue::Uint32(1))
            .metadata("llama.attention.head_count", MetadataValue::Uint32(2));
        for (k, v) in extra {
            b = b.metadata(k, v);
        }
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("llama.gguf");
        b = b.tensor(TensorToWrite::new(
            "token_embd.weight",
            vec![8, 8],
            GgmlType::F32,
            vec![0u8; 8 * 8 * 4],
        ));
        b.write_to_file(&path).unwrap();
        (dir, path)
    }

    /// A present-but-unparseable rope.freq_base must fail load naming the
    /// key, not silently take 10000.0.
    #[test]
    fn test_gguf_rope_freq_base_present_unparseable_errors() {
        let (_dir, path) = write_llama_f32_case(vec![(
            "llama.rope.freq_base",
            MetadataValue::String("not-a-number".to_string()),
        )]);
        let gguf = GgufFile::open(&path).unwrap();
        let err = ModelLoader::parse_config(&gguf, &Architecture::Llama).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("rope.freq_base"), "got: {msg}");
    }

    /// A present-but-unparseable layer-norm epsilon must fail load naming
    /// the key, not silently take 1e-5.
    #[test]
    fn test_gguf_norm_eps_present_unparseable_errors() {
        let (_dir, path) = write_llama_f32_case(vec![(
            "llama.attention.layer_norm_rms_epsilon",
            MetadataValue::String("bad".to_string()),
        )]);
        let gguf = GgufFile::open(&path).unwrap();
        let err = ModelLoader::parse_config(&gguf, &Architecture::Llama).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("layer_norm_rms_epsilon"), "got: {msg}");
    }

    /// Truly absent float knobs still take their defaults.
    #[test]
    fn test_gguf_absent_f32_knobs_still_default() {
        let (_dir, path) = write_llama_f32_case(vec![]);
        let gguf = GgufFile::open(&path).unwrap();
        let config = ModelLoader::parse_config(&gguf, &Architecture::Llama).unwrap();
        assert_eq!(config.rope_config.freq_base, 10000.0);
        assert_eq!(config.rope_config.freq_scale, 1.0);
        assert_eq!(config.norm_eps, 1e-5);
    }

    /// Real-checkpoint parse validation (ignored by default): point
    /// `V4_MODEL_PATH` at the first split of the real
    /// `unsloth/DeepSeek-V4-Flash-0731-GGUF` UD-Q4_K_XL (split 1 carries
    /// all metadata with zero tensors — enough for `parse_config`, but
    /// the split-aware opener still wants the sibling headers present)
    /// and assert every V4 field lands where the tensor inventory says
    /// it should. This is what caught the string-typed float metadata
    /// (`rope.freq_base`, `expert_weights_scale`,
    /// `compress_rope_freq_base`, `hyper_connection.epsilon` all arrive
    /// as strings, which the strict reader skipped). Reference
    /// material lives in `~/.cache/llama-rs-v4ref/` (the checkpoint's
    /// `model.py`, `config.json`, split headers — not in the repo).
    ///
    /// ```sh
    /// V4_MODEL_PATH=~/.cache/llama-rs-v4ref/v4real-00001-of-00005.gguf \
    ///   cargo test --release --lib -- --ignored v4_real_checkpoint_parses
    /// ```
    #[ignore = "needs V4_MODEL_PATH pointing at a DeepSeek-V4-Flash GGUF split"]
    #[test]
    fn v4_real_checkpoint_parses() {
        let path = std::env::var("V4_MODEL_PATH")
            .expect("V4_MODEL_PATH must point at a DeepSeek-V4-Flash GGUF split");
        let gguf = GgufFile::open(&path).unwrap();
        assert_eq!(
            Architecture::from_gguf_str(gguf.data.get_string("general.architecture").unwrap()),
            Architecture::DeepSeekV4
        );
        let config = ModelLoader::parse_config(&gguf, &Architecture::DeepSeekV4).unwrap();

        assert_eq!(config.num_layers, 43);
        assert_eq!(config.hidden_size, 4096);
        assert_eq!(config.num_heads, 64);
        assert_eq!(config.vocab_size, 129280);
        assert_eq!(config.num_experts, 256);
        assert_eq!(config.num_experts_per_token, 6);
        assert_eq!(config.expert_intermediate_size, 2048);
        assert_eq!(config.deepseek_moe.scoring_func, ScoringFunc::SqrtSoftplus);
        assert_eq!(config.deepseek_moe.topk_method, TopkMethod::NoauxTc);
        assert!(config.deepseek_moe.norm_topk_prob);
        // String-typed in the file; the lossy reader must recover it.
        assert_eq!(config.deepseek_moe.routed_scaling_factor, 1.5);
        assert_eq!(config.deepseek_moe.n_shared_experts, 1);
        assert_eq!(config.mla.q_lora_rank, Some(1024));
        assert_eq!(config.mla.qk_nope_head_dim, 448);
        assert_eq!(config.mla.qk_rope_head_dim, 64);
        assert_eq!(config.mla.v_head_dim, 512);
        assert_eq!(config.sliding_window, 128);
        // String-typed epsilon; the default (1e-5) would be wrong.
        assert!((config.norm_eps - 1e-6).abs() < 1e-12);
        assert_eq!(config.rope_config.freq_base, 10000.0);
        // Clamp arrays: 43 per-layer entries, all 10.0.
        assert_eq!(config.swiglu_clamp.routed.len(), 43);
        assert!(config.swiglu_clamp.routed.iter().all(|&v| v == 10.0));
        assert!(config.swiglu_clamp.shared.iter().all(|&v| v == 10.0));
        // Schedule: [0, 0, 4, 128, ...] alternating to layer 42 (the
        // file carries 3 trailing spare zeros past the 43 layers).
        let v4 = config.v4_attn.expect("real V4 must parse v4_attn");
        assert_eq!(v4.compress_ratios.len(), 43);
        assert_eq!(v4.compress_ratios[0], 0);
        assert_eq!(v4.compress_ratios[1], 0);
        for (i, &r) in v4.compress_ratios.iter().enumerate().skip(2) {
            assert_eq!(r, if i % 2 == 0 { 4 } else { 128 }, "layer {i}");
        }
        assert_eq!(v4.index_n_heads, 64);
        assert_eq!(v4.index_head_dim, 128);
        assert_eq!(v4.index_top_k, 512);
        assert_eq!(v4.compress_rope_base, 160000.0);
        assert_eq!(v4.o_groups, 8);
        assert_eq!(v4.o_lora_rank, 1024);
        let mhc = config.mhc.expect("real V4 must parse mhc");
        assert_eq!(mhc.mult, 4);
        assert_eq!(mhc.sinkhorn_iters, 20);
        assert!((mhc.eps - 1e-6).abs() < 1e-12);
    }

    /// A GGUF `Uint32` array for metadata written by the `qwen4exp` fixtures.
    fn u32_array(vals: &[u32]) -> MetadataValue {
        MetadataValue::Array(crate::gguf::MetadataArray {
            values: vals.iter().map(|&v| MetadataValue::Uint32(v)).collect(),
        })
    }

    /// A GGUF `Uint64` array: the PLE head offsets/sizes are stored at that
    /// width in the checkpoint.
    fn u64_array(vals: &[u64]) -> MetadataValue {
        MetadataValue::Array(crate::gguf::MetadataArray {
            values: vals.iter().map(|&v| MetadataValue::Uint64(v)).collect(),
        })
    }

    /// Minimal `qwen4exp` GGUF for `parse_qwen4exp_config`. The schedule is
    /// either an explicit `attention.recurrent_layers` array (`Some`) or the
    /// `full_attention_interval` scalar (`Some`); pass `None` to omit a key.
    /// The remaining knobs pin the hostile-value variants (zero/over-ceiling
    /// hyper-connection and indexer geometry) without duplicating every key.
    /// Returns the temp dir alongside the opened file because `GgufFile` is
    /// mmap-backed — the dir must outlive the mapping.
    fn write_tiny_qwen4exp_gguf_raw(
        block_count: u32,
        full_attention_interval: Option<u32>,
        recurrent_layers: Option<&[u32]>,
        hc_count: u32,
        indexer: (u32, u32, u32),
        ple_layers: &[u32],
    ) -> (tempfile::TempDir, GgufFile) {
        use crate::gguf::{GgmlType, GgufBuilder, TensorToWrite};
        let (index_n_heads, index_head_dim, index_top_k) = indexer;
        let mut b = GgufBuilder::new()
            .version(3)
            .architecture("qwen4exp")
            .metadata("qwen4exp.vocab_size", MetadataValue::Uint32(64))
            .metadata("qwen4exp.embedding_length", MetadataValue::Uint32(64))
            .metadata("qwen4exp.block_count", MetadataValue::Uint32(block_count))
            .metadata("qwen4exp.context_length", MetadataValue::Uint32(4096))
            .metadata("qwen4exp.attention.head_count", MetadataValue::Uint32(4))
            .metadata(
                "qwen4exp.hyper_connection.count",
                MetadataValue::Uint32(hc_count),
            )
            .metadata(
                "qwen4exp.hyper_connection.low_rank",
                MetadataValue::Uint32(320),
            )
            .metadata(
                "qwen4exp.attention.indexer.head_count",
                MetadataValue::Uint32(index_n_heads),
            )
            .metadata(
                "qwen4exp.attention.indexer.key_length",
                MetadataValue::Uint32(index_head_dim),
            )
            .metadata(
                "qwen4exp.attention.indexer.top_k",
                MetadataValue::Uint32(index_top_k),
            )
            .metadata("qwen4exp.ple.layers", u32_array(ple_layers));
        if !ple_layers.is_empty() {
            // A valid PLE group: ngram 3 x 1 head per n-gram = 2 heads, each
            // a 4-row slice of the table, and head_dim 32 * 2 heads = n_embd.
            b = b
                .metadata("qwen4exp.ple.ngram_size", MetadataValue::Uint32(3))
                .metadata("qwen4exp.ple.heads_per_ngram", MetadataValue::Uint32(1))
                .metadata("qwen4exp.ple.conv_kernel", MetadataValue::Uint32(2))
                .metadata("qwen4exp.ple.eos_token_id", MetadataValue::Uint32(2))
                .metadata(
                    "qwen4exp.embedding_length_per_layer_input",
                    MetadataValue::Uint32(32),
                )
                .metadata("qwen4exp.ple.layer_multipliers", u32_array(&[1, 2, 3]))
                .metadata("qwen4exp.ple.head_offsets", u64_array(&[0, 4]))
                .metadata("qwen4exp.ple.head_vocab_sizes", u64_array(&[4, 4]));
        }
        if let Some(interval) = full_attention_interval {
            // The key is `%s.full_attention_interval` with no `.attention.`
            // segment.
            b = b.metadata(
                "qwen4exp.full_attention_interval",
                MetadataValue::Uint32(interval),
            );
        }
        if let Some(layers) = recurrent_layers {
            b = b.metadata("qwen4exp.attention.recurrent_layers", u32_array(layers));
        }
        let b = b.tensor(TensorToWrite::new(
            "token_embd.weight",
            vec![64, 64],
            GgmlType::F32,
            vec![0u8; 64 * 64 * 4],
        ));
        // The PLE table, only present with a PLE layer: `[32, 8]` F32 with
        // `row * 100 + e` at (e, row), so a gather is easy to pin.
        let b = if ple_layers.is_empty() {
            b
        } else {
            let ple_bytes: Vec<u8> = (0..8u32)
                .flat_map(|row| (0..32u32).map(move |e| (row * 100 + e) as f32))
                .flat_map(|v| v.to_le_bytes())
                .collect();
            b.tensor(TensorToWrite::new(
                "per_layer_token_embd.weight",
                vec![32, 8],
                GgmlType::F32,
                ple_bytes,
            ))
        };
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("qwen4exp.gguf");
        b.write_to_file(&path).unwrap();
        let gguf = GgufFile::open(&path).unwrap();
        (dir, gguf)
    }

    /// The 4-layer / one-in-four baseline the schedule tests build on:
    /// `full_attention_interval = 4`, hyper-connection 4 / 320, indexer
    /// 4 / 128 / 512, PLE on recurrent layer 2.
    fn write_tiny_qwen4exp_gguf(
        block_count: u32,
        full_attention_interval: u32,
    ) -> (tempfile::TempDir, GgufFile) {
        write_tiny_qwen4exp_gguf_raw(
            block_count,
            Some(full_attention_interval),
            None,
            4,
            (4, 128, 512),
            &[2],
        )
    }

    /// Baseline with PLE naming `ple_layer` — callers pass an attention
    /// layer to trigger the recurrent-only check.
    fn write_tiny_qwen4exp_gguf_ple_layer(
        block_count: u32,
        full_attention_interval: u32,
        ple_layer: u32,
    ) -> (tempfile::TempDir, GgufFile) {
        write_tiny_qwen4exp_gguf_raw(
            block_count,
            Some(full_attention_interval),
            None,
            4,
            (4, 128, 512),
            &[ple_layer],
        )
    }

    /// Baseline with a zero indexer top-k.
    fn write_tiny_qwen4exp_gguf_zero_topk(
        block_count: u32,
        full_attention_interval: u32,
    ) -> (tempfile::TempDir, GgufFile) {
        write_tiny_qwen4exp_gguf_raw(
            block_count,
            Some(full_attention_interval),
            None,
            4,
            (4, 128, 0),
            &[2],
        )
    }

    #[test]
    fn qwen4exp_schedule_derives_one_in_four_attention_layers() {
        let (_dir, gguf) = write_tiny_qwen4exp_gguf(4, 4);
        let cfg = ModelLoader::parse_config(&gguf, &Architecture::Qwen4Exp).unwrap();
        let q = cfg.qwen4exp.expect("qwen4exp config");
        assert_eq!(q.recurrent_layers, vec![true, true, true, false]);
        assert_eq!(q.ple_layers, vec![false, false, true, false]);
        assert_eq!(q.hc_count, 4);
        assert_eq!(q.hc_low_rank, 320);
    }

    /// The scalar schedule key is `{arch}.full_attention_interval` — no
    /// `.attention.` segment. Interval 2 is deliberately not the default 4,
    /// so this can only pass by reading the key.
    #[test]
    fn qwen4exp_reads_upstream_full_attention_interval_key() {
        let (_dir, gguf) = write_tiny_qwen4exp_gguf(4, 2);
        let cfg = ModelLoader::parse_config(&gguf, &Architecture::Qwen4Exp).unwrap();
        let q = cfg.qwen4exp.expect("qwen4exp config");
        assert_eq!(q.recurrent_layers, vec![true, false, true, false]);
    }

    #[test]
    fn qwen4exp_rejects_zero_full_attention_interval() {
        let (_dir, gguf) = write_tiny_qwen4exp_gguf_raw(4, Some(0), None, 4, (4, 128, 512), &[2]);
        match ModelLoader::parse_config(&gguf, &Architecture::Qwen4Exp).unwrap_err() {
            ModelError::InvalidMetadata { key, .. } => {
                assert!(key.ends_with("full_attention_interval"), "got key: {key}");
            }
            other => panic!("expected InvalidMetadata, got: {other:?}"),
        }
    }

    #[test]
    fn qwen4exp_indexer_geometry_is_read() {
        let (_dir, gguf) = write_tiny_qwen4exp_gguf(4, 4);
        let cfg = ModelLoader::parse_config(&gguf, &Architecture::Qwen4Exp).unwrap();
        let q = cfg.qsa.expect("qsa config");
        assert_eq!(q.index_n_heads, 4);
        assert_eq!(q.index_head_dim, 128);
        assert_eq!(q.index_top_k, 512);
    }

    /// The dense-QSA schedule (attention layers present, every
    /// `compress_ratios` entry 0) is accepted -- the indexer weights load and
    /// are never used -- but must be announced.
    ///
    /// A full-attention layer with no QSA block anywhere in the schedule runs
    /// dense, which `parse_config` warns about. Tested through the warning's
    /// own predicate: asserting on the captured `tracing` event raced the
    /// process-global callsite interest cache under parallel test threads.
    /// The trade-off is that this no longer proves `parse_config` emits the
    /// warning, only that its condition is right.
    #[test]
    fn qwen4exp_warns_when_attention_layers_have_no_qsa_schedule() {
        use super::qwen4exp_dense_attention_layers as dense;

        // 3 DeltaNet layers + 1 attention layer, no QSA block: warn.
        let recurrent = [true, true, true, false];
        assert_eq!(dense(4, &recurrent, &[0, 0, 0, 0]), Some(1));
        // Any scheduled block engages QSA.
        assert_eq!(dense(4, &recurrent, &[0, 0, 0, 4]), None);
        // No attention layers at all: nothing runs dense.
        assert_eq!(dense(2, &[true, true], &[0, 0]), None);
        // The tiny fixture (all ratios 0) still parses; the warning does not
        // refuse it.
        let (_dir, gguf) = write_tiny_qwen4exp_gguf(4, 4);
        ModelLoader::parse_config(&gguf, &Architecture::Qwen4Exp).unwrap();
    }

    /// `compress_ratios` is the per-layer QSA block schedule
    /// (`{arch}.attention.compress_ratios`): `0` = dense attention for that
    /// layer, a positive divisor of `attention.indexer.top_k` = QSA with that
    /// block size (HF `validate_architecture`:
    /// `indexer_budget % indexer_compress_ratio == 0`). The key is optional,
    /// so an absent key leaves every layer dense.
    #[test]
    fn qwen4exp_reads_compress_ratios() {
        let (_dir, mut gguf) = write_tiny_qwen4exp_gguf(4, 4);
        gguf.data.metadata.insert(
            "qwen4exp.attention.compress_ratios".to_string(),
            u32_array(&[0, 0, 0, 4]),
        );
        let cfg = ModelLoader::parse_config(&gguf, &Architecture::Qwen4Exp).unwrap();
        let q = cfg.qwen4exp.expect("qwen4exp config");
        assert_eq!(q.compress_ratios, vec![0, 0, 0, 4]);
    }

    #[test]
    fn qwen4exp_absent_compress_ratios_is_all_dense() {
        let (_dir, gguf) = write_tiny_qwen4exp_gguf(4, 4);
        let cfg = ModelLoader::parse_config(&gguf, &Architecture::Qwen4Exp).unwrap();
        let q = cfg.qwen4exp.expect("qwen4exp config");
        assert_eq!(q.compress_ratios, vec![0, 0, 0, 0]);
    }

    /// A present schedule must cover every layer; a short one names a block
    /// size for only some layers, which must not be silently zero-filled.
    #[test]
    fn qwen4exp_rejects_short_compress_ratios() {
        let (_dir, mut gguf) = write_tiny_qwen4exp_gguf(4, 4);
        gguf.data.metadata.insert(
            "qwen4exp.attention.compress_ratios".to_string(),
            u32_array(&[0, 4]),
        );
        match ModelLoader::parse_config(&gguf, &Architecture::Qwen4Exp).unwrap_err() {
            ModelError::InvalidMetadata { key, .. } => {
                assert!(key.ends_with("compress_ratios"), "got key: {key}");
            }
            other => panic!("expected InvalidMetadata, got: {other:?}"),
        }
    }

    /// HF's only bound on a block size is divisibility of the token budget
    /// (`indexer_budget % indexer_compress_ratio == 0`); the fixture's budget
    /// is 512, so 65 is rejected for not dividing it (not for exceeding a
    /// fixed ceiling).
    #[test]
    fn qwen4exp_rejects_compress_ratio_not_dividing_budget() {
        let (_dir, mut gguf) = write_tiny_qwen4exp_gguf(4, 4);
        gguf.data.metadata.insert(
            "qwen4exp.attention.compress_ratios".to_string(),
            u32_array(&[0, 0, 0, 65]),
        );
        match ModelLoader::parse_config(&gguf, &Architecture::Qwen4Exp).unwrap_err() {
            ModelError::InvalidMetadata { key, message } => {
                assert!(key.ends_with("compress_ratios"), "got key: {key}");
                assert!(
                    message.contains("divide the indexer token budget 512"),
                    "got message: {message}"
                );
            }
            other => panic!("expected InvalidMetadata, got: {other:?}"),
        }
    }

    /// The oracle's `get_key_or_arr` accepts a schedule longer than the layer
    /// count and reads the first `n_layer` entries, so a trailing spare entry
    /// is dropped rather than rejected (mirrors the V4 parser's over-long
    /// handling).
    #[test]
    fn qwen4exp_over_long_compress_ratios_is_truncated() {
        let (_dir, mut gguf) = write_tiny_qwen4exp_gguf(4, 4);
        gguf.data.metadata.insert(
            "qwen4exp.attention.compress_ratios".to_string(),
            u32_array(&[0, 0, 4, 0, 99]),
        );
        let cfg = ModelLoader::parse_config(&gguf, &Architecture::Qwen4Exp).unwrap();
        let q = cfg.qwen4exp.expect("qwen4exp config");
        assert_eq!(q.compress_ratios, vec![0, 0, 4, 0]);
    }

    #[test]
    fn qwen4exp_rejects_ple_on_attention_layer() {
        // ple.layers naming a QSA layer is malformed.
        let (_dir, gguf) = write_tiny_qwen4exp_gguf_ple_layer(4, 4, 3);
        let err = ModelLoader::parse_config(&gguf, &Architecture::Qwen4Exp).unwrap_err();
        assert!(
            matches!(err, ModelError::InvalidMetadata { .. }),
            "got {err:?}"
        );
    }

    #[test]
    fn qwen4exp_rejects_zero_indexer_top_k() {
        let (_dir, gguf) = write_tiny_qwen4exp_gguf_zero_topk(4, 4);
        let err = ModelLoader::parse_config(&gguf, &Architecture::Qwen4Exp).unwrap_err();
        assert!(
            matches!(err, ModelError::InvalidMetadata { .. }),
            "got {err:?}"
        );
    }

    /// The layer count sizes several vectors in the parser, so a crafted
    /// `block_count` must be refused before those allocations (CWE-789).
    #[test]
    fn qwen4exp_rejects_over_bound_block_count() {
        use crate::safetensors::qwen4exp::MAX_QWEN4EXP_LAYERS;
        let over = u32::try_from(MAX_QWEN4EXP_LAYERS).unwrap() + 1;
        let (_dir, gguf) = write_tiny_qwen4exp_gguf_raw(over, Some(4), None, 4, (4, 128, 512), &[]);
        match ModelLoader::parse_config(&gguf, &Architecture::Qwen4Exp).unwrap_err() {
            ModelError::InvalidMetadata { key, .. } => {
                assert!(key.ends_with("block_count"), "got key: {key}");
            }
            other => panic!("expected InvalidMetadata, got: {other:?}"),
        }
    }

    /// Each `attention.indexer.*` key reuses the DeepSeek DSA ceiling, so an
    /// over-bound value is `InvalidMetadata` rather than an over-sized
    /// selection.
    #[test]
    fn qwen4exp_rejects_over_bound_indexer_geometry() {
        let over_n_heads = MAX_INDEX_N_HEADS as u32 + 1;
        let over_head_dim = MAX_INDEX_HEAD_DIM as u32 + 1;
        let over_top_k = MAX_INDEX_TOP_K as u32 + 1;
        for (indexer, key) in [
            ((over_n_heads, 128, 512), "attention.indexer.head_count"),
            ((4, over_head_dim, 512), "attention.indexer.key_length"),
            ((4, 128, over_top_k), "attention.indexer.top_k"),
        ] {
            let (_dir, gguf) = write_tiny_qwen4exp_gguf_raw(4, Some(4), None, 4, indexer, &[2]);
            match ModelLoader::parse_config(&gguf, &Architecture::Qwen4Exp).unwrap_err() {
                ModelError::InvalidMetadata { key: k, .. } => {
                    assert!(k.ends_with(key), "expected key ending {key}, got {k}");
                }
                other => panic!("expected InvalidMetadata for {key}, got: {other:?}"),
            }
        }
    }

    /// An explicit schedule wins over `full_attention_interval` even when
    /// the interval would derive a different one (interval 2 here).
    #[test]
    fn qwen4exp_explicit_recurrent_layers_array_wins_over_interval() {
        let (_dir, gguf) =
            write_tiny_qwen4exp_gguf_raw(4, Some(2), Some(&[1, 1, 1, 0]), 4, (4, 128, 512), &[2]);
        let cfg = ModelLoader::parse_config(&gguf, &Architecture::Qwen4Exp).unwrap();
        let q = cfg.qwen4exp.expect("qwen4exp config");
        assert_eq!(q.recurrent_layers, vec![true, true, true, false]);
    }

    #[test]
    fn qwen4exp_rejects_recurrent_layers_wrong_length() {
        let (_dir, gguf) =
            write_tiny_qwen4exp_gguf_raw(4, None, Some(&[1, 0, 1]), 4, (4, 128, 512), &[2]);
        let err = ModelLoader::parse_config(&gguf, &Architecture::Qwen4Exp).unwrap_err();
        assert!(
            matches!(err, ModelError::InvalidMetadata { .. }),
            "got {err:?}"
        );
    }

    #[test]
    fn qwen4exp_rejects_zero_hyper_connection_count() {
        let (_dir, gguf) = write_tiny_qwen4exp_gguf_raw(4, Some(4), None, 0, (4, 128, 512), &[2]);
        let err = ModelLoader::parse_config(&gguf, &Architecture::Qwen4Exp).unwrap_err();
        assert!(
            matches!(err, ModelError::InvalidMetadata { .. }),
            "got {err:?}"
        );
    }

    #[test]
    fn qwen4exp_rejects_zero_hyper_connection_low_rank() {
        let (_dir, mut gguf) = write_tiny_qwen4exp_gguf(4, 4);
        gguf.data.metadata.insert(
            "qwen4exp.hyper_connection.low_rank".to_string(),
            MetadataValue::Uint32(0),
        );
        match ModelLoader::parse_config(&gguf, &Architecture::Qwen4Exp).unwrap_err() {
            ModelError::InvalidMetadata { key, .. } => {
                assert!(key.ends_with("hyper_connection.low_rank"), "got key: {key}");
            }
            other => panic!("expected InvalidMetadata, got: {other:?}"),
        }
    }

    /// `hc_count` multiplies every layer's residual width and `hc_low_rank`
    /// sizes a `[hc * n_embd, low_rank]` bottleneck projection, so both reuse
    /// an anti-absurdity ceiling: an over-bound value is `InvalidMetadata`
    /// naming the key rather than an oversized allocation (CWE-789).
    #[test]
    fn qwen4exp_rejects_over_bound_hyper_connection_geometry() {
        for (suffix, value) in [
            ("hyper_connection.count", MAX_MHC_MULT as u32 + 1),
            ("hyper_connection.low_rank", MAX_HC_LOW_RANK as u32 + 1),
        ] {
            let (_dir, mut gguf) = write_tiny_qwen4exp_gguf(4, 4);
            gguf.data
                .metadata
                .insert(format!("qwen4exp.{suffix}"), MetadataValue::Uint32(value));
            match ModelLoader::parse_config(&gguf, &Architecture::Qwen4Exp).unwrap_err() {
                ModelError::InvalidMetadata { key, .. } => {
                    assert!(
                        key.ends_with(suffix),
                        "expected key ending {suffix}, got {key}"
                    );
                }
                other => panic!("expected InvalidMetadata for {suffix}, got: {other:?}"),
            }
        }
    }

    #[test]
    fn qwen4exp_rejects_out_of_range_ple_layer() {
        let (_dir, mut gguf) = write_tiny_qwen4exp_gguf(4, 4);
        gguf.data
            .metadata
            .insert("qwen4exp.ple.layers".to_string(), u32_array(&[4]));
        match ModelLoader::parse_config(&gguf, &Architecture::Qwen4Exp).unwrap_err() {
            ModelError::InvalidMetadata { key, .. } => {
                assert!(key.ends_with("ple.layers"), "got key: {key}");
            }
            other => panic!("expected InvalidMetadata, got: {other:?}"),
        }
    }

    /// The model holds one set of hash constants, so `ple.layers` may name at
    /// most one layer. Both entries here are recurrent layers, so only the
    /// cardinality check can reject them.
    #[test]
    fn qwen4exp_rejects_multiple_ple_layers() {
        let (_dir, mut gguf) = write_tiny_qwen4exp_gguf(4, 4);
        gguf.data
            .metadata
            .insert("qwen4exp.ple.layers".to_string(), u32_array(&[1, 2]));
        match ModelLoader::parse_config(&gguf, &Architecture::Qwen4Exp).unwrap_err() {
            ModelError::InvalidMetadata { key, .. } => {
                assert!(key.ends_with("ple.layers"), "got key: {key}");
            }
            other => panic!("expected InvalidMetadata, got: {other:?}"),
        }
    }

    /// `full_attention_interval` is optional and defaults to 4, so an absent
    /// schedule derives one-in-four rather than failing load.
    #[test]
    fn qwen4exp_absent_interval_defaults_to_four() {
        let (_dir, gguf) = write_tiny_qwen4exp_gguf_raw(4, None, None, 4, (4, 128, 512), &[2]);
        let cfg = ModelLoader::parse_config(&gguf, &Architecture::Qwen4Exp).unwrap();
        let q = cfg.qwen4exp.expect("qwen4exp config");
        assert_eq!(q.recurrent_layers, vec![true, true, true, false]);
    }

    /// Required hyper-connection and indexer keys absent from the file are
    /// `MissingMetadata` naming the key, not a silent default.
    #[test]
    fn qwen4exp_missing_required_keys_is_missing_metadata() {
        for key in [
            "qwen4exp.hyper_connection.count",
            "qwen4exp.hyper_connection.low_rank",
            "qwen4exp.attention.indexer.head_count",
            "qwen4exp.attention.indexer.key_length",
            "qwen4exp.attention.indexer.top_k",
        ] {
            let (_dir, mut gguf) = write_tiny_qwen4exp_gguf(4, 4);
            gguf.data.metadata.remove(key);
            match ModelLoader::parse_config(&gguf, &Architecture::Qwen4Exp).unwrap_err() {
                ModelError::MissingMetadata(got) => {
                    assert_eq!(got, key, "case {key}");
                }
                other => panic!("case {key}: expected MissingMetadata, got: {other:?}"),
            }
        }
    }

    // ------------------------------------------------------------------
    // PLE geometry
    // ------------------------------------------------------------------

    #[test]
    fn qwen4exp_ple_geometry_is_read() {
        let (_dir, gguf) = write_tiny_qwen4exp_gguf(4, 4);
        let cfg = ModelLoader::parse_config(&gguf, &Architecture::Qwen4Exp).unwrap();
        let q = cfg.qwen4exp.expect("qwen4exp config");
        assert_eq!(q.ple_ngram_size, 3);
        assert_eq!(q.ple_heads_per_ngram, 1);
        assert_eq!(q.ple_conv_kernel, 2);
        assert_eq!(q.ple_eos_token_id, 2);
        assert_eq!(q.ple_head_dim, 32);
        assert_eq!(q.ple_layer_multipliers, vec![1, 2, 3]);
        // Stored at uint64 width, narrowed to the i32 row index.
        assert_eq!(q.ple_head_offsets, vec![0, 4]);
        assert_eq!(q.ple_head_vocab_sizes, vec![4, 4]);
    }

    /// The PLE table is loaded straight from the retained GGUF mapping and
    /// gathered by row, with no whole-table copy.
    #[test]
    fn qwen4exp_ple_table_loads_mmap_backed() {
        use crate::model::qwen4exp::PleTable;
        use std::sync::Arc;
        let (_dir, gguf) = write_tiny_qwen4exp_gguf(4, 4);
        let table = PleTable::from_gguf(Arc::new(gguf), "per_layer_token_embd.weight").unwrap();

        assert_eq!(table.rows(), 8);
        assert_eq!(table.row_width(), 32);
        let mut out = [0.0f32; 32];
        // Row 3 is the `row * 100 + e` pattern: 300..332.
        table.gather(&[3], &mut out).unwrap();
        assert_eq!(out[0], 300.0);
        assert_eq!(out[31], 331.0);
        // A different row, so the range is per-row and not the whole table.
        table.gather(&[0], &mut out).unwrap();
        assert_eq!(out[0], 0.0);
        assert_eq!(out[31], 31.0);
    }

    /// Without `ple.layers` the whole group is inert: no PLE key is required
    /// and every geometry field stays zero/empty.
    #[test]
    fn qwen4exp_ple_absent_leaves_geometry_inert() {
        let (_dir, gguf) = write_tiny_qwen4exp_gguf_raw(4, Some(4), None, 4, (4, 128, 512), &[]);
        let cfg = ModelLoader::parse_config(&gguf, &Architecture::Qwen4Exp).unwrap();
        let q = cfg.qwen4exp.expect("qwen4exp config");
        assert!(!q.ple_layers.iter().any(|p| *p));
        assert_eq!(q.ple_ngram_size, 0);
        assert_eq!(q.ple_heads_per_ngram, 0);
        assert_eq!(q.ple_conv_kernel, 0);
        assert_eq!(q.ple_head_dim, 0);
        assert!(q.ple_layer_multipliers.is_empty());
        assert!(q.ple_head_offsets.is_empty());
        assert!(q.ple_head_vocab_sizes.is_empty());
    }

    /// Every PLE geometry key is required once `ple.layers` names a layer;
    /// an absent key is `MissingMetadata` naming it.
    #[test]
    fn qwen4exp_ple_missing_keys_is_missing_metadata() {
        for key in [
            "qwen4exp.ple.ngram_size",
            "qwen4exp.ple.heads_per_ngram",
            "qwen4exp.ple.conv_kernel",
            "qwen4exp.ple.eos_token_id",
            "qwen4exp.embedding_length_per_layer_input",
            "qwen4exp.ple.layer_multipliers",
            "qwen4exp.ple.head_offsets",
            "qwen4exp.ple.head_vocab_sizes",
        ] {
            let (_dir, mut gguf) = write_tiny_qwen4exp_gguf(4, 4);
            gguf.data.metadata.remove(key);
            match ModelLoader::parse_config(&gguf, &Architecture::Qwen4Exp).unwrap_err() {
                ModelError::MissingMetadata(got) => assert_eq!(got, key, "case {key}"),
                other => panic!("case {key}: expected MissingMetadata, got: {other:?}"),
            }
        }
    }

    /// `layer_multipliers` must span the n-gram, and `head_offsets` /
    /// `head_vocab_sizes` must have one entry per head. A *short* array is
    /// refused.
    #[test]
    fn qwen4exp_ple_rejects_wrong_array_lengths() {
        for (key, value) in [
            ("qwen4exp.ple.layer_multipliers", u32_array(&[1, 2])),
            ("qwen4exp.ple.head_offsets", u64_array(&[0])),
            ("qwen4exp.ple.head_vocab_sizes", u64_array(&[4])),
        ] {
            let (_dir, mut gguf) = write_tiny_qwen4exp_gguf(4, 4);
            gguf.data.metadata.insert(key.to_string(), value);
            match ModelLoader::parse_config(&gguf, &Architecture::Qwen4Exp).unwrap_err() {
                ModelError::InvalidMetadata { key: k, .. } => {
                    assert_eq!(k, key, "wrong key rejected");
                }
                other => panic!("case {key}: expected InvalidMetadata, got: {other:?}"),
            }
        }
    }

    /// Only short arrays are rejected: the hash drops trailing spare entries,
    /// so an over-long array still loads and is truncated to the values the
    /// hash reads.
    #[test]
    fn qwen4exp_ple_accepts_over_long_arrays() {
        let (_dir, mut gguf) = write_tiny_qwen4exp_gguf(4, 4);
        gguf.data.metadata.insert(
            "qwen4exp.ple.layer_multipliers".to_string(),
            u32_array(&[1, 2, 3, 99]),
        );
        gguf.data.metadata.insert(
            "qwen4exp.ple.head_offsets".to_string(),
            u64_array(&[0, 4, 99]),
        );
        gguf.data.metadata.insert(
            "qwen4exp.ple.head_vocab_sizes".to_string(),
            u64_array(&[4, 4, 99]),
        );

        let cfg = ModelLoader::parse_config(&gguf, &Architecture::Qwen4Exp).unwrap();
        let q = cfg.qwen4exp.expect("qwen4exp config");
        assert_eq!(q.ple_layer_multipliers, vec![1, 2, 3]);
        assert_eq!(q.ple_head_offsets, vec![0, 4]);
        assert_eq!(q.ple_head_vocab_sizes, vec![4, 4]);
    }

    /// A zero conv kernel or row width cannot size an allocation; a zero
    /// head vocab cannot take a modulus.
    #[test]
    fn qwen4exp_ple_rejects_zero_geometry() {
        for key in [
            "qwen4exp.ple.conv_kernel",
            "qwen4exp.embedding_length_per_layer_input",
            "qwen4exp.ple.head_vocab_sizes",
        ] {
            let (_dir, mut gguf) = write_tiny_qwen4exp_gguf(4, 4);
            let zero = if key == "qwen4exp.ple.head_vocab_sizes" {
                u64_array(&[4, 0])
            } else {
                MetadataValue::Uint32(0)
            };
            gguf.data.metadata.insert(key.to_string(), zero);
            match ModelLoader::parse_config(&gguf, &Architecture::Qwen4Exp).unwrap_err() {
                ModelError::InvalidMetadata { key: k, .. } => assert_eq!(k, key),
                other => panic!("case {key}: expected InvalidMetadata, got: {other:?}"),
            }
        }
    }

    /// The gather indexes rows as int32, so a head range that cannot fit is
    /// refused rather than truncated.
    #[test]
    fn qwen4exp_ple_rejects_head_range_past_int32() {
        let (_dir, mut gguf) = write_tiny_qwen4exp_gguf(4, 4);
        gguf.data.metadata.insert(
            "qwen4exp.ple.head_offsets".to_string(),
            u64_array(&[0, i32::MAX as u64 + 1]),
        );
        gguf.data.metadata.insert(
            "qwen4exp.ple.head_vocab_sizes".to_string(),
            u64_array(&[4, 4]),
        );
        match ModelLoader::parse_config(&gguf, &Architecture::Qwen4Exp).unwrap_err() {
            ModelError::InvalidMetadata { key, .. } => {
                assert_eq!(key, "qwen4exp.ple.head_offsets");
            }
            other => panic!("expected InvalidMetadata, got: {other:?}"),
        }
    }

    /// The n-gram length and the derived head count are bounded before either
    /// sizes a buffer.
    #[test]
    fn qwen4exp_ple_rejects_out_of_range_ngram_and_heads() {
        let (_dir, mut gguf) = write_tiny_qwen4exp_gguf(4, 4);
        gguf.data.metadata.insert(
            "qwen4exp.ple.ngram_size".to_string(),
            MetadataValue::Uint32(1),
        );
        match ModelLoader::parse_config(&gguf, &Architecture::Qwen4Exp).unwrap_err() {
            ModelError::InvalidMetadata { key, .. } => assert_eq!(key, "qwen4exp.ple.ngram_size"),
            other => panic!("expected InvalidMetadata, got: {other:?}"),
        }

        let (_dir, mut gguf) = write_tiny_qwen4exp_gguf(4, 4);
        gguf.data.metadata.insert(
            "qwen4exp.ple.heads_per_ngram".to_string(),
            MetadataValue::Uint32(MAX_PLE_HEADS as u32),
        );
        match ModelLoader::parse_config(&gguf, &Architecture::Qwen4Exp).unwrap_err() {
            ModelError::InvalidMetadata { key, .. } => {
                assert_eq!(key, "qwen4exp.ple.heads_per_ngram");
            }
            other => panic!("expected InvalidMetadata, got: {other:?}"),
        }
    }
}
