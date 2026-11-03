//! Driving a conversion to completion.
//!
//! Split deliberately in two. [`convert_directory`] does the whole
//! conversion against a SafeTensors directory already on disk and touches no
//! network, which is what makes the end-to-end behaviour testable against a
//! fixture instead of a 756 GB download. The hub path is a thin wrapper that
//! fetches one shard at a time into a scratch directory and calls the same
//! core, so the logic that decides what the output contains is exercised by
//! tests rather than only by a multi-hour run.

use std::path::Path;

use super::manifest::Manifest;
use super::metadata::{arch_key_prefix, model_config_to_metadata};
use super::plan::{ConversionPlan, SourceTensor, plan_output_shards};
use crate::gguf::{GgmlType, GgufError, GgufWriter, MetadataValue, split::split_file_name};
use crate::model::ModelSource;
use crate::safetensors::SafeTensorsLoader;
use crate::tokenizer::Tokenizer;

/// Knobs for a conversion.
#[derive(Debug, Clone)]
pub struct ConvertOptions {
    /// Quantization for ordinary 2-D weights. Routers, the MTP head, 1-D
    /// tensors and anything block-misaligned override this -- see
    /// `plan::resolve_target_type`.
    pub target: GgmlType,
    /// Output shard size cap. `None` writes one file.
    pub max_shard_bytes: Option<u64>,
    /// Resume from an existing manifest rather than failing on a
    /// half-populated output directory.
    pub resume: bool,
    /// Worker threads for quantization. `None` uses every core.
    ///
    /// A conversion saturates the machine by default because that is what a
    /// multi-hour batch job should do. This exists for the case where it is
    /// NOT the only thing running -- a conversion sharing a box with an
    /// inference server should not starve it.
    pub threads: Option<usize>,
}

impl Default for ConvertOptions {
    fn default() -> Self {
        Self {
            target: GgmlType::Q4K,
            max_shard_bytes: None,
            resume: true,
            threads: None,
        }
    }
}

/// Run `f` on a pool of `threads` workers, or on the ambient pool if `None`.
///
/// Quantization is the conversion's whole cost, and it parallelizes inside
/// `quantize_from_f32`. Installing the pool HERE rather than plumbing a
/// thread count down to the encoders means the bound applies to every
/// rayon call the conversion makes, present and future, without every
/// intermediate function growing a parameter it does not itself use.
pub(crate) fn with_thread_pool<T>(threads: Option<usize>, f: impl FnOnce() -> T + Send) -> T
where
    T: Send,
{
    match threads {
        // Zero would ask rayon for a pool it cannot build; treat it the same
        // as unset rather than failing a multi-hour job on an off-by-one in
        // someone's shell arithmetic.
        Some(n) if n > 0 => match rayon::ThreadPoolBuilder::new().num_threads(n).build() {
            Ok(pool) => pool.install(f),
            Err(e) => {
                tracing::warn!("could not build a {n}-thread pool ({e}); using all cores");
                f()
            }
        },
        _ => f(),
    }
}

/// What a finished conversion produced.
#[derive(Debug, Clone, PartialEq)]
pub struct ConvertSummary {
    pub shards_written: usize,
    pub shards_skipped: usize,
    pub tensors: usize,
    /// False when the source checkpoint's `model.safetensors.index.json`
    /// could not be put back after the streaming loop narrowed it.
    ///
    /// A field rather than only a stderr warning: the conversion output is
    /// still correct, so the process exits zero, and a line nobody was
    /// watching during a multi-hour run is not enough notice that the INPUT
    /// directory was left modified.
    pub index_restored: bool,
    /// Tensors present in the source that have no GGUF name and were not
    /// written. Reported rather than silently dropped.
    pub unmapped: Vec<String>,
}

/// Metadata for a checkpoint's architecture. Qwen4Exp's geometry is already
/// on `ModelConfig` (built from the HF config by `to_model_config`); only
/// the PLE hash buffers -- not in `config.json` -- are injected here.
/// Everything then goes through the one canonical emitter.
fn architecture_metadata(
    loader: &SafeTensorsLoader,
    arch: &str,
) -> Result<Vec<(String, MetadataValue)>, GgufError> {
    // Qwen4Exp's geometry is already on `ModelConfig` (built from the HF config
    // by `to_model_config`); the only extra is the PLE hash buffers, which are
    // not in `config.json` and are injected here. Everything then goes through
    // the one canonical emitter.
    let mut config = loader.config().clone();
    if config.qwen4exp.is_some() {
        super::qwen4exp::inject_ple(&mut config, loader)?;
    }
    Ok(model_config_to_metadata(&config, arch))
}

/// Convert a local SafeTensors directory to a (possibly split) GGUF.
///
/// `out_path` names the single-file output or, when sharding, the stem the
/// `-NNNNN-of-NNNNN` names are derived from.
pub fn convert_directory(
    src_dir: &Path,
    out_path: &Path,
    opts: &ConvertOptions,
) -> Result<ConvertSummary, GgufError> {
    let loader = SafeTensorsLoader::load(src_dir)
        .map_err(|e| GgufError::InvalidData(format!("cannot open {}: {e}", src_dir.display())))?;

    let internal_names = loader.internal_tensor_names();
    if internal_names.is_empty() {
        return Err(GgufError::InvalidData(format!(
            "{} has no tensors this build knows how to name",
            src_dir.display()
        )));
    }
    // Scale companions (`*_scale_inv` for block-scaled FP8,
    // `*.weight_scale` / `*.weight_scale_2` for NVFP4) are consumed by the
    // dequantization rather than written, so they are expected to have no
    // GGUF name. Reporting them as "not converted" would bury a real
    // omission in tens of thousands of lines of noise. See
    // `safetensors::is_quant_scale_companion` for why the suffixes are
    // anchored on `weight` rather than testing for a bare `_scale`.
    let unmapped: Vec<String> = loader
        .unmapped_tensor_names()
        .into_iter()
        .filter(|n| !crate::safetensors::is_quant_scale_companion(n))
        .filter(|n| !crate::safetensors::qwen4exp::is_metadata_buffer(n))
        .collect();

    // Build the plan from the tensors as they will be WRITTEN (internal
    // names, GGUF shapes), not as the source stores them, so the byte
    // budget the partition is computed against is the output's.
    let mut sources = Vec::with_capacity(internal_names.len());
    for name in &internal_names {
        let t = loader
            .load_tensor(name)
            .map_err(|e| GgufError::InvalidData(format!("{name}: cannot read from source: {e}")))?;
        sources.push(SourceTensor {
            name: name.clone(),
            dtype: format!("{:?}", t.dtype()),
            shape: t.shape().to_vec(),
            shard: src_dir.display().to_string(),
        });
    }
    let plan = plan_output_shards(sources, opts.target, opts.max_shard_bytes)?;

    let out_dir = out_path.parent().unwrap_or(Path::new("."));
    std::fs::create_dir_all(out_dir)?;
    let source_id = src_dir.display().to_string();

    let mut manifest = match Manifest::load(out_dir)? {
        Some(m) if opts.resume => {
            m.check_resumable(&source_id, &plan)?;
            m
        }
        Some(_) => {
            return Err(GgufError::InvalidData(format!(
                "{} already holds a conversion manifest; pass resume, or use an empty \
                 output directory",
                out_dir.display()
            )));
        }
        None => Manifest::new(&source_id, &plan),
    };

    // Architecture + tokenizer metadata. Both go in shard 1 only, which is
    // where `GgufFile::open` reads the canonical copy from.
    let arch = arch_key_prefix(&loader.architecture());
    let mut metadata = architecture_metadata(&loader, arch)?;
    match load_source_tokenizer(src_dir)? {
        Some(tok) => metadata.extend(tok.to_gguf_metadata()),
        None => {
            // Absence is legitimate -- a GGUF without a tokenizer still runs
            // under an external one -- but it is a real limitation of the
            // output, so say so. A tokenizer.json that is PRESENT and
            // unparseable is a different thing entirely and is an error, not
            // this branch; see `load_source_tokenizer`.
            tracing::warn!(
                "{} has no tokenizer.json; the output GGUF will carry no \
                 tokenizer and will need --tokenizer to run",
                src_dir.display()
            );
        }
    }

    let mut written = 0usize;
    let mut skipped = 0usize;
    for shard_idx in 0..plan.shard_count {
        if manifest.is_complete(shard_idx) {
            skipped += 1;
            continue;
        }
        with_thread_pool(opts.threads, || {
            write_shard(&loader, &plan, shard_idx, out_path, &metadata)
        })?;
        manifest.mark_complete(shard_idx, out_dir)?;
        written += 1;
    }

    Ok(ConvertSummary {
        shards_written: written,
        shards_skipped: skipped,
        tensors: plan.tensors.len(),
        unmapped,
        // Local conversion never narrows an index, so there is nothing to
        // restore and nothing that can have failed.
        index_restored: true,
    })
}

/// Convert using a plan the caller already built, writing only `shard_idx`.
///
/// The streaming driver needs this because it holds one input shard at a
/// time: it cannot call [`convert_directory`], which enumerates the whole
/// checkpoint. The plan comes from the header scan, so it describes tensors
/// that are not resident yet -- only the ones for `shard_idx` are touched.
pub(crate) fn write_planned_shard(
    loader: &SafeTensorsLoader,
    plan: &ConversionPlan,
    shard_idx: usize,
    out_path: &Path,
    metadata: &[(String, MetadataValue)],
) -> Result<(), GgufError> {
    write_shard(loader, plan, shard_idx, out_path, metadata)
}

/// Architecture + tokenizer metadata for a checkpoint, for shard 0.
pub(crate) fn checkpoint_metadata(
    loader: &SafeTensorsLoader,
    src_dir: &Path,
) -> Result<Vec<(String, MetadataValue)>, GgufError> {
    let arch = arch_key_prefix(&loader.architecture());
    let mut metadata = architecture_metadata(loader, arch)?;
    match load_source_tokenizer(src_dir)? {
        Some(tok) => metadata.extend(tok.to_gguf_metadata()),
        None => tracing::warn!(
            "{} has no tokenizer.json; the output GGUF will carry no \
             tokenizer and will need --tokenizer to run",
            src_dir.display()
        ),
    }
    Ok(metadata)
}

/// Write one output shard.
///
/// Mirrors `GgufBuilder::write_to_file_split`'s per-shard conventions
/// exactly -- 1-indexed filename, 0-indexed `split.no`, metadata in shard 1
/// only, `split.tensors.count` in every shard -- because the reader
/// validates all of them. It cannot call that function: it consumes `self`
/// and takes every tensor at once, which is the whole thing the converter
/// exists to avoid.
fn write_shard(
    loader: &SafeTensorsLoader,
    plan: &ConversionPlan,
    shard_idx: usize,
    out_path: &Path,
    metadata: &[(String, MetadataValue)],
) -> Result<(), GgufError> {
    let single = plan.shard_count == 1;
    let shard_path = if single {
        out_path.to_path_buf()
    } else {
        let stem = out_path
            .file_stem()
            .and_then(|s| s.to_str())
            .ok_or_else(|| GgufError::InvalidData("output path has no file stem".into()))?;
        let dir = out_path.parent().unwrap_or(Path::new("."));
        dir.join(split_file_name(
            stem,
            (shard_idx + 1) as u32,
            plan.shard_count as u32,
        ))
    };

    let mut writer = GgufWriter::create(&shard_path)?;
    if shard_idx == 0 {
        for (k, v) in metadata {
            writer.add_metadata(k.clone(), v.clone());
        }
    }
    if !single {
        writer.add_u16("split.no", shard_idx as u16);
        writer.add_u16("split.count", plan.shard_count as u16);
        writer.add_metadata(
            "split.tensors.count",
            MetadataValue::Int32(plan.tensors.len() as i32),
        );
    }

    let rope_reorder = super::rope_order::RopeReorderPlan::for_loader(loader);
    for planned in plan.shard(shard_idx) {
        let tensor = loader
            .load_tensor(&planned.source.name)
            .map_err(|e| GgufError::InvalidData(format!("{}: {e}", planned.source.name)))?;
        // Source tensors reach here as F32, BF16 or F16 -- FP8 is dequantized
        // to BF16 by the SafeTensors loader, and F16 checkpoints load as F16
        // -- while the encoders take f32, so widen when needed rather than
        // requiring the loader to have picked F32 (which would quadruple its
        // resident footprint).
        let mut f32_data: Vec<f32> = match tensor.dtype() {
            crate::tensor::DType::F32 => tensor
                .as_f32()
                .map_err(|e| GgufError::InvalidData(format!("{}: {e}", planned.source.name)))?
                .to_vec(),
            crate::tensor::DType::BF16 => tensor
                .data()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| half::bf16::from_le_bytes(*c).to_f32())
                .collect(),
            crate::tensor::DType::F16 => tensor
                .data()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| half::f16::from_le_bytes(*c).to_f32())
                .collect(),
            other => {
                return Err(GgufError::InvalidData(format!(
                    "{}: source dtype {other:?} cannot be requantized; the converter \
                     expects the loader to hand back F32, F16 or BF16",
                    planned.source.name
                )));
            }
        };
        // Store the rotated Q/K dims in the order the GGUF loader will pair
        // them (see `rope_order`).
        rope_reorder.apply(&planned.source.name, tensor.shape(), &mut f32_data)?;
        // F32, F16 and BF16 are storage dtypes, not quantizations, so they
        // are written as raw little-endian elements; `quantize_from_f32`
        // only handles the block-quantized targets.
        let bytes = match planned.target {
            GgmlType::F32 => {
                let mut raw = Vec::with_capacity(f32_data.len() * 4);
                for v in f32_data.iter() {
                    raw.extend_from_slice(&v.to_le_bytes());
                }
                raw
            }
            GgmlType::BF16 => {
                let mut raw = Vec::with_capacity(f32_data.len() * 2);
                for v in f32_data.iter() {
                    raw.extend_from_slice(&half::bf16::from_f32(*v).to_le_bytes());
                }
                raw
            }
            GgmlType::F16 => {
                let mut raw = Vec::with_capacity(f32_data.len() * 2);
                for v in f32_data.iter() {
                    raw.extend_from_slice(&half::f16::from_f32(*v).to_le_bytes());
                }
                raw
            }
            _ => crate::gguf::quantize::quantize_from_f32(&f32_data, planned.target)?,
        };
        // A hard check, not a debug_assert. The planner's byte figure is what
        // `split.tensors.count` and the shard partition were computed from,
        // so a disagreement here means the shard being written does not
        // match the file's own declared layout. Under debug_assert that
        // check disappears in release -- which is the only build a 756 GB
        // conversion ever runs in -- and the result would be a corrupt
        // output nothing downstream detects.
        if bytes.len() as u64 != planned.bytes {
            return Err(GgufError::InvalidData(format!(
                "{}: planner budgeted {} bytes but the {:?} encoder produced {}; the \
                 shard partition was computed from the former, so continuing would \
                 write a file whose layout disagrees with its own metadata",
                planned.source.name,
                planned.bytes,
                planned.target,
                bytes.len()
            )));
        }

        // The LOADED tensor's shape, not the plan's. The plan may have been
        // built from SafeTensors headers, which store `[out, in]`, while the
        // loader swaps 2-D weights to `[in, out]`. Writing the header
        // order would transpose every matrix -- and a transposed tensor loads
        // without complaint and produces garbage.
        writer.add_tensor(crate::gguf::TensorToWrite::new(
            planned.source.name.clone(),
            tensor.shape().iter().map(|d| *d as u64).collect(),
            planned.target,
            bytes,
        ));
    }
    writer.write()
}

/// Load `tokenizer.json` from the source directory.
///
/// `Ok(None)` means the file is absent, which is legitimate. A file that is
/// PRESENT and will not parse is an error: the checkpoint is asserting that
/// it ships a tokenizer, so a parse failure is evidence of a truncated or
/// corrupted download -- likely during a multi-hour transfer -- not of an
/// intentional omission. Downgrading that to a warning would produce a
/// silently tokenizer-less model from a stderr line nobody was watching.
fn load_source_tokenizer(src_dir: &Path) -> Result<Option<Tokenizer>, GgufError> {
    let path = src_dir.join("tokenizer.json");
    if !path.exists() {
        return Ok(None);
    }
    Tokenizer::from_hf_json(&path).map(Some).map_err(|e| {
        GgufError::InvalidData(format!(
            "{} exists but could not be parsed ({e}); the checkpoint ships a \
             tokenizer, so this is probably a truncated or corrupted download \
             rather than an intentional omission",
            path.display()
        ))
    })
}
