//! Converting straight from a HuggingFace repository.
//!
//! The property this exists for is **peak disk = output + one input shard**.
//! A 756 GB checkpoint does not fit anywhere convenient, so the loop pulls
//! one shard, converts what depends on it, releases it, and moves on. That
//! only works because the plan is computed first, from headers alone
//! (`super::plan`), so the converter knows before it fetches anything which
//! output shard each tensor belongs to -- and therefore when an input shard
//! is finished with.
//!
//! Correctness rests on one invariant, asserted rather than assumed: an
//! output shard must never need a tensor from an input shard already
//! deleted. The planner preserves input order so that holds, and
//! `plan_is_delete_safe` re-checks it here rather than trusting it, because
//! the consequence of being wrong is a half-converted checkpoint and a
//! re-download.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use super::plan::{SourceTensor, header_range, parse_safetensors_header};
use crate::gguf::GgufError;
use crate::huggingface::HfClient;

/// SafeTensors files belonging to a repository, in conversion order.
///
/// Prefers `model.safetensors.index.json`'s shard list, because that is the
/// checkpoint's own statement of what belongs to it. A repo can contain
/// `.safetensors` files that are not part of the base checkpoint at all --
/// an adapter, an alternate-precision variant, a leftover from someone
/// else's conversion -- and treating those as input shards downloads them,
/// header-scans them, and feeds their tensor names to the mapper. At best
/// that is wasted bandwidth; at worst a name collides and another
/// checkpoint's data enters the plan.
///
/// Falls back to listing `.safetensors` in the tree when there is no index,
/// which is how a single-file checkpoint is laid out.
pub(crate) fn discover_shards(client: &HfClient, repo: &str) -> Result<Vec<String>, GgufError> {
    // The index is small; fetching it is far cheaper than being wrong about
    // which multi-gigabyte files to pull.
    if let Ok(path) = client.download_file(repo, "model.safetensors.index.json", false)
        && let Ok(text) = std::fs::read_to_string(&path)
    {
        let named = shards_from_index_json(&text)?;
        if !named.is_empty() {
            return Ok(named);
        }
    }

    let files = client
        .list_files(repo)
        .map_err(|e| GgufError::InvalidData(format!("cannot list {repo}: {e}")))?;

    let mut shards: Vec<String> = files
        .iter()
        .filter(|f| f.is_file())
        .map(|f| f.filename().to_string())
        .filter(|n| n.ends_with(".safetensors"))
        .collect();

    if shards.is_empty() {
        return Err(GgufError::InvalidData(format!(
            "{repo} contains no .safetensors files"
        )));
    }
    // Lexicographic order matches the `-00001-of-000NN` naming these
    // checkpoints use, so it is also load order.
    shards.sort();
    Ok(shards)
}

/// The distinct shard filenames a `model.safetensors.index.json` names.
///
/// Split out from the download so the selection logic is testable without a
/// network, which is the part that can actually be wrong.
pub(crate) fn shards_from_index_json(text: &str) -> Result<Vec<String>, GgufError> {
    let value: serde_json::Value = serde_json::from_str(text).map_err(|e| {
        GgufError::InvalidData(format!("model.safetensors.index.json is malformed: {e}"))
    })?;
    let map = value
        .get("weight_map")
        .and_then(|m| m.as_object())
        .ok_or_else(|| {
            GgufError::InvalidData(
                "model.safetensors.index.json has no weight_map object".to_string(),
            )
        })?;

    let mut shards: Vec<String> = map
        .values()
        .filter_map(|v| v.as_str().map(str::to_string))
        .collect();
    shards.sort();
    shards.dedup();
    Ok(shards)
}

/// Check that no input shard is needed after the loop has moved past it.
///
/// Returns the offending pair rather than a bool so the error can say which
/// tensor breaks the assumption. This is cheap and the alternative is
/// discovering it hours in, with the shard already deleted.
pub(crate) fn plan_is_delete_safe(tensors: &[SourceTensor]) -> Result<(), GgufError> {
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    let mut current: Option<&str> = None;
    for t in tensors {
        match current {
            Some(c) if c == t.shard => {}
            _ => {
                if seen.contains(t.shard.as_str()) {
                    return Err(GgufError::InvalidData(format!(
                        "tensor {} needs input shard {}, which the conversion order \
                         has already finished with; delete-as-you-go would have \
                         removed it",
                        t.name, t.shard
                    )));
                }
                if let Some(c) = current {
                    seen.insert(c);
                }
                current = Some(&t.shard);
            }
        }
    }
    Ok(())
}

/// Input shards a given set of tensors draws from.
pub(crate) fn shards_used(tensors: &[SourceTensor]) -> BTreeSet<String> {
    tensors.iter().map(|t| t.shard.clone()).collect()
}

/// Fetch one shard into the cache and return its local path.
pub(crate) fn fetch_shard(
    client: &HfClient,
    repo: &str,
    shard: &str,
    expect: &crate::huggingface::FileIntegrity,
    show_progress: bool,
) -> Result<PathBuf, GgufError> {
    client
        .download_file_verified(repo, shard, expect, show_progress)
        .map_err(|e| GgufError::InvalidData(format!("cannot download {shard}: {e}")))
}

/// The repository's published size and sha256 for each file, by filename.
///
/// Fetched once and reused, because the listing is one request and the
/// alternative -- asking per shard -- multiplies it by the shard count for no
/// new information.
///
/// A repo whose listing cannot be read is not a failure: verification is
/// skipped and the download proceeds on Content-Length alone, which is the
/// behaviour this replaced. Refusing to convert because a metadata endpoint
/// was unreachable would be worse than the check is valuable.
fn published_integrity(
    client: &HfClient,
    repo: &str,
) -> std::collections::HashMap<String, crate::huggingface::FileIntegrity> {
    match client.list_files(repo) {
        Ok(files) => files
            .iter()
            .filter(|f| f.is_file())
            .map(|f| (f.filename().to_string(), f.integrity()))
            .collect(),
        Err(e) => {
            tracing::warn!(
                "cannot list {repo} ({e}); downloaded shards will be checked \
                 for length only, not content"
            );
            std::collections::HashMap::new()
        }
    }
}

/// Delete a fetched shard once nothing else needs it.
///
/// A failure here is reported but not fatal: the conversion's output is
/// already correct, and turning "could not free 5 GB" into a lost multi-hour
/// run would be the wrong trade. The user is told so they can clean up.
pub(crate) fn release_shard(path: &Path) {
    if let Err(e) = std::fs::remove_file(path) {
        tracing::warn!(
            "could not delete {} after converting it ({e}); the conversion \
             is unaffected but disk will not be reclaimed until you remove it",
            path.display()
        );
    }
}

/// Convert a HuggingFace repository, holding at most one input shard.
///
/// Peak disk is the output plus a single input shard: a 756 GB checkpoint
/// converts on a machine with room for 5 GB of it, which is the entire reason
/// this exists.
///
/// The order is: list the shards, fetch each one's SafeTensors header by
/// range request, plan the whole output from those headers, then walk the
/// shards -- fetch, convert to the matching output shard, delete. Output
/// shards are aligned to input shards so no output shard ever needs two
/// inputs resident at once.
pub fn convert_from_hub(
    repo: &str,
    out_path: &Path,
    scratch: &Path,
    opts: &super::run::ConvertOptions,
    show_progress: bool,
) -> Result<super::run::ConvertSummary, GgufError> {
    let client = HfClient::with_cache_dir(scratch.to_path_buf());
    let shards = discover_shards(&client, repo)?;
    if show_progress {
        tracing::info!("{repo}: {} input shard(s)", shards.len());
    }

    // config.json is required to name tensors; tokenizer.json is optional.
    // Both are small and both must be resident for the whole run.
    client
        .download_file(repo, "config.json", false)
        .map_err(|e| GgufError::InvalidData(format!("{repo}: cannot fetch config.json: {e}")))?;
    let _ = client.download_file(repo, "tokenizer.json", false);

    let work_dir = client.get_cached_path(repo, "config.json");
    let work_dir = work_dir
        .parent()
        .ok_or_else(|| GgufError::InvalidData("scratch path has no parent".into()))?
        .to_path_buf();

    let integrity = published_integrity(&client, repo);
    let source = HubShards {
        client,
        repo: repo.to_string(),
        shards,
        scratch: work_dir,
        progress: show_progress,
        integrity,
    };
    convert_streaming(&source, out_path, opts, repo)
}

/// Where input shards come from, so the streaming loop can be driven from a
/// local directory in tests and from the Hub in production.
///
/// The loop's correctness -- partition, index rewriting, ordering, resume --
/// has nothing to do with HTTP, and testing it against a network would test
/// the network instead.
pub trait ShardSource {
    /// Input shard filenames, in conversion order.
    fn shards(&self) -> &[String];
    /// The directory the loop reads from; also where `index.json` is written.
    fn work_dir(&self) -> &Path;
    /// Make `shard` present in `work_dir`.
    fn ensure_local(&self, shard: &str) -> Result<(), GgufError>;
    /// The shard's SafeTensors header, WITHOUT making it resident.
    ///
    /// Separate from `ensure_local` on purpose: the planning pass needs every
    /// shard's header, and if reading one required downloading it, the whole
    /// checkpoint would be on disk before conversion started -- which is the
    /// bound this design exists to avoid. Over HTTP this is two range
    /// requests; locally it is a short read.
    fn read_header(&self, shard: &str) -> Result<Vec<u8>, GgufError>;
    /// Release `shard` once nothing else needs it.
    fn release(&self, shard: &str);
}

/// Hub-backed source: fetches into a scratch directory, deletes after use.
pub struct HubShards {
    client: HfClient,
    repo: String,
    shards: Vec<String>,
    scratch: PathBuf,
    progress: bool,
    integrity: std::collections::HashMap<String, crate::huggingface::FileIntegrity>,
}

impl ShardSource for HubShards {
    fn shards(&self) -> &[String] {
        &self.shards
    }
    fn work_dir(&self) -> &Path {
        &self.scratch
    }
    fn ensure_local(&self, shard: &str) -> Result<(), GgufError> {
        if self.progress {
            tracing::info!("fetching {shard}");
        }
        let expect = self.integrity.get(shard).cloned().unwrap_or_default();
        fetch_shard(&self.client, &self.repo, shard, &expect, self.progress)?;
        Ok(())
    }
    fn read_header(&self, shard: &str) -> Result<Vec<u8>, GgufError> {
        let prefix = self
            .client
            .download_range(&self.repo, shard, 0, 7)
            .map_err(|e| {
                GgufError::InvalidData(format!("{shard}: cannot read header length: {e}"))
            })?;
        let (start, end) = header_range(&prefix)?;
        self.client
            .download_range(&self.repo, shard, start, end)
            .map_err(|e| GgufError::InvalidData(format!("{shard}: cannot read header: {e}")))
    }
    fn release(&self, shard: &str) {
        release_shard(&self.client.get_cached_path(&self.repo, shard));
    }
}

/// Local source: everything is already present, nothing is deleted.
pub struct LocalShards {
    pub dir: PathBuf,
    pub shards: Vec<String>,
}

impl ShardSource for LocalShards {
    fn shards(&self) -> &[String] {
        &self.shards
    }
    fn work_dir(&self) -> &Path {
        &self.dir
    }
    fn ensure_local(&self, _shard: &str) -> Result<(), GgufError> {
        Ok(())
    }
    fn read_header(&self, shard: &str) -> Result<Vec<u8>, GgufError> {
        read_header_from_file(&self.dir.join(shard))
    }
    fn release(&self, _shard: &str) {}
}

/// Point `model.safetensors.index.json` at exactly one shard.
///
/// This is the mechanism that lets the loop hold a single shard.
/// `SafeTensorsLoader` opens every shard the index names, so with the real
/// index present it would demand the whole checkpoint. Rewriting the index to
/// describe only the resident shard makes the loader see a complete, if
/// small, checkpoint.
///
/// The file being rewritten is a copy in the work directory, never the
/// source: for the Hub path it is a download, and for the local path the
/// original is preserved and restored by [`restore_index`].
fn narrow_index_to(
    work_dir: &Path,
    shard: &str,
    hf_names: &[(String, String)],
) -> Result<(), GgufError> {
    // HuggingFace names, because this file is read by the SafeTensors layer,
    // which has not done any renaming yet.
    let weight_map: serde_json::Map<String, serde_json::Value> = hf_names
        .iter()
        .filter(|(_, s)| s == shard)
        .map(|(n, _)| (n.clone(), serde_json::Value::String(shard.to_string())))
        .collect();
    if weight_map.is_empty() {
        return Err(GgufError::InvalidData(format!(
            "{shard} contributes no tensors; the header scan and the shard list \
             disagree"
        )));
    }
    let index = serde_json::json!({ "weight_map": weight_map });
    std::fs::write(
        work_dir.join("model.safetensors.index.json"),
        serde_json::to_string(&index)
            .map_err(|e| GgufError::InvalidData(format!("cannot build index: {e}")))?,
    )?;
    Ok(())
}

/// Restores the checkpoint's index on drop.
///
/// The loop rewrites `model.safetensors.index.json` in the work directory.
/// On every path that ships today that directory is the throwaway scratch
/// cache, because `convert_from_hub` is the only non-test caller of
/// `convert_streaming` and `LocalShards` is constructed exclusively by
/// tests -- so the immediate blast radius is a cache that would be
/// repopulated on the next run.
///
/// It is still restored on every exit path, for two reasons. `LocalShards`
/// is a public type pointed at a directory this tool is documented to only
/// read from, so the first non-test use of it makes the blast radius the
/// user's own checkpoint. And a scratch directory left with an index
/// narrowed to one shard is a confusing failure for whatever reads it next,
/// even when it is recoverable. Restoring only on the happy path would not
/// do: every step in the loop can fail with `?`.
///
/// A guard rather than a call site, so restoration also survives a panic.
struct IndexGuard<'a> {
    work_dir: &'a Path,
    original: Option<String>,
    /// Set false if restoration fails, so the caller can report it rather
    /// than the failure living only in a stderr line.
    ok: std::rc::Rc<std::cell::Cell<bool>>,
}

impl Drop for IndexGuard<'_> {
    fn drop(&mut self) {
        self.ok
            .set(restore_index(self.work_dir, self.original.as_deref()));
    }
}

/// Restore whatever index was there before, or remove ours if there was none.
fn restore_index(work_dir: &Path, original: Option<&str>) -> bool {
    let path = work_dir.join("model.safetensors.index.json");
    let result = match original {
        Some(text) => std::fs::write(&path, text),
        None => std::fs::remove_file(&path).or(Ok(())),
    };
    if let Err(e) = result {
        tracing::warn!(
            "could not restore {} ({e}); the CONVERSION is unaffected, but \
             the source directory has been left with a narrowed index and needs \
             fixing before anything else reads it",
            path.display()
        );
        return false;
    }
    true
}

/// Convert one input shard at a time, holding at most one resident.
///
/// This is the property the whole converter exists for: peak disk is the
/// output plus a single input shard, so a 756 GB checkpoint converts on a
/// machine with room for 5 GB of it.
///
/// Output shards are aligned to input shards
/// (`super::plan::plan_by_input_shard`) because the alternative -- a
/// byte-cap partition -- can place one output shard's tensors across several
/// inputs, which forces them all to be resident at once.
pub fn convert_streaming(
    source: &dyn ShardSource,
    out_path: &Path,
    opts: &super::run::ConvertOptions,
    source_id: &str,
) -> Result<super::run::ConvertSummary, GgufError> {
    let work_dir = source.work_dir();
    let shards = source.shards().to_vec();

    // Plan from headers, before any weight data exists locally.
    let index_path = work_dir.join("model.safetensors.index.json");
    // `.ok()` here would conflate "there is no index" with "the index could
    // not be read", and the guard's `None` arm DELETES the file rather than
    // restoring it. A partially written index, an EACCES, or invalid UTF-8
    // would therefore destroy a file that was never backed up, and report
    // success. Absence is the only acceptable reason to proceed without a
    // backup.
    let original_index = match std::fs::read_to_string(&index_path) {
        Ok(text) => Some(text),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => {
            return Err(GgufError::InvalidData(format!(
                "cannot read {} ({e}); refusing to narrow an index that cannot \
                 be restored afterwards",
                index_path.display()
            )));
        }
    };

    let raw = read_all_headers(&shards, source)?;

    // Headers give HuggingFace names; everything downstream -- `load_tensor`
    // and the GGUF tensor names themselves -- speaks the internal ones. Map
    // here rather than at write time so the plan, the manifest fingerprint
    // and the output all agree on one naming.
    let hf_index: Vec<(String, String)> = raw
        .iter()
        .map(|t| (t.name.clone(), t.shard.clone()))
        .collect();
    let (tensors, unmappable) = map_to_internal_names(work_dir, raw)?;
    if tensors.is_empty() {
        return Err(GgufError::InvalidData(format!(
            "{} has no tensors this build knows how to name",
            work_dir.display()
        )));
    }
    plan_is_delete_safe(&tensors)?;
    let plan = super::plan::plan_by_input_shard(tensors.clone(), &shards, opts.target)?;

    let out_dir = out_path.parent().unwrap_or(Path::new("."));
    std::fs::create_dir_all(out_dir)?;

    let mut manifest = match super::manifest::Manifest::load(out_dir)? {
        Some(m) if opts.resume => {
            m.check_resumable(source_id, &plan)?;
            m
        }
        Some(_) => {
            return Err(GgufError::InvalidData(format!(
                "{} already holds a conversion manifest; pass resume, or use an \
                 empty output directory",
                out_dir.display()
            )));
        }
        None => super::manifest::Manifest::new(source_id, &plan),
    };

    let mut written = 0usize;
    let mut skipped = 0usize;
    let mut unmapped: Vec<String> = unmappable;
    // Installed before the first narrowing, so the user's index comes back
    // whether the loop finishes, returns early, or unwinds.
    let index_ok = std::rc::Rc::new(std::cell::Cell::new(true));
    let _index_guard = IndexGuard {
        work_dir,
        original: original_index.clone(),
        ok: std::rc::Rc::clone(&index_ok),
    };

    let mut shard_metadata: Vec<(String, crate::gguf::MetadataValue)> = Vec::new();

    // Iterate OUTPUT shards, not physical shard positions.
    // `plan_by_input_shard` closes the gap left by an input shard that
    // contributes no mappable tensors, so after the first such shard the two
    // numberings diverge -- and driving off `enumerate()` then asks for
    // output shard N's tensors while input shard N is resident, which is a
    // different shard. The plan reports the correspondence so the gap logic
    // lives in exactly one place.
    let input_for_output = plan.input_shard_for_output();
    debug_assert_eq!(input_for_output.len(), plan.shard_count);

    for (out_idx, shard) in input_for_output.iter().enumerate() {
        if manifest.is_complete(out_idx) {
            skipped += 1;
            continue;
        }
        source.ensure_local(shard)?;
        narrow_index_to(work_dir, shard, &hf_index)?;

        let loader = crate::safetensors::SafeTensorsLoader::load(work_dir).map_err(|e| {
            GgufError::InvalidData(format!(
                "cannot open {} for {shard}: {e}",
                work_dir.display()
            ))
        })?;

        // Metadata goes into output shard 0 only. It comes from config.json
        // rather than from whichever shard is resident.
        if out_idx == 0 {
            shard_metadata = super::run::checkpoint_metadata(&loader, work_dir)?;
        }

        super::run::with_thread_pool(opts.threads, || {
            super::run::write_planned_shard(&loader, &plan, out_idx, out_path, &shard_metadata)
        })?;
        drop(loader);

        manifest.mark_complete(out_idx, out_dir)?;
        written += 1;
        source.release(shard);
    }

    // Shards that contributed no mappable tensors never entered the loop, so
    // release them too -- leaving them resident defeats the disk bound.
    for shard in &shards {
        if !input_for_output.iter().any(|s| s == shard) {
            source.release(shard);
        }
    }

    // Drop the guard here rather than at end of scope, so its outcome is
    // known before the summary that reports it is built.
    drop(_index_guard);

    unmapped.sort();
    unmapped.dedup();
    Ok(super::run::ConvertSummary {
        shards_written: written,
        shards_skipped: skipped,
        tensors: plan.tensors.len(),
        unmapped,
        index_restored: index_ok.get(),
    })
}

/// Translate header-derived HuggingFace names into internal GGUF names.
///
/// Returns the mapped tensors and the names that have no mapping. The latter
/// are reported rather than dropped silently -- a converter that quietly
/// writes a smaller model than it was given is the failure this whole report
/// exists to catch. Scale companions (`*_scale_inv` for block-scaled FP8,
/// `*.weight_scale` / `*.weight_scale_2` for NVFP4) are excluded because
/// the dequantization consumes them by design.
fn map_to_internal_names(
    work_dir: &Path,
    raw: Vec<SourceTensor>,
) -> Result<(Vec<SourceTensor>, Vec<String>), GgufError> {
    let config_path = work_dir.join("config.json");
    let config_text = std::fs::read_to_string(&config_path).map_err(|e| {
        GgufError::InvalidData(format!("cannot read {}: {e}", config_path.display()))
    })?;
    let hf = crate::model::HfConfig::from_json(&config_text)
        .map_err(|e| GgufError::InvalidData(format!("cannot parse config.json: {e}")))?;
    if hf.architecture() == crate::model::Architecture::Qwen4Exp {
        return Err(GgufError::InvalidData(
            "qwen4exp: the streaming (hub) converter does not expand the two fused \
             sources into their companion tensors; convert a local checkpoint with \
             `llama-rs convert <dir>` instead"
                .into(),
        ));
    }

    let hf_names: Vec<String> = raw.iter().map(|t| t.name.clone()).collect();
    let mapper =
        crate::safetensors::TensorNameMapper::from_tensor_names(&hf_names, hf.architecture());

    let mut mapped = Vec::with_capacity(raw.len());
    let mut unmapped = Vec::new();
    for mut t in raw {
        match mapper.to_internal(&t.name) {
            Some(internal) => {
                t.name = internal.to_string();
                mapped.push(t);
            }
            None => {
                if !crate::safetensors::is_quant_scale_companion(&t.name) {
                    unmapped.push(t.name);
                }
            }
        }
    }
    // The partition depends on order, and the mapping can reorder nothing --
    // but sort within shard for a reproducible plan regardless of header
    // iteration order.
    mapped.sort_by(|a, b| a.shard.cmp(&b.shard).then_with(|| a.name.cmp(&b.name)));
    Ok((mapped, unmapped))
}

/// Read every shard's header, WITHOUT making any shard resident.
///
/// Delegates to `ShardSource::read_header`, which over HTTP is two range
/// requests (the 8-byte length prefix, then the header) and locally is a
/// short file read. Planning needs all of them up front, so if this made
/// shards resident the entire checkpoint would be on disk before conversion
/// started -- the exact bound the streaming path exists to hold. An earlier
/// version of this comment claimed the opposite, that the loop fetches every
/// shard anyway so reading locally is free; collapsing this into an
/// `ensure_local` on the strength of that would silently destroy the
/// one-shard-at-a-time guarantee, which is why the test suite asserts on
/// request ORDER and not just on byte counts.
fn read_all_headers(
    shards: &[String],
    source: &dyn ShardSource,
) -> Result<Vec<SourceTensor>, GgufError> {
    let mut all = Vec::new();
    for shard in shards {
        let header = source.read_header(shard)?;
        all.extend(parse_safetensors_header(&header, shard)?);
    }
    Ok(all)
}

/// Read a SafeTensors header off a local file: the 8-byte length, then that
/// many bytes. Reads only the header, never the tensor data behind it.
pub fn read_header_from_file(path: &Path) -> Result<Vec<u8>, GgufError> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut prefix = [0u8; 8];
    f.read_exact(&mut prefix)?;
    let (start, end) = header_range(&prefix)?;
    let mut header = vec![0u8; (end - start + 1) as usize];
    f.read_exact(&mut header)?;
    Ok(header)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(name: &str, shard: &str) -> SourceTensor {
        SourceTensor {
            name: name.to_string(),
            dtype: "BF16".into(),
            shape: vec![256, 4],
            shard: shard.to_string(),
        }
    }

    /// The index names what belongs to the checkpoint. A repo can hold
    /// `.safetensors` files that are not part of it -- an adapter, an
    /// alternate-precision variant -- and treating those as shards feeds
    /// another checkpoint's tensors into the plan.
    #[test]
    fn the_index_decides_which_files_are_shards() {
        let text = r#"{
            "metadata": {"total_size": 123},
            "weight_map": {
                "a.weight": "model-00001-of-00002.safetensors",
                "b.weight": "model-00002-of-00002.safetensors",
                "c.weight": "model-00001-of-00002.safetensors"
            }
        }"#;
        let got = shards_from_index_json(text).unwrap();
        assert_eq!(
            got,
            vec![
                "model-00001-of-00002.safetensors".to_string(),
                "model-00002-of-00002.safetensors".to_string()
            ],
            "duplicates must collapse and order must be deterministic"
        );
        // An adapter sitting in the same repo is not in the weight_map and
        // must not appear here.
        assert!(!got.iter().any(|s| s.contains("adapter")));
    }

    #[test]
    fn a_malformed_index_is_refused_not_guessed() {
        assert!(shards_from_index_json("not json").is_err());
        assert!(shards_from_index_json(r#"{"no_weight_map": {}}"#).is_err());
        // A present-but-empty weight_map yields nothing, which the caller
        // treats as "fall back to listing" rather than as an error.
        assert_eq!(
            shards_from_index_json(r#"{"weight_map": {}}"#).unwrap(),
            Vec::<String>::new()
        );
    }

    #[test]
    fn a_monotonic_order_is_delete_safe() {
        let ts = vec![t("a", "s1"), t("b", "s1"), t("c", "s2"), t("d", "s3")];
        assert!(plan_is_delete_safe(&ts).is_ok());
    }

    /// The whole reason the check exists: revisiting a shard after moving on
    /// means the loop would have deleted it already.
    #[test]
    fn revisiting_an_earlier_shard_is_refused() {
        let ts = vec![t("a", "s1"), t("b", "s2"), t("c", "s1")];
        let err = plan_is_delete_safe(&ts).expect_err("s1 is revisited after s2");
        let msg = err.to_string();
        assert!(
            msg.contains("s1") && msg.contains('c'),
            "error must name the shard and the tensor: {msg}"
        );
    }

    /// Interleaving within a single shard is fine; only leaving and
    /// returning is not.
    #[test]
    fn consecutive_runs_of_the_same_shard_are_fine() {
        let ts = vec![t("a", "s1"), t("b", "s1"), t("c", "s1")];
        assert!(plan_is_delete_safe(&ts).is_ok());
    }

    #[test]
    fn shards_used_dedupes_and_orders() {
        let ts = vec![t("a", "s2"), t("b", "s1"), t("c", "s2")];
        let used = shards_used(&ts);
        assert_eq!(used.len(), 2);
        assert_eq!(used.iter().next().unwrap(), "s1");
    }
}
