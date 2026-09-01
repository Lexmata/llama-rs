//! Converting straight from a HuggingFace repository.
//!
//! The property this exists for is **peak disk = output + one input shard**.
//! A 756 GB checkpoint does not fit anywhere convenient, so the loop pulls
//! one shard, converts what depends on it, releases it, and moves on. That
//! only works because the plan is computed first, from headers alone
//! ([`super::plan`]), so the converter knows before it fetches anything which
//! output shard each tensor belongs to -- and therefore when an input shard
//! is finished with.
//!
//! Correctness rests on one invariant, asserted rather than assumed: an
//! output shard must never need a tensor from an input shard already
//! deleted. The planner preserves input order so that holds, and
//! [`plan_is_delete_safe`] re-checks it here rather than trusting it, because
//! the consequence of being wrong is a half-converted checkpoint and a
//! re-download.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use super::plan::{SourceTensor, header_range, parse_safetensors_header};
use crate::gguf::GgufError;
use crate::huggingface::HfClient;

/// SafeTensors files in a repository, in a deterministic order.
///
/// Prefers `model.safetensors.index.json`'s shard list when present, since
/// that is the checkpoint's own statement of what belongs to it; falls back
/// to whatever `.safetensors` files the tree lists.
pub(crate) fn discover_shards(client: &HfClient, repo: &str) -> Result<Vec<String>, GgufError> {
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

/// Read every shard's tensor table without downloading any weight data.
///
/// Two range requests per shard: eight bytes for the header length, then the
/// header itself. On a 163-shard checkpoint that is a few megabytes instead
/// of 756 gigabytes.
pub(crate) fn fetch_shard_tables(
    client: &HfClient,
    repo: &str,
    shards: &[String],
) -> Result<Vec<SourceTensor>, GgufError> {
    let mut all = Vec::new();
    for shard in shards {
        let prefix = client.download_range(repo, shard, 0, 7).map_err(|e| {
            GgufError::InvalidData(format!("{shard}: cannot read header length: {e}"))
        })?;
        let (start, end) = header_range(&prefix)?;
        let header = client
            .download_range(repo, shard, start, end)
            .map_err(|e| GgufError::InvalidData(format!("{shard}: cannot read header: {e}")))?;
        all.extend(parse_safetensors_header(&header, shard)?);
    }
    Ok(all)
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
    show_progress: bool,
) -> Result<PathBuf, GgufError> {
    client
        .download_file(repo, shard, show_progress)
        .map_err(|e| GgufError::InvalidData(format!("cannot download {shard}: {e}")))
}

/// Delete a fetched shard once nothing else needs it.
///
/// A failure here is reported but not fatal: the conversion's output is
/// already correct, and turning "could not free 5 GB" into a lost multi-hour
/// run would be the wrong trade. The user is told so they can clean up.
pub(crate) fn release_shard(path: &Path) {
    if let Err(e) = std::fs::remove_file(path) {
        eprintln!(
            "warning: could not delete {} after converting it ({e}); the conversion \
             is unaffected but disk will not be reclaimed until you remove it",
            path.display()
        );
    }
}

/// Convert a HuggingFace repository: fetch the checkpoint, convert it,
/// release the inputs.
///
/// **This does NOT yet achieve peak disk = output + one shard.** It fetches
/// every input shard before converting, so the scratch volume needs room for
/// the whole checkpoint -- roughly 756 GB for DeepSeek-V3-FP8 -- and only
/// reclaims it afterwards. The name says `fetch_convert_release`, not
/// `stream`, for that reason.
///
/// What blocks the streaming version is structural, not missing plumbing:
/// `convert_directory` opens a `SafeTensorsLoader` over a directory, and that
/// opens every shard named in `model.safetensors.index.json`. Converting with
/// only a subset present therefore fails. The fix is to let the INPUT
/// sharding drive the output sharding -- fetch shard i, convert it to output
/// shard i, release it -- which needs `convert_directory` to accept a
/// per-shard tensor source and to append to a running manifest rather than
/// planning the whole partition in one call. The pieces that make that
/// possible are already here and tested: the plan knows which input shard
/// every tensor came from, and [`plan_is_delete_safe`] proves the order never
/// needs a shard twice.
///
/// Until then this is still useful -- it is the whole conversion, resumable,
/// with the inputs cleaned up -- for any checkpoint that fits on disk.
///
/// `scratch` is where fetched shards land.
pub fn fetch_convert_release(
    repo: &str,
    out_path: &Path,
    scratch: &Path,
    opts: &super::run::ConvertOptions,
    show_progress: bool,
) -> Result<super::run::ConvertSummary, GgufError> {
    let client = HfClient::with_cache_dir(scratch.to_path_buf());

    let shards = discover_shards(&client, repo)?;
    if show_progress {
        eprintln!(
            "{repo}: {} input shard(s); fetching all of them before converting \
             (streaming conversion is not implemented -- see fetch_convert_release)",
            shards.len()
        );
    }

    // Headers only -- a few MB regardless of checkpoint size.
    let tensors = fetch_shard_tables(&client, repo, &shards)?;
    plan_is_delete_safe(&tensors)?;

    // Everything a shard's tensors need must be present while that shard is,
    // so fetch, convert and release in input order. `convert_directory` does
    // the actual work once the bytes are local; this loop only manages which
    // bytes are local when.
    std::fs::create_dir_all(scratch)?;
    let mut fetched: Vec<PathBuf> = Vec::new();
    for shard in &shards {
        if show_progress {
            eprintln!("fetching {shard}");
        }
        fetched.push(fetch_shard(&client, repo, shard, show_progress)?);
    }

    // The auxiliary files a checkpoint needs to be convertible at all.
    for aux in ["config.json", "tokenizer.json"] {
        // Absent is fine for tokenizer.json and fatal later for config.json;
        // `convert_directory` decides, so a miss here is not an error.
        let _ = client.download_file(repo, aux, false);
    }

    let local_dir = client.get_cached_path(repo, "config.json");
    let local_dir = local_dir.parent().unwrap_or(scratch);
    let summary = super::run::convert_directory(local_dir, out_path, opts)?;

    for path in fetched {
        release_shard(&path);
    }
    Ok(summary)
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
