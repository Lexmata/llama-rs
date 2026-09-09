//! Crash recovery for a conversion that takes hours.
//!
//! Resume granularity is one OUTPUT shard, and that is a property of the
//! format rather than a choice: a GGUF writes its header, metadata and
//! tensor-info table up front, with every data offset already fixed, so
//! there is no meaningful point to resume from inside a half-written shard.
//! After a crash at most one output shard is redone.
//!
//! The manifest's other job is to refuse a resume that would produce a
//! corrupt file. If the plan changed between runs -- a different source
//! revision, a different quantization, a different shard cap -- then the
//! shards already on disk were written against a different partition and
//! mixing them with new ones yields a file whose `split.tensors.count` does
//! not match its contents. That is not detectable later, so it is refused
//! here, up front, by comparing a fingerprint of the plan.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::plan::ConversionPlan;
use crate::gguf::GgufError;

/// On-disk record of conversion progress.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub(crate) struct Manifest {
    /// Format version, so a future change can refuse an old file rather
    /// than misread it.
    pub version: u32,
    /// Source repository the plan was built from.
    pub source: String,
    /// Fingerprint of the plan; a resume against a different plan is
    /// refused.
    pub plan_fingerprint: String,
    /// Total output shards this plan produces.
    pub shard_count: usize,
    /// Zero-based output shards fully written and fsynced.
    pub completed: Vec<usize>,
}

pub(crate) const MANIFEST_VERSION: u32 = 1;

impl Manifest {
    pub fn new(source: &str, plan: &ConversionPlan) -> Self {
        Self {
            version: MANIFEST_VERSION,
            source: source.to_string(),
            plan_fingerprint: fingerprint(plan),
            shard_count: plan.shard_count,
            completed: Vec::new(),
        }
    }

    /// Path of the manifest for an output directory.
    pub fn path_for(out_dir: &Path) -> PathBuf {
        out_dir.join("llama-rs-convert.manifest.json")
    }

    /// Load an existing manifest, if one is there.
    ///
    /// A manifest that cannot be parsed is an error rather than a silent
    /// cold start: the shards it describes are still on disk, and starting
    /// over would overwrite them while a human might have wanted to look.
    pub fn load(out_dir: &Path) -> Result<Option<Self>, GgufError> {
        let path = Self::path_for(out_dir);
        if !path.exists() {
            return Ok(None);
        }
        let text = std::fs::read_to_string(&path)?;
        let m: Self = serde_json::from_str(&text).map_err(|e| {
            GgufError::InvalidData(format!(
                "{} is present but unreadable ({e}); refusing to overwrite the shards \
                 it describes -- move it aside to start over",
                path.display()
            ))
        })?;
        if m.version != MANIFEST_VERSION {
            return Err(GgufError::InvalidData(format!(
                "manifest at {} is version {}, this build writes version {}",
                path.display(),
                m.version,
                MANIFEST_VERSION
            )));
        }
        Ok(Some(m))
    }

    /// Check a loaded manifest against the plan this run computed.
    ///
    /// A mismatch means the shards on disk were written against a different
    /// partition. Continuing would interleave them with new ones and produce
    /// a file whose declared tensor count disagrees with its contents --
    /// which nothing downstream can detect.
    pub fn check_resumable(&self, source: &str, plan: &ConversionPlan) -> Result<(), GgufError> {
        if self.source != source {
            return Err(GgufError::InvalidData(format!(
                "manifest was written for {}, this run converts {source}; \
                 use a different output directory",
                self.source
            )));
        }
        let now = fingerprint(plan);
        if self.plan_fingerprint != now {
            return Err(GgufError::InvalidData(format!(
                "the conversion plan changed since the last run (fingerprint {} -> {now}); \
                 the shards already written use the old partition and cannot be mixed \
                 with new ones -- delete the output directory and start over",
                self.plan_fingerprint
            )));
        }
        Ok(())
    }

    pub fn is_complete(&self, shard: usize) -> bool {
        self.completed.contains(&shard)
    }

    /// Record a shard and persist immediately.
    ///
    /// Written through a temporary file and renamed, so a crash during the
    /// write leaves the previous manifest intact rather than a truncated one
    /// that `load` would then refuse.
    pub fn mark_complete(&mut self, shard: usize, out_dir: &Path) -> Result<(), GgufError> {
        if !self.completed.contains(&shard) {
            self.completed.push(shard);
            self.completed.sort_unstable();
        }
        let path = Self::path_for(out_dir);
        let tmp = path.with_extension("json.tmp");
        let text = serde_json::to_string_pretty(self)
            .map_err(|e| GgufError::InvalidData(format!("cannot serialize manifest: {e}")))?;
        std::fs::write(&tmp, text)?;
        std::fs::rename(&tmp, &path)?;
        Ok(())
    }

    pub fn all_done(&self) -> bool {
        (0..self.shard_count).all(|i| self.is_complete(i))
    }
}

/// A stable digest of everything about the plan that affects the output
/// bytes: tensor identity, order, target type, size and shard assignment.
///
/// Deliberately NOT a hash of the source files. Two runs of the same
/// converter over the same checkpoint must agree, but a run with a
/// different quantization or shard cap must not, and the source bytes are
/// identical in both cases.
fn fingerprint(plan: &ConversionPlan) -> String {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    plan.shard_count.hash(&mut h);
    for t in &plan.tensors {
        t.source.name.hash(&mut h);
        t.source.shape.hash(&mut h);
        (t.target as u32).hash(&mut h);
        t.bytes.hash(&mut h);
        t.out_shard.hash(&mut h);
    }
    format!("{:016x}", h.finish())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::convert::plan::{SourceTensor, plan_output_shards};
    use crate::gguf::GgmlType;

    fn plan_of(names: &[&str]) -> ConversionPlan {
        plan_output_shards(
            names
                .iter()
                .map(|n| SourceTensor {
                    name: n.to_string(),
                    dtype: "BF16".into(),
                    shape: vec![256, 4],
                    shard: "in-1".into(),
                })
                .collect(),
            GgmlType::Q4K,
            None,
        )
        .unwrap()
    }

    #[test]
    fn a_fresh_directory_has_no_manifest() {
        let dir = tempfile::TempDir::new().unwrap();
        assert!(Manifest::load(dir.path()).unwrap().is_none());
    }

    #[test]
    fn progress_survives_a_reload() {
        let dir = tempfile::TempDir::new().unwrap();
        let plan = plan_of(&["a", "b"]);
        let mut m = Manifest::new("org/model", &plan);
        m.mark_complete(0, dir.path()).unwrap();

        let loaded = Manifest::load(dir.path()).unwrap().unwrap();
        assert!(loaded.is_complete(0));
        assert!(!loaded.is_complete(1));
        assert_eq!(loaded, m);
    }

    /// The load-bearing safety property. Shards already on disk were written
    /// against the old partition; mixing them with new ones yields a file
    /// whose `split.tensors.count` disagrees with its contents, and nothing
    /// downstream can detect that.
    #[test]
    fn a_changed_plan_refuses_to_resume() {
        let dir = tempfile::TempDir::new().unwrap();
        let original = plan_of(&["a", "b"]);
        let mut m = Manifest::new("org/model", &original);
        m.mark_complete(0, dir.path()).unwrap();

        let loaded = Manifest::load(dir.path()).unwrap().unwrap();
        assert!(loaded.check_resumable("org/model", &original).is_ok());

        // A different tensor set is a different plan.
        let changed = plan_of(&["a", "b", "c"]);
        let err = loaded
            .check_resumable("org/model", &changed)
            .expect_err("a changed plan must not resume");
        assert!(
            err.to_string().contains("plan changed"),
            "error must say why: {err}"
        );
    }

    #[test]
    fn a_different_source_refuses_to_resume() {
        let dir = tempfile::TempDir::new().unwrap();
        let plan = plan_of(&["a"]);
        let mut m = Manifest::new("org/model", &plan);
        m.mark_complete(0, dir.path()).unwrap();

        let loaded = Manifest::load(dir.path()).unwrap().unwrap();
        assert!(loaded.check_resumable("org/other", &plan).is_err());
    }

    /// A quantization change leaves tensor names and shapes identical, so a
    /// fingerprint over names alone would accept it and silently produce a
    /// file with two different quantizations in it.
    #[test]
    fn the_fingerprint_covers_the_target_type() {
        let tensors: Vec<SourceTensor> = ["a", "b"]
            .iter()
            .map(|n| SourceTensor {
                name: n.to_string(),
                dtype: "BF16".into(),
                shape: vec![256, 4],
                shard: "in-1".into(),
            })
            .collect();
        let as_q4 = plan_output_shards(tensors.clone(), GgmlType::Q4K, None).unwrap();
        let as_q8 = plan_output_shards(tensors, GgmlType::Q8_0, None).unwrap();
        assert_ne!(
            fingerprint(&as_q4),
            fingerprint(&as_q8),
            "same tensors at a different quantization must not look resumable"
        );
    }

    /// Two plans holding the same tensors in a different ORDER must not look
    /// resumable. Order determines the shard partition, so mixing shards
    /// written under one ordering with shards written under another produces
    /// a file whose contents do not match its own tensor-info table.
    ///
    /// The property is very likely already true -- `DefaultHasher` is
    /// sequence-sensitive -- but it holds by accident of the implementation
    /// rather than by anything checked. A future "sort the tensors first, for
    /// determinism" cleanup sounds harmless and would silently defeat it.
    #[test]
    fn reordering_tensors_changes_the_fingerprint() {
        let forward = plan_of(&["a", "b"]);
        let mut reversed = forward.clone();
        reversed.tensors.reverse();
        // Same tensors, same targets, same sizes, same shard -- only order.
        assert_eq!(forward.tensors.len(), reversed.tensors.len());
        assert_ne!(
            fingerprint(&forward),
            fingerprint(&reversed),
            "a reordered plan must not be mistaken for a resumable one"
        );
    }

    /// Likewise for shard assignment: the same tensors split differently is a
    /// different output file.
    #[test]
    fn changing_shard_assignment_changes_the_fingerprint() {
        let single = plan_of(&["a", "b"]);
        let mut split = single.clone();
        split.tensors[1].out_shard = 1;
        split.shard_count = 2;
        assert_ne!(fingerprint(&single), fingerprint(&split));
    }

    /// A truncated manifest must not read as "start over": the shards it
    /// describes are still on disk and a cold start would overwrite them.
    #[test]
    fn an_unreadable_manifest_is_an_error_not_a_cold_start() {
        let dir = tempfile::TempDir::new().unwrap();
        std::fs::write(Manifest::path_for(dir.path()), b"{ truncated").unwrap();
        let err = Manifest::load(dir.path()).expect_err("must not silently restart");
        assert!(err.to_string().contains("refusing to overwrite"));
    }

    #[test]
    fn all_done_needs_every_shard() {
        let dir = tempfile::TempDir::new().unwrap();
        let plan = plan_of(&["a", "b", "c"]);
        let mut m = Manifest::new("org/model", &plan);
        assert_eq!(m.shard_count, 1);
        assert!(!m.all_done());
        m.mark_complete(0, dir.path()).unwrap();
        assert!(m.all_done());
    }
}
