//! Cluster configuration for distributed inference
//!
//! Defines the topology: which shards exist, their network addresses,
//! and how model layers are partitioned across them.

use std::ops::Range;
use std::path::Path;
use std::time::Duration;

use serde::{Deserialize, Serialize};

use super::DistributedError;
use super::tensor_parallel_distributed::ParallelismMode;

/// Configuration for a distributed inference cluster.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClusterConfig {
    /// Path to the GGUF checkpoint AS THE SHARDS SEE IT. With `local_load`
    /// every shard opens this path on its own disk. The coordinator uses the
    /// CLI's model argument for its own copy; when this is empty it falls
    /// back to that argument (same path on every node).
    #[serde(default)]
    pub model_path: String,

    /// Ordered list of shard nodes
    pub shards: Vec<ShardSpec>,

    /// Timeout for initial connection to shards (seconds)
    #[serde(default = "default_connect_timeout")]
    pub connect_timeout_secs: u64,

    /// Timeout for individual RPC requests (seconds). A forward's bound is
    /// this times the rows it carries, capped by `max_forward_timeout_secs`.
    #[serde(default = "default_request_timeout")]
    pub request_timeout_secs: u64,

    /// Ceiling on any single forward's timeout (seconds). Without it a
    /// long prompt's row-scaled bound is hours, and a wedged shard is
    /// indistinguishable from a slow one. Raise it for streamed prefills of
    /// thousands of tokens, where a stage legitimately takes that long.
    #[serde(default = "default_max_forward_timeout")]
    pub max_forward_timeout_secs: u64,

    /// Whether to use GPU on shards when available
    #[serde(default = "default_true")]
    pub use_gpu: bool,

    /// Maximum sequence length override (0 = use model default)
    #[serde(default)]
    pub max_seq_len: usize,

    /// How many sequences each shard keeps KV state for at once. Sequences
    /// pipeline through the stages independently, so throughput grows with
    /// the number in flight up to the number of stages; every extra one
    /// costs a full KV cache per shard. Past the cap the least recently
    /// used sequence is evicted and its next request fails.
    #[serde(default = "default_max_sequences")]
    pub max_sequences: usize,

    /// Parallelism mode: pipeline (default), tensor_parallel, or hybrid
    #[serde(default)]
    pub parallelism: ParallelismMode,

    /// Whether to automatically assign layers based on VRAM (default: false)
    #[serde(default)]
    pub auto_shard: bool,

    /// Fault tolerance configuration
    #[serde(default)]
    pub fault_tolerance: Option<super::fault::FaultConfig>,

    /// Shards load their layers from `model_path` on THEIR OWN disk instead
    /// of receiving tensors from the coordinator.
    ///
    /// This is the only mode that can serve a model larger than the
    /// coordinator's memory, and the only one that carries MoE layers: the
    /// shard builds its range with the same loader a single-node run uses,
    /// so nothing about the layer has to be expressible on the wire. The
    /// checkpoint must be present at `model_path` on every node.
    #[serde(default)]
    pub local_load: bool,

    /// With `local_load`, enable expert-weight streaming on each shard.
    #[serde(default)]
    pub streaming: bool,

    /// With `streaming`, the per-shard expert cache budget in bytes. Required
    /// when `streaming` is set -- the cache has no default size, and both the
    /// coordinator and the shard refuse zero.
    #[serde(default)]
    pub streaming_budget_bytes: u64,

    /// Run DSA sparse attention on GLM-5.2-class shards (default true); the
    /// CLI's `--dsa off` clears it.
    #[serde(default = "default_true")]
    pub dsa_enabled: bool,

    /// Override the DSA top-k (0 = the model's own).
    #[serde(default)]
    pub dsa_top_k: u32,

    /// Ceiling on a single shard's `LoadLocal`, in seconds (default one hour;
    /// 0 = no bound). Loads are minutes of I/O and must not ride the 30 s
    /// request timeout, but a shard stuck on a dead disk must not hang setup
    /// forever either.
    #[serde(default = "default_load_timeout")]
    pub load_timeout_secs: u64,

    /// Full streaming configuration when driven from the CLI; TOML users get
    /// the loader defaults beyond `streaming`/`streaming_budget_bytes`.
    #[serde(skip)]
    pub streaming_config: Option<crate::model::streaming::StreamingConfig>,
}

fn default_connect_timeout() -> u64 {
    10
}

fn default_max_sequences() -> usize {
    4
}

fn default_max_forward_timeout() -> u64 {
    7200
}

fn default_request_timeout() -> u64 {
    30
}

fn default_load_timeout() -> u64 {
    3600
}

fn default_true() -> bool {
    true
}

/// Specification for a single shard node in the cluster.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShardSpec {
    /// Human-readable name for this shard
    pub name: String,

    /// Network address in "host:port" format
    pub address: String,

    /// Layer range assigned to this shard. If not specified,
    /// the coordinator will auto-partition layers evenly.
    #[serde(default)]
    pub layer_start: Option<usize>,

    /// End of layer range (exclusive). Must be set if layer_start is set.
    #[serde(default)]
    pub layer_end: Option<usize>,
}

impl ShardSpec {
    /// Get the manually assigned layer range, if both start and end are set.
    pub fn layer_range(&self) -> Option<Range<usize>> {
        match (self.layer_start, self.layer_end) {
            (Some(start), Some(end)) => Some(start..end),
            _ => None,
        }
    }
}

impl Default for ClusterConfig {
    fn default() -> Self {
        Self {
            model_path: String::new(),
            shards: Vec::new(),
            connect_timeout_secs: default_connect_timeout(),
            request_timeout_secs: default_request_timeout(),
            max_forward_timeout_secs: default_max_forward_timeout(),
            use_gpu: true,
            max_seq_len: 0,
            max_sequences: default_max_sequences(),
            parallelism: ParallelismMode::default(),
            auto_shard: false,
            fault_tolerance: None,
            local_load: false,
            streaming: false,
            streaming_budget_bytes: 0,
            dsa_enabled: true,
            dsa_top_k: 0,
            load_timeout_secs: default_load_timeout(),
            streaming_config: None,
        }
    }
}

impl ClusterConfig {
    /// Load cluster configuration from a TOML file.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, DistributedError> {
        let contents = std::fs::read_to_string(path.as_ref()).map_err(DistributedError::Io)?;
        let config: Self = toml::from_str(&contents).map_err(|e| {
            DistributedError::Config(format!("failed to parse cluster config: {}", e))
        })?;
        config.validate()?;
        Ok(config)
    }

    /// Connection timeout as a Duration.
    pub fn connect_timeout(&self) -> Duration {
        Duration::from_secs(self.connect_timeout_secs)
    }

    /// Request timeout as a Duration.
    /// `None` when unbounded.
    pub fn load_timeout(&self) -> Option<std::time::Duration> {
        (self.load_timeout_secs > 0).then(|| std::time::Duration::from_secs(self.load_timeout_secs))
    }

    pub fn request_timeout(&self) -> Duration {
        Duration::from_secs(self.request_timeout_secs)
    }

    /// Ceiling for a single forward, however many rows it carries.
    pub fn max_forward_timeout(&self) -> Duration {
        Duration::from_secs(self.max_forward_timeout_secs)
    }

    /// Validate the configuration.
    pub fn validate(&self) -> Result<(), DistributedError> {
        if self.shards.is_empty() {
            return Err(DistributedError::Config(
                "cluster must have at least one shard".into(),
            ));
        }

        for shard in &self.shards {
            if shard.address.is_empty() {
                return Err(DistributedError::Config(format!(
                    "shard '{}' has empty address",
                    shard.name
                )));
            }

            // If one of start/end is set, both must be set
            if shard.layer_start.is_some() != shard.layer_end.is_some() {
                return Err(DistributedError::Config(format!(
                    "shard '{}': layer_start and layer_end must both be set or both omitted",
                    shard.name
                )));
            }

            if let (Some(start), Some(end)) = (shard.layer_start, shard.layer_end)
                && start >= end
            {
                return Err(DistributedError::Config(format!(
                    "shard '{}': layer_start ({}) must be less than layer_end ({})",
                    shard.name, start, end
                )));
            }
        }

        Ok(())
    }

    /// Compute layer assignments for all shards.
    ///
    /// If shards have manually assigned ranges, those are used.
    /// Otherwise, layers are partitioned evenly across shards.
    ///
    /// Returns a Vec of `Range<usize>` in the same order as `self.shards`.
    pub fn compute_layer_assignments(
        &self,
        num_layers: usize,
    ) -> Result<Vec<Range<usize>>, DistributedError> {
        let all_manual = self.shards.iter().all(|s| s.layer_range().is_some());
        let all_auto = self.shards.iter().all(|s| s.layer_range().is_none());

        if !all_manual && !all_auto {
            return Err(DistributedError::Config(
                "either all shards must have manual layer assignments or none".into(),
            ));
        }

        if all_manual {
            let ranges: Vec<Range<usize>> = self
                .shards
                .iter()
                .map(|s| s.layer_range().unwrap())
                .collect();

            // Verify complete coverage
            let total_assigned: usize = ranges.iter().map(|r| r.len()).sum();
            if total_assigned != num_layers {
                return Err(DistributedError::LayerMismatch {
                    model_layers: num_layers,
                    assigned_layers: total_assigned,
                });
            }

            // The sum alone does not mean the model is covered. Two shards
            // both assigned `0..16` of a 32-layer model sum to 32 and pass
            // the check above, while layers 16..32 are never sent to anyone
            // and layers 0..16 run twice. The coordinator then filters each
            // shard's layers by range and streams whatever matches, so the
            // result is a silently half-executed model rather than an error.
            //
            // Check actual coverage: sorted by start, the ranges must tile
            // `0..num_layers` exactly.
            // Shard order IS pipeline order: `PipelineExecutor` runs stages in
            // the order the coordinator connected them, which is config
            // order, and never reorders. So an assignment listed out of layer
            // order would run later layers on the raw embedding. Require the
            // ranges to already be sorted rather than sorting a copy for the
            // check and returning the original -- that combination validated
            // coverage while enshrining the wrong execution order.
            if let Some(r) = ranges.iter().find(|r| r.is_empty()) {
                return Err(DistributedError::Config(format!(
                    "manual layer assignment {}..{} is empty; a stage with no layers is a \
                     network hop that computes nothing",
                    r.start, r.end
                )));
            }
            for w in ranges.windows(2) {
                if w[1].start < w[0].start {
                    return Err(DistributedError::Config(format!(
                        "manual layer assignments must be listed in layer order, because \
                         shard order is pipeline order: {}..{} is listed after {}..{}",
                        w[1].start, w[1].end, w[0].start, w[0].end
                    )));
                }
            }
            let mut expected = 0usize;
            for r in &ranges {
                if r.start != expected {
                    return Err(DistributedError::Config(format!(
                        "manual layer assignments do not tile the model: expected a \
                         range starting at {expected}, found {}..{}. Every layer must \
                         be assigned to exactly one shard",
                        r.start, r.end
                    )));
                }
                expected = r.end;
            }
            if expected != num_layers {
                return Err(DistributedError::Config(format!(
                    "manual layer assignments cover 0..{expected} but the model has \
                     {num_layers} layers"
                )));
            }

            return Ok(ranges);
        }

        // Auto-partition: divide layers as evenly as possible
        let n_shards = self.shards.len();
        let base_layers = num_layers / n_shards;
        let remainder = num_layers % n_shards;

        let mut assignments = Vec::with_capacity(n_shards);
        let mut offset = 0;

        for i in 0..n_shards {
            let count = base_layers + if i < remainder { 1 } else { 0 };
            assignments.push(offset..offset + count);
            offset += count;
        }

        Ok(assignments)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_shard(name: &str, addr: &str) -> ShardSpec {
        ShardSpec {
            name: name.into(),
            address: addr.into(),
            layer_start: None,
            layer_end: None,
        }
    }

    fn manual(name: &str, start: usize, end: usize) -> ShardSpec {
        ShardSpec {
            name: name.into(),
            address: format!("{name}:50051"),
            layer_start: Some(start),
            layer_end: Some(end),
        }
    }

    /// Overlapping manual ranges must be refused.
    ///
    /// The sum check alone passes here -- two 16-layer ranges over a 32-layer
    /// model total 32 -- while layers 16..32 are assigned to nobody and 0..16
    /// run twice. The coordinator filters each shard's layers by its range and
    /// streams the matches, so this produces a silently half-executed model
    /// rather than any error.
    #[test]
    fn overlapping_manual_ranges_are_refused_despite_summing_correctly() {
        let config = ClusterConfig {
            model_path: "model.gguf".into(),
            shards: vec![manual("a", 0, 16), manual("b", 0, 16)],
            ..Default::default()
        };
        let err = config
            .compute_layer_assignments(32)
            .expect_err("overlapping ranges must not be accepted");
        let msg = err.to_string();
        assert!(
            msg.contains("tile") || msg.contains("cover"),
            "the error must say the assignments do not cover the model: {msg}"
        );
    }

    /// An empty range sums and tiles correctly and must still be refused.
    #[test]
    fn an_empty_manual_range_is_refused() {
        let config = ClusterConfig {
            model_path: "model.gguf".into(),
            shards: vec![manual("a", 0, 0), manual("b", 0, 32)],
            ..Default::default()
        };
        let err = config
            .compute_layer_assignments(32)
            .expect_err("0..0 must be refused");
        assert!(err.to_string().contains("empty"), "{err}");
    }

    /// A gap between ranges is the same failure with the opposite sign.
    #[test]
    fn a_gap_between_manual_ranges_is_refused() {
        let config = ClusterConfig {
            model_path: "model.gguf".into(),
            // 0..8 and 16..40 sum to 32, but 8..16 is assigned to nobody.
            shards: vec![manual("a", 0, 8), manual("b", 16, 40)],
            ..Default::default()
        };
        assert!(config.compute_layer_assignments(32).is_err());
    }

    /// Contiguous, in-order manual ranges must still work.
    #[test]
    fn manual_ranges_that_tile_the_model_are_accepted() {
        let config = ClusterConfig {
            model_path: "model.gguf".into(),
            shards: vec![manual("a", 0, 10), manual("b", 10, 32)],
            ..Default::default()
        };
        assert_eq!(
            config.compute_layer_assignments(32).unwrap(),
            vec![0..10, 10..32]
        );
    }

    /// Out-of-order ranges are refused, not reordered. `PipelineExecutor` runs
    /// stages in config order and never sorts them, so accepting `[10..32,
    /// 0..10]` -- which an earlier version of this test asserted -- ran layers
    /// 10..32 on the raw embedding and 0..10 on their output, with no error.
    #[test]
    fn manual_ranges_given_out_of_order_are_refused() {
        let config = ClusterConfig {
            model_path: "model.gguf".into(),
            shards: vec![manual("b", 10, 32), manual("a", 0, 10)],
            ..Default::default()
        };
        let err = config
            .compute_layer_assignments(32)
            .expect_err("shard order is pipeline order; out-of-order ranges must be refused");
        assert!(err.to_string().contains("layer order"), "{err}");
    }

    #[test]
    fn test_auto_partition_even() {
        let config = ClusterConfig {
            model_path: "model.gguf".into(),
            shards: vec![
                test_shard("a", "host1:50051"),
                test_shard("b", "host2:50051"),
            ],
            ..Default::default()
        };

        let assignments = config.compute_layer_assignments(32).unwrap();
        assert_eq!(assignments, vec![0..16, 16..32]);
    }

    #[test]
    fn test_auto_partition_uneven() {
        let config = ClusterConfig {
            model_path: "model.gguf".into(),
            shards: vec![
                test_shard("a", "h1:50051"),
                test_shard("b", "h2:50051"),
                test_shard("c", "h3:50051"),
            ],
            ..Default::default()
        };

        let assignments = config.compute_layer_assignments(10).unwrap();
        assert_eq!(assignments, vec![0..4, 4..7, 7..10]);
    }

    #[test]
    fn test_manual_partition() {
        let config = ClusterConfig {
            model_path: "model.gguf".into(),
            shards: vec![
                ShardSpec {
                    name: "a".into(),
                    address: "h1:50051".into(),
                    layer_start: Some(0),
                    layer_end: Some(10),
                },
                ShardSpec {
                    name: "b".into(),
                    address: "h2:50051".into(),
                    layer_start: Some(10),
                    layer_end: Some(32),
                },
            ],
            ..Default::default()
        };

        let assignments = config.compute_layer_assignments(32).unwrap();
        assert_eq!(assignments, vec![0..10, 10..32]);
    }

    #[test]
    fn test_manual_partition_mismatch() {
        let config = ClusterConfig {
            model_path: "model.gguf".into(),
            shards: vec![ShardSpec {
                name: "a".into(),
                address: "h1:50051".into(),
                layer_start: Some(0),
                layer_end: Some(10),
            }],
            ..Default::default()
        };

        let result = config.compute_layer_assignments(32);
        assert!(result.is_err());
    }

    #[test]
    fn test_validate_empty_shards() {
        let config = ClusterConfig {
            model_path: "model.gguf".into(),
            ..Default::default()
        };
        assert!(config.validate().is_err());
    }

    #[test]
    fn test_toml_parse() {
        let toml_str = r#"
model_path = "model.gguf"
connect_timeout_secs = 15

[[shards]]
name = "gpu1"
address = "192.168.1.10:50051"

[[shards]]
name = "gpu2"
address = "192.168.1.11:50051"
"#;
        let config: ClusterConfig = toml::from_str(toml_str).unwrap();
        assert_eq!(config.shards.len(), 2);
        assert_eq!(config.connect_timeout_secs, 15);
        assert_eq!(config.request_timeout_secs, 30); // default
    }
}
