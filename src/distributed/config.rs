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

    /// The coordinator's OWN copy of the checkpoint (the engine sets it from
    /// its model argument), when it differs from where the shards find it
    /// (`model_path`). Empty: the coordinator opens `model_path` too.
    #[serde(skip)]
    pub coordinator_model_path: String,

    /// Ordered list of shard nodes. May be empty when `[discovery]` lets
    /// shards join this node instead (over mDNS or by IP); joined shards are
    /// appended after any listed here.
    #[serde(default)]
    pub shards: Vec<ShardSpec>,

    /// Let shards join this node (the root) instead of, or as well as, being
    /// listed: the root runs a Join service, advertises it over mDNS, and
    /// shards started with `llama-rs shard --mdns` and/or `--root HOST` join.
    #[serde(default)]
    pub discovery: Option<super::discovery::DiscoveryConfig>,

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

    /// Precision hidden-state activations take on the wire between pipeline
    /// stages: `"f32"` (default, byte-identical to the historical wire),
    /// `"bf16"`, or `"f16"`. Reduced precision halves per-hop bytes at a
    /// bounded, measured accuracy cost. Parsed via [`ClusterConfig::wire_dtype`];
    /// an unrecognized value is a loud error at setup, not a silent F32.
    #[serde(default = "default_wire_dtype")]
    pub wire_dtype: String,

    /// KV-cache quantization for dense shards: `"f32"` (default, unquantized),
    /// `"tq2"`/`"tq3"` (TurboQuant MSE, 2/3-bit), or `"tq2-qjl"`/`"tq3-qjl"`
    /// (TurboQuant prod). Reduces per-sequence KV memory 5–8× at 2–3 bits.
    /// Parsed via [`ClusterConfig::kv_cache_type`]; a shard whose backend
    /// cannot honour the type refuses at Configure. Unknown value = loud error.
    #[serde(default = "default_kv_cache_type")]
    pub kv_cache_type: String,

    /// Parallelism mode: pipeline (default), tensor_parallel, or hybrid
    #[serde(default)]
    pub parallelism: ParallelismMode,

    /// Whether to automatically assign layers based on VRAM (default: false)
    #[serde(default)]
    pub auto_shard: bool,

    /// `[fault_tolerance]`: when present, the shards are health-checked and
    /// a failed one (restarted, or gone and back) is set up again and
    /// swapped into the running pipeline: a streamed cluster re-sends that
    /// stage's layers (built from the checkpoint at recovery time), a
    /// `local_load` one has the shard reload from its own disk.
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

    /// Expert workers for V41 expert-parallel (Plan 3 star). Empty means
    /// pipeline mode (`shards`); non-empty means expert mode and `shards`
    /// must be empty — the two parallelism modes never mix.
    ///
    /// Example TOML:
    /// ```toml
    /// local_experts = [0, 128]
    /// [[expert_workers]]
    /// name = "spark2"
    /// address = "spark2:50052"
    /// expert_start = 128
    /// expert_end = 256
    /// ```
    #[serde(default)]
    pub expert_workers: Vec<ExpertWorkerSpec>,

    /// The coordinator's own expert range (half-open, global ids). Default
    /// `(0, 128)`: spark1 serves experts 0..127 locally while spark2/spark3
    /// serve 128..255/256..383. Together with `expert_workers` the union
    /// must tile `0..n_experts` exactly (see
    /// [`ClusterConfig::validate_expert_partition`]).
    #[serde(default = "default_local_experts")]
    pub local_experts: (u32, u32),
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

fn default_local_experts() -> (u32, u32) {
    (0, 128)
}

fn default_wire_dtype() -> String {
    "f32".to_string()
}

fn default_kv_cache_type() -> String {
    "f32".to_string()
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

/// One expert worker's owned range in a V41 expert-parallel cluster.
///
/// `expert_start..expert_end` is half-open over global expert ids and must
/// match the range the worker was started with (`--experts 128-255` serves
/// `128..256`); the coordinator verifies the handshake report against this
/// spec at connect and refuses mismatches before any dispatch.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExpertWorkerSpec {
    /// Human-readable name for this worker (used in every error).
    pub name: String,

    /// Network address in "host:port" format.
    pub address: String,

    /// First owned expert id (inclusive).
    pub expert_start: u32,

    /// End of owned expert range (exclusive).
    pub expert_end: u32,
}

impl ExpertWorkerSpec {
    /// The owned expert range, half-open, matching `GetCapabilities`
    /// semantics and [`super::expert::RemoteExpert::range`].
    pub fn expert_range(&self) -> Range<u32> {
        self.expert_start..self.expert_end
    }
}

impl Default for ClusterConfig {
    fn default() -> Self {
        Self {
            model_path: String::new(),
            coordinator_model_path: String::new(),
            shards: Vec::new(),
            discovery: None,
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
            expert_workers: Vec::new(),
            local_experts: default_local_experts(),
            wire_dtype: default_wire_dtype(),
            kv_cache_type: default_kv_cache_type(),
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

    /// A cluster spec from the CLI: a TOML path, or
    /// `mdns[:CLUSTER[:N]][,OPTION...]` for a cluster formed entirely by
    /// joining -- this node advertises CLUSTER (default `default`) over mDNS,
    /// accepts by-IP joins on [`super::discovery::DEFAULT_JOIN_PORT`], and
    /// waits for N shards (default: whoever joins before the membership
    /// settles).
    ///
    /// Options (comma-separated, after the cluster part): `local_load` (each
    /// shard loads its layers from its own copy of the model -- required for
    /// qwen4exp), `model_path=PATH` (that copy's path on the shards),
    /// `wire_dtype=f32|f16|bf16`, `secret=env:VAR|file:PATH`, `join_port=N`,
    /// `bind=IP` (the Join service's interface) and `no_mdns` (by-IP joins
    /// only). Options are split at `,`, so a value cannot contain one -- but
    /// a LITERAL `secret=` (dev flag only) takes everything after it, `,`s
    /// included, so it must come last.
    /// Anything a TOML file can say beyond these needs the file.
    ///
    /// An existing file is always read as a file, even one named `mdns...`.
    pub fn from_spec(spec: &str) -> Result<Self, DistributedError> {
        Self::from_spec_in(Path::new("."), spec)
    }

    /// [`Self::from_spec`] with a relative file path taken against `dir`.
    fn from_spec_in(dir: &Path, spec: &str) -> Result<Self, DistributedError> {
        let file = dir.join(spec);
        if file.is_file() {
            // Said out loud when the name is also an `mdns` spec: a stray file
            // called `mdns` must not silently replace discovery.
            if crate::cluster_spec::is_mdns_spec(spec) {
                tracing::warn!(
                    "--distributed {:?}: a file of that name exists, so it is read as the cluster \
                     TOML (not as an mdns spec); rename it, or run elsewhere, for discovery",
                    crate::cluster_spec::redact_cluster_spec(spec)
                );
            }
            return Self::from_file(file);
        }
        let Some(rest) = spec.strip_prefix("mdns") else {
            return Self::from_file(&file);
        };
        // `mdns` alone, `mdns:...` or `mdns,...`; anything else
        // (`mdnsfoo.toml`) is a path.
        let rest = match rest.chars().next() {
            None => "",
            Some(':') => &rest[1..],
            Some(',') => rest,
            Some(_) => return Self::from_file(&file),
        };
        let (head, options) = match rest.split_once(',') {
            Some((h, o)) => (h, Some(o)),
            None => (rest, None),
        };
        let usage = || {
            DistributedError::Config(format!(
                "cluster spec {:?}: want `mdns[:<cluster>[:<shard-count>]][,option...]` \
                 (options: {})",
                crate::cluster_spec::redact_cluster_spec(spec),
                crate::cluster_spec::CLUSTER_SPEC_OPTIONS.join(", ")
            ))
        };
        let mut parts = head.splitn(2, ':');
        let cluster = match parts.next() {
            Some("") | None => super::discovery::DEFAULT_CLUSTER.to_string(),
            Some(n) => n.to_string(),
        };
        let expected_shards = match parts.next() {
            None => 0,
            Some(n) => n.parse::<usize>().map_err(|_| usage())?,
        };
        let mut discovery = super::discovery::DiscoveryConfig {
            cluster,
            expected_shards,
            ..Default::default()
        };
        let mut config = Self::default();
        // The one refusal of an option (redacted: it may be part of a
        // literal secret after a ',').
        let unknown = |option: &str| {
            DistributedError::Config(format!(
                "cluster spec {:?}: option {:?} is not one of {} (options are split at ',', so a \
                 value cannot contain one -- use a cluster TOML for such a path)",
                crate::cluster_spec::redact_cluster_spec(spec),
                crate::cluster_spec::redact_cluster_option(spec, option),
                crate::cluster_spec::CLUSTER_SPEC_OPTIONS.join(", ")
            ))
        };
        // (An empty option -- a trailing or doubled ',' -- is skipped.)
        let pieces: Vec<&str> = options.into_iter().flat_map(|o| o.split(',')).collect();
        for (i, option) in pieces.iter().copied().enumerate() {
            if option.trim().is_empty() {
                continue;
            }
            // A LITERAL secret takes everything after it, ','s included (as
            // the redactor hides everything after it): a fragment of it is
            // never parsed -- or echoed -- as an option.
            if let Some((key, value)) = option.split_once('=')
                && key.trim() == "secret"
                && !value.trim().starts_with("env:")
                && !value.trim().starts_with("file:")
            {
                let mut secret = value.to_string();
                for rest in &pieces[i + 1..] {
                    secret.push(',');
                    secret.push_str(rest);
                }
                let secret = secret.trim();
                if secret.is_empty() {
                    return Err(unknown(option));
                }
                discovery.secret = Some(secret.to_string());
                break;
            }
            let (key, value) = match option.split_once('=') {
                Some((k, v)) => (k.trim(), Some(v.trim())),
                None => (option.trim(), None),
            };
            // The option names are listed once (the redactor reads the same
            // list): a key outside it is refused here, before the match, so
            // an option added below but not to the list cannot be parsed.
            let known = crate::cluster_spec::CLUSTER_SPEC_OPTIONS.contains(&key);
            match (key, value) {
                _ if !known => return Err(unknown(option)),
                ("local_load", None) => config.local_load = true,
                ("no_mdns", None) => discovery.mdns = false,
                ("model_path", Some(v)) if !v.is_empty() => config.model_path = v.to_string(),
                ("wire_dtype", Some(v)) if !v.is_empty() => config.wire_dtype = v.to_string(),
                ("secret", Some(v)) if !v.is_empty() => discovery.secret = Some(v.to_string()),
                ("join_port", Some(v)) => {
                    discovery.join_port = v.parse().map_err(|_| usage())?;
                }
                ("bind", Some(v)) if !v.is_empty() => discovery.bind = v.to_string(),
                // A known name in a form it does not take (a value where
                // none goes, or none where one must).
                _ => return Err(unknown(option)),
            }
        }
        config.discovery = Some(discovery);
        config.validate()?;
        // A typo'd precision fails here, not at the first forward pass.
        config.wire_dtype()?;
        Ok(config)
    }

    /// Whether shards join this node rather than (only) being listed.
    pub fn discovers_shards(&self) -> bool {
        self.discovery.is_some()
    }

    /// Connection timeout as a Duration.
    pub fn connect_timeout(&self) -> Duration {
        Duration::from_secs(self.connect_timeout_secs)
    }

    /// Parse the configured KV-cache quantization type, failing loudly on an
    /// unrecognized value (never a silent F32 — a quantized run the operator
    /// asked for must not become unquantized).
    pub fn kv_cache_type(&self) -> Result<crate::model::KVCacheType, DistributedError> {
        crate::model::KVCacheType::parse_strict(&self.kv_cache_type)
            .map_err(DistributedError::Config)
    }

    /// Parse the configured wire precision for hidden-state activations.
    ///
    /// Accepts `"f32"` (default), `"bf16"`, or `"f16"`, case-insensitively.
    /// An unrecognized value is a loud configuration error rather than a
    /// silent fall back to F32 — the whole point of the setting is to change
    /// numerics deliberately.
    pub fn wire_dtype(&self) -> Result<super::tensor_transfer::WireDtype, DistributedError> {
        use super::tensor_transfer::WireDtype;
        match self.wire_dtype.trim().to_ascii_lowercase().as_str() {
            "" | "f32" => Ok(WireDtype::F32),
            "bf16" | "bfloat16" => Ok(WireDtype::Bf16),
            "f16" | "fp16" | "float16" | "half" => Ok(WireDtype::F16),
            other => Err(DistributedError::Config(format!(
                "unknown wire_dtype {other:?}; expected \"f32\", \"bf16\", or \"f16\""
            ))),
        }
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

    /// The checkpoint the COORDINATOR opens (its head, the layers it
    /// streams): [`Self::coordinator_model_path`] if set, else `model_path`.
    pub fn coordinator_path(&self) -> &str {
        if self.coordinator_model_path.is_empty() {
            &self.model_path
        } else {
            &self.coordinator_model_path
        }
    }

    /// Validate the configuration.
    ///
    /// Structural checks only: pipeline mode keeps the existing shard
    /// rules, expert mode (any `expert_workers`) requires shard-less
    /// config plus non-empty, pairwise-disjoint expert ranges. Full
    /// coverage against the model's expert count needs the checkpoint and
    /// lives in [`ClusterConfig::validate_expert_partition`].
    pub fn validate(&self) -> Result<(), DistributedError> {
        if let Some(fault) = &self.fault_tolerance {
            fault.validate()?;
        }
        if !self.expert_workers.is_empty() {
            if self.discovers_shards() {
                return Err(DistributedError::Config(
                    "[discovery] forms a layer pipeline; expert-parallel mode lists its \
                     expert workers instead"
                        .into(),
                ));
            }
            return self.validate_expert_mode();
        }

        if self.shards.is_empty() && !self.discovers_shards() {
            return Err(DistributedError::Config(
                "cluster must have at least one shard (list them, or add [discovery] so \
                 shards can join)"
                    .into(),
            ));
        }
        if let Some(d) = &self.discovery {
            d.validate()?;
            // Joined shards never carry a layer range, and the planner needs
            // all-or-none; say so now rather than after the discovery wait.
            if let Some(pinned) = self
                .shards
                .iter()
                .find(|s| s.layer_start.is_some() || s.layer_end.is_some())
            {
                return Err(DistributedError::Config(format!(
                    "shard '{}' pins a layer range, but with [discovery] joined shards are \
                     planned automatically and ranges must be all-or-none; drop the \
                     listed shards' layer_start/layer_end",
                    pinned.name
                )));
            }
        }

        // Each stage is known by its shard's name (the health monitor, fault
        // recovery, error messages): two shards of one name would be judged
        // against each other's process -- a healthy stage taken for a
        // restarted one and reloaded over and over.
        let mut names = std::collections::HashSet::new();
        if let Some(twice) = self.shards.iter().find(|s| !names.insert(s.name.as_str())) {
            return Err(DistributedError::Config(format!(
                "two shards are named '{}'; every [[shards]] entry needs a name of its own",
                twice.name
            )));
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

    /// Structural validation for expert-parallel mode: no pipeline shards,
    /// non-empty ranges everywhere, and pairwise-disjoint ownership (local
    /// vs every worker, workers vs each other). Coverage (`union ==
    /// 0..n_experts`) is [`ClusterConfig::validate_expert_partition`]'s
    /// job — it needs the expert count, which this does not have.
    fn validate_expert_mode(&self) -> Result<(), DistributedError> {
        if !self.shards.is_empty() {
            return Err(DistributedError::Config(format!(
                "expert-parallel mode ({} expert worker(s)) takes no pipeline \
                 [[shards]] ({} listed); remove the shards — layer pipelining \
                 and expert-parallel are mutually exclusive",
                self.expert_workers.len(),
                self.shards.len()
            )));
        }
        let (local_start, local_end) = self.local_experts;
        if local_start >= local_end {
            return Err(DistributedError::Config(format!(
                "local_experts {local_start}..{local_end} is empty; the coordinator \
                 must own at least one expert (default 0..128)"
            )));
        }
        for worker in &self.expert_workers {
            if worker.address.is_empty() {
                return Err(DistributedError::Config(format!(
                    "expert worker '{}' has empty address",
                    worker.name
                )));
            }
            if worker.expert_start >= worker.expert_end {
                return Err(DistributedError::Config(format!(
                    "expert worker '{}': expert range {}..{} is empty; a worker \
                     with no experts is a network hop that computes nothing",
                    worker.name, worker.expert_start, worker.expert_end
                )));
            }
        }
        // Pairwise disjoint ownership: sorted by start, no range may reach
        // into the next. The sum of lengths is not enough — two workers
        // both claiming 128..256 would sum correctly while expert 256..
        // went unserved and 128..256 ran twice.
        let mut owned: Vec<(String, u32, u32)> = Vec::with_capacity(self.expert_workers.len() + 1);
        owned.push((
            format!("local_experts {local_start}..{local_end}"),
            local_start,
            local_end,
        ));
        for worker in &self.expert_workers {
            owned.push((
                format!(
                    "expert worker '{}' {}..{}",
                    worker.name, worker.expert_start, worker.expert_end
                ),
                worker.expert_start,
                worker.expert_end,
            ));
        }
        owned.sort_by_key(|(_, start, _)| *start);
        for w in owned.windows(2) {
            if w[1].1 < w[0].2 {
                return Err(DistributedError::Config(format!(
                    "expert ranges overlap ({} vs {}); every expert must have \
                     exactly one owner",
                    w[0].0, w[1].0
                )));
            }
        }
        Ok(())
    }

    /// Validate that the expert ranges tile exactly `0..n_experts`: the
    /// coordinator's `local_experts` plus every worker, sorted by start,
    /// must cover every expert id once and only once.
    ///
    /// `n_experts` comes from the loaded checkpoint (`{arch}.expert_count`
    /// — 384 on the released V41), never a constant: a file with a
    /// different count must fail here, not misroute. Every failure names
    /// the offending range. Runs [`ClusterConfig::validate`] first, so
    /// empty ranges and overlaps are caught with their own messages before
    /// the tiling walk.
    pub fn validate_expert_partition(&self, n_experts: usize) -> Result<(), DistributedError> {
        if self.expert_workers.is_empty() {
            return Err(DistributedError::Config(
                "no expert workers configured; expert-parallel dispatch needs \
                 at least one [[expert_workers]]"
                    .into(),
            ));
        }
        self.validate()?;
        let n = n_experts as u64;
        let (local_start, local_end) = self.local_experts;
        let mut owned: Vec<(String, u64, u64)> = Vec::with_capacity(self.expert_workers.len() + 1);
        owned.push((
            format!("local_experts {local_start}..{local_end}"),
            u64::from(local_start),
            u64::from(local_end),
        ));
        for worker in &self.expert_workers {
            owned.push((
                format!(
                    "expert worker '{}' {}..{}",
                    worker.name, worker.expert_start, worker.expert_end
                ),
                u64::from(worker.expert_start),
                u64::from(worker.expert_end),
            ));
        }
        owned.sort_by_key(|(_, start, _)| *start);
        let mut expected: u64 = 0;
        let mut prev = String::new();
        for (label, start, end) in &owned {
            if *start >= n {
                return Err(DistributedError::Config(format!(
                    "{label}: expert range {start}..{end} starts at or past the \
                     model's {n_experts} experts"
                )));
            }
            if *end > n {
                return Err(DistributedError::Config(format!(
                    "{label}: expert range {start}..{end} runs past the model's \
                     {n_experts} experts"
                )));
            }
            if *start < expected {
                return Err(DistributedError::Config(format!(
                    "expert ranges overlap ({prev} vs {label} {start}..{end}); \
                     every expert must have exactly one owner"
                )));
            }
            if *start > expected {
                return Err(DistributedError::Config(format!(
                    "expert ranges leave a gap: expected a range starting at \
                     {expected}, found {label} {start}..{end}; every expert \
                     must be owned exactly once"
                )));
            }
            expected = *end;
            prev = format!("{label} {start}..{end}");
        }
        if expected != n {
            return Err(DistributedError::Config(format!(
                "expert ranges cover 0..{expected} but the model has {n_experts} \
                 experts; every expert must be owned exactly once"
            )));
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
    /// A literal secret in a `--distributed` spec never reaches an error;
    /// `env:`/`file:` sources (not secrets) still do.
    #[test]
    fn a_literal_secret_in_a_spec_is_redacted() {
        let literal = "a-literal-cluster-secret-0123456789abcdef";
        let e = super::ClusterConfig::from_spec(&format!("mdns:lab:x,secret={literal}"))
            .unwrap_err()
            .to_string();
        assert!(
            !e.contains(literal) && e.contains("secret=<redacted>"),
            "{e}"
        );
        // Everything after a literal secret is the secret (it must come
        // last): a ',' in it splits nothing off as an option.
        let c =
            super::ClusterConfig::from_spec(&format!("mdns:lab,secret={literal},bogus")).unwrap();
        assert_eq!(
            c.discovery.unwrap().secret.as_deref(),
            Some(format!("{literal},bogus").as_str())
        );
        assert_eq!(
            crate::cluster_spec::redact_cluster_spec("mdns:lab,secret=env:X,local_load"),
            "mdns:lab,secret=env:X,local_load"
        );
        // A literal secret containing ',': its tail is hidden too.
        assert_eq!(
            crate::cluster_spec::redact_cluster_spec(
                "mdns:lab,secret=abcdef0123456789abcdef,TAIL-of-it"
            ),
            "mdns:lab,secret=<redacted>"
        );
        // A tail shaped like an option is part of the secret, never parsed
        // (and so never echoed by that option's own error).
        let e = super::ClusterConfig::from_spec("mdns:lab,secret=s3cr3t,wire_dtype=tail-of-it")
            .map(|_| String::new())
            .unwrap_or_else(|e| e.to_string());
        assert!(
            !e.contains("tail-of-it") && !e.contains("wire_dtype"),
            "{e}"
        );
    }

    use super::*;

    /// Every stage is known by its shard's name (monitor, recovery): two
    /// shards of one name are refused.
    #[test]
    fn shard_names_must_be_unique() {
        let shard = |address: &str| ShardSpec {
            name: "gpu".into(),
            address: address.into(),
            layer_start: None,
            layer_end: None,
        };
        let c = ClusterConfig {
            shards: vec![shard("10.0.0.2:50051"), shard("10.0.0.3:50051")],
            ..Default::default()
        };
        let err = c.validate().expect_err("two shards named gpu");
        assert!(err.to_string().contains("'gpu'"), "{err}");
    }

    #[test]
    fn discovery_refuses_listed_shards_that_pin_layers() {
        let mut c = ClusterConfig::from_spec("mdns:lab:2").unwrap();
        c.shards.push(ShardSpec {
            name: "pinned".into(),
            address: "10.0.0.2:50051".into(),
            layer_start: Some(0),
            layer_end: Some(8),
        });
        let err = c
            .validate()
            .expect_err("pinned + discovery must be refused");
        assert!(err.to_string().contains("layer_start"), "{err}");
        c.shards[0].layer_start = None;
        c.shards[0].layer_end = None;
        c.validate().unwrap();
    }

    /// A cluster TOML that happens to be named like a spec is read as the
    /// file it is.
    #[test]
    fn an_existing_file_named_like_a_spec_is_read_as_a_file() {
        // In a scratch directory, not the checkout.
        let dir = tempfile::TempDir::new().unwrap();
        std::fs::write(
            dir.path().join("mdns"),
            "model_path = \"m.gguf\"\n[[shards]]\nname = \"a\"\naddress = \"127.0.0.1:50051\"\n",
        )
        .unwrap();
        let c = ClusterConfig::from_spec_in(dir.path(), "mdns").unwrap();
        assert!(c.discovery.is_none(), "read as a file, not as an mDNS spec");
        assert_eq!(c.shards.len(), 1);
        // Without the file, `mdns` is the spec.
        let other = tempfile::TempDir::new().unwrap();
        let c = ClusterConfig::from_spec_in(other.path(), "mdns").unwrap();
        assert!(c.discovery.is_some());
    }

    #[test]
    fn mdns_specs_parse_cluster_and_count() {
        let c = ClusterConfig::from_spec("mdns").unwrap();
        let d = c.discovery.as_ref().unwrap();
        assert!(c.discovers_shards() && c.shards.is_empty());
        assert_eq!((d.cluster.as_str(), d.expected_shards), ("default", 0));
        assert_eq!(d.join_port, super::super::discovery::DEFAULT_JOIN_PORT);

        let c = ClusterConfig::from_spec("mdns:lab").unwrap();
        assert_eq!(c.discovery.unwrap().cluster, "lab");

        let c = ClusterConfig::from_spec(
            "mdns:lab:2,local_load,model_path=/m/q.gguf,wire_dtype=bf16,secret=file:/s,\
             join_port=6000,bind=10.0.0.1,no_mdns",
        )
        .unwrap();
        assert!(c.local_load);
        assert_eq!(c.model_path, "/m/q.gguf");
        assert_eq!(c.wire_dtype, "bf16");
        let d = c.discovery.as_ref().unwrap();
        assert_eq!(
            (
                d.cluster.as_str(),
                d.expected_shards,
                d.join_port,
                d.bind.as_str(),
                d.mdns
            ),
            ("lab", 2, 6000, "10.0.0.1", false)
        );
        assert_eq!(d.secret.as_deref(), Some("file:/s"));
        let c = ClusterConfig::from_spec("mdns,local_load").unwrap();
        assert!(c.local_load);
        assert_eq!(c.discovery.as_ref().unwrap().cluster, "default");
        assert!(ClusterConfig::from_spec("mdns:lab,local_load=yes").is_err());
        assert!(ClusterConfig::from_spec("mdns:lab,wat").is_err());
        // A comma inside a value splits it: the stray half is named.
        // A trailing or doubled comma is no option.
        assert!(
            ClusterConfig::from_spec("mdns:lab,local_load,")
                .unwrap()
                .local_load
        );
        assert!(
            ClusterConfig::from_spec("mdns,,local_load")
                .unwrap()
                .local_load
        );
        let e = ClusterConfig::from_spec("mdns:lab,model_path=/m/a,b.gguf")
            .unwrap_err()
            .to_string();
        // The stray fragment is not echoed (a bare word may be a pasted
        // secret); the error still says why the option split.
        assert!(e.contains("cannot contain") && !e.contains("b.gguf"), "{e}");
        assert!(ClusterConfig::from_spec("mdns:lab,wire_dtype=f8").is_err());
        assert!(ClusterConfig::from_spec("mdns:lab,bind=not-an-ip").is_err());
        let c = ClusterConfig::from_spec("mdns:lab:3").unwrap();
        assert_eq!(c.discovery.unwrap().expected_shards, 3);

        assert!(ClusterConfig::from_spec("mdns:lab:x").is_err());
        assert!(ClusterConfig::from_spec("mdns:bad name").is_err());
        // Not an mdns spec: treated as a path, which does not exist.
        assert!(ClusterConfig::from_spec("mdnsfoo.toml").is_err());
    }

    #[test]
    fn the_mdns_example_config_is_valid() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/cluster-mdns.toml");
        let c = ClusterConfig::from_file(path).expect("examples/cluster-mdns.toml must load");
        assert!(c.shards.is_empty() && c.discovers_shards());
        assert_eq!(c.discovery.unwrap().expected_shards, 2);
    }

    #[test]
    fn toml_discovery_parses_and_empty_clusters_are_still_refused() {
        let c: ClusterConfig = toml::from_str(
            r#"
            [discovery]
            cluster = "lab"
            expected_shards = 2
            join_port = 6000
            "#,
        )
        .unwrap();
        c.validate().unwrap();
        let d = c.discovery.unwrap();
        assert!(d.mdns && d.expected_shards == 2 && d.cluster == "lab" && d.join_port == 6000);

        let ip_only: ClusterConfig = toml::from_str("[discovery]\nmdns = false\n").unwrap();
        ip_only
            .validate()
            .expect("IP-only joining is a valid cluster");

        let empty: ClusterConfig = toml::from_str("").unwrap();
        assert!(
            empty.validate().is_err(),
            "no shards and no discovery is still refused"
        );
    }

    #[test]
    fn wire_dtype_parses_the_three_precisions_and_defaults_to_f32() {
        use super::super::tensor_transfer::WireDtype;
        let base = ClusterConfig::default();
        // Default field value is "f32".
        assert_eq!(base.wire_dtype().unwrap(), WireDtype::F32);

        let mk = |s: &str| ClusterConfig {
            wire_dtype: s.to_string(),
            ..ClusterConfig::default()
        };
        assert_eq!(mk("f32").wire_dtype().unwrap(), WireDtype::F32);
        assert_eq!(mk("F32").wire_dtype().unwrap(), WireDtype::F32);
        assert_eq!(mk("").wire_dtype().unwrap(), WireDtype::F32);
        assert_eq!(mk("bf16").wire_dtype().unwrap(), WireDtype::Bf16);
        assert_eq!(mk("BF16").wire_dtype().unwrap(), WireDtype::Bf16);
        assert_eq!(mk("f16").wire_dtype().unwrap(), WireDtype::F16);
        assert_eq!(mk("half").wire_dtype().unwrap(), WireDtype::F16);
    }

    #[test]
    fn unknown_wire_dtype_is_a_loud_error_not_a_silent_f32() {
        let cfg = ClusterConfig {
            wire_dtype: "int4".to_string(),
            ..ClusterConfig::default()
        };
        let err = cfg.wire_dtype().unwrap_err();
        assert!(
            err.to_string().contains("int4"),
            "error must name the offending value, got: {err}"
        );
    }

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

    // --- V41 expert-parallel (Plan 3) validation ---

    use super::ExpertWorkerSpec;

    fn expert_worker(name: &str, start: u32, end: u32) -> ExpertWorkerSpec {
        ExpertWorkerSpec {
            name: name.into(),
            address: format!("{name}:50052"),
            expert_start: start,
            expert_end: end,
        }
    }

    /// Expert mode needs no pipeline shards: the coordinator runs the full
    /// non-expert path locally and only experts fan out.
    fn expert_config(local: (u32, u32), remotes: Vec<ExpertWorkerSpec>) -> ClusterConfig {
        ClusterConfig {
            model_path: "model.gguf".into(),
            shards: Vec::new(),
            expert_workers: remotes,
            local_experts: local,
            ..Default::default()
        }
    }

    /// The star partition tiles all 384 V41 experts: coordinator 0..128,
    /// spark2 128..256, spark3 256..384.
    #[test]
    fn expert_partition_covering_384_is_accepted() {
        let config = expert_config(
            (0, 128),
            vec![
                expert_worker("spark2", 128, 256),
                expert_worker("spark3", 256, 384),
            ],
        );
        config.validate().expect("star partition must validate");
        config
            .validate_expert_partition(384)
            .expect("star partition must tile 0..384");
    }

    /// Overlap, gap, out-of-range and empty ranges all fail, and every
    /// error names the offending range (an operator mis-wiring two workers
    /// must see WHICH range is wrong, not just "invalid").
    #[test]
    fn expert_ranges_must_partition_384() {
        // Overlap: spark3 starts inside spark2's range.
        let err = expert_config(
            (0, 128),
            vec![
                expert_worker("spark2", 128, 256),
                expert_worker("spark3", 200, 384),
            ],
        )
        .validate_expert_partition(384)
        .expect_err("overlapping worker ranges must be refused");
        let msg = err.to_string();
        assert!(
            msg.contains("200..384") || msg.contains("200, 384") || msg.contains("200-384"),
            "overlap error must name the offending range, got: {msg}"
        );

        // Gap: experts 200..256 belong to nobody.
        let err = expert_config(
            (0, 128),
            vec![
                expert_worker("spark2", 128, 200),
                expert_worker("spark3", 256, 384),
            ],
        )
        .validate_expert_partition(384)
        .expect_err("a gap between ranges must be refused");
        assert!(
            err.to_string().contains("256..384") || err.to_string().contains("128..200"),
            "gap error must name a range next to the gap, got: {err}"
        );

        // Out-of-range: spark3 runs past the model's 384 experts.
        let err = expert_config(
            (0, 128),
            vec![
                expert_worker("spark2", 128, 256),
                expert_worker("spark3", 256, 400),
            ],
        )
        .validate_expert_partition(384)
        .expect_err("a range past the expert count must be refused");
        assert!(
            err.to_string().contains("256..400"),
            "out-of-range error must name the offending range, got: {err}"
        );

        // Empty: a worker owning no experts.
        let err = expert_config(
            (0, 128),
            vec![
                expert_worker("spark2", 128, 128),
                expert_worker("spark3", 128, 384),
            ],
        )
        .validate_expert_partition(384)
        .expect_err("an empty worker range must be refused");
        assert!(
            err.to_string().contains("128..128"),
            "empty-range error must name the offending range, got: {err}"
        );

        // Short coverage: union stops at 256 of 384.
        let err = expert_config((0, 128), vec![expert_worker("spark2", 128, 256)])
            .validate_expert_partition(384)
            .expect_err("partial coverage must be refused");
        assert!(
            err.to_string().contains("384"),
            "coverage error must name the expert count, got: {err}"
        );
    }

    /// The default coordinator range is 0..128 (the plan's spark1 share).
    #[test]
    fn default_local_experts_cover_low_128() {
        let config = ClusterConfig::default();
        assert_eq!(config.local_experts, (0, 128));
        assert!(config.expert_workers.is_empty());
    }

    /// Pipeline shards and expert workers are mutually exclusive
    /// parallelism modes: a config naming both is refused loudly.
    #[test]
    fn expert_mode_rejects_pipeline_shards() {
        let config = ClusterConfig {
            model_path: "model.gguf".into(),
            shards: vec![manual("a", 0, 16)],
            expert_workers: vec![expert_worker("spark2", 128, 256)],
            local_experts: (0, 128),
            ..Default::default()
        };
        let err = config
            .validate()
            .expect_err("shards + expert_workers must be refused");
        assert!(
            err.to_string().contains("spark2") || err.to_string().contains("shard"),
            "mode-exclusion error must say what collides, got: {err}"
        );
    }

    /// Expert mode with no pipeline shards validates structurally.
    #[test]
    fn expert_mode_needs_no_pipeline_shards() {
        let config = expert_config((0, 128), vec![expert_worker("spark2", 128, 384)]);
        config
            .validate()
            .expect("shard-less expert config must validate");
    }

    /// The cluster TOML carries the star shape: `local_experts` plus one
    /// `[[expert_workers]]` per remote range.
    #[test]
    fn test_toml_parse_expert_workers() {
        let toml_str = r#"
model_path = "model.gguf"
local_experts = [0, 128]

[[expert_workers]]
name = "spark2"
address = "spark2:50052"
expert_start = 128
expert_end = 256

[[expert_workers]]
name = "spark3"
address = "spark3:50053"
expert_start = 256
expert_end = 384
"#;
        let config: ClusterConfig = toml::from_str(toml_str).unwrap();
        assert_eq!(config.local_experts, (0, 128));
        assert_eq!(config.expert_workers.len(), 2);
        assert_eq!(
            config.expert_workers[0].expert_range(),
            128..256,
            "the spec must expose its owned range for the dispatch check"
        );
        config.validate().expect("star TOML must validate");
        config
            .validate_expert_partition(384)
            .expect("star TOML must tile 0..384");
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
