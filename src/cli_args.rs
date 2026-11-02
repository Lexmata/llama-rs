//! Flag groups shared by the binaries.
//!
//! `llama-rs run` and `llama-rs-server` must express the same thing when they
//! drive a cluster: the same `--distributed`, the same GPU/context/DSA
//! switches, and the same ten streaming knobs, parsed and validated the same
//! way. They used to be declared and folded into an [`EngineConfig`] inside
//! `main.rs`'s `Run` arm, so the server could only have got them by copying
//! that block -- and the copy would drift on the first flag added to either
//! side. Declaring them once as `clap` [`Args`] groups and folding them in
//! once here means both binaries take the same flags by construction.

use clap::{Args, ValueEnum};

use crate::engine::EngineConfig;
use crate::model::streaming::{StreamingConfig, available_ram_bytes, streaming_config_from_flags};

/// `--dsa on|off` toggle. A `ValueEnum` (rather than a free-form `String`)
/// so the parser rejects unrecognized values — a mistyped `--dsa of` errors
/// instead of silently enabling DSA.
#[derive(Copy, Clone, PartialEq, Eq, Debug, Default, ValueEnum)]
pub enum DsaToggle {
    #[default]
    On,
    Off,
}

impl std::fmt::Display for DsaToggle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::On => "on",
            Self::Off => "off",
        })
    }
}

/// The MoE expert-streaming knobs, exactly as both binaries accept them.
#[derive(Args, Debug, Clone)]
pub struct StreamingArgs {
    /// Stream MoE expert weights from disk instead of loading them into RAM
    /// (for models larger than RAM). Opt-in; see docs.
    #[arg(long, default_value_t = false)]
    pub streaming: bool,

    /// RAM budget for the streaming expert cache: "50%", "24G", "512M", or bytes.
    /// Default: 50% of available RAM.
    #[arg(long, value_name = "SIZE")]
    pub streaming_budget: Option<String>,

    /// Threads reading streamed experts: the size of the demand-read I/O
    /// pool and, with --streaming-prefetch on, of the prefetch loader pool
    /// and its I/O pool (up to 3× this many threads; they mostly wait on
    /// the disk).
    #[arg(long, default_value_t = 8)]
    pub streaming_io_threads: usize,

    /// Streaming cache mode: "lru" (default) or "off" (zero-copy debug mode).
    #[arg(long, default_value = "lru")]
    pub streaming_cache: String,

    /// Requantize cached expert weights to shrink resident cache footprint.
    /// Only "q8_0" is supported; requires --streaming-cache lru (default: off).
    #[arg(long, value_name = "MODE")]
    pub streaming_requant: Option<String>,

    /// Path to the expert-usage learning cache, or "off" to disable
    /// persistence. Default: `<model>.llrs-usage` next to the model.
    #[arg(long, value_name = "PATH|off")]
    pub streaming_usage_file: Option<String>,

    /// RAM budget for pinning "hot" experts predicted from the usage
    /// file: "50%", "24G", "512M", or bytes. Default: streaming budget
    /// minus working-set headroom when a usage file exists.
    #[arg(long, value_name = "SIZE")]
    pub streaming_pin_budget: Option<String>,

    /// Re-pin this many experts per generation step based on updated
    /// usage stats (default: 0, off).
    #[arg(long, default_value_t = 0)]
    pub streaming_repin: usize,

    /// Prefetch mode: off | deferred (background-fetch the routed union
    /// during multi-token prefill; no effect on decode) | lookahead (also
    /// speculatively fetch the next layer's predicted experts,
    /// experimental).
    #[arg(long, default_value = "off")]
    pub streaming_prefetch: String,

    /// VRAM budget for the CUDA expert cache: "18G", "512M", or bytes. Used
    /// with --gpu: by the DeepSeek/V4 fused paths with --streaming, and as
    /// the cap on the general CUDA engine's (Qwen3-MoE/Qwen3Next) routed-
    /// expert cache (those architectures refuse --gpu --streaming, so it
    /// applies without --streaming); the DeepSeek-V4.1 hybrid engine has no
    /// VRAM expert cache and ignores it. Default: three quarters of the VRAM
    /// free once the model is loaded plus what the cache holds (after 1 GiB
    /// of headroom), re-derived at each new sequence, at most 12 GiB on the
    /// DeepSeek/V4 paths. `llama-rs run` only: a local llama-rs-server
    /// always uses the default (the server accepts the flag only with
    /// --distributed, where shards apply it).
    #[arg(long, value_name = "SIZE")]
    pub streaming_vram_budget: Option<String>,
}

impl Default for StreamingArgs {
    /// The same values `clap` would produce for an empty command line, so a
    /// library caller and a bare invocation agree.
    fn default() -> Self {
        Self {
            streaming: false,
            streaming_budget: None,
            streaming_io_threads: 8,
            streaming_cache: "lru".to_string(),
            streaming_requant: None,
            streaming_usage_file: None,
            streaming_pin_budget: None,
            streaming_repin: 0,
            streaming_prefetch: "off".to_string(),
            streaming_vram_budget: None,
        }
    }
}

impl StreamingArgs {
    /// Whether the operator asked for streaming at all. The remaining knobs
    /// only describe *how* to stream, so this is the one flag a caller that
    /// cannot stream has to reject.
    pub fn is_enabled(&self) -> bool {
        self.streaming
    }

    /// Build a [`StreamingConfig`] from these flags.
    ///
    /// `model_path` supplies the default usage-file location, which the
    /// config builder cannot derive because it never sees the path.
    pub fn resolve(&self, model_path: &str) -> Result<StreamingConfig, String> {
        let mut cfg = streaming_config_from_flags(
            self.streaming,
            self.streaming_budget.as_deref(),
            self.streaming_io_threads,
            &self.streaming_cache,
            self.streaming_requant.as_deref(),
            self.streaming_usage_file.as_deref(),
            self.streaming_pin_budget.as_deref(),
            self.streaming_repin,
            &self.streaming_prefetch,
            self.streaming_vram_budget.as_deref(),
            available_ram_bytes(),
        )?;
        // The config builder doesn't know the model path, so the default
        // usage-file location (derived from it) is filled in here — but only
        // when the flag wasn't explicitly "off".
        if cfg.enabled
            && cfg.usage_file.is_none()
            && self.streaming_usage_file.as_deref() != Some("off")
        {
            cfg.usage_file = Some(default_usage_file(model_path));
        }
        Ok(cfg)
    }
}

/// `<model>.llrs-usage` next to the checkpoint, or `llrs-usage` inside it
/// when the checkpoint is a directory.
fn default_usage_file(model_path: &str) -> std::path::PathBuf {
    let model_path_buf = std::path::Path::new(model_path);
    if model_path_buf.is_dir() {
        return model_path_buf.join("llrs-usage");
    }
    let stem = model_path_buf
        .file_stem()
        .map(std::ffi::OsStr::to_os_string)
        .unwrap_or_else(|| model_path_buf.as_os_str().to_os_string());
    let mut file_name = stem;
    file_name.push(".llrs-usage");
    model_path_buf
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(|p| p.join(&file_name))
        .unwrap_or_else(|| std::path::PathBuf::from(&file_name))
}

/// Cluster selection plus every knob that has to reach the shards with it.
///
/// `--gpu`, `--ctx-len`, `--dsa` and `--dsa-topk` are not distributed-only
/// flags -- they mean the same thing on a single node -- but they are the
/// ones a distributed run must forward, so they live in the group both
/// binaries flatten rather than being declared twice.
///
/// `Default` is derived: every field's `clap` default is its type's default
/// now that `dsa` is an `Option`, and `StreamingArgs`'s own hand-written
/// `Default` (which does have to state clap's values) is what the derive
/// calls. `streaming_defaults_match_clap_defaults` guards the pairing.
#[derive(Args, Debug, Clone, Default)]
pub struct DistributedArgs {
    /// Run pipeline-parallel across the shards in this cluster TOML.
    /// MODEL is the checkpoint on this node; with `local_load = true`
    /// in the TOML, every shard reads its own copy at the same path.
    #[arg(long, value_name = "CLUSTER_TOML")]
    pub distributed: Option<String>,

    /// Use GPU acceleration (CUDA)
    #[arg(long)]
    pub gpu: bool,

    /// Max context length for KV cache (reduces VRAM usage)
    #[arg(long)]
    pub ctx_len: Option<usize>,

    /// Enable/disable DSA (DeepSeek Sparse Attention) sparse selection
    /// for GLM-5.2 models. Default: on. Has no effect on non-GLM models.
    /// Unrecognized values are rejected by the parser (not silently
    /// treated as "on").
    ///
    /// `Option`, not a `DsaToggle` defaulting to `On`: [`Self::apply`]
    /// promises that a flag only overrides the config layer when the
    /// operator typed it, and a field that is always `On` overwrote a
    /// config file that said `dsa_enabled = false` on every bare
    /// invocation. `None` means "not typed"; the effective default is still
    /// on, applied by whatever config layer this folds into.
    #[arg(long, value_enum)]
    pub dsa: Option<DsaToggle>,

    /// Override DSA's top-k selection size (default: from the model's
    /// own metadata). Must be at least 1 — `0` is rejected, since it
    /// would select no positions at all; use `--dsa off` to disable DSA.
    /// Ignored when `--dsa off`.
    #[arg(long, value_name = "N")]
    pub dsa_topk: Option<usize>,

    #[command(flatten)]
    pub streaming: StreamingArgs,
}

impl DistributedArgs {
    /// Fold these flags into `config`, which already carries the TOML/default
    /// layer. Flags win, as everywhere else in the CLI: `Option` fields only
    /// override when the operator actually typed them.
    ///
    /// `model_path` is the resolved checkpoint path, used for the default
    /// streaming usage-file location.
    ///
    /// Returns the human-facing message on invalid combinations; both
    /// binaries print it and exit non-zero.
    /// `cluster` is the RESOLVED cluster path, not `self.distributed`.
    ///
    /// They differ whenever the cluster comes from `[server].distributed`
    /// in a config file rather than the flag, and the budget guard below
    /// has to fire in that case too: it exists because the default
    /// streaming budget is half of THIS node's RAM, which says nothing
    /// about the shards. Keying it on the flag alone let a config-file
    /// cluster hand 128 GB shards a budget derived from a 512 GB
    /// coordinator — exactly what the guard is for.
    pub fn apply(
        &self,
        config: &mut EngineConfig,
        model_path: &str,
        cluster: Option<&str>,
    ) -> Result<(), String> {
        config.use_gpu = self.gpu || config.use_gpu;
        if cluster.is_some()
            && self.streaming.streaming
            && self.streaming.streaming_budget.is_none()
        {
            return Err(
                "--streaming with a shard cluster requires --streaming-budget; the default is \
                 derived from this node's RAM, not the shards'"
                    .to_string(),
            );
        }
        config.distributed_cluster = cluster.map(str::to_string);
        config.max_context_len = self.ctx_len.or(config.max_context_len);
        if let Some(dsa) = self.dsa {
            config.dsa_enabled = dsa == DsaToggle::On;
        }
        config.dsa_top_k = self.dsa_topk.or(config.dsa_top_k);
        config.streaming = Some(self.streaming.resolve(model_path)?);
        Ok(())
    }

    /// Names any flag that only means something with a shard cluster.
    ///
    /// The server's local path builds its model through `ModelLoader`, not
    /// `Engine`, so expert streaming and the DSA overrides have nowhere to
    /// go there. Accepting and discarding them is the worst option: a
    /// `--streaming --streaming-budget 24G` that silently loads the whole
    /// checkpoint resident OOMs a box for no stated reason. Callers use
    /// this to refuse instead.
    ///
    /// Every name returned is one the operator can actually remove from the
    /// command line. `--dsa` is named only for `--dsa off`, never because
    /// `--dsa-topk` was given: a refusal citing a flag that was never typed
    /// cannot be acted on. The comparison for the non-`Option` streaming
    /// knobs is against `clap`'s own defaults, which
    /// [`StreamingArgs::default`] pins and a test guards.
    pub fn cluster_only_flags(&self) -> Vec<&'static str> {
        let defaults = StreamingArgs::default();
        let mut set = Vec::new();
        if self.streaming.is_enabled() {
            set.push("--streaming");
        }
        if self.streaming.streaming_budget.is_some() {
            set.push("--streaming-budget");
        }
        if self.streaming.streaming_vram_budget.is_some() {
            set.push("--streaming-vram-budget");
        }
        if self.streaming.streaming_requant.is_some() {
            set.push("--streaming-requant");
        }
        if self.streaming.streaming_pin_budget.is_some() {
            set.push("--streaming-pin-budget");
        }
        if self.streaming.streaming_repin != defaults.streaming_repin {
            set.push("--streaming-repin");
        }
        // Documented as accepted by both binaries and silently discarded by
        // the local path until now, exactly like the six above.
        if self.streaming.streaming_io_threads != defaults.streaming_io_threads {
            set.push("--streaming-io-threads");
        }
        if self.streaming.streaming_cache != defaults.streaming_cache {
            set.push("--streaming-cache");
        }
        if self.streaming.streaming_prefetch != defaults.streaming_prefetch {
            set.push("--streaming-prefetch");
        }
        if self.streaming.streaming_usage_file.is_some() {
            set.push("--streaming-usage-file");
        }
        if self.dsa == Some(DsaToggle::Off) {
            set.push("--dsa");
        }
        if self.dsa_topk.is_some() {
            set.push("--dsa-topk");
        }
        set
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_budget_guard_follows_the_resolved_cluster_not_the_flag() {
        // A cluster from `[server].distributed` must arm the guard exactly
        // as `--distributed` does.
        let args = DistributedArgs {
            streaming: StreamingArgs {
                streaming: true,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut config = EngineConfig::default();
        let err = args
            .apply(&mut config, "model.gguf", Some("/etc/cluster.toml"))
            .expect_err("streaming onto a cluster with no budget must be refused");
        assert!(err.contains("--streaming-budget"), "{err}");
    }

    #[test]
    fn the_budget_guard_does_not_fire_without_a_cluster() {
        let args = DistributedArgs {
            streaming: StreamingArgs {
                streaming: true,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut config = EngineConfig::default();
        assert!(args.apply(&mut config, "model.gguf", None).is_ok());
    }

    #[test]
    fn apply_records_the_resolved_cluster() {
        let args = DistributedArgs::default();
        let mut config = EngineConfig::default();
        args.apply(&mut config, "model.gguf", Some("/etc/c.toml"))
            .unwrap();
        assert_eq!(config.distributed_cluster.as_deref(), Some("/etc/c.toml"));
    }

    #[test]
    fn cluster_only_flags_are_named_so_they_can_be_refused() {
        let args = DistributedArgs {
            streaming: StreamingArgs {
                streaming: true,
                streaming_budget: Some("24G".into()),
                ..Default::default()
            },
            dsa_topk: Some(512),
            ..Default::default()
        };
        let named = args.cluster_only_flags();
        assert!(named.contains(&"--streaming"), "{named:?}");
        assert!(named.contains(&"--streaming-budget"), "{named:?}");
        assert!(named.contains(&"--dsa-topk"), "{named:?}");
        // `--dsa-topk` alone must NOT name `--dsa`: the operator never typed
        // it and so cannot drop it to satisfy the refusal.
        assert!(!named.contains(&"--dsa"), "{named:?}");
        // A default DistributedArgs names nothing, or every plain local
        // server start would be refused.
        assert!(DistributedArgs::default().cluster_only_flags().is_empty());
    }

    #[test]
    fn dsa_off_is_named_but_dsa_on_is_not() {
        let off = DistributedArgs {
            dsa: Some(DsaToggle::Off),
            ..Default::default()
        };
        assert!(off.cluster_only_flags().contains(&"--dsa"));
        // `--dsa on` is what the local path does anyway, so refusing it would
        // reject a command line that asks for nothing it cannot deliver.
        let on = DistributedArgs {
            dsa: Some(DsaToggle::On),
            ..Default::default()
        };
        assert!(on.cluster_only_flags().is_empty());
    }

    /// The four knobs that were documented as accepted and then silently
    /// discarded by the local server path. Each is compared against `clap`'s
    /// default rather than against `None`, since they are not `Option`.
    #[test]
    fn the_non_option_streaming_knobs_are_named_when_moved_off_their_defaults() {
        let cases: Vec<(DistributedArgs, &str)> = vec![
            (
                DistributedArgs {
                    streaming: StreamingArgs {
                        streaming_io_threads: 16,
                        ..Default::default()
                    },
                    ..Default::default()
                },
                "--streaming-io-threads",
            ),
            (
                DistributedArgs {
                    streaming: StreamingArgs {
                        streaming_cache: "off".to_string(),
                        ..Default::default()
                    },
                    ..Default::default()
                },
                "--streaming-cache",
            ),
            (
                DistributedArgs {
                    streaming: StreamingArgs {
                        streaming_prefetch: "deferred".to_string(),
                        ..Default::default()
                    },
                    ..Default::default()
                },
                "--streaming-prefetch",
            ),
            (
                DistributedArgs {
                    streaming: StreamingArgs {
                        streaming_usage_file: Some("/tmp/u".to_string()),
                        ..Default::default()
                    },
                    ..Default::default()
                },
                "--streaming-usage-file",
            ),
            (
                DistributedArgs {
                    streaming: StreamingArgs {
                        streaming_repin: 3,
                        ..Default::default()
                    },
                    ..Default::default()
                },
                "--streaming-repin",
            ),
        ];
        for (args, expected) in cases {
            let named = args.cluster_only_flags();
            assert_eq!(named, vec![expected], "expected exactly {expected}");
        }
    }

    #[test]
    fn streaming_defaults_match_clap_defaults() {
        // `clap`'s `default_value`/`default_value_t` and the `Default` impl
        // must not drift: a library caller building `StreamingArgs::default()`
        // has to get what an empty command line produces.
        let args = StreamingArgs::default();
        assert!(!args.streaming);
        assert_eq!(args.streaming_io_threads, 8);
        assert_eq!(args.streaming_cache, "lru");
        assert_eq!(args.streaming_prefetch, "off");
        assert_eq!(args.streaming_repin, 0);
    }

    #[test]
    fn the_default_usage_file_sits_next_to_the_checkpoint() {
        assert_eq!(
            default_usage_file("/models/glm/GLM-00001-of-00011.gguf"),
            std::path::PathBuf::from("/models/glm/GLM-00001-of-00011.llrs-usage")
        );
        // A bare filename has no parent to join onto.
        assert_eq!(
            default_usage_file("model.gguf"),
            std::path::PathBuf::from("model.llrs-usage")
        );
    }

    #[test]
    fn a_disabled_streaming_config_gets_no_usage_file() {
        let cfg = StreamingArgs::default().resolve("/models/m.gguf").unwrap();
        assert!(!cfg.enabled);
        assert!(cfg.usage_file.is_none());
    }

    #[test]
    fn an_enabled_streaming_config_defaults_its_usage_file() {
        let args = StreamingArgs {
            streaming: true,
            streaming_budget: Some("1G".to_string()),
            ..Default::default()
        };
        let cfg = args.resolve("/models/m.gguf").unwrap();
        assert!(cfg.enabled);
        assert_eq!(
            cfg.usage_file,
            Some(std::path::PathBuf::from("/models/m.llrs-usage"))
        );
        assert_eq!(cfg.budget_bytes, Some(1024 * 1024 * 1024));
    }

    #[test]
    fn usage_file_off_stays_off() {
        let args = StreamingArgs {
            streaming: true,
            streaming_budget: Some("1G".to_string()),
            streaming_usage_file: Some("off".to_string()),
            ..Default::default()
        };
        let cfg = args.resolve("/models/m.gguf").unwrap();
        assert!(cfg.enabled);
        assert!(cfg.usage_file.is_none());
    }

    #[test]
    fn a_bad_cache_mode_is_reported_not_ignored() {
        let args = StreamingArgs {
            streaming: true,
            streaming_cache: "bogus".to_string(),
            ..Default::default()
        };
        let err = args.resolve("/models/m.gguf").unwrap_err();
        assert!(err.contains("streaming-cache"), "{err}");
        assert!(err.contains("bogus"), "{err}");
    }

    #[test]
    fn distributed_streaming_without_a_budget_is_refused() {
        let args = DistributedArgs {
            distributed: Some("cluster.toml".to_string()),
            streaming: StreamingArgs {
                streaming: true,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut cfg = EngineConfig::default();
        let err = args
            .apply(&mut cfg, "/models/m.gguf", args.distributed.as_deref())
            .unwrap_err();
        assert!(err.contains("--streaming-budget"), "{err}");
    }

    #[test]
    fn single_node_streaming_without_a_budget_is_allowed() {
        // Only a cluster needs an explicit budget: on one node the default
        // (half of this node's RAM) is meaningful.
        let args = DistributedArgs {
            streaming: StreamingArgs {
                streaming: true,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut cfg = EngineConfig::default();
        args.apply(&mut cfg, "/models/m.gguf", args.distributed.as_deref())
            .expect("apply");
        assert!(cfg.streaming.as_ref().unwrap().enabled);
        assert!(cfg.distributed_cluster.is_none());
    }

    #[test]
    fn flags_override_the_config_layer_only_when_given() {
        // Start from a config layer that says DSA is OFF: an untyped command
        // line used to overwrite it with `On`, because `dsa` defaulted to
        // `On` and was assigned unconditionally.
        let mut cfg = EngineConfig {
            use_gpu: true,
            max_context_len: Some(4096),
            dsa_enabled: false,
            dsa_top_k: Some(64),
            ..Default::default()
        };
        // An empty command line must not clobber the config file's values.
        DistributedArgs::default()
            .apply(&mut cfg, "/models/m.gguf", None)
            .unwrap();
        assert!(cfg.use_gpu, "--gpu absent must not turn GPU off");
        assert_eq!(cfg.max_context_len, Some(4096));
        assert_eq!(cfg.dsa_top_k, Some(64));
        assert!(
            !cfg.dsa_enabled,
            "an untyped --dsa must not re-enable DSA the config turned off"
        );

        // Typed values win, in both directions.
        let args = DistributedArgs {
            ctx_len: Some(8192),
            dsa: Some(DsaToggle::On),
            dsa_topk: Some(2),
            ..Default::default()
        };
        args.apply(&mut cfg, "/models/m.gguf", None).unwrap();
        assert_eq!(cfg.max_context_len, Some(8192));
        assert_eq!(cfg.dsa_top_k, Some(2));
        assert!(cfg.dsa_enabled, "an explicit --dsa on must win");

        let args = DistributedArgs {
            dsa: Some(DsaToggle::Off),
            ..Default::default()
        };
        args.apply(&mut cfg, "/models/m.gguf", None).unwrap();
        assert!(!cfg.dsa_enabled, "an explicit --dsa off must win");
    }
}
