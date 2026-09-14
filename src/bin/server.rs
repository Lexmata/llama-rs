//! `llama-rs-server` — standalone HTTP server with an OpenAI-compatible API.
//!
//! This is the dedicated server binary; the `llama-rs` CLI no longer carries a
//! `serve` subcommand. Configuration layering matches the rest of the CLI:
//! flags win, then the TOML config file, then built-in defaults.

use clap::Parser;
use llama_rs::cli_args::DistributedArgs;
use llama_rs::config::{
    Config, discover_config_path, resolve_distributed_cluster, resolve_host,
    resolve_max_concurrent, resolve_max_queue_depth, resolve_model_path, resolve_port,
};

#[derive(Parser)]
#[command(name = "llama-rs-server")]
#[command(about = "HTTP server with OpenAI-compatible API", long_about = None)]
#[command(version)]
struct Cli {
    /// Path to the GGUF model file
    model: String,

    /// Path to TOML configuration file.
    /// Searches llama-rs.toml, config/llama-rs.toml, .llama-rs.toml by default.
    #[arg(short, long, env = "LLAMA_CONFIG")]
    config: Option<String>,

    /// Host address to bind to [default: 127.0.0.1]
    #[arg(long)]
    host: Option<String>,

    /// Port to listen on [default: 8080]
    #[arg(short, long)]
    port: Option<u16>,

    /// Inference requests served at once [default: 1].
    /// A distributed server is additionally capped by the cluster's
    /// per-shard sequence limit.
    #[arg(long)]
    max_concurrent: Option<usize>,

    /// Requests allowed to wait for a slot before answering 429 [default: 64]
    #[arg(long)]
    max_queue_depth: Option<usize>,

    /// Cluster and model options. `--distributed <cluster.toml>` serves the
    /// model pipeline-parallel across the shards it names instead of loading
    /// the checkpoint on this node; the streaming and DSA flags are the same
    /// ones `llama-rs run` takes and are forwarded to the cluster setup.
    #[command(flatten)]
    dist: DistributedArgs,

    /// Enable RAG with PostgreSQL/pgvector database URL.
    /// Format: postgres://user:pass@host:port/database.
    /// Prefer the RAG_DATABASE_URL environment variable or a config file for
    /// credentials — command-line arguments are world-readable on most systems.
    #[cfg(feature = "rag")]
    #[arg(long, env = "RAG_DATABASE_URL")]
    rag_database_url: Option<String>,

    /// Path to RAG config file (alternative to --rag-database-url)
    #[cfg(feature = "rag")]
    #[arg(long)]
    rag_config: Option<String>,
}

fn main() {
    llama_rs::logging::install_tracing();
    let cli = Cli::parse();

    // Config layering: an explicit --config/LLAMA_CONFIG that fails to load is
    // fatal; without an explicit path, fall back to built-in defaults exactly
    // like the old `llama-rs serve` subcommand did.
    let cfg = match Config::load(cli.config.as_deref()) {
        Ok(cfg) => cfg,
        Err(e) => {
            if cli.config.is_some() {
                eprintln!("Error loading config: {}", e);
                std::process::exit(1);
            }
            Config::default()
        }
    };

    let model_path = resolve_model_path(&cli.model, &cfg);
    let cli_host_given = cli.host.is_some();
    let host = resolve_host(cli.host, &cfg);
    let port = resolve_port(cli.port, &cfg);

    // Startup transparency: say which config file was consulted and where the
    // bind address came from, so a config file discovered in the CWD can never
    // silently widen the listen address.
    let discovered_config = if cli.config.is_some() {
        None
    } else {
        discover_config_path()
    };
    match (&cli.config, &discovered_config) {
        (Some(path), _) => eprintln!("Using config file: {path}"),
        (None, Some(path)) => eprintln!("Using discovered config file: {}", path.display()),
        (None, None) => eprintln!("No config file found; using built-in defaults"),
    }
    let host_from_discovered_config =
        !cli_host_given && std::env::var_os("LLAMA_HOST").is_none() && discovered_config.is_some();
    let host_source = if cli_host_given {
        "--host flag"
    } else if std::env::var_os("LLAMA_HOST").is_some() {
        "LLAMA_HOST environment variable"
    } else if cli.config.is_some() {
        "config file"
    } else if discovered_config.is_some() {
        "discovered config file"
    } else {
        "built-in default"
    };
    eprintln!("Binding {host}:{port} (host from {host_source})");
    if host != "127.0.0.1" && host_from_discovered_config {
        eprintln!(
            "Warning: bind address {host} comes from a config file discovered in the \
             current directory ({}); the server will accept non-local connections. \
             Pass --host 127.0.0.1 to override.",
            discovered_config
                .as_deref()
                .expect("host_from_discovered_config implies a discovered path")
                .display()
        );
    }

    // Determine RAG database URL: flag > --rag-config file > TOML > discovered RagConfig
    #[cfg(feature = "rag")]
    let rag_database_url = {
        if let Some(url) = &cli.rag_database_url {
            // The value may also arrive via RAG_DATABASE_URL (clap's env
            // fallback); only warn when it was really passed as an argument.
            let from_env = std::env::var("RAG_DATABASE_URL").ok().as_deref() == Some(url.as_str());
            if !from_env {
                eprintln!(
                    "Notice: --rag-database-url was passed on the command line; argv is \
                     world-readable on most systems. Prefer the RAG_DATABASE_URL \
                     environment variable or a config file for credentials."
                );
            }
        }

        // An explicit --rag-config that fails to load is fatal — silently
        // degrading to a lower-precedence source would hide a broken setup.
        let rag_config_url = match &cli.rag_config {
            Some(config_path) => match llama_rs::rag::RagConfig::load(Some(config_path)) {
                Ok(config) => Some(config.connection_string().to_string()),
                Err(e) => {
                    eprintln!("Error loading RAG config from {config_path}: {e}");
                    std::process::exit(1);
                }
            },
            None => None,
        };

        // Only probe for a discovered RagConfig when no higher-precedence
        // source exists, so a broken CWD file can't warn on unrelated runs.
        let discovered = if cli.rag_database_url.is_none()
            && rag_config_url.is_none()
            && cfg.server.rag_database_url.is_none()
        {
            match llama_rs::rag::RagConfig::load(None::<&str>) {
                Ok(config) if !config.connection_string().is_empty() => {
                    Some(config.connection_string().to_string())
                }
                Ok(_) => None,
                Err(e) => {
                    eprintln!("Warning: ignoring discovered RAG config: {e}");
                    None
                }
            }
        } else {
            None
        };

        resolve_rag_url(
            cli.rag_database_url,
            rag_config_url,
            cfg.server.rag_database_url.clone(),
            discovered,
        )
    };

    let cluster = resolve_distributed_cluster(cli.dist.distributed.clone(), &cfg);
    let max_concurrent = resolve_max_concurrent(cli.max_concurrent, &cfg);
    let max_queue_depth = resolve_max_queue_depth(cli.max_queue_depth, &cfg);
    match &cluster {
        Some(path) => eprintln!("Serving across the shard cluster in {path}"),
        None => eprintln!("Serving the checkpoint from this node"),
    }

    // `--ctx-len` wins over `[generation].max_context_len` on BOTH paths;
    // reading only the config here dropped the flag on a local server.
    let max_context_len = cli.dist.ctx_len.unwrap_or(cfg.generation.max_context_len);

    if let Err(e) = run(RunOptions {
        model_path: &model_path,
        host: &host,
        port,
        max_context_len,
        max_concurrent,
        max_queue_depth,
        cluster,
        dist: &cli.dist,
        cfg: &cfg,
        #[cfg(feature = "rag")]
        rag_database_url,
    }) {
        eprintln!("Error: {e}");
        let mut src = e.source();
        while let Some(s) = src {
            eprintln!("  caused by: {s}");
            src = s.source();
        }
        std::process::exit(1);
    }
}

/// Resolve the RAG database URL by precedence: `--rag-database-url` flag,
/// then the `--rag-config` file, then the `[server]` TOML section, then a
/// RagConfig discovered in the default search locations.
///
/// Pure so the precedence is unit-testable; `main` does the I/O (the
/// `RagConfig::load` calls) and feeds the results in. A failing explicit
/// `--rag-config` is fatal in `main` before this function is reached.
#[cfg(feature = "rag")]
fn resolve_rag_url(
    flag: Option<String>,
    rag_config_url: Option<String>,
    cfg_url: Option<String>,
    discovered: Option<String>,
) -> Option<String> {
    flag.or(rag_config_url).or(cfg_url).or(discovered)
}

/// Everything `run` needs, as one named bundle.
///
/// A struct rather than ten positional parameters: `max_context_len`,
/// `max_concurrent` and `max_queue_depth` are three adjacent `usize`s, and a
/// transposition at the call site would compile and silently serve the wrong
/// concurrency against the wrong context length. Naming them at the call
/// site makes that impossible, and removes the `too_many_arguments` allow
/// that was papering over it.
struct RunOptions<'a> {
    model_path: &'a str,
    host: &'a str,
    port: u16,
    max_context_len: usize,
    max_concurrent: usize,
    max_queue_depth: usize,
    cluster: Option<String>,
    dist: &'a DistributedArgs,
    cfg: &'a Config,
    #[cfg(feature = "rag")]
    rag_database_url: Option<String>,
}

// `ServerConfig` is `#[non_exhaustive]` and lives in another crate, so
// functional-update syntax (`..Default::default()`) is not available here --
// assigning the fields after `default()` is the only way to build it, which
// is precisely what this lint asks you to replace with FRU.
#[allow(clippy::field_reassign_with_default)]
fn run(opts: RunOptions<'_>) -> Result<(), Box<dyn std::error::Error>> {
    let RunOptions {
        model_path,
        host,
        port,
        max_context_len,
        max_concurrent,
        max_queue_depth,
        cluster,
        dist,
        cfg,
        #[cfg(feature = "rag")]
        rag_database_url,
    } = opts;

    let distributed = match cluster {
        Some(cluster_path) => Some(llama_rs::server::DistributedServing {
            engine: distributed_engine_config(
                cfg,
                model_path,
                max_context_len,
                dist,
                &cluster_path,
            )?,
            cluster_path,
        }),
        None => {
            // The local path builds through `ModelLoader`, not `Engine`, so
            // these flags have nowhere to go. Refuse rather than accept and
            // discard: silently ignoring `--streaming --streaming-budget 24G`
            // loads the whole checkpoint resident and OOMs the box with no
            // explanation.
            let ignored = dist.cluster_only_flags();
            if !ignored.is_empty() {
                return Err(format!(
                    "{} only apply when serving across a shard cluster; pass \
                     --distributed <cluster.toml> (or set [server].distributed) \
                     or drop them",
                    ignored.join(", ")
                )
                .into());
            }
            None
        }
    };
    // A distributed load and every subsequent forward bridge into async with
    // `block_in_place`, which panics on a current-thread runtime.
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    // `ServerConfig` is `#[non_exhaustive]`, and this binary is a separate
    // crate from the library: start from `Default` and assign.
    let mut server_config = llama_rs::server::ServerConfig::default();
    server_config.host = host.to_string();
    server_config.port = port;
    server_config.model_path = model_path.to_string();
    server_config.max_concurrent = max_concurrent;
    server_config.max_queue_depth = max_queue_depth;
    server_config.max_context_len = max_context_len;
    server_config.distributed = distributed;
    server_config.use_gpu = resolve_use_gpu(dist.gpu, cfg.model.gpu);
    #[cfg(feature = "rag")]
    {
        server_config.rag_database_url = rag_database_url;
    }

    rt.block_on(async { llama_rs::server::run_server(server_config).await })
}

/// Whether this node runs its own tensor work on the GPU.
///
/// Both sources, OR'd. `--gpu` and `[model] gpu = true` each mean exactly
/// the same thing, so reading only the flag made the config file's request a
/// silent no-op: a coordinator configured for GPU in TOML came up on CPU
/// with nothing said about it. There is no `--no-gpu`, so an OR cannot lose
/// a request to turn it off -- there is no way to express one.
fn resolve_use_gpu(flag: bool, cfg_gpu: bool) -> bool {
    flag || cfg_gpu
}

/// Build the [`EngineConfig`](llama_rs::engine::EngineConfig) a cluster setup runs under, from the shared
/// `run`-style flags. `--ctx-len` wins over `[generation].max_context_len`
/// so the two ways of asking for a context length cannot disagree silently.
fn distributed_engine_config(
    cfg: &Config,
    model_path: &str,
    max_context_len: usize,
    dist: &DistributedArgs,
    cluster: &str,
) -> Result<llama_rs::engine::EngineConfig, Box<dyn std::error::Error>> {
    // From the config file, NOT `EngineConfig::default()`. Starting from
    // the default silently dropped the whole `[model]`/`[generation]` TOML
    // layer, so `llama-rs run --distributed` and `llama-rs-server
    // --distributed` served the same config file with different GPU and
    // KV-cache settings — and `Engine::load`'s "--kv-cache-type is not
    // supported with --distributed" refusal could never fire, because the
    // value it inspected was always the default.
    let mut engine = cfg.to_engine_config(Some(model_path));
    if max_context_len > 0 {
        engine.max_context_len = Some(max_context_len);
    }
    dist.apply(&mut engine, model_path, Some(cluster))?;
    Ok(engine)
}

#[cfg(all(test, feature = "rag"))]
mod rag_url_tests {
    use super::resolve_rag_url;

    fn s(v: &str) -> Option<String> {
        Some(v.to_string())
    }

    #[test]
    fn flag_wins_over_everything() {
        assert_eq!(
            resolve_rag_url(s("flag"), s("file"), s("toml"), s("discovered")),
            s("flag")
        );
    }

    #[test]
    fn rag_config_file_wins_over_toml() {
        assert_eq!(
            resolve_rag_url(None, s("file"), s("toml"), s("discovered")),
            s("file")
        );
    }

    #[test]
    fn toml_wins_over_discovered() {
        assert_eq!(
            resolve_rag_url(None, None, s("toml"), s("discovered")),
            s("toml")
        );
    }

    #[test]
    fn discovered_is_last_resort() {
        assert_eq!(
            resolve_rag_url(None, None, None, s("discovered")),
            s("discovered")
        );
    }

    #[test]
    fn all_none_is_none() {
        assert_eq!(resolve_rag_url(None, None, None, None), None);
    }
}

#[cfg(test)]
mod tests {
    use super::resolve_use_gpu;

    /// `--gpu` and `[model] gpu = true` are the same request from two
    /// places, so either one alone must turn the GPU on. Reading the flag
    /// alone is the bug this pins: a config file that asked for the GPU was
    /// silently served on CPU.
    #[test]
    fn either_the_flag_or_the_config_file_turns_the_gpu_on() {
        assert!(!resolve_use_gpu(false, false), "neither asked");
        assert!(resolve_use_gpu(true, false), "--gpu alone");
        assert!(
            resolve_use_gpu(false, true),
            "[model] gpu = true alone must not be discarded"
        );
        assert!(resolve_use_gpu(true, true), "both");
    }
}
