//! `llama-rs-server` — standalone HTTP server with an OpenAI-compatible API.
//!
//! This is the dedicated server binary; the `llama-rs` CLI no longer carries a
//! `serve` subcommand. Configuration layering matches the rest of the CLI:
//! flags win, then the TOML config file, then built-in defaults.

use clap::Parser;
use llama_rs::cli_args::DistributedArgs;
use llama_rs::config::{
    Config, discover_config_path, resolve_distributed_cluster, resolve_host,
    resolve_jev_queue_depth, resolve_max_concurrent, resolve_max_queue_depth, resolve_model_path,
    resolve_port,
};

#[cfg(feature = "cluster")]
use llama_rs::cluster::{
    ClusterSection, DEFAULT_CLUSTER_BIND, DEFAULT_PEER_PORT, MIN_SECRET_BYTES, Mode, PeerDiscovery,
    Role, RoleOptions, Secret,
};

/// Which side of the cluster this process runs.
///
/// `standalone` is today's local-model server and the default, so an existing
/// invocation is byte-for-byte unchanged. `gateway` serves the OpenAI HTTP
/// surface and routes to seed workers; `worker` loads the model and serves the
/// peer gRPC API with no HTTP listener at all.
#[cfg(feature = "cluster")]
#[derive(Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
enum RoleArg {
    Standalone,
    Gateway,
    Worker,
}

#[cfg(feature = "cluster")]
impl RoleArg {
    /// The cluster role this flag names, or `None` for `standalone` (which
    /// never enters the cluster code).
    fn cluster_role(self) -> Option<Role> {
        match self {
            Self::Standalone => None,
            Self::Gateway => Some(Role::Gateway),
            Self::Worker => Some(Role::Worker),
        }
    }
}

#[derive(Parser)]
#[command(name = "llama-rs-server")]
#[command(about = "HTTP server with OpenAI-compatible API", long_about = None)]
#[command(version)]
struct Cli {
    /// Path to the GGUF model file (not used with `--jev`)
    #[arg(required_unless_present = "jev", conflicts_with = "jev")]
    model: Option<String>,

    /// Serve the Jev-compatible `POST /v1/systemone` classification endpoint
    /// instead of the chat API. Optional value: a Hugging Face repo id or a
    /// local model directory [default: autotrust/JEV-9B]. `--gpu`,
    /// `--ctx-len` and `--max-queue-depth` (requests waiting behind the one
    /// running, default 8) apply; only `/v1/systemone` and `/health` are
    /// served. Cannot be combined with a positional MODEL.
    #[arg(
        long,
        value_name = "REPO_OR_DIR",
        num_args = 0..=1,
        default_missing_value = "autotrust/JEV-9B",
        conflicts_with_all = ["distributed"]
    )]
    jev: Option<String>,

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

    /// Requests allowed to wait for a slot before answering 429 [default: 64;
    /// 0 = the default]. With --jev: requests allowed to wait behind the
    /// running one before answering 503 [default: 8; 0 = no waiting]
    #[arg(long)]
    max_queue_depth: Option<usize>,

    /// Cluster and model options. `--distributed <cluster.toml>` serves the
    /// model pipeline-parallel across the shards it names instead of loading
    /// the checkpoint on this node; the streaming and DSA flags are the same
    /// ones `llama-rs run` takes and are forwarded to the cluster setup.
    #[command(flatten)]
    dist: DistributedArgs,

    /// Which side of the cluster this process runs. Defaults to the
    /// `[cluster].role` in the config file, else `standalone` (today's local
    /// server, which never enters the cluster code).
    #[cfg(feature = "cluster")]
    #[arg(long, value_enum)]
    role: Option<RoleArg>,

    /// Worker peer gRPC port [default: 50060]. `0` binds an ephemeral port; the
    /// worker prints the resolved address.
    #[cfg(feature = "cluster")]
    #[arg(long)]
    cluster_peer_port: Option<u16>,

    /// Seed peer address (`host:port`) for a gateway. Repeat for several.
    #[cfg(feature = "cluster")]
    #[arg(long = "cluster-seed", value_name = "ADDR")]
    cluster_seed: Vec<String>,

    /// Cluster shared-secret spec: `env:VAR`, `file:/path` (at least 32
    /// bytes), or a literal (accepted only when
    /// `LLAMA_CLUSTER_ALLOW_LITERAL_SECRET` is set). Required for a cluster
    /// role unless `[cluster].secret` is set: gateways and workers prove it to
    /// each other before any request is routed.
    #[cfg(feature = "cluster")]
    #[arg(long, value_name = "SPEC")]
    cluster_secret: Option<String>,

    /// Do not use mDNS: a gateway does not advertise itself, a worker does
    /// not look for one (it joins `--cluster-gateway`, or waits to be seeded).
    #[cfg(feature = "cluster")]
    #[arg(long, overrides_with = "cluster_mdns")]
    no_cluster_mdns: bool,

    /// Use mDNS even if the config file turns it off.
    #[cfg(feature = "cluster")]
    #[arg(long, overrides_with = "no_cluster_mdns")]
    cluster_mdns: bool,

    /// Discovery name: workers join only gateways of the same name
    /// [default: default].
    #[cfg(feature = "cluster")]
    #[arg(long, value_name = "NAME")]
    cluster_name: Option<String>,

    /// Gateway: port of the worker Join service [default: 50061]; `0` binds
    /// an ephemeral port. Worker: the port `--cluster-gateway HOST` assumes.
    #[cfg(feature = "cluster")]
    #[arg(long, value_name = "PORT")]
    cluster_join_port: Option<u16>,

    /// Worker: join the gateway at `HOST[:PORT]` by IP -- at once without
    /// mDNS, or when mDNS finds no gateway within `--cluster-mdns-wait`.
    #[cfg(feature = "cluster")]
    #[arg(long, value_name = "HOST[:PORT]")]
    cluster_gateway: Option<String>,

    /// Worker: the host the gateway should dial back (default: the address
    /// the worker's Join arrives from).
    #[cfg(feature = "cluster")]
    #[arg(long, value_name = "HOST")]
    cluster_advertise_host: Option<String>,

    /// Worker: seconds to look for a gateway over mDNS before falling back to
    /// `--cluster-gateway` [default: 5].
    #[cfg(feature = "cluster")]
    #[arg(long, value_name = "SECS")]
    cluster_mdns_wait: Option<u64>,

    /// Interface the cluster gRPC services (a worker's Peer service, a
    /// gateway's Join service) listen on [default: ::, every IPv4 and
    /// IPv6 address]. Separate from `--host`, which stays the HTTP interface.
    #[cfg(feature = "cluster")]
    #[arg(long, value_name = "HOST")]
    cluster_bind: Option<String>,

    /// Gateway: accept a worker whose Hello names a bound address other than
    /// the one dialed. Needed only with NAT or container port mapping between
    /// gateway and workers; it disables the relay check.
    #[cfg(feature = "cluster")]
    #[arg(long, overrides_with = "verify_peer_address")]
    no_verify_peer_address: bool,

    /// Check workers' bound addresses even if the config file turns it off.
    #[cfg(feature = "cluster")]
    #[arg(long, overrides_with = "no_verify_peer_address")]
    verify_peer_address: bool,

    /// Gateway: run no worker Join service (no extra port, no mDNS record);
    /// workers are then seeds only.
    #[cfg(feature = "cluster")]
    #[arg(long, overrides_with = "cluster_join")]
    no_cluster_join: bool,

    /// Gateway: require the worker Join service (a bind failure is an error).
    #[cfg(feature = "cluster")]
    #[arg(long, overrides_with = "no_cluster_join")]
    cluster_join: bool,

    /// Enable RAG with PostgreSQL/pgvector database URL.
    /// Format: postgres://user:pass@host:port/database.
    /// Prefer the RAG_DATABASE_URL environment variable or a config file for
    /// credentials — command-line arguments are world-readable on most systems.
    #[cfg(feature = "rag")]
    #[arg(long, env = "RAG_DATABASE_URL")]
    rag_database_url: Option<String>,

    /// Whether `--rag-database-url` was typed on the command line (not
    /// filled from `RAG_DATABASE_URL`): clap's own record of the value's
    /// source, set right after parsing.
    #[cfg(feature = "rag")]
    #[arg(skip)]
    rag_url_from_cli: bool,

    /// Path to RAG config file (alternative to --rag-database-url)
    #[cfg(feature = "rag")]
    #[arg(long)]
    rag_config: Option<String>,
}

/// `tracing` target for operator-facing startup milestones; the default
/// filter of [`llama_rs::logging::install_tracing`] shows it at `info`.
const STARTUP: &str = llama_rs::logging::STARTUP_TARGET;
/// Whether the config file at `path` sets `[server] host` itself (rather
/// than leaving the built-in default).
#[cfg(feature = "cluster")]
fn config_sets_host(path: Option<&std::path::Path>) -> bool {
    path.and_then(|p| std::fs::read_to_string(p).ok())
        .and_then(|text| text.parse::<toml::Table>().ok())
        .is_some_and(|t| t.get("server").and_then(|s| s.get("host")).is_some())
}

fn main() {
    llama_rs::logging::install_tracing();
    // Parsed through the matches so a value's source is known (a flag typed
    // on the command line vs one filled from the environment).
    let matches = <Cli as clap::CommandFactory>::command().get_matches();
    #[allow(unused_mut)]
    let mut cli = <Cli as clap::FromArgMatches>::from_arg_matches(&matches)
        // Formatted against the command, as `Cli::parse()` does (usage
        // line and colour), before exiting.
        .map_err(|e| e.format(&mut <Cli as clap::CommandFactory>::command()))
        .unwrap_or_else(|e| e.exit());
    #[cfg(feature = "rag")]
    {
        cli.rag_url_from_cli = matches.value_source("rag_database_url")
            == Some(clap::parser::ValueSource::CommandLine);
    }
    // Taken before any field is moved out of `cli` below.
    let jev_ignored = jev_ignored_flags(&cli);

    // Config layering: an explicit --config/LLAMA_CONFIG that fails to load is
    // fatal; without an explicit path, fall back to built-in defaults exactly
    // like the old `llama-rs serve` subcommand did.
    // (Whether a config file was really loaded: one that failed to load
    // set nothing, its `[server] host` included.)
    let (cfg, config_loaded) = match Config::load(cli.config.as_deref()) {
        Ok(cfg) => (cfg, true),
        Err(e) => {
            if cli.config.is_some() {
                tracing::error!("Error loading config: {}", e);
                std::process::exit(1);
            }
            (Config::default(), false)
        }
    };

    let model_path = resolve_model_path(cli.model.as_deref().unwrap_or(""), &cfg);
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
        (Some(path), _) => tracing::info!(target: STARTUP, "Using config file: {path}"),
        (None, Some(path)) => {
            tracing::info!(target: STARTUP, "Using discovered config file: {}", path.display())
        }
        (None, None) => {
            tracing::info!(target: STARTUP, "No config file found; using built-in defaults")
        }
    }
    // A discovered file that did not load set nothing: said, so its settings
    // (a host, say) are not taken to be in effect.
    if !config_loaded && discovered_config.is_some() {
        eprintln!(
            "Warning: the discovered config file could not be loaded; using built-in defaults"
        );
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
    // Set by the operator (rather than the built-in default) by any route.
    #[cfg(feature = "cluster")]
    let host_explicit = cli_host_given
        || std::env::var_os("LLAMA_HOST").is_some()
        || (config_loaded
            && config_sets_host(
                cli.config
                    .as_deref()
                    .map(std::path::Path::new)
                    .or(discovered_config.as_deref()),
            ));
    tracing::info!(target: STARTUP, "Binding {host}:{port} (host from {host_source})");
    if host != "127.0.0.1" && host_from_discovered_config {
        tracing::warn!(
            "bind address {host} comes from a config file discovered in the \
             current directory ({}); the server will accept non-local connections. \
             Pass --host 127.0.0.1 to override.",
            discovered_config
                .as_deref()
                .expect("host_from_discovered_config implies a discovered path")
                .display()
        );
    }

    // Jev mode serves only the SystemOne route from its own runtime. It runs
    // before RAG config resolution: Jev ignores RAG, so a stale --rag-config
    // or a broken discovered RagConfig must not stop it from starting.
    if let Some(source) = cli.jev.clone() {
        let ignored = jev_ignored;
        if !ignored.is_empty() {
            tracing::warn!(
                "{} {} ignored with --jev (Jev mode serves one classifier \
                 request at a time and only /v1/systemone and /health)",
                ignored.join(", "),
                if ignored.len() == 1 { "is" } else { "are" }
            );
        }
        if let Err(e) = run_jev(JevRunOptions {
            source,
            host: &host,
            port,
            max_context_len: resolve_ctx_len(cli.dist.ctx_len, &cfg),
            max_waiting: resolve_jev_queue_depth(cli.max_queue_depth, &cfg),
            use_gpu: resolve_use_gpu(cli.dist.gpu, cfg.model.gpu),
        }) {
            tracing::error!("{e}");
            std::process::exit(1);
        }
        return;
    }

    // Determine RAG database URL: flag > --rag-config file > TOML > discovered RagConfig
    #[cfg(feature = "rag")]
    let (rag_database_url, rag_config) = {
        if cli.rag_database_url.is_some() {
            // The value may also arrive via RAG_DATABASE_URL (clap's env
            // fallback); only warn when it was really passed as an argument
            // (clap's value source, not a guess from the value).
            if cli.rag_url_from_cli {
                tracing::warn!(
                    "--rag-database-url was passed on the command line; argv is \
                     world-readable on most systems. Prefer the RAG_DATABASE_URL \
                     environment variable or a config file for credentials."
                );
            }
        }

        // The settings file: `--rag-config`, else config.toml's
        // `[server] rag_config` -- a relative path there resolved against
        // config.toml's own directory, not the working directory. Read once
        // (`load_explicit`), its URL the one the file states itself (never
        // an unrelated `DATABASE_URL`), and only when it states one: a file
        // that only declares knowledge bases leaves the URL to the next
        // source. `--rag-config` is a deliberate request, so a missing or
        // broken file is fatal (never a quiet fall back to `default`); the
        // config.toml key (which the generated template suggests) is only
        // warned about when its file is missing.
        let toml_rag_path = cfg.server.rag_config.as_ref().map(|path| {
            let path = std::path::Path::new(path);
            let base = cli
                .config
                .as_ref()
                .map(std::path::PathBuf::from)
                .or_else(|| discovered_config.clone())
                .and_then(|file| file.parent().map(std::path::Path::to_path_buf));
            match base {
                Some(dir) if path.is_relative() => dir.join(path).to_string_lossy().into_owned(),
                _ => path.to_string_lossy().into_owned(),
            }
        });
        let explicit_path = match (&cli.rag_config, toml_rag_path) {
            (Some(path), _) => Some(path.clone()),
            (None, Some(path)) if !std::path::Path::new(&path).exists() => {
                tracing::warn!("ignoring config.toml's rag_config: {path} does not exist");
                None
            }
            (None, toml) => toml,
        };
        let from_flag = cli.rag_config.is_some();
        let (rag_file, rag_config_url) = match &explicit_path {
            Some(config_path) => match llama_rs::rag::RagConfig::load_explicit(config_path) {
                Ok((config, own_url)) => (Some(config), own_url),
                Err(e) => {
                    tracing::error!("Error loading RAG config from {config_path}: {e}");
                    std::process::exit(1);
                }
            },
            None => (None, None),
        };

        // A discovered rag.toml (working directory) is the settings source
        // when no --rag-config was given: its knowledge bases apply even
        // when the URL comes from elsewhere (RAG_DATABASE_URL, config.toml).
        // A broken one is fatal when RAG is on through another source (a
        // broken declaration must never silently become `default`); with no
        // other source it is only warned about, so a stray file never stops
        // a server that does not use RAG.
        // (Discovery runs only without a settings file, so no URL of a
        // settings file can be among these.)
        let url_elsewhere = cli.rag_database_url.is_some() || cfg.server.rag_database_url.is_some();
        let discovered = if rag_file.is_none() {
            match llama_rs::rag::RagConfig::discover() {
                Ok(found) => Some(found),
                Err(e) if url_elsewhere => {
                    tracing::error!("Error loading the discovered RAG config: {e}");
                    std::process::exit(1);
                }
                Err(e) => {
                    tracing::warn!("ignoring discovered RAG config: {e}");
                    None
                }
            }
        } else {
            None
        };
        // Only a URL the discovered file states itself switches RAG on
        // (`discover` never returns `DATABASE_URL`, which may belong to some
        // other application); `RAG_DATABASE_URL` arrives as the flag.
        let (discovered, discovered_url) = match discovered {
            Some((config, own_url)) => (Some(config), own_url),
            None => (None, None),
        };

        let url = resolve_rag_url(
            cli.rag_database_url,
            rag_config_url,
            cfg.server.rag_database_url.clone(),
            discovered_url,
        );
        // `--rag-config` means RAG is wanted: with no database URL from
        // any source its knowledge bases would be dropped without a word
        // (the RAG routes never mounted), so that is fatal. The config.toml
        // key alone (perhaps only the template's suggestion) is a warning.
        if url.is_none()
            && let Some(path) = &explicit_path
            && !from_flag
        {
            tracing::warn!(
                "config.toml names RAG config file {path} but no RAG database URL was given; \
                 RAG is off"
            );
        } else if url.is_none()
            && let Some(path) = &explicit_path
        {
            tracing::error!(
                "RAG config file {path} is set but no RAG database URL was given \
                 (in the file, --rag-database-url / RAG_DATABASE_URL, or config.toml)"
            );
            std::process::exit(1);
        }
        // The settings (declared knowledge bases, tables) come from the
        // explicit file, else a discovered one; the URL from the precedence
        // chain above. With RAG on, they are validated here -- before the
        // model loads, which can take minutes -- so a bad declaration in a
        // discovered rag.toml stops the server at startup, as an explicit
        // file's does.
        let settings = rag_file.or(discovered);
        // An embedding model is required too: without one nothing could be
        // ingested or retrieved.
        let check = |settings: &llama_rs::rag::RagConfig| {
            settings.validate_knowledge_bases()?;
            llama_rs::rag::configured_model(settings).map(|_| ())
        };
        if url.is_some()
            && let Err(e) = match &settings {
                Some(settings) => check(settings),
                None => check(&llama_rs::rag::RagConfig::default()),
            }
        {
            tracing::error!("Invalid RAG config: {e}");
            std::process::exit(1);
        }
        (url, settings)
    };

    let cluster = resolve_distributed_cluster(cli.dist.distributed.clone(), &cfg);
    let max_concurrent = resolve_max_concurrent(cli.max_concurrent, &cfg);
    let max_queue_depth = resolve_max_queue_depth(cli.max_queue_depth, &cfg);
    match &cluster {
        Some(path) => tracing::info!(target: STARTUP, "Serving across the shard cluster in {path}"),
        None => tracing::info!(target: STARTUP, "Serving the checkpoint from this node"),
    }

    // `--ctx-len` wins over `[generation].max_context_len` on BOTH paths;
    // reading only the config here dropped the flag on a local server.
    let max_context_len = resolve_ctx_len(cli.dist.ctx_len, &cfg);

    // A cluster role replaces the local server entirely: the gateway owns the
    // HTTP surface, the worker owns only the peer gRPC service. `standalone`
    // falls through to the unchanged local path below.
    #[cfg(feature = "cluster")]
    {
        // The `[cluster]` table lives in the same config file the rest of the
        // server config comes from, but `Config` drops unknown tables, so it is
        // read from the raw text. `--config`/`LLAMA_CONFIG` is authoritative;
        // otherwise the same default search applies. Flags win over the table.
        let cluster_path = cli
            .config
            .clone()
            .or_else(|| discovered_config.as_ref().map(|p| p.display().to_string()));
        // An explicit `--cluster-secret` replaces the file's, so the file's is
        // not even resolved (its source may not exist on this node).
        // Not under `--role standalone`, which never uses it (and a one-shot
        // source like `file:/dev/stdin` must not be consumed for nothing).
        let flag_secret = match cli
            .cluster_secret
            .as_deref()
            .filter(|_| !matches!(cli.role, Some(RoleArg::Standalone)))
            .map(|spec| Secret::parse(spec, Secret::literal_allowed_by_env()))
            .transpose()
        {
            Ok(secret) => secret,
            Err(e) => {
                eprintln!("Error: {e}");
                std::process::exit(1);
            }
        };
        // An explicit `--role standalone` never enters the cluster code, so a
        // `[cluster]` table it suppresses is not even read (its secret may be
        // absent on this node).
        let standalone = matches!(cli.role, Some(RoleArg::Standalone));
        let file_section = match if standalone {
            Ok(None)
        } else {
            read_cluster_section(cluster_path.as_deref(), flag_secret.clone())
        } {
            Ok(section) => section,
            Err(e) => {
                tracing::error!("{e}");
                std::process::exit(1);
            }
        };
        // The flag wins; absent it, the config file's role decides; absent both
        // the process is `standalone` and never enters the cluster code.
        let role = resolve_role(cli.role, file_section.as_ref());
        if let Some(role) = role {
            let flags = ClusterFlags {
                seeds: cli.cluster_seed.clone(),
                peer_port: cli.cluster_peer_port,
                secret: flag_secret.clone(),
                mdns: flag_pair(cli.cluster_mdns, cli.no_cluster_mdns),
                name: cli.cluster_name.clone(),
                join_port: cli.cluster_join_port,
                gateway: cli.cluster_gateway.clone(),
                advertise_host: cli.cluster_advertise_host.clone(),
                mdns_wait_secs: cli.cluster_mdns_wait,
                verify_peer_address: flag_pair(cli.verify_peer_address, cli.no_verify_peer_address),
                bind: cli.cluster_bind.clone(),
                accept_joins: flag_pair(cli.cluster_join, cli.no_cluster_join),
                // A worker serves no HTTP: a host the operator set (flag,
                // LLAMA_HOST or `[server] host`) is where its Peer service
                // listens, unless --cluster-bind / `[cluster] bind` says
                // otherwise.
                http_host: host_explicit.then(|| host.clone()),
            };
            let section = match build_cluster_section(role, &flags, file_section) {
                Ok(section) => section,
                Err(e) => {
                    tracing::error!("{e}");
                    std::process::exit(1);
                }
            };
            if let Err(e) = run_cluster_role(
                section,
                &model_path,
                &host,
                port,
                max_context_len,
                resolve_use_gpu(cli.dist.gpu, cfg.model.gpu),
            ) {
                tracing::error!("{e}");
                let mut src = e.source();
                while let Some(s) = src {
                    tracing::error!("caused by: {s}");
                    src = s.source();
                }
                std::process::exit(1);
            }
            return;
        }
    }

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
        #[cfg(feature = "rag")]
        rag_config,
    }) {
        tracing::error!("{e}");
        let mut src = e.source();
        while let Some(s) = src {
            tracing::error!("caused by: {s}");
            src = s.source();
        }
        std::process::exit(1);
    }
}

/// `--ctx-len` if given, else `[generation].max_context_len` (0 = the
/// mode's default). Shared by the chat and Jev paths so both honour the
/// config file the same way.
fn resolve_ctx_len(flag: Option<usize>, cfg: &Config) -> usize {
    flag.unwrap_or(cfg.generation.max_context_len)
}

/// Flags the operator typed that Jev mode does not use. Jev runs one
/// request at a time on its own runtime (so `--max-concurrent` has no
/// effect), never streams experts or applies DSA, and serves no RAG or
/// cluster surface.
fn jev_ignored_flags(cli: &Cli) -> Vec<&'static str> {
    let mut ignored = Vec::new();
    if cli.max_concurrent.is_some() {
        ignored.push("--max-concurrent");
    }
    ignored.extend(cli.dist.cluster_only_flags());
    #[cfg(feature = "rag")]
    {
        // Only a value the operator typed: one filled from the
        // RAG_DATABASE_URL environment (clap `env`) is not a flag they passed.
        if cli.rag_url_from_cli {
            ignored.push("--rag-database-url");
        }
        if cli.rag_config.is_some() {
            ignored.push("--rag-config");
        }
    }
    #[cfg(feature = "cluster")]
    {
        if cli.role.is_some() {
            ignored.push("--role");
        }
        if cli.cluster_peer_port.is_some() {
            ignored.push("--cluster-peer-port");
        }
        if !cli.cluster_seed.is_empty() {
            ignored.push("--cluster-seed");
        }
        if cli.cluster_secret.is_some() {
            ignored.push("--cluster-secret");
        }
    }
    ignored
}

/// Everything `run_jev` needs.
struct JevRunOptions<'a> {
    source: String,
    host: &'a str,
    port: u16,
    max_context_len: usize,
    max_waiting: usize,
    use_gpu: bool,
}

/// Serve the Jev `SystemOne` endpoint through the library's one startup
/// sequence ([`llama_rs::server::jev::run_jev_server_with`]), with download
/// progress shown.
#[allow(clippy::field_reassign_with_default)]
fn run_jev(o: JevRunOptions<'_>) -> Result<(), Box<dyn std::error::Error>> {
    use llama_rs::server::jev::run_jev_server_with;

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    let mut server_config = llama_rs::server::ServerConfig::default();
    server_config.host = o.host.to_string();
    server_config.port = o.port;
    server_config.max_context_len = o.max_context_len;
    server_config.jev_max_queue_depth = Some(o.max_waiting);
    server_config.use_gpu = o.use_gpu;
    server_config.jev = Some(o.source.clone());
    rt.block_on(run_jev_server_with(o.source, &server_config, true))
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
    /// The RAG file's settings (knowledge bases, tables), if one was read.
    #[cfg(feature = "rag")]
    rag_config: Option<llama_rs::rag::RagConfig>,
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
        #[cfg(feature = "rag")]
        rag_config,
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
        server_config.rag_config = rag_config;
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

/// Run a `--role gateway|worker` process.
///
/// Takes the already-resolved [`ClusterSection`] and blocks on the role's
/// entry point. A multi-thread runtime for the same reason the standalone path
/// uses one: both the worker's generation and the gateway's routing park
/// blocking work on tokio's blocking pool.
#[cfg(feature = "cluster")]
fn run_cluster_role(
    section: ClusterSection,
    model_path: &str,
    host: &str,
    http_port: u16,
    context_window: usize,
    use_gpu: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let opts = RoleOptions {
        cfg: section,
        model_path: std::path::Path::new(model_path),
        host,
        http_port,
        context_window,
        use_gpu,
    };
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    match opts.cfg.role {
        Role::Gateway => rt.block_on(llama_rs::cluster::run_gateway(opts)),
        Role::Worker => rt.block_on(llama_rs::cluster::run_worker(opts)),
    }
}

/// Read the `[cluster]` section from a server config file, if it has one.
///
/// `Config` (the typed server config) silently drops tables it does not know,
/// so the `[cluster]` table never reaches it; this reads the raw TOML text
/// instead. A missing path is not an error — no config file means no cluster
/// table. A file that exists but has no `[cluster]` table is likewise not an
/// error; a *malformed* cluster table in an explicit config file is, so a typo
/// cannot silently drop the role and start a plain server.
#[cfg(feature = "cluster")]
fn read_cluster_section(
    config_path: Option<&str>,
    flag_secret: Option<Secret>,
) -> Result<Option<ClusterSection>, Box<dyn std::error::Error>> {
    let Some(path) = config_path else {
        return Ok(None);
    };
    if !std::path::Path::new(path).exists() {
        return Ok(None);
    }
    let text = std::fs::read_to_string(path)?;
    // Presence is decided on the parsed TOML, not on `from_toml_str`: the latter
    // also fails for an absent table, and the two cases must differ.
    let value: toml::Value = toml::from_str(&text)?;
    if value.get("cluster").is_none() {
        return Ok(None);
    }
    // Discovery is validated by `build_cluster_section`, after the flags.
    Ok(Some(ClusterSection::from_toml_str_with_secret(
        &text,
        Secret::literal_allowed_by_env(),
        flag_secret,
    )?))
}

/// Resolve the effective cluster role: the flag wins when present — including
/// an explicit `--role standalone`, which must suppress a config file's
/// `[cluster].role` rather than fall through to it — else the config file's
/// role, else `None` (standalone).
#[cfg(feature = "cluster")]
fn resolve_role(flag: Option<RoleArg>, file: Option<&ClusterSection>) -> Option<Role> {
    match flag {
        Some(RoleArg::Standalone) => None,
        Some(g) => g.cluster_role(),
        None => file.map(|s| s.role),
    }
}

/// A `--x` / `--no-x` flag pair as an override: `None` when neither is
/// given (clap's `overrides_with` keeps only the last one given).
#[cfg(feature = "cluster")]
fn flag_pair(on: bool, off: bool) -> Option<bool> {
    if on {
        Some(true)
    } else if off {
        Some(false)
    } else {
        None
    }
}

/// The `--cluster-*` flags; `None` (or empty `seeds`) leaves the config
/// file's value.
#[cfg(feature = "cluster")]
#[derive(Debug, Default)]
struct ClusterFlags {
    seeds: Vec<String>,
    peer_port: Option<u16>,
    /// Already resolved, once: a one-shot source (`file:/dev/stdin`, a
    /// process substitution) cannot be read twice.
    secret: Option<Secret>,
    mdns: Option<bool>,
    name: Option<String>,
    join_port: Option<u16>,
    gateway: Option<String>,
    advertise_host: Option<String>,
    mdns_wait_secs: Option<u64>,
    verify_peer_address: Option<bool>,
    bind: Option<String>,
    accept_joins: Option<bool>,
    /// `--host`, when given explicitly.
    http_host: Option<String>,
}

/// Assemble the effective `[cluster]` section: the config-file section (when
/// present) with the flags layered on top, flags winning.
///
/// An explicit flag is the user's most recent word, so it beats the file:
/// `--cluster-seed` replaces the file's seed list (an empty flag leaves the
/// file's), and every other flag replaces its one field. The role is
/// resolved by the caller (flag then file) and passed in. The secret is
/// required -- peers authenticate with it -- and a supplied spec is resolved
/// through [`Secret::parse`] (which holds `env:`/`file:` to the length floor
/// and refuses a literal outside the dev flag).
#[cfg(feature = "cluster")]
fn build_cluster_section(
    role: Role,
    flags: &ClusterFlags,
    file_section: Option<ClusterSection>,
) -> Result<ClusterSection, Box<dyn std::error::Error>> {
    let secret = match flags.secret.clone() {
        Some(secret) => secret,
        None => match file_section.as_ref() {
            Some(section) => section.secret.clone(),
            None => {
                return Err(format!(
                    "a cluster role needs a shared secret: pass --cluster-secret \
                     env:VAR|file:/path (at least {MIN_SECRET_BYTES} bytes, the same on \
                     every gateway and worker) or set [cluster].secret"
                )
                .into());
            }
        },
    };
    let (mode, file_seeds, file_peer_port, mut discovery, file_verify, file_bind, file_bind_set) =
        match file_section {
            Some(section) => (
                section.mode,
                section.seeds,
                section.peer_port,
                section.discovery,
                section.verify_peer_address,
                section.bind,
                section.bind_set,
            ),
            // Pipeline mode is M4; flags alone build a replica cluster.
            None => (
                Mode::Replica,
                Vec::new(),
                DEFAULT_PEER_PORT,
                PeerDiscovery::default(),
                true,
                DEFAULT_CLUSTER_BIND.to_string(),
                false,
            ),
        };
    if let Some(mdns) = flags.mdns {
        discovery.mdns = mdns;
    }
    if let Some(name) = &flags.name {
        discovery.name = name.clone();
    }
    if let Some(port) = flags.join_port {
        discovery.join_port = port;
    }
    if let Some(gateway) = &flags.gateway {
        discovery.gateway = Some(gateway.clone());
    }
    if let Some(host) = &flags.advertise_host {
        discovery.advertise_host = Some(host.clone());
    }
    if let Some(wait) = flags.mdns_wait_secs {
        discovery.mdns_wait_secs = wait;
    }
    if let Some(accept) = flags.accept_joins {
        discovery.accept_joins = Some(accept);
    }
    discovery.validate()?;
    // A worker's only listener is its Peer service, so an explicit --host
    // (without --cluster-bind) is honoured there rather than silently
    // widened to every interface.
    let bind = match (&flags.bind, &flags.http_host) {
        (Some(bind), _) => bind.clone(),
        (None, _) if file_bind_set => file_bind,
        (None, Some(host)) if role == Role::Worker => host.clone(),
        (None, _) => file_bind,
    };
    // Set by the operator: a flag, the file, or a worker's own --host.
    let bind_set = flags.bind.is_some()
        || file_bind_set
        || (role == Role::Worker && flags.http_host.is_some());
    Ok(ClusterSection {
        role,
        mode,
        secret,
        seeds: if flags.seeds.is_empty() {
            file_seeds
        } else {
            flags.seeds.clone()
        },
        peer_port: flags.peer_port.unwrap_or(file_peer_port),
        discovery,
        verify_peer_address: flags.verify_peer_address.unwrap_or(file_verify),
        bind,
        bind_set,
    })
}

#[cfg(all(test, feature = "cluster"))]
mod cluster_role_tests {
    use super::{
        ClusterFlags, DEFAULT_PEER_PORT, RoleArg, build_cluster_section, read_cluster_section,
        resolve_role,
    };
    use llama_rs::cluster::{
        ClusterSection, DEFAULT_GATEWAY_JOIN_PORT, Mode, PeerDiscovery, Role, Secret,
    };

    /// Flags win over the file even for what the file got wrong: an explicit
    /// secret means the file's (here, a missing file) is never resolved, and
    /// `--cluster-name` fixes a bad name in the file.
    #[test]
    fn flags_override_a_broken_file_secret_and_name() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("llama-rs.toml");
        std::fs::write(
            &path,
            "[cluster]\nrole = \"worker\"\nsecret = \"file:/no/such/secret\"\n\
             [cluster.discovery]\nname = \"has space\"\n",
        )
        .unwrap();
        assert!(read_cluster_section(Some(path.to_str().unwrap()), None).is_err());
        let flag_secret = Secret::from_bytes(b"0123456789abcdef0123456789abcdef".to_vec());
        let file = read_cluster_section(Some(path.to_str().unwrap()), Some(flag_secret))
            .unwrap()
            .expect("[cluster] table");
        let (_secret_dir, spec) = secret_file();
        let flags = ClusterFlags {
            secret: Some(Secret::parse(&spec, false).unwrap()),
            name: Some("lab".into()),
            ..Default::default()
        };
        let section = build_cluster_section(Role::Worker, &flags, Some(file)).unwrap();
        assert_eq!(section.discovery.name, "lab");
    }

    /// A worker honours an explicit --host for its Peer listener unless
    /// --cluster-bind says otherwise; a gateway keeps the cluster bind.
    #[test]
    fn a_workers_explicit_host_is_its_peer_bind() {
        let (_dir, spec) = secret_file();
        let host = |bind: Option<&str>| ClusterFlags {
            http_host: Some("10.0.0.4".into()),
            bind: bind.map(str::to_string),
            ..flags_with_secret(&spec)
        };
        let worker = build_cluster_section(Role::Worker, &host(None), None).unwrap();
        assert_eq!(worker.bind, "10.0.0.4");
        assert!(
            worker.bind_set,
            "a worker's --host is the operator's choice"
        );
        let pinned = build_cluster_section(Role::Worker, &host(Some("0.0.0.0")), None).unwrap();
        assert_eq!(pinned.bind, "0.0.0.0");
        let gateway = build_cluster_section(Role::Gateway, &host(None), None).unwrap();
        assert_eq!(gateway.bind, super::DEFAULT_CLUSTER_BIND);
        let off = ClusterFlags {
            accept_joins: Some(false),
            ..flags_with_secret(&spec)
        };
        let gateway = build_cluster_section(Role::Gateway, &off, None).unwrap();
        assert_eq!(gateway.discovery.accept_joins, Some(false));
    }

    #[test]
    fn a_flag_pair_overrides_only_when_given() {
        assert_eq!(super::flag_pair(false, false), None);
        assert_eq!(super::flag_pair(true, false), Some(true));
        assert_eq!(super::flag_pair(false, true), Some(false));
    }

    /// A 32-byte secret file and the `file:` spec naming it.
    fn secret_file() -> (tempfile::TempDir, String) {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("cluster.secret");
        std::fs::write(&path, b"0123456789abcdef0123456789abcdef").unwrap();
        let spec = format!("file:{}", path.display());
        (dir, spec)
    }

    fn flags_with_secret(spec: &str) -> ClusterFlags {
        ClusterFlags {
            secret: Some(Secret::parse(spec, false).unwrap()),
            ..Default::default()
        }
    }

    /// The flags map onto the section with the defaults: replica mode, the
    /// spec's peer port, and mDNS discovery on the default join port.
    #[test]
    fn builds_a_replica_section_with_the_default_peer_port() {
        let (_dir, spec) = secret_file();
        let section = build_cluster_section(Role::Worker, &flags_with_secret(&spec), None).unwrap();
        assert_eq!(section.role, Role::Worker);
        assert_eq!(section.mode, Mode::Replica);
        assert_eq!(section.peer_port, DEFAULT_PEER_PORT);
        assert!(section.seeds.is_empty());
        assert_eq!(section.discovery, PeerDiscovery::default());
        assert_eq!(section.discovery.join_port, DEFAULT_GATEWAY_JOIN_PORT);
        assert!(section.verify_peer_address);
    }

    /// Peers authenticate with the secret, so a role without one is refused
    /// instead of running with a value nobody else shares.
    #[test]
    fn a_role_without_a_secret_is_refused() {
        let err = build_cluster_section(Role::Gateway, &ClusterFlags::default(), None)
            .expect_err("a secretless role must be refused");
        assert!(err.to_string().contains("--cluster-secret"), "{err}");
    }

    #[test]
    fn seeds_and_the_peer_port_flag_are_carried_through() {
        let (_dir, spec) = secret_file();
        let seeds = vec!["10.0.0.2:50060".to_string()];
        let flags = ClusterFlags {
            seeds: seeds.clone(),
            peer_port: Some(6000),
            ..flags_with_secret(&spec)
        };
        let section = build_cluster_section(Role::Gateway, &flags, None).unwrap();
        assert_eq!(section.seeds, seeds);
        assert_eq!(section.peer_port, 6000);
    }

    /// Every discovery flag replaces its one field of the file's table.
    #[test]
    fn discovery_flags_override_the_file() {
        let file = ClusterSection {
            role: Role::Worker,
            mode: Mode::Replica,
            secret: Secret::from_bytes(b"file-secret-from-config"),
            seeds: Vec::new(),
            peer_port: 5555,
            discovery: PeerDiscovery {
                gateway: Some("10.0.0.1".into()),
                ..Default::default()
            },
            verify_peer_address: true,
            bind: "127.0.0.1".into(),
            bind_set: true,
        };
        let flags = ClusterFlags {
            mdns: Some(false),
            name: Some("lab".into()),
            join_port: Some(7000),
            advertise_host: Some("10.0.0.7".into()),
            mdns_wait_secs: Some(1),
            verify_peer_address: Some(false),
            ..Default::default()
        };
        let section = build_cluster_section(Role::Worker, &flags, Some(file)).unwrap();
        assert_eq!(
            section.discovery,
            PeerDiscovery {
                mdns: false,
                name: "lab".into(),
                join_port: 7000,
                gateway: Some("10.0.0.1".into()),
                advertise_host: Some("10.0.0.7".into()),
                mdns_wait_secs: 1,
                accept_joins: None,
            }
        );
        assert!(!section.verify_peer_address);
    }

    /// A worker's host from any source is its Peer bind -- unless the file
    /// sets `[cluster] bind`, which an operator wrote for exactly this.
    #[test]
    fn a_files_cluster_bind_beats_the_workers_host() {
        let (_dir, spec) = secret_file();
        let file = |bind: &str, bind_set: bool| ClusterSection {
            role: Role::Worker,
            mode: Mode::Replica,
            secret: Secret::from_bytes(b"file-secret-from-config"),
            seeds: Vec::new(),
            peer_port: 5555,
            discovery: Default::default(),
            verify_peer_address: true,
            bind: bind.into(),
            bind_set,
        };
        let flags = ClusterFlags {
            http_host: Some("10.0.0.4".into()),
            ..flags_with_secret(&spec)
        };
        let set =
            build_cluster_section(Role::Worker, &flags, Some(file("10.1.1.1", true))).unwrap();
        assert_eq!(set.bind, "10.1.1.1");
        let unset =
            build_cluster_section(Role::Worker, &flags, Some(file("0.0.0.0", false))).unwrap();
        assert_eq!(unset.bind, "10.0.0.4");
        assert!(!super::config_sets_host(None));
    }

    #[test]
    fn an_invalid_discovery_name_is_refused() {
        let (_dir, spec) = secret_file();
        let flags = ClusterFlags {
            name: Some("has space".into()),
            ..flags_with_secret(&spec)
        };
        assert!(build_cluster_section(Role::Worker, &flags, None).is_err());
    }

    /// An explicit `--role standalone` must beat a config file's
    /// `[cluster].role`: the flag is the user's most recent word. Collapsing
    /// `Standalone` to `None` before consulting the file inverted that
    /// precedence, so a file asking for `gateway` would silently win.
    #[test]
    fn an_explicit_standalone_flag_suppresses_a_config_file_role() {
        let file = ClusterSection {
            role: Role::Gateway,
            mode: Mode::Replica,
            secret: Secret::from_bytes(b"file-secret-from-config"),
            seeds: vec!["10.9.9.9:50060".to_string()],
            peer_port: 5555,
            discovery: Default::default(),
            verify_peer_address: true,
            bind: "127.0.0.1".into(),
            bind_set: true,
        };
        assert_eq!(
            resolve_role(Some(RoleArg::Standalone), Some(&file)),
            None,
            "an explicit standalone flag must suppress the file's role"
        );
        assert_eq!(
            resolve_role(Some(RoleArg::Worker), Some(&file)),
            Some(Role::Worker),
            "a role flag must beat the file"
        );
        assert_eq!(
            resolve_role(None, Some(&file)),
            Some(Role::Gateway),
            "absent a flag the file's role decides"
        );
        assert_eq!(resolve_role(None, None), None, "absent both, standalone");
    }

    /// A config-file `[cluster]` section is the base layer: role, mode, seeds
    /// and peer port come through when no flag overrides them.
    #[test]
    fn the_config_file_section_supplies_the_defaults() {
        let file = ClusterSection {
            role: Role::Gateway,
            mode: Mode::Replica,
            secret: Secret::from_bytes(b"file-secret-from-config"),
            seeds: vec!["10.9.9.9:50060".to_string()],
            peer_port: 5555,
            discovery: Default::default(),
            verify_peer_address: true,
            bind: "127.0.0.1".into(),
            bind_set: true,
        };
        let section =
            build_cluster_section(Role::Gateway, &ClusterFlags::default(), Some(file)).unwrap();
        assert_eq!(section.seeds, vec!["10.9.9.9:50060".to_string()]);
        assert_eq!(section.peer_port, 5555);
        assert_eq!(section.mode, Mode::Replica);
    }

    /// Flags win over the config file: an explicit seed list replaces the
    /// file's and an explicit port replaces the file's.
    #[test]
    fn flags_override_the_config_file_section() {
        let file = ClusterSection {
            role: Role::Gateway,
            mode: Mode::Replica,
            secret: Secret::from_bytes(b"file-secret-from-config"),
            seeds: vec!["10.9.9.9:50060".to_string()],
            peer_port: 5555,
            discovery: Default::default(),
            verify_peer_address: true,
            bind: "127.0.0.1".into(),
            bind_set: true,
        };
        let seeds = vec!["10.0.0.2:50060".to_string()];
        let flags = ClusterFlags {
            seeds: seeds.clone(),
            peer_port: Some(6000),
            ..Default::default()
        };
        let section = build_cluster_section(Role::Gateway, &flags, Some(file)).unwrap();
        assert_eq!(section.seeds, seeds, "the flag's seed list must win");
        assert_eq!(section.peer_port, 6000, "the flag's port must win");
    }

    /// A config file with no `[cluster]` table is not an error: a plain server
    /// must keep working with the existing config file.
    #[test]
    fn a_config_without_a_cluster_table_is_not_a_section() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("llama-rs.toml");
        std::fs::write(&path, "[server]\nport = 8080\n").unwrap();
        let section = read_cluster_section(Some(path.to_str().unwrap()), None).unwrap();
        assert!(section.is_none());
    }

    /// A `[cluster]` table in the config file is read, secret and all.
    #[test]
    fn a_config_cluster_table_is_read() {
        let dir = tempfile::TempDir::new().unwrap();
        // A `file:` secret resolves without the dev literal flag, so the test
        // does not depend on `LLAMA_CLUSTER_ALLOW_LITERAL_SECRET`.
        let secret_path = dir.path().join("cluster.secret");
        std::fs::write(&secret_path, b"0123456789abcdef0123456789abcdef").unwrap();
        let path = dir.path().join("llama-rs.toml");
        std::fs::write(
            &path,
            format!(
                r#"
            [cluster]
            role = "worker"
            secret = "file:{}"
            [cluster.peer]
            port = 50077
            "#,
                secret_path.display()
            ),
        )
        .unwrap();
        let section = read_cluster_section(Some(path.to_str().unwrap()), None)
            .unwrap()
            .expect("[cluster] table must be read");
        assert_eq!(section.role, Role::Worker);
        assert_eq!(section.peer_port, 50077);
    }

    /// An `env:` secret whose variable is unset must fail startup, not resolve
    /// to an empty secret.
    #[test]
    fn an_unresolvable_secret_spec_is_a_startup_error() {
        // The binary resolves `--cluster-secret` once, up front, and exits
        // on this error.
        assert!(Secret::parse("env:LLAMA_RS_CLUSTER_DEFINITELY_UNSET_2026", false).is_err());
    }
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

#[cfg(test)]
mod jev_cli_tests {
    use super::Cli;
    use clap::Parser;

    #[test]
    fn jev_flag_without_model_parses() {
        let cli = Cli::try_parse_from(["llama-rs-server", "--jev"]).expect("parse");
        assert_eq!(cli.jev.as_deref(), Some("autotrust/JEV-9B"));
        assert_eq!(cli.model, None);
        let cli = Cli::try_parse_from(["llama-rs-server", "--jev", "/x/dir"]).expect("parse");
        assert_eq!(cli.jev.as_deref(), Some("/x/dir"));
    }

    #[test]
    fn jev_conflicts_with_distributed() {
        assert!(
            Cli::try_parse_from(["llama-rs-server", "--jev", "--distributed", "c.toml"]).is_err()
        );
    }

    #[test]
    fn model_required_without_jev() {
        assert!(Cli::try_parse_from(["llama-rs-server"]).is_err());
        assert!(Cli::try_parse_from(["llama-rs-server", "m.gguf"]).is_ok());
    }

    #[test]
    fn jev_conflicts_with_positional_model() {
        assert!(Cli::try_parse_from(["llama-rs-server", "m.gguf", "--jev"]).is_err());
        assert!(
            Cli::try_parse_from(["llama-rs-server", "m.gguf", "--jev", "autotrust/JEV-9B"])
                .is_err()
        );
    }

    #[test]
    fn jev_ignored_flags_are_named() {
        let cli = Cli::try_parse_from(["llama-rs-server", "--jev"]).expect("parse");
        assert!(super::jev_ignored_flags(&cli).is_empty());
        let cli = Cli::try_parse_from([
            "llama-rs-server",
            "--jev",
            "--max-concurrent",
            "4",
            "--streaming",
            "--max-queue-depth",
            "3",
            "--gpu",
            "--ctx-len",
            "4096",
        ])
        .expect("parse");
        let ignored = super::jev_ignored_flags(&cli);
        assert!(ignored.contains(&"--max-concurrent"), "{ignored:?}");
        assert!(ignored.contains(&"--streaming"), "{ignored:?}");
        // Flags Jev does use are never reported.
        for used in ["--max-queue-depth", "--gpu", "--ctx-len"] {
            assert!(!ignored.contains(&used), "{used} in {ignored:?}");
        }
    }

    #[test]
    fn ctx_len_flag_wins_then_config() {
        let mut cfg = llama_rs::config::Config::default();
        cfg.generation.max_context_len = 4096;
        assert_eq!(super::resolve_ctx_len(Some(1536), &cfg), 1536);
        assert_eq!(super::resolve_ctx_len(None, &cfg), 4096);
        cfg.generation.max_context_len = 0;
        assert_eq!(super::resolve_ctx_len(None, &cfg), 0);
    }
}
