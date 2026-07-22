//! `llama-rs-server` — standalone HTTP server with an OpenAI-compatible API.
//!
//! This is the dedicated server binary; the `llama-rs` CLI no longer carries a
//! `serve` subcommand. Configuration layering matches the rest of the CLI:
//! flags win, then the TOML config file, then built-in defaults.

use clap::Parser;
use llama_rs::config::{
    Config, discover_config_path, resolve_host, resolve_model_path, resolve_port,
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

    if let Err(e) = run(
        &model_path,
        &host,
        port,
        cfg.generation.max_context_len,
        #[cfg(feature = "rag")]
        rag_database_url,
    ) {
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

fn run(
    model_path: &str,
    host: &str,
    port: u16,
    max_context_len: usize,
    #[cfg(feature = "rag")] rag_database_url: Option<String>,
) -> Result<(), Box<dyn std::error::Error>> {
    let rt = tokio::runtime::Runtime::new()?;
    rt.block_on(async {
        llama_rs::server::run_server(llama_rs::server::ServerConfig {
            host: host.to_string(),
            port,
            model_path: model_path.to_string(),
            max_concurrent: 1,
            max_queue_depth: 64,
            max_context_len,
            #[cfg(feature = "rag")]
            rag_database_url,
        })
        .await
    })
}

#[cfg(all(test, feature = "rag"))]
mod tests {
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
