//! `llama-rs-server` — standalone HTTP server with an OpenAI-compatible API.
//!
//! This is the dedicated server binary; the `llama-rs` CLI no longer carries a
//! `serve` subcommand. Configuration layering matches the rest of the CLI:
//! flags win, then the TOML config file, then built-in defaults.

use clap::Parser;
use llama_rs::config::{Config, resolve_model_path};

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

    /// Host address to bind to
    #[arg(long, default_value = "127.0.0.1")]
    host: String,

    /// Port to listen on
    #[arg(short, long, default_value = "8080")]
    port: u16,

    /// Enable RAG with PostgreSQL/pgvector database URL
    /// Format: postgres://user:pass@host:port/database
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

    let cfg = match Config::load(cli.config.as_deref()) {
        Ok(cfg) => cfg,
        Err(e) => {
            eprintln!("Error loading config: {}", e);
            std::process::exit(1);
        }
    };

    let model_path = resolve_model_path(&cli.model, &cfg);
    let host = if cli.host == "127.0.0.1" && cfg.server.host != "127.0.0.1" {
        cfg.server.host.clone()
    } else {
        cli.host
    };
    let port = if cli.port == 8080 && cfg.server.port != 8080 {
        cfg.server.port
    } else {
        cli.port
    };

    // Determine RAG database URL: flag > --rag-config file > TOML > discovered RagConfig
    #[cfg(feature = "rag")]
    let rag_database_url = if let Some(url) = cli.rag_database_url {
        Some(url)
    } else if let Some(config_path) = cli.rag_config {
        match llama_rs::rag::RagConfig::load(Some(&config_path)) {
            Ok(config) => Some(config.connection_string().to_string()),
            Err(e) => {
                eprintln!("Warning: Failed to load RAG config: {}", e);
                cfg.server.rag_database_url.clone()
            }
        }
    } else if cfg.server.rag_database_url.is_some() {
        cfg.server.rag_database_url.clone()
    } else {
        match llama_rs::rag::RagConfig::load(None::<&str>) {
            Ok(config) if !config.connection_string().is_empty() => {
                Some(config.connection_string().to_string())
            }
            _ => None,
        }
    };

    if let Err(e) = run(
        &model_path,
        &host,
        port,
        cfg.generation.max_context_len,
        #[cfg(feature = "rag")]
        rag_database_url,
    ) {
        eprintln!("Error: {}", e);
        std::process::exit(1);
    }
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
