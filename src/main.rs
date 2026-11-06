use std::io::{self, BufRead, Write};
use std::sync::Arc;

use clap::{Parser, Subcommand};
use llama_rs::Model;
use llama_rs::cli_args::DistributedArgs;
use llama_rs::config::{Config, resolve_model_path};
use llama_rs::engine::{ChatEngine, Engine, EngineConfig};
use llama_rs::gguf::{GgufFile, MetadataValue};
#[cfg(feature = "huggingface")]
use llama_rs::huggingface::{HfClient, RepoType, format_bytes};
use llama_rs::model::ModelLoader;

#[derive(Parser)]
#[command(name = "llama-rs")]
#[command(about = "High-performance LLM inference engine with GGUF support", long_about = None)]
#[command(version)]
struct Cli {
    /// Path to TOML configuration file.
    /// Searches llama-rs.toml, config/llama-rs.toml, .llama-rs.toml by default.
    #[arg(short, long, global = true, env = "LLAMA_CONFIG")]
    config: Option<String>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Show information about a model file (GGUF or ONNX)
    Info {
        /// Path to the model file (.gguf or .onnx)
        model: String,

        /// Show all metadata (verbose)
        #[arg(short, long)]
        verbose: bool,
    },

    /// Convert a SafeTensors checkpoint to GGUF, quantizing as it goes
    Convert {
        /// Source: a local SafeTensors directory, or `owner/repo` to fetch
        /// from HuggingFace
        source: String,

        /// Output .gguf path. With --max-shard-size this is the stem the
        /// `-00001-of-000NN` names are derived from.
        #[arg(short, long)]
        output: String,

        /// Quantization for ordinary weights: q4_k (default), q5_k, q6_k,
        /// q8_0, f32, bf16, f16. Routers and the MTP head are forced to Q8_0
        /// for block quantizations (bf16/f16 take the source dtype), 1-D
        /// tensors stay F32, and anything the block size cannot divide steps
        /// down a tier.
        #[arg(long, default_value = "q4_k")]
        quantize: String,

        /// Split the output once a shard reaches this size, e.g. `4G`
        #[arg(long)]
        max_shard_size: Option<String>,

        /// Where to put downloaded shards when SOURCE is a repo id.
        /// Needs room for one input shard, not the whole checkpoint.
        #[arg(long)]
        scratch: Option<String>,

        /// Start over rather than continuing from an existing manifest
        #[arg(long)]
        no_resume: bool,

        /// Quantization worker threads [default: every core]
        #[arg(long)]
        threads: Option<usize>,
    },

    /// Run inference on a model
    Run {
        /// Path to the model file (.gguf or .onnx)
        model: String,

        /// Prompt text
        #[arg(short, long)]
        prompt: Option<String>,

        /// Number of tokens to generate [default: from config, else 512]
        #[arg(short, long)]
        n_predict: Option<usize>,

        /// Temperature for sampling (0.0 = greedy) [default: from config, else 0.7]
        #[arg(short, long)]
        temperature: Option<f32>,

        /// Top-K sampling (0 = disabled) [default: from config, else 40]
        #[arg(long)]
        top_k: Option<usize>,

        /// Top-P (nucleus) sampling [default: from config, else 0.95]
        #[arg(long)]
        top_p: Option<f32>,

        /// Repetition penalty [default: from config, else 1.1]
        #[arg(long)]
        repeat_penalty: Option<f32>,

        /// Random seed (optional)
        #[arg(long)]
        seed: Option<u64>,

        /// MTP speculative decoding (DeepSeek V3 models with an MTP head;
        /// greedy sampling only)
        #[arg(long)]
        mtp: bool,

        /// DSpark speculative decoding (DeepSeek V4.1 models with attached
        /// draft weights from the ST sidecar; greedy sampling only)
        #[arg(long)]
        dspark: bool,

        /// Use Hailo AI accelerator for inference
        #[arg(long)]
        hailo: bool,

        /// Directory containing pre-compiled HEF files for Hailo
        #[arg(long)]
        hef_dir: Option<String>,

        /// Path to external tokenizer (tokenizer.json or .gguf file)
        #[arg(long)]
        tokenizer: Option<String>,

        /// KV cache type: f32 (default), turboquant2 (2-bit MSE), turboquant3 (3-bit MSE),
        /// turboquant2-qjl (2-bit with QJL correction), turboquant3-qjl (3-bit with QJL).
        /// TurboQuant applies to distributed shards only; single-node runs use f32.
        #[arg(long, default_value = "f32")]
        kv_cache_type: String,

        /// `--distributed`, `--gpu`, `--ctx-len`, `--dsa[-topk]` and the
        /// streaming knobs, declared once in the library so
        /// `llama-rs-server` takes exactly the same flags.
        #[command(flatten)]
        // Boxed: this bundles ~450 bytes of streaming and cluster options,
        // and every other `Commands` variant would otherwise carry that
        // weight too (clippy::large_enum_variant). `clap` flattens through
        // a `Box` and field access derefs, so nothing else changes.
        dist: Box<DistributedArgs>,
    },

    /// Interactive chat mode (local model or remote server)
    Chat {
        /// Path to the model file (not needed when using --server)
        model: Option<String>,

        /// Connect to a remote OpenAI-compatible server instead of loading a local model.
        /// Example: --server http://192.168.1.4:8080
        #[arg(long, env = "LLAMA_SERVER")]
        server: Option<String>,

        /// Bearer token sent as `Authorization: Bearer <key>` to the remote server.
        /// Required when the server is fronted by an auth proxy (e.g. nginx).
        #[arg(long, env = "LLAMA_API_KEY")]
        api_key: Option<String>,

        /// System prompt (instructions for the model)
        #[arg(long)]
        system: Option<String>,

        /// Maximum tokens to generate per response [default: from config, else 512]
        #[arg(short, long)]
        n_predict: Option<usize>,

        /// Temperature for sampling [default: from config, else 0.7]
        #[arg(short, long)]
        temperature: Option<f32>,

        /// Top-K sampling [default: from config, else 40]
        #[arg(long)]
        top_k: Option<usize>,

        /// Top-P (nucleus) sampling [default: from config, else 0.95]
        #[arg(long)]
        top_p: Option<f32>,

        /// Repetition penalty [default: from config, else 1.1]
        #[arg(long)]
        repeat_penalty: Option<f32>,

        /// Random seed (optional)
        #[arg(long)]
        seed: Option<u64>,

        /// Use GPU acceleration (CUDA)
        #[arg(long)]
        gpu: bool,

        /// Use Hailo AI accelerator for inference
        #[arg(long)]
        hailo: bool,

        /// Directory containing pre-compiled HEF files for Hailo
        #[arg(long)]
        hef_dir: Option<String>,

        /// Path to external tokenizer (tokenizer.json or .gguf file)
        #[arg(long)]
        tokenizer: Option<String>,

        /// KV cache type: f32 (default), turboquant2, turboquant3, turboquant2-qjl, turboquant3-qjl
        /// (TurboQuant applies to distributed shards only; single-node runs use f32)
        #[arg(long, default_value = "f32")]
        kv_cache_type: String,
    },

    /// Quantize a model to a different format
    Quantize {
        /// Path to the input GGUF model file
        input: String,

        /// Path to the output GGUF model file
        output: String,

        /// Target quantization type (q4_0, q4_1, q5_0, q5_1, q8_0, q2_k, q3_k, q4_k, q5_k, q6_k)
        #[arg(short = 't', long, default_value = "q4_0")]
        qtype: String,

        /// Number of threads to use
        #[arg(long)]
        threads: Option<usize>,
    },

    /// Show system information and capabilities
    SysInfo,

    /// Benchmark model performance
    Bench {
        /// Path to the GGUF model file
        model: String,

        /// Number of prompt tokens to process [default: from config, else 512]
        #[arg(short = 'p', long)]
        n_prompt: Option<usize>,

        /// Number of tokens to generate [default: from config, else 128]
        #[arg(short = 'n', long)]
        n_gen: Option<usize>,

        /// Number of repetitions for averaging [default: from config, else 3]
        #[arg(short, long)]
        repetitions: Option<usize>,

        /// Number of threads to use
        #[arg(long)]
        threads: Option<usize>,
    },

    /// Extract embeddings from text
    Embed {
        /// Path to the GGUF model file
        model: String,

        /// Text to embed
        #[arg(short, long)]
        text: String,

        /// Output format (json, raw)
        #[arg(long, default_value = "json")]
        format: String,
    },

    /// Download a model from HuggingFace Hub
    #[cfg(feature = "huggingface")]
    Download {
        /// HuggingFace repository (e.g., "Qwen/Qwen2.5-0.5B-Instruct-GGUF")
        repo: String,

        /// Specific file to download (optional, lists available files if not specified)
        #[arg(short, long)]
        file: Option<String>,

        /// Download directory (uses system cache by default)
        #[arg(short, long)]
        output: Option<String>,

        /// Force re-download even if file exists
        #[arg(long)]
        force: bool,
    },

    /// Manage local model cache
    #[cfg(feature = "huggingface")]
    Models {
        #[command(subcommand)]
        action: ModelAction,
    },

    /// RAG (Retrieval-Augmented Generation) operations
    #[cfg(feature = "rag")]
    Rag {
        #[command(subcommand)]
        action: RagAction,
    },

    /// Generate an example TOML configuration file
    #[command(name = "init-config")]
    InitConfig {
        /// Output path for the configuration file
        #[arg(short, long, default_value = "llama-rs.toml")]
        output: String,
    },

    /// Generate and install man pages
    Manpages {
        /// Output directory for man pages.
        /// Typical locations: /usr/local/share/man/man1, ~/.local/share/man/man1
        #[arg(default_value = ".")]
        output_dir: String,
    },

    /// Start a distributed inference shard server
    #[cfg(feature = "distributed")]
    Shard {
        /// Port to listen on
        #[arg(short, long, default_value = "50051")]
        port: u16,

        /// Host address to bind to (`::`: every IPv4 and IPv6 address;
        /// `0.0.0.0`: every IPv4 one) [default: `::` for a shard that joins
        /// (`--mdns`/`--root`; it then requires the cluster secret on every
        /// state-changing call), `0.0.0.0` otherwise]
        #[arg(long)]
        host: Option<String>,

        /// Shard name (for identification in logs)
        #[arg(long, default_value = "shard")]
        name: String,

        /// Use GPU acceleration if available
        #[arg(long)]
        gpu: bool,

        /// Find the cluster's root node over mDNS and join it, instead of
        /// waiting to be listed in a cluster TOML. The root is a node run with
        /// `--distributed mdns[:CLUSTER[:N]][,OPTION...]` (or a TOML with
        /// `[discovery]`).
        #[arg(long)]
        mdns: bool,

        /// Join the root at this address by IP (`HOST`, `HOST:PORT`; the
        /// root's join port defaults to 50050). With --mdns the shard also
        /// joins here after --mdns-wait seconds (a no-op if it is the root
        /// mDNS found; held off while another root holds the shard);
        /// without it, the shard joins here directly.
        #[arg(long, value_name = "HOST[:PORT]")]
        root: Option<String>,

        /// Seconds mDNS gets to find a root before falling back to --root
        /// [default: 5]
        #[arg(long)]
        mdns_wait: Option<u64>,

        /// Cluster name to join (with --mdns or --root) [default: default]
        #[arg(long)]
        cluster: Option<String>,

        /// Pipeline-order hint when joining: shards are ordered by
        /// (rank, name, address) [default: 0]
        #[arg(long)]
        rank: Option<u32>,

        /// Host or IP the root should dial this shard at (default: the
        /// `--host` this shard is bound to when that is one specific address,
        /// else the address this shard's join arrived from)
        #[arg(long)]
        advertise_host: Option<String>,

        /// The cluster's shared secret for joining (`env:VAR` or
        /// `file:/path`, at least 32 bytes, the same as the root's)
        /// [default: env:LLAMA_RS_CLUSTER_SECRET]
        #[arg(long, value_name = "SPEC")]
        secret: Option<String>,
    },

    /// List llama-rs cluster roots and gateways advertising on the local
    /// network (mDNS)
    #[cfg(feature = "distributed")]
    Discover {
        /// Seconds to listen for advertisements
        #[arg(long, default_value = "3")]
        timeout: u64,
    },

    /// Start a V41 expert-parallel worker serving one expert range
    /// (e.g. `--experts 128-255` on `:50052`). The worker holds ONLY its
    /// range resident and serves `DispatchExperts`/`GetCapabilities`; the
    /// spark1 coordinator runs the rest.
    #[cfg(feature = "distributed")]
    #[command(name = "expert-shard")]
    ExpertShard {
        /// Path to the GGUF checkpoint on THIS worker's disk
        #[arg(long)]
        model: String,

        /// Owned expert range, INCLUSIVE on both ends (e.g. `128-255`)
        #[arg(long)]
        experts: String,

        /// Port to listen on
        #[arg(short, long, default_value = "50052")]
        port: u16,

        /// Host address to bind to
        #[arg(long, default_value = "0.0.0.0")]
        host: String,

        /// Worker name (for identification in logs and errors)
        #[arg(long, default_value = "expert-shard")]
        name: String,
    },

    /// Show status of a distributed inference cluster
    #[cfg(feature = "distributed")]
    #[command(name = "cluster")]
    Cluster {
        /// Path to cluster TOML configuration file
        #[arg(short, long)]
        config: String,
    },

    /// Show Hailo device information
    #[cfg(feature = "hailo")]
    HailoInfo,

    /// Run a council of experts — a multi-round debate across network
    /// agents, synthesized into a single answer.
    #[cfg(feature = "council")]
    Council {
        /// Path to the council TOML config file.
        #[arg(short, long)]
        config: String,

        /// Prompt to deliberate on. If omitted, reads from stdin.
        #[arg(short, long)]
        prompt: Option<String>,

        /// Emit the full structured transcript as NDJSON to stdout
        /// instead of just the final synthesized answer.
        #[arg(long)]
        transcript: bool,
    },
}

/// RAG subcommands
#[cfg(feature = "rag")]
#[derive(Subcommand)]
enum RagAction {
    /// Initialize RAG database table
    Init {
        /// Path to TOML config file (optional, also checks rag.toml)
        #[arg(short, long)]
        config: Option<String>,

        /// PostgreSQL connection string (overrides config file)
        #[arg(long, env = "RAG_DATABASE_URL")]
        database_url: Option<String>,

        /// Embeddings table name (overrides config file)
        #[arg(long)]
        table: Option<String>,

        /// Embedding dimension (overrides config file)
        #[arg(long)]
        dim: Option<usize>,
    },

    /// Index documents into the vector store
    Index {
        /// Path to file or directory to index
        path: String,

        /// Path to TOML config file
        #[arg(short, long)]
        config: Option<String>,

        /// PostgreSQL connection string (overrides config file)
        #[arg(long, env = "RAG_DATABASE_URL")]
        database_url: Option<String>,

        /// Embeddings table name (overrides config file)
        #[arg(long)]
        table: Option<String>,

        /// Chunk size in characters
        #[arg(long, default_value = "500")]
        chunk_size: usize,

        /// Chunk overlap in characters
        #[arg(long, default_value = "50")]
        chunk_overlap: usize,
    },

    /// Search the vector store
    Search {
        /// Search query
        query: String,

        /// Path to TOML config file
        #[arg(short, long)]
        config: Option<String>,

        /// PostgreSQL connection string (overrides config file)
        #[arg(long, env = "RAG_DATABASE_URL")]
        database_url: Option<String>,

        /// Embeddings table name (overrides config file)
        #[arg(long)]
        table: Option<String>,

        /// Number of results (overrides config file)
        #[arg(short, long)]
        limit: Option<usize>,

        /// Metadata filters (can be specified multiple times)
        /// Format: field=value, field!=value, field>value, field>=value,
        ///         field<value, field<=value, field~value (contains),
        ///         field^value (starts with), field$value (ends with),
        ///         field? (exists), !field? (not exists)
        #[arg(short = 'f', long = "filter", value_name = "FILTER")]
        filters: Vec<String>,
    },

    /// List unique values for a metadata field
    ListValues {
        /// Metadata field to list values for
        field: String,

        /// Path to TOML config file
        #[arg(short, long)]
        config: Option<String>,

        /// PostgreSQL connection string (overrides config file)
        #[arg(long, env = "RAG_DATABASE_URL")]
        database_url: Option<String>,

        /// Embeddings table name (overrides config file)
        #[arg(long)]
        table: Option<String>,

        /// Maximum values to return
        #[arg(short, long, default_value = "50")]
        limit: usize,
    },

    /// Delete documents matching a filter
    Delete {
        /// Path to TOML config file
        #[arg(short, long)]
        config: Option<String>,

        /// PostgreSQL connection string (overrides config file)
        #[arg(long, env = "RAG_DATABASE_URL")]
        database_url: Option<String>,

        /// Embeddings table name (overrides config file)
        #[arg(long)]
        table: Option<String>,

        /// Metadata filters (required, can be specified multiple times)
        #[arg(short = 'f', long = "filter", value_name = "FILTER", required = true)]
        filters: Vec<String>,

        /// Skip confirmation prompt
        #[arg(long)]
        force: bool,
    },

    /// Show RAG database statistics
    Stats {
        /// Path to TOML config file
        #[arg(short, long)]
        config: Option<String>,

        /// PostgreSQL connection string (overrides config file)
        #[arg(long, env = "RAG_DATABASE_URL")]
        database_url: Option<String>,

        /// Embeddings table name (overrides config file)
        #[arg(long)]
        table: Option<String>,
    },

    /// Generate an example configuration file
    GenConfig {
        /// Output path for the config file
        #[arg(short, long, default_value = "rag.toml")]
        output: String,
    },

    // =========================================================================
    // Knowledge Base Commands (Bedrock-style API)
    // =========================================================================
    /// Create a declared knowledge base's table (`knowledge_bases` in the
    /// config file, else `default`)
    #[command(name = "kb-create")]
    KbCreate {
        /// Knowledge base id, as declared in the config file
        name: String,

        /// Path to TOML config file
        #[arg(short, long)]
        config: Option<String>,
    },

    /// Ingest data into a knowledge base
    #[command(name = "kb-ingest")]
    KbIngest {
        /// Knowledge base name
        #[arg(short, long)]
        name: String,

        /// Path to file or directory to ingest
        path: String,

        /// Path to TOML config file
        #[arg(short, long)]
        config: Option<String>,

        /// File pattern for directories (e.g., "*.md")
        #[arg(long)]
        pattern: Option<String>,

        /// Recursive directory search (`--recursive=false` for the
        /// directory's own files only; a bare `--recursive` is true)
        #[arg(
            long,
            default_value_t = true,
            action = clap::ArgAction::Set,
            num_args = 0..=1,
            require_equals = true,
            default_missing_value = "true"
        )]
        recursive: bool,

        /// Also remove the chunks of files once ingested from under the
        /// directory that no longer exist on this host (deleted since, from
        /// a directory that is still there). Leave off when other hosts or
        /// pipelines ingest into the same knowledge base: a file absent
        /// here may be theirs. A whole removed directory is not pruned:
        /// `kb-delete --path` removes it.
        #[arg(long)]
        prune: bool,

        /// Chunking strategy: none, fixed, semantic, hierarchical
        #[arg(long, default_value = "fixed")]
        chunking: String,

        /// Max tokens per chunk (for fixed/semantic chunking)
        #[arg(long, default_value = "300")]
        max_tokens: usize,

        /// Overlap percentage (for fixed/hierarchical chunking)
        #[arg(long, default_value = "20")]
        overlap: u8,
    },

    /// Query a knowledge base (retrieve only)
    #[command(name = "kb-retrieve")]
    KbRetrieve {
        /// Query text
        query: String,

        /// Knowledge base name
        #[arg(short, long)]
        name: String,

        /// Path to TOML config file
        #[arg(short, long)]
        config: Option<String>,

        /// Maximum results (default: the config's search.max_results)
        #[arg(short, long)]
        limit: Option<usize>,

        /// Minimum similarity score (default: the config's
        /// search.min_similarity)
        #[arg(long)]
        min_score: Option<f32>,
    },

    /// Retrieve and generate (RAG pipeline)
    #[command(name = "kb-rag")]
    KbRetrieveAndGenerate {
        /// Query text
        query: String,

        /// Knowledge base name
        #[arg(short, long)]
        name: String,

        /// Path to TOML config file
        #[arg(short, long)]
        config: Option<String>,

        /// Maximum results to retrieve (default: the config's
        /// search.max_results)
        #[arg(short, long)]
        limit: Option<usize>,

        /// Custom prompt template (use {context} and {query} placeholders)
        #[arg(long)]
        prompt_template: Option<String>,

        /// Show citations (`--citations=false` to hide them)
        #[arg(
            long,
            default_value_t = true,
            action = clap::ArgAction::Set,
            num_args = 0..=1,
            require_equals = true,
            default_missing_value = "true"
        )]
        citations: bool,
    },

    /// Rebuild a knowledge base's indexes that differ from the config file
    /// (after changing the distance metric, index type or index
    /// parameters): built aside and swapped in, the old index serving
    /// until then
    #[command(name = "kb-reindex")]
    KbReindex {
        /// Knowledge base name
        #[arg(short, long)]
        name: String,

        /// Path to TOML config file
        #[arg(short, long)]
        config: Option<String>,
    },

    /// Show knowledge base statistics
    #[command(name = "kb-stats")]
    KbStats {
        /// Knowledge base name
        #[arg(short, long)]
        name: String,

        /// Path to TOML config file
        #[arg(short, long)]
        config: Option<String>,
    },

    /// Delete a knowledge base
    #[command(name = "kb-delete")]
    KbDelete {
        /// Knowledge base name
        #[arg(short, long)]
        name: String,

        /// Path to TOML config file
        #[arg(short, long)]
        config: Option<String>,

        /// Delete only the chunks stored under this exact source (a
        /// document id, or one file's `Source:` as kb-ingest printed it),
        /// instead of the whole knowledge base
        #[arg(long, conflicts_with = "path")]
        source: Option<String>,

        /// Delete only the chunks ingested from this file or directory
        /// (a directory: every file under it), resolved the way kb-ingest
        /// stored it (it need not still exist)
        #[arg(long)]
        path: Option<String>,

        /// Skip confirmation
        #[arg(long)]
        force: bool,
    },
}

#[cfg(feature = "huggingface")]
#[derive(Subcommand)]
enum ModelAction {
    /// List all cached models
    List,

    /// Search for models on HuggingFace Hub
    Search {
        /// Search query
        query: String,

        /// Maximum number of results
        #[arg(short, long, default_value = "10")]
        limit: usize,
    },

    /// Show cache information
    CacheInfo,

    /// Clear the model cache
    ClearCache {
        /// Skip confirmation prompt
        #[arg(short, long)]
        yes: bool,
    },

    /// List GGUF files in a HuggingFace repository
    ListFiles {
        /// HuggingFace repository (e.g., "Qwen/Qwen2.5-0.5B-Instruct-GGUF")
        repo: String,
    },
}

fn main() {
    llama_rs::logging::install_tracing();
    let cli = Cli::parse();

    // Load configuration with precedence: CLI > env > config file > defaults
    let cfg = match Config::load(cli.config.as_deref()) {
        Ok(c) => c,
        Err(e) => {
            // Only fatal if the user explicitly passed --config
            if cli.config.is_some() {
                eprintln!("Error loading config: {}", e);
                std::process::exit(1);
            }
            Config::default()
        }
    };

    match cli.command {
        Commands::Convert {
            source,
            output,
            quantize,
            max_shard_size,
            scratch,
            no_resume,
            threads,
        } => {
            if let Err(e) = run_convert(
                &source,
                &output,
                &quantize,
                max_shard_size.as_deref(),
                scratch.as_deref(),
                !no_resume,
                threads,
            ) {
                eprintln!("Conversion failed: {e}");
                std::process::exit(1);
            }
        }

        Commands::Info { model, verbose } => {
            let model_path = resolve_model_path(&model, &cfg);
            if let Err(e) = show_info(&model_path, verbose) {
                eprintln!("Error: {}", e);
                std::process::exit(1);
            }
        }
        Commands::Run {
            model,
            prompt,
            n_predict,
            temperature,
            top_k,
            top_p,
            repeat_penalty,
            seed,
            mtp,
            dspark,
            hailo: _hailo,
            hef_dir: _hef_dir,
            tokenizer,
            kv_cache_type,
            dist,
        } => {
            let mut config = cfg.to_engine_config(Some(&model));
            config.kv_cache_type = llama_rs::config::parse_kv_cache_type(&kv_cache_type);
            config.max_tokens = n_predict.unwrap_or(config.max_tokens);
            config.temperature = temperature.unwrap_or(config.temperature);
            config.top_k = top_k.unwrap_or(config.top_k);
            config.top_p = top_p.unwrap_or(config.top_p);
            config.repeat_penalty = repeat_penalty.unwrap_or(config.repeat_penalty);
            config.seed = seed.or(config.seed);
            config.tokenizer_path = tokenizer;
            config.use_mtp = mtp || config.use_mtp;
            config.use_dspark = dspark || config.use_dspark;
            let model_path = resolve_model_path(&model, &cfg);
            // `--distributed`, `--gpu`, `--ctx-len`, `--dsa[-topk]` and the
            // streaming knobs are folded in by the shared group so this and
            // `llama-rs-server` cannot disagree about what they mean.
            if let Err(e) = dist.apply(&mut config, &model_path, dist.distributed.as_deref()) {
                eprintln!("Error: {e}");
                std::process::exit(1);
            }
            #[cfg(feature = "hailo")]
            {
                if _hailo {
                    let mut hc = llama_rs::backend::hailo::HailoConfig::default();
                    if let Some(ref dir) = _hef_dir {
                        hc.hef_dir = Some(std::path::PathBuf::from(dir));
                    }
                    config.hailo_config = Some(hc);
                    config.use_gpu = true;
                }
            }
            if let Err(e) = run_inference(&model_path, prompt.as_deref(), config) {
                eprintln!("Error: {}", e);
                std::process::exit(1);
            }
        }
        Commands::Chat {
            model,
            server,
            api_key,
            system,
            n_predict,
            temperature,
            top_k,
            top_p,
            repeat_penalty,
            seed,
            gpu,
            hailo: _hailo,
            hef_dir: _hef_dir,
            tokenizer,
            kv_cache_type,
        } => {
            // Determine server URL: --server flag > config file > none
            let server_url = server.or_else(|| cfg.server.host_url());

            if let Some(url) = server_url {
                // Remote mode: connect to server
                #[cfg(feature = "client")]
                {
                    let system_prompt = system.or(cfg.chat.system_prompt.clone());
                    if let Err(e) = run_remote_chat(
                        &url,
                        system_prompt.as_deref(),
                        n_predict.or(cfg.chat.max_tokens).unwrap_or(512),
                        temperature.or(cfg.chat.temperature).unwrap_or(0.7),
                        // Same resolution the LOCAL chat path uses, rather
                        // than a hardcoded 0.9: `to_chat_engine_config` layers
                        // `[chat]` over `[generation]`, whose default is 0.95.
                        // Hardcoding here meant `chat --server` silently used a
                        // different nucleus than `chat` against the same config
                        // — a divergence a user could not predict or see.
                        top_p.or(cfg.chat.top_p).unwrap_or(cfg.generation.top_p),
                        api_key.as_deref(),
                    ) {
                        eprintln!("Error: {}", e);
                        std::process::exit(1);
                    }
                }
                #[cfg(not(feature = "client"))]
                {
                    // Only the `client` build connects with these.
                    let _ = (url, api_key);
                    eprintln!("Error: Remote chat requires the 'client' feature.");
                    eprintln!("Compile with: cargo build --features client");
                    std::process::exit(1);
                }
            } else {
                // Local mode: load model
                let model = model.unwrap_or_else(|| {
                    cfg.model.path.clone().unwrap_or_else(|| {
                        eprintln!(
                            "Error: No model specified. Provide a model path or use --server."
                        );
                        eprintln!("Usage: llama-rs chat <MODEL> or llama-rs chat --server <URL>");
                        std::process::exit(1);
                    })
                });
                let mut config = cfg.to_chat_engine_config(Some(&model));
                config.max_tokens = n_predict.unwrap_or(config.max_tokens);
                config.temperature = temperature.unwrap_or(config.temperature);
                config.top_k = top_k.unwrap_or(config.top_k);
                config.top_p = top_p.unwrap_or(config.top_p);
                config.repeat_penalty = repeat_penalty.unwrap_or(config.repeat_penalty);
                config.seed = seed.or(config.seed);
                config.use_gpu = gpu || config.use_gpu;
                config.tokenizer_path = tokenizer;
                config.kv_cache_type = llama_rs::config::parse_kv_cache_type(&kv_cache_type);
                #[cfg(feature = "hailo")]
                {
                    if _hailo {
                        let mut hc = llama_rs::backend::hailo::HailoConfig::default();
                        if let Some(ref dir) = _hef_dir {
                            hc.hef_dir = Some(std::path::PathBuf::from(dir));
                        }
                        config.hailo_config = Some(hc);
                        config.use_gpu = true;
                    }
                }
                let system_prompt = system.or(cfg.chat.system_prompt.clone());
                if let Err(e) = run_chat(
                    &resolve_model_path(&model, &cfg),
                    system_prompt.as_deref(),
                    config,
                ) {
                    eprintln!("Error: {}", e);
                    std::process::exit(1);
                }
            }
        }
        Commands::Quantize {
            input,
            output,
            qtype,
            threads,
        } => {
            let qtype = if qtype == "q4_0" && cfg.quantize.output_type != "q4_0" {
                cfg.quantize.output_type.clone()
            } else {
                qtype
            };
            let threads = threads.or(cfg.quantize.threads);
            if let Err(e) = run_quantize(&input, &output, &qtype, threads) {
                eprintln!("Error: {}", e);
                std::process::exit(1);
            }
        }
        Commands::SysInfo => {
            show_sysinfo();
        }
        Commands::Bench {
            model,
            n_prompt,
            n_gen,
            repetitions,
            threads,
        } => {
            if let Err(e) = run_benchmark(
                &resolve_model_path(&model, &cfg),
                n_prompt.unwrap_or(cfg.bench.n_prompt),
                n_gen.unwrap_or(cfg.bench.n_gen),
                repetitions.unwrap_or(cfg.bench.repetitions),
                threads.or(cfg.bench.threads),
            ) {
                eprintln!("Error: {}", e);
                std::process::exit(1);
            }
        }
        Commands::Embed {
            model,
            text,
            format,
        } => {
            let format = if format == "json" && cfg.embed.format != "json" {
                cfg.embed.format.clone()
            } else {
                format
            };
            if let Err(e) = run_embed(&resolve_model_path(&model, &cfg), &text, &format) {
                eprintln!("Error: {}", e);
                std::process::exit(1);
            }
        }
        #[cfg(feature = "huggingface")]
        Commands::Download {
            repo,
            file,
            output,
            force,
        } => {
            if let Err(e) = run_download(&repo, file.as_deref(), output.as_deref(), force) {
                eprintln!("Error: {}", e);
                std::process::exit(1);
            }
        }
        #[cfg(feature = "huggingface")]
        Commands::Models { action } => {
            if let Err(e) = run_models_command(action) {
                eprintln!("Error: {}", e);
                std::process::exit(1);
            }
        }
        #[cfg(feature = "rag")]
        Commands::Rag { action } => {
            if let Err(e) = run_rag_command(action) {
                eprintln!("Error: {}", e);
                std::process::exit(1);
            }
        }
        Commands::InitConfig { output } => {
            if std::path::Path::new(&output).exists() {
                eprintln!("Config file already exists: {}", output);
                eprintln!("Remove it first or choose a different path with --output");
                std::process::exit(1);
            }
            if let Err(e) = std::fs::write(&output, llama_rs::config::example_config()) {
                eprintln!("Error writing config: {}", e);
                std::process::exit(1);
            }
            eprintln!("Created configuration file: {}", output);
            eprintln!("Edit it to set your model path and preferred defaults.");
        }
        Commands::Manpages { output_dir } => {
            if let Err(e) = generate_manpages(&output_dir) {
                eprintln!("Error generating man pages: {}", e);
                std::process::exit(1);
            }
        }
        #[cfg(feature = "distributed")]
        Commands::Shard {
            port,
            host,
            name,
            gpu,
            mdns,
            root,
            mdns_wait,
            cluster,
            rank,
            advertise_host,
            secret,
        } => {
            // `--mdns-wait` is how long mDNS gets before the `--root`
            // fallback: meaningless without mDNS.
            if mdns_wait.is_some() && !mdns {
                eprintln!(
                    "Error: --mdns-wait only applies with --mdns (how long mDNS gets before \
                     the --root fallback)"
                );
                std::process::exit(1);
            }
            // Joining requires the cluster secret; resolve it up front so a
            // missing one is a clear startup error, not silent refusals.
            let secret = if mdns || root.is_some() {
                match llama_rs::distributed::discovery::resolve_secret(secret.as_deref()) {
                    Ok(s) => Some(s),
                    Err(e) => {
                        eprintln!("Error: {e}");
                        std::process::exit(1);
                    }
                }
            } else {
                // A listed shard has no root to prove itself to: a secret
                // here would be silently unused, leaving the shard open
                // while the operator believes it guarded.
                if secret.is_some() {
                    eprintln!(
                        "Error: --secret is the cluster secret for JOINING (with --mdns or \
                         --root); a shard listed in a cluster TOML takes none"
                    );
                    std::process::exit(1);
                }
                // Likewise every other join setting: given without a way to
                // join, it would do nothing while the shard starts open.
                let join_only: Vec<&str> = [
                    ("--cluster", cluster.is_some()),
                    ("--rank", rank.is_some()),
                    ("--advertise-host", advertise_host.is_some()),
                    // (`--mdns-wait` without `--mdns` was refused above.)
                ]
                .into_iter()
                .filter_map(|(flag, given)| given.then_some(flag))
                .collect();
                if !join_only.is_empty() {
                    eprintln!(
                        "Error: {} only apply to a shard that joins (with --mdns or --root); \
                         this shard would start as an open, listed shard",
                        join_only.join(", ")
                    );
                    std::process::exit(1);
                }
                None
            };
            let join =
                secret.map(|secret| {
                    (
                        llama_rs::distributed::ShardIdentity {
                            secret,
                            instance_id: None, // the server's, once it exists
                            cluster: cluster.unwrap_or_else(|| {
                                llama_rs::distributed::discovery::DEFAULT_CLUSTER.to_string()
                            }),
                            name: name.clone(),
                            grpc_port: 0, // filled in once the port is bound
                            rank: rank.unwrap_or(0),
                            advertise_host,
                            backend: if gpu { "gpu".into() } else { "cpu".into() },
                        },
                        llama_rs::distributed::JoinPlan {
                            mdns,
                            root,
                            mdns_wait: std::time::Duration::from_secs(mdns_wait.unwrap_or(
                                llama_rs::distributed::discovery::DEFAULT_MDNS_WAIT_SECS,
                            )),
                            root_watch: None,
                        },
                    )
                });
            // Dual-stack by default only for a joining shard: its service is
            // guarded by the secret, and a root may dial it back over IPv6.
            // A listed shard's service is open, so it stays IPv4-only
            // unless the operator says otherwise.
            let host =
                host.unwrap_or_else(|| if join.is_some() { "::" } else { "0.0.0.0" }.to_string());
            run_shard_server(&host, port, &name, gpu, join);
        }
        #[cfg(feature = "distributed")]
        Commands::Discover { timeout } => {
            run_discover(timeout);
        }
        #[cfg(feature = "distributed")]
        Commands::ExpertShard {
            model,
            experts,
            port,
            host,
            name,
        } => {
            run_expert_shard_server(&host, port, &name, &model, &experts);
        }
        #[cfg(feature = "distributed")]
        Commands::Cluster { config } => {
            run_cluster_status(&config);
        }
        #[cfg(feature = "hailo")]
        Commands::HailoInfo => match llama_rs::backend::hailo::HailoContext::new() {
            Ok(ctx) => {
                let info = ctx.device_info();
                println!("Hailo Devices: {}", info.num_devices);
                println!("Library Version: {}", info.library_version);
            }
            Err(e) => {
                eprintln!("Hailo not available: {}", e);
                std::process::exit(1);
            }
        },
        #[cfg(feature = "council")]
        Commands::Council {
            config,
            prompt,
            transcript,
        } => {
            if let Err(e) = run_council(&config, prompt.as_deref(), transcript) {
                eprintln!("Error: {}", e);
                std::process::exit(1);
            }
        }
    }
}

/// Generate man pages using clap_mangen
fn generate_manpages(output_dir: &str) -> Result<(), Box<dyn std::error::Error>> {
    use clap::CommandFactory;
    use clap_mangen::Man;
    use std::fs;
    use std::path::Path;

    let out_dir = Path::new(output_dir);

    // Create output directory if it doesn't exist
    fs::create_dir_all(out_dir)?;

    // Generate main command man page
    let cmd = Cli::command();
    let man = Man::new(cmd.clone());
    let mut buffer = Vec::new();
    man.render(&mut buffer)?;
    let main_path = out_dir.join("llama-rs.1");
    fs::write(&main_path, buffer)?;
    eprintln!("Generated: {}", main_path.display());

    // Generate man pages for each subcommand
    for subcommand in cmd.get_subcommands() {
        let name = subcommand.get_name();
        // Skip hidden commands
        if subcommand.is_hide_set() {
            continue;
        }

        let sub_man = Man::new(subcommand.clone());
        let mut buffer = Vec::new();
        sub_man.render(&mut buffer)?;

        let filename = format!("llama-rs-{}.1", name);
        let path = out_dir.join(&filename);
        fs::write(&path, buffer)?;
        eprintln!("Generated: {}", path.display());

        // Handle nested subcommands (like "models list", "rag init", etc.)
        for nested in subcommand.get_subcommands() {
            if nested.is_hide_set() {
                continue;
            }
            let nested_name = nested.get_name();
            let nested_man = Man::new(nested.clone());
            let mut buffer = Vec::new();
            nested_man.render(&mut buffer)?;

            let filename = format!("llama-rs-{}-{}.1", name, nested_name);
            let path = out_dir.join(&filename);
            fs::write(&path, buffer)?;
            eprintln!("Generated: {}", path.display());
        }
    }

    eprintln!();
    eprintln!("Man pages generated in: {}", out_dir.display());
    eprintln!();
    eprintln!("To install system-wide (requires sudo):");
    eprintln!(
        "  sudo cp {}/*.1 /usr/local/share/man/man1/",
        out_dir.display()
    );
    eprintln!("  sudo mandb");
    eprintln!();
    eprintln!("Or install for current user:");
    eprintln!("  mkdir -p ~/.local/share/man/man1");
    eprintln!("  cp {}/*.1 ~/.local/share/man/man1/", out_dir.display());
    eprintln!("  mandb -u");

    Ok(())
}

// ============================================================================
// Config merge helpers
// ============================================================================

// Precedence is `Option::unwrap_or`/`or` at each use site: the flags carry no
// clap `default_value`, so `Some` means the user actually typed it and always
// wins, per `config.rs`'s documented "CLI arguments (always win)". The
// previous helpers compared the parsed value against clap's default and
// treated a match as "not passed", so `--top-k 40` (or any flag explicitly
// set to its own default) silently lost to the config file.

fn run_inference(
    model_path: &str,
    prompt: Option<&str>,
    config: EngineConfig,
) -> Result<(), Box<dyn std::error::Error>> {
    // A distributed model bridges into async with `block_in_place` on every
    // forward, which needs a multi-thread runtime worker underneath it. Enter
    // one here and re-enter this function inside it; the second pass finds a
    // runtime and proceeds normally.
    #[cfg(feature = "distributed")]
    if config.distributed_cluster.is_some()
        && llama_rs::distributed::multi_thread_runtime().is_none()
    {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()?;
        let owned_path = model_path.to_string();
        let owned_prompt = prompt.map(str::to_string);
        return rt.block_on(async move {
            tokio::task::block_in_place(move || {
                run_inference(&owned_path, owned_prompt.as_deref(), config)
            })
        });
    }
    #[cfg(not(feature = "distributed"))]
    if config.distributed_cluster.is_some() {
        return Err("--distributed requires a build with --features distributed".into());
    }

    if let Ok(gguf) = GgufFile::open(model_path)
        && let Some(arch_str) = gguf.data.get_string("general.architecture")
    {
        let arch = llama_rs::model::Architecture::from_gguf_str(arch_str);
        if arch.is_encoder_only() {
            eprintln!(
                "Note: {} is an encoder-only model ({}). Running embeddings instead of text generation.",
                model_path.rsplit('/').next().unwrap_or(model_path),
                arch.as_str()
            );
            eprintln!("Use `llama-rs embed` for embedding extraction.\n");
            let text = prompt.unwrap_or("Hello");
            return run_embed(model_path, text, "json");
        }
    }

    let n_predict = config.max_tokens;
    // Captured before the move: the run summary below needs to know whether
    // this was a cluster run to attribute its GPU counters correctly.
    let is_distributed = config.distributed_cluster.is_some();
    let mut engine_config = config;
    engine_config.model_path = model_path.to_string();
    let use_mtp = engine_config.use_mtp;
    let use_dspark = engine_config.use_dspark;
    let engine = Engine::load(engine_config)?;

    let raw_prompt = prompt.unwrap_or("Hello");

    print!("{}", raw_prompt);
    io::stdout().flush()?;

    // MTP/DSpark speculative decoding runs through the non-streaming
    // generate() (the speculative loops verify tokens in blocks, so
    // per-token streaming does not apply).
    if use_mtp || use_dspark {
        let text = engine.generate(raw_prompt, n_predict)?;
        println!("{}", text);
        if let Some(store) = engine.expert_store() {
            store.on_generation_end();
        }
        return Ok(());
    }

    let mut count = 0;
    for token_result in engine.generate_streaming(raw_prompt, n_predict) {
        let text = token_result?;
        print!("{}", text);
        io::stdout().flush()?;
        count += 1;
    }

    println!();
    eprintln!("\nGenerated {} tokens", count);
    if let Some((hits, fallbacks)) = engine.backend().gpu_stats() {
        // These count THIS process's own dispatches. In a cluster run the
        // transformer layers execute on the shards, and all this backend
        // does locally is the embedding, final norm and LM head -- so the
        // line reads "0 hits, N cpu fallbacks" even when every shard is
        // running its layers on its GPU. Say whose numbers they are, or
        // the next person reads a working GPU cluster as a broken one.
        if is_distributed {
            eprintln!(
                "GPU dispatch (this node's embedding/LM head only; the shards \
                 report their own): {hits} hits, {fallbacks} cpu fallbacks"
            );
        } else {
            eprintln!("GPU dispatch: {hits} hits, {fallbacks} cpu fallbacks");
        }
    }
    if let Some(store) = engine.expert_store() {
        store.on_generation_end();
        let stats = store.stats();
        // eprintln, not tracing: this is requested output, not a log
        // record -- the perf report reads these counters, so they must
        // appear whatever RUST_LOG says.
        eprintln!("Streaming expert store stats: {:?}", stats);
    }

    Ok(())
}

fn run_chat(
    model_path: &str,
    system_prompt: Option<&str>,
    config: EngineConfig,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut engine_config = config;
    engine_config.model_path = model_path.to_string();
    let engine = Engine::load(engine_config)?;

    let system_text = system_prompt.unwrap_or("You are a helpful AI assistant.");
    let mut chat = ChatEngine::new(engine, Some(system_text.to_string()));

    // Print chat header
    eprintln!();
    eprintln!("╭─────────────────────────────────────────────────────────────────╮");
    eprintln!("│                     Interactive Chat Mode                        │");
    eprintln!("├─────────────────────────────────────────────────────────────────┤");
    eprintln!("│ Commands:                                                        │");
    eprintln!("│   /clear  - Clear conversation history                           │");
    eprintln!("│   /system - Show/set system prompt                               │");
    eprintln!("│   /help   - Show this help                                       │");
    eprintln!("│   /quit   - Exit chat                                            │");
    eprintln!("╰─────────────────────────────────────────────────────────────────╯");
    eprintln!();
    eprintln!("System: {}", system_text);
    eprintln!();

    let stdin = io::stdin();
    let mut reader = stdin.lock();

    loop {
        // Print prompt
        print!("You: ");
        io::stdout().flush()?;

        // Read user input
        let mut input = String::new();
        if reader.read_line(&mut input)? == 0 {
            // EOF
            break;
        }
        let input = input.trim();

        if input.is_empty() {
            continue;
        }

        // Handle commands
        if input.starts_with('/') {
            match input.to_lowercase().as_str() {
                "/quit" | "/exit" | "/q" => {
                    eprintln!("Goodbye!");
                    break;
                }
                "/clear" => {
                    chat.clear_history();
                    eprintln!("Conversation cleared.");
                    continue;
                }
                "/help" => {
                    eprintln!("Commands:");
                    eprintln!("  /clear  - Clear conversation history");
                    eprintln!("  /system - Show system prompt");
                    eprintln!("  /quit   - Exit chat");
                    continue;
                }
                "/system" => {
                    eprintln!("System prompt: {}", chat.system_prompt());
                    continue;
                }
                _ => {
                    eprintln!(
                        "Unknown command: {}. Type /help for available commands.",
                        input
                    );
                    continue;
                }
            }
        }

        // Generate and stream the response
        print!("\nAssistant: ");
        io::stdout().flush()?;

        let stream = chat.chat_streaming(input)?;
        for token_result in stream {
            let text = token_result?;
            print!("{}", text);
            io::stdout().flush()?;
        }
        if let Some(store) = chat.engine().expert_store() {
            store.on_generation_end();
        }

        println!();
        println!();
    }

    Ok(())
}

/// Remote chat mode: connect to an OpenAI-compatible server
#[cfg(feature = "client")]
fn run_remote_chat(
    server_url: &str,
    system_prompt: Option<&str>,
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
    api_key: Option<&str>,
) -> Result<(), Box<dyn std::error::Error>> {
    use llama_rs::client::RemoteChatClient;

    let mut client = RemoteChatClient::new(
        server_url,
        system_prompt,
        temperature,
        max_tokens,
        top_p,
        api_key,
    )?;

    let system_text = client.system_prompt().to_string();
    let model_name = client.model_name().to_string();

    // Print chat header
    eprintln!();
    eprintln!("╭─────────────────────────────────────────────────────────────────╮");
    eprintln!("│                 Interactive Chat Mode (Remote)                    │");
    eprintln!("├─────────────────────────────────────────────────────────────────┤");
    eprintln!("│ Server: {:<56}│", server_url);
    eprintln!("│ Model:  {:<56}│", &model_name[..model_name.len().min(56)]);
    eprintln!("├─────────────────────────────────────────────────────────────────┤");
    eprintln!("│ Commands:                                                        │");
    eprintln!("│   /clear  - Clear conversation history                           │");
    eprintln!("│   /system - Show system prompt                                   │");
    eprintln!("│   /help   - Show this help                                       │");
    eprintln!("│   /quit   - Exit chat                                            │");
    eprintln!("╰─────────────────────────────────────────────────────────────────╯");
    eprintln!();
    eprintln!("System: {}", system_text);
    eprintln!();

    let stdin = io::stdin();
    let mut reader = stdin.lock();

    loop {
        print!("You: ");
        io::stdout().flush()?;

        let mut input = String::new();
        if reader.read_line(&mut input)? == 0 {
            break;
        }
        let input = input.trim();

        if input.is_empty() {
            continue;
        }

        // Handle commands
        if input.starts_with('/') {
            match input.to_lowercase().as_str() {
                "/quit" | "/exit" | "/q" => {
                    eprintln!("Goodbye!");
                    break;
                }
                "/clear" => {
                    client.clear_history();
                    eprintln!("Conversation cleared.");
                    continue;
                }
                "/help" => {
                    eprintln!("Commands:");
                    eprintln!("  /clear  - Clear conversation history");
                    eprintln!("  /system - Show system prompt");
                    eprintln!("  /quit   - Exit chat");
                    continue;
                }
                "/system" => {
                    eprintln!("System prompt: {}", client.system_prompt());
                    continue;
                }
                _ => {
                    eprintln!(
                        "Unknown command: {}. Type /help for available commands.",
                        input
                    );
                    continue;
                }
            }
        }

        // Generate and stream the response
        print!("\nAssistant: ");
        io::stdout().flush()?;

        match client.chat_streaming(input) {
            Ok(_) => {
                println!();
                println!();
            }
            Err(e) => {
                eprintln!("\nError: {}", e);
                eprintln!();
            }
        }
    }

    Ok(())
}

fn show_info(path: &str, verbose: bool) -> Result<(), Box<dyn std::error::Error>> {
    // Auto-detect format
    if path.ends_with(".onnx") {
        return show_onnx_info(path, verbose);
    }

    let file = GgufFile::open(path)?;
    let data = &file.data;

    println!("╭─────────────────────────────────────────────────────────────────╮");
    println!("│                        GGUF Model Info                          │");
    println!("╰─────────────────────────────────────────────────────────────────╯");
    println!();
    println!("File: {}", path);
    println!("GGUF Version: {}", data.header.version);
    println!("Tensor count: {}", data.header.tensor_count);
    println!("Metadata entries: {}", data.header.metadata_kv_count);
    println!();

    // General information
    println!("┌─ General ─────────────────────────────────────────────────────┐");
    if let Some(arch) = data.get_string("general.architecture") {
        println!("│ Architecture: {:<50} │", arch);
    }
    if let Some(name) = data.get_string("general.name") {
        println!("│ Name: {:<57} │", truncate(name, 57));
    }
    if let Some(author) = data.get_string("general.author") {
        println!("│ Author: {:<55} │", truncate(author, 55));
    }
    if let Some(quant) = data.get_string("general.quantization_version") {
        println!("│ Quantization: {:<49} │", quant);
    }
    if let Some(file_type) = data.get_u32("general.file_type") {
        println!("│ File type: {:<52} │", file_type);
    }
    println!("└───────────────────────────────────────────────────────────────┘");
    println!();

    // Model parameters
    let arch = data.get_string("general.architecture").unwrap_or("llama");

    println!("┌─ Model Parameters ─────────────────────────────────────────────┐");

    if let Some(v) = data.get_u32(&format!("{}.context_length", arch)) {
        println!("│ Context length: {:<47} │", v);
    }
    if let Some(v) = data.get_u32(&format!("{}.embedding_length", arch)) {
        println!("│ Embedding size: {:<47} │", v);
    }
    if let Some(v) = data.get_u32(&format!("{}.feed_forward_length", arch)) {
        println!("│ Feed-forward size: {:<44} │", v);
    }
    if let Some(v) = data.get_u32(&format!("{}.block_count", arch)) {
        println!("│ Layers: {:<55} │", v);
    }
    if let Some(v) = data.get_u32(&format!("{}.attention.head_count", arch)) {
        println!("│ Attention heads: {:<46} │", v);
    }
    if let Some(v) = data.get_u32(&format!("{}.attention.head_count_kv", arch)) {
        println!("│ KV heads: {:<53} │", v);
    }
    if let Some(v) = data.get_f32(&format!("{}.attention.layer_norm_rms_epsilon", arch)) {
        println!("│ RMS norm epsilon: {:<45} │", format!("{:.2e}", v));
    }
    if let Some(v) = data.get_f32(&format!("{}.rope.freq_base", arch)) {
        println!("│ RoPE freq base: {:<47} │", v);
    }
    if let Some(v) = data.get_u32(&format!("{}.expert_count", arch)) {
        println!("│ Expert count: {:<49} │", v);
    }
    if let Some(v) = data.get_u32(&format!("{}.expert_used_count", arch)) {
        println!("│ Experts used per token: {:<39} │", v);
    }
    if let Some(v) = data.get_u32(&format!("{}.expert_feed_forward_length", arch)) {
        println!("│ Expert FFN size: {:<46} │", v);
    }

    println!("└───────────────────────────────────────────────────────────────┘");
    println!();

    // Tokenizer info
    println!("┌─ Tokenizer ────────────────────────────────────────────────────┐");
    if let Some(model) = data.get_string("tokenizer.ggml.model") {
        println!("│ Model: {:<56} │", model);
    }
    if let Some(bos) = data.get_u32("tokenizer.ggml.bos_token_id") {
        println!("│ BOS token ID: {:<49} │", bos);
    }
    if let Some(eos) = data.get_u32("tokenizer.ggml.eos_token_id") {
        println!("│ EOS token ID: {:<49} │", eos);
    }
    if let Some(pad) = data.get_u32("tokenizer.ggml.padding_token_id") {
        println!("│ PAD token ID: {:<49} │", pad);
    }
    println!("└───────────────────────────────────────────────────────────────┘");
    println!();

    // Show tensors
    println!("┌─ Tensors ──────────────────────────────────────────────────────┐");
    let max_tensors = if verbose { data.tensors.len() } else { 10 };
    for tensor in data.tensors.iter().take(max_tensors) {
        let dims_str = format!("{:?}", tensor.dims);
        let dtype_str = format!("{:?}", tensor.dtype);
        let name_truncated = truncate(&tensor.name, 30);
        println!(
            "│ {:<30} {:>12} {:>8} │",
            name_truncated, dims_str, dtype_str
        );
    }
    if data.tensors.len() > max_tensors {
        println!(
            "│ ... and {} more tensors{:>29} │",
            data.tensors.len() - max_tensors,
            ""
        );
    }
    println!("└───────────────────────────────────────────────────────────────┘");

    // Verbose: show all metadata
    if verbose {
        println!();
        println!("┌─ All Metadata ────────────────────────────────────────────────┐");
        let mut keys: Vec<_> = data.metadata.keys().collect();
        keys.sort();
        for key in keys {
            if let Some(value) = data.metadata.get(key) {
                let value_str = format_metadata_value(value);
                println!("│ {}: {}", key, truncate(&value_str, 50));
            }
        }
        println!("└───────────────────────────────────────────────────────────────┘");
    }

    Ok(())
}

fn show_onnx_info(path: &str, verbose: bool) -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(feature = "onnx")]
    {
        use llama_rs::onnx::reader::onnx_dtype_name;
        use llama_rs::onnx::{OnnxFile, OnnxModelLoader};

        let onnx = OnnxFile::open(path)?;
        let meta = onnx.metadata();

        println!("╭─────────────────────────────────────────────────────────────────╮");
        println!("│                        ONNX Model Info                          │");
        println!("╰─────────────────────────────────────────────────────────────────╯");
        println!();
        println!("File: {}", path);
        println!("IR Version: {}", meta.ir_version);
        println!("Producer: {} {}", meta.producer_name, meta.producer_version);
        if !meta.domain.is_empty() {
            println!("Domain: {}", meta.domain);
        }
        println!();

        // Opset info
        println!("┌─ Opset Imports ─────────────────────────────────────────────────┐");
        for (domain, version) in &meta.opset_imports {
            let domain_display = if domain.is_empty() { "ai.onnx" } else { domain };
            println!("│ {:<40} v{:<21} │", domain_display, version);
        }
        println!("└───────────────────────────────────────────────────────────────┘");
        println!();

        // Try to load config.json for architecture info
        let model_dir = std::path::Path::new(path)
            .parent()
            .unwrap_or(std::path::Path::new("."));
        let config_path = model_dir.join("config.json");
        if config_path.exists()
            && let Ok(loader) = OnnxModelLoader::load(path)
        {
            let config = loader.config();
            println!("┌─ Model Configuration (from config.json) ─────────────────────┐");
            println!(
                "│ Architecture: {:<49} │",
                format!("{:?}", loader.architecture())
            );
            println!("│ Hidden size: {:<50} │", config.hidden_size);
            println!("│ Intermediate size: {:<44} │", config.intermediate_size);
            println!("│ Layers: {:<55} │", config.num_layers);
            println!("│ Attention heads: {:<46} │", config.num_heads);
            println!("│ KV heads: {:<53} │", config.num_kv_heads);
            println!("│ Head dim: {:<53} │", config.head_dim);
            println!("│ Max seq len: {:<50} │", config.max_seq_len);
            println!("│ Vocab size: {:<51} │", config.vocab_size);
            println!("│ RoPE freq base: {:<47} │", config.rope_config.freq_base);
            println!("│ Norm eps: {:<53} │", format!("{:.2e}", config.norm_eps));
            println!("└───────────────────────────────────────────────────────────────┘");
            println!();
        }

        // Graph inputs/outputs
        if let Ok(inputs) = onnx.inputs() {
            println!("┌─ Graph Inputs ─────────────────────────────────────────────────┐");
            for (name, dims) in &inputs {
                let dims_str = format!("{:?}", dims);
                println!("│ {:<40} {:>22} │", truncate(name, 40), dims_str);
            }
            println!("└───────────────────────────────────────────────────────────────┘");
            println!();
        }

        if let Ok(outputs) = onnx.outputs() {
            println!("┌─ Graph Outputs ────────────────────────────────────────────────┐");
            for name in &outputs {
                println!("│ {:<63} │", truncate(name, 63));
            }
            println!("└───────────────────────────────────────────────────────────────┘");
            println!();
        }

        // Show initializer tensors (weights)
        if let Ok(infos) = onnx.tensor_infos() {
            println!("┌─ Initializer Tensors (Weights) ────────────────────────────────┐");
            let max_tensors = if verbose { infos.len() } else { 15 };
            for info in infos.iter().take(max_tensors) {
                let dims_str = format!("{:?}", info.dims);
                let dtype_str = onnx_dtype_name(info.data_type);
                println!(
                    "│ {:<30} {:>16} {:>8} │",
                    truncate(&info.name, 30),
                    dims_str,
                    dtype_str
                );
            }
            if infos.len() > max_tensors {
                println!(
                    "│ ... and {} more tensors{:>29} │",
                    infos.len() - max_tensors,
                    ""
                );
            }
            println!("│                                                               │");
            println!("│ Total initializers: {:<43} │", infos.len());
            println!("└───────────────────────────────────────────────────────────────┘");
        }

        // Show graph nodes if verbose
        if verbose && let Ok(nodes) = onnx.nodes() {
            println!();
            println!(
                "┌─ Graph Nodes ({}) ─────────────────────────────────────────┐",
                nodes.len()
            );
            for node in nodes.iter().take(50) {
                println!(
                    "│ {:<20} {:<43} │",
                    truncate(&node.op_type, 20),
                    truncate(&node.name, 43)
                );
            }
            if nodes.len() > 50 {
                println!("│ ... and {} more nodes{:>30} │", nodes.len() - 50, "");
            }
            println!("└───────────────────────────────────────────────────────────────┘");
        }

        Ok(())
    }

    #[cfg(not(feature = "onnx"))]
    {
        let _ = (path, verbose);
        Err(
            "ONNX support requires the `onnx` feature. Build with: cargo build --features onnx"
                .into(),
        )
    }
}

fn truncate(s: &str, max_len: usize) -> String {
    if s.len() <= max_len {
        s.to_string()
    } else {
        format!("{}...", &s[..max_len - 3])
    }
}

fn format_metadata_value(value: &MetadataValue) -> String {
    match value {
        MetadataValue::Uint8(v) => format!("{}", v),
        MetadataValue::Int8(v) => format!("{}", v),
        MetadataValue::Uint16(v) => format!("{}", v),
        MetadataValue::Int16(v) => format!("{}", v),
        MetadataValue::Uint32(v) => format!("{}", v),
        MetadataValue::Int32(v) => format!("{}", v),
        MetadataValue::Float32(v) => format!("{}", v),
        MetadataValue::Bool(v) => format!("{}", v),
        MetadataValue::String(v) => format!("\"{}\"", truncate(v, 40)),
        MetadataValue::Array(arr) => format!("[array of {} items]", arr.values.len()),
        MetadataValue::Uint64(v) => format!("{}", v),
        MetadataValue::Int64(v) => format!("{}", v),
        MetadataValue::Float64(v) => format!("{}", v),
    }
}

/// Show system information and capabilities
fn show_sysinfo() {
    use llama_rs::backend::cpu::CpuBackend;

    let backend = CpuBackend::new();

    println!("╭─────────────────────────────────────────────────────────────────╮");
    println!("│                     System Information                          │");
    println!("╰─────────────────────────────────────────────────────────────────╯");
    println!();

    // CPU info
    println!("┌─ CPU ────────────────────────────────────────────────────────────┐");
    println!("│ Threads: {:<54} │", backend.num_threads());
    println!("│ SIMD: {:<57} │", backend.simd_info());
    println!(
        "│ AVX2: {:<57} │",
        if backend.has_avx2() { "yes" } else { "no" }
    );
    println!(
        "│ AVX-512: {:<54} │",
        if backend.has_avx512() { "yes" } else { "no" }
    );
    println!(
        "│ NEON: {:<57} │",
        if backend.has_neon() { "yes" } else { "no" }
    );
    println!("└───────────────────────────────────────────────────────────────────┘");
    println!();

    // Supported formats
    println!("┌─ Supported Quantization Formats ────────────────────────────────┐");
    println!("│ Basic: Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1                        │");
    println!("│ K-quants: Q2K, Q3K, Q4K, Q5K, Q6K, Q8K                           │");
    println!("└───────────────────────────────────────────────────────────────────┘");
    println!();

    // Features
    println!("┌─ Features ────────────────────────────────────────────────────────┐");
    #[cfg(feature = "server")]
    println!("│ HTTP Server: enabled                                              │");
    #[cfg(not(feature = "server"))]
    println!("│ HTTP Server: disabled (compile with --features server)            │");
    println!("└───────────────────────────────────────────────────────────────────┘");
}

/// Run model quantization
fn run_quantize(
    input_path: &str,
    output_path: &str,
    qtype: &str,
    threads: Option<usize>,
) -> Result<(), Box<dyn std::error::Error>> {
    use llama_rs::gguf::{GgmlType, QuantizeOptions, quantize_model};

    let target_type = match qtype.to_lowercase().as_str() {
        "q4_0" => GgmlType::Q4_0,
        "q4_1" => GgmlType::Q4_1,
        "q5_0" => GgmlType::Q5_0,
        "q5_1" => GgmlType::Q5_1,
        "q8_0" => GgmlType::Q8_0,
        "q2_k" | "q2k" => GgmlType::Q2K,
        "q3_k" | "q3k" => GgmlType::Q3K,
        "q4_k" | "q4k" => GgmlType::Q4K,
        "q5_k" | "q5k" => GgmlType::Q5K,
        "q6_k" | "q6k" => GgmlType::Q6K,
        _ => return Err(format!("Unknown quantization type: {}", qtype).into()),
    };

    let options = QuantizeOptions {
        target_type,
        threads: threads.unwrap_or(4),
        ..Default::default()
    };

    eprintln!("Quantizing {} -> {} ({})", input_path, output_path, qtype);

    let progress = Some(Box::new(|current: usize, total: usize, name: &str| {
        eprintln!("[{}/{}] {}", current + 1, total, name);
    }) as Box<dyn Fn(usize, usize, &str) + Send>);

    let stats = quantize_model(input_path, output_path, &options, progress)?;

    eprintln!();
    eprintln!("Quantization complete:");
    eprintln!(
        "  Tensors quantized: {}/{}",
        stats.tensors_quantized, stats.tensors_total
    );
    eprintln!(
        "  Original size: {:.2} MB",
        stats.bytes_original as f64 / 1048576.0
    );
    eprintln!(
        "  Quantized size: {:.2} MB",
        stats.bytes_quantized as f64 / 1048576.0
    );
    eprintln!(
        "  Reduction: {:.1}%",
        (1.0 - stats.bytes_quantized as f64 / stats.bytes_original as f64) * 100.0
    );

    Ok(())
}

/// Run model benchmark
fn run_benchmark(
    model_path: &str,
    n_prompt: usize,
    n_gen: usize,
    repetitions: usize,
    threads: Option<usize>,
) -> Result<(), Box<dyn std::error::Error>> {
    use std::time::Instant;

    // Set thread count if specified
    if let Some(n) = threads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build_global()
            .ok();
    }

    eprintln!("╭─────────────────────────────────────────────────────────────────╮");
    eprintln!("│                      Model Benchmark                            │");
    eprintln!("╰─────────────────────────────────────────────────────────────────╯");
    eprintln!();

    // Load model
    eprintln!("Loading model: {}", model_path);
    let start = Instant::now();
    let loader = ModelLoader::load(model_path)?;
    let model = loader.build_model()?;
    let load_time = start.elapsed();
    eprintln!("Model loaded in {:.2}s", load_time.as_secs_f64());
    eprintln!();

    // Create inference context
    let backend: Arc<dyn llama_rs::Backend> = Arc::new(llama_rs::backend::cpu::CpuBackend::new());
    let mut ctx = model.create_context(backend.clone());

    // Generate dummy prompt tokens
    let prompt_tokens: Vec<u32> = (0..n_prompt as u32).map(|i| i % 32000).collect();

    eprintln!("Configuration:");
    eprintln!("  Prompt tokens: {}", n_prompt);
    eprintln!("  Generation tokens: {}", n_gen);
    eprintln!("  Repetitions: {}", repetitions);
    eprintln!("  Threads: {}", rayon::current_num_threads());
    eprintln!();

    let mut prompt_times = Vec::with_capacity(repetitions);
    let mut gen_times = Vec::with_capacity(repetitions);

    for rep in 0..repetitions {
        eprintln!("Run {}/{}...", rep + 1, repetitions);
        ctx.reset();

        // Benchmark prompt processing (prefill) — batch all tokens at once
        let start = Instant::now();
        let _ = model.forward(&prompt_tokens, &mut ctx)?;
        let prompt_time = start.elapsed();
        prompt_times.push(prompt_time);

        // Benchmark generation (decode)
        let start = Instant::now();
        let mut last_token = *prompt_tokens.last().unwrap_or(&1);
        for _ in 0..n_gen {
            let logits = model.forward(&[last_token], &mut ctx)?;
            // Simple argmax instead of full sampling
            let logits_data = logits.as_f32()?;
            last_token = llama_rs::sampling::argmax(logits_data).map_or(0, |i| i as u32);
        }
        let gen_time = start.elapsed();
        gen_times.push(gen_time);
    }

    // Calculate statistics
    let avg_prompt_time: f64 =
        prompt_times.iter().map(|t| t.as_secs_f64()).sum::<f64>() / repetitions as f64;
    let avg_gen_time: f64 =
        gen_times.iter().map(|t| t.as_secs_f64()).sum::<f64>() / repetitions as f64;

    let prompt_tps = n_prompt as f64 / avg_prompt_time;
    let gen_tps = n_gen as f64 / avg_gen_time;

    eprintln!();
    eprintln!("┌─ Results ─────────────────────────────────────────────────────────┐");
    eprintln!("│ Prompt processing (prefill):                                      │");
    eprintln!(
        "│   Time: {:.3}s                                                     │",
        avg_prompt_time
    );
    eprintln!(
        "│   Speed: {:.2} tokens/sec                                          │",
        prompt_tps
    );
    eprintln!("├───────────────────────────────────────────────────────────────────┤");
    eprintln!("│ Text generation (decode):                                         │");
    eprintln!(
        "│   Time: {:.3}s                                                     │",
        avg_gen_time
    );
    eprintln!(
        "│   Speed: {:.2} tokens/sec                                          │",
        gen_tps
    );
    eprintln!("└───────────────────────────────────────────────────────────────────┘");

    // JSON output for scripting
    println!();
    println!("{{");
    println!("  \"prompt_tokens\": {},", n_prompt);
    println!("  \"gen_tokens\": {},", n_gen);
    println!("  \"prompt_time_s\": {:.4},", avg_prompt_time);
    println!("  \"gen_time_s\": {:.4},", avg_gen_time);
    println!("  \"prompt_tokens_per_sec\": {:.2},", prompt_tps);
    println!("  \"gen_tokens_per_sec\": {:.2}", gen_tps);
    println!("}}");

    Ok(())
}

/// Extract embeddings from text
fn run_embed(model_path: &str, text: &str, format: &str) -> Result<(), Box<dyn std::error::Error>> {
    let engine = Engine::load(EngineConfig {
        model_path: model_path.to_string(),
        ..Default::default()
    })?;

    eprintln!("Extracting embeddings for: \"{}\"", text);
    let embedding = engine.embed(text)?;

    match format {
        "json" => {
            println!("{{");
            println!("  \"text\": {:?},", text);
            println!("  \"dimension\": {},", embedding.len());
            println!("  \"embedding\": [");
            for (i, &val) in embedding.iter().enumerate() {
                if i < embedding.len() - 1 {
                    println!("    {:.6},", val);
                } else {
                    println!("    {:.6}", val);
                }
            }
            println!("  ]");
            println!("}}");
        }
        "raw" => {
            for val in &embedding {
                println!("{:.6}", val);
            }
        }
        _ => {
            eprintln!("Unknown format: {}. Using json.", format);
            // Fall back to json
            println!("{:?}", embedding);
        }
    }

    Ok(())
}

/// Download a model from HuggingFace Hub
#[cfg(feature = "huggingface")]
fn run_download(
    repo: &str,
    file: Option<&str>,
    output_dir: Option<&str>,
    force: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    // Parse repository ID
    let repo_id = HfClient::parse_repo_id(repo)?;
    println!("Repository: {}", repo_id);

    // Create client
    let client = if let Some(dir) = output_dir {
        HfClient::with_cache_dir(std::path::PathBuf::from(dir))
    } else {
        HfClient::new()
    };

    println!("Cache directory: {}", client.cache_dir().display());

    // If no file specified, auto-detect repo type
    if file.is_none() {
        let repo_type = client.detect_repo_type(&repo_id);
        match repo_type {
            Ok(RepoType::SafeTensors) => {
                println!("\nSafeTensors model detected. Downloading bundle...");
                let dir = client.download_safetensors_bundle(&repo_id, true)?;
                println!("\nModel downloaded to: {}", dir.display());
                println!("Run: llama-rs run {}", dir.display());
                return Ok(());
            }
            _ => {
                // Existing GGUF listing behaviour
                println!("\nFetching available GGUF files...");
                let files = client.list_gguf_files(&repo_id)?;

                println!("\nAvailable GGUF files:");
                println!("{:<60} {:>12}", "Filename", "Size");
                println!("{}", "-".repeat(74));

                for f in &files {
                    let size_str = f
                        .file_size()
                        .map(format_bytes)
                        .unwrap_or_else(|| "?".to_string());
                    println!("{:<60} {:>12}", f.path, size_str);
                }

                println!("\nTo download, run:");
                println!("  llama-rs download {} --file <filename>", repo);
                return Ok(());
            }
        }
    }

    let filename = file.unwrap();

    // Check if already cached (unless force flag is set)
    if !force && client.is_cached(&repo_id, filename) {
        let cached_path = client.get_cached_path(&repo_id, filename);
        println!("File already downloaded: {}", cached_path.display());
        println!("\nUse --force to re-download");
        return Ok(());
    }

    // Delete existing file if force flag is set
    if force {
        let cached_path = client.get_cached_path(&repo_id, filename);
        if cached_path.exists() {
            std::fs::remove_file(&cached_path)?;
            println!("Removed existing file");
        }
    }

    // Download the file
    println!("\nDownloading: {}", filename);
    let path = client.download_file(&repo_id, filename, true)?;

    println!("\nDownload complete!");
    println!("Model saved to: {}", path.display());
    println!("\nTo run inference:");
    println!("  llama-rs run {}", path.display());

    Ok(())
}

/// Handle models subcommands
#[cfg(feature = "huggingface")]
fn run_models_command(action: ModelAction) -> Result<(), Box<dyn std::error::Error>> {
    let client = HfClient::new();

    match action {
        ModelAction::List => {
            println!("Cached models:");
            println!("{}", "-".repeat(80));

            let cached = client.list_cached()?;
            if cached.is_empty() {
                println!("No models cached yet.");
                println!("\nDownload a model with:");
                println!("  llama-rs download <repo> --file <filename>");
            } else {
                for (repo, path) in &cached {
                    let size = path
                        .metadata()
                        .map(|m| format_bytes(m.len()))
                        .unwrap_or_default();
                    println!("{}", repo);
                    println!("  {} ({})", path.display(), size);
                }
            }
        }

        ModelAction::Search { query, limit } => {
            println!("Searching HuggingFace Hub for: \"{}\"", query);
            println!();

            let results = client.search_models(&query, limit)?;

            if results.is_empty() {
                println!("No models found matching your query.");
                return Ok(());
            }

            println!("{:<50} {:>10} {:>8}", "Repository", "Downloads", "Likes");
            println!("{}", "-".repeat(70));

            for model in &results {
                let id = model.model_id.as_ref().unwrap_or(&model.id);
                let downloads = model
                    .downloads
                    .map(|d| format!("{}", d))
                    .unwrap_or_default();
                let likes = model.likes.map(|l| format!("{}", l)).unwrap_or_default();
                println!("{:<50} {:>10} {:>8}", id, downloads, likes);
            }

            println!("\nTo see available files:");
            println!("  llama-rs models list-files <repo>");
        }

        ModelAction::CacheInfo => {
            let cache_dir = client.cache_dir();
            println!("Cache directory: {}", cache_dir.display());

            let total_size = client.cache_size()?;
            println!("Total cache size: {}", format_bytes(total_size));

            let cached = client.list_cached()?;
            println!("Cached models: {}", cached.len());
        }

        ModelAction::ClearCache { yes } => {
            if !yes {
                print!("Are you sure you want to clear the model cache? [y/N] ");
                io::stdout().flush()?;

                let mut input = String::new();
                io::stdin().read_line(&mut input)?;

                if !input.trim().eq_ignore_ascii_case("y") {
                    println!("Cancelled.");
                    return Ok(());
                }
            }

            let size_before = client.cache_size()?;
            client.clear_cache()?;
            println!("Cache cleared. Freed {}", format_bytes(size_before));
        }

        ModelAction::ListFiles { repo } => {
            let repo_id = HfClient::parse_repo_id(&repo)?;
            println!("Fetching files from: {}", repo_id);
            println!();

            let files = client.list_gguf_files(&repo_id)?;

            println!("{:<60} {:>12}", "Filename", "Size");
            println!("{}", "-".repeat(74));

            for f in &files {
                let size_str = f
                    .file_size()
                    .map(format_bytes)
                    .unwrap_or_else(|| "?".to_string());
                let cached = if client.is_cached(&repo_id, &f.path) {
                    " [cached]"
                } else {
                    ""
                };
                println!("{:<60} {:>12}{}", f.path, size_str, cached);
            }

            println!("\nTo download:");
            println!("  llama-rs download {} --file <filename>", repo);
        }
    }

    Ok(())
}

/// Handle RAG subcommands
#[cfg(feature = "rag")]
fn run_rag_command(action: RagAction) -> Result<(), Box<dyn std::error::Error>> {
    use llama_rs::rag::{RagConfig, RagStore, example_config};

    // Create tokio runtime for async operations
    let rt = tokio::runtime::Runtime::new()?;

    match action {
        RagAction::Init {
            config,
            database_url,
            table,
            dim,
        } => {
            rt.block_on(async {
                // Load config with precedence: CLI args > env vars > config file > defaults
                let mut cfg = RagConfig::load(config.as_deref())?;

                // Apply CLI overrides
                if let Some(url) = database_url {
                    cfg.database.connection_string = url;
                }
                if let Some(t) = table {
                    cfg.embeddings.table_name = t;
                }
                if let Some(d) = dim {
                    cfg.embeddings.dimension = d;
                }

                println!("Initializing RAG database...");
                println!("  Table: {}", cfg.table_name());
                println!("  Embedding dimension: {}", cfg.embedding_dim());

                let store = RagStore::connect(cfg).await?;
                store.create_table().await?;

                println!("\nDatabase initialized successfully!");
                println!("\nTo index documents:");
                println!("  llama-rs rag index <path>");

                Ok::<_, Box<dyn std::error::Error>>(())
            })?;
        }

        RagAction::Index {
            path,
            config,
            database_url: _,
            table: _,
            chunk_size: _,
            chunk_overlap: _,
        } => {
            rt.block_on(async {
                // Load config first so config-file/CLI mistakes are still
                // reported before the embedding-model error below.
                let _cfg = RagConfig::load(config.as_deref())?;

                // `rag index` has no embedding model wired in: this command
                // does not accept a `--model` argument, so there is no
                // EmbeddingGenerator (src/rag/embedding.rs) available to turn
                // chunk text into a real vector. Storing placeholder zero
                // vectors would make every future `rag search` against this
                // table compare a query against rows that are all
                // indistinguishable from one another — not a degraded
                // index, a meaningless one. Refuse to run rather than write
                // data that looks indexed but is not.
                Err::<(), Box<dyn std::error::Error>>(
                    llama_rs::rag::RagError::EmbeddingError(format!(
                        "rag index cannot generate embeddings for '{}': this raw-table command \
                         has no embedding model. Use `llama-rs rag kb-ingest`, which embeds with \
                         the config file's embeddings.model.",
                        path
                    ))
                    .into(),
                )
            })?;
        }

        RagAction::Search {
            query,
            config,
            database_url: _,
            table: _,
            limit: _,
            filters: _,
        } => {
            rt.block_on(async {
                // Load config first so config-file mistakes are still
                // reported before the embedding-model error below.
                let _cfg = RagConfig::load(config.as_deref())?;

                // `rag search` has no embedding model wired in: this command
                // does not accept a `--model` argument, so there is no
                // EmbeddingGenerator (src/rag/embedding.rs) available to turn
                // the query text into a real vector. Comparing pgvector
                // distances against a placeholder zero vector produces
                // numbers that look like similarity scores but are
                // meaningless and arbitrary — every stored row is equally
                // (non-)close to the origin, not to the actual query.
                // Refuse to run rather than print results a user could
                // mistake for real search hits. Fail before even connecting
                // to the store, since there is nothing useful to look up
                // without a real query vector.
                Err::<(), Box<dyn std::error::Error>>(
                    llama_rs::rag::RagError::EmbeddingError(format!(
                        "rag search cannot generate an embedding for query '{}': this raw-table \
                         command has no embedding model. Use `llama-rs rag kb-retrieve`, which \
                         embeds with the config file's embeddings.model.",
                        query
                    ))
                    .into(),
                )
            })?;
        }

        RagAction::ListValues {
            field,
            config,
            database_url,
            table,
            limit,
        } => {
            rt.block_on(async {
                // Load config
                let mut cfg = RagConfig::load(config.as_deref())?;

                if let Some(url) = database_url {
                    cfg.database.connection_string = url;
                }
                if let Some(t) = table {
                    cfg.embeddings.table_name = t;
                }

                let store = RagStore::connect(cfg).await?;
                let values = store.list_metadata_values(&field, Some(limit)).await?;

                println!("Unique values for '{}':", field);
                println!("{}", "-".repeat(40));

                if values.is_empty() {
                    println!("(no values found)");
                } else {
                    for value in &values {
                        println!("  {}", value);
                    }
                    println!("\nTotal: {} unique values", values.len());
                }

                Ok::<_, Box<dyn std::error::Error>>(())
            })?;
        }

        RagAction::Delete {
            config,
            database_url,
            table,
            filters,
            force,
        } => {
            rt.block_on(async {
                use llama_rs::rag::MetadataFilter;

                // Load config
                let mut cfg = RagConfig::load(config.as_deref())?;

                if let Some(url) = database_url {
                    cfg.database.connection_string = url;
                }
                if let Some(t) = table {
                    cfg.embeddings.table_name = t;
                }

                // Parse filters
                let parsed: Result<Vec<MetadataFilter>, _> =
                    filters.iter().map(|f| MetadataFilter::parse(f)).collect();

                let filter = match parsed {
                    Ok(fs) if fs.len() == 1 => fs.into_iter().next().unwrap(),
                    Ok(fs) => MetadataFilter::and(fs),
                    Err(e) => {
                        eprintln!("Error parsing filter: {}", e);
                        return Err(e.into());
                    }
                };

                let store = RagStore::connect(cfg).await?;

                // Count documents to be deleted
                let count = store.count_with_filter(Some(filter.clone())).await?;

                if count == 0 {
                    println!("No documents match the filter.");
                    return Ok(());
                }

                println!("Documents matching filter: {}", count);

                if !force {
                    print!("Delete {} documents? [y/N] ", count);
                    use std::io::{self, Write};
                    io::stdout().flush()?;

                    let mut input = String::new();
                    io::stdin().read_line(&mut input)?;

                    if !input.trim().eq_ignore_ascii_case("y") {
                        println!("Cancelled.");
                        return Ok(());
                    }
                }

                let deleted = store.delete_with_filter(filter).await?;
                println!("Deleted {} documents.", deleted);

                Ok::<_, Box<dyn std::error::Error>>(())
            })?;
        }

        RagAction::Stats {
            config,
            database_url,
            table,
        } => {
            rt.block_on(async {
                // Load config
                let mut cfg = RagConfig::load(config.as_deref())?;

                // Apply CLI overrides
                if let Some(url) = database_url {
                    cfg.database.connection_string = url;
                }
                if let Some(t) = table {
                    cfg.embeddings.table_name = t;
                }

                let store = RagStore::connect(cfg).await?;

                let count = store.count().await?;

                println!("RAG Database Statistics");
                println!("{}", "-".repeat(40));
                println!("Table: {}", store.config().table_name());
                println!("Documents: {}", count);
                println!("Embedding dimension: {}", store.config().embedding_dim());
                println!("Distance metric: {:?}", store.config().distance_metric());

                Ok::<_, Box<dyn std::error::Error>>(())
            })?;
        }

        RagAction::GenConfig { output } => {
            std::fs::write(&output, example_config())?;
            println!("Generated example configuration: {}", output);
            println!("\nEdit this file to configure your RAG database connection.");
            println!(
                "Then create its knowledge bases' tables: llama-rs rag kb-create default --config {}",
                output
            );
            println!(
                "(one kb-create per id in knowledge_bases; the server creates missing ones too)"
            );
        }

        // =====================================================================
        // Knowledge Base Commands
        // =====================================================================
        RagAction::KbCreate { name, config } => {
            rt.block_on(async {
                use llama_rs::rag::{KnowledgeBase, KnowledgeBaseConfig};

                let storage =
                    RagConfig::load_cli(config.as_deref())?.declared_knowledge_base(&name)?;
                // The table and its indexes (an IVFFlat one waits for rows
                // enough and is built by a later ingest).
                let kb = KnowledgeBase::create(KnowledgeBaseConfig {
                    name: name.clone(),
                    storage,
                    ..Default::default()
                })
                .await?;

                println!("Created knowledge base: {}", kb.name());
                println!("  Embedding dim: {}", kb.config().storage.embedding_dim());
                println!("\nNext steps:");
                println!("  llama-rs rag kb-ingest -n {} <path>", name);

                Ok::<_, Box<dyn std::error::Error>>(())
            })?;
        }

        RagAction::KbIngest {
            name,
            path,
            config,
            pattern,
            recursive,
            prune,
            chunking,
            max_tokens,
            overlap,
        } => {
            rt.block_on(async {
                use llama_rs::rag::{
                    ChunkingStrategy, DataSource, KnowledgeBase, KnowledgeBaseConfig,
                };
                use std::path::Path;

                let storage =
                    RagConfig::load_cli(config.as_deref())?.declared_knowledge_base(&name)?;
                // Parse chunking strategy
                let chunking_strategy = match chunking.to_lowercase().as_str() {
                    "none" => ChunkingStrategy::None,
                    "fixed" => ChunkingStrategy::FixedSize {
                        max_tokens,
                        overlap_percentage: overlap.min(50),
                    },
                    "semantic" => ChunkingStrategy::Semantic {
                        max_tokens,
                        buffer_size: 100,
                    },
                    "hierarchical" => ChunkingStrategy::Hierarchical {
                        parent_max_tokens: max_tokens * 2,
                        child_max_tokens: max_tokens,
                        child_overlap_percentage: overlap.min(50),
                    },
                    other => {
                        return Err(format!(
                            "unknown chunking strategy {other:?}; use none, fixed, semantic \
                             or hierarchical"
                        )
                        .into());
                    }
                };

                let kb_config = KnowledgeBaseConfig {
                    name: name.clone(),
                    storage,
                    chunking: chunking_strategy,
                    ..Default::default()
                };

                // The embedding model before any DDL: a missing one stops
                // the command before it creates a table.
                llama_rs::rag::configured_model(&kb_config.storage)?;
                let embedder = load_cli_embedder(&kb_config.storage).await?;
                let kb = KnowledgeBase::create(kb_config)
                    .await?
                    .with_embedder(embedder);

                let source_path = Path::new(&path);
                let source = if source_path.is_file() {
                    DataSource::File {
                        path: source_path.to_path_buf(),
                    }
                } else if source_path.is_dir() {
                    DataSource::Directory {
                        path: source_path.to_path_buf(),
                        pattern,
                        recursive,
                        prune,
                    }
                } else {
                    return Err(format!("Path not found: {}", path).into());
                };

                println!("Ingesting from: {}", path);
                let result = kb.ingest(source).await?;
                // As the server does after an ingest: build any index the
                // table still lacks (an IVFFlat one once it has rows enough).
                if result.chunks_created > 0
                    && let Err(e) = kb.ensure_indexes().await
                {
                    tracing::warn!("building the knowledge base's indexes failed: {e}");
                }

                println!("\nIngestion complete:");
                // What the chunks are stored under (a file's absolute path;
                // a directory's files under this prefix): the `source` to
                // filter by. A file is deleted with `kb-delete --source` (or
                // `--path`), a directory with `kb-delete --path`.
                println!("  Source: {}", result.metadata.source_id);
                println!("  Documents processed: {}", result.documents_processed);
                println!("  Chunks created: {}", result.chunks_created);
                println!("  Total characters: {}", result.metadata.total_characters);

                if !result.failures.is_empty() {
                    println!("\nFailures:");
                    for (path, err) in &result.failures {
                        println!("  {}: {}", path, err);
                    }
                }

                Ok::<_, Box<dyn std::error::Error>>(())
            })?;
        }

        RagAction::KbRetrieve {
            query,
            name,
            config,
            limit,
            min_score,
        } => {
            rt.block_on(async {
                use llama_rs::rag::RetrievalConfig;

                // Read-only: a declared knowledge base whose table does not
                // exist yet is reported as empty, never created (no DDL).
                let Some(kb) = open_declared_kb(&name, config.as_deref(), true).await? else {
                    return Ok::<_, Box<dyn std::error::Error>>(());
                };

                let store_defaults = RetrievalConfig::for_store(&kb.config().storage);
                let retrieval_config = RetrievalConfig {
                    max_results: limit.unwrap_or(store_defaults.max_results),
                    min_score: min_score.unwrap_or(store_defaults.min_score),
                    ..store_defaults
                };

                println!("Querying knowledge base '{}': \"{}\"", name, query);
                println!();

                let response = kb.retrieve(&query, Some(retrieval_config)).await?;

                if response.chunks.is_empty() {
                    println!("No results found.");
                } else {
                    println!("Found {} results:\n", response.chunks.len());

                    for (i, chunk) in response.chunks.iter().enumerate() {
                        println!(
                            "{}. [score: {:.4}] {}",
                            i + 1,
                            chunk.score,
                            chunk.source.uri
                        );
                        let preview: String = chunk.content.chars().take(200).collect();
                        println!("   {}", preview);
                        if chunk.content.len() > 200 {
                            println!("   ...");
                        }
                        println!();
                    }
                }

                Ok::<_, Box<dyn std::error::Error>>(())
            })?;
        }

        RagAction::KbRetrieveAndGenerate {
            query,
            name,
            config,
            limit,
            prompt_template,
            citations,
        } => {
            rt.block_on(async {
                use llama_rs::rag::RetrievalConfig;

                // Read-only: a declared knowledge base whose table does not
                // exist yet is reported as empty, never created (no DDL).
                let Some(kb) = open_declared_kb(&name, config.as_deref(), true).await? else {
                    return Ok::<_, Box<dyn std::error::Error>>(());
                };

                let store_defaults = RetrievalConfig::for_store(&kb.config().storage);
                let retrieval_config = RetrievalConfig {
                    max_results: limit.unwrap_or(store_defaults.max_results),
                    prompt_template,
                    ..store_defaults
                };

                println!("Retrieve and Generate from '{}': \"{}\"", name, query);
                println!();

                let response = kb
                    .retrieve_and_generate(&query, Some(retrieval_config))
                    .await?;

                println!("=== Generated Prompt ===");
                println!("{}", response.output);
                println!();

                if citations && !response.citations.is_empty() {
                    println!("=== Citations ===");
                    for (i, citation) in response.citations.iter().enumerate() {
                        println!(
                            "{}. {} (score: {:.4})",
                            i + 1,
                            citation.source.uri,
                            citation.score
                        );
                    }
                }

                println!("\n[Note: Pass this prompt to your LLM for generation]");

                Ok::<_, Box<dyn std::error::Error>>(())
            })?;
        }

        RagAction::KbReindex { name, config } => {
            use llama_rs::rag::{IndexState, SearchType};
            rt.block_on(async {
                // Read-only for a missing table: nothing to reindex.
                let Some(kb) = open_declared_kb(&name, config.as_deref(), false).await? else {
                    return Ok::<_, Box<dyn std::error::Error>>(());
                };
                // Only a rebuild that ran to completion is success: a busy
                // table, or an IVFFlat index still waiting for rows, leaves
                // the outdated index in place -- an error, so a script
                // never takes it for done.
                match kb.reindex().await? {
                    // A hybrid configuration on a table created as
                    // semantic: its keyword index cannot exist (no keyword
                    // column), so the indexes do not match it.
                    IndexState::Complete
                        if kb.config().storage.search_type() == SearchType::Hybrid
                            && !kb.supports_keyword_search().await? =>
                    {
                        Err(format!(
                            "knowledge base '{name}' is configured for hybrid search but its \
                             table was created for semantic search and has no keyword column: \
                             its keyword index cannot be built (recreate the table as hybrid)"
                        )
                        .into())
                    }
                    IndexState::Complete => {
                        println!("Knowledge base '{name}': indexes match the configuration.");
                        Ok::<_, Box<dyn std::error::Error>>(())
                    }
                    IndexState::Unmanaged => {
                        println!(
                            "Knowledge base '{name}': the table is the operator's own; its \
                             indexes are not managed (nothing rebuilt)."
                        );
                        Ok(())
                    }
                    IndexState::Busy => Err(format!(
                        "knowledge base '{name}': another session is building its indexes; \
                         run kb-reindex again once it finishes"
                    )
                    .into()),
                    IndexState::Waiting => Err(format!(
                        "knowledge base '{name}': its IVFFlat index waits for rows enough \
                         (10 per list) before it can be built; nothing rebuilt yet"
                    )
                    .into()),
                }
            })?;
        }

        RagAction::KbStats { name, config } => {
            rt.block_on(async {
                // Read-only: a declared knowledge base whose table does not
                // exist yet is reported as empty, never created (no DDL).
                let Some(kb) = open_declared_kb(&name, config.as_deref(), false).await? else {
                    return Ok::<_, Box<dyn std::error::Error>>(());
                };
                let stats = kb.stats().await?;

                println!("Knowledge Base: {}", stats.name);
                println!("{}", "-".repeat(40));
                println!("Documents: {}", stats.document_count);
                println!("Embedding dimension: {}", stats.embedding_dimension);
                println!("Chunking strategy: {}", stats.chunking_strategy);
                println!(
                    "Hybrid search: {}",
                    if stats.hybrid_search_enabled {
                        "enabled"
                    } else {
                        "disabled"
                    }
                );

                Ok::<_, Box<dyn std::error::Error>>(())
            })?;
        }

        RagAction::KbDelete {
            name,
            config,
            source,
            path,
            force,
        } => {
            rt.block_on(async {
                // Read-only: a declared knowledge base whose table does not
                // exist yet is reported as empty, never created (no DDL).
                let Some(kb) = open_declared_kb(&name, config.as_deref(), false).await? else {
                    return Ok::<_, Box<dyn std::error::Error>>(());
                };
                // One source (`--source`, as stored) or one ingested path
                // (`--path`, resolved as kb-ingest stored it).
                let target = match (&source, &path) {
                    (Some(source), _) => Some((format!("source {source:?}"), true)),
                    (None, Some(path)) => Some((format!("path {path:?}"), false)),
                    (None, None) => None,
                };
                if let Some((what, by_source)) = target {
                    if !force {
                        print!("Delete the chunks of {what} from '{name}'? [y/N] ");
                        use std::io::{self, Write};
                        io::stdout().flush()?;
                        let mut input = String::new();
                        io::stdin().read_line(&mut input)?;
                        if !input.trim().eq_ignore_ascii_case("y") {
                            println!("Cancelled.");
                            return Ok(());
                        }
                    }
                    // An empty value is refused (never "everything").
                    let removed = if by_source {
                        kb.delete_source(source.as_deref().unwrap_or_default())
                            .await?
                    } else {
                        let path = path.as_deref().unwrap_or_default();
                        kb.delete_path(std::path::Path::new(path)).await?
                    };
                    println!("Deleted {removed} chunks of {what} from '{name}'.");
                    return Ok(());
                }

                let stats = kb.stats().await?;

                println!(
                    "Knowledge base '{}' contains {} documents.",
                    name, stats.document_count
                );

                if !force {
                    print!("Delete all documents? [y/N] ");
                    use std::io::{self, Write};
                    io::stdout().flush()?;

                    let mut input = String::new();
                    io::stdin().read_line(&mut input)?;

                    if !input.trim().eq_ignore_ascii_case("y") {
                        println!("Cancelled.");
                        return Ok(());
                    }
                }

                kb.delete().await?;
                println!("Knowledge base '{}' deleted.", name);

                Ok::<_, Box<dyn std::error::Error>>(())
            })?;
        }
    }

    Ok(())
}

// =============================================================================
// Distributed inference
// =============================================================================

#[cfg(feature = "distributed")]
fn run_shard_server(
    host: &str,
    port: u16,
    name: &str,
    gpu: bool,
    join: Option<(
        llama_rs::distributed::ShardIdentity,
        llama_rs::distributed::JoinPlan,
    )>,
) {
    use llama_rs::distributed::ShardServer;

    let rt = tokio::runtime::Runtime::new().expect("Failed to create tokio runtime");
    rt.block_on(async {
        // Bind first so the port a join announces is the one actually held
        // (and `--port 0` picks a free one). The default `::` listens
        // dual-stack, so a root that dials the shard back over IPv6 (it
        // joined over IPv6) reaches it too.
        let listener = match llama_rs::distributed::transport::bind_listener(host, port).await {
            Ok(l) => l,
            Err(e) => {
                eprintln!("Cannot bind {host}:{port}: {e}");
                std::process::exit(1);
            }
        };
        let bound_addr = listener.local_addr().ok();
        let bound = bound_addr.map(|a| a.port()).unwrap_or(port);

        // A shard that joins holds the cluster secret, and serves only the
        // root its joiner holds (published to `root`).
        let mut join = join;
        let server = match join.as_mut() {
            Some((me, plan)) => {
                let root = llama_rs::distributed::shard_auth::RootWatch::default();
                plan.root_watch = Some(root.clone());
                ShardServer::new(name, gpu)
                    .with_secret(me.secret.clone())
                    .with_cluster(me.cluster.clone())
                    .with_root_watch(root)
            }
            None => ShardServer::new(name, gpu),
        };
        eprintln!(
            "Starting shard server '{}' on {}",
            name,
            bound_addr.map_or_else(|| format!("{host}:{bound}"), |a| a.to_string())
        );
        let instance_id = server.instance_id().to_string();
        let _joiner = match join {
            Some((mut me, plan)) => {
                me.grpc_port = bound;
                me.instance_id = Some(instance_id);
                // Bound to one specific interface: the root must dial that
                // one, not whichever interface the Join happened to leave
                // from (a multi-homed host -- interconnect plus LAN).
                // (The same rule the cluster worker uses.)
                if me.advertise_host.is_none() {
                    me.advertise_host = bound_addr
                        .and_then(|a| llama_rs::distributed::transport::advertisable_bind(a.ip()));
                }
                let how = match (plan.mdns, plan.root.as_deref()) {
                    (true, Some(r)) => format!("over mDNS, falling back to {r}"),
                    (true, None) => "over mDNS".to_string(),
                    (false, Some(r)) => format!("at {r}"),
                    (false, None) => unreachable!("join requires --mdns or --root"),
                };
                // `warn!` so it shows under the default filter, like the
                // other startup lines.
                tracing::warn!("Joining cluster '{}' {how}", me.cluster);
                match llama_rs::distributed::discovery::spawn_shard_joiner(me, plan) {
                    Ok(j) => Some(j),
                    Err(e) => {
                        tracing::error!("Cannot join the cluster: {e}");
                        std::process::exit(1);
                    }
                }
            }
            None => None,
        };

        if let Err(e) = server.serve_on(listener).await {
            eprintln!("Shard server error: {}", e);
            std::process::exit(1);
        }
    });
}

#[cfg(feature = "distributed")]
fn run_discover(timeout: u64) {
    let rt = tokio::runtime::Runtime::new().expect("Failed to create tokio runtime");
    match rt.block_on(llama_rs::distributed::discovery::browse_roots(
        std::time::Duration::from_secs(timeout),
    )) {
        Ok(roots) if roots.is_empty() => {
            eprintln!("No llama-rs cluster roots or gateways found over mDNS in {timeout}s.");
        }
        Ok(roots) => {
            for r in roots {
                println!(
                    "cluster '{}'  {} {}  join {}  protocol {}",
                    r.cluster,
                    r.role,
                    r.instance,
                    r.addresses.join(", "),
                    r.protocol
                );
            }
        }
        Err(e) => {
            eprintln!("mDNS discovery failed: {e}");
            std::process::exit(1);
        }
    }
}

#[cfg(feature = "distributed")]
fn run_expert_shard_server(host: &str, port: u16, name: &str, model: &str, experts: &str) {
    use llama_rs::distributed::{ExpertShardServer, parse_expert_range};

    let (start, end) = match parse_expert_range(experts) {
        Ok(range) => range,
        Err(e) => {
            eprintln!("Invalid --experts range: {}", e);
            std::process::exit(1);
        }
    };

    let rt = tokio::runtime::Runtime::new().expect("Failed to create tokio runtime");
    rt.block_on(async {
        let addr: std::net::SocketAddr = format!("{}:{}", host, port)
            .parse()
            .expect("Invalid host:port");

        let server = match ExpertShardServer::load(name, std::path::Path::new(model), start, end) {
            Ok(server) => server,
            Err(e) => {
                eprintln!("Expert shard server error: {}", e);
                std::process::exit(1);
            }
        };
        eprintln!(
            "Starting expert shard server '{}' (experts {}..{}) on {}",
            name, start, end, addr
        );

        if let Err(e) = server.serve(addr).await {
            eprintln!("Expert shard server error: {}", e);
            std::process::exit(1);
        }
    });
}

#[cfg(feature = "distributed")]
fn run_cluster_status(config_path: &str) {
    use llama_rs::distributed::ClusterConfig;
    use llama_rs::distributed::proto::HealthRequest;
    use llama_rs::distributed::proto::shard_service_client::ShardServiceClient;

    // The same specs `--distributed` takes, `mdns[:CLUSTER[:N]]` included.
    let config = match ClusterConfig::from_spec(config_path) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("Error loading cluster config: {}", e);
            std::process::exit(1);
        }
    };

    let rt = tokio::runtime::Runtime::new().expect("Failed to create tokio runtime");
    rt.block_on(async {
        eprintln!("Cluster status ({} listed shards):", config.shards.len());
        eprintln!("Model: {}", config.model_path);
        if let Some(d) = &config.discovery {
            eprintln!(
                "Discovery: shards also join at runtime (cluster '{}', join port {}); \
                 `llama-rs discover` lists running roots",
                d.cluster, d.join_port
            );
        }
        eprintln!();

        for shard_spec in &config.shards {
            eprint!("  {} ({}) ... ", shard_spec.name, shard_spec.address);

            let endpoint = match llama_rs::distributed::transport::endpoint(
                &shard_spec.address,
                config.connect_timeout(),
            ) {
                Ok(e) => e,
                Err(e) => {
                    eprintln!("INVALID ADDRESS: {}", e);
                    continue;
                }
            };

            match endpoint.connect().await {
                Ok(channel) => {
                    let mut client = ShardServiceClient::new(channel);
                    match client.health(HealthRequest::default()).await {
                        Ok(resp) => {
                            let h = resp.into_inner();
                            if h.healthy {
                                eprintln!("HEALTHY");
                                eprintln!(
                                    "    Backend: {}, Layers: {}..{} ({} loaded), KV cache: {} bytes{}",
                                    h.backend_name,
                                    h.layer_start,
                                    h.layer_end,
                                    h.layers_loaded,
                                    h.memory_used,
                                    if h.gpu_available { ", GPU" } else { "" }
                                );
                            } else {
                                eprintln!("UNHEALTHY");
                            }
                        }
                        Err(e) => {
                            eprintln!("ERROR: {}", e);
                        }
                    }
                }
                Err(e) => {
                    eprintln!("UNREACHABLE: {}", e);
                }
            }
        }
    });
}

// ============================================================================
// Council
// ============================================================================

#[cfg(feature = "council")]
fn run_council(
    config_path: &str,
    prompt: Option<&str>,
    transcript: bool,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    use futures::StreamExt;
    use llama_rs::council::builder::build_agents;
    use llama_rs::council::config::{CouncilConfig, EmbedderConfig};
    use llama_rs::council::embedder::Embedder;
    use llama_rs::council::event::CouncilEvent;
    use llama_rs::council::local_embedder::LocalGgufEmbedder;
    use llama_rs::council::{Council, CouncilParams};
    use std::io::{BufRead, Write};
    use std::sync::Arc;

    let raw = std::fs::read_to_string(config_path)?;
    let cfg = CouncilConfig::from_toml_str(&raw)?;

    let prompt_owned: String;
    let prompt_str: &str = match prompt {
        Some(p) => p,
        None => {
            let mut s = String::new();
            let stdin = std::io::stdin();
            for line in stdin.lock().lines() {
                s.push_str(&line?);
                s.push('\n');
            }
            prompt_owned = s.trim().to_string();
            &prompt_owned
        }
    };
    if prompt_str.is_empty() {
        return Err("empty prompt".into());
    }

    let rt = tokio::runtime::Runtime::new()?;
    rt.block_on(async move {
        let (experts, synthesizer) = build_agents(&cfg).await?;
        let embedder: Arc<dyn Embedder> = match &cfg.embedder {
            EmbedderConfig::LocalGguf { path } => Arc::new(LocalGgufEmbedder::load(path)?),
        };

        let council = Council::new(
            experts,
            synthesizer,
            embedder,
            CouncilParams::from_config(&cfg),
        );

        let mut stream = Box::pin(council.deliberate_stream(prompt_str));
        let stdout = std::io::stdout();
        let mut out = stdout.lock();
        let mut failed = false;
        while let Some(ev) = stream.next().await {
            if transcript {
                let json =
                    serde_json::to_string(&ev).map_err(|e| format!("serialize event: {e}"))?;
                writeln!(out, "{json}").ok();
            } else if let CouncilEvent::FinalToken { delta } = &ev {
                write!(out, "{delta}").ok();
                out.flush().ok();
            }
            if let CouncilEvent::CouncilFailed { .. } = &ev {
                failed = true;
            }
        }
        if !transcript {
            writeln!(out).ok();
        }
        if failed {
            return Err::<(), Box<dyn std::error::Error + Send + Sync>>(
                "council failed (see transcript)".into(),
            );
        }
        Ok(())
    })
}

/// `llama-rs convert` — SafeTensors to GGUF.
///
/// A bare `owner/repo` SOURCE is fetched from HuggingFace; anything that
/// exists as a directory is converted in place. The distinction is made by
/// looking at the filesystem first, so a local directory called `a/b` is
/// never mistaken for a repo id.
fn run_convert(
    source: &str,
    output: &str,
    quantize: &str,
    max_shard_size: Option<&str>,
    scratch: Option<&str>,
    resume: bool,
    threads: Option<usize>,
) -> Result<(), Box<dyn std::error::Error>> {
    use llama_rs::convert::run::{ConvertOptions, convert_directory};
    use llama_rs::gguf::GgmlType;

    let target = match quantize.to_lowercase().as_str() {
        "q4_k" | "q4k" => GgmlType::Q4K,
        "q5_k" | "q5k" => GgmlType::Q5K,
        "q6_k" | "q6k" => GgmlType::Q6K,
        "q8_0" | "q8" => GgmlType::Q8_0,
        "f32" => GgmlType::F32,
        "bf16" => GgmlType::BF16,
        "f16" => GgmlType::F16,
        other => {
            return Err(format!(
                "unknown quantization {other:?}; expected one of q4_k, q5_k, q6_k, q8_0, \
                 f32, bf16, f16"
            )
            .into());
        }
    };

    let max_shard_bytes = match max_shard_size {
        Some(spec) => Some(parse_size(spec)?),
        None => None,
    };

    let opts = ConvertOptions {
        target,
        max_shard_bytes,
        resume,
        threads,
    };
    let out_path = std::path::Path::new(output);

    let src_path = std::path::Path::new(source);
    let summary = if src_path.is_dir() {
        convert_directory(src_path, out_path, &opts)?
    } else {
        #[cfg(not(feature = "huggingface"))]
        {
            let _ = scratch;
            return Err(format!(
                "{source} is not a directory, and this build has no HuggingFace \
                 support to fetch it as a repository (build with --features \
                 huggingface)"
            )
            .into());
        }
        #[cfg(feature = "huggingface")]
        let scratch = scratch.map(std::path::PathBuf::from).unwrap_or_else(|| {
            out_path
                .parent()
                .unwrap_or(std::path::Path::new("."))
                .join("llama-rs-convert-scratch")
        });
        #[cfg(feature = "huggingface")]
        {
            eprintln!(
                "streaming {source} through {} -- one input shard resident at a time",
                scratch.display()
            );
            llama_rs::convert::hub::convert_from_hub(source, out_path, &scratch, &opts, true)?
        }
    };

    println!(
        "Converted {} tensor(s) into {} shard(s) ({} already done)",
        summary.tensors, summary.shards_written, summary.shards_skipped
    );
    if !summary.index_restored {
        eprintln!(
            "warning: the source checkpoint's model.safetensors.index.json was \
             narrowed during conversion and could not be restored; fix it before \
             anything else reads that directory"
        );
    }
    if !summary.unmapped.is_empty() {
        eprintln!(
            "warning: {} source tensor(s) had no GGUF name and were NOT written:",
            summary.unmapped.len()
        );
        for n in &summary.unmapped {
            eprintln!("  {n}");
        }
    }
    Ok(())
}

/// Parse a size like `4G`, `512M`, or a raw byte count.
fn parse_size(spec: &str) -> Result<u64, Box<dyn std::error::Error>> {
    let s = spec.trim();
    let (digits, mult) = match s.chars().last() {
        Some('G') | Some('g') => (&s[..s.len() - 1], 1024u64 * 1024 * 1024),
        Some('M') | Some('m') => (&s[..s.len() - 1], 1024u64 * 1024),
        Some('K') | Some('k') => (&s[..s.len() - 1], 1024u64),
        _ => (s, 1),
    };
    let n: u64 = digits.trim().parse().map_err(|_| {
        format!("cannot parse size {spec:?}; expected e.g. 4G, 512M or a byte count")
    })?;
    n.checked_mul(mult)
        .ok_or_else(|| format!("size {spec:?} overflows").into())
}

/// A declared knowledge base for a read-only `llama-rs rag kb-*` command,
/// opened without DDL: `None` (after saying so) when its table does not
/// exist yet -- the knowledge base is empty -- so no read ever creates one.
/// `embed`: attach the configured embedding model (a command that embeds
/// a query), loaded only once the table is known to exist.
#[cfg(feature = "rag")]
async fn open_declared_kb(
    name: &str,
    config: Option<&str>,
    embed: bool,
) -> Result<Option<llama_rs::rag::KnowledgeBase>, Box<dyn std::error::Error>> {
    use llama_rs::rag::{KnowledgeBase, KnowledgeBaseConfig, RagConfig};
    let storage = RagConfig::load_cli(config)?.declared_knowledge_base(name)?;
    if embed {
        // A missing setting is reported before connecting to anything.
        llama_rs::rag::configured_model(&storage)?;
    }
    let retrieval = llama_rs::rag::RetrievalConfig::for_store(&storage);
    let kb = KnowledgeBase::connect(KnowledgeBaseConfig {
        name: name.to_string(),
        storage,
        retrieval,
        ..Default::default()
    })
    .await?;
    if !kb.table_exists().await? {
        println!("Knowledge base '{name}' has no documents yet.");
        return Ok(None);
    }
    if embed {
        let embedder = load_cli_embedder(&kb.config().storage).await?;
        return Ok(Some(kb.with_embedder(embedder)));
    }
    Ok(Some(kb))
}

/// The embedding model `storage` names, loaded on the blocking pool.
#[cfg(feature = "rag")]
async fn load_cli_embedder(
    storage: &llama_rs::rag::RagConfig,
) -> Result<std::sync::Arc<dyn llama_rs::rag::TextEmbedder>, Box<dyn std::error::Error>> {
    let storage = storage.clone();
    Ok(tokio::task::spawn_blocking(move || llama_rs::rag::load_embedder(&storage)).await??)
}

#[cfg(all(test, feature = "rag"))]
mod cli_tests {
    use super::*;
    use clap::Parser;

    fn ingest_recursive(args: &[&str]) -> bool {
        let mut argv = vec!["llama-rs", "rag", "kb-ingest", "-n", "kb", "docs"];
        argv.extend_from_slice(args);
        match Cli::try_parse_from(argv).expect("parses").command {
            Commands::Rag {
                action: RagAction::KbIngest { recursive, .. },
            } => recursive,
            _ => panic!("kb-ingest expected"),
        }
    }

    /// `--recursive` defaults to true, may be given bare (true), and can be
    /// turned off with `--recursive=false`.
    #[test]
    fn recursive_takes_an_optional_value() {
        assert!(ingest_recursive(&[]));
        assert!(ingest_recursive(&["--recursive"]));
        assert!(ingest_recursive(&["--recursive=true"]));
        assert!(!ingest_recursive(&["--recursive=false"]));
        // A bare flag before the path never takes the path as its value.
        let argv = [
            "llama-rs",
            "rag",
            "kb-ingest",
            "--recursive",
            "docs",
            "-n",
            "kb",
        ];
        let Commands::Rag {
            action: RagAction::KbIngest {
                recursive, path, ..
            },
        } = Cli::try_parse_from(argv).expect("parses").command
        else {
            panic!("kb-ingest expected");
        };
        assert!(recursive);
        assert_eq!(path, "docs");
    }
}
