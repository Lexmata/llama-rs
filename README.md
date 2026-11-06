# llama-rs

A high-performance Rust implementation of [llama.cpp](https://github.com/ggerganov/llama.cpp) - an LLM inference engine with full GGUF and ONNX support.

[![Crates.io](https://img.shields.io/crates/v/llama-rs.svg)](https://crates.io/crates/llama-rs)
[![License](https://img.shields.io/crates/l/llama-rs.svg)](LICENSE-MIT)

## Features

- **Full GGUF Support** - Load any GGUF model file compatible with llama.cpp
- **ONNX Support** - Load HuggingFace Optimum ONNX exports (F32, F16, BF16 with auto-conversion)
- **Multiple Architectures** - LLaMA, Mistral, Qwen2, Qwen3/Qwen3Next, Mixtral, TinyLlama, DeepSeek, and more
- **Quantization** - All K-quant formats (Q2_K through Q8_0) plus F16/F32
- **HuggingFace Integration** - Download models directly from HuggingFace Hub
- **Fast CPU Inference** - SIMD-optimized (AVX2, AVX-512, NEON)
- **GPU Inference** - Full GPU-resident inference on CUDA; Metal, DX12, Vulkan via Backend trait
- **Mixture of Experts** - MoE support with top-k routing (Mixtral, Qwen3Moe, DeepSeek)
- **DeltaNet/SSM** - Gated DeltaNet recurrent layers for hybrid attention/SSM models (Qwen3Next)
- **Distributed Inference** - Pipeline-parallel inference across multiple nodes via gRPC
- **RAG** - Retrieval-Augmented Generation with PostgreSQL/pgvector vector store
- **OpenAI- and Anthropic-compatible API** - HTTP server with streaming support; Claude Code can target it via `ANTHROPIC_BASE_URL`
- **Grouped Query Attention** - Efficient KV cache for GQA models
- **Streaming Output** - Token-by-token generation

## Installation

### From crates.io

```bash
cargo install llama-rs
```

### From Source

```bash
git clone https://github.com/Lexmata/llama-rs.git
cd llama-rs
cargo build --release
```

The binary will be at `target/release/llama-rs`.

### System Installation with Man Pages

**Option 1: Using cargo install (generates man pages from CLI)**

```bash
cargo install llama-rs

# Generate and install man pages
llama-rs manpages ~/.local/share/man/man1
mandb -u

# Or system-wide (requires sudo)
sudo llama-rs manpages /usr/local/share/man/man1
sudo mandb
```

**Option 2: Using make (includes detailed hand-written man pages)**

```bash
git clone https://github.com/Lexmata/llama-rs.git
cd llama-rs

# Build and install to /usr/local (requires sudo)
sudo make install

# Or install to a custom prefix
make PREFIX=~/.local install

# Install man pages only
sudo make install-man
```

After installation, access documentation with:

```bash
man llama-rs           # Main command overview
man llama-rs-run       # Run inference
man llama-rs-chat      # Interactive chat
man llama-rs-server    # HTTP server
man llama-rs-rag       # RAG operations
```

### As a Library

```toml
[dependencies]
llama-rs = "0.10"
```

## Quick Start

### Download a Model

```bash
# List available files in a repository
llama-rs download Qwen/Qwen2.5-0.5B-Instruct-GGUF

# Download a specific quantized model
llama-rs download Qwen/Qwen2.5-0.5B-Instruct-GGUF -f qwen2.5-0.5b-instruct-q4_k_m.gguf
```

### Run Inference

```bash
# Basic text generation (GGUF)
llama-rs run model.gguf -p "Hello, world!" -n 50

# ONNX model (requires config.json and tokenizer.json in same directory)
llama-rs run model.onnx -p "Hello, world!" -n 50

# With sampling parameters
llama-rs run model.gguf -p "Once upon a time" -n 100 --temperature 0.8 --top-k 40

# Deterministic output (greedy sampling)
llama-rs run model.gguf -p "1+1=" -n 5 --temperature 0
```

### Weight streaming (experimental)

For MoE models bigger than available RAM, `llama-rs run` can stream routed
expert weights from disk on demand instead of loading every expert up
front. Dense/shared weights, attention, and non-MoE layers are always
resident; only routed experts are fetched lazily through a budget-accounted
cache. Supports GGUF (all quantization formats) and SafeTensors (BF16, F16,
F32 and NVFP4 experts with per-expert lazy resolution) on CPU.

```bash
llama-rs run big-moe-model.gguf -p "Hello" -n 50 \
  --streaming \
  --streaming-budget 24G \
  --streaming-io-threads 8 \
  --streaming-cache lru
```

Flags:

- `--streaming` — opt-in; off by default. **When enabled, expert weights
  stream from disk and usage profiles are persisted by default**
  (see `--streaming-usage-file` to disable). The default (no flags) behaves
  identically to a normal load.
- `--streaming-budget <SIZE>` — RAM cap for the expert cache: a percentage
  (`"50%"`), a size (`"24G"`, `"512M"`), or a raw byte count. Defaults to
  50% of available RAM (read from `/proc/meminfo` on Linux) if omitted.
- `--streaming-io-threads <N>` — number of loader threads used for
  streaming fetches (default 8).
- `--streaming-vram-budget <SIZE>` — VRAM cap for the CUDA hybrid expert
  cache (`18G`, `512M`, or a raw byte count). Only used with `--gpu
  --streaming` on a DeepSeek model built with `--features cuda`. Defaults to
  a conservative fixed 12 GiB if unset.
- `--streaming-cache <lru|off>` — `lru` (default) keeps a budget-accounted
  LRU cache of fetched experts; `off` is a zero-copy, no-cache debug mode
  that re-reads every expert from disk on every access.
- `--streaming-requant <FORMAT>` — optionally re-quantize streamed experts
  on load (e.g., `q8_0`). Reduces memory footprint (~4× for BF16→Q8_0) but
  produces output that is not bit-identical to resident inference.
- `--streaming-usage-file <PATH|off>` — path to read/write the per-model
  usage profile (default: `<model>.llrs-usage` in the model's directory);
  `off` disables persistence (useful for ephemeral inference or testing).
  Auto-invalidates on model structural change.
- `--streaming-pin-budget <SIZE>` — expert memory budget for auto-pinning
  the hottest experts from the usage profile (percentage, size, or bytes;
  default: `budget - floor`). Pinning is carved OUT of the shared
  `--streaming-budget`, not additive to it: total resident memory (pinned +
  LRU combined) never exceeds `--streaming-budget`. An explicit value larger
  than `budget - floor` is clamped down to that ceiling rather than
  rejected, so the LRU tier always keeps at least its working-set floor.
  Requires `--streaming-cache lru` (an explicit non-zero pin budget under
  `--streaming-cache off` is a config error).
- `--streaming-repin <N>` — live re-ranking of pinned experts: up to N
  attempts per generation boundary (default: 0, disabled), each either
  growing the pinned tier (pinning a hot unpinned expert directly, while
  there's still room under the pin budget) or swapping the coldest-pinned
  expert for a hotter unpinned one once the tier is full. Allows the pin
  tier to adapt to shifting access patterns after initial warmup. Also
  requires `--streaming-cache lru`.
- `--streaming-prefetch <off|deferred|lookahead>` — background prefetch of
  streamed experts via a loader-thread pool inside the expert cache
  (default: `off`, no pool threads spawned, zero overhead). `deferred`
  applies during multi-token prefill of a streamed-MoE model: right after
  attention, the layer's exact expert set is submitted to the pool so
  later budget-chunks are fetched while earlier chunks are still computing;
  single-token decode is unaffected and keeps the unchanged per-token path.
  `lookahead` (**experimental**) additionally peeks layer L+1's router on
  layer L's output — an approximation of L+1's real input — and
  speculatively fetches the predicted experts, benefiting decode as well as
  prefill; mispredictions only warm the cache and never affect routing
  heat, and speculative loads are cancelled when a new generation step
  starts. Because the prediction is approximate, gains are
  workload-dependent, hence experimental and off by default.

**Format caveat:** SafeTensors full-precision experts (BF16/F16/F32) are
2–4× larger per read than quantized GGUF experts (e.g., Q4_K_M); GGUF
quantized formats remain the recommended choice for streaming workloads
when model quality permits. NVFP4 experts (NVIDIA ModelOpt exports, packed
two E2M1 values per byte) are the exception: they read at roughly half a
Q4_K_M expert's bytes and are dequantized to BF16 per fetch, so streaming
them is not a fallback to an eager whole-checkpoint expansion. SafeTensors MoE streaming currently applies to
DeepSeek/MLA-family checkpoints (per-expert HF tensor layout); other
SafeTensors MoE architectures are not yet covered. See
[docs/superpowers/specs/2026-07-13-expert-weight-streaming-design.md](docs/superpowers/specs/2026-07-13-expert-weight-streaming-design.md)
for the full design and current phase status.

Honest cold-performance caveat: streaming trades RAM for disk I/O. The
first pass over a model's experts (and any cache eviction under a tight
budget) pays real read latency per token that a fully resident model does
not, so decode throughput is markedly slower than non-streaming inference
on the same hardware — this trades speed for the ability to run models
that otherwise wouldn't fit in RAM at all.

**Learning cache (warmth optimization):** With `--streaming` enabled,
the cache layer automatically tracks per-expert routing heat across
inference runs and persists a usage profile (`<model>.llrs-usage`) next to
the model. This enables learning-cache optimization: hot experts can be
pre-pinned to RAM on subsequent runs via `--streaming-pin-budget`,
reducing cache misses and improving throughput at the cost of memory.
The usage file is per-model (auto-invalidates on structural fingerprint
change) and safe to delete anytime — the cache adapts to the current state.
Live `--streaming-repin` allows re-ranking to adapt as access patterns shift.

**Async prefetch and batch-union prefill:** two independent optimizations
for streamed MoE models. Async prefetch (`--streaming-prefetch`) overlaps
disk I/O with compute by fetching upcoming experts on background loader
threads instead of blocking the forward pass on each fetch; a two-priority
queue lets on-demand fetches preempt speculative ones, and stale
speculative loads are cancelled by epoch when a new generation step
begins. Separately, multi-token prefill for a streamed-MoE model collapses
per-token expert fetches into a single per-layer union of unique experts,
fetched in budget-sized chunks — under a budget too small to hold the
full union, this measurably reduces fetch count (5 union fetches vs. 8
per-token fetches in the project's own test fixture). Batch-union engages
only for streamed MoE layers on multi-token prefill; resident models and
all single-token decode take the byte-for-byte unchanged path. Both
optimizations are advisory: streamed output remains byte-identical to
resident output in every prefetch mode and with batch-union active, across
GGUF and SafeTensors (`tests/streaming_prefetch.rs`,
`tests/streaming_bit_identity.rs`, `tests/streaming_safetensors.rs`) — a
failed or cancelled prefetch never affects output, only timing.

#### CUDA hybrid tier (DeepSeek path)

With `--gpu --streaming` on a DeepSeek-family model (built with
`--features cuda`), routed experts stream through a memory hierarchy instead
of being pre-uploaded to VRAM:

```
NVMe → OS page cache → ExpertStore (RAM) → VRAM expert cache → compute
```

- The **dense core** (norms, attention/MLA, router, shared experts) stays
  resident in VRAM, exactly as in non-streaming GPU inference.
- Routed experts are fetched per token from the RAM `ExpertStore` and
  uploaded on demand into a budget-accounted **VRAM expert cache** (LRU tier
  + heat-pinned hot sub-tier, capped by `--streaming-vram-budget`). VRAM
  hits skip disk and the RAM→VRAM copy entirely.
- Uploads overlap GPU compute via a pinned-host staging ring and a
  dedicated copy stream: 3 slots × 128 MiB, a constant ~384 MiB footprint
  independent of the VRAM cache's own budget. The cache itself stays
  pageable — pinning tens of GB of expert weights on a shared desktop GPU
  box would make that memory unswappable. If the staging ring can't be
  constructed (e.g. pinned host memory exhausted), uploads fall back to a
  synchronous path with no loss of correctness, just without the overlap.
- If a VRAM upload fails under memory pressure, the cache evicts and
  retries, falling back to the RAM tier rather than crashing.

**Scope:** the CUDA hybrid tier is specified and validated on the
**DeepSeek path only**. GPU inference is **not bit-identical to CPU**
(unchanged); the correctness bar for streaming is streamed-GPU ==
resident-GPU output on the same model and tokens, with the CPU path
remaining the determinism oracle.

### Model Information

```bash
llama-rs info model.gguf
llama-rs info model.onnx
```

## Supported Models

| Model Family | Status | Notes |
|--------------|--------|-------|
| LLaMA/LLaMA2/LLaMA3 | ✅ | Full support |
| Mistral | ✅ | Use `[INST]...[/INST]` format |
| Qwen2/Qwen2.5 | ✅ | Includes attention biases |
| Qwen3 | ✅ | Dense model with QK norm, partial RoPE |
| Qwen3Moe | ✅ | MoE with top-k expert routing |
| Qwen3Next | ✅ | Hybrid attention + DeltaNet recurrent layers; GGUF or SafeTensors (e.g. Qwen3-Coder-Next) |
| Qwen3.5 (`qwen3_5_text`) | ✅ | Gated DeltaNet + gated attention hybrid, partial RoPE; SafeTensors with optional PEFT LoRA merge at load; CPU and CUDA (streaming hidden-only bf16 engine). Used by `llama-rs-server --jev` (JEV-9B) |
| Mixtral | ✅ | MoE with top-2 expert routing |
| TinyLlama | ✅ | GQA support |
| DeepSeek-Coder | ✅ | Linear RoPE scaling |
| DeepSeek V2 | ✅ | MLA attention + MoE (softmax routing), YaRN; SafeTensors, CPU |
| DeepSeek V3 / R1 | ✅ | MLA + aux-loss-free MoE (sigmoid, noaux_tc, correction bias); SafeTensors, CPU |
| Kimi K2.5 / Kimi-VL | ✅ | DeepSeek-V3 text backbone via wrapper detection; TikToken tokenizer; text-only. Validated end-to-end on Kimi-VL-A3B; full K2.5 (1T) is config-validated only |
| GLM-5.2 | ✅ | DeepSeek-V3-shaped MLA + MoE with DSA (DeepSeek Sparse Attention); CPU and fused CUDA. GGUF and SafeTensors. Use `--dsa off` to force dense attention; `--dsa-topk N` overrides the model's top-k |
| CodeLlama | ✅ | LLaMA-based |
| Yi | ✅ | LLaMA-based |

See [MODEL_COMPATIBILITY.md](docs/MODEL_COMPATIBILITY.md) for detailed compatibility information.

We're always looking to refine output quality and extend support to as many open models as possible. That said, testing and validation happen on consumer hardware — we don't have enterprise-grade GPU infrastructure to develop against, so models too large to run on something like a DGX Spark are currently out of reach for us to properly support.

## Quantization Formats

| Format | Bits | Quality | Size (7B) |
|--------|------|---------|-----------|
| Q2_K | 2 | Low | ~2.5 GB |
| Q3_K | 3 | Fair | ~3.0 GB |
| Q4_K_M | 4 | Good | ~4.0 GB |
| Q5_K_M | 5 | Better | ~5.0 GB |
| Q6_K | 6 | High | ~5.5 GB |
| Q8_0 | 8 | Excellent | ~7.0 GB |
| F16 | 16 | Full | ~14 GB |

## Feature Flags

| Feature | Default | Description |
|---------|---------|-------------|
| `cpu` | ✅ | CPU backend with SIMD (AVX2, AVX-512, NEON) |
| `huggingface` | ✅ | HuggingFace Hub model downloading |
| `cli` | ✅ | Command-line interface |
| `client` | ✅ | HTTP client for remote inference |
| `onnx` | ✅ | ONNX model loading via HuggingFace Optimum |
| `cuda` | | NVIDIA GPU acceleration via CUDA |
| `metal` | | Apple Silicon GPU acceleration via Metal |
| `dx12` | | Windows GPU acceleration via DirectX 12 |
| `vulkan` | | Cross-platform GPU acceleration via Vulkan |
| `server` | | HTTP server with OpenAI-compatible API |
| `rag` | | RAG with PostgreSQL/pgvector vector store |
| `distributed` | | Pipeline-parallel inference via gRPC |
| `diagnostics` | | Keep streaming wiring test oracles runnable under `--release` (not a default; adds a relaxed atomic increment per streamed layer) |

## GPU Acceleration

### CUDA (NVIDIA GPUs)

```bash
CUDA_PATH=/opt/cuda cargo build --release --features cuda
llama-rs run model.gguf -p "Hello" --gpu
```

Requires NVIDIA GPU with compute capability 6.0+ and CUDA Toolkit 12.0+.

The CUDA backend provides full GPU-resident inference via `GpuOnlyInference`, keeping all weights, KV cache, and intermediate tensors in VRAM. Custom kernels handle quantized dequantization, fused RMS norm, RoPE, DeltaNet, and MoE expert dispatch entirely on GPU.

### Metal (Apple Silicon / macOS)

```bash
cargo build --release --features metal
llama-rs run model.gguf -p "Hello" --gpu
```

Requires macOS with Metal-capable GPU.

### DirectX 12 (Windows)

```bash
cargo build --release --features dx12
llama-rs run model.gguf -p "Hello" --gpu
```

Requires Windows 10+ with a DirectX 12 compatible GPU.

### Vulkan (Cross-platform)

```bash
cargo build --release --features vulkan
llama-rs run model.gguf -p "Hello" --gpu
```

Requires Vulkan SDK and a Vulkan-capable GPU.

**GPU-accelerated operations (all backends):**
- Element-wise: add, mul, scale
- Activations: SiLU, GELU
- Normalization: RMS norm
- Softmax
- RoPE positional embeddings
- Vector-matrix multiplication (f32)

**CUDA-exclusive operations:**
- Quantized dequantization (Q4_K_M, Q6_K, Q8_0, etc.) on GPU
- Fused RMS norm kernels
- DeltaNet recurrent layer kernels
- MoE expert routing and dispatch
- KV cache management on GPU
- DSA (DeepSeek Sparse Attention) for GLM-5.2 models

### DSA Sparse Attention (GLM-5.2)

GLM-5.2 (`glm_moe_dsa` / `GlmMoeDsaForCausalLM`) runs DSA sparse attention on both the CPU and the fused CUDA path. DSA selects a top-k subset of positions to attend over, reducing quadratic attention cost on long contexts.

`--dsa off` forces dense attention (every position) on both backends. `--dsa-topk N` overrides the model's own `index_topk` metadata. When sequence length is below the configured top-k, DSA is dense-equivalent on both backends (selection covers every cached position).

Top-k selection runs on the host for both backends using the same selection code (`model::dsa::select_topk`), so GPU and CPU agree on the selected positions whenever the score ordering is stable under float noise. The GPU and CPU score kernels use different float reduction orders, so near-ties within ~1e-6 of each other around the top-k cutoff can legitimately order differently. GPU vs CPU numeric output is close but not bit-identical (a pre-existing property of the fused path).

**Known limitation:** MTP (multi-token prediction) on GLM is not available on the GPU path.

### MTP Speculative Decoding

`--mtp` (on the `run` command) enables speculative decoding for DeepSeek V3-shaped and GLM-5.2 models that have a loaded MTP (multi-token prediction) head. It is **greedy-only**: at any non-zero `--temperature`, or when the loaded model has no MTP head, or when the required MLA cache isn't present, the engine prints a `note: ...` line and falls back to plain decoding rather than failing. It is also not available on the fused GPU path yet — passing `--gpu --mtp` together runs plain GPU decoding with a note, same as above.

When MTP actually runs, the run summary reports acceptance rate and draft/verify timings, e.g.:

```
MTP: drafted 24 accepted 19 (79% acceptance), draft 3.2ms verify 11.4ms
```

Acceptance rate alone doesn't say whether MTP was a net win for a given model and hardware — a high acceptance rate can still lose if the draft head costs more than the main-model pass it saves. Whether `--mtp` is worth enabling for your workload is an open, measured question; there is no blanket performance claim here.

## RAG (Retrieval-Augmented Generation)

pgvector-backed vector store for retrieval-augmented generation. Enable with `--features rag`.

### Setup

Requires PostgreSQL with the [pgvector](https://github.com/pgvector/pgvector) extension:

```bash
# Docker (quickstart)
docker run -d --name pgvector -p 5432:5432 \
  -e POSTGRES_PASSWORD=password \
  pgvector/pgvector:pg16
```

### Library Usage

```rust
use llama_rs::{RagConfig, RagStore, NewDocument};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let config = RagConfig::new("postgresql://user:pass@localhost/mydb")
        .with_table_name("documents")
        .with_dimensions(384);

    let store = RagStore::new(config).await?;
    store.create_table().await?;

    // Insert documents
    let doc = NewDocument {
        content: "Rust is a systems programming language.".into(),
        embedding: vec![0.1; 384],
        metadata: Some(serde_json::json!({"topic": "rust"})),
    };
    store.insert(&doc).await?;

    // Semantic search
    let query_embedding = vec![0.1; 384];
    let results = store.search(&query_embedding, 10, None).await?;

    for result in results {
        println!("{}: {}", result.score, result.content);
    }

    Ok(())
}
```

### Features

- **Search modes**: Semantic (vector), keyword (tsvector), and hybrid with Reciprocal Rank Fusion
- **Distance metrics**: Cosine similarity, L2 distance, inner product
- **Indexing**: HNSW and IVFFlat with configurable parameters
- **Metadata filtering**: Eq, In, Range, Contains, and compound AND/OR/NOT filters
- **KnowledgeBase**: High-level API for document ingestion, chunking, and retrieve-and-generate
- **Configuration**: TOML files with environment variable overrides

### Server knowledge bases

`llama-rs-server --rag-config rag.toml` (or `[server] rag_config` in `config.toml`) serves the knowledge bases the file declares, each isolated in its own table of the same database (`<embeddings.table_name>_<id>`), so documents ingested into one are never returned by another:

```toml
knowledge_bases = ["hr", "public"]   # before any [section]

[database]
connection_string = "postgres://user:pass@localhost:5432/mydb"
```

Ids are lowercase letters, digits and `_`, declared once each, and short enough that each table name fits Postgres's 63-byte limit (checked after environment overrides such as `RAG_TABLE_NAME`); a bad list, or a `--rag-config` path that does not exist, stops the server at startup. Without `--rag-config`, a `rag.toml` in the working directory is the settings file even when the URL comes from `RAG_DATABASE_URL` or `config.toml`. A file may declare only `knowledge_bases`, leaving the URL to those sources. With none declared there is one knowledge base, `default`. Missing tables are created in the background at startup, so a slow database never delays the server; an existing table is never altered, so tables an operator created in advance work under a role that may only read and write rows. A database that is down then is logged, and an ingest creates a table still missing. Indexes are built or repaired in the background after ingests (and at startup), one build per table at a time across all servers; an IVFFlat index waits until the table holds ten rows per list (1,000 with the default 100 lists), and until then searches scan the table, exactly. The `llama-rs rag kb-*` commands use the same tables for the same ids (`--config rag.toml`) and refuse an undeclared name. A `--rag-config` file with no database URL from any source (the file, `--rag-database-url` / `RAG_DATABASE_URL`, or `config.toml`) stops the server; `[server] rag_config` in `config.toml` with a missing file or no URL is a warning, and RAG stays off. Every `/v1/rag` route that takes a knowledge-base id answers `404` for an undeclared one; clients cannot create knowledge bases, and adding or removing one is a config edit and a restart. A `DELETE` clears that knowledge base's documents and leaves it declared.

### CLI

```bash
# Index documents (positional path, not --source)
llama-rs rag index ./docs/ --config rag.toml

# Search (positional query, not --query)
llama-rs rag search "How does authentication work?" --config rag.toml
```

## Council of Experts

Run a multi-round debate across network-connected agents and synthesize a single final answer. Each round, every expert answers in parallel; refinement rounds feed peer answers (anonymized) back to each expert. The council stops early on convergence (cosine similarity over answer embeddings) or when the round cap is hit. A dedicated synthesizer produces the final response.

Agents may be llama-rs servers over gRPC *or* any OpenAI-compatible HTTP endpoint — the existing `llama-rs-server` binary works out of the box as a council agent.

**Enable the feature:**

```toml
llama-rs = { version = "0.15", features = ["council"] }
```

**Example config (`council.toml`):**

```toml
min_rounds = 2
max_rounds = 4
convergence_threshold = 0.92

[embedder]
kind = "local_gguf"
path = "/path/to/all-MiniLM-L6-v2.gguf"

[[agent]]
role = "expert"
endpoint = "http://localhost:8080"
model = "qwen2.5-0.5b"
timeout_ms = 30000

[[agent]]
role = "expert"
endpoint = "http://localhost:8081"
model = "llama-3.2-1b"
timeout_ms = 30000

[[agent]]
role = "synthesizer"
endpoint = "http://localhost:8082"
model = "deepseek-v3"
timeout_ms = 60000
```

**CLI:**

```bash
# Final answer only
llama-rs council --config council.toml -p "Summarize this contract."

# Full structured transcript as NDJSON
llama-rs council --config council.toml -p "..." --transcript | jq .
```

**HTTP (orchestrator mode):** With the council feature enabled, `llama-rs-server` exposes two extra endpoints:

- `POST /v1/council/completions` — returns `{ "answer": "..." }` as JSON
- `POST /v1/council/transcript` — SSE stream of structured events (`expert_token`, `round_completed`, `convergence_check`, `final_token`, ...)

Both accept a body of the form `{ "prompt": "...", "config_toml": "..." }`.

**Known limitation (v1):** llama-rs agents are reached via the OpenAI HTTP fallback, not native gRPC. A dedicated gRPC `Council` server lands in a follow-up — the orchestrator side is already in place.

## ONNX Support

llama-rs can load models exported to ONNX format via [HuggingFace Optimum](https://huggingface.co/docs/optimum/). ONNX support is enabled by default.

**Supported formats:**
- F32, F16, and BF16 weight tensors (F16/BF16 auto-converted to F32)
- External data files (`.onnx_data`) for large models
- Graph-traced tensor name resolution for Optimum exports

**Requirements:**

An ONNX model directory must contain:
- `model.onnx` — the model graph and weights
- `config.json` — HuggingFace model configuration
- `tokenizer.json` — HuggingFace tokenizer

**Exporting a model to ONNX:**

```bash
pip install optimum[onnxruntime]
optimum-cli export onnx --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 ./tinyllama-onnx/
```

```bash
llama-rs run ./tinyllama-onnx/model.onnx -p "Hello!" -n 50
```

## Library Usage

```rust
use std::sync::Arc;

use llama_rs::{
    backend::cpu::CpuBackend,
    gguf::GgufFile,
    model::{load_llama_model, InferenceContext, Model},
    sampling::{Sampler, SamplerConfig},
    tokenizer::Tokenizer,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Load model
    let model = load_llama_model("model.gguf")?;
    let gguf = GgufFile::open("model.gguf")?;
    let tokenizer = Tokenizer::from_gguf(&gguf)?;

    // Setup inference
    let backend: Arc<dyn llama_rs::backend::Backend> = Arc::new(CpuBackend::new());
    let mut ctx = InferenceContext::new(model.config(), backend);
    let sampler_config = SamplerConfig {
        temperature: 0.8,
        top_k: 40,
        top_p: 0.9,
        ..Default::default()
    };
    let mut sampler = Sampler::new(sampler_config, model.config().vocab_size);

    // Encode prompt
    let tokens = tokenizer.encode("Hello, world!", true)?;

    // Generate
    let mut output_tokens = tokens.clone();
    for _ in 0..50 {
        let logits = model.forward(&output_tokens[output_tokens.len()-1..], &mut ctx)?;
        let next_token = sampler.sample(&logits, &output_tokens);
        output_tokens.push(next_token);

        // Decode and print
        if let Ok(text) = tokenizer.decode(&[next_token]) {
            print!("{}", text);
        }
    }
    
    Ok(())
}
```

## CLI Reference

```
llama-rs <COMMAND>

Commands:
  info         Display model information
  run          Run inference on a model
  chat         Interactive chat mode
  quantize     Quantize a model
  bench        Benchmark model performance
  embed        Extract embeddings
  download     Download a model from HuggingFace Hub
  models       Manage cached models
  rag          RAG operations (with --features rag)
  init-config  Generate example config file
  manpages     Generate and install man pages
  help         Print help

Run Options:
  -p, --prompt <PROMPT>          Input prompt
  -n, --n-predict <N>            Tokens to generate
  -t, --temperature <T>          Sampling temperature (0.0 = greedy)
      --top-k <K>                Top-k sampling (0 = disabled)
      --top-p <P>                Top-p (nucleus) sampling
      --repeat-penalty <R>       Repetition penalty
      --seed <SEED>              Random seed for reproducibility
      --gpu                      Use GPU acceleration (requires GPU feature)
      --mtp                      MTP speculative decoding (DeepSeek/GLM-5.2 models
                                  with an MTP head; greedy sampling only — see
                                  "MTP Speculative Decoding" below)
      --dsa <on|off>             Enable/disable DSA sparse attention for GLM-5.2 [default: on]
      --dsa-topk <N>             Override DSA top-k selection size (ignored when --dsa off)
```

The HTTP server is a separate binary, `llama-rs-server <MODEL> [OPTIONS]` (requires `--features server`); see `man llama-rs-server`.

### Using the server from Claude Code

`llama-rs-server` also speaks the Anthropic Messages API (`POST /v1/messages`, streaming and non-streaming, plus `POST /v1/messages/count_tokens`), so Claude Code can drive a local model directly:

```bash
llama-rs-server model.gguf --port 8080 --max-context-len 65536
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_API_KEY=unused ANTHROPIC_MODEL=local claude
```

Prompts are rendered through the model's own GGUF chat template, and tool calls in the model's native markup (GLM `<tool_call>name<arg_key>…`, Hermes/Qwen JSON `<tool_call>`, Qwen3-Coder `<function=…>`, Kimi K2, DeepSeek V3) come back as `tool_use` blocks; `<think>` reasoning comes back as `thinking` blocks. A Claude Code turn carries 15–25k tokens of system prompt and tool schemas before any conversation, so run the server with a context window of 64k or more. The endpoint is unauthenticated, so keep the server on localhost or behind an authenticating proxy. Assistant prefill is supported (end the `messages` array with an assistant turn and the model continues it). Prompt caching is not implemented (usage reports zero cache tokens); image and document blocks are replaced by a text placeholder, and Anthropic server tools are rejected with `invalid_request_error`.
`llama-rs-server --distributed <cluster.toml>` (requires `--features distributed,server`) serves the model pipeline-parallel across the gRPC shards the cluster TOML names, taking the same `--gpu`, `--ctx-len`, `--dsa`, `--dsa-topk` and `--streaming-*` flags as `llama-rs run --distributed`. The difference from `run` is lifetime: the cluster is set up once at startup and stays warm, so a multi-hundred-GB model pays its load cost once instead of on every invocation. This node holds only the embedding, final norm and LM head. `--max-concurrent` bounds requests in flight; each is a distinct sequence on the shards, so the server clamps it to the cluster's per-shard sequence cap. A distributed server cannot hot-reload its model — `POST /v1/models/load` and `SIGHUP` refuse with an explanation; restart it instead.

`-n`/`--n-predict`, `-t`/`--temperature`, `--top-k`, `--top-p`, and `--repeat-penalty` take no CLI-level default — each is `Option<T>` in clap. The value actually used comes from this precedence: **CLI flag** (if passed) → **config file** (`[generation]` section, or `llama-rs init-config` for the template) → **built-in fallback** if no config file is loaded either. The built-in fallbacks are `n_predict` 512, `temperature` 0.7, `top_k` 40, `top_p` 0.95, `repeat_penalty` 1.1. `bench` follows the same precedence for its own options (`n_prompt` 512, `n_gen` 128, `repetitions` 3). There are no `-k` or `-s` short flags — `--top-k` and `--seed` are long-only.

`chat` follows the same precedence with one exception: when connecting to a remote server with `--server` and no `[chat]` overrides in the config file, the built-in fallbacks are `n_predict` 512, `temperature` 0.7, `top_p` 0.9 (not 0.95) — a separate, narrower code path used only for remote chat.

### Local Jev (`/v1/systemone`)

`llama-rs-server --jev` serves a local, Jev-compatible `POST /v1/systemone` classification endpoint (plus `GET /health`) instead of the chat API. It needs the `server` feature, and `cuda` for `--gpu`:

```bash
cargo build --release --features "server cuda" --bin llama-rs-server
llama-rs-server --jev --gpu --port 8787                 # default repo: autotrust/JEV-9B
llama-rs-server --jev /path/to/JEV-9B --gpu --port 8787 # or a local checkpoint directory

curl -s http://127.0.0.1:8787/v1/systemone -H 'Content-Type: application/json' -d '{
  "state": "Customer says the parcel arrived damaged and wants their money back.",
  "questions": {"refund": {"type": "noul", "instructions": "Is the customer asking for a refund?"}}
}'
```

`--jev` takes an optional Hugging Face repo id or local directory (default `autotrust/JEV-9B`). On first use the checkpoint (about 18 GB: the root-level SafeTensors shards, config and tokenizer, plus `adapter/`, `head.safetensors`, `calibration.json` and `judge_config.json`) is downloaded into the llama-rs cache (`~/.cache/llama-rs/models/autotrust--JEV-9B` on Linux) and reused afterwards. The PEFT adapter is merged into the base weights at load. With `--gpu` the merged layers are streamed to the GPU one at a time and kept in bf16 without the LM head; measured on an RTX 5090 Laptop (24 GB) this used about 13.2 GB of VRAM and a peak host RSS of about 3.6 GiB during load (about 2.2 GiB once serving), and a warm request took about 2.2 s at ~250 prompt tokens and about 9 s (8.5–10.6 s) at the 1,024-token cap. Without `--gpu` the backbone runs on the CPU and needs at least the checkpoint's ~18 GB in free RAM (it does not fit on a 15 GB machine, so that path was not measured there); the CPU path allocates one inference context at load (a KV cache for the full-attention layers only, sized for the context length, plus the DeltaNet state) and reuses it for every question; on Linux and Windows the server compares its estimated footprint, weights plus that context, with the available RAM before loading and exits with a message suggesting `--gpu` when it does not fit (on other platforms the check is skipped with a warning). `--ctx-len` (or `[generation].max_context_len` in the config file) sets the inference context (default 2,048); the effective length is the smaller of that and the model's own maximum, and must be at least 1,024. The model loads before the port binds; loading took about 2 minutes on the machine above. Progress is printed to stderr: what is being loaded (and downloaded), how long the load took, and the address once listening. Once the checkpoint is fully cached the server starts without contacting Hugging Face, so it works offline; a first download checks every file against the repository's published size and sha256.

What to know:

- **JEV-9B is not TypeSafe's Jev.** It is an independent community distillation published as `autotrust/JEV-9B` (a Qwen3.5 base, a LoRA adapter and a small decision head); answers approximate the hosted service and are not guaranteed to match it.
- All three question types are supported: `noul` (yes/no probability), `choice` (2–16 options) and `score` (2–10 levels). JEV-9B was trained on 6-level scores; for any other level count the model's 0–5 distribution is rescaled linearly onto the caller's levels, which is an **approximation**.
- Answers come back in **both shapes**: nested under `answers` (the published SystemOne shape) and copied to the top level under each question name. Because of that, the question names `id`, `object`, `created`, `model`, `answers` and `usage` are reserved and rejected with a 400 `invalid_request_error`.
- Any `Authorization` header (or none) is accepted; keep the server on localhost or behind an authenticating proxy. The server sends no CORS headers and refuses (403 `permission_error`) any request carrying an `Origin` header, so a web page in the operator's browser can neither read answers nor occupy the inference slot. Responses report `model` as `<last path component, lowercased>-local` (`jev-9b-local` for the default).
- Prompts longer than 1,024 tokens are truncated in the state only, keeping its first 60 % and last 40 %. The cut tokenizes the state's edges exactly as the untruncated prompt would.
- One request runs at a time. Up to `--max-queue-depth` more wait, in arrival order (else `[server].jev_max_queue_depth` in the config file, else 8; `0` means no waiting, so a busy server answers 503 at once; the chat queue's `max_queue_depth` does not apply); beyond that a request gets an immediate `503` with error type `overloaded_error`, so clients should retry with backoff. A request whose client disconnects leaves the queue at once while waiting, or stops before its next question once running. `--max-concurrent` does not apply in Jev mode and prints a warning, like the other chat-only flags (`--streaming*`, `--dsa*`, RAG and cluster flags; a `--rag-config` file is not even read in Jev mode). `--jev` cannot be combined with a positional `MODEL`.
- Request bodies are limited to 4 MiB (`413`, same JSON error envelope). Duplicate keys and unknown fields are rejected with a 400 `invalid_request_error`: a repeated question name, a repeated choice option, a repeated field, or a field the API does not define. Line breaks in `instructions`, in `noul` criteria and in choice option names and descriptions are folded to spaces in the prompt (the labels in the response keep your text).
- Responses keep your order: `answers` (and the top-level copies) in question order, and each `probabilities` map in option order.
- `GET /health` returns `{"status":"ok","model":...}` without waiting for a running request, or `503` with `"status":"error"` if a request panicked and no request's encoder pass has completed since (the next request whose forward pass runs clears it, even if that request then fails validation or is cancelled).

## Performance

Benchmarked on Intel i9-13900K (24 cores, AVX2) with 64GB RAM:

| Model | Quantization | Tokens/sec | Notes |
|-------|--------------|------------|-------|
| Qwen2.5-0.5B | Q4_K_M | ~1.2 t/s | 896 hidden dim |
| TinyLlama-1.1B | Q4_K_M | ~1.5 t/s | 2048 hidden dim |
| Mistral-7B | Q4_K_M | ~0.3 t/s | 4096 hidden dim |

*Current implementation prioritizes correctness over speed. Performance optimizations (batch processing, better SIMD utilization) are planned.*

Performance varies by hardware, model size, context length, and quantization.

## Contributing

Contributions are welcome! Please see [AGENTS.md](AGENTS.md) for development guidelines.

## License

Licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT License ([LICENSE-MIT](LICENSE-MIT))

at your option.

## Acknowledgments

- [llama.cpp](https://github.com/ggerganov/llama.cpp) - The original implementation
- [GGML](https://github.com/ggerganov/ggml) - Tensor library and GGUF format
- [pgvector](https://github.com/pgvector/pgvector) - PostgreSQL vector similarity search

---

**Lexmata LLC** - [jquinn@lexmata.ai](mailto:jquinn@lexmata.ai)
