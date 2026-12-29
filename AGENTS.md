# AGENTS.md

Guidelines for AI coding assistants working on llama-rs.

## Clean Room Policy (REQUIRED)

Since v0.2.0, all new code is written clean room. Do NOT read, inspect, grep, or reference the llama.cpp source code (or any other inference engine source) for implementation guidance. Design from our own GGUF/SafeTensors inspection, model cards, published papers, and first-principles reasoning. This applies to all model support, backend ops, and format parsing.

## Project Overview

llama-rs is a high-performance LLM inference engine written in Rust. The goal is full feature parity with the GGUF model ecosystem while providing idiomatic Rust APIs suitable for ecosystem contribution.

## Architecture

Monolithic library with feature flags. Key modules:

| Module | Purpose |
|--------|---------|
| `gguf/` | GGUF file format parsing and writing |
| `onnx/` | ONNX model loading (HuggingFace Optimum exports) |
| `tensor/` | Tensor types, quantization (Q2_K through Q8_0), operations |
| `backend/` | Hardware backends (CPU, CUDA, Metal, DX12, Vulkan) |
| `model/` | Model architectures (LLaMA, Mistral, Qwen2, Qwen3/Qwen3Next, Mixtral, TinyLlama, DeepSeek) |
| `sampling/` | Token sampling strategies (greedy, top-k, top-p, temperature, grammar) |
| `tokenizer/` | BPE tokenizer loaded from GGUF metadata |
| `server/` | HTTP server with OpenAI-compatible API |
| `jev/` | Local Jev `SystemOne` classifier (JEV-9B): request validation, `bare-v1` prompts, decision head, `JevRuntime` |
| `rag/` | RAG with PostgreSQL/pgvector vector store |
| `model/deltanet.rs` | Gated DeltaNet (SSM) recurrent layers for hybrid models |
| `model/moe.rs` | Mixture-of-Experts routing and expert dispatch |
| `distributed/` | Pipeline-parallel distributed inference via gRPC |
| `huggingface.rs` | HuggingFace Hub model downloading |
| `engine.rs` | High-level inference engine and chat templates |
| `config.rs` | Global configuration |

### Backend Architecture

Each backend implements the `Backend` trait from `backend/mod.rs`:

| Backend | Feature Flag | Platform | Status |
|---------|-------------|----------|--------|
| `cpu/` | `cpu` (default) | All | Production - SIMD optimized (AVX2, AVX-512, NEON) |
| `cuda/` | `cuda` | Linux/Windows | Production - Full GPU-resident inference via `gpu_only.rs` (NVIDIA compute 6.0+) |
| `metal/` | `metal` | macOS | Production - Apple Silicon and AMD GPUs |
| `dx12/` | `dx12` | Windows | Production - DirectX 12 compatible GPUs |
| `vulkan/` | `vulkan` | All | Experimental - Vulkan SDK required |
| `hailo/` | `hailo` | Linux | Experimental - Hailo AI accelerators (Hailo-8L, Hailo-8, Hailo-10H) |

### CUDA GPU-Only Inference

The CUDA backend's primary inference engine is `backend/cuda/gpu_only.rs` (`GpuOnlyInference`). It keeps all model weights, KV cache, and intermediate tensors in VRAM:

- **Quantized weights** are dequantized on-GPU via `dequant_weights.rs`
- **Fused kernels** for RMS norm, RoPE, softmax, SiLU, and element-wise ops
- **DeltaNet** recurrent layers execute entirely on GPU with custom kernels
- **MoE** expert routing and dispatch run on GPU with weight streaming for active experts
- **Attention** uses a hybrid CPU roundtrip for correctness with Qwen3Next-specific features (QK norm, partial RoPE, attention gating)

Other GPU backends (Metal, DX12, Vulkan) use the generic `TransformerLayer::forward()` path from `model/layers.rs`, which dispatches to each backend's `Backend` trait implementation and falls back to CPU for unimplemented operations.

### Hailo Backend (Hybrid CPU+NPU)

The Hailo backend (`backend/hailo/`) offloads transformer subgraphs to Hailo AI accelerators while keeping CPU-bound operations local:

| File | Purpose |
|------|---------|
| `hailo/config.rs` | `HailoConfig`, `HailoQuantization`, `HefManifest` |
| `hailo/context.rs` | `HailoContext` — device management, HEF loading, vstream I/O |
| `hailo/gpu_only.rs` | `HailoGpuInference` — hybrid forward pass orchestrator |
| `hailo/compiler.rs` | ONNX export and DFC auto-compilation to HEF |
| `hailo/mod.rs` | Module root and `Backend` trait stub (all ops unsupported) |

**Execution model** — two HEFs per layer:
- **Attention HEF**: `attn_norm → Q/K/V projections` (runs on Hailo NPU)
- **FFN HEF**: `ffn_norm → gate→SiLU→up→mul→down` (runs on Hailo NPU)
- **CPU**: embedding, RoPE, KV cache, attention scoring, O projection, residual, final norm, logits

**CLI usage**:
```bash
cargo run --release --features hailo -- run model.gguf --hailo --hef-dir /path/to/hefs -p "Hello"
cargo run --release --features hailo -- hailo-info
```

**HEF auto-compile** (requires Hailo DFC Python package):
```bash
cargo run --release --features hailo -- run model.gguf --hailo --auto-compile
```

### RAG Architecture

The `rag/` module provides retrieval-augmented generation backed by PostgreSQL with pgvector:

| File | Purpose |
|------|---------|
| `rag/config.rs` | `RagConfig`, `DatabaseConfig`, `EmbeddingsConfig`, `SearchConfig`, `IndexType`, `DistanceMetric`, `SearchType` |
| `rag/store.rs` | `RagStore` - connection pooling, CRUD, vector/keyword/hybrid search, `MetadataFilter` SQL generation |
| `rag/embedding.rs` | `EmbeddingGenerator` - generates embeddings using a loaded `LlamaModel` |
| `rag/knowledge_base.rs` | `KnowledgeBase` - high-level API for ingestion, chunking, and retrieve-and-generate |
| `rag/mod.rs` | Module exports and `RagError` / `RagResult` types |

Key types:
- `MetadataFilter` - Enum-based filter DSL (Eq, In, Range, Contains, AND/OR/NOT) compiled to parameterized SQL
- `RagContextBuilder` - Builds context strings from search results for prompt injection
- `TextChunker` - Splits documents into overlapping chunks

## Supported Models

Models verified to work correctly:

| Model | RoPE Type | Notes |
|-------|-----------|-------|
| Qwen2/Qwen2.5 | NeoX | Uses attention biases |
| Qwen3 | NeoX | QK norm, partial RoPE, attention gating |
| Qwen3Moe | NeoX | MoE with top-k expert routing |
| Qwen3Next | NeoX | Hybrid attention + DeltaNet recurrent layers, MoE. Partial RoPE rotates the LEADING `rope_dims` (HF order; GGUF keeps it). GGUF and SafeTensors (`qwen3_next`, incl. Qwen3-Coder-Next); HF parity in `tests/qwen3next_safetensors.rs` |
| Qwen3.5 (`qwen3_5_text`) + JEV-9B | NeoX (partial, first 25 % of each head) | SafeTensors only. Gated DeltaNet (3 of every 4 layers) + gated full attention, partial RoPE rotating the *first* `partial_rotary_factor` dims (`rope_partial_at_end = false`). A PEFT LoRA `adapter/` is merged at load (`model::lora_merge`, single rounding). CPU via the generic builder; CUDA via the streaming hidden-only bf16 engine (`GpuOnlyInference::from_source`, 16-token chunked prefill, no LM head). HF `transformers` + `peft` parity on the tiny fixture `tests/fixtures/qwen35/hf_reference/` (CPU and CUDA). JEV-9B (`autotrust/JEV-9B`, an independent community distillation, not TypeSafe's Jev) is served by `llama-rs-server --jev` through `jev::JevRuntime`; the real-model golden/choice/latency checks in `tests/qwen35_gpu.rs` are opt-in via `JEV_9B_DIR`, and the CPU golden (`tests/jev_runtime.rs`) is ignored by default because the bf16 model needs ~18 GB of RAM. |
| Mixtral | Normal | MoE with top-2 expert routing |
| DeepSeek-V4-Flash | Normal | Hyper-connections + hybrid compressed attention (dense/CSA/HCA), sqrtsoftplus + hash MoE, MXFP4 experts. GGUF, CPU + fused CUDA engine (`v4_gpu.rs`, keeping all model/cache/intermediate tensors in VRAM, overlaps the new `v4_*` kernels) with per-op CUDA as a fallback; both GPU paths degrade to CPU rather than failing the load (CPU + per-op remains byte-identical) |
| DeepSeek-V4.1-Flash | Normal | CPU forward (engram stubbed, DSpark off; fidelity TBD) + expert-parallel sharding, live-validated 2026-09-12 (coordinator local 0–127 + workers 128–255/256–383): 5-token output byte-exact vs single-node, killed worker aborts loudly naming worker + layer, coordinator peak ~65 GiB RSS with no temp swap. Coordinator holds its local range resident (`--streaming` is refused with expert-parallel). Any `deepseek4` file whose schedule contains 1/2 loads as V4.1. GGUF with sidecar `config.json` fallback for absent keys; SafeTensors mapping lands in a later plan. Fused CUDA path (`v41_gpu.rs`): dispatched via `select_v41_model`, hybrid today — dense-layer attention runs on device kernels while compressed-layer attention, CSA2 scheduling, hyper-connection mixing and routing stay on the host, with every projection's matmul on the GPU; fused init failure degrades to the CPU forward rather than failing the load. `hidden_states` and DSpark are reachable on the fused path and parity-tested against CPU on the tiny synthetic fixture; attached engram tables are preserved, but engram FORWARD parity is unproven (no forward-capable engram fixture exists — the tiny sidecar's row count cannot satisfy the n-gram hash). Numeric parity is not claimed. |
| Qwen3.8-Flash-Next (`qwen4exp`) | NeoX (IM-RoPE sections) | Hyper-connection mix/combine, PLE n-gram embedding, sigmoid-gated DeltaNet, QSA indexer + dense attention, MoE. CPU and CUDA both work: `--gpu` selects the fused `qwen4exp_gpu.rs` engine first and degrades fused → per-op CUDA → CPU (no tier fails the load): the per-op tier is the CPU forward with each matmul dispatched to `CudaBackend` (on spark1 it reported "uploaded to CUDA (per-op path)", 96724 GPU hits, 0 CPU fallbacks), then plain CPU. Per-op is a correctness fallback, not a speedup. The fused engine runs the hyper-connection mix/combine kernels, all 36 sigmoid-gated DeltaNet blocks, the 12 dense-attention blocks (device-resident KV cache) and every MoE expert on the device, and chunks the prompt through those blocks (`prefill_tokens` runs one `run_hidden` per chunk — the device blocks still loop a chunk's tokens one at a time; only the HC kernels carry the `T` axis — so a prompt token never pays the LM head); QSA/indexer and PLE stay host-orchestrated. On the real Q4_K_M (spark1, 16 greedy tokens, in-process timing from `tests/qwen4exp_gpu.rs` that excludes load, means of three runs) fused decode is **0.732 s/tok vs CPU 0.907** (1.24×) and chunked prefill **3.02 s vs 4.64 s** (1.54×), so prefill+decode is **1.30× faster** than CPU (14.72 s vs 19.15 s) and the output is byte-identical (same 16-token stream / 111-byte stdout, sha256 `dde73857…`; logits ≤ 6.2e-6 relative). The end-to-end CLI wall is dominated by the 28 GB model load (20–31 s measured, varying run to run for both arms), not by generation. Device-owned dense layers skip their host K/V cache (frees the host half of the KV at full context). Per-op remains the tier-2 fallback: a correctness path, not a speedup. The per-op path keeps the full CPU model resident in RAM **and** uploads a device copy of every matmul weight (~48 GiB for the real Q4_K_M checkpoint on spark1), so the host RAM and the VRAM must both hold the model at once. `--gpu --streaming` is refused (no MLA, no streamed-expert GPU tier). Pipeline sharding works via `local_load = true` (protocol 5): a shard owns a contiguous layer range as `ShardLayers::Qwen4Exp` with per-sequence GDN/QSA/PLE state, the stage boundary is the widened hyper-connection residual (`hc * hidden_size` f32/token, sent as 2-D `[T, hc*n_embd]`), the coordinator holds the embedding (broadcast to the `hc` streams) and the `hc_head` mixer + LM head, and a two-shard run on the tiny fixture is byte-exact vs single-node. The real-hardware acceptance (2026-09-18) reproduced the single-node greedy output byte-for-byte on the real 28.4 GB Q4_K_M checkpoint sharded across spark1 (coordinator) + spark2 `0..24` + spark3 `24..48` over the `10.99.0.x` interconnect with `wire_dtype = "bf16"` and CPU shards (`examples/cluster-qwen4exp-pipeline.toml`; recorded in this file, `docs/MODEL_COMPATIBILITY.md` and `CHANGELOG.md`). `ForwardRequest.tokens` carries the current chunk's token ids so a shard's PLE n-gram hash has its input; the accumulated n-gram window is shard-side (the coordinator never re-sends it) and a shard admitted mid-sequence for a PLE layer has no history, so it refuses rather than hashing an empty window. The QSA indexer is not transported (selection does not cross layers). The streamed `LoadLayers` path and the generic dense builder still refuse qwen4exp — `local_load = true` is the only sharded mode, and a long prefill is chunked under `MAX_MESSAGE_BYTES`. CPU shards and per-op CUDA shards both work: passing `--gpu` to a shard (with the cluster TOML's `use_gpu = true`) makes it upload only its own layer range to a fresh `CudaBackend` and install that as the shard backend, so the existing range forward runs on the device with no new variant — a `Qwen4ExpGpu` variant is not needed because the range forward already threads the shard's `Backend`. Any init/upload failure warns and drops the shard to CPU rather than failing the load. The real-hardware GPU-shard acceptance (2026-09-18) reproduced the single-node greedy output byte-for-byte (sha256 `dde73857…`) on spark1 + spark2 `--gpu` + spark3 `--gpu` over `wire_dtype = "bf16"` (`examples/cluster-qwen4exp-pipeline-gpu.toml`); per-op GPU shards are **slower** than CPU shards (43–49 s vs 29 s wall for 16 tokens), as expected with no kernel fusion. Reference parity is against HuggingFace `transformers`' own `Qwen4ExpForCausalLM` (module `qwen4_exp`), the model's own reference implementation: `tests/fixtures/qwen4exp/hf_reference/` holds a tiny HF model, its GGUF mapping and `reference.json` (every-position and incremental logits, per-layer intermediates, greedy decode) generated by `make_hf_reference.py`/`make_hf_gguf.py`, and `hf_reference_oracle_matches_logits_and_intermediates` runs by default on CPU (per-op CUDA via `QWEN4EXP_HF_BACKEND=cuda`): every-position logits, each decoder layer's mixer output and widened residual, the final mixer output, the incremental decode, a differencing check and the greedy token stream all match HF (worst `|port-HF|` 1.8e-7 on CPU and 2.4e-7 on the per-op CUDA backend, under the test's 1e-4 ceiling). The tiny HF fixture and its parity test are the oracle; the previous engine-derived fixtures (`probe_*.logits`, `greedy.tokens`, `trace/*.trace.csv`, `discriminating/*`) were retired. The HF fixture exercises a PLE layer and a QSA compressed-attention layer, so those paths are reference-pinned too; the token embedding is gathered by token id (a position-indexed gather bug previously made prompts with `tokens[t] != t` run on a prefix token stream and produced the reported ~4.7e-4 residual). Real Q4_K_M (28.4 GB `qwen3.8-flash-coder-85gb-bf16.Q4_K_M.gguf`) loads and generates greedily on CPU (`-t 0`, 32 tokens in ~54 s wall); the real converter stores every grouped norm gamma 1D `[n_embd*hc]`, which `grouped_gamma` accepts alongside the 2D `[n_embd, hc]` form with config-derived validation. CPU and the fused engine are parity-tested on the real checkpoint (`tests/qwen4exp_gpu.rs`, opt-in `QWEN4EXP_REAL_MODEL`; the per-op tier is pinned separately on the tiny fixture at 1e-4, and the real checkpoint's quantized per-op store + `vec_mat_q*` kernels are exercised by a per-op arm in the same opt-in test): 16-token greedy streams byte-identical, logits ≤ 7e-6 relative. QSA/PLE are fixture-only-validated — the real checkpoint's `compress_ratios` are all 0 (dense attention, no indexer) and it carries no PLE tensors, so those paths run only through the tiny fixture on CPU and GPU. The real 28.4 GB Q4_K_M checkpoint is not HF-parity-tested — that needs a SafeTensors conversion, out of scope for this phase — so its coverage is self-consistency: CPU, fused and per-op greedy streams are byte-identical and their logits agree to ≤ 7e-6 relative (`tests/qwen4exp_gpu.rs`, opt-in `QWEN4EXP_REAL_MODEL`). |
| Qwen4-35B-A3B (`qwen4exp`) | NeoX (IM-RoPE sections) | First open Qwen4. Same `qwen4exp` arch with QSA (`compress_ratios` 4) and PLE active. Published GGUFs (`ggml-org/Qwen4-35B-A3B-GGUF`, 3 shards) fuse `hc_*_down_inject`/`attn_qkv_gate`/`ssm_beta_alpha` and tile the GDN value heads; `model/qwen4exp_upstream.rs` (`UpstreamLayoutSource`, wrapped in `load_qwen4exp_layers_in`) splits them and restores HF head order at load; pinned by `published_layout_matches_the_hf_reference` (tiny HF fixture rewritten into the published layout, HF-parity oracle). A K-quant `ssm_out` is dequantized to F32 for the reorder (Q4_K_M stores it Q8_0). PLE table is IQ4_NL (row-decoded). Q4_K_M on an RTX 4090: CPU and fused CUDA greedy byte-identical, logits ≤ 1.7e-6 rel; fused 0.39 s/tok vs CPU 0.74. Fused fits 24 GB (PLE stays host); per-op needs every device-resident weight in VRAM at once. Text only (no mmproj/MTP). |
| TinyLlama | Normal | GQA with 4 KV heads |
| Mistral | Normal | Requires instruction format `[INST]...[/INST]` |
| DeepSeek-Coder | Normal | Uses `scale_linear=4.0` for RoPE |
| LLaMA/LLaMA2/LLaMA3 | Normal | Standard architecture |

**Not supported** (different architecture):
- Phi-2/GPT-NeoX (combined QKV tensors)
- Gemma2 (extra norm layers, logit softcapping)

See `docs/MODEL_COMPATIBILITY.md` for full details.

## Feature Flags

```toml
[features]
default = ["cpu", "huggingface", "cli", "client", "onnx"]
cli = ["dep:clap", "dep:clap_mangen"]
client = ["dep:reqwest"]
cpu = []
cuda = ["dep:cudarc"]
vulkan = ["dep:ash", "dep:gpu-allocator"]
vulkan-shaders = []  # Build-time shader compilation (requires glslc)
metal = ["dep:metal", "dep:objc"]
dx12 = ["dep:windows"]
server = ["dep:axum", "dep:tokio", "dep:tower-http", "dep:futures"]
rag = ["dep:tokio-postgres", "dep:pgvector", "dep:deadpool-postgres", "dep:tokio", "dep:url", "dep:glob"]
huggingface = ["dep:reqwest", "dep:indicatif", "dep:directories"]
onnx = ["dep:prost"]
distributed = ["dep:tonic", "dep:tonic-prost", "dep:tokio", "dep:prost", "dep:futures", "dep:mdns-sd", "dep:socket2", "dep:hmac", "dep:subtle"]  # mDNS discovery + secret auth
cluster = ["distributed", "server"]  # gateway/worker router
```

All platform-specific backends (`metal`, `dx12`) must be gated with `#[cfg(feature = "...")]`.

## Code Style

- Follow standard Rust conventions (`cargo fmt`, `cargo clippy`)
- Use `thiserror` for error types
- Use `tracing` for logging, not `println!` or `eprintln!`
- Prefer `Result<T>` over panics
- Document public APIs with doc comments
- Use `#[repr(C)]` for types that must match the GGUF on-disk memory layout
- Gate platform-specific code with `#[cfg(feature = "...")]` or `#[cfg(target_os = "...")]`

## Performance Guidelines

- Hot paths must avoid allocations - use scratch buffers
- Quantized operations work on blocks, not individual values
- SIMD code uses runtime feature detection (AVX2/AVX-512/NEON)
- Memory-map GGUF files, don't load entirely into RAM
- KV cache is pre-allocated, not grown dynamically
- RAG uses connection pooling via `deadpool-postgres` and pipelined batch inserts

## Testing

- Unit tests for quantization roundtrips
- Integration tests load real GGUF files (small test models)
- RAG integration tests require a PostgreSQL instance with pgvector (see `tests/rag_integration_test.rs`)
- Benchmark critical paths with `criterion` (v0.5+)
- Run all tests: `cargo test --release`
- Run RAG tests: `cargo test --release --features rag --test rag_integration_test` (requires PostgreSQL)
- Test with a model: `cargo run --release -- run <model.gguf> -p "test" -n 10`

### RAG Integration Test Setup

```bash
# Start PostgreSQL with pgvector
docker run -d --name pgvector-test -p 5434:5432 \
  -e POSTGRES_PASSWORD=testpass \
  -e POSTGRES_DB=llama_rag_test \
  pgvector/pgvector:pg16

# Enable extension
PGPASSWORD=testpass psql -h localhost -p 5434 -U postgres -d llama_rag_test \
  -c "CREATE EXTENSION IF NOT EXISTS vector;"

# Run tests
TEST_DATABASE_URL="postgresql://postgres:testpass@localhost:5434/llama_rag_test" \
  cargo test --release --features rag --test rag_integration_test
```

## Common Tasks

### Adding a new model architecture

1. Add variant to `Architecture` enum in `model/architecture.rs`
2. Update `is_llama_like()` if architecture uses LLaMA tensor naming
3. Set correct `RopeType` in `model/loader.rs` (Normal vs NeoX)
4. Handle any architecture-specific config (biases, GQA, etc.)
5. Test with `cargo run --release -- info <model.gguf>` then inference

**A new model support branch is never complete with CPU inference alone.** Both CPU and GPU (CUDA) inference must work before the branch is considered done. CPU-only model support is a work-in-progress, not a deliverable.

### RoPE Configuration

Two RoPE styles are supported:

- **Normal** (type 0): Consecutive pairs `(x[2i], x[2i+1])` - LLaMA, Mistral, TinyLlama
- **NeoX** (type 2): Split pairs `(x[i], x[i+d/2])` - Qwen2

Set in `model/loader.rs` based on architecture. Also handle:
- `freq_base`: Varies by model (10000, 100000, 1000000)
- `freq_scale`: Linear scaling factor (positions divided by this)

### Adding a new quantization format

1. Add variant to `DType` enum in `tensor/dtype.rs`
2. Define block struct in `tensor/quant/blocks.rs` with `#[repr(C)]`
3. Implement `dequantize_*` function in `tensor/quant/dequant.rs`
4. Add to match statements in `tensor/quant/mod.rs`
5. Add SIMD-optimized version in `backend/cpu/simd.rs`
6. Add roundtrip tests

### Adding a new backend

1. Create `backend/<name>/` directory
2. Implement `Backend` trait from `backend/mod.rs`
3. Add feature flag in `Cargo.toml`
4. Gate all backend code with `#[cfg(feature = "...")]`
5. Add GPU-accelerated ops: element-wise, activations, normalization, RoPE, softmax
6. Register in `backend/mod.rs` module list and `default_backend()` selection

### Working with the RAG module

**Adding a new search strategy:**
1. Add variant to `SearchType` enum in `rag/config.rs`
2. Implement search logic in `RagStore` in `rag/store.rs`
3. Wire into `KnowledgeBase::retrieve()` in `rag/knowledge_base.rs`
4. Add integration tests in `tests/rag_integration_test.rs`

**Adding a new metadata filter type:**
1. Add variant to `MetadataFilter` enum in `rag/store.rs`
2. Implement `to_sql_inner()` for the new variant - generates parameterized SQL
3. Ensure correct parameter numbering: use `param_offset + params.len()` for the new parameter index
4. Add tests for the filter in isolation and combined with AND/OR/NOT

**Important RAG implementation notes:**
- pgvector distance operators return `DOUBLE PRECISION` (f64) - cast to `f32` when storing as `Document.score`
- `min_similarity` must be cast to `f64` before binding as a SQL parameter to match operator return types
- `MetadataFilter::to_sql_inner` compound variants (AND/OR/NOT) pass `param_offset` unchanged to children - children compute their own index via `param_offset + params.len()`
- Cosine similarity ranges from -1.0 to 1.0 (not 0.0 to 1.0)

### Adding ONNX model support

1. ONNX files are parsed in `onnx/reader.rs` using protobuf (via `prost`)
2. Model config loaded from companion `config.json` in `onnx/config.rs`
3. Tensor name resolution maps ONNX graph names to the crate's GGUF tensor names in `onnx/loader.rs`
4. F16/BF16 weights are auto-converted to F32 during loading

## Debugging Models

When a model produces incorrect output:

1. Check architecture: `cargo run --release -- info <model.gguf>`
2. Verify the RoPE type against the model card and the GGUF metadata
3. Compare hidden states layer-by-layer using `examples/validate_inference.rs` as a starting point
4. Check tensor shapes match expected dimensions
5. Verify dequantization produces reasonable values

## Reference Materials

- GGUF format specification (`gguf.md`)
- pgvector: https://github.com/pgvector/pgvector
- Model compatibility: `docs/MODEL_COMPATIBILITY.md`
- RAG design: `docs/plans/2026-02-13-pgvector-rag-design.md`
- Changelog: `CHANGELOG.md`

## Do Not

- Break GGUF format compatibility
- Complete a new model support branch with CPU inference only - both CPU and GPU (CUDA) inference must work
- Add external tokenizer dependencies (load from GGUF only)
- Use unsafe without clear justification and safety comments
- Commit large model files (*.gguf, *.bin) to the repo
- Skip clippy warnings without `#[allow(...)]` with explanation
- Use `println!`/`eprintln!` for debug output in library code
- Use `f32` for SQL parameters compared against pgvector distance operator results (use `f64`)
- Hardcode database connection strings - always use `RagConfig`
