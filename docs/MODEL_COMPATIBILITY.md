# Model Compatibility

This document tracks GGUF models that have been tested with llama-rs.

## Supported Architectures

llama-rs currently supports models that use LLaMA-style tensor naming conventions:

| Architecture | Status | Notes |
|--------------|--------|-------|
| LLaMA | ✅ Supported | Original LLaMA, LLaMA 2, LLaMA 3 |
| Mistral | ✅ Verified | Mistral 7B and derivatives |
| Qwen/Qwen2 | ✅ Verified | Includes attention biases, uses NeoX-style RoPE |
| Qwen3Next / Qwen3-Coder-Next | ✅ CPU + CUDA (GGUF and SafeTensors) | Hybrid Gated DeltaNet + gated full attention (partial RoPE on the leading 64 of 256 head dims), MoE with a gated shared expert. SafeTensors loads directly (`model_type: qwen3_next`): hub per-expert and transformers-5 fused expert layouts, both streamable with `--streaming`. HF parity pinned on a tiny `Qwen3NextForCausalLM` (`tests/qwen3next_safetensors.rs`; worst 1.2e-5 CPU, 1.1e-5 fused CUDA) |
| TinyLlama | ✅ Verified | LLaMA architecture with GQA |
| CodeLlama | ✅ Supported | Code-focused LLaMA variant |
| Yi | ✅ Supported | LLaMA-like architecture |
| DeepSeek | ✅ Verified | Uses linear RoPE scaling (scale_linear=4) |
| DeepSeek V2 | ✅ Verified | MLA attention + MoE (softmax/greedy routing), YaRN RoPE. SafeTensors only, CPU. Verified with deepseek-v2-lite |
| DeepSeek V3 / R1 | ✅ Verified | MLA + aux-loss-free MoE (sigmoid scoring, noaux_tc, e_score_correction_bias). SafeTensors only, CPU. Verified with Moonlight-16B-A3B (DeepseekV3ForCausalLM) |
| DeepSeek V4-Flash | ✅ CPU (`deepseek4` GGUF) | Hybrid compressed attention (dense/CSA-indexer/HCA per-layer schedule), hyper-connection residuals, sqrtsoftplus + hash MoE routing, clamped SwiGLU, MXFP4 routed experts. CPU + fused CUDA engine (`v4_gpu.rs`, keeping all model/cache/intermediate tensors in VRAM, overlaps the new `v4_*` kernels) with per-op CUDA as a fallback; both GPU paths degrade to CPU rather than failing the load (CPU + per-op remains byte-identical). No distributed sharding, no MTP/draft path. The fused GPU run is parity-tested, not bit-identical, vs CPU (different softmax reductions). Unknown `expert_gating_func` ids are a load error, not a silent fallback. Validated on the real `unsloth/DeepSeek-V4-Flash-0731-GGUF` UD-Q4_K_XL (spark, GB10, `--streaming`, ctx 2048): factual completion ("The capital of France is" → " Paris"), a coherent 150-token essay crossing the HCA pool boundary (pos 128+) with CSA pools throughout, byte-identical re-runs across fresh processes on the per-op path, 80GB served from the streaming expert store without a miss-driven failure, and coherent continuation on the fused path ("Paris. The capital of Spain is Madrid."); torch-pinned unit tests against the reference `inference/model.py` (`deepseek-ai/DeepSeek-V4-Flash-0731`: 6-step dense decode at 5e-4, 130-token compressor prefill plus decode to pos 255 at 1e-3, YaRN dense/compress tables at 1e-6, step≡prefill equivalence); per-layer hidden-state parity against `inference/model.py` still open (acceptance when it lands: same checkpoint, ≥128-token prompt, per-layer max-abs-diff ≤ 1e-3 vs the torch forward + argmax-identical tokens; blocked on the reference's CUDA-only `kernel` extension — CPU torch cannot execute `sparse_attn`/`hc_split_sinkhorn`, and torch is absent from the test hosts) |
| DeepSeek V4.1-Flash | ✅ CPU (`deepseek4`/`deepseek41` GGUF) | V4 forward variant with expert-parallel distributed inference (`local_experts` plus one `[[expert_workers]]` per remote expert range; `--streaming` is refused with expert-parallel) and a DSpark draft path (greedy, drafts token-identically to plain greedy). The 4-bit MXFP4 GGUF is the recommended/validated file — the mixed-Q2 pack's 2-bit experts degraded factual completions into CJK-flavoured tokens, while MXFP4 produced "The capital of France is Paris. The capital of Spain is Madrid.". The official `deepseek41` GGUF keys are accepted (metadata alias onto `deepseek4.*`, `.weight` name resolution, `exp_probs_b.bias`/`indexer_compressor_*` renames). Numeric parity is not claimed. Fused CUDA path (`v41_gpu.rs`): dispatched via `select_v41_model`, hybrid today — dense-layer attention runs on device kernels while compressed-layer attention, CSA2 scheduling, hyper-connection mixing and routing stay on the host, with every projection's matmul on the GPU; fused init failure degrades to the CPU forward rather than failing the load. `hidden_states` and DSpark are reachable on the fused path and parity-tested against CPU on the tiny synthetic fixture; attached engram tables are preserved, but engram FORWARD parity is unproven (no forward-capable engram fixture exists — the tiny sidecar's row count cannot satisfy the n-gram hash). Numeric parity is not claimed. |
| Qwen3.8-Flash-Next (`qwen4exp`) | ✅ CPU + CUDA (`qwen4exp` GGUF) | Hyper-connection residuals, PLE n-gram embedding, sigmoid-gated DeltaNet, QSA indexer + dense attention, MoE. `--gpu` selects the fused `qwen4exp_gpu.rs` engine first (degrade fused → per-op → CPU; no tier fails the load). The fused engine runs the hyper-connection mix/combine kernels, all 36 sigmoid-gated DeltaNet blocks, the 12 dense-attention blocks (device-resident KV cache, leading-section NeoX RoPE, per-head QK norm, sigmoid gate) and every MoE expert on the device; QSA/indexer and PLE stay host-orchestrated. Measured on spark1 (GB10, in-process, load excluded, means of three runs): fused decode 0.732 s/tok vs CPU 0.907 (1.24×), chunked prefill 3.02 s vs 4.64 s (1.54×), so prefill+decode is 1.30× faster than CPU (14.72 s vs 19.15 s) with a byte-identical 16-token output (logits ≤ 6.2e-6 relative). Tier 2 is the per-op CUDA path (the CPU forward with every matmul dispatched to `CudaBackend`), a correctness fallback that is slower than CPU: it keeps the full CPU model in RAM **and** uploads a device copy of every matmul weight (~48 GiB on spark1 for the real checkpoint), so host RAM and VRAM must both hold the model at once. The fused engine has no speed advantage over CPU at the full 262144-token context, where the device KV alone is ~12 GiB. `--gpu --streaming` is refused (no MLA, no streamed-expert GPU tier). QSA/PLE are fixture-only-validated — the real checkpoint's `compress_ratios` are all 0 (dense attention, no indexer) and it carries no PLE tensors. Real Q4_K_M (28.4 GB) loads and generates greedily on CPU and on the fused engine; CPU vs fused greedy streams are byte-identical (16 tokens) and logits agree to ≤ 7e-6 relative (`tests/qwen4exp_gpu.rs`, opt-in `QWEN4EXP_REAL_MODEL`; the per-op tier keeps a tighter 1e-4 fixture gate built explicitly against `CudaBackend`, and the real checkpoint's quantized per-op store + `vec_mat_q*` kernels are exercised by a per-op arm in the same test). Reference parity is against HuggingFace `transformers`' own `Qwen4ExpForCausalLM` (module `qwen4_exp`), the model's own reference implementation: `tests/fixtures/qwen4exp/hf_reference/` holds a tiny HF model and `reference.json` (every-position and incremental logits, per-layer intermediates, greedy decode), and the default `hf_reference_oracle_matches_logits_and_intermediates` test matches HF on every-position logits, each decoder layer's mixer output and widened residual, the final mixer output, the incremental decode, a differencing check and the greedy token stream (worst `|port-HF|` 1.8e-7 on CPU and 2.4e-7 on the per-op CUDA backend, under the test's 1e-4 ceiling). Those tiny HF fixtures and the parity test are the oracle; the previous engine-derived fixtures were retired. The real 28.4 GB Q4_K_M checkpoint has no HF parity test (it needs a SafeTensors conversion), so its coverage is CPU vs fused vs per-op self-consistency. Distributed pipeline-parallel support (protocol 5): the coordinator plus two shard stages each own a contiguous layer range (`ShardLayers::Qwen4Exp`) loaded by `local_load` from their own copy of the checkpoint, the stage boundary is the widened hyper-connection residual (`hc * hidden_size` per token) and the chunk's token ids travel with it for the PLE n-gram hash, and the coordinator holds only the embedding, the `hc_head` mixer and the LM head. A two-shard run on the committed tiny fixture is byte-exact vs single-node, and the real 28.4 GB Q4_K_M checkpoint sharded across three aarch64 GB10 hosts (spark1 coordinator + spark2 `0..24` + spark3 `24..48`, `wire_dtype = "bf16"`) produced a 3-node greedy token stream byte-identical to single-node (16 tokens, identical sha256). CPU and per-op CUDA shards both work — a shard given `--gpu` uploads only its own range to a fresh `CudaBackend` with no `Qwen4ExpGpu` variant, since the range forward already threads the shard backend — and the GPU-shard run is byte-identical too, but per-op GPU shards are slower than CPU shards (43–49 s vs 29 s wall for 16 tokens; no kernel fusion). Caveats: the QSA indexer is not transported (selection does not cross layers), and the real checkpoint exercises neither PLE (no tensors) nor QSA (all `compress_ratios` are 0), so those paths are fixture-only-validated; each PLE chunk's token ids travel with the widened residual so a shard's n-gram hash has its input, the accumulated n-gram window stays shard-side (the coordinator never re-sends it), and a shard admitted mid-sequence for a PLE layer has no history and refuses rather than hashing an empty window. |
| Qwen4-35B-A3B (`qwen4exp`) | ✅ CPU + CUDA (published `qwen4exp` GGUF) | The first open Qwen4 (`Qwen4MoeForConditionalGeneration`, text path): the same `qwen4exp` architecture with QSA active on every full-attention layer (`compress_ratios` 4) and a PLE layer, both previously fixture-only. The published GGUFs (`ggml-org/Qwen4-35B-A3B-GGUF`, split into three shards: pass the `-00001-of-00003` file) fuse `hc_*_down_inject`, `attn_qkv_gate` and `ssm_beta_alpha` and tile the GDN value heads over the key heads; `model/qwen4exp_upstream.rs` splits them and restores the HF head order at load. The layout was read off the files against the HF SafeTensors and is pinned by `published_layout_matches_the_hf_reference` (the tiny HF fixture rewritten into this layout passes the HF-parity oracle). A K-quant `ssm_out` is dequantized to F32 for the head reorder (exact, larger); the Q4_K_M stores it Q8_0, which reorders in place. The PLE table ships IQ4_NL and is decoded block by block from the mapping. Validated on the Q4_K_M (32.9 GB) on an RTX 4090 host (62 GB RAM): CPU and fused CUDA greedy streams byte-identical, logits ≤ 1.7e-6 relative (`tests/qwen4exp_gpu.rs`, `QWEN4EXP_REAL_MODEL`); fused decode 0.39 s/tok vs CPU 0.74 (1.9×). The fused engine fits 24 GB because the 11.5 GB PLE table stays host-side; the per-op tier needs every device-resident weight in VRAM at once and the real-checkpoint test skips it when they do not fit. Vision/MTP weights (mmproj/mtp GGUFs) are not used. Not HF-logit-parity-tested on the real weights (that needs `transformers` 5.26 and the 114 GB BF16 checkpoint). |
| Qwen3.5 (`qwen3_5_text`) | ✅ Verified (SafeTensors) | `Qwen3_5ForCausalLM` text checkpoints: gated DeltaNet (`linear_attention`) and gated full-attention layers (3:1), partial RoPE over the *first* `partial_rotary_factor` of each head (read from `rope_parameters` when the top-level key is null), untied LM head. Text-only positions use plain RoPE (the interleaved mrope sections collapse). A PEFT LoRA `adapter/` next to the weights can be merged at load (`W += (alpha/r)·B@A`, rounded once; DoRA, rsLoRA, `fan_in_fan_out` adapters and adapter biases are refused). CPU through the generic builder; CUDA through the streaming hidden-only bf16 engine (layers merged and uploaded one at a time, 16-token chunked prefill, no LM head) — that engine returns final hidden states, so CUDA here serves `hidden_states`/classification, not text generation. Parity: HF `transformers` + `peft` on the tiny fixture `tests/fixtures/qwen35/hf_reference/`, CPU and CUDA. |
| JEV-9B (`autotrust/JEV-9B`) | ✅ Verified (CUDA) | Qwen3.5 base + PEFT adapter + 24-slot decision head, served by `llama-rs-server --jev` (see the README section "Local Jev"). An independent community distillation, **not** TypeSafe's Jev. Measured on an RTX 5090 Laptop (24 GB VRAM, 15 GB RAM): ~13.2 GB VRAM, ~3.6 GiB peak host RSS (~2.2 GiB serving), warm latency ~2.2 s at ~250 tokens and ~9 s at 1,024 tokens; card golden example `noul` = 0.9909 (card: 0.991). The CPU path needs ~18 GB of free RAM for the bf16 weights (the server checks available RAM before a CPU load and fails fast, suggesting `--gpu`), so its golden test (`tests/jev_runtime.rs`, `real_model_golden_noul_cpu`) is ignored by default and was not run on this machine; the CUDA golden, choice and latency checks are opt-in via `JEV_9B_DIR` in `tests/qwen35_gpu.rs`. |
| Kimi K2.5 / Kimi-VL | ✅ Verified | DeepSeek-V3 text backbone under a wrapper config (`text_config` descent, `language_model.` tensor prefix); TikToken tokenizer; text-only inference (vision tower ignored). Verified end-to-end with Kimi-VL-A3B-Instruct; full K2.5 (1T params) is config-parse-validated only |
| GLM-5.2 | ✅ Verified | DeepSeek-V3-shaped MLA + MoE with DSA (DeepSeek Sparse Attention) sparse selection over cached positions. DSA runs on both CPU and fused CUDA. GGUF and SafeTensors. Top-k selection runs on the host (shared selection code) for both backends; GPU vs CPU numeric output is close but not bit-identical. MTP not available on GPU path. Use `--dsa off` to force dense attention |
| InternLM | 🔄 Untested | Uses LLaMA tensor names |
| Baichuan | 🔄 Untested | Uses LLaMA tensor names |
| Gemma2 | ❌ Not Supported | Different architecture with extra norm layers, logit softcapping |
| Phi-2 | ❌ Not Supported | Uses combined QKV tensors |
| GPT-NeoX | ❌ Not Supported | Uses combined QKV tensors |
| GPT-2 | ❌ Not Supported | Different architecture |
| BLOOM | ❌ Not Supported | Different architecture |
| Falcon | ❌ Not Supported | Different attention structure |
| MPT | ❌ Not Supported | Different architecture |

## Tested Models

### Successfully Tested Models

| Model | HuggingFace Repo | Size | Quantization | Load | Inference |
|-------|------------------|------|--------------|------|-----------|
| Qwen2.5-0.5B-Instruct | `Qwen/Qwen2.5-0.5B-Instruct-GGUF` | 469 MB | Q4_K_M | ✅ | ✅ |
| Qwen2.5-1.5B-Instruct | `Qwen/Qwen2.5-1.5B-Instruct-GGUF` | 1.04 GB | Q4_K_M | ✅ | ✅ |
| TinyLlama-1.1B-Chat | `TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF` | 638 MB | Q4_K_M | ✅ | ✅ |
| DeepSeek-Coder-1.3B | `TheBloke/deepseek-coder-1.3b-instruct-GGUF` | 833 MB | Q4_K_M | ✅ | ✅ |
| Mistral-7B-Instruct | `TheBloke/Mistral-7B-Instruct-v0.2-GGUF` | 4.07 GB | Q4_K_M | ✅ | ✅ |

**Legend:**
- ✅ = Working correctly with correct output
- ⚠️ = Loads and runs but output quality varies (may be model-specific or quantization-dependent)
- ❌ = Not working

### Models That Fail to Load

| Model | HuggingFace Repo | Architecture | Error |
|-------|------------------|--------------|-------|
| Pythia-70M | `afrideva/pythia-70m-deduped-alpaca-cleaned-GGUF` | gptneox | Missing tensor: `blk.0.attn_q.weight` (uses combined QKV) |
| Phi-2 | `TheBloke/phi-2-GGUF` | phi2 | Missing tensor: `blk.0.attn_q.weight` (uses combined QKV) |
| Gemma-2-2B | `QuantFactory/gemma-2-2b-it-GGUF` | gemma2 | Shape mismatch (different architecture with extra norm layers) |

## Quantization Format Support

| Format | Status | Notes |
|--------|--------|-------|
| F32 | ✅ | Full precision |
| F16 | ✅ | Half precision |
| Q8_0 | ✅ | 8-bit quantization |
| Q8_1 | ✅ | 8-bit with improved accuracy |
| Q6_K | ✅ | 6-bit K-quant |
| Q5_0 | ✅ | 5-bit quantization |
| Q5_1 | ✅ | 5-bit with improved accuracy |
| Q5_K | ✅ | 5-bit K-quant |
| Q4_0 | ✅ | 4-bit quantization |
| Q4_1 | ✅ | 4-bit with improved accuracy |
| Q4_K | ✅ | 4-bit K-quant |
| Q3_K | ✅ | 3-bit K-quant |
| Q2_K | ✅ | 2-bit K-quant |

## Downloading Models

Use the built-in download command to fetch models from HuggingFace:

```bash
# List available files in a repository
llama-rs download Qwen/Qwen2.5-0.5B-Instruct-GGUF

# Download a specific file
llama-rs download Qwen/Qwen2.5-0.5B-Instruct-GGUF --file qwen2.5-0.5b-instruct-q4_k_m.gguf

# Search for models
llama-rs models search "llama gguf"

# List cached models
llama-rs models list
```

## Model Features

### Weight Tying

Models that share embedding weights with output projection (weight tying) are automatically detected. If `output.weight` tensor is missing, the token embedding weights are used for the output projection.

**Models using weight tying:**
- SmolLM series
- Some smaller models

### Attention Biases

Some model architectures include biases in attention projections:

**Models with attention biases:**
- Qwen/Qwen2 series (Q, K, V biases)

### Grouped Query Attention (GQA)

Models with fewer KV heads than query heads are supported:

| Model | Query Heads | KV Heads | GQA Ratio |
|-------|-------------|----------|-----------|
| TinyLlama-1.1B | 32 | 4 | 8:1 |
| Mistral-7B | 32 | 8 | 4:1 |
| Qwen2.5-0.5B | 14 | 2 | 7:1 |
| Qwen2.5-1.5B | 12 | 2 | 6:1 |
| DeepSeek-Coder-1.3B | 16 | 16 | 1:1 (MHA) |

## Known Issues

1. **GPT-NeoX/Phi Architecture**: Models using combined QKV projections (`attn_qkv.weight`) are not supported. This affects:
   - Pythia series
   - GPT-NeoX series
   - Phi-2
   - Some StableLM models

2. **Gemma2 Architecture**: Gemma2 models use additional features not yet implemented:
   - Extra normalization layers (`post_attention_norm`, `post_ffw_norm`)
   - Logit softcapping (attention and final logits)
   - Sliding window attention on alternating layers
   - Different head dimensions for K/V

3. **Instruction-Tuned Models**: Models like Mistral-7B-Instruct require proper prompt formatting (e.g., `[INST] ... [/INST]`) to produce high-quality output. Raw prompts like "1+1=" may not work well.

## Adding New Models

To test a new model:

1. Download using `llama-rs download <repo>`
2. Check model info with `llama-rs info <path>`
3. Verify architecture is LLaMA-compatible
4. Test inference with `llama-rs run <path> --prompt "test"`

Report compatibility results by opening an issue on GitHub.

## Verified Inference Results

### Qwen2.5-0.5B-Instruct (Q4_K_M)

```bash
$ llama-rs run qwen2.5-0.5b-instruct-q4_k_m.gguf -p "1+1=" -n 3 --temperature 0
1+1=2, 

$ llama-rs run qwen2.5-0.5b-instruct-q4_k_m.gguf -p "2+2=" -n 3 --temperature 0
2+2=4, 

$ llama-rs run qwen2.5-0.5b-instruct-q4_k_m.gguf -p "The capital of France is" -n 10 --temperature 0
The capital of France is____. A. Paris
```

### Qwen2.5-1.5B-Instruct (Q4_K_M)

```bash
$ llama-rs run qwen2.5-1.5b-instruct-q4_k_m.gguf -p "1+1=" -n 5 --temperature 0
1+1=2 is a basic principle

$ llama-rs run qwen2.5-1.5b-instruct-q4_k_m.gguf -p "The capital of Germany is" -n 10 --temperature 0
The capital of Germany is______. A. Berlin
```

Both Qwen models correctly predict arithmetic results and generate coherent text.

### TinyLlama-1.1B-Chat (Q4_K_M)

```bash
$ llama-rs run tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf -p "1+1=" -n 8 --temperature 0
1+1=2.
The first number is the
```

### DeepSeek-Coder-1.3B (Q4_K_M)

```bash
$ llama-rs run deepseek-coder-1.3b-instruct.Q4_K_M.gguf -p "def fibonacci(n):" -n 30 --temperature 0
def fibonacci(n):
    if n <= 1 : 
   return (0, []) # base case for the recursion
```

### Mistral-7B-Instruct (Q4_K_M)

```bash
$ llama-rs run mistral-7b-instruct-v0.2.Q4_K_M.gguf -p "[INST] What is 1+1? [/INST]" -n 20 --temperature 0
[INST] What is 1+1? [/INST] The answer to the expression "1 + 1" is 2. In mathematics, this
```

Note: Mistral and other instruction-tuned models work best with proper prompt formatting.

## Test Environment

Original compatibility run; later model additions (e.g. `qwen4exp`, 2026-09) were validated separately and the crate has since moved to 0.22.0.

- **llama-rs version**: 0.1.0
- **Test date**: February 2026
- **Platform**: Linux x86_64
