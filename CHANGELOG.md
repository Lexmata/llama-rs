# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **Local Jev-compatible endpoint.** `llama-rs-server --jev [REPO_OR_DIR]` (default `autotrust/JEV-9B`) serves `POST /v1/systemone` and `GET /health` instead of the chat API. It answers `noul`, `choice` and `score` questions from one prefill pass per question: the last token's final-norm hidden state goes through the checkpoint's 24-slot decision head (`head.safetensors`), the slots for the question kind are divided by the fitted per-kind temperature from `calibration.json`, and a softmax gives the probabilities. Prompts use the model card's `bare-v1` template (no chat template, no BOS); prompts over 1,024 tokens are truncated in the state only (first 60 % / last 40 %). Answers come back both nested under `answers` (the published SystemOne shape) and copied to the top level under each question name; the names `id`, `object`, `created`, `model`, `answers` and `usage` are reserved and rejected with a 400. Score questions with a level count other than 6 rescale the model's 0–5 distribution linearly onto the caller's levels (an approximation). Any API key is accepted. `--gpu` and `--ctx-len` apply. JEV-9B is an independent community distillation, not TypeSafe's Jev. Library API: `llama_rs::jev` (`JevRuntime::load`, `protocol`, `prompt`, `head`, `answer`).
- **Jev endpoint hardening.** `/v1/systemone` runs one request at a time behind a bounded queue: up to `--max-queue-depth` requests (else the new `[server].jev_max_queue_depth` config key, else 8; `0` means no waiting, and the chat key `max_queue_depth` does not apply; library callers set the new `ServerConfig::jev_max_queue_depth`, with the same default of 8) wait, and any further request gets an immediate `503` with an `overloaded_error` envelope. Waiting requests run in arrival order. A request whose client disconnects leaves the queue at once if it is still waiting, and otherwise stops before its next question instead of running to the end. Request bodies over 2 MiB get a `413` in the same JSON error envelope. `GET /health` no longer waits for a running request, and answers `503 {"status":"error"}` if a panic poisoned the runtime (the next successful request clears it). A cached checkpoint starts offline: when the cache directory already holds every required file, no Hugging Face request is made. On first download every file — including `adapter/`, `head.safetensors`, `calibration.json` and `judge_config.json` — is checked against the repository listing's size and LFS sha256. Without `--gpu`, the server compares the CPU backbone's estimated RAM footprint (weights plus the one inference context it allocates at load and reuses per question: KV for the full-attention layers only, plus DeltaNet state) with the host's available RAM (Linux `MemAvailable`) before loading and fails fast, suggesting `--gpu`, when it does not fit. Startup milestones (loading/downloading, loaded in N s, listening on ...) are printed to stderr at the default log level. Library API additions: `JevRuntime::from_components`, `JevRuntime::decide_with_cancel`, `SystemOneResponse::to_json_bytes`, `HfClient::list_files_at`, `HfClient::with_endpoint`, and `llama_rs::server::jev::{load_jev_state, serve_jev, jev_load_options}`.
- **Qwen3.5 SafeTensors** (`model_type` `qwen3_5_text`, `Qwen3_5ForCausalLM`): hybrid gated DeltaNet + gated full attention with partial RoPE that rotates the *first* `partial_rotary_factor` of each head (read from `rope_parameters` when the top-level key is null). Parity-tested against HuggingFace `transformers` on a tiny committed fixture (`tests/fixtures/qwen35/hf_reference/`).
- **PEFT LoRA merge at load** (`model::lora_merge`: `PeftLora`, `LoraMergedSource`): a PEFT `adapter/` (`adapter_config.json` + `adapter_model.safetensors`) is merged into the base weights as they load, `W += (alpha / r) · B @ A`, rounded once to the base dtype. rsLoRA, DoRA, `fan_in_fan_out` (Conv1D-layout) and bias adapters are refused. Rows merge in parallel. Matches `transformers` + `peft` on the fixture.
- **CUDA bf16-resident weights** with `matvec_bf16` / batched `matvec_bf16_rows` kernels, and a **streaming, hidden-only CUDA engine** (`GpuOnlyInference::from_source` with `GpuOnlyOptions { keep_bf16, hidden_only }`): layers are merged and uploaded one at a time so the host never holds the whole model, no LM head is uploaded, and prompts are prefilled in 16-token chunks (batched bf16 matvec, `flash_attention_rows` for causal attention over a chunk, and a block-parallel `deltanet_recurrent`).

### Changed

- **`SpeculativeDecoder` refuses models it cannot roll back.** `generate` and `generate_self_speculative` roll drafts back by moving the context position, which only undoes a forward for a model whose generic host KV cache is its only per-sequence state. They now return an error for any model that does not report the new `Model::supports_speculative_rollback()` (default `false`; `true` for a `LlamaModel` without recurrent layers). That excludes recurrent hybrids, MLA/V4 models, GPU-engine wrappers and sharded models, which previously produced silently wrong output. Both functions also require the contexts to hold the prompt minus its last token, stop at the first committed EOS (previously generation ran on past it), and `generate` keeps the draft model's context in step with the committed tokens. Verification now commits exactly the token the target sampler picks at each position (keeping a draft only when it matches), so the output is what plain decoding with that sampler (greedy, top-k, top-p, penalties) would produce; previously drafts were accepted against raw softmax probabilities, which could commit tokens the target sampler would never choose.
- **TurboQuant KV applies only on the generic KV path.** The engine now always builds the model's own context and attaches a TurboQuant cache (`InferenceContext::with_turboquant`) only where that context uses the plain generic KV cache. Recurrent hybrids (Qwen3Next, Qwen3.5), MLA/V4 models, GPU engines and shard clusters keep their own caches and log a one-time warning instead of losing their model-specific state. DeepSeek, V4 and V4.1 contexts, and every GPU-engine wrapper, no longer allocate an unused host f32 KV cache.
- **KV-sharing maps are validated at load.** `kv_source_layer` must map every layer to one that owns its slot, with the same KV heads, head size, attention type and RoPE; a malformed map is a config error instead of a mid-inference failure.
- **CPU contexts for hybrid recurrent models no longer allocate KV for recurrent layers.** DeltaNet, Mamba and Mamba2 layers keep their state in the recurrent state and never read the KV cache, so they now get a zero-length placeholder instead of a `[kv_heads, max_seq_len, dim]` K/V pair. For Qwen3Next and Qwen3.5 (3 of every 4 layers recurrent) this cuts the CPU KV cache by about three quarters.
- **Jev request validation and output order.** Duplicate keys are rejected with a 400 `invalid_request_error` instead of silently keeping the last one: a repeated question name (`param` `questions.<name>`), a repeated choice option (`questions.<name>.criteria`), a repeated field inside a question, or a repeated top-level key. The response body keeps the caller's order: `answers` (and the top-level copies) in question order and each `probabilities` map in option order (previously keys were sorted). Line breaks in a question's `instructions` and in `noul` `criteria.true` / `criteria.false` are folded to spaces so the prompt's `[question]` line stays one line. Prompts over 1,024 tokens now tokenize the state boundary exactly as the untruncated prompt does (the space before the state and the newline after it travel with the state), so a truncated prompt no longer carries a stray split token at either edge. `--jev` now conflicts with a positional `MODEL`, and chat-only flags that Jev mode ignores (`--max-concurrent`, the streaming and DSA flags, RAG and cluster flags) print a startup warning. Jev mode honours `[generation].max_context_len` from the config file when `--ctx-len` is not given (as the chat path does), and the context check uses the effective length — the smaller of the requested length and the model's own maximum.
- **`llama-rs download` / `HfClient::download_safetensors_bundle` fetches only root-level files.** Only the root `.safetensors` shards, the sharding index and the root `config.json` / tokenizer files are downloaded; files in sub-directories (for example a PEFT `adapter/` or `original/` duplicates) are no longer pulled in by the bundle. Fetch those explicitly with `download_file`.
- **CUDA partial RoPE now rotates the same side as the CPU path for every model.** The device kernels previously always rotated the trailing dimensions; they now follow the model's `rope_partial_at_end` like the CPU forward does. This changes CUDA output for Phi-2-style and other non-Qwen3Next partial-RoPE models (it now matches CPU).
- CPU embedding lookup gathers only the requested token rows instead of dequantizing the whole table on each call.
- NVRTC finds `cuda_fp16.h` under `$CUDA_HOME/include`, then `$CUDA_PATH/include`, before the built-in toolkit locations, so kernels compile against a non-standard CUDA install.
- **Faster, lighter LoRA load.** Adapter targets are checked against the SafeTensors/GGUF metadata (`ModelSource::has_tensor`) instead of loading every target weight once just to confirm it exists and again to merge it. On JEV-9B this cuts about 18 s and up to about 3.3 GB of peak RSS from startup.
- **SafeTensors loads release source pages as they go.** Once a tensor's bytes are copied out, the loader drops this process's mapping of them (`madvise(MADV_DONTNEED)`; the file stays mapped and re-reads come back from the page cache), so a streaming load no longer accumulates the checkpoint as file-backed RSS. With the LoRA change above, the peak RSS of `llama-rs-server --jev --gpu` loading JEV-9B went from 6.1 GiB to 3.6 GiB (3.82 GB `/usr/bin/time` max RSS on a 15 GB host; steady state 2.2 GiB, the host bf16 embedding table).
- Qwen3.5 config: `rope_parameters.partial_rotary_factor` takes precedence over a top-level `partial_rotary_factor`, which is now only a fallback. This also applies to the Gemma 4 nested `full_attention` form.
- Gated DeltaNet `linear_attn.*` SafeTensors names map only for Qwen3.5 checkpoints.
- Embedding rows for F16/BF16/quantized tables are converted on the host in batches (with reused scratch), not one token at a time through the active, possibly GPU, backend.
- CUDA chunked DeltaNet prefill packs a whole chunk's beta/alpha in one `deltanet_ba_pack` launch instead of one launch per token.
- The streaming CUDA engine (`GpuOnlyInference::from_source`) takes a Mamba2 layer's geometry from the loaded layer rather than re-deriving it from the config, and logs a warning when a hidden-only engine is given a non-bf16 embedding table (it is expanded to f32 on the host).

### Fixed

- CUDA dense FFN: the `ffn_down` scratch buffer was sized to the hidden size but holds the intermediate-size gate·up product, so any dense FFN with `intermediate_size > hidden_size` wrote past it. It is now sized to the larger of the two.
- CUDA engine: Mamba2 recurrent state is cleared on `reset`, so a new sequence no longer starts from the previous one's state.
- **CUDA per-token attention with `key_length != value_length`.** The KV-cache write used the key width for both caches and a second "value" write overwrote the key cache with value data; the attention kernel then read values with the key stride and sized its output by the key width, so any GGUF model whose `attention.value_length` differs from `attention.key_length` produced wrong output on the CUDA engine. `update_kv_cache` and `flash_attention_cached` now take separate key and value widths (also used by the per-op `CudaBackend::attention_cached`).
- **CPU attention with `key_length != value_length`.** The KV cache allocated the value cache with the key width and `attention_cached` read values and wrote its output with the query width, so a GGUF model whose `attention.value_length` differs from `attention.key_length` panicked on the CPU (out-of-range cache write or slice). The value cache is now sized by `value_length` (`KVCache::with_value_dim`), `attention_cached` uses the value cache's own width, `KVCache::shift_left` shifts each cache with its own row width, the Metal/Vulkan/DX12 backends hand such a model's cached attention to the CPU implementation, and a TurboQuant KV cache request falls back to the f32 cache (with a warning) because TurboQuant stores keys and values with one width.
- PEFT adapters that target MoE routed-expert tensors are rejected at load with a clear error; before, they were silently not merged on the lazy and streamed expert paths.
- `matvec_bf16_rows` checks its row offsets with overflow-safe arithmetic.

## [0.23.1] - 2026-09-21

### Fixed

- **Tool calling never worked against the server.** The JSON grammar's `GrammarSampler::is_complete` returned true as soon as the generated text started with `{` and ended with `}`, so a nested payload like `{"tool_calls":[{"name":"bash","arguments":{"command":"ls /tmp"}}` was cut off before its closing `]}`. The strict tool parser then rejected the truncated text, and every OpenAI-compatible tool call came back as raw `content` with no `tool_calls` and `finish_reason: "stop"`. Completeness is now structural (`JsonPrefixState`: container stack empty, no string/number lexeme mid-flight, a top-level object or array consumed) and is permanently false once any character is rejected, so malformed input such as `{]}` can no longer be mistaken for a finished document. `GrammarSampler::is_complete` is public, so its JSON semantics are narrower than before — this is the fix, not a new API.
- **Grammar masking now sees the same text the validator does.** The server built the JSON mask from `Tokenizer::get_token`, which returns raw byte-level BPE pieces (`Ġ` for space, `Ċ` for newline), while the sampler records decoded text. The mask therefore allowed a literal newline inside a JSON string, which the validator rejects — so a tool call with a multi-line argument could poison the document and never complete. The mask vocabulary is now built from the decoded piece (`Tokenizer::grammar_piece`), matching the validator: every non-special, non-control token is decoded — including the SentencePiece `<0x..>` byte fallback — while special/control pieces stay raw so they remain masked out.

## [0.23.0] - 2026-09-21

### Changed

- `llama-rs convert --quantize` also accepts `bf16` and `f16` (matching-precision raw-element exports; the router/MTP Q8_0 override is suppressed for those targets), a block-aligned rank-3 routed-expert stack now quantizes instead of staying F32, and a quantized MoE router is dequantized at load, so a `--quantize q4_k`/`q8_0` export of a MoE checkpoint loads. Byte-level BPE tokenizers select their pre-tokenization family pattern from `tokenizer.ggml.pre` (Qwen splits one digit at a time, DeepSeek up to three, GPT-2/StarCoder a whole run) rather than applying Qwen's pattern to every vocabulary, and the converter emits `tokenizer.ggml.pre` next to the `gpt2` model string so a convert -> reload round trip preserves the family. The qwen4exp converter refuses a `config.json` missing `ple_layer_ids` or carrying an unknown `layer_types` spelling, instead of emitting a schedule that silently disables QSA/PLE; the streaming (hub) converter refuses qwen4exp rather than planning half of each fused source.

### Added

- Qwen3.8-Flash-Next (`qwen4exp`) clean-room reference oracle (Phase 6): the reference implementation is now HuggingFace `transformers`' own `Qwen4ExpForCausalLM` (module `qwen4_exp`) — the model's own reference, not an inference engine — and the inference-engine-derived fixtures (`probe_*.logits`, `greedy.tokens`, `trace/*.trace.csv`, `discriminating/*`, `manifest.txt`) are retired. `tests/fixtures/qwen4exp/hf_reference/` holds a tiny HF model (local config, random weights, fixed seed, no hub download), its GGUF mapping and `reference.json` (every-position and incremental logits, per-layer intermediates, and the greedy decode) generated by `make_hf_reference.py`/`make_hf_gguf.py`; the default `hf_reference_oracle_matches_logits_and_intermediates` test compares the port's every-position logits, per-layer mixer/residual captures, final mixer output, incremental decode, a differencing check and the greedy token stream against it (worst `|port-HF|` 1.8e-7 on CPU and 2.4e-7 on the per-op CUDA backend, under the test's 1e-4 ceiling). The engine-oracle consumers are removed — `tests/qwen4exp_oracles.rs`, the `src/engine.rs` fixture-parity test/regenerator, the `src/model/qwen4exp.rs` oracle-dump harnesses and the oracle-trace teacher-forcing probes — and their oracle-free coverage is preserved by the HF parity test plus `tests/qwen4exp_selfconsistency.rs` (incremental decode bit-identical to a fresh prefix-prefill). The real 28.4 GB Q4_K_M checkpoint stays opt-in and is covered by CPU vs fused vs per-op self-consistency (`tests/qwen4exp_gpu.rs`), because HF parity for the quantized checkpoint needs a SafeTensors conversion (separate task). `AGENTS.md`, `docs/MODEL_COMPATIBILITY.md` and the fixture README name HF `transformers` as the reference oracle.

- Qwen3.8-Flash-Next (`qwen4exp`) Round-15 load hardening: a malformed always-MoE expert mesh is now a named `InvalidMetadata` at load instead of a crash. `validate_qwen4exp_moe_geometry` refuses `expert_count == 0`, an `expert_used_count` outside `[1, expert_count]`, or `expert_feed_forward_length == 0` (`load_moe_layer` previously divided `intermediate_size` by an absent `expert_used_count`, and `MoeRouter` sliced `indexed_logits[..top_k]` past the end); the qwen4exp parser refuses `ple.conv_kernel < 2` (the PLE history depth is `conv_kernel - 1`, so `1` loaded and then failed at forward). `load_moe_layer` now uses `checked_div`, `MoeRouter::route` rejects `top_k > num_experts` with `InvalidArgument`, and the PLE history products use checked arithmetic, so an overflowing geometry returns `ConfigError` rather than wrapping.

- Qwen3.8-Flash-Next (`qwen4exp`) Round-6 follow-up: two new public accessors close the `src`-side hooks the previous round left open. `CudaBackend::gpu_weight_dtype`, backed by `GpuWeightStore::weight_dtype`, reports the dtype the uploaded store entry is actually held at, so a test can prove a quantized weight stayed quantized instead of silently taking the host-dequantize-to-f32 fallback (`has_gpu_weight` is true either way). `PipelineExecutor::sub_chunk_count`, re-exported as `DistributedModel::sub_chunk_count`, counts each sub-chunk `forward_tokens` dispatches, so the over-cap chunked-prefill tests can pin that the `with_max_rows_per_message` override forced the split (5 rows at a 2-row cap dispatches 3) rather than inferring it from logit equality. The qwen4exp upload unit test pins both dtype branches on a real device, and `tests/qwen4exp_gpu.rs` asserts the Q4_K_M store entry's block dtype alongside the GGUF header check.

- Qwen3.8-Flash-Next (`qwen4exp`) Round-6 docs/test convergence: `AGENTS.md` and `docs/MODEL_COMPATIBILITY.md` describe the fused engine's device coverage behaviourally (no "Task-1 kernels"/"Phase 4" plan-phase labels); this changelog keeps its phase labels as a historical record. The Plan-2 fixture-parity bound is corrected from `6.9e-7` to the committed `2.6e-7` relative so the living docs and this entry agree. `tests/qwen4exp_gpu.rs` drops its task-number references and its per-op comment now describes `CudaBackend::stats` correctly (every dispatched op, not only `vec_mat_q`); the quantized arm's check reads both the GGUF file dtype and the uploaded store entry's dtype. The two over-cap chunked-prefill tests assert the pipeline's dispatched sub-chunk count, so logit equality is no longer the only evidence the split happened.

- Qwen3.8-Flash-Next (`qwen4exp`) tests/docs audit fixes: the previously-unconsumed `tests/fixtures/qwen4exp/discriminating/` set and `trace/*.trace.csv` now have default consumers in `tests/qwen4exp_oracles.rs` — the five discriminating probes get the stronger differencing oracle (5.2495e-3 input dependence, 2.2x `manifest.txt`) and each trace's per-position `result_output` logits block is checked through the public `Model` API (28 positions across the five probes, prefix-prefill parity ≤ 1.8e-7 relative). `docs/MODEL_COMPATIBILITY.md` now describes the fused engine as the primary `--gpu` tier with the per-op path as the tier-2 correctness fallback (it previously called the fused engine "not implemented"), `AGENTS.md` and the GPU test drop their per-op-first wording, the real-checkpoint test gained `QWEN4EXP_REQUIRE_REAL_MODEL=1` so an unset or missing file fails instead of silently skipping, and `greedy.tokens`' degenerate all-token-1 argmax is documented in the fixture README (the fixture's output head is near-constant, so no prompt varies it).

- Qwen3.8-Flash-Next (`qwen4exp`) fused CUDA engine (Phase 5, `qwen4exp_gpu.rs`): `--gpu` selects a true-fused engine first (degrade fused → per-op → CPU; no tier fails the load) that keeps the hyper-connection residuals in a persistent device scratch arena and runs the `hc_mix`/`hc_combine` kernels, all 36 sigmoid-gated DeltaNet blocks (resident conv/SSM state, on-device beta/alpha pack), the 12 dense-attention blocks (leading-section NeoX RoPE, per-head QK norm, device KV cache + `flash_attention_cached`, sigmoid gate) and every MoE expert (host router selection, device gate/up/down matmuls + SwiGLU + scaled accumulation) on device; QSA/indexer and PLE stay host-orchestrated. Prompt prefill is chunked through the device blocks — `prefill_tokens` runs one `run_hidden` per `max_t`-token chunk instead of a full LM-head forward per token, and the device GDN/attention/MoE blocks still loop a chunk's tokens one at a time (only the HC kernels carry the `T` axis) — so prefill is no longer the fused engine's bottleneck. Device-owned dense layers no longer allocate the redundant host KV cache (`Qwen4ExpModel::set_device_owned_attention`), roughly the host half of the ~24 GiB Qwen4Exp KV at the real 262144-token context. Parity: CPU vs fused on the tiny fixture and, opt-in via `QWEN4EXP_REAL_MODEL`, on the real 28.4 GB Q4_K_M — byte-identical greedy token stream (16 tokens), logits at f32 noise. Measured on spark1 (GB10, in-process, load excluded, reproducible from `tests/qwen4exp_gpu.rs`, means of three runs): fused decode 0.732 s/tok vs CPU 0.907 (1.24×) and fused prefill 3.02 s vs CPU 4.64 s (1.54×), so prefill+decode is 1.30× faster than CPU (14.72 s vs 19.15 s); the end-to-end CLI wall is dominated by the 28 GB model load (20–31 s, varying run to run for both arms), not by generation. Honest limits: the real checkpoint exercises neither QSA/PLE (dense attention, no PLE tensors) nor engram; only the greedy token stream is claimed (identical 16/16, 111-byte stdout), not bit-identical logits (≤ 6.2e-6 relative); and the fused engine has no speed advantage over CPU at the full 262144 context, where the device KV alone is ~12 GiB. Recorded in `tests/qwen4exp_gpu.rs` and `examples/cluster-qwen4exp-pipeline-gpu.toml`.

- Qwen3.8-Flash-Next (`qwen4exp`) pipeline-parallel sharding (Phase 4): a shard owns a contiguous layer range as `ShardLayers::Qwen4Exp`, built by `LoadLocal` from its own copy of the checkpoint (`local_load = true`) via the same loader a single-node run uses, with per-sequence GDN/QSA/PLE state. The stage boundary is the widened hyper-connection residual (`hc * n_embd` per token) sent as a 2-D tensor, and the coordinator holds only the embedding (broadcast into the `hc` streams), the `hc_head` mixer and the LM head — so the 28.4 GB checkpoint is never resident whole on the coordinator. `ForwardRequest.tokens` carries the current chunk's token ids so a shard's PLE n-gram hash has its input; the accumulated n-gram window stays shard-side and a shard admitted mid-sequence for a PLE layer refuses rather than hashing an empty window. The streamed `LoadLayers` path and the generic dense builder still refuse qwen4exp, so `local_load = true` is the only sharded mode; `PROTOCOL_VERSION` is 5 and `wire_dtype` selects the boundary precision (`"bf16"` here). A two-shard run on the committed tiny fixture is byte-exact vs single-node, and the real-hardware acceptance (2026-09-18, three aarch64 GB10 hosts) ran the real Q4_K_M checkpoint as spark1 coordinator + spark2 `0..24` + spark3 `24..48`, CPU shards on the `10.99.0.x` interconnect: the 3-node greedy output is byte-identical to single-node (16-token stream, 111-byte stdout, identical sha256), recorded in `examples/cluster-qwen4exp-pipeline.toml`. Caveats: no `Qwen4ExpGpu` variant was needed — the range forward already threads the shard's selected backend, so only range upload + backend selection were missing; the real checkpoint has no PLE tensors and all `compress_ratios` are 0, so PLE/QSA placement is fixture-only-validated; the QSA indexer is not transported; and `wire_dtype = "bf16"` is lossy, so the acceptance is on the greedy token stream, not on bit-identical logits. CPU and per-op CUDA shards both work: passing `--gpu` to a shard uploads only that shard's own layer range to a fresh `CudaBackend` and installs it as the shard backend, giving byte-identical output (same sha256) on the same three-node topology (`examples/cluster-qwen4exp-pipeline-gpu.toml`), though the per-op GPU shards are a correctness path and slower than CPU shards (43–49 s vs 29 s wall for 16 tokens) with no kernel fusion.

- Qwen3.8-Flash-Next (`qwen4exp`) per-op CUDA (Phase 3): `--gpu` now uploads every qwen4exp matmul weight (hyper-connections, DeltaNet, QSA/dense attention, MoE routed + shared experts, PLE, head) to `CudaBackend` and drives the CPU-orchestrated forward through it, mirroring `select_v4_model`'s per-op stage. Any failure — no device, backend init, weight upload — warns and degrades to CPU; the load never fails and never exits. `--gpu` on spark1 (GB10, sm_121) reported "matmul weights uploaded to CUDA (per-op path)", 96724 device matmuls and 0 CPU fallbacks. The fused `qwen4exp_gpu.rs` engine was not implemented at this stage (it lands in the Phase 5 bullet below), so per-op is a correctness path, not a speedup: it pays per-op host↔device transfers and is currently slower than CPU. `--gpu --streaming` is refused: qwen4exp has no MLA and no streamed-expert GPU tier, so under `--streaming` the routed expert bank holds no resident tensors and the expert matmuls would stay on CPU, a mixed path with no speedup. New `tests/qwen4exp_gpu.rs` (cuda-gated, skips cleanly without a device) asserts CPU vs per-op CUDA on the committed tiny fixture (identical greedy streams; final logits ≤ 2.6e-7 relative, f32 noise) and, opt-in via `QWEN4EXP_REAL_MODEL`, on the real 28.4 GB Q4_K_M checkpoint (identical 16-token greedy streams; logits ≤ 7e-6 relative, prefill and final). The real-weight divergence from the retired inference-engine oracle is now attributed: the port multiplies exact f32 dequantized weights by f32 activations while that oracle rounded the activation to Q8_K/Q8_0 and accumulated integers, so the port is deliberately *more* precise and the 0/10 real-quant top-1 is not a port defect; per-op teacher-forcing (HC gate, MoE, token mixers) reproduces the oracle's own captured inputs to ≤ 4.7e-2 with no O(1) jump, and the real checkpoint is dense attention (all `compress_ratios` zero) with no PLE tensors, so QSA/PLE remain fixture-only-validated. The real converter's 1D `[n_embd*hc]` grouped gammas load through the config-validated `grouped_gamma` alongside the 2D form.

- Qwen3.8-Flash-Next (`qwen4exp`) CPU forward (Plan 2): the engine dispatch arm (`select_qwen4exp_model`) builds the assembled hybrid GDN/QSA model on CPU, and the pre-dispatch refusal is now per-architecture so `qwen4exp` loads while `Glm5Next` keeps refusing. `--gpu` takes the per-op CUDA path (Phase 3, next qwen4exp bullet); pipeline sharding stays refused by both the coordinator and each shard through `QWEN4EXP_DISTRIBUTED_UNSUPPORTED` (Phase 4). Fixture parity against the committed reference logits under `tests/fixtures/qwen4exp/` (captured from the now-retired inference-engine oracle with the KV cache pinned F32 to match this crate) is asserted by default: the greedy token sequence is byte-identical and full-vocab logits agree to ≤ 2.6e-7 relative across five probes (f32 accumulation noise). The token embedding is now gathered by token id; a position-indexed gather — found by the per-layer trace bisection — had made every probe except `[0..11]` run on a prefix token stream and produced the previously reported ~4.7e-4 residual. The residual across probes is now a (near-)constant offset (differencing 1.0e-6 relative, ~400x below the reference input dependence), so the context-dependent path is sound; the per-probe and differencing `1e-5` bounds are regression gates, not bit-exactness claims. A ~3.3e-4 relative divergence in the layer-3 QSA mixer on the `[0..11]` probe survives but attenuates below 1e-6 in the logits; its cause is not yet located (needs a selected-cell/indexer trace). The real-quant top-1 target is superseded by the Phase 3 bullet below, which measures the real checkpoint and attributes its divergence to activation quantization.

- DeepSeek-V4.1-Flash fused CUDA path: hidden-state extraction and DSpark are now reachable through the fused engine, and the engine is proven to keep attached engram tables. `GpuInference` gained two optional capability pairs — `supports_hidden_states`/`hidden_states` and `supports_dspark`/`dspark_generate` — each a pure probe plus a computing driver, because both drivers advance the KV cache and so cannot double as their own capability check (unlike `as_speculative`). All four methods have default bodies, so `GpuInference` (publicly reachable via `pub mod backend`) stays source-compatible for existing implementors: a backend that ignores them keeps reporting "unsupported" and callers fall back exactly as before. `GpuModelWrapper` forwards both, probing before it mutates so an engine that cannot serve them is left untouched. This fixes two silent capability losses on GPU: `Model::hidden_states` fell through to the trait's `UnsupportedCapability` (V4.1 could extract hidden states on CPU but not GPU, which blocks teacher labelling), and `Model::dspark_generate` defaulted to `None` (`--dspark` degraded to plain greedy on GPU with no diagnostic). Verified on a GB10 against the CPU reference on the tiny synthetic V4.1 fixture. Engram FORWARD parity remains open: the tiny sidecar's 16-row embed table cannot satisfy the fixture's n-gram hash (ids in the millions) and `decode_row` panics on out-of-range ids by design, so a forward-capable engram fixture needs a real checkpoint or a config-bounded hash. Noted in passing: engram attach-time validation accepts a table too small for the hash space, so an undersized sidecar fails at first forward rather than at attach.

- Memory-derived context sizing in `engine`: `effective_context_len`, `kv_bytes_per_position`, `KV_MEMORY_BUDGET_PERCENT` and `MIN_AUTO_CONTEXT_LEN`. `kv_bytes_per_position` mirrors what each cache actually allocates (MLA's eager per-head tensors, heterogeneous dense counting only slot-owning layers, uniform dense on `key_length` rather than `head_dim`).
- DeepSeek-V4.1-Flash (`deepseek4.1` GGUF) arch + config (Plan 1): `Architecture::DeepSeekV41` detection (V4 schedule discriminator), `V41AttnConfig` with strict `parse_v41_attn` (CSA2 full/reindex/reuse, `k_c`, indexer), engine dispatch refusal plus a loud distributed refusal. The real CPU forward landed in Plan 2 (next bullet).
- DeepSeek-V4.1 promotion rule: any `deepseek4` file whose schedule contains 1/2 loads as V4.1; its forward errored until Plan 2 and runs on CPU since.
- DeepSeek-V4.1 was GGUF-only in Plan 1; the sidecar `config.json` fallback landed in Plan 2, and the full SafeTensors weight mapping lands in a later plan.
- Plan 2 (forward) / Plan 3 (sharding) loan terms: Plan 2 landed the forward path (engine dispatch builds the real model); Plan 3 has now landed `ExpertService` sharding, so the V41 distributed-refusal is lifted for expert-parallel mode (pipeline-parallel sharding stays refused; the `detect_v41` promotion shim stays).
- DeepSeek-V4.1-Flash (`deepseek4.1` GGUF) CPU forward (Plan 2): `Block` + forward wired into engine dispatch, CSA2 attention (sliding-window dense, compressor/indexer top-k, grouped-O), bias-scored MoE routing with clamped SwiGLU through a local `ExpertExecutor`, sidecar `config.json` fallback for absent GGUF keys (vocab size, expert FFN length, RoPE dims), UINT32 `split.count`/`split.no` acceptance, BF16 weights routed through `vec_mat_q`, and streaming routed experts via the expert store. Validated against real V4.1 weights on spark1: tokens flow end-to-end (exit 0, 20 tokens, streaming) but output is degraded word salad — engram layers are stubbed (identity until Plan 4), experts are 2-bit, DSpark is off, and fidelity is TBD (Plans 4–5); distributed sharding stays refused until Plan 3.
- DeepSeek-V4.1-Flash (`deepseek4.1` GGUF) expert-parallel sharding (Plan 3): `ExpertService` gRPC star (coordinator local range + remote workers, protocol version handshake, range-mismatch refusal), `ShardedExpertExecutor` with selection-order combine (bit-identical to all-local), worker `expert-shard` server reusing the shared V41 FFN-length fallback, and coordinator local-range-only materialization (no full-model peak). Live-validated 2026-09-12 on three hosts (coordinator local 0–127 + workers 128–255/256–383, `-p "The capital of France is" -n 5 -t 0.0`): 5-token output byte-exact vs the single-node streaming baseline, and a mid-run worker kill aborts loudly naming the worker + layer (`ConnectionReset`), with coordinator peak ~65 GiB RSS and no temp swap. Scope: identity covers that 5-token run only (outputs remain degraded word salad until Plan 4's engram attach); `--streaming` is refused with expert-parallel since both own the coordinator's expert weights; see `examples/cluster-v41-experts.toml`.
- `GgufData` gained two public helpers for loaders whose checkpoint spelling differs from the canonical one: `get_tensor_resolved` returns the stored name and `TensorInfo` for a tensor asked for with or without the `.weight` suffix (the official converter writes `blk.0.attn_q_a.weight`, the reader asks for `blk.0.attn_q_a`), and `alias_key_prefix` mirrors every metadata key under one prefix onto another, skipping keys already present (e.g. `deepseek41.*` → `deepseek4.*`).
- DeepSeek-V4.1 official `deepseek41` GGUF support: `ModelLoader` maps the `deepseek41` arch onto the V4 base (the schedule still promotes the file to V4.1), aliases the `deepseek41.*` metadata namespace onto `deepseek4.*`, resolves tensors under the `*.weight` suffix, and applies the genuine renames (router bias `exp_probs_b.bias`, indexer key projection/norm `indexer_compressor_kv`/`indexer_compressor_norm`). The distributed `expert-shard` worker accepts either arch spelling and mirrors the namespace the same way, so a worker can serve expert ranges from an official V4.1 checkpoint.
- The V4.1 DSpark draft now loads the released SafeTensors MXFP8 and packed-FP4 weights: the draft's attention/shared projections are MXFP8 (`F8_E4M3` weights with `F8_E8M0` 32×32-tile scales) and its routed experts are packed E2M1 FP4 (`I8` byte pairs with one `F8_E8M0` scale per 32 K elements). `dspark_decode_named` resolves each weight's `.scale` companion (MXFP8 reuses the engram `decode_mxfp8_2d`; FP4 keeps the E2M1 codebook single-sourced through `dequantize_mxfp4`, un-permuting the SafeTensors consecutive-pair packing back to GGUF block order).

### Changed

- **Breaking:** `PleHistory::new` returns `ModelResult<Self>` instead of `Self`: the `channels * hist` buffer length is computed with `checked_mul`, so an overflowing geometry is a `ConfigError` rather than a wrapped (too-small) allocation. `PleHistory` is re-exported from `model`, so external callers must `?` or `unwrap` the result; the in-repo callers and tests were updated with it.

- The default context length is derived from available memory instead of the model's advertised maximum. A model whose KV cache is cheap per position keeps its full advertised context (Qwen2.5 keeps all 32768, where a fixed default would have cut it); an MLA model costing megabytes per position is bounded to what the host holds. `--ctx-len N` still wins and may exceed the derived size; `--ctx-len 0` opts out and takes the model's maximum. Free VRAM is measured on the GPU path, host RAM otherwise, and a failure to read VRAM now warns rather than silently measuring the wrong pool.
- `ModelConfig` is now `#[non_exhaustive]` (it grows a field per model family, most recently `v41_attn`): external exhaustive `ModelConfig` literals must add `..Default::default()`.

### Changed (Breaking)

- **Q2_K/Q3_K block layout corrected.** The dequantize and quantize paths now use the canonical K-quant layout — two interleaved 128-element halves packed in 2-bit planes — instead of the non-standard sequential-group encoding this crate had used, and Q3_K's 6-bit scale packing was corrected with it. Bytes per block are unchanged, so every Q2_K/Q3_K GGUF or artifact written before this release still has the right byte count but now decodes to different values: **re-quantize any Q2_K/Q3_K checkpoints or files you produced with llama-rs.** The break is unavoidable because the old encoding was wrong (`cos ~0.05` against real K-quant blocks), so there is no compatibility to preserve.

### Fixed

- Qwen3.8-Flash-Next (`qwen4exp`) clean-room re-grounding fixes (Phase 6): re-deriving the oracle from HuggingFace `transformers`' `Qwen4ExpForCausalLM` surfaced three behaviours the retired inference-engine oracle had left unjustified. **(a) QSA cell selection** was a flat per-cell top-k over `index_top_k + compress_ratio - 1` cells plus a tail bias; HF's `Qwen4ExpTextQSAIndexer` treats the budget as a *token* budget, selects `index_top_k / compress_ratio` pooled whole blocks plus the query's own incomplete tail block, and never returns a future cell — the port now matches HF's selection for every probe position and the layer-3 attention to ~7e-7 (was 1.04e-3). **(b) PLE per-stream gate** mapped an exactly-zero dot product to `+sqrt(1e-6)` via `is_sign_negative`; HF computes `gate.abs().clamp_min(1e-6).sqrt() * gate.sign()` and `torch.sign(±0.0)` is `0`, so token id 0 (a zero `padding_idx` embedding) must leave the gate at `0.5`. The port now reproduces HF's signed-zero semantics, which removed the `1.83e-4` `mixer_out` residual at the `[0..11]` probe. **(c) GatedDeltaNet Q/K head expansion** tiled as `v % num_k_heads`; HF uses `repeat_interleave(kv_ratio, dim=head)`, so v-head `v` reads k-head `v / kv_ratio` — this changes the real checkpoint's 48 value / 16 key heads (ratio 3) layers, and is now fixed on CPU (`deltanet.rs`) and in the CUDA `deltanet_recurrent` kernel. The tiny HF fixture was regenerated at 6 value / 2 key heads (ratio 3) so the default HF parity test exercises the expansion. Worst `|port-HF|` is 1.8e-7 CPU / 2.4e-7 per-op CUDA, under the test's 1e-4 ceiling.

- Qwen3.8-Flash-Next (`qwen4exp`) load/forward hardening (Rounds 17-21). **`MoeRouter::new` built its weight as `[num_experts, hidden_dim]` while `route`/`from_weight` assume the GGUF expert-major `[hidden_dim, num_experts]` convention, so a router constructed through `new` silently routed on transposed slices** - `MoeRouter` is `pub` (re-exported at `src/lib.rs:156`), so external callers were affected with no error; `route` now additionally rejects a non-2-D weight, an input whose width disagrees with the router, and a weight buffer shorter than `num_experts * hidden_dim`. The DeltaNet loader rejects `ssm.time_step_rank % ssm.group_count != 0` (a non-multiple `num_v_heads` left `DeltaNetLayer::forward`'s Q/K tile short and indexed past it on the first recurrent token), joining the Round-15 `validate_qwen4exp_moe_geometry` and `ple.conv_kernel < 2` guards. The qwen4exp attention constructor cross-checks the indexer `q_proj`/`k_proj` *input* widths against `n_embd` (the indexer's own constructor only sees its outputs), and the indexer RoPE refuses a staging tensor narrower than its rotated width. The token-embedding gather cross-checks the table's row width against `hidden_size` on both the single-node (`gather_token_embeddings`) and distributed (`DistributedModel::embedding_row`) paths, so a mis-shaped `token_embd.weight` is an error rather than a silent prefix gather. `Qwen4ExpSequenceState` carries a poison bit: a forward that fails partway leaves its QSA/PLE caches and DeltaNet recurrence inconsistent with the committed position, so the shard refuses the next forward with `Status::aborted` until the bundle is rebuilt at position 0 (mirroring `GpuSequenceCache`), and `reset` clears it.

- qwen4exp fused-engine review fixes (Phase 5 Task 5): the leading-section RoPE kernel grid-strides its `rope_dims/2` pairs, so a `rope_dims > 512` rotation no longer stops at thread 255; the device attention block enforces `base_pos + t <= max_seq` before writing its KV cache (mirroring the host path's context bound); the engine rejects at init a layer whose `rope_dims != 2 * inv_freq.len()` (the host `apply_yarn_rope` rejects the same mismatch); and the MoE residency probe now mirrors `moe_forward`'s decline vocabulary, so a streamed bank or a gelu/SwiGLU-limit expert the block never runs no longer fails init and degrades the whole engine. The tiny fixture gained a partial-leading-RoPE (`rope_dims < head_dim`) + top-k>1 variant and a chunked-prefill parity test so those real-checkpoint-only variants are covered in-crate.

- qwen4exp fused-engine whole-branch review fixes (Phase 5): `hc_mix` runs out of the engine's persistent arena (`HcMixScratch`) instead of allocating and zeroing five device buffers per call, removing ~480 `cudaMalloc`+memset per token on the hot path, and the per-token column gathers in the GDN/attention/MoE device blocks reuse one buffer instead of a `Vec` per token (parity unchanged, logits ≤ 6.2e-6 relative and the 16-token real-checkpoint stream byte-identical). A 7-token prompt through a 3-token arena now pins chunk-boundary `base_pos`/state continuity against the single-pass CPU forward. The prose and test names no longer claim kernel-level `T`-axis batching (only the HC kernels carry it; the device blocks loop a chunk's tokens). The attention hook value-checks the orchestrator's RoPE table against the device table, and `set_device_owned_attention` is crate-private and cuda-gated so a mask cannot be set without the matching hook.

- DirectX 12 GPU-resident inference read **every weight as zero**: `dispatch_persistent` (the only path `Dx12GpuInference` uses) never copied a buffer's upload heap into the default heap the shaders read, unlike the generic `dispatch` path. Buffer constructors now seed the default heap once, so DX12 output matches CPU byte-for-byte (verified on SmolLM-135M Q8_0 and Qwen2.5-0.5B Q4_K_M on the Windows VM). Alongside: the DX12 RoPE shader ignored `rope_dims` and multiplied by `freq_scale` instead of dividing (partial RoPE / DeepSeek-Coder scaling were wrong); `attention_cached` dropped the Gemma2 logit softcap and the sliding-window mask; Q5_0 (common in Q4_K_M files) is now dequantized on the GPU instead of falling back to a full F32 upload; and `Dx12Backend` falls back to the WARP adapter when a hardware adapter rejects D3D12 feature level 12.0, reporting `is_warp()` and warning rather than silently dropping to CPU.
- RAM detection is now cross-platform: `available_ram_bytes` read `/proc/meminfo` unconditionally, so Windows builds warned and assumed 4 GiB for streaming budgets and shard planning. A new `sys_mem` module uses `GlobalMemoryStatusEx` on Windows and `/proc/meminfo` on Linux, and distinguishes a failed query (fallback) from a real zero reading.
- `llama-rs run` no longer dies with a raw `CUDA_ERROR_OUT_OF_MEMORY` before emitting a token on a model advertising a very large context (GLM-5.x claims 1,048,576). `load_gguf` had **no** context clamp at all — one existed only in `load_safetensors` — so nothing bounded the KV cache, and `--ctx-len` appeared to work only because `select_gpu_model` separately consulted it for the GPU sequence length. The bound is now applied on the GGUF, SafeTensors and V4.1 expert-parallel paths before the loader config is cloned, so it reaches the CPU KV cache and the DSA indexer buffers rather than only the GPU sequence length.
- Q2_K/Q3_K **dequantization** read the wrong block layout: the decoders walked 16 sequential groups where the canonical layout interleaves two 128-element halves in bit-planes, so on real K-quant blocks they produced output uncorrelated with the source (cosine ~0.05) — and the round-trip tests passed anyway, because the encoders shared the same wrong layout. Both directions are corrected, and the result is now pinned by oracle vectors derived from `gguf-py` rather than by a round-trip.

## [0.22.0] - 2026-09-11

### Added

- DeepSeek-V4-Flash (`deepseek4` GGUF) inference on CPU and per-op CUDA: hybrid compressed attention (dense sliding-window, CSA with learned indexer top-k, HCA uniform, per-layer schedule), hyper-connection multi-stream residuals (per-block mixers plus the final weighted head), sqrtsoftplus + hash-table MoE routing with clamped SwiGLU and MXFP4 routed experts through a native `vec_mat_qmxfp4` kernel (E2M1 codebook + E8M0 scale, bit-exact with the CPU decoder, covered by a GPU-gated `test_vec_mat_qmxfp4_matches_cpu`). Tokenizer, metadata and tensor names pinned against the real `unsloth/DeepSeek-V4-Flash-0731-GGUF` inventory, and validated against the real UD-Q4_K_XL weights on a GB10 host (`--streaming`, ctx 2048): factual completion, a coherent 150-token essay crossing the HCA pool boundary with CSA pools throughout, byte-identical re-runs across fresh processes, 80GB served from the streaming expert store; `--gpu` takes the fused V4 CUDA engine (`v4_gpu.rs`, keeping all model/cache/intermediate tensors in VRAM and overlapping the new `v4_*` kernels) with per-op CUDA as a fallback — both GPU paths degrade to CPU rather than failing the load (CPU + per-op remains byte-identical; the fused path is parity-tested, not bit-identical). Distributed sharding is refused with an explanation, and the separate dspark draft GGUF is not loaded. Full-checkpoint numeric parity against the reference `inference/model.py` (`deepseek-ai/DeepSeek-V4-Flash-0731`) still to be measured (validation so far: torch-pinned compressor/indexer/attention unit tests — 6-step dense decode at 5e-4, 130-token compressor prefill plus decode to pos 255 at 1e-3 — plus an end-to-end synthetic-GGUF forward). A present-but-unknown `expert_gating_func` id is a load error naming the id (accepted: 1=softmax, 2=sigmoid, 4=sqrtsoftplus); the HF path accepts `scoring_func` softmax|sigmoid|sqrtsoftplus and `topk_method` greedy|noaux_tc|group_limited_greedy, refusing anything else by name. Hash-routed layers select experts through the new `DeepSeekMoeLayer::{forward, forward_speculative, select_experts}_with_token` entry points, which take the current token id instead of running top-k selection. Resident MXFP4 experts upload quantized through `vec_mat_qmxfp4` (streamed banks stay host-side, as with V2/V3); on the distributed wire MXFP4 rides tag 33 and transfers between peers on the same protocol version (unlike FP8 tag 32, which is refused at decode).

### Fixed

- Compressed-attention `ape` bias and CSA indexer cache: the V4 fused engine's overlap-carry/indexer pooling and Q8 block transpose were corrected; output remains parity-tested (GB10, `--streaming`, factual continuation "Paris.").
- MXFP4 kernel `vec_mat_qmxfp4`: the E2M1 codebook is now the doubled table matching the host `KVALUES_FP4_DOUBLED`/`dequantize_mxfp4` (the old kernel produced half the value); `test_vec_mat_qmxfp4_matches_cpu` now asserts a non-cancelling fixture with scale `> 1.0` to guard the 2×. The clamped-SiLU kernel `v4_swiglu_clamp_mul` now computes `SiLU(g)*u` rather than `sigmoid(g)*u` (the unit-test oracle was also corrected).

### Changed (Breaking)

- DeepSeek-V4 support extends several public types (all new in this Unreleased cycle, none in a released version). Migration: `DeepSeekMoeLayer::new` takes a `hash_routing: Option<Tensor>` argument (pass `None` outside V4 hash layers); `MoeExpert` and `ExpertSpec` gain a `swiglu_limit: f32` field (`0.0` = unclamped); `ModelConfig` gains `swiglu_clamp: SwigluClampConfig` and `v4_attn: Option<V4AttnConfig>` fields (use `..Default::default()`); `ScoringFunc` gains `SqrtSoftplus` (already `#[non_exhaustive]`) and `Architecture` gains `DeepSeekV4` — exhaustive matches on either outside this crate need the new arm.
- DeepSeekV4 loads locally on CPU now that the V4 builder phase has landed (the parse-phase load refusal is lifted); pipeline-parallel sharding stays refused, by the coordinator and by each shard alike.
- `--gpu` on a V4 model takes the fused CUDA engine first, falling back through per-op CUDA to CPU (all degrade, none fails the load); kept a warning rather than an error for CLI compat.
- `V4AttnConfig` gained `o_groups`/`o_lora_rank`, both `#[serde(default)]` (a missing key deserializes to `0` and fails loudly in the builder, never silently valid).
- `MlaV4Cache::new` takes the compressor/indexer geometry and the compressor decode state moved into the per-sequence cache (none shared across sequences); `InferenceContext` gained `mla_v4_cache: Option<DeepSeekV4Cache>` and is now `#[non_exhaustive]` (construct via `InferenceContext::new`, then assign fields).
- `MoeExpert` is now `#[non_exhaustive]` — construct via `MoeExpert::new(..)` (struct literals from outside the crate no longer work); `Architecture` was already `#[non_exhaustive]`.

## [0.21.0] - 2026-09-09

### Changed

- The HTTP server's own startup and load progress goes through `tracing` rather than straight to stderr, so a process embedding `llama_rs::server` can route or suppress it like every other library record.
- `PipelineExecutor::release_sequence` asks the shards concurrently. Awaiting them in a loop cost `shards * row_timeout` on a wedged cluster — minutes on eight shards — and it was spent inside `SequenceGuard::drop` on a blocking thread, stalling a served request while it still held its queue slot. Every shard is still asked (that is what stops one broken shard leaking a sequence slot on all the others), but the whole release is now bounded by one `row_timeout` regardless of shard count.

### Fixed

- The streaming chat path leaked a queue reservation whenever a client disconnected while it was still queued. `acquire_inference_slot_owned` took the reservation and then awaited the inference semaphore before any guard owned it, so axum dropping the handler future lost the slot permanently; after `max_queue_depth` such disconnects the server rejected every request until it was restarted. The guard is now built from the reservation before the await, mirroring the borrowed path that was already correct.

### Added

- Anthropic Messages API on `llama-rs-server`: `POST /v1/messages` (streaming SSE and non-streaming) and `POST /v1/messages/count_tokens`, so Claude Code can target the server via `ANTHROPIC_BASE_URL`. Prompts are rendered through the model's own GGUF Jinja chat template (minijinja) so tools, tool calls and tool results land in the model's native layout; model output is parsed incrementally for GLM `<tool_call>name<arg_key>…`, Hermes/Qwen JSON `<tool_call>`, Qwen3-Coder `<function=…>`, Kimi K2 and DeepSeek V3 tool-call markup plus `<think>` blocks, which surface as `tool_use` and `thinking` content blocks. `cache_control` is accepted (usage reports zero cache tokens); image and document blocks are replaced by a placeholder the model can read (so a Claude Code session that read an image keeps working), and Anthropic server tools return `invalid_request_error`. Prior `thinking` blocks are replayed as `reasoning_content` so GLM/Qwen keep their chain of thought across a tool loop, and tools are described in the system prompt for templates that do not lay them out themselves. A trailing assistant message is treated as an Anthropic prefill (the turn is reopened rather than closed), templates get `bos_token`/`eos_token`/`pad_token`/`unk_token` bound so Llama-2/Mistral-style templates render at all, and out-of-range `temperature`/`top_p` are rejected instead of silently producing noise.
- fix(tokenizer): the SentencePiece dummy space prefix is applied only to the first text segment of a prompt, not to every fragment an added token splits it into; non-special added tokens from a HuggingFace `tokenizer.json` are matched whole like GGUF type-4 tokens.
- fix(server): the OpenAI chat endpoints stop on the model's full end-of-turn token set (`eot`/`eom`/role markers), not just `eos`, so Llama-3/GLM/Gemma turns no longer run to `max_tokens`; the request queue uses lock-free counters so a contended lock can no longer leak a queue slot on drop. Models without a chat template fall back to the legacy hard-coded formats with tools described in the system prompt.
- Fused CUDA shard path (`ShardLayers::MlaGpu`): a `distributed` shard built with `--features cuda` now runs its layer range through `DeepSeekGpuInference` — the same fused engine a single-node `--gpu` run uses — instead of driving the CPU layer code through `CudaBackend`, which re-uploaded every weight per op and was slower than the CPU. Each sequence gets its own device KV/DSA state through the phase-4 `SequenceTable`, so multi-token prefill and pipelined sequences work on the GPU path exactly as they do on the CPU one.
- `llama-rs-server --distributed <cluster.toml>`: serve a model pipeline-parallel across gRPC shards from a persistent warm endpoint, taking the same GPU/context/DSA/streaming flags as `llama-rs run --distributed`. The cluster loads once at startup instead of on every invocation, each request gets its own shard sequence and releases it on completion, disconnect or panic, and `--max-concurrent` is clamped to the cluster's per-shard sequence cap. Hot-reload (`POST /v1/models/load`, `SIGHUP`) is refused with an explanation on a distributed server rather than silently no-op'ing.
- All three binaries (`llama-rs`, `llama-rs-server`, `llama-rs-inspect`) install a `tracing` subscriber (stderr, `warn` by default, `RUST_LOG` overrides), from one shared `llama_rs::logging::install_tracing`. Until now nothing did, so every `tracing` record the library emitted was discarded — which is why so many library warning sites were written as `eprintln!`.
- Library code no longer writes to stderr directly. `engine.rs`, `client.rs`, the CUDA/Vulkan/Metal/DX12 backends, the converter internals, the streaming store and the SafeTensors loader now emit `tracing` records an embedding process can route, filter or suppress, and the `warning: ` prefixes are gone from them since the level carries that. The `eprintln!` sites that remain are in the binaries, where they are requested output rather than log records — the `--mtp` acceptance rate, the streaming stats report, the converter's summary — and each now says so instead of citing the missing subscriber.
- A SafeTensors header claiming `data_offsets` outside the file is rejected when the header is parsed, not only when the bytes are sliced. `tensor_info` handed those offsets to callers that size buffers from them — the batched-expert path feeds the product into `Vec::with_capacity`, which aborts the process rather than returning an error — so a corrupt or hostile checkpoint could kill the process with no diagnostic. Such tensors are now dropped at open with a warning and present to callers as absent, which is how the byte-slicing accessors already treated them.
- `sinkhorn_knopp` no longer routes a non-finite input through the same silent fallback an underflowed row takes. NaN and `+inf` both compare false against the row/column floor, so a corrupt projection previously produced a matrix that satisfied every doubly-stochastic check and gave no sign the input was garbage. Non-finite scores are now detected at entry, warned about once per process, and routed uniformly. `-inf` is deliberately unaffected: `exp(-inf)` is `0.0`, which is finite and is the ordinary encoding of "never route here".

### Added

- mHC (Manifold-Constrained Hyper-Connections) block for GLM-5.3-Flash: per-token `Hpre`/`Hpost`/`Hres` coefficients from the checkpoint's fused projection, with `Hres` projected onto the doubly stochastic matrices by Sinkhorn-Knopp, plus the stream read/write/expand/collapse operations. CPU only; not yet wired into a forward pass, and therefore crate-internal (`pub(crate) mod mhc`) rather than public API until the forward path that drives it lands. The `[pre, post, res]` row split of the fused projection was measured against the real checkpoint, not assumed; `real_checkpoint_mhc_row_layout` (`#[ignore]`d, needs `GLM5_NEXT_MODEL_PATH`) re-runs that measurement over all 90 mHC blocks.
- GLM-5.3-Flash (`Glm5Next`) configuration support: architecture detection for the `glm5_next` wrapper, the per-layer KDA/full-attention schedule from `layer_types` (cross-checked against `linear_attn_config`'s redundant index lists rather than one silently overriding the other), the KDA geometry, and the mHC multi-stream residual parameters. Config only so far — the forward path lands in later phases.
- NVFP4 SafeTensors loading (NVIDIA ModelOpt / TensorRT-LLM exports: `quant_method` "modelopt", `quant_algo` "NVFP4"). A packed `U8` weight (two E2M1 values per byte) is paired with its per-group `F8_E4M3` `*.weight_scale` and scalar `*.weight_scale_2` and dequantized to BF16, on both the eager path and the streamed expert path — a streamed NVFP4 model resolves experts lazily rather than falling back to an eager BF16 expansion of the whole checkpoint. Tensors ModelOpt left unquantized load unchanged; quantization is decided per tensor from the header dtype and the companions, never from the config's `ignore` globs.
- feat(streaming): opt-in --streaming mode streams MoE expert weights from disk (phase 1: CPU + GGUF; LRU cache, budget accounting, bit-identical to resident)
- SafeTensors expert streaming (BF16, F16, F32 experts with per-expert lazy resolution; reads 2–4× larger than Q4 GGUF, GGUF quants remain recommended for streaming)
- `--streaming-requant <FORMAT>` flag to re-quantize streamed experts on load (e.g., `q8_0` reduces cache ~4× vs BF16); output is not bit-identical to resident inference.
- Learning cache: per-expert routing-heat tracking with `<model>.llrs-usage` persistence (auto-invalidates on model change). **Persistence is enabled by default when `--streaming` is used** — pass `--streaming-usage-file off` to disable.
- `--streaming-pin-budget <SIZE>` for auto-pinning hottest experts; pinning is carved OUT of the shared `--streaming-budget` (not additive to it) — total resident (pinned + LRU) never exceeds the configured budget. Requires `--streaming-cache lru`.
- `--streaming-repin <N>` for live expert re-ranking: up to N attempts per generation boundary, each either growing the pinned tier (while there's room under the pin budget) or swapping the coldest-pinned expert for a hotter unpinned one once it's full, adapting the pin tier to shifting access patterns after initial warmup. Requires `--streaming-cache lru`.
- Async prefetch loader pool for the streamed expert cache: background loader threads with a two-priority queue (on-demand fetches preempt speculative ones) and epoch-based cancellation of stale speculative loads when a new generation step begins.
- `--streaming-prefetch <off|deferred|lookahead>` flag (default `off`, no pool threads spawned). `deferred` submits a streamed-MoE layer's exact expert set to the pool right after attention during multi-token prefill, overlapping later chunk fetches with earlier chunk compute; single-token decode is unaffected. `lookahead` (**experimental**) additionally peeks layer L+1's router on layer L's output and speculatively prefetches the predicted experts, benefiting decode as well as prefill; mispredictions only warm the cache and never affect routing heat or output.
- Batch-union prefill: multi-token prefill for a streamed-MoE model now fetches one per-layer union of unique experts in budget-sized chunks instead of walking `positions × top_k` per-token fetches; engages only for streamed MoE layers on multi-token prefill, resident models and single-token decode are unchanged. Output remains bit-identical to resident inference in every prefetch mode and with batch-union active, across GGUF and SafeTensors.
- CUDA hybrid expert streaming (phase 5): with `--gpu --streaming` on a DeepSeek model (built `--features cuda`), routed experts stream NVMe → OS page cache → RAM `ExpertStore` → a budget-accounted VRAM expert cache (LRU + heat-pinned hot sub-tier, capped by `--streaming-vram-budget`) instead of being pre-uploaded onto the GPU. Uploads overlap GPU compute via a pinned-host staging ring and dedicated copy stream (3 slots × 128 MiB, constant ~384 MiB footprint; the cache itself stays pageable), with graceful fall-back to a synchronous upload path if the staging ring can't be constructed, and eviction-and-retry into the RAM tier if a VRAM upload fails under memory pressure. DeepSeek-path only; the dense core (norms, attention/MLA, router, shared experts) stays resident; streaming-off GPU inference and non-CUDA builds are unchanged. GPU is not bit-identical to CPU (unchanged) — the correctness bar for streaming is streamed-GPU == resident-GPU output.
- `--streaming-vram-budget <SIZE>` flag: VRAM cap for the CUDA hybrid expert cache (`18G`, `512M`, or a raw byte count); only used with `--gpu --streaming` on a DeepSeek model built `--features cuda`. Defaults to a conservative fixed 12 GiB if unset.
- GLM-5.2 (`GlmMoeDsaForCausalLM`, GGUF `glm_moe_dsa`/`glm-dsa`) architecture support: detected as part of the DeepSeek/MLA family and built via the DeepSeek model builder (`build_glm_model`), with a new `ModelConfig.dsa: Option<DsaConfig>` carrying the DeepSeek Sparse Attention "lightning indexer" parameters.
- GLM-5.2 DSA sparse attention wired into the forward pass (CPU): per-layer "lightning indexer" (ReLU-gated multi-head MQA scores) selects the top-`k` causal positions and MLA attends only over them. Every layer computes its own index (the GGUF carries no indexer schedule). DSA is GLM-only and opt-out via `--dsa off`; when `seq_len ≤ top_k` every position is selected and output is bit-identical to dense MLA — verified on the real GLM-5.2 Q8_0 (744B) checkpoint via expert-weight streaming. The DeepSeek/Kimi dense path is unchanged. The indexer's RoPE split and its sharing of MLA's `q_a_norm` are clean-room-inferred and oracle-blind (documented in `dsa.rs`/`deepseek.rs`), pending long-context validation.
- `--mtp` speculative decoding now works for GLM-5.2 on the CPU path (greedy decoding only): the draft block either shares the main stack's DSA selection or indexes densely over its own cache, per `DsaConfig::index_share_for_mtp_iteration`, subject to the DSA schedule and `--dsa`. Acceptance rate and draft/verify timings are reported in the run summary.
- `llama-rs convert <SOURCE> --output <FILE>` converts a SafeTensors checkpoint to (optionally split) GGUF, quantizing as it goes. SOURCE is a local directory, or an `owner/repo` id to fetch from HuggingFace. `--quantize` (default `q4_k`) sets the target for ordinary 2-D weights; routers and the MTP head are always Q8_0, 1-D tensors stay F32, and anything the block size cannot divide steps down a tier rather than aborting a multi-hour run. `--max-shard-size 4G` splits the output; `--scratch` places downloads; `--no-resume` starts over.

  The output partition is decided before any weights are read, because a split GGUF bakes `split.tensors.count` and the `-of-NNNNN` suffix into its first shard and both are validated on read. Progress is recorded in a manifest so a crash redoes at most one output shard, and a resume whose plan no longer matches is refused rather than mixing partitions. Also available as a library: `llama_rs::convert::run::{convert_directory, ConvertOptions, ConvertSummary}`.

  **Peak disk is the output plus one input shard.** A 756 GB checkpoint converts on a machine with room for ~5 GB of it: the converter reads every shard's SafeTensors header by range request without downloading any of them, plans the whole output from that, then walks the shards fetching, converting and deleting one at a time. Output shards are aligned to input shards, because a byte-cap partition can place one output shard's tensors across several inputs and would force them all to be resident; `--max-shard-size` therefore applies only to local conversion. `hub::plan_is_delete_safe` refuses a plan whose order would revisit an already-released shard, and a test observes actual residency rather than trusting the design.

- `llama-rs run MODEL --distributed cluster.toml` runs a model pipeline-parallel across gRPC shard nodes, and with `local_load = true` in the TOML each shard loads its own layer range from a copy of the checkpoint on its own disk. Nothing but a path crosses the wire: shards build their layers with the same loader a single-node run uses, so MoE experts and expert streaming (`streaming = true`, `streaming_budget_bytes`) work without the protocol understanding a single expert tensor, and the coordinator's resident footprint is the embedding, final norm and output projection -- a 744 GB checkpoint never has to fit on the node driving it. Layer assignment is balanced by bytes, not layer count, since the DeepSeek and GLM families leave their first layers dense. Verified by a two-shard pipeline matching single-node logits at every position on a real MoE GGUF, with and without streaming under eviction pressure. Library: `ModelLoader::plan_only`, `ModelPlan::partition`, `ModelLoader::build_layers`/`build_head_and_tail`, `Coordinator::setup_local`, `ShardService::LoadLocal`. DeepSeek, Kimi K2 and GLM-5.2 (MLA attention, DSA sparse attention) are carried too: a shard that loads locally derives MLA dimensions, the DSA schedule and YaRN from its own GGUF rather than from the wire, and the per-token DSA selection a `Full` layer computes travels with the hidden state to the next stage so a `Shared` layer on another node attends over it. Verified on a GLM-5.2-shaped fixture whose stage boundary falls between the `Full` and `Shared` layers. MTP speculative decoding is not available on the distributed path.
- Distributed throughput (CAI-57): shards read streamed experts with positional reads instead of faulting them through the mmap (1.6x decode on a three-node GLM-5.2 Q8_0 run); a prompt travels through the pipeline as one `[T, hidden]` pass with every stage layer-major over the rows, so a layer's experts are fetched once per prompt (2.3x prefill); `--streaming-prefetch lookahead` now works on the DeepSeek/GLM stack; and shards keep one KV cache per sequence id so several sequences pipeline through the stages at once with no lock on the coordinator (`max_sequences` in the cluster TOML, default 4, least recently used out). The forward timeout scales with the rows a request carries, capped by `max_forward_timeout_secs`. Coordinator and shards exchange a protocol version at Configure and refuse a mismatch, so a mixed-version cluster fails at setup instead of computing the wrong model. **Breaking (library):** `PipelineExecutor::new` takes the per-row timeout and its ceiling, `PipelineExecutor::forward` takes `&self` and a sequence id, `reset_kv_caches` is now `release_sequence(&self, sequence_id)`; the single-row `has_carried_selection`/`carried_selection` wire fields are gone (protocol 2). Library: `DistributedModel::release_sequence`, `InferenceContext::sequence_id`, `ClusterConfig::{max_sequences, max_forward_timeout_secs}`, `ModelError::{Distributed, SequenceEvicted}`, `distributed::{PROTOCOL_VERSION, MAX_MESSAGE_BYTES}`, `ShardServer::serve_on`, `WeightSource::read_owned`, `GgufFile::read_tensor_range`, `ShardedSafeTensors::read_tensor_range`, `deepseek::lookahead_prefetch`, `MlaKvCache::memory_usage`, `io::read_exact_at`.
- `convert --threads <N>` (and `ConvertOptions::threads`) bounds the conversion's quantization workers; the default is every core. Block encoding is now parallel across all eleven quantized target types, which previously ran on a single core while the rest of the machine idled. `quantize_model` now honours `QuantizeOptions::threads`, which had been a public field with no reader. Output is byte-identical regardless of thread count — block order is preserved, since a reordered block decodes as noise with exactly the right byte count.
- Interrupted HuggingFace downloads now resume instead of restarting. A transport failure leaves the partial file in place and the next attempt continues it with a range request, which is what makes a multi-hundred-gigabyte shard fetchable over a link that drops. Downloads are also verified against the sha256 the repository publishes for each LFS object rather than against Content-Length alone, since a stale mirror or a flipped bit produces a full-length file that passes a size check and then decodes as garbage hours into a conversion. A file that fails verification is discarded rather than kept for resumption; checks the repository does not publish are skipped, not treated as failures. This covers `llama-rs download` (the SafeTensors bundle fetch) as well as the converter's own shard fetch. New: `HfClient::download_file_verified`, `FileIntegrity`, `HfFileInfo::integrity`.
- `HfClient` now sends a bearer token when `HF_TOKEN` or `HUGGING_FACE_HUB_TOKEN` is set, honours `HF_ENDPOINT` for mirrors and proxies, and gains `download_range` for reading a byte range of a repository file without downloading the rest (the converter reads each shard's SafeTensors header that way -- a few MB instead of hundreds of GB). There was previously no auth of any kind, so a gated repository surfaced as a bare HTTP error rather than a message about tokens. A server that ignores `Range` and answers 200 with the whole body is rejected rather than accepted, since silently buffering a 5 GB shard would defeat the point.
- `SafeTensorsLoader::internal_tensor_names` and `unmapped_tensor_names` enumerate a checkpoint's tensors by GGUF name, and report the ones with no mapping so a conversion can say what it is not writing instead of silently producing a smaller model.
- Block-scaled FP8 (`F8_E4M3`) SafeTensors checkpoints now load. Each FP8 weight pairs with a `<name>.weight_scale_inv` companion holding one f32 per 128x128 tile; dequantization multiplies by the stored value and emits BF16 (lossless with respect to E4M3's 4 significant mantissa bits, where F32 would quadruple resident bytes for no recovered precision). Block geometry comes from `config.json`'s `quantization_config.weight_block_size`, defaulting to `[128, 128]`. Foreign FP8 schemes are refused by name rather than by shape: a channel-wise `<name>_scale` companion (llm-compressor / compressed-tensors, as shipped by GLM-4.5-FP8 and GLM-4.6-FP8) and a non-`fp8` `quant_method` or non-E4M3 `fmt` each produce an error naming what was found. **Expert-weight streaming is not available for FP8**: `TensorSpec` addresses a tensor as (shard, offset, len), which cannot locate the block-scale companion, so `--streaming` on an FP8 checkpoint warns and falls back to eager BF16 dequantization for the whole checkpoint.
- MTP-aware heat exclusion (streaming phase 7): the MTP draft block's streamed expert fetches now warm the cache without accumulating routing heat, so a rejected draft's experts can no longer pollute the persisted `<model>.llrs-usage` profile (and thus auto-pinning/repin) with experts the main model never committed to. New `ExpertStore::get_many_speculative`, `ExpertBank::resolve_speculative`, and `DeepSeekMoe::forward_speculative` expose the non-heat-recording fetch; committed routing is unchanged, and a speculative fetch still counts as an ordinary cache hit/miss. Covers both the fused CUDA GPU draft path and the CPU `MtpHead` draft path.

### Changed

- An architecture whose configuration llama-rs can read but whose forward path does not exist yet is now refused at load, by name and with the reason, instead of being dispatched into the nearest-looking model builder. `Glm5Next` (GLM-5.3-Flash) is the first such architecture: it shares MLA with DeepSeek, so without the refusal it reached the DeepSeek layer builder and died on a missing tensor for one of its KDA layers. The refusal is made in three places — both coordinator model-build paths and the shard's own loader — because a shard is a separate process reached over gRPC and cannot assume any particular coordinator checked first; a shard answers `InvalidArgument`, not `Internal`. New: `Architecture::unimplemented_forward_path_reason`.
- Gemma's `sliding_window_pattern` is derived from a `config.json` `layer_types` array only when the architecture resolves to a Gemma variant. The Gemma vocabulary (`sliding_attention`/`full_attention`) and the glm5_next one (`linear_attention`/`deepseek_sparse_attention`/`full_attention`) overlap on `full_attention`, so a values-only test claimed the key for an all-full-attention glm5_next checkpoint and handed every consumer an all-false window pattern — a model reported as having a sliding-window schedule in which no layer slides. The model type is the only thing that can break that tie.
- `hc_sinkhorn_iters`, `hc_mult`, and the KDA `num_heads`/`head_dim` are now bounded above as well as below, in the style of the existing DSA indexer ceilings. These are checkpoint-controlled numbers that size an allocation or a per-token loop trip count: `hc_sinkhorn_iters` in particular is the trip count of an `O(iters * n^2)` loop running per mHC block per layer per token, so a checkpoint declaring a hundred million loaded without complaint and then wedged the core serving it, holding an inference permit that was never released. `hc_eps` and `gate_lower_bound` are validated too — a non-positive or non-finite `eps` removes the division floor it exists to be, and a NaN `gate_lower_bound` compares false against every decay and so silently removes the clamp instead of setting it.

### Changed (Breaking)

- The HTTP server is now its own binary, `llama-rs-server`, and the `llama-rs serve` subcommand has been removed. Migration: `llama-rs serve <MODEL> --host H -p P` → `llama-rs-server <MODEL> --host H -p P`; flags, env vars (`RAG_DATABASE_URL`, `LLAMA_CONFIG`), and TOML config layering are unchanged. `resolve_model_path` moved from the CLI into `llama_rs::config` so both binaries share it, alongside two new helpers, `resolve_host`/`resolve_port`, that layer an `Option` CLI value over the TOML `[server]` section the same way. Config-load error handling matches the old CLI exactly: a failure falls back to `Config::default()` unless `--config`/`LLAMA_CONFIG` was passed explicitly, in which case it's still fatal. One intentional divergence: an explicit `--rag-config` that fails to load is now fatal (previously it silently degraded to a lower-precedence RAG URL) — a config file named on the command line that can't be read should not be swallowed.
- `MoeLayer.experts` and `DeepSeekMoeLayer::{new, routed_experts}` now use `ExpertBank` instead of `Vec<MoeExpert>`, so the streaming cache can back expert storage. Migration: wrap existing constructions in `ExpertBank::Resident(...)`, and read experts back out via `.as_resident()`.
- `BackendError` gained a `Streaming(String)` variant and is now `#[non_exhaustive]`. Exhaustive matches on `BackendError` outside this crate need a wildcard (`_`) arm.
- `ModelConfig` gained a `dsa: Option<DsaConfig>` field (for GLM-5.2 DSA sparse-attention config). External code constructing `ModelConfig` by struct literal must add `dsa` (or use `..Default::default()`); `Default`/deserialization paths are unaffected.
- `DsaConfig` gained an `index_share_for_mtp_iteration: bool` field. External code constructing `DsaConfig` by struct literal must add it (or use `..Default::default()`). Deserialization of previously-persisted `DsaConfig` blobs is unaffected: the field carries `#[serde(default)]`, so an absent key deserializes to `false` (the same value every existing GGUF/absent-case construction site already uses).
- `MtpHead::forward` gained three parameters: `dsa_top_k: Option<usize>`, `mtp_layer_scheduled: bool`, and `index_share_for_mtp: bool` (routing the draft block through its own scheduled indexer, a dense pass over its own cache, or a skip driven by `DsaConfig::index_share_for_mtp_iteration`). External code calling `MtpHead::forward` directly must update call sites. `DeepSeekModel::generate_mtp`'s signature is unchanged, so callers going through it are unaffected.
- `MtpStats` gained `draft_time` and `verify_time` (`std::time::Duration`) fields, reported in the `--mtp` run summary. Exhaustive destructuring of `MtpStats` outside this crate must account for the new fields; struct-literal construction is unaffected since `MtpStats` derives `Default` and can use `..Default::default()`.
- Removed the never-implemented `GpuQuantize` trait (`tensor::quant`) and the unused `EmbeddingProvider` trait (`rag::multimodal`) from the public API. Migration: none possible — neither trait had any implementors in the crate (`quantize_cpu_fallback` and `EmbeddingGenerator` are the live paths). `GpuQuantize` will be re-introduced if/when a backend implements on-device quantization.
- `HfError` gained a `DownloadError(String)` variant and is now `#[non_exhaustive]`. Exhaustive matches on `HfError` outside this crate need a wildcard (`_`) arm; in-crate matches are unaffected. Marked now rather than later because adding the variant already breaks those matches.
- `DType` gained an `FP8E4M3` variant (8-bit float, OCP E4M3FN) and is now `#[non_exhaustive]`. Exhaustive matches on `DType` outside this crate need a wildcard (`_`) arm; in-crate matches are unaffected and remain exhaustively checked. Note `block_size() == 1`, not 128: an E4M3 element carries no scale of its own, so the element stream is flat and the 128x128 tiling lives in the companion scale tensor. `is_quantized()` returns `true`.
- `SafeTensorsDtype` gained an `F8E4M3` variant and is now `#[non_exhaustive]`. Exhaustive matches outside this crate need a wildcard (`_`) arm. Both enums were marked now rather than later because this release already breaks those matches by adding a variant — deferring it would spend a second break on the next dtype. `SafeTensorsDtype::to_dtype()` still returns `None` for it, deliberately -- see the FP8 streaming note above.
- `HfConfig` gained a `quantization_config: Option<QuantizationConfig>` field. Deserialization of existing `config.json` is unaffected (`#[serde(default)]`); external struct-literal construction must add it.
- The distributed tensor wire format gained discriminant `32` for `DType::FP8E4M3`. Tags 0-31 are unchanged, so existing peers interoperate; an older peer receiving tag 32 fails loudly with `unknown dtype discriminant: 32` rather than misreading the tensor.
- `ModelSource::try_load_tensor` now returns `ModelResult<Option<Tensor>>` instead of `Option<Tensor>`. `Ok(None)` still means the tensor is absent; `Err` means it is present but could not be decoded. Previously both collapsed to `None`, so a damaged FP8 block-scale companion silently changed model topology -- a DSA indexer probe degraded the layer to dense attention, and a broken `attn_q_a` surfaced as a `MissingTensor` for a tensor the checkpoint plainly had. Migration: add `?` at call sites, or `.unwrap()`/match if the caller cannot propagate.
- `SafeTensorsLoader::set_streaming` now returns `ModelResult<()>`. It refuses when streaming was requested for an FP8 checkpoint whose eager BF16 fallback would exceed available RAM, rather than silently discarding `--streaming-budget` and being OOM-killed mid-load.
- The distributed wire format REFUSES discriminant `32` (`DType::FP8E4M3`) on receive. Nothing in this crate produces an FP8 tensor -- the loader emits BF16 -- and no op can execute one, so accepting it would materialise a tensor that fails later and further away. Encode still assigns the tag; the round-trip is deliberately one-way.
- `GpuTensor::from_bytes` now validates its `dtype` like `GpuTensor::alloc` does, instead of storing whatever it was handed.
- FP8 checkpoints declaring `quant_method` absent, or declaring FP8 with no `weight_block_size` (per-tensor AutoFP8-style scaling), are now refused with an error naming the actual scheme. Previously the first passed unchecked and the second defaulted to `[128, 128]` and died later blaming GLM's compressed-tensors, a different vendor. A non-FP8 `quantization_config` on a checkpoint with no FP8 tensors is no longer an error at all.
- Next release must be `0.21.0` (SemVer major-equivalent bump per the 0.x breaking-change convention above).

### Changed

- `llama-rs-server --gpu` is now honoured. `ServerConfig::use_gpu` was read but never set from anything except the flag, so `[model] gpu = true` in the config file was silently discarded and a coordinator configured for GPU came up on CPU; the binary now ORs the two, and the distributed load ORs `ServerConfig::use_gpu` with the already-merged engine config rather than overwriting it. `LLAMA_GPU` is still honoured on top of both, so existing deployments are unchanged.
- `--max-concurrent` on a locally loaded model is clamped to 1, loudly. A local model holds one KV cache, shared and reset whenever a request starts at position 0, so a second concurrent request wiped the first one's cache mid-generation and the first kept decoding against an empty one with no error. A distributed server is clamped to the cluster TOML's `max_sequences` less one slot: a finished request's admission slot is released a moment before its shard-side sequence is, and the spare slot stops the next request admitted from evicting a sequence that is still generating.
- The expert-streaming and DSA flags are refused rather than silently discarded when `llama-rs-server` serves a model locally, since only the `--distributed` path goes through `Engine::load`, which reads them. `--streaming-io-threads`, `--streaming-cache`, `--streaming-prefetch` and `--streaming-usage-file` are now refused alongside the six that already were, and `--dsa` is named only when `--dsa off` was actually typed. Documented in `llama-rs-server(1)`.
- `PipelineExecutor::release_sequence` asks every shard even after one fails, bounds each call with a client-side timeout the way `forward` does, and returns one error naming each shard that refused or timed out. It used to `?` out on the first failure, leaving the remaining shards holding a `max_sequences` slot until LRU eviction reclaimed it -- once per served request, since `SequenceGuard::drop` runs it -- and its only deadline was a `grpc-timeout` header a wedged shard never reads.
- `Engine` carries the cluster's `max_sequences` out of the `ClusterConfig` it already parsed (`EngineParts::cluster_max_sequences`), instead of the server re-reading the cluster TOML to find it. The second read could fail on its own, and the fallback was to serve with no concurrency clamp at all.
- The server's request-queue counters are `AtomicUsize` rather than `Mutex<usize>`. `Drop` cannot await, so the guards decremented through `try_lock` and skipped the decrement outright on contention -- a lost decrement that never came back, ratcheting the observed queue depth upward until every request got a 429 for the life of the process. Reachable as soon as `max_concurrent` stopped being hardcoded to 1.
- `llama-rs-server` runs on a multi-thread tokio runtime. A distributed load and every forward it later serves bridge into async through `block_in_place`, which panics on a current-thread runtime.
- A 429 from the server now states the queue depth it was refused against instead of a bare "request queue is full", and the distributed hot-reload refusal (`POST /v1/models/load`, `SIGHUP`) no longer puts the cluster TOML's path in the response body -- the endpoint is unauthenticated and the path is deployment layout. It is logged server-side instead.
- `ServerConfig` and `AppState` are `#[non_exhaustive]`, and `ServerConfig` implements `Default`. Both grow a field whenever the server grows a knob. Migration: build a `ServerConfig` from `ServerConfig::default()` and assign the fields you need; get an `AppState` from `build_app_state`.

### Fixed

- A CUDA shard whose layer range fell entirely inside a run of GLM-5.2 `Shared` layers dropped the DSA selection instead of inheriting it. Such a range carries no lightning indexer, so the fused engine held no DSA state at all; every layer therefore attended DENSELY and, worse, the stage returned no carried selection, so every downstream stage went dense too — a sparse model quietly computed as a dense one, with plausible output and no error, on any partition that put a stage boundary inside the `Shared` run. The engine now builds a selection-carrying DSA state for that case: its layers attend sparsely over the upstream stage's indices (arXiv 2603.12201 §3, matching the CPU path's treatment of a `Shared` layer) and hand them on unchanged.
- A fused CUDA shard whose forward failed partway left the sequence's KV cache inconsistent with the position it reported. Rows are written chunk by chunk and layer by layer while the reported position only advances on success, so a retry rewrote the early positions and left the later ones holding the aborted attempt's keys — degraded output, no error. A cache whose forward did not complete (including one that panicked) is now poisoned, and the shard answers `aborted` for it rather than continuing; the sequence recovers by restarting at position 0 or after a `Reset`.
- A distributed shard could be left permanently unable to admit new sequences. The per-sequence cache was built BEFORE the LRU victim was evicted, so a shard sized for exactly `max_sequences` device cache sets needed `max_sequences + 1` to exist at once in order to rotate: the allocation for one past the cap failed, the victim was never evicted because eviction sat downstream of a successful build, and every later sequence failed the same way. Eviction now happens first. The trade is documented and asserted: a build that fails after the eviction loses the victim as well as the arrival, and the slot it frees is what lets the client's retry succeed.
- `GPU dispatch: 0 hits, N cpu fallbacks` in the run summary of a cluster run read as "the GPU is doing nothing" when every shard was in fact running its layers on its GPU. The counters are the coordinator's own, and in a distributed run the coordinator only does the embedding, final norm and LM head. The line now names whose numbers it is printing when a cluster is configured; the single-node message is unchanged.
- `llama-rs-server --ctx-len N` applies to a locally served model, not only to a cluster. The flag is documented as the length the cluster is set up with, and a local server could only be given one through `[generation].max_context_len`; both now feed the same `ServerConfig::max_context_len`, the flag winning, so a large-context checkpoint can be served with a smaller KV cache without a config file.
- Distributed pipeline inference silently computed a different model than the one loaded, in ten separate ways, all in the dense path. The coordinator emitted a fixed seven tensor kinds and dropped everything else without a word -- Qwen3's per-head Q/K norms (QK-norm silently off), a `LayerNorm` flattened to its weight (silently an `RMSNorm`, bias gone), dense-FFN biases, `use_gelu` (SiLU instead), `use_parallel_residual`, per-layer RoPE overrides, and thirteen `Attention` behaviour fields (a sliding-window layer rebuilt as full attention, a softcap lost, partial RoPE rotating the wrong dimensions). The coordinator now refuses any layer the wire cannot carry faithfully, naming what it cannot carry, and the shard refuses any tensor it cannot place. Separately: manual layer assignments were validated by sum only, so two shards both assigned `0..16` of a 32-layer model passed and half the model never ran; a retried `LoadLayers` appended a second copy of every layer; and the coordinator discarded the shard's reported layer count, so a short load passed setup.
- Q4_K and Q5_K **quantization** (the write path) packed the split 6-bit scales for groups 4-7 with the two halves exchanged, so half of every super-block's scales and mins came back bit-scrambled. Measured relative RMSE on Gaussian weights was 78% for Q4_K; it is now 7.8%, which is the theoretical floor for round-to-nearest affine 4-bit. Reading existing K-quant GGUFs was never affected -- the decoder was correct and is unchanged -- but every Q4_K/Q5_K file this crate *wrote* was badly degraded.
- Q3_K quantization computed its super-block scale as `1.0f32.max(amax / 32.0)`, a divide-by-zero guard written as a floor. Real weights have `amax` around 0.1, so the scale was pinned at 1.0, every group scale rounded to zero, and blocks dequantized to all zeros (100% relative error). Now 22%, in line with 3 bits.
- Q6_K quantization derived `d` as `amax / 16`, which landed each group's i8 scale near 0.5 and discarded almost all of the scale range -- 6-bit Q6_K measured *worse* than 5-bit Q5_K. Now 2.0%, correctly the best of the K-quants.
- The K-quant round-trip tests asserted an ABSOLUTE RMSE bound against a linear ramp (`rmse < 4.5` on data with RMS 7.4, i.e. ~60% error tolerated), so all three bugs above passed them. The Q3_K/Q4_K/Q5_K ramp tests are deleted (they passed under every mutation reverting the fixes above); Q6_K's per-element bound is now scaled to the block peak. New tests assert relative RMSE against a Gaussian across weight magnitudes, that error decreases monotonically with bit width, that the scale divisors use the integer range they were chosen for, that a quiet block degrades rather than dequantizing to zeros, and that K-quant tensors survive the serialized byte form the converter writes.

  **Compatibility note:** any Q3_K/Q4_K/Q5_K/Q6_K GGUF produced by llama-rs's own quantizer (`llama-rs quantize` / `quantize_model`) at version ≤ 0.20.0 carries the degraded weights described above and should be re-quantized with this release. Such files load and run normally — they are not corrupt, just badly quantized — so there is no error to notice and nothing stamped in the GGUF metadata to detect them by; re-quantize any you still rely on. Q3_K is the severe case: affected tensors are all zeros, not merely noisy. GGUFs produced by any other tool and only *read* by llama-rs are unaffected — the decoder was always correct and is unchanged.

- Split GGUF `split.no` is now read and written 0-indexed, per the GGUF convention that real multi-shard exports use. This unblocks loading every real-world split GGUF (previously rejected as an out-of-range shard slot), including the GLM-5.2 Q8_0 17-shard set. **Compatibility note:** multi-shard GGUFs written by llama-rs ≤ 0.20.0 used a 1-indexed `split.no` and will now fail shard-slot validation; re-split them with this release (single-file GGUFs are unaffected).
- Loading a model whose config declares MTP heads but whose `nextn` block is incomplete (e.g. GLM-5.2's `blk.78`, which ships `eh_proj`/`enorm`/`hnorm`/`shared_head_norm` but reuses the main `token_embd`/`lm_head`) no longer aborts the entire load with `MissingTensor`; it degrades to no-MTP with a warning.

## [0.20.0] - 2026-07-12

### Added

- DeepSeek GGUF loading: `deepseek2.*` metadata parsing (`yarn_log_multiplier` → mscale, `expert_gating_func=2` → sigmoid/`noaux_tc`), internal names canonicalized to GGUF spellings so one builder serves both SafeTensors and GGUF, block-aligned quantized expert slicing. V2-Lite Q4_K_M greedy output is token-identical to the bf16 SafeTensors baseline.
- MTP (multi-token prediction) speculative decoding: loads the V3 nextn head from SafeTensors (GGUF drops it); greedy speculative loop with sampler-consistent verification and cache truncation on rejection. `--mtp` output is byte-identical to plain greedy; GigaChat3-10B-bf16 measured at 60% acceptance.
- GPU matmul dispatch for DeepSeek (stage 1): named-weight upload/dispatch runs every DeepSeek matmul on CUDA with CPU orchestration. RTX 4090 / V2-Lite Q4_K_M: ~2.1x decode speedup over CPU, exact CPU/GPU parity.
- Fused full-GPU DeepSeek forward (stage 2): `DeepSeekGpuInference` keeps activations resident on device across all layers, with new `mla_rope_write`/`mla_attn` kernels for the split K/V head-dim MLA attention. RTX 4090 / V2-Lite Q4_K_M: ~8.8s vs 21.4s CPU for a 96-token greedy decode (2.4x), token-identical output.
- Split GGUF (multi-shard) load and write support: `GgufFile::open` transparently merges `model-00001-of-00005.gguf`-style shard sets (any single shard path or the containing directory), with per-shard `split.no`/`split.count` metadata cross-validated against expected shard slots. `GgufBuilder::write_to_file_split` adds opt-in split-file writing, wired into `quantize_model` via `QuantizeOptions.max_shard_bytes`. Clean-room, derived from the GGUF format's documented split convention.

### Fixed

- Newer `deepseek2` GGUF conversions (Kimi-VL-A3B and similar) failed to load with `MissingTensor("blk.0.attn_kv_b.weight")` and a wrong config parse before that. Fixed by preferring `*_mla`-suffixed key/value length metadata when present (older conversions carry no `*_mla` keys and fall back unchanged), and by reassembling pre-split `attn_k_b`/`attn_v_b` tensors into the single fused `attn_kv_b.weight` the forward pass expects. Validated on Kimi-VL-A3B-Instruct Q4_K_M with token-identical CPU/GPU output.

### Changed

- `cargo clippy --all-targets` is now clean (previously only `lib`/`bins` were checked); cleared 96 accumulated findings across examples, benches, and test modules, including two examples that no longer compiled after the stage-2 GPU forward changed `GpuOnlyInference::from_model`'s signature. No behavior changes.

## [0.19.0] - 2026-07-06

### Added

- DeepSeek V2 and V3 / R1 architecture support (SafeTensors, CPU): MLA attention with a dedicated KV cache (K and V head dims differ), YaRN RoPE, and DeepSeek MoE routing — V2's softmax/greedy and V3's aux-loss-free sigmoid + `noaux_tc` with per-expert correction bias, top-k weight normalization, and routed scaling. Validated end-to-end against deepseek-v2-lite and Moonlight-16B-A3B (`DeepseekV3ForCausalLM`); layer-0 hidden states match the reference implementation to 6+ decimals. Convention note pinned empirically: DeepSeek MLA rope dims are stored interleaved — rotation pairs `(2i, 2i+1)`.
- Kimi K2.5 / Kimi-VL wrapper-architecture support: outer `model_type` detection with `text_config` descent and `language_model.` tensor-prefix mapping. Validated end-to-end with Kimi-VL-A3B-Instruct (same wrapper, tokenizer, and routing as K2.5 at runnable scale); full K2.5 (1T params) is config-parse-validated.
- TikToken tokenizer support (`tiktoken.model` rank-greedy byte-level BPE) for the Moonshot family, byte-exact against the reference tokenizer. Adds the `fancy-regex` dependency for the family's split pattern.
- Moonshot chat template (`<|im_middle|>` style) and `generation_config.json` EOS override — instruct models that stop on turn markers rather than the tokenizer EOS now stop correctly.

### Fixed

- SafeTensors loading kept every tensor as F32, doubling resident memory for bf16 checkpoints (a 30 GB model needed ~63 GB and was OOM-killed). 2D half-precision weights now stay native end-to-end; `MoeExpert::forward` routes non-F32 dtypes through the half-capable fused matmul path.
- HF tokenizer.json handling: byte-level BPE declared only in the decoder is now detected; the pipeline encode path applies the GPT-2 byte→unicode mapping (previously space-carrying tokens fell apart into character tokens); BOS/EOS resolve from `tokenizer_config.json` instead of name heuristics.

## [0.18.0] - 2026-07-05

### Added

- Mamba2 (state space duality) architecture support, CPU and CUDA. `Architecture::Mamba2` previously fell through to the Mamba1 loader and failed on every real checkpoint. The new implementation (designed clean-room from the SSD paper plus GGUF inspection) covers the per-head scalar decay `exp(dt*A)`, grouped B/C with `ssm.group_count`, dt taken directly from the input projection with a per-head bias, and a gated RMSNorm with per-group statistics (`ssm_norm` is stored `[d_inner/g, g]`). On CUDA the whole layer runs on GPU via three new kernels (`mamba2_conv1d_silu`, `mamba2_recurrent`, `mamba2_group_norm`). Verified end-to-end on state-spaces mamba2-2.7b (Q5_K), whiff-mamba2-50M (bf16), and Codestral Mamba 7B (Q4_0, group_count=8) with token-exact CPU/CUDA parity on x86_64 (RTX 4090) and aarch64 (DGX Spark GB10). GGUF note: `ssm.time_step_rank` holds the head count for mamba2; `head_dim = inner_size / n_heads`.

### Fixed

- BF16/F16 GGUF weights failed at inference with `DTypeMismatch: expected F32, got BF16` — `Linear::forward` routed all non-quantized dtypes to the F32-only `vec_mat`. Half-precision weights now go through the fused `vec_mat_q` path, which already supported them.

## [0.17.1] - 2026-07-01

### Changed

- README: note that model support is scoped by consumer-hardware development — we don't have enterprise-grade GPUs to validate against, so models too large for something like a DGX Spark are currently out of reach for us to support.

## [0.17.0] - 2026-06-16

### Added

- Correct Gemma 4 GGUF inference on both CPU and CUDA backends. Verified end-to-end against the `yuxinlu1/gemma-4-12B-coder-fable5-composer2.5-v1-GGUF` (Q8_0) model: greedy generation produces coherent output matching the CPU reference. Multiple architecture details had to be wired up: per-layer `head_count_kv` (8-head SWA layers / 1-head global), V tied to K for global layers (`attention_k_eq_v` — no `attn_v` shipped in the GGUF), attention softmax scale fixed at 1.0 (per-head QK-RMSNorm sets the dot-product magnitude — the conventional `1/sqrt(head_dim)` is wrong here), the 4-norm sandwich (`pre_attention_norm`, `post_attention_norm`, `pre_ffw_norm`, `post_ffw_norm`) with `layer_output_scale`, `sqrt(hidden)` embedding scale, GeGLU (`gelu_pytorch_tanh`) FFN, and dual RoPE (NeoX, base 10000 for SWA / 1e6 for global).

### Changed

- Forward-port the CUDA backend to `cudarc` 0.19 (the bump that v0.16.1 claimed but had been reverted to 0.12 during the Gemma 4 work because the 0.19 API change left the backend uncompilable). The 0.19 API split required:
  - `CudaDevice` → `CudaContext` + `CudaStream` (memory ops and kernel launches now hang off the stream).
  - `load_ptx` + `get_func` → `load_module` + `load_function` (returns `Result`, not `Option`).
  - `LaunchAsync::launch` → `stream.launch_builder().arg()…launch()` gated behind the `PushKernelArg` trait.
  - A `launch_kernel!` macro in `src/backend/cuda/mod.rs` wraps all 47 launch sites — binds each argument to a `let` (fixes E0716: the builder borrows `.arg()` operands until `.launch()`, so scalar temporaries like `&(n as i32)` were dropped mid-borrow), pulls `PushKernelArg` into scope, and discards the `Result<Option<…>>` the builder returns.
  - Stream memory ops use the non-deprecated methods (`clone_htod` / `clone_dtoh` / `memcpy_*`); `CudaSlice::len()` is now inherent so the `DeviceSlice` import is gone.
  - CUDA build clean on DGX Spark (Grace-Blackwell, aarch64, CUDA 13).

### Fixed

- GPU path: 4-norm sandwich + `layer_output_scale` were not applied in the CUDA serial-residual path (only CPU had them), producing garbled output on Gemma 4. Added an intermediate hidden-size scratch buffer and the `post_ffw_norm` upload.
- GPU path: KV cache was sized by a scalar `num_kv_heads`, so all 40 SWA layers received 1-head caches and attention silently read garbage. KV cache is now sized per-layer from the parsed `head_count_kv` array.
- GPU path: embedding scale (`sqrt(hidden)`) was missing — Gemma 4's residual entered the stack ~62× too small. RMSNorm scale-invariance hid the bug until later layers diverged.
- GPU path: FFN was hardcoded to SiLU; Gemma 4 uses GeGLU with `gelu_pytorch_tanh`. Both halves of the gated MLP now use the tanh-approximated GELU.

## [0.16.1] - 2026-05-19

### Changed

- Dependency sweep to latest stable. Major-version bumps: `thiserror` 1→2, `rand` 0.8→0.10, `rand_distr` 0.4→0.6, `reqwest` 0.12→0.13 (rustls feature renamed; now uses `rustls` + `webpki-roots`), `axum` 0.7→0.8, `tower-http` 0.5→0.6, `indicatif` 0.17→0.18, `directories` 5→6, `clap_mangen` 0.2→0.3, `sha2` 0.10→0.11, `sha1` 0.10→0.11, `toml` 0.8→1.1, `prost` 0.13→0.14, `tonic` 0.12→0.14 (codegen moved to new `tonic-prost-build` build dep + `tonic-prost` runtime dep), `rusqlite` 0.31→0.39, `cudarc` 0.12→0.19, `metal` 0.28→0.33, `windows` 0.58→0.62. Cargo.lock refreshed to pull latest patch versions for everything else.

### Fixed

- `rand` 0.10 migration: `StdRng::from_entropy()` → `StdRng::from_rng(&mut rand::rng())`, `rng.gen()` / `gen_range()` → `rng.random()` / `random_range()` via the new `RngExt` trait (`src/sampling/mod.rs`, `src/rag/sqlite_store.rs`, `src/model/turboquant/rotation.rs`).
- `tonic-build` 0.14 split: `configure()` moved from `tonic-build` to the new `tonic-prost-build` crate; `build.rs` updated.
- Examples and integration tests now pass the `skip_kv: bool` argument added to `TransformerLayer::forward` (`examples/trace_full_forward.rs`, `examples/trace_all_layers.rs`, `examples/compare_hidden_states.rs`, `tests/hidden_state_test.rs`).

### Removed

- Unused `bincode` dependency dropped. (`bincode` 3.0 ships a deliberate `compile_error!` placeholder; the crate was never referenced from `src/`.)

## [0.16.0] - 2026-05-19

### Added

- `council` feature: orchestrated multi-round debate across N network-connected agents (`council/agent.rs`, `council/grpc_agent.rs`, `council/http_agent.rs`), with a synthesizer that produces a single final answer. Pulls in `distributed`, `server`, `client`, and `huggingface` as transitive dependencies; new `council-e2e` feature for end-to-end tests.
- `llama-rs-inspect` diagnostics subcommands — `list-profiles`, `diff-profile`, `generate-profile` — and a new `src/diagnostics/` module for identifying where unfamiliar GGUF/SafeTensors models diverge from supported architectures. 64 unit tests + 7 CLI smoke tests.
- `llama-rs chat --api-key <KEY>` (env `LLAMA_API_KEY`): bearer-token auth on the remote chat client. Required when the server is fronted by an auth proxy (e.g. nginx). The `/health` probe and both streaming and non-streaming POSTs to `/v1/chat/completions` carry `Authorization: Bearer <KEY>`. Default behavior unchanged when unset.

## [0.15.1] - 2026-04-21

### Fixed

- Gated DeltaNet GQA head expansion now tiles Q/K (`[h0..h15, h0..h15]`) instead of interleaving (`[h0,h0,h1,h1,…]`); v-head `v` pairs with k-head `v % num_k_heads`. Fresh-zero state masked the mismatch at position 0, but every subsequent position compounded the error and hidden states collapsed to noise within a few generated tokens. Qwen 3.6 35B-A3B and Qwen3Next now produce coherent output.
- `post_attention_norm` is treated as the FFN norm when no dedicated `ffn_norm` tensor is present (Qwen3.5/3.6 MoE convention), applied post-residual. Previously it was always wired into the Gemma-style pre-residual slot, which starved the FFN of normalized input.
- Combined `ssm_ba` projection now parses `[all_beta, all_alpha]` in flat v-head order, matching the tiled head expansion.

## [0.12.0] - 2026-03-05

### Added

- IQ quantization formats: IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL, TQ1_0, TQ2_0
- GGUF quantization writing — CLI `quantize` subcommand and public `GgufWriter::quantize_tensor` API
- GPU-side quantization kernels for Q8_0, Q4_K, Q6_K on CUDA, Vulkan, Metal, and DX12
- RAG incremental re-indexing with content hashing and change detection
- RAG chunking strategies: recursive character, Markdown, sliding window, sentence, paragraph splitters
- RAG multi-modal embedding support with content type detection (text, image, table, code)
- SQLite vector store alternative with built-in KNN and pure-Rust HNSW index for single-node setups
- Distributed automatic model sharding based on available VRAM per node
- Distributed fault tolerance with health checks, failure detection, and node recovery
- Distributed load balancing across heterogeneous hardware with latency-based rebalancing
- Multi-node tensor parallelism with AllReduce collective communication
- HuggingFace `tokenizer.json` compatibility — BPE, Unigram (Viterbi), and WordPiece model types
- Tokenizer pipeline components: normalizers (NFC, NFKC, Lowercase, Strip, etc.), pre-tokenizers (Whitespace, ByteLevel, Metaspace, etc.), post-processors (TemplateProcessing, BertProcessing)
- `cargo bench` coverage for all quantization formats (legacy, K-quant, IQ)
- Integration test suite with embedded GGUF test model (no external dependencies)
- CI matrix covering all feature flag combinations
- Flamegraph-based profiling guide (`docs/PROFILING.md`)
- SIMD AXPY primitive (`axpy_f32`) with AVX2, AVX-512, and NEON backends
- SIMD fused SiLU*multiply kernel (`silu_mul_inplace`) for FFN hot path

### Changed

- KV cache `attention_cached` rewritten with SIMD dot products, SIMD softmax, SIMD AXPY, and rayon parallel heads
- KV cache `shift_left` uses `copy_within` (single `memmove` per head) instead of element-wise copy
- KV cache `reset` no longer zeroes cache data — only resets the position counter
- `FeedForward::forward` fuses SiLU and multiply into a single pass, eliminating 2 intermediate tensors per layer
- `Linear::forward` bias addition is now in-place, eliminating temp tensor allocation and copy
- `TransformerLayer::forward` residual connections are in-place, eliminating 3 tensor allocations per layer
- CI workflow uses environment variables for matrix inputs to address command injection warnings

## [0.11.0] - 2026-03-04

### Added

- GPU `matmul` shaders (tiled shared-memory) for Metal, DX12, and Vulkan backends
- GPU `matvec` shaders (row-parallel) for Metal, DX12, and Vulkan backends
- GPU dequantization shaders for Q8_0, Q4_K, Q6_K formats across Metal, DX12, and Vulkan
- GPU `vec_mat_q` and `matvec_q` (2-pass: dequant + matop) for Metal, DX12, and Vulkan
- GPU `attention` and `attention_cached` shaders with online softmax, GQA, and causal masking for Metal, DX12, and Vulkan
- CUDA fully on-GPU attention pipeline (QK norm, partial RoPE, attention gating kernels)
- CUDA batched inference kernels (batched RoPE, KV cache update, linear projections)
- CUDA Flash Attention kernel with O(head_dim) shared memory and online softmax
- CUDA FP16 compute path (f32↔f16 conversion, vec_mat_f16, element-wise ops, rms_norm_f16)

### Changed

- Metal, DX12, Vulkan: all operations now execute on GPU — no CPU fallbacks remain
- GPU softmax dispatches all tensor sizes (removed small-tensor CPU threshold)
- GPU RoPE supports all configurations (relaxed shape constraints)
- CUDA `attention_cached` replaced with Flash Attention for O(n) memory usage

## [0.10.0] - 2026-03-04

### Added

- Full GPU-resident inference engine (`gpu_only.rs`) with 100% GPU execution for all layer types
- New CUDA kernels for DeltaNet, fused RMS norm, and dequantization
- CPU backend SIMD improvements for attention and matrix operations

### Changed

- MoE routing and expert dispatch improvements
- Model loader updates for Qwen3Next compatibility

### Removed

- Legacy CUDA inference engines (`fast_inference.rs`, `gpu_inference.rs`, `gpu_model.rs`, `gpu_ops.rs`)
- Legacy GPU inference examples (`fast_gpu.rs`, `gpu_inference.rs`)

## [0.9.0] - 2026-03-03

### Added

- Qwen3-Coder-Next architecture support (QK norm, partial RoPE, attention gating)
- SSM/DeltaNet recurrent layer implementation
- Qwen3 Mixture-of-Experts (MoE) support
- CUDA hybrid model support for mixed attention/recurrent architectures

### Fixed

- GPT-2 tokenizer byte-level decode for special tokens

## [0.8.0] - 2026-02-17

### Added

- Distributed pipeline-parallel inference via gRPC
- Quantized GPU weight storage for reduced VRAM usage
- `max_context_len` cap for CUDA inference
- `ChatEngine::chat_with_prefix` for assistant response prefilling

### Changed

- GPU-resident inference with `GpuModelWrapper` for reduced host-device transfers

### Fixed

- CUDA fused RMS norm kernel to process full hidden vector
- CUDA GQA-safe RoPE kernel with num_kv_heads guard
- ChatEngine prefill: batch all prompt tokens in single forward pass

## [0.6.1] - 2026-02-14

### Fixed

- CUDA backend `select_gpu_backend` variable naming

### Changed

- Updated README and AGENTS.md for v0.6.0

## [0.6.0] - 2026-02-13

### Added

- RAG support with PostgreSQL/pgvector vector store
- Hybrid search with tsvector and RRF (Reciprocal Rank Fusion)
- HNSW and IVFFlat index support
- Pipelined batch inserts with transaction batching
- Metadata filtering DSL for RAG searches
- Document reranking for retrieved chunks
- Real embedding generation via loaded LLM models
- Upsert and health check for `RagStore`
- TOML config file support for RAG
- RAG/Knowledge Base endpoints for HTTP server (AWS Bedrock-style API)
- Metal GPU backend for macOS / Apple Silicon
- DirectX 12 GPU backend for Windows
- GitHub Actions CI workflow for cross-platform testing

### Fixed

- DX12 GELU numerical stability (exp-based instead of tanh)
- DX12 RoPE readwrite buffer handling
- RAG search query bugs

## [0.5.2] - 2026-02-08

### Added

- Remote chat client and ARM64 server deployment
- TOML configuration file support for all CLI arguments
- High-level Engine API

### Changed

- Transferred project ownership to Lexmata LLC
- Gated `clap` behind `cli` feature flag

### Fixed

- Server chat template detection (use model-detected template instead of hardcoded Llama 2 format)
- CUDA GPU backend compilation errors and warnings

## [0.2.4] - 2026-02-03

### Fixed

- SentencePiece tokenization for SPM models

## [0.2.3] - 2026-02-03

### Fixed

- GPT-2 tokenizer decoding for newlines and tabs

## [0.2.2] - 2026-02-03

### Fixed

- Clippy lints and code cleanup

## [0.2.1] - 2026-02-03

### Fixed

- ARM64 implementations for `has_avx2`/`has_avx512` feature detection

## [0.2.0] - 2026-02-03

### Added

- GGUF file format reader with memory-mapped file support
- Core tensor type with storage, dtype, and quantization blocks (Q2_K through Q8_0)
- BPE tokenizer loaded from GGUF metadata
- LLaMA model architecture with KV cache inference
- CPU backend with SIMD optimizations (AVX2, AVX-512, NEON)
- CUDA backend infrastructure with RoPE, attention, and quantized kernels
- HuggingFace Hub integration for model downloads
- Qwen2 model support
- Support for tied embeddings (weight tying)
- RoPE type support (Normal and NeoX) for multi-model compatibility
- Benchmark suite with criterion

[0.12.0]: https://github.com/Lexmata/llama-rs/compare/v0.11.0...v0.12.0
[0.11.0]: https://github.com/Lexmata/llama-rs/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/Lexmata/llama-rs/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/Lexmata/llama-rs/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/Lexmata/llama-rs/compare/v0.6.1...v0.8.0
[0.6.1]: https://github.com/Lexmata/llama-rs/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/Lexmata/llama-rs/compare/v0.5.2...v0.6.0
[0.5.2]: https://github.com/Lexmata/llama-rs/compare/v0.2.4...v0.5.2
[0.2.4]: https://github.com/Lexmata/llama-rs/compare/v0.2.3...v0.2.4
[0.2.3]: https://github.com/Lexmata/llama-rs/compare/v0.2.2...v0.2.3
[0.2.2]: https://github.com/Lexmata/llama-rs/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/Lexmata/llama-rs/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/Lexmata/llama-rs/releases/tag/v0.2.0
