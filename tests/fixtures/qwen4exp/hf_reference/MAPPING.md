# HF `Qwen4ExpForCausalLM` -> llama-rs GGUF mapping (tiny fixture)

`make_hf_gguf.py` emits `model_hf.gguf` from `model.safetensors` (the HF
reference produced by `make_hf_reference.py`). This is the clean-room oracle
for Phase 6 Task 1. All 111 HF state-dict keys are consumed; the script fails
loudly on any key it does not map.

## Conventions

* HF `nn.Linear` weight is `[out, in]` row-major; GGUF stores
  `[ne0=in, ne1=out]` with `ne0` contiguous, so the bytes are unchanged and
  only the declared dims are swapped. The `gguf` writer serialises
  `reversed(array.shape)`, so passing the HF-native array yields the GGUF dims.
* HF `Qwen4ExpTextRMSNorm` computes `x_hat * (1 + weight)` (weight starts at
  zero); the port's `RMSNorm` computes `x_hat * weight`, so those gammas are
  stored as `1 + weight`. `RMSNormGated` (`linear_attn.norm`) multiplies
  `weight` directly and is stored as-is.
* `A_log` -> `ssm_a = -exp(A_log)` (the port folds `-exp` into the decay).
* The fused expert tensor and the fused indexer tensor are split.
* The GatedDeltaNet uses 6 value heads over 2 key heads (`linear_num_value_heads`
  = 6, `linear_num_key_heads` = 2, `kv_ratio` = 3), so the fixture exercises the
  reference's `repeat_interleave(kv_ratio, dim=head)` Q/K expansion — the real
  Qwen3.8-Flash-Next checkpoint has `ssm.time_step_rank` 48 over `ssm.group_count`
  16, also a ratio of 3.

## Metadata (`qwen4exp.*`)

| GGUF key | value | source |
|---|---|---|
| `vocab_size` / `embedding_length` / `block_count` / `context_length` | 32 / 16 / 4 / 64 | config |
| `attention.head_count` / `head_count_kv` | 4 / 2 | config |
| `attention.key_length` / `value_length` | 4 / 4 | `head_dim` |
| `attention.layer_norm_rms_epsilon` | 1e-6 | `rms_norm_eps` |
| `rope.freq_base` / `rope.dimension_count` | 10000 / 4 | `rope_theta`, `head_dim * partial_rotary_factor` |
| `rope.dimension_sections` | [1,1,1,1] | fixture (text-only M-RoPE is standard RoPE) |
| `hyper_connection.count` / `low_rank` | 3 / 4 | `hc_count` / `hc_lowrank` |
| `attention.indexer.head_count` / `key_length` / `top_k` | 2 / 4 / 4 | `indexer_n_heads` / `indexer_head_dim` / `indexer_budget` |
| `attention.compress_ratios` | [0,0,0,2] | `indexer_compress_ratio` on QSA layers |
| `attention.recurrent_layers` | [1,1,1,0] | `layer_types == linear_attention` |
| `full_attention_interval` | 4 | config default |
| `expert_count` / `expert_used_count` | 3 / 1 | `num_experts` / `num_experts_per_tok` |
| `expert_feed_forward_length` / `expert_shared_feed_forward_length` | 6 / 5 | `moe_intermediate_size` / `shared_expert_intermediate_size` |
| `expert_weights_norm` | true | `norm_topk_prob` |
| `ssm.conv_kernel` | 2 | `linear_conv_kernel_dim` |
| `ssm.inner_size` | 24 | `linear_num_value_heads * linear_value_head_dim` |
| `ssm.state_size` | 2 | `linear_key_head_dim` |
| `ssm.time_step_rank` | 6 | `linear_num_value_heads` |
| `ssm.group_count` | 2 | `linear_num_key_heads` |
| `ple.layers` | [2] | `ple_layer_ids` (one-indexed 3) |
| `ple.ngram_size` / `heads_per_ngram` / `conv_kernel` / `eos_token_id` | 3 / 1 / 2 / 2 | config |
| `embedding_length_per_layer_input` | 8 | `ngram_embedding.shape[1]` (row width) |
| `ple.layer_multipliers` / `head_offsets` / `head_vocab_sizes` | int64 buffers | `ple_embedding.*` |

`tokenizer.ggml.model`/`tokens` are added so `Engine::load` can build a
tokenizer; they are inert to `ModelLoader`.

## Tensors

| HF key | GGUF name | note |
|---|---|---|
| `model.embed_tokens.weight` | `token_embd.weight` | `[H, V]` |
| `lm_head.weight` | `output.weight` | `[H, V]` |
| `model.hyper_connection_mixer.hc_norm.weight` | `output_hc_norm.weight` | `1+w`, `[48]` |
| `model.hyper_connection_mixer.input_mix_weight_down.weight` | `output_hc_down.weight` | `[48,4]` |
| `model.hyper_connection_mixer.input_mix_weight_up.weight` | `output_hc_up.weight` | `[4,48]` |
| `model.layers.N.attn_hyper_connection.{hc_norm,input_mix_weight_down,input_mix_weight_up,block_inject_weight}.weight` | `blk.N.hc_attn_{norm,down,up,inject}.weight` | `1+w` for norm |
| `model.layers.N.mlp_hyper_connection.*` | `blk.N.hc_ffn_{norm,down,up,inject}.weight` | `1+w` for norm |
| `model.layers.N.mlp.gate.weight` | `blk.N.ffn_gate_inp.weight` | `[H, E]` |
| `model.layers.N.mlp.experts.gate_up_proj` | `blk.N.ffn_gate_exps.weight` + `ffn_up_exps.weight` | rows `[0:F]` gate, `[F:2F]` up |
| `model.layers.N.mlp.experts.down_proj` | `blk.N.ffn_down_exps.weight` | `[F,H,E]` |
| `model.layers.N.mlp.shared_expert.{gate,up,down}_proj.weight` | `blk.N.ffn_{gate,up,down}_shexp.weight` | |
| `model.layers.N.mlp.shared_expert_gate.weight` | `blk.N.ffn_gate_inp_shexp.weight` | `[H]` |
| `linear_attn.in_proj_qkv.weight` | `blk.N.attn_qkv.weight` | q+k+v concatenated |
| `linear_attn.in_proj_z.weight` | `blk.N.attn_gate.weight` | |
| `linear_attn.in_proj_b.weight` | `blk.N.ssm_beta.weight` | |
| `linear_attn.in_proj_a.weight` | `blk.N.ssm_alpha.weight` | |
| `linear_attn.conv1d.weight` | `blk.N.ssm_conv1d.weight` | `(C,1,K)` -> `[K,C]` |
| `linear_attn.A_log` | `blk.N.ssm_a` | `-exp(A_log)` |
| `linear_attn.dt_bias` | `blk.N.ssm_dt.bias` | |
| `linear_attn.norm.weight` | `blk.N.ssm_norm.weight` | `RMSNormGated`: stored as-is |
| `linear_attn.out_proj.weight` | `blk.N.ssm_out.weight` | |
| `self_attn.q_proj.weight` | `blk.N.attn_q.weight` | `[q|gate]` per head |
| `self_attn.{k,v}_proj.weight` | `blk.N.attn_{k,v}.weight` | |
| `self_attn.o_proj.weight` | `blk.N.attn_output.weight` | |
| `self_attn.{q,k}_norm.weight` | `blk.N.attn_{q,k}_norm.weight` | `1+w` |
| `self_attn.indexer.index_qk_proj.weight` | `blk.N.indexer.q_proj.weight` + `k_proj.weight` | q rows `[0:8]`, k rows `[8:12]` |
| `self_attn.indexer.{q,k}_layernorm.weight` | `blk.N.indexer.{q,k}_norm.weight` | `1+w` |
| `ple.key_proj.weight` | `blk.N.ple_key.weight` | |
| `ple.value_proj.weight` | `blk.N.ple_value.weight` | |
| `ple.{norm_key,norm_query,norm_conv}.weight` | `blk.N.ple_norm_{key,query,conv}.weight` | `1+w` |
| `ple.conv1d.weight` | `blk.N.ple_conv1d.weight` | `(C,1,K)` -> `[K,C]` |
| `ple.ple_embedding.ngram_embedding.weight` | `per_layer_token_embd.weight` | `[row_width, rows]` |
| `ple.ple_embedding.{layer_multipliers,ngram_heads_offsets,ngram_heads_vocab_sizes}` | metadata | int64; **not** float32 |
