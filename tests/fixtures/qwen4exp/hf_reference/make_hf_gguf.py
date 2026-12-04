"""Emit a llama-rs-loadable GGUF from the tiny HF qwen4_exp reference.

Clean-room oracle emitter: the only reference is the HuggingFace
`transformers` Qwen4Exp implementation, its state dict (model.safetensors)
and the llama-rs loader's tensor/metadata contract (read from the Rust
source, not from any inference engine).

Route: the `gguf` Python package writes the file directly. This is preferred
over a Rust `GgufBuilder` test helper because it keeps the HF->GGUF name/dim
mapping in one auditable Python table next to the reference weights, and the
resulting file is tiny (~65 KiB) so it is committed and the Rust test needs
no Python at test time.

Usage (on spark1):
    ~/hfref/bin/python make_hf_gguf.py
writes model_hf.gguf alongside this script.

Key transforms the mapping applies (full table in MAPPING.md):
  * HF `nn.Linear` weights are [out, in] row-major; GGUF tensors are
    [ne0=in, ne1=out] with ne0 contiguous, so the *bytes are unchanged* and
    only the declared dims are swapped (`raw_shape=[in, out]`).
  * HF `Qwen4ExpTextRMSNorm` computes `x_hat * (1 + weight)` (weight is
    initialised to zero); the port's `RMSNorm` computes `x_hat * weight`, so
    every such gamma is stored as `1 + weight`. `RMSNormGated`
    (`linear_attn.norm`) multiplies `weight` directly and is stored as-is.
  * `A_log` -> `ssm_a = -exp(A_log)` (the port folds the `-exp` into the
    recurrence decay).
  * the fused `experts.gate_up_proj` is split into `ffn_gate_exps`/`ffn_up_exps`
    (rows `[0:F]` gate, `[F:2F]` up), and `indexer.index_qk_proj` into
    `indexer.q_proj`/`indexer.k_proj`.
"""

import json
import os
import sys

import numpy as np
from gguf import GGUFWriter
from gguf.constants import GGUFValueType
from safetensors.torch import load_file

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "model_hf.gguf")

cfg = json.load(open(os.path.join(HERE, "config.json")))
# Keep the stored dtype: the PLE hash multipliers are int64 and must not be
# routed through float32 (that loses ~9 decimal digits and corrupts the hash).
sd = {k: v.contiguous().numpy() for k, v in load_file(os.path.join(HERE, "model.safetensors")).items()}
seen = set()

# ---- geometry ---------------------------------------------------------------
H = cfg["hidden_size"]
VOCAB = cfg["vocab_size"]
NL = cfg["num_hidden_layers"]
NH = cfg["num_attention_heads"]
NKV = cfg["num_key_value_heads"]
HD = cfg["head_dim"]
HC = cfg["hc_count"]
HC_LR = cfg["hc_lowrank"]
N_EXP = cfg["num_experts"]
USED = cfg["num_experts_per_tok"]
FF = cfg["moe_intermediate_size"]
FF_SHEXP = cfg["shared_expert_intermediate_size"]
HC_DIM = H * HC
# linear attention (Gated DeltaNet)
K_HEAD = cfg["linear_key_head_dim"]
V_HEAD = cfg["linear_value_head_dim"]
NK = cfg["linear_num_key_heads"]
NV = cfg["linear_num_value_heads"]
CONV = cfg["linear_conv_kernel_dim"]
D_INNER = V_HEAD * NV
QKV_DIM = 2 * K_HEAD * NK + D_INNER
IDX_NH = cfg["indexer_n_heads"]
IDX_KV = cfg["indexer_kv_heads"]
IDX_HD = cfg["indexer_head_dim"]
IDX_TOPK = cfg["indexer_budget"]
NGRAM = cfg["ngram_size"]
H_PER_NGRAM = cfg["heads_per_ngram"]
N_HEADS = (NGRAM - 1) * H_PER_NGRAM
EOS = cfg["eos_token_id"]
if isinstance(EOS, list):
    EOS = EOS[0]
PLE_LAYERS = [i for i in range(NL) if (i + 1) in cfg["ple_layer_ids"]]
ROW_WIDTH = (cfg["ple_embed_dim"] or H) // N_HEADS
ROPE_DIMS = int(HD * cfg["rope_parameters"].get("partial_rotary_factor", 1.0))

w = GGUFWriter(OUT, arch="qwen4exp")


# ---- metadata helpers -------------------------------------------------------
def u32(key, val):
    w.add_key_value(key, int(val), GGUFValueType.UINT32)


def i32(key, val):
    w.add_key_value(key, int(val), GGUFValueType.INT32)


def f32(key, val):
    w.add_key_value(key, float(val), GGUFValueType.FLOAT32)


def arr(key, vals, t):
    w.add_key_value(key, [int(v) for v in vals], GGUFValueType.ARRAY, t)


def u32_arr(key, vals):
    arr(key, vals, GGUFValueType.UINT32)


def u64_arr(key, vals):
    arr(key, vals, GGUFValueType.UINT64)


def i32_arr(key, vals):
    arr(key, vals, GGUFValueType.INT32)


# ---- tensor helpers ---------------------------------------------------------
def take(name):
    seen.add(name)
    return sd[name]


def add(name, arr_, dims):
    # `dims` is the GGUF `[ne0, ne1, ...]` shape (ne0 contiguous). The gguf
    # writer serialises `reversed(tensor.shape)`, and the HF array is already
    # row-major with the *last* axis contiguous, so passing the HF-native array
    # unchanged yields exactly `dims` in the file -- asserted here so a mapping
    # with the wrong axis order fails at emit time.
    a = np.ascontiguousarray(arr_, dtype=np.float32)
    assert a.size == int(np.prod(dims)), (name, a.shape, dims)
    assert list(a.shape) == list(dims)[::-1], (name, a.shape, dims)
    w.add_tensor(name, a)


def lin(name, hf_name, in_f, out_f):
    """HF nn.Linear(in_f, out_f) weight [out_f, in_f] -> GGUF [in_f, out_f]."""
    wt = take(hf_name)
    assert wt.shape == (out_f, in_f), (hf_name, wt.shape, (out_f, in_f))
    add(name, wt, [in_f, out_f])


def gamma(name, hf_name, n):
    """Qwen4ExpTextRMSNorm gamma: HF stores (w) with forward x*(1+w)."""
    wt = take(hf_name)
    assert wt.shape == (n,), (hf_name, wt.shape)
    add(name, 1.0 + wt, [n])


# ---- metadata ---------------------------------------------------------------
arch = "qwen4exp."
u32(arch + "vocab_size", VOCAB)
u32(arch + "embedding_length", H)
u32(arch + "block_count", NL)
u32(arch + "context_length", cfg["max_position_embeddings"])
u32(arch + "attention.head_count", NH)
u32(arch + "attention.head_count_kv", NKV)
u32(arch + "attention.key_length", HD)
u32(arch + "attention.value_length", HD)
f32(arch + "attention.layer_norm_rms_epsilon", cfg["rms_norm_eps"])
f32(arch + "rope.freq_base", cfg["rope_parameters"]["rope_theta"])
u32(arch + "rope.dimension_count", ROPE_DIMS)
i32_arr(arch + "rope.dimension_sections", [1, 1, 1, 1])
u32(arch + "hyper_connection.count", HC)
u32(arch + "hyper_connection.low_rank", HC_LR)
u32(arch + "attention.indexer.head_count", IDX_NH)
u32(arch + "attention.indexer.key_length", IDX_HD)
u32(arch + "attention.indexer.top_k", IDX_TOPK)
u32_arr(arch + "attention.compress_ratios", [0 if t == "linear_attention" else cfg["indexer_compress_ratio"] for t in cfg["layer_types"]])
u32_arr(arch + "attention.recurrent_layers", [1 if t == "linear_attention" else 0 for t in cfg["layer_types"]])
u32(arch + "full_attention_interval", 4)
u32(arch + "expert_count", N_EXP)
u32(arch + "expert_used_count", USED)
u32(arch + "expert_feed_forward_length", FF)
u32(arch + "expert_shared_feed_forward_length", FF_SHEXP)
u32(arch + "ssm.conv_kernel", CONV)
u32(arch + "ssm.inner_size", D_INNER)
u32(arch + "ssm.state_size", K_HEAD)
u32(arch + "ssm.time_step_rank", NV)
u32(arch + "ssm.group_count", NK)
u32_arr(arch + "ple.layers", PLE_LAYERS)
u32(arch + "ple.ngram_size", NGRAM)
u32(arch + "ple.heads_per_ngram", H_PER_NGRAM)
u32(arch + "ple.conv_kernel", cfg["ple_conv_kernel_size"])
u32(arch + "ple.eos_token_id", EOS)
u32(arch + "embedding_length_per_layer_input", ROW_WIDTH)
if cfg["norm_topk_prob"]:
    w.add_key_value(arch + "expert_weights_norm", True, GGUFValueType.BOOL)

# PLE hash constants: stored on the first PLE layer's embedding module.
ple_prefix = f"model.layers.{PLE_LAYERS[0]}.ple.ple_embedding"
u64_arr(arch + "ple.layer_multipliers", take(ple_prefix + ".layer_multipliers"))
u64_arr(arch + "ple.head_offsets", take(ple_prefix + ".ngram_heads_offsets"))
u64_arr(arch + "ple.head_vocab_sizes", take(ple_prefix + ".ngram_heads_vocab_sizes"))

w.add_key_value("tokenizer.ggml.model", "llama", GGUFValueType.STRING)
w.add_key_value("tokenizer.ggml.tokens", [f"<tok{i}>" for i in range(VOCAB)], GGUFValueType.ARRAY, GGUFValueType.STRING)

# ---- head -------------------------------------------------------------------
lin("token_embd.weight", "model.embed_tokens.weight", H, VOCAB)
lin("output.weight", "lm_head.weight", H, VOCAB)
gamma("output_hc_norm.weight", "model.hyper_connection_mixer.hc_norm.weight", HC_DIM)
lin("output_hc_down.weight", "model.hyper_connection_mixer.input_mix_weight_down.weight", HC_DIM, HC_LR)
lin("output_hc_up.weight", "model.hyper_connection_mixer.input_mix_weight_up.weight", HC_LR, HC_DIM)

# ---- layers -----------------------------------------------------------------
for il in range(NL):
    p = f"model.layers.{il}"
    for tag, hc in (("hc_attn", "attn_hyper_connection"), ("hc_ffn", "mlp_hyper_connection")):
        gamma(f"blk.{il}.{tag}_norm.weight", f"{p}.{hc}.hc_norm.weight", HC_DIM)
        lin(f"blk.{il}.{tag}_down.weight", f"{p}.{hc}.input_mix_weight_down.weight", HC_DIM, HC_LR)
        lin(f"blk.{il}.{tag}_up.weight", f"{p}.{hc}.input_mix_weight_up.weight", HC_LR, HC_DIM)
        lin(f"blk.{il}.{tag}_inject.weight", f"{p}.{hc}.block_inject_weight.weight", HC_DIM, HC)

    lin(f"blk.{il}.ffn_gate_inp.weight", f"{p}.mlp.gate.weight", H, N_EXP)
    gate_up = take(f"{p}.mlp.experts.gate_up_proj")
    assert gate_up.shape == (N_EXP, 2 * FF, H), gate_up.shape
    add(f"blk.{il}.ffn_gate_exps.weight", gate_up[:, :FF, :], [H, FF, N_EXP])
    add(f"blk.{il}.ffn_up_exps.weight", gate_up[:, FF:, :], [H, FF, N_EXP])
    down = take(f"{p}.mlp.experts.down_proj")
    assert down.shape == (N_EXP, H, FF), down.shape
    add(f"blk.{il}.ffn_down_exps.weight", down, [FF, H, N_EXP])
    lin(f"blk.{il}.ffn_gate_shexp.weight", f"{p}.mlp.shared_expert.gate_proj.weight", H, FF_SHEXP)
    lin(f"blk.{il}.ffn_up_shexp.weight", f"{p}.mlp.shared_expert.up_proj.weight", H, FF_SHEXP)
    lin(f"blk.{il}.ffn_down_shexp.weight", f"{p}.mlp.shared_expert.down_proj.weight", FF_SHEXP, H)
    sg = take(f"{p}.mlp.shared_expert_gate.weight")
    assert sg.shape == (1, H), sg.shape
    add(f"blk.{il}.ffn_gate_inp_shexp.weight", sg.reshape(H), [H])

    if cfg["layer_types"][il] == "linear_attention":
        lin(f"blk.{il}.attn_qkv.weight", f"{p}.linear_attn.in_proj_qkv.weight", H, QKV_DIM)
        lin(f"blk.{il}.attn_gate.weight", f"{p}.linear_attn.in_proj_z.weight", H, D_INNER)
        lin(f"blk.{il}.ssm_beta.weight", f"{p}.linear_attn.in_proj_b.weight", H, NV)
        lin(f"blk.{il}.ssm_alpha.weight", f"{p}.linear_attn.in_proj_a.weight", H, NV)
        conv = take(f"{p}.linear_attn.conv1d.weight")
        assert conv.shape == (QKV_DIM, 1, CONV), conv.shape
        add(f"blk.{il}.ssm_conv1d.weight", conv.reshape(QKV_DIM, CONV), [CONV, QKV_DIM])
        a_log = take(f"{p}.linear_attn.A_log")
        add(f"blk.{il}.ssm_a", -np.exp(a_log), [NV])
        dt_bias = take(f"{p}.linear_attn.dt_bias")
        add(f"blk.{il}.ssm_dt.bias", dt_bias, [NV])
        norm = take(f"{p}.linear_attn.norm.weight")  # RMSNormGated: direct weight
        add(f"blk.{il}.ssm_norm.weight", norm, [V_HEAD])
        lin(f"blk.{il}.ssm_out.weight", f"{p}.linear_attn.out_proj.weight", D_INNER, H)
    else:
        lin(f"blk.{il}.attn_q.weight", f"{p}.self_attn.q_proj.weight", H, 2 * NH * HD)
        lin(f"blk.{il}.attn_k.weight", f"{p}.self_attn.k_proj.weight", H, NKV * HD)
        lin(f"blk.{il}.attn_v.weight", f"{p}.self_attn.v_proj.weight", H, NKV * HD)
        lin(f"blk.{il}.attn_output.weight", f"{p}.self_attn.o_proj.weight", NH * HD, H)
        gamma(f"blk.{il}.attn_q_norm.weight", f"{p}.self_attn.q_norm.weight", HD)
        gamma(f"blk.{il}.attn_k_norm.weight", f"{p}.self_attn.k_norm.weight", HD)
        qk = take(f"{p}.self_attn.indexer.index_qk_proj.weight")
        assert qk.shape == (IDX_NH * IDX_HD + IDX_KV * IDX_HD, H), qk.shape
        add(f"blk.{il}.indexer.q_proj.weight", qk[: IDX_NH * IDX_HD], [H, IDX_NH * IDX_HD])
        add(f"blk.{il}.indexer.k_proj.weight", qk[IDX_NH * IDX_HD:], [H, IDX_KV * IDX_HD])
        gamma(f"blk.{il}.indexer.q_norm.weight", f"{p}.self_attn.indexer.q_layernorm.weight", IDX_HD)
        gamma(f"blk.{il}.indexer.k_norm.weight", f"{p}.self_attn.indexer.k_layernorm.weight", IDX_HD)

    if il in PLE_LAYERS:
        lin(f"blk.{il}.ple_key.weight", f"{p}.ple.key_proj.weight", cfg["ple_embed_dim"] or H, HC_DIM)
        lin(f"blk.{il}.ple_value.weight", f"{p}.ple.value_proj.weight", cfg["ple_embed_dim"] or H, H)
        gamma(f"blk.{il}.ple_norm_key.weight", f"{p}.ple.norm_key.weight", HC_DIM)
        gamma(f"blk.{il}.ple_norm_query.weight", f"{p}.ple.norm_query.weight", HC_DIM)
        gamma(f"blk.{il}.ple_norm_conv.weight", f"{p}.ple.norm_conv.weight", HC_DIM)
        conv = take(f"{p}.ple.conv1d.weight")
        assert conv.shape == (HC_DIM, 1, cfg["ple_conv_kernel_size"]), conv.shape
        add(f"blk.{il}.ple_conv1d.weight", conv.reshape(HC_DIM, cfg["ple_conv_kernel_size"]), [cfg["ple_conv_kernel_size"], HC_DIM])
        table = take(f"{p}.ple.ple_embedding.ngram_embedding.weight")
        assert table.shape[1] == ROW_WIDTH, (table.shape, ROW_WIDTH)
        add("per_layer_token_embd.weight", table, [ROW_WIDTH, table.shape[0]])

unused = sorted(set(sd) - seen)
if unused:
    print("ERROR: HF keys without a GGUF mapping:", file=sys.stderr)
    for k in unused:
        print("  ", k, sd[k].shape, file=sys.stderr)
    sys.exit(1)

w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print(f"wrote {OUT}: {len(seen)} HF tensors mapped, {os.path.getsize(OUT)} bytes")
