"""Clean-room HF reference oracle for the qwen4_exp Rust port.

Builds a *tiny* Qwen4-Exp text model entirely from a local config with
random weights (fixed seed, no hub download), runs the fixture's probe
sequences, and writes:

    config.json       - the exact Qwen4ExpTextConfig used
    model.safetensors - the random-initialised state dict
    reference.json    - logits + per-layer intermediates for each probe,
                        plus the greedy decode of the [1, 2, 3] prompt

Run on spark1 with the reference venv:

    ~/hfref/bin/python -W ignore make_hf_reference.py

The tiny geometry deliberately mirrors the committed Rust fixture
(`write_qwen4exp_model_gguf` in src/model/qwen4exp.rs): 4 layers, hidden 16,
hc_count 3, n_head 4 / n_kv 2, head_dim 4, 3 experts (ff 6 / shared 5),
PLE on layer index 2 (one-indexed 3), QSA on layer index 3 with compress
ratio 2, vocab 32. The probe prompts match `manifest.txt`.

Determinism: the model is rebuilt from `config.json` + `model.safetensors`
with the same code path, so the recorded tensors are reproducible.
"""

import json
import os
import time

import torch
from safetensors.torch import load_file, save_file
from transformers import Qwen4ExpForCausalLM, Qwen4ExpTextConfig

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 0
DTYPE = torch.float32

# ------------------------------------------------------------------ tiny config
# Mirrors the Rust fixture geometry. See `NOTES` for the fields that cannot be
# shrunk further and the HF-specific escaping of the grouped-MM alignment rule.
CONFIG_KWARGS = dict(
    vocab_size=32,
    hidden_size=16,
    num_hidden_layers=4,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=4,
    max_position_embeddings=64,
    rms_norm_eps=1e-6,
    hidden_act="silu",
    # GatedDeltaNet (linear attention, layers 0-2)
    linear_conv_kernel_dim=2,
    linear_key_head_dim=2,
    linear_value_head_dim=4,
    linear_num_key_heads=2,
    linear_num_value_heads=6,
    # MoE (3 experts, top-1)
    moe_intermediate_size=6,
    shared_expert_intermediate_size=5,
    num_experts=3,
    num_experts_per_tok=1,
    # hyper-connections: hc_count > 1 is enforced by validate_architecture()
    hc_count=3,
    hc_lowrank=4,
    # Per-Layer Embedding (PLE): the real n-gram table is ~45B params; here
    # ngram_heads = (ngram_size-1)*heads_per_ngram = 2 and the vocabulary base
    # is 8, so the table is a handful of rows. ple_embed_dim defaults to
    # hidden_size and must be divisible by ngram_heads (16 % 2 == 0).
    ple_layer_ids=[3],  # one-indexed; layer index 2, a linear_attention layer
    ple_conv_kernel_size=2,
    ngram_size=3,
    heads_per_ngram=1,
    # The published Qwen3.8-Flash-Next config.json sets this explicitly;
    # HF would otherwise fall back to hidden_act (silu). The Rust port hard-
    # codes the GDN output gate to sigmoid for qwen4exp, so the oracle must
    # reflect the real checkpoint value, not the class default.
    output_gate_type="sigmoid",
    ngram_vocab_size_base=8,
    make_ngram_vocab_size_divisible_by=1,
    seed=1234,
    split_ngram_parts=1,
    # special tokens: eos_token_id is required whenever PLE is enabled
    bos_token_id=1,
    eos_token_id=2,
    pad_token_id=0,
    # RoPE: rope_parameters is required; rotary_emb reads rope_type/rope_theta
    rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
    tie_word_embeddings=False,
    # QSA indexer: all five fields are required together, kv_heads must be 1,
    # budget % compress_ratio == 0, and rotary_dim <= indexer_head_dim.
    indexer_n_heads=2,
    indexer_kv_heads=1,
    indexer_head_dim=4,
    indexer_budget=4,
    indexer_compress_ratio=2,
)

# Probe prompts (the same five sequences the port's fixture tests use).
PROBE_SEQUENCES = [
    [1, 2, 3],
    [1, 2, 3, 4],
    [5, 6, 7, 8],
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    [20, 21, 22, 23, 24, 25, 26],
]

NOTES = {
    "hc_count": "must be > 1 (validate_architecture)",
    "num_experts_per_tok": "must be in [1, num_experts]",
    "moe_intermediate_size": "must be > 0, but the default fp32 grouped-MM "
    "expert kernel needs 16-byte-aligned strides (intermediate % 4 == 0). "
    "This script sets config._experts_implementation='eager' to escape that "
    "and match the Rust fixture's ff_exp=6.",
    "ple_embed_dim": "defaults to hidden_size; must be divisible by "
    "(ngram_size-1)*heads_per_ngram",
    "eos_token_id": "must be set when ple_layer_ids is non-empty",
    "rope_parameters": "required, rotary_emb reads rope_type/rope_theta",
    "indexer_*": "all five required together once any is set; kv_heads must be 1; "
    "budget % compress_ratio == 0; rotary_dim <= indexer_head_dim",
    "layer_types": "derived: linear_attention, except every 4th layer which is "
    "qwen_sparse_attention (full_attention_interval=4)",
}


def build_model():
    config = Qwen4ExpTextConfig(**CONFIG_KWARGS)
    # Escape the grouped-MM stride rule so ff_exp=6 instantiates/forwards.
    config._experts_implementation = "eager"
    torch.manual_seed(SEED)
    model = Qwen4ExpForCausalLM(config)
    model.eval()
    return config, model


def _nested(t):
    return t.detach().to(torch.float32).tolist()


@torch.no_grad()
def run_probe(model, ids):
    """Full-sequence forward, capturing per-layer tensors via hooks."""
    captured = {}
    handles = []

    def hook(name):
        def fn(_mod, _inp, out):
            if isinstance(out, tuple):
                out = out[0]
            captured[name] = out.detach().to(torch.float32)
        return fn

    handles.append(model.model.embed_tokens.register_forward_hook(hook("embed_tokens")))
    names = ["embed_tokens"]
    for i, layer in enumerate(model.model.layers):
        handles.append(layer.register_forward_hook(hook(f"layer_{i}_out")))
        names.append(f"layer_{i}_out")
        if layer.ple is not None:
            handles.append(layer.ple.register_forward_hook(hook(f"layer_{i}_ple")))
            names.append(f"layer_{i}_ple")
        # GatedResidual returns a tuple; the hook keeps out[0] (the mixed input).
        handles.append(
            layer.attn_hyper_connection.register_forward_hook(hook(f"layer_{i}_hc_attn"))
        )
        names.append(f"layer_{i}_hc_attn")
        handles.append(layer.mlp_hyper_connection.register_forward_hook(hook(f"layer_{i}_hc_ffn")))
        names.append(f"layer_{i}_hc_ffn")
        mixer = getattr(layer, "linear_attn", None)
        if mixer is None:
            mixer = layer.self_attn
        # self_attn returns (attn_output, attn_weights); the hook keeps out[0].
        handles.append(mixer.register_forward_hook(hook(f"layer_{i}_mixer_out")))
        names.append(f"layer_{i}_mixer_out")
    handles.append(model.model.hyper_connection_mixer.register_forward_hook(hook("mixer_out")))
    names.append("mixer_out")

    out = model(input_ids=ids, use_cache=False, output_hidden_states=True)
    for h in handles:
        h.remove()

    result = {
        "input_ids": ids[0].tolist(),
        "logits_shape": list(out.logits.shape),
        "logits": _nested(out.logits),
        "model_output_hidden_states": [_nested(h) for h in out.hidden_states],
    }
    for name in names:
        t = captured[name]
        result[name] = {"shape": list(t.shape), "values": _nested(t)}
    return result


@torch.no_grad()
def run_incremental(model, ids):
    """Token-by-token decode with a cache; validates the stateful path."""
    steps = []
    past = None
    for t in range(ids.shape[1]):
        out = model(input_ids=ids[:, t : t + 1], past_key_values=past, use_cache=True)
        past = out.past_key_values
        steps.append(_nested(out.logits[:, -1, :]))
    return {"input_ids": ids[0].tolist(), "step_logits": steps}


@torch.no_grad()
def run_greedy(model, prompt, n_tokens):
    """Greedy decode from `prompt` for `n_tokens` steps.

    Uses an explicit first-maximum argmax, matching the Rust port's tie-break
    (`>` scan). A full forward per step keeps it independent of the cache
    implementation, which the incremental path already exercises.
    """
    ids = torch.tensor([prompt], dtype=torch.long)
    tokens = []
    for _ in range(n_tokens):
        logits = model(input_ids=ids, use_cache=False).logits[0, -1]
        nxt = max(range(logits.shape[-1]), key=lambda i: logits[i].item())
        tokens.append(nxt)
        ids = torch.cat([ids, torch.tensor([[nxt]], dtype=torch.long)], dim=1)
    return {"prompt": list(prompt), "tokens": tokens}


def main():
    t0 = time.time()
    config, model = build_model()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"tiny qwen4_exp_text: {n_params} params, layer_types={config.layer_types}")

    with open(os.path.join(HERE, "config.json"), "w") as f:
        json.dump(config.to_dict(), f, indent=2, sort_keys=True)

    state = {k: v.contiguous() for k, v in model.state_dict().items()}
    save_file(state, os.path.join(HERE, "model.safetensors"), metadata={"format": "pt"})

    probes = []
    for seq in PROBE_SEQUENCES:
        ids = torch.tensor([seq], dtype=torch.long)
        rec = run_probe(model, ids)
        rec["incremental"] = run_incremental(model, ids)
        probes.append(rec)

    reference = {
        "model_type": config.model_type,
        "seed": SEED,
        "num_parameters": n_params,
        "config_kwargs": CONFIG_KWARGS,
        "experts_implementation": config._experts_implementation,
        "notes": NOTES,
        "greedy": run_greedy(model, [1, 2, 3], 32),
        "probes": probes,
    }
    with open(os.path.join(HERE, "reference.json"), "w") as f:
        json.dump(reference, f, indent=2)

    # Rebuild-and-reload sanity: the oracle must be reproducible from disk.
    _, model2 = build_model()
    model2.load_state_dict(load_file(os.path.join(HERE, "model.safetensors")))
    model2.eval()
    ids = torch.tensor([PROBE_SEQUENCES[0]], dtype=torch.long)
    with torch.no_grad():
        ref = model(ids, use_cache=False).logits
        got = model2(ids, use_cache=False).logits
    print("reload max|diff| =", (ref - got).abs().max().item())

    print("wrote:", os.path.join(HERE, "config.json"))
    print("wrote:", os.path.join(HERE, "model.safetensors"))
    print("wrote:", os.path.join(HERE, "reference.json"))
    print("logits shape:", probes[0]["logits_shape"], "first row:", probes[0]["logits"][0][0])
    print(f"wall clock: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
