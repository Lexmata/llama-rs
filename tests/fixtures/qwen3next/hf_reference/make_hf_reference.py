"""Clean-room HF reference oracle for Qwen3Next SafeTensors loading.

Builds a *tiny* `Qwen3NextForCausalLM` from a local config with seeded random
weights (no hub download), runs a few probe prompts, and writes:

    config.json       - the exact Qwen3NextConfig used
    model.safetensors - the random-initialised state dict in the published
                        hub layout (one `mlp.experts.{E}.{gate,up,down}_proj`
                        tensor per expert, as Qwen/Qwen3-Coder-Next ships)
    fused_experts/    - the same weights as transformers 5 saves them
                        (`mlp.experts.gate_up_proj` / `mlp.experts.down_proj`)
    bf16/             - the fused layout rounded to bfloat16 (the published
                        checkpoint's dtype), with its own reference.json:
                        HF's every-position logits for the rounded weights
    reference.json    - every-position logits, per-layer outputs, incremental
                        (cached) decode logits and a greedy decode

Run from this directory with a venv that has torch + transformers:

    python -W ignore make_hf_reference.py

Every parameter is perturbed with seeded noise after HF's own init, so the
zero-initialised (1 + w) norm gammas, `A_log` and `dt_bias` all carry
non-trivial values and a missed element transform cannot hide behind a
zero/one default.

Geometry: 4 layers (full_attention_interval=4 -> layers 0-2 Gated DeltaNet,
layer 3 gated full attention), hidden 16, 4 query heads / 2 KV heads,
head_dim 8 with partial_rotary_factor 0.5 (4 rotated + 4 pass-through dims,
so a rotate-first vs rotate-last mix-up is visible), DeltaNet 2 key heads x 4
/ 6 value heads x 6 (kv_ratio 3), 4 experts of width 6 (2F = 12 != hidden 16)
top-2 plus a gated shared expert of width 8. The DeltaNet and expert dims are asymmetric so a
swapped key/value, head-count/ratio or gate_up axis cannot cancel out.
"""

import json
import os
import time

import torch
from safetensors.torch import load_file, save_file
from transformers import Qwen3NextConfig, Qwen3NextForCausalLM

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 0
NOISE = 0.2

CONFIG_KWARGS = dict(
    vocab_size=32,
    hidden_size=16,
    intermediate_size=24,
    num_hidden_layers=4,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=8,
    partial_rotary_factor=0.5,
    rope_theta=10000.0,
    max_position_embeddings=64,
    rms_norm_eps=1e-6,
    hidden_act="silu",
    full_attention_interval=4,
    linear_conv_kernel_dim=4,
    linear_key_head_dim=4,
    linear_value_head_dim=6,
    linear_num_key_heads=2,
    linear_num_value_heads=6,
    decoder_sparse_step=1,
    moe_intermediate_size=6,
    shared_expert_intermediate_size=8,
    num_experts=4,
    num_experts_per_tok=2,
    norm_topk_prob=True,
    mlp_only_layers=[],
    tie_word_embeddings=False,
    bos_token_id=1,
    eos_token_id=2,
    pad_token_id=0,
)

PROBE_SEQUENCES = [
    [1, 2, 3],
    [5, 6, 7, 8],
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    [20, 21, 22, 23, 24, 25, 26],
]


def build_model():
    config = Qwen3NextConfig(**CONFIG_KWARGS)
    if hasattr(config, "_experts_implementation"):
        config._experts_implementation = "eager"
    torch.manual_seed(SEED)
    model = Qwen3NextForCausalLM(config).to(torch.float32)
    gen = torch.Generator().manual_seed(SEED + 1)
    with torch.no_grad():
        for _, p in sorted(model.named_parameters()):
            p.add_(NOISE * torch.randn(p.shape, generator=gen, dtype=p.dtype))
    model.eval()
    return config, model


def to_hub_layout(state, ff):
    """Split transformers 5's fused expert tensors into the per-expert names
    the published checkpoints use. `gate_up_proj` is `[E, 2F, H]` with the
    gate rows first; `down_proj` is `[E, H, F]`."""
    out = {}
    for k, v in state.items():
        if k.endswith(".mlp.experts.gate_up_proj"):
            stem = k[: -len("gate_up_proj")]
            for e in range(v.shape[0]):
                out[f"{stem}{e}.gate_proj.weight"] = v[e, :ff].contiguous()
                out[f"{stem}{e}.up_proj.weight"] = v[e, ff:].contiguous()
        elif k.endswith(".mlp.experts.down_proj"):
            stem = k[: -len("down_proj")]
            for e in range(v.shape[0]):
                out[f"{stem}{e}.down_proj.weight"] = v[e].contiguous()
        else:
            out[k] = v
    return out


def _nested(t):
    return t.detach().to(torch.float32).tolist()


@torch.no_grad()
def run_probe(model, ids):
    captured = {}
    handles = []

    def hook(name):
        def fn(_mod, _inp, out):
            if isinstance(out, tuple):
                out = out[0]
            captured[name] = out.detach().to(torch.float32)

        return fn

    names = []
    for i, layer in enumerate(model.model.layers):
        mixer = getattr(layer, "linear_attn", None)
        if mixer is None:
            mixer = layer.self_attn
        handles.append(mixer.register_forward_hook(hook(f"layer_{i}_mixer_out")))
        names.append(f"layer_{i}_mixer_out")
        handles.append(layer.mlp.register_forward_hook(hook(f"layer_{i}_ffn_out")))
        names.append(f"layer_{i}_ffn_out")
        handles.append(layer.register_forward_hook(hook(f"layer_{i}_out")))
        names.append(f"layer_{i}_out")

    out = model(input_ids=ids, use_cache=False)
    for h in handles:
        h.remove()

    result = {
        "input_ids": ids[0].tolist(),
        "logits_shape": list(out.logits.shape),
        "logits": _nested(out.logits[0]),
    }
    for name in names:
        t = captured[name]
        result[name] = {"shape": list(t.shape), "values": _nested(t)}
    return result


@torch.no_grad()
def run_incremental(model, ids):
    steps = []
    past = None
    for t in range(ids.shape[1]):
        out = model(input_ids=ids[:, t : t + 1], past_key_values=past, use_cache=True)
        past = out.past_key_values
        steps.append(_nested(out.logits[0, -1, :]))
    return steps


@torch.no_grad()
def run_greedy(model, prompt, n_tokens):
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
    print(f"tiny qwen3_next: {n_params} params, layer_types={config.layer_types}")

    with open(os.path.join(HERE, "config.json"), "w") as f:
        json.dump(config.to_dict(), f, indent=2, sort_keys=True)

    state = {k: v.contiguous() for k, v in model.state_dict().items()}
    fused_dir = os.path.join(HERE, "fused_experts")
    os.makedirs(fused_dir, exist_ok=True)
    save_file(state, os.path.join(fused_dir, "model.safetensors"), metadata={"format": "pt"})
    with open(os.path.join(fused_dir, "config.json"), "w") as f:
        json.dump(config.to_dict(), f, indent=2, sort_keys=True)
    save_file(
        to_hub_layout(state, config.moe_intermediate_size),
        os.path.join(HERE, "model.safetensors"),
        metadata={"format": "pt"},
    )

    probes = []
    for seq in PROBE_SEQUENCES:
        ids = torch.tensor([seq], dtype=torch.long)
        rec = run_probe(model, ids)
        rec["incremental_logits"] = run_incremental(model, ids)
        probes.append(rec)

    reference = {
        "model_type": config.model_type,
        "seed": SEED,
        "noise": NOISE,
        "num_parameters": n_params,
        "config_kwargs": CONFIG_KWARGS,
        "greedy": run_greedy(model, [1, 2, 3], 16),
        "probes": probes,
    }
    with open(os.path.join(HERE, "reference.json"), "w") as f:
        json.dump(reference, f)

    # BF16: the 2-byte row gather, the bf16 element transforms and bf16
    # fused-expert streaming. HF runs the bf16-rounded weights in f32, which
    # is what the port computes from a bf16 file.
    bf16_dir = os.path.join(HERE, "bf16")
    os.makedirs(bf16_dir, exist_ok=True)
    bf16_state = {k: v.to(torch.bfloat16).contiguous() for k, v in state.items()}
    save_file(bf16_state, os.path.join(bf16_dir, "model.safetensors"), metadata={"format": "pt"})
    with open(os.path.join(bf16_dir, "config.json"), "w") as f:
        json.dump(config.to_dict(), f, indent=2, sort_keys=True)
    _, rounded = build_model()
    rounded.load_state_dict({k: v.to(torch.float32) for k, v in bf16_state.items()})
    rounded.eval()
    with torch.no_grad():
        bf16_probes = [
            {
                "input_ids": seq,
                "logits": _nested(
                    rounded(input_ids=torch.tensor([seq]), use_cache=False).logits[0]
                ),
            }
            for seq in PROBE_SEQUENCES
        ]
    with open(os.path.join(bf16_dir, "reference.json"), "w") as f:
        json.dump({"probes": bf16_probes}, f)

    _, model2 = build_model()
    model2.load_state_dict(load_file(os.path.join(HERE, "fused_experts", "model.safetensors")))
    model2.eval()
    ids = torch.tensor([PROBE_SEQUENCES[0]], dtype=torch.long)
    with torch.no_grad():
        ref = model(ids, use_cache=False).logits
        got = model2(ids, use_cache=False).logits
    print("reload max|diff| =", (ref - got).abs().max().item())
    print(f"wall clock: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
