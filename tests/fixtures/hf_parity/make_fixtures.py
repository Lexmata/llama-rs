"""Tiny HuggingFace reference checkpoints for SafeTensors-path parity.

For each architecture, builds a 2-layer random model with transformers
(seeded, every parameter perturbed so zero/one-initialised norms carry real
values), writes `<arch>/config.json`, `<arch>/model.safetensors` (routed
experts in the per-expert hub layout) and `<arch>/reference.json` with HF's
every-position logits for an 8-token prompt.

The probes pin the RoPE pairing the SafeTensors path assigns: HF checkpoints
rotate half-split pairs (`rotate_half`), so a wrong interleaved pairing is
invisible at position 0 and wrong from position 1 on. Qwen3-MoE also pins the
transformers-5 `num_local_experts` key. Mistral, Gemma and Hunyuan v1 dense
pin the half-split pairing for the other HF families whose RoPE pairing the
SafeTensors/ONNX config path sets; Gemma also pins the zero-centred `1 + w`
norm gammas, and Mistral (`sliding_window=3`) pins that a window of `w` keeps
the last `w` keys, the query's own included.

    python -W ignore make_fixtures.py
"""

import json
import os

import torch
import transformers as T
from safetensors.torch import save_file

HERE = os.path.dirname(os.path.abspath(__file__))
PROMPT = [1, 2, 3, 4, 5, 6, 7, 8]

COMMON = dict(
    vocab_size=32,
    hidden_size=16,
    intermediate_size=24,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    max_position_embeddings=64,
    rms_norm_eps=1e-6,
    tie_word_embeddings=False,
)
MOE = dict(num_experts=4, num_experts_per_tok=2, moe_intermediate_size=8)
SPECS = {
    # head_dim 8: with 8 rotated dims the converter's two RoPE reorder
    # directions are different permutations (at 4 they coincide).
    "llama": (T.LlamaConfig, T.LlamaForCausalLM, dict(head_dim=8)),
    # Gated-FFN biases (`mlp_bias`) on every projection.
    "llama_mlp_bias": (T.LlamaConfig, T.LlamaForCausalLM, dict(head_dim=8, mlp_bias=True)),
    "qwen2": (T.Qwen2Config, T.Qwen2ForCausalLM, {}),
    "qwen3": (T.Qwen3Config, T.Qwen3ForCausalLM, dict(head_dim=8)),
    "qwen2_moe": (
        T.Qwen2MoeConfig,
        T.Qwen2MoeForCausalLM,
        dict(decoder_sparse_step=1, mlp_only_layers=[], shared_expert_intermediate_size=8, **MOE),
    ),
    "qwen3_moe": (
        T.Qwen3MoeConfig,
        T.Qwen3MoeForCausalLM,
        dict(head_dim=8, decoder_sparse_step=1, mlp_only_layers=[], norm_topk_prob=True, **MOE),
    ),
    # A 3-key window over the 8-token prompt, so the window is exercised.
    "mistral": (T.MistralConfig, T.MistralForCausalLM, dict(head_dim=4, sliding_window=3)),
    "gemma": (T.GemmaConfig, T.GemmaForCausalLM, dict(head_dim=4)),
    "hunyuan_v1_dense": (
        T.HunYuanDenseV1Config,
        T.HunYuanDenseV1ForCausalLM,
        dict(head_dim=8),
    ),
}


def hub_layout(state):
    """transformers 5 fuses routed experts; the hub ships one tensor each."""
    out = {}
    for k, v in state.items():
        if k.endswith("mlp.experts.gate_up_proj"):
            stem, ff = k[: -len("gate_up_proj")], v.shape[1] // 2
            for e in range(v.shape[0]):
                out[f"{stem}{e}.gate_proj.weight"] = v[e, :ff].contiguous()
                out[f"{stem}{e}.up_proj.weight"] = v[e, ff:].contiguous()
        elif k.endswith("mlp.experts.down_proj"):
            stem = k[: -len("down_proj")]
            for e in range(v.shape[0]):
                out[f"{stem}{e}.down_proj.weight"] = v[e].contiguous()
        else:
            out[k] = v.contiguous()
    return out


def main():
    for name, (config_cls, model_cls, extra) in SPECS.items():
        config = config_cls(**COMMON, **extra)
        if hasattr(config, "_experts_implementation"):
            config._experts_implementation = "eager"
        torch.manual_seed(0)
        model = model_cls(config).to(torch.float32).eval()
        gen = torch.Generator().manual_seed(1)
        with torch.no_grad():
            for _, p in sorted(model.named_parameters()):
                p.add_(0.2 * torch.randn(p.shape, generator=gen, dtype=p.dtype))
        out_dir = os.path.join(HERE, name)
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "config.json"), "w") as f:
            json.dump(config.to_dict(), f, indent=2, sort_keys=True)
        save_file(
            hub_layout(model.state_dict()),
            os.path.join(out_dir, "model.safetensors"),
            metadata={"format": "pt"},
        )
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([PROMPT]), use_cache=False).logits[0]
        with open(os.path.join(out_dir, "reference.json"), "w") as f:
            json.dump({"input_ids": PROMPT, "logits": logits.tolist()}, f)
        print("wrote", out_dir)


if __name__ == "__main__":
    main()
