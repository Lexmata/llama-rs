"""Clean-room HF transformers + peft reference oracle for the Jev /v1/systemone port.

Builds a *tiny* Qwen3.5 text model (hybrid GatedDeltaNet / full attention) with
random weights (seed 0, no hub download), a random PEFT LoRA adapter, a random
24-slot fp32 decision head, and records the reference tensors the Rust tests
compare against. The output directory has the same layout as the autotrust/JEV-9B
repo, so it loads as a "Jev dir".

Pinned reference environment (venv in the session scratchpad, CPU torch):
    torch        2.15.0+cpu
    transformers 5.22.1
    peft         0.21.2
    safetensors  0.8.0
    tokenizers   0.23.3
    numpy        2.5.4

Run:  <venv>/bin/python -W ignore make_hf_reference.py

dtypes mirror the real JEV-9B repo: every base tensor is bf16 except
`linear_attn.A_log` and `linear_attn.norm.weight`, which are f32 (as in the real
checkpoint). Those two are first rounded to bf16-representable values so that
HF loading the base as bf16 and an f32-reading engine see identical numbers.
Adapter and head are f32.

Determinism: all randomness comes from one seeded torch.Generator; running the
script twice yields byte-identical files.
"""

import json
import os

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, processors
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = 0
torch.set_num_threads(1)

TOKEN_IDS = [5, 17, 42, 99, 3, 250, 128, 64, 7, 200, 31, 88]
PROMPT_TEXT = "[kind] noul\n[state] hi\n[question] q?\n[options]\nfalse\ntrue\n[decision]:"
LORA_TARGETS = ["in_proj_qkv", "in_proj_z", "q_proj", "k_proj", "v_proj",
                "o_proj", "gate_proj", "up_proj", "down_proj", "out_proj"]
PROBE = dict(hf_tensor="model.layers.0.mlp.down_proj.weight", row=3, col=5)

# (kind, slot start, n options) ; per-kind temperatures from calibration.json
KINDS = [("noul", 0, 2, "noul"), ("score", 2, 6, "score"), ("choice4", 8, 4, "choice")]
CALIBRATION_PER_KIND = {
    "noul": 1.0022178236691426,
    "choice": 0.9840233476014968,
    "score": 1.012184473350984,
}
JUDGE_SLOTS = {
    "num_slots": 24,
    "ranges": {"noul": [0, 2], "score": [2, 8], "choice": [8, 24]},
    "verbalizers": ["false", "true", "0", "1", "2", "3", "4", "5"]
    + list("ABCDEFGHIJKLMNOP"),
    "template_version": "bare-v1",
}


def write_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")


def make_config():
    cfg = Qwen3_5TextConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        attn_output_gate=True,
        partial_rotary_factor=0.25,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 1e7,
            "partial_rotary_factor": 0.25,
            "mrope_interleaved": True,
            "mrope_section": [2, 1, 1],
        },
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        vocab_size=256,
        rms_norm_eps=1e-6,
        tie_word_embeddings=False,
    )
    return cfg


def random_state(cfg, gen):
    """Random base weights, keyed like the HF state dict, as f32 tensors."""
    shapes = Qwen3_5ForCausalLM(cfg).state_dict()
    out = {}
    for name in sorted(shapes):
        shp = shapes[name].shape
        if name.endswith("A_log"):
            t = torch.log(torch.rand(shp, generator=gen) * 3.5 + 0.5)
        elif name.endswith("norm.weight") or name.endswith("layernorm.weight") or name.endswith("dt_bias"):
            t = torch.randn(shp, generator=gen) * 0.2
        else:
            t = torch.randn(shp, generator=gen) * 0.1
        out[name] = t
    return out


def store_dtype(name):
    if name.endswith("A_log") or name.endswith("linear_attn.norm.weight"):
        return torch.float32
    return torch.bfloat16


def build_tokenizer():
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {ch: i for i, ch in enumerate(alphabet)}
    assert len(vocab) == 256
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.post_processor = processors.ByteLevel(trim_offsets=False)
    tok.save(os.path.join(HERE, "tokenizer.json"))
    write_json(os.path.join(HERE, "tokenizer_config.json"),
               {"tokenizer_class": "PreTrainedTokenizerFast", "bos_token": None,
                "eos_token": None, "pad_token": None, "unk_token": None})
    return tok


def last_hidden(model, ids):
    with torch.no_grad():
        return model.model(torch.tensor([ids])).last_hidden_state[0, -1].float()


def main():
    gen = torch.Generator().manual_seed(SEED)
    torch.manual_seed(SEED)
    cfg = make_config()

    # ---- base weights (bf16 / f32 mix, mirrors the real repo) ----
    state = random_state(cfg, gen)
    stored = {}
    for name, t in state.items():
        dt = store_dtype(name)
        b = t.to(torch.bfloat16)
        stored[name] = b.float().contiguous() if dt == torch.float32 else b.contiguous()
    save_file(stored, os.path.join(HERE, "model.safetensors"), metadata={"format": "pt"})

    cd = cfg.to_dict()
    cd["architectures"] = ["Qwen3_5ForCausalLM"]
    cd["dtype"] = "bfloat16"
    write_json(os.path.join(HERE, "config.json"), cd)

    tok = build_tokenizer()
    prompt_ids = tok.encode(PROMPT_TEXT, add_special_tokens=False).ids

    # ---- adapter: PEFT LoRA r=4 alpha=8, every parameter (incl. B) randomized ----
    base32 = Qwen3_5ForCausalLM(cfg)
    base32.load_state_dict({k: v.float() for k, v in stored.items()})
    lcfg = LoraConfig(r=4, lora_alpha=8, target_modules=LORA_TARGETS, lora_dropout=0.0)
    pm = get_peft_model(base32, lcfg)
    for name, p in sorted(pm.named_parameters(), key=lambda kv: kv[0]):
        if "lora_" in name:
            p.data = (torch.randn(p.shape, generator=gen) * 0.1).float()
    adir = os.path.join(HERE, "adapter")
    pm.save_pretrained(adir)
    # PEFT also writes README.md; drop it, the fixture keeps only the two files.
    readme = os.path.join(adir, "README.md")
    if os.path.exists(readme):
        os.remove(readme)
    # PEFT serializes target_modules from a set, so its order varies with
    # PYTHONHASHSEED; rewrite it sorted to keep the file byte-deterministic.
    acfg_path = os.path.join(adir, "adapter_config.json")
    with open(acfg_path) as f:
        acfg = json.load(f)
    acfg["target_modules"] = sorted(acfg["target_modules"])
    write_json(acfg_path, acfg)
    ad = load_file(os.path.join(adir, "adapter_model.safetensors"))
    assert all(v.dtype == torch.float32 for v in ad.values())

    # ---- head ----
    head = {
        "proj.weight": (torch.randn((24, 64), generator=gen) * 0.2).float().contiguous(),
        "proj.bias": (torch.randn((24,), generator=gen) * 0.2).float().contiguous(),
    }
    save_file(head, os.path.join(HERE, "head.safetensors"), metadata={"format": "pt"})

    write_json(os.path.join(HERE, "calibration.json"),
               {"version": 1, "per_kind": CALIBRATION_PER_KIND})
    write_json(os.path.join(HERE, "judge_config.json"),
               {"hidden_size": 64, "slots": JUDGE_SLOTS, "kinds": ["noul", "choice", "score"],
                "lm_head_included": True, "weights_mode": "unmerged",
                "adapter_subfolder": "adapter", "softcap": None,
                "lora": {"r": 4, "alpha": 8, "dropout": 0.0, "target_modules": LORA_TARGETS}})

    # ---- references: fresh bf16 loads from the written fixture ----
    base = Qwen3_5ForCausalLM.from_pretrained(HERE, dtype=torch.bfloat16).eval()
    base_h = last_hidden(base.float(), TOKEN_IDS)
    base_w = Qwen3_5ForCausalLM.from_pretrained(HERE, dtype=torch.bfloat16).eval()
    probe_base = base_w.state_dict()[PROBE["hf_tensor"]][PROBE["row"], PROBE["col"]].float().item()

    mbase = Qwen3_5ForCausalLM.from_pretrained(HERE, dtype=torch.bfloat16)
    merged = PeftModel.from_pretrained(mbase, adir).merge_and_unload().eval()
    probe_merged = merged.state_dict()[PROBE["hf_tensor"]][PROBE["row"], PROBE["col"]].float().item()
    merged_h = last_hidden(merged.float(), TOKEN_IDS)

    probs = {}
    for key, start, n, kind in KINDS:
        z = (head["proj.weight"] @ merged_h + head["proj.bias"]) / CALIBRATION_PER_KIND[kind]
        probs[key] = [float(x) for x in torch.softmax(z[start:start + n], dim=0)]

    write_json(os.path.join(HERE, "reference.json"), {
        "token_ids": TOKEN_IDS,
        "base_last_hidden": [float(x) for x in base_h],
        "merged_last_hidden": [float(x) for x in merged_h],
        "probs": probs,
        "lora_probe": {**PROBE, "base": probe_base, "merged": probe_merged},
        "prompt_ids": {"text": PROMPT_TEXT, "ids": prompt_ids},
    })
    print("wrote fixture to", HERE)


if __name__ == "__main__":
    main()
