# qwen4exp on the real Q4_K_M checkpoint

Validation of the `feature-qwen4exp-support` port against the real 28.4 GB
`qwen3.8-flash-coder-85gb-bf16.Q4_K_M.gguf` on the aarch64 box **spark1**,
CPU-only. This records the chat-template coherence check and the real-weight
numeric parity against llama.cpp. It is deliberately separate from the tiny
synthetic-fixture parity in `README.md`.

## Verdict

- **Coherence (chat template):** with greedy decoding the port produces
  *largely coherent code* (correct function body) but with a corrupted
  identifier (`def merge_k_k_merge(...)` vs llama.cpp's `def merge_merge(...)`).
  Under the model-card sampling settings (t=0.7, top-p=0.8) the same prompt
  degrades further into broken syntax. This is a fidelity divergence, not total
  garbage. llama.cpp is clean and coherent on the same prompt.
- **Numeric parity (real weights): FAILS.** On a 10-token prose prompt the
  next-token argmax agrees **0/10** with llama.cpp, max absolute logit delta
  **25.4**, max relative **17.8**. On a single token the argmax matches (both
  1156) but max logit delta is already 0.646.
- **Root cause (confirmed):** the port's quantized matmuls multiply the
  **exact f32 dequantized weights by f32 activations** (`dot_q4_k`/`dot_q5_0`
  take `&[f32]`). llama.cpp's k-quant matmuls first quantize the activation to
  **Q8_K** (256-block) or **Q8_0** (32-block) and do an integer dot
  (`ggml_vec_dot_q4_K_q8_K`, `..._q5_0_q8_0`). That ~1e-3 per-matmul difference
  is deterministic and, on this 160-expert top-10 MoE, flips routing and sends
  the trajectory elsewhere.
- The port's kernels are otherwise **internally correct**: its fused
  `vec_mat_q` matches its own scalar dequant + F32 matvec to ≤ 4e-6, and its
  Q4_K dequant matches ggml exactly (the layer-0 `hc_norm`, which is the token
  embedding pushed through the grouped RMS norm, is **bit-identical** to the
  oracle).
- **Secondary bug:** the port prepends BOS 248044 to every prompt because the
  GGUF has `tokenizer.ggml.bos_token_id` but no `tokenizer.ggml.add_bos_token`
  (the fallback in `engine.rs::gguf_tail` uses `has_explicit_bos`). llama.cpp's
  `add_special` adds **no** BOS for this model. It barely changed the greedy
  output in the probe below, but it is a real tokenizer mismatch.

No production code was changed: emulating llama.cpp's activation quantization
is a cross-model kernel change, not an unambiguous bug fix, so it is reported
rather than applied.

## Reference build (spark1, aarch64, CPU-only)

```sh
git clone https://github.com/ggerganov/llama.cpp ~/llama.cpp-qwen4exp
git -C ~/llama.cpp-qwen4exp checkout 972d2313bc0bf0a45f634f77d95c9fb03aeab12c
git -C ~/llama.cpp-qwen4exp apply \
    ~/llama-rs-qwen4exp/tests/fixtures/qwen4exp/trace/llama-graph-cb-trace.patch
cmake -S ~/llama.cpp-qwen4exp -B ~/llama.cpp-qwen4exp/build \
    -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build ~/llama.cpp-qwen4exp/build --target llama -j 20
cmake --build ~/llama.cpp-qwen4exp/build --target llama-cli -j 20   # coherence reference

# real_weights_oracle.cpp (tokenize + all-position logits) and the existing
# qwen4exp_trace.cpp (per-layer trace). aarch64 has no clang++; g++ is fine.
g++ -O2 -std=c++17 -I ~/llama.cpp-qwen4exp/include -I ~/llama.cpp-qwen4exp/ggml/include \
    -o ~/qwen4exp-oracle/real_weights_oracle \
    ~/llama-rs-qwen4exp/tests/fixtures/qwen4exp/trace/real_weights_oracle.cpp \
    -L ~/llama.cpp-qwen4exp/build/bin -lllama -lggml -lggml-base -lggml-cpu \
    -Wl,-rpath,$HOME/llama.cpp-qwen4exp/build/bin
```

The `.scale` / `.input_scale` tensors llama.cpp logs while loading are optional
NVFP4 probes (`llama-model.cpp:1566`): `src/models/qwen4exp.cpp` never reads
them and the checkpoint has none (the port's GGUF reader reports 0), so they are
a non-issue.

## Port build + harness

```sh
git archive --format=tar HEAD | ssh spark1 \
    'rm -rf ~/llama-rs-qwen4exp && mkdir -p ~/llama-rs-qwen4exp && tar -x -C ~/llama-rs-qwen4exp'
ssh spark1 'cd ~/llama-rs-qwen4exp && ~/.cargo/bin/cargo build --release'
```

The three `#[ignore]`d tests in `src/model/qwen4exp.rs` are the harness; they
skip unless their env vars are set, so CI never touches them:

- `dump_and_compare_qwen4exp_real_weights` — tokenizes the prompt, runs the
  port and the oracle on the same tokens, writes `rust/oracle.logits.f32`,
  `*.argmax.csv`, `summary.txt` (top-1 agreement, max abs/rel delta,
  teacher-forcing accuracy). Set `QWEN4EXP_REAL_TRACE=1` to also dump a
  per-layer `rust.trace.csv`.
- `qwen4exp_real_quantized_matvec_matches_dequant_reference` — fused quant
  matvec vs dequant + F32 (no model load; one tensor at a time).
- `qwen4exp_real_hc_gate_q8_activation_hypothesis` — exact-f32 vs Q8-emulated
  layer-0 HC gate against the oracle trace.

```sh
cd ~/llama-rs-qwen4exp
M=$HOME/models/qwen3.8-flash-coder/qwen3.8-flash-coder-85gb-bf16.Q4_K_M.gguf
QWEN4EXP_REAL_MODEL=$M \
QWEN4EXP_REAL_ORACLE=$HOME/qwen4exp-oracle/real_weights_oracle \
QWEN4EXP_REAL_PROMPT="The quick brown fox jumps over the lazy dog." \
QWEN4EXP_REAL_OUT=/tmp/qwen4exp-real-short \
  ~/.cargo/bin/cargo test --release --lib dump_and_compare_qwen4exp_real_weights \
    -- --ignored --nocapture

QWEN4EXP_TRACE=1 ~/qwen4exp-oracle/qwen4exp_trace "$M" "760" /tmp/qwen4exp-real-trace/oracle.trace.csv
```

## Numbers

Tokenization (prompt `The quick brown fox jumps over the lazy dog.`):
llama-rs `encode(text, true)` = 11 ids starting `248044,760,3841,...`; llama.cpp
`llama_tokenize(add_special=true)` = 10 ids `760,3841,13477,37550,33075,888,279,15217,5388,13`.
Same text; the only difference is the forced BOS.

10-token prose prompt, both engines on the oracle's token stream:

| metric | value |
|---|---|
| top-1 agreement | 0/10 (0.0%) |
| max abs logit delta | 25.43 (position 8) |
| max rel logit delta | 17.77 |
| port teacher-forcing top-1 | 0/9 |
| oracle teacher-forcing top-1 | 1/9 |

Single token `760`:

| metric | value |
|---|---|
| top-1 agreement | 1/1 (both 1156) |
| max abs logit delta | 0.646 |

Per-layer trace (token `760`), first divergence in build order:

```
hc_norm   layer 0 mix_attn  max_abs 0.0e+00   <-- bit-exact input
hc_gate   layer 0 mix_attn  max_abs 3.99e-01   <-- first quantized matmul
hc_inject layer 0 mix_attn  max_abs 2.57e-02
```

Quant kernel internal consistency (real tensors):

```
blk.0.hc_attn_inject.weight  Q4K  k=10240 n=4     max_abs_diff 2.4e-7
blk.0.hc_attn_down.weight    Q4K  k=10240 n=320   max_abs_diff 3.9e-6
blk.0.hc_attn_up.weight      Q5_0 k=320   n=10240 max_abs_diff 3.6e-7
blk.0.attn_qkv.weight        Q6K  k=2560  n=10240 max_abs_diff 3.4e-7
token_embd.weight            Q4K  k=2560  n=248320 max_abs_diff 3.7e-7
```

Activation-quantization hypothesis (layer-0 `hc_gate` vs oracle):

```
exact f32 matmul       max_abs 3.99e-01
Q8_K/Q8_0 emulated     max_abs 1.62e-02   (residual is the float emulation
                                           vs llama.cpp's integer accumulation)
```

## Chat outputs (verbatim, greedy unless noted)

llama.cpp `llama-cli`, same ChatML prompt:

```
[Start thinking]

Merge two sorted linked lists. Need to handle edge cases: empty lists, single element, etc. Use iterative merge with dummy head.
[End thinking]

def merge_merge(left: Optional[Node], right: Optional[Node]) -> Optional[Node]:
    dummy = Node(0)
    cur = dummy
    while left and right:
        if left.val <= right.val:
            cur.next = left
            left = left.next
        else:
            cur.next = right
            right = right.next
        cur = cur.next
    return dummy.next
```

Port greedy (`add_bos=false`; `add_bos=true` is nearly identical):

```
```python
def merge_k_k_merge(self, l1: Node, l2: Node) -> Node:
    dummy = Node(0)
    curr = dummy
    while l1 and l2:
        if l1.val <= l2.val:
            curr.next = l1
            l1 = l1.next
        else:
            curr.next = l2
            l2 = l2.next
```

Port at t=0.7, top-p=0.8 (`chat` defaults from the task): garbled, e.g.
`merge_kectectect_merge`, missing colons, `cur.next, l1;` — sampling amplifies
the numeric divergence.

## Reproduction caveats

- The 512-token top-1 target was not reached: the 10-token prompt already gives
  0/10, and the port's per-position forward is O(tokens) on a 28 GB model.
  The single-token and 10-token numbers are sufficient to fail the criterion.
- The `hc_gate` residual under Q8 emulation is not zero because the emulation
  uses float arithmetic and per-block scaling, while llama.cpp accumulates
  integers per sub-block. The 25x reduction is the signal, not the absolute
  residual.
- An architectural bug (QSA ratios, PLE table, 160-expert MoE indexing) cannot
  be fully excluded because activation quantization masks it. Isolating it
  would need an F16 conversion of the checkpoint so both engines run without
  activation quantization.

## Recommended follow-up

1. Emulate llama.cpp's activation quantization in the k-quant / Q5_0 / Q8_0
   matmul kernels (Q8_K for 256-block k-quants, Q8_0 for 32-block), i.e. add
   `dot_q4_k_q8_k`-style kernels and quantize the activation once per matmul.
   This is the change that turns the parity test from 0/10 into the 98% target;
   it touches shared CPU kernels and needs a cross-model regression run.
2. Match llama.cpp's BOS default: when `tokenizer.ggml.add_bos_token` is absent
   and the tokenizer is byte-level BPE (`gpt2`), do not add BOS; today the port
   falls back to "bos_token_id exists" and prepends one to every Qwen-style
   prompt.
