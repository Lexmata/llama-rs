# qwen4exp on the real Q4_K_M checkpoint

> **Chronological log.** This file is append-only evidence recorded as the port
> progressed. Sections keep the state of the world when they were written, so
> earlier sections can describe an implementation that later sections
> supersede — e.g. the Phase 3 caveat and the Task 6 GPU-shard section both
> describe a per-op-only CUDA path ("the fused `qwen4exp_gpu.rs` engine is not
> implemented" / "there is no fused engine"), and the Phase 5 section below
> replaces both: `--gpu` now selects the fused engine and per-op is only a
> fallback. The per-op timings and "GPU path" claims in those earlier sections
> therefore describe the fallback tier, not the current `--gpu` path. Read a
> section as a dated record, not as current-state documentation; `AGENTS.md`
> and `docs/MODEL_COMPATIBILITY.md` are the current-state sources.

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

The three real-weight numeric-parity tests below are `#[ignore]`d (there are
further ignored oracle-dump/probe tests in the same file); they skip unless
their env vars are set, so CI never touches them:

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

---

# Attribution: activation quantization, not a structural bug (2026-09-18)

The caveat above ("an architectural bug cannot be fully excluded") is now
resolved. The real-checkpoint divergence is **entirely activation
quantization**; the port's real geometry (QSA ratios, PLE, 160-expert MoE
indexing, HC math, DeltaNet/QSA mixers) is structurally correct.

## Metadata: two of the three named suspects are absent by construction

Dumped the real GGUF's architecture metadata and tensor names (61 KV, 1217
tensors):

- `qwen4exp.attention.compress_ratios` is **all zeros** (48 entries), so every
  layer is dense: the port's `load_qwen4exp_attention` takes the `ratio == 0`
  path and builds no indexer (`Qwen4ExpAttn::indexer == None`). There is no
  non-trivial QSA ratio to get wrong.
- There are **no `ple.*` metadata keys and no PLE tensors** at all
  (`per_layer_token_embd.weight` is not in the file; no `ple`/`ngram`/`engram`
  name matches). The port's `parse_qwen4exp_config` leaves `ple_layers` all
  `false` and `PleHashGeometry::n_heads() == 0`, so `ple_table` is `None` and
  every layer skips PLE. This is the same state llama.cpp sees (its PLE is
  keyed off the same metadata), so PLE is a non-issue on this checkpoint.
- `full_attention_interval = 4` gives the port's `recurrent_layers` schedule
  `(i+1) % 4 != 0` → 36 GDN + 12 full-attention layers, matching the tensor
  inventory (`ssm_*`/`attn_qkv` on 36 layers; `attn_q/k/v/output` on the 12
  layers 3,7,…,47) and llama.cpp's `qwen4exp.cpp`.

## Per-layer hidden-state progression (token 760, real Q4_K_M)

Compared the port's `rust.trace.csv` against the patched llama.cpp
`oracle.trace.csv` for the same single token (both F32 KV, flash off). Relative
error (`max_abs / max|oracle|`) at the end of each sub-block:

```
  L  mixer_rel l_last_rel | hc_gate_rel     L  mixer_rel l_last_rel | hc_gate_rel
  0  2.284e-02 1.547e-02  | 7.793e-03      24  1.130e-01 2.257e-02  | 4.337e-02
  1  1.980e-02 1.545e-02  | 1.243e-02      25  1.410e-02 2.255e-02  | 2.546e-02
  2  5.772e-03 8.890e-03  | 2.810e-02      26  3.317e-02 1.162e-02  | 3.064e-02
  3  1.491e-02 9.386e-03  | 1.448e-02      27  2.128e-02 1.292e-02  | 1.336e-02
  4  3.689e-02 9.541e-03  | 3.632e-02      28  1.423e-02 1.398e-02  | 9.284e-03
  5  6.411e-03 2.186e-02  | 1.772e-02      29  4.112e-02 1.416e-02  | 2.914e-02
  6  9.609e-02 2.188e-02  | 1.287e-02      30  5.924e-03 1.473e-02  | 8.313e-03
  7  1.317e-02 2.183e-02  | 1.247e-02      31  3.168e-02 1.531e-02  | 9.101e-03
  8  2.127e-02 2.168e-02  | 1.664e-02      32  3.712e-02 1.673e-02  | 9.173e-03
  9  2.826e-02 2.172e-02  | 1.945e-02      33  6.739e-02 1.632e-02  | 4.018e-03
 10  3.597e-02 2.096e-02  | 4.067e-02      34  3.558e-02 1.658e-02  | 8.495e-03
 11  2.041e-02 2.141e-02  | 1.447e-02      35  4.346e-02 1.722e-02  | 1.065e-02
 12  1.231e-02 2.174e-02  | 1.004e-02      36  1.083e-02 9.016e-03  | 1.986e-02
 13  1.826e-02 2.176e-02  | 1.935e-02      37  9.498e-03 8.841e-03  | 2.333e-02
 14  6.620e-03 2.150e-02  | 1.065e-02      38  7.177e-02 8.840e-03  | 1.337e-02
 15  2.791e-02 2.199e-02  | 7.367e-03      39  2.981e-02 9.477e-03  | 1.554e-02
 16  6.095e-02 2.300e-02  | 9.541e-03      40  3.794e-02 8.848e-03  | 1.072e-02
 17  1.570e-02 2.286e-02  | 3.942e-03      41  2.578e-02 9.004e-03  | 2.090e-02
 18  2.255e-02 2.286e-02  | 4.977e-03      42  2.600e-02 8.567e-03  | 1.401e-02
 19  4.771e-02 2.260e-02  | 9.984e-03      43  3.327e-02 8.727e-03  | 1.612e-02
 20  6.474e-03 2.402e-02  | 1.240e-02      44  1.512e-02 8.671e-03  | 6.004e-03
 21  1.132e-02 2.376e-02  | 1.677e-02      45  1.821e-02 8.819e-03  | 9.446e-03
 22  7.567e-03 2.376e-02  | 1.363e-02      46  2.484e-02 1.161e-02  | 2.715e-02
 23  1.926e-02 2.372e-02  | 6.837e-03      47  2.539e-02 1.322e-02  | 9.616e-03
result_norm rel=1.290e-02 max_abs=1.346e+00
```

Every tensor sits in a ~1e-2 band with **no discontinuous jump**: mixer 5.8e-3
– 1.1e-1, end-of-layer 8.6e-3 – 2.4e-2, `hc_gate` 3.9e-3 – 4.7e-2. A structural
bug would put one tensor at O(1). The final hidden `result_norm` is 1.29e-2
relative; the head `output.weight` is another quantized matmul and amplifies it
to the reported `max_abs_logit_delta` (oracle logits are only ~10–16 in
magnitude, so a 1.3e-2 hidden error times the head gain is the whole 25.4).

## Quantification: each op reproduced from the oracle's own input

Three `#[ignore]`d probes (in `src/model/qwen4exp.rs`) teacher-force each op
from the oracle's captured input, so the only residual is that op's own
quantization behavior. All use the oracle's own `hc_mixed`/`hc_norm` from
`oracle.trace.csv`.

1. `qwen4exp_real_hc_gate_q8_activation_hypothesis` — all 48 layers × both HC
   phases (96 gates). Emulating llama.cpp's Q8_K (256-block k-quants) / Q8_0
   (32-block Q5_0) activation quantization and re-running the gate reduces the
   error vs the oracle by **11.8× to 385.7×** at every probed op (worst case
   385.7×, median ≈ 100×); the exact-f32 relative error is ~1e-2–1e-1 and the
   Q8 residual is ~1e-4–1e-3. No op resisted the emulation. Also recomputed the
   HC read `mixed = mean_c(xn * sigmoid(gate))` from the oracle's own `hc_norm`
   + `hc_gate` with **no quantized op at all**: worst residual **1.9e-6**
   (float/trace print noise) → the HC math and GGUF column-major gamma layout
   are structurally exact.
2. `qwen4exp_real_moe_teacher_forcing` — the 160-expert, top-10 MoE fed the
   oracle's own `hc_mixed` (mix_ffn) reproduces the oracle's `ffn_out` to
   **≤1.73e-2 relative** (max_abs ≤2.7e-3) across layers 0,1,2,3,5,8,12,20,32,47.
   The router is F32 on both sides, so a wrong expert axis/index would replace a
   whole expert's contribution and show O(1); it does not.
3. `qwen4exp_real_mixer_teacher_forcing` — all 48 token mixers (36 gated
   DeltaNet, 12 QSA full attention) fed the oracle's own `hc_mixed` (mix_attn)
   from a zero state reproduce `linear_attn_out`/`attn_output` to **≤4.69e-2
   relative**. A wrong RoPE section, head map, or QSA ratio would be O(1).

## Verdict

**Activation quantization fully explains the divergence.** There is no
structural bug at the named candidates or at any op that can be teacher-forced
from oracle inputs. The port computes the dequantized-weight × f32-activation
product; llama.cpp first rounds the activation to Q8_K/Q8_0 and accumulates
integers. That ~1e-3-per-matmul, deterministic difference starts at the first
quantized op (`hc_gate`), compounds through 48 layers, flips near-tie MoE
routing and attention argmaxes, and is amplified by the quantized LM head into
the reported logits. The port is *more precise* than llama.cpp here, not wrong.

## What this means for the real-quant top-1 acceptance criterion

- A byte/top-1 match against llama.cpp on a quantized checkpoint **cannot** be
  met by a more-precise implementation whenever the top-2 logits are within the
  activation-quantization noise: the two runs legitimately disagree. The 0/10
  top-1 on the 10-token prompt is a consequence of that, not a port defect.
- If exact llama.cpp parity is required, the only way is to emulate its
  activation quantization in the k-quant/Q5_0/Q8_0 CPU matmul kernels (Q8_K for
  256-block k-quants, Q8_0 for 32-block) — a cross-model kernel change, i.e.
  follow-up #1 above, not a bug fix. It would *reduce* the port's precision to
  match llama.cpp's.
- Fidelity should be judged on coherent greedy output and, for a numeric
  criterion, against an F32/F16 reference rather than the Q4_K_M file. The
  committed F32 fixture already passes bit-exactly.
- The BOS default (follow-up #2) is orthogonal and still worth fixing.

## Reproduce

```sh
# oracle per-layer trace for token 760 (built on spark1, aarch64, CPU)
M=$HOME/models/qwen3.8-flash-coder/qwen3.8-flash-coder-85gb-bf16.Q4_K_M.gguf
QWEN4EXP_TRACE=1 ~/qwen4exp-oracle/qwen4exp_trace "$M" "760" /tmp/qwen4exp-real-trace/oracle.trace.csv

# port traces + probes. The oracle trace is the single-token one above.
cd ~/llama-rs-qwen4exp
export QWEN4EXP_REAL_MODEL=$M
export QWEN4EXP_REAL_ORACLE_TRACE=/tmp/qwen4exp-real-trace/oracle.trace.csv
cargo test --release --lib qwen4exp_real_hc_gate_q8_activation_hypothesis -- --ignored --nocapture
cargo test --release --lib qwen4exp_real_moe_teacher_forcing           -- --ignored --nocapture
cargo test --release --lib qwen4exp_real_mixer_teacher_forcing         -- --ignored --nocapture
```

No production forward or math was changed; the probes are `#[ignore]`d tests.

---

# GPU (per-op CUDA) validation on spark1 (2026-09-18)

Phase 3 adds a per-op CUDA path for qwen4exp (every matmul uploaded to
`CudaBackend`; no fused `qwen4exp_gpu.rs`). Validated on the same 28.4 GB
Q4_K_M checkpoint on spark1 (aarch64 GB10, sm_121, CUDA 13). The GPU result is
**byte-identical to CPU at the token level** (16/16 greedy tokens), with logits
agreeing to ≤ 7e-6 relative.

## Build

```sh
git archive --format=tar HEAD | ssh spark1 \
    'rm -rf ~/llama-rs-qwen4exp && mkdir -p ~/llama-rs-qwen4exp && tar -x -C ~/llama-rs-qwen4exp'
ssh spark1 'cd ~/llama-rs-qwen4exp && ~/.cargo/bin/cargo build --release --features cuda'
```

## Parity test (fixture + real checkpoint)

`tests/qwen4exp_gpu.rs` is cuda-gated (`#![cfg(feature = "cuda")]`) and skips
cleanly without a device. Both cases:

```sh
# tiny synthetic fixture (CPU vs per-op CUDA)
cargo test --release --features cuda --test qwen4exp_gpu \
    qwen4exp_tiny_fixture_cpu_and_gpu_greedy_streams_match -- --nocapture

# real 28.4 GB Q4_K_M (opt-in)
M=$HOME/models/qwen3.8-flash-coder/qwen3.8-flash-coder-85gb-bf16.Q4_K_M.gguf
QWEN4EXP_REAL_MODEL=$M cargo test --release --features cuda --test qwen4exp_gpu \
    qwen4exp_real_checkpoint_cpu_and_gpu_greedy_streams_match -- --nocapture
```

Results (spark1):

```
tiny fixture    cpu=[1,1,1,1,1,1,1,1] gpu=[1,1,1,1,1,1,1,1]
                prefill max_abs=4.8e-7 rel=8.7e-8; final max_abs=1.4e-6 rel=2.6e-7
real checkpoint cpu=[579,17435,303,264,3074,3166,13,198,5423,310,279,3889,2234,13,271,5423]
                gpu=[579,17435,303,264,3074,3166,13,198,5423,310,279,3889,2234,13,271,5423]
                prefill max_abs=1.1e-4 rel=7.0e-6; final max_abs=9.8e-5 rel=6.5e-6
```

CPU and per-op CUDA produce the identical greedy token stream; the logits
differ only at f32 accumulation noise (≤ 7e-6 relative, ~140x below the test's
1e-3 regression gate). Real-checkpoint wall time: 94.5 s for both arms
(each loads the 28.4 GB file resident; the CPU engine is dropped before the
CUDA engine loads).

## Device dispatch (not silently CPU)

`llama-rs run <model> --gpu -t 0.0 -n 4 -p "The capital of France is"`:

```
INFO Qwen3.8-Flash-Next matmul weights uploaded to CUDA (per-op path)
...
GPU dispatch: 35738 hits, 0 cpu fallbacks
```

`--gpu` selects the CUDA backend and every dispatched op executes on the
device (zero CPU fallbacks). A longer 32-token Phase-3 run recorded
96724 hits / 0 fallbacks.

## `--gpu --streaming` is refused

qwen4exp has no MLA and no streamed-expert GPU tier. Under `--streaming` the
routed expert bank holds no resident tensors, so the per-op path would leave
every expert matmul on the CPU — a mixed path with no speedup. Refused loudly,
the same guard every other non-MLA dispatch uses:

```sh
llama-rs run "$M" --gpu --streaming -p hi -n 1
# exit 1
# Error: Engine error: GPU streaming is only supported for DeepSeek/MLA-family
# models; drop --streaming or the GPU flag for this architecture, or use CPU
```

## Caveats

- Per-op is a correctness/parity path, not a speedup: it pays per-op
  host↔device transfers and is currently slower than CPU. The fused
  `qwen4exp_gpu.rs` engine is not implemented (out of scope for Phase 3).
- QSA/PLE run on the GPU only through the tiny fixture; the real checkpoint is
  dense attention (all `compress_ratios` 0) with no PLE tensors.
- This is CPU-vs-CUDA parity, not parity against llama.cpp: the real-quant
  top-1 divergence is activation quantization (see above), where the port is
  deliberately more precise.

---

# Pipeline-parallel on the real checkpoint (Phase 4, 2026-09-18)

Three-node acceptance for the `local_load` pipeline: the real 28.4 GB Q4_K_M
checkpoint sharded across one coordinator and two layer stages must reproduce
single-node greedy output. **Result: the 3-node output is byte-identical to
single-node** (same 16-token stream, same 111-byte stdout, same sha256).

## Hosts

| node | role | interconnect | checkpoint |
|---|---|---|---|
| spark1 | coordinator (embedding + `hc_head` + LM head) | 10.99.0.5 / 10.99.0.1 | present |
| spark2 | shard `0..24` | 10.99.0.2 | mirrored |
| spark3 | shard `24..48` | 10.99.0.6 | mirrored |

All aarch64 GB10 (121 GiB RAM each), 20 cores, CUDA 13, CPU-only inference
here. Short hostnames do not resolve between the sparks; the TOML uses the
`10.99.0.x` IPs. Port 50053 was already held on spark3 by a stale V4.1
`expert-shard` from a prior session (PID 2734087, ~77 GiB), so this run used
50052/50054 rather than killing another session's process.

## Code + build

```sh
git archive --format=tar HEAD | tee /tmp/code-qwen4exp.tar | sha256sum   # 45f10f39…
for h in spark1 spark2 spark3; do
  scp /tmp/code-qwen4exp.tar $h:/tmp/code-qwen4exp.tar
  ssh $h 'rm -rf ~/llama-rs-qwen4exp && mkdir -p ~/llama-rs-qwen4exp && \
          tar -x -C ~/llama-rs-qwen4exp -f /tmp/code-qwen4exp.tar'
  ssh $h 'cd ~/llama-rs-qwen4exp && ~/.cargo/bin/cargo build --release --features distributed'
done
```

All three built clean in ~2 min each. (The archive has no `.git`, so
`git rev-parse` reports "no-git" on the hosts; the tar sha256 matched
`45f10f39…` on all three.)

## Model transfer

Direct spark-to-spark, **not** relayed through the workstation: spark1 can ssh
to spark2/3, so each 28.4 GB copy went over its own point-to-point link
(spark1 `enp1s0f1np1` → spark2 `.2`, spark1 `enp1s0f0np0` → spark3 `.6`):

```sh
# run on spark1
rsync -a --info=progress2 <model> 10.99.0.2:/home/joseph/models/qwen3.8-flash-coder/ &
rsync -a --info=progress2 <model> 10.99.0.6:/home/joseph/models/qwen3.8-flash-coder/ &
```

Both finished in ~1 min at ~450 MB/s. Size `28,394,088,256` bytes and sha256
`9e39f4a09e9430e812d4d7f2cba1c095d54db5bc44dcb36850127884593f0cef` matched the
source on **all three** hosts.

## Cluster TOML

`examples/cluster-qwen4exp-pipeline.toml` (checked in):

```toml
model_path = "/home/joseph/models/qwen3.8-flash-coder/qwen3.8-flash-coder-85gb-bf16.Q4_K_M.gguf"
local_load = true
streaming = false
wire_dtype = "bf16"
use_gpu = false
max_seq_len = 512

[[shards]]
name = "spark2"
address = "10.99.0.2:50052"
layer_start = 0
layer_end = 24

[[shards]]
name = "spark3"
address = "10.99.0.6:50054"
layer_start = 24
layer_end = 48
```

48 layers split 24/24; the coordinator holds no transformer layers. The real
checkpoint has no PLE tensors and all `compress_ratios` are 0, so the fixture's
PLE-on-layer-2 placement does not arise.

## Run

```sh
# shards (background, log to files)
ssh spark2 'cd ~/llama-rs-qwen4exp && ./target/release/llama-rs shard --port 50052 --name spark2'
ssh spark3 'cd ~/llama-rs-qwen4exp && ./target/release/llama-rs shard --port 50054 --name spark3'

# single-node baseline (spark1)
cd ~/llama-rs-qwen4exp
M=/home/joseph/models/qwen3.8-flash-coder/qwen3.8-flash-coder-85gb-bf16.Q4_K_M.gguf
./target/release/llama-rs run "$M" \
  -p "The quick brown fox jumps over the lazy dog." -n 16 -t 0.0 --ctx-len 512

# 3-node pipeline (spark1)
./target/release/llama-rs run "$M" \
  --distributed examples/cluster-qwen4exp-pipeline.toml \
  -p "The quick brown fox jumps over the lazy dog." -n 16 -t 0.0 --ctx-len 512
```

The coordinator's setup log confirmed the split and CPU shards:

```
Setting up 2 shards (local load, 28383065600 bytes of layers)
spark2 -> layers 0..24 (13749937920 bytes)
spark3 -> layers 24..48 (13749937920 bytes)
Shard 'spark3' healthy (backend: cpu)
Shard 'spark2' healthy (backend: cpu)
distributed model: 48 layers across 2 shards (local load)
```

## Result

Both arms produced the identical stdout (the prompt is echoed, then the
generated text):

```
The quick brown fox jumps over the lazy dog.```python
def jump(): return "jump"  # placeholder for future work

```

```
sha256  single-node  dde73857dd8e170691150bdc07961d28df7d90dff62b4d2f8d19f0798e4ec9c1  (111 bytes)
sha256  3-node       dde73857dd8e170691150bdc07961d28df7d90dff62b4d2f8d19f0798e4ec9c1  (111 bytes)
diff     (empty)     -> BYTE-IDENTICAL
```

Both reported `Generated 16 tokens`. The greedy token stream is therefore
identical: the decoded output is a deterministic function of the token ids,
and both runs use the same tokenizer and greedy argmax.

## Caveats

- **Logits were not dumped.** The `run` CLI exposes neither token ids nor
  logits, and `wire_dtype = "bf16"` rounds the stage-boundary residual, so a
  bit-identical logit comparison against the all-f32 single-node run is not
  expected even in principle. The acceptance is the greedy token stream (via
  byte-identical decoded output). A future harness could print token ids and an
  f32-wire logit delta.
- **CPU shards in the main run.** `use_gpu = false` there; the per-op CUDA
  shard arm is the separate run below, and `--gpu --streaming` is refused (no
  MLA, no streamed-expert GPU tier).
- **PLE/QSA beyond this checkpoint.** The real checkpoint exercises neither a
  PLE layer nor a non-trivial QSA ratio; those paths are covered only by the
  in-process two-shard fixture paraphrase test
  (`a_two_shard_local_pipeline_matches_single_node_on_qwen4exp`). The QSA
  indexer selection is not transported across layers.
- The port's real-quant divergence from llama.cpp (activation quantization,
  above) is orthogonal: this acceptance compares the port against itself,
  single-node vs pipeline.

---

# GPU shards: per-op CUDA pipeline (Task 6, 2026-09-18)

Same three-node topology as the CPU-shard run above, but each shard is started
with `--gpu` and the cluster TOML sets `use_gpu = true`
(`examples/cluster-qwen4exp-pipeline-gpu.toml`). There is no fused `qwen4exp`
GPU engine, so each shard builds a per-op `CudaBackend`, uploads **only its own
24-layer range** (not all 48), installs it as the shard backend, and drives the
existing range forward through it. The coordinator head stays on CPU (no
`--gpu` on `run`).

**Result: byte-identical to single-node and to the CPU-shard run.**

```
sha256  single-node (CPU)   dde73857dd8e170691150bdc07961d28df7d90dff62b4d2f8d19f0798e4ec9c1  (111 bytes)
sha256  CPU shards          dde73857dd8e170691150bdc07961d28df7d90dff62b4d2f8d19f0798e4ec9c1  (111 bytes)
sha256  GPU shards (per-op) dde73857dd8e170691150bdc07961d28df7d90dff62b4d2f8d19f0798e4ec9c1  (111 bytes)
```

Same prompt `The quick brown fox jumps over the lazy dog.`, `-n 16 -t 0.0
--ctx-len 512`, `wire_dtype = "bf16"`.

Shard logs (with `RUST_LOG=llama_rs=info`) prove the device path, not a silent
CPU fallback:

```
INFO Shard using CUDA backend: CUDA Device 0
INFO Shard 'spark2' configured: layers 0..24, backend: cuda
INFO Shard qwen4exp layers uploaded to CUDA (per-op path, 24 layers)
```

Both spark2 (`0..24`) and spark3 (`24..48`) logged the same (24 layers each).

## Timing (16 tokens, wall clock, coordinator `/usr/bin/time -v`)

| arm | wall | coordinator max RSS |
|---|---|---|
| single-node CPU | 44.0 s | 56.0 GB |
| 3-node CPU shards | 29.0 s | 1.8 GB |
| 3-node GPU shards (per-op) | 43.4 s / 48.9 s | 1.8 GB |

**Honest:** the per-op GPU shards are slower than the CPU shards here (~43-49 s
vs 29 s) and roughly single-node speed. There is no kernel fusion on this
architecture; every projection is a host<->device transfer. The GPU-shard arm
is a correctness/parity path, not an accelerator. The two GPU numbers are two
runs (43.4 s without logging, 48.9 s with `RUST_LOG=info`); spark3's layer load
also ran alongside an unrelated V4.1 expert-shard occupying ~77 GB on that host.

---

# Fused CUDA engine on the real checkpoint (Phase 5, 2026-09-18)

Phase 5 replaces the per-op CUDA tier with a true-fused engine
(`src/backend/cuda/qwen4exp_gpu.rs`). `--gpu` now selects it first and only
degrades to per-op CUDA → CPU if init fails; no tier fails the load. This
section records the real-checkpoint parity and the honest speed numbers on
spark1 (aarch64 GB10, sm_121, CUDA 13).

## What runs where

On device, per token across all layers:

- the four per-layer hyper-connection invocations (`hc_mix`/`hc_combine`
  kernels over a persistent scratch arena);
- all 36 sigmoid-gated DeltaNet blocks — QKV/gate/beta/alpha projections,
  `deltanet_conv1d_silu`, the on-device beta/alpha pack, `deltanet_recurrent`
  and the output projection, with the conv ring buffer and delta-rule state
  resident across tokens;
- the 12 dense-attention blocks — Q/K/V projections, `split_q_gate`, per-head
  QK norm, leading-section NeoX RoPE, a device KV cache,
  `flash_attention_cached`, the sigmoid gate and output projection;
- every MoE expert — host router selection (bit-identical to CPU's), device
  gate/up/down matmuls, `silu`, elementwise mul and scaled accumulation.

Host-orchestrated: the embedding gather, PLE (absent on this checkpoint),
QSA/indexer (absent: all `compress_ratios` are 0), the final `hc_head` mixer,
and the LM head (dispatched through the per-op `CudaBackend`).

Prompt prefill is chunked: `GpuInference::prefill_tokens` runs one `run_hidden`
per `max_t`-token chunk (the arena is sized to a 512-token chunk, clamped to
the model context), so a prefill token no longer pays the per-token LM head.
Device-owned dense layers skip their host K/V cache
(`Qwen4ExpModel::set_device_owned_attention`); a QSA/indexer layer, which the
device block declines, keeps its host cache.

## Parity: what "identical" means

CPU and the fused engine produce the **identical 16-token greedy stream**,
hence byte-identical decoded stdout (111 bytes, sha256
`dde73857dd8e170691150bdc07961d28df7d90dff62b4d2f8d19f0798e4ec9c1`). This is
token-id identity, not bit-identical logits: the two forwards differ in the
last f32 bits, and on the real checkpoint the logits agree to `max_abs`
9.3e-5 / rel 5.9e-6 (prefill) and 9.4e-5 / rel 6.2e-6 (final). The committed
test's 1e-3 gate is a regression bound ~160× above that noise.

Reproduce — the same opt-in test asserts parity and prints the timings:

```sh
cd ~/llama-rs-qwen4exp
M=$HOME/models/qwen3.8-flash-coder/qwen3.8-flash-coder-85gb-bf16.Q4_K_M.gguf
QWEN4EXP_REAL_MODEL=$M LLAMA_RS_REQUIRE_CUDA=1 \
  ~/.cargo/bin/cargo test --release --features cuda --test qwen4exp_gpu \
  qwen4exp_real_checkpoint_cpu_and_gpu_greedy_streams_match -- --nocapture
```

Byte-identical decoded stdout through the CLI (both arms):

```sh
P="The quick brown fox jumps over the lazy dog."
./target/release/llama-rs run "$M"       -p "$P" -n 16 -t 0.0 --ctx-len 512 > cpu.out 2>/dev/null
./target/release/llama-rs run "$M" --gpu -p "$P" -n 16 -t 0.0 --ctx-len 512 > gpu.out 2>/dev/null
sha256sum cpu.out gpu.out   # both dde73857…
```

## Speed (spark1, 16 greedy tokens, in-process; load excluded)

| arm | prefill | decode 16 | decode s/tok | prefill+decode |
|---|---|---|---|---|
| CPU | 4.64 s | 14.51 s | 0.907 | 19.15 s |
| fused `--gpu` | 3.02 s | 11.71 s | 0.732 | 14.72 s |
| fused vs CPU | 1.54× | 1.24× | 1.24× | **1.30×** |

Each row is the mean of three runs (a single run varies ~1–3% run to
run); the token stream was byte-identical in all three. These are exactly
what the committed real-checkpoint test prints. The model
load is timed separately because it varies run to run (20–31 s for both arms:
mmap + tensor setup for CPU, plus a ~28 GB device upload for fused) and that
variance swamps the generation difference. Generation-only, the total is now
faster than CPU; the end-to-end CLI wall is load-dominated.

## Limits

- Greedy-token identity only: logits differ at f32 accumulation noise, and a
  near-tie could legitimately flip an argmax. No bit-exactness is claimed.
- Quantized attention/MoE matmuls and the real 64-of-256 leading RoPE are
  exercised only by this real run (the fixture is F32 and previously pinned
  `rope_dims == head_dim` / top-k 1; it now also has a partial-leading-RoPE and
  top-k>1 variant plus a chunked-prefill test).
- QSA/indexer and PLE are host-only and absent from this checkpoint, so the
  fused engine never sees them; only the tiny fixture covers them.
- At the full 262144 context the device KV cache alone is ~12 GiB, so the
  fused engine moves the host KV to the device rather than eliminating KV.

# Follow-up #2 resolved: BOS default (2026-09-19)

The secondary BOS bug in the Verdict above and recommended follow-up #2 are
fixed in `208370a` ("qwen4exp: fix src-side review findings"): when
`tokenizer.ggml.add_bos_token` is absent, the port now uses the
tokenizer-family default (`Tokenizer::default_add_bos`) instead of falling
back to "a BOS id exists". Byte-level BPE (Qwen/GPT-2) adds no synthetic
BOS; other families still add one when defined. The earlier statement that
the BOS default "is orthogonal and still worth fixing" is historical; no
follow-up remains.
