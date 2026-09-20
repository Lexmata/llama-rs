# qwen4exp per-layer oracle traces

Per-layer hidden-state dumps from **llama.cpp** for the five committed probes in
`../manifest.txt`, captured with a locally-patched `llama.cpp` and a small
graph-eval harness. These are the oracle side of the qwen4exp numerical
bisection; the Rust side's `Qwen4ExpModel::run_with_trace` emits the matching
`Qwen4ExpTrace` rows.

## Provenance

- **llama.cpp commit:** `972d2313bc0bf0a45f634f77d95c9fb03aeab12c`
  (the same commit used to produce the committed `probe_*.logits`; its
  `src/models/qwen4exp.cpp` is byte-identical to `docs/plans/qwen4exp-oracle/qwen4exp.cpp`).
- **Configure / build** (CPU-only, Clang 22.1.8, `-march=native`, Release):

  ```sh
  cmake -S llama.cpp -B llama.cpp/build \
      -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DLLAMA_BUILD_TESTS=OFF
  cmake --build llama.cpp/build --target llama -j
  ```

  The patch touches only `src/llama-graph.cpp`, so an incremental rebuild is
  enough after applying it.
- **Attention numerics:** the KV cache is **F32** and flash attention is
  **disabled** (`cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED`, in
  `qwen4exp_trace.cpp` and `../ref_probe.c` / `../ref_oracle.c`). This matters:
  `llama_context_default_params()` defaults to `flash_attn_type = AUTO`, under
  which the layer-3 QSA path runs `ggml_flash_attn_ext`, which **casts the
  pinned F32 K/V to F16** (`src/llama-graph.cpp:2661-2667`). The earlier oracle
  was built with the default and was therefore *less* precise than the Rust F32
  softmax, producing a spurious ~3.3e-4 relative layer-3 `attn_output` residual.
  With flash off, Rust and the oracle agree to ~2e-7 relative at `result_norm`.
  Do not re-enable flash and re-litigate this.
- **Fixture:** `/tmp/opencode/qwen4exp-fixture.gguf`,
  sha256 `eb8f84da8b0b35d4d56b178ede5c50cdd9bb88efa60643d73bed651b22e9d3fe`
  (68320 bytes). Regenerate with the `#[ignore]`d
  `write_qwen4exp_fixture_for_oracle` test; it is not committed.

## Instrumentation

`llama-graph-cb-trace.patch` patches `llm_graph_context::cb()` so that, when
`QWEN4EXP_TRACE` is set in the environment, every `cb(tensor, name, il)` call
gives the tensor a unique ggml name:

```
<name>[.<il>].<occ>      e.g. hc_norm.2.1  (layer 2, 2nd hc_mix call)
```

`occ` counts distinct tensors cb'd under the same `(name, il)` in build order
and is reset at the start of each graph build. This exists because
`build_hc_mix` is invoked twice per layer with the same names (attention mixer
then FFN mixer); `occ == 0` is the attention mixer, `occ == 1` the FFN mixer.
The name is set **after** `cb_func()`, because llama.cpp's own graph callback
(`llama_context::graph_get_cb`) also calls `ggml_set_name`.

The patch is local instrumentation only — do not upstream it. To revert:
`git -C llama.cpp checkout src/llama-graph.cpp`.

## Harness

`qwen4exp_trace.cpp` installs `llama_context_params.cb_eval`, matches the target
names, reads each tensor back to the host right after it is computed (respecting
its `nb` strides), and writes one CSV. It requests **every prompt token as an
output** (`batch.logits[i] = 1`) so llama.cpp skips its `inp_out_ids` row
reduction and every captured tensor spans all `n_tokens` — which is what the
Rust `Qwen4ExpTrace` captures.

```sh
clang++ -O2 -std=c++17 \
    -I llama.cpp/include -I llama.cpp/ggml/include \
    -o qwen4exp_trace qwen4exp_trace.cpp \
    -L llama.cpp/build/bin -lllama -lggml -lggml-base -lggml-cpu \
    -Wl,-rpath,$PWD/llama.cpp/build/bin

# per probe (prompt is the comma-separated token ids)
./qwen4exp_trace model.gguf "1,2,3" probe_1_2_3.trace.csv
```

The `n_ctx` / `n_batch` are 512 and the KV cache is pinned to **F32**
(`type_k = type_v = GGML_TYPE_F32`) to match `ref_probe.c` and the Rust
`Qwen4ExpCache`; flash attention is disabled (see Provenance). Values in the
traces are `float` printed with `%.9g`.

### Regenerating the committed traces

The whole sequence above — apply `llama-graph-cb-trace.patch`, configure and
build with cmake, compile `qwen4exp_trace.cpp`, then emit one trace per row of
`../manifest.txt` — is scripted in `apply_and_build.sh`:

```sh
# ./apply_and_build.sh <llama.cpp-dir> <fixture.gguf> <out-dir>
./apply_and_build.sh ~/llama.cpp /tmp/qwen4exp-fixture.gguf /tmp/qwen4exp-traces
```

It expects `<llama.cpp-dir>` at `972d2313…` (it only warns, it does not stop, if
the checkout is elsewhere) and writes `<out-dir>/probe_*.trace.csv`.

## Dump format

```
name,layer,phase,occ,ne0,ne1,ne2,ne3,index,value
```

| column | meaning |
|--------|---------|
| `name` | cb() capture name (`hc_norm`, `hc_gate`, `hc_mixed`, `hc_inject`, `hc_combine`, `linear_attn_out`, `attn_output`, `ffn_out`, `l_last`, `result_norm`, …) |
| `layer` | layer index, `-1` for head/global tensors |
| `phase` | `mix_attn`/`mix_ffn`/`combine_attn`/`combine_ffn`/`mixer`/`mixer_pre`/`ffn`/`head`/`logits`/`init`/`input_embed`/`gdn_inner` |
| `occ` | occurrence of `(name, layer)` in build order (0 or 1) |
| `ne0..ne3` | ggml shape (`ne[0]` … `ne[3]`) |
| `index` | row-major element index, **dim 0 fastest** — the same flat order as Rust `Qwen4ExpTrace.data` |
| `value` | `%.9g` |

## Mapping to the Rust `Qwen4ExpTrace`

`data[i]` in Rust lines up element-for-element with `index == i` here for the
same tensor. The join key is `(name, layer, phase)`:

| oracle `(name, layer, phase)` | Rust `(name, layer, phase)` | notes |
|-------------------------------|-----------------------------|-------|
| `hc_norm/hc_gate/hc_mixed/hc_inject`, `mix_attn` | same | `occ == 0` |
| `hc_norm/hc_gate/hc_mixed/hc_inject`, `mix_ffn` | same | `occ == 1` |
| `linear_attn_out`, `mixer` (layers 0-2) | `linear_attn_out`, `mixer` | GDN recurrent layers |
| `attn_output`, `mixer` (layer 3) | `attn_output`, `mixer` | QSA compressed-attention layer (compress ratio 2) |
| `ffn_out`, `ffn` | `ffn_out`, `ffn` | all layers |
| `hc_combine`, `combine_attn` | `hc_combine`, `combine_attn` | after attention |
| **`l_last`, `combine_ffn`** | **`hc_combine`, `combine_ffn`** | llama.cpp cb()s the second combine as `l_last` on the same tensor, so it is only observable as `l_last` |
| `result_norm`, `head` | `result_norm`, `head` | head mixer output |

Extra rows that Rust does not trace (useful for bisection, ignore when joining):
`hc_init`/`init`, `model.input_embed`/`input_embed`, `final_output`/`mixer_pre`
(GDN output before `ssm_out`), `attn_output`/`gdn_inner` (delta-net inner
attention on recurrent layers; the Rust mixer for those layers is
`linear_attn_out`), the head mixer's `hc_norm`/`hc_gate` (`layer = -1`,
`phase = head`), and `result_output`/`logits`.

### Notes for the bisection

- **Full-graph vs reduced-graph.** The committed `probe_*.logits` come from
  `ref_probe.c`, which requests only the last token's logits (`inp_out_ids`
  reduction). These traces request all outputs. The two differ only in the last
  layer's FFN/combine and the head, by **≤ 1.0e-6 absolute** (f32 matmul
  blocking), far below the ~1e-3 residual. The traces are the full-graph
  variant precisely because Rust is a full-graph implementation.
- **Layer 3 has no `linear_attn_out`** (it is QSA compressed attention; the
  fixture's `compress_ratios = [0,0,0,2]` makes `compress_ratios[3] = 2` the only
  compressed-attention layer). `linear_attn_out` is present for layers 0-2.
- The head mixer's `hc_mixed` tensor is the same tensor as `result_norm`, so it
  appears only as `result_norm`.
- `result_output` for the last token equals the harness's logits exactly; it is
  a useful self-consistency check.
- **QSA selection tie-break (known, bounded, intentional).** `qsa_select_topk`
  keeps the *earlier* position on an exact score tie; `ggml_top_k`'s non-stable
  `partial_sort` keeps the later. On the `[0..11]` probe this fires at
  positions 5/7/9/11, where the budget cuts a block whose cells all share the
  pooled block score. It moves the layer-3 `attn_output` by 8.2e-6 relative
  (3.6e-4 absolute); forcing the oracle's cells drops that to 2.6e-7 and leaves
  the final logits at ~2e-7 either way. The tie-break is unspecified upstream
  and the difference is negligible in the logits, so Rust's order is kept on
  purpose — do not change it to match the oracle.

## History

[`BISECT_FINDINGS.md`](BISECT_FINDINGS.md) is the closed historical diagnosis
these traces were collected for.
