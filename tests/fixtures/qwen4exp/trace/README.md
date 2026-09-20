# qwen4exp per-layer reference traces

Per-layer hidden-state dumps for the five committed probes in `../manifest.txt`,
captured from a fixed reference build with a small graph-eval capture. These are
the reference side of the qwen4exp numerical bisection; the Rust side's
`Qwen4ExpModel::run_with_trace` emits the matching `Qwen4ExpTrace` rows.

## Provenance

- **Reference data:** the `*.trace.csv` files are committed reference vectors
  captured once from a fixed reference build (CPU-only Release). The capture
  harness is not committed, so there is nothing to rebuild; treat the rows as
  immutable reference constants.
- **Fixture:** `/tmp/opencode/qwen4exp-fixture.gguf`,
  sha256 `eb8f84da8b0b35d4d56b178ede5c50cdd9bb88efa60643d73bed651b22e9d3fe`
  (68320 bytes). Regenerate with the `#[ignore]`d
  `write_qwen4exp_fixture_for_oracle` test; it is not committed.
- **Attention numerics:** the KV cache is **F32** in the Rust
  `Qwen4ExpCache`, and the committed capture matches it. An earlier capture
  used a lower-precision attention path that cast the pinned F32 K/V to F16,
  producing a spurious ~3.3e-4 relative layer-3 `attn_output` residual. With the
  corrected capture, Rust and the reference agree to ~2e-7 relative at
  `result_norm`.

## Capture

The reference capture requests **every prompt token as an output** so that each
captured tensor spans all `n_tokens` — which is what the Rust `Qwen4ExpTrace`
captures — and reads each tensor back to the host right after it is computed.
Values in the traces are `float` printed with `%.9g`.

## Dump format

```
name,layer,phase,occ,ne0,ne1,ne2,ne3,index,value
```

| column | meaning |
|--------|---------|
| `name` | capture name (`hc_norm`, `hc_gate`, `hc_mixed`, `hc_inject`, `hc_combine`, `linear_attn_out`, `attn_output`, `ffn_out`, `l_last`, `result_norm`, …) |
| `layer` | layer index, `-1` for head/global tensors |
| `phase` | `mix_attn`/`mix_ffn`/`combine_attn`/`combine_ffn`/`mixer`/`mixer_pre`/`ffn`/`head`/`logits`/`init`/`input_embed`/`gdn_inner` |
| `occ` | occurrence of `(name, layer)` in build order (0 or 1) |
| `ne0..ne3` | tensor shape (`ne[0]` … `ne[3]`) |
| `index` | row-major element index, **dim 0 fastest** — the same flat order as Rust `Qwen4ExpTrace.data` |
| `value` | `%.9g` |

The `occ` column exists because the hyper-connection mixer is invoked twice per
layer with the same names (attention mixer then FFN mixer); `occ == 0` is the
attention mixer, `occ == 1` the FFN mixer. The capture counts distinct tensors
under the same `(name, layer)` in build order and resets the count at the start
of each graph build.

## Mapping to the Rust `Qwen4ExpTrace`

`data[i]` in Rust lines up element-for-element with `index == i` here for the
same tensor. The join key is `(name, layer, phase)`:

| reference `(name, layer, phase)` | Rust `(name, layer, phase)` | notes |
|-------------------------------|-----------------------------|-------|
| `hc_norm/hc_gate/hc_mixed/hc_inject`, `mix_attn` | same | `occ == 0` |
| `hc_norm/hc_gate/hc_mixed/hc_inject`, `mix_ffn` | same | `occ == 1` |
| `linear_attn_out`, `mixer` (layers 0-2) | `linear_attn_out`, `mixer` | GDN recurrent layers |
| `attn_output`, `mixer` (layer 3) | `attn_output`, `mixer` | QSA compressed-attention layer (compress ratio 2) |
| `ffn_out`, `ffn` | `ffn_out`, `ffn` | all layers |
| `hc_combine`, `combine_attn` | `hc_combine`, `combine_attn` | after attention |
| **`l_last`, `combine_ffn`** | **`hc_combine`, `combine_ffn`** | the reference capture names the second combine `l_last` on the same tensor, so it is only observable as `l_last` |
| `result_norm`, `head` | `result_norm`, `head` | head mixer output |

Extra rows that Rust does not trace (useful for bisection, ignore when joining):
`hc_init`/`init`, `model.input_embed`/`input_embed`, `final_output`/`mixer_pre`
(GDN output before `ssm_out`), `attn_output`/`gdn_inner` (delta-net inner
attention on recurrent layers; the Rust mixer for those layers is
`linear_attn_out`), the head mixer's `hc_norm`/`hc_gate` (`layer = -1`,
`phase = head`), and `result_output`/`logits`.

### Notes for the bisection

- **Full-graph vs reduced-graph.** The committed `probe_*.logits` come from the
  reduced-graph capture, which requests only the last token's logits. These
  traces request all outputs. The two differ only in the last layer's
  FFN/combine and the head, by **≤ 1.0e-6 absolute** (f32 matmul blocking), far
  below the ~1e-3 residual. The traces are the full-graph variant precisely
  because Rust is a full-graph implementation.
- **Layer 3 has no `linear_attn_out`** (it is QSA compressed attention; the
  fixture's `compress_ratios = [0,0,0,2]` makes `compress_ratios[3] = 2` the only
  compressed-attention layer). `linear_attn_out` is present for layers 0-2.
- The head mixer's `hc_mixed` tensor is the same tensor as `result_norm`, so it
  appears only as `result_norm`.
- `result_output` for the last token equals the capture's logits exactly; it is
  a useful self-consistency check.
- **QSA selection tie-break (known, bounded, intentional).** `qsa_select_topk`
  keeps the *earlier* position on an exact score tie; the reference build's
  non-stable top-k keeps the later. On the `[0..11]` probe this fires at
  positions 5/7/9/11, where the budget cuts a block whose cells all share the
  pooled block score. It moves the layer-3 `attn_output` by 8.2e-6 relative
  (3.6e-4 absolute); forcing the reference's cells drops that to 2.6e-7 and
  leaves the final logits at ~2e-7 either way. The tie-break is unspecified by
  the reference build and the difference is negligible in the logits, so Rust's
  order is kept on purpose — do not change it to match the reference.

## History

[`BISECT_FINDINGS.md`](BISECT_FINDINGS.md) is the closed historical diagnosis
these traces were collected for.
