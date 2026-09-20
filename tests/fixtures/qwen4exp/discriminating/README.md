# Discriminating qwen4exp probes

Reference logits for five token sequences chosen so their logits separate as
widely as this fixture allows, for use as the differencing oracle in the
qwen4exp numerical bisection. The committed five probes in `../manifest.txt`
vary by only **2.368e-3** (max pairwise `max_k |logit_p[k] - logit_q[k]|`),
which was the same size as the ~1e-3 residual at the time of the bisection —
too little to tell a context-dependent wiring error from the then-known
residual. This set separates by **5.2495e-3** (2.2x), the fixture's searched
ceiling.

## Provenance

Same as the sibling fixture: **llama.cpp
`972d2313bc0bf0a45f634f77d95c9fb03aeab12c`**, CPU-only Release, with the KV
cache pinned to **F32** (`../ref_probe.c`). The logits here are produced by
`../ref_probe.c` (single-output / reduced graph), so they are byte-comparable
with the existing `probe_*.logits`.

## Finding: the fixture's input-dependence ceiling

The fixture's weights are all-positive `qe_fill` values in `[0.1, 1.0)`, so the
output head is dominated by a constant term and the model is nearly
context-independent. A search over **tens of thousands of candidate prompts** (all singletons
and pairs, constant runs of every length, and random prompts for lengths up to
the 64-token context; then an extremisation hill-climb seeded from the widest
elementwise spreads) found **no pair exceeding 5.2495e-3 max-abs**, and the
hill-climb converged there. That is the ceiling, not a selection artifact: no
probe set on this fixture can separate more, so ~5.2e-3 is the strongest
differencing signal available.

## The set

`selected_probes.txt` lists the sequences (one comma-separated prompt per line,
in `disc_1..disc_5` order):

| probe | len | description |
|-------|-----|-------------|
| `disc_1` | 63 | hill-climbed sequence that holds the widest pairwise separation in row 0 |
| `disc_2` | 1 | `14`, the opposing extreme (single token, no history) |
| `disc_3` | 24 | random long sequence |
| `disc_4` | 64 | random sequence at the context limit |
| `disc_5` | 2 | `5,8` |

`manifest.txt` is drop-in compatible with the existing manifest format
(`<tokens> <file>`, whitespace-separated, no comments), so the same parser in
`src/engine.rs` can read it.

## Measured input dependence

`input_dependence.txt` (metric: max over pairs of `max_k |logit_p[k] - logit_q[k]|`):

```
max_pairwise_maxabs  0.0052495
min_pairwise_maxabs  0.00160789
mean_pairwise_maxabs 0.002836083
```

The full 5x5 matrix is in that file. `max = 5.2495e-3` is comfortably above
1e-3 and, at 2.2x the manifest set's 2.368e-3, is the best the fixture can do;
the current Rust-vs-oracle residual is ≤2.6e-7 (see `../trace/README.md`), far
below it. The `disc_1`/`disc_2` pair is the extreme.

## Regenerating

```sh
# the committed set (deterministic)
./make_discriminating.sh <llama.cpp-dir> <fixture.gguf>

# re-derive a set from scratch (stochastic; needs qe_batch.c compiled)
cc -O2 -I <llama.cpp>/include -I <llama.cpp>/ggml/include -o qe_batch qe_batch.c \
   -L <llama.cpp>/build/bin -lllama -lggml -lggml-base -lggml-cpu \
   -Wl,-rpath,<llama.cpp>/build/bin
python3 search_probes.py ./qe_batch <fixture.gguf>
```

`qe_batch.c` is a small in-process batch oracle (loads the model once, clears
the KV/recurrent state between prompts); it was verified to reproduce
`ref_probe` byte-for-byte. `search_probes.py` is the method that produced the
committed set; the set itself is frozen in `selected_probes.txt`.
