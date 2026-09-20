# `qwen4exp` tiny-fixture oracle set

Reference outputs from the pinned llama.cpp build
`972d2313bc0bf0a45f634f77d95c9fb03aeab12c` for the tiny synthetic `qwen4exp`
fixture (4 layers, deliberate asymmetries: `n_embd != hc`, `n_head != n_kv`;
layers 0-2 gated DeltaNet with PLE on layer 2, and layer 3 QSA compressed
attention (compress ratio 2)). The
fixture bytes are written by `write_qwen4exp_model_gguf` (in-crate) and its
pinned port `common::write_tiny_qwen4exp_gguf`; `tests/qwen4exp_fixture_drift.rs`
pins the port against the same FNV-1a value the in-crate test pins over its writer's bytes (kept in sync by convention; see the test's doc).

The KV cache is pinned to **F32** and flash attention is **disabled** in every
harness (`ref_probe.c`, `ref_oracle.c`, `trace/qwen4exp_trace.cpp`,
`trace/real_weights_oracle.cpp`, `discriminating/qe_batch.c`); see
`trace/README.md` for why. Do not regenerate these with llama.cpp defaults.

## Contents

| Path | What | Consumer |
|------|------|----------|
| `manifest.txt` + `probe_*.logits` | five prompts and the oracle's full-vocab logits at the last position | in-crate `engine::tests::qwen4exp_matches_llama_cpp_reference` (per-probe and differencing assertions); `tests/qwen4exp_oracles.rs` (prompt index for the trace set) |
| `greedy.tokens` | 32-token greedy continuation from `[1, 2, 3]` | in-crate `qwen4exp_matches_llama_cpp_reference` (token-for-token) |
| `discriminating/` | five searched prompts whose reference logits separate 2.2x wider than `manifest.txt` (5.2495e-3 vs 2.368e-3), the stronger differencing oracle | `tests/qwen4exp_oracles.rs` |
| `trace/*.trace.csv` | per-node activation dumps; the `result_output` block carries the oracle's logits at every prompt position | `tests/qwen4exp_oracles.rs` (prefix-prefill parity at every position) |
| `ref_probe.c` | the harness that produced `probe_*.logits` | regeneration only |
| `ref_oracle.c` | the harness that produced `greedy.tokens` | regeneration only |

## `greedy.tokens` is degenerate, deliberately

`greedy.tokens` is 32 copies of token `1`, and the fixture's argmax is token `1`
at every committed probe. The greedy check therefore only exercises "stays on
token 1"; it is not a test of argmax selection. This is a property of the
fixture, not a weak reference: the weights are all-positive values in
`[0.1, 1.0)` and the output head is dominated by a constant term (see
`discriminating/README.md`), so a search over tens of thousands of candidate
prompts found no prompt that moves the argmax. Regenerating `greedy.tokens` for
a "varying argmax" prompt is therefore impossible on this fixture. Argmax
selection is exercised against the real checkpoint by the opt-in
`tests/qwen4exp_gpu.rs` real-model test, and input dependence is pinned by the
logit probes above, not by the token stream.
