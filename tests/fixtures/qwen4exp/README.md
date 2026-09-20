# `qwen4exp` tiny-fixture oracle set

Committed reference outputs for the tiny synthetic `qwen4exp` fixture (4 layers,
deliberate asymmetries: `n_embd != hc`, `n_head != n_kv`; layers 0-2 gated
DeltaNet with PLE on layer 2, and layer 3 QSA compressed attention (compress
ratio 2)). The fixture bytes are written by `write_qwen4exp_model_gguf`
(in-crate) and its pinned port `common::write_tiny_qwen4exp_gguf`;
`tests/qwen4exp_fixture_drift.rs` pins the port against the same FNV-1a value
the in-crate test pins over its writer's bytes (kept in sync by convention; see
the test's doc).

The reference data here — `probe_*.logits`, `greedy.tokens`, `disc_*.logits`,
and `trace/*.trace.csv` — was captured once from a fixed reference build and is
retained as **opaque test vectors**. The harnesses that produced it are not
committed, so there is nothing to rebuild; treat the values as immutable
reference constants. Do not regenerate these against any engine's defaults.

## Contents

| Path | What | Consumer |
|------|------|----------|
| `manifest.txt` + `probe_*.logits` | five prompts and the reference build's full-vocab logits at the last position | in-crate qwen4exp reference test (per-probe and differencing assertions); `tests/qwen4exp_oracles.rs` (prompt index for the trace set) |
| `greedy.tokens` | 32-token greedy continuation from `[1, 2, 3]` | in-crate qwen4exp reference test (token-for-token) |
| `discriminating/` | five searched prompts whose reference logits separate 2.2x wider than `manifest.txt` (5.2495e-3 vs 2.368e-3), the stronger differencing oracle | `tests/qwen4exp_oracles.rs` |
| `trace/*.trace.csv` | per-node activation dumps; the `result_output` block carries the reference logits at every prompt position | `tests/qwen4exp_oracles.rs` (prefix-prefill parity at every position) |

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
