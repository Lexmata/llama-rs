# qwen4exp trace bisection — findings (2026-09-17)

> **Status: CLOSED historical diagnosis.** Kept as the record of the bisection
> method and the pre-fix numbers; do not read it as open work. Both findings it
> raised are resolved. §2's position-indexed embedding lookup was fixed — the
> token embedding is now gathered by token id. §3–4's layer-3 QSA residual was
> traced to the oracle's default `flash_attn_type = AUTO`, which casts the
> pinned F32 K/V to F16, not to a port bug (see `README.md` Provenance and the
> QSA tie-break note). The current behaviour lives in `AGENTS.md`,
> `docs/MODEL_COMPATIBILITY.md` and `CHANGELOG.md`.
>
> Originally: diagnosis only; no production code changed, no commit.

## 1. Four of the five Rust traces do not correspond to their probe prompt

The Rust trace for `probe_<tokens>.csv` is a forward of the **token prefix
`[0, 1, …, k-1]`**, not of `tokens`:

- `rust probe_1_2` (`hc_norm,0,mix_attn`, 96 rows) is byte-identical to
  `oracle probe_0_1_2_…_11`'s first 96 rows (`maxabs = 0.0`), and differs from
  `oracle probe_1_2` by 1.32.
- Same for `probe_1_2_3`, `probe_5_6_7_8`, `probe_20_…_26`.
- `probe_0_1_2_…_11` is the only file whose tokens *are* `0..11`, so it is the
  only apples-to-apples comparison.

The committed harness reproduces the files exactly
(`QWEN4EXP_TRACE_OUT=… cargo test --release --lib
dump_qwen4exp_trace_for_oracle`), and the oracle files were validated against
the committed logits (`result_output` last token vs `probe_*.logits`:
≤ 9.6e-7). So the mismatch is in the Rust forward, not in the data.

## 2. Cause: token embedding is indexed by sequence position, not token id

- `Qwen4ExpModel::embed_tokens` (`src/model/qwen4exp.rs:2591-2612`) returns the
  **whole** `token_embd.weight` table; `tokens` is only bounds-checked.
- `run_impl` (`src/model/qwen4exp.rs:2802-2813`) then reads
  `d[(e*hc+c)*n + t] = emb[t * n_embd + e]` — `t` is the position, so token id
  is ignored and the embedding of token `t` is the table row `t`.
- Oracle: `build_inp_embd(model.tok_embd)` at
  `docs/plans/qwen4exp-oracle/qwen4exp.cpp:362` gathers rows by token id
  (`ggml_get_rows(tok_embd, inp_tokens)`).
- The PLE n-gram path *does* use real token ids (`ple_row_indices`,
  `src/model/qwen4exp.rs:2617-2644`), so a run mixes position-indexed
  embeddings with token-indexed PLE. The fixture's only PLE layer is layer 2
  (`qwen4exp.ple.layers = [2]`, `src/model/qwen4exp.rs:4600`), which is exactly
  where the two prompts first diverge (layers 0-1 agree, layer 2 onwards does
  not).

### Evidence from the parity test (`src/engine.rs:4604`)

| prompt | rel |
|---|---|
| `[0..11]` (position == token id) | **6.07e-7** |
| `[1,2]` | 9.54e-5 |
| `[1,2,3]` | 1.28e-4 |
| `[5,6,7,8]` | 3.75e-4 |
| `[20..26]` | 4.73e-4 |

The reported ~6e-4 "context-dependent" residual is this bug: each probe
computes a different (wrong) token stream. On the one prompt where positions
equal token ids the residual collapses to ~6e-7.

## 3. First in-op divergence on the valid probe `[0..11]`

n_tokens=12, dim=16, hc=3, f32. Full-token oracle (ne1=12; the `inp_out_ids`
last-token reduction does **not** apply here because the harness requests every
token as output), so no last-token restriction was needed.

| layer | tensor | phase | max_abs | max\|ref\| | rel |
|---|---|---|---|---|---|
| 0 | hc_norm | mix_attn | 2.4e-7 | 1.59 | 1.5e-7 |
| 0 | linear_attn_out | mixer | 4.7e-7 | 2.25 | 2.1e-7 |
| 0 | hc_combine | combine_attn | 9.6e-7 | 5.39 | 1.8e-7 |
| 0 | ffn_out | ffn | 3.1e-5 | 164 | 1.9e-7 |
| 1 | hc_combine | combine_attn | 6.2e-5 | 334 | 1.9e-7 |
| 2 | hc_combine | combine_attn | 1.8e-4 | 656 | 2.8e-7 |
| 3 | **attn_output** | **mixer** | **1.44e-2** | **43.9** | **3.28e-4** |
| 3 | hc_combine | combine_attn | 2.89e-2 | 1047 | 2.76e-5 |
| 3 | hc_norm | mix_ffn | 9.84e-6 | 1.01 | 9.7e-6 |
| 3 | ffn_out | ffn | 1.83e-4 | 158 | 1.2e-6 |
| -1 | result_norm | head | 5.19e-6 | 0.904 | 5.7e-6 |

Layers 0-2 are f32-exact (~2e-7 relative). The first tensor to cross 1e-6 **and**
1e-4 is layer 3's mixer output (`attn_output`, the QSA compressed-attention
path, `compress_ratios[3] = 2`). The error is spread over all 12 tokens
(2e-3 … 1.4e-2 abs), so it is not a token-reduction artifact. It attenuates to
6.07e-7 in the final logits.

## 4. What would name the layer-3 cause

The layer-3 mixer is the only QSA layer. To decide between (a) a discrete
top-k block-selection difference (`qsa_select_topk`,
`src/model/qwen4exp.rs:1845`, vs the oracle's `ggml_top_k` — a near-tie can
flip a block and move the output by O(1e-2)) and (b) a numeric indexer
score/rotation difference, trace per token: the indexer block scores, the
expanded scores, and the selected `cells` on the Rust side, and the oracle's
`qsa->cell_blk` / `qsa->k_idxs` (`llama-memory-hybrid-idx.cpp:543-566`,
`build_qsa_top_k`). A selected-cell trace is the smallest addition that settles
it.

## 5. Fixture degeneracy

The weights are all-positive (`qe_fill ∈ [0.1,1.0)`), so reference logits
separate by ≤ 5.25e-3 across wildly different prompts. That is why the
`rel < 1e-3` / differencing `< 2e-3` gates in `src/engine.rs:4681,4748` pass
despite the wrong-token forward, and why `greedy.tokens` is all `1`.

Verdict: the fixture is degenerate enough to mask the embedding bug and to
inflate the apparent "residual". It is **not** the cause of the residual — the
embedding lookup is, and it must be fixed regardless. Regenerating with
zero-mean / structured weights *is* warranted afterwards, because it is the
only way to tell whether the layer-3 QSA difference (3.3e-4 rel) is a real port
bug or a benign top-k tie flip; the current fixture cannot discriminate.
