//! Default oracle-parity tests for `qwen4exp` that consume the two committed
//! reference sets under `tests/fixtures/qwen4exp/` which previously had no
//! automated consumer.
//!
//! `manifest.txt` + `probe_*.logits` are already consumed by the in-crate
//! `qwen4exp_matches_llama_cpp_reference` test. This file consumes:
//!
//! * `trace/*.trace.csv` — the pinned llama.cpp build's per-node activation
//!   dumps. The per-layer rows need the crate-internal `run_with_trace`, but
//!   the `result_output` logits block is reachable through the public `Model`
//!   API: the harness requests every prompt token as an output, so the trace
//!   carries the oracle's logits at *every* position. Forwarding each prefix
//!   as one causal prefill must reproduce the oracle's logits at that
//!   position, which pins the position-dependent state (RoPE, KV cache, GDN
//!   state, PLE n-gram window) at every step rather than only at the final
//!   one. (That is strictly stronger than `probe_*.logits`, which is the last
//!   position alone. It is a prefill oracle, so it deliberately does not
//!   assert anything about single-token decode steps.)
//! * `discriminating/` — five hill-climbed probes whose reference logits
//!   separate 2.2x wider than `manifest.txt` (5.2495e-3 vs 2.368e-3). The
//!   differencing assertion here is the stronger oracle.
//!
//! Both sets come from llama.cpp `972d2313bc0bf0a45f634f77d95c9fb03aeab12c`
//! with the KV cache pinned to F32 and flash attention disabled; provenance is
//! in `trace/README.md` and `discriminating/README.md`. The per-probe
//! `1e-5` relative gate is a regression ceiling, not a bit-exactness claim:
//! the committed probes measure `<= 2.6e-7` relative against the same oracle.

mod common;

use llama_rs::{Engine, EngineConfig};

/// First-maximum argmax, matching the oracle harness's `>` scan (Rust's
/// `max_by` returns the *last* maximum on a tie).
fn argmax(v: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, &x) in v.iter().enumerate().skip(1) {
        if x > v[best] {
            best = i;
        }
    }
    best as u32
}

/// Worst absolute and relative deviation of `ours` from `theirs`, relative to
/// the oracle's own peak magnitude.
fn deviation(ours: &[f32], theirs: &[f32]) -> (f32, f32) {
    assert_eq!(ours.len(), theirs.len(), "vocab width must match");
    let max_abs = ours
        .iter()
        .zip(theirs)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let max_ref = theirs
        .iter()
        .fold(0.0f32, |m, v| m.max(v.abs()))
        .max(f32::MIN_POSITIVE);
    (max_abs, max_abs / max_ref)
}

fn load(path: &str) -> Engine {
    Engine::load(EngineConfig {
        model_path: path.to_string(),
        temperature: 0.0,
        max_tokens: 1,
        max_context_len: Some(64),
        ..Default::default()
    })
    .unwrap_or_else(|e| panic!("qwen4exp fixture load failed: {e}"))
}

fn read_logits(path: &str) -> Vec<f32> {
    std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("read reference logits {path}: {e}"))
        .split_whitespace()
        .map(|v| v.parse::<f32>().expect("parse reference logit"))
        .collect()
}

fn manifest_prompt(line: &str) -> (Vec<u32>, String) {
    let mut parts = line.split_whitespace();
    let prompt = parts
        .next()
        .expect("prompt column")
        .split(',')
        .map(|t| t.parse::<u32>().expect("prompt token id"))
        .collect();
    let file = parts.next().expect("logits file column").to_string();
    (prompt, file)
}

/// The `result_output` logits block of one oracle trace, flattened as
/// `[position, vocab]` in the oracle's flat index order (dim 0 fastest).
fn trace_logits(path: &str) -> (usize, usize, Vec<f32>) {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    let mut vocab = 0usize;
    let mut n_tokens = 0usize;
    let mut flat: Vec<Option<f32>> = Vec::new();
    for (row, line) in text.lines().enumerate().skip(1) {
        let cols: Vec<&str> = line.split(',').collect();
        if cols.first() != Some(&"result_output") {
            continue;
        }
        if cols.len() < 10 {
            panic!(
                "{path}: malformed result_output row {row} ({} columns, need >= 10): {line:?}",
                cols.len()
            );
        }
        let parse = |col: usize, what: &str| -> usize {
            cols[col]
                .parse::<usize>()
                .unwrap_or_else(|e| panic!("{path}: row {row} {what} column {:?}: {e}", cols[col]))
        };
        let ne0 = parse(4, "ne0");
        let ne1 = parse(5, "ne1");
        let index = parse(8, "index");
        let value: f32 = cols[9]
            .parse()
            .unwrap_or_else(|e| panic!("{path}: row {row} value column {:?}: {e}", cols[9]));
        if vocab == 0 {
            vocab = ne0;
            n_tokens = ne1;
            flat = vec![None; vocab * n_tokens];
        }
        assert_eq!(
            (ne0, ne1),
            (vocab, n_tokens),
            "{path}: trace shape must be stable"
        );
        assert!(
            index < flat.len(),
            "{path}: row {row} index {index} out of range for a {vocab}x{n_tokens} block"
        );
        flat[index] = Some(value);
    }
    assert!(vocab > 0, "{path}: no result_output rows");
    (
        vocab,
        n_tokens,
        flat.into_iter()
            .map(|v| v.expect("every result_output element present"))
            .collect(),
    )
}

#[test]
fn qwen4exp_trace_logits_match_at_every_position() {
    const REF_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/qwen4exp");
    let (_dir, path) = common::write_tiny_qwen4exp_gguf();
    let path = path.to_string_lossy().into_owned();
    let engine = load(&path);
    let manifest = std::fs::read_to_string(format!("{REF_DIR}/manifest.txt"))
        .expect("read the committed probe manifest");

    let mut checked = 0usize;
    for line in manifest.lines().filter(|l| !l.trim().is_empty()) {
        let (prompt, logits_file) = manifest_prompt(line);
        let stem = logits_file
            .strip_suffix(".logits")
            .expect("manifest file column ends in .logits");
        let trace_path = format!("{REF_DIR}/trace/{stem}.trace.csv");
        let (vocab, n_tokens, theirs) = trace_logits(&trace_path);
        assert_eq!(
            n_tokens,
            prompt.len(),
            "{trace_path}: trace positions must match the prompt"
        );

        // One causal prefill per prefix: `forward(prompt[..=p])` returns the
        // logits at position `p`, matching how the oracle computes the same
        // position (a single left-to-right graph over the prompt).
        for p in 0..prompt.len() {
            let mut ctx = engine.create_inference_context();
            let logits = engine
                .model()
                .forward(&prompt[..=p], &mut ctx)
                .expect("qwen4exp prefix forward must not fail");
            let ours = logits.as_f32().unwrap();
            let block = &theirs[p * vocab..(p + 1) * vocab];
            assert_eq!(ours.len(), vocab, "{trace_path}: vocab width");
            assert_eq!(
                argmax(ours),
                argmax(block),
                "{trace_path}: argmax at position {p} (prompt {prompt:?})"
            );
            let (max_abs, rel) = deviation(ours, block);
            assert!(
                rel < 1e-5,
                "{trace_path}: position {p} diverged (max_abs {max_abs}, rel {rel})"
            );
            checked += 1;
        }
    }
    assert!(
        checked > 0,
        "the trace set must carry at least one position"
    );
    eprintln!("qwen4exp trace parity: {checked} positions across the committed traces");
}

/// The committed trace is a **prefix-prefill** oracle (one left-to-right
/// graph over the prompt), while production generation decodes one token at a
/// time over a persistent context. The two must agree exactly: every position
/// depends only on the tokens at or before it, and the PLE n-gram window, GDN
/// state and QSA cache are all carried by `Qwen4ExpState`. This pins that
/// equivalence so a chunk-boundary regression (a per-chunk reset, a reused
/// base position, or a left-aligned PLE conv history) fails here instead of
/// silently drifting from the prefill oracle, and independently re-checks the
/// incremental path against the same per-position logits.
#[test]
fn qwen4exp_incremental_decode_matches_prefix_prefill() {
    const REF_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/qwen4exp");
    let (_dir, path) = common::write_tiny_qwen4exp_gguf();
    let path = path.to_string_lossy().into_owned();
    let engine = load(&path);
    let manifest = std::fs::read_to_string(format!("{REF_DIR}/manifest.txt"))
        .expect("read the committed probe manifest");

    let mut checked = 0usize;
    for line in manifest.lines().filter(|l| !l.trim().is_empty()) {
        let (prompt, logits_file) = manifest_prompt(line);
        let stem = logits_file
            .strip_suffix(".logits")
            .expect("manifest file column ends in .logits");
        let trace_path = format!("{REF_DIR}/trace/{stem}.trace.csv");
        let (vocab, n_tokens, theirs) = trace_logits(&trace_path);
        assert_eq!(n_tokens, prompt.len(), "{trace_path}: trace positions");

        // One causal prefill per prefix, a fresh context each time: exactly how
        // the oracle's positions were produced.
        let mut pre: Vec<Vec<f32>> = Vec::new();
        for p in 0..prompt.len() {
            let mut ctx = engine.create_inference_context();
            let logits = engine
                .model()
                .forward(&prompt[..=p], &mut ctx)
                .expect("qwen4exp prefix forward must not fail");
            pre.push(logits.as_f32().unwrap().to_vec());
        }
        // Incremental decode: one token per call on one persistent context.
        let mut inc: Vec<Vec<f32>> = Vec::new();
        let mut ctx = engine.create_inference_context();
        for &tok in &prompt {
            let logits = engine
                .model()
                .forward(&[tok], &mut ctx)
                .expect("qwen4exp incremental forward must not fail");
            inc.push(logits.as_f32().unwrap().to_vec());
        }

        for p in 0..prompt.len() {
            assert_eq!(pre[p].len(), vocab, "{trace_path}: vocab width");
            for (i, (a, b)) in pre[p].iter().zip(inc[p].iter()).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "{trace_path}: position {p} logit {i} differs between prefix-prefill \
                     ({a}) and incremental decode ({b})"
                );
            }
            let block = &theirs[p * vocab..(p + 1) * vocab];
            assert_eq!(
                argmax(&inc[p]),
                argmax(block),
                "{trace_path}: incremental argmax at position {p}"
            );
            let (max_abs, rel) = deviation(&inc[p], block);
            assert!(
                rel < 1e-5,
                "{trace_path}: incremental decode at position {p} vs oracle \
                 (max_abs {max_abs}, rel {rel})"
            );
            checked += 1;
        }
    }
    assert!(
        checked > 0,
        "the trace set must carry at least one position"
    );
    eprintln!(
        "qwen4exp incremental decode: {checked} positions bit-identical to prefix-prefill \
         and within 1e-5 of the oracle"
    );
}

#[test]
fn qwen4exp_discriminating_probes_are_input_dependent() {
    const DISC_DIR: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/qwen4exp/discriminating"
    );
    let (_dir, path) = common::write_tiny_qwen4exp_gguf();
    let path = path.to_string_lossy().into_owned();
    let engine = load(&path);
    let manifest = std::fs::read_to_string(format!("{DISC_DIR}/manifest.txt"))
        .expect("read the discriminating manifest");

    let mut probes: Vec<(Vec<u32>, Vec<f32>, Vec<f32>)> = Vec::new();
    for line in manifest.lines().filter(|l| !l.trim().is_empty()) {
        let (prompt, logits_file) = manifest_prompt(line);
        let theirs = read_logits(&format!("{DISC_DIR}/{logits_file}"));
        let mut ctx = engine.create_inference_context();
        let ours = engine
            .model()
            .forward(&prompt, &mut ctx)
            .expect("discriminating probe must forward")
            .as_f32()
            .unwrap()
            .to_vec();
        assert_eq!(
            argmax(&ours),
            argmax(&theirs),
            "greedy token must match the oracle for prompt {prompt:?}"
        );
        let (max_abs, rel) = deviation(&ours, &theirs);
        assert!(
            rel < 1e-5,
            "probe {prompt:?} diverged (max_abs {max_abs}, rel {rel})"
        );
        probes.push((prompt, ours, theirs));
    }
    assert!(
        !probes.is_empty(),
        "the discriminating manifest must carry a probe"
    );

    // Differencing cancels any constant offset: if `ours(p) - ours(q)`
    // tracks `ref(p) - ref(q)` to f32 noise, the context-dependent path is
    // sound. `diff_rel` below normalizes the worst pair-difference error by
    // the largest single-probe `|ref|` logit -- the oracle's absolute scale,
    // not its input dependence. `ref_dependence` is recorded separately and
    // asserted above 4e-3 so the probe set really discriminates inputs: it
    // separates 5.2495e-3, 2.2x `manifest.txt`.
    let mut diff_worst = 0.0f32;
    let mut ref_dependence = 0.0f32;
    let mut worst_pair = (Vec::new(), Vec::new());
    for i in 0..probes.len() {
        for j in (i + 1)..probes.len() {
            let (pi, oi, ri) = &probes[i];
            let (pj, oj, rj) = &probes[j];
            let mut pair_diff = 0.0f32;
            let mut pair_ref = 0.0f32;
            for k in 0..oi.len() {
                pair_diff = pair_diff.max(((oi[k] - oj[k]) - (ri[k] - rj[k])).abs());
                pair_ref = pair_ref.max((ri[k] - rj[k]).abs());
            }
            if pair_diff > diff_worst {
                diff_worst = pair_diff;
                worst_pair = (pi.clone(), pj.clone());
            }
            ref_dependence = ref_dependence.max(pair_ref);
        }
    }
    let diff_rel = diff_worst
        / probes
            .iter()
            .map(|(_, _, r)| r.iter().fold(0.0f32, |m, v| m.max(v.abs())))
            .fold(0.0f32, f32::max);
    eprintln!(
        "qwen4exp discriminating parity: worst |Δours-Δref|={diff_worst} (rel {diff_rel}); \
         reference input dependence={ref_dependence} (pair {worst_pair:?})"
    );
    // The searched ceiling of this fixture is 5.2495e-3 (discriminating/README);
    // anything below that means the set or its reference logits were corrupted
    // and the differencing assertion has stopped proving input dependence.
    assert!(
        ref_dependence > 4e-3,
        "reference probes must separate by ~5.2e-3; got {ref_dependence}"
    );
    assert!(
        diff_rel < 1e-5,
        "context-dependent deltas must stay within the measured bound; got \
         |Δours-Δref|_rel {diff_rel} (|Δours-Δref|_max {diff_worst}, ref \
         dependence {ref_dependence}, pair {worst_pair:?})"
    );
}
