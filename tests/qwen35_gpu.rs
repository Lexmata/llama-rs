//! Streaming, hidden-only CUDA engine for Qwen3.5 (`GpuOnlyInference::from_source`).

#![cfg(feature = "cuda")]

mod common;

use std::path::PathBuf;
use std::sync::Arc;

use common::{Qwen35Dims, write_qwen35_safetensors_dir};
use llama_rs::backend::cpu::CpuBackend;
use llama_rs::backend::cuda::gpu_only::{GpuOnlyInference, GpuOnlyOptions};
use llama_rs::model::lora_merge::{LoraMergedSource, PeftLora};
use llama_rs::model::{Model, ModelSource, build_llama_model};
use llama_rs::safetensors::SafeTensorsLoader;

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/qwen35/hf_reference")
}

fn reference() -> serde_json::Value {
    let text = std::fs::read_to_string(fixture().join("reference.json")).unwrap();
    serde_json::from_str(&text).unwrap()
}

fn f32_list(v: &serde_json::Value) -> Vec<f32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect()
}

fn opts() -> GpuOnlyOptions {
    GpuOnlyOptions {
        keep_bf16: true,
        hidden_only: true,
    }
}

/// `max |got - want| <= rel * max(max |want|, 1)`.
fn assert_close(got: &[f32], want: &[f32], rel: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    assert!(
        got.iter().all(|v| v.is_finite()),
        "{what}: non-finite output"
    );
    let ref_max = want.iter().fold(0f32, |m, v| m.max(v.abs()));
    let tol = rel * ref_max.max(1.0);
    let max_diff = got
        .iter()
        .zip(want)
        .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(
        max_diff <= tol,
        "{what}: max |cuda - ref| = {max_diff:e} exceeds {tol:e} (ref max {ref_max})"
    );
}

fn token_ids() -> Vec<u32> {
    reference()["token_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect()
}

#[test]
fn tiny_fixture_cuda_last_hidden_matches_hf_merged() {
    let want = f32_list(&reference()["merged_last_hidden"]);
    let loader = SafeTensorsLoader::load(&fixture()).unwrap();
    let lora = PeftLora::load(&fixture().join("adapter"), loader.architecture()).unwrap();
    let merged = LoraMergedSource::new(&loader, &lora).unwrap();
    let config = merged.config().clone();
    let mut engine = GpuOnlyInference::from_source(&merged, &config, 64, opts()).unwrap();
    let got = engine.last_hidden(&token_ids()).unwrap();
    assert_close(&got, &want, 1e-4, "tiny merged last hidden");
}

#[test]
fn cuda_last_hidden_is_repeatable() {
    let loader = SafeTensorsLoader::load(&fixture()).unwrap();
    let config = loader.config().clone();
    let mut engine = GpuOnlyInference::from_source(&loader, &config, 64, opts()).unwrap();
    let tokens = token_ids();
    let first = engine.last_hidden(&tokens).unwrap();
    let second = engine.last_hidden(&tokens).unwrap();
    assert_eq!(first, second, "two calls on the same tokens differ");
    let other: Vec<u32> = tokens.iter().rev().map(|t| (t + 1) % 256).collect();
    let between = engine.last_hidden(&other).unwrap();
    assert_ne!(
        between, first,
        "different tokens gave the same hidden state"
    );
    let third = engine.last_hidden(&tokens).unwrap();
    assert_eq!(first, third, "an intervening call changed the result");
}

#[test]
fn real_dims_two_layer_cpu_cuda_parity() {
    let dir = tempfile::tempdir().unwrap();
    let dims = Qwen35Dims {
        hidden: 4096,
        layers_linear_then_full: (1, 1),
        heads: 16,
        kv_heads: 4,
        head_dim: 256,
        lin_k_heads: 16,
        lin_v_heads: 32,
        lin_head_dim: 128,
        intermediate: 12288,
        vocab: 512,
    };
    write_qwen35_safetensors_dir(dir.path(), &dims, 0x5eed);
    let tokens: Vec<u32> = (0..40u32).map(|i| (i * 37 + 11) % 512).collect();

    let loader = SafeTensorsLoader::load(dir.path()).unwrap();
    let want = {
        let model = build_llama_model(&loader).unwrap();
        let mut ctx = model.create_context(Arc::new(CpuBackend::new()));
        let h = model.hidden_states(&tokens, &mut ctx).unwrap();
        h.as_f32().unwrap().to_vec()
    };

    let config = loader.config().clone();
    let mut engine = GpuOnlyInference::from_source(&loader, &config, 64, opts()).unwrap();
    tracing::info!(vram_bytes = engine.vram_usage(), "real-dims fixture");
    eprintln!(
        "real-dims fixture weight VRAM: {} bytes",
        engine.vram_usage()
    );
    let got = engine.last_hidden(&tokens).unwrap();
    assert_close(&got, &want, 1e-3, "real-dims last hidden");
}

fn real_dims(layers_linear_then_full: (usize, usize)) -> Qwen35Dims {
    Qwen35Dims {
        hidden: 4096,
        layers_linear_then_full,
        heads: 16,
        kv_heads: 4,
        head_dim: 256,
        lin_k_heads: 16,
        lin_v_heads: 32,
        lin_head_dim: 128,
        intermediate: 12288,
        vocab: 512,
    }
}

#[test]
fn prefill_chunk_is_sixteen_tokens() {
    assert_eq!(llama_rs::backend::cuda::gpu_only::PREFILL_CHUNK, 16);
}

#[test]
fn chunked_matches_per_token_tiny() {
    let loader = SafeTensorsLoader::load(&fixture()).unwrap();
    let config = loader.config().clone();
    let mut engine = GpuOnlyInference::from_source(&loader, &config, 64, opts()).unwrap();
    let base = token_ids();
    for len in [1usize, 15, 16, 17, 40] {
        let tokens: Vec<u32> = (0..len)
            .map(|i| (base[i % base.len()] + i as u32 * 7) % 256)
            .collect();
        let want = engine.last_hidden_per_token(&tokens).unwrap();
        let got = engine.last_hidden(&tokens).unwrap();
        assert_close(
            &got,
            &want,
            1e-5,
            &format!("tiny chunked vs per-token, {len} tokens"),
        );
    }
}

#[test]
fn chunked_matches_per_token_real_dims() {
    let dir = tempfile::tempdir().unwrap();
    write_qwen35_safetensors_dir(dir.path(), &real_dims((1, 1)), 0x5eed);
    let tokens: Vec<u32> = (0..40u32).map(|i| (i * 37 + 11) % 512).collect();
    let loader = SafeTensorsLoader::load(dir.path()).unwrap();
    let config = loader.config().clone();
    let mut engine = GpuOnlyInference::from_source(&loader, &config, 64, opts()).unwrap();
    let want = engine.last_hidden_per_token(&tokens).unwrap();
    let got = engine.last_hidden(&tokens).unwrap();
    assert_close(
        &got,
        &want,
        1e-5,
        "real-dims chunked vs per-token, 40 tokens",
    );
}

/// Requests of different lengths back to back on one engine give the same
/// hidden state as a fresh engine (the per-request reset clears all state a
/// later request can observe).
#[test]
fn back_to_back_requests_match_fresh_engine() {
    let loader = SafeTensorsLoader::load(&fixture()).unwrap();
    let config = loader.config().clone();
    let long: Vec<u32> = (0..40u32).map(|i| (i * 11 + 3) % 256).collect();
    let short: Vec<u32> = (0..7u32).map(|i| (i * 29 + 5) % 256).collect();
    let fresh = |tokens: &[u32]| {
        let mut e = GpuOnlyInference::from_source(&loader, &config, 64, opts()).unwrap();
        e.last_hidden(tokens).unwrap()
    };
    let want_long = fresh(&long);
    let want_short = fresh(&short);

    let mut engine = GpuOnlyInference::from_source(&loader, &config, 64, opts()).unwrap();
    assert_eq!(engine.last_hidden(&long).unwrap(), want_long, "first long");
    assert_eq!(
        engine.last_hidden(&short).unwrap(),
        want_short,
        "short after long"
    );
    assert_eq!(
        engine.last_hidden(&long).unwrap(),
        want_long,
        "long after short"
    );
    assert_eq!(
        engine.last_hidden_per_token(&short).unwrap(),
        engine.last_hidden_per_token(&short).unwrap(),
        "per-token path repeatable"
    );
}

/// Wall time of `f` in milliseconds (best of `reps`, after one warm-up).
fn best_ms(reps: usize, mut f: impl FnMut()) -> f64 {
    f();
    (0..reps)
        .map(|_| {
            let t = std::time::Instant::now();
            f();
            t.elapsed().as_secs_f64() * 1e3
        })
        .fold(f64::INFINITY, f64::min)
}

/// Prefill latency on real-dims fixtures, chunked vs per-token, with a
/// 32-layer (24 DeltaNet + 8 full-attention) extrapolation. Opt-in:
/// `cargo test --release --features cuda --test qwen35_gpu -- --ignored --nocapture`.
#[test]
#[ignore = "latency measurement; run explicitly"]
fn prefill_latency_real_dims() {
    let lens = [250usize, 1024];
    // (linear, full) layouts: the differences isolate one layer of each kind.
    let layouts = [(1usize, 1usize), (2, 1), (1, 2)];
    // times[layout][len] = (chunked_ms, per_token_ms)
    let mut times = Vec::new();
    for &layout in &layouts {
        let dir = tempfile::tempdir().unwrap();
        write_qwen35_safetensors_dir(dir.path(), &real_dims(layout), 0x5eed);
        let loader = SafeTensorsLoader::load(dir.path()).unwrap();
        let config = loader.config().clone();
        let mut engine = GpuOnlyInference::from_source(&loader, &config, 1024, opts()).unwrap();
        let mut row = Vec::new();
        for &len in &lens {
            let tokens: Vec<u32> = (0..len as u32).map(|i| (i * 37 + 11) % 512).collect();
            let chunked = best_ms(2, || {
                engine.last_hidden(&tokens).unwrap();
            });
            let per_token = best_ms(1, || {
                engine.last_hidden_per_token(&tokens).unwrap();
            });
            eprintln!(
                "layout {layout:?} {len} tokens: chunked {chunked:.1} ms, per-token {per_token:.1} ms"
            );
            row.push((chunked, per_token));
        }
        times.push(row);
    }
    for (li, &len) in lens.iter().enumerate() {
        for (mode, pick) in [("chunked", 0usize), ("per-token", 1)] {
            let get = |l: usize| {
                let (c, p) = times[l][li];
                if pick == 0 { c } else { p }
            };
            let dn = get(1) - get(0);
            let attn = get(2) - get(0);
            let fixed = get(0) - dn - attn;
            let total = fixed + 24.0 * dn + 8.0 * attn;
            eprintln!(
                "{len} tokens {mode}: DeltaNet layer {dn:.1} ms, attention layer {attn:.1} ms, \
                 fixed {fixed:.1} ms => 32 layers ~{total:.0} ms"
            );
        }
    }
}

// --- Real JEV-9B checks (opt-in) -------------------------------------------
//
// These load the real `autotrust/JEV-9B` checkpoint on CUDA, so they run only
// when `JEV_9B_DIR` points at a downloaded checkpoint directory (for example
// the cache directory `llama-rs-server --jev` prints at startup). Without it
// they return immediately. The model is loaded once and shared:
// `JEV_9B_DIR=<dir> cargo test --release --features cuda --test qwen35_gpu real_model -- --nocapture`.

use std::sync::{Mutex, OnceLock};

use llama_rs::jev::protocol::{SystemOneRequest, parse_request};
use llama_rs::jev::runtime::{JevLoadOptions, JevRuntime};
use serde_json::{Value, json};

/// The shared real-model runtime, or `None` when `JEV_9B_DIR` is unset.
fn real_runtime() -> Option<&'static Mutex<JevRuntime>> {
    static RT: OnceLock<Option<Mutex<JevRuntime>>> = OnceLock::new();
    RT.get_or_init(|| {
        let Ok(dir) = std::env::var("JEV_9B_DIR") else {
            eprintln!("JEV_9B_DIR unset; skipping real JEV-9B checks");
            return None;
        };
        let opts = JevLoadOptions {
            use_gpu: true,
            ..JevLoadOptions::default()
        };
        let t = std::time::Instant::now();
        let rt = JevRuntime::load_dir(std::path::Path::new(&dir), &opts).expect("load JEV-9B");
        eprintln!(
            "JEV-9B loaded on CUDA in {:.1} s",
            t.elapsed().as_secs_f64()
        );
        Some(Mutex::new(rt))
    })
    .as_ref()
}

fn jev_request(body: Value) -> SystemOneRequest {
    parse_request(body.to_string().as_bytes()).expect("valid request")
}

/// Run `req`, returning the JSON response and the wall time in ms.
fn timed_decide(rt: &Mutex<JevRuntime>, req: &SystemOneRequest) -> (Value, f64) {
    let mut rt = rt.lock().unwrap_or_else(|e| e.into_inner());
    let t = std::time::Instant::now();
    let resp = rt.decide(req).expect("decide");
    (resp.to_json(), t.elapsed().as_secs_f64() * 1e3)
}

#[test]
fn real_model_golden_noul_cuda() {
    let Some(rt) = real_runtime() else {
        return;
    };
    // Card example: {'false': 0.009, 'true': 0.991}.
    let req = jev_request(json!({
        "state": "Customer says the parcel arrived damaged and wants their money back.",
        "questions": {"refund": {"type": "noul", "instructions": "Is the customer asking for a refund?"}}
    }));
    let (resp, ms) = timed_decide(rt, &req);
    let noul = resp["answers"]["refund"]["noul"].as_f64().unwrap();
    eprintln!(
        "golden noul = {noul:.4} ({} tokens, {ms:.0} ms)",
        resp["usage"]["input_tokens"]
    );
    assert!((noul - 0.991).abs() <= 0.02, "noul {noul}");
}

#[test]
fn real_model_choice_card_example() {
    let Some(rt) = real_runtime() else {
        return;
    };
    let options = ["issue_warning", "renegotiate", "dual_source", "maintain"];
    // A raw body, not `json!`: option order is the caller's key order (it
    // sets the A-D letters in the prompt), and a `serde_json::Map` sorts keys.
    let body = r#"{"state": "SKU AX-330 stock at 8% of safety level; supplier late twice this quarter.",
        "questions": {"supplier": {"type": "choice",
            "instructions": "Supplier response for this scenario.",
            "criteria": {"issue_warning": null, "renegotiate": null, "dual_source": null, "maintain": null}}}}"#;
    let req = parse_request(body.as_bytes()).expect("valid request");
    let (resp, ms) = timed_decide(rt, &req);
    let answer = &resp["answers"]["supplier"];
    let probs = answer["probabilities"].as_object().unwrap();
    eprintln!(
        "choice distribution ({ms:.0} ms): {probs:?}, choice {}",
        answer["choice"]
    );
    assert_eq!(probs.len(), options.len());
    let sum: f64 = probs.values().map(|v| v.as_f64().unwrap()).sum();
    assert!((sum - 1.0).abs() < 1e-4, "probabilities sum to {sum}");
    let argmax = probs
        .iter()
        .max_by(|a, b| a.1.as_f64().unwrap().total_cmp(&b.1.as_f64().unwrap()))
        .map(|(k, _)| k.clone())
        .unwrap();
    assert!(options.contains(&argmax.as_str()), "argmax {argmax}");
    assert_eq!(answer["choice"].as_str(), Some(argmax.as_str()));
}

/// A noul request over `words` words of filler state.
fn long_noul_request(words: usize) -> SystemOneRequest {
    let filler = [
        "The", "customer", "wrote", "again", "about", "the", "late", "parcel,", "the", "damaged",
        "box", "and", "the", "missing", "invoice.",
    ];
    let state: Vec<&str> = (0..words).map(|i| filler[i % filler.len()]).collect();
    jev_request(json!({
        "state": state.join(" "),
        "questions": {"refund": {"type": "noul", "instructions": "Is the customer asking for a refund?"}}
    }))
}

#[test]
fn real_model_1024_token_latency() {
    let Some(rt) = real_runtime() else {
        return;
    };
    // ~250-token request (warm-up, then timed).
    let short = long_noul_request(200);
    timed_decide(rt, &short);
    let (resp, short_ms) = timed_decide(rt, &short);
    eprintln!(
        "latency: {} tokens -> {short_ms:.0} ms",
        resp["usage"]["input_tokens"]
    );

    // Over the cap: the state is truncated so the prompt is 1,024 tokens.
    let long = long_noul_request(3000);
    timed_decide(rt, &long);
    let (resp, long_ms) = timed_decide(rt, &long);
    let tokens = resp["usage"]["input_tokens"].as_u64().unwrap();
    eprintln!("latency: {tokens} tokens -> {long_ms:.0} ms");
    assert_eq!(
        tokens, 1024,
        "prompt should be truncated to the 1,024-token cap"
    );
    assert!(
        long_ms < 15_000.0,
        "1,024-token request took {long_ms:.0} ms"
    );
}
