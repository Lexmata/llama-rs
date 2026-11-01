//! Synthetic expert-streaming benchmark.
//!
//! Builds (once, cached at `$MOE_BENCH_DIR/moe_bench.gguf`) a GGUF holding
//! `L` MoE layers of `E` fused Q8_0 experts at realistic sizes, then replays a
//! Zipf-routed decode trace (`top_k` experts per layer per token) through an
//! `ExpertStore` and reports per-token latency and throughput.
//!
//! Scenarios:
//! - `cold`: the file's page cache is dropped before every token
//!   (`dd iflag=nocache count=0`, excluded from timing); budget < working set.
//! - `warm`: the file is resident in the page cache; budget < working set
//!   (measures the copy/allocation path, not the device).
//! - `hit`: budget holds everything; the second pass is all cache hits
//!   (measures the lookup/bookkeeping path).
//! - `compute` / `compute-cold`: `warm` / `cold` plus each routed expert's
//!   CPU forward, run as each expert becomes available (`get_many_with`;
//!   `MOE_BENCH_OVERLAP=0` fetches first, then computes).
//! - `compute-hit`: all-hit compute only (the compute floor).
//!
//! Usage:
//!   cargo run --release --example moe_streaming_bench -- [scenario...]
//!
//! Env knobs: MOE_BENCH_LAYERS (8), MOE_BENCH_EXPERTS (64), MOE_BENCH_HIDDEN
//! (2048), MOE_BENCH_FFN (768), MOE_BENCH_TOPK (8), MOE_BENCH_TOKENS (64),
//! MOE_BENCH_BUDGET_MB (1024), MOE_BENCH_IO_THREADS (8), MOE_BENCH_DIR
//! (target/moe-bench), MOE_BENCH_REPS (3), MOE_BENCH_LOOKAHEAD (simulated
//! router-lookahead accuracy in 0..=1; 0 = prefetch off), MOE_BENCH_ATTN_US
//! (busy-wait per layer standing in for attention, 0), MOE_BENCH_DTYPE
//! (`q8_0` default, `bf16` or `q4_k`; the fixture is built in memory, so a BF16
//! one at the default size needs ~5 GB of RAM — use fewer layers/experts on
//! a small machine).

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use llama_rs::gguf::{GgmlType, GgufBuilder, GgufFile, TensorToWrite};
use llama_rs::model::streaming::{
    CacheMode, ExpertSpec, ExpertStore, PrefetchMode, Priority, StreamingConfig, WeightSource,
};

/// Simulated router-lookahead accuracy (0 = prefetch off).
fn lookahead() -> f64 {
    std::env::var("MOE_BENCH_LOOKAHEAD")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.0)
}

/// Busy-wait standing in for the attention half of a layer.
fn fake_attention(us: u64) {
    if us == 0 {
        return;
    }
    let t = Instant::now();
    while t.elapsed().as_micros() < us as u128 {
        std::hint::spin_loop();
    }
}

fn env_usize(k: &str, d: usize) -> usize {
    std::env::var(k)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(d)
}

struct Dims {
    layers: usize,
    experts: usize,
    hidden: usize,
    ffn: usize,
}

/// Expert weight dtype (`MOE_BENCH_DTYPE`: `q8_0` default, `bf16`, `q4_k`).
fn bench_dtype() -> String {
    std::env::var("MOE_BENCH_DTYPE")
        .map(|v| v.to_ascii_lowercase())
        .unwrap_or_else(|_| "q8_0".to_string())
}

fn bench_bf16() -> bool {
    bench_dtype() == "bf16"
}

fn bench_q4_k() -> bool {
    bench_dtype() == "q4_k"
}

fn expert_proj_bytes(numel: usize) -> usize {
    if bench_bf16() {
        numel * 2
    } else if bench_q4_k() {
        numel / 256 * 144
    } else {
        numel / 32 * 34
    }
}

/// A Q4_K payload: finite small `d`/`dmin`, varied scales and nibbles.
fn q4_k_payload(numel: usize, seed: u8) -> Vec<u8> {
    let blocks = numel / 256;
    let mut out = Vec::with_capacity(blocks * 144);
    let d = half::f16::from_f32(0.002).to_bits().to_le_bytes();
    let dmin = half::f16::from_f32(0.001).to_bits().to_le_bytes();
    for b in 0..blocks {
        out.extend_from_slice(&d);
        out.extend_from_slice(&dmin);
        for i in 0..140u32 {
            out.push(((b as u32).wrapping_mul(2654435761) ^ i.wrapping_mul(40503)) as u8 ^ seed);
        }
    }
    out
}

/// A BF16 payload of small finite values.
fn bf16_payload(numel: usize, seed: u8) -> Vec<u8> {
    (0..numel)
        .flat_map(|i| {
            let v = (((i as u32).wrapping_mul(2654435761) >> 24) as u8 ^ seed) as f32 / 256.0 - 0.5;
            half::bf16::from_f32(v * 0.02).to_bits().to_le_bytes()
        })
        .collect()
}

/// A Q8_0 payload with a finite scale (0.01 as f16) and varied quants, so
/// the CPU forward does real (non-NaN) arithmetic.
fn q8_0_payload(numel: usize, seed: u8) -> Vec<u8> {
    let blocks = numel / 32;
    let mut out = Vec::with_capacity(blocks * 34);
    let scale = half::f16::from_f32(0.01).to_bits().to_le_bytes();
    for b in 0..blocks {
        out.extend_from_slice(&scale);
        for i in 0..32u8 {
            out.push(
                (b as u8)
                    .wrapping_mul(31)
                    .wrapping_add(i)
                    .wrapping_add(seed)
                    % 64,
            );
        }
    }
    out
}

fn build_or_open(dir: &Path, d: &Dims) -> PathBuf {
    let path = dir.join(format!(
        "moe_bench_L{}_E{}_H{}_F{}{}.gguf",
        d.layers,
        d.experts,
        d.hidden,
        d.ffn,
        match bench_dtype().as_str() {
            "bf16" => "_bf16",
            "q4_k" => "_q4k",
            _ => "",
        }
    ));
    if path.exists() {
        return path;
    }
    std::fs::create_dir_all(dir).unwrap();
    eprintln!("building {} ...", path.display());
    let mut b = GgufBuilder::new().version(3).architecture("llama");
    let (gu, dn, ty) = if bench_bf16() {
        (
            bf16_payload(d.hidden * d.ffn * d.experts, 1),
            bf16_payload(d.hidden * d.ffn * d.experts, 7),
            GgmlType::BF16,
        )
    } else if bench_q4_k() {
        (
            q4_k_payload(d.hidden * d.ffn * d.experts, 1),
            q4_k_payload(d.hidden * d.ffn * d.experts, 7),
            GgmlType::Q4K,
        )
    } else {
        (
            q8_0_payload(d.hidden * d.ffn * d.experts, 1),
            q8_0_payload(d.hidden * d.ffn * d.experts, 7),
            GgmlType::Q8_0,
        )
    };
    for l in 0..d.layers {
        for (n, data) in [("gate", &gu), ("up", &gu)] {
            b = b.tensor(TensorToWrite::new(
                format!("blk.{l}.ffn_{n}_exps.weight"),
                vec![d.hidden as u64, d.ffn as u64, d.experts as u64],
                ty,
                data.clone(),
            ));
        }
        b = b.tensor(TensorToWrite::new(
            format!("blk.{l}.ffn_down_exps.weight"),
            vec![d.ffn as u64, d.hidden as u64, d.experts as u64],
            ty,
            dn.clone(),
        ));
    }
    let tmp = path.with_extension("tmp");
    b.write_to_file(&tmp).unwrap();
    std::fs::rename(&tmp, &path).unwrap();
    path
}

fn drop_page_cache(path: &Path) {
    let st = std::process::Command::new("dd")
        .arg(format!("if={}", path.display()))
        .args(["iflag=nocache", "count=0", "status=none"])
        .status();
    if !matches!(st, Ok(s) if s.success()) {
        eprintln!("warning: could not drop page cache for {}", path.display());
    }
}

fn warm_page_cache(path: &Path) {
    use std::io::Read;
    let mut f = std::fs::File::open(path).unwrap();
    let mut buf = vec![0u8; 16 << 20];
    while f.read(&mut buf).unwrap() > 0 {}
}

/// Deterministic Zipf-ish routing trace: `tokens x layers` selections of
/// `top_k` distinct experts each.
fn routing_trace(d: &Dims, top_k: usize, tokens: usize) -> Vec<Vec<Vec<usize>>> {
    let weights: Vec<f64> = (1..=d.experts)
        .map(|r| 1.0 / (r as f64).powf(0.8))
        .collect();
    let total: f64 = weights.iter().sum();
    let mut state = 0x9E3779B97F4A7C15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    (0..tokens)
        .map(|_| {
            (0..d.layers)
                .map(|l| {
                    let mut sel = Vec::with_capacity(top_k);
                    while sel.len() < top_k {
                        let mut u = next() * total;
                        let mut pick = d.experts - 1;
                        for (i, w) in weights.iter().enumerate() {
                            if u < *w {
                                pick = i;
                                break;
                            }
                            u -= w;
                        }
                        // Per-layer permutation so layers don't share a hot set.
                        let e = (pick * 7 + l * 13) % d.experts;
                        if !sel.contains(&e) {
                            sel.push(e);
                        }
                    }
                    sel
                })
                .collect()
        })
        .collect()
}

fn make_store(gguf: &Arc<GgufFile>, d: &Dims, budget: u64, io_threads: usize) -> ExpertStore {
    let cfg = StreamingConfig {
        enabled: true,
        budget_bytes: Some(budget),
        io_threads,
        cache: CacheMode::Lru,
        prefetch: if lookahead() > 0.0 {
            PrefetchMode::Lookahead
        } else {
            PrefetchMode::Off
        },
        ..Default::default()
    };
    let store = ExpertStore::new(Arc::new(WeightSource::Gguf(Arc::clone(gguf))), cfg);
    for l in 0..d.layers {
        let g = gguf
            .tensor_spec(&format!("blk.{l}.ffn_gate_exps.weight"))
            .unwrap();
        let u = gguf
            .tensor_spec(&format!("blk.{l}.ffn_up_exps.weight"))
            .unwrap();
        let dn = gguf
            .tensor_spec(&format!("blk.{l}.ffn_down_exps.weight"))
            .unwrap();
        let specs = (0..d.experts)
            .map(|e| {
                ExpertSpec::new(
                    g.expert_slice(e).unwrap(),
                    u.expert_slice(e).unwrap(),
                    dn.expert_slice(e).unwrap(),
                    false,
                    0.0,
                )
            })
            .collect();
        store.register_layer(l, specs);
    }
    store
}

fn store_experts(_store: &ExpertStore) -> usize {
    env_usize("MOE_BENCH_EXPERTS", 64)
}

fn run(
    name: &str,
    store: &ExpertStore,
    trace: &[Vec<Vec<usize>>],
    compute: bool,
    hidden: usize,
    cold_each_token: Option<&Path>,
) -> f64 {
    let backend = llama_rs::backend::cpu::CpuBackend::new();
    let x = llama_rs::tensor::Tensor::from_f32(
        &(0..hidden)
            .map(|i| (i % 17) as f32 * 0.01)
            .collect::<Vec<_>>(),
        vec![hidden],
    )
    .unwrap();
    let overlap = std::env::var("MOE_BENCH_OVERLAP").map_or(true, |v| v != "0");
    let before = store.stats();
    let mut per_tok = Vec::with_capacity(trace.len());
    let acc = lookahead();
    let attn_us = env_usize("MOE_BENCH_ATTN_US", 0) as u64;
    let n_exp = store_experts(store);
    let mut rng = 0x2545F4914F6CDD1Du64;
    let mut rand01 = move || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        (rng >> 11) as f64 / (1u64 << 53) as f64
    };
    for tok in trace {
        if let Some(p) = cold_each_token {
            drop_page_cache(p);
        }
        let ts = Instant::now();
        store.new_generation_epoch();
        for (l, sel) in tok.iter().enumerate() {
            if acc > 0.0 && l > 0 {
                // Router lookahead, as the forward loop does it: once layer
                // l-1 is done, predict layer l's experts (per-expert accuracy
                // `acc`) and prefetch them before layer l's attention.
                let pred: Vec<usize> = sel
                    .iter()
                    .map(|&e| {
                        if rand01() < acc {
                            e
                        } else {
                            (rand01() * n_exp as f64) as usize % n_exp
                        }
                    })
                    .collect();
                store.prefetch(l, &pred, Priority::Speculative);
            }
            fake_attention(attn_us);
            if compute && overlap {
                // Compute each expert the moment it is available.
                let got = store
                    .get_many_with(l, sel, false, &|_, c| {
                        std::hint::black_box(c.expert.forward(&x, &backend).unwrap());
                    })
                    .unwrap();
                std::hint::black_box(&got);
                continue;
            }
            let got = store.get_many(l, sel).unwrap();
            if compute {
                use rayon::prelude::*;
                let _outs: Vec<_> = got
                    .par_iter()
                    .map(|c| c.expert.forward(&x, &backend).unwrap())
                    .collect();
            }
            std::hint::black_box(&got);
        }
        per_tok.push(ts.elapsed().as_secs_f64() * 1e3);
    }
    let wall: f64 = per_tok.iter().sum::<f64>() / 1e3;
    let after = store.stats();
    let read = after.bytes_read - before.bytes_read;
    let misses = after.misses - before.misses;
    let hits = after.hits - before.hits;
    per_tok.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p50 = per_tok[per_tok.len() / 2];
    let p95 = per_tok[(per_tok.len() * 95 / 100).min(per_tok.len() - 1)];
    println!(
        "{name:<10} tok/s={:>8.2}  ms/tok p50={:>8.3} p95={:>8.3}  hit%={:>5.1}  read={:>7.0} MB  {:>7.0} MB/s",
        trace.len() as f64 / wall,
        p50,
        p95,
        100.0 * hits as f64 / (hits + misses).max(1) as f64,
        read as f64 / 1e6,
        read as f64 / 1e6 / wall,
    );
    trace.len() as f64 / wall
}

fn main() {
    let d = Dims {
        layers: env_usize("MOE_BENCH_LAYERS", 8),
        experts: env_usize("MOE_BENCH_EXPERTS", 64),
        hidden: env_usize("MOE_BENCH_HIDDEN", 2048),
        ffn: env_usize("MOE_BENCH_FFN", 768),
    };
    let top_k = env_usize("MOE_BENCH_TOPK", 8);
    let tokens = env_usize("MOE_BENCH_TOKENS", 64);
    let budget = env_usize("MOE_BENCH_BUDGET_MB", 1024) as u64 * 1024 * 1024;
    let io_threads = env_usize("MOE_BENCH_IO_THREADS", 8);
    let dir = PathBuf::from(
        std::env::var("MOE_BENCH_DIR").unwrap_or_else(|_| "target/moe-bench".to_string()),
    );
    let path = build_or_open(&dir, &d);
    let per_expert = 3 * expert_proj_bytes(d.hidden * d.ffn);
    println!(
        "file={} ({:.2} GB)  expert={:.2} MB  layers={} experts={} top_k={} tokens={} budget={} MB io_threads={}",
        path.display(),
        std::fs::metadata(&path).unwrap().len() as f64 / 1e9,
        per_expert as f64 / 1e6,
        d.layers,
        d.experts,
        top_k,
        tokens,
        budget >> 20,
        io_threads
    );
    let gguf = Arc::new(GgufFile::open(&path).unwrap());
    let trace = routing_trace(&d, top_k, tokens);

    let mut scenarios: Vec<String> = std::env::args().skip(1).collect();
    if scenarios.is_empty() {
        scenarios = vec![
            "cold".into(),
            "warm".into(),
            "hit".into(),
            "compute".into(),
            "compute-cold".into(),
        ];
    }
    let reps = env_usize("MOE_BENCH_REPS", 3);
    for s in &scenarios {
        let mut rates = Vec::new();
        for _ in 0..reps {
            let r = match s.as_str() {
                "cold" => {
                    let store = make_store(&gguf, &d, budget, io_threads);
                    run("cold", &store, &trace, false, d.hidden, Some(&path))
                }
                "warm" => {
                    warm_page_cache(&path);
                    let store = make_store(&gguf, &d, budget, io_threads);
                    run("warm", &store, &trace, false, d.hidden, None)
                }
                "hit" => {
                    warm_page_cache(&path);
                    let store = make_store(&gguf, &d, u64::MAX / 4, io_threads);
                    run("hit-fill", &store, &trace, false, d.hidden, None);
                    run("hit", &store, &trace, false, d.hidden, None)
                }
                "compute" => {
                    warm_page_cache(&path);
                    let store = make_store(&gguf, &d, budget, io_threads);
                    run("compute", &store, &trace, true, d.hidden, None)
                }
                "compute-hit" => {
                    let store = make_store(&gguf, &d, u64::MAX / 4, io_threads);
                    run("fill", &store, &trace, false, d.hidden, None);
                    run("comp-hit", &store, &trace, true, d.hidden, None)
                }
                "compute-cold" => {
                    let store = make_store(&gguf, &d, budget, io_threads);
                    run("comp-cold", &store, &trace, true, d.hidden, Some(&path))
                }
                other => {
                    eprintln!("unknown scenario {other}");
                    break;
                }
            };
            rates.push(r);
        }
        if !rates.is_empty() {
            rates.sort_by(|a, b| a.partial_cmp(b).unwrap());
            println!("== {s:<12} median tok/s = {:.2}", rates[rates.len() / 2]);
        }
    }
}
