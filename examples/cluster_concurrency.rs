//! Measure multi-sequence pipelining on a distributed cluster.
//!
//! Drives N sequences through the pipeline once sequentially and once all at
//! the same time, checks that both produce the same greedy tokens, and prints
//! the wall time of each. With one sequence in flight every stage but one
//! idles; with several, stage i works on sequence j while stage i+1 finishes
//! j-1, so the concurrent run should approach `stages`x the sequential one.
//!
//! ```text
//! cargo run --release --features distributed --example cluster_concurrency -- \
//!     cluster.toml [sequences=3] [prompt_tokens=8] [gen_tokens=4]
//! ```
//!
//! Prompts are synthetic token ids; this measures the pipeline, not the prose.

use std::sync::Arc;
use std::time::Instant;

use llama_rs::distributed::{ClusterConfig, Coordinator, DistributedModel};
use llama_rs::model::Model;

fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i as u32)
        .expect("non-empty logits")
}

/// Prefill `prompt`, then decode `n_gen` tokens greedily, then release the
/// sequence on the shards. Returns what it generated; a shard error comes
/// back as the error, not a panic inside the task.
fn drive(
    model: &DistributedModel,
    prompt: &[u32],
    n_gen: usize,
) -> Result<Vec<u32>, Box<dyn std::error::Error + Send + Sync>> {
    let backend: Arc<dyn llama_rs::Backend> = Arc::from(llama_rs::backend::default_backend());
    let mut ctx = model.create_context(backend);
    let mut out = Vec::with_capacity(n_gen);
    let mut next = argmax(model.forward(prompt, &mut ctx)?.as_f32()?);
    for _ in 0..n_gen {
        out.push(next);
        next = argmax(model.forward(&[next], &mut ctx)?.as_f32()?);
    }
    model.release_sequence(&ctx)?;
    Ok(out)
}

#[tokio::main(flavor = "multi_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let mut args = std::env::args().skip(1);
    let cluster_path = args.next().ok_or(
        "usage: cluster_concurrency <cluster.toml> [sequences] [prompt_tokens] [gen_tokens]",
    )?;
    let sequences: usize = args.next().map(|s| s.parse()).transpose()?.unwrap_or(3);
    let prompt_len: usize = args.next().map(|s| s.parse()).transpose()?.unwrap_or(8);
    let n_gen: usize = args.next().map(|s| s.parse()).transpose()?.unwrap_or(4);
    if sequences == 0 || prompt_len == 0 {
        return Err("sequences and prompt_tokens must both be at least 1".into());
    }

    let cluster = ClusterConfig::from_file(&cluster_path)?;
    eprintln!(
        "cluster: {} shards, max_sequences = {}",
        cluster.shards.len(),
        cluster.max_sequences
    );
    let model = Arc::new(Coordinator::new(cluster).setup_local().await?);
    let vocab = model.config().vocab_size as u32;
    // Distinct, deterministic prompts inside the vocabulary, skipping the
    // lowest ids where special tokens usually live.
    const RESERVED_LOW_IDS: u32 = 10;
    if vocab <= RESERVED_LOW_IDS + 1 {
        return Err(format!("vocabulary of {vocab} is too small for synthetic prompts").into());
    }
    let span = vocab - RESERVED_LOW_IDS;
    let prompts: Vec<Vec<u32>> = (0..sequences)
        .map(|i| {
            (0..prompt_len)
                .map(|k| {
                    let mix = (i as u32 + 1)
                        .wrapping_mul(7919)
                        .wrapping_add((k as u32).wrapping_mul(104_729));
                    RESERVED_LOW_IDS + mix % span
                })
                .collect()
        })
        .collect();

    eprintln!("sequential: {sequences} x ({prompt_len} prompt + {n_gen} decode)");
    let t = Instant::now();
    let mut sequential = Vec::new();
    for p in &prompts {
        sequential.push(drive(&model, p, n_gen)?);
    }
    let seq_wall = t.elapsed();
    eprintln!("sequential: {:.1} s", seq_wall.as_secs_f64());

    eprintln!("concurrent: all {sequences} at once");
    let t = Instant::now();
    let mut tasks = Vec::new();
    for p in prompts.clone() {
        let m = model.clone();
        tasks.push(tokio::task::spawn_blocking(move || drive(&m, &p, n_gen)));
    }
    let mut concurrent = Vec::new();
    for task in tasks {
        concurrent.push(task.await??);
    }
    let con_wall = t.elapsed();
    eprintln!("concurrent: {:.1} s", con_wall.as_secs_f64());

    if sequential != concurrent {
        eprintln!("MISMATCH: sequential {sequential:?} vs concurrent {concurrent:?}");
        std::process::exit(1);
    }
    let steps = (sequences * (n_gen + 1)) as f64;
    println!(
        "sequences={sequences} prompt={prompt_len} n_gen={n_gen} sequential={:.1}s ({:.2}s/step) concurrent={:.1}s ({:.2}s/step) speedup={:.2}x identical=yes",
        seq_wall.as_secs_f64(),
        seq_wall.as_secs_f64() / steps,
        con_wall.as_secs_f64(),
        con_wall.as_secs_f64() / steps,
        seq_wall.as_secs_f64() / con_wall.as_secs_f64()
    );
    Ok(())
}
