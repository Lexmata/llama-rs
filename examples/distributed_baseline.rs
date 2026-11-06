//! Baseline latency / throughput / KV-memory harness for distributed inference.
//!
//! Stands up an in-process, N-shard pipeline-parallel cluster on ephemeral
//! loopback ports with SYNTHETIC layers (no GGUF, no hardware), then drives a
//! prefill + greedy-decode loop through the real `PipelineExecutor` and records:
//!
//!   - tokens/s (decode throughput)
//!   - per-token latency (decode, mean over the run)
//!   - round-trips/token (network hops per decoded token == shard count)
//!   - wire bytes/token (serialized `ForwardRequest` bytes summed across shards)
//!   - KV bytes/sequence (fixed F32 cache geometry, summed across all shards)
//!
//! It emits a machine-readable JSON snapshot to stdout so it can be diffed
//! before/after each change in the distributed-latency-kv spec. This is the
//! Step 0 correctness/perf baseline: it measures the *mechanics* of the
//! pipeline (serial round-trips, F32 wire, fixed per-sequence KV), which are
//! exactly the quantities Tiers 1.1–1.4 aim to move.
//!
//! ```text
//! cargo run --release --features distributed --example distributed_baseline -- \
//!     [shards=2] [layers=8] [prompt_tokens=16] [gen_tokens=32]
//! ```
//!
//! Synthetic layers use small fixed geometry; the ABSOLUTE tokens/s here is
//! not a model number, but round-trips/token, wire bytes/token and KV
//! bytes/sequence are structural and transfer directly to real runs.

use std::time::{Duration, Instant};

use llama_rs::distributed::pipeline::{PipelineExecutor, ShardConnection};
use llama_rs::distributed::proto::{
    ConfigureRequest, ForwardRequest, HealthRequest, LayerData, NamedTensor,
};
use llama_rs::distributed::shard_auth::{ShardClient, shard_client};
use llama_rs::distributed::tensor_transfer::{WireDtype, tensor_to_proto};
use llama_rs::distributed::{PROTOCOL_VERSION, ShardServer};
use llama_rs::tensor::Tensor;
use prost::Message as _;

// Synthetic model geometry. Small on purpose: the harness measures pipeline
// mechanics, not model quality.
const HIDDEN_SIZE: usize = 256;
const INTERMEDIATE_SIZE: usize = 512;
const NUM_HEADS: usize = 8;
const NUM_KV_HEADS: usize = 8;
const HEAD_DIM: usize = HIDDEN_SIZE / NUM_HEADS; // 32
const MAX_SEQ_LEN: usize = 512;

fn make_weight(shape: Vec<usize>, seed: f32) -> Tensor {
    let numel: usize = shape.iter().product();
    let data: Vec<f32> = (0..numel)
        .map(|i| (i as f32 * 0.0001 + seed) * 0.01)
        .collect();
    Tensor::from_f32(&data, shape).unwrap()
}

fn make_layer_data(layer_idx: u32) -> LayerData {
    let seed = layer_idx as f32;
    let q_dim = NUM_HEADS * HEAD_DIM;
    let kv_dim = NUM_KV_HEADS * HEAD_DIM;
    let named = |name: &str, t: Tensor| NamedTensor {
        name: name.into(),
        tensor: Some(tensor_to_proto(&t)),
    };
    LayerData {
        layer_index: layer_idx,
        tensors: vec![
            named("attn_norm.weight", make_weight(vec![HIDDEN_SIZE], seed)),
            named(
                "attn_q.weight",
                make_weight(vec![HIDDEN_SIZE, q_dim], seed + 0.1),
            ),
            named(
                "attn_k.weight",
                make_weight(vec![HIDDEN_SIZE, kv_dim], seed + 0.2),
            ),
            named(
                "attn_v.weight",
                make_weight(vec![HIDDEN_SIZE, kv_dim], seed + 0.3),
            ),
            named(
                "attn_output.weight",
                make_weight(vec![q_dim, HIDDEN_SIZE], seed + 0.4),
            ),
            named(
                "ffn_norm.weight",
                make_weight(vec![HIDDEN_SIZE], seed + 0.5),
            ),
            named(
                "ffn_gate.weight",
                make_weight(vec![HIDDEN_SIZE, INTERMEDIATE_SIZE], seed + 0.6),
            ),
            named(
                "ffn_up.weight",
                make_weight(vec![HIDDEN_SIZE, INTERMEDIATE_SIZE], seed + 0.7),
            ),
            named(
                "ffn_down.weight",
                make_weight(vec![INTERMEDIATE_SIZE, HIDDEN_SIZE], seed + 0.8),
            ),
        ],
    }
}

/// Reserve an ephemeral loopback port and keep the listener until the shard
/// serves on it (mirrors the integration-test reservation that closes the
/// bind race between picking a port and serving it).
fn reserve_port() -> (u16, std::net::TcpListener) {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    (port, listener)
}

async fn start_shard(name: &str, listener: std::net::TcpListener) -> tokio::task::JoinHandle<()> {
    let name = name.to_string();
    tokio::spawn(async move {
        let server = ShardServer::new(&name, false);
        listener.set_nonblocking(true).unwrap();
        let listener = tokio::net::TcpListener::from_std(listener).unwrap();
        let _ = server.serve_on(listener).await;
    })
}

async fn connect(addr: &str, timeout: Duration) -> ShardClient {
    let start = Instant::now();
    loop {
        if start.elapsed() > timeout {
            panic!("timed out connecting to shard at {addr}");
        }
        let endpoint = tonic::transport::Channel::from_shared(format!("http://{addr}"))
            .unwrap()
            .connect_timeout(Duration::from_millis(500));
        if let Ok(channel) = endpoint.connect().await {
            // In-process shards hold no secret: no session token needed.
            let Ok(llama_rs::distributed::shard_auth::Connected { mut client, .. }) =
                shard_client(channel, None, None, Duration::from_secs(5)).await
            else {
                tokio::time::sleep(Duration::from_millis(50)).await;
                continue;
            };
            if client.health(HealthRequest::default()).await.is_ok() {
                return client;
            }
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

/// Contiguous layer ranges for `num_layers` split across `num_shards`
/// (front shards take the extra when it does not divide evenly).
fn layer_ranges(num_layers: usize, num_shards: usize) -> Vec<(usize, usize)> {
    let base = num_layers / num_shards;
    let extra = num_layers % num_shards;
    let mut ranges = Vec::with_capacity(num_shards);
    let mut start = 0;
    for s in 0..num_shards {
        let len = base + if s < extra { 1 } else { 0 };
        ranges.push((start, start + len));
        start += len;
    }
    ranges
}

/// Serialized size of the `ForwardRequest` for a hidden state of `rows` rows
/// at the given position, encoded at `wire` precision — the bytes that cross
/// the wire to ONE shard.
fn forward_request_bytes(rows: usize, position: usize, wire: WireDtype) -> usize {
    let hidden = if rows == 1 {
        Tensor::from_f32(&vec![0.1f32; HIDDEN_SIZE], vec![HIDDEN_SIZE]).unwrap()
    } else {
        Tensor::from_f32(&vec![0.1f32; rows * HIDDEN_SIZE], vec![rows, HIDDEN_SIZE]).unwrap()
    };
    let req = ForwardRequest {
        sequence_id: 1,
        hidden_state: Some(
            llama_rs::distributed::tensor_transfer::tensor_to_proto_as(&hidden, wire).unwrap(),
        ),
        position: position as u32,
        seq_len: (position + rows) as u32,
        ..Default::default()
    };
    req.encoded_len()
}

/// Fixed F32 KV bytes for a single sequence across ALL shards: every shard
/// pre-allocates `[num_kv_heads, max_seq_len, head_dim]` K and V per layer.
fn kv_bytes_per_sequence(num_layers: usize) -> usize {
    let per_layer = NUM_KV_HEADS * MAX_SEQ_LEN * HEAD_DIM;
    // K + V, f32
    num_layers * per_layer * 2 * std::mem::size_of::<f32>()
}

#[tokio::main(flavor = "multi_thread")]
async fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let mut args = std::env::args().skip(1);
    let num_shards: usize = args.next().map(|s| s.parse()).transpose()?.unwrap_or(2);
    let num_layers: usize = args.next().map(|s| s.parse()).transpose()?.unwrap_or(8);
    let prompt_tokens: usize = args.next().map(|s| s.parse()).transpose()?.unwrap_or(16);
    let gen_tokens: usize = args.next().map(|s| s.parse()).transpose()?.unwrap_or(32);
    let wire_arg = args.next().unwrap_or_else(|| "f32".to_string());
    let (wire_dtype, wire_name): (WireDtype, &str) =
        match wire_arg.trim().to_ascii_lowercase().as_str() {
            "" | "f32" => (WireDtype::F32, "f32"),
            "bf16" => (WireDtype::Bf16, "bf16"),
            "f16" => (WireDtype::F16, "f16"),
            other => return Err(format!("unknown wire_dtype {other:?} (f32|bf16|f16)").into()),
        };
    let kv_arg = args.next().unwrap_or_else(|| "f32".to_string());
    let (kv_type_tag, kv_bits, kv_name): (u32, u32, String) =
        match kv_arg.trim().to_ascii_lowercase().as_str() {
            "" | "f32" => (0, 0, "f32".into()),
            "tq2" => (1, 2, "tq2".into()),
            "tq3" => (1, 3, "tq3".into()),
            "tq2-qjl" => (2, 2, "tq2-qjl".into()),
            "tq3-qjl" => (2, 3, "tq3-qjl".into()),
            other => {
                return Err(format!(
                    "unknown kv_cache_type {other:?} (f32|tq2|tq3|tq2-qjl|tq3-qjl)"
                )
                .into());
            }
        };

    if num_shards == 0 || num_layers < num_shards || prompt_tokens == 0 || gen_tokens == 0 {
        return Err("need shards>=1, layers>=shards, prompt>=1, gen>=1".into());
    }

    let ranges = layer_ranges(num_layers, num_shards);
    eprintln!(
        "baseline: {num_shards} shards, {num_layers} layers {ranges:?}, \
         prompt={prompt_tokens}, gen={gen_tokens}, wire={wire_name}"
    );

    // Stand up shards, configure, and load their synthetic layer ranges.
    let mut connections = Vec::with_capacity(num_shards);
    let mut _handles = Vec::with_capacity(num_shards);
    let mut health_clients = Vec::with_capacity(num_shards);
    for (i, &(start, end)) in ranges.iter().enumerate() {
        let (port, listener) = reserve_port();
        let name = format!("shard-{i}");
        _handles.push(start_shard(&name, listener).await);
        let addr = format!("127.0.0.1:{port}");
        let mut client = connect(&addr, Duration::from_secs(5)).await;

        client
            .configure(ConfigureRequest {
                max_sequences: 0,
                protocol_version: PROTOCOL_VERSION,
                hidden_size: HIDDEN_SIZE as u32,
                intermediate_size: INTERMEDIATE_SIZE as u32,
                num_layers: (end - start) as u32,
                num_heads: NUM_HEADS as u32,
                num_kv_heads: NUM_KV_HEADS as u32,
                head_dim: HEAD_DIM as u32,
                max_seq_len: MAX_SEQ_LEN as u32,
                norm_eps: 1e-5,
                rope_freq_base: 10000.0,
                rope_freq_scale: 1.0,
                use_neox_rope: false,
                layer_start: start as u32,
                layer_end: end as u32,
                use_gpu: false,
                wire_dtype: wire_dtype.to_u32(),
                kv_cache_type: kv_type_tag,
                kv_cache_bits: kv_bits,
                architecture_code: 0,
            })
            .await?;

        let layers: Vec<LayerData> = (start..end).map(|l| make_layer_data(l as u32)).collect();
        client.load_layers(futures::stream::iter(layers)).await?;

        // Keep a health client to read the shard's actual KV memory after
        // the run (the analytic figure below is the F32 upper bound).
        health_clients.push(client.clone());

        connections.push(ShardConnection {
            client,
            name,
            layer_start: start,
            layer_end: end,
            instance_id: String::new(),
        });
    }

    let pipeline = PipelineExecutor::with_wire_dtype(
        connections,
        Duration::from_secs(120),
        Duration::from_secs(7200),
        wire_dtype,
    )?;
    let sequence_id = 1u64;

    // --- Prefill: one [T, hidden] request per shard ---
    let prompt = Tensor::from_f32(
        &vec![0.02f32; prompt_tokens * HIDDEN_SIZE],
        vec![prompt_tokens, HIDDEN_SIZE],
    )?;
    let prefill_start = Instant::now();
    let _prefill_out = pipeline.forward(&prompt, 0, sequence_id).await?;
    let prefill_wall = prefill_start.elapsed();
    // Decode continues from a single row; the coordinator would take the last
    // prefill row for logits, but this harness measures pipeline mechanics.
    let mut decode_hidden = Tensor::from_f32(&vec![0.02f32; HIDDEN_SIZE], vec![HIDDEN_SIZE])?;

    // --- Decode: gen_tokens single-row steps ---
    let decode_start = Instant::now();
    let mut per_token_latencies = Vec::with_capacity(gen_tokens);
    for step in 0..gen_tokens {
        let position = prompt_tokens + step;
        let t = Instant::now();
        decode_hidden = pipeline
            .forward(&decode_hidden, position, sequence_id)
            .await?;
        per_token_latencies.push(t.elapsed().as_secs_f64());
        // keep shape [hidden] for the next single-row step
        if decode_hidden.ndim() != 1 {
            let flat = decode_hidden.as_f32()?.to_vec();
            let last = flat[flat.len() - HIDDEN_SIZE..].to_vec();
            decode_hidden = Tensor::from_f32(&last, vec![HIDDEN_SIZE])?;
        }
    }
    let decode_wall = decode_start.elapsed();

    // Read each shard's actual KV memory now, BEFORE releasing the sequence
    // (release frees the cache, so memory_used would drop to 0). Sum across
    // shards for the whole-cluster per-sequence KV footprint.
    let mut measured_kv_bytes: u64 = 0;
    for hc in &mut health_clients {
        let h = hc.health(HealthRequest::default()).await?.into_inner();
        measured_kv_bytes += h.memory_used;
    }

    pipeline.release_sequence(sequence_id).await?;

    // --- Metrics ---
    let tokens_per_s = gen_tokens as f64 / decode_wall.as_secs_f64();
    let mean_token_latency_ms =
        1000.0 * per_token_latencies.iter().sum::<f64>() / gen_tokens as f64;
    let round_trips_per_token = num_shards; // N serial hops per decode step
    // wire bytes/token during decode: one single-row ForwardRequest per shard.
    let decode_wire_bytes_per_token: usize = ranges
        .iter()
        .enumerate()
        .map(|(i, _)| forward_request_bytes(1, prompt_tokens + i, wire_dtype))
        .sum();
    let prefill_wire_bytes: usize = (0..num_shards)
        .map(|_| forward_request_bytes(prompt_tokens, 0, wire_dtype))
        .sum();
    let kv_bytes_per_sequence = kv_bytes_per_sequence(num_layers);

    // Machine-readable snapshot.
    let commit = std::process::Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|| "unknown".into());

    println!(
        r#"{{
  "harness": "distributed_baseline",
  "commit": "{commit}",
  "config": {{
    "shards": {num_shards},
    "layers": {num_layers},
    "prompt_tokens": {prompt_tokens},
    "gen_tokens": {gen_tokens},
    "hidden_size": {HIDDEN_SIZE},
    "num_kv_heads": {NUM_KV_HEADS},
    "head_dim": {HEAD_DIM},
    "max_seq_len": {MAX_SEQ_LEN},
    "wire_dtype": "{wire_name}",
    "kv_cache_type": "{kv_name}"
  }},
  "metrics": {{
    "tokens_per_s": {tokens_per_s:.4},
    "mean_token_latency_ms": {mean_token_latency_ms:.4},
    "prefill_wall_ms": {:.4},
    "decode_wall_ms": {:.4},
    "round_trips_per_token": {round_trips_per_token},
    "decode_wire_bytes_per_token": {decode_wire_bytes_per_token},
    "prefill_wire_bytes_total": {prefill_wire_bytes},
    "kv_bytes_per_sequence_f32_analytic": {kv_bytes_per_sequence},
    "kv_bytes_per_sequence_measured": {measured_kv_bytes}
  }}
}}"#,
        prefill_wall.as_secs_f64() * 1000.0,
        decode_wall.as_secs_f64() * 1000.0,
    );

    Ok(())
}
