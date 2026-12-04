//! Integration tests for distributed pipeline-parallel inference.
//!
//! These tests start real gRPC shard servers on localhost and exercise
//! the full pipeline: configure -> load layers -> forward -> reset.
//!
//! No real GGUF model is required; tests construct synthetic layers
//! and verify the pipeline mechanics end-to-end.

#![cfg(feature = "distributed")]

mod common;

use std::time::Duration;

use llama_rs::distributed::proto::shard_service_client::ShardServiceClient;
use llama_rs::distributed::proto::{
    CapabilitiesRequest, ConfigureRequest, ForwardRequest, HealthRequest, LayerData,
    LoadLocalRequest, NamedTensor, ResetRequest,
};
use llama_rs::distributed::tensor_transfer::{
    WireDtype, hidden_from_proto, tensor_from_proto, tensor_to_proto, tensor_to_proto_as,
};
use llama_rs::distributed::{PROTOCOL_VERSION, ShardServer};
use llama_rs::tensor::{DType, Tensor};

const HIDDEN_SIZE: usize = 32;
const INTERMEDIATE_SIZE: usize = 64;
const NUM_HEADS: usize = 4;
const NUM_KV_HEADS: usize = 4;
const HEAD_DIM: usize = 8; // HIDDEN_SIZE / NUM_HEADS
const MAX_SEQ_LEN: usize = 64;

/// Ports reserved by `find_free_port`, still bound, until `start_shard`
/// serves on them. Tests run concurrently; picking a port by bind-and-release
/// let two clusters pick the same one, and the shard that lost the bind
/// served nobody while the other test's coordinator re-Configured the winner
/// out from under its own run.
static RESERVED_PORTS: std::sync::Mutex<Vec<(u16, std::net::TcpListener)>> =
    std::sync::Mutex::new(Vec::new());

/// Reserve an available port: bound now, served by `start_shard` later.
fn find_free_port() -> u16 {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    RESERVED_PORTS.lock().unwrap().push((port, listener));
    port
}

/// Start a shard server on the given port and return a handle to stop it.
async fn start_shard(name: &str, port: u16) -> tokio::task::JoinHandle<()> {
    start_shard_with(name, port, false).await
}

/// Start a shard server that runs its layers on the GPU when one is
/// available -- the fused CUDA path for MLA models. Needs a real device,
/// hence the `cuda` gate on its only caller.
#[cfg(feature = "cuda")]
async fn start_gpu_shard(name: &str, port: u16) -> tokio::task::JoinHandle<()> {
    start_shard_with(name, port, true).await
}

/// Shared body of [`start_shard`] and [`start_gpu_shard`]: same reserved
/// listener, same shutdown, only `use_gpu` differs. Sharing it is what keeps
/// the GPU test off `serve(addr)`, which would reintroduce the bind race the
/// port reservation exists to close.
async fn start_shard_with(name: &str, port: u16, use_gpu: bool) -> tokio::task::JoinHandle<()> {
    let name = name.to_string();
    let reserved = {
        let mut reserved = RESERVED_PORTS.lock().unwrap();
        reserved
            .iter()
            .position(|(p, _)| *p == port)
            .map(|i| reserved.swap_remove(i).1)
    };

    // No fallback to `serve(addr)`: that would reintroduce the bind race
    // the reservation exists to close.
    let listener =
        reserved.unwrap_or_else(|| panic!("port {port} was not reserved by find_free_port"));
    tokio::spawn(async move {
        let server = ShardServer::new(&name, use_gpu);
        listener.set_nonblocking(true).unwrap();
        let listener = tokio::net::TcpListener::from_std(listener).unwrap();
        // Ignore the error when the server is shut down
        let _ = server.serve_on(listener).await;
    })
}

/// A shard as `llama-rs shard --root` runs it: holding the cluster secret
/// (so it proves its id and guards its service) and serving only the root
/// its joiner holds. Returns the task, the shard's instance id and the
/// watch to hand its joiner.
async fn start_joining_shard(
    name: &str,
    port: u16,
    secret: llama_rs::distributed::secret::Secret,
) -> (
    tokio::task::JoinHandle<()>,
    String,
    llama_rs::distributed::shard_auth::RootWatch,
) {
    let reserved = {
        let mut reserved = RESERVED_PORTS.lock().unwrap();
        reserved
            .iter()
            .position(|(p, _)| *p == port)
            .map(|i| reserved.swap_remove(i).1)
    };
    let listener =
        reserved.unwrap_or_else(|| panic!("port {port} was not reserved by find_free_port"));
    let root = llama_rs::distributed::shard_auth::RootWatch::default();
    let server = ShardServer::new(name, false)
        .with_secret(secret)
        // The cluster the test's root forms (its `Health` proof names it).
        .with_cluster("it")
        .with_root_watch(root.clone());
    let instance_id = server.instance_id().to_string();
    let handle = tokio::spawn(async move {
        listener.set_nonblocking(true).unwrap();
        let listener = tokio::net::TcpListener::from_std(listener).unwrap();
        let _ = server.serve_on(listener).await;
    });
    (handle, instance_id, root)
}

/// Create a synthetic tensor with deterministic values for testing.
fn make_weight(shape: Vec<usize>, seed: f32) -> Tensor {
    let numel: usize = shape.iter().product();
    let data: Vec<f32> = (0..numel)
        .map(|i| (i as f32 * 0.001 + seed) * 0.01)
        .collect();
    Tensor::from_f32(&data, shape).unwrap()
}

/// Build synthetic layer data for a transformer layer.
fn make_layer_data(layer_idx: u32) -> LayerData {
    let seed = layer_idx as f32;

    let mut tensors = Vec::new();

    // Attention norm weight [HIDDEN_SIZE]
    tensors.push(NamedTensor {
        name: "attn_norm.weight".into(),
        tensor: Some(tensor_to_proto(&make_weight(vec![HIDDEN_SIZE], seed))),
    });

    // Q/K/V/O weights [HIDDEN_SIZE, NUM_HEADS * HEAD_DIM] or [HIDDEN_SIZE, NUM_KV_HEADS * HEAD_DIM]
    let q_dim = NUM_HEADS * HEAD_DIM;
    let kv_dim = NUM_KV_HEADS * HEAD_DIM;
    tensors.push(NamedTensor {
        name: "attn_q.weight".into(),
        tensor: Some(tensor_to_proto(&make_weight(
            vec![HIDDEN_SIZE, q_dim],
            seed + 0.1,
        ))),
    });
    tensors.push(NamedTensor {
        name: "attn_k.weight".into(),
        tensor: Some(tensor_to_proto(&make_weight(
            vec![HIDDEN_SIZE, kv_dim],
            seed + 0.2,
        ))),
    });
    tensors.push(NamedTensor {
        name: "attn_v.weight".into(),
        tensor: Some(tensor_to_proto(&make_weight(
            vec![HIDDEN_SIZE, kv_dim],
            seed + 0.3,
        ))),
    });
    tensors.push(NamedTensor {
        name: "attn_output.weight".into(),
        tensor: Some(tensor_to_proto(&make_weight(
            vec![q_dim, HIDDEN_SIZE],
            seed + 0.4,
        ))),
    });

    // FFN norm weight [HIDDEN_SIZE]
    tensors.push(NamedTensor {
        name: "ffn_norm.weight".into(),
        tensor: Some(tensor_to_proto(&make_weight(vec![HIDDEN_SIZE], seed + 0.5))),
    });

    // FFN gate/up [HIDDEN_SIZE, INTERMEDIATE_SIZE], down [INTERMEDIATE_SIZE, HIDDEN_SIZE]
    tensors.push(NamedTensor {
        name: "ffn_gate.weight".into(),
        tensor: Some(tensor_to_proto(&make_weight(
            vec![HIDDEN_SIZE, INTERMEDIATE_SIZE],
            seed + 0.6,
        ))),
    });
    tensors.push(NamedTensor {
        name: "ffn_up.weight".into(),
        tensor: Some(tensor_to_proto(&make_weight(
            vec![HIDDEN_SIZE, INTERMEDIATE_SIZE],
            seed + 0.7,
        ))),
    });
    tensors.push(NamedTensor {
        name: "ffn_down.weight".into(),
        tensor: Some(tensor_to_proto(&make_weight(
            vec![INTERMEDIATE_SIZE, HIDDEN_SIZE],
            seed + 0.8,
        ))),
    });

    LayerData {
        layer_index: layer_idx,
        tensors,
    }
}

/// Wait for a shard server to become available.
async fn wait_for_shard(
    addr: &str,
    timeout: Duration,
) -> ShardServiceClient<tonic::transport::Channel> {
    let start = std::time::Instant::now();
    loop {
        if start.elapsed() > timeout {
            panic!("Timed out waiting for shard at {}", addr);
        }

        let endpoint = tonic::transport::Channel::from_shared(format!("http://{}", addr))
            .unwrap()
            .connect_timeout(Duration::from_millis(500));

        if let Ok(channel) = endpoint.connect().await {
            let mut client = ShardServiceClient::new(channel);
            if client.health(HealthRequest::default()).await.is_ok() {
                return client;
            }
        }

        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

#[tokio::test]
async fn test_shard_health_check() {
    let port = find_free_port();
    let _handle = start_shard("test-health", port).await;

    let mut client = wait_for_shard(&format!("127.0.0.1:{}", port), Duration::from_secs(5)).await;

    let resp = client
        .health(HealthRequest::default())
        .await
        .unwrap()
        .into_inner();
    assert!(resp.healthy);
    assert_eq!(resp.shard_name, "test-health");
    assert_eq!(resp.layers_loaded, 0);
}

/// `get_capabilities` is the sole input to `auto_shard`'s layer partitioning,
/// so its fields have to be populated for real rather than merely compile.
/// Guards the CPU-backend path: `start_shard` builds a CPU-backed shard, so the
/// `cfg(feature = "cuda")` probe must not run and every GPU field must stay
/// zeroed while host RAM is still reported.
///
/// Without this test the entire handler body can be replaced by
/// `CapabilitiesResponse::default()` and the suite stays green (LR-5).
#[tokio::test]
async fn test_shard_get_capabilities_reports_cpu_backend() {
    let port = find_free_port();
    let _handle = start_shard("test-caps", port).await;

    let mut client = wait_for_shard(&format!("127.0.0.1:{}", port), Duration::from_secs(5)).await;

    let resp = client
        .get_capabilities(CapabilitiesRequest {})
        .await
        .unwrap()
        .into_inner();

    assert_eq!(resp.backend_name, "cpu", "shard runs the CPU backend");
    assert_eq!(
        resp.num_gpu_devices, 0,
        "the CUDA probe must not report a device on the CPU backend"
    );
    assert_eq!(resp.total_vram_bytes, 0, "no GPU means no VRAM reported");
    assert_eq!(
        resp.free_vram_bytes, 0,
        "no GPU means no free VRAM reported"
    );
    assert!(
        resp.gpu_name.is_empty(),
        "gpu_name must stay empty without a GPU, got {:?}",
        resp.gpu_name
    );
    // A CPU shard has no VRAM to read, which is NOT the same as failing to read
    // it. Reporting a failure here would make the coordinator refuse a
    // perfectly healthy CPU-only cluster.
    assert!(
        !resp.vram_probe_failed,
        "a CPU backend must not claim its VRAM probe failed; it never probed"
    );

    // `auto_shard` falls back to RAM weighting only when every shard reports
    // zero VRAM, so this field has to be real or that fallback splits on
    // 1-byte placeholders instead of actual capacity.
    assert!(
        resp.total_ram_bytes > 0,
        "total_ram_bytes must be populated for the RAM-weighted auto-shard fallback"
    );
}

#[tokio::test]
async fn test_shard_configure() {
    let port = find_free_port();
    let _handle = start_shard("test-configure", port).await;

    let mut client = wait_for_shard(&format!("127.0.0.1:{}", port), Duration::from_secs(5)).await;

    let resp = client
        .configure(ConfigureRequest {
            max_sequences: 0,
            protocol_version: PROTOCOL_VERSION,
            hidden_size: HIDDEN_SIZE as u32,
            intermediate_size: INTERMEDIATE_SIZE as u32,
            num_layers: 4,
            num_heads: NUM_HEADS as u32,
            num_kv_heads: NUM_KV_HEADS as u32,
            head_dim: HEAD_DIM as u32,
            max_seq_len: MAX_SEQ_LEN as u32,
            norm_eps: 1e-5,
            rope_freq_base: 10000.0,
            rope_freq_scale: 1.0,
            use_neox_rope: false,
            layer_start: 0,
            layer_end: 2,
            use_gpu: false,
            wire_dtype: 0,
            kv_cache_type: 0,
            kv_cache_bits: 0,
            architecture_code: 0,
        })
        .await
        .unwrap()
        .into_inner();

    assert!(resp.success);
    assert_eq!(resp.backend_name, "cpu");
}

#[tokio::test]
async fn test_shard_load_and_forward() {
    let port = find_free_port();
    let _handle = start_shard("test-forward", port).await;

    let mut client = wait_for_shard(&format!("127.0.0.1:{}", port), Duration::from_secs(5)).await;

    // Configure for 1 layer
    client
        .configure(ConfigureRequest {
            max_sequences: 0,
            protocol_version: PROTOCOL_VERSION,
            hidden_size: HIDDEN_SIZE as u32,
            intermediate_size: INTERMEDIATE_SIZE as u32,
            num_layers: 1,
            num_heads: NUM_HEADS as u32,
            num_kv_heads: NUM_KV_HEADS as u32,
            head_dim: HEAD_DIM as u32,
            max_seq_len: MAX_SEQ_LEN as u32,
            norm_eps: 1e-5,
            rope_freq_base: 10000.0,
            rope_freq_scale: 1.0,
            use_neox_rope: false,
            layer_start: 0,
            layer_end: 1,
            use_gpu: false,
            wire_dtype: 0,
            kv_cache_type: 0,
            kv_cache_bits: 0,
            architecture_code: 0,
        })
        .await
        .unwrap();

    // Load 1 layer
    let layer_data = make_layer_data(0);
    let stream = futures::stream::iter(vec![layer_data]);
    let load_resp = client.load_layers(stream).await.unwrap().into_inner();
    assert!(load_resp.success);
    assert_eq!(load_resp.layers_loaded, 1);

    // Health check should show 1 layer
    let health = client
        .health(HealthRequest::default())
        .await
        .unwrap()
        .into_inner();
    assert_eq!(health.layers_loaded, 1);

    // Forward pass with a synthetic hidden state
    let hidden = Tensor::from_f32(&[0.1f32; HIDDEN_SIZE], vec![HIDDEN_SIZE]).unwrap();
    let hidden_proto = tensor_to_proto(&hidden);

    let fwd_resp = client
        .forward(ForwardRequest {
            sequence_id: 0,
            hidden_state: Some(hidden_proto),
            position: 0,
            seq_len: 1,
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner();

    assert!(fwd_resp.success);
    let output = tensor_from_proto(&fwd_resp.hidden_state.unwrap()).unwrap();
    assert_eq!(output.shape(), &[HIDDEN_SIZE]);
    assert_eq!(output.dtype(), DType::F32);

    // Output should be different from input (layers transform it)
    let output_data = output.as_f32().unwrap();
    let input_data = hidden.as_f32().unwrap();
    assert_ne!(
        output_data, input_data,
        "forward pass should transform the hidden state"
    );
}

/// A layer sent twice in one load (with another missing) is refused, not
/// counted as a full range that would run one layer twice and skip the other.
#[tokio::test]
async fn a_layer_sent_twice_is_refused() {
    let port = find_free_port();
    let _h = start_shard("dup-layer", port).await;
    let mut client = wait_for_shard(&format!("127.0.0.1:{port}"), Duration::from_secs(5)).await;
    client
        .configure(ConfigureRequest {
            max_sequences: 0,
            protocol_version: PROTOCOL_VERSION,
            hidden_size: HIDDEN_SIZE as u32,
            intermediate_size: INTERMEDIATE_SIZE as u32,
            num_layers: 2,
            num_heads: NUM_HEADS as u32,
            num_kv_heads: NUM_KV_HEADS as u32,
            head_dim: HEAD_DIM as u32,
            max_seq_len: 64,
            norm_eps: 1e-5,
            rope_freq_base: 10000.0,
            rope_freq_scale: 1.0,
            use_neox_rope: false,
            layer_start: 0,
            layer_end: 2,
            ..Default::default()
        })
        .await
        .unwrap();
    let err = client
        .load_layers(futures::stream::iter(vec![
            make_layer_data(0),
            make_layer_data(0),
        ]))
        .await
        .expect_err("a repeated layer index must be refused");
    assert_eq!(err.code(), tonic::Code::InvalidArgument);
    assert!(err.message().contains("sent twice"), "{}", err.message());
}

/// A layer stream that ends before the whole range arrived (its sender
/// stopped) installs nothing: a partial stage would run with layers
/// silently missing.
#[tokio::test]
async fn a_short_layer_stream_installs_nothing() {
    let port = find_free_port();
    let _h = start_shard("short-stream", port).await;
    let mut client = wait_for_shard(&format!("127.0.0.1:{port}"), Duration::from_secs(5)).await;
    client
        .configure(ConfigureRequest {
            max_sequences: 0,
            protocol_version: PROTOCOL_VERSION,
            hidden_size: HIDDEN_SIZE as u32,
            intermediate_size: INTERMEDIATE_SIZE as u32,
            num_layers: 2,
            num_heads: NUM_HEADS as u32,
            num_kv_heads: NUM_KV_HEADS as u32,
            head_dim: HEAD_DIM as u32,
            max_seq_len: 64,
            norm_eps: 1e-5,
            rope_freq_base: 10000.0,
            rope_freq_scale: 1.0,
            use_neox_rope: false,
            layer_start: 0,
            layer_end: 2,
            ..Default::default()
        })
        .await
        .unwrap();
    let err = client
        .load_layers(futures::stream::iter(vec![make_layer_data(0)]))
        .await
        .expect_err("a short stream must not load");
    assert_eq!(err.code(), tonic::Code::FailedPrecondition);
    let held = client
        .health(HealthRequest::default())
        .await
        .unwrap()
        .into_inner()
        .layers_loaded;
    assert_eq!(held, 0, "nothing installed");
}

/// `last_row_only` on a prefill returns exactly the last row (and its one
/// selection) of what the same request returns without it: the final stage's
/// reply shrinks from [T, hidden] to [hidden] with no change in values.
#[tokio::test]
async fn test_shard_last_row_only_returns_the_last_row_of_the_full_reply() {
    let port = find_free_port();
    let _h = start_shard("last-row", port).await;
    let mut client = wait_for_shard(&format!("127.0.0.1:{port}"), Duration::from_secs(5)).await;
    client
        .configure(ConfigureRequest {
            max_sequences: 0,
            protocol_version: PROTOCOL_VERSION,
            hidden_size: HIDDEN_SIZE as u32,
            intermediate_size: INTERMEDIATE_SIZE as u32,
            num_layers: 1,
            num_heads: NUM_HEADS as u32,
            num_kv_heads: NUM_KV_HEADS as u32,
            head_dim: HEAD_DIM as u32,
            max_seq_len: 64,
            norm_eps: 1e-5,
            rope_freq_base: 10000.0,
            rope_freq_scale: 1.0,
            use_neox_rope: false,
            layer_start: 0,
            layer_end: 1,
            ..Default::default()
        })
        .await
        .unwrap();
    let load = client
        .load_layers(futures::stream::iter(vec![make_layer_data(0)]))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(load.layers_loaded, 1);

    const T: usize = 3;
    let vals: Vec<f32> = (0..T * HIDDEN_SIZE)
        .map(|i| ((i % 17) as f32 - 8.0) * 0.05)
        .collect();
    let hidden = Tensor::from_f32(&vals, vec![T, HIDDEN_SIZE]).unwrap();
    let request = |sequence_id: u64, last_row_only: bool| ForwardRequest {
        sequence_id,
        hidden_state: Some(tensor_to_proto(&hidden)),
        position: 0,
        seq_len: T as u32,
        last_row_only,
        ..Default::default()
    };

    let full = client
        .forward(request(1, false))
        .await
        .unwrap()
        .into_inner();
    let trimmed = client.forward(request(2, true)).await.unwrap().into_inner();
    assert!(full.success && trimmed.success);
    assert_eq!(full.row_selections.len(), T);
    assert_eq!(trimmed.row_selections.len(), 1, "one selection for one row");

    let full = tensor_from_proto(&full.hidden_state.unwrap()).unwrap();
    let trimmed = tensor_from_proto(&trimmed.hidden_state.unwrap()).unwrap();
    assert_eq!(full.shape(), &[T, HIDDEN_SIZE]);
    assert_eq!(trimmed.shape(), &[HIDDEN_SIZE]);
    let full = full.as_f32().unwrap();
    assert_eq!(
        trimmed.as_f32().unwrap(),
        &full[(T - 1) * HIDDEN_SIZE..],
        "the trimmed reply is bit-identical to the full reply's last row"
    );
}

/// A shard configured for BF16 wire precision must accept a BF16-encoded
/// hidden state, compute in F32, and re-encode its response as BF16
/// (symmetry). The decoded result must match an F32 run within BF16 tolerance.
#[tokio::test]
async fn test_shard_forward_bf16_wire_is_symmetric_and_close_to_f32() {
    let f32_port = find_free_port();
    let bf16_port = find_free_port();
    let _h1 = start_shard("wire-f32", f32_port).await;
    let _h2 = start_shard("wire-bf16", bf16_port).await;

    let mut f32_client =
        wait_for_shard(&format!("127.0.0.1:{}", f32_port), Duration::from_secs(5)).await;
    let mut bf16_client =
        wait_for_shard(&format!("127.0.0.1:{}", bf16_port), Duration::from_secs(5)).await;

    let base = ConfigureRequest {
        max_sequences: 0,
        protocol_version: PROTOCOL_VERSION,
        hidden_size: HIDDEN_SIZE as u32,
        intermediate_size: INTERMEDIATE_SIZE as u32,
        num_layers: 1,
        num_heads: NUM_HEADS as u32,
        num_kv_heads: NUM_KV_HEADS as u32,
        head_dim: HEAD_DIM as u32,
        max_seq_len: MAX_SEQ_LEN as u32,
        norm_eps: 1e-5,
        rope_freq_base: 10000.0,
        rope_freq_scale: 1.0,
        use_neox_rope: false,
        layer_start: 0,
        layer_end: 1,
        use_gpu: false,
        wire_dtype: 0, // F32
        kv_cache_type: 0,
        kv_cache_bits: 0,
        architecture_code: 0,
    };
    f32_client.configure(base).await.unwrap();
    bf16_client
        .configure(ConfigureRequest {
            wire_dtype: WireDtype::Bf16.to_u32(),
            ..base
        })
        .await
        .unwrap();

    // Same layer weights on both shards.
    for c in [&mut f32_client, &mut bf16_client] {
        c.load_layers(futures::stream::iter(vec![make_layer_data(0)]))
            .await
            .unwrap();
    }

    let hidden = Tensor::from_f32(&[0.1f32; HIDDEN_SIZE], vec![HIDDEN_SIZE]).unwrap();

    // F32 shard: plain F32 wire.
    let f32_out = f32_client
        .forward(ForwardRequest {
            sequence_id: 0,
            hidden_state: Some(tensor_to_proto(&hidden)),
            position: 0,
            seq_len: 1,
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner();
    assert!(f32_out.success);
    let f32_proto = f32_out.hidden_state.unwrap();
    assert_eq!(f32_proto.dtype, WireDtype::F32.to_u32());
    let f32_hidden = hidden_from_proto(&f32_proto).unwrap();

    // BF16 shard: send BF16-encoded input.
    let bf16_in = tensor_to_proto_as(&hidden, WireDtype::Bf16).unwrap();
    assert_eq!(bf16_in.dtype, WireDtype::Bf16.to_u32());
    let bf16_out = bf16_client
        .forward(ForwardRequest {
            sequence_id: 0,
            hidden_state: Some(bf16_in),
            position: 0,
            seq_len: 1,
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner();
    assert!(bf16_out.success);
    let bf16_proto = bf16_out.hidden_state.unwrap();
    // Symmetry: the shard re-encoded its response as BF16, not F32.
    assert_eq!(
        bf16_proto.dtype,
        WireDtype::Bf16.to_u32(),
        "shard must echo the negotiated wire precision on its response"
    );
    let bf16_hidden = hidden_from_proto(&bf16_proto).unwrap();

    // Same shape, and close to the F32 result within BF16 tolerance.
    assert_eq!(bf16_hidden.shape(), f32_hidden.shape());
    let a = f32_hidden.as_f32().unwrap();
    let b = bf16_hidden.as_f32().unwrap();
    let mae: f32 = a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum::<f32>() / a.len() as f32;
    assert!(
        mae < 0.05,
        "BF16-wire forward diverged from F32 by MAE {mae} (expected < 0.05)"
    );
}

/// A shard configured for TurboQuant KV (tq2) must accept a forward, hold its
/// KV in the quantized cache (less memory than F32), and produce finite output
/// within quantization tolerance. Proves Req 1.3 end-to-end on CPU dense.
#[tokio::test]
async fn test_shard_forward_turboquant_kv_reduces_memory() {
    let f32_port = find_free_port();
    let tq_port = find_free_port();
    let _h1 = start_shard("kv-f32", f32_port).await;
    let _h2 = start_shard("kv-tq2", tq_port).await;

    let mut f32_client =
        wait_for_shard(&format!("127.0.0.1:{}", f32_port), Duration::from_secs(5)).await;
    let mut tq_client =
        wait_for_shard(&format!("127.0.0.1:{}", tq_port), Duration::from_secs(5)).await;

    let base = ConfigureRequest {
        max_sequences: 0,
        protocol_version: PROTOCOL_VERSION,
        hidden_size: HIDDEN_SIZE as u32,
        intermediate_size: INTERMEDIATE_SIZE as u32,
        num_layers: 1,
        num_heads: NUM_HEADS as u32,
        num_kv_heads: NUM_KV_HEADS as u32,
        head_dim: HEAD_DIM as u32,
        max_seq_len: MAX_SEQ_LEN as u32,
        norm_eps: 1e-5,
        rope_freq_base: 10000.0,
        rope_freq_scale: 1.0,
        use_neox_rope: false,
        layer_start: 0,
        layer_end: 1,
        use_gpu: false,
        wire_dtype: 0,
        kv_cache_type: 0, // F32
        kv_cache_bits: 0,
        architecture_code: 0,
    };
    f32_client.configure(base).await.unwrap();
    tq_client
        .configure(ConfigureRequest {
            kv_cache_type: 1, // TurboQuant MSE
            kv_cache_bits: 2,
            architecture_code: 0,
            ..base
        })
        .await
        .unwrap();

    for c in [&mut f32_client, &mut tq_client] {
        c.load_layers(futures::stream::iter(vec![make_layer_data(0)]))
            .await
            .unwrap();
    }

    // Prefill several positions so the KV cache holds comparable entries.
    const T: usize = 8;
    let prompt = Tensor::from_f32(&vec![0.05f32; T * HIDDEN_SIZE], vec![T, HIDDEN_SIZE]).unwrap();
    let mk = |seq: u64| ForwardRequest {
        sequence_id: seq,
        hidden_state: Some(tensor_to_proto(&prompt)),
        position: 0,
        seq_len: T as u32,
        ..Default::default()
    };

    let f32_resp = f32_client.forward(mk(1)).await.unwrap().into_inner();
    assert!(f32_resp.success, "f32 forward failed: {}", f32_resp.error);
    let tq_resp = tq_client.forward(mk(1)).await.unwrap().into_inner();
    assert!(tq_resp.success, "tq forward failed: {}", tq_resp.error);

    let tq_out = tensor_from_proto(&tq_resp.hidden_state.unwrap()).unwrap();
    assert_eq!(
        tq_out.shape(),
        tensor_from_proto(&f32_resp.hidden_state.unwrap())
            .unwrap()
            .shape()
    );
    // Output must be finite (quantized attention did not blow up).
    assert!(
        tq_out.as_f32().unwrap().iter().all(|v| v.is_finite()),
        "turboquant forward produced non-finite output"
    );

    // The quantized shard reports LESS KV memory than the F32 shard.
    let f32_mem = f32_client
        .health(HealthRequest::default())
        .await
        .unwrap()
        .into_inner()
        .memory_used;
    let tq_mem = tq_client
        .health(HealthRequest::default())
        .await
        .unwrap()
        .into_inner()
        .memory_used;
    assert!(
        tq_mem < f32_mem,
        "TurboQuant KV should use less memory than F32: tq={tq_mem} f32={f32_mem}"
    );
}

/// An invalid quantizer bit-width must be refused loudly at Configure, not
/// silently coerced (Req 1.3.5).
#[tokio::test]
async fn test_shard_configure_rejects_bad_kv_cache_bits() {
    let port = find_free_port();
    let _h = start_shard("kv-bad-bits", port).await;
    let mut client = wait_for_shard(&format!("127.0.0.1:{}", port), Duration::from_secs(5)).await;

    let err = client
        .configure(ConfigureRequest {
            max_sequences: 0,
            protocol_version: PROTOCOL_VERSION,
            hidden_size: HIDDEN_SIZE as u32,
            intermediate_size: INTERMEDIATE_SIZE as u32,
            num_layers: 1,
            num_heads: NUM_HEADS as u32,
            num_kv_heads: NUM_KV_HEADS as u32,
            head_dim: HEAD_DIM as u32,
            max_seq_len: MAX_SEQ_LEN as u32,
            norm_eps: 1e-5,
            rope_freq_base: 10000.0,
            rope_freq_scale: 1.0,
            use_neox_rope: false,
            layer_start: 0,
            layer_end: 1,
            use_gpu: false,
            wire_dtype: 0,
            kv_cache_type: 1, // TurboQuant MSE
            kv_cache_bits: 5, // unsupported: only 2 or 3
            architecture_code: 0,
        })
        .await
        .expect_err("bad kv_cache_bits must be refused");
    assert!(
        err.message().contains("2 or 3"),
        "refusal should explain the valid bit widths, got: {}",
        err.message()
    );
}

#[tokio::test]
async fn test_two_shard_pipeline() {
    let port1 = find_free_port();
    let port2 = find_free_port();

    let _handle1 = start_shard("shard-0", port1).await;
    let _handle2 = start_shard("shard-1", port2).await;

    let mut client1 = wait_for_shard(&format!("127.0.0.1:{}", port1), Duration::from_secs(5)).await;
    let mut client2 = wait_for_shard(&format!("127.0.0.1:{}", port2), Duration::from_secs(5)).await;

    // Configure both shards
    let base_config = ConfigureRequest {
        max_sequences: 0,
        protocol_version: PROTOCOL_VERSION,
        hidden_size: HIDDEN_SIZE as u32,
        intermediate_size: INTERMEDIATE_SIZE as u32,
        num_layers: 2,
        num_heads: NUM_HEADS as u32,
        num_kv_heads: NUM_KV_HEADS as u32,
        head_dim: HEAD_DIM as u32,
        max_seq_len: MAX_SEQ_LEN as u32,
        norm_eps: 1e-5,
        rope_freq_base: 10000.0,
        rope_freq_scale: 1.0,
        use_neox_rope: false,
        layer_start: 0,
        layer_end: 1,
        use_gpu: false,
        wire_dtype: 0,
        kv_cache_type: 0,
        kv_cache_bits: 0,
        architecture_code: 0,
    };

    client1.configure(base_config).await.unwrap();
    client2
        .configure(ConfigureRequest {
            max_sequences: 0,
            protocol_version: PROTOCOL_VERSION,
            layer_start: 1,
            layer_end: 2,
            ..base_config
        })
        .await
        .unwrap();

    // Load layer 0 on shard 0, layer 1 on shard 1
    let stream1 = futures::stream::iter(vec![make_layer_data(0)]);
    client1.load_layers(stream1).await.unwrap();

    let stream2 = futures::stream::iter(vec![make_layer_data(1)]);
    client2.load_layers(stream2).await.unwrap();

    // Pipeline: hidden -> shard0 -> shard1 -> output
    let hidden = Tensor::from_f32(&[0.1f32; HIDDEN_SIZE], vec![HIDDEN_SIZE]).unwrap();

    // Forward through shard 0
    let fwd1 = client1
        .forward(ForwardRequest {
            sequence_id: 0,
            hidden_state: Some(tensor_to_proto(&hidden)),
            position: 0,
            seq_len: 1,
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner();
    assert!(fwd1.success);

    // Forward through shard 1
    let fwd2 = client2
        .forward(ForwardRequest {
            sequence_id: 0,
            hidden_state: fwd1.hidden_state,
            position: 0,
            seq_len: 1,
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner();
    assert!(fwd2.success);

    let final_output = tensor_from_proto(&fwd2.hidden_state.unwrap()).unwrap();
    assert_eq!(final_output.shape(), &[HIDDEN_SIZE]);

    // Result should differ from single-shard forward (two layers applied)
    let single_shard_output = tensor_from_proto(
        &client1
            .forward(ForwardRequest {
                sequence_id: 0,
                hidden_state: Some(tensor_to_proto(&hidden)),
                position: 1,
                seq_len: 2,
                ..Default::default()
            })
            .await
            .unwrap()
            .into_inner()
            .hidden_state
            .unwrap(),
    )
    .unwrap();

    // Two-shard pipeline output should differ from re-running shard 0 alone
    // (because shard 1 applies different weights)
    assert_ne!(
        final_output.as_f32().unwrap(),
        single_shard_output.as_f32().unwrap(),
        "pipeline through 2 shards should differ from single shard"
    );
}

#[tokio::test]
async fn test_kv_cache_reset() {
    let port = find_free_port();
    let _handle = start_shard("test-reset", port).await;

    let mut client = wait_for_shard(&format!("127.0.0.1:{}", port), Duration::from_secs(5)).await;

    // Configure and load
    client
        .configure(ConfigureRequest {
            max_sequences: 0,
            protocol_version: PROTOCOL_VERSION,
            hidden_size: HIDDEN_SIZE as u32,
            intermediate_size: INTERMEDIATE_SIZE as u32,
            num_layers: 1,
            num_heads: NUM_HEADS as u32,
            num_kv_heads: NUM_KV_HEADS as u32,
            head_dim: HEAD_DIM as u32,
            max_seq_len: MAX_SEQ_LEN as u32,
            norm_eps: 1e-5,
            rope_freq_base: 10000.0,
            rope_freq_scale: 1.0,
            use_neox_rope: false,
            layer_start: 0,
            layer_end: 1,
            use_gpu: false,
            wire_dtype: 0,
            kv_cache_type: 0,
            kv_cache_bits: 0,
            architecture_code: 0,
        })
        .await
        .unwrap();

    let stream = futures::stream::iter(vec![make_layer_data(0)]);
    client.load_layers(stream).await.unwrap();

    let hidden = Tensor::from_f32(&[0.1f32; HIDDEN_SIZE], vec![HIDDEN_SIZE]).unwrap();

    // Forward at position 0
    let fwd1 = client
        .forward(ForwardRequest {
            sequence_id: 0,
            hidden_state: Some(tensor_to_proto(&hidden)),
            position: 0,
            seq_len: 1,
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner();
    assert!(fwd1.success);

    // Reset KV cache
    let reset_resp = client
        .reset_kv_cache(ResetRequest { sequence_id: 0 })
        .await
        .unwrap()
        .into_inner();
    assert!(reset_resp.success);

    // Forward at position 0 again should give the same result
    // (KV cache was reset, so position 0 is fresh)
    let fwd2 = client
        .forward(ForwardRequest {
            sequence_id: 0,
            hidden_state: Some(tensor_to_proto(&hidden)),
            position: 0,
            seq_len: 1,
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner();
    assert!(fwd2.success);

    let out1 = tensor_from_proto(&fwd1.hidden_state.unwrap()).unwrap();
    let out2 = tensor_from_proto(&fwd2.hidden_state.unwrap()).unwrap();

    assert_eq!(
        out1.as_f32().unwrap(),
        out2.as_f32().unwrap(),
        "after reset, same input at same position should produce same output"
    );
}

#[tokio::test]
async fn test_forward_before_configure_fails() {
    let port = find_free_port();
    let _handle = start_shard("test-noconfig", port).await;

    let mut client = wait_for_shard(&format!("127.0.0.1:{}", port), Duration::from_secs(5)).await;

    let hidden = Tensor::from_f32(&[0.1f32; 32], vec![32]).unwrap();

    // Forward without configuring should fail
    let result = client
        .forward(ForwardRequest {
            sequence_id: 0,
            hidden_state: Some(tensor_to_proto(&hidden)),
            position: 0,
            seq_len: 1,
            ..Default::default()
        })
        .await;

    assert!(result.is_err(), "forward without configuration should fail");
}

#[tokio::test]
async fn test_load_before_configure_fails() {
    let port = find_free_port();
    let _handle = start_shard("test-noconfig-load", port).await;

    let mut client = wait_for_shard(&format!("127.0.0.1:{}", port), Duration::from_secs(5)).await;

    let stream = futures::stream::iter(vec![make_layer_data(0)]);
    let result = client.load_layers(stream).await;

    assert!(
        result.is_err(),
        "loading layers without configuration should fail"
    );
}

// ---------------------------------------------------------------------------
// CAI-53 phase 2: every weight must land somewhere or be refused.
//
// `Coordinator::send_layers` reads FFN weights through `layer.ffn()`, which
// returns `None` for `FfnLayer::Moe` and `FfnLayer::DeepSeekMoe`, so it emits
// an MoE layer's attention weights and no FFN at all.
//
// Measured, not assumed: the shard REJECTS that. `build_layer` calls
// `get("ffn_gate.weight")?` (shard.rs:204), which errors on a missing
// tensor, so an MoE model sent through this path fails loudly at load
// rather than serving a model with a hole in it. An earlier reading of this
// code -- including the design spec's -- claimed silent corruption. That was
// wrong, and the first of these two tests is what established it.
//
// So the two tests below are different in kind, and labelled accordingly:
//
//   * the missing-FFN test is a CHARACTERIZATION test. It passes today. It
//     exists so that a later refactor cannot quietly turn that hard failure
//     into a default-and-continue, which is the change that WOULD produce
//     the silent corruption originally feared.
//
//   * the unknown-tensor test is a genuine REGRESSION test and is red. Extra
//     tensors the shard does not recognise are dropped without a word. That
//     is the live hazard: the moment expert tensors start being sent, they
//     vanish silently unless the shard is taught to refuse what it cannot
//     place.
// ---------------------------------------------------------------------------

/// Build a layer whose FFN tensors are missing -- byte-for-byte what
/// `send_layers` produces today for an MoE layer.
fn make_layer_data_without_ffn(layer_idx: u32) -> LayerData {
    let full = make_layer_data(layer_idx);
    LayerData {
        layer_index: full.layer_index,
        tensors: full
            .tensors
            .into_iter()
            .filter(|t| {
                !t.name.starts_with("ffn_gate")
                    && !t.name.starts_with("ffn_up")
                    && !t.name.starts_with("ffn_down")
            })
            .collect(),
    }
}

#[tokio::test]
async fn a_layer_missing_its_ffn_is_rejected_not_silently_accepted() {
    let port = find_free_port();
    let _server = start_shard("moe-hole", port).await;
    let mut client = wait_for_shard(&format!("127.0.0.1:{port}"), Duration::from_secs(5)).await;

    client
        .configure(ConfigureRequest {
            max_sequences: 0,
            protocol_version: PROTOCOL_VERSION,
            hidden_size: HIDDEN_SIZE as u32,
            intermediate_size: INTERMEDIATE_SIZE as u32,
            num_layers: 1,
            num_heads: NUM_HEADS as u32,
            num_kv_heads: NUM_KV_HEADS as u32,
            head_dim: HEAD_DIM as u32,
            max_seq_len: MAX_SEQ_LEN as u32,
            norm_eps: 1e-5,
            rope_freq_base: 10000.0,
            rope_freq_scale: 1.0,
            use_neox_rope: false,
            layer_start: 0,
            layer_end: 1,
            use_gpu: false,
            wire_dtype: 0,
            kv_cache_type: 0,
            kv_cache_bits: 0,
            architecture_code: 0,
        })
        .await
        .expect("configure must succeed");

    let stream = futures::stream::iter(vec![make_layer_data_without_ffn(0)]);
    let result = client.load_layers(stream).await;

    assert!(
        result.is_err(),
        "the shard accepted a layer with no FFN weights. It rejects this today \
         via `get(\"ffn_gate.weight\")?`; if that became a default-and-continue, \
         an MoE layer -- which is exactly what an FFN-less LayerData is -- would \
         load clean and serve garbage."
    );
    let msg = format!("{:?}", result.unwrap_err());
    assert!(
        msg.contains("ffn") || msg.contains("FFN"),
        "the error must name the missing weights so the operator can act on \
         it, got: {msg}"
    );
}

#[tokio::test]
async fn an_unrecognised_tensor_name_is_rejected_not_ignored() {
    let port = find_free_port();
    let _server = start_shard("unknown-tensor", port).await;
    let mut client = wait_for_shard(&format!("127.0.0.1:{port}"), Duration::from_secs(5)).await;

    client
        .configure(ConfigureRequest {
            max_sequences: 0,
            protocol_version: PROTOCOL_VERSION,
            hidden_size: HIDDEN_SIZE as u32,
            intermediate_size: INTERMEDIATE_SIZE as u32,
            num_layers: 1,
            num_heads: NUM_HEADS as u32,
            num_kv_heads: NUM_KV_HEADS as u32,
            head_dim: HEAD_DIM as u32,
            max_seq_len: MAX_SEQ_LEN as u32,
            norm_eps: 1e-5,
            rope_freq_base: 10000.0,
            rope_freq_scale: 1.0,
            use_neox_rope: false,
            layer_start: 0,
            layer_end: 1,
            use_gpu: false,
            wire_dtype: 0,
            kv_cache_type: 0,
            kv_cache_bits: 0,
            architecture_code: 0,
        })
        .await
        .expect("configure must succeed");

    // A routed-expert tensor: a real name from a real architecture that this
    // protocol has no slot for. Ignoring it is how expert weights would
    // vanish once MoE models are sent at all.
    let mut layer = make_layer_data(0);
    layer.tensors.push(NamedTensor {
        name: "ffn_gate_exps.weight".into(),
        tensor: Some(tensor_to_proto(&make_weight(
            vec![HIDDEN_SIZE, INTERMEDIATE_SIZE],
            9.0,
        ))),
    });

    let stream = futures::stream::iter(vec![layer]);
    let result = client.load_layers(stream).await;

    assert!(
        result.is_err(),
        "the shard silently ignored a tensor it does not understand. Every \
         weight the coordinator sends must land somewhere or be refused; \
         quietly dropping one is indistinguishable from never sending it."
    );
    let msg = format!("{:?}", result.unwrap_err());
    assert!(
        msg.contains("ffn_gate_exps"),
        "the error must name the tensor it could not place, got: {msg}"
    );
}

/// A repeated LoadLayers must REPLACE the shard's layers, not append to them.
///
/// The coordinator may retry after a transport error, and a fault-recovery
/// path would re-send deliberately. Appending instead of replacing leaves two
/// copies of every layer; `sort_by_key` interleaves them and `forward` runs
/// each twice against a KV cache sized for one pass -- doubled computation and
/// wrong output, with a plausible-looking `layers_loaded` in the response.
#[tokio::test]
async fn reloading_layers_replaces_them_rather_than_duplicating() {
    let port = find_free_port();
    let _server = start_shard("reload", port).await;
    let mut client = wait_for_shard(&format!("127.0.0.1:{port}"), Duration::from_secs(5)).await;

    client
        .configure(ConfigureRequest {
            max_sequences: 0,
            protocol_version: PROTOCOL_VERSION,
            hidden_size: HIDDEN_SIZE as u32,
            intermediate_size: INTERMEDIATE_SIZE as u32,
            num_layers: 2,
            num_heads: NUM_HEADS as u32,
            num_kv_heads: NUM_KV_HEADS as u32,
            head_dim: HEAD_DIM as u32,
            max_seq_len: MAX_SEQ_LEN as u32,
            norm_eps: 1e-5,
            rope_freq_base: 10000.0,
            rope_freq_scale: 1.0,
            use_neox_rope: false,
            layer_start: 0,
            layer_end: 2,
            use_gpu: false,
            wire_dtype: 0,
            kv_cache_type: 0,
            kv_cache_bits: 0,
            architecture_code: 0,
        })
        .await
        .expect("configure must succeed");

    for attempt in 1..=2 {
        let stream = futures::stream::iter(vec![make_layer_data(0), make_layer_data(1)]);
        client.load_layers(stream).await.expect("load must succeed");

        // Health reports `state.layers.len()`, the shard's ACTUAL holdings.
        // `LoadResponse.layers_loaded` is a per-call counter and reports 2 on
        // both attempts whether or not the layers accumulated -- asserting on
        // it cannot see this bug at all, which an earlier version of this test
        // did, and which removing `state.layers.clear()` left passing.
        let held = client
            .health(HealthRequest::default())
            .await
            .expect("health must respond")
            .into_inner()
            .layers_loaded;
        assert_eq!(
            held, 2,
            "after attempt {attempt} the shard holds {held} layers; a reload \
             must REPLACE its layers, not append to them"
        );
    }
}

/// A layer outside the shard's assigned range must be refused.
///
/// Accepting it puts a layer on this node that the pipeline expects another
/// node to run, which double-executes it and skips nothing -- visible only as
/// wrong output.
#[tokio::test]
async fn a_layer_outside_the_assigned_range_is_refused() {
    let port = find_free_port();
    let _server = start_shard("out-of-range", port).await;
    let mut client = wait_for_shard(&format!("127.0.0.1:{port}"), Duration::from_secs(5)).await;

    client
        .configure(ConfigureRequest {
            max_sequences: 0,
            protocol_version: PROTOCOL_VERSION,
            hidden_size: HIDDEN_SIZE as u32,
            intermediate_size: INTERMEDIATE_SIZE as u32,
            num_layers: 4,
            num_heads: NUM_HEADS as u32,
            num_kv_heads: NUM_KV_HEADS as u32,
            head_dim: HEAD_DIM as u32,
            max_seq_len: MAX_SEQ_LEN as u32,
            norm_eps: 1e-5,
            rope_freq_base: 10000.0,
            rope_freq_scale: 1.0,
            use_neox_rope: false,
            layer_start: 0,
            layer_end: 2,
            use_gpu: false,
            wire_dtype: 0,
            kv_cache_type: 0,
            kv_cache_bits: 0,
            architecture_code: 0,
        })
        .await
        .expect("configure must succeed");

    // Layer 3 belongs to some other shard.
    let stream = futures::stream::iter(vec![make_layer_data(3)]);
    let err = client
        .load_layers(stream)
        .await
        .expect_err("a layer outside 0..2 must be refused");
    let msg = format!("{err:?}");
    assert!(
        msg.contains("outside") && msg.contains('3'),
        "the error must name the offending layer: {msg}"
    );
}

// ---------------------------------------------------------------------------
// CAI-53 phase 2: shards load their own layers from a local checkpoint.
// ---------------------------------------------------------------------------

/// Configure a shard to match a real GGUF, so LoadLocal has something to
/// agree with. Returns the model's layer count.
async fn configure_from_gguf(
    client: &mut ShardServiceClient<tonic::transport::Channel>,
    path: &std::path::Path,
    range: std::ops::Range<usize>,
    hidden_override: Option<usize>,
) -> usize {
    let loader = llama_rs::model::ModelLoader::load(path).unwrap();
    let cfg = loader.config().clone();
    let architecture_code = llama_rs::distributed::arch_code::of(loader.architecture());
    client
        .configure(ConfigureRequest {
            max_sequences: 0,
            protocol_version: PROTOCOL_VERSION,
            hidden_size: hidden_override.unwrap_or(cfg.hidden_size) as u32,
            intermediate_size: cfg.intermediate_size as u32,
            num_layers: cfg.num_layers as u32,
            num_heads: cfg.num_heads as u32,
            num_kv_heads: cfg.num_kv_heads as u32,
            head_dim: cfg.head_dim as u32,
            max_seq_len: 64,
            norm_eps: cfg.norm_eps,
            rope_freq_base: cfg.rope_config.freq_base,
            rope_freq_scale: cfg.rope_config.freq_scale,
            use_neox_rope: false,
            layer_start: range.start as u32,
            layer_end: range.end as u32,
            use_gpu: false,
            wire_dtype: 0,
            kv_cache_type: 0,
            kv_cache_bits: 0,
            architecture_code,
        })
        .await
        .expect("configure must succeed");
    cfg.num_layers
}

/// A shard given a path builds exactly its configured range -- MoE layers
/// included, which the tensor-streaming path cannot carry at all.
#[tokio::test]
async fn a_shard_loads_its_range_from_a_local_moe_checkpoint() {
    let (_dir, path) = common::write_tiny_moe_gguf();
    let port = find_free_port();
    let _server = start_shard("local-load", port).await;
    let mut client = wait_for_shard(&format!("127.0.0.1:{port}"), Duration::from_secs(5)).await;

    // Take the SECOND half, so a shard that ignored its range and built from
    // layer 0 would be caught by the count alone only if the halves differ --
    // and by the out-of-range guard regardless.
    let n = llama_rs::model::ModelLoader::load(&path)
        .unwrap()
        .config()
        .num_layers;
    assert!(n >= 2, "fixture needs at least two layers to split");
    let range = (n / 2)..n;
    configure_from_gguf(&mut client, &path, range.clone(), None).await;

    let resp = client
        .load_local(LoadLocalRequest {
            model_path: path.to_string_lossy().into_owned(),
            streaming: false,
            streaming_budget_bytes: 0,
            ..Default::default()
        })
        .await
        .expect("a local MoE checkpoint must load")
        .into_inner();
    assert_eq!(resp.layers_loaded as usize, range.len());

    let held = client
        .health(HealthRequest::default())
        .await
        .unwrap()
        .into_inner()
        .layers_loaded as usize;
    assert_eq!(held, range.len(), "the shard must hold exactly its range");
}

/// A path that does not exist on the shard is an error naming the path.
#[tokio::test]
async fn a_missing_local_checkpoint_is_reported_by_path() {
    let (_dir, path) = common::write_tiny_moe_gguf();
    let port = find_free_port();
    let _server = start_shard("local-missing", port).await;
    let mut client = wait_for_shard(&format!("127.0.0.1:{port}"), Duration::from_secs(5)).await;
    configure_from_gguf(&mut client, &path, 0..1, None).await;

    let err = client
        .load_local(LoadLocalRequest {
            model_path: "/definitely/not/here.gguf".into(),
            streaming: false,
            streaming_budget_bytes: 0,
            ..Default::default()
        })
        .await
        .expect_err("a missing file must be an error");
    assert!(
        err.message().contains("/definitely/not/here.gguf"),
        "the error must name the path: {}",
        err.message()
    );
}

/// The file on the shard must be the model the coordinator planned from.
///
/// Building layers from a different model would SUCCEED -- the loader has no
/// idea what the coordinator expected -- and the pipeline would splice two
/// models together, which fails only as wrong output. So the shard checks
/// the dimensions that would make such a splice silent.
#[tokio::test]
async fn a_local_checkpoint_that_differs_from_the_configured_model_is_refused() {
    let (_dir, path) = common::write_tiny_moe_gguf();
    let port = find_free_port();
    let _server = start_shard("local-mismatch", port).await;
    let mut client = wait_for_shard(&format!("127.0.0.1:{port}"), Duration::from_secs(5)).await;

    let real_hidden = llama_rs::model::ModelLoader::load(&path)
        .unwrap()
        .config()
        .hidden_size;
    configure_from_gguf(&mut client, &path, 0..1, Some(real_hidden + 8)).await;

    let err = client
        .load_local(LoadLocalRequest {
            model_path: path.to_string_lossy().into_owned(),
            streaming: false,
            streaming_budget_bytes: 0,
            ..Default::default()
        })
        .await
        .expect_err("a model with the wrong hidden_size must be refused");
    let msg = err.message();
    assert!(
        msg.contains("hidden_size") && msg.contains(&real_hidden.to_string()),
        "the error must name the mismatched field and both values: {msg}"
    );
}

fn backend_for_probe() -> std::sync::Arc<dyn llama_rs::Backend> {
    std::sync::Arc::from(llama_rs::backend::default_backend())
}

/// Compare the last vocab-sized row of two logit tensors, after checking the
/// reference has real spread -- two all-zero vectors agree perfectly, and a
/// comparison without this guard is vacuous.
fn assert_last_row_matches(distributed: &[f32], single: &[f32], vocab: usize, what: &str) {
    let d = &distributed[distributed.len() - vocab..];
    let s = &single[single.len() - vocab..];
    // A NaN never satisfies `> 1e-3`, so an explicit finiteness check is
    // needed: `f32::max` would otherwise fold NaN away and `spread.is_finite()`
    // alone misses a NaN that only appears in some element.
    assert!(
        d.iter().all(|v| v.is_finite()),
        "{what}: distributed logits contain a non-finite value"
    );
    assert!(
        s.iter().all(|v| v.is_finite()),
        "{what}: single-node logits contain a non-finite value"
    );
    let spread = s.iter().fold(0f32, |m, v| m.max(v.abs()));
    assert!(
        spread.is_finite() && spread > 1e-3,
        "{what}: single-node logits are degenerate (max |x| = {spread}); this comparison \
         would pass for any garbage"
    );
    let worst = d
        .iter()
        .zip(s)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert!(
        worst < 1e-4,
        "{what}: distributed and single-node logits differ by up to {worst}; the pipeline \
         is computing a different model"
    );
}

/// Like [`assert_last_row_matches`], but reports the exact worst delta and
/// requires the pipeline to be byte-exact when it can be. Distributed and
/// single-node run the same f32 ops in the same order, so the expected result
/// for `qwen4exp` is bit equality; a nonzero delta is printed loudly so an
/// accumulation-order regression is visible rather than hidden under the
/// generic 1e-4 tolerance.
fn assert_last_row_matches_exactly(distributed: &[f32], single: &[f32], vocab: usize, what: &str) {
    let d = &distributed[distributed.len() - vocab..];
    let s = &single[single.len() - vocab..];
    // A NaN delta never exceeds `worst`, so without this check a NaN anywhere
    // would fall through to `assert_eq!(worst, 0.0)` and pass.
    assert!(
        d.iter().all(|v| v.is_finite()),
        "{what}: distributed logits contain a non-finite value"
    );
    assert!(
        s.iter().all(|v| v.is_finite()),
        "{what}: single-node logits contain a non-finite value"
    );
    let spread = s.iter().fold(0f32, |m, v| m.max(v.abs()));
    assert!(
        spread.is_finite() && spread > 1e-3,
        "{what}: single-node logits are degenerate (max |x| = {spread})"
    );
    let mut worst = 0f32;
    let mut worst_at = 0usize;
    for (i, (a, b)) in d.iter().zip(s).enumerate() {
        let delta = (a - b).abs();
        if delta > worst {
            worst = delta;
            worst_at = i;
        }
    }
    if worst == 0.0 {
        eprintln!("{what}: byte-exact across {vocab} logits");
    } else {
        eprintln!(
            "{what}: max |delta| = {worst:e} at logit {worst_at} \
             (distributed {} vs single {})",
            d[worst_at], s[worst_at]
        );
    }
    // Byte-exact, not "close": the two paths run the same f32 ops in the same
    // order, so any nonzero delta is a real accumulation-order change and must
    // fail rather than hide under a loose tolerance. A 1e-6 regression used to
    // pass this helper while claiming exactness in its doc comment.
    assert_eq!(
        worst, 0.0,
        "{what}: distributed and single-node logits must be byte-exact; worst |delta| = \
         {worst:e} at logit {worst_at} (distributed {} vs single {})",
        d[worst_at], s[worst_at]
    );
}

/// Stand up a two-shard local-load cluster over `path` with `streaming`
/// settings, run a four-token prompt through it and through the same model
/// loaded whole, and require the logits to agree at every position.
///
/// The single-node logits are checked for spread first, because two all-zero
/// vectors agree perfectly and would make the comparison vacuous.
async fn assert_two_shard_local_pipeline_matches_single_node(
    path: &std::path::Path,
    streaming: bool,
    streaming_budget_bytes: u64,
) {
    use llama_rs::distributed::{ClusterConfig, Coordinator, ShardSpec};
    use llama_rs::model::{InferenceContext, Model, ModelLoader};

    let ports = [find_free_port(), find_free_port()];
    let _a = start_shard("stage-a", ports[0]).await;
    let _b = start_shard("stage-b", ports[1]).await;
    for port in ports {
        wait_for_shard(&format!("127.0.0.1:{port}"), Duration::from_secs(5)).await;
    }

    let cluster = ClusterConfig {
        model_path: path.to_string_lossy().into_owned(),
        shards: ports
            .iter()
            .enumerate()
            .map(|(i, p)| ShardSpec {
                name: format!("stage-{i}"),
                address: format!("127.0.0.1:{p}"),
                layer_start: None,
                layer_end: None,
            })
            .collect(),
        use_gpu: false,
        max_seq_len: 64,
        local_load: true,
        streaming,
        streaming_budget_bytes,
        ..Default::default()
    };
    let distributed = Coordinator::new(cluster)
        .setup_local()
        .await
        .expect("two shards must set up from a local MoE checkpoint");

    // And its context must not reserve a full-model KV cache for layers it
    // never runs.
    let probe = distributed.create_context(backend_for_probe());
    assert_eq!(
        probe.kv_cache.k_cache.len(),
        0,
        "the coordinator runs no layers and must not allocate their KV cache"
    );

    let single = ModelLoader::load(path).unwrap().build_model().unwrap();
    let backend: std::sync::Arc<dyn llama_rs::Backend> =
        std::sync::Arc::from(llama_rs::backend::default_backend());

    let tokens: [u32; 4] = [1, 7, 3, 12];
    let mut ctx_d = distributed.create_context(backend.clone());
    let mut ctx_s = InferenceContext::new(single.config(), backend.clone());

    for (pos, tok) in tokens.iter().enumerate() {
        let d = distributed
            .forward(&[*tok], &mut ctx_d)
            .expect("distributed forward");
        let s = single
            .forward(&[*tok], &mut ctx_s)
            .expect("single-node forward");
        assert_last_row_matches(
            d.as_f32().unwrap(),
            s.as_f32().unwrap(),
            single.config().vocab_size,
            &format!("position {pos} (streaming={streaming})"),
        );
    }

    // A NEW context must start a new sequence on the shards too. The shards
    // hold the real KV state and nothing else tells them; a context at
    // position 0 has to reset them, or the second sequence attends over the
    // first one's keys on every node.
    let mut fresh_d = distributed.create_context(backend.clone());
    let mut fresh_s = single.create_context(backend.clone());
    let d = distributed.forward(&[tokens[0]], &mut fresh_d).unwrap();
    let s = single.forward(&[tokens[0]], &mut fresh_s).unwrap();
    assert_last_row_matches(
        d.as_f32().unwrap(),
        s.as_f32().unwrap(),
        single.config().vocab_size,
        "fresh context after a previous sequence",
    );

    // Configured max_seq_len must be what the coordinator's guard enforces.
    assert_eq!(distributed.config().max_seq_len, 64);
}

/// THE correctness bar for distributed inference: a two-shard pipeline whose
/// shards loaded their own layers from disk must produce the same logits as
/// the same model loaded whole on one node. Token for token, on a real MoE
/// checkpoint -- the layer type the tensor-streaming path cannot carry.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_local_load_pipeline_matches_single_node_inference_on_a_moe_model() {
    let (_dir, path) = common::write_tiny_moe_gguf();
    assert_two_shard_local_pipeline_matches_single_node(&path, false, 0).await;
}

/// Phase 3: the same bar with expert streaming ON in every shard.
///
/// The budget is the fixture's floor -- the smallest the loader accepts --
/// so the per-shard LRU evicts on every layer. Under that pressure the
/// output must still be identical to the resident single-node model, which
/// is the same guarantee the single-node streaming tests already hold
/// themselves to.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_streaming_local_load_pipeline_matches_single_node_inference() {
    let (_dir, path) = common::write_tiny_moe_gguf();
    assert_two_shard_local_pipeline_matches_single_node(&path, true, common::floor_budget()).await;
}

/// The Critical's end-to-end guard: a prefill whose rows exceed the message
/// cap must be chunked AND reassembled to the full `[T, hidden]` tensor, with
/// the same result a single uncapped pass gives.
///
/// The fixture is too small to reach the real 256 MiB cap, so the pipeline's
/// row cap is set to 2 and a 5-row prompt is run: the coordinator splits it
/// 2+2+1, each sub-chunk at its own positions, then reassembles. This reaches
/// every architecture (`run_pipeline` always carries token ids now), so it is
/// the MoE fixture, not just qwen4exp.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_over_cap_prefill_is_chunked_and_reassembled_like_a_single_pass() {
    use llama_rs::distributed::{ClusterConfig, Coordinator, ShardSpec};
    use llama_rs::model::{Model, ModelLoader};

    let (_dir, path) = common::write_tiny_moe_gguf();
    let ports = [find_free_port(), find_free_port()];
    let _a = start_shard("chunk-a", ports[0]).await;
    let _b = start_shard("chunk-b", ports[1]).await;
    for port in ports {
        wait_for_shard(&format!("127.0.0.1:{port}"), Duration::from_secs(5)).await;
    }
    let cluster = ClusterConfig {
        model_path: path.to_string_lossy().into_owned(),
        shards: ports
            .iter()
            .enumerate()
            .map(|(i, p)| ShardSpec {
                name: format!("chunk-{i}"),
                address: format!("127.0.0.1:{p}"),
                layer_start: None,
                layer_end: None,
            })
            .collect(),
        use_gpu: false,
        max_seq_len: 64,
        local_load: true,
        streaming: false,
        streaming_budget_bytes: 0,
        ..Default::default()
    };
    // Force a 2-row message cap so a 5-row prefill chunks 2+2+1.
    let distributed = Coordinator::new(cluster)
        .setup_local()
        .await
        .expect("cluster setup")
        .with_max_rows_per_message(2);

    let single = ModelLoader::load(&path).unwrap().build_model().unwrap();
    let backend = backend_for_probe();
    let vocab = single.config().vocab_size;

    let prompt = [1u32, 7, 3, 12, 5];
    let mut cd = distributed.create_context(backend.clone());
    let mut cs = single.create_context(backend.clone());
    let d = distributed
        .forward(&prompt, &mut cd)
        .expect("an over-cap prefill must chunk and reassemble, not shape-error");
    let s = single
        .forward(&prompt, &mut cs)
        .expect("single-node prefill");
    assert_last_row_matches(
        d.as_f32().unwrap(),
        s.as_f32().unwrap(),
        vocab,
        "over-cap chunked prefill (5 rows, 2-row cap)",
    );
    assert_eq!(
        cd.position,
        prompt.len(),
        "the context advances by the prompt"
    );

    // The equality above cannot prove the 2+2+1 split happened: if
    // `with_max_rows_per_message(2)` were ignored, the single uncapped pass
    // would produce the same logits within tolerance and the test would still
    // pass. The pipeline's sub-chunk counter is what pins that the override
    // forced the split -- 5 rows at a cap of 2 is three dispatches.
    assert_eq!(
        distributed.sub_chunk_count(),
        3,
        "a 5-row prefill under a 2-row cap must dispatch 2+2+1 sub-chunks"
    );
    // The shards hold KV for all five positions; decode must continue correctly.
    let d = distributed.forward(&[9], &mut cd).unwrap();
    let s = single.forward(&[9], &mut cs).unwrap();
    assert_last_row_matches(
        d.as_f32().unwrap(),
        s.as_f32().unwrap(),
        vocab,
        "decode after an over-cap chunked prefill",
    );
}

/// `forward_tokens` (every row, not just the last) over the message cap: a
/// 5-row chunk split 2+2+1 must reassemble to `[5, width]` with each row equal
/// to the same row computed one token at a time (rows that fit the cap and so
/// are never split).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_over_cap_forward_tokens_returns_every_row_in_order() {
    use llama_rs::distributed::{ClusterConfig, Coordinator, ShardSpec};
    use llama_rs::model::Model;
    use llama_rs::tensor::Tensor;

    let (_dir, path) = common::write_tiny_moe_gguf();
    let ports = [find_free_port(), find_free_port()];
    let _a = start_shard("rows-a", ports[0]).await;
    let _b = start_shard("rows-b", ports[1]).await;
    for port in ports {
        wait_for_shard(&format!("127.0.0.1:{port}"), Duration::from_secs(5)).await;
    }
    let cluster = ClusterConfig {
        model_path: path.to_string_lossy().into_owned(),
        shards: ports
            .iter()
            .enumerate()
            .map(|(i, p)| ShardSpec {
                name: format!("rows-{i}"),
                address: format!("127.0.0.1:{p}"),
                layer_start: None,
                layer_end: None,
            })
            .collect(),
        max_seq_len: 64,
        local_load: true,
        ..Default::default()
    };
    let distributed = Coordinator::new(cluster)
        .setup_local()
        .await
        .expect("cluster setup")
        .with_max_rows_per_message(2);
    let width = distributed.config().hidden_size;
    let rows = 5usize;
    let tokens = [1u32, 7, 3, 12, 5];
    let values: Vec<f32> = (0..rows * width)
        .map(|i| ((i * 37 % 101) as f32 - 50.0) / 100.0)
        .collect();
    let hidden = Tensor::from_f32(&values, vec![rows, width]).unwrap();

    let before = distributed.sub_chunk_count();
    let all = distributed
        .pipeline()
        .forward_tokens(&hidden, &tokens, 0, 11)
        .await
        .expect("over-cap forward_tokens");
    assert_eq!(distributed.sub_chunk_count() - before, 3, "split 2+2+1");
    assert_eq!(all.shape(), [rows, width]);
    let all = all.as_f32().unwrap().to_vec();

    for (r, token) in tokens.iter().enumerate() {
        let row = Tensor::from_f32(&values[r * width..(r + 1) * width], vec![1, width]).unwrap();
        let one = distributed
            .pipeline()
            .forward_tokens(&row, &[*token], r, 12)
            .await
            .expect("single-row forward");
        let one = one.as_f32().unwrap();
        let got = &all[r * width..(r + 1) * width];
        let max_diff = one
            .iter()
            .zip(got)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "row {r} differs by {max_diff}");
    }

    // One sequence in a higher-rank tensor ([1, T, width]) runs as its rows
    // and comes back in the caller's shape; several sequences are refused.
    let batched_one = Tensor::from_f32(&values, vec![1, rows, width]).unwrap();
    let out = distributed
        .pipeline()
        .forward_tokens(&batched_one, &tokens, 0, 13)
        .await
        .expect("[1, T, width] forward");
    assert_eq!(out.shape(), [1, rows, width]);
    let out = out.as_f32().unwrap();
    let max_diff = out
        .iter()
        .zip(&all)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < 1e-4, "[1, T, width] differs by {max_diff}");
    // One row in a higher-rank tensor keeps its shape too.
    let one_row = Tensor::from_f32(&values[..width], vec![1, 1, width]).unwrap();
    let out = distributed
        .pipeline()
        .forward_tokens(&one_row, &tokens[..1], 0, 15)
        .await
        .expect("[1, 1, width] forward");
    assert_eq!(out.shape(), [1, 1, width]);
    let two = Tensor::from_f32(&values[..4 * width], vec![2, 2, width]).unwrap();
    let refused = distributed
        .pipeline()
        .forward_tokens(&two, &[], 0, 14)
        .await
        .expect_err("several sequences in one tensor are refused");
    assert!(
        refused.to_string().contains("several sequences"),
        "{refused}"
    );
}

/// Streaming without a budget is refused before any shard is contacted.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn streaming_without_a_budget_is_refused_up_front() {
    use llama_rs::distributed::{ClusterConfig, Coordinator};
    let (_dir, path) = common::write_tiny_moe_gguf();
    let cluster = ClusterConfig {
        model_path: path.to_string_lossy().into_owned(),
        // No shards at all: if the budget check ran after connecting, this
        // would fail with a connection error instead of the budget message.
        shards: vec![],
        local_load: true,
        streaming: true,
        streaming_budget_bytes: 0,
        ..Default::default()
    };
    // `.err()` rather than `expect_err`: DistributedModel is not Debug.
    let err = Coordinator::new(cluster)
        .setup_local()
        .await
        .err()
        .expect("streaming with no budget must be refused");
    assert!(
        err.to_string().contains("budget"),
        "the error must be about the budget, got: {err}"
    );
}

/// A budget below the loader's floor must fail at load, on the shard, with
/// the loader's own error -- which is also the proof that the streaming
/// configuration actually reached the loader rather than being dropped on
/// the way. An implementation that ignored the request's streaming fields
/// would load fine here.
#[tokio::test]
async fn a_streaming_budget_below_the_floor_is_refused_by_the_shard() {
    let (_dir, path) = common::write_tiny_moe_gguf();
    let port = find_free_port();
    let _server = start_shard("tiny-budget", port).await;
    let mut client = wait_for_shard(&format!("127.0.0.1:{port}"), Duration::from_secs(5)).await;
    configure_from_gguf(&mut client, &path, 0..1, None).await;

    let err = client
        .load_local(LoadLocalRequest {
            model_path: path.to_string_lossy().into_owned(),
            streaming: true,
            streaming_budget_bytes: 1,
            ..Default::default()
        })
        .await
        .expect_err("a 1-byte expert cache cannot hold one expert");
    assert!(
        err.message().contains("budget"),
        "the loader's budget error must reach the caller: {}",
        err.message()
    );
}

// ---------------------------------------------------------------------------
// CAI-53: the Engine can be pointed at a cluster.
// ---------------------------------------------------------------------------

/// `Engine::load` with `distributed_cluster` must build an engine whose model
/// is the pipeline, not a local load -- and that engine's forward must match
/// a single-node one. This is the seam `llama-rs run --distributed` goes
/// through, so it is what makes everything else in this file reachable by a
/// user.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_engine_loads_a_distributed_model_from_a_cluster_toml() {
    use llama_rs::engine::{Engine, EngineConfig};
    use llama_rs::model::{InferenceContext, Model, ModelLoader};

    let (dir, path) = common::write_tiny_moe_gguf();
    let ports = [find_free_port(), find_free_port()];
    let _a = start_shard("eng-a", ports[0]).await;
    let _b = start_shard("eng-b", ports[1]).await;
    for port in ports {
        wait_for_shard(&format!("127.0.0.1:{port}"), Duration::from_secs(5)).await;
    }

    // A real TOML on disk, as a user would write it. `model_path` is left
    // out on purpose: the engine supplies it from the model argument.
    let toml_path = dir.path().join("cluster.toml");
    std::fs::write(
        &toml_path,
        format!(
            r#"
model_path = ""
use_gpu = false
max_seq_len = 64
local_load = true

[[shards]]
name = "eng-a"
address = "127.0.0.1:{}"

[[shards]]
name = "eng-b"
address = "127.0.0.1:{}"
"#,
            ports[0], ports[1]
        ),
    )
    .unwrap();

    let engine = Engine::load(EngineConfig {
        model_path: path.to_string_lossy().into_owned(),
        distributed_cluster: Some(toml_path.to_string_lossy().into_owned()),
        use_gpu: false,
        ..Default::default()
    })
    .expect("the engine must load a distributed model from a cluster TOML");

    let single = ModelLoader::load(&path).unwrap().build_model().unwrap();
    let backend: std::sync::Arc<dyn llama_rs::Backend> =
        std::sync::Arc::from(llama_rs::backend::default_backend());
    let mut ctx_d = engine.model().create_context(backend.clone());
    let mut ctx_s = InferenceContext::new(single.config(), backend.clone());

    // `Engine::embed` goes through `hidden_states`; a distributed engine must
    // answer it, matching single-node.
    {
        let mut hd = engine.model().create_context(backend.clone());
        let mut hs = InferenceContext::new(single.config(), backend.clone());
        let d = engine
            .model()
            .hidden_states(&[5u32], &mut hd)
            .expect("hidden_states");
        let s = single.hidden_states(&[5u32], &mut hs).unwrap();
        assert_last_row_matches(
            d.as_f32().unwrap(),
            s.as_f32().unwrap(),
            single.config().hidden_size,
            "hidden_states",
        );
    }

    for tok in [1u32, 7, 3] {
        let d = engine.model().forward(&[tok], &mut ctx_d).unwrap();
        let s = single.forward(&[tok], &mut ctx_s).unwrap();
        assert_last_row_matches(
            d.as_f32().unwrap(),
            s.as_f32().unwrap(),
            single.config().vocab_size,
            "engine",
        );
    }
}

/// A cluster with NO listed shards: the TOML's `[discovery]` table makes the
/// root run its Join service, two shards join it by IP (`--root`, mDNS off so
/// the test needs no multicast), and the engine plans the pipeline from them.
/// The result must match single-node inference -- for a multi-token prefill,
/// whose final hop now carries only the last row, and for decode steps.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_engine_forms_a_cluster_from_shards_that_join_by_ip() {
    use llama_rs::distributed::discovery::spawn_shard_joiner;
    use llama_rs::distributed::{JoinPlan, ShardIdentity};
    use llama_rs::engine::{Engine, EngineConfig};
    use llama_rs::model::{InferenceContext, Model, ModelLoader};

    let (dir, path) = common::write_tiny_moe_gguf();
    // Not `find_free_port`: that keeps the port bound for `start_shard`, and
    // here the ROOT's Join service binds it, inside `Engine::load`.
    let join_port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    // The cluster secret, shared by the root (via the TOML) and the shards.
    let secret_path = dir.path().join("cluster.secret");
    std::fs::write(&secret_path, b"integration-test-cluster-secret-0123").unwrap();
    let secret_spec = format!("file:{}", secret_path.display());
    let ports = [find_free_port(), find_free_port()];
    let secret = llama_rs::distributed::discovery::resolve_secret(Some(&secret_spec)).unwrap();
    let mut shards = Vec::new();
    for (name, port) in ["join-a", "join-b"].into_iter().zip(ports) {
        shards.push(start_joining_shard(name, port, secret.clone()).await);
    }
    let mut joiners = Vec::new();
    for (rank, (port, (_, instance_id, root))) in ports.iter().zip(&shards).enumerate() {
        wait_for_shard(&format!("127.0.0.1:{port}"), Duration::from_secs(5)).await;
        joiners.push(
            spawn_shard_joiner(
                ShardIdentity {
                    instance_id: Some(instance_id.clone()),
                    secret: secret.clone(),
                    cluster: "it".into(),
                    // Names sort against rank on purpose: the rank decides.
                    name: format!("joined-{}", 1 - rank),
                    grpc_port: *port,
                    rank: rank as u32,
                    advertise_host: None,
                    backend: "cpu".into(),
                },
                JoinPlan {
                    mdns: false,
                    root: Some(format!("127.0.0.1:{join_port}")),
                    mdns_wait: Duration::ZERO,
                    root_watch: Some(root.clone()),
                },
            )
            .unwrap(),
        );
    }

    let toml_path = dir.path().join("cluster.toml");
    std::fs::write(
        &toml_path,
        format!(
            r#"
model_path = ""
use_gpu = false
max_seq_len = 64
local_load = true

[discovery]
mdns = false
cluster = "it"
expected_shards = 2
timeout_secs = 30
join_port = {join_port}
secret = "{secret_spec}"
"#
        ),
    )
    .unwrap();

    let engine = Engine::load(EngineConfig {
        model_path: path.to_string_lossy().into_owned(),
        distributed_cluster: Some(toml_path.to_string_lossy().into_owned()),
        use_gpu: false,
        ..Default::default()
    })
    .expect("the engine must form a cluster from shards that joined");
    drop(joiners);

    let single = ModelLoader::load(&path).unwrap().build_model().unwrap();
    let backend: std::sync::Arc<dyn llama_rs::Backend> =
        std::sync::Arc::from(llama_rs::backend::default_backend());
    let mut ctx_d = engine.model().create_context(backend.clone());
    let mut ctx_s = InferenceContext::new(single.config(), backend.clone());

    let prompt = [1u32, 7, 3, 12];
    let d = engine.model().forward(&prompt, &mut ctx_d).unwrap();
    let s = single.forward(&prompt, &mut ctx_s).unwrap();
    assert_last_row_matches(
        d.as_f32().unwrap(),
        s.as_f32().unwrap(),
        single.config().vocab_size,
        "joined-cluster prefill",
    );
    for tok in [5u32, 9] {
        let d = engine.model().forward(&[tok], &mut ctx_d).unwrap();
        let s = single.forward(&[tok], &mut ctx_s).unwrap();
        assert_last_row_matches(
            d.as_f32().unwrap(),
            s.as_f32().unwrap(),
            single.config().vocab_size,
            "joined-cluster decode",
        );
    }
}

/// Outside a tokio runtime the engine must refuse clearly, not panic inside
/// `block_in_place`. The CLI enters a runtime before calling `Engine::load`;
/// this pins the contract that makes that necessary.
#[test]
fn a_distributed_engine_outside_a_runtime_is_refused_clearly() {
    use llama_rs::engine::{Engine, EngineConfig};
    let (dir, path) = common::write_tiny_moe_gguf();
    let toml_path = dir.path().join("cluster.toml");
    std::fs::write(&toml_path, "model_path = \"\"\nlocal_load = true\n[[shards]]\nname = \"x\"\naddress = \"127.0.0.1:1\"\n").unwrap();

    let err = Engine::load(EngineConfig {
        model_path: path.to_string_lossy().into_owned(),
        distributed_cluster: Some(toml_path.to_string_lossy().into_owned()),
        ..Default::default()
    })
    .err()
    .expect("no runtime must be an error, not a panic");
    assert!(
        err.to_string().contains("runtime"),
        "the error must say a runtime is required: {err}"
    );
}

// ---------------------------------------------------------------------------
// CAI-53 B3: the models this work is actually for.
// ---------------------------------------------------------------------------

/// A GLM-5.2-shaped model -- MLA attention, MoE experts, and a DSA indexer
/// schedule -- across two shards, matching the single-node model at every
/// position.
///
/// The fixture carries the real GLM schedule: a dense prefix, then a `Full`
/// layer (computes the DSA selection) followed by `Shared` layers (attend over
/// it). A byte-balanced two-way split puts the stage boundary right after the
/// `Full` layer, so the selection must cross the wire for the next stage to
/// attend over anything -- that is the per-token `carried_selection` field,
/// and this test is what makes it real. The straddle is asserted from the
/// schedule itself before anything else runs.
/// `index_topk = 2` keeps DSA genuinely sparse from position 2 on; a large
/// top_k would be dense-equivalent and hide a broken hand-off.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_two_shard_local_pipeline_matches_single_node_on_a_glm_dsa_model() {
    use llama_rs::distributed::{ClusterConfig, Coordinator, ShardSpec};
    use llama_rs::model::{Model, ModelLoader};

    // freq 2, skip 0: Full at layers 1 and 3, Shared at 2. Without an explicit
    // schedule the loader falls back to GLM-5.2's (freq 4, skip 3) and no
    // layer in this four-layer fixture ever runs the indexer.
    let (_dir, path) = common::write_tiny_glm_dsa_gguf_full_scheduled(
        2,
        2,
        common::MtpShape::SharedTables,
        Some((2, 0)),
    );

    // Confirm the premise before relying on it, from the model's OWN schedule
    // rather than a hard-coded layer count: the stage boundary must fall
    // after a `Full` layer and before a `Shared` one, or a lost hand-off
    // would be invisible here.
    let plan = ModelLoader::plan_only(&path).unwrap();
    let ranges = plan.partition(2);
    let dsa = plan
        .config
        .dsa
        .as_ref()
        .expect("the GLM fixture carries a DSA schedule");
    let boundary = ranges[0].end;
    assert!(
        boundary >= 1 && boundary < plan.config.num_layers,
        "degenerate split {ranges:?}"
    );
    assert!(
        dsa.layer_is_scheduled(boundary - 1) && !dsa.layer_is_scheduled(boundary),
        "the split {ranges:?} must end stage 0 on a Full layer and start stage 1 on a \
         Shared one, so the selection has to cross the wire; layer {} scheduled = {}, \
         layer {boundary} scheduled = {}",
        boundary - 1,
        dsa.layer_is_scheduled(boundary - 1),
        dsa.layer_is_scheduled(boundary)
    );

    let ports = [find_free_port(), find_free_port()];
    let _a = start_shard("glm-a", ports[0]).await;
    let _b = start_shard("glm-b", ports[1]).await;
    for port in ports {
        wait_for_shard(&format!("127.0.0.1:{port}"), Duration::from_secs(5)).await;
    }
    let cluster = ClusterConfig {
        model_path: path.to_string_lossy().into_owned(),
        shards: ports
            .iter()
            .enumerate()
            .map(|(i, p)| ShardSpec {
                name: format!("glm-{i}"),
                address: format!("127.0.0.1:{p}"),
                layer_start: None,
                layer_end: None,
            })
            .collect(),
        use_gpu: false,
        max_seq_len: 64,
        local_load: true,
        ..Default::default()
    };
    let distributed = Coordinator::new(cluster)
        .setup_local()
        .await
        .expect("two shards must set up from a local GLM checkpoint");

    let loader = ModelLoader::load(&path).unwrap();
    let single = llama_rs::model::glm::build_glm_model(&loader).unwrap();
    let backend: std::sync::Arc<dyn llama_rs::Backend> =
        std::sync::Arc::from(llama_rs::backend::default_backend());
    // The distributed model keeps a plain context (it only embeds and
    // projects locally); the DeepSeek model insists on its own, which
    // carries the MLA cache.
    let mut ctx_d = distributed.create_context(backend.clone());
    let mut ctx_s = single.create_context(backend.clone());

    // Six tokens: positions 2..6 are past top_k, so the selection is sparse
    // and a stage that lost it would attend over the wrong keys.
    for (pos, tok) in [1u32, 5, 3, 9, 2, 7].iter().enumerate() {
        let d = distributed
            .forward(&[*tok], &mut ctx_d)
            .expect("distributed forward");
        let s = single
            .forward(&[*tok], &mut ctx_s)
            .expect("single-node forward");
        assert_last_row_matches(
            d.as_f32().unwrap(),
            s.as_f32().unwrap(),
            single.config().vocab_size,
            &format!("GLM position {pos}"),
        );
    }
}

/// The GPU twin of `a_two_shard_local_pipeline_matches_single_node_on_a_glm_dsa_model`:
/// the same split, the same straddled DSA hand-off, but every shard runs its
/// range through the fused CUDA engine (`ShardLayers::MlaGpu`) instead of
/// driving the CPU layer code through `CudaBackend`. The oracle is the
/// single-node fused GPU model, whose `process_tokens` output is what a
/// chain of `process_hidden` ranges reproduces bit for bit (see
/// `tests/glm_dsa_gpu.rs`); only the coordinator's CPU-side `output_norm` +
/// head differ from the device kernels, so the logits are compared with the
/// same tolerance the CPU test uses and additionally required to agree on
/// the argmax at every position.
///
/// What this pins that the layer-range oracles cannot: the shard actually
/// SELECTS the fused path when its backend is CUDA (`use_gpu` on both the
/// shard and the cluster), threads `position` and the carried selection
/// through the wire correctly, and survives `Reset`.
#[cfg(feature = "cuda")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_two_gpu_shard_local_pipeline_matches_the_fused_single_node_model() {
    use llama_rs::backend::cuda::deepseek_gpu::{DeepSeekGpuInference, RowMask, RowSelect};
    use llama_rs::distributed::{ClusterConfig, Coordinator, ShardSpec};
    use llama_rs::model::{Model, ModelLoader};

    let (_dir, path) = common::write_tiny_glm_dsa_gguf_full_scheduled(
        2,
        2,
        common::MtpShape::SharedTables,
        Some((2, 0)),
    );
    let plan = ModelLoader::plan_only(&path).unwrap();
    let ranges = plan.partition(2);
    let dsa = plan
        .config
        .dsa
        .as_ref()
        .expect("GLM fixture carries a DSA schedule");
    let boundary = ranges[0].end;
    assert!(
        dsa.layer_is_scheduled(boundary - 1) && !dsa.layer_is_scheduled(boundary),
        "the split {ranges:?} must straddle a Full -> Shared boundary"
    );

    let ports = [find_free_port(), find_free_port()];
    let _a = start_gpu_shard("glm-gpu-a", ports[0]).await;
    let _b = start_gpu_shard("glm-gpu-b", ports[1]).await;
    for port in ports {
        wait_for_shard(&format!("127.0.0.1:{port}"), Duration::from_secs(5)).await;
    }
    let cluster = ClusterConfig {
        model_path: path.to_string_lossy().into_owned(),
        shards: ports
            .iter()
            .enumerate()
            .map(|(i, p)| ShardSpec {
                name: format!("glm-gpu-{i}"),
                address: format!("127.0.0.1:{p}"),
                layer_start: None,
                layer_end: None,
            })
            .collect(),
        use_gpu: true,
        max_seq_len: 64,
        local_load: true,
        ..Default::default()
    };
    let distributed = Coordinator::new(cluster)
        .setup_local()
        .await
        .expect("two GPU shards must set up from a local GLM checkpoint");

    // Every shard must report a CUDA backend, or this test is the CPU test
    // wearing a different name.
    for port in ports {
        let mut client = ShardServiceClient::connect(format!("http://127.0.0.1:{port}"))
            .await
            .unwrap();
        let health = client
            .health(HealthRequest::default())
            .await
            .unwrap()
            .into_inner();
        assert_eq!(
            health.backend_name, "cuda",
            "shard on {port} is not on the GPU"
        );
        assert!(health.gpu_available);
    }

    let loader = ModelLoader::load(&path).unwrap();
    let single_cpu = llama_rs::model::glm::build_glm_model(&loader).unwrap();
    let vocab = single_cpu.config().vocab_size;
    let fused_model = llama_rs::model::glm::build_glm_model(&loader).unwrap();
    let mut fused = DeepSeekGpuInference::from_model(fused_model, 64, None, None)
        .expect("fused single-node GPU model must build");
    let backend: std::sync::Arc<dyn llama_rs::Backend> =
        std::sync::Arc::from(llama_rs::backend::default_backend());
    let mut ctx_d = distributed.create_context(backend.clone());

    let prompt = [1u32, 5, 3, 9, 2, 7];
    let run = |distributed: &llama_rs::distributed::DistributedModel,
               ctx_d: &mut llama_rs::model::InferenceContext,
               fused: &mut DeepSeekGpuInference| {
        for (pos, tok) in prompt.iter().enumerate() {
            let d = distributed
                .forward(&[*tok], ctx_d)
                .expect("distributed GPU forward");
            let d = d.as_f32().unwrap();
            let d_last = &d[d.len() - vocab..];
            let logits = fused
                .process_tokens(
                    &[*tok],
                    RowMask {
                        logits: RowSelect::Last,
                        hidden: RowSelect::None,
                    },
                )
                .expect("fused forward")
                .pop()
                .unwrap()
                .logits
                .unwrap();
            assert_last_row_matches(d_last, &logits, vocab, &format!("GLM GPU position {pos}"));
            let argmax = |v: &[f32]| {
                v.iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(i, _)| i)
                    .unwrap()
            };
            assert_eq!(
                argmax(d_last),
                argmax(&logits),
                "GLM GPU position {pos}: the pipeline and the fused single node disagree \
                 on the next token"
            );
        }
    };
    run(&distributed, &mut ctx_d, &mut fused);

    // A second sequence must not see the first one's KV or DSA key cache: a
    // fresh context starts at position 0, which makes the distributed model
    // send `Reset` to every shard, and the fused shard engine must honour it
    // by rewinding its own position.
    llama_rs::backend::GpuInference::reset(&mut fused);
    let mut ctx_d2 = distributed.create_context(backend.clone());
    run(&distributed, &mut ctx_d2, &mut fused);
}

/// A partially pinned cluster is a configuration error, not a silent fall
/// through to auto-partitioning that discards the pin.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_partially_pinned_cluster_is_refused_before_any_connection() {
    use llama_rs::distributed::{ClusterConfig, Coordinator, ShardSpec};
    let (_dir, path) = common::write_tiny_moe_gguf();
    let cluster = ClusterConfig {
        model_path: path.to_string_lossy().into_owned(),
        shards: vec![
            ShardSpec {
                name: "pinned".into(),
                address: "127.0.0.1:1".into(),
                layer_start: Some(0),
                layer_end: Some(1),
            },
            ShardSpec {
                name: "free".into(),
                address: "127.0.0.1:1".into(),
                layer_start: None,
                layer_end: None,
            },
        ],
        local_load: true,
        ..Default::default()
    };
    let err = Coordinator::new(cluster)
        .setup_local()
        .await
        .err()
        .expect("mixed manual/auto assignment must be refused");
    assert!(
        err.to_string().contains("all shards"),
        "the error must say assignments are all-or-none, got: {err}"
    );
}

/// `--distributed` on a SafeTensors checkpoint must refuse, not silently load
/// single-node.
#[test]
fn a_distributed_safetensors_checkpoint_is_refused() {
    use llama_rs::engine::{Engine, EngineConfig};
    let dir = tempfile::TempDir::new().unwrap();
    let st = dir.path().join("model.safetensors");
    std::fs::write(&st, b"not really").unwrap();
    let err = Engine::load(EngineConfig {
        model_path: st.to_string_lossy().into_owned(),
        distributed_cluster: Some("cluster.toml".into()),
        ..Default::default()
    })
    .err()
    .expect("must refuse");
    assert!(err.to_string().contains("GGUF"), "{err}");
}

/// A configured context length above the model's own is clamped, not obeyed:
/// the shards would otherwise allocate caches for positions the model cannot
/// attend to.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_context_length_above_the_models_own_is_clamped() {
    use llama_rs::distributed::{ClusterConfig, Coordinator, ShardSpec};
    use llama_rs::model::{Model, ModelLoader};
    let (_dir, path) = common::write_tiny_moe_gguf();
    let native = ModelLoader::load(&path).unwrap().config().max_seq_len;
    let port = find_free_port();
    let _a = start_shard("clamp", port).await;
    wait_for_shard(&format!("127.0.0.1:{port}"), Duration::from_secs(5)).await;
    let model = Coordinator::new(ClusterConfig {
        model_path: path.to_string_lossy().into_owned(),
        shards: vec![ShardSpec {
            name: "clamp".into(),
            address: format!("127.0.0.1:{port}"),
            layer_start: None,
            layer_end: None,
        }],
        use_gpu: false,
        max_seq_len: native * 1000,
        local_load: true,
        ..Default::default()
    })
    .setup_local()
    .await
    .expect("setup");
    assert_eq!(
        model.config().max_seq_len,
        native,
        "must clamp to the model's own maximum"
    );
}

/// An inverted or empty layer range in Configure is refused, not subtracted
/// into a 4-billion-layer cache.
#[tokio::test]
async fn an_inverted_configure_range_is_refused() {
    let port = find_free_port();
    let _server = start_shard("inverted", port).await;
    let mut client = wait_for_shard(&format!("127.0.0.1:{port}"), Duration::from_secs(5)).await;
    let err = client
        .configure(ConfigureRequest {
            max_sequences: 0,
            protocol_version: PROTOCOL_VERSION,
            hidden_size: HIDDEN_SIZE as u32,
            intermediate_size: INTERMEDIATE_SIZE as u32,
            num_layers: 4,
            num_heads: NUM_HEADS as u32,
            num_kv_heads: NUM_KV_HEADS as u32,
            head_dim: HEAD_DIM as u32,
            max_seq_len: MAX_SEQ_LEN as u32,
            norm_eps: 1e-5,
            rope_freq_base: 10000.0,
            rope_freq_scale: 1.0,
            use_neox_rope: false,
            layer_start: 3,
            layer_end: 1,
            use_gpu: false,
            wire_dtype: 0,
            kv_cache_type: 0,
            kv_cache_bits: 0,
            architecture_code: 0,
        })
        .await
        .expect_err("3..1 must be refused");
    assert!(err.message().contains("inverted"), "{}", err.message());
}

/// A shard loaded as MLA can be re-driven down the dense wire path after a
/// re-Configure, and the dense cache exists when it is needed.
#[tokio::test]
async fn load_layers_after_an_mla_local_load_still_forwards() {
    let (_dir, path) = common::write_tiny_glm_dsa_gguf_full(2);
    let port = find_free_port();
    let _server = start_shard("mla-then-dense", port).await;
    let mut client = wait_for_shard(&format!("127.0.0.1:{port}"), Duration::from_secs(5)).await;
    configure_from_gguf(&mut client, &path, 0..1, None).await;
    client
        .load_local(LoadLocalRequest {
            model_path: path.to_string_lossy().into_owned(),
            ..Default::default()
        })
        .await
        .expect("MLA local load");

    // Re-target the same shard at a dense synthetic layer over the wire.
    client
        .configure(ConfigureRequest {
            max_sequences: 0,
            protocol_version: PROTOCOL_VERSION,
            hidden_size: HIDDEN_SIZE as u32,
            intermediate_size: INTERMEDIATE_SIZE as u32,
            num_layers: 1,
            num_heads: NUM_HEADS as u32,
            num_kv_heads: NUM_KV_HEADS as u32,
            head_dim: HEAD_DIM as u32,
            max_seq_len: MAX_SEQ_LEN as u32,
            norm_eps: 1e-5,
            rope_freq_base: 10000.0,
            rope_freq_scale: 1.0,
            use_neox_rope: false,
            layer_start: 0,
            layer_end: 1,
            use_gpu: false,
            wire_dtype: 0,
            kv_cache_type: 0,
            kv_cache_bits: 0,
            architecture_code: 0,
        })
        .await
        .unwrap();
    client
        .load_layers(futures::stream::iter(vec![make_layer_data(0)]))
        .await
        .expect("dense load after MLA");
    let hidden = Tensor::from_f32(&[0.1f32; HIDDEN_SIZE], vec![HIDDEN_SIZE]).unwrap();
    client
        .forward(ForwardRequest {
            sequence_id: 0,
            hidden_state: Some(tensor_to_proto(&hidden)),
            position: 0,
            seq_len: 1,
            ..Default::default()
        })
        .await
        .expect("forward must find a dense KV cache");
}

// ---------------------------------------------------------------------------
// CAI-57 phase 4b: a whole prompt in one pipeline pass.
// ---------------------------------------------------------------------------

/// A two-shard local-load cluster: the coordinator's model plus the shard
/// tasks, which stop when this is dropped instead of running until the test
/// binary exits. Derefs to the model so tests read as before.
struct Cluster {
    model: llama_rs::distributed::DistributedModel,
    ports: [u16; 2],
    shards: Vec<tokio::task::JoinHandle<()>>,
}

impl std::ops::Deref for Cluster {
    type Target = llama_rs::distributed::DistributedModel;
    fn deref(&self) -> &Self::Target {
        &self.model
    }
}

impl Drop for Cluster {
    fn drop(&mut self) {
        for shard in &self.shards {
            shard.abort();
        }
    }
}

impl Cluster {
    /// A raw client to shard `i`, for reading its health counters.
    async fn shard_client(&self, i: usize) -> ShardServiceClient<tonic::transport::Channel> {
        wait_for_shard(
            &format!("127.0.0.1:{}", self.ports[i]),
            Duration::from_secs(5),
        )
        .await
    }
}

/// Bring up a two-shard local-load cluster over `path`.
async fn two_shard_cluster(path: &std::path::Path) -> Cluster {
    two_shard_cluster_with(path, 4).await
}

/// Same, with the shards' per-sequence cache cap.
async fn two_shard_cluster_with(path: &std::path::Path, max_sequences: usize) -> Cluster {
    use llama_rs::distributed::{ClusterConfig, Coordinator, ShardSpec};
    let ports = [find_free_port(), find_free_port()];
    let shards = vec![
        start_shard("pf-a", ports[0]).await,
        start_shard("pf-b", ports[1]).await,
    ];
    for port in ports {
        wait_for_shard(&format!("127.0.0.1:{port}"), Duration::from_secs(5)).await;
    }
    let model = Coordinator::new(ClusterConfig {
        model_path: path.to_string_lossy().into_owned(),
        shards: ports
            .iter()
            .enumerate()
            .map(|(i, p)| ShardSpec {
                name: format!("pf-{i}"),
                address: format!("127.0.0.1:{p}"),
                layer_start: None,
                layer_end: None,
            })
            .collect(),
        use_gpu: false,
        max_seq_len: 64,
        max_sequences,
        local_load: true,
        ..Default::default()
    })
    .setup_local()
    .await
    .expect("cluster setup");
    Cluster {
        model,
        ports,
        shards,
    }
}

/// A multi-token forward -- the whole prompt in one pipeline pass, every
/// stage layer-major over the rows -- must match a single-node multi-token
/// forward, and must leave the shards' caches in the same state, which the
/// follow-on single token proves.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_batched_prefill_matches_single_node_on_a_moe_model() {
    use llama_rs::model::{InferenceContext, Model, ModelLoader};
    let (_dir, path) = common::write_tiny_moe_gguf();
    let distributed = two_shard_cluster(&path).await;
    let single = ModelLoader::load(&path).unwrap().build_model().unwrap();
    let backend = backend_for_probe();
    let mut cd = distributed.create_context(backend.clone());
    let mut cs = InferenceContext::new(single.config(), backend.clone());
    let vocab = single.config().vocab_size;

    let prompt = [1u32, 7, 3, 12, 5];
    let d = distributed
        .forward(&prompt, &mut cd)
        .expect("batched distributed prefill");
    let s = single
        .forward(&prompt, &mut cs)
        .expect("single-node prefill");
    assert_last_row_matches(
        d.as_f32().unwrap(),
        s.as_f32().unwrap(),
        vocab,
        "prefill (5 rows)",
    );
    assert_eq!(
        cd.position,
        prompt.len(),
        "the context must advance by the whole prompt"
    );

    // The shards must now hold KV for all five positions: decode one more.
    let d = distributed.forward(&[9], &mut cd).unwrap();
    let s = single.forward(&[9], &mut cs).unwrap();
    assert_last_row_matches(
        d.as_f32().unwrap(),
        s.as_f32().unwrap(),
        vocab,
        "decode after prefill",
    );
}

/// Same bar on the GLM (MLA + DSA) fixture, where the per-row DSA selections
/// have to cross the stage boundary: with `index_topk = 2` rows 2.. are
/// sparse, and a boundary between a Full and a Shared layer means the next
/// stage attends over whatever selection travelled with each row.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_batched_prefill_matches_single_node_on_a_glm_dsa_model() {
    use llama_rs::model::{Model, ModelLoader};
    let (_dir, path) = common::write_tiny_glm_dsa_gguf_full_scheduled(
        2,
        2,
        common::MtpShape::SharedTables,
        Some((2, 0)),
    );
    let distributed = two_shard_cluster(&path).await;
    let loader = ModelLoader::load(&path).unwrap();
    let single = llama_rs::model::glm::build_glm_model(&loader).unwrap();
    let backend = backend_for_probe();
    let mut cd = distributed.create_context(backend.clone());
    let mut cs = single.create_context(backend.clone());
    let vocab = single.config().vocab_size;

    let prompt = [1u32, 5, 3, 9, 2, 7];
    let d = distributed
        .forward(&prompt, &mut cd)
        .expect("batched GLM prefill");
    let s = single
        .forward(&prompt, &mut cs)
        .expect("single-node GLM prefill");
    assert_last_row_matches(
        d.as_f32().unwrap(),
        s.as_f32().unwrap(),
        vocab,
        "GLM prefill (6 rows)",
    );

    let d = distributed.forward(&[4], &mut cd).unwrap();
    let s = single.forward(&[4], &mut cs).unwrap();
    assert_last_row_matches(
        d.as_f32().unwrap(),
        s.as_f32().unwrap(),
        vocab,
        "GLM decode after prefill",
    );
}

// ---------------------------------------------------------------------------
// CAI-57 phase 4c: several sequences in flight at once.
// ---------------------------------------------------------------------------

/// Two contexts driven turn about through the same cluster must each match
/// their own single-node run: the shards keep KV per sequence id, not one
/// cache for whoever forwarded last. `ctx.reset()` then reuses an id at
/// position 0, which has to start that sequence over on every shard.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn interleaved_sequences_keep_their_own_kv_on_every_shard() {
    use llama_rs::model::{InferenceContext, Model, ModelLoader};
    let (_dir, path) = common::write_tiny_moe_gguf();
    let distributed = two_shard_cluster(&path).await;
    let single = ModelLoader::load(&path).unwrap().build_model().unwrap();
    let backend = backend_for_probe();
    let vocab = single.config().vocab_size;

    let a = [1u32, 7, 3, 12];
    let b = [5u32, 2, 9, 4];
    let mut da = distributed.create_context(backend.clone());
    let mut db = distributed.create_context(backend.clone());
    let mut sa = InferenceContext::new(single.config(), backend.clone());
    let mut sb = InferenceContext::new(single.config(), backend.clone());
    assert_ne!(
        da.sequence_id, db.sequence_id,
        "contexts must be distinct sequences"
    );

    for t in 0..a.len() {
        let d = distributed.forward(&[a[t]], &mut da).unwrap();
        let s = single.forward(&[a[t]], &mut sa).unwrap();
        assert_last_row_matches(
            d.as_f32().unwrap(),
            s.as_f32().unwrap(),
            vocab,
            &format!("sequence A, position {t}"),
        );
        let d = distributed.forward(&[b[t]], &mut db).unwrap();
        let s = single.forward(&[b[t]], &mut sb).unwrap();
        assert_last_row_matches(
            d.as_f32().unwrap(),
            s.as_f32().unwrap(),
            vocab,
            &format!("sequence B, position {t}"),
        );
    }

    // Same id, position 0 again: the shards must drop A's four positions.
    da.reset();
    sa.reset();
    let d = distributed.forward(&[b[0]], &mut da).unwrap();
    let s = single.forward(&[b[0]], &mut sa).unwrap();
    assert_last_row_matches(
        d.as_f32().unwrap(),
        s.as_f32().unwrap(),
        vocab,
        "sequence A after reset",
    );
    // And B is untouched by that.
    let d = distributed.forward(&[a[0]], &mut db).unwrap();
    let s = single.forward(&[a[0]], &mut sb).unwrap();
    assert_last_row_matches(
        d.as_f32().unwrap(),
        s.as_f32().unwrap(),
        vocab,
        "sequence B after A's reset",
    );
}

/// Two sequences forwarded CONCURRENTLY -- no lock on the coordinator, each
/// stage serialising only its own work -- must produce what each would alone.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_sequences_pipeline_through_the_stages() {
    use llama_rs::model::{InferenceContext, Model, ModelLoader};
    let (_dir, path) = common::write_tiny_moe_gguf();
    let distributed = std::sync::Arc::new(two_shard_cluster(&path).await);
    let single = ModelLoader::load(&path).unwrap().build_model().unwrap();
    let backend = backend_for_probe();
    let vocab = single.config().vocab_size;

    let prompts: [Vec<u32>; 3] = [vec![1, 7, 3, 12, 5], vec![5, 2, 9], vec![4, 4, 1, 8]];
    let mut tasks = Vec::new();
    for prompt in prompts.clone() {
        let model = distributed.clone();
        let backend = backend.clone();
        tasks.push(tokio::task::spawn_blocking(move || {
            let mut ctx = model.create_context(backend);
            // Prefill in one pass, then decode two more tokens.
            let mut outs = vec![model.forward(&prompt, &mut ctx).unwrap()];
            for tok in [3u32, 11] {
                outs.push(model.forward(&[tok], &mut ctx).unwrap());
            }
            outs
        }));
    }
    for (i, task) in tasks.into_iter().enumerate() {
        let outs = task.await.expect("forward task");
        let mut cs = InferenceContext::new(single.config(), backend.clone());
        let mut expected = vec![single.forward(&prompts[i], &mut cs).unwrap()];
        for tok in [3u32, 11] {
            expected.push(single.forward(&[tok], &mut cs).unwrap());
        }
        for (step, (d, s)) in outs.iter().zip(&expected).enumerate() {
            assert_last_row_matches(
                d.as_f32().unwrap(),
                s.as_f32().unwrap(),
                vocab,
                &format!("concurrent sequence {i}, step {step}"),
            );
        }
    }
}

/// Past `max_sequences` the least recently used sequence is evicted, and its
/// next token FAILS -- continuing on an empty cache would be silently wrong.
/// The sequence that displaced it is unaffected.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_evicted_sequence_fails_instead_of_continuing_on_an_empty_cache() {
    use llama_rs::model::{InferenceContext, Model, ModelLoader};
    let (_dir, path) = common::write_tiny_moe_gguf();
    let distributed = two_shard_cluster_with(&path, 1).await;
    let single = ModelLoader::load(&path).unwrap().build_model().unwrap();
    let backend = backend_for_probe();
    let vocab = single.config().vocab_size;

    let mut da = distributed.create_context(backend.clone());
    let mut db = distributed.create_context(backend.clone());
    distributed.forward(&[1], &mut da).unwrap();
    // B starts: with room for one sequence, A is evicted on every shard.
    let mut sb = InferenceContext::new(single.config(), backend.clone());
    let d = distributed.forward(&[5], &mut db).unwrap();
    let s = single.forward(&[5], &mut sb).unwrap();
    assert_last_row_matches(d.as_f32().unwrap(), s.as_f32().unwrap(), vocab, "B start");

    let err = distributed
        .forward(&[7], &mut da)
        .expect_err("a continued sequence whose cache was evicted must fail");
    assert!(
        matches!(err, llama_rs::model::ModelError::SequenceEvicted { sequence_id } if sequence_id == da.sequence_id),
        "the error must be the typed eviction, carrying the sequence: {err}"
    );
    let text = err.to_string();
    assert!(
        text.contains("evicted") && text.contains("max_sequences"),
        "and its text must say what happened and which knob fixes it: {text}"
    );

    // B keeps going, matching single-node.
    let d = distributed.forward(&[2], &mut db).unwrap();
    let s = single.forward(&[2], &mut sb).unwrap();
    assert_last_row_matches(
        d.as_f32().unwrap(),
        s.as_f32().unwrap(),
        vocab,
        "B continues",
    );
}

/// With room for two, touching A again makes B the least recently used even
/// though A is older; starting C must evict B, not A. Only a multi-candidate
/// table can tell LRU from FIFO or from HashMap order.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn lru_evicts_the_least_recently_used_sequence_not_the_oldest() {
    use llama_rs::model::{InferenceContext, Model, ModelError, ModelLoader};
    let (_dir, path) = common::write_tiny_moe_gguf();
    let distributed = two_shard_cluster_with(&path, 2).await;
    let single = ModelLoader::load(&path).unwrap().build_model().unwrap();
    let backend = backend_for_probe();
    let vocab = single.config().vocab_size;

    let mut da = distributed.create_context(backend.clone());
    let mut db = distributed.create_context(backend.clone());
    let mut dc = distributed.create_context(backend.clone());
    let mut sa = InferenceContext::new(single.config(), backend.clone());
    distributed.forward(&[1], &mut da).unwrap(); // A: tick 1
    single.forward(&[1], &mut sa).unwrap();
    distributed.forward(&[5], &mut db).unwrap(); // B: tick 2
    distributed.forward(&[7], &mut da).unwrap(); // A again: tick 3, B is now LRU
    single.forward(&[7], &mut sa).unwrap();
    distributed.forward(&[2], &mut dc).unwrap(); // C starts: evicts B

    let err = distributed
        .forward(&[9], &mut db)
        .expect_err("B was evicted");
    assert!(matches!(err, ModelError::SequenceEvicted { .. }), "{err}");
    let d = distributed
        .forward(&[3], &mut da)
        .expect("A was touched more recently and survives");
    let s = single.forward(&[3], &mut sa).unwrap();
    assert_last_row_matches(
        d.as_f32().unwrap(),
        s.as_f32().unwrap(),
        vocab,
        "A after B's eviction",
    );
}

/// Releasing a finished sequence frees its slot: the next new sequence then
/// starts without evicting anyone, and the released id can start over.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn releasing_a_sequence_frees_its_slot_without_evicting_others() {
    use llama_rs::model::{InferenceContext, Model, ModelLoader};
    let (_dir, path) = common::write_tiny_moe_gguf();
    let distributed = two_shard_cluster_with(&path, 2).await;
    let single = ModelLoader::load(&path).unwrap().build_model().unwrap();
    let backend = backend_for_probe();
    let vocab = single.config().vocab_size;

    let mut da = distributed.create_context(backend.clone());
    let mut db = distributed.create_context(backend.clone());
    let mut dc = distributed.create_context(backend.clone());
    let mut sb = InferenceContext::new(single.config(), backend.clone());
    distributed.forward(&[1], &mut da).unwrap();
    distributed.forward(&[5], &mut db).unwrap();
    single.forward(&[5], &mut sb).unwrap();

    distributed.release_sequence(&da).expect("release");
    let mut shard = distributed.shard_client(0).await;
    let health = shard
        .health(HealthRequest::default())
        .await
        .unwrap()
        .into_inner();
    assert_eq!(health.sequences_live, 1, "A was released, B remains");
    assert_eq!(health.max_sequences, 2);

    // C takes the freed slot; B, the only other live sequence, is untouched
    // -- it was the LRU and would have been the victim otherwise.
    distributed.forward(&[2], &mut dc).unwrap();
    let d = distributed
        .forward(&[9], &mut db)
        .expect("B must not have been evicted");
    let s = single.forward(&[9], &mut sb).unwrap();
    assert_last_row_matches(
        d.as_f32().unwrap(),
        s.as_f32().unwrap(),
        vocab,
        "B after release+C",
    );
    let health = shard
        .health(HealthRequest::default())
        .await
        .unwrap()
        .into_inner();
    assert_eq!(health.sequences_evicted, 0, "nothing was evicted");
    assert!(health.memory_used > 0, "two dense caches are live");

    // The released context starts over cleanly at position 0.
    da.reset();
    let mut sa = InferenceContext::new(single.config(), backend.clone());
    let d = distributed.forward(&[4], &mut da).unwrap();
    let s = single.forward(&[4], &mut sa).unwrap();
    assert_last_row_matches(
        d.as_f32().unwrap(),
        s.as_f32().unwrap(),
        vocab,
        "A restarted",
    );
}

/// The same eviction contract on the MLA/GLM stack, where the per-sequence
/// cache is `mla_cache_for_layers` and carries DSA state, and the shard must
/// report its memory rather than zero.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_evicted_mla_sequence_fails_and_health_reports_mla_memory() {
    use llama_rs::model::{Model, ModelError, ModelLoader};
    let (_dir, path) = common::write_tiny_glm_dsa_gguf_full_scheduled(
        2,
        2,
        common::MtpShape::SharedTables,
        Some((2, 0)),
    );
    let distributed = two_shard_cluster_with(&path, 1).await;
    let loader = ModelLoader::load(&path).unwrap();
    let single = llama_rs::model::glm::build_glm_model(&loader).unwrap();
    let backend = backend_for_probe();
    let vocab = single.config().vocab_size;

    let mut da = distributed.create_context(backend.clone());
    let mut db = distributed.create_context(backend.clone());
    let mut sb = single.create_context(backend.clone());
    distributed.forward(&[1, 5], &mut da).unwrap();
    let mut shard = distributed.shard_client(1).await;
    let health = shard
        .health(HealthRequest::default())
        .await
        .unwrap()
        .into_inner();
    assert!(
        health.memory_used > 0,
        "an MLA sequence holds K/V and indexer caches; the shard must say so"
    );
    assert_eq!(health.sequences_live, 1);

    let d = distributed.forward(&[3, 9], &mut db).unwrap();
    let s = single.forward(&[3, 9], &mut sb).unwrap();
    assert_last_row_matches(d.as_f32().unwrap(), s.as_f32().unwrap(), vocab, "B on MLA");
    let err = distributed
        .forward(&[7], &mut da)
        .expect_err("A was evicted");
    assert!(matches!(err, ModelError::SequenceEvicted { .. }), "{err}");
    let health = shard
        .health(HealthRequest::default())
        .await
        .unwrap()
        .into_inner();
    assert_eq!(health.sequences_evicted, 1);
    let d = distributed.forward(&[4], &mut db).unwrap();
    let s = single.forward(&[4], &mut sb).unwrap();
    assert_last_row_matches(
        d.as_f32().unwrap(),
        s.as_f32().unwrap(),
        vocab,
        "B continues on MLA",
    );
}

/// Concurrent sequences on the MLA/GLM stack: per-row DSA selections and the
/// per-sequence indexer scratch must not bleed between sequences in flight.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_mla_sequences_pipeline_through_the_stages() {
    use llama_rs::model::{Model, ModelLoader};
    let (_dir, path) = common::write_tiny_glm_dsa_gguf_full_scheduled(
        2,
        2,
        common::MtpShape::SharedTables,
        Some((2, 0)),
    );
    let distributed = std::sync::Arc::new(two_shard_cluster(&path).await);
    let loader = ModelLoader::load(&path).unwrap();
    let single = llama_rs::model::glm::build_glm_model(&loader).unwrap();
    let backend = backend_for_probe();
    let vocab = single.config().vocab_size;

    let prompts: [Vec<u32>; 3] = [vec![1, 5, 3, 9, 2, 7], vec![4, 4, 1], vec![8, 2, 6, 6]];
    let mut tasks = Vec::new();
    for prompt in prompts.clone() {
        let model = distributed.clone();
        let backend = backend.clone();
        tasks.push(tokio::task::spawn_blocking(move || {
            let mut ctx = model.create_context(backend);
            let mut outs = vec![model.forward(&prompt, &mut ctx).unwrap()];
            for tok in [3u32, 11] {
                outs.push(model.forward(&[tok], &mut ctx).unwrap());
            }
            outs
        }));
    }
    for (i, task) in tasks.into_iter().enumerate() {
        let outs = task.await.expect("forward task");
        let mut cs = single.create_context(backend.clone());
        let mut expected = vec![single.forward(&prompts[i], &mut cs).unwrap()];
        for tok in [3u32, 11] {
            expected.push(single.forward(&[tok], &mut cs).unwrap());
        }
        for (step, (d, s)) in outs.iter().zip(&expected).enumerate() {
            assert_last_row_matches(
                d.as_f32().unwrap(),
                s.as_f32().unwrap(),
                vocab,
                &format!("concurrent MLA sequence {i}, step {step}"),
            );
        }
    }
}

/// A one-layer synthetic dense shard, configured and loaded, for wire-level
/// rejection tests.
async fn configured_dense_shard(name: &str) -> ShardServiceClient<tonic::transport::Channel> {
    let port = find_free_port();
    let handle = start_shard(name, port).await;
    std::mem::forget(handle);
    let mut client = wait_for_shard(&format!("127.0.0.1:{port}"), Duration::from_secs(5)).await;
    client
        .configure(ConfigureRequest {
            max_sequences: 0,
            protocol_version: PROTOCOL_VERSION,
            hidden_size: HIDDEN_SIZE as u32,
            intermediate_size: INTERMEDIATE_SIZE as u32,
            num_layers: 1,
            num_heads: NUM_HEADS as u32,
            num_kv_heads: NUM_KV_HEADS as u32,
            head_dim: HEAD_DIM as u32,
            max_seq_len: MAX_SEQ_LEN as u32,
            norm_eps: 1e-5,
            rope_freq_base: 10000.0,
            rope_freq_scale: 1.0,
            use_neox_rope: false,
            layer_start: 0,
            layer_end: 1,
            use_gpu: false,
            wire_dtype: 0,
            kv_cache_type: 0,
            kv_cache_bits: 0,
            architecture_code: 0,
        })
        .await
        .unwrap();
    client
        .load_layers(futures::stream::iter(vec![make_layer_data(0)]))
        .await
        .unwrap();
    client
}

/// Every malformed hidden state the wire can carry is refused with
/// InvalidArgument -- never a panic that drops the connection -- and the shard
/// still serves a well-formed request afterwards.
#[tokio::test]
async fn malformed_hidden_states_are_rejected_not_panicked_on() {
    let mut client = configured_dense_shard("test-reject").await;
    let cases: Vec<(&str, Tensor, u32, usize)> = vec![
        (
            "zero-width rows",
            Tensor::from_f32(&[], vec![2, 0]).unwrap(),
            0,
            0,
        ),
        (
            "rank 3",
            Tensor::from_f32(&vec![0.1f32; 2 * HIDDEN_SIZE], vec![1, 2, HIDDEN_SIZE]).unwrap(),
            0,
            0,
        ),
        (
            "wrong width",
            Tensor::from_f32(&[0.1f32; HIDDEN_SIZE / 2], vec![HIDDEN_SIZE / 2]).unwrap(),
            0,
            0,
        ),
        (
            "past the configured context",
            Tensor::from_f32(&vec![0.1f32; 2 * HIDDEN_SIZE], vec![2, HIDDEN_SIZE]).unwrap(),
            (MAX_SEQ_LEN - 1) as u32,
            0,
        ),
        (
            "mismatched row_selections",
            Tensor::from_f32(&vec![0.1f32; 3 * HIDDEN_SIZE], vec![3, HIDDEN_SIZE]).unwrap(),
            0,
            2,
        ),
    ];
    for (what, hidden, position, selections) in cases {
        let status = client
            .forward(ForwardRequest {
                sequence_id: 7,
                hidden_state: Some(tensor_to_proto(&hidden)),
                position,
                seq_len: position + 1,
                row_selections: (0..selections)
                    .map(|_| llama_rs::distributed::proto::CarriedSelection {
                        present: false,
                        selection: Vec::new(),
                    })
                    .collect(),
                tokens: Vec::new(),
                last_row_only: false,
            })
            .await
            .expect_err(what);
        assert_eq!(
            status.code(),
            tonic::Code::InvalidArgument,
            "{what}: {status}"
        );
    }
    // Still alive and serving.
    let hidden = Tensor::from_f32(&[0.1f32; HIDDEN_SIZE], vec![HIDDEN_SIZE]).unwrap();
    let ok = client
        .forward(ForwardRequest {
            sequence_id: 7,
            hidden_state: Some(tensor_to_proto(&hidden)),
            position: 0,
            seq_len: 1,
            ..Default::default()
        })
        .await
        .expect("a well-formed forward after the rejections")
        .into_inner();
    assert!(ok.success);
}

/// A coordinator speaking another protocol version is refused at Configure,
/// before any state changes -- proto3 would otherwise let it through with
/// default fields and the shard would quietly compute the wrong thing.
#[tokio::test]
async fn a_coordinator_on_another_protocol_version_is_refused() {
    let port = find_free_port();
    let _handle = start_shard("test-protocol", port).await;
    let mut client = wait_for_shard(&format!("127.0.0.1:{port}"), Duration::from_secs(5)).await;
    let status = client
        .configure(ConfigureRequest {
            max_sequences: 0,
            protocol_version: 0,
            hidden_size: HIDDEN_SIZE as u32,
            intermediate_size: INTERMEDIATE_SIZE as u32,
            num_layers: 1,
            num_heads: NUM_HEADS as u32,
            num_kv_heads: NUM_KV_HEADS as u32,
            head_dim: HEAD_DIM as u32,
            max_seq_len: MAX_SEQ_LEN as u32,
            norm_eps: 1e-5,
            rope_freq_base: 10000.0,
            rope_freq_scale: 1.0,
            use_neox_rope: false,
            layer_start: 0,
            layer_end: 1,
            use_gpu: false,
            wire_dtype: 0,
            kv_cache_type: 0,
            kv_cache_bits: 0,
            architecture_code: 0,
        })
        .await
        .expect_err("protocol 0 must be refused");
    assert_eq!(status.code(), tonic::Code::FailedPrecondition);
    assert!(status.message().contains("protocol"), "{status}");
    let health = client
        .health(HealthRequest::default())
        .await
        .unwrap()
        .into_inner();
    assert_eq!(health.layer_end, 0, "the refused Configure changed nothing");
    // A current coordinator is answered with the shard's version.
    let ok = configured_dense_shard("test-protocol-ok").await;
    drop(ok);
}

/// A shard-level reset of ONE sequence leaves the others in place.
#[tokio::test]
async fn resetting_one_sequence_leaves_the_others_intact() {
    let mut client = configured_dense_shard("test-reset-one").await;
    let hidden = Tensor::from_f32(&[0.1f32; HIDDEN_SIZE], vec![HIDDEN_SIZE]).unwrap();
    // Default cap on a synthetic shard is 1; ask for room for two.
    client
        .configure(ConfigureRequest {
            max_sequences: 2,
            protocol_version: PROTOCOL_VERSION,
            hidden_size: HIDDEN_SIZE as u32,
            intermediate_size: INTERMEDIATE_SIZE as u32,
            num_layers: 1,
            num_heads: NUM_HEADS as u32,
            num_kv_heads: NUM_KV_HEADS as u32,
            head_dim: HEAD_DIM as u32,
            max_seq_len: MAX_SEQ_LEN as u32,
            norm_eps: 1e-5,
            rope_freq_base: 10000.0,
            rope_freq_scale: 1.0,
            use_neox_rope: false,
            layer_start: 0,
            layer_end: 1,
            use_gpu: false,
            wire_dtype: 0,
            kv_cache_type: 0,
            kv_cache_bits: 0,
            architecture_code: 0,
        })
        .await
        .unwrap();
    client
        .load_layers(futures::stream::iter(vec![make_layer_data(0)]))
        .await
        .unwrap();
    for id in [11u64, 22] {
        client
            .forward(ForwardRequest {
                sequence_id: id,
                hidden_state: Some(tensor_to_proto(&hidden)),
                position: 0,
                seq_len: 1,
                ..Default::default()
            })
            .await
            .unwrap();
    }
    client
        .reset_kv_cache(ResetRequest { sequence_id: 11 })
        .await
        .unwrap();
    let health = client
        .health(HealthRequest::default())
        .await
        .unwrap()
        .into_inner();
    assert_eq!(health.sequences_live, 1);
    // 22 continues; 11 is gone.
    client
        .forward(ForwardRequest {
            sequence_id: 22,
            hidden_state: Some(tensor_to_proto(&hidden)),
            position: 1,
            seq_len: 2,
            ..Default::default()
        })
        .await
        .expect("22 was not reset");
    let status = client
        .forward(ForwardRequest {
            sequence_id: 11,
            hidden_state: Some(tensor_to_proto(&hidden)),
            position: 1,
            seq_len: 2,
            ..Default::default()
        })
        .await
        .expect_err("11 was reset");
    assert_eq!(status.code(), tonic::Code::NotFound, "{status}");
}

// ---------------------------------------------------------------------------
// qwen4exp (Qwen3.8-Flash-Next): the widened hyper-connection residual.
// ---------------------------------------------------------------------------

/// THE correctness bar for a distributed `qwen4exp` run.
///
/// Its stage boundary is not the hidden state but the widened
/// hyper-connection residual (`hc * hidden_size` f32/token), sent as a 2-D
/// `[T, hc*n_embd]` tensor; its PLE layer hashes the preceding token n-gram,
/// so the chunk's token ids travel on the wire with the residual; and its
/// final norm is the `hc_head` mixer on the coordinator, not `output_norm`.
/// This test drives all three: a two-shard `local_load` cluster over the
/// committed synthetic fixture (GDN + QSA + PLE + MoE, layer 3 the QSA
/// compressed-attention layer at compress ratio 2) must match the same model
/// loaded whole at every position,
/// token by token and then as one batched prefill.
///
/// Logit equality: distributed and single-node run the *same* f32 ops in the
/// *same* order -- the pipeline only moves the residual between nodes -- so
/// the expected result is byte-exact. `assert_last_row_matches_exactly`
/// requires `worst == 0.0` and prints the measured worst delta, so a future
/// accumulation-order change is visible rather than hidden under a loose
/// tolerance.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_two_shard_local_pipeline_matches_single_node_on_qwen4exp() {
    use llama_rs::distributed::{ClusterConfig, Coordinator, ShardSpec};
    use llama_rs::model::{Model, ModelLoader};

    let (_dir, path) = common::write_tiny_qwen4exp_gguf();
    let ports = [find_free_port(), find_free_port()];
    let _a = start_shard("q4-a", ports[0]).await;
    let _b = start_shard("q4-b", ports[1]).await;
    for port in ports {
        wait_for_shard(&format!("127.0.0.1:{port}"), Duration::from_secs(5)).await;
    }

    let cluster = ClusterConfig {
        model_path: path.to_string_lossy().into_owned(),
        shards: ports
            .iter()
            .enumerate()
            .map(|(i, p)| ShardSpec {
                name: format!("q4-{i}"),
                address: format!("127.0.0.1:{p}"),
                layer_start: None,
                layer_end: None,
            })
            .collect(),
        use_gpu: false,
        max_seq_len: 64,
        local_load: true,
        streaming: false,
        streaming_budget_bytes: 0,
        ..Default::default()
    };
    let distributed = Coordinator::new(cluster)
        .setup_local()
        .await
        .expect("two shards must set up from a local qwen4exp checkpoint");

    let single =
        llama_rs::model::qwen4exp::build_qwen4exp_model(&ModelLoader::load(&path).unwrap())
            .expect("single-node qwen4exp build");
    let backend: std::sync::Arc<dyn llama_rs::Backend> =
        std::sync::Arc::from(llama_rs::backend::default_backend());
    let vocab = single.config().vocab_size;

    // Token-by-token decode: exercises the single-row wire path, the widened
    // residual round trip, and the per-sequence GDN/QSA/PLE state advancing
    // in lockstep across the two shards.
    let tokens: [u32; 4] = [1, 7, 3, 12];
    let mut ctx_d = distributed.create_context(backend.clone());
    let mut ctx_s = single.create_context(backend.clone());
    for (pos, tok) in tokens.iter().enumerate() {
        let d = distributed
            .forward(&[*tok], &mut ctx_d)
            .expect("distributed qwen4exp forward");
        let s = single
            .forward(&[*tok], &mut ctx_s)
            .expect("single-node qwen4exp forward");
        assert_last_row_matches_exactly(
            d.as_f32().unwrap(),
            s.as_f32().unwrap(),
            vocab,
            &format!("qwen4exp position {pos}"),
        );
    }

    // One batched prefill: T rows and T token ids cross the stage boundary
    // together, and the shard must run each row at its own position so
    // causality holds -- and must append all T ids to its PLE history.
    let mut ctx_d2 = distributed.create_context(backend.clone());
    let mut ctx_s2 = single.create_context(backend.clone());
    let prompt = [1u32, 2, 3, 5, 8];
    let d = distributed
        .forward(&prompt, &mut ctx_d2)
        .expect("distributed qwen4exp prefill");
    let s = single
        .forward(&prompt, &mut ctx_s2)
        .expect("single-node qwen4exp prefill");
    assert_last_row_matches_exactly(
        d.as_f32().unwrap(),
        s.as_f32().unwrap(),
        vocab,
        "qwen4exp chunked prefill (5 rows)",
    );

    // `hidden_states` must obey the trait contract (LAST token only,
    // `[n_embd]`) and match single-node in shape and value -- the distributed
    // arm used to return the whole `[n_embd, T]` stack.
    let mut hs_d = distributed.create_context(backend.clone());
    let mut hs_s = single.create_context(backend.clone());
    let hd = distributed
        .hidden_states(&prompt, &mut hs_d)
        .expect("distributed qwen4exp hidden_states");
    let hs = single
        .hidden_states(&prompt, &mut hs_s)
        .expect("single-node qwen4exp hidden_states");
    assert_eq!(
        hd.shape(),
        hs.shape(),
        "distributed and single-node qwen4exp hidden_states must have the same shape"
    );
    assert_eq!(
        hd.shape().len(),
        1,
        "the trait contract is the last token's [n_embd] vector"
    );
    assert_last_row_matches_exactly(
        hd.as_f32().unwrap(),
        hs.as_f32().unwrap(),
        hd.shape()[0],
        "qwen4exp hidden_states",
    );

    // A fresh context must start a new sequence on the shards too; the PLE
    // history and recurrent state must reset, or the second sequence hashes
    // the first one's tokens.
    let mut fresh_d = distributed.create_context(backend.clone());
    let mut fresh_s = single.create_context(backend.clone());
    let d = distributed.forward(&[tokens[0]], &mut fresh_d).unwrap();
    let s = single.forward(&[tokens[0]], &mut fresh_s).unwrap();
    assert_last_row_matches_exactly(
        d.as_f32().unwrap(),
        s.as_f32().unwrap(),
        vocab,
        "qwen4exp fresh context after a previous sequence",
    );
}

/// The widened-residual chunked path, end to end.
///
/// The byte-exact test above runs an uncapped prefill, so it never chunks. A
/// cap of 2 splits the 5-row prompt 2+2+1 through the widened residual. The
/// comparison is NOT byte-exact here, and the reason is structural rather than
/// a bug: a sub-chunk of 2 rows runs a `qwen4exp_forward_range` (and its MoE)
/// over a different row count than the single 5-row pass, so the f32 reduction
/// order differs by a few ULP. The bar is therefore the same 1e-4 the other
/// architectures use for chunked equivalence -- and the shape must be right,
/// which is the Critical this covers.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_over_cap_qwen4exp_prefill_chunks_through_the_widened_residual() {
    use llama_rs::distributed::{ClusterConfig, Coordinator, ShardSpec};
    use llama_rs::model::{Model, ModelLoader};

    let (_dir, path) = common::write_tiny_qwen4exp_gguf();
    let ports = [find_free_port(), find_free_port()];
    let _a = start_shard("q4-chunk-a", ports[0]).await;
    let _b = start_shard("q4-chunk-b", ports[1]).await;
    for port in ports {
        wait_for_shard(&format!("127.0.0.1:{port}"), Duration::from_secs(5)).await;
    }
    let cluster = ClusterConfig {
        model_path: path.to_string_lossy().into_owned(),
        shards: ports
            .iter()
            .enumerate()
            .map(|(i, p)| ShardSpec {
                name: format!("q4-chunk-{i}"),
                address: format!("127.0.0.1:{p}"),
                layer_start: None,
                layer_end: None,
            })
            .collect(),
        use_gpu: false,
        max_seq_len: 64,
        local_load: true,
        streaming: false,
        streaming_budget_bytes: 0,
        ..Default::default()
    };
    let distributed = Coordinator::new(cluster)
        .setup_local()
        .await
        .expect("cluster setup")
        .with_max_rows_per_message(2);
    let single =
        llama_rs::model::qwen4exp::build_qwen4exp_model(&ModelLoader::load(&path).unwrap())
            .expect("single-node qwen4exp build");
    let backend: std::sync::Arc<dyn llama_rs::Backend> =
        std::sync::Arc::from(llama_rs::backend::default_backend());
    let vocab = single.config().vocab_size;

    let prompt = [1u32, 7, 3, 12, 5];
    let mut cd = distributed.create_context(backend.clone());
    let mut cs = single.create_context(backend.clone());
    let d = distributed
        .forward(&prompt, &mut cd)
        .expect("a widened over-cap prefill must chunk and reassemble, not shape-error");
    let s = single
        .forward(&prompt, &mut cs)
        .expect("single-node prefill");
    assert_last_row_matches(
        d.as_f32().unwrap(),
        s.as_f32().unwrap(),
        vocab,
        "over-cap chunked qwen4exp prefill (5 rows, 2-row cap)",
    );

    // The equality above cannot prove the 2+2+1 split happened: if
    // `with_max_rows_per_message(2)` were ignored, the single uncapped pass
    // would produce the same logits within tolerance and the test would still
    // pass. The pipeline's sub-chunk counter is what pins that the override
    // forced the split -- 5 rows at a cap of 2 is three dispatches through the
    // widened residual.
    assert_eq!(
        distributed.sub_chunk_count(),
        3,
        "a 5-row widened prefill under a 2-row cap must dispatch 2+2+1 sub-chunks"
    );
    // The shards must hold all five positions' state; decode one more.
    let d = distributed.forward(&[9], &mut cd).unwrap();
    let s = single.forward(&[9], &mut cs).unwrap();
    assert_last_row_matches(
        d.as_f32().unwrap(),
        s.as_f32().unwrap(),
        vocab,
        "decode after an over-cap chunked qwen4exp prefill",
    );
}

/// The streamed `LoadLayers` path cannot carry a `qwen4exp` range (no MoE
/// experts, no QK-norm on that wire): a shard configured for one must refuse
/// the stream by name rather than building a different model.
#[tokio::test]
async fn the_streamed_layer_path_refuses_qwen4exp_by_name() {
    let (_dir, path) = common::write_tiny_qwen4exp_gguf();
    let port = find_free_port();
    let _server = start_shard("q4-stream", port).await;
    let mut client = wait_for_shard(&format!("127.0.0.1:{port}"), Duration::from_secs(5)).await;
    configure_from_gguf(&mut client, &path, 0..1, None).await;

    let err = client
        .load_layers(futures::stream::iter(Vec::<LayerData>::new()))
        .await
        .expect_err("the streamed path must refuse qwen4exp");
    assert_eq!(err.code(), tonic::Code::InvalidArgument, "{err}");
    assert!(
        err.message().contains("local_load"),
        "the refusal must name the only supported mode: {}",
        err.message()
    );
}

/// `[fault_tolerance]` end to end: a shard that restarts mid-serve (its
/// layers lost with the old process) is noticed by the health monitor, set
/// up again by fault recovery -- configured and told to load its range from
/// its own disk again (`local_load`; a streamed cluster replays the same
/// layer stream setup sent) -- and swapped into the pipeline, so inference
/// matches single-node again without restarting the root.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_restarted_shard_is_recovered_and_serves_again() {
    use llama_rs::distributed::{ClusterConfig, Coordinator, FaultConfig, ShardSpec};
    use llama_rs::model::{Model, ModelLoader};

    let (_dir, path) = common::write_tiny_moe_gguf();
    let ports = [find_free_port(), find_free_port()];
    let _a = start_shard("heal-a", ports[0]).await;
    let b = start_shard("heal-b", ports[1]).await;
    for port in ports {
        wait_for_shard(&format!("127.0.0.1:{port}"), Duration::from_secs(5)).await;
    }
    let cluster = ClusterConfig {
        model_path: path.to_string_lossy().into_owned(),
        shards: ports
            .iter()
            .enumerate()
            .map(|(i, p)| ShardSpec {
                name: format!("heal-{i}"),
                address: format!("127.0.0.1:{p}"),
                layer_start: None,
                layer_end: None,
            })
            .collect(),
        use_gpu: false,
        max_seq_len: 64,
        local_load: true,
        fault_tolerance: Some(FaultConfig {
            health_interval_secs: 1,
            health_timeout_secs: 1,
            failure_threshold: 1,
            max_retries: 3,
            retry_delay_secs: 1,
            max_busy_secs: None,
        }),
        ..Default::default()
    };
    let distributed = Coordinator::new(cluster)
        .setup_local()
        .await
        .expect("cluster setup");
    let single = ModelLoader::load(&path).unwrap().build_model().unwrap();
    let backend = backend_for_probe();
    let vocab = single.config().vocab_size;
    let prompt = [1u32, 7, 3];
    let mut cs = single.create_context(backend.clone());
    let s = single.forward(&prompt, &mut cs).unwrap();

    // The second shard's process dies; a fresh one (no layers) takes its port.
    b.abort();
    let _ = b.await;
    let listener = loop {
        match tokio::net::TcpListener::bind(("127.0.0.1", ports[1])).await {
            Ok(l) => break l,
            Err(_) => tokio::time::sleep(Duration::from_millis(50)).await,
        }
    };
    tokio::spawn(llama_rs::distributed::ShardServer::new("heal-b2", false).serve_on(listener));

    // Recovered within the monitor's interval plus a reload: a fresh
    // sequence then runs through the reloaded stage and matches.
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    loop {
        let mut cd = distributed.create_context(backend.clone());
        match distributed.forward(&prompt, &mut cd) {
            Ok(d) => {
                assert_last_row_matches(
                    d.as_f32().unwrap(),
                    s.as_f32().unwrap(),
                    vocab,
                    "after the restarted shard was recovered",
                );
                break;
            }
            Err(e) => {
                assert!(
                    std::time::Instant::now() < deadline,
                    "the restarted shard was not recovered in time: {e}"
                );
                tokio::time::sleep(Duration::from_millis(250)).await;
            }
        }
    }
    let health = distributed.health_monitor().expect("monitored");
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while !health.all_healthy().await {
        assert!(
            std::time::Instant::now() < deadline,
            "monitor still reports a failure"
        );
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
}
