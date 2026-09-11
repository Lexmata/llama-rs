//! Remote expert dispatch for V41 expert-parallel inference (Plan 3).
//!
//! The spark1 coordinator runs its own expert range locally (the existing
//! store-backed path behind [`ExpertExecutor`]) and fans the remaining
//! ranges out to expert workers on spark2/spark3 over the `ExpertService`
//! gRPC service. [`ShardedExpertExecutor`] implements the frozen
//! [`ExpertExecutor`] trait by grouping the selected experts by owner,
//! running the local ones directly, RPCing the rest concurrently, and
//! combining in selection order.
//!
//! Worker failure, timeout, and version mismatch are LOUD: every error names
//! the worker and the layer, and dispatch never returns a partial result.

use std::ops::Range;
use std::time::Duration;

use tonic::transport::Channel;

use super::proto::expert_service_client::ExpertServiceClient;
use super::proto::{DispatchExpertsRequest, ExpertCapabilitiesRequest};
use super::tensor_transfer::{tensor_from_proto, tensor_to_proto};
use super::{
    ClusterConfig, DistributedError, DistributedResult, EXPERT_PROTOCOL_VERSION, MAX_MESSAGE_BYTES,
    multi_thread_runtime,
};
use crate::model::moe::ExpertExecutor;
use crate::model::{ModelError, ModelResult};
use crate::tensor::Tensor;

/// gRPC client for one expert worker's owned range, plus the handshake.
///
/// Built with [`RemoteExpert::connect`], which runs the `GetCapabilities`
/// handshake and refuses version or range mismatches BEFORE any dispatch,
/// so a stale worker can never serve silently wrong experts.
pub struct RemoteExpert {
    name: String,
    start: u32,
    end: u32,
    client: ExpertServiceClient<Channel>,
    timeout: Duration,
}

impl RemoteExpert {
    /// Dial `address` (`"host:port"`) and handshake. `connect_timeout`
    /// bounds the TCP/TLS dial; `request_timeout` bounds the handshake RPC
    /// and becomes this worker's per-dispatch bound.
    pub async fn connect(
        name: impl Into<String>,
        address: &str,
        connect_timeout: Duration,
        request_timeout: Duration,
    ) -> DistributedResult<Self> {
        let name = name.into();
        let endpoint = tonic::transport::Channel::from_shared(format!("http://{address}"))
            .map_err(|e| {
                DistributedError::Config(format!(
                    "expert worker '{name}': invalid address '{address}': {e}"
                ))
            })?
            .connect_timeout(connect_timeout);
        let channel = endpoint.connect().await.map_err(|e| {
            DistributedError::Shard(format!(
                "expert worker '{name}' at {address}: connect failed: {e}"
            ))
        })?;
        let mut client = ExpertServiceClient::new(channel)
            .max_decoding_message_size(MAX_MESSAGE_BYTES)
            .max_encoding_message_size(MAX_MESSAGE_BYTES);

        let mut caps_req = tonic::Request::new(ExpertCapabilitiesRequest {});
        caps_req.set_timeout(request_timeout);
        let caps = tokio::time::timeout(request_timeout, client.get_capabilities(caps_req))
            .await
            .map_err(|_| {
                DistributedError::Shard(format!(
                    "expert worker '{name}' at {address}: GetCapabilities handshake \
                     timed out after {request_timeout:?}"
                ))
            })?
            .map_err(|e| {
                DistributedError::Shard(format!(
                    "expert worker '{name}' at {address}: GetCapabilities handshake failed: {e}"
                ))
            })?
            .into_inner();

        if caps.expert_protocol_version != EXPERT_PROTOCOL_VERSION {
            return Err(DistributedError::Shard(format!(
                "expert worker '{name}' at {address}: protocol version mismatch \
                 (worker {}, coordinator {EXPERT_PROTOCOL_VERSION}); refusing before any dispatch",
                caps.expert_protocol_version
            )));
        }
        if caps.expert_end <= caps.expert_start {
            return Err(DistributedError::Shard(format!(
                "expert worker '{name}' at {address}: reported empty expert range \
                 {}..{}; refusing before any dispatch",
                caps.expert_start, caps.expert_end
            )));
        }
        tracing::info!(
            "expert worker '{name}' at {address}: handshake ok (range {}..{}, {} layers)",
            caps.expert_start,
            caps.expert_end,
            caps.num_layers
        );
        Ok(Self {
            name,
            start: caps.expert_start,
            end: caps.expert_end,
            client,
            timeout: request_timeout,
        })
    }
}

impl std::fmt::Debug for RemoteExpert {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RemoteExpert")
            .field("name", &self.name)
            .field("start", &self.start)
            .field("end", &self.end)
            .field("timeout", &self.timeout)
            .finish_non_exhaustive()
    }
}

impl RemoteExpert {
    /// Worker name from the cluster config (used in every error).
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Owned expert range, half-open, as reported by the handshake.
    pub fn range(&self) -> Range<u32> {
        self.start..self.end
    }

    /// Whether `expert_id` falls in this worker's owned range.
    pub fn owns(&self, expert_id: usize) -> bool {
        let id = expert_id as u32;
        id >= self.start && id < self.end
    }

    /// Per-dispatch timeout bound for this worker.
    pub fn timeout(&self) -> Duration {
        self.timeout
    }

    /// Run the worker's raw experts (no weights applied, no shared expert):
    /// one F32 `[hidden]` output per requested id, in request order. The
    /// caller weights and sums in selection order.
    async fn dispatch_raw(
        &self,
        layer_idx: u32,
        expert_ids: &[u32],
        hidden: &[f32],
    ) -> ModelResult<Vec<Vec<f32>>> {
        let fail = |msg: String| {
            ModelError::Distributed(format!(
                "expert worker '{}' (layer {layer_idx}): {msg}",
                self.name
            ))
        };
        let tensor = Tensor::from_f32(hidden, vec![hidden.len()])
            .map_err(|e| fail(format!("cannot encode hidden state: {e}")))?;
        let mut request = tonic::Request::new(DispatchExpertsRequest {
            layer_idx,
            expert_ids: expert_ids.to_vec(),
            hidden: Some(tensor_to_proto(&tensor)),
        });
        // Both bounds, like `PipelineExecutor`: the header is the server's
        // deadline, the tokio timeout is ours -- a worker wedged before it
        // reads the request never applies the header.
        request.set_timeout(self.timeout);
        let mut client = self.client.clone();
        let response = tokio::time::timeout(self.timeout, client.dispatch_experts(request))
            .await
            .map_err(|_| fail(format!("dispatch timed out after {:?}", self.timeout)))?
            .map_err(|e| fail(format!("dispatch failed: {e}")))?
            .into_inner();
        if response.outputs.len() != expert_ids.len() {
            return Err(fail(format!(
                "returned {} outputs for {} requested experts",
                response.outputs.len(),
                expert_ids.len()
            )));
        }
        let mut out = Vec::with_capacity(expert_ids.len());
        for (id, proto) in expert_ids.iter().zip(response.outputs.iter()) {
            let t = tensor_from_proto(proto)
                .map_err(|e| fail(format!("cannot decode output of expert {id}: {e}")))?;
            let v = t
                .as_f32()
                .map_err(|e| fail(format!("output of expert {id} is not F32: {e}")))?;
            if v.len() != hidden.len() {
                return Err(fail(format!(
                    "output of expert {id} has width {} but hidden has width {}",
                    v.len(),
                    hidden.len()
                )));
            }
            out.push(v.to_vec());
        }
        Ok(out)
    }
}

/// Coordinator-side [`ExpertExecutor`]: runs the local range directly and
/// fans the remote ranges out to [`RemoteExpert`] workers concurrently.
///
/// Combining walks the SELECTION order: the local leg returns its weighted
/// sum (plus the shared expert, per the trait contract) and each remote raw
/// output is weighted in at its selection position, so the result matches an
/// all-local run up to floating-point associativity.
///
/// `layer_idx` rides construction because the frozen trait signature has no
/// layer parameter while `DispatchExpertsRequest` needs one: one executor
/// per layer, like [`crate::model::deepseek_v41::LocalExpertExecutor`]'s
/// per-layer borrows.
pub struct ShardedExpertExecutor {
    local: Box<dyn ExpertExecutor + Send + Sync>,
    local_range: Range<usize>,
    remotes: Vec<RemoteExpert>,
    layer_idx: u32,
    timeout: Duration,
}

impl ShardedExpertExecutor {
    /// Build the sharded executor. `local` must cover `local_range` (it is
    /// still always called, even with no local experts selected, because it
    /// contributes the always-on shared expert). Owner ranges must be
    /// pairwise disjoint; violations fail here, loudly, before any forward.
    pub fn new(
        local: Box<dyn ExpertExecutor + Send + Sync>,
        local_range: Range<usize>,
        remotes: Vec<RemoteExpert>,
        layer_idx: u32,
        timeout: Duration,
    ) -> ModelResult<Self> {
        if local_range.is_empty() {
            return Err(ModelError::ConfigError(format!(
                "layer {layer_idx}: local expert range {}..{} is empty",
                local_range.start, local_range.end
            )));
        }
        let mut owned: Vec<(String, u64, u64)> = Vec::with_capacity(remotes.len() + 1);
        owned.push((
            "local".to_string(),
            local_range.start as u64,
            local_range.end as u64,
        ));
        for r in &remotes {
            owned.push((
                format!("worker '{}'", r.name),
                u64::from(r.start),
                u64::from(r.end),
            ));
        }
        owned.sort_by_key(|(_, s, _)| *s);
        for w in owned.windows(2) {
            if w[1].1 < w[0].2 {
                return Err(ModelError::ConfigError(format!(
                    "layer {layer_idx}: expert ranges overlap ({} {}..{} vs {} {}..{}); \
                     every expert must have exactly one owner",
                    w[0].0, w[0].1, w[0].2, w[1].0, w[1].1, w[1].2
                )));
            }
        }
        Ok(Self {
            local,
            local_range,
            remotes,
            layer_idx,
            timeout,
        })
    }

    /// Async core: group by owner, dispatch concurrently, combine in
    /// selection order. The sync trait method bridges into this.
    pub async fn run_experts_async(
        &self,
        x: &[f32],
        idx: &[usize],
        weights: &[f32],
    ) -> ModelResult<Vec<f32>> {
        if idx.len() != weights.len() {
            return Err(ModelError::ConfigError(format!(
                "run_experts: {} indices but {} weights",
                idx.len(),
                weights.len()
            )));
        }
        // Partition SELECTION POSITIONS (not ids) by owner, so the combine
        // below can walk the original order.
        let mut local_pos: Vec<usize> = Vec::new();
        let mut remote_pos: Vec<Vec<usize>> = self.remotes.iter().map(|_| Vec::new()).collect();
        for (pos, &id) in idx.iter().enumerate() {
            if self.local_range.contains(&id) {
                local_pos.push(pos);
            } else if let Some(ri) = self.remotes.iter().position(|r| r.owns(id)) {
                remote_pos[ri].push(pos);
            } else {
                let mut owners =
                    format!("local {}..{}", self.local_range.start, self.local_range.end);
                for r in &self.remotes {
                    owners.push_str(&format!(", worker '{}' {}..{}", r.name, r.start, r.end));
                }
                return Err(ModelError::Distributed(format!(
                    "layer {}: expert index {id} is owned by no worker ({owners}); \
                     refusing instead of running a partial MoE",
                    self.layer_idx
                )));
            }
        }

        // Local leg first (synchronous CPU work, includes the shared expert
        // even when no local routed expert was selected).
        let local_idx: Vec<usize> = local_pos.iter().map(|&p| idx[p]).collect();
        let local_weights: Vec<f32> = local_pos.iter().map(|&p| weights[p]).collect();
        let mut out = self.local.run_experts(x, &local_idx, &local_weights)?;

        // Remote legs concurrently -- `join_all` preserves owner order, and
        // every leg is bounded by `timeout`, so one wedged worker cannot
        // stall the dispatch past a single bound.
        let legs = self
            .remotes
            .iter()
            .zip(remote_pos.iter())
            .filter(|(_, positions)| !positions.is_empty())
            .map(|(remote, positions)| async move {
                let ids: Vec<u32> = positions.iter().map(|&p| idx[p] as u32).collect();
                let raw = tokio::time::timeout(
                    self.timeout,
                    remote.dispatch_raw(self.layer_idx, &ids, x),
                )
                .await
                .map_err(|_| {
                    ModelError::Distributed(format!(
                        "expert worker '{}' (layer {}): dispatch timed out after {:?}",
                        remote.name, self.layer_idx, self.timeout
                    ))
                })??;
                Ok::<_, ModelError>((positions, raw))
            });
        let results: Vec<ModelResult<_>> = futures::future::join_all(legs).await;
        let mut by_pos: std::collections::HashMap<usize, Vec<f32>> =
            std::collections::HashMap::new();
        for r in results {
            let (positions, raw) = r?;
            for (k, &p) in positions.iter().enumerate() {
                by_pos.insert(p, raw[k].clone());
            }
        }
        for (pos, &w) in weights.iter().enumerate() {
            if let Some(v) = by_pos.get(&pos) {
                for (o, e) in out.iter_mut().zip(v.iter()) {
                    *o += w * e;
                }
            }
        }
        Ok(out)
    }
}

impl std::fmt::Debug for ShardedExpertExecutor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ShardedExpertExecutor")
            .field("local_range", &self.local_range)
            .field("remotes", &self.remotes)
            .field("layer_idx", &self.layer_idx)
            .field("timeout", &self.timeout)
            .finish_non_exhaustive()
    }
}

impl ExpertExecutor for ShardedExpertExecutor {
    fn run_experts(&self, x: &[f32], idx: &[usize], weights: &[f32]) -> ModelResult<Vec<f32>> {
        // Sync -> async bridge, exactly like `DistributedModel`: the frozen
        // trait is sync, the transport is not.
        let handle = multi_thread_runtime().ok_or_else(|| {
            ModelError::ConfigError(
                "sharded expert dispatch requires a multi-thread tokio runtime".into(),
            )
        })?;
        tokio::task::block_in_place(|| handle.block_on(self.run_experts_async(x, idx, weights)))
    }
}

/// Per-dispatch timeout for expert RPCs: the configured request bound,
/// capped by the forward ceiling so a misconfigured 9-hour request timeout
/// cannot hide a wedged worker for 9 hours.
pub fn expert_dispatch_timeout(config: &ClusterConfig) -> Duration {
    config.request_timeout().min(config.max_forward_timeout())
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::net::SocketAddr;
    use std::sync::Arc;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use tonic::{Request, Response, Status};

    use super::super::proto::expert_service_server::{ExpertService, ExpertServiceServer};
    use super::super::proto::{
        DispatchExpertsRequest, DispatchExpertsResponse, ExpertCapabilitiesRequest,
        ExpertCapabilitiesResponse,
    };
    use super::super::tensor_transfer::{tensor_from_proto, tensor_to_proto};
    use super::super::{ClusterConfig, EXPERT_PROTOCOL_VERSION};
    use super::{RemoteExpert, ShardedExpertExecutor, expert_dispatch_timeout};
    use crate::model::ModelResult;
    use crate::model::moe::ExpertExecutor;
    use crate::tensor::Tensor;

    /// Fake expert function shared by every fake owner in these tests:
    /// expert `id` scales the hidden state by `id + 1`. Distinct per expert
    /// (so mis-grouping changes the result), and with the small-integer
    /// inputs below every product and partial sum is exactly representable,
    /// so sharded-vs-local equality can be asserted bit-for-bit.
    fn fake_expert_output(id: u32, x: &[f32]) -> Vec<f32> {
        x.iter().map(|v| v * (id as f32 + 1.0)).collect()
    }

    /// Scripted in-process `ExpertService`: behaves like a Task-3 worker over
    /// the fake expert function, so these tests exercise the real gRPC
    /// client path (handshake, dispatch, timeouts) over loopback.
    struct FakeExpertService {
        version: u32,
        start: u32,
        end: u32,
        delay: Duration,
        fail_dispatch: Option<String>,
        seen_ids: Arc<Mutex<Vec<u32>>>,
        dispatch_calls: Arc<AtomicUsize>,
    }

    #[tonic::async_trait]
    impl ExpertService for FakeExpertService {
        async fn dispatch_experts(
            &self,
            request: Request<DispatchExpertsRequest>,
        ) -> Result<Response<DispatchExpertsResponse>, Status> {
            if let Some(msg) = &self.fail_dispatch {
                return Err(Status::internal(msg.clone()));
            }
            if !self.delay.is_zero() {
                tokio::time::sleep(self.delay).await;
            }
            let req = request.into_inner();
            let hidden = req
                .hidden
                .ok_or_else(|| Status::invalid_argument("missing hidden"))?;
            let tensor =
                tensor_from_proto(&hidden).map_err(|e| Status::invalid_argument(e.to_string()))?;
            let x = tensor
                .as_f32()
                .map_err(|e| Status::invalid_argument(e.to_string()))?
                .to_vec();
            {
                let mut seen = self.seen_ids.lock().unwrap();
                seen.extend_from_slice(&req.expert_ids);
            }
            self.dispatch_calls.fetch_add(1, Ordering::SeqCst);
            let mut outputs = Vec::with_capacity(req.expert_ids.len());
            for id in &req.expert_ids {
                if *id < self.start || *id >= self.end {
                    return Err(Status::invalid_argument(format!(
                        "expert {id} outside owned range {}..{}",
                        self.start, self.end
                    )));
                }
                let t = Tensor::from_f32(&fake_expert_output(*id, &x), vec![x.len()])
                    .map_err(|e| Status::internal(e.to_string()))?;
                outputs.push(tensor_to_proto(&t));
            }
            Ok(Response::new(DispatchExpertsResponse { outputs }))
        }

        async fn get_capabilities(
            &self,
            _request: Request<ExpertCapabilitiesRequest>,
        ) -> Result<Response<ExpertCapabilitiesResponse>, Status> {
            Ok(Response::new(ExpertCapabilitiesResponse {
                expert_protocol_version: self.version,
                expert_start: self.start,
                expert_end: self.end,
                num_layers: 61,
            }))
        }
    }

    struct FakeWorker {
        addr: String,
        seen_ids: Arc<Mutex<Vec<u32>>>,
        dispatch_calls: Arc<AtomicUsize>,
    }

    /// Serve a fake worker on 127.0.0.1:`port`. Each test uses its own port
    /// so tests can run in parallel.
    async fn spawn_fake(
        version: u32,
        start: u32,
        end: u32,
        port: u16,
        delay: Duration,
        fail_dispatch: Option<String>,
    ) -> FakeWorker {
        let seen_ids = Arc::new(Mutex::new(Vec::new()));
        let dispatch_calls = Arc::new(AtomicUsize::new(0));
        let svc = FakeExpertService {
            version,
            start,
            end,
            delay,
            fail_dispatch,
            seen_ids: Arc::clone(&seen_ids),
            dispatch_calls: Arc::clone(&dispatch_calls),
        };
        let addr: SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();
        tokio::spawn(async move {
            tonic::transport::Server::builder()
                .add_service(ExpertServiceServer::new(svc))
                .serve(addr)
                .await
                .unwrap();
        });
        FakeWorker {
            addr: format!("127.0.0.1:{port}"),
            seen_ids,
            dispatch_calls,
        }
    }

    /// The server binds asynchronously inside `serve`, so the first connect
    /// can race it. Retry briefly; a worker that never comes up still fails
    /// loudly after the deadline.
    async fn connect_retry(
        name: &str,
        addr: &str,
        connect_timeout: Duration,
        request_timeout: Duration,
    ) -> RemoteExpert {
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        loop {
            match RemoteExpert::connect(name, addr, connect_timeout, request_timeout).await {
                Ok(remote) => return remote,
                Err(e) => {
                    if std::time::Instant::now() > deadline {
                        panic!("connect to fake worker '{name}' never succeeded: {e}");
                    }
                    tokio::time::sleep(Duration::from_millis(50)).await;
                }
            }
        }
    }

    /// Fake local owner over `start..end`, mirroring `LocalExpertExecutor`'s
    /// contract: routed weighted sum in selection order PLUS the always-on
    /// shared expert (here the identity add).
    struct FakeLocal {
        start: usize,
        end: usize,
    }

    impl ExpertExecutor for FakeLocal {
        fn run_experts(&self, x: &[f32], idx: &[usize], weights: &[f32]) -> ModelResult<Vec<f32>> {
            let mut out = vec![0.0f32; x.len()];
            for (&id, &w) in idx.iter().zip(weights.iter()) {
                assert!(
                    (self.start..self.end).contains(&id),
                    "fake local owns {}..{}, got expert {id}",
                    self.start,
                    self.end
                );
                for (o, v) in out.iter_mut().zip(fake_expert_output(id as u32, x)) {
                    *o += w * v;
                }
            }
            for (o, v) in out.iter_mut().zip(x.iter()) {
                *o += v;
            }
            Ok(out)
        }
    }

    /// All-local oracle: the same math with a single owner, i.e. what the
    /// sharded run must reproduce exactly.
    struct FakeAllLocal;

    impl ExpertExecutor for FakeAllLocal {
        fn run_experts(&self, x: &[f32], idx: &[usize], weights: &[f32]) -> ModelResult<Vec<f32>> {
            FakeLocal { start: 0, end: 6 }.run_experts(x, idx, weights)
        }
    }

    async fn two_worker_executor(
        port_a: u16,
        port_b: u16,
        timeout: Duration,
    ) -> (ShardedExpertExecutor, FakeWorker, FakeWorker) {
        let worker_a =
            spawn_fake(EXPERT_PROTOCOL_VERSION, 2, 4, port_a, Duration::ZERO, None).await;
        let worker_b =
            spawn_fake(EXPERT_PROTOCOL_VERSION, 4, 6, port_b, Duration::ZERO, None).await;
        let remote_a =
            connect_retry("worker-a", &worker_a.addr, Duration::from_secs(5), timeout).await;
        let remote_b =
            connect_retry("worker-b", &worker_b.addr, Duration::from_secs(5), timeout).await;
        let exec = ShardedExpertExecutor::new(
            Box::new(FakeLocal { start: 0, end: 2 }),
            0..2,
            vec![remote_a, remote_b],
            7,
            timeout,
        )
        .unwrap();
        (exec, worker_a, worker_b)
    }

    #[tokio::test]
    async fn groups_by_owner_and_combines_in_selection_order() {
        let (exec, worker_a, worker_b) =
            two_worker_executor(50121, 50122, Duration::from_secs(10)).await;
        let x = vec![1.0f32, 2.0, 4.0, 8.0];
        // Interleaved owners on purpose: local, remote-A, remote-B in
        // non-sorted order, so any grouping or ordering bug changes bytes.
        let idx = vec![5usize, 0, 3, 1, 4, 2];
        let weights = vec![1.0f32, 0.5, 1.0, 0.5, 1.0, 0.25];

        let got = exec.run_experts_async(&x, &idx, &weights).await.unwrap();
        let want = FakeAllLocal.run_experts(&x, &idx, &weights).unwrap();
        assert_eq!(
            got, want,
            "sharded output must equal the all-local run exactly"
        );

        // Each owner received exactly its owned subset, in selection order.
        assert_eq!(*worker_a.seen_ids.lock().unwrap(), vec![3u32, 2]);
        assert_eq!(*worker_b.seen_ids.lock().unwrap(), vec![5u32, 4]);
    }

    #[tokio::test]
    async fn owner_error_aborts_loud() {
        let worker_b = spawn_fake(
            EXPERT_PROTOCOL_VERSION,
            4,
            6,
            50123,
            Duration::ZERO,
            Some("boom-b".to_string()),
        )
        .await;
        let worker_a = spawn_fake(EXPERT_PROTOCOL_VERSION, 2, 4, 50124, Duration::ZERO, None).await;
        let remote_a = connect_retry(
            "worker-a",
            &worker_a.addr,
            Duration::from_secs(5),
            Duration::from_secs(10),
        )
        .await;
        let remote_b = connect_retry(
            "worker-b",
            &worker_b.addr,
            Duration::from_secs(5),
            Duration::from_secs(10),
        )
        .await;
        let exec = ShardedExpertExecutor::new(
            Box::new(FakeLocal { start: 0, end: 2 }),
            0..2,
            vec![remote_a, remote_b],
            7,
            Duration::from_secs(10),
        )
        .unwrap();

        let x = vec![1.0f32, 2.0];
        let err = exec
            .run_experts_async(&x, &[0usize, 4], &[1.0, 1.0])
            .await
            .expect_err("a failing owner must abort the dispatch");
        let msg = err.to_string();
        assert!(
            msg.contains("worker-b"),
            "error must name the failing worker, got: {msg}"
        );
        assert!(msg.contains("7"), "error must name the layer, got: {msg}");
        let _ = worker_b;
    }

    #[tokio::test]
    async fn version_mismatch_refused() {
        let worker = spawn_fake(
            EXPERT_PROTOCOL_VERSION + 99,
            2,
            4,
            50125,
            Duration::ZERO,
            None,
        )
        .await;
        // Retry loop would mask the refusal, so retry ONLY transport-level
        // "not listening yet" errors and stop at the handshake verdict.
        // The server binds asynchronously inside `serve`, so the first dial
        // can race it.
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        let msg = loop {
            match RemoteExpert::connect(
                "worker-stale",
                &worker.addr,
                Duration::from_secs(5),
                Duration::from_secs(10),
            )
            .await
            {
                Ok(_) => panic!("wrong protocol version must be refused at handshake"),
                Err(e) => {
                    let msg = e.to_string();
                    if msg.contains("version") {
                        break msg;
                    }
                    if std::time::Instant::now() > deadline {
                        panic!("fake worker never came up: {msg}");
                    }
                    tokio::time::sleep(Duration::from_millis(50)).await;
                }
            }
        };
        assert!(
            msg.contains("version"),
            "refusal must say version, got: {msg}"
        );
        assert!(
            msg.contains("worker-stale"),
            "refusal must name the worker, got: {msg}"
        );
        assert_eq!(
            worker.dispatch_calls.load(Ordering::SeqCst),
            0,
            "no dispatch may happen after a refused handshake"
        );
    }

    #[tokio::test]
    async fn remote_timeout_aborts_loud() {
        let worker = spawn_fake(
            EXPERT_PROTOCOL_VERSION,
            2,
            4,
            50126,
            Duration::from_secs(5),
            None,
        )
        .await;
        let remote = connect_retry(
            "worker-slow",
            &worker.addr,
            Duration::from_secs(5),
            Duration::from_secs(10),
        )
        .await;
        let exec = ShardedExpertExecutor::new(
            Box::new(FakeLocal { start: 0, end: 2 }),
            0..2,
            vec![remote],
            7,
            Duration::from_millis(100),
        )
        .unwrap();
        let x = vec![1.0f32, 2.0];
        let err = exec
            .run_experts_async(&x, &[2usize], &[1.0])
            .await
            .expect_err("a wedged owner must hit the per-owner timeout");
        let msg = err.to_string();
        assert!(
            msg.contains("worker-slow"),
            "timeout must name the worker, got: {msg}"
        );
        assert!(msg.contains("7"), "timeout must name the layer, got: {msg}");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn sync_bridge_runs_dispatch() {
        let (exec, _, _) = two_worker_executor(50127, 50128, Duration::from_secs(10)).await;
        let x = vec![1.0f32, 2.0, 4.0, 8.0];
        let idx = vec![5usize, 0, 3, 1, 4, 2];
        let weights = vec![1.0f32, 0.5, 1.0, 0.5, 1.0, 0.25];
        // The sync trait method bridges into async exactly like
        // `DistributedModel` does; it must agree with the all-local oracle.
        let got = exec.run_experts(&x, &idx, &weights).unwrap();
        let want = FakeAllLocal.run_experts(&x, &idx, &weights).unwrap();
        assert_eq!(got, want);
    }

    #[test]
    fn overlapping_ranges_rejected_at_construction() {
        // Construction needs connected remotes; overlap is between two
        // remotes, so build them against real loopback workers first.
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let worker_a =
                spawn_fake(EXPERT_PROTOCOL_VERSION, 2, 5, 50129, Duration::ZERO, None).await;
            let worker_b =
                spawn_fake(EXPERT_PROTOCOL_VERSION, 4, 6, 50130, Duration::ZERO, None).await;
            let remote_a = connect_retry(
                "worker-a",
                &worker_a.addr,
                Duration::from_secs(5),
                Duration::from_secs(10),
            )
            .await;
            let remote_b = connect_retry(
                "worker-b",
                &worker_b.addr,
                Duration::from_secs(5),
                Duration::from_secs(10),
            )
            .await;
            let err = ShardedExpertExecutor::new(
                Box::new(FakeLocal { start: 0, end: 2 }),
                0..2,
                vec![remote_a, remote_b],
                7,
                Duration::from_secs(10),
            )
            .expect_err("overlapping owner ranges must be rejected");
            assert!(err.to_string().contains("overlap"), "{err}");
        });
    }

    #[test]
    fn dispatch_timeout_is_capped_by_max_forward_timeout() {
        let config = ClusterConfig {
            request_timeout_secs: 30,
            max_forward_timeout_secs: 7200,
            ..ClusterConfig::default()
        };
        assert_eq!(expert_dispatch_timeout(&config), Duration::from_secs(30));
        let config = ClusterConfig {
            request_timeout_secs: 9000,
            ..config
        };
        assert_eq!(
            expert_dispatch_timeout(&config),
            Duration::from_secs(7200),
            "the dispatch bound must never exceed the forward ceiling"
        );
    }

    #[test]
    fn unowned_expert_is_a_loud_error() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            // Local owns 0..2, remote owns 2..4: expert 5 belongs to nobody.
            let worker =
                spawn_fake(EXPERT_PROTOCOL_VERSION, 2, 4, 50131, Duration::ZERO, None).await;
            let remote = connect_retry(
                "worker-a",
                &worker.addr,
                Duration::from_secs(5),
                Duration::from_secs(10),
            )
            .await;
            let exec = ShardedExpertExecutor::new(
                Box::new(FakeLocal { start: 0, end: 2 }),
                0..2,
                vec![remote],
                7,
                Duration::from_secs(10),
            )
            .unwrap();
            let err = exec
                .run_experts_async(&[1.0f32], &[5usize], &[1.0])
                .await
                .expect_err("an expert owned by nobody must fail loudly");
            assert!(err.to_string().contains('5'), "{err}");
        });
    }

    /// Sanity on the test oracle itself: the fake expert math is a pure
    /// function of (id, x), so two all-local runs agree. If this fails, the
    /// equality assertions above prove nothing.
    #[test]
    fn oracle_is_deterministic() {
        let x = vec![1.0f32, 2.0, 4.0, 8.0];
        let idx = vec![5usize, 0, 3, 1, 4, 2];
        let weights = vec![1.0f32, 0.5, 1.0, 0.5, 1.0, 0.25];
        let a = FakeAllLocal.run_experts(&x, &idx, &weights).unwrap();
        let b = FakeAllLocal.run_experts(&x, &idx, &weights).unwrap();
        assert_eq!(a, b);
        // Spot-check one lane by hand: out[0] = shared(1.0) + sum w*(id+1)*1.0
        // = 1 + (1*6 + 0.5*1 + 1*4 + 0.5*2 + 1*5 + 0.25*3) = 1 + 17.25.
        let mut by_id = HashMap::new();
        for (id, w) in [
            (5u32, 1.0f32),
            (0, 0.5),
            (3, 1.0),
            (1, 0.5),
            (4, 1.0),
            (2, 0.25),
        ] {
            *by_id.entry(id).or_insert(0.0) += w * (id as f32 + 1.0);
        }
        let expect_lane0 = 1.0 + by_id.values().sum::<f32>();
        assert_eq!(a[0], expect_lane0);
    }
}
