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
use crate::model::deepseek_v41::LocalExpertExecutor;
use crate::model::moe::ExpertExecutor;
use crate::model::{ModelError, ModelResult};
use crate::tensor::Tensor;

/// gRPC client for one expert worker's owned range, plus the handshake.
///
/// Built with [`RemoteExpert::connect`], which runs the `GetCapabilities`
/// handshake and refuses version or range mismatches BEFORE any dispatch,
/// so a stale worker can never serve silently wrong experts.
///
/// `Clone` is load-bearing, not convenience: the coordinator builds one
/// [`ShardedExpertExecutor`] per layer per forward (the executor owns its
/// remotes while borrowing the model's local experts), so the model's
/// stored remotes are cloned into each executor — a tonic client clone is
/// a cheap handle bump, and the per-call cost vanishes next to expert
/// matmuls.
#[derive(Clone)]
pub struct RemoteExpert {
    name: String,
    start: u32,
    end: u32,
    num_layers: u32,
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
            num_layers: caps.num_layers,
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

    /// Layer count the worker reported at handshake. The engine checks it
    /// against the coordinator's model at load: a worker holding a
    /// different checkpoint with a coincidentally matching expert range
    /// would otherwise serve silently wrong experts.
    pub fn num_layers(&self) -> u32 {
        self.num_layers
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
        // Single-bound design: the header is the server's deadline AND our
        // per-call bound (tonic surfaces an expired header as an error on
        // this await). The fan-out in `run_experts_async` adds the one outer
        // `tokio::timeout` that bounds a whole wedged leg; no second
        // `tokio::timeout` here, so a slow-but-live worker gets exactly one
        // deadline, not two nested ones racing each other. (A worker wedged
        // before it reads the request never applies the header — that leg
        // is caught by the outer fan-out bound instead.)
        request.set_timeout(self.timeout);
        let mut client = self.client.clone();
        let response = client
            .dispatch_experts(request)
            .await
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
/// Combining gathers UNWEIGHTED per-position terms — local ones via
/// [`LocalExpertExecutor::run_routed_raw`], remote ones via
/// `DispatchExpertsResponse.outputs` (already per-expert in request order)
/// — then accumulates from zero strictly in SELECTION order with the shared
/// expert ([`LocalExpertExecutor::run_shared`], always on the coordinator by
/// star design) added last. This is exactly the local path's association
/// order (routed in selection order, then shared), hence bit-identical to
/// an all-local run — not merely equal up to floating-point associativity.
///
/// `layer_idx` rides construction because the frozen trait signature has no
/// layer parameter while `DispatchExpertsRequest` needs one: one executor
/// per layer, like [`LocalExpertExecutor`]'s per-layer borrows.
pub struct ShardedExpertExecutor<'a> {
    local: LocalExpertExecutor<'a>,
    local_range: Range<usize>,
    remotes: Vec<RemoteExpert>,
    layer_idx: u32,
    timeout: Duration,
}

impl<'a> ShardedExpertExecutor<'a> {
    /// Build the sharded executor. `local` must be globally indexed by the
    /// selection ids (like every [`LocalExpertExecutor`]: `experts[id]`
    /// serves global expert `id`) and cover `local_range`; it always runs,
    /// even with no local experts selected, because it contributes the
    /// always-on shared expert. Owner ranges must be pairwise disjoint;
    /// violations fail here, loudly, before any forward.
    pub fn new(
        local: LocalExpertExecutor<'a>,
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
        if local_range.end > local.experts.len() {
            return Err(ModelError::ConfigError(format!(
                "layer {layer_idx}: local expert range {}..{} is not covered by {} local experts \
                 (LocalExpertExecutor is globally indexed: experts[id] must serve expert id)",
                local_range.start,
                local_range.end,
                local.experts.len()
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

        // Local raws first (synchronous CPU work, unweighted, in the local
        // request order). The shared expert is NOT included here: it runs
        // separately below so the final association order matches the local
        // path exactly.
        let local_ids: Vec<usize> = local_pos.iter().map(|&p| idx[p]).collect();
        let local_raw = self.local.run_routed_raw(x, &local_ids)?;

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
        // Gather every unweighted term by SELECTION POSITION: local raws
        // and remote raws alike. Ranges are disjoint by construction, so
        // each position lands exactly once.
        let mut raw_by_pos: Vec<Option<Vec<f32>>> = (0..idx.len()).map(|_| None).collect();
        for (&p, raw) in local_pos.iter().zip(local_raw) {
            raw_by_pos[p] = Some(raw);
        }
        for r in results {
            let (positions, raw) = r?;
            // `dispatch_raw` returns exactly one term per requested id, and
            // `ids` was built 1:1 from `positions`, so the zip is exact.
            debug_assert_eq!(positions.len(), raw.len());
            // Zero-copy gather: `raw` is owned by this leg, so each term
            // moves straight into its selection slot — no per-token clone.
            for (&p, term) in positions.iter().zip(raw) {
                raw_by_pos[p] = Some(term);
            }
        }
        // Accumulate from zero strictly in selection order, then the shared
        // add last — exactly `LocalExpertExecutor::run_experts`' order.
        let mut out = vec![0.0f32; x.len()];
        for (pos, &w) in weights.iter().enumerate() {
            let raw = raw_by_pos[pos].as_ref().ok_or_else(|| {
                ModelError::Distributed(format!(
                    "layer {}: internal error: no expert term for selection position {pos}",
                    self.layer_idx
                ))
            })?;
            for (o, e) in out.iter_mut().zip(raw.iter()) {
                *o += w * e;
            }
        }
        let shared = self.local.run_shared(x)?;
        for (o, e) in out.iter_mut().zip(shared.iter()) {
            *o += e;
        }
        Ok(out)
    }
}

impl std::fmt::Debug for ShardedExpertExecutor<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ShardedExpertExecutor")
            .field("local_range", &self.local_range)
            .field("remotes", &self.remotes)
            .field("layer_idx", &self.layer_idx)
            .field("timeout", &self.timeout)
            .finish_non_exhaustive()
    }
}

impl ExpertExecutor for ShardedExpertExecutor<'_> {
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
/// cannot hide a wedged worker for 9 hours. A zero
/// `max_forward_timeout_secs` means uncapped (the same `0 = no bound`
/// convention as `load_timeout_secs`), so the request bound applies as-is.
pub fn expert_dispatch_timeout(config: &ClusterConfig) -> Duration {
    let max = config.max_forward_timeout();
    if max.is_zero() {
        return config.request_timeout();
    }
    config.request_timeout().min(max)
}

/// Connect every `[[expert_workers]]` range in cluster order, verifying
/// each handshake report against its spec.
///
/// The spec range is intent, the handshake report is ground truth: a worker
/// started with the wrong `--experts` (swapped spark2/spark3 processes, a
/// stale restart) reports a different range than the partition the
/// coordinator validated, and is refused here — before any dispatch —
/// naming the worker and both ranges. `start..end` mismatches fail even
/// when the partition would still route, because the validated coverage no
/// longer describes the cluster.
pub async fn connect_expert_workers(
    config: &ClusterConfig,
) -> DistributedResult<Vec<RemoteExpert>> {
    if config.expert_workers.is_empty() {
        return Err(DistributedError::Config(
            "no expert workers configured; expert-parallel dispatch needs \
             at least one [[expert_workers]]"
                .into(),
        ));
    }
    // The capped dispatch bound doubles as the handshake bound: a worker
    // that cannot answer `GetCapabilities` inside it will not answer
    // dispatches inside it either.
    let timeout = expert_dispatch_timeout(config);
    let mut remotes = Vec::with_capacity(config.expert_workers.len());
    for spec in &config.expert_workers {
        let remote =
            RemoteExpert::connect(&spec.name, &spec.address, config.connect_timeout(), timeout)
                .await?;
        if remote.range() != spec.expert_range() {
            return Err(DistributedError::Shard(format!(
                "expert worker '{}': cluster config promises range {}..{} but \
                 the worker reports {}..{}; refusing before any dispatch \
                 (check --experts on the worker)",
                spec.name, spec.expert_start, spec.expert_end, remote.start, remote.end
            )));
        }
        remotes.push(remote);
    }
    Ok(remotes)
}

#[cfg(test)]
mod tests {
    use std::ops::Range;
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
    use crate::backend::cpu::CpuBackend;
    use crate::model::deepseek_v41::{LocalExpertExecutor, V41_SWIGLU_LIMIT};
    use crate::model::moe::{ExpertExecutor, MoeExpert};
    use crate::tensor::Tensor;

    /// Test geometry: 6 routed experts + 1 shared, hidden = inter = 4.
    const TEST_HIDDEN: usize = 4;
    const TEST_INTER: usize = 4;
    const TEST_N_EXPERTS: usize = 6;

    /// Hostile palette: non-representable magnitudes so every SiLU product
    /// and partial sum rounds — the old per-group combine differed from the
    /// oracle by ulps on exactly these values.
    const HOSTILE: [f32; 8] = [0.1, -0.3, 0.7, 1e-3, 3.7, -1.3, 0.9, -0.05];

    /// One tiny F32 expert with deterministic hostile weights: flat
    /// row-major fill of the palette rotated by `seed`, so every expert id
    /// (and the shared expert, `seed = 99`) computes genuinely different
    /// rounding-sensitive math. Mis-grouping or mis-ordering changes bytes.
    fn make_expert(seed: usize) -> MoeExpert {
        let fill = |len: usize, rot: usize| {
            (0..len)
                .map(|i| HOSTILE[(i + rot) % HOSTILE.len()])
                .collect::<Vec<f32>>()
        };
        MoeExpert {
            gate_proj: Tensor::from_f32(
                &fill(TEST_HIDDEN * TEST_INTER, seed),
                vec![TEST_HIDDEN, TEST_INTER],
            )
            .unwrap(),
            up_proj: Tensor::from_f32(
                &fill(TEST_HIDDEN * TEST_INTER, seed + 3),
                vec![TEST_HIDDEN, TEST_INTER],
            )
            .unwrap(),
            down_proj: Tensor::from_f32(
                &fill(TEST_INTER * TEST_HIDDEN, seed + 5),
                vec![TEST_INTER, TEST_HIDDEN],
            )
            .unwrap(),
            use_gelu: false,
            swiglu_limit: V41_SWIGLU_LIMIT,
        }
    }

    /// Owned test world: globally-indexed routed experts + shared + backend.
    /// The sharded local leg borrows the same experts the loopback workers
    /// cloned from `make_expert`, so local raws and remote raws agree byte
    /// for byte and only the COMBINE order can break equality.
    struct TestWorld {
        backend: CpuBackend,
        experts: Vec<MoeExpert>,
        shared: MoeExpert,
    }

    impl TestWorld {
        fn build() -> Self {
            Self {
                backend: CpuBackend::new(),
                experts: (0..TEST_N_EXPERTS).map(make_expert).collect(),
                shared: make_expert(99),
            }
        }

        fn local(&self) -> LocalExpertExecutor<'_> {
            LocalExpertExecutor {
                experts: &self.experts,
                shared: &self.shared,
                backend: &self.backend,
            }
        }
    }

    /// Scripted in-process `ExpertService`: runs the REAL `MoeExpert`
    /// forward for each requested id (task-title's "loopback-tested"), so
    /// these tests exercise the real gRPC client path (handshake, dispatch,
    /// timeouts) over loopback with production-shaped expert math.
    struct FakeExpertService {
        version: u32,
        start: u32,
        end: u32,
        delay: Duration,
        fail_dispatch: Option<String>,
        experts: Vec<MoeExpert>,
        backend: CpuBackend,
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
            let x_t =
                Tensor::from_f32(&x, vec![x.len()]).map_err(|e| Status::internal(e.to_string()))?;
            let mut outputs = Vec::with_capacity(req.expert_ids.len());
            for id in &req.expert_ids {
                if *id < self.start || *id >= self.end {
                    return Err(Status::invalid_argument(format!(
                        "expert {id} outside owned range {}..{}",
                        self.start, self.end
                    )));
                }
                let expert = &self.experts[(*id - self.start) as usize];
                let y = expert
                    .forward(&x_t, &self.backend)
                    .map_err(|e| Status::internal(e.to_string()))?;
                outputs.push(tensor_to_proto(&y));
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

    /// Serve a fake worker on an OS-assigned loopback port. Each worker
    /// binds its own ephemeral port (`127.0.0.1:0`) before serving, so tests
    /// stay isolated under full-suite parallelism: fixed ports collide when
    /// the suite runs tests concurrently (each passes solo), while an
    /// already-bound listener can never lose its port to another test.
    /// This mirrors the bind-first `serve_on` pattern `ShardServer` and
    /// `ExpertShardServer` use in production.
    async fn spawn_fake(
        version: u32,
        start: u32,
        end: u32,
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
            experts: (start..end).map(|id| make_expert(id as usize)).collect(),
            backend: CpuBackend::new(),
            seen_ids: Arc::clone(&seen_ids),
            dispatch_calls: Arc::clone(&dispatch_calls),
        };
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("loopback bind for a fake worker must succeed");
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            tonic::transport::Server::builder()
                .add_service(ExpertServiceServer::new(svc))
                .serve_with_incoming(tonic::transport::server::TcpIncoming::from(listener))
                .await
                .unwrap();
        });
        FakeWorker {
            addr: addr.to_string(),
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

    /// Local owner over `start..end` of the world's globally-indexed
    /// experts — the same [`LocalExpertExecutor`] production wires in, so
    /// the oracle below is the real Plan-2 path, not a reimplementation.
    fn local_range() -> Range<usize> {
        0..2
    }

    /// All-local oracle: the stock fused executor over every expert, i.e.
    /// what the sharded run must reproduce bit-for-bit.
    fn oracle(world: &TestWorld) -> LocalExpertExecutor<'_> {
        world.local()
    }

    async fn two_worker_executor<'w>(
        world: &'w TestWorld,
        timeout: Duration,
    ) -> (ShardedExpertExecutor<'w>, FakeWorker, FakeWorker) {
        let worker_a = spawn_fake(EXPERT_PROTOCOL_VERSION, 2, 4, Duration::ZERO, None).await;
        let worker_b = spawn_fake(EXPERT_PROTOCOL_VERSION, 4, 6, Duration::ZERO, None).await;
        let remote_a =
            connect_retry("worker-a", &worker_a.addr, Duration::from_secs(5), timeout).await;
        let remote_b =
            connect_retry("worker-b", &worker_b.addr, Duration::from_secs(5), timeout).await;
        let exec = ShardedExpertExecutor::new(
            world.local(),
            local_range(),
            vec![remote_a, remote_b],
            7,
            timeout,
        )
        .unwrap();
        (exec, worker_a, worker_b)
    }

    #[tokio::test]
    async fn groups_by_owner_and_combines_in_selection_order() {
        let world = TestWorld::build();
        let (exec, worker_a, worker_b) = two_worker_executor(&world, Duration::from_secs(10)).await;
        let x = vec![0.1f32, 0.3, 1e-3, 3.7];
        // Interleaved owners on purpose: local, remote-A, remote-B in
        // non-sorted order, so any grouping or ordering bug changes bytes.
        let idx = vec![5usize, 0, 3, 1, 4, 2];
        let weights = vec![0.3f32, 0.1, 1e-3, 0.2, 0.3, 0.1];

        let got = exec.run_experts_async(&x, &idx, &weights).await.unwrap();
        let want = oracle(&world).run_experts(&x, &idx, &weights).unwrap();
        assert_eq!(
            got, want,
            "sharded output must equal the all-local run exactly"
        );

        // Each owner received exactly its owned subset, in selection order.
        assert_eq!(*worker_a.seen_ids.lock().unwrap(), vec![3u32, 2]);
        assert_eq!(*worker_b.seen_ids.lock().unwrap(), vec![5u32, 4]);
    }

    /// Keystone invariant (review fix round): a mixed local + remote
    /// selection over hostile non-representable floats is BIT-IDENTICAL to
    /// the all-local run. The old per-group combine failed this with 1-ulp
    /// diffs; the selection-order combine must pass with `assert_eq!`, not
    /// tolerance.
    #[tokio::test]
    async fn mixed_selection_hostile_floats_is_bit_identical() {
        let world = TestWorld::build();
        let (exec, _, _) = two_worker_executor(&world, Duration::from_secs(10)).await;
        // idx [5,0,3]: remote-B, local, remote-A — every leg contributes.
        let x = vec![0.1f32, 0.3, 1e-3, 3.7];
        let idx = vec![5usize, 0, 3];
        let weights = vec![0.3f32, 0.1, 0.2];
        let got = exec.run_experts_async(&x, &idx, &weights).await.unwrap();
        let want = oracle(&world).run_experts(&x, &idx, &weights).unwrap();
        assert_eq!(
            got, want,
            "mixed local/remote selection must be bit-identical to all-local"
        );
    }

    #[tokio::test]
    async fn owner_error_aborts_loud() {
        let world = TestWorld::build();
        let worker_b = spawn_fake(
            EXPERT_PROTOCOL_VERSION,
            4,
            6,
            Duration::ZERO,
            Some("boom-b".to_string()),
        )
        .await;
        let worker_a = spawn_fake(EXPERT_PROTOCOL_VERSION, 2, 4, Duration::ZERO, None).await;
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
            world.local(),
            local_range(),
            vec![remote_a, remote_b],
            7,
            Duration::from_secs(10),
        )
        .unwrap();

        let x = vec![0.1f32, 0.3, 1e-3, 3.7];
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
        let worker = spawn_fake(EXPERT_PROTOCOL_VERSION + 99, 2, 4, Duration::ZERO, None).await;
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
        let world = TestWorld::build();
        let worker = spawn_fake(EXPERT_PROTOCOL_VERSION, 2, 4, Duration::from_secs(5), None).await;
        let remote = connect_retry(
            "worker-slow",
            &worker.addr,
            Duration::from_secs(5),
            Duration::from_secs(10),
        )
        .await;
        let exec = ShardedExpertExecutor::new(
            world.local(),
            local_range(),
            vec![remote],
            7,
            Duration::from_millis(100),
        )
        .unwrap();
        let x = vec![0.1f32, 0.3, 1e-3, 3.7];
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
        let world = TestWorld::build();
        let (exec, _, _) = two_worker_executor(&world, Duration::from_secs(10)).await;
        let x = vec![0.1f32, 0.3, 1e-3, 3.7];
        let idx = vec![5usize, 0, 3, 1, 4, 2];
        let weights = vec![0.3f32, 0.1, 1e-3, 0.2, 0.3, 0.1];
        // The sync trait method bridges into async exactly like
        // `DistributedModel` does; it must agree with the all-local oracle.
        let got = exec.run_experts(&x, &idx, &weights).unwrap();
        let want = oracle(&world).run_experts(&x, &idx, &weights).unwrap();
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
            let world = TestWorld::build();
            let worker_a = spawn_fake(EXPERT_PROTOCOL_VERSION, 2, 5, Duration::ZERO, None).await;
            let worker_b = spawn_fake(EXPERT_PROTOCOL_VERSION, 4, 6, Duration::ZERO, None).await;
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
                world.local(),
                local_range(),
                vec![remote_a, remote_b],
                7,
                Duration::from_secs(10),
            )
            .expect_err("overlapping owner ranges must be rejected");
            assert!(err.to_string().contains("overlap"), "{err}");
        });
    }

    #[test]
    fn local_range_beyond_local_experts_rejected_at_construction() {
        // The local executor is globally indexed, so a range it cannot
        // serve must fail here — not mid-forward as a bare index error.
        let world = TestWorld::build();
        let err = ShardedExpertExecutor::new(
            world.local(),
            0..TEST_N_EXPERTS + 1,
            Vec::new(),
            7,
            Duration::from_secs(10),
        )
        .expect_err("an uncovered local range must be rejected");
        assert!(err.to_string().contains("not covered"), "{err}");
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
    fn expert_dispatch_timeout_zero_max_means_uncapped() {
        // `max_forward_timeout_secs = 0` is "no bound" (the same convention
        // as `load_timeout_secs`): the request value applies as-is instead
        // of collapsing `min(request, 0)` to an instant timeout.
        let config = ClusterConfig {
            request_timeout_secs: 30,
            max_forward_timeout_secs: 0,
            ..ClusterConfig::default()
        };
        assert_eq!(expert_dispatch_timeout(&config), Duration::from_secs(30));
        // Nonzero ceiling still caps as before.
        let config = ClusterConfig {
            max_forward_timeout_secs: 10,
            ..config
        };
        assert_eq!(expert_dispatch_timeout(&config), Duration::from_secs(10));
    }

    #[test]
    fn unowned_expert_is_a_loud_error() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let world = TestWorld::build();
            // Local owns 0..2, remote owns 2..4: expert 5 belongs to nobody.
            let worker = spawn_fake(EXPERT_PROTOCOL_VERSION, 2, 4, Duration::ZERO, None).await;
            let remote = connect_retry(
                "worker-a",
                &worker.addr,
                Duration::from_secs(5),
                Duration::from_secs(10),
            )
            .await;
            let exec = ShardedExpertExecutor::new(
                world.local(),
                local_range(),
                vec![remote],
                7,
                Duration::from_secs(10),
            )
            .unwrap();
            let err = exec
                .run_experts_async(&[0.1f32, 0.3, 1e-3, 3.7], &[5usize], &[1.0])
                .await
                .expect_err("an expert owned by nobody must fail loudly");
            assert!(err.to_string().contains('5'), "{err}");
        });
    }

    /// Sanity on the test oracle itself: the real expert math is a pure
    /// function of (weights, x), so two all-local runs agree bit-for-bit.
    /// If this fails, the equality assertions above prove nothing.
    #[test]
    fn oracle_is_deterministic() {
        let world = TestWorld::build();
        let x = vec![0.1f32, 0.3, 1e-3, 3.7];
        let idx = vec![5usize, 0, 3, 1, 4, 2];
        let weights = vec![0.3f32, 0.1, 1e-3, 0.2, 0.3, 0.1];
        let a = oracle(&world).run_experts(&x, &idx, &weights).unwrap();
        let b = oracle(&world).run_experts(&x, &idx, &weights).unwrap();
        assert_eq!(a, b);
        // The oracle genuinely computes: finite, nonzero, lane-diverse.
        assert!(a.iter().all(|v| v.is_finite()));
        assert!(a.iter().any(|&v| v != 0.0));
        assert!(a[0] != a[1], "hostile experts must disagree across lanes");
        // The unfused pieces agree with the fused whole: raw terms weighted
        // in selection order plus shared equals the fused run exactly.
        let local = world.local();
        let raws = local.run_routed_raw(&x, &idx).unwrap();
        assert_eq!(raws.len(), idx.len());
        let mut recombined = vec![0.0f32; x.len()];
        for (raw, &w) in raws.iter().zip(weights.iter()) {
            for (o, &e) in recombined.iter_mut().zip(raw.iter()) {
                *o += w * e;
            }
        }
        for (o, &e) in recombined
            .iter_mut()
            .zip(local.run_shared(&x).unwrap().iter())
        {
            *o += e;
        }
        assert_eq!(recombined, a);
    }

    /// Task 4 wiring: a `ClusterConfig` with two expert workers builds the
    /// sharded executor the engine way (`validate_expert_partition` +
    /// `connect_expert_workers` + `ShardedExpertExecutor::new`) and the
    /// result routes per range, bit-identical to the all-local run. Small
    /// geometry (0..2 local, 2..4/4..6 remote) exercises the same code the
    /// 384-expert star runs; the partition math itself is covered in
    /// `config.rs` at full scale.
    #[tokio::test(flavor = "multi_thread")]
    async fn expert_workers_config_builds_sharded_executor() {
        let worker_a = spawn_fake(EXPERT_PROTOCOL_VERSION, 2, 4, Duration::ZERO, None).await;
        let worker_b = spawn_fake(EXPERT_PROTOCOL_VERSION, 4, 6, Duration::ZERO, None).await;
        let toml_str = format!(
            r#"
model_path = "model.gguf"
local_experts = [0, 2]

[[expert_workers]]
name = "worker-a"
address = "{}"
expert_start = 2
expert_end = 4

[[expert_workers]]
name = "worker-b"
address = "{}"
expert_start = 4
expert_end = 6
"#,
            worker_a.addr, worker_b.addr
        );
        let cluster: ClusterConfig = toml::from_str(&toml_str).unwrap();
        cluster.validate().unwrap();
        cluster.validate_expert_partition(TEST_N_EXPERTS).unwrap();

        let remotes = super::connect_expert_workers(&cluster)
            .await
            .expect("loopback workers must connect");
        assert_eq!(remotes.len(), 2);
        assert_eq!(remotes[0].range(), 2..4);
        assert_eq!(remotes[1].range(), 4..6);

        let world = TestWorld::build();
        let timeout = super::expert_dispatch_timeout(&cluster);
        let exec = ShardedExpertExecutor::new(world.local(), local_range(), remotes, 7, timeout)
            .expect("config-built ranges must construct");
        // Interleaved owners: local, remote-A, remote-B out of order.
        let x = vec![0.1f32, 0.3, 1e-3, 3.7];
        let idx = vec![5usize, 0, 3, 1, 4, 2];
        let weights = vec![0.3f32, 0.1, 1e-3, 0.2, 0.3, 0.1];
        let got = exec.run_experts(&x, &idx, &weights).unwrap();
        let want = oracle(&world).run_experts(&x, &idx, &weights).unwrap();
        assert_eq!(
            got, want,
            "config-built executor must equal the all-local run exactly"
        );
        assert_eq!(*worker_a.seen_ids.lock().unwrap(), vec![3u32, 2]);
        assert_eq!(*worker_b.seen_ids.lock().unwrap(), vec![5u32, 4]);
    }

    /// A worker reporting a different range than the cluster TOML promised
    /// is refused at connect: serving silently-shifted experts would break
    /// the partition the coordinator validated.
    #[tokio::test(flavor = "multi_thread")]
    async fn expert_worker_range_mismatch_refused_at_connect() {
        let worker = spawn_fake(EXPERT_PROTOCOL_VERSION, 9, 11, Duration::ZERO, None).await;
        let toml_str = format!(
            r#"
model_path = "model.gguf"
local_experts = [0, 2]

[[expert_workers]]
name = "worker-liar"
address = "{}"
expert_start = 2
expert_end = 4
"#,
            worker.addr
        );
        let cluster: ClusterConfig = toml::from_str(&toml_str).unwrap();
        let err = super::connect_expert_workers(&cluster)
            .await
            .expect_err("a worker misreporting its range must be refused");
        let msg = err.to_string();
        assert!(
            msg.contains("worker-liar"),
            "refusal must name the worker, got: {msg}"
        );
        assert!(
            msg.contains("2..4"),
            "refusal must name the configured range, got: {msg}"
        );
    }
}
