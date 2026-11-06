//! Replica worker: serves `Peer.Generate` by driving the fused engine.
//!
//! The gateway owns the OpenAI surface (tokenizer, chat template, prompt
//! encoding, stop strings, detokenization); this worker accepts prompt token
//! ids plus normalized [`proto::SamplingParams`] and streams generated token
//! ids back. It holds no detokenization and no chat template.
//!
//! A replica worker's fused KV is single-sequence, so the service admits one
//! `Generate` at a time and advertises `max_inflight = 1`.
//!
//! `Hello` is open to anyone and answers with a proof that this worker holds
//! the cluster secret (see [`super::auth`]). `Generate` and `Status` require
//! a session token only a holder of the same secret can mint, so a host
//! without the secret can neither impersonate a worker to a gateway nor
//! drive this worker directly.

use std::path::Path;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use tonic::{Request, Response, Status};

use crate::engine::{Engine, EngineConfig, SamplingParams};
use crate::server::send_bounded;

use super::auth;
use super::config::Secret;
use super::proto;
use super::proto::peer_server::Peer;

/// Metadata on a worker's `ResourceExhausted` meaning "a generation is
/// already in flight here" -- the one refusal a gateway retries elsewhere.
pub(crate) const WORKER_BUSY_METADATA: &str = "x-llama-worker-busy";

/// Chunks buffered between the generation thread and the gRPC stream. Bounds
/// memory per in-flight request and applies backpressure: a worker cannot
/// outrun a slow gateway, and a caller that stops reading stalls generation
/// rather than buffering it without limit.
const CHUNK_BUFFER: usize = 16;

#[cfg(test)]
thread_local! {
    /// Test-only seam: records the `use_gpu` a `WorkerService::load` call handed
    /// to `Engine::load`, so a test can assert the flag reached the engine rather
    /// than being dropped on the way in.
    ///
    /// `Engine::load`'s selected tier is not observable from a CPU-only test
    /// build without a CUDA device, and the tier depends on feature flags and
    /// hardware. The thing the fix must guarantee is the *call-site* plumbing —
    /// the value is passed into `EngineConfig` — so the probe records exactly
    /// that argument. Thread-local rather than a global: `cargo test` runs tests
    /// on many threads and a shared cell would race across the worker tests.
    static LAST_LOAD_USE_GPU: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Record `use_gpu` for the in-flight `load` when built for tests.
#[cfg(test)]
fn record_load_use_gpu(use_gpu: bool) {
    LAST_LOAD_USE_GPU.with(|cell| cell.set(Some(use_gpu)));
}

/// The last `use_gpu` seen by `load` on this thread, if any (test-only).
#[cfg(test)]
fn last_load_use_gpu() -> Option<bool> {
    LAST_LOAD_USE_GPU.with(|cell| cell.get())
}

/// The no-op production counterpart, so `load` has one call site regardless of
/// `cfg(test)` and cannot drift from the tested path.
#[cfg(not(test))]
#[inline(always)]
fn record_load_use_gpu(_use_gpu: bool) {}

/// How long a `Generate` waits for a winding-down previous generation
/// before refusing as busy.
const BUSY_WAIT: std::time::Duration = std::time::Duration::from_secs(2);
/// Poll interval while waiting ([`BUSY_WAIT`]).
const BUSY_POLL: std::time::Duration = std::time::Duration::from_millis(10);

/// A replica worker: one loaded fused engine behind `Peer.Generate`.
pub struct WorkerService {
    engine: Arc<Engine>,
    model_id: String,
    context_window: u32,
    /// Opaque per-process id reported in `Hello`; computed once at load so it
    /// is stable for this worker's lifetime.
    instance_uuid: String,
    /// Exactly one generation may be in flight: interleaving a second would
    /// advance the shared fused KV at the wrong positions.
    in_flight: Arc<AtomicUsize>,
    tokens_generated: Arc<AtomicU64>,
    /// The cluster secret: signs `Hello` and checks session tokens.
    secret: Secret,
    /// This worker's discovery name, covered by the `Hello` proof.
    cluster: String,
}

/// A fresh random instance id for this process, shaped as a UUID
/// (8-4-4-4-12 hex). Session tokens are bound to it, so a restarted worker
/// voids every token a gateway held for its previous run.
fn new_instance_uuid() -> String {
    let v: u128 = rand::random();
    format!(
        "{:08x}-{:04x}-{:04x}-{:04x}-{:012x}",
        v >> 96,
        (v >> 80) & 0xffff,
        (v >> 64) & 0xffff,
        (v >> 48) & 0xffff,
        v & 0xffff_ffff_ffff
    )
}

impl WorkerService {
    /// Load a replica worker from an explicit checkpoint.
    ///
    /// `context_window` is an upper bound on the engine's KV. `None` means
    /// "unset" and inherits `Engine::load`'s memory-derived auto-sizing, exactly
    /// as the standalone server does; `Some(0)` is refused rather than silently
    /// meaning "unbounded" (a caller that asks for a window of nothing should
    /// hear back). `model_id` is the identity the gateway sees (config wiring
    /// lives in the server's role entry point, not here). `use_gpu` is the
    /// replica's own tier: a worker runs the whole fused model, so the gateway's
    /// `--gpu` must reach the worker's engine here (the spec's fused GPU
    /// replicas on the Sparks). `secret` is the cluster secret every gateway
    /// routing to this worker must share.
    pub fn load(
        model_path: &Path,
        context_window: Option<usize>,
        model_id: &str,
        use_gpu: bool,
        secret: Secret,
    ) -> Result<Self, super::ClusterError> {
        if context_window == Some(0) {
            return Err(super::ClusterError::Status(Status::invalid_argument(
                "context_window must be a positive token count",
            )));
        }
        record_load_use_gpu(use_gpu);
        let engine = Engine::load(EngineConfig {
            model_path: model_path.to_string_lossy().into_owned(),
            max_context_len: context_window,
            use_gpu,
            ..Default::default()
        })?;
        // `context_window` above is what was *requested*; `Engine::load` clamps
        // it to the model's own `max_seq_len` (and, for an auto-sized cache,
        // available memory), so it is an upper bound, not the effective limit.
        // `Hello` must advertise what the engine actually allocated or the
        // gateway sizes prompts against a window the KV cannot hold:
        // `model_config().max_seq_len` is the clamped value
        // `clamp_context_len` writes back.
        let context_window = u32::try_from(engine.model_config().max_seq_len).unwrap_or(u32::MAX);
        Ok(Self {
            engine: Arc::new(engine),
            model_id: model_id.to_string(),
            context_window,
            instance_uuid: new_instance_uuid(),
            in_flight: Arc::new(AtomicUsize::new(0)),
            tokens_generated: Arc::new(AtomicU64::new(0)),
            secret,
            cluster: super::config::DEFAULT_DISCOVERY_NAME.to_string(),
        })
    }

    /// This worker as a member of cluster `name` (its discovery name), which
    /// its `Hello` proves to the gateway. Default
    /// [`super::config::DEFAULT_DISCOVERY_NAME`].
    pub fn in_cluster(mut self, name: &str) -> Self {
        self.cluster = name.to_string();
        self
    }

    /// This worker's instance id, as `Hello` reports it.
    pub fn instance_uuid(&self) -> &str {
        &self.instance_uuid
    }

    /// Refuse a call that does not carry a session token minted for this
    /// worker under the cluster secret.
    /// `method` is the gRPC method being served: the token must be minted
    /// for it.
    fn authorize<T>(&self, method: &str, request: &Request<T>) -> Result<(), Status> {
        let token = request
            .metadata()
            .get(auth::SESSION_METADATA)
            .and_then(|v| v.to_str().ok())
            .ok_or_else(|| Status::unauthenticated("missing peer session; call Hello first"))?;
        match auth::session_check(
            &self.secret,
            &self.instance_uuid,
            &self.cluster,
            method,
            token,
        ) {
            auth::SessionCheck::Valid => Ok(()),
            auth::SessionCheck::Stale => Err(crate::distributed::shard_auth::session_refusal(
                crate::distributed::shard_auth::SessionError::Stale,
                format!(
                    "{}: the gateway's and this worker's clocks must agree within {} minutes",
                    auth::STALE_PEER_SESSION,
                    crate::distributed::secret::TOKEN_CLOCK_AGREEMENT.as_secs() / 60
                ),
            )),
            auth::SessionCheck::Invalid => Err(crate::distributed::shard_auth::session_refusal(
                crate::distributed::shard_auth::SessionError::Invalid,
                "invalid peer session (wrong cluster secret, or this worker restarted)".into(),
            )),
        }
    }
}

/// Decrements the in-flight counter when the generation thread ends, however
/// it ends (finished, errored, or dropped with a runtime shutdown).
struct InFlightGuard {
    counter: Arc<AtomicUsize>,
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Validate the wire sampling shape before mapping it onto the engine's.
///
/// Proto3 defaults are hostile to the sampler: an omitted `repetition_penalty`
/// arrives as `0.0` while the engine's own "no penalty" is `1.0` (zero divides
/// the logits and can produce inf/NaN), and an omitted `top_p` arrives as `0.0`
/// (no token passes a zero nucleus). The gateway is expected to normalize, but
/// a worker must not trust that: reject out-of-range values as invalid
/// arguments rather than corrupt the sampling loop. `top_k` is `u32` on the
/// wire, so it can never be negative; `0` already means "disabled".
fn validate_sampling_params(s: &proto::SamplingParams) -> Result<(), Status> {
    if !s.repetition_penalty.is_finite() || s.repetition_penalty <= 0.0 {
        return Err(Status::invalid_argument(
            "SamplingParams.repetition_penalty must be finite and > 0 (1.0 = none)",
        ));
    }
    // The shared request rules (the gateway and the direct paths apply the
    // same ones), as a coded client error the gateway maps to a 400.
    if crate::sampling::validate_sampling(
        s.temperature,
        s.top_p,
        s.frequency_penalty,
        s.presence_penalty,
    )
    .is_err()
    {
        return Err(crate::cluster::client_errors::Kind::InvalidSampling.status());
    }
    Ok(())
}

/// Translate the wire sampling shape into the engine's. The gateway normalizes
/// values, so this maps field-for-field once [`validate_sampling_params`] has
/// rejected anything the sampler cannot use.
pub(crate) fn request_sampling_params(
    req: &proto::GenerateRequest,
) -> Result<SamplingParams, Status> {
    let s = req
        .sampling
        .as_ref()
        .ok_or_else(|| Status::invalid_argument("GenerateRequest.sampling is required"))?;
    validate_sampling_params(s)?;
    Ok(SamplingParams {
        temperature: s.temperature,
        top_k: s.top_k as usize,
        top_p: s.top_p,
        frequency_penalty: s.frequency_penalty,
        presence_penalty: s.presence_penalty,
        repetition_penalty: s.repetition_penalty,
        seed: s.seed,
        max_tokens: s.max_tokens as usize,
        stop_token_ids: s.stop_token_ids.clone(),
        grammar: s.grammar.clone(),
    })
}

#[tonic::async_trait]
impl Peer for WorkerService {
    type GenerateStream =
        Pin<Box<dyn futures::Stream<Item = Result<proto::TokenChunk, Status>> + Send>>;

    /// Report this worker's identity with a proof that it holds the cluster
    /// secret: an HMAC over the caller's nonce, a fresh nonce of its own and
    /// the address this connection is bound to on the worker's side.
    async fn hello(
        &self,
        request: Request<proto::HelloRequest>,
    ) -> Result<Response<proto::HelloResponse>, Status> {
        let bound_address = request
            .local_addr()
            .map(|a| crate::distributed::transport::canonical_socket(a).to_string())
            .unwrap_or_default();
        let req = request.into_inner();
        if req.peer_protocol_version != super::PEER_PROTOCOL_VERSION {
            return Err(Status::failed_precondition(format!(
                "peer protocol version mismatch: client {}, server {}",
                req.peer_protocol_version,
                super::PEER_PROTOCOL_VERSION
            )));
        }
        if req.client_nonce.len() != auth::NONCE_LEN {
            return Err(Status::invalid_argument(format!(
                "client_nonce must be {} bytes",
                auth::NONCE_LEN
            )));
        }
        let server_nonce = auth::nonce();
        let role = "replica";
        let proof = auth::hello_proof(
            &self.secret,
            &auth::HelloTranscript {
                client_nonce: &req.client_nonce,
                server_nonce: &server_nonce,
                instance_uuid: &self.instance_uuid,
                version: super::PEER_PROTOCOL_VERSION,
                role,
                bound_address: &bound_address,
                cluster: &self.cluster,
            },
        );
        Ok(Response::new(proto::HelloResponse {
            peer_protocol_version: super::PEER_PROTOCOL_VERSION,
            server_nonce: server_nonce.to_vec(),
            instance_uuid: self.instance_uuid.clone(),
            role: role.to_string(),
            model: self.model_id.clone(),
            layers: "all".to_string(),
            context_window: self.context_window,
            max_inflight: 1,
            proof: proof.to_vec(),
            bound_address,
            cluster: self.cluster.clone(),
        }))
    }

    /// Stream generated token ids. Generation runs on a blocking thread (the
    /// engine's forward loop is synchronous); each id is handed to the bounded
    /// channel, and a failed send means the gateway hung up and stops
    /// generation immediately.
    async fn generate(
        &self,
        request: Request<proto::GenerateRequest>,
    ) -> Result<Response<Self::GenerateStream>, Status> {
        self.authorize("Generate", &request)?;
        let req = request.into_inner();
        if req.token_ids.is_empty() {
            return Err(Status::invalid_argument(
                "GenerateRequest.token_ids must not be empty",
            ));
        }
        // M1 replica workers hold a single-sequence fused KV, so a request
        // cannot name a sequence or a start position: either would be a
        // continuation this worker cannot seed and would silently replay the
        // prompt as fresh. Refuse rather than mis-seed.
        if req.sequence_id != 0 || req.position != 0 {
            return Err(Status::invalid_argument(
                "M1 replica workers are single-sequence: sequence_id and position must be 0",
            ));
        }
        // A prompt the KV cannot hold with room to generate is the client's
        // error (a 400 at the gateway), refused before any work.
        if crate::engine::check_prompt_fits(req.token_ids.len(), self.context_window as usize)
            .is_err()
        {
            return Err(crate::cluster::client_errors::Kind::PromptTooLong.status());
        }
        // A malformed request is refused as such before waiting for the
        // single slot (a busy refusal would read as an outage).
        let sampling = request_sampling_params(&req)?;
        // The previous generation may still be winding down (a client that
        // hung up is noticed at its next token, after the gateway already
        // released its slot): wait briefly for it before refusing.
        let deadline = tokio::time::Instant::now() + BUSY_WAIT;
        while self
            .in_flight
            .compare_exchange(0, 1, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            if tokio::time::Instant::now() >= deadline {
                let mut busy = Status::resource_exhausted(
                    "replica worker is single-sequence; a generation is already in flight",
                );
                // Marks "busy, retry elsewhere" apart from tonic's own
                // ResourceExhausted (an over-size message), which must not be
                // retried.
                busy.metadata_mut().insert(
                    WORKER_BUSY_METADATA,
                    tonic::metadata::MetadataValue::from_static("1"),
                );
                return Err(busy);
            }
            tokio::time::sleep(BUSY_POLL).await;
        }
        let guard = InFlightGuard {
            counter: self.in_flight.clone(),
        };

        let engine = self.engine.clone();
        let tokens_generated = self.tokens_generated.clone();
        let (tx, rx) =
            tokio::sync::mpsc::channel::<Result<proto::TokenChunk, Status>>(CHUNK_BUFFER);

        tokio::task::spawn_blocking(move || {
            let guard = guard;
            let mut emit = |id: u32| -> bool {
                tokens_generated.fetch_add(1, Ordering::Relaxed);
                send_bounded(
                    &tx,
                    Ok(proto::TokenChunk {
                        token_id: id,
                        done: false,
                        stop_reason: String::new(),
                    }),
                )
            };

            // A gateway that dropped the stream (a stop it found, a hung-up
            // client) is noticed between steps and prefill chunks, so the
            // slot frees promptly.
            let closed = tx.clone();
            let result =
                engine.generate_ids_cancellable(&req.token_ids, sampling, &mut emit, &move || {
                    closed.is_closed()
                });
            // Free the single-sequence slot before the final chunk: the
            // gateway releases its permit on `done`, and a request it routes
            // here right after must find the worker idle.
            drop(guard);
            match result {
                Ok(reason) => {
                    send_bounded(
                        &tx,
                        Ok(proto::TokenChunk {
                            token_id: 0,
                            done: true,
                            stop_reason: reason.finish_reason().to_string(),
                        }),
                    );
                }
                // A grammar the request supplied that cannot be served is
                // the client's problem (a 400 at the gateway), not a peer
                // outage to retry or eject the peer for.
                Err(crate::engine::EngineError::PromptTooLong { .. }) => {
                    send_bounded(
                        &tx,
                        Err(crate::cluster::client_errors::Kind::PromptTooLong.status()),
                    );
                }
                Err(crate::engine::EngineError::Grammar(kind)) => {
                    use crate::cluster::client_errors::Kind;
                    let kind = match kind {
                        crate::engine::GrammarError::DeadEnd => Kind::GrammarDeadEnd,
                        crate::engine::GrammarError::Invalid(_) => Kind::GrammarInvalid,
                    };
                    send_bounded(&tx, Err(kind.status()));
                }
                Err(e) => {
                    send_bounded(
                        &tx,
                        Err(Status::internal(format!("generation failed: {e}"))),
                    );
                }
            }
        });

        let stream = futures::stream::unfold(rx, |mut rx| async move {
            rx.recv().await.map(|item| (item, rx))
        });
        Ok(Response::new(Box::pin(stream)))
    }

    /// Pipeline-mode `Forward` is M4 (`local_load`/shard range); a replica
    /// worker owns the whole model and never forwards a sub-range.
    async fn forward(
        &self,
        _request: Request<super::distributed::ForwardRequest>,
    ) -> Result<Response<super::distributed::ForwardResponse>, Status> {
        Err(Status::unimplemented(
            "replica workers do not serve pipeline Forward (M4)",
        ))
    }

    /// Pipeline-mode `Configure` is M4; a replica loads from disk at startup.
    async fn configure(
        &self,
        _request: Request<super::distributed::ConfigureRequest>,
    ) -> Result<Response<super::distributed::ConfigureResponse>, Status> {
        Err(Status::unimplemented(
            "replica workers do not serve pipeline Configure (M4)",
        ))
    }

    async fn status(
        &self,
        request: Request<proto::StatusRequest>,
    ) -> Result<Response<proto::StatusResponse>, Status> {
        self.authorize("Status", &request)?;
        Ok(Response::new(proto::StatusResponse {
            in_flight: self.in_flight.load(Ordering::SeqCst) as u32,
            tokens_generated: self.tokens_generated.load(Ordering::Relaxed),
        }))
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use futures::StreamExt;

    use crate::cluster::proto;
    use crate::cluster::proto::peer_server::Peer;
    use crate::engine::EngineConfig;

    use super::WorkerService;
    use crate::cluster::config::test_secret;

    /// `msg` with a session token this worker accepts, as a gateway that
    /// verified its `Hello` would send it.
    fn authed<T>(svc: &WorkerService, msg: T) -> tonic::Request<T> {
        authed_for(svc, "Generate", msg)
    }

    /// [`authed`] for calls to `method`.
    fn authed_for<T>(svc: &WorkerService, method: &str, msg: T) -> tonic::Request<T> {
        let mut req = tonic::Request::new(msg);
        let token = crate::cluster::auth::encode_session(
            &test_secret(),
            &[7u8; 32],
            &[8u8; 32],
            svc.instance_uuid(),
            &svc.cluster,
            method,
        );
        req.metadata_mut().insert(
            crate::cluster::auth::SESSION_METADATA,
            token.parse().unwrap(),
        );
        req
    }

    /// Tiny synthetic `qwen4exp` checkpoint from the model module's own test
    /// helpers — the same fixture every engine-level qwen4exp test loads.
    fn tiny_qwen4exp_model() -> (tempfile::TempDir, PathBuf) {
        use crate::model::qwen4exp::tests::write_qwen4exp_model_gguf;
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("tiny_qwen4exp.gguf");
        write_qwen4exp_model_gguf(&path, 8, 1, 2);
        (dir, path)
    }

    fn greedy_sampling(max_tokens: u32) -> proto::SamplingParams {
        proto::SamplingParams {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 1,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            repetition_penalty: 1.0,
            seed: None,
            max_tokens,
            stop_token_ids: Vec::new(),
            grammar: None,
        }
    }

    /// Independent greedy run against a freshly loaded engine: the oracle the
    /// worker's streamed ids must equal.
    fn direct_greedy_ids(path: &Path, prompt: &[u32], max_tokens: usize) -> Vec<u32> {
        let engine = crate::engine::Engine::load(EngineConfig {
            model_path: path.to_string_lossy().into_owned(),
            ..Default::default()
        })
        .expect("the tiny fixture must load");
        let mut ids = Vec::new();
        engine
            .generate_ids(
                prompt,
                crate::engine::SamplingParams::greedy(max_tokens),
                |id| {
                    ids.push(id);
                    true
                },
            )
            .expect("a direct greedy run must succeed");
        ids
    }

    fn generate_request(prompt: &[u32], max_tokens: u32) -> proto::GenerateRequest {
        proto::GenerateRequest {
            token_ids: prompt.to_vec(),
            sampling: Some(greedy_sampling(max_tokens)),
            sequence_id: 0,
            position: 0,
        }
    }

    async fn collect_generate(svc: &WorkerService, prompt: &[u32], max_tokens: u32) -> Vec<u32> {
        let req = generate_request(prompt, max_tokens);
        let mut stream = svc
            .generate(authed(svc, req))
            .await
            .expect("generate must be accepted")
            .into_inner();
        let mut ids = Vec::new();
        while let Some(item) = stream.next().await {
            let chunk = item.expect("the worker stream must not error");
            if chunk.done {
                break;
            }
            ids.push(chunk.token_id);
        }
        ids
    }

    #[tokio::test]
    async fn worker_generate_matches_a_direct_engine_run() {
        let (_dir, path) = tiny_qwen4exp_model();
        let svc =
            WorkerService::load(&path, Some(64), "tiny-qwen4exp", false, test_secret()).unwrap();
        let direct = direct_greedy_ids(&path, &[1, 2, 3], 8);
        let streamed = collect_generate(&svc, &[1, 2, 3], 8).await;
        assert_eq!(streamed, direct);
        assert!(
            !direct.is_empty(),
            "the fixture must emit at least one token"
        );
    }

    #[tokio::test]
    async fn worker_reports_a_single_sequence_identity_and_status() {
        let (_dir, path) = tiny_qwen4exp_model();
        let svc =
            WorkerService::load(&path, Some(64), "tiny-qwen4exp", false, test_secret()).unwrap();

        let hello = svc
            .hello(tonic::Request::new(proto::HelloRequest {
                peer_protocol_version: crate::cluster::PEER_PROTOCOL_VERSION,
                client_nonce: vec![0u8; 32],
            }))
            .await
            .expect("hello must answer")
            .into_inner();
        assert_eq!(hello.role, "replica");
        assert_eq!(hello.model, "tiny-qwen4exp");
        assert_eq!(hello.layers, "all");
        assert_eq!(hello.max_inflight, 1, "a fused replica is single-sequence");
        assert_eq!(hello.context_window, 64);

        let status = svc
            .status(authed_for(&svc, "Status", proto::StatusRequest {}))
            .await
            .expect("status must answer")
            .into_inner();
        assert_eq!(status.in_flight, 0);
    }

    /// Without a session minted under the cluster secret the worker refuses
    /// work: a host that never passed `Hello` cannot drive it.
    #[tokio::test]
    async fn generate_and_status_without_a_valid_session_are_refused() {
        let (_dir, path) = tiny_qwen4exp_model();
        let svc =
            WorkerService::load(&path, Some(64), "tiny-qwen4exp", false, test_secret()).unwrap();
        match svc
            .generate(tonic::Request::new(generate_request(&[1, 2, 3], 4)))
            .await
        {
            Err(status) => assert_eq!(status.code(), tonic::Code::Unauthenticated),
            Ok(_) => panic!("a sessionless Generate must be refused"),
        }
        let mut forged = tonic::Request::new(proto::StatusRequest {});
        let token = crate::cluster::auth::encode_session(
            &crate::cluster::Secret::from_bytes(b"not-the-cluster-secret".to_vec()),
            &[1u8; 32],
            &[2u8; 32],
            svc.instance_uuid(),
            &svc.cluster,
            "Status",
        );
        forged.metadata_mut().insert(
            crate::cluster::auth::SESSION_METADATA,
            token.parse().unwrap(),
        );
        match svc.status(forged).await {
            Err(status) => assert_eq!(status.code(), tonic::Code::Unauthenticated),
            Ok(_) => panic!("a session under another secret must be refused"),
        }
    }

    /// `Hello` answers with a fresh nonce and a proof that verifies under the
    /// cluster secret, and a short client nonce is refused.
    #[tokio::test]
    async fn hello_proves_the_secret_over_a_fresh_nonce() {
        let (_dir, path) = tiny_qwen4exp_model();
        let svc =
            WorkerService::load(&path, Some(64), "tiny-qwen4exp", false, test_secret()).unwrap();
        let hello = |nonce: Vec<u8>| {
            svc.hello(tonic::Request::new(proto::HelloRequest {
                peer_protocol_version: crate::cluster::PEER_PROTOCOL_VERSION,
                client_nonce: nonce,
            }))
        };
        let a = hello(vec![3u8; 32]).await.unwrap().into_inner();
        let b = hello(vec![3u8; 32]).await.unwrap().into_inner();
        assert_ne!(
            a.server_nonce, b.server_nonce,
            "server nonces must be fresh"
        );
        let expected = crate::cluster::auth::hello_proof(
            &test_secret(),
            &crate::cluster::auth::HelloTranscript {
                client_nonce: &[3u8; 32],
                server_nonce: &a.server_nonce,
                instance_uuid: &a.instance_uuid,
                version: a.peer_protocol_version,
                role: &a.role,
                bound_address: &a.bound_address,
                cluster: &a.cluster,
            },
        );
        assert!(crate::cluster::auth::tags_match(&expected, &a.proof));
        assert_eq!(
            hello(vec![3u8; 8]).await.unwrap_err().code(),
            tonic::Code::InvalidArgument
        );
    }

    /// `Hello` reports an opaque instance id shaped like a UUID (8-4-4-4-12
    /// hex), and it is stable for the worker's lifetime.
    #[tokio::test]
    async fn worker_reports_a_uuid_shaped_instance_id() {
        let (_dir, path) = tiny_qwen4exp_model();
        let svc =
            WorkerService::load(&path, Some(64), "tiny-qwen4exp", false, test_secret()).unwrap();
        let first = svc
            .hello(tonic::Request::new(proto::HelloRequest {
                peer_protocol_version: crate::cluster::PEER_PROTOCOL_VERSION,
                client_nonce: vec![0u8; 32],
            }))
            .await
            .expect("hello must answer")
            .into_inner()
            .instance_uuid;
        let second = svc
            .hello(tonic::Request::new(proto::HelloRequest {
                peer_protocol_version: crate::cluster::PEER_PROTOCOL_VERSION,
                client_nonce: vec![0u8; 32],
            }))
            .await
            .expect("hello must answer")
            .into_inner()
            .instance_uuid;

        let groups: Vec<&str> = first.split('-').collect();
        let lens = [8usize, 4, 4, 4, 12];
        assert_eq!(
            groups.len(),
            lens.len(),
            "instance_uuid must have 5 groups: {first:?}"
        );
        for (group, want) in groups.iter().zip(lens) {
            assert_eq!(group.len(), want, "group {group:?} of {first:?}");
            assert!(
                group.chars().all(|c| c.is_ascii_hexdigit()),
                "group {group:?} of {first:?} is not hex"
            );
        }
        assert_eq!(first, second, "the instance id must be stable per worker");
    }

    /// M1 is single-sequence: a request that names a continuation (nonzero
    /// `sequence_id` or `position`) is refused rather than silently replayed
    /// as a fresh prompt.
    #[tokio::test]
    async fn worker_rejects_a_nonzero_sequence_id_or_position() {
        let (_dir, path) = tiny_qwen4exp_model();
        let svc =
            WorkerService::load(&path, Some(64), "tiny-qwen4exp", false, test_secret()).unwrap();

        type Mutate = fn(&mut proto::GenerateRequest);
        let cases: [(&str, Mutate); 2] = [
            ("sequence_id != 0", |r| r.sequence_id = 3),
            ("position != 0", |r| r.position = 7),
        ];
        for (label, mutate) in cases {
            let mut req = generate_request(&[1, 2, 3], 8);
            mutate(&mut req);
            match svc.generate(authed(&svc, req)).await {
                Err(status) => assert_eq!(
                    status.code(),
                    tonic::Code::InvalidArgument,
                    "{label} must be rejected"
                ),
                Ok(_) => panic!("{label} must be rejected"),
            }
        }
    }

    /// A zero window is refused before the engine opens anything: a missing
    /// path proves the guard runs first.
    #[test]
    fn worker_rejects_a_zero_context_window() {
        match WorkerService::load(
            Path::new("no-such-model.gguf"),
            Some(0),
            "tiny-qwen4exp",
            false,
            test_secret(),
        ) {
            Err(crate::cluster::ClusterError::Status(status)) => {
                assert_eq!(status.code(), tonic::Code::InvalidArgument)
            }
            Err(other) => panic!("expected an invalid-argument status, got {other:?}"),
            Ok(_) => panic!("a zero context window must be rejected"),
        }
    }

    /// `use_gpu` must reach `Engine::load`, not be dropped on the way in: a
    /// replica runs the whole fused model, so `--gpu` on a worker is the
    /// spec's fused GPU replica. The engine's selected tier is not observable
    /// on a CPU-only build, so this pins the call-site plumbing with the
    /// load-time probe.
    ///
    /// The probe fires before `Engine::load`, so the load's own outcome is
    /// irrelevant here: on a build with `cuda` and no device, `Engine::load`
    /// may fall back or fail, and the assertion still holds.
    #[test]
    fn worker_passes_use_gpu_through_to_the_engine() {
        let (_dir, path) = tiny_qwen4exp_model();
        let _ = WorkerService::load(&path, Some(64), "tiny-qwen4exp", true, test_secret());
        assert_eq!(
            super::last_load_use_gpu(),
            Some(true),
            "WorkerService::load must hand use_gpu = true to Engine::load"
        );

        let _ = WorkerService::load(&path, Some(64), "tiny-qwen4exp", false, test_secret());
        assert_eq!(
            super::last_load_use_gpu(),
            Some(false),
            "use_gpu = false must reach the engine unchanged"
        );
    }

    /// The fixture advertises a 64-token context. Asking for more must come
    /// back as what the engine actually allocated, not the request.
    #[tokio::test]
    async fn worker_advertises_the_engine_effective_context_window() {
        let (_dir, path) = tiny_qwen4exp_model();
        let svc =
            WorkerService::load(&path, Some(4096), "tiny-qwen4exp", false, test_secret()).unwrap();
        let hello = svc
            .hello(tonic::Request::new(proto::HelloRequest {
                peer_protocol_version: crate::cluster::PEER_PROTOCOL_VERSION,
                client_nonce: vec![0u8; 32],
            }))
            .await
            .expect("hello must answer")
            .into_inner();
        assert_eq!(
            hello.context_window, 64,
            "Hello must advertise the clamped effective window, not the requested one"
        );
    }

    /// An unset window (`None`) must be accepted and inherit the engine's
    /// auto-sizing, instead of the old `usize::MAX` sentinel that took the
    /// model's full advertised context with no memory bound.
    #[tokio::test]
    async fn worker_auto_sizes_when_no_window_is_requested() {
        let (_dir, path) = tiny_qwen4exp_model();
        let svc = WorkerService::load(&path, None, "tiny-qwen4exp", false, test_secret()).unwrap();
        let hello = svc
            .hello(tonic::Request::new(proto::HelloRequest {
                peer_protocol_version: crate::cluster::PEER_PROTOCOL_VERSION,
                client_nonce: vec![0u8; 32],
            }))
            .await
            .expect("hello must answer")
            .into_inner();
        assert_eq!(
            hello.context_window, 64,
            "an unset window must advertise the engine's own effective window"
        );
    }

    #[tokio::test]
    async fn worker_rejects_out_of_range_sampling_params() {
        let (_dir, path) = tiny_qwen4exp_model();
        let svc =
            WorkerService::load(&path, Some(64), "tiny-qwen4exp", false, test_secret()).unwrap();

        type Mutate = fn(&mut proto::SamplingParams);
        let cases: [(&str, Mutate); 4] = [
            ("repetition_penalty = 0", |s| s.repetition_penalty = 0.0),
            ("temperature < 0", |s| s.temperature = -0.5),
            ("top_p = 0", |s| s.top_p = 0.0),
            ("top_p > 1", |s| s.top_p = 1.5),
        ];
        for (label, mutate) in cases {
            let mut req = generate_request(&[1, 2, 3], 8);
            mutate(req.sampling.as_mut().expect("fixture sets sampling"));
            match svc.generate(authed(&svc, req)).await {
                Err(status) => assert_eq!(
                    status.code(),
                    tonic::Code::InvalidArgument,
                    "{label} must be rejected"
                ),
                Ok(_) => panic!("{label} must be rejected"),
            }
        }
    }

    /// A second concurrent `Generate` is refused, not interleaved into the
    /// shared single-sequence KV. The first request is left unconsumed, so its
    /// bounded channel fills and the generation thread parks — in flight.
    #[tokio::test]
    async fn worker_refuses_a_second_concurrent_generate() {
        let (_dir, path) = tiny_qwen4exp_model();
        let svc =
            WorkerService::load(&path, Some(64), "tiny-qwen4exp", false, test_secret()).unwrap();
        let held = svc
            .generate(authed(&svc, generate_request(&[1, 2, 3], 100_000)))
            .await
            .expect("the first generate must be accepted");

        match svc
            .generate(authed(&svc, generate_request(&[1, 2, 3], 8)))
            .await
        {
            Err(status) => {
                assert_eq!(status.code(), tonic::Code::ResourceExhausted);
                assert!(
                    status.metadata().get(super::WORKER_BUSY_METADATA).is_some(),
                    "a busy refusal must carry the busy marker"
                );
            }
            Ok(_) => panic!("a second concurrent Generate must be refused"),
        }
        drop(held);
    }

    /// A prompt the worker's context cannot hold (with room to generate) is
    /// a client error, refused before any work.
    #[tokio::test]
    async fn worker_refuses_a_prompt_over_its_context() {
        let (_dir, path) = tiny_qwen4exp_model();
        let svc =
            WorkerService::load(&path, Some(64), "tiny-qwen4exp", false, test_secret()).unwrap();
        let long: Vec<u32> = (0..64).map(|i| (i % 8) as u32).collect();
        match svc.generate(authed(&svc, generate_request(&long, 4))).await {
            Err(status) => {
                assert_eq!(status.code(), tonic::Code::InvalidArgument);
                assert_eq!(
                    crate::cluster::client_errors::Kind::of(&status),
                    Some(crate::cluster::client_errors::Kind::PromptTooLong)
                );
            }
            Ok(_) => panic!("a prompt over the context must be refused"),
        }
    }

    #[tokio::test]
    async fn worker_rejects_a_request_without_sampling_params() {
        let (_dir, path) = tiny_qwen4exp_model();
        let svc =
            WorkerService::load(&path, Some(64), "tiny-qwen4exp", false, test_secret()).unwrap();
        let req = proto::GenerateRequest {
            token_ids: vec![1, 2, 3],
            sampling: None,
            sequence_id: 0,
            position: 0,
        };
        match svc.generate(authed(&svc, req)).await {
            Err(status) => assert_eq!(status.code(), tonic::Code::InvalidArgument),
            Ok(_) => panic!("a request without sampling params must be rejected"),
        }
    }

    #[tokio::test]
    async fn worker_rejects_an_empty_prompt() {
        let (_dir, path) = tiny_qwen4exp_model();
        let svc =
            WorkerService::load(&path, Some(64), "tiny-qwen4exp", false, test_secret()).unwrap();
        match svc.generate(authed(&svc, generate_request(&[], 8))).await {
            Err(status) => assert_eq!(status.code(), tonic::Code::InvalidArgument),
            Ok(_) => panic!("an empty prompt must be rejected"),
        }
    }
}
