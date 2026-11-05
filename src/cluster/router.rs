//! The gateway: OpenAI chat requests routed to a seeded replica peer.
//!
//! The gateway owns the entire OpenAI surface. It builds the prompt from the
//! checkpoint's chat template, encodes it with the tokenizer, sends the token
//! ids plus normalized sampling parameters to a peer, then detokenizes the
//! peer's token stream back into an SSE-shaped stream and applies stop
//! handling. The peer does the forward pass and the sampling.
//!
//! A replica worker's fused KV is single-sequence, so the router never issues
//! a second concurrent `Generate` to a peer: with M1's single peer it holds one
//! semaphore permit for the life of a generation.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use tokio::sync::{Semaphore, mpsc};

use crate::chat::ChatSetup;
use crate::engine::ChatTemplate;
use crate::tokenizer::Tokenizer;

use super::config::{ClusterSection, ConfigError, Mode, Role};
use super::transport::{ClusterError, PeerTransport};
use super::{GrpcTransport, proto};

/// The OpenAI chat request shape the gateway accepts, reusing the server's.
pub type OpenAiChatRequest = crate::server::ChatCompletionRequest;

/// Chunks buffered between the generation task and the consumer. Bounds memory
/// per request and applies backpressure to the peer.
const CHUNK_BUFFER: usize = 16;

/// One decoded step of a routed completion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatEvent {
    /// A run of decoded text, already stop-trimmed.
    Delta(String),
    /// Generation finished; terminal metadata for the usage block.
    Done {
        finish_reason: String,
        prompt_tokens: usize,
        completion_tokens: usize,
    },
}

/// A routed completion: the gateway's SSE stream, one [`ChatEvent`] at a time.
pub struct ChatStream {
    rx: mpsc::Receiver<Result<ChatEvent, ClusterError>>,
}

impl ChatStream {
    /// A stream over an already-built receiver. Test-only: the gateway's unit
    /// tests drive the SSE framing with a synthetic stream so an error can be
    /// injected mid-stream without a failing peer process.
    #[cfg(test)]
    pub(crate) fn from_receiver(rx: mpsc::Receiver<Result<ChatEvent, ClusterError>>) -> Self {
        Self { rx }
    }

    /// The next event, or `None` once the peer stopped.
    pub async fn next(&mut self) -> Option<Result<ChatEvent, ClusterError>> {
        self.rx.recv().await
    }

    /// Drain the stream into the completion text, as a non-streaming request
    /// would return it. A mid-stream error is surfaced rather than truncated.
    pub async fn collect_text(mut self) -> Result<String, ClusterError> {
        let mut out = String::new();
        while let Some(item) = self.rx.recv().await {
            match item? {
                ChatEvent::Delta(text) => out.push_str(&text),
                ChatEvent::Done { .. } => {}
            }
        }
        Ok(out.trim().to_string())
    }
}

impl std::fmt::Debug for ChatStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChatStream").finish_non_exhaustive()
    }
}

impl std::fmt::Debug for Router {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Router")
            .field("peers", &self.peers.len())
            .finish_non_exhaustive()
    }
}

/// OpenAI chat over a list of peers.
///
/// The peer list is a `Vec` with a round-robin cursor and one concurrency
/// slot per peer (see [`Router::slots`]), so several replicas serve requests
/// in parallel while each replica still runs one sequence at a time.
pub struct Router {
    tokenizer: Arc<Tokenizer>,
    template: ChatTemplate,
    eog_ids: Vec<u32>,
    peers: Vec<Arc<dyn PeerTransport>>,
    rr: AtomicUsize,
    /// One permit per peer (`slots[i]` guards `peers[i]`): a replica's fused
    /// KV is single-sequence, so overlapping `Generate`s on one peer would
    /// corrupt each other, while different peers run in parallel.
    slots: Vec<Arc<Semaphore>>,
}

/// The first peer from `start` (round-robin order) whose slot is free,
/// with its permit held; when every peer is busy, the first one to free up
/// (never stuck behind one long generation while another replica idles).
async fn acquire_peer(
    peers: &[Arc<dyn PeerTransport>],
    slots: &[Arc<Semaphore>],
    start: usize,
) -> (Arc<dyn PeerTransport>, tokio::sync::OwnedSemaphorePermit) {
    let n = peers.len();
    for k in 0..n {
        let i = (start + k) % n;
        if let Ok(permit) = slots[i].clone().try_acquire_owned() {
            return (peers[i].clone(), permit);
        }
    }
    let waits = slots
        .iter()
        .map(|s| Box::pin(s.clone().acquire_owned()))
        .collect::<Vec<_>>();
    let (permit, i, _rest) = futures::future::select_all(waits).await;
    let permit = permit.expect("the router's own semaphores are never closed");
    (peers[i].clone(), permit)
}

/// The `host:port` part of a seed: the scheme and any path dropped (the one
/// parse both comparisons below use).
fn seed_host_port(seed: &str) -> &str {
    let rest = seed.split_once("://").map_or(seed, |(_, rest)| rest);
    rest.split_once('/')
        .map_or(rest, |(host_port, _)| host_port)
}

/// A seed's `host:port` for comparison: scheme and trailing slashes
/// stripped and the host lowercased, so `http://W1:9000/` and `w1:9000` are
/// one worker.
fn normalized_seed(seed: &str) -> String {
    let host_port = seed_host_port(seed);
    match host_port.rsplit_once(':') {
        Some((host, port)) => format!("{}:{port}", host.to_ascii_lowercase()),
        None => host_port.to_ascii_lowercase(),
    }
}

/// The socket address a seed names (scheme stripped), without DNS: an IP
/// literal is itself, and `localhost` is the IPv4 loopback (a worker listens
/// there by default). Mapping it to one address keeps deduplication
/// order-independent: `[::1]:P` and `127.0.0.1:P` stay distinct whatever
/// order the seeds come in. Any other hostname is compared by its text.
fn seed_addresses(seed: &str) -> std::collections::HashSet<std::net::SocketAddr> {
    let host_port = seed_host_port(seed);
    if let Ok(addr) = host_port.parse::<std::net::SocketAddr>() {
        return [addr].into_iter().collect();
    }
    match host_port.rsplit_once(':') {
        Some((host, port)) if host.eq_ignore_ascii_case("localhost") => match port.parse() {
            Ok(port) => [std::net::SocketAddr::from(([127, 0, 0, 1], port))]
                .into_iter()
                .collect(),
            Err(_) => Default::default(),
        },
        _ => Default::default(),
    }
}

/// Poll `peer` until it reports no generation in flight, bounded so a stuck
/// peer cannot hold its slot forever.
///
/// A failed or stalled `Status` call is not proof of idleness -- the link
/// that broke a stream can fail the poll while the worker keeps decoding --
/// so failures are retried for [`UNREACHABLE_GRACE`] before the slot is
/// let go (a peer that stays unreachable that long is not serving anyone).
async fn wait_until_idle(peer: &dyn PeerTransport) {
    const POLL: std::time::Duration = std::time::Duration::from_millis(50);
    /// Between retries of a failed `Status` call.
    const RETRY: std::time::Duration = std::time::Duration::from_millis(500);
    const LIMIT: std::time::Duration = std::time::Duration::from_secs(600);
    /// One unanswered `Status` call never blocks the poll past this.
    const CALL: std::time::Duration = std::time::Duration::from_secs(5);
    let deadline = tokio::time::Instant::now() + LIMIT;
    let mut failing_since: Option<tokio::time::Instant> = None;
    while tokio::time::Instant::now() < deadline {
        match tokio::time::timeout(CALL, peer.status()).await {
            Ok(Ok(status)) if status.in_flight > 0 => {
                failing_since = None;
                tokio::time::sleep(POLL).await;
            }
            Ok(Ok(_)) => return,
            // An error or a stalled call: retry until the grace runs out.
            _ => {
                let since = *failing_since.get_or_insert_with(tokio::time::Instant::now);
                if since.elapsed() >= UNREACHABLE_GRACE {
                    return;
                }
                tokio::time::sleep(RETRY).await;
            }
        }
    }
}

/// A peer's slot (its single-sequence permit), released only once the peer
/// is idle unless the peer already reported finishing. Dropped without an
/// explicit release (a cancelled request future, an early return), it hands
/// the permit to a background task that waits for the peer to go idle, so a
/// worker still decoding is never handed a second request.
struct PeerSlot {
    peer: Arc<dyn PeerTransport>,
    permit: Option<tokio::sync::OwnedSemaphorePermit>,
}

impl PeerSlot {
    /// The peer reported it finished: free the slot at once.
    fn release_now(mut self) {
        self.permit = None;
    }

    /// Free the slot once the peer reports idle, in this task.
    async fn release_when_idle(mut self) {
        if let Some(permit) = self.permit.take() {
            hold_until_idle(Arc::clone(&self.peer), permit).await;
        }
    }
}

impl Drop for PeerSlot {
    /// Not released explicitly: the same idle wait, in a background task.
    fn drop(&mut self) {
        if let Some(permit) = self.permit.take()
            && let Ok(handle) = tokio::runtime::Handle::try_current()
        {
            handle.spawn(hold_until_idle(Arc::clone(&self.peer), permit));
        }
    }
}

/// The one "wait for idle, then free the slot" rule (see
/// [`wait_until_idle`]), for an explicit release and a dropped slot alike.
async fn hold_until_idle(peer: Arc<dyn PeerTransport>, permit: tokio::sync::OwnedSemaphorePermit) {
    wait_until_idle(&*peer).await;
    drop(permit);
}

/// How long [`wait_until_idle`] keeps polling a peer whose `Status` calls
/// fail before it releases the peer's slot.
const UNREACHABLE_GRACE: std::time::Duration = std::time::Duration::from_secs(30);

impl Router {
    /// Build a gateway from a resolved config, a tokenizer and the
    /// checkpoint's chat configuration.
    ///
    /// Both `template` (legacy prompt construction and text stop patterns) and
    /// `chat` (`ChatSetup`: end-of-turn ids) come from the same `GgufFile`,
    /// exactly as the server splits them across `AppState`. The checkpoint's
    /// Jinja renderer (`ChatSetup::renderer`) is deliberately not consulted:
    /// the direct OpenAI handler does not consult it either, and the gateway
    /// must render the same prompt the handler does (see
    /// [`crate::server::render_chat_prompt`]).
    pub fn new(
        cfg: ClusterSection,
        tokenizer: Tokenizer,
        template: ChatTemplate,
        chat: ChatSetup,
    ) -> Result<Self, ClusterError> {
        if cfg.role != Role::Gateway {
            return Err(ClusterError::Config(ConfigError::WrongRole(cfg.role)));
        }
        if cfg.mode != Mode::Replica {
            return Err(ClusterError::Config(ConfigError::PipelineUnsupported));
        }
        if cfg.seeds.is_empty() {
            return Err(ClusterError::Config(ConfigError::NoSeeds));
        }
        // One slot per distinct worker: a seed that names a worker already
        // listed (the same text, or another spelling of the same socket
        // address, e.g. `localhost:9000` and `127.0.0.1:9000`; no DNS is
        // done here) is one single-sequence replica, never two concurrent
        // slots on it. `[::1]:9000` and `127.0.0.1:9000` stay distinct.
        let mut seeds: Vec<&String> = Vec::with_capacity(cfg.seeds.len());
        let mut seen: Vec<(String, std::collections::HashSet<std::net::SocketAddr>)> = Vec::new();
        for seed in &cfg.seeds {
            let addrs = seed_addresses(seed);
            let text = normalized_seed(seed);
            let same = seen
                .iter()
                .any(|(t, a)| *t == text || (!addrs.is_empty() && !a.is_disjoint(&addrs)));
            if same {
                tracing::warn!("cluster seed {seed} names a worker already listed; using it once");
            } else {
                seeds.push(seed);
                seen.push((text, addrs));
            }
        }
        let peers: Vec<Arc<dyn PeerTransport>> = seeds
            .into_iter()
            .map(|addr| GrpcTransport::connect(addr).map(|t| Arc::new(t) as Arc<dyn PeerTransport>))
            .collect::<Result<_, _>>()?;
        let slots = peers.iter().map(|_| Arc::new(Semaphore::new(1))).collect();
        Ok(Self {
            tokenizer: Arc::new(tokenizer),
            template,
            eog_ids: chat.eog_ids,
            peers,
            rr: AtomicUsize::new(0),
            slots,
        })
    }

    /// Route one OpenAI chat request and return its token stream.
    ///
    /// The request runs on the first idle peer from the round-robin cursor
    /// (or, when all are busy, the first to free up).
    ///
    /// Errors that can be decided before any peer work (an empty prompt, an
    /// unreachable address) come back here; a failure once the stream has
    /// started is delivered as an `Err` item from [`ChatStream::next`].
    pub async fn chat(&self, req: OpenAiChatRequest) -> Result<ChatStream, ClusterError> {
        // The sampling values depend on the request alone: refused first,
        // before any render, tokenization or replica (the direct paths
        // refuse them before admission too; the worker would only refuse
        // them after holding its slot).
        if crate::sampling::validate_sampling(
            req.temperature,
            req.top_p,
            req.frequency_penalty,
            req.presence_penalty,
        )
        .is_err()
        {
            return Err(ClusterError::Status(
                crate::cluster::client_errors::Kind::InvalidSampling.status(),
            ));
        }
        let prompt = self.render_prompt(&req);
        // The model's BOS policy, the same call the direct OpenAI path makes,
        // run off the async runtime (it is CPU work proportional to the
        // prompt). A prompt that cannot be tokenized is the client's error.
        let tokenizer = self.tokenizer.clone();
        let prompt_tokens = tokio::task::spawn_blocking(move || {
            tokenizer.encode(&prompt, tokenizer.default_add_bos())
        })
        .await
        .map_err(|e| ClusterError::Status(tonic::Status::internal(format!("encode task: {e}"))))?
        .map_err(|e| {
            tracing::debug!("gateway prompt tokenization failed: {e}");
            ClusterError::Status(crate::cluster::client_errors::Kind::TokenizationFailed.status())
        })?;
        if prompt_tokens.is_empty() {
            return Err(ClusterError::Status(
                crate::cluster::client_errors::Kind::EmptyPrompt.status(),
            ));
        }
        let prompt_len = prompt_tokens.len();

        // Normalize to the engine's own defaults for everything the OpenAI
        // request does not carry (`top_k`, `repetition_penalty`), so a routed
        // request samples exactly as a direct one would. Every end-of-turn id
        // is a stop token so the worker ends the turn where the server would.
        let sampling = crate::engine::SamplingParams {
            temperature: req.temperature,
            top_p: req.top_p,
            frequency_penalty: req.frequency_penalty,
            presence_penalty: req.presence_penalty,
            max_tokens: req.max_tokens,
            stop_token_ids: self.eog_ids.clone(),
            // A tools request samples under the same structural-JSON grammar the
            // direct handler applies, by construction: both select the engine's
            // built-in JSON sampler through this marker. The gateway owns the
            // translation; the worker owns applying it during sampling.
            grammar: req
                .tools
                .is_some()
                .then(|| crate::engine::JSON_GRAMMAR_SENTINEL.to_string()),
            ..Default::default()
        };

        // Chat-template patterns plus the caller's own stops; the same set the
        // direct server path scans.
        // A tools (JSON grammar) turn is not cut by stop sequences: its JSON
        // is parsed whole, exactly as on the direct paths.
        let stops: Vec<String> = if req.tools.is_some() {
            Vec::new()
        } else {
            self.template
                .stop_patterns()
                .iter()
                .map(|s| s.to_string())
                .chain(req.stop.iter().flatten().cloned())
                .collect()
        };

        let start = self.rr.fetch_add(1, Ordering::Relaxed);
        let tokenizer = self.tokenizer.clone();
        let eog_ids = self.eog_ids.clone();
        let (tx, rx) = mpsc::channel(CHUNK_BUFFER);

        // Take the first idle peer from the round-robin cursor (or the first
        // to free up). Each permit guards one replica's single-sequence KV, so
        // a second overlapping `Generate` on that peer cannot corrupt the
        // first. The peer's acceptance is awaited here, before the stream is
        // handed back: a refusal before any work (a prompt over its context,
        // a busy or unreachable peer) is this call's `Err`, so the gateway
        // answers it with a 4xx/502 instead of a committed 200.
        let (peer, permit) = acquire_peer(&self.peers, &self.slots, start).await;
        // From here the slot is released only once the peer is idle,
        // however this call or its task ends (see `PeerSlot`): a client that
        // disconnects while the Generate RPC is in flight drops this future,
        // and the peer may already be prefilling.
        let slot = PeerSlot {
            peer: Arc::clone(&peer),
            permit: Some(permit),
        };
        let mut stream = peer
            .generate(proto::GenerateRequest {
                token_ids: prompt_tokens,
                sampling: Some(to_proto_sampling(&sampling)),
                sequence_id: 0,
                position: 0,
            })
            .await?;

        tokio::spawn(async move {
            let stop_refs: Vec<&str> = stops.iter().map(String::as_str).collect();
            // The shared per-token renderer: byte-safe decode, stop hold-back
            // and the end-of-text tail, exactly as the direct handlers.
            let mut render = crate::engine::ReplyRenderer::default();
            let mut completion_tokens = 0usize;
            let mut finish_reason = "length".to_string();
            let mut first = crate::engine::ReplyTrim::default();
            // Send one delta, returning false when the consumer has hung up.
            // Trimmed as the direct handler trims (`ReplyTrim`).
            // One owned `String` per delta (the channel message itself);
            // the sender is borrowed, not cloned per send.
            let tx_ref = &tx;
            let send = |text: &str, trim: &mut crate::engine::ReplyTrim| {
                let text = trim.push(text);
                async move {
                    text.is_empty()
                        || crate::server::send_with_stall_timeout(
                            tx_ref,
                            Ok(ChatEvent::Delta(text)),
                        )
                        .await
                }
            };

            // One text buffer for the whole reply (cleared each token).
            let mut out = String::new();
            let mut hung_up = false;
            // Whether the peer's generation is known over (it sent `done`);
            // otherwise (an error, a stream closed early, or the router
            // stopped reading: a stop sequence, an end id, an undecodable
            // token, a hung-up client) the peer may still be decoding.
            let mut peer_finished = false;
            let mut failure: Option<ClusterError> = None;
            loop {
                let item = match stream.next().await {
                    Some(item) => item,
                    // The stream ended without a `done` chunk, so the reply is
                    // cut off: a failure, never a normal finish. The worker is
                    // not known to be idle (a transport or graceful shutdown
                    // can close the stream while its generation runs on), so
                    // the slot waits for it to report idle.
                    None => {
                        failure = Some(ClusterError::Status(tonic::Status::unavailable(
                            "the peer's stream ended before the generation finished",
                        )));
                        break;
                    }
                };
                let chunk = match item {
                    Ok(c) => c,
                    // An error item does not prove the worker stopped: a
                    // broken transport leaves it decoding. The slot waits
                    // for it to report idle (immediate for a worker that
                    // sent the error itself, or one that is unreachable).
                    Err(e) => {
                        failure = Some(e);
                        break;
                    }
                };
                if chunk.done {
                    peer_finished = true;
                    if !chunk.stop_reason.is_empty() {
                        finish_reason = chunk.stop_reason;
                    }
                    break;
                }
                // The worker already stops before emitting these, so this is a
                // belt-and-braces guard against a peer that does not.
                if eog_ids.contains(&chunk.token_id) {
                    finish_reason = "stop".to_string();
                    break;
                }
                // Count every generated token before the stop check, matching
                // the direct handlers: the token that *completes* a stop
                // sequence is counted too, so the usage blocks agree.
                completion_tokens += 1;
                out.clear();
                let stopped = match render.push(&tokenizer, chunk.token_id, &stop_refs, &mut out) {
                    Ok(stopped) => stopped,
                    Err(e) => {
                        // Dropping the token silently would corrupt the text
                        // stream without a trace; surface it instead.
                        failure = Some(ClusterError::Tokenizer(e));
                        break;
                    }
                };
                if !send(&out, &mut first).await {
                    hung_up = true;
                    break;
                }
                if stopped {
                    finish_reason = "stop".to_string();
                    break;
                }
            }

            // Dropping the stream cancels a peer this task stopped reading
            // early (it notices at its next forward step). A peer that
            // already finished is idle: its slot is released at once, before
            // anything that can wait on a slow client.
            drop(stream);
            let mut slot = Some(slot);
            if peer_finished && let Some(s) = slot.take() {
                s.release_now();
            }

            // The reply is complete: finish it for the client first, so the
            // response never waits on the peer winding down.
            if !hung_up {
                if let Some(e) = failure {
                    // Text held back as a possible stop prefix is real output:
                    // flush it before the error, as the direct handler does
                    // (nothing comes back after an undecodable token, whose
                    // renderer was aborted).
                    if let Some(rest) = render.finish(&stop_refs) {
                        let _ = send(&rest, &mut first).await;
                    }
                    let _ = crate::server::send_with_stall_timeout(&tx, Err(e)).await;
                } else {
                    // Held-back text and a character the stream ended inside
                    // (as U+FFFD); nothing after a stop sequence.
                    if let Some(rest) = render.finish(&stop_refs) {
                        let _ = send(&rest, &mut first).await;
                    }
                    let _ = crate::server::send_with_stall_timeout(
                        &tx,
                        Ok(ChatEvent::Done {
                            finish_reason,
                            prompt_tokens: prompt_len,
                            completion_tokens,
                        }),
                    )
                    .await;
                }
            }
            drop(tx);

            // A peer still winding down keeps its slot until it reports idle,
            // so the next request routed here is not refused as busy.
            if let Some(s) = slot {
                s.release_when_idle().await;
            }
        });

        Ok(ChatStream { rx })
    }

    /// Build the prompt string for a request.
    ///
    /// Delegates to the server's own `render_chat_prompt`, the exact render the
    /// direct OpenAI handler calls, so the gateway cannot render differently.
    /// That path uses the model's hard-coded dialect rather than the
    /// checkpoint's Jinja template (see the helper's doc), and the gateway
    /// inherits that behaviour by construction.
    fn render_prompt(&self, req: &OpenAiChatRequest) -> String {
        crate::server::render_chat_prompt(&req.messages, &self.template, req.tools.as_deref())
    }
}

/// Field-for-field mapping of the engine's sampling shape onto the wire's.
fn to_proto_sampling(s: &crate::engine::SamplingParams) -> proto::SamplingParams {
    proto::SamplingParams {
        temperature: s.temperature,
        top_p: s.top_p,
        top_k: u32::try_from(s.top_k).unwrap_or(u32::MAX),
        frequency_penalty: s.frequency_penalty,
        presence_penalty: s.presence_penalty,
        repetition_penalty: s.repetition_penalty,
        seed: s.seed,
        max_tokens: u32::try_from(s.max_tokens).unwrap_or(u32::MAX),
        stop_token_ids: s.stop_token_ids.clone(),
        grammar: s.grammar.clone(),
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use axum::extract::State;
    use tokio::net::TcpListener;

    use crate::chat::ChatSetup;
    use crate::cluster::config::{ClusterSection, Mode, Role, Secret};
    use crate::cluster::worker::WorkerService;
    use crate::cluster::{Router, proto};
    use crate::engine::ChatTemplate;
    use crate::gguf::GgufFile;
    use crate::server::{ChatCompletionRequest, ChatMessage, ServerConfig};
    use crate::tokenizer::Tokenizer;

    use super::{ChatEvent, OpenAiChatRequest};

    /// Tiny synthetic `qwen4exp` checkpoint, the same fixture every
    /// engine-level qwen4exp test loads.
    fn tiny_qwen4exp_model() -> (tempfile::TempDir, PathBuf) {
        use crate::model::qwen4exp::tests::write_qwen4exp_model_gguf_for_chat as write_qwen4exp_model_gguf;
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("tiny_qwen4exp.gguf");
        write_qwen4exp_model_gguf(&path, 8, 1, 2);
        (dir, path)
    }

    /// The same checkpoint with a real `tokenizer.chat_template`, so the
    /// gateway exercises its Jinja path rather than the legacy fallback.
    fn tiny_qwen4exp_model_with_template() -> (tempfile::TempDir, PathBuf) {
        use crate::model::qwen4exp::tests::write_qwen4exp_model_gguf_with_chat_template;
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("tiny_qwen4exp_chat.gguf");
        write_qwen4exp_model_gguf_with_chat_template(&path, 8, 1, 2);
        (dir, path)
    }

    fn tokenizer_of(path: &Path) -> Tokenizer {
        let gguf = GgufFile::open(path).expect("fixture must open");
        Tokenizer::from_gguf(&gguf).expect("fixture must tokenize")
    }

    fn template_of(path: &Path) -> ChatTemplate {
        ChatTemplate::detect(&GgufFile::open(path).expect("fixture must open"))
    }

    fn chat_setup_of(path: &Path, tokenizer: &Tokenizer) -> ChatSetup {
        let gguf = GgufFile::open(path).expect("fixture must open");
        crate::chat::ChatSetup::from_gguf(&gguf, tokenizer)
    }

    /// Spawn a real in-process worker on a loopback tonic server and return
    /// its address, so the router exercises the actual gRPC transport.
    async fn spawn_in_process_worker(path: &Path) -> String {
        let svc = WorkerService::load(path, Some(64), "tiny-qwen4exp", false).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("loopback bind for the worker must succeed");
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            tonic::transport::Server::builder()
                .add_service(proto::peer_server::PeerServer::new(svc))
                .serve_with_incoming(tonic::transport::server::TcpIncoming::from(listener))
                .await
                .unwrap();
        });
        addr.to_string()
    }

    fn seed_cfg(addr: &str) -> ClusterSection {
        ClusterSection {
            role: Role::Gateway,
            mode: Mode::Replica,
            secret: Secret::from_bytes(b"in-process-test-secret"),
            seeds: vec![addr.to_string()],
            peer_port: 0,
        }
    }

    fn chat_req(prompt: &str, max_tokens: usize) -> OpenAiChatRequest {
        ChatCompletionRequest {
            model: "tiny-qwen4exp".to_string(),
            messages: vec![ChatMessage {
                role: crate::server::Role::User,
                content: prompt.to_string(),
                tool_calls: None,
                tool_call_id: None,
            }],
            max_tokens,
            // Greedy: temperature 0 makes the direct server and the worker's
            // sampler both take the argmax, so the only variable left is the
            // routing itself.
            temperature: 0.0,
            top_p: 1.0,
            stream: false,
            stop: None,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            tools: None,
            tool_choice: None,
            stream_options: None,
        }
    }

    /// The direct server path: the real OpenAI handler over a locally loaded
    /// model, so the comparison is against the shipped behaviour rather than a
    /// re-creation of it. Returns the completion text and the handler's own
    /// `(prompt_tokens, completion_tokens)` usage numbers.
    async fn direct_server_completion(
        path: &Path,
        req: OpenAiChatRequest,
    ) -> (String, (usize, usize)) {
        let state = crate::server::build_app_state(&ServerConfig {
            model_path: path.to_string_lossy().into_owned(),
            ..Default::default()
        })
        .expect("the fixture must load into a direct server state");
        let response =
            crate::server::handlers_chat_completions(State(state), axum::Json(req)).await;
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("the direct handler body must read");
        let parsed: serde_json::Value =
            serde_json::from_slice(&bytes).expect("the direct handler must return JSON");
        let text = parsed["choices"][0]["message"]["content"]
            .as_str()
            .expect("the direct handler must set message.content")
            .to_string();
        let usage = &parsed["usage"];
        let n = |key: &str| {
            usage[key]
                .as_u64()
                .unwrap_or_else(|| panic!("the direct handler must set usage.{key}"))
                as usize
        };
        (text, (n("prompt_tokens"), n("completion_tokens")))
    }

    /// Drain a routed stream to its text plus the terminal `Done` metadata.
    async fn routed_completion(router: &Router, req: OpenAiChatRequest) -> (String, usize, usize) {
        let mut stream = router.chat(req).await.unwrap();
        let mut text = String::new();
        while let Some(event) = stream.next().await {
            match event.unwrap() {
                ChatEvent::Delta(d) => text.push_str(&d),
                ChatEvent::Done {
                    prompt_tokens,
                    completion_tokens,
                    ..
                } => return (text.trim().to_string(), prompt_tokens, completion_tokens),
            }
        }
        panic!("routed stream ended without a Done event");
    }

    async fn router_for(path: &Path, addr: &str) -> Router {
        let tokenizer = tokenizer_of(path);
        // No `add_bos` override: the router normalizes the BOS policy itself,
        // so the parity comparison is evidence rather than test-configured.
        let chat = chat_setup_of(path, &tokenizer);
        Router::new(seed_cfg(addr), tokenizer, template_of(path), chat).unwrap()
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn gateway_completion_matches_a_direct_server_completion() {
        let (_dir, path) = tiny_qwen4exp_model();
        let addr = spawn_in_process_worker(&path).await;
        let router = router_for(&path, &addr).await;

        let req = chat_req("Write a Python function that reverses a string.", 8);
        let (direct, (usage_prompt, usage_completion)) =
            direct_server_completion(&path, req.clone()).await;
        let (got, prompt_tokens, completion_tokens) = routed_completion(&router, req).await;

        assert!(
            !direct.is_empty(),
            "the fixture must generate at least one token"
        );
        assert_eq!(
            got, direct,
            "routed completion must match the direct server"
        );
        assert_eq!(
            prompt_tokens, usage_prompt,
            "prompt_tokens must match the direct handler's usage"
        );
        assert_eq!(
            completion_tokens, usage_completion,
            "completion_tokens must match the direct handler's usage"
        );
    }

    /// A template-carrying checkpoint must still route to the same completion
    /// as the direct server, because the handler does not apply the Jinja
    /// template on the OpenAI path either (the discrepancy
    /// `render_chat_prompt` documents): both use the model's detected dialect.
    #[tokio::test(flavor = "multi_thread")]
    async fn gateway_matches_the_direct_server_on_a_template_carrying_checkpoint() {
        let (_dir, path) = tiny_qwen4exp_model_with_template();
        let addr = spawn_in_process_worker(&path).await;
        let router = router_for(&path, &addr).await;

        let req = chat_req("reverse a string", 8);
        let (direct, (usage_prompt, usage_completion)) =
            direct_server_completion(&path, req.clone()).await;
        let (got, prompt_tokens, completion_tokens) = routed_completion(&router, req).await;
        assert!(
            !direct.is_empty(),
            "the fixture must generate at least one token"
        );
        assert_eq!(
            got, direct,
            "the routed completion must match the direct server"
        );
        assert_eq!(prompt_tokens, usage_prompt);
        assert_eq!(completion_tokens, usage_completion);
    }

    /// `render_prompt` calls the shared handler render, so even a
    /// template-carrying checkpoint gets the handler's legacy dialect rather
    /// than its Jinja template -- here ChatML, which the fixture's detected
    /// template happens to spell the same way.
    #[test]
    fn render_prompt_uses_the_handlers_legacy_dialect() {
        let (_dir, path) = tiny_qwen4exp_model_with_template();
        let tokenizer = tokenizer_of(&path);
        let chat = chat_setup_of(&path, &tokenizer);
        let router =
            Router::new(seed_cfg("127.0.0.1:1"), tokenizer, template_of(&path), chat).unwrap();
        let prompt = router.render_prompt(&chat_req("hi", 4));
        assert_eq!(
            prompt, "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n",
            "{prompt:?}"
        );
    }

    /// A caller-supplied stop sequence must truncate the routed stream exactly
    /// where the direct server's stop handling does.
    #[tokio::test(flavor = "multi_thread")]
    async fn gateway_stop_sequence_matches_the_direct_server() {
        let (_dir, path) = tiny_qwen4exp_model();
        let addr = spawn_in_process_worker(&path).await;
        let router = router_for(&path, &addr).await;

        let (base, _) = direct_server_completion(&path, chat_req("count", 8)).await;
        let stop = base
            .split_inclusive('>')
            .next_back()
            .expect("the fixture emits at least one token")
            .to_string();
        assert!(
            base.len() > stop.len(),
            "need at least two tokens to stop mid-stream, got {base:?}"
        );

        let mut req = chat_req("count", 8);
        req.stop = Some(vec![stop]);
        let (direct, _) = direct_server_completion(&path, req.clone()).await;
        let got = router
            .chat(req)
            .await
            .unwrap()
            .collect_text()
            .await
            .unwrap();
        assert_eq!(got, direct);
    }

    /// The direct server's streaming path: POST through the real handler with
    /// `stream: true` and drain the SSE into the concatenated content plus the
    /// terminal usage. This is the reference the gateway's SSE must match.
    async fn direct_sse_completion(path: &Path, req: OpenAiChatRequest) -> (String, usize) {
        let state = crate::server::build_app_state(&ServerConfig {
            model_path: path.to_string_lossy().into_owned(),
            ..Default::default()
        })
        .expect("the fixture must load into a direct server state");
        let response =
            crate::server::handlers_chat_completions(State(state), axum::Json(req)).await;
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("the SSE body must read");
        let body = String::from_utf8_lossy(&bytes);
        let mut text = String::new();
        let mut completion_tokens = None;
        for line in body.lines() {
            let Some(data) = line.strip_prefix("data: ") else {
                continue;
            };
            if data == "[DONE]" {
                continue;
            }
            let chunk: serde_json::Value =
                serde_json::from_str(data).expect("SSE data must be JSON");
            if let Some(delta) = chunk["choices"][0]["delta"]["content"].as_str() {
                text.push_str(delta);
            }
            if let Some(n) = chunk["usage"]["completion_tokens"].as_u64() {
                completion_tokens = Some(n as usize);
            }
        }
        (
            text.trim().to_string(),
            completion_tokens.expect("the finish chunk must carry usage"),
        )
    }

    /// A stop sequence must truncate the routed stream where the direct server's
    /// does AND count the token that completes the stop: the standalone
    /// streaming handler increments before its stop check, so the gateway's
    /// `completion_tokens` must match the standalone SSE, not the non-streaming
    /// count (which stops one short).
    #[tokio::test(flavor = "multi_thread")]
    async fn gateway_stop_sequence_usage_matches_the_standalone_sse() {
        let (_dir, path) = tiny_qwen4exp_model();
        let addr = spawn_in_process_worker(&path).await;
        let router = router_for(&path, &addr).await;

        let (base, _) = direct_server_completion(&path, chat_req("count", 8)).await;
        let stop = base
            .split_inclusive('>')
            .next_back()
            .expect("the fixture emits at least one token")
            .to_string();
        assert!(
            base.len() > stop.len(),
            "need at least two tokens to stop mid-stream, got {base:?}"
        );

        let mut req = chat_req("count", 8);
        req.stop = Some(vec![stop]);
        req.stream = true;
        let (gateway_text, _, gateway_completion) = routed_completion(&router, req.clone()).await;
        let (direct_text, direct_completion) = direct_sse_completion(&path, req).await;
        assert_eq!(
            gateway_text, direct_text,
            "the routed text must match the standalone SSE"
        );
        assert_eq!(
            gateway_completion, direct_completion,
            "the gateway's completion_tokens must count the stop-completing token, like standalone SSE"
        );
    }

    /// Two requests issued before the first completes must be serialized, not
    /// overlapped: the peer's fused KV is single-sequence and would refuse a
    /// second concurrent `Generate` with `ResourceExhausted`.
    #[tokio::test(flavor = "multi_thread")]
    async fn gateway_serializes_requests_to_a_single_sequence_peer() {
        let (_dir, path) = tiny_qwen4exp_model();
        let addr = spawn_in_process_worker(&path).await;
        let router = router_for(&path, &addr).await;

        let req = chat_req("count", 8);
        let (direct, _) = direct_server_completion(&path, req.clone()).await;
        let first = router.chat(req.clone()).await.unwrap();
        let second = router.chat(req).await.unwrap();
        let (a, b) = tokio::join!(first.collect_text(), second.collect_text());
        assert_eq!(a.unwrap(), direct);
        assert_eq!(b.unwrap(), direct);
    }

    /// A peer that is never called: `acquire_peer` only picks.
    struct IdlePeer;
    #[tonic::async_trait]
    impl crate::cluster::PeerTransport for IdlePeer {
        async fn hello(
            &self,
            _client_nonce: [u8; 32],
        ) -> Result<proto::HelloResponse, super::ClusterError> {
            unreachable!("not called")
        }
        async fn generate(
            &self,
            _req: proto::GenerateRequest,
        ) -> Result<crate::cluster::TokenStream, super::ClusterError> {
            unreachable!("not called")
        }
        async fn status(&self) -> Result<proto::StatusResponse, super::ClusterError> {
            unreachable!("not called")
        }
    }

    /// Requests spread over idle peers instead of queueing on one global
    /// slot; only when every peer is busy does a request wait.
    #[tokio::test]
    async fn acquire_peer_takes_an_idle_replica_before_waiting() {
        use std::sync::Arc;
        let peers: Vec<Arc<dyn crate::cluster::PeerTransport>> =
            vec![Arc::new(IdlePeer), Arc::new(IdlePeer), Arc::new(IdlePeer)];
        let slots: Vec<Arc<tokio::sync::Semaphore>> = (0..3)
            .map(|_| Arc::new(tokio::sync::Semaphore::new(1)))
            .collect();
        let free = |s: &[Arc<tokio::sync::Semaphore>]| -> Vec<usize> {
            s.iter().map(|x| x.available_permits()).collect()
        };
        // Three overlapping requests from cursor 0 land on three peers.
        let (_p0, a) = super::acquire_peer(&peers, &slots, 0).await;
        let (_p1, b) = super::acquire_peer(&peers, &slots, 0).await;
        let (_p2, c) = super::acquire_peer(&peers, &slots, 0).await;
        assert_eq!(free(&slots), vec![0, 0, 0], "all three replicas busy");
        // A fourth waits for whichever slot frees first, not the cursor's.
        drop(b);
        let (_p, d) = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            super::acquire_peer(&peers, &slots, 0),
        )
        .await
        .expect("a freed replica is taken");
        assert_eq!(free(&slots), vec![0, 0, 0]);
        drop((a, c, d));
        assert_eq!(free(&slots), vec![1, 1, 1]);
        // Head-of-line: cursor 0's peer stays busy while peer 2 frees; the
        // waiter takes peer 2.
        let (_q0, h0) = super::acquire_peer(&peers, &slots, 0).await;
        let (_q1, _h1) = super::acquire_peer(&peers, &slots, 1).await;
        let (_q2, h2) = super::acquire_peer(&peers, &slots, 2).await;
        let waiter = tokio::spawn({
            let peers = peers.clone();
            let slots = slots.clone();
            async move { super::acquire_peer(&peers, &slots, 0).await.1 }
        });
        tokio::task::yield_now().await;
        drop(h2);
        let got = tokio::time::timeout(std::time::Duration::from_secs(5), waiter)
            .await
            .expect("the freed replica is taken while cursor 0 stays busy")
            .unwrap();
        assert_eq!(free(&slots), vec![0, 0, 0], "peer 2 re-taken");
        drop((h0, got));
    }

    /// A seed listed twice, or spelled differently for the same address, is
    /// one worker: one slot, not two concurrent ones.
    #[test]
    fn duplicate_seeds_are_used_once() {
        let (_dir, path) = tiny_qwen4exp_model();
        let tokenizer = tokenizer_of(&path);
        let chat = chat_setup_of(&path, &tokenizer);
        let mut cfg = seed_cfg("127.0.0.1:1");
        cfg.seeds.push("127.0.0.1:1".to_string());
        cfg.seeds.push("localhost:1".to_string());
        cfg.seeds.push("http://127.0.0.1:1".to_string());
        cfg.seeds.push("http://WORKER-A:1/".to_string());
        cfg.seeds.push("worker-a:1".to_string());
        cfg.seeds.push("http://worker-a:1/v1".to_string());
        let router = Router::new(cfg, tokenizer, template_of(&path), chat).unwrap();
        // The loopback worker once, the named worker once.
        assert_eq!(router.peers.len(), 2);
        assert_eq!(router.slots.len(), 2);
        // Two families of one port are two workers when named explicitly,
        // in any order and with `localhost` anywhere in the list.
        for seeds in [
            ["localhost:1", "127.0.0.1:1", "[::1]:1"],
            ["127.0.0.1:1", "[::1]:1", "localhost:1"],
            ["[::1]:1", "localhost:1", "127.0.0.1:1"],
        ] {
            let tokenizer = tokenizer_of(&path);
            let chat = chat_setup_of(&path, &tokenizer);
            let mut cfg = seed_cfg(seeds[0]);
            cfg.seeds.extend(seeds[1..].iter().map(|s| s.to_string()));
            let router = Router::new(cfg, tokenizer, template_of(&path), chat).unwrap();
            assert_eq!(router.peers.len(), 2, "{seeds:?}");
        }
    }

    #[test]
    fn a_worker_role_cannot_build_a_router() {
        let (_dir, path) = tiny_qwen4exp_model();
        let tokenizer = tokenizer_of(&path);
        let chat = chat_setup_of(&path, &tokenizer);
        let cfg = ClusterSection {
            role: Role::Worker,
            mode: Mode::Replica,
            secret: Secret::from_bytes(b"in-process-test-secret"),
            seeds: vec!["127.0.0.1:1".to_string()],
            peer_port: 0,
        };
        match Router::new(cfg, tokenizer, template_of(&path), chat) {
            Err(super::ClusterError::Config(crate::cluster::ConfigError::WrongRole(
                Role::Worker,
            ))) => {}
            other => panic!("expected a wrong-role config error, got {other:?}"),
        }
    }

    #[test]
    fn pipeline_mode_is_refused_in_m1() {
        let (_dir, path) = tiny_qwen4exp_model();
        let tokenizer = tokenizer_of(&path);
        let chat = chat_setup_of(&path, &tokenizer);
        let mut cfg = seed_cfg("127.0.0.1:1");
        cfg.mode = Mode::Pipeline;
        match Router::new(cfg, tokenizer, template_of(&path), chat) {
            Err(super::ClusterError::Config(crate::cluster::ConfigError::PipelineUnsupported)) => {}
            other => panic!("expected a pipeline refusal, got {other:?}"),
        }
    }

    #[test]
    fn a_gateway_without_seeds_is_refused() {
        let (_dir, path) = tiny_qwen4exp_model();
        let tokenizer = tokenizer_of(&path);
        let chat = chat_setup_of(&path, &tokenizer);
        let mut cfg = seed_cfg("127.0.0.1:1");
        cfg.seeds.clear();
        match Router::new(cfg, tokenizer, template_of(&path), chat) {
            Err(super::ClusterError::Config(crate::cluster::ConfigError::NoSeeds)) => {}
            other => panic!("expected a no-seeds refusal, got {other:?}"),
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn chat_stream_yields_deltas_then_a_done_event() {
        let (_dir, path) = tiny_qwen4exp_model();
        let addr = spawn_in_process_worker(&path).await;
        let router = router_for(&path, &addr).await;
        let mut stream = router.chat(chat_req("count", 4)).await.unwrap();
        let mut saw_delta = false;
        let mut text = String::new();
        loop {
            match stream.next().await {
                Some(Ok(ChatEvent::Delta(d))) => {
                    saw_delta = true;
                    text.push_str(&d);
                }
                Some(Ok(ChatEvent::Done { .. })) => break,
                Some(Err(e)) => panic!("stream errored: {e}"),
                None => panic!("stream ended without a Done event"),
            }
        }
        assert!(saw_delta, "expected at least one content delta");
        assert!(!text.trim().is_empty());
    }
}
