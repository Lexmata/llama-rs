//! The gateway: OpenAI chat requests routed to a seeded replica peer.
//!
//! The gateway owns the entire OpenAI surface. It builds the prompt from the
//! checkpoint's chat template, encodes it with the tokenizer, sends the token
//! ids plus normalized sampling parameters to a peer, then detokenizes the
//! peer's token stream back into an SSE-shaped stream and applies stop
//! handling. The peer does the forward pass and the sampling.
//!
//! Workers come from the configured seeds and from workers that join the
//! gateway ([`super::discovery`]); every one must pass the secret challenge
//! before it gets a request ([`super::membership`]). A replica worker's fused
//! KV is single-sequence, so each worker serves one generation at a time and
//! the router spreads concurrent requests across free workers.

use std::sync::Arc;

use tokio::sync::mpsc;

use crate::chat::ChatSetup;
use crate::engine::ChatTemplate;
use crate::tokenizer::Tokenizer;

use super::config::{ClusterSection, ConfigError, Mode, Role};
use super::membership::{Membership, Origin, PeerEntry};
use super::proto;
use super::transport::ClusterError;

/// The OpenAI chat request shape the gateway accepts, reusing the server's.
pub type OpenAiChatRequest = crate::server::ChatCompletionRequest;

/// Chunks buffered between the generation task and the consumer. Bounds memory
/// per request and applies backpressure to the peer.
const CHUNK_BUFFER: usize = 16;

/// Workers tried for one request before its error is returned: a worker that
/// vanished or restarted costs a retry on the next, not a failed request.
const MAX_ATTEMPTS: usize = 3;

/// Base delay before retrying after a worker reported itself busy; grows
/// with each busy refusal up to [`BUSY_RETRY_DELAY_MAX`], with jitter so
/// requests waiting on one worker do not ask it in lockstep. (A busy worker
/// is busy for ANOTHER gateway -- this one holds no lease on it -- so nothing
/// here can signal it free: waking on this gateway's own lease releases
/// would only make every waiter ask at once.)
const BUSY_RETRY_DELAY: std::time::Duration = std::time::Duration::from_millis(250);
const BUSY_RETRY_DELAY_MAX: std::time::Duration = std::time::Duration::from_secs(4);

/// How long a request keeps retrying busy workers before giving up.
const BUSY_RETRY_BUDGET: std::time::Duration = if cfg!(test) {
    // Long enough for the busy tests' back-offs (a few seconds), short
    // enough that a test of the budget ENDING runs in seconds.
    std::time::Duration::from_secs(6)
} else {
    super::membership::NO_PEER_WAIT
};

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
            .field("peers", &self.membership.len())
            .finish_non_exhaustive()
    }
}

/// OpenAI chat over the cluster's verified workers.
pub struct Router {
    tokenizer: Arc<Tokenizer>,
    template: ChatTemplate,
    eog_ids: Vec<u32>,
    /// Seeds and joined workers, each with its own single-sequence slot.
    membership: Arc<Membership>,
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
        cfg.discovery.validate()?;
        let membership =
            Membership::new_in(&cfg.discovery.name, cfg.secret, cfg.verify_peer_address);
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
        for addr in seeds {
            membership.add_seed(PeerEntry::connect(addr, Origin::Seed)?);
        }
        Ok(Self {
            tokenizer: Arc::new(tokenizer),
            template,
            eog_ids: chat.eog_ids,
            membership,
        })
    }

    /// The worker table, shared with the gateway's Join service.
    pub(crate) fn membership(&self) -> &Arc<Membership> {
        &self.membership
    }

    /// Route one OpenAI chat request and return its token stream.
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

        let tokenizer = self.tokenizer.clone();
        let eog_ids = self.eog_ids.clone();
        let (tx, rx) = mpsc::channel(CHUNK_BUFFER);

        // Lease a free verified worker and await its acceptance here, before
        // the stream is handed back: a refusal before any work (a prompt over
        // its context, every worker busy or unreachable) is this call's
        // `Err`, so the gateway answers it with a 4xx/5xx instead of a
        // committed 200. The lease holds the worker's single-sequence slot
        // for the whole generation: its fused KV holds one sequence, so a
        // second overlapping `Generate` would corrupt the first. A client
        // that goes away while this waits drops this future, and the lease
        // with it.
        let (lease, mut stream) = start_generation(
            &self.membership,
            proto::GenerateRequest {
                token_ids: prompt_tokens,
                sampling: Some(to_proto_sampling(&sampling)),
                sequence_id: 0,
                position: 0,
            },
        )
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
            let mut failure: Option<ClusterError> = None;
            loop {
                // A client that leaves mid-prefill cancels the worker now,
                // not at the first token.
                let item = tokio::select! {
                    item = stream.next() => item,
                    _ = tx.closed() => {
                        hung_up = true;
                        break;
                    }
                };
                let item = match item {
                    Some(item) => item,
                    // The stream ended without a `done` chunk, so the reply is
                    // cut off: a failure, never a normal finish.
                    None => {
                        failure = Some(ClusterError::Status(tonic::Status::unavailable(
                            "the peer's stream ended before the generation finished",
                        )));
                        break;
                    }
                };
                let chunk = match item {
                    Ok(c) => c,
                    Err(e) => {
                        failure = Some(e);
                        break;
                    }
                };
                if chunk.done {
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
            // early (it notices at its next forward step). The lease is
            // released at once, before anything that can wait on a slow
            // client: a worker still winding down refuses the next request
            // as busy, which `start_generation` waits out.
            drop(stream);
            drop(lease);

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

/// Lease a free verified worker and start `request` on it, moving on to the
/// next worker when one turns out gone, restarted or busy elsewhere.
async fn start_generation(
    membership: &Arc<Membership>,
    request: proto::GenerateRequest,
) -> Result<(super::membership::Lease, super::TokenStream), ClusterError> {
    // Failures (gone, restarted) are limited to MAX_ATTEMPTS. A busy refusal
    // is not a failure -- the worker is just finishing a generation another
    // gateway started, or one this gateway stopped early (a stop string, a
    // client that left) whose decode step is still running -- so it is
    // retried with back-off until BUSY_RETRY_BUDGET, the same budget a
    // request waits for a worker to join.
    let mut attempt = 0;
    let mut busy = BusyBackoff::default();
    let mut drift = Drift::default();
    // Workers whose session this request found stale (they are re-verified
    // once each without counting as a failed attempt).
    let mut reverified: std::collections::HashSet<String> = std::collections::HashSet::new();
    // The one budget for refusals (busy or drifted), from the first of
    // either: past it, the request ends -- unless a worker it may still use
    // (not one that refused it) remains, which it goes on waiting for as it
    // would with no refusal at all (one leased by this gateway's own
    // requests, say).
    let mut budget: Option<tokio::time::Instant> = None;
    loop {
        if budget.is_some_and(|d| tokio::time::Instant::now() >= d)
            && !membership.any_usable_outside(&[&busy.refused, &drift.workers])
        {
            // The cause said as it is: workers busy elsewhere (a capacity
            // condition: 503), or -- with no busy refusal -- clocks that
            // refused the token.
            return Err(match drift.take_error() {
                Some(drift) if !busy.started() => drift,
                _ => ClusterError::NoPeers(format!(
                    "every worker this request could use stayed busy for \
                     {BUSY_RETRY_BUDGET:?}"
                )),
            });
        }
        // Every worker left is one whose clock refused the token (the
        // others gone meanwhile): the drift is the cause, said now -- not
        // after waiting for some new worker to join.
        if drift.started() && !membership.any_usable_outside(&[&drift.workers]) {
            return Err(drift.take_error().unwrap_or_else(|| {
                ClusterError::NoPeers("every worker refused this request's session".into())
            }));
        }
        // After a refusal, any other free worker is taken before one that
        // refused as busy, and a drifted one is never asked again.
        let lease = if busy.started() || drift.started() {
            match membership
                .acquire_until(None, &busy.refused, &drift.workers)
                .await
            {
                Ok(lease) => lease,
                // Only drifted workers left (no busy refusal): the drift is
                // the cause, with its remedy.
                Err(e) => {
                    return Err(match drift.take_error() {
                        Some(drift) if !busy.started() => drift,
                        _ => e,
                    });
                }
            }
        } else {
            membership.acquire().await?
        };
        // About to re-ask a worker that refused as busy: the owed pause is
        // taken with its slot RELEASED (another request here may take it
        // meanwhile), then the request leases again.
        if let Some(pause) = busy.owed_before(&lease.peer.address) {
            drop(lease);
            let jitter = 0.75 + 0.5 * rand::random::<f64>();
            tokio::time::sleep(pause.mul_f64(jitter)).await;
            continue;
        }
        // (A copy per attempt: tonic consumes the message. Even a long
        // prompt is a few hundred KB, against an RPC and a back-off.)
        let err = match lease.peer.transport.generate(request.clone()).await {
            Ok(stream) => return Ok((lease, stream)),
            Err(e) => e,
        };
        let mut refused_busy = false;
        let mut refused_drift = false;
        let mut reverify = false;
        let retry = match &err {
            // A genuine token the worker's clock no longer accepts: the
            // clocks drifted. Not the worker's fault alone (the GATEWAY's
            // clock may be the one off -- then every worker says this), so
            // nobody is dropped from the table; the request moves on to
            // another worker (a failed attempt: when every worker says it,
            // the request fails with the fix -- resync the clocks).
            ClusterError::Status(s) if crate::distributed::shard_auth::is_stale(s) => {
                tracing::warn!(
                    "cluster: {}",
                    crate::distributed::shard_auth::clock_drift_message(
                        &format!("worker {}", lease.peer.address),
                        s.message()
                    )
                );
                drift.refused_by(&lease.peer.address, s);
                budget.get_or_insert_with(|| tokio::time::Instant::now() + BUSY_RETRY_BUDGET);
                refused_drift = true;
                true
            }
            // Restarted (new instance id) or re-keyed: challenge it again.
            // The first such refusal from a worker is the expected way back
            // (its cached session went stale), not a failure of the request:
            // several workers restarted together must not use up its
            // attempts before any is re-verified.
            ClusterError::Status(s) if s.code() == tonic::Code::Unauthenticated => {
                lease.invalidate();
                reverify = reverified.insert(lease.peer.address.clone());
                true
            }
            // Busy with another gateway's request: give it a moment rather
            // than burning every attempt within milliseconds.
            ClusterError::Status(s)
                if s.code() == tonic::Code::ResourceExhausted
                    && s.metadata()
                        .get(super::worker::WORKER_BUSY_METADATA)
                        .is_some() =>
            {
                busy.refused_by(&lease.peer.address);
                budget.get_or_insert_with(|| tokio::time::Instant::now() + BUSY_RETRY_BUDGET);
                // Free workers not yet verified are challenged now, in the
                // background, so they can serve once the back-off ends.
                membership.challenge_free_unverified(&busy.refused);
                refused_busy = true;
                true
            }
            ClusterError::Status(s) if s.code() == tonic::Code::Unavailable => {
                lease.evict();
                true
            }
            ClusterError::Transport(_) => {
                lease.evict();
                true
            }
            _ => false,
        };
        if refused_busy {
            // (The budget is judged at the top of the loop.)
            tracing::debug!("cluster: worker {} busy; retrying", lease.peer.address);
        } else if reverify {
            tracing::debug!(
                "cluster: worker {}'s session is stale (it restarted?); re-verifying it",
                lease.peer.address
            );
        } else if refused_drift {
            // Not a failure of the request (its own bound is the drift
            // deadline): every other worker is tried -- it fails, with the
            // clock remedy, once no other worker could serve (the rest are
            // drifted too, or backing off), or the deadline passed.
            if !membership.any_usable_outside(&[&drift.workers]) {
                return Err(err);
            }
        } else {
            attempt += 1;
            tracing::warn!(
                "cluster: worker {} could not start a generation: {err}",
                lease.peer.address
            );
            if !retry || attempt >= MAX_ATTEMPTS {
                return Err(err);
            }
        }
        drop(lease);
    }
}

/// One request's workers whose clock refused its token as not current (see
/// [`start_generation`]): never asked again for it -- another worker serves
/// it -- and the last refusal kept to report should the request run out of
/// workers by it.
#[derive(Default)]
struct Drift {
    workers: std::collections::HashSet<String>,
    last: Option<ClusterError>,
}

impl Drift {
    /// Whether any worker refused as drifted.
    fn started(&self) -> bool {
        !self.workers.is_empty()
    }

    /// The worker at `address` refused this request's token as not current.
    fn refused_by(&mut self, address: &str, status: &tonic::Status) {
        self.workers.insert(address.to_string());
        self.last = Some(ClusterError::Status(status.clone()));
    }

    /// The last drift refusal, to report (once).
    fn take_error(&mut self) -> Option<ClusterError> {
        self.last.take()
    }
}

/// One request's back-off from workers refusing it as busy (see
/// [`start_generation`]): ONE place pauses -- before asking again a worker
/// that already refused, with its slot released -- so a free worker is tried
/// at once and a busy one is never re-asked without a pause (no unpaced spin
/// between busy workers). The time it all gets is the request's one refusal
/// budget (see `start_generation`).
#[derive(Default)]
struct BusyBackoff {
    /// Busy refusals so far (the pause grows with them).
    retries: u32,
    /// The workers that refused this request as busy: never counted idle
    /// again (their free local slot says nothing about their other work).
    refused: std::collections::HashSet<String>,
    /// The pause owed since the last refusal, taken only if a worker that
    /// refused is asked again.
    pending: Option<std::time::Duration>,
}

impl BusyBackoff {
    /// Whether a busy refusal has happened.
    fn started(&self) -> bool {
        self.retries > 0
    }

    /// The worker at `address` refused as busy.
    fn refused_by(&mut self, address: &str) {
        self.retries += 1;
        self.refused.insert(address.to_string());
        self.pending = Some((BUSY_RETRY_DELAY * self.retries).min(BUSY_RETRY_DELAY_MAX));
    }

    /// The pause owed before asking the worker at `address`, if it already
    /// refused this request (taken: the next ask of it goes ahead). The ONE
    /// place a busy request pauses (see `start_generation`).
    fn owed_before(&mut self, address: &str) -> Option<std::time::Duration> {
        if self.refused.contains(address) {
            self.pending.take()
        } else {
            None
        }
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
    use crate::cluster::config::{ClusterSection, Mode, Role, test_secret};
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
        let svc =
            WorkerService::load(path, Some(64), "tiny-qwen4exp", false, test_secret()).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("loopback bind for the worker must succeed");
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            crate::distributed::transport::server()
                .add_service(proto::peer_server::PeerServer::new(svc))
                .serve_with_incoming(crate::distributed::transport::incoming(listener))
                .await
                .unwrap();
        });
        addr.to_string()
    }

    fn seed_cfg(addr: &str) -> ClusterSection {
        ClusterSection {
            role: Role::Gateway,
            mode: Mode::Replica,
            secret: test_secret(),
            seeds: vec![addr.to_string()],
            peer_port: 0,
            discovery: Default::default(),
            verify_peer_address: true,
            bind: "127.0.0.1".into(),
            bind_set: true,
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

    #[test]
    fn a_worker_role_cannot_build_a_router() {
        let (_dir, path) = tiny_qwen4exp_model();
        let tokenizer = tokenizer_of(&path);
        let chat = chat_setup_of(&path, &tokenizer);
        let cfg = ClusterSection {
            role: Role::Worker,
            mode: Mode::Replica,
            secret: test_secret(),
            seeds: vec!["127.0.0.1:1".to_string()],
            peer_port: 0,
            discovery: Default::default(),
            verify_peer_address: true,
            bind: "127.0.0.1".into(),
            bind_set: true,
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

    /// Workers can join, so a gateway with no seeds is valid.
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
        assert_eq!(router.membership().len(), 2);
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
            assert_eq!(router.membership().len(), 2, "{seeds:?}");
        }
    }

    #[test]
    fn a_gateway_without_seeds_builds() {
        let (_dir, path) = tiny_qwen4exp_model();
        let tokenizer = tokenizer_of(&path);
        let chat = chat_setup_of(&path, &tokenizer);
        let mut cfg = seed_cfg("127.0.0.1:1");
        cfg.seeds.clear();
        let router = Router::new(cfg, tokenizer, template_of(&path), chat).unwrap();
        assert_eq!(router.membership().len(), 0);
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

    /// A worker still finishing a generation (busy) is waited for, beyond
    /// the failure retry limit.
    #[tokio::test]
    async fn busy_refusals_are_waited_out_not_counted_as_failures() {
        use crate::cluster::config::test_secret;
        use crate::cluster::membership::test_support::{FakeWorker, spawn};
        use crate::cluster::membership::{Membership, Origin, PeerEntry};

        let worker = FakeWorker::new(test_secret(), "w-1");
        worker
            .busy_refusals
            .store(5, std::sync::atomic::Ordering::SeqCst);
        let refusals = worker.busy_refusals.clone();
        let addr = spawn(worker).await;
        let m = Membership::new(test_secret(), true);
        m.add_seed(PeerEntry::connect(&addr, Origin::Seed).unwrap());
        let started = tokio::time::timeout(
            std::time::Duration::from_secs(20),
            super::start_generation(&m, proto::GenerateRequest::default()),
        )
        .await
        .expect("busy retries must not hang");
        assert!(
            started.is_ok(),
            "five busy refusals then success: {started:?}"
        );
        assert_eq!(refusals.load(std::sync::atomic::Ordering::SeqCst), 0);
    }

    /// An unmarked `ResourceExhausted` (an over-size message) is not a busy
    /// worker: it fails at once instead of being retried for 30 s.
    #[tokio::test]
    async fn an_unmarked_resource_exhausted_is_not_retried() {
        use crate::cluster::config::test_secret;
        use crate::cluster::membership::test_support::{FakeWorker, spawn};
        use crate::cluster::membership::{Membership, Origin, PeerEntry};

        let worker = FakeWorker::new(test_secret(), "w-1");
        worker
            .plain_exhausted
            .store(5, std::sync::atomic::Ordering::SeqCst);
        let left = worker.plain_exhausted.clone();
        let addr = spawn(worker).await;
        let m = Membership::new(test_secret(), true);
        m.add_seed(PeerEntry::connect(&addr, Origin::Seed).unwrap());
        let started = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            super::start_generation(&m, proto::GenerateRequest::default()),
        )
        .await
        .expect("must fail fast, not retry");
        assert!(started.is_err());
        assert_eq!(
            left.load(std::sync::atomic::Ordering::SeqCst),
            4,
            "exactly one attempt"
        );
    }

    /// Two workers busy elsewhere (another gateway's request) -- their
    /// LOCAL slots free -- are not tried back to back without a pause:
    /// once both have refused, each retry backs off.
    #[tokio::test]
    async fn workers_busy_elsewhere_are_not_retried_in_a_spin() {
        use crate::cluster::config::test_secret;
        use crate::cluster::membership::test_support::{FakeWorker, spawn};
        use crate::cluster::membership::{Membership, Origin, PeerEntry};

        let m = Membership::new(test_secret(), true);
        let mut lefts = Vec::new();
        for id in ["w-a", "w-b"] {
            let worker = FakeWorker::new(test_secret(), id);
            worker
                .busy_refusals
                .store(1_000_000, std::sync::atomic::Ordering::SeqCst);
            lefts.push(worker.busy_refusals.clone());
            let addr = spawn(worker).await;
            m.add_seed(PeerEntry::connect(&addr, Origin::Seed).unwrap());
        }
        // Still retrying (within its 30 s budget) after two seconds.
        let outcome = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            super::start_generation(&m, proto::GenerateRequest::default()),
        )
        .await;
        assert!(outcome.is_err(), "still within the busy budget");
        let tries: usize = lefts
            .iter()
            .map(|l| 1_000_000 - l.load(std::sync::atomic::Ordering::SeqCst))
            .sum();
        // Paused 250 ms, 500 ms, 750 ms, ... after both refused: a handful
        // of tries, not hundreds.
        assert!(tries <= 8, "{tries} Generate calls in 2 s: a spin");
    }

    /// A worker whose clock is off (it refuses the token as not current)
    /// does not fail the request: another worker serves it.
    #[tokio::test]
    async fn a_drifted_worker_hands_the_request_to_another() {
        use crate::cluster::config::test_secret;
        use crate::cluster::membership::test_support::{FakeWorker, spawn};
        use crate::cluster::membership::{Membership, Origin, PeerEntry};

        let m = Membership::new(test_secret(), true);
        // Three of four workers' clocks are off: more drift refusals than
        // the failure budget, yet the one good worker serves every request.
        let mut counters = Vec::new();
        for i in 0..3 {
            let drifted = FakeWorker::new(test_secret(), &format!("w-off-{i}"));
            drifted
                .stale_refusals
                .store(1_000, std::sync::atomic::Ordering::SeqCst);
            counters.push(drifted.stale_refusals.clone());
            let off = spawn(drifted).await;
            m.add_seed(PeerEntry::connect(&off, Origin::Seed).unwrap());
        }
        let ok = spawn(FakeWorker::new(test_secret(), "w-ok")).await;
        m.add_seed(PeerEntry::connect(&ok, Origin::Seed).unwrap());
        for _ in 0..4 {
            let (lease, _) = tokio::time::timeout(
                std::time::Duration::from_secs(10),
                super::start_generation(&m, proto::GenerateRequest::default()),
            )
            .await
            .expect("no hang")
            .expect("served by the other worker");
            assert_eq!(lease.peer.address, ok);
        }
        assert!(
            counters
                .iter()
                .any(|c| c.load(std::sync::atomic::Ordering::SeqCst) < 1_000),
            "a drifted worker was asked"
        );
    }

    /// With no other worker able to serve (the only other one is down and
    /// backing off), a drifted worker's refusal fails the request at once,
    /// with the clock remedy -- not after re-asking it for the whole budget.
    #[tokio::test]
    async fn a_lone_drifted_worker_fails_fast() {
        use crate::cluster::config::test_secret;
        use crate::cluster::membership::test_support::{FakeWorker, spawn};
        use crate::cluster::membership::{Membership, Origin, PeerEntry};

        let m = Membership::new(test_secret(), true);
        let drifted = FakeWorker::new(test_secret(), "w-off");
        drifted
            .stale_refusals
            .store(1_000, std::sync::atomic::Ordering::SeqCst);
        let refusals = drifted.stale_refusals.clone();
        let off = spawn(drifted).await;
        m.add_seed(PeerEntry::connect(&off, Origin::Seed).unwrap());
        let dead = {
            let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            l.local_addr().unwrap().to_string()
        };
        m.add_seed(PeerEntry::connect(&dead, Origin::Seed).unwrap());
        let started = std::time::Instant::now();
        let err = tokio::time::timeout(
            std::time::Duration::from_secs(20),
            super::start_generation(&m, proto::GenerateRequest::default()),
        )
        .await
        .expect("no hang")
        .expect_err("only a drifted worker can serve");
        assert!(
            started.elapsed() < std::time::Duration::from_secs(10),
            "failed after {:?}",
            started.elapsed()
        );
        assert!(err.to_string().contains("not current"), "{err}");
        let asked = 1_000 - refusals.load(std::sync::atomic::Ordering::SeqCst);
        assert!(asked <= 3, "the drifted worker was asked {asked} times");
    }

    /// A busy worker re-asked past the budget does not keep the request
    /// alive just because a clock-drifted worker (never leased for it again)
    /// sits idle: it fails at the budget, not when the busy one frees.
    #[tokio::test]
    async fn an_idle_drifted_worker_does_not_extend_the_busy_budget() {
        use crate::cluster::config::test_secret;
        use crate::cluster::membership::test_support::{FakeWorker, spawn};
        use crate::cluster::membership::{Membership, Origin, PeerEntry};

        let m = Membership::new(test_secret(), true);
        let drifted = FakeWorker::new(test_secret(), "w-off");
        drifted
            .stale_refusals
            .store(1_000_000, std::sync::atomic::Ordering::SeqCst);
        let busy = FakeWorker::new(test_secret(), "w-busy");
        busy.busy_refusals
            .store(1_000_000, std::sync::atomic::Ordering::SeqCst);
        let off = spawn(drifted).await;
        let elsewhere = spawn(busy).await;
        m.add_seed(PeerEntry::connect(&off, Origin::Seed).unwrap());
        m.add_seed(PeerEntry::connect(&elsewhere, Origin::Seed).unwrap());
        let started = std::time::Instant::now();
        let outcome = tokio::time::timeout(
            super::BUSY_RETRY_BUDGET * 3,
            super::start_generation(&m, proto::GenerateRequest::default()),
        )
        .await
        .expect("ends at its budget, not when the busy worker frees");
        assert!(outcome.is_err());
        assert!(
            started.elapsed() < super::BUSY_RETRY_BUDGET * 2,
            "took {:?}",
            started.elapsed()
        );
    }

    /// A worker that refused as busy (it frees on ANOTHER gateway's
    /// schedule) is asked again even while every other worker stays leased
    /// here -- the request is served by it, not failed at the budget.
    #[tokio::test]
    async fn a_busy_worker_that_frees_is_asked_again_while_others_are_leased() {
        use crate::cluster::config::test_secret;
        use crate::cluster::membership::test_support::{FakeWorker, spawn};
        use crate::cluster::membership::{Membership, Origin, PeerEntry};

        let m = Membership::new(test_secret(), true);
        let elsewhere = FakeWorker::new(test_secret(), "w-elsewhere");
        elsewhere
            .busy_refusals
            .store(2, std::sync::atomic::Ordering::SeqCst);
        let first = spawn(elsewhere).await;
        let second = spawn(FakeWorker::new(test_secret(), "w-local")).await;
        m.add_seed(PeerEntry::connect(&first, Origin::Seed).unwrap());
        m.add_seed(PeerEntry::connect(&second, Origin::Seed).unwrap());
        // Verify both, then keep the second leased (a long local generation).
        let a = m.acquire().await.unwrap();
        let b = m.acquire().await.unwrap();
        let (local, other) = if b.peer.address == second {
            (b, a)
        } else {
            (a, b)
        };
        drop(other);
        let started = std::time::Instant::now();
        let (lease, _) = tokio::time::timeout(
            super::BUSY_RETRY_BUDGET * 2,
            super::start_generation(&m, proto::GenerateRequest::default()),
        )
        .await
        .expect("no hang")
        .expect("served once the busy worker frees");
        assert_eq!(lease.peer.address, first);
        assert!(
            started.elapsed() < super::BUSY_RETRY_BUDGET,
            "took {:?}",
            started.elapsed()
        );
        drop(local);
    }

    /// A clock-drifted worker's refusal does not cap the wait for a worker
    /// this gateway's own requests are using: once that one frees -- past
    /// the refusal budget -- it serves the request (no 502 for a drift).
    #[tokio::test]
    async fn a_drift_refusal_does_not_cut_short_a_wait_for_a_leased_worker() {
        use crate::cluster::config::test_secret;
        use crate::cluster::membership::test_support::{FakeWorker, spawn};
        use crate::cluster::membership::{Membership, Origin, PeerEntry};

        let m = Membership::new(test_secret(), true);
        let drifted = FakeWorker::new(test_secret(), "w-off");
        drifted
            .stale_refusals
            .store(1_000_000, std::sync::atomic::Ordering::SeqCst);
        let off = spawn(drifted).await;
        let local = spawn(FakeWorker::new(test_secret(), "w-local")).await;
        m.add_seed(PeerEntry::connect(&off, Origin::Seed).unwrap());
        m.add_seed(PeerEntry::connect(&local, Origin::Seed).unwrap());
        let a = m.acquire().await.unwrap();
        let b = m.acquire().await.unwrap();
        let (held, other) = if b.peer.address == local {
            (b, a)
        } else {
            (a, b)
        };
        drop(other);
        // The local worker stays leased past the whole refusal budget.
        let release = tokio::spawn(async move {
            tokio::time::sleep(super::BUSY_RETRY_BUDGET + std::time::Duration::from_secs(1)).await;
            drop(held);
        });
        let (lease, _) = tokio::time::timeout(
            super::BUSY_RETRY_BUDGET * 3,
            super::start_generation(&m, proto::GenerateRequest::default()),
        )
        .await
        .expect("no hang")
        .expect("served by the leased worker once it frees");
        assert_eq!(lease.peer.address, local);
        release.await.unwrap();
    }
}
