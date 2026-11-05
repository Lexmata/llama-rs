//! Gateway discovery: workers find their gateway over mDNS when they can and
//! by IP when they cannot, and join it through an authenticated handshake.
//!
//! The **gateway** serves `Gateway.Join` on `[cluster.discovery] join_port`
//! and (unless `mdns = false`) advertises it as a
//! [`crate::distributed::discovery::SERVICE_TYPE`] record with TXT `role =
//! gateway`, `cluster = <name>`, `proto = <peer protocol>` and a random `id`.
//!
//! A **worker** browses for gateways of its discovery name and joins each
//! one it finds; with `gateway = "HOST[:PORT]"` it joins that address by IP,
//! immediately without mDNS or after `mdns_wait_secs` when mDNS has found no
//! gateway. It re-joins every [`REJOIN_INTERVAL`], which keeps it alive in
//! the gateway's table and gets it back into a restarted gateway.
//!
//! Joining never trusts the network ([`super::auth`]):
//!
//! 1. The worker sends its peer port, instance id, a fresh nonce and a
//!    claim: an HMAC over all of it under the cluster secret. The gateway
//!    checks the claim before anything else -- a Join without it costs the
//!    gateway one HMAC and nothing more. A member's re-join is then a table
//!    lookup.
//! 2. The gateway dials the worker back (at the IP the Join came from, or the
//!    worker's `advertise_host`) and runs the `Hello` challenge. A worker
//!    whose proof does not verify under the cluster secret, or that answers
//!    from an address other than the one dialed, is refused.
//! 3. On admission the gateway returns an HMAC over the worker's nonce, so
//!    the worker can tell a gateway of its own cluster from a stranger
//!    answering the same mDNS service name; an address that fails is
//!    quarantined for a bounded time ([`IMPOSTOR_QUARANTINE`]).
//!
//! mDNS is link-local multicast: it only reaches the same broadcast domain.
//! Across subnets, give workers `gateway = ...` or list them as seeds.

use std::collections::{HashMap, HashSet};
use std::net::{IpAddr, SocketAddr};
use std::sync::Arc;
use std::time::Duration;

use futures::StreamExt;
use mdns_sd::{ServiceDaemon, ServiceEvent};
use tonic::{Request, Response, Status};

use crate::distributed::discovery as dd;
use crate::distributed::discovery::{DaemonGuard, Events};
use crate::distributed::join_auth;
use crate::distributed::secret::{ReplayGuard, now_ms};

use super::auth;
use super::config::{PeerDiscovery, Secret};
use super::membership::{Membership, PeerEntry};
use super::proto::gateway_client::GatewayClient;
use super::proto::gateway_server::{Gateway, GatewayServer};
use super::proto::{PeerJoinRequest, PeerJoinResponse};
use super::transport::ClusterError;

/// How often a worker re-joins each gateway it knows.
pub const REJOIN_INTERVAL: Duration = Duration::from_secs(10);

/// A worker refused, as the worker sees it. The detail (which could map the
/// gateway's network for an unauthenticated caller) stays in the gateway log.
const VERIFY_REFUSED: &str =
    "the worker could not be verified with the cluster secret; see the gateway log";

/// How long a worker ignores a gateway address that failed to prove the
/// secret. Bounded, so a spoofed mDNS record cannot shut a worker out for good.
const IMPOSTOR_QUARANTINE: Duration = Duration::from_secs(300);

/// Addresses remembered per mDNS gateway, newest first.
const MAX_GATEWAY_ADDRESSES: usize = 8;

/// The gateway's Join handler.
struct JoinService {
    cluster: String,
    /// This gateway's per-run id, advertised and returned (proven) in Joins.
    gateway_id: String,
    membership: Arc<Membership>,
    in_progress: Arc<tokio::sync::Semaphore>,
    per_source: Arc<std::sync::Mutex<HashMap<IpAddr, usize>>>,
    resolvers: Arc<tokio::sync::Semaphore>,
    /// Each verified claim is acted on once (see [`ReplayGuard`]).
    replay: Arc<ReplayGuard>,
}

/// One Join challenge in flight from a source IP; releases its count on drop.
/// Longest instance id accepted in a Join (a UUID is 36 characters).
const MAX_UUID_LEN: usize = 64;

use join_auth::{MAX_CONCURRENT_JOINS, MAX_CONCURRENT_RESOLVES};
#[cfg(test)]
use join_auth::{MAX_JOINS_PER_SOURCE, SourceSlot};

/// The dial-back address when it needs no name resolution (no
/// `advertise_host`, or an IP literal); `Ok(None)` for a host name.
fn literal_dial_back(
    peer: Option<SocketAddr>,
    advertise_host: &str,
    port: u32,
) -> Result<Option<SocketAddr>, Status> {
    let address = dd::dial_back_address(peer, advertise_host, port)?;
    Ok(address.parse::<SocketAddr>().ok().map(dd::canonical_socket))
}

/// Resolve a host-name `advertise_host` once to the IP literal that is then
/// both dialed and compared by the relay check -- a name that resolves
/// differently on a second lookup cannot slip a relay through. Failures are
/// reported identically, so a caller learns nothing about the lookup.
async fn resolve_dial_back(
    peer: Option<SocketAddr>,
    advertise_host: &str,
    port: u32,
    resolvers: &Arc<tokio::sync::Semaphore>,
) -> Result<SocketAddr, Status> {
    let address = dd::dial_back_address(peer, advertise_host, port)?;
    join_auth::resolve_bounded(&address, resolvers)
        .await
        .map_err(|e| match e {
            join_auth::ResolveFailure::Busy => {
                Status::resource_exhausted("too many joins in progress; retry shortly")
            }
            join_auth::ResolveFailure::Unresolved => {
                Status::invalid_argument("advertise_host could not be resolved")
            }
        })
}

impl JoinService {
    fn refuse(message: impl Into<String>) -> Response<PeerJoinResponse> {
        Response::new(PeerJoinResponse {
            accepted: false,
            message: message.into(),
            gateway_nonce: Vec::new(),
            proof: Vec::new(),
            gateway_id: String::new(),
        })
    }
}

#[tonic::async_trait]
impl Gateway for JoinService {
    async fn join(
        &self,
        request: Request<PeerJoinRequest>,
    ) -> Result<Response<PeerJoinResponse>, Status> {
        let peer = request.remote_addr();
        let local = request.local_addr();
        let req = request.into_inner();
        let Some(source) = peer.map(|p| crate::cluster::membership::canonical_ip(p.ip())) else {
            return Err(Status::failed_precondition("join has no peer address"));
        };
        // Malformed: refused exactly like a join without a valid claim (as
        // the pipeline root does), before any work.
        if !join_auth::join_well_formed(
            &req.worker_nonce,
            &[
                (&req.instance_uuid, MAX_UUID_LEN),
                (&req.cluster, join_auth::MAX_NAME_LEN),
                (&req.advertise_host, join_auth::MAX_HOST_LEN),
                (&req.gateway_address, join_auth::MAX_HOST_LEN),
            ],
        ) {
            tracing::debug!("cluster: malformed join from {source}");
            return Ok(Self::refuse(VERIFY_REFUSED));
        }
        // Before any work at all: the joiner must hold the secret. A host
        // without it cannot hold a slot, trigger a lookup or a dial, or touch
        // a member's entry. Logged at debug: a flood must not flood the log.
        let expected = auth::join_claim(
            self.membership.secret(),
            &auth::JoinClaim {
                cluster: &req.cluster,
                worker_nonce: &req.worker_nonce,
                worker_uuid: &req.instance_uuid,
                peer_port: req.peer_port,
                advertise_host: &req.advertise_host,
                issued_at_ms: req.issued_at_ms,
                gateway_address: &req.gateway_address,
                peer_protocol_version: req.peer_protocol_version,
            },
        );
        if !auth::tags_match(&expected, &req.claim) {
            tracing::debug!("cluster: join from {source} without a valid claim");
            return Ok(Self::refuse(VERIFY_REFUSED));
        }
        // Made for THIS gateway (a claim a worker sent to some other, fake,
        // gateway is useless here), and used once, while fresh: the gate both
        // Join services share (see `join_auth`).
        let gate = join_auth::ClaimGate {
            replay: &self.replay,
            verify: self.membership.verifies_addresses(),
            claimed: &req.gateway_address,
            local,
            advertise_host: &req.advertise_host,
            nonce: &req.worker_nonce,
            issued_at_ms: req.issued_at_ms,
            service: "gateway",
            verify_setting: "verify_peer_address",
            advertise_flag: "--cluster-advertise-host HOST (or [cluster.discovery] advertise_host)",
        };
        match join_auth::gate_claim(&gate, &source.to_string()) {
            Ok(()) => {}
            Err(join_auth::GateRefusal::Unverified) => {
                return Ok(Self::refuse(VERIFY_REFUSED));
            }
            Err(join_auth::GateRefusal::Proven(message)) => {
                return Ok(self.refuse_proven(&req, message));
            }
            Err(join_auth::GateRefusal::Busy) => {
                return Err(Status::resource_exhausted(
                    "too many joins in progress; retry shortly",
                ));
            }
        }

        // Only now, to a joiner that proved the secret: what this gateway
        // serves (nothing about it leaks to anyone else).
        if req.peer_protocol_version != super::PEER_PROTOCOL_VERSION {
            return Ok(self.refuse_proven(
                &req,
                format!(
                    "peer protocol mismatch: worker {}, gateway {}",
                    req.peer_protocol_version,
                    super::PEER_PROTOCOL_VERSION
                ),
            ));
        }
        if req.cluster != self.cluster {
            return Ok(self.refuse_proven(
                &req,
                format!(
                    "this gateway serves cluster '{}', not '{}'",
                    self.cluster, req.cluster
                ),
            ));
        }

        // A live member's periodic re-join: no slot, no lookup, no dial.
        // A verified claim this gateway cannot dial back (a bad port or
        // host): refused in the gateway's proven word, as the pipeline root
        // does -- not as a bare status the worker takes for a transport
        // error.
        let literal = match literal_dial_back(peer, &req.advertise_host, req.peer_port) {
            Ok(literal) => literal,
            Err(status) => return Ok(self.refuse_proven(&req, status.message().to_string())),
        };
        let spelling = literal
            .is_none()
            .then(|| format!("{}:{}", req.advertise_host, req.peer_port));
        // A host NAME is resolved first: a member is refreshed only while its
        // name still reaches the address its entry dials (one whose name now
        // points elsewhere is verified and admitted there, not kept alive at
        // the old one). Not resolved right now (a hiccup, the resolvers
        // busy): matched by its name, as before, rather than refused.
        // (Looked up only for a member known under that name: a lookup
        // before the per-source join limit is for re-joins alone -- anything
        // else takes its slot first, below.)
        let literal_text = match literal {
            Some(a) => Some(a.to_string()),
            None if spelling
                .as_deref()
                .is_some_and(|s| self.membership.knows_spelling(s, &req.instance_uuid)) =>
            {
                resolve_dial_back(peer, &req.advertise_host, req.peer_port, &self.resolvers)
                    .await
                    .ok()
                    .map(|a| a.to_string())
            }
            None => None,
        };
        if self.membership.refresh(
            literal_text.as_deref(),
            spelling.as_deref(),
            &req.instance_uuid,
            source,
        ) {
            return Ok(self.accept(&req));
        }

        let _slots = join_auth::take_join_slots(&self.per_source, &self.in_progress, Some(source))?;
        let address = match literal_text {
            Some(a) => a,
            None => {
                match resolve_dial_back(peer, &req.advertise_host, req.peer_port, &self.resolvers)
                    .await
                {
                    Ok(literal) => literal.to_string(),
                    // Busy: retry shortly (no verdict on this worker).
                    Err(status) if status.code() == tonic::Code::ResourceExhausted => {
                        return Err(status);
                    }
                    Err(status) => {
                        return Ok(self.refuse_proven(&req, status.message().to_string()));
                    }
                }
            }
        };
        // An address that makes no endpoint: refused in the gateway's proven
        // word, like every other refusal of a verified claim.
        let entry = match PeerEntry::connect_joined(&address, source, spelling) {
            Ok(entry) => entry,
            Err(e) => return Ok(self.refuse_proven(&req, e.to_string())),
        };
        match self.membership.verify(&entry).await {
            Ok(uuid) if uuid == req.instance_uuid => {
                self.membership.admit(entry);
                tracing::info!(
                    "cluster: worker {address} ({uuid}) joined cluster '{}'",
                    self.cluster
                );
            }
            Ok(uuid) => {
                tracing::warn!(
                    "cluster: refused join from {source}: {address} is {uuid}, not the \
                     claimed {}",
                    req.instance_uuid
                );
                return Ok(self.refuse_proven(&req, VERIFY_REFUSED));
            }
            Err(e) => {
                tracing::warn!("cluster: refused join from {source} for {address}: {e}");
                return Ok(self.refuse_proven(&req, VERIFY_REFUSED));
            }
        }
        Ok(self.accept(&req))
    }
}

impl JoinService {
    /// An acceptance carrying the gateway's proof over the worker's nonce.
    fn accept(&self, req: &PeerJoinRequest) -> Response<PeerJoinResponse> {
        self.proven(req, true, String::new())
    }

    /// A refusal of a claim that VERIFIED, proven like an acceptance, so
    /// the worker can tell the gateway's word from anyone's.
    fn refuse_proven(
        &self,
        req: &PeerJoinRequest,
        message: impl Into<String>,
    ) -> Response<PeerJoinResponse> {
        self.proven(req, false, message.into())
    }

    fn proven(
        &self,
        req: &PeerJoinRequest,
        accepted: bool,
        message: String,
    ) -> Response<PeerJoinResponse> {
        let gateway_nonce = auth::nonce();
        let proof = auth::join_proof(
            self.membership.secret(),
            &auth::JoinReply {
                // The cluster the WORKER named: what it verifies against
                // (so a "wrong cluster" refusal is proven too).
                cluster: &req.cluster,
                worker_nonce: &req.worker_nonce,
                gateway_nonce: &gateway_nonce,
                worker_uuid: &req.instance_uuid,
                gateway_id: &self.gateway_id,
                accepted,
                message: &message,
            },
        );
        Response::new(PeerJoinResponse {
            accepted,
            message,
            gateway_nonce: gateway_nonce.to_vec(),
            proof: proof.to_vec(),
            gateway_id: self.gateway_id.clone(),
        })
    }
}

/// A running gateway Join service and its mDNS record; dropping it stops
/// both.
pub struct GatewayDiscovery {
    /// The bound Join address (the port is real even when 0 was asked for).
    pub join_address: SocketAddr,
    /// This gateway's per-run id (advertised, and proven in Join replies).
    pub gateway_id: String,
    /// The mDNS daemon and the record it advertises.
    daemon: Option<(ServiceDaemon, String)>,
    server: tokio::task::JoinHandle<()>,
}

impl std::fmt::Debug for GatewayDiscovery {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GatewayDiscovery")
            .field("join_address", &self.join_address)
            .field("mdns", &self.daemon.is_some())
            .finish()
    }
}

impl Drop for GatewayDiscovery {
    fn drop(&mut self) {
        self.server.abort();
        // A goodbye, so workers drop the record now rather than at its TTL.
        if let Some((d, fullname)) = self.daemon.take() {
            dd::withdraw(d, &fullname);
        }
    }
}

/// Serve `Gateway.Join` on `host:cfg.join_port` for `membership` and, with
/// `cfg.mdns`, advertise it. An mDNS failure is logged, not fatal: workers
/// can still join by IP.
pub(crate) async fn start_gateway(
    membership: Arc<Membership>,
    cfg: &PeerDiscovery,
    host: &str,
) -> Result<GatewayDiscovery, ClusterError> {
    cfg.validate()?;
    let listener = crate::distributed::transport::bind_listener(host, cfg.join_port)
        .await
        .map_err(|e| ClusterError::InvalidAddress {
            addr: format!("{host}:{}", cfg.join_port),
            reason: format!("cannot bind the gateway join service: {e}"),
        })?;
    let join_address = listener
        .local_addr()
        .map_err(|e| ClusterError::InvalidAddress {
            addr: format!("{host}:{}", cfg.join_port),
            reason: e.to_string(),
        })?;
    let gateway_id = format!("{:016x}", rand::random::<u64>());
    let service = JoinService {
        cluster: cfg.name.clone(),
        gateway_id: gateway_id.clone(),
        membership,
        in_progress: Arc::new(tokio::sync::Semaphore::new(MAX_CONCURRENT_JOINS)),
        per_source: Arc::default(),
        resolvers: Arc::new(tokio::sync::Semaphore::new(MAX_CONCURRENT_RESOLVES)),
        replay: Arc::default(),
    };
    let server = tokio::spawn(async move {
        if let Err(e) = crate::distributed::transport::server()
            .add_service(GatewayServer::new(service))
            .serve_with_incoming(crate::distributed::transport::incoming(listener))
            .await
        {
            tracing::error!("cluster: gateway join service stopped: {e}");
        }
    });

    let daemon = if cfg.mdns {
        match dd::advertise(
            "gateway",
            &cfg.name,
            &gateway_id,
            &[("proto", super::PEER_PROTOCOL_VERSION.to_string())],
            join_address.port(),
            // `[cluster] bind` naming one address: advertise only it.
            Some(join_address.ip()).filter(|ip| !ip.is_unspecified()),
        ) {
            Ok((daemon, fullname)) => {
                tracing::info!("mDNS: advertising gateway {fullname}");
                Some((daemon, fullname))
            }
            Err(e) => {
                tracing::warn!(
                    "mDNS advertising failed ({e}); workers can still join by IP at \
                     port {}",
                    join_address.port()
                );
                None
            }
        }
    } else {
        None
    };

    Ok(GatewayDiscovery {
        join_address,
        gateway_id,
        daemon,
        server,
    })
}

/// What a worker tells the gateways it joins.
#[derive(Clone)]
pub(crate) struct WorkerIdentity {
    pub cluster: String,
    pub peer_port: u16,
    pub advertise_host: Option<String>,
    pub instance_uuid: String,
    pub secret: Secret,
}

/// Keeps a worker joining its gateways; dropping it stops.
pub struct WorkerJoiner {
    /// The join loop; it owns the mDNS daemon (see [`DaemonGuard`]).
    task: tokio::task::JoinHandle<()>,
}

impl std::fmt::Debug for WorkerJoiner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WorkerJoiner").finish_non_exhaustive()
    }
}

impl Drop for WorkerJoiner {
    fn drop(&mut self) {
        self.task.abort();
    }
}

/// Starts a fresh mDNS browse: a new daemon and its event stream.
type Rebrowse = Box<dyn Fn() -> Option<(Option<DaemonGuard>, Events)> + Send>;

/// Start joining gateways per `cfg`. `None` when the worker has neither mDNS
/// nor a gateway address: it only serves gateways that list it as a seed.
pub(crate) fn spawn_worker_joiner(
    me: WorkerIdentity,
    cfg: &PeerDiscovery,
) -> Result<Option<WorkerJoiner>, ClusterError> {
    cfg.validate()?;
    let fallback = cfg
        .gateway
        .as_deref()
        .map(|g| dd::normalize_join_address(g, cfg.join_port, "gateway"))
        .transpose()
        .map_err(|e| ClusterError::InvalidAddress {
            addr: cfg.gateway.clone().unwrap_or_default(),
            reason: e.to_string(),
        })?
        .map(|g| {
            // `join_port = 0` means "ephemeral" on a gateway; a worker cannot
            // dial port 0, so its gateway address must name the port.
            let link_local = g
                .parse::<SocketAddr>()
                .is_ok_and(|a| crate::distributed::transport::is_link_local(a.ip()));
            if link_local {
                // The gateway dials the worker back at its Join's source,
                // which would be link-local too, and a scope id cannot
                // travel in that address.
                return Err(ClusterError::InvalidAddress {
                    addr: g,
                    reason: "an IPv6 link-local gateway address cannot work (the dial-back \
                             loses its scope id); use a global or IPv4 address"
                        .into(),
                });
            }
            if g.rsplit_once(':').and_then(|(_, p)| p.parse::<u16>().ok()) == Some(0) {
                Err(ClusterError::InvalidAddress {
                    addr: g,
                    reason: "port 0: give the gateway's join port \
                             (HOST:PORT, or --cluster-join-port)"
                        .into(),
                })
            } else {
                Ok(g)
            }
        })
        .transpose()?;

    let (daemon, events) = if cfg.mdns {
        match dd::browse() {
            Ok((d, events)) => {
                tracing::info!(
                    "mDNS: worker looking for a gateway of cluster '{}'",
                    me.cluster
                );
                (Some(d), Some(events))
            }
            Err(e) if fallback.is_some() => {
                tracing::warn!("mDNS unavailable ({e}); joining the gateway by IP only");
                (None, None)
            }
            Err(e) => {
                return Err(ClusterError::InvalidAddress {
                    addr: "mDNS".into(),
                    reason: format!("{e}; set [cluster.discovery] gateway to join by IP"),
                });
            }
        }
    } else {
        (None, None)
    };

    if events.is_none() && fallback.is_none() {
        return Ok(None);
    }
    let wait = if events.is_some() {
        Duration::from_secs(cfg.mdns_wait_secs)
    } else {
        Duration::ZERO
    };
    let rebrowse: Option<Rebrowse> = daemon.is_some().then(|| {
        let warned = std::sync::atomic::AtomicBool::new(false);
        Box::new(move || {
            dd::browse()
                .map_err(|e| {
                    // Visible once at the default level; a persistent failure
                    // then stays at debug rather than repeating every minute.
                    if warned.swap(true, std::sync::atomic::Ordering::Relaxed) {
                        tracing::debug!("mDNS: fresh browse failed: {e}");
                    } else {
                        tracing::warn!("mDNS: fresh browse failed: {e}");
                    }
                })
                // A success re-arms the warning for the next outage.
                .inspect(|_| warned.store(false, std::sync::atomic::Ordering::Relaxed))
                .ok()
                .map(|(d, ev)| (Some(DaemonGuard(d)), ev.into_stream().boxed()))
        }) as Rebrowse
    });
    let task = tokio::spawn(worker_join_loop(
        me,
        events.map(|e| e.into_stream().boxed()),
        daemon.map(DaemonGuard),
        rebrowse,
        fallback,
        wait,
        LoopTiming::default(),
    ));
    Ok(Some(WorkerJoiner { task }))
}

/// Outcome of one Join that reached a gateway.
#[derive(Debug, Clone, PartialEq, Eq)]
enum JoinOutcome {
    Accepted,
    Refused(String),
    /// Accepted, but its proof does not verify: not our cluster's secret.
    Impostor,
}

async fn join_gateway(
    addr: &str,
    me: &WorkerIdentity,
    timeout: Duration,
) -> Result<JoinOutcome, ClusterError> {
    join_gateway_identified(addr, me, timeout)
        .await
        .map(|(outcome, _)| outcome)
}

/// [`join_gateway`], also returning the gateway's per-run id when it was
/// proven (an acceptance whose proof verified); empty otherwise.
async fn join_gateway_identified(
    addr: &str,
    me: &WorkerIdentity,
    timeout: Duration,
) -> Result<(JoinOutcome, String), ClusterError> {
    // Dial a literal, and sign for exactly it (see `gateway_address`).
    // Each address the name resolves to in turn (IPv4 first), until one
    // connects.
    let (target, channel) = dd::connect_first(addr).await.map_err(|e| match e {
        dd::ConnectFirstError::Address(e) => ClusterError::InvalidAddress {
            addr: addr.to_string(),
            reason: e.to_string(),
        },
        dd::ConnectFirstError::Unreachable(e) => ClusterError::Transport(e),
    })?;
    let target = target.to_string();
    let mut client = GatewayClient::new(channel);
    let worker_nonce = auth::nonce();
    let issued_at_ms = now_ms();
    let advertise_host = me.advertise_host.clone().unwrap_or_default();
    let claim = auth::join_claim(
        &me.secret,
        &auth::JoinClaim {
            cluster: &me.cluster,
            worker_nonce: &worker_nonce,
            worker_uuid: &me.instance_uuid,
            peer_port: u32::from(me.peer_port),
            advertise_host: &advertise_host,
            issued_at_ms,
            gateway_address: &target,
            peer_protocol_version: super::PEER_PROTOCOL_VERSION,
        },
    );
    let mut req = Request::new(PeerJoinRequest {
        peer_protocol_version: super::PEER_PROTOCOL_VERSION,
        cluster: me.cluster.clone(),
        peer_port: u32::from(me.peer_port),
        advertise_host,
        worker_nonce: worker_nonce.to_vec(),
        instance_uuid: me.instance_uuid.clone(),
        claim: claim.to_vec(),
        issued_at_ms,
        gateway_address: target,
    });
    // Covers the gateway dialing back and challenging this worker.
    req.set_timeout(timeout);
    let resp = tokio::time::timeout(timeout, client.join(req))
        .await
        .map_err(|_| {
            ClusterError::Status(Status::deadline_exceeded(format!(
                "no Join answer from {addr} within {timeout:?}"
            )))
        })??
        .into_inner();
    let expected = auth::join_proof(
        &me.secret,
        &auth::JoinReply {
            cluster: &me.cluster,
            worker_nonce: &worker_nonce,
            gateway_nonce: &resp.gateway_nonce,
            worker_uuid: &me.instance_uuid,
            gateway_id: &resp.gateway_id,
            accepted: resp.accepted,
            message: &resp.message,
        },
    );
    let proven =
        resp.gateway_nonce.len() == auth::NONCE_LEN && auth::tags_match(&expected, &resp.proof);
    match (resp.accepted, proven) {
        (true, true) => Ok((JoinOutcome::Accepted, resp.gateway_id)),
        (true, false) => Ok((JoinOutcome::Impostor, String::new())),
        // The gateway's own word: its reason is shown as it is.
        (false, true) => Ok((JoinOutcome::Refused(resp.message), String::new())),
        // Anyone's word (a claim that did not verify, or a host at this
        // address without the secret): shown quoted and cut short.
        (false, false) => Ok((
            JoinOutcome::Refused(dd::untrusted(&resp.message)),
            String::new(),
        )),
    }
}

/// Addresses other than the pinned one tried per round while one is pinned.
const MAX_EXTRA_PROBES: usize = 2;

/// Join timeout for an address that has accepted this worker before: covers
/// the gateway dialing back and challenging it.
const JOIN_TIMEOUT: Duration = Duration::from_secs(15);

/// Join timeout for an address that never has: short, so an address that
/// accepts TCP and then stalls costs little.
const PROBE_TIMEOUT: Duration = Duration::from_secs(5);

/// mDNS gateways a worker tracks at once; more records are ignored, so
/// forged ones cannot grow its state without bound.
const MAX_MDNS_GATEWAYS: usize = 16;

/// A gateway that has not accepted this worker for this long is forgotten
/// (it is tracked again when its record next resolves). Goodbye packets are
/// not trusted for this: anyone can forge one.
const GATEWAY_FORGET: Duration = Duration::from_secs(60);

/// Back-off for an address after a failed join: unreachable or stalled
/// addresses start here, doubling up to [`ADDR_BACKOFF_MAX`].
const ADDR_BACKOFF: Duration = Duration::from_secs(2);
const ADDR_BACKOFF_MAX: Duration = Duration::from_secs(60);

/// Records kept per gateway `id`. When full, a new record replaces a random
/// one that never led to an acceptance, so whichever records arrived first
/// cannot keep a later (real) one out.
const MAX_RECORDS_PER_GATEWAY: usize = 4;

/// A gateway's addresses: the one that last accepted this worker, pinned
/// first and never displaced, then each mDNS record's addresses, kept per
/// record (fullname) and bounded per record. A forged record reusing the
/// gateway's `id` -- before or after the first acceptance -- can add its own
/// addresses but cannot displace the real record's.
#[derive(Debug, Default)]
struct GatewayAddrs {
    pinned: Option<String>,
    records: Vec<(String, Vec<String>)>,
}

impl GatewayAddrs {
    /// Record `fullname`'s current addresses (a re-announce replaces that
    /// record's list; a record beyond [`MAX_RECORDS_PER_GATEWAY`] is ignored).
    /// `true` when this changed the addresses.
    fn learn(&mut self, fullname: &str, mut addresses: Vec<String>) -> bool {
        addresses.truncate(MAX_GATEWAY_ADDRESSES);
        if let Some((_, list)) = self.records.iter_mut().find(|(n, _)| n == fullname) {
            if *list == addresses {
                return false;
            }
            *list = addresses;
            true
        } else if self.records.len() < MAX_RECORDS_PER_GATEWAY {
            self.records.push((fullname.to_string(), addresses));
            true
        } else {
            // Full: replace a random record that never produced the
            // acceptance (the pinned one is kept), so records arriving first
            // -- forged ones reusing the public id -- cannot hold every slot.
            let replaceable: Vec<usize> = self
                .records
                .iter()
                .enumerate()
                .filter(|(_, (_, list))| self.pinned.as_ref().is_none_or(|p| !list.contains(p)))
                .map(|(i, _)| i)
                .collect();
            if replaceable.is_empty() {
                return false;
            }
            let victim = replaceable[rand::random_range(0..replaceable.len())];
            self.records[victim] = (fullname.to_string(), addresses);
            true
        }
    }

    /// Pinned first, then every record's addresses in arrival order.
    fn candidates(&self) -> Vec<String> {
        let mut out: Vec<String> = self.pinned.iter().cloned().collect();
        for (_, list) in &self.records {
            for addr in list {
                if !out.contains(addr) {
                    out.push(addr.clone());
                }
            }
        }
        out
    }
}

/// Why an address failed, which sets how long it is skipped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Failure {
    /// Unreachable, stalled or refused: exponential back-off.
    Transient,
    /// Accepted without proving the secret: [`IMPOSTOR_QUARANTINE`].
    Impostor,
}

/// Per-address back-off. Pure (times are passed in) so it is unit-testable.
#[derive(Debug, Default)]
struct AddrBackoff {
    /// address -> (eligible again at, current back-off)
    until: HashMap<String, (tokio::time::Instant, Duration)>,
}

impl AddrBackoff {
    fn eligible(&self, addr: &str, now: tokio::time::Instant) -> bool {
        self.until.get(addr).is_none_or(|(t, _)| *t <= now)
    }

    fn fail(&mut self, addr: &str, why: Failure, now: tokio::time::Instant) {
        let next = match why {
            Failure::Impostor => IMPOSTOR_QUARANTINE,
            Failure::Transient => self
                .until
                .get(addr)
                .map_or(ADDR_BACKOFF, |(_, d)| (*d * 2).min(ADDR_BACKOFF_MAX)),
        };
        self.until.insert(addr.to_string(), (now + next, next));
    }

    fn succeed(&mut self, addr: &str) {
        self.until.remove(addr);
    }

    /// The earliest moment any of `addrs` becomes eligible.
    fn next_eligible(&self, addrs: &[String]) -> Option<tokio::time::Instant> {
        addrs
            .iter()
            .filter_map(|a| self.until.get(a).map(|(t, _)| *t))
            .min()
    }
}

/// One mDNS-found gateway, joined by its own task.
struct GatewayHandle {
    addrs: Arc<std::sync::Mutex<GatewayAddrs>>,
    accepted: Arc<std::sync::atomic::AtomicBool>,
    /// Set once this gateway has ever accepted the worker; such a gateway is
    /// never evicted to make room for another record.
    ever_accepted: Arc<std::sync::atomic::AtomicBool>,
    /// The gateway run (id) this task last proved it joined -- from the
    /// gateway's own proof, so a forged record cannot set it.
    verified: Arc<std::sync::Mutex<Option<String>>>,
    created: tokio::time::Instant,
    wake: Arc<tokio::sync::Notify>,
    task: tokio::task::JoinHandle<()>,
}

/// A gateway tracked for this long without ever accepting may be evicted
/// when the table is full: one join round's worth, so it had its chance.
const EVICTABLE_AFTER: Duration = PROBE_TIMEOUT;

/// The id of the tracked gateway to evict for a new record: a random one of
/// those that never accepted and have had [`EVICTABLE_AFTER`] to do so.
/// Random, not oldest: a host flooding fresh records cannot keep the real
/// gateway's record from getting a slot by keeping every entry young.
fn evictable(
    gateways: &HashMap<String, GatewayHandle>,
    now: tokio::time::Instant,
) -> Option<String> {
    let candidates: Vec<&String> = gateways
        .iter()
        .filter(|(_, g)| {
            !g.ever_accepted.load(std::sync::atomic::Ordering::Relaxed)
                && now.duration_since(g.created) >= EVICTABLE_AFTER
        })
        .map(|(id, _)| id)
        .collect();
    if candidates.is_empty() {
        return None;
    }
    Some(candidates[rand::random_range(0..candidates.len())].clone())
}

impl Drop for GatewayHandle {
    fn drop(&mut self) {
        self.task.abort();
    }
}

/// Which gateway a [`gateway_task`] joins: its record's full name (for
/// logs) and the id it was tracked under.
struct GatewayIdent {
    name: String,
    id: String,
}

/// Keep joining one gateway: its addresses in order (pinned first), every
/// [`REJOIN_INTERVAL`] while accepted, sooner while not. Ends after
/// [`GATEWAY_FORGET`] without an acceptance.
async fn gateway_task(
    me: WorkerIdentity,
    ident: GatewayIdent,
    addrs: Arc<std::sync::Mutex<GatewayAddrs>>,
    accepted: Arc<std::sync::atomic::AtomicBool>,
    ever_accepted: Arc<std::sync::atomic::AtomicBool>,
    verified: Arc<std::sync::Mutex<Option<String>>>,
    wake: Arc<tokio::sync::Notify>,
) {
    use std::sync::atomic::Ordering;

    let GatewayIdent {
        name,
        id: record_id,
    } = ident;
    let mut backoff = AddrBackoff::default();
    let mut last: Option<JoinOutcome> = None;
    let mut last_error: Option<String> = None;
    let mut failing_since: Option<tokio::time::Instant> = None;
    loop {
        let (candidates, pinned) = {
            let a = crate::distributed::lock(&addrs);
            (a.candidates(), a.pinned.clone())
        };
        let now = tokio::time::Instant::now();
        let mut outcome: Option<JoinOutcome> = None;
        let eligible: Vec<String> = candidates
            .iter()
            .filter(|a| backoff.eligible(a, now))
            .cloned()
            .collect();
        // With an address that has worked pinned, a round tries it plus at
        // most MAX_EXTRA_PROBES others: a pinned blip must not turn into a
        // long walk through (possibly forged, stalling) addresses that
        // starves the re-join past the gateway's membership TTL.
        let mut extra_left = if pinned.is_some() {
            MAX_EXTRA_PROBES
        } else {
            usize::MAX
        };
        for addr in &eligible {
            let is_pinned = pinned.as_deref() == Some(addr.as_str());
            if !is_pinned {
                if extra_left == 0 {
                    break;
                }
                extra_left -= 1;
            }
            let timeout = if is_pinned {
                JOIN_TIMEOUT
            } else {
                PROBE_TIMEOUT
            };
            // The gateway run this task belongs to: the one it last proved,
            // else the id it was tracked under.
            let expected = crate::distributed::lock(&verified)
                .clone()
                .unwrap_or_else(|| record_id.clone());
            let result =
                join_gateway_identified(addr, &me, timeout)
                    .await
                    .map(|(outcome, gateway_id)| {
                        if outcome != JoinOutcome::Accepted || gateway_id.is_empty() {
                            return outcome;
                        }
                        if gateway_id != expected && !is_pinned {
                            // Another gateway of the cluster answers at this
                            // address (a shared bridge address, or one injected
                            // into this gateway's list): not ours. Only the
                            // pinned address may reveal a NEW run of our gateway
                            // (a restart).
                            return JoinOutcome::Refused(format!(
                                "answers as gateway {gateway_id}, not {expected}"
                            ));
                        }
                        *crate::distributed::lock(&verified) = Some(gateway_id);
                        outcome
                    });
            if is_pinned && !matches!(result, Ok(JoinOutcome::Accepted)) {
                // Not accepted where we were: the fallback task stops
                // deferring to this gateway at its next round.
                accepted.store(false, Ordering::Relaxed);
            }
            match result {
                Ok(JoinOutcome::Accepted) => {
                    backoff.succeed(addr);
                    crate::distributed::lock(&addrs).pinned = Some(addr.clone());
                    if last != Some(JoinOutcome::Accepted) {
                        log_outcome(addr, &JoinOutcome::Accepted, &format!("over mDNS ({name})"));
                    }
                    outcome = Some(JoinOutcome::Accepted);
                    break;
                }
                Ok(JoinOutcome::Impostor) => {
                    log_outcome(addr, &JoinOutcome::Impostor, &format!("over mDNS ({name})"));
                    backoff.fail(addr, Failure::Impostor, tokio::time::Instant::now());
                    if is_pinned {
                        crate::distributed::lock(&addrs).pinned = None;
                    }
                }
                Ok(JoinOutcome::Refused(reason)) => {
                    // Keep trying the other addresses: a refusal from one
                    // must not hide a working one.
                    if last.as_ref() != Some(&JoinOutcome::Refused(reason.clone())) {
                        tracing::warn!("gateway {addr} refused: {reason}");
                    }
                    // The pinned address is retried every round, not backed
                    // off: it is the one that has worked.
                    if !is_pinned {
                        backoff.fail(addr, Failure::Transient, tokio::time::Instant::now());
                    }
                    outcome.get_or_insert(JoinOutcome::Refused(reason));
                }
                Err(e) => {
                    log_join_error(addr, &e, &mut last_error);
                    if !is_pinned {
                        backoff.fail(addr, Failure::Transient, tokio::time::Instant::now());
                    }
                }
            }
        }
        let ok = outcome == Some(JoinOutcome::Accepted);
        // A round in which no address accepted clears the flag, so the by-IP
        // fallback is not held off by a stale acceptance.
        accepted.store(ok, Ordering::Relaxed);
        if ok {
            ever_accepted.store(true, Ordering::Relaxed);
        }
        if outcome.is_some() {
            last = outcome;
        }
        let now = tokio::time::Instant::now();
        let delay = if ok {
            failing_since = None;
            REJOIN_INTERVAL
        } else {
            let since = *failing_since.get_or_insert(now);
            if now.duration_since(since) >= GATEWAY_FORGET {
                tracing::info!(
                    "mDNS: gateway {name} unreachable for {GATEWAY_FORGET:?}; forgetting it"
                );
                return;
            }
            let pinned_now = crate::distributed::lock(&addrs).pinned.is_some();
            if pinned_now {
                // Back to the address that worked, soon.
                ADDR_BACKOFF
            } else {
                backoff
                    .next_eligible(&candidates)
                    .map_or(ADDR_BACKOFF, |t| t.saturating_duration_since(now))
                    .clamp(Duration::from_millis(250), REJOIN_INTERVAL)
            }
        };
        tokio::select! {
            _ = tokio::time::sleep(delay) => {}
            // New addresses learned: try them now.
            _ = wake.notified() => {}
        }
    }
}

/// Least time between fresh browses started for an evicted unproven record
/// while some gateway accepts the worker.
const FRESH_BROWSE_MIN_GAP: Duration = Duration::from_secs(300);

/// The join loop's clocks; tests shorten them.
#[derive(Debug, Clone, Copy)]
struct LoopTiming {
    /// How often remembered records are replayed (and a fresh browse may
    /// start): [`REPLAY_INTERVAL`].
    replay_every: Duration,
    /// Least time between fresh browses for an evicted unproven record while
    /// the worker is accepted: [`FRESH_BROWSE_MIN_GAP`].
    fresh_gap: Duration,
}

impl Default for LoopTiming {
    fn default() -> Self {
        Self {
            replay_every: REPLAY_INTERVAL,
            fresh_gap: FRESH_BROWSE_MIN_GAP,
        }
    }
}

/// How often the worker replays the gateway records it has seen (see
/// [`worker_join_loop`]).
const REPLAY_INTERVAL: Duration = Duration::from_secs(60);

/// Gateway records remembered for replay. Beyond this a random record of a
/// gateway that never accepted is dropped (the oldest only when all are).
const MAX_REMEMBERED_RECORDS: usize = 64;

/// The tracked mDNS gateways, shared with the fallback task.
type Gateways = Arc<std::sync::Mutex<HashMap<String, GatewayHandle>>>;

/// Track mDNS gateways (each joined by its own [`gateway_task`]) while a
/// separate [`fallback_task`] joins the by-IP `fallback` whenever no mDNS
/// gateway currently accepts this worker.
///
/// `mdns-sd` does not re-announce an unchanged record, so a gateway whose
/// task forgot it (or that was evicted) would never be seen again. The loop
/// therefore remembers the gateway records it has seen and replays them
/// every [`REPLAY_INTERVAL`] -- locally, without touching the daemon (a
/// second browse on it would replace the live one). When the browse stream
/// ends the loop stops polling it and keeps replaying; it returns only when
/// there is nothing left to do.
///
/// Replay depends on records already seen, so the loop also starts FRESH
/// browses (a new daemon, dropping the old): at every replay while no
/// gateway (mDNS or the by-IP fallback) accepts this worker, and at most
/// every `fresh_gap` after a record of a never-accepting gateway was evicted
/// from the replay list. Every live gateway is then resolved again, so
/// recovery from a flood of forged records (or any other lost record) never
/// depends on what the replay list happened to keep.
async fn worker_join_loop(
    me: WorkerIdentity,
    mut events: Option<Events>,
    mut daemon: Option<DaemonGuard>,
    rebrowse: Option<Rebrowse>,
    fallback: Option<String>,
    wait: Duration,
    timing: LoopTiming,
) {
    let LoopTiming {
        replay_every,
        fresh_gap,
    } = timing;
    use futures::StreamExt;

    let gateways: Gateways = Arc::default();
    // Whether the by-IP gateway currently accepts this worker.
    let fallback_accepted = Arc::new(std::sync::atomic::AtomicBool::new(false));
    // Aborted when this loop ends (its handle drops with the loop's state).
    let _fallback = fallback.clone().map(|root| {
        AbortOnDrop(tokio::spawn(fallback_task(
            me.clone(),
            root,
            wait,
            gateways.clone(),
            fallback_accepted.clone(),
        )))
    });
    // A record of a never-accepting gateway was dropped from `seen` since
    // the last fresh browse (it may have been a real, unproven gateway).
    let mut evicted_unproven = false;
    let mut last_fresh = tokio::time::Instant::now();
    // fullname -> last record, in arrival order (oldest first).
    let mut seen: Vec<(String, mdns_sd::ResolvedService)> = Vec::new();
    let mut replay_at = tokio::time::Instant::now() + replay_every;

    loop {
        let next_event = async {
            match events.as_mut() {
                Some(ev) => ev.next().await,
                None => std::future::pending().await,
            }
        };
        tokio::select! {
            event = next_event => {
                match event {
                    // Goodbyes are not acted on (anyone can forge one); a
                    // gateway that is really gone stops answering and its
                    // task forgets it.
                    Some(ServiceEvent::ServiceResolved(svc)) => {
                        let mut superseded = Vec::new();
                        let relevant = track_gateway(&me, &gateways, &svc, &mut superseded);
                        // A superseded id's records describe a run that is
                        // gone: replaying them would resurrect it.
                        seen.retain(|(_, s)| !superseded.contains(&record_id(s)));
                        if relevant {
                            seen.retain(|(n, _)| n != svc.get_fullname());
                            seen.push((svc.get_fullname().to_string(), *svc));
                            if seen.len() > MAX_REMEMBERED_RECORDS {
                                // Drop a RANDOM record of a gateway that has
                                // never accepted this worker (the oldest only
                                // when every one is proven): neither a flood
                                // nor arrival order pushes a proven one out.
                                let proven = proven_ids(&gateways);
                                let unproven: Vec<usize> = seen
                                    .iter()
                                    .enumerate()
                                    .filter(|(_, (_, s))| !proven.contains(&record_id(s)))
                                    .map(|(i, _)| i)
                                    .collect();
                                let victim = if unproven.is_empty() {
                                    0
                                } else {
                                    evicted_unproven = true;
                                    unproven[rand::random_range(0..unproven.len())]
                                };
                                seen.remove(victim);
                            }
                        }
                    }
                    Some(_) => {}
                    None => {
                        events = None;
                        if fallback.is_none() && seen.is_empty() && rebrowse.is_none() {
                            tracing::warn!(
                                "mDNS browsing stopped and no gateway address is set"
                            );
                            return;
                        }
                        tracing::warn!("mDNS browsing stopped; keeping the gateways seen so far");
                    }
                }
            }
            _ = tokio::time::sleep_until(replay_at) => {
                replay_at = tokio::time::Instant::now() + replay_every;
                let mut superseded = Vec::new();
                for (_, svc) in &seen {
                    track_gateway(&me, &gateways, svc, &mut superseded);
                }
                seen.retain(|(_, s)| !superseded.contains(&record_id(s)));
                let accepted_somewhere = fallback_accepted
                    .load(std::sync::atomic::Ordering::Relaxed)
                    || crate::distributed::lock(&gateways)
                        .values()
                        .any(|g| g.accepted.load(std::sync::atomic::Ordering::Relaxed));
                // Browse afresh while nothing accepts this worker; and, at a
                // slower pace, after a record of an unproven gateway was
                // evicted -- it may have been a second real gateway, and an
                // unchanged record is never re-sent otherwise.
                let due = !accepted_somewhere
                    || (evicted_unproven && last_fresh.elapsed() >= fresh_gap);
                if due && let Some((guard, stream)) = rebrowse.as_ref().and_then(|f| f()) {
                    tracing::debug!("mDNS: browsing afresh");
                    evicted_unproven = false;
                    last_fresh = tokio::time::Instant::now();
                    // The old daemon (if any) shuts down as it is replaced;
                    // the new one lives as long as this loop.
                    drop(std::mem::replace(&mut daemon, guard));
                    events = Some(stream);
                }
            }
        }
    }
}

/// Tasks that have PROVEN (through the gateway's join proof) that they
/// are joined to gateway run `id` but are keyed by another id are the same
/// gateway restarted under a new id. Keep one task for it: move one under
/// `id` (keeping its pinned address and state) when `id` is not tracked
/// yet, drop the rest. Returns the ids those tasks were keyed by, whose
/// records the caller stops replaying. Only a proof moves a task, so a
/// forged record (or two gateways sharing an address string) cannot.
fn consolidate_restarted(gateways: &mut HashMap<String, GatewayHandle>, id: &str) -> Vec<String> {
    let stale: Vec<String> = gateways
        .iter()
        .filter(|(key, g)| {
            key.as_str() != id && crate::distributed::lock(&g.verified).as_deref() == Some(id)
        })
        .map(|(key, _)| key.clone())
        .collect();
    for (i, key) in stale.iter().enumerate() {
        if let Some(handle) = gateways.remove(key)
            && i == 0
            && !gateways.contains_key(id)
        {
            gateways.insert(id.to_string(), handle);
        }
    }
    stale
}

/// The `id` a record names its gateway by (its fullname without one).
fn record_id(svc: &mdns_sd::ResolvedService) -> String {
    svc.get_property_val_str("id")
        .unwrap_or(svc.get_fullname())
        .to_string()
}

/// Ids of tracked gateways that have accepted this worker at some point.
fn proven_ids(gateways: &Gateways) -> HashSet<String> {
    crate::distributed::lock(gateways)
        .iter()
        .filter(|(_, g)| g.ever_accepted.load(std::sync::atomic::Ordering::Relaxed))
        .map(|(id, _)| id.clone())
        .collect()
}

/// Aborts a spawned task when dropped.
struct AbortOnDrop(tokio::task::JoinHandle<()>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// Start or refresh the task for the gateway a resolved record describes.
/// `false` for a record that is not a gateway of this worker's cluster.
fn track_gateway(
    me: &WorkerIdentity,
    gateways: &Gateways,
    svc: &mdns_sd::ResolvedService,
    superseded: &mut Vec<String>,
) -> bool {
    if svc.get_property_val_str("role") != Some("gateway")
        || svc.get_property_val_str("cluster") != Some(me.cluster.as_str())
    {
        return false;
    }
    if let Some(p) = svc.get_property_val_str("proto")
        && p != super::PEER_PROTOCOL_VERSION.to_string()
    {
        tracing::warn!(
            "mDNS: gateway {} speaks peer protocol {p}, this worker {}; not joining",
            svc.get_fullname(),
            super::PEER_PROTOCOL_VERSION
        );
        return false;
    }
    let id = record_id(svc);
    let addresses = dd::resolved_addresses(svc);
    let mut gateways = crate::distributed::lock(gateways);
    gateways.retain(|_, g| !g.task.is_finished());
    superseded.extend(consolidate_restarted(&mut gateways, &id));
    if let Some(g) = gateways.get(&id) {
        let changed = crate::distributed::lock(&g.addrs).learn(svc.get_fullname(), addresses);
        // Wake for new addresses only, and not while accepted: a re-announce
        // (or a forged record reusing the id) must not trigger extra joins.
        if changed && !g.accepted.load(std::sync::atomic::Ordering::Relaxed) {
            g.wake.notify_one();
        }
        return true;
    }
    if gateways.len() >= MAX_MDNS_GATEWAYS {
        match evictable(&gateways, tokio::time::Instant::now()) {
            Some(victim) => {
                gateways.remove(&victim);
            }
            None => {
                tracing::warn!(
                    "mDNS: tracking {MAX_MDNS_GATEWAYS} gateways already; ignoring {}",
                    svc.get_fullname()
                );
                return true;
            }
        }
    }
    let mut a = GatewayAddrs::default();
    a.learn(svc.get_fullname(), addresses);
    let addrs = Arc::new(std::sync::Mutex::new(a));
    let accepted = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let ever_accepted = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let verified = Arc::new(std::sync::Mutex::new(None));
    let wake = Arc::new(tokio::sync::Notify::new());
    let task = tokio::spawn(gateway_task(
        me.clone(),
        GatewayIdent {
            name: svc.get_fullname().to_string(),
            id: id.clone(),
        },
        addrs.clone(),
        accepted.clone(),
        ever_accepted.clone(),
        verified.clone(),
        wake.clone(),
    ));
    gateways.insert(
        id,
        GatewayHandle {
            addrs,
            accepted,
            ever_accepted,
            verified,
            created: tokio::time::Instant::now(),
            wake,
            task,
        },
    );
    true
}

/// Join the operator-configured gateway `root` by IP, starting after
/// `wait`, whenever no mDNS gateway currently accepts this worker; every
/// [`REJOIN_INTERVAL`] once it answers, with a short back-off before. Runs
/// on its own task, so a slow join never holds up mDNS events.
async fn fallback_task(
    me: WorkerIdentity,
    root: String,
    wait: Duration,
    gateways: Gateways,
    accepted: Arc<std::sync::atomic::AtomicBool>,
) {
    use std::sync::atomic::Ordering;

    tokio::time::sleep(wait).await;
    let mut state: Option<JoinOutcome> = None;
    let mut last_error: Option<String> = None;
    let mut backoff = Duration::from_millis(250);
    loop {
        let over_mdns = crate::distributed::lock(&gateways)
            .values()
            .any(|g| g.accepted.load(Ordering::Relaxed));
        let mut delay = REJOIN_INTERVAL;
        if over_mdns {
            // Not tried this round: "accepted" means accepted on its last
            // attempt, so a stale yes cannot outlive it.
            accepted.store(false, Ordering::Relaxed);
        } else {
            // Operator-configured, so retried every round whatever its last
            // outcome.
            match join_gateway(&root, &me, JOIN_TIMEOUT).await {
                Ok(outcome) => {
                    if state.as_ref() != Some(&outcome) {
                        log_outcome(&root, &outcome, "by IP");
                    }
                    accepted.store(outcome == JoinOutcome::Accepted, Ordering::Relaxed);
                    state = Some(outcome);
                    last_error = None;
                    backoff = Duration::from_millis(250);
                }
                Err(e) => {
                    log_join_error(&root, &e, &mut last_error);
                    accepted.store(false, Ordering::Relaxed);
                    delay = backoff;
                    backoff = (backoff * 2).min(Duration::from_secs(5));
                }
            }
        }
        tokio::time::sleep(delay).await;
    }
}

/// Log a failed join: unreachable / timed-out at `debug` (expected while a
/// gateway starts), anything else -- the gateway rejecting the request, a
/// bad address -- at `warn`, once per distinct message.
fn log_join_error(addr: &str, e: &ClusterError, last: &mut Option<String>) {
    let quiet = match e {
        ClusterError::Transport(_) => true,
        ClusterError::Status(s) => matches!(
            s.code(),
            tonic::Code::Unavailable | tonic::Code::DeadlineExceeded
        ),
        _ => false,
    };
    if quiet {
        tracing::debug!("join via {addr} failed: {e}");
        return;
    }
    let text = e.to_string();
    if last.as_deref() != Some(text.as_str()) {
        tracing::warn!("join via {addr} failed: {text}");
        *last = Some(text);
    }
}

fn log_outcome(addr: &str, outcome: &JoinOutcome, how: &str) {
    match outcome {
        JoinOutcome::Accepted => tracing::info!("joined gateway {addr} {how}"),
        JoinOutcome::Refused(reason) => tracing::warn!("gateway {addr} refused: {reason}"),
        JoinOutcome::Impostor => tracing::error!(
            "gateway {addr} ({how}) accepted the join but cannot prove this cluster's \
             secret; an mDNS address is ignored for {IMPOSTOR_QUARANTINE:?}, a by-IP \
             gateway is retried each round"
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cluster::config::test_secret;
    use crate::cluster::membership::test_support::{FakeWorker, spawn};

    fn resolvers() -> Arc<tokio::sync::Semaphore> {
        Arc::new(tokio::sync::Semaphore::new(MAX_CONCURRENT_RESOLVES))
    }

    fn no_mdns(name: &str) -> PeerDiscovery {
        PeerDiscovery {
            mdns: false,
            name: name.into(),
            join_port: 0,
            ..Default::default()
        }
    }

    fn identity(worker_addr: &str, uuid: &str, cluster: &str, secret: Secret) -> WorkerIdentity {
        let port = worker_addr.parse::<SocketAddr>().unwrap().port();
        WorkerIdentity {
            cluster: cluster.into(),
            peer_port: port,
            advertise_host: None,
            instance_uuid: uuid.into(),
            secret,
        }
    }

    async fn gateway(name: &str, secret: Secret) -> (Arc<Membership>, GatewayDiscovery) {
        let m = Membership::new(secret, true);
        let g = start_gateway(m.clone(), &no_mdns(name), "127.0.0.1")
            .await
            .unwrap();
        (m, g)
    }

    #[tokio::test]
    async fn a_worker_holding_the_secret_joins_by_ip_and_rejoins_idempotently() {
        let (m, g) = gateway("lab", test_secret()).await;
        let w = spawn(FakeWorker::new(test_secret(), "w-1")).await;
        let me = identity(&w, "w-1", "lab", test_secret());
        let join = g.join_address.to_string();
        assert_eq!(
            join_gateway(&join, &me, JOIN_TIMEOUT).await.unwrap(),
            JoinOutcome::Accepted
        );
        assert_eq!(m.len(), 1);
        assert_eq!(
            join_gateway(&join, &me, JOIN_TIMEOUT).await.unwrap(),
            JoinOutcome::Accepted
        );
        assert_eq!(m.len(), 1, "a re-join refreshes, it does not duplicate");
        // The admitted worker is routable.
        let lease = m.acquire().await.unwrap();
        assert_eq!(lease.peer.address, w);
    }

    #[tokio::test]
    async fn a_worker_with_another_secret_is_refused() {
        let (m, g) = gateway("lab", test_secret()).await;
        let other = Secret::from_bytes(b"some-other-cluster-secret".to_vec());
        let w = spawn(FakeWorker::new(other.clone(), "w-1")).await;
        let me = identity(&w, "w-1", "lab", other);
        match join_gateway(&g.join_address.to_string(), &me, JOIN_TIMEOUT)
            .await
            .unwrap()
        {
            JoinOutcome::Refused(reason) => assert!(reason.contains("secret"), "{reason}"),
            other => panic!("expected a refusal, got {other:?}"),
        }
        assert_eq!(m.len(), 0);
    }

    #[tokio::test]
    async fn a_worker_of_another_cluster_or_claiming_another_id_is_refused() {
        let (m, g) = gateway("lab", test_secret()).await;
        let w = spawn(FakeWorker::new(test_secret(), "w-1")).await;
        let join = g.join_address.to_string();
        assert!(matches!(
            join_gateway(
                &join,
                &identity(&w, "w-1", "prod", test_secret()),
                JOIN_TIMEOUT
            )
            .await
            .unwrap(),
            JoinOutcome::Refused(_)
        ));
        assert!(matches!(
            join_gateway(
                &join,
                &identity(&w, "w-2", "lab", test_secret()),
                JOIN_TIMEOUT
            )
            .await
            .unwrap(),
            JoinOutcome::Refused(_)
        ));
        assert_eq!(m.len(), 0);
    }

    /// A "gateway" that accepts without knowing the secret is detected.
    #[tokio::test]
    async fn a_gateway_that_cannot_prove_the_secret_is_an_impostor() {
        struct Impostor;
        #[tonic::async_trait]
        impl Gateway for Impostor {
            async fn join(
                &self,
                _request: Request<PeerJoinRequest>,
            ) -> Result<Response<PeerJoinResponse>, Status> {
                Ok(Response::new(PeerJoinResponse {
                    accepted: true,
                    message: String::new(),
                    gateway_nonce: vec![0; auth::NONCE_LEN],
                    proof: vec![0; auth::TAG_LEN],
                    gateway_id: String::new(),
                }))
            }
        }
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        tokio::spawn(
            crate::distributed::transport::server()
                .add_service(GatewayServer::new(Impostor))
                .serve_with_incoming(crate::distributed::transport::incoming(listener)),
        );
        let me = identity("127.0.0.1:1", "w-1", "lab", test_secret());
        assert_eq!(
            join_gateway(&addr, &me, JOIN_TIMEOUT).await.unwrap(),
            JoinOutcome::Impostor
        );
    }

    /// A synthetic mDNS record for a gateway of cluster "lab".
    fn gateway_record(fullname: &str, id: &str, addr: SocketAddr) -> ServiceEvent {
        let props: HashMap<String, String> = [
            ("cluster".to_string(), "lab".to_string()),
            ("role".to_string(), "gateway".to_string()),
            (
                "proto".to_string(),
                crate::cluster::PEER_PROTOCOL_VERSION.to_string(),
            ),
            ("id".to_string(), id.to_string()),
        ]
        .into_iter()
        .collect();
        let info = mdns_sd::ServiceInfo::new(
            dd::SERVICE_TYPE,
            fullname,
            "h.local.",
            addr.ip().to_string().as_str(),
            addr.port(),
            props,
        )
        .unwrap();
        ServiceEvent::ServiceResolved(Box::new(info.as_resolved_service()))
    }

    /// A rebrowse that counts its calls and yields nothing.
    fn counting_rebrowse() -> (Rebrowse, Arc<std::sync::atomic::AtomicUsize>) {
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let c = calls.clone();
        let rebrowse: Rebrowse = Box::new(move || {
            c.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Some((None, futures::stream::pending::<ServiceEvent>().boxed()))
        });
        (rebrowse, calls)
    }

    /// While the by-IP gateway accepts the worker, no fresh browses start.
    #[tokio::test]
    async fn fallback_acceptance_stops_fresh_browses() {
        let (m, g) = gateway("lab", test_secret()).await;
        let w = spawn(FakeWorker::new(test_secret(), "w-1")).await;
        let (rebrowse, calls) = counting_rebrowse();
        let task = tokio::spawn(worker_join_loop(
            identity(&w, "w-1", "lab", test_secret()),
            Some(futures::stream::pending::<ServiceEvent>().boxed()),
            None,
            Some(rebrowse),
            Some(g.join_address.to_string()),
            Duration::ZERO,
            LoopTiming {
                replay_every: Duration::from_millis(100),
                fresh_gap: Duration::from_secs(3600),
            },
        ));
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        while m.len() == 0 {
            assert!(tokio::time::Instant::now() < deadline, "never joined by IP");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        // Let the fallback task record its acceptance, then watch replays.
        tokio::time::sleep(Duration::from_millis(300)).await;
        let before = calls.load(std::sync::atomic::Ordering::Relaxed);
        tokio::time::sleep(Duration::from_millis(800)).await;
        assert_eq!(
            calls.load(std::sync::atomic::Ordering::Relaxed),
            before,
            "accepted by the by-IP gateway: no fresh browse"
        );
        task.abort();
    }

    /// While a gateway accepts the worker, evicting an unproven record from
    /// the replay list allows ONE fresh browse -- only after the minimum gap.
    #[tokio::test]
    async fn an_evicted_unproven_record_allows_one_fresh_browse_after_the_gap() {
        let (m, g) = gateway("lab", test_secret()).await;
        let w = spawn(FakeWorker::new(test_secret(), "w-1")).await;
        // Every stream the loop is given -- the first and any fresh browse's
        // -- reads the same channel, so the test's events always arrive
        // however early a fresh browse happens.
        let (tx, rx) = futures::channel::mpsc::unbounded::<ServiceEvent>();
        let shared = Arc::new(tokio::sync::Mutex::new(rx));
        let stream = {
            let shared = shared.clone();
            move || {
                futures::stream::unfold(shared.clone(), |s| async move {
                    let item = s.lock().await.next().await;
                    item.map(|i| (i, s))
                })
                .boxed()
            }
        };
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let rebrowse: Rebrowse = {
            let calls = calls.clone();
            let stream = stream.clone();
            Box::new(move || {
                calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                Some((None, stream()))
            })
        };
        let count = || calls.load(std::sync::atomic::Ordering::Relaxed);
        let gap = Duration::from_secs(5);
        let task = tokio::spawn(worker_join_loop(
            identity(&w, "w-1", "lab", test_secret()),
            Some(stream()),
            None,
            Some(rebrowse),
            None,
            Duration::ZERO,
            LoopTiming {
                replay_every: Duration::from_millis(200),
                fresh_gap: gap,
            },
        ));
        tx.unbounded_send(gateway_record("gw", &g.gateway_id, g.join_address))
            .unwrap();
        let deadline = tokio::time::Instant::now() + Duration::from_secs(4);
        while m.len() == 0 {
            assert!(tokio::time::Instant::now() < deadline, "never joined");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        // Let the worker record its acceptance; before it, fresh browses may
        // have run (nothing accepted) -- only what follows is under test.
        tokio::time::sleep(Duration::from_millis(400)).await;
        let base = count();
        tokio::time::sleep(Duration::from_millis(600)).await;
        assert_eq!(count(), base, "accepted, nothing evicted: no fresh browse");

        // A flood of unproven records evicts some from the replay list.
        let unroutable: SocketAddr = "10.255.255.1:1".parse().unwrap();
        for i in 0..(MAX_REMEMBERED_RECORDS + 5) {
            tx.unbounded_send(gateway_record(
                &format!("f{i}"),
                &format!("forged-{i}"),
                unroutable,
            ))
            .unwrap();
        }
        let flooded = tokio::time::Instant::now();
        tokio::time::sleep(Duration::from_millis(800)).await;
        assert_eq!(count(), base, "the gap has not passed: no fresh browse yet");
        tokio::time::sleep_until(flooded + gap + Duration::from_millis(700)).await;
        assert_eq!(count(), base + 1, "one fresh browse once the gap passed");
        tokio::time::sleep(Duration::from_millis(1000)).await;
        assert_eq!(count(), base + 1, "and no more without a new eviction");
        task.abort();
    }

    /// Recovery from a lost record does not depend on the replay list:
    /// while no gateway accepts the worker, a fresh browse re-resolves every
    /// live gateway. Here the live stream never delivers the real gateway
    /// (as after a flood pushed it out); the fresh browse does.
    #[tokio::test]
    async fn a_fresh_browse_recovers_a_gateway_the_replay_list_lost() {
        let (m, g) = gateway("lab", test_secret()).await;
        let w = spawn(FakeWorker::new(test_secret(), "w-1")).await;
        let record = gateway_record("gw", &g.gateway_id, g.join_address);
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let rebrowse: Rebrowse = {
            let calls = calls.clone();
            let record = std::sync::Mutex::new(Some(record));
            Box::new(move || {
                calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let ev = record.lock().unwrap().take();
                Some((
                    None,
                    futures::stream::iter(ev)
                        .chain(futures::stream::pending())
                        .boxed(),
                ))
            })
        };
        let task = tokio::spawn(worker_join_loop(
            identity(&w, "w-1", "lab", test_secret()),
            Some(futures::stream::pending::<ServiceEvent>().boxed()),
            None,
            Some(rebrowse),
            None,
            Duration::ZERO,
            LoopTiming {
                replay_every: Duration::from_millis(200),
                fresh_gap: FRESH_BROWSE_MIN_GAP,
            },
        ));
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        while m.len() == 0 {
            assert!(tokio::time::Instant::now() < deadline, "never recovered");
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(calls.load(std::sync::atomic::Ordering::Relaxed) >= 1);
        task.abort();
    }

    /// The pinned address may reveal a NEW run of the task's own gateway (a
    /// restart): accepted, and the task now belongs to the new run.
    #[tokio::test]
    async fn the_pinned_address_may_reveal_a_new_run_of_the_gateway() {
        let (ma, ga) = gateway("lab", test_secret()).await;
        let w = spawn(FakeWorker::new(test_secret(), "w-1")).await;
        let addrs = GatewayAddrs {
            pinned: Some(ga.join_address.to_string()),
            ..Default::default()
        };
        let verified = Arc::new(std::sync::Mutex::new(Some("old-run".to_string())));
        let task = tokio::spawn(gateway_task(
            identity(&w, "w-1", "lab", test_secret()),
            GatewayIdent {
                name: "a".into(),
                id: "old-run".into(),
            },
            Arc::new(std::sync::Mutex::new(addrs)),
            Arc::default(),
            Arc::default(),
            verified.clone(),
            Arc::new(tokio::sync::Notify::new()),
        ));
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        while ma.len() == 0 {
            assert!(tokio::time::Instant::now() < deadline, "never joined");
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert_eq!(
            verified.lock().unwrap().as_deref(),
            Some(ga.gateway_id.as_str())
        );
        task.abort();
    }

    /// A real proof with the gateway id swapped is an impostor: the id is
    /// covered by the proof.
    #[tokio::test]
    async fn a_swapped_gateway_id_fails_the_proof() {
        struct Swapper;
        #[tonic::async_trait]
        impl Gateway for Swapper {
            async fn join(
                &self,
                request: Request<PeerJoinRequest>,
            ) -> Result<Response<PeerJoinResponse>, Status> {
                let req = request.into_inner();
                let gateway_nonce = vec![9; auth::NONCE_LEN];
                let proof = auth::join_proof(
                    &test_secret(),
                    &auth::JoinReply {
                        cluster: &req.cluster,
                        worker_nonce: &req.worker_nonce,
                        gateway_nonce: &gateway_nonce,
                        worker_uuid: &req.instance_uuid,
                        gateway_id: "g1",
                        accepted: true,
                        message: "",
                    },
                );
                Ok(Response::new(PeerJoinResponse {
                    accepted: true,
                    message: String::new(),
                    gateway_nonce,
                    proof: proof.to_vec(),
                    gateway_id: "g2".into(),
                }))
            }
        }
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        tokio::spawn(
            crate::distributed::transport::server()
                .add_service(GatewayServer::new(Swapper))
                .serve_with_incoming(crate::distributed::transport::incoming(listener)),
        );
        let me = identity("127.0.0.1:1", "w-1", "lab", test_secret());
        assert_eq!(
            join_gateway(&addr, &me, JOIN_TIMEOUT).await.unwrap(),
            JoinOutcome::Impostor
        );
    }

    /// An address in gateway A's list answered by gateway B (a shared
    /// bridge address, or an injected one) is not pinned for A: A's task
    /// goes on to A's own address.
    #[tokio::test]
    async fn another_gateways_address_is_not_pinned() {
        let (ma, ga) = gateway("lab", test_secret()).await;
        let (_mb, gb) = gateway("lab", test_secret()).await;
        let w = spawn(FakeWorker::new(test_secret(), "w-1")).await;
        let mut addrs = GatewayAddrs::default();
        addrs.learn(
            "a",
            vec![gb.join_address.to_string(), ga.join_address.to_string()],
        );
        let addrs = Arc::new(std::sync::Mutex::new(addrs));
        let task = tokio::spawn(gateway_task(
            identity(&w, "w-1", "lab", test_secret()),
            GatewayIdent {
                name: "a".into(),
                id: ga.gateway_id.clone(),
            },
            addrs.clone(),
            Arc::default(),
            Arc::default(),
            Arc::default(),
            Arc::new(tokio::sync::Notify::new()),
        ));
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        while ma.len() == 0 {
            assert!(tokio::time::Instant::now() < deadline, "never joined A");
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert_eq!(
            addrs.lock().unwrap().pinned.as_deref(),
            Some(ga.join_address.to_string().as_str()),
            "pinned A's own address, not B's"
        );
        task.abort();
    }

    #[tokio::test]
    async fn the_joiner_finds_the_gateway_by_ip_without_mdns() {
        let (m, g) = gateway("lab", test_secret()).await;
        let w = spawn(FakeWorker::new(test_secret(), "w-1")).await;
        let cfg = PeerDiscovery {
            gateway: Some(g.join_address.to_string()),
            ..no_mdns("lab")
        };
        let _joiner = spawn_worker_joiner(identity(&w, "w-1", "lab", test_secret()), &cfg)
            .unwrap()
            .expect("a gateway address starts a joiner");
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        while m.len() == 0 {
            assert!(
                tokio::time::Instant::now() < deadline,
                "the worker never joined"
            );
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }

    #[tokio::test]
    async fn a_worker_gateway_address_with_port_zero_is_refused() {
        let me = identity("127.0.0.1:1", "w-1", "lab", test_secret());
        let cfg = PeerDiscovery {
            gateway: Some("10.0.0.1".into()),
            ..no_mdns("lab")
        };
        assert!(spawn_worker_joiner(me.clone(), &cfg).is_err());
        let cfg = PeerDiscovery {
            gateway: Some("10.0.0.1:50061".into()),
            ..no_mdns("lab")
        };
        assert!(spawn_worker_joiner(me.clone(), &cfg).unwrap().is_some());
        let cfg = PeerDiscovery {
            gateway: Some("[fe80::1]:50061".into()),
            ..no_mdns("lab")
        };
        assert!(spawn_worker_joiner(me, &cfg).is_err());
    }

    #[test]
    fn a_worker_without_mdns_or_a_gateway_does_not_join() {
        let me = identity("127.0.0.1:1", "w-1", "lab", test_secret());
        assert!(spawn_worker_joiner(me, &no_mdns("lab")).unwrap().is_none());
    }

    /// Real multicast; needs an mDNS-capable interface, so not run by
    /// default: `cargo test --features cluster -- --ignored mdns`.
    #[tokio::test]
    #[ignore]
    async fn mdns_round_trip_joins_the_advertised_gateway() {
        let name = format!("t{:08x}", rand::random::<u32>());
        let m = Membership::new(test_secret(), true);
        let cfg = PeerDiscovery {
            mdns: true,
            name: name.clone(),
            join_port: 0,
            ..Default::default()
        };
        // Bind all interfaces: the worker dials an advertised LAN address.
        let _g = start_gateway(m.clone(), &cfg, "0.0.0.0").await.unwrap();
        let listener = tokio::net::TcpListener::bind("0.0.0.0:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(
            crate::distributed::transport::server()
                .add_service(crate::cluster::proto::peer_server::PeerServer::new(
                    FakeWorker::new(test_secret(), "w-1"),
                ))
                .serve_with_incoming(crate::distributed::transport::incoming(listener)),
        );
        let me = WorkerIdentity {
            cluster: name.clone(),
            peer_port: port,
            advertise_host: None,
            instance_uuid: "w-1".into(),
            secret: test_secret(),
        };
        let _joiner = spawn_worker_joiner(me, &cfg).unwrap().unwrap();
        let deadline = tokio::time::Instant::now() + Duration::from_secs(20);
        while m.len() == 0 {
            assert!(tokio::time::Instant::now() < deadline, "no join over mDNS");
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }

    /// A host name in `advertise_host` is resolved once to the literal that
    /// is dialed, so the relay check never re-resolves an attacker's name.
    #[tokio::test]
    async fn a_host_name_advertise_host_is_dialed_as_a_literal() {
        let got = resolve_dial_back(None, "localhost", 50060, &resolvers())
            .await
            .unwrap();
        assert!(got.ip().is_loopback(), "{got}");
        assert_eq!(got.port(), 50060);
        let peer: SocketAddr = "[::ffff:10.1.2.3]:4000".parse().unwrap();
        assert_eq!(
            resolve_dial_back(Some(peer), "", 50060, &resolvers())
                .await
                .unwrap(),
            "10.1.2.3:50060".parse::<SocketAddr>().unwrap()
        );
        assert!(
            resolve_dial_back(None, "no-such-host.invalid", 1, &resolvers())
                .await
                .is_err()
        );
    }

    /// A relay reached through a host name is still caught: the gateway
    /// dials the resolved literal and the relayed proof names another address.
    #[tokio::test]
    async fn a_relay_named_by_host_name_is_refused() {
        let (m, g) = gateway("lab", test_secret()).await;
        let mut relay = FakeWorker::new(test_secret(), "w-1");
        relay.bound_override = Some("10.9.9.9:50060".into());
        let r = spawn(relay).await;
        let mut me = identity(&r, "w-1", "lab", test_secret());
        me.advertise_host = Some("localhost".into());
        assert!(matches!(
            join_gateway(&g.join_address.to_string(), &me, JOIN_TIMEOUT)
                .await
                .unwrap(),
            JoinOutcome::Refused(_)
        ));
        assert_eq!(m.len(), 0);
    }

    /// The refusal tells an unauthenticated caller nothing about the dial.
    #[tokio::test]
    async fn a_refusal_does_not_leak_dial_errors() {
        let (_m, g) = gateway("lab", test_secret()).await;
        let me = identity("127.0.0.1:1", "w-1", "lab", test_secret());
        match join_gateway(&g.join_address.to_string(), &me, JOIN_TIMEOUT)
            .await
            .unwrap()
        {
            JoinOutcome::Refused(reason) => assert_eq!(reason, VERIFY_REFUSED),
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    /// When the browse stream ends the loop stops polling it: with no
    /// fallback it exits, with one it keeps joining by IP.
    #[tokio::test]
    async fn an_ended_browse_stream_falls_back_or_stops() {
        let me = identity("127.0.0.1:1", "w-1", "lab", test_secret());
        let ended = futures::stream::empty::<ServiceEvent>().boxed();
        tokio::time::timeout(
            Duration::from_secs(5),
            worker_join_loop(
                me,
                Some(ended),
                None,
                None,
                None,
                Duration::from_secs(60),
                LoopTiming::default(),
            ),
        )
        .await
        .expect("with no fallback the loop must end");

        let (m, g) = gateway("lab", test_secret()).await;
        let w = spawn(FakeWorker::new(test_secret(), "w-2")).await;
        let me = identity(&w, "w-2", "lab", test_secret());
        let task = tokio::spawn(worker_join_loop(
            me,
            Some(futures::stream::empty::<ServiceEvent>().boxed()),
            None,
            None,
            Some(g.join_address.to_string()),
            Duration::ZERO,
            LoopTiming::default(),
        ));
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        while m.len() == 0 {
            assert!(tokio::time::Instant::now() < deadline, "never joined by IP");
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        task.abort();
    }

    #[test]
    fn forged_records_cannot_displace_the_real_addresses() {
        let mut a = GatewayAddrs::default();
        a.learn("real", vec!["10.0.0.1:50061".into()]);
        for i in 0..20 {
            a.learn(
                &format!("forged-{i}"),
                (0..20).map(|j| format!("x{i}-{j}")).collect(),
            );
        }
        // Bounded, whatever the flood.
        assert!(a.records.len() <= MAX_RECORDS_PER_GATEWAY);
        assert!(
            a.records
                .iter()
                .all(|(_, l)| l.len() <= MAX_GATEWAY_ADDRESSES)
        );
        // Before any acceptance a flood may displace the real record, but
        // its next appearance (it is replayed every minute) wins a slot back.
        a.learn("real", vec!["10.0.0.1:50061".into()]);
        assert!(a.candidates().contains(&"10.0.0.1:50061".to_string()));
        // Once pinned it stays first, once.
        a.pinned = Some("10.0.0.1:50061".into());
        let c = a.candidates();
        assert_eq!(c[0], "10.0.0.1:50061");
        assert_eq!(c.iter().filter(|x| *x == "10.0.0.1:50061").count(), 1);
    }

    #[test]
    fn forged_records_arriving_first_cannot_lock_the_real_one_out() {
        let mut a = GatewayAddrs::default();
        for i in 0..MAX_RECORDS_PER_GATEWAY {
            a.learn(&format!("forged-{i}"), vec![format!("x{i}")]);
        }
        assert!(a.learn("real", vec!["10.0.0.1:50061".into()]));
        assert!(a.candidates().contains(&"10.0.0.1:50061".to_string()));
        // Once it has accepted (pinned), forged records cannot replace it.
        a.pinned = Some("10.0.0.1:50061".into());
        for i in 0..50 {
            a.learn(&format!("more-forged-{i}"), vec![format!("y{i}")]);
        }
        assert!(
            a.records
                .iter()
                .any(|(_, l)| l.contains(&"10.0.0.1:50061".to_string()))
        );
    }

    #[test]
    fn a_restarted_gateway_supersedes_its_old_task() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let handle = |pinned: &str, verified: Option<&str>| {
            let addrs = GatewayAddrs {
                pinned: Some(pinned.to_string()),
                ..Default::default()
            };
            GatewayHandle {
                addrs: Arc::new(std::sync::Mutex::new(addrs)),
                accepted: Arc::default(),
                ever_accepted: Arc::new(std::sync::atomic::AtomicBool::new(true)),
                verified: Arc::new(std::sync::Mutex::new(verified.map(str::to_string))),
                created: tokio::time::Instant::now(),
                wake: Arc::new(tokio::sync::Notify::new()),
                task: rt.spawn(async {}),
            }
        };
        let mut g = HashMap::new();
        // "old-run"'s task has proven its address now answers as "new-run".
        g.insert(
            "old-run".to_string(),
            handle("10.0.0.1:50061", Some("new-run")),
        );
        // "other" shares an address string but proved it is still "other".
        g.insert("other".to_string(), handle("10.0.0.1:50061", Some("other")));
        let moved = consolidate_restarted(&mut g, "new-run");
        assert_eq!(moved, ["old-run"]);
        let mut left: Vec<&String> = g.keys().collect();
        left.sort();
        assert_eq!(left, ["new-run", "other"], "one task per gateway run");
        // Its proven state carried over: the pinned address is still first.
        let h = &g["new-run"];
        assert_eq!(h.addrs.lock().unwrap().candidates()[0], "10.0.0.1:50061");
        assert!(h.ever_accepted.load(std::sync::atomic::Ordering::Relaxed));
        // Without a proof nothing moves: a forged id listing the address.
        assert!(consolidate_restarted(&mut g, "forged-id").is_empty());
        assert_eq!(g.len(), 2);
        // With the new id already tracked, a proven duplicate is dropped.
        g.insert(
            "older-run".to_string(),
            handle("10.0.0.1:50061", Some("new-run")),
        );
        assert_eq!(consolidate_restarted(&mut g, "new-run"), ["older-run"]);
        assert_eq!(g.len(), 2);
    }

    #[test]
    fn a_re_announced_record_replaces_its_own_addresses() {
        let mut a = GatewayAddrs::default();
        a.learn("g", vec!["a".into(), "b".into()]);
        a.learn("g", vec!["c".into()]);
        assert_eq!(a.candidates(), vec!["c"]);
    }

    #[test]
    fn address_back_off_grows_caps_and_quarantine_expires() {
        let t0 = tokio::time::Instant::now();
        let mut b = AddrBackoff::default();
        b.fail("x", Failure::Transient, t0);
        assert!(!b.eligible("x", t0));
        assert!(b.eligible("x", t0 + ADDR_BACKOFF));
        b.fail("x", Failure::Transient, t0);
        assert!(!b.eligible("x", t0 + ADDR_BACKOFF));
        for _ in 0..20 {
            b.fail("x", Failure::Transient, t0);
        }
        assert!(b.eligible("x", t0 + ADDR_BACKOFF_MAX));
        b.fail("imp", Failure::Impostor, t0);
        assert!(!b.eligible("imp", t0 + IMPOSTOR_QUARANTINE - Duration::from_secs(1)));
        assert!(
            b.eligible("imp", t0 + IMPOSTOR_QUARANTINE),
            "quarantine is bounded"
        );
        b.succeed("x");
        assert!(b.eligible("x", t0));
        assert_eq!(
            b.next_eligible(&["imp".to_string(), "x".to_string()]),
            Some(t0 + IMPOSTOR_QUARANTINE)
        );
    }

    /// With an address pinned, a failure of it does not start a long walk
    /// through other (here: 24 blackholed) addresses: the pinned one is
    /// retried within seconds, well inside the gateway's membership TTL.
    #[tokio::test]
    async fn a_pinned_failure_does_not_walk_every_address_before_retrying() {
        // The "pinned gateway": accepts TCP and closes, so each join fails
        // fast; we count how often it is tried.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let pinned = listener.local_addr().unwrap().to_string();
        let tries = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        {
            let tries = tries.clone();
            tokio::spawn(async move {
                while let Ok((conn, _)) = listener.accept().await {
                    tries.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    drop(conn);
                }
            });
        }
        let mut a = GatewayAddrs {
            pinned: Some(pinned.clone()),
            ..Default::default()
        };
        for r in 0..3 {
            a.learn(
                &format!("forged-{r}"),
                (0..8).map(|i| format!("10.255.{r}.{i}:1")).collect(),
            );
        }
        a.learn("real", vec![pinned]);
        let task = tokio::spawn(gateway_task(
            identity("127.0.0.1:1", "w-1", "lab", test_secret()),
            GatewayIdent {
                name: "g".into(),
                id: "gw-test".into(),
            },
            Arc::new(std::sync::Mutex::new(a)),
            Arc::new(std::sync::atomic::AtomicBool::new(true)),
            Arc::new(std::sync::atomic::AtomicBool::new(true)),
            Arc::default(),
            Arc::new(tokio::sync::Notify::new()),
        ));
        tokio::time::sleep(Duration::from_secs(14)).await;
        task.abort();
        assert!(
            tries.load(std::sync::atomic::Ordering::Relaxed) >= 2,
            "the pinned address must be retried within one bounded round"
        );
    }

    /// A round in which every address fails clears the gateway's accepted
    /// flag, so a stale acceptance cannot hold off the by-IP fallback.
    #[tokio::test]
    async fn a_failed_round_clears_a_stale_acceptance() {
        let mut a = GatewayAddrs::default();
        a.learn("g", vec!["127.0.0.1:1".into()]);
        let accepted = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let task = tokio::spawn(gateway_task(
            identity("127.0.0.1:1", "w-1", "lab", test_secret()),
            GatewayIdent {
                name: "g".into(),
                id: "gw-test".into(),
            },
            Arc::new(std::sync::Mutex::new(a)),
            accepted.clone(),
            Arc::new(std::sync::atomic::AtomicBool::new(true)),
            Arc::default(),
            Arc::new(tokio::sync::Notify::new()),
        ));
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        while accepted.load(std::sync::atomic::Ordering::Relaxed) {
            assert!(tokio::time::Instant::now() < deadline, "flag never cleared");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        task.abort();
    }

    /// Anyone can learn a worker's address and instance id; a Join naming
    /// them without a valid claim must not re-register (and so re-slot) it.
    #[tokio::test]
    async fn a_join_without_a_claim_cannot_reslot_a_live_worker() {
        let (m, g) = gateway("lab", test_secret()).await;
        let w = spawn(FakeWorker::new(test_secret(), "w-1")).await;
        let me = identity(&w, "w-1", "lab", test_secret());
        let join = g.join_address.to_string();
        assert_eq!(
            join_gateway(&join, &me, JOIN_TIMEOUT).await.unwrap(),
            JoinOutcome::Accepted
        );
        let held = m.acquire().await.unwrap();

        // The "attacker": same claims, sent from 127.0.0.2.
        let channel = crate::distributed::transport::endpoint(&join, Duration::from_secs(3))
            .unwrap()
            .local_address(Some("127.0.0.2".parse().unwrap()))
            .connect()
            .await
            .unwrap();
        let resp = GatewayClient::new(channel)
            .join(PeerJoinRequest {
                peer_protocol_version: crate::cluster::PEER_PROTOCOL_VERSION,
                cluster: "lab".into(),
                peer_port: u32::from(me.peer_port),
                advertise_host: "127.0.0.1".into(),
                worker_nonce: vec![1; auth::NONCE_LEN],
                instance_uuid: "w-1".into(),
                claim: Vec::new(),
                issued_at_ms: now_ms(),
                gateway_address: join.clone(),
            })
            .await
            .unwrap()
            .into_inner();
        assert!(!resp.accepted);
        assert_eq!(m.len(), 1);
        // The worker is still guarded by the held lease's slot.
        assert!(
            tokio::time::timeout(Duration::from_millis(200), m.acquire())
                .await
                .is_err(),
            "a second lease on a busy single-sequence worker must wait"
        );
        drop(held);
    }

    /// A Join from `from` straight into a `JoinService`, with the connection
    /// info tonic would attach.
    fn join_from(
        from: &str,
        advertise_host: &str,
        port: u16,
        uuid: &str,
        secret: Option<&Secret>,
    ) -> tonic::Request<PeerJoinRequest> {
        let nonce = auth::nonce().to_vec();
        let issued_at_ms = now_ms();
        let claim = secret
            .map(|k| {
                auth::join_claim(
                    k,
                    &auth::JoinClaim {
                        cluster: "lab",
                        worker_nonce: &nonce,
                        worker_uuid: uuid,
                        peer_port: u32::from(port),
                        advertise_host,
                        issued_at_ms,
                        gateway_address: TEST_GATEWAY,
                        peer_protocol_version: crate::cluster::PEER_PROTOCOL_VERSION,
                    },
                )
                .to_vec()
            })
            .unwrap_or_default();
        let mut req = tonic::Request::new(PeerJoinRequest {
            peer_protocol_version: crate::cluster::PEER_PROTOCOL_VERSION,
            cluster: "lab".into(),
            peer_port: u32::from(port),
            advertise_host: advertise_host.into(),
            worker_nonce: nonce,
            instance_uuid: uuid.into(),
            claim,
            issued_at_ms,
            gateway_address: TEST_GATEWAY.into(),
        });
        req.extensions_mut()
            .insert(tonic::transport::server::TcpConnectInfo {
                local_addr: TEST_GATEWAY.parse().ok(),
                remote_addr: Some(SocketAddr::new(from.parse().unwrap(), 40000)),
            });
        req
    }

    /// The gateway address [`join_from`] requests arrive at (and sign for).
    const TEST_GATEWAY: &str = "127.0.0.1:50061";

    fn service(m: &Arc<Membership>, global: usize) -> JoinService {
        JoinService {
            cluster: "lab".into(),
            gateway_id: "gw-test".into(),
            membership: m.clone(),
            in_progress: Arc::new(tokio::sync::Semaphore::new(global)),
            per_source: Arc::default(),
            resolvers: resolvers(),
            replay: Arc::default(),
        }
    }

    /// A Join without a valid claim makes the gateway do nothing: no dial
    /// (the worker sees no Hello), no entry -- whatever address it names.
    #[tokio::test]
    async fn a_join_without_the_secret_does_no_work() {
        let m = Membership::new(test_secret(), true);
        let svc = service(&m, MAX_CONCURRENT_JOINS);
        let worker = FakeWorker::new(test_secret(), "w-1");
        let hellos = worker.hellos.clone();
        let w = spawn(worker).await;
        let port = w.parse::<SocketAddr>().unwrap().port();
        let wrong = Secret::from_bytes(b"not-the-cluster-secret".to_vec());
        for (spelling, key) in [
            ("127.0.0.1", None),
            ("::ffff:127.0.0.1", None),
            ("localhost", Some(&wrong)),
        ] {
            let r = svc
                .join(join_from("127.0.0.2", spelling, port, "w-1", key))
                .await
                .unwrap()
                .into_inner();
            assert!(!r.accepted, "{spelling}");
        }
        assert_eq!(m.len(), 0);
        assert_eq!(
            hellos.load(std::sync::atomic::Ordering::Relaxed),
            0,
            "no dial"
        );

        // With the secret, the worker joins from any interface.
        let s = test_secret();
        assert!(
            svc.join(join_from("127.0.0.2", "127.0.0.1", port, "w-1", Some(&s)))
                .await
                .unwrap()
                .into_inner()
                .accepted
        );
        assert!(
            svc.join(join_from("127.0.0.1", "", port, "w-1", Some(&s)))
                .await
                .unwrap()
                .into_inner()
                .accepted
        );
        assert_eq!(m.len(), 1);
        assert_eq!(
            hellos.load(std::sync::atomic::Ordering::Relaxed),
            1,
            "the re-join was a refresh, not a second challenge"
        );
    }

    /// A verified claim is acted on once, only at the gateway it was made
    /// for, and only while fresh: replaying a captured claim (even a
    /// member's refresh) or sending one a fake gateway collected does nothing.
    #[tokio::test]
    async fn a_claim_is_used_once_at_its_own_gateway() {
        let m = Membership::new(test_secret(), true);
        let w = spawn(FakeWorker::new(test_secret(), "w-1")).await;
        let port = w.parse::<SocketAddr>().unwrap().port();
        let svc = service(&m, MAX_CONCURRENT_JOINS);
        let rewrap = |inner: PeerJoinRequest, from: &str, local: &str| {
            let mut req = tonic::Request::new(inner);
            req.extensions_mut()
                .insert(tonic::transport::server::TcpConnectInfo {
                    local_addr: local.parse().ok(),
                    remote_addr: Some(SocketAddr::new(from.parse().unwrap(), 40000)),
                });
            req
        };
        let first = join_from("127.0.0.1", "", port, "w-1", Some(&test_secret())).into_inner();
        assert!(
            svc.join(rewrap(first.clone(), "127.0.0.1", TEST_GATEWAY))
                .await
                .unwrap()
                .into_inner()
                .accepted
        );
        // The same claim again, from anywhere: refused (no refresh either).
        let replay = svc
            .join(rewrap(first, "127.0.0.9", TEST_GATEWAY))
            .await
            .unwrap()
            .into_inner();
        assert!(!replay.accepted);
        assert!(replay.proof.is_empty());
        // A fresh claim made for ANOTHER gateway's address.
        let elsewhere = join_from("127.0.0.1", "", port, "w-1", Some(&test_secret())).into_inner();
        let r = svc
            .join(rewrap(elsewhere, "127.0.0.1", "127.0.0.1:50999"))
            .await
            .unwrap()
            .into_inner();
        assert!(!r.accepted);
        // A claim signed far from this gateway's clock.
        let skew = u64::try_from(crate::distributed::secret::CLAIM_MAX_SKEW.as_millis()).unwrap();
        let nonce = auth::nonce().to_vec();
        let issued_at_ms = now_ms() - skew - 60_000;
        let claim = auth::join_claim(
            &test_secret(),
            &auth::JoinClaim {
                cluster: "lab",
                worker_nonce: &nonce,
                worker_uuid: "w-1",
                peer_port: u32::from(port),
                advertise_host: "",
                issued_at_ms,
                gateway_address: TEST_GATEWAY,
                peer_protocol_version: crate::cluster::PEER_PROTOCOL_VERSION,
            },
        );
        let stale = PeerJoinRequest {
            worker_nonce: nonce,
            issued_at_ms,
            claim: claim.to_vec(),
            ..join_from("127.0.0.1", "", port, "w-1", None).into_inner()
        };
        let r = svc
            .join(rewrap(stale, "127.0.0.1", TEST_GATEWAY))
            .await
            .unwrap()
            .into_inner();
        assert!(!r.accepted);
        assert!(r.message.contains("clock"), "{}", r.message);
    }

    /// A member's periodic re-join never waits behind the global cap, so
    /// stalled joins cannot starve refreshes until every worker expires.
    #[tokio::test]
    async fn a_full_join_cap_does_not_block_member_refreshes() {
        let m = Membership::new(test_secret(), true);
        let w = spawn(FakeWorker::new(test_secret(), "w-1")).await;
        let port = w.parse::<SocketAddr>().unwrap().port();
        let open = service(&m, MAX_CONCURRENT_JOINS);
        assert!(
            open.join(join_from(
                "127.0.0.1",
                "",
                port,
                "w-1",
                Some(&test_secret())
            ))
            .await
            .unwrap()
            .into_inner()
            .accepted
        );
        // Every global slot taken.
        let full = service(&m, 0);
        assert!(
            full.join(join_from(
                "127.0.0.1",
                "",
                port,
                "w-1",
                Some(&test_secret())
            ))
            .await
            .unwrap()
            .into_inner()
            .accepted,
            "a refresh needs no global slot"
        );
        // A newcomer does need one.
        assert!(
            full.join(join_from("127.0.0.3", "", 1, "w-new", Some(&test_secret())))
                .await
                .is_err()
        );
    }

    #[test]
    fn only_never_accepting_old_gateways_are_evicted() {
        let rt_now = tokio::time::Instant::now();
        let handle = |ever: bool, age: Duration| GatewayHandle {
            addrs: Arc::default(),
            accepted: Arc::default(),
            ever_accepted: Arc::new(std::sync::atomic::AtomicBool::new(ever)),
            verified: Arc::default(),
            created: rt_now - age,
            wake: Arc::new(tokio::sync::Notify::new()),
            task: tokio::runtime::Builder::new_current_thread()
                .build()
                .unwrap()
                .spawn(async {}),
        };
        let mut g = HashMap::new();
        g.insert("real".to_string(), handle(true, Duration::from_secs(600)));
        g.insert(
            "young".to_string(),
            handle(false, Duration::from_millis(100)),
        );
        assert_eq!(evictable(&g, rt_now), None);
        g.insert(
            "forged-old".to_string(),
            handle(false, Duration::from_secs(30)),
        );
        g.insert(
            "forged-older".to_string(),
            handle(false, Duration::from_secs(40)),
        );
        for _ in 0..20 {
            let victim = evictable(&g, rt_now).unwrap();
            assert!(victim.starts_with("forged-"), "{victim}");
        }
    }

    /// One host cannot hold more than its share of concurrent join checks.
    #[test]
    fn per_source_join_slots_are_capped_and_released() {
        let counts = Arc::new(std::sync::Mutex::new(HashMap::new()));
        let ip: IpAddr = "10.0.0.1".parse().unwrap();
        let held: Vec<_> = (0..MAX_JOINS_PER_SOURCE)
            .map(|_| SourceSlot::take(&counts, ip).unwrap())
            .collect();
        assert!(SourceSlot::take(&counts, ip).is_none());
        assert!(SourceSlot::take(&counts, "10.0.0.2".parse().unwrap()).is_some());
        drop(held);
        assert!(SourceSlot::take(&counts, ip).is_some());
    }
}
