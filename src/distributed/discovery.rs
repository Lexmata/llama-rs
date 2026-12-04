//! Cluster formation: shards find their root over mDNS (DNS-SD, RFC
//! 6762/6763) when they can, and by IP when they cannot.
//!
//! The ROOT node (the coordinator: `llama-rs run --distributed mdns`)
//! runs `ClusterService.Join` on [`DEFAULT_JOIN_PORT`] (configurable) and
//! advertises it as one service instance of type [`SERVICE_TYPE`] on every
//! interface, carrying TXT records
//!
//! | key       | value                                              |
//! |-----------|----------------------------------------------------|
//! | `cluster` | the cluster name; shards only join their own        |
//! | `role`    | `root`                                              |
//! | `proto`   | [`super::PROTOCOL_VERSION`]                          |
//! | `id`      | a random instance id, new on every root start       |
//!
//! A shard started with `llama-rs shard --mdns` browses for that type and
//! calls `Join` on every root of its cluster it has not joined yet, with the
//! port its own `ShardService` listens on. One started with `--root
//! HOST[:PORT]` dials the root's Join service by IP -- immediately without
//! `--mdns`, or with it after `--mdns-wait` seconds (whether or not mDNS
//! found a root: the same root reached by IP is simply re-joined, and a
//! different one is held off while another root holds the shard). This
//! reaches a root mDNS cannot (multicast filtered, another subnet). The
//! root dials the shard back at the IP the Join arrived FROM -- an address
//! just proven routable in the right direction, which the shard itself
//! (multi-homed, VPNs, containers) could only guess at.
//!
//! The root gathers joins until `expected_shards` have arrived, or -- with
//! `expected_shards = 0` -- until `settle_secs` pass with no new join, then
//! freezes the membership, orders it by `(rank, name, address)` and plans the
//! cluster exactly as for a listed one. Later joins are refused with a
//! message saying so. Because the root's `id` changes on every start (and
//! by-IP shards re-join periodically), shards that outlive a root restart
//! join the new one automatically.
//!
//! A shard is a member of one root at a time: if a second root advertises
//! the same cluster (two operators both on the default name, a stale root
//! still running), the shard says so and joins it only once its current
//! root has gone -- two coordinators configuring one shard would overwrite
//! each other's layers. "Gone" is checked, not assumed from a goodbye: the
//! shard asks its root's address which root answers there (a probe-only
//! Join), so a root that crashed or restarted is let go at once. This holds
//! across both join paths: a root joined by IP holds the shard too.
//!
//! Joins are authenticated with the cluster's shared secret
//! ([`super::secret`]): every Join carries a claim (an HMAC over its fields,
//! a fresh nonce, and the root address the shard dialed -- which the root
//! checks is its own, so a claim collected by a fake root is useless at the
//! real one) that the root checks before doing anything else, and every
//! reply to a verified claim carries the root's proof over that nonce and its
//! id, so a shard is only ever held (or turned away) by a root of its own
//! cluster. Listed shards are
//! not affected. As with the router, this is authentication, not
//! confidentiality: run the cluster on a trusted interconnect.
//!
//! mDNS is link-local multicast: it only reaches nodes on the same broadcast
//! domain. Across subnets use `--root`, or list the shards in the cluster
//! TOML; listed and joined shards can be mixed.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::net::{IpAddr, SocketAddr};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use mdns_sd::{ServiceDaemon, ServiceEvent, ServiceInfo};
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;
use tonic::{Request, Response, Status};

use super::config::ShardSpec;
use super::join_auth;
use super::proto::cluster_service_client::ClusterServiceClient;
use super::proto::cluster_service_server::{ClusterService, ClusterServiceServer};
use super::proto::{JoinRequest, JoinResponse};
use super::secret::{
    MIN_SECRET_BYTES, ReplayGuard, Secret, TAG_LEN, nonce, now_ms, tag, tags_match,
};
use super::shard_auth::RootWatch;
use super::{DistributedError, DistributedResult, PROTOCOL_VERSION};

/// The DNS-SD service type every llama-rs root advertises.
pub const SERVICE_TYPE: &str = "_llama-rs._tcp.local.";

/// Port a root's Join service listens on unless configured otherwise, and the
/// port a shard's `--root HOST` assumes when it names none. One below the
/// conventional shard port 50051.
pub const DEFAULT_JOIN_PORT: u16 = 50050;

/// Cluster name used when none is given.
pub const DEFAULT_CLUSTER: &str = "default";

/// How long a shard's mDNS search for a root runs before its `--root`
/// fallback (seconds; `llama-rs shard --mdns-wait`).
pub const DEFAULT_MDNS_WAIT_SECS: u64 = 5;

/// `[discovery]` in the cluster TOML. Unknown keys are refused, so a typo
/// (say `verify_root_adress`) is an error rather than a silent default.
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DiscoveryConfig {
    /// Advertise the Join service over mDNS. With `false` the root still
    /// accepts joins, but only from shards given its address (`--root`).
    #[serde(default = "default_true")]
    pub mdns: bool,

    /// Cluster name. Shards join only roots advertising the same name, so
    /// two clusters can share a LAN.
    #[serde(default = "default_cluster")]
    pub cluster: String,

    /// JOINED shards to wait for before planning (listed `[[shards]]` are
    /// not counted). 0 = take everyone who joined once `settle_secs` pass
    /// with no new join.
    #[serde(default)]
    pub expected_shards: usize,

    /// Give up (with an error naming who did join) after this many seconds.
    #[serde(default = "default_discovery_timeout")]
    pub timeout_secs: u64,

    /// With `expected_shards = 0`, how long the membership must stay
    /// unchanged before it is frozen.
    #[serde(default = "default_settle")]
    pub settle_secs: u64,

    /// Port the root's Join service listens on. Shards that cannot see the
    /// mDNS advertisement join by IP on this port (`llama-rs shard --root
    /// HOST[:PORT]`). 0 = any free port, which only mDNS can then find.
    #[serde(default = "default_join_port")]
    pub join_port: u16,

    /// Interface the Join service listens on: an IP address (`::`, the
    /// default, is every IPv4 and IPv6 address; `0.0.0.0` every IPv4 one). On a multi-homed root, name
    /// the interconnect's address to keep the Join port off other networks.
    #[serde(default = "default_join_bind")]
    pub bind: String,

    /// Check that a Join's claim was made for THIS root's address (the
    /// address the shard dialed equals the root's side of the connection).
    /// This is the relay protection: turn it off only when a NAT or port
    /// mapping sits between shards and root -- and then every shard must set
    /// `--advertise-host` (a claim without one is refused), so a relayed
    /// claim can only ever enrol the real shard at its real address. In
    /// either mode a shard judges its root's liveness by whoever answers at
    /// the address it dialed, so anything on that path can, by going
    /// silent, free the shard to join another root; the check only stops a
    /// relayed claim from being accepted.
    #[serde(default = "default_true")]
    pub verify_root_address: bool,

    /// The cluster's shared secret (`env:VAR` or `file:/path`, at least 32
    /// bytes): shards prove it to join, and the root proves it back. Unset:
    /// `env:LLAMA_RS_CLUSTER_SECRET`. Required -- discovery does not admit
    /// a shard that cannot prove it.
    #[serde(default)]
    pub secret: Option<String>,
}

impl std::fmt::Debug for DiscoveryConfig {
    /// The secret spec is shown only as its source (`env:`/`file:`), never
    /// a literal secret's text.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let secret = self.secret.as_deref().map(|spec| {
            if spec.starts_with("env:") || spec.starts_with("file:") {
                spec
            } else {
                "<literal secret>"
            }
        });
        f.debug_struct("DiscoveryConfig")
            .field("mdns", &self.mdns)
            .field("cluster", &self.cluster)
            .field("expected_shards", &self.expected_shards)
            .field("timeout_secs", &self.timeout_secs)
            .field("settle_secs", &self.settle_secs)
            .field("join_port", &self.join_port)
            .field("bind", &self.bind)
            .field("verify_root_address", &self.verify_root_address)
            .field("secret", &secret)
            .finish()
    }
}

/// Where a root's and a shard's discovery secret comes from by default.
pub const DEFAULT_SECRET_SPEC: &str = "env:LLAMA_RS_CLUSTER_SECRET";

/// Resolve a discovery secret spec (default [`DEFAULT_SECRET_SPEC`]).
pub fn resolve_secret(spec: Option<&str>) -> DistributedResult<Secret> {
    let spec = spec.unwrap_or(DEFAULT_SECRET_SPEC);
    Secret::parse_spec(spec, Secret::literal_allowed_by_env()).map_err(|e| {
        // The source is named only when it is a source (env:/file:), never
        // a literal secret's text.
        let source = if spec.starts_with("env:") || spec.starts_with("file:") {
            spec
        } else {
            "a literal secret"
        };
        DistributedError::Config(format!(
            "discovery needs the cluster's shared secret ({source}): {e}. Set [discovery] secret \
             (or --secret on a shard) to env:VAR or file:/path holding at least \
             {MIN_SECRET_BYTES} bytes, or export LLAMA_RS_CLUSTER_SECRET -- the same on the \
             root and every shard"
        ))
    })
}

/// The shard's claim on a Join: every field it sends, MACed.
fn shard_claim(secret: &Secret, req: &JoinRequest) -> [u8; TAG_LEN] {
    tag(
        secret,
        "shard-join-claim",
        &[
            req.cluster.as_bytes(),
            req.shard_name.as_bytes(),
            &req.grpc_port.to_le_bytes(),
            req.advertise_host.as_bytes(),
            &req.rank.to_le_bytes(),
            &req.protocol_version.to_le_bytes(),
            req.backend_name.as_bytes(),
            req.instance_id.as_bytes(),
            &[u8::from(req.probe)],
            &req.nonce,
            req.root_address.as_bytes(),
            &req.issued_at_ms.to_le_bytes(),
        ],
    )
}

/// The root's proof on every reply to a verified claim (accepted or not).
///
/// It covers the whole reply -- outcome, message and assigned address -- so
/// none of it can be rewritten on the way without the proof failing.
fn root_proof(secret: &Secret, cluster: &str, nonce: &[u8], reply: &JoinResponse) -> [u8; TAG_LEN] {
    tag(
        secret,
        "root-join-proof",
        &[
            cluster.as_bytes(),
            nonce,
            reply.root_id.as_bytes(),
            &[u8::from(reply.accepted)],
            reply.message.as_bytes(),
            reply.assigned_address.as_bytes(),
        ],
    )
}

/// `reply` with its root id set and proven (see [`root_proof`]).
fn prove(
    secret: &Secret,
    cluster: &str,
    nonce: &[u8],
    root_id: &str,
    mut reply: JoinResponse,
) -> JoinResponse {
    reply.root_id = root_id.to_string();
    reply.proof = root_proof(secret, cluster, nonce, &reply).to_vec();
    reply
}

fn default_true() -> bool {
    true
}
fn default_cluster() -> String {
    DEFAULT_CLUSTER.to_string()
}
fn default_discovery_timeout() -> u64 {
    60
}
fn default_settle() -> u64 {
    3
}
fn default_join_bind() -> String {
    "::".to_string()
}

fn default_join_port() -> u16 {
    DEFAULT_JOIN_PORT
}

impl Default for DiscoveryConfig {
    fn default() -> Self {
        Self {
            mdns: true,
            cluster: default_cluster(),
            expected_shards: 0,
            timeout_secs: default_discovery_timeout(),
            settle_secs: default_settle(),
            join_port: DEFAULT_JOIN_PORT,
            bind: default_join_bind(),
            verify_root_address: true,
            secret: None,
        }
    }
}

impl DiscoveryConfig {
    pub fn validate(&self) -> DistributedResult<()> {
        validate_cluster_name(&self.cluster)?;
        if self.timeout_secs == 0 {
            return Err(DistributedError::Config(
                "[discovery] timeout_secs must be at least 1".into(),
            ));
        }
        if self.expected_shards == 0 && self.settle_secs == 0 {
            return Err(DistributedError::Config(
                "[discovery] needs expected_shards > 0 or settle_secs > 0; otherwise the \
                 cluster would freeze before any shard could join"
                    .into(),
            ));
        }
        if self
            .bind
            .trim_matches(|c| c == '[' || c == ']')
            .parse::<IpAddr>()
            .is_err()
        {
            return Err(DistributedError::Config(format!(
                "[discovery] bind {:?} is not an IP address",
                self.bind
            )));
        }
        Ok(())
    }
}

/// Cluster names travel in a DNS label and a TXT value; keep them to a
/// conservative, unambiguous alphabet.
pub fn validate_cluster_name(name: &str) -> DistributedResult<()> {
    let ok = !name.is_empty()
        && name.len() <= 32
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_');
    if ok {
        Ok(())
    } else {
        // Not echoed: an invalid name may be a secret typed in the wrong
        // place (`mdns:secret=...`).
        Err(DistributedError::Config(format!(
            "the cluster name (given: {} characters) must be 1-32 characters of [A-Za-z0-9_-]",
            name.chars().count()
        )))
    }
}

/// This machine's host name, best effort, as a DNS label.
fn local_hostname() -> String {
    let raw = std::env::var("HOSTNAME")
        .ok()
        .or_else(|| std::fs::read_to_string("/etc/hostname").ok())
        .or_else(|| std::env::var("COMPUTERNAME").ok())
        .unwrap_or_else(|| "llama-rs".to_string());
    let label: String = raw
        .trim()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .take(40)
        .collect();
    // A DNS label neither starts nor ends with '-' (`_build-01`, `node.`).
    let label = label.trim_matches('-').to_string();
    if label.is_empty() {
        "llama-rs".to_string()
    } else {
        label
    }
}

fn daemon() -> DistributedResult<ServiceDaemon> {
    ServiceDaemon::new()
        .map_err(|e| DistributedError::Config(format!("cannot start the mDNS responder: {e}")))
}

/// The address the root dials for a shard: `advertise_host` if the shard set
/// one, else the IP its Join came from. An IPv4-mapped IPv6 peer is unmapped
/// so the address prints (and routes) as the IPv4 it is.
fn dial_address(peer: Option<SocketAddr>, req: &JoinRequest) -> Result<String, Status> {
    dial_back_address(peer, &req.advertise_host, req.grpc_port)
}

/// The address to dial a joining node back at: `advertise_host:port` when it
/// named a host, else the IP its Join came from (`peer`), unmapped from
/// IPv4-mapped IPv6.
pub(crate) fn dial_back_address(
    peer: Option<SocketAddr>,
    advertise_host: &str,
    port: u32,
) -> Result<String, Status> {
    let port = u16::try_from(port)
        .ok()
        .filter(|p| *p != 0)
        .ok_or_else(|| Status::invalid_argument(format!("port {port} is not a port")))?;
    if !advertise_host.is_empty() {
        validate_advertise_host(advertise_host).map_err(Status::invalid_argument)?;
        let host = advertise_host.trim_matches(|c| c == '[' || c == ']');
        // Like a link-local source below: no route without an interface.
        if let Ok(ip) = host.parse::<IpAddr>()
            && super::transport::is_link_local(ip)
        {
            return Err(Status::invalid_argument(format!(
                "advertise host {advertise_host:?} is a link-local address, which cannot be \
                 dialed from other networks; advertise a routable address"
            )));
        }
        return Ok(match host.parse::<IpAddr>() {
            // One spelling per address: an IPv4-mapped IPv6 literal is the
            // IPv4 address it maps.
            Ok(ip) => canonical_socket(SocketAddr::new(ip, port)).to_string(),
            Err(_) => format!("{host}:{port}"),
        });
    }
    let ip = peer.map(|p| p.ip()).ok_or_else(|| {
        Status::failed_precondition("join has no peer address; set advertise_host")
    })?;
    let ip = super::transport::canonical_ip(ip);
    // An IPv6 link-local source names no route without its interface, and
    // a scoped address makes no gRPC URI: refused at the join, not when
    // setup dials it after the freeze.
    if super::transport::is_link_local(ip) {
        return Err(Status::failed_precondition(
            "join came from a link-local address (169.254/16 or fe80::/10), which cannot be \
             dialed back from other networks; set advertise_host",
        ));
    }
    Ok(SocketAddr::new(ip, port).to_string())
}

/// An `advertise_host` must be a bare IP address (IPv6 optionally
/// bracketed) or a host name -- never `host:port`, which would become an
/// undialable `host:port:port`.
pub fn validate_advertise_host(host: &str) -> Result<(), String> {
    // Brackets only as a matched pair around an IPv6 literal (`[::1]`);
    // a stray one is a typo, not something to trim silently.
    // An unspecified address (`0.0.0.0`, `::`) names no host: dialed back,
    // it reaches the dialer itself -- refused here, with the reason, rather
    // than as an unexplained dial-back failure on every re-join. (Loopback
    // stays: a cluster on one host advertises it on purpose.)
    let unspecified = |ip: IpAddr| -> Result<(), String> {
        if ip.is_unspecified() {
            return Err(format!(
                "advertise host {host:?} is the unspecified address, which names no host to \
                 dial back; give this node's reachable address or host name"
            ));
        }
        Ok(())
    };
    if let Some(inner) = host.strip_prefix('[').and_then(|h| h.strip_suffix(']')) {
        if let Ok(v6) = inner.parse::<std::net::Ipv6Addr>() {
            return unspecified(IpAddr::V6(v6));
        }
        return Err(format!(
            "advertise host {host:?}: brackets are only for an IPv6 address"
        ));
    }
    let bare = host;
    if let Ok(ip) = bare.parse::<IpAddr>() {
        return unspecified(ip);
    }
    let ok = !bare.is_empty()
        && bare.len() <= 253
        && bare
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '.' || c == '_');
    if ok {
        Ok(())
    } else {
        Err(format!(
            "advertise host {host:?} must be an IP address or a host name, without a port"
        ))
    }
}

/// Record what probing listed shard `addr` found: a proven id, or (for one
/// that answered without a proof) when, so it is asked again only every
/// [`UNPROVEN_REPROBE`]; one that did not answer stays due.
fn record_listed_probe(m: &mut Membership, addr: &str, found: ListedProbe) -> Option<String> {
    match found {
        ListedProbe::Proven(id) => {
            m.listed_ids.insert(id.clone());
            m.listed_id_of.insert(addr.to_string(), id.clone());
            // It holds the secret: an endpoint at its address answering
            // without a proof later is not this shard (a downgrade).
            m.proof_required.insert(addr);
            m.listed_unprobed.retain(|a| a != addr);
            Some(id)
        }
        // Answered without a proof: no secret NOW (the usual listed shard)
        // -- but it may be restarted with one and join, so it stays on the
        // list, asked again at most every UNPROVEN_REPROBE (not on every
        // join: nothing would change).
        ListedProbe::Unproven => {
            m.unproven_at
                .insert(addr.to_string(), std::time::Instant::now());
            None
        }
        ListedProbe::Mismatched(why) => {
            if m.mismatch_warned.insert(addr.to_string()) {
                tracing::warn!(
                    "listed shard {addr} cannot be identified: {why}; its joins may take \
                     joined slots"
                );
            }
            None
        }
        ListedProbe::Unreachable => None,
    }
}

/// What probing a listed shard's identity found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ListedProbe {
    /// The shard proved this instance id with the cluster secret, at the
    /// address dialed (one that joins).
    Proven(String),
    /// It answered but proved nothing -- a shard without the secret (one
    /// that never joins), or anyone repeating an id: nothing to learn,
    /// now or later.
    Unproven,
    /// It sent a proof that is not trusted -- made for another address
    /// (NAT, a multi-homed shard, or a relay) or under another secret. It
    /// does hold A secret, so it may join: asked again, and the reason
    /// reported once.
    Mismatched(String),
    /// No answer (not up yet): worth asking again.
    Unreachable,
}

/// Probe the listed shard at `address` for an instance id it PROVES with the
/// cluster `secret` (`verify_address`: at the address dialed). An
/// unauthenticated `Health` answer is anyone's word, and these ids decide
/// which joins count as listed shards.
pub(crate) async fn probe_instance(
    address: &str,
    secret: &Secret,
    verify_address: bool,
    cluster: &str,
) -> ListedProbe {
    let timeout = Duration::from_secs(3);
    let creds = super::shard_auth::ShardCredentials {
        secret: secret.clone(),
        root_id: String::new(),
        verify_address,
        must_prove: Default::default(),
        cluster: cluster.to_string(),
    };
    // The one connect-and-Health helper (it bounds the call itself).
    match tokio::time::timeout(
        timeout,
        super::shard_auth::connect(address, Some(&creds), timeout, timeout),
    )
    .await
    {
        Ok(Ok(conn)) if conn.proven => ListedProbe::Proven(conn.health.instance_id),
        Ok(Ok(conn)) => match conn.mismatch {
            Some(why) => ListedProbe::Mismatched(why),
            None => ListedProbe::Unproven,
        },
        _ => ListedProbe::Unreachable,
    }
}

pub(crate) use super::transport::canonical_socket;

/// One shard that joined.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JoinedShard {
    pub name: String,
    pub address: String,
    pub rank: u32,
    pub backend: String,
    /// The instance id the shard joined with (empty from one that sends
    /// none), so planning need not ask it again.
    pub instance_id: String,
}

/// Membership of a cluster being formed. Shared by the Join handler (which
/// adds to it) and the gatherer (which freezes it).
#[derive(Default)]
struct Membership {
    /// Every address a shard was admitted at (before or after the freeze):
    /// what the root's credentials require a proof from
    /// ([`super::shard_auth::ShardCredentials::must_prove`]), shared live.
    proof_required: super::shard_auth::ProofRequired,
    /// Members that moved after the freeze (see
    /// [`super::shard_auth::MovedShards`]), shared live.
    moved: super::shard_auth::MovedShards,
    /// Keyed by the shard's instance id (or `addr:<dial address>` for a shard
    /// that sends none): a shard that joins again -- it saw the advertisement
    /// twice, joined over mDNS and by IP, or from two interfaces -- replaces
    /// itself instead of taking a second pipeline stage.
    members: BTreeMap<String, JoinedShard>,
    /// `expected_shards`, or 0 for no cap. A join past the cap is refused
    /// even before the gatherer freezes the membership.
    capacity: usize,
    frozen: bool,
    /// Resolved addresses of shards listed in the cluster TOML. A listed
    /// shard that also joins is acknowledged but not added: it is already
    /// in the cluster and must not take a joined slot.
    listed: HashSet<SocketAddr>,
    /// Whether any shard is listed, so an empty gather is still a cluster.
    has_listed: bool,
    /// Instance ids of listed shards (from `Health`), so a listed shard is
    /// recognised even when its Join arrives from another address.
    listed_ids: HashSet<String>,
    /// Listed addresses whose id is not known yet (not up when probed).
    listed_unprobed: Vec<String>,
    /// When each listed shard last answered WITHOUT a proof (see
    /// [`Membership::reprobe_due`]).
    unproven_at: HashMap<String, std::time::Instant>,
    /// Each listed address's instance id, once probed (at start or later).
    listed_id_of: HashMap<String, String>,
    /// Re-admit a member that restarted after the freeze (see `admit`).
    readmit_restarted: bool,
    /// Listed addresses whose identity mismatch was reported (once each).
    mismatch_warned: HashSet<String>,
    /// The cluster secret, for the listed-shard probes (only ids a shard
    /// proves with it count), and whether the proof must name the address
    /// dialed (`verify_root_address`).
    secret: Option<Secret>,
    verify_address: bool,
    /// The cluster formed (a listed shard's proof must name it).
    cluster: String,
    /// Join calls handled, for tests that pin a joiner's call rate.
    #[cfg(test)]
    calls: usize,
}

/// The `ClusterService` a root runs while it gathers shards.
#[derive(Clone)]
pub struct JoinService {
    cluster: String,
    /// See [`DiscoveryConfig::verify_root_address`].
    verify_root_address: bool,
    /// The cluster secret: joins must prove it, accepted replies prove it.
    secret: Secret,
    /// This root's per-run id, returned in every reply and advertised.
    root_id: String,
    members: Arc<Mutex<Membership>>,
    events: mpsc::UnboundedSender<()>,
    /// Each verified claim is acted on once (see [`ReplayGuard`]).
    replay: Arc<ReplayGuard>,
    /// Bounds the host-name lookups joins start (see `join_auth`).
    resolvers: Arc<tokio::sync::Semaphore>,
    /// Serializes the listed-shard re-probes concurrent joins would start,
    /// and remembers when the last one ran (see [`Self::is_listed_id`]).
    reprobe: Arc<tokio::sync::Mutex<Option<tokio::time::Instant>>>,
    /// Per (member key, first address): when that address last PROVED to
    /// be the member, so a multi-homed shard's periodic re-joins from its
    /// other interface do not each pay a connect and a Health probe.
    first_proven: Arc<Mutex<HashMap<(String, String), tokio::time::Instant>>>,
    /// See `JoinServerOptions::verify_dial_back`.
    verify_dial_back: bool,
    /// New members verified (dialed back) at once, overall and per source
    /// host -- the gateway's caps (see `join_auth`).
    in_progress: Arc<tokio::sync::Semaphore>,
    per_source: Arc<Mutex<HashMap<IpAddr, usize>>>,
}

impl JoinService {
    /// The refusal of a claim that did not verify (or was replayed): no root
    /// id, no proof -- nothing a shard may act on.
    fn refuse_unverified() -> Response<JoinResponse> {
        Response::new(JoinResponse {
            accepted: false,
            message: "this shard could not be verified with the cluster secret".into(),
            ..JoinResponse::default()
        })
    }

    /// A refusal of a VERIFIED claim, proven like every such reply -- over
    /// the cluster the SHARD named (what it verifies against).
    fn refuse_proven(&self, req: &JoinRequest, message: String) -> Response<JoinResponse> {
        Response::new(prove(
            &self.secret,
            &req.cluster,
            &req.nonce,
            &self.root_id,
            JoinResponse {
                accepted: false,
                message,
                ..JoinResponse::default()
            },
        ))
    }
}

/// Bound on re-probing not-yet-known listed shards during a Join.
const JOIN_REPROBE_BUDGET: Duration = Duration::from_secs(2);

/// The deadline a shard gives a (non-probe) Join: the root's worst case --
/// a wait for a resolver and the lookup itself (`join_auth`), a listed-shard
/// re-probe, the keep-first probe and the dial-back probe (3 s each) -- plus
/// a margin.
const JOIN_DEADLINE: Duration = Duration::from_secs(
    // (the re-probe twice: a join may wait for another's to finish first)
    2 * join_auth::RESOLVE_TIMEOUT.as_secs() + 2 * JOIN_REPROBE_BUDGET.as_secs() + 2 * 3 + 4,
);

impl JoinService {
    /// Whether `id` is a listed shard's instance id. Listed shards that were
    /// not up when the service started are probed again, but only for an id
    /// not already known as a joined member.
    async fn is_listed_id(&self, id: &str) -> bool {
        let pending = {
            let m = super::lock(&self.members);
            if m.listed_ids.contains(id) {
                return true;
            }
            // Nothing to learn for a known member, or once the cluster is
            // formed (the join is refused anyway).
            let due = m.reprobe_due();
            if due.is_empty() || m.frozen || m.members.contains_key(&format!("id:{id}")) {
                return false;
            }
            due
        };
        // One re-probe at a time, at most every JOIN_REPROBE_BUDGET: many
        // shards joining at once share it (a join arriving while one runs
        // waits for its answers) instead of each probing every listed
        // shard. Bounded well inside a joiner's request deadline and a short
        // settle window: an unreachable listed shard must not stall every
        // new join. Per probe, so one unreachable listed shard does not
        // throw away the answers of the others.
        let mut last = self.reprobe.lock().await;
        if last.is_some_and(|t| t.elapsed() < JOIN_REPROBE_BUDGET) {
            drop(last);
            return super::lock(&self.members).listed_ids.contains(id);
        }
        let secret = &self.secret;
        let verify = self.verify_root_address;
        let cluster = self.cluster.as_str();
        let probes = futures::future::join_all(pending.iter().map(|a| async move {
            tokio::time::timeout(
                JOIN_REPROBE_BUDGET,
                probe_instance(a, secret, verify, cluster),
            )
            .await
            .unwrap_or(ListedProbe::Unreachable)
        }))
        .await;
        let mut m = super::lock(&self.members);
        // Stamped when the answers are in, so joins that queued behind this
        // probe share them instead of each starting another.
        *last = Some(tokio::time::Instant::now());
        for (addr, found) in pending.iter().zip(probes) {
            record_listed_probe(&mut m, addr, found);
        }
        m.listed_ids.contains(id)
    }
}

#[tonic::async_trait]
impl ClusterService for JoinService {
    async fn join(&self, request: Request<JoinRequest>) -> Result<Response<JoinResponse>, Status> {
        let peer = request.remote_addr();
        let local = request.local_addr().map(canonical_socket);
        let req = request.into_inner();
        // Before anything else: the joiner must hold the secret. A host
        // without it learns nothing and costs the root one HMAC (no copy:
        // `shard_claim` covers every field but the claim itself).
        let signed = join_auth::join_well_formed(
            &req.nonce,
            &[
                (&req.instance_id, join_auth::MAX_ID_LEN),
                (&req.shard_name, join_auth::MAX_NAME_LEN),
                (&req.cluster, join_auth::MAX_NAME_LEN),
                (&req.backend_name, join_auth::MAX_NAME_LEN),
                (&req.advertise_host, join_auth::MAX_HOST_LEN),
                (&req.root_address, join_auth::MAX_HOST_LEN),
            ],
        ) && tags_match(&shard_claim(&self.secret, &req), &req.claim);
        if !signed {
            tracing::debug!("join from {peer:?} without a valid claim");
            return Ok(Self::refuse_unverified());
        }
        // ...made for this root (a claim a shard sent to some other, fake,
        // root earns nothing here, not even a proven refusal), and used
        // once, while fresh: the gate both Join services share (see
        // `join_auth`).
        let gate = join_auth::ClaimGate {
            replay: &self.replay,
            verify: self.verify_root_address,
            claimed: &req.root_address,
            local,
            advertise_host: &req.advertise_host,
            nonce: &req.nonce,
            issued_at_ms: req.issued_at_ms,
            service: "root",
            verify_setting: "verify_root_address",
            advertise_flag: "--advertise-host HOST",
        };
        match join_auth::gate_claim(&gate, &format!("{peer:?}")) {
            Ok(()) => {}
            Err(join_auth::GateRefusal::Unverified) => {
                return Ok(Self::refuse_unverified());
            }
            Err(join_auth::GateRefusal::Proven(message)) => {
                return Ok(self.refuse_proven(&req, message));
            }
            Err(join_auth::GateRefusal::Busy) => {
                return Err(Status::resource_exhausted("too many joins; retry shortly"));
            }
        }
        let nonce = req.nonce.clone();
        // Proven over the cluster the shard named: what it checks the proof
        // against (a "wrong cluster" refusal must verify too).
        let cluster = req.cluster.clone();
        let reply = self.admit(peer, req).await?.into_inner();
        // Every reply to a verified claim is proven, refusals included, so
        // a shard acts only on what this root really said.
        Ok(Response::new(prove(
            &self.secret,
            &cluster,
            &nonce,
            &self.root_id,
            reply,
        )))
    }
}

impl JoinService {
    /// Take this join's slots for an outbound probe: at most
    /// [`join_auth::MAX_JOINS_PER_SOURCE`] per source host and
    /// [`join_auth::MAX_CONCURRENT_JOINS`] overall, refused (not queued) when
    /// full -- the gateway's caps.
    fn join_slots(&self, peer: Option<SocketAddr>) -> Result<join_auth::JoinSlots<'_>, Status> {
        // A join with no peer address (a transport without TCP connect
        // info) shares ONE per-source slot with every other such join,
        // rather than escaping the per-source cap.
        join_auth::take_join_slots(
            &self.per_source,
            &self.in_progress,
            Some(
                peer.map(|p| super::transport::canonical_ip(p.ip()))
                    .unwrap_or(IpAddr::V4(std::net::Ipv4Addr::UNSPECIFIED)),
            ),
        )
    }

    /// The Join handler proper, for a request whose claim verified.
    async fn admit(
        &self,
        peer: Option<SocketAddr>,
        req: JoinRequest,
    ) -> Result<Response<JoinResponse>, Status> {
        // The one reply shape for this handler; `join` adds the root id and
        // the proof to every reply (`prove`, which `refuse_proven` uses too).
        let reply = |accepted: bool, message: String, assigned_address: &str| {
            Ok(Response::new(JoinResponse {
                accepted,
                message,
                assigned_address: assigned_address.to_string(),
                ..JoinResponse::default()
            }))
        };
        let refuse = |message: String| reply(false, message, "");
        let accept = |message: &str, assigned_address: &str| {
            reply(true, message.to_string(), assigned_address)
        };
        if req.cluster != self.cluster {
            return refuse(format!(
                "this root forms cluster {:?}, not {:?}",
                self.cluster, req.cluster
            ));
        }
        if req.protocol_version != PROTOCOL_VERSION {
            return refuse(format!(
                "shard speaks distributed protocol {} but this root speaks {PROTOCOL_VERSION}; \
                 run the same llama-rs version on every node",
                req.protocol_version
            ));
        }
        if req.probe {
            // "Which root are you?" -- nothing is joined.
            return accept("probe", "");
        }
        // A verified claim this root cannot dial back (no peer address, a
        // bad port or host): refused in the root's proven word, not as a
        // bare error the shard would take for a wrong secret.
        let address = match dial_address(peer, &req) {
            Ok(a) => a,
            Err(status) => return refuse(status.message().to_string()),
        };
        // A listed shard by its proven id: accepted before any host-name
        // lookup (a listed shard's periodic re-join need not cost one).
        if !req.instance_id.is_empty() && self.is_listed_id(&req.instance_id).await {
            return accept("this shard is listed in the cluster config", &address);
        }
        // A host-name advertise_host is resolved ONCE, here, to the literal
        // the cluster will dial: the listed and duplicate checks below then
        // compare real addresses, and a name re-resolving differently later
        // cannot send the shard's layers to another host.
        // Bounded like the gateway's (one shared resolver, see `join_auth`).
        let address = match join_auth::resolve_bounded(&address, &self.resolvers).await {
            Ok(literal) => literal.to_string(),
            Err(join_auth::ResolveFailure::Busy) => {
                return Err(Status::resource_exhausted(
                    "too many joins in progress; retry shortly",
                ));
            }
            Err(join_auth::ResolveFailure::Unresolved) => {
                // A member re-joining (its proven id already admitted) keeps
                // the address it was admitted at: a resolver hiccup on a
                // routine re-join must not refuse -- in this root's proven
                // word -- the shard it is serving, which would then let go.
                let recorded = (!req.instance_id.is_empty())
                    .then(|| {
                        super::lock(&self.members)
                            .members
                            .get(&format!("id:{}", req.instance_id))
                            .map(|m| m.address.clone())
                    })
                    .flatten();
                match recorded {
                    Some(address) => {
                        tracing::warn!(
                            "shard {}'s advertise_host did not resolve on its re-join; keeping \
                             its admitted address {address}",
                            req.instance_id
                        );
                        address
                    }
                    None => {
                        return refuse("advertise_host could not be resolved".to_string());
                    }
                }
            }
        };
        let name = if req.shard_name.is_empty() {
            address.clone()
        } else {
            req.shard_name.clone()
        };
        if let Ok(sock) = address.parse::<SocketAddr>()
            && super::lock(&self.members)
                .listed
                .contains(&canonical_socket(sock))
        {
            return accept("this shard is listed in the cluster config", &address);
        }
        let key = if req.instance_id.is_empty() {
            format!("addr:{address}")
        } else {
            format!("id:{}", req.instance_id)
        };
        let joined = JoinedShard {
            name: name.clone(),
            address: address.clone(),
            rank: req.rank,
            backend: req.backend_name.clone(),
            instance_id: req.instance_id.clone(),
        };
        // The same shard process joining again from another source address
        // on the same port, with no advertise_host: a multi-homed shard
        // (mDNS over one interface, the by-IP path over another) -- or one
        // whose address really changed. Its first address stays while that
        // address still PROVES to be this process; otherwise the new one is
        // taken (a dead address must not be planned).
        let same_port = |a: &str, b: &str| {
            a.parse::<SocketAddr>()
                .ok()
                .zip(b.parse::<SocketAddr>().ok())
                .is_some_and(|(a, b)| a.port() == b.port())
        };
        let first_address = {
            let m = super::lock(&self.members);
            m.members
                .get(&key)
                .map(|e| e.address.clone())
                .filter(|old| {
                    *old != joined.address
                        && req.advertise_host.is_empty()
                        && same_port(old, &joined.address)
                })
        };
        // Held across this join's outbound probes (keep-first and dial-back):
        // both are bounded by the same caps.
        let mut slots: Option<join_auth::JoinSlots<'_>> = None;
        let keep_first = match &first_address {
            Some(old) if !req.instance_id.is_empty() => {
                let cache_key = (key.clone(), old.clone());
                let recently = super::lock(&self.first_proven)
                    .get(&cache_key)
                    .is_some_and(|at| at.elapsed() < FIRST_PROVEN_TTL);
                recently || {
                    // Caps full: a known member's routine re-join is not
                    // refused for it -- it stays where it was (its first
                    // address), unprobed this time.
                    match self.join_slots(peer) {
                        Ok(taken) => slots = Some(taken),
                        Err(_) => return accept("already a member", old),
                    }
                    let proven = matches!(
                        probe_instance(old, &self.secret, self.verify_root_address, &self.cluster)
                            .await,
                        ListedProbe::Proven(id) if id == req.instance_id
                    );
                    let mut cache = super::lock(&self.first_proven);
                    if proven {
                        // At most one entry per member (its first address).
                        cache.retain(|(k, _), _| *k != cache_key.0);
                        cache.insert(cache_key, tokio::time::Instant::now());
                    } else {
                        cache.remove(&cache_key);
                    }
                    proven
                }
            }
            _ => false,
        };
        // A NEW member (or one at a new address) is dialed back and must
        // prove, there, the instance id its claim names: a claim captured
        // off the wire and replayed first (or to a restarted root, whose
        // replay memory is gone) carries the real shard's id but dials back
        // to the replayer, which cannot prove it -- so it enrols nothing.
        let known_here = super::lock(&self.members)
            .members
            .get(&key)
            .is_some_and(|e| e.address == address);
        if self.verify_dial_back && !known_here && !keep_first && req.instance_id.is_empty() {
            // Nothing to verify at the dial-back address: such a join
            // (an older shard build) cannot be told from a replayed one.
            return refuse(
                "this root verifies a new member by its instance id, and this shard sent none: \
                 run the same llama-rs version on every node"
                    .to_string(),
            );
        }
        let mut dialed_back = false;
        if self.verify_dial_back && !known_here && !keep_first {
            // Bounded like the gateway's: each costs a dial-back, so a burst
            // of joins naming unreachable hosts is refused, not queued.
            if slots.is_none() {
                slots = Some(self.join_slots(peer)?);
            }
            let proven = match probe_instance(
                &address,
                &self.secret,
                self.verify_root_address,
                &self.cluster,
            )
            .await
            {
                ListedProbe::Proven(id) => id == req.instance_id,
                _ => false,
            };
            dialed_back = proven;
            // A member already admitted (its proven id, at another address):
            // a failed dial-back is no verdict on its membership -- a switch
            // flap, a busy link -- so it is told to retry, never refused in
            // this root's proven word (which would make it let this root go).
            if !proven && super::lock(&self.members).members.contains_key(&key) {
                tracing::debug!(
                    "member {:?} could not be dialed back at {address} right now; it retries",
                    req.instance_id
                );
                return Err(Status::unavailable(
                    "this root could not dial the shard back right now; retry shortly",
                ));
            }
            if !proven {
                tracing::info!(
                    "join of shard '{name}' refused: {address} does not prove instance {:?}",
                    req.instance_id
                );
                return refuse(format!(
                    "this root dialed {address} back and it did not prove this shard's \
                     instance id (is the shard's service reachable there? behind NAT, set \
                     --advertise-host)"
                ));
            }
        }
        // The probes are done: the slots go back before the table is touched.
        drop(slots);
        let changed = {
            let mut m = super::lock(&self.members);
            #[cfg(test)]
            {
                m.calls += 1;
            }
            let existing = m.members.get(&key).cloned();
            // Keep the first address (see above): flipping would move the
            // pipeline's traffic to whichever path re-joined last and keep
            // resetting the settle timer. (A new PORT is the shard's own
            // word -- it moved its service -- and is taken.)
            if keep_first
                && let Some(member) = existing
                    .as_ref()
                    .filter(|e| first_address.as_deref() == Some(e.address.as_str()))
            {
                return accept("already a member", &member.address);
            }
            // The dial-back was skipped on what the table said a moment ago
            // (this member, at this address): another join may have changed
            // it since. An address never proven is never recorded -- retry.
            if self.verify_dial_back
                && !dialed_back
                && existing.as_ref().map(|e| e.address.as_str()) != Some(address.as_str())
            {
                return Err(Status::unavailable(
                    "the membership changed during this join; retry",
                ));
            }
            if let Some(member) = existing.as_ref().filter(|_| m.frozen) {
                // The same process (its proven id), proven just now at a NEW
                // address while its old one no longer proves it (else it
                // was kept above): it moved -- a new lease, another
                // interface. Its stage follows it there.
                if member.address != address && dialed_back {
                    m.moved.record(&key, &member.address, &address);
                    m.proof_required.insert(&address);
                    if let Some(entry) = m.members.get_mut(&key) {
                        entry.address = address.clone();
                    }
                    tracing::info!(
                        "shard '{}' moved from {} to {address}; its stage follows it",
                        member.name,
                        member.address
                    );
                    return accept("moved: re-joined at a new address", &address);
                }
                // Already a member: an idempotent re-join is fine.
                return accept("already a member", &member.address);
            }
            // Only one process can listen on an ip:port, so another member
            // at this dial address is this shard's previous run (restarted,
            // new instance id): the newest join supersedes it, and it never
            // counts against the cap. Only before the freeze -- a formed
            // cluster keeps the members it was planned with.
            let superseded: Vec<String> = m
                .members
                .iter()
                .filter(|(k, j)| **k != key && j.address == address)
                .map(|(k, _)| k.clone())
                .collect();
            if !m.frozen {
                for k in &superseded {
                    if let Some(old) = m.members.remove(k)
                        && (old.name != joined.name || old.backend != joined.backend)
                    {
                        tracing::warn!(
                            "shards '{}' and '{}' both join as {address}: shards behind one \
                             NAT or source address need --advertise-host",
                            old.name,
                            joined.name
                        );
                    }
                }
            }
            // A member that restarted after the freeze (same dial address,
            // same name, new instance id) lost its layers, and the running
            // pipeline has no live reload. By default it is refused, so it
            // is free to join another root rather than stay held by one that
            // cannot use it. Only when the caller recovers shards itself
            // (`RootAdvertisement::readmit_restarted_shards`) is it
            // re-admitted in place -- held by this root again, so recovery's
            // reconfigure and reload reach it.
            if m.frozen
                && m.readmit_restarted
                && let [old_key] = superseded.as_slice()
                && m.members
                    .get(old_key)
                    .is_some_and(|old| old.name == joined.name)
            {
                m.members.remove(old_key);
                m.proof_required.insert(&joined.address);
                // A member that had moved keeps its stage's plan across the
                // restart (a later move is recorded against it).
                m.moved.rekey(old_key, &key);
                m.members.insert(key, joined.clone());
                tracing::info!(
                    "shard '{name}' at {address} restarted and re-joined cluster '{}'",
                    self.cluster
                );
                return accept("re-joined after a restart", &address);
            }
            if m.frozen {
                // The same shard back at ANOTHER address (its port changed):
                // a planned stage keeps its address, so say what will work.
                if let Some(old) = m
                    .members
                    .values()
                    .find(|j| j.name == joined.name && j.address != address)
                {
                    tracing::warn!(
                        "shard '{}' re-joined cluster '{}' from {address}, but it is a member \
                         at {}: restart it there (the same --port) to be recovered",
                        joined.name,
                        self.cluster,
                        old.address
                    );
                    return refuse(format!(
                        "cluster {:?} is formed with this shard at {}; a restarted member is \
                         re-admitted only at that address (restart it with the same --port)",
                        self.cluster, old.address
                    ));
                }
                return refuse(format!(
                    "cluster {:?} is already formed with {} shard(s) (a shard that restarted \
                     since lost its layers); restart the root to re-form it with this shard",
                    self.cluster,
                    m.members.len()
                ));
            }
            if existing.is_none() && m.capacity > 0 && m.members.len() >= m.capacity {
                return refuse(format!(
                    "cluster {:?} already has all {} expected shard(s)",
                    self.cluster, m.capacity
                ));
            }
            m.proof_required.insert(&joined.address);
            m.members.insert(key, joined.clone());
            let changed = !superseded.is_empty() || existing.as_ref() != Some(&joined);
            if changed {
                // Sent under the lock: the gatherer, which freezes under it
                // only with no event queued, never freezes past this join
                // undecided.
                let _ = self.events.send(());
            }
            changed
        };
        if !changed {
            // A periodic re-join with nothing new must not reset the
            // gatherer's settle timer.
            return accept("already a member", &address);
        }
        tracing::info!(
            "shard '{name}' ({}) joined cluster '{}' from {address}",
            if req.backend_name.is_empty() {
                "?"
            } else {
                &req.backend_name
            },
            self.cluster
        );
        accept(&format!("joined cluster {:?}", self.cluster), &address)
    }
}

/// How long a member's first address, once it proved to be the member, is
/// kept without probing it again on a re-join from another interface.
const FIRST_PROVEN_TTL: Duration = Duration::from_secs(60);

/// How often a listed shard that answers WITHOUT a proof (no secret -- the
/// usual listed shard) is asked again, in case it was restarted with one.
const UNPROVEN_REPROBE: Duration = Duration::from_secs(60);

impl Membership {
    /// The listed shards worth probing now: not identified yet, and not
    /// answered unproven within [`UNPROVEN_REPROBE`].
    fn reprobe_due(&self) -> Vec<String> {
        self.listed_unprobed
            .iter()
            .filter(|a| {
                self.unproven_at
                    .get(*a)
                    .is_none_or(|at| at.elapsed() >= UNPROVEN_REPROBE)
            })
            .cloned()
            .collect()
    }
}

/// Order a frozen membership into pipeline order and give each a unique
/// name: `(rank, name, address)`, so a cluster forms the same way on every
/// start no matter in which order the joins happened to land.
pub fn order_members(members: impl IntoIterator<Item = JoinedShard>) -> Vec<ShardSpec> {
    let mut v: Vec<JoinedShard> = members.into_iter().collect();
    v.sort_by(|a, b| (a.rank, &a.name, &a.address).cmp(&(b.rank, &b.name, &b.address)));
    let mut taken: HashSet<String> = HashSet::new();
    v.into_iter()
        .map(|j| ShardSpec {
            name: unique_name(&j.name, &mut taken),
            address: j.address,
            layer_start: None,
            layer_end: None,
        })
        .collect()
}

/// `base` if no shard in `taken` has that name, else the first free
/// `base#k` (k = 2, 3, ...); the result is added to `taken`. The one naming
/// rule for joined shards, here and when merging them with listed ones.
pub(crate) fn unique_name(base: &str, taken: &mut HashSet<String>) -> String {
    let name = if taken.contains(base) {
        (2..)
            .map(|k| format!("{base}#{k}"))
            .find(|n| !taken.contains(n))
            .expect("an unbounded range has a free name")
    } else {
        base.to_string()
    };
    taken.insert(name.clone());
    name
}

/// Everything that keeps a root discoverable. Dropping it withdraws the
/// advertisement (a goodbye packet, so shards forget the root immediately)
/// and stops the Join service.
pub struct RootAdvertisement {
    /// The membership the Join service keeps (see
    /// [`Self::readmit_restarted_shards`]).
    members: Option<Arc<Mutex<Membership>>>,
    daemon: Option<ServiceDaemon>,
    fullname: String,
    server: Option<tokio::task::JoinHandle<()>>,
    shutdown: Option<tokio::sync::oneshot::Sender<()>>,
    /// The port the Join service is bound to.
    pub join_port: u16,
}

impl std::fmt::Debug for RootAdvertisement {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RootAdvertisement")
            .field("fullname", &self.fullname)
            .field("join_port", &self.join_port)
            .finish()
    }
}

/// Withdraw the record `fullname` (a goodbye packet) and stop `daemon`,
/// waiting briefly for the goodbye to go out first: a process exiting right
/// after would otherwise race it, and peers would keep the record for its
/// whole TTL (dialing a dead port, or a new run that now holds it).
pub(crate) fn withdraw(daemon: ServiceDaemon, fullname: &str) {
    if let Ok(status) = daemon.unregister(fullname) {
        let wait = || {
            let _ = status.recv_timeout(Duration::from_millis(500));
        };
        // Dropped from async code: a blocking wait must not stall a runtime
        // worker, so hand it the blocking-section treatment.
        match tokio::runtime::Handle::try_current() {
            Ok(h) if h.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread => {
                tokio::task::block_in_place(wait)
            }
            _ => wait(),
        }
    }
    let _ = daemon.shutdown();
}

impl RootAdvertisement {
    /// Re-admit a member that restarts after the cluster formed (same
    /// address and name), so it stays held by this root -- for a caller
    /// that recovers such shards (reconfigure and reload, e.g. with
    /// [`super::fault::RecoveryManager`]). Off by default: a restarted shard
    /// lost its layers, so without recovery it is better free to join
    /// another root.
    pub fn readmit_restarted_shards(&self) {
        self.set_readmit_restarted(true);
    }

    /// Where moved members are reached now (see
    /// [`super::shard_auth::MovedShards`]); empty when every shard is listed.
    pub fn moved_shards(&self) -> super::shard_auth::MovedShards {
        self.members
            .as_ref()
            .map(|m| super::lock(m).moved.clone())
            .unwrap_or_default()
    }

    /// Turn re-admission of restarted members on or off (see
    /// [`Self::readmit_restarted_shards`]). Setup turns it on while it runs
    /// (nothing is loaded yet, so a member that restarts meanwhile simply
    /// re-joins and is set up afresh) and leaves it on when fault recovery
    /// follows (see `ReadmitDuringSetup`).
    pub(crate) fn set_readmit_restarted(&self, on: bool) {
        if let Some(m) = &self.members {
            super::lock(m).readmit_restarted = on;
        }
    }
}

impl Drop for RootAdvertisement {
    fn drop(&mut self) {
        if let Some(d) = self.daemon.take() {
            withdraw(d, &self.fullname);
        }
        if let Some(tx) = self.shutdown.take() {
            let _ = tx.send(());
        }
        if let Some(h) = self.server.take() {
            h.abort();
        }
    }
}

/// A Join service bound and running, before any advertisement.
struct JoinServer {
    /// What each listed address resolved to, in `listed` order.
    listed_resolved: Vec<Vec<SocketAddr>>,
    members: Arc<Mutex<Membership>>,
    events: mpsc::UnboundedReceiver<()>,
    port: u16,
    server: tokio::task::JoinHandle<()>,
    shutdown: tokio::sync::oneshot::Sender<()>,
}

/// How a root's Join service is set up.
struct JoinServerOptions<'a> {
    cluster: &'a str,
    secret: Secret,
    verify_root_address: bool,
    root_id: &'a str,
    /// The interface to listen on (`::`: every IPv4 and IPv6 address).
    bind: &'a str,
    port: u16,
    capacity: usize,
    listed: &'a [String],
    /// Dial a new member back and require it to prove its claimed instance
    /// id before admitting it (see `JoinService::admit`). Always on outside
    /// unit tests, which join with placeholder shard addresses.
    verify_dial_back: bool,
}

/// [`start_join_server_with`] on every interface (tests: placeholder shard
/// addresses, so no dial-back check -- `the_root_dials_a_new_member_back`
/// covers it).
#[cfg(test)]
async fn start_join_server(
    cluster: &str,
    secret: Secret,
    verify_root_address: bool,
    root_id: &str,
    port: u16,
    capacity: usize,
    listed: &[String],
) -> DistributedResult<JoinServer> {
    start_join_server_with(JoinServerOptions {
        cluster,
        secret,
        verify_root_address,
        root_id,
        bind: "::",
        port,
        capacity,
        listed,
        verify_dial_back: false,
    })
    .await
}

/// Every socket address `address` (`host:port`, optionally `http://`)
/// resolves to, unmapped; empty (with a warning) when it does not resolve
/// within 3 s.
pub(crate) async fn resolve_all(address: &str) -> Vec<SocketAddr> {
    // The one resolver (same order, same de-duplication as the dial path);
    // a failure here is a warning and an empty list.
    resolve_literals(super::transport::strip_http(address))
        .await
        .unwrap_or_else(|e| {
            tracing::warn!("{e}");
            Vec::new()
        })
}

async fn start_join_server_with(opts: JoinServerOptions<'_>) -> DistributedResult<JoinServer> {
    let JoinServerOptions {
        cluster,
        secret,
        verify_root_address,
        root_id,
        bind,
        port,
        capacity,
        listed,
        verify_dial_back,
    } = opts;
    // All at once: a slow name costs its 3 s once, not once per shard.
    let listed_resolved: Vec<Vec<SocketAddr>> =
        futures::future::join_all(listed.iter().map(|a| resolve_all(a))).await;
    let listed_addrs: HashSet<SocketAddr> = listed_resolved.iter().flatten().copied().collect();
    // `::` is every IPv4 and IPv6 address, so `--root [v6]` works too.
    let listener =
        super::transport::bind_listener(bind.trim_matches(|c| c == '[' || c == ']'), port).await?;
    let port = listener.local_addr()?.port();
    let probes = futures::future::join_all(
        listed
            .iter()
            .map(|a| probe_instance(a, &secret, verify_root_address, cluster)),
    )
    .await;
    let mut listed_ids = HashSet::new();
    let mut listed_unprobed = Vec::new();
    let mut unproven_at = HashMap::new();
    let mut listed_id_of = HashMap::new();
    for (addr, found) in listed.iter().zip(probes) {
        match found {
            ListedProbe::Proven(id) => {
                listed_ids.insert(id.clone());
                listed_id_of.insert(addr.clone(), id);
            }
            // It answered without proving anything: a shard with no secret
            // never joins, so there is nothing to ask it again.
            // Without the secret now; it may be restarted with it and join,
            // so it is asked again (rate-limited) when an unknown id joins.
            ListedProbe::Unproven => {
                listed_unprobed.push(addr.clone());
                unproven_at.insert(addr.clone(), std::time::Instant::now());
            }
            // It holds a secret, so it may join: ask again later (the join
            // path reports the reason).
            ListedProbe::Mismatched(why) => {
                tracing::warn!(
                    "listed shard {addr} cannot be identified: {why}; its joins may take \
                     joined slots"
                );
                listed_unprobed.push(addr.clone());
            }
            ListedProbe::Unreachable => listed_unprobed.push(addr.clone()),
        }
    }
    // Listed shards that PROVED the secret must keep proving it (see
    // `record_listed_probe`).
    let proof_required = super::shard_auth::ProofRequired::default();
    for addr in listed_id_of.keys() {
        proof_required.insert(addr);
    }
    let members = Arc::new(Mutex::new(Membership {
        proof_required,
        capacity,
        listed: listed_addrs,
        has_listed: !listed.is_empty(),
        listed_ids,
        listed_unprobed,
        unproven_at,
        listed_id_of,
        secret: Some(secret.clone()),
        verify_address: verify_root_address,
        cluster: cluster.to_string(),
        ..Membership::default()
    }));
    let (tx, rx) = mpsc::unbounded_channel();
    let svc = JoinService {
        cluster: cluster.to_string(),
        verify_root_address,
        secret,
        root_id: root_id.to_string(),
        members: Arc::clone(&members),
        events: tx,
        replay: Arc::default(),
        reprobe: Arc::default(),
        first_proven: Arc::default(),
        verify_dial_back,
        in_progress: Arc::new(tokio::sync::Semaphore::new(join_auth::MAX_CONCURRENT_JOINS)),
        per_source: Arc::default(),
        resolvers: Arc::new(tokio::sync::Semaphore::new(
            join_auth::MAX_CONCURRENT_RESOLVES,
        )),
    };
    let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
    let server = tokio::spawn(async move {
        let incoming = super::transport::incoming(listener);
        if let Err(e) = super::transport::server()
            .add_service(ClusterServiceServer::new(svc))
            .serve_with_incoming_shutdown(incoming, async {
                let _ = stop_rx.await;
            })
            .await
        {
            tracing::warn!("mDNS join service stopped: {e}");
        }
    });
    Ok(JoinServer {
        listed_resolved,
        members,
        events: rx,
        port,
        server,
        shutdown: stop_tx,
    })
}

/// Wait for joins per `cfg`, then freeze and return the membership.
/// How long the gather waits, at least, after giving a joined slot back to
/// a listed shard (see [`reconcile_listed`]).
const RECLAIM_GRACE: Duration = Duration::from_secs(15);

/// Ask the listed shards not identified yet (not up when probed) for their
/// instance ids; one that joined meanwhile was admitted as a joined member
/// (its Join's re-probe missed it) -- it leaves the joined set, freeing the
/// slot. Returns how many members left.
async fn reconcile_listed(members: &Arc<Mutex<Membership>>) -> usize {
    let (pending, secret, verify, cluster) = {
        let m = super::lock(members);
        (
            m.reprobe_due(),
            m.secret.clone(),
            m.verify_address,
            m.cluster.clone(),
        )
    };
    let Some(secret) = secret else {
        return 0;
    };
    let secret = &secret;
    if pending.is_empty() {
        return 0;
    }
    let cluster = cluster.as_str();
    let probes = futures::future::join_all(pending.iter().map(|a| async move {
        tokio::time::timeout(
            JOIN_REPROBE_BUDGET,
            probe_instance(a, secret, verify, cluster),
        )
        .await
        .unwrap_or(ListedProbe::Unreachable)
    }))
    .await;
    let mut m = super::lock(members);
    let mut moved = 0;
    for (addr, found) in pending.iter().zip(probes) {
        let Some(id) = record_listed_probe(&mut m, addr, found) else {
            continue;
        };
        if let Some(j) = m.members.remove(&format!("id:{id}")) {
            tracing::info!(
                "shard '{}' at {} is the listed shard {addr}; it takes no joined slot",
                j.name,
                j.address
            );
            moved += 1;
        }
    }
    moved
}

async fn gather(
    members: &Arc<Mutex<Membership>>,
    events: &mut mpsc::UnboundedReceiver<()>,
    cfg: &DiscoveryConfig,
    port: u16,
) -> DistributedResult<Vec<ShardSpec>> {
    let mut deadline = tokio::time::Instant::now() + Duration::from_secs(cfg.timeout_secs);
    let settle = Duration::from_secs(cfg.settle_secs);
    let count = || super::lock(members).members.len();
    'decide: loop {
        loop {
            let n = count();
            if cfg.expected_shards > 0 && n >= cfg.expected_shards {
                // A listed shard still starting when the root began may have
                // joined since and been taken for a joined one: give its slot
                // back before freezing, and keep waiting for the real one.
                let reclaimed = reconcile_listed(members).await;
                if reclaimed > 0 {
                    // A slot was given back late in the window: the shard that
                    // should fill it gets time to, rather than a near deadline.
                    let grace = settle.max(RECLAIM_GRACE);
                    let extended = tokio::time::Instant::now() + grace;
                    if extended > deadline {
                        tracing::info!(
                            "cluster '{}': {reclaimed} joined slot(s) went back to listed shards; \
                         waiting {grace:?} more for the remaining shard(s)",
                            cfg.cluster
                        );
                        deadline = extended;
                    }
                    continue;
                }
                break;
            }
            // With no target, the membership is final once it has been stable
            // for `settle` -- measured from the latest join.
            // With listed shards and no target, joins are optional extras: the
            // same quiet `settle` ends the wait even before anyone joined.
            let has_listed = super::lock(members).has_listed;
            let wait_until = if cfg.expected_shards == 0 && (n > 0 || has_listed) {
                (tokio::time::Instant::now() + settle).min(deadline)
            } else {
                deadline
            };
            match tokio::time::timeout_at(wait_until, events.recv()).await {
                Ok(Some(())) => continue,
                Ok(None) => {
                    return Err(DistributedError::Config(format!(
                        "the join service for cluster '{}' stopped while gathering shards",
                        cfg.cluster
                    )));
                }
                Err(_) if cfg.expected_shards == 0 && n > 0 => break,
                // Joins were optional extras on top of listed shards.
                Err(_) if cfg.expected_shards == 0 && super::lock(members).has_listed => {
                    tracing::info!(
                        "cluster '{}': no extra shard joined within {}s; using the listed ones",
                        cfg.cluster,
                        cfg.settle_secs
                    );
                    break;
                }
                Err(_) => {
                    let joined: Vec<String> = super::lock(members)
                        .members
                        .values()
                        .map(|j| format!("{} ({})", j.name, j.address))
                        .collect();
                    let mdns_hint = if cfg.mdns {
                        format!(
                            "Start shards with `llama-rs shard --mdns --cluster {}` on the same LAN \
                         (UDP 5353 multicast must not be filtered), or ",
                            cfg.cluster
                        )
                    } else {
                        "Start shards ".to_string()
                    };
                    return Err(DistributedError::Config(format!(
                        "discovery for cluster '{}' timed out after {}s with {} of {} shard(s) \
                     joined [{}]. {mdns_hint}with `--root <root-ip>:{port} --cluster {}` from \
                     anywhere that can reach this node",
                        cfg.cluster,
                        cfg.timeout_secs,
                        joined.len(),
                        if cfg.expected_shards == 0 {
                            "at least 1".to_string()
                        } else {
                            cfg.expected_shards.to_string()
                        },
                        joined.join(", "),
                        cfg.cluster,
                    )));
                }
            }
        }
        // Freeze only the membership the decision was made on: a join that
        // landed since (its event is queued) is weighed first -- the settle
        // timer restarts, a listed shard that took a slot is reconciled.
        let mut m = super::lock(members);
        let mut changed = false;
        while events.try_recv().is_ok() {
            changed = true;
        }
        if changed {
            drop(m);
            continue 'decide;
        }
        m.frozen = true;
        return Ok(order_members(m.members.values().cloned()));
    }
}

/// Register the root's DNS-SD record. Returns the daemon (dropping or
/// shutting it down withdraws the record) and the record's full name.
fn advertise_root(
    cfg: &DiscoveryConfig,
    root_id: &str,
    port: u16,
) -> DistributedResult<(ServiceDaemon, String)> {
    advertise(
        "root",
        &cfg.cluster,
        root_id,
        &[("proto", PROTOCOL_VERSION.to_string())],
        port,
        // A Join service bound to one address: advertise only it.
        cfg.bind
            .trim_matches(|c| c == '[' || c == ']')
            .parse::<IpAddr>()
            .ok()
            .filter(|ip| !ip.is_unspecified()),
    )
}

/// Register one [`SERVICE_TYPE`] record for `role` in `cluster` on `port`,
/// with the node's per-run `id` and the `extra` TXT properties. Returns the
/// daemon (dropping or shutting it down withdraws the record) and the
/// record's full name.
pub(crate) fn advertise(
    role: &str,
    cluster: &str,
    id: &str,
    extra: &[(&str, String)],
    port: u16,
    only: Option<IpAddr>,
) -> DistributedResult<(ServiceDaemon, String)> {
    let daemon = daemon()?;
    let host = local_hostname();
    let instance_id = id.to_string();
    let instance = instance_label(cluster, role, &host, std::process::id());
    let props: HashMap<String, String> = [
        ("cluster".to_string(), cluster.to_string()),
        ("role".to_string(), role.to_string()),
        ("id".to_string(), instance_id),
    ]
    .into_iter()
    .chain(extra.iter().map(|(k, v)| (k.to_string(), v.clone())))
    .collect();
    // A service bound to one address advertises only that one; otherwise
    // every interface's (kept current as interfaces change).
    let addr = only.map(|ip| ip.to_string()).unwrap_or_default();
    let info = ServiceInfo::new(
        SERVICE_TYPE,
        &instance,
        &format!("{host}.local."),
        addr.as_str(),
        port,
        props,
    )
    .map_err(|e| DistributedError::Config(format!("invalid mDNS service record: {e}")))?;
    let info = if only.is_some() {
        info
    } else {
        info.enable_addr_auto()
    };
    let fullname = info.get_fullname().to_string();
    daemon
        .register(info)
        .map_err(|e| DistributedError::Config(format!("mDNS registration failed: {e}")))?;
    Ok((daemon, fullname))
}

/// The DNS-SD instance label `{cluster}-{role}@{host}-{pid}`, with the host
/// part shortened so the label fits DNS's 63-byte limit. `mdns-sd` accepts a
/// longer one at registration but then fails to encode every announcement,
/// leaving the node silently invisible. Every part is ASCII (the cluster
/// name is validated, the host sanitized), so byte truncation is safe.
fn instance_label(cluster: &str, role: &str, host: &str, pid: u32) -> String {
    const MAX_LABEL: usize = 63;
    let prefix = format!("{cluster}-{role}@");
    let suffix = format!("-{pid}");
    let room = MAX_LABEL.saturating_sub(prefix.len() + suffix.len());
    let host: String = host.chars().take(room).collect();
    let mut label = format!("{prefix}{host}{suffix}");
    label.truncate(MAX_LABEL);
    label
}

/// Start an mDNS browser for [`SERVICE_TYPE`].
pub(crate) fn browse() -> DistributedResult<(ServiceDaemon, mdns_sd::Receiver<ServiceEvent>)> {
    let d = daemon()?;
    let events = d.browse(SERVICE_TYPE).map_err(|e| {
        // A daemon is a thread with sockets: stop it, don't leak it.
        let _ = d.shutdown();
        DistributedError::Config(format!("mDNS browse failed: {e}"))
    })?;
    Ok((d, events))
}

/// The dialable addresses of a resolved record, IPv4 first: link-local IPv6
/// needs a scope the gRPC URI cannot carry portably, so it is skipped.
pub(crate) fn resolved_addresses(svc: &mdns_sd::ResolvedService) -> Vec<String> {
    let mut addrs: Vec<IpAddr> = svc
        .get_addresses()
        .iter()
        .map(|a| a.to_ip_addr())
        .filter(|ip| !super::transport::is_link_local(*ip))
        .collect();
    addrs.sort_by_key(|a| (a.is_ipv6(), a.is_loopback()));
    addrs
        .into_iter()
        .map(|ip| SocketAddr::new(ip, svc.get_port()).to_string())
        .collect()
}

/// Run the root's Join service, advertise it over mDNS (when enabled), gather
/// the shards that join -- over mDNS or by IP -- and return them in pipeline
/// order with the advertisement that must live as long as the cluster does.
///
/// An mDNS failure (no multicast-capable interface, a sandbox) is not fatal:
/// the root keeps accepting by-IP joins on `join_port` and says so.
pub async fn discover_shards(
    cfg: &DiscoveryConfig,
) -> DistributedResult<(Vec<ShardSpec>, RootAdvertisement)> {
    discover_shards_with_listed(cfg, &[])
        .await
        .map(|(shards, ad, _)| (shards, ad))
}

/// [`discover_shards`] for a cluster that also lists shards (their
/// addresses in `listed`): a listed shard that joins is acknowledged without
/// taking a joined slot, and with `expected_shards = 0` a gather in which
/// nobody joined is not an error.
pub async fn discover_shards_with_listed(
    cfg: &DiscoveryConfig,
    listed: &[String],
) -> DistributedResult<(Vec<ShardSpec>, RootAdvertisement, KnownShards)> {
    cfg.validate()?;
    let secret = resolve_secret(cfg.secret.as_deref())?;
    let root_id = format!("{:016x}", rand::random::<u64>());
    let server = start_join_server_with(JoinServerOptions {
        cluster: &cfg.cluster,
        secret: secret.clone(),
        verify_root_address: cfg.verify_root_address,
        root_id: &root_id,
        bind: &cfg.bind,
        port: cfg.join_port,
        capacity: cfg.expected_shards,
        listed,
        verify_dial_back: true,
    })
    .await?;

    let (daemon, fullname) = if cfg.mdns {
        match advertise_root(cfg, &root_id, server.port) {
            Ok((d, name)) => (Some(d), name),
            Err(e) => {
                tracing::warn!(
                    "{e}; shards must join by IP (`llama-rs shard --root <this-host>:{}`)",
                    server.port
                );
                (None, String::new())
            }
        }
    } else {
        (None, String::new())
    };
    tracing::info!(
        "cluster '{}': accepting joins on port {}{}; waiting for {}",
        cfg.cluster,
        server.port,
        if daemon.is_some() {
            format!(" (advertised over mDNS as {fullname})")
        } else {
            " (by IP only)".to_string()
        },
        if cfg.expected_shards == 0 {
            "shards".to_string()
        } else {
            format!("{} shard(s)", cfg.expected_shards)
        }
    );

    let JoinServer {
        listed_resolved,
        members,
        mut events,
        port,
        server,
        shutdown,
    } = server;
    // Built before gathering so an error or a cancelled setup still
    // withdraws the advertisement and stops the Join service on drop.
    let advertisement = RootAdvertisement {
        members: Some(Arc::clone(&members)),
        daemon,
        fullname,
        server: Some(server),
        shutdown: Some(shutdown),
        join_port: port,
    };
    let shards = gather(&members, &mut events, cfg, port).await?;
    tracing::info!(
        "cluster '{}' formed with {} shard(s): {}",
        cfg.cluster,
        shards.len(),
        shards
            .iter()
            .map(|s| format!("{} ({})", s.name, s.address))
            .collect::<Vec<_>>()
            .join(", ")
    );
    // Every shard that joined holds the secret: the live set (a member
    // re-admitted after the freeze is added to it too).
    let must_prove = {
        let m = super::lock(&members);
        m.proof_required.clone()
    };
    for s in &shards {
        must_prove.insert(&s.address);
    }
    let ids_by_address = {
        let m = super::lock(&members);
        m.listed_id_of
            .iter()
            .map(|(a, id)| (a.clone(), id.clone()))
            .chain(
                m.members
                    .values()
                    .filter(|j| !j.instance_id.is_empty())
                    .map(|j| (j.address.clone(), j.instance_id.clone())),
            )
            .collect()
    };
    Ok((
        shards,
        advertisement,
        KnownShards {
            listed_addrs: listed_resolved,
            ids_by_address,
            credentials: super::shard_auth::ShardCredentials {
                secret,
                root_id,
                verify_address: cfg.verify_root_address,
                // Every shard that joined holds the secret: one answering at
                // its address without proving it is not that shard.
                must_prove,
                cluster: cfg.cluster.clone(),
            },
        },
    ))
}

/// What discovery learned about the shards, so planning neither resolves nor
/// probes them again.
#[derive(Debug, Clone)]
pub struct KnownShards {
    /// This root's proof to the shards that joined it (the secret, resolved
    /// once, and this root's id): they serve only the root holding them.
    pub credentials: super::shard_auth::ShardCredentials,
    /// The socket addresses each LISTED address resolved to, in `listed`
    /// order (empty when it did not resolve).
    pub listed_addrs: Vec<Vec<SocketAddr>>,
    /// Instance ids by shard address: listed shards that answered a
    /// `Health` probe, and joined shards (from their Join).
    pub ids_by_address: HashMap<String, String>,
}

/// What a shard announces about itself when joining.
#[derive(Debug, Clone)]
pub struct ShardIdentity {
    /// The shard process's instance id ([`super::ShardServer::instance_id`]);
    /// `None` makes the joiner pick one.
    pub instance_id: Option<String>,
    pub cluster: String,
    pub name: String,
    pub grpc_port: u16,
    pub rank: u32,
    pub advertise_host: Option<String>,
    pub backend: String,
    /// The cluster secret, proven on every Join (and by the root back).
    pub secret: Secret,
}

/// How a shard finds its root.
///
/// mDNS comes first when enabled: a root seen on the LAN is joined as soon as
/// its advertisement resolves. `root` is joined by IP -- straight away when
/// mDNS is off, or once `mdns_wait` passes (a no-op re-join if it is the root
/// mDNS found; held off while another root holds the shard). Either way a restarted root gets its shards back: a shard
/// joined by IP re-joins every [`IP_REJOIN_INTERVAL`], and one joined over mDNS joins
/// the new root as soon as its fresh advertisement (a new `id`) resolves.
#[derive(Debug, Clone)]
pub struct JoinPlan {
    /// Browse for roots over mDNS.
    pub mdns: bool,
    /// The root's Join address (`host:port`, or `host` for [`DEFAULT_JOIN_PORT`]).
    pub root: Option<String>,
    /// How long mDNS gets before the by-IP fallback starts.
    pub mdns_wait: Duration,
    /// Where to publish the root that holds this shard: the shard's
    /// `ShardService` accepts calls only from it (see
    /// [`super::shard_auth`]).
    pub root_watch: Option<RootWatch>,
}

impl Default for JoinPlan {
    fn default() -> Self {
        Self {
            mdns: true,
            root: None,
            mdns_wait: Duration::from_secs(5),
            root_watch: None,
        }
    }
}

/// How often a shard re-sends its Join to a root reached by IP. A Join to a
/// root that already counts the shard is an idempotent no-op; a Join to a
/// freshly restarted root is how the shard gets back into the cluster.
const IP_REJOIN_INTERVAL: Duration = Duration::from_secs(10);

/// Keeps a shard's joiner running; dropping it stops browsing and re-joining.
pub struct ShardJoiner {
    /// The join loops; the mDNS one owns its daemon (see [`DaemonGuard`]).
    tasks: Vec<tokio::task::JoinHandle<()>>,
}

impl Drop for ShardJoiner {
    fn drop(&mut self) {
        for t in &self.tasks {
            t.abort();
        }
    }
}

/// Outcome of one Join attempt that reached a root.
#[derive(Debug, Clone, PartialEq, Eq)]
enum JoinOutcome {
    Accepted,
    Refused(String),
}

/// Call `Join` on one root address; also returns the root's id (empty from
/// a root that predates it). With `probe`, only asks the root's id.
async fn join_root(
    addr: &str,
    me: &ShardIdentity,
    instance_id: &str,
    probe: bool,
) -> DistributedResult<(JoinOutcome, String)> {
    // Dial a literal, and sign for exactly it (see `root_address`): each
    // address the name resolves to in turn (IPv4 first), until one connects.
    let (target, channel) = connect_first(addr).await?;
    join_root_on(target, channel, me, instance_id, probe).await
}

/// [`join_root`] over a connection already open to the literal `target`
/// (a by-IP round reuses one for its probe and its join).
async fn join_root_on(
    target: SocketAddr,
    channel: tonic::transport::Channel,
    me: &ShardIdentity,
    instance_id: &str,
    probe: bool,
) -> DistributedResult<(JoinOutcome, String)> {
    let addr = target.to_string();
    let addr = addr.as_str();
    let mut client = ClusterServiceClient::new(channel);
    let msg = JoinRequest {
        issued_at_ms: now_ms(),
        cluster: me.cluster.clone(),
        shard_name: me.name.clone(),
        grpc_port: u32::from(me.grpc_port),
        advertise_host: me.advertise_host.clone().unwrap_or_default(),
        rank: me.rank,
        protocol_version: PROTOCOL_VERSION,
        backend_name: me.backend.clone(),
        instance_id: instance_id.to_string(),
        probe,
        nonce: nonce().to_vec(),
        claim: Vec::new(),
        root_address: target.to_string(),
    };
    let claim = shard_claim(&me.secret, &msg);
    let nonce_sent = msg.nonce.clone();
    let mut req = Request::new(JoinRequest {
        claim: claim.to_vec(),
        ..msg
    });
    // A probe is a lookup; a join may make the root wait for a resolver,
    // resolve a host name, re-probe listed shards and dial this shard back
    // (see `JOIN_DEADLINE`): the deadline covers all of that, so a slow
    // admission is answered rather than cut off and retried from scratch.
    req.set_timeout(if probe {
        Duration::from_secs(5)
    } else {
        JOIN_DEADLINE
    });
    let resp = match client.join(req).await {
        Ok(r) => r.into_inner(),
        // The root answered, rejecting the request itself: a refusal with
        // its reason, not "unreachable".
        Err(status)
            if matches!(
                status.code(),
                tonic::Code::InvalidArgument | tonic::Code::FailedPrecondition
            ) =>
        {
            return Ok((
                JoinOutcome::Refused(untrusted(status.message())),
                String::new(),
            ));
        }
        Err(status) => return Err(status.into()),
    };
    // Trust only what a root proves over our fresh nonce. An unproven
    // answer is a refusal WITHOUT a root id: nothing may be recorded on its
    // word (a forged refusal must not mark a root done, nor an acceptance
    // make it the holder).
    let expected = root_proof(&me.secret, &me.cluster, &nonce_sent, &resp);
    let proven = tags_match(&expected, &resp.proof);
    if !proven {
        if resp.accepted {
            // Anyone can answer so: callers report unverified roots (rate
            // limited) rather than one line per reply.
            tracing::debug!("root at {addr} accepted but cannot prove the cluster secret");
        }
        return Ok((
            JoinOutcome::Refused(if resp.message.is_empty() {
                NO_ROOT_PROOF.into()
            } else {
                untrusted(&resp.message)
            }),
            String::new(),
        ));
    }
    if resp.accepted {
        Ok((JoinOutcome::Accepted, resp.root_id))
    } else {
        Ok((JoinOutcome::Refused(resp.message), resp.root_id))
    }
}

/// The refusal reason `join_root` gives for an unproven reply without text.
const NO_ROOT_PROOF: &str = "the root could not prove the cluster secret";

/// An unproven reply's text, fit for a log line: anyone on the path may
/// have written it, so it is cut short, quoted and escaped.
pub(crate) fn untrusted(message: &str) -> String {
    const MAX: usize = 200;
    let cut: String = message.chars().take(MAX).collect();
    let more = if message.chars().count() > MAX {
        "..."
    } else {
        ""
    };
    format!("unproven: {cut:?}{more}")
}

/// Why [`connect_first`] reached nothing.
#[derive(Debug, thiserror::Error)]
pub(crate) enum ConnectFirstError {
    /// The name does not resolve, or no literal makes a usable address.
    #[error("{0}")]
    Address(DistributedError),
    /// Every usable literal refused or timed out (the last such error).
    #[error("unreachable: {0}")]
    Unreachable(tonic::transport::Error),
}

impl From<ConnectFirstError> for DistributedError {
    fn from(e: ConnectFirstError) -> Self {
        match e {
            ConnectFirstError::Address(e) => e,
            ConnectFirstError::Unreachable(e) => e.into(),
        }
    }
}

/// The first of `addr`'s literals (IPv4 first) that accepts a connection,
/// and the channel to it -- so a name with one dead address still reaches
/// the service at another. A literal that makes no URI (a scoped
/// link-local) or refuses is passed over.
pub(crate) async fn connect_first(
    addr: &str,
) -> Result<(SocketAddr, tonic::transport::Channel), ConnectFirstError> {
    let mut bad_address = None;
    let mut unreachable = None;
    for target in resolve_literals(addr)
        .await
        .map_err(ConnectFirstError::Address)?
    {
        let endpoint = match super::transport::endpoint(&target.to_string(), Duration::from_secs(3))
        {
            Ok(endpoint) => endpoint,
            Err(e) => {
                bad_address = Some(e);
                continue;
            }
        };
        match endpoint.connect().await {
            Ok(channel) => return Ok((target, channel)),
            Err(e) => unreachable = Some(e),
        }
    }
    Err(match (unreachable, bad_address) {
        (Some(e), _) => ConnectFirstError::Unreachable(e),
        (None, Some(e)) => ConnectFirstError::Address(e),
        (None, None) => {
            ConnectFirstError::Address(DistributedError::Config(format!("{addr} does not resolve")))
        }
    })
}

/// Every address `addr` (`ip:port` or `host:port`) resolves to, IPv4 first,
/// IPv4-mapped unmapped -- for a caller that tries them in turn.
pub(crate) async fn resolve_literals(addr: &str) -> DistributedResult<Vec<SocketAddr>> {
    if let Ok(a) = addr.parse::<SocketAddr>() {
        return Ok(vec![canonical_socket(a)]);
    }
    let resolved = tokio::time::timeout(
        Duration::from_secs(3),
        tokio::net::lookup_host(addr.to_string()),
    )
    .await
    .map_err(|_| DistributedError::Config(format!("resolving {addr} timed out")))?
    .map_err(|e| DistributedError::Config(format!("cannot resolve {addr}: {e}")))?;
    // IPv4 first, each address once (wherever its duplicates came in the
    // resolver's answer), otherwise in the resolver's order.
    let mut seen = HashSet::new();
    let mut addrs: Vec<SocketAddr> = resolved
        .map(canonical_socket)
        .filter(|a| seen.insert(*a))
        .collect();
    addrs.sort_by_key(|a| a.is_ipv6());
    if addrs.is_empty() {
        return Err(DistributedError::Config(format!("{addr} does not resolve")));
    }
    Ok(addrs)
}

/// The root that currently holds this shard, shared by the mDNS and by-IP
/// join paths: a shard is a member of one root at a time.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Held {
    /// The root's id (or `addr:<address>` for a root that sends none).
    key: String,
    /// The Join address that accepted the shard.
    addr: String,
}

/// The holding root, behind an ASYNC mutex that each join path holds from
/// its [`may_join`] check through the join to recording the result: the two
/// paths cannot both decide "no holder" and join two different roots.
///
/// Every change is published to a [`RootWatch`] when the lock is released,
/// which the shard's own `ShardService` reads: only the root holding the
/// shard may drive it (see [`super::shard_auth`]).
#[derive(Clone, Default)]
struct Holder(Arc<HolderInner>);

#[derive(Default)]
struct HolderInner {
    state: tokio::sync::Mutex<HolderState>,
    root: RootWatch,
}

#[derive(Default)]
struct HolderState {
    held: Option<Held>,
    /// Since when the holder (by key) has not answered.
    silent: Option<(String, tokio::time::Instant)>,
}

/// The locked holder; derefs to the held root. Publishes it on release.
struct HeldGuard<'a> {
    guard: tokio::sync::MutexGuard<'a, HolderState>,
    root: &'a RootWatch,
}

impl std::ops::Deref for HeldGuard<'_> {
    type Target = Option<Held>;
    fn deref(&self) -> &Option<Held> {
        &self.guard.held
    }
}

impl std::ops::DerefMut for HeldGuard<'_> {
    fn deref_mut(&mut self) -> &mut Option<Held> {
        &mut self.guard.held
    }
}

impl Drop for HeldGuard<'_> {
    fn drop(&mut self) {
        self.root
            .set_held(self.guard.held.as_ref().map(|h| h.key.clone()));
    }
}

impl HeldGuard<'_> {
    /// Record that this shard is about to join root `key` (so that root's
    /// first call, should it arrive before this guard is released, waits for
    /// the result instead of being refused).
    fn joining(&self, key: &str) {
        self.root.set_joining(key);
    }

    /// The holder answered (proven): any silence so far is over.
    fn answered(&mut self) {
        self.guard.silent = None;
    }

    /// The holder did not answer: `true` once it has been silent for
    /// [`HOLDER_SILENCE_GRACE`] (across checks), so a blip -- a switch flap,
    /// a busy root -- never hands the shard to a second coordinator.
    fn silent_long_enough(&mut self) -> bool {
        let Some(key) = self.guard.held.as_ref().map(|h| h.key.clone()) else {
            return true;
        };
        let now = tokio::time::Instant::now();
        match &self.guard.silent {
            Some((k, since)) if *k == key => now.duration_since(*since) >= HOLDER_SILENCE_GRACE,
            _ => {
                self.guard.silent = Some((key, now));
                false
            }
        }
    }
}

impl Holder {
    /// A holder starting out holding `held` (tests).
    #[cfg(test)]
    fn new(held: Option<Held>) -> Self {
        let h = Self::default();
        h.0.root.set_held(held.as_ref().map(|h| h.key.clone()));
        if let Ok(mut s) = h.0.state.try_lock() {
            s.held = held;
        }
        h
    }

    /// A holder publishing to `root`.
    fn publishing_to(root: RootWatch) -> Self {
        Self(Arc::new(HolderInner {
            state: Default::default(),
            root,
        }))
    }

    async fn lock(&self) -> HeldGuard<'_> {
        HeldGuard {
            guard: self.0.state.lock().await,
            root: &self.0.root,
        }
    }

    fn try_lock(&self) -> Result<HeldGuard<'_>, tokio::sync::TryLockError> {
        Ok(HeldGuard {
            guard: self.0.state.try_lock()?,
            root: &self.0.root,
        })
    }
}

/// How long a holder must stay silent (across checks) before it is let go.
const HOLDER_SILENCE_GRACE: Duration = if cfg!(test) {
    Duration::from_secs(3)
} else {
    Duration::from_secs(30)
};

/// Pause before the second probe of a holder that did not answer.
const HOLDER_REPROBE_DELAY: Duration = Duration::from_secs(1);

/// The holder key of the root that answered at `addr` with `root_id`.
fn root_key(root_id: &str, addr: &str) -> String {
    if root_id.is_empty() {
        format!("addr:{addr}")
    } else {
        root_id.to_string()
    }
}

/// Whether this shard may join the root `candidate`: yes when no root holds
/// it, when `candidate` is the holder, or when the holder is gone -- its
/// address no longer answers as the same root (it crashed, or restarted
/// with a new id, which a missing mDNS goodbye would never tell us). A gone
/// holder is cleared. Otherwise no: two coordinators configuring one shard
/// would overwrite each other's layers.
///
/// Takes the holder slot from the caller's held lock (see [`Holder`]).
async fn may_join(
    held: &mut HeldGuard<'_>,
    candidate: &str,
    me: &ShardIdentity,
    instance_id: &str,
) -> bool {
    let Some(current) = held.clone() else {
        return true;
    };
    if current.key == candidate {
        return true;
    }
    // A different root answering there is conclusive; silence is not --
    // one network blip must not hand the shard to a second coordinator --
    // so an unanswered probe is repeated once, a moment later.
    let mut alive = None;
    for attempt in 0..2 {
        if attempt > 0 {
            tokio::time::sleep(HOLDER_REPROBE_DELAY).await;
        }
        match join_root(&current.addr, me, instance_id, true).await {
            Ok((JoinOutcome::Accepted, id)) => {
                alive = Some(root_key(&id, &current.addr) == current.key);
                break;
            }
            // A PROVEN refusal is conclusive about WHO answers: the holder
            // itself refusing a probe (its clock is off, say) is alive and
            // still holds the shard; another root there means it is gone.
            // An unproven answer (no id) is treated like silence: not the
            // holder's word.
            Ok((JoinOutcome::Refused(_), id)) if !id.is_empty() => {
                alive = Some(root_key(&id, &current.addr) == current.key);
                break;
            }
            _ => {}
        }
    }
    match alive {
        Some(true) => {
            held.answered();
            false
        }
        Some(false) => {
            tracing::info!("root {} is gone; this shard may join another", current.addr);
            **held = None;
            true
        }
        // Silence: only a holder silent for long is let go.
        None => let_go_if_silent_long(held, &current.addr),
    }
}

/// The one release rule for a holder that gave no proven answer (both
/// [`may_join`] and [`check_holder`] apply it): let it go only once it has
/// been silent for [`HOLDER_SILENCE_GRACE`] across checks -- a blip must
/// not hand the shard to a second coordinator. `true` when let go.
fn let_go_if_silent_long(held: &mut HeldGuard<'_>, addr: &str) -> bool {
    if held.silent_long_enough() {
        tracing::info!(
            "root {addr} has not answered for {HOLDER_SILENCE_GRACE:?}; this shard may join \
             another"
        );
        **held = None;
        true
    } else {
        tracing::debug!("root {addr} did not answer; holding on to it for now");
        false
    }
}

/// `host`, `host:port`, `[v6]` or `[v6]:port` with [`DEFAULT_JOIN_PORT`]
/// filled in when no port is given.
pub fn normalize_root_address(root: &str) -> DistributedResult<String> {
    normalize_join_address(root, DEFAULT_JOIN_PORT, "--root")
}

/// `host`, `host:port`, `[v6]` or `[v6]:port` (an `http://` prefix is
/// dropped) with `default_port` filled in when no port is given. `what`
/// names the setting in errors.
pub(crate) fn normalize_join_address(
    addr: &str,
    default_port: u16,
    what: &str,
) -> DistributedResult<String> {
    let addr = addr.trim();
    let addr = super::transport::strip_http(addr);
    if let Some((scheme, _)) = addr.split_once("://") {
        return Err(DistributedError::Config(format!(
            "{what} {addr:?}: scheme {scheme:?} is not supported; the cluster speaks plain \
             gRPC (give HOST[:PORT])"
        )));
    }
    if addr.is_empty() {
        return Err(DistributedError::Config(format!("empty {what} address")));
    }
    if let Ok(sock) = addr.parse::<SocketAddr>() {
        if sock.port() == 0 {
            return Err(DistributedError::Config(format!(
                "{what} {addr:?}: port 0 is not a port"
            )));
        }
        return Ok(addr.to_string());
    }
    // Brackets only as a matched pair around an IPv6 address.
    if let Some(inner) = addr.strip_prefix('[').and_then(|a| a.strip_suffix(']')) {
        return match inner.parse::<std::net::Ipv6Addr>() {
            Ok(ip) => Ok(SocketAddr::new(IpAddr::V6(ip), default_port).to_string()),
            Err(_) => Err(DistributedError::Config(format!(
                "{what} {addr:?}: brackets are only for an IPv6 address"
            ))),
        };
    }
    if addr.contains('[') || addr.contains(']') {
        return Err(DistributedError::Config(format!(
            "{what} {addr:?}: want HOST, HOST:PORT, [IPv6] or [IPv6]:PORT (unmatched bracket)"
        )));
    }
    match addr.parse::<IpAddr>() {
        Ok(IpAddr::V4(ip)) => {
            return Ok(SocketAddr::new(IpAddr::V4(ip), default_port).to_string());
        }
        // `fd00::1:7000` is an address AND could be `fd00::1` port 7000:
        // never guessed -- an IPv6 address is written in brackets.
        Ok(IpAddr::V6(_)) => {
            return Err(DistributedError::Config(format!(
                "{what} {addr:?}: write an IPv6 address in brackets -- [{addr}] or \
                 [{addr}]:PORT (unbracketed, its last group could be a port)"
            )));
        }
        Err(_) => {}
    }
    // A host name, with or without a port. An unbracketed IPv6 address with
    // a port (`::1:50050`) is ambiguous, so it is refused rather than passed
    // on as a "host name" no URI can carry.
    match addr.rsplit_once(':') {
        Some((host, port))
            if !host.is_empty()
                && !host.contains(':')
                && port.parse::<u16>().is_ok_and(|p| p != 0) =>
        {
            Ok(addr.to_string())
        }
        Some(_) => Err(DistributedError::Config(format!(
            "{what} {addr:?}: want HOST, HOST:PORT or [IPv6]:PORT"
        ))),
        None => Ok(format!("{addr}:{default_port}")),
    }
}

/// Start finding and joining this shard's root per `plan`, for as long as
/// the returned handle lives.
pub fn spawn_shard_joiner(me: ShardIdentity, plan: JoinPlan) -> DistributedResult<ShardJoiner> {
    validate_cluster_name(&me.cluster)?;
    if let Some(host) = &me.advertise_host {
        validate_advertise_host(host).map_err(DistributedError::Config)?;
    }
    let root = plan
        .root
        .as_deref()
        .map(normalize_root_address)
        .transpose()?;
    if !plan.mdns && root.is_none() {
        return Err(DistributedError::Config(
            "a shard joiner needs mDNS, a --root address, or both".into(),
        ));
    }
    // Which root holds this shard, whichever path joined it -- published to
    // the shard's own service (only that root may drive the shard).
    let holder = match plan.root_watch.clone() {
        Some(root) => Holder::publishing_to(root),
        None => Holder::default(),
    };
    // One id for both join paths, so the root counts this shard once however
    // many ways (mDNS, by IP, several interfaces) its joins arrive.
    let instance_id = me
        .instance_id
        .clone()
        .unwrap_or_else(|| format!("{:016x}", rand::random::<u64>()));
    let mut tasks = Vec::new();
    let mut mdns_live = false;

    if plan.mdns {
        match browse() {
            Ok((daemon, events)) => {
                use futures::StreamExt;
                tracing::info!(
                    "mDNS: shard '{}' looking for cluster '{}' ({SERVICE_TYPE})",
                    me.name,
                    me.cluster
                );
                let rebrowse: Rebrowse = Box::new(|| {
                    browse()
                        .inspect_err(|e| tracing::debug!("mDNS: fresh browse failed: {e}"))
                        .ok()
                        .map(|(d, ev)| (Some(DaemonGuard(d)), ev.into_stream().boxed()))
                });
                tasks.push(tokio::spawn(mdns_join_loop(
                    me.clone(),
                    instance_id.clone(),
                    events.into_stream().boxed(),
                    Some(DaemonGuard(daemon)),
                    rebrowse,
                    holder.clone(),
                )));
                mdns_live = true;
            }
            Err(e) if root.is_some() => {
                tracing::warn!("mDNS unavailable ({e}); joining the root by IP only");
            }
            Err(e) => return Err(e),
        }
    }

    if let Some(root) = root {
        // With mDNS live, give it `mdns_wait` first; without it, go now.
        let wait = if mdns_live {
            plan.mdns_wait
        } else {
            Duration::ZERO
        };
        tasks.push(tokio::spawn(ip_join_loop(
            me,
            instance_id,
            root,
            wait,
            holder,
        )));
    }

    Ok(ShardJoiner { tasks })
}

/// How often a shard retries a root it found over mDNS but could not reach
/// on any address (`mdns-sd` does not re-announce an unchanged record), or
/// re-checks a root it is holding off while another holds it.
const MDNS_UNREACHED_RETRY: Duration = Duration::from_secs(5);

/// How often the mDNS joiner starts a FRESH browse (a new daemon) while it
/// has no root, still has roots it could not join, or lost its browse:
/// every live root is resolved again, so recovery never depends on records
/// remembered from before (a forged goodbye, say, or one never re-sent).
const MDNS_FRESH_BROWSE_EVERY: Duration = Duration::from_secs(60);

/// At most this many root records are remembered for retrying. Past it, a
/// new record evicts one that never proved its root, so a flood of forged
/// records cannot grow memory nor push out a real root.
const MAX_ROOT_RECORDS: usize = 64;

/// Records closed for good (refused, misnamed, wrong protocol) remembered.
const MAX_DONE_RECORDS: usize = 256;

/// Addresses tried per record (probed concurrently).
const MAX_ROOT_ADDRS: usize = 16;

/// Bound on one round of concurrent address probes for a record.
const PROBE_BUDGET: Duration = Duration::from_secs(10);

/// A by-IP join failing this many times in a row is logged at `warn` (and
/// every this-many after), so a wrong `--root` is visible at the default
/// log level without flooding it.
const IP_FAILURE_WARN_EVERY: u32 = 12;

/// Shuts its mDNS daemon down when dropped (with the join loop, or when the
/// loop replaces it with a fresh browse).
pub(crate) struct DaemonGuard(pub(crate) ServiceDaemon);

impl Drop for DaemonGuard {
    fn drop(&mut self) {
        if let Err(e) = self.0.shutdown() {
            tracing::debug!("mDNS daemon shutdown failed: {e}");
        }
    }
}

/// A stream of mDNS browse events.
pub(crate) type Events = futures::stream::BoxStream<'static, ServiceEvent>;

/// Starts a fresh mDNS browse: a new daemon and its event stream.
type Rebrowse = Box<dyn Fn() -> Option<(Option<DaemonGuard>, Events)> + Send>;

/// One root record seen over mDNS: its full name and the root id its TXT
/// names. Keyed by BOTH, so a record that merely claims another record's id
/// (or name) never touches that record's bookkeeping.
type RecordKey = (String, String);

/// A root record the mDNS joiner remembers.
#[derive(Debug, Clone)]
struct RootRecord {
    /// Addresses to try: the one that last proved this root first, then the
    /// addresses known longest (see [`MdnsRoots::remember`]).
    addrs: Vec<String>,
    /// The addresses of the latest resolve: tried first after a round in
    /// which no address answered, so a record first filled with dead
    /// addresses still reaches the root's own ones.
    latest: Vec<String>,
    /// Whether an address of it ever proved the root the record names: such
    /// a record is genuine and is not evicted for a newcomer.
    proven: bool,
    /// Whether an attempt at it has completed without a proven answer: such
    /// a record is evicted before one whose first probe is still running.
    failed: bool,
    /// The address that last proved this root: always tried first, whatever
    /// later resolves (anyone's) say.
    proven_addr: Option<String>,
    /// The first resolve's addresses (at most half the cap): kept after any
    /// reorder, so later resolves never push them all out.
    first: Vec<String>,
    /// Rounds without a proven answer since the root last answered: a
    /// proven record silent for [`STALE_ROUNDS`] can be evicted, so records
    /// of a root that is gone cannot fill the table for good.
    silent_rounds: u32,
    /// Joined: re-tried only while the shard has no holder (or another).
    joined: bool,
    /// A goodbye came for it; dropped once it stops answering.
    withdrawn: bool,
}

impl RootRecord {
    /// `addr` just proved this record's root.
    fn mark_proven(&mut self, addr: String) {
        self.proven = true;
        self.silent_rounds = 0;
        self.addrs.retain(|a| *a != addr);
        self.addrs.insert(0, addr.clone());
        self.proven_addr = Some(addr);
    }
}

/// What one attempt at an mDNS-found root came to.
#[derive(Debug, Clone, PartialEq, Eq)]
enum TryOutcome {
    /// No address gave a proven answer (or the attempt was cancelled).
    Unreachable,
    /// Its addresses prove only ANOTHER root than the record names (a stale
    /// or forged record): closed without joining. That root's own record,
    /// if genuine, leads there.
    Misnamed(String),
    /// The root answered, but another live root holds this shard.
    HeldOff(String),
    /// Joined, at this address.
    Joined(String),
    /// The root itself refused this shard: final for that root run.
    Refused(String),
    /// Proven by its probe, but the join did not complete: retry.
    Failed(String),
}

/// What [`probe_any`] found: the address and answer proving the record's
/// own root, or failing that the id another root proved.
#[derive(Debug)]
enum Probe {
    Root(String, JoinOutcome),
    Other(String),
    Nothing,
}

/// Probe `addrs` concurrently (bounded by [`PROBE_BUDGET`]). Returns as soon
/// as an address proves root `id`; an address proving another root is
/// reported only when none proves `id`, so a record listing an address
/// shared with another root (a bridge address, a co-located root) is not
/// closed on which probe happened to answer first -- and only when EVERY
/// address proved another root: one that timed out or failed may be the
/// record's own root, briefly slow, so that round is merely unanswered.
async fn probe_any(addrs: &[String], id: &str, me: &ShardIdentity, instance_id: &str) -> Probe {
    use futures::StreamExt;
    let mut probes: futures::stream::FuturesUnordered<_> = addrs
        .iter()
        .map(|addr| async move { (addr, join_root(addr, me, instance_id, true).await) })
        .collect();
    let mut other: Option<String> = None;
    let mut unanswered = false;
    let search = async {
        while let Some((addr, result)) = probes.next().await {
            match result {
                Ok((outcome, root_id)) if !root_id.is_empty() && root_id == id => {
                    return Some((addr.clone(), outcome));
                }
                Ok((_, root_id)) if !root_id.is_empty() => {
                    tracing::debug!("mDNS: {addr} is root {root_id}, not {id}");
                    other.get_or_insert(root_id);
                }
                Ok(_) => {
                    tracing::debug!("mDNS: {addr} gave no proven answer");
                    unanswered = true;
                }
                Err(e) => {
                    tracing::debug!("mDNS: probe of {addr} failed: {e}");
                    unanswered = true;
                }
            }
        }
        None
    };
    match tokio::time::timeout(PROBE_BUDGET, search).await {
        Ok(Some((addr, outcome))) => Probe::Root(addr, outcome),
        Ok(None) if !unanswered => other.map_or(Probe::Nothing, Probe::Other),
        // Timed out, or some address did not answer: not conclusive.
        _ => Probe::Nothing,
    }
}

/// An attempt's stage, shared with the loop so cancelling it and its moving
/// past the probe are one atomic decision (see [`try_root`]).
const STAGE_PROBING: u8 = 0;
const STAGE_COMMITTED: u8 = 1;
const STAGE_CANCELLED: u8 = 2;

/// Join the root the mDNS record `id` names, if [`may_join`] allows.
///
/// Once an address proved that very root, the attempt moves `stage` from
/// probing to committed -- and from then on it may be inside the holder
/// lock, so the loop never aborts it; the loop cancels only an attempt it
/// moves from probing to cancelled first. An attempt that finds itself
/// cancelled stops before touching the holder.
async fn try_root(
    me: &ShardIdentity,
    instance_id: &str,
    holder: &Holder,
    id: &str,
    addrs: &[String],
    stage: &std::sync::atomic::AtomicU8,
) -> TryOutcome {
    use std::sync::atomic::Ordering;
    // Learn which root really answers -- proven -- before deciding: the
    // record's TXT `id` is anyone's word, and must never pass for the
    // holder (or pick the address to join).
    let (addr, probed) = match probe_any(addrs, id, me, instance_id).await {
        Probe::Root(addr, outcome) => (addr, outcome),
        Probe::Other(proven) => return TryOutcome::Misnamed(proven),
        Probe::Nothing => return TryOutcome::Unreachable,
    };
    if stage
        .compare_exchange(
            STAGE_PROBING,
            STAGE_COMMITTED,
            Ordering::AcqRel,
            Ordering::Acquire,
        )
        .is_err()
    {
        return TryOutcome::Unreachable;
    }
    let key = root_key(id, &addr);
    // Before waiting for the holder lock (another join loop may hold it
    // through a whole join): a refused PROBE says nothing about membership
    // (a clock or version mismatch) and needs no lock.
    if let JoinOutcome::Refused(reason) = probed {
        return TryOutcome::Refused(reason);
    }
    let mut held = holder.lock().await;
    if !may_join(&mut held, &key, me, instance_id).await {
        return TryOutcome::HeldOff(addr);
    }
    held.joining(&key);
    match join_root(&addr, me, instance_id, false).await {
        Ok((JoinOutcome::Accepted, root_id)) if !root_id.is_empty() => {
            // The same key `may_join` derives when probing this root.
            let new_key = root_key(&root_id, &addr);
            if held.as_ref().is_none_or(|h| h.key != new_key) {
                // Logged only when the holder changes: re-joins of the same
                // root (a re-resolve, a copy of its record) are routine.
                tracing::info!("mDNS: joined cluster '{}' at root {addr}", me.cluster);
            }
            *held = Some(Held {
                key: new_key,
                addr: addr.clone(),
            });
            if root_id == id {
                TryOutcome::Joined(addr)
            } else {
                // It restarted between probe and join: we are a member of
                // the new run, which its own (new) record names.
                TryOutcome::Misnamed(root_id)
            }
        }
        Ok((JoinOutcome::Refused(reason), root_id)) if root_id == id => {
            // This root accepted our probe a moment ago and now refuses the
            // join itself: it no longer has this shard.
            release_if_holder(&mut held, &key, &reason);
            TryOutcome::Refused(reason)
        }
        // Unproven, or another root answered: retry rather than let anyone's
        // word close this record.
        Ok((JoinOutcome::Refused(reason), _)) => {
            tracing::debug!("mDNS: join via {addr} not accepted: {reason}");
            TryOutcome::Failed(addr)
        }
        Ok(_) => TryOutcome::Failed(addr),
        Err(e) => {
            tracing::debug!("mDNS: join via {addr} failed: {e}");
            TryOutcome::Failed(addr)
        }
    }
}

/// The holder `key` refused this shard (proven): it no longer has it.
fn release_if_holder(held: &mut Option<Held>, key: &str, reason: &str) {
    if held.as_ref().is_some_and(|h| h.key == key) {
        tracing::info!("root {key} no longer has this shard ({reason}); free to join another");
        *held = None;
    }
}

/// An attempt in flight: its task id and abort handle, and its stage (see
/// [`try_root`]).
struct InFlight {
    task: tokio::task::Id,
    handle: tokio::task::AbortHandle,
    stage: Arc<std::sync::atomic::AtomicU8>,
}

/// How often an aggregate warning (unverified records, a full table) may
/// repeat.
const UNVERIFIED_WARN_EVERY: Duration = Duration::from_secs(60);

/// A proven record silent for this many rounds counts as stale (evictable).
const STALE_ROUNDS: u32 = 3;

/// A proven record silent for this many rounds is forgotten.
const RETIRE_ROUNDS: u32 = 4 * STALE_ROUNDS;

/// At most this many records per proven root id are kept from eviction
/// while fresh: anyone can copy a real root's id under new names.
const PROTECTED_PER_ID: usize = 2;

/// Why a record was closed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Closed {
    /// Its root refused this shard (proven).
    Refused,
    /// Anything else (its addresses proved another root).
    Other,
}

/// A rate-limited `warn`: at most one line every [`UNVERIFIED_WARN_EVERY`].
#[derive(Default)]
struct RateLimited {
    at: Option<tokio::time::Instant>,
}

impl RateLimited {
    fn due(&mut self) -> bool {
        let now = tokio::time::Instant::now();
        let due = self
            .at
            .is_none_or(|t| now.duration_since(t) >= UNVERIFIED_WARN_EVERY);
        if due {
            self.at = Some(now);
        }
        due
    }
}

/// The mDNS joiner's memory of root records.
#[derive(Default)]
struct MdnsRoots {
    records: HashMap<RecordKey, RootRecord>,
    /// Records closed for good, oldest first; re-opened by a goodbye for
    /// their name.
    done: HashMap<RecordKey, Closed>,
    done_order: std::collections::VecDeque<RecordKey>,
    /// Proven records already warned about (held off): once each.
    warned: HashSet<RecordKey>,
    /// Root ids whose hold-off was logged at `warn`: once per root id, so
    /// copies of a real root's record under new names add no lines.
    held_off_warned: HashSet<String>,
    /// Root ids whose refusal was logged at `warn`: once per root run.
    refused_warned: HashSet<String>,
    in_flight: HashMap<RecordKey, InFlight>,
    /// Records that never proved their root: anyone can make those, so they
    /// are reported in one rate-limited line, not one line each.
    unverified: HashSet<RecordKey>,
    unverified_warn: RateLimited,
    full_warn: RateLimited,
}

impl MdnsRoots {
    fn past_probe(&self, key: &RecordKey) -> bool {
        self.in_flight
            .get(key)
            .is_some_and(|f| f.stage.load(std::sync::atomic::Ordering::Acquire) == STAGE_COMMITTED)
    }

    /// Forget `key`, cancelling its attempt unless that got past the probe.
    fn forget(&mut self, key: &RecordKey) {
        self.records.remove(key);
        self.warned.remove(key);
        let cancelled = self.in_flight.get(key).is_some_and(|f| {
            f.stage
                .compare_exchange(
                    STAGE_PROBING,
                    STAGE_CANCELLED,
                    std::sync::atomic::Ordering::AcqRel,
                    std::sync::atomic::Ordering::Acquire,
                )
                .is_ok()
        });
        if cancelled && let Some(f) = self.in_flight.remove(key) {
            f.handle.abort();
        }
    }

    fn close(&mut self, key: &RecordKey, why: Closed) {
        self.forget(key);
        if self.done.insert(key.clone(), why).is_none() {
            self.done_order.push_back(key.clone());
        }
        // Over the cap: the oldest non-refusal goes first (anyone can make
        // those), so a flood cannot reopen a real root's refusal.
        while self.done.len() > MAX_DONE_RECORDS {
            let victim = self
                .done_order
                .iter()
                .position(|k| self.done.get(k) == Some(&Closed::Other))
                .unwrap_or(0);
            if let Some(k) = self.done_order.remove(victim) {
                self.done.remove(&k);
            }
        }
    }

    /// Re-open the closed record `key` (a goodbye came for its name).
    fn reopen(&mut self, key: &RecordKey) {
        if self.done.remove(key).is_some() {
            self.done_order.retain(|k| k != key);
        }
    }

    /// Note an unverified record (unreachable, wrong secret, or forged): a
    /// `warn` at most every [`UNVERIFIED_WARN_EVERY`], counting records.
    fn note_unverified(&mut self, key: &RecordKey) {
        if self.unverified.len() < 4 * MAX_ROOT_RECORDS {
            self.unverified.insert(key.clone());
        }
        if self.unverified_warn.due() {
            tracing::warn!(
                "mDNS: {} root record(s) of this cluster (latest {}) could not be verified \
                 -- unreachable, a different cluster secret, a root on another llama-rs \
                 version, or forged; retrying every {MDNS_UNREACHED_RETRY:?}",
                self.unverified.len(),
                key.0
            );
            self.unverified.clear();
        } else {
            tracing::debug!("mDNS: root {} still unverified", key.0);
        }
    }

    /// Remember (or refresh) `key` with `addrs`. `false` when the table is
    /// full of records that proved their roots, so this one is dropped.
    fn remember(&mut self, key: &RecordKey, addrs: Vec<String>) -> bool {
        let mut addrs = addrs;
        addrs.truncate(MAX_ROOT_ADDRS);
        if let Some(rec) = self.records.get_mut(key) {
            // The address that proved it stays first, then the addresses
            // known longest: a later resolve (anyone can send one) cannot
            // push out what the record already had. A round in which no
            // address answers puts the latest resolve's first instead (see
            // `RootRecord::latest`).
            let good = rec.proven_addr.clone();
            let mut merged: Vec<String> = Vec::new();
            let old = std::mem::take(&mut rec.addrs);
            for a in good.into_iter().chain(old).chain(addrs.iter().cloned()) {
                if !merged.contains(&a) && merged.len() < MAX_ROOT_ADDRS {
                    merged.push(a);
                }
            }
            rec.addrs = merged;
            rec.latest = addrs;
            rec.withdrawn = false;
            return true;
        }
        if self.records.len() >= MAX_ROOT_RECORDS {
            // Never an attempt past its probe. First a record already tried
            // without a proven answer, then one whose first probe still runs
            // (a real root answers fast, so it is rarely caught there), and
            // last a PROVEN record that is stale (silent for a while) or one
            // of more than a few names copying the same root id -- so neither
            // records of a root that is gone nor forged copies of a real
            // root's id can fill the table for good.
            let mut per_id: HashMap<&str, usize> = HashMap::new();
            let mut protected: HashSet<&RecordKey> = HashSet::new();
            let mut proven: Vec<(&RecordKey, &RootRecord)> =
                self.records.iter().filter(|(_, r)| r.proven).collect();
            // The holder's and the most recently answering records first.
            proven.sort_by_key(|(_, r)| (!r.joined, r.silent_rounds));
            for (k, r) in proven {
                let n = per_id.entry(k.1.as_str()).or_default();
                if r.silent_rounds < STALE_ROUNDS && *n < PROTECTED_PER_ID {
                    protected.insert(k);
                }
                *n += 1;
            }
            let pool_of = |pick: &dyn Fn(&RootRecord) -> bool| -> Vec<RecordKey> {
                self.records
                    .iter()
                    .filter(|(k, r)| !protected.contains(k) && pick(r) && !self.past_probe(k))
                    .map(|(k, _)| k.clone())
                    .collect()
            };
            let mut pool = pool_of(&|r| !r.proven && r.failed);
            if pool.is_empty() {
                pool = pool_of(&|r| !r.proven);
            }
            if pool.is_empty() {
                pool = pool_of(&|r| r.proven);
            }
            if pool.is_empty() {
                if self.full_warn.due() {
                    tracing::warn!(
                        "mDNS: the root table is full ({MAX_ROOT_RECORDS} records of live \
                         roots); ignoring new root records for now"
                    );
                }
                return false;
            }
            let victim = pool[rand::random::<u64>() as usize % pool.len()].clone();
            tracing::debug!("mDNS: evicting root record {} (table full)", victim.0);
            self.forget(&victim);
        }
        self.records.insert(
            key.clone(),
            RootRecord {
                addrs: addrs.clone(),
                first: addrs.iter().take(MAX_ROOT_ADDRS / 2).cloned().collect(),
                latest: addrs,
                proven: false,
                failed: false,
                proven_addr: None,
                silent_rounds: 0,
                joined: false,
                withdrawn: false,
            },
        );
        true
    }

    /// Record `outcome` of the attempt at `key`.
    fn settle(&mut self, key: &RecordKey, outcome: TryOutcome, cluster: &str) {
        let fullname = key.0.clone();
        match outcome {
            TryOutcome::Joined(addr) => {
                // `try_root` logged it if the holder changed.
                tracing::debug!("mDNS: root {fullname} has this shard (via {addr})");
                self.warned.remove(key);
                self.held_off_warned.remove(&key.1);
                if let Some(rec) = self.records.get_mut(key) {
                    rec.mark_proven(addr);
                    rec.joined = true;
                }
            }
            TryOutcome::Refused(reason) => {
                if self.refused_warned.len() >= MAX_DONE_RECORDS {
                    self.refused_warned.clear();
                }
                if self.refused_warned.insert(key.1.clone()) {
                    tracing::warn!("mDNS: root {fullname} refused this shard: {reason}");
                } else {
                    tracing::debug!("mDNS: root {fullname} refused this shard again: {reason}");
                }
                self.close(key, Closed::Refused);
            }
            TryOutcome::Misnamed(proven) => {
                tracing::debug!(
                    "mDNS: record {fullname} names id {}, but its addresses prove only root \
                     {proven}; dropping the record",
                    key.1
                );
                self.close(key, Closed::Other);
            }
            TryOutcome::HeldOff(addr) | TryOutcome::Failed(addr) => {
                let Some(rec) = self.records.get_mut(key) else {
                    return;
                };
                rec.mark_proven(addr);
                rec.joined = false;
                let first_for_key = self.warned.insert(key.clone());
                if self.held_off_warned.len() >= MAX_DONE_RECORDS {
                    self.held_off_warned.clear();
                }
                if first_for_key && self.held_off_warned.insert(key.1.clone()) {
                    tracing::warn!(
                        "mDNS: root {fullname} not joined yet (another root of cluster \
                         '{cluster}' holds this shard, or the join failed); retrying every \
                         {MDNS_UNREACHED_RETRY:?}"
                    );
                }
            }
            TryOutcome::Unreachable => {
                let Some(rec) = self.records.get_mut(key) else {
                    return;
                };
                if rec.withdrawn {
                    self.forget(key);
                    return;
                }
                rec.failed = true;
                rec.silent_rounds = rec.silent_rounds.saturating_add(1);
                if rec.proven && rec.silent_rounds >= RETIRE_ROUNDS {
                    // Its root is gone (crashed without a goodbye): retire
                    // the record. A fresh browse brings it back if not.
                    tracing::debug!("mDNS: root {fullname} silent too long; forgetting it");
                    self.forget(key);
                    return;
                }
                // Next round: the proven address (if any), the first
                // resolve's, then the latest resolve's, then the rest.
                let mut addrs: Vec<String> = Vec::new();
                let old = std::mem::take(&mut rec.addrs);
                for a in rec
                    .proven_addr
                    .iter()
                    .cloned()
                    .chain(rec.first.iter().cloned())
                    .chain(rec.latest.iter().cloned())
                    .chain(old)
                {
                    if !addrs.contains(&a) && addrs.len() < MAX_ROOT_ADDRS {
                        addrs.push(a);
                    }
                }
                rec.addrs = addrs;
                if !rec.proven {
                    self.note_unverified(key);
                } else {
                    tracing::debug!("mDNS: root {fullname} does not answer now");
                }
            }
        }
    }
}

/// Browse for roots of `me.cluster` and join them, one at a time (see
/// [`may_join`]).
///
/// Records are kept by (full name, TXT id), at most [`MAX_ROOT_RECORDS`],
/// and each one's addresses are probed concurrently in its own task, so a
/// flood of forged records neither stalls the loop nor delays a real root
/// that answers. A record closes for good when its root refuses this shard,
/// or when its addresses prove only a different root; one that could not be
/// reached, or that waits for the current holder to go, is retried every
/// [`MDNS_UNREACHED_RETRY`]; the holder itself is re-joined every
/// [`IP_REJOIN_INTERVAL`] (in its own task) and let go once it refuses the
/// shard or stops answering (see [`check_holder`]). While the shard has no
/// root, has proven roots it could not join, or lost its browse, a FRESH
/// browse is started every [`MDNS_FRESH_BROWSE_EVERY`].
async fn mdns_join_loop(
    me: ShardIdentity,
    instance_id: String,
    mut events: Events,
    mut daemon: Option<DaemonGuard>,
    rebrowse: Rebrowse,
    holder: Holder,
) {
    use futures::StreamExt;

    let mut roots = MdnsRoots::default();
    let mut attempts: tokio::task::JoinSet<(RecordKey, TryOutcome)> = tokio::task::JoinSet::new();
    let mut deaf = false;
    // The periodic holder check, in its own task (aborted with the loop).
    let mut holder_check: tokio::task::JoinSet<()> = tokio::task::JoinSet::new();
    let start = |roots: &mut MdnsRoots,
                 attempts: &mut tokio::task::JoinSet<(RecordKey, TryOutcome)>,
                 key: &RecordKey| {
        let Some(rec) = roots.records.get(key) else {
            return;
        };
        // At most one attempt per record, and no more attempts in all than
        // records (some may outlive a forgotten record); the next retry
        // tick picks up what is skipped here.
        if roots.in_flight.contains_key(key) || roots.in_flight.len() >= MAX_ROOT_RECORDS {
            return;
        }
        let (me, instance_id, holder) = (me.clone(), instance_id.clone(), holder.clone());
        let (k, addrs) = (key.clone(), rec.addrs.clone());
        let stage = Arc::new(std::sync::atomic::AtomicU8::new(STAGE_PROBING));
        let s = stage.clone();
        let handle = attempts.spawn(async move {
            let outcome = try_root(&me, &instance_id, &holder, &k.1, &addrs, &s).await;
            (k, outcome)
        });
        roots.in_flight.insert(
            key.clone(),
            InFlight {
                task: handle.id(),
                handle,
                stage,
            },
        );
    };

    let mut retry = tokio::time::interval_at(
        tokio::time::Instant::now() + MDNS_UNREACHED_RETRY,
        MDNS_UNREACHED_RETRY,
    );
    retry.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    // Re-joins the holding root periodically: keeps its membership fresh,
    // and lets the shard go when that root no longer has it or is gone.
    let mut rejoin = tokio::time::interval_at(
        tokio::time::Instant::now() + IP_REJOIN_INTERVAL,
        IP_REJOIN_INTERVAL,
    );
    rejoin.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    let mut fresh = tokio::time::interval_at(
        tokio::time::Instant::now() + MDNS_FRESH_BROWSE_EVERY,
        MDNS_FRESH_BROWSE_EVERY,
    );
    fresh.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);

    loop {
        tokio::select! {
            event = events.next() => {
                let Some(event) = event else {
                    // The browse ended: go on with a fresh one at the next
                    // `fresh` tick rather than spin on a closed stream.
                    tracing::warn!("mDNS: browse ended; restarting it periodically");
                    events = futures::stream::pending().boxed();
                    deaf = true;
                    continue;
                };
                match event {
                    ServiceEvent::ServiceResolved(svc) => {
                        if svc.get_property_val_str("role") != Some("root")
                            || svc.get_property_val_str("cluster") != Some(me.cluster.as_str())
                        {
                            continue;
                        }
                        let fullname = svc.get_fullname().to_string();
                        // An empty id is no id (a proven answer never
                        // carries one): the record is named by its fullname.
                        let id = svc
                            .get_property_val_str("id")
                            .filter(|s| !s.is_empty())
                            .unwrap_or(svc.get_fullname())
                            .to_string();
                        let key: RecordKey = (fullname.clone(), id);
                        if roots.done.contains_key(&key) {
                            continue;
                        }
                        // The TXT `proto` is anyone's word, so it decides
                        // nothing: the record is probed like any other, and a
                        // root of another protocol answers with a proven
                        // refusal naming both versions.
                        if let Some(p) = svc.get_property_val_str("proto")
                            && p != PROTOCOL_VERSION.to_string()
                        {
                            tracing::debug!(
                                "mDNS: record {fullname} says protocol {p}, this shard \
                                 {PROTOCOL_VERSION}; asking the root"
                            );
                        }
                        if !roots.remember(&key, resolved_addresses(&svc)) {
                            continue;
                        }
                        start(&mut roots, &mut attempts, &key);
                    }
                    ServiceEvent::ServiceRemoved(_, fullname) => {
                        // Anyone can send a goodbye, and a record may merely
                        // have expired while its root lives on: a record
                        // that proved its root stays until it stops
                        // answering; the holder is never released here
                        // (see `check_holder`).
                        let named: Vec<RecordKey> = roots
                            .records
                            .keys()
                            .chain(roots.done.keys())
                            .filter(|k| k.0 == fullname)
                            .cloned()
                            .collect();
                        for key in named {
                            roots.reopen(&key);
                            // A record with an attempt running keeps its slot
                            // until that settles: goodbyes cannot pile up
                            // attempts that cannot be cancelled, nor drop a
                            // real root mid-probe (it is dropped then if its
                            // root does not answer).
                            let keep = roots.in_flight.contains_key(&key);
                            match roots.records.get_mut(&key) {
                                Some(rec) if rec.proven || keep => rec.withdrawn = true,
                                Some(_) => roots.forget(&key),
                                None => {}
                            }
                        }
                    }
                    _ => {}
                }
            }
            Some(result) = attempts.join_next_with_id(), if !attempts.is_empty() => {
                let (task, done) = match result {
                    Ok((task, done)) => (task, Some(done)),
                    Err(e) => (e.id(), None),
                };
                // Only the attempt a record is tracking settles it: a stale
                // result (the record was forgotten and seen again since)
                // must not untrack the newer attempt.
                let tracked = roots
                    .in_flight
                    .iter()
                    .find(|(_, f)| f.task == task)
                    .map(|(k, _)| k.clone());
                if let Some(k) = &tracked {
                    roots.in_flight.remove(k);
                }
                if let (Some(k), Some((key, outcome))) = (tracked, done)
                    && k == key
                {
                    roots.settle(&key, outcome, &me.cluster);
                }
            }
            _ = rejoin.tick() => {
                // In its own task: a black-holed holder must not stall the
                // loop. One check at a time.
                if holder_check.is_empty() {
                    let (holder, me, instance_id) =
                        (holder.clone(), me.clone(), instance_id.clone());
                    holder_check.spawn(async move {
                        check_holder(&holder, &me, &instance_id).await;
                    });
                }
            }
            Some(_) = holder_check.join_next(), if !holder_check.is_empty() => {}
            _ = retry.tick(), if !roots.records.is_empty() => {
                // A joined record is retried only while the shard has no
                // holder, or another one (it may have been let go). A busy
                // lock (the other path deciding) skips them this round.
                let holder_key = holder
                    .try_lock()
                    .ok()
                    .map(|h| h.as_ref().map(|h| h.key.clone()));
                let due: Vec<RecordKey> = roots
                    .records
                    .iter()
                    .filter(|(k, r)| {
                        !r.joined
                            || holder_key
                                .as_ref()
                                .is_some_and(|h| h.as_deref() != Some(k.1.as_str()))
                    })
                    .map(|(k, _)| k.clone())
                    .collect();
                for key in due {
                    start(&mut roots, &mut attempts, &key);
                }
            }
            _ = fresh.tick() => {
                let unheld = holder.try_lock().ok().is_some_and(|h| h.is_none());
                // Only PROVEN roots not joined count: a forged record alone
                // must not restart the browse forever.
                let waiting = roots
                    .records
                    .values()
                    .any(|r| r.proven && !r.joined && r.silent_rounds < STALE_ROUNDS);
                if !(deaf || unheld || waiting) {
                    continue;
                }
                match rebrowse() {
                    Some((guard, stream)) => {
                        tracing::debug!("mDNS: starting a fresh browse");
                        events = stream;
                        // Drop the old daemon only now the new one runs.
                        drop(std::mem::replace(&mut daemon, guard));
                        deaf = false;
                    }
                    None => tracing::debug!("mDNS: a fresh browse could not start"),
                }
            }
        }
    }
}

/// Re-join the holding root (if any) and let the shard go when that root
/// no longer has it: it REFUSES the shard (proven by the holder itself), or
/// it gives no proven answer twice, a moment apart (it is gone; a gone
/// holder would otherwise keep the shard from every other root forever).
async fn check_holder(holder: &Holder, me: &ShardIdentity, instance_id: &str) {
    let mut held = holder.lock().await;
    let Some(current) = held.clone() else {
        return;
    };
    for attempt in 0..2 {
        if attempt > 0 {
            tokio::time::sleep(HOLDER_REPROBE_DELAY).await;
        }
        // The first try is a real re-join (keeps the membership fresh); a
        // repeat only asks who answers.
        match join_root(&current.addr, me, instance_id, attempt > 0).await {
            Ok((JoinOutcome::Refused(reason), id))
                if !id.is_empty() && root_key(&id, &current.addr) == current.key =>
            {
                // A proven answer from the holder: it is alive, so any
                // silence counted so far is over (refusals included).
                held.answered();
                // The holder itself refused. Only a refusal of MEMBERSHIP
                // frees the shard: the same root still accepting a probe
                // confirms it (a clock or version mismatch refuses probes
                // too, and then the root still has the shard).
                let confirmed = attempt == 0
                    && matches!(
                        join_root(&current.addr, me, instance_id, true).await,
                        Ok((JoinOutcome::Accepted, pid))
                            if root_key(&pid, &current.addr) == current.key
                    );
                if confirmed {
                    tracing::info!(
                        "root {} no longer has this shard ({reason}); free to join another",
                        current.addr
                    );
                    *held = None;
                } else {
                    tracing::warn!(
                        "root {} refuses this shard's requests ({reason}) but still holds it; \
                         not joining another root",
                        current.addr
                    );
                }
                return;
            }
            Ok((JoinOutcome::Accepted, id)) if !id.is_empty() => {
                held.answered();
                let key = root_key(&id, &current.addr);
                if key != current.key {
                    if attempt == 0 {
                        // It restarted at its address and took us back. Its
                        // first calls may arrive before this guard publishes
                        // the switch: they wait for it, not refused.
                        held.joining(&key);
                        tracing::info!("root {} is a new run now ({key}); joined it", current.addr);
                        *held = Some(Held {
                            key,
                            addr: current.addr.clone(),
                        });
                    } else {
                        tracing::info!("root {} restarted; free to join again", current.addr);
                        *held = None;
                    }
                }
                return;
            }
            // Another root's proven refusal at that address: the holder is
            // not there any more.
            Ok((JoinOutcome::Refused(_), id)) if !id.is_empty() => {
                tracing::info!("root {} is gone; this shard may join another", current.addr);
                *held = None;
                return;
            }
            // Unproven, or no answer: not the holder's word; ask once more.
            _ => {}
        }
    }
    // Silent now (see `let_go_if_silent_long`).
    let_go_if_silent_long(&mut held, &current.addr);
}

/// Join the root at `root` by IP, starting after `wait` (whether or not
/// mDNS found a root meanwhile), then re-join every [`IP_REJOIN_INTERVAL`]
/// so a restarted root gets the shard back. Each round first asks the root
/// its id: while ANOTHER live root holds this shard, the by-IP root is not
/// joined (the same root reached both ways is simply re-joined).
async fn ip_join_loop(
    me: ShardIdentity,
    instance_id: String,
    root: String,
    wait: Duration,
    holder: Holder,
) {
    if !wait.is_zero() {
        tokio::time::sleep(wait).await;
    }
    let mut announced = false;
    // Short retry while the root is not up yet; the steady re-join cadence
    // once it has answered.
    let mut backoff = Duration::from_millis(250);
    let mut last: Option<JoinOutcome> = None;
    let mut failures: u32 = 0;
    let mut warned_held = false;
    loop {
        if !announced {
            let note = if holder.lock().await.is_some() {
                " (alongside the root found over mDNS)"
            } else if wait.is_zero() {
                ""
            } else {
                " (no root found over mDNS)"
            };
            tracing::info!(
                "joining cluster '{}' by IP at root {root}{note}",
                me.cluster
            );
            announced = true;
        }
        let attempt = async {
            // One literal per round -- the first of the name's addresses
            // that connects: the probe, the join and the holder record all
            // use it.
            let (literal, channel) = connect_first(&root).await?;
            let target = literal.to_string();
            let (probe, root_id) =
                join_root_on(literal, channel.clone(), &me, &instance_id, true).await?;
            if root_id.is_empty() {
                // No proven answer: nothing to act on this round.
                // The reply's own text, unless it only repeats ours.
                let why = match probe {
                    JoinOutcome::Refused(r) if r != NO_ROOT_PROOF => format!(" ({r})"),
                    _ => String::new(),
                };
                return Err(DistributedError::Config(format!(
                    "root {root} answered but did not prove the cluster secret{why}; check \
                     that the root and this shard use the same secret and llama-rs version"
                )));
            }
            // A PROVEN refusal of the probe (another cluster, protocol or
            // clock) would refuse the join just the same: report it rather
            // than spend a second claim on a join certain to fail.
            if let JoinOutcome::Refused(reason) = &probe {
                return Err(DistributedError::Config(format!(
                    "root {root} refuses this shard: {reason}"
                )));
            }
            let probe_accepted = probe == JoinOutcome::Accepted;
            let key = root_key(&root_id, &target);
            let mut held = holder.lock().await;
            if !may_join(&mut held, &key, &me, &instance_id).await {
                return Ok(None);
            }
            held.joining(&key);
            let (outcome, joined_id) =
                join_root_on(literal, channel, &me, &instance_id, false).await?;
            // A membership refusal: the same root accepted the probe just
            // now (a refused probe -- clock, version -- says nothing).
            if matches!(outcome, JoinOutcome::Refused(_))
                && probe_accepted
                && !joined_id.is_empty()
                && held
                    .as_ref()
                    .is_some_and(|h| h.key == root_key(&joined_id, &target))
            {
                // The root that holds us no longer has us (another shard
                // superseded this address, or it refused): we are free.
                *held = None;
            }
            if outcome == JoinOutcome::Accepted {
                // The id of the run that actually accepted (it may have
                // restarted since the probe above).
                let key = root_key(&joined_id, &target);
                if held.as_ref().is_some_and(|h| h.key != key) {
                    tracing::info!("root {root} is a new run now ({key}); joined it");
                }
                *held = Some(Held { key, addr: target });
            }
            Ok::<_, DistributedError>(Some(outcome))
        };
        let delay = match attempt.await {
            Ok(None) => {
                if last.is_some() || !warned_held {
                    tracing::warn!(
                        "another live root holds this shard; not joining {root} while it does"
                    );
                    warned_held = true;
                } else {
                    tracing::debug!("another root holds this shard; not joining {root} for now");
                }
                // A later join here is a change of root: log it.
                last = None;
                failures = 0;
                IP_REJOIN_INTERVAL
            }
            Ok(Some(outcome)) => {
                if last.as_ref() != Some(&outcome) {
                    match &outcome {
                        JoinOutcome::Accepted => {
                            tracing::info!("joined cluster '{}' at root {root}", me.cluster)
                        }
                        JoinOutcome::Refused(r) => {
                            tracing::warn!("root {root} refused: {r}")
                        }
                    }
                }
                last = Some(outcome);
                backoff = Duration::from_millis(250);
                failures = 0;
                IP_REJOIN_INTERVAL
            }
            Err(e) => {
                failures = failures.saturating_add(1);
                if failures % IP_FAILURE_WARN_EVERY == 1 {
                    tracing::warn!(
                        "cannot join root {root} ({e}); still trying (attempt {failures})"
                    );
                } else {
                    tracing::debug!("join via {root} failed: {e}; retrying in {backoff:?}");
                }
                let d = backoff;
                backoff = (backoff * 2).min(Duration::from_secs(5));
                d
            }
        };
        tokio::time::sleep(delay).await;
    }
}

/// A root seen on the network by [`browse_roots`].
#[derive(Debug, Clone)]
pub struct FoundRoot {
    pub cluster: String,
    pub instance: String,
    /// `root` (a pipeline coordinator) or `gateway` (a router gateway).
    pub role: String,
    /// `ip:port` of its Join service, one per advertised address.
    pub addresses: Vec<String>,
    /// The wire version it speaks: the shard protocol for a root, the peer
    /// protocol for a gateway.
    pub protocol: String,
}

/// Listen for root and gateway advertisements for `window` and report every
/// distinct one seen. For operators: "is my root visible from this machine?"
pub async fn browse_roots(window: Duration) -> DistributedResult<Vec<FoundRoot>> {
    let (daemon, events) = browse()?;
    let mut found: BTreeMap<String, FoundRoot> = BTreeMap::new();
    let deadline = tokio::time::Instant::now() + window;
    while let Ok(Ok(event)) = tokio::time::timeout_at(deadline, events.recv_async()).await {
        if let ServiceEvent::ServiceResolved(svc) = event {
            let role = svc.get_property_val_str("role").unwrap_or_default();
            if role != "root" && role != "gateway" {
                continue;
            }
            let role = role.to_string();
            let mut addresses: Vec<String> = svc
                .get_addresses()
                .iter()
                .map(|a| SocketAddr::new(a.to_ip_addr(), svc.get_port()).to_string())
                .collect();
            addresses.sort();
            found.insert(
                svc.get_fullname().to_string(),
                FoundRoot {
                    cluster: svc
                        .get_property_val_str("cluster")
                        .unwrap_or("?")
                        .to_string(),
                    instance: svc.get_fullname().to_string(),
                    role,
                    addresses,
                    protocol: svc.get_property_val_str("proto").unwrap_or("?").to_string(),
                },
            );
        }
    }
    let _ = daemon.shutdown();
    Ok(found.into_values().collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::StreamExt;
    use std::sync::atomic::AtomicU8;

    fn join(name: &str, port: u32, rank: u32, host: &str) -> JoinRequest {
        JoinRequest {
            cluster: "lab".into(),
            shard_name: name.into(),
            grpc_port: port,
            advertise_host: host.into(),
            rank,
            protocol_version: PROTOCOL_VERSION,
            backend_name: "cpu".into(),
            instance_id: String::new(),
            probe: false,
            nonce: Vec::new(),
            claim: Vec::new(),
            root_address: String::new(),
            issued_at_ms: 0,
        }
    }

    /// The secret every in-process discovery test shares.
    const TEST_SECRET: &[u8] = b"pipeline-discovery-test-secret-0123456789";

    fn ts() -> Secret {
        Secret::from_bytes(TEST_SECRET.to_vec())
    }

    /// [`ts`] in a file, as a `file:` spec a root's config can name.
    fn ts_spec() -> (tempfile::TempDir, String) {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("cluster.secret");
        std::fs::write(&path, TEST_SECRET).unwrap();
        let spec = format!("file:{}", path.display());
        (dir, spec)
    }

    /// A Join client that signs every request as a shard holding [`ts`].
    /// The second field is the root address the claims are made for.
    struct SigningClient(ClusterServiceClient<tonic::transport::Channel>, String);

    impl SigningClient {
        async fn join(&mut self, mut req: JoinRequest) -> Result<Response<JoinResponse>, Status> {
            req.nonce = nonce().to_vec();
            req.issued_at_ms = now_ms();
            req.root_address = self.1.clone();
            req.claim = Vec::new();
            req.claim = shard_claim(&ts(), &req).to_vec();
            self.0.join(req).await
        }
    }

    #[test]
    fn cluster_names_are_restricted() {
        validate_cluster_name("lab-1_a").unwrap();
        assert!(validate_cluster_name("").is_err());
        assert!(validate_cluster_name("has space").is_err());
        assert!(validate_cluster_name(&"x".repeat(33)).is_err());
    }

    #[test]
    fn the_dial_address_is_the_peer_ip_unless_overridden() {
        let peer: SocketAddr = "[::ffff:10.1.2.3]:40000".parse().unwrap();
        assert_eq!(
            dial_address(Some(peer), &join("a", 50051, 0, "")).unwrap(),
            "10.1.2.3:50051",
            "an IPv4-mapped peer dials back as plain IPv4"
        );
        assert_eq!(
            dial_address(Some(peer), &join("a", 50051, 0, "gpu-box.lan")).unwrap(),
            "gpu-box.lan:50051"
        );
        assert_eq!(
            dial_address(None, &join("a", 7, 0, "fd00::5")).unwrap(),
            "[fd00::5]:7"
        );
        assert!(dial_address(Some(peer), &join("a", 0, 0, "")).is_err());
        assert!(dial_address(Some(peer), &join("a", 70000, 0, "")).is_err());
    }

    /// Names that already look like a uniquified name never collide.
    #[test]
    fn joined_names_are_made_unique_without_collisions() {
        let j = |name: &str, addr: &str| JoinedShard {
            name: name.into(),
            address: addr.into(),
            rank: 0,
            backend: String::new(),
            instance_id: String::new(),
        };
        let specs = order_members([
            j("a", "10.0.0.1:1"),
            j("a", "10.0.0.2:1"),
            j("a#2", "10.0.0.3:1"),
        ]);
        let mut names: Vec<&str> = specs.iter().map(|s| s.name.as_str()).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), 3, "{names:?}");
    }

    #[test]
    fn membership_orders_by_rank_then_name_and_dedups_names() {
        let j = |name: &str, addr: &str, rank| JoinedShard {
            name: name.into(),
            address: addr.into(),
            rank,
            backend: String::new(),
            instance_id: String::new(),
        };
        let specs = order_members([
            j("b", "10.0.0.2:1", 0),
            j("z", "10.0.0.9:1", 0),
            j("a", "10.0.0.3:1", 1),
            j("b", "10.0.0.1:1", 0),
        ]);
        let got: Vec<(&str, &str)> = specs
            .iter()
            .map(|s| (s.name.as_str(), s.address.as_str()))
            .collect();
        assert_eq!(
            got,
            [
                ("b", "10.0.0.1:1"),
                ("b#2", "10.0.0.2:1"),
                ("z", "10.0.0.9:1"),
                ("a", "10.0.0.3:1")
            ]
        );
    }

    async fn client(port: u16) -> SigningClient {
        let ch =
            super::super::transport::endpoint(&format!("127.0.0.1:{port}"), Duration::from_secs(2))
                .unwrap()
                .connect()
                .await
                .unwrap();
        SigningClient(ClusterServiceClient::new(ch), format!("127.0.0.1:{port}"))
    }

    /// A Join without a valid claim (no secret, or another one) is refused
    /// before anything else -- not even a probe is answered.
    #[tokio::test]
    async fn a_join_without_the_secret_is_refused_outright() {
        let server = start_join_server("lab", ts(), true, "root-test", 0, 0, &[])
            .await
            .unwrap();
        let ch = super::super::transport::endpoint(
            &format!("127.0.0.1:{}", server.port),
            Duration::from_secs(2),
        )
        .unwrap()
        .connect()
        .await
        .unwrap();
        let mut raw = ClusterServiceClient::new(ch);
        // Unsigned, and signed with another secret; a probe too.
        let mut wrong = join("x", 1, 0, "");
        wrong.nonce = nonce().to_vec();
        wrong.claim = shard_claim(&Secret::from_bytes(b"not-the-secret".to_vec()), &wrong).to_vec();
        let mut probe = wrong.clone();
        probe.probe = true;
        for req in [join("x", 1, 0, ""), wrong, probe] {
            let r = raw.join(req).await.unwrap().into_inner();
            assert!(!r.accepted);
            assert!(r.root_id.is_empty(), "nothing is revealed");
        }
        assert!(server.members.lock().unwrap().members.is_empty());
        let _ = server.shutdown.send(());
    }

    /// A correctly signed claim is bound to every field and to the root it
    /// was made for: changing any field, or presenting it to another root
    /// (a claim collected by a fake root), fails.
    #[tokio::test]
    async fn a_claim_is_bound_to_its_fields_and_its_root() {
        let server = start_join_server("lab", ts(), true, "root-test", 0, 0, &[])
            .await
            .unwrap();
        let here = format!("127.0.0.1:{}", server.port);
        let ch = super::super::transport::endpoint(&here, Duration::from_secs(2))
            .unwrap()
            .connect()
            .await
            .unwrap();
        let mut raw = ClusterServiceClient::new(ch);
        let signed = |root_address: &str| {
            let mut r = JoinRequest {
                instance_id: "id-f".into(),
                root_address: root_address.into(),
                nonce: nonce().to_vec(),
                issued_at_ms: now_ms(),
                ..join("f", 50051, 0, "")
            };
            r.claim = shard_claim(&ts(), &r).to_vec();
            r
        };
        // The genuine claim is accepted.
        assert!(raw.join(signed(&here)).await.unwrap().into_inner().accepted);
        // Each field changed after signing breaks it.
        type Tamper = Box<dyn Fn(&mut JoinRequest)>;
        let tampers: Vec<Tamper> = vec![
            Box::new(|r| r.advertise_host = "10.6.6.6".into()),
            Box::new(|r| r.grpc_port += 1),
            Box::new(|r| r.probe = !r.probe),
            Box::new(|r| r.instance_id = "id-other".into()),
            Box::new(|r| r.shard_name = "renamed".into()),
            Box::new(|r| r.rank += 1),
            Box::new(|r| r.nonce[0] ^= 1),
            Box::new(|r| r.backend_name = "gpu".into()),
            Box::new(|r| r.protocol_version += 1),
            Box::new(|r| r.root_address = "127.0.0.1:1".into()),
        ];
        for tamper in tampers {
            let mut r = signed(&here);
            tamper(&mut r);
            let reply = raw.join(r).await.unwrap().into_inner();
            assert!(!reply.accepted && reply.root_id.is_empty());
        }
        // Signed for another root (what a fake root would have collected).
        let reply = raw
            .join(signed("10.1.2.3:50050"))
            .await
            .unwrap()
            .into_inner();
        assert!(!reply.accepted && reply.root_id.is_empty());
        let _ = server.shutdown.send(());
    }

    /// With the address check off (NAT), a claim must name the shard's
    /// dial-back host, so a relayed claim cannot enrol the relay's address.
    #[tokio::test]
    async fn without_the_address_check_a_claim_must_name_its_host() {
        let server = start_join_server("lab", ts(), false, "root-n", 0, 0, &[])
            .await
            .unwrap();
        let here = format!("127.0.0.1:{}", server.port);
        let ch = super::super::transport::endpoint(&here, Duration::from_secs(2))
            .unwrap()
            .connect()
            .await
            .unwrap();
        let mut raw = ClusterServiceClient::new(ch);
        let signed = |host: &str| {
            let mut r = JoinRequest {
                instance_id: "id-n".into(),
                // As seen through NAT: not this root's own address.
                root_address: "203.0.113.7:50050".into(),
                nonce: nonce().to_vec(),
                issued_at_ms: now_ms(),
                ..join("n", 50051, 0, host)
            };
            r.claim = shard_claim(&ts(), &r).to_vec();
            r
        };
        let no_host = raw.join(signed("")).await.unwrap().into_inner();
        assert!(!no_host.accepted);
        assert!(
            no_host.message.contains("--advertise-host"),
            "{}",
            no_host.message
        );
        let ok = raw.join(signed("10.0.0.9")).await.unwrap().into_inner();
        assert!(ok.accepted, "{}", ok.message);
        assert_eq!(ok.assigned_address, "10.0.0.9:50051");
        let _ = server.shutdown.send(());
    }

    /// A verified claim is acted on once and only while fresh: a replayed
    /// claim, or one signed far from the root's clock, enrols nobody.
    #[tokio::test]
    async fn a_claim_cannot_be_replayed_or_used_stale() {
        let server = start_join_server("lab", ts(), true, "root-r", 0, 0, &[])
            .await
            .unwrap();
        let here = format!("127.0.0.1:{}", server.port);
        let ch = super::super::transport::endpoint(&here, Duration::from_secs(2))
            .unwrap()
            .connect()
            .await
            .unwrap();
        let mut raw = ClusterServiceClient::new(ch);
        let signed = |issued_at_ms: u64| {
            let mut r = JoinRequest {
                instance_id: "id-r".into(),
                root_address: here.clone(),
                nonce: nonce().to_vec(),
                issued_at_ms,
                ..join("r", 50051, 0, "")
            };
            r.claim = shard_claim(&ts(), &r).to_vec();
            r
        };
        let claim = signed(now_ms());
        assert!(raw.join(claim.clone()).await.unwrap().into_inner().accepted);
        let replay = raw.join(claim).await.unwrap().into_inner();
        assert!(
            !replay.accepted && replay.root_id.is_empty(),
            "a replay is unproven"
        );
        let skew = u64::try_from(crate::distributed::secret::CLAIM_MAX_SKEW.as_millis()).unwrap();
        let stale = raw
            .join(signed(now_ms() - skew - 60_000))
            .await
            .unwrap()
            .into_inner();
        assert!(!stale.accepted);
        assert!(stale.message.contains("clock"), "{}", stale.message);
        assert_eq!(stale.root_id, "root-r", "a skew refusal is proven");
        let _ = server.shutdown.send(());
    }

    /// A record's advertised id is anyone's word: a record naming the
    /// holder's id but pointing at ANOTHER live root must not let the shard
    /// join that root while the holder lives.
    #[tokio::test]
    async fn a_record_claiming_the_holders_id_cannot_move_the_shard() {
        let x = start_join_server("lab", ts(), true, "root-x", 0, 0, &[])
            .await
            .unwrap();
        let z = start_join_server("lab", ts(), true, "root-z", 0, 0, &[])
            .await
            .unwrap();
        let holder = Holder::new(Some(Held {
            key: "root-x".into(),
            addr: format!("127.0.0.1:{}", x.port),
        }));
        let forged = vec![format!("127.0.0.1:{}", z.port)];
        let outcome = try_root(
            &shard("id-h"),
            "id-h",
            &holder,
            "root-x",
            &forged,
            &AtomicU8::new(STAGE_PROBING),
        )
        .await;
        assert_eq!(outcome, TryOutcome::Misnamed("root-z".into()));
        assert_eq!(
            holder
                .lock()
                .await
                .as_ref()
                .map(|h| h.key.clone())
                .as_deref(),
            Some("root-x")
        );
        assert_eq!(z.members.lock().unwrap().calls, 0, "Z was never joined");
        let _ = x.shutdown.send(());
        let _ = z.shutdown.send(());
    }

    /// Unproven answers are nobody's word: a reply whose proof was made for
    /// the other `accepted` value yields no root id, and an unproven refusal
    /// at the holder's address does not release the shard.
    #[tokio::test]
    async fn unproven_answers_neither_identify_a_root_nor_release_a_shard() {
        // Refuses, with a proof computed for an ACCEPTED reply.
        struct Flipper;
        #[tonic::async_trait]
        impl ClusterService for Flipper {
            async fn join(
                &self,
                request: Request<JoinRequest>,
            ) -> Result<Response<JoinResponse>, Status> {
                let req = request.into_inner();
                // Proven as an ACCEPTED reply, sent as a refusal.
                let mut reply = prove(
                    &ts(),
                    &req.cluster,
                    &req.nonce,
                    "flip",
                    JoinResponse {
                        accepted: true,
                        message: "no".into(),
                        ..JoinResponse::default()
                    },
                );
                reply.accepted = false;
                Ok(Response::new(reply))
            }
        }
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        tokio::spawn(
            super::super::transport::server()
                .add_service(ClusterServiceServer::new(Flipper))
                .serve_with_incoming(super::super::transport::incoming(listener)),
        );
        let (outcome, id) = join_root(&addr, &shard("id-u"), "id-u", false)
            .await
            .unwrap();
        assert!(matches!(outcome, JoinOutcome::Refused(_)));
        assert!(id.is_empty(), "the proof was for the other outcome");

        // The "holder" at that address answers only unproven: that is not
        // its word (no refusal is recorded), so it counts as silence -- and
        // a holder silent for the whole grace is let go, as a dead one is.
        let holder = Holder::new(Some(Held {
            key: "flip".into(),
            addr: addr.clone(),
        }));
        check_holder(&holder, &shard("id-u"), "id-u").await;
        assert!(holder.lock().await.is_some(), "not released on its word");
        tokio::time::sleep(HOLDER_SILENCE_GRACE).await;
        check_holder(&holder, &shard("id-u"), "id-u").await;
        assert!(holder.lock().await.is_none());
    }

    /// A shard trusts only a root that proves the secret: a root holding
    /// another secret is treated as a refusal (so it never holds the shard).
    #[tokio::test]
    async fn a_shard_refuses_a_root_that_cannot_prove_the_secret() {
        // The root holds a different secret, so it refuses our claim; and a
        // root that "accepts" without the secret fails our proof check.
        let other = Secret::from_bytes(b"another-cluster-secret-0123456789".to_vec());
        let server = start_join_server("lab", other, true, "root-x", 0, 0, &[])
            .await
            .unwrap();
        let addr = format!("127.0.0.1:{}", server.port);
        let (outcome, _) = join_root(&addr, &shard("id-s"), "id-s", false)
            .await
            .unwrap();
        assert!(matches!(outcome, JoinOutcome::Refused(_)));
        let holder = Holder::default();
        let outcome = try_root(
            &shard("id-s"),
            "id-s",
            &holder,
            "root-x",
            std::slice::from_ref(&addr),
            &AtomicU8::new(STAGE_PROBING),
        )
        .await;
        assert_eq!(outcome, TryOutcome::Unreachable);
        // An unproven answer (no root id) never passes for an empty TXT id.
        assert!(matches!(
            probe_any(std::slice::from_ref(&addr), "", &shard("id-s"), "id-s").await,
            Probe::Nothing
        ));
        assert!(
            holder.lock().await.is_none(),
            "an unproven root never holds the shard"
        );
        let _ = server.shutdown.send(());

        // A "root" that accepts anything but cannot produce the proof.
        struct Liar;
        #[tonic::async_trait]
        impl ClusterService for Liar {
            async fn join(
                &self,
                _request: Request<JoinRequest>,
            ) -> Result<Response<JoinResponse>, Status> {
                Ok(Response::new(JoinResponse {
                    accepted: true,
                    message: String::new(),
                    assigned_address: String::new(),
                    root_id: "liar".into(),
                    proof: vec![0; TAG_LEN],
                }))
            }
        }
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let liar = listener.local_addr().unwrap().to_string();
        tokio::spawn(
            super::super::transport::server()
                .add_service(ClusterServiceServer::new(Liar))
                .serve_with_incoming(super::super::transport::incoming(listener)),
        );
        let (outcome, id) = join_root(&liar, &shard("id-s"), "id-s", false)
            .await
            .unwrap();
        assert!(matches!(outcome, JoinOutcome::Refused(_)), "{outcome:?}");
        assert!(id.is_empty());
    }

    /// The whole root-side protocol without multicast: joins land, wrong
    /// clusters and protocols are refused, the membership freezes once the
    /// target is met, and late joiners are told why they were turned away.
    #[tokio::test]
    async fn the_root_dials_a_new_member_back() {
        let server = start_join_server_with(JoinServerOptions {
            cluster: "lab",
            secret: ts(),
            verify_root_address: true,
            root_id: "root-dial",
            bind: "::",
            port: 0,
            capacity: 0,
            listed: &[],
            verify_dial_back: true,
        })
        .await
        .unwrap();
        let shard = crate::distributed::ShardServer::new("real", false)
            .with_secret(ts())
            .with_cluster("lab");
        let id = shard.instance_id().to_string();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = u32::from(listener.local_addr().unwrap().port());
        tokio::spawn(shard.serve_on(listener));
        let dead = {
            let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            u32::from(l.local_addr().unwrap().port())
        };
        let mut c = client(server.port).await;
        let with_id = |port: u32, id: &str| JoinRequest {
            instance_id: id.into(),
            ..join("real", port, 0, "")
        };
        // A claim naming the real shard's id, dialing back somewhere that
        // cannot prove it (a replayer's address): nothing is enrolled.
        let r = c.join(with_id(dead, &id)).await.unwrap().into_inner();
        assert!(
            !r.accepted && r.message.contains("did not prove"),
            "{}",
            r.message
        );
        let r = c
            .join(with_id(port, "someone-else"))
            .await
            .unwrap()
            .into_inner();
        assert!(!r.accepted, "{}", r.message);
        // The shard itself, at its own address: admitted.
        let r = c.join(with_id(port, &id)).await.unwrap().into_inner();
        assert!(r.accepted, "{}", r.message);
        let members = server.members.lock().unwrap().members.len();
        assert_eq!(members, 1);
    }

    /// A member that re-joins after the freeze from a new address, and
    /// proves there it is the same process, is followed: the membership
    /// and the shared moved-shards map name its new address (so the monitor
    /// and recovery dial it there), not the one it was planned at.
    #[tokio::test]
    async fn a_member_that_moves_after_the_freeze_is_followed() {
        let server = start_join_server_with(JoinServerOptions {
            cluster: "lab",
            secret: ts(),
            verify_root_address: true,
            root_id: "root-move",
            bind: "127.0.0.1",
            port: 0,
            capacity: 0,
            listed: &[],
            verify_dial_back: true,
        })
        .await
        .unwrap();
        // One shard process reachable at two ports: its "old" and "new"
        // addresses.
        let shard = crate::distributed::ShardServer::new("mover", false)
            .with_secret(ts())
            .with_cluster("lab");
        let id = shard.instance_id().to_string();
        let first = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let second = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let (p1, p2) = (
            u32::from(first.local_addr().unwrap().port()),
            u32::from(second.local_addr().unwrap().port()),
        );
        tokio::spawn(
            crate::distributed::transport::server()
                .add_service(shard.into_service())
                .serve_with_incoming(futures::stream::select(
                    crate::distributed::transport::incoming(first),
                    crate::distributed::transport::incoming(second),
                )),
        );
        let mut c = client(server.port).await;
        let at = |port: u32| JoinRequest {
            instance_id: id.clone(),
            ..join("mover", port, 0, "")
        };
        let r = c.join(at(p1)).await.unwrap().into_inner();
        assert!(r.accepted, "{}", r.message);
        let planned = server.members.lock().unwrap().members[&format!("id:{id}")]
            .address
            .clone();
        server.members.lock().unwrap().frozen = true;
        let r = c.join(at(p2)).await.unwrap().into_inner();
        assert!(r.accepted, "{}", r.message);
        let now = server.members.lock().unwrap().members[&format!("id:{id}")]
            .address
            .clone();
        assert_ne!(now, planned, "the member's address follows it");
        assert!(now.ends_with(&format!(":{p2}")), "{now}");
        let moved = server.members.lock().unwrap().moved.clone();
        assert_eq!(moved.current(&planned), now);
    }

    /// A member that re-joins from another address which cannot be dialed
    /// back right now is told to retry -- never refused in the root's proven
    /// word, which would make it let this root go.
    #[tokio::test]
    async fn a_members_failed_dial_back_is_retryable() {
        let server = start_join_server_with(JoinServerOptions {
            cluster: "lab",
            secret: ts(),
            verify_root_address: true,
            root_id: "root-flap",
            bind: "127.0.0.1",
            port: 0,
            capacity: 0,
            listed: &[],
            verify_dial_back: true,
        })
        .await
        .unwrap();
        let shard = crate::distributed::ShardServer::new("member", false)
            .with_secret(ts())
            .with_cluster("lab");
        let id = shard.instance_id().to_string();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = u32::from(listener.local_addr().unwrap().port());
        tokio::spawn(shard.serve_on(listener));
        let dead = {
            let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            u32::from(l.local_addr().unwrap().port())
        };
        let mut c = client(server.port).await;
        let at = |port: u32| JoinRequest {
            instance_id: id.clone(),
            ..join("member", port, 0, "")
        };
        assert!(c.join(at(port)).await.unwrap().into_inner().accepted);
        server.members.lock().unwrap().frozen = true;
        let status = c.join(at(dead)).await.unwrap_err();
        assert_eq!(status.code(), tonic::Code::Unavailable, "{status}");
    }

    #[tokio::test]
    async fn the_join_service_gathers_then_freezes() {
        let mut server = start_join_server("lab", ts(), true, "root-test", 0, 0, &[])
            .await
            .unwrap();
        let mut c = client(server.port).await;

        let wrong_cluster = JoinRequest {
            cluster: "other".into(),
            ..join("x", 1, 0, "")
        };
        assert!(!c.join(wrong_cluster).await.unwrap().into_inner().accepted);
        let wrong_proto = JoinRequest {
            protocol_version: PROTOCOL_VERSION + 1,
            ..join("x", 1, 0, "")
        };
        let r = c.join(wrong_proto).await.unwrap().into_inner();
        assert!(
            !r.accepted && r.message.contains("protocol"),
            "{}",
            r.message
        );

        let r = c.join(join("s1", 50051, 0, "")).await.unwrap().into_inner();
        assert!(r.accepted, "{}", r.message);
        assert_eq!(r.assigned_address, "127.0.0.1:50051");
        assert!(
            c.join(join("s0", 50052, 0, ""))
                .await
                .unwrap()
                .into_inner()
                .accepted
        );

        let cfg = DiscoveryConfig {
            cluster: "lab".into(),
            expected_shards: 2,
            timeout_secs: 5,
            ..Default::default()
        };
        let specs = gather(&server.members, &mut server.events, &cfg, server.port)
            .await
            .unwrap();
        let names: Vec<&str> = specs.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names, ["s0", "s1"]);

        let late = c.join(join("s2", 50053, 0, "")).await.unwrap().into_inner();
        assert!(
            !late.accepted && late.message.contains("already formed"),
            "{}",
            late.message
        );
        let again = c.join(join("s1", 50051, 0, "")).await.unwrap().into_inner();
        assert!(again.accepted, "a member re-joining is idempotent");
        let _ = server.shutdown.send(());
    }

    #[tokio::test]
    async fn gathering_without_a_target_settles_and_times_out_empty() {
        let mut server = start_join_server("lab", ts(), true, "root-test", 0, 0, &[])
            .await
            .unwrap();
        let cfg = DiscoveryConfig {
            cluster: "lab".into(),
            expected_shards: 0,
            settle_secs: 1,
            timeout_secs: 1,
            ..Default::default()
        };
        let err = gather(&server.members, &mut server.events, &cfg, server.port)
            .await
            .expect_err("nobody joined");
        assert!(err.to_string().contains("timed out"), "{err}");

        let mut server2 = start_join_server("lab", ts(), true, "root-test", 0, 0, &[])
            .await
            .unwrap();
        let mut c = client(server2.port).await;
        assert!(
            c.join(join("only", 9, 0, ""))
                .await
                .unwrap()
                .into_inner()
                .accepted
        );
        let cfg = DiscoveryConfig {
            timeout_secs: 10,
            ..cfg
        };
        let t0 = std::time::Instant::now();
        let specs = gather(&server2.members, &mut server2.events, &cfg, server2.port)
            .await
            .unwrap();
        assert_eq!(specs.len(), 1);
        assert!(
            t0.elapsed() < Duration::from_secs(5),
            "settled, not timed out"
        );
        let _ = server.shutdown.send(());
        let _ = server2.shutdown.send(());
    }

    fn with_id(name: &str, port: u32, id: &str) -> JoinRequest {
        JoinRequest {
            instance_id: id.into(),
            ..join(name, port, 0, "")
        }
    }

    /// A member's re-join whose advertise_host does not resolve right now
    /// keeps its admitted address -- not a proven refusal, which would make
    /// the shard let go of the root it serves. A NEW shard is refused.
    #[tokio::test]
    async fn a_members_rejoin_survives_a_resolver_failure() {
        let server = start_join_server("lab", ts(), true, "root-test", 0, 2, &[])
            .await
            .unwrap();
        let mut c = client(server.port).await;
        assert!(
            c.join(with_id("a", 1, "run-1"))
                .await
                .unwrap()
                .into_inner()
                .accepted
        );
        let admitted = server.members.lock().unwrap().members["id:run-1"]
            .address
            .clone();
        let unresolvable = |id: &str| JoinRequest {
            instance_id: id.into(),
            ..join("a", 1, 0, "no-such-host.invalid")
        };
        let rejoin = c.join(unresolvable("run-1")).await.unwrap().into_inner();
        assert!(rejoin.accepted, "{}", rejoin.message);
        assert_eq!(
            server.members.lock().unwrap().members["id:run-1"].address,
            admitted
        );
        let stranger = c.join(unresolvable("run-9")).await.unwrap().into_inner();
        assert!(!stranger.accepted);
        assert!(
            stranger.message.contains("could not be resolved"),
            "{}",
            stranger.message
        );
        let _ = server.shutdown.send(());
    }

    /// A shard restarted before the freeze (new instance id, same port)
    /// supersedes its previous run instead of taking a second stage.
    #[tokio::test]
    async fn a_restarted_shard_supersedes_its_previous_run() {
        let mut server = start_join_server("lab", ts(), true, "root-test", 0, 2, &[])
            .await
            .unwrap();
        let mut c = client(server.port).await;
        assert!(
            c.join(with_id("a", 1, "run-1"))
                .await
                .unwrap()
                .into_inner()
                .accepted
        );
        assert!(
            c.join(with_id("a", 1, "run-2"))
                .await
                .unwrap()
                .into_inner()
                .accepted
        );
        assert_eq!(server.members.lock().unwrap().members.len(), 1);
        assert!(
            c.join(with_id("b", 2, "id-b"))
                .await
                .unwrap()
                .into_inner()
                .accepted
        );
        let cfg = DiscoveryConfig {
            cluster: "lab".into(),
            expected_shards: 2,
            timeout_secs: 5,
            ..Default::default()
        };
        let specs = gather(&server.members, &mut server.events, &cfg, server.port)
            .await
            .unwrap();
        let names: Vec<&str> = specs.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names, ["a", "b"]);
        let _ = server.shutdown.send(());
    }

    /// A listed endpoint that does not hold the secret cannot claim a
    /// joining shard's identity: its unproven id is never recorded as a
    /// listed one, so the real shard still takes its joined slot.
    #[tokio::test]
    async fn an_unproven_listed_id_absorbs_no_join() {
        // The "listed" endpoint has no secret (so proves nothing).
        let impostor = super::super::ShardServer::new("listed", false);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let listed_addr = listener.local_addr().unwrap().to_string();
        let impostor_id = impostor.instance_id().to_string();
        tokio::spawn(impostor.serve_on(listener));
        let server = start_join_server("lab", ts(), true, "root-test", 0, 0, &[listed_addr])
            .await
            .unwrap();
        let recorded = server
            .members
            .lock()
            .unwrap()
            .listed_ids
            .contains(&impostor_id);
        assert!(!recorded, "an unproven id is not recorded");
        // A shard joining with that id is a joined member, not "listed".
        let mut c = client(server.port).await;
        let r = c
            .join(with_id("real", 7, &impostor_id))
            .await
            .unwrap()
            .into_inner();
        assert!(r.accepted);
        assert_eq!(server.members.lock().unwrap().members.len(), 1);
        let _ = server.shutdown.send(());
    }

    /// A refusal for another cluster is proven over the cluster the shard
    /// named, so the shard sees it as the root's own word.
    #[tokio::test]
    async fn a_wrong_cluster_refusal_is_proven() {
        let server = start_join_server("lab", ts(), true, "root-test", 0, 0, &[])
            .await
            .unwrap();
        let mut me = shard("id-w");
        me.cluster = "other".into();
        let (outcome, id) = join_root(&format!("127.0.0.1:{}", server.port), &me, "id-w", false)
            .await
            .unwrap();
        assert!(
            matches!(outcome, JoinOutcome::Refused(ref r) if r.contains("lab")),
            "{outcome:?}"
        );
        assert_eq!(id, "root-test", "proven: the root's own word");
        let _ = server.shutdown.send(());
    }

    /// A host-name advertise_host is resolved once, at the join, to the
    /// literal the cluster dials.
    #[tokio::test]
    async fn a_host_name_advertise_host_is_resolved_at_the_join() {
        let server = start_join_server("lab", ts(), true, "root-test", 0, 0, &[])
            .await
            .unwrap();
        let mut c = client(server.port).await;
        let r = c
            .join(JoinRequest {
                instance_id: "id-h".into(),
                ..join("h", 50051, 0, "localhost")
            })
            .await
            .unwrap()
            .into_inner();
        assert!(r.accepted, "{}", r.message);
        let literal: SocketAddr = r.assigned_address.parse().expect("a literal address");
        assert!(literal.ip().is_loopback(), "{literal}");
        let _ = server.shutdown.send(());
    }

    /// A listed shard that was not up when the root started, and joined
    /// before its re-probe could recognise it, gives its joined slot back
    /// before the freeze instead of standing in for a missing shard.
    #[tokio::test]
    async fn a_late_listed_shard_gives_its_joined_slot_back() {
        let slot = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let listed_addr = slot.local_addr().unwrap().to_string();
        drop(slot);
        let mut server = start_join_server(
            "lab",
            ts(),
            true,
            "root-test",
            0,
            1,
            std::slice::from_ref(&listed_addr),
        )
        .await
        .unwrap();
        // The listed shard comes up now, and its join is admitted as joined
        // (as if its re-probe had missed).
        let shard = super::super::ShardServer::new("listed", false)
            .with_secret(ts())
            .with_cluster("lab");
        let id = shard.instance_id().to_string();
        let listener = tokio::net::TcpListener::bind(&listed_addr).await.unwrap();
        tokio::spawn(shard.serve_on(listener));
        server.members.lock().unwrap().members.insert(
            format!("id:{id}"),
            JoinedShard {
                name: "listed".into(),
                address: listed_addr.clone(),
                rank: 0,
                backend: String::new(),
                instance_id: id.clone(),
            },
        );
        let _ = server.events.try_recv();
        let cfg = DiscoveryConfig {
            cluster: "lab".into(),
            expected_shards: 1,
            timeout_secs: 2,
            ..Default::default()
        };
        // The real joined shard never comes: the gather times out rather
        // than freezing with the listed shard in a joined slot.
        assert!(
            gather(&server.members, &mut server.events, &cfg, server.port)
                .await
                .is_err()
        );
        let m = server.members.lock().unwrap();
        assert!(m.members.is_empty());
        assert!(m.listed_ids.contains(&id));
        drop(m);
        let _ = server.shutdown.send(());
    }

    /// A member that restarts after the freeze (same address and name, new
    /// instance id) is refused by default; when the caller recovers shards it
    /// re-joins in place, so its root holds it again. A new shard is always
    /// refused.
    #[tokio::test]
    async fn a_member_restarted_after_the_freeze_rejoins_in_place() {
        let mut server = start_join_server("lab", ts(), true, "root-test", 0, 1, &[])
            .await
            .unwrap();
        let mut c = client(server.port).await;
        assert!(
            c.join(with_id("a", 1, "run-1"))
                .await
                .unwrap()
                .into_inner()
                .accepted
        );
        let cfg = DiscoveryConfig {
            cluster: "lab".into(),
            expected_shards: 1,
            timeout_secs: 5,
            ..Default::default()
        };
        gather(&server.members, &mut server.events, &cfg, server.port)
            .await
            .unwrap();
        // By default a restarted member is refused (free to join another
        // root): it lost its layers and nothing here would reload them.
        let refused = c.join(with_id("a", 1, "run-2")).await.unwrap().into_inner();
        assert!(!refused.accepted);
        assert!(refused.message.contains("restarted"), "{}", refused.message);
        // A caller that recovers shards opts in: it re-joins in place.
        server.members.lock().unwrap().readmit_restarted = true;
        let again = c.join(with_id("a", 1, "run-3")).await.unwrap().into_inner();
        assert!(again.accepted, "{}", again.message);
        assert_eq!(again.root_id, "root-test");
        assert_eq!(server.members.lock().unwrap().members.len(), 1);
        let stranger = c.join(with_id("z", 9, "id-z")).await.unwrap().into_inner();
        assert!(!stranger.accepted);
        let _ = server.shutdown.send(());
    }

    /// A shard re-joining from another source address (no advertise_host)
    /// keeps the address it first joined from while that address still
    /// proves to be it; a dead first address is replaced.
    #[tokio::test]
    async fn a_rejoin_from_another_interface_keeps_the_first_address() {
        // A real shard (holding the secret) at 127.0.0.1:<p>.
        let shard = super::super::ShardServer::new("a", false)
            .with_secret(ts())
            .with_cluster("lab");
        let id = shard.instance_id().to_string();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(shard.serve_on(listener));
        let first_addr = format!("127.0.0.1:{port}");

        let server = start_join_server("lab", ts(), true, "root-test", 0, 0, &[])
            .await
            .unwrap();
        let mut first = client(server.port).await;
        let join_as = |id: &str| with_id("a", u32::from(port), id);
        assert!(
            first
                .join(join_as(&id))
                .await
                .unwrap()
                .into_inner()
                .accepted
        );
        let here = format!("127.0.0.1:{}", server.port);
        let from_2 = || async {
            let ch = super::super::transport::endpoint(&here, Duration::from_secs(2))
                .unwrap()
                .local_address(Some("127.0.0.2".parse().unwrap()))
                .connect()
                .await
                .unwrap();
            SigningClient(ClusterServiceClient::new(ch), here.clone())
        };
        // The first address still proves to be this shard: it stays.
        let r = from_2()
            .await
            .join(join_as(&id))
            .await
            .unwrap()
            .into_inner();
        assert!(r.accepted);
        assert_eq!(r.assigned_address, first_addr, "the first address stays");
        assert_eq!(server.members.lock().unwrap().members.len(), 1);

        // A shard whose first address no longer answers as it (it moved):
        // the new address is taken.
        let mut c = client(server.port).await;
        assert!(
            c.join(with_id("b", 1, "id-b"))
                .await
                .unwrap()
                .into_inner()
                .accepted
        );
        let r = from_2()
            .await
            .join(with_id("b", 1, "id-b"))
            .await
            .unwrap()
            .into_inner();
        assert!(r.accepted);
        assert_eq!(
            r.assigned_address, "127.0.0.2:1",
            "a dead first address is replaced"
        );
        let _ = server.shutdown.send(());
    }

    /// The same shard joining twice (over mDNS and by IP, or from two
    /// interfaces) is one member, not two pipeline stages; the cap admits no
    /// more than `expected_shards`; and an unchanged re-join does not reset
    /// the settle timer.
    #[tokio::test]
    async fn one_shard_joining_twice_is_one_member_and_the_cap_holds() {
        let mut server = start_join_server("lab", ts(), true, "root-test", 0, 2, &[])
            .await
            .unwrap();
        let mut c = client(server.port).await;
        assert!(
            c.join(with_id("a", 1, "id-a"))
                .await
                .unwrap()
                .into_inner()
                .accepted
        );
        // Same shard, another dial address: replaces, does not add.
        assert!(
            c.join(with_id("a", 2, "id-a"))
                .await
                .unwrap()
                .into_inner()
                .accepted
        );
        assert_eq!(server.members.lock().unwrap().members.len(), 1);
        assert!(
            c.join(with_id("b", 3, "id-b"))
                .await
                .unwrap()
                .into_inner()
                .accepted
        );
        // At the cap before the gatherer froze anything: refused.
        let third = c.join(with_id("c", 4, "id-c")).await.unwrap().into_inner();
        assert!(!third.accepted, "{}", third.message);
        // A known member re-joining at the cap is still fine.
        assert!(
            c.join(with_id("b", 3, "id-b"))
                .await
                .unwrap()
                .into_inner()
                .accepted
        );

        // Events: a(1), a moved(2), b(3); the identical b re-join adds none.
        let mut n = 0;
        while server.events.try_recv().is_ok() {
            n += 1;
        }
        assert_eq!(n, 3);
        let _ = server.shutdown.send(());
    }

    #[test]
    fn instance_labels_fit_a_dns_label() {
        let long_host = "h".repeat(40);
        let cluster = "c".repeat(32);
        let label = instance_label(&cluster, "gateway", &long_host, 4_000_000);
        assert!(label.len() <= 63, "{} bytes: {label}", label.len());
        assert!(label.starts_with(&format!("{cluster}-gateway@")));
        assert!(label.ends_with("-4000000"));
        assert_eq!(instance_label("lab", "root", "box", 7), "lab-root@box-7");
    }

    #[tokio::test]
    async fn a_stopped_join_service_fails_the_gather() {
        let mut server = start_join_server("lab", ts(), true, "root-test", 0, 0, &[])
            .await
            .unwrap();
        let cfg = DiscoveryConfig {
            cluster: "lab".into(),
            timeout_secs: 30,
            ..Default::default()
        };
        // Drop every sender: the handler's clone lives in the server task.
        let _ = server.shutdown.send(());
        server.server.abort();
        let _ = (&mut server.server).await;
        let err = gather(&server.members, &mut server.events, &cfg, server.port)
            .await
            .expect_err("a stopped service must not yield a partial cluster");
        assert!(err.to_string().contains("stopped"), "{err}");
    }

    #[test]
    fn advertise_hosts_are_bare_and_canonical() {
        validate_advertise_host("10.0.0.2").unwrap();
        validate_advertise_host("[fd00::1]").unwrap();
        validate_advertise_host("gpu-a.lan").unwrap();
        assert!(validate_advertise_host("box:6000").is_err());
        assert!(validate_advertise_host("").is_err());
        assert!(validate_advertise_host("a b").is_err());
        // The unspecified address names no host to dial back; loopback
        // stays (a single-host cluster).
        assert!(validate_advertise_host("0.0.0.0").is_err());
        assert!(validate_advertise_host("[::]").is_err());
        validate_advertise_host("127.0.0.1").unwrap();
        // A stray bracket is a typo, refused rather than trimmed.
        for bad in [
            "node1]",
            "[node1",
            "]10.0.0.1[",
            "[10.0.0.1]",
            "[gpu-a.lan]",
        ] {
            assert!(validate_advertise_host(bad).is_err(), "{bad}");
        }
        assert_eq!(
            dial_back_address(None, "::ffff:10.0.0.5", 50051).unwrap(),
            "10.0.0.5:50051"
        );
        assert!(dial_back_address(None, "box:6000", 50051).is_err());
        // A link-local source cannot be dialed back; a routable one can.
        let peer = |a: &str| Some(a.parse::<SocketAddr>().unwrap());
        assert!(dial_back_address(peer("[fe80::1%2]:40000"), "", 50051).is_err());
        assert!(dial_back_address(None, "fe80::1", 50051).is_err());
        assert!(dial_back_address(None, "[fe80::1]", 50051).is_err());
        assert_eq!(
            dial_back_address(peer("[2001:db8::1]:40000"), "", 50051).unwrap(),
            "[2001:db8::1]:50051"
        );
    }

    /// A shard that joins by IP only (no mDNS task) re-joins on its
    /// interval -- not in a loop. A closed mDNS watch once woke it at once.
    #[tokio::test]
    async fn a_by_ip_joiner_does_not_spin() {
        let server = start_join_server("lab", ts(), true, "root-test", 0, 0, &[])
            .await
            .unwrap();
        let me = ShardIdentity {
            instance_id: None,
            secret: ts(),
            cluster: "lab".into(),
            name: "a".into(),
            grpc_port: 50051,
            rank: 0,
            advertise_host: None,
            backend: "cpu".into(),
        };
        let joiner = spawn_shard_joiner(
            me,
            JoinPlan {
                mdns: false,
                root: Some(format!("127.0.0.1:{}", server.port)),
                mdns_wait: Duration::ZERO,
                root_watch: None,
            },
        )
        .unwrap();
        tokio::time::sleep(Duration::from_millis(1500)).await;
        drop(joiner);
        let calls = server.members.lock().unwrap().calls;
        assert!((1..=2).contains(&calls), "{calls} joins in 1.5 s");
        let _ = server.shutdown.send(());
    }

    fn shard(id: &str) -> ShardIdentity {
        ShardIdentity {
            instance_id: Some(id.into()),
            secret: ts(),
            cluster: "lab".into(),
            name: "a".into(),
            grpc_port: 50051,
            rank: 0,
            advertise_host: None,
            backend: "cpu".into(),
        }
    }

    /// One root at a time, whichever path joined: the by-IP root is not
    /// joined while another live root holds the shard, and is joined once
    /// the holder is gone -- even without any goodbye.
    #[tokio::test]
    async fn the_by_ip_joiner_waits_for_a_live_holder_and_not_for_a_dead_one() {
        let a = start_join_server("lab", ts(), true, "root-a", 0, 0, &[])
            .await
            .unwrap();
        let b = start_join_server("lab", ts(), true, "root-b", 0, 0, &[])
            .await
            .unwrap();
        let b_calls = || b.members.lock().unwrap().calls;
        let a_addr = format!("127.0.0.1:{}", a.port);
        let b_addr = format!("127.0.0.1:{}", b.port);

        // Held by live root A: B is not joined.
        let holder = Holder::new(Some(Held {
            key: "root-a".into(),
            addr: a_addr.clone(),
        }));
        let task = tokio::spawn(ip_join_loop(
            shard("id-a"),
            "id-a".into(),
            b_addr.clone(),
            Duration::ZERO,
            holder.clone(),
        ));
        tokio::time::sleep(Duration::from_millis(500)).await;
        assert_eq!(b_calls(), 0, "A is alive and holds the shard");
        task.abort();

        // A dies (no goodbye): B is joined and becomes the holder.
        let _ = a.shutdown.send(());
        a.server.abort();
        tokio::time::sleep(Duration::from_millis(100)).await;
        let task = tokio::spawn(ip_join_loop(
            shard("id-a"),
            "id-a".into(),
            b_addr.clone(),
            Duration::ZERO,
            holder.clone(),
        ));
        // A silent holder is let go once it has been silent for the grace
        // (the by-IP loop asks again each round).
        let deadline = tokio::time::Instant::now() + HOLDER_SILENCE_GRACE + Duration::from_secs(25);
        while b_calls() == 0 && tokio::time::Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        assert_eq!(b_calls(), 1, "joined once the holder was gone");
        assert_eq!(
            holder.lock().await.as_ref().map(|h| h.key.clone()),
            Some("root-b".to_string())
        );
        task.abort();
        let _ = b.shutdown.send(());
    }

    /// A root that restarted at the same address (new id, no goodbye) is no
    /// longer the holder: its address answers as a different root.
    #[tokio::test]
    async fn a_holder_restarted_at_its_address_is_gone() {
        let b = start_join_server("lab", ts(), true, "new-run", 0, 0, &[])
            .await
            .unwrap();
        let addr = format!("127.0.0.1:{}", b.port);
        let holder = Holder::new(Some(Held {
            key: "old-run".into(),
            addr: addr.clone(),
        }));
        let mut held = holder.lock().await;
        assert!(may_join(&mut held, "new-run", &shard("id-a"), "id-a").await);
        assert!(held.is_none(), "the stale holder is cleared");
        drop(held);
        // And a live holder that answers as itself blocks another root.
        let holder = Holder::new(Some(Held {
            key: "new-run".into(),
            addr,
        }));
        let mut held = holder.lock().await;
        assert!(!may_join(&mut held, "someone-else", &shard("id-a"), "id-a").await);
        assert!(held.is_some());
        let _ = b.shutdown.send(());
    }

    /// The two join paths decide under one lock: started together with no
    /// holder, an mDNS-found root and a by-IP root are not BOTH joined.
    #[tokio::test]
    async fn the_two_join_paths_never_join_two_roots() {
        let a = start_join_server("lab", ts(), true, "root-a", 0, 0, &[])
            .await
            .unwrap();
        let b = start_join_server("lab", ts(), true, "root-b", 0, 0, &[])
            .await
            .unwrap();
        let holder = Holder::default();
        let ip = tokio::spawn(ip_join_loop(
            shard("id-x"),
            "id-x".into(),
            format!("127.0.0.1:{}", b.port),
            Duration::ZERO,
            holder.clone(),
        ));
        let mdns_joined = try_root(
            &shard("id-x"),
            "id-x",
            &holder,
            "root-a",
            &[format!("127.0.0.1:{}", a.port)],
            &AtomicU8::new(STAGE_PROBING),
        )
        .await;
        tokio::time::sleep(Duration::from_millis(500)).await;
        ip.abort();
        let a_calls = a.members.lock().unwrap().calls;
        let b_calls = b.members.lock().unwrap().calls;
        assert_eq!(
            a_calls + b_calls,
            1,
            "exactly one root joined (mDNS path: {mdns_joined:?})"
        );
        let key = holder.lock().await.as_ref().map(|h| h.key.clone());
        let expected = if a_calls == 1 { "root-a" } else { "root-b" };
        assert_eq!(key.as_deref(), Some(expected));
        let _ = a.shutdown.send(());
        let _ = b.shutdown.send(());
    }

    /// A synthetic mDNS record for a root of cluster "lab".
    fn root_record(fullname: &str, id: &str, port: u16) -> ServiceEvent {
        let props: HashMap<String, String> = [
            ("cluster".to_string(), "lab".to_string()),
            ("role".to_string(), "root".to_string()),
            ("proto".to_string(), PROTOCOL_VERSION.to_string()),
            ("id".to_string(), id.to_string()),
        ]
        .into_iter()
        .collect();
        let info =
            ServiceInfo::new(SERVICE_TYPE, fullname, "h.local.", "127.0.0.1", port, props).unwrap();
        ServiceEvent::ServiceResolved(Box::new(info.as_resolved_service()))
    }

    /// A holder refusing EVERY request with its own proven word -- probes
    /// included, as a root whose clock is off does -- still holds the shard:
    /// it is not "gone", and the shard must not join a second root.
    #[tokio::test]
    async fn a_holder_refusing_probes_still_holds_the_shard() {
        struct Grumpy;
        #[tonic::async_trait]
        impl ClusterService for Grumpy {
            async fn join(
                &self,
                request: Request<JoinRequest>,
            ) -> Result<Response<JoinResponse>, Status> {
                let req = request.into_inner();
                Ok(Response::new(prove(
                    &ts(),
                    &req.cluster,
                    &req.nonce,
                    "root-g",
                    JoinResponse {
                        accepted: false,
                        message: "signed too far from this root's clock".into(),
                        ..JoinResponse::default()
                    },
                )))
            }
        }
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        tokio::spawn(
            super::super::transport::server()
                .add_service(ClusterServiceServer::new(Grumpy))
                .serve_with_incoming(super::super::transport::incoming(listener)),
        );
        let held = || Held {
            key: "root-g".into(),
            addr: addr.clone(),
        };
        let slot = Holder::new(Some(held()));
        let mut guard = slot.lock().await;
        assert!(!may_join(&mut guard, "root-other", &shard("id-g"), "id-g").await);
        assert_eq!(*guard, Some(held()));
        drop(guard);
        let holder = Holder::new(Some(held()));
        check_holder(&holder, &shard("id-g"), "id-g").await;
        assert_eq!(*holder.lock().await, Some(held()));
    }

    /// A holding root that now REFUSES the shard (formed without it) frees
    /// it -- through either path -- while another root's refusal does not
    /// touch the holder.
    #[tokio::test]
    async fn a_refusal_from_the_holding_root_frees_the_shard() {
        // Root A: capacity 1, already filled by another shard.
        let a = start_join_server("lab", ts(), true, "root-a", 0, 1, &[])
            .await
            .unwrap();
        let mut c = client(a.port).await;
        assert!(
            c.join(with_id("other", 7, "id-other"))
                .await
                .unwrap()
                .into_inner()
                .accepted
        );
        let a_addr = format!("127.0.0.1:{}", a.port);
        let held = || Held {
            key: "root-a".into(),
            addr: a_addr.clone(),
        };

        // mDNS path: the periodic re-join finds the refusal.
        let holder = Holder::new(Some(held()));
        check_holder(&holder, &shard("id-z"), "id-z").await;
        assert!(holder.lock().await.is_none());

        // By-IP path: one round against the refusing holder.
        let holder = Holder::new(Some(held()));
        let task = tokio::spawn(ip_join_loop(
            shard("id-z"),
            "id-z".into(),
            a_addr.clone(),
            Duration::ZERO,
            holder.clone(),
        ));
        tokio::time::sleep(Duration::from_millis(800)).await;
        task.abort();
        assert!(holder.lock().await.is_none());

        // Another root refusing leaves a live holder alone.
        let b = start_join_server("lab", ts(), true, "root-b", 0, 1, &[])
            .await
            .unwrap();
        let mut cb = client(b.port).await;
        assert!(
            cb.join(with_id("other", 8, "id-o2"))
                .await
                .unwrap()
                .into_inner()
                .accepted
        );
        let fresh = start_join_server("lab", ts(), true, "root-c", 0, 0, &[])
            .await
            .unwrap();
        let holder = Holder::new(Some(Held {
            key: "root-c".into(),
            addr: format!("127.0.0.1:{}", fresh.port),
        }));
        let task = tokio::spawn(ip_join_loop(
            shard("id-z"),
            "id-z".into(),
            format!("127.0.0.1:{}", b.port),
            Duration::ZERO,
            holder.clone(),
        ));
        tokio::time::sleep(Duration::from_millis(800)).await;
        task.abort();
        assert_eq!(
            holder
                .lock()
                .await
                .as_ref()
                .map(|h| h.key.clone())
                .as_deref(),
            Some("root-c")
        );
        let _ = a.shutdown.send(());
        let _ = b.shutdown.send(());
        let _ = fresh.shutdown.send(());
    }

    /// The mDNS loop's bookkeeping, with synthetic events: the first root
    /// found is joined; a goodbye for it does NOT release the shard while
    /// it lives; a second live root is held off; once the first is really
    /// gone, the second is joined.
    #[tokio::test]
    async fn the_mdns_loop_holds_one_live_root_and_moves_on_when_it_dies() {
        let a = start_join_server("lab", ts(), true, "root-a", 0, 0, &[])
            .await
            .unwrap();
        let b = start_join_server("lab", ts(), true, "root-b", 0, 0, &[])
            .await
            .unwrap();
        let (tx, rx) = futures::channel::mpsc::unbounded();
        let holder = Holder::default();
        let task = tokio::spawn(mdns_join_loop(
            shard("id-m"),
            "id-m".into(),
            rx.boxed(),
            None,
            Box::new(|| None),
            holder.clone(),
        ));
        let key = || async { holder.lock().await.as_ref().map(|h| h.key.clone()) };
        let pause = || tokio::time::sleep(Duration::from_millis(300));

        tx.unbounded_send(root_record("ra", "root-a", a.port))
            .unwrap();
        pause().await;
        assert_eq!(key().await.as_deref(), Some("root-a"));
        // A goodbye (or an expired record) for a root that is still alive.
        let fullname = format!("ra.{SERVICE_TYPE}");
        tx.unbounded_send(ServiceEvent::ServiceRemoved(SERVICE_TYPE.into(), fullname))
            .unwrap();
        tx.unbounded_send(root_record("rb", "root-b", b.port))
            .unwrap();
        pause().await;
        assert_eq!(
            key().await.as_deref(),
            Some("root-a"),
            "A is alive: B held off"
        );
        assert_eq!(b.members.lock().unwrap().calls, 0);

        // A dies without a word; B is joined on the next retry.
        let _ = a.shutdown.send(());
        a.server.abort();
        // The next retry (or, on a slow runner, the holder check) joins B.
        let deadline = tokio::time::Instant::now() + Duration::from_secs(25);
        while key().await.as_deref() != Some("root-b") && tokio::time::Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        assert_eq!(key().await.as_deref(), Some("root-b"));
        assert_eq!(b.members.lock().unwrap().calls, 1);
        task.abort();
        let _ = b.shutdown.send(());
    }

    /// Records are kept by (name, id): a forged record naming a held-off
    /// root's id, its goodbye, and a re-announcement of that root's name
    /// with a bogus id all leave the real record alone; when the holder
    /// dies, the real root is joined.
    #[tokio::test]
    async fn forged_records_cannot_drop_a_real_roots_retry() {
        let a = start_join_server("lab", ts(), true, "root-a", 0, 0, &[])
            .await
            .unwrap();
        let b = start_join_server("lab", ts(), true, "root-b", 0, 0, &[])
            .await
            .unwrap();
        let (tx, rx) = futures::channel::mpsc::unbounded();
        let holder = Holder::default();
        let task = tokio::spawn(mdns_join_loop(
            shard("id-f"),
            "id-f".into(),
            rx.boxed(),
            None,
            Box::new(|| None),
            holder.clone(),
        ));
        let key = || async { holder.lock().await.as_ref().map(|h| h.key.clone()) };
        let pause = || tokio::time::sleep(Duration::from_millis(300));
        tx.unbounded_send(root_record("ra", "root-a", a.port))
            .unwrap();
        pause().await;
        tx.unbounded_send(root_record("rb", "root-b", b.port))
            .unwrap();
        pause().await;
        assert_eq!(key().await.as_deref(), Some("root-a"));
        // The attacks: a record claiming B's id (then its goodbye), and B's
        // own name re-announced with a bogus id at a dead port.
        let dead = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let dead_port = dead.local_addr().unwrap().port();
        drop(dead);
        tx.unbounded_send(root_record("evil", "root-b", dead_port))
            .unwrap();
        tx.unbounded_send(ServiceEvent::ServiceRemoved(
            SERVICE_TYPE.into(),
            format!("evil.{SERVICE_TYPE}"),
        ))
        .unwrap();
        tx.unbounded_send(root_record("rb", "bogus", dead_port))
            .unwrap();
        pause().await;
        let _ = a.shutdown.send(());
        a.server.abort();
        // The next retry (or, on a slow runner, the holder check) joins B.
        let deadline = tokio::time::Instant::now() + Duration::from_secs(25);
        while key().await.as_deref() != Some("root-b") && tokio::time::Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        assert_eq!(key().await.as_deref(), Some("root-b"));
        task.abort();
        let _ = b.shutdown.send(());
    }

    /// Records are probed in their own tasks: a flood of records pointing
    /// at a black hole does not delay joining a real root.
    #[tokio::test]
    async fn a_flood_of_forged_records_does_not_delay_a_real_root() {
        let b = start_join_server("lab", ts(), true, "root-b", 0, 0, &[])
            .await
            .unwrap();
        // Accepts TCP connections but never answers.
        let hole = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let hole_port = hole.local_addr().unwrap().port();
        let (tx, rx) = futures::channel::mpsc::unbounded();
        let holder = Holder::default();
        let task = tokio::spawn(mdns_join_loop(
            shard("id-g"),
            "id-g".into(),
            rx.boxed(),
            None,
            Box::new(|| None),
            holder.clone(),
        ));
        for i in 0..(MAX_ROOT_RECORDS + 10) {
            tx.unbounded_send(root_record(
                &format!("f{i}"),
                &format!("fake-{i}"),
                hole_port,
            ))
            .unwrap();
        }
        tx.unbounded_send(root_record("rb", "root-b", b.port))
            .unwrap();
        tokio::time::sleep(Duration::from_millis(1500)).await;
        assert_eq!(
            holder
                .lock()
                .await
                .as_ref()
                .map(|h| h.key.clone())
                .as_deref(),
            Some("root-b")
        );
        task.abort();
        drop(hole);
        let _ = b.shutdown.send(());
    }

    /// The record table is bounded: a newcomer evicts an unproven record,
    /// and is dropped only when every record proved its root.
    #[test]
    fn the_root_record_table_is_bounded() {
        let mut roots = MdnsRoots::default();
        for i in 0..MAX_ROOT_RECORDS {
            assert!(roots.remember(&(format!("n{i}"), format!("i{i}")), vec!["a:1".into()]));
        }
        assert!(roots.remember(&("new".into(), "new".into()), vec![]));
        assert_eq!(roots.records.len(), MAX_ROOT_RECORDS);
        for rec in roots.records.values_mut() {
            rec.proven = true;
        }
        assert!(!roots.remember(&("later".into(), "later".into()), vec![]));
        assert_eq!(roots.records.len(), MAX_ROOT_RECORDS);
        // A known record is refreshed, addresses capped, its proven one first.
        let key = ("new".to_string(), "new".to_string());
        roots.records.get_mut(&key).unwrap().addrs = vec!["good:1".into()];
        let many: Vec<String> = (0..40).map(|i| format!("x:{i}")).collect();
        assert!(roots.remember(&key, many));
        let rec = &roots.records[&key];
        assert_eq!(rec.addrs.len(), MAX_ROOT_ADDRS);
        assert_eq!(rec.addrs[0], "good:1");
    }

    /// An unproven record keeps the addresses it had ahead of a later
    /// resolve's (anyone can send one); after a round with no answer, the
    /// latest resolve's addresses are tried first.
    #[test]
    fn a_later_resolve_cannot_push_out_a_records_addresses() {
        let mut roots = MdnsRoots::default();
        let key = ("r".to_string(), "root-r".to_string());
        assert!(roots.remember(&key, vec!["real:1".into(), "real:2".into()]));
        let junk: Vec<String> = (0..40).map(|i| format!("junk:{i}")).collect();
        assert!(roots.remember(&key, junk));
        let rec = &roots.records[&key];
        assert_eq!(rec.addrs.len(), MAX_ROOT_ADDRS);
        assert_eq!(&rec.addrs[..2], ["real:1", "real:2"]);
        // A resolve naming a new real address, after the junk: tried right
        // after the first resolve's.
        assert!(roots.remember(&key, vec!["real:3".into()]));
        roots.settle(&key, TryOutcome::Unreachable, "lab");
        let rec = &roots.records[&key];
        assert_eq!(&rec.addrs[..3], ["real:1", "real:2", "real:3"]);
        assert!(rec.failed);
        // A forged resolve full of junk, then a silent round: the first
        // resolve's addresses are still there.
        let junk: Vec<String> = (0..40).map(|i| format!("more:{i}")).collect();
        assert!(roots.remember(&key, junk));
        roots.settle(&key, TryOutcome::Unreachable, "lab");
        let rec = &roots.records[&key];
        assert_eq!(&rec.addrs[..2], ["real:1", "real:2"]);
        assert_eq!(rec.addrs.len(), MAX_ROOT_ADDRS);
    }

    /// Eviction prefers records already tried without an answer, so a
    /// record whose first probe still runs survives a continuing flood.
    #[test]
    fn eviction_spares_a_record_still_on_its_first_probe() {
        let mut roots = MdnsRoots::default();
        for i in 0..(MAX_ROOT_RECORDS - 1) {
            let k = (format!("f{i}"), format!("fake-{i}"));
            assert!(roots.remember(&k, vec!["hole:1".into()]));
            roots.settle(&k, TryOutcome::Unreachable, "lab");
        }
        let real = ("rb".to_string(), "root-b".to_string());
        assert!(roots.remember(&real, vec!["real:1".into()]));
        for i in 0..200 {
            let k = (format!("g{i}"), format!("fake-g{i}"));
            assert!(roots.remember(&k, vec!["hole:1".into()]));
            roots.settle(&k, TryOutcome::Unreachable, "lab");
        }
        assert!(roots.records.contains_key(&real));
        assert_eq!(roots.records.len(), MAX_ROOT_RECORDS);
    }

    /// Forged copies of a real root's id under new names cannot fill the
    /// table for good, nor can records of a root that went silent.
    #[test]
    fn proven_copies_and_stale_records_can_be_evicted() {
        let mut roots = MdnsRoots::default();
        for i in 0..MAX_ROOT_RECORDS {
            let k = (format!("evil{i}"), "a1".to_string());
            assert!(roots.remember(&k, vec!["x:1".into()]));
            roots.settle(&k, TryOutcome::Joined("x:1".into()), "lab");
        }
        // Only PROTECTED_PER_ID of them are kept from eviction.
        assert!(roots.remember(&("rb".into(), "root-b".into()), vec!["b:1".into()]));
        assert_eq!(roots.records.len(), MAX_ROOT_RECORDS);

        // Distinct proven ids, all fresh: full; once silent, evictable.
        let mut roots = MdnsRoots::default();
        for i in 0..MAX_ROOT_RECORDS {
            let k = (format!("r{i}"), format!("id{i}"));
            assert!(roots.remember(&k, vec!["x:1".into()]));
            roots.settle(&k, TryOutcome::HeldOff("x:1".into()), "lab");
        }
        assert!(!roots.remember(&("new".into(), "new".into()), vec![]));
        let k0 = ("r0".to_string(), "id0".to_string());
        for _ in 0..STALE_ROUNDS {
            roots.settle(&k0, TryOutcome::Unreachable, "lab");
        }
        assert!(roots.remember(&("new".into(), "new".into()), vec![]));
        assert!(!roots.records.contains_key(&k0));
    }

    /// Unproven reply text is quoted, escaped and cut short for logs.
    #[test]
    fn unproven_text_is_quoted_and_cut_short() {
        let long = format!("evil\nline{}", "x".repeat(1000));
        let shown = untrusted(&long);
        assert!(shown.starts_with("unproven: \"evil\\nline"));
        assert!(shown.ends_with("..."));
        assert!(shown.len() < 260);
        assert!(!shown.contains('\n'));
    }

    /// A proven record of a root that went silent is retired, and stops
    /// counting as a root still waiting to be joined.
    #[test]
    fn a_long_silent_proven_record_is_retired() {
        let mut roots = MdnsRoots::default();
        let key = ("r".to_string(), "root-r".to_string());
        assert!(roots.remember(&key, vec!["a:1".into()]));
        roots.settle(&key, TryOutcome::HeldOff("a:1".into()), "lab");
        for _ in 0..(RETIRE_ROUNDS - 1) {
            roots.settle(&key, TryOutcome::Unreachable, "lab");
        }
        assert!(roots.records.contains_key(&key));
        roots.settle(&key, TryOutcome::Unreachable, "lab");
        assert!(!roots.records.contains_key(&key));
    }

    /// Hold-offs are warned once per root id, not once per record name.
    #[test]
    fn hold_offs_are_warned_once_per_root_id() {
        let mut roots = MdnsRoots::default();
        for i in 0..10 {
            let k = (format!("copy{i}"), "root-b".to_string());
            assert!(roots.remember(&k, vec!["b:1".into()]));
            roots.settle(&k, TryOutcome::HeldOff("b:1".into()), "lab");
        }
        assert_eq!(roots.held_off_warned.len(), 1);
    }

    /// A proven record's address stays first after a silent round, whatever
    /// a later resolve listed.
    #[test]
    fn a_proven_address_survives_a_silent_round() {
        let mut roots = MdnsRoots::default();
        let key = ("r".to_string(), "root-r".to_string());
        assert!(roots.remember(&key, vec!["good:1".into()]));
        roots.settle(&key, TryOutcome::HeldOff("good:1".into()), "lab");
        let junk: Vec<String> = (0..40).map(|i| format!("junk:{i}")).collect();
        assert!(roots.remember(&key, junk));
        roots.settle(&key, TryOutcome::Unreachable, "lab");
        assert_eq!(roots.records[&key].addrs[0], "good:1");
    }

    /// Closed records are evicted oldest non-refusal first, so a flood of
    /// misnamed records does not reopen a real root's refusal.
    #[test]
    fn refusals_outlive_a_flood_of_closed_records() {
        let mut roots = MdnsRoots::default();
        let refused = ("ra".to_string(), "root-a".to_string());
        roots.close(&refused, Closed::Refused);
        for i in 0..(MAX_DONE_RECORDS * 2) {
            roots.close(&(format!("m{i}"), format!("x{i}")), Closed::Other);
        }
        assert_eq!(roots.done.len(), MAX_DONE_RECORDS);
        assert_eq!(roots.done_order.len(), MAX_DONE_RECORDS);
        assert!(roots.done.contains_key(&refused));
        roots.reopen(&refused);
        assert!(!roots.done.contains_key(&refused));
        assert_eq!(roots.done_order.len(), MAX_DONE_RECORDS - 1);
    }

    /// A forged resolve with a bad `proto` closes nothing: the real record
    /// is still joined.
    #[tokio::test]
    async fn a_forged_protocol_mismatch_closes_nothing() {
        let b = start_join_server("lab", ts(), true, "root-b", 0, 0, &[])
            .await
            .unwrap();
        let (tx, rx) = futures::channel::mpsc::unbounded();
        let holder = Holder::default();
        let task = tokio::spawn(mdns_join_loop(
            shard("id-p"),
            "id-p".into(),
            rx.boxed(),
            None,
            Box::new(|| None),
            holder.clone(),
        ));
        let props: HashMap<String, String> = [
            ("cluster".to_string(), "lab".to_string()),
            ("role".to_string(), "root".to_string()),
            ("proto".to_string(), "999".to_string()),
            ("id".to_string(), "root-b".to_string()),
        ]
        .into_iter()
        .collect();
        let info =
            ServiceInfo::new(SERVICE_TYPE, "rb", "h.local.", "127.0.0.1", b.port, props).unwrap();
        tx.unbounded_send(ServiceEvent::ServiceResolved(Box::new(
            info.as_resolved_service(),
        )))
        .unwrap();
        tx.unbounded_send(root_record("rb", "root-b", b.port))
            .unwrap();
        tokio::time::sleep(Duration::from_millis(500)).await;
        assert_eq!(
            holder
                .lock()
                .await
                .as_ref()
                .map(|h| h.key.clone())
                .as_deref(),
            Some("root-b")
        );
        task.abort();
        let _ = b.shutdown.send(());
    }

    /// An address shared with another root does not close a record whose
    /// own root answers at another of its addresses.
    #[tokio::test]
    async fn a_shared_address_does_not_close_a_record() {
        let x = start_join_server("lab", ts(), true, "root-x", 0, 0, &[])
            .await
            .unwrap();
        let r = start_join_server("lab", ts(), true, "root-r", 0, 0, &[])
            .await
            .unwrap();
        let addrs = [
            format!("127.0.0.1:{}", x.port),
            format!("127.0.0.1:{}", r.port),
        ];
        for _ in 0..5 {
            match probe_any(&addrs, "root-r", &shard("id-q"), "id-q").await {
                Probe::Root(addr, JoinOutcome::Accepted) => assert_eq!(addr, addrs[1]),
                other => panic!("{other:?}"),
            }
        }
        assert!(matches!(
            probe_any(&addrs[..1], "root-r", &shard("id-q"), "id-q").await,
            Probe::Other(id) if id == "root-x"
        ));
        let _ = x.shutdown.send(());
        let _ = r.shutdown.send(());
    }

    /// Whatever the join paths record as the holder is what the shard's own
    /// service sees: only that root may drive the shard.
    #[tokio::test]
    async fn the_holder_is_published_to_the_shards_service() {
        let root = RootWatch::default();
        let holder = Holder::publishing_to(root.clone());
        assert_eq!(root.held(), None);
        *holder.lock().await = Some(Held {
            key: "root-a".into(),
            addr: "127.0.0.1:1".into(),
        });
        assert_eq!(root.held().as_deref(), Some("root-a"));
        *holder.lock().await = None;
        assert_eq!(root.held(), None);
    }

    /// A holder that stops answering is let go by the periodic check, so a
    /// dead root cannot keep the shard from every other root.
    #[tokio::test]
    async fn a_silent_holder_is_let_go() {
        let dead = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = dead.local_addr().unwrap().to_string();
        drop(dead);
        let holder = Holder::new(Some(Held {
            key: "root-d".into(),
            addr,
        }));
        // One silent check is a blip: the shard stays with its root...
        check_holder(&holder, &shard("id-d"), "id-d").await;
        assert!(holder.lock().await.is_some(), "a blip does not release");
        // ...silent for the whole grace, it is let go.
        tokio::time::sleep(HOLDER_SILENCE_GRACE).await;
        check_holder(&holder, &shard("id-d"), "id-d").await;
        assert!(holder.lock().await.is_none());

        // A live holder stays.
        let a = start_join_server("lab", ts(), true, "root-a", 0, 0, &[])
            .await
            .unwrap();
        let holder = Holder::new(Some(Held {
            key: "root-a".into(),
            addr: format!("127.0.0.1:{}", a.port),
        }));
        check_holder(&holder, &shard("id-d"), "id-d").await;
        assert_eq!(
            holder
                .lock()
                .await
                .as_ref()
                .map(|h| h.key.clone())
                .as_deref(),
            Some("root-a")
        );
        let _ = a.shutdown.send(());
    }

    /// The mDNS path, without multicast: a found root is joined and becomes
    /// the holder under the key its probe reports.
    #[tokio::test]
    async fn try_root_joins_and_records_the_holder() {
        let a = start_join_server("lab", ts(), true, "root-a", 0, 0, &[])
            .await
            .unwrap();
        let holder = Holder::default();
        let addr = format!("127.0.0.1:{}", a.port);
        let proved = AtomicU8::new(STAGE_PROBING);
        assert_eq!(
            try_root(
                &shard("id-y"),
                "id-y",
                &holder,
                "root-a",
                std::slice::from_ref(&addr),
                &proved
            )
            .await,
            TryOutcome::Joined(addr)
        );
        assert_eq!(
            proved.load(std::sync::atomic::Ordering::Acquire),
            STAGE_COMMITTED
        );
        assert_eq!(
            holder
                .lock()
                .await
                .as_ref()
                .map(|h| h.key.clone())
                .as_deref(),
            Some("root-a")
        );
        let _ = a.shutdown.send(());
    }

    /// A listed shard joining from an address the root does not know it by
    /// is still recognised -- by its instance id -- and takes no slot.
    #[tokio::test]
    async fn a_listed_shard_joining_from_another_address_takes_no_slot() {
        let shard = super::super::ShardServer::new("listed", false)
            .with_secret(ts())
            .with_cluster("lab");
        let id = shard.instance_id().to_string();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let listed_addr = listener.local_addr().unwrap().to_string();
        tokio::spawn(shard.serve_on(listener));
        let mut server = start_join_server("lab", ts(), true, "root-test", 0, 1, &[listed_addr])
            .await
            .unwrap();
        let mut c = client(server.port).await;
        // Same process, announced at another port (as if from another NIC).
        let r = c
            .join(with_id("listed", 7999, &id))
            .await
            .unwrap()
            .into_inner();
        assert!(r.accepted, "{}", r.message);
        assert!(server.members.lock().unwrap().members.is_empty());
        // The one expected slot is still free for a real extra shard.
        assert!(
            c.join(with_id("extra", 7001, "id-x"))
                .await
                .unwrap()
                .into_inner()
                .accepted
        );
        let cfg = DiscoveryConfig {
            cluster: "lab".into(),
            expected_shards: 1,
            timeout_secs: 5,
            ..Default::default()
        };
        let specs = gather(&server.members, &mut server.events, &cfg, server.port)
            .await
            .unwrap();
        assert_eq!(specs.len(), 1);
        assert_eq!(specs[0].name, "extra");
        let _ = server.shutdown.send(());
    }

    /// A listed shard that was not up when the root started is probed again
    /// when an unknown id joins, recognised, and takes no slot.
    #[tokio::test]
    async fn a_listed_shard_that_starts_late_is_recognised_by_re_probe() {
        let reserved = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = reserved.local_addr().unwrap();
        drop(reserved);
        let listed = vec![addr.to_string()];
        let server = start_join_server("lab", ts(), true, "root-test", 0, 0, &listed)
            .await
            .unwrap();
        assert_eq!(server.members.lock().unwrap().listed_unprobed.len(), 1);

        let shard = super::super::ShardServer::new("late", false)
            .with_secret(ts())
            .with_cluster("lab");
        let id = shard.instance_id().to_string();
        let listener = tokio::net::TcpListener::bind(addr).await.unwrap();
        tokio::spawn(shard.serve_on(listener));

        let mut c = client(server.port).await;
        let r = c
            .join(with_id("late", 7998, &id))
            .await
            .unwrap()
            .into_inner();
        assert!(r.accepted, "{}", r.message);
        let m = server.members.lock().unwrap();
        assert!(m.members.is_empty(), "a listed shard takes no joined slot");
        assert!(m.listed_unprobed.is_empty(), "the re-probe recorded its id");
        assert!(m.listed_ids.contains(&id));
        drop(m);
        let _ = server.shutdown.send(());
    }

    /// One unreachable listed shard must not void the re-probe of another.
    #[tokio::test]
    async fn an_unreachable_listed_shard_does_not_hide_a_late_one() {
        let reserved = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = reserved.local_addr().unwrap();
        drop(reserved);
        // A non-routable address: the probe of it only ends at its timeout.
        let listed = vec!["10.255.255.1:1".to_string(), addr.to_string()];
        let server = start_join_server("lab", ts(), true, "root-test", 0, 1, &listed)
            .await
            .unwrap();

        let shard = super::super::ShardServer::new("late", false)
            .with_secret(ts())
            .with_cluster("lab");
        let id = shard.instance_id().to_string();
        let listener = tokio::net::TcpListener::bind(addr).await.unwrap();
        tokio::spawn(shard.serve_on(listener));

        let mut c = client(server.port).await;
        let r = c
            .join(with_id("late", 7997, &id))
            .await
            .unwrap()
            .into_inner();
        assert!(r.accepted, "{}", r.message);
        let m = server.members.lock().unwrap();
        assert!(m.members.is_empty(), "recognised as listed, no joined slot");
        assert!(m.listed_ids.contains(&id));
        drop(m);
        let _ = server.shutdown.send(());
    }

    /// A listed shard that also joins is acknowledged without a joined slot,
    /// and with no target an empty gather is fine when shards are listed.
    #[tokio::test]
    async fn listed_shards_do_not_take_joined_slots() {
        let listed = vec!["127.0.0.1:7001".to_string()];
        let mut server = start_join_server("lab", ts(), true, "root-test", 0, 0, &listed)
            .await
            .unwrap();
        let mut c = client(server.port).await;
        let r = c
            .join(with_id("listed", 7001, "id-l"))
            .await
            .unwrap()
            .into_inner();
        assert!(r.accepted, "{}", r.message);
        assert!(server.members.lock().unwrap().members.is_empty());
        let cfg = DiscoveryConfig {
            cluster: "lab".into(),
            expected_shards: 0,
            timeout_secs: 1,
            settle_secs: 1,
            ..Default::default()
        };
        let specs = gather(&server.members, &mut server.events, &cfg, server.port)
            .await
            .expect("listed shards make an empty gather valid");
        assert!(specs.is_empty());
        let _ = server.shutdown.send(());
    }

    #[test]
    fn root_addresses_get_the_default_join_port() {
        let n = |s: &str| normalize_root_address(s).unwrap();
        assert_eq!(n("10.0.0.7"), format!("10.0.0.7:{DEFAULT_JOIN_PORT}"));
        assert_eq!(n("10.0.0.7:6000"), "10.0.0.7:6000");
        assert_eq!(n("http://10.0.0.7:6000"), "10.0.0.7:6000");
        assert_eq!(n("root.lan"), format!("root.lan:{DEFAULT_JOIN_PORT}"));
        assert_eq!(n("root.lan:7000"), "root.lan:7000");
        assert_eq!(n("[fd00::1]"), format!("[fd00::1]:{DEFAULT_JOIN_PORT}"));
        // Unbracketed IPv6 is refused (`fd00::1:7000` could be either).
        assert!(normalize_root_address("fd00::1").is_err());
        assert!(normalize_root_address("fd00::1:7000").is_err());
        assert!(normalize_root_address("[fd00::1").is_err());
        assert!(normalize_root_address("[root.lan]").is_err());
        assert!(normalize_root_address("10.0.0.7:0").is_err());
        assert!(normalize_root_address("root.lan:0").is_err());
        assert_eq!(n("[fd00::1]:7000"), "[fd00::1]:7000");
        assert!(normalize_root_address("").is_err());
        assert!(normalize_root_address("root.lan:notaport").is_err());
        // Unbracketed IPv6 plus a port is ambiguous: refused, not passed on
        // as a host name no URI can carry.
        assert!(normalize_root_address("fd00::1:50050").is_err());
        assert!(normalize_root_address("::1:x").is_err());
        assert!(normalize_root_address("https://root.lan").is_err());
    }

    #[tokio::test]
    async fn a_joiner_needs_mdns_or_a_root() {
        let me = ShardIdentity {
            instance_id: None,
            secret: ts(),
            cluster: "lab".into(),
            name: "s".into(),
            grpc_port: 1,
            rank: 0,
            advertise_host: None,
            backend: "cpu".into(),
        };
        let plan = JoinPlan {
            mdns: false,
            root: None,
            ..Default::default()
        };
        assert!(spawn_shard_joiner(me, plan).is_err());
    }

    /// The by-IP fallback end to end, with no multicast involved: a shard
    /// given only `--root` joins the root's Join service, and the root forms
    /// the cluster from it -- dialing back at the address the join came from.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_shard_joins_by_ip_without_mdns() {
        let mut server = start_join_server("lab", ts(), true, "root-test", 0, 0, &[])
            .await
            .unwrap();
        let _joiner = spawn_shard_joiner(
            ShardIdentity {
                instance_id: None,
                secret: ts(),
                cluster: "lab".into(),
                name: "by-ip".into(),
                grpc_port: 50123,
                rank: 0,
                advertise_host: None,
                backend: "cpu".into(),
            },
            JoinPlan {
                mdns: false,
                root: Some(format!("127.0.0.1:{}", server.port)),
                mdns_wait: Duration::ZERO,
                root_watch: None,
            },
        )
        .unwrap();
        let cfg = DiscoveryConfig {
            cluster: "lab".into(),
            expected_shards: 1,
            timeout_secs: 10,
            mdns: false,
            join_port: 0,
            ..Default::default()
        };
        let specs = gather(&server.members, &mut server.events, &cfg, server.port)
            .await
            .unwrap();
        assert_eq!(specs.len(), 1);
        assert_eq!(specs[0].name, "by-ip");
        assert_eq!(specs[0].address, "127.0.0.1:50123");
        let _ = server.shutdown.send(());
    }

    /// A root with `mdns = false` still forms a cluster from by-IP joins via
    /// the public entry point, and its advertisement handle carries no mDNS
    /// daemon.
    #[tokio::test(flavor = "multi_thread")]
    async fn an_ip_only_root_forms_a_cluster_through_discover_shards() {
        // Reserve a free port for the root's Join service, then release it
        // for `discover_shards` to bind.
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let (_secret_dir, spec) = ts_spec();
        let cfg = DiscoveryConfig {
            cluster: "iponly".into(),
            expected_shards: 1,
            timeout_secs: 10,
            mdns: false,
            join_port: port,
            secret: Some(spec),
            ..Default::default()
        };
        // A real shard (the root dials a new member back to verify it).
        let shard = crate::distributed::ShardServer::new("s0", false)
            .with_secret(ts())
            .with_cluster("iponly");
        let instance_id = shard.instance_id().to_string();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let shard_port = listener.local_addr().unwrap().port();
        tokio::spawn(shard.serve_on(listener));
        let _joiner = spawn_shard_joiner(
            ShardIdentity {
                instance_id: Some(instance_id),
                secret: ts(),
                cluster: "iponly".into(),
                name: "s0".into(),
                grpc_port: shard_port,
                rank: 0,
                advertise_host: Some("127.0.0.1".into()),
                backend: "cpu".into(),
            },
            JoinPlan {
                mdns: false,
                root: Some(format!("127.0.0.1:{port}")),
                mdns_wait: Duration::ZERO,
                root_watch: None,
            },
        )
        .unwrap();
        let (shards, ad) = discover_shards(&cfg).await.unwrap();
        assert!(ad.daemon.is_none(), "mdns = false must not advertise");
        assert_eq!(ad.join_port, port);
        assert_eq!(shards.len(), 1);
        assert_eq!(
            shards[0].address,
            format!("127.0.0.1:{shard_port}"),
            "advertise_host wins"
        );
    }

    /// Real multicast round trip: root advertises, a shard browses and
    /// joins. Ignored by default because CI sandboxes and some VMs drop
    /// multicast; run with `--ignored` on a real network stack.
    #[tokio::test(flavor = "multi_thread")]
    #[ignore = "needs working multicast on the host"]
    async fn mdns_round_trip_forms_a_cluster() {
        let cluster = format!("t{:x}", rand::random::<u32>());
        let _joiner = spawn_shard_joiner(
            ShardIdentity {
                instance_id: None,
                secret: ts(),
                cluster: cluster.clone(),
                name: "mdns-shard".into(),
                grpc_port: 50999,
                rank: 0,
                advertise_host: None,
                backend: "cpu".into(),
            },
            JoinPlan::default(),
        )
        .unwrap();
        let (_secret_dir, spec) = ts_spec();
        let cfg = DiscoveryConfig {
            cluster,
            expected_shards: 1,
            timeout_secs: 20,
            join_port: 0,
            secret: Some(spec),
            ..Default::default()
        };
        let (shards, _ad) = discover_shards(&cfg).await.unwrap();
        assert_eq!(shards.len(), 1);
        assert_eq!(shards[0].name, "mdns-shard");
        assert!(
            shards[0].address.ends_with(":50999"),
            "{}",
            shards[0].address
        );
    }
}
