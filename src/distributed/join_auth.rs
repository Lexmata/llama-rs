//! The decisions both Join services take on a claim that VERIFIED: the
//! pipeline root (shards joining, [`super::discovery`]) and the gateway
//! (workers joining, `crate::cluster::discovery`). One implementation, so a
//! fix to the relay or replay rules lands in both.
//!
//! Building and proving the REPLY also stays with each service: the two
//! protocols reply with different messages and prove different fields (the
//! root proves its reply over the shard's nonce with its root id; the gateway
//! adds its own nonce and its run id), so each has one helper of its own --
//! `prove` / `refuse_proven` on the root, `proven` on the gateway.
//!
//! What stays separate is protocol-specific: the shard and worker join LOOPS
//! differ by design (a shard belongs to at most one root, guarded by one
//! holder; a worker joins every gateway of its cluster, one task each), and
//! the gateway verifies a worker by dialing it back and challenging it,
//! where the root plans with whoever joined.

use std::net::SocketAddr;
use std::sync::Arc;

use super::secret::{CLAIM_MAX_SKEW, Freshness, ReplayGuard};

/// Whether a verified claim was made for THIS service.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ClaimTarget {
    /// Made for this service's address (or address checks are off and the
    /// claim names its own dial-back host).
    ForUs,
    /// Made for another address: a claim a fake service collected (or NAT).
    WrongAddress,
    /// Address checks are off, and the claim names no `advertise_host` --
    /// which is then required, so a relayed claim can only ever enrol the
    /// real joiner at its real address.
    NeedsAdvertiseHost,
}

/// Where a verified claim is aimed. `verify` is the service's address check
/// (`verify_root_address` / `verify_peer_address`), `claimed` the literal
/// address the joiner signed for, `local` this side of the connection.
pub(crate) fn claim_target(
    verify: bool,
    claimed: &str,
    local: Option<SocketAddr>,
    advertise_host: &str,
) -> ClaimTarget {
    if verify {
        let ours = claimed
            .parse::<SocketAddr>()
            .ok()
            .zip(local)
            .is_some_and(|(a, l)| super::transport::same_endpoint(a, l));
        if ours {
            ClaimTarget::ForUs
        } else {
            ClaimTarget::WrongAddress
        }
    } else if advertise_host.is_empty() {
        ClaimTarget::NeedsAdvertiseHost
    } else {
        ClaimTarget::ForUs
    }
}

/// What to do with a verified claim after the replay check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ClaimUse {
    /// Fresh: act on it.
    Proceed,
    /// Signed too far from this clock: refuse, telling the (verified) joiner
    /// this message.
    Skewed(String),
    /// Already used: a replay. Refuse as if unverified.
    Replayed,
    /// Too many claims in the window: ask the joiner to retry.
    Busy,
}

/// Check (and, when fresh, remember) a verified claim. `service` names this
/// side in the skew message ("root", "gateway").
pub(crate) fn use_claim(
    replay: &ReplayGuard,
    nonce: &[u8],
    issued_at_ms: u64,
    service: &str,
) -> ClaimUse {
    match replay.check(nonce, issued_at_ms) {
        Freshness::Fresh => ClaimUse::Proceed,
        // Milliseconds shown: a claim 300.4 s off must not read "300s".
        Freshness::Skewed(offset_ms) => ClaimUse::Skewed(format!(
            "this join was signed {:.3}s {} the {service}'s clock; synchronise the nodes' \
             clocks (within {CLAIM_MAX_SKEW:?})",
            offset_ms.unsigned_abs() as f64 / 1000.0,
            if offset_ms > 0 { "ahead of" } else { "behind" }
        )),
        Freshness::Replayed => ClaimUse::Replayed,
        Freshness::Busy => ClaimUse::Busy,
    }
}

/// The refusal text for [`ClaimTarget::NeedsAdvertiseHost`]: `setting` is
/// the service's switch, `flag` how the joiner names its host.
pub(crate) fn needs_advertise_host(setting: &str, flag: &str) -> String {
    format!(
        "this side does not check addresses ({setting} = false), so a join must name the \
         joiner's own address: start it with {flag}"
    )
}

/// What a Join service checks on a claim that VERIFIED, before acting on
/// it (see [`gate_claim`]).
pub(crate) struct ClaimGate<'a> {
    pub replay: &'a ReplayGuard,
    /// The service's address check (`verify_root_address` /
    /// `verify_peer_address`).
    pub verify: bool,
    /// The address the claim was made for, and the one it reached.
    pub claimed: &'a str,
    pub local: Option<SocketAddr>,
    pub advertise_host: &'a str,
    pub nonce: &'a [u8],
    pub issued_at_ms: u64,
    /// "root" or "gateway" (in the clock-skew message).
    pub service: &'a str,
    /// The switch and flag named when an `advertise_host` is required.
    pub verify_setting: &'a str,
    pub advertise_flag: &'a str,
}

/// Why [`gate_claim`] refused a verified claim.
#[derive(Debug)]
pub(crate) enum GateRefusal {
    /// Refused as if unverified (a reply here would be an oracle).
    Unverified,
    /// Refused in the service's proven word, with this message.
    Proven(String),
    /// Too many claims in the window: the joiner retries.
    Busy,
}

/// The one claim gate both Join services run, in its replay- and
/// oracle-sensitive order: a claim made for another address is refused
/// unverified BEFORE it is spent; then it is used once, while fresh (so no
/// reply, a refusal included, can be had twice for one claim); only then may
/// the joiner hear that it must name an `advertise_host`. `source` is the
/// joiner, for the log.
pub(crate) fn gate_claim(gate: &ClaimGate<'_>, source: &str) -> Result<(), GateRefusal> {
    let target = claim_target(gate.verify, gate.claimed, gate.local, gate.advertise_host);
    if target == ClaimTarget::WrongAddress {
        // Never reaches the joiner (that would be an oracle), but an
        // operator behind NAT needs the reason.
        tracing::info!(
            "join from {source} was signed for {:?}, not this {} (NAT or a port mapping? see \
             {})",
            gate.claimed,
            gate.service,
            gate.verify_setting
        );
        return Err(GateRefusal::Unverified);
    }
    // (A claim spent here and then bounced by a transient refusal costs the
    // joiner nothing: it signs a fresh claim every round.)
    match use_claim(gate.replay, gate.nonce, gate.issued_at_ms, gate.service) {
        ClaimUse::Proceed => {}
        ClaimUse::Skewed(message) => {
            tracing::info!("join from {source}: {message}");
            return Err(GateRefusal::Proven(message));
        }
        ClaimUse::Replayed => {
            tracing::debug!("join from {source} replays a used claim");
            return Err(GateRefusal::Unverified);
        }
        ClaimUse::Busy => {
            return Err(GateRefusal::Busy);
        }
    }
    if target == ClaimTarget::NeedsAdvertiseHost {
        tracing::info!(
            "join from {source} names no advertise_host, which this {} ({} = false) requires",
            gate.service,
            gate.verify_setting
        );
        return Err(GateRefusal::Proven(needs_advertise_host(
            gate.verify_setting,
            gate.advertise_flag,
        )));
    }
    Ok(())
}

/// Host-name lookups a Join service runs at once: a join whose
/// `advertise_host` is a name holds one while it is resolved, so a flood of
/// verified joins naming slow hosts cannot pile up blocking lookups.
pub(crate) const MAX_CONCURRENT_RESOLVES: usize = 4;

/// The bound on one such lookup.
pub(crate) const RESOLVE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(3);

/// Why [`resolve_bounded`] gave no address.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ResolveFailure {
    /// [`MAX_CONCURRENT_RESOLVES`] lookups are running: retry shortly.
    Busy,
    /// The name did not resolve (in time).
    Unresolved,
}

/// Resolve a joiner's dial-back `address` (`host:port`) once to the literal
/// the service then dials and compares -- under `resolvers`' bound, in its
/// own task (a slow lookup holds only its permit), within
/// [`RESOLVE_TIMEOUT`]. The one resolver for both Join services.
pub(crate) async fn resolve_bounded(
    address: &str,
    resolvers: &std::sync::Arc<tokio::sync::Semaphore>,
) -> Result<SocketAddr, ResolveFailure> {
    if let Ok(literal) = address.parse::<SocketAddr>() {
        return Ok(super::transport::canonical_socket(literal));
    }
    // A permit stays with its lookup until the OS resolver returns, even
    // past our timeout: the blocking lookup cannot be cancelled, and giving
    // the permit back early would let slow names pile up resolver threads
    // without bound. So a join waits (within the same bound) for a permit
    // rather than being refused while one frees up; only lookups stuck
    // longer than that make it `Busy` -- and only a holder of the secret
    // (claims are checked first) can start one.
    let permit = tokio::time::timeout(RESOLVE_TIMEOUT, resolvers.clone().acquire_owned())
        .await
        .map_err(|_| ResolveFailure::Busy)?
        .map_err(|_| ResolveFailure::Busy)?;
    // The OS lookup itself, on a blocking thread that holds the permit
    // until IT returns (not until our timeout): the thread count stays
    // bounded however slow a name is. (`tokio::net::lookup_host` under a
    // timeout would hand the permit back while its thread blocks on.)
    let address = address.to_string();
    let lookup = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        std::net::ToSocketAddrs::to_socket_addrs(address.as_str()).map(|addrs| {
            addrs
                .map(super::transport::canonical_socket)
                .collect::<Vec<_>>()
        })
    });
    match tokio::time::timeout(RESOLVE_TIMEOUT, lookup).await {
        // IPv4 first, as every other resolution in the cluster.
        Ok(Ok(Ok(mut addrs))) => {
            addrs.sort_by_key(|a| a.is_ipv6());
            addrs.into_iter().next().ok_or(ResolveFailure::Unresolved)
        }
        _ => Err(ResolveFailure::Unresolved),
    }
}

/// Joins a Join service (root or gateway) verifies at once. Each costs an outbound dial-back, so a
/// flood of Joins naming unreachable hosts is refused, not queued.
pub(crate) const MAX_CONCURRENT_JOINS: usize = 16;

/// Joins challenged at once per source IP. Only holders of the secret get
/// this far (the claim is checked first), so this just keeps one host's
/// burst from taking every slot of [`MAX_CONCURRENT_JOINS`].
pub(crate) const MAX_JOINS_PER_SOURCE: usize = 2;

/// One source host's share of [`MAX_CONCURRENT_JOINS`] (at most
/// [`MAX_JOINS_PER_SOURCE`]), held while its join is verified.
pub(crate) struct SourceSlot {
    ip: std::net::IpAddr,
    counts: Arc<std::sync::Mutex<std::collections::HashMap<std::net::IpAddr, usize>>>,
}

impl SourceSlot {
    pub(crate) fn take(
        counts: &Arc<std::sync::Mutex<std::collections::HashMap<std::net::IpAddr, usize>>>,
        ip: std::net::IpAddr,
    ) -> Option<Self> {
        let mut map = super::lock(counts);
        let n = map.entry(ip).or_insert(0);
        if *n >= MAX_JOINS_PER_SOURCE {
            return None;
        }
        *n += 1;
        Some(Self {
            ip,
            counts: counts.clone(),
        })
    }
}

impl Drop for SourceSlot {
    fn drop(&mut self) {
        let mut map = super::lock(&self.counts);
        if let Some(n) = map.get_mut(&self.ip) {
            *n -= 1;
            if *n == 0 {
                map.remove(&self.ip);
            }
        }
    }
}

/// A join's share of a Join service's verification caps (see
/// [`take_join_slots`]), released when dropped.
pub(crate) struct JoinSlots<'a> {
    _source: Option<SourceSlot>,
    _global: tokio::sync::SemaphorePermit<'a>,
}

/// Take a join's slots before it dials out: at most
/// [`MAX_JOINS_PER_SOURCE`] per source host (`source`) and
/// [`MAX_CONCURRENT_JOINS`] overall (`in_progress`), refused -- not queued --
/// when full. The one implementation for root and gateway.
pub(crate) fn take_join_slots<'a>(
    per_source: &Arc<std::sync::Mutex<std::collections::HashMap<std::net::IpAddr, usize>>>,
    in_progress: &'a tokio::sync::Semaphore,
    source: Option<std::net::IpAddr>,
) -> Result<JoinSlots<'a>, tonic::Status> {
    let source = match source {
        Some(ip) => Some(SourceSlot::take(per_source, ip).ok_or_else(|| {
            tonic::Status::resource_exhausted("a join from this host is already in progress")
        })?),
        None => None,
    };
    let global = in_progress.try_acquire().map_err(|_| {
        tonic::Status::resource_exhausted("too many joins in progress; retry shortly")
    })?;
    Ok(JoinSlots {
        _source: source,
        _global: global,
    })
}

/// The longest instance id a Join may carry (a UUID is 36 characters, a
/// shard's run id 16).
pub(crate) const MAX_ID_LEN: usize = 64;
/// The longest name (shard, cluster, backend) a Join may carry.
pub(crate) const MAX_NAME_LEN: usize = 128;
/// The longest host or address a Join may carry (a DNS name is at most 253
/// characters, plus room for a port).
pub(crate) const MAX_HOST_LEN: usize = 260;

/// Whether a Join is well formed before its claim is even checked: a nonce
/// of the right length and every field within its limit (`(value, max)`),
/// so no oversized value becomes a membership key or a log line. Both Join
/// services refuse a malformed one exactly as one without a valid claim.
pub(crate) fn join_well_formed(nonce: &[u8], fields: &[(&str, usize)]) -> bool {
    nonce.len() == super::secret::NONCE_LEN && fields.iter().all(|(v, max)| v.len() <= *max)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_claim_is_aimed_at_its_service() {
        let local: SocketAddr = "[::ffff:10.0.0.1]:50050".parse().unwrap();
        assert_eq!(
            claim_target(true, "10.0.0.1:50050", Some(local), ""),
            ClaimTarget::ForUs
        );
        assert_eq!(
            claim_target(true, "10.0.0.9:50050", Some(local), "h"),
            ClaimTarget::WrongAddress
        );
        assert_eq!(
            claim_target(true, "10.0.0.1:50050", None, ""),
            ClaimTarget::WrongAddress
        );
        assert_eq!(
            claim_target(false, "203.0.113.7:1", Some(local), ""),
            ClaimTarget::NeedsAdvertiseHost
        );
        assert_eq!(
            claim_target(false, "203.0.113.7:1", Some(local), "10.0.0.5"),
            ClaimTarget::ForUs
        );
    }

    #[test]
    fn a_claim_is_used_once() {
        let g = ReplayGuard::default();
        let now = super::super::secret::now_ms();
        let (n, m) = (
            [1u8; super::super::secret::NONCE_LEN],
            [2u8; super::super::secret::NONCE_LEN],
        );
        assert_eq!(use_claim(&g, &n, now, "root"), ClaimUse::Proceed);
        assert_eq!(use_claim(&g, &n, now, "root"), ClaimUse::Replayed);
        match use_claim(&g, &m, now - 3_600_000, "gateway") {
            ClaimUse::Skewed(m) => assert!(m.contains("behind the gateway's clock"), "{m}"),
            other => panic!("{other:?}"),
        }
    }
}
