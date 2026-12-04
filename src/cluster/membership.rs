//! The gateway's view of its workers: who they are, whether they proved the
//! cluster secret, and which of them is free.
//!
//! Workers enter the table two ways: as configured **seeds** (verified
//! lazily, on first use) and by **joining** (verified before admission, see
//! [`super::discovery`]). Either way a worker gets traffic only after its
//! `Hello` proof checks out under the cluster secret ([`super::auth`]), and
//! every later call carries the session token that verification minted.
//!
//! Each worker has its own single-sequence slot, so N workers serve N
//! requests at once; a request waits only when every worker is busy.

use std::net::{IpAddr, SocketAddr};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use tokio::sync::{Notify, OwnedSemaphorePermit, Semaphore};

use super::GrpcTransport;
use super::auth;
use super::config::Secret;
use super::transport::{ClusterError, PeerTransport};

/// A joined worker that has not re-joined for this long is dropped. Workers
/// re-join every [`super::discovery::REJOIN_INTERVAL`].
pub(crate) const JOINED_TTL: Duration = Duration::from_secs(45);

/// Bound on one `Hello` challenge (connect included).
pub(crate) const VERIFY_TIMEOUT: Duration = Duration::from_secs(10);

/// After a seed fails verification it is skipped for this long, doubling on
/// each further failure up to [`SEED_RETRY_BACKOFF_MAX`], so a dead or
/// misconfigured seed costs one challenge per window, not one per request.
pub(crate) const SEED_RETRY_BACKOFF: Duration = Duration::from_secs(5);

/// Ceiling of a failing seed's back-off.
pub(crate) const SEED_RETRY_BACKOFF_MAX: Duration = Duration::from_secs(60);

/// How long a request waits for a first worker when the table is empty.
pub(crate) const NO_PEER_WAIT: Duration = Duration::from_secs(30);

/// The earlier of two optional instants (either may be absent).
pub(crate) fn earliest(
    a: Option<tokio::time::Instant>,
    b: Option<tokio::time::Instant>,
) -> Option<tokio::time::Instant> {
    match (a, b) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    }
}

/// How long a request waiting on this gateway's leases goes before asking
/// again a worker it avoided (one that refused it as busy: it frees on
/// another gateway's schedule, which wakes nothing here).
const AVOIDED_RECHECK: Duration = Duration::from_secs(1);

/// How a worker entered the table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Origin {
    /// Configured; stays in the table across failures.
    Seed,
    /// Joined; dropped on failure or silence, re-admitted when it re-joins.
    Joined,
}

/// One worker.
pub(crate) struct PeerEntry {
    pub(crate) address: String,
    pub(crate) transport: Arc<dyn PeerTransport>,
    origin: Origin,
    /// A replica worker is single-sequence: one permit.
    slot: Mutex<Arc<Semaphore>>,
    /// The instance id whose `Hello` verified, or `None` until one has.
    verified: Mutex<Option<String>>,
    last_seen: Mutex<Instant>,
    /// The source IP of a joined worker's latest Join, logged when the worker
    /// is dropped (and shown by `Debug`), so an operator can tell which host
    /// last kept it alive. Not an access control: every Join is authenticated
    /// by its claim, so only a holder of the secret can refresh or
    /// re-register a member.
    joined_from: Mutex<Option<IpAddr>>,
    /// For a worker that advertised a host name: `host:port` as it gave it,
    /// so its re-joins match without resolving the name again.
    spelling: Option<String>,
    /// Until when a seed that failed verification is skipped, and why.
    /// The flag: whether the failure was transient (no answer, unreachable)
    /// rather than a refusal (wrong secret, cluster, protocol).
    backoff: Mutex<Option<(Instant, String, bool)>>,
    /// Consecutive verification failures, for the back-off's growth.
    fail_streak: Mutex<u32>,
    /// A background verification of this (unverified) worker is running.
    verifying: std::sync::atomic::AtomicBool,
}

impl std::fmt::Debug for PeerEntry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PeerEntry")
            .field("address", &self.address)
            .field("origin", &self.origin)
            .field("joined_from", &self.owner())
            .finish_non_exhaustive()
    }
}

impl PeerEntry {
    pub(crate) fn connect(address: &str, origin: Origin) -> Result<Arc<Self>, ClusterError> {
        let transport = Arc::new(GrpcTransport::connect(address)?);
        Ok(Self::with_transport(address, transport, origin, None))
    }

    /// A worker that joined from `from`, dialed back at `address`.
    ///
    /// Its slot is its own until [`Membership::admit`] -- under the table's
    /// write lock, the one place this is decided -- hands it the slot of a
    /// previous entry for the same worker.
    pub(crate) fn connect_joined(
        address: &str,
        from: IpAddr,
        spelling: Option<String>,
    ) -> Result<Arc<Self>, ClusterError> {
        let transport = Arc::new(GrpcTransport::connect(address)?);
        let mut entry = Self::build(
            address,
            transport,
            Origin::Joined,
            Some(canonical_ip(from)),
            None,
        );
        entry.spelling = spelling;
        Ok(Arc::new(entry))
    }

    fn owner(&self) -> Option<IpAddr> {
        *lock(&self.joined_from)
    }

    pub(crate) fn with_transport(
        address: &str,
        transport: Arc<dyn PeerTransport>,
        origin: Origin,
        joined_from: Option<IpAddr>,
    ) -> Arc<Self> {
        Self::with_slot(address, transport, origin, joined_from, None)
    }

    /// As [`Self::with_transport`], reusing `slot` when given.
    pub(crate) fn with_slot(
        address: &str,
        transport: Arc<dyn PeerTransport>,
        origin: Origin,
        joined_from: Option<IpAddr>,
        slot: Option<Arc<Semaphore>>,
    ) -> Arc<Self> {
        Arc::new(Self::build(address, transport, origin, joined_from, slot))
    }

    fn build(
        address: &str,
        transport: Arc<dyn PeerTransport>,
        origin: Origin,
        joined_from: Option<IpAddr>,
        slot: Option<Arc<Semaphore>>,
    ) -> Self {
        Self {
            address: address.to_string(),
            transport,
            origin,
            slot: Mutex::new(slot.unwrap_or_else(|| Arc::new(Semaphore::new(1)))),
            verified: Mutex::new(None),
            last_seen: Mutex::new(Instant::now()),
            joined_from: Mutex::new(joined_from),
            backoff: Mutex::new(None),
            fail_streak: Mutex::new(0),
            verifying: std::sync::atomic::AtomicBool::new(false),
            spelling: None,
        }
    }

    /// Until when, and why, this seed is being skipped, while its back-off
    /// lasts.
    /// Whether it backs off now ([`Self::backing_off`] without copying the
    /// reason).
    fn is_backing_off(&self, now: Instant) -> bool {
        lock(&self.backoff)
            .as_ref()
            .is_some_and(|(until, ..)| *until > now)
    }

    fn backing_off(&self, now: Instant) -> Option<(Instant, String, bool)> {
        match &*lock(&self.backoff) {
            Some((until, reason, transient)) if *until > now => {
                Some((*until, reason.clone(), *transient))
            }
            _ => None,
        }
    }

    /// The single-sequence slot (shared with a predecessor entry for the
    /// same worker, see [`Membership::admit`]).
    fn slot(&self) -> Arc<Semaphore> {
        lock(&self.slot).clone()
    }

    fn verified_uuid(&self) -> Option<String> {
        lock(&self.verified).clone()
    }

    /// Whether this worker is verified (no copy of its id).
    fn is_verified(&self) -> bool {
        lock(&self.verified).is_some()
    }

    fn touch(&self) {
        *lock(&self.last_seen) = Instant::now();
    }

    /// A joined worker that stopped re-joining -- unless a lease holds its
    /// slot: dropping it then would let a re-admission get a fresh slot
    /// while the old generation is still running on the worker.
    fn stale(&self, now: Instant) -> bool {
        self.origin == Origin::Joined
            && now.duration_since(*lock(&self.last_seen)) > JOINED_TTL
            && self.slot().available_permits() > 0
    }

    fn reset(&self) {
        *lock(&self.verified) = None;
        self.transport.set_session(None);
        // Re-resolved and re-dialed on the next use (it may have moved).
        self.transport.forget_connection();
    }
}

use crate::distributed::lock;

/// Exclusive use of one verified worker; dropping it frees the worker.
pub(crate) struct Lease {
    pub(crate) peer: Arc<PeerEntry>,
    membership: Arc<Membership>,
    permit: Option<OwnedSemaphorePermit>,
}

impl std::fmt::Debug for Lease {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Lease").field("peer", &self.peer).finish()
    }
}

impl Lease {
    /// The worker refused our session (it restarted, or rotated secrets):
    /// verify it again before its next use.
    pub(crate) fn invalidate(&self) {
        self.peer.reset();
    }

    /// The worker is unreachable: drop a joined worker (it re-joins when it
    /// is back), and make a seed re-verify.
    pub(crate) fn evict(&self) {
        self.membership.drop_peer(&self.peer);
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        // Free the slot before waking waiters, so a waiter that runs at once
        // finds it free.
        drop(self.permit.take());
        self.membership.changed.notify_waiters();
    }
}

/// How a `Hello` timeout's reason starts (a transient failure).
const NO_HELLO_ANSWER: &str = "no Hello answer";

/// The gateway's worker table.
///
/// A worker's single-sequence SLOT lives on its entry, and is handed over
/// when an entry is replaced, merged into a seed or dropped mid-generation
/// (`admit`, `dedupe_seed`, `retired`). (A table of slots keyed by worker
/// would make the hand-over implicit; each hand-over here is pinned by its
/// own test, and it is the invariant to keep whichever way it is held: one
/// worker, one slot, never two concurrent generations.)
pub(crate) struct Membership {
    secret: Secret,
    /// This gateway's discovery name: a worker's `Hello` must prove it.
    cluster: String,
    verify_address: bool,
    peers: RwLock<Vec<Arc<PeerEntry>>>,
    changed: Notify,
    rr: AtomicUsize,
    /// How long `acquire` waits on an empty table ([`NO_PEER_WAIT`]).
    empty_wait: Duration,
    /// The slots of joined entries dropped from the table, by address: a
    /// lease may still hold one (a generation streaming when its entry was
    /// evicted), so the worker re-joining at that address gets the SAME slot
    /// back -- never a second concurrent sequence on a one-sequence worker.
    /// Weak: a slot nobody holds any more is simply gone.
    retired: Mutex<std::collections::HashMap<String, std::sync::Weak<Semaphore>>>,
}

impl std::fmt::Debug for Membership {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Membership")
            .field("peers", &self.len())
            .finish_non_exhaustive()
    }
}

impl Membership {
    /// [`Self::new_in`] the default cluster (tests).
    #[cfg(test)]
    pub(crate) fn new(secret: Secret, verify_address: bool) -> Arc<Self> {
        Self::new_in(
            super::config::DEFAULT_DISCOVERY_NAME,
            secret,
            verify_address,
        )
    }

    /// The worker table of a gateway of cluster `cluster`.
    pub(crate) fn new_in(cluster: &str, secret: Secret, verify_address: bool) -> Arc<Self> {
        Arc::new(Self {
            cluster: cluster.to_string(),
            secret,
            verify_address,
            peers: RwLock::new(Vec::new()),
            changed: Notify::new(),
            rr: AtomicUsize::new(0),
            empty_wait: NO_PEER_WAIT,
            retired: Mutex::default(),
        })
    }

    #[cfg(test)]
    fn with_empty_wait(secret: Secret, wait: Duration) -> Arc<Self> {
        let mut m = Self::new(secret, true);
        Arc::get_mut(&mut m).expect("fresh").empty_wait = wait;
        m
    }

    pub(crate) fn secret(&self) -> &Secret {
        &self.secret
    }

    /// Challenge the unverified worker `peer` off the request path (once at
    /// a time, and only while its slot is free).
    fn verify_in_background(self: &Arc<Self>, peer: &Arc<PeerEntry>) {
        use std::sync::atomic::Ordering;
        if peer.verifying.swap(true, Ordering::AcqRel) {
            return;
        }
        let Ok(permit) = peer.slot().try_acquire_owned() else {
            peer.verifying.store(false, Ordering::Release);
            return;
        };
        let lease = Lease {
            peer: peer.clone(),
            membership: self.clone(),
            permit: Some(permit),
        };
        let membership = self.clone();
        tokio::spawn(async move {
            let peer = lease.peer.clone();
            match membership.verify(&peer).await {
                Ok(uuid) => {
                    tracing::info!("cluster: worker {} ({uuid}) verified", peer.address);
                    let _in_use = membership.dedupe_seed(&peer, &uuid);
                    // Cleared BEFORE the lease goes (its drop wakes waiters):
                    // a waiter that then retries this peer must not find it
                    // still marked as being verified.
                    peer.verifying.store(false, Ordering::Release);
                    drop(lease);
                }
                Err(e) => {
                    tracing::warn!("cluster: worker {}: {e}", peer.address);
                    // Its back-off (or removal) BEFORE the lease goes: the
                    // drop wakes waiters, and one must not find the worker
                    // unverified yet not backing off -- and challenge it a
                    // second time (doubling its back-off for one outage).
                    membership.verification_failed(&peer, &e);
                    peer.verifying.store(false, Ordering::Release);
                    drop(lease);
                }
            }
        });
    }

    /// Whether any worker outside `avoid` could serve at all (now or once
    /// free): one not backing off, verified or not, leased or not.
    ///
    /// `avoid` is several sets (a request's busy and drifted workers):
    /// checked under the table's read lock, nothing built or cloned -- a
    /// request waiting asks this every round.
    pub(crate) fn any_usable_outside(&self, avoid: &[&std::collections::HashSet<String>]) -> bool {
        let now = Instant::now();
        crate::distributed::read_lock(&self.peers)
            .iter()
            .any(|p| !avoid.iter().any(|set| set.contains(&p.address)) && !p.is_backing_off(now))
    }

    /// Challenge, in the background, every free worker not yet verified
    /// (outside `busy`): during a busy back-off, so it is verified -- and
    /// counted idle -- by the time the back-off ends.
    pub(crate) fn challenge_free_unverified(
        self: &Arc<Self>,
        busy: &std::collections::HashSet<String>,
    ) {
        let now = Instant::now();
        for p in self.snapshot() {
            if !busy.contains(&p.address)
                && !p.is_verified()
                && p.backing_off(now).is_none()
                && p.slot().available_permits() > 0
            {
                self.verify_in_background(&p);
            }
        }
    }

    /// Whether peers' addresses are checked (`verify_peer_address`).
    pub(crate) fn verifies_addresses(&self) -> bool {
        self.verify_address
    }

    /// Workers in the table (verified or not).
    pub(crate) fn len(&self) -> usize {
        crate::distributed::read_lock(&self.peers).len()
    }

    fn snapshot(&self) -> Vec<Arc<PeerEntry>> {
        crate::distributed::read_lock(&self.peers).clone()
    }

    /// Add a seed; it is verified on first use.
    pub(crate) fn add_seed(&self, entry: Arc<PeerEntry>) {
        crate::distributed::write_lock(&self.peers).push(entry);
        self.changed.notify_waiters();
    }

    /// Admit a worker whose `Hello` already verified, replacing any entry at
    /// the same address or with the same instance id (a restarted or moved
    /// worker).
    pub(crate) fn admit(&self, entry: Arc<PeerEntry>) {
        let uuid = entry.verified_uuid();
        {
            let mut peers = crate::distributed::write_lock(&self.peers);
            // The same worker already admitted at the same address keeps its
            // entry -- and with it its slot, so an in-flight lease still
            // guards the worker's single sequence. Ownership moves to this
            // join's source (only reached after `refresh` allowed it).
            if let Some(same) = peers.iter().find(|p| {
                p.origin == Origin::Joined
                    && p.address == entry.address
                    && uuid.is_some()
                    && p.verified_uuid() == uuid
            }) {
                *lock(&same.joined_from) = entry.owner();
                same.touch();
                drop(peers);
                self.changed.notify_waiters();
                return;
            }
            // The same worker under another address (moved, or two joins
            // racing): the new entry takes over its slot, chosen here under
            // the write lock so concurrent admissions cannot split it.
            if let Some(prev) = peers
                .iter()
                .find(|p| p.origin == Origin::Joined && uuid.is_some() && p.verified_uuid() == uuid)
            {
                *lock(&entry.slot) = prev.slot();
            } else if let Some(prev) = peers
                .iter()
                .find(|p| p.origin == Origin::Joined && p.address == entry.address)
            {
                // The entry at this address was reset (its verification
                // cleared) but a lease may still hold its slot.
                *lock(&entry.slot) = prev.slot();
            } else if let Some(slot) = lock(&self.retired)
                .remove(&entry.address)
                .and_then(|w| w.upgrade())
            {
                // Dropped from the table while a lease held its slot.
                *lock(&entry.slot) = slot;
            }
            // Replace a joined entry at the same address or with the same
            // instance id (a restarted or moved worker); seeds stay.
            peers.retain(|p| {
                p.origin == Origin::Seed
                    || (p.address != entry.address && (uuid.is_none() || p.verified_uuid() != uuid))
            });
            // A joining worker that is also a configured seed keeps the seed
            // entry (refreshed) rather than appearing twice -- matched by
            // address, or by instance id when the seed is spelled differently
            // (a host name, an `http://` prefix).
            let mut keep_entry = true;
            if let Some(seed) = peers.iter().find(|p| {
                p.address == entry.address || (uuid.is_some() && p.verified_uuid() == uuid)
            }) {
                keep_entry = false;
                // The worker just proved itself: a seed backing off from an
                // earlier failure is re-challenged at its next use, not left
                // out for up to a minute.
                if uuid.is_some() {
                    *lock(&seed.backoff) = None;
                    *lock(&seed.fail_streak) = 0;
                    // Adopt the verification the join just made (the worker
                    // restarted, or the seed never verified): its re-joins
                    // then refresh without another dial-back every 10 s.
                    if seed.verified_uuid() != uuid
                        && let Some(token) = entry.transport.session()
                    {
                        seed.transport.set_session(Some(token));
                        *lock(&seed.verified) = uuid.clone();
                    }
                }
                // The joined entry just dropped may be mid-generation (its
                // slot, carried into `entry` above, in use): the seed takes
                // that slot over while its own is free, so this gateway does
                // not lease the worker a second time under the seed.
                // Swapped while HOLDING the seed's own slot, so no request
                // can lease it between the check and the swap.
                let carried = entry.slot();
                if carried.available_permits() == 0 && !Arc::ptr_eq(&carried, &seed.slot()) {
                    match seed.slot().try_acquire_owned() {
                        Ok(former) => {
                            *lock(&seed.slot) = carried;
                            drop(former);
                        }
                        // The seed's own slot is leased too: the in-use slot
                        // stays tracked by keeping this entry (a duplicate
                        // of the seed, dropped once its slot frees -- see
                        // `expire_stale`), never by nothing.
                        Err(_) => {
                            keep_entry = true;
                        }
                    }
                }
                seed.touch();
            }
            if keep_entry {
                peers.push(entry);
            }
        }
        self.changed.notify_waiters();
    }

    /// Whether a verified joined member `uuid` advertised the host name
    /// `spelling` (its re-join is then worth a lookup).
    pub(crate) fn knows_spelling(&self, spelling: &str, uuid: &str) -> bool {
        self.snapshot().iter().any(|p| {
            p.origin == Origin::Joined
                && p.spelling.as_deref() == Some(spelling)
                && lock(&p.verified).as_deref() == Some(uuid)
        })
    }

    /// Mark a member alive on its authenticated re-join, without dialing:
    /// the joined member that verified as `uuid` and is reached at `address`
    /// (a host name the caller resolved to it; matched by that `spelling`
    /// only when it could not be resolved right now), or a seed that
    /// verified as `uuid`. Ownership moves to
    /// `from`. `false` when there is no such member: the caller verifies
    /// (and so re-admits) it. Only Joins that proved the secret get here.
    pub(crate) fn refresh(
        &self,
        address: Option<&str>,
        spelling: Option<&str>,
        uuid: &str,
        from: IpAddr,
    ) -> bool {
        let from = canonical_ip(from);
        for p in self.snapshot() {
            if p.verified_uuid().as_deref() != Some(uuid) {
                continue;
            }
            if p.origin == Origin::Seed {
                // Only at the seed's own address (as configured, or the
                // literal its connection reaches): a seed that MOVED re-joins
                // from elsewhere and is verified and admitted there, rather
                // than refreshed while the gateway still dials the old one.
                // A worker advertising a host NAME re-joins under that
                // spelling (no literal): the seed configured as that name is
                // the same address, refreshed without another dial-back.
                let configured = crate::distributed::transport::strip_http(&p.address);
                let at_seed = address.is_some_and(|a| {
                    a == p.address
                        || p.transport
                            .connected_literal()
                            .is_some_and(|l| l.to_string() == a)
                }) || spelling.is_some_and(|s| s.eq_ignore_ascii_case(configured));
                if at_seed {
                    p.touch();
                    return true;
                }
                continue;
            }
            let same_address = address.is_some_and(|a| a == p.address);
            // By its name only when its address is not known (the name did
            // not resolve right now): a known address must match.
            let same_spelling =
                address.is_none() && spelling.is_some_and(|s| p.spelling.as_deref() == Some(s));
            if same_address || same_spelling {
                *lock(&p.joined_from) = Some(from);
                p.touch();
                return true;
            }
        }
        false
    }

    fn drop_peer(&self, entry: &Arc<PeerEntry>) {
        entry.reset();
        if entry.origin == Origin::Joined {
            self.remove(entry);
        }
        self.changed.notify_waiters();
    }

    fn remove(&self, entry: &Arc<PeerEntry>) {
        crate::distributed::write_lock(&self.peers).retain(|p| !Arc::ptr_eq(p, entry));
        if entry.origin == Origin::Joined {
            let mut retired = lock(&self.retired);
            retired.retain(|_, w| w.strong_count() > 0);
            retired.insert(entry.address.clone(), Arc::downgrade(&entry.slot()));
        }
        tracing::info!("cluster: dropped worker {}", entry.address);
    }

    /// `entry` failed verification inside `acquire`: a joined worker leaves
    /// the table (it re-joins), a seed backs off. Waiters ARE woken: one that
    /// parked because this worker's slot was held must re-scan, or it would
    /// wait forever. It cannot spin -- on its re-scan the seed is backing off
    /// (a bounded `timeout_at` wait, or an error when nothing else is busy)
    /// and a joined entry is gone.
    fn verification_failed(&self, entry: &Arc<PeerEntry>, reason: &ClusterError) {
        entry.reset();
        match entry.origin {
            Origin::Joined => self.remove(entry),
            Origin::Seed => {
                let streak = {
                    let mut s = lock(&entry.fail_streak);
                    *s = s.saturating_add(1);
                    *s
                };
                let wait = SEED_RETRY_BACKOFF
                    .saturating_mul(1u32 << (streak - 1).min(8))
                    .min(SEED_RETRY_BACKOFF_MAX);
                // A refusal (wrong secret, cluster, protocol) will not fix
                // itself; no answer (still loading, a blip) may.
                let transient = match reason {
                    ClusterError::Unauthenticated { reason, .. } => {
                        reason.starts_with(NO_HELLO_ANSWER)
                    }
                    _ => true,
                };
                *lock(&entry.backoff) =
                    Some((Instant::now() + wait, reason.to_string(), transient));
            }
        }
        self.changed.notify_waiters();
    }

    /// A seed verified as `uuid`: drop any joined entry for the same worker
    /// (reached under another spelling of its address), so it has one slot.
    ///
    /// The caller holds the seed's own slot (it is verifying it under a
    /// lease). A duplicate mid-generation hands the seed ITS slot -- so the
    /// worker is never sent a second concurrent generation through the seed
    /// -- and `true` is returned: the worker is in use, and the caller's
    /// lease (on the seed's former slot) must not be used for it.
    fn dedupe_seed(&self, seed: &Arc<PeerEntry>, uuid: &str) -> bool {
        *lock(&seed.backoff) = None;
        *lock(&seed.fail_streak) = 0;
        if seed.origin != Origin::Seed {
            return false;
        }
        let mut in_use = false;
        crate::distributed::write_lock(&self.peers).retain(|p| {
            if p.origin == Origin::Seed || p.verified_uuid().as_deref() != Some(uuid) {
                return true;
            }
            let slot = p.slot();
            if slot.available_permits() == 0 {
                // Nobody can take the seed's former slot meanwhile: the
                // caller holds it.
                *lock(&seed.slot) = slot;
                in_use = true;
            }
            false
        });
        in_use
    }

    fn expire_stale(&self) {
        let now = Instant::now();
        // Every request runs this: decide under the READ lock whether
        // anything goes (almost never), so requests do not serialize on the
        // write lock for nothing.
        {
            let peers = crate::distributed::read_lock(&self.peers);
            // O(n): the cheap time check first; the duplicate check only
            // when a seed is verified at all (the ids of verified seeds --
            // a handful at most -- are gathered once; an empty Vec does not
            // allocate).
            // No allocation: a joined, free, verified entry is compared with
            // each seed's id in place (the usual table has no joined
            // duplicate, so this ends at the first check of each entry).
            // Lock order: a joined entry's id, then a seed's -- nowhere else
            // holds two of them.
            let duplicate = |p: &Arc<PeerEntry>| {
                if p.origin == Origin::Seed || p.slot().available_permits() == 0 {
                    return false;
                }
                let id = lock(&p.verified);
                let Some(id) = id.as_deref() else {
                    return false;
                };
                peers
                    .iter()
                    .any(|q| q.origin == Origin::Seed && lock(&q.verified).as_deref() == Some(id))
            };
            if !peers.iter().any(|p| p.stale(now) || duplicate(p)) {
                return;
            }
        }
        let mut peers = crate::distributed::write_lock(&self.peers);
        let before = peers.len();
        // A joined duplicate of a verified seed that was kept while its slot
        // was in use goes once that slot is free.
        let seed_ids: Vec<String> = peers
            .iter()
            .filter(|p| p.origin == Origin::Seed)
            .filter_map(|p| p.verified_uuid())
            .collect();
        peers.retain(|p| {
            p.origin == Origin::Seed
                || p.slot().available_permits() == 0
                || p.verified_uuid().is_none_or(|u| !seed_ids.contains(&u))
        });
        peers.retain(|p| {
            let stale = p.stale(now);
            if stale {
                match p.owner() {
                    Some(from) => tracing::info!(
                        "cluster: worker {} stopped re-joining (last joined from {from}); dropped",
                        p.address
                    ),
                    None => {
                        tracing::info!("cluster: worker {} stopped re-joining; dropped", p.address);
                    }
                }
            }
            !stale
        });
        if peers.len() != before {
            self.changed.notify_waiters();
        }
    }

    /// Challenge `entry` with a fresh nonce, check its proof (and, when
    /// configured, that the address it is bound to is the one we dialed),
    /// and install the session token. Returns the verified instance id.
    pub(crate) async fn verify(&self, entry: &PeerEntry) -> Result<String, ClusterError> {
        let fail = |reason: String| ClusterError::Unauthenticated {
            addr: entry.address.clone(),
            reason,
        };
        let client_nonce = auth::nonce();
        let (hello, carried_by) =
            tokio::time::timeout(VERIFY_TIMEOUT, entry.transport.hello(client_nonce))
                .await
                .map_err(|_| fail(format!("{NO_HELLO_ANSWER} within {VERIFY_TIMEOUT:?}")))??;
        if hello.peer_protocol_version != super::PEER_PROTOCOL_VERSION {
            return Err(fail(format!(
                "speaks peer protocol {}, this gateway {}",
                hello.peer_protocol_version,
                super::PEER_PROTOCOL_VERSION
            )));
        }
        if hello.role != "replica" {
            return Err(fail(format!(
                "is a {:?} worker; this gateway routes replicas",
                hello.role
            )));
        }
        let server_nonce: [u8; auth::NONCE_LEN] = hello
            .server_nonce
            .as_slice()
            .try_into()
            .map_err(|_| fail("sent no server nonce (a worker without M2 auth?)".into()))?;
        let expected = auth::hello_proof(
            &self.secret,
            &auth::HelloTranscript {
                client_nonce: &client_nonce,
                server_nonce: &server_nonce,
                instance_uuid: &hello.instance_uuid,
                version: hello.peer_protocol_version,
                role: &hello.role,
                bound_address: &hello.bound_address,
                cluster: &self.cluster,
            },
        );
        if hello.cluster != self.cluster {
            return Err(fail(format!(
                "it is a worker of cluster {:?}, not {:?} (a seed of another cluster?)",
                hello.cluster, self.cluster
            )));
        }
        if !auth::tags_match(&expected, &hello.proof) {
            return Err(fail(
                "its Hello proof does not verify; it does not hold this cluster's secret".into(),
            ));
        }
        // Compared with the literal the connection reached (a host name may
        // resolve to several addresses; a relay at one forwarding to the
        // worker at another must not pass), else with every address the
        // dialed name resolves to.
        // (Not even worked out when addresses are not checked: no lookup.)
        let reached = !self.verify_address
            // (The connection that CARRIED this Hello: a redial since --
            // to another of the name's addresses -- must not stand in.)
            || match carried_by {
                Some(literal) => hello
                    .bound_address
                    .parse::<SocketAddr>()
                    .is_ok_and(|b| crate::distributed::transport::same_endpoint(literal, b)),
                None => dialed_matches(&entry.address, &hello.bound_address).await,
            };
        if !reached {
            return Err(fail(format!(
                "it answered from {:?}, not the address dialed; a relay, or NAT between \
                 gateway and worker (set verify_peer_address = false if that is intended)",
                hello.bound_address
            )));
        }
        entry
            .transport
            .set_session(Some(std::sync::Arc::new(auth::Session::new(
                self.secret.clone(),
                client_nonce,
                server_nonce,
                hello.instance_uuid.clone(),
                // Its Hello proved this gateway's own cluster.
                self.cluster.clone(),
            ))));
        *lock(&entry.verified) = Some(hello.instance_uuid.clone());
        entry.touch();
        Ok(hello.instance_uuid)
    }

    /// Wait for a free, verified worker.
    ///
    /// Workers are tried round-robin; an unverified one is challenged first.
    /// While every worker is busy this waits for one to free up. With no
    /// workers at all it waits up to [`NO_PEER_WAIT`] for one to join. When
    /// every idle worker fails verification, the last failure is returned.
    pub(crate) async fn acquire(self: &Arc<Self>) -> Result<Lease, ClusterError> {
        let none = std::collections::HashSet::new();
        self.acquire_until(None, &none, &none).await
    }

    /// [`Self::acquire`], giving up at `deadline` (when given) however it
    /// waits -- for a busy worker, a back-off, or a join -- so a caller
    /// retrying within an overall budget never waits a fresh budget per try.
    ///
    /// Workers in `avoid` (ones that just refused this request as busy) are
    /// tried LAST: any other free worker is taken first, rather than going
    /// straight back to one still busy elsewhere.
    ///
    /// Workers in `exclude` (ones whose clock refused this request's token:
    /// they would refuse it again) are never leased for it.
    pub(crate) async fn acquire_until(
        self: &Arc<Self>,
        deadline: Option<tokio::time::Instant>,
        avoid: &std::collections::HashSet<String>,
        exclude: &std::collections::HashSet<String>,
    ) -> Result<Lease, ClusterError> {
        let own = tokio::time::Instant::now() + self.empty_wait;
        let empty_deadline = deadline.map_or(own, |d| d.min(own));
        // Whether an avoided worker skipped last round is due to be asked
        // (no release here woke the wait for it).
        let mut avoided_due = false;
        // Workers this request challenged in the background.
        let mut challenged: std::collections::HashSet<String> = std::collections::HashSet::new();
        loop {
            let mut skipped_avoided = false;
            // Whether a worker in the table was left out as excluded: then
            // the table is not "empty" -- the caller has its cause.
            let mut excluded_any = false;
            let notified = self.changed.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();

            self.expire_stale();
            let peers = self.snapshot();
            let n = peers.len();
            let start = self.rr.fetch_add(1, Ordering::Relaxed);
            let mut busy = false;
            let mut last_err = None;
            // Whether a worker failed verification in THIS round, or is
            // backing off from a refusal (rather than only from a transient
            // failure, which is worth waiting out).
            let mut failed_now = false;
            // The earliest moment a backed-off seed may be tried again.
            let mut next_retry: Option<Instant> = None;
            let now = Instant::now();
            // Round-robin, verified workers first: an unverified one (a seed
            // not yet challenged) costs a Hello round trip -- up to
            // VERIFY_TIMEOUT for one that never answers -- which must not
            // delay a request while a verified worker is free.
            // (Two passes over the round-robin order: no per-request sort.)
            let ring = || (0..n).map(|i| &peers[(start + i) % n]);
            let avoided = |p: &&Arc<PeerEntry>| avoid.contains(&p.address);
            let order = ring()
                .filter(|p| !avoided(p) && p.is_verified())
                .chain(ring().filter(|p| !avoided(p) && !p.is_verified()))
                .chain(ring().filter(avoided));
            for peer in order {
                if exclude.contains(&peer.address) {
                    excluded_any = true;
                    continue;
                }
                // An avoided worker (it refused this request) only when no
                // other is merely occupied here -- leased, or being verified
                // -- which the request waits for instead.
                if busy && avoid.contains(&peer.address) && !avoided_due {
                    skipped_avoided = true;
                    continue;
                }
                if let Some((until, reason, transient)) = peer.backing_off(now) {
                    next_retry = Some(next_retry.map_or(until, |t| t.min(until)));
                    // A challenge THIS request started that failed is its
                    // failure now (as when it verified inline), transient or
                    // not -- not something to wait out.
                    failed_now |= !transient || challenged.contains(&peer.address);
                    last_err = Some(ClusterError::Unauthenticated {
                        addr: peer.address.clone(),
                        reason,
                    });
                    continue;
                }
                // Not verified yet: challenged in the BACKGROUND (all such
                // workers at once), never inline -- one that does not answer
                // must not cost this request its VERIFY_TIMEOUT, one after
                // another. The request waits for a slot like any other: the
                // challenge's end (passed or failed) wakes it.
                if !peer.is_verified() {
                    self.verify_in_background(peer);
                    challenged.insert(peer.address.clone());
                    busy = true;
                    continue;
                }
                let Ok(permit) = peer.slot().try_acquire_owned() else {
                    busy = true;
                    continue;
                };
                let lease = Lease {
                    peer: peer.clone(),
                    membership: self.clone(),
                    permit: Some(permit),
                };
                // Unverified workers passed over for this one are challenged
                // in the background, so they join the rotation (and a seed
                // duplicating a joined worker is merged) without delaying
                // any request.
                for other in &peers {
                    if !other.is_verified() && other.backing_off(now).is_none() {
                        self.verify_in_background(other);
                    }
                }
                return Ok(lease);
            }
            if busy {
                // Wake on a freed slot or a membership change -- or when a
                // backed-off seed becomes eligible, since its expiry wakes
                // nobody.
                // A skipped avoided worker frees on ANOTHER gateway's
                // schedule (no release here wakes us): it is asked again
                // after AVOIDED_RECHECK even while the others stay leased.
                let wake = next_retry.map(tokio::time::Instant::from_std);
                let recheck =
                    skipped_avoided.then(|| tokio::time::Instant::now() + AVOIDED_RECHECK);
                let until = earliest(earliest(wake, recheck), deadline);
                let woken = match until {
                    Some(t) => tokio::time::timeout_at(t, notified).await.is_ok(),
                    None => {
                        notified.await;
                        true
                    }
                };
                // Not woken by a release: the avoided worker's turn.
                avoided_due = skipped_avoided && !woken;
                if deadline.is_some_and(|d| tokio::time::Instant::now() >= d) {
                    return Err(ClusterError::NoPeers(
                        "no worker became free within the request's wait budget".into(),
                    ));
                }
                continue;
            }
            if let Some(e) = last_err {
                // Every worker is only backing off from an earlier TRANSIENT
                // failure (one still loading timed out, say): wait for the
                // first to become eligible -- within the same budget an
                // empty table gets -- rather than failing every request at
                // once. A refusal (wrong secret) fails at once.
                if !failed_now
                    && let Some(t) = next_retry
                    && tokio::time::Instant::now() < empty_deadline
                {
                    let until = tokio::time::Instant::from_std(t).min(empty_deadline);
                    let _ = tokio::time::timeout_at(until, notified).await;
                    continue;
                }
                return Err(e);
            }
            // Every worker left is one the caller excluded (it refused the
            // request already): said at once, not waited out as an empty
            // table -- the caller names the cause.
            if excluded_any {
                return Err(ClusterError::NoPeers(
                    "every worker left refused this request".into(),
                ));
            }
            // Empty table: wait for a join (or a seed added by an embedder).
            if tokio::time::timeout_at(empty_deadline, notified)
                .await
                .is_err()
            {
                return Err(ClusterError::NoPeers(format!(
                    "no worker joined within {:?}; start a worker with the \
                     cluster secret, or list one with --cluster-seed",
                    self.empty_wait
                )));
            }
        }
    }
}

/// Whether `bound` (the worker's own view of the connection) is one of the
/// socket addresses `dialed` resolves to.
///
/// A joined worker is always dialed at an IP literal (the Join handler
/// resolves any host name once), so no lookup happens and a re-resolving
/// name cannot point the check somewhere else. Only operator-configured seed
/// host names are looked up here, under the operator's own DNS.
async fn dialed_matches(dialed: &str, bound: &str) -> bool {
    let Ok(bound) = bound.parse::<SocketAddr>() else {
        return false;
    };
    // The shared resolution (http:// stripped, other schemes kept -- and so
    // unresolvable --, IPv4-mapped unmapped, bounded wait).
    crate::distributed::discovery::resolve_all(dialed)
        .await
        .into_iter()
        .any(|a| crate::distributed::transport::same_endpoint(a, bound))
}

pub(crate) use crate::distributed::transport::canonical_ip;

/// A protocol-faithful fake worker for membership and discovery tests: it
/// signs `Hello` like the real one and checks sessions on `Generate`, without
/// loading a model.
#[cfg(test)]
pub(crate) mod test_support {
    use std::time::Duration;

    use tonic::{Request, Response, Status};

    use crate::cluster::auth;
    use crate::cluster::config::Secret;
    use crate::cluster::proto;
    use crate::cluster::proto::peer_server::{Peer, PeerServer};

    pub(crate) struct FakeWorker {
        pub secret: Secret,
        pub uuid: String,
        /// The cluster its `Hello` proves.
        pub cluster: String,
        /// Report this bound address instead of the real one (a relay).
        pub bound_override: Option<String>,
        /// How long a generation holds the worker.
        pub busy: Duration,
        /// `Hello` calls answered.
        pub hellos: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        /// How long `Hello` takes to answer.
        pub hello_delay: Duration,
        /// `Generate` calls to refuse as busy (with the busy marker) first.
        pub busy_refusals: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        /// `Generate` calls to refuse with an UNMARKED `ResourceExhausted`
        /// (what tonic reports for an over-size message).
        pub plain_exhausted: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        /// `Generate` calls to refuse as a STALE session (its clock off).
        pub stale_refusals: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }

    impl FakeWorker {
        pub(crate) fn new(secret: Secret, uuid: &str) -> Self {
            Self {
                secret,
                uuid: uuid.to_string(),
                cluster: crate::cluster::config::DEFAULT_DISCOVERY_NAME.to_string(),
                bound_override: None,
                busy: Duration::ZERO,
                hellos: Default::default(),
                hello_delay: Duration::ZERO,
                busy_refusals: Default::default(),
                plain_exhausted: Default::default(),
                stale_refusals: Default::default(),
            }
        }
    }

    type Chunks = futures::stream::Iter<std::vec::IntoIter<Result<proto::TokenChunk, Status>>>;

    #[tonic::async_trait]
    impl Peer for FakeWorker {
        type GenerateStream = Chunks;

        async fn hello(
            &self,
            request: Request<proto::HelloRequest>,
        ) -> Result<Response<proto::HelloResponse>, Status> {
            self.hellos
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            tokio::time::sleep(self.hello_delay).await;
            let bound = match &self.bound_override {
                Some(b) => b.clone(),
                None => request
                    .local_addr()
                    .map(|a| crate::distributed::transport::canonical_socket(a).to_string())
                    .unwrap_or_default(),
            };
            let req = request.into_inner();
            let server_nonce = auth::nonce();
            let version = crate::cluster::PEER_PROTOCOL_VERSION;
            let proof = auth::hello_proof(
                &self.secret,
                &auth::HelloTranscript {
                    client_nonce: &req.client_nonce,
                    server_nonce: &server_nonce,
                    instance_uuid: &self.uuid,
                    version,
                    role: "replica",
                    bound_address: &bound,
                    cluster: &self.cluster,
                },
            );
            Ok(Response::new(proto::HelloResponse {
                peer_protocol_version: version,
                server_nonce: server_nonce.to_vec(),
                instance_uuid: self.uuid.clone(),
                role: "replica".into(),
                model: "fake".into(),
                layers: "all".into(),
                context_window: 64,
                max_inflight: 1,
                proof: proof.to_vec(),
                bound_address: bound,
                cluster: self.cluster.clone(),
            }))
        }

        async fn generate(
            &self,
            request: Request<proto::GenerateRequest>,
        ) -> Result<Response<Self::GenerateStream>, Status> {
            let token = request
                .metadata()
                .get(auth::SESSION_METADATA)
                .and_then(|v| v.to_str().ok())
                .unwrap_or_default();
            if !auth::session_is_valid(&self.secret, &self.uuid, &self.cluster, "Generate", token) {
                return Err(Status::unauthenticated("bad session"));
            }
            let take = |n: &std::sync::atomic::AtomicUsize| {
                n.try_update(
                    std::sync::atomic::Ordering::SeqCst,
                    std::sync::atomic::Ordering::SeqCst,
                    |n| n.checked_sub(1),
                )
                .is_ok()
            };
            if take(&self.plain_exhausted) {
                return Err(Status::resource_exhausted("message too large"));
            }
            if take(&self.stale_refusals) {
                return Err(crate::distributed::shard_auth::session_refusal(
                    crate::distributed::shard_auth::SessionError::Stale,
                    auth::STALE_PEER_SESSION.to_string(),
                ));
            }
            if take(&self.busy_refusals) {
                let mut busy = Status::resource_exhausted("busy");
                busy.metadata_mut().insert(
                    crate::cluster::worker::WORKER_BUSY_METADATA,
                    tonic::metadata::MetadataValue::from_static("1"),
                );
                return Err(busy);
            }
            tokio::time::sleep(self.busy).await;
            Ok(Response::new(futures::stream::iter(vec![Ok(
                proto::TokenChunk {
                    token_id: 0,
                    done: true,
                    stop_reason: "stop".into(),
                },
            )])))
        }

        async fn forward(
            &self,
            _request: Request<crate::cluster::distributed::ForwardRequest>,
        ) -> Result<Response<crate::cluster::distributed::ForwardResponse>, Status> {
            Err(Status::unimplemented("forward"))
        }

        async fn configure(
            &self,
            _request: Request<crate::cluster::distributed::ConfigureRequest>,
        ) -> Result<Response<crate::cluster::distributed::ConfigureResponse>, Status> {
            Err(Status::unimplemented("configure"))
        }

        async fn status(
            &self,
            _request: Request<proto::StatusRequest>,
        ) -> Result<Response<proto::StatusResponse>, Status> {
            Ok(Response::new(proto::StatusResponse::default()))
        }
    }

    /// Serve `worker` on an ephemeral loopback port; returns `ip:port`.
    pub(crate) async fn spawn(worker: FakeWorker) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            crate::distributed::transport::server()
                .add_service(PeerServer::new(worker))
                .serve_with_incoming(crate::distributed::transport::incoming(listener))
                .await
                .unwrap();
        });
        addr.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::{FakeWorker, spawn};
    use super::*;
    use crate::cluster::config::test_secret;

    const LOCAL: IpAddr = IpAddr::V4(std::net::Ipv4Addr::LOCALHOST);

    fn seeded(addrs: &[&str], verify_address: bool) -> Arc<Membership> {
        let m = Membership::new(test_secret(), verify_address);
        for a in addrs {
            m.add_seed(PeerEntry::connect(a, Origin::Seed).unwrap());
        }
        m
    }

    #[tokio::test]
    async fn a_worker_holding_the_secret_verifies() {
        let addr = spawn(FakeWorker::new(test_secret(), "w-1")).await;
        let m = seeded(&[], true);
        let entry = PeerEntry::connect_joined(&addr, LOCAL, None).unwrap();
        assert_eq!(m.verify(&entry).await.unwrap(), "w-1");
        // The minted session is accepted by the worker.
        entry
            .transport
            .generate(Default::default())
            .await
            .expect("a verified peer accepts Generate");
    }

    #[tokio::test]
    async fn a_worker_with_another_secret_is_refused() {
        let other = Secret::from_bytes(b"some-other-cluster-secret".to_vec());
        let addr = spawn(FakeWorker::new(other, "w-1")).await;
        let m = seeded(&[], true);
        let entry = PeerEntry::connect_joined(&addr, LOCAL, None).unwrap();
        match m.verify(&entry).await {
            Err(ClusterError::Unauthenticated { reason, .. }) => {
                assert!(reason.contains("secret"), "{reason}")
            }
            other => panic!("expected an authentication failure, got {other:?}"),
        }
        // And without a session the worker refuses work.
        match entry.transport.generate(Default::default()).await {
            Err(ClusterError::Status(s)) => assert_eq!(s.code(), tonic::Code::Unauthenticated),
            other => panic!("expected Unauthenticated, got {other:?}"),
        }
    }

    /// A worker of another cluster sharing the secret (a mis-listed seed) is
    /// refused: its `Hello` proves ITS cluster name.
    #[tokio::test]
    async fn a_worker_of_another_cluster_is_refused_even_as_a_seed() {
        let mut prod = FakeWorker::new(test_secret(), "w-p");
        prod.cluster = "prod".into();
        let addr = spawn(prod).await;
        let entry = PeerEntry::connect(&addr, Origin::Seed).unwrap();
        match seeded(&[], true).verify(&entry).await {
            Err(ClusterError::Unauthenticated { reason, .. }) => {
                assert!(reason.contains("prod"), "{reason}")
            }
            other => panic!("expected a cluster refusal, got {other:?}"),
        }
        // A worker claiming the right name with a proof for another one.
        let mut liar = FakeWorker::new(test_secret(), "w-l");
        liar.cluster = "prod".into();
        let m = Membership::new_in("prod", test_secret(), true);
        let addr = spawn(liar).await;
        let entry = PeerEntry::connect(&addr, Origin::Seed).unwrap();
        assert_eq!(m.verify(&entry).await.unwrap(), "w-l");
    }

    /// A seed that never answers Hello does not delay requests while a
    /// verified worker is free: verified workers are tried first.
    #[tokio::test]
    async fn a_silent_seed_does_not_delay_a_free_verified_worker() {
        let good = spawn(FakeWorker::new(test_secret(), "w-good")).await;
        let mut slow = FakeWorker::new(test_secret(), "w-slow");
        slow.hello_delay = Duration::from_secs(30);
        let slow = spawn(slow).await;
        let m = seeded(&[&good], true);
        drop(m.acquire().await.unwrap()); // verify the good one
        m.add_seed(PeerEntry::connect(&slow, Origin::Seed).unwrap());
        for _ in 0..4 {
            let started = std::time::Instant::now();
            let lease = m.acquire().await.unwrap();
            assert_eq!(lease.peer.address, good);
            assert!(
                started.elapsed() < Duration::from_secs(2),
                "{:?}",
                started.elapsed()
            );
        }
    }

    /// A free verified worker other than the busy one is seen (so a busy
    /// refusal is retried at once on it); the busy one alone is not.
    #[tokio::test]
    async fn an_idle_other_worker_is_seen() {
        let a = spawn(FakeWorker::new(test_secret(), "w-a")).await;
        let b = spawn(FakeWorker::new(test_secret(), "w-b")).await;
        let m = seeded(&[&a, &b], true);
        // Free seeds not yet verified are challenged in the background (a
        // challenge is never paid inside a request).
        m.challenge_free_unverified(&std::collections::HashSet::new());
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while !m.snapshot().iter().all(|p| p.is_verified()) {
            assert!(std::time::Instant::now() < deadline, "never verified");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let l1 = m.acquire().await.unwrap();
        let l2 = m.acquire().await.unwrap();
        let (first, second) = (l1.peer.address.clone(), l2.peer.address.clone());
        drop(l2);
        drop(l1);
        let busy = |names: &[&String]| names.iter().map(|n| (*n).clone()).collect();
        // Who could still serve a request that some refused: any worker not
        // among them (and not backing off), leased here or not.
        assert!(m.any_usable_outside(&[&busy(&[&first])]));
        assert!(!m.any_usable_outside(&[&busy(&[&first]), &busy(&[&second])]));
        // A worker that refused as busy is tried last: the other is taken,
        // whatever the round-robin cursor says.
        for _ in 0..4 {
            let lease = m
                .acquire_until(None, &busy(&[&first]), &std::collections::HashSet::new())
                .await
                .unwrap();
            assert_eq!(lease.peer.address, second);
        }
    }

    /// Seeds not verified yet are challenged together in the background:
    /// silent ones (their Hello never answers) do not each cost the first
    /// request its VERIFY_TIMEOUT before the healthy one serves it.
    #[tokio::test]
    async fn silent_seeds_do_not_delay_a_healthy_one() {
        let mut silent_a = FakeWorker::new(test_secret(), "w-silent-a");
        silent_a.hello_delay = Duration::from_secs(60);
        let mut silent_b = FakeWorker::new(test_secret(), "w-silent-b");
        silent_b.hello_delay = Duration::from_secs(60);
        let a = spawn(silent_a).await;
        let b = spawn(silent_b).await;
        let healthy = spawn(FakeWorker::new(test_secret(), "w-ok")).await;
        let m = seeded(&[&a, &b, &healthy], true);
        let started = std::time::Instant::now();
        let lease = tokio::time::timeout(Duration::from_secs(5), m.acquire())
            .await
            .expect("served before any silent seed's challenge times out")
            .unwrap();
        assert_eq!(lease.peer.address, healthy);
        assert!(started.elapsed() < Duration::from_secs(5));
    }

    /// A table whose every worker the caller excluded (they refused its
    /// request) is no empty table: the acquire fails at once, not after the
    /// empty-table wait.
    #[tokio::test]
    async fn an_all_excluded_table_fails_at_once() {
        let addr = spawn(FakeWorker::new(test_secret(), "w-1")).await;
        let m = seeded(&[&addr], true);
        drop(m.acquire().await.unwrap());
        let started = std::time::Instant::now();
        let excluded: std::collections::HashSet<String> = [addr.clone()].into();
        assert!(
            m.acquire_until(None, &std::collections::HashSet::new(), &excluded)
                .await
                .is_err()
        );
        assert!(started.elapsed() < Duration::from_secs(1));
    }

    /// A bounded acquire gives up at its deadline while the only worker is
    /// busy, rather than queueing for as long as the lease is held.
    #[tokio::test]
    async fn a_bounded_acquire_gives_up_at_its_deadline() {
        let addr = spawn(FakeWorker::new(test_secret(), "w-1")).await;
        let m = seeded(&[&addr], true);
        let held = m.acquire().await.unwrap();
        let deadline = tokio::time::Instant::now() + Duration::from_millis(300);
        match m
            .acquire_until(
                Some(deadline),
                &std::collections::HashSet::new(),
                &std::collections::HashSet::new(),
            )
            .await
        {
            Err(ClusterError::NoPeers(_)) => {}
            other => panic!("expected NoPeers at the deadline, got {other:?}"),
        }
        assert!(tokio::time::Instant::now() >= deadline);
        drop(held);
    }

    /// Requests that find every worker only backing off from an earlier
    /// failure wait (within the empty-table budget) instead of failing at once.
    #[tokio::test]
    async fn a_backed_off_seed_is_waited_for_not_failed_at_once() {
        let m = Membership::with_empty_wait(test_secret(), Duration::from_millis(400));
        m.add_seed(PeerEntry::connect("127.0.0.1:1", Origin::Seed).unwrap());
        assert!(m.acquire().await.is_err(), "the first Hello fails");
        let started = std::time::Instant::now();
        assert!(m.acquire().await.is_err());
        assert!(
            started.elapsed() >= Duration::from_millis(350),
            "waited for the back-off instead of failing at once ({:?})",
            started.elapsed()
        );
    }

    /// A host that forwards our `Hello` to a real worker gets back a proof
    /// naming that worker's address, not the one we dialed.
    #[tokio::test]
    async fn a_relayed_hello_is_refused_unless_address_checks_are_off() {
        let mut relay = FakeWorker::new(test_secret(), "w-1");
        relay.bound_override = Some("10.9.9.9:50060".into());
        let addr = spawn(relay).await;
        let entry = PeerEntry::connect_joined(&addr, LOCAL, None).unwrap();
        match seeded(&[], true).verify(&entry).await {
            Err(ClusterError::Unauthenticated { reason, .. }) => {
                assert!(reason.contains("10.9.9.9"), "{reason}")
            }
            other => panic!("expected a relay refusal, got {other:?}"),
        }
        assert_eq!(seeded(&[], false).verify(&entry).await.unwrap(), "w-1");
    }

    /// Each worker has its own slot: two workers serve two requests at once,
    /// and a third request waits for one of them.
    #[tokio::test]
    async fn requests_spread_across_workers_and_wait_only_when_all_are_busy() {
        let a = spawn(FakeWorker::new(test_secret(), "w-a")).await;
        let b = spawn(FakeWorker::new(test_secret(), "w-b")).await;
        let m = seeded(&[&a, &b], true);
        let first = m.acquire().await.unwrap();
        let second = m.acquire().await.unwrap();
        assert_ne!(first.peer.address, second.peer.address);

        let waiter = {
            let m = m.clone();
            tokio::spawn(async move { m.acquire().await.map(|l| l.peer.address.clone()) })
        };
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(!waiter.is_finished(), "a third request must wait");
        let freed = first.peer.address.clone();
        drop(first);
        let got = tokio::time::timeout(Duration::from_secs(5), waiter)
            .await
            .expect("freeing a worker must wake the waiter")
            .unwrap()
            .unwrap();
        assert_eq!(got, freed);
        drop(second);
    }

    /// A seed that fails verification is skipped for one that passes.
    #[tokio::test]
    async fn a_failing_seed_is_skipped() {
        let bad = spawn(FakeWorker::new(
            Secret::from_bytes(b"some-other-cluster-secret".to_vec()),
            "w-bad",
        ))
        .await;
        let good = spawn(FakeWorker::new(test_secret(), "w-good")).await;
        let m = seeded(&[&bad, &good], true);
        for _ in 0..3 {
            let lease = m.acquire().await.unwrap();
            assert_eq!(lease.peer.address, good);
        }
        assert_eq!(m.len(), 2, "seeds stay in the table");
    }

    #[tokio::test]
    async fn every_seed_failing_returns_the_failure() {
        let m = seeded(&["127.0.0.1:1"], true);
        assert!(m.acquire().await.is_err());
    }

    #[tokio::test]
    async fn an_empty_table_waits_then_reports_no_workers() {
        let m = Membership::with_empty_wait(test_secret(), Duration::from_millis(100));
        match m.acquire().await {
            Err(ClusterError::NoPeers(_)) => {}
            other => panic!("expected NoPeers, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn a_worker_admitted_while_waiting_is_used() {
        let m = seeded(&[], true);
        let waiter = {
            let m = m.clone();
            tokio::spawn(async move { m.acquire().await.map(|l| l.peer.address.clone()) })
        };
        let addr = spawn(FakeWorker::new(test_secret(), "w-1")).await;
        let entry = PeerEntry::connect_joined(&addr, LOCAL, None).unwrap();
        m.verify(&entry).await.unwrap();
        m.admit(entry);
        let got = tokio::time::timeout(Duration::from_secs(5), waiter)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(got, addr);
    }

    #[tokio::test]
    async fn a_restarted_worker_replaces_its_old_entry() {
        let m = seeded(&[], true);
        let addr = spawn(FakeWorker::new(test_secret(), "w-1")).await;
        for _ in 0..2 {
            let entry = PeerEntry::connect_joined(&addr, LOCAL, None).unwrap();
            m.verify(&entry).await.unwrap();
            m.admit(entry);
        }
        assert_eq!(m.len(), 1);
        assert!(m.refresh(Some(&addr), None, "w-1", LOCAL));
        assert!(!m.refresh(Some(&addr), None, "w-2", LOCAL));
        // Re-joins are authenticated, so the worker may arrive from another
        // interface; ownership follows it.
        assert!(m.refresh(Some(&addr), None, "w-1", "10.0.0.9".parse().unwrap()));
        assert!(!m.refresh(None, None, "w-1", LOCAL));
    }

    /// A joined member that advertised a host name is refreshed only while
    /// that name still resolves to the address its entry dials; one whose
    /// name points elsewhere now is not (it is verified and admitted there),
    /// and one whose name did not resolve right now is matched by the name.
    #[tokio::test]
    async fn a_named_member_is_refreshed_only_at_its_address() {
        let addr = spawn(FakeWorker::new(test_secret(), "w-1")).await;
        let m = seeded(&[], true);
        let port = addr.rsplit_once(':').unwrap().1;
        let named = format!("w1.lab:{port}");
        let entry = PeerEntry::connect_joined(&addr, LOCAL, Some(named.clone())).unwrap();
        m.verify(&entry).await.unwrap();
        m.admit(entry);
        assert!(m.refresh(Some(&addr), Some(&named), "w-1", LOCAL));
        assert!(
            !m.refresh(Some("10.9.9.9:1"), Some(&named), "w-1", LOCAL),
            "its name resolves elsewhere now"
        );
        assert!(
            m.refresh(None, Some(&named), "w-1", LOCAL),
            "not resolved right now"
        );
    }

    /// A seed configured by host NAME is refreshed by its worker's re-joins
    /// under that name (no literal address), not verified afresh each time.
    #[tokio::test]
    async fn a_seed_named_by_host_is_refreshed_by_its_rejoins() {
        let addr = spawn(FakeWorker::new(test_secret(), "w-1")).await;
        let port = addr.rsplit_once(':').unwrap().1;
        let named = format!("localhost:{port}");
        let m = seeded(&[&named], true);
        drop(m.acquire().await.unwrap());
        assert!(m.refresh(None, Some(&named), "w-1", LOCAL));
        assert!(m.refresh(None, Some(&named.to_uppercase()), "w-1", LOCAL));
        assert!(!m.refresh(None, Some("other.lan:1"), "w-1", LOCAL));
    }

    #[tokio::test]
    async fn a_dialed_address_matches_its_own_bound_address_only() {
        assert!(dialed_matches("127.0.0.1:5000", "127.0.0.1:5000").await);
        assert!(dialed_matches("http://127.0.0.1:5000", "127.0.0.1:5000").await);
        assert!(dialed_matches("127.0.0.1:5000", "[::ffff:127.0.0.1]:5000").await);
        assert!(!dialed_matches("127.0.0.1:5000", "127.0.0.1:5001").await);
        assert!(!dialed_matches("127.0.0.1:5000", "10.0.0.1:5000").await);
        assert!(!dialed_matches("127.0.0.1:5000", "").await);
        // A link-local worker reports ITS interface's scope id.
        assert!(crate::distributed::transport::same_endpoint(
            "[fe80::1%7]:5000".parse().unwrap(),
            "[fe80::1%2]:5000".parse().unwrap()
        ));
    }

    /// A seed failing verification while the other worker is busy must not
    /// make waiters spin re-challenging it: it backs off instead.
    #[tokio::test]
    async fn a_failing_seed_backs_off_while_others_are_busy() {
        let bad = FakeWorker::new(
            Secret::from_bytes(b"some-other-cluster-secret".to_vec()),
            "w-bad",
        );
        let hellos = bad.hellos.clone();
        let bad = spawn(bad).await;
        let good = spawn(FakeWorker::new(test_secret(), "w-good")).await;
        let m = seeded(&[&good, &bad], true);
        // Hold the good worker; the next request can only wait.
        let held = loop {
            let lease = m.acquire().await.unwrap();
            if lease.peer.address == good {
                break lease;
            }
        };
        let waiter = {
            let m = m.clone();
            tokio::spawn(async move { m.acquire().await.map(|l| l.peer.address.clone()) })
        };
        tokio::time::sleep(Duration::from_millis(500)).await;
        assert!(!waiter.is_finished());
        assert!(
            hellos.load(std::sync::atomic::Ordering::Relaxed) <= 2,
            "a failing seed must be challenged at most once per back-off window, got {}",
            hellos.load(std::sync::atomic::Ordering::Relaxed)
        );
        drop(held);
        let got = tokio::time::timeout(Duration::from_secs(5), waiter)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(got, good);
    }

    /// A worker both seeded (under another spelling) and joined keeps one
    /// entry, so it is never sent two concurrent generations.
    #[tokio::test]
    async fn a_seeded_worker_that_also_joins_keeps_one_entry() {
        let addr = spawn(FakeWorker::new(test_secret(), "w-1")).await;
        let spelled = format!("http://{addr}");
        let m = seeded(&[&spelled], true);
        // The seed verifies first, then the worker joins.
        drop(m.acquire().await.unwrap());
        let joined = PeerEntry::connect_joined(&addr, LOCAL, None).unwrap();
        m.verify(&joined).await.unwrap();
        m.admit(joined);
        assert_eq!(m.len(), 1);

        // The other order: joined first, then the seed verifies.
        let m = seeded(&[&spelled], true);
        let joined = PeerEntry::connect_joined(&addr, LOCAL, None).unwrap();
        m.verify(&joined).await.unwrap();
        m.admit(joined);
        assert_eq!(m.len(), 2);
        // The seed is challenged in the background (verified workers are
        // leased first), and its verification drops the joined duplicate.
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        loop {
            let lease = m.acquire().await.unwrap();
            if lease.peer.address == spelled {
                break;
            }
            drop(lease);
            assert!(
                std::time::Instant::now() < deadline,
                "the seed never took over"
            );
            // A real request yields on I/O; let the background check run.
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(
            m.len(),
            1,
            "the joined duplicate of a verified seed is dropped"
        );
    }

    /// Absorbed into a seed whose own slot is ALSO leased, a joined worker
    /// mid-generation stays in the table (a duplicate holding the in-use
    /// slot) rather than its slot going untracked.
    #[tokio::test]
    async fn an_absorbed_worker_stays_tracked_while_its_seed_is_leased() {
        let addr = spawn(FakeWorker::new(test_secret(), "w-1")).await;
        let spelled = format!("http://{addr}");
        let m = seeded(&[&spelled], true);
        let joined = PeerEntry::connect_joined(&addr, LOCAL, None).unwrap();
        m.verify(&joined).await.unwrap();
        m.admit(Arc::clone(&joined));
        // Generating under the joined entry (its slot held directly: no
        // acquire, which would also start the seed's background challenge).
        let in_use = joined.slot();
        let generating = Arc::clone(&in_use).try_acquire_owned().unwrap();
        let seed = m
            .snapshot()
            .into_iter()
            .find(|p| p.address == spelled)
            .unwrap();
        m.verify(&seed).await.unwrap();
        // The seed's own slot is leased too (the background challenge the
        // first acquire started, or a request): taken once it is free.
        let seed_permit = tokio::time::timeout(Duration::from_secs(5), seed.slot().acquire_owned())
            .await
            .unwrap()
            .unwrap();
        let port = addr.rsplit_once(':').unwrap().1;
        let again = PeerEntry::connect_joined(&format!("localhost:{port}"), LOCAL, None).unwrap();
        m.verify(&again).await.unwrap();
        m.admit(again);
        assert!(
            m.snapshot().iter().any(|p| Arc::ptr_eq(&p.slot(), &in_use)),
            "the in-use slot is still in the table"
        );
        drop(seed_permit);
        drop(generating);
    }

    /// A seed that verifies as a worker already generating under a joined
    /// entry is not leased for a second generation: it takes over that
    /// entry's slot, and is leased once that generation ends.
    #[tokio::test]
    async fn a_seed_duplicating_a_busy_joined_worker_is_not_leased_twice() {
        let addr = spawn(FakeWorker::new(test_secret(), "w-1")).await;
        let spelled = format!("http://{addr}");
        let m = seeded(&[&spelled], true);
        let joined = PeerEntry::connect_joined(&addr, LOCAL, None).unwrap();
        m.verify(&joined).await.unwrap();
        m.admit(joined);
        let generating = m.acquire().await.unwrap();
        assert_eq!(generating.peer.address, addr);
        // Another request: only the (unverified) seed is free; verifying it
        // finds the worker busy.
        let deadline = tokio::time::Instant::now() + Duration::from_millis(500);
        let second = m
            .acquire_until(
                Some(deadline),
                &std::collections::HashSet::new(),
                &std::collections::HashSet::new(),
            )
            .await;
        assert!(second.is_err(), "leased the busy worker a second time");
        assert_eq!(m.len(), 1, "one entry for the worker");
        drop(generating);
        let next = m.acquire().await.unwrap();
        assert_eq!(next.peer.address, spelled);
    }

    /// A joined worker mid-generation that re-joins and is absorbed into its
    /// seed hands the seed its in-use slot: the gateway does not lease the
    /// worker a second time under the seed.
    #[tokio::test]
    async fn an_absorbed_worker_keeps_its_slot_in_use() {
        let addr = spawn(FakeWorker::new(test_secret(), "w-1")).await;
        let spelled = format!("http://{addr}");
        let m = seeded(&[&spelled], true);
        let joined = PeerEntry::connect_joined(&addr, LOCAL, None).unwrap();
        m.verify(&joined).await.unwrap();
        m.admit(joined);
        // The joined entry (the only verified one) is leased: generating.
        let lease = m.acquire().await.unwrap();
        assert_eq!(lease.peer.address, addr);
        let seed = m
            .snapshot()
            .into_iter()
            .find(|p| p.address == spelled)
            .unwrap();
        m.verify(&seed).await.unwrap();
        // It re-joins under another address (a fresh entry): absorbed into
        // the verified seed.
        let port = addr.rsplit_once(':').unwrap().1;
        let again = PeerEntry::connect_joined(&format!("localhost:{port}"), LOCAL, None).unwrap();
        m.verify(&again).await.unwrap();
        m.admit(again);
        assert_eq!(
            seed.slot().available_permits(),
            0,
            "the seed holds the in-use slot"
        );
        drop(lease);
        assert_eq!(seed.slot().available_permits(), 1);
    }

    /// A request that parks while another is verifying the only seed must
    /// be woken when that verification fails -- not wait forever.
    #[tokio::test]
    async fn a_waiter_is_woken_when_another_callers_verification_fails() {
        let mut bad = FakeWorker::new(
            Secret::from_bytes(b"some-other-cluster-secret".to_vec()),
            "w-bad",
        );
        bad.hello_delay = Duration::from_millis(400);
        let bad = spawn(bad).await;
        let m = seeded(&[&bad], true);
        let first = {
            let m = m.clone();
            tokio::spawn(async move { m.acquire().await.map(|_| ()) })
        };
        tokio::time::sleep(Duration::from_millis(100)).await;
        let second = {
            let m = m.clone();
            tokio::spawn(async move { m.acquire().await.map(|_| ()) })
        };
        for (name, task) in [("first", first), ("second", second)] {
            let out = tokio::time::timeout(Duration::from_secs(5), task)
                .await
                .unwrap_or_else(|_| panic!("the {name} request hung"))
                .unwrap();
            assert!(out.is_err(), "{name}: the only seed cannot verify");
        }
    }

    /// A seed backing off after a failure is usable again as soon as the
    /// worker re-joins and verifies, not after the back-off.
    #[tokio::test]
    async fn a_rejoining_worker_clears_its_seeds_back_off() {
        let addr = spawn(FakeWorker::new(test_secret(), "w-1")).await;
        let m = seeded(&[&addr], true);
        let seed = m.snapshot().pop().unwrap();
        *lock(&seed.backoff) = Some((
            Instant::now() + Duration::from_secs(60),
            "earlier failure".into(),
            false,
        ));
        *lock(&seed.fail_streak) = 3;
        assert!(m.acquire().await.is_err(), "backing off: refused");

        let joined = PeerEntry::connect_joined(&addr, LOCAL, None).unwrap();
        m.verify(&joined).await.unwrap();
        m.admit(joined);
        assert_eq!(m.len(), 1, "the seed keeps the worker's single entry");
        let lease = tokio::time::timeout(Duration::from_secs(5), m.acquire())
            .await
            .expect("no wait for the old back-off")
            .expect("the seed verifies now");
        assert_eq!(lease.peer.address, addr);
    }

    /// A request dropped while it verifies a worker (its client hung up)
    /// must still wake the requests waiting for that worker's slot.
    #[tokio::test]
    async fn a_cancelled_verification_wakes_waiters() {
        let mut slow = FakeWorker::new(test_secret(), "w-1");
        slow.hello_delay = Duration::from_millis(500);
        let addr = spawn(slow).await;
        let m = seeded(&[&addr], true);
        let first = {
            let m = m.clone();
            tokio::spawn(async move { m.acquire().await.map(|_| ()) })
        };
        tokio::time::sleep(Duration::from_millis(100)).await;
        let second = {
            let m = m.clone();
            tokio::spawn(async move { m.acquire().await.map(|l| l.peer.address.clone()) })
        };
        tokio::time::sleep(Duration::from_millis(100)).await;
        first.abort();
        let got = tokio::time::timeout(Duration::from_secs(5), second)
            .await
            .expect("the waiter must be woken when the cancelled check frees the slot")
            .unwrap()
            .unwrap();
        assert_eq!(got, addr);
    }
}
