//! Authenticating the coordinator to a shard's `ShardService`.
//!
//! A shard that JOINS a cluster (over mDNS or by IP) holds the cluster
//! secret and belongs to one root at a time (the root that accepted it). It
//! then refuses every call that changes its state -- `Configure`,
//! `LoadLayers`, `LoadLocal`, `Forward`, `ResetKvCache`, `AllReduce` --
//! unless it carries a session token minted under that secret, for THIS
//! shard process, by THE ROOT THAT HOLDS IT:
//!
//! * [`SHARD_ROOT_METADATA`]: the root's id;
//! * [`SHARD_SESSION_METADATA`]: `hex(window ‖ HMAC(secret, "shard-call" ‖
//!   instance_id ‖ root_id ‖ cluster ‖ method ‖ window))`, `method` being
//!   the gRPC method called (`Forward`, `Configure`, ...) and `window` the
//!   minute it was minted in (u64 LE; see
//!   [`super::secret::TOKEN_WINDOW_MS`]).
//!
//! `AllReduce` is the exception: a tensor-parallel PEER sends it, holding the
//! secret but no root, so any holder of the secret may (any root id in the
//! token, no holder check).
//!
//! `instance_id` is the shard's per-process id (from `Health`), so a
//! restarted shard voids old tokens; `root_id` must be the root the shard's
//! joiner holds right now, so a coordinator the shard has moved away from
//! (it went silent long enough to be let go) can no longer drive it -- two
//! coordinators never configure one shard. `Health` and `GetCapabilities`
//! stay open (they change nothing, and the coordinator needs `Health` to
//! learn the id). A shard started without a secret (listed in a cluster
//! TOML, not joining) checks nothing, as before.
//!
//! The token is a SESSION credential, not a per-call proof: the root mints
//! a fresh one each minute, and a shard accepts one only while its minute
//! lies within the 5-minute clock skew join claims allow (keep the nodes'
//! clocks within 4 minutes) -- at most 5 minutes after it was minted -- and never
//! once the shard restarts or moves to another root. Like
//! the router's session tokens, this is authentication, not
//! confidentiality: the link is plaintext, so a host that can read it could
//! replay a token it captured for those few (at most 6) minutes, for the
//! method it was captured on only (a `Forward` token never configures or
//! loads a shard) -- and could read or
//! alter the hidden states themselves. Run clusters on a trusted
//! interconnect (or a VPN).

use std::sync::Arc;
use std::time::Duration;

use tonic::service::interceptor::InterceptedService;
use tonic::transport::Channel;
use tonic::{Request, Status};

use super::proto::shard_service_client::ShardServiceClient;
use super::proto::{HealthRequest, HealthResponse};
use super::secret::{Secret, TAG_LEN, hex_to_array, tag, tags_match, to_hex};
use super::{DistributedError, DistributedResult};

/// gRPC metadata key carrying the coordinator's session token.
pub const SHARD_SESSION_METADATA: &str = "x-llama-shard-session";

/// gRPC metadata key naming the root the token was minted by.
pub const SHARD_ROOT_METADATA: &str = "x-llama-shard-root";

/// A shard client whose every call carries the session token (if any).
pub type ShardClient = ShardServiceClient<InterceptedService<Channel, ShardAuth>>;

/// The root a joined shard belongs to right now (its joiner's holder), read
/// by the shard's `ShardService` on every guarded call -- and the root it is
/// joining at this moment, if any, so the first call from a root that just
/// accepted it can wait for the acceptance to be recorded while every other
/// root is refused at once.
#[derive(Clone)]
pub struct RootWatch(
    Arc<tokio::sync::watch::Sender<Recorded>>,
    std::time::Instant,
);

impl Default for RootWatch {
    fn default() -> Self {
        Self(Arc::default(), std::time::Instant::now())
    }
}

/// How long the joining root's first call waits for its acceptance to be
/// recorded (see [`RootWatch::wait_allowed`]).
pub const JOINING_WAIT: Duration = Duration::from_secs(5);

/// How long a call waits while the shard has never been held (it is still
/// finding its root).
pub const FIRST_JOIN_WAIT: Duration = Duration::from_secs(30);

/// What a shard's joiner has recorded (see [`RootWatch`]).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Recorded {
    /// The root holding the shard; `None`: no coordinator may drive it.
    pub held: Option<String>,
    /// The root the joiner is joining right now.
    pub joining: Option<String>,
    /// Whether any root has held the shard yet.
    pub ever_held: bool,
}

impl std::fmt::Debug for RootWatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("RootWatch").field(&*self.0.borrow()).finish()
    }
}

impl RootWatch {
    /// The root holding the shard now.
    pub fn held(&self) -> Option<String> {
        self.0.borrow().held.clone()
    }

    /// Record the root holding the shard (and end any join in progress).
    pub fn set_held(&self, root: Option<String>) {
        self.0.send_if_modified(|r| {
            let next = Recorded {
                ever_held: r.ever_held || root.is_some(),
                held: root,
                joining: None,
            };
            let changed = *r != next;
            *r = next;
            changed
        });
    }

    /// Record that the joiner is joining `root` right now.
    pub fn set_joining(&self, root: &str) {
        self.0.send_modify(|r| r.joining = Some(root.to_string()));
    }

    /// How long a call from `root`, refused now because no root holds the
    /// shard, may wait for the joiner: [`JOINING_WAIT`] while `root` is the
    /// one being joined, what is left of [`FIRST_JOIN_WAIT`] since the shard
    /// started while it has never been held (it has not joined anyone yet -- a listed shard that also joins
    /// may be configured first; no stale coordinator exists then), and not
    /// at all once it was held and let go.
    pub fn wait_allowed(&self, root: &str) -> Option<Duration> {
        let r = self.0.borrow();
        // The root being joined waits -- even while the PREVIOUS holder is
        // still recorded (the joiner publishes the switch only once its
        // join ends, and the new root may call before that).
        if r.joining.as_deref() == Some(root) {
            return Some(JOINING_WAIT);
        }
        if r.held.is_some() {
            return None;
        }
        // Never held: calls wait for the first root only within
        // FIRST_JOIN_WAIT of the shard starting (its joiner is still finding
        // it) -- once, not anew on every call of a shard whose root never
        // answers.
        if r.ever_held {
            return None;
        }
        Some(FIRST_JOIN_WAIT.saturating_sub(self.1.elapsed())).filter(|w| !w.is_zero())
    }

    /// Wait (up to `limit`) until some root holds the shard, or it was held
    /// before and `root` is no longer the one being joined: `true` once
    /// `root` holds it.
    pub async fn wait_for(&self, root: &str, limit: Duration) -> bool {
        let mut rx = self.0.subscribe();
        // Once `root` was being joined, that join ending without a holder
        // (it failed) also ends the wait -- even on a never-held shard.
        let mut was_joining = false;
        let decided = rx.wait_for(|r| {
            let joining_root = r.joining.as_deref() == Some(root);
            was_joining |= joining_root;
            // While `root` is being joined, only `root` holding the shard
            // ends the wait (another holder still recorded is the one it
            // replaces).
            r.held.as_deref() == Some(root)
                || (!joining_root && (r.held.is_some() || r.ever_held || was_joining))
        });
        match tokio::time::timeout(limit, decided).await {
            Ok(Ok(r)) => r.held.as_deref() == Some(root),
            _ => false,
        }
    }
}

/// What a coordinator proves to its shards: the cluster secret, and its own
/// root id (the one its shards joined).
#[derive(Clone)]
pub struct ShardCredentials {
    pub secret: Secret,
    pub root_id: String,
    /// Require a shard's proven `bound_address` to be the address dialed
    /// (relay protection; off only with NAT between root and shards --
    /// `[discovery] verify_root_address`).
    pub verify_address: bool,
    /// Addresses of shards that JOINED (and so hold the secret): an endpoint
    /// there that answers `Health` without a proof is refused, as one with
    /// a bad proof is -- it is not the shard that joined (another process
    /// took the port, or a host took the address). Listed shards, which may
    /// run without a secret, are not in it.
    pub must_prove: ProofRequired,
    /// The cluster this root forms: a shard's `Health` proof covers ITS
    /// cluster, so a shard of another cluster sharing the secret does not
    /// prove itself here.
    pub cluster: String,
}

/// Where each joined shard is reached NOW, by the address it was planned
/// at: a member that re-joins from a new address after the cluster formed
/// (a new DHCP lease, another interface) and proves itself there is
/// recorded here by the root's Join service, so the health monitor and
/// fault recovery follow it instead of dialing its old address forever.
/// Shared, like [`ProofRequired`].
#[derive(Debug, Clone, Default)]
pub struct MovedShards(Arc<std::sync::RwLock<Moves>>);

/// See [`MovedShards`].
#[derive(Debug, Default)]
struct Moves {
    /// Planned address -> where that shard is reached now.
    current: std::collections::HashMap<String, String>,
    /// Each moved member (by its identity) -> its planned address: a move
    /// is keyed by WHO moved, never by an address -- another shard may move
    /// into the one this one left.
    planned_of: std::collections::HashMap<String, String>,
}

impl MovedShards {
    /// The address the shard planned at `planned` is reached at now.
    pub fn current(&self, planned: &str) -> String {
        super::read_lock(&self.0)
            .current
            .get(planned)
            .cloned()
            .unwrap_or_else(|| planned.to_string())
    }

    /// The shard `member` (its identity: the same key across its moves),
    /// last reached at `from` -- its planned address on its first move --
    /// is reached at `to` now.
    pub fn record(&self, member: &str, from: &str, to: &str) {
        let mut moves = super::write_lock(&self.0);
        let planned = moves
            .planned_of
            .entry(member.to_string())
            .or_insert_with(|| from.to_string())
            .clone();
        moves.current.insert(planned, to.to_string());
    }

    /// The member `from` is known as `to` now (it restarted and was
    /// re-admitted under its new identity): its planned address goes with
    /// it, so a later move is still recorded against the plan.
    pub fn rekey(&self, from: &str, to: &str) {
        let mut moves = super::write_lock(&self.0);
        if let Some(planned) = moves.planned_of.remove(from) {
            moves.planned_of.insert(to.to_string(), planned);
        }
    }
}

/// The addresses of shards that joined (see
/// [`ShardCredentials::must_prove`]): shared, so a member the root admits
/// later (re-admitted after a restart) is covered by credentials handed out
/// before.
#[derive(Debug, Clone, Default)]
pub struct ProofRequired(Arc<std::sync::RwLock<std::collections::HashSet<String>>>);

impl ProofRequired {
    /// Require a proof from the shard at `address`.
    pub fn insert(&self, address: &str) {
        super::write_lock(&self.0).insert(address.to_string());
    }

    /// Whether the shard at `address` must prove its id.
    pub fn contains(&self, address: &str) -> bool {
        super::read_lock(&self.0).contains(address)
    }
}

impl std::fmt::Debug for ShardCredentials {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ShardCredentials")
            .field("root_id", &self.root_id)
            .finish_non_exhaustive()
    }
}

fn call_tag(
    secret: &Secret,
    instance_id: &str,
    root_id: &str,
    cluster: &str,
    method: &str,
    window: u64,
) -> [u8; TAG_LEN] {
    tag(
        secret,
        "shard-call",
        // The cluster too (as every other tag): a root of ANOTHER cluster
        // sharing the secret mints nothing this shard accepts. And the gRPC
        // method: a token captured off one `Forward` authorizes more
        // `Forward`s, never a `Configure` or a `LoadLocal`.
        &[
            instance_id.as_bytes(),
            root_id.as_bytes(),
            cluster.as_bytes(),
            method.as_bytes(),
            &window.to_le_bytes(),
        ],
    )
}

/// A token's bytes: the window it was minted in (u64 LE), then the tag.
const TOKEN_BYTES: usize = 8 + TAG_LEN;

/// The session token root `root_id` presents to the shard process
/// `instance_id` for calls to gRPC method `method` (e.g. `"Forward"`) in
/// token window `window` (see the module docs).
pub fn shard_token_at(
    secret: &Secret,
    instance_id: &str,
    root_id: &str,
    cluster: &str,
    method: &str,
    window: u64,
) -> String {
    let mut raw = [0u8; TOKEN_BYTES];
    raw[..8].copy_from_slice(&window.to_le_bytes());
    raw[8..].copy_from_slice(&call_tag(
        secret,
        instance_id,
        root_id,
        cluster,
        method,
        window,
    ));
    to_hex(&raw)
}

/// [`shard_token_at`] for the current window.
pub fn shard_token(
    secret: &Secret,
    instance_id: &str,
    root_id: &str,
    cluster: &str,
    method: &str,
) -> String {
    shard_token_at(
        secret,
        instance_id,
        root_id,
        cluster,
        method,
        super::secret::token_window(super::secret::now_ms()),
    )
}

/// How a shard refuses a token minted in a window its clock no longer (or
/// not yet) accepts: the start of the `Unauthenticated` message, so the
/// coordinator can report clock drift as such rather than as a restart.
pub const STALE_SESSION: &str = "the shard session token is not current";

/// How a shard refuses a well-formed token whose tag does not verify (it
/// was minted for an earlier run of this shard, or under another secret):
/// the start of the `Unauthenticated` message.
pub const INVALID_SESSION: &str = "invalid shard session";

/// How a joined shard refuses a call from a root other than the one holding
/// it: the start of the `PermissionDenied` message (the holder's id follows).
pub const HELD_ELSEWHERE: &str = "this shard now belongs to root";

/// How a joined shard refuses calls while no root holds it (it let its root
/// go, or is re-joining): the start of the `PermissionDenied` message.
pub const NOT_HELD: &str = "this shard belongs to no root right now";

/// gRPC metadata key on an `Unauthenticated` session refusal (from a shard
/// or a worker) saying which kind it is -- `stale` or `invalid` -- so the
/// caller tells clock drift from a restart without reading the message.
pub const SESSION_ERROR_METADATA: &str = "x-llama-session-error";

/// Why a session token was refused (see [`SESSION_ERROR_METADATA`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionError {
    /// Genuine, but outside the token windows this clock accepts: the
    /// clocks drifted (or the token was replayed late).
    Stale,
    /// Not minted for this process under this secret (it restarted, or
    /// holds another secret).
    Invalid,
}

impl SessionError {
    fn tag(self) -> &'static str {
        match self {
            Self::Stale => "stale",
            Self::Invalid => "invalid",
        }
    }
}

/// An `Unauthenticated` session refusal of `kind`, marked for the caller.
pub fn session_refusal(kind: SessionError, message: String) -> Status {
    let mut status = Status::unauthenticated(message);
    status.metadata_mut().insert(
        SESSION_ERROR_METADATA,
        tonic::metadata::AsciiMetadataValue::from_static(kind.tag()),
    );
    status
}

/// The operator's message for a STALE session refusal from `peer` (a shard
/// or a worker): one wording everywhere. Tokens are accepted while the start
/// of their minute is within 5 minutes of the receiver's clock, so clocks
/// within 4 minutes always work; this
/// refusal means they are further apart than that.
pub fn clock_drift_message(peer: &str, detail: &str) -> String {
    let agree = super::secret::TOKEN_CLOCK_AGREEMENT.as_secs() / 60;
    format!(
        "{peer} refused this node's session token as not current: the two clocks are more than \
         {agree} minutes apart (they must agree within {agree} minutes); resync them (NTP) \
         ({detail})"
    )
}

/// Whether `status` refused a session as not current (clock drift): the one
/// test every caller makes before saying [`clock_drift_message`].
pub fn is_stale(status: &Status) -> bool {
    session_error(status) == Some(SessionError::Stale)
}

/// The drift message for `peer`, if `status` is a stale-session refusal
/// (see [`is_stale`], [`clock_drift_message`]).
pub fn drift_message(peer: &str, status: &Status) -> Option<String> {
    is_stale(status).then(|| clock_drift_message(peer, status.message()))
}

/// The kind of session refusal `status` is, if it is one.
pub fn session_error(status: &Status) -> Option<SessionError> {
    if status.code() != tonic::Code::Unauthenticated {
        return None;
    }
    match status
        .metadata()
        .get(SESSION_ERROR_METADATA)?
        .to_str()
        .ok()?
    {
        "stale" => Some(SessionError::Stale),
        "invalid" => Some(SessionError::Invalid),
        _ => None,
    }
}

/// A token's window and tag, when it is well formed. On the stack: this
/// runs on every guarded call.
fn parse_token(token: &str) -> Option<(u64, [u8; TAG_LEN])> {
    let raw = hex_to_array::<TOKEN_BYTES>(token)?;
    let (window, tag) = raw.split_at(8);
    Some((
        u64::from_le_bytes(window.try_into().ok()?),
        tag.try_into().ok()?,
    ))
}

/// Whether `token` was minted under `secret` by `root_id` for `instance_id`
/// and calls to `method`, in a window still current on this clock: the
/// same judgement a shard makes (`secret::judge_token`, tag first).
#[cfg(test)]
pub(crate) fn shard_token_valid(
    secret: &Secret,
    instance_id: &str,
    root_id: &str,
    cluster: &str,
    method: &str,
    token: &str,
) -> bool {
    parse_token(token).is_some_and(|(window, received)| {
        let expected = call_tag(secret, instance_id, root_id, cluster, method, window);
        super::secret::judge_token(window, &expected, &received)
            == super::secret::TokenVerdict::Valid
    })
}

/// The tags a shard has VERIFIED from the root holding it, per guarded
/// method and exact window (the two most recent per method), so a guarded
/// call (each `Forward`) compares tokens instead of recomputing an HMAC that
/// changes only once a minute. Only a tag a token matched is stored: a forged
/// token (any window, the holder's name) never verifies, so it never evicts
/// one -- and a root whose clock runs ahead of this shard's, in a window
/// this clock still accepts, is cached all the same. Read-locked on a hit.
#[derive(Default)]
pub struct TagCache(std::sync::RwLock<Vec<CachedTag>>);

/// (method, root, window, tag).
type CachedTag = (&'static str, String, u64, [u8; TAG_LEN]);

/// Verified windows kept per method and caller: the current one and its
/// predecessor (across a boundary, calls carry both).
const TAGS_PER_METHOD: usize = 2;

/// Tags kept in all (tensor-parallel peers are several callers); the oldest
/// goes past it.
const MAX_TAGS: usize = 32;

impl TagCache {
    /// The verified tag for `method` from `root` in `window`, if kept.
    fn lookup(&self, method: &str, root: &str, window: u64) -> Option<[u8; TAG_LEN]> {
        super::read_lock(&self.0)
            .iter()
            .find(|(m, r, w, _)| *m == method && r == root && *w == window)
            .map(|(.., tag)| *tag)
    }

    /// Keep `tag`, which a token from `root` for `method` in `window` just
    /// matched: per method and caller only the most recent windows stay,
    /// and the oldest of all past [`MAX_TAGS`]. (Only VERIFIED tags are ever
    /// stored, so no caller without the secret can evict one.)
    fn store(&self, method: &'static str, root: &str, window: u64, tag: [u8; TAG_LEN]) {
        let mut tags = super::write_lock(&self.0);
        tags.retain(|(m, r, w, _)| !(*m == method && r == root && *w == window));
        tags.push((method, root.to_string(), window, tag));
        let oldest_of = |tags: &[CachedTag], same: &dyn Fn(&CachedTag) -> bool| {
            tags.iter()
                .enumerate()
                .filter(|(_, t)| same(t))
                .min_by_key(|(_, (_, _, w, _))| *w)
                .map(|(i, _)| i)
        };
        let mine = |t: &CachedTag| t.0 == method && t.1 == root;
        while tags.iter().filter(|t| mine(t)).count() > TAGS_PER_METHOD {
            match oldest_of(&tags, &mine) {
                Some(i) => {
                    tags.remove(i);
                }
                None => break,
            }
        }
        while tags.len() > MAX_TAGS {
            match oldest_of(&tags, &|_| true) {
                Some(i) => {
                    tags.remove(i);
                }
                None => break,
            }
        }
    }

    /// The windows kept (tests).
    #[cfg(test)]
    fn windows(&self) -> Vec<u64> {
        super::read_lock(&self.0)
            .iter()
            .map(|(_, _, w, _)| *w)
            .collect()
    }
}

/// The server-side check of a call to gRPC method `method` (e.g.
/// `"Forward"`): `Ok` when this shard needs no token (`secret` is `None`),
/// or the request carries one minted for it, and for that method, by the
/// root `root` says holds it (any root, when there is no `root` to consult).
pub fn authorize<T>(
    secret: Option<&Secret>,
    instance_id: &str,
    cluster: &str,
    method: &'static str,
    root: Option<&RootWatch>,
    request: &Request<T>,
) -> Result<(), Status> {
    authorize_cached(secret, instance_id, cluster, method, root, None, request)
}

/// [`authorize`], with the expected tag kept in `cache` between calls.
pub fn authorize_cached<T>(
    secret: Option<&Secret>,
    instance_id: &str,
    cluster: &str,
    method: &'static str,
    root: Option<&RootWatch>,
    cache: Option<&TagCache>,
    request: &Request<T>,
) -> Result<(), Status> {
    let Some(secret) = secret else {
        return Ok(());
    };
    // Borrowed, not copied: this runs on every guarded call.
    let header = |key: &str| request.metadata().get(key).and_then(|v| v.to_str().ok());
    let (Some(token), Some(caller_root)) =
        (header(SHARD_SESSION_METADATA), header(SHARD_ROOT_METADATA))
    else {
        return Err(Status::unauthenticated(
            "this shard joined with the cluster secret and accepts calls only from the root \
             that holds it (no session token)",
        ));
    };
    let Some((window, received)) = parse_token(token) else {
        return Err(Status::unauthenticated("malformed shard session token"));
    };
    // One read of the holder decides both the cache and the ownership check
    // below (a root change in between cannot split them). Only the holding
    // root's tag, for a window this clock accepts, is cached: calls naming
    // any other root (a moved-away coordinator, or a forger) or another
    // window are computed afresh and never evict it.
    // The borrow is released at once (a root switch must not wait on every
    // in-flight check); only a refusal copies the other holder's id.
    let held = root.map(|r| match r.0.borrow().held.as_deref() {
        Some(h) if h == caller_root => Ok(()),
        Some(h) => Err(Some(h.to_string())),
        None => Err(None),
    });
    let holder = matches!(held, Some(Ok(())));
    // Cached for the holding root -- or, with no holder to consult (a
    // tensor-parallel peer's call), for each caller under its own key.
    let cacheable = holder || held.is_none();
    // The holder's verified tag for this window, if kept (see `TagCache`).
    let cached = cache
        .filter(|_| cacheable)
        .and_then(|c| c.lookup(method, caller_root, window));
    let expected = cached
        .unwrap_or_else(|| call_tag(secret, instance_id, caller_root, cluster, method, window));
    let verdict = super::secret::judge_token(window, &expected, &received);
    // Kept only once a token from the holder VERIFIED against it.
    if cached.is_none()
        && cacheable
        && verdict == super::secret::TokenVerdict::Valid
        && let Some(cache) = cache
    {
        cache.store(method, caller_root, window, expected);
    }
    if verdict == super::secret::TokenVerdict::Invalid {
        return Err(session_refusal(
            SessionError::Invalid,
            format!(
                "{INVALID_SESSION} (a different cluster secret, this shard restarted, or the \
                 token was minted for another call)"
            ),
        ));
    }
    // Genuine but outside its window: the clocks drifted apart (or the token
    // was captured and replayed late).
    if verdict == super::secret::TokenVerdict::Stale {
        return Err(session_refusal(
            SessionError::Stale,
            format!(
                "{STALE_SESSION}: the root's and this shard's clocks must agree within {} minutes",
                super::secret::TOKEN_CLOCK_AGREEMENT.as_secs() / 60
            ),
        ));
    }
    match held {
        None | Some(Ok(())) => Ok(()),
        Some(Err(Some(other))) => Err(Status::permission_denied(format!(
            "{HELD_ELSEWHERE} {other}, not {caller_root}"
        ))),
        Some(Err(None)) => Err(Status::permission_denied(format!(
            "{NOT_HELD} (it is re-joining)"
        ))),
    }
}

/// Attaches the session token (and the root it names) to every call,
/// minting a fresh token each token window.
#[derive(Clone, Default)]
pub struct ShardAuth(Option<Arc<Minter>>);

/// What [`ShardAuth`] mints from, and the token of the current window.
struct Minter {
    secret: Secret,
    instance_id: String,
    root_id: String,
    cluster: String,
    root: tonic::metadata::AsciiMetadataValue,
    /// The current window's token per gRPC method.
    current: super::secret::WindowedCache<String, tonic::metadata::AsciiMetadataValue>,
}

impl Minter {
    /// The token for calls to `method` in the current window, minted once
    /// per window and method.
    fn token(&self, method: &str) -> tonic::metadata::AsciiMetadataValue {
        self.current.token(
            |m| m == method,
            || method.to_string(),
            |window| {
                shard_token_at(
                    &self.secret,
                    &self.instance_id,
                    &self.root_id,
                    &self.cluster,
                    method,
                    window,
                )
            },
        )
    }
}

impl std::fmt::Debug for ShardAuth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("ShardAuth").field(&self.0.is_some()).finish()
    }
}

impl std::fmt::Debug for Connected {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Connected")
            .field("instance_id", &self.health.instance_id)
            .field("proven", &self.proven)
            .finish_non_exhaustive()
    }
}

impl tonic::service::Interceptor for ShardAuth {
    fn call(&mut self, mut request: Request<()>) -> Result<Request<()>, Status> {
        if let Some(minter) = &self.0 {
            // The generated client names the method of every call; a call
            // without one (none today) carries a token no method accepts.
            let method = request
                .extensions()
                .get::<tonic::GrpcMethod<'static>>()
                .map_or("", |m| m.method());
            let token = minter.token(method);
            let md = request.metadata_mut();
            md.insert(SHARD_SESSION_METADATA, token);
            md.insert(SHARD_ROOT_METADATA, minter.root.clone());
        }
        Ok(request)
    }
}

/// A joined shard's proof, in `Health`, that it holds the cluster secret
/// and is the process `instance_id`, bound to `bound_address` (its side of
/// the connection), over the caller's fresh `nonce`.
pub fn health_proof(
    secret: &Secret,
    nonce: &[u8],
    instance_id: &str,
    bound_address: &str,
    cluster: &str,
    figures: &HealthFigures,
) -> [u8; TAG_LEN] {
    tag(
        secret,
        "shard-health",
        &[
            nonce,
            instance_id.as_bytes(),
            bound_address.as_bytes(),
            cluster.as_bytes(),
            &[u8::from(figures.healthy)],
            &figures.layer_start.to_le_bytes(),
            &figures.layer_end.to_le_bytes(),
            &figures.layers_loaded.to_le_bytes(),
            &figures.busy_ms.to_le_bytes(),
            &[u8::from(figures.holder_checked)],
            figures.holder_root.as_bytes(),
            &[u8::from(figures.loading)],
        ],
    )
}

/// The `Health` figures fault recovery and the health monitor ACT on
/// (whether a stage is intact, healthy, stuck): covered by the proof, so a
/// rewritten one cannot get a healthy stage reloaded or reported stuck.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HealthFigures {
    pub healthy: bool,
    pub layer_start: u32,
    pub layer_end: u32,
    pub layers_loaded: u32,
    pub busy_ms: u64,
    /// Whether the shard serves only its holding root, and which root that
    /// is (empty: none): what tells the monitor the shard no longer accepts
    /// this root's calls.
    pub holder_checked: bool,
    pub holder_root: String,
    /// A load is running (see `HealthResponse.loading`).
    pub loading: bool,
}

impl HealthFigures {
    /// The figures `health` carries.
    pub fn of(health: &HealthResponse) -> Self {
        Self {
            healthy: health.healthy,
            layer_start: health.layer_start,
            layer_end: health.layer_end,
            layers_loaded: health.layers_loaded,
            busy_ms: health.busy_ms,
            holder_checked: health.holder_checked,
            holder_root: health.holder_root.clone(),
            loading: health.loading,
        }
    }
}

/// A shard connection, its `Health`, and whether that `Health` PROVED its
/// instance id (see [`health_proof`]).
pub struct Connected {
    pub client: ShardClient,
    pub health: HealthResponse,
    /// The instance id was proven with the cluster secret: only then does
    /// `client` carry a session token, and only then is the id to be trusted
    /// (a shard without the secret, or an endpoint repeating another
    /// shard's id, proves nothing).
    pub proven: bool,
    /// With credentials: why a shard that DID answer with a proof was not
    /// trusted (it was made for another address -- NAT, or a relay -- or
    /// does not verify -- another secret). `None` when it proved, or sent
    /// no proof at all (a shard without the secret, which needs no token).
    pub mismatch: Option<String>,
    /// The channel `client` runs on, and the literal address it reaches:
    /// what [`reprobe`] needs to ask the same shard again over the same
    /// connection.
    pub channel: Channel,
    pub dialed: Option<std::net::SocketAddr>,
}

impl Connected {
    /// The client, or -- when a proof was sent but not trusted -- an error
    /// naming why: a caller that needs the session token learns the cause
    /// now, not as an unexplained refusal of its next call.
    pub fn into_client(self) -> DistributedResult<ShardClient> {
        // A configuration problem (a different secret, NAT): retrying the
        // same address would not change it.
        match self.mismatch {
            Some(why) => Err(DistributedError::Config(why)),
            None => Ok(self.client),
        }
    }
}

/// Connect to the shard at `address` (bounded by `connect_timeout`) and
/// open a client on it with [`shard_client`] -- the one way every caller
/// reaches a shard and learns its `Health`.
pub async fn connect(
    address: &str,
    credentials: Option<&ShardCredentials>,
    connect_timeout: Duration,
    request_timeout: Duration,
) -> DistributedResult<Connected> {
    connect_tuned(
        address,
        credentials,
        connect_timeout,
        request_timeout,
        |e| e,
    )
    .await
}

/// [`connect`], with `tune` applied to each endpoint before it is dialed
/// (a channel-wide request timeout, say).
pub async fn connect_tuned(
    address: &str,
    credentials: Option<&ShardCredentials>,
    connect_timeout: Duration,
    request_timeout: Duration,
    tune: impl Fn(tonic::transport::Endpoint) -> tonic::transport::Endpoint,
) -> DistributedResult<Connected> {
    // Dial literals -- each address the name resolves to, in turn (IPv4
    // first), as a connector would -- so the shard's proven bound address
    // can be compared with exactly the one that answered.
    // A malformed address (another scheme, no port, not a URI) is a config
    // error, never retried as if the shard were down; only resolving a
    // well-formed name may fail transiently.
    super::transport::endpoint(address, connect_timeout)?;
    let bare = super::transport::strip_http(address);
    let has_port = bare
        .rsplit_once(':')
        .is_some_and(|(host, port)| !host.is_empty() && port.parse::<u16>().is_ok_and(|p| p != 0));
    if !has_port {
        return Err(DistributedError::Config(format!(
            "invalid shard address '{address}': give HOST:PORT (IPv6 as [ADDR]:PORT)"
        )));
    }
    let literals = super::discovery::resolve_literals(bare)
        .await
        .map_err(|e| DistributedError::Shard(format!("failed to resolve {address}: {e}")))?;
    connect_literals(
        address,
        literals,
        credentials,
        connect_timeout,
        request_timeout,
        tune,
    )
    .await
}

/// [`connect_tuned`] over `address`'s resolved `literals`, in turn: the
/// first that proves to be the shard (or, failing that, the first that at
/// least answered, its mismatch said).
async fn connect_literals(
    address: &str,
    literals: Vec<std::net::SocketAddr>,
    credentials: Option<&ShardCredentials>,
    connect_timeout: Duration,
    request_timeout: Duration,
    tune: impl Fn(tonic::transport::Endpoint) -> tonic::transport::Endpoint,
) -> DistributedResult<Connected> {
    // An address that accepts the connection but does not answer Health
    // (a stale record) is passed over like one that refuses it.
    let mut last = None;
    // The first literal that answered but is NOT the shard (no valid proof:
    // another process on that address, a stale record): kept only to report
    // if no other literal reaches the real shard.
    let mut mismatched = None;
    for literal in literals {
        // A literal that makes no URI (a scoped IPv6 link-local, say) is
        // passed over too: another may still reach the shard.
        let endpoint = match super::transport::endpoint(&literal.to_string(), connect_timeout) {
            Ok(endpoint) => endpoint,
            Err(e) => {
                last = Some(e);
                continue;
            }
        };
        let channel = match tune(endpoint).connect().await {
            Ok(channel) => channel,
            Err(e) => {
                last = Some(DistributedError::Shard(format!(
                    "failed to connect to {address} ({literal}: {e})"
                )));
                continue;
            }
        };
        match shard_client(channel, credentials, Some(literal), request_timeout).await {
            Ok(conn) => {
                let conn = require_proof(conn, address, credentials);
                if conn.mismatch.is_none() {
                    return Ok(conn);
                }
                // Passed over like one that does not answer: another
                // literal may still reach the shard.
                mismatched.get_or_insert(conn);
            }
            Err(e) => last = Some(e),
        }
    }
    if let Some(conn) = mismatched {
        return Ok(conn);
    }
    Err(last.unwrap_or_else(|| DistributedError::Shard(format!("failed to connect to {address}"))))
}

/// A joined shard (in `must_prove`) that answered without a proof is not
/// that shard: say so in `mismatch`.
fn require_proof(
    mut conn: Connected,
    address: &str,
    credentials: Option<&ShardCredentials>,
) -> Connected {
    if !conn.proven
        && conn.mismatch.is_none()
        // Named as the caller spelled it, or as the literal dialed (a host
        // name resolving to a joined shard's address is that shard).
        && credentials.is_some_and(|c| {
            c.must_prove.contains(address)
                || conn
                    .dialed
                    .is_some_and(|d| c.must_prove.contains(&d.to_string()))
        })
    {
        conn.mismatch = Some(
            "this shard joined with the cluster secret but answered without proving it \
             (another process at its address?)"
                .to_string(),
        );
    }
    conn
}

/// Ask the shard at `address` again over a connection [`connect`] opened
/// (`channel`, reaching the literal `dialed`), with a fresh nonce -- the
/// same checks, without a new connection (a periodic health check).
pub async fn reprobe(
    channel: Channel,
    dialed: Option<std::net::SocketAddr>,
    address: &str,
    credentials: Option<&ShardCredentials>,
    timeout: Duration,
) -> DistributedResult<Connected> {
    Ok(require_proof(
        shard_client(channel, credentials, dialed, timeout).await?,
        address,
        credentials,
    ))
}

/// A client for the shard on `channel`, and that shard's `Health` (asked
/// once, bounded by `timeout`, so the caller need not ask again). With
/// `credentials`, the `Health` carries a fresh nonce; a shard that proves
/// its instance id over it (it holds the secret) gets a session token on
/// every later call. An unproven id gets none -- so an endpoint that merely
/// repeats a real shard's id never obtains a token valid for that shard.
///
/// `dialed` is the literal address `channel` reaches: with address checks
/// on, the shard's proven bound address must be it (a relay passing the
/// nonce on to a real shard proves that shard's address, not its own).
pub async fn shard_client(
    channel: Channel,
    credentials: Option<&ShardCredentials>,
    dialed: Option<std::net::SocketAddr>,
    timeout: Duration,
) -> DistributedResult<Connected> {
    let challenge = super::secret::nonce();
    let mut req = Request::new(HealthRequest {
        nonce: if credentials.is_some() {
            challenge.to_vec()
        } else {
            Vec::new()
        },
    });
    req.set_timeout(timeout);
    let health = ShardServiceClient::new(channel.clone())
        .health(req)
        .await
        // The shard is reached but does not answer as healthy: a health
        // failure (the caller names the shard), unlike a failed connect.
        .map_err(|e| DistributedError::HealthCheckFailed {
            name: String::new(),
            reason: e.to_string(),
        })?
        .into_inner();
    let mut mismatch = None;
    let proven = credentials.is_some_and(|c| {
        if health.proof.is_empty() || health.instance_id.is_empty() {
            // No proof: a shard without the secret (it needs no token).
            return false;
        }
        let verifies = tags_match(
            &health_proof(
                &c.secret,
                &challenge,
                &health.instance_id,
                &health.bound_address,
                &c.cluster,
                &HealthFigures::of(&health),
            ),
            &health.proof,
        );
        if !verifies {
            mismatch = Some(format!(
                "the shard's Health proof does not verify: it holds a different cluster \
                 secret, or belongs to a cluster other than {:?}",
                c.cluster
            ));
            return false;
        }
        let here = !c.verify_address
            || health
                .bound_address
                .parse::<std::net::SocketAddr>()
                .ok()
                .zip(dialed)
                .is_some_and(|(b, d)| super::transport::same_endpoint(b, d));
        if !here {
            mismatch = Some(format!(
                "the shard proved its identity for {:?}, but was dialed at {} -- a relay, \
                 or NAT between root and shard (set [discovery] verify_root_address = \
                 false if that is intended)",
                health.bound_address,
                dialed.map_or_else(|| "an unknown address".to_string(), |d| d.to_string())
            ));
            return false;
        }
        true
    });
    let auth = match credentials {
        Some(c) if proven => {
            // A root id is a hex run id: valid ASCII metadata.
            match c.root_id.parse() {
                Ok(root) => ShardAuth(Some(Arc::new(Minter {
                    secret: c.secret.clone(),
                    instance_id: health.instance_id.clone(),
                    root_id: c.root_id.clone(),
                    cluster: c.cluster.clone(),
                    root,
                    current: Default::default(),
                }))),
                Err(_) => {
                    return Err(DistributedError::Config(format!(
                        "root id {:?} cannot travel as gRPC metadata",
                        c.root_id
                    )));
                }
            }
        }
        _ => ShardAuth::default(),
    };
    let client = ShardServiceClient::with_interceptor(channel.clone(), auth)
        .max_decoding_message_size(super::MAX_MESSAGE_BYTES)
        .max_encoding_message_size(super::MAX_MESSAGE_BYTES);
    Ok(Connected {
        client,
        health,
        proven,
        mismatch,
        channel,
        dialed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn secret(s: &str) -> Secret {
        Secret::from_bytes(s.as_bytes().to_vec())
    }

    #[test]
    fn a_token_is_bound_to_the_secret_the_shard_process_and_the_root() {
        let s = secret("alpha-alpha-alpha-alpha-alpha-alpha");
        let token = shard_token(&s, "id-1", "root-a", "", "Forward");
        assert!(shard_token_valid(
            &s, "id-1", "root-a", "", "Forward", &token
        ));
        // A root of ANOTHER cluster sharing the secret mints nothing here.
        assert!(!shard_token_valid(
            &s, "id-1", "root-a", "prod", "Forward", &token
        ));
        assert!(
            !shard_token_valid(&s, "id-2", "root-a", "", "Forward", &token),
            "another process"
        );
        assert!(
            !shard_token_valid(&s, "id-1", "root-b", "", "Forward", &token),
            "another root"
        );
        assert!(!shard_token_valid(
            &secret("beta"),
            "id-1",
            "root-a",
            "",
            "Forward",
            &token
        ));
        assert!(!shard_token_valid(
            &s,
            "id-1",
            "root-a",
            "",
            "Forward",
            &token[..token.len() - 2]
        ));
        assert!(!shard_token_valid(
            &s, "id-1", "root-a", "", "Forward", "zz"
        ));
        assert!(
            shard_token_valid(&s, "id-1", "root-a", "", "Forward", &token.to_uppercase()),
            "hex is hex in either case"
        );
    }

    /// Who may wait for a holder: the root being joined, or anyone while the
    /// shard has never been held -- never a root after the shard let go.
    #[test]
    fn only_a_joining_or_first_root_waits() {
        let root = RootWatch::default();
        assert!(
            root.wait_allowed("root-a")
                .is_some_and(|w| w <= FIRST_JOIN_WAIT && w > FIRST_JOIN_WAIT / 2),
            "never held: what is left of the start-up wait"
        );
        // Past the start-up wait, a never-held shard answers at once.
        let started_long_ago = RootWatch(
            Arc::default(),
            match std::time::Instant::now().checked_sub(FIRST_JOIN_WAIT + Duration::from_secs(1)) {
                Some(t) => t,
                // A host up for less than that: nothing to check.
                None => return,
            },
        );
        assert_eq!(started_long_ago.wait_allowed("root-a"), None);
        root.set_joining("root-a");
        assert_eq!(root.wait_allowed("root-a"), Some(JOINING_WAIT));
        root.set_held(Some("root-a".into()));
        assert_eq!(root.wait_allowed("root-a"), None, "held: no waiting");
        root.set_held(None);
        assert_eq!(
            root.wait_allowed("root-a"),
            None,
            "let go: answered at once"
        );
        assert_eq!(root.wait_allowed("root-b"), None);
        root.set_joining("root-b");
        assert_eq!(root.wait_allowed("root-b"), Some(JOINING_WAIT));
        assert_eq!(root.wait_allowed("root-a"), None);
        // Switching roots: the old holder is still recorded while the new
        // one is joined -- the new root's call waits rather than being
        // refused.
        root.set_held(Some("root-a".into()));
        root.set_joining("root-b");
        assert_eq!(root.wait_allowed("root-b"), Some(JOINING_WAIT));
        assert_eq!(root.wait_allowed("root-c"), None);
    }

    /// A call from the root being joined, while the previous holder is
    /// still recorded, waits for the switch and then goes through.
    #[tokio::test]
    async fn the_new_root_waits_out_a_switch_of_holder() {
        let root = RootWatch::default();
        root.set_held(Some("root-a".into()));
        root.set_joining("root-b");
        let waiter = {
            let root = root.clone();
            tokio::spawn(async move { root.wait_for("root-b", Duration::from_secs(5)).await })
        };
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(!waiter.is_finished(), "ended while still joining");
        root.set_held(Some("root-b".into()));
        assert!(waiter.await.unwrap(), "root-b holds it now");
    }

    /// A wait for a root being joined ends as soon as that join fails, on
    /// a never-held shard too (not after the whole limit).
    #[tokio::test]
    async fn a_failed_join_ends_the_wait_at_once() {
        let root = RootWatch::default();
        root.set_joining("root-a");
        let waiter = {
            let root = root.clone();
            tokio::spawn(async move { root.wait_for("root-a", Duration::from_secs(10)).await })
        };
        tokio::time::sleep(Duration::from_millis(100)).await;
        let started = std::time::Instant::now();
        root.set_held(None); // the join failed
        let held = tokio::time::timeout(Duration::from_secs(2), waiter)
            .await
            .expect("the wait ended")
            .unwrap();
        assert!(!held);
        assert!(started.elapsed() < Duration::from_secs(1));
    }

    fn signed(s: &Secret, id: &str, root: &str) -> Request<()> {
        let mut r = Request::new(());
        let md = r.metadata_mut();
        md.insert(
            SHARD_SESSION_METADATA,
            shard_token(s, id, root, "", "Forward").parse().unwrap(),
        );
        md.insert(SHARD_ROOT_METADATA, root.parse().unwrap());
        r
    }

    /// A token names the minute it was minted in and expires a few
    /// minutes later (or is refused when minted far ahead): a captured one
    /// stops working long before the shard restarts.
    #[test]
    fn a_session_token_expires() {
        let s = secret("alpha-alpha-alpha-alpha-alpha-alpha");
        let now = crate::distributed::secret::token_window(crate::distributed::secret::now_ms());
        let at = |w: u64| shard_token_at(&s, "id-1", "root-a", "", "Forward", w);
        assert!(shard_token_valid(
            &s,
            "id-1",
            "root-a",
            "",
            "Forward",
            &at(now)
        ));
        assert!(shard_token_valid(
            &s,
            "id-1",
            "root-a",
            "",
            "Forward",
            &at(now - 3)
        ));
        assert!(!shard_token_valid(
            &s,
            "id-1",
            "root-a",
            "",
            "Forward",
            &at(now - 10)
        ));
        assert!(!shard_token_valid(
            &s,
            "id-1",
            "root-a",
            "",
            "Forward",
            &at(now + 10)
        ));
        // The window is covered by the tag: re-labelling a stale token fails.
        let stale = at(now - 10);
        let relabelled = format!("{}{}", &at(now)[..16], &stale[16..]);
        assert!(!shard_token_valid(
            &s,
            "id-1",
            "root-a",
            "",
            "Forward",
            &relabelled
        ));
        // The cached check expires tokens too.
        let cache = TagCache::default();
        let mut req = Request::new(());
        req.metadata_mut()
            .insert(SHARD_SESSION_METADATA, at(now - 10).parse().unwrap());
        req.metadata_mut()
            .insert(SHARD_ROOT_METADATA, "root-a".parse().unwrap());
        let refused = authorize_cached(Some(&s), "id-1", "", "Forward", None, Some(&cache), &req)
            .unwrap_err();
        // Told apart from a bad token: clock drift, not a restart.
        assert_eq!(
            session_error(&refused),
            Some(SessionError::Stale),
            "{refused:?}"
        );
    }

    /// The cached check decides exactly as the uncached one, across a
    /// change of root (the cache follows the caller, never vouches for it).
    #[test]
    fn the_cached_check_matches_the_uncached_one() {
        let s = secret("alpha-alpha-alpha-alpha-alpha-alpha");
        let cache = TagCache::default();
        let check = |req: &Request<()>| {
            authorize_cached(Some(&s), "id-1", "", "Forward", None, Some(&cache), req)
        };
        assert!(check(&signed(&s, "id-1", "root-a")).is_ok());
        assert!(
            check(&signed(&s, "id-1", "root-a")).is_ok(),
            "from the cache"
        );
        let mut forged = signed(&s, "id-1", "root-b");
        forged
            .metadata_mut()
            .insert(SHARD_ROOT_METADATA, "root-a".parse().unwrap());
        assert!(
            check(&forged).is_err(),
            "a cached root's tag is still compared"
        );
        assert!(check(&signed(&s, "id-1", "root-b")).is_ok(), "another root");
        assert!(
            check(&signed(&s, "id-2", "root-b")).is_err(),
            "another process"
        );
        assert!(check(&signed(&s, "id-1", "root-a")).is_ok(), "back again");
    }

    /// A malformed shard address is a config error (not retried as a down
    /// shard), before anything is resolved or dialled.
    #[tokio::test]
    async fn a_malformed_address_is_a_config_error() {
        for address in [
            "https://10.0.0.5:50051",
            "10.0.0.5",
            "10.0.0.5:0",
            "not a uri:x",
        ] {
            let err = connect_tuned(
                address,
                None,
                Duration::from_millis(200),
                Duration::from_millis(200),
                |e| e,
            )
            .await
            .unwrap_err();
            assert!(
                matches!(err, DistributedError::Config(_)),
                "{address}: {err:?}"
            );
        }
    }

    /// Across a window boundary the previous and the current window (both
    /// accepted) are each cached, not evicting each other on every call.
    #[test]
    fn adjacent_windows_are_cached_side_by_side() {
        let s = secret("alpha-alpha-alpha-alpha-alpha-alpha");
        let root = RootWatch::default();
        root.set_held(Some("root-a".into()));
        let cache = TagCache::default();
        let now = crate::distributed::secret::token_window(crate::distributed::secret::now_ms());
        let at = |w: u64| {
            let mut r = Request::new(());
            r.metadata_mut().insert(
                SHARD_SESSION_METADATA,
                shard_token_at(&s, "id-1", "root-a", "", "Forward", w)
                    .parse()
                    .unwrap(),
            );
            r.metadata_mut()
                .insert(SHARD_ROOT_METADATA, "root-a".parse().unwrap());
            r
        };
        let check = |req: &Request<()>| {
            authorize_cached(
                Some(&s),
                "id-1",
                "",
                "Forward",
                Some(&root),
                Some(&cache),
                req,
            )
        };
        assert!(check(&at(now - 1)).is_ok());
        assert!(check(&at(now)).is_ok());
        let mut windows = cache.windows();
        windows.sort_unstable();
        assert_eq!(windows, vec![now - 1, now], "both kept");
    }

    /// Of a name's resolved addresses, the first answered by something that
    /// is not the shard (another secret), the real shard at the next is
    /// reached rather than stopping at the impostor.
    #[tokio::test]
    async fn an_impostor_at_one_address_does_not_hide_the_shard() {
        let real_secret = secret("alpha-alpha-alpha-alpha-alpha-alpha");
        let impostor_at = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let real_at = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let literals = vec![
            impostor_at.local_addr().unwrap(),
            real_at.local_addr().unwrap(),
        ];
        let real =
            crate::distributed::ShardServer::new("real", false).with_secret(real_secret.clone());
        let real_id = real.instance_id().to_string();
        tokio::spawn(real.serve_on(real_at));
        let impostor = crate::distributed::ShardServer::new("impostor", false)
            .with_secret(secret("other-other-other-other-other-other"));
        tokio::spawn(impostor.serve_on(impostor_at));
        let creds = ShardCredentials {
            secret: real_secret,
            root_id: "root-a".into(),
            verify_address: true,
            must_prove: Default::default(),
            cluster: String::new(),
        };
        let conn = connect_literals(
            "shard.lan:1",
            literals.clone(),
            Some(&creds),
            Duration::from_secs(3),
            Duration::from_secs(3),
            |e| e,
        )
        .await
        .unwrap();
        assert!(
            conn.proven && conn.mismatch.is_none(),
            "{:?}",
            conn.mismatch
        );
        assert_eq!(conn.health.instance_id, real_id);
        // Only the impostor: its mismatch is what is reported.
        let only = connect_literals(
            "shard.lan:1",
            literals[..1].to_vec(),
            Some(&creds),
            Duration::from_secs(3),
            Duration::from_secs(3),
            |e| e,
        )
        .await
        .unwrap();
        assert!(only.mismatch.is_some());
    }

    /// A shard that moves twice is still found by its PLANNED address.
    #[test]
    fn a_moved_shard_is_found_by_its_planned_address() {
        let moved = MovedShards::default();
        assert_eq!(moved.current("a:1"), "a:1");
        moved.record("s1", "a:1", "b:1");
        assert_eq!(moved.current("a:1"), "b:1");
        moved.record("s1", "b:1", "c:1");
        assert_eq!(moved.current("a:1"), "c:1");
        assert_eq!(moved.current("z:1"), "z:1");
        // Another shard moving INTO an address one left (s2: y -> c's old
        // b) never takes over the first one's plan, and vice versa.
        let moved = MovedShards::default();
        moved.record("s1", "x:1", "y:1");
        moved.record("s2", "y:1", "z:1");
        assert_eq!(moved.current("x:1"), "y:1", "s1 is still at y");
        assert_eq!(moved.current("y:1"), "z:1", "s2, planned at y, is at z");
        // s1 restarts (a new identity) and moves again: still found by x.
        moved.rekey("s1", "s1-run2");
        moved.record("s1-run2", "y:1", "w:1");
        assert_eq!(moved.current("x:1"), "w:1");
    }

    /// With no holder to consult (tensor-parallel peers), each caller's
    /// verified tag is cached under its own key: peers do not evict each
    /// other, and a forged one is never stored.
    #[test]
    fn peers_are_cached_side_by_side() {
        let s = secret("alpha-alpha-alpha-alpha-alpha-alpha");
        let cache = TagCache::default();
        let check = |req: &Request<()>| {
            authorize_cached(Some(&s), "id-1", "", "Forward", None, Some(&cache), req)
        };
        assert!(check(&signed(&s, "id-1", "peer-a")).is_ok());
        assert!(check(&signed(&s, "id-1", "peer-b")).is_ok());
        assert_eq!(cache.windows().len(), 2, "both peers kept");
        let forged = signed(
            &secret("other-other-other-other-other-other"),
            "id-1",
            "peer-c",
        );
        assert!(check(&forged).is_err());
        assert_eq!(cache.windows().len(), 2, "a forgery is never stored");
    }

    /// A root whose clock runs a couple of minutes ahead (still accepted)
    /// is cached too, once its token verified.
    #[test]
    fn a_root_ahead_of_this_clock_is_cached() {
        let s = secret("alpha-alpha-alpha-alpha-alpha-alpha");
        let root = RootWatch::default();
        root.set_held(Some("root-a".into()));
        let cache = TagCache::default();
        let now = crate::distributed::secret::token_window(crate::distributed::secret::now_ms());
        let mut ahead = Request::new(());
        ahead.metadata_mut().insert(
            SHARD_SESSION_METADATA,
            shard_token_at(&s, "id-1", "root-a", "", "Forward", now + 2)
                .parse()
                .unwrap(),
        );
        ahead
            .metadata_mut()
            .insert(SHARD_ROOT_METADATA, "root-a".parse().unwrap());
        let check = |req: &Request<()>| {
            authorize_cached(
                Some(&s),
                "id-1",
                "",
                "Forward",
                Some(&root),
                Some(&cache),
                req,
            )
        };
        assert!(check(&ahead).is_ok());
        assert_eq!(cache.windows(), vec![now + 2]);
        assert!(check(&ahead).is_ok(), "from the cache");
    }

    /// A token naming a window this clock does not accept -- even from the
    /// holding root's id -- never replaces the holder's cached tag.
    #[test]
    fn a_far_window_does_not_evict_the_cached_tag() {
        let s = secret("alpha-alpha-alpha-alpha-alpha-alpha");
        let root = RootWatch::default();
        root.set_held(Some("root-a".into()));
        let cache = TagCache::default();
        let check = |req: &Request<()>| {
            authorize_cached(
                Some(&s),
                "id-1",
                "",
                "Forward",
                Some(&root),
                Some(&cache),
                req,
            )
        };
        assert!(check(&signed(&s, "id-1", "root-a")).is_ok());
        let cached = || cache.windows();
        let before = cached();
        let now = crate::distributed::secret::token_window(crate::distributed::secret::now_ms());
        let mut far = Request::new(());
        far.metadata_mut().insert(
            SHARD_SESSION_METADATA,
            shard_token_at(&s, "id-1", "root-a", "", "Forward", now + 1000)
                .parse()
                .unwrap(),
        );
        far.metadata_mut()
            .insert(SHARD_ROOT_METADATA, "root-a".parse().unwrap());
        assert!(check(&far).is_err());
        assert_eq!(cached(), before, "the cached tag stays");
        // Nor one still accepted, of the cached window's parity (w + 2),
        // carrying a forged tag.
        let mut near = Request::new(());
        near.metadata_mut().insert(
            SHARD_SESSION_METADATA,
            shard_token_at(
                &secret("forged-forged-forged-forged-forged"),
                "id-1",
                "root-a",
                "",
                "Forward",
                now + 2,
            )
            .parse()
            .unwrap(),
        );
        near.metadata_mut()
            .insert(SHARD_ROOT_METADATA, "root-a".parse().unwrap());
        assert!(check(&near).is_err());
        assert_eq!(cached(), before, "the cached tag stays");
    }

    /// A token authorizes calls to the method it was minted for only: one
    /// captured off a `Forward` cannot configure or load the shard.
    #[test]
    fn a_token_is_bound_to_its_method() {
        let s = secret("alpha-alpha-alpha-alpha-alpha-alpha");
        let forward = signed(&s, "id-1", "root-a");
        assert!(authorize(Some(&s), "id-1", "", "Forward", None, &forward).is_ok());
        for other in ["Configure", "LoadLocal", "LoadLayers", "ResetKvCache"] {
            let refused = authorize(Some(&s), "id-1", "", other, None, &forward).unwrap_err();
            assert_eq!(
                session_error(&refused),
                Some(SessionError::Invalid),
                "{other}"
            );
        }
        // The cache keeps one tag per method and confuses none of them.
        let cache = TagCache::default();
        let root = RootWatch::default();
        root.set_held(Some("root-a".into()));
        let cached = |method: &'static str, req: &Request<()>| {
            authorize_cached(Some(&s), "id-1", "", method, Some(&root), Some(&cache), req)
        };
        assert!(cached("Forward", &forward).is_ok());
        assert!(cached("Configure", &forward).is_err());
        assert!(cached("Forward", &forward).is_ok(), "from the cache");
    }

    #[test]
    fn a_joined_shard_serves_only_the_root_that_holds_it() {
        let s = secret("alpha-alpha-alpha-alpha-alpha-alpha");
        let bare = Request::new(());
        assert!(
            authorize(None, "id-1", "", "Forward", None, &bare).is_ok(),
            "no secret: open"
        );
        assert_eq!(
            authorize(Some(&s), "id-1", "", "Forward", None, &bare)
                .unwrap_err()
                .code(),
            tonic::Code::Unauthenticated
        );
        let root = RootWatch::default();
        root.set_held(Some("root-a".into()));
        assert!(
            authorize(
                Some(&s),
                "id-1",
                "",
                "Forward",
                Some(&root),
                &signed(&s, "id-1", "root-a")
            )
            .is_ok()
        );
        // A root the shard has moved away from (recovery waits on the
        // message's marker for it to re-join).
        let moved = authorize(
            Some(&s),
            "id-1",
            "",
            "Forward",
            Some(&root),
            &signed(&s, "id-1", "root-b"),
        )
        .unwrap_err();
        assert_eq!(moved.code(), tonic::Code::PermissionDenied);
        assert!(moved.message().starts_with(HELD_ELSEWHERE), "{moved}");
        // Forging the root header breaks the tag.
        let mut forged = signed(&s, "id-1", "root-b");
        forged
            .metadata_mut()
            .insert(SHARD_ROOT_METADATA, "root-a".parse().unwrap());
        assert_eq!(
            authorize(Some(&s), "id-1", "", "Forward", Some(&root), &forged)
                .unwrap_err()
                .code(),
            tonic::Code::Unauthenticated
        );
        // Held by nobody: nobody drives it.
        root.set_held(None);
        let let_go = authorize(
            Some(&s),
            "id-1",
            "",
            "Forward",
            Some(&root),
            &signed(&s, "id-1", "root-a"),
        )
        .unwrap_err();
        assert!(let_go.message().starts_with(NOT_HELD), "{let_go}");
    }

    /// The root that just accepted a shard may configure it before the
    /// shard's joiner has recorded the acceptance: the call waits for it.
    #[tokio::test]
    async fn a_call_waits_briefly_for_the_holder_to_be_recorded() {
        use crate::distributed::proto::ResetRequest;
        let s = secret("alpha-alpha-alpha-alpha-alpha-alpha");
        let root = RootWatch::default();
        // The joiner is joining root-a when root-a's first call arrives.
        root.set_joining("root-a");
        let server = crate::distributed::ShardServer::new("s", false)
            .with_secret(s.clone())
            .with_root_watch(root.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        tokio::spawn(server.serve_on(listener));
        let channel = super::super::transport::endpoint(&addr, Duration::from_secs(3))
            .unwrap()
            .connect()
            .await
            .unwrap();
        let creds = ShardCredentials {
            secret: s,
            root_id: "root-a".into(),
            verify_address: true,
            must_prove: Default::default(),
            cluster: String::new(),
        };
        let mut client = shard_client(
            channel,
            Some(&creds),
            addr.parse().ok(),
            Duration::from_secs(3),
        )
        .await
        .unwrap()
        .client;
        let recorder = {
            let root = root.clone();
            tokio::spawn(async move {
                tokio::time::sleep(Duration::from_millis(300)).await;
                root.set_held(Some("root-a".into()));
            })
        };
        if let Err(e) = client.reset_kv_cache(ResetRequest { sequence_id: 0 }).await {
            assert!(
                !matches!(
                    e.code(),
                    tonic::Code::Unauthenticated | tonic::Code::PermissionDenied
                ),
                "{e}"
            );
        }
        recorder.await.unwrap();
    }

    /// A joined shard's Health says -- proven -- which root holds it now,
    /// so the monitor can tell one that let this root go from a healthy one.
    #[tokio::test]
    async fn health_proves_which_root_holds_the_shard() {
        let s = secret("alpha-alpha-alpha-alpha-alpha-alpha");
        let root = RootWatch::default();
        root.set_held(Some("root-a".into()));
        let server = crate::distributed::ShardServer::new("s", false)
            .with_secret(s.clone())
            .with_root_watch(root.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        tokio::spawn(server.serve_on(listener));
        let creds = ShardCredentials {
            secret: s,
            root_id: "root-a".into(),
            verify_address: true,
            must_prove: Default::default(),
            cluster: String::new(),
        };
        let probe = || async {
            connect_tuned(
                &addr,
                Some(&creds),
                Duration::from_secs(3),
                Duration::from_secs(3),
                |e| e,
            )
            .await
            .unwrap()
        };
        let held = probe().await;
        assert!(held.proven);
        assert!(held.health.holder_checked);
        assert_eq!(held.health.holder_root, "root-a");
        // It let this root go: still proven, and it says so.
        root.set_held(None);
        let let_go = probe().await;
        assert!(let_go.proven);
        assert_eq!(let_go.health.holder_root, "");
        root.set_held(Some("root-b".into()));
        assert_eq!(probe().await.health.holder_root, "root-b");
        // The holder is covered by the proof: a rewritten one fails it.
        let k = secret("alpha-alpha-alpha-alpha-alpha-alpha");
        let honest = HealthFigures::of(&held.health);
        let mut rewritten = honest.clone();
        rewritten.holder_root = "root-b".into();
        let proof = |f: &HealthFigures| health_proof(&k, &[7; 32], "id", "addr", "", f);
        assert_ne!(proof(&honest), proof(&rewritten));
        rewritten.holder_root = honest.holder_root.clone();
        rewritten.holder_checked = false;
        assert_ne!(proof(&honest), proof(&rewritten));
    }

    /// Only a shard that proves its id with the secret is trusted with a
    /// token: an endpoint without the secret (repeating some id or not)
    /// gets none.
    #[tokio::test]
    async fn only_a_proven_health_earns_a_token() {
        let s = secret("alpha-alpha-alpha-alpha-alpha-alpha");
        let creds = ShardCredentials {
            secret: s.clone(),
            root_id: "root-a".into(),
            verify_address: true,
            must_prove: Default::default(),
            cluster: String::new(),
        };
        for (with_secret, expect) in [(true, true), (false, false)] {
            let server = crate::distributed::ShardServer::new("s", false);
            let server = if with_secret {
                server.with_secret(s.clone())
            } else {
                server
            };
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap().to_string();
            tokio::spawn(server.serve_on(listener));
            let conn = connect(
                &addr,
                Some(&creds),
                Duration::from_secs(3),
                Duration::from_secs(3),
            )
            .await
            .unwrap();
            assert_eq!(conn.proven, expect, "secret: {with_secret}");
        }
    }

    /// At the address of a shard that JOINED, an endpoint answering without
    /// a proof is refused (`into_client` fails), not driven token-less.
    #[tokio::test]
    async fn a_joined_address_answering_without_proof_is_refused() {
        let server = crate::distributed::ShardServer::new("impostor", false);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        tokio::spawn(server.serve_on(listener));
        let creds = ShardCredentials {
            secret: secret("alpha-alpha-alpha-alpha-alpha-alpha"),
            root_id: "root-a".into(),
            verify_address: true,
            must_prove: Default::default(),
            cluster: String::new(),
        };
        let t = Duration::from_secs(3);
        // Listed (not in `must_prove`): an open shard, used as before.
        let listed = connect(&addr, Some(&creds), t, t).await.unwrap();
        assert!(listed.mismatch.is_none() && listed.into_client().is_ok());
        creds.must_prove.insert(&addr);
        let joined = connect(&addr, Some(&creds), t, t).await.unwrap();
        assert!(!joined.proven);
        assert!(matches!(
            joined.into_client(),
            Err(crate::distributed::DistributedError::Config(_))
        ));
    }

    /// The proof names the shard's own bound address: dialed elsewhere (a
    /// relay passing the nonce on), it is not proven -- unless address
    /// checks are off (NAT).
    #[tokio::test]
    async fn a_relayed_health_proves_nothing() {
        let s = secret("alpha-alpha-alpha-alpha-alpha-alpha");
        let server = crate::distributed::ShardServer::new("s", false).with_secret(s.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        tokio::spawn(server.serve_on(listener));
        let channel = super::super::transport::endpoint(&addr, Duration::from_secs(3))
            .unwrap()
            .connect()
            .await
            .unwrap();
        let mut creds = ShardCredentials {
            secret: s,
            root_id: "root-a".into(),
            verify_address: true,
            must_prove: Default::default(),
            cluster: String::new(),
        };
        let elsewhere: std::net::SocketAddr = "10.9.9.9:50051".parse().unwrap();
        let t = Duration::from_secs(3);
        let relayed = shard_client(channel.clone(), Some(&creds), Some(elsewhere), t)
            .await
            .unwrap();
        assert!(!relayed.proven, "proved for another address");
        let direct = shard_client(channel.clone(), Some(&creds), addr.parse().ok(), t)
            .await
            .unwrap();
        assert!(direct.proven);
        creds.verify_address = false;
        let nat = shard_client(channel, Some(&creds), Some(elsewhere), t)
            .await
            .unwrap();
        assert!(nat.proven, "address checks off (NAT)");
    }

    /// End to end: a shard that joined with the secret refuses a
    /// coordinator without a token (or of another root), serves its root,
    /// and answers `Health` to anyone.
    #[tokio::test]
    async fn a_joined_shard_serves_only_its_roots_coordinator() {
        use crate::distributed::proto::ResetRequest;
        let s = secret("alpha-alpha-alpha-alpha-alpha-alpha");
        let root = RootWatch::default();
        root.set_held(Some("root-a".into()));
        let server = crate::distributed::ShardServer::new("s", false)
            .with_secret(s.clone())
            .with_root_watch(root.clone());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        tokio::spawn(server.serve_on(listener));
        let channel = super::super::transport::endpoint(&addr, Duration::from_secs(3))
            .unwrap()
            .connect()
            .await
            .unwrap();
        let t = Duration::from_secs(3);
        let Connected {
            client: mut plain,
            health,
            ..
        } = shard_client(channel.clone(), None, addr.parse().ok(), t)
            .await
            .unwrap();
        assert!(!health.instance_id.is_empty());
        let reset = || ResetRequest { sequence_id: 0 };
        assert_eq!(
            plain.reset_kv_cache(reset()).await.unwrap_err().code(),
            tonic::Code::Unauthenticated
        );
        let creds = |secret: Secret, root_id: &str| ShardCredentials {
            secret,
            root_id: root_id.into(),
            verify_address: true,
            must_prove: Default::default(),
            cluster: String::new(),
        };
        let wrong = creds(secret("beta-beta-beta-beta-beta-beta-beta-beta"), "root-a");
        let mut other = shard_client(channel.clone(), Some(&wrong), addr.parse().ok(), t)
            .await
            .unwrap()
            .client;
        assert_eq!(
            other.reset_kv_cache(reset()).await.unwrap_err().code(),
            tonic::Code::Unauthenticated
        );
        let stale = creds(s.clone(), "root-b");
        let mut moved = shard_client(channel.clone(), Some(&stale), addr.parse().ok(), t)
            .await
            .unwrap()
            .client;
        assert_eq!(
            moved.reset_kv_cache(reset()).await.unwrap_err().code(),
            tonic::Code::PermissionDenied
        );
        let good = creds(s, "root-a");
        let mut authed = shard_client(channel, Some(&good), addr.parse().ok(), t)
            .await
            .unwrap()
            .client;
        if let Err(e) = authed.reset_kv_cache(reset()).await {
            assert!(
                !matches!(
                    e.code(),
                    tonic::Code::Unauthenticated | tonic::Code::PermissionDenied
                ),
                "{e}"
            );
        }
    }
}
