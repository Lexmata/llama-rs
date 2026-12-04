//! Fault tolerance and node recovery for distributed inference
//!
//! Monitors shard health and handles failure detection, reconnection,
//! and layer reloading.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use tokio::sync::{Mutex, watch};

use super::proto::{ConfigureRequest, LayerData};
use super::{DistributedError, DistributedResult};

/// Status of a shard in the cluster
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ShardStatus {
    /// Shard is healthy and responding
    Healthy,
    /// Shard missed some health checks but not yet failed
    Degraded,
    /// Shard is unresponsive (exceeded failure threshold)
    Failed,
    /// Shard is being recovered (reconnect + reload in progress)
    Recovering,
    /// Unknown state (not yet probed)
    Unknown,
}

/// Configuration for fault tolerance behavior. Every field may be left out
/// of a `[fault_tolerance]` table (it takes its default).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct FaultConfig {
    /// Health check interval in seconds (default: 5)
    pub health_interval_secs: u64,
    /// Number of consecutive failures before marking shard as Failed (default: 3)
    pub failure_threshold: u32,
    /// Retries after a recovery's first attempt before it gives up (default:
    /// 10): `max_retries + 1` attempts in all, by the coordinator's own
    /// recovery and [`RecoveryManager`] alike. 0 turns automatic recovery
    /// off (monitor only); a recovery asked for by hand still tries once.
    pub max_retries: u32,
    /// Delay between retry attempts in seconds (default: 2)
    pub retry_delay_secs: u64,
    /// Timeout for individual health check RPCs in seconds (default: 5)
    pub health_timeout_secs: u64,
    /// A shard whose current short call (a forward, a KV reset) has held it
    /// longer than this many seconds counts as a failed check: it answers
    /// `Health` from cached figures while busy, so this is what catches a
    /// stuck call. A LOAD is not timed by it (a reload may take long): a
    /// streamed load is bounded by its stream going silent (10 minutes), a
    /// local one by the cluster's `load_timeout_secs` (an hour if unset).
    /// 0 disables the check. Unset: twice the cluster's own forward ceiling
    /// (`max_forward_timeout_secs`, which a pipeline's monitor is given: a
    /// shard computes on past the client's deadline, so a long call may
    /// outlast the ceiling itself without being stuck), else 7200.
    pub max_busy_secs: Option<u64>,
}

/// [`FaultConfig::max_busy_secs`] when nothing sets it.
const DEFAULT_MAX_BUSY_SECS: u64 = 7200;

impl FaultConfig {
    /// Refuse values the monitor cannot run with: a zero interval (no
    /// period) or a zero health timeout (every check would fail).
    ///
    /// `failure_threshold = 0` acts as 1 and `max_retries = 0` means "monitor
    /// only, no automatic recovery" -- both loaded before this check existed.
    pub fn validate(&self) -> DistributedResult<()> {
        for (name, value) in [
            ("health_interval_secs", self.health_interval_secs),
            ("health_timeout_secs", self.health_timeout_secs),
        ] {
            if value == 0 {
                return Err(DistributedError::Config(format!(
                    "[fault_tolerance] {name} must be at least 1"
                )));
            }
        }
        Ok(())
    }

    /// The pause between recovery attempts: `retry_delay_secs`, at least a
    /// second (0 would retry back to back, hammering the shard) -- the one
    /// rule for the coordinator's recovery and [`RecoveryManager`] alike.
    pub(crate) fn retry_delay(&self) -> Duration {
        Duration::from_secs(self.retry_delay_secs.max(1))
    }

    /// The stuck-call limit in milliseconds (0: no limit).
    pub(crate) fn max_busy_ms(&self) -> u64 {
        self.max_busy_secs
            .unwrap_or(DEFAULT_MAX_BUSY_SECS)
            .saturating_mul(1000)
    }

    /// The one stuck-call rule (the monitor, fault recovery and
    /// [`RecoveryManager`] all apply it): a shard whose current call has
    /// held it `busy_ms` is stuck past the limit -- a Configure would only
    /// queue behind it; only a restart frees it.
    pub(crate) fn is_stuck(&self, busy_ms: u64) -> bool {
        let limit = self.max_busy_ms();
        limit > 0 && busy_ms > limit
    }

    /// The error for a shard (`who`) found stuck after `busy_ms`.
    pub(crate) fn stuck_error(who: &str, busy_ms: u64) -> DistributedError {
        DistributedError::Shard(format!(
            "{who} is stuck in a call (busy for {} s); restart it",
            busy_ms / 1000
        ))
    }
}

impl Default for FaultConfig {
    fn default() -> Self {
        Self {
            health_interval_secs: 5,
            failure_threshold: 3,
            max_retries: 10,
            retry_delay_secs: 2,
            health_timeout_secs: 5,
            max_busy_secs: None,
        }
    }
}

/// Tracked state for a single shard
#[derive(Debug, Clone)]
pub struct ShardHealthState {
    pub name: String,
    pub address: String,
    pub status: ShardStatus,
    pub consecutive_failures: u32,
    pub total_checks: u64,
    pub total_failures: u64,
    pub last_check_time: Option<std::time::Instant>,
    pub last_healthy_time: Option<std::time::Instant>,
    /// The shard process last seen (its `Health` instance id): a change
    /// means it restarted and lost its layers.
    pub instance_id: Option<String>,
    /// The process the last answer came from: a NEW one (a restart, even of
    /// a shard already failed while it was down) is reported again.
    pub last_seen_instance: Option<String>,
    /// How many distinct processes have answered so far (bumped on each
    /// new one): a recovery that sees it move while it ran knows a newer
    /// restart superseded the process it loaded.
    pub processes_seen: u64,
    /// The address it was last reported as having moved to: a move to
    /// ANOTHER address is reported again, even while already failed (a
    /// recovery that gave up at the old one must hear of the new one).
    pub reported_move: Option<String>,
}

/// Snapshot of all shard statuses
#[derive(Debug, Clone)]
pub struct ClusterHealth {
    pub shards: Vec<ShardHealthState>,
    pub all_healthy: bool,
    pub failed_shards: Vec<String>,
}

/// Callback type for shard failure notification
pub type FailureCallback = Arc<dyn Fn(&str, ShardStatus) + Send + Sync>;

/// Monitors shard health via periodic gRPC health checks.
pub struct HealthMonitor {
    config: FaultConfig,
    shard_states: Arc<Mutex<HashMap<String, ShardHealthState>>>,
    shutdown_tx: Option<watch::Sender<bool>>,
    on_failure: Option<FailureCallback>,
    /// The process each shard was loaded into (by name): the baseline a
    /// restart is judged against from the very first check.
    loaded: HashMap<String, String>,
    /// The layer range each shard was set up with (by name): a shard that
    /// answers without it -- a reload that wiped it and then failed --
    /// fails its check, however healthy it says it is.
    expected_layers: HashMap<String, std::ops::Range<usize>>,
    /// Where shards that moved are reached now (see [`Self::with_moved_shards`]).
    moved: super::shard_auth::MovedShards,
    /// The root's proof to its joined shards (see [`Self::with_credentials`]).
    credentials: Option<super::shard_auth::ShardCredentials>,
}

impl HealthMonitor {
    /// Create a new health monitor with the given configuration.
    pub fn new(config: FaultConfig) -> Self {
        Self {
            config,
            shard_states: Arc::new(Mutex::new(HashMap::new())),
            shutdown_tx: None,
            on_failure: None,
            loaded: HashMap::new(),
            expected_layers: HashMap::new(),
            moved: Default::default(),
            credentials: None,
        }
    }

    /// Check with the root's credentials
    /// ([`super::DistributedModel::shard_credentials`]): a joined shard must
    /// then prove its instance id in every check, so an endpoint repeating
    /// it (anyone can read it from `Health`) neither passes for the shard
    /// nor hides its restart.
    pub fn with_credentials(
        mut self,
        credentials: Option<super::shard_auth::ShardCredentials>,
    ) -> Self {
        self.credentials = credentials;
        self
    }

    /// The process each shard was loaded into, as `(name, instance id)`
    /// (e.g. [`super::DistributedModel::shard_instance_ids`]). Without it
    /// the monitor takes the first process it sees as the loaded one, so a
    /// shard that restarted before the first check would read as healthy.
    pub fn with_loaded_instances(
        mut self,
        instances: impl IntoIterator<Item = (String, String)>,
    ) -> Self {
        self.loaded = instances
            .into_iter()
            .filter(|(_, id)| !id.is_empty())
            .collect();
        self
    }

    /// The layer range each shard (by name) holds once set up: an answer
    /// reporting another range, or not all of it loaded, is a failed check.
    pub fn with_expected_layers(
        mut self,
        ranges: impl IntoIterator<Item = (String, std::ops::Range<usize>)>,
    ) -> Self {
        self.expected_layers = ranges.into_iter().collect();
        self
    }

    /// Follow joined shards that move after the cluster formed: each check
    /// dials the address the root's Join service last proved the shard at
    /// (see [`super::shard_auth::MovedShards`]), not the one it was planned
    /// at.
    pub fn with_moved_shards(mut self, moved: super::shard_auth::MovedShards) -> Self {
        self.moved = moved;
        self
    }

    /// Set callback invoked when a shard transitions to Failed
    pub fn on_failure(
        mut self,
        callback: impl Fn(&str, ShardStatus) + Send + Sync + 'static,
    ) -> Self {
        self.on_failure = Some(Arc::new(callback));
        self
    }

    /// Start monitoring the given shards. Returns a JoinHandle for the background task.
    ///
    /// Keep the monitor while monitoring: dropping it (or calling
    /// [`Self::stop`]) ends the task. (Before, a dropped monitor left the
    /// task spinning on its closed shutdown channel.)
    ///
    /// A config [`FaultConfig::validate`] refuses (a zero interval or
    /// timeout) is an error: nothing could be monitored with it.
    pub fn start(
        &mut self,
        shards: Vec<(String, String)>,
    ) -> DistributedResult<tokio::task::JoinHandle<()>> {
        self.config.validate()?;
        let config = self.config.clone();
        let shard_states = Arc::clone(&self.shard_states);
        let on_failure = self.on_failure.clone();
        let loaded = self.loaded.clone();
        let expected_layers = self.expected_layers.clone();
        let moved = self.moved.clone();
        let credentials = self.credentials.clone();

        let (tx, mut rx) = watch::channel(false);
        self.shutdown_tx = Some(tx);

        let health_interval = Duration::from_secs(config.health_interval_secs);
        let health_timeout = Duration::from_secs(config.health_timeout_secs);
        // 0 acts as 1: a shard failing one check is failed.
        let failure_threshold = config.failure_threshold.max(1);

        Ok(tokio::spawn(async move {
            // Initialize states for all shards
            {
                let mut states = shard_states.lock().await;
                for (name, address) in &shards {
                    states.insert(
                        name.clone(),
                        ShardHealthState {
                            name: name.clone(),
                            address: address.clone(),
                            status: ShardStatus::Unknown,
                            consecutive_failures: 0,
                            total_checks: 0,
                            total_failures: 0,
                            last_check_time: None,
                            last_healthy_time: None,
                            instance_id: loaded.get(name).cloned(),
                            last_seen_instance: None,
                            processes_seen: 0,
                            reported_move: None,
                        },
                    );
                }
            }

            // Each shard's connection, reused from tick to tick (a fresh
            // nonce each time); dropped when a check over it fails.
            let channels: ShardChannels = Default::default();
            let mut interval = tokio::time::interval(health_interval);
            // A round slowed by a silent shard (each probe may take the whole
            // health timeout) delays the next one, never bursts the missed
            // ticks back to back.
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            interval.tick().await; // First tick completes immediately, skip it

            loop {
                tokio::select! {
                    changed = rx.changed() => {
                        // Stopped -- or the monitor is gone (see `Drop`).
                        if changed.is_err() || *rx.borrow() {
                            break;
                        }
                    }
                    _ = interval.tick() => {
                        // Every shard at once: one that never answers costs
                        // its own timeout, not the checks queued behind it.
                        let round = futures::future::join_all(shards.iter().map(|(name, address)| {
                            let (credentials, channels, shard_states, on_failure, expected_layers, moved) = (
                                &credentials,
                                &channels,
                                &shard_states,
                                &on_failure,
                                &expected_layers,
                                &moved,
                            );
                            let config = &config;
                            async move {
                                // Where the shard is reached now (it may have
                                // moved since it was planned).
                                let address = &moved.current(address);
                                // Moved since its stage was connected (it
                                // re-joined from a new address): however
                                // healthy it is there, the pipeline still
                                // dials the old one -- a failure, so recovery
                                // reconnects the stage at the new address.
                                let moved_away = {
                                    let mut states = shard_states.lock().await;
                                    match states.get_mut(name.as_str()) {
                                        Some(s) if s.address != *address => {
                                            let report = s.status != ShardStatus::Failed
                                                || s.reported_move.as_deref()
                                                    != Some(address.as_str());
                                            s.reported_move = Some(address.clone());
                                            s.status = ShardStatus::Failed;
                                            Some((report, s.address.clone()))
                                        }
                                        _ => None,
                                    }
                                };
                                // (Monitor only -- `max_retries = 0` -- nothing
                                // reconnects the stage, so it stays Failed:
                                // the pipeline really cannot reach it until
                                // the root is restarted.)
                                if let Some((report, from)) = moved_away {
                                    if report {
                                        tracing::warn!(
                                            "shard '{name}' moved from {from} to {address}; \
                                             reconnecting its stage there"
                                        );
                                        if let Some(cb) = on_failure.as_ref() {
                                            cb(name, ShardStatus::Failed);
                                        }
                                    }
                                    return;
                                }
                                let reply = probe_shard(
                                    name,
                                    address,
                                    credentials.as_ref(),
                                    channels,
                                    health_timeout,
                                )
                                .await;
                                let Some((reply, proven)) = reply else {
                                    update_shard_failure(
                                        shard_states,
                                        name,
                                        &format!(
                                            "{address} stopped answering as the shard (no \
                                             answer, unhealthy, or no valid proof); restart or \
                                             recover it"
                                        ),
                                        failure_threshold,
                                        on_failure,
                                    )
                                    .await;
                                    return;
                                };
                                // Answering, but its current call has run past
                                // the limit: stuck, not busy (a restart is
                                // still noticed first).
                                let stuck = config.is_stuck(reply.busy_ms);
                                // A joined shard that proved (over the
                                // nonce) it no longer serves this root -- it
                                // let this root go, or joined another --
                                // refuses every call the pipeline makes,
                                // however healthy it says it is.
                                let not_held = proven
                                    && reply.holder_checked
                                    && credentials
                                        .as_ref()
                                        .is_some_and(|c| reply.holder_root != c.root_id);
                                // A failed check (stuck, unhealthy, or not
                                // this root's) -- unless it is a NEW
                                // process, which is judged a restart first.
                                // Not holding the layers it was set up with
                                // (a reload wiped them and then failed): it
                                // cannot serve its stage, healthy or not.
                                let layers_lost = layers_missing(
                                    expected_layers.get(name.as_str()),
                                    &reply,
                                );
                                let failed_check =
                                    stuck || !reply.healthy || not_held || layers_lost;
                                let outcome = {
                                    let mut states = shard_states.lock().await;
                                    match states.get_mut(name) {
                                        Some(s) => {
                                            record_answer(s, &reply.instance_id, failed_check)
                                        }
                                        None => AnswerOutcome::Other,
                                    }
                                };
                                if outcome == AnswerOutcome::Stuck {
                                    let why = if stuck {
                                        format!(
                                            "one call has held it for {} s (past \
                                             max_busy_secs): it is stuck -- restart that shard",
                                            reply.busy_ms / 1000
                                        )
                                    } else if layers_lost {
                                        format!(
                                            "it holds {} layer(s) of {}..{}, not the \
                                             layers it was set up with: reload it",
                                            reply.layers_loaded,
                                            reply.layer_start,
                                            reply.layer_end
                                        )
                                    } else if not_held {
                                        match reply.holder_root.as_str() {
                                            "" => "it no longer belongs to this root (it let \
                                                   this root go: check that it can reach the \
                                                   root's Join port); it accepts this root's \
                                                   calls again once it re-joins"
                                                .to_string(),
                                            other => format!(
                                                "it now belongs to root {other}, not this \
                                                 one; it refuses this root's calls"
                                            ),
                                        }
                                    } else {
                                        "it answers but reports itself unhealthy".to_string()
                                    };
                                    update_shard_failure(
                                        shard_states,
                                        name,
                                        &why,
                                        failure_threshold,
                                        on_failure,
                                    )
                                    .await;
                                    return;
                                }
                                // Answering, but as a NEW process: it lost the
                                // layers it was loaded with -- a failure to
                                // recover, not a healthy shard.
                                if outcome == AnswerOutcome::NewlyRestarted {
                                    tracing::warn!(
                                        "shard '{name}' failed: it restarted and lost the layers \
                                         it was loaded with; recover it or restart the root"
                                    );
                                    if let Some(cb) = on_failure.as_ref() {
                                        cb(name, ShardStatus::Failed);
                                    }
                                }
                            }
                        }));
                        // A stop (or the monitor dropped) ends the round at
                        // once: no recovery is queued for a model that is gone.
                        tokio::select! {
                            _ = round => {}
                            _ = rx.changed() => {
                                break;
                            }
                        }
                    }
                }
            }
        }))
    }

    /// A handle fault recovery keeps to report a reloaded shard (see
    /// [`Self::shard_recovered`]) without holding the monitor.
    pub(crate) fn recovered_marker(&self) -> RecoveredMarker {
        RecoveredMarker(Arc::clone(&self.shard_states))
    }

    /// A recovery reloaded `name` into the process `instance_id`
    /// ([`RecoveredShard::instance_id`]), reached at `address`: that process,
    /// there, is the one to watch from now on. An empty id (an older shard)
    /// means "whichever process answers next". `address` is where the stage
    /// is connected now -- for a shard that moved (see
    /// [`Self::with_moved_shards`]) its new address, or the monitor would
    /// keep reporting it as moved.
    pub async fn shard_recovered(&self, name: &str, instance_id: &str, address: &str) {
        self.recovered_marker()
            .shard_recovered(name, instance_id, None, Some(address))
            .await;
    }

    /// Stop the health monitor
    pub fn stop(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(true);
        }
    }

    /// Get current cluster health snapshot
    pub async fn cluster_health(&self) -> ClusterHealth {
        let states = self.shard_states.lock().await;
        let shards: Vec<ShardHealthState> = states.values().cloned().collect();
        let failed_shards: Vec<String> = shards
            .iter()
            .filter(|s| s.status == ShardStatus::Failed)
            .map(|s| s.name.clone())
            .collect();
        let all_healthy =
            failed_shards.is_empty() && shards.iter().all(|s| s.status == ShardStatus::Healthy);
        ClusterHealth {
            shards,
            all_healthy,
            failed_shards,
        }
    }

    /// Get status of a specific shard
    pub async fn shard_status(&self, name: &str) -> Option<ShardStatus> {
        let states = self.shard_states.lock().await;
        states.get(name).map(|s| s.status)
    }

    /// Check if all shards are healthy
    pub async fn all_healthy(&self) -> bool {
        let states = self.shard_states.lock().await;
        states.values().all(|s| s.status == ShardStatus::Healthy)
    }
}

impl Drop for HealthMonitor {
    /// A dropped monitor stops checking (its task would otherwise outlive
    /// the cluster it watches).
    fn drop(&mut self) {
        self.stop();
    }
}

/// Record a `Health` answer from the process `instance_id` (empty from an
/// older shard). `true` when it is a DIFFERENT process than last seen: the
/// shard restarted and lost its layers, so it is marked failed.
///
/// `instance_id` in the state is the process the shard was LOADED as: it
/// stays put, so a restarted shard reads as failed on every check (not just
/// the first) until a recovery calls [`HealthMonitor::shard_recovered`].
/// The return is `true` only on the check that first sees the change.
fn record_healthy(s: &mut ShardHealthState, instance_id: &str) -> bool {
    let now = std::time::Instant::now();
    s.total_checks += 1;
    s.last_check_time = Some(now);
    if s.instance_id.is_none() && !instance_id.is_empty() {
        s.instance_id = Some(instance_id.to_string());
    }
    // A process not seen answering before (a restart -- even one of a
    // shard already marked failed while it was down) is reported.
    let new_process =
        !instance_id.is_empty() && s.last_seen_instance.as_deref() != Some(instance_id);
    if !instance_id.is_empty() {
        s.last_seen_instance = Some(instance_id.to_string());
    }
    if new_process {
        s.processes_seen += 1;
    }
    if is_restart(s, instance_id) {
        let report = s.status != ShardStatus::Failed || new_process;
        s.total_failures += 1;
        s.status = ShardStatus::Failed;
        return report;
    }
    s.consecutive_failures = 0;
    s.status = ShardStatus::Healthy;
    s.last_healthy_time = Some(now);
    false
}

/// The monitor's connection to each shard: the channel and the literal
/// address it reaches.
/// (By shard name: the channel, the literal it reached, and the address it
/// was opened for.)
type ShardChannels = std::sync::Mutex<
    HashMap<
        String,
        (
            tonic::transport::Channel,
            Option<std::net::SocketAddr>,
            String,
        ),
    >,
>;

/// One health check of `name` at `address`: its `Health` answer, or `None`
/// when it is unreachable, silent or not the shard (another secret, no
/// proof at a joined address, a relay). With the root's credentials the
/// Health carries a fresh nonce and a joined shard must prove its id, so an
/// endpoint repeating it is not taken for the shard. The connection is
/// kept for the next check; bounded by `timeout`. With the answer, whether
/// it was PROVEN (its figures, the holder too, are then trustworthy).
async fn probe_shard(
    name: &str,
    address: &str,
    credentials: Option<&super::shard_auth::ShardCredentials>,
    channels: &ShardChannels,
    timeout: Duration,
) -> Option<(super::proto::HealthResponse, bool)> {
    // A connection to where the shard was before it moved is not reused.
    let cached = super::lock(channels)
        .get(name)
        .filter(|(_, _, at)| at == address)
        .map(|(channel, dialed, _)| (channel.clone(), *dialed));
    let attempt = async {
        match cached {
            Some((channel, dialed)) => {
                super::shard_auth::reprobe(channel, dialed, address, credentials, timeout).await
            }
            None => {
                super::shard_auth::connect_tuned(address, credentials, timeout, timeout, |e| {
                    e.timeout(timeout)
                })
                .await
            }
        }
    };
    // Each resolved address gets its own `timeout` to connect (a name with a
    // blackholed first address must still reach its next, as setup and
    // recovery do); the whole check is bounded at a few of them.
    let result = tokio::time::timeout(timeout.saturating_mul(PROBE_ADDRESSES), attempt).await;
    let mut channels = super::lock(channels);
    match result {
        // An answer -- healthy or not: the caller judges a restart first,
        // then counts an unhealthy one as a failed check.
        Ok(Ok(conn)) if conn.mismatch.is_none() => {
            channels.insert(
                name.to_string(),
                (conn.channel, conn.dialed, address.to_string()),
            );
            Some((conn.health, conn.proven))
        }
        _ => {
            // Dialed afresh next time (the shard may have moved or restarted).
            channels.remove(name);
            None
        }
    }
}

/// Whether `reply` lacks the layers its shard was set up with (`expected`;
/// `None`: nothing to compare with).
fn layers_missing(
    expected: Option<&std::ops::Range<usize>>,
    reply: &super::proto::HealthResponse,
) -> bool {
    expected.is_some_and(|r| {
        reply.layer_start as usize != r.start
            || reply.layer_end as usize != r.end
            || reply.layers_loaded as usize != r.len()
    })
}

/// How many of a shard name's resolved addresses one health check can try
/// in full (each bounded by the health timeout) before it gives up.
const PROBE_ADDRESSES: u32 = 3;

/// See [`HealthMonitor::recovered_marker`].
#[derive(Clone)]
pub(crate) struct RecoveredMarker(Arc<Mutex<HashMap<String, ShardHealthState>>>);

impl RecoveredMarker {
    /// The process `name`'s layers were loaded into (the monitor's
    /// baseline), if known.
    pub(crate) async fn loaded_instance(&self, name: &str) -> Option<String> {
        self.0
            .lock()
            .await
            .get(name)
            .and_then(|s| s.instance_id.clone())
    }

    /// Whether the monitor reports `name` failed right now.
    pub(crate) async fn is_failed(&self, name: &str) -> bool {
        self.0
            .lock()
            .await
            .get(name)
            .is_some_and(|s| s.status == ShardStatus::Failed)
    }

    /// How many distinct processes of `name` have answered so far (see
    /// [`ShardHealthState::processes_seen`]): taken when a recovery starts.
    pub(crate) async fn processes_seen(&self, name: &str) -> u64 {
        self.0
            .lock()
            .await
            .get(name)
            .map_or(0, |s| s.processes_seen)
    }

    /// [`HealthMonitor::shard_recovered`]. The shard was just set up
    /// afresh, so it reads healthy at once (a queued duplicate recovery
    /// then finds nothing to do) until the next check says otherwise --
    /// unless, since `since` ([`Self::processes_seen`] when the recovery
    /// started), ANOTHER process has answered as the shard: it restarted
    /// again meanwhile, so the process just loaded is already gone. It then
    /// stays failed (that restart was reported, and recovery runs again)
    /// and `false` is returned.
    ///
    /// `address`: where the recovered stage is connected now (the shard may
    /// have moved), when known.
    pub(crate) async fn shard_recovered(
        &self,
        name: &str,
        instance_id: &str,
        since: Option<u64>,
        address: Option<&str>,
    ) -> bool {
        let mut states = self.0.lock().await;
        let Some(s) = states.get_mut(name) else {
            return true;
        };
        // Superseded (another process answered since the recovery started):
        // nothing it reached is recorded -- the stage keeps the connection
        // (and the baseline) it had, which the requeued recovery replaces.
        let superseded = since.is_some_and(|since| s.processes_seen != since)
            && !instance_id.is_empty()
            && s.last_seen_instance
                .as_deref()
                .is_some_and(|seen| seen != instance_id);
        if superseded {
            s.status = ShardStatus::Failed;
            return false;
        }
        if let Some(address) = address {
            s.address = address.to_string();
        }
        s.instance_id = (!instance_id.is_empty()).then(|| instance_id.to_string());
        s.status = ShardStatus::Healthy;
        s.consecutive_failures = 0;
        true
    }
}

/// The one restart rule: the shard answered as a process other than the one
/// it was loaded into (an empty id -- an older shard -- proves nothing).
fn is_restart(s: &ShardHealthState, instance_id: &str) -> bool {
    !instance_id.is_empty()
        && s.instance_id
            .as_deref()
            .is_some_and(|loaded| loaded != instance_id)
}

/// What [`record_answer`] made of a `Health` answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AnswerOutcome {
    /// The loaded process, but its current call has run past the limit:
    /// counted as a failed check by the caller.
    Stuck,
    /// A different process (it restarted), seen for the first time. (Seen
    /// again, it stays failed in the state and comes back as `Other`.)
    NewlyRestarted,
    /// Recorded; nothing to report.
    Other,
}

/// [`record_healthy`], judging a restart BEFORE a stuck call: a shard
/// answering as a new process lost its layers, however busy it is.
fn record_answer(s: &mut ShardHealthState, instance_id: &str, stuck: bool) -> AnswerOutcome {
    if stuck && !is_restart(s, instance_id) {
        return AnswerOutcome::Stuck;
    }
    if record_healthy(s, instance_id) {
        AnswerOutcome::NewlyRestarted
    } else {
        AnswerOutcome::Other
    }
}

/// Count a failed check of `name`; `why` is logged when it turns Failed
/// (each cause has its own remedy: a dead shard vs a stuck one).
async fn update_shard_failure(
    shard_states: &Mutex<HashMap<String, ShardHealthState>>,
    name: &str,
    why: &str,
    failure_threshold: u32,
    on_failure: &Option<FailureCallback>,
) {
    let (new_status, should_notify) = {
        let mut states = shard_states.lock().await;
        let Some(s) = states.get_mut(name) else {
            return;
        };
        s.total_checks += 1;
        s.total_failures += 1;
        s.consecutive_failures += 1;
        s.last_check_time = Some(std::time::Instant::now());

        // Failed stays Failed (a restart is marked Failed with no failed
        // checks counted): only a healthy answer from the loaded process,
        // or a recovery, clears it -- a missed probe while a recovery
        // retry waits must not turn it Degraded and void that retry.
        let (new_status, should_notify) =
            if s.consecutive_failures >= failure_threshold || s.status == ShardStatus::Failed {
                let old = s.status;
                s.status = ShardStatus::Failed;
                (ShardStatus::Failed, old != ShardStatus::Failed)
            } else {
                s.status = ShardStatus::Degraded;
                (ShardStatus::Degraded, false)
            };
        (new_status, should_notify)
    };

    if should_notify {
        tracing::warn!("shard '{name}' failed: {why}");
        if let Some(cb) = on_failure.as_ref() {
            cb(name, new_status);
        }
    }
}

/// Manages reconnection and layer reloading for failed shards, for callers
/// driving shards themselves. (A cluster built by the coordinator recovers
/// its stages on its own -- `[fault_tolerance]` -- and does not use this.)
pub struct RecoveryManager {
    config: FaultConfig,
    /// The root's proof to shards that joined it (see
    /// [`super::shard_auth`]); `None` for shards listed without a secret.
    credentials: Option<super::shard_auth::ShardCredentials>,
    /// Bound on the Configure (a GPU shard sets up its device in it).
    request_timeout: Duration,
    /// Bound on the whole layer reload.
    load_timeout: Duration,
}

/// [`RecoveryManager`]'s Configure bound by default: the cluster's default
/// `request_timeout_secs`.
const RECOVERY_REQUEST_TIMEOUT: Duration = Duration::from_secs(30);

/// [`RecoveryManager`]'s reload bound by default.
const RECOVERY_LOAD_TIMEOUT: Duration = Duration::from_secs(3600);

impl RecoveryManager {
    /// Create a new recovery manager with the given configuration.
    ///
    /// `credentials` is the root's proof to its shards: a shard that joined
    /// a cluster accepts the reconfigure and reload only with it (see
    /// [`super::shard_auth`]). Pass `None` only for shards listed without a
    /// secret.
    pub fn new(
        config: FaultConfig,
        credentials: Option<super::shard_auth::ShardCredentials>,
    ) -> Self {
        Self {
            config,
            credentials,
            request_timeout: RECOVERY_REQUEST_TIMEOUT,
            load_timeout: RECOVERY_LOAD_TIMEOUT,
        }
    }

    /// Bound the Configure by `request` (by default 30 s, as the cluster's
    /// `request_timeout_secs`) and the layer reload by `load` (by default an
    /// hour), so a wedged shard fails the recovery instead of hanging it.
    pub fn with_timeouts(mut self, request: Duration, load: Duration) -> Self {
        self.request_timeout = request;
        self.load_timeout = load;
        self
    }

    /// Attempt to recover a failed shard by reconnecting
    pub async fn recover_connection(
        &self,
        address: &str,
    ) -> DistributedResult<super::shard_auth::ShardClient> {
        Ok(self.reconnect(address).await?.client)
    }

    /// Reconnect, keeping the instance id the shard answered as.
    async fn reconnect(&self, address: &str) -> DistributedResult<RecoveredShard> {
        let retry_delay = self.config.retry_delay();
        let mut last_err = None;

        // The connect is bounded like a health check; the back-off between
        // attempts is separate (`retry_delay`).
        let connect_timeout = Duration::from_secs(self.config.health_timeout_secs.max(1));
        // The first attempt plus `max_retries` retries, as the coordinator's
        // own recovery counts them (with 0, monitor only, a recovery asked
        // for by hand still makes its one attempt).
        let attempts = self.config.max_retries.saturating_add(1);
        for attempt in 0..attempts {
            // A shard that accepts TCP before its service answers (still
            // starting) is retried like one that refuses the connection. A
            // token is minted for the (possibly restarted) shard's new id.
            let attempt_result = super::shard_auth::connect(
                address,
                self.credentials.as_ref(),
                connect_timeout,
                connect_timeout,
            )
            .await
            // A shard whose proof was not trusted -- or that joined and sent
            // none (`ShardCredentials::must_prove`) -- is not reconnected:
            // it is not the shard the layers belong to.
            .and_then(|c| {
                // Its current call has held it past the limit: a Configure
                // would only queue behind it. Only a restart frees it.
                if self.config.is_stuck(c.health.busy_ms) {
                    return Err(FaultConfig::stuck_error(
                        &format!("shard at {address}"),
                        c.health.busy_ms,
                    ));
                }
                // A joined shard's address answering WITHOUT a proof: most
                // likely the shard still starting (or another process on
                // the port for a moment) -- retried, unlike a proof that
                // does not verify (another secret, NAT: permanent).
                if c.mismatch.is_some() && c.health.proof.is_empty() {
                    return Err(DistributedError::Shard(format!(
                        "shard at {address} answered without proving the cluster secret"
                    )));
                }
                let instance_id = c.health.instance_id.clone();
                c.into_client().map(|client| RecoveredShard {
                    client,
                    instance_id,
                })
            });
            match attempt_result {
                Ok(recovered) => return Ok(recovered),
                // A bad address or scheme, another secret, NAT: permanent,
                // so reported at once rather than after every retry.
                Err(e @ DistributedError::Config(_)) => return Err(e),
                Err(e) => {
                    last_err = Some(e);
                    if attempt + 1 < attempts {
                        tokio::time::sleep(retry_delay).await;
                    }
                }
            }
        }

        Err(match last_err {
            Some(e) => DistributedError::Shard(format!(
                "failed to reconnect to {address} after {attempts} attempt(s): {e}"
            )),
            None => DistributedError::Shard(format!("failed to reconnect to {address}")),
        })
    }

    /// Full shard recovery: reconnect + reconfigure + reload layers.
    /// Returns the new client and the process it reloaded (hand that to
    /// [`HealthMonitor::shard_recovered`]).
    pub async fn recover_shard(
        &self,
        address: &str,
        configure_request: ConfigureRequest,
        layer_data: Vec<LayerData>,
    ) -> DistributedResult<RecoveredShard> {
        let RecoveredShard {
            mut client,
            instance_id,
        } = self.reconnect(address).await?;

        // The checks the coordinator's own recovery makes: bounded (a
        // wedged shard must not hang the call), a stale session reported as
        // the clock drift it is, and a mixed-version shard refused.
        let expected = configure_request.protocol_version;
        let mut configure = tonic::Request::new(configure_request);
        configure.set_timeout(self.request_timeout);
        let configured = client
            .configure(configure)
            .await
            .map_err(|s| {
                if let Some(drift) =
                    super::shard_auth::drift_message(&format!("shard at {address}"), &s)
                {
                    return DistributedError::Shard(drift);
                }
                DistributedError::Shard(format!("failed to configure shard during recovery: {s}"))
            })?
            .into_inner();
        if configured.protocol_version != super::PROTOCOL_VERSION
            || expected != super::PROTOCOL_VERSION
        {
            return Err(DistributedError::Shard(format!(
                "shard at {address} speaks distributed protocol {} (asked for {expected}) but \
                 this coordinator speaks {}; mixed versions would produce wrong output",
                configured.protocol_version,
                super::PROTOCOL_VERSION
            )));
        }

        let stream = futures::stream::iter(layer_data);
        let mut load = tonic::Request::new(stream);
        load.set_timeout(self.load_timeout);
        tokio::time::timeout(self.load_timeout, client.load_layers(load))
            .await
            .map_err(|_| {
                DistributedError::Shard(format!(
                    "reloading the layers of shard at {address} took over {:?}; recovery gave up",
                    self.load_timeout
                ))
            })?
            .map_err(|e| {
                DistributedError::Shard(format!("failed to load layers during recovery: {}", e))
            })?;

        Ok(RecoveredShard {
            client,
            instance_id,
        })
    }
}

/// A shard brought back by [`RecoveryManager::recover_shard`].
pub struct RecoveredShard {
    /// The new connection (carrying a session token when the shard joined).
    pub client: super::shard_auth::ShardClient,
    /// The process now holding the layers (empty from an older shard).
    pub instance_id: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fresh shard state named "a", loaded into `loaded` (if known).
    fn state(status: ShardStatus, loaded: Option<&str>) -> ShardHealthState {
        ShardHealthState {
            name: "a".into(),
            address: "127.0.0.1:1".into(),
            status,
            consecutive_failures: 0,
            total_checks: 0,
            total_failures: 0,
            last_check_time: None,
            last_healthy_time: None,
            instance_id: loaded.map(str::to_string),
            last_seen_instance: None,
            processes_seen: 0,
            reported_move: None,
        }
    }

    /// A shard answering as a NEW process restarted and lost its layers: a
    /// failure, not a healthy check.
    #[test]
    fn a_restarted_shard_is_not_healthy() {
        let mut s = state(ShardStatus::Unknown, None);
        assert!(!record_healthy(&mut s, "run-1"));
        assert_eq!(s.status, ShardStatus::Healthy);
        assert!(!record_healthy(&mut s, "run-1"));
        assert!(record_healthy(&mut s, "run-2"), "a new process");
        assert_eq!(s.status, ShardStatus::Failed);
        // Still failed on the next check (its layers are still gone)...
        assert!(!record_healthy(&mut s, "run-2"));
        assert_eq!(s.status, ShardStatus::Failed);
        // Already failed, it restarts AGAIN (a newer process): reported, so
        // recovery is asked to run for it.
        let mut again = s.clone();
        assert!(
            record_healthy(&mut again, "run-3"),
            "a newer process while failed"
        );
        // ...until a recovery says the new process is the one to watch.
        s.instance_id = None;
        assert!(!record_healthy(&mut s, "run-2"));
        assert_eq!(s.status, ShardStatus::Healthy);
        // An older shard (no id) is judged on its answer alone.
        let mut old = ShardHealthState {
            instance_id: None,
            last_seen_instance: None,
            processes_seen: 0,
            reported_move: None,
            ..s.clone()
        };
        assert!(!record_healthy(&mut old, ""));
    }

    /// A stuck call is a failed check -- but a shard answering as a NEW
    /// process is reported as restarted first, however busy it is.
    #[test]
    fn a_restart_is_judged_before_a_stuck_call() {
        let mut s = state(ShardStatus::Healthy, Some("run-1"));
        assert_eq!(record_answer(&mut s, "run-1", true), AnswerOutcome::Stuck);
        assert_eq!(s.status, ShardStatus::Healthy, "the caller counts it");
        assert_eq!(record_answer(&mut s, "run-1", false), AnswerOutcome::Other);
        assert_eq!(
            record_answer(&mut s, "run-2", true),
            AnswerOutcome::NewlyRestarted
        );
        assert_eq!(s.status, ShardStatus::Failed);
        assert_eq!(record_answer(&mut s, "run-2", true), AnswerOutcome::Other);
        assert_eq!(s.status, ShardStatus::Failed);
    }

    /// Seeded with the process the layers were loaded into, the monitor
    /// sees a restart on its very first check (none is taken as baseline).
    #[test]
    fn a_seeded_baseline_catches_a_restart_before_the_first_check() {
        let monitor = HealthMonitor::new(FaultConfig::default()).with_loaded_instances([
            ("a".to_string(), "run-1".to_string()),
            ("old".to_string(), String::new()),
        ]);
        assert_eq!(monitor.loaded.get("a").map(String::as_str), Some("run-1"));
        assert!(!monitor.loaded.contains_key("old"), "no id, no baseline");
        let mut s = ShardHealthState {
            name: "a".into(),
            address: "127.0.0.1:1".into(),
            status: ShardStatus::Unknown,
            consecutive_failures: 0,
            total_checks: 0,
            total_failures: 0,
            last_check_time: None,
            last_healthy_time: None,
            instance_id: monitor.loaded.get("a").cloned(),
            last_seen_instance: None,
            processes_seen: 0,
            reported_move: None,
        };
        assert!(
            record_healthy(&mut s, "run-2"),
            "restarted before any check"
        );
        assert_eq!(s.status, ShardStatus::Failed);
    }

    /// A shard that accepts TCP before its service answers (still starting)
    /// is retried, not given up on at the first failed health probe.
    #[tokio::test]
    async fn recovery_retries_a_shard_that_is_still_starting() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        // The port is held (connects succeed) but nothing answers yet.
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(1500)).await;
            let _ = super::super::ShardServer::new("late", false)
                .serve_on(listener)
                .await;
        });
        let manager = RecoveryManager::new(
            FaultConfig {
                max_retries: 5,
                retry_delay_secs: 1,
                health_timeout_secs: 1,
                ..FaultConfig::default()
            },
            None,
        );
        manager
            .recover_connection(&addr)
            .await
            .expect("reconnected once the shard answered");
    }

    #[test]
    fn test_fault_config_defaults() {
        let config = FaultConfig::default();
        assert_eq!(config.health_interval_secs, 5);
        assert_eq!(config.failure_threshold, 3);
        assert_eq!(config.max_retries, 10);
        assert_eq!(config.retry_delay_secs, 2);
        assert_eq!(config.health_timeout_secs, 5);
    }

    #[test]
    fn test_shard_status_transitions() {
        // Healthy -> Degraded: after 1 failure
        let mut state = ShardHealthState {
            name: "s1".into(),
            address: "localhost:50051".into(),
            status: ShardStatus::Healthy,
            consecutive_failures: 0,
            total_checks: 10,
            total_failures: 0,
            last_check_time: None,
            last_healthy_time: None,
            instance_id: None,
            last_seen_instance: None,
            processes_seen: 0,
            reported_move: None,
        };
        state.consecutive_failures = 1;
        state.status = ShardStatus::Degraded;
        assert_eq!(state.status, ShardStatus::Degraded);

        // Degraded -> Failed: after reaching threshold
        state.consecutive_failures = 3;
        state.status = ShardStatus::Failed;
        assert_eq!(state.status, ShardStatus::Failed);
    }

    #[test]
    fn test_cluster_health_snapshot() {
        let shards = vec![
            ShardHealthState {
                name: "a".into(),
                address: "h1:50051".into(),
                status: ShardStatus::Healthy,
                consecutive_failures: 0,
                total_checks: 5,
                total_failures: 0,
                last_check_time: None,
                last_healthy_time: None,
                instance_id: None,
                last_seen_instance: None,
                processes_seen: 0,
                reported_move: None,
            },
            ShardHealthState {
                name: "b".into(),
                address: "h2:50051".into(),
                status: ShardStatus::Failed,
                consecutive_failures: 3,
                total_checks: 5,
                total_failures: 3,
                last_check_time: None,
                last_healthy_time: None,
                instance_id: None,
                last_seen_instance: None,
                processes_seen: 0,
                reported_move: None,
            },
        ];
        let health = ClusterHealth {
            all_healthy: false,
            failed_shards: vec!["b".into()],
            shards: shards.clone(),
        };
        assert!(!health.all_healthy);
        assert_eq!(health.failed_shards, vec!["b"]);
        assert_eq!(health.shards.len(), 2);
    }

    #[test]
    fn test_recovery_manager_creation() {
        let config = FaultConfig::default();
        let _manager = RecoveryManager::new(config, None);
    }

    /// A shard marked Failed (a restart: no failed checks counted) stays
    /// Failed through a missed probe -- turning Degraded would void the
    /// recovery retry waiting for it.
    #[tokio::test]
    async fn a_failed_shard_stays_failed_through_a_missed_probe() {
        let states = Mutex::new(HashMap::from([(
            "a".to_string(),
            state(ShardStatus::Failed, Some("p1")),
        )]));
        update_shard_failure(&states, "a", "timed out", 3, &None).await;
        assert_eq!(states.lock().await["a"].status, ShardStatus::Failed);
        // A healthy shard missing one probe is only Degraded.
        let states = Mutex::new(HashMap::from([(
            "a".to_string(),
            state(ShardStatus::Healthy, Some("p1")),
        )]));
        update_shard_failure(&states, "a", "timed out", 3, &None).await;
        assert_eq!(states.lock().await["a"].status, ShardStatus::Degraded);
    }

    /// A recovery whose shard restarted AGAIN while it ran (another process
    /// answered meanwhile) does not mark it healthy; one that saw only the
    /// process it loaded does.
    #[tokio::test]
    async fn a_restart_during_recovery_keeps_the_shard_failed() {
        let marker = RecoveredMarker(Arc::new(Mutex::new(HashMap::from([(
            "a".to_string(),
            state(ShardStatus::Failed, Some("p1")),
        )]))));
        let seen = |id: &str| {
            let marker = marker.clone();
            let id = id.to_string();
            async move {
                let mut states = marker.0.lock().await;
                record_healthy(states.get_mut("a").unwrap(), &id);
            }
        };
        seen("p2").await;
        let since = marker.processes_seen("a").await;
        // Only p2 (the process being loaded) answers meanwhile: recovered.
        seen("p2").await;
        assert!(marker.shard_recovered("a", "p2", Some(since), None).await);
        assert!(!marker.is_failed("a").await);

        // Recovery of p2 starts; p3 answers before it ends.
        marker.0.lock().await.get_mut("a").unwrap().status = ShardStatus::Failed;
        let since = marker.processes_seen("a").await;
        seen("p3").await;
        assert!(!marker.shard_recovered("a", "p2", Some(since), None).await);
        assert!(marker.is_failed("a").await, "p2 is gone: still failed");
    }

    /// A stop during a probe round ends the round at once (no failure is
    /// reported, nor a recovery queued, for a model that is gone) -- not
    /// after every probe in it has timed out.
    #[tokio::test]
    async fn a_stop_ends_a_probe_round_at_once() {
        // Accepts connections, never answers: each probe waits its timeout.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        tokio::spawn(async move {
            let mut held = Vec::new();
            while let Ok((conn, _)) = listener.accept().await {
                held.push(conn);
            }
        });
        let reported = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let seen = Arc::clone(&reported);
        let mut monitor = HealthMonitor::new(FaultConfig {
            health_interval_secs: 1,
            health_timeout_secs: 10,
            failure_threshold: 1,
            ..FaultConfig::default()
        })
        .on_failure(move |_, _| {
            seen.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        });
        let handle = monitor.start(vec![("a".into(), addr)]).unwrap();
        // Into the first round (it starts after one interval).
        tokio::time::sleep(Duration::from_millis(1500)).await;
        monitor.stop();
        tokio::time::timeout(Duration::from_secs(2), handle)
            .await
            .expect("the round ended with the stop, not its 10 s timeout")
            .unwrap();
        assert_eq!(reported.load(std::sync::atomic::Ordering::SeqCst), 0);
    }

    /// A shard answering without the layers it was set up with -- another
    /// range, or not all of it -- fails its check; one holding them passes.
    #[test]
    fn a_shard_without_its_layers_fails_its_check() {
        let reply = |start, end, loaded| super::super::proto::HealthResponse {
            healthy: true,
            layer_start: start,
            layer_end: end,
            layers_loaded: loaded,
            ..Default::default()
        };
        let expected = 4..8;
        assert!(!layers_missing(Some(&expected), &reply(4, 8, 4)));
        assert!(layers_missing(Some(&expected), &reply(4, 8, 0)), "wiped");
        assert!(
            layers_missing(Some(&expected), &reply(0, 0, 0)),
            "unconfigured"
        );
        assert!(
            layers_missing(Some(&expected), &reply(0, 4, 4)),
            "another range"
        );
        assert!(!layers_missing(None, &reply(0, 0, 0)), "nothing to compare");
    }

    /// A shard that moved (its stage still connected at the old address) is
    /// reported failed at once -- however healthy it is where it is now --
    /// so recovery reconnects the stage there; once it has, it is not
    /// reported again.
    #[tokio::test]
    async fn a_moved_shard_is_reported_for_reconnection() {
        let reported = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let seen = Arc::clone(&reported);
        let moved = super::super::shard_auth::MovedShards::default();
        moved.record("a", "127.0.0.1:1", "127.0.0.1:2");
        let mover = moved.clone();
        let mut monitor = HealthMonitor::new(FaultConfig {
            health_interval_secs: 1,
            health_timeout_secs: 1,
            ..FaultConfig::default()
        })
        .with_moved_shards(moved)
        .on_failure(move |_, status| {
            assert_eq!(status, ShardStatus::Failed);
            seen.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        });
        let _task = monitor
            .start(vec![("a".into(), "127.0.0.1:1".into())])
            .unwrap();
        tokio::time::sleep(Duration::from_millis(2500)).await;
        assert_eq!(
            reported.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "reported once, not every check"
        );
        // Still failed (its recovery gave up, say), it moves AGAIN: that new
        // address is reported too.
        mover.record("a", "127.0.0.1:2", "127.0.0.1:3");
        tokio::time::sleep(Duration::from_millis(1500)).await;
        assert_eq!(reported.load(std::sync::atomic::Ordering::SeqCst), 2);
        // Recovery reconnected the stage at the new address: no longer moved.
        monitor
            .recovered_marker()
            .shard_recovered("a", "", None, Some("127.0.0.1:3"))
            .await;
        assert_eq!(monitor.shard_status("a").await, Some(ShardStatus::Healthy));
        monitor.stop();
    }
}
