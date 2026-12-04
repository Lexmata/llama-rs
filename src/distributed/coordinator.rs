//! Coordinator for distributed inference
//!
//! The coordinator loads the GGUF model, partitions layers across shards,
//! streams weight tensors to each shard, and builds the `DistributedModel`
//! for inference.

use std::ops::Range;
use std::sync::Arc;

use crate::model::layers::{Attention, Linear, NormLayer};
use crate::model::{Architecture, ModelError, ModelLoader, ModelPlan, RopeType};

use super::config::{ClusterConfig, ShardSpec};
use super::model::{CoordinatorHead, DistributedModel};
use super::pipeline::{PipelineExecutor, ShardConnection};
use super::proto::{ConfigureRequest, LayerData, LoadLocalRequest, NamedTensor};
use super::tensor_transfer::tensor_to_proto;
use super::{DistributedError, DistributedResult};

/// Orchestrates the distributed inference cluster.
///
/// Responsible for:
/// - Connecting to shard servers
/// - Loading the model and distributing layers
/// - Building the `DistributedModel` for use with `Engine`
pub struct Coordinator {
    config: ClusterConfig,
    /// This root's proof to shards that joined it (with `[discovery]`):
    /// resolved once by discovery and used for every shard connection.
    credentials: Option<super::shard_auth::ShardCredentials>,
    /// Connections planning already opened (to learn an instance id), by
    /// address: setup takes them over instead of dialing and probing again.
    prepared: std::sync::Mutex<Prepared>,
    /// With discovery, the identity check still to run on the gathered
    /// shards -- at the start of setup, BEFORE the model load, so a short or
    /// duplicated membership fails at once rather than after minutes of
    /// loading. The connections it opens are the ones setup takes over; a
    /// shard that restarts during the load is redialed then (its old token
    /// is refused), and its stale `Health` figures only matter until that
    /// Configure, which a restarted shard answers afresh.
    pending: Option<PendingIdentity>,
    /// With `[fault_tolerance]`: how each stage was set up, so a shard that
    /// fails (restarts) can be set up again the same way (see
    /// [`recover_stages`]). Empty otherwise.
    stages: std::sync::Mutex<Vec<StagePlan>>,
}

/// How a pipeline stage was set up: what fault recovery replays on a shard
/// that lost its layers.
struct StagePlan {
    spec: ShardSpec,
    range: Range<usize>,
    model_config: crate::model::ModelConfig,
    num_layers: usize,
    architecture: Architecture,
    reload: Reload,
}

/// How a recovered stage gets its layers back.
enum Reload {
    /// Streamed by the root: just this stage's layers, built from the
    /// checkpoint (memory-mapped) at recovery time -- the root keeps no
    /// layers resident for this.
    Stream(String),
    /// Loaded by the shard from its own disk.
    Local(LoadLocalRequest),
}

/// Stages queued to recover (see `RecoveryShared::queued`).
type Queued = Arc<std::sync::Mutex<std::collections::HashSet<String>>>;

/// Queue stage `name` for recovery -- the ONE way every path does it
/// (the monitor's report, a retry, a superseded recovery): marked queued
/// FIRST, so the loader's idle check never sees it in neither `queued` nor
/// in progress, then sent; a queue already closed (the model is gone)
/// unmarks it.
fn queue_recovery(
    queued: &Queued,
    tx: Option<tokio::sync::mpsc::UnboundedSender<String>>,
    name: &str,
) {
    super::lock(queued).insert(name.to_string());
    let sent = tx.is_some_and(|tx| tx.send(name.to_string()).is_ok());
    if !sent {
        super::lock(queued).remove(name);
    }
}

/// What [`recover_stages`] works with.
struct RecoveryTask {
    /// Replays setup's connect, configure and load (no planning state).
    coordinator: Coordinator,
    stages: Vec<StagePlan>,
    /// The pipeline's stage clients: a recovered shard's goes here.
    slots: super::pipeline::ClientSlots,
    marker: super::fault::RecoveredMarker,
    fault: super::fault::FaultConfig,
    /// Names of shards the health monitor found failed.
    failed: tokio::sync::mpsc::UnboundedReceiver<String>,
    /// To try a failed recovery again later (weak: never keeps it alive).
    requeue: tokio::sync::mpsc::WeakUnboundedSender<String>,
    /// Where joined shards that moved are reached now.
    moved: super::shard_auth::MovedShards,
    /// Shared with the monitor's report (see [`queue_recovery`]).
    queued: Queued,
}

/// Fault recovery for a `[fault_tolerance]` cluster: each shard the health
/// monitor reports failed is set up again exactly as setup did -- dialed
/// with the root's credentials (a restarted shard proves its new id),
/// configured, and given its layers back (streamed from the root's copy of
/// the model, or loaded from the shard's own disk) -- and its connection is
/// swapped into the pipeline. Sequences the shard held are gone (their KV
/// was in the old process): those requests fail; new ones run. A shard
/// stuck in a call is left for its operator to restart (it is retried).
async fn recover_stages(task: RecoveryTask) {
    let RecoveryTask {
        coordinator,
        stages,
        slots,
        marker,
        fault,
        mut failed,
        requeue,
        moved,
        queued,
    } = task;
    let shared = Arc::new(RecoveryShared {
        coordinator,
        slots,
        marker,
        fault,
        moved,
        loader: tokio::sync::Mutex::new(None),
        queued,
        streams: tokio::sync::Semaphore::new(MAX_CONCURRENT_LAYER_STREAMS),
        attempts: Default::default(),
        waiting_since: Default::default(),
    });
    let stages: Arc<Vec<StagePlan>> = Arc::new(stages);
    // One recovery per stage at a time; different stages recover at once
    // (one long reload does not hold up the others).
    // Per stage being recovered: whether the monitor reported it AGAIN
    // meanwhile -- acted on when that recovery ends (a recovery that gives
    // up must not swallow a newer report).
    let in_progress: Arc<std::sync::Mutex<std::collections::HashMap<String, bool>>> =
        Arc::default();
    // Every recovery in flight: dropped (aborting them) when the queue
    // closes -- the model, and its monitor, are gone; nothing may go on
    // reconfiguring shards for a pipeline nobody uses.
    let mut running = tokio::task::JoinSet::new();
    while let Some(name) = failed.recv().await {
        // Reap the finished ones (their results are logged where they end).
        while running.try_join_next().is_some() {}
        let Some(stage) = stages.iter().position(|p| p.spec.name == name) else {
            super::lock(&shared.queued).remove(&name);
            continue;
        };
        {
            let mut in_progress = super::lock(&in_progress);
            // Queued no more: in progress now (moved under the in_progress
            // lock, so the loader's idle check never sees it in neither).
            super::lock(&shared.queued).remove(&name);
            if let Some(reported_again) = in_progress.get_mut(&name) {
                *reported_again = true;
                continue;
            }
            in_progress.insert(name.clone(), false);
        }
        let (shared, stages, in_progress, requeue) = (
            Arc::clone(&shared),
            Arc::clone(&stages),
            Arc::clone(&in_progress),
            requeue.clone(),
        );
        running.spawn(async move {
            // A panic in the recovery (a bug, an odd reply) must not leave
            // the stage marked in progress forever -- never recovered again,
            // the checkpoint never released: it is caught, said, and the
            // stage released below like any ended recovery.
            let outcome = futures::FutureExt::catch_unwind(std::panic::AssertUnwindSafe(
                recover_one(&shared, stage, &stages[stage], &requeue),
            ))
            .await;
            let name = &stages[stage].spec.name;
            if outcome.is_err() {
                tracing::error!(
                    "recovery of shard '{name}' panicked; trying it again after \
                     {RECOVERY_COOLDOWN:?}"
                );
                // The monitor reports a failed shard only on a change: tried
                // again after the cooldown, as a recovery that gave up is.
                retry_after_cooldown(&requeue, name);
            }
            let idle = {
                let mut in_progress = super::lock(&in_progress);
                let again = in_progress.remove(name).unwrap_or(false);
                // Reported again while this one ran: looked at once more (a
                // no-op if the stage is healthy now) -- queued before it
                // leaves `in_progress`, so the loader is kept for it.
                if again {
                    queue_recovery(&shared.queued, requeue.upgrade(), name);
                }
                in_progress.is_empty() && super::lock(&shared.queued).is_empty()
            };
            // No recovery left, and none queued or waiting out its retry
            // delay: the checkpoint is not kept open (a later one opens it
            // again). A retry keeps it, so it does not re-open and re-parse
            // the whole checkpoint each attempt.
            if idle {
                let mut loader = shared.loader.lock().await;
                // Decided before this lock: a recovery may have started (and
                // opened the checkpoint) meanwhile -- then it is kept.
                let still_idle =
                    super::lock(&in_progress).is_empty() && super::lock(&shared.queued).is_empty();
                if still_idle {
                    loader.take();
                }
            }
        });
    }
}

/// What every stage's recovery shares.
struct RecoveryShared {
    coordinator: Coordinator,
    /// Where joined shards that moved are reached now: recovery dials the
    /// stage's shard there, not at its planned address.
    moved: super::shard_auth::MovedShards,
    slots: super::pipeline::ClientSlots,
    marker: super::fault::RecoveredMarker,
    fault: super::fault::FaultConfig,
    /// The checkpoint (memory-mapped), opened for streamed reloads and
    /// kept only while a recovery is in progress or scheduled to retry
    /// (shared by concurrent ones and their retries' next attempt);
    /// released when neither is.
    loader: tokio::sync::Mutex<Option<Arc<ModelLoader>>>,
    /// Stages queued to recover again -- a retry waiting out
    /// `retry_delay_secs`, or sent and not yet taken in progress -- so the
    /// loader is kept for them (see `loader`). Taken off under the
    /// in-progress lock as they go in progress.
    queued: Arc<std::sync::Mutex<std::collections::HashSet<String>>>,
    /// Streamed reloads at once: setup's own bound
    /// ([`MAX_CONCURRENT_LAYER_STREAMS`]) -- each holds built and encoded
    /// layers in flight on the root, so many shards failing together must
    /// not multiply that.
    streams: tokio::sync::Semaphore,
    /// Failed recovery attempts so far, per stage (cleared on success and
    /// when it gives up).
    attempts: std::sync::Mutex<std::collections::HashMap<String, u32>>,
    /// Since when each stage's recovery has been waiting out an earlier
    /// load still running on its shard.
    waiting_since: std::sync::Mutex<std::collections::HashMap<String, std::time::Instant>>,
}

/// Recover stage `stage` (`plan`) if the monitor still reports it failed;
/// on failure, queue it again after `[fault_tolerance] retry_delay_secs`, up
/// to `max_retries` times.
async fn recover_one(
    shared: &RecoveryShared,
    stage: usize,
    plan: &StagePlan,
    requeue: &tokio::sync::mpsc::WeakUnboundedSender<String>,
) {
    let name = &plan.spec.name;
    // Only a shard the monitor STILL reports failed: a queued retry (or a
    // second notification) for one that has since recovered must not
    // reconfigure it -- that would wipe a healthy stage's layers and every
    // sequence on it.
    if !shared.marker.is_failed(name).await {
        // Recovered meanwhile: this episode is over, and its retry count
        // and wait must not carry into the stage's next failure.
        super::lock(&shared.attempts).remove(name);
        super::lock(&shared.waiting_since).remove(name);
        return;
    }
    let seen = shared.marker.processes_seen(name).await;
    match recover_stage(shared, plan).await {
        Ok((client, instance_id, reloaded, address)) => {
            super::lock(&shared.attempts).remove(name);
            super::lock(&shared.waiting_since).remove(name);
            // The new client goes in FIRST, so the stage never reads healthy
            // while forwards still take the old one; it goes back out if a
            // newer restart superseded this recovery (forwards then get the
            // "recovering" answer, not a dead process's errors).
            let previous = std::mem::replace(
                &mut *super::write_lock(&shared.slots[stage]),
                super::pipeline::StageClient {
                    client,
                    instance_id: instance_id.clone(),
                },
            );
            if !shared
                .marker
                .shard_recovered(name, &instance_id, Some(seen), Some(&address))
                .await
            {
                *super::write_lock(&shared.slots[stage]) = previous;
                tracing::warn!(
                    "shard '{name}' restarted again while it was being recovered (process \
                     {instance_id} is gone); recovering it once more"
                );
                // Queued again HERE: the monitor reports a new process once,
                // and that report may have arrived while this recovery was
                // already ending -- then nothing else would run it again.
                // (A duplicate of a pending report is a no-op: the stage is
                // in progress, or recovered.)
                queue_recovery(&shared.queued, requeue.upgrade(), name);
                return;
            }
            if reloaded {
                tracing::info!(
                    "shard '{name}' recovered: layers {}..{} reloaded into process {instance_id}",
                    plan.range.start,
                    plan.range.end
                );
            } else {
                tracing::info!(
                    "shard '{name}' answers again as the same process, its layers intact: \
                     reconnected without a reload"
                );
            }
        }
        Err(e) => {
            // Conditions waited out -- tried again later, not counted
            // against `max_retries` (nor answered with "restart it"): an
            // earlier load still running on the shard (its call was
            // cancelled, the load went on), or a shard that no longer
            // belongs to this root (it let it go over a partition, its
            // layers likely intact): it re-joins, and the stage comes back.
            let wait = recovery_wait(&e);
            let still_loading = wait == Some(RecoveryWait::Loading);
            let waiting = wait.is_some();
            // `[fault_tolerance]` max_retries attempts, retry_delay_secs
            // apart; then it waits for the monitor to report the shard again
            // (it restarts: a new process is reported).
            let attempt = if waiting {
                0
            } else {
                let mut attempts = super::lock(&shared.attempts);
                let n = attempts.entry(name.clone()).or_insert(0);
                *n += 1;
                *n
            };
            if waiting {
                // ...but not forever: a load stuck (a hung mount) past the
                // cluster's load timeout -- an hour if none -- needs a restart.
                let limit = shared
                    .coordinator
                    .config
                    .load_timeout()
                    .unwrap_or(std::time::Duration::from_secs(3600));
                let since = *super::lock(&shared.waiting_since)
                    .entry(name.clone())
                    .or_insert_with(std::time::Instant::now);
                if since.elapsed() > limit {
                    if still_loading {
                        tracing::warn!(
                            "shard '{name}' has been in one load for over {limit:?}; recovery \
                             pauses for {RECOVERY_COOLDOWN:?} -- restart it"
                        );
                    } else {
                        tracing::warn!(
                            "shard '{name}' has not belonged to this root for over {limit:?} \
                             ({e}); recovery pauses for {RECOVERY_COOLDOWN:?} -- check that it \
                             can reach this root's Join port, or restart the root"
                        );
                    }
                    super::lock(&shared.waiting_since).remove(name);
                    retry_after_cooldown(requeue, name);
                    return;
                }
                if still_loading {
                    tracing::info!(
                        "shard '{name}' is still finishing an earlier load; recovery tries \
                         again shortly"
                    );
                } else {
                    tracing::info!(
                        "shard '{name}' does not belong to this root right now ({e}); recovery \
                         tries again once it re-joins"
                    );
                }
            } else {
                super::lock(&shared.waiting_since).remove(name);
            }
            // `max_retries` RETRIES after the first attempt.
            let max = shared.fault.max_retries;
            if !waiting && attempt > max {
                tracing::warn!(
                    "recovery of shard '{name}' at {} failed {attempt} times (last: {e}); pausing \
                     for {RECOVERY_COOLDOWN:?}, then trying again -- or restart it (a joined \
                     shard is recovered at the address it joined from: the same --port)",
                    shared.moved.current(&plan.spec.address)
                );
                super::lock(&shared.attempts).remove(name);
                retry_after_cooldown(requeue, name);
                return;
            }
            let delay = shared.fault.retry_delay();
            // A wait is not a failed attempt (said above, at info): no
            // warning counting it against `max_retries`.
            if !waiting {
                tracing::warn!(
                    "recovery of shard '{name}' at {} failed ({attempt}/{max}): {e}; trying \
                     again in {delay:?}",
                    shared.moved.current(&plan.spec.address)
                );
            }
            let (requeue, name) = (requeue.clone(), name.clone());
            // Queued from now until the recovery loop takes it in progress
            // (see `queued`): the loader stays open meanwhile.
            let queued = Arc::clone(&shared.queued);
            super::lock(&queued).insert(name.clone());
            tokio::spawn(async move {
                tokio::time::sleep(delay).await;
                queue_recovery(&queued, requeue.upgrade(), &name);
            });
        }
    }
}

/// Open (memory-map and parse) the checkpoint at `path` on a blocking
/// thread: on a slow or network mount it can take a while, and the runtime
/// meanwhile serves the root's Join service (shards re-join every few
/// seconds; one whose holder stays silent lets it go).
async fn open_checkpoint(path: &str) -> DistributedResult<ModelLoader> {
    let path = path.to_string();
    Ok(
        tokio::task::spawn_blocking(move || ModelLoader::load(&path))
            .await
            .map_err(|e| {
                DistributedError::Shard(format!("opening the checkpoint failed: {e}"))
            })??,
    )
}

/// Why recovery waits rather than counts a failed attempt (see
/// [`recovery_wait`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RecoveryWait {
    /// An earlier load still runs on the shard.
    Loading,
    /// The shard does not belong to this root right now (it re-joins).
    NotHeld,
}

/// A refusal recovery waits out, judged by its gRPC STATUS (kept as such
/// from the shard, never reworded): `PermissionDenied` is the shard's
/// holder check, `Unavailable` with [`super::shard::LOAD_IN_PROGRESS`] its
/// load guard.
fn recovery_wait(e: &DistributedError) -> Option<RecoveryWait> {
    let DistributedError::Status(s) = e else {
        return None;
    };
    match s.code() {
        tonic::Code::PermissionDenied => Some(RecoveryWait::NotHeld),
        tonic::Code::Unavailable if s.message().starts_with(super::shard::LOAD_IN_PROGRESS) => {
            Some(RecoveryWait::Loading)
        }
        _ => None,
    }
}

/// How long recovery pauses after giving up on a stage before it tries
/// again (a fresh round of `max_retries`): the monitor reports a failed
/// shard only on a CHANGE (a new process), so without this a transient
/// fault outlasting the retries -- a link flap -- would leave the stage
/// failed for good, even once the cause is gone.
const RECOVERY_COOLDOWN: std::time::Duration = std::time::Duration::from_secs(300);

/// Queue stage `name` for recovery again after [`RECOVERY_COOLDOWN`] (if
/// recovery is still running then; a stage recovered meanwhile is left
/// alone -- `recover_one` checks it still is failed).
/// The stage does NOT count as queued meanwhile: the checkpoint is released
/// during the cooldown (a shard that never comes back must not keep it
/// mapped for the life of the process), and costs nothing to reopen until
/// the shard answers -- a recovery opens it only once it reached the shard.
fn retry_after_cooldown(requeue: &tokio::sync::mpsc::WeakUnboundedSender<String>, name: &str) {
    let (requeue, name) = (requeue.clone(), name.to_string());
    tokio::spawn(async move {
        tokio::time::sleep(RECOVERY_COOLDOWN).await;
        if let Some(tx) = requeue.upgrade() {
            let _ = tx.send(name);
        }
    });
}

/// Set stage `plan` up again on its shard: the new client, the process it
/// reached, and whether its layers were reloaded (`false`: the SAME process
/// answered with its layers intact -- it only missed checks, or moved -- and
/// is just reconnected, its sequences kept), and the address it was reached
/// at.
async fn recover_stage(
    shared: &RecoveryShared,
    plan: &StagePlan,
) -> DistributedResult<(super::shard_auth::ShardClient, String, bool, String)> {
    let coordinator = &shared.coordinator;
    // The shard where it is reached now (it may have moved since setup).
    let spec = ShardSpec {
        address: shared.moved.current(&plan.spec.address),
        ..plan.spec.clone()
    };
    // A call stuck past the limit would only queue the Configure behind it:
    // that shard needs a restart first (retried until it has one).
    let probe = connect_shard(
        &spec.address,
        coordinator.credentials.as_ref(),
        coordinator.config.connect_timeout(),
        coordinator.config.request_timeout(),
    )
    .await?;
    if shared.fault.is_stuck(probe.health.busy_ms) {
        return Err(super::fault::FaultConfig::stuck_error(
            "it",
            probe.health.busy_ms,
        ));
    }
    // The process the stage was loaded into, still holding its range: it
    // only missed checks (a flapping link). A Configure would wipe it.
    let loaded = shared.marker.loaded_instance(&plan.spec.name).await;
    // With credentials, the id must be PROVEN where a proof is due (a shard
    // that joined, or a listed one that once proved itself); a listed shard
    // without the secret proves nothing, ever, and is judged on its word.
    let proof_due = coordinator.credentials.as_ref().is_some_and(|c| {
        c.must_prove.contains(&spec.address) || c.must_prove.contains(&plan.spec.address)
    });
    // Its proven Health also says which root holds it: one that let this
    // root go is not intact for it, busy or not (the reset check below may
    // only time out on a busy shard -- no verdict on its holder).
    let held_elsewhere = probe.proven
        && probe.health.holder_checked
        && coordinator
            .credentials
            .as_ref()
            .is_some_and(|c| probe.health.holder_root != c.root_id);
    let intact = probe.health.healthy
        && !held_elsewhere
        && (!proof_due || probe.proven)
        && !probe.health.instance_id.is_empty()
        && loaded.as_deref() == Some(probe.health.instance_id.as_str())
        && probe.health.layer_start as usize == plan.range.start
        && probe.health.layer_end as usize == plan.range.end
        && probe.health.layers_loaded as usize == plan.range.len();
    let probe_busy_ms = probe.health.busy_ms;
    let probe_loading = probe.health.loading;
    let probe_holder = probe.health.holder_root.clone();
    let probe = if intact {
        let instance_id = probe.health.instance_id.clone();
        let mut client = probe.into_client()?;
        // Intact only if it still takes THIS root's calls: after a long
        // partition its joiner may have let this root go (Health stays open
        // either way). A harmless guarded call -- releasing a sequence no one
        // uses -- shows it; refused, the stage is set up again (which waits
        // for the shard to be held by this root again).
        let mut check = tonic::Request::new(super::proto::ResetRequest {
            sequence_id: u64::MAX,
        });
        check.set_timeout(coordinator.config.request_timeout());
        // Only a refusal of THIS ROOT (no longer held by it, or its session
        // not accepted) is a verdict to set the stage up again. A timeout is
        // none while a call holds the shard (below), and a transport error
        // -- the link blipping again -- is none either: the stage is intact,
        // and wiping it would lose every live sequence for nothing; recovery
        // tries again shortly.
        // A timeout is no verdict only while the shard says a call holds it
        // (`busy_ms`): one that times out with nothing running is wedged.
        // A load holding the shard's lock counts too (it never marks
        // `busy_ms`: a reload is not a stuck call).
        let busy = probe_busy_ms > 0 || probe_loading;
        let refused = match client.reset_kv_cache(check).await {
            Ok(_) => false,
            Err(s) if s.code() == tonic::Code::DeadlineExceeded => {
                // Busy at the probe, or a forward that started since (it
                // holds the lock the reset waits for): asked again now.
                let busy_now = busy || {
                    let mut ask = tonic::Request::new(super::proto::HealthRequest::default());
                    ask.set_timeout(coordinator.config.request_timeout());
                    client.health(ask).await.is_ok_and(|r| {
                        let r = r.into_inner();
                        r.busy_ms > 0 || r.loading
                    })
                };
                !busy_now
            }
            // A genuine session the shard's clock no longer accepts: the
            // clocks drifted, the stage is fine -- set up again it would
            // only be refused the same way (and the operator told to
            // restart a healthy shard). The remedy is said instead.
            Err(s) if super::shard_auth::is_stale(&s) => {
                return Err(DistributedError::Shard(
                    super::shard_auth::clock_drift_message(
                        &format!("shard '{}'", plan.spec.name),
                        s.message(),
                    ),
                ));
            }
            Err(s)
                if matches!(
                    s.code(),
                    tonic::Code::PermissionDenied | tonic::Code::Unauthenticated
                ) =>
            {
                true
            }
            Err(s) => {
                return Err(DistributedError::Shard(format!(
                    "its layers are intact, but checking that it still serves this root \
                     failed ({s}); trying again"
                )));
            }
        };
        if !refused {
            return Ok((client, instance_id, false, spec.address));
        }
        // Refused: set up afresh over a new connection.
        None
    } else {
        Some(probe)
    };
    // What the probe already shows refuses the Configure below: waited out
    // (see `recover_one`) WITHOUT first re-reading and building the whole
    // range from the checkpoint each retry.
    if held_elsewhere {
        let holder = &probe_holder;
        return Err(DistributedError::Status(tonic::Status::permission_denied(
            if holder.is_empty() {
                format!(
                    "{} (its proven Health says so)",
                    super::shard_auth::NOT_HELD
                )
            } else {
                format!("{} {holder}", super::shard_auth::HELD_ELSEWHERE)
            },
        )));
    }
    if probe_loading {
        return Err(DistributedError::Status(tonic::Status::unavailable(
            format!(
                "{} (its proven Health says so)",
                super::shard::LOAD_IN_PROGRESS
            ),
        )));
    }
    // A streamed reload holds layers in flight on the root: at most
    // MAX_CONCURRENT_LAYER_STREAMS at once (the pre-check through the
    // stream), however many shards failed together.
    let _stream_slot = match &plan.reload {
        Reload::Stream(_) => Some(
            shared
                .streams
                .acquire()
                .await
                .map_err(|_| DistributedError::Shard("recovery is shutting down".into()))?,
        ),
        Reload::Local(_) => None,
    };
    // A streamed stage: the checkpoint is opened and EVERY layer of the range
    // checked BEFORE the shard is touched -- the Configure below wipes it, so
    // a refusal after it would leave the stage empty (as setup does).
    let stream_loader = match &plan.reload {
        Reload::Stream(model_path) => {
            let loader = {
                // Opened UNDER the lock, once: every recovery that gets here
                // streams, and needs this very checkpoint (one that only
                // reconnects, or waits out a refusal, has returned above), so
                // a second one waits for the first open instead of parsing
                // the whole checkpoint again beside it.
                let mut slot = shared.loader.lock().await;
                match slot.as_ref() {
                    Some(loader) => Arc::clone(loader),
                    None => {
                        let opened = Arc::new(open_checkpoint(model_path).await?);
                        *slot = Some(Arc::clone(&opened));
                        opened
                    }
                }
            };
            check_ranges_sendable(&loader, vec![plan.range.clone()]).await?;
            Some(loader)
        }
        Reload::Local(_) => None,
    };
    // Setup takes this connection over (no second dial) -- unless a
    // streamed reload waited for its slot and checked its whole range since
    // (minutes, maybe): the shard may have restarted meanwhile, and a session
    // minted for the process probed then would only be refused. It is dialed
    // afresh (one more Health) instead.
    let probe = probe.filter(|_| matches!(plan.reload, Reload::Local(_)));
    if let Some(probe) = probe {
        super::lock(&coordinator.prepared).insert(spec.address.clone(), probe);
    }
    let (mut client, instance_id) = coordinator
        .connect_and_configure(
            &spec,
            &plan.range,
            &plan.model_config,
            plan.num_layers,
            plan.architecture,
        )
        .await?;
    match (&plan.reload, stream_loader) {
        // Each layer is built as it is sent (see `send_layers`).
        (Reload::Stream(_), Some(loader)) => {
            coordinator
                .send_layers(loader, &mut client, &plan.range, &plan.spec.name)
                .await?;
        }
        (Reload::Local(request), _) => {
            coordinator
                .load_local_on(&client, request.clone(), &plan.range, &plan.spec.name)
                .await?;
        }
        (Reload::Stream(_), None) => {
            return Err(DistributedError::Shard(
                "internal: a streamed stage was recovered without its checkpoint".into(),
            ));
        }
    }
    Ok((client, instance_id, true, spec.address))
}

/// See [`Coordinator::identify_shards`].
struct PendingIdentity {
    cluster: String,
    listed: usize,
    expected: usize,
    known: std::collections::HashMap<String, String>,
}

/// A shard connection and the `Health` it answered when opened.
type Prepared = std::collections::HashMap<String, super::shard_auth::Connected>;

use super::shard_auth::connect as connect_shard;

/// Re-admits restarted members (see
/// [`super::discovery::RootAdvertisement::set_readmit_restarted`]) for as
/// long as it lives: nothing is loaded while setup runs, so a member that
/// restarts meanwhile simply re-joins and is redialed. Off again on drop --
/// on an error or a panic too -- unless kept on for fault recovery.
struct ReadmitDuringSetup<'a>(Option<&'a super::discovery::RootAdvertisement>, bool);

impl<'a> ReadmitDuringSetup<'a> {
    /// `keep`: re-admission stays on after setup (fault recovery runs, and
    /// a member restarting just as setup ends must still be re-admitted --
    /// turning it off until recovery turns it on again would refuse it).
    fn new(ad: Option<&'a super::discovery::RootAdvertisement>, keep: bool) -> Self {
        if let Some(ad) = ad {
            ad.set_readmit_restarted(true);
        }
        Self(ad, keep)
    }
}

impl Drop for ReadmitDuringSetup<'_> {
    fn drop(&mut self) {
        if let Some(ad) = self.0
            && !self.1
        {
            ad.set_readmit_restarted(false);
        }
    }
}

impl Coordinator {
    /// Create a new coordinator from cluster configuration.
    pub fn new(config: ClusterConfig) -> Self {
        Self::with_credentials(config, None)
    }

    /// [`Self::new`] holding this root's proof to its joined shards (the
    /// one place the fields get their defaults).
    fn with_credentials(
        config: ClusterConfig,
        credentials: Option<super::shard_auth::ShardCredentials>,
    ) -> Self {
        Self {
            config,
            credentials,
            prepared: Default::default(),
            pending: None,
            stages: Default::default(),
        }
    }

    /// Connect to all shards, load the model, distribute layers,
    /// and return a `DistributedModel` ready for inference.
    ///
    /// With `[discovery]` the shards that join this root (over mDNS or by
    /// IP) are gathered first and appended after any listed ones; the
    /// advertisement then lives on the returned model, so the root stays
    /// discoverable while it serves and withdraws when it is dropped.
    pub async fn setup(&self) -> DistributedResult<DistributedModel> {
        self.setup_with(async |resolved| resolved.setup_streamed().await)
            .await
    }

    /// [`Self::setup`] for clusters whose shards load from their own disks.
    pub async fn setup_local(&self) -> DistributedResult<DistributedModel> {
        self.setup_with(async |resolved| resolved.setup_local_resolved().await)
            .await
    }

    /// Resolve the shards, run `load` on them (restarted members re-admitted
    /// meanwhile) and hand the model the discovery and credentials.
    async fn setup_with(
        &self,
        load: impl AsyncFnOnce(&mut Coordinator) -> DistributedResult<DistributedModel>,
    ) -> DistributedResult<DistributedModel> {
        // Before anything is touched: an unusable `[fault_tolerance]` (built
        // in code, never validated) fails now, not after every shard was
        // loaded.
        if let Some(fault) = &self.config.fault_tolerance {
            fault.validate()?;
        }
        let (mut resolved, ad) = self.resolve_shards().await?;
        let credentials = resolved.credentials.clone();
        let model = {
            // With automatic recovery, re-admission simply stays on (no
            // window between setup and recovery where a restart is refused).
            let recovers = self
                .config
                .fault_tolerance
                .as_ref()
                .is_some_and(|f| f.max_retries > 0);
            let _readmit = ReadmitDuringSetup::new(ad.as_ref(), recovers);
            load(&mut resolved).await?
        };
        let model = model
            .with_discovery(ad)
            .with_shard_credentials(credentials.clone());
        // `[fault_tolerance]`: watch the shards the model was loaded into,
        // with the root's credentials (a joined shard proves its id at every
        // check), and say when one fails or restarts.
        let Some(mut fault) = resolved.config.fault_tolerance.clone() else {
            return Ok(model);
        };

        // A forward may legitimately hold a shard up to the cluster's own
        // ceiling: past it the root cancels the call anyway.
        // (A ceiling of 0 -- none -- leaves the stuck-call default in place,
        // rather than turning stuck-call detection off.)
        // Twice the ceiling: a shard keeps computing after the client's
        // deadline passes, so a long call may outlast the ceiling itself
        // without being stuck.
        if resolved.config.max_forward_timeout_secs > 0 {
            fault
                .max_busy_secs
                .get_or_insert(resolved.config.max_forward_timeout_secs.saturating_mul(2));
        }
        let shards: Vec<(String, String)> = resolved
            .config
            .shards
            .iter()
            .map(|s| (s.name.clone(), s.address.clone()))
            .collect();
        // What each stage's shard must hold: one that lost it (a reload
        // that wiped its layers and then failed) is not healthy.
        let expected_layers: Vec<(String, std::ops::Range<usize>)> = super::lock(&resolved.stages)
            .iter()
            .map(|p| (p.spec.name.clone(), p.range.clone()))
            .collect();
        // `max_retries = 0`: monitor only -- failures are logged (by the
        // monitor, with their cause), nothing is recovered automatically.
        if fault.max_retries == 0 {
            let mut monitor = super::fault::HealthMonitor::new(fault)
                .with_loaded_instances(model.shard_instance_ids())
                .with_expected_layers(expected_layers)
                .with_moved_shards(model.moved_shards())
                .with_credentials(credentials)
                .on_failure(|name, status| {
                    tracing::warn!(
                        "shard '{name}' is {status:?} (automatic recovery is off: max_retries = 0)"
                    );
                });
            drop(monitor.start(shards)?);
            return Ok(model.with_health_monitor(monitor));
        }
        // A failed shard is queued for recovery (the reason is logged by the
        // monitor where it decides: stopped answering, restarted, or stuck).
        let (failed_tx, failed_rx) = tokio::sync::mpsc::unbounded_channel::<String>();
        let queued: Queued = Arc::default();
        let requeue = failed_tx.downgrade();
        let mut monitor = super::fault::HealthMonitor::new(fault.clone())
            .with_loaded_instances(model.shard_instance_ids())
            .with_expected_layers(expected_layers)
            .with_moved_shards(model.moved_shards())
            .with_credentials(credentials.clone())
            .on_failure({
                let queued = Arc::clone(&queued);
                move |name, status| {
                    tracing::warn!("shard '{name}' is {status:?}; recovering it");
                    queue_recovery(&queued, Some(failed_tx.clone()), name);
                }
            });
        let stages = std::mem::take(&mut *super::lock(&resolved.stages));
        // (A joined shard that restarts re-joins in place -- held by this
        // root again, so the recovery's Configure reaches it: setup's
        // `ReadmitDuringSetup` left re-admission on for recovery.)
        let recovery = Coordinator::with_credentials(resolved.config.clone(), credentials);
        // Ends when the monitor (and with it the queue's sender) is dropped
        // with the model.
        model.pipeline().set_auto_recovery(true);
        tokio::spawn(recover_stages(RecoveryTask {
            coordinator: recovery,
            stages,
            slots: model.pipeline().client_slots(),
            marker: monitor.recovered_marker(),
            fault,
            failed: failed_rx,
            requeue,
            moved: model.moved_shards(),
            queued,
        }));
        // Runs until the monitor is dropped with the model.
        drop(monitor.start(shards)?);
        Ok(model.with_health_monitor(monitor))
    }

    /// Settle which gathered shards are distinct processes: every shard is
    /// asked its instance id NOW (a shard that restarted during the gather
    /// answers with its current one), over the connection setup then takes
    /// over -- one dial and one `Health` per shard. A
    /// joined duplicate of another entry is dropped; two listed entries for
    /// one process are an error; a joined count short of `expected_shards`
    /// is an error.
    async fn identify_shards(&mut self) -> DistributedResult<()> {
        let Some(p) = self.pending.take() else {
            return Ok(());
        };
        let timeouts = (self.config.connect_timeout(), self.config.request_timeout());
        let (prepared, joined) = dedupe_by_identity(
            &mut self.config.shards,
            p.listed,
            &p.known,
            self.credentials.as_ref(),
            timeouts,
        )
        .await?;
        *super::lock(&self.prepared) = prepared;
        // The root admitted `expected_shards` joins, but some may have been
        // listed shards (or one shard twice) under another address and were
        // just dropped: say so rather than plan a smaller cluster silently.
        // (Counted by `dedupe_by_identity`: a listed shard kept under its
        // joined address, in its listed place, is still one of the listed.)
        check_joined_count(&p.cluster, joined, p.expected)?;
        if self.config.shards.is_empty() {
            return Err(DistributedError::Config(
                "discovery ended with no shards to plan".into(),
            ));
        }
        self.config.validate()
    }

    /// The cluster to plan: the listed shards plus, with discovery on, every
    /// shard that joined.
    async fn resolve_shards(
        &self,
    ) -> DistributedResult<(Coordinator, Option<super::discovery::RootAdvertisement>)> {
        let Some(d) = self.config.discovery.as_ref() else {
            return Ok((Coordinator::new(self.config.clone()), None));
        };
        let listed: Vec<String> = self
            .config
            .shards
            .iter()
            .map(|s| s.address.clone())
            .collect();
        let (found, ad, known) = super::discovery::discover_shards_with_listed(d, &listed).await?;
        let mut config = self.config.clone();
        let listed_count = config.shards.len();
        // What discovery already resolved for the listed shards is reused
        // here; every shard is asked its id once more in `identify_shards`,
        // over the very connection setup then takes over (no extra dial).
        merge_joined(&mut config.shards, found, Some(known.listed_addrs)).await;
        // Identities are settled right before setup (see `identify_shards`).
        Ok((
            Coordinator {
                pending: Some(PendingIdentity {
                    cluster: d.cluster.clone(),
                    listed: listed_count,
                    expected: d.expected_shards,
                    known: known.ids_by_address,
                }),
                ..Coordinator::with_credentials(config, Some(known.credentials))
            },
            Some(ad),
        ))
    }

    async fn setup_streamed(&mut self) -> DistributedResult<DistributedModel> {
        tracing::info!(
            "Setting up distributed cluster with {} shards",
            self.config.shards.len()
        );

        // Before the checkpoint is opened: a short joined count or a duplicated
        // listed shard is reported at once, not minutes later. The
        // connections opened here are taken over by setup however long the
        // load takes (a shard that restarts meanwhile is redialed then).
        self.identify_shards().await?;
        // The checkpoint, memory-mapped: each stage's layers are built from
        // it as they are streamed (the root never holds the whole model).
        let loader = Arc::new(open_checkpoint(self.config.coordinator_path()).await?);
        let this: &Self = &*self;

        let plan = loader.plan();
        let num_layers = plan.config.num_layers;
        let architecture = plan.architecture;
        let (assignments, model_config, _) = this.plan_assignments(&plan)?;

        // Refuse anything the wire cannot carry BEFORE any shard is touched:
        // EVERY assigned layer (only those are streamed) is
        // built, checked and dropped in turn (one resident at a time, on a
        // blocking thread), so a refusal never leaves shards half loaded --
        // a range whose first layers are dense and later ones are not (the
        // DeepSeek/GLM families) included. The price is one extra read of
        // the assigned layers; `send_layers` builds each again as it sends.
        check_ranges_sendable(&loader, assignments.clone()).await?;

        // Connect, configure and stream to the shards concurrently -- up to
        // MAX_CONCURRENT_LAYER_STREAMS at once (each holds encoded layers in
        // flight on the coordinator), the next starting as one finishes.
        // One after another, setup time was the sum of every shard's
        // transfer; with N shards it is now about N / that limit of them.
        // This setup's own limiter (not shared with any other setup in the
        // process), closed when a shard fails.
        let slots = tokio::sync::Semaphore::new(MAX_CONCURRENT_LAYER_STREAMS);
        let futures =
            this.config
                .shards
                .iter()
                .zip(assignments.iter())
                .map(|(shard_spec, range)| {
                    let loader = Arc::clone(&loader);
                    let model_config = &model_config;
                    let slots = &slots;
                    async move {
                        // At most MAX_CONCURRENT_LAYER_STREAMS shards are set
                        // up at once, taken BEFORE connecting: a shard waiting
                        // its turn is not left configured and idle, and once
                        // another shard failed it does not start at all.
                        let _slot = slots.acquire().await.map_err(|_| {
                            DistributedError::Shard(format!(
                                "setup of shard '{}' not started: another shard failed",
                                shard_spec.name
                            ))
                        })?;
                        let (mut client, instance_id) = this
                            .connect_and_configure(
                                shard_spec,
                                range,
                                model_config,
                                num_layers,
                                architecture,
                            )
                            .await?;
                        this.send_layers(loader, &mut client, range, &shard_spec.name)
                            .await?;
                        Ok::<_, DistributedError>(ShardConnection {
                            client,
                            name: shard_spec.name.clone(),
                            layer_start: range.start,
                            layer_end: range.end,
                            instance_id,
                        })
                    }
                });
        let shard_connections = settle_all(futures, Some(&slots)).await?;
        // For fault recovery: how to rebuild a stage's layers (from the
        // checkpoint, at recovery time -- nothing is kept resident).
        if this.config.fault_tolerance.is_some() {
            this.record_stages(
                &assignments,
                &model_config,
                num_layers,
                architecture,
                |_| Reload::Stream(this.config.coordinator_path().to_string()),
            );
        }

        // Build the pipeline
        let pipeline = PipelineExecutor::with_wire_dtype(
            shard_connections,
            this.config.request_timeout(),
            this.config.max_forward_timeout(),
            this.config.wire_dtype()?,
        )?
        .with_selection_bytes_per_row(this.config.dsa_top_k as usize * std::mem::size_of::<u32>());

        // Coordinator-local components from the loader itself, so a LayerNorm
        // final norm keeps its bias and mean-centering instead of being
        // flattened to an RMSNorm via `.weight()`.
        let distributed_model = this.build_model(&loader, model_config, pipeline, architecture)?;

        tracing::info!("Distributed cluster setup complete");
        Ok(distributed_model)
    }

    /// Build the coordinator's `DistributedModel` with the head its
    /// architecture needs.
    ///
    /// Every architecture but `qwen4exp` keeps the historical
    /// `token_embd -> output_norm -> output` head. `qwen4exp` has no
    /// `output_norm`; its final norm is the `hc_head` hyper-connection mixer,
    /// which reads the widened residual its shard returns, so the coordinator
    /// builds a `Qwen4ExpHead` instead.
    fn build_model(
        &self,
        loader: &ModelLoader,
        model_config: crate::model::ModelConfig,
        pipeline: PipelineExecutor,
        architecture: Architecture,
    ) -> DistributedResult<DistributedModel> {
        if architecture == Architecture::Qwen4Exp {
            let head = crate::model::qwen4exp::build_qwen4exp_head(loader, &model_config)?;
            let token_embedding = head.token_embedding.clone();
            return Ok(DistributedModel::with_head(
                token_embedding,
                CoordinatorHead::Qwen4Exp {
                    head: Box::new(head),
                },
                pipeline,
                model_config,
                architecture,
            ));
        }
        let head = loader.build_head_and_tail()?;
        Ok(DistributedModel::new(
            head.token_embedding,
            head.norm,
            head.output,
            pipeline,
            model_config,
            architecture,
        ))
    }

    /// Validate the cluster, partition the model, and settle the config the
    /// coordinator will keep. Shared by both setup paths so they cannot
    /// drift -- they had already drifted in their error text.
    fn plan_assignments(
        &self,
        plan: &ModelPlan,
    ) -> DistributedResult<(Vec<Range<usize>>, crate::model::ModelConfig, usize)> {
        self.config.validate()?;
        if self.config.auto_shard {
            return Err(DistributedError::Config(
                "auto_shard = true is not honoured by this coordinator (layers are assigned \
                 by bytes, or by explicit ranges); remove it rather than rely on it"
                    .into(),
            ));
        }
        if self.config.parallelism != super::ParallelismMode::default() {
            return Err(DistributedError::Config(format!(
                "parallelism = {:?} is not honoured by this coordinator; only pipeline \
                 parallelism is implemented",
                self.config.parallelism
            )));
        }
        refuse_unsupported_for_local_load(plan)?;

        let num_layers = plan.config.num_layers;
        let native = plan.config.max_seq_len;
        // A configured length only ever shrinks the context: the shards size
        // their caches to it, and a value past the checkpoint's own maximum
        // would have every shard allocate for positions the model cannot
        // attend to.
        let max_seq = match self.config.max_seq_len {
            0 => native,
            n if n < native => n,
            n => {
                tracing::warn!("max_seq_len {n} exceeds the model's {native}; using {native}");
                native
            }
        };
        let mut model_config = plan.config.clone();
        model_config.max_seq_len = max_seq;

        let any_pinned = self.config.shards.iter().any(|s| s.layer_range().is_some());
        let assignments = if any_pinned {
            self.config.compute_layer_assignments(num_layers)?
        } else {
            plan.partition(self.config.shards.len())
        };
        if assignments.len() != self.config.shards.len() {
            return Err(DistributedError::Config(format!(
                "{} shards configured but the model partitions into {} stages; it has \
                 only {num_layers} layers",
                self.config.shards.len(),
                assignments.len()
            )));
        }
        Ok((assignments, model_config, max_seq))
    }

    /// Set up a cluster whose shards load their own layers from disk.
    ///
    /// This is the path for models that do not fit on the coordinator. It
    /// never builds the full model: the partition comes from `plan_only` (a
    /// header walk, no tensor reads), each shard receives a path and its
    /// range, and the coordinator loads only the embedding, final norm and
    /// output projection for itself. On a 744 GB checkpoint the coordinator's
    /// resident footprint is those three tensors.
    ///
    /// Auto-assignment partitions by BYTES, not layer count -- the DeepSeek
    /// and GLM families leave their first layers dense, and a count-balanced
    /// split would hand one node the dense prefix and almost no work.
    async fn setup_local_resolved(&mut self) -> DistributedResult<DistributedModel> {
        if self.config.streaming && self.config.streaming_budget_bytes == 0 {
            return Err(DistributedError::Config(
                "streaming requires streaming_budget_bytes > 0; the per-shard expert \
                 cache has no default size"
                    .into(),
            ));
        }
        self.identify_shards().await?;
        let loader = open_checkpoint(self.config.coordinator_path()).await?;
        let this: &Self = &*self;
        let plan = loader.plan();
        let (assignments, model_config, _max_seq) = this.plan_assignments(&plan)?;
        let num_layers = plan.config.num_layers;
        let architecture = plan.architecture;

        tracing::info!(
            "Setting up {} shards (local load, {} bytes of layers)",
            this.config.shards.len(),
            plan.total_bytes()
        );
        for (i, range) in assignments.iter().enumerate() {
            let bytes: u64 = plan.layers[range.clone()].iter().map(|l| l.bytes).sum();
            tracing::info!(
                "{} -> layers {}..{} ({bytes} bytes)",
                this.config.shards[i].name,
                range.start,
                range.end
            );
        }

        // Bring every shard up CONCURRENTLY. Each load is minutes of I/O on a
        // different machine; done one after another, setup time is the
        // per-node load time times the shard count.
        let request = this.load_request(&plan)?;
        let futures =
            this.config
                .shards
                .iter()
                .zip(assignments.iter())
                .map(|(shard_spec, range)| {
                    let request = request.clone();
                    let model_config = model_config.clone();
                    async move {
                        let (client, instance_id) = this
                            .connect_and_configure(
                                shard_spec,
                                range,
                                &model_config,
                                num_layers,
                                architecture,
                            )
                            .await?;
                        tracing::info!(
                            "loading {}..{} on '{}'",
                            range.start,
                            range.end,
                            shard_spec.name
                        );
                        // The setup channel carries no channel-wide timeout
                        // (each call sets its own), so the long load runs on
                        // it too: no second connection or Health check.
                        this.load_local_on(&client, request, range, &shard_spec.name)
                            .await?;
                        Ok(ShardConnection {
                            client,
                            name: shard_spec.name.clone(),
                            layer_start: range.start,
                            layer_end: range.end,
                            instance_id,
                        })
                    }
                });
        let shard_connections = settle_all(futures, None).await?;
        if this.config.fault_tolerance.is_some() {
            this.record_stages(
                &assignments,
                &model_config,
                num_layers,
                architecture,
                |_| Reload::Local(request.clone()),
            );
        }

        let pipeline = PipelineExecutor::with_wire_dtype(
            shard_connections,
            this.config.request_timeout(),
            this.config.max_forward_timeout(),
            this.config.wire_dtype()?,
        )?
        .with_selection_bytes_per_row(this.config.dsa_top_k as usize * std::mem::size_of::<u32>());

        this.build_model(&loader, model_config, pipeline, architecture)
    }

    /// Have the shard behind `client` load `range` from its own disk.
    async fn load_local_on(
        &self,
        client: &super::shard_auth::ShardClient,
        request: LoadLocalRequest,
        range: &Range<usize>,
        name: &str,
    ) -> DistributedResult<()> {
        let mut req = tonic::Request::new(request);
        if let Some(t) = self.config.load_timeout() {
            req.set_timeout(t);
        }
        let response = client
            .clone()
            .load_local(req)
            .await
            .map_err(|e| {
                // A refusal recovery waits out keeps its status (see
                // `recovery_wait`); anything else is said in words.
                let kept = DistributedError::Status(e);
                if recovery_wait(&kept).is_some() {
                    return kept;
                }
                DistributedError::Shard(format!("shard '{name}' failed to load locally: {kept}"))
            })?
            .into_inner();
        if response.layers_loaded as usize != range.len() {
            return Err(DistributedError::Shard(format!(
                "shard '{name}' was assigned {} layers but reports {} loaded",
                range.len(),
                response.layers_loaded
            )));
        }
        Ok(())
    }

    /// Remember how each stage was set up (see [`StagePlan`]).
    fn record_stages(
        &self,
        assignments: &[Range<usize>],
        model_config: &crate::model::ModelConfig,
        num_layers: usize,
        architecture: Architecture,
        reload: impl Fn(usize) -> Reload,
    ) {
        *super::lock(&self.stages) = self
            .config
            .shards
            .iter()
            .zip(assignments)
            .enumerate()
            .map(|(i, (spec, range))| StagePlan {
                spec: spec.clone(),
                range: range.clone(),
                model_config: model_config.clone(),
                num_layers,
                architecture,
                reload: reload(i),
            })
            .collect();
    }

    /// The `LoadLocal` request every shard receives.
    fn load_request(&self, plan: &ModelPlan) -> DistributedResult<LoadLocalRequest> {
        use crate::model::streaming::{CacheMode, PrefetchMode, RequantMode};
        let st = self.config.streaming_config.clone();
        let cache = match st.as_ref().map(|c| c.cache) {
            Some(CacheMode::ViewOnly) => "view",
            _ => "lru",
        };
        let requant = match st.as_ref().and_then(|c| c.requant) {
            Some(RequantMode::Q8_0) => "q8_0",
            None => "",
        };
        let prefetch = match st.as_ref().map(|c| c.prefetch) {
            Some(PrefetchMode::Deferred) => "deferred",
            Some(PrefetchMode::Lookahead) => "lookahead",
            _ => "off",
        };
        // The shards' checkpoint path: the TOML's `model_path` if given, else
        // the coordinator's own (same path on every node).
        let shard_path = if self.config.model_path.is_empty() {
            return Err(DistributedError::Config(
                "local load requires a non-empty model_path".into(),
            ));
        } else {
            self.config.model_path.clone()
        };
        Ok(LoadLocalRequest {
            model_path: shard_path,
            streaming: self.config.streaming,
            streaming_budget_bytes: self.config.streaming_budget_bytes,
            dsa_enabled: self.config.dsa_enabled,
            dsa_top_k: self.config.dsa_top_k,
            streaming_io_threads: st.as_ref().map(|c| c.io_threads as u32).unwrap_or(0),
            streaming_cache: cache.into(),
            streaming_requant: requant.into(),
            streaming_prefetch: prefetch.into(),
            streaming_pin_budget: st.as_ref().and_then(|c| c.pin_budget).unwrap_or(0),
            streaming_repin: st.as_ref().map(|c| c.repin as u32).unwrap_or(0),
            streaming_vram_budget: st.as_ref().and_then(|c| c.vram_budget).unwrap_or(0),
            expected_architecture: plan.architecture.as_str().to_string(),
            // `as_str()` is the GGUF key namespace, not an identity: V4.1
            // shares V4's `"deepseek4"`. The discriminator bit carries the
            // `Architecture` VALUE across so the shard can tell a V4 plan
            // from a V4.1 plan (R1).
            expected_is_v41: plan.architecture == Architecture::DeepSeekV41,
            expected_vocab_size: plan.config.vocab_size as u32,
        })
    }

    async fn connect_and_configure(
        &self,
        shard_spec: &super::config::ShardSpec,
        range: &Range<usize>,
        model_config: &crate::model::ModelConfig,
        num_layers: usize,
        architecture: Architecture,
    ) -> DistributedResult<(super::shard_auth::ShardClient, String)> {
        tracing::info!(
            "Connecting to shard '{}' at {}",
            shard_spec.name,
            shard_spec.address
        );

        // No channel-level request timeout: forwards are bounded per call,
        // scaled by the rows they carry (see `PipelineExecutor::forward`), and
        // every other RPC on this channel sets its own bound below.
        //
        // The one Health check (it also tells the token which shard process
        // it is for) -- or the connection planning already opened and probed.
        // A shard that accepts the connection and never answers must fail
        // setup, not hang it: bounded by the request timeout.
        let mut prepared = super::lock(&self.prepared).remove(&shard_spec.address);

        let use_neox = matches!(model_config.rope_config.rope_type, RopeType::NeoX);
        // Never past the model's own context: already clamped by
        // `plan_assignments` (one place decides it, and says so), and the
        // shards size their KV for the same value.
        let max_seq = model_config.max_seq_len;
        let request = ConfigureRequest {
            hidden_size: model_config.hidden_size as u32,
            intermediate_size: model_config.intermediate_size as u32,
            num_layers: num_layers as u32,
            num_heads: model_config.num_heads as u32,
            num_kv_heads: model_config.num_kv_heads as u32,
            head_dim: model_config.head_dim as u32,
            max_seq_len: max_seq as u32,
            norm_eps: model_config.norm_eps,
            rope_freq_base: model_config.rope_config.freq_base,
            rope_freq_scale: model_config.rope_config.freq_scale,
            use_neox_rope: use_neox,
            layer_start: range.start as u32,
            layer_end: range.end as u32,
            use_gpu: self.config.use_gpu,
            max_sequences: self.config.max_sequences as u32,
            protocol_version: super::PROTOCOL_VERSION,
            wire_dtype: self.config.wire_dtype()?.to_u32(),
            kv_cache_type: self.config.kv_cache_type()?.to_wire().0,
            kv_cache_bits: self.config.kv_cache_type()?.to_wire().1,
            architecture_code: super::arch_code::of(architecture),
        };

        // The connection planning opened is taken over however long ago that
        // was; should the shard have restarted since (its session token is
        // for the old run), the Configure says so and the shard is dialed
        // afresh -- up to twice (it may restart again while re-joining).
        let mut redials_left = 2u32;
        loop {
            let super::shard_auth::Connected {
                mut client,
                health: health_resp,
                mismatch,
                proven,
                ..
            } = match prepared.take() {
                Some(conn) => conn,
                None => connect_shard(
                    &shard_spec.address,
                    self.credentials.as_ref(),
                    self.config.connect_timeout(),
                    self.config.request_timeout(),
                )
                .await
                // Only a failed Health is a health failure; an invalid
                // address stays a config error and a refused connect a
                // shard error.
                .map_err(|e| match e {
                    DistributedError::HealthCheckFailed { reason, .. } => {
                        DistributedError::HealthCheckFailed {
                            name: shard_spec.name.clone(),
                            reason,
                        }
                    }
                    DistributedError::Shard(m) => {
                        DistributedError::Shard(format!("shard '{}': {m}", shard_spec.name))
                    }
                    other => other,
                })?,
            };
            // A proof was sent but not trusted: say why now, rather than as
            // an unexplained refusal of the Configure that follows.
            if let Some(why) = mismatch {
                return Err(DistributedError::Shard(format!(
                    "shard '{}': {why}",
                    shard_spec.name
                )));
            }
            // A shard that proved itself here (listed or joined) must
            // prove itself at every later connection too: an endpoint at its
            // address answering without a proof (it died, another process
            // took the port) is never taken for it -- by recovery's intact
            // check included.
            if proven && let Some(c) = &self.credentials {
                c.must_prove.insert(&shard_spec.address);
            }
            if !health_resp.healthy {
                return Err(DistributedError::HealthCheckFailed {
                    name: shard_spec.name.clone(),
                    reason: "shard reported unhealthy".into(),
                });
            }
            tracing::info!(
                "Shard '{}' healthy (backend: {})",
                shard_spec.name,
                health_resp.backend_name
            );

            let mut configure = tonic::Request::new(request);
            configure.set_timeout(self.config.request_timeout());
            let configured = match client.configure(configure).await {
                Ok(r) => r.into_inner(),
                Err(s) if super::shard_auth::is_stale(&s) => {
                    // Not a restart: the clocks drifted. Redialing would not
                    // help; say what will.
                    return Err(DistributedError::Shard(
                        super::shard_auth::clock_drift_message(
                            &format!("shard '{}'", shard_spec.name),
                            s.message(),
                        ),
                    ));
                }
                // Only a token the shard does not recognise (it restarted)
                // is worth a redial; "no session token" (the root holds no
                // credentials for a shard that requires them) is not.
                Err(s)
                    if redials_left > 0
                        && super::shard_auth::session_error(&s)
                            == Some(super::shard_auth::SessionError::Invalid) =>
                {
                    // The shard restarted since it was dialed (planning, or
                    // the last redial). Setup re-admits a restarted member,
                    // so it re-joins this root and the redialed Configure
                    // (it waits for that re-join) reaches it.
                    redials_left -= 1;
                    tracing::info!(
                        "shard '{}' restarted since it was dialed; reconnecting",
                        shard_spec.name
                    );
                    continue;
                }
                Err(e) if recovery_wait(&DistributedError::Status(e.clone())).is_some() => {
                    return Err(DistributedError::Status(e));
                }
                Err(e) => {
                    return Err(DistributedError::Shard(format!(
                        "failed to configure shard '{}': {}",
                        shard_spec.name, e
                    )));
                }
            };
            // A shard older than the version field answers 0. It would
            // accept every request and quietly run protocol 1 -- one shared
            // KV cache, no per-row selections -- which is wrong output, not
            // an error.
            if configured.protocol_version != super::PROTOCOL_VERSION {
                return Err(DistributedError::Shard(format!(
                    "shard '{}' speaks distributed protocol {} but this coordinator speaks {}; \
                     upgrade the shard binary (mixed versions would produce wrong output)",
                    shard_spec.name,
                    configured.protocol_version,
                    super::PROTOCOL_VERSION
                )));
            }
            return Ok((client, health_resp.instance_id));
        }
    }

    /// Stream all layer tensors for the given range to a shard.
    ///
    /// Layers are encoded lazily, one at a time as the HTTP/2 stream asks for
    /// the next message, so the coordinator never holds a second copy of a
    /// whole range: encoding every layer of the range into protobuf up front
    /// doubled the coordinator's peak during setup. The caller has already
    /// run `check_layer_is_sendable` on every layer.
    async fn send_layers(
        &self,
        loader: Arc<ModelLoader>,
        client: &mut super::shard_auth::ShardClient,
        range: &Range<usize>,
        shard_name: &str,
    ) -> DistributedResult<()> {
        let indices = range.clone();
        let num_layers = indices.len();
        // Why the producer stopped early, if it could not build a layer.
        let build_error: Arc<std::sync::Mutex<Option<DistributedError>>> = Arc::default();
        let build_failed = Arc::clone(&build_error);
        // The caller holds a setup slot: each encoded layer is a full
        // copy of its tensors (often over a GB), so the coordinator's peak
        // memory must not grow with the shard count.
        // Encoding runs on a blocking thread, at most one layer ahead of the
        // send: it must not take the runtime threads (stalling keepalives,
        // timeouts and flow control). A failed or finished request drops
        // the receiver, which ends the producer at its next send.
        let (tx, rx) = tokio::sync::mpsc::channel::<LayerData>(1);
        // The receiver lives in a cell the request stream polls through, so
        // it can be dropped the moment the call returns -- ending the
        // producer's `blocking_send` at once even if the request body were
        // kept alive after an early reply. (A plain `unfold` over `rx` is
        // not enough: the transport may hold the request body past the
        // reply, and the `producer.await` below would then wait forever on
        // a producer blocked in `blocking_send`.)
        let cell = Arc::new(std::sync::Mutex::new(Some(rx)));
        // Each layer is BUILT here, from the memory-mapped checkpoint, as it
        // is sent -- the root never holds more than the layers in flight
        // (not the whole model, nor a whole range).
        let producer = tokio::task::spawn_blocking(move || {
            for i in indices {
                let layer = match crate::model::load_layers_in(&*loader, i..i + 1)
                    .map_err(DistributedError::from)
                    .and_then(|mut built| {
                        let layer = built.remove(0);
                        check_layer_is_sendable(&layer).map(|()| layer)
                    }) {
                    Ok(layer) => layer,
                    Err(e) => {
                        *super::lock(&build_failed) = Some(e);
                        break;
                    }
                };
                if tx.blocking_send(layer_to_proto(&layer)).is_err() {
                    break;
                }
            }
        });
        let polled = Arc::clone(&cell);
        let stream = futures::stream::poll_fn(move |cx| {
            let mut rx = super::lock(&polled);
            match rx.as_mut() {
                Some(rx) => rx.poll_recv(cx),
                None => std::task::Poll::Ready(None),
            }
        });

        // Bounded like a local load: a wedged shard must fail setup.
        let mut stream = tonic::Request::new(stream);
        if let Some(t) = self.config.load_timeout() {
            stream.set_timeout(t);
        }
        let response = client.load_layers(stream).await;
        drop(super::lock(&cell).take());
        // The stream has ended (sent, or dropped with the request), so the
        // producer is done or stops at its next send: reap it FIRST, so a
        // panic while encoding is what gets reported -- not the short count
        // or the failed stream it caused.
        producer.await.map_err(|e| {
            DistributedError::Shard(format!(
                "encoding layers for shard '{shard_name}' failed: {e}"
            ))
        })?;
        if let Some(e) = super::lock(&build_error).take() {
            return Err(e);
        }
        let response = response
            .map_err(|e| {
                DistributedError::Shard(format!(
                    "failed to stream layers to shard '{shard_name}': {e}"
                ))
            })?
            .into_inner();

        // The reported count was previously discarded. A shard that loaded
        // fewer layers than were sent -- a truncated stream, a filter on the
        // send side, a partially failed batch -- then passed setup cleanly,
        // and `forward` later indexed a KV cache for a layer that was never
        // built. Confirming the count here turns that into a setup error
        // naming both numbers.
        if response.layers_loaded as usize != num_layers {
            return Err(DistributedError::Shard(format!(
                "sent {num_layers} layers to '{shard_name}' but it reports {} loaded; the \
                 pipeline would run against a partial stage",
                response.layers_loaded
            )));
        }

        tracing::info!("Streamed {num_layers} layers to shard '{shard_name}'");
        Ok(())
    }
}

/// Build, check ([`check_layer_is_sendable`]) and drop every layer of
/// `ranges`, one at a time on a blocking thread: the one pre-check setup and
/// recovery both run before touching a shard, so a refusal never leaves one
/// half loaded.
async fn check_ranges_sendable(
    loader: &Arc<ModelLoader>,
    ranges: Vec<Range<usize>>,
) -> DistributedResult<()> {
    let loader = Arc::clone(loader);
    tokio::task::spawn_blocking(move || -> DistributedResult<()> {
        for range in ranges {
            for i in range {
                let built = crate::model::load_layers_in(&*loader, i..i + 1)?;
                check_layer_is_sendable(&built[0])?;
            }
        }
        Ok(())
    })
    .await
    .map_err(|e| DistributedError::Shard(format!("checking layers failed: {e}")))?
}

/// One dense layer as the `LoadLayers` wire message. The caller has already
/// run `check_layer_is_sendable`, so these tensor kinds (plus attention
/// biases) are everything the layer holds.
fn layer_to_proto(layer: &crate::model::layers::TransformerLayer) -> LayerData {
    let named = |name: &str, t: &crate::tensor::Tensor| NamedTensor {
        name: name.into(),
        tensor: Some(tensor_to_proto(t)),
    };
    let mut tensors = vec![named("attn_norm.weight", layer.attn_norm.weight())];
    if let Some(attn) = layer.attention() {
        for (name, lin) in [
            ("attn_q", &attn.wq),
            ("attn_k", &attn.wk),
            ("attn_v", &attn.wv),
            ("attn_output", &attn.wo),
        ] {
            tensors.push(named(&format!("{name}.weight"), &lin.weight));
            if let Some(ref bias) = lin.bias {
                tensors.push(named(&format!("{name}.bias"), bias));
            }
        }
    }
    tensors.push(named("ffn_norm.weight", layer.ffn_norm.weight()));
    if let Some(ffn) = layer.ffn() {
        tensors.push(named("ffn_gate.weight", &ffn.w_gate.weight));
        tensors.push(named("ffn_up.weight", &ffn.w_up.weight));
        tensors.push(named("ffn_down.weight", &ffn.w_down.weight));
    }
    LayerData {
        layer_index: layer.layer_idx as u32,
        tensors,
    }
}

/// Refuse, from the plan alone, a model whose forward is not "embed -> layers
/// -> norm -> output" with dense or MLA layers.
///
/// The local-load path builds whatever layers the checkpoint has, and the
/// shard refuses layer KINDS it cannot run -- but some differences live above
/// the layers, where only the coordinator could notice: Gemma scales the
/// embedding by sqrt(hidden) and softcaps the final logits, `DistributedModel`
/// does neither; Hunyuan's cross-layer attention shares KV slots between
/// layers, the shard allocates one per layer; per-layer attention configs
/// change head geometry, the shard's `Configure` carries one. Each of those
/// loads clean and computes a different model. Refusing here costs one
/// header walk; discovering it costs a multi-minute load and wrong tokens.
fn refuse_unsupported_for_local_load(plan: &ModelPlan) -> DistributedResult<()> {
    let refuse = |what: &str| {
        Err(DistributedError::Config(format!(
            "distributed inference cannot run this model: {what}. The pipeline \
             implements plain dense and MLA layers between an unscaled embedding \
             and an uncapped output; anything else would load and compute a \
             different model."
        )))
    };
    let c = &plan.config;
    if plan.architecture.is_encoder_only() {
        return refuse("it is an encoder-only architecture");
    }
    if plan.architecture.is_gemma() {
        return refuse("Gemma scales embeddings by sqrt(hidden) and softcaps logits");
    }
    if c.final_logit_softcap > 0.0 {
        return refuse("it softcaps final logits");
    }
    if c.attention_layer_configs.is_some() {
        return refuse("it has per-layer attention configurations");
    }
    if c.kv_source_layer
        .as_ref()
        .is_some_and(|v| v.iter().enumerate().any(|(i, src)| *src != i))
    {
        return refuse("layers share KV caches (cross-layer attention)");
    }
    // `qwen4exp` is the one architecture whose layers are NOT reached through
    // the generic builder: it has its own layer type, its own range forward,
    // and its own head (`HcBlock`, not `output_norm`). Its coordinator path
    // is handled by kind, so it is deliberately not refused here.
    Ok(())
}

/// Refuse a locally built layer the shard's forward cannot run faithfully.
///
/// Narrower than `check_layer_is_sendable` on purpose. That guard is about
/// the WIRE: it refuses anything `send_layers` would drop, MoE included. A
/// locally loaded layer arrives whole -- experts, biases, norms, per-layer
/// RoPE, output scale are all on the struct and `TransformerLayer::forward`
/// applies them itself. What the shard's forward does NOT supply is
/// recurrent state (DeltaNet/Mamba), the PLIE per-layer input (passed as
/// `None`), and cross-layer KV sharing (`skip_kv` hardcoded false); and the
/// cache `Configure` allocated assumes `key_length == head_dim`. Those are
/// the refusals here.
pub(crate) fn check_layer_runs_locally(
    layer: &crate::model::layers::TransformerLayer,
) -> DistributedResult<()> {
    let idx = layer.layer_idx;
    let refuse = |what: &str| -> DistributedError {
        DistributedError::Model(ModelError::ConfigError(format!(
            "layer {idx}: the distributed shard cannot run {what}; it would load and \
             compute a different model than the one requested"
        )))
    };
    let (attn, _) = layer.kind_name();
    if attn != "full-attention" {
        return Err(refuse(&format!(
            "a {attn} layer (no recurrent state on the shard)"
        )));
    }
    if layer.plie_inp_gate.is_some() || layer.plie_proj.is_some() || layer.plie_post_norm.is_some()
    {
        return Err(refuse(
            "Gemma PLIE per-layer projections (no per-layer input on the shard)",
        ));
    }
    if let Some(a) = layer.attention()
        && (a.key_length != a.head_dim || a.value_length != a.head_dim)
    {
        return Err(refuse(
            "attention whose key/value length differs from head_dim (the shard's KV \
             cache is sized by head_dim)",
        ));
    }
    Ok(())
}

/// Refuse any layer this protocol cannot carry FAITHFULLY.
///
/// The shard already refuses tensors it cannot place. That closes one
/// direction only. This side fails OPEN: `send_layers` emits a fixed seven
/// tensor kinds, so any weight or flag outside that set is dropped without a
/// word, and the shard cannot tell "never sent" from "does not exist". Every
/// case below is a real drop in the code as it stood, and each produces a
/// model that loads clean and computes something else:
///
///   * `Attention::q_norm`/`k_norm` -- Qwen3 runs with QK-norm off.
///   * a `NormLayer::Layer` variant -- only `.weight()` crosses the wire, so
///     a LayerNorm silently becomes an RMSNorm and its bias vanishes. That is
///     a different formula, not merely a missing tensor.
///   * dense-FFN biases -- the attention path checks for biases, the FFN path
///     does not; the asymmetry is an oversight rather than a design.
///   * `use_parallel_residual` -- a different residual equation.
///   * `rope_freq_base_override` -- per-layer RoPE collapses to the global.
///   * `use_gelu` -- the shard hardcodes SiLU, so the nonlinearity changes.
///   * post-attention/post-FFN norms and the Gemma PLIE tensors -- whole
///     sublayers with nowhere to go on the wire.
///
/// Refusing rather than extending the protocol here is deliberate: carrying
/// these correctly needs new proto fields AND shard-side reconstruction for
/// each, which is its own change. Until then a clear refusal beats silent
/// wrong math, and the caller learns before the first byte is streamed rather
/// than from a confusing `missing tensor` error raised on another machine.
pub(crate) fn check_layer_is_sendable(
    layer: &crate::model::layers::TransformerLayer,
) -> DistributedResult<()> {
    let idx = layer.layer_idx;
    let refuse = |what: &str| -> DistributedError {
        DistributedError::Model(ModelError::ConfigError(format!(
            "layer {idx}: distributed inference cannot carry {what}; sending it \
             would silently drop weights and serve a different model than the \
             one requested"
        )))
    };

    let (attn, ffn) = layer.kind_name();
    if attn != "full-attention" || ffn != "dense-ffn" {
        return Err(refuse(&format!("a {attn}/{ffn} layer")));
    }
    if !matches!(layer.attn_norm, NormLayer::RMS(_)) || !matches!(layer.ffn_norm, NormLayer::RMS(_))
    {
        return Err(refuse(
            "a non-RMS norm (the wire carries no norm variant tag)",
        ));
    }
    if layer.post_attn_norm.is_some() || layer.post_ffn_norm.is_some() {
        return Err(refuse("post-attention or post-FFN norms"));
    }
    if layer.use_parallel_residual {
        return Err(refuse("parallel residual"));
    }
    if layer.rope_freq_base_override != 0.0 {
        return Err(refuse("a per-layer RoPE freq_base override"));
    }
    if layer.plie_inp_gate.is_some() || layer.plie_proj.is_some() || layer.plie_post_norm.is_some()
    {
        return Err(refuse("Gemma PLIE per-layer projections"));
    }
    // Loaded independently of PLIE; the wire never carries it and the shard
    // rebuilds with `None`, so every FFN output would go unscaled.
    if layer.layer_output_scale.is_some() {
        return Err(refuse("a per-layer output scale"));
    }
    if let Some(a) = layer.attention() {
        // The shard rebuilds attention with `Attention::with_rope_type`, which
        // derives eleven fields from `head_dim` and hardcodes the rest. None
        // of them cross the wire, so any layer whose loader set something else
        // is rebuilt as a DIFFERENT attention -- a sliding-window layer as
        // full attention, a partial-RoPE layer as full-RoPE, a softcapped
        // layer without its cap. Every one loads perfectly and attends over
        // the wrong thing.
        //
        // Compared against the constructor's own defaults rather than a
        // hand-copied list, so this cannot drift out of agreement with the
        // reconstruction it is guarding.
        let rebuilt = Attention::with_rope_type(
            Linear::new(a.wq.weight.clone(), a.wq.bias.clone()).map_err(DistributedError::Model)?,
            Linear::new(a.wk.weight.clone(), a.wk.bias.clone()).map_err(DistributedError::Model)?,
            Linear::new(a.wv.weight.clone(), a.wv.bias.clone()).map_err(DistributedError::Model)?,
            Linear::new(a.wo.weight.clone(), a.wo.bias.clone()).map_err(DistributedError::Model)?,
            a.num_heads,
            a.num_kv_heads,
            a.head_dim,
            a.use_neox_rope,
        );

        // `num_heads`/`num_kv_heads`/`head_dim`/`use_neox_rope` are inputs to
        // the rebuild and so cannot differ; they are deliberately absent.
        let mismatched: Vec<&str> = [
            ("key_length", a.key_length != rebuilt.key_length),
            ("value_length", a.value_length != rebuilt.value_length),
            ("rope_dims", a.rope_dims != rebuilt.rope_dims),
            ("rope_freq_dim", a.rope_freq_dim != rebuilt.rope_freq_dim),
            ("scale", a.scale != rebuilt.scale),
            ("has_attention_gate", a.has_attention_gate),
            ("q_norm/k_norm", a.q_norm.is_some() || a.k_norm.is_some()),
            ("qk_norm_after_rope", a.qk_norm_after_rope),
            ("attn_logit_softcap", a.attn_logit_softcap != 0.0),
            ("rope_partial_at_end", a.rope_partial_at_end),
            ("sliding_window", a.sliding_window != 0),
            ("normalize_v", a.normalize_v),
            ("mrope_sections", a.mrope_sections.is_some()),
        ]
        .iter()
        .filter(|(_, differs)| *differs)
        .map(|(name, _)| *name)
        .collect();

        if !mismatched.is_empty() {
            return Err(refuse(&format!(
                "attention settings the wire does not carry ({})",
                mismatched.join(", ")
            )));
        }
    }
    if let Some(f) = layer.ffn()
        && (f.w_gate.bias.is_some() || f.w_up.bias.is_some() || f.w_down.bias.is_some())
    {
        return Err(refuse("dense-FFN biases"));
    }
    if let Some(f) = layer.ffn()
        && f.use_gelu
    {
        return Err(refuse("a GELU FFN activation (the shard hardcodes SiLU)"));
    }
    Ok(())
}

use super::discovery::resolve_all;

/// Shards set up (connected, configured and streamed to) by this coordinator
/// at the same time: each holds a couple of encoded layers in flight.
const MAX_CONCURRENT_LAYER_STREAMS: usize = 2;

/// After one shard's setup fails, how long the others get to finish.
const SETUP_ABORT_GRACE: std::time::Duration = std::time::Duration::from_secs(10);

/// Run every shard's setup concurrently and return the results in order. On
/// the first failure the others get [`SETUP_ABORT_GRACE`] to finish (so a
/// shard is not cut off mid-stream when it is about to complete) and are
/// then dropped -- a stalled shard must not keep a setup that has already
/// failed from reporting it. A shard cut off keeps a partial layer set only
/// until its next `Configure`, which clears it. The first failure is
/// returned.
///
/// `slots`, when given, is the setup's own limiter: it is closed at the
/// first failure, so a shard still waiting its turn does not start (and get
/// cut off mid-stream when the grace ends).
async fn settle_all<T, F>(
    futures: impl IntoIterator<Item = F>,
    slots: Option<&tokio::sync::Semaphore>,
) -> DistributedResult<Vec<T>>
where
    F: std::future::Future<Output = DistributedResult<T>>,
{
    settle_all_within(futures, SETUP_ABORT_GRACE, slots).await
}

/// [`settle_all`] with an explicit grace (tests).
async fn settle_all_within<T, F>(
    futures: impl IntoIterator<Item = F>,
    grace: std::time::Duration,
    slots: Option<&tokio::sync::Semaphore>,
) -> DistributedResult<Vec<T>>
where
    F: std::future::Future<Output = DistributedResult<T>>,
{
    use futures::StreamExt;
    let mut pending: futures::stream::FuturesUnordered<_> = futures
        .into_iter()
        .enumerate()
        .map(|(i, f)| async move { (i, f.await) })
        .collect();
    let mut done: Vec<Option<T>> = (0..pending.len()).map(|_| None).collect();
    let mut first_err: Option<DistributedError> = None;
    let mut deadline: Option<tokio::time::Instant> = None;
    loop {
        let next = match deadline {
            None => pending.next().await,
            Some(d) => match tokio::time::timeout_at(d, pending.next()).await {
                Ok(next) => next,
                Err(_) => break,
            },
        };
        let Some((i, result)) = next else {
            break;
        };
        match result {
            Ok(v) => done[i] = Some(v),
            Err(e) => {
                if first_err.is_none() {
                    deadline = Some(tokio::time::Instant::now() + grace);
                    first_err = Some(e);
                    if let Some(slots) = slots {
                        slots.close();
                    }
                }
            }
        }
    }
    if let Some(e) = first_err {
        return Err(e);
    }
    Ok(done.into_iter().flatten().collect())
}

/// After dedupe, the joined shards must still number `expected` (when set):
/// the root admitted that many joins, but some may have been a listed shard
/// (or one shard twice) under another address. Fail rather than plan a
/// smaller cluster silently.
fn check_joined_count(cluster: &str, joined: usize, expected: usize) -> DistributedResult<()> {
    if expected > 0 && joined < expected {
        return Err(DistributedError::Config(format!(
            "cluster '{cluster}': {joined} distinct joined shard(s), {expected} expected -- some \
             joins turned out to be listed shards or one shard twice (under another address), \
             and the membership is already frozen: start the missing shard(s) and restart the \
             root, or lower expected_shards"
        )));
    }
    Ok(())
}

/// Drop a joined shard (index `>= listed`) whose process is already in the
/// cluster under another address -- a listed shard that also joined from a
/// different interface, or one shard joined twice. Addresses cannot show
/// this on a multi-homed host; the shard's instance id can. Shards that
/// cannot be probed (or predate the id) are kept: setup reports them.
///
/// Every shard is asked its CURRENT id (it may have restarted since
/// discovery), over the connection setup then takes over (returned, by
/// address) -- one dial and one `Health` per shard here, none again at
/// setup. `known` holds the ids discovery already learned (listed shards it
/// probed, joined shards from their Join), by address: the fallback for a
/// shard that cannot be reached right now, and what an unproven current id
/// is trusted against. `timeouts` is (connect, request).
async fn dedupe_by_identity(
    shards: &mut Vec<ShardSpec>,
    listed: usize,
    known: &std::collections::HashMap<String, String>,
    credentials: Option<&super::shard_auth::ShardCredentials>,
    timeouts: (std::time::Duration, std::time::Duration),
) -> DistributedResult<(Prepared, usize)> {
    // Each entry's id, and whether it is TRUSTED: proven with the secret in
    // `Health` now, or carried by the shard's verified Join claim. A bare
    // `Health` id (a shard without the secret -- or an endpoint repeating
    // another shard's id) is only a hint.
    let probed = futures::future::join_all(shards.iter().map(|s| {
        let known = known.get(&s.address).cloned();
        async move {
            // Every shard is asked now (its current id; the connection is
            // the one setup takes over). What discovery recorded is only
            // the fallback for a shard that cannot be reached right now.
            match connect_shard(&s.address, credentials, timeouts.0, timeouts.1).await {
                Ok(conn) => {
                    let health_id = (!conn.health.instance_id.is_empty())
                        .then(|| conn.health.instance_id.clone());
                    // The CURRENT id wins, and only a PROVEN one is trusted
                    // (a restart since discovery makes the recorded id
                    // stale, never a reason to drop a stage).
                    let id = match (conn.proven, health_id, known) {
                        (true, Some(id), _) => Some((id, true)),
                        // Unproven (whatever it repeats -- even the recorded
                        // id, which the shard it belongs to would prove again
                        // now): a hint only, never trusted.
                        (false, Some(id), _) => Some((id, false)),
                        // Reachable but naming no id: nothing here proves
                        // the recorded one (another process may have taken
                        // the address), so it is only a hint.
                        (_, None, Some(k)) => Some((k, false)),
                        (_, None, None) => None,
                    };
                    (id, Some(conn))
                }
                // Unreachable now: kept, and setup reports it. Its recorded
                // id is trusted because discovery records only PROVEN ids: a
                // listed shard's once it proved it with the secret, a joined
                // shard's from its verified claim, proven again at its
                // dial-back address before it was admitted.
                Err(_) => (known.map(|id| (id, true)), None),
            }
        }
    }))
    .await;
    let mut prepared = Prepared::new();
    let mut ids = Vec::with_capacity(probed.len());
    for (spec, (id, conn)) in shards.iter().zip(probed) {
        let reachable = conn.is_some();
        if let Some(conn) = conn {
            prepared.insert(spec.address.clone(), conn);
        }
        ids.push(id.map(|(id, trusted)| (id, trusted, reachable)));
    }
    // Per id: who claimed it first, whether trusted, whether reachable now,
    // and where it sits in `keep`.
    let mut seen: std::collections::HashMap<String, (String, bool, bool, usize)> =
        std::collections::HashMap::new();
    // Each kept entry with whether its SLOT is a joined one (`>= listed`):
    // an entry that takes another's place keeps that place's kind, so the
    // joined count is counted, not inferred from the length.
    let mut keep: Vec<(ShardSpec, bool)> = Vec::with_capacity(shards.len());
    for (i, (spec, id)) in shards.drain(..).zip(ids).enumerate() {
        if let Some((id, trusted, reachable)) = id {
            if let Some((first, first_trusted, first_reachable, at)) = seen.get(&id).cloned() {
                // (Only when both answered now: an unreachable entry's id is
                // what discovery recorded, and the reachable one takes its
                // place below instead of failing the setup.)
                if i < listed && trusted && first_trusted && reachable && first_reachable {
                    // Two LISTED entries PROVEN to be one process would be
                    // two stages, the second Configure overwriting the
                    // first's layers: a config error, not something to plan.
                    return Err(DistributedError::Config(format!(
                        "listed shards {first} and '{}' ({}) are the same shard process; list \
                         it once",
                        spec.name, spec.address
                    )));
                }
                // Two LISTED addresses answering with one id, neither proving
                // it (a shard without the secret on two NICs): the operator
                // listed both, so planning them as two stages -- the second
                // Configure wiping the first -- is the worse failure.
                let first_listed = !keep[at].1;
                if i < listed && first_listed && reachable && first_reachable {
                    return Err(DistributedError::Config(format!(
                        "listed shards {first} and '{}' ({}) answer as one shard process (the \
                         same instance id); list it once",
                        spec.name, spec.address
                    )));
                }
                if !(trusted && first_trusted) {
                    // An entry claiming another's id without proving it:
                    // never a reason to drop a shard that did prove its id.
                    tracing::warn!(
                        "shard '{}' at {} and {first} report one instance id, but not both \
                         proved it; keeping both",
                        spec.name,
                        spec.address
                    );
                    keep.push((spec, i >= listed));
                    continue;
                }
                if reachable && !first_reachable {
                    // One process, but the entry kept first cannot be reached
                    // right now (its id is only what discovery recorded):
                    // the path that does answer takes its place.
                    tracing::warn!(
                        "shard {first} is unreachable; using the same process at '{}' ({}) \
                         instead",
                        spec.name,
                        spec.address
                    );
                    // It takes the first entry's PLACE: a listed shard
                    // reached over its joined path still counts as that
                    // listed shard (it takes no joined slot), and the
                    // listed-first order the joined count relies on holds.
                    seen.insert(
                        id,
                        (
                            format!("'{}' ({})", spec.name, spec.address),
                            trusted,
                            reachable,
                            at,
                        ),
                    );
                    let slot_joined = keep[at].1;
                    keep[at] = (spec, slot_joined);
                    continue;
                }
                tracing::warn!(
                    "shard '{}' at {} is the same process as {first}; not adding it as a \
                     second stage",
                    spec.name,
                    spec.address
                );
                continue;
            }
            seen.insert(
                id,
                (
                    format!("'{}' ({})", spec.name, spec.address),
                    trusted,
                    reachable,
                    keep.len(),
                ),
            );
        }
        keep.push((spec, i >= listed));
    }
    let joined = keep.iter().filter(|(_, joined)| *joined).count();
    let keep: Vec<ShardSpec> = keep.into_iter().map(|(s, _)| s).collect();
    // A dropped duplicate's connection goes with it.
    prepared.retain(|addr, _| keep.iter().any(|s| s.address == *addr));
    *shards = keep;
    Ok((prepared, joined))
}

/// Append the shards that joined to the listed ones. A joined shard that
/// resolves to an address already present (listed, or joined under another
/// spelling) is skipped, and names are made unique across the merged list
/// (`name#2`, ...) so logs and errors are unambiguous.
///
/// `listed_addrs`, when given, is what each of `shards` already resolved to
/// (in order); otherwise they are resolved here.
async fn merge_joined(
    shards: &mut Vec<ShardSpec>,
    found: Vec<ShardSpec>,
    listed_addrs: Option<Vec<Vec<std::net::SocketAddr>>>,
) {
    let mut seen: std::collections::HashSet<std::net::SocketAddr> =
        std::collections::HashSet::new();
    let mut seen_text: std::collections::HashSet<String> = std::collections::HashSet::new();
    // Every address resolved at once: a slow name costs its timeout once,
    // not once per shard.
    let listed_known = listed_addrs.filter(|a| a.len() == shards.len());
    let (listed_addrs, found_addrs) = futures::future::join(
        async {
            match listed_known {
                Some(addrs) => addrs,
                None => {
                    futures::future::join_all(shards.iter().map(|s| resolve_all(&s.address))).await
                }
            }
        },
        futures::future::join_all(found.iter().map(|s| resolve_all(&s.address))),
    )
    .await;
    for (s, addrs) in shards.iter().zip(listed_addrs) {
        seen_text.insert(s.address.clone());
        seen.extend(addrs);
    }
    let mut names: std::collections::HashSet<String> =
        shards.iter().map(|s| s.name.clone()).collect();
    for (mut spec, resolved) in found.into_iter().zip(found_addrs) {
        if seen_text.contains(&spec.address) || resolved.iter().any(|a| seen.contains(a)) {
            tracing::warn!(
                "shard '{}' at {} is already in the cluster (listed, or joined under \
                 another address); keeping the first entry",
                spec.name,
                spec.address
            );
            continue;
        }
        seen_text.insert(spec.address.clone());
        seen.extend(resolved);
        spec.name = super::discovery::unique_name(&spec.name, &mut names);
        shards.push(spec);
    }
}

#[cfg(test)]
mod sendable_tests {
    use super::*;
    use crate::model::layers::RMSNorm;
    use crate::model::layers::{
        Attention, AttentionLayer, FeedForward, FfnLayer, TransformerLayer,
    };
    use crate::tensor::Tensor;

    const H: usize = 8;

    fn vec1(n: usize) -> Tensor {
        Tensor::from_f32(&vec![0.5f32; n], vec![n]).unwrap()
    }
    fn mat(r: usize, c: usize) -> Tensor {
        Tensor::from_f32(&vec![0.5f32; r * c], vec![r, c]).unwrap()
    }
    fn lin() -> Linear {
        Linear::new(mat(H, H), None).unwrap()
    }
    fn rms() -> NormLayer {
        NormLayer::RMS(RMSNorm::new(vec1(H), 1e-5).unwrap())
    }

    /// A plain dense layer, which the protocol CAN carry.
    fn dense_layer() -> TransformerLayer {
        TransformerLayer {
            attn_norm: rms(),
            attn_layer: AttentionLayer::FullAttention(Attention::with_rope_type(
                lin(),
                lin(),
                lin(),
                lin(),
                1,
                1,
                H,
                false,
            )),
            post_attn_norm: None,
            ffn_norm: rms(),
            ffn_layer: FfnLayer::Dense(FeedForward::new(lin(), lin(), lin())),
            post_ffn_norm: None,
            layer_idx: 0,
            use_parallel_residual: false,
            rope_freq_base_override: 0.0,
            plie_inp_gate: None,
            plie_proj: None,
            plie_post_norm: None,
            layer_output_scale: None,
        }
    }

    /// A locally built MoE layer is fine: the experts are on the struct and
    /// `TransformerLayer::forward` runs them. Only what the shard's forward
    /// cannot supply is refused.
    #[test]
    fn the_local_run_guard_accepts_moe_but_refuses_recurrent_and_odd_kv() {
        let mut moe = dense_layer();
        moe.ffn_layer = FfnLayer::Identity; // stand-in for a non-dense FFN kind
        check_layer_runs_locally(&moe).expect("a non-dense FFN kind runs locally");

        let mut odd_kv = dense_layer();
        if let AttentionLayer::FullAttention(a) = &mut odd_kv.attn_layer {
            a.key_length = H * 2;
        }
        let err = check_layer_runs_locally(&odd_kv).expect_err("key_length != head_dim");
        assert!(err.to_string().contains("head_dim"), "{err}");

        let mut plie = dense_layer();
        plie.plie_post_norm = Some(RMSNorm::new(vec1(H), 1e-5).unwrap());
        assert!(check_layer_runs_locally(&plie).is_err());
    }

    /// Plan-level refusals: differences that live ABOVE the layers, where only
    /// the coordinator could notice them.
    #[test]
    fn the_plan_guard_refuses_softcap_and_shared_kv() {
        use crate::model::{Architecture, ModelConfig, ModelPlan};
        let plan = |mutate: &dyn Fn(&mut ModelConfig)| {
            let mut c = ModelConfig {
                num_layers: 2,
                ..Default::default()
            };
            mutate(&mut c);
            ModelPlan {
                architecture: Architecture::Llama,
                config: c,
                layers: Vec::new(),
                shared_bytes: 0,
                shared_tensors: 0,
            }
        };
        refuse_unsupported_for_local_load(&plan(&|_| {})).expect("a plain llama plan is fine");
        let err = refuse_unsupported_for_local_load(&plan(&|c| c.final_logit_softcap = 30.0))
            .expect_err("softcap must be refused");
        assert!(err.to_string().contains("softcap"), "{err}");
        let err =
            refuse_unsupported_for_local_load(&plan(&|c| c.kv_source_layer = Some(vec![0, 0])))
                .expect_err("shared KV must be refused");
        assert!(err.to_string().contains("share"), "{err}");
    }

    /// `load_request` ships the planned `Architecture` VALUE's V41 bit, not
    /// just the shared `"deepseek4"` namespace string, so the shard's value
    /// comparison can tell a V4 plan from a V41 plan (H4b/R1). The string
    /// itself is untouched: both families still send `"deepseek4"`.
    #[test]
    fn load_request_carries_the_v41_discriminator_bit() {
        use crate::model::{Architecture, ModelConfig, ModelPlan};

        let request_for = |arch: Architecture| {
            let coord = Coordinator::new(crate::distributed::config::ClusterConfig {
                model_path: "x.gguf".into(),
                ..Default::default()
            });
            coord
                .load_request(&ModelPlan {
                    architecture: arch,
                    config: ModelConfig {
                        num_layers: 2,
                        ..Default::default()
                    },
                    layers: Vec::new(),
                    shared_bytes: 0,
                    shared_tensors: 0,
                })
                .expect("a model_path is set")
        };

        let v4 = request_for(Architecture::DeepSeekV4);
        assert_eq!(v4.expected_architecture, "deepseek4");
        assert!(
            !v4.expected_is_v41,
            "a V4 plan must clear the discriminator bit"
        );
        let v41 = request_for(Architecture::DeepSeekV41);
        assert_eq!(
            v41.expected_architecture, "deepseek4",
            "the namespace string is shared by design; the bit disambiguates"
        );
        assert!(
            v41.expected_is_v41,
            "a V41 plan must set the discriminator bit"
        );
        let llama = request_for(Architecture::Llama);
        assert_eq!(llama.expected_architecture, "llama");
        assert!(!llama.expected_is_v41);
    }

    /// The baseline must pass, or every refusal below proves nothing.
    #[test]
    fn a_plain_dense_layer_is_sendable() {
        check_layer_is_sendable(&dense_layer()).expect("a dense RMS layer must be sendable");
    }

    /// Each of these was a SILENT drop: the layer went over the wire missing
    /// the feature, the shard rebuilt something that loads clean, and the
    /// model computed different math with no error anywhere. A refusal is the
    /// minimum acceptable behaviour until the wire can carry them.
    #[test]
    fn every_unrepresentable_feature_is_refused_by_name() {
        /// A mutation that makes a dense layer unrepresentable, paired with
        /// the word the refusal must contain.
        type Case = (Box<dyn Fn(&mut TransformerLayer)>, &'static str);

        let cases: Vec<Case> = vec![
            (
                Box::new(|l: &mut TransformerLayer| {
                    if let AttentionLayer::FullAttention(a) = &mut l.attn_layer {
                        a.q_norm = Some(RMSNorm::new(vec1(H), 1e-5).unwrap());
                    }
                }),
                "q_norm/k_norm",
            ),
            (
                Box::new(|l: &mut TransformerLayer| {
                    if let AttentionLayer::FullAttention(a) = &mut l.attn_layer {
                        a.sliding_window = 4096;
                    }
                }),
                "sliding_window",
            ),
            (
                Box::new(|l: &mut TransformerLayer| {
                    if let AttentionLayer::FullAttention(a) = &mut l.attn_layer {
                        a.attn_logit_softcap = 50.0;
                    }
                }),
                "attn_logit_softcap",
            ),
            (
                Box::new(|l: &mut TransformerLayer| {
                    if let AttentionLayer::FullAttention(a) = &mut l.attn_layer {
                        a.rope_dims = H / 2;
                    }
                }),
                "rope_dims",
            ),
            (
                Box::new(|l: &mut TransformerLayer| {
                    if let AttentionLayer::FullAttention(a) = &mut l.attn_layer {
                        a.scale = 0.125;
                    }
                }),
                "scale",
            ),
            (
                Box::new(|l: &mut TransformerLayer| {
                    if let AttentionLayer::FullAttention(a) = &mut l.attn_layer {
                        a.mrope_sections = Some(vec![16, 24, 24]);
                    }
                }),
                "mrope_sections",
            ),
            (
                Box::new(|l: &mut TransformerLayer| l.use_parallel_residual = true),
                "parallel residual",
            ),
            (
                Box::new(|l: &mut TransformerLayer| l.rope_freq_base_override = 500_000.0),
                "RoPE freq_base",
            ),
            (
                Box::new(|l: &mut TransformerLayer| l.post_attn_norm = Some(rms())),
                "post-attention",
            ),
            (
                Box::new(|l: &mut TransformerLayer| l.post_ffn_norm = Some(rms())),
                "post-attention or post-FFN",
            ),
            (
                Box::new(|l: &mut TransformerLayer| {
                    l.plie_post_norm = Some(RMSNorm::new(vec1(H), 1e-5).unwrap())
                }),
                "PLIE",
            ),
            (
                Box::new(|l: &mut TransformerLayer| l.layer_output_scale = Some(0.5)),
                "output scale",
            ),
            (
                Box::new(|l: &mut TransformerLayer| {
                    if let FfnLayer::Dense(f) = &mut l.ffn_layer {
                        f.use_gelu = true;
                    }
                }),
                "GELU",
            ),
            (
                Box::new(|l: &mut TransformerLayer| {
                    if let FfnLayer::Dense(f) = &mut l.ffn_layer {
                        f.w_gate = Linear::new(mat(H, H), Some(vec1(H))).unwrap();
                    }
                }),
                "biases",
            ),
        ];

        for (mutate, expect) in cases {
            let mut layer = dense_layer();
            mutate(&mut layer);
            let err = check_layer_is_sendable(&layer)
                .expect_err(&format!("a layer with {expect} must be refused"));
            let msg = err.to_string();
            assert!(
                msg.contains(expect),
                "the refusal must name what it cannot carry; wanted {expect:?}, got: {msg}"
            );
        }
    }
}

#[cfg(test)]
mod merge_tests {
    use super::{DistributedError, DistributedResult, ShardSpec, merge_joined};

    fn spec(name: &str, address: &str) -> ShardSpec {
        ShardSpec {
            name: name.into(),
            address: address.into(),
            layer_start: None,
            layer_end: None,
        }
    }

    #[tokio::test]
    async fn joined_shards_are_deduplicated_and_uniquely_named() {
        let mut shards = vec![spec("gpu-a", "localhost:50051")];
        merge_joined(
            &mut shards,
            vec![
                // The listed shard, joined under its IP: skipped.
                spec("gpu-a", "127.0.0.1:50051"),
                // A new shard reusing the listed name: renamed.
                spec("gpu-a", "127.0.0.1:50052"),
                // The same new shard twice under another spelling: skipped.
                spec("gpu-b", "[::ffff:127.0.0.1]:50052"),
                spec("gpu-c", "127.0.0.1:50053"),
            ],
            None,
        )
        .await;
        let got: Vec<(&str, &str)> = shards
            .iter()
            .map(|s| (s.name.as_str(), s.address.as_str()))
            .collect();
        assert_eq!(
            got,
            [
                ("gpu-a", "localhost:50051"),
                ("gpu-a#2", "127.0.0.1:50052"),
                ("gpu-c", "127.0.0.1:50053"),
            ]
        );
    }

    /// One shard failing while another stalls forever: setup reports the
    /// failure after the grace, instead of waiting on the stalled shard.
    #[tokio::test]
    async fn a_failed_setup_does_not_wait_for_a_stalled_shard() {
        let failing = async { Err::<u32, _>(DistributedError::Shard("refused".into())) };
        let stalled = async {
            futures::future::pending::<()>().await;
            Ok::<u32, DistributedError>(1)
        };
        let started = tokio::time::Instant::now();
        let futs: Vec<
            std::pin::Pin<Box<dyn std::future::Future<Output = DistributedResult<u32>>>>,
        > = vec![Box::pin(failing), Box::pin(stalled)];
        let grace = std::time::Duration::from_millis(200);
        let err = super::settle_all_within(futs, grace, None)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("refused"), "{err}");
        assert!(started.elapsed() >= grace);
        assert!(started.elapsed() < std::time::Duration::from_secs(5));
        // All succeeding: every result, in order.
        let ok: Vec<std::pin::Pin<Box<dyn std::future::Future<Output = DistributedResult<u32>>>>> =
            vec![Box::pin(async { Ok(1) }), Box::pin(async { Ok(2) })];
        assert_eq!(super::settle_all(ok, None).await.unwrap(), vec![1, 2]);
    }

    /// Addresses discovery already resolved for the listed shards are used
    /// as they are (not looked up again): a joined shard at one of them is
    /// recognised even when the listed spelling no longer resolves.
    #[tokio::test]
    async fn merge_joined_reuses_the_listed_resolution() {
        let mut shards = vec![spec("gpu-a", "listed.invalid:50051")];
        merge_joined(
            &mut shards,
            vec![spec("gpu-x", "127.0.0.1:50051")],
            Some(vec![vec!["127.0.0.1:50051".parse().unwrap()]]),
        )
        .await;
        assert_eq!(shards.len(), 1, "the joined shard is the listed one");
    }

    #[tokio::test]
    async fn renamed_shards_never_collide_with_existing_suffixes() {
        let mut shards = vec![spec("a", "127.0.0.1:50061")];
        merge_joined(
            &mut shards,
            vec![spec("a", "127.0.0.1:50062"), spec("a#2", "127.0.0.1:50063")],
            None,
        )
        .await;
        let names: Vec<&str> = shards.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names, ["a", "a#2", "a#2#2"]);
        let unique: std::collections::HashSet<&str> = names.iter().copied().collect();
        assert_eq!(unique.len(), names.len());
    }

    const TIMEOUTS: (std::time::Duration, std::time::Duration) = (
        std::time::Duration::from_secs(3),
        std::time::Duration::from_secs(3),
    );

    fn creds() -> crate::distributed::shard_auth::ShardCredentials {
        crate::distributed::shard_auth::ShardCredentials {
            secret: crate::distributed::secret::Secret::from_bytes(
                b"dedupe-test-secret-0123456789abcdef".to_vec(),
            ),
            root_id: "root-test".into(),
            verify_address: true,
            must_prove: Default::default(),
            cluster: String::new(),
        }
    }

    /// A shard holding [`creds`]'s secret (one that joined), so it proves
    /// its instance id.
    async fn serve_shard() -> (String, u16) {
        let shard =
            crate::distributed::ShardServer::new("probe", false).with_secret(creds().secret);
        let id = shard.instance_id().to_string();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(shard.serve_on(listener));
        (id, port)
    }

    /// One process listed and joined under two spellings: the joined entry
    /// goes, the listed one stays; an unprobeable joined shard is kept.
    #[tokio::test]
    async fn identity_dedupe_drops_joined_duplicates_only() {
        let (_id, port) = serve_shard().await;
        let unreachable = {
            let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            l.local_addr().unwrap().port()
        };
        let mut shards = vec![
            spec("listed", &format!("127.0.0.1:{port}")),
            spec("joined-alias", &format!("localhost:{port}")),
            spec("joined-down", &format!("127.0.0.1:{unreachable}")),
        ];
        let c = creds();
        let (prepared, joined) =
            super::dedupe_by_identity(&mut shards, 1, &Default::default(), Some(&c), TIMEOUTS)
                .await
                .unwrap();
        // The connection used to learn the id is handed on (no second dial),
        // and the dropped duplicate's is not.
        assert!(prepared.contains_key(&format!("127.0.0.1:{port}")));
        assert!(!prepared.contains_key(&format!("localhost:{port}")));
        let names: Vec<&str> = shards.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names, ["listed", "joined-down"]);
        assert_eq!(joined, 1, "the joined entry kept");

        // Two LISTED entries for one process would be two stages
        // overwriting each other: a config error naming both.
        let mut shards = vec![
            spec("a", &format!("127.0.0.1:{port}")),
            spec("b", &format!("localhost:{port}")),
        ];
        let e = super::dedupe_by_identity(&mut shards, 2, &Default::default(), Some(&c), TIMEOUTS)
            .await
            .unwrap_err()
            .to_string();
        assert!(e.contains("same shard process") && e.contains("'b'"), "{e}");

        // Ids that are not proven (asked without the secret) drop nothing:
        // an endpoint repeating an id is no reason to drop a shard.
        let mut shards = vec![
            spec("listed", &format!("127.0.0.1:{port}")),
            spec("joined-alias", &format!("localhost:{port}")),
        ];
        super::dedupe_by_identity(&mut shards, 1, &Default::default(), None, TIMEOUTS)
            .await
            .unwrap();
        assert_eq!(shards.len(), 2);
    }

    /// One process listed at an address that no longer answers and joined
    /// from another: the reachable path is kept, not the dead one.
    #[tokio::test]
    async fn identity_dedupe_keeps_the_reachable_path() {
        let (id, port) = serve_shard().await;
        let unreachable = {
            let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            l.local_addr().unwrap().port()
        };
        let dead = format!("127.0.0.1:{unreachable}");
        let mut shards = vec![
            spec("listed-dead", &dead),
            spec("joined", &format!("127.0.0.1:{port}")),
        ];
        let known = std::collections::HashMap::from([(dead, id)]);
        let c = creds();
        let (prepared, joined) =
            super::dedupe_by_identity(&mut shards, 1, &known, Some(&c), TIMEOUTS)
                .await
                .unwrap();
        let names: Vec<&str> = shards.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names, ["joined"]);
        // It stands for the listed shard: no joined slot counted.
        assert_eq!(joined, 0);
        assert!(prepared.contains_key(&format!("127.0.0.1:{port}")));
    }

    #[test]
    fn a_joined_shortfall_is_an_error() {
        assert!(super::check_joined_count("lab", 2, 2).is_ok());
        assert!(super::check_joined_count("lab", 3, 0).is_ok());
        assert!(super::check_joined_count("lab", 0, 0).is_ok());
        let err = super::check_joined_count("lab", 1, 2)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("1 distinct joined shard(s), 2 expected"),
            "{err}"
        );
    }
}

#[cfg(test)]
mod recovery_wait_tests {
    use super::{DistributedError, RecoveryWait, recovery_wait};

    /// Recovery waits out refusals by their STATUS (never by rewordable
    /// text): the holder check, and the load guard.
    #[test]
    fn recovery_waits_are_judged_by_status() {
        let status = DistributedError::Status;
        assert_eq!(
            recovery_wait(&status(tonic::Status::permission_denied("anything"))),
            Some(RecoveryWait::NotHeld)
        );
        assert_eq!(
            recovery_wait(&status(tonic::Status::unavailable(format!(
                "{}; later",
                crate::distributed::shard::LOAD_IN_PROGRESS
            )))),
            Some(RecoveryWait::Loading)
        );
        assert_eq!(
            recovery_wait(&status(tonic::Status::unavailable("connection refused"))),
            None
        );
        // Words alone (an error said as a string) are never a wait.
        assert_eq!(
            recovery_wait(&DistributedError::Shard(
                crate::distributed::shard_auth::NOT_HELD.to_string()
            )),
            None
        );
    }
}
