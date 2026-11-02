//! Background loader pool: workers pull `(layer, expert)` fetch requests off
//! a two-priority queue and run a caller-supplied callback. The pool is owned
//! by `ExpertStore` (built in `ExpertStore::new`) and exercised by the
//! deferred/lookahead prefetch hooks in `LlamaModel::forward`, which submit
//! demand/speculative requests as the forward loop routes each layer.

use std::collections::{HashMap, VecDeque};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

/// Whether a prefetch request is on the hot path (blocking the current
/// forward pass) or purely speculative lookahead.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Priority {
    /// Needed now — never cancelled by an epoch bump.
    Demand,
    /// Best-effort lookahead — dropped if stale (`epoch < current`) by the
    /// time a worker would run it.
    Speculative,
}

/// A single background fetch request for one `(layer, expert)`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PrefetchRequest {
    pub layer: usize,
    pub expert: usize,
    pub epoch: u64,
    pub priority: Priority,
}

/// What `LoaderPool::submit` did with a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SubmitOutcome {
    /// A brand-new key was queued: a new job.
    Queued,
    /// A still-queued speculative job for the same key was promoted to
    /// demand. The job already existed, so this is not a new submission.
    Upgraded,
    /// The request duplicated a job already queued or running and was
    /// dropped.
    Duplicate,
}

struct PoolState {
    demand: VecDeque<(usize, usize)>,
    speculative: VecDeque<PrefetchRequest>,
    /// Priority of every key currently queued OR in flight (a worker has
    /// popped it and is running `run(layer, expert)` for it). A key stays
    /// in this map for the full lifetime of the request — from `submit`
    /// until the callback returns — so a concurrent `submit` for the same
    /// `(layer, expert)` always sees it and can dedup or upgrade instead of
    /// enqueuing a duplicate fetch.
    queued: HashMap<(usize, usize), Priority>,
    epoch: u64,
    shutdown: bool,
}

/// A fixed-size pool of background worker threads that materialize experts
/// on demand or speculatively. Demand requests always run before
/// speculative ones and are never cancelled; speculative requests are
/// dropped (not run) if the pool's epoch has advanced past the request's
/// epoch by the time a worker would service it — this lets a caller cancel
/// an entire in-flight speculative batch cheaply by bumping the epoch
/// (e.g. on a new generation step) rather than tracking/cancelling each
/// request individually.
pub(crate) struct LoaderPool {
    state: Arc<Mutex<PoolState>>,
    cond: Arc<Condvar>,
    workers: Vec<JoinHandle<()>>,
}

impl LoaderPool {
    /// Spawn up to `n_workers` background threads that call `run(layer,
    /// expert)` for each dequeued request. `run` must be safe to call
    /// concurrently from multiple threads. A panic inside `run` is caught and
    /// ignored — prefetch work is advisory, so a single bad fetch must not
    /// take down a worker thread or the process.
    ///
    /// Thread creation degrades instead of panicking: if the OS refuses a
    /// worker, a warning is logged and the pool runs with the workers it got;
    /// if it refuses every one, `None` is returned and the caller runs with
    /// prefetch off (prefetch is advisory, a demand fetch stays correct).
    pub(crate) fn new<F>(n_workers: usize, run: F) -> Option<Self>
    where
        F: Fn(usize, usize) + Send + Sync + 'static,
    {
        Self::with_spawner(n_workers, run, |i, body| {
            std::thread::Builder::new()
                .name(format!("llrs-prefetch-{i}"))
                .spawn(body)
        })
    }

    /// [`Self::new`] with the thread creation supplied by the caller, so a
    /// test can make it fail. `spawn(i, body)` starts worker `i` running
    /// `body`.
    pub(super) fn with_spawner<F, S>(n_workers: usize, run: F, mut spawn: S) -> Option<Self>
    where
        F: Fn(usize, usize) + Send + Sync + 'static,
        S: FnMut(usize, Box<dyn FnOnce() + Send + 'static>) -> std::io::Result<JoinHandle<()>>,
    {
        let state = Arc::new(Mutex::new(PoolState {
            demand: VecDeque::new(),
            speculative: VecDeque::new(),
            queued: HashMap::new(),
            epoch: 0,
            shutdown: false,
        }));
        let cond = Arc::new(Condvar::new());
        let run = Arc::new(run);

        let mut workers = Vec::with_capacity(n_workers);
        for i in 0..n_workers {
            let state = Arc::clone(&state);
            let cond = Arc::clone(&cond);
            let run = Arc::clone(&run);
            match spawn(i, Box::new(move || Self::worker_loop(state, cond, run))) {
                Ok(handle) => workers.push(handle),
                Err(e) => {
                    tracing::warn!(
                        "streaming: could not spawn prefetch worker {} of {n_workers} ({e}); \
                         running with {}",
                        i + 1,
                        workers.len()
                    );
                    break;
                }
            }
        }
        if workers.is_empty() {
            if n_workers > 0 {
                tracing::warn!("streaming: no prefetch worker could be spawned; prefetch is off");
            }
            return None;
        }

        Some(Self {
            state,
            cond,
            workers,
        })
    }

    /// Test-only: the number of worker threads the pool runs.
    #[cfg(test)]
    pub(crate) fn worker_count(&self) -> usize {
        self.workers.len()
    }

    /// Test-only: whether the pool has nothing queued and nothing running
    /// (every submitted job has either been dropped or its callback has
    /// returned).
    #[cfg(test)]
    pub(crate) fn is_idle(&self) -> bool {
        let guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
        guard.demand.is_empty() && guard.speculative.is_empty() && guard.queued.is_empty()
    }

    fn worker_loop<F>(state: Arc<Mutex<PoolState>>, cond: Arc<Condvar>, run: Arc<F>)
    where
        F: Fn(usize, usize) + Send + Sync + 'static,
    {
        loop {
            let mut guard = state.lock().unwrap_or_else(|p| p.into_inner());
            loop {
                // Shut down promptly, discarding any remaining queued work.
                // Prefetch is advisory and `run` closes over a `Weak` back
                // into the owning `ExpertStore` (see `ExpertStore::new`):
                // `ExpertStore`'s field order drops its own strong
                // `Arc<ExpertStoreInner>` BEFORE this pool (`inner` is
                // declared first, `pool` second, and Rust drops fields in
                // declaration order), so by the time `Drop for LoaderPool`
                // sets `shutdown` and joins here, `weak.upgrade()` inside
                // `run` is already returning `None` for any request we'd
                // pop. Draining at that point would just burn time running
                // no-op callbacks instead of joining promptly, so we break
                // immediately instead of trying to finish the queue.
                if guard.shutdown {
                    return;
                }
                if !guard.demand.is_empty() || !guard.speculative.is_empty() {
                    break;
                }
                guard = cond.wait(guard).unwrap_or_else(|p| p.into_inner());
            }

            // NOTE: the popped key is deliberately left in `guard.queued` here
            // (unless it's a stale speculative being dropped without running) —
            // it must stay present for the full duration of `run` below so a
            // concurrent `submit` for the same `(layer, expert)` dedups against
            // in-flight work instead of enqueuing a duplicate fetch. It is
            // removed only after the callback returns, further down.
            let job = if let Some(key) = guard.demand.pop_front() {
                Some(key)
            } else if let Some(req) = guard.speculative.pop_front() {
                let key = (req.layer, req.expert);
                if req.epoch < guard.epoch {
                    // Stale speculative request — drop without running, and
                    // remove it from `queued` now since nothing will run it.
                    guard.queued.remove(&key);
                    None
                } else {
                    Some(key)
                }
            } else {
                None
            };
            drop(guard);

            if let Some((layer, expert)) = job {
                let _ = catch_unwind(AssertUnwindSafe(|| run(layer, expert)));

                let mut guard = state.lock().unwrap_or_else(|p| p.into_inner());
                guard.queued.remove(&(layer, expert));
                drop(guard);
            }
        }
    }

    /// Enqueue a prefetch request. Deduplicated against requests currently
    /// queued (whether demand or speculative) or in flight for the same
    /// `(layer, expert)` — a duplicate submission is a no-op, EXCEPT that a
    /// `Demand` submission for a key currently queued (not yet popped by a
    /// worker) as `Speculative` is a priority upgrade: it is moved from the
    /// speculative queue onto the demand queue so it runs ahead of other
    /// speculative work and is immune to epoch-based cancellation. A
    /// `Demand` submission for a key that is already in flight (a worker has
    /// popped it and is running the callback) is a true no-op — the fetch is
    /// already happening and can't be reordered or un-cancelled after the
    /// fact.
    /// Returns what happened to the request: `Queued` for a brand-new key,
    /// `Upgraded` when it promoted a still-queued speculative job of the
    /// same key to demand (the job already existed, so this is NOT a new
    /// submission), `Duplicate` when it duplicated a job already queued or
    /// running, which is dropped.
    pub(crate) fn submit(&self, req: PrefetchRequest) -> SubmitOutcome {
        let key = (req.layer, req.expert);
        let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());

        let mut outcome = SubmitOutcome::Duplicate;
        match guard.queued.get(&key).copied() {
            None => {
                // Brand-new key: enqueue as requested.
                guard.queued.insert(key, req.priority);
                match req.priority {
                    Priority::Demand => guard.demand.push_back(key),
                    Priority::Speculative => guard.speculative.push_back(req),
                }
                outcome = SubmitOutcome::Queued;
            }
            Some(Priority::Speculative) if req.priority == Priority::Demand => {
                // Priority upgrade — but only possible if the request is
                // still sitting in the speculative queue. If it isn't, a
                // worker has already popped it and is running (or about to
                // run) it; that's a true no-op, nothing left to upgrade.
                if let Some(pos) = guard
                    .speculative
                    .iter()
                    .position(|r| (r.layer, r.expert) == key)
                {
                    guard.speculative.remove(pos);
                    guard.demand.push_back(key);
                    guard.queued.insert(key, Priority::Demand);
                    outcome = SubmitOutcome::Upgraded;
                }
            }
            Some(Priority::Speculative) if req.priority == Priority::Speculative => {
                // The same guess again. Still a duplicate — but if the queued
                // job is from an older epoch, carry the newer epoch over to
                // it: a worker would otherwise drop the old job as stale and
                // the fresh guess, deduplicated against it, would be lost.
                if let Some(queued) = guard
                    .speculative
                    .iter_mut()
                    .find(|r| (r.layer, r.expert) == key)
                {
                    queued.epoch = queued.epoch.max(req.epoch);
                }
            }
            Some(_) => {
                // True duplicate: already queued/in-flight as Demand (any
                // resubmission is a no-op), or a speculative job already
                // running.
            }
        }

        drop(guard);
        if outcome != SubmitOutcome::Duplicate {
            self.cond.notify_one();
        }
        outcome
    }

    /// Advance the pool's epoch. Speculative requests still queued whose
    /// `epoch` is less than the new value are dropped by workers before
    /// running (cheap cancellation of a stale batch). Returns the new
    /// epoch.
    pub(crate) fn bump_epoch(&self) -> u64 {
        let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
        guard.epoch += 1;
        guard.epoch
    }

    /// Drop every still-QUEUED speculative request for a layer BEFORE
    /// `layer` (in-flight ones finish). Called when a demand fetch for
    /// `layer` starts: the forward pass has moved past those layers for this
    /// step, so a guess for one of them can no longer be used and its read
    /// would only steal device bandwidth from the layers still to come.
    /// Guesses for `layer` itself and later layers are kept — a later chunk
    /// or token of the same layer may still need them. (A new forward step
    /// cancels everything left over through the epoch.) Returns how many
    /// were dropped.
    ///
    /// The queue is shared by every sequence using the owning store, and a
    /// request does not record which sequence submitted it: when several
    /// sequences share one store (e.g. concurrent server requests on one
    /// streamed model), a demand fetch for `layer` by one sequence also
    /// drops the still-queued guesses OTHER sequences made for earlier
    /// layers, which they may not have reached yet. Those guesses are lost
    /// (the other sequence's demand fetch reads the expert itself); this is
    /// a throughput effect only, never a correctness one.
    pub(crate) fn drop_speculative_before_layer(&self, layer: usize) -> usize {
        let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let before = guard.speculative.len();
        if before == 0 {
            return 0;
        }
        let PoolState {
            speculative,
            queued,
            ..
        } = &mut *guard;
        speculative.retain(|r| {
            if r.layer < layer {
                queued.remove(&(r.layer, r.expert));
                false
            } else {
                true
            }
        });
        before - guard.speculative.len()
    }

    /// The pool's current epoch, read under the lock. New speculative
    /// submissions stamp themselves with this so a later `bump_epoch` can
    /// cancel them; demand submissions ignore epoch entirely.
    pub(crate) fn current_epoch(&self) -> u64 {
        let guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
        guard.epoch
    }
}

impl Drop for LoaderPool {
    fn drop(&mut self) {
        {
            let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
            guard.shutdown = true;
        }
        self.cond.notify_all();
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drop_speculative_before_layer_drops_only_earlier_layers_queued_guesses() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::{Arc, Mutex};
        let gate = Arc::new(AtomicBool::new(false));
        let started = Arc::new(AtomicBool::new(false));
        let ran = Arc::new(Mutex::new(Vec::new()));
        let (g, st, r) = (Arc::clone(&gate), Arc::clone(&started), Arc::clone(&ran));
        let pool = LoaderPool::new(1, move |layer, expert| {
            if (layer, expert) == (9, 9) {
                st.store(true, Ordering::Release);
                // Bounded: a test that never opens the gate must not wedge
                // this worker (and `LoaderPool::drop`'s join) forever.
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
                while !g.load(Ordering::Acquire) && std::time::Instant::now() < deadline {
                    std::thread::sleep(std::time::Duration::from_micros(50));
                }
            }
            r.lock().unwrap().push((layer, expert));
        })
        .expect("one worker spawns");
        // Declared after `pool`, so it drops first: an assertion failing
        // before the gate is opened below still releases the parked worker
        // before `LoaderPool::drop` joins it.
        struct OpenOnDrop(Arc<AtomicBool>);
        impl Drop for OpenOnDrop {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }
        let _open_gate = OpenOnDrop(Arc::clone(&gate));
        let req = |layer, expert, priority| PrefetchRequest {
            layer,
            expert,
            epoch: 0,
            priority,
        };
        // Park the only worker so everything below stays queued.
        pool.submit(req(9, 9, Priority::Demand));
        let t0 = std::time::Instant::now();
        while !started.load(Ordering::Acquire) {
            assert!(
                t0.elapsed().as_secs() < 10,
                "the worker never picked up the parking job"
            );
            std::thread::sleep(std::time::Duration::from_micros(50));
        }
        assert_eq!(
            pool.submit(req(2, 1, Priority::Speculative)),
            SubmitOutcome::Queued,
            "a new key is queued"
        );
        assert_eq!(
            pool.submit(req(2, 1, Priority::Speculative)),
            SubmitOutcome::Duplicate,
            "a duplicate of a queued job is dropped (and reported so)"
        );
        // A demand resubmission of a still-queued guess upgrades the
        // existing job — it is not a new one (the store counts only
        // `Queued` as a submission) — and a further demand resubmission is
        // a plain duplicate.
        assert_eq!(
            pool.submit(req(5, 7, Priority::Speculative)),
            SubmitOutcome::Queued
        );
        assert_eq!(
            pool.submit(req(5, 7, Priority::Demand)),
            SubmitOutcome::Upgraded
        );
        assert_eq!(
            pool.submit(req(5, 7, Priority::Demand)),
            SubmitOutcome::Duplicate
        );
        pool.submit(req(3, 1, Priority::Speculative));
        pool.submit(req(4, 1, Priority::Speculative));
        pool.submit(req(2, 2, Priority::Speculative));
        pool.submit(req(1, 5, Priority::Demand));
        // Layer 3's demand fetch starts: layers 1-2's queued guesses are
        // stale and dropped; layer 3's and 4's stay; demand work is untouched.
        assert_eq!(pool.drop_speculative_before_layer(3), 2);
        // A dropped key can be submitted again (its dedup entry is gone).
        assert_eq!(
            pool.submit(req(2, 2, Priority::Speculative)),
            SubmitOutcome::Queued
        );
        gate.store(true, Ordering::Release);
        let t0 = std::time::Instant::now();
        while ran.lock().unwrap().len() < 6 && t0.elapsed().as_secs() < 10 {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let mut got = ran.lock().unwrap().clone();
        got.sort_unstable();
        // The upgraded (5, 7) runs exactly once.
        assert_eq!(got, vec![(1, 5), (2, 2), (3, 1), (4, 1), (5, 7), (9, 9)]);
    }

    #[test]
    fn pool_runs_demand_before_speculative_and_cancels_stale() {
        use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
        use std::sync::{Arc, Mutex};
        let order = Arc::new(Mutex::new(Vec::<(usize, usize)>::new()));
        let ran = Arc::new(AtomicU64::new(0));
        // Occupy the single worker BEFORE the jobs under test are submitted.
        //
        // An earlier version gated inside the callback and claimed that held
        // the worker "on its first dequeue". It did not: the pop happens
        // before the callback runs, so a worker that woke between the first
        // and second `submit` popped the lone speculative job, blocked on the
        // gate holding it, and ran it first when the gate opened -- exactly
        // the ordering the test exists to rule out. CI's throttled scheduling
        // hit that window (PR #41).
        //
        // So: submit a plain job first and let the worker block INSIDE it on
        // the gate. Everything submitted after that is queued while the
        // worker is busy, and the pool's choice on the next pop -- demand
        // before speculative -- is what gets observed. No timing involved.
        let gate_open = Arc::new(AtomicBool::new(false));
        let blocker_started = Arc::new(AtomicBool::new(false));
        let o2 = Arc::clone(&order);
        let r2 = Arc::clone(&ran);
        let g2 = Arc::clone(&gate_open);
        let b2 = Arc::clone(&blocker_started);
        let pool = LoaderPool::new(1, move |layer, expert| {
            if (layer, expert) == (0, 0) {
                b2.store(true, Ordering::Release);
                while !g2.load(Ordering::Acquire) {
                    std::thread::sleep(std::time::Duration::from_micros(50));
                }
            }
            o2.lock().unwrap().push((layer, expert));
            r2.fetch_add(1, Ordering::SeqCst);
        })
        .expect("one worker spawns");
        let epoch0 = 0;
        // The blocker. Wait until the worker has actually picked it up, so the
        // submissions below cannot be popped before it.
        pool.submit(PrefetchRequest {
            layer: 0,
            expert: 0,
            epoch: epoch0,
            priority: Priority::Demand,
        });
        let mut waited = 0;
        while !blocker_started.load(Ordering::Acquire) && waited < 2000 {
            std::thread::sleep(std::time::Duration::from_millis(1));
            waited += 1;
        }
        assert!(
            blocker_started.load(Ordering::Acquire),
            "worker never picked up the blocker"
        );

        // Submit speculative first, then demand: demand must run first.
        pool.submit(PrefetchRequest {
            layer: 0,
            expert: 9,
            epoch: epoch0,
            priority: Priority::Speculative,
        });
        pool.submit(PrefetchRequest {
            layer: 0,
            expert: 1,
            epoch: epoch0,
            priority: Priority::Demand,
        });
        // Dedup: a duplicate demand for (0,1) must not run twice.
        pool.submit(PrefetchRequest {
            layer: 0,
            expert: 1,
            epoch: epoch0,
            priority: Priority::Demand,
        });
        gate_open.store(true, Ordering::Release);
        // `Drop` now discards any still-queued work instead of draining it
        // (M1: shutdown is prompt, not a drain point — see `worker_loop`), so
        // wait until the demand job (0,1) has actually been recorded before
        // dropping the pool. Waiting on "any job ran" is not sufficient: if
        // the speculative (0,9) happens to run first, `ran` goes nonzero
        // while (0,1) is still queued, and drop would discard it.
        let mut waited = 0;
        while !order
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .contains(&(0, 1))
            && waited < 2000
        {
            std::thread::sleep(std::time::Duration::from_millis(1));
            waited += 1;
        }
        drop(pool); // joins workers
        let recorded = order.lock().unwrap_or_else(|p| p.into_inner()).clone();
        // Demand (0,1) ran; ran exactly once for it (dedup); speculative may or may
        // not have run depending on timing, but (0,1) appears before any (0,9).
        assert!(recorded.contains(&(0, 1)));
        let pos_demand = recorded.iter().position(|&k| k == (0, 1)).unwrap();
        if let Some(pos_spec) = recorded.iter().position(|&k| k == (0, 9)) {
            assert!(pos_demand < pos_spec, "demand must precede speculative");
        }
        // dedup: (0,1) recorded at most once
        assert_eq!(recorded.iter().filter(|&&k| k == (0, 1)).count(), 1);
    }

    #[test]
    fn pool_upgrades_speculative_to_demand_on_resubmit() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::{Arc, Barrier, Mutex};

        let order = Arc::new(Mutex::new(Vec::<(usize, usize)>::new()));
        let o2 = Arc::clone(&order);

        // Gate the first job the single worker picks up so we can submit the
        // rest of the batch (speculative filler + the demand upgrade) while
        // the worker is still blocked waiting on the barrier, guaranteeing
        // deterministic queue contents regardless of scheduling.
        let gate = Arc::new(Barrier::new(2));
        let g2 = Arc::clone(&gate);
        let gated_once = Arc::new(AtomicBool::new(false));
        let gated_once2 = Arc::clone(&gated_once);

        let pool = LoaderPool::new(1, move |layer, expert| {
            if !gated_once2.swap(true, Ordering::SeqCst) {
                g2.wait();
            }
            o2.lock().unwrap().push((layer, expert));
        })
        .expect("one worker spawns");

        // Submit a throwaway speculative request first: the lone worker
        // will pop and block on it (via the gate), holding the queue open
        // for the rest of this test's setup.
        pool.submit(PrefetchRequest {
            layer: 9,
            expert: 9,
            epoch: 0,
            priority: Priority::Speculative,
        });

        // Submit (0,5) as Speculative at epoch 0, then filler (0,9) Speculative,
        // then resubmit (0,5) as Demand — this must upgrade it: move it ahead
        // of (0,9) onto the demand queue and make it immune to epoch cancellation.
        pool.submit(PrefetchRequest {
            layer: 0,
            expert: 5,
            epoch: 0,
            priority: Priority::Speculative,
        });
        pool.submit(PrefetchRequest {
            layer: 0,
            expert: 9,
            epoch: 0,
            priority: Priority::Speculative,
        });
        pool.submit(PrefetchRequest {
            layer: 0,
            expert: 5,
            epoch: 0,
            priority: Priority::Demand,
        });

        // Bump the epoch so any epoch-0 speculative still queued would be
        // cancelled. (0,5) must survive this because it was upgraded to Demand.
        pool.bump_epoch();

        // Release the gated worker so it drains the queue.
        gate.wait();

        // `Drop` now discards any still-queued work instead of draining it
        // (M1: shutdown is prompt, not a drain point — see `worker_loop`), so
        // wait for the upgraded (0,5) demand job to actually finish before
        // dropping the pool, rather than relying on drop-time draining.
        let mut waited = 0;
        while !order.lock().unwrap().contains(&(0, 5)) && waited < 2000 {
            std::thread::sleep(std::time::Duration::from_millis(1));
            waited += 1;
        }
        drop(pool); // joins workers
        let recorded = order.lock().unwrap().clone();

        assert!(
            recorded.contains(&(0, 5)),
            "demand-upgraded (0,5) must run despite epoch bump; recorded = {recorded:?}"
        );
        let pos_5 = recorded.iter().position(|&k| k == (0, 5)).unwrap();
        if let Some(pos_9) = recorded.iter().position(|&k| k == (0, 9)) {
            assert!(
                pos_5 < pos_9,
                "upgraded demand (0,5) must run before speculative (0,9); recorded = {recorded:?}"
            );
        }
    }

    /// C1: discriminates EPOCH cancellation from shutdown-discard. The prior
    /// version flooded 50 epoch-0 specs, bumped, then `drop`ped the pool and
    /// asserted `ran.len() < 50` — but `worker_loop` checks `shutdown` BEFORE
    /// popping, so `drop` discards the whole queue regardless of epoch. That
    /// test passed even with the `req.epoch < state.epoch` staleness check
    /// deleted (zero real coverage of epoch cancellation).
    ///
    /// This version never relies on `drop` for draining. A single worker is
    /// gated behind a `Barrier` (same pattern as
    /// `pool_upgrades_speculative_to_demand_on_resubmit`) so the queue is fully
    /// populated before any draining begins. We submit STALE epoch-0 specs for
    /// ids `0..K` FIRST, `bump_epoch()` (pool epoch → 1), then FRESH epoch-1
    /// specs for ids `K..2K`. Because the speculative queue is FIFO
    /// (`push_back`/`pop_front`) and there is exactly one worker, every stale id
    /// is popped BEFORE any fresh id. So once all fresh ids have run, every
    /// stale id has already been popped — and if the staleness check works,
    /// dropped without running. We bounded-spin until all fresh ids appear, THEN
    /// assert no stale id was recorded. Deleting the `req.epoch < state.epoch`
    /// drop makes the stale ids run and appear → this assertion fails.
    #[test]
    fn pool_drops_stale_speculative_after_epoch_bump() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::{Arc, Barrier, Mutex};

        const K: usize = 8;

        let ran = Arc::new(Mutex::new(Vec::<(usize, usize)>::new()));
        let r2 = Arc::clone(&ran);

        // Gate the FIRST job the lone worker pops so we can populate the rest of
        // the queue (stale ids, epoch bump, fresh ids) while the worker is
        // blocked on the barrier — guaranteeing deterministic queue contents.
        let gate = Arc::new(Barrier::new(2));
        let g2 = Arc::clone(&gate);
        let gated_once = Arc::new(AtomicBool::new(false));
        let gated_once2 = Arc::clone(&gated_once);

        let pool = LoaderPool::new(1, move |l, e| {
            if !gated_once2.swap(true, Ordering::SeqCst) {
                g2.wait();
            }
            // Small per-job sleep is only a scheduling aid; correctness rests on
            // the FIFO order + barrier, not on timing.
            std::thread::sleep(std::time::Duration::from_millis(1));
            r2.lock().unwrap().push((l, e));
        })
        .expect("one worker spawns");

        // Throwaway job (distinct key, outside both ranges): the lone worker
        // pops it and blocks on the gate, holding the queue open for setup.
        pool.submit(PrefetchRequest {
            layer: 9,
            expert: 999,
            epoch: 0,
            priority: Priority::Speculative,
        });

        // STALE speculative for ids 0..K stamped epoch 0 (submitted FIRST, so
        // FIFO puts them ahead of the fresh ids).
        for e in 0..K {
            pool.submit(PrefetchRequest {
                layer: 0,
                expert: e,
                epoch: 0,
                priority: Priority::Speculative,
            });
        }
        // Bump the pool epoch to 1: every still-queued epoch-0 spec is now stale.
        let new_epoch = pool.bump_epoch();
        assert_eq!(new_epoch, 1);
        // FRESH speculative for ids K..2K stamped epoch 1 (== pool epoch, NOT
        // stale) — these must run.
        for e in K..2 * K {
            pool.submit(PrefetchRequest {
                layer: 0,
                expert: e,
                epoch: 1,
                priority: Priority::Speculative,
            });
        }

        // Release the worker; it drains the FIFO: throwaway, then all stale ids
        // (popped, epoch 0 < 1 → dropped), then all fresh ids (run).
        gate.wait();

        // Bounded-spin until every FRESH id has run. Once they all have, every
        // stale id (ahead of them in FIFO) has necessarily been popped already.
        let fresh: std::collections::HashSet<(usize, usize)> = (K..2 * K).map(|e| (0, e)).collect();
        let mut waited = 0;
        loop {
            let have: std::collections::HashSet<(usize, usize)> =
                ran.lock().unwrap().iter().copied().collect();
            if fresh.is_subset(&have) || waited >= 5000 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
            waited += 1;
        }

        let recorded: std::collections::HashSet<(usize, usize)> =
            ran.lock().unwrap().iter().copied().collect();
        // All fresh ids ran (sanity: the queue actually drained).
        assert!(
            fresh.is_subset(&recorded),
            "all fresh (epoch-1) specs must run; recorded = {recorded:?}"
        );
        // THE discriminator: no stale (epoch-0) id was run — each was popped and
        // dropped by the `req.epoch < state.epoch` check, never executed.
        for e in 0..K {
            assert!(
                !recorded.contains(&(0, e)),
                "stale epoch-0 spec (0,{e}) must be dropped, not run; recorded = {recorded:?}"
            );
        }
        drop(pool); // joins workers
    }
    /// Worker creation degrades instead of panicking: a refused worker
    /// leaves the pool with the ones already spawned (which still run
    /// jobs), and refusing every worker yields no pool at all.
    #[test]
    fn pool_degrades_when_worker_threads_cannot_be_spawned() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let refuse_from = |limit: usize| {
            move |i: usize, body: Box<dyn FnOnce() + Send + 'static>| {
                if i >= limit {
                    Err(std::io::Error::other("refused"))
                } else {
                    std::thread::Builder::new().spawn(body)
                }
            }
        };

        assert!(LoaderPool::with_spawner(3, |_, _| {}, refuse_from(0)).is_none());

        let ran = Arc::new(AtomicUsize::new(0));
        let r = Arc::clone(&ran);
        let pool = LoaderPool::with_spawner(
            3,
            move |_, _| {
                r.fetch_add(1, Ordering::SeqCst);
            },
            refuse_from(1),
        )
        .expect("one worker spawned");
        assert_eq!(pool.worker_count(), 1);
        for e in 0..4 {
            pool.submit(PrefetchRequest {
                layer: 0,
                expert: e,
                epoch: 0,
                priority: Priority::Demand,
            });
        }
        let t0 = std::time::Instant::now();
        while !pool.is_idle() {
            assert!(t0.elapsed().as_secs() < 10, "the lone worker stalled");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(ran.load(Ordering::SeqCst), 4);
    }

    /// A speculative guess re-made in a newer epoch while the old job is
    /// still queued is not lost: the queued job takes the newer epoch, so a
    /// worker runs it instead of dropping it as stale.
    #[test]
    fn a_requeued_guess_from_a_newer_epoch_survives_the_epoch_bump() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::{Arc, Mutex};
        let gate = Arc::new(AtomicBool::new(false));
        let started = Arc::new(AtomicBool::new(false));
        let ran = Arc::new(Mutex::new(Vec::new()));
        let (g, st, r) = (Arc::clone(&gate), Arc::clone(&started), Arc::clone(&ran));
        let pool = LoaderPool::new(1, move |layer, expert| {
            if (layer, expert) == (9, 9) {
                st.store(true, Ordering::Release);
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
                while !g.load(Ordering::Acquire) && std::time::Instant::now() < deadline {
                    std::thread::sleep(std::time::Duration::from_micros(50));
                }
            }
            r.lock().unwrap().push((layer, expert));
        })
        .expect("one worker spawns");
        struct OpenOnDrop(Arc<AtomicBool>);
        impl Drop for OpenOnDrop {
            fn drop(&mut self) {
                self.0.store(true, Ordering::Release);
            }
        }
        let _open_gate = OpenOnDrop(Arc::clone(&gate));
        let req = |layer, expert, epoch, priority| PrefetchRequest {
            layer,
            expert,
            epoch,
            priority,
        };
        // Park the only worker so the guess below stays queued.
        pool.submit(req(9, 9, 0, Priority::Demand));
        let t0 = std::time::Instant::now();
        while !started.load(Ordering::Acquire) {
            assert!(t0.elapsed().as_secs() < 10, "the worker never parked");
            std::thread::sleep(std::time::Duration::from_micros(50));
        }
        assert_eq!(
            pool.submit(req(2, 1, 0, Priority::Speculative)),
            SubmitOutcome::Queued
        );
        let epoch = pool.bump_epoch();
        assert_eq!(
            pool.submit(req(2, 1, epoch, Priority::Speculative)),
            SubmitOutcome::Duplicate
        );
        gate.store(true, Ordering::Release);
        let t0 = std::time::Instant::now();
        while !ran.lock().unwrap().contains(&(2, 1)) {
            assert!(
                t0.elapsed().as_secs() < 10,
                "the re-made guess was dropped as stale: {:?}",
                ran.lock().unwrap()
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
}
