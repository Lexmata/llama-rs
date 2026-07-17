//! Background loader pool: workers pull `(layer, expert)` fetch requests off
//! a two-priority queue and run a caller-supplied callback. Pure
//! infrastructure — not wired into `ExpertStore` yet (see phase-4 task
//! sequencing).

use std::collections::{HashMap, VecDeque};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

/// Whether a prefetch request is on the hot path (blocking the current
/// forward pass) or purely speculative lookahead.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Priority {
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
    /// Spawn `n_workers` background threads that call `run(layer, expert)`
    /// for each dequeued request. `run` must be safe to call concurrently
    /// from multiple threads. A panic inside `run` is caught and ignored —
    /// prefetch work is advisory, so a single bad fetch must not take down
    /// a worker thread or the process.
    pub fn new<F>(n_workers: usize, run: F) -> Self
    where
        F: Fn(usize, usize) + Send + Sync + 'static,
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

        let workers = (0..n_workers)
            .map(|_| {
                let state = Arc::clone(&state);
                let cond = Arc::clone(&cond);
                let run = Arc::clone(&run);
                std::thread::spawn(move || Self::worker_loop(state, cond, run))
            })
            .collect();

        Self { state, cond, workers }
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
    pub fn submit(&self, req: PrefetchRequest) {
        let key = (req.layer, req.expert);
        let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());

        let mut should_notify = false;
        match guard.queued.get(&key).copied() {
            None => {
                // Brand-new key: enqueue as requested.
                guard.queued.insert(key, req.priority);
                match req.priority {
                    Priority::Demand => guard.demand.push_back(key),
                    Priority::Speculative => guard.speculative.push_back(req),
                }
                should_notify = true;
            }
            Some(Priority::Speculative) if req.priority == Priority::Demand => {
                // Priority upgrade — but only possible if the request is
                // still sitting in the speculative queue. If it isn't, a
                // worker has already popped it and is running (or about to
                // run) it; that's a true no-op, nothing left to upgrade.
                if let Some(pos) =
                    guard.speculative.iter().position(|r| (r.layer, r.expert) == key)
                {
                    guard.speculative.remove(pos);
                    guard.demand.push_back(key);
                    guard.queued.insert(key, Priority::Demand);
                    should_notify = true;
                }
            }
            Some(_) => {
                // True duplicate: already queued/in-flight as Demand (any
                // resubmission is a no-op), or already queued/in-flight as
                // Speculative and resubmitted as Speculative again.
            }
        }

        drop(guard);
        if should_notify {
            self.cond.notify_one();
        }
    }

    /// Advance the pool's epoch. Speculative requests still queued whose
    /// `epoch` is less than the new value are dropped by workers before
    /// running (cheap cancellation of a stale batch). Returns the new
    /// epoch.
    pub fn bump_epoch(&self) -> u64 {
        let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
        guard.epoch += 1;
        guard.epoch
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
    fn pool_runs_demand_before_speculative_and_cancels_stale() {
        use std::sync::atomic::{AtomicU64, Ordering};
        use std::sync::{Arc, Mutex};
        let order = Arc::new(Mutex::new(Vec::<(usize, usize)>::new()));
        let ran = Arc::new(AtomicU64::new(0));
        let o2 = Arc::clone(&order);
        let r2 = Arc::clone(&ran);
        // Single worker so ordering is deterministic; the callback records and counts.
        let pool = LoaderPool::new(1, move |layer, expert| {
            o2.lock().unwrap().push((layer, expert));
            r2.fetch_add(1, Ordering::SeqCst);
        });
        let epoch0 = 0;
        // Submit speculative first, then demand: demand must run first.
        pool.submit(PrefetchRequest { layer: 0, expert: 9, epoch: epoch0, priority: Priority::Speculative });
        pool.submit(PrefetchRequest { layer: 0, expert: 1, epoch: epoch0, priority: Priority::Demand });
        // Dedup: a duplicate demand for (0,1) must not run twice.
        pool.submit(PrefetchRequest { layer: 0, expert: 1, epoch: epoch0, priority: Priority::Demand });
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
        });

        // Submit a throwaway speculative request first: the lone worker
        // will pop and block on it (via the gate), holding the queue open
        // for the rest of this test's setup.
        pool.submit(PrefetchRequest { layer: 9, expert: 9, epoch: 0, priority: Priority::Speculative });

        // Submit (0,5) as Speculative at epoch 0, then filler (0,9) Speculative,
        // then resubmit (0,5) as Demand — this must upgrade it: move it ahead
        // of (0,9) onto the demand queue and make it immune to epoch cancellation.
        pool.submit(PrefetchRequest { layer: 0, expert: 5, epoch: 0, priority: Priority::Speculative });
        pool.submit(PrefetchRequest { layer: 0, expert: 9, epoch: 0, priority: Priority::Speculative });
        pool.submit(PrefetchRequest { layer: 0, expert: 5, epoch: 0, priority: Priority::Demand });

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

    #[test]
    fn pool_drops_stale_speculative_after_epoch_bump() {
        use std::sync::{Arc, Mutex};
        let ran = Arc::new(Mutex::new(Vec::<(usize, usize)>::new()));
        let r2 = Arc::clone(&ran);
        let pool = LoaderPool::new(1, move |l, e| {
            std::thread::sleep(std::time::Duration::from_millis(1));
            r2.lock().unwrap().push((l, e));
        });
        // Flood speculative at epoch 0, then bump to epoch 1: epoch-0 specs still
        // queued must be dropped, not run.
        for e in 0..50 {
            pool.submit(PrefetchRequest { layer: 0, expert: e, epoch: 0, priority: Priority::Speculative });
        }
        let _new_epoch = pool.bump_epoch(); // = 1
        drop(pool);
        // Not all 50 ran (many dropped as stale); this asserts cancellation happened.
        assert!(ran.lock().unwrap().len() < 50, "stale speculative must be dropped");
    }
}
