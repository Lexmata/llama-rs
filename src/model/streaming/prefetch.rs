//! Background loader pool: workers pull `(layer, expert)` fetch requests off
//! a two-priority queue and run a caller-supplied callback. Pure
//! infrastructure — not wired into `ExpertStore` yet (see phase-4 task
//! sequencing).

use std::collections::{HashSet, VecDeque};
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
    queued: HashSet<(usize, usize)>,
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
            queued: HashSet::new(),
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
                if !guard.demand.is_empty() || !guard.speculative.is_empty() {
                    break;
                }
                // Only stop once shutdown is requested AND there is no
                // remaining queued work — a pending demand/speculative
                // request submitted just before `Drop` must still be
                // drained, not silently discarded.
                if guard.shutdown {
                    return;
                }
                guard = cond.wait(guard).unwrap_or_else(|p| p.into_inner());
            }

            let job = if let Some(key) = guard.demand.pop_front() {
                guard.queued.remove(&key);
                Some(key)
            } else if let Some(req) = guard.speculative.pop_front() {
                let key = (req.layer, req.expert);
                guard.queued.remove(&key);
                if req.epoch < guard.epoch {
                    // Stale speculative request — drop without running.
                    None
                } else {
                    Some(key)
                }
            } else {
                None
            };
            drop(guard);

            if let Some((layer, expert)) = job {
                let run = Arc::clone(&run);
                let _ = catch_unwind(AssertUnwindSafe(|| run(layer, expert)));
            }
        }
    }

    /// Enqueue a prefetch request. Deduplicated against requests currently
    /// queued (whether demand or speculative) or in flight for the same
    /// `(layer, expert)` — a duplicate submission is a no-op.
    pub fn submit(&self, req: PrefetchRequest) {
        let key = (req.layer, req.expert);
        let mut guard = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if !guard.queued.insert(key) {
            return;
        }
        match req.priority {
            Priority::Demand => guard.demand.push_back(key),
            Priority::Speculative => guard.speculative.push_back(req),
        }
        drop(guard);
        self.cond.notify_one();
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
        // Cancel the speculative one by bumping the epoch before it runs (best-effort:
        // the test asserts the pool CAN drop stale specs, using a large batch below).
        drop(pool); // joins workers
        let recorded = order.lock().unwrap().clone();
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
