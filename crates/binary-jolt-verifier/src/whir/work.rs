//! Scoped counters at scalar and SIMD hash owners for certificate execution tests.
use std::cell::RefCell;
use std::marker::PhantomData;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HashWork {
    pub leaf_hashes: u64,
    pub node_hashes: u64,
    pub leaf_bytes: u64,
    /// Scalar-equivalent Keccak-f permutations, including all SIMD lanes.
    pub permutations: u64,
    pub simd_batches: u64,
}
#[derive(Default)]
struct Counters {
    leaf_hashes: AtomicU64,
    node_hashes: AtomicU64,
    leaf_bytes: AtomicU64,
    permutations: AtomicU64,
    simd_batches: AtomicU64,
}
#[derive(Clone, Default)]
pub struct WorkCapture {
    counters: Option<Arc<Counters>>,
    nodes: bool,
}
thread_local! {
    static ACTIVE: RefCell<WorkCapture> = const { RefCell::new(WorkCapture { counters: None, nodes: false }) };
}
/// Restore the caller's measurement and hash role after a nested or Rayon task.
pub struct WorkGuard {
    previous: WorkCapture,
    thread: PhantomData<Rc<()>>,
}
impl Drop for WorkGuard {
    fn drop(&mut self) {
        drop(ACTIVE.with(|slot| slot.replace(self.previous.clone())));
    }
}
impl WorkCapture {
    pub fn enter(&self) -> WorkGuard {
        WorkGuard {
            previous: ACTIVE.with(|slot| slot.replace(self.clone())),
            thread: PhantomData,
        }
    }
}
pub fn capture() -> WorkCapture {
    ACTIVE.with(|slot| slot.borrow().clone())
}
/// A scope only counts its own thread and explicitly propagated worker captures.
pub struct WorkScope {
    counters: Arc<Counters>,
    _guard: WorkGuard,
}
impl WorkScope {
    pub fn new() -> Self {
        let counters = Arc::new(Counters::default());
        let capture = WorkCapture {
            counters: Some(counters.clone()),
            nodes: false,
        };
        Self {
            counters,
            _guard: capture.enter(),
        }
    }
    pub fn capture(&self) -> WorkCapture {
        WorkCapture {
            counters: Some(self.counters.clone()),
            nodes: false,
        }
    }
    /// `None` prevents an uninstrumented path from passing as zero work.
    pub fn counts(&self) -> Option<HashWork> {
        let counts = HashWork {
            leaf_hashes: self.counters.leaf_hashes.load(Ordering::Relaxed),
            node_hashes: self.counters.node_hashes.load(Ordering::Relaxed),
            leaf_bytes: self.counters.leaf_bytes.load(Ordering::Relaxed),
            permutations: self.counters.permutations.load(Ordering::Relaxed),
            simd_batches: self.counters.simd_batches.load(Ordering::Relaxed),
        };
        (counts.leaf_hashes != 0 || counts.node_hashes != 0 || counts.permutations != 0)
            .then_some(counts)
    }
}
impl Default for WorkScope {
    fn default() -> Self {
        Self::new()
    }
}
/// SIMD parent hashing shares the leaf byte hasher; preserve the semantic owner.
pub fn node_hashes() -> WorkGuard {
    let mut capture = capture();
    capture.nodes = true;
    capture.enter()
}
pub(crate) fn leaf(bytes: usize) {
    hashes(bytes, 1);
}
fn hashes(bytes: usize, count: usize) {
    ACTIVE.with(|slot| {
        let active = slot.borrow();
        if let Some(counters) = &active.counters {
            if active.nodes {
                let _ = counters
                    .node_hashes
                    .fetch_add(count as u64, Ordering::Relaxed);
            } else {
                let _ = counters
                    .leaf_hashes
                    .fetch_add(count as u64, Ordering::Relaxed);
                let _ = counters
                    .leaf_bytes
                    .fetch_add(bytes as u64 * count as u64, Ordering::Relaxed);
            }
        }
    });
}
pub(crate) fn node() {
    ACTIVE.with(|slot| {
        if let Some(counters) = &slot.borrow().counters {
            let _ = counters.node_hashes.fetch_add(1, Ordering::Relaxed);
        }
    });
}
/// Called at the SIMD batch owner, once for its finalized lanes.
pub fn simd_hashes(bytes: usize, lanes: usize) {
    hashes(bytes, lanes);
    ACTIVE.with(|slot| {
        if let Some(counters) = &slot.borrow().counters {
            let _ = counters.simd_batches.fetch_add(1, Ordering::Relaxed);
        }
    });
}
/// Called once at every scalar or vector permutation invocation.
pub fn permutations(lanes: usize) {
    ACTIVE.with(|slot| {
        if let Some(counters) = &slot.borrow().counters {
            let _ = counters
                .permutations
                .fetch_add(lanes as u64, Ordering::Relaxed);
        }
    });
}
