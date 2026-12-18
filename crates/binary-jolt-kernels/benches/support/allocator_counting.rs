//! Requested-byte counters for isolated nextest tests and benchmarks.
//! Allocation pools count only their calling thread and workers: libtest can
//! initialize its result channel on the harness thread after a test has started.
//! Use one warmed pool per process to avoid retiring pools reclaiming epoch garbage.

use rayon::{ThreadPool, ThreadPoolBuilder};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Barrier;

#[path = "allocator_stages.rs"]
mod stages;
use stages::STAGES;

pub struct CountingAllocator;

pub struct AllocationAllowance {
    pub allocs: usize,
    pub bytes: usize,
}

// Conservative macOS sleep-state budget: a 64-byte mutex and a 48-byte condition
// variable per worker. Worker startup, FIFO and epoch state must be warmed first.
pub const RAYON_WORKER_ALLOWANCE: AllocationAllowance = AllocationAllowance {
    allocs: 2,
    bytes: 64 + 48,
};

/// Run allocation checks after every worker has initialized its runtime state.
/// Use one pool per nextest test process: even joined workers can leave epoch
/// garbage for later pools to reclaim, masking retained kernel allocations.
#[expect(
    clippy::expect_used,
    reason = "allocation fixtures require a thread pool"
)]
pub fn with_allocation_pool<R>(threads: usize, measure: impl FnOnce(&ThreadPool) -> R) -> R {
    let _thread = AllocationThread::enter();
    ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_scoped(
            |thread| {
                let _thread = AllocationThread::enter();
                thread.run();
            },
            |pool| {
                // All workers must finish startup before taking their broadcast job.
                // Rayon takes each broadcast job through crossbeam's stealer,
                // initializing its thread-local epoch participant even on idle workers.
                let _ = pool.broadcast(|_| ());
                measure(pool)
            },
        )
        .expect("allocation measurement pool")
}

/// Wait for queued leaf drop jobs and any drops already stolen by other workers.
/// Call only after synchronous kernel work has joined; the pending drops must
/// not themselves wait for parallel work. Invoke from this pool or outside all
/// pools, without overlapping drains.
pub fn drain_drops(pool: &ThreadPool) {
    let barrier = Barrier::new(pool.current_num_threads());
    // Broadcast runs after each worker's local jobs. Hold arrived workers here
    // so none can steal a pending drop after acknowledging the broadcast.
    let _ = pool.broadcast(|_| {
        let _ = barrier.wait();
    });
}

const _: fn(&ThreadPool) = drain_drops;

const _: fn() = || with_allocation_pool(1, |_| ());

thread_local! {
    static ALLOCATION_THREAD: Cell<bool> = const { Cell::new(false) };
}

struct AllocationThread(bool);

impl AllocationThread {
    fn enter() -> Self {
        Self(ALLOCATION_THREAD.with(|enabled| enabled.replace(true)))
    }

    fn current() -> bool {
        ALLOCATION_THREAD.try_with(Cell::get).unwrap_or(false)
    }
}

impl Drop for AllocationThread {
    fn drop(&mut self) {
        ALLOCATION_THREAD.with(|enabled| enabled.set(self.0));
    }
}

// The tag follows the allocation across threads, including background drops.
// Counters report the requested payload, excluding the allocator's own tag.
pub(crate) fn tagged_layout(layout: Layout) -> Option<(Layout, usize)> {
    Layout::new::<bool>()
        .extend(layout)
        .ok()
        .map(|(layout, offset)| (layout.pad_to_align(), offset))
}

const RECORD_CAPACITY: usize = 65536;
static RECORD_THRESHOLD: AtomicUsize = AtomicUsize::new(usize::MAX);
static RECORD_DOMAIN: AtomicBool = AtomicBool::new(false);
static RECORD_PHASE: AtomicUsize = AtomicUsize::new(0);
static RECORD_COUNT: AtomicUsize = AtomicUsize::new(0);
static RECORDS: [AtomicEntry; RECORD_CAPACITY] = [const { AtomicEntry::new() }; RECORD_CAPACITY];

struct AtomicEntry {
    size: AtomicUsize,
    phase: AtomicUsize,
}
impl AtomicEntry {
    const fn new() -> Self {
        Self {
            size: AtomicUsize::new(0),
            phase: AtomicUsize::new(0),
        }
    }
}

// The allocator is also included by private integration-test modules that use
// totals only. Keep the inventory entry points reachable in those consumers.
const _: fn(usize) = CountingAllocator::begin;
const _: fn(usize) = CountingAllocator::phase;
const _: fn() = CountingAllocator::stop;
const _: fn() -> usize = CountingAllocator::overflow;
const _: fn() -> usize = CountingAllocator::peak_bytes;
const _: fn(usize) -> usize = CountingAllocator::stage_enter;
const _: fn(usize) -> usize = CountingAllocator::stage_exit;
const _: fn() = || {
    let _ = CountingAllocator::entries();
};
const _: fn(AllocationMeasurement) -> (AllocationStats, usize) =
    AllocationMeasurement::finish_with_peak;

/// Lock-free inventory interface. Begin and read only while measured workers
/// are idle; stop after joining measured work, before reading the entries.
impl CountingAllocator {
    pub fn begin(threshold: usize) {
        RECORD_DOMAIN.store(AllocationThread::current(), Ordering::Relaxed);
        RECORD_COUNT.store(0, Ordering::Relaxed);
        RECORD_PHASE.store(0, Ordering::Relaxed);
        RECORD_THRESHOLD.store(threshold, Ordering::Release);
    }

    pub fn phase(phase: usize) {
        RECORD_PHASE.store(phase, Ordering::Relaxed);
    }

    pub fn stop() {
        RECORD_THRESHOLD.store(usize::MAX, Ordering::Release);
    }

    pub fn overflow() -> usize {
        RECORD_COUNT
            .load(Ordering::Relaxed)
            .saturating_sub(RECORD_CAPACITY)
    }

    pub fn entries() -> impl Iterator<Item = (usize, usize)> {
        let count = RECORD_COUNT.load(Ordering::Relaxed).min(RECORD_CAPACITY);
        RECORDS[..count].iter().map(|entry| {
            (
                entry.size.load(Ordering::Relaxed),
                entry.phase.load(Ordering::Relaxed),
            )
        })
    }

    fn record(size: usize, domain: bool) {
        if size < RECORD_THRESHOLD.load(Ordering::Acquire)
            || (RECORD_DOMAIN.load(Ordering::Relaxed) && !domain)
        {
            return;
        }
        let index = RECORD_COUNT.fetch_add(1, Ordering::Relaxed);
        if let Some(entry) = RECORDS.get(index) {
            entry.size.store(size, Ordering::Relaxed);
            entry
                .phase
                .store(RECORD_PHASE.load(Ordering::Relaxed), Ordering::Relaxed);
        }
    }
}

static LIVE: AtomicUsize = AtomicUsize::new(0);
static DOMAIN_LIVE: AtomicUsize = AtomicUsize::new(0);
static MEASURING_DOMAIN: AtomicBool = AtomicBool::new(false);
static PEAK: AtomicUsize = AtomicUsize::new(0);
static ALLOCS: AtomicUsize = AtomicUsize::new(0);
static MEASURING: AtomicBool = AtomicBool::new(false);

impl CountingAllocator {
    /// Starts a process-wide interval and returns live requested bytes.
    /// Slots in `0..128` must be unique until `stage_exit`.
    pub fn stage_enter(slot: usize) -> usize {
        STAGES.enter(slot, &LIVE)
    }

    /// Drains registered updates before making the slot reusable, then returns
    /// the interval's absolute process-wide requested-byte peak.
    pub fn stage_exit(slot: usize) -> usize {
        STAGES.exit(slot)
    }

    /// Requested bytes currently live. Within an allocation pool, includes only
    /// allocations made by its calling thread and workers, wherever freed.
    pub fn live_bytes() -> usize {
        Self::live_counter(AllocationThread::current()).load(Ordering::Relaxed)
    }

    fn live_counter(domain: bool) -> &'static AtomicUsize {
        if domain {
            &DOMAIN_LIVE
        } else {
            &LIVE
        }
    }

    /// Maximum live requested bytes since the allocation interval began.
    pub fn peak_bytes() -> usize {
        PEAK.load(Ordering::Relaxed)
    }

    unsafe fn allocate(layout: Layout, zeroed: bool) -> *mut u8 {
        let Some((tagged, offset)) = tagged_layout(layout) else {
            return std::ptr::null_mut();
        };
        // SAFETY: tagged is a valid allocation layout; either System operation
        // preserves the requested payload's zeroing and alignment contract.
        let base = unsafe {
            if zeroed {
                System.alloc_zeroed(tagged)
            } else {
                System.alloc(tagged)
            }
        };
        if base.is_null() {
            return base;
        }
        let domain = AllocationThread::current();
        // SAFETY: The tag and aligned payload both lie within the allocation.
        let pointer = unsafe {
            base.cast::<bool>().write(domain);
            base.add(offset)
        };
        Self::added(layout.size(), domain);
        Self::allocation(domain);
        Self::record(layout.size(), domain);
        pointer
    }

    fn added(bytes: usize, domain: bool) {
        let stage_update = STAGES.prepare();
        let live = LIVE.fetch_add(bytes, Ordering::Relaxed) + bytes;
        if let Some(update) = stage_update {
            update.apply(live);
        }
        let domain_live = if domain {
            DOMAIN_LIVE.fetch_add(bytes, Ordering::Relaxed) + bytes
        } else {
            0
        };
        if MEASURING.load(Ordering::Acquire) {
            if MEASURING_DOMAIN.load(Ordering::Relaxed) {
                if domain {
                    let _ = PEAK.fetch_max(domain_live, Ordering::Relaxed);
                }
            } else {
                let _ = PEAK.fetch_max(live, Ordering::Relaxed);
            }
        }
    }

    fn removed(bytes: usize, domain: bool) {
        let _ = LIVE.fetch_sub(bytes, Ordering::Relaxed);
        if domain {
            let _ = DOMAIN_LIVE.fetch_sub(bytes, Ordering::Relaxed);
        }
    }

    fn allocation(domain: bool) {
        if MEASURING.load(Ordering::Acquire)
            && (!MEASURING_DOMAIN.load(Ordering::Relaxed) || domain)
        {
            let _ = ALLOCS.fetch_add(1, Ordering::Relaxed);
        }
    }
}

// SAFETY: Each System allocation contains an initialized ownership tag followed
// by an aligned payload. Every operation reconstructs the same System layout;
// realloc preserves the tag and payload offset because alignment is unchanged.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: The caller supplies a valid allocation layout.
        unsafe { Self::allocate(layout, false) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: The caller supplies a valid allocation layout.
        unsafe { Self::allocate(layout, true) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        let Some((tagged, offset)) = tagged_layout(layout) else {
            return;
        };
        // SAFETY: The caller supplies the payload pointer and original layout;
        // its preceding tag was initialized by alloc and preserved by realloc.
        let (base, domain) = unsafe {
            let base = pointer.sub(offset);
            (base, base.cast::<bool>().read())
        };
        // SAFETY: This is the base pointer and layout originally passed to System.
        unsafe { System.dealloc(base, tagged) };
        Self::removed(layout.size(), domain);
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let Some((tagged, offset)) = tagged_layout(layout) else {
            return std::ptr::null_mut();
        };
        let Ok(new_layout) = Layout::from_size_align(new_size, layout.align()) else {
            return std::ptr::null_mut();
        };
        let Some((new_tagged, _)) = tagged_layout(new_layout) else {
            return std::ptr::null_mut();
        };
        // SAFETY: The caller supplies the live payload and original layout.
        let (base, domain) = unsafe {
            let base = pointer.sub(offset);
            (base, base.cast::<bool>().read())
        };
        // SAFETY: The System pointer/layout match and the new layout has the same alignment.
        let result = unsafe { System.realloc(base, tagged, new_tagged.size()) };
        if result.is_null() {
            return result;
        }
        if new_size >= layout.size() {
            Self::added(new_size - layout.size(), domain);
        } else {
            Self::removed(layout.size() - new_size, domain);
        }
        Self::allocation(domain);
        Self::record(new_size, domain);
        // SAFETY: Alignment fixes the payload offset across reallocations.
        unsafe { result.add(offset) }
    }
}

pub struct AllocationMeasurement {
    baseline: usize,
    domain: bool,
}

pub struct AllocationStats {
    pub peak_bytes: usize,
    pub final_bytes: usize,
    pub allocs: usize,
}

impl AllocationMeasurement {
    /// Excludes sources already allocated and the warmed thread pool.
    pub fn begin() -> Self {
        let domain = AllocationThread::current();
        let baseline = CountingAllocator::live_counter(domain).load(Ordering::Relaxed);
        MEASURING_DOMAIN.store(domain, Ordering::Relaxed);
        PEAK.store(baseline, Ordering::Relaxed);
        ALLOCS.store(0, Ordering::Relaxed);
        MEASURING.store(true, Ordering::Release);
        Self { baseline, domain }
    }

    pub fn finish(self) -> AllocationStats {
        MEASURING.store(false, Ordering::Release);
        AllocationStats {
            peak_bytes: PEAK.load(Ordering::Relaxed).saturating_sub(self.baseline),
            final_bytes: CountingAllocator::live_counter(self.domain)
                .load(Ordering::Relaxed)
                .saturating_sub(self.baseline),
            allocs: ALLOCS.load(Ordering::Relaxed),
        }
    }

    pub fn finish_with_peak(self) -> (AllocationStats, usize) {
        let stats = self.finish();
        (stats, PEAK.load(Ordering::Relaxed))
    }
}

impl Drop for AllocationMeasurement {
    fn drop(&mut self) {
        MEASURING.store(false, Ordering::Release);
    }
}
