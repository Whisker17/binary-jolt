//! Process-wide requested-byte peaks for concurrent profiling intervals.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

const SLOTS: usize = 128;
const ENABLED: usize = 1;
const CLOSING: usize = 2;
const READER: usize = 4;

pub(super) static STAGES: StageCounters = StageCounters::new();

pub(super) struct StageCounters {
    access: AtomicUsize,
    active: [AtomicU64; 2],
    peaks: [AtomicUsize; SLOTS],
}

impl StageCounters {
    const fn new() -> Self {
        Self {
            access: AtomicUsize::new(0),
            active: [const { AtomicU64::new(0) }; 2],
            peaks: [const { AtomicUsize::new(0) }; SLOTS],
        }
    }

    // Enter/exit exclude new readers and drain registered updates before changing
    // interval identities. Allocator updates never allocate or enter subscriber code.
    fn close(&self) {
        let mut access = self.access.load(Ordering::Relaxed);
        loop {
            if access & CLOSING == 0 {
                match self.access.compare_exchange_weak(
                    access,
                    access | CLOSING,
                    Ordering::Acquire,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => break,
                    Err(current) => access = current,
                }
            } else {
                std::hint::spin_loop();
                access = self.access.load(Ordering::Relaxed);
            }
        }
        while self.access.load(Ordering::Acquire) >= READER {
            std::hint::spin_loop();
        }
    }

    fn reopen(&self) {
        let enabled = self
            .active
            .iter()
            .any(|active| active.load(Ordering::Relaxed) != 0);
        self.access
            .store(usize::from(enabled) * ENABLED, Ordering::Release);
    }

    pub(super) fn enter(&self, slot: usize, live: &AtomicUsize) -> usize {
        self.close();
        let live = live.load(Ordering::Relaxed);
        self.peaks[slot].store(live, Ordering::Relaxed);
        let _ = self.active[slot / 64].fetch_or(1 << (slot % 64), Ordering::Relaxed);
        self.reopen();
        live
    }

    /// Returns only after every update registered for the old interval has finished.
    pub(super) fn exit(&self, slot: usize) -> usize {
        self.close();
        let _ = self.active[slot / 64].fetch_and(!(1 << (slot % 64)), Ordering::Relaxed);
        let peak = self.peaks[slot].load(Ordering::Relaxed);
        self.reopen();
        peak
    }

    pub(super) fn prepare(&self) -> Option<PeakUpdate<'_>> {
        let mut access = self.access.load(Ordering::Relaxed);
        loop {
            if access & ENABLED == 0 {
                return None;
            }
            if access & CLOSING != 0 {
                std::hint::spin_loop();
                access = self.access.load(Ordering::Relaxed);
                continue;
            }
            match self.access.compare_exchange_weak(
                access,
                access + READER,
                Ordering::Acquire,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(current) => access = current,
            }
        }
        Some(PeakUpdate {
            counters: self,
            active: std::array::from_fn(|word| self.active[word].load(Ordering::Relaxed)),
        })
    }
}

pub(super) struct PeakUpdate<'a> {
    counters: &'a StageCounters,
    active: [u64; 2],
}

impl PeakUpdate<'_> {
    pub(super) fn apply(self, live: usize) {
        for (word, mut bits) in self.active.into_iter().enumerate() {
            while bits != 0 {
                let bit = bits.trailing_zeros() as usize;
                let _ = self.counters.peaks[word * 64 + bit].fetch_max(live, Ordering::Relaxed);
                bits &= bits - 1;
            }
        }
    }
}

impl Drop for PeakUpdate<'_> {
    fn drop(&mut self) {
        let _ = self.counters.access.fetch_sub(READER, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    #[test]
    #[expect(
        clippy::unwrap_used,
        reason = "a failed worker or missing update fails the regression"
    )]
    fn exit_drains_delayed_update_before_slot_reuse() {
        use super::{StageCounters, CLOSING, READER};
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        let counters = StageCounters::new();
        let live = AtomicUsize::new(32);
        assert_eq!(counters.enter(0, &live), 32);
        let delayed = counters.prepare().unwrap();
        let peak = live.fetch_add((1 << 30) - 32, Ordering::Relaxed) + (1 << 30) - 32;
        let exited = AtomicBool::new(false);
        std::thread::scope(|scope| {
            let next = scope.spawn(|| {
                let old_peak = counters.exit(0);
                exited.store(true, Ordering::Release);
                live.store(32, Ordering::Relaxed);
                let entry = counters.enter(0, &live);
                (old_peak, entry, counters.exit(0))
            });
            while counters.access.load(Ordering::Acquire) & CLOSING == 0
                && !exited.load(Ordering::Acquire)
            {
                std::hint::spin_loop();
            }
            assert!(
                !exited.load(Ordering::Acquire),
                "exit must wait for the delayed update"
            );
            assert!(counters.access.load(Ordering::Acquire) >= READER);
            delayed.apply(peak);
            let (old_peak, new_entry, new_peak) = next.join().unwrap();
            assert_eq!(old_peak, 1 << 30);
            assert_eq!(new_entry, 32);
            assert_eq!(new_peak, 32);
        });
    }
}
