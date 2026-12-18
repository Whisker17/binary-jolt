//! Publish planning counters once per cut, outside the row loop.
use std::sync::{Arc, Mutex, PoisonError};

#[derive(Clone, Debug, Default)]
pub struct CutterCounters(Arc<Mutex<CutterStats>>);

impl CutterCounters {
    pub fn snapshot(&self) -> CutterStats {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(super) fn publish(&self, stats: CutterStats) {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) = stats;
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct CutterStats {
    /// Single, First, Middle, Last.
    pub by_role: [u64; 4],
    pub predicate_calls: [u64; 4],
    pub trials: u64,
    pub outside_profile: u64,
    pub refused_trial: u64,
    pub exponent_trials: u64,
    pub dropped_nonterminal: u64,
    pub dropped_terminal: u64,
    pub evaluations: u64,
    pub skipped: u64,
    pub bulk_accepted: u64,
    pub bulk_rejected: u64,
    pub moves: u64,
    pub refed: u64,
    pub replayed: u64,
    pub pages: u64,
    pub terminal_forced: u64,
    pub planning_ns: u64,
    pub first_cut_ns: u64,
    pub peak_buffer_bytes: u64,
    /// Horizon, boundary, pin, width, check.
    pub refusals: [u64; 5],
}
